#[allow(unused_imports)]
use std::cell::RefCell;
#[allow(unused_imports)]
use std::collections::HashSet;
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
    CoeffSemantics, ExecutableOperandRecipe, MatrixAtomScope, MatrixAtomSpec, MatrixElem,
    MatrixLayoutTransparency, NarrowCode, NibbleOrder,
    OperandFormat, OperandView, PackedFloat, PhysicalAddressPlan, ResidentCodeOrder,
    ResidentRowGeometry, ResidentScaleOrder, ScaleLayout,
};
#[allow(unused_imports)]
use seismic_schedule::planning::providers::contract_map::{
    mma_conversion_stage_bytes, mma_converting_store_supported, mma_direct_store_matches_out_dtype,
    SMEM_ALIGN_TMA_MBAR_EMPTY, SMEM_ALIGN_TMA_MBAR_FULL, SMEM_ALIGN_TMA_TILE,
    SMEM_SLOT_MMA_EPILOGUE_C, SMEM_SLOT_MMA_STAGE_A, SMEM_SLOT_MMA_STAGE_B,
    SMEM_SLOT_PIPELINE_A_CODE, SMEM_SLOT_PIPELINE_A_SCALE, SMEM_SLOT_PIPELINE_B_CODE,
    SMEM_SLOT_PIPELINE_B_SCALE, SMEM_SLOT_PIPELINE_EPILOGUE_STAGE, SMEM_SLOT_PIPELINE_MBAR_EMPTY,
    SMEM_SLOT_PIPELINE_MBAR_FULL, SMEM_SLOT_PIPELINE_S32_STAGE, SMEM_SLOT_PIPELINE_SG_STAGE,
};
#[allow(unused_imports)]
use seismic_schedule::{
    AxisBinding, CtaSwizzlePolicy, DagScratchPlan, DispatchGrid, ExecutionMapping, GlobalSlot,
    GpuAxisDim, LinearRecurrenceFactorization, MmaFragmentOwnership, MultiRowWarpMapping,
    PartialMergeSpec, ProtocolNode,
    RootExecutionMode, ScheduledGraph, ScheduledKernel, ScheduledNode, ScheduledNodeKind,
    ScratchPrivatizationMode, ScratchTier, ScratchValueKey, SharedSlot, TileAsyncLoadKind,
    TilePipelineSpec, ValueReplicationScope, ValueResidency, WarpRoleSplit,
};

#[allow(unused_imports)]
use crate::{
    AtomicRmw, ExecScope, KernelMeta, MemDomain, MemOrder, MemScope, MmaFragRole, MmaOperand,
    MmaScaleOperand, PdlPolicy, SimtBuilder, SimtCmp,
};

#[allow(unused_imports)]
use super::*;

/// Check out one or more concurrently-live CTA SMEM slots strictly through
/// [`LowerEnv::checkout_cta_smem_slots`]:
/// - Consumes pre-solved kernel-level [`LaunchLocalSmemLayout`] offsets
///   verbatim from a single [`PlannedSmemArena`] when present (failing closed
///   on any missing/renamed slot rather than re-solving).
/// - Otherwise solves via [`solve_launch_local_layout`] against the REAL
///   remaining CTA SMEM budget (`cap - allocated`, never `requested + padding`)
///   and monotonically accounts for the reserved bytes on `env`.
fn solve_cta_smem_slots<B: SimtBuilder>(
    b: &B,
    env: &LowerEnv<'_, B>,
    owner_origin: &str,
    specs: &[(&str, u32, u32)],
) -> Result<Vec<B::U32>, String> {
    env.checkout_cta_smem_slots(b, owner_origin, specs)
}

fn solve_cta_smem_slot<B: SimtBuilder>(
    b: &B,
    env: &LowerEnv<'_, B>,
    owner_origin: &str,
    id: &str,
    align_bytes: u32,
    byte_len: u32,
) -> Result<B::U32, String> {
    let addrs = solve_cta_smem_slots(b, env, owner_origin, &[(id, align_bytes, byte_len)])?;
    Ok(addrs[0])
}

/// Resolved contraction extent `(runtime B::U32, optional static constant u32)`.
/// Constant-folded when `SymExpr::Const` or explicit `LoweringContext` override;
/// dynamic otherwise (`static_val == None`, forcing guarded tail paths and
/// runtime grid/stride arithmetic).
pub(super) struct ResolvedExtent<B: SimtBuilder> {
    pub(super) runtime: B::U32,
    pub(super) static_val: Option<u32>,
}

impl<B: SimtBuilder> Clone for ResolvedExtent<B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: SimtBuilder> Copy for ResolvedExtent<B> {}

pub(super) trait IntoResolvedExtent<B: SimtBuilder> {
    fn into_resolved(self, b: &B) -> ResolvedExtent<B>;
}

impl<B: SimtBuilder> IntoResolvedExtent<B> for ResolvedExtent<B> {
    fn into_resolved(self, _b: &B) -> ResolvedExtent<B> {
        self
    }
}

impl<B: SimtBuilder> IntoResolvedExtent<B> for u32 {
    fn into_resolved(self, b: &B) -> ResolvedExtent<B> {
        ResolvedExtent {
            runtime: b.const_u32(self),
            static_val: Some(self),
        }
    }
}

fn eval_resolved_sym_extent<B: SimtBuilder>(
    b: &B,
    sym: &SymExpr,
    label: &str,
    env: &LowerEnv<'_, B>,
) -> Result<ResolvedExtent<B>, String> {
    if let SymExpr::Const(v) = sym {
        let val = u32::try_from(*v)
            .map_err(|_| format!("MMA contraction {label} extent {v} is negative or overflows u32"))?;
        return Ok(ResolvedExtent {
            runtime: b.const_u32(val),
            static_val: Some(val),
        });
    }
    Ok(ResolvedExtent {
        runtime: eval_sym_expr_u32(b, sym, env)?,
        static_val: None,
    })
}

/// Resolve a constant logical K from the selected expression, retaining
/// a dynamic bound even if the enclosing tensor has a static pitch.
pub(super) fn resolve_static_k_extent<B: SimtBuilder>(
    node: &ScheduledNode,
    a_tensor: TensorId,
    b_tensor: TensorId,
    env: &LowerEnv<'_, B>,
) -> Option<u32> {
    if let Some(map) = node.contraction_map() {
        // A padded physical K says nothing about an unmasked logical tail.
        return match map.logical_k.simplify() {
            SymExpr::Const(k) => u32::try_from(k).ok(),
            SymExpr::Extent { tensor, axis } => match env.ctx.abi.tensor_extents.get(&tensor)?.get(axis)? {
                SymExpr::Const(k) => u32::try_from(*k).ok(),
                _ => None,
            },
            _ => None,
        };
    }
    if let Some(k) = env.ctx.abi.k_extent {
        return Some(k);
    }
    for tensor in [b_tensor, a_tensor] {
        if let Some(exts) = env.ctx.abi.tensor_extents.get(&tensor) {
            if exts.len() == 2 {
                if let Some(SymExpr::Const(v)) = exts.last() {
                    if let Ok(k) = u32::try_from(*v) {
                        return Some(k);
                    }
                }
            }
        }
    }
    if let ScheduledNodeKind::Contract { stmts, .. } = &node.kind {
        for sid in stmts {
            if let Some(Stmt::For {
                start: SymExpr::Const(0),
                end: SymExpr::Const(v),
                ..
            }) = env.ctx.index.source_stmts().get(sid)
            {
                if let Ok(k) = u32::try_from(*v) {
                    return Some(k);
                }
            }
        }
    }
    None
}

/// Uniformly resolve `(M, N, K)` for any MMA contraction pipeline.
///
/// The scheduled contraction carries its own logical iteration map and
/// physical views, independent of the launch-wide tile geometry.
/// Falls back to direct-lowering resolution only when no `ContractionMap` is
/// attached (e.g. direct unit-test lowering without `seismic-schedule`).
pub(super) fn resolve_mma_extents<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    a_tensor: TensorId,
    b_tensor: TensorId,
    env: &LowerEnv<'_, B>,
) -> Result<(ResolvedExtent<B>, ResolvedExtent<B>, ResolvedExtent<B>), String> {
    if let Some(map) = node.contraction_map() {
        if (map.a_tensor, map.b_tensor) != (a_tensor, b_tensor) {
            return Err(format!(
                "MMA operand order ({a_tensor:?}, {b_tensor:?}) disagrees with committed map ({:?}, {:?})",
                map.a_tensor, map.b_tensor
            ));
        }
        if map.k_start.simplify() != SymExpr::Const(0) || map.k_step.simplify() != SymExpr::Const(1)
        {
            return Err(format!(
                "MMA contraction ContractionMap requires zero-based unit-step reduction axis (got start={:?}, step={:?})",
                map.k_start, map.k_step
            ));
        }
        let resolve_sym_end = |e: &SymExpr| -> SymExpr {
            match e {
                SymExpr::Extent { tensor, axis } => env
                    .ctx
                    .abi
                    .tensor_extents
                    .get(tensor)
                    .and_then(|exts| exts.get(*axis))
                    .map(|s| s.simplify())
                    .unwrap_or_else(|| e.simplify()),
                _ => e.simplify(),
            }
        };
        let m_ext = if let Some(m) = env.ctx.abi.m_extent {
            let resolved_m = resolve_sym_end(&map.logical_m);
            if resolved_m != SymExpr::Const(i64::from(m)) {
                return Err(format!(
                    "contradictory MMA contraction m_extent override ({m}) vs committed ContractionMap logical_m ({resolved_m:?}) for A={a_tensor:?} B={b_tensor:?}"
                ));
            }
            if let Some(ref a_m) = map.a_physical_m {
                if let SymExpr::Const(va) = resolve_sym_end(a_m) {
                    if va < i64::from(m) {
                        return Err(format!(
                            "MMA contraction A M extent ({va}) is smaller than m_extent override ({m}) for A={a_tensor:?} B={b_tensor:?}"
                        ));
                    }
                }
            }
            ResolvedExtent {
                runtime: b.const_u32(m),
                static_val: Some(m),
            }
        } else {
            if let (SymExpr::Const(vc), Some(SymExpr::Const(va))) =
                (&map.logical_m, &map.a_physical_m)
            {
                if va < vc {
                    return Err(format!(
                        "MMA contraction A M extent ({va}) is smaller than committed logical M ({vc}) for A={a_tensor:?} B={b_tensor:?}"
                    ));
                }
            }
            eval_resolved_sym_extent(b, &map.logical_m, "M", env)?
        };
        let n_ext = if let Some(n) = env.ctx.abi.n_extent {
            let resolved_n = resolve_sym_end(&map.logical_n);
            if resolved_n != SymExpr::Const(i64::from(n)) {
                return Err(format!(
                    "contradictory MMA contraction n_extent override ({n}) vs committed ContractionMap logical_n ({resolved_n:?}) for A={a_tensor:?} B={b_tensor:?}"
                ));
            }
            if let Some(ref b_n) = map.b_physical_n {
                if let SymExpr::Const(vb) = resolve_sym_end(b_n) {
                    if vb < i64::from(n) {
                        return Err(format!(
                            "MMA contraction B N extent ({vb}) is smaller than n_extent override ({n}) for A={a_tensor:?} B={b_tensor:?}"
                        ));
                    }
                }
            }
            ResolvedExtent {
                runtime: b.const_u32(n),
                static_val: Some(n),
            }
        } else {
            if let (SymExpr::Const(vc), Some(SymExpr::Const(vb))) =
                (&map.logical_n, &map.b_physical_n)
            {
                if vb < vc {
                    return Err(format!(
                        "MMA contraction B N extent ({vb}) is smaller than committed logical N ({vc}) for A={a_tensor:?} B={b_tensor:?}"
                    ));
                }
            }
            eval_resolved_sym_extent(b, &map.logical_n, "N", env)?
        };
        let k_ext = if let Some(k) = env.ctx.abi.k_extent {
            let resolved_k = resolve_sym_end(&map.logical_k);
            let is_operand_k_extent = matches!(
                resolved_k,
                SymExpr::Extent { tensor, .. } if tensor == a_tensor || tensor == b_tensor
            );
            if !is_operand_k_extent && resolved_k != SymExpr::Const(i64::from(k)) {
                return Err(format!(
                    "MMA contraction committed logical_k {resolved_k:?} does not match k_extent {k} for A={a_tensor:?} B={b_tensor:?}"
                ));
            }
            ResolvedExtent {
                runtime: b.const_u32(k),
                static_val: Some(k),
            }
        } else {
            eval_resolved_sym_extent(b, &map.logical_k, "K", env)?
        };
        return Ok((m_ext, n_ext, k_ext));
    }

    let mut source_k_end: Option<SymExpr> = None;
    if let ScheduledNodeKind::Contract { stmts, .. } = &node.kind {
        for sid in stmts {
            if let Some(Stmt::For {
                start,
                end,
                step,
                carries,
                ..
            }) = env.ctx.index.source_stmts().get(sid)
            {
                if start.simplify() != SymExpr::Const(0) || step.simplify() != SymExpr::Const(1) {
                    return Err(format!(
                        "MMA contraction {sid:?} requires zero-based unit-step reduction axis (got start={start:?}, step={step:?})"
                    ));
                }
                if !carries.is_empty() && source_k_end.is_none() {
                    source_k_end = Some(end.simplify());
                }
            }
        }
    }

    let out_tensors: Vec<TensorId> = node
        .outputs
        .iter()
        .filter_map(|edge| match edge.residency {
            ValueResidency::Global(t) => Some(t),
            _ => None,
        })
        .collect();

    let tensor_row_ext = |t: TensorId| -> Option<&SymExpr> {
        env.ctx
            .abi.tensor_extents
            .get(&t)
            .filter(|e| e.len() >= 2)
            .map(|e| &e[e.len() - 2])
            .filter(|e| sym_expr_in_scope(e, env))
    };
    let tensor_col_ext = |t: TensorId| -> Option<&SymExpr> {
        env.ctx
            .abi.tensor_extents
            .get(&t)
            .filter(|e| e.len() >= 2)
            .map(|e| &e[e.len() - 1])
            .filter(|e| sym_expr_in_scope(e, env))
    };
    let check_consistent = |label: &str, primary: &SymExpr, secondary: Option<&SymExpr>| -> Result<(), String> {
        if let (SymExpr::Const(v1), Some(SymExpr::Const(v2))) = (primary, secondary) {
            if v1 != v2 {
                return Err(format!(
                    "ambiguous MMA contraction {label} extent for A={a_tensor:?} B={b_tensor:?}: conflicting tensor extents {v1} vs {v2}"
                ));
            }
        }
        Ok(())
    };

    // Verified batched rank-3 contraction `A=[M, G, K] x B=[G, N, K] -> C=[M, G, N]`
    // or `A=[B, T, K] x B[s_idx(B), N, K] -> C=[B, T, N]`.
    let batched_rank3 = batched_rank3_layout(node);
    let is_batched_rank3 = batched_rank3.is_some();
    // Rank-3 reshaped activation `A=[M, Q, W]` flattened into `[M, Q*W]` against `B=[N, K]`.
    let a_is_reshaped_rank3 = !is_batched_rank3
        && env
            .ctx
            .abi
            .tensor_extents
            .get(&a_tensor)
            .is_some_and(|e| e.len() == 3)
        && env
            .ctx
            .abi
            .tensor_extents
            .get(&b_tensor)
            .is_some_and(|e| e.len() == 2);

    let resolve_sym_end = |e: &SymExpr| -> SymExpr {
        match e {
            SymExpr::Extent { tensor, axis } => env
                .ctx
                .abi
                .tensor_extents
                .get(tensor)
                .and_then(|exts| exts.get(*axis))
                .map(|s| s.simplify())
                .unwrap_or_else(|| e.simplify()),
            _ => e.simplify(),
        }
    };

    // --- M (logical output row extent: C=[..., M, N] or batched C=[M, G, N] / C=[B, T, N]) ---
    let mut c_m: Option<&SymExpr> = None;
    for &out_t in &out_tensors {
        let out_m_ext = if let Some(ref b3) = batched_rank3 {
            let m_ax = b3.c_m_axis();
            env.ctx
                .abi
                .tensor_extents
                .get(&out_t)
                .and_then(|e| (e.len() == 3).then(|| &e[m_ax]))
                .filter(|e| sym_expr_in_scope(e, env))
        } else {
            tensor_row_ext(out_t)
        };
        if let Some(ext) = out_m_ext {
            if let Some(prev) = c_m {
                if prev.simplify() != ext.simplify() {
                    return Err(format!(
                        "ambiguous MMA contraction M extent across output tensors for A={a_tensor:?} B={b_tensor:?}: {prev:?} vs {ext:?}"
                    ));
                }
            } else {
                c_m = Some(ext);
            }
        }
    }
    let a_m = if let Some(ref b3) = batched_rank3 {
        let m_ax = b3.a_m_axis();
        env.ctx
            .abi
            .tensor_extents
            .get(&a_tensor)
            .and_then(|e| e.get(m_ax))
            .filter(|e| sym_expr_in_scope(e, env))
    } else if a_is_reshaped_rank3 {
        env.ctx
            .abi
            .tensor_extents
            .get(&a_tensor)
            .and_then(|e| e.first())
            .filter(|e| sym_expr_in_scope(e, env))
    } else {
        tensor_row_ext(a_tensor)
    };
    let m_ext = if let Some(m) = env.ctx.abi.m_extent {
        if let Some(c_ext) = c_m {
            let resolved_c = resolve_sym_end(c_ext);
            if resolved_c != SymExpr::Const(i64::from(m)) {
                return Err(format!(
                    "contradictory MMA contraction m_extent override ({m}) vs output C M extent ({resolved_c:?}) for A={a_tensor:?} B={b_tensor:?}"
                ));
            }
        }
        if let Some(a_ext) = a_m {
            if let SymExpr::Const(va) = resolve_sym_end(a_ext) {
                if va < i64::from(m) {
                    return Err(format!(
                        "MMA contraction A M extent ({va}) is smaller than m_extent override ({m}) for A={a_tensor:?} B={b_tensor:?}"
                    ));
                }
            }
        }
        ResolvedExtent {
            runtime: b.const_u32(m),
            static_val: Some(m),
        }
    } else {
        match (c_m, a_m) {
            (Some(c_ext), a_opt) => {
                if let (SymExpr::Const(vc), Some(SymExpr::Const(va))) = (c_ext, a_opt) {
                    if va < vc {
                        return Err(format!(
                            "MMA contraction A M extent ({va}) is smaller than output C M extent ({vc}) for A={a_tensor:?} B={b_tensor:?}"
                        ));
                    }
                }
                eval_resolved_sym_extent(b, c_ext, "M", env)?
            }
            (None, Some(a_ext)) => eval_resolved_sym_extent(b, a_ext, "M", env)?,
            (None, None) => {
                return Err(format!(
                    "cannot resolve MMA contraction M extent for A={a_tensor:?} B={b_tensor:?}: missing from m_extent and A/C tensor_extents"
                ));
            }
        }
    };

    // --- N (logical output col extent: C=[..., M, N] is single authority matching launch.rs) ---
    let mut c_n: Option<&SymExpr> = None;
    for &out_t in &out_tensors {
        if let Some(ext) = tensor_col_ext(out_t) {
            if let Some(prev) = c_n {
                if prev.simplify() != ext.simplify() {
                    return Err(format!(
                        "ambiguous MMA contraction N extent across output tensors for A={a_tensor:?} B={b_tensor:?}: {prev:?} vs {ext:?}"
                    ));
                }
            } else {
                c_n = Some(ext);
            }
        }
    }
    let b_n = tensor_row_ext(b_tensor);
    let n_ext = if let Some(n) = env.ctx.abi.n_extent {
        if let Some(c_ext) = c_n {
            let resolved_c = resolve_sym_end(c_ext);
            if resolved_c != SymExpr::Const(i64::from(n)) {
                return Err(format!(
                    "contradictory MMA contraction n_extent override ({n}) vs output C N extent ({resolved_c:?}) for A={a_tensor:?} B={b_tensor:?}"
                ));
            }
        }
        if let Some(b_ext) = b_n {
            if let SymExpr::Const(vb) = resolve_sym_end(b_ext) {
                if vb < i64::from(n) {
                    return Err(format!(
                        "MMA contraction B N extent ({vb}) is smaller than n_extent override ({n}) for A={a_tensor:?} B={b_tensor:?}"
                    ));
                }
            }
        }
        ResolvedExtent {
            runtime: b.const_u32(n),
            static_val: Some(n),
        }
    } else {
        match (c_n, b_n) {
            (Some(c_ext), b_opt) => {
                if let (SymExpr::Const(vc), Some(SymExpr::Const(vb))) = (c_ext, b_opt) {
                    if vb < vc {
                        return Err(format!(
                            "MMA contraction B N extent ({vb}) is smaller than output C N extent ({vc}) for A={a_tensor:?} B={b_tensor:?}"
                        ));
                    }
                }
                eval_resolved_sym_extent(b, c_ext, "N", env)?
            }
            (None, Some(b_ext)) => eval_resolved_sym_extent(b, b_ext, "N", env)?,
            (None, None) => {
                return Err(format!(
                    "cannot resolve MMA contraction N extent for A={a_tensor:?} B={b_tensor:?}: missing from n_extent and B/C tensor_extents"
                ));
            }
        }
    };

    // --- K (contraction inner dimension of A=[..., M, K] and B=[..., N, K]) ---
    let k_ext = if let Some(k) = env.ctx.abi.k_extent {
        if let Some(ref k_end) = source_k_end {
            let resolved_end = resolve_sym_end(k_end);
            let is_operand_k_extent = matches!(
                resolved_end,
                SymExpr::Extent { tensor, .. } if tensor == a_tensor || tensor == b_tensor
            );
            if !is_operand_k_extent && resolved_end != SymExpr::Const(i64::from(k)) {
                return Err(format!(
                    "MMA contraction source reduction end {resolved_end:?} does not match k_extent {k} for A={a_tensor:?} B={b_tensor:?}"
                ));
            }
        }
        ResolvedExtent {
            runtime: b.const_u32(k),
            static_val: Some(k),
        }
    } else {
        let a_k = if a_is_reshaped_rank3 {
            None
        } else {
            tensor_col_ext(a_tensor)
        };
        let b_k = tensor_col_ext(b_tensor);
        if let Some(ref k_end) = source_k_end {
            let resolved_end = resolve_sym_end(k_end);
            for (label, ext) in [("A", a_k), ("B", b_k)] {
                if let Some(ext) = ext {
                    let resolved_ext = resolve_sym_end(ext);
                    if resolved_ext != resolved_end {
                        return Err(format!(
                            "MMA contraction source reduction end {resolved_end:?} does not match physical {label} K extent {resolved_ext:?} for A={a_tensor:?} B={b_tensor:?}"
                        ));
                    }
                }
            }
        }
        match (a_k, b_k) {
            (Some(ext), other) => {
                check_consistent("K", ext, other)?;
                eval_resolved_sym_extent(b, ext, "K", env)?
            }
            (None, Some(ext)) => eval_resolved_sym_extent(b, ext, "K", env)?,
            (None, None) => {
                return Err(format!(
                    "cannot resolve MMA contraction K extent for A={a_tensor:?} B={b_tensor:?}: missing from k_extent and A/B tensor_extents"
                ));
            }
        }
    };

    Ok((m_ext, n_ext, k_ext))
}

/// Resolve `B`'s physical row count for quantized addressing.
///
/// For matrix-planar formats whose plane offsets depend on `B`'s physical row count
/// (`AddrParam::N`), this NEVER substitutes logical output `C.N`: it resolves `B`'s
/// own row extent from `tensor_extents` (if in scope) or its bound physical extent
/// word `extent_params[(b_tensor, row_axis)]`, and fails closed (`Err`) otherwise.
/// For row-interleaved formats whose within-matrix plane offsets are independent of `N`,
/// logical `n_ext` is returned when `B`'s own row extent is not separately bound.
fn resolve_b_physical_n_ext<B: SimtBuilder>(
    b: &B,
    contract_map: Option<&seismic_schedule::ContractionMap>,
    b_tensor: TensorId,
    b_format: &OperandFormat,
    logical_n_ext: ResolvedExtent<B>,
    env: &LowerEnv<'_, B>,
) -> Result<ResolvedExtent<B>, String> {
    if let Some(map) = contract_map {
        if map.b_tensor != b_tensor {
            return Err(format!("MMA weight {b_tensor:?} disagrees with committed operand {:?}", map.b_tensor));
        }
        if let Some(ref b_n) = map.b_physical_n {
            if sym_expr_in_scope(b_n, env) {
                return eval_resolved_sym_extent(b, b_n, "B_physical_N", env);
            }
        }
        if let Some(row_axis) = map.b_physical_n_axis {
            if let Some(&word_idx) = env.ctx.abi.extent_params.get(&(b_tensor, row_axis)) {
                return Ok(ResolvedExtent {
                    runtime: b.load_param_u32(word_idx),
                    static_val: None,
                });
            }
        }
    }
    if let Some(exts) = env.ctx.abi.tensor_extents.get(&b_tensor) {
        if exts.len() >= 2 {
            let row_axis = exts.len() - 2;
            let b_n = &exts[row_axis];
            if sym_expr_in_scope(b_n, env) {
                return eval_resolved_sym_extent(b, b_n, "B_physical_N", env);
            }
            if let Some(&word_idx) = env.ctx.abi.extent_params.get(&(b_tensor, row_axis)) {
                return Ok(ResolvedExtent {
                    runtime: b.load_param_u32(word_idx),
                    static_val: None,
                });
            }
        }
    } else if let Some(&word_idx) = env.ctx.abi.extent_params.get(&(b_tensor, 0)) {
        let has_higher_axis = env
            .ctx
            .abi
            .extent_params
            .keys()
            .any(|&(t, axis)| t == b_tensor && axis >= 2);
        if !has_higher_axis {
            return Ok(ResolvedExtent {
                runtime: b.load_param_u32(word_idx),
                static_val: None,
            });
        }
    }
    let plan = b_format.physical_address_plan()?;
    if plan.plane_offsets_depend_on_n() {
        return Err(format!(
            "cannot resolve physical row extent N for planar quantized tensor {b_tensor:?} ('{}'): \
             B's row extent is not in scope and no physical extent word is bound; \
             refusing to substitute logical output C.N",
            b_format.name()
        ));
    }
    Ok(logical_n_ext)
}

/// Compute a 64-bit row byte stride `extent * elem_bytes` without ever narrowing
/// `extent * elem_bytes` through 32-bit multiplication.
fn stride_bytes_simt64<B: SimtBuilder>(
    b: &B,
    ext: ResolvedExtent<B>,
    elem_bytes: u32,
) -> SimtVal64<B> {
    match ext.static_val {
        Some(v) => SimtVal64::Const(u64::from(v) * u64::from(elem_bytes)),
        None => SimtVal64::U64(b.mul_wide_u32(ext.runtime, b.const_u32(elem_bytes))),
    }
}

/// Compute a 64-bit physical K-row byte stride `ceil(K / elems_per_block) * bytes_per_block`
/// without ever wrapping in 32-bit addition or multiplication.
fn physical_k_bytes_simt64<B: SimtBuilder>(
    b: &B,
    k_ext: ResolvedExtent<B>,
    elems_per_block: u32,
    bytes_per_block: u32,
) -> SimtVal64<B> {
    let epb = elems_per_block.max(1);
    let bpb = bytes_per_block.max(1);
    if let Some(k_val) = k_ext.static_val {
        return SimtVal64::Const(physical_k_bytes_u64(k_val, elems_per_block, bytes_per_block));
    }
    if epb == 1 {
        return if bpb == 1 {
            SimtVal64::U32(k_ext.runtime)
        } else {
            SimtVal64::U64(b.mul_wide_u32(k_ext.runtime, b.const_u32(bpb)))
        };
    }
    // Widen `k` to u64 BEFORE adding `epb - 1` so `K = u32::MAX` never wraps in u32.
    let k_u64 = b.cvt_u32_to_u64(k_ext.runtime);
    let num_u64 = b.add_base_u64(k_u64, b.const_u64(u64::from(epb - 1)));
    let blocks_u64 = b.div_u64(num_u64, b.const_u64(u64::from(epb)));
    if bpb == 1 {
        SimtVal64::U64(blocks_u64)
    } else {
        // For epb >= 2 and k <= u32::MAX, ceil(k / epb) <= 2^31 <= u32::MAX.
        let blocks_u32 = b.cvt_u64_to_u32(blocks_u64);
        SimtVal64::U64(b.mul_wide_u32(blocks_u32, b.const_u32(bpb)))
    }
}

/// Compute `ceil(val / divisor)` as `B::U32` without overflowing `u32` on
/// `val + (divisor - 1)`. For `divisor >= 2` and any `val <= u32::MAX`,
/// `ceil(val / divisor) <= 2^31 <= u32::MAX`, so the result is always exact.
fn ceil_div_const_u32<B: SimtBuilder>(b: &B, val: ResolvedExtent<B>, divisor: u32) -> B::U32 {
    let div = divisor.max(1);
    if let Some(v) = val.static_val {
        return b.const_u32(v.div_ceil(div));
    }
    if div == 1 {
        return val.runtime;
    }
    let num64 = b.add_base_u64(b.cvt_u32_to_u64(val.runtime), b.const_u64(u64::from(div - 1)));
    b.cvt_u64_to_u32(b.div_u64(num64, b.const_u64(u64::from(div))))
}

/// Stage one 2D tile `(tile_rows x row_tile_bytes)` from a strided global matrix
/// Physical copy instruction mode for `emit_tile_stage_copy`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TileStageCopyMode {
    /// 16-byte `cp.async.cg.shared.global` (CUDA SM80+, 16-byte aligned).
    CpAsync16,
    /// 16-byte coalesced `ld_global_v4_u32` + 4× `st_shared_u32` (16-byte aligned).
    Vector16,
    /// A dense quad of raw halfwords. Check the actual row address and live
    /// extent before issuing an 8-byte load, including on padded views.
    HalfwordQuad,
    /// 4-byte `ld_global_u32` + `st_shared_u32` fallback (4-byte aligned).
    Scalar4,
}

impl TileStageCopyMode {
    fn select(use_cp_async: bool, aligned_16b: bool) -> Self {
        if use_cp_async && aligned_16b {
            Self::CpAsync16
        } else if aligned_16b {
            Self::Vector16
        } else {
            Self::Scalar4
        }
    }

    fn copy_width(self) -> u32 {
        match self {
            Self::CpAsync16 | Self::Vector16 => 16,
            Self::HalfwordQuad => 8,
            Self::Scalar4 => 4,
        }
    }

    fn uses_cp_async(self) -> bool {
        matches!(self, Self::CpAsync16)
    }
}

/// Alignment guarantee for global rows in `emit_tile_stage_copy`.
#[derive(Debug)]
pub(super) enum RowAlign4<B: SimtBuilder> {
    /// Every row base and K-tile byte offset is statically 4-byte aligned.
    Aligned,
    /// Rows may be 2-byte aligned (e.g. static odd-K dense F16 where odd rows start at 2 mod 4).
    Unaligned2B,
    /// Runtime predicate: `true` iff every row base is 4-byte aligned.
    Dynamic(B::Pred),
}

impl<B: SimtBuilder> Clone for RowAlign4<B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: SimtBuilder> Copy for RowAlign4<B> {}

/// Emit a cooperative CTA tile copy from global memory
/// (`global_rows x global_row_stride_bytes`) into shared memory using live per-row
/// bounds (`cta_row_origin + row_in_tile < global_rows`), per-row byte bounds
/// (`byte_in_row + copy_width <= row_tile_bytes`), optional per-tile live K-byte
/// bounds (`live_k_bytes`), and 2-byte-aligned fallback when rows may start at `2 mod 4`.
///
/// Uses `cp.async.cg.shared.global` (16-byte) for `CpAsync16`, 128-bit coalesced
/// `ld_global_v4_u32` + 4× `st_shared_u32` for `Vector16` (16-byte aligned on
/// Metal / Vulkan / non-cp.async backends), and falls back to 4-byte-aligned
/// `ld_global_u32` / 2-byte-aligned `ld_global_u16` + SMEM store (with zero-fill
/// for OOB tail rows and partial K-tail bytes) for 4-byte/2-byte-aligned formats.
///
/// When `smem_k_substeps > 1`, global rows are still read contiguously along K
/// (100% coalesced), while SMEM writes are laid out K-substep-major as
/// `[ks in 0..smem_k_substeps][row in 0..smem_rows][sub_row_bytes]` so each
/// substep is a contiguous `[smem_rows, mma_k]` tile for `ldmatrix_x4` /
/// `OpCooperativeMatrixLoadKHR` / Metal NAX & `simdgroup_load`.
/// Register-buffered 16-byte tile chunk loaded from global memory before MMA
/// and stored into shared memory after MMA on non-`cp.async` GPUs.
/// Compiled GF(2) SMEM XOR swizzle extracted from `seismic_operand::layout::LinearLayoutF2`:
/// `swizzled_byte_in_sub = byte_in_sub ^ (((row >> row_shift) & chunk_mask) << atom_shift)`.
///
/// Bijective on `[0, sub_row_bytes)` whenever `sub_row_bytes` is a multiple of
/// `((chunk_mask + 1) << atom_shift)`, ensuring zero out-of-bounds aliasing and
/// symmetric round-trip between SMEM staging stores and SMEM fragment loads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SmemXorSwizzleSpec {
    /// Right-shift applied to `row` before masking.
    pub(super) row_shift: u32,
    /// Bitmask `(1 << swizzle_bits) - 1` applied to `(row >> row_shift)`.
    pub(super) chunk_mask: u32,
    /// Log2 of the swizzle atom size in bytes (4 for 16B `cp.async`/`ldmatrix` chunks,
    /// 2 for 4B word swizzle).
    pub(super) atom_shift: u32,
}

impl SmemXorSwizzleSpec {
    /// Extract an exact GF(2) XOR swizzle from a bijective [`seismic_operand::LinearLayoutF2`]
    /// for a SMEM substep tile of `(sub_row_bytes, smem_sub_row_bytes)` at `atom_bytes`
    /// granularity (`4` or `16`). Returns `None` for identity or incompatible layouts.
    pub(super) fn from_linear_layout(
        layout: &seismic_operand::LinearLayoutF2,
        sub_row_bytes: u32,
        smem_sub_row_bytes: u32,
        atom_bytes: u32,
    ) -> Option<Self> {
        if !atom_bytes.is_power_of_two() || atom_bytes == 0 || sub_row_bytes % atom_bytes != 0 {
            return None;
        }
        let cols = sub_row_bytes / atom_bytes;
        let max_col_bits = cols.trailing_zeros();
        if max_col_bits == 0 {
            return None;
        }
        let n = layout.in_bits() as usize;
        if n == 0 || layout.out_bits() as usize != n || layout.invert().is_none() {
            return None;
        }
        let bases = layout.bases();
        // Leading identity basis vectors `bases[c] == (1 << c)` form the column domain.
        let mut col_bits = 0usize;
        while col_bits < n && bases[col_bits] == (1u64 << col_bits) {
            col_bits += 1;
        }
        if col_bits == 0 || col_bits == n {
            // Identity layout (no row-to-column XOR) or non-standard leading basis.
            return None;
        }
        let col_domain_mask = (1u64 << col_bits) - 1;
        let row_bits = n - col_bits;
        let mut r_start: Option<usize> = None;
        let mut layout_swizzle_bits = 0u32;
        for r in 0..row_bits {
            let row_xor = bases[col_bits + r] & col_domain_mask;
            match r_start {
                None => {
                    if row_xor == 1u64 {
                        r_start = Some(r);
                        layout_swizzle_bits = 1;
                    }
                }
                Some(start) => {
                    let expected = 1u64 << (r - start);
                    if row_xor == expected {
                        layout_swizzle_bits += 1;
                    } else {
                        break;
                    }
                }
            }
        }
        let r_start = r_start? as u32;
        let atom_shift = atom_bytes.trailing_zeros();
        // For power-of-two unpadded SMEM rows narrower than one 32-bank × 4B (128B)
        // bank cycle, shift `row` by `7 - log2(smem_sub_row_bytes)` when the layout
        // specifies a generic 0-shift XOR swizzle so every 8-row `ldmatrix` phase
        // maps onto 8 distinct 16B bank groups (1-way conflict-free).
        let row_shift = if r_start == 0 && atom_bytes == 16 && smem_sub_row_bytes.is_power_of_two()
        {
            7u32.saturating_sub(smem_sub_row_bytes.trailing_zeros())
        } else {
            r_start
        };
        let swizzle_bits = layout_swizzle_bits
            .min(max_col_bits)
            .min(7u32.saturating_sub(atom_shift));
        if swizzle_bits == 0 {
            return None;
        }
        Some(Self {
            row_shift,
            chunk_mask: (1u32 << swizzle_bits) - 1,
            atom_shift,
        })
    }

    /// Pure host-side evaluation of the exact byte-in-substep XOR swizzle.
    #[cfg(test)]
    #[inline]
    pub(super) const fn apply_u32(self, row: u32, byte_in_sub: u32) -> u32 {
        byte_in_sub ^ (((row >> self.row_shift) & self.chunk_mask) << self.atom_shift)
    }

    /// Emit SIMT bitwise XOR swizzle `byte_in_sub ^ (((row >> row_shift) & chunk_mask) << atom_shift)`.
    pub(super) fn swizzle_byte_in_sub<B: SimtBuilder>(
        self,
        b: &B,
        row: B::U32,
        byte_in_sub: B::U32,
    ) -> B::U32 {
        let shifted_row = if self.row_shift == 0 {
            row
        } else {
            b.shr_u32(row, b.const_u32(self.row_shift))
        };
        let masked_row = b.and_u32(shifted_row, b.const_u32(self.chunk_mask));
        let xor_bytes = if self.atom_shift == 0 {
            masked_row
        } else {
            b.shl_u32(masked_row, b.const_u32(self.atom_shift))
        };
        b.xor_u32(byte_in_sub, xor_bytes)
    }
}

/// Load one `16 x 32B` MMA A fragment from SMEM into a register-resident
/// [`MmaOperand::OpaqueFragment`] using `ldmatrix.sync.aligned.x4`, applying
/// `smem_swizzle` symmetrically with the SMEM staging store.
#[allow(clippy::too_many_arguments)]
fn load_a_smem_frag_ldmatrix<B: SimtBuilder>(
    b: &B,
    elem_dtype: MatrixElem,
    ks_a_substage_base: B::U32,
    a_sub_row_bytes: u32,
    a_col_k_off: u32,
    m_slice: B::U32,
    m_slice_is_zero: bool,
    mma_m: u32,
    ldm_row: B::U32,
    ldm_col: B::U32,
    smem_swizzle: Option<SmemXorSwizzleSpec>,
) -> Result<MmaOperand<B>, String> {
    if a_sub_row_bytes < 32 || a_sub_row_bytes % 16 != 0 {
        return Err(format!(
            "load_a_smem_frag_ldmatrix requires 16-byte aligned row stride >= 32B, got {a_sub_row_bytes}B"
        ));
    }
    if a_col_k_off % 16 != 0 {
        return Err(format!(
            "load_a_smem_frag_ldmatrix requires 16-byte aligned column offset, got {a_col_k_off}B (0x{a_col_k_off:x})"
        ));
    }
    if let Some(swz) = smem_swizzle {
        if swz.atom_shift < 4 {
            return Err(format!(
                "load_a_smem_frag_ldmatrix requires >= 16B swizzle atom (atom_shift >= 4), got atom_shift={}",
                swz.atom_shift
            ));
        }
    }
    let a_row = if m_slice_is_zero {
        ldm_row
    } else {
        b.add_u32(b.mul_u32(m_slice, b.const_u32(mma_m)), ldm_row)
    };
    let col_byte = if a_col_k_off == 0 {
        ldm_col
    } else {
        b.add_u32(ldm_col, b.const_u32(a_col_k_off))
    };
    let swizzled_col = match smem_swizzle {
        Some(swz) => swz.swizzle_byte_in_sub(b, a_row, col_byte),
        None => col_byte,
    };
    let ldm_addr = b.add_u32(
        ks_a_substage_base,
        b.add_u32(b.mul_u32(a_row, b.const_u32(a_sub_row_bytes)), swizzled_col),
    );
    let words = b.ldmatrix_x4(ldm_addr, false)?;
    Ok(MmaOperand::OpaqueFragment(b.mma_pack_fragment(
        MmaFragRole::A,
        elem_dtype,
        &words,
    )?))
}

/// Pre-load all `n_passes` MMA B fragments (`8 x 32B` each, stored row-major as
/// `[N, K]` in SMEM) into register-resident [`MmaOperand::OpaqueFragment`]s,
/// pairing adjacent B tiles `(2p, 2p+1)` into single `ldmatrix.sync.aligned.x4`
/// loads (`ceil(n_passes / 2)` SMEM loads total) and applying `smem_swizzle`
/// symmetrically with the SMEM staging store.
#[allow(clippy::too_many_arguments)]
fn load_b_smem_frags_ldmatrix<B: SimtBuilder>(
    b: &B,
    elem_dtype: MatrixElem,
    ks_b_substage_base: B::U32,
    b_sub_row_bytes: u32,
    b_col_k_off: u32,
    clamped_n_slices: &[B::U32],
    n_slices_is_one: bool,
    mma_n: u32,
    lane: B::U32,
    smem_swizzle: Option<SmemXorSwizzleSpec>,
) -> Result<Vec<MmaOperand<B>>, String> {
    if b_sub_row_bytes < 32 || b_sub_row_bytes % 16 != 0 {
        return Err(format!(
            "load_b_smem_frags_ldmatrix requires 16-byte aligned row stride >= 32B, got {b_sub_row_bytes}B"
        ));
    }
    if b_col_k_off % 16 != 0 {
        return Err(format!(
            "load_b_smem_frags_ldmatrix requires 16-byte aligned column offset, got {b_col_k_off}B (0x{b_col_k_off:x})"
        ));
    }
    if let Some(swz) = smem_swizzle {
        if swz.atom_shift < 4 {
            return Err(format!(
                "load_b_smem_frags_ldmatrix requires >= 16B swizzle atom (atom_shift >= 4), got atom_shift={}",
                swz.atom_shift
            ));
        }
    }
    let n_passes = clamped_n_slices.len();
    let mut b_frags = Vec::with_capacity(n_passes);
    let b_ldm_row = b.and_u32(lane, b.const_u32(7));
    let b_ldm_col = b.shl_u32(b.and_u32(lane, b.const_u32(8)), b.const_u32(1));
    let col_byte = if b_col_k_off == 0 {
        b_ldm_col
    } else {
        b.add_u32(b_ldm_col, b.const_u32(b_col_k_off))
    };
    let is_hi_half = (n_passes >= 2).then(|| b.cmp_u32(SimtCmp::Ge, lane, b.const_u32(16)));
    let mut np = 0usize;
    while np + 1 < n_passes {
        let ns_even = clamped_n_slices[np];
        let ns_odd = clamped_n_slices[np + 1];
        let ns_lane = b.selp_u32(ns_odd, ns_even, is_hi_half.unwrap());
        let b_row = b.add_u32(b.mul_u32(ns_lane, b.const_u32(mma_n)), b_ldm_row);
        let swizzled_col = match smem_swizzle {
            Some(swz) => swz.swizzle_byte_in_sub(b, b_row, col_byte),
            None => col_byte,
        };
        let ldm_addr = b.add_u32(
            ks_b_substage_base,
            b.add_u32(b.mul_u32(b_row, b.const_u32(b_sub_row_bytes)), swizzled_col),
        );
        let [b0, b1, b2, b3] = b.ldmatrix_x4(ldm_addr, false)?;
        b_frags.push(MmaOperand::OpaqueFragment(b.mma_pack_fragment(
            MmaFragRole::B,
            elem_dtype,
            &[b0, b1],
        )?));
        b_frags.push(MmaOperand::OpaqueFragment(b.mma_pack_fragment(
            MmaFragRole::B,
            elem_dtype,
            &[b2, b3],
        )?));
        np += 2;
    }
    if np < n_passes {
        let ns_last = clamped_n_slices[np];
        let b_row = if n_slices_is_one {
            b_ldm_row
        } else {
            b.add_u32(b.mul_u32(ns_last, b.const_u32(mma_n)), b_ldm_row)
        };
        let swizzled_col = match smem_swizzle {
            Some(swz) => swz.swizzle_byte_in_sub(b, b_row, col_byte),
            None => col_byte,
        };
        let ldm_addr = b.add_u32(
            ks_b_substage_base,
            b.add_u32(b.mul_u32(b_row, b.const_u32(b_sub_row_bytes)), swizzled_col),
        );
        let [b0, b1, _, _] = b.ldmatrix_x4(ldm_addr, false)?;
        b_frags.push(MmaOperand::OpaqueFragment(b.mma_pack_fragment(
            MmaFragRole::B,
            elem_dtype,
            &[b0, b1],
        )?));
    }
    Ok(b_frags)
}

struct RegBufferedChunk<B: SimtBuilder> {
    in_smem: Option<B::Pred>,
    smem_rel_off: B::U32,
    regs: [B::U32; 4],
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_tile_stage_copy<B: SimtBuilder>(
    b: &B,
    tid: B::U32,
    block_threads: u32,
    cta_base: B::U64,
    cta_row_origin: B::U32,
    global_rows: B::U32,
    global_rows_exact_mult: bool,
    tile_rows: u32,
    smem_rows: u32,
    row_tile_bytes: u32,
    smem_k_substeps: u32,
    global_row_stride_bytes64: SimtVal64<B>,
    smem_stage_base: B::U32,
    k_tile_byte_off64: SimtVal64<B>,
    live_k_bytes: Option<B::U32>,
    row_aligned_4b: RowAlign4<B>,
    extra_pred: Option<B::Pred>,
    copy_mode: TileStageCopyMode,
) -> Result<(), String> {
    let sub_row_bytes = row_tile_bytes / smem_k_substeps.max(1);
    emit_tile_stage_copy_padded(
        b,
        tid,
        block_threads,
        cta_base,
        cta_row_origin,
        global_rows,
        global_rows_exact_mult,
        tile_rows,
        smem_rows,
        row_tile_bytes,
        smem_k_substeps,
        sub_row_bytes,
        global_row_stride_bytes64,
        smem_stage_base,
        k_tile_byte_off64,
        live_k_bytes,
        row_aligned_4b,
        extra_pred,
        copy_mode,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn emit_tile_stage_copy_padded<B: SimtBuilder>(
    b: &B,
    tid: B::U32,
    block_threads: u32,
    cta_base: B::U64,
    cta_row_origin: B::U32,
    global_rows: B::U32,
    global_rows_exact_mult: bool,
    tile_rows: u32,
    smem_rows: u32,
    row_tile_bytes: u32,
    smem_k_substeps: u32,
    smem_sub_row_bytes: u32,
    global_row_stride_bytes64: SimtVal64<B>,
    smem_stage_base: B::U32,
    k_tile_byte_off64: SimtVal64<B>,
    live_k_bytes: Option<B::U32>,
    row_aligned_4b: RowAlign4<B>,
    extra_pred: Option<B::Pred>,
    copy_mode: TileStageCopyMode,
    smem_swizzle: Option<SmemXorSwizzleSpec>,
) -> Result<(), String> {
    let copy_width: u32 = copy_mode.copy_width();
    let smem_k_substeps = smem_k_substeps.max(1);
    let sub_row_bytes = row_tile_bytes / smem_k_substeps;
    if smem_k_substeps > 1 && (row_tile_bytes % smem_k_substeps != 0 || sub_row_bytes % copy_width != 0)
    {
        return Err(format!(
            "emit_tile_stage_copy: row_tile_bytes ({row_tile_bytes}) / smem_k_substeps ({smem_k_substeps}) must be divisible by copy_width ({copy_width})"
        ));
    }
    let chunks_per_row = row_tile_bytes.div_ceil(copy_width).max(1);
    let chunks_pow2 = chunks_per_row.next_power_of_two();
    let chunk_shift = chunks_pow2.trailing_zeros();
    let chunk_mask = chunks_pow2 - 1;
    let total_slots = tile_rows * chunks_pow2;
    let passes = total_slots.div_ceil(block_threads.max(1));
    let exact_row_bytes = chunks_per_row == chunks_pow2 && row_tile_bytes % copy_width == 0;
    let sub_stage_bytes = smem_rows * smem_sub_row_bytes;
    let chunks_per_sub = (sub_row_bytes / copy_width).max(1);
    let p_true = b.const_pred(true);
    let zero_u = b.const_u32(0);
    let c2 = b.const_u32(2);
    let c4 = b.const_u32(4);
    let c8 = b.const_u32(8);
    let c12 = b.const_u32(12);
    let c16 = b.const_u32(16);

    for pass in 0..passes {
        let slot = if pass == 0 {
            tid
        } else {
            b.add_u32(tid, b.const_u32(pass * block_threads))
        };
        let row_in_tile = if chunk_shift == 0 {
            slot
        } else {
            b.shr_u32(slot, b.const_u32(chunk_shift))
        };
        let chunk_in_row = if chunk_mask == 0 {
            zero_u
        } else {
            b.and_u32(slot, b.const_u32(chunk_mask))
        };
        let byte_in_row = b.mul_u32(chunk_in_row, b.const_u32(copy_width));
        let full_pass = (pass + 1) * block_threads <= total_slots;
        let in_smem: Option<B::Pred> = {
            let p_rows = if full_pass {
                None
            } else {
                Some(b.cmp_u32(SimtCmp::Lt, row_in_tile, b.const_u32(tile_rows)))
            };
            let p_bytes = if exact_row_bytes {
                None
            } else {
                let byte_end = b.add_u32(byte_in_row, b.const_u32(copy_width));
                Some(b.cmp_u32(SimtCmp::Le, byte_end, b.const_u32(row_tile_bytes)))
            };
            let mut acc = extra_pred;
            for p in [p_rows, p_bytes].into_iter().flatten() {
                acc = Some(match acc {
                    Some(prev) => b.and_pred(prev, p),
                    None => p,
                });
            }
            acc
        };
        let row_live: Option<B::Pred> = if global_rows_exact_mult {
            None
        } else {
            let global_row = b.add_u32(cta_row_origin, row_in_tile);
            Some(b.cmp_u32(SimtCmp::Lt, global_row, global_rows))
        };
        let smem_off = if smem_k_substeps == 1 {
            let swizzled_col = match smem_swizzle {
                Some(swz) => swz.swizzle_byte_in_sub(b, row_in_tile, byte_in_row),
                None => byte_in_row,
            };
            b.add_u32(
                smem_stage_base,
                b.add_u32(
                    b.mul_u32(row_in_tile, b.const_u32(smem_sub_row_bytes)),
                    swizzled_col,
                ),
            )
        } else {
            let (ks, byte_in_sub) = if chunks_per_sub == 1 {
                (chunk_in_row, zero_u)
            } else if chunks_per_sub.is_power_of_two() {
                let sh = chunks_per_sub.trailing_zeros();
                let ks = b.shr_u32(chunk_in_row, b.const_u32(sh));
                let c_in_sub = b.and_u32(chunk_in_row, b.const_u32(chunks_per_sub - 1));
                (ks, b.mul_u32(c_in_sub, b.const_u32(copy_width)))
            } else {
                let cps_u = b.const_u32(chunks_per_sub);
                let ks = b.cvt_u64_to_u32(b.div_u64(
                    b.cvt_u32_to_u64(chunk_in_row),
                    b.const_u64(u64::from(chunks_per_sub)),
                ));
                let c_in_sub = b.rem_u32(chunk_in_row, cps_u);
                (ks, b.mul_u32(c_in_sub, b.const_u32(copy_width)))
            };
            let ks_off = b.mul_u32(ks, b.const_u32(sub_stage_bytes));
            let row_off = b.mul_u32(row_in_tile, b.const_u32(smem_sub_row_bytes));
            let inner = if chunks_per_sub == 1 && smem_swizzle.is_none() {
                row_off
            } else {
                let swizzled_col = match smem_swizzle {
                    Some(swz) => swz.swizzle_byte_in_sub(b, row_in_tile, byte_in_sub),
                    None => byte_in_sub,
                };
                b.add_u32(row_off, swizzled_col)
            };
            b.add_u32(smem_stage_base, b.add_u32(ks_off, inner))
        };
        let row_delta64 = mul_simt64(b, SimtVal64::U32(row_in_tile), global_row_stride_bytes64)?;
        let row_and_k_delta64 = add_simt64(b, row_delta64, k_tile_byte_off64)?;
        let g_row_base = b.add_base_u64(cta_base, row_and_k_delta64.into_u64(b));
        match copy_mode {
            TileStageCopyMode::CpAsync16 => {
                // `in_smem` gates the SMEM destination so OOB slots never issue a
                // `cp.async` write (even zero-filled); `row_live && k_live` gates
                // the global source transfer so OOB rows and K-tail chunks zero-fill
                // via `cp.async(..., src_size = pred ? 16 : 0)`.
                let emit_cp_async = |b: &B| -> Result<(), String> {
                    let k_live = live_k_bytes
                        .map(|lb| b.cmp_u32(SimtCmp::Le, b.add_u32(byte_in_row, c16), lb));
                    let src_live = match (row_live, k_live) {
                        (Some(r), Some(k)) => b.and_pred(r, k),
                        (Some(r), None) => r,
                        (None, Some(k)) => k,
                        (None, None) => p_true,
                    };
                    b.cp_async_g2s_16b(
                        smem_off,
                        crate::Window16B::verified(g_row_base, byte_in_row, "tile_stage_cp_async"),
                        src_live,
                    )
                };
                match in_smem {
                    Some(p) => b.if_else(p, emit_cp_async, |_| Ok(()))?,
                    None => emit_cp_async(b)?,
                }
            }
            TileStageCopyMode::Vector16 => {
                let emit_16b = |b: &B| -> Result<(), String> {
                    let chunk_live: Option<B::Pred> = {
                        let p_bytes = live_k_bytes.map(|lb| {
                            b.cmp_u32(SimtCmp::Le, b.add_u32(byte_in_row, c16), lb)
                        });
                        match (row_live, p_bytes) {
                            (Some(a), Some(c)) => Some(b.and_pred(a, c)),
                            (Some(a), None) => Some(a),
                            (None, Some(c)) => Some(c),
                            (None, None) => None,
                        }
                    };
                    match chunk_live {
                        Some(cl) => b.if_else(
                            cl,
                            |b| {
                                let v = b.ld_global_v4_u32_with_mode(
                                    crate::Window16B::verified(
                                        g_row_base,
                                        byte_in_row,
                                        "tile_stage_vec16_pred",
                                    ),
                                    seismic_schedule::AccessMode::RetainHint,
                                );
                                b.st_shared_u32(smem_off, v[0]);
                                b.st_shared_u32(b.add_u32(smem_off, c4), v[1]);
                                b.st_shared_u32(b.add_u32(smem_off, c8), v[2]);
                                b.st_shared_u32(b.add_u32(smem_off, c12), v[3]);
                                Ok(())
                            },
                            |b| {
                                b.st_shared_u32(smem_off, zero_u);
                                b.st_shared_u32(b.add_u32(smem_off, c4), zero_u);
                                b.st_shared_u32(b.add_u32(smem_off, c8), zero_u);
                                b.st_shared_u32(b.add_u32(smem_off, c12), zero_u);
                                Ok(())
                            },
                        ),
                        None => {
                            let v = b.ld_global_v4_u32_with_mode(
                                crate::Window16B::verified(
                                    g_row_base,
                                    byte_in_row,
                                    "tile_stage_vec16_unpred",
                                ),
                                seismic_schedule::AccessMode::RetainHint,
                            );
                            b.st_shared_u32(smem_off, v[0]);
                            b.st_shared_u32(b.add_u32(smem_off, c4), v[1]);
                            b.st_shared_u32(b.add_u32(smem_off, c8), v[2]);
                            b.st_shared_u32(b.add_u32(smem_off, c12), v[3]);
                            Ok(())
                        }
                    }
                };
                match in_smem {
                    Some(p) => b.if_else(p, emit_16b, |_| Ok(()))?,
                    None => emit_16b(b)?,
                }
            }
            TileStageCopyMode::HalfwordQuad => {
                // The chunk and K substep are multiples of eight. g_row_base
                // includes the view, group, row pitch and K-tile displacement.
                let aligned = b.cmp_u32(
                    SimtCmp::Eq,
                    b.and_u32(b.cvt_u64_to_u32(g_row_base), b.const_u32(7)),
                    zero_u,
                );
                let mut full = aligned;
                if let Some(rows) = row_live {
                    full = b.and_pred(full, rows);
                }
                if let Some(live) = live_k_bytes {
                    let end = b.add_u32(byte_in_row, c8);
                    full = b.and_pred(full, b.cmp_u32(SimtCmp::Le, end, live));
                }
                let emit_quad = |b: &B| {
                    let hi = b.add_u32(smem_off, c4);
                    b.if_else(
                        full,
                        |b| {
                            let [lo_word, hi_word] = b.ld_global_v2_u32(g_row_base, byte_in_row, false);
                            b.st_shared_u32(smem_off, lo_word);
                            b.st_shared_u32(hi, hi_word);
                            Ok(())
                        },
                        |b| {
                            // Copy bits directly, including signed zeros and NaN payloads.
                            // A padded stride says nothing about the final live halfword.
                            b.st_shared_u32(smem_off, zero_u);
                            b.st_shared_u32(hi, zero_u);
                            let copy_row = |b: &B| -> Result<(), String> {
                                for delta in [0, 2, 4, 6] {
                                    let offset = b.const_u32(delta);
                                    let src = b.add_u32(byte_in_row, offset);
                                    let copy_half = |b: &B| {
                                        let half = b.ld_global_u16(g_row_base, src);
                                        b.st_shared_u16(b.add_u32(smem_off, offset), half)
                                    };
                                    if let Some(live) = live_k_bytes {
                                        let valid = b.cmp_u32(SimtCmp::Lt, src, live);
                                        b.if_else(valid, copy_half, |_| Ok(()))?;
                                    } else {
                                        copy_half(b)?;
                                    }
                                }
                                Ok(())
                            };
                            match row_live {
                                Some(p) => b.if_else(p, copy_row, |_| Ok(())),
                                None => copy_row(b),
                            }
                        },
                    )
                };
                match in_smem {
                    Some(p) => b.if_else(p, emit_quad, |_| Ok(()))?,
                    None => emit_quad(b)?,
                }
            }
            TileStageCopyMode::Scalar4 => {
                let emit_aligned_u32 = |b: &B| -> Result<(), String> {
                    let word = b.ld_global_u32(g_row_base, byte_in_row, false);
                    b.st_shared_u32(smem_off, word);
                    Ok(())
                };
                let emit_u16_pair = |b: &B| -> Result<(), String> {
                    let h0 = b.ld_global_u16(g_row_base, byte_in_row);
                    let h1 = b.ld_global_u16(g_row_base, b.add_u32(byte_in_row, c2));
                    b.st_shared_u16(smem_off, h0)?;
                    b.st_shared_u16(b.add_u32(smem_off, c2), h1)?;
                    Ok(())
                };
                let emit_u16_single_zero_hi = |b: &B| -> Result<(), String> {
                    b.st_shared_u32(smem_off, zero_u);
                    let h0 = b.ld_global_u16(g_row_base, byte_in_row);
                    b.st_shared_u16(smem_off, h0)?;
                    Ok(())
                };
                let emit_full_word = |b: &B| -> Result<(), String> {
                    match row_aligned_4b {
                        RowAlign4::Aligned => emit_aligned_u32(b),
                        RowAlign4::Unaligned2B => emit_u16_pair(b),
                        RowAlign4::Dynamic(is_aligned) => {
                            b.if_else(is_aligned, emit_aligned_u32, emit_u16_pair)
                        }
                    }
                };
                let emit_live_row_word = |b: &B| -> Result<(), String> {
                    match live_k_bytes {
                        None => emit_full_word(b),
                        Some(live_b) => {
                            let full_word =
                                b.cmp_u32(SimtCmp::Le, b.add_u32(byte_in_row, c4), live_b);
                            b.if_else(full_word, emit_full_word, |b| {
                                if matches!(row_aligned_4b, RowAlign4::Aligned) {
                                    b.st_shared_u32(smem_off, zero_u);
                                    Ok(())
                                } else {
                                    let half_word = b.cmp_u32(
                                        SimtCmp::Le,
                                        b.add_u32(byte_in_row, c2),
                                        live_b,
                                    );
                                    b.if_else(half_word, emit_u16_single_zero_hi, |b| {
                                        b.st_shared_u32(smem_off, zero_u);
                                        Ok(())
                                    })
                                }
                            })
                        }
                    }
                };
                let emit_4b = |b: &B| -> Result<(), String> {
                    match row_live {
                        Some(rl) => b.if_else(rl, emit_live_row_word, |b| {
                            b.st_shared_u32(smem_off, zero_u);
                            Ok(())
                        }),
                        None => emit_live_row_word(b),
                    }
                };
                match in_smem {
                    Some(p) => b.if_else(p, emit_4b, |_| Ok(()))?,
                    None => emit_4b(b)?,
                }
            }
        }
    }
    Ok(())
}

/// First half of register-buffered tile staging on non-`cp.async` GPUs:
/// issue global 16-byte loads into thread-local registers before MMA so global
/// load latency overlaps with MMA compute instead of stalling on `vmcnt(0)`.
#[allow(clippy::too_many_arguments)]
fn emit_tile_stage_load_regs<B: SimtBuilder>(
    b: &B,
    tid: B::U32,
    block_threads: u32,
    cta_base: B::U64,
    cta_row_origin: B::U32,
    global_rows: B::U32,
    global_rows_exact_mult: bool,
    tile_rows: u32,
    smem_rows: u32,
    row_tile_bytes: u32,
    smem_k_substeps: u32,
    smem_sub_row_bytes: u32,
    global_row_stride_bytes64: SimtVal64<B>,
    k_tile_byte_off64: SimtVal64<B>,
    live_k_bytes: Option<B::U32>,
    extra_pred: Option<B::Pred>,
    smem_swizzle: Option<SmemXorSwizzleSpec>,
) -> Result<Vec<RegBufferedChunk<B>>, String> {
    let copy_width = 16u32;
    let smem_k_substeps = smem_k_substeps.max(1);
    let sub_row_bytes = row_tile_bytes / smem_k_substeps;
    let chunks_per_row = row_tile_bytes.div_ceil(copy_width).max(1);
    let chunks_pow2 = chunks_per_row.next_power_of_two();
    let chunk_shift = chunks_pow2.trailing_zeros();
    let chunk_mask = chunks_pow2 - 1;
    let total_slots = tile_rows * chunks_pow2;
    let passes = total_slots.div_ceil(block_threads.max(1));
    let exact_row_bytes = chunks_per_row == chunks_pow2 && row_tile_bytes % copy_width == 0;
    let sub_stage_bytes = smem_rows * smem_sub_row_bytes;
    let chunks_per_sub = (sub_row_bytes / copy_width).max(1);
    let zero_u = b.const_u32(0);
    let c16 = b.const_u32(16);

    let mut chunks = Vec::with_capacity(passes as usize);
    for pass in 0..passes {
        let slot = if pass == 0 {
            tid
        } else {
            b.add_u32(tid, b.const_u32(pass * block_threads))
        };
        let row_in_tile = if chunk_shift == 0 {
            slot
        } else {
            b.shr_u32(slot, b.const_u32(chunk_shift))
        };
        let chunk_in_row = if chunk_mask == 0 {
            zero_u
        } else {
            b.and_u32(slot, b.const_u32(chunk_mask))
        };
        let byte_in_row = b.mul_u32(chunk_in_row, c16);
        let full_pass = (pass + 1) * block_threads <= total_slots;
        let in_smem: Option<B::Pred> = {
            let p_rows = if full_pass {
                None
            } else {
                Some(b.cmp_u32(SimtCmp::Lt, row_in_tile, b.const_u32(tile_rows)))
            };
            let p_bytes = if exact_row_bytes {
                None
            } else {
                let byte_end = b.add_u32(byte_in_row, c16);
                Some(b.cmp_u32(SimtCmp::Le, byte_end, b.const_u32(row_tile_bytes)))
            };
            let mut acc = extra_pred;
            for p in [p_rows, p_bytes].into_iter().flatten() {
                acc = Some(match acc {
                    Some(prev) => b.and_pred(prev, p),
                    None => p,
                });
            }
            acc
        };
        let row_live: Option<B::Pred> = if global_rows_exact_mult {
            None
        } else {
            let global_row = b.add_u32(cta_row_origin, row_in_tile);
            Some(b.cmp_u32(SimtCmp::Lt, global_row, global_rows))
        };
        let smem_rel_off = if smem_k_substeps == 1 {
            let swizzled_col = match smem_swizzle {
                Some(swz) => swz.swizzle_byte_in_sub(b, row_in_tile, byte_in_row),
                None => byte_in_row,
            };
            b.add_u32(
                b.mul_u32(row_in_tile, b.const_u32(smem_sub_row_bytes)),
                swizzled_col,
            )
        } else {
            let (ks, byte_in_sub) = if chunks_per_sub == 1 {
                (chunk_in_row, zero_u)
            } else if chunks_per_sub.is_power_of_two() {
                let sh = chunks_per_sub.trailing_zeros();
                let ks = b.shr_u32(chunk_in_row, b.const_u32(sh));
                let c_in_sub = b.and_u32(chunk_in_row, b.const_u32(chunks_per_sub - 1));
                (ks, b.mul_u32(c_in_sub, c16))
            } else {
                let cps_u = b.const_u32(chunks_per_sub);
                let ks = b.cvt_u64_to_u32(b.div_u64(
                    b.cvt_u32_to_u64(chunk_in_row),
                    b.const_u64(u64::from(chunks_per_sub)),
                ));
                let c_in_sub = b.rem_u32(chunk_in_row, cps_u);
                (ks, b.mul_u32(c_in_sub, c16))
            };
            let ks_off = b.mul_u32(ks, b.const_u32(sub_stage_bytes));
            let row_off = b.mul_u32(row_in_tile, b.const_u32(smem_sub_row_bytes));
            let inner = if chunks_per_sub == 1 && smem_swizzle.is_none() {
                row_off
            } else {
                let swizzled_col = match smem_swizzle {
                    Some(swz) => swz.swizzle_byte_in_sub(b, row_in_tile, byte_in_sub),
                    None => byte_in_sub,
                };
                b.add_u32(row_off, swizzled_col)
            };
            b.add_u32(ks_off, inner)
        };
        let row_delta64 = mul_simt64(b, SimtVal64::U32(row_in_tile), global_row_stride_bytes64)?;
        let row_and_k_delta64 = add_simt64(b, row_delta64, k_tile_byte_off64)?;
        let g_row_base = b.add_base_u64(cta_base, row_and_k_delta64.into_u64(b));
        let p_k_live = live_k_bytes.map(|lb| b.cmp_u32(SimtCmp::Le, b.add_u32(byte_in_row, c16), lb));
        let mut load_pred: Option<B::Pred> = in_smem;
        for p in [row_live, p_k_live].into_iter().flatten() {
            load_pred = Some(match load_pred {
                Some(prev) => b.and_pred(prev, p),
                None => p,
            });
        }
        let regs = match load_pred {
            None => b.ld_global_v4_u32_with_mode(
                crate::Window16B::verified(g_row_base, byte_in_row, "tile_stage_reg_unpred"),
                seismic_schedule::AccessMode::RetainHint,
            ),
            Some(lp) => {
                let r0 = b.alloc_u32(zero_u);
                let r1 = b.alloc_u32(zero_u);
                let r2 = b.alloc_u32(zero_u);
                let r3 = b.alloc_u32(zero_u);
                b.if_else(
                    lp,
                    |b| {
                        let v = b.ld_global_v4_u32_with_mode(
                            crate::Window16B::verified(
                                g_row_base,
                                byte_in_row,
                                "tile_stage_reg_pred",
                            ),
                            seismic_schedule::AccessMode::RetainHint,
                        );
                        b.assign_u32(r0, v[0]);
                        b.assign_u32(r1, v[1]);
                        b.assign_u32(r2, v[2]);
                        b.assign_u32(r3, v[3]);
                        Ok(())
                    },
                    |_| Ok(()),
                )?;
                [r0, r1, r2, r3]
            }
        };
        chunks.push(RegBufferedChunk {
            in_smem,
            smem_rel_off,
            regs,
        });
    }
    Ok(chunks)
}

/// Second half of register-buffered tile staging: commit previously loaded
/// registers into `smem_stage_base` after MMA finishes consuming `read_stage`.
fn emit_tile_stage_store_regs<B: SimtBuilder>(
    b: &B,
    smem_stage_base: B::U32,
    chunks: &[RegBufferedChunk<B>],
) -> Result<(), String> {
    let c4 = b.const_u32(4);
    let c8 = b.const_u32(8);
    let c12 = b.const_u32(12);
    for chunk in chunks {
        let smem_off = b.add_u32(smem_stage_base, chunk.smem_rel_off);
        let emit_store = |b: &B| -> Result<(), String> {
            b.st_shared_u32(smem_off, chunk.regs[0]);
            b.st_shared_u32(b.add_u32(smem_off, c4), chunk.regs[1]);
            b.st_shared_u32(b.add_u32(smem_off, c8), chunk.regs[2]);
            b.st_shared_u32(b.add_u32(smem_off, c12), chunk.regs[3]);
            Ok(())
        };
        match chunk.in_smem {
            Some(p) => b.if_else(p, emit_store, |_| Ok(()))?,
            None => emit_store(b)?,
        }
    }
    Ok(())
}

/// Physical staging layout for one prefill MMA operand (A or B), derived from
/// `OperandFormat::resident_row_geometry` when resident `PackedRows`, or from
/// interleaved block/dense geometry otherwise.
/// Dense source-to-MMA float conversion metadata for `PrefillOperandKind::Interleaved`
/// when a dense operand's storage `DType` differs from the MMA atom's operand width
/// (e.g. `Dense(BF16) -> MatrixElem::F32` on Metal Apple8 `8x8x8 F32` MMA).
#[derive(Clone, Copy)]
pub(super) struct DenseFpCast<B: SimtBuilder> {
    raw_base: B::U64,
    src_dtype: DType,
    dst_elem: MatrixElem,
    src_row_stride_bytes64: SimtVal64<B>,
}

pub(super) enum PrefillOperandKind<B: SimtBuilder> {
    Interleaved {
        smem: B::U32,
        stage_bytes: u32,
        k_tile_bytes: u32,
        smem_sub_row_bytes: u32,
        eff_tile_k: u32,
        k_limit_ext: ResolvedExtent<B>,
        k_row_bytes_exact_mult: bool,
        row_aligned_4b: RowAlign4<B>,
        smem_rows: u32,
        smem_k_substeps: u32,
        row_stride_bytes64: SimtVal64<B>,
        cta_base: B::U64,
        copy_mode: TileStageCopyMode,
        code_off: u32,
        scale_off: u32,
        split_halves: bool,
        elems_per_block: u32,
        bytes_per_block: u32,
        smem_swizzle: Option<SmemXorSwizzleSpec>,
        fp_cast: Option<DenseFpCast<B>>,
    },
    ResidentRows16 {
        smem_code: B::U32,
        code_stage_bytes: u32,
        code_tile_bytes: u32,
        cta_code_base: B::U64,
        smem_scale: B::U32,
        scale_stage_bytes: u32,
        scale_tile_bytes: u32,
        cta_scale_base: B::U64,
        row_stride_bytes: u64,
        code_copy_mode: TileStageCopyMode,
        scale_copy_mode: TileStageCopyMode,
    },
    ResidentMma16 {
        smem_code: B::U32,
        code_stage_bytes: u32,
        code_tile_bytes: u32,
        cta_code_base: B::U64,
        smem_scale: B::U32,
        scale_stage_bytes: u32,
        scale_tile_bytes: u32,
        cta_scale_base: B::U64,
        tile_stride_bytes: u64,
        cta_tiles16: u32,
        cta_tile_origin: B::U32,
        global_tiles16: B::U32,
        global_tiles16_exact: bool,
        packets_per_sb: u32,
        row_groups: u32,
        code_copy_mode: TileStageCopyMode,
        scale_use_cp_async: bool,
    },
}

pub(super) struct PrefillOperandStage<B: SimtBuilder> {
    tile_rows: u32,
    global_rows: B::U32,
    global_rows_exact: bool,
    cta_row_origin: B::U32,
    k_substeps: u32,
    pub(super) kind: PrefillOperandKind<B>,
}

/// Return `true` only when `expr` is statically proven to be a non-negative
/// multiple of `divisor`.
pub(super) fn sym_expr_divisible_by(expr: &SymExpr, divisor: i64) -> bool {
    if divisor <= 1 {
        return true;
    }
    match expr {
        SymExpr::Const(c) => *c >= 0 && (*c % divisor == 0),
        SymExpr::Add(a, b) | SymExpr::Sub(a, b) | SymExpr::Max(a, b) | SymExpr::Min(a, b) => {
            sym_expr_divisible_by(a, divisor) && sym_expr_divisible_by(b, divisor)
        }
        SymExpr::Mul(a, b) => {
            sym_expr_divisible_by(a, divisor) || sym_expr_divisible_by(b, divisor)
        }
        SymExpr::Param(_)
        | SymExpr::Axis(_)
        | SymExpr::Extent { .. }
        | SymExpr::FloorDiv(_, _)
        | SymExpr::CeilDiv(_, _) => false,
    }
}

/// Pure check: return `true` only when the bound view base address of `tensor`
fn sym_expr_proven_align(expr: &SymExpr) -> u32 {
    if sym_expr_divisible_by(expr, 16) {
        16
    } else if sym_expr_divisible_by(expr, 8) {
        8
    } else if sym_expr_divisible_by(expr, 4) {
        4
    } else if sym_expr_divisible_by(expr, 2) {
        2
    } else {
        1
    }
}

/// Pair the binding whose origin must be checked with the actual alignment
/// remaining after workspace placement or the physical view's byte offset.
fn proven_view_alignment<B: SimtBuilder>(
    env: &LowerEnv<'_, B>,
    tensor: TensorId,
) -> Option<(TensorId, u32)> {
    let ctx = env.ctx;
    let origin = ctx.abi.aligned_binding_origin(tensor)?;
    let alignment = if let Some(layout) = env.launch_scratch {
        if let Some(alloc) = layout.placement_for_tensor(tensor) {
            if let Some(gslot) = layout.external_slot_for_alloc(alloc) {
                let slot_align = sym_expr_proven_align(&gslot.byte_offset);
                let arena_align = sym_expr_proven_align(&layout.global_arena_base());
                let priv_align = match &gslot.privatization {
                    ScratchPrivatizationMode::PerCta { .. }
                    | ScratchPrivatizationMode::PerAxis { .. } => {
                        sym_expr_proven_align(&gslot.slice_bytes)
                    }
                    ScratchPrivatizationMode::None
                        if alloc.footprint.scope() == ValueReplicationScope::Cta =>
                    {
                        layout
                            .cta_privatization()
                            .map_or(1, |(_, stride)| sym_expr_proven_align(stride))
                    }
                    ScratchPrivatizationMode::None => 16,
                };
                Some(slot_align.min(arena_align).min(priv_align))
            } else {
                None
            }
        } else if let Some(gslot) = layout.intra_stage_slot_for_tensor(tensor) {
            let slot_align = sym_expr_proven_align(&gslot.byte_offset);
            let priv_align = match &gslot.privatization {
                ScratchPrivatizationMode::None => 16,
                ScratchPrivatizationMode::PerCta { .. }
                | ScratchPrivatizationMode::PerAxis { .. } => {
                    sym_expr_proven_align(&gslot.slice_bytes)
                }
            };
            Some(slot_align.min(priv_align))
        } else {
            None
        }
    } else {
        None
    }
    .unwrap_or_else(|| match ctx.abi.tensor_byte_offsets.get(&tensor) {
        None => 16,
        Some(off) => sym_expr_proven_align(off),
    });
    Some((origin, alignment))
}

/// Return the view's usable alignment without recording a proof obligation.
pub(super) fn tensor_base_align_proven<B: SimtBuilder>(
    env: &LowerEnv<'_, B>,
    tensor: TensorId,
) -> u32 {
    proven_view_alignment(env, tensor).map_or(1, |(_, align)| align)
}

/// Return `true` only when the bound view base address of `tensor` is
/// statically proven 16-byte aligned (does NOT record `used_origin_aligned_16b`).
pub(super) fn tensor_base_aligned_16b_proven<B: SimtBuilder>(
    env: &LowerEnv<'_, B>,
    tensor: TensorId,
) -> bool {
    tensor_base_align_proven(env, tensor) >= 16
}

/// Return `true` only when the bound view base address of `tensor` is
/// statically proven 16-byte aligned (required for 128-bit `Vector16` and
/// `CpAsync16` tile-stage copies), recording `used_origin_aligned_16b` when true.
pub(super) fn tensor_base_aligned_16b<B: SimtBuilder>(
    env: &LowerEnv<'_, B>,
    tensor: TensorId,
) -> bool {
    if let Some((origin, 16)) = proven_view_alignment(env, tensor) {
        env.record_used_origin_aligned_16b(origin);
        return true;
    }
    false
}

/// A load depends both on the bound allocation's origin and on the
/// displacement within that allocation. Record the required origin even
/// when a subview or a per-load displacement reduces the usable width.
pub(super) fn proven_tensor_load_align<B: SimtBuilder>(
    env: &LowerEnv<'_, B>,
    tensor: TensorId,
    relative_align: u32,
) -> u32 {
    if relative_align < 2 {
        return 1;
    }
    let Some((origin, mut a)) = proven_view_alignment(env, tensor) else {
        return 1;
    };
    let mut c = relative_align;
    while c != 0 {
        let t = a % c;
        a = c;
        c = t;
    }
    if a >= 2 {
        env.record_used_origin_aligned_16b(origin);
        a
    } else {
        1
    }
}

impl<B: SimtBuilder> PrefillOperandStage<B> {
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        b: &B,
        label: &str,
        base: B::U64,
        base_aligned_16b: bool,
        cta_row_origin: B::U32,
        global_rows_ext: impl IntoResolvedExtent<B>,
        tile_rows: u32,
        smem_rows: u32,
        eff_tile_k: u32,
        k_limit_ext: impl IntoResolvedExtent<B>,
        k_substeps: u32,
        split_k_substeps_in_smem: bool,
        stage_count: u32,
        use_cp_async: bool,
        min_interleaved_bytes: u32,
        elems_per_block: u32,
        bytes_per_block: u32,
        planes: Option<&BlockPlaneLayout>,
        resident: Option<ResidentRowGeometry>,
    ) -> Result<Self, String> {
        let ctx = LoweringContext::default();
        let env = LowerEnv::<B>::new(&ctx);
        Self::new_with_env(
            b,
            &env,
            label,
            base,
            base_aligned_16b,
            cta_row_origin,
            global_rows_ext,
            tile_rows,
            smem_rows,
            eff_tile_k,
            k_limit_ext,
            k_substeps,
            split_k_substeps_in_smem,
            stage_count,
            use_cp_async,
            min_interleaved_bytes,
            elems_per_block,
            bytes_per_block,
            planes,
            resident,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn new_with_env(
        b: &B,
        env: &LowerEnv<'_, B>,
        label: &str,
        base: B::U64,
        base_aligned_16b: bool,
        cta_row_origin: B::U32,
        global_rows_ext: impl IntoResolvedExtent<B>,
        tile_rows: u32,
        smem_rows: u32,
        eff_tile_k: u32,
        k_limit_ext: impl IntoResolvedExtent<B>,
        k_substeps: u32,
        split_k_substeps_in_smem: bool,
        stage_count: u32,
        use_cp_async: bool,
        min_interleaved_bytes: u32,
        elems_per_block: u32,
        bytes_per_block: u32,
        planes: Option<&BlockPlaneLayout>,
        resident: Option<ResidentRowGeometry>,
        fp_cast: Option<(DType, MatrixElem)>,
        dense_row_bytes: Option<SimtVal64<B>>,
    ) -> Result<Self, String> {
        let global_rows_ext = global_rows_ext.into_resolved(b);
        let k_limit_ext = k_limit_ext.into_resolved(b);
        let global_rows = global_rows_ext.runtime;
        let global_rows_exact = global_rows_ext
            .static_val
            .is_some_and(|v| v % tile_rows == 0);
        let (
            smem_elems_per_block,
            smem_bytes_per_block,
            eff_split_k_substeps_in_smem,
            eff_use_cp_async,
            eff_resident,
        ) = if let Some((_, dst_elem)) = fp_cast {
            let dst_bytes = match dst_elem {
                MatrixElem::F32 | MatrixElem::TF32 => 4u32,
                MatrixElem::F16 | MatrixElem::BF16 => 2u32,
                _ => bytes_per_block.max(1),
            };
            (1u32, dst_bytes, false, false, None)
        } else {
            (
                elems_per_block,
                bytes_per_block,
                split_k_substeps_in_smem,
                use_cp_async,
                resident,
            )
        };
        let phys_layout = seismic_schedule::compute_operand_stage_smem_layout(
            seismic_schedule::PhysicalOperandSmemQuery {
                tile_rows,
                smem_rows,
                eff_tile_k,
                k_substeps,
                split_k_substeps_in_smem: eff_split_k_substeps_in_smem,
                use_cp_async: eff_use_cp_async,
                base_aligned_16b,
                min_interleaved_bytes,
                elems_per_block: smem_elems_per_block,
                bytes_per_block: smem_bytes_per_block,
                resident: eff_resident,
            },
        )?;
        if let Some(geom) = eff_resident {
            use seismic_schedule::planning::contract::ResidentOperandPath;
            match ResidentOperandPath::classify(&geom) {
                Some(ResidentOperandPath::RowMajorSequential) => {
                    let row_stride_bytes = geom.row_stride_bytes;
                    let code_plane_off = geom.code_plane_offset_in_row;
                    let scale_plane_off = geom.scale_plane_offset_in_row;
                    let code_tile_bytes = phys_layout.code_tile_bytes;
                    let scale_tile_bytes = phys_layout.scale_tile_bytes;
                    let code_stage_bytes = phys_layout.code_stage_bytes;
                    let scale_stage_bytes = phys_layout.scale_stage_bytes;
                    let code_id = format!("{label}_code");
                    let scale_id = format!("{label}_scale");
                    let smem_slots = solve_cta_smem_slots(
                        b,
                        env,
                        "contract_pipeline_resident_rows16",
                        &[
                            (&code_id, 16, code_stage_bytes * stage_count),
                            (&scale_id, 16, scale_stage_bytes * stage_count),
                        ],
                    )?;
                    let smem_code = smem_slots[0];
                    let smem_scale = smem_slots[1];
                    let cta_row_delta = mul_simt64(
                        b,
                        SimtVal64::U32(cta_row_origin),
                        SimtVal64::Const(row_stride_bytes),
                    )?;
                    let cta_row_base = b.add_base_u64(base, cta_row_delta.into_u64(b));
                    let cta_code_base = if code_plane_off == 0 {
                        cta_row_base
                    } else {
                        b.add_base_u64(cta_row_base, b.const_u64(code_plane_off))
                    };
                    let cta_scale_base =
                        b.add_base_u64(cta_row_base, b.const_u64(scale_plane_off));
                    let code_copy_mode = TileStageCopyMode::select(
                        use_cp_async,
                        base_aligned_16b
                            && code_tile_bytes % 16 == 0
                            && row_stride_bytes % 16 == 0
                            && code_plane_off % 16 == 0,
                    );
                    let scale_copy_mode = TileStageCopyMode::select(
                        use_cp_async,
                        base_aligned_16b
                            && scale_tile_bytes % 16 == 0
                            && row_stride_bytes % 16 == 0
                            && scale_plane_off % 16 == 0,
                    );
                    return Ok(Self {
                        tile_rows,
                        global_rows,
                        global_rows_exact,
                        cta_row_origin,
                        k_substeps,
                        kind: PrefillOperandKind::ResidentRows16 {
                            smem_code,
                            code_stage_bytes,
                            code_tile_bytes,
                            cta_code_base,
                            smem_scale,
                            scale_stage_bytes,
                            scale_tile_bytes,
                            cta_scale_base,
                            row_stride_bytes,
                            code_copy_mode,
                            scale_copy_mode,
                        },
                    });
                }
                Some(ResidentOperandPath::Mma16Fp4 { packets_per_sb }) => {
                    if tile_rows % 16 != 0 {
                        return Err(format!(
                            "ResidentMma16 prefill operand '{label}' requires tile_rows % 16 == 0, got {tile_rows}"
                        ));
                    }
                    let tile_stride_bytes = geom.tile_stride_bytes;
                    let code_plane_off = geom.code_plane_offset_in_tile;
                    let scale_plane_off = geom.scale_plane_offset_in_tile;
                    let row_groups = u32::try_from(geom.row_groups)
                        .map_err(|_| "resident row_groups exceeds u32".to_string())?;
                    let cta_tiles16 = tile_rows / 16;
                    let code_tile_bytes = phys_layout.code_tile_bytes;
                    let code_copy_mode = TileStageCopyMode::select(
                        use_cp_async,
                        base_aligned_16b
                            && code_tile_bytes % 16 == 0
                            && tile_stride_bytes % 16 == 0
                            && code_plane_off % 16 == 0,
                    );
                    // Single-owner physical SMEM sizing (`Astra md6q9t #5`): consume
                    // `scale_use_cp_async`, `scale_tile_bytes`, `code_stage_bytes`, and
                    // `scale_stage_bytes` verbatim from `compute_operand_stage_smem_layout`.
                    let scale_use_cp_async = phys_layout.scale_use_cp_async;
                    let scale_tile_bytes = phys_layout.scale_tile_bytes;
                    let code_stage_bytes = phys_layout.code_stage_bytes;
                    let scale_stage_bytes = phys_layout.scale_stage_bytes;
                    let code_id = format!("{label}_code");
                    let scale_id = format!("{label}_scale");
                    let smem_slots = solve_cta_smem_slots(
                        b,
                        env,
                        "contract_pipeline_resident_mma16",
                        &[
                            (&code_id, 16, code_stage_bytes * stage_count),
                            (&scale_id, 16, scale_stage_bytes * stage_count),
                        ],
                    )?;
                    let smem_code = smem_slots[0];
                    let smem_scale = smem_slots[1];
                    let cta_tile_origin = b.shr_u32(cta_row_origin, b.const_u32(4));
                    let cta_tile_delta = mul_simt64(
                        b,
                        SimtVal64::U32(cta_tile_origin),
                        SimtVal64::Const(tile_stride_bytes),
                    )?;
                    let cta_tile_base = b.add_base_u64(base, cta_tile_delta.into_u64(b));
                    let cta_code_base = if code_plane_off == 0 {
                        cta_tile_base
                    } else {
                        b.add_base_u64(cta_tile_base, b.const_u64(code_plane_off))
                    };
                    let cta_scale_base =
                        b.add_base_u64(cta_tile_base, b.const_u64(scale_plane_off));
                    let global_tiles16 = ceil_div_const_u32(b, global_rows_ext, 16);
                    let global_tiles16_exact = global_rows_ext
                        .static_val
                        .is_some_and(|v| v.div_ceil(16) % cta_tiles16 == 0);
                    return Ok(Self {
                        tile_rows,
                        global_rows,
                        global_rows_exact,
                        cta_row_origin,
                        k_substeps,
                        kind: PrefillOperandKind::ResidentMma16 {
                            smem_code,
                            code_stage_bytes,
                            code_tile_bytes,
                            cta_code_base,
                            smem_scale,
                            scale_stage_bytes,
                            scale_tile_bytes,
                            cta_scale_base,
                            tile_stride_bytes,
                            cta_tiles16,
                            cta_tile_origin,
                            global_tiles16,
                            global_tiles16_exact,
                            packets_per_sb,
                            row_groups,
                            code_copy_mode,
                            scale_use_cp_async,
                        },
                    });
                }
                None => {}
            }
        }

        let k_tile_bytes_u64 =
            physical_k_bytes_u64(eff_tile_k, smem_elems_per_block, smem_bytes_per_block);
        let k_tile_bytes = u32::try_from(k_tile_bytes_u64).map_err(|_| {
            format!("prefill operand '{label}' k_tile_bytes ({k_tile_bytes_u64}) exceeds u32")
        })?;
        // K bounds the reduction. The next physical row can be farther
        // away (padding or a group dimension), including during FP casts.
        let row_stride_bytes64 = dense_row_bytes.unwrap_or_else(|| {
            physical_k_bytes_simt64(b, k_limit_ext, elems_per_block, bytes_per_block)
        });
        let fp_cast_meta = fp_cast.map(|(src_dtype, dst_elem)| DenseFpCast {
            raw_base: base,
            src_dtype,
            dst_elem,
            src_row_stride_bytes64: row_stride_bytes64,
        });
        let static_k_row_bytes64 = match row_stride_bytes64 {
            SimtVal64::Const(bytes) => Some(bytes),
            _ => None,
        };
        let k_row_bytes_exact_mult = k_limit_ext.static_val.is_some_and(|k| {
            physical_k_bytes_u64(k, elems_per_block, bytes_per_block) % u64::from(k_tile_bytes) == 0
        });
        let row_stride_aligned_16b = match static_k_row_bytes64 {
            Some(row_b) => row_b % 16 == 0,
            None => bytes_per_block % 16 == 0,
        };
        let stride_aligned_4b = if k_tile_bytes % 4 != 0 {
            RowAlign4::Unaligned2B
        } else {
            match static_k_row_bytes64 {
                Some(row_b) => {
                    if row_b % 4 == 0 {
                        RowAlign4::Aligned
                    } else {
                        RowAlign4::Unaligned2B
                    }
                }
                None => {
                    if bytes_per_block % 4 == 0 {
                        RowAlign4::Aligned
                    } else if dense_row_bytes.is_none() && elems_per_block == 1 && bytes_per_block == 2 {
                        let is_even = b.cmp_u32(
                            SimtCmp::Eq,
                            b.and_u32(k_limit_ext.runtime, b.const_u32(1)),
                            b.const_u32(0),
                        );
                        RowAlign4::Dynamic(is_even)
                    } else {
                        let rem4 = b.rem_u64_u32(row_stride_bytes64.into_u64(b), 4);
                        let is_aligned = b.cmp_u32(SimtCmp::Eq, rem4, b.const_u32(0));
                        RowAlign4::Dynamic(is_aligned)
                    }
                }
            }
        };
        // A view origin not statically proven 16B-aligned (e.g. `base + 2`) may be
        // `2 mod 4` even when `row_stride_bytes % 4 == 0`. Gate 4-byte loads on the
        // actual runtime `(base & 3) == 0` alongside stride 4-byte alignment.
        let row_aligned_4b = if base_aligned_16b {
            stride_aligned_4b
        } else {
            match stride_aligned_4b {
                RowAlign4::Unaligned2B => RowAlign4::Unaligned2B,
                RowAlign4::Aligned => {
                    let base_aligned_4b = b.cmp_u32(
                        SimtCmp::Eq,
                        b.and_u32(b.cvt_u64_to_u32(base), b.const_u32(3)),
                        b.const_u32(0),
                    );
                    RowAlign4::Dynamic(base_aligned_4b)
                }
                RowAlign4::Dynamic(stride_ok) => {
                    let base_aligned_4b = b.cmp_u32(
                        SimtCmp::Eq,
                        b.and_u32(b.cvt_u64_to_u32(base), b.const_u32(3)),
                        b.const_u32(0),
                    );
                    RowAlign4::Dynamic(b.and_pred(base_aligned_4b, stride_ok))
                }
            }
        };
        let smem_k_substeps = phys_layout.smem_k_substeps;
        let sub_row_bytes = k_tile_bytes / smem_k_substeps;
        let smem_sub_row_bytes = phys_layout.smem_sub_row_bytes;
        let stage_bytes = phys_layout.code_stage_bytes;
        let smem = solve_cta_smem_slot(
            b,
            env,
            "contract_pipeline_interleaved",
            label,
            16,
            stage_bytes * stage_count,
        )?;
        let cta_byte_delta = mul_simt64(b, SimtVal64::U32(cta_row_origin), row_stride_bytes64)?;
        let cta_base = b.add_base_u64(base, cta_byte_delta.into_u64(b));
        // Physical pitch can be padded independently of K. A vector that
        // only supports whole packets needs a logical length proof too.
        let dense_half = fp_cast.is_none() && elems_per_block == 1 && bytes_per_block == 2;
        let full_packets = !dense_half || k_limit_ext.static_val.is_some_and(|k| k % 8 == 0);
        let copy_mode = if full_packets
            && base_aligned_16b
            && sub_row_bytes % 16 == 0
            && row_stride_aligned_16b
        {
            TileStageCopyMode::select(eff_use_cp_async && k_row_bytes_exact_mult, true)
        } else if dense_half && sub_row_bytes % 8 == 0 {
            TileStageCopyMode::HalfwordQuad
        } else {
            TileStageCopyMode::Scalar4
        };
        let scale_off = planes
            .and_then(|p| p.scale_offset)
            .map_or(0u32, u32::from);
        let code_off = planes.map_or(0u32, |p| u32::from(p.low_bits_offset));
        let split_halves = matches!(
            planes.map(|p| p.nibble_order),
            Some(NibbleOrder::SplitHalves { half_elems: 8 })
        );
        Ok(Self {
            tile_rows,
            global_rows,
            global_rows_exact,
            cta_row_origin,
            k_substeps,
            kind: PrefillOperandKind::Interleaved {
                smem,
                stage_bytes,
                k_tile_bytes,
                smem_sub_row_bytes,
                eff_tile_k,
                k_limit_ext,
                k_row_bytes_exact_mult,
                row_aligned_4b,
                smem_rows,
                smem_k_substeps,
                row_stride_bytes64,
                cta_base,
                copy_mode,
                code_off,
                scale_off,
                split_halves,
                elems_per_block: smem_elems_per_block,
                bytes_per_block: smem_bytes_per_block,
                smem_swizzle: None,
                fp_cast: fp_cast_meta,
            },
        })
    }

    /// Attach a validated GF(2) XOR swizzle from `LinearLayoutF2` to an
    /// `Interleaved` operand stage so SMEM staging stores and SMEM fragment
    /// loads apply the exact same bijective address permutation.
    fn with_smem_swizzle(mut self, layout: Option<&seismic_operand::LinearLayoutF2>) -> Self {
        if let (
            Some(layout),
            PrefillOperandKind::Interleaved {
                k_tile_bytes,
                smem_k_substeps,
                smem_sub_row_bytes,
                smem_swizzle,
                fp_cast: None,
                ..
            },
        ) = (layout, &mut self.kind)
        {
            let sub_row_bytes = *k_tile_bytes / (*smem_k_substeps).max(1);
            *smem_swizzle = SmemXorSwizzleSpec::from_linear_layout(
                layout,
                sub_row_bytes,
                *smem_sub_row_bytes,
                16,
            );
        }
        self
    }

    fn smem_swizzle(&self) -> Option<SmemXorSwizzleSpec> {
        match &self.kind {
            PrefillOperandKind::Interleaved { smem_swizzle, .. } => *smem_swizzle,
            _ => None,
        }
    }

    fn uses_cp_async(&self) -> bool {
        match &self.kind {
            PrefillOperandKind::Interleaved { copy_mode, .. } => copy_mode.uses_cp_async(),
            PrefillOperandKind::ResidentRows16 {
                code_copy_mode,
                scale_copy_mode,
                ..
            } => code_copy_mode.uses_cp_async() || scale_copy_mode.uses_cp_async(),
            PrefillOperandKind::ResidentMma16 {
                code_copy_mode,
                scale_use_cp_async,
                ..
            } => code_copy_mode.uses_cp_async() || *scale_use_cp_async,
        }
    }

    fn is_resident_mma16(&self) -> bool {
        matches!(self.kind, PrefillOperandKind::ResidentMma16 { .. })
    }

    fn supports_reg_buffered_copy(&self) -> bool {
        matches!(
            self.kind,
            PrefillOperandKind::Interleaved {
                copy_mode: TileStageCopyMode::Vector16,
                fp_cast: None,
                ..
            }
        )
    }

    fn compute_interleaved_live_k_bytes(
        b: &B,
        k_tile_bytes: u32,
        eff_tile_k: u32,
        k_limit_ext: ResolvedExtent<B>,
        k_start: ResolvedExtent<B>,
        k_row_bytes_exact_mult: bool,
        elems_per_block: u32,
        bytes_per_block: u32,
    ) -> Option<B::U32> {
        if k_row_bytes_exact_mult {
            None
        } else if let (Some(k_val), Some(k_start_val)) =
            (k_limit_ext.static_val, k_start.static_val)
        {
            let rem_k = k_val.saturating_sub(k_start_val).min(eff_tile_k);
            let live_b = physical_k_bytes_u64(rem_k, elems_per_block, bytes_per_block);
            if live_b >= u64::from(k_tile_bytes) {
                None
            } else {
                Some(b.const_u32(live_b as u32))
            }
        } else {
            let rem_k = b.sub_u32(k_limit_ext.runtime, k_start.runtime);
            let clamped_k = b.min_u32(rem_k, b.const_u32(eff_tile_k));
            let epb = elems_per_block.max(1);
            let bpb = bytes_per_block.max(1);
            let live_b = if epb == 1 {
                if bpb == 1 {
                    clamped_k
                } else {
                    b.mul_u32(clamped_k, b.const_u32(bpb))
                }
            } else {
                let blocks = if epb.is_power_of_two() {
                    b.shr_u32(
                        b.add_u32(clamped_k, b.const_u32(epb - 1)),
                        b.const_u32(epb.trailing_zeros()),
                    )
                } else {
                    b.cvt_u64_to_u32(b.div_u64(
                        b.cvt_u32_to_u64(b.add_u32(clamped_k, b.const_u32(epb - 1))),
                        b.const_u64(u64::from(epb)),
                    ))
                };
                if bpb == 1 {
                    blocks
                } else {
                    b.mul_u32(blocks, b.const_u32(bpb))
                }
            };
            Some(live_b)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_stage_load_regs(
        &self,
        b: &B,
        tid: B::U32,
        block_threads: u32,
        k_start: ResolvedExtent<B>,
        interleaved_k_byte_off: SimtVal64<B>,
        extra_pred: Option<B::Pred>,
    ) -> Result<Vec<RegBufferedChunk<B>>, String> {
        let PrefillOperandKind::Interleaved {
            k_tile_bytes,
            smem_sub_row_bytes,
            eff_tile_k,
            k_limit_ext,
            k_row_bytes_exact_mult,
            smem_rows,
            smem_k_substeps,
            row_stride_bytes64,
            cta_base,
            elems_per_block,
            bytes_per_block,
            smem_swizzle,
            ..
        } = &self.kind
        else {
            return Err("emit_stage_load_regs requires Interleaved Vector16 stage".to_string());
        };
        let live_k_bytes = Self::compute_interleaved_live_k_bytes(
            b,
            *k_tile_bytes,
            *eff_tile_k,
            *k_limit_ext,
            k_start,
            *k_row_bytes_exact_mult,
            *elems_per_block,
            *bytes_per_block,
        );
        emit_tile_stage_load_regs(
            b,
            tid,
            block_threads,
            *cta_base,
            self.cta_row_origin,
            self.global_rows,
            self.global_rows_exact,
            self.tile_rows,
            *smem_rows,
            *k_tile_bytes,
            *smem_k_substeps,
            *smem_sub_row_bytes,
            *row_stride_bytes64,
            interleaved_k_byte_off,
            live_k_bytes,
            extra_pred,
            *smem_swizzle,
        )
    }

    fn emit_stage_store_regs(
        &self,
        b: &B,
        stage_idx: Option<B::U32>,
        chunks: &[RegBufferedChunk<B>],
    ) -> Result<(), String> {
        let PrefillOperandKind::Interleaved {
            smem, stage_bytes, ..
        } = &self.kind
        else {
            return Err("emit_stage_store_regs requires Interleaved Vector16 stage".to_string());
        };
        let smem_stage_base = match stage_idx {
            Some(st) => b.add_u32(*smem, b.mul_u32(st, b.const_u32(*stage_bytes))),
            None => *smem,
        };
        emit_tile_stage_store_regs(b, smem_stage_base, chunks)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_stage_copy(
        &self,
        b: &B,
        tid: B::U32,
        block_threads: u32,
        stage_idx: Option<B::U32>,
        kb_start: B::U32,
        k_start: ResolvedExtent<B>,
        interleaved_k_byte_off: SimtVal64<B>,
        extra_pred: Option<B::Pred>,
    ) -> Result<(), String> {
        let stage_off = |base: B::U32, stride: u32| -> B::U32 {
            match stage_idx {
                Some(st) => b.add_u32(base, b.mul_u32(st, b.const_u32(stride))),
                None => base,
            }
        };
        match &self.kind {
            PrefillOperandKind::Interleaved {
                smem,
                stage_bytes,
                k_tile_bytes,
                smem_sub_row_bytes,
                eff_tile_k,
                k_limit_ext,
                k_row_bytes_exact_mult,
                row_aligned_4b,
                smem_rows,
                smem_k_substeps,
                row_stride_bytes64,
                cta_base,
                copy_mode,
                elems_per_block,
                bytes_per_block,
                smem_swizzle,
                fp_cast,
                ..
            } => {
                if let Some(cast) = fp_cast {
                    let dst_smem = stage_off(*smem, *stage_bytes);
                    let emit_cast = |b: &B| -> Result<(), String> {
                        stage_dense_a_tile_to_smem_fp(
                            b,
                            cast.raw_base,
                            cast.src_dtype,
                            cast.src_row_stride_bytes64,
                            dst_smem,
                            self.cta_row_origin,
                            k_start.runtime,
                            *smem_rows,
                            *eff_tile_k,
                            self.global_rows,
                            k_limit_ext.runtime,
                            cast.dst_elem,
                            *smem_sub_row_bytes,
                            block_threads,
                            tid,
                        )
                    };
                    return match extra_pred {
                        Some(p) => b.if_else(p, emit_cast, |_| Ok(())),
                        None => emit_cast(b),
                    };
                }
                let live_k_bytes = Self::compute_interleaved_live_k_bytes(
                    b,
                    *k_tile_bytes,
                    *eff_tile_k,
                    *k_limit_ext,
                    k_start,
                    *k_row_bytes_exact_mult,
                    *elems_per_block,
                    *bytes_per_block,
                );
                emit_tile_stage_copy_padded(
                    b,
                    tid,
                    block_threads,
                    *cta_base,
                    self.cta_row_origin,
                    self.global_rows,
                    self.global_rows_exact,
                    self.tile_rows,
                    *smem_rows,
                    *k_tile_bytes,
                    *smem_k_substeps,
                    *smem_sub_row_bytes,
                    *row_stride_bytes64,
                    stage_off(*smem, *stage_bytes),
                    interleaved_k_byte_off,
                    live_k_bytes,
                    *row_aligned_4b,
                    extra_pred,
                    *copy_mode,
                    *smem_swizzle,
                )
            }
            PrefillOperandKind::ResidentRows16 {
                smem_code,
                code_stage_bytes,
                code_tile_bytes,
                cta_code_base,
                smem_scale,
                scale_stage_bytes,
                scale_tile_bytes,
                cta_scale_base,
                row_stride_bytes,
                code_copy_mode,
                scale_copy_mode,
            } => {
                let k_code_off64 = mul_simt64(b, SimtVal64::U32(kb_start), SimtVal64::Const(32))?;
                emit_tile_stage_copy(
                    b,
                    tid,
                    block_threads,
                    *cta_code_base,
                    self.cta_row_origin,
                    self.global_rows,
                    self.global_rows_exact,
                    self.tile_rows,
                    self.tile_rows,
                    *code_tile_bytes,
                    1,
                    SimtVal64::Const(*row_stride_bytes),
                    stage_off(*smem_code, *code_stage_bytes),
                    k_code_off64,
                    None,
                    RowAlign4::Aligned,
                    extra_pred,
                    *code_copy_mode,
                )?;
                let k_scale_off64 = mul_simt64(b, SimtVal64::U32(kb_start), SimtVal64::Const(4))?;
                emit_tile_stage_copy(
                    b,
                    tid,
                    block_threads,
                    *cta_scale_base,
                    self.cta_row_origin,
                    self.global_rows,
                    self.global_rows_exact,
                    self.tile_rows,
                    self.tile_rows,
                    *scale_tile_bytes,
                    1,
                    SimtVal64::Const(*row_stride_bytes),
                    stage_off(*smem_scale, *scale_stage_bytes),
                    k_scale_off64,
                    None,
                    RowAlign4::Aligned,
                    extra_pred,
                    *scale_copy_mode,
                )
            }
            PrefillOperandKind::ResidentMma16 {
                smem_code,
                code_stage_bytes,
                code_tile_bytes,
                cta_code_base,
                smem_scale,
                scale_stage_bytes,
                scale_tile_bytes,
                cta_scale_base,
                tile_stride_bytes,
                cta_tiles16,
                cta_tile_origin,
                global_tiles16,
                global_tiles16_exact,
                packets_per_sb,
                row_groups,
                code_copy_mode,
                scale_use_cp_async,
            } => {
                let k_code_off64 = mul_simt64(b, SimtVal64::U32(kb_start), SimtVal64::Const(512))?;
                emit_tile_stage_copy(
                    b,
                    tid,
                    block_threads,
                    *cta_code_base,
                    *cta_tile_origin,
                    *global_tiles16,
                    *global_tiles16_exact,
                    *cta_tiles16,
                    *cta_tiles16,
                    *code_tile_bytes,
                    1,
                    SimtVal64::Const(*tile_stride_bytes),
                    stage_off(*smem_code, *code_stage_bytes),
                    k_code_off64,
                    None,
                    RowAlign4::Aligned,
                    extra_pred,
                    *code_copy_mode,
                )?;
                let smem_scale_stage = stage_off(*smem_scale, *scale_stage_bytes);
                if *scale_use_cp_async {
                    // `k_substeps == packets_per_sb` and `row_groups % packets_per_sb == 0`:
                    // each superblock is a contiguous `16 * packets_per_sb * 4` byte block per tile16.
                    let sb = b.shr_u32(kb_start, b.const_u32(packets_per_sb.trailing_zeros()));
                    let k_scale_off64 = mul_simt64(
                        b,
                        SimtVal64::U32(sb),
                        SimtVal64::Const(u64::from(*scale_tile_bytes)),
                    )?;
                    emit_tile_stage_copy(
                        b,
                        tid,
                        block_threads,
                        *cta_scale_base,
                        *cta_tile_origin,
                        *global_tiles16,
                        *global_tiles16_exact,
                        *cta_tiles16,
                        *cta_tiles16,
                        *scale_tile_bytes,
                        1,
                        SimtVal64::Const(*tile_stride_bytes),
                        smem_scale_stage,
                        k_scale_off64,
                        None,
                        RowAlign4::Aligned,
                        extra_pred,
                        TileStageCopyMode::CpAsync16,
                    )
                } else {
                    // Cooperative 4B scale staging for Mma16TileFactors into
                    // SMEM layout `[t_in_cta][factor_row 0..16][ks 0..k_substeps]`.
                    let total_words = *cta_tiles16 * 16 * self.k_substeps;
                    let passes = total_words.div_ceil(block_threads.max(1));
                    let ppsb = *packets_per_sb;
                    let ppsb_shift = ppsb.trailing_zeros();
                    let ppsb_mask = ppsb - 1;
                    let sb_stride_bytes = ppsb * 64;
                    let exact_sb = *row_groups % ppsb == 0;
                    let zero_u = b.const_u32(0);

                    for pass in 0..passes {
                        let slot = if pass == 0 {
                            tid
                        } else {
                            b.add_u32(tid, b.const_u32(pass * block_threads))
                        };
                        let full_pass = (pass + 1) * block_threads <= total_words;
                        let in_smem = if full_pass {
                            extra_pred
                        } else {
                            let p = b.cmp_u32(SimtCmp::Lt, slot, b.const_u32(total_words));
                            Some(match extra_pred {
                                Some(ep) => b.and_pred(ep, p),
                                None => p,
                            })
                        };
                        let emit_word = |b: &B| -> Result<(), String> {
                            let (tf, ks) = if self.k_substeps == 1 {
                                (slot, zero_u)
                            } else if self.k_substeps.is_power_of_two() {
                                let sh = self.k_substeps.trailing_zeros();
                                (
                                    b.shr_u32(slot, b.const_u32(sh)),
                                    b.and_u32(slot, b.const_u32(self.k_substeps - 1)),
                                )
                            } else {
                                let ksu = b.const_u32(self.k_substeps);
                                let ks_v = b.rem_u32(slot, ksu);
                                let tf_v = b.cvt_u64_to_u32(b.div_u64(
                                    b.cvt_u32_to_u64(slot),
                                    b.const_u64(u64::from(self.k_substeps)),
                                ));
                                (tf_v, ks_v)
                            };
                            let fr = b.and_u32(tf, b.const_u32(15));
                            let t_in_cta = b.shr_u32(tf, b.const_u32(4));
                            let kb = b.add_u32(kb_start, ks);
                            let sb = b.shr_u32(kb, b.const_u32(ppsb_shift));
                            let within_sb = b.and_u32(kb, b.const_u32(ppsb_mask));
                            let sb_row_bytes = if exact_sb {
                                b.const_u32(ppsb * 4)
                            } else {
                                let rem = b.sub_u32(
                                    b.const_u32(*row_groups),
                                    b.shl_u32(sb, b.const_u32(ppsb_shift)),
                                );
                                let ppsb_u = b.const_u32(ppsb);
                                let use_ppsb = b.cmp_u32(SimtCmp::Lt, ppsb_u, rem);
                                let sb_pkts = b.selp_u32(ppsb_u, rem, use_ppsb);
                                b.shl_u32(sb_pkts, b.const_u32(2))
                            };
                            let tile_delta64 = mul_simt64(
                                b,
                                SimtVal64::U32(t_in_cta),
                                SimtVal64::Const(*tile_stride_bytes),
                            )?;
                            let sb_delta64 = mul_simt64(
                                b,
                                SimtVal64::U32(sb),
                                SimtVal64::Const(u64::from(sb_stride_bytes)),
                            )?;
                            let scale_delta64 = add_simt64(b, tile_delta64, sb_delta64)?;
                            let scale_base =
                                b.add_base_u64(*cta_scale_base, scale_delta64.into_u64(b));
                            let intra_off = b.add_u32(
                                b.mul_u32(fr, sb_row_bytes),
                                b.shl_u32(within_sb, b.const_u32(2)),
                            );
                            let s_off =
                                b.add_u32(smem_scale_stage, b.shl_u32(slot, b.const_u32(2)));
                            if *global_tiles16_exact {
                                let w = b.ld_global_u32(scale_base, intra_off, false);
                                b.st_shared_u32(s_off, w);
                                Ok(())
                            } else {
                                let g_tile = b.add_u32(*cta_tile_origin, t_in_cta);
                                let live = b.cmp_u32(SimtCmp::Lt, g_tile, *global_tiles16);
                                b.if_else(
                                    live,
                                    |b| {
                                        let w = b.ld_global_u32(scale_base, intra_off, false);
                                        b.st_shared_u32(s_off, w);
                                        Ok(())
                                    },
                                    |b| {
                                        b.st_shared_u32(s_off, zero_u);
                                        Ok(())
                                    },
                                )
                            }
                        };
                        match in_smem {
                            Some(p) => b.if_else(p, emit_word, |_| Ok(()))?,
                            None => emit_word(b)?,
                        }
                    }
                    Ok(())
                }
            }
        }
    }

    /// Load one 16-row x 64-K NVFP4 A-fragment (`[a0, a1, a2, a3]` + `sfa`) from `read_stage`.
    #[allow(clippy::too_many_arguments)]
    fn load_a_frag_nvfp4(
        &self,
        b: &B,
        read_stage: B::U32,
        kb_idx: B::U32,
        m_slice: B::U32,
        m_slice_is_zero: bool,
        ks: u32,
        lane: B::U32,
        lane_row0: B::U32,
        lane_row1: B::U32,
        lane_t: B::U32,
        is_t1: B::Pred,
        a_needs_e2m1_quant: bool,
        g_rows: Option<(B::F32, B::F32)>,
    ) -> ([B::U32; 4], B::U32) {
        let row0 = if m_slice_is_zero {
            lane_row0
        } else {
            b.add_u32(b.shl_u32(m_slice, b.const_u32(4)), lane_row0)
        };
        let row1 = if m_slice_is_zero {
            lane_row1
        } else {
            b.add_u32(b.shl_u32(m_slice, b.const_u32(4)), lane_row1)
        };
        match &self.kind {
            PrefillOperandKind::Interleaved {
                smem,
                stage_bytes,
                smem_sub_row_bytes,
                code_off,
                scale_off,
                split_halves,
                bytes_per_block,
                ..
            } => {
                let stage_base = b.add_u32(*smem, b.mul_u32(read_stage, b.const_u32(*stage_bytes)));
                if a_needs_e2m1_quant {
                    let ks_bytes = ks * 128;
                    let a_row0_smem = b.add_u32(
                        stage_base,
                        b.add_u32(
                            b.mul_u32(row0, b.const_u32(*smem_sub_row_bytes)),
                            b.const_u32(ks_bytes),
                        ),
                    );
                    let a_row1_smem = b.add_u32(
                        stage_base,
                        b.add_u32(
                            b.mul_u32(row1, b.const_u32(*smem_sub_row_bytes)),
                            b.const_u32(ks_bytes),
                        ),
                    );
                    let t_byte = b.shl_u32(lane_t, b.const_u32(4));
                    let load_f16x8 = |base_off: B::U32| -> [B::U32; 4] {
                        [
                            b.ld_shared_u32(base_off),
                            b.ld_shared_u32(b.add_u32(base_off, b.const_u32(4))),
                            b.ld_shared_u32(b.add_u32(base_off, b.const_u32(8))),
                            b.ld_shared_u32(b.add_u32(base_off, b.const_u32(12))),
                        ]
                    };
                    let g0 = load_f16x8(b.add_u32(a_row0_smem, t_byte));
                    let g1 = load_f16x8(b.add_u32(a_row1_smem, t_byte));
                    let g2 = load_f16x8(b.add_u32(
                        b.add_u32(a_row0_smem, b.const_u32(64)),
                        t_byte,
                    ));
                    let g3 = load_f16x8(b.add_u32(
                        b.add_u32(a_row1_smem, b.const_u32(64)),
                        t_byte,
                    ));
                    let (g_row0, g_row1) =
                        g_rows.expect("row_global_scales initialized when a_needs_e2m1_quant");
                    quantize_f16_frags_to_e2m1_with_global_scale(
                        b,
                        &[g0, g1, g2, g3],
                        g_row0,
                        g_row1,
                        lane_t,
                    )
                } else {
                    let ks_bytes = ks * *bytes_per_block;
                    let a_row0_smem = b.add_u32(
                        stage_base,
                        b.add_u32(
                            b.mul_u32(row0, b.const_u32(*smem_sub_row_bytes)),
                            b.const_u32(ks_bytes),
                        ),
                    );
                    let a_row1_smem = b.add_u32(
                        stage_base,
                        b.add_u32(
                            b.mul_u32(row1, b.const_u32(*smem_sub_row_bytes)),
                            b.const_u32(ks_bytes),
                        ),
                    );
                    let [a0, a2] = load_nvfp4_row_pair_from_smem(
                        b,
                        a_row0_smem,
                        *code_off,
                        *split_halves,
                        lane_t,
                    );
                    let [a1, a3] = load_nvfp4_row_pair_from_smem(
                        b,
                        a_row1_smem,
                        *code_off,
                        *split_halves,
                        lane_t,
                    );
                    let sfa_r0 = b.ld_shared_u32(b.add_u32(a_row0_smem, b.const_u32(*scale_off)));
                    let sfa_r1 = b.ld_shared_u32(b.add_u32(a_row1_smem, b.const_u32(*scale_off)));
                    let sfa = b.selp_u32(sfa_r1, sfa_r0, is_t1);
                    ([a0, a1, a2, a3], sfa)
                }
            }
            PrefillOperandKind::ResidentRows16 {
                smem_code,
                code_stage_bytes,
                code_tile_bytes,
                smem_scale,
                scale_stage_bytes,
                scale_tile_bytes,
                ..
            } => {
                let code_base =
                    b.add_u32(*smem_code, b.mul_u32(read_stage, b.const_u32(*code_stage_bytes)));
                let scale_base = b.add_u32(
                    *smem_scale,
                    b.mul_u32(read_stage, b.const_u32(*scale_stage_bytes)),
                );
                let t4 = b.shl_u32(lane_t, b.const_u32(2));
                let ks_c = b.add_u32(b.const_u32(ks * 32), t4);
                let c0 = b.add_u32(
                    code_base,
                    b.add_u32(b.mul_u32(row0, b.const_u32(*code_tile_bytes)), ks_c),
                );
                let c1 = b.add_u32(
                    code_base,
                    b.add_u32(b.mul_u32(row1, b.const_u32(*code_tile_bytes)), ks_c),
                );
                let a0 = b.ld_shared_u32(c0);
                let a2 = b.ld_shared_u32(b.add_u32(c0, b.const_u32(16)));
                let a1 = b.ld_shared_u32(c1);
                let a3 = b.ld_shared_u32(b.add_u32(c1, b.const_u32(16)));
                let ks_s = b.const_u32(ks * 4);
                let s0 = b.add_u32(
                    scale_base,
                    b.add_u32(b.mul_u32(row0, b.const_u32(*scale_tile_bytes)), ks_s),
                );
                let s1 = b.add_u32(
                    scale_base,
                    b.add_u32(b.mul_u32(row1, b.const_u32(*scale_tile_bytes)), ks_s),
                );
                let sfa_r0 = b.ld_shared_u32(s0);
                let sfa_r1 = b.ld_shared_u32(s1);
                let sfa = b.selp_u32(sfa_r1, sfa_r0, is_t1);
                ([a0, a1, a2, a3], sfa)
            }
            PrefillOperandKind::ResidentMma16 {
                smem_code,
                code_stage_bytes,
                code_tile_bytes,
                smem_scale,
                scale_stage_bytes,
                scale_tile_bytes,
                packets_per_sb,
                scale_use_cp_async,
                ..
            } => {
                let code_base =
                    b.add_u32(*smem_code, b.mul_u32(read_stage, b.const_u32(*code_stage_bytes)));
                let scale_base = b.add_u32(
                    *smem_scale,
                    b.mul_u32(read_stage, b.const_u32(*scale_stage_bytes)),
                );
                let tile_c_base = if m_slice_is_zero {
                    code_base
                } else {
                    b.add_u32(code_base, b.mul_u32(m_slice, b.const_u32(*code_tile_bytes)))
                };
                let code_substep_bytes = *code_tile_bytes / self.k_substeps.max(1);
                let lane_off = b.add_u32(
                    b.const_u32(ks * code_substep_bytes),
                    b.shl_u32(lane, b.const_u32(4)),
                );
                let c_off = b.add_u32(tile_c_base, lane_off);
                let [a0, a1, a2, a3] = b.ld_shared_u32x4(c_off);
                let tile_s_base = if m_slice_is_zero {
                    scale_base
                } else {
                    b.add_u32(
                        scale_base,
                        b.mul_u32(m_slice, b.const_u32(*scale_tile_bytes)),
                    )
                };
                // `mma.sync.aligned.m16n8k64.scale_vec::4X` with `{bidA=0, tidA=0}`
                // reads `sfa` from `lane_t == 0` (row0) and `lane_t == 1` (row1).
                let fr = b.or_u32(
                    b.shl_u32(lane_row0, b.const_u32(1)),
                    b.and_u32(lane_t, b.const_u32(1)),
                );
                let (fr_stride_val, ks_byte_off) =
                    if *scale_use_cp_async && self.k_substeps < *packets_per_sb {
                        let within_base = b.and_u32(kb_idx, b.const_u32(*packets_per_sb - 1));
                        let within = if ks == 0 {
                            within_base
                        } else {
                            b.add_u32(within_base, b.const_u32(ks))
                        };
                        (*packets_per_sb * 4, b.shl_u32(within, b.const_u32(2)))
                    } else {
                        (self.k_substeps * 4, b.const_u32(ks * 4))
                    };
                let s_off = b.add_u32(
                    tile_s_base,
                    b.add_u32(b.mul_u32(fr, b.const_u32(fr_stride_val)), ks_byte_off),
                );
                let sfa = b.ld_shared_u32(s_off);
                ([a0, a1, a2, a3], sfa)
            }
        }
    }

    /// Load one 8-row x 64-K NVFP4 B-fragment (`[b0, b1]` + `sfb`) from `read_stage`.
    #[allow(clippy::too_many_arguments)]
    fn load_b_frag_nvfp4(
        &self,
        b: &B,
        read_stage: B::U32,
        kb_idx: B::U32,
        n_slice: B::U32,
        n_slice_is_zero: bool,
        ks: u32,
        lane: B::U32,
        lane_row0: B::U32,
        lane_t: B::U32,
    ) -> ([B::U32; 2], B::U32) {
        let b_row = if n_slice_is_zero {
            lane_row0
        } else {
            b.add_u32(b.shl_u32(n_slice, b.const_u32(3)), lane_row0)
        };
        match &self.kind {
            PrefillOperandKind::Interleaved {
                smem,
                stage_bytes,
                smem_sub_row_bytes,
                code_off,
                scale_off,
                split_halves,
                bytes_per_block,
                ..
            } => {
                let stage_base = b.add_u32(*smem, b.mul_u32(read_stage, b.const_u32(*stage_bytes)));
                let b_row_smem = b.add_u32(
                    stage_base,
                    b.add_u32(
                        b.mul_u32(b_row, b.const_u32(*smem_sub_row_bytes)),
                        b.const_u32(ks * *bytes_per_block),
                    ),
                );
                let sfb = b.ld_shared_u32(b.add_u32(b_row_smem, b.const_u32(*scale_off)));
                let pair = load_nvfp4_row_pair_from_smem(
                    b,
                    b_row_smem,
                    *code_off,
                    *split_halves,
                    lane_t,
                );
                (pair, sfb)
            }
            PrefillOperandKind::ResidentRows16 {
                smem_code,
                code_stage_bytes,
                code_tile_bytes,
                smem_scale,
                scale_stage_bytes,
                scale_tile_bytes,
                ..
            } => {
                let code_base =
                    b.add_u32(*smem_code, b.mul_u32(read_stage, b.const_u32(*code_stage_bytes)));
                let scale_base = b.add_u32(
                    *smem_scale,
                    b.mul_u32(read_stage, b.const_u32(*scale_stage_bytes)),
                );
                let t4 = b.shl_u32(lane_t, b.const_u32(2));
                let c_off = b.add_u32(
                    code_base,
                    b.add_u32(
                        b.mul_u32(b_row, b.const_u32(*code_tile_bytes)),
                        b.add_u32(b.const_u32(ks * 32), t4),
                    ),
                );
                let b0 = b.ld_shared_u32(c_off);
                let b1 = b.ld_shared_u32(b.add_u32(c_off, b.const_u32(16)));
                let s_off = b.add_u32(
                    scale_base,
                    b.add_u32(
                        b.mul_u32(b_row, b.const_u32(*scale_tile_bytes)),
                        b.const_u32(ks * 4),
                    ),
                );
                let sfb = b.ld_shared_u32(s_off);
                ([b0, b1], sfb)
            }
            PrefillOperandKind::ResidentMma16 {
                smem_code,
                code_stage_bytes,
                code_tile_bytes,
                smem_scale,
                scale_stage_bytes,
                scale_tile_bytes,
                packets_per_sb,
                scale_use_cp_async,
                ..
            } => {
                let code_base =
                    b.add_u32(*smem_code, b.mul_u32(read_stage, b.const_u32(*code_stage_bytes)));
                let scale_base = b.add_u32(
                    *smem_scale,
                    b.mul_u32(read_stage, b.const_u32(*scale_stage_bytes)),
                );
                let t_in_cta = b.shr_u32(n_slice, b.const_u32(1));
                let half_row = b.and_u32(n_slice, b.const_u32(1));
                let tile_c_base =
                    b.add_u32(code_base, b.mul_u32(t_in_cta, b.const_u32(*code_tile_bytes)));
                let code_substep_bytes = *code_tile_bytes / self.k_substeps.max(1);
                let lane_off = b.add_u32(
                    b.const_u32(ks * code_substep_bytes),
                    b.add_u32(
                        b.shl_u32(lane, b.const_u32(4)),
                        b.shl_u32(half_row, b.const_u32(2)),
                    ),
                );
                let c_off = b.add_u32(tile_c_base, lane_off);
                let b0 = b.ld_shared_u32(c_off);
                let b1 = b.ld_shared_u32(b.add_u32(c_off, b.const_u32(8)));
                let tile_s_base = b.add_u32(
                    scale_base,
                    b.mul_u32(t_in_cta, b.const_u32(*scale_tile_bytes)),
                );
                let fr = b.or_u32(b.shl_u32(lane_row0, b.const_u32(1)), half_row);
                let (fr_stride_val, ks_byte_off) =
                    if *scale_use_cp_async && self.k_substeps < *packets_per_sb {
                        let within_base = b.and_u32(kb_idx, b.const_u32(*packets_per_sb - 1));
                        let within = if ks == 0 {
                            within_base
                        } else {
                            b.add_u32(within_base, b.const_u32(ks))
                        };
                        (*packets_per_sb * 4, b.shl_u32(within, b.const_u32(2)))
                    } else {
                        (self.k_substeps * 4, b.const_u32(ks * 4))
                    };
                let s_off = b.add_u32(
                    tile_s_base,
                    b.add_u32(b.mul_u32(fr, b.const_u32(fr_stride_val)), ks_byte_off),
                );
                let sfb = b.ld_shared_u32(s_off);
                ([b0, b1], sfb)
            }
        }
    }

    /// Load a paired 16-row x 64-K `ResidentMma16` B-tile (both even and odd 8-row
    /// `n_slice`s) in a single conflict-free `ld.shared.v4.u32` (`LDS.128`) plus two
    /// broadcast scale loads.
    #[allow(clippy::too_many_arguments)]
    fn load_b_pair_mma16(
        &self,
        b: &B,
        read_stage: B::U32,
        kb_idx: B::U32,
        t_in_cta: B::U32,
        ks: u32,
        lane: B::U32,
        lane_row0: B::U32,
    ) -> (([B::U32; 2], B::U32), ([B::U32; 2], B::U32)) {
        let PrefillOperandKind::ResidentMma16 {
            smem_code,
            code_stage_bytes,
            code_tile_bytes,
            smem_scale,
            scale_stage_bytes,
            scale_tile_bytes,
            packets_per_sb,
            scale_use_cp_async,
            ..
        } = &self.kind
        else {
            unreachable!("load_b_pair_mma16 requires ResidentMma16");
        };
        let code_base =
            b.add_u32(*smem_code, b.mul_u32(read_stage, b.const_u32(*code_stage_bytes)));
        let scale_base = b.add_u32(
            *smem_scale,
            b.mul_u32(read_stage, b.const_u32(*scale_stage_bytes)),
        );
        let tile_c_base = b.add_u32(code_base, b.mul_u32(t_in_cta, b.const_u32(*code_tile_bytes)));
        let code_substep_bytes = *code_tile_bytes / self.k_substeps.max(1);
        let lane_off = b.add_u32(
            b.const_u32(ks * code_substep_bytes),
            b.shl_u32(lane, b.const_u32(4)),
        );
        let [w0, w1, w2, w3] = b.ld_shared_u32x4(b.add_u32(tile_c_base, lane_off));

        let tile_s_base = b.add_u32(
            scale_base,
            b.mul_u32(t_in_cta, b.const_u32(*scale_tile_bytes)),
        );
        let fr0 = b.shl_u32(lane_row0, b.const_u32(1));
        let (fr_stride_val, ks_byte_off) =
            if *scale_use_cp_async && self.k_substeps < *packets_per_sb {
                let within_base = b.and_u32(kb_idx, b.const_u32(*packets_per_sb - 1));
                let within = if ks == 0 {
                    within_base
                } else {
                    b.add_u32(within_base, b.const_u32(ks))
                };
                (*packets_per_sb * 4, b.shl_u32(within, b.const_u32(2)))
            } else {
                (self.k_substeps * 4, b.const_u32(ks * 4))
            };
        let fr_stride = b.const_u32(fr_stride_val);
        let s0_off = b.add_u32(
            tile_s_base,
            b.add_u32(b.mul_u32(fr0, fr_stride), ks_byte_off),
        );
        let s1_off = b.add_u32(s0_off, fr_stride);
        let sfb0 = b.ld_shared_u32(s0_off);
        let sfb1 = b.ld_shared_u32(s1_off);
        (([w0, w2], sfb0), ([w1, w3], sfb1))
    }
}

/// Compute the 64-bit physical byte span of `k_elems` elements for an operand format
/// with `(elems_per_block, bytes_per_block)` (dense formats have `epb = 1` and
/// `bpb = elem_bytes`; block-packed formats like `gguf_nvfp4` have `epb = 64, bpb = 36`).
#[inline]
pub(super) fn physical_k_bytes_u64(
    k_elems: u32,
    elems_per_block: u32,
    bytes_per_block: u32,
) -> u64 {
    let epb = u64::from(elems_per_block.max(1));
    let bpb = u64::from(bytes_per_block.max(1));
    u64::from(k_elems).div_ceil(epb) * bpb
}

/// Double-buffered shared-memory tile stage for `OperandView::DirectNative`
/// (`M > 8` prefill MMA: `cp_async_g2s_16b` + `ldmatrix_x4` / resident NVFP4 +
/// 2D warp-tiled `mma_step` + `mma_store_shared` or `mma_store_global_masked`).
pub struct DoubleBufferedTileStage {
    pub spec: MatrixAtomSpec,
    pub a_tensor: TensorId,
    pub b_tensor: TensorId,
    pub tile_m: u32,
    pub tile_n: u32,
    pub tile_k: u32,
    pub stages: u8,
    pub use_cp_async: bool,
    /// When `true`, `A` is staged as F16 and explicitly quantized to E2M1 + UE4M3
    /// scale before `mma.sync.aligned.m16n8k64.kind::mxf4nvf4.block_scale`.
    pub a_needs_e2m1_quant: bool,
    pub a_planes: Option<BlockPlaneLayout>,
    pub a_bytes_per_block: u32,
    pub a_elems_per_block: u32,
    pub a_resident: Option<ResidentRowGeometry>,
    pub b_planes: Option<BlockPlaneLayout>,
    pub b_bytes_per_block: u32,
    pub b_elems_per_block: u32,
    pub b_resident: Option<ResidentRowGeometry>,
}

impl DoubleBufferedTileStage {
    pub fn emit<B: SimtBuilder>(
        &self,
        b: &B,
        node: &ScheduledNode,
        env: &LowerEnv<'_, B>,
    ) -> Result<(), String> {
        let tid = b.tid_x();
        let batched_rank3 = batched_rank3_layout(node);
        let raw_a_base = env.buf_base(b, self.a_tensor)?;
        let raw_b_base = env.buf_base(b, self.b_tensor)?;

        let stage_count = u32::from(
            env.tile_pipeline()
                .map(|tp| tp.stage_count)
                .unwrap_or(self.stages)
                .max(2),
        );
        let register_buffered_copy = env
            .tile_pipeline()
            .is_some_and(|tp| tp.register_buffered_copy);
        let mma_m = self.spec.m.max(1);
        let mma_n = self.spec.n.max(1);
        let mma_k = self.spec.k.max(1);
        let (eff_tile_m, eff_tile_n, eff_tile_k) = verified_pipeline_tiles(
            self,
            env.tile_pipeline().as_ref(),
            &self.spec,
            "DoubleBufferedTileStage::emit",
        )?;
        let k_substeps = (eff_tile_k / mma_k).max(1);
        let m_slices = eff_tile_m.div_ceil(mma_m);
        let n_slices = eff_tile_n.div_ceil(mma_n);
        let a_smem_rows = m_slices * mma_m;
        let b_smem_rows = n_slices * mma_n;

        let k_step = eff_tile_k;
        let (m_ext, n_ext, k_ext) =
            resolve_mma_extents(b, node, self.a_tensor, self.b_tensor, env)?;
        let a_elem_bytes = (self.a_bytes_per_block / self.a_elems_per_block.max(1)).max(1);
        let b_elem_bytes = (self.b_bytes_per_block / self.b_elems_per_block.max(1)).max(1);
        let operand_format = |tensor| {
            match &node.kind {
                ScheduledNodeKind::Contract { recipes, .. } => recipes
                    .iter()
                    .find(|(t, _)| *t == tensor)
                    .map(|(_, recipe)| recipe.format()),
                _ => None,
            }.or_else(|| env.ctx.abi.tensor_formats.get(&tensor))
        };
        let a_format_opt = operand_format(self.a_tensor);
        let b_format_opt = operand_format(self.b_tensor);
        let a_base = if let Some(ref b3) = batched_rank3 {
            offset_batched_rank3_base(
                b,
                raw_a_base,
                self.a_tensor,
                b3.a_group_axis,
                a_elem_bytes,
                a_format_opt,
                None,
                env,
            )?
        } else {
            raw_a_base
        };
        let b_base = if let Some(ref b3) = batched_rank3 {
            offset_batched_rank3_base(
                b,
                raw_b_base,
                self.b_tensor,
                b3.b_group_axis,
                b_elem_bytes,
                b_format_opt,
                b3.b_group_expr.as_ref(),
                env,
            )?
        } else {
            raw_b_base
        };
        let (raw_cta_m, raw_cta_n) = decode_mma_cta_mn(b, n_ext, eff_tile_n, env);
        let k_limit = k_ext.runtime;
        let global_m = m_ext.runtime;
        let global_n = n_ext.runtime;

        // `TilePipelineSpec.cta_swizzle` is the sole authority for CTA swizzling:
        // never invent `group_m in {8, 4}` in codegen when unswizzled.
        let (cta_m, cta_n) = apply_cta_swizzle_mn(
            b,
            raw_cta_m,
            raw_cta_n,
            m_ext,
            n_ext,
            eff_tile_m,
            eff_tile_n,
            env,
        );

        let tile_m_u = b.const_u32(eff_tile_m);
        let tile_n_u = b.const_u32(eff_tile_n);
        let tile_m_origin = b.mul_u32(cta_m, tile_m_u);
        let tile_n_origin = b.mul_u32(cta_n, tile_n_u);

        let is_warpgroup = match self.spec.scope {
            MatrixAtomScope::Subgroup | MatrixAtomScope::Threadgroup { .. } => false,
            MatrixAtomScope::Warpgroup { warps: 4 } => {
                if !b.supports_warpgroup_mma() {
                    return Err(format!(
                        "Hopper Warpgroup wgmma atom {:?} is unsupported on this backend (wgmma is strictly sm_90a-only; unsupported on sm_100a/sm_120a/sm_121a); refusing silent fallback",
                        self.spec
                    ));
                }
                if self.spec.is_block_scaled() {
                    return Err(format!(
                        "Hopper Warpgroup wgmma does not support block-scaled atom {:?}",
                        self.spec
                    ));
                }
                true
            }
            MatrixAtomScope::CtaGroup { .. } => {
                return Err(format!(
                    "Datacenter Blackwell tcgen05 CtaGroup atom {:?} requires an sm_100a TMEM pipeline (unsupported on sm_90a/sm_120a/sm_121a); refusing silent fallback to warp-level MMA",
                    self.spec
                ));
            }
            other => {
                return Err(format!(
                    "DoubleBufferedTileStage::emit unsupported MatrixAtomScope {other:?} for {:?}",
                    self.spec
                ));
            }
        };

        let sg = SubgroupGeom::from_builder(b);
        let block_threads = env.state.borrow().block_dim_x.unwrap_or(128).max(sg.size());
        let warps = sg.subgroups_per_cta(block_threads)?;
        let whole_group = matches!(self.spec.scope, MatrixAtomScope::Threadgroup { .. });
        let participants = if whole_group {
            1
        } else if is_warpgroup {
            if block_threads < 128 || block_threads % 128 != 0 || warps % 4 != 0 {
                return Err(format!(
                    "Hopper Warpgroup wgmma requires block_threads to be a positive multiple of 128 (4 warps), got block_threads={block_threads}, warps={warps}"
                ));
            }
            warps / 4
        } else {
            warps
        };
        let (warps_m, warps_n) = match env.tile_pipeline().map(|tp| tp.warp_split) {
            Some(WarpRoleSplit::Uniform { warps_m, warps_n })
            | Some(WarpRoleSplit::ProducerConsumer {
                warps_m, warps_n, ..
            }) => {
                let (wm, wn) = (warps_m.max(1), warps_n.max(1));
                if whole_group && (wm, wn) != (1, 1) {
                    return Err(format!("threadgroup MMA requires one tile owner, got {wm}x{wn}"));
                }
                if is_warpgroup && wm * wn != participants {
                    return Err(format!(
                        "Hopper Warpgroup wgmma warp_split ({wm}x{wn}) must match warpgroup count ({participants} warpgroups = {warps} warps)"
                    ));
                }
                (wm, wn)
            }
            None => {
                // Legacy non-TMA fixture fallback when no `TilePipelineSpec` is attached.
                let mut best = (1u32, participants.max(1));
                let mut best_key = (u32::MAX, u32::MAX);
                for wm in 1..=participants.min(m_slices.max(1)) {
                    if participants % wm != 0 {
                        continue;
                    }
                    let wn = participants / wm;
                    let mp = m_slices.div_ceil(wm);
                    let np = n_slices.div_ceil(wn);
                    let key = (5 * mp + 3 * np, mp * np);
                    if key < best_key {
                        best_key = key;
                        best = (wm, wn);
                    }
                }
                best
            }
        };
        let m_passes = m_slices.div_ceil(warps_m);
        let n_passes = n_slices.div_ceil(warps_n);

        let mut accs = Vec::with_capacity((m_passes * n_passes) as usize);
        for _ in 0..(m_passes * n_passes) {
            accs.push(b.mma_zero(&self.spec)?);
        }

        let b_is_inreg_mma16 = !self.spec.is_block_scaled()
            && eff_tile_k == 64
            && k_substeps == 4
            && matches!(self.spec.b, MatrixElem::F16 | MatrixElem::BF16)
            && b_format_opt.is_some_and(|fmt| {
                matches!(
                    fmt.kind(),
                    RepresentationKind::PackedRows(rl)
                        if rl.layout == Layout::Mma16 && !rl.fp4_mma
                )
            });

        let split_k_substeps_in_smem = !self.spec.is_block_scaled() && k_substeps > 1;
        let can_hoist_ldmatrix_frags = b.supports_native_ld_shared_u32x4()
            && !self.spec.is_block_scaled()
            && self.spec.m == 16
            && self.spec.n == 8
            && matches!(self.spec.k, 16 | 32 | 64);
        let node_smem_swizzle = match &node.kind {
            ScheduledNodeKind::Contract { smem_swizzle, .. } => smem_swizzle.clone(),
            ScheduledNodeKind::ControlOrScalar { .. }
            | ScheduledNodeKind::ExactOrderedParallelOut { .. }
            | ScheduledNodeKind::PartitionedReduce { .. }
            | ScheduledNodeKind::ChunkedWy { .. }
            | ScheduledNodeKind::MatrixChunkedWy { .. }
            | ScheduledNodeKind::PreQuantizeActI8 { .. } => None,
        };
        let tp_a_swizzle = env
            .tile_pipeline()
            .and_then(|tp| tp.a_swizzle.clone())
            .or_else(|| node_smem_swizzle.clone());
        let tp_b_swizzle = env
            .tile_pipeline()
            .and_then(|tp| tp.b_swizzle.clone())
            .or(node_smem_swizzle);
        let resolve_dense_fp_cast = |fmt_opt: Option<&OperandFormat>,
                                     tensor: TensorId,
                                     target_elem: MatrixElem,
                                     skip: bool|
         -> Option<(DType, MatrixElem)> {
            if skip || self.spec.is_block_scaled() {
                return None;
            }
            if !matches!(
                target_elem,
                MatrixElem::F32 | MatrixElem::F16 | MatrixElem::BF16
            ) {
                return None;
            }
            let src_dt = match fmt_opt.map(|f| f.kind()) {
                Some(RepresentationKind::Dense(dt)) => Some(*dt),
                Some(_) => None,
                None => env.ctx.abi.tensor_dtypes.get(&tensor).copied(),
            }?;
            if !matches!(src_dt, DType::F16 | DType::BF16 | DType::F32) {
                return None;
            }
            if seismic_schedule::dense_dtype_matches_matrix_elem(src_dt, target_elem) {
                return None;
            }
            Some((src_dt, target_elem))
        };
        let a_fp_cast =
            resolve_dense_fp_cast(a_format_opt, self.a_tensor, self.spec.a, self.a_needs_e2m1_quant);
        let b_fp_cast =
            resolve_dense_fp_cast(b_format_opt, self.b_tensor, self.spec.b, b_is_inreg_mma16);
        let (a_pitch, a_base_aligned_16b) = dense_stage_pitch(
            b, env,
            self.a_tensor, a_format_opt, batched_rank3.map(|b3| b3.a_group_axis), a_elem_bytes,
        )?;
        let (b_pitch, b_base_aligned_16b) = dense_stage_pitch(
            b, env,
            self.b_tensor, b_format_opt, batched_rank3.map(|b3| b3.b_group_axis), b_elem_bytes,
        )?;
        let a_stage_raw = PrefillOperandStage::new_with_env(
            b,
            env,
            SMEM_SLOT_MMA_STAGE_A,
            a_base,
            a_base_aligned_16b,
            tile_m_origin,
            m_ext,
            eff_tile_m,
            a_smem_rows,
            eff_tile_k,
            k_ext,
            k_substeps,
            split_k_substeps_in_smem,
            stage_count,
            self.use_cp_async,
            if self.a_needs_e2m1_quant { 2048 } else { 256 },
            self.a_elems_per_block,
            self.a_bytes_per_block,
            self.a_planes.as_ref(),
            if self.a_needs_e2m1_quant {
                None
            } else {
                self.a_resident
            },
            a_fp_cast,
            a_pitch,
        )?;
        let a_stage = if can_hoist_ldmatrix_frags || is_warpgroup {
            a_stage_raw.with_smem_swizzle(tp_a_swizzle.as_ref())
        } else {
            a_stage_raw
        };
        let b_stage_opt = if b_is_inreg_mma16 {
            None
        } else {
            let b_stage_raw = PrefillOperandStage::new_with_env(
                b,
                env,
                SMEM_SLOT_MMA_STAGE_B,
                b_base,
                b_base_aligned_16b,
                tile_n_origin,
                n_ext,
                eff_tile_n,
                b_smem_rows,
                eff_tile_k,
                k_ext,
                k_substeps,
                split_k_substeps_in_smem,
                stage_count,
                self.use_cp_async,
                256,
                self.b_elems_per_block,
                self.b_bytes_per_block,
                self.b_planes.as_ref(),
                self.b_resident,
                b_fp_cast,
                b_pitch,
            )?;
            Some(if can_hoist_ldmatrix_frags || is_warpgroup {
                b_stage_raw.with_smem_swizzle(tp_b_swizzle.as_ref())
            } else {
                b_stage_raw
            })
        };
        let any_cp_async = a_stage.uses_cp_async()
            || b_stage_opt.as_ref().is_some_and(|s| s.uses_cp_async());
        if let Some(sg_stage_bytes) = env
            .tile_pipeline()
            .and_then(|tp| {
                pipeline_smem_slot(&tp.smem_layout, SMEM_SLOT_PIPELINE_SG_STAGE)
                    .map(|s| s.byte_len)
            })
            .filter(|&len| len > 0)
        {
            let sg_stage_off = solve_cta_smem_slot(
                b,
                env,
                "contract_pipeline_mma_sg_stage",
                SMEM_SLOT_PIPELINE_SG_STAGE,
                16,
                sg_stage_bytes,
            )?;
            b.bind_mma_subgroup_stage(sg_stage_off, sg_stage_bytes)?;
        }

        let zero_u = b.const_u32(0);
        let one_u = b.const_u32(1);
        let lane = b.subgroup_lane_id();
        let warp_id = b.subgroup_id();
        let participant_id = if whole_group {
            zero_u
        } else if is_warpgroup {
            b.shr_u32(warp_id, b.const_u32(2))
        } else {
            warp_id
        };
        let lane_row0 = b.shr_u32(lane, b.const_u32(2));
        let lane_row1 = b.add_u32(lane_row0, b.const_u32(8));
        let lane_t = b.and_u32(lane, b.const_u32(3));
        let is_t1 = b.cmp_u32(SimtCmp::Eq, lane_t, one_u);

        let (warp_m, warp_n) = if warps_m == 1 {
            (zero_u, participant_id)
        } else if warps_n == 1 {
            (participant_id, zero_u)
        } else if warps_n.is_power_of_two() {
            (
                b.shr_u32(participant_id, b.const_u32(warps_n.trailing_zeros())),
                b.and_u32(participant_id, b.const_u32(warps_n - 1)),
            )
        } else {
            let wn_u = b.const_u32(warps_n);
            (
                b.cvt_u64_to_u32(b.div_u64(
                    b.cvt_u32_to_u64(participant_id),
                    b.const_u64(u64::from(warps_n)),
                )),
                b.rem_u32(participant_id, wn_u),
            )
        };

        let contiguous_n = n_slices % warps_n == 0;
        let warp_n_contig_base = if contiguous_n && warps_n > 1 {
            b.mul_u32(warp_n, b.const_u32(n_passes))
        } else {
            zero_u
        };
        let warp_m_slice = |b: &B, mp: u32| -> B::U32 {
            let base = mp * warps_m;
            if warps_m == 1 {
                b.const_u32(base)
            } else if base == 0 {
                warp_m
            } else {
                b.add_u32(warp_m, b.const_u32(base))
            }
        };
        let warp_n_slice = |b: &B, np: u32| -> B::U32 {
            if warps_n == 1 {
                b.const_u32(np)
            } else if contiguous_n {
                if np == 0 {
                    warp_n_contig_base
                } else {
                    b.add_u32(warp_n_contig_base, b.const_u32(np))
                }
            } else {
                let base = np * warps_n;
                if base == 0 {
                    warp_n
                } else {
                    b.add_u32(warp_n, b.const_u32(base))
                }
            }
        };

        // Hoist per-warp `Layout::Mma16` quantized B-fragment loaders outside the K-loop
        // (zero B SMEM, zero warp shuffles, direct coalesced global -> B-frag registers).
        let b_inreg_mma16_loaders: Option<Vec<Mma16BFragLoader<B>>> = if b_is_inreg_mma16 {
            if n_passes % 2 != 0 || eff_tile_n % 16 != 0 || !contiguous_n {
                return Err(format!(
                    "in-register Mma16 quantized MMA requires even n_passes (got {n_passes}), \
                     tile_n % 16 == 0 (got {eff_tile_n}), and contiguous N warp assignment"
                ));
            }
            let b_format = b_format_opt.expect("b_is_inreg_mma16 guarantees b_format");
            if self.spec.b == MatrixElem::F16 && !b_format.decoded_range_fits_f16() {
                return Err(format!(
                    "F16 MMA B-fragment narrowing forbidden for format '{}' whose finite decoded range can exceed [-65504, 65504] (use BF16 MMA or F32 streaming)",
                    b_format.name()
                ));
            }
            let n_pairs = n_passes / 2;
            let k_val64 = match k_ext.static_val {
                Some(k_val) => SimtVal64::Const(u64::from(k_val)),
                None => SimtVal64::U32(k_ext.runtime),
            };
            let access_mode = env
                .tile_pipeline()
                .map(|tp| match tp.b_load {
                    TileAsyncLoadKind::DirectDeviceTensor { access_mode } => access_mode,
                    _ => seismic_schedule::AccessMode::Default,
                })
                .unwrap_or(seismic_schedule::AccessMode::Default);
            let exact_n = n_ext.static_val.is_some_and(|n| n % eff_tile_n == 0);
            let cta_n_tile_base = b.shr_u32(tile_n_origin, b.const_u32(4));
            let mut loaders = Vec::with_capacity(n_pairs as usize);
            for p in 0..n_pairs {
                let ns_even = warp_n_slice(b, 2 * p);
                let tile_in_cta = b.shr_u32(ns_even, one_u);
                let n_tile_idx = b.add_u32(cta_n_tile_base, tile_in_cta);
                let addr_tile_idx = if exact_n {
                    n_tile_idx
                } else {
                    let row_base = b.shl_u32(n_tile_idx, b.const_u32(4));
                    let in_n = b.cmp_u32(SimtCmp::Lt, row_base, global_n);
                    b.selp_u32(n_tile_idx, zero_u, in_n)
                };
                loaders.push(Mma16BFragLoader::new(
                    b,
                    self.b_tensor,
                    b_base,
                    b_base_aligned_16b,
                    b_format,
                    k_val64,
                    k_ext.static_val,
                    addr_tile_idx,
                    lane,
                    lane_row0,
                    access_mode,
                )?);
            }
            Some(loaders)
        } else {
            None
        };

        // When quantizing F16 activations to NVFP4 on-the-fly, compute per-row
        // power-of-two global scale `g[r] >= 1.0` across the full K extent of each
        // CTA row `r in 0..eff_tile_m` (matching `operand_rows.seismic:35-46`).
        let row_global_scales: Option<Vec<(B::F32, B::F32)>> =
            if self.spec.is_block_scaled() && self.a_needs_e2m1_quant {
                if self.a_elems_per_block != 1 || self.a_bytes_per_block != 2 {
                    return Err(format!(
                        "online E2M1 activation quantization requires dense F16 A (elems_per_block=1, bytes_per_block=2), got ({}, {})",
                        self.a_elems_per_block, self.a_bytes_per_block
                    ));
                }
                let node_a_dtype = match &node.kind {
                    ScheduledNodeKind::Contract { recipes, .. } => recipes
                        .iter()
                        .find(|(t, _)| *t == self.a_tensor)
                        .and_then(|(_, r)| match r.format().kind() {
                            RepresentationKind::Dense(dt) => Some(*dt),
                            RepresentationKind::Packed(_)
                            | RepresentationKind::PackedRows(_)
                            | RepresentationKind::External(_) => None,
                        }),
                    ScheduledNodeKind::ControlOrScalar { .. }
                    | ScheduledNodeKind::ExactOrderedParallelOut { .. }
                    | ScheduledNodeKind::PartitionedReduce { .. }
                    | ScheduledNodeKind::ChunkedWy { .. }
                    | ScheduledNodeKind::MatrixChunkedWy { .. }
                    | ScheduledNodeKind::PreQuantizeActI8 { .. } => None,
                };
                let ctx_a_dtype = env.ctx.abi.tensor_dtypes.get(&self.a_tensor).copied().or_else(|| {
                    env.ctx.abi.tensor_formats.get(&self.a_tensor).and_then(|f| {
                        match f.kind() {
                            RepresentationKind::Dense(dt) => Some(*dt),
                            RepresentationKind::Packed(_)
                            | RepresentationKind::PackedRows(_)
                            | RepresentationKind::External(_) => None,
                        }
                    })
                });
                let a_dtype = node_a_dtype.or(ctx_a_dtype);
                if a_dtype != Some(DType::F16)
                    || (node_a_dtype.is_some()
                        && ctx_a_dtype.is_some()
                        && node_a_dtype != ctx_a_dtype)
                {
                    return Err(format!(
                        "online E2M1 activation quantization requires dense F16 A, got node={node_a_dtype:?} ctx={ctx_a_dtype:?}"
                    ));
                }
                let a_row_bytes64 = a_pitch.unwrap_or_else(|| {
                    physical_k_bytes_simt64(b, k_ext, self.a_elems_per_block, self.a_bytes_per_block)
                });
                // For even K, every row starts at 0 mod 4 so scan 32-bit F16 pairs over
                // `0..(K / 2)` with 64-bit byte offsets. For odd K (static or dynamic),
                // odd rows start at 2 mod 4, so scan 2-byte-aligned `ld_global_u16` over
                // `0..K` with 64-bit byte offsets — zero misalignment and zero OOB reads.
                let a_cta_delta =
                    mul_simt64(b, SimtVal64::U32(tile_m_origin), a_row_bytes64)?;
                let a_cta_base = b.add_base_u64(a_base, a_cta_delta.into_u64(b));
                let smem_row_g = solve_cta_smem_slot(
                    b,
                    env,
                    "contract_pipeline_online_e2m1_row_g",
                    SMEM_SLOT_PIPELINE_A_SCALE,
                    16,
                    eff_tile_m * 4,
                )?;
                let row_passes = eff_tile_m.div_ceil(block_threads);
                for rp in 0..row_passes {
                    let row_local = if rp == 0 {
                        tid
                    } else {
                        b.add_u32(tid, b.const_u32(rp * block_threads))
                    };
                    let is_row_leader = b.cmp_u32(SimtCmp::Lt, row_local, tile_m_u);
                    b.if_else(
                        is_row_leader,
                        |b| {
                            let row_global = b.add_u32(tile_m_origin, row_local);
                            let row_valid = b.cmp_u32(SimtCmp::Lt, row_global, global_m);
                            let smem_g_off =
                                b.add_u32(smem_row_g, b.mul_u32(row_local, b.const_u32(4)));
                            b.if_else(
                                row_valid,
                                |b| {
                                    let row_amax_bits = b.alloc_u32(zero_u);
                                    let row_delta =
                                        mul_simt64(b, SimtVal64::U32(row_local), a_row_bytes64)?;
                                    let row_base =
                                        b.add_base_u64(a_cta_base, row_delta.into_u64(b));
                                    let c0x7fff_ffff = b.const_u32(0x7FFF_FFFF);
                                    let emit_u32_pair_scan = |b: &B| -> Result<(), String> {
                                        let k_words = match k_ext.static_val {
                                            Some(kv) => b.const_u32(kv / 2),
                                            None => b.shr_u32(k_ext.runtime, one_u),
                                        };
                                        let mask_lo16 = b.const_u32(0xFFFF);
                                        let hi16_mask = b.const_u32(0xFFFF_0000);
                                        let c4 = b.const_u32(4);
                                        b.for_loop_u32(
                                            zero_u,
                                            k_words,
                                            one_u,
                                            None,
                                            |b, word_idx| {
                                                let word_addr = b.add_base_u64(
                                                    row_base,
                                                    b.mul_wide_u32(word_idx, c4),
                                                );
                                                let w = b.ld_global_u32(word_addr, zero_u, false);
                                                let f_lo = b.f16x2_sum_to_f32(
                                                    b.bitcast_u32_to_f16x2(b.and_u32(w, mask_lo16)),
                                                );
                                                let f_hi = b.f16x2_sum_to_f32(
                                                    b.bitcast_u32_to_f16x2(b.and_u32(w, hi16_mask)),
                                                );
                                                let a_lo_bits = b.and_u32(
                                                    b.bitcast_f32_to_u32(f_lo),
                                                    c0x7fff_ffff,
                                                );
                                                let a_hi_bits = b.and_u32(
                                                    b.bitcast_f32_to_u32(f_hi),
                                                    c0x7fff_ffff,
                                                );
                                                b.assign_u32(
                                                    row_amax_bits,
                                                    b.max_u32(
                                                        row_amax_bits,
                                                        b.max_u32(a_lo_bits, a_hi_bits),
                                                    ),
                                                );
                                                Ok(())
                                            },
                                        )
                                    };
                                    let emit_u16_scan = |b: &B| -> Result<(), String> {
                                        let c2 = b.const_u32(2);
                                        b.for_loop_u32(
                                            zero_u,
                                            k_ext.runtime,
                                            one_u,
                                            None,
                                            |b, elem_idx| {
                                                let elem_addr = b.add_base_u64(
                                                    row_base,
                                                    b.mul_wide_u32(elem_idx, c2),
                                                );
                                                let h = b.ld_global_u16(elem_addr, zero_u);
                                                let f = b.cvt_f16_to_f32(h);
                                                let a_bits = b.and_u32(
                                                    b.bitcast_f32_to_u32(f),
                                                    c0x7fff_ffff,
                                                );
                                                b.assign_u32(
                                                    row_amax_bits,
                                                    b.max_u32(row_amax_bits, a_bits),
                                                );
                                                Ok(())
                                            },
                                        )
                                    };
                                    match k_ext.static_val {
                                        Some(kv) if kv % 2 == 0 => {
                                            if a_base_aligned_16b {
                                                emit_u32_pair_scan(b)?;
                                            } else {
                                                let row_aligned_4b = b.cmp_u32(
                                                    SimtCmp::Eq,
                                                    b.and_u32(
                                                        b.cvt_u64_to_u32(row_base),
                                                        b.const_u32(3),
                                                    ),
                                                    zero_u,
                                                );
                                                b.if_else(
                                                    row_aligned_4b,
                                                    emit_u32_pair_scan,
                                                    emit_u16_scan,
                                                )?;
                                            }
                                        }
                                        Some(_) => emit_u16_scan(b)?,
                                        None => {
                                            let even_k = b.cmp_u32(
                                                SimtCmp::Eq,
                                                b.and_u32(k_ext.runtime, one_u),
                                                zero_u,
                                            );
                                            let can_u32_pair = if a_base_aligned_16b {
                                                even_k
                                            } else {
                                                let row_aligned_4b = b.cmp_u32(
                                                    SimtCmp::Eq,
                                                    b.and_u32(
                                                        b.cvt_u64_to_u32(row_base),
                                                        b.const_u32(3),
                                                    ),
                                                    zero_u,
                                                );
                                                b.and_pred(row_aligned_4b, even_k)
                                            };
                                            b.if_else(
                                                can_u32_pair,
                                                emit_u32_pair_scan,
                                                emit_u16_scan,
                                            )?;
                                        }
                                    }
                                    let g = compute_nvfp4_row_global_scale(
                                        b,
                                        b.bitcast_u32_to_f32(row_amax_bits),
                                    );
                                    b.st_shared_f32(smem_g_off, g);
                                    Ok(())
                                },
                                |b| {
                                    b.st_shared_f32(smem_g_off, b.const_f32(1.0));
                                    Ok(())
                                },
                            )
                        },
                        |_| Ok(()),
                    )?;
                }
                b.barrier();
                let mut per_mp = Vec::with_capacity(m_passes as usize);
                for mp in 0..m_passes {
                    let ms = warp_m_slice(b, mp);
                    let r0 = if m_slices == 1 {
                        lane_row0
                    } else {
                        b.add_u32(b.shl_u32(ms, b.const_u32(4)), lane_row0)
                    };
                    let r1 = if m_slices == 1 {
                        lane_row1
                    } else {
                        b.add_u32(b.shl_u32(ms, b.const_u32(4)), lane_row1)
                    };
                    let g_row0 =
                        b.ld_shared_f32(b.add_u32(smem_row_g, b.mul_u32(r0, b.const_u32(4))));
                    let g_row1 =
                        b.ld_shared_f32(b.add_u32(smem_row_g, b.mul_u32(r1, b.const_u32(4))));
                    per_mp.push((g_row0, g_row1));
                }
                Some(per_mp)
            } else {
                None
            };

        let step_u = b.const_u32(k_step);
        let k_substeps_u = b.const_u32(k_substeps);
        let a_k_tile_stride_u64 =
            physical_k_bytes_u64(eff_tile_k, self.a_elems_per_block, self.a_bytes_per_block);
        let a_k_tile_stride_val = u32::try_from(a_k_tile_stride_u64).map_err(|_| {
            format!("prefill MMA A k-tile stride ({a_k_tile_stride_u64}) exceeds u32")
        })?;
        let b_k_tile_stride_val = if b_stage_opt.is_some() {
            let b_k_tile_stride_u64 =
                physical_k_bytes_u64(eff_tile_k, self.b_elems_per_block, self.b_bytes_per_block);
            u32::try_from(b_k_tile_stride_u64).map_err(|_| {
                format!("prefill MMA B k-tile stride ({b_k_tile_stride_u64}) exceeds u32")
            })?
        } else {
            0u32
        };
        let a_k_tile_stride64 = b.const_u64(u64::from(a_k_tile_stride_val));
        let b_k_tile_stride64 = b.const_u64(u64::from(b_k_tile_stride_val));

        // Prologue: fill stages `0..(stage_count - 1)` so `stage_count - 1`
        // async groups are in-flight before entering the main K-loop.
        let prologue_stages = stage_count - 1;
        for st in 0..prologue_stages {
            let k_off = st * k_step;
            let emit_prologue = match k_ext.static_val {
                Some(k_val) => (k_off < k_val).then_some(None),
                None => Some(Some(b.cmp_u32(SimtCmp::Lt, b.const_u32(k_off), k_limit))),
            };
            if let Some(prologue_pred) = emit_prologue {
                let st_opt = if st == 0 { None } else { Some(b.const_u32(st)) };
                let kb_st = b.const_u32(st * k_substeps);
                let k_start_st = ResolvedExtent {
                    runtime: b.const_u32(k_off),
                    static_val: Some(k_off),
                };
                let a_off_st =
                    SimtVal64::Const(u64::from(st) * u64::from(a_k_tile_stride_val));
                let b_off_st =
                    SimtVal64::Const(u64::from(st) * u64::from(b_k_tile_stride_val));
                a_stage.emit_stage_copy(
                    b,
                    tid,
                    block_threads,
                    st_opt,
                    kb_st,
                    k_start_st,
                    a_off_st,
                    prologue_pred,
                )?;
                if let Some(ref b_stage) = b_stage_opt {
                    b_stage.emit_stage_copy(
                        b,
                        tid,
                        block_threads,
                        st_opt,
                        kb_st,
                        k_start_st,
                        b_off_st,
                        prologue_pred,
                    )?;
                }
            }
            if any_cp_async {
                b.cp_async_commit()?;
            }
        }
        if any_cp_async {
            b.cp_async_wait_group(stage_count - 2)?;
        }
        b.barrier_shared();

        let read_stage_var = b.alloc_u32(zero_u);
        let write_stage_var = b.alloc_u32(b.const_u32(prologue_stages));
        let kb_idx = b.alloc_u32(zero_u);
        let prefetch_kb = b.alloc_u32(b.const_u32(prologue_stages * k_substeps));
        let prefetch_a_k_bytes = b.alloc_u64(b.const_u64(
            u64::from(prologue_stages) * u64::from(a_k_tile_stride_val),
        ));
        let prefetch_b_k_bytes = b.alloc_u64(b.const_u64(
            u64::from(prologue_stages) * u64::from(b_k_tile_stride_val),
        ));
        let prefetch_k_delta64 = b.const_u64(u64::from(prologue_stages) * u64::from(k_step));
        let k_limit64 = b.cvt_u32_to_u64(k_limit);
        let stage_count_u = b.const_u32(stage_count);
        let stage_mask_u = b.const_u32(stage_count - 1);

        let k_tiles = ceil_div_const_u32(b, k_ext, k_step);
        b.for_loop_u32(zero_u, k_tiles, one_u, None, |b, tile_idx| {
            let k_idx = b.mul_u32(tile_idx, step_u);
            let read_stage = read_stage_var;
            let write_stage = write_stage_var;
            let cur_kb = kb_idx;
            let cur_prefetch_kb = prefetch_kb;
            let cur_prefetch_a = SimtVal64::U64(prefetch_a_k_bytes);
            let cur_prefetch_b = SimtVal64::U64(prefetch_b_k_bytes);
            let prefetch_k64 = b.add_base_u64(b.cvt_u32_to_u64(k_idx), prefetch_k_delta64);
            let in_k = b.cmp_u64(SimtCmp::Lt, prefetch_k64, k_limit64);
            let prefetch_k_start = ResolvedExtent {
                runtime: b.cvt_u64_to_u32(prefetch_k64),
                static_val: None,
            };
            let use_reg_buf_a =
                !any_cp_async && register_buffered_copy && a_stage.supports_reg_buffered_copy();
            let use_reg_buf_b = !any_cp_async
                && register_buffered_copy
                && b_stage_opt
                    .as_ref()
                    .is_some_and(PrefillOperandStage::supports_reg_buffered_copy);
            let a_reg_chunks = if use_reg_buf_a {
                Some(a_stage.emit_stage_load_regs(
                    b,
                    tid,
                    block_threads,
                    prefetch_k_start,
                    cur_prefetch_a,
                    Some(in_k),
                )?)
            } else {
                a_stage.emit_stage_copy(
                    b,
                    tid,
                    block_threads,
                    Some(write_stage),
                    cur_prefetch_kb,
                    prefetch_k_start,
                    cur_prefetch_a,
                    Some(in_k),
                )?;
                None
            };
            let b_reg_chunks = if let Some(ref b_stage) = b_stage_opt {
                if use_reg_buf_b {
                    Some(b_stage.emit_stage_load_regs(
                        b,
                        tid,
                        block_threads,
                        prefetch_k_start,
                        cur_prefetch_b,
                        Some(in_k),
                    )?)
                } else {
                    b_stage.emit_stage_copy(
                        b,
                        tid,
                        block_threads,
                        Some(write_stage),
                        cur_prefetch_kb,
                        prefetch_k_start,
                        cur_prefetch_b,
                        Some(in_k),
                    )?;
                    None
                }
            } else {
                None
            };
            if any_cp_async {
                b.cp_async_commit()?;
            }

            let emit_warp_mma_passes = |b: &B| -> Result<(), String> {
                if self.spec.is_block_scaled() {
                    let b_stage = b_stage_opt
                        .as_ref()
                        .ok_or_else(|| "block-scaled MMA requires SMEM-staged B".to_string())?;
                    // Register-blocked 2D outer product across `m_passes x n_passes`
                    // for each `ks in 0..k_substeps`: every A-fragment and B-fragment
                    // is loaded from SMEM (or quantized) exactly once per K-substep.
                    let preload_a = 5 * m_passes <= 3 * n_passes && !self.a_needs_e2m1_quant;
                    let use_paired_prefetch = contiguous_n
                        && n_passes % 2 == 0
                        && m_slices % warps_m == 0
                        && b_stage.is_resident_mma16()
                        && !self.a_needs_e2m1_quant;
                    if use_paired_prefetch {
                        // Zero-bank-conflict `LDS.128` paired B-tile loading with
                        // double-buffered register-fragment prefetching across
                        // `(np_pair, mp, ks)` so SMEM load latency (~28 cyc) is hidden
                        // behind independent `m16n8k64` MMAs.
                        let n_pairs = n_passes / 2;
                        let warp_t_base = if warps_n == 1 {
                            zero_u
                        } else {
                            b.mul_u32(warp_n, b.const_u32(n_pairs))
                        };
                        let pair_t_in_cta = |b: &B, p: u32| -> B::U32 {
                            if warps_n == 1 {
                                b.const_u32(p)
                            } else if p == 0 {
                                warp_t_base
                            } else {
                                b.add_u32(warp_t_base, b.const_u32(p))
                            }
                        };
                        let load_a_mp = |b: &B, mp: u32, ks: u32| -> ([B::U32; 4], B::U32) {
                            let ms = warp_m_slice(b, mp);
                            a_stage.load_a_frag_nvfp4(
                                b,
                                read_stage,
                                cur_kb,
                                ms,
                                m_slices == 1,
                                ks,
                                lane,
                                lane_row0,
                                lane_row1,
                                lane_t,
                                is_t1,
                                false,
                                None,
                            )
                        };
                        if preload_a {
                            let load_all_a = |b: &B, ks: u32| -> Vec<([B::U32; 4], B::U32)> {
                                (0..m_passes).map(|mp| load_a_mp(b, mp, ks)).collect()
                            };
                            let mut a_cur = load_all_a(b, 0);
                            let mut b_cur = b_stage.load_b_pair_mma16(
                                b,
                                read_stage,
                                cur_kb,
                                pair_t_in_cta(b, 0),
                                0,
                                lane,
                                lane_row0,
                            );
                            for ks in 0..k_substeps {
                                for p in 0..n_pairs {
                                    let mut a_next = None;
                                    let mut b_next = None;
                                    if p + 1 < n_pairs {
                                        b_next = Some(b_stage.load_b_pair_mma16(
                                            b,
                                            read_stage,
                                            cur_kb,
                                            pair_t_in_cta(b, p + 1),
                                            ks,
                                            lane,
                                            lane_row0,
                                        ));
                                    } else if ks + 1 < k_substeps {
                                        a_next = Some(load_all_a(b, ks + 1));
                                        b_next = Some(b_stage.load_b_pair_mma16(
                                            b,
                                            read_stage,
                                            cur_kb,
                                            pair_t_in_cta(b, 0),
                                            ks + 1,
                                            lane,
                                            lane_row0,
                                        ));
                                    }
                                    let ((ref b_even, sfb_even), (ref b_odd, sfb_odd)) = b_cur;
                                    let b_even_op = MmaOperand::OpaqueFragment(
                                        b.mma_pack_fragment(MmaFragRole::B, self.spec.b, b_even)?,
                                    );
                                    let b_odd_op = MmaOperand::OpaqueFragment(
                                        b.mma_pack_fragment(MmaFragRole::B, self.spec.b, b_odd)?,
                                    );
                                    let np_even = 2 * p;
                                    let np_odd = 2 * p + 1;
                                    for mp in 0..m_passes {
                                        let (ref a_frags, sfa) = a_cur[mp as usize];
                                        let a_op = MmaOperand::OpaqueFragment(
                                            b.mma_pack_fragment(
                                                MmaFragRole::A,
                                                self.spec.a,
                                                a_frags,
                                            )?,
                                        );
                                        let idx_even = (mp * n_passes + np_even) as usize;
                                        let _ = b.mma_step(
                                            &self.spec,
                                            &a_op,
                                            &b_even_op,
                                            accs[idx_even].clone(),
                                            Some(MmaScaleOperand::for_spec(&self.spec, sfa, sfb_even)?),
                                        )?;
                                    }
                                    for mp in 0..m_passes {
                                        let (ref a_frags, sfa) = a_cur[mp as usize];
                                        let a_op = MmaOperand::OpaqueFragment(
                                            b.mma_pack_fragment(
                                                MmaFragRole::A,
                                                self.spec.a,
                                                a_frags,
                                            )?,
                                        );
                                        let idx_odd = (mp * n_passes + np_odd) as usize;
                                        let _ = b.mma_step(
                                            &self.spec,
                                            &a_op,
                                            &b_odd_op,
                                            accs[idx_odd].clone(),
                                            Some(MmaScaleOperand::for_spec(&self.spec, sfa, sfb_odd)?),
                                        )?;
                                    }
                                    if let Some(bn) = b_next {
                                        b_cur = bn;
                                    }
                                    if let Some(an) = a_next {
                                        a_cur = an;
                                    }
                                }
                            }
                        } else {
                            // Preload all `n_pairs` B pairs (`LDS.128` each) and
                            // double-buffer A across `mp in 0..m_passes` (e.g. 4x4
                            // warp tile for 128x128x128 with 8 warps: 2 B LDS.128 +
                            // 4 A LDS.128, each hidden behind 4 independent MMAs).
                            let load_all_b = |b: &B, ks: u32| {
                                (0..n_pairs)
                                    .map(|p| {
                                        b_stage.load_b_pair_mma16(
                                            b,
                                            read_stage,
                                            cur_kb,
                                            pair_t_in_cta(b, p),
                                            ks,
                                            lane,
                                            lane_row0,
                                        )
                                    })
                                    .collect::<Vec<_>>()
                            };
                            let mut b_cur = load_all_b(b, 0);
                            let mut a_cur = load_a_mp(b, 0, 0);
                            for ks in 0..k_substeps {
                                for mp in 0..m_passes {
                                    let mut a_next = None;
                                    let mut b_next = None;
                                    if mp + 1 < m_passes {
                                        a_next = Some(load_a_mp(b, mp + 1, ks));
                                    } else if ks + 1 < k_substeps {
                                        b_next = Some(load_all_b(b, ks + 1));
                                        a_next = Some(load_a_mp(b, 0, ks + 1));
                                    }
                                    let (ref a_frags, sfa) = a_cur;
                                    let a_op = MmaOperand::OpaqueFragment(b.mma_pack_fragment(
                                        MmaFragRole::A,
                                        self.spec.a,
                                        a_frags,
                                    )?);
                                    for p in 0..n_pairs {
                                        let ((ref b_even, sfb_even), (ref b_odd, sfb_odd)) =
                                            b_cur[p as usize];
                                        let b_even_op = MmaOperand::OpaqueFragment(
                                            b.mma_pack_fragment(
                                                MmaFragRole::B,
                                                self.spec.b,
                                                b_even,
                                            )?,
                                        );
                                        let b_odd_op = MmaOperand::OpaqueFragment(
                                            b.mma_pack_fragment(
                                                MmaFragRole::B,
                                                self.spec.b,
                                                b_odd,
                                            )?,
                                        );
                                        let idx_even = (mp * n_passes + 2 * p) as usize;
                                        let idx_odd = (mp * n_passes + 2 * p + 1) as usize;
                                        let _ = b.mma_step(
                                            &self.spec,
                                            &a_op,
                                            &b_even_op,
                                            accs[idx_even].clone(),
                                            Some(MmaScaleOperand::for_spec(&self.spec, sfa, sfb_even)?),
                                        )?;
                                        let _ = b.mma_step(
                                            &self.spec,
                                            &a_op,
                                            &b_odd_op,
                                            accs[idx_odd].clone(),
                                            Some(MmaScaleOperand::for_spec(&self.spec, sfa, sfb_odd)?),
                                        )?;
                                    }
                                    if let Some(an) = a_next {
                                        a_cur = an;
                                    }
                                    if let Some(bn) = b_next {
                                        b_cur = bn;
                                    }
                                }
                            }
                        }
                    } else {
                        for ks in 0..k_substeps {
                            if preload_a {
                                let mut a_loaded: Vec<([B::U32; 4], B::U32)> =
                                    Vec::with_capacity(m_passes as usize);
                                for mp in 0..m_passes {
                                    let ms_base = mp * warps_m;
                                    let ms_raw = warp_m_slice(b, mp);
                                    let ms = if mp > 0 && ms_base + warps_m > m_slices {
                                        let p =
                                            b.cmp_u32(SimtCmp::Lt, ms_raw, b.const_u32(m_slices));
                                        b.selp_u32(ms_raw, zero_u, p)
                                    } else {
                                        ms_raw
                                    };
                                    let g_rows =
                                        row_global_scales.as_ref().map(|v| v[mp as usize]);
                                    a_loaded.push(a_stage.load_a_frag_nvfp4(
                                        b,
                                        read_stage,
                                        cur_kb,
                                        ms,
                                        m_slices == 1,
                                        ks,
                                        lane,
                                        lane_row0,
                                        lane_row1,
                                        lane_t,
                                        is_t1,
                                        self.a_needs_e2m1_quant,
                                        g_rows,
                                    ));
                                }
                                for np in 0..n_passes {
                                    let ns_base = np * warps_n;
                                    let ns = warp_n_slice(b, np);
                                    let emit_n_col = |b: &B| -> Result<(), String> {
                                        let (b_pair, sfb) = b_stage.load_b_frag_nvfp4(
                                            b,
                                            read_stage,
                                            cur_kb,
                                            ns,
                                            n_slices == 1,
                                            ks,
                                            lane,
                                            lane_row0,
                                            lane_t,
                                        );
                                        let b_op = MmaOperand::OpaqueFragment(
                                            b.mma_pack_fragment(
                                                MmaFragRole::B,
                                                self.spec.b,
                                                &b_pair,
                                            )?,
                                        );
                                        for mp in 0..m_passes {
                                            let ms_base = mp * warps_m;
                                            let ms = warp_m_slice(b, mp);
                                            let (ref a_frags, sfa) = a_loaded[mp as usize];
                                            let a_op = MmaOperand::OpaqueFragment(
                                                b.mma_pack_fragment(
                                                    MmaFragRole::A,
                                                    self.spec.a,
                                                    a_frags,
                                                )?,
                                            );
                                            let acc_idx = (mp * n_passes + np) as usize;
                                            if mp > 0 && ms_base + warps_m > m_slices {
                                                let p = b.cmp_u32(
                                                    SimtCmp::Lt,
                                                    ms,
                                                    b.const_u32(m_slices),
                                                );
                                                b.if_else(
                                                    p,
                                                    |b| {
                                                        let _ = b.mma_step(
                                                            &self.spec,
                                                            &a_op,
                                                            &b_op,
                                                            accs[acc_idx].clone(),
                                                            Some(MmaScaleOperand::for_spec(&self.spec, sfa, sfb)?),
                                                        )?;
                                                        Ok(())
                                                    },
                                                    |_| Ok(()),
                                                )?;
                                            } else {
                                                let _ = b.mma_step(
                                                    &self.spec,
                                                    &a_op,
                                                    &b_op,
                                                    accs[acc_idx].clone(),
                                                    Some(MmaScaleOperand::for_spec(&self.spec, sfa, sfb)?),
                                                )?;
                                            }
                                        }
                                        Ok(())
                                    };
                                    if np > 0 && ns_base + warps_n > n_slices {
                                        let p =
                                            b.cmp_u32(SimtCmp::Lt, ns, b.const_u32(n_slices));
                                        b.if_else(p, emit_n_col, |_| Ok(()))?;
                                    } else {
                                        emit_n_col(b)?;
                                    }
                                }
                            } else {
                                let mut b_loaded: Vec<([B::U32; 2], B::U32)> =
                                    Vec::with_capacity(n_passes as usize);
                                for np in 0..n_passes {
                                    let ns_base = np * warps_n;
                                    let ns_raw = warp_n_slice(b, np);
                                    let ns = if np > 0 && ns_base + warps_n > n_slices {
                                        let p =
                                            b.cmp_u32(SimtCmp::Lt, ns_raw, b.const_u32(n_slices));
                                        b.selp_u32(ns_raw, zero_u, p)
                                    } else {
                                        ns_raw
                                    };
                                    b_loaded.push(b_stage.load_b_frag_nvfp4(
                                        b,
                                        read_stage,
                                        cur_kb,
                                        ns,
                                        n_slices == 1,
                                        ks,
                                        lane,
                                        lane_row0,
                                        lane_t,
                                    ));
                                }
                                for mp in 0..m_passes {
                                    let ms_base = mp * warps_m;
                                    let ms = warp_m_slice(b, mp);
                                    let emit_m_row = |b: &B| -> Result<(), String> {
                                        let g_rows =
                                            row_global_scales.as_ref().map(|v| v[mp as usize]);
                                        let (a_frags, sfa) = a_stage.load_a_frag_nvfp4(
                                            b,
                                            read_stage,
                                            cur_kb,
                                            ms,
                                            m_slices == 1,
                                            ks,
                                            lane,
                                            lane_row0,
                                            lane_row1,
                                            lane_t,
                                            is_t1,
                                            self.a_needs_e2m1_quant,
                                            g_rows,
                                        );
                                        let a_op = MmaOperand::OpaqueFragment(
                                            b.mma_pack_fragment(
                                                MmaFragRole::A,
                                                self.spec.a,
                                                &a_frags,
                                            )?,
                                        );
                                        for np in 0..n_passes {
                                            let ns_base = np * warps_n;
                                            let ns = warp_n_slice(b, np);
                                            let (ref b_pair, sfb) = b_loaded[np as usize];
                                            let b_op = MmaOperand::OpaqueFragment(
                                                b.mma_pack_fragment(
                                                    MmaFragRole::B,
                                                    self.spec.b,
                                                    b_pair,
                                                )?,
                                            );
                                            let acc_idx = (mp * n_passes + np) as usize;
                                            if np > 0 && ns_base + warps_n > n_slices {
                                                let p = b.cmp_u32(
                                                    SimtCmp::Lt,
                                                    ns,
                                                    b.const_u32(n_slices),
                                                );
                                                b.if_else(
                                                    p,
                                                    |b| {
                                                        let _ = b.mma_step(
                                                            &self.spec,
                                                            &a_op,
                                                            &b_op,
                                                            accs[acc_idx].clone(),
                                                            Some(MmaScaleOperand::for_spec(&self.spec, sfa, sfb)?),
                                                        )?;
                                                        Ok(())
                                                    },
                                                    |_| Ok(()),
                                                )?;
                                            } else {
                                                let _ = b.mma_step(
                                                    &self.spec,
                                                    &a_op,
                                                    &b_op,
                                                    accs[acc_idx].clone(),
                                                    Some(MmaScaleOperand::for_spec(&self.spec, sfa, sfb)?),
                                                )?;
                                            }
                                        }
                                        Ok(())
                                    };
                                    if mp > 0 && ms_base + warps_m > m_slices {
                                        let p =
                                            b.cmp_u32(SimtCmp::Lt, ms, b.const_u32(m_slices));
                                        b.if_else(p, emit_m_row, |_| Ok(()))?;
                                    } else {
                                        emit_m_row(b)?;
                                    }
                                }
                            }
                        }
                    }
                } else if let Some(ref loaders) = b_inreg_mma16_loaders {
                    let PrefillOperandKind::Interleaved {
                        smem: smem_a,
                        stage_bytes: a_stage_bytes,
                        k_tile_bytes: a_k_tile_bytes,
                        smem_sub_row_bytes: a_smem_sub_row_bytes,
                        smem_k_substeps: a_smem_k_substeps,
                        ..
                    } = &a_stage.kind
                    else {
                        return Err(
                            "in-register Mma16 quantized MMA requires interleaved dense A in SMEM"
                                .to_string(),
                        );
                    };
                    let read_a_base =
                        b.add_u32(*smem_a, b.mul_u32(read_stage, b.const_u32(*a_stage_bytes)));
                    let a_sub_row_bytes = *a_smem_sub_row_bytes;
                    let a_sub_stage_bytes = a_smem_rows * a_sub_row_bytes;
                    let a_ks_col_bytes = *a_k_tile_bytes / k_substeps.max(1);
                    if *a_stage_bytes % 16 != 0
                        || a_sub_stage_bytes % 16 != 0
                        || (*a_smem_k_substeps <= 1
                            && k_substeps > 1
                            && (*a_k_tile_bytes % k_substeps != 0 || a_ks_col_bytes % 16 != 0))
                    {
                        return Err(format!(
                            "in-register Mma16 MMA A SMEM offsets must be 16-byte aligned (stage={}B, sub_stage={}B, k_tile={}B, k_substeps={}, ks_col={}B)",
                            *a_stage_bytes, a_sub_stage_bytes, *a_k_tile_bytes, k_substeps, a_ks_col_bytes
                        ));
                    }
                    for (p, loader) in loaders.iter().enumerate() {
                        let p_u32 = p as u32;
                        loader.emit_kblock_mma_substeps(
                            b,
                            tile_idx,
                            self.spec.b,
                            env,
                            |b, ks, b_even, b_odd| {
                                let ks_a_base = if ks == 0 {
                                    read_a_base
                                } else if *a_smem_k_substeps > 1 {
                                    b.add_u32(read_a_base, b.const_u32(ks * a_sub_stage_bytes))
                                } else {
                                    b.add_u32(read_a_base, b.const_u32(ks * a_ks_col_bytes))
                                };
                                let b_even_op = MmaOperand::OpaqueFragment(b.mma_pack_fragment(
                                    MmaFragRole::B,
                                    self.spec.b,
                                    &b_even,
                                )?);
                                let b_odd_op = MmaOperand::OpaqueFragment(b.mma_pack_fragment(
                                    MmaFragRole::B,
                                    self.spec.b,
                                    &b_odd,
                                )?);
                                let np_even = 2 * p_u32;
                                let np_odd = 2 * p_u32 + 1;
                                let a_f16_to_bf16 = self.spec.a == MatrixElem::BF16
                                    && env.ctx.abi.tensor_dtypes.get(&self.a_tensor).copied()
                                        == Some(DType::F16);
                                let a_swz = a_stage.smem_swizzle();
                                let ks_a_substage_base = if ks == 0 || *a_smem_k_substeps <= 1 {
                                    read_a_base
                                } else {
                                    b.add_u32(read_a_base, b.const_u32(ks * a_sub_stage_bytes))
                                };
                                let a_col_k_off = if ks == 0 || *a_smem_k_substeps > 1 {
                                    0
                                } else {
                                    ks * a_ks_col_bytes
                                };
                                let ldm_row = b.and_u32(lane, b.const_u32(15));
                                let ldm_col = b.and_u32(lane, b.const_u32(16));
                                for mp in 0..m_passes {
                                    let ms_base = mp * warps_m;
                                    let ms = warp_m_slice(b, mp);
                                    let emit_m_pair = |b: &B| -> Result<(), String> {
                                        let a_tile = if a_f16_to_bf16 {
                                            if a_sub_row_bytes < 32
                                                || a_sub_row_bytes % 16 != 0
                                                || a_col_k_off % 16 != 0
                                                || a_swz.is_some_and(|swz| swz.atom_shift < 4)
                                            {
                                                return Err(format!(
                                                    "in-register Mma16 f16->bf16 ldmatrix requires 16-byte aligned SMEM stride/offset (row_stride={}B, col_off={}B)",
                                                    a_sub_row_bytes, a_col_k_off
                                                ));
                                            }
                                            let a_row = if m_slices == 1 {
                                                ldm_row
                                            } else {
                                                b.add_u32(
                                                    b.mul_u32(ms, b.const_u32(mma_m)),
                                                    ldm_row,
                                                )
                                            };
                                            let col_byte = if a_col_k_off == 0 {
                                                ldm_col
                                            } else {
                                                b.add_u32(ldm_col, b.const_u32(a_col_k_off))
                                            };
                                            let swizzled_col = match a_swz {
                                                Some(swz) => {
                                                    swz.swizzle_byte_in_sub(b, a_row, col_byte)
                                                }
                                                None => col_byte,
                                            };
                                            let ldm_addr = b.add_u32(
                                                ks_a_substage_base,
                                                b.add_u32(
                                                    b.mul_u32(a_row, b.const_u32(a_sub_row_bytes)),
                                                    swizzled_col,
                                                ),
                                            );
                                            let raw_f16x2 = b.ldmatrix_x4(ldm_addr, false)?;
                                            let mask_lo16 = b.const_u32(0x0000_FFFF);
                                            let mask_hi16 = b.const_u32(0xFFFF_0000);
                                            let mut bf16_words = Vec::with_capacity(4);
                                            for w in raw_f16x2 {
                                                let f_lo = b.f16x2_sum_to_f32(
                                                    b.bitcast_u32_to_f16x2(b.and_u32(w, mask_lo16)),
                                                );
                                                let f_hi = b.f16x2_sum_to_f32(
                                                    b.bitcast_u32_to_f16x2(b.and_u32(w, mask_hi16)),
                                                );
                                                bf16_words.push(
                                                    b.pack_f32x2_to_bf16x2_u32(f_lo, f_hi)?,
                                                );
                                            }
                                            MmaOperand::OpaqueFragment(b.mma_pack_fragment(
                                                MmaFragRole::A,
                                                MatrixElem::BF16,
                                                &bf16_words,
                                            )?)
                                        } else if can_hoist_ldmatrix_frags
                                            && a_sub_row_bytes >= 32
                                            && a_sub_row_bytes % 16 == 0
                                        {
                                            // Hoist A into a register-resident fragment once across
                                            // both `b_even_op` and `b_odd_op` (2x fewer A SMEM loads).
                                            load_a_smem_frag_ldmatrix(
                                                b,
                                                self.spec.a,
                                                ks_a_substage_base,
                                                a_sub_row_bytes,
                                                a_col_k_off,
                                                ms,
                                                m_slices == 1,
                                                mma_m,
                                                ldm_row,
                                                ldm_col,
                                                a_swz,
                                            )?
                                        } else {
                                            let a_origin = if m_slices == 1 {
                                                ks_a_base
                                            } else {
                                                b.add_u32(
                                                    ks_a_base,
                                                    b.mul_u32(
                                                        b.mul_u32(ms, b.const_u32(mma_m)),
                                                        b.const_u32(a_sub_row_bytes),
                                                    ),
                                                )
                                            };
                                            MmaOperand::SmemTile {
                                                offset: a_origin,
                                                row_stride_bytes: a_sub_row_bytes,
                                                transpose: false,
                                                elem_dtype: self.spec.a,
                                            }
                                        };
                                        let _ = b.mma_step(
                                            &self.spec,
                                            &a_tile,
                                            &b_even_op,
                                            accs[(mp * n_passes + np_even) as usize].clone(),
                                            None,
                                        )?;
                                        let _ = b.mma_step(
                                            &self.spec,
                                            &a_tile,
                                            &b_odd_op,
                                            accs[(mp * n_passes + np_odd) as usize].clone(),
                                            None,
                                        )?;
                                        Ok(())
                                    };
                                    if mp > 0 && ms_base + warps_m > m_slices {
                                        let p_m =
                                            b.cmp_u32(SimtCmp::Lt, ms, b.const_u32(m_slices));
                                        b.if_else(p_m, emit_m_pair, |_| Ok(()))?;
                                    } else {
                                        emit_m_pair(b)?;
                                    }
                                }
                                Ok(())
                            },
                        )?;
                    }
                } else {
                    let a_is_quantized = a_format_opt
                        .is_some_and(|fmt| !matches!(fmt.kind(), RepresentationKind::Dense(_)))
                        || (a_fp_cast.is_none() && self.a_elems_per_block > 1);
                    let b_is_quantized = b_format_opt
                        .is_some_and(|fmt| !matches!(fmt.kind(), RepresentationKind::Dense(_)))
                        || (b_fp_cast.is_none() && self.b_elems_per_block > 1);
                    if a_is_quantized || b_is_quantized {
                        return Err(format!(
                            "DoubleBufferedTileStage dense Interleaved MMA cannot consume quantized operands directly (a_quantized={a_is_quantized} [epb={}, bpb={}], b_quantized={b_is_quantized} [epb={}, bpb={}]); schedule must select SwarToSmem, QuantizedInt8GroupFold, PackedRows(Mma16), or block-scaled MMA",
                            self.a_elems_per_block,
                            self.a_bytes_per_block,
                            self.b_elems_per_block,
                            self.b_bytes_per_block,
                        ));
                    }
                    let b_stage = b_stage_opt
                        .as_ref()
                        .ok_or_else(|| "dense MMA requires SMEM-staged B".to_string())?;
                    let (PrefillOperandKind::Interleaved {
                        smem: smem_a,
                        stage_bytes: a_stage_bytes,
                        k_tile_bytes: a_k_tile_bytes,
                        smem_sub_row_bytes: a_smem_sub_row_bytes,
                        smem_k_substeps: a_smem_k_substeps,
                        ..
                    }, PrefillOperandKind::Interleaved {
                        smem: smem_b,
                        stage_bytes: b_stage_bytes,
                        k_tile_bytes: b_k_tile_bytes,
                        smem_sub_row_bytes: b_smem_sub_row_bytes,
                        smem_k_substeps: b_smem_k_substeps,
                        ..
                    }) = (&a_stage.kind, &b_stage.kind)
                    else {
                        return Err(
                            "non-block-scaled MMA requires interleaved dense operands".to_string()
                        );
                    };
                    let read_a_base =
                        b.add_u32(*smem_a, b.mul_u32(read_stage, b.const_u32(*a_stage_bytes)));
                    let read_b_base =
                        b.add_u32(*smem_b, b.mul_u32(read_stage, b.const_u32(*b_stage_bytes)));
                    let a_sub_row_bytes = *a_smem_sub_row_bytes;
                    let b_sub_row_bytes = *b_smem_sub_row_bytes;
                    let a_sub_stage_bytes = a_smem_rows * a_sub_row_bytes;
                    let b_sub_stage_bytes = b_smem_rows * b_sub_row_bytes;
                    let a_ks_col_bytes = *a_k_tile_bytes / k_substeps.max(1);
                    let b_ks_col_bytes = *b_k_tile_bytes / k_substeps.max(1);
                    if *a_stage_bytes % 16 != 0
                        || *b_stage_bytes % 16 != 0
                        || a_sub_stage_bytes % 16 != 0
                        || b_sub_stage_bytes % 16 != 0
                        || (*a_smem_k_substeps <= 1
                            && k_substeps > 1
                            && (*a_k_tile_bytes % k_substeps != 0 || a_ks_col_bytes % 16 != 0))
                        || (*b_smem_k_substeps <= 1
                            && k_substeps > 1
                            && (*b_k_tile_bytes % k_substeps != 0 || b_ks_col_bytes % 16 != 0))
                    {
                        return Err(format!(
                            "dense Interleaved MMA requires 16-byte aligned SMEM stage/substep offsets (A: stage={}B sub_stage={}B k_tile={}B ks_col={}B; B: stage={}B sub_stage={}B k_tile={}B ks_col={}B; k_substeps={})",
                            *a_stage_bytes,
                            a_sub_stage_bytes,
                            *a_k_tile_bytes,
                            a_ks_col_bytes,
                            *b_stage_bytes,
                            b_sub_stage_bytes,
                            *b_k_tile_bytes,
                            b_ks_col_bytes,
                            k_substeps,
                        ));
                    }
                    let a_swz = a_stage.smem_swizzle();
                    let b_swz = b_stage.smem_swizzle();
                    let hoist_frags = can_hoist_ldmatrix_frags
                        && a_sub_row_bytes >= 32
                        && a_sub_row_bytes % 16 == 0
                        && b_sub_row_bytes >= 32
                        && b_sub_row_bytes % 16 == 0;
                    if hoist_frags {
                        // Hoist all `a_frags[0..m_passes]` and `b_frags[0..n_passes]`
                        // out of the inner `mp x np` MMA loop via `ldmatrix_x4` +
                        // `mma_pack_fragment`, reducing SMEM fragment loads per `ks`
                        // from `2 * mp * np` to `mp + ceil(np / 2)` (<= `mp + np`)
                        // while applying `a_swz` / `b_swz` symmetrically with staging.
                        let ldm_row = b.and_u32(lane, b.const_u32(15));
                        let ldm_col = b.and_u32(lane, b.const_u32(16));
                        let mut clamped_ms: Vec<B::U32> = Vec::with_capacity(m_passes as usize);
                        for mp in 0..m_passes {
                            let ms_base = mp * warps_m;
                            let ms_raw = warp_m_slice(b, mp);
                            let ms = if mp > 0 && ms_base + warps_m > m_slices {
                                let p = b.cmp_u32(SimtCmp::Lt, ms_raw, b.const_u32(m_slices));
                                b.selp_u32(ms_raw, zero_u, p)
                            } else {
                                ms_raw
                            };
                            clamped_ms.push(ms);
                        }
                        let mut clamped_ns: Vec<B::U32> = Vec::with_capacity(n_passes as usize);
                        for np in 0..n_passes {
                            let ns_base = np * warps_n;
                            let ns_raw = warp_n_slice(b, np);
                            let ns = if np > 0 && ns_base + warps_n > n_slices {
                                let p = b.cmp_u32(SimtCmp::Lt, ns_raw, b.const_u32(n_slices));
                                b.selp_u32(ns_raw, zero_u, p)
                            } else {
                                ns_raw
                            };
                            clamped_ns.push(ns);
                        }
                        for ks in 0..k_substeps {
                            let ks_a_substage_base = if ks == 0 || *a_smem_k_substeps <= 1 {
                                read_a_base
                            } else {
                                b.add_u32(read_a_base, b.const_u32(ks * a_sub_stage_bytes))
                            };
                            let ks_b_substage_base = if ks == 0 || *b_smem_k_substeps <= 1 {
                                read_b_base
                            } else {
                                b.add_u32(read_b_base, b.const_u32(ks * b_sub_stage_bytes))
                            };
                            let a_col_k_off = if ks == 0 || *a_smem_k_substeps > 1 {
                                0
                            } else {
                                ks * a_ks_col_bytes
                            };
                            let b_col_k_off = if ks == 0 || *b_smem_k_substeps > 1 {
                                0
                            } else {
                                ks * b_ks_col_bytes
                            };
                            let b_frags = load_b_smem_frags_ldmatrix(
                                b,
                                self.spec.b,
                                ks_b_substage_base,
                                b_sub_row_bytes,
                                b_col_k_off,
                                &clamped_ns,
                                n_slices == 1,
                                mma_n,
                                lane,
                                b_swz,
                            )?;
                            for mp in 0..m_passes {
                                let ms_base = mp * warps_m;
                                let ms = warp_m_slice(b, mp);
                                let a_frag = load_a_smem_frag_ldmatrix(
                                    b,
                                    self.spec.a,
                                    ks_a_substage_base,
                                    a_sub_row_bytes,
                                    a_col_k_off,
                                    clamped_ms[mp as usize],
                                    m_slices == 1,
                                    mma_m,
                                    ldm_row,
                                    ldm_col,
                                    a_swz,
                                )?;
                                let emit_m_row = |b: &B| -> Result<(), String> {
                                    for np in 0..n_passes {
                                        let ns_base = np * warps_n;
                                        let ns = warp_n_slice(b, np);
                                        let b_frag = &b_frags[np as usize];
                                        let emit_single = |b: &B| -> Result<(), String> {
                                            let _ = b.mma_step(
                                                &self.spec,
                                                &a_frag,
                                                b_frag,
                                                accs[(mp * n_passes + np) as usize].clone(),
                                                None,
                                            )?;
                                            Ok(())
                                        };
                                        if np > 0 && ns_base + warps_n > n_slices {
                                            let p = b.cmp_u32(
                                                SimtCmp::Lt,
                                                ns,
                                                b.const_u32(n_slices),
                                            );
                                            b.if_else(p, emit_single, |_| Ok(()))?;
                                        } else {
                                            emit_single(b)?;
                                        }
                                    }
                                    Ok(())
                                };
                                if mp > 0 && ms_base + warps_m > m_slices {
                                    let p = b.cmp_u32(SimtCmp::Lt, ms, b.const_u32(m_slices));
                                    b.if_else(p, emit_m_row, |_| Ok(()))?;
                                } else {
                                    emit_m_row(b)?;
                                }
                            }
                        }
                    } else {
                        let resolve_wgmma_swizzle = |role: &str,
                                                     swz: Option<SmemXorSwizzleSpec>,
                                                     sub_row_bytes: u32|
                         -> Result<u32, String> {
                            match swz {
                                None => Ok(0),
                                Some(s) => {
                                    let valid_width = matches!(sub_row_bytes, 32 | 64 | 128);
                                    if valid_width
                                        && s.atom_shift == 4
                                        && s.row_shift == 7u32.saturating_sub(sub_row_bytes.trailing_zeros())
                                        && s.chunk_mask == (sub_row_bytes / 16) - 1
                                    {
                                        Ok(sub_row_bytes)
                                    } else {
                                        Err(format!(
                                            "Hopper wgmma {role} SMEM swizzle ({s:?}) does not match hardware 32B/64B/128B swizzle for sub_row_bytes={sub_row_bytes}"
                                        ))
                                    }
                                }
                            }
                        };
                        let (a_wgmma_swz_bytes, b_wgmma_swz_bytes) = if is_warpgroup {
                            let a_swz_b = resolve_wgmma_swizzle("A", a_swz, a_sub_row_bytes)?;
                            let b_swz_b = resolve_wgmma_swizzle("B", b_swz, b_sub_row_bytes)?;
                            b.fence_proxy_async_shared_cta()?;
                            b.warpgroup_mma_fence()?;
                            (a_swz_b, b_swz_b)
                        } else {
                            (0, 0)
                        };
                        for ks in 0..k_substeps {
                            let ks_a_base = if ks == 0 {
                                read_a_base
                            } else if *a_smem_k_substeps > 1 {
                                b.add_u32(read_a_base, b.const_u32(ks * a_sub_stage_bytes))
                            } else {
                                b.add_u32(read_a_base, b.const_u32(ks * a_ks_col_bytes))
                            };
                            let ks_b_base = if ks == 0 {
                                read_b_base
                            } else if *b_smem_k_substeps > 1 {
                                b.add_u32(read_b_base, b.const_u32(ks * b_sub_stage_bytes))
                            } else {
                                b.add_u32(read_b_base, b.const_u32(ks * b_ks_col_bytes))
                            };
                            let mut b_tiles: Vec<MmaOperand<B>> =
                                Vec::with_capacity(n_passes as usize);
                            for np in 0..n_passes {
                                let ns_base = np * warps_n;
                                let ns_raw = warp_n_slice(b, np);
                                let ns = if np > 0 && ns_base + warps_n > n_slices {
                                    let p = b.cmp_u32(SimtCmp::Lt, ns_raw, b.const_u32(n_slices));
                                    b.selp_u32(ns_raw, zero_u, p)
                                } else {
                                    ns_raw
                                };
                                let b_origin = if n_slices == 1 {
                                    ks_b_base
                                } else {
                                    b.add_u32(
                                        ks_b_base,
                                        b.mul_u32(
                                            b.mul_u32(ns, b.const_u32(mma_n)),
                                            b.const_u32(b_sub_row_bytes),
                                        ),
                                    )
                                };
                                let b_smem_tile = MmaOperand::SmemTile {
                                    offset: b_origin,
                                    row_stride_bytes: b_sub_row_bytes,
                                    transpose: true,
                                    elem_dtype: self.spec.b,
                                };
                                let b_tile = if !is_warpgroup && m_passes > 1 {
                                    match b.mma_load_tile(&self.spec, MmaFragRole::B, &b_smem_tile)? {
                                        Some(frag) => MmaOperand::OpaqueFragment(frag),
                                        None => b_smem_tile,
                                    }
                                } else {
                                    b_smem_tile
                                };
                                b_tiles.push(b_tile);
                            }
                            for mp in 0..m_passes {
                                let ms_base = mp * warps_m;
                                let ms_raw = warp_m_slice(b, mp);
                                let ms = if mp > 0 && ms_base + warps_m > m_slices {
                                    let p = b.cmp_u32(SimtCmp::Lt, ms_raw, b.const_u32(m_slices));
                                    b.selp_u32(ms_raw, zero_u, p)
                                } else {
                                    ms_raw
                                };
                                let a_origin = if m_slices == 1 {
                                    ks_a_base
                                } else {
                                    b.add_u32(
                                        ks_a_base,
                                        b.mul_u32(
                                            b.mul_u32(ms, b.const_u32(mma_m)),
                                            b.const_u32(a_sub_row_bytes),
                                        ),
                                    )
                                };
                                let a_smem_tile = MmaOperand::SmemTile {
                                    offset: a_origin,
                                    row_stride_bytes: a_sub_row_bytes,
                                    transpose: false,
                                    elem_dtype: self.spec.a,
                                };
                                let a_tile = if !is_warpgroup && n_passes > 1 {
                                    match b.mma_load_tile(&self.spec, MmaFragRole::A, &a_smem_tile)? {
                                        Some(frag) => MmaOperand::OpaqueFragment(frag),
                                        None => a_smem_tile,
                                    }
                                } else {
                                    a_smem_tile
                                };
                                for np in 0..n_passes {
                                    let ns_base = np * warps_n;
                                    let ns = warp_n_slice(b, np);
                                    let b_tile = &b_tiles[np as usize];
                                    let emit_single = |b: &B| -> Result<(), String> {
                                        if is_warpgroup {
                                            let _ = b.mma_step_warpgroup(
                                                &self.spec,
                                                &a_tile,
                                                b_tile,
                                                accs[(mp * n_passes + np) as usize].clone(),
                                                a_wgmma_swz_bytes,
                                                b_wgmma_swz_bytes,
                                            )?;
                                        } else {
                                            let _ = b.mma_step(
                                                &self.spec,
                                                &a_tile,
                                                b_tile,
                                                accs[(mp * n_passes + np) as usize].clone(),
                                                None,
                                            )?;
                                        }
                                        Ok(())
                                    };
                                    if np > 0 && ns_base + warps_n > n_slices {
                                        let p = b.cmp_u32(SimtCmp::Lt, ns, b.const_u32(n_slices));
                                        b.if_else(p, emit_single, |_| Ok(()))?;
                                    } else {
                                        emit_single(b)?;
                                    }
                                }
                            }
                        }
                        if is_warpgroup {
                            b.warpgroup_mma_commit_group()?;
                            b.warpgroup_mma_wait_group(0)?;
                        }
                    }
                }
                Ok(())
            };

            let warp_active: Option<B::Pred> = {
                let pm = if m_slices < warps_m {
                    Some(b.cmp_u32(SimtCmp::Lt, warp_m, b.const_u32(m_slices)))
                } else {
                    None
                };
                let pn = if n_slices < warps_n {
                    Some(b.cmp_u32(SimtCmp::Lt, warp_n, b.const_u32(n_slices)))
                } else {
                    None
                };
                match (pm, pn) {
                    (Some(a), Some(c)) => Some(b.and_pred(a, c)),
                    (Some(a), None) => Some(a),
                    (None, Some(c)) => Some(c),
                    (None, None) => None,
                }
            };
            match warp_active {
                Some(p) => b.if_else(p, emit_warp_mma_passes, |_| Ok(()))?,
                None => emit_warp_mma_passes(b)?,
            }

            if let Some(ref chunks) = a_reg_chunks {
                a_stage.emit_stage_store_regs(b, Some(write_stage), chunks)?;
            }
            if let (Some(ref b_stage), Some(ref chunks)) = (&b_stage_opt, &b_reg_chunks) {
                b_stage.emit_stage_store_regs(b, Some(write_stage), chunks)?;
            }

            if any_cp_async {
                b.cp_async_wait_group(stage_count - 2)?;
            }
            b.barrier_shared();
            let advance_stage = |b: &B, st: B::U32| -> B::U32 {
                if stage_count == 2 {
                    b.xor_u32(st, one_u)
                } else if stage_count.is_power_of_two() {
                    b.and_u32(b.add_u32(st, one_u), stage_mask_u)
                } else {
                    let next = b.add_u32(st, one_u);
                    let wrap = b.cmp_u32(SimtCmp::Eq, next, stage_count_u);
                    b.selp_u32(zero_u, next, wrap)
                }
            };
            b.assign_u32(read_stage_var, advance_stage(b, read_stage));
            b.assign_u32(write_stage_var, advance_stage(b, write_stage));
            b.assign_u32(kb_idx, b.add_u32(kb_idx, k_substeps_u));
            b.assign_u32(prefetch_kb, b.add_u32(prefetch_kb, k_substeps_u));
            b.assign_u64(
                prefetch_a_k_bytes,
                b.add_base_u64(prefetch_a_k_bytes, a_k_tile_stride64),
            );
            b.assign_u64(
                prefetch_b_k_bytes,
                b.add_base_u64(prefetch_b_k_bytes, b_k_tile_stride64),
            );
            Ok(())
        })?;
        if any_cp_async && stage_count > 2 {
            b.cp_async_wait_group(0)?;
        }

        if let Some(storage) = env.state.borrow_mut().kernel_storage.as_mut() {
            use seismic_schedule::planning::providers::contract_map::{
                SMEM_SLOT_MMA_STAGE_A_CODE, SMEM_SLOT_MMA_STAGE_A_SCALE,
                SMEM_SLOT_MMA_STAGE_B_CODE, SMEM_SLOT_MMA_STAGE_B_SCALE,
            };
            storage.finish_staging(
                b,
                &[SMEM_SLOT_MMA_STAGE_A, SMEM_SLOT_MMA_STAGE_B,
                  SMEM_SLOT_MMA_STAGE_A_CODE, SMEM_SLOT_MMA_STAGE_A_SCALE,
                  SMEM_SLOT_PIPELINE_A_SCALE, SMEM_SLOT_MMA_STAGE_B_CODE, SMEM_SLOT_MMA_STAGE_B_SCALE],
                SMEM_SLOT_MMA_EPILOGUE_C, (1, 2), any_cp_async && stage_count > 2,
            )?;
        }

        // Reapply per-row global scales `(g_row0, g_row1)` to each warp MMA accumulator
        // before storing to shared or global memory.
        if let Some(per_mp) = row_global_scales {
            for mp in 0..m_passes {
                let (g_row0, g_row1) = per_mp[mp as usize];
                for np in 0..n_passes {
                    let idx = (mp * n_passes + np) as usize;
                    accs[idx] = b.mma_scale_rows(&self.spec, accs[idx].clone(), g_row0, g_row1)?;
                }
            }
        }

        // Epilogue driven strictly by output edge residency with real global CTA tile addressing.

        // Compute remaining valid M/N elements for this CTA tile (clamped to [0, tile_m/n]).
        let cta_valid_m = b.alloc_u32(zero_u);
        let in_m = b.cmp_u32(SimtCmp::Lt, tile_m_origin, global_m);
        b.if_else(
            in_m,
            |b| {
                let rem = b.sub_u32(global_m, tile_m_origin);
                let is_tail = b.cmp_u32(SimtCmp::Lt, rem, tile_m_u);
                b.if_else(
                    is_tail,
                    |b| {
                        b.assign_u32(cta_valid_m, rem);
                        Ok(())
                    },
                    |b| {
                        b.assign_u32(cta_valid_m, tile_m_u);
                        Ok(())
                    },
                )
            },
            |_| Ok(()),
        )?;

        let cta_valid_n = b.alloc_u32(zero_u);
        let in_n = b.cmp_u32(SimtCmp::Lt, tile_n_origin, global_n);
        b.if_else(
            in_n,
            |b| {
                let rem = b.sub_u32(global_n, tile_n_origin);
                let is_tail = b.cmp_u32(SimtCmp::Lt, rem, tile_n_u);
                b.if_else(
                    is_tail,
                    |b| {
                        b.assign_u32(cta_valid_n, rem);
                        Ok(())
                    },
                    |b| {
                        b.assign_u32(cta_valid_n, tile_n_u);
                        Ok(())
                    },
                )
            },
            |_| Ok(()),
        )?;

        let ownership = MmaFragmentOwnership::from_dims(
            eff_tile_m, eff_tile_n, mma_m, mma_n, warps_m, warps_n,
        );
        for edge in &node.outputs {
            match &edge.residency {
                ValueResidency::Shared { smem_offset, .. } => {
                    let out_smem = alloc_dedicated_mma_shared_out(
                        b,
                        env,
                        edge.val,
                        *smem_offset,
                        eff_tile_m,
                        eff_tile_n,
                        self.spec.acc,
                    )?;
                    emit_mma_store_shared_epilogue(
                        b,
                        &self.spec,
                        ownership,
                        eff_tile_m,
                        eff_tile_n,
                        out_smem,
                        &accs,
                        &warp_m_slice,
                        &warp_n_slice,
                        false,
                    )?;
                    env.insert_coupled_mma_tile(
                        edge.val,
                        out_smem,
                        eff_tile_m,
                        eff_tile_n,
                        self.spec.acc,
                    );
                }
                ValueResidency::Global(out_tensor) => {
                    if let Some(ref pipeline) = env.tile_pipeline() {
                        if let Some(body) = ordered_output_body(node, pipeline)? {
                            emit_mma_output_body(
                                b, node, env, &self.spec, ownership, eff_tile_m, eff_tile_n, pipeline,
                                &accs, &warp_m_slice, &warp_n_slice, tile_m_origin, tile_n_origin,
                                global_m, global_n, body, block_threads, None,
                            )?;
                            continue;
                        }
                    }
                    let out_dtype = env
                        .ctx
                        .abi
                        .tensor_dtypes
                        .get(out_tensor)
                        .copied()
                        .unwrap_or(DType::F32);
                    let elem_bytes = env.ctx.elem_bytes(*out_tensor)?;
                    let elem_bytes_u = b.const_u32(elem_bytes);
                    let (out_base, global_row_stride_bytes64) =
                        resolve_mma_output_base_and_row_stride(
                            b,
                            node,
                            *out_tensor,
                            n_ext,
                            elem_bytes,
                            env,
                            "emit_double_buffered_tile_pipeline",
                        )?;
                    if !mma_direct_store_matches_out_dtype(self.spec.acc, out_dtype) {
                        if mma_converting_store_supported(self.spec.acc, out_dtype) {
                            emit_mma_converting_global_store(
                                b,
                                env,
                                &self.spec,
                                out_dtype,
                                &accs,
                                ownership,
                                warp_m,
                                warp_n,
                                lane,
                                sg.size(),
                                &warp_m_slice,
                                &warp_n_slice,
                                tile_m_origin,
                                tile_n_origin,
                                global_m,
                                global_n,
                                out_base,
                                global_row_stride_bytes64,
                            )?;
                            continue;
                        }
                        return Err(format!(
                            "emit_double_buffered_tile_pipeline: unsupported accumulator {:?} -> output dtype {:?}",
                            self.spec.acc, out_dtype
                        ));
                    }
                    let global_row_stride_bytes = global_row_stride_bytes64.into_u64(b);
                    for mp in 0..m_passes {
                        let ms_base = mp * warps_m;
                        let ms = warp_m_slice(b, mp);
                        let emit_m = |b: &B| -> Result<(), String> {
                            let (warp_m_origin, warp_valid_m) = if m_slices == 1 {
                                (tile_m_origin, cta_valid_m)
                            } else {
                                let warp_m_off = b.mul_u32(ms, b.const_u32(mma_m));
                                let w_valid_m = b.alloc_u32(zero_u);
                                let warp_in_m = b.cmp_u32(SimtCmp::Lt, warp_m_off, cta_valid_m);
                                b.if_else(
                                    warp_in_m,
                                    |b| {
                                        b.assign_u32(w_valid_m, b.sub_u32(cta_valid_m, warp_m_off));
                                        Ok(())
                                    },
                                    |_| Ok(()),
                                )?;
                                (b.add_u32(tile_m_origin, warp_m_off), w_valid_m)
                            };
                            let row_byte_delta = mul_simt64(
                                b,
                                SimtVal64::U32(warp_m_origin),
                                global_row_stride_bytes64,
                            )?;
                            let c_row_base = b.add_base_u64(out_base, row_byte_delta.into_u64(b));
                            for np in 0..n_passes {
                                let ns_base = np * warps_n;
                                let ns = warp_n_slice(b, np);
                                let emit_store_global = |b: &B| -> Result<(), String> {
                                    let (warp_n_origin, warp_valid_n) = if n_slices == 1 {
                                        (tile_n_origin, cta_valid_n)
                                    } else {
                                        let warp_n_off = b.mul_u32(ns, b.const_u32(mma_n));
                                        let w_valid_n = b.alloc_u32(zero_u);
                                        let warp_in_n =
                                            b.cmp_u32(SimtCmp::Lt, warp_n_off, cta_valid_n);
                                        b.if_else(
                                            warp_in_n,
                                            |b| {
                                                b.assign_u32(
                                                    w_valid_n,
                                                    b.sub_u32(cta_valid_n, warp_n_off),
                                                );
                                                Ok(())
                                            },
                                            |_| Ok(()),
                                        )?;
                                        (b.add_u32(tile_n_origin, warp_n_off), w_valid_n)
                                    };
                                    let c_warp_base = b.add_base_u64(
                                        c_row_base,
                                        b.mul_wide_u32(warp_n_origin, elem_bytes_u),
                                    );
                                    b.mma_store_global_masked(
                                        &self.spec,
                                        &accs[(mp * n_passes + np) as usize],
                                        c_warp_base,
                                        zero_u,
                                        global_row_stride_bytes,
                                        warp_valid_m,
                                        warp_valid_n,
                                    )
                                };
                                if ns_base + warps_n > n_slices {
                                    let active =
                                        b.cmp_u32(SimtCmp::Lt, ns, b.const_u32(n_slices));
                                    b.if_else(active, emit_store_global, |_| Ok(()))?;
                                } else {
                                    emit_store_global(b)?;
                                }
                            }
                            Ok(())
                        };
                        if ms_base + warps_m > m_slices {
                            let active = b.cmp_u32(SimtCmp::Lt, ms, b.const_u32(m_slices));
                            b.if_else(active, emit_m, |_| Ok(()))?;
                        } else {
                            emit_m(b)?;
                        }
                    }
                }
                ValueResidency::Register => {
                    return Err(format!(
                        "emit_double_buffered_tile_pipeline: cannot emit unstaged ValueResidency::Register output edge {:?} (must be staged to Shared or Global)",
                        edge.val
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Unified single-owner tiled contraction pipeline lowering driven by
/// [`TilePipelineSpec`] across all 4 backends:
/// - **DirectDeviceTensor** (Metal 4.0 NAX zero-TG-SRAM `metal::tensor<device>`,
///   Vulkan BDA `OpCooperativeMatrixLoadKHR`, etc.)
/// - **TmaBulk2D + ProducerConsumer** (SM120 1-CTA TMA warp-specialized NVFP4)
/// - **CpAsync16 / Vector16Copy** (SM86/89 `cp.async`, Metal 3.2, Vulkan LDS)
/// Returns `true` if `tensor` (or any storage alias in `env.ctx.abi`) requires
/// system-coherent (`HostVisible` or `Awaited`) loads and therefore cannot be
/// read directly through non-coherent hardware `DeviceTensorTile` descriptors.
fn is_tensor_system_coherent<B: SimtBuilder>(env: &LowerEnv<'_, B>, tensor: TensorId) -> bool {
    if env.ctx.abi.record_port_tensors.contains(&tensor)
        || env.ctx.abi.awaited_tensors.contains(&tensor)
        || env
            .ctx
            .abi
            .tensor_coherence
            .get(&tensor)
            .is_some_and(|c| c.is_system_coherent())
    {
        return true;
    }
    if let Some(&sid) = env.ctx.index.tensor_storages().get(&tensor) {
        if env.ctx.abi.tensor_coherence.iter().any(|(tid, c)| {
            c.is_system_coherent() && env.ctx.index.tensor_storages().get(tid) == Some(&sid)
        }) {
            return true;
        }
        if env
            .ctx
            .abi
            .record_port_tensors
            .iter()
            .chain(env.ctx.abi.awaited_tensors.iter())
            .any(|tid| env.ctx.index.tensor_storages().get(tid) == Some(&sid))
        {
            return true;
        }
    }
    false
}

/// Resolve the 64-bit row stride in bytes for a rank-2 tensor whose inner
/// dimension (`axis = 1`) is contiguous (`stride[1] == 1`, no inner dynamic
/// `stride_params`), allowing either unpitched (`stride[0] == cols`) or
/// row-pitched (`stride[0] = dynamic_pitch` / static pitch) layouts.
///
/// Returns `(row_stride_bytes64, is_pitched, proven_align_bytes)`. Rejects
/// rank != 2 (unless `allow_reshaped_rank3` holds for a contiguous rank-3 view)
/// or non-unit inner strides so callers never silently assume `pitch == cols`.
pub(super) struct Rank2RowStride<B: SimtBuilder> {
    pub(super) elems_u32: B::U32,
    bytes64: SimtVal64<B>,
    is_pitched: bool,
    align_bytes: u32,
}

/// Read the verified batched rank-3 contraction layout committed onto
/// [`ContractionMap`] by `seismic-schedule` (derived from actual SSA FMA
/// operand loads; never re-inferred from tensor ranks or equal extents).
#[inline]
fn batched_rank3_layout(node: &ScheduledNode) -> Option<&seismic_schedule::BatchedRank3ContractLayout> {
    node.contraction_map()?.batched_rank3.as_ref()
}

fn dense_stage_pitch<B: SimtBuilder>(
    b: &B,
    env: &LowerEnv<'_, B>,
    tensor: TensorId,
    format: Option<&OperandFormat>,
    group_axis: Option<usize>,
    bytes: u32,
) -> Result<(Option<SimtVal64<B>>, bool), String> {
    if !matches!(format.map(|f| f.kind()), Some(RepresentationKind::Dense(_))) {
        return Ok((None, tensor_base_aligned_16b(env, tensor)));
    }
    // Flattening A[M,Q,W] over K=Q*W leaves M on axis 0.
    let row_axis = usize::from(group_axis == Some(0));
    let stride_bytes = |axis| -> Result<Option<SimtVal64<B>>, String> {
        super::contract::contract_axis_stride(b, tensor, axis, env)?
            .map(|pitch| mul_simt64(b, pitch, SimtVal64::Const(u64::from(bytes))))
            .transpose()
    };
    let aligned = match group_axis {
        None => true,
        Some(axis) => matches!(stride_bytes(axis)?, Some(SimtVal64::Const(v)) if v % 16 == 0),
    };
    Ok((stride_bytes(row_axis)?, aligned && tensor_base_aligned_16b(env, tensor)))
}

/// Offset a rank-3 tensor base pointer by the physical stride of a group
/// for batched rank-3 contractions (`A[M, G, K]` / `A[B, T, K]`, `B[G, N, K]` / `B[S, N, K]`,
/// `C[M, G, N]` / `C[B, T, N]`). Constant-folds to zero overhead when `extents[group_axis] == 1`
/// statically. When `group_idx_override` is `Some(expr)`, evaluates the CTA-uniform indirect
/// group index expression instead of `ctaid_z`.
#[allow(clippy::too_many_arguments)]
pub(super) fn offset_batched_rank3_base<B: SimtBuilder>(
    b: &B,
    base: B::U64,
    tid: TensorId,
    group_axis: usize,
    elem_bytes: u32,
    format: Option<&OperandFormat>,
    group_idx_override: Option<&PureExpr>,
    env: &LowerEnv<'_, B>,
) -> Result<B::U64, String> {
    if env.ctx.abi.tensor_extents.get(&tid)
        .and_then(|exts| exts.get(group_axis))
        .is_some_and(|extent| extent.simplify() == SymExpr::Const(1))
    {
        return Ok(base);
    }
    let group_stride_bytes = if let Some(packed) =
        format.filter(|fmt| !matches!(fmt.kind(), RepresentationKind::Dense(_)))
    {
        // Register fragments and block-scaled tiles consume a whole packed
        // matrix. Padding belongs to that matrix and cannot be recovered by
        // multiplying a logical element count by a rounded bytes-per-element.
        if group_axis != 0 {
            return Err(format!("direct packed matrix {tid:?} requires a leading group axis"));
        }
        let rows = super::operand_stream::physical_axis_extent(b, tid, 1, env)?;
        let k = super::operand_stream::physical_axis_extent(b, tid, 2, env)?;
        let plan = packed.physical_address_plan()?;
        eval_addr_expr64(
            b,
            &plan.geometry().matrix_stride_bytes,
            &SimtAddrEnv::new().with_n(rows).with_k(k),
        )?
    } else {
        let stride = super::contract::contract_axis_stride(b, tid, group_axis, env)?
            .ok_or_else(|| format!("missing group stride on axis {group_axis} for {tid:?}"))?;
        mul_simt64(b, stride, SimtVal64::Const(u64::from(elem_bytes)))?
    };
    let group_idx = if let Some(expr) = group_idx_override {
        SimtVal64::U32(eval_pure_expr_u32(b, expr, env)?)
    } else if let Some(ord_z) = env.cta_grid_strided_ordinal(GpuAxisDim::Z) {
        SimtVal64::U64(ord_z)
    } else {
        SimtVal64::U32(b.ctaid_z())
    };
    let off = mul_simt64(b, group_idx, group_stride_bytes)?;
    Ok(b.add_base_u64(base, off.into_u64(b)))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_rank2_row_stride_mode<B: SimtBuilder>(
    b: &B,
    tid: TensorId,
    default_cols: ResolvedExtent<B>,
    elem_bytes: u32,
    allow_reshaped_rank3: bool,
    allow_batched_rank3_mg: bool,
    allow_batched_rank3_gn: bool,
    env: &LowerEnv<'_, B>,
    pipeline_name: &str,
) -> Result<Rank2RowStride<B>, String> {
    let gcd_u32 = |mut a: u32, mut c: u32| -> u32 {
        while c != 0 {
            let t = a % c;
            a = c;
            c = t;
        }
        a
    };
    let extents = env.ctx.abi.tensor_extents.get(&tid);
    let allow_rank3 = allow_reshaped_rank3 || allow_batched_rank3_mg || allow_batched_rank3_gn;
    if let Some(ext) = extents {
        let ok_rank = ext.len() == 2 || (allow_rank3 && ext.len() == 3);
        if !ok_rank {
            return Err(format!(
                "{pipeline_name} requires rank-2 unbatched tensor for {tid:?}, got rank {}",
                ext.len()
            ));
        }
    }
    // Note: `compile_bridge` populates `abi.stride_params` for every axis of
    // every external tensor parameter/result (with inner stride = 1 at runtime
    // under `BindRequirement::Contiguous`). Validate static `tensor_strides`
    // and load the runtime 64-bit row pitch from `(tid, 0)` when present.
    if let Some(strides) = env.ctx.abi.tensor_strides.get(&tid) {
        if strides.len() == 2 {
            if strides[1].simplify() != SymExpr::Const(1) {
                return Err(format!(
                    "{pipeline_name} requires unit inner stride for {tid:?}, got {strides:?}"
                ));
            }
        } else if allow_rank3 && strides.len() == 3 {
            let ok = strides[2].simplify() == SymExpr::Const(1)
                && extents.is_some_and(|e| {
                    if e.len() != 3 {
                        return false;
                    }
                    let s0 = strides[0].simplify();
                    let prod_a =
                        SymExpr::Mul(Box::new(e[1].clone()), Box::new(e[2].clone())).simplify();
                    let prod_b =
                        SymExpr::Mul(Box::new(e[2].clone()), Box::new(e[1].clone())).simplify();
                    strides[1].simplify() == e[2].simplify() && (s0 == prod_a || s0 == prod_b)
                });
            if !ok {
                return Err(format!(
                    "{pipeline_name} requires contiguous rank-3 strides for {tid:?}, got {strides:?}"
                ));
            }
        } else {
            return Err(format!(
                "{pipeline_name} requires rank-2 strides for {tid:?}, got {strides:?}"
            ));
        }
    }
    let proven_sym_stride_align = |s0: &SymExpr, unpitched: bool| -> u32 {
        let elem_div = if sym_expr_divisible_by(s0, 16) {
            16
        } else if sym_expr_divisible_by(s0, 8) {
            8
        } else if sym_expr_divisible_by(s0, 4) {
            4
        } else if sym_expr_divisible_by(s0, 2) {
            2
        } else if unpitched {
            default_cols
                .static_val
                .filter(|&k| k > 0)
                .map_or(1, |k| gcd_u32(k, 16))
        } else {
            1
        };
        gcd_u32(elem_div.saturating_mul(elem_bytes), 16)
    };
    if let Some(shape) = extents.filter(|shape| shape.len() == 3) {
        // [M,G,K], [N,G,K] and [M,Q,W] flattened over K=Q*W all
        // step on axis 0. Only a leading group moves the row to axis 1.
        let row_axis = usize::from(allow_batched_rank3_gn);
        let pitch = super::contract::contract_axis_stride(b, tid, row_axis, env)?
            .ok_or_else(|| format!("{pipeline_name}: missing row stride for {tid:?}"))?;
        let bytes64 = mul_simt64(b, pitch, SimtVal64::Const(u64::from(elem_bytes)))?;
        let align_bytes = proven_sym_stride_align(&shape[2].simplify(), false);
        return Ok(Rank2RowStride {
            elems_u32: pitch.low_u32(b),
            bytes64,
            is_pitched: allow_batched_rank3_mg && shape[1].simplify() != SymExpr::Const(1),
            align_bytes,
        });
    }
    if let Some(&pitch_word) = env.ctx.abi.stride_params.get(&(tid, 0)) {
        let pitch_u64 = b.load_param_u64(pitch_word);
        let pitch_elems = SimtVal64::U64(pitch_u64);
        let pitch_bytes =
            mul_simt64(b, pitch_elems, SimtVal64::U32(b.const_u32(elem_bytes)))?;
        let elems_u32 = b.cvt_u64_to_u32(pitch_u64);
        if let Some(s) = env.ctx.abi.tensor_strides.get(&tid).filter(|s| s.len() == 2) {
            let s0 = s[0].simplify();
            let is_unpitched = s0 == SymExpr::Extent { tensor: tid, axis: 1 }
                || extents.is_some_and(|e| e.len() == 2 && s0 == e[1].simplify());
            let statically_pitched = !is_unpitched && extents.is_some_and(|e| e.len() == 2);
            let align = proven_sym_stride_align(&s0, is_unpitched);
            return Ok(Rank2RowStride {
                elems_u32,
                bytes64: pitch_bytes,
                is_pitched: statically_pitched,
                align_bytes: align,
            });
        }
        return Ok(Rank2RowStride {
            elems_u32,
            bytes64: pitch_bytes,
            is_pitched: false,
            align_bytes: gcd_u32(elem_bytes, 16),
        });
    }
    if let Some(strides) = env.ctx.abi.tensor_strides.get(&tid) {
        if strides.len() == 2
            && extents.is_some_and(|e| e.len() == 2 && strides[0].simplify() != e[1].simplify())
        {
            let s0_expr = strides[0].simplify();
            let s0 = eval_sym_expr_u64(b, &strides[0], env)?;
            let pitch_bytes =
                mul_simt64(b, SimtVal64::U64(s0), SimtVal64::U32(b.const_u32(elem_bytes)))?;
            let align = proven_sym_stride_align(&s0_expr, false);
            return Ok(Rank2RowStride {
                elems_u32: b.cvt_u64_to_u32(s0),
                bytes64: pitch_bytes,
                is_pitched: true,
                align_bytes: align,
            });
        }
    }
    let bytes64 = stride_bytes_simt64(b, default_cols, elem_bytes);
    let align = match bytes64 {
        SimtVal64::Const(s) if s > 0 => gcd_u32((s & 0xFFFF_FFFF) as u32, 16),
        _ => gcd_u32(elem_bytes, 16),
    };
    Ok(Rank2RowStride {
        elems_u32: default_cols.runtime,
        bytes64,
        is_pitched: false,
        align_bytes: align,
    })
}

/// Resolve `(out_base_shifted, global_row_stride_bytes64)` for a rank-2 MMA
/// global output `tid_out`, honoring:
/// 1. Physical row stride from `tid_out`'s actual tensor column extent
///    (`tensor_extents[tid_out][rank-1]`, falling back to `n_ext`), plus any
///    runtime `stride_params` or static `tensor_strides`.
/// 2. Affine column-slice base offset (`y[row, col_offset + col] = acc`),
///    shifted into `out_base` by `col_offset * elem_bytes` so logical
///    `0..n_ext` bounds masking and tail guards stay strictly within
///    `[col_offset, col_offset + n_ext)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_mma_output_base_and_row_stride<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    tid_out: TensorId,
    n_ext: ResolvedExtent<B>,
    out_elem_bytes: u32,
    env: &LowerEnv<'_, B>,
    pipeline_name: &str,
) -> Result<(B::U64, SimtVal64<B>), String> {
    let raw_out_base = env.buf_base(b, tid_out)?;
    let tensor_col_ext = env
        .ctx
        .abi
        .tensor_extents
        .get(&tid_out)
        .and_then(|exts| (exts.len() >= 2).then(|| exts[exts.len() - 1].simplify()))
        .filter(|e| sym_expr_in_scope(e, env))
        .map(|e| -> Result<ResolvedExtent<B>, String> {
            if let SymExpr::Const(v) = e {
                let v_u32 = u32::try_from(v)
                    .map_err(|_| format!("{pipeline_name}: output col extent {v} overflows u32"))?;
                Ok(ResolvedExtent {
                    runtime: b.const_u32(v_u32),
                    static_val: Some(v_u32),
                })
            } else {
                Ok(ResolvedExtent {
                    runtime: eval_sym_expr_u32(b, &e, env)?,
                    static_val: None,
                })
            }
        })
        .transpose()?
        .unwrap_or(n_ext);

    let batched_rank3 = batched_rank3_layout(node);
    let out_is_batched_mg = batched_rank3.as_ref().is_some_and(|b3| b3.c_group_axis == 1);
    let out_is_batched_gn = batched_rank3.as_ref().is_some_and(|b3| b3.c_group_axis == 0);
    let raw_out_base = if let Some(ref b3) = batched_rank3 {
        offset_batched_rank3_base(
            b,
            raw_out_base,
            tid_out,
            b3.c_group_axis,
            out_elem_bytes,
            None,
            None,
            env,
        )?
    } else {
        raw_out_base
    };
    let out_stride = resolve_rank2_row_stride_mode(
        b,
        tid_out,
        tensor_col_ext,
        out_elem_bytes,
        false,
        out_is_batched_mg,
        out_is_batched_gn,
        env,
        pipeline_name,
    )?;
    let global_row_stride_bytes64 = out_stride.bytes64;

    // Only semantic lowering can certify the destination and column
    // translation. An intermediate accumulator has its own zero-based view.
    let base = match node.contraction_map().and_then(|map| map.output_body.as_ref()) {
        Some(body) => body.direct_column_base(tid_out).ok_or_else(|| {
            format!("{pipeline_name}: no direct store to {tid_out:?} for the selected output body")
        })?,
        None => 0,
    };
    let out_base = if base == 0 {
        raw_out_base
    } else {
        let bytes = b.const_u64(u64::from(base) * u64::from(out_elem_bytes));
        b.add_base_u64(raw_out_base, bytes)
    };
    Ok((out_base, global_row_stride_bytes64))
}

/// Single-owner converting MMA accumulator -> global store helper shared across
/// MMA pipelines (narrowing `F32 -> F16/BF16`, widening `F16/BF16 -> F32`, and
/// cross-converting `F16 <-> BF16`).
///
/// The solved C slot is live only after K staging finishes. Compact
/// subgroup indexing excludes idle M/N participants. No CTA barriers
/// occur inside the masked scatter or its enclosing consumer branch.
#[allow(clippy::too_many_arguments)]
fn emit_mma_converting_global_store<B: SimtBuilder>(
    b: &B,
    env: &LowerEnv<'_, B>,
    spec: &MatrixAtomSpec,
    out_dtype: DType,
    accs: &[B::MmaAcc],
    owners: MmaFragmentOwnership,
    warp_m: B::U32,
    warp_n: B::U32,
    lane: B::U32,
    sg_size: u32,
    warp_m_slice: &dyn Fn(&B, u32) -> B::U32,
    warp_n_slice: &dyn Fn(&B, u32) -> B::U32,
    tile_m_origin: B::U32,
    tile_n_origin: B::U32,
    global_m: B::U32,
    global_n: B::U32,
    out_base: B::U64,
    global_row_stride_bytes64: SimtVal64<B>,
) -> Result<(), String> {
    let (acc_elem_bytes, acc_elem_shift): (u32, u32) = match spec.acc {
        MatrixElem::F32 => (4, 2),
        MatrixElem::F16 | MatrixElem::BF16 => (2, 1),
        other => {
            return Err(format!(
                "emit_mma_converting_global_store: unsupported accumulator {other:?}"
            ));
        }
    };
    let out_elem_bytes: u32 = match out_dtype {
        DType::F32 => 4,
        DType::F16 | DType::BF16 => 2,
        other => {
            return Err(format!(
                "emit_mma_converting_global_store: unsupported output dtype {other:?}"
            ));
        }
    };
    let mma_m = spec.m.max(1);
    let mma_n = spec.n.max(1);
    let mma_elems = mma_m.saturating_mul(mma_n);
    let MmaFragmentOwnership { m_passes, n_passes, m_slices, n_slices, .. } = owners;
    let (per_warp_bytes, stage_bytes) = mma_conversion_stage_bytes(spec, owners);
    let stage_stride_bytes = b.const_u32(mma_n.saturating_mul(acc_elem_bytes));
    let zero_u = b.const_u32(0);
    let elem_bytes_u = b.const_u32(out_elem_bytes);

    #[derive(Clone, Copy)]
    enum ConversionStore<F, P> { Registers(F), Shared(P) }
    let store = match b.mma_register_cast(spec) {
        Some(cast) => ConversionStore::Registers(cast),
        None => {
            let stage_base = solve_cta_smem_slot(
                b, env, "contract_pipeline_mma_convert", SMEM_SLOT_MMA_EPILOGUE_C, 16, stage_bytes,
            )?;
            let ptr = if owners.active_subgroups() == 1 {
                stage_base
            } else {
                let active_id = b.add_u32(
                    b.mul_u32(warp_m, b.const_u32(owners.active_warps_n)), warp_n,
                );
                b.add_u32(stage_base, b.mul_u32(active_id, b.const_u32(per_warp_bytes)))
            };
            ConversionStore::Shared(ptr)
        }
    };

    let emit_frag_convert = |b: &B,
                             frag: &B::MmaAcc,
                             warp_m_origin: B::U32,
                             warp_n_origin: B::U32|
     -> Result<(), String> {
        let stage_ptr = match store {
            ConversionStore::Registers(cast) => {
                let output = match out_dtype {
                    DType::F16 => MatrixElem::F16,
                    DType::BF16 => MatrixElem::BF16,
                    DType::F32 => MatrixElem::F32,
                    _ => unreachable!("checked MMA conversion"),
                };
                let row = mul_simt64(b, SimtVal64::U32(warp_m_origin), global_row_stride_bytes64)?;
                let col = b.mul_wide_u32(warp_n_origin, elem_bytes_u);
                let dst = b.add_base_u64(b.add_base_u64(out_base, row.into_u64(b)), col);
                return cast(b, spec, frag, output, dst, zero_u, global_row_stride_bytes64.into_u64(b),
                    b.sub_u32(global_m, warp_m_origin), b.sub_u32(global_n, warp_n_origin));
            }
            ConversionStore::Shared(ptr) => ptr,
        };
        b.mma_store_shared(spec, frag, stage_ptr, stage_stride_bytes)?;
        b.subgroup_barrier();
        let mut e_base = 0u32;
        while e_base < mma_elems {
            let e_idx = if e_base == 0 {
                lane
            } else {
                b.add_u32(lane, b.const_u32(e_base))
            };
            let emit_elem = |b: &B| -> Result<(), String> {
                let (lr, lc) = if mma_n.is_power_of_two() {
                    (
                        b.shr_u32(e_idx, b.const_u32(mma_n.trailing_zeros())),
                        b.and_u32(e_idx, b.const_u32(mma_n - 1)),
                    )
                } else {
                    (
                        b.cvt_u64_to_u32(b.div_u64(
                            b.cvt_u32_to_u64(e_idx),
                            b.const_u64(u64::from(mma_n)),
                        )),
                        b.rem_u32(e_idx, b.const_u32(mma_n)),
                    )
                };
                let gr = b.add_u32(warp_m_origin, lr);
                let gc = b.add_u32(warp_n_origin, lc);
                let in_b = b.and_pred(
                    b.cmp_u32(SimtCmp::Lt, gr, global_m),
                    b.cmp_u32(SimtCmp::Lt, gc, global_n),
                );
                b.if_else(
                    in_b,
                    |b| {
                        let smem_off = b.add_u32(
                            stage_ptr,
                            b.shl_u32(e_idx, b.const_u32(acc_elem_shift)),
                        );
                        let val_f32 = match spec.acc {
                            MatrixElem::F32 => b.ld_shared_f32(smem_off),
                            MatrixElem::F16 => b.cvt_f16_to_f32(b.ld_shared_u16(smem_off)?),
                            MatrixElem::BF16 => b.cvt_bf16_to_f32(b.ld_shared_u16(smem_off)?),
                            other => {
                                return Err(format!(
                                    "emit_mma_converting_global_store: unsupported accumulator {other:?}"
                                ));
                            }
                        };
                        let row_off = mul_simt64(
                            b,
                            SimtVal64::U32(gr),
                            global_row_stride_bytes64,
                        )?;
                        let col_off = b.mul_wide_u32(gc, elem_bytes_u);
                        let dst_ptr = b.add_base_u64(
                            b.add_base_u64(out_base, row_off.into_u64(b)),
                            col_off,
                        );
                        match out_dtype {
                            DType::F32 => b.st_global_f32(dst_ptr, zero_u, val_f32),
                            DType::F16 => {
                                b.st_global_u16(dst_ptr, zero_u, b.cvt_f32_to_f16(val_f32))
                            }
                            DType::BF16 => {
                                b.st_global_u16(dst_ptr, zero_u, b.cvt_f32_to_bf16(val_f32))
                            }
                            other => {
                                return Err(format!(
                                    "emit_mma_converting_global_store: unsupported output dtype {other:?}"
                                ));
                            }
                        }
                        Ok(())
                    },
                    |_| Ok(()),
                )
            };
            if e_base + sg_size > mma_elems {
                let active = b.cmp_u32(SimtCmp::Lt, e_idx, b.const_u32(mma_elems));
                b.if_else(active, emit_elem, |_| Ok(()))?;
            } else {
                emit_elem(b)?;
            }
            e_base += sg_size;
        }
        b.subgroup_barrier();
        Ok(())
    };

    for mp in 0..m_passes {
        let ms = warp_m_slice(b, mp);
        let warp_m_origin = b.add_u32(tile_m_origin, b.mul_u32(ms, b.const_u32(mma_m)));
        let in_m = b.cmp_u32(SimtCmp::Lt, warp_m_origin, global_m);
        for np in 0..n_passes {
            let ns = warp_n_slice(b, np);
            let warp_n_origin = b.add_u32(tile_n_origin, b.mul_u32(ns, b.const_u32(mma_n)));
            let in_n = b.cmp_u32(SimtCmp::Lt, warp_n_origin, global_n);
            let idx = (mp * n_passes + np) as usize;
            let in_mn = b.and_pred(in_m, in_n);
            let guard = match (
                if !owners.pass_needs_m_guard(mp) {
                    None
                } else {
                    Some(b.cmp_u32(SimtCmp::Lt, ms, b.const_u32(m_slices)))
                },
                if !owners.pass_needs_n_guard(np) {
                    None
                } else {
                    Some(b.cmp_u32(SimtCmp::Lt, ns, b.const_u32(n_slices)))
                },
            ) {
                (Some(pm), Some(pn)) => b.and_pred(in_mn, b.and_pred(pm, pn)),
                (Some(pm), None) => b.and_pred(in_mn, pm),
                (None, Some(pn)) => b.and_pred(in_mn, pn),
                (None, None) => in_mn,
            };
            b.if_else(
                guard,
                |b| emit_frag_convert(
                    b, &accs[idx], warp_m_origin, warp_n_origin,
                ),
                |_| Ok(()),
            )?;
        }
    }
    Ok(())
}

/// Single-owner CTA `(cta_m, cta_n)` coordinate decoder across all 5 MMA
/// pipelines: uses `(ctaid_y, ctaid_x)` for standard 2D grids and
/// `(ctaid_x / grid_n, ctaid_x % grid_n)` when `M` is linearized onto `grid.x`
/// (e.g. open-ended long-prefill `row_range = 129..` or `M > 65535 * tile_m` on
/// CUDA/Vulkan where `grid.y` is capped at `65535`).
fn decode_mma_cta_mn<B: SimtBuilder>(
    b: &B,
    n_ext: ResolvedExtent<B>,
    eff_tile_n: u32,
    env: &LowerEnv<'_, B>,
) -> (B::U32, B::U32) {
    if !env.state.borrow().mma_linearized_x {
        return (
            env.contract_row_coord().unwrap_or_else(|| b.ctaid_y()),
            env.contract_col_coord().unwrap_or_else(|| b.ctaid_x()),
        );
    }
    if let Some(pid_u64) = env.cta_grid_strided_ordinal(seismic_schedule::GpuAxisDim::X) {
        let grid_n_u = ceil_div_const_u32(b, n_ext, eff_tile_n);
        let grid_n_64 = b.cvt_u32_to_u64(grid_n_u);
        let cta_m = b.cvt_u64_to_u32(b.div_u64(pid_u64, grid_n_64));
        let cta_n = b.cvt_u64_to_u32(b.rem_u64(pid_u64, grid_n_64));
        return (cta_m, cta_n);
    }
    let pid = b.ctaid_x();
    if let Some(n_static) = n_ext.static_val {
        let grid_n = n_static.div_ceil(eff_tile_n).max(1);
        if grid_n == 1 {
            return (pid, b.const_u32(0));
        }
        if grid_n.is_power_of_two() {
            let shift = b.const_u32(grid_n.trailing_zeros());
            let mask = b.const_u32(grid_n - 1);
            return (b.shr_u32(pid, shift), b.and_u32(pid, mask));
        }
    }
    let grid_n_u = ceil_div_const_u32(b, n_ext, eff_tile_n);
    let cta_m = b.cvt_u64_to_u32(b.div_u64(
        b.cvt_u32_to_u64(pid),
        b.cvt_u32_to_u64(grid_n_u),
    ));
    let cta_n = b.rem_u32(pid, grid_n_u);
    (cta_m, cta_n)
}

/// Apply `TilePipelineSpec.cta_swizzle` (`CtaSwizzlePolicy::SerpentineM`) to
/// `(raw_cta_m, raw_cta_n)` as an exact bijection on `[0, grid_m) × [0, grid_n)`.
///
/// Works for both static and dynamic `(M, N)`:
/// - Full `group_m`-row strips `[k * group_m, (k + 1) * group_m)` group `group_m`
///   consecutive CTAs along `M` onto the same `B` weight tile `swz_n` using pure
///   shift/and/mul (zero integer divisions).
/// - Any trailing partial strip (`first_pid_m + group_m > grid_m`) maps via
///   identity `(raw_cta_m, raw_cta_n)` using branchless `selp_u32`.
fn apply_cta_swizzle_mn<B: SimtBuilder>(
    b: &B,
    raw_cta_m: B::U32,
    raw_cta_n: B::U32,
    m_ext: ResolvedExtent<B>,
    n_ext: ResolvedExtent<B>,
    eff_tile_m: u32,
    eff_tile_n: u32,
    env: &LowerEnv<'_, B>,
) -> (B::U32, B::U32) {
    let cta_swizzle = env
        .tile_pipeline()
        .map(|tp| tp.cta_swizzle)
        .unwrap_or(CtaSwizzlePolicy::None);
    let CtaSwizzlePolicy::SerpentineM { group_m, .. } = cta_swizzle else {
        return (raw_cta_m, raw_cta_n);
    };
    if group_m <= 1 || !group_m.is_power_of_two() {
        return (raw_cta_m, raw_cta_n);
    }
    if m_ext
        .static_val
        .is_some_and(|v| v.div_ceil(eff_tile_m) < group_m)
        || n_ext.static_val.is_some_and(|v| v.div_ceil(eff_tile_n) < 4)
    {
        return (raw_cta_m, raw_cta_n);
    }
    let grid_n_u = ceil_div_const_u32(b, n_ext, eff_tile_n);
    let g_shift = b.const_u32(group_m.trailing_zeros());
    let g_mask = b.const_u32(group_m - 1);
    let group_id = b.shr_u32(raw_cta_m, g_shift);
    let first_pid_m = b.shl_u32(group_id, g_shift);
    let m_in_group = b.and_u32(raw_cta_m, g_mask);
    let pid_in_group = b.add_u32(b.mul_u32(m_in_group, grid_n_u), raw_cta_n);
    let swz_m = b.or_u32(first_pid_m, b.and_u32(pid_in_group, g_mask));
    let swz_n = b.shr_u32(pid_in_group, g_shift);

    if m_ext
        .static_val
        .is_some_and(|v| v.div_ceil(eff_tile_m) % group_m == 0)
    {
        return (swz_m, swz_n);
    }
    let grid_m_u = ceil_div_const_u32(b, m_ext, eff_tile_m);
    let group_end = b.add_u32(first_pid_m, b.const_u32(group_m));
    let in_full_strip = b.cmp_u32(SimtCmp::Le, group_end, grid_m_u);
    (
        b.selp_u32(swz_m, raw_cta_m, in_full_strip),
        b.selp_u32(swz_n, raw_cta_n, in_full_strip),
    )
}

/// Single-authority tile-geometry check shared across all 5 MMA pipelines in
/// `contract_pipeline.rs`: refuses silent `.max(mma.*)` clamping and verifies
/// that `TilePipelineSpec.tile_{m,n,k}` agrees with `Contract.tile_{m,n,k}` and
/// satisfies `tile_{m,n,k} >= mma.{m,n,k}` and `mma.k | tile_k`.
fn verified_pipeline_tiles(
    stage: &DoubleBufferedTileStage,
    pipeline: Option<&TilePipelineSpec>,
    spec: &MatrixAtomSpec,
    pipeline_name: &str,
) -> Result<(u32, u32, u32), String> {
    let mma_m = spec.m.max(1);
    let mma_n = spec.n.max(1);
    let mma_k = spec.k.max(1);
    let (tile_m, tile_n, tile_k) = if let Some(tp) = pipeline {
        if tp.tile_m != stage.tile_m || tp.tile_n != stage.tile_n || tp.tile_k != stage.tile_k {
            return Err(format!(
                "{pipeline_name}: TilePipelineSpec tiles ({}x{}x{}) disagree with Contract tiles ({}x{}x{})",
                tp.tile_m, tp.tile_n, tp.tile_k, stage.tile_m, stage.tile_n, stage.tile_k
            ));
        }
        (tp.tile_m, tp.tile_n, tp.tile_k)
    } else {
        (stage.tile_m, stage.tile_n, stage.tile_k)
    };
    if tile_m < mma_m || tile_n < mma_n || tile_k < mma_k || !tile_k.is_multiple_of(mma_k) {
        return Err(format!(
            "{pipeline_name}: tile geometry ({tile_m}x{tile_n}x{tile_k}) violates MMA shape ({mma_m}x{mma_n}x{mma_k})"
        ));
    }
    Ok((tile_m, tile_n, tile_k))
}

fn pipeline_smem_slot<'a>(
    layout: &'a seismic_schedule::scratch::LaunchLocalSmemLayout,
    id: &str,
) -> Option<&'a seismic_schedule::scratch::LocalTempAllocation> {
    layout.allocations.iter().find(|a| a.id == id)
}

fn pipeline_smem_stage_bytes(
    layout: &seismic_schedule::scratch::LaunchLocalSmemLayout,
    id: &str,
    stage_count: u32,
) -> u32 {
    pipeline_smem_slot(layout, id).map_or(0, |s| s.byte_len / stage_count.max(1))
}

fn checkout_pipeline_arena_slot<B: SimtBuilder>(
    arena: &mut crate::PlannedSmemArena<'_, B>,
    id: &str,
) -> Result<B::U32, String> {
    use crate::PlannedSmemEmitter as _;
    let slot = arena.take_slot_by_id(id)?;
    arena.begin_write(&slot, 0)?;
    arena.slot_addr_for_write(&slot, crate::SlotOffset::Static { byte_offset: 0 }, 1, 1)
}

pub(super) fn lower_contract_tiled_pipeline<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    stage: &DoubleBufferedTileStage,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let tp = env.tile_pipeline().ok_or_else(|| {
        "committed MMA Contract node requires a priced TilePipelineSpec; refusing unpriced uniform SMEM staging fallback".to_string()
    })?;

    // Single-owner hardware MMA scope gate: fail closed with zero silent fallback.
    match stage.spec.scope {
        MatrixAtomScope::Threadgroup { simdgroups } => {
            if stage.spec != tp.mma
                || !matches!(tp.warp_split, WarpRoleSplit::Uniform { warps_m: 1, warps_n: 1 })
                || b.block_threads() != Some(32 * u32::from(simdgroups.get()))
                || SubgroupGeom::from_builder(b).size() != 32
            {
                return Err(format!("whole-threadgroup MMA {simdgroups} requires one 32*N-thread owner"));
            }
        }
        MatrixAtomScope::CtaGroup { .. } => {
            return Err(format!(
                "Datacenter Blackwell tcgen05 CtaGroup atom {:?} requires an sm_100a TMEM pipeline (unsupported on sm_90a/sm_120a/sm_121a); refusing silent fallback",
                stage.spec
            ));
        }
        MatrixAtomScope::Warpgroup { warps: 4 } => {
            if !b.supports_warpgroup_mma() {
                return Err(format!(
                    "Hopper Warpgroup wgmma atom {:?} is unsupported on this backend (wgmma is strictly sm_90a-only; unsupported on sm_100a/sm_120a/sm_121a); refusing silent fallback",
                    stage.spec
                ));
            }
        }
        MatrixAtomScope::Warpgroup { warps } => {
            return Err(format!(
                "unsupported Warpgroup MMA warp count {warps} (expected 4 warps = 128 threads)"
            ));
        }
        MatrixAtomScope::Subgroup => {}
        other => {
            return Err(format!(
                "lower_contract_tiled_pipeline unsupported MatrixAtomScope {other:?} for {:?}",
                stage.spec
            ));
        }
    }

    // 1. SM120+ TMA warp-specialized producer/consumer pipeline.
    let use_tma = env.ctx.policy.use_tma_warp_spec
        || tp.uses_tma()
        || matches!(tp.warp_split, WarpRoleSplit::ProducerConsumer { .. });
    if use_tma {
        return emit_tma_producer_consumer_pipeline(b, node, stage, &tp, env);
    }

    // 2. Zero-SMEM DirectDeviceTensor pipeline (Metal 4.0 NAX dense FP16/BF16,
    //    Vulkan BDA CoopMat streaming, etc.).
    if tp.is_direct_device_tensor() && !stage.spec.is_block_scaled() && !stage.a_needs_e2m1_quant {
        let k_exact = resolve_static_k_extent(node, stage.a_tensor, stage.b_tensor, env)
            .is_some_and(|k| k % tp.mma.k.max(1) == 0);
        let a_base = env.buf_base(b, stage.a_tensor)?;
        let b_base = env.buf_base(b, stage.b_tensor)?;
        let coherent_block = is_tensor_system_coherent(env, stage.a_tensor)
            || is_tensor_system_coherent(env, stage.b_tensor)
            || b.is_base_system_coherent(a_base)
            || b.is_base_system_coherent(b_base);
        if k_exact && !coherent_block {
            return emit_direct_device_tensor_pipeline(b, node, stage, &tp, env);
        }
        return Err(format!(
            "DirectDeviceTensor TilePipelineSpec cannot be lowered (k_exact={k_exact}, coherent_block={coherent_block}); refusing silent fallthrough to SMEM-staged pipeline on a DirectDeviceTensor SMEM budget"
        ));
    }
    // 2b. Composable `DequantToSmem` (`SwarToSmem`) pipeline:
    //     - Metal 4.0 NAX quantized prefill (`A = DirectDevice`, `B = DequantToSmem`)
    //     - Vulkan `coopmat` / Metal 3.2 quantized prefill (`A = SyncSmem`, `B = DequantToSmem`)
    if tp.uses_dequant_to_smem() && !stage.spec.is_block_scaled() {
        return emit_dequant_to_smem_pipeline(b, node, stage, &tp, env);
    }
    // 2c. Universal exact integer group-fold INT8 matrix-unit pipeline
    //     (CUDA `16x8x32` with zero-SMEM register `mma_fold_s32_to_f32`,
    //      Metal 4 NAX `32x32x32`, Vulkan `16x16x16` / `16x16x32`).
    if tp.uses_quantized_int8_group_fold() && !stage.spec.is_block_scaled() {
        return emit_quantized_int8_group_fold_pipeline(b, node, stage, &tp, env);
    }

    // 3. Uniform SMEM-staged pipeline (CpAsync16, Vector16Copy, in-register SWAR),
    //    now strictly backed by a verified, priced `TilePipelineSpec`.
    stage.emit(b, node, env)
}

/// The selected policy determines whether the final accumulator is
/// published to a CTA tile and consumed by the original output block.
fn ordered_output_body<'a>(
    node: &'a ScheduledNode,
    pipeline: &TilePipelineSpec,
) -> Result<Option<&'a seismic_loop_ir::compute::to_loop_ir::ContractOutputBody>, String> {
    if pipeline.epilogue != seismic_schedule::EpilogueFusionPolicy::SharedStageFusedConsumer {
        return Ok(None);
    }
    node.contraction_map().and_then(|map| map.output_body.as_ref()).map(Some)
        .ok_or_else(|| "selected MMA output body is missing".into())
}

fn alloc_dedicated_mma_shared_out<B: SimtBuilder>(
    b: &B,
    env: &LowerEnv<'_, B>,
    val: ValId,
    smem_offset: u32,
    eff_tile_m: u32,
    eff_tile_n: u32,
    acc: MatrixElem,
) -> Result<B::U32, String> {
    let acc_elem_bytes: u32 = match acc {
        MatrixElem::F32 | MatrixElem::S32 | MatrixElem::U32 => 4,
        MatrixElem::F16 | MatrixElem::BF16 => 2,
        other => {
            return Err(format!(
                "alloc_dedicated_mma_shared_out: unsupported accumulator {other:?}"
            ));
        }
    };
    let byte_len = eff_tile_m
        .checked_mul(eff_tile_n)
        .and_then(|n| n.checked_mul(acc_elem_bytes))
        .ok_or_else(|| "coupled MMA shared tile byte length overflow".to_string())?;
    let slot_id = format!("coupled_mma_tile_v{}", val.0);
    env.alloc_planned_shared_slot(
        b,
        "coupled_contract_mma_out",
        &slot_id,
        smem_offset,
        16,
        byte_len,
    )
}

#[allow(clippy::too_many_arguments)]
fn emit_mma_output_body<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    env: &LowerEnv<'_, B>,
    spec: &MatrixAtomSpec,
    ownership: MmaFragmentOwnership,
    eff_tile_m: u32,
    eff_tile_n: u32,
    pipeline: &TilePipelineSpec,
    accs: &[B::MmaAcc],
    warp_m_slice: &dyn Fn(&B, u32) -> B::U32,
    warp_n_slice: &dyn Fn(&B, u32) -> B::U32,
    tile_m_origin: B::U32,
    tile_n_origin: B::U32,
    global_m: B::U32,
    global_n: B::U32,
    body: &seismic_loop_ir::compute::to_loop_ir::ContractOutputBody,
    block_threads: u32,
    epilogue_smem_base: Option<B::U32>,
) -> Result<(), String> {
    let acc_elem_bytes: u32 = match spec.acc {
        MatrixElem::F32 | MatrixElem::S32 | MatrixElem::U32 => 4,
        MatrixElem::F16 | MatrixElem::BF16 => 2,
        other => {
            return Err(format!(
                "emit_mma_output_body: unsupported accumulator {other:?}"
            ));
        }
    };
    let out_smem = match epilogue_smem_base {
        Some(base) => base,
        None => {
            let _ = pipeline
                .smem_layout
                .offset_of(SMEM_SLOT_MMA_EPILOGUE_C)
                .ok_or_else(|| "selected MMA output body lacks its accumulator tile".to_string())?;
            solve_cta_smem_slot(
                b,
                env,
                "contract_pipeline_mma_out",
                SMEM_SLOT_MMA_EPILOGUE_C,
                16,
                eff_tile_m * eff_tile_n * acc_elem_bytes,
            )?
        }
    };
    emit_mma_store_shared_epilogue(
        b, spec, ownership, eff_tile_m, eff_tile_n, out_smem, accs,
        warp_m_slice, warp_n_slice, true,
    )?;
    emit_staged_output_body(
        b, node, env, spec, eff_tile_m, eff_tile_n, tile_m_origin, tile_n_origin,
        global_m, global_n, body, block_threads, out_smem,
    )
}

#[allow(clippy::too_many_arguments)]
fn emit_staged_output_body<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    env: &LowerEnv<'_, B>,
    spec: &MatrixAtomSpec,
    eff_tile_m: u32,
    eff_tile_n: u32,
    tile_m_origin: B::U32,
    tile_n_origin: B::U32,
    global_m: B::U32,
    global_n: B::U32,
    body: &seismic_loop_ir::compute::to_loop_ir::ContractOutputBody,
    block_threads: u32,
    out_smem: B::U32,
) -> Result<(), String> {
    let acc_elem_shift = match spec.acc {
        MatrixElem::F32 => 2,
        MatrixElem::F16 | MatrixElem::BF16 => 1,
        other => return Err(format!("unsupported ordered output accumulator {other:?}")),
    };
    let total_elems = eff_tile_m.saturating_mul(eff_tile_n);
    let tid = b.tid_x();
    let stride_u = b.const_u32(block_threads.max(1));
    let total_u = b.const_u32(total_elems);
    let tn_u = b.const_u32(eff_tile_n.max(1));

    let coupled_tiles = env.coupled_mma_tiles_snapshot();
    b.for_loop_u32(tid, total_u, stride_u, None, |b, idx| {
        let local_r = b.div_u32(idx, tn_u);
        let local_c = b.rem_u32(idx, tn_u);
        let global_r = b.add_u32(tile_m_origin, local_r);
        let global_c = b.add_u32(tile_n_origin, local_c);
        let in_m = b.cmp_u32(SimtCmp::Lt, global_r, global_m);
        let in_n = b.cmp_u32(SimtCmp::Lt, global_c, global_n);
        let in_mn = b.and_pred(in_m, in_n);
        b.if_else(
            in_mn,
            |b| {
                let smem_addr =
                    b.add_u32(out_smem, b.shl_u32(idx, b.const_u32(acc_elem_shift)));
                let acc = match spec.acc {
                    MatrixElem::F32 => b.ld_shared_f32(smem_addr),
                    MatrixElem::F16 => b.cvt_f16_to_f32(b.ld_shared_u16(smem_addr)?),
                    MatrixElem::BF16 => b.cvt_bf16_to_f32(b.ld_shared_u16(smem_addr)?),
                    other => {
                        return Err(format!(
                            "emit_staged_output_body: unsupported accumulator {other:?}"
                        ));
                    }
                };

                // Bind any coupled horizontal sibling MMA accumulators (e.g.
                // `dense_expand`'s `gate` tile staged in SMEM alongside `up`)
                // directly for `(local_r, local_c)` before running the shared
                // epilogue body.
                if coupled_tiles.is_empty() {
                    emit_contract_output_body(b, node, body, global_r, global_c, acc, env)
                } else {
                    env.with_isolated_scope(|| {
                        for &(sib_vid, sib_base, sib_tm, sib_tn, sib_acc) in &coupled_tiles {
                            if sib_tm == eff_tile_m && sib_tn == eff_tile_n {
                                let sib_shift = match sib_acc {
                                    MatrixElem::F32 => 2u32,
                                    MatrixElem::F16 | MatrixElem::BF16 => 1u32,
                                    other => {
                                        return Err(format!(
                                            "emit_staged_output_body: unsupported sibling accumulator {other:?}"
                                        ));
                                    }
                                };
                                let sib_addr = b.add_u32(
                                    sib_base,
                                    b.shl_u32(idx, b.const_u32(sib_shift)),
                                );
                                let sib_val = match sib_acc {
                                    MatrixElem::F32 => b.ld_shared_f32(sib_addr),
                                    MatrixElem::F16 => {
                                        b.cvt_f16_to_f32(b.ld_shared_u16(sib_addr)?)
                                    }
                                    MatrixElem::BF16 => {
                                        b.cvt_bf16_to_f32(b.ld_shared_u16(sib_addr)?)
                                    }
                                    _ => unreachable!(),
                                };
                                env.insert_val(sib_vid, TypedVal::F32(sib_val));
                            }
                        }
                        emit_contract_output_body(b, node, body, global_r, global_c, acc, env)
                    })
                }
            },
            |_| Ok(()),
        )
    })
}

/// Single-owner shared-memory MMA epilogue emitter.
///
/// Guards every `mma_store_shared` by explicit subgroup fragment ownership
/// (`ms < m_slices && ns < n_slices`) so idle participant subgroups never write
/// out of bounds or overwrite active fragments, while keeping the CTA barrier
/// strictly collective (outside every subgroup guard).
#[allow(clippy::too_many_arguments)]
fn emit_mma_store_shared_epilogue<B: SimtBuilder>(
    b: &B,
    spec: &MatrixAtomSpec,
    ownership: MmaFragmentOwnership,
    eff_tile_m: u32,
    eff_tile_n: u32,
    out_smem: B::U32,
    accs: &[B::MmaAcc],
    warp_m_slice: &dyn Fn(&B, u32) -> B::U32,
    warp_n_slice: &dyn Fn(&B, u32) -> B::U32,
    shared_only_barrier: bool,
) -> Result<B::U32, String> {
    let acc_elem_bytes: u32 = match spec.acc {
        MatrixElem::F32 | MatrixElem::S32 | MatrixElem::U32 => 4,
        MatrixElem::F16 | MatrixElem::BF16 => 2,
        other => {
            return Err(format!(
                "emit_mma_store_shared_epilogue: unsupported accumulator {other:?}"
            ));
        }
    };
    let _ = eff_tile_m;
    let mma_m = spec.m.max(1);
    let mma_n = spec.n.max(1);
    let zero_u = b.const_u32(0);
    let out_stride = b.const_u32(eff_tile_n * acc_elem_bytes);
    for mp in 0..ownership.m_passes {
        let ms = warp_m_slice(b, mp);
        let emit_m = |b: &B| -> Result<(), String> {
            let row_off = if ownership.m_slices == 1 {
                zero_u
            } else {
                b.mul_u32(b.mul_u32(ms, b.const_u32(mma_m)), out_stride)
            };
            for np in 0..ownership.n_passes {
                let ns = warp_n_slice(b, np);
                let emit_store_shared = |b: &B| -> Result<(), String> {
                    let col_off = if ownership.n_slices == 1 {
                        zero_u
                    } else {
                        b.mul_u32(ns, b.const_u32(mma_n * acc_elem_bytes))
                    };
                    let dst = b.add_u32(out_smem, b.add_u32(row_off, col_off));
                    b.mma_store_shared(
                        spec,
                        &accs[(mp * ownership.n_passes + np) as usize],
                        dst,
                        out_stride,
                    )
                };
                if ownership.pass_needs_n_guard(np) {
                    let active = b.cmp_u32(SimtCmp::Lt, ns, b.const_u32(ownership.n_slices));
                    b.if_else(active, emit_store_shared, |_| Ok(()))?;
                } else {
                    emit_store_shared(b)?;
                }
            }
            Ok(())
        };
        if ownership.pass_needs_m_guard(mp) {
            let active = b.cmp_u32(SimtCmp::Lt, ms, b.const_u32(ownership.m_slices));
            b.if_else(active, emit_m, |_| Ok(()))?;
        } else {
            emit_m(b)?;
        }
    }
    // CTA barrier MUST stay strictly outside any subgroup guard.
    if shared_only_barrier {
        b.barrier_shared();
    } else {
        b.barrier();
    }
    Ok(out_smem)
}

/// Load a dense element `(row, col)` from `base` with `row_stride_elems` and convert to `F32`.
fn load_dense_elem_f32<B: SimtBuilder>(
    b: &B,
    base: B::U64,
    row: B::U32,
    col: B::U32,
    row_stride_bytes64: SimtVal64<B>,
    dtype: DType,
) -> Result<B::F32, String> {
    let elem_bytes = match dtype {
        DType::F16 | DType::BF16 => 2u32,
        DType::F32 => 4u32,
        other => {
            return Err(format!(
                "unsupported dense activation dtype {other:?} in tiled MMA staging"
            ))
        }
    };
    let row_off = mul_simt64(b, SimtVal64::U32(row), row_stride_bytes64)?;
    let col_off = b.mul_wide_u32(col, b.const_u32(elem_bytes));
    let elem_ptr = b.add_base_u64(b.add_base_u64(base, row_off.into_u64(b)), col_off);
    let zero_u = b.const_u32(0);
    Ok(match dtype {
        DType::F16 => b.cvt_f16_to_f32(b.ld_global_u16(elem_ptr, zero_u)),
        DType::BF16 => b.cvt_bf16_to_f32(b.ld_global_u16(elem_ptr, zero_u)),
        DType::F32 => b.ld_global_f32(elem_ptr, zero_u),
        DType::I32 | DType::U32 | DType::Bool | DType::U64 => {
            unreachable!("unsupported dense epilogue load dtype {dtype:?}")
        }
    })
}

/// Cooperatively stage dense activation tile `A[tile_m_origin..+eff_tile_m, k_origin..+eff_tile_k]`
/// into `smem_a` as `F32` (`st_shared_f32`) or packed `F16`/`BF16` `u32` words (`st_shared_u32`),
/// zero-clamping OOB.
#[allow(clippy::too_many_arguments)]
fn stage_dense_a_tile_to_smem_fp<B: SimtBuilder>(
    b: &B,
    a_base: B::U64,
    a_dtype: DType,
    a_row_stride_bytes64: SimtVal64<B>,
    smem_a: B::U32,
    tile_m_origin: B::U32,
    k_origin: B::U32,
    eff_tile_m: u32,
    eff_tile_k: u32,
    global_m: B::U32,
    global_k: B::U32,
    target_elem: MatrixElem,
    a_row_stride_bytes: u32,
    block_threads: u32,
    tid: B::U32,
) -> Result<(), String> {
    let zero_u = b.const_u32(0);
    let one_u = b.const_u32(1);
    let zero_f = b.const_f32(0.0);
    let stride_u = b.const_u32(a_row_stride_bytes);
    let row_stride_lo = match a_row_stride_bytes64 {
        SimtVal64::Const(c) => b.const_u32(c as u32),
        SimtVal64::U32(u) => u,
        SimtVal64::U64(u) => b.cvt_u64_to_u32(u),
    };
    let k_origin_bytes = b.shl_u32(k_origin, one_u);
    let base_or_stride_lo = b.or_u32(
        b.or_u32(b.cvt_u64_to_u32(a_base), row_stride_lo),
        k_origin_bytes,
    );
    let is_2b_fp = matches!(a_dtype, DType::F16 | DType::BF16);

    if target_elem == MatrixElem::F32 {
        if is_2b_fp && eff_tile_k % 2 == 0 {
            let pairs_per_row = eff_tile_k / 2;
            let total_pairs = eff_tile_m * pairs_per_row;
            let ppr_u = b.const_u32(pairs_per_row);
            let aligned_4b = b.cmp_u32(
                SimtCmp::Eq,
                b.and_u32(base_or_stride_lo, b.const_u32(3)),
                zero_u,
            );
            let mut pair_idx_base = 0u32;
            while pair_idx_base < total_pairs {
                let p_idx = if pair_idx_base == 0 {
                    tid
                } else {
                    b.add_u32(tid, b.const_u32(pair_idx_base))
                };
                let emit_pair = |b: &B| -> Result<(), String> {
                    let (local_r, local_p) = if pairs_per_row.is_power_of_two() {
                        (
                            b.shr_u32(p_idx, b.const_u32(pairs_per_row.trailing_zeros())),
                            b.and_u32(p_idx, b.const_u32(pairs_per_row - 1)),
                        )
                    } else {
                        (
                            b.cvt_u64_to_u32(b.div_u64(
                                b.cvt_u32_to_u64(p_idx),
                                b.const_u64(u64::from(pairs_per_row)),
                            )),
                            b.rem_u32(p_idx, ppr_u),
                        )
                    };
                    let global_r = b.add_u32(tile_m_origin, local_r);
                    let local_k0 = b.shl_u32(local_p, one_u);
                    let global_k0 = b.add_u32(k_origin, local_k0);
                    let global_k1 = b.add_u32(global_k0, one_u);
                    let in_r = b.cmp_u32(SimtCmp::Lt, global_r, global_m);
                    let in_k1 = b.cmp_u32(SimtCmp::Lt, global_k1, global_k);
                    let fast_4b = b.and_pred(b.and_pred(in_r, in_k1), aligned_4b);

                    let v0_cell = b.alloc_f32(zero_f);
                    let v1_cell = b.alloc_f32(zero_f);
                    b.if_else(
                        fast_4b,
                        |b| {
                            let row_off =
                                mul_simt64(b, SimtVal64::U32(global_r), a_row_stride_bytes64)?;
                            let col_off = b.mul_wide_u32(global_k0, b.const_u32(2));
                            let pair_ptr = b.add_base_u64(
                                b.add_base_u64(a_base, row_off.into_u64(b)),
                                col_off,
                            );
                            let raw = b.ld_global_u32(pair_ptr, zero_u, false);
                            let [f0, f1] = match a_dtype {
                                DType::F16 => b.unpack_f16x2_to_f32(raw),
                                DType::BF16 => [
                                    b.bitcast_u32_to_f32(b.shl_u32(raw, b.const_u32(16))),
                                    b.bitcast_u32_to_f32(b.and_u32(raw, b.const_u32(0xFFFF_0000))),
                                ],
                                DType::F32 | DType::I32 | DType::U32 | DType::Bool | DType::U64 => {
                                    unreachable!("expected 2-byte fp a_dtype, got {a_dtype:?}")
                                }
                            };
                            b.assign_f32(v0_cell, f0);
                            b.assign_f32(v1_cell, f1);
                            Ok(())
                        },
                        |b| {
                            let in_k0 = b.cmp_u32(SimtCmp::Lt, global_k0, global_k);
                            let in_any = b.and_pred(in_r, in_k0);
                            b.if_else(
                                in_any,
                                |b| {
                                    let f0 = load_dense_elem_f32(
                                        b,
                                        a_base,
                                        global_r,
                                        global_k0,
                                        a_row_stride_bytes64,
                                        a_dtype,
                                    )?;
                                    b.assign_f32(v0_cell, f0);
                                    b.if_else(
                                        in_k1,
                                        |b| {
                                            let f1 = load_dense_elem_f32(
                                                b,
                                                a_base,
                                                global_r,
                                                global_k1,
                                                a_row_stride_bytes64,
                                                a_dtype,
                                            )?;
                                            b.assign_f32(v1_cell, f1);
                                            Ok(())
                                        },
                                        |_| Ok(()),
                                    )
                                },
                                |_| Ok(()),
                            )
                        },
                    )?;

                    let smem_off = b.add_u32(
                        smem_a,
                        b.add_u32(
                            b.mul_u32(local_r, stride_u),
                            b.shl_u32(local_p, b.const_u32(3)),
                        ),
                    );
                    b.st_shared_f32(smem_off, v0_cell);
                    b.st_shared_f32(b.add_u32(smem_off, b.const_u32(4)), v1_cell);
                    Ok(())
                };

                if pair_idx_base + block_threads > total_pairs {
                    let active = b.cmp_u32(SimtCmp::Lt, p_idx, b.const_u32(total_pairs));
                    b.if_else(active, emit_pair, |_| Ok(()))?;
                } else {
                    emit_pair(b)?;
                }
                pair_idx_base += block_threads;
            }
            return Ok(());
        }

        let total_elems = eff_tile_m * eff_tile_k;
        let tk_u = b.const_u32(eff_tile_k);
        let mut elem_idx_base = 0u32;
        while elem_idx_base < total_elems {
            let e_idx = if elem_idx_base == 0 {
                tid
            } else {
                b.add_u32(tid, b.const_u32(elem_idx_base))
            };
            let emit_elem = |b: &B| -> Result<(), String> {
                let (local_r, local_k) = if eff_tile_k.is_power_of_two() {
                    (
                        b.shr_u32(e_idx, b.const_u32(eff_tile_k.trailing_zeros())),
                        b.and_u32(e_idx, b.const_u32(eff_tile_k - 1)),
                    )
                } else {
                    (
                        b.cvt_u64_to_u32(b.div_u64(
                            b.cvt_u32_to_u64(e_idx),
                            b.const_u64(u64::from(eff_tile_k)),
                        )),
                        b.rem_u32(e_idx, tk_u),
                    )
                };
                let global_r = b.add_u32(tile_m_origin, local_r);
                let global_k0 = b.add_u32(k_origin, local_k);
                let in_r = b.cmp_u32(SimtCmp::Lt, global_r, global_m);
                let in_k = b.cmp_u32(SimtCmp::Lt, global_k0, global_k);
                let in_bounds = b.and_pred(in_r, in_k);

                let val_cell = b.alloc_f32(zero_f);
                b.if_else(
                    in_bounds,
                    |b| {
                        let v = load_dense_elem_f32(
                            b,
                            a_base,
                            global_r,
                            global_k0,
                            a_row_stride_bytes64,
                            a_dtype,
                        )?;
                        b.assign_f32(val_cell, v);
                        Ok(())
                    },
                    |_| Ok(()),
                )?;

                let smem_off = b.add_u32(
                    smem_a,
                    b.add_u32(
                        b.mul_u32(local_r, stride_u),
                        b.shl_u32(local_k, b.const_u32(2)),
                    ),
                );
                b.st_shared_f32(smem_off, val_cell);
                Ok(())
            };

            if elem_idx_base + block_threads > total_elems {
                let active = b.cmp_u32(SimtCmp::Lt, e_idx, b.const_u32(total_elems));
                b.if_else(active, emit_elem, |_| Ok(()))?;
            } else {
                emit_elem(b)?;
            }
            elem_idx_base += block_threads;
        }
        return Ok(());
    }

    let pack_pair = |b: &B, v0: B::F32, v1: B::F32| -> Result<B::U32, String> {
        match target_elem {
            MatrixElem::F16 => b.pack_f32x2_to_f16x2_u32(v0, v1),
            MatrixElem::BF16 => b.pack_f32x2_to_bf16x2_u32(v0, v1),
            other => Err(format!(
                "stage_dense_a_tile_to_smem_fp unsupported target {other:?}"
            )),
        }
    };

    if is_2b_fp && eff_tile_k % 4 == 0 {
        let convert_pair_u32 = |b: &B, raw: B::U32| -> Result<B::U32, String> {
            match (a_dtype, target_elem) {
                (DType::F16, MatrixElem::F16) | (DType::BF16, MatrixElem::BF16) => Ok(raw),
                (DType::F16, MatrixElem::BF16) => {
                    let [f0, f1] = b.unpack_f16x2_to_f32(raw);
                    b.pack_f32x2_to_bf16x2_u32(f0, f1)
                }
                (DType::BF16, MatrixElem::F16) => {
                    let f0 = b.bitcast_u32_to_f32(b.shl_u32(raw, b.const_u32(16)));
                    let f1 = b.bitcast_u32_to_f32(b.and_u32(raw, b.const_u32(0xFFFF_0000)));
                    b.pack_f32x2_to_f16x2_u32(f0, f1)
                }
                (
                    DType::F32 | DType::I32 | DType::U32 | DType::Bool | DType::U64,
                    _,
                )
                | (
                    DType::F16 | DType::BF16,
                    MatrixElem::TF32
                    | MatrixElem::F32
                    | MatrixElem::F8E4M3
                    | MatrixElem::F8E5M2
                    | MatrixElem::S8
                    | MatrixElem::U8
                    | MatrixElem::S32
                    | MatrixElem::U32
                    | MatrixElem::NvFp4
                    | MatrixElem::MxFp4
                    | MatrixElem::MxFp8,
                ) => Err(format!(
                    "unsupported 2-byte fp pair conversion from {a_dtype:?} to {target_elem:?}"
                )),
            }
        };
        let quads_per_row = eff_tile_k / 4;
        let total_quads = eff_tile_m * quads_per_row;
        let qpr_u = b.const_u32(quads_per_row);
        let aligned_8b = b.cmp_u32(
            SimtCmp::Eq,
            b.and_u32(base_or_stride_lo, b.const_u32(7)),
            zero_u,
        );
        let two_u = b.const_u32(2);
        let three_u = b.const_u32(3);

        let mut quad_idx_base = 0u32;
        while quad_idx_base < total_quads {
            let q_idx = if quad_idx_base == 0 {
                tid
            } else {
                b.add_u32(tid, b.const_u32(quad_idx_base))
            };
            let emit_quad = |b: &B| -> Result<(), String> {
                let (local_r, local_q) = if quads_per_row.is_power_of_two() {
                    (
                        b.shr_u32(q_idx, b.const_u32(quads_per_row.trailing_zeros())),
                        b.and_u32(q_idx, b.const_u32(quads_per_row - 1)),
                    )
                } else {
                    (
                        b.cvt_u64_to_u32(b.div_u64(
                            b.cvt_u32_to_u64(q_idx),
                            b.const_u64(u64::from(quads_per_row)),
                        )),
                        b.rem_u32(q_idx, qpr_u),
                    )
                };
                let global_r = b.add_u32(tile_m_origin, local_r);
                let local_k0 = b.shl_u32(local_q, two_u);
                let global_k0 = b.add_u32(k_origin, local_k0);
                let global_k3 = b.add_u32(global_k0, three_u);
                let in_r = b.cmp_u32(SimtCmp::Lt, global_r, global_m);
                let in_quad = b.and_pred(in_r, b.cmp_u32(SimtCmp::Lt, global_k3, global_k));
                let fast_8b = b.and_pred(in_quad, aligned_8b);

                let p0_cell = b.alloc_u32(zero_u);
                let p1_cell = b.alloc_u32(zero_u);
                b.if_else(
                    fast_8b,
                    |b| {
                        let row_off =
                            mul_simt64(b, SimtVal64::U32(global_r), a_row_stride_bytes64)?;
                        let col_off = b.mul_wide_u32(global_k0, two_u);
                        let quad_ptr = b.add_base_u64(
                            b.add_base_u64(a_base, row_off.into_u64(b)),
                            col_off,
                        );
                        let [raw0, raw1] = b.ld_global_v2_u32(quad_ptr, zero_u, false);
                        b.assign_u32(p0_cell, convert_pair_u32(b, raw0)?);
                        b.assign_u32(p1_cell, convert_pair_u32(b, raw1)?);
                        Ok(())
                    },
                    |b| {
                        let in_k0 = b.cmp_u32(SimtCmp::Lt, global_k0, global_k);
                        let in_any = b.and_pred(in_r, in_k0);
                        b.if_else(
                            in_any,
                            |b| {
                                let v0 = load_dense_elem_f32(
                                    b,
                                    a_base,
                                    global_r,
                                    global_k0,
                                    a_row_stride_bytes64,
                                    a_dtype,
                                )?;
                                let global_k1 = b.add_u32(global_k0, one_u);
                                let v1_cell = b.alloc_f32(zero_f);
                                b.if_else(
                                    b.cmp_u32(SimtCmp::Lt, global_k1, global_k),
                                    |b| {
                                        let v1 = load_dense_elem_f32(
                                            b,
                                            a_base,
                                            global_r,
                                            global_k1,
                                            a_row_stride_bytes64,
                                            a_dtype,
                                        )?;
                                        b.assign_f32(v1_cell, v1);
                                        Ok(())
                                    },
                                    |_| Ok(()),
                                )?;
                                b.assign_u32(p0_cell, pack_pair(b, v0, v1_cell)?);

                                let global_k2 = b.add_u32(global_k0, two_u);
                                b.if_else(
                                    b.cmp_u32(SimtCmp::Lt, global_k2, global_k),
                                    |b| {
                                        let v2 = load_dense_elem_f32(
                                            b,
                                            a_base,
                                            global_r,
                                            global_k2,
                                            a_row_stride_bytes64,
                                            a_dtype,
                                        )?;
                                        let v3_cell = b.alloc_f32(zero_f);
                                        b.if_else(
                                            b.cmp_u32(SimtCmp::Lt, global_k3, global_k),
                                            |b| {
                                                let v3 = load_dense_elem_f32(
                                                    b,
                                                    a_base,
                                                    global_r,
                                                    global_k3,
                                                    a_row_stride_bytes64,
                                                    a_dtype,
                                                )?;
                                                b.assign_f32(v3_cell, v3);
                                                Ok(())
                                            },
                                            |_| Ok(()),
                                        )?;
                                        b.assign_u32(p1_cell, pack_pair(b, v2, v3_cell)?);
                                        Ok(())
                                    },
                                    |_| Ok(()),
                                )
                            },
                            |_| Ok(()),
                        )
                    },
                )?;

                let smem_off = b.add_u32(
                    smem_a,
                    b.add_u32(
                        b.mul_u32(local_r, stride_u),
                        b.shl_u32(local_q, three_u),
                    ),
                );
                b.st_shared_u32(smem_off, p0_cell);
                b.st_shared_u32(b.add_u32(smem_off, b.const_u32(4)), p1_cell);
                Ok(())
            };

            if quad_idx_base + block_threads > total_quads {
                let active = b.cmp_u32(SimtCmp::Lt, q_idx, b.const_u32(total_quads));
                b.if_else(active, emit_quad, |_| Ok(()))?;
            } else {
                emit_quad(b)?;
            }
            quad_idx_base += block_threads;
        }
        return Ok(());
    }

    let pairs_per_row = eff_tile_k / 2;
    let total_pairs = eff_tile_m * pairs_per_row;
    let ppr_u = b.const_u32(pairs_per_row);

    let mut pair_idx_base = 0u32;
    while pair_idx_base < total_pairs {
        let p_idx = if pair_idx_base == 0 {
            tid
        } else {
            b.add_u32(tid, b.const_u32(pair_idx_base))
        };
        let emit_pair = |b: &B| -> Result<(), String> {
            let (local_r, local_p) = if pairs_per_row.is_power_of_two() {
                (
                    b.shr_u32(p_idx, b.const_u32(pairs_per_row.trailing_zeros())),
                    b.and_u32(p_idx, b.const_u32(pairs_per_row - 1)),
                )
            } else {
                (
                    b.cvt_u64_to_u32(b.div_u64(
                        b.cvt_u32_to_u64(p_idx),
                        b.const_u64(u64::from(pairs_per_row)),
                    )),
                    b.rem_u32(p_idx, ppr_u),
                )
            };
            let global_r = b.add_u32(tile_m_origin, local_r);
            let local_k0 = b.shl_u32(local_p, one_u);
            let global_k0 = b.add_u32(k_origin, local_k0);
            let global_k1 = b.add_u32(global_k0, one_u);

            let in_r = b.cmp_u32(SimtCmp::Lt, global_r, global_m);
            let in_k0 = b.cmp_u32(SimtCmp::Lt, global_k0, global_k);
            let in_k1 = b.cmp_u32(SimtCmp::Lt, global_k1, global_k);
            let in_any = b.and_pred(in_r, in_k0);

            let packed_cell = b.alloc_u32(zero_u);
            b.if_else(
                in_any,
                |b| {
                    let v0 =
                        load_dense_elem_f32(b, a_base, global_r, global_k0, a_row_stride_bytes64, a_dtype)?;
                    let v1_cell = b.alloc_f32(zero_f);
                    b.if_else(
                        in_k1,
                        |b| {
                            let v1 = load_dense_elem_f32(
                                b,
                                a_base,
                                global_r,
                                global_k1,
                                a_row_stride_bytes64,
                                a_dtype,
                            )?;
                            b.assign_f32(v1_cell, v1);
                            Ok(())
                        },
                        |_| Ok(()),
                    )?;
                    b.assign_u32(packed_cell, pack_pair(b, v0, v1_cell)?);
                    Ok(())
                },
                |_| Ok(()),
            )?;

            let smem_off = b.add_u32(
                smem_a,
                b.add_u32(
                    b.mul_u32(local_r, stride_u),
                    b.shl_u32(local_p, b.const_u32(2)),
                ),
            );
            b.st_shared_u32(smem_off, packed_cell);
            Ok(())
        };

        if pair_idx_base + block_threads > total_pairs {
            let active = b.cmp_u32(SimtCmp::Lt, p_idx, b.const_u32(total_pairs));
            b.if_else(active, emit_pair, |_| Ok(()))?;
        } else {
            emit_pair(b)?;
        }
        pair_idx_base += block_threads;
    }
    Ok(())
}

/// Composable `DequantToSmem` (`SwarToSmem`) tiled MMA lowering driven strictly
/// by [`TilePipelineSpec`]:
/// - When `a_load == DirectDeviceTensor` (Metal 4.0 NAX): zero SMEM for `A`,
///   cooperative `QuantizedRowReader::decode_tile_to_smem_fp` for `B` into
///   threadgroup SMEM, and `mma_step(DeviceTensorTile(A), SmemTile(B))`.
/// - When `a_load == Vector16Copy | CpAsync16` (Vulkan `coopmat`, Metal 3.2):
///   cooperative load for `A` + `QuantizedRowReader` decode for `B` into SMEM,
///   and `mma_step(SmemTile(A), SmemTile(B))`.
pub(super) fn emit_dequant_to_smem_pipeline<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    stage: &DoubleBufferedTileStage,
    pipeline: &TilePipelineSpec,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let spec = &pipeline.mma;
    let mma_m = spec.m.max(1);
    let mma_n = spec.n.max(1);
    let mma_k = spec.k.max(1);
    let (eff_tile_m, eff_tile_n, eff_tile_k) = verified_pipeline_tiles(
        stage,
        Some(pipeline),
        spec,
        "emit_dequant_to_smem_pipeline",
    )?;
    let k_substeps = pipeline.k_substeps.max(1);
    let m_slices = eff_tile_m.div_ceil(mma_m);
    let n_slices = eff_tile_n.div_ceil(mma_n);

    let (target_b_elem, b_row_stride_bytes) = match pipeline.b_dequant {
        seismic_schedule::InlineDequantStage::SwarToSmem {
            target_mma_elem,
            padded_row_stride_bytes,
            ..
        } => (target_mma_elem, padded_row_stride_bytes),
        other => {
            return Err(format!(
                "emit_dequant_to_smem_pipeline expected b_dequant=SwarToSmem, got {other:?}"
            ))
        }
    };
    let a_direct = matches!(pipeline.a_load, TileAsyncLoadKind::DirectDeviceTensor { .. });
    let a_access_mode = match pipeline.a_load {
        TileAsyncLoadKind::DirectDeviceTensor { access_mode } => access_mode,
        _ => seismic_schedule::AccessMode::Default,
    };
    let a_elem_bytes = match spec.a {
        MatrixElem::F16 | MatrixElem::BF16 => 2u32,
        MatrixElem::S8 | MatrixElem::MxFp8 => 1u32,
        MatrixElem::TF32 | MatrixElem::F32 | MatrixElem::S32 | MatrixElem::U32 => 4u32,
        MatrixElem::F8E4M3
        | MatrixElem::F8E5M2
        | MatrixElem::U8
        | MatrixElem::NvFp4
        | MatrixElem::MxFp4 => {
            return Err(format!(
                "emit_dequant_to_smem_pipeline: unsupported MMA A elem {:?}",
                spec.a
            ));
        }
    };
    let b_elem_bytes = match target_b_elem {
        MatrixElem::F16 | MatrixElem::BF16 => 2u32,
        MatrixElem::S8 | MatrixElem::MxFp8 => 1u32,
        MatrixElem::TF32 | MatrixElem::F32 | MatrixElem::S32 | MatrixElem::U32 => 4u32,
        MatrixElem::F8E4M3
        | MatrixElem::F8E5M2
        | MatrixElem::U8
        | MatrixElem::NvFp4
        | MatrixElem::MxFp4 => {
            return Err(format!(
                "emit_dequant_to_smem_pipeline: unsupported MMA B elem {target_b_elem:?}"
            ));
        }
    };
    let a_row_stride_bytes = match pipeline.a_load {
        TileAsyncLoadKind::Vector16Copy {
            padded_row_stride_bytes,
            ..
        } => padded_row_stride_bytes,
        TileAsyncLoadKind::CpAsync16 { stage_bytes, .. }
            if stage_bytes > 0 && stage_bytes % eff_tile_m == 0 =>
        {
            stage_bytes / eff_tile_m
        }
        _ => eff_tile_k * a_elem_bytes,
    };

    let [(a, a_recipe), (weight, b_recipe)] = node.contract_operands()?;
    if (*a, *weight) != (stage.a_tensor, stage.b_tensor) {
        return Err("pipeline tensor roles disagree with the scheduled contraction".into());
    }
    let b_format = b_recipe.format();
    let a_dtype = dense_activation_dtype(stage.a_tensor, a_recipe, env.ctx)?;
    let a_src_elem_bytes = match a_dtype {
        DType::F16 | DType::BF16 => 2u32,
        DType::F32 => 4u32,
        other => {
            return Err(format!(
                "emit_dequant_to_smem_pipeline unsupported dense A dtype {other:?}"
            ))
        }
    };

    // `b_tensor` (quantized weights) must be rank-2 (or verified batched rank-3)
    // unpitched; `a_tensor` and global outputs may be row-pitched (`stride[last] == 1`)
    // with arbitrary dynamic or static row strides.
    let batched_rank3 = batched_rank3_layout(node);
    let is_batched_rank3 = batched_rank3.is_some();
    let a_is_reshaped_rank3 = !is_batched_rank3
        && env
            .ctx
            .abi
            .tensor_extents
            .get(&stage.a_tensor)
            .is_some_and(|e| e.len() == 3)
        && env
            .ctx
            .abi
            .tensor_extents
            .get(&stage.b_tensor)
            .is_some_and(|e| e.len() == 2);
    let a_is_batched_mg = batched_rank3.as_ref().is_some_and(|b3| b3.a_group_axis == 1);
    let a_is_batched_gn = batched_rank3.as_ref().is_some_and(|b3| b3.a_group_axis == 0);
    let (m_ext, n_ext, k_ext) =
        resolve_mma_extents(b, node, stage.a_tensor, stage.b_tensor, env)?;
    let a_stride = resolve_rank2_row_stride_mode(
        b,
        stage.a_tensor,
        k_ext,
        a_src_elem_bytes,
        a_is_reshaped_rank3,
        a_is_batched_mg,
        a_is_batched_gn,
        env,
        "emit_dequant_to_smem_pipeline",
    )?;
    let a_row_stride_bytes64 = a_stride.bytes64;
    let a_row_stride_elems = a_stride.elems_u32;
    let a_is_pitched = a_stride.is_pitched;
    let global_m = m_ext.runtime;
    let global_n = n_ext.runtime;
    let global_k = k_ext.runtime;
    let exact_m = m_ext.static_val.is_some_and(|v| v % eff_tile_m == 0);
    let exact_mma_m = m_ext.static_val.is_some_and(|v| v % mma_m == 0);
    let exact_n = n_ext.static_val.is_some_and(|v| v % eff_tile_n == 0);
    let exact_k = k_ext.static_val.is_some_and(|v| v % eff_tile_k == 0);
    let exact_mma_k = match k_ext.static_val {
        Some(v) => v % mma_k == 0,
        // When `K` is symbolic, `contract_map` is the single owner of
        // `DirectDeviceTensor` admission and only schedules `a_load = DirectDeviceTensor`
        // when `ValEquiv` statically proves `K % mma_k == 0` (e.g. `where K % 32 == 0`,
        // enforced against original symbols at bind). Lowering still emits explicit
        // `k_cur < global_k` substep guards because `exact_k` stays `false`.
        None => a_direct,
    };

    let raw_a_base = env.buf_base(b, stage.a_tensor)?;
    let a_base = if let Some(ref b3) = batched_rank3 {
        offset_batched_rank3_base(
            b,
            raw_a_base,
            stage.a_tensor,
            b3.a_group_axis,
            a_src_elem_bytes,
            None,
            None,
            env,
        )?
    } else {
        raw_a_base
    };
    let a_system_coherent =
        b.is_base_system_coherent(a_base) || is_tensor_system_coherent(env, stage.a_tensor);
    let sg = SubgroupGeom::from_builder(b);
    let block_threads = b.block_threads().unwrap_or(sg.size()).max(sg.size());
    let sg_stage_slot =
        pipeline_smem_slot(&pipeline.smem_layout, SMEM_SLOT_PIPELINE_SG_STAGE);
    let sg_stage_bytes = sg_stage_slot.map_or(0, |s| s.byte_len);
    let a_dtype_matches_mma = matches!(
        (a_dtype, spec.a),
        (DType::F16, MatrixElem::F16)
            | (DType::BF16, MatrixElem::BF16)
            | (DType::F32, MatrixElem::F32)
    );
    let is_explicit_8x8_atom =
        spec.layout == MatrixLayoutTransparency::ExplicitLaneMap && mma_m == 8 && mma_k == 8;
    let per_sg_a_tile_bytes = mma_m.saturating_mul(mma_k).saturating_mul(a_elem_bytes);
    let warps_total = block_threads.div_ceil(sg.size().max(1)).max(1);
    let has_sg_a_scratch =
        is_explicit_8x8_atom && sg.size() == 32 && sg_stage_bytes >= warps_total.saturating_mul(per_sg_a_tile_bytes);
    let a_direct_m_safe = !is_explicit_8x8_atom || exact_mma_m || has_sg_a_scratch;
    // On non-NAX `ExplicitLaneMap` 8x8 atoms with per-warp `sg_stage` scratch,
    // system-coherent (`HostVisible` / `Awaited` / `RecordPort`) `A` routes
    // through coherent `ld_global_*` -> `warp_scratch` -> `simdgroup_load` from
    // `threadgroup` memory instead of dying at emission or issuing non-coherent
    // device `simdgroup_load`.
    let a_direct_coherence_safe = !a_system_coherent || has_sg_a_scratch;
    // Single-owner soundness check (`mfk85w #2` / `mebsby` / `m6aazu`):
    // Schedule is the single owner of `DirectDevice` vs SMEM staging for `A`.
    // Only stream `A` directly via `DeviceTensorTile` when `a_dtype == spec.a`,
    // `K % mma_k == 0` is statically proven (with explicit `k_cur < global_k`
    // substep guard whenever `K % eff_tile_k != 0`), `A` is unpitched
    // (`stride[0] == K`), coherence is satisfied (either `DeviceLocal` or
    // coherent-load per-warp `sg_stage` fallback), and (for non-NAX
    // `ExplicitLaneMap` 8x8 atoms whose `simdgroup_load` ignores row extents)
    // either `M % 8 == 0` is statically proven or `sg_stage` provides per-warp
    // tail-row scratch so OOB global reads are impossible. Lowering NEVER
    // allocates unbudgeted SMEM beyond what `LaunchLocalSmemLayout` reserved.
    let a_direct_legal = a_direct
        && exact_mma_k
        && !a_is_pitched
        && a_direct_coherence_safe
        && a_dtype_matches_mma
        && a_direct_m_safe;
    let a_smem_req_bytes = eff_tile_m * a_row_stride_bytes;
    let b_smem_req_bytes = eff_tile_n * b_row_stride_bytes;
    let planned_stage_count = u32::from(pipeline.stage_count.max(1));
    let planned_a_code_stage_bytes = pipeline_smem_stage_bytes(
        &pipeline.smem_layout,
        SMEM_SLOT_PIPELINE_A_CODE,
        planned_stage_count,
    );
    let planned_b_code_stage_bytes = pipeline_smem_stage_bytes(
        &pipeline.smem_layout,
        SMEM_SLOT_PIPELINE_B_CODE,
        planned_stage_count,
    );
    if !a_direct_legal && planned_a_code_stage_bytes < a_smem_req_bytes {
        return Err(format!(
            "emit_dequant_to_smem_pipeline: SMEM-staged A requires {a_smem_req_bytes} B, \
             but TilePipelineSpec budgeted only {planned_a_code_stage_bytes} B (a_direct_scheduled={a_direct}, \
             exact_mma_k={exact_mma_k}, a_is_pitched={a_is_pitched}, a_system_coherent={a_system_coherent}, \
             a_dtype_matches_mma={a_dtype_matches_mma}, a_direct_m_safe={a_direct_m_safe})"
        ));
    }
    if planned_b_code_stage_bytes < b_smem_req_bytes {
        return Err(format!(
            "emit_dequant_to_smem_pipeline: SMEM-staged B requires {b_smem_req_bytes} B, \
             but TilePipelineSpec budgeted only {planned_b_code_stage_bytes} B"
        ));
    }
    let a_direct = a_direct_legal;
    let b_physical_n_ext = resolve_b_physical_n_ext(b, node.contraction_map(), stage.b_tensor, b_format, n_ext, env)?;
    let b_reader = QuantizedRowReader::new(
        b,
        stage.b_tensor,
        b_format,
        b_physical_n_ext,
        k_ext,
        node.contraction_map(),
        env,
    )?;

    let tid = b.tid_x();
    let zero_u = b.const_u32(0);
    let (raw_cta_m, raw_cta_n) = decode_mma_cta_mn(b, n_ext, eff_tile_n, env);
    let (cta_m, cta_n) = apply_cta_swizzle_mn(
        b,
        raw_cta_m,
        raw_cta_n,
        m_ext,
        n_ext,
        eff_tile_m,
        eff_tile_n,
        env,
    );
    let tile_m_origin = b.mul_u32(cta_m, b.const_u32(eff_tile_m));
    let tile_n_origin = b.mul_u32(cta_n, b.const_u32(eff_tile_n));

    let (warps_m, warps_n) = match pipeline.warp_split {
        WarpRoleSplit::Uniform { warps_m, warps_n } => (warps_m.max(1), warps_n.max(1)),
        WarpRoleSplit::ProducerConsumer {
            warps_m, warps_n, ..
        } => (warps_m.max(1), warps_n.max(1)),
    };
    let warp_id = match spec.scope {
        MatrixAtomScope::Threadgroup { .. } => zero_u,
        _ => b.subgroup_id(),
    };
    let (warp_m, warp_n) = if warps_m == 1 {
        (zero_u, warp_id)
    } else if warps_n == 1 {
        (warp_id, zero_u)
    } else if warps_n.is_power_of_two() {
        (
            b.shr_u32(warp_id, b.const_u32(warps_n.trailing_zeros())),
            b.and_u32(warp_id, b.const_u32(warps_n - 1)),
        )
    } else {
        let wn_u = b.const_u32(warps_n);
        (
            b.cvt_u64_to_u32(b.div_u64(
                b.cvt_u32_to_u64(warp_id),
                b.const_u64(u64::from(warps_n)),
            )),
            b.rem_u32(warp_id, wn_u),
        )
    };

    let m_passes = m_slices.div_ceil(warps_m).max(1);
    let n_passes = n_slices.div_ceil(warps_n).max(1);
    let warp_m_slice = |b: &B, mp: u32| -> B::U32 {
        let base = mp * warps_m;
        if warps_m == 1 {
            b.const_u32(base)
        } else if base == 0 {
            warp_m
        } else {
            b.add_u32(warp_m, b.const_u32(base))
        }
    };
    let warp_n_slice = |b: &B, np: u32| -> B::U32 {
        let base = np * warps_n;
        if warps_n == 1 {
            b.const_u32(base)
        } else if base == 0 {
            warp_n
        } else {
            b.add_u32(warp_n, b.const_u32(base))
        }
    };

    // Obey the schedule's single-authority `stage_count` and `LaunchLocalSmemLayout`
    // budget (including any fused epilogue SMEM): codegen never invents extra
    // stages out of epilogue bytes.
    let a_stage_bytes = eff_tile_m * a_row_stride_bytes;
    let b_stage_bytes = eff_tile_n * b_row_stride_bytes;
    if (!a_direct && a_stage_bytes % 16 != 0) || b_stage_bytes % 16 != 0 {
        return Err(format!(
            "emit_dequant_to_smem_pipeline requires 16-byte aligned SMEM stage sizes (a_stage_bytes={a_stage_bytes}, b_stage_bytes={b_stage_bytes})"
        ));
    }
    let smem_stages = match pipeline.stage_count {
        1 => 1u32,
        2 => 2u32,
        other => {
            return Err(format!(
                "emit_dequant_to_smem_pipeline requires schedule stage_count in 1..=2, got {other}"
            ));
        }
    };
    let required_stage_bytes = if a_direct {
        b_stage_bytes.saturating_mul(smem_stages)
    } else {
        a_stage_bytes
            .saturating_add(b_stage_bytes)
            .saturating_mul(smem_stages)
    };
    let epilogue_slot =
        pipeline_smem_slot(&pipeline.smem_layout, SMEM_SLOT_PIPELINE_EPILOGUE_STAGE);
    let epilogue_bytes = epilogue_slot.map_or(0, |s| s.byte_len);
    let required_total_bytes = required_stage_bytes
        .saturating_add(epilogue_bytes)
        .saturating_add(sg_stage_bytes);
    if required_total_bytes > pipeline.smem_layout.total_smem_bytes {
        return Err(format!(
            "emit_dequant_to_smem_pipeline SMEM budget mismatch: {smem_stages} stage(s) ({required_stage_bytes} B) + epilogue ({epilogue_bytes} B) + sg_stage ({sg_stage_bytes} B) = {required_total_bytes} B exceeds schedule smem_layout.total_smem_bytes ({} B)",
            pipeline.smem_layout.total_smem_bytes
        ));
    }
    if epilogue_bytes > 0 {
        let epilogue_off = epilogue_slot.map(|s| s.byte_offset).ok_or_else(|| {
            "emit_dequant_to_smem_pipeline missing smem_layout 'epilogue_stage' slot for non-zero epilogue_stage_bytes".to_string()
        })?;
        if epilogue_off < required_stage_bytes {
            return Err(format!(
                "emit_dequant_to_smem_pipeline SMEM overlap: epilogue_stage offset ({epilogue_off}) < stage bytes ({required_stage_bytes})"
            ));
        }
    }
    let double_buf = smem_stages == 2;
    let mut stage_specs: Vec<(&str, u32, u32)> = Vec::with_capacity(3);
    if !a_direct {
        stage_specs.push((SMEM_SLOT_PIPELINE_A_CODE, 16, a_stage_bytes * smem_stages));
    }
    stage_specs.push((SMEM_SLOT_PIPELINE_B_CODE, 16, b_stage_bytes * smem_stages));
    if sg_stage_bytes > 0 {
        stage_specs.push((SMEM_SLOT_PIPELINE_SG_STAGE, 16, sg_stage_bytes));
    }
    let stage_addrs = solve_cta_smem_slots(
        b,
        env,
        "contract_pipeline_dequant_stage",
        &stage_specs,
    )?;
    let (smem_a_opt, smem_b, next_idx) = if a_direct {
        (None, stage_addrs[0], 1usize)
    } else {
        (Some(stage_addrs[0]), stage_addrs[1], 2usize)
    };
    let sg_stage_base = if sg_stage_bytes > 0 {
        let base = stage_addrs[next_idx];
        b.bind_mma_subgroup_stage(base, sg_stage_bytes)?;
        Some(base)
    } else {
        None
    };
    let a_direct_force_scratch = a_direct && is_explicit_8x8_atom && a_system_coherent;
    let a_direct_tail_scratch = if a_direct && is_explicit_8x8_atom && (!exact_mma_m || a_system_coherent) {
        sg_stage_base
    } else {
        None
    };

    let mut accs = Vec::with_capacity((m_passes * n_passes) as usize);
    for _ in 0..(m_passes * n_passes) {
        accs.push(b.mma_zero(spec)?);
    }

    let mut a_row_bases = Vec::with_capacity(m_passes as usize);
    let mut a_rem_ms = Vec::with_capacity(m_passes as usize);
    let mut a_in_bounds = Vec::with_capacity(m_passes as usize);
    let mut a_slice_in_bounds = Vec::with_capacity(m_passes as usize);
    let mut a_smem_row_offs = Vec::with_capacity(m_passes as usize);
    for mp in 0..m_passes {
        let ms = warp_m_slice(b, mp);
        let row_start = b.add_u32(tile_m_origin, b.mul_u32(ms, b.const_u32(mma_m)));
        let in_m_slice = if (mp + 1) * warps_m <= m_slices {
            None
        } else {
            Some(b.cmp_u32(SimtCmp::Lt, ms, b.const_u32(m_slices)))
        };
        let in_m_global = if exact_m && in_m_slice.is_none() {
            None
        } else {
            Some(b.cmp_u32(SimtCmp::Lt, row_start, global_m))
        };
        let in_m = match (in_m_slice, in_m_global) {
            (Some(ps), Some(pg)) => Some(b.and_pred(ps, pg)),
            (Some(ps), None) => Some(ps),
            (None, Some(pg)) => Some(pg),
            (None, None) => None,
        };
        let safe_row = match in_m {
            Some(p) => b.selp_u32(row_start, zero_u, p),
            None => row_start,
        };
        let rem_m = match in_m {
            Some(p) => {
                let diff = b.sub_u32(global_m, safe_row);
                b.selp_u32(diff, zero_u, p)
            }
            None => b.const_u32(mma_m),
        };
        let safe_ms = match in_m_slice {
            Some(p) => b.selp_u32(ms, zero_u, p),
            None => ms,
        };
        let row_delta = mul_simt64(b, SimtVal64::U32(safe_row), a_row_stride_bytes64)?;
        let row_base = b.add_base_u64(a_base, row_delta.into_u64(b));
        a_row_bases.push(row_base);
        a_rem_ms.push(rem_m);
        a_in_bounds.push(in_m);
        a_slice_in_bounds.push(in_m_slice);
        a_smem_row_offs.push(b.mul_u32(safe_ms, b.const_u32(mma_m * a_row_stride_bytes)));
    }

    let mut b_rem_ns = Vec::with_capacity(n_passes as usize);
    let mut b_in_bounds = Vec::with_capacity(n_passes as usize);
    let mut b_slice_in_bounds = Vec::with_capacity(n_passes as usize);
    let mut b_smem_row_offs = Vec::with_capacity(n_passes as usize);
    for np in 0..n_passes {
        let ns = warp_n_slice(b, np);
        let col_start = b.add_u32(tile_n_origin, b.mul_u32(ns, b.const_u32(mma_n)));
        let in_n_slice = if (np + 1) * warps_n <= n_slices {
            None
        } else {
            Some(b.cmp_u32(SimtCmp::Lt, ns, b.const_u32(n_slices)))
        };
        let in_n_global = if exact_n && in_n_slice.is_none() {
            None
        } else {
            Some(b.cmp_u32(SimtCmp::Lt, col_start, global_n))
        };
        let in_n = match (in_n_slice, in_n_global) {
            (Some(ps), Some(pg)) => Some(b.and_pred(ps, pg)),
            (Some(ps), None) => Some(ps),
            (None, Some(pg)) => Some(pg),
            (None, None) => None,
        };
        let safe_col = match in_n {
            Some(p) => b.selp_u32(col_start, zero_u, p),
            None => col_start,
        };
        let rem_n = match in_n {
            Some(p) => {
                let diff = b.sub_u32(global_n, safe_col);
                b.selp_u32(diff, zero_u, p)
            }
            None => b.const_u32(mma_n),
        };
        let safe_ns = match in_n_slice {
            Some(p) => b.selp_u32(ns, zero_u, p),
            None => ns,
        };
        b_rem_ns.push(rem_n);
        b_in_bounds.push(in_n);
        b_slice_in_bounds.push(in_n_slice);
        b_smem_row_offs.push(b.mul_u32(safe_ns, b.const_u32(mma_n * b_row_stride_bytes)));
    }

    // Hoist `(mp, np)` bounds predicate out of `k_tiles x ks`.
    // When both `A` and `B` are staged in zero-padded SMEM (`!a_direct`), out-of-bounds
    // global rows/cols are already zeroed in SMEM and masked in the epilogue, so only
    // warp-slice bounds (`in_m_slice`, `in_n_slice`) are needed inside the MMA loop.
    // When `a_direct` reads `A` directly from global memory, retain `a_in_bounds`.
    let mut mn_guards = Vec::with_capacity((m_passes * n_passes) as usize);
    for mp in 0..m_passes {
        let a_guard = if a_direct {
            a_in_bounds[mp as usize]
        } else {
            a_slice_in_bounds[mp as usize]
        };
        for np in 0..n_passes {
            let b_guard = b_slice_in_bounds[np as usize];
            mn_guards.push(match (a_guard, b_guard) {
                (Some(pm), Some(pn)) => Some(b.and_pred(pm, pn)),
                (Some(pm), None) => Some(pm),
                (None, Some(pn)) => Some(pn),
                (None, None) => None,
            });
        }
    }

    let k_tiles = ceil_div_const_u32(b, k_ext, eff_tile_k);
    let step_u = b.const_u32(eff_tile_k);
    let mma_k_u = b.const_u32(mma_k);

    let a_row_tile_bytes = eff_tile_k * a_elem_bytes;
    let a_use_cp_async = !a_direct
        && matches!(pipeline.a_load, TileAsyncLoadKind::CpAsync16 { .. })
        && a_dtype_matches_mma
        && !a_system_coherent
        && a_row_tile_bytes >= 16
        && a_row_tile_bytes % 16 == 0
        && a_row_stride_bytes % 16 == 0
        && tensor_base_aligned_16b(env, stage.a_tensor);
    let cta_a_base_opt = if a_use_cp_async {
        let cta_row_delta = mul_simt64(b, SimtVal64::U32(tile_m_origin), a_row_stride_bytes64)?;
        Some(b.add_base_u64(a_base, cta_row_delta.into_u64(b)))
    } else {
        None
    };
    let a_cp_async_runtime_pred = if a_use_cp_async {
        let static_16b = !a_is_pitched
            && k_ext
                .static_val
                .is_some_and(|k| (k * a_elem_bytes) % 16 == 0);
        if static_16b {
            None
        } else {
            let stride_lo = b.cvt_u64_to_u32(a_row_stride_bytes64.into_u64(b));
            let k_bytes_lo = b.mul_u32(global_k, b.const_u32(a_elem_bytes));
            Some(b.cmp_u32(
                SimtCmp::Eq,
                b.and_u32(b.or_u32(stride_lo, k_bytes_lo), b.const_u32(15)),
                zero_u,
            ))
        }
    } else {
        None
    };

    let emit_stage_tile =
        |b: &B, cur_smem_a: Option<B::U32>, cur_smem_b: B::U32, k_off: B::U32| -> Result<(), String> {
            if let Some(sa) = cur_smem_a {
                let emit_a_fallback = |b: &B| -> Result<(), String> {
                    stage_dense_a_tile_to_smem_fp(
                        b,
                        a_base,
                        a_dtype,
                        a_row_stride_bytes64,
                        sa,
                        tile_m_origin,
                        k_off,
                        eff_tile_m,
                        eff_tile_k,
                        global_m,
                        global_k,
                        spec.a,
                        a_row_stride_bytes,
                        block_threads,
                        tid,
                    )
                };
                if let Some(cta_a_base) = cta_a_base_opt {
                    let emit_a_cp_async = |b: &B| -> Result<(), String> {
                        let k_byte_off64 = SimtVal64::U64(
                            b.mul_wide_u32(k_off, b.const_u32(a_elem_bytes)),
                        );
                        let live_k_bytes = if exact_k {
                            None
                        } else {
                            let rem_k = b.sub_u32(global_k, k_off);
                            let live_k = b.min_u32(rem_k, step_u);
                            Some(b.mul_u32(live_k, b.const_u32(a_elem_bytes)))
                        };
                        emit_tile_stage_copy_padded(
                            b,
                            tid,
                            block_threads,
                            cta_a_base,
                            tile_m_origin,
                            global_m,
                            exact_m,
                            eff_tile_m,
                            eff_tile_m,
                            a_row_tile_bytes,
                            1,
                            a_row_stride_bytes,
                            a_row_stride_bytes64,
                            sa,
                            k_byte_off64,
                            live_k_bytes,
                            RowAlign4::Aligned,
                            None,
                            TileStageCopyMode::CpAsync16,
                            None,
                        )
                    };
                    match a_cp_async_runtime_pred {
                        Some(pred) => b.if_else(pred, emit_a_cp_async, emit_a_fallback)?,
                        None => emit_a_cp_async(b)?,
                    }
                } else {
                    emit_a_fallback(b)?;
                }
            }
            b_reader.decode_tile_to_smem_fp(
                b,
                cur_smem_b,
                tile_n_origin,
                k_off,
                eff_tile_n,
                eff_tile_k,
                global_n,
                global_k,
                target_b_elem,
                b_row_stride_bytes,
                block_threads,
                tid,
            )?;
            if a_use_cp_async {
                b.cp_async_commit()?;
            }
            Ok(())
        };

    let emit_mma_tile = |b: &B,
                         cur_smem_a: Option<B::U32>,
                         cur_smem_b: B::U32,
                         k_off: B::U32|
     -> Result<(), String> {
        let hoist_frags = b.supports_native_ld_shared_u32x4()
            && !spec.is_block_scaled()
            && spec.m == 16
            && spec.n == 8
            && matches!(spec.k, 16 | 32 | 64)
            && b_row_stride_bytes >= 32
            && b_row_stride_bytes % 16 == 0
            && (cur_smem_a.is_none() || (a_row_stride_bytes >= 32 && a_row_stride_bytes % 16 == 0));
        if hoist_frags {
            let lane = b.subgroup_lane_id();
            let ldm_row = b.and_u32(lane, b.const_u32(15));
            let ldm_col = b.and_u32(lane, b.const_u32(16));
            let mut clamped_ms: Vec<B::U32> = Vec::with_capacity(m_passes as usize);
            for mp in 0..m_passes {
                let ms_raw = warp_m_slice(b, mp);
                let ms = match a_in_bounds[mp as usize] {
                    Some(p) => b.selp_u32(ms_raw, zero_u, p),
                    None => ms_raw,
                };
                clamped_ms.push(ms);
            }
            let mut clamped_ns: Vec<B::U32> = Vec::with_capacity(n_passes as usize);
            for np in 0..n_passes {
                let ns_raw = warp_n_slice(b, np);
                let ns = match b_in_bounds[np as usize] {
                    Some(p) => b.selp_u32(ns_raw, zero_u, p),
                    None => ns_raw,
                };
                clamped_ns.push(ns);
            }
            for ks in 0..k_substeps {
                let k_sub_elems = ks * mma_k;
                let k_cur = if ks == 0 {
                    k_off
                } else {
                    b.add_u32(k_off, b.const_u32(k_sub_elems))
                };
                let k_sub_in_bounds = if a_direct && !exact_k && ks > 0 {
                    Some(b.cmp_u32(SimtCmp::Lt, k_cur, global_k))
                } else {
                    None
                };
                let a_k_bytes = b.mul_wide_u32(k_cur, b.const_u32(a_elem_bytes));
                let a_sub_off = k_sub_elems * a_elem_bytes;
                let b_sub_off = k_sub_elems * b_elem_bytes;
                let b_ops = load_b_smem_frags_ldmatrix(
                    b,
                    target_b_elem,
                    cur_smem_b,
                    b_row_stride_bytes,
                    b_sub_off,
                    &clamped_ns,
                    n_slices == 1,
                    mma_n,
                    lane,
                    None,
                )?;
                for mp in 0..m_passes {
                    let a_op = if let Some(sa) = cur_smem_a {
                        load_a_smem_frag_ldmatrix(
                            b,
                            spec.a,
                            sa,
                            a_row_stride_bytes,
                            a_sub_off,
                            clamped_ms[mp as usize],
                            m_slices == 1,
                            mma_m,
                            ldm_row,
                            ldm_col,
                            None,
                        )?
                    } else {
                        MmaOperand::DeviceTensorTile {
                            base: a_row_bases[mp as usize],
                            byte_offset: a_k_bytes,
                            rows: a_rem_ms[mp as usize],
                            cols: mma_k_u,
                            row_stride_elems: a_row_stride_elems,
                            transpose: false,
                            elem_dtype: spec.a,
                            access_mode: a_access_mode,
                        }
                    };
                    for np in 0..n_passes {
                        let b_op = &b_ops[np as usize];
                        let idx = (mp * n_passes + np) as usize;
                        let emit_one = |b: &B| -> Result<(), String> {
                            let _ = b.mma_step(spec, &a_op, b_op, accs[idx].clone(), None)?;
                            Ok(())
                        };
                        let guard = match (mn_guards[idx], k_sub_in_bounds) {
                            (Some(g), Some(pk)) => Some(b.and_pred(g, pk)),
                            (Some(g), None) => Some(g),
                            (None, Some(pk)) => Some(pk),
                            (None, None) => None,
                        };
                        if let Some(pred) = guard {
                            b.if_else(pred, emit_one, |_| Ok(()))?;
                        } else {
                            emit_one(b)?;
                        }
                    }
                }
            }
            return Ok(());
        }
        for ks in 0..k_substeps {
            let k_sub_elems = ks * mma_k;
            let k_cur = if ks == 0 {
                k_off
            } else {
                b.add_u32(k_off, b.const_u32(k_sub_elems))
            };
            let k_sub_in_bounds = if a_direct && !exact_k && ks > 0 {
                Some(b.cmp_u32(SimtCmp::Lt, k_cur, global_k))
            } else {
                None
            };
            let a_k_bytes = b.mul_wide_u32(k_cur, b.const_u32(a_elem_bytes));
            let a_sub_off = k_sub_elems * a_elem_bytes;
            let b_sub_off = k_sub_elems * b_elem_bytes;

            // Hoist B tile loads once per `(ks, np)` across all `m_passes` so backends
            // with register-resident matrix fragments (e.g. Metal `simdgroup_load`)
            // load each B sub-tile once instead of `m_passes` times.
            let mut b_ops: Vec<MmaOperand<B>> = Vec::with_capacity(n_passes as usize);
            for np in 0..n_passes {
                let b_row_base = b.add_u32(cur_smem_b, b_smem_row_offs[np as usize]);
                let b_off = if b_sub_off == 0 {
                    b_row_base
                } else {
                    b.add_u32(b_row_base, b.const_u32(b_sub_off))
                };
                let b_smem_op = MmaOperand::SmemTile {
                    offset: b_off,
                    row_stride_bytes: b_row_stride_bytes,
                    transpose: true,
                    elem_dtype: target_b_elem,
                };
                let b_op = if m_passes > 1 {
                    match b.mma_load_tile(spec, MmaFragRole::B, &b_smem_op)? {
                        Some(frag) => MmaOperand::OpaqueFragment(frag),
                        None => b_smem_op,
                    }
                } else {
                    b_smem_op
                };
                b_ops.push(b_op);
            }

            for mp in 0..m_passes {
                if let Some(sa) = cur_smem_a {
                    let row_base = b.add_u32(sa, a_smem_row_offs[mp as usize]);
                    let a_off = if a_sub_off == 0 {
                        row_base
                    } else {
                        b.add_u32(row_base, b.const_u32(a_sub_off))
                    };
                    let raw_a_op = MmaOperand::SmemTile {
                        offset: a_off,
                        row_stride_bytes: a_row_stride_bytes,
                        transpose: false,
                        elem_dtype: spec.a,
                    };
                    let a_op = if n_passes > 1 {
                        match b.mma_load_tile(spec, MmaFragRole::A, &raw_a_op)? {
                            Some(frag) => MmaOperand::OpaqueFragment(frag),
                            None => raw_a_op,
                        }
                    } else {
                        raw_a_op
                    };
                    for np in 0..n_passes {
                        let b_op = &b_ops[np as usize];
                        let idx = (mp * n_passes + np) as usize;
                        let emit_one = |b: &B| -> Result<(), String> {
                            let _ = b.mma_step(spec, &a_op, b_op, accs[idx].clone(), None)?;
                            Ok(())
                        };
                        let guard = match (mn_guards[idx], k_sub_in_bounds) {
                            (Some(g), Some(pk)) => Some(b.and_pred(g, pk)),
                            (Some(g), None) => Some(g),
                            (None, Some(pk)) => Some(pk),
                            (None, None) => None,
                        };
                        if let Some(pred) = guard {
                            b.if_else(pred, emit_one, |_| Ok(()))?;
                        } else {
                            emit_one(b)?;
                        }
                    }
                } else {
                    // DirectDeviceTensor A path: hoist the subgroup-uniform `(mp, k)`
                    // guard outside the `np` loop so `mma_load_tile` loads A ONCE across
                    // all `n_passes`. On non-NAX `ExplicitLaneMap` 8x8 atoms with dynamic
                    // or unaligned `M`, guard any partial tail slice (`rem_m < 8`) via
                    // per-warp SMEM scratch (reusing idle `sg_stage` before the epilogue)
                    // so `simdgroup_load` NEVER reads past the end of global `A`.
                    let mp_k_guard = match (a_in_bounds[mp as usize], k_sub_in_bounds) {
                        (Some(pa), Some(pk)) => Some(b.and_pred(pa, pk)),
                        (Some(pa), None) => Some(pa),
                        (None, Some(pk)) => Some(pk),
                        (None, None) => None,
                    };
                    let emit_mp_with_a_op =
                        |b: &B, raw_a_op: MmaOperand<B>| -> Result<(), String> {
                            let a_op = if n_passes > 1 {
                                match b.mma_load_tile(spec, MmaFragRole::A, &raw_a_op)? {
                                    Some(frag) => MmaOperand::OpaqueFragment(frag),
                                    None => raw_a_op,
                                }
                            } else {
                                raw_a_op
                            };
                            for np in 0..n_passes {
                                let b_op = &b_ops[np as usize];
                                let idx = (mp * n_passes + np) as usize;
                                let emit_one = |b: &B| -> Result<(), String> {
                                    let _ =
                                        b.mma_step(spec, &a_op, b_op, accs[idx].clone(), None)?;
                                    Ok(())
                                };
                                if let Some(pred) = b_slice_in_bounds[np as usize] {
                                    b.if_else(pred, emit_one, |_| Ok(()))?;
                                } else {
                                    emit_one(b)?;
                                }
                            }
                            Ok(())
                        };
                    let emit_mp_direct = |b: &B| -> Result<(), String> {
                        let raw_a_op = MmaOperand::DeviceTensorTile {
                            base: a_row_bases[mp as usize],
                            byte_offset: a_k_bytes,
                            rows: a_rem_ms[mp as usize],
                            cols: mma_k_u,
                            row_stride_elems: a_row_stride_elems,
                            transpose: false,
                            elem_dtype: spec.a,
                            access_mode: a_access_mode,
                        };
                        emit_mp_with_a_op(b, raw_a_op)
                    };
                    let emit_mp_body = |b: &B| -> Result<(), String> {
                        if let Some(sg_base) = a_direct_tail_scratch {
                            let emit_mp_scratch = |b: &B| -> Result<(), String> {
                                let lane = b.subgroup_lane_id();
                                let r_local = b.shr_u32(lane, b.const_u32(2));
                                let c_pair = b.and_u32(lane, b.const_u32(3));
                                let r_in =
                                    b.cmp_u32(SimtCmp::Lt, r_local, a_rem_ms[mp as usize]);
                                let row_off = mul_simt64(
                                    b,
                                    SimtVal64::U32(r_local),
                                    a_row_stride_bytes64,
                                )?;
                                let row_ptr = b.add_base_u64(
                                    a_row_bases[mp as usize],
                                    row_off.into_u64(b),
                                );
                                let warp_scratch = b.add_u32(
                                    sg_base,
                                    b.mul_u32(warp_id, b.const_u32(per_sg_a_tile_bytes)),
                                );
                                if a_elem_bytes == 2 {
                                    // Use element-width 2B loads (`ld_global_u16_zext`) so
                                    // +2B subviews never issue unaligned 4B global reads.
                                    let col_bytes = b.shl_u32(c_pair, b.const_u32(2));
                                    let elem_ptr = b.add_base_u64(
                                        row_ptr,
                                        b.add_base_u64(a_k_bytes, b.cvt_u32_to_u64(col_bytes)),
                                    );
                                    let val_cell = b.alloc_u32(zero_u);
                                    b.if_else(
                                        r_in,
                                        |b| {
                                            let lo = b.ld_global_u16_zext(elem_ptr, zero_u);
                                            let hi =
                                                b.ld_global_u16_zext(elem_ptr, b.const_u32(2));
                                            let packed =
                                                b.or_u32(lo, b.shl_u32(hi, b.const_u32(16)));
                                            b.assign_u32(val_cell, packed);
                                            Ok(())
                                        },
                                        |_| Ok(()),
                                    )?;
                                    let smem_off = b.add_u32(
                                        warp_scratch,
                                        b.add_u32(
                                            b.shl_u32(r_local, b.const_u32(4)),
                                            col_bytes,
                                        ),
                                    );
                                    b.st_shared_u32(smem_off, val_cell);
                                } else {
                                    let col_bytes = b.shl_u32(c_pair, b.const_u32(3));
                                    let elem_ptr = b.add_base_u64(
                                        row_ptr,
                                        b.add_base_u64(a_k_bytes, b.cvt_u32_to_u64(col_bytes)),
                                    );
                                    let v0_cell = b.alloc_u32(zero_u);
                                    let v1_cell = b.alloc_u32(zero_u);
                                    b.if_else(
                                        r_in,
                                        |b| {
                                            let v0 = b.ld_global_u32(elem_ptr, zero_u, false);
                                            let v1 = b.ld_global_u32(
                                                elem_ptr,
                                                b.const_u32(4),
                                                false,
                                            );
                                            b.assign_u32(v0_cell, v0);
                                            b.assign_u32(v1_cell, v1);
                                            Ok(())
                                        },
                                        |_| Ok(()),
                                    )?;
                                    let smem_off = b.add_u32(
                                        warp_scratch,
                                        b.add_u32(
                                            b.shl_u32(r_local, b.const_u32(5)),
                                            col_bytes,
                                        ),
                                    );
                                    b.st_shared_u32(smem_off, v0_cell);
                                    b.st_shared_u32(
                                        b.add_u32(smem_off, b.const_u32(4)),
                                        v1_cell,
                                    );
                                }
                                b.barrier_explicit(
                                    ExecScope::Subgroup,
                                    MemScope::Workgroup,
                                    MemOrder::AcqRel,
                                    MemDomain::Shared,
                                );
                                let smem_a_op = MmaOperand::SmemTile {
                                    offset: warp_scratch,
                                    row_stride_bytes: mma_k * a_elem_bytes,
                                    transpose: false,
                                    elem_dtype: spec.a,
                                };
                                emit_mp_with_a_op(b, smem_a_op)
                            };
                            if a_direct_force_scratch {
                                emit_mp_scratch(b)
                            } else {
                                let is_full_m = b.cmp_u32(
                                    SimtCmp::Ge,
                                    a_rem_ms[mp as usize],
                                    b.const_u32(mma_m),
                                );
                                b.if_else(is_full_m, emit_mp_direct, emit_mp_scratch)
                            }
                        } else {
                            emit_mp_direct(b)
                        }
                    };
                    if let Some(pred) = mp_k_guard {
                        b.if_else(pred, emit_mp_body, |_| Ok(()))?;
                    } else {
                        emit_mp_body(b)?;
                    }
                }
            }
        }
        Ok(())
    };

    if double_buf {
        let smem_a_1 = smem_a_opt.map(|sa| b.add_u32(sa, b.const_u32(a_stage_bytes)));
        let smem_b_1 = b.add_u32(smem_b, b.const_u32(b_stage_bytes));
        let has_tiles = b.cmp_u32(SimtCmp::Gt, k_tiles, zero_u);
        b.if_else(
            has_tiles,
            |b| {
                // Prologue: stage K-tile 0 into slot 0.
                emit_stage_tile(b, smem_a_opt, smem_b, zero_u)?;
                if a_use_cp_async {
                    b.cp_async_wait_group(0)?;
                }
                b.barrier_shared();

                // Main loop: 1 barrier per K-tile; overlap staging `tile_idx + 1` into the
                // idle slot with MMA on `tile_idx`.
                b.for_loop_u32(zero_u, k_tiles, b.const_u32(1), None, |b, tile_idx| {
                    let is_odd = b.cmp_u32(
                        SimtCmp::Ne,
                        b.and_u32(tile_idx, b.const_u32(1)),
                        zero_u,
                    );
                    let read_a = smem_a_opt.map(|sa0| b.selp_u32(smem_a_1.unwrap(), sa0, is_odd));
                    let read_b = b.selp_u32(smem_b_1, smem_b, is_odd);
                    let write_a = smem_a_opt.map(|sa0| b.selp_u32(sa0, smem_a_1.unwrap(), is_odd));
                    let write_b = b.selp_u32(smem_b, smem_b_1, is_odd);

                    let next_idx = b.add_u32(tile_idx, b.const_u32(1));
                    let has_next = b.cmp_u32(SimtCmp::Lt, next_idx, k_tiles);
                    b.if_else(
                        has_next,
                        |b| {
                            let next_k_off = b.mul_u32(next_idx, step_u);
                            emit_stage_tile(b, write_a, write_b, next_k_off)
                        },
                        |_| Ok(()),
                    )?;

                    let k_off = b.mul_u32(tile_idx, step_u);
                    emit_mma_tile(b, read_a, read_b, k_off)?;
                    if a_use_cp_async {
                        b.cp_async_wait_group(0)?;
                    }
                    b.barrier_shared();
                    Ok(())
                })
            },
            |_| Ok(()),
        )?;
    } else {
        b.for_loop_u32(zero_u, k_tiles, b.const_u32(1), None, |b, tile_idx| {
            let k_off = b.mul_u32(tile_idx, step_u);
            emit_stage_tile(b, smem_a_opt, smem_b, k_off)?;
            if a_use_cp_async {
                b.cp_async_wait_group(0)?;
            }
            b.barrier_shared();
            emit_mma_tile(b, smem_a_opt, smem_b, k_off)?;
            b.barrier_shared();
            Ok(())
        })?;
    }

    if let Some(storage) = env.state.borrow_mut().kernel_storage.as_mut() {
        storage.finish_staging(
            b, &[SMEM_SLOT_PIPELINE_A_CODE, SMEM_SLOT_PIPELINE_B_CODE],
            SMEM_SLOT_MMA_EPILOGUE_C, (1, 2), false,
        )?;
    }

    // Epilogue: predicated masked global store (or shared store for fused consumers).
    let ownership = pipeline.fragment_ownership();
    for out in &node.outputs {
        match out.residency {
            ValueResidency::Shared { smem_offset, .. } => {
                let out_smem = alloc_dedicated_mma_shared_out(
                    b,
                    env,
                    out.val,
                    smem_offset,
                    eff_tile_m,
                    eff_tile_n,
                    spec.acc,
                )?;
                emit_mma_store_shared_epilogue(
                    b,
                    spec,
                    ownership,
                    eff_tile_m,
                    eff_tile_n,
                    out_smem,
                    &accs,
                    &warp_m_slice,
                    &warp_n_slice,
                    true,
                )?;
                env.insert_coupled_mma_tile(
                    out.val,
                    out_smem,
                    eff_tile_m,
                    eff_tile_n,
                    spec.acc,
                );
            }
            ValueResidency::Global(tid_out) => {
                if let Some(body) = ordered_output_body(node, pipeline)? {
                    emit_mma_output_body(
                        b, node, env, spec, ownership, eff_tile_m, eff_tile_n, pipeline,
                        &accs, &warp_m_slice, &warp_n_slice, tile_m_origin, tile_n_origin,
                        global_m, global_n, body, block_threads, None,
                    )?;
                    continue;
                }
                let out_dtype = env
                    .ctx
                    .abi
                    .tensor_dtypes
                    .get(&tid_out)
                    .copied()
                    .unwrap_or(DType::F32);
                let out_elem_bytes = env.ctx.elem_bytes(tid_out)?;
                let elem_bytes_u = b.const_u32(out_elem_bytes);
                let (out_base, global_row_stride_bytes64) = resolve_mma_output_base_and_row_stride(
                    b,
                    node,
                    tid_out,
                    n_ext,
                    out_elem_bytes,
                    env,
                    "emit_dequant_to_smem_pipeline",
                )?;
                if !mma_direct_store_matches_out_dtype(spec.acc, out_dtype) {
                    if mma_converting_store_supported(spec.acc, out_dtype) {
                        let lane = b.subgroup_lane_id();
                        emit_mma_converting_global_store(
                            b,
                            env,
                            spec,
                            out_dtype,
                            &accs,
                            ownership,
                            warp_m,
                            warp_n,
                            lane,
                            sg.size(),
                            &warp_m_slice,
                            &warp_n_slice,
                            tile_m_origin,
                            tile_n_origin,
                            global_m,
                            global_n,
                            out_base,
                            global_row_stride_bytes64,
                        )?;
                        continue;
                    }
                    return Err(format!(
                        "emit_dequant_to_smem_pipeline: unsupported accumulator {:?} -> output dtype {:?}",
                        spec.acc, out_dtype
                    ));
                }
                let global_row_stride_bytes = global_row_stride_bytes64.into_u64(b);
                for mp in 0..m_passes {
                    let ms = warp_m_slice(b, mp);
                    let warp_m_origin =
                        b.add_u32(tile_m_origin, b.mul_u32(ms, b.const_u32(mma_m)));
                    let warp_valid_m = a_rem_ms[mp as usize];
                    let safe_m = match a_in_bounds[mp as usize] {
                        Some(p) => b.selp_u32(warp_m_origin, zero_u, p),
                        None => warp_m_origin,
                    };
                    let row_byte_delta =
                        mul_simt64(b, SimtVal64::U32(safe_m), global_row_stride_bytes64)?;
                    let c_row_base = b.add_base_u64(out_base, row_byte_delta.into_u64(b));
                    for np in 0..n_passes {
                        let ns = warp_n_slice(b, np);
                        let warp_n_origin =
                            b.add_u32(tile_n_origin, b.mul_u32(ns, b.const_u32(mma_n)));
                        let warp_valid_n = b_rem_ns[np as usize];
                        let idx = (mp * n_passes + np) as usize;
                        let emit_store = |b: &B| -> Result<(), String> {
                            let c_warp_base = b.add_base_u64(
                                c_row_base,
                                b.mul_wide_u32(warp_n_origin, elem_bytes_u),
                            );
                            b.mma_store_global_masked(
                                spec,
                                &accs[idx],
                                c_warp_base,
                                zero_u,
                                global_row_stride_bytes,
                                warp_valid_m,
                                warp_valid_n,
                            )
                        };
                        let guard = match (a_in_bounds[mp as usize], b_in_bounds[np as usize]) {
                            (Some(pm), Some(pn)) => Some(b.and_pred(pm, pn)),
                            (Some(pm), None) => Some(pm),
                            (None, Some(pn)) => Some(pn),
                            (None, None) => None,
                        };
                        if let Some(pred) = guard {
                            b.if_else(pred, emit_store, |_| Ok(()))?;
                        } else {
                            emit_store(b)?;
                        }
                    }
                }
            }
            ValueResidency::Register => {
                return Err(format!(
                    "emit_dequant_to_smem_pipeline: cannot emit unstaged ValueResidency::Register output edge {:?} (must be staged to Shared or Global)",
                    out.val
                ));
            }
        }
    }
    Ok(())
}

/// Cooperatively decode one K-group (`group_elems` elements, `16` or `32`) of any
/// exact-signed-i8 quantized weight format (`Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q4_0`,
/// `NVFP4`, `MXFP4` — both `External`/`Packed` and `PackedRows` such as `q8g32s@rows16`)
/// into `[eff_tile_n, eff_tile_k]` signed `i8` SMEM + per-row `eff_scale_b`
/// (`scale_b / code_multiplier`) + optional asymmetric `bias_b` (`has_min_bias`).
///
/// When `eff_tile_k > group_elems` (e.g. `group_elems = 16` on `K = 32` MMA), bytes
/// `[group_elems..eff_tile_k)` are zero-padded in SMEM so the K=32 MMA computes the
/// exact `group_elems`-element dot product.
#[allow(clippy::too_many_arguments)]
fn decode_quantized_tile_to_smem_s8<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    b_tensor: TensorId,
    b_format: &OperandFormat,
    n_ext: ResolvedExtent<B>,
    k_ext: ResolvedExtent<B>,
    env: &LowerEnv<'_, B>,
    smem_b_base: B::U32,
    smem_b_scale_base: B::U32,
    tile_n_origin: B::U32,
    k_origin: B::U32,
    eff_tile_n: u32,
    eff_tile_k: u32,
    group_elems: u32,
    code_multiplier: u8,
    has_min_bias: bool,
    global_n: B::U32,
    global_k: B::U32,
    padded_row_stride_bytes: u32,
    block_threads: u32,
    tid: B::U32,
) -> Result<(), String> {
    let planes = b_format.planes().ok_or_else(|| {
        format!(
            "QuantizedInt8GroupFold requires BlockPlaneLayout for '{}'",
            b_format.name()
        )
    })?;
    if !group_elems.is_multiple_of(4) || eff_tile_k < group_elems || !eff_tile_k.is_multiple_of(4) {
        return Err(format!(
            "QuantizedInt8GroupFold invalid (group_elems={group_elems}, eff_tile_k={eff_tile_k}) for '{}'",
            b_format.name()
        ));
    }
    let b_physical_n_ext = resolve_b_physical_n_ext(b, node.contraction_map(), b_tensor, b_format, n_ext, env)?;
    let reader = QuantizedRowReader::new(
        b,
        b_tensor,
        b_format,
        b_physical_n_ext,
        k_ext,
        node.contraction_map(),
        env,
    )?;
    let base = env.buf_base(b, b_tensor)?;
    let plan = b_format.physical_address_plan()?;
    let view = BoundPhysicalView::new(plan, BoundViewOrigin::Contiguous { byte_offset: 0 })?;
    let exact_k_group = k_ext.static_val.is_some_and(|k| k.is_multiple_of(group_elems));

    let elems_per_block = b_format.elems_per_block().max(1);
    let num_sub = (elems_per_block / group_elems).max(1);
    let elems_shift = elems_per_block.trailing_zeros();
    let group_shift = group_elems.trailing_zeros();
    let zero_u = b.const_u32(0);
    let zero_f = b.const_f32(0.0);
    let inv_mult_f = if code_multiplier <= 1 {
        None
    } else {
        Some(b.const_f32(1.0 / f32::from(code_multiplier)))
    };
    let stride_u = b.const_u32(padded_row_stride_bytes);
    let blk = b.shr_u32(k_origin, b.const_u32(elems_shift));
    let sub = if num_sub == 1 {
        zero_u
    } else {
        b.and_u32(
            b.shr_u32(k_origin, b.const_u32(group_shift)),
            b.const_u32(num_sub - 1),
        )
    };
    let num_active_words = (group_elems / 4) as usize;
    let num_total_words = (eff_tile_k / 4) as usize;

    let mut r_base = 0u32;
    while r_base < eff_tile_n {
        let local_r = if r_base == 0 {
            tid
        } else {
            b.add_u32(tid, b.const_u32(r_base))
        };
        let emit_row = |b: &B| -> Result<(), String> {
            let global_r = b.add_u32(tile_n_origin, local_r);
            let in_r = b.cmp_u32(SimtCmp::Lt, global_r, global_n);
            let in_k = b.cmp_u32(SimtCmp::Lt, k_origin, global_k);
            let row_active = b.and_pred(in_r, in_k);
            let row_smem = b.add_u32(smem_b_base, b.mul_u32(local_r, stride_u));
            let scale_off = b.add_u32(smem_b_scale_base, b.shl_u32(local_r, b.const_u32(2)));
            let bias_off_opt = if has_min_bias {
                Some(b.add_u32(
                    smem_b_scale_base,
                    b.shl_u32(b.add_u32(b.const_u32(eff_tile_n), local_r), b.const_u32(2)),
                ))
            } else {
                None
            };

            b.if_else(
                row_active,
                |b| {
                    let addr_env = reader.address_env(global_r)
                        .with_k_group(SimtVal64::U32(blk))
                        .with_col_k(SimtVal64::U32(k_origin));

                    let (parts, blk_base_opt, blk_off64_opt) = match b_format.kind() {
                        RepresentationKind::PackedRows(row_layout) => {
                            let parts =
                                decode_scale_parts(b, planes.scale_layout, sub, |pkt_off| {
                                    let (rp_idx, in_share) =
                                        resolve_packed_rows_packet_offset(row_layout, pkt_off)?;
                                    let addr = view.resolve_tile_and_lane(
                                        AddrExpr64::param(AddrParam::Batch),
                                        AddrExpr64::param(AddrParam::Row),
                                        AddrExpr64::param(AddrParam::KGroup),
                                        rp_idx,
                                    )?;
                                    let off_expr = addr
                                        .byte_offset
                                        .add(AddrExpr64::Const(u64::from(in_share)))
                                        .simplify();
                                    let off64 = eval_addr_expr64(b, &off_expr, &addr_env)?;
                                    Ok(rebase_global_u64(b, base, off64))
                                })?;
                            (parts, None, None)
                        }
                        RepresentationKind::External(_) | RepresentationKind::Packed(_) => {
                            let blk_addr = view.resolve_tile_and_lane(
                                AddrExpr64::param(AddrParam::Batch),
                                AddrExpr64::param(AddrParam::Row),
                                AddrExpr64::param(AddrParam::KGroup),
                                0,
                            )?;
                            let blk_off64 =
                                eval_addr_expr64(b, &blk_addr.byte_offset, &addr_env)?;
                            let blk_base = b.add_base_u64(base, blk_off64.into_u64(b));
                            let parts =
                                decode_scale_parts(b, planes.scale_layout, sub, |pkt_off| {
                                    Ok((blk_base, b.const_u32(u32::from(pkt_off))))
                                })?;
                            (parts, Some(blk_base), Some(blk_off64))
                        }
                        RepresentationKind::Dense(_) => unreachable!(),
                    };

                    let eff_scale = match inv_mult_f {
                        Some(inv_m) => b.mul_f32(inv_m, parts.scale),
                        None => parts.scale,
                    };
                    b.st_shared_f32(scale_off, eff_scale);
                    if let Some(bias_off) = bias_off_opt {
                        b.st_shared_f32(bias_off, parts.bias.unwrap_or(zero_f));
                    }

                    // Fast path: identity contiguous `SignedI8` 8-bit codes (`Q8_0`, `q8g32s@rows16`)
                    // — direct `u32` word loads with zero dequant math!
                    let direct_i8_words: Option<Vec<B::U32>> = if planes.code_semantics
                        == CodeSemantics::SignedI8
                        && planes.low_bits_width == 8
                        && planes.high_bits_width == 0
                        && exact_k_group
                    {
                        match b_format.kind() {
                            RepresentationKind::External(_) | RepresentationKind::Packed(_)
                                if planes.nibble_order == NibbleOrder::Sequential =>
                            {
                                let blk_base = blk_base_opt.unwrap();
                                let elem_in_blk =
                                    b.and_u32(k_origin, b.const_u32(elems_per_block - 1));
                                let start_off = if planes.low_bits_offset == 0 {
                                    elem_in_blk
                                } else {
                                    b.add_u32(
                                        b.const_u32(u32::from(planes.low_bits_offset)),
                                        elem_in_blk,
                                    )
                                };
                                let rel_align = gcd_u32(
                                    gcd_u32(
                                        b_format.bytes_per_block(),
                                        u32::from(planes.low_bits_offset),
                                    ),
                                    group_elems,
                                );
                                let align = proven_tensor_load_align(env, b_tensor, rel_align);
                                if let Some(blk_off64) = blk_off64_opt.filter(|_| {
                                    align == 2
                                        && planes.low_bits_offset >= 2
                                        && tensor_base_align_proven(env, b_tensor) >= 4
                                }) {
                                    Some(load_code_words_u32_align2_branchless(
                                        b,
                                        base,
                                        blk_off64,
                                        start_off,
                                        num_active_words,
                                    )?)
                                } else {
                                    Some(load_code_words_u32(
                                        b,
                                        blk_base,
                                        start_off,
                                        num_active_words,
                                        align,
                                    ))
                                }
                            }
                            RepresentationKind::PackedRows(row_layout)
                                if row_layout.layout != Layout::Mma16 =>
                            {
                                row_layout
                                    .planes
                                    .iter()
                                    .enumerate()
                                    .find(|(_, p)| {
                                        matches!(
                                            p.content,
                                            RowPlaneContent::Codes { bits: 8, shift: 0 }
                                        )
                                    })
                                    .map(|(cp_idx, _)| -> Result<Vec<B::U32>, String> {
                                        let (addr, _) = view.resolve_code_element(
                                            AddrExpr64::Const(0),
                                            AddrExpr64::param(AddrParam::Row),
                                            AddrExpr64::param(AddrParam::ColK),
                                            cp_idx,
                                        )?;
                                        let off64 =
                                            eval_addr_expr64(b, &addr.byte_offset, &addr_env)?;
                                        let (c_base, c_off) = rebase_global_u64(b, base, off64);
                                        let align = proven_tensor_load_align(env, b_tensor, 4);
                                        Ok(load_code_words_u32(
                                            b,
                                            c_base,
                                            c_off,
                                            num_active_words,
                                            align,
                                        ))
                                    })
                                    .transpose()?
                            }
                            RepresentationKind::Dense(_)
                            | RepresentationKind::Packed(_)
                            | RepresentationKind::PackedRows(_)
                            | RepresentationKind::External(_) => None,
                        }
                    } else {
                        None
                    };

                    if let Some(words) = direct_i8_words {
                        for (w, word) in words.into_iter().enumerate() {
                            let off = if w == 0 {
                                row_smem
                            } else {
                                b.add_u32(row_smem, b.const_u32((w as u32) * 4))
                            };
                            b.st_shared_u32(off, word);
                        }
                    } else {
                        // Vectorized `QuantizedRowReader::load_chunk_raw_codes`-driven exact `i8`
                        // unpack covering `Q4_K`, `Q5_K`, `Q6_K`, `Q4_0`, `Q4_1`, `Q8_0` (odd K),
                        // `NVFP4`, `MXFP4`, and every `PackedRows` layout (`q4k@mma16`,
                        // `q6k@mma16`, `q8g32s@mma16`, `q4k@rows16`, etc.).
                        // Uses coalesced `v4.u32` / `v2.u32` / `u32` word loads (single owner in
                        // `operand_stream.rs`) and immediately packs + stores each `u32` (4x i8)
                        // word to SMEM so live register pressure stays compact.
                        let c_ff = b.const_u32(0xFF);
                        let decode_and_pack_elem = |b: &B,
                                                    k_delta: u32,
                                                    raw: B::U32|
                         -> Result<B::U32, String> {
                            let decoded = match planes.code_semantics {
                                // `load_chunk_raw_codes` already masks each code to `<= 8` bits.
                                CodeSemantics::SignedI8 | CodeSemantics::Unsigned => raw,
                                CodeSemantics::Offset(bias) => b.and_u32(
                                    b.sub_u32(raw, b.const_u32((bias as i32) as u32)),
                                    c_ff,
                                ),
                                CodeSemantics::FloatE2M1 => {
                                    decode_e2m1_nibble_to_exact_i8_x2(b, raw)
                                }
                                other => {
                                    return Err(format!(
                                        "QuantizedInt8GroupFold unsupported CodeSemantics {other:?} for '{}'",
                                        b_format.name()
                                    ))
                                }
                            };
                            Ok(if exact_k_group || k_delta == 0 {
                                decoded
                            } else {
                                let g_k = b.add_u32(k_origin, b.const_u32(k_delta));
                                let in_elem_k = b.cmp_u32(SimtCmp::Lt, g_k, global_k);
                                b.selp_u32(decoded, zero_u, in_elem_k)
                            })
                        };
                        // `Layout::Mma16` (non-fp4) packs 32-element chunks into 4x `v2.u32` /
                        // `v4.u32` loads; other layouts already reach `v4.u32` / `v2.u32` at 16
                        // elements while bounding simultaneous live code registers to <= 16.
                        let preferred_chunk = if matches!(
                            b_format.kind(),
                            RepresentationKind::PackedRows(rl)
                                if rl.layout == Layout::Mma16 && !rl.fp4_mma
                        ) && group_elems == 32
                        {
                            32u32
                        } else {
                            group_elems.min(16)
                        };
                        let chunk_elems = if group_elems.is_multiple_of(preferred_chunk) {
                            preferred_chunk
                        } else {
                            group_elems
                        };
                        let c_8 = b.const_u32(8);
                        let c_16 = b.const_u32(16);
                        let c_24 = b.const_u32(24);
                        let mut chunk_off = 0u32;
                        while chunk_off < group_elems {
                            let chunk_k0 = if chunk_off == 0 {
                                k_origin
                            } else {
                                b.add_u32(k_origin, b.const_u32(chunk_off))
                            };
                            let raw_codes = reader.load_chunk_raw_codes(
                                b,
                                planes,
                                global_r,
                                blk,
                                chunk_k0,
                                chunk_elems,
                                blk_base_opt,
                            )?;
                            let chunk_words = (chunk_elems / 4) as usize;
                            for cw in 0..chunk_words {
                                let base_e = cw * 4;
                                let b0 = decode_and_pack_elem(
                                    b,
                                    chunk_off + base_e as u32,
                                    raw_codes[base_e],
                                )?;
                                let b1 = decode_and_pack_elem(
                                    b,
                                    chunk_off + (base_e + 1) as u32,
                                    raw_codes[base_e + 1],
                                )?;
                                let b2 = decode_and_pack_elem(
                                    b,
                                    chunk_off + (base_e + 2) as u32,
                                    raw_codes[base_e + 2],
                                )?;
                                let b3 = decode_and_pack_elem(
                                    b,
                                    chunk_off + (base_e + 3) as u32,
                                    raw_codes[base_e + 3],
                                )?;
                                let lo16 = b.or_u32(b0, b.shl_u32(b1, c_8));
                                let hi16 = b.or_u32(
                                    b.shl_u32(b2, c_16),
                                    b.shl_u32(b3, c_24),
                                );
                                let packed = b.or_u32(lo16, hi16);
                                let word_idx = (chunk_off / 4) + cw as u32;
                                let smem_off = if word_idx == 0 {
                                    row_smem
                                } else {
                                    b.add_u32(row_smem, b.const_u32(word_idx * 4))
                                };
                                b.st_shared_u32(smem_off, packed);
                            }
                            chunk_off += chunk_elems;
                        }
                    }
                    if num_active_words < num_total_words {
                        b.for_loop_u32(
                            b.const_u32(num_active_words as u32),
                            b.const_u32(num_total_words as u32),
                            b.const_u32(1),
                            None,
                            |b, w| {
                                let smem_off = b.add_u32(row_smem, b.shl_u32(w, b.const_u32(2)));
                                b.st_shared_u32(smem_off, zero_u);
                                Ok(())
                            },
                        )?;
                    }
                    Ok(())
                },
                |b| {
                    b.st_shared_f32(scale_off, zero_f);
                    if let Some(bias_off) = bias_off_opt {
                        b.st_shared_f32(bias_off, zero_f);
                    }
                    b.for_loop_u32(
                        zero_u,
                        b.const_u32(num_total_words as u32),
                        b.const_u32(1),
                        None,
                        |b, w| {
                            let smem_off = b.add_u32(row_smem, b.shl_u32(w, b.const_u32(2)));
                            b.st_shared_u32(smem_off, zero_u);
                            Ok(())
                        },
                    )
                },
            )?;
            Ok(())
        };
        if r_base + block_threads > eff_tile_n {
            let active = b.cmp_u32(SimtCmp::Lt, local_r, b.const_u32(eff_tile_n));
            b.if_else(active, emit_row, |_| Ok(()))?;
        } else {
            emit_row(b)?;
        }
        r_base += block_threads;
    }
    Ok(())
}

/// Universal exact-integer group-fold `S8 × S8 -> S32` MMA pipeline (DD 123):
/// - Dynamically quantizes each `group_elems` (`16` or `32`) activation row slice
///   `A[r, k..k+group_elems]` into signed `i8` + `scale_a` (+ exact `sum_a` when
///   `has_min_bias`) in SMEM.
/// - Decodes quantized weight `B[c, k..k+group_elems]` directly to signed `i8`
///   (identity for `Q8_0`/`q8g32s@rows16`, bit-unpack for `Q4_K`/`Q5_K`/`Q6_K`/`Q4_0`,
///   exact `2×E2M1` for `NVFP4`/`MXFP4`) + `scale_b / code_multiplier` (+ `bias_b`).
/// - Executes hardware `S8 × S8 -> S32` MMA across all 3 GPU backends:
///   - CUDA PTX (`16×8×32`) & Metal 4 NAX (`32×32×32`): in-register
///     `SimtBuilder::mma_fold_s32_to_f32` (`MmaFoldScales::PerRowColShared`) with
///     ZERO `s32_stage` SMEM and ZERO fold barriers!
///   - Vulkan SPIR-V (`16×16×16` / `16×16×32`): coordinate-safe
///     per-`(row, col)` `S32 -> F32` fold into `smem_f32_acc`.
pub(super) fn emit_quantized_int8_group_fold_pipeline<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    stage: &DoubleBufferedTileStage,
    pipeline: &TilePipelineSpec,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let spec = &pipeline.mma;
    if spec.a != MatrixElem::S8 || spec.b != MatrixElem::S8 || spec.acc != MatrixElem::S32 {
        return Err(format!(
            "emit_quantized_int8_group_fold_pipeline requires S8xS8->S32 MatrixAtomSpec, got {spec:?}"
        ));
    }
    // The selected activation view carries site-local admission. A generic
    // fast-math policy cannot turn other dense inputs into signed bytes.
    let [(a, a_recipe), (weight, b_recipe)] = node.contract_operands()?;
    if (*a, *weight) != (stage.a_tensor, stage.b_tensor) {
        return Err("pipeline tensor roles disagree with the scheduled contraction".into());
    }
    if env.ctx.policy.precision.is_exact()
        || a_recipe.view() != OperandView::QuantizeActivationI8
        || a_recipe.mma() != Some(spec)
    {
        return Err("i8 group fold requires an admitted dense activation recipe for its atom".into());
    }
    // Row-stride and rank-2 unit-inner-stride checks for `a_tensor` and global
    // `node.outputs` are enforced by `resolve_rank2_row_stride_bytes64` below
    // (supporting dynamic pitched `stride_params` just like `emit_dequant_to_smem_pipeline`),
    // while quantized `b_tensor` is guarded fail-closed in `decode_quantized_tile_to_smem_s8`
    // (paired with `BindRequirement::ContiguousLayout` from `seismic-schedule`).
    let (group_elems, code_multiplier, has_min_bias, s32_fold_in_registers, b_row_stride_bytes) =
        match pipeline.b_dequant {
            seismic_schedule::InlineDequantStage::QuantizedInt8GroupFold {
                group_elems,
                code_multiplier,
                has_min_bias,
                s32_fold_in_registers,
                padded_row_stride_bytes,
            } => (
                group_elems.max(4),
                code_multiplier.max(1),
                has_min_bias,
                s32_fold_in_registers,
                padded_row_stride_bytes.max(16),
            ),
            other => {
                return Err(format!(
                    "emit_quantized_int8_group_fold_pipeline requires QuantizedInt8GroupFold, got {other:?}"
                ))
            }
        };
    let max_s32_mag = u64::from(group_elems).saturating_mul(128 * 128);
    if max_s32_mag >= i32::MAX as u64 {
        return Err(format!(
            "emit_quantized_int8_group_fold_pipeline group_elems={group_elems} exceeds S32 non-saturation bound (max_mag={max_s32_mag})"
        ));
    }
    if !s32_fold_in_registers && matches!(spec.scope, MatrixAtomScope::Threadgroup { .. }) {
        return Err("threadgroup MMA requires collective register folding".into());
    }
    if !s32_fold_in_registers && max_s32_mag >= (1u64 << 22) {
        return Err(format!(
            "emit_quantized_int8_group_fold_pipeline group_elems={group_elems} exceeds exact i23->f32 decode bound (max_mag={max_s32_mag})"
        ));
    }

    let mma_m = spec.m.max(1);
    let mma_n = spec.n.max(1);
    let mma_k = spec.k.max(1);
    let (eff_tile_m, eff_tile_n, eff_tile_k) = verified_pipeline_tiles(
        stage,
        Some(pipeline),
        spec,
        "emit_quantized_int8_group_fold_pipeline",
    )?;
    let expected_tile_k = group_elems.max(mma_k).next_multiple_of(mma_k);
    if eff_tile_k != expected_tile_k {
        return Err(format!(
            "emit_quantized_int8_group_fold_pipeline requires tile_k == {expected_tile_k} (group_elems={group_elems}, mma.k={mma_k}), got {eff_tile_k}"
        ));
    }
    let k_substeps = (eff_tile_k / mma_k).max(1);
    let m_slices = eff_tile_m.div_ceil(mma_m);
    let n_slices = eff_tile_n.div_ceil(mma_n);
    let a_row_stride_bytes = seismic_schedule::bank_conflict_padded_stride(eff_tile_k);

    let b_format = b_recipe.format();
    let a_dtype = dense_activation_dtype(stage.a_tensor, a_recipe, env.ctx)?;
    let a_src_elem_bytes = match a_dtype {
        DType::F16 | DType::BF16 => 2u32,
        DType::F32 => 4u32,
        other => {
            return Err(format!(
                "emit_quantized_int8_group_fold_pipeline unsupported dense A dtype {other:?}"
            ))
        }
    };

    let (m_ext, n_ext, k_ext) =
        resolve_mma_extents(b, node, stage.a_tensor, stage.b_tensor, env)?;
    let global_m = m_ext.runtime;
    let global_n = n_ext.runtime;
    let global_k = k_ext.runtime;
    let exact_k_group = k_ext.static_val.is_some_and(|k| k.is_multiple_of(group_elems));

    let batched_rank3 = batched_rank3_layout(node);
    let is_batched_rank3 = batched_rank3.is_some();
    let a_is_batched_mg = batched_rank3.as_ref().is_some_and(|b3| b3.a_group_axis == 1);
    let a_is_batched_gn = batched_rank3.as_ref().is_some_and(|b3| b3.a_group_axis == 0);
    let raw_a_base = env.buf_base(b, stage.a_tensor)?;
    let a_base = if let Some(ref b3) = batched_rank3 {
        offset_batched_rank3_base(
            b,
            raw_a_base,
            stage.a_tensor,
            b3.a_group_axis,
            a_src_elem_bytes,
            None,
            None,
            env,
        )?
    } else {
        raw_a_base
    };
    let a_stride = resolve_rank2_row_stride_mode(
        b,
        stage.a_tensor,
        k_ext,
        a_src_elem_bytes,
        !is_batched_rank3,
        a_is_batched_mg,
        a_is_batched_gn,
        env,
        "emit_quantized_int8_group_fold_pipeline",
    )?;
    let (a_row_stride_bytes64, a_is_pitched, a_row_stride_align_bytes) =
        (a_stride.bytes64, a_stride.is_pitched, a_stride.align_bytes);

    let tid = b.tid_x();
    let zero_u = b.const_u32(0);
    let zero_f = b.const_f32(0.0);
    let (raw_cta_m, raw_cta_n) = decode_mma_cta_mn(b, n_ext, eff_tile_n, env);
    let (cta_m, cta_n) = apply_cta_swizzle_mn(
        b,
        raw_cta_m,
        raw_cta_n,
        m_ext,
        n_ext,
        eff_tile_m,
        eff_tile_n,
        env,
    );
    let tile_m_origin = b.mul_u32(cta_m, b.const_u32(eff_tile_m));
    let tile_n_origin = b.mul_u32(cta_n, b.const_u32(eff_tile_n));

    let (warps_m, warps_n) = match pipeline.warp_split {
        WarpRoleSplit::Uniform { warps_m, warps_n } => (warps_m.max(1), warps_n.max(1)),
        WarpRoleSplit::ProducerConsumer {
            warps_m, warps_n, ..
        } => (warps_m.max(1), warps_n.max(1)),
    };
    let sg = SubgroupGeom::from_builder(b);
    let block_threads = b.block_threads().unwrap_or(sg.size()).max(sg.size());
    let warp_id = match spec.scope {
        MatrixAtomScope::Threadgroup { .. } => zero_u,
        _ => b.subgroup_id(),
    };
    let lane = b.subgroup_lane_id();
    let (warp_m, warp_n) = if warps_m == 1 {
        (zero_u, warp_id)
    } else if warps_n == 1 {
        (warp_id, zero_u)
    } else if warps_n.is_power_of_two() {
        (
            b.shr_u32(warp_id, b.const_u32(warps_n.trailing_zeros())),
            b.and_u32(warp_id, b.const_u32(warps_n - 1)),
        )
    } else {
        let wn_u = b.const_u32(warps_n);
        (
            b.cvt_u64_to_u32(b.div_u64(
                b.cvt_u32_to_u64(warp_id),
                b.const_u64(u64::from(warps_n)),
            )),
            b.rem_u32(warp_id, wn_u),
        )
    };
    let m_passes = m_slices.div_ceil(warps_m).max(1);
    let n_passes = n_slices.div_ceil(warps_n).max(1);
    let warp_m_slice = |b: &B, mp: u32| -> B::U32 {
        let base = mp * warps_m;
        if warps_m == 1 {
            b.const_u32(base)
        } else if base == 0 {
            warp_m
        } else {
            b.add_u32(warp_m, b.const_u32(base))
        }
    };
    let warp_n_slice = |b: &B, np: u32| -> B::U32 {
        let base = np * warps_n;
        if warps_n == 1 {
            b.const_u32(base)
        } else if base == 0 {
            warp_n
        } else {
            b.add_u32(warp_n, b.const_u32(base))
        }
    };

    // Consume the schedule-computed `LaunchLocalSmemLayout` directly via ONE `PlannedSmemArena`.
    let layout = &pipeline.smem_layout;
    let stage_count = u32::from(pipeline.stage_count.max(1));
    let double_buf = stage_count >= 2;
    let scale_row_bytes = if has_min_bias { 8u32 } else { 4u32 };
    let req_a_bytes = eff_tile_m * a_row_stride_bytes;
    let req_b_bytes = eff_tile_n * b_row_stride_bytes;
    let req_a_scale_bytes = eff_tile_m * scale_row_bytes;
    let req_b_scale_bytes = eff_tile_n * scale_row_bytes;
    let per_warp_s32_bytes = mma_m * mma_n * 4;
    let active_wm = warps_m.min(m_slices).max(1);
    let active_wn = warps_n.min(n_slices).max(1);
    let active_s32_warps = active_wm * active_wn;
    let req_s32_bytes = if s32_fold_in_registers {
        0
    } else {
        active_s32_warps * per_warp_s32_bytes
    };
    let req_f32_acc_bytes = if s32_fold_in_registers {
        0
    } else {
        eff_tile_m * eff_tile_n * 4
    };
    let a_code_slot = pipeline_smem_slot(layout, SMEM_SLOT_PIPELINE_A_CODE).ok_or_else(|| {
        "emit_quantized_int8_group_fold_pipeline missing schedule smem_layout 'a_code' slot"
            .to_string()
    })?;
    let b_code_slot = pipeline_smem_slot(layout, SMEM_SLOT_PIPELINE_B_CODE).ok_or_else(|| {
        "emit_quantized_int8_group_fold_pipeline missing schedule smem_layout 'b_code' slot"
            .to_string()
    })?;
    let a_scale_slot = pipeline_smem_slot(layout, SMEM_SLOT_PIPELINE_A_SCALE).ok_or_else(|| {
        "emit_quantized_int8_group_fold_pipeline missing schedule smem_layout 'a_scale' slot"
            .to_string()
    })?;
    let b_scale_slot = pipeline_smem_slot(layout, SMEM_SLOT_PIPELINE_B_SCALE).ok_or_else(|| {
        "emit_quantized_int8_group_fold_pipeline missing schedule smem_layout 'b_scale' slot"
            .to_string()
    })?;
    let s32_stage_slot = pipeline_smem_slot(layout, SMEM_SLOT_PIPELINE_S32_STAGE);
    let epilogue_stage_slot = pipeline_smem_slot(layout, SMEM_SLOT_PIPELINE_EPILOGUE_STAGE);
    let sg_stage_slot = pipeline_smem_slot(layout, SMEM_SLOT_PIPELINE_SG_STAGE);
    let a_code_stage_bytes = a_code_slot.byte_len / stage_count;
    let b_code_stage_bytes = b_code_slot.byte_len / stage_count;
    if a_code_slot.byte_offset % 16 != 0
        || b_code_slot.byte_offset % 16 != 0
        || a_code_stage_bytes % 16 != 0
        || b_code_stage_bytes % 16 != 0
        || a_row_stride_bytes % 16 != 0
        || b_row_stride_bytes % 16 != 0
        || (k_substeps > 1 && mma_k % 16 != 0)
    {
        return Err(format!(
            "emit_quantized_int8_group_fold_pipeline requires 16-byte aligned SMEM offsets/strides (a_off={} a_stage={} a_stride={} b_off={} b_stage={} b_stride={} mma_k={})",
            a_code_slot.byte_offset,
            a_code_stage_bytes,
            a_row_stride_bytes,
            b_code_slot.byte_offset,
            b_code_stage_bytes,
            b_row_stride_bytes,
            mma_k,
        ));
    }
    let a_scale_stage_bytes = a_scale_slot.byte_len / stage_count;
    let b_scale_stage_bytes = b_scale_slot.byte_len / stage_count;
    let s32_stage_bytes = s32_stage_slot.map_or(0, |s| s.byte_len);
    let epilogue_stage_bytes = epilogue_stage_slot.map_or(0, |s| s.byte_len);
    if a_code_stage_bytes < req_a_bytes
        || b_code_stage_bytes < req_b_bytes
        || a_scale_stage_bytes < req_a_scale_bytes
        || b_scale_stage_bytes < req_b_scale_bytes
        || s32_stage_bytes < req_s32_bytes
        || epilogue_stage_bytes < req_f32_acc_bytes
        || a_code_slot
            .byte_offset
            .saturating_add(a_code_slot.byte_len)
            > layout.total_smem_bytes
        || b_code_slot
            .byte_offset
            .saturating_add(b_code_slot.byte_len)
            > layout.total_smem_bytes
        || a_scale_slot
            .byte_offset
            .saturating_add(a_scale_slot.byte_len)
            > layout.total_smem_bytes
        || b_scale_slot
            .byte_offset
            .saturating_add(b_scale_slot.byte_len)
            > layout.total_smem_bytes
    {
        return Err(format!(
            "emit_quantized_int8_group_fold_pipeline smem_layout under-allocated: total={} stages={} (need a={} b={} as={} bs={} s32={} f32={})",
            layout.total_smem_bytes,
            stage_count,
            req_a_bytes,
            req_b_bytes,
            req_a_scale_bytes,
            req_b_scale_bytes,
            req_s32_bytes,
            req_f32_acc_bytes,
        ));
    }
    // Enforce pairwise SMEM non-overlap across A-staging (including hoisted PreQuantizeActI8
    // loads), weight dequant B-staging, scales, and any live S32/F32 accumulator stages.
    {
        let mut live_regions: Vec<(&'static str, u32, u32)> = vec![
            (SMEM_SLOT_PIPELINE_A_CODE, a_code_slot.byte_offset, a_code_slot.byte_len),
            (SMEM_SLOT_PIPELINE_B_CODE, b_code_slot.byte_offset, b_code_slot.byte_len),
            (SMEM_SLOT_PIPELINE_A_SCALE, a_scale_slot.byte_offset, a_scale_slot.byte_len),
            (SMEM_SLOT_PIPELINE_B_SCALE, b_scale_slot.byte_offset, b_scale_slot.byte_len),
        ];
        if !s32_fold_in_registers {
            if let Some(s) = s32_stage_slot {
                if s.byte_len > 0 {
                    live_regions.push((SMEM_SLOT_PIPELINE_S32_STAGE, s.byte_offset, s.byte_len));
                }
            }
            if let Some(s) = epilogue_stage_slot {
                if s.byte_len > 0 {
                    live_regions.push((SMEM_SLOT_PIPELINE_EPILOGUE_STAGE, s.byte_offset, s.byte_len));
                }
            }
        }
        if let Some(s) = sg_stage_slot {
            if s.byte_len > 0 {
                live_regions.push((SMEM_SLOT_PIPELINE_SG_STAGE, s.byte_offset, s.byte_len));
            }
        }
        for i in 0..live_regions.len() {
            let (name_a, start_a, len_a) = live_regions[i];
            let end_a = start_a.saturating_add(len_a);
            if end_a > layout.total_smem_bytes {
                return Err(format!(
                    "emit_quantized_int8_group_fold_pipeline SMEM region {name_a} [{start_a}..{end_a}) exceeds total_smem_bytes ({})",
                    layout.total_smem_bytes
                ));
            }
            for &(name_b, start_b, len_b) in &live_regions[(i + 1)..] {
                let end_b = start_b.saturating_add(len_b);
                if start_a < end_b && start_b < end_a {
                    return Err(format!(
                        "emit_quantized_int8_group_fold_pipeline SMEM overlap between {name_a} [{start_a}..{end_a}) and {name_b} [{start_b}..{end_b})"
                    ));
                }
            }
        }
    }
    let mut smem_arena_obj = env.open_planned_smem_arena(b, layout, &[])?;
    let smem_a_0 = checkout_pipeline_arena_slot(&mut smem_arena_obj, SMEM_SLOT_PIPELINE_A_CODE)?;
    let smem_b_0 = checkout_pipeline_arena_slot(&mut smem_arena_obj, SMEM_SLOT_PIPELINE_B_CODE)?;
    let smem_a_scale_0 =
        checkout_pipeline_arena_slot(&mut smem_arena_obj, SMEM_SLOT_PIPELINE_A_SCALE)?;
    let smem_b_scale_0 =
        checkout_pipeline_arena_slot(&mut smem_arena_obj, SMEM_SLOT_PIPELINE_B_SCALE)?;
    let smem_arena = if a_code_slot.byte_offset == 0 {
        smem_a_0
    } else {
        b.sub_u32(smem_a_0, b.const_u32(a_code_slot.byte_offset))
    };
    let smem_epilogue_c_opt = if layout.allocation(SMEM_SLOT_MMA_EPILOGUE_C).is_some() {
        Some(checkout_pipeline_arena_slot(&mut smem_arena_obj, SMEM_SLOT_MMA_EPILOGUE_C)?)
    } else {
        None
    };
    let smem_epilogue_stage_opt = if epilogue_stage_slot.is_some() {
        Some(checkout_pipeline_arena_slot(
            &mut smem_arena_obj,
            SMEM_SLOT_PIPELINE_EPILOGUE_STAGE,
        )?)
    } else {
        None
    };
    if let Some(sg_slot) = sg_stage_slot.filter(|s| s.byte_len > 0) {
        let sg_stage_off =
            checkout_pipeline_arena_slot(&mut smem_arena_obj, SMEM_SLOT_PIPELINE_SG_STAGE)?;
        b.bind_mma_subgroup_stage(sg_stage_off, sg_slot.byte_len)?;
    }

    let f32_spec = MatrixAtomSpec::new_dense(
        spec.m,
        spec.n,
        if spec.m == 16 && (spec.n == 8 || spec.n == 16) {
            16
        } else {
            spec.k
        },
        MatrixElem::F16,
        MatrixElem::F16,
        MatrixElem::F32,
        spec.scope,
        spec.required_subgroup_size,
        spec.layout,
    );

    // Allocate either register-resident F32 MMA accumulators (CUDA PTX `Fragment2x2`,
    // zero `s32_stage` / `smem_f32_acc` SMEM) or SMEM F32 accumulator + per-warp S32 stage
    // (Metal 4 NAX / Vulkan SPIR-V).
    let mut reg_f32_accs: Vec<B::MmaAcc> = Vec::new();
    let mut smem_s32_opt: Option<B::U32> = None;
    let mut smem_f32_opt: Option<B::U32> = None;
    let acc_elems = eff_tile_m * eff_tile_n;
    if s32_fold_in_registers {
        let total_frags = (m_passes * n_passes) as usize;
        reg_f32_accs.reserve(total_frags);
        for _ in 0..total_frags {
            reg_f32_accs.push(b.mma_zero(&f32_spec)?);
        }
    } else {
        let smem_s32_stage =
            checkout_pipeline_arena_slot(&mut smem_arena_obj, SMEM_SLOT_PIPELINE_S32_STAGE)
                .map_err(|_| {
                "emit_quantized_int8_group_fold_pipeline missing smem_layout 's32_stage' slot"
                    .to_string()
            })?;
        let smem_f32_acc = smem_epilogue_stage_opt.ok_or_else(|| {
            "emit_quantized_int8_group_fold_pipeline missing smem_layout 'epilogue_stage' slot"
                .to_string()
        })?;
        smem_s32_opt = Some(smem_s32_stage);
        smem_f32_opt = Some(smem_f32_acc);

        // Zero-initialize CTA F32 accumulator tile.
        let mut z_base = 0u32;
        while z_base < acc_elems {
            let idx = if z_base == 0 {
                tid
            } else {
                b.add_u32(tid, b.const_u32(z_base))
            };
            let emit_z = |b: &B| -> Result<(), String> {
                let off = b.add_u32(smem_f32_acc, b.shl_u32(idx, b.const_u32(2)));
                b.st_shared_f32(off, zero_f);
                Ok(())
            };
            if z_base + block_threads > acc_elems {
                let active = b.cmp_u32(SimtCmp::Lt, idx, b.const_u32(acc_elems));
                b.if_else(active, emit_z, |_| Ok(()))?;
            } else {
                emit_z(b)?;
            }
            z_base += block_threads;
        }
        b.barrier_shared();
    }

    let warp_s32_stage_opt = smem_s32_opt.map(|smem_s32_stage| {
        if active_s32_warps == 1 {
            smem_s32_stage
        } else {
            let active_slot = if active_wm == 1 {
                warp_n
            } else if active_wn == 1 {
                warp_m
            } else {
                b.add_u32(b.mul_u32(warp_m, b.const_u32(active_wn)), warp_n)
            };
            b.add_u32(
                smem_s32_stage,
                b.mul_u32(active_slot, b.const_u32(per_warp_s32_bytes)),
            )
        }
    });
    let s32_stride_bytes = b.const_u32(mma_n * 4);
    let num_a_words = (eff_tile_k / 4) as usize;

    // Hoist A-quantization constants once outside `emit_stage_group` (invoked for
    // prologue + main loop under double-buffering) to keep PTX virtual reg counts compact.
    let q_elem_bytes_u = b.const_u32(a_src_elem_bytes);
    let q_abs_mask = b.const_u32(0x7FFF_FFFF);
    let q_inf_bits = b.const_u32(0x7F80_0000);
    let q_bf16_hi_mask = b.const_u32(0xFFFF_0000);
    let q_ff = b.const_u32(0xFF);
    let q_c2 = b.const_u32(2);
    let q_c8 = b.const_u32(8);
    let q_c16 = b.const_u32(16);
    let q_c24 = b.const_u32(24);
    let q_one_f = b.const_f32(1.0);
    let q_neg_one_f = b.const_f32(-1.0);
    let q_127_f = b.const_f32(127.0);
    let q_neg127_f = b.const_f32(-127.0);
    let q_inv_127_f = b.const_f32(1.0 / 127.0);
    let q_tiny_thresh_bits = b.const_u32(1e-30f32.to_bits());
    let q_prescale_hi_f = b.const_f32(18_446_744_073_709_551_616.0);
    let q_rint_magic_f = b.const_f32(12_582_912.0);
    let q_neg_rint_magic_f = b.const_f32(-12_582_912.0);

    let prequant_a = env.prequant_act_for(stage.a_tensor, group_elems);
    // Only consume a hoisted `PreQuantizeActI8` buffer when it matches this contraction's
    // exact slice, group width, packet layout, and non-tail K geometry (`PreQuantizeActI8`
    // writes `floor(K / group_elems)` full groups; odd-K tails or pitched slices safely
    // fall back to inline A quantization so we never read OOB or stale/mismatched packets).
    let prequant_a_base = match &prequant_a {
        Some(pq)
            if exact_k_group
                && !a_is_pitched
                && pq.dst_scratch_tensor != stage.b_tensor
                && pq.packet_bytes
                    == seismic_schedule::CpuActPreQuantSpec::packet_bytes_for_group(group_elems) =>
        {
            let pkt_stride_expr = pq.packet_row_stride_groups();
            if sym_expr_in_scope(&pkt_stride_expr, env) {
                Some((
                    env.buf_base(b, pq.dst_scratch_tensor)?,
                    eval_sym_expr_u64(b, &pkt_stride_expr, env)?,
                    pq.packet_bytes,
                ))
            } else {
                None
            }
        }
        _ => None,
    };

    let emit_stage_group = |b: &B,
                            dst_a: B::U32,
                            dst_b: B::U32,
                            dst_a_scale: B::U32,
                            dst_b_scale: B::U32,
                            k_off: B::U32|
     -> Result<(), String> {
        // 1. Load pre-quantized `Q_X` directly into SMEM when hoisted `PreQuantizeActI8`
        //    is attached, otherwise cooperatively quantize A[eff_tile_m, group_elems] in-loop.
        let threads_per_row = group_elems / 4;
        let use_subwarp_a_quant = threads_per_row >= 2
            && threads_per_row.is_power_of_two()
            && sg.size() >= threads_per_row
            && block_threads >= threads_per_row
            && block_threads.is_multiple_of(threads_per_row);
        if let Some((qx_base, qx_row_stride_groups64, qx_pkt_bytes)) = prequant_a_base {
            let group_idx = if group_elems.is_power_of_two() {
                b.shr_u32(k_off, b.const_u32(group_elems.trailing_zeros()))
            } else {
                b.div_u32(k_off, b.const_u32(group_elems.max(1)))
            };
            let num_active_a_words = group_elems / 4;
            let qx_pkt_bytes64 = b.const_u64(u64::from(qx_pkt_bytes));
            let group_byte_off64 = b.mul_u64(b.cvt_u32_to_u64(group_idx), qx_pkt_bytes64);
            let total_rows_u = b.const_u32(eff_tile_m);
            let bt_u = b.const_u32(block_threads.max(1));
            b.for_loop_u32(tid, total_rows_u, bt_u, None, |b, local_r| {
                let global_r = b.add_u32(tile_m_origin, local_r);
                let in_m = b.cmp_u32(SimtCmp::Lt, global_r, global_m);
                let row_a_smem =
                    b.add_u32(dst_a, b.mul_u32(local_r, b.const_u32(a_row_stride_bytes)));
                let scale_smem = b.add_u32(dst_a_scale, b.shl_u32(local_r, b.const_u32(2)));
                let sum_smem_opt = has_min_bias.then(|| {
                    b.add_u32(
                        dst_a_scale,
                        b.shl_u32(b.add_u32(b.const_u32(eff_tile_m), local_r), b.const_u32(2)),
                    )
                });
                b.if_else(
                    in_m,
                    |b| {
                        let row_groups64 =
                            b.mul_u64(b.cvt_u32_to_u64(global_r), qx_row_stride_groups64);
                        let pkt_ptr = b.add_base_u64(
                            b.add_base_u64(qx_base, b.mul_u64(row_groups64, qx_pkt_bytes64)),
                            group_byte_off64,
                        );
                        for w in 0..num_active_a_words {
                            let qw = b.ld_global_u32(pkt_ptr, b.const_u32(w * 4), false);
                            b.st_shared_u32(b.add_u32(row_a_smem, b.const_u32(w * 4)), qw);
                        }
                        for w in num_active_a_words..(eff_tile_k / 4) {
                            b.st_shared_u32(b.add_u32(row_a_smem, b.const_u32(w * 4)), zero_u);
                        }
                        let x_scale = b.ld_global_f32(pkt_ptr, b.const_u32(group_elems));
                        b.st_shared_f32(scale_smem, x_scale);
                        if let Some(sum_smem) = sum_smem_opt {
                            let x_sum = b.ld_global_f32(pkt_ptr, b.const_u32(group_elems + 4));
                            b.st_shared_f32(sum_smem, x_sum);
                        }
                        Ok(())
                    },
                    |b| {
                        for w in 0..(eff_tile_k / 4) {
                            b.st_shared_u32(b.add_u32(row_a_smem, b.const_u32(w * 4)), zero_u);
                        }
                        b.st_shared_f32(scale_smem, zero_f);
                        if let Some(sum_smem) = sum_smem_opt {
                            b.st_shared_f32(sum_smem, zero_f);
                        }
                        Ok(())
                    },
                )
            })?;
        } else if use_subwarp_a_quant {
            let rows_per_iter = block_threads / threads_per_row;
            let tpr_shift = threads_per_row.trailing_zeros();
            let row_in_iter = b.shr_u32(tid, b.const_u32(tpr_shift));
            let lane_in_row = b.and_u32(tid, b.const_u32(threads_per_row - 1));
            let lane_k_off = b.shl_u32(lane_in_row, b.const_u32(2));
            let is_row_leader = b.cmp_u32(SimtCmp::Eq, lane_in_row, zero_u);
            let num_active_a_words = group_elems / 4;
            let a_vec_bytes = 4 * a_src_elem_bytes;
            let a_load_align = if exact_k_group && a_row_stride_align_bytes >= 4 {
                let rel = gcd_u32(a_row_stride_align_bytes, a_vec_bytes);
                proven_tensor_load_align(env, stage.a_tensor, rel)
            } else {
                1
            };

            let elem_bytes_u = q_elem_bytes_u;
            let c_abs_mask = q_abs_mask;
            let c_inf_bits = q_inf_bits;
            let c_bf16_hi_mask = q_bf16_hi_mask;
            let c_ff = q_ff;
            let c_one_f = q_one_f;
            let c_127_f = q_127_f;
            let c_neg127_f = q_neg127_f;
            let c_inv_127_f = q_inv_127_f;
            let c_tiny_thresh_bits = q_tiny_thresh_bits;
            let c_prescale_hi_f = q_prescale_hi_f;
            let c_rint_magic_f = q_rint_magic_f;
            let c_neg_rint_magic_f = q_neg_rint_magic_f;
            let k_col_base = b.add_u32(k_off, lane_k_off);
            let col_byte_off64 = b.mul_wide_u32(k_col_base, elem_bytes_u);

            let needs_in_tile_guard = !eff_tile_m.is_multiple_of(rows_per_iter);
            let emit_a_row_batch = |b: &B, r_base_val: Option<B::U32>| -> Result<(), String> {
                let local_r = match r_base_val {
                    Some(rb) => b.add_u32(row_in_iter, rb),
                    None => row_in_iter,
                };
                let global_r = b.add_u32(tile_m_origin, local_r);
                let in_tile_opt = if needs_in_tile_guard {
                    Some(b.cmp_u32(SimtCmp::Lt, local_r, b.const_u32(eff_tile_m)))
                } else {
                    None
                };
                let in_m = b.cmp_u32(SimtCmp::Lt, global_r, global_m);
                let in_r = match in_tile_opt {
                    Some(in_tile) => b.and_pred(in_tile, in_m),
                    None => in_m,
                };

                // Single-pass coalesced load of 4 contiguous A elements into 4 F32 registers.
                let v_cells = [
                    b.alloc_f32(zero_f),
                    b.alloc_f32(zero_f),
                    b.alloc_f32(zero_f),
                    b.alloc_f32(zero_f),
                ];
                b.if_else(
                    in_r,
                    |b| {
                        let row_off = mul_simt64(b, SimtVal64::U32(global_r), a_row_stride_bytes64)?;
                        let a_row_base = b.add_base_u64(a_base, row_off.into_u64(b));
                        let ptr = b.add_base_u64(a_row_base, col_byte_off64);
                        if exact_k_group {
                            let vals: [B::F32; 4] = match a_dtype {
                                DType::F16 => {
                                    if a_load_align >= 8 {
                                        let [w0, w1] = b.ld_global_v2_u32(ptr, zero_u, false);
                                        let [f0, f1] = b.unpack_f16x2_to_f32(w0);
                                        let [f2, f3] = b.unpack_f16x2_to_f32(w1);
                                        [f0, f1, f2, f3]
                                    } else if a_load_align >= 4 {
                                        let w0 = b.ld_global_u32(ptr, zero_u, false);
                                        let w1 = b.ld_global_u32(ptr, b.const_u32(4), false);
                                        let [f0, f1] = b.unpack_f16x2_to_f32(w0);
                                        let [f2, f3] = b.unpack_f16x2_to_f32(w1);
                                        [f0, f1, f2, f3]
                                    } else {
                                        [
                                            b.cvt_f16_to_f32(b.ld_global_u16(ptr, zero_u)),
                                            b.cvt_f16_to_f32(b.ld_global_u16(ptr, b.const_u32(2))),
                                            b.cvt_f16_to_f32(b.ld_global_u16(ptr, b.const_u32(4))),
                                            b.cvt_f16_to_f32(b.ld_global_u16(ptr, b.const_u32(6))),
                                        ]
                                    }
                                }
                                DType::BF16 => {
                                    let unpack_bf16x2 = |w: B::U32| -> [B::F32; 2] {
                                        let lo = b.bitcast_u32_to_f32(
                                            b.shl_u32(w, b.const_u32(16)),
                                        );
                                        let hi = b.bitcast_u32_to_f32(
                                            b.and_u32(w, c_bf16_hi_mask),
                                        );
                                        [lo, hi]
                                    };
                                    if a_load_align >= 8 {
                                        let [w0, w1] = b.ld_global_v2_u32(ptr, zero_u, false);
                                        let [f0, f1] = unpack_bf16x2(w0);
                                        let [f2, f3] = unpack_bf16x2(w1);
                                        [f0, f1, f2, f3]
                                    } else if a_load_align >= 4 {
                                        let w0 = b.ld_global_u32(ptr, zero_u, false);
                                        let w1 = b.ld_global_u32(ptr, b.const_u32(4), false);
                                        let [f0, f1] = unpack_bf16x2(w0);
                                        let [f2, f3] = unpack_bf16x2(w1);
                                        [f0, f1, f2, f3]
                                    } else {
                                        [
                                            b.cvt_bf16_to_f32(b.ld_global_u16(ptr, zero_u)),
                                            b.cvt_bf16_to_f32(b.ld_global_u16(ptr, b.const_u32(2))),
                                            b.cvt_bf16_to_f32(b.ld_global_u16(ptr, b.const_u32(4))),
                                            b.cvt_bf16_to_f32(b.ld_global_u16(ptr, b.const_u32(6))),
                                        ]
                                    }
                                }
                                DType::F32 => {
                                    if a_load_align >= 16 {
                                        let win = crate::Window16B::from_proven_alignment(
                                            ptr,
                                            zero_u,
                                            a_load_align,
                                            16,
                                        )
                                        .expect("a_load_align >= 16");
                                        let [w0, w1, w2, w3] = b.ld_global_v4_u32(win, false);
                                        [
                                            b.bitcast_u32_to_f32(w0),
                                            b.bitcast_u32_to_f32(w1),
                                            b.bitcast_u32_to_f32(w2),
                                            b.bitcast_u32_to_f32(w3),
                                        ]
                                    } else if a_load_align >= 8 {
                                        let [w0, w1] = b.ld_global_v2_u32(ptr, zero_u, false);
                                        let [w2, w3] =
                                            b.ld_global_v2_u32(ptr, b.const_u32(8), false);
                                        [
                                            b.bitcast_u32_to_f32(w0),
                                            b.bitcast_u32_to_f32(w1),
                                            b.bitcast_u32_to_f32(w2),
                                            b.bitcast_u32_to_f32(w3),
                                        ]
                                    } else {
                                        [
                                            b.ld_global_f32(ptr, zero_u),
                                            b.ld_global_f32(ptr, b.const_u32(4)),
                                            b.ld_global_f32(ptr, b.const_u32(8)),
                                            b.ld_global_f32(ptr, b.const_u32(12)),
                                        ]
                                    }
                                }
                                DType::I32 | DType::U32 | DType::Bool | DType::U64 => {
                                    unreachable!("unsupported dense A dtype {a_dtype:?}")
                                }
                            };
                            for i in 0..4 {
                                b.assign_f32(v_cells[i], vals[i]);
                            }
                        } else {
                            for i in 0..4u32 {
                                let g_k = if i == 0 {
                                    k_col_base
                                } else {
                                    b.add_u32(k_col_base, b.const_u32(i))
                                };
                                let in_k = b.cmp_u32(SimtCmp::Lt, g_k, global_k);
                                let byte_off = b.const_u32(i * a_src_elem_bytes);
                                b.if_else(
                                    in_k,
                                    |b| {
                                        let lv = match a_dtype {
                                            DType::F16 => {
                                                b.cvt_f16_to_f32(b.ld_global_u16(ptr, byte_off))
                                            }
                                            DType::BF16 => {
                                                b.cvt_bf16_to_f32(b.ld_global_u16(ptr, byte_off))
                                            }
                                            DType::F32 => b.ld_global_f32(ptr, byte_off),
                                            DType::I32 | DType::U32 | DType::Bool | DType::U64 => {
                                                unreachable!("unsupported dense A dtype {a_dtype:?}")
                                            }
                                        };
                                        b.assign_f32(v_cells[i as usize], lv);
                                        Ok(())
                                    },
                                    |_| Ok(()),
                                )?;
                            }
                        }
                        Ok(())
                    },
                    |_| Ok(()),
                )?;

                // Local NaN-safe amax + optional row_sum (unconditional across all warp lanes
                // so `shfl_bfly_f32` is 100% warp-convergent even on partial tail tiles).
                let mut local_amax_bits = zero_u;
                let mut clean_vals = [zero_f; 4];
                for i in 0..4 {
                    let v = v_cells[i];
                    let ax_bits = b.and_u32(b.bitcast_f32_to_u32(v), c_abs_mask);
                    let is_nan = b.cmp_u32(SimtCmp::Gt, ax_bits, c_inf_bits);
                    let safe_ax_bits = b.selp_u32(zero_u, ax_bits, is_nan);
                    clean_vals[i] = b.selp_f32(zero_f, v, is_nan);
                    local_amax_bits = if i == 0 {
                        safe_ax_bits
                    } else {
                        b.max_u32(local_amax_bits, safe_ax_bits)
                    };
                }
                let mut amax = b.bitcast_u32_to_f32(local_amax_bits);
                let mut row_sum_opt = if has_min_bias {
                    let s01 = b.add_f32(v_cells[0], v_cells[1]);
                    let s23 = b.add_f32(v_cells[2], v_cells[3]);
                    Some(b.add_f32(s01, s23))
                } else {
                    None
                };

                // Sub-warp butterfly reduction across `threads_per_row` lanes.
                let mut shfl_off = 1u32;
                while shfl_off < threads_per_row {
                    let peer_amax = b.shfl_bfly_f32(amax, shfl_off);
                    amax = b.max_f32(amax, peer_amax);
                    if let Some(ref mut rs) = row_sum_opt {
                        let peer_rs = b.shfl_bfly_f32(*rs, shfl_off);
                        *rs = b.add_f32(*rs, peer_rs);
                    }
                    shfl_off <<= 1;
                }

                let amax_bits = b.bitcast_f32_to_u32(amax);
                let has_nz = b.cmp_u32(SimtCmp::Gt, amax_bits, zero_u);
                let is_tiny = b.cmp_u32(SimtCmp::Lt, amax_bits, c_tiny_thresh_bits);
                let pre_scale = b.selp_f32(c_prescale_hi_f, c_one_f, is_tiny);
                let eff_amax = b.mul_f32(amax, pre_scale);
                let safe_amax = b.selp_f32(eff_amax, c_one_f, has_nz);
                let inv_scale = b.selp_f32(b.div_f32(c_127_f, safe_amax), zero_f, has_nz);
                let x_scale = b.mul_f32(amax, c_inv_127_f);

                // In-register quantize & pack 4 clean F32 values -> 1 `i8x4` `u32` word.
                let quant_byte = |clean_v: B::F32| -> B::U32 {
                    let s = b.mul_f32(b.mul_f32(clean_v, pre_scale), inv_scale);
                    let hi_clamped = if let Some(lt_hi) = b.cmp_f32_ieee(SimtCmp::Lt, s, c_127_f) {
                        b.selp_f32(s, c_127_f, lt_hi)
                    } else {
                        b.mul_f32(
                            b.max_f32(b.mul_f32(s, q_neg_one_f), c_neg127_f),
                            q_neg_one_f,
                        )
                    };
                    let clamped = b.max_f32(hi_clamped, c_neg127_f);
                    let rounded =
                        b.add_f32(b.add_f32(clamped, c_rint_magic_f), c_neg_rint_magic_f);
                    b.and_u32(b.bitcast_s32_to_u32(b.cvt_f32_to_s32_rz(rounded)), c_ff)
                };
                let q0 = quant_byte(clean_vals[0]);
                let q1 = quant_byte(clean_vals[1]);
                let q2 = quant_byte(clean_vals[2]);
                let q3 = quant_byte(clean_vals[3]);
                let lo16 = b.or_u32(q0, b.shl_u32(q1, q_c8));
                let hi16 = b.or_u32(b.shl_u32(q2, q_c16), b.shl_u32(q3, q_c24));
                let packed = b.or_u32(lo16, hi16);

                let emit_smem_stores = |b: &B| -> Result<(), String> {
                    let row_smem =
                        b.add_u32(dst_a, b.mul_u32(local_r, b.const_u32(a_row_stride_bytes)));
                    let word_off = b.add_u32(row_smem, b.shl_u32(lane_in_row, q_c2));
                    b.st_shared_u32(word_off, packed);
                    // Zero-pad `[group_elems..eff_tile_k)` when `group_elems < eff_tile_k`
                    // (e.g. `group_elems = 16` on `K = 32` MMA).
                    let mut pad_w = num_active_a_words;
                    while pad_w < num_a_words as u32 {
                        let w_idx = b.add_u32(lane_in_row, b.const_u32(pad_w));
                        let pad_off = b.add_u32(row_smem, b.shl_u32(w_idx, b.const_u32(2)));
                        if pad_w + threads_per_row > num_a_words as u32 {
                            let in_pad =
                                b.cmp_u32(SimtCmp::Lt, w_idx, b.const_u32(num_a_words as u32));
                            b.if_else(
                                in_pad,
                                |b| {
                                    b.st_shared_u32(pad_off, zero_u);
                                    Ok(())
                                },
                                |_| Ok(()),
                            )?;
                        } else {
                            b.st_shared_u32(pad_off, zero_u);
                        }
                        pad_w += threads_per_row;
                    }
                    b.if_else(
                        is_row_leader,
                        |b| {
                            let scale_off =
                                b.add_u32(dst_a_scale, b.shl_u32(local_r, b.const_u32(2)));
                            b.st_shared_f32(scale_off, x_scale);
                            if let Some(rs) = row_sum_opt {
                                let sum_off = b.add_u32(
                                    dst_a_scale,
                                    b.shl_u32(
                                        b.add_u32(b.const_u32(eff_tile_m), local_r),
                                        b.const_u32(2),
                                    ),
                                );
                                b.st_shared_f32(sum_off, rs);
                            }
                            Ok(())
                        },
                        |_| Ok(()),
                    )?;
                    Ok(())
                };
                if let Some(in_tile) = in_tile_opt {
                    b.if_else(in_tile, emit_smem_stores, |_| Ok(()))?;
                } else {
                    emit_smem_stores(b)?;
                }
                Ok(())
            };
            if eff_tile_m <= rows_per_iter {
                emit_a_row_batch(b, None)?;
            } else {
                b.for_loop_u32(
                    zero_u,
                    b.const_u32(eff_tile_m),
                    b.const_u32(rows_per_iter),
                    None,
                    |b, r_base| emit_a_row_batch(b, Some(r_base)),
                )?;
            }
        } else {
            let mut r_base = 0u32;
            while r_base < eff_tile_m {
                let local_r = if r_base == 0 {
                    tid
                } else {
                    b.add_u32(tid, b.const_u32(r_base))
                };
                let emit_a_row = |b: &B| -> Result<(), String> {
                    let global_r = b.add_u32(tile_m_origin, local_r);
                    let in_r = b.cmp_u32(SimtCmp::Lt, global_r, global_m);
                    let row_smem =
                        b.add_u32(dst_a, b.mul_u32(local_r, b.const_u32(a_row_stride_bytes)));
                    let scale_off = b.add_u32(dst_a_scale, b.shl_u32(local_r, b.const_u32(2)));
                    let sum_off_opt = if has_min_bias {
                        Some(b.add_u32(
                            dst_a_scale,
                            b.shl_u32(b.add_u32(b.const_u32(eff_tile_m), local_r), b.const_u32(2)),
                        ))
                    } else {
                        None
                    };
                    let num_active_a_words = (group_elems / 4) as usize;

                    b.if_else(
                        in_r,
                        |b| {
                            let row_off = mul_simt64(b, SimtVal64::U32(global_r), a_row_stride_bytes64)?;
                            let a_row_base = b.add_base_u64(a_base, row_off.into_u64(b));
                            let elem_bytes_u = b.const_u32(a_src_elem_bytes);
                            let load_a_elem = |b: &B, g_k: B::U32| -> Result<B::F32, String> {
                                let load_at = |b: &B| -> B::F32 {
                                    let col_off = b.mul_wide_u32(g_k, elem_bytes_u);
                                    let ptr = b.add_base_u64(a_row_base, col_off);
                                    match a_dtype {
                                        DType::F16 => b.cvt_f16_to_f32(b.ld_global_u16(ptr, zero_u)),
                                        DType::BF16 => b.cvt_bf16_to_f32(b.ld_global_u16(ptr, zero_u)),
                                        DType::F32 => b.ld_global_f32(ptr, zero_u),
                                        DType::I32 | DType::U32 | DType::Bool | DType::U64 => {
                                            unreachable!("unsupported dense A dtype {a_dtype:?}")
                                        }
                                    }
                                };
                                if exact_k_group {
                                    Ok(load_at(b))
                                } else {
                                    let in_k = b.cmp_u32(SimtCmp::Lt, g_k, global_k);
                                    let v_cell = b.alloc_f32(zero_f);
                                    b.if_else(
                                        in_k,
                                        |b| {
                                            let lv = load_at(b);
                                            b.assign_f32(v_cell, lv);
                                            Ok(())
                                        },
                                        |_| Ok(()),
                                    )?;
                                    Ok(v_cell)
                                }
                            };

                            let c_abs_mask = b.const_u32(0x7FFF_FFFF);
                            let c_inf_bits = b.const_u32(0x7F80_0000);
                            let c_ff = b.const_u32(0xFF);
                            let c_one_f = b.const_f32(1.0);
                            let c_neg_one_f = b.const_f32(-1.0);
                            let c_127_f = b.const_f32(127.0);
                            let c_neg127_f = b.const_f32(-127.0);
                            let c_inv_127_f = b.const_f32(1.0 / 127.0);
                            let c_tiny_thresh_bits = b.const_u32(1e-30f32.to_bits());
                            let c_prescale_hi_f = b.const_f32(18_446_744_073_709_551_616.0);
                            let c_rint_magic_f = b.const_f32(12_582_912.0);
                            let c_neg_rint_magic_f = b.const_f32(-12_582_912.0);

                            // Pass 1: NaN-safe amax (+ optional row_sum) over `0..group_elems`.
                            let amax_bits_cell = b.alloc_u32(zero_u);
                            let row_sum_cell = if has_min_bias {
                                Some(b.alloc_f32(zero_f))
                            } else {
                                None
                            };
                            b.for_loop_u32(
                                zero_u,
                                b.const_u32(group_elems),
                                b.const_u32(1),
                                None,
                                |b, k_i| {
                                    let g_k = b.add_u32(k_off, k_i);
                                    let v = load_a_elem(b, g_k)?;
                                    if let Some(sc) = row_sum_cell {
                                        b.assign_f32(sc, b.add_f32(sc, v));
                                    }
                                    let ax_bits = b.and_u32(b.bitcast_f32_to_u32(v), c_abs_mask);
                                    let is_nan = b.cmp_u32(SimtCmp::Gt, ax_bits, c_inf_bits);
                                    let safe_ax_bits = b.selp_u32(zero_u, ax_bits, is_nan);
                                    b.assign_u32(
                                        amax_bits_cell,
                                        b.max_u32(amax_bits_cell, safe_ax_bits),
                                    );
                                    Ok(())
                                },
                            )?;

                            let amax = b.bitcast_u32_to_f32(amax_bits_cell);
                            let has_nz = b.cmp_u32(SimtCmp::Gt, amax_bits_cell, zero_u);
                            let is_tiny = b.cmp_u32(SimtCmp::Lt, amax_bits_cell, c_tiny_thresh_bits);
                            let pre_scale = b.selp_f32(c_prescale_hi_f, c_one_f, is_tiny);
                            let eff_amax = b.mul_f32(amax, pre_scale);
                            let safe_amax = b.selp_f32(eff_amax, c_one_f, has_nz);
                            let inv_scale =
                                b.selp_f32(b.div_f32(c_127_f, safe_amax), zero_f, has_nz);
                            let x_scale = b.mul_f32(amax, c_inv_127_f);

                            b.st_shared_f32(scale_off, x_scale);
                            if let (Some(sum_off), Some(sc)) = (sum_off_opt, row_sum_cell) {
                                b.st_shared_f32(sum_off, sc);
                            }

                            // Pass 2: quantize & pack 4 elements/word (L1-resident) directly to SMEM.
                            b.for_loop_u32(
                                zero_u,
                                b.const_u32(num_active_a_words as u32),
                                b.const_u32(1),
                                None,
                                |b, w| {
                                    let packed_cell = b.alloc_u32(zero_u);
                                    let w_base = b.shl_u32(w, b.const_u32(2));
                                    b.for_loop_u32(
                                        zero_u,
                                        b.const_u32(4),
                                        b.const_u32(1),
                                        None,
                                        |b, lane_i| {
                                            let k_i = b.or_u32(w_base, lane_i);
                                            let g_k = b.add_u32(k_off, k_i);
                                            let v = load_a_elem(b, g_k)?;
                                            let ax_bits =
                                                b.and_u32(b.bitcast_f32_to_u32(v), c_abs_mask);
                                            let is_nan = b.cmp_u32(SimtCmp::Gt, ax_bits, c_inf_bits);
                                            let clean_v = b.selp_f32(zero_f, v, is_nan);
                                            let s =
                                                b.mul_f32(b.mul_f32(clean_v, pre_scale), inv_scale);
                                            let hi_clamped = b.mul_f32(
                                                b.max_f32(b.mul_f32(s, c_neg_one_f), c_neg127_f),
                                                c_neg_one_f,
                                            );
                                            let clamped = b.max_f32(hi_clamped, c_neg127_f);
                                            let rounded = b.add_f32(
                                                b.add_f32(clamped, c_rint_magic_f),
                                                c_neg_rint_magic_f,
                                            );
                                            let q_byte = b.and_u32(
                                                b.bitcast_s32_to_u32(b.cvt_f32_to_s32_rz(rounded)),
                                                c_ff,
                                            );
                                            let lane_shift = b.shl_u32(lane_i, b.const_u32(3));
                                            let next_packed = b.or_u32(
                                                packed_cell,
                                                b.shl_u32(q_byte, lane_shift),
                                            );
                                            b.assign_u32(packed_cell, next_packed);
                                            Ok(())
                                        },
                                    )?;
                                    let smem_off = b.add_u32(row_smem, b.shl_u32(w, b.const_u32(2)));
                                    b.st_shared_u32(smem_off, packed_cell);
                                    Ok(())
                                },
                            )?;
                            if num_active_a_words < num_a_words {
                                b.for_loop_u32(
                                    b.const_u32(num_active_a_words as u32),
                                    b.const_u32(num_a_words as u32),
                                    b.const_u32(1),
                                    None,
                                    |b, w| {
                                        let smem_off =
                                            b.add_u32(row_smem, b.shl_u32(w, b.const_u32(2)));
                                        b.st_shared_u32(smem_off, zero_u);
                                        Ok(())
                                    },
                                )?;
                            }
                            Ok(())
                        },
                        |b| {
                            b.st_shared_f32(scale_off, zero_f);
                            if let Some(sum_off) = sum_off_opt {
                                b.st_shared_f32(sum_off, zero_f);
                            }
                            b.for_loop_u32(
                                zero_u,
                                b.const_u32(num_a_words as u32),
                                b.const_u32(1),
                                None,
                                |b, w| {
                                    let smem_off = b.add_u32(row_smem, b.shl_u32(w, b.const_u32(2)));
                                    b.st_shared_u32(smem_off, zero_u);
                                    Ok(())
                                },
                            )
                        },
                    )?;
                    Ok(())
                };
                if r_base + block_threads > eff_tile_m {
                    let active = b.cmp_u32(SimtCmp::Lt, local_r, b.const_u32(eff_tile_m));
                    b.if_else(active, emit_a_row, |_| Ok(()))?;
                } else {
                    emit_a_row(b)?;
                }
                r_base += block_threads;
            }
        }

        // 2. Cooperatively decode quantized B[eff_tile_n, group_elems] -> exact i8 + eff_scale_b (+ bias_b).
        decode_quantized_tile_to_smem_s8(
            b,
            node,
            stage.b_tensor,
            b_format,
            n_ext,
            k_ext,
            env,
            dst_b,
            dst_b_scale,
            tile_n_origin,
            k_off,
            eff_tile_n,
            eff_tile_k,
            group_elems,
            code_multiplier,
            has_min_bias,
            global_n,
            global_k,
            b_row_stride_bytes,
            block_threads,
            tid,
        )
    };

    let mma_elems = mma_m * mma_n;

    let mut emit_mma_and_fold = |b: &B,
                                 src_a: B::U32,
                                 src_b: B::U32,
                                 src_a_scale: B::U32,
                                 src_b_scale: B::U32|
     -> Result<(), String> {
        for mp in 0..m_passes {
            let ms = warp_m_slice(b, mp);
            let in_m_slice = if (mp + 1) * warps_m <= m_slices {
                None
            } else {
                Some(b.cmp_u32(SimtCmp::Lt, ms, b.const_u32(m_slices)))
            };
            let warp_m_off = b.mul_u32(ms, b.const_u32(mma_m));
            let a_row_base = b.add_u32(
                src_a,
                b.mul_u32(warp_m_off, b.const_u32(a_row_stride_bytes)),
            );
            for np in 0..n_passes {
                let ns = warp_n_slice(b, np);
                let in_n_slice = if (np + 1) * warps_n <= n_slices {
                    None
                } else {
                    Some(b.cmp_u32(SimtCmp::Lt, ns, b.const_u32(n_slices)))
                };
                let owns_frag = match (in_m_slice, in_n_slice) {
                    (Some(pm), Some(pn)) => Some(b.and_pred(pm, pn)),
                    (Some(pm), None) => Some(pm),
                    (None, Some(pn)) => Some(pn),
                    (None, None) => None,
                };
                let frag_idx = (mp * n_passes + np) as usize;
                let warp_n_off = b.mul_u32(ns, b.const_u32(mma_n));
                let b_row_base = b.add_u32(
                    src_b,
                    b.mul_u32(warp_n_off, b.const_u32(b_row_stride_bytes)),
                );

                if s32_fold_in_registers {
                    let f32_acc = &mut reg_f32_accs[frag_idx];
                    let mut emit_reg_work = |b: &B| -> Result<(), String> {
                        let mut s32_acc = b.mma_zero(spec)?;
                        for ks in 0..k_substeps {
                            let k_byte_off = ks * mma_k;
                            let a_off = if k_byte_off == 0 {
                                a_row_base
                            } else {
                                b.add_u32(a_row_base, b.const_u32(k_byte_off))
                            };
                            let b_off = if k_byte_off == 0 {
                                b_row_base
                            } else {
                                b.add_u32(b_row_base, b.const_u32(k_byte_off))
                            };
                            let a_op = MmaOperand::SmemTile {
                                offset: a_off,
                                row_stride_bytes: a_row_stride_bytes,
                                transpose: false,
                                elem_dtype: MatrixElem::S8,
                            };
                            let b_op = MmaOperand::SmemTile {
                                offset: b_off,
                                row_stride_bytes: b_row_stride_bytes,
                                transpose: true,
                                elem_dtype: MatrixElem::S8,
                            };
                            s32_acc = b.mma_step(spec, &a_op, &b_op, s32_acc, None)?;
                        }
                        let sa_warp_off = b.add_u32(
                            src_a_scale,
                            b.shl_u32(warp_m_off, b.const_u32(2)),
                        );
                        let sb_warp_off = b.add_u32(
                            src_b_scale,
                            b.shl_u32(warp_n_off, b.const_u32(2)),
                        );
                        let min_bias = if has_min_bias {
                            let sum_a_off = b.add_u32(
                                src_a_scale,
                                b.shl_u32(
                                    b.add_u32(b.const_u32(eff_tile_m), warp_m_off),
                                    b.const_u32(2),
                                ),
                            );
                            let bias_b_off = b.add_u32(
                                src_b_scale,
                                b.shl_u32(
                                    b.add_u32(b.const_u32(eff_tile_n), warp_n_off),
                                    b.const_u32(2),
                                ),
                            );
                            Some((sum_a_off, bias_b_off))
                        } else {
                            None
                        };
                        b.mma_fold_s32_to_f32(
                            spec,
                            &f32_spec,
                            &mut s32_acc,
                            f32_acc,
                            crate::MmaFoldScales::PerRowColShared {
                                scale_a_smem_off: sa_warp_off,
                                scale_b_smem_off: sb_warp_off,
                                min_bias,
                            },
                        )?;
                        Ok(())
                    };
                    if let Some(pred) = owns_frag {
                        b.if_else(pred, |b| emit_reg_work(b), |_| Ok(()))?;
                    } else {
                        emit_reg_work(b)?;
                    }
                } else {
                    let warp_s32_stage = warp_s32_stage_opt.unwrap();
                    let smem_f32_acc = smem_f32_opt.unwrap();
                    let emit_smem_work = |b: &B| -> Result<(), String> {
                        let mut s32_acc = b.mma_zero(spec)?;
                        for ks in 0..k_substeps {
                            let k_byte_off = ks * mma_k;
                            let a_off = if k_byte_off == 0 {
                                a_row_base
                            } else {
                                b.add_u32(a_row_base, b.const_u32(k_byte_off))
                            };
                            let b_off = if k_byte_off == 0 {
                                b_row_base
                            } else {
                                b.add_u32(b_row_base, b.const_u32(k_byte_off))
                            };
                            let a_op = MmaOperand::SmemTile {
                                offset: a_off,
                                row_stride_bytes: a_row_stride_bytes,
                                transpose: false,
                                elem_dtype: MatrixElem::S8,
                            };
                            let b_op = MmaOperand::SmemTile {
                                offset: b_off,
                                row_stride_bytes: b_row_stride_bytes,
                                transpose: true,
                                elem_dtype: MatrixElem::S8,
                            };
                            s32_acc = b.mma_step(spec, &a_op, &b_op, s32_acc, None)?;
                        }
                        b.mma_store_shared(spec, &s32_acc, warp_s32_stage, s32_stride_bytes)?;
                        b.subgroup_barrier();

                        let mut e_base = 0u32;
                        while e_base < mma_elems {
                            let e_idx = if e_base == 0 {
                                lane
                            } else {
                                b.add_u32(lane, b.const_u32(e_base))
                            };
                            let emit_fold = |b: &B| -> Result<(), String> {
                                let lr = b.shr_u32(e_idx, b.const_u32(mma_n.trailing_zeros()));
                                let lc = b.and_u32(e_idx, b.const_u32(mma_n - 1));
                                let tr = b.add_u32(warp_m_off, lr);
                                let tc = b.add_u32(warp_n_off, lc);
                                let raw_s32 = b.ld_shared_u32(b.add_u32(
                                    warp_s32_stage,
                                    b.shl_u32(e_idx, b.const_u32(2)),
                                ));
                                let dot_f32 = decode_signed_i23_u32_to_f32(b, raw_s32);
                                let sx = b.ld_shared_f32(b.add_u32(
                                    src_a_scale,
                                    b.shl_u32(tr, b.const_u32(2)),
                                ));
                                let eff_sb = b.ld_shared_f32(b.add_u32(
                                    src_b_scale,
                                    b.shl_u32(tc, b.const_u32(2)),
                                ));
                                let acc_idx = b.add_u32(b.mul_u32(tr, b.const_u32(eff_tile_n)), tc);
                                let acc_off =
                                    b.add_u32(smem_f32_acc, b.shl_u32(acc_idx, b.const_u32(2)));
                                let old = b.ld_shared_f32(acc_off);
                                let mut updated = b.fma_f32(dot_f32, b.mul_f32(sx, eff_sb), old);
                                if has_min_bias {
                                    let sa = b.ld_shared_f32(b.add_u32(
                                        src_a_scale,
                                        b.shl_u32(
                                            b.add_u32(b.const_u32(eff_tile_m), tr),
                                            b.const_u32(2),
                                        ),
                                    ));
                                    let mb = b.ld_shared_f32(b.add_u32(
                                        src_b_scale,
                                        b.shl_u32(
                                            b.add_u32(b.const_u32(eff_tile_n), tc),
                                            b.const_u32(2),
                                        ),
                                    ));
                                    updated = b.fma_f32(mb, sa, updated);
                                }
                                b.st_shared_f32(acc_off, updated);
                                Ok(())
                            };
                            if e_base + sg.size() > mma_elems {
                                let active = b.cmp_u32(SimtCmp::Lt, e_idx, b.const_u32(mma_elems));
                                b.if_else(active, emit_fold, |_| Ok(()))?;
                            } else {
                                emit_fold(b)?;
                            }
                            e_base += sg.size();
                        }
                        b.subgroup_barrier();
                        Ok(())
                    };
                    if let Some(pred) = owns_frag {
                        b.if_else(pred, emit_smem_work, |_| Ok(()))?;
                    } else {
                        emit_smem_work(b)?;
                    }
                }
            }
        }
        Ok(())
    };

    let k_tiles = ceil_div_const_u32(b, k_ext, group_elems);
    let step_u = b.const_u32(group_elems);
    if double_buf {
        let smem_a_1 = b.add_u32(smem_a_0, b.const_u32(a_code_stage_bytes));
        let smem_b_1 = b.add_u32(smem_b_0, b.const_u32(b_code_stage_bytes));
        let smem_a_scale_1 = b.add_u32(smem_a_scale_0, b.const_u32(a_scale_stage_bytes));
        let smem_b_scale_1 = b.add_u32(smem_b_scale_0, b.const_u32(b_scale_stage_bytes));
        let has_tiles = b.cmp_u32(SimtCmp::Gt, k_tiles, zero_u);
        b.if_else(
            has_tiles,
            |b| {
                emit_stage_group(b, smem_a_0, smem_b_0, smem_a_scale_0, smem_b_scale_0, zero_u)?;
                b.barrier_shared();

                b.for_loop_u32(zero_u, k_tiles, b.const_u32(1), None, |b, tile_idx| {
                    let is_odd = b.cmp_u32(
                        SimtCmp::Ne,
                        b.and_u32(tile_idx, b.const_u32(1)),
                        zero_u,
                    );
                    let read_a = b.selp_u32(smem_a_1, smem_a_0, is_odd);
                    let read_b = b.selp_u32(smem_b_1, smem_b_0, is_odd);
                    let read_as = b.selp_u32(smem_a_scale_1, smem_a_scale_0, is_odd);
                    let read_bs = b.selp_u32(smem_b_scale_1, smem_b_scale_0, is_odd);
                    let write_a = b.selp_u32(smem_a_0, smem_a_1, is_odd);
                    let write_b = b.selp_u32(smem_b_0, smem_b_1, is_odd);
                    let write_as = b.selp_u32(smem_a_scale_0, smem_a_scale_1, is_odd);
                    let write_bs = b.selp_u32(smem_b_scale_0, smem_b_scale_1, is_odd);

                    let next_idx = b.add_u32(tile_idx, b.const_u32(1));
                    let has_next = b.cmp_u32(SimtCmp::Lt, next_idx, k_tiles);
                    b.if_else(
                        has_next,
                        |b| {
                            let next_k_off = b.mul_u32(next_idx, step_u);
                            emit_stage_group(b, write_a, write_b, write_as, write_bs, next_k_off)
                        },
                        |_| Ok(()),
                    )?;

                    emit_mma_and_fold(b, read_a, read_b, read_as, read_bs)?;
                    b.barrier_shared();
                    Ok(())
                })
            },
            |_| Ok(()),
        )?;
    } else {
        b.for_loop_u32(zero_u, k_tiles, b.const_u32(1), None, |b, tile_idx| {
            let k_off = b.mul_u32(tile_idx, step_u);
            emit_stage_group(b, smem_a_0, smem_b_0, smem_a_scale_0, smem_b_scale_0, k_off)?;
            b.barrier_shared();
            emit_mma_and_fold(b, smem_a_0, smem_b_0, smem_a_scale_0, smem_b_scale_0)?;
            b.barrier_shared();
            Ok(())
        })?;
    }

    // Epilogue: either direct register-resident `mma_store_global_masked` / `emit_mma_store_shared_epilogue`
    // (CUDA PTX `s32_fold_in_registers == true`) or cooperative store from `smem_f32_acc`.
    if s32_fold_in_registers {
        let ownership = pipeline.fragment_ownership();
        for out in &node.outputs {
            match out.residency {
                ValueResidency::Shared { smem_offset, .. } => {
                    let out_smem = alloc_dedicated_mma_shared_out(
                        b,
                        env,
                        out.val,
                        smem_offset,
                        eff_tile_m,
                        eff_tile_n,
                        f32_spec.acc,
                    )?;
                    emit_mma_store_shared_epilogue(
                        b,
                        &f32_spec,
                        ownership,
                        eff_tile_m,
                        eff_tile_n,
                        out_smem,
                        &reg_f32_accs,
                        &warp_m_slice,
                        &warp_n_slice,
                        true,
                    )?;
                    env.insert_coupled_mma_tile(
                        out.val,
                        out_smem,
                        eff_tile_m,
                        eff_tile_n,
                        f32_spec.acc,
                    );
                }
                ValueResidency::Global(tid_out) => {
                    if let Some(body) = ordered_output_body(node, pipeline)? {
                        emit_mma_output_body(
                            b, node, env, &f32_spec, ownership, eff_tile_m, eff_tile_n, pipeline,
                            &reg_f32_accs, &warp_m_slice, &warp_n_slice, tile_m_origin, tile_n_origin,
                            global_m, global_n, body, block_threads, smem_epilogue_c_opt,
                        )?;
                        continue;
                    }
                    let out_dtype = env
                        .ctx
                        .abi
                        .tensor_dtypes
                        .get(&tid_out)
                        .copied()
                        .unwrap_or(DType::F32);
                    let out_elem_bytes = env.ctx.elem_bytes(tid_out)?;
                    let elem_bytes_u = b.const_u32(out_elem_bytes);
                    let (out_base, global_row_stride_bytes64) =
                        resolve_mma_output_base_and_row_stride(
                            b,
                            node,
                            tid_out,
                            n_ext,
                            out_elem_bytes,
                            env,
                            "emit_quantized_int8_group_fold_pipeline",
                        )?;
                    if out_dtype == DType::F32 {
                        let global_row_stride_bytes = global_row_stride_bytes64.into_u64(b);
                        for mp in 0..m_passes {
                            let ms = warp_m_slice(b, mp);
                            let warp_m_origin =
                                b.add_u32(tile_m_origin, b.mul_u32(ms, b.const_u32(mma_m)));
                            let in_m = b.cmp_u32(SimtCmp::Lt, warp_m_origin, global_m);
                            let rem_m = b.sub_u32(global_m, warp_m_origin);
                            let warp_valid_m = b.selp_u32(rem_m, zero_u, in_m);
                            let safe_m = b.selp_u32(warp_m_origin, zero_u, in_m);
                            let row_byte_delta =
                                mul_simt64(b, SimtVal64::U32(safe_m), global_row_stride_bytes64)?;
                            let c_row_base = b.add_base_u64(out_base, row_byte_delta.into_u64(b));
                            for np in 0..n_passes {
                                let ns = warp_n_slice(b, np);
                                let warp_n_origin =
                                    b.add_u32(tile_n_origin, b.mul_u32(ns, b.const_u32(mma_n)));
                                let in_n = b.cmp_u32(SimtCmp::Lt, warp_n_origin, global_n);
                                let rem_n = b.sub_u32(global_n, warp_n_origin);
                                let warp_valid_n = b.selp_u32(rem_n, zero_u, in_n);
                                let idx = (mp * n_passes + np) as usize;
                                let emit_store = |b: &B| -> Result<(), String> {
                                    let c_warp_base = b.add_base_u64(
                                        c_row_base,
                                        b.mul_wide_u32(warp_n_origin, elem_bytes_u),
                                    );
                                    b.mma_store_global_masked(
                                        &f32_spec,
                                        &reg_f32_accs[idx],
                                        c_warp_base,
                                        zero_u,
                                        global_row_stride_bytes,
                                        warp_valid_m,
                                        warp_valid_n,
                                    )
                                };
                                let in_mn = b.and_pred(in_m, in_n);
                                let guard = match (
                                    if (mp + 1) * warps_m <= m_slices {
                                        None
                                    } else {
                                        Some(b.cmp_u32(SimtCmp::Lt, ms, b.const_u32(m_slices)))
                                    },
                                    if (np + 1) * warps_n <= n_slices {
                                        None
                                    } else {
                                        Some(b.cmp_u32(SimtCmp::Lt, ns, b.const_u32(n_slices)))
                                    },
                                ) {
                                    (Some(pm), Some(pn)) => b.and_pred(in_mn, b.and_pred(pm, pn)),
                                    (Some(pm), None) => b.and_pred(in_mn, pm),
                                    (None, Some(pn)) => b.and_pred(in_mn, pn),
                                    (None, None) => in_mn,
                                };
                                b.if_else(guard, emit_store, |_| Ok(()))?;
                            }
                        }
                    } else if matches!(out_dtype, DType::F16 | DType::BF16) {
                        if b.mma_register_cast(&f32_spec).is_some() {
                            emit_mma_converting_global_store(
                                b, env, &f32_spec, out_dtype, &reg_f32_accs, ownership,
                                warp_m, warp_n, lane, sg.size(), &warp_m_slice, &warp_n_slice,
                                tile_m_origin, tile_n_origin, global_m, global_n, out_base,
                                global_row_stride_bytes64,
                            )?;
                            continue;
                        }
                        // Reuse the now-dead K-loop `smem_arena` to convert F32 fragments
                        // to F16/BF16 with zero extra SMEM allocation.
                        if layout.total_smem_bytes < per_warp_s32_bytes {
                            return Err(format!(
                                "emit_quantized_int8_group_fold_pipeline {out_dtype:?} global store requires smem_arena >= {per_warp_s32_bytes} B, got {} B",
                                layout.total_smem_bytes
                            ));
                        }
                        let parallel_warps =
                            active_s32_warps.saturating_mul(per_warp_s32_bytes) <= layout.total_smem_bytes;
                        let warp_stage_base = if parallel_warps && active_s32_warps > 1 {
                            let active_slot = if active_wm == 1 {
                                warp_n
                            } else if active_wn == 1 {
                                warp_m
                            } else {
                                b.add_u32(b.mul_u32(warp_m, b.const_u32(active_wn)), warp_n)
                            };
                            b.add_u32(
                                smem_arena,
                                b.mul_u32(active_slot, b.const_u32(per_warp_s32_bytes)),
                            )
                        } else {
                            smem_arena
                        };
                        let total_warps = (block_threads / sg.size()).max(1);
                        let emit_frag_convert = |b: &B,
                                                 frag: &B::MmaAcc,
                                                 stage_ptr: B::U32,
                                                 warp_m_origin: B::U32,
                                                 warp_n_origin: B::U32|
                         -> Result<(), String> {
                            b.mma_store_shared(&f32_spec, frag, stage_ptr, s32_stride_bytes)?;
                            b.subgroup_barrier();
                            let mut e_base = 0u32;
                            while e_base < mma_elems {
                                let e_idx = if e_base == 0 {
                                    lane
                                } else {
                                    b.add_u32(lane, b.const_u32(e_base))
                                };
                                let emit_elem = |b: &B| -> Result<(), String> {
                                    let lr = b.shr_u32(e_idx, b.const_u32(mma_n.trailing_zeros()));
                                    let lc = b.and_u32(e_idx, b.const_u32(mma_n - 1));
                                    let gr = b.add_u32(warp_m_origin, lr);
                                    let gc = b.add_u32(warp_n_origin, lc);
                                    let in_b = b.and_pred(
                                        b.cmp_u32(SimtCmp::Lt, gr, global_m),
                                        b.cmp_u32(SimtCmp::Lt, gc, global_n),
                                    );
                                    b.if_else(
                                        in_b,
                                        |b| {
                                            let val = b.ld_shared_f32(b.add_u32(
                                                stage_ptr,
                                                b.shl_u32(e_idx, b.const_u32(2)),
                                            ));
                                            let row_off = mul_simt64(
                                                b,
                                                SimtVal64::U32(gr),
                                                global_row_stride_bytes64,
                                            )?;
                                            let col_off = b.mul_wide_u32(gc, elem_bytes_u);
                                            let dst_ptr = b.add_base_u64(
                                                b.add_base_u64(out_base, row_off.into_u64(b)),
                                                col_off,
                                            );
                                            let packed = match out_dtype {
                                                DType::F16 => b.cvt_f32_to_f16(val),
                                                DType::BF16 => b.cvt_f32_to_bf16(val),
                                                DType::F32
                                                | DType::I32
                                                | DType::U32
                                                | DType::Bool
                                                | DType::U64 => {
                                                    unreachable!(
                                                        "narrow epilogue expected F16/BF16, got {out_dtype:?}"
                                                    )
                                                }
                                            };
                                            b.st_global_u16(dst_ptr, zero_u, packed);
                                            Ok(())
                                        },
                                        |_| Ok(()),
                                    )
                                };
                                if e_base + sg.size() > mma_elems {
                                    let active = b.cmp_u32(SimtCmp::Lt, e_idx, b.const_u32(mma_elems));
                                    b.if_else(active, emit_elem, |_| Ok(()))?;
                                } else {
                                    emit_elem(b)?;
                                }
                                e_base += sg.size();
                            }
                            b.subgroup_barrier();
                            Ok(())
                        };
                        b.barrier_shared();
                        for mp in 0..m_passes {
                            let ms = warp_m_slice(b, mp);
                            let warp_m_origin =
                                b.add_u32(tile_m_origin, b.mul_u32(ms, b.const_u32(mma_m)));
                            let in_m = b.cmp_u32(SimtCmp::Lt, warp_m_origin, global_m);
                            for np in 0..n_passes {
                                let ns = warp_n_slice(b, np);
                                let warp_n_origin =
                                    b.add_u32(tile_n_origin, b.mul_u32(ns, b.const_u32(mma_n)));
                                let in_n = b.cmp_u32(SimtCmp::Lt, warp_n_origin, global_n);
                                let idx = (mp * n_passes + np) as usize;
                                let in_mn = b.and_pred(in_m, in_n);
                                let guard = match (
                                    if (mp + 1) * warps_m <= m_slices {
                                        None
                                    } else {
                                        Some(b.cmp_u32(SimtCmp::Lt, ms, b.const_u32(m_slices)))
                                    },
                                    if (np + 1) * warps_n <= n_slices {
                                        None
                                    } else {
                                        Some(b.cmp_u32(SimtCmp::Lt, ns, b.const_u32(n_slices)))
                                    },
                                ) {
                                    (Some(pm), Some(pn)) => b.and_pred(in_mn, b.and_pred(pm, pn)),
                                    (Some(pm), None) => b.and_pred(in_mn, pm),
                                    (None, Some(pn)) => b.and_pred(in_mn, pn),
                                    (None, None) => in_mn,
                                };
                                if parallel_warps {
                                    b.if_else(
                                        guard,
                                        |b| {
                                            emit_frag_convert(
                                                b,
                                                &reg_f32_accs[idx],
                                                warp_stage_base,
                                                warp_m_origin,
                                                warp_n_origin,
                                            )
                                        },
                                        |_| Ok(()),
                                    )?;
                                } else {
                                    for w_turn in 0..total_warps {
                                        let is_turn = b.and_pred(
                                            guard,
                                            b.cmp_u32(SimtCmp::Eq, warp_id, b.const_u32(w_turn)),
                                        );
                                        b.if_else(
                                            is_turn,
                                            |b| {
                                                emit_frag_convert(
                                                    b,
                                                    &reg_f32_accs[idx],
                                                    smem_arena,
                                                    warp_m_origin,
                                                    warp_n_origin,
                                                )
                                            },
                                            |_| Ok(()),
                                        )?;
                                        b.barrier_shared();
                                    }
                                }
                            }
                        }
                    } else {
                        return Err(format!(
                            "emit_quantized_int8_group_fold_pipeline register-fold global store unsupported output dtype {out_dtype:?}"
                        ));
                    }
                }
                ValueResidency::Register => {
                    return Err(format!(
                        "emit_quantized_int8_group_fold_pipeline (register-fold): cannot emit unstaged ValueResidency::Register output edge {:?} (must be staged to Shared or Global)",
                        out.val
                    ));
                }
            }
        }
        return Ok(());
    }

    let smem_f32_acc = smem_f32_opt.unwrap();
    for out in &node.outputs {
        match out.residency {
            ValueResidency::Shared { smem_offset, .. } => {
                // Stage into a dedicated non-aliasing PlannedSmemArena allocation so any subsequent
                // coupled sibling contract's K-loop arena cannot overwrite `smem_f32_acc`,
                // and register both the planned shared slot and `coupled_mma_tiles`.
                let out_smem = alloc_dedicated_mma_shared_out(
                    b,
                    env,
                    out.val,
                    smem_offset,
                    eff_tile_m,
                    eff_tile_n,
                    f32_spec.acc,
                )?;
                let mut e_base = 0u32;
                while e_base < acc_elems {
                    let idx = if e_base == 0 {
                        tid
                    } else {
                        b.add_u32(tid, b.const_u32(e_base))
                    };
                    let emit_copy = |b: &B| -> Result<(), String> {
                        let byte_off = b.shl_u32(idx, b.const_u32(2));
                        let v = b.ld_shared_f32(b.add_u32(smem_f32_acc, byte_off));
                        b.st_shared_f32(b.add_u32(out_smem, byte_off), v);
                        Ok(())
                    };
                    if e_base + block_threads > acc_elems {
                        let active = b.cmp_u32(SimtCmp::Lt, idx, b.const_u32(acc_elems));
                        b.if_else(active, emit_copy, |_| Ok(()))?;
                    } else {
                        emit_copy(b)?;
                    }
                    e_base += block_threads;
                }
                b.barrier_shared();
                env.insert_coupled_mma_tile(
                    out.val,
                    out_smem,
                    eff_tile_m,
                    eff_tile_n,
                    f32_spec.acc,
                );
            }
            ValueResidency::Global(tid_out) => {
                if let Some(body) = ordered_output_body(node, pipeline)? {
                    emit_staged_output_body(
                        b, node, env, &f32_spec, eff_tile_m, eff_tile_n, tile_m_origin,
                        tile_n_origin, global_m, global_n, body, block_threads, smem_f32_acc,
                    )?;
                    continue;
                }
                let out_dtype = env.ctx.abi.tensor_dtypes.get(&tid_out).copied().unwrap_or(DType::F32);
                let out_elem_bytes = env.ctx.elem_bytes(tid_out)?;
                let (out_base, global_row_stride_bytes64) =
                    resolve_mma_output_base_and_row_stride(
                        b,
                        node,
                        tid_out,
                        n_ext,
                        out_elem_bytes,
                        env,
                        "emit_quantized_int8_group_fold_pipeline",
                    )?;
                let mut e_base = 0u32;
                while e_base < acc_elems {
                    let idx = if e_base == 0 {
                        tid
                    } else {
                        b.add_u32(tid, b.const_u32(e_base))
                    };
                    let emit_st = |b: &B| -> Result<(), String> {
                        let lr = if eff_tile_n.is_power_of_two() {
                            b.shr_u32(idx, b.const_u32(eff_tile_n.trailing_zeros()))
                        } else {
                            b.cvt_u64_to_u32(b.div_u64(
                                b.cvt_u32_to_u64(idx),
                                b.const_u64(u64::from(eff_tile_n)),
                            ))
                        };
                        let lc = if eff_tile_n.is_power_of_two() {
                            b.and_u32(idx, b.const_u32(eff_tile_n - 1))
                        } else {
                            b.rem_u32(idx, b.const_u32(eff_tile_n))
                        };
                        let gr = b.add_u32(tile_m_origin, lr);
                        let gc = b.add_u32(tile_n_origin, lc);
                        let in_b = b.and_pred(
                            b.cmp_u32(SimtCmp::Lt, gr, global_m),
                            b.cmp_u32(SimtCmp::Lt, gc, global_n),
                        );
                        b.if_else(
                            in_b,
                            |b| {
                                let val = b.ld_shared_f32(b.add_u32(
                                    smem_f32_acc,
                                    b.shl_u32(idx, b.const_u32(2)),
                                ));
                                let row_off = mul_simt64(
                                    b,
                                    SimtVal64::U32(gr),
                                    global_row_stride_bytes64,
                                )?;
                                let col_off = b.mul_wide_u32(gc, b.const_u32(out_elem_bytes));
                                let dst_ptr = b.add_base_u64(
                                    b.add_base_u64(out_base, row_off.into_u64(b)),
                                    col_off,
                                );
                                match out_dtype {
                                    DType::F32 => b.st_global_f32(dst_ptr, zero_u, val),
                                    DType::F16 => {
                                        let h = b.cvt_f32_to_f16(val);
                                        b.st_global_u16(dst_ptr, zero_u, h);
                                    }
                                    DType::BF16 => {
                                        let bf = b.cvt_f32_to_bf16(val);
                                        b.st_global_u16(dst_ptr, zero_u, bf);
                                    }
                                    other => {
                                        return Err(format!(
                                            "emit_quantized_int8_group_fold_pipeline unsupported output dtype {other:?}"
                                        ))
                                    }
                                }
                                Ok(())
                            },
                            |_| Ok(()),
                        )
                    };
                    if e_base + block_threads > acc_elems {
                        let active = b.cmp_u32(SimtCmp::Lt, idx, b.const_u32(acc_elems));
                        b.if_else(active, emit_st, |_| Ok(()))?;
                    } else {
                        emit_st(b)?;
                    }
                    e_base += block_threads;
                }
            }
            ValueResidency::Register => {
                return Err(format!(
                    "emit_quantized_int8_group_fold_pipeline: cannot emit unstaged ValueResidency::Register output edge {:?} (must be staged to Shared or Global)",
                    out.val
                ));
            }
        }
    }
    Ok(())
}

/// Zero-SMEM / Zero-TG-SRAM tiled MMA lowering for `TileAsyncLoadKind::DirectDeviceTensor`.
///
/// Allocates 0 bytes of shared memory and emits 0 CTA barriers inside the K-loop:
/// - Hoists 64-bit per-warp row base pointers `(a_row_base, b_col_base)` and
///   remaining valid extents `(rem_m, rem_n)` outside the K-loop.
/// - Streams `MmaOperand::DeviceTensorTile` directly into `b.mma_step`
///   (Metal 4.0 NAX `metal::tensor<device const T, dextents<int32_t, 2>>` or
///   Vulkan BDA `OpCooperativeMatrixLoadKHR`).
/// - Hardware-clamps partial odd tails (`M % tile_m != 0`, `N % tile_n != 0`)
///   and guards out-of-bounds warp slices so sentinels are never touched.
pub(super) fn emit_direct_device_tensor_pipeline<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    stage: &DoubleBufferedTileStage,
    pipeline: &TilePipelineSpec,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let spec = &pipeline.mma;
    let mma_m = spec.m.max(1);
    let mma_n = spec.n.max(1);
    let mma_k = spec.k.max(1);
    let (eff_tile_m, eff_tile_n, eff_tile_k) = verified_pipeline_tiles(
        stage,
        Some(pipeline),
        spec,
        "emit_direct_device_tensor_pipeline",
    )?;
    let k_substeps = pipeline.k_substeps.max(1);
    let m_slices = eff_tile_m.div_ceil(mma_m);
    let n_slices = eff_tile_n.div_ceil(mma_n);

    let a_elem_bytes = match spec.a {
        MatrixElem::F16 | MatrixElem::BF16 => 2u32,
        MatrixElem::S8 | MatrixElem::MxFp8 => 1u32,
        MatrixElem::TF32 | MatrixElem::F32 | MatrixElem::S32 | MatrixElem::U32 => 4u32,
        MatrixElem::F8E4M3
        | MatrixElem::F8E5M2
        | MatrixElem::U8
        | MatrixElem::NvFp4
        | MatrixElem::MxFp4 => {
            return Err(format!(
                "emit_direct_device_tensor_pipeline: unsupported MMA A elem {:?}",
                spec.a
            ));
        }
    };
    let b_elem_bytes = match spec.b {
        MatrixElem::F16 | MatrixElem::BF16 => 2u32,
        MatrixElem::S8 | MatrixElem::MxFp8 => 1u32,
        MatrixElem::TF32 | MatrixElem::F32 | MatrixElem::S32 | MatrixElem::U32 => 4u32,
        MatrixElem::F8E4M3
        | MatrixElem::F8E5M2
        | MatrixElem::U8
        | MatrixElem::NvFp4
        | MatrixElem::MxFp4 => {
            return Err(format!(
                "emit_direct_device_tensor_pipeline: unsupported MMA B elem {:?}",
                spec.b
            ));
        }
    };
    let a_access_mode = match pipeline.a_load {
        TileAsyncLoadKind::DirectDeviceTensor { access_mode } => access_mode,
        _ => seismic_schedule::AccessMode::Default,
    };
    let b_access_mode = match pipeline.b_load {
        TileAsyncLoadKind::DirectDeviceTensor { access_mode } => access_mode,
        _ => seismic_schedule::AccessMode::Default,
    };

    let batched_rank3 = batched_rank3_layout(node);
    let is_batched_rank3 = batched_rank3.is_some();
    let a_is_reshaped_rank3 = !is_batched_rank3
        && env
            .ctx
            .abi
            .tensor_extents
            .get(&stage.a_tensor)
            .is_some_and(|e| e.len() == 3)
        && env
            .ctx
            .abi
            .tensor_extents
            .get(&stage.b_tensor)
            .is_some_and(|e| e.len() == 2);
    let a_is_batched_mg = batched_rank3.as_ref().is_some_and(|b3| b3.a_group_axis == 1);
    let a_is_batched_gn = batched_rank3.as_ref().is_some_and(|b3| b3.a_group_axis == 0);
    let (m_ext, n_ext, k_ext) =
        resolve_mma_extents(b, node, stage.a_tensor, stage.b_tensor, env)?;
    let a_stride = resolve_rank2_row_stride_mode(
        b,
        stage.a_tensor,
        k_ext,
        a_elem_bytes,
        a_is_reshaped_rank3,
        a_is_batched_mg,
        a_is_batched_gn,
        env,
        "emit_direct_device_tensor_pipeline",
    )?;
    let b_stride = resolve_rank2_row_stride_mode(
        b,
        stage.b_tensor,
        k_ext,
        b_elem_bytes,
        false,
        batched_rank3.is_some_and(|layout| layout.b_group_axis == 1),
        batched_rank3.is_some_and(|layout| layout.b_group_axis == 0),
        env,
        "emit_direct_device_tensor_pipeline",
    )?;
    let global_m = m_ext.runtime;
    let global_n = n_ext.runtime;
    let global_k = k_ext.runtime;
    let exact_m = m_ext.static_val.is_some_and(|v| v % eff_tile_m == 0);
    let exact_n = n_ext.static_val.is_some_and(|v| v % eff_tile_n == 0);
    let exact_k = k_ext.static_val.is_some_and(|v| v % eff_tile_k == 0);

    let raw_a_base = env.buf_base(b, stage.a_tensor)?;
    let raw_b_base = env.buf_base(b, stage.b_tensor)?;
    let a_base = if let Some(ref b3) = batched_rank3 {
        offset_batched_rank3_base(
            b,
            raw_a_base,
            stage.a_tensor,
            b3.a_group_axis,
            a_elem_bytes,
            None,
            None,
            env,
        )?
    } else {
        raw_a_base
    };
    let b_base = if let Some(ref b3) = batched_rank3 {
        offset_batched_rank3_base(
            b,
            raw_b_base,
            stage.b_tensor,
            b3.b_group_axis,
            b_elem_bytes,
            None,
            b3.b_group_expr.as_ref(),
            env,
        )?
    } else {
        raw_b_base
    };

    let _tid = b.tid_x();
    let zero_u = b.const_u32(0);
    let (raw_cta_m, raw_cta_n) = decode_mma_cta_mn(b, n_ext, eff_tile_n, env);
    let (cta_m, cta_n) = apply_cta_swizzle_mn(
        b,
        raw_cta_m,
        raw_cta_n,
        m_ext,
        n_ext,
        eff_tile_m,
        eff_tile_n,
        env,
    );
    let tile_m_origin = b.mul_u32(cta_m, b.const_u32(eff_tile_m));
    let tile_n_origin = b.mul_u32(cta_n, b.const_u32(eff_tile_n));

    let (warps_m, warps_n) = match pipeline.warp_split {
        WarpRoleSplit::Uniform { warps_m, warps_n } => (warps_m.max(1), warps_n.max(1)),
        WarpRoleSplit::ProducerConsumer {
            warps_m, warps_n, ..
        } => (warps_m.max(1), warps_n.max(1)),
    };
    let sg = SubgroupGeom::from_builder(b);
    let warp_id = match spec.scope {
        MatrixAtomScope::Threadgroup { .. } => zero_u,
        _ => b.subgroup_id(),
    };
    let (warp_m, warp_n) = if warps_m == 1 {
        (zero_u, warp_id)
    } else if warps_n == 1 {
        (warp_id, zero_u)
    } else if warps_n.is_power_of_two() {
        (
            b.shr_u32(warp_id, b.const_u32(warps_n.trailing_zeros())),
            b.and_u32(warp_id, b.const_u32(warps_n - 1)),
        )
    } else {
        let wn_u = b.const_u32(warps_n);
        (
            b.cvt_u64_to_u32(b.div_u64(
                b.cvt_u32_to_u64(warp_id),
                b.const_u64(u64::from(warps_n)),
            )),
            b.rem_u32(warp_id, wn_u),
        )
    };

    let m_passes = m_slices.div_ceil(warps_m).max(1);
    let n_passes = n_slices.div_ceil(warps_n).max(1);

    let warp_m_slice = |b: &B, mp: u32| -> B::U32 {
        let base = mp * warps_m;
        if warps_m == 1 {
            b.const_u32(base)
        } else if base == 0 {
            warp_m
        } else {
            b.add_u32(warp_m, b.const_u32(base))
        }
    };
    let warp_n_slice = |b: &B, np: u32| -> B::U32 {
        let base = np * warps_n;
        if warps_n == 1 {
            b.const_u32(base)
        } else if base == 0 {
            warp_n
        } else {
            b.add_u32(warp_n, b.const_u32(base))
        }
    };

    let mut accs = Vec::with_capacity((m_passes * n_passes) as usize);
    for _ in 0..(m_passes * n_passes) {
        accs.push(b.mma_zero(spec)?);
    }

    // Hoist 64-bit per-warp A row base pointers, B col base pointers, and valid extents
    // outside the K-loop (zero address multiplication per K-step, zero u32 stride overflow).
    // Include explicit fragment-ownership guards (`ms < m_slices`, `ns < n_slices`) so idle
    // participant subgroups never issue OOB MMA steps or race with adjacent CTAs' global stores.
    let ownership = pipeline.fragment_ownership();
    let a_row_stride_bytes64 = a_stride.bytes64;
    let b_row_stride_bytes64 = b_stride.bytes64;
    let a_row_stride_elems = a_stride.elems_u32;
    let b_row_stride_elems = b_stride.elems_u32;
    let mut a_row_bases = Vec::with_capacity(m_passes as usize);
    let mut a_rem_ms = Vec::with_capacity(m_passes as usize);
    let mut a_in_bounds = Vec::with_capacity(m_passes as usize);
    for mp in 0..m_passes {
        let ms = warp_m_slice(b, mp);
        let row_start = b.add_u32(tile_m_origin, b.mul_u32(ms, b.const_u32(mma_m)));
        let in_m_slice = if ownership.pass_needs_m_guard(mp) {
            Some(b.cmp_u32(SimtCmp::Lt, ms, b.const_u32(ownership.m_slices)))
        } else {
            None
        };
        let in_m_global = if exact_m && in_m_slice.is_none() {
            None
        } else {
            Some(b.cmp_u32(SimtCmp::Lt, row_start, global_m))
        };
        let in_m = match (in_m_slice, in_m_global) {
            (Some(ps), Some(pg)) => Some(b.and_pred(ps, pg)),
            (Some(ps), None) => Some(ps),
            (None, Some(pg)) => Some(pg),
            (None, None) => None,
        };
        let safe_row = match in_m {
            Some(p) => b.selp_u32(row_start, zero_u, p),
            None => row_start,
        };
        let rem_m = match in_m {
            Some(p) => {
                let diff = b.sub_u32(global_m, safe_row);
                b.selp_u32(diff, zero_u, p)
            }
            None => b.const_u32(mma_m),
        };
        let row_delta = mul_simt64(b, SimtVal64::U32(safe_row), a_row_stride_bytes64)?;
        let row_base = b.add_base_u64(a_base, row_delta.into_u64(b));
        a_row_bases.push(row_base);
        a_rem_ms.push(rem_m);
        a_in_bounds.push(in_m);
    }

    let mut b_col_bases = Vec::with_capacity(n_passes as usize);
    let mut b_rem_ns = Vec::with_capacity(n_passes as usize);
    let mut b_in_bounds = Vec::with_capacity(n_passes as usize);
    for np in 0..n_passes {
        let ns = warp_n_slice(b, np);
        let col_start = b.add_u32(tile_n_origin, b.mul_u32(ns, b.const_u32(mma_n)));
        let in_n_slice = if ownership.pass_needs_n_guard(np) {
            Some(b.cmp_u32(SimtCmp::Lt, ns, b.const_u32(ownership.n_slices)))
        } else {
            None
        };
        let in_n_global = if exact_n && in_n_slice.is_none() {
            None
        } else {
            Some(b.cmp_u32(SimtCmp::Lt, col_start, global_n))
        };
        let in_n = match (in_n_slice, in_n_global) {
            (Some(ps), Some(pg)) => Some(b.and_pred(ps, pg)),
            (Some(ps), None) => Some(ps),
            (None, Some(pg)) => Some(pg),
            (None, None) => None,
        };
        let safe_col = match in_n {
            Some(p) => b.selp_u32(col_start, zero_u, p),
            None => col_start,
        };
        let rem_n = match in_n {
            Some(p) => {
                let diff = b.sub_u32(global_n, safe_col);
                b.selp_u32(diff, zero_u, p)
            }
            None => b.const_u32(mma_n),
        };
        let col_delta = mul_simt64(b, SimtVal64::U32(safe_col), b_row_stride_bytes64)?;
        let col_base = b.add_base_u64(b_base, col_delta.into_u64(b));
        b_col_bases.push(col_base);
        b_rem_ns.push(rem_n);
        b_in_bounds.push(in_n);
    }

    // Tight zero-SMEM, zero-barrier K-loop streaming directly from device tensors.
    let k_tiles = ceil_div_const_u32(b, k_ext, eff_tile_k);
    let step_u = b.const_u32(eff_tile_k);
    b.for_loop_u32(zero_u, k_tiles, b.const_u32(1), None, |b, tile_idx| {
        let k_off = b.mul_u32(tile_idx, step_u);
        for ks in 0..k_substeps {
            let k_cur = if ks == 0 {
                k_off
            } else {
                b.add_u32(k_off, b.const_u32(ks * mma_k))
            };
            let k_sub_in_bounds = if !exact_k && ks > 0 {
                Some(b.cmp_u32(SimtCmp::Lt, k_cur, global_k))
            } else {
                None
            };
            let a_k_bytes = b.mul_wide_u32(k_cur, b.const_u32(a_elem_bytes));
            let b_k_bytes = b.mul_wide_u32(k_cur, b.const_u32(b_elem_bytes));
            let mma_k_u = b.const_u32(mma_k);
            for mp in 0..m_passes {
                let a_op = MmaOperand::DeviceTensorTile {
                    base: a_row_bases[mp as usize],
                    byte_offset: a_k_bytes,
                    rows: a_rem_ms[mp as usize],
                    cols: mma_k_u,
                    row_stride_elems: a_row_stride_elems,
                    transpose: false,
                    elem_dtype: spec.a,
                    access_mode: a_access_mode,
                };
                for np in 0..n_passes {
                    let b_op = MmaOperand::DeviceTensorTile {
                        base: b_col_bases[np as usize],
                        byte_offset: b_k_bytes,
                        rows: b_rem_ns[np as usize],
                        cols: mma_k_u,
                        row_stride_elems: b_row_stride_elems,
                        transpose: true,
                        elem_dtype: spec.b,
                        access_mode: b_access_mode,
                    };
                    let idx = (mp * n_passes + np) as usize;
                    let emit_one = |b: &B| -> Result<(), String> {
                        let _ = b.mma_step(spec, &a_op, &b_op, accs[idx].clone(), None)?;
                        Ok(())
                    };
                    let guard = match (a_in_bounds[mp as usize], b_in_bounds[np as usize]) {
                        (Some(pm), Some(pn)) => Some(b.and_pred(pm, pn)),
                        (Some(pm), None) => Some(pm),
                        (None, Some(pn)) => Some(pn),
                        (None, None) => None,
                    };
                    let guard = match (guard, k_sub_in_bounds) {
                        (Some(g), Some(pk)) => Some(b.and_pred(g, pk)),
                        (Some(g), None) => Some(g),
                        (None, Some(pk)) => Some(pk),
                        (None, None) => None,
                    };
                    if let Some(pred) = guard {
                        b.if_else(pred, emit_one, |_| Ok(()))?;
                    } else {
                        emit_one(b)?;
                    }
                }
            }
        }
        Ok(())
    })?;

    // Epilogue: predicated masked global store (or shared store for fused consumers).
    for out in &node.outputs {
        match out.residency {
            ValueResidency::Shared { smem_offset, .. } => {
                let out_smem = alloc_dedicated_mma_shared_out(
                    b,
                    env,
                    out.val,
                    smem_offset,
                    eff_tile_m,
                    eff_tile_n,
                    spec.acc,
                )?;
                emit_mma_store_shared_epilogue(
                    b,
                    spec,
                    ownership,
                    eff_tile_m,
                    eff_tile_n,
                    out_smem,
                    &accs,
                    &warp_m_slice,
                    &warp_n_slice,
                    false,
                )?;
                env.insert_coupled_mma_tile(
                    out.val,
                    out_smem,
                    eff_tile_m,
                    eff_tile_n,
                    spec.acc,
                );
            }
            ValueResidency::Global(tid_out) => {
                if let Some(body) = ordered_output_body(node, pipeline)? {
                    emit_mma_output_body(
                        b, node, env, spec, ownership, eff_tile_m, eff_tile_n, pipeline,
                        &accs, &warp_m_slice, &warp_n_slice, tile_m_origin, tile_n_origin,
                        global_m, global_n, body, env.block_dim_x(b), None,
                    )?;
                    continue;
                }
                let out_dtype = env
                    .ctx
                    .abi
                    .tensor_dtypes
                    .get(&tid_out)
                    .copied()
                    .unwrap_or(DType::F32);
                let out_elem_bytes = env.ctx.elem_bytes(tid_out)?;
                let elem_bytes_u = b.const_u32(out_elem_bytes);
                let (out_base, global_row_stride_bytes64) = resolve_mma_output_base_and_row_stride(
                    b,
                    node,
                    tid_out,
                    n_ext,
                    out_elem_bytes,
                    env,
                    "emit_direct_device_tensor_pipeline",
                )?;
                if !mma_direct_store_matches_out_dtype(spec.acc, out_dtype) {
                    if mma_converting_store_supported(spec.acc, out_dtype) {
                        let lane = b.subgroup_lane_id();
                        emit_mma_converting_global_store(
                            b,
                            env,
                            spec,
                            out_dtype,
                            &accs,
                            ownership,
                            warp_m,
                            warp_n,
                            lane,
                            sg.size(),
                            &warp_m_slice,
                            &warp_n_slice,
                            tile_m_origin,
                            tile_n_origin,
                            global_m,
                            global_n,
                            out_base,
                            global_row_stride_bytes64,
                        )?;
                        continue;
                    }
                    return Err(format!(
                        "emit_direct_device_tensor_pipeline: unsupported accumulator {:?} -> output dtype {:?}",
                        spec.acc, out_dtype
                    ));
                }
                let global_row_stride_bytes = global_row_stride_bytes64.into_u64(b);
                for mp in 0..m_passes {
                    let ms = warp_m_slice(b, mp);
                    let warp_m_origin =
                        b.add_u32(tile_m_origin, b.mul_u32(ms, b.const_u32(mma_m)));
                    let warp_valid_m = a_rem_ms[mp as usize];
                    let safe_m = match a_in_bounds[mp as usize] {
                        Some(p) => b.selp_u32(warp_m_origin, zero_u, p),
                        None => warp_m_origin,
                    };
                    let row_byte_delta =
                        mul_simt64(b, SimtVal64::U32(safe_m), global_row_stride_bytes64)?;
                    let c_row_base = b.add_base_u64(out_base, row_byte_delta.into_u64(b));
                    for np in 0..n_passes {
                        let ns = warp_n_slice(b, np);
                        let warp_n_origin =
                            b.add_u32(tile_n_origin, b.mul_u32(ns, b.const_u32(mma_n)));
                        let warp_valid_n = b_rem_ns[np as usize];
                        let idx = (mp * n_passes + np) as usize;
                        let emit_store = |b: &B| -> Result<(), String> {
                            let c_warp_base = b.add_base_u64(
                                c_row_base,
                                b.mul_wide_u32(warp_n_origin, elem_bytes_u),
                            );
                            b.mma_store_global_masked(
                                spec,
                                &accs[idx],
                                c_warp_base,
                                zero_u,
                                global_row_stride_bytes,
                                warp_valid_m,
                                warp_valid_n,
                            )
                        };
                        let guard = match (a_in_bounds[mp as usize], b_in_bounds[np as usize]) {
                            (Some(pm), Some(pn)) => Some(b.and_pred(pm, pn)),
                            (Some(pm), None) => Some(pm),
                            (None, Some(pn)) => Some(pn),
                            (None, None) => None,
                        };
                        if let Some(pred) = guard {
                            b.if_else(pred, emit_store, |_| Ok(()))?;
                        } else {
                            emit_store(b)?;
                        }
                    }
                }
            }
            ValueResidency::Register => {
                return Err(format!(
                    "emit_direct_device_tensor_pipeline (direct): cannot emit unstaged ValueResidency::Register output edge {:?} (must be staged to Shared or Global)",
                    out.val
                ));
            }
        }
    }
    Ok(())
}

/// SM120+ 1-CTA TMA Producer/Consumer warp-specialized pipeline driven by
/// [`TilePipelineSpec`] (`TileAsyncLoadKind::TmaBulk2D` + `WarpRoleSplit::ProducerConsumer`).
pub(super) fn emit_tma_producer_consumer_pipeline<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    stage: &DoubleBufferedTileStage,
    pipeline: &TilePipelineSpec,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    if !b.supports_tma_warp_spec() {
        return Err("TMA warp-specialized prefill requires SM120+ PTX backend".to_string());
    }
    if !stage.spec.is_block_scaled() || stage.a_needs_e2m1_quant {
        return Err(
            "TMA warp-specialized prefill requires native block-scaled NVFP4 A & B".to_string(),
        );
    }
    use seismic_schedule::planning::contract::ResidentOperandPath;
    let (a_geom, a_ppsb) = match stage
        .a_resident
        .and_then(|g| ResidentOperandPath::classify(&g).map(|p| (g, p)))
    {
        Some((g, ResidentOperandPath::Mma16Fp4 { packets_per_sb })) => (g, packets_per_sb),
        _ => {
            return Err(
                "TMA warp-specialized prefill requires ResidentMma16 A operand".to_string(),
            );
        }
    };
    let (b_geom, b_ppsb) = match stage
        .b_resident
        .and_then(|g| ResidentOperandPath::classify(&g).map(|p| (g, p)))
    {
        Some((g, ResidentOperandPath::Mma16Fp4 { packets_per_sb })) => (g, packets_per_sb),
        _ => {
            return Err(
                "TMA warp-specialized prefill requires ResidentMma16 B operand".to_string(),
            );
        }
    };
    if a_ppsb != b_ppsb || !a_ppsb.is_power_of_two() {
        return Err(format!(
            "TMA warp-spec requires matching power-of-2 packets_per_sb, got A={a_ppsb}, B={b_ppsb}"
        ));
    }
    let packets_per_sb = a_ppsb;
    let a_row_groups = u32::try_from(a_geom.row_groups)
        .map_err(|_| "A row_groups exceeds u32".to_string())?;
    let b_row_groups = u32::try_from(b_geom.row_groups)
        .map_err(|_| "B row_groups exceeds u32".to_string())?;
    if a_row_groups % packets_per_sb != 0 || b_row_groups % packets_per_sb != 0 {
        return Err(format!(
            "TMA warp-spec requires row_groups divisible by packets_per_sb ({packets_per_sb})"
        ));
    }

    let sg = SubgroupGeom::from_builder(b);
    let stage_count = u32::from(pipeline.stage_count.max(2));
    let block_threads = env.state.borrow().block_dim_x.unwrap_or(384);
    if block_threads < 256 || block_threads % 128 != 0 {
        return Err(format!(
            "TMA warp-spec requires block_threads >= 256 and multiple of 128 (warpgroup), got {block_threads}"
        ));
    }
    let WarpRoleSplit::ProducerConsumer {
        producer_warps,
        consumer_warps: num_consumer_warps,
        warps_m,
        warps_n,
        producer_regs,
        consumer_regs,
    } = pipeline.warp_split
    else {
        return Err(format!(
            "TMA warp-spec requires WarpRoleSplit::ProducerConsumer in TilePipelineSpec, got {:?}",
            pipeline.warp_split
        ));
    };
    if warps_m == 0 || warps_n == 0 || warps_m * warps_n != num_consumer_warps {
        return Err(format!(
            "TMA warp-spec invalid consumer warp grid {warps_m}x{warps_n} for {num_consumer_warps} consumer warps"
        ));
    }
    let producer_threads = producer_warps * sg.size();

    let mma_m = stage.spec.m.max(1);
    let mma_n = stage.spec.n.max(1);
    let mma_k = stage.spec.k.max(1);
    let (eff_tile_m, eff_tile_n, eff_tile_k) = verified_pipeline_tiles(
        stage,
        Some(pipeline),
        &stage.spec,
        "emit_tma_producer_consumer_pipeline",
    )?;
    if eff_tile_m % 16 != 0 || eff_tile_n % 16 != 0 {
        return Err(format!(
            "TMA warp-spec requires tile_m/tile_n multiples of 16 and tile_k multiple of {mma_k}, got {}x{}x{}",
            eff_tile_m, eff_tile_n, eff_tile_k
        ));
    }
    let (a_code_tma_ord, a_scale_tma_ord) = match &pipeline.a_load {
        TileAsyncLoadKind::TmaBulk2D {
            code_tma_desc_ordinal,
            scale_tma_desc_ordinal: Some(scale_ord),
            ..
        } => (usize::from(*code_tma_desc_ordinal), usize::from(*scale_ord)),
        other => {
            return Err(format!(
                "TMA warp-spec requires TileAsyncLoadKind::TmaBulk2D with scale descriptor for A, got {other:?}"
            ));
        }
    };
    let (b_code_tma_ord, b_scale_tma_ord) = match &pipeline.b_load {
        TileAsyncLoadKind::TmaBulk2D {
            code_tma_desc_ordinal,
            scale_tma_desc_ordinal: Some(scale_ord),
            ..
        } => (usize::from(*code_tma_desc_ordinal), usize::from(*scale_ord)),
        other => {
            return Err(format!(
                "TMA warp-spec requires TileAsyncLoadKind::TmaBulk2D with scale descriptor for B, got {other:?}"
            ));
        }
    };

    let k_substeps = eff_tile_k / mma_k;
    if k_substeps == 0 || k_substeps > packets_per_sb || packets_per_sb % k_substeps != 0 {
        return Err(format!(
            "TMA warp-spec requires k_substeps ({k_substeps}) dividing packets_per_sb ({packets_per_sb})"
        ));
    }
    let a_cta_tiles16 = eff_tile_m / 16;
    let b_cta_tiles16 = eff_tile_n / 16;
    let geom_code_substep_bytes = u32::try_from(a_geom.tile_rows)
        .map_err(|_| "TMA warp-spec A tile_rows exceeds u32".to_string())?
        .saturating_mul(a_geom.code_bytes_per_block);
    let planned_a_code_stage_bytes = pipeline_smem_stage_bytes(
        &pipeline.smem_layout,
        SMEM_SLOT_PIPELINE_A_CODE,
        u32::from(pipeline.stage_count.max(1)),
    );
    let code_tile_bytes = if planned_a_code_stage_bytes > 0
        && a_cta_tiles16 > 0
        && planned_a_code_stage_bytes % a_cta_tiles16 == 0
    {
        planned_a_code_stage_bytes / a_cta_tiles16
    } else {
        k_substeps * geom_code_substep_bytes
    };
    let code_substep_stride = (code_tile_bytes / k_substeps.max(1)).max(geom_code_substep_bytes);
    let code_pkt_shift: u32 = if code_tile_bytes <= 1024 {
        7
    } else if code_tile_bytes <= 2048 {
        6
    } else {
        return Err(format!(
            "TMA warp-spec code_tile_bytes ({code_tile_bytes}) exceeds 2048B TMA boxDim limit"
        ));
    };
    let scale_tile_bytes = 16 * packets_per_sb * 4;
    let sb_scale_elems = scale_tile_bytes / 4;
    if sb_scale_elems > 256 || !sb_scale_elems.is_power_of_two() {
        return Err(format!(
            "TMA warp-spec sb_scale_elems ({sb_scale_elems}) must be a power of 2 <= 256"
        ));
    }
    let ppsb_shift = packets_per_sb.trailing_zeros();
    let sb_scale_shift = sb_scale_elems.trailing_zeros();

    let m_slices = eff_tile_m / mma_m;
    let n_slices = eff_tile_n / mma_n;
    if m_slices % warps_m != 0 || n_slices % warps_n != 0 {
        return Err(format!(
            "TMA warp-spec requires m_slices ({m_slices}) % warps_m ({warps_m}) == 0 and n_slices ({n_slices}) % warps_n ({warps_n}) == 0"
        ));
    }
    let m_passes = m_slices / warps_m;
    let n_passes = n_slices / warps_n;
    if n_passes % 2 != 0 {
        return Err(format!(
            "TMA warp-spec paired B-load requires even n_passes, got {n_passes}"
        ));
    }
    let n_pairs = n_passes / 2;

    let a_code_stage_bytes = a_cta_tiles16 * code_tile_bytes;
    let b_code_stage_bytes = b_cta_tiles16 * code_tile_bytes;
    let a_scale_stage_bytes = a_cta_tiles16 * scale_tile_bytes;
    let b_scale_stage_bytes = b_cta_tiles16 * scale_tile_bytes;
    let tx_bytes =
        a_code_stage_bytes + a_scale_stage_bytes + b_code_stage_bytes + b_scale_stage_bytes;

    let (m_ext, n_ext, k_ext) =
        resolve_mma_extents(b, node, stage.a_tensor, stage.b_tensor, env)?;
    let k_tiles = ceil_div_const_u32(b, k_ext, eff_tile_k);
    let global_m = m_ext.runtime;
    let global_n = n_ext.runtime;

    let tma_slots = solve_cta_smem_slots(
        b,
        env,
        "contract_pipeline_tma_warp_spec",
        &[
            (
                SMEM_SLOT_PIPELINE_A_CODE,
                SMEM_ALIGN_TMA_TILE,
                a_code_stage_bytes * stage_count,
            ),
            (
                SMEM_SLOT_PIPELINE_B_CODE,
                SMEM_ALIGN_TMA_TILE,
                b_code_stage_bytes * stage_count,
            ),
            (
                SMEM_SLOT_PIPELINE_A_SCALE,
                SMEM_ALIGN_TMA_TILE,
                a_scale_stage_bytes * stage_count,
            ),
            (
                SMEM_SLOT_PIPELINE_B_SCALE,
                SMEM_ALIGN_TMA_TILE,
                b_scale_stage_bytes * stage_count,
            ),
            (
                SMEM_SLOT_PIPELINE_MBAR_FULL,
                SMEM_ALIGN_TMA_MBAR_FULL,
                stage_count * 8,
            ),
            (
                SMEM_SLOT_PIPELINE_MBAR_EMPTY,
                SMEM_ALIGN_TMA_MBAR_EMPTY,
                stage_count * 8,
            ),
        ],
    )?;
    let smem_a_code = tma_slots[0];
    let smem_b_code = tma_slots[1];
    let smem_a_scale = tma_slots[2];
    let smem_b_scale = tma_slots[3];
    let mbar_full = tma_slots[4];
    let mbar_empty = tma_slots[5];

    let tid = b.tid_x();
    let zero_u = b.const_u32(0);
    let one_u = b.const_u32(1);

    let is_cta_leader = b.cmp_u32(SimtCmp::Eq, tid, zero_u);
    b.if_else(
        is_cta_leader,
        |b| {
            for s in 0..stage_count {
                let off = b.const_u32(s * 8);
                b.mbarrier_init(b.add_u32(mbar_full, off), 1)?;
                b.mbarrier_init(b.add_u32(mbar_empty, off), num_consumer_warps)?;
            }
            Ok(())
        },
        |_| Ok(()),
    )?;
    b.fence_proxy_async_shared_cta()?;
    b.barrier();

    let grid_m_opt = m_ext.static_val.map(|v| v.div_ceil(eff_tile_m));
    let grid_n_opt = n_ext.static_val.map(|v| v.div_ceil(eff_tile_n));
    let grid_m_u = ceil_div_const_u32(b, m_ext, eff_tile_m);
    let grid_n_u = ceil_div_const_u32(b, n_ext, eff_tile_n);
    let total_tiles_u = match (grid_m_opt, grid_n_opt) {
        (Some(gm), Some(gn)) => b.const_u32(gm.saturating_mul(gn)),
        _ => b.mul_u32(grid_m_u, grid_n_u),
    };
    let persistent_grid = env
        .ctx
        .policy.persistent_sm_count
        .or_else(|| match pipeline.cta_swizzle {
            CtaSwizzlePolicy::SerpentineM {
                persistent_sm_count,
                ..
            } => persistent_sm_count,
            _ => None,
        })
        .map(|sms| {
            let sms = sms.max(1);
            match (grid_m_opt, grid_n_opt) {
                (Some(gm), Some(gn)) => sms.min(gm.saturating_mul(gn).max(1)),
                _ => sms,
            }
        });
    let group_m: u32 = match (pipeline.cta_swizzle, grid_m_opt, grid_n_opt) {
        (
            CtaSwizzlePolicy::SerpentineM { group_m, .. },
            Some(grid_m),
            Some(grid_n),
        ) if group_m > 1
            && group_m.is_power_of_two()
            && grid_m >= group_m
            && grid_m % group_m == 0
            && grid_n >= 4 =>
        {
            group_m
        }
        _ => 1,
    };

    let decode_tile_coords = |b: &B, tile_pid: Option<B::U32>| -> (B::U32, B::U32) {
        if let Some(pid) = tile_pid {
            if let (Some(grid_n), true) = (grid_n_opt, group_m > 1) {
                let g_shift = b.const_u32(group_m.trailing_zeros());
                let g_mask = b.const_u32(group_m - 1);
                let group_sz = group_m * grid_n;
                let (group_id, pid_in_g) = if group_sz.is_power_of_two() {
                    (
                        b.shr_u32(pid, b.const_u32(group_sz.trailing_zeros())),
                        b.and_u32(pid, b.const_u32(group_sz - 1)),
                    )
                } else {
                    let gs_u = b.const_u32(group_sz);
                    (
                        b.cvt_u64_to_u32(b.div_u64(
                            b.cvt_u32_to_u64(pid),
                            b.const_u64(u64::from(group_sz)),
                        )),
                        b.rem_u32(pid, gs_u),
                    )
                };
                let swz_m = b.or_u32(b.shl_u32(group_id, g_shift), b.and_u32(pid_in_g, g_mask));
                let swz_n_raw = b.shr_u32(pid_in_g, g_shift);
                let odd_group = b.cmp_u32(SimtCmp::Ne, b.and_u32(group_id, one_u), zero_u);
                let rev_n = b.sub_u32(b.const_u32(grid_n - 1), swz_n_raw);
                (swz_m, b.selp_u32(rev_n, swz_n_raw, odd_group))
            } else if let Some(grid_n) = grid_n_opt {
                if grid_n.is_power_of_two() {
                    (
                        b.shr_u32(pid, b.const_u32(grid_n.trailing_zeros())),
                        b.and_u32(pid, b.const_u32(grid_n - 1)),
                    )
                } else {
                    let gn_u = b.const_u32(grid_n);
                    (
                        b.cvt_u64_to_u32(b.div_u64(
                            b.cvt_u32_to_u64(pid),
                            b.const_u64(u64::from(grid_n)),
                        )),
                        b.rem_u32(pid, gn_u),
                    )
                }
            } else {
                (
                    b.cvt_u64_to_u32(b.div_u64(
                        b.cvt_u32_to_u64(pid),
                        b.cvt_u32_to_u64(grid_n_u),
                    )),
                    b.rem_u32(pid, grid_n_u),
                )
            }
        } else {
            let (raw_cta_m, raw_cta_n) = decode_mma_cta_mn(b, n_ext, eff_tile_n, env);
            if let (Some(grid_n), true) = (grid_n_opt, group_m > 1) {
                let g_shift = b.const_u32(group_m.trailing_zeros());
                let g_mask = b.const_u32(group_m - 1);
                let group_id = b.shr_u32(raw_cta_m, g_shift);
                let m_in_group = b.and_u32(raw_cta_m, g_mask);
                let pid_in_group =
                    b.add_u32(b.mul_u32(m_in_group, b.const_u32(grid_n)), raw_cta_n);
                let swz_m = b.or_u32(
                    b.shl_u32(group_id, g_shift),
                    b.and_u32(pid_in_group, g_mask),
                );
                let swz_n_raw = b.shr_u32(pid_in_group, g_shift);
                let odd_group = b.cmp_u32(SimtCmp::Ne, b.and_u32(group_id, one_u), zero_u);
                let rev_n = b.sub_u32(b.const_u32(grid_n - 1), swz_n_raw);
                (swz_m, b.selp_u32(rev_n, swz_n_raw, odd_group))
            } else {
                (raw_cta_m, raw_cta_n)
            }
        }
    };

    let tile_m_u = b.const_u32(eff_tile_m);
    let tile_n_u = b.const_u32(eff_tile_n);
    let stage_count_u = b.const_u32(stage_count);
    let stage_mask_u = b.const_u32(stage_count - 1);
    let advance_stage_and_phase = |b: &B, st: B::U32, phase: B::U32| {
        let next_raw = b.add_u32(st, one_u);
        let (next_stage, wrapped) = if stage_count.is_power_of_two() {
            let ns = b.and_u32(next_raw, stage_mask_u);
            let w = b.cmp_u32(SimtCmp::Eq, ns, zero_u);
            (ns, w)
        } else {
            let w = b.cmp_u32(SimtCmp::Eq, next_raw, stage_count_u);
            let ns = b.selp_u32(zero_u, next_raw, w);
            (ns, w)
        };
        let flipped = b.xor_u32(phase, one_u);
        b.assign_u32(st, next_stage);
        b.assign_u32(phase, b.selp_u32(flipped, phase, wrapped));
    };
    let k_substeps_u = b.const_u32(k_substeps);

    let is_producer_wg = b.cmp_u32(SimtCmp::Lt, tid, b.const_u32(producer_threads));
    b.if_else(
        is_producer_wg,
        |b| {
            b.set_max_nreg_dec(producer_regs)?;
            let is_warp0 = b.cmp_u32(SimtCmp::Lt, tid, b.const_u32(sg.size()));
            b.if_else(
                is_warp0,
                |b| {
                    let p_elect = b.elect_one_sync()?;
                    let tma_a_code = b.load_tma_desc(a_code_tma_ord)?;
                    let tma_a_scale = b.load_tma_desc(a_scale_tma_ord)?;
                    let tma_b_code = b.load_tma_desc(b_code_tma_ord)?;
                    let tma_b_scale = b.load_tma_desc(b_scale_tma_ord)?;
                    let write_stage = b.alloc_u32(zero_u);
                    let phase_empty = b.alloc_u32(one_u);
                    let c3 = b.const_u32(3);

                    let emit_producer_tile =
                        |b: &B, tile_pid: Option<B::U32>| -> Result<(), String> {
                            let (cta_m, cta_n) = decode_tile_coords(b, tile_pid);
                            let cta_m_tile16 =
                                b.shr_u32(b.mul_u32(cta_m, tile_m_u), b.const_u32(4));
                            let cta_n_tile16 =
                                b.shr_u32(b.mul_u32(cta_n, tile_n_u), b.const_u32(4));
                            let kb_idx = b.alloc_u32(zero_u);
                            b.for_loop_u32(zero_u, k_tiles, one_u, None, |b, _tile_idx| {
                                let mbar_off = b.shl_u32(write_stage, c3);
                                b.mbarrier_wait_parity(
                                    b.add_u32(mbar_empty, mbar_off),
                                    phase_empty,
                                )?;
                                let mbar_f = b.add_u32(mbar_full, mbar_off);
                                b.mbarrier_arrive_expect_tx(mbar_f, tx_bytes, p_elect)?;
                                let c0_code = b.shl_u32(kb_idx, b.const_u32(code_pkt_shift));
                                let sb = b.shr_u32(kb_idx, b.const_u32(ppsb_shift));
                                let c0_scale = b.shl_u32(sb, b.const_u32(sb_scale_shift));
                                let dst_ac = b.add_u32(
                                    smem_a_code,
                                    b.mul_u32(write_stage, b.const_u32(a_code_stage_bytes)),
                                );
                                let dst_as = b.add_u32(
                                    smem_a_scale,
                                    b.mul_u32(write_stage, b.const_u32(a_scale_stage_bytes)),
                                );
                                let dst_bc = b.add_u32(
                                    smem_b_code,
                                    b.mul_u32(write_stage, b.const_u32(b_code_stage_bytes)),
                                );
                                let dst_bs = b.add_u32(
                                    smem_b_scale,
                                    b.mul_u32(write_stage, b.const_u32(b_scale_stage_bytes)),
                                );
                                b.cp_async_bulk_tensor_2d(
                                    dst_ac,
                                    tma_a_code,
                                    c0_code,
                                    cta_m_tile16,
                                    mbar_f,
                                    p_elect,
                                )?;
                                b.cp_async_bulk_tensor_2d(
                                    dst_as,
                                    tma_a_scale,
                                    c0_scale,
                                    cta_m_tile16,
                                    mbar_f,
                                    p_elect,
                                )?;
                                b.cp_async_bulk_tensor_2d(
                                    dst_bc,
                                    tma_b_code,
                                    c0_code,
                                    cta_n_tile16,
                                    mbar_f,
                                    p_elect,
                                )?;
                                b.cp_async_bulk_tensor_2d(
                                    dst_bs,
                                    tma_b_scale,
                                    c0_scale,
                                    cta_n_tile16,
                                    mbar_f,
                                    p_elect,
                                )?;
                                advance_stage_and_phase(b, write_stage, phase_empty);
                                b.assign_u32(kb_idx, b.add_u32(kb_idx, k_substeps_u));
                                Ok(())
                            })
                        };
                    if let Some(p_grid) = persistent_grid {
                        b.for_loop_u32(
                            b.ctaid_x(),
                            total_tiles_u,
                            b.const_u32(p_grid),
                            None,
                            |b, pid| emit_producer_tile(b, Some(pid)),
                        )
                    } else {
                        emit_producer_tile(b, None)
                    }
                },
                |_| Ok(()),
            )
        },
        |b| {
            b.set_max_nreg_inc(consumer_regs)?;
            let p_warp_elect = b.elect_one_sync()?;
            let c_tid = b.sub_u32(tid, b.const_u32(producer_threads));
            let c_warp_id = sg.subgroup_id(b, c_tid);
            let lane = sg.lane_id(b, c_tid);
            let lane_row0 = b.shr_u32(lane, b.const_u32(2));
            let lane_t = b.and_u32(lane, b.const_u32(3));
            let lane_16b = b.shl_u32(lane, b.const_u32(4));

            let (warp_m, warp_n) = if warps_m == 1 {
                (zero_u, c_warp_id)
            } else if warps_n == 1 {
                (c_warp_id, zero_u)
            } else if warps_n.is_power_of_two() {
                (
                    b.shr_u32(c_warp_id, b.const_u32(warps_n.trailing_zeros())),
                    b.and_u32(c_warp_id, b.const_u32(warps_n - 1)),
                )
            } else {
                let wn_u = b.const_u32(warps_n);
                (
                    b.cvt_u64_to_u32(b.div_u64(
                        b.cvt_u32_to_u64(c_warp_id),
                        b.const_u64(u64::from(warps_n)),
                    )),
                    b.rem_u32(c_warp_id, wn_u),
                )
            };
            let warp_n_contig_base = if warps_n > 1 {
                b.mul_u32(warp_n, b.const_u32(n_passes))
            } else {
                zero_u
            };
            let warp_t_base = if warps_n > 1 {
                b.mul_u32(warp_n, b.const_u32(n_pairs))
            } else {
                zero_u
            };

            let fr_stride_u = b.const_u32(packets_per_sb * 4);
            let fr_a_off = b.mul_u32(
                b.or_u32(b.shl_u32(lane_row0, one_u), b.and_u32(lane_t, one_u)),
                fr_stride_u,
            );
            let fr_b0_off = b.mul_u32(b.shl_u32(lane_row0, one_u), fr_stride_u);

            let mut a_mp_code_offs = Vec::with_capacity(m_passes as usize);
            let mut a_mp_scale_offs = Vec::with_capacity(m_passes as usize);
            for mp in 0..m_passes {
                let base = mp * warps_m;
                let ms = if warps_m == 1 {
                    b.const_u32(base)
                } else if base == 0 {
                    warp_m
                } else {
                    b.add_u32(warp_m, b.const_u32(base))
                };
                a_mp_code_offs.push(b.add_u32(
                    b.mul_u32(ms, b.const_u32(code_tile_bytes)),
                    lane_16b,
                ));
                a_mp_scale_offs.push(b.add_u32(
                    b.mul_u32(ms, b.const_u32(scale_tile_bytes)),
                    fr_a_off,
                ));
            }
            let mut b_p_code_offs = Vec::with_capacity(n_pairs as usize);
            let mut b_p_scale_offs = Vec::with_capacity(n_pairs as usize);
            for p in 0..n_pairs {
                let pt = if warps_n == 1 {
                    b.const_u32(p)
                } else if p == 0 {
                    warp_t_base
                } else {
                    b.add_u32(warp_t_base, b.const_u32(p))
                };
                b_p_code_offs.push(b.add_u32(
                    b.mul_u32(pt, b.const_u32(code_tile_bytes)),
                    lane_16b,
                ));
                b_p_scale_offs.push(b.add_u32(
                    b.mul_u32(pt, b.const_u32(scale_tile_bytes)),
                    fr_b0_off,
                ));
            }

            let read_stage = b.alloc_u32(zero_u);
            let phase_full = b.alloc_u32(zero_u);
            let c3 = b.const_u32(3);
            let ppsb_mask_u = b.const_u32(packets_per_sb - 1);
            let preload_a = 5 * m_passes <= 3 * n_passes;

            let emit_consumer_tile = |b: &B, tile_pid: Option<B::U32>| -> Result<(), String> {
                let (cta_m, cta_n) = decode_tile_coords(b, tile_pid);
                let tile_m_origin = b.mul_u32(cta_m, tile_m_u);
                let tile_n_origin = b.mul_u32(cta_n, tile_n_u);
                let mut accs = Vec::with_capacity((m_passes * n_passes) as usize);
                for _ in 0..(m_passes * n_passes) {
                    accs.push(b.mma_zero(&stage.spec)?);
                }
                let kb_idx = b.alloc_u32(zero_u);

                b.for_loop_u32(zero_u, k_tiles, one_u, None, |b, _tile_idx| {
                    let mbar_off = b.shl_u32(read_stage, c3);
                    b.mbarrier_wait_parity(b.add_u32(mbar_full, mbar_off), phase_full)?;
                    let ac_stage = b.add_u32(
                        smem_a_code,
                        b.mul_u32(read_stage, b.const_u32(a_code_stage_bytes)),
                    );
                    let as_stage = b.add_u32(
                        smem_a_scale,
                        b.mul_u32(read_stage, b.const_u32(a_scale_stage_bytes)),
                    );
                    let bc_stage = b.add_u32(
                        smem_b_code,
                        b.mul_u32(read_stage, b.const_u32(b_code_stage_bytes)),
                    );
                    let bs_stage = b.add_u32(
                        smem_b_scale,
                        b.mul_u32(read_stage, b.const_u32(b_scale_stage_bytes)),
                    );

                    let within_base_bytes = if k_substeps < packets_per_sb {
                        Some(b.shl_u32(b.and_u32(kb_idx, ppsb_mask_u), b.const_u32(2)))
                    } else {
                        None
                    };
                    let scale_ks_byte_off = |b: &B, ks: u32| -> B::U32 {
                        match within_base_bytes {
                            Some(wb) if ks == 0 => wb,
                            Some(wb) => b.add_u32(wb, b.const_u32(ks * 4)),
                            None => b.const_u32(ks * 4),
                        }
                    };
                    let vec4_scales = k_substeps == 4 && packets_per_sb == 4;
                    let a_scales_vec4: Option<Vec<[B::U32; 4]>> = vec4_scales.then(|| {
                        (0..m_passes)
                            .map(|mp| {
                                b.ld_shared_u32x4(b.add_u32(as_stage, a_mp_scale_offs[mp as usize]))
                            })
                            .collect()
                    });
                    let b_scales_vec4: Option<Vec<([B::U32; 4], [B::U32; 4])>> = vec4_scales.then(|| {
                        (0..n_pairs)
                            .map(|p| {
                                let s0 = b.add_u32(bs_stage, b_p_scale_offs[p as usize]);
                                (
                                    b.ld_shared_u32x4(s0),
                                    b.ld_shared_u32x4(b.add_u32(s0, fr_stride_u)),
                                )
                            })
                            .collect()
                    });

                    let load_a_mp = |b: &B, mp: u32, ks: u32| -> ([B::U32; 4], B::U32) {
                        let c_base = b.add_u32(ac_stage, a_mp_code_offs[mp as usize]);
                        let c_off = if ks == 0 {
                            c_base
                        } else {
                            b.add_u32(c_base, b.const_u32(ks * code_substep_stride))
                        };
                        let frags = b.ld_shared_u32x4(c_off);
                        let sfa = if let Some(ref v) = a_scales_vec4 {
                            v[mp as usize][ks as usize]
                        } else {
                            let s_base = b.add_u32(as_stage, a_mp_scale_offs[mp as usize]);
                            b.ld_shared_u32(b.add_u32(s_base, scale_ks_byte_off(b, ks)))
                        };
                        (frags, sfa)
                    };
                    let load_b_pair =
                        |b: &B, p: u32, ks: u32| -> (([B::U32; 2], B::U32), ([B::U32; 2], B::U32)) {
                            let c_base = b.add_u32(bc_stage, b_p_code_offs[p as usize]);
                            let c_off = if ks == 0 {
                                c_base
                            } else {
                                b.add_u32(c_base, b.const_u32(ks * code_substep_stride))
                            };
                            let [w0, w1, w2, w3] = b.ld_shared_u32x4(c_off);
                            let (sfb0, sfb1) = if let Some(ref v) = b_scales_vec4 {
                                let (ref s0, ref s1) = v[p as usize];
                                (s0[ks as usize], s1[ks as usize])
                            } else {
                                let s_base = b.add_u32(bs_stage, b_p_scale_offs[p as usize]);
                                let s0_off = b.add_u32(s_base, scale_ks_byte_off(b, ks));
                                (
                                    b.ld_shared_u32(s0_off),
                                    b.ld_shared_u32(b.add_u32(s0_off, fr_stride_u)),
                                )
                            };
                            (([w0, w2], sfb0), ([w1, w3], sfb1))
                        };

                    if preload_a {
                        let load_all_a = |b: &B, ks: u32| -> Vec<([B::U32; 4], B::U32)> {
                            (0..m_passes).map(|mp| load_a_mp(b, mp, ks)).collect()
                        };
                        let mut a_cur = load_all_a(b, 0);
                        let mut b_cur = load_b_pair(b, 0, 0);
                        for ks in 0..k_substeps {
                            for p in 0..n_pairs {
                                let (a_next, b_next) = if p + 1 < n_pairs {
                                    (None, Some(load_b_pair(b, p + 1, ks)))
                                } else if ks + 1 < k_substeps {
                                    (Some(load_all_a(b, ks + 1)), Some(load_b_pair(b, 0, ks + 1)))
                                } else {
                                    (None, None)
                                };
                                let ((ref b_even, sfb_even), (ref b_odd, sfb_odd)) = b_cur;
                                let b_even_op = MmaOperand::OpaqueFragment(
                                    b.mma_pack_fragment(MmaFragRole::B, stage.spec.b, b_even)?,
                                );
                                let b_odd_op = MmaOperand::OpaqueFragment(
                                    b.mma_pack_fragment(MmaFragRole::B, stage.spec.b, b_odd)?,
                                );
                                for mp in 0..m_passes {
                                    let (ref a_frags, sfa) = a_cur[mp as usize];
                                    let a_op = MmaOperand::OpaqueFragment(
                                        b.mma_pack_fragment(MmaFragRole::A, stage.spec.a, a_frags)?,
                                    );
                                    let _ = b.mma_step(
                                        &stage.spec,
                                        &a_op,
                                        &b_even_op,
                                        accs[(mp * n_passes + 2 * p) as usize].clone(),
                                        Some(MmaScaleOperand::for_spec(&stage.spec, sfa, sfb_even)?),
                                    )?;
                                }
                                for mp in 0..m_passes {
                                    let (ref a_frags, sfa) = a_cur[mp as usize];
                                    let a_op = MmaOperand::OpaqueFragment(
                                        b.mma_pack_fragment(MmaFragRole::A, stage.spec.a, a_frags)?,
                                    );
                                    let _ = b.mma_step(
                                        &stage.spec,
                                        &a_op,
                                        &b_odd_op,
                                        accs[(mp * n_passes + 2 * p + 1) as usize].clone(),
                                        Some(MmaScaleOperand::for_spec(&stage.spec, sfa, sfb_odd)?),
                                    )?;
                                }
                                if let Some(bn) = b_next {
                                    b_cur = bn;
                                }
                                if let Some(an) = a_next {
                                    a_cur = an;
                                }
                            }
                        }
                    } else {
                        let load_all_b = |b: &B, ks: u32| -> Vec<_> {
                            (0..n_pairs).map(|p| load_b_pair(b, p, ks)).collect()
                        };
                        let mut b_cur = load_all_b(b, 0);
                        let mut a_cur = load_a_mp(b, 0, 0);
                        for ks in 0..k_substeps {
                            for mp in 0..m_passes {
                                let (a_next, b_next) = if mp + 1 < m_passes {
                                    (Some(load_a_mp(b, mp + 1, ks)), None)
                                } else if ks + 1 < k_substeps {
                                    (Some(load_a_mp(b, 0, ks + 1)), Some(load_all_b(b, ks + 1)))
                                } else {
                                    (None, None)
                                };
                                let (ref a_frags, sfa) = a_cur;
                                let a_op = MmaOperand::OpaqueFragment(
                                    b.mma_pack_fragment(MmaFragRole::A, stage.spec.a, a_frags)?,
                                );
                                for p in 0..n_pairs {
                                    let ((ref b_even, sfb_even), (ref b_odd, sfb_odd)) =
                                        b_cur[p as usize];
                                    let b_even_op = MmaOperand::OpaqueFragment(
                                        b.mma_pack_fragment(MmaFragRole::B, stage.spec.b, b_even)?,
                                    );
                                    let b_odd_op = MmaOperand::OpaqueFragment(
                                        b.mma_pack_fragment(MmaFragRole::B, stage.spec.b, b_odd)?,
                                    );
                                    let _ = b.mma_step(
                                        &stage.spec,
                                        &a_op,
                                        &b_even_op,
                                        accs[(mp * n_passes + 2 * p) as usize].clone(),
                                        Some(MmaScaleOperand::for_spec(&stage.spec, sfa, sfb_even)?),
                                    )?;
                                    let _ = b.mma_step(
                                        &stage.spec,
                                        &a_op,
                                        &b_odd_op,
                                        accs[(mp * n_passes + 2 * p + 1) as usize].clone(),
                                        Some(MmaScaleOperand::for_spec(&stage.spec, sfa, sfb_odd)?),
                                    )?;
                                }
                                if let Some(an) = a_next {
                                    a_cur = an;
                                }
                                if let Some(bn) = b_next {
                                    b_cur = bn;
                                }
                            }
                        }
                    }

                    b.mbarrier_arrive(b.add_u32(mbar_empty, mbar_off), p_warp_elect)?;
                    advance_stage_and_phase(b, read_stage, phase_full);
                    b.assign_u32(kb_idx, b.add_u32(kb_idx, k_substeps_u));
                    Ok(())
                })?;

                let exact_m = m_ext.static_val.is_some_and(|v| v % eff_tile_m == 0);
                let exact_n = n_ext.static_val.is_some_and(|v| v % eff_tile_n == 0);
                let cta_valid_m = if exact_m {
                    tile_m_u
                } else {
                    let vm = b.alloc_u32(zero_u);
                    let in_m = b.cmp_u32(SimtCmp::Lt, tile_m_origin, global_m);
                    b.if_else(
                        in_m,
                        |b| {
                            let rem = b.sub_u32(global_m, tile_m_origin);
                            let is_tail = b.cmp_u32(SimtCmp::Lt, rem, tile_m_u);
                            b.assign_u32(vm, b.selp_u32(rem, tile_m_u, is_tail));
                            Ok(())
                        },
                        |_| Ok(()),
                    )?;
                    vm
                };
                let cta_valid_n = if exact_n {
                    tile_n_u
                } else {
                    let vn = b.alloc_u32(zero_u);
                    let in_n = b.cmp_u32(SimtCmp::Lt, tile_n_origin, global_n);
                    b.if_else(
                        in_n,
                        |b| {
                            let rem = b.sub_u32(global_n, tile_n_origin);
                            let is_tail = b.cmp_u32(SimtCmp::Lt, rem, tile_n_u);
                            b.assign_u32(vn, b.selp_u32(rem, tile_n_u, is_tail));
                            Ok(())
                        },
                        |_| Ok(()),
                    )?;
                    vn
                };

                for edge in &node.outputs {
                    if let ValueResidency::Global(out_tensor) = &edge.residency {
                        let out_dtype = env
                            .ctx
                            .abi
                            .tensor_dtypes
                            .get(out_tensor)
                            .copied()
                            .unwrap_or(DType::F32);
                        let elem_bytes = env.ctx.elem_bytes(*out_tensor)?;
                        let elem_bytes_u = b.const_u32(elem_bytes);
                        let (out_base, global_row_stride_bytes64) =
                            resolve_mma_output_base_and_row_stride(
                                b,
                                node,
                                *out_tensor,
                                n_ext,
                                elem_bytes,
                                env,
                                "emit_tma_producer_consumer_pipeline",
                            )?;
                        if !mma_direct_store_matches_out_dtype(stage.spec.acc, out_dtype) {
                            if mma_converting_store_supported(stage.spec.acc, out_dtype) {
                                let tma_warp_m_slice = |b: &B, mp: u32| -> B::U32 {
                                    let base_m = mp * warps_m;
                                    if warps_m == 1 {
                                        b.const_u32(base_m)
                                    } else if base_m == 0 {
                                        warp_m
                                    } else {
                                        b.add_u32(warp_m, b.const_u32(base_m))
                                    }
                                };
                                let tma_warp_n_slice = |b: &B, np: u32| -> B::U32 {
                                    if warps_n == 1 {
                                        b.const_u32(np)
                                    } else if np == 0 {
                                        warp_n_contig_base
                                    } else {
                                        b.add_u32(warp_n_contig_base, b.const_u32(np))
                                    }
                                };
                                emit_mma_converting_global_store(
                                    b,
                                    env,
                                    &stage.spec,
                                    out_dtype,
                                    &accs,
                                    pipeline.fragment_ownership(),
                                    warp_m,
                                    warp_n,
                                    lane,
                                    sg.size(),
                                    &tma_warp_m_slice,
                                    &tma_warp_n_slice,
                                    tile_m_origin,
                                    tile_n_origin,
                                    global_m,
                                    global_n,
                                    out_base,
                                    global_row_stride_bytes64,
                                )?;
                                continue;
                            }
                            return Err(format!(
                                "emit_tma_producer_consumer_pipeline: unsupported accumulator {:?} -> output dtype {:?}",
                                stage.spec.acc, out_dtype
                            ));
                        }
                        let global_row_stride_bytes = global_row_stride_bytes64.into_u64(b);
                        for mp in 0..m_passes {
                            let base_m = mp * warps_m;
                            let ms = if warps_m == 1 {
                                b.const_u32(base_m)
                            } else if base_m == 0 {
                                warp_m
                            } else {
                                b.add_u32(warp_m, b.const_u32(base_m))
                            };
                            let warp_m_off = b.mul_u32(ms, b.const_u32(mma_m));
                            let warp_valid_m = if exact_m {
                                b.const_u32(mma_m)
                            } else {
                                let wvm = b.alloc_u32(zero_u);
                                let in_w = b.cmp_u32(SimtCmp::Lt, warp_m_off, cta_valid_m);
                                b.if_else(
                                    in_w,
                                    |b| {
                                        b.assign_u32(wvm, b.sub_u32(cta_valid_m, warp_m_off));
                                        Ok(())
                                    },
                                    |_| Ok(()),
                                )?;
                                wvm
                            };
                            let row_byte_delta = mul_simt64(
                                b,
                                SimtVal64::U32(b.add_u32(tile_m_origin, warp_m_off)),
                                global_row_stride_bytes64,
                            )?;
                            let c_row_base = b.add_base_u64(out_base, row_byte_delta.into_u64(b));
                            for np in 0..n_passes {
                                let ns = if warps_n == 1 {
                                    b.const_u32(np)
                                } else if np == 0 {
                                    warp_n_contig_base
                                } else {
                                    b.add_u32(warp_n_contig_base, b.const_u32(np))
                                };
                                let warp_n_off = b.mul_u32(ns, b.const_u32(mma_n));
                                let warp_valid_n = if exact_n {
                                    b.const_u32(mma_n)
                                } else {
                                    let wvn = b.alloc_u32(zero_u);
                                    let in_w = b.cmp_u32(SimtCmp::Lt, warp_n_off, cta_valid_n);
                                    b.if_else(
                                        in_w,
                                        |b| {
                                            b.assign_u32(wvn, b.sub_u32(cta_valid_n, warp_n_off));
                                            Ok(())
                                        },
                                        |_| Ok(()),
                                    )?;
                                    wvn
                                };
                                let c_warp_base = b.add_base_u64(
                                    c_row_base,
                                    b.mul_wide_u32(b.add_u32(tile_n_origin, warp_n_off), elem_bytes_u),
                                );
                                b.mma_store_global_masked(
                                    &stage.spec,
                                    &accs[(mp * n_passes + np) as usize],
                                    c_warp_base,
                                    zero_u,
                                    global_row_stride_bytes,
                                    warp_valid_m,
                                    warp_valid_n,
                                )?;
                            }
                        }
                    } else {
                        return Err(format!(
                            "emit_tma_producer_consumer_pipeline: unsupported output residency {:?} for {:?} (requires Global)",
                            edge.residency, edge.val
                        ));
                    }
                }
                Ok(())
            };

            if let Some(p_grid) = persistent_grid {
                b.for_loop_u32(
                    b.ctaid_x(),
                    total_tiles_u,
                    b.const_u32(p_grid),
                    None,
                    |b, pid| emit_consumer_tile(b, Some(pid)),
                )
            } else {
                emit_consumer_tile(b, None)
            }
        },
    )
}

// ---------------------------------------------------------------------------
// Generic PartitionedReduce lowering (driven purely by PartialMergeSpec)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ptx::{PtxArch, PtxEmitter};
    use seismic_operand::DecodePlacement;
    use seismic_schedule::scratch::LaunchLocalSmemLayout;
    use seismic_schedule::{EpilogueFusionPolicy, InlineDequantStage, ResultEdge};

    fn make_nvfp4_tma_recipe() -> (MatrixAtomSpec, ExecutableOperandRecipe) {
        let mma = super::test_device::sm120_nvfp4_atom();
        let fmt = OperandFormat::from_registry_name("nvfp4g16a4@mma16").expect("nvfp4g16a4@mma16");
        let recipe = ExecutableOperandRecipe::try_new(
            fmt,
            OperandView::DirectNative(MatrixElem::NvFp4),
            None,
            DecodePlacement::InRegister,
            Some(mma.clone()),
            None,
            vec![],
            false,
        )
        .expect("nvfp4 recipe");
        (mma, recipe)
    }

    fn run_tma_with_ordinals(
        a_code: usize,
        a_scale: usize,
        b_code: usize,
        b_scale: usize,
    ) -> Vec<String> {
        let (mma, recipe) = make_nvfp4_tma_recipe();
        let node = ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![],
                recipes: vec![(TensorId(0), recipe.clone()), (TensorId(1), recipe.clone())],
                tile_m: 128,
                tile_n: 128,
                tile_k: 128,
                stages: 4,
                use_cp_async: true,
                streaming_loads: false,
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
        let a_geom = recipe.format().resident_row_geometry(4096).ok();
        let stage = DoubleBufferedTileStage {
            spec: mma.clone(),
            a_tensor: TensorId(0),
            b_tensor: TensorId(1),
            tile_m: 128,
            tile_n: 128,
            tile_k: 128,
            stages: 4,
            use_cp_async: true,
            a_needs_e2m1_quant: false,
            a_planes: recipe.format().planes().cloned(),
            a_bytes_per_block: recipe.format().bytes_per_block(),
            a_elems_per_block: recipe.format().elems_per_block(),
            a_resident: a_geom,
            b_planes: recipe.format().planes().cloned(),
            b_bytes_per_block: recipe.format().bytes_per_block(),
            b_elems_per_block: recipe.format().elems_per_block(),
            b_resident: a_geom,
        };
        let pipeline = TilePipelineSpec {
            mma,
            tile_m: 128,
            tile_n: 128,
            tile_k: 128,
            k_substeps: 2,
            stage_count: 4,
            register_buffered_copy: false,
            a_load: TileAsyncLoadKind::TmaBulk2D {
                code_tma_desc_ordinal: a_code,
                scale_tma_desc_ordinal: Some(a_scale),
                stage_tx_bytes: 16384,
                box_elem_bytes: 4,
                scale_packets_per_sb: Some(4),
            },
            b_load: TileAsyncLoadKind::TmaBulk2D {
                code_tma_desc_ordinal: b_code,
                scale_tma_desc_ordinal: Some(b_scale),
                stage_tx_bytes: 16384,
                box_elem_bytes: 4,
                scale_packets_per_sb: Some(4),
            },
            a_dequant: InlineDequantStage::None,
            b_dequant: InlineDequantStage::None,
            warp_split: WarpRoleSplit::ProducerConsumer {
                producer_warps: 4,
                consumer_warps: 8,
                warps_m: 2,
                warps_n: 4,
                producer_regs: 40,
                consumer_regs: 232,
            },
            cta_swizzle: CtaSwizzlePolicy::None,
            smem_layout: LaunchLocalSmemLayout::default(),
            a_swizzle: None,
            b_swizzle: None,
            epilogue: EpilogueFusionPolicy::DirectStoreMasked,
            cpu_reg_tile: None,
        };
        let mut ctx = LoweringContext::default();
        ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
        ctx.abi.tensor_ordinals.insert(TensorId(1), 1);
        ctx.abi.tensor_ordinals.insert(TensorId(2), 2);
        ctx.abi.tensor_elem_bytes.insert(TensorId(2), 4);
        ctx.abi.m_extent = Some(4096);
        ctx.abi.n_extent = Some(4096);
        ctx.abi.k_extent = Some(4096);
        ctx.abi.block_dim_x = Some(384);
        let env = LowerEnv::<PtxEmitter>::new(&ctx);
        env.state.borrow_mut().block_dim_x = Some(384);
        let ptx_b = PtxEmitter::new(
            PtxArch::Sm120,
            "tma_ordinal_check",
            ctx.direct_launch_abi(),
        );
        emit_tma_producer_consumer_pipeline(&ptx_b, &node, &stage, &pipeline, &env)
            .expect("TMA pipeline emits");
        let ptx = ptx_b.finish();
        ptx.lines()
            .filter_map(|line| {
                let trimmed = line.trim();
                if trimmed.starts_with("mov.u64 ") && trimmed.contains("tma_desc_") {
                    trimmed
                        .split(',')
                        .nth(1)
                        .map(|rhs| rhs.trim().trim_end_matches(';').to_string())
                } else {
                    None
                }
            })
            .collect()
    }

    #[test]
    fn tma_pipeline_emits_exact_ordinals_from_spec() {
        // Matches `driver/pipeline.rs` (`a_load: code=0, scale=2`, `b_load: code=1, scale=3`).
        assert_eq!(
            run_tma_with_ordinals(0, 2, 1, 3),
            vec!["tma_desc_0", "tma_desc_2", "tma_desc_1", "tma_desc_3"]
        );
        // Non-default scrambled ordering must be honored verbatim.
        assert_eq!(
            run_tma_with_ordinals(3, 0, 2, 1),
            vec!["tma_desc_3", "tma_desc_0", "tma_desc_2", "tma_desc_1"]
        );
    }

    #[test]
    fn mma_pipelines_fail_closed_on_missing_extents_and_lower_dynamic_params() {
        let mma = super::test_device::dense_atom(
            16,
            8,
            16,
            MatrixElem::F16,
            MatrixElem::F16,
            MatrixElem::F32,
        );
        let node = ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![],
                recipes: vec![],
                tile_m: 32,
                tile_n: 32,
                tile_k: 32,
                stages: 2,
                use_cp_async: true,
                streaming_loads: false,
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
        let stage = DoubleBufferedTileStage {
            spec: mma,
            a_tensor: TensorId(0),
            b_tensor: TensorId(1),
            tile_m: 32,
            tile_n: 32,
            tile_k: 32,
            stages: 2,
            use_cp_async: true,
            a_needs_e2m1_quant: false,
            a_planes: None,
            a_bytes_per_block: 2,
            a_elems_per_block: 1,
            a_resident: None,
            b_planes: None,
            b_bytes_per_block: 2,
            b_elems_per_block: 1,
            b_resident: None,
        };

        // 1. Missing M/N/K must fail closed instead of fabricating tile_m / tile_n / tile_k*2.
        let mut missing_ctx = LoweringContext::default();
        missing_ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
        missing_ctx.abi.tensor_ordinals.insert(TensorId(1), 1);
        missing_ctx.abi.tensor_ordinals.insert(TensorId(2), 2);
        missing_ctx.abi.tensor_elem_bytes.insert(TensorId(2), 4);
        let missing_env = LowerEnv::<PtxEmitter>::new(&missing_ctx);
        let ptx_fail = PtxEmitter::new(
            PtxArch::Sm120,
            "missing_extents",
            missing_ctx.direct_launch_abi(),
        );
        let err = stage
            .emit(&ptx_fail, &node, &missing_env)
            .expect_err("missing M/N/K must fail closed");
        assert!(err.contains("cannot resolve MMA contraction"), "unexpected err: {err}");

        // 2. Dynamic M/N/K via `tensor_extents` (`SymExpr::Param`) + `param_words` emits runtime loads.
        let mut dyn_ctx = missing_ctx;
        dyn_ctx.abi.tensor_extents.insert(
            TensorId(0),
            vec![SymExpr::Param(ValId(10)), SymExpr::Param(ValId(12))],
        );
        dyn_ctx.abi.tensor_extents.insert(
            TensorId(1),
            vec![SymExpr::Param(ValId(11)), SymExpr::Param(ValId(12))],
        );
        dyn_ctx.abi.param_words.insert(ValId(10), 0);
        dyn_ctx.abi.param_words.insert(ValId(11), 1);
        dyn_ctx.abi.param_words.insert(ValId(12), 2);
        let dyn_env = LowerEnv::<PtxEmitter>::new(&dyn_ctx);
        let ptx_dyn = PtxEmitter::new(
            PtxArch::Sm120,
            "dynamic_extents",
            dyn_ctx.direct_launch_abi(),
        );
        stage
            .emit(&ptx_dyn, &node, &dyn_env)
            .expect("dynamic M/N/K via tensor_extents must lower cleanly");
        let ptx_text = ptx_dyn.finish();
        assert!(
            ptx_text.contains("ld.param.u32"),
            "dynamic MMA extents must emit runtime ld.param.u32:\n{ptx_text}"
        );
    }

    #[test]
    fn resolve_mma_extents_fails_closed_when_b_c_missing_instead_of_binding_a_axis0_as_k() {
        let a_tensor = TensorId(0);
        let b_tensor = TensorId(1);
        let c_tensor = TensorId(2);
        let node = ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![StmtId(1)],
                recipes: vec![],
                tile_m: 16,
                tile_n: 16,
                tile_k: 16,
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
                val: ValId(1),
                residency: ValueResidency::Global(c_tensor),
                consumers: vec![],
            }],
        };

        // Only A axis 0 is in extent_params and a source For loop exists; B/C extents and A's
        // 2D shape are missing. Must fail closed instead of binding A axis 0 or For.end as K!
        let mut ctx = LoweringContext::default();
        ctx.abi.m_extent = Some(16);
        ctx.abi.n_extent = Some(16);
        ctx.abi.extent_params.insert((a_tensor, 0), 0);
        ctx.index = std::mem::take(&mut ctx.index).into_builder().source_stmt(
            StmtId(1),
            Stmt::For {
                domain: WorkDomainId(0),
                axis: AxisId(0),
                start: SymExpr::Const(0),
                end: SymExpr::Const(16),
                step: SymExpr::Const(1),
                parallel: true,
                carries: vec![],
                body: Block {
                    scope: seismic_loop_ir::ControlScopeId(0),
                    domain: WorkDomainId(0),
                    params: vec![],
                    stmts: vec![],
                    yields: vec![],
                    local_scratches: Vec::new(),
                },
            },
        ).build();
        let env = LowerEnv::<PtxEmitter>::new(&ctx);
        let ptx_b = PtxEmitter::new(
            PtxArch::Sm120,
            "resolve_extents_fail_closed",
            ctx.direct_launch_abi(),
        );
        let err = match resolve_mma_extents(&ptx_b, &node, a_tensor, b_tensor, &env) {
            Ok(_) => panic!("missing K tensor_extents must fail closed instead of binding A axis 0 or For.end"),
            Err(e) => e,
        };
        assert!(
            err.contains("K extent"),
            "expected missing K extent error, got: {err}"
        );

        // Conflicting static K extents on A vs B must also fail closed.
        let mut conflict_ctx = LoweringContext::default();
        conflict_ctx
            .abi.tensor_extents
            .insert(a_tensor, vec![SymExpr::Const(16), SymExpr::Const(64)]);
        conflict_ctx
            .abi.tensor_extents
            .insert(b_tensor, vec![SymExpr::Const(32), SymExpr::Const(128)]);
        let conflict_env = LowerEnv::<PtxEmitter>::new(&conflict_ctx);
        let conflict_err = match resolve_mma_extents(&ptx_b, &node, a_tensor, b_tensor, &conflict_env) {
            Ok(_) => panic!("conflicting A/B K extents must fail closed"),
            Err(e) => e,
        };
        assert!(
            conflict_err.contains("ambiguous"),
            "expected ambiguous K extent error, got: {conflict_err}"
        );
    }

    #[test]
    fn resolve_mma_extents_uses_output_c_logical_mn_when_a_is_dynamic_larger_at_runtime() {
        // md548w #1: A[R, 64], B[32, 64], C[17, 32], logical rows 0..17, runtime R = 32.
        // `launch.rs` admits MMA because C matches loops 0..17 x 0..32.
        // `resolve_mma_extents` MUST use C's logical (17, 32) as the single authority for
        // (m_ext, n_ext) instead of A's runtime extent R (32), so tail MMA can never write
        // rows 17..31 past C's bounds.
        let a_tensor = TensorId(0);
        let b_tensor = TensorId(1);
        let c_tensor = TensorId(2);
        let node = ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![StmtId(1)],
                recipes: vec![],
                tile_m: 16,
                tile_n: 16,
                tile_k: 16,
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
                val: ValId(1),
                residency: ValueResidency::Global(c_tensor),
                consumers: vec![],
            }],
        };

        let mut ctx = LoweringContext::default();
        ctx.abi.tensor_extents.insert(
            a_tensor,
            vec![
                SymExpr::Extent {
                    tensor: a_tensor,
                    axis: 0,
                },
                SymExpr::Const(64),
            ],
        );
        ctx.abi.extent_params.insert((a_tensor, 0), 0);
        ctx.abi
            .tensor_extents
            .insert(b_tensor, vec![SymExpr::Const(32), SymExpr::Const(64)]);
        ctx.abi
            .tensor_extents
            .insert(c_tensor, vec![SymExpr::Const(17), SymExpr::Const(32)]);
        let env = LowerEnv::<PtxEmitter>::new(&ctx);
        let ptx_b = PtxEmitter::new(
            PtxArch::Sm120,
            "resolve_extents_c_authority",
            ctx.direct_launch_abi(),
        );
        let (m_ext, n_ext, k_ext) = resolve_mma_extents(&ptx_b, &node, a_tensor, b_tensor, &env)
            .expect("resolve_mma_extents must succeed using C[17, 32] authority");
        assert_eq!(
            m_ext.static_val,
            Some(17),
            "M extent must come from output C[17, 32], not dynamic A[R, 64] (which may be R=32 at runtime)"
        );
        assert_eq!(n_ext.static_val, Some(32));
        assert_eq!(k_ext.static_val, Some(64));

        // Conversely, statically smaller A[16, 64] against C[17, 32] must fail closed.
        let mut short_a_ctx = LoweringContext::default();
        short_a_ctx
            .abi
            .tensor_extents
            .insert(a_tensor, vec![SymExpr::Const(16), SymExpr::Const(64)]);
        short_a_ctx
            .abi
            .tensor_extents
            .insert(b_tensor, vec![SymExpr::Const(32), SymExpr::Const(64)]);
        short_a_ctx
            .abi
            .tensor_extents
            .insert(c_tensor, vec![SymExpr::Const(17), SymExpr::Const(32)]);
        let short_a_env = LowerEnv::<PtxEmitter>::new(&short_a_ctx);
        let err = match resolve_mma_extents(&ptx_b, &node, a_tensor, b_tensor, &short_a_env) {
            Ok(_) => panic!("statically smaller A[16, 64] vs C[17, 32] must fail closed"),
            Err(e) => e,
        };
        assert!(
            err.contains("smaller than output C M extent"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn direct_device_tensor_pipeline_uses_64bit_mul_wide_for_dynamic_k_strides() {
        let a_tensor = TensorId(0);
        let b_tensor = TensorId(1);
        let c_tensor = TensorId(2);
        let mut spec = super::test_device::dense_atom(
            16,
            8,
            16,
            MatrixElem::F16,
            MatrixElem::F16,
            MatrixElem::F32,
        );
        spec.layout = MatrixLayoutTransparency::OpaqueCooperative;
        let stage = DoubleBufferedTileStage {
            spec: spec.clone(),
            a_tensor,
            b_tensor,
            tile_m: 16,
            tile_n: 16,
            tile_k: 16,
            stages: 1,
            use_cp_async: false,
            a_needs_e2m1_quant: false,
            a_planes: None,
            a_bytes_per_block: 2,
            a_elems_per_block: 1,
            a_resident: None,
            b_planes: None,
            b_bytes_per_block: 2,
            b_elems_per_block: 1,
            b_resident: None,
        };
        let pipeline = TilePipelineSpec {
            mma: spec,
            tile_m: 16,
            tile_n: 16,
            tile_k: 16,
            k_substeps: 1,
            stage_count: 1,
            register_buffered_copy: false,
            a_load: TileAsyncLoadKind::DirectDeviceTensor {
                access_mode: seismic_schedule::AccessMode::Default,
            },
            b_load: TileAsyncLoadKind::DirectDeviceTensor {
                access_mode: seismic_schedule::AccessMode::Default,
            },
            a_dequant: InlineDequantStage::None,
            b_dequant: InlineDequantStage::None,
            warp_split: WarpRoleSplit::Uniform {
                warps_m: 1,
                warps_n: 1,
            },
            cta_swizzle: CtaSwizzlePolicy::None,
            smem_layout: LaunchLocalSmemLayout::default(),
            a_swizzle: None,
            b_swizzle: None,
            epilogue: EpilogueFusionPolicy::DirectStoreMasked,
            cpu_reg_tile: None,
        };
        let node = ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![],
                recipes: vec![],
                tile_m: 16,
                tile_n: 16,
                tile_k: 16,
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
                val: ValId(1),
                residency: ValueResidency::Global(c_tensor),
                consumers: vec![],
            }],
        };

        let mut ctx = LoweringContext::default();
        ctx.abi.tensor_ordinals.insert(a_tensor, 0);
        ctx.abi.tensor_ordinals.insert(b_tensor, 1);
        ctx.abi.tensor_ordinals.insert(c_tensor, 2);
        ctx.abi.tensor_elem_bytes.insert(a_tensor, 2);
        ctx.abi.tensor_elem_bytes.insert(b_tensor, 2);
        ctx.abi.tensor_elem_bytes.insert(c_tensor, 4);
        ctx.abi.tensor_extents.insert(
            a_tensor,
            vec![SymExpr::Param(ValId(10)), SymExpr::Param(ValId(12))],
        );
        ctx.abi.tensor_extents.insert(
            b_tensor,
            vec![SymExpr::Param(ValId(11)), SymExpr::Param(ValId(12))],
        );
        ctx.abi.param_words.insert(ValId(10), 0);
        ctx.abi.param_words.insert(ValId(11), 1);
        ctx.abi.param_words.insert(ValId(12), 2);
        let env = LowerEnv::<crate::msl::MslEmitter>::new(&ctx);
        let msl_b = crate::msl::MslEmitter::new(
            crate::msl::MslVersion::Metal4_0,
            "direct_tensor_64bit_strides",
            ctx.direct_launch_abi(),
        );
        emit_direct_device_tensor_pipeline(&msl_b, &node, &stage, &pipeline, &env)
            .expect("DirectDeviceTensor with dynamic K must lower cleanly");
        let msl = msl_b.finish();
        assert!(
            msl.contains("ulong(u32_") && msl.contains(") * ulong(u32_"),
            "dynamic K/N byte strides must use 64-bit mul_wide_u32 (ulong * ulong):\n{msl}"
        );
    }

    #[test]
    fn direct_device_tensor_supports_dynamic_pitched_bf16_stride_params() {
        let a_tensor = TensorId(0);
        let b_tensor = TensorId(1);
        let c_tensor = TensorId(2);
        let mut mma = super::test_device::dense_atom(
            32,
            32,
            32,
            MatrixElem::BF16,
            MatrixElem::BF16,
            MatrixElem::F32,
        );
        mma.layout = MatrixLayoutTransparency::OpaqueCooperative;
        let mut stage = DoubleBufferedTileStage {
            spec: mma.clone(),
            a_tensor,
            b_tensor,
            tile_m: 32,
            tile_n: 32,
            tile_k: 32,
            stages: 1,
            use_cp_async: false,
            a_needs_e2m1_quant: false,
            a_planes: None,
            a_bytes_per_block: 2,
            a_elems_per_block: 1,
            a_resident: None,
            b_planes: None,
            b_bytes_per_block: 2,
            b_elems_per_block: 1,
            b_resident: None,
        };
        let mut pipeline = TilePipelineSpec {
            mma,
            tile_m: 32,
            tile_n: 32,
            tile_k: 32,
            k_substeps: 1,
            stage_count: 1,
            register_buffered_copy: false,
            a_load: TileAsyncLoadKind::DirectDeviceTensor {
                access_mode: seismic_schedule::AccessMode::Default,
            },
            b_load: TileAsyncLoadKind::DirectDeviceTensor {
                access_mode: seismic_schedule::AccessMode::Default,
            },
            a_dequant: InlineDequantStage::None,
            b_dequant: InlineDequantStage::None,
            warp_split: WarpRoleSplit::Uniform {
                warps_m: 1,
                warps_n: 1,
            },
            cta_swizzle: CtaSwizzlePolicy::None,
            smem_layout: LaunchLocalSmemLayout::default(),
            a_swizzle: None,
            b_swizzle: None,
            epilogue: EpilogueFusionPolicy::DirectStoreMasked,
            cpu_reg_tile: None,
        };
        let node = ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![],
                recipes: vec![],
                tile_m: 32,
                tile_n: 32,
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
                val: ValId(1),
                residency: ValueResidency::Global(c_tensor),
                consumers: vec![],
            }],
        };

        let mut ctx = LoweringContext::default();
        ctx.abi.tensor_ordinals.insert(a_tensor, 0);
        ctx.abi.tensor_ordinals.insert(b_tensor, 1);
        ctx.abi.tensor_ordinals.insert(c_tensor, 2);
        ctx.abi.tensor_elem_bytes.insert(a_tensor, 2);
        ctx.abi.tensor_elem_bytes.insert(b_tensor, 2);
        ctx.abi.tensor_elem_bytes.insert(c_tensor, 2);
        ctx.abi.tensor_dtypes.insert(a_tensor, DType::BF16);
        ctx.abi.tensor_dtypes.insert(b_tensor, DType::BF16);
        ctx.abi.tensor_dtypes.insert(c_tensor, DType::BF16);
        ctx.abi.tensor_extents.insert(
            a_tensor,
            vec![SymExpr::Const(512), SymExpr::Const(4096)],
        );
        ctx.abi.tensor_extents.insert(
            b_tensor,
            vec![SymExpr::Const(16384), SymExpr::Const(4096)],
        );
        ctx.abi.tensor_extents.insert(
            c_tensor,
            vec![SymExpr::Const(512), SymExpr::Const(16384)],
        );
        // Simulate `compile_bridge` populating dynamic 64-bit `stride_params`
        // for external tensors, including output `TensorId(2)`.
        ctx.abi.stride_params.insert((a_tensor, 0), 0);
        ctx.abi.stride_params.insert((b_tensor, 0), 2);
        ctx.abi.stride_params.insert((c_tensor, 0), 4);

        let env = LowerEnv::<crate::msl::MslEmitter>::new(&ctx);
        let msl_b = crate::msl::MslEmitter::new(
            crate::msl::MslVersion::Metal4_0,
            "direct_tensor_bf16_pitched",
            ctx.direct_launch_abi(),
        );
        emit_direct_device_tensor_pipeline(&msl_b, &node, &stage, &pipeline, &env)
            .expect("DirectDeviceTensor with dynamic pitched stride_params must lower cleanly");
        let msl = msl_b.finish();
        assert!(
            msl.contains("metal::tensor<device"),
            "Metal 4.0 NAX DirectDeviceTensor must emit metal::tensor<device:\n{msl}"
        );
        assert!(
            !msl.contains("threadgroup "),
            "DirectDeviceTensor must allocate 0 B TG-SRAM:\n{msl}"
        );
        assert!(msl.contains("metal::execution_simdgroup>"));
        let simdgroups = std::num::NonZeroU8::new(4).unwrap();
        stage.spec.scope = MatrixAtomScope::Threadgroup { simdgroups };
        pipeline.mma = stage.spec.clone();
        let env = LowerEnv::<crate::msl::MslEmitter>::new(&ctx);
        let grouped = crate::msl::MslEmitter::new(
            crate::msl::MslVersion::Metal4_0,
            "cooperative_bf16_pitched",
            ctx.direct_launch_abi(),
        );
        grouped.set_kernel_meta(crate::KernelMeta {
            block_threads: 128,
            min_ctas_per_sm: 1,
            required_min_ctas_per_sm: 0,
            required_subgroup_size: Some(32),
            max_smem_bytes: 0,
            pdl_policy: crate::PdlPolicy::disabled(),
        });
        emit_direct_device_tensor_pipeline(&grouped, &node, &stage, &pipeline, &env).unwrap();
        let grouped = grouped.finish();
        assert!(grouped.contains("metal::execution_simdgroups<4>>"));
        for source in [&msl, &grouped] {
            assert!(source.contains("bfloat(float(nax_acc_"), "{source}");
            assert!(source.contains(".get_multidimensional_index("));
            assert!(!source.contains("threadgroup "));
        }
    }

    #[test]
    fn prefill_operand_and_row_global_scales_use_64bit_cta_base_rebasing() {
        // 1. Dynamic Interleaved PrefillOperandStage must rebase CTA base in 64-bit
        //    (mul.wide.u32 / add.u64), never narrowing CTA origin * row_stride via u32.
        let ptx_b = PtxEmitter::new(
            PtxArch::Sm120,
            "prefill_interleaved_64bit",
            crate::DirectLaunchAbi::new(1, 2),
        );
        let base = ptx_b.load_buf_base(0);
        let cta_row_origin = ptx_b.mul_u32(ptx_b.ctaid_y(), ptx_b.const_u32(64));
        let global_rows = ResolvedExtent {
            runtime: ptx_b.load_param_u32(0),
            static_val: None,
        };
        let k_limit = ResolvedExtent {
            runtime: ptx_b.load_param_u32(1),
            static_val: None,
        };
        let op = PrefillOperandStage::new(
            &ptx_b,
            "a_dyn",
            base,
            true,
            cta_row_origin,
            global_rows,
            64,
            64,
            64,
            k_limit,
            1,
            false,
            2,
            false,
            64,
            1,
            2,
            None,
            None,
        )
        .expect("dynamic Interleaved PrefillOperandStage builds cleanly");
        op.emit_stage_copy(
            &ptx_b,
            ptx_b.tid_x(),
            128,
            None,
            ptx_b.const_u32(0),
            ResolvedExtent {
                runtime: ptx_b.const_u32(0),
                static_val: Some(0),
            },
            SimtVal64::Const(0),
            None,
        )
        .expect("dynamic Interleaved emit_stage_copy lowers cleanly");
        let ptx = ptx_b.finish();
        assert!(
            ptx.contains("mul.wide.u32") && ptx.contains("add.u64"),
            "dynamic PrefillOperandStage must rebase CTA base with 64-bit mul.wide.u32 + add.u64:\n{ptx}"
        );

        // 2. Block-scaled NVFP4 prefill with F16 A activation quantization
        //    (`row_global_scales`) must rebase `a_base` in 64-bit for `tile_m_origin * a_row_bytes`.
        let a_tensor = TensorId(0);
        let b_tensor = TensorId(1);
        let c_tensor = TensorId(2);
        let spec = super::test_device::sm120_nvfp4_atom();
        let stage = DoubleBufferedTileStage {
            spec,
            a_tensor,
            b_tensor,
            tile_m: 16,
            tile_n: 16,
            tile_k: 64,
            stages: 2,
            use_cp_async: false,
            a_needs_e2m1_quant: true,
            a_planes: None,
            a_bytes_per_block: 2,
            a_elems_per_block: 1,
            a_resident: None,
            b_planes: None,
            b_bytes_per_block: 36,
            b_elems_per_block: 64,
            b_resident: None,
        };
        let node = ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![],
                recipes: vec![],
                tile_m: 16,
                tile_n: 16,
                tile_k: 64,
                stages: 2,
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
                val: ValId(1),
                residency: ValueResidency::Global(c_tensor),
                consumers: vec![],
            }],
        };
        let mut ctx = LoweringContext::default();
        ctx.abi.tensor_ordinals.insert(a_tensor, 0);
        ctx.abi.tensor_ordinals.insert(b_tensor, 1);
        ctx.abi.tensor_ordinals.insert(c_tensor, 2);
        ctx.abi.tensor_elem_bytes.insert(a_tensor, 2);
        ctx.abi.tensor_dtypes.insert(a_tensor, DType::F16);
        ctx.abi.tensor_elem_bytes.insert(b_tensor, 1);
        ctx.abi.tensor_elem_bytes.insert(c_tensor, 4);
        ctx.abi.tensor_extents.insert(
            a_tensor,
            vec![SymExpr::Param(ValId(10)), SymExpr::Param(ValId(12))],
        );
        ctx.abi.tensor_extents.insert(
            b_tensor,
            vec![SymExpr::Param(ValId(11)), SymExpr::Param(ValId(12))],
        );
        ctx.abi.param_words.insert(ValId(10), 0);
        ctx.abi.param_words.insert(ValId(11), 1);
        ctx.abi.param_words.insert(ValId(12), 2);
        let env = LowerEnv::<PtxEmitter>::new(&ctx);
        let ptx_gs = PtxEmitter::new(
            PtxArch::Sm120,
            "row_global_scales_64bit",
            ctx.direct_launch_abi(),
        );
        stage
            .emit(&ptx_gs, &node, &env)
            .expect("NVFP4 prefill with dynamic K and row_global_scales lowers cleanly");
        let ptx_gs_src = ptx_gs.finish();
        assert!(
            ptx_gs_src.contains("mul.wide.u32") && ptx_gs_src.contains("add.u64"),
            "row_global_scales must rebase a_base with 64-bit mul.wide.u32 + add.u64:\n{ptx_gs_src}"
        );
        // Dynamic MMA output row stride (elem_bytes=4) is computed in 64-bit via
        // `mul.wide.u32` and passed directly to `mma_store_global_masked` with 64-bit
        // row addressing (`mul.lo.u64` + `add.u64`).
        assert!(
            ptx_gs_src.matches("add.u64").count() >= 4,
            "expected 64-bit base rebasing (add.u64) for tile_a, tile_b, row_global_scales, and output:\n{ptx_gs_src}"
        );
        assert!(
            ptx_gs_src.contains("mul.lo.u64"),
            "expected 64-bit row stride multiply (`mul.lo.u64`) in mma_store_global_masked:\n{ptx_gs_src}"
        );
    }

    #[test]
    fn staged_group_offsets_use_physical_dense_and_packed_strides() {
        use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};

        let tensor = TensorId(0);
        let group = PureExpr::Const(ReferenceScalar::U32(1));
        for (name, shape, group_axis, bytes, expected) in [
            // F16 [M,G,K]: select group 1, then step over all three groups.
            ("f16", [2, 3, 6], 1, 2, 12 + 36),
            // One packed Q8 matrix has 16 rows of 32 codes and a
            // separately aligned 16-byte scale plane per row.
            ("q8g32s@rows16", [2, 16, 32], 0, 1, 16 * 48),
        ] {
            let fmt = OperandFormat::from_registry_name(name).unwrap();
            let mut ctx = LoweringContext::default();
            ctx.abi.tensor_extents.insert(tensor, shape.map(SymExpr::Const).to_vec());
            let env = LowerEnv::<CpuSimdEmitter>::new(&ctx);
            let b = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "grouped_matrix");
            let base = offset_batched_rank3_base(
                &b, b.load_buf_base(0), tensor, group_axis, bytes, Some(&fmt), Some(&group), &env,
            ).unwrap();
            let (pitch, _) = dense_stage_pitch(&b, &env, tensor, Some(&fmt), Some(group_axis), bytes).unwrap();
            let offset = pitch.map_or_else(|| b.const_u32(0), |stride| stride.low_u32(&b));
            let word = b.ld_global_u32(base, offset, false);
            b.st_global_u32(b.load_buf_base(1), b.const_u32(0), word);
            let mut mem = CpuExecMemory::new();
            let mut input = vec![0; expected + 4];
            input[expected..].copy_from_slice(&42u32.to_le_bytes());
            mem.set_bytes(0, input);
            mem.set_bytes(1, vec![0; 4]);
            b.execute_active(&mut mem, &CpuExecParams::default(), 1).unwrap();
            assert_eq!(mem.read_u32(1, 0).unwrap(), 42, "{name}");
        }
    }

    #[test]
    fn physical_k_bytes_simt64_widens_before_ceil_add_no_u32_wrap() {
        use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
        use crate::ptx::{PtxArch, PtxEmitter};

        // 1. Live in-process SIMD VM verification at K = u32::MAX, epb = 32, bpb = 18:
        //    Old u32 `add_u32(u32::MAX, 31)` wrapped to 30 -> 30 >> 5 == 0 blocks!
        //    64-bit widened ceil_div must yield exact `ceil(u32::MAX / 32) * 18 = 2_415_919_104`.
        let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "phys_k_u32_max");
        let out_base = cpu.load_buf_base(0);
        let k_dyn = cpu.load_param_u32(0);
        let k_ext = ResolvedExtent {
            runtime: k_dyn,
            static_val: None,
        };
        let bytes64 = physical_k_bytes_simt64(&cpu, k_ext, 32, 18).into_u64(&cpu);
        let lo = cpu.cvt_u64_to_u32(bytes64);
        let hi = cpu.cvt_u64_to_u32(cpu.div_u64(bytes64, cpu.const_u64(1u64 << 32)));
        cpu.st_global_u32(out_base, cpu.const_u32(0), lo);
        cpu.st_global_u32(out_base, cpu.const_u32(4), hi);

        let mut mem = CpuExecMemory::new();
        mem.set_bytes(0, vec![0u8; 8]);
        let mut params = CpuExecParams::default();
        params.u32_params.insert(0, u32::MAX);
        cpu.execute(&mut mem, &params)
            .expect("physical_k_bytes_simt64 VM execute");
        let got_lo = mem.read_u32(0, 0).unwrap();
        let got_hi = mem.read_u32(0, 1).unwrap();
        let got = (u64::from(got_hi) << 32) | u64::from(got_lo);
        let expected = u64::from(u32::MAX).div_ceil(32) * 18;
        assert_eq!(
            got, expected,
            "physical_k_bytes_simt64 must not wrap u32::MAX + (epb - 1)"
        );

        // 2. PTX codegen verification: widens K to u64 before adding epb - 1.
        let ptx_b = PtxEmitter::new(
            PtxArch::Sm120,
            "phys_k_ptx_64bit",
            crate::DirectLaunchAbi::new(0, 1),
        );
        let k_p = ptx_b.load_param_u32(0);
        let _ = physical_k_bytes_simt64(
            &ptx_b,
            ResolvedExtent {
                runtime: k_p,
                static_val: None,
            },
            32,
            18,
        )
        .into_u64(&ptx_b);
        let ptx = ptx_b.finish();
        assert!(
            ptx.contains("cvt.u64.u32") && ptx.contains("add.u64") && ptx.contains("div.u64"),
            "physical_k_bytes_simt64 must widen to u64 before ceil add:\n{ptx}"
        );
        assert!(
            !ptx.contains("add.u32"),
            "physical_k_bytes_simt64 must not perform 32-bit add_u32 on K:\n{ptx}"
        );
    }

    #[test]
    fn mma_store_global_masked_uses_64bit_mul_wide_u32_row_stride_no_wrap() {
        use crate::ptx::{PtxArch, PtxEmitter};

        let ptx_b = PtxEmitter::new(
            PtxArch::Sm120,
            "mma_store_64bit_stride",
            crate::DirectLaunchAbi::new(1, 1),
        );
        let dst = ptx_b.load_buf_base(0);
        let n_dyn = ptx_b.load_param_u32(0);
        let n_ext = ResolvedExtent {
            runtime: n_dyn,
            static_val: None,
        };
        let stride_u64 = stride_bytes_simt64(&ptx_b, n_ext, 4).into_u64(&ptx_b);
        let spec = super::test_device::dense_atom(
            16,
            8,
            16,
            MatrixElem::F16,
            MatrixElem::F16,
            MatrixElem::F32,
        );
        let acc = ptx_b.mma_zero(&spec).expect("mma_zero");
        ptx_b
            .mma_store_global_masked(
                &spec,
                &acc,
                dst,
                ptx_b.const_u32(0),
                stride_u64,
                ptx_b.const_u32(16),
                ptx_b.const_u32(8),
            )
            .expect("mma_store_global_masked with 64-bit stride");
        let ptx = ptx_b.finish();
        assert!(
            ptx.contains("mul.wide.u32"),
            "dynamic N * elem_bytes stride must use mul.wide.u32:\n{ptx}"
        );
        assert!(
            ptx.contains("mul.lo.u64"),
            "mma_store_global_masked must compute row * row_stride_bytes in 64-bit (mul.lo.u64):\n{ptx}"
        );
    }

    #[test]
    fn dynamic_f16_k_uses_64bit_interleaved_k_byte_off_no_u32_wrap() {
        use crate::ptx::{PtxArch, PtxEmitter};

        let a_tensor = TensorId(0);
        let b_tensor = TensorId(1);
        let c_tensor = TensorId(2);
        let spec = super::test_device::sm120_nvfp4_atom();
        let stage = DoubleBufferedTileStage {
            spec,
            a_tensor,
            b_tensor,
            tile_m: 16,
            tile_n: 16,
            tile_k: 64,
            stages: 2,
            use_cp_async: false,
            a_needs_e2m1_quant: true,
            a_planes: None,
            a_bytes_per_block: 2,
            a_elems_per_block: 1,
            a_resident: None,
            b_planes: None,
            b_bytes_per_block: 36,
            b_elems_per_block: 64,
            b_resident: None,
        };
        let node = ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![],
                recipes: vec![],
                tile_m: 16,
                tile_n: 16,
                tile_k: 64,
                stages: 2,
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
                val: ValId(1),
                residency: ValueResidency::Global(c_tensor),
                consumers: vec![],
            }],
        };
        let mut ctx = LoweringContext::default();
        ctx.abi.tensor_ordinals.insert(a_tensor, 0);
        ctx.abi.tensor_ordinals.insert(b_tensor, 1);
        ctx.abi.tensor_ordinals.insert(c_tensor, 2);
        ctx.abi.tensor_elem_bytes.insert(a_tensor, 2);
        ctx.abi.tensor_dtypes.insert(a_tensor, DType::F16);
        ctx.abi.tensor_elem_bytes.insert(b_tensor, 1);
        ctx.abi.tensor_elem_bytes.insert(c_tensor, 4);
        ctx.abi.tensor_extents.insert(
            a_tensor,
            vec![SymExpr::Param(ValId(10)), SymExpr::Param(ValId(12))],
        );
        ctx.abi.tensor_extents.insert(
            b_tensor,
            vec![SymExpr::Param(ValId(11)), SymExpr::Param(ValId(12))],
        );
        ctx.abi.param_words.insert(ValId(10), 0);
        ctx.abi.param_words.insert(ValId(11), 1);
        ctx.abi.param_words.insert(ValId(12), 2);

        let env = LowerEnv::<PtxEmitter>::new(&ctx);
        let ptx_b = PtxEmitter::new(
            PtxArch::Sm120,
            "dyn_f16_k_64bit_tile_off",
            ctx.direct_launch_abi(),
        );
        stage
            .emit(&ptx_b, &node, &env)
            .expect("dynamic F16 K prefill lowers cleanly");
        let ptx = ptx_b.finish();

        // Loop-carried interleaved K-tile byte offsets (`prefetch_a_k_bytes`, `prefetch_b_k_bytes`)
        // must be 64-bit (`mov.u64` + `add.u64`) and `prefetch_k < k_limit` must compare in 64-bit
        // (`setp.lt.u64`) so dynamic F16 `K = 2^31 + 64` never wraps at byte 2^32.
        assert!(
            ptx.contains("mov.u64") && ptx.contains("setp.lt.u64"),
            "expected 64-bit loop-carried K-tile byte offsets (mov.u64) and 64-bit prefetch_k bound (setp.lt.u64):\n{ptx}"
        );
        assert!(
            ptx.contains("ld.global.v2.u32")
                && ptx.contains("ld.global.u16")
                && ptx.contains("st.shared.u16"),
            "dynamic F16 K must emit 2-byte-aligned ld.global.u16 / st.shared.u16 fallback for odd K:\n{ptx}"
        );
    }

    #[test]
    fn dense_half_stage_preserves_bits_and_masks_padded_and_short_rows() {
        use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};

        // Padded pitch is not a proof of full logical packets. End the
        // allocation immediately after the last live halfword, then stage a
        // dead row too. Exercise every tail and every halfword alignment.
        for (origin, k) in [(0, 5u32), (0, 6), (0, 7), (2, 8), (4, 8), (6, 8)] {
            let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "halfword_quad");
            let ctx = LoweringContext::default();
            let env = LowerEnv::new(&ctx);
            let base = cpu.add_base_u64(cpu.load_buf_base(0), cpu.const_u64(origin));
            let out = cpu.load_buf_base(1);
            let op = PrefillOperandStage::new_with_env(
                &cpu, &env, "a", base, origin == 0, cpu.const_u32(0), 1u32, 2, 2, 8,
                k, 1, false, 1, false, 32, 1, 2, None, None, None, Some(SimtVal64::Const(16)),
            ).unwrap();
            let PrefillOperandKind::Interleaved {
                copy_mode: TileStageCopyMode::HalfwordQuad, smem, smem_sub_row_bytes, ..
            } = op.kind else {
                panic!("halfword guard required for origin={origin}, k={k}");
            };
            let slots = (0..8).map(|i| cpu.add_u32(
                smem, cpu.const_u32(i / 4 * smem_sub_row_bytes + i % 4 * 4),
            )).collect::<Vec<_>>();
            for &slot in &slots {
                cpu.st_shared_u32(slot, cpu.const_u32(u32::MAX));
            }
            op.emit_stage_copy(
                &cpu, cpu.const_u32(0), 1, None, cpu.const_u32(0),
                ResolvedExtent { runtime: cpu.const_u32(0), static_val: Some(0) },
                SimtVal64::Const(0), None,
            ).unwrap();
            for (i, slot) in slots.into_iter().enumerate() {
                cpu.st_global_u32(out, cpu.const_u32(i as u32 * 4), cpu.ld_shared_u32(slot));
            }
            let halves = [0x8000u16, 0x7d55, 1, 0xff80, 0x7c01, 0x8001, 0xffff, 0x3c00];
            let mut expected = halves[..k as usize].iter()
                .flat_map(|h| h.to_le_bytes()).collect::<Vec<_>>();
            let mut input = vec![0xff; origin as usize];
            input.extend_from_slice(&expected);
            expected.resize(32, 0);
            let mut mem = CpuExecMemory::new();
            mem.set_bytes(0, input);
            mem.set_bytes(1, vec![0xff; 32]);
            cpu.execute(&mut mem, &CpuExecParams::default()).unwrap();
            for (i, word) in expected.chunks_exact(4).enumerate() {
                assert_eq!(mem.read_u32(1, i).unwrap().to_le_bytes(), word, "origin={origin} k={k}");
            }
        }
    }

    #[test]
    fn static_odd_k65_uses_u16_row_global_scales_and_guards_partial_tail_tile() {
        use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
        use crate::ptx::{PtxArch, PtxEmitter};

        // 1. PTX verification: static odd K = 65 dense F16 PrefillOperandStage must use
        //    2-byte-aligned `ld.global.u16` + `st.shared.u16` and emit ZERO `ld.global.u32`
        //    (odd rows start at 130 == 2 mod 4!).
        let ptx_stage = PtxEmitter::new(
            PtxArch::Sm120,
            "odd_k65_f16_stage",
            crate::DirectLaunchAbi::new(1, 0),
        );
        let a_base = ptx_stage.load_buf_base(0);
        let op = PrefillOperandStage::new(
            &ptx_stage,
            "a_odd65",
            a_base,
            true,
            ptx_stage.const_u32(0),
            2u32,
            16,
            16,
            64,
            65u32,
            1,
            false,
            2,
            false,
            64,
            1,
            2,
            None,
            None,
        )
        .expect("static K=65 F16 PrefillOperandStage builds cleanly");
        op.emit_stage_copy(
            &ptx_stage,
            ptx_stage.tid_x(),
            128,
            None,
            ptx_stage.const_u32(1),
            ResolvedExtent {
                runtime: ptx_stage.const_u32(64),
                static_val: Some(64),
            },
            SimtVal64::Const(128),
            None,
        )
        .expect("static K=65 tail tile copy lowers cleanly");
        let ptx_stage_src = ptx_stage.finish();
        assert!(
            ptx_stage_src.contains("ld.global.u16") && ptx_stage_src.contains("st.shared.u16"),
            "static odd K=65 staging must use 2-byte-aligned ld.global.u16 + st.shared.u16:\n{ptx_stage_src}"
        );
        assert!(
            !ptx_stage_src.contains("ld.global.u32") && !ptx_stage_src.contains("ld.global.v4.u32"),
            "static odd K=65 staging must NOT emit 4B/16B global loads on 2-mod-4 rows:\n{ptx_stage_src}"
        );

        // 2. PTX verification: full NVFP4 prefill with static odd K = 65 and F16 A activation
        //    quantization (`row_global_scales`) must scan F16 A via `ld.global.u16` + `cvt.f32.f16`
        //    (never `ld.global.u32` on 2-mod-4 rows).
        let a_tensor = TensorId(0);
        let b_tensor = TensorId(1);
        let c_tensor = TensorId(2);
        let spec = super::test_device::sm120_nvfp4_atom();
        let stage = DoubleBufferedTileStage {
            spec,
            a_tensor,
            b_tensor,
            tile_m: 16,
            tile_n: 16,
            tile_k: 64,
            stages: 2,
            use_cp_async: false,
            a_needs_e2m1_quant: true,
            a_planes: None,
            a_bytes_per_block: 2,
            a_elems_per_block: 1,
            a_resident: None,
            b_planes: None,
            b_bytes_per_block: 36,
            b_elems_per_block: 64,
            b_resident: None,
        };
        let node = ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![],
                recipes: vec![],
                tile_m: 16,
                tile_n: 16,
                tile_k: 64,
                stages: 2,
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
                val: ValId(1),
                residency: ValueResidency::Global(c_tensor),
                consumers: vec![],
            }],
        };
        let mut ctx = LoweringContext::default();
        ctx.abi.tensor_ordinals.insert(a_tensor, 0);
        ctx.abi.tensor_ordinals.insert(b_tensor, 1);
        ctx.abi.tensor_ordinals.insert(c_tensor, 2);
        ctx.abi.tensor_elem_bytes.insert(a_tensor, 2);
        ctx.abi.tensor_dtypes.insert(a_tensor, DType::F16);
        ctx.abi.tensor_elem_bytes.insert(b_tensor, 1);
        ctx.abi.tensor_elem_bytes.insert(c_tensor, 4);
        ctx.abi.tensor_extents
            .insert(a_tensor, vec![SymExpr::Const(4), SymExpr::Const(65)]);
        ctx.abi.tensor_extents
            .insert(b_tensor, vec![SymExpr::Const(16), SymExpr::Const(65)]);
        let env = LowerEnv::<PtxEmitter>::new(&ctx);
        let ptx_full = PtxEmitter::new(
            PtxArch::Sm120,
            "odd_k65_nvfp4_prefill",
            ctx.direct_launch_abi(),
        );
        stage
            .emit(&ptx_full, &node, &env)
            .expect("static K=65 NVFP4 prefill lowers cleanly");
        let ptx_full_src = ptx_full.finish();
        assert!(
            ptx_full_src.contains("ld.global.u16") && ptx_full_src.contains("cvt.f32.f16"),
            "static odd K=65 row_global_scales must scan via ld.global.u16 + cvt.f32.f16:\n{ptx_full_src}"
        );

        // 3. Live CPU SIMD VM verification on an exact 2-row x 130-byte (260 B) buffer:
        //    Row 1 starts at byte 130 (2 mod 4). Staging the trailing partial K-tile
        //    (k_start = 64, live_k_bytes = 2) must read ONLY byte 128..130 (row 0) and
        //    byte 258..260 (row 1), never reading past byte 260, and must zero-fill
        //    bytes 2..128 of every staged SMEM row (overwriting any prior stale SMEM data).
        let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "odd_k65_tail_vm");
        let g_base = cpu.load_buf_base(0);
        let out_base = cpu.load_buf_base(1);
        let cpu_ctx = LoweringContext::default();
        let cpu_env = LowerEnv::<CpuSimdEmitter>::new(&cpu_ctx);
        let smem = solve_cta_smem_slot(&cpu, &cpu_env, "test_odd_k65_tail_vm", "tile_a", 16, 2 * 128)
            .expect("solve tile_a");
        // Pre-poison SMEM with 0xDEAD_BEEF to verify tail bytes are explicitly zero-filled.
        let poison = cpu.const_u32(0xDEAD_BEEF);
        for w in 0..(2 * 32u32) {
            cpu.st_shared_u32(cpu.add_u32(smem, cpu.const_u32(w * 4)), poison);
        }
        // Run cooperative copy with block_threads = 1 (single-thread CPU VM covers all passes).
        emit_tile_stage_copy(
            &cpu,
            cpu.const_u32(0),
            1,
            g_base,
            cpu.const_u32(0),
            cpu.const_u32(2),
            true,
            2,
            2,
            128,
            1,
            SimtVal64::Const(130),
            smem,
            SimtVal64::Const(128),
            Some(cpu.const_u32(2)),
            RowAlign4::Unaligned2B,
            None,
            TileStageCopyMode::Scalar4,
        )
        .expect("emit_tile_stage_copy K=65 tail lowers on CPU VM");
        for w in 0..(2 * 32u32) {
            let v = cpu.ld_shared_u32(cpu.add_u32(smem, cpu.const_u32(w * 4)));
            cpu.st_global_u32(out_base, cpu.const_u32(w * 4), v);
        }

        let mut a_bytes = vec![0u8; 2 * 130];
        // Row 0 element 64 at bytes 128..130 -> 0x3C00 (1.0f16)
        a_bytes[128..130].copy_from_slice(&0x3C00u16.to_le_bytes());
        // Row 1 starts at byte 130 (2 mod 4); element 64 at bytes 258..260 -> 0x4000 (2.0f16)
        a_bytes[258..260].copy_from_slice(&0x4000u16.to_le_bytes());

        let mut mem = CpuExecMemory::new();
        mem.set_bytes(0, a_bytes);
        mem.set_bytes(1, vec![0xFFu8; 2 * 128]);
        cpu.execute(&mut mem, &CpuExecParams::default())
            .expect("K=65 partial tail staging must execute with ZERO OOB reads past byte 260");

        // Row 0 in SMEM: word 0 == 0x0000_3C00 (lo = 1.0f16, hi = 0.0f16), words 1..32 == 0.
        assert_eq!(mem.read_u32(1, 0).unwrap(), 0x0000_3C00);
        for w in 1..32 {
            assert_eq!(
                mem.read_u32(1, w).unwrap(),
                0,
                "row 0 tail word {w} must be zero-filled"
            );
        }
        // Row 1 in SMEM: word 32 == 0x0000_4000 (lo = 2.0f16, hi = 0.0f16), words 33..64 == 0.
        assert_eq!(mem.read_u32(1, 32).unwrap(), 0x0000_4000);
        for w in 33..64 {
            assert_eq!(
                mem.read_u32(1, w).unwrap(),
                0,
                "row 1 tail word {w} must be zero-filled"
            );
        }
    }

    #[test]
    fn unaligned_base_plus_2_even_k64_uses_u16_staging_and_row_global_scales() {
        use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
        use crate::ptx::{PtxArch, PtxEmitter};

        // 1. Live CPU SIMD VM: dense F16 view starting at `base + 2` (2 mod 4) with
        //    even `K = 64` (128 B stride, 0 mod 4). Every row is 2 mod 4, so
        //    `PrefillOperandStage` with `base_aligned_16b = false` must dynamically check
        //    `(base & 3) == 0` and execute the 2-byte-aligned `ld_global_u16` path.
        let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "base_plus_2_even_k64_vm");
        let orig_base = cpu.load_buf_base(0);
        let a_base = cpu.add_base_u64(orig_base, cpu.const_u64(2));
        let out_base = cpu.load_buf_base(1);
        let op = PrefillOperandStage::new(
            &cpu,
            "a_off2",
            a_base,
            false,
            cpu.const_u32(0),
            2u32,
            2,
            2,
            64,
            64u32,
            1,
            false,
            1,
            false,
            64,
            1,
            2,
            None,
            None,
        )
        .expect("unaligned base+2 K=64 PrefillOperandStage builds cleanly");
        let (smem, smem_sub_row_bytes) = match &op.kind {
            PrefillOperandKind::Interleaved {
                smem,
                smem_sub_row_bytes,
                row_aligned_4b,
                ..
            } => {
                assert!(
                    matches!(row_aligned_4b, RowAlign4::Dynamic(_)),
                    "unproven base origin with even K=64 must use RowAlign4::Dynamic"
                );
                assert_eq!(
                    *smem_sub_row_bytes, 144,
                    "128B row stride must receive +16B bank-conflict padding"
                );
                (*smem, *smem_sub_row_bytes)
            }
            _ => panic!("expected Interleaved stage"),
        };
        op.emit_stage_copy(
            &cpu,
            cpu.const_u32(0),
            1,
            None,
            cpu.const_u32(0),
            ResolvedExtent {
                runtime: cpu.const_u32(0),
                static_val: Some(0),
            },
            SimtVal64::Const(0),
            None,
        )
        .expect("base+2 K=64 stage copy lowers on CPU VM");
        for row in 0..2u32 {
            for w in 0..32u32 {
                let src_off = row * smem_sub_row_bytes + w * 4;
                let dst_off = row * 128 + w * 4;
                let v = cpu.ld_shared_u32(cpu.add_u32(smem, cpu.const_u32(src_off)));
                cpu.st_global_u32(out_base, cpu.const_u32(dst_off), v);
            }
        }

        let mut a_bytes = vec![0xAAu8; 2 + 2 * 128];
        for row in 0..2usize {
            for col in 0..64usize {
                let h = ((row as u16 + 1) << 12) | (col as u16 + 1);
                let off = 2 + row * 128 + col * 2;
                a_bytes[off..off + 2].copy_from_slice(&h.to_le_bytes());
            }
        }
        let mut mem = CpuExecMemory::new();
        mem.set_bytes(0, a_bytes);
        mem.set_bytes(1, vec![0u8; 2 * 128]);
        cpu.execute(&mut mem, &CpuExecParams::default())
            .expect("base+2 even K=64 staging executes cleanly via ld_global_u16");
        for row in 0..2usize {
            for w in 0..32usize {
                let c0 = 2 * w;
                let c1 = 2 * w + 1;
                let h0 = ((row as u16 + 1) << 12) | (c0 as u16 + 1);
                let h1 = ((row as u16 + 1) << 12) | (c1 as u16 + 1);
                let expected = u32::from(h0) | (u32::from(h1) << 16);
                let got = mem.read_u32(1, row * 32 + w).unwrap();
                assert_eq!(
                    got, expected,
                    "row {row} word {w} mismatch on base+2 even K=64"
                );
            }
        }

        // 2. PTX verification: full NVFP4 prefill with unproven base origin (e.g. `base + 2`)
        //    and even `K = 64` must guard BOTH `PrefillOperandStage` and `row_global_scales`
        //    with runtime `(addr & 3) == 0` and emit the `ld.global.u16` fallback.
        let a_tensor = TensorId(0);
        let b_tensor = TensorId(1);
        let c_tensor = TensorId(2);
        let spec = super::test_device::sm120_nvfp4_atom();
        let stage = DoubleBufferedTileStage {
            spec,
            a_tensor,
            b_tensor,
            tile_m: 16,
            tile_n: 16,
            tile_k: 64,
            stages: 2,
            use_cp_async: false,
            a_needs_e2m1_quant: true,
            a_planes: None,
            a_bytes_per_block: 2,
            a_elems_per_block: 1,
            a_resident: None,
            b_planes: None,
            b_bytes_per_block: 36,
            b_elems_per_block: 64,
            b_resident: None,
        };
        let node = ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![],
                recipes: vec![],
                tile_m: 16,
                tile_n: 16,
                tile_k: 64,
                stages: 2,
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
                val: ValId(1),
                residency: ValueResidency::Global(c_tensor),
                consumers: vec![],
            }],
        };
        let mut ctx = LoweringContext::default();
        ctx.abi.tensor_ordinals.insert(a_tensor, 0);
        ctx.abi.tensor_ordinals.insert(b_tensor, 1);
        ctx.abi.tensor_ordinals.insert(c_tensor, 2);
        ctx.abi.tensor_elem_bytes.insert(a_tensor, 2);
        ctx.abi.tensor_dtypes.insert(a_tensor, DType::F16);
        ctx.abi.tensor_elem_bytes.insert(b_tensor, 1);
        ctx.abi.tensor_elem_bytes.insert(c_tensor, 4);
        ctx.abi.tensor_byte_offsets.insert(a_tensor, SymExpr::Const(2));
        ctx.abi.tensor_extents
            .insert(a_tensor, vec![SymExpr::Const(16), SymExpr::Const(64)]);
        ctx.abi.tensor_extents
            .insert(b_tensor, vec![SymExpr::Const(16), SymExpr::Const(64)]);
        let env = LowerEnv::<PtxEmitter>::new(&ctx);
        let ptx_full = PtxEmitter::new(
            PtxArch::Sm120,
            "base_plus_2_even_k64_prefill",
            ctx.direct_launch_abi(),
        );
        stage
            .emit(&ptx_full, &node, &env)
            .expect("unaligned base+2 even K=64 NVFP4 prefill lowers cleanly");
        let ptx_src = ptx_full.finish();
        assert!(
            ptx_src.contains("cvt.u32.u64")
                && ptx_src.contains("ld.global.u16")
                && ptx_src.contains("cvt.f32.f16"),
            "unaligned base+2 even K=64 must guard 4B loads with runtime (addr & 3) == 0 and emit ld.global.u16 + cvt.f32.f16 fallback:\n{ptx_src}"
        );
    }

    #[test]
    fn static_f16_k_2pow31_lowers_without_u32_overflow_and_uses_unit_step_k_loop() {
        use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
        use crate::ptx::{PtxArch, PtxEmitter};

        // 1. 64-bit `physical_k_bytes_u64` handles static F16 `K = 2^31` (4 GiB row) without overflow.
        let k_2pow31 = 1u32 << 31;
        assert_eq!(physical_k_bytes_u64(k_2pow31, 1, 2), 1u64 << 32);

        // 2. Full prefill lowering with static F16 `K = 2^31` lowers cleanly without panicking,
        //    and the main K-loop iterates over `k_tiles = 2^31 / 64 = 33554432` with unit step `1`
        //    (never stepping `k_idx` by `64` where `u32` addition could wrap at `K = u32::MAX`).
        let a_tensor = TensorId(0);
        let b_tensor = TensorId(1);
        let c_tensor = TensorId(2);
        let spec = super::test_device::dense_atom(
            16,
            8,
            16,
            MatrixElem::F16,
            MatrixElem::F16,
            MatrixElem::F32,
        );
        let stage = DoubleBufferedTileStage {
            spec: spec.clone(),
            a_tensor,
            b_tensor,
            tile_m: 16,
            tile_n: 16,
            tile_k: 64,
            stages: 2,
            use_cp_async: false,
            a_needs_e2m1_quant: false,
            a_planes: None,
            a_bytes_per_block: 2,
            a_elems_per_block: 1,
            a_resident: None,
            b_planes: None,
            b_bytes_per_block: 2,
            b_elems_per_block: 1,
            b_resident: None,
        };
        let node = ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![],
                recipes: vec![],
                tile_m: 16,
                tile_n: 16,
                tile_k: 64,
                stages: 2,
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
                val: ValId(1),
                residency: ValueResidency::Global(c_tensor),
                consumers: vec![],
            }],
        };
        let mut ctx = LoweringContext::default();
        ctx.abi.tensor_ordinals.insert(a_tensor, 0);
        ctx.abi.tensor_ordinals.insert(b_tensor, 1);
        ctx.abi.tensor_ordinals.insert(c_tensor, 2);
        ctx.abi.tensor_elem_bytes.insert(a_tensor, 2);
        ctx.abi.tensor_elem_bytes.insert(b_tensor, 2);
        ctx.abi.tensor_elem_bytes.insert(c_tensor, 4);
        ctx.abi.tensor_origin_aligned_16b.insert(a_tensor);
        ctx.abi.tensor_origin_aligned_16b.insert(b_tensor);
        ctx.abi.tensor_extents.insert(
            a_tensor,
            vec![SymExpr::Const(16), SymExpr::Const(i64::from(k_2pow31))],
        );
        ctx.abi.tensor_extents.insert(
            b_tensor,
            vec![SymExpr::Const(16), SymExpr::Const(i64::from(k_2pow31))],
        );
        let env = LowerEnv::<PtxEmitter>::new(&ctx);
        let ptx = PtxEmitter::new(
            PtxArch::Sm120,
            "static_f16_k_2pow31",
            ctx.direct_launch_abi(),
        );
        stage
            .emit(&ptx, &node, &env)
            .expect("static F16 K = 2^31 prefill must lower cleanly without u32 overflow");
        let ptx_src = ptx.finish();
        assert!(
            ptx_src.contains("0x02000000"),
            "K = 2^31 main K-loop must bound tile_idx by k_tiles = 0x02000000 (2^31 / 64):\n{ptx_src}"
        );
        // Verify the K-loop induction variable steps by `1` (`0x00000001`), NOT `64` (`0x00000040`),
        // and derives `k_idx = tile_idx * 64` inside the loop body.
        let one_regs: std::collections::HashSet<&str> = ptx_src
            .lines()
            .filter_map(|line| {
                let t = line.trim();
                let rest = t.strip_prefix("mov.u32 ")?;
                let (reg, val) = rest.split_once(", ")?;
                (val == "0x00000001;").then_some(reg)
            })
            .collect();
        let step64_regs: std::collections::HashSet<&str> = ptx_src
            .lines()
            .filter_map(|line| {
                let t = line.trim();
                let rest = t.strip_prefix("mov.u32 ")?;
                let (reg, val) = rest.split_once(", ")?;
                (val == "0x00000040;").then_some(reg)
            })
            .collect();
        let lines: Vec<&str> = ptx_src.lines().map(str::trim).collect();
        let backedge_idx = lines
            .iter()
            .position(|l| *l == "bra L_for_head_0;")
            .expect("expected main K-loop backedge `bra L_for_head_0;`");
        let inc_line = lines[backedge_idx - 1];
        let inc_rhs = inc_line
            .rsplit(", ")
            .next()
            .and_then(|s| s.strip_suffix(';'))
            .unwrap_or("");
        assert!(
            inc_line.starts_with("add.u32 ") && one_regs.contains(inc_rhs),
            "main K-loop must step tile_idx by 1 (`0x00000001`), got `{inc_line}`:\n{ptx_src}"
        );
        assert!(
            !step64_regs.contains(inc_rhs),
            "main K-loop must NOT step induction variable by 64 (`0x00000040`), got `{inc_line}`:\n{ptx_src}"
        );

        // 3. Live CPU VM check: `ceil_div_const_u32` at runtime `K = u32::MAX` with `eff_tile_k = 64`
        //    must compute `67_108_864` (2^26) without wrapping `u32::MAX + 63`.
        let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "ceil_div_u32_max_vm");
        let k_dyn = ResolvedExtent {
            runtime: cpu.load_param_u32(0),
            static_val: None,
        };
        let k_tiles = ceil_div_const_u32(&cpu, k_dyn, 64);
        let out_base = cpu.load_buf_base(0);
        cpu.st_global_u32(out_base, cpu.const_u32(0), k_tiles);

        let mut mem = CpuExecMemory::new();
        mem.set_bytes(0, vec![0u8; 4]);
        let params = CpuExecParams {
            u32_params: [(0usize, u32::MAX)].into_iter().collect(),
            ..Default::default()
        };
        cpu.execute(&mut mem, &params)
            .expect("ceil_div_const_u32 at K = u32::MAX executes cleanly");
        assert_eq!(
            mem.read_u32(0, 0).unwrap(),
            1u32 << 26,
            "ceil(u32::MAX / 64) must equal 2^26 without u32 overflow"
        );
    }

    #[test]
    fn nc5_e2m1_fast_path_gates_mxfp4_non_f16_unaligned_k_and_indexes_ctaid_y_for_multibatch() {
        use seismic_operand::{DecodePlacement, GroupFold};

        let make_contract = |w_fmt_name: &str,
                             x_dtype: DType,
                             m: u32,
                             n: u32,
                             k: u32,
                             tile_n: u32|
         -> (ScheduledNode, LoweringContext) {
            let w_fmt = OperandFormat::from_registry_name(w_fmt_name).expect(w_fmt_name);
            let x_repr_name = match x_dtype {
                DType::F16 => "f16",
                DType::BF16 => "bf16",
                DType::F32 => "f32",
                _ => unreachable!(),
            };
            let x_fmt = OperandFormat::dense(
                seismic_lang::registry::representation(x_repr_name).unwrap(),
                x_dtype,
            );
            let w_recipe = ExecutableOperandRecipe::try_new(
                w_fmt.clone(),
                OperandView::NativeUnpack {
                    from: NarrowCode::E2M1,
                    to: PackedFloat::F16x2,
                },
                w_fmt.planes().map(|p| GroupFold {
                    group_elems: u32::from(p.group_elems),
                    has_min_bias: false,
                    has_external_tensor_scale: false,
                }),
                DecodePlacement::InRegister,
                None,
                None,
                vec![],
                false,
            )
            .expect("valid E2M1 NativeUnpack recipe");
            let x_recipe = ExecutableOperandRecipe::try_new(
                x_fmt.clone(),
                OperandView::DirectNative(match x_dtype {
                    DType::F16 => MatrixElem::F16,
                    DType::BF16 => MatrixElem::BF16,
                    _ => MatrixElem::F32,
                }),
                None,
                DecodePlacement::InRegister,
                None,
                None,
                vec![],
                false,
            )
            .expect("valid dense x recipe");
            let node = ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::Contract {
                    contract_map: None,
                    stmts: vec![],
                    recipes: vec![(TensorId(1), x_recipe), (TensorId(0), w_recipe)],
                    tile_m: 1,
                    tile_n,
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
                outputs: vec![ResultEdge {
                    val: ValId(0),
                    residency: ValueResidency::Global(TensorId(2)),
                    consumers: vec![],
                }],
            };
            let mut ctx = LoweringContext::default();
            ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
            ctx.abi.tensor_ordinals.insert(TensorId(1), 1);
            ctx.abi.tensor_ordinals.insert(TensorId(2), 2);
            ctx.abi.tensor_dtypes.insert(TensorId(1), x_dtype);
            ctx.abi.tensor_dtypes.insert(TensorId(2), DType::F32);
            ctx.abi.tensor_formats.insert(TensorId(0), w_fmt);
            ctx.abi.tensor_formats.insert(TensorId(1), x_fmt);
            ctx.abi.m_extent = Some(m);
            ctx.abi.n_extent = Some(n);
            ctx.abi.k_extent = Some(k);
            ctx.abi.block_dim_x = Some(128);
            (node, ctx)
        };

        // 1. MXFP4 (`mxfp4g32`, group_elems=32) must NOT enter the E2M1 F16x2 fast path (`fma.rn.f16x2`).
        let (node_mx, ctx_mx) = make_contract("mxfp4g32", DType::F16, 1, 8, 64, 1);
        let e_mx = PtxEmitter::new(
            PtxArch::Sm120,
            "nc5_mxfp4_fallback",
            ctx_mx.direct_launch_abi(),
        );
        let env_mx = LowerEnv::with_block_dim_x(&ctx_mx, Some(128));
        lower_scheduled_node(&e_mx, &node_mx, &env_mx).expect("MXFP4 lowers via quantized path");
        let ptx_mx = e_mx.finish();
        assert!(
            !ptx_mx.contains("fma.rn.f16x2"),
            "MXFP4 (group_elems=32) must route to general quantized path, not E2M1 F16x2 fast path:\n{ptx_mx}"
        );

        // 2. Non-F16 activation (BF16) must route to general quantized path.
        let (node_bf16, ctx_bf16) = make_contract("gguf_nvfp4", DType::BF16, 1, 8, 64, 1);
        let e_bf16 = PtxEmitter::new(
            PtxArch::Sm120,
            "nc5_bf16_fallback",
            ctx_bf16.direct_launch_abi(),
        );
        let env_bf16 = LowerEnv::with_block_dim_x(&ctx_bf16, Some(128));
        lower_scheduled_node(&e_bf16, &node_bf16, &env_bf16).expect("BF16 x lowers cleanly");
        assert!(
            !e_bf16.finish().contains("fma.rn.f16x2"),
            "BF16 x must not enter F16x2 fast path"
        );

        // 3. Unaligned K (K=48 for gguf_nvfp4; K=32 for nvfp4g16@rows16) must route to general quantized path.
        for (fmt, k) in [("gguf_nvfp4", 48u32), ("nvfp4g16@rows16", 32u32)] {
            let (node_k, ctx_k) = make_contract(fmt, DType::F16, 1, 8, k, 1);
            let e_k = PtxEmitter::new(
                PtxArch::Sm120,
                "nc5_unaligned_k",
                ctx_k.direct_launch_abi(),
            );
            let env_k = LowerEnv::with_block_dim_x(&ctx_k, Some(128));
            lower_scheduled_node(&e_k, &node_k, &env_k).expect("unaligned K lowers cleanly");
            assert!(
                !e_k.finish().contains("fma.rn.f16x2"),
                "{fmt} with unaligned K={k} must not enter E2M1 fast path"
            );
        }

        // 4. Multi-batch M=2 on all 3 E2M1 fast paths must use `%ctaid.y` for both X and Y.
        for (fmt, tile_n) in [
            ("gguf_nvfp4", 1u32),
            ("nvfp4g16@rows16", 1u32),
            ("nvfp4g16a4@mma16", 16u32),
        ] {
            let (node_m2, ctx_m2) = make_contract(fmt, DType::F16, 2, 16, 64, tile_n);
            let e_m2 = PtxEmitter::new(
                PtxArch::Sm120,
                "nc5_m2_fast",
                ctx_m2.direct_launch_abi(),
            );
            let env_m2 = LowerEnv::with_block_dim_x(&ctx_m2, Some(128));
            lower_scheduled_node(&e_m2, &node_m2, &env_m2).expect("M=2 fast path lowers");
            let ptx = e_m2.finish();
            assert!(
                ptx.contains("fma.rn.f16x2"),
                "{fmt} M=2 F16 K=64 must use E2M1 fast path:\n{ptx}"
            );
            let ctaid_y_uses = ptx.matches("%ctaid.y").count();
            assert!(
                ctaid_y_uses >= 2,
                "{fmt} M=2 must index %ctaid.y for BOTH X row base and Y output store (found {ctaid_y_uses}):\n{ptx}"
            );
        }
    }

    #[test]
    fn nc6_online_e2m1_quant_rejects_bf16_activation_in_stage_and_contract() {
        let a_tensor = TensorId(0);
        let b_tensor = TensorId(1);
        let c_tensor = TensorId(2);
        let spec = super::test_device::sm120_nvfp4_atom();
        let stage = DoubleBufferedTileStage {
            spec,
            a_tensor,
            b_tensor,
            tile_m: 16,
            tile_n: 16,
            tile_k: 64,
            stages: 2,
            use_cp_async: false,
            a_needs_e2m1_quant: true,
            a_planes: None,
            a_bytes_per_block: 2,
            a_elems_per_block: 1,
            a_resident: None,
            b_planes: None,
            b_bytes_per_block: 36,
            b_elems_per_block: 64,
            b_resident: None,
        };
        let node = ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![],
                recipes: vec![],
                tile_m: 16,
                tile_n: 16,
                tile_k: 64,
                stages: 2,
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
                val: ValId(1),
                residency: ValueResidency::Global(c_tensor),
                consumers: vec![],
            }],
        };
        let mut ctx = LoweringContext::default();
        ctx.abi.tensor_ordinals.insert(a_tensor, 0);
        ctx.abi.tensor_ordinals.insert(b_tensor, 1);
        ctx.abi.tensor_ordinals.insert(c_tensor, 2);
        ctx.abi.tensor_elem_bytes.insert(a_tensor, 2);
        ctx.abi.tensor_dtypes.insert(a_tensor, DType::BF16);
        ctx.abi.tensor_elem_bytes.insert(b_tensor, 1);
        ctx.abi.tensor_elem_bytes.insert(c_tensor, 4);
        ctx.abi.tensor_extents
            .insert(a_tensor, vec![SymExpr::Const(16), SymExpr::Const(64)]);
        ctx.abi.tensor_extents
            .insert(b_tensor, vec![SymExpr::Const(16), SymExpr::Const(64)]);
        let env = LowerEnv::<PtxEmitter>::new(&ctx);
        let ptx_b = PtxEmitter::new(
            PtxArch::Sm120,
            "nc6_bf16_reject",
            ctx.direct_launch_abi(),
        );
        let err = stage
            .emit(&ptx_b, &node, &env)
            .expect_err("BF16 A must be rejected by online E2M1 activation quantization");
        assert!(
            err.contains("dense F16 A"),
            "expected clear F16-only error message, got: {err}"
        );
    }

    #[test]
    fn nc7_cp_async_16_guards_smem_and_includes_live_k_bytes_predicate() {
        let b = PtxEmitter::new(
            PtxArch::Sm120,
            "nc7_cp_async_live_k",
            crate::DirectLaunchAbi::new(1, 1),
        );
        let base = b.load_buf_base(0);
        let ctx = LoweringContext::default();
        let env = LowerEnv::<PtxEmitter>::new(&ctx);
        let smem = solve_cta_smem_slot(&b, &env, "test_nc7_cp_async", "tile", 16, 16 * 64)
            .expect("solve tile");
        let tid = b.tid_x();
        let zero = b.const_u32(0);
        let live_k = b.load_param_u32(0);
        let global_rows = b.const_u32(16);
        emit_tile_stage_copy(
            &b,
            tid,
            128,
            base,
            zero,
            global_rows,
            false,
            16,
            16,
            64,
            1,
            SimtVal64::Const(64),
            smem,
            SimtVal64::Const(0),
            Some(live_k),
            RowAlign4::Aligned,
            None,
            TileStageCopyMode::CpAsync16,
        )
        .expect("CpAsync16 with live_k_bytes emits cleanly");
        let ptx = b.finish();
        assert!(
            ptx.contains("ld.param.u32") && ptx.contains("setp.le.u32"),
            "CpAsync16 must compare chunk end against live_k_bytes (`setp.le.u32`):\n{ptx}"
        );
        assert!(
            ptx.contains("cp.async.cg.shared.global"),
            "CpAsync16 must emit cp.async.cg.shared.global:\n{ptx}"
        );
    }

    #[test]
    fn proven_tensor_load_align_requires_true_base_alignment() {
        let t_aligned = TensorId(0);
        let t_offset_2 = TensorId(1);
        let t_unproven = TensorId(2);
        let t_offset_1 = TensorId(3);
        let mut ctx = LoweringContext::default();
        ctx.abi.tensor_origin_aligned_16b.insert(t_aligned);
        ctx.abi.tensor_origin_aligned_16b.insert(t_offset_2);
        ctx.abi.tensor_origin_aligned_16b.insert(t_offset_1);
        ctx.abi
            .tensor_byte_offsets
            .insert(t_offset_2, SymExpr::Const(2));
        ctx.abi
            .tensor_byte_offsets
            .insert(t_offset_1, SymExpr::Const(1));
        // `t_unproven` is NOT in `tensor_origin_aligned_16b`.

        let env = LowerEnv::<PtxEmitter>::new(&ctx);
        // Odd-origin slice view MUST stay strictly byte-safe (`1`), never `2` or `>= 4`.
        assert_eq!(proven_tensor_load_align(&env, t_offset_1, 16), 1);
        assert_eq!(proven_tensor_load_align(&env, t_offset_1, 2), 1);
        assert!(
            !env.take_used_origin_aligned_16b().contains(&t_offset_1),
            "odd-origin byte fallback must not record 16-byte origin alignment"
        );
        // Unproven origin MUST stay strictly byte-safe (`1`) even for even `relative_align`.
        assert_eq!(proven_tensor_load_align(&env, t_unproven, 16), 1);
        assert_eq!(proven_tensor_load_align(&env, t_unproven, 2), 1);
        assert!(!env.take_used_origin_aligned_16b().contains(&t_unproven));
        // Contiguous tensor starting at `base + 2` admits 16-bit (`2`) loads, NEVER `>= 4`.
        assert_eq!(proven_tensor_load_align(&env, t_offset_2, 16), 2);
        assert_eq!(proven_tensor_load_align(&env, t_offset_2, 2), 2);
        assert!(env.take_used_origin_aligned_16b().contains(&t_offset_2));
        // Relative align == 1 MUST NOT record 16-byte origin alignment.
        assert_eq!(proven_tensor_load_align(&env, t_aligned, 1), 1);
        assert!(
            !env.take_used_origin_aligned_16b().contains(&t_aligned),
            "byte-aligned loads must not spuriously require 16-byte origin alignment"
        );
        // Proven 16-byte base + 2-byte relative offset (e.g. 34-byte `q8g32s`) admits 2-byte `u16` loads.
        assert_eq!(proven_tensor_load_align(&env, t_aligned, 2), 2);
        assert!(env.take_used_origin_aligned_16b().contains(&t_aligned));
        // Proven 16-byte base + 16-byte relative offset admits 16-byte wide load and records origin check.
        assert_eq!(proven_tensor_load_align(&env, t_aligned, 16), 16);
        assert!(env.take_used_origin_aligned_16b().contains(&t_aligned));
    }

    #[test]
    fn load_code_words_u32_msl_emits_u8_for_odd_u16_for_align2_and_u32_for_align4() {
        use crate::msl::{MslEmitter, MslVersion};

        let emit_for_align = |align: u32| -> String {
            let mut ctx = LoweringContext::default();
            ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
            let b = MslEmitter::new(
                MslVersion::Metal3_2,
                "align_witness",
                ctx.direct_launch_abi(),
            );
            let base = b.load_buf_base(0);
            let off = b.const_u32(2);
            let words = super::super::operand_stream::load_code_words_u32(&b, base, off, 2, align);
            let _sum = b.add_u32(words[0], words[1]);
            b.finish()
        };

        let msl_1 = emit_for_align(1);
        assert!(
            msl_1.contains("reinterpret_cast<device const uint8_t*>"),
            "align==1 (odd/unproven origin) must stay byte-safe:\n{msl_1}"
        );
        assert!(
            !msl_1.contains("reinterpret_cast<device const ushort*>")
                && !msl_1.contains("reinterpret_cast<device const uint*>"),
            "align==1 must not emit wide loads:\n{msl_1}"
        );

        let msl_2 = emit_for_align(2);
        assert!(
            msl_2.contains("reinterpret_cast<device const ushort*>"),
            "align==2 (+2 origin / 34-byte q8g32s) must use 16-bit ushort loads:\n{msl_2}"
        );
        assert!(
            !msl_2.contains("reinterpret_cast<device const uint8_t*>"),
            "align==2 must emit zero byte loads:\n{msl_2}"
        );

        let msl_4 = emit_for_align(4);
        assert!(
            msl_4.contains("reinterpret_cast<device const uint*>"),
            "align==4 must emit 32-bit uint loads:\n{msl_4}"
        );
    }

    #[test]
    fn online_f16_to_nvfp4_pipeline_smem_budget_matches_codegen_exact_bytes_at_tile_k_64() {
        use seismic_operand::{
            BackendTarget, DecodePlacement, ExecutableOperandRecipe, OperandFormat, OperandView,
            TargetCapabilities,
        };
        use seismic_schedule::{derive_tile_pipeline_spec, ScheduledGraph};

        let a_tensor = TensorId(0);
        let b_tensor = TensorId(1);
        let c_tensor = TensorId(2);
        let mma = super::test_device::sm120_nvfp4_atom();
        let a_fmt = OperandFormat::from_registry_name("f16").expect("f16 format");
        let b_fmt = OperandFormat::from_registry_name("nvfp4").expect("nvfp4 format");
        let a_recipe = ExecutableOperandRecipe::try_new(
            a_fmt.clone(),
            OperandView::QuantizeActivationNvFp4,
            None,
            DecodePlacement::SharedTile,
            Some(mma.clone()),
            None,
            Vec::new(),
            false,
        )
        .expect("a_recipe");
        let b_recipe = ExecutableOperandRecipe::try_new(
            b_fmt.clone(),
            OperandView::DirectNative(MatrixElem::NvFp4),
            None,
            DecodePlacement::SharedTile,
            Some(mma.clone()),
            None,
            Vec::new(),
            false,
        )
        .expect("b_recipe");
        let node = ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![],
                recipes: vec![(a_tensor, a_recipe), (b_tensor, b_recipe)],
                tile_m: 64,
                tile_n: 64,
                tile_k: 64,
                stages: 2,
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
                val: ValId(1),
                residency: ValueResidency::Global(c_tensor),
                consumers: vec![],
            }],
        };
        let graph = ScheduledGraph {
            nodes: vec![node.clone()],
        };
        let target = super::test_device::TestDeviceBuilder::cuda_sm120()
            .with_max_ctas_per_sm(24)
            .with_smem(100 * 1024, 100 * 1024)
            .with_matrix_atoms(vec![mma.clone()])
            .build();
        let caps = TargetCapabilities::from_backend(
            BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            64,
        );
        let spec = derive_tile_pipeline_spec(&graph, [128, 1, 1], &target, 1)
            .expect("online F16->NVFP4 uniform SMEM pipeline must derive");

        // At tile_k = 64, dense F16 A is 128 B/row -> bank_conflict_padded_stride(128) = 144 B/row.
        assert_eq!(
            pipeline_smem_stage_bytes(
                &spec.smem_layout,
                SMEM_SLOT_PIPELINE_A_CODE,
                u32::from(spec.stage_count.max(1)),
            ),
            64 * 144,
            "online F16->NVFP4 A stage must price 144 B/row (F16 + bank padding), not 80 B/row"
        );
        assert_eq!(
            pipeline_smem_slot(&spec.smem_layout, SMEM_SLOT_PIPELINE_A_SCALE)
                .expect("one scale per row over the entire K domain").byte_len,
            64 * 4,
            "online F16->NVFP4 must budget row_g (eff_tile_m * 4 bytes)"
        );

        let stage = DoubleBufferedTileStage {
            spec: mma,
            a_tensor,
            b_tensor,
            tile_m: spec.tile_m,
            tile_n: spec.tile_n,
            tile_k: spec.tile_k,
            stages: spec.stage_count,
            use_cp_async: false,
            a_needs_e2m1_quant: true,
            a_planes: a_fmt.planes().cloned(),
            a_bytes_per_block: a_fmt.bytes_per_block(),
            a_elems_per_block: a_fmt.elems_per_block(),
            a_resident: None,
            b_planes: b_fmt.planes().cloned(),
            b_bytes_per_block: b_fmt.bytes_per_block(),
            b_elems_per_block: b_fmt.elems_per_block(),
            b_resident: None,
        };
        let mut ctx = LoweringContext::default();
        ctx.abi.tensor_ordinals.insert(a_tensor, 0);
        ctx.abi.tensor_ordinals.insert(b_tensor, 1);
        ctx.abi.tensor_ordinals.insert(c_tensor, 2);
        ctx.abi.tensor_elem_bytes.insert(a_tensor, 2);
        ctx.abi.tensor_dtypes.insert(a_tensor, DType::F16);
        ctx.abi.tensor_elem_bytes.insert(b_tensor, 1);
        ctx.abi.tensor_elem_bytes.insert(c_tensor, 4);
        ctx.abi.tensor_extents.insert(
            a_tensor,
            vec![SymExpr::Const(128), SymExpr::Const(128)],
        );
        ctx.abi.tensor_extents.insert(
            b_tensor,
            vec![SymExpr::Const(128), SymExpr::Const(128)],
        );
        let env = LowerEnv::<PtxEmitter>::new(&ctx);
        env.state.borrow_mut().tile_pipeline = Some(spec.clone());
        let ptx = PtxEmitter::new(
            PtxArch::Sm120,
            "nvfp4_smem_accounting",
            ctx.direct_launch_abi(),
        );
        stage
            .emit(&ptx, &node, &env)
            .expect("online F16->NVFP4 stage emits cleanly");
        let ptx_src = ptx.finish();
        let allocated_bytes: u32 = ptx_src
            .lines()
            .filter_map(|line| {
                let trimmed = line.trim();
                if !trimmed.starts_with(".shared ") {
                    return None;
                }
                let start = trimmed.find('[')? + 1;
                let end = trimmed[start..].find(']')? + start;
                trimmed[start..end].parse::<u32>().ok()
            })
            .sum();
        assert_eq!(
            spec.smem_layout.total_smem_bytes, allocated_bytes,
            "pipeline.rs SMEM budget must match contract_pipeline.rs allocated SMEM byte-for-byte at tile_k=64"
        );
    }

    /// Astra `m7bh9q #2`:
    /// 1. `Q8@mma16` B at `allocation + 4` (not 16B-aligned) MUST NOT emit
    ///    unproven `ld.global.nc.v4.u32` (or `v2.u32`) and MUST NOT record
    ///    `used_origin_aligned_16b` for B.
    /// 2. Rank-2 runtime-M F16/BF16 A with `stride_params` and statically
    ///    aligned `K` (multiple of `group_elems = 32`) + 16B-aligned origin
    ///    MUST preserve proven alignment and emit `ld.global.v2.u32` (not
    ///    degrade to alignment `1`).
    #[test]
    fn m7bh9q_2_q8_mma16_b_unaligned_rejects_v4_and_runtime_m_rank2_a_emits_pair_loads() {
        use seismic_operand::{
            BackendTarget, DecodePlacement, ExecutableOperandRecipe, GroupFold, OperandFormat,
            OperandView, TargetCapabilities,
        };
        use seismic_schedule::{derive_tile_pipeline_spec, ScheduledGraph};

        let a_tensor = TensorId(0);
        let b_tensor = TensorId(1);
        let c_tensor = TensorId(2);
        let s8_spec = super::test_device::dense_atom(
            16,
            8,
            32,
            MatrixElem::S8,
            MatrixElem::S8,
            MatrixElem::S32,
        );
        let a_fmt = OperandFormat::from_registry_name("f16").expect("f16 format");
        let b_fmt =
            OperandFormat::from_registry_name("q8g32s@mma16").expect("q8g32s@mma16 format");
        let a_recipe = ExecutableOperandRecipe::try_new(
            a_fmt.clone(),
            OperandView::QuantizeActivationI8,
            None,
            DecodePlacement::SharedTile,
            Some(s8_spec.clone()),
            None,
            Vec::new(),
            false,
        )
        .expect("a_recipe");
        let b_recipe = ExecutableOperandRecipe::try_new(
            b_fmt.clone(),
            OperandView::ExactSignedI8 { code_multiplier: 1 },
            Some(GroupFold {
                group_elems: 32,
                has_min_bias: false,
                has_external_tensor_scale: false,
            }),
            DecodePlacement::SharedTile,
            Some(s8_spec.clone()),
            None,
            Vec::new(),
            false,
        )
        .expect("b_recipe");
        let node = ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![],
                recipes: vec![(a_tensor, a_recipe), (b_tensor, b_recipe)],
                tile_m: 64,
                tile_n: 64,
                tile_k: 32,
                stages: 2,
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
                val: ValId(1),
                residency: ValueResidency::Global(c_tensor),
                consumers: vec![],
            }],
        };
        let graph = ScheduledGraph {
            nodes: vec![node.clone()],
        };
        let target = super::test_device::TestDeviceBuilder::cuda_sm120()
            .with_max_ctas_per_sm(24)
            .with_smem(100 * 1024, 100 * 1024)
            .with_matrix_atoms(vec![s8_spec.clone()])
            .build();
        let caps = TargetCapabilities::from_backend(
            BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            32,
        );
        let spec = derive_tile_pipeline_spec(&graph, [128, 1, 1], &target, 1)
            .expect("plan int8 group fold pipeline for q8_0_g32_mma16");

        let stage = DoubleBufferedTileStage {
            spec: s8_spec,
            a_tensor,
            b_tensor,
            tile_m: spec.tile_m,
            tile_n: spec.tile_n,
            tile_k: spec.tile_k,
            stages: spec.stage_count,
            use_cp_async: false,
            a_needs_e2m1_quant: false,
            a_planes: a_fmt.planes().cloned(),
            a_bytes_per_block: a_fmt.bytes_per_block(),
            a_elems_per_block: a_fmt.elems_per_block(),
            a_resident: None,
            b_planes: b_fmt.planes().cloned(),
            b_bytes_per_block: b_fmt.bytes_per_block(),
            b_elems_per_block: b_fmt.elems_per_block(),
            b_resident: None,
        };

        let mut ctx = LoweringContext::default();
        ctx.abi.tensor_ordinals.insert(a_tensor, 0);
        ctx.abi.tensor_ordinals.insert(b_tensor, 1);
        ctx.abi.tensor_ordinals.insert(c_tensor, 2);
        ctx.abi.tensor_elem_bytes.insert(a_tensor, 2);
        ctx.abi.tensor_dtypes.insert(a_tensor, DType::F16);
        ctx.abi.tensor_elem_bytes.insert(b_tensor, 1);
        ctx.abi.tensor_elem_bytes.insert(c_tensor, 4);
        ctx.abi.tensor_formats.insert(a_tensor, a_fmt);
        ctx.abi.tensor_formats.insert(b_tensor, b_fmt);
        // Rank-2 A with runtime M (Param) and static K = 128, loaded via `stride_params`,
        // with 16B-aligned origin.
        ctx.abi.tensor_origin_aligned_16b.insert(a_tensor);
        ctx.abi.tensor_extents.insert(
            a_tensor,
            vec![
                SymExpr::Extent {
                    tensor: a_tensor,
                    axis: 0,
                },
                SymExpr::Const(128),
            ],
        );
        ctx.abi.tensor_strides.insert(
            a_tensor,
            vec![SymExpr::Const(128), SymExpr::Const(1)],
        );
        ctx.abi.extent_params.insert((a_tensor, 0), 0);
        ctx.abi.extent_params.insert((a_tensor, 1), 1);
        ctx.abi.stride_params.insert((a_tensor, 0), 2);
        ctx.abi.stride_params.insert((a_tensor, 1), 3);

        // B is a view four bytes into another tensor's binding.
        let bound_b = TensorId(203);
        ctx.abi.tensor_ordinals.insert(bound_b, 1);
        ctx.abi.tensor_origin_aligned_16b.insert(bound_b);
        ctx.abi
            .tensor_byte_offsets
            .insert(b_tensor, SymExpr::Const(4));
        ctx.abi.tensor_extents.insert(
            b_tensor,
            vec![SymExpr::Const(64), SymExpr::Const(128)],
        );
        ctx.abi.tensor_strides.insert(
            b_tensor,
            vec![SymExpr::Const(128), SymExpr::Const(1)],
        );
        ctx.abi.tensor_extents.insert(
            c_tensor,
            vec![
                SymExpr::Extent {
                    tensor: a_tensor,
                    axis: 0,
                },
                SymExpr::Const(64),
            ],
        );
        ctx.abi.tensor_strides.insert(
            c_tensor,
            vec![SymExpr::Const(64), SymExpr::Const(1)],
        );

        let env = LowerEnv::<PtxEmitter>::new(&ctx);
        env.state.borrow_mut().tile_pipeline = Some(spec.clone());
        let ptx = PtxEmitter::new(
            PtxArch::Sm120,
            "m7bh9q_2_alignment",
            ctx.direct_launch_abi(),
        );
        assert!(
            spec.uses_quantized_int8_group_fold(),
            "q8g32s@mma16 S8 recipe must derive QuantizedInt8GroupFold pipeline"
        );
        emit_quantized_int8_group_fold_pipeline(&ptx, &node, &stage, &spec, &env)
            .expect("emit q8g32s@mma16 with unaligned B and runtime-M rank-2 A");
        let used_16b = env.take_used_origin_aligned_16b();
        let ptx_src = ptx.finish();

        // The allocation is certified at 16 bytes. Adding 4 gives a 4-byte
        // view, so the scalar word loads still rely on the allocation proof.
        assert_eq!(tensor_base_align_proven(&env, b_tensor), 4);
        assert!(!tensor_base_aligned_16b_proven(&env, b_tensor));
        assert!(
            !ptx_src.contains("ld.global.nc.v4.u32") && !ptx_src.contains("ld.global.v4.u32"),
            "m7bh9q #2: unaligned B (offset=4) must NOT emit v4.u32:\n{ptx_src}"
        );
        assert!(
            used_16b.contains(&bound_b) && !used_16b.contains(&b_tensor),
            "word loads from the +4 view require the binding origin proof only"
        );
        // 2. Runtime-M rank-2 F16 A (with `stride_params` and static K=128) MUST emit `ld.global.v2.u32`.
        assert!(
            ptx_src.contains("ld.global.v2.u32"),
            "m7bh9q #2: rank-2 runtime-M F16 A with static K=128 must emit ld.global.v2.u32:\n{ptx_src}"
        );
        assert!(
            used_16b.contains(&a_tensor),
            "m7bh9q #2: rank-2 F16 A using ld.global.v2.u32 must record used_origin_aligned_16b"
        );
    }

    /// Astra `mzx5mu`:
    /// 1. `resolve_b_physical_n_ext` must NEVER substitute logical `C.N` for a
    ///    matrix-planar quantized `B` tensor when `B`'s physical row extent is
    ///    neither in scope nor bound via `extent_params`.
    /// 2. When `extent_params` binds `B`'s physical row extent word, planar
    ///    addressing reads that word instead of logical `C.N`.
    #[test]
    fn mzx5mu_planar_b_physical_n_never_substitutes_logical_c_n() {
        use crate::ptx::{PtxArch, PtxEmitter};
        use crate::DirectLaunchAbi;

        let b_tensor = TensorId(1);
        let planar_fmt = OperandFormat::from_registry_name("gguf_f8_e4m3_f32_128x128")
            .expect("builtin gguf_f8_e4m3_f32_128x128 planar format");
        assert!(
            planar_fmt
                .physical_address_plan()
                .expect("gguf_f8_e4m3_f32_128x128 plan")
                .plane_offsets_depend_on_n(),
            "gguf_f8_e4m3_f32_128x128 must be matrix-planar (plane offsets depend on physical N)"
        );

        // Case 1: B's row extent references an out-of-scope Param and no extent_params word is bound.
        let mut ctx = LoweringContext::default();
        ctx.abi.tensor_extents.insert(
            b_tensor,
            vec![SymExpr::Param(seismic_loop_ir::ValId(99)), SymExpr::Const(128)],
        );
        let env = LowerEnv::<PtxEmitter>::new(&ctx);
        let ptx = PtxEmitter::new(
            PtxArch::Sm120,
            "mzx5mu_planar_reject",
            DirectLaunchAbi {
                buffer_count: 2,
                word_count: 2,
            },
        );
        let logical_n = ResolvedExtent {
            runtime: ptx.const_u32(64),
            static_val: Some(64),
        };
        let err = resolve_b_physical_n_ext(&ptx, None, b_tensor, &planar_fmt, logical_n, &env)
            .err()
            .expect("planar B without in-scope physical N or extent word must fail closed");
        assert!(
            err.contains("refusing to substitute logical output C.N"),
            "unexpected error: {err}"
        );

        // Case 2: Binding B's physical row extent word in `extent_params` succeeds and reads that word.
        let mut ctx_word = LoweringContext::default();
        ctx_word.abi.tensor_extents.insert(
            b_tensor,
            vec![SymExpr::Param(seismic_loop_ir::ValId(99)), SymExpr::Const(128)],
        );
        ctx_word.abi.extent_params.insert((b_tensor, 0), 1);
        let env_word = LowerEnv::<PtxEmitter>::new(&ctx_word);
        let ptx_word = PtxEmitter::new(
            PtxArch::Sm120,
            "mzx5mu_planar_word",
            DirectLaunchAbi {
                buffer_count: 2,
                word_count: 2,
            },
        );
        let logical_n_w = ResolvedExtent {
            runtime: ptx_word.const_u32(64),
            static_val: Some(64),
        };
        let resolved =
            resolve_b_physical_n_ext(&ptx_word, None, b_tensor, &planar_fmt, logical_n_w, &env_word)
                .expect("planar B with bound physical extent word must resolve");
        assert_eq!(
            resolved.static_val, None,
            "physical extent word must be loaded dynamically (never silently folded to logical C.N=64)"
        );
    }

    /// Astra `mzx5mu`: `resolve_mma_extents` must reject contradictory direct-lowering
    /// `m_extent` / `n_extent` overrides when `C`'s resolved shape disagrees.
    #[test]
    fn mzx5mu_resolve_mma_extents_rejects_contradictory_m_and_n_overrides() {
        use crate::ptx::{PtxArch, PtxEmitter};
        use crate::DirectLaunchAbi;
        use seismic_schedule::{
            ExecutionMapping, ResultEdge, ScheduledNode, ScheduledNodeKind, ValueResidency,
        };

        let a_tensor = TensorId(0);
        let b_tensor = TensorId(1);
        let c_tensor = TensorId(2);
        let node = ScheduledNode {
            work_domains: vec![],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![],
                recipes: vec![],
                tile_m: 16,
                tile_n: 16,
                tile_k: 16,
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
                val: seismic_loop_ir::ValId(0),
                residency: ValueResidency::Global(c_tensor),
                consumers: vec![],
            }],
        };

        let base_ctx = || {
            let mut ctx = LoweringContext::default();
            ctx.abi
                .tensor_extents
                .insert(a_tensor, vec![SymExpr::Const(32), SymExpr::Const(128)]);
            ctx.abi
                .tensor_extents
                .insert(b_tensor, vec![SymExpr::Const(64), SymExpr::Const(128)]);
            ctx.abi
                .tensor_extents
                .insert(c_tensor, vec![SymExpr::Const(32), SymExpr::Const(64)]);
            ctx
        };

        // 1. Contradictory m_extent (16 vs C.M=32) -> Err.
        let mut ctx_bad_m = base_ctx();
        ctx_bad_m.abi.m_extent = Some(16);
        let env_bad_m = LowerEnv::<PtxEmitter>::new(&ctx_bad_m);
        let ptx_m = PtxEmitter::new(
            PtxArch::Sm120,
            "mzx5mu_bad_m",
            DirectLaunchAbi {
                buffer_count: 3,
                word_count: 0,
            },
        );
        let err_m = resolve_mma_extents(&ptx_m, &node, a_tensor, b_tensor, &env_bad_m)
            .err()
            .expect("contradictory m_extent=16 vs C.M=32 must be rejected");
        assert!(
            err_m.contains("contradictory MMA contraction m_extent override"),
            "unexpected m_extent error: {err_m}"
        );

        // 2. Contradictory n_extent (32 vs C.N=64) -> Err.
        let mut ctx_bad_n = base_ctx();
        ctx_bad_n.abi.n_extent = Some(32);
        let env_bad_n = LowerEnv::<PtxEmitter>::new(&ctx_bad_n);
        let ptx_n = PtxEmitter::new(
            PtxArch::Sm120,
            "mzx5mu_bad_n",
            DirectLaunchAbi {
                buffer_count: 3,
                word_count: 0,
            },
        );
        let err_n = resolve_mma_extents(&ptx_n, &node, a_tensor, b_tensor, &env_bad_n)
            .err()
            .expect("contradictory n_extent=32 vs C.N=64 must be rejected");
        assert!(
            err_n.contains("contradictory MMA contraction n_extent override"),
            "unexpected n_extent error: {err_n}"
        );

        // 3. Matching overrides (32, 64) -> Ok.
        let mut ctx_ok = base_ctx();
        ctx_ok.abi.m_extent = Some(32);
        ctx_ok.abi.n_extent = Some(64);
        let env_ok = LowerEnv::<PtxEmitter>::new(&ctx_ok);
        let ptx_ok = PtxEmitter::new(
            PtxArch::Sm120,
            "mzx5mu_ok",
            DirectLaunchAbi {
                buffer_count: 3,
                word_count: 0,
            },
        );
        let (m_ext, n_ext, k_ext) =
            resolve_mma_extents(&ptx_ok, &node, a_tensor, b_tensor, &env_ok)
                .expect("matching m_extent/n_extent overrides must succeed");
        assert_eq!(m_ext.static_val, Some(32));
        assert_eq!(n_ext.static_val, Some(64));
        assert_eq!(k_ext.static_val, Some(128));
    }

    /// Astra `mzvzjx` #3: when output `C`'s resolved trailing shape has a
    /// symbolic `M` or `N` (`C = [R, 32]`), `resolve_mma_extents` must NEVER
    /// allow a direct-lowering `m_extent` / `n_extent` override to silently
    /// replace or widen the symbolic `C` dimension.
    #[test]
    fn mzvzjx_resolve_mma_extents_rejects_override_over_symbolic_c() {
        use crate::ptx::{PtxArch, PtxEmitter};
        use crate::DirectLaunchAbi;
        use seismic_schedule::{
            ExecutionMapping, ResultEdge, ScheduledNode, ScheduledNodeKind, ValueResidency,
        };

        let a_tensor = TensorId(0);
        let b_tensor = TensorId(1);
        let c_tensor = TensorId(2);
        let r_param = ValId(7);
        let node = ScheduledNode {
            work_domains: vec![],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![],
                recipes: vec![],
                tile_m: 16,
                tile_n: 16,
                tile_k: 16,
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
                val: seismic_loop_ir::ValId(0),
                residency: ValueResidency::Global(c_tensor),
                consumers: vec![],
            }],
        };

        // 1. C = [R, 32] (symbolic M in scope) + m_extent = Some(32) -> Err.
        let mut ctx_sym_m = LoweringContext::default();
        ctx_sym_m.abi.param_words.insert(r_param, 0);
        ctx_sym_m
            .abi
            .tensor_extents
            .insert(a_tensor, vec![SymExpr::Param(r_param), SymExpr::Const(128)]);
        ctx_sym_m
            .abi
            .tensor_extents
            .insert(b_tensor, vec![SymExpr::Const(32), SymExpr::Const(128)]);
        ctx_sym_m
            .abi
            .tensor_extents
            .insert(c_tensor, vec![SymExpr::Param(r_param), SymExpr::Const(32)]);
        ctx_sym_m.abi.m_extent = Some(32);

        let env_sym_m = LowerEnv::<PtxEmitter>::new(&ctx_sym_m);
        let ptx_m = PtxEmitter::new(
            PtxArch::Sm120,
            "mzvzjx_sym_c_m",
            DirectLaunchAbi {
                buffer_count: 3,
                word_count: 1,
            },
        );
        let err_m = resolve_mma_extents(&ptx_m, &node, a_tensor, b_tensor, &env_sym_m)
            .err()
            .expect("m_extent=Some(32) must NOT override symbolic C=[R, 32]");
        assert!(
            err_m.contains("contradictory MMA contraction m_extent override"),
            "unexpected symbolic C.M override error: {err_m}"
        );

        // 2. Without m_extent override, C = [R, 32] resolves dynamically (static_val == None).
        ctx_sym_m.abi.m_extent = None;
        let env_dyn_m = LowerEnv::<PtxEmitter>::new(&ctx_sym_m);
        let ptx_dyn = PtxEmitter::new(
            PtxArch::Sm120,
            "mzvzjx_dyn_c_m",
            DirectLaunchAbi {
                buffer_count: 3,
                word_count: 1,
            },
        );
        let (m_ext, n_ext, k_ext) =
            resolve_mma_extents(&ptx_dyn, &node, a_tensor, b_tensor, &env_dyn_m)
                .expect("symbolic C=[R, 32] without m_extent override must succeed");
        assert_eq!(m_ext.static_val, None);
        assert_eq!(n_ext.static_val, Some(32));
        assert_eq!(k_ext.static_val, Some(128));

        // 3. C = [32, R] (symbolic N in scope) + n_extent = Some(32) -> Err.
        let mut ctx_sym_n = LoweringContext::default();
        ctx_sym_n.abi.param_words.insert(r_param, 0);
        ctx_sym_n
            .abi
            .tensor_extents
            .insert(a_tensor, vec![SymExpr::Const(32), SymExpr::Const(128)]);
        ctx_sym_n
            .abi
            .tensor_extents
            .insert(b_tensor, vec![SymExpr::Param(r_param), SymExpr::Const(128)]);
        ctx_sym_n
            .abi
            .tensor_extents
            .insert(c_tensor, vec![SymExpr::Const(32), SymExpr::Param(r_param)]);
        ctx_sym_n.abi.n_extent = Some(32);

        let env_sym_n = LowerEnv::<PtxEmitter>::new(&ctx_sym_n);
        let ptx_n = PtxEmitter::new(
            PtxArch::Sm120,
            "mzvzjx_sym_c_n",
            DirectLaunchAbi {
                buffer_count: 3,
                word_count: 1,
            },
        );
        let err_n = resolve_mma_extents(&ptx_n, &node, a_tensor, b_tensor, &env_sym_n)
            .err()
            .expect("n_extent=Some(32) must NOT override symbolic C=[32, R]");
        assert!(
            err_n.contains("contradictory MMA contraction n_extent override"),
            "unexpected symbolic C.N override error: {err_n}"
        );
    }

    /// Astra `mzja96`: combined concurrent DAG scratch + contract slots that are
    /// each individually under the CTA SMEM cap but jointly over cap MUST fail
    /// closed (never self-capping to `requested_bytes + padding`).
    #[test]
    fn mzja96_combined_concurrent_scratch_and_contract_slots_over_cap_fail_closed() {
        use crate::ptx::{PtxArch, PtxEmitter};
        use crate::DirectLaunchAbi;

        let cap_bytes = 16 * 1024u32;
        let scratch_bytes = 10 * 1024u32; // individually under 16 KiB
        let contract_a = 4 * 1024u32;
        let contract_b = 4 * 1024u32; // 8 KiB total: individually under 16 KiB, jointly 18 KiB > 16 KiB

        // Order 1: DAG scratch first (10 KiB), then contract slots (8 KiB) -> FAIL CLOSED.
        let ctx = LoweringContext::default();
        let env1 = LowerEnv::<PtxEmitter>::new(&ctx).with_cta_smem_budget_bytes(cap_bytes);
        let ptx1 = PtxEmitter::new(
            PtxArch::Sm120,
            "mzja96_scratch_then_contract",
            DirectLaunchAbi::new(1, 0),
        );
        env1.try_dag_scratch_smem_base(&ptx1, scratch_bytes)
            .expect("10 KiB DAG scratch individually fits in 16 KiB CTA cap");
        assert_eq!(env1.allocated_smem_bytes(), scratch_bytes);
        assert_eq!(env1.remaining_cta_smem_bytes(), cap_bytes - scratch_bytes);

        let err1 = solve_cta_smem_slots(
            &ptx1,
            &env1,
            "mzja96_contract_slots",
            &[
                (SMEM_SLOT_MMA_STAGE_A, 16, contract_a),
                (SMEM_SLOT_MMA_STAGE_B, 16, contract_b),
            ],
        )
        .expect_err("10 KiB scratch + 8 KiB contract slots > 16 KiB cap must fail closed");
        assert!(
            err1.contains("exceeds remaining budget") || err1.contains("budget"),
            "expected SMEM budget overrun error, got: {err1}"
        );

        // Order 2: Contract slots first (8 KiB), then DAG scratch (10 KiB) -> FAIL CLOSED.
        let env2 = LowerEnv::<PtxEmitter>::new(&ctx).with_cta_smem_budget_bytes(cap_bytes);
        let ptx2 = PtxEmitter::new(
            PtxArch::Sm120,
            "mzja96_contract_then_scratch",
            DirectLaunchAbi::new(1, 0),
        );
        solve_cta_smem_slots(
            &ptx2,
            &env2,
            "mzja96_contract_slots",
            &[
                (SMEM_SLOT_MMA_STAGE_A, 16, contract_a),
                (SMEM_SLOT_MMA_STAGE_B, 16, contract_b),
            ],
        )
        .expect("8 KiB contract slots individually fit in 16 KiB CTA cap");
        assert_eq!(env2.allocated_smem_bytes(), contract_a + contract_b);

        let err2 = env2
            .try_dag_scratch_smem_base(&ptx2, scratch_bytes)
            .expect_err("8 KiB contract slots + 10 KiB DAG scratch > 16 KiB cap must fail closed");
        assert!(
            err2.contains("exceeds remaining budget") || err2.contains("budget"),
            "expected SMEM budget overrun error, got: {err2}"
        );

        // Order 3: Single contract allocation exceeding real CTA cap (20 KiB > 16 KiB) -> FAIL CLOSED.
        let env3 = LowerEnv::<PtxEmitter>::new(&ctx).with_cta_smem_budget_bytes(cap_bytes);
        let ptx3 = PtxEmitter::new(
            PtxArch::Sm120,
            "mzja96_single_over_cap",
            DirectLaunchAbi::new(1, 0),
        );
        let err3 = solve_cta_smem_slot(
            &ptx3,
            &env3,
            "mzja96_oversize",
            "oversize_tile",
            16,
            20 * 1024,
        )
        .expect_err("20 KiB contract slot > 16 KiB cap must fail closed");
        assert!(
            err3.contains("exceeds remaining budget") || err3.contains("budget"),
            "expected SMEM budget overrun error, got: {err3}"
        );
    }

    /// Astra `mzja96`: same-size slots placed at different legal offsets in
    /// `LaunchLocalSmemLayout` (A@0, B@256 vs A@256, B@0) MUST be reflected
    /// verbatim in emitted PTX SMEM addresses from ONE `PlannedSmemArena`.
    #[test]
    fn mzja96_same_size_different_legal_offsets_reflected_verbatim_in_emitted_ptx() {
        use crate::ptx::{PtxArch, PtxEmitter};
        use crate::DirectLaunchAbi;
        use seismic_schedule::scratch::{
            LaunchLocalSmemLayout, LocalTempAllocation, ParticipantKind,
        };

        let make_layout = |off_a: u32, off_b: u32| LaunchLocalSmemLayout {
            total_smem_bytes: 512,
            allocations: vec![
                LocalTempAllocation {
                    id: SMEM_SLOT_MMA_STAGE_A.to_string(),
                    byte_offset: off_a,
                    byte_len: 256,
                    align_bytes: 16,
                    participant: ParticipantKind::CrossLaneCollective,
                },
                LocalTempAllocation {
                    id: SMEM_SLOT_MMA_STAGE_B.to_string(),
                    byte_offset: off_b,
                    byte_len: 256,
                    align_bytes: 16,
                    participant: ParticipantKind::CrossLaneCollective,
                },
            ],
        };

        let emit_for_offsets = |name: &str, off_a: u32, off_b: u32| -> String {
            let ctx = LoweringContext::default();
            let env = LowerEnv::<PtxEmitter>::new(&ctx)
                .with_cta_smem_budget_bytes(4096)
                .with_kernel_local_layout(make_layout(off_a, off_b), vec![]);
            let ptx = PtxEmitter::new(PtxArch::Sm120, name, DirectLaunchAbi::new(1, 0));
            // Check out `tile_a` and `tile_b` in two separate calls (mirroring
            // `PrefillOperandStage` for A and B) to verify ONE single arena is
            // opened and custom offsets are preserved verbatim.
            let addr_a = solve_cta_smem_slot(&ptx, &env, "mzja96_a", SMEM_SLOT_MMA_STAGE_A, 16, 256)
                .expect("checkout mma_stage_a from kernel_local_layout");
            let addr_b = solve_cta_smem_slot(&ptx, &env, "mzja96_b", SMEM_SLOT_MMA_STAGE_B, 16, 256)
                .expect("checkout mma_stage_b from kernel_local_layout");
            ptx.st_shared_u32(addr_a, ptx.const_u32(0x1111_1111));
            ptx.st_shared_u32(addr_b, ptx.const_u32(0x2222_2222));
            assert_eq!(env.allocated_smem_bytes(), 512);
            ptx.finish()
        };

        let ptx_ab = emit_for_offsets("mzja96_a0_b256", 0, 256);
        let ptx_ba = emit_for_offsets("mzja96_a256_b0", 256, 0);

        for (label, ptx) in [("A@0,B@256", &ptx_ab), ("A@256,B@0", &ptx_ba)] {
            assert!(
                ptx.contains(".shared .align 16 .b8 planned_smem_arena[512]"),
                "{label}: expected single 512B planned_smem_arena:\n{ptx}"
            );
            assert_eq!(
                ptx.matches(".shared .align").count(),
                1,
                "{label}: must open exactly ONE shared arena slab:\n{ptx}"
            );
            assert!(
                ptx.contains("0x00000100"),
                "{label}: expected explicit 256-byte (0x00000100) offset in emitted PTX:\n{ptx}"
            );
        }

        // Extract the exact `st.shared.u32 [reg], val` lines for both sentinels
        // and verify which sentinel uses the offset-256 derived register vs the
        // offset-0 base register.
        let find_store_reg = |ptx: &str, val_lit: &str| -> String {
            let mov_line = ptx
                .lines()
                .find(|l| l.contains("mov.u32") && l.contains(val_lit))
                .unwrap_or_else(|| panic!("missing mov for {val_lit} in:\n{ptx}"));
            let val_reg = mov_line
                .split_whitespace()
                .nth(1)
                .unwrap()
                .trim_end_matches(',');
            let st_line = ptx
                .lines()
                .find(|l| l.contains("st.shared.u32") && l.contains(val_reg))
                .unwrap_or_else(|| panic!("missing st.shared.u32 for {val_reg} in:\n{ptx}"));
            let lb = st_line.find('[').unwrap();
            let rb = st_line.find(']').unwrap();
            st_line[lb + 1..rb].trim().to_string()
        };
        let is_offset_256_reg = |ptx: &str, reg: &str| -> bool {
            let off_reg = ptx
                .lines()
                .find(|l| l.contains("mov.u32") && l.contains("0x00000100"))
                .and_then(|l| l.split_whitespace().nth(1))
                .map(|r| r.trim_end_matches(','))
                .unwrap_or("");
            !off_reg.is_empty()
                && ptx.lines().any(|l| {
                    l.trim_start().starts_with(&format!("add.u32 {reg},"))
                        && l.contains(off_reg)
                })
        };

        let a_reg_ab = find_store_reg(&ptx_ab, "0x11111111");
        let b_reg_ab = find_store_reg(&ptx_ab, "0x22222222");
        assert!(
            !is_offset_256_reg(&ptx_ab, &a_reg_ab) && is_offset_256_reg(&ptx_ab, &b_reg_ab),
            "Layout(A@0, B@256): expected A at base+0 ({a_reg_ab}) and B at base+256 ({b_reg_ab}):\n{ptx_ab}"
        );

        let a_reg_ba = find_store_reg(&ptx_ba, "0x11111111");
        let b_reg_ba = find_store_reg(&ptx_ba, "0x22222222");
        assert!(
            is_offset_256_reg(&ptx_ba, &a_reg_ba) && !is_offset_256_reg(&ptx_ba, &b_reg_ba),
            "Layout(A@256, B@0): expected A at base+256 ({a_reg_ba}) and B at base+0 ({b_reg_ba}):\n{ptx_ba}"
        );
    }

    #[test]
    fn double_buffered_tile_pipeline_widens_bf16_and_f16_acc_to_f32_on_metal_msl() {
        for (acc_elem, input_dtype, expected_store_ty, expected_cvt) in [
            (
                MatrixElem::BF16,
                DType::BF16,
                "threadgroup bfloat*",
                "float(as_type<bfloat>(",
            ),
            (
                MatrixElem::F16,
                DType::F16,
                "threadgroup half*",
                "float(as_type<half>(",
            ),
        ] {
            let a_tensor = TensorId(0);
            let b_tensor = TensorId(1);
            let c_tensor = TensorId(2);
            let mma = super::test_device::dense_atom(8, 8, 8, acc_elem, acc_elem, acc_elem);
            let stage = DoubleBufferedTileStage {
                spec: mma,
                a_tensor,
                b_tensor,
                tile_m: 16,
                tile_n: 16,
                tile_k: 16,
                stages: 2,
                use_cp_async: false,
                a_needs_e2m1_quant: false,
                a_planes: None,
                a_bytes_per_block: 2,
                a_elems_per_block: 1,
                a_resident: None,
                b_planes: None,
                b_bytes_per_block: 2,
                b_elems_per_block: 1,
                b_resident: None,
            };
            let node = ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::Contract {
                    contract_map: None,
                    stmts: vec![],
                    recipes: vec![],
                    tile_m: 16,
                    tile_n: 16,
                    tile_k: 16,
                    stages: 2,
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
                    val: ValId(1),
                    residency: ValueResidency::Global(c_tensor),
                    consumers: vec![],
                }],
            };

            let mut ctx = LoweringContext::default();
            ctx.abi.tensor_ordinals.insert(a_tensor, 0);
            ctx.abi.tensor_ordinals.insert(b_tensor, 1);
            ctx.abi.tensor_ordinals.insert(c_tensor, 2);
            ctx.abi.tensor_elem_bytes.insert(a_tensor, 2);
            ctx.abi.tensor_elem_bytes.insert(b_tensor, 2);
            ctx.abi.tensor_elem_bytes.insert(c_tensor, 4);
            ctx.abi.tensor_dtypes.insert(a_tensor, input_dtype);
            ctx.abi.tensor_dtypes.insert(b_tensor, input_dtype);
            ctx.abi.tensor_dtypes.insert(c_tensor, DType::F32);
            ctx.abi
                .tensor_extents
                .insert(a_tensor, vec![SymExpr::Const(32), SymExpr::Const(64)]);
            ctx.abi
                .tensor_extents
                .insert(b_tensor, vec![SymExpr::Const(64), SymExpr::Const(64)]);
            ctx.abi
                .tensor_extents
                .insert(c_tensor, vec![SymExpr::Const(32), SymExpr::Const(64)]);

            let env = LowerEnv::<crate::msl::MslEmitter>::new(&ctx);
            let msl_b = crate::msl::MslEmitter::new(
                crate::msl::MslVersion::Metal3_2,
                "double_buf_narrow_acc_to_f32",
                ctx.direct_launch_abi(),
            );
            stage
                .emit(&msl_b, &node, &env)
                .unwrap_or_else(|err| {
                    panic!(
                        "emit_double_buffered_tile_pipeline({acc_elem:?} -> F32) must lower cleanly: {err}"
                    )
                });
            let msl = msl_b.finish();
            assert!(
                msl.contains("simdgroup_store(") && msl.contains(expected_store_ty),
                "expected simdgroup_store to {expected_store_ty} in MSL:\n{msl}"
            );
            assert!(
                msl.contains(expected_cvt),
                "expected widening conversion `{expected_cvt}` in MSL:\n{msl}"
            );
            assert!(
                msl.contains("*reinterpret_cast<device float*>("),
                "expected F32 global store in MSL:\n{msl}"
            );
        }
    }

    /// Regression for CUDA error 716 (`0x2012` / `0x2042` misaligned 16B shared read):
    /// quantized `q8g32s` (`elems_per_block = 32`, `bytes_per_block = 36`, `tile_k = 32`,
    /// `k_substeps = 2`, `b_ks_col_bytes = 18 = 0x12`, `b_sub_row_bytes = 48 = 0x30`)
    /// routed into `DoubleBufferedTileStage::emit`'s dense `Interleaved` MMA path MUST
    /// fail closed on ALL backends (CUDA PTX, Vulkan SPIR-V, Metal MSL) instead of
    /// emitting misaligned `0x...2` `ldmatrix` / `OpCooperativeMatrixLoadKHR` / `simdgroup_load`.
    #[test]
    fn double_buffered_dense_mma_rejects_quantized_q8g32s_across_all_backends() {
        let a_tensor = TensorId(0);
        let b_tensor = TensorId(1);
        let c_tensor = TensorId(2);
        let q8_fmt = OperandFormat::from_registry_name("q8g32s").expect("q8g32s format");
        let f16_id = seismic_lang::registry::representation("f16").expect("f16");
        let f32_id = seismic_lang::registry::representation("f32").expect("f32");

        let mma_cuda = super::test_device::dense_atom(16, 8, 16, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32);
        let mut mma_vulkan = super::test_device::dense_atom(16, 16, 16, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32);
        mma_vulkan.layout = MatrixLayoutTransparency::OpaqueCooperative;
        let mma_metal = super::test_device::dense_atom(8, 8, 8, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32);

        let make_stage = |spec: MatrixAtomSpec| DoubleBufferedTileStage {
            spec,
            a_tensor,
            b_tensor,
            tile_m: 64,
            tile_n: 64,
            tile_k: 32,
            stages: 2,
            use_cp_async: false,
            a_needs_e2m1_quant: false,
            a_planes: None,
            a_bytes_per_block: 2,
            a_elems_per_block: 1,
            a_resident: None,
            b_planes: None,
            b_bytes_per_block: q8_fmt.bytes_per_block(),
            b_elems_per_block: q8_fmt.elems_per_block(),
            b_resident: None,
        };

        let node = ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![],
                recipes: vec![],
                tile_m: 64,
                tile_n: 64,
                tile_k: 32,
                stages: 2,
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
                val: ValId(1),
                residency: ValueResidency::Global(c_tensor),
                consumers: vec![],
            }],
        };

        let mut ctx = LoweringContext::default();
        ctx.abi.tensor_ordinals.insert(a_tensor, 0);
        ctx.abi.tensor_ordinals.insert(b_tensor, 1);
        ctx.abi.tensor_ordinals.insert(c_tensor, 2);
        ctx.abi.tensor_elem_bytes.insert(a_tensor, 2);
        ctx.abi.tensor_elem_bytes.insert(b_tensor, 2);
        ctx.abi.tensor_elem_bytes.insert(c_tensor, 4);
        ctx.abi.tensor_dtypes.insert(a_tensor, DType::F16);
        ctx.abi.tensor_dtypes.insert(b_tensor, DType::F16);
        ctx.abi.tensor_dtypes.insert(c_tensor, DType::F32);
        ctx.abi
            .tensor_formats
            .insert(a_tensor, OperandFormat::dense(f16_id, DType::F16));
        ctx.abi.tensor_formats.insert(b_tensor, q8_fmt.clone());
        ctx.abi
            .tensor_formats
            .insert(c_tensor, OperandFormat::dense(f32_id, DType::F32));
        ctx.abi
            .tensor_extents
            .insert(a_tensor, vec![SymExpr::Const(64), SymExpr::Const(64)]);
        ctx.abi
            .tensor_extents
            .insert(b_tensor, vec![SymExpr::Const(64), SymExpr::Const(64)]);
        ctx.abi
            .tensor_extents
            .insert(c_tensor, vec![SymExpr::Const(64), SymExpr::Const(64)]);

        // 1. CUDA PTX sm_86
        let ptx_b = crate::ptx::PtxEmitter::new(
            crate::ptx::PtxTarget::SM86,
            "q8_dense_mma_reject_ptx",
            ctx.direct_launch_abi(),
        );
        let ptx_env = LowerEnv::<crate::ptx::PtxEmitter>::new(&ctx);
        let err_ptx = make_stage(mma_cuda.clone())
            .emit(&ptx_b, &node, &ptx_env)
            .expect_err("PTX dense Interleaved MMA must reject quantized q8g32s B");
        assert!(
            err_ptx.contains("quantized"),
            "expected quantized-operand rejection on PTX, got: {err_ptx}"
        );

        // 2. Vulkan SPIR-V 1.3
        let spv_b = crate::spirv::SpirvEmitter::new(
            crate::spirv::SpirvTarget::vulkan_1_3_coop_mat(),
            "q8_dense_mma_reject_spv",
            ctx.direct_launch_abi(),
        );
        let spv_env = LowerEnv::<crate::spirv::SpirvEmitter>::new(&ctx);
        let err_spv = make_stage(mma_vulkan)
            .emit(&spv_b, &node, &spv_env)
            .expect_err("SPIR-V dense Interleaved MMA must reject quantized q8g32s B");
        assert!(
            err_spv.contains("quantized"),
            "expected quantized-operand rejection on SPIR-V, got: {err_spv}"
        );

        // 3. Metal MSL 3.2
        let msl_b = crate::msl::MslEmitter::new(
            crate::msl::MslVersion::Metal3_2,
            "q8_dense_mma_reject_msl",
            ctx.direct_launch_abi(),
        );
        let msl_env = LowerEnv::<crate::msl::MslEmitter>::new(&ctx);
        let err_msl = make_stage(mma_metal)
            .emit(&msl_b, &node, &msl_env)
            .expect_err("MSL dense Interleaved MMA must reject quantized q8g32s B");
        assert!(
            err_msl.contains("quantized"),
            "expected quantized-operand rejection on MSL, got: {err_msl}"
        );
    }

    #[test]
    fn ldmatrix_helpers_reject_misaligned_col_offset_and_narrow_swizzle() {
        let ptx = crate::ptx::PtxEmitter::new(
            crate::ptx::PtxTarget::SM86,
            "ldm_align_guard",
            crate::DirectLaunchAbi::new(1, 0),
        );
        let ctx = LoweringContext::default();
        let env = LowerEnv::new(&ctx);
        let smem = env
            .alloc_dedicated_cta_smem_slot(&ptx, "ldm_align_guard", "tile", 16, 4096)
            .expect("planned smem tile");
        let zero = ptx.const_u32(0);
        let lane = ptx.subgroup_lane_id();

        // Residue-2 (0x12 = 18B) column offset must fail closed for both A and B.
        let err_a = load_a_smem_frag_ldmatrix(
            &ptx,
            MatrixElem::F16,
            smem,
            48,
            18,
            zero,
            true,
            16,
            zero,
            zero,
            None,
        )
        .err()
        .expect("load_a_smem_frag_ldmatrix must reject 18B (0x12) col offset");
        assert!(err_a.contains("16-byte aligned column offset"), "{err_a}");

        let err_b = load_b_smem_frags_ldmatrix(
            &ptx,
            MatrixElem::F16,
            smem,
            48,
            18,
            &[zero],
            true,
            8,
            lane,
            None,
        )
        .err()
        .expect("load_b_smem_frags_ldmatrix must reject 18B (0x12) col offset");
        assert!(err_b.contains("16-byte aligned column offset"), "{err_b}");

        // 4B swizzle atom (atom_shift = 2) would misalign 16B ldmatrix loads.
        let bad_swz = SmemXorSwizzleSpec {
            row_shift: 0,
            chunk_mask: 3,
            atom_shift: 2,
        };
        let err_swz = load_b_smem_frags_ldmatrix(
            &ptx,
            MatrixElem::F16,
            smem,
            48,
            0,
            &[zero],
            true,
            8,
            lane,
            Some(bad_swz),
        )
        .err()
        .expect("load_b_smem_frags_ldmatrix must reject 4B swizzle atom");
        assert!(err_swz.contains("atom_shift"), "{err_swz}");
    }

    #[test]
    fn hopper_sm90_wgmma_and_blackwell_sm120_sm121_mma_pipeline_legality() {
        use seismic_operand::recipe::{MatrixScaleFormat, MatrixScaleSupport};
        use seismic_schedule::{
            CtaSwizzlePolicy, EpilogueFusionPolicy, InlineDequantStage, LaunchLocalSmemLayout,
            ResultEdge, TileAsyncLoadKind, TilePipelineSpec, WarpRoleSplit,
        };

        let a_tensor = TensorId(0);
        let b_tensor = TensorId(1);
        let c_tensor = TensorId(2);

        let build_dense_env_and_node =
            |spec: MatrixAtomSpec,
             a_dt: DType,
             b_dt: DType,
             c_dt: DType,
             elem_bytes: u32,
             c_elem_bytes: u32,
             tile_m: u32,
             tile_n: u32,
             tile_k: u32,
             warps_m: u32,
             warps_n: u32,
             block_threads: u32| {
                let mut ctx = LoweringContext::default();
                ctx.abi.tensor_ordinals.insert(a_tensor, 0);
                ctx.abi.tensor_ordinals.insert(b_tensor, 1);
                ctx.abi.tensor_ordinals.insert(c_tensor, 2);
                ctx.abi.tensor_elem_bytes.insert(a_tensor, elem_bytes);
                ctx.abi.tensor_elem_bytes.insert(b_tensor, elem_bytes);
                ctx.abi.tensor_elem_bytes.insert(c_tensor, c_elem_bytes);
                ctx.abi.tensor_dtypes.insert(a_tensor, a_dt);
                ctx.abi.tensor_dtypes.insert(b_tensor, b_dt);
                ctx.abi.tensor_dtypes.insert(c_tensor, c_dt);
                ctx.abi
                    .tensor_extents
                    .insert(a_tensor, vec![SymExpr::Const(64), SymExpr::Const(64)]);
                ctx.abi
                    .tensor_extents
                    .insert(b_tensor, vec![SymExpr::Const(64), SymExpr::Const(64)]);
                ctx.abi
                    .tensor_extents
                    .insert(c_tensor, vec![SymExpr::Const(64), SymExpr::Const(64)]);

                let wgmma_swizzle = if matches!(spec.scope, MatrixAtomScope::Warpgroup { .. }) {
                    Some(
                        seismic_operand::LinearLayoutF2::smem_xor_swizzle(3, 2)
                            .expect("valid B64 Hopper wgmma swizzle"),
                    )
                } else {
                    None
                };
                let tp = TilePipelineSpec {
                    mma: spec.clone(),
                    tile_m,
                    tile_n,
                    tile_k,
                    k_substeps: (tile_k / spec.k.max(1)).max(1),
                    stage_count: 2,
                    register_buffered_copy: false,
                    a_load: TileAsyncLoadKind::CpAsync16 {
                        stage_bytes: tile_m * tile_k * elem_bytes,
                        scale_stage_bytes: 0,
                        scale_async: false,
                    },
                    b_load: TileAsyncLoadKind::CpAsync16 {
                        stage_bytes: tile_n * tile_k * elem_bytes,
                        scale_stage_bytes: 0,
                        scale_async: false,
                    },
                    a_dequant: InlineDequantStage::None,
                    b_dequant: InlineDequantStage::None,
                    warp_split: WarpRoleSplit::Uniform { warps_m, warps_n },
                    cta_swizzle: CtaSwizzlePolicy::None,
                    smem_layout: LaunchLocalSmemLayout::default(),
                    a_swizzle: wgmma_swizzle.clone(),
                    b_swizzle: wgmma_swizzle,
                    epilogue: EpilogueFusionPolicy::DirectStoreMasked,
                    cpu_reg_tile: None,
                };
                let stage = DoubleBufferedTileStage {
                    spec: spec.clone(),
                    a_tensor,
                    b_tensor,
                    tile_m,
                    tile_n,
                    tile_k,
                    stages: 2,
                    use_cp_async: true,
                    a_needs_e2m1_quant: false,
                    a_planes: None,
                    a_bytes_per_block: elem_bytes,
                    a_elems_per_block: 1,
                    a_resident: None,
                    b_planes: None,
                    b_bytes_per_block: elem_bytes,
                    b_elems_per_block: 1,
                    b_resident: None,
                };
                let node = ScheduledNode {
                    work_domains: vec![WorkDomainId(0)],
                    kind: ScheduledNodeKind::Contract {
                        contract_map: None,
                        stmts: Vec::new(),
                        recipes: Vec::new(),
                        tile_m,
                        tile_n,
                        tile_k,
                        stages: 2,
                        use_cp_async: true,
                        streaming_loads: false,
                        smem_swizzle: None,
                    },
                    mapping: ExecutionMapping::GpuSimt {
                        cta_axes: [0, 1, 2],
                        warp_axis: 0,
                        lane_axis: 1,
                    },
                    outputs: vec![ResultEdge {
                        val: ValId(0),
                        residency: ValueResidency::Global(c_tensor),
                        consumers: Vec::new(),
                    }],
                };
                (ctx, stage, node, tp, block_threads)
            };

        // 1. Hopper sm_90: Warpgroup wgmma m64n64k16 F16->F32 lowers end-to-end through lower_contract_tiled_pipeline.
        let wgmma_f16 = MatrixAtomSpec::new_dense(
            64,
            64,
            16,
            MatrixElem::F16,
            MatrixElem::F16,
            MatrixElem::F32,
            MatrixAtomScope::Warpgroup { warps: 4 },
            Some(32),
            MatrixLayoutTransparency::ExplicitLaneMap,
        );
        {
            let (ctx, stage, node, tp, block_threads) = build_dense_env_and_node(
                wgmma_f16.clone(),
                DType::F16,
                DType::F16,
                DType::F32,
                2,
                4,
                64,
                64,
                32,
                1,
                1,
                128,
            );
            let sm90 = crate::ptx::PtxEmitter::new(
                crate::ptx::PtxTarget::SM90,
                "hopper_wgmma_f16",
                ctx.direct_launch_abi(),
            );
            let env = LowerEnv::<crate::ptx::PtxEmitter>::new(&ctx);
            env.state.borrow_mut().block_dim_x = Some(block_threads);
            env.state.borrow_mut().tile_pipeline = Some(tp.clone());
            lower_contract_tiled_pipeline(&sm90, &node, &stage, &env)
                .expect("sm_90 must lower Warpgroup wgmma F16->F32 end-to-end");
            let m = sm90.try_finish_module().expect("valid sm_90a wgmma PTX");
            assert!(m.ptx.contains(".target sm_90a\n"), "{}", m.ptx);
            assert!(m.ptx.contains("fence.proxy.async.shared::cta;"), "{}", m.ptx);
            assert!(m.ptx.contains("wgmma.fence.sync.aligned;"), "{}", m.ptx);
            assert!(
                m.ptx.contains("wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "),
                "{}",
                m.ptx
            );
            assert!(m.ptx.contains("wgmma.commit_group.sync.aligned;"), "{}", m.ptx);
            assert!(m.ptx.contains("wgmma.wait_group.sync.aligned 0;"), "{}", m.ptx);
            assert!(!m.ptx.contains("mma.sync.aligned"), "{}", m.ptx);
            assert!(!m.ptx.contains("tcgen05"), "{}", m.ptx);

            // Must FAIL CLOSED (zero silent fallback) on sm_120, sm_121, sm_100, sm_86.
            for bad_target in [
                crate::ptx::PtxTarget::SM120,
                crate::ptx::PtxTarget::SM121,
                crate::ptx::PtxTarget::SM100,
                crate::ptx::PtxTarget::SM86,
            ] {
                let bad = crate::ptx::PtxEmitter::new(
                    bad_target,
                    "wgmma_reject",
                    ctx.direct_launch_abi(),
                );
                let bad_env = LowerEnv::<crate::ptx::PtxEmitter>::new(&ctx);
                bad_env.state.borrow_mut().block_dim_x = Some(block_threads);
                bad_env.state.borrow_mut().tile_pipeline = Some(tp.clone());
                let err = lower_contract_tiled_pipeline(&bad, &node, &stage, &bad_env)
                    .expect_err("wgmma must fail closed on non-sm_90a target");
                assert!(err.contains("sm_90a-only"), "target={bad_target:?}, err={err}");
            }
        }

        // 2. Datacenter Blackwell tcgen05 CtaGroup MUST fail closed on sm_90, sm_120, sm_121 (zero silent fallback).
        let tcgen05_f16 = MatrixAtomSpec {
            m: 128,
            n: 128,
            k: 16,
            a: MatrixElem::F16,
            b: MatrixElem::F16,
            acc: MatrixElem::F32,
            scope: MatrixAtomScope::CtaGroup { ctas: 1 },
            required_subgroup_size: Some(32),
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::OpaqueCooperative,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: None,
            loader_b: None,
        };
        {
            let (ctx, stage, node, tp, block_threads) = build_dense_env_and_node(
                tcgen05_f16,
                DType::F16,
                DType::F16,
                DType::F32,
                2,
                4,
                128,
                128,
                32,
                1,
                1,
                128,
            );
            for target in [
                crate::ptx::PtxTarget::SM90,
                crate::ptx::PtxTarget::SM120,
                crate::ptx::PtxTarget::SM121,
            ] {
                let b = crate::ptx::PtxEmitter::new(target, "tcgen05_reject", ctx.direct_launch_abi());
                let env = LowerEnv::<crate::ptx::PtxEmitter>::new(&ctx);
                env.state.borrow_mut().block_dim_x = Some(block_threads);
                env.state.borrow_mut().tile_pipeline = Some(tp.clone());
                let err = lower_contract_tiled_pipeline(&b, &node, &stage, &env)
                    .expect_err("tcgen05 CtaGroup must fail closed on sm_90/sm_120/sm_121");
                assert!(err.contains("tcgen05"), "target={target:?}, err={err}");
            }
        }

        // 3. Consumer Blackwell sm_120 (RTX 5090) & sm_121 (GB10 Spark):
        //    Legal highest-throughput dense BF16, F16-acc, and dense FP8 paths lower cleanly.
        let bf16_spec = MatrixAtomSpec::new_dense(
            16,
            8,
            16,
            MatrixElem::BF16,
            MatrixElem::BF16,
            MatrixElem::F32,
            MatrixAtomScope::Subgroup,
            Some(32),
            MatrixLayoutTransparency::ExplicitLaneMap,
        );
        let f16_acc_spec = MatrixAtomSpec::new_dense(
            16,
            8,
            16,
            MatrixElem::F16,
            MatrixElem::F16,
            MatrixElem::F16,
            MatrixAtomScope::Subgroup,
            Some(32),
            MatrixLayoutTransparency::ExplicitLaneMap,
        );
        let fp8_spec = MatrixAtomSpec::new_dense(
            16,
            8,
            32,
            MatrixElem::F8E4M3,
            MatrixElem::F8E4M3,
            MatrixElem::F32,
            MatrixAtomScope::Subgroup,
            Some(32),
            MatrixLayoutTransparency::ExplicitLaneMap,
        );

        for (target, expected_ver, expected_tgt) in [
            (crate::ptx::PtxTarget::SM120, ".version 8.7\n", ".target sm_120\n"),
            (crate::ptx::PtxTarget::SM121, ".version 8.8\n", ".target sm_121\n"),
        ] {
            for (spec, a_dt, c_dt, elem_b, c_elem_b, tile_k, expected_mnemonic) in [
                (
                    bf16_spec.clone(),
                    DType::BF16,
                    DType::F32,
                    2u32,
                    4u32,
                    32u32,
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 ",
                ),
                (
                    f16_acc_spec.clone(),
                    DType::F16,
                    DType::F16,
                    2u32,
                    2u32,
                    32u32,
                    "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 ",
                ),
                (
                    fp8_spec.clone(),
                    DType::Bool, // 1-byte dense storage
                    DType::F32,
                    1u32,
                    4u32,
                    32u32,
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 ",
                ),
            ] {
                let (ctx, stage, node, tp, block_threads) = build_dense_env_and_node(
                    spec, a_dt, a_dt, c_dt, elem_b, c_elem_b, 32, 32, tile_k, 2, 2, 128,
                );
                let b = crate::ptx::PtxEmitter::new(target, "blackwell_mma", ctx.direct_launch_abi());
                let env = LowerEnv::<crate::ptx::PtxEmitter>::new(&ctx);
                env.state.borrow_mut().block_dim_x = Some(block_threads);
                env.state.borrow_mut().tile_pipeline = Some(tp);
                lower_contract_tiled_pipeline(&b, &node, &stage, &env)
                    .unwrap_or_else(|e| panic!("target={target:?} mnemonic={expected_mnemonic} failed: {e}"));
                let m = b.try_finish_module().expect("valid Blackwell PTX module");
                assert!(m.ptx.contains(expected_ver), "{}", m.ptx);
                assert!(m.ptx.contains(expected_tgt), "{}", m.ptx);
                assert!(m.ptx.contains(expected_mnemonic), "{}", m.ptx);
                assert!(!m.ptx.contains("wgmma"), "{}", m.ptx);
                assert!(!m.ptx.contains("tcgen05"), "{}", m.ptx);
            }
        }

        // 4. MmaScaleOperand::for_spec derives NVFP4 (4X), MXFP4 (2X), and MXFP8 (1X) cleanly.
        let ptx_sm120 = crate::ptx::PtxEmitter::new(
            crate::ptx::PtxTarget::SM120,
            "scale_mode_check",
            crate::DirectLaunchAbi::new(1, 0),
        );
        let sa = ptx_sm120.const_u32(0);
        let sb = ptx_sm120.const_u32(0);
        for (scale_support, expected_mode) in [
            (
                MatrixScaleSupport::BlockScaled {
                    group_elems: 16,
                    scale_vec_factor: 4,
                    scale_format: MatrixScaleFormat::Ue4m3,
                },
                crate::ScaleVecMode::NvFp4Vec4xUe4m3,
            ),
            (
                MatrixScaleSupport::BlockScaled {
                    group_elems: 32,
                    scale_vec_factor: 2,
                    scale_format: MatrixScaleFormat::Ue8m0,
                },
                crate::ScaleVecMode::MxVec2xUe8m0,
            ),
            (
                MatrixScaleSupport::BlockScaled {
                    group_elems: 32,
                    scale_vec_factor: 1,
                    scale_format: MatrixScaleFormat::Ue8m0,
                },
                crate::ScaleVecMode::MxVec1xUe8m0,
            ),
        ] {
            let mut spec = bf16_spec.clone();
            spec.scale_support = scale_support;
            let op = MmaScaleOperand::<crate::ptx::PtxEmitter>::for_spec(&spec, sa, sb).unwrap();
            assert_eq!(op.mode, expected_mode);
        }
    }

    #[test]
    fn apple9_swar_to_smem_direct_a_128x64_and_128x16_tail_safety() {
        use seismic_schedule::scratch::ParticipantKind;
        use seismic_schedule::{
            AccessMode, EpilogueFusionPolicy, InlineDequantStage, LaunchLocalSmemLayout,
            LocalTempAllocation, ResultEdge,
        };

        let a_tensor = TensorId(0);
        let b_tensor = TensorId(1);
        let c_tensor = TensorId(2);
        let f16_fmt = OperandFormat::from_registry_name("f16").expect("f16");
        let q8_fmt = OperandFormat::from_registry_name("q8g32s").expect("q8g32s");

        let apple9_spec = MatrixAtomSpec::new_dense(
            8,
            8,
            8,
            MatrixElem::F16,
            MatrixElem::F16,
            MatrixElem::F32,
            MatrixAtomScope::Subgroup,
            Some(32),
            MatrixLayoutTransparency::ExplicitLaneMap,
        );

        let build_case = |m_ext: SymExpr,
                          n_val: i64,
                          k_val: i64,
                          tile_m: u32,
                          tile_n: u32,
                          a_dt: DType| {
            let mut ctx = LoweringContext::default();
            ctx.abi.tensor_ordinals.insert(a_tensor, 0);
            ctx.abi.tensor_ordinals.insert(b_tensor, 1);
            ctx.abi.tensor_ordinals.insert(c_tensor, 2);
            ctx.abi.tensor_elem_bytes.insert(a_tensor, 2);
            ctx.abi.tensor_elem_bytes.insert(b_tensor, 1);
            ctx.abi.tensor_elem_bytes.insert(c_tensor, 4);
            ctx.abi.tensor_dtypes.insert(a_tensor, a_dt);
            ctx.abi.tensor_dtypes.insert(b_tensor, DType::U32);
            ctx.abi.tensor_dtypes.insert(c_tensor, DType::F32);
            if matches!(m_ext, SymExpr::Param(ValId(99))) {
                ctx.abi.param_words.insert(ValId(99), 0);
            }
            ctx.abi
                .tensor_extents
                .insert(a_tensor, vec![m_ext.clone(), SymExpr::Const(k_val)]);
            ctx.abi
                .tensor_extents
                .insert(b_tensor, vec![SymExpr::Const(n_val), SymExpr::Const(k_val)]);
            ctx.abi
                .tensor_extents
                .insert(c_tensor, vec![m_ext, SymExpr::Const(n_val)]);

            let b_row_stride_bytes = 80u32; // bank_conflict_padded_stride(32 * 2)
            let b_stage_bytes = tile_n * b_row_stride_bytes;
            let b_total_bytes = b_stage_bytes * 2;
            let sg_stage_bytes = 8 * 256u32; // 8 warps * 256 B
            let total_smem_bytes = b_total_bytes + sg_stage_bytes;
            let smem_layout = LaunchLocalSmemLayout {
                total_smem_bytes,
                allocations: vec![
                    LocalTempAllocation {
                        id: SMEM_SLOT_PIPELINE_B_CODE.to_string(),
                        byte_offset: 0,
                        byte_len: b_total_bytes,
                        align_bytes: 16,
                        participant: ParticipantKind::CrossLaneCollective,
                    },
                    LocalTempAllocation {
                        id: SMEM_SLOT_PIPELINE_SG_STAGE.to_string(),
                        byte_offset: b_total_bytes,
                        byte_len: sg_stage_bytes,
                        align_bytes: 16,
                        participant: ParticipantKind::CrossLaneCollective,
                    },
                ],
            };
            let tp = TilePipelineSpec {
                mma: apple9_spec.clone(),
                tile_m,
                tile_n,
                tile_k: 32,
                k_substeps: 4,
                stage_count: 2,
                register_buffered_copy: false,
                a_load: TileAsyncLoadKind::DirectDeviceTensor {
                    access_mode: AccessMode::Default,
                },
                b_load: TileAsyncLoadKind::Vector16Copy {
                    stage_bytes: b_stage_bytes,
                    padded_row_stride_bytes: b_row_stride_bytes,
                    access_mode: AccessMode::Default,
                },
                a_dequant: InlineDequantStage::None,
                b_dequant: InlineDequantStage::SwarToSmem {
                    target_mma_elem: MatrixElem::F16,
                    padded_row_stride_bytes: b_row_stride_bytes,
                    group_elems: 32,
                    has_min_bias: false,
                },
                warp_split: WarpRoleSplit::Uniform {
                    warps_m: 4,
                    warps_n: 2,
                },
                cta_swizzle: CtaSwizzlePolicy::SerpentineM {
                    group_m: 4,
                    persistent_sm_count: None,
                },
                smem_layout,
                a_swizzle: None,
                b_swizzle: None,
                epilogue: EpilogueFusionPolicy::DirectStoreMasked,
                cpu_reg_tile: None,
            };
            let stage = DoubleBufferedTileStage {
                spec: apple9_spec.clone(),
                a_tensor,
                b_tensor,
                tile_m,
                tile_n,
                tile_k: 32,
                stages: 2,
                use_cp_async: false,
                a_needs_e2m1_quant: false,
                a_planes: None,
                a_bytes_per_block: 2,
                a_elems_per_block: 1,
                a_resident: None,
                b_planes: None,
                b_bytes_per_block: 34,
                b_elems_per_block: 32,
                b_resident: None,
            };
            let a_recipe = ExecutableOperandRecipe::try_new(
                f16_fmt.clone(),
                OperandView::DirectNative(MatrixElem::F16),
                None,
                seismic_operand::DecodePlacement::InRegister,
                None,
                None,
                vec![],
                true,
            )
            .expect("f16 recipe");
            let b_recipe = ExecutableOperandRecipe::try_new(
                q8_fmt.clone(),
                OperandView::DirectNative(MatrixElem::F16),
                None,
                seismic_operand::DecodePlacement::SharedTile,
                None,
                None,
                vec![],
                true,
            )
            .expect("q8 recipe");
            let node = ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::Contract {
                    contract_map: None,
                    stmts: Vec::new(),
                    recipes: vec![(a_tensor, a_recipe), (b_tensor, b_recipe)],
                    tile_m,
                    tile_n,
                    tile_k: 32,
                    stages: 2,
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
                    val: ValId(0),
                    residency: ValueResidency::Global(c_tensor),
                    consumers: Vec::new(),
                }],
            };
            (ctx, stage, node, tp)
        };

        // 1. Static M=1384, N=7680, K=2048 -> 128x64x32, stages=2, DirectDeviceTensor A, 0 tail scratch
        let static_sg_barriers = {
            let (ctx, stage, node, tp) =
                build_case(SymExpr::Const(1384), 7680, 2048, 128, 64, DType::F16);
            let msl = crate::msl::MslEmitter::new(
                crate::msl::MslVersion::Metal3_2,
                "apple9_direct_a_1384x2048x7680",
                ctx.direct_launch_abi(),
            );
            let env = LowerEnv::<crate::msl::MslEmitter>::new(&ctx);
            env.state.borrow_mut().block_dim_x = Some(256);
            env.state.borrow_mut().tile_pipeline = Some(tp);
            lower_contract_tiled_pipeline(&msl, &node, &stage, &env)
                .expect("Apple9 static 1384x2048x7680 must lower cleanly");
            let m = msl.try_finish_module().expect("valid Metal 3.2 MSL");
            let dev_loads = m
                .msl
                .matches("reinterpret_cast<device const half*>")
                .count();
            assert_eq!(
                dev_loads, 16,
                "4 k_substeps x 4 m_passes = 16 hoisted direct device simdgroup_load(A), got {dev_loads}"
            );
            assert_eq!(m.barrier_sites.workgroup as usize, m.msl.matches("threadgroup_barrier(").count());
            assert_eq!(m.barrier_sites.subgroup as usize, m.msl.matches("simdgroup_barrier(").count());
            let tg_barriers = m
                .msl
                .matches("threadgroup_barrier(mem_flags::mem_threadgroup);")
                .count();
            assert_eq!(
                tg_barriers, 2,
                "double-buffered stages=2 must emit 1 prologue + 1 main-loop threadgroup_barrier, got {tg_barriers}"
            );
            assert!(
                m.msl.contains("size=12288B"),
                "128x64x32 stages=2 DirectDeviceTensor must allocate 12288 B TG-SRAM:\n{}",
                &m.msl[..m.msl.len().min(600)]
            );
            m.msl
                .matches("simdgroup_barrier(mem_flags::mem_threadgroup);")
                .count()
        };

        // 2. Dynamic M, N=7680, K=2048 -> emits tail-M scratch guard with 16 extra simdgroup_barriers
        {
            let (ctx, stage, node, tp) =
                build_case(SymExpr::Param(ValId(99)), 7680, 2048, 128, 64, DType::F16);
            let msl = crate::msl::MslEmitter::new(
                crate::msl::MslVersion::Metal3_2,
                "apple9_direct_a_dyn_m",
                ctx.direct_launch_abi(),
            );
            let env = LowerEnv::<crate::msl::MslEmitter>::new(&ctx);
            env.state.borrow_mut().block_dim_x = Some(256);
            env.state.borrow_mut().tile_pipeline = Some(tp);
            lower_contract_tiled_pipeline(&msl, &node, &stage, &env)
                .expect("Apple9 dynamic-M must lower cleanly");
            let m = msl.try_finish_module().expect("valid Metal 3.2 MSL");
            assert!(
                m.msl.contains("reinterpret_cast<device const half*>"),
                "dynamic M must use direct device simdgroup_load on full 8-row slices"
            );
            let dyn_sg_barriers = m
                .msl
                .matches("simdgroup_barrier(mem_flags::mem_threadgroup);")
                .count();
            assert_eq!(
                dyn_sg_barriers,
                static_sg_barriers + 16,
                "dynamic M must add 4 k_substeps x 4 m_passes = 16 tail-M scratch simdgroup_barriers (static={static_sg_barriers}, dyn={dyn_sg_barriers})"
            );
            assert!(m.msl.contains("size=12288B"));
        }

        // 3. Static M=1384, N=16, K=2048 (small-N gate) -> 128x16x32, 4608 B TG-SRAM
        {
            let (ctx, stage, node, tp) =
                build_case(SymExpr::Const(1384), 16, 2048, 128, 16, DType::F16);
            let msl = crate::msl::MslEmitter::new(
                crate::msl::MslVersion::Metal3_2,
                "apple9_direct_a_1384x2048x16",
                ctx.direct_launch_abi(),
            );
            let env = LowerEnv::<crate::msl::MslEmitter>::new(&ctx);
            env.state.borrow_mut().block_dim_x = Some(256);
            env.state.borrow_mut().tile_pipeline = Some(tp);
            lower_contract_tiled_pipeline(&msl, &node, &stage, &env)
                .expect("Apple9 1384x2048x16 must lower cleanly");
            let m = msl.try_finish_module().expect("valid Metal 3.2 MSL");
            assert!(m.msl.contains("size=4608B"));
            assert!(m.msl.contains("reinterpret_cast<device const half*>"));
        }

        // 4. Negative guard: BF16 A with F16 MMA must refuse DirectDeviceTensor
        {
            let (ctx, stage, node, tp) =
                build_case(SymExpr::Const(1384), 7680, 2048, 128, 64, DType::BF16);
            let msl = crate::msl::MslEmitter::new(
                crate::msl::MslVersion::Metal3_2,
                "apple9_bf16_reject",
                ctx.direct_launch_abi(),
            );
            let env = LowerEnv::<crate::msl::MslEmitter>::new(&ctx);
            env.state.borrow_mut().block_dim_x = Some(256);
            env.state.borrow_mut().tile_pipeline = Some(tp);
            let err = lower_contract_tiled_pipeline(&msl, &node, &stage, &env)
                .expect_err("BF16 A with F16 MMA must refuse DirectDeviceTensor");
            assert!(
                err.contains("a_dtype_matches_mma=false"),
                "expected a_dtype_matches_mma=false, got: {err}"
            );
        }

        // 5. Astra m6aazu witness: +2B subview on A with unaligned M=1385 uses 2B-aligned
        //    `ushort*` loads in the tail fallback (never unaligned 4B `uint*` global reads).
        {
            let (mut ctx, stage, node, tp) =
                build_case(SymExpr::Const(1385), 7680, 2048, 128, 64, DType::F16);
            ctx.abi.tensor_byte_offsets.insert(a_tensor, SymExpr::Const(2));
            let msl = crate::msl::MslEmitter::new(
                crate::msl::MslVersion::Metal3_2,
                "apple9_m1385_plus2b_subview",
                ctx.direct_launch_abi(),
            );
            let env = LowerEnv::<crate::msl::MslEmitter>::new(&ctx);
            env.state.borrow_mut().block_dim_x = Some(256);
            env.state.borrow_mut().tile_pipeline = Some(tp);
            lower_contract_tiled_pipeline(&msl, &node, &stage, &env)
                .expect("Apple9 M=1385 with +2B subview must lower cleanly");
            let m = msl.try_finish_module().expect("valid Metal 3.2 MSL");
            assert!(
                m.msl.contains("reinterpret_cast<device const ushort*>"),
                "M=1385 tail fallback must use 2B-aligned ushort* loads for +2B subview"
            );
            assert!(
                m.msl.contains("simdgroup_barrier(mem_flags::mem_threadgroup);"),
                "M=1385 must emit tail-M scratch simdgroup_barrier"
            );
        }

        // 6. Astra m6aazu witness: awaited / system-coherent A with DirectDeviceTensor routes
        //    through coherent `ushort*` -> `warp_scratch` -> threadgroup `simdgroup_load`
        //    (never dying at emission and never issuing non-coherent `device const half*`).
        {
            let (mut ctx, stage, node, tp) =
                build_case(SymExpr::Const(1384), 7680, 2048, 128, 64, DType::F16);
            ctx.abi.awaited_tensors.insert(a_tensor);
            let msl = crate::msl::MslEmitter::new(
                crate::msl::MslVersion::Metal3_2,
                "apple9_awaited_a_coherent",
                ctx.direct_launch_abi(),
            );
            let env = LowerEnv::<crate::msl::MslEmitter>::new(&ctx);
            env.state.borrow_mut().block_dim_x = Some(256);
            env.state.borrow_mut().tile_pipeline = Some(tp);
            lower_contract_tiled_pipeline(&msl, &node, &stage, &env)
                .expect("awaited/system-coherent A must lower cleanly via coherent scratch fallback");
            let m = msl.try_finish_module().expect("valid Metal 3.2 MSL");
            assert!(
                !m.msl.contains("reinterpret_cast<device const half*>"),
                "system-coherent A must NEVER emit non-coherent device simdgroup_load"
            );
            assert!(
                m.msl.contains("ushort*"),
                "system-coherent A must route through coherent ushort* loads into warp_scratch"
            );
        }

        // 7. Symbolic K with scheduled DirectDeviceTensor (proven K % 32 == 0 at schedule/bind)
        //    must lower cleanly with explicit `k_cur < global_k` substep guard, while unaligned
        //    static K=2052 still fails closed with `exact_mma_k=false`.
        {
            let (mut ctx, stage, node, tp) =
                build_case(SymExpr::Const(1384), 7680, 2048, 128, 64, DType::F16);
            let sym_k = ValId(77);
            ctx.abi
                .tensor_extents
                .insert(a_tensor, vec![SymExpr::Const(1384), SymExpr::Param(sym_k)]);
            ctx.abi
                .tensor_extents
                .insert(b_tensor, vec![SymExpr::Const(7680), SymExpr::Param(sym_k)]);
            ctx.abi.param_words.insert(sym_k, 0);
            let msl = crate::msl::MslEmitter::new(
                crate::msl::MslVersion::Metal3_2,
                "apple9_direct_a_sym_k",
                ctx.direct_launch_abi(),
            );
            let env = LowerEnv::<crate::msl::MslEmitter>::new(&ctx);
            env.state.borrow_mut().block_dim_x = Some(256);
            env.state.borrow_mut().tile_pipeline = Some(tp);
            lower_contract_tiled_pipeline(&msl, &node, &stage, &env)
                .expect("symbolic K with scheduled DirectDeviceTensor must lower cleanly");
            let m = msl.try_finish_module().expect("valid Metal 3.2 MSL");
            assert!(
                m.msl.contains("reinterpret_cast<device const half*>"),
                "symbolic K with scheduled DirectDeviceTensor must emit direct device simdgroup_load"
            );
        }
        {
            let (ctx, stage, node, tp) =
                build_case(SymExpr::Const(1384), 7680, 2052, 128, 64, DType::F16);
            let msl = crate::msl::MslEmitter::new(
                crate::msl::MslVersion::Metal3_2,
                "apple9_direct_a_unaligned_static_k",
                ctx.direct_launch_abi(),
            );
            let env = LowerEnv::<crate::msl::MslEmitter>::new(&ctx);
            env.state.borrow_mut().block_dim_x = Some(256);
            env.state.borrow_mut().tile_pipeline = Some(tp);
            let err = lower_contract_tiled_pipeline(&msl, &node, &stage, &env)
                .expect_err("unaligned static K=2052 must still fail closed");
            assert!(
                err.contains("exact_mma_k=false"),
                "expected exact_mma_k=false, got: {err}"
            );
        }
    }

    #[test]
    fn dequant_to_smem_cp_async_a_128x128_q8_0_emits_cp_async_and_align_down_u32() {
        use seismic_operand::{
            MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency, OperandFormat,
        };
        use seismic_schedule::scratch::ParticipantKind;
        use seismic_schedule::{
            InlineDequantStage, LaunchLocalSmemLayout, LocalTempAllocation, TileAsyncLoadKind,
            TilePipelineSpec, WarpRoleSplit,
        };

        let a_tensor = TensorId(0);
        let b_tensor = TensorId(1);
        let c_tensor = TensorId(2);
        let f16_fmt = OperandFormat::from_registry_name("f16").expect("f16");
        let q8_fmt = OperandFormat::from_registry_name("gguf_q8_0").expect("gguf_q8_0");

        let a_recipe = ExecutableOperandRecipe::try_new(
            f16_fmt,
            OperandView::DirectNative(MatrixElem::F16),
            None,
            seismic_operand::DecodePlacement::InRegister,
            None,
            None,
            vec![],
            true,
        )
        .unwrap();
        let b_recipe = ExecutableOperandRecipe::try_new(
            q8_fmt,
            OperandView::NativeUnpack {
                from: seismic_operand::NarrowCode::S8,
                to: seismic_operand::PackedFloat::F16x2,
            },
            None,
            seismic_operand::DecodePlacement::SharedTile,
            None,
            None,
            vec![],
            true,
        )
        .unwrap();

        let mma = MatrixAtomSpec::new_dense(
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
        let a_row_stride = 80u32;
        let b_row_stride = 80u32;
        let a_stage_bytes = 128 * a_row_stride;
        let b_stage_bytes = 128 * b_row_stride;
        let smem_layout = LaunchLocalSmemLayout {
            allocations: vec![
                LocalTempAllocation {
                    id: SMEM_SLOT_PIPELINE_A_CODE.to_string(),
                    byte_offset: 0,
                    byte_len: a_stage_bytes * 2,
                    align_bytes: 16,
                    participant: ParticipantKind::CrossLaneCollective,
                },
                LocalTempAllocation {
                    id: SMEM_SLOT_PIPELINE_B_CODE.to_string(),
                    byte_offset: a_stage_bytes * 2,
                    byte_len: b_stage_bytes * 2,
                    align_bytes: 16,
                    participant: ParticipantKind::CrossLaneCollective,
                },
            ],
            total_smem_bytes: (a_stage_bytes + b_stage_bytes) * 2,
        };
        let tp = TilePipelineSpec {
            mma: mma.clone(),
            tile_m: 128,
            tile_n: 128,
            tile_k: 32,
            stage_count: 2,
            k_substeps: 2,
            a_load: TileAsyncLoadKind::CpAsync16 {
                stage_bytes: a_stage_bytes,
                scale_stage_bytes: 0,
                scale_async: false,
            },
            b_load: TileAsyncLoadKind::Vector16Copy {
                stage_bytes: b_stage_bytes,
                padded_row_stride_bytes: b_row_stride,
                access_mode: seismic_schedule::AccessMode::Default,
            },
            a_dequant: InlineDequantStage::None,
            b_dequant: InlineDequantStage::SwarToSmem {
                group_elems: 32,
                has_min_bias: false,
                target_mma_elem: MatrixElem::F16,
                padded_row_stride_bytes: b_row_stride,
            },
            warp_split: WarpRoleSplit::Uniform {
                warps_m: 4,
                warps_n: 2,
            },
            cta_swizzle: seismic_schedule::CtaSwizzlePolicy::SerpentineM {
                group_m: 8,
                persistent_sm_count: None,
            },
            register_buffered_copy: false,
            smem_layout,
            a_swizzle: None,
            b_swizzle: None,
            epilogue: seismic_schedule::EpilogueFusionPolicy::DirectStoreMasked,
            cpu_reg_tile: None,
        };
        let stage = DoubleBufferedTileStage {
            spec: mma,
            a_tensor,
            b_tensor,
            tile_m: 128,
            tile_n: 128,
            tile_k: 32,
            stages: 2,
            use_cp_async: true,
            a_needs_e2m1_quant: false,
            a_planes: None,
            a_bytes_per_block: 2,
            a_elems_per_block: 1,
            a_resident: None,
            b_planes: None,
            b_bytes_per_block: 34,
            b_elems_per_block: 32,
            b_resident: None,
        };
        let node = ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: Vec::new(),
                recipes: vec![(a_tensor, a_recipe), (b_tensor, b_recipe)],
                tile_m: 128,
                tile_n: 128,
                tile_k: 32,
                stages: 2,
                use_cp_async: true,
                streaming_loads: false,
                smem_swizzle: None,
            },
            mapping: ExecutionMapping::GpuSimt {
                cta_axes: [0, 1, 2],
                warp_axis: 0,
                lane_axis: 1,
            },
            outputs: vec![ResultEdge {
                val: ValId(0),
                residency: ValueResidency::Global(c_tensor),
                consumers: Vec::new(),
            }],
        };

        let mut ctx = LoweringContext::default();
        ctx.abi.tensor_ordinals.insert(a_tensor, 0);
        ctx.abi.tensor_ordinals.insert(b_tensor, 1);
        ctx.abi.tensor_ordinals.insert(c_tensor, 2);
        ctx.abi
            .tensor_extents
            .insert(a_tensor, vec![SymExpr::Const(1343), SymExpr::Const(2048)]);
        ctx.abi
            .tensor_extents
            .insert(b_tensor, vec![SymExpr::Const(2048), SymExpr::Const(2048)]);
        ctx.abi
            .tensor_extents
            .insert(c_tensor, vec![SymExpr::Const(1343), SymExpr::Const(2048)]);
        ctx.abi
            .tensor_strides
            .insert(a_tensor, vec![SymExpr::Const(2048), SymExpr::Const(1)]);
        ctx.abi
            .tensor_strides
            .insert(b_tensor, vec![SymExpr::Const(2048), SymExpr::Const(1)]);
        ctx.abi
            .tensor_strides
            .insert(c_tensor, vec![SymExpr::Const(2048), SymExpr::Const(1)]);
        ctx.abi.tensor_dtypes.insert(a_tensor, DType::F16);
        ctx.abi.tensor_dtypes.insert(c_tensor, DType::F16);
        ctx.abi.tensor_origin_aligned_16b.insert(a_tensor);
        ctx.abi.tensor_origin_aligned_16b.insert(b_tensor);

        let ptx = PtxEmitter::new(
            PtxArch::Sm86,
            "q8_0_128x128_cp_async_a",
            ctx.direct_launch_abi(),
        );
        let env = LowerEnv::<PtxEmitter>::new(&ctx);
        env.state.borrow_mut().block_dim_x = Some(256);
        env.state.borrow_mut().tile_pipeline = Some(tp);
        lower_contract_tiled_pipeline(&ptx, &node, &stage, &env)
            .expect("128x128x32 CpAsync16 A + gguf_q8_0 SwarToSmem must lower cleanly on sm_86");
        let ptx_src = ptx.finish();
        assert!(
            ptx_src.contains("cp.async.cg.shared.global"),
            "SwarToSmem dense A with CpAsync16 must emit cp.async.cg.shared.global:\n{ptx_src}"
        );
        assert!(
            ptx_src.contains("cp.async.commit_group"),
            "SwarToSmem dense A with CpAsync16 must emit cp.async.commit_group:\n{ptx_src}"
        );
        assert!(
            ptx_src.contains("cp.async.wait_group 0"),
            "SwarToSmem dense A with CpAsync16 must emit cp.async.wait_group 0:\n{ptx_src}"
        );
        assert!(
            ptx_src
                .lines()
                .any(|l| l.contains("ld.global.") && l.contains(".u32 ")),
            "gguf_q8_0 B decode must emit align-down ld.global.*.u32:\n{ptx_src}"
        );
    }

    #[test]
    fn phase2b_coupled_mma_epilogue_disjoint_smem_no_clobber() {
        use seismic_loop_ir::ValId;
        use seismic_schedule::planning::providers::contract_map::{
            SMEM_SLOT_MMA_EPILOGUE_C, SMEM_SLOT_MMA_STAGE_A, SMEM_SLOT_MMA_STAGE_B,
        };
        use seismic_schedule::scratch::{LocalTempAllocation, ParticipantKind};
        use seismic_operand::layout::LinearLayoutF2;
        use seismic_schedule::AccessMode;

        let a_tensor = TensorId(0);
        let w_gate = TensorId(1);
        let w_up = TensorId(2);
        let f16_id = OperandFormat::from_registry_name("f16").unwrap().repr();
        let mma_spec = MatrixAtomSpec::new_dense(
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
        let mk_recipe = |fmt: OperandFormat| {
            ExecutableOperandRecipe::try_new(
                fmt,
                OperandView::DirectNative(MatrixElem::F16),
                None,
                DecodePlacement::SharedTile,
                Some(mma_spec.clone()),
                None,
                vec![],
                false,
            )
            .unwrap()
        };
        let a_rec = mk_recipe(OperandFormat::dense(f16_id, DType::F16));
        let b_rec = mk_recipe(OperandFormat::dense(f16_id, DType::F16));
        let smem_layout = LaunchLocalSmemLayout {
            allocations: vec![
                LocalTempAllocation {
                    id: SMEM_SLOT_MMA_STAGE_A.to_string(),
                    byte_offset: 0,
                    byte_len: 16 * 16 * 2,
                    align_bytes: 16,
                    participant: ParticipantKind::CrossLaneCollective,
                },
                LocalTempAllocation {
                    id: SMEM_SLOT_MMA_STAGE_B.to_string(),
                    byte_offset: 512,
                    byte_len: 16 * 16 * 2,
                    align_bytes: 16,
                    participant: ParticipantKind::CrossLaneCollective,
                },
                LocalTempAllocation {
                    id: SMEM_SLOT_MMA_EPILOGUE_C.to_string(),
                    byte_offset: 0,
                    byte_len: 16 * 16 * 4,
                    align_bytes: 16,
                    participant: ParticipantKind::CrossLaneCollective,
                },
            ],
            total_smem_bytes: 1024,
        };
        let tp = TilePipelineSpec {
            mma: mma_spec.clone(),
            tile_m: 16,
            tile_n: 16,
            tile_k: 16,
            k_substeps: 1,
            stage_count: 1,
            register_buffered_copy: false,
            a_load: TileAsyncLoadKind::Vector16Copy {
                stage_bytes: 16 * 32,
                padded_row_stride_bytes: 32,
                access_mode: AccessMode::Default,
            },
            b_load: TileAsyncLoadKind::Vector16Copy {
                stage_bytes: 16 * 32,
                padded_row_stride_bytes: 32,
                access_mode: AccessMode::Default,
            },
            a_dequant: InlineDequantStage::None,
            b_dequant: InlineDequantStage::None,
            warp_split: WarpRoleSplit::Uniform {
                warps_m: 1,
                warps_n: 1,
            },
            cta_swizzle: CtaSwizzlePolicy::None,
            smem_layout,
            a_swizzle: None,
            b_swizzle: None,
            epilogue: EpilogueFusionPolicy::SharedStageFusedConsumer,
            cpu_reg_tile: None,
        };
        let gate_val = ValId(10);
        let up_val = ValId(11);

        let node0 = ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![],
                recipes: vec![(a_tensor, a_rec.clone()), (w_gate, b_rec.clone())],
                tile_m: 16,
                tile_n: 16,
                tile_k: 16,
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
                val: gate_val,
                residency: ValueResidency::Shared {
                    smem_offset: 0,
                    layout: LinearLayoutF2::identity(1),
                },
                consumers: vec![],
            }],
        };
        let node1 = ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![],
                recipes: vec![(a_tensor, a_rec), (w_up, b_rec)],
                tile_m: 16,
                tile_n: 16,
                tile_k: 16,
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
                val: up_val,
                residency: ValueResidency::Shared {
                    smem_offset: 0,
                    layout: LinearLayoutF2::identity(1),
                },
                consumers: vec![],
            }],
        };

        let mut ctx = LoweringContext::default();
        for (i, tid) in [a_tensor, w_gate, w_up].into_iter().enumerate() {
            ctx.abi.tensor_ordinals.insert(tid, i);
            ctx.abi.tensor_dtypes.insert(tid, DType::F16);
            ctx.abi.tensor_elem_bytes.insert(tid, 2);
            ctx.abi
                .tensor_extents
                .insert(tid, vec![SymExpr::Const(16), SymExpr::Const(16)]);
            ctx.abi
                .tensor_strides
                .insert(tid, vec![SymExpr::Const(16), SymExpr::Const(1)]);
            ctx.abi
                .tensor_formats
                .insert(tid, OperandFormat::dense(f16_id, DType::F16));
            ctx.abi.tensor_origin_aligned_16b.insert(tid);
        }

        let ptx = PtxEmitter::new(
            PtxArch::Sm86,
            "coupled_mma_disjoint_smem",
            ctx.direct_launch_abi(),
        );
        let env = LowerEnv::<PtxEmitter>::new(&ctx);
        env.state.borrow_mut().block_dim_x = Some(32);
        env.state.borrow_mut().tile_pipeline = Some(tp);

        let mk_stage = |b_tensor| DoubleBufferedTileStage {
            spec: mma_spec.clone(),
            a_tensor,
            b_tensor,
            tile_m: 16,
            tile_n: 16,
            tile_k: 16,
            stages: 1,
            use_cp_async: false,
            a_needs_e2m1_quant: false,
            a_planes: None,
            a_bytes_per_block: 2,
            a_elems_per_block: 1,
            a_resident: None,
            b_planes: None,
            b_bytes_per_block: 2,
            b_elems_per_block: 1,
            b_resident: None,
        };
        let stage0 = mk_stage(w_gate);
        let stage1 = mk_stage(w_up);
        lower_contract_tiled_pipeline(&ptx, &node0, &stage0, &env)
            .expect("Contract 0 (gate) must lower cleanly");
        lower_contract_tiled_pipeline(&ptx, &node1, &stage1, &env)
            .expect("Contract 1 (up) must lower cleanly");
        let tiles = env.coupled_mma_tiles_snapshot();
        assert_eq!(tiles.len(), 2, "both gate and up tiles must be registered");
        assert_ne!(
            tiles[0].1, tiles[1].1,
            "coupled sibling MMA tiles must receive distinct non-aliasing PlannedSmemArena addresses even when both carry smem_offset=0"
        );
        assert!(
            env.allocated_smem_bytes() >= 2 * 16 * 16 * 4,
            "both sibling tiles must be accounted against CTA SMEM budget"
        );
        let ptx_src = ptx.finish();
        assert!(
            ptx_src.matches(".shared ").count() >= 3,
            "sibling gate/up PlannedSmemArena tiles must be strictly disjoint from pipeline staging SMEM:\n{ptx_src}"
        );
    }
}

