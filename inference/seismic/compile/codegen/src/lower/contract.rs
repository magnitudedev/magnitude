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
    AddrExpr64, AddrParam, BlockPlaneLayout, BoundPhysicalView, BoundViewOrigin,
    CoeffSemantics, ExecutableOperandRecipe, MatrixAtomScope, MatrixAtomSpec, MatrixElem,
    MatrixLayoutTransparency, NarrowCode, NibbleOrder,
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

pub(super) fn dense_activation_dtype(
    tensor: TensorId,
    recipe: &ExecutableOperandRecipe,
    ctx: &LoweringContext,
) -> Result<DType, String> {
    if let Some(&dtype) = ctx.abi.tensor_dtypes.get(&tensor) {
        return Ok(dtype);
    }
    match recipe.format().kind() {
        RepresentationKind::Dense(dtype) => Ok(*dtype),
        _ => Err(format!("missing dense activation dtype for {tensor:?}")),
    }
}

/// If `env.state.multi_row_warp_mapping` carries structured segmented horizontal
/// merge slices (`!mapping.segments.is_empty()`), wrap `body` in a CTA-prologue
/// segment dispatch (`cta_x in [seg.cta_base, seg.cta_base + seg.cta_count)`)
/// with `local_cta_x = cta_x - seg.cta_base` and `mapping.logical_n = seg.logical_n`
/// (the sibling's exact output logical width), advancing `segmented_contract_cursor`
/// after `body` (`ms9cv2 #2`).
pub(super) fn with_segmented_contract_dispatch<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    env: &LowerEnv<'_, B>,
    body: impl FnOnce(&B) -> Result<(), String>,
) -> Result<(), String> {
    let seg_info = {
        let state = env.state.borrow();
        match state.multi_row_warp_mapping.as_ref() {
            Some(mapping) if !mapping.segments.is_empty() => {
                let idx = state.segmented_contract_cursor;
                let Some(seg) = mapping.segments.get(idx) else {
                    return Err(format!(
                        "segmented horizontal contraction segments exhausted (cursor={idx}, len={}) before lowering all Contract siblings",
                        mapping.segments.len()
                    ));
                };
                let slot_count =
                    (mapping.tile_m.max(1) as usize) * (mapping.rows_per_warp.max(1) as usize);
                Some((seg.clone(), slot_count))
            }
            _ => None,
        }
    };

    let Some((seg, slot_count)) = seg_info else {
        return body(b);
    };

    // Pre-allocate dominating outer-scope cells before entering `if_else(in_seg)`
    // so both scalar and multi-row outputs published inside the segment strictly
    // dominate any downstream sibling stage.
    env.ensure_node_output_cells(b, node)?;
    env.ensure_multi_row_output_cells(b, node, slot_count);

    let seg_start_expr = seg.cta_base.simplify();
    let seg_end_expr = SymExpr::Add(Box::new(seg.cta_base), Box::new(seg.cta_count)).simplify();
    let seg_start_is_zero = matches!(seg_start_expr, SymExpr::Const(0));
    let seg_start = eval_sym_expr_u32(b, &seg_start_expr, env)?;
    let seg_end = eval_sym_expr_u32(b, &seg_end_expr, env)?;

    let orig_row = env.contract_row_coord();
    let orig_col = env.contract_col_coord();
    let orig_seg_base = env.segmented_contract_cta_base();
    let cta_x = orig_col.unwrap_or_else(|| b.ctaid_x());
    let lt_end = b.cmp_u32(SimtCmp::Lt, cta_x, seg_end);
    let in_seg = if seg_start_is_zero {
        lt_end
    } else {
        let ge_start = b.cmp_u32(SimtCmp::Ge, cta_x, seg_start);
        b.and_pred(ge_start, lt_end)
    };

    // Each branch sees one direct mapping. Move the table out for the
    // duration of emission instead of cloning every sibling for each CTA arm.
    let (orig_logical_n, orig_segments) = {
        let mut state = env.state.borrow_mut();
        let mapping = state.multi_row_warp_mapping.as_mut().expect("segmented launch");
        (
            std::mem::replace(&mut mapping.logical_n, seg.logical_n),
            std::mem::take(&mut mapping.segments),
        )
    };
    let res = b.if_else(
        in_seg,
        |b| {
            let local_cta_x = if seg_start_is_zero {
                cta_x
            } else {
                b.sub_u32(cta_x, seg_start)
            };
            env.set_contract_row_col_coords(orig_row, Some(local_cta_x));
            env.set_segmented_contract_cta_base(if seg_start_is_zero {
                None
            } else {
                Some(seg_start)
            });
            let inner = body(b);
            env.set_contract_row_col_coords(orig_row, orig_col);
            env.set_segmented_contract_cta_base(orig_seg_base);
            inner
        },
        |_| Ok(()),
    );
    {
        let mut state = env.state.borrow_mut();
        let mapping = state.multi_row_warp_mapping.as_mut().expect("segmented launch");
        mapping.logical_n = orig_logical_n;
        mapping.segments = orig_segments;
        state.segmented_contract_cursor += 1;
    }
    res
}

fn find_val_def_stmt<'a>(vid: ValId, ctx: &'a LoweringContext) -> Option<&'a Stmt> {
    if let Some(st) = ctx.index.val_defs().get(&vid) {
        return Some(st);
    }
    ctx.index.source_stmts().values().find(|st| match st {
        Stmt::Let { dst, .. } | Stmt::Load { dst, .. } | Stmt::DivRem { dst, .. } => *dst == vid,
        Stmt::Store { .. }
        | Stmt::Repack { .. }
        | Stmt::Atomic { .. }
        | Stmt::If { .. }
        | Stmt::For { .. }
        | Stmt::While { .. }
        | Stmt::Check { .. }
        | Stmt::Return { .. } => false,
    })
}

/// Materialize any pure/load SSA definitions (`Let`/`Load`/`DivRem`) transitively
/// referenced by `expr` that are not yet bound in `env` and not scalar ABI params.
/// Handles region-fused `TensorRole::Scratch` loads (e.g. `used[0]`, `blocks[b]`)
/// that `ProgramIndex::val_defs` omits because `val_defs` only indexes `Input` loads.
fn materialize_cta_expr_deps<B: SimtBuilder>(
    b: &B,
    expr: &PureExpr,
    env: &LowerEnv<'_, B>,
    visiting: &mut HashSet<ValId>,
) -> Result<(), String> {
    match expr {
        PureExpr::Val(vid) => {
            if env.get_val(*vid).is_some()
                || env.ctx.abi.param_words.contains_key(vid)
                || !visiting.insert(*vid)
            {
                return Ok(());
            }
            if let Some(def_stmt) = find_val_def_stmt(*vid, env.ctx) {
                match def_stmt {
                    Stmt::Let { expr: inner, .. } => {
                        materialize_cta_expr_deps(b, inner, env, visiting)?;
                    }
                    Stmt::Load { indices, .. } => {
                        for idx in indices {
                            materialize_cta_expr_deps(b, idx, env, visiting)?;
                        }
                    }
                    Stmt::DivRem { lhs, rhs, .. } => {
                        materialize_cta_expr_deps(b, lhs, env, visiting)?;
                        materialize_cta_expr_deps(b, rhs, env, visiting)?;
                    }
                    Stmt::Store { .. }
                    | Stmt::Repack { .. }
                    | Stmt::Atomic { .. }
                    | Stmt::If { .. }
                    | Stmt::For { .. }
                    | Stmt::While { .. }
                    | Stmt::Check { .. }
                    | Stmt::Return { .. } => {}
                }
                lower_stmt(b, def_stmt, env)?;
            }
            Ok(())
        }
        PureExpr::Unary { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Bitcast { arg, .. } => materialize_cta_expr_deps(b, arg, env, visiting),
        PureExpr::Math { args, .. } => {
            for a in args {
                materialize_cta_expr_deps(b, a, env, visiting)?;
            }
            Ok(())
        }
        PureExpr::Binary { lhs, rhs, .. } => {
            materialize_cta_expr_deps(b, lhs, env, visiting)?;
            materialize_cta_expr_deps(b, rhs, env, visiting)
        }
        PureExpr::Fma { a, b: eb, c, .. }
        | PureExpr::Select {
            cond: a,
            then_val: eb,
            else_val: c,
            ..
        } => {
            materialize_cta_expr_deps(b, a, env, visiting)?;
            materialize_cta_expr_deps(b, eb, env, visiting)?;
            materialize_cta_expr_deps(b, c, env, visiting)
        }
        PureExpr::Const(_) | PureExpr::Axis(_) | PureExpr::Extent { .. } => Ok(()),
    }
}

fn with_batched_cta_guards<B: SimtBuilder, F>(
    b: &B,
    guards: &[(PureExpr, bool)],
    b_group_expr: Option<&PureExpr>,
    env: &LowerEnv<'_, B>,
    body: F,
) -> Result<(), String>
where
    F: FnOnce(&B) -> Result<(), String>,
{
    let Some(((cond, is_then), rest)) = guards.split_first() else {
        if let Some(expr) = b_group_expr {
            let mut visiting = HashSet::new();
            materialize_cta_expr_deps(b, expr, env, &mut visiting)?;
        }
        return body(b);
    };
    let mut visiting = HashSet::new();
    materialize_cta_expr_deps(b, cond, env, &mut visiting)?;
    let p = eval_pure_expr_pred(b, cond, env)?;
    let pred = if *is_then {
        p
    } else {
        b.cmp_u32(SimtCmp::Eq, pred_to_u32(b, p), b.const_u32(0))
    };
    env.with_isolated_scope(|| {
        b.if_else(
            pred,
            |b| with_batched_cta_guards(b, rest, b_group_expr, env, body),
            |_| Ok(()),
        )
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn lower_contract<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    stages: u8,
    use_cp_async: bool,
    streaming_loads: bool,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let run_contract = |b: &B| -> Result<(), String> {
        with_segmented_contract_dispatch(b, node, env, |b| {
            lower_contract_inner(
                b,
                node,
                tile_m,
                tile_n,
                tile_k,
                stages,
                use_cp_async,
                streaming_loads,
                env,
            )
        })
    };
    // A partitioned domain carries its loop axis and exact K bounds from
    // lowering. Bind the logical ordinal before either operand or a group
    // predicate uses it. A merge has only the group dimension.
    if let Some(spec) = env.split_reduce() {
        if spec.role == seismic_schedule::SplitReduceRole::Partial {
            if let Some(axis) = spec.outer_axis {
                let z = env.cta_grid_strided_ordinal(GpuAxisDim::Z)
                    .map_or_else(|| b.ctaid_z(), |ord| b.cvt_u64_to_u32(ord));
                let parts = eval_sym_expr_u32(b, &spec.partitions, env)?;
                env.insert_axis(axis, b.rem_u32(z, parts));
                if let Some(batch) = node.contraction_map().and_then(|m| m.batched_rank3.as_ref()) {
                    env.insert_axis(batch.batch_axis, b.div_u32(z, parts));
                }
            }
        }
    }
    let res = if let Some(batch) = node
        .contraction_map()
        .and_then(|map| map.batched_rank3.as_ref())
    {
        let axis = batch.batch_axis;
        if batch
            .cta_guards
            .iter()
            .any(|(cond, _)| !is_pure_expr_batch_axis_only(cond, axis, env.ctx))
            || batch
                .b_group_expr
                .as_ref()
                .is_some_and(|expr| !is_pure_expr_batch_axis_only(expr, axis, env.ctx))
        {
            return Err(
                "batched contraction guard or weight index varies within a tile".to_string(),
            );
        }
        if env.get_axis(axis).is_none() {
            let ordinal = match env.cta_grid_strided_ordinal(GpuAxisDim::Z) {
                Some(z) => b.cvt_u64_to_u32(z),
                None => b.ctaid_z(),
            };
            env.insert_axis(axis, ordinal);
        }
        with_batched_cta_guards(
            b,
            &batch.cta_guards,
            batch.b_group_expr.as_ref(),
            env,
            run_contract,
        )
    } else {
        run_contract(b)
    };
    // Advance multi-contract Split-K slot cursor for non-segmented multi-contract
    // launches (e.g. `gate + up` with `state_len = 2`), leaving non-Split-K untouched.
    if res.is_ok() && env.split_reduce().is_some_and(|sp| sp.state_len > 1) {
        let mut s = env.state.borrow_mut();
        if s.multi_row_warp_mapping
            .as_ref()
            .is_some_and(|m| m.segments.is_empty())
        {
            s.segmented_contract_cursor += 1;
        }
    }
    res
}

#[allow(clippy::too_many_arguments)]
fn lower_contract_inner<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    stages: u8,
    use_cp_async: bool,
    streaming_loads: bool,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let recipes = node.contract_operands()?;
    let [(a, a_recipe), (weight, primary_recipe)] = recipes;
    let (secondary_tensor, primary_tensor) = (*a, *weight);
    let is_batched_rank3 = node.contraction_map().is_some_and(|map| map.batched_rank3.is_some());
    let has_rank2_partner = recipes.iter().any(|(tid, _)| {
        env.ctx.abi.tensor_extents.get(tid).is_some_and(|e| e.len() == 2)
    });
    for (tid, r) in recipes {
        if let Some(exts) = env.ctx.abi.tensor_extents.get(tid) {
            let is_reshaped_rank3_dense_a = exts.len() == 3
                && has_rank2_partner
                && matches!(
                    r.format().kind(),
                    RepresentationKind::Dense(DType::F16 | DType::BF16 | DType::F32)
                );
            if exts.len() != 2 && !is_reshaped_rank3_dense_a && !is_batched_rank3 {
                return Err(format!(
                    "ScheduledNodeKind::Contract requires 2D or batched rank-3 operand tensors, got {tid:?} with rank {} (non-2D contractions must be routed to PartitionedReduce / ExactOrderedParallelOut by scheduler)",
                    exts.len()
                ));
            }
        }
    }
    if let ScheduledNodeKind::Contract { stmts, .. } = &node.kind {
        if node.contraction_map().is_none()
            && !stmts.is_empty()
            && stmts.iter().all(|sid| env.ctx.index.source_stmts().contains_key(sid))
        {
            let mut nested = HashSet::new();
            for sid in stmts {
                collect_nested_stmt_ids(&env.ctx.index.source_stmts()[sid], &mut nested);
            }
            for sid in stmts.iter().filter(|sid| !nested.contains(sid)) {
                if let Stmt::For { carries, body, .. } = &env.ctx.index.source_stmts()[sid] {
                    let has_self_product = body.stmts.iter().any(|(_, s)| {
                        matches!(
                            s,
                            Stmt::Let {
                                expr: PureExpr::Fma { a, b, .. },
                                ..
                            } if a == b
                        )
                    });
                    if carries.len() != 1 || has_self_product {
                        return Err(format!(
                            "ScheduledNodeKind::Contract invariant violation at {sid:?}: non-standard reduction (carries={}, self_product={has_self_product}) must be routed to PartitionedReduce / ExactOrderedParallelOut by scheduler",
                            carries.len()
                        ));
                    }
                }
            }
        }
    }

    if node.contraction_map().is_some_and(|m| m.a_is_reshaped_rank3)
        && primary_recipe.mma().is_none()
        && primary_recipe.format().planes().is_some()
    {
        let x_dtype = dense_activation_dtype(secondary_tensor, a_recipe, env.ctx)?;
        return lower_contract_quantized(
            b, node, primary_tensor, secondary_tensor, primary_recipe, x_dtype, streaming_loads, env,
        );
    }

    // Single-owner hardware MMA pipeline dispatch (covers DirectNative dense/NVFP4,
    // SwarPacked / NativeUnpack in-register quantized Mma16, etc.).
    if let Some(spec) = primary_recipe.mma() {
        let (a_tensor, b_tensor) = (secondary_tensor, primary_tensor);
        if matches!(node.mapping, ExecutionMapping::CpuSimd { .. }) {
            let supported_cpu_atom = matches!(
                (spec.a, spec.b, spec.acc),
                (MatrixElem::F32, MatrixElem::F32, MatrixElem::F32)
                    | (MatrixElem::F16, MatrixElem::F16, MatrixElem::F32)
                    | (MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32)
                    | (MatrixElem::S8, MatrixElem::S8, MatrixElem::S32)
            );
            if a_recipe.mma() != Some(spec)
                || !matches!(a_recipe.view(), OperandView::DirectNative(elem) if elem == spec.a)
                || !matches!(primary_recipe.view(), OperandView::DirectNative(elem) if elem == spec.b)
                || a_recipe.format().planes().is_some()
                || primary_recipe.format().planes().is_some()
                || (tile_m, tile_n, tile_k) != (spec.m, spec.n, spec.k)
                || spec.scope != MatrixAtomScope::Thread
                || !supported_cpu_atom
            {
                return Err(format!("CPU matrix recipes disagree with the direct tile {spec:?}"));
            }
            return lower_contract_cpu_tiled_mma(
                b, node, a_tensor, b_tensor, spec, streaming_loads, env,
            );
        }
        // Detect mixed-precision prefill MMA (e.g. A=F16, W=NVFP4 targeting
        // `m16n8k64.kind::mxf4nvf4.block_scale`): never feed raw F16 bits
        // directly into an `e2m1` MMA operand — quantize A to E2M1 + UE4M3
        // block scale on the fly before `mma_step`.
        let a_format = a_recipe.format();
        let a_needs_e2m1_quant = a_recipe.view() == OperandView::QuantizeActivationNvFp4;
        if a_needs_e2m1_quant != (spec.a == MatrixElem::NvFp4
            && matches!(a_format.kind(), RepresentationKind::Dense(_)))
            || (a_needs_e2m1_quant && a_recipe.mma() != Some(spec))
        {
            return Err("online E2M1 recipe and selected matrix inputs disagree".into());
        }
        if a_needs_e2m1_quant {
            let fmt_is_f16 = matches!(a_format.kind(), RepresentationKind::Dense(DType::F16));
            let ctx_dt = env.ctx.abi.tensor_dtypes.get(&a_tensor).copied();
            if !fmt_is_f16 || ctx_dt.is_some_and(|dt| dt != DType::F16) {
                return Err(format!(
                    "online E2M1 activation quantization requires dense F16 A, got format '{}' (ctx dtype {:?})",
                    a_format.name(),
                    ctx_dt
                ));
            }
        }
        let b_format = primary_recipe.format();
        let k_static = resolve_static_k_extent(node, a_tensor, b_tensor, env);
        let a_phys_k = match resolve_static_tensor_physical_k(a_tensor, env) {
            Some(Ok(k)) => Some(k),
            Some(Err(())) => None,
            None => k_static,
        };
        let b_phys_k = match resolve_static_tensor_physical_k(b_tensor, env) {
            Some(Ok(k)) => Some(k),
            Some(Err(())) => None,
            None => k_static,
        };
        let a_resident = a_phys_k
            .and_then(|k| a_format.resident_row_geometry(u64::from(k)).ok());
        let b_resident = b_phys_k
            .and_then(|k| b_format.resident_row_geometry(u64::from(k)).ok());
        let stage = DoubleBufferedTileStage {
            spec: spec.clone(),
            a_tensor,
            b_tensor,
            tile_m,
            tile_n,
            tile_k,
            stages: stages.max(2),
            use_cp_async,
            a_needs_e2m1_quant,
            a_planes: a_format.planes().cloned(),
            a_bytes_per_block: a_format.bytes_per_block(),
            a_elems_per_block: a_format.elems_per_block(),
            a_resident,
            b_planes: b_format.planes().cloned(),
            b_bytes_per_block: b_format.bytes_per_block(),
            b_elems_per_block: b_format.elems_per_block(),
            b_resident,
        };
        return lower_contract_tiled_pipeline(b, node, &stage, env);
    }

    let x_dtype = dense_activation_dtype(secondary_tensor, a_recipe, env.ctx)?;
    match primary_recipe.view() {
        OperandView::NativeUnpack { .. } => {
            use seismic_schedule::planning::contract::{
                QuantizedContractDispatchInputs, QuantizedContractKernelPath, ResidentOperandPath,
            };
            let const_k_lim =
                resolve_static_k_extent(node, primary_tensor, secondary_tensor, env);
            let w_phys_k_opt = match resolve_static_tensor_physical_k(primary_tensor, env) {
                Some(Ok(k)) => Some(k),
                Some(Err(())) => None,
                None => const_k_lim,
            };
            let x_phys_k_ok = !matches!(
                resolve_static_tensor_physical_k(secondary_tensor, env),
                Some(Err(()))
            );
            let resident_geom = w_phys_k_opt.and_then(|k| {
                primary_recipe
                    .format()
                    .resident_row_geometry(u64::from(k))
                    .ok()
            });
            let is_resident_mma16_fp4 = resident_geom
                .as_ref()
                .and_then(ResidentOperandPath::classify)
                .is_some_and(ResidentOperandPath::is_mma16_fp4);
            let row_layout = env
                .state
                .borrow()
                .multi_row_warp_mapping
                .as_ref()
                .map(|m| m.row_layout);
            let mrw_present = row_layout.is_some();
            // Native `Mma16Fp4BFragment` distributes 16 rows across lanes/quads
            // rather than per-warp `rows_per_warp` column slots; when a fused MRW
            // consumer is present, schedule routes to `GeneralQuantized`.
            let has_fused_mrw_consumer = mrw_present
                && node.outputs.iter().any(|edge| {
                    !edge.consumers.is_empty()
                        || matches!(edge.residency, seismic_schedule::ValueResidency::Register)
                        || env.launch_scratch.is_some_and(|layout| {
                            layout.placement_for_val(edge.val).is_some_and(|alloc| {
                                layout.effective_launch_idx() == alloc.producer_launch
                                    && alloc.local_forwarding
                                        == Some(seismic_schedule::ScratchTier::Registers)
                            })
                        })
                });
            let offsets_fast_ok = can_use_e2m1_fast_offsets(
                node,
                primary_tensor,
                secondary_tensor,
                is_resident_mma16_fp4,
                env,
            );
            let kernel_path = QuantizedContractKernelPath::select(QuantizedContractDispatchInputs {
                primary_recipe,
                activation_dtype: x_dtype,
                const_k: const_k_lim,
                weight_physical_k: w_phys_k_opt,
                activation_physical_k_ok: x_phys_k_ok,
                resident_geom: resident_geom.as_ref(),
                offsets_fast_ok,
                is_lane_per_row: row_layout.is_some_and(|layout| layout.is_lane_per_row()),
                nonstandard_k_domain: contract_has_nonstandard_k_domain(node, env),
                mrw_present,
                has_fused_mrw_consumer,
            });
            match kernel_path {
                QuantizedContractKernelPath::E2M1ResidentRows16
                | QuantizedContractKernelPath::E2M1ResidentMma16 { .. }
                | QuantizedContractKernelPath::E2M1Interleaved => {
                    lower_contract_native_unpack_e2m1(
                        b,
                        node,
                        primary_tensor,
                        secondary_tensor,
                        primary_recipe,
                        kernel_path,
                        tile_n,
                        tile_k,
                        streaming_loads,
                        env,
                    )
                }
                QuantizedContractKernelPath::GeneralQuantized => match primary_recipe.format().kind()
                {
                    RepresentationKind::PackedRows(_)
                    | RepresentationKind::External(_)
                    | RepresentationKind::Packed(_) => lower_contract_quantized(
                        b,
                        node,
                        primary_tensor,
                        secondary_tensor,
                        primary_recipe,
                        x_dtype,
                        streaming_loads,
                        env,
                    ),
                    RepresentationKind::Dense(dt) => Err(format!(
                        "Contract OperandView::NativeUnpack cannot lower dense format '{}' ({dt:?})",
                        primary_recipe.format().name()
                    )),
                },
            }
        }
        OperandView::SwarPacked {
            bits,
            magic_bias,
            target,
            needs_prmt,
        } => lower_contract_swar(
            b,
            node,
            primary_tensor,
            secondary_tensor,
            primary_recipe,
            x_dtype,
            bits,
            magic_bias,
            target,
            needs_prmt,
            tile_k,
            streaming_loads,
            env,
        ),
        OperandView::DirectNative(_) => {
            let (a_tensor, b_tensor) = (secondary_tensor, primary_tensor);
            match primary_recipe.format().kind() {
                RepresentationKind::Dense(b_dt) => lower_contract_direct_native_fma(
                    b, node, a_tensor, b_tensor, x_dtype, *b_dt, streaming_loads, env,
                ),
                RepresentationKind::PackedRows(_)
                | RepresentationKind::External(_)
                | RepresentationKind::Packed(_) => lower_contract_quantized(
                    b,
                    node,
                    primary_tensor,
                    secondary_tensor,
                    primary_recipe,
                    x_dtype,
                    streaming_loads,
                    env,
                ),
            }
        }
        OperandView::ScalarDecoded(_) => match primary_recipe.format().kind() {
            RepresentationKind::PackedRows(_)
            | RepresentationKind::External(_)
            | RepresentationKind::Packed(_) => lower_contract_quantized(
                b,
                node,
                primary_tensor,
                secondary_tensor,
                primary_recipe,
                x_dtype,
                streaming_loads,
                env,
            ),
            RepresentationKind::Dense(dense_dt) => {
                lower_contract_direct_native_fma(
                    b,
                    node,
                    secondary_tensor,
                    primary_tensor,
                    x_dtype,
                    *dense_dt,
                    streaming_loads,
                    env,
                )
            }
        },
        other @ (OperandView::QuantizeActivationNvFp4 | OperandView::QuantizeActivationI8 | OperandView::ExactSignedI8 { .. } | OperandView::PackedLanes { .. }) => {
            Err(format!(
                "Contract OperandView {other:?} is not supported by generic SIMT lowering"
            ))
        }
    }
}

pub(super) fn mma_elem_to_dtype(elem: MatrixElem) -> DType {
    match elem {
        MatrixElem::F16 => DType::F16,
        MatrixElem::BF16 => DType::BF16,
        MatrixElem::S8 | MatrixElem::S32 => DType::I32,
        MatrixElem::TF32
        | MatrixElem::F32
        | MatrixElem::F8E4M3
        | MatrixElem::F8E5M2
        | MatrixElem::U8
        | MatrixElem::U32
        | MatrixElem::NvFp4
        | MatrixElem::MxFp4
        | MatrixElem::MxFp8 => DType::F32,
    }
}

pub(super) fn dense_dtype_for_tensor(ctx: &LoweringContext, tensor: TensorId, fallback: DType) -> DType {
    ctx.abi.tensor_dtypes.get(&tensor).copied().unwrap_or(fallback)
}

pub(super) enum DenseRowSource<B: SimtBuilder> {
    Global(B::U64),
    Shared(B::U32),
}

impl<B: SimtBuilder> Clone for DenseRowSource<B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: SimtBuilder> Copy for DenseRowSource<B> {}

pub(super) fn resolve_dense_row_source<B: SimtBuilder>(
    b: &B,
    tensor: TensorId,
    row_delta: SimtVal64<B>,
    env: &LowerEnv<'_, B>,
) -> Result<(DenseRowSource<B>, bool), String> {
    if let Some(layout) = env.launch_scratch {
        if let Some(alloc) = layout.placement_for_tensor(tensor) {
            if layout.effective_launch_idx() == alloc.producer_launch
                && alloc.local_forwarding == Some(ScratchTier::Shared)
            {
                if let Some(slot) = alloc.shared_slot {
                    let row_addr = env.dag_shared_slot_addr(
                        b,
                        layout.scratch_smem_bytes(),
                        slot.byte_offset,
                        row_delta.low_u32(b),
                    );
                    return Ok((DenseRowSource::Shared(row_addr), slot.byte_offset % 16 == 0));
                }
            }
        }
    }
    let base = env.buf_base(b, tensor)?;
    Ok((
        DenseRowSource::Global(b.add_base_u64(base, row_delta.into_u64(b))),
        tensor_base_aligned_16b(env, tensor),
    ))
}

pub(super) fn load_dense_elem_f32<B: SimtBuilder>(
    b: &B,
    src: DenseRowSource<B>,
    k_idx: B::U32,
    dtype: DType,
    streaming: bool,
) -> Result<B::F32, String> {
    match src {
        DenseRowSource::Global(base) => Ok(match dtype {
            DType::F32 => {
                let off64 = b.mul_wide_u32(k_idx, b.const_u32(4));
                let ptr = b.add_base_u64(base, off64);
                let z = b.const_u32(0);
                if streaming {
                    b.bitcast_u32_to_f32(b.ld_global_u32(ptr, z, true))
                } else {
                    b.ld_global_f32(ptr, z)
                }
            }
            DType::F16 => {
                let off64 = b.mul_wide_u32(k_idx, b.const_u32(2));
                let ptr = b.add_base_u64(base, off64);
                b.cvt_f16_to_f32(b.ld_global_u16(ptr, b.const_u32(0)))
            }
            DType::BF16 => {
                let off64 = b.mul_wide_u32(k_idx, b.const_u32(2));
                let ptr = b.add_base_u64(base, off64);
                b.cvt_bf16_to_f32(b.ld_global_u16(ptr, b.const_u32(0)))
            }
            DType::I32 => {
                let off64 = b.mul_wide_u32(k_idx, b.const_u32(4));
                let ptr = b.add_base_u64(base, off64);
                i32_bits_to_f32(b, b.ld_global_u32(ptr, b.const_u32(0), streaming))
            }
            DType::U32 => {
                let off64 = b.mul_wide_u32(k_idx, b.const_u32(4));
                let ptr = b.add_base_u64(base, off64);
                u32_to_f32(b, b.ld_global_u32(ptr, b.const_u32(0), streaming))
            }
            DType::Bool => {
                let byte = b.ld_global_u8(base, k_idx);
                let nz = b.cmp_u32(SimtCmp::Ne, byte, b.const_u32(0));
                b.selp_f32(b.const_f32(1.0), b.const_f32(0.0), nz)
            }
            DType::U64 => {
                let off64 = b.mul_wide_u32(k_idx, b.const_u32(8));
                let ptr = b.add_base_u64(base, off64);
                u32_to_f32(b, b.ld_global_u32(ptr, b.const_u32(0), streaming))
            }
        }),
        DenseRowSource::Shared(smem_row_base) => match dtype {
            DType::F32 => {
                let addr = b.add_u32(smem_row_base, b.shl_u32(k_idx, b.const_u32(2)));
                Ok(b.ld_shared_f32(addr))
            }
            DType::F16 => {
                let addr = b.add_u32(smem_row_base, b.shl_u32(k_idx, b.const_u32(1)));
                Ok(b.cvt_f16_to_f32(b.ld_shared_u16(addr)?))
            }
            DType::BF16 => {
                let addr = b.add_u32(smem_row_base, b.shl_u32(k_idx, b.const_u32(1)));
                Ok(b.cvt_bf16_to_f32(b.ld_shared_u16(addr)?))
            }
            DType::I32 => {
                let addr = b.add_u32(smem_row_base, b.shl_u32(k_idx, b.const_u32(2)));
                Ok(i32_bits_to_f32(b, b.ld_shared_u32(addr)))
            }
            DType::U32 => {
                let addr = b.add_u32(smem_row_base, b.shl_u32(k_idx, b.const_u32(2)));
                Ok(u32_to_f32(b, b.ld_shared_u32(addr)))
            }
            DType::Bool => {
                let addr = b.add_u32(smem_row_base, b.shl_u32(k_idx, b.const_u32(2)));
                let raw = b.ld_shared_u32(addr);
                let nz = b.cmp_u32(SimtCmp::Ne, raw, b.const_u32(0));
                Ok(b.selp_f32(b.const_f32(1.0), b.const_f32(0.0), nz))
            }
            DType::U64 => {
                let addr = b.add_u32(smem_row_base, b.shl_u32(k_idx, b.const_u32(3)));
                Ok(u32_to_f32(b, b.ld_shared_u32(addr)))
            }
        },
    }
}

/// Real 2D tiled CPU contraction lowered strictly through [`SimtBuilder`] MMA
/// primitives (`mma_zero` -> `mma_step` with `MmaOperand::DeviceTensorTile` ->
/// `mma_store_global_masked`). Handles both prefill (`tile_m > 1`) and decode
/// (`tile_m == 1, tile_n > 1`) with exact odd-tail masking and 64-bit offsets.
#[allow(clippy::too_many_arguments)]
pub(super) fn lower_contract_cpu_tiled_mma<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    a_tensor: TensorId,
    b_tensor: TensorId,
    spec: &MatrixAtomSpec,
    streaming_loads: bool,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let (tile_m, tile_n, tile_k, elem) = (spec.m, spec.n, spec.k, spec.a);
    let output_body = node.contraction_map().and_then(|m| m.output_body.as_ref());
    let out_tensor = node
        .outputs
        .iter()
        .find_map(|edge| match edge.residency {
            ValueResidency::Global(t) => Some(t),
            _ => None,
        });
    let shared_output = node.outputs.iter().find_map(|edge| match edge.residency {
        ValueResidency::Shared { smem_offset, .. } => Some((edge.val, smem_offset)),
        _ => None,
    });
    if output_body.is_none() && out_tensor.is_none() && shared_output.is_none() {
        return Err(
            "CPU tiled MMA contraction requires a Global/Shared output or absorbed output_body"
                .to_string(),
        );
    }
    // Never write raw `int32_t` S32 accumulator bits directly into an `F32` tensor.
    if spec.acc == MatrixElem::S32 && output_body.is_none() {
        if let Some(ot) = out_tensor {
            let out_dtype = env.ctx.abi.tensor_dtypes.get(&ot).copied().unwrap_or(DType::F32);
            if out_dtype != DType::I32 {
                return Err(format!(
                    "CPU tiled MMA S32 direct store requires I32 output tensor, got {out_dtype:?}"
                ));
            }
        }
    }

    let elem_bytes: u32 = match (elem, spec.acc) {
        (MatrixElem::F32, MatrixElem::F32) => 4,
        (MatrixElem::F16 | MatrixElem::BF16, MatrixElem::F32) => 2,
        (MatrixElem::S8, MatrixElem::S32) => 1,
        _ => {
            return Err(format!(
                "CPU tiled MMA contraction does not support dense elem {elem:?} -> {:?}",
                spec.acc
            ));
        }
    };

    let (m_ext, n_ext, k_ext) = resolve_mma_extents(b, node, a_tensor, b_tensor, env)?;
    let m_lim = m_ext.runtime;
    let n_lim = n_ext.runtime;
    let k_lim = k_ext.runtime;

    let batched_rank3 = node.contraction_map().and_then(|m| m.batched_rank3.as_ref());
    let a_row_stride = super::contract_pipeline::resolve_rank2_row_stride_mode(
        b,
        a_tensor,
        k_ext,
        elem_bytes,
        false,
        batched_rank3.is_some_and(|br| br.a_group_axis == 1),
        batched_rank3.is_some_and(|br| br.a_group_axis == 0),
        env,
        "CPU matrix tile A",
    )?;
    let b_row_stride = super::contract_pipeline::resolve_rank2_row_stride_mode(
        b,
        b_tensor,
        k_ext,
        elem_bytes,
        false,
        batched_rank3.is_some_and(|br| br.b_group_axis == 1),
        batched_rank3.is_some_and(|br| br.b_group_axis == 0),
        env,
        "CPU matrix tile B",
    )?;
    let a_row_stride_elems = a_row_stride.elems_u32;
    let b_row_stride_elems = b_row_stride.elems_u32;
    let direct_output = match out_tensor {
        Some(ot) if output_body.is_none() => Some(
            super::contract_pipeline::resolve_mma_output_base_and_row_stride(
                b, node, ot, n_ext, 4, env, "CPU matrix tile",
            )?,
        ),
        _ => None,
    };

    let c_elem_bytes_u = b.const_u32(4);
    let elem_bytes_u = b.const_u32(elem_bytes);
    let a_row_stride_bytes = b.mul_u32(a_row_stride_elems, elem_bytes_u);
    let b_row_stride_bytes = b.mul_u32(b_row_stride_elems, elem_bytes_u);

    let mut a_base = env.buf_base(b, a_tensor)?;
    let mut b_base = env.buf_base(b, b_tensor)?;
    if let Some(batch) = batched_rank3 {
        a_base = super::contract_pipeline::offset_batched_rank3_base(
            b,
            a_base,
            a_tensor,
            batch.a_group_axis,
            elem_bytes,
            None,
            None,
            env,
        )?;
        b_base = super::contract_pipeline::offset_batched_rank3_base(
            b,
            b_base,
            b_tensor,
            batch.b_group_axis,
            elem_bytes,
            None,
            batch.b_group_expr.as_ref(),
            env,
        )?;
    }
    let zero_u = b.const_u32(0);
    let cta_x = env.contract_col_coord().unwrap_or_else(|| b.ctaid_x());
    let cta_y = env.contract_row_coord().unwrap_or_else(|| b.ctaid_y());
    let m0 = b.mul_u32(cta_y, b.const_u32(tile_m));
    let n0 = b.mul_u32(cta_x, b.const_u32(tile_n));

    let m_in = b.cmp_u32(SimtCmp::Lt, m0, m_lim);
    let m_rem = b.selp_u32(b.sub_u32(m_lim, m0), zero_u, m_in);
    let cta_valid_m = b.min_u32(m_rem, b.const_u32(tile_m));

    let n_in = b.cmp_u32(SimtCmp::Lt, n0, n_lim);
    let n_rem = b.selp_u32(b.sub_u32(n_lim, n0), zero_u, n_in);
    let cta_valid_n = b.min_u32(n_rem, b.const_u32(tile_n));

    // One CTA owns exactly the atom selected and priced by the provider.
    // Its edge is recorded by mma_zero before building the K loop.
    let (mr, nr, kc) = (tile_m, tile_n, tile_k);
    let mr_u = b.const_u32(mr);
    let nr_u = b.const_u32(nr);
    let kc_u = b.const_u32(kc);
    let tile_spill_smem = if output_body.is_some() {
        Some(env.alloc_dedicated_cta_smem_slot(
            b,
            "cpu_amx_epi_tile",
            "cpu_amx_epi_tile",
            16,
            mr.saturating_mul(nr).saturating_mul(4),
        )?)
    } else if let Some((val, smem_offset)) = shared_output {
        let slot_id = format!("coupled_cpu_amx_tile_v{}", val.0);
        let dedicated = env.alloc_planned_shared_slot(
            b,
            "coupled_cpu_amx_out",
            &slot_id,
            smem_offset,
            16,
            mr.saturating_mul(nr).saturating_mul(4),
        )?;
        env.insert_coupled_mma_tile(val, dedicated, mr, nr, spec.acc);
        Some(dedicated)
    } else {
        None
    };
    let coupled_tiles = env.coupled_mma_tiles_snapshot();

    b.for_loop_u32(zero_u, cta_valid_m, mr_u, None, |b, mi| {
        let row_start = b.add_u32(m0, mi);
        let valid_m = b.min_u32(b.sub_u32(cta_valid_m, mi), mr_u);
        let a_row_byte_off = b.mul_wide_u32(row_start, a_row_stride_bytes);

        b.for_loop_u32(zero_u, cta_valid_n, nr_u, None, |b, ni| {
            let col_start = b.add_u32(n0, ni);
            let valid_n = b.min_u32(b.sub_u32(cta_valid_n, ni), nr_u);
            let b_row_byte_off = b.mul_wide_u32(col_start, b_row_stride_bytes);

            let acc = b.mma_zero(spec)?;
            b.for_loop_u32(zero_u, k_lim, kc_u, None, |b, k0| {
                let valid_k = b.min_u32(b.sub_u32(k_lim, k0), kc_u);
                let k_byte_off = b.mul_wide_u32(k0, elem_bytes_u);
                let a_byte_off = b.add_base_u64(a_row_byte_off, k_byte_off);
                let b_byte_off = b.add_base_u64(b_row_byte_off, k_byte_off);
                let a_op = MmaOperand::DeviceTensorTile {
                    base: a_base,
                    byte_offset: a_byte_off,
                    rows: valid_m,
                    cols: valid_k,
                    row_stride_elems: a_row_stride_elems,
                    transpose: false,
                    elem_dtype: elem,
                    access_mode: seismic_schedule::AccessMode::Default,
                };
                let b_op = MmaOperand::DeviceTensorTile {
                    base: b_base,
                    byte_offset: b_byte_off,
                    rows: valid_n,
                    cols: valid_k,
                    row_stride_elems: b_row_stride_elems,
                    transpose: true,
                    elem_dtype: elem,
                    access_mode: seismic_schedule::AccessMode::from_streaming(streaming_loads),
                };
                let _ = b.mma_step(spec, &a_op, &b_op, acc.clone(), None)?;
                Ok(())
            })?;

            if let (Some(body), Some(tile_buf)) = (output_body, tile_spill_smem) {
                let row_stride_bytes = b.const_u32(nr.saturating_mul(4));
                b.mma_store_shared(spec, &acc, tile_buf, row_stride_bytes)?;
                let one_u = b.const_u32(1);
                let c2 = b.const_u32(2);
                b.for_loop_u32(zero_u, valid_m, one_u, None, |b, lr| {
                    let gr = b.add_u32(row_start, lr);
                    let row_off = b.mul_u32(lr, nr_u);
                    b.for_loop_u32(zero_u, valid_n, one_u, None, |b, lc| {
                        let gc = b.add_u32(col_start, lc);
                        let elem_idx = b.add_u32(row_off, lc);
                        let addr = b.add_u32(tile_buf, b.shl_u32(elem_idx, c2));
                        let val = match spec.acc {
                            MatrixElem::F32 => b.ld_shared_f32(addr),
                            MatrixElem::S32 => i32_bits_to_f32(b, b.ld_shared_u32(addr)),
                            other => {
                                return Err(format!(
                                    "CPU AMX epilogue unsupported accumulator {other:?}"
                                ));
                            }
                        };
                        if coupled_tiles.is_empty() {
                            super::contract_quantized::emit_contract_output_body(
                                b, node, body, gr, gc, val, env,
                            )
                        } else {
                            env.with_isolated_scope(|| {
                                for &(sib_vid, sib_base, sib_tm, sib_tn, sib_acc) in &coupled_tiles {
                                    if sib_tm == mr && sib_tn == nr {
                                        let sib_addr = b.add_u32(sib_base, b.shl_u32(elem_idx, c2));
                                        let sib_val = match sib_acc {
                                            MatrixElem::F32 => b.ld_shared_f32(sib_addr),
                                            MatrixElem::S32 => {
                                                i32_bits_to_f32(b, b.ld_shared_u32(sib_addr))
                                            }
                                            other => {
                                                return Err(format!(
                                                    "CPU AMX coupled sibling unsupported accumulator {other:?}"
                                                ));
                                            }
                                        };
                                        env.insert_val(sib_vid, TypedVal::F32(sib_val));
                                    }
                                }
                                super::contract_quantized::emit_contract_output_body(
                                    b, node, body, gr, gc, val, env,
                                )
                            })
                        }
                    })
                })
            } else if let (Some(_), Some(tile_buf)) = (shared_output, tile_spill_smem) {
                let row_stride_bytes = b.const_u32(nr.saturating_mul(4));
                b.mma_store_shared(spec, &acc, tile_buf, row_stride_bytes)?;
                Ok(())
            } else {
                let (c_base, c_stride) = direct_output.as_ref().expect("validated direct output");
                let c_row_stride_bytes_u64 = c_stride.into_u64(b);
                let c_row_byte_off = mul_u64_by_u32_exact(b, c_row_stride_bytes_u64, row_start);
                let c_col_byte_off = b.mul_wide_u32(col_start, c_elem_bytes_u);
                let c_tile_base =
                    b.add_base_u64(b.add_base_u64(*c_base, c_row_byte_off), c_col_byte_off);
                b.mma_store_global_masked(
                    spec,
                    &acc,
                    c_tile_base,
                    zero_u,
                    c_row_stride_bytes_u64,
                    valid_m,
                    valid_n,
                )?;
                Ok(())
            }
        })
    })
}

/// Streaming register-FMA contraction for dense non-MMA contractions
/// (`OperandView::DirectNative` with `mma: None` and `OperandView::ScalarDecoded`
/// on `RepresentationKind::Dense`, e.g. `BF16` on targets without native BF16 MMA).
pub(super) fn lower_contract_direct_native_fma<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    a_tensor: TensorId,
    b_tensor: TensorId,
    a_fallback_dtype: DType,
    b_fallback_dtype: DType,
    streaming_loads: bool,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let a_dtype = dense_dtype_for_tensor(env.ctx, a_tensor, a_fallback_dtype);
    let b_dtype = dense_dtype_for_tensor(env.ctx, b_tensor, b_fallback_dtype);

    let tid = b.tid_x();
    let cta_x = env.contract_col_coord().unwrap_or_else(|| b.ctaid_x());
    let cta_y = env.contract_row_coord().unwrap_or_else(|| b.ctaid_y());
    let block_dim_x = env.block_dim_x(b);
    let a_elem_bytes = match a_dtype {
        DType::F32 | DType::U32 | DType::I32 => 4u32,
        DType::F16 | DType::BF16 => 2u32,
        DType::U64 => 8u32,
        DType::Bool => 1u32,
    };
    let b_elem_bytes = match b_dtype {
        DType::F32 | DType::U32 | DType::I32 => 4u32,
        DType::F16 | DType::BF16 => 2u32,
        DType::U64 => 8u32,
        DType::Bool => 1u32,
    };

    let (k_start_u, k_end_u, k_step_sym, k_step_u) =
        resolve_contract_k_domain(b, node, b_tensor, a_tensor, env)?;
    let offsets = resolve_contract_operand_offsets(b, node, b_tensor, a_tensor, env)?;
    // Each operand owns its physical row axis. In particular B[N,G,K]
    // has an N pitch of G*K while B[G,N,K] has an N pitch of K.
    let row_stride = |tensor, axis| -> Result<SimtVal64<B>, String> {
        if let Some(stride) = contract_axis_stride(b, tensor, axis, env)? {
            return Ok(stride);
        }
        if env.split_reduce().is_some_and(|s| s.role == seismic_schedule::SplitReduceRole::Partial)
            || offsets.w_batched_rank3_group.is_some()
        {
            return Err(format!("missing physical pitch of batched or partitioned operand {tensor:?}"));
        }
        Ok(SimtVal64::U32(k_end_u))
    };
    let a_row_axis = node.contraction_map().map_or(offsets.x_row_axis, |map| {
        map.batched_rank3.as_ref().map_or(0, |batch| batch.a_m_axis())
    });
    let b_row_axis = node.contraction_map().and_then(|map| map.b_physical_n_axis)
        .unwrap_or_else(|| env.ctx.abi.tensor_extents.get(&b_tensor)
            .map_or(0, |extents| extents.len().saturating_sub(2)));
    let resolve_col_stride_elems = |tensor: TensorId| -> Result<Option<B::U32>, String> {
        if let Some(expr) = env
            .ctx
            .abi.tensor_strides
            .get(&tensor)
            .and_then(|s| s.last())
            .filter(|e| !matches!(e, SymExpr::Const(1)) && sym_expr_in_scope(e, env))
        {
            Ok(Some(eval_sym_expr_u32(b, expr, env)?))
        } else {
            Ok(None)
        }
    };
    let a_row_stride_val64 = row_stride(a_tensor, a_row_axis)?;
    let b_row_stride_val64 = row_stride(b_tensor, b_row_axis)?;
    let a_col_stride_elems = resolve_col_stride_elems(a_tensor)?;
    let b_col_stride_elems = resolve_col_stride_elems(b_tensor)?;

    let resolve_a_row = |m_idx: B::U32| -> Result<(DenseRowSource<B>, SimtVal64<B>, bool), String> {
        let a_row_idx = match offsets.x_row_base {
            Some(off) => b.add_u32(m_idx, off),
            None => m_idx,
        };
        let a_row_base_elem =
            mul_simt64(b, SimtVal64::U32(a_row_idx), a_row_stride_val64)?.into_u64(b);
        let a_row_with_batch = match offsets.x_batch_elem_off {
            Some(batch_off) => b.add_base_u64(a_row_base_elem, batch_off),
            None => a_row_base_elem,
        };
        let a_row_elem_off = match offsets.x_col_base {
            Some(col_off) => {
                let col64 = match a_col_stride_elems {
                    Some(cs) => b.mul_wide_u32(col_off, cs),
                    None => b.cvt_u32_to_u64(col_off),
                };
                b.add_base_u64(a_row_with_batch, col64)
            }
            None => a_row_with_batch,
        };
        let a_row_byte_off = mul_simt64(
            b,
            SimtVal64::U64(a_row_elem_off),
            SimtVal64::Const(u64::from(a_elem_bytes)),
        )?;
        let (src, aligned) = resolve_dense_row_source(b, a_tensor, a_row_byte_off, env)?;
        Ok((src, a_row_byte_off, aligned))
    };

    let multi_row_warp_mapping = env.state.borrow().multi_row_warp_mapping.clone();
    if let Some(ref mapping) = multi_row_warp_mapping {
        if !mapping.row_layout.is_lane_per_row() {
            mapping.validate([block_dim_x, 1, 1])?;
            let zero_u = b.const_u32(0);
            let one_u = b.const_u32(1);
            let tile_m = mapping.tile_m.max(1) as usize;
            let subgroup = mapping.subgroup_size;
            let sg_mask = b.const_u32(subgroup - 1);
            let sg_shift = b.const_u32(subgroup.trailing_zeros());
            let lane_id = b.and_u32(tid, sg_mask);
            let warp_id = b.shr_u32(tid, sg_shift);
            let col_indices = compute_multi_row_col_indices(b, cta_x, warp_id, lane_id, mapping);
            let num_cols = col_indices.len();
            let n_lim = if sym_expr_in_scope(&mapping.logical_n, env) {
                Some(eval_sym_expr_u32(b, &mapping.logical_n, env)?)
            } else {
                resolve_contract_n_lim(b, node, b_tensor, env)?
            };
            let n_max_idx = n_lim.map(|n_u| b.sub_u32(n_u, one_u));
            let (m_indices, m_lim) = multi_row_coordinates(b, cta_y, Some(mapping), env)?;
            let m_max_idx = m_lim.map(|m_u| b.sub_u32(m_u, one_u));
            let is_lane0 = b.cmp_u32(SimtCmp::Eq, lane_id, zero_u);
            let out_dest = ContractOutputDest::resolve(b, node, n_lim, &offsets, env)?;
            // Merge F32 partials before any casts, residuals, or output stores.
            if let Some(split_spec) = env.split_reduce() {
                if split_spec.role == seismic_schedule::SplitReduceRole::Merge {
                    return super::contract_quantized::emit_split_k_merge_outputs(
                        b,
                        node,
                        &col_indices,
                        &m_indices,
                        m_lim,
                        n_lim,
                        &out_dest,
                        Some(is_lane0),
                        &split_spec,
                        env,
                    );
                }
            }
            let mut a_row_srcs: Vec<DenseRowSource<B>> = Vec::with_capacity(tile_m);
            let mut a_row_byte_offs: Vec<SimtVal64<B>> = Vec::with_capacity(tile_m);
            let mut a_all_aligned_16b = true;
            for &m_r in &m_indices {
                let safe_m_r = match m_max_idx {
                    Some(max_idx) => b.min_u32(m_r, max_idx),
                    None => m_r,
                };
                let (a_src, a_off, a_al) = resolve_a_row(safe_m_r)?;
                a_all_aligned_16b &= a_al;
                a_row_srcs.push(a_src);
                a_row_byte_offs.push(a_off);
            }
            let mut b_row_srcs: Vec<DenseRowSource<B>> = Vec::with_capacity(num_cols);
            let mut b_row_byte_offs: Vec<SimtVal64<B>> = Vec::with_capacity(num_cols);
            let mut b_all_aligned_16b = true;
            for &col_r in &col_indices {
                let safe_col_r = match n_max_idx {
                    Some(max_idx) => b.min_u32(col_r, max_idx),
                    None => col_r,
                };
                let b_row_idx = match offsets.w_row_base {
                    Some(off) => b.add_u32(safe_col_r, off),
                    None => safe_col_r,
                };
                let b_row_base_elem =
                    mul_simt64(b, SimtVal64::U32(b_row_idx), b_row_stride_val64)?.into_u64(b);
                let b_row_with_batch = match offsets.w_batch_elem_off {
                    Some(batch_off) => b.add_base_u64(b_row_base_elem, batch_off),
                    None => b_row_base_elem,
                };
                let b_row_elem_off = match offsets.w_col_base {
                    Some(col_off) => {
                        let col64 = match b_col_stride_elems {
                            Some(cs) => b.mul_wide_u32(col_off, cs),
                            None => b.cvt_u32_to_u64(col_off),
                        };
                        b.add_base_u64(b_row_with_batch, col64)
                    }
                    None => b_row_with_batch,
                };
                let b_row_byte_off = mul_simt64(
                    b,
                    SimtVal64::U64(b_row_elem_off),
                    SimtVal64::Const(u64::from(b_elem_bytes)),
                )?;
                b_row_byte_offs.push(b_row_byte_off);
                let (b_src, b_al) = resolve_dense_row_source(b, b_tensor, b_row_byte_off, env)?;
                b_all_aligned_16b &= b_al;
                b_row_srcs.push(b_src);
            }

            let accs: Vec<B::F32> = (0..(tile_m * num_cols))
                .map(|_| b.alloc_f32(b.const_f32(0.0)))
                .collect();

            let emit_scalar_k_loop = |b: &B, k_lo: B::U32| -> Result<(), String> {
                super::coop_primitives::strided_for_loop_u32(
                    b,
                    k_lo,
                    k_end_u,
                    &k_step_sym,
                    k_step_u,
                    lane_id,
                    subgroup,
                    None,
                    |b, k| {
                        let load_strided = |src: DenseRowSource<B>,
                                            col_stride: Option<B::U32>,
                                            elem_bytes: u32,
                                            dtype: DType,
                                            streaming: bool|
                         -> Result<B::F32, String> {
                            match (src, col_stride) {
                                (DenseRowSource::Global(base), Some(cs)) => {
                                    let elem_off64 = SimtVal64::U64(b.mul_wide_u32(k, cs));
                                    let byte_off64 = mul_simt64(
                                        b,
                                        elem_off64,
                                        SimtVal64::Const(u64::from(elem_bytes)),
                                    )?;
                                    let ptr = b.add_base_u64(base, byte_off64.into_u64(b));
                                    load_dense_elem_f32(
                                        b,
                                        DenseRowSource::Global(ptr),
                                        b.const_u32(0),
                                        dtype,
                                        streaming,
                                    )
                                }
                                (src, Some(cs)) => {
                                    load_dense_elem_f32(b, src, b.mul_u32(k, cs), dtype, streaming)
                                }
                                (src, None) => load_dense_elem_f32(b, src, k, dtype, streaming),
                            }
                        };
                        for (r, &b_src) in b_row_srcs.iter().enumerate() {
                            let vb = load_strided(
                                b_src,
                                b_col_stride_elems,
                                b_elem_bytes,
                                b_dtype,
                                streaming_loads,
                            )?;
                            for (mi, &a_src) in a_row_srcs.iter().enumerate() {
                                let va = load_strided(
                                    a_src,
                                    a_col_stride_elems,
                                    a_elem_bytes,
                                    a_dtype,
                                    false,
                                )?;
                                let slot = mi * num_cols + r;
                                let next = b.fma_f32(va, vb, accs[slot]);
                                b.assign_f32(accs[slot], next);
                            }
                        }
                        Ok(())
                    },
                )
            };

            let can_vec4 = a_all_aligned_16b
                && b_all_aligned_16b
                && a_col_stride_elems.is_none()
                && b_col_stride_elems.is_none()
                && matches!(k_step_sym, SymExpr::Const(1))
                && matches!(a_dtype, DType::BF16 | DType::F16 | DType::F32)
                && matches!(b_dtype, DType::BF16 | DType::F16 | DType::F32);

            let emit_k_body = |b: &B| -> Result<(), String> {
                if can_vec4 {
                    let a_mask = b.const_u32(a_elem_bytes * 4 - 1);
                    let b_mask = b.const_u32(b_elem_bytes * 4 - 1);
                    let mut a_or = zero_u;
                    for &ao in &a_row_byte_offs {
                        a_or = b.or_u32(a_or, ao.low_u32(b));
                    }
                    let a_mis = b.and_u32(a_or, a_mask);
                    let mut b_or = zero_u;
                    for &bo in &b_row_byte_offs {
                        b_or = b.or_u32(b_or, bo.low_u32(b));
                    }
                    let b_mis = b.and_u32(b_or, b_mask);
                    let k0_ok =
                        b.cmp_u32(SimtCmp::Eq, b.and_u32(k_start_u, b.const_u32(3)), zero_u);
                    let align_ok = b.and_pred(
                        k0_ok,
                        b.cmp_u32(SimtCmp::Eq, b.or_u32(a_mis, b_mis), zero_u),
                    );
                    b.if_else(
                        align_ok,
                        |b| {
                            let k_vec_count = b.shr_u32(k_end_u, b.const_u32(2));
                            let k_vec_end = b.shl_u32(k_vec_count, b.const_u32(2));
                            super::coop_primitives::strided_for_loop_u32(
                                b,
                                b.shr_u32(k_start_u, b.const_u32(2)),
                                k_vec_count,
                                &SymExpr::Const(1),
                                one_u,
                                lane_id,
                                subgroup,
                                None,
                                |b, vec_idx| {
                                    let k = b.shl_u32(vec_idx, b.const_u32(2));
                                    for (r, &b_src) in b_row_srcs.iter().enumerate() {
                                        let vb4 = super::decode::load_dense_4_f32(
                                            b, b_src, k, 0, b_dtype, true,
                                        )?;
                                        for (mi, &a_src) in a_row_srcs.iter().enumerate() {
                                            let va4 = super::decode::load_dense_4_f32(
                                                b, a_src, k, 0, a_dtype, true,
                                            )?;
                                            let slot = mi * num_cols + r;
                                            let mut cur = accs[slot];
                                            for lane in 0..4 {
                                                cur = b.fma_f32(va4[lane], vb4[lane], cur);
                                            }
                                            b.assign_f32(accs[slot], cur);
                                        }
                                    }
                                    Ok(())
                                },
                            )?;
                            emit_scalar_k_loop(b, k_vec_end)
                        },
                        |b| emit_scalar_k_loop(b, k_start_u),
                    )
                } else {
                    emit_scalar_k_loop(b, k_start_u)
                }
            };

            let non_empty_guard = match (n_lim, m_lim) {
                (Some(n_u), Some(m_u)) => Some(b.and_pred(
                    b.cmp_u32(SimtCmp::Gt, n_u, zero_u),
                    b.cmp_u32(SimtCmp::Gt, m_u, zero_u),
                )),
                (Some(n_u), None) => Some(b.cmp_u32(SimtCmp::Gt, n_u, zero_u)),
                (None, Some(m_u)) => Some(b.cmp_u32(SimtCmp::Gt, m_u, zero_u)),
                (None, None) => None,
            };
            if let Some(guard) = non_empty_guard {
                b.if_else(guard, emit_k_body, |_| Ok(()))?;
            } else {
                emit_k_body(b)?;
            }

            let sg = SubgroupGeom::new(subgroup);
            let row_sums: Vec<B::F32> = accs
                .into_iter()
                .map(|acc| sg.reduce_xor(b, acc, subgroup))
                .collect();

            return super::contract_quantized::emit_multi_row_warp_outputs(
                b,
                node,
                row_sums,
                &col_indices,
                &m_indices,
                m_lim,
                n_lim,
                &out_dest,
                Some(is_lane0),
                env,
            );
        }
    }
    let (a_row_src, _, _) = resolve_a_row(cta_y)?;
    let b_row_idx = match offsets.w_row_base {
        Some(off) => b.add_u32(cta_x, off),
        None => cta_x,
    };
    let b_row_base_elem =
        mul_simt64(b, SimtVal64::U32(b_row_idx), b_row_stride_val64)?.into_u64(b);
    let b_row_with_batch = match offsets.w_batch_elem_off {
        Some(batch_off) => b.add_base_u64(b_row_base_elem, batch_off),
        None => b_row_base_elem,
    };
    let b_row_elem_off = match offsets.w_col_base {
        Some(col_off) => {
            let col64 = match b_col_stride_elems {
                Some(cs) => b.mul_wide_u32(col_off, cs),
                None => b.cvt_u32_to_u64(col_off),
            };
            b.add_base_u64(b_row_with_batch, col64)
        }
        None => b_row_with_batch,
    };
    let b_row_byte_off = mul_simt64(
        b,
        SimtVal64::U64(b_row_elem_off),
        SimtVal64::Const(u64::from(b_elem_bytes)),
    )?;
    let (b_row_src, _) = resolve_dense_row_source(b, b_tensor, b_row_byte_off, env)?;

    let acc = b.alloc_f32(b.const_f32(0.0));
    super::coop_primitives::strided_for_loop_u32(
        b,
        k_start_u,
        k_end_u,
        &k_step_sym,
        k_step_u,
        tid,
        block_dim_x,
        None,
        |b, k| {
            let load_strided = |src: DenseRowSource<B>,
                                col_stride: Option<B::U32>,
                                elem_bytes: u32,
                                dtype: DType,
                                streaming: bool|
             -> Result<B::F32, String> {
                match (src, col_stride) {
                    (DenseRowSource::Global(base), Some(cs)) => {
                        let elem_off64 = SimtVal64::U64(b.mul_wide_u32(k, cs));
                        let byte_off64 =
                            mul_simt64(b, elem_off64, SimtVal64::Const(u64::from(elem_bytes)))?;
                        let ptr = b.add_base_u64(base, byte_off64.into_u64(b));
                        load_dense_elem_f32(
                            b,
                            DenseRowSource::Global(ptr),
                            b.const_u32(0),
                            dtype,
                            streaming,
                        )
                    }
                    (src, Some(cs)) => load_dense_elem_f32(b, src, b.mul_u32(k, cs), dtype, streaming),
                    (src, None) => load_dense_elem_f32(b, src, k, dtype, streaming),
                }
            };
            let va = load_strided(a_row_src, a_col_stride_elems, a_elem_bytes, a_dtype, false)?;
            let vb = load_strided(
                b_row_src,
                b_col_stride_elems,
                b_elem_bytes,
                b_dtype,
                streaming_loads,
            )?;
            let next = b.fma_f32(va, vb, acc);
            b.assign_f32(acc, next);
            Ok(())
        },
    )?;

    let out_dest = ContractOutputDest::resolve(
        b,
        node,
        resolve_contract_n_lim(b, node, b_tensor, env)?,
        &offsets,
        env,
    )?;
    let out_idx = out_dest.elem_index_u64(b, cta_y, cta_x);
    reduce_cta_f32_and_store(b, node, acc, tid, out_idx, block_dim_x, env)
}

/// Complete CTA-wide `F32` sum reduction across all `block_dim_x` lanes, then
/// store via `emit_scalar_outputs` on thread 0.
///
/// - When `block_dim_x > subgroup_size`: requires `block_dim_x % subgroup_size == 0`
///   (fails closed otherwise so inactive lanes in a partial trailing warp are never read).
/// - When `block_dim_x < subgroup_size`: requires `block_dim_x.is_power_of_two()`
///   and reduces only across `delta = block_dim_x / 2 .. 1` with active membermask
///   `(1u32 << block_dim_x) - 1`.
/// - When `block_dim_x <= subgroup_size`: pure warp butterfly shuffle (`shfl_bfly_f32_masked`),
///   zero shared memory, zero barriers.
/// - When `block_dim_x > subgroup_size`: warp butterfly followed by a minimal
///   `num_warps * 4`-byte shared-memory cross-warp reduction + `barrier()` so
///   warps `1..num_warps` are never dropped.
pub(super) fn reduce_cta_f32_and_store<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    mut sum: B::F32,
    tid: B::U32,
    cta_x: SimtVal64<B>,
    block_dim_x: u32,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let sg = SubgroupGeom::from_builder(b);
    let subgroup = sg.size();
    let num_warps = sg.subgroups_per_cta(block_dim_x)?;
    if block_dim_x < subgroup && !block_dim_x.is_power_of_two() {
        return Err(format!(
            "sub-warp CTA reduction requires power-of-two block_dim_x, got {block_dim_x} (subgroup_size {subgroup})"
        ));
    }

    let zero_u = b.const_u32(0);

    // 1. Intra-subgroup butterfly reduction over active lanes only.
    sum = sg.reduce_xor(b, sum, block_dim_x);

    // Reuse any pre-allocated Scope-0 `cross_stage_cells` entry (never overwrite
    // it with a nested-scope cell), or allocate one outside `is_lane0`/`is_tid0`
    // so both `env.vals` and `env.reg_tensors` strictly dominate downstream stages.
    env.ensure_node_output_cells(b, node)?;

    // 2. Single-subgroup CTA: zero SMEM, zero barrier.
    if block_dim_x <= subgroup {
        let is_lane0 = b.cmp_u32(SimtCmp::Eq, tid, zero_u);
        return b.if_else(
            is_lane0,
            |b| {
                if super::contract_quantized::emit_absorbed_contract_epilogue_scalar(
                    b, node, sum, env,
                )? {
                    return Ok(());
                }
                emit_scalar_outputs(b, node, sum, cta_x, env)
            },
            |_| Ok(()),
        );
    }

    // 3. Multi-subgroup CTA: reduce `num_warps` partials through tiny SMEM scratch.
    use crate::PlannedSmemEmitter;
    let reqs = [seismic_schedule::scratch::LocalTempRequest {
        id: "cta_reduce_partials".to_string(),
        owner_origin: "contract_cta_reduce_partials".to_string(),
        scope: ValueReplicationScope::Cta,
        elem_bytes: 4,
        extents: vec![SymExpr::Const(i64::from(num_warps))],
        align_bytes: 4,
        live_interval: (0, 0),
        participant: seismic_schedule::scratch::ParticipantKind::CrossLaneCollective,
        phase_deps: vec![0],
    }];
    let solved =
        seismic_schedule::scratch::solve_launch_local_layout(&reqs, num_warps * 4, &|_| None)?;
    let mut reduce_arena = env.open_planned_smem_arena(b, &solved.layout, &solved.derived_fences)?;
    let reduce_slot = reduce_arena.take_slot_by_id("cta_reduce_partials")?;
    reduce_arena.begin_write(&reduce_slot, 0)?;
    let smem_base = reduce_arena.slot_addr_for_write(
        &reduce_slot,
        crate::SlotOffset::Static { byte_offset: 0 },
        4,
        4,
    )?;
    let lane_id = sg.lane_id(b, tid);
    let warp_id = sg.subgroup_id(b, tid);
    let is_warp_lane0 = b.cmp_u32(SimtCmp::Eq, lane_id, zero_u);
    b.if_else(
        is_warp_lane0,
        |b| {
            let byte_off = b.add_u32(smem_base, b.shl_u32(warp_id, b.const_u32(2)));
            b.st_shared_f32(byte_off, sum);
            Ok(())
        },
        |_| Ok(()),
    )?;
    reduce_arena.finish_write(&reduce_slot)?;
    let reduce_tok = reduce_arena
        .handoff_phase(&[&reduce_slot], 0, 0)?
        .pop()
        .expect("cta_reduce_partials phase token");
    let smem_base = reduce_arena.slot_addr_for_read(
        &reduce_slot,
        &reduce_tok,
        crate::SlotOffset::Static { byte_offset: 0 },
        4,
        4,
    )?;

    let is_tid0 = b.cmp_u32(SimtCmp::Eq, tid, zero_u);
    let res = b.if_else(
        is_tid0,
        |b| {
            let mut total = b.ld_shared_f32(smem_base);
            for w in 1..num_warps {
                let w_off = b.add_u32(smem_base, b.const_u32(w * 4));
                let part = b.ld_shared_f32(w_off);
                total = b.add_f32(total, part);
            }
            if super::contract_quantized::emit_absorbed_contract_epilogue_scalar(
                b, node, total, env,
            )? {
                return Ok(());
            }
            emit_scalar_outputs(b, node, total, cta_x, env)
        },
        |_| Ok(()),
    );
    reduce_arena.mark_consumed(&reduce_slot, reduce_tok)?;
    res
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ptx::{PtxArch, PtxEmitter};
    use seismic_loop_ir::{SymExpr, WorkDomainId};
    use seismic_operand::{
        derive_recipes, BackendTarget, MatrixElem, OperandFormat,
        TargetCapabilities,
    };
    use seismic_schedule::{
        derive_tile_pipeline_spec, AccessMode, CodeWordSchedule, ExecutionMapping,
        MultiRowWarpMapping, ResultEdge, ScheduledGraph, ScheduledNode, ScheduledNodeKind,
        SegmentedContractSlice, ValueResidency, WarpRowLayout,
    };

    #[test]
    fn multi_row_tail_preserves_exact_rows_at_u32_limit() {
        use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};

        let b = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "multi_row_tail");
        let output = b.load_buf_base(0);
        let mut expected = Vec::new();
        for tile in 1..=8 {
            let last = (u32::MAX - 1) / tile;
            for cta in [0, last - 1, last] {
                let rows = tile_row_indices(&b, b.const_u32(cta), tile);
                for (offset, row) in rows.into_iter().enumerate() {
                    b.st_global_u32(output, b.const_u32(4 * expected.len() as u32), row);
                    let wide = u64::from(cta) * u64::from(tile) + offset as u64;
                    expected.push(u32::try_from(wide).unwrap_or(u32::MAX));
                }
            }
        }
        let mapping = MultiRowWarpMapping {
            logical_n: SymExpr::Const(i64::from(u32::MAX)),
            tile_n: 12,
            rows_per_warp: 4,
            subgroup_size: 32,
            code_word_schedule: CodeWordSchedule::FullSubblockPreload,
            access_mode: AccessMode::Default,
            row_layout: WarpRowLayout::Contiguous,
            tile_m: 1,
            logical_m: SymExpr::Const(1),
            segments: vec![],
        };
        mapping.validate([96, 1, 1]).unwrap();
        let last = (u32::MAX - 1) / mapping.tile_n;
        for warp in 0..3 {
            let columns = compute_multi_row_col_indices(
                &b, b.const_u32(last), b.const_u32(warp), b.const_u32(0), &mapping,
            );
            for (offset, column) in columns.into_iter().enumerate() {
                b.st_global_u32(output, b.const_u32(4 * expected.len() as u32), column);
                let wide = u64::from(last) * 12 + u64::from(warp) * 4 + offset as u64;
                expected.push(u32::try_from(wide).unwrap_or(u32::MAX));
            }
        }
        let mut mem = CpuExecMemory::new();
        mem.set_bytes(0, vec![0; 4 * expected.len()]);
        b.execute_active(&mut mem, &CpuExecParams::default(), 1).unwrap();
        for (index, want) in expected.into_iter().enumerate() {
            assert_eq!(mem.read_u32(0, index).unwrap(), want, "row {index}");
        }
    }

    /// `ms9cv2 #1`: `QuantizedInt8GroupFold` (`decode_quantized_tile_to_smem_s8`)
    /// must reject statically pitched quantized `b_tensor` views fail-closed
    /// while still accepting pitched dense `a_tensor` and pitched output views.
    #[test]
    fn ms9cv2_1_quantized_int8_group_fold_rejects_pitched_b_allows_pitched_a_and_out() {
        let mma = super::test_device::dense_atom(16, 8, 32, MatrixElem::S8, MatrixElem::S8, MatrixElem::S32);
        let f16_fmt = OperandFormat::from_registry_name("f16").unwrap();
        let q8_fmt = OperandFormat::from_registry_name("gguf_q8_0").unwrap();
        let caps = TargetCapabilities::from_backend(
            BackendTarget::Cuda {
                sm_arch: 80,
                has_nvfp4_mma: false,
                has_dp4a: true,
                has_bf16: true,
            },
            16,
        );
        let a_recipe = seismic_operand::ExecutableOperandRecipe::try_new(
            f16_fmt, OperandView::QuantizeActivationI8, None,
            seismic_operand::DecodePlacement::SharedTile, Some(mma.clone()),
            None, Vec::new(), false,
        ).unwrap();
        let b_recipe = derive_recipes(&q8_fmt, caps.clone())
            .into_iter()
            .find(|r| {
                r.mma().is_some_and(|m| {
                    m.m == mma.m && m.n == mma.n && m.k == mma.k && m.a == mma.a && m.b == mma.b && m.acc == mma.acc
                })
            })
            .unwrap();
        let recipes = vec![(TensorId(0), a_recipe), (TensorId(1), b_recipe)];

        let node = ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            mapping: ExecutionMapping::GpuSimt {
                cta_axes: [0, 1, 2],
                warp_axis: 0,
                lane_axis: 1,
            },
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![],
                recipes: recipes.clone(),
                tile_m: 16,
                tile_n: 16,
                tile_k: 32,
                stages: 1,
                use_cp_async: false,
                streaming_loads: false,
                smem_swizzle: None,
            },
            outputs: vec![ResultEdge {
                val: ValId(0),
                residency: ValueResidency::Global(TensorId(2)),
                consumers: vec![],
            }],
        };
        let graph = ScheduledGraph {
            nodes: vec![node.clone()],
        };
        let target = super::test_device::TestDeviceBuilder::cuda_sm86()
            .with_smem(99 * 1024, 99 * 1024)
            .with_matrix_atoms(vec![mma])
            .build();
        let pipeline = derive_tile_pipeline_spec(&graph, [64, 1, 1], &target, 1)
            .expect("derive QuantizedInt8GroupFold TilePipelineSpec");

        let make_ctx = |a_stride0: i64, b_stride0: i64, c_stride0: i64| {
            let mut ctx = LoweringContext::default();
            ctx.policy.precision = seismic_lang::precision::PrecisionContract::default_fidelity_margin();
            ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
            ctx.abi.tensor_ordinals.insert(TensorId(1), 1);
            ctx.abi.tensor_ordinals.insert(TensorId(2), 2);
            ctx.abi.tensor_dtypes.insert(TensorId(0), DType::F16);
            ctx.abi.tensor_dtypes.insert(TensorId(2), DType::F32);
            ctx.abi
                .tensor_extents
                .insert(TensorId(0), vec![SymExpr::Const(16), SymExpr::Const(32)]);
            ctx.abi
                .tensor_extents
                .insert(TensorId(1), vec![SymExpr::Const(16), SymExpr::Const(32)]);
            ctx.abi
                .tensor_extents
                .insert(TensorId(2), vec![SymExpr::Const(16), SymExpr::Const(16)]);
            ctx.abi.tensor_strides.insert(
                TensorId(0),
                vec![SymExpr::Const(a_stride0), SymExpr::Const(1)],
            );
            ctx.abi.tensor_strides.insert(
                TensorId(1),
                vec![SymExpr::Const(b_stride0), SymExpr::Const(1)],
            );
            ctx.abi.tensor_strides.insert(
                TensorId(2),
                vec![SymExpr::Const(c_stride0), SymExpr::Const(1)],
            );
            ctx
        };

        // 1. Pitched quantized B (`stride[0] = 64 != K = 32`) MUST fail closed!
        let ctx_pitched_b = make_ctx(32, 64, 16);
        let ptx_bad = PtxEmitter::new(PtxArch::Sm86, "pitched_b", ctx_pitched_b.direct_launch_abi());
        let env_bad = LowerEnv::with_block_dim_x(&ctx_pitched_b, Some(64));
        env_bad.state.borrow_mut().tile_pipeline = Some(pipeline.clone());
        let err = lower_contract(&ptx_bad, &node, 16, 16, 32, 1, false, false, &env_bad)
            .expect_err("ms9cv2 #1: pitched quantized B must fail closed");
        assert!(
            err.contains("contiguous unpitched strides for TensorId(1)"),
            "unexpected error for pitched quantized B: {err}"
        );

        // 2. Pitched dense A (`stride[0] = 64`) + pitched output (`stride[0] = 32`)
        //    with contiguous quantized B (`stride[0] = 32 == K`) MUST succeed!
        let ctx_pitched_a_out = make_ctx(64, 32, 32);
        let ptx_ok = PtxEmitter::new(
            PtxArch::Sm86,
            "pitched_a_out",
            ctx_pitched_a_out.direct_launch_abi(),
        );
        let env_ok = LowerEnv::with_block_dim_x(&ctx_pitched_a_out, Some(64));
        env_ok.state.borrow_mut().tile_pipeline = Some(pipeline);
        lower_contract(&ptx_ok, &node, 16, 16, 32, 1, false, false, &env_ok)
            .expect("ms9cv2 #1: pitched dense A + pitched output with contiguous quantized B must succeed");
    }

    /// `ms9cv2 #2`: `with_segmented_contract_dispatch` consumes structured
    /// `MultiRowWarpMapping::segments` verbatim instead of parsing an `Add`
    /// spine or inferring `N` from weight rows:
    /// 1. A non-segmented launch whose `logical_n` is `SymExpr::Add(a, b)`
    ///    must NOT trigger segment dispatch.
    /// 2. A segmented launch with `[5, Add(a, b)]` where sibling 0's weight has
    ///    8 rows (`[8, K]`) and output has 5 columns (`[M, 5]`) must give
    ///    sibling 0 exact `logical_n = 5` and sibling 1 exact `Add(a, b)`.
    #[test]
    fn ms9cv2_2_structured_segments_support_add_extent_and_narrow_output() {
        let mut ctx = LoweringContext::default();
        ctx.abi.param_words.insert(ValId(10), 0);
        ctx.abi.param_words.insert(ValId(11), 1);
        // Sibling 0: weight has 8 rows `[8, 32]`, output has 5 cols `[1, 5]`.
        ctx.abi
            .tensor_extents
            .insert(TensorId(1), vec![SymExpr::Const(8), SymExpr::Const(32)]);
        ctx.abi
            .tensor_extents
            .insert(TensorId(2), vec![SymExpr::Const(1), SymExpr::Const(5)]);

        let sum_ab = SymExpr::Add(
            Box::new(SymExpr::Param(ValId(10))),
            Box::new(SymExpr::Param(ValId(11))),
        );
        let dummy_node = ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            mapping: ExecutionMapping::GpuSimt {
                cta_axes: [0, 1, 2],
                warp_axis: 0,
                lane_axis: 1,
            },
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![],
                recipes: vec![],
                tile_m: 1,
                tile_n: 8,
                tile_k: 32,
                stages: 1,
                use_cp_async: false,
                streaming_loads: false,
                smem_swizzle: None,
            },
            outputs: vec![ResultEdge {
                val: ValId(0),
                residency: ValueResidency::Global(TensorId(2)),
                consumers: vec![],
            }],
        };

        // Case 1: Non-segmented with `logical_n = Add(a, b)` and `segments = []`.
        let ptx1 = PtxEmitter::new(PtxArch::Sm86, "non_seg_add", ctx.direct_launch_abi());
        let env1 = LowerEnv::with_block_dim_x(&ctx, Some(256));
        env1.state.borrow_mut().multi_row_warp_mapping = Some(MultiRowWarpMapping {
            logical_n: sum_ab.clone(),
            tile_n: 8,
            rows_per_warp: 1,
            subgroup_size: 32,
            code_word_schedule: CodeWordSchedule::FullSubblockPreload,
            access_mode: AccessMode::Default,
            row_layout: WarpRowLayout::Contiguous,
            tile_m: 1,
            logical_m: SymExpr::Const(1),
            segments: Vec::new(),
        });
        let mut observed_non_seg = None;
        with_segmented_contract_dispatch(&ptx1, &dummy_node, &env1, |_b| {
            observed_non_seg = env1
                .state
                .borrow()
                .multi_row_warp_mapping
                .as_ref()
                .map(|m| m.logical_n.clone());
            Ok(())
        })
        .expect("non-segmented Add(a, b) dispatch");
        assert_eq!(observed_non_seg, Some(sum_ab.clone()));
        assert_eq!(
            env1.state.borrow().segmented_contract_cursor,
            0,
            "non-segmented Add(a, b) must not advance segmented_contract_cursor"
        );

        // Case 2: Segmented `[5, Add(a, b)]` with sibling 0 weight=8 > output=5.
        let ptx2 = PtxEmitter::new(PtxArch::Sm86, "seg_narrow_and_add", ctx.direct_launch_abi());
        let env2 = LowerEnv::with_block_dim_x(&ctx, Some(256));
        let segs = vec![
            SegmentedContractSlice {
                logical_n: SymExpr::Const(5),
                cta_count: SymExpr::Const(1),
                cta_base: SymExpr::Const(0),
            },
            SegmentedContractSlice {
                logical_n: sum_ab.clone(),
                cta_count: SymExpr::CeilDiv(Box::new(sum_ab.clone()), Box::new(SymExpr::Const(8))),
                cta_base: SymExpr::Const(1),
            },
        ];
        env2.state.borrow_mut().multi_row_warp_mapping = Some(MultiRowWarpMapping {
            logical_n: SymExpr::Mul(
                Box::new(SymExpr::Add(
                    Box::new(SymExpr::Const(1)),
                    Box::new(segs[1].cta_count.clone()),
                )),
                Box::new(SymExpr::Const(8)),
            ),
            tile_n: 8,
            rows_per_warp: 1,
            subgroup_size: 32,
            code_word_schedule: CodeWordSchedule::FullSubblockPreload,
            access_mode: AccessMode::Default,
            row_layout: WarpRowLayout::Contiguous,
            tile_m: 1,
            logical_m: SymExpr::Const(1),
            segments: segs,
        });

        let mut seen_logical_ns = Vec::new();
        let mut seen_seg_bases_some = Vec::new();
        for _ in 0..2 {
            with_segmented_contract_dispatch(&ptx2, &dummy_node, &env2, |_b| {
                let m = env2.state.borrow();
                let mrw = m.multi_row_warp_mapping.as_ref().unwrap();
                seen_logical_ns.push(mrw.logical_n.clone());
                seen_seg_bases_some.push(m.segmented_contract_cta_base.is_some());
                assert!(
                    mrw.segments.is_empty(),
                    "inner body must see non-segmented view for current sibling"
                );
                Ok(())
            })
            .expect("segmented dispatch");
        }
        assert_eq!(
            seen_seg_bases_some,
            vec![false, true],
            "segment 0 (cta_base=0) leaves segmented_contract_cta_base None; segment 1 (cta_base=1) binds Some(seg_start)"
        );
        assert!(
            env2.segmented_contract_cta_base().is_none(),
            "segmented_contract_cta_base must be restored after segmented dispatch"
        );
        assert_eq!(
            seen_logical_ns,
            vec![SymExpr::Const(5), sum_ab],
            "ms9cv2 #2: sibling 0 must keep exact output width 5 (not weight 8) and sibling 1 must keep Add(a, b)"
        );
        // A 3rd sibling must fail closed because only 2 segments were scheduled.
        assert!(
            with_segmented_contract_dispatch(&ptx2, &dummy_node, &env2, |_| Ok(())).is_err(),
            "exhausted segments must fail closed"
        );
    }

    #[test]
    fn segmented_disjoint_affine_column_slice_cpu_numerical_parity() {
        use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};

        use seismic_schedule::{verify_artifact, StepNode};

        let src = r#"
fn concat_proj(
    x: &[2, 32] f32,
    w0: &[16, 32] f32,
    w1: &[8, 32] f32,
    w2: &[8, 32] f32,
    out: &mut [2, 32] f32,
) {
    par for r in 0..2 {
        par for c in 0..16 {
            let acc: f32 = contract for k in 0..32 { (x[r, k], w0[c, k]) };
            out[r, c] = f32(acc);
        }
        par for c in 0..8 {
            let acc: f32 = contract for k in 0..32 { (x[r, k], w1[c, k]) };
            out[r, 16 + c] = f32(acc);
        }
        par for c in 0..8 {
            let acc: f32 = contract for k in 0..32 { (x[r, k], w2[c, k]) };
            out[r, 24 + c] = f32(acc);
        }
    }
}
"#;
        let input = crate::contraction::lift(
            src, "concat_proj", Default::default(),
            seismic_lang::precision::PrecisionContract::default_fidelity_margin(),
        );
        let target = super::test_device::TestDeviceBuilder::cuda_sm120()
            .with_max_ctas_per_sm(16)
            .with_smem(99 * 1024, 99 * 1024)
            .with_subgroup_range(16, 16)
            .build();
        let opts = seismic_schedule::ScheduleProgramOptions::for_device(&target)
            .with_precision(input.precision.clone())
            .with_row_range(2..3);
        let composed = seismic_schedule::planning::compose_region_for_device_spec(
            &[seismic_schedule::planning::RegionEntryInput {
                entry_name: "concat_proj".into(),
                bindings_signature: "test".into(),
                program: input.clone(),
                port_bindings: Vec::new(),
                parallel_domain: Default::default(),
                resource_estimate: Default::default(),
            }],
            seismic_schedule::planning::RegionDispatchRegime::General,
            &target,
        )
        .expect("compose concat_proj");
        let graph = seismic_schedule::planning::build_plan_graph_from_composed_for_device_spec(
            &composed,
            &target,
            Some(2),
            Some(&opts),
            None,
            None,
        )
        .expect("plan graph concat_proj");
        let proposals = seismic_schedule::planning::propose_plan_graph_alternatives_for_device_spec(
            &graph,
            &composed.program,
            false,
            &target,
            opts.admit_quantized_act_i8,
            None,
        )
        .expect("propose concat_proj")
        .alternatives;
        let selected = proposals
            .into_iter()
            .find(|alt| {
                alt.launch_units.len() == 1
                    && matches!(
                        &alt.launch_units[0].payload,
                        seismic_schedule::planning::providers::TypedOpExecutionPayload::ContractMap(
                            seismic_schedule::planning::providers::ContractMapPayload::ContractMultiRowWarp {
                                realization,
                                ..
                            }
                        ) if realization.mrw_mapping.segments.len() == 3
                    )
            })
            .expect("concat_proj must propose a 1-launch 3-segment MRW candidate")
            .into_execution(0, vec![0]);
        let (art, lowered, _, _) = seismic_runtime::execution::compile::inspect_selected_region(
            "concat_proj", &composed, &selected, &target, &opts,
        )
        .expect("compile concat_proj");
        let prog = lowered.program;
        verify_artifact(&art).expect("verify concat_proj");
        let ks: Vec<_> = art
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        assert_eq!(ks.len(), 1, "expected 1 segmented launch, got {}", ks.len());
        let k = ks[0];
        let mrw = k
            .multi_row_warp_mapping()
            .expect("segmented concat_proj must attach MRW mapping");
        assert_eq!(mrw.segments.len(), 3, "expected 3 segments (16|8|8)");

        let mut ctx = LoweringContext::default().with_program(&prog);
        ctx.policy = ctx.policy.with_precision(input.precision.clone());
        ctx.abi.block_dim_x = Some(k.block()[0]);
        for (ti, decl) in prog.tensors.iter().enumerate() {
            ctx.abi.tensor_ordinals.insert(decl.id, ti);
            ctx.abi.tensor_dtypes.insert(decl.id, decl.view.decoded_dtype);
            ctx.abi.tensor_extents.insert(decl.id, decl.view.extents.clone());
            ctx.abi.tensor_strides.insert(decl.id, decl.view.strides.clone());
            ctx.abi.tensor_origin_aligned_16b.insert(decl.id);
        }

        let emitter = CpuSimdEmitter::new(CpuIsa::X86Avx512Vnni, "concat_proj_seg");
        lower_scheduled_kernel(&emitter, k, &ctx).expect("lower concat_proj_seg");

        let x_f32: Vec<f32> = (0..2 * 32).map(|i| ((i % 11) as f32 - 5.0) * 0.25).collect();
        let w0_f32: Vec<f32> = (0..16 * 32).map(|i| ((i % 7) as f32 - 3.0) * 0.2).collect();
        let w1_f32: Vec<f32> = (0..8 * 32).map(|i| ((i % 5) as f32 - 2.0) * 0.3).collect();
        let w2_f32: Vec<f32> = (0..8 * 32).map(|i| ((i % 9) as f32 - 4.0) * 0.15).collect();
        let to_bytes = |v: &[f32]| -> Vec<u8> {
            v.iter().flat_map(|f| f.to_le_bytes()).collect()
        };

        let mut mem = CpuExecMemory::new();
        mem.set_bytes(0, to_bytes(&x_f32));
        mem.set_bytes(1, to_bytes(&w0_f32));
        mem.set_bytes(2, to_bytes(&w1_f32));
        mem.set_bytes(3, to_bytes(&w2_f32));
        mem.set_bytes(4, vec![0u8; 2 * 32 * 4]);

        let (gx, gy) = match k.grid() {
            DispatchGrid::Direct([SymExpr::Const(x), SymExpr::Const(y), _]) => (*x as u32, *y as u32),
            other => panic!("unexpected direct grid: {other:?}"),
        };
        for cy in 0..gy {
            for cx in 0..gx {
                for tid_base in (0..k.block()[0]).step_by(16) {
                    emitter
                        .execute(
                            &mut mem,
                            &CpuExecParams {
                                ctaid: [cx, cy, 0],
                                tid_base,
                                ..Default::default()
                            },
                        )
                        .expect("exec concat_proj CTA");
                }
            }
        }

        let out_b = mem.bytes(4).unwrap();
        for r in 0..2usize {
            for c in 0..32usize {
                let idx = r * 32 + c;
                let got = f32::from_le_bytes(out_b[idx * 4..(idx + 1) * 4].try_into().unwrap());
                let (w_ref, local_c) = if c < 16 {
                    (&w0_f32, c)
                } else if c < 24 {
                    (&w1_f32, c - 16)
                } else {
                    (&w2_f32, c - 24)
                };
                let exp: f32 = (0..32)
                    .map(|kk| x_f32[r * 32 + kk] * w_ref[local_c * 32 + kk])
                    .sum();
                assert!(
                    (got - exp).abs() <= 1e-4,
                    "concat_proj[{r}, {c}] mismatch: got={got}, exp={exp}"
                );
            }
        }
    }

    #[test]
    fn cpu_selected_amx_keeps_mode_through_masked_projection() {
        use seismic_operand::recipe::{ExecutionModeEdge, ExecutionModeKind};
        let target = super::test_device::TestDeviceBuilder::cpu_avx512(4).build();
        let mut caps = target.capabilities().clone();
        caps.storage.storage_buffer_16bit = true;
        caps.execution_mode_edges.push(ExecutionModeEdge {
            kind: ExecutionModeKind::TileConfig, clobbers_vector_regs: false, cluster_shared_unit: false,
            enter_cost_ns: 0, exit_cost_ns: 0,
        });
        let mut atom = MatrixAtomSpec::new_dense(
            16, 16, 32, MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32, MatrixAtomScope::Thread,
            None, MatrixLayoutTransparency::ExplicitLaneMap,
        );
        atom.mode_edge_index = Some(0);
        caps.matrix_atoms.push(atom.clone());
        let enabled = seismic_operand::DeviceSpec::try_new(target.device_id().clone(), caps,
            target.limits().clone(), target.dialect_floor(), target.hierarchy().clone()).unwrap();
        check_cpu_projection(&target, None, None);
        check_cpu_projection(&enabled, Some(&atom), None);
    }

    #[test]
    #[ignore = "native AMX BF16 via mrig on a tile-enabled CPU"]
    fn opened_cpu_amx_executes_masked_projection() {
        let cpu = open_projection_cpu();
        let caps = cpu.device_spec().capabilities();
        let atom = caps.matrix_atoms.iter().find(|atom| {
            atom.amx_input(&caps.execution_mode_edges) == Some(MatrixElem::BF16)
        }).expect("the worker opening must have operational AMX BF16 permission");
        let setup = cpu.device_physics().get_samples(seismic_operand::PhysicalService::CpuTileSession).unwrap();
        assert!(setup.sample_count() > 1);
        eprintln!("opened AMX BF16 {atom:?}, setup/release {setup:?}");
        check_cpu_projection(cpu.device_spec(), Some(atom), Some(&seismic_runtime::memory::Charges::tally(&cpu)));
    }

    #[test]
    #[ignore = "native Arm CPU fallback via mrig"]
    fn opened_arm_cpu_executes_projection_without_tile_state() {
        let cpu = open_projection_cpu();
        assert!(matches!(cpu.device_spec().dialect_floor(), seismic_operand::DialectVersionFloor::CpuIsa {
            arch: seismic_operand::CpuArchKind::Aarch64, ..
        }));
        assert!(cpu.device_physics().get_samples(seismic_operand::PhysicalService::CpuTileSession).is_err());
        check_cpu_projection(cpu.device_spec(), None, Some(&seismic_runtime::memory::Charges::tally(&cpu)));
    }

    fn open_projection_cpu() -> std::sync::Arc<seismic_runtime::api::device::DeviceInner> {
        use seismic_lang::registry;
        let requested = registry::requested_test_backend();
        registry::record_test_asked(requested);
        assert_eq!(requested, Some(registry::BackendName::Cpu));
        let devices = seismic_runtime::devices::Devices::discover(&[]).unwrap();
        devices.open_backend(registry::BackendName::Cpu).unwrap()
    }

    fn check_cpu_projection(device: &seismic_operand::DeviceSpec, expected_atom: Option<&MatrixAtomSpec>, native: Option<&seismic_runtime::memory::Charges>) {
        use crate::cpu::{CpuExecMemory, CpuExecParams, CpuSimdEmitter};
        use seismic_schedule::{StepNode, verify_artifact};
        use seismic_schedule::planning::{
            RegionDispatchRegime, RegionEntryInput, build_plan_graph_from_composed_for_device_spec,
            compose_region_for_device_spec, propose_plan_graph_alternatives_for_device_spec,
            providers::{ContractMapPayload, TypedOpExecutionPayload},
        };

        let src = r#"
fn projected(x: &[17, 35] bf16, w: &[19, 35] bf16, y: &mut [17, 21] f32) {
    par for r in 0..17 {
        par for c in 0..19 {
            let acc: f32 = contract for k in 0..35 { (x[r,k], w[c,k]) };
            y[r, 1 + c] = acc;
        }
    }
}
"#;
        let precision = seismic_lang::precision::PrecisionContract::default_fidelity_margin();
        let input = crate::contraction::lift(src, "projected", Default::default(), precision.clone());
        let opts = seismic_schedule::ScheduleProgramOptions::for_device(device)
            .with_precision(precision.clone()).with_row_range(17..18);
        let composed = compose_region_for_device_spec(&[RegionEntryInput {
            entry_name: "projected".into(), bindings_signature: "test".into(), program: input,
            port_bindings: Vec::new(), parallel_domain: Default::default(), resource_estimate: Default::default(),
        }], RegionDispatchRegime::General, device).unwrap();
        let graph = build_plan_graph_from_composed_for_device_spec(
            &composed, device, Some(17), Some(&opts), None, None,
        ).unwrap();
        let proposals = propose_plan_graph_alternatives_for_device_spec(
            &graph, &composed.program, false, device, opts.admit_quantized_act_i8, None,
        ).unwrap().alternatives;
        let is_tile = |proposal: &seismic_schedule::planning::RegionAlternative| {
            proposal.launch_units.iter().any(|unit| matches!(&unit.payload,
                TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractTensorCoreMma { .. })))
        };
        assert!(proposals.iter().any(|proposal| !is_tile(proposal)), "missing fallback");
        assert_eq!(proposals.iter().any(is_tile), expected_atom.is_some());
        let selected = proposals.into_iter().find(|proposal| is_tile(proposal) == expected_atom.is_some())
            .unwrap().into_execution(0, vec![0]);
        let (art, lowered, _, _) = seismic_runtime::execution::compile::inspect_selected_region(
            "projected", &composed, &selected, device, &opts,
        ).unwrap();
        verify_artifact(&art).unwrap();
        let kernel = art.step_graph().nodes().iter().find_map(|node| match node {
            StepNode::Kernel(kernel) => Some(kernel), _ => None,
        }).unwrap();
        assert_eq!(kernel.tile_pipeline().map(|pipeline| &pipeline.mma), expected_atom);
        let grid = match kernel.grid() {
            seismic_schedule::DispatchGrid::Direct(dims) => dims.each_ref().map(|dim| match dim.simplify() {
                SymExpr::Const(value) => u32::try_from(value).unwrap(),
                other => panic!("expected static projection grid: {other:?}"),
            }),
            other => panic!("expected direct projection grid: {other:?}"),
        };
        let prog = lowered.program;
        let mut ctx = LoweringContext::default().with_program(&prog);
        ctx.policy = ctx.policy.with_precision(precision.clone());
        for (ti, decl) in prog.tensors.iter().enumerate() {
            ctx.abi.tensor_ordinals.insert(decl.id, ti);
            ctx.abi.tensor_dtypes.insert(decl.id, decl.view.decoded_dtype);
            ctx.abi.tensor_extents.insert(decl.id, decl.view.extents.clone());
            ctx.abi.tensor_strides.insert(decl.id, decl.view.strides.clone());
        }
        ctx.abi.block_dim_x = Some(kernel.block()[0]);
        let emitter = CpuSimdEmitter::from_device_spec(device, "projected").unwrap();
        lower_scheduled_kernel(&emitter, kernel, &ctx).unwrap();
        let source = emitter.try_finish_c_source().unwrap();
        if expected_atom.is_some() {
            assert_eq!(grid, [2, 2, 1]);
            assert_eq!(source.matches("_tile_loadconfig(").count(), 1);
            assert_eq!(source.matches("_tile_release()").count(), 1);
            let config = source.find("_tile_loadconfig(").unwrap();
            let issue = source.find("_tile_dpbf16ps(").unwrap();
            let release = source.find("_tile_release()").unwrap();
            assert!(config < issue && issue < release);
        } else {
            assert!(!source.contains("_tile_loadconfig("));
            assert!(!source.contains("_tile_release()"));
            assert!(!source.contains("_tile_dpbf16ps("));
        }
        let mut mem = CpuExecMemory::new();
        // Whole BF16 integers with distinct reduction coordinates expose
        // transposition, stale panels and masked-tail contamination exactly.
        let value = |row: usize, k: usize, period: usize| (1 + row * (1 + k % period)) as f32;
        let values = |rows: usize, period| (0..rows * 35).flat_map(|i| {
            ((value(i / 35, i % 35, period).to_bits() >> 16) as u16).to_le_bytes()
        }).collect();
        mem.set_bytes(0, values(17, 5));
        mem.set_bytes(1, values(19, 7));
        mem.set_bytes(2, (-1f32).to_le_bytes().repeat(17 * 21));
        if let Some(charges) = native {
            use seismic_lang::{registry::dense, types::DType};
            use seismic_runtime::api::tensor::TensorInner;
            let executable = emitter.compile_native().unwrap();
            let buffers = [(DType::BF16, [17, 35]), (DType::BF16, [19, 35]), (DType::F32, [17, 21])]
                .into_iter().enumerate().map(|(index, (dtype, shape))| {
                    let tensor = TensorInner::shared(charges, dense(dtype), &shape).unwrap();
                    tensor.write_from_host(mem.bytes(index).unwrap()).unwrap();
                    tensor
                }).collect::<Vec<_>>();
            let addresses = buffers.iter().map(|buf| buf.host_address().unwrap().as_ptr() as u64)
                .collect::<Vec<_>>();
            // SAFETY: these disjoint mapped buffers match the static ABI
            // above. They stay live for the synchronous grid.
            unsafe { executable.call_grid(&addresses, &[], grid, kernel.block()[0]) };
            mem.set_bytes(2, buffers[2].read_to_host().unwrap());
        } else {
            assert_eq!(grid[2], 1);
            for y in 0..grid[1] {
                for x in 0..grid[0] {
                    emitter.execute_active(
                        &mut mem,
                        &CpuExecParams { ctaid: [x, y, 0], ..Default::default() },
                        kernel.block()[0] as usize,
                    ).unwrap();
                }
            }
        }
        for (i, bytes) in mem.bytes(2).unwrap().chunks_exact(4).enumerate() {
            let c = i % 21;
            let expected = if c == 0 || c == 20 {
                -1.
            } else {
                (0..35).map(|k| value(i / 21, k, 5) * value(c - 1, k, 7)).sum()
            };
            assert_eq!(f32::from_le_bytes(bytes.try_into().unwrap()), expected, "element {i}");
        }
    }

    fn column_slice_mma_target() -> seismic_operand::DeviceSpec {
        // The CPU interpreter executes the GPU schedule, with one native
        // packet per simulated subgroup.
        let lanes = crate::cpu::CpuIsa::ArmSme2.native_simd_lanes();
        let atom = MatrixAtomSpec::new_dense(
            16, 16, 16, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32,
            MatrixAtomScope::Subgroup, Some(lanes), MatrixLayoutTransparency::OpaqueCooperative,
        );
        let mut target = super::test_device::TestDeviceBuilder::vulkan_rdna3()
            .with_num_sms(16)
            .with_max_threads(lanes)
            .with_shared_u16(true)
            .with_subgroup_range(lanes, lanes)
            .with_matrix_atoms(vec![atom]);
        // The cooperative loads unpack 16-bit words into half operands.
        // Storage permission alone does not authorize either shader type.
        target.storage.shader_int16 = true;
        target.storage.shader_float16 = true;
        target.build()
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum SliceStore {
        Mma,
        OrderedMma,
        MultiRowWarp,
        Segmented,
    }

    // Each proposal must survive scheduling and emission independently
    // of its price relative to the others.
    fn inspect_column_slices(
        output: DType,
        store: SliceStore,
        second_base: u32,
    ) -> Option<seismic_runtime::execution::compile::InspectedRegion> {
        use seismic_schedule::planning::{
            RegionDispatchRegime, RegionEntryInput, build_plan_graph_from_composed_for_device_spec,
            compose_region_for_device_spec, propose_plan_graph_alternatives_for_device_spec,
            providers::{ContractMapPayload, TypedOpExecutionPayload},
        };

        let src = r#"
fn mma_col_slice_parity<Y: Float>(
    x: &[64, 64] f16,
    w0: &[20, 64] f16,
    w1: &[12, 64] f16,
    out: &mut [64, 40] Y,
) {
    par for r in 0..64 {
        par for c in 0..20 {
            let acc: f32 = contract for k in 0..64 { (x[r, k], w0[c, k]) };
            out[r, c] = Y(acc);
        }
        par for c in 0..12 {
            let acc: f32 = contract for k in 0..64 { (x[r, k], w1[c, k]) };
            out[r, 20 + c] = Y(acc);
        }
    }
}
"#;
        let src = src.replace("20 + c", &format!("{second_base} + c"));
        let src = if store == SliceStore::OrderedMma {
            src.replace("out[r, c] = Y(acc);", r#"
                for t in 0..2 {
                    if t == 0 {
                        out[r, c] = Y(acc + 1.0);
                    } else {
                        out[r, c] = Y(acc + 2.0);
                    }
                }
            "#)
        } else { src };
        let name = "mma_col_slice_parity";
        let mut bindings = seismic_lang::program::StagedBindings::default();
        bindings.reprs.insert("Y".into(), seismic_lang::registry::dense(output));
        let precision = seismic_lang::precision::PrecisionContract::default_fidelity_margin();
        let input = crate::contraction::lift(&src, name, bindings, precision.clone());
        let target = column_slice_mma_target();
        let opts = seismic_schedule::ScheduleProgramOptions::for_device(&target)
            .with_precision(precision)
            .with_row_range(64..65);
        let composed = compose_region_for_device_spec(
            &[RegionEntryInput {
                entry_name: name.into(),
                bindings_signature: format!("{output:?}"),
                program: input,
                port_bindings: Vec::new(),
                parallel_domain: Default::default(),
                resource_estimate: Default::default(),
            }],
            RegionDispatchRegime::General,
            &target,
        ).expect("compose sliced projections");
        let graph = build_plan_graph_from_composed_for_device_spec(
            &composed, &target, Some(64), Some(&opts), None, None,
        ).expect("plan sliced projections");
        let launches = if store == SliceStore::Segmented { 1 } else { 2 };
        let proposal = propose_plan_graph_alternatives_for_device_spec(
            &graph, &composed.program, false, &target, opts.admit_quantized_act_i8, None,
        ).expect("schedule sliced projections").alternatives.into_iter()
            .find(|alt| alt.launch_units.len() == launches && alt.launch_units.iter().all(|unit| {
                let TypedOpExecutionPayload::ContractMap(payload) = &unit.payload else {
                    return false;
                };
                match (store, payload) {
                    (SliceStore::Mma | SliceStore::OrderedMma, ContractMapPayload::ContractTensorCoreMma { .. }) => true,
                    (SliceStore::MultiRowWarp, ContractMapPayload::ContractMultiRowWarp {
                        realization, ..
                    }) => realization.split.is_none() && realization.mrw_mapping.segments.is_empty(),
                    (SliceStore::Segmented, ContractMapPayload::ContractMultiRowWarp {
                        realization, ..
                    }) => realization.split.is_none() && realization.mrw_mapping.segments.len() == 2,
                    _ => false,
                }
            }))?;
        Some(seismic_runtime::execution::compile::inspect_selected_region(
            name, &composed, &proposal.into_execution(0, vec![0]), &target, &opts,
        ).expect("realize and emit sliced projections"))
    }

    fn check_column_sliced_store(output: DType, store: SliceStore) {
        use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
        use seismic_lang::narrow_float::{bf16_round, f16_bits, f16_to_f32};
        use seismic_schedule::{StepNode, verify_artifact};

        let (art, lowered, _, _) = inspect_column_slices(output, store, 20)
            .unwrap_or_else(|| panic!("missing {store:?} projection proposal"));
        verify_artifact(&art).expect("verify sliced projections");
        let prog = lowered.program;
        let kernels: Vec<_> = art.step_graph().nodes().iter().filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        }).collect();
        assert_eq!(kernels.len(), if store == SliceStore::Segmented { 1 } else { 2 });
        let mut ctx = LoweringContext::default().with_program(&prog);
        ctx.policy = ctx.policy.with_precision(seismic_lang::precision::PrecisionContract::default_fidelity_margin());
        for (ti, decl) in prog.tensors.iter().enumerate() {
            ctx.abi.tensor_ordinals.insert(decl.id, ti);
            ctx.abi.tensor_dtypes.insert(decl.id, decl.view.decoded_dtype);
            ctx.abi.tensor_extents.insert(decl.id, decl.view.extents.clone());
            ctx.abi.tensor_strides.insert(decl.id, decl.view.strides.clone());
            ctx.abi.tensor_origin_aligned_16b.insert(decl.id);
        }

        // Exact multiples of 1/4 make every partial sum exact in F32.
        let values = |rows: usize, period: usize| -> Vec<u16> {
            (0..rows * 64).map(|i| f16_bits(((i % period) as f32 - (period / 2) as f32) * 0.25)).collect()
        };
        let x = values(64, 13);
        let weights = [values(20, 7), values(12, 5)];
        let mut mem = CpuExecMemory::new();
        for (i, v) in [&x, &weights[0], &weights[1]].into_iter().enumerate() {
            mem.set_bytes(i, v.iter().flat_map(|h| h.to_le_bytes()).collect());
        }
        let encode = |v: f32| match output {
            DType::F32 => v.to_le_bytes().to_vec(),
            DType::BF16 => bf16_round(v).to_le_bytes()[2..].to_vec(),
            _ => unreachable!(),
        };
        let sentinel = encode(999.0);
        mem.set_bytes(3, sentinel.repeat(64 * 40));
        for (i, k) in kernels.iter().enumerate() {
            match store {
                SliceStore::Mma | SliceStore::OrderedMma => assert!(k.tile_pipeline().is_some(), "launch {i} lost its MMA pipeline"),
                SliceStore::MultiRowWarp => assert!(k.multi_row_warp_mapping().is_some() && k.split_reduce().is_none()),
                SliceStore::Segmented => assert_eq!(k.multi_row_warp_mapping().unwrap().segments.len(), 2),
            }
            assert_eq!(k.graph().nodes.len(), if store == SliceStore::Segmented { 2 } else { 1 });
            for (j, node) in k.graph().nodes.iter().enumerate() {
                let body = node.contraction_map().unwrap().output_body.as_ref().unwrap();
                let expected_base = (!(store == SliceStore::OrderedMma && i == 0)).then(|| [0, 20][i + j]);
                assert_eq!(body.direct_column_base(prog.tensors[3].id), expected_base);
            }
            ctx.abi.block_dim_x = Some(k.block()[0]);
            let emitter = CpuSimdEmitter::new(CpuIsa::ArmSme2, &format!("slice_k{i}"));
            lower_scheduled_kernel(&emitter, k, &ctx).expect("lower sliced contraction");
            let DispatchGrid::Direct([SymExpr::Const(gx), SymExpr::Const(gy), SymExpr::Const(1)]) = k.grid()
            else { panic!("expected a direct XY grid, got {:?}", k.grid()) };
            assert_eq!(k.block()[0], CpuIsa::ArmSme2.native_simd_lanes());
            for cy in 0..*gy as u32 {
                for cx in 0..*gx as u32 {
                    emitter.execute(&mut mem, &CpuExecParams {
                        ctaid: [cx, cy, 0],
                        ..Default::default()
                    }).expect("execute sliced contraction");
                }
            }
        }

        // The two logical widths are both non-tile multiples. Compare every
        // output bit including the unused tail of every physical row.
        let out = mem.bytes(3).unwrap();
        let mut nonzero = [false; 2];
        for r in 0..64 {
            for c in 0..40 {
                let offset = (r * 40 + c) * sentinel.len();
                let got = &out[offset..offset + sentinel.len()];
                if c >= 32 {
                    assert_eq!(got, sentinel, "sentinel overwritten at [{r}, {c}]");
                    continue;
                }
                let slice = usize::from(c >= 20);
                let local = c - [0, 20][slice];
                let expected: f32 = (0..64).map(|k| {
                    f16_to_f32(x[r * 64 + k]) * f16_to_f32(weights[slice][local * 64 + k])
                }).sum();
                let expected = if store == SliceStore::OrderedMma && slice == 0 {
                    expected + 2.0
                } else { expected };
                nonzero[slice] |= expected != 0.0;
                assert_eq!(got, encode(expected), "{output:?} mismatch at [{r}, {c}], expected {expected}");
            }
        }
        assert_eq!(nonzero, [true, true], "both slices need discriminating data");
    }

    #[test]
    fn selected_contraction_emits_ordered_mma_output() {
        check_column_sliced_store(DType::F32, SliceStore::OrderedMma);
    }

    #[test]
    fn column_sliced_mma_store_cpu_numerical_parity() {
        check_column_sliced_store(DType::F32, SliceStore::Mma);
        check_column_sliced_store(DType::F32, SliceStore::MultiRowWarp);
    }

    #[test]
    fn column_sliced_mma_store_bf16_cpu_numerical_parity() {
        check_column_sliced_store(DType::BF16, SliceStore::Mma);
        check_column_sliced_store(DType::BF16, SliceStore::MultiRowWarp);
    }

    #[test]
    fn segmented_column_slices_preserve_physical_tail_and_reject_overlap() {
        // A one-column overlap requires the original WAW order. Both independent
        // projections remain feasible, but no segmented launch may own them.
        assert!(inspect_column_slices(DType::F32, SliceStore::Segmented, 19).is_none());
        assert!(inspect_column_slices(DType::F32, SliceStore::MultiRowWarp, 19).is_some());
        check_column_sliced_store(DType::F32, SliceStore::Segmented);
        check_column_sliced_store(DType::BF16, SliceStore::Segmented);
    }

    #[test]
    fn column_sliced_mma_store_requires_proven_unit_stride_and_bounds() {
        use seismic_loop_ir::compute::Statement;

        for (index, admits_store) in [
            ("c + 28", true),
            ("29 + c", false),
            ("c + offset", false),
            ("2 * c", false),
        ] {
            let source = format!(r#"
fn projection(x: &[4, 8] f16, w: &[12, 8] f16, out: &mut [4, 40] f32, offset: i32) {{
    par for (r, c) in (0..4, 0..12) {{
        let sum: f32 = contract for k in 0..8 {{ (x[r, k], w[c, k]) }};
        out[r, {index}] = sum;
    }}
}}
"#);
            let program = crate::contraction::lift(
                &source, "projection", Default::default(),
                seismic_lang::precision::PrecisionContract::default_fidelity_margin(),
            );
            let Statement::ParFor { body, .. } = &program.body.stmts[0].1 else { panic!() };
            let Statement::Contract(spec) = &body.stmts[0].1 else { panic!() };
            assert_eq!(spec.epilogue.is_some(), admits_store, "column {index}");
            assert_eq!(body.stmts.iter().any(|(_, stmt)| matches!(stmt, Statement::Store { .. })),
                !admits_store, "nonabsorbed column {index} must retain its store");
        }
    }
}

/// Resolve the live `N` tail-guard bound for a tiled resident contraction.
///
/// Consumes `mapping.logical_n` (emitting a tail guard whenever `N` is symbolic
/// or not a multiple of `tile_rows_divisor`, and failing closed if `logical_n`
/// cannot be evaluated) before falling back to `env.ctx.abi.n_extent` / `resolve_contract_n_lim`.
pub(super) fn resolve_resident_n_guard_lim<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    w_tensor: TensorId,
    tile_rows_divisor: u32,
    mapping: Option<&MultiRowWarpMapping>,
    env: &LowerEnv<'_, B>,
) -> Result<Option<B::U32>, String> {
    if tile_rows_divisor <= 1 {
        return Ok(None);
    }
    if let Some(mapping) = mapping {
        if let SymExpr::Const(n_const) = mapping.logical_n {
            let n_u32 = u32::try_from(n_const)
                .map_err(|_| format!("multi-row logical_n {n_const} overflows u32"))?;
            return Ok((n_u32 % tile_rows_divisor != 0).then(|| b.const_u32(n_u32)));
        }
        if sym_expr_in_scope(&mapping.logical_n, env) {
            return Ok(Some(eval_sym_expr_u32(b, &mapping.logical_n, env)?));
        }
        if let Some(n_ext) = env.ctx.abi.n_extent {
            return Ok((n_ext % tile_rows_divisor != 0).then(|| b.const_u32(n_ext)));
        }
        return Err(format!(
            "multi-row resident contraction cannot evaluate logical_n {:?} for tail bounds",
            mapping.logical_n
        ));
    }
    if let Some(n_ext) = env.ctx.abi.n_extent {
        return Ok((n_ext % tile_rows_divisor != 0).then(|| b.const_u32(n_ext)));
    }
    resolve_contract_n_lim(b, node, w_tensor, env)
}

/// Guard an output store by `col_idx < n_lim` when `n_guard_lim` is `Some`;
/// emit an unconditional store when exact divisibility is proven (`None`).
/// Applies `ctaid_y * out_row_stride` when `out_row_stride` is `Some` so
/// multi-batch (`M > 1`) contractions write to row `ctaid_y` instead of `Y[0, :]`.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_row_output_guarded<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    val: B::F32,
    col_idx: B::U32,
    n_guard_lim: Option<B::U32>,
    out_row_stride: Option<B::U32>,
    row_coord_override: Option<B::U32>,
    out_dest: Option<&ContractOutputDest<B>>,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let row_coord = row_coord_override
        .or_else(|| env.contract_row_coord())
        .unwrap_or_else(|| b.ctaid_y());
    let out_idx64 = if let Some(dest) = out_dest.filter(|d| {
        d.row_base.is_some()
            || d.col_base.is_some()
            || d.batch_elem_off.is_some()
            || d.col_stride.is_some()
    }) {
        dest.elem_index_u64(b, row_coord, col_idx)
    } else {
        let out_idx = match out_row_stride {
            Some(_) => contract_output_index(b, row_coord, col_idx, out_row_stride),
            None => col_idx,
        };
        SimtVal64::U32(out_idx)
    };
    if let Some(n_lim) = n_guard_lim {
        let in_bounds = b.cmp_u32(SimtCmp::Lt, col_idx, n_lim);
        return b.if_else(
            in_bounds,
            |b| emit_scalar_outputs(b, node, val, out_idx64, env),
            |_| Ok(()),
        );
    }
    emit_scalar_outputs(b, node, val, out_idx64, env)
}

/// Resolve the selected K domain. Split launches carry their own exact
/// partition bounds. Unsplit maps count ordinals in logical K.
pub(super) fn resolve_contract_k_domain<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    w_tensor: TensorId,
    x_tensor: TensorId,
    env: &LowerEnv<'_, B>,
) -> Result<(B::U32, B::U32, SymExpr, B::U32), String> {
    if env.split_reduce().is_some() {
        // Either launch carries its reduction in preorder. Reading the
        // designated root preserves the chosen slice, including a ragged
        // last partition. K*p can exceed u32 even when each bound fits.
        let ScheduledNodeKind::Contract { stmts, .. } = &node.kind else {
            return Err("split contraction requires its reduction handle".into());
        };
        let Some(Stmt::For { start, end, step, .. }) =
            stmts.first().and_then(|id| env.ctx.index.source_stmts().get(id))
        else {
            return Err("missing selected split contraction domain".into());
        };
        return Ok((
            b.cvt_u64_to_u32(eval_sym_expr_u64(b, start, env)?),
            b.cvt_u64_to_u32(eval_sym_expr_u64(b, end, env)?),
            step.clone(),
            eval_sym_expr_u32(b, step, env)?,
        ));
    }
    if let Some(map) = node.contraction_map() {
        let start = eval_sym_expr_u32(b, &map.k_start, env)?;
        let step = eval_sym_expr_u32(b, &map.k_step, env)?;
        let (trips, _) = resolve_contract_k_lim(b, node, w_tensor, x_tensor, env)?;
        let end = match (&map.k_start, &map.k_step) {
            (SymExpr::Const(0), SymExpr::Const(1)) => trips,
            _ => b.add_u32(start, b.mul_u32(trips, step)),
        };
        return Ok((start, end, map.k_step.clone(), step));
    }
    if let ScheduledNodeKind::Contract { stmts, .. } = &node.kind {
        for sid in stmts {
            if let Some(Stmt::For {
                start, end, step, ..
            }) = env.ctx.index.source_stmts().get(sid)
            {
                let norm_start = start.simplify();
                let norm_end = end.simplify();
                let norm_step = step.simplify();
                if sym_expr_in_scope(&norm_start, env)
                    && sym_expr_in_scope(&norm_end, env)
                    && sym_expr_in_scope(&norm_step, env)
                {
                    let start_u = eval_sym_expr_u32(b, &norm_start, env)?;
                    let end_u = eval_sym_expr_u32(b, &norm_end, env)?;
                    let step_u = eval_sym_expr_u32(b, &norm_step, env)?;
                    return Ok((start_u, end_u, norm_step, step_u));
                }
            }
        }
    }
    let (k_lim, _) = resolve_contract_k_lim(b, node, w_tensor, x_tensor, env)?;
    Ok((b.const_u32(0), k_lim, SymExpr::Const(1), b.const_u32(1)))
}

/// Resolve a tensor's static physical innermost (`K`) extent from `tensor_extents`.
/// Returns `None` if `tensor_extents` has no entry for `tensor`, `Some(Ok(k))` for a
/// static non-negative `u32` extent, and `Some(Err(()))` for a dynamic/non-u32 extent.
pub(super) fn resolve_static_tensor_physical_k<B: SimtBuilder>(
    tensor: TensorId,
    env: &LowerEnv<'_, B>,
) -> Option<Result<u32, ()>> {
    let ext = env.ctx.abi.tensor_extents.get(&tensor)?.last()?;
    match ext.simplify() {
        SymExpr::Const(v) if v >= 0 => Some(u32::try_from(v).map_err(|_| ())),
        _ => Some(Err(())),
    }
}

/// Packed fast paths address zero-based unit-step blocks.
pub(super) fn contract_has_nonstandard_k_domain<B: SimtBuilder>(
    node: &ScheduledNode,
    env: &LowerEnv<'_, B>,
) -> bool {
    if let Some(map) = node.contraction_map() {
        return map.k_start.simplify() != SymExpr::Const(0) || map.k_step.simplify() != SymExpr::Const(1);
    }
    if let ScheduledNodeKind::Contract { stmts, .. } = &node.kind {
        for sid in stmts {
            if let Some(Stmt::For { start, step, .. }) = env.ctx.index.source_stmts().get(sid) {
                if start.simplify() != SymExpr::Const(0) || step.simplify() != SymExpr::Const(1) {
                    return true;
                }
            }
        }
    }
    false
}

/// Logical trip count. The physical row can contain additional groups or padding.
pub(super) fn resolve_contract_k_lim<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    w_tensor: TensorId,
    x_tensor: TensorId,
    env: &LowerEnv<'_, B>,
) -> Result<(B::U32, Option<u32>), String> {
    if let Some(map) = node.contraction_map() {
        let k = resolve_static_k_extent(node, x_tensor, w_tensor, env);
        let runtime = match k {
            Some(n) => b.const_u32(n),
            None => eval_sym_expr_u32(b, &map.logical_k, env)?,
        };
        return Ok((runtime, k));
    }
    if let ScheduledNodeKind::Contract { stmts, .. } = &node.kind {
        for sid in stmts {
            if let Some(Stmt::For {
                start, end, step, ..
            }) = env.ctx.index.source_stmts().get(sid)
            {
                let norm_start = start.simplify();
                let norm_end = end.simplify();
                let norm_step = step.simplify();
                let domain_ext = if norm_start == SymExpr::Const(0) && norm_step == SymExpr::Const(1)
                {
                    norm_end
                } else {
                    let span = if norm_start == SymExpr::Const(0) {
                        norm_end
                    } else {
                        SymExpr::Sub(Box::new(norm_end), Box::new(norm_start)).simplify()
                    };
                    if norm_step == SymExpr::Const(1) {
                        span
                    } else {
                        SymExpr::CeilDiv(Box::new(span), Box::new(norm_step)).simplify()
                    }
                };
                if sym_expr_in_scope(&domain_ext, env) {
                    if let SymExpr::Const(v) = domain_ext {
                        let k = u32::try_from(v)
                            .map_err(|_| format!("K extent {v} overflows u32"))?;
                        return Ok((b.const_u32(k), Some(k)));
                    }
                    return Ok((eval_sym_expr_u32(b, &domain_ext, env)?, None));
                }
            }
        }
    }
    if let Some(ext) = env
        .ctx
        .abi.tensor_extents
        .get(&w_tensor)
        .and_then(|e| e.last())
        .filter(|e| sym_expr_in_scope(e, env))
    {
        if let SymExpr::Const(v) = ext {
            let k = u32::try_from(*v).map_err(|_| format!("K extent {v} overflows u32"))?;
            return Ok((b.const_u32(k), Some(k)));
        }
        return Ok((eval_sym_expr_u32(b, ext, env)?, None));
    }
    if let Some(ext) = env
        .ctx
        .abi.tensor_extents
        .get(&x_tensor)
        .and_then(|e| e.last())
        .filter(|e| sym_expr_in_scope(e, env))
    {
        if let SymExpr::Const(v) = ext {
            let k = u32::try_from(*v).map_err(|_| format!("K extent {v} overflows u32"))?;
            return Ok((b.const_u32(k), Some(k)));
        }
        return Ok((eval_sym_expr_u32(b, ext, env)?, None));
    }
    if let Some(k) = env.ctx.abi.k_extent {
        return Ok((b.const_u32(k), Some(k)));
    }
    for tensor in [w_tensor, x_tensor] {
        if let Some((_, &w)) = env
            .ctx
            .abi.extent_params
            .iter()
            .filter(|((t, _), _)| *t == tensor)
            .max_by_key(|((_, axis), _)| *axis)
        {
            return Ok((b.load_param_u32(w), None));
        }
    }
    Err(format!(
        "cannot resolve contraction K extent for w={w_tensor:?} x={x_tensor:?}: missing from source loop bounds, tensor_extents, k_extent, and extent_params"
    ))
}

/// Logical output width, which may cover only a slice of a physical row.
pub(super) fn resolve_contract_n_lim<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    w_tensor: TensorId,
    env: &LowerEnv<'_, B>,
) -> Result<Option<B::U32>, String> {
    if let Some(map) = node.contraction_map() {
        return eval_sym_expr_u32(b, &map.logical_n, env).map(Some);
    }
    if let Some(n) = env.ctx.abi.n_extent {
        return Ok(Some(b.const_u32(n)));
    }
    if let Some(exts) = env.ctx.abi.tensor_extents.get(&w_tensor) {
        if exts.len() >= 2 {
            let n_axis = node.contraction_map().and_then(|map| map.b_physical_n_axis)
                .unwrap_or(exts.len() - 2);
            let n_ext = &exts[n_axis];
            if sym_expr_in_scope(n_ext, env) {
                return Ok(Some(eval_sym_expr_u32(b, n_ext, env)?));
            }
        }
    }
    for edge in &node.outputs {
        if let ValueResidency::Global(out_t) = edge.residency {
            if let Some(ext) = env
                .ctx
                .abi.tensor_extents
                .get(&out_t)
                .and_then(|e| e.last())
                .filter(|e| sym_expr_in_scope(e, env))
            {
                return Ok(Some(eval_sym_expr_u32(b, ext, env)?));
            }
        }
    }
    if let Some(max_axis) = env
        .ctx
        .abi.extent_params
        .keys()
        .filter(|(t, _)| *t == w_tensor)
        .map(|(_, axis)| *axis)
        .max()
    {
        if max_axis >= 1 {
            if let Some(&w) = env.ctx.abi.extent_params.get(&(w_tensor, max_axis - 1)) {
                return Ok(Some(b.load_param_u32(w)));
            }
        }
    }
    Ok(None)
}

/// True iff `expr` (transitively following `Let`/`Load`/`DivRem` in `ctx.index.val_defs()`)
/// depends only on `allowed_axis` and invocation-invariant values.
fn is_pure_expr_batch_axis_only(
    expr: &PureExpr,
    allowed_axis: AxisId,
    ctx: &LoweringContext,
) -> bool {
    fn walk(
        expr: &PureExpr,
        allowed_axis: AxisId,
        ctx: &LoweringContext,
        depth: usize,
    ) -> bool {
        if depth >= 32 {
            return false;
        }
        match expr {
            PureExpr::Const(_) | PureExpr::Extent { .. } => true,
            PureExpr::Axis(ax) => *ax == allowed_axis,
            PureExpr::Val(v) => match find_val_def_stmt(*v, ctx) {
                None => true,
                Some(Stmt::Let { expr, .. }) => walk(expr, allowed_axis, ctx, depth + 1),
                Some(Stmt::Load { indices, .. }) => indices
                    .iter()
                    .all(|idx| walk(idx, allowed_axis, ctx, depth + 1)),
                Some(Stmt::DivRem { lhs, rhs, .. }) => {
                    walk(lhs, allowed_axis, ctx, depth + 1)
                        && walk(rhs, allowed_axis, ctx, depth + 1)
                }
                Some(_) => false,
            },
            PureExpr::Unary { arg, .. }
            | PureExpr::Cast { arg, .. }
            | PureExpr::RoundTo { arg, .. } => walk(arg, allowed_axis, ctx, depth + 1),
            PureExpr::Binary { lhs, rhs, .. } => {
                walk(lhs, allowed_axis, ctx, depth + 1)
                    && walk(rhs, allowed_axis, ctx, depth + 1)
            }
            PureExpr::Fma { a, b, c, .. }
            | PureExpr::Select {
                cond: a,
                then_val: b,
                else_val: c,
                ..
            } => {
                walk(a, allowed_axis, ctx, depth + 1)
                    && walk(b, allowed_axis, ctx, depth + 1)
                    && walk(c, allowed_axis, ctx, depth + 1)
            }
            _ => false,
        }
    }
    walk(expr, allowed_axis, ctx, 0)
}

fn bound_batch_coordinate<B: SimtBuilder>(b: &B, axis: AxisId, env: &LowerEnv<'_, B>) -> SimtVal64<B> {
    // With split K, the physical Z ordinal contains both group and
    // partition. Only the logical axis has the actual group coordinate.
    if env.split_reduce().is_some() {
        return SimtVal64::U32(
            env.get_axis(axis)
                .expect("split-K group axis bound at contract entry"),
        );
    }
    if let Some(z) = env.cta_grid_strided_ordinal(GpuAxisDim::Z) {
        SimtVal64::U64(z)
    } else {
        SimtVal64::U32(env.get_axis(axis).unwrap_or_else(|| b.ctaid_z()))
    }
}

/// Resolve physical strides in elements. A declared pitch takes precedence
/// over contiguous extents, including for a partition whose logical K ends
/// before the physical end of the row.
pub(super) fn contract_axis_stride<B: SimtBuilder>(
    b: &B,
    tensor: TensorId,
    axis: usize,
    env: &LowerEnv<'_, B>,
) -> Result<Option<SimtVal64<B>>, String> {
    let abi = &env.ctx.abi;
    if let Some(&word) = abi.stride_params.get(&(tensor, axis)) {
        return Ok(Some(SimtVal64::U64(b.load_param_u64(word))));
    }
    let eval = |expr: &SymExpr| match expr.simplify() {
        SymExpr::Const(v) if v >= 0 => Ok(SimtVal64::Const(v as u64)),
        other => eval_sym_expr_u64(b, &other, env).map(SimtVal64::U64),
    };
    if let Some(stride) = abi.tensor_strides.get(&tensor).and_then(|s| s.get(axis)) {
        return eval(stride).map(Some);
    }
    let Some(shape) = abi.tensor_extents.get(&tensor).filter(|shape| axis < shape.len()) else {
        return Ok(None);
    };
    let mut stride = SimtVal64::Const(1);
    for extent in &shape[axis + 1..] {
        stride = mul_simt64(b, stride, eval(extent)?)?;
    }
    Ok(Some(stride))
}

/// Per-operand independent group/row/col base offsets extracted from a
/// contraction's `Stmt::Load` (`A`, `B`) and `Stmt::Store` (`C`) index
/// expressions (e.g. `A[r, k]`, `W[c, g * K + k]`, `C[r, g * N + c]`).
pub(super) struct ContractOperandOffsets<B: SimtBuilder> {
    pub(super) is_batched_rank3: bool,
    /// Exact tensor axis of `x` corresponding to the contraction's `M` (row) dimension.
    /// `0` for 2D `A[M, K]`, reshaped rank-3 `A[M, NV, W]`, and Layout 1 `A[M, G, K]`;
    /// `1` for Layout 2 `A[B, T, K]`; `e.x_batch.len()` for explicit prefix-batched loads.
    pub(super) x_row_axis: usize,
    pub(super) x_batch_elem_off: Option<B::U64>,
    pub(super) x_batch_stride_const: Option<u64>,
    pub(super) x_row_base: Option<B::U32>,
    pub(super) x_col_base: Option<B::U32>,
    pub(super) w_batch_elem_off: Option<B::U64>,
    pub(super) w_batched_rank3_group: Option<SimtVal64<B>>,
    pub(super) w_row_base: Option<B::U32>,
    /// Statically proven `u32` weight row origin (`Some(0)` when `w_row_base` is absent,
    /// `Some(c)` when `w_row_base` folds to constant `c`, `None` when dynamic/unproven).
    pub(super) w_row_base_const: Option<u32>,
    pub(super) w_col_base: Option<B::U32>,
    pub(super) out_batch_elem_off: Option<B::U64>,
    pub(super) out_row_base: Option<B::U32>,
    pub(super) out_col_base: Option<B::U32>,
}

struct ContractOperandOffsetExprs<'a> {
    x_batch: Vec<&'a PureExpr>,
    x_row_base: Option<&'a PureExpr>,
    x_col_base: Option<&'a PureExpr>,
    w_batch: Vec<&'a PureExpr>,
    w_row_base: Option<&'a PureExpr>,
    w_col_base: Option<&'a PureExpr>,
    lets: HashMap<ValId, &'a PureExpr>,
}

pub(super) fn extract_additive_base_expr<'a>(
    expr: &'a PureExpr,
    body_lets: &HashMap<ValId, &'a PureExpr>,
    target_axis: Option<AxisId>,
) -> Option<&'a PureExpr> {
    let mut resolved = expr;
    let mut depth = 0usize;
    while let PureExpr::Val(v) = resolved {
        let Some(&next) = body_lets.get(v) else {
            break;
        };
        resolved = next;
        depth += 1;
        if depth >= 16 {
            break;
        }
    }
    let PureExpr::Binary {
        op: PureBinaryOp::Add,
        lhs,
        rhs,
        ..
    } = resolved
    else {
        return None;
    };
    let is_target = |e: &PureExpr| match (e, target_axis) {
        (PureExpr::Axis(a), Some(t)) => *a == t,
        (PureExpr::Axis(_), None) => true,
        _ => false,
    };
    if is_target(lhs) {
        Some(rhs)
    } else if is_target(rhs) {
        Some(lhs)
    } else {
        None
    }
}

pub(super) fn eval_pure_expr_with_lets_u32<B: SimtBuilder>(
    b: &B,
    expr: &PureExpr,
    lets: &HashMap<ValId, &PureExpr>,
    env: &LowerEnv<'_, B>,
    depth: usize,
) -> Result<B::U32, String> {
    if depth >= 16 {
        return eval_pure_expr_u32(b, expr, env);
    }
    match expr {
        PureExpr::Val(v) => {
            if env.resolve_val(b, *v).is_ok() {
                eval_pure_expr_u32(b, expr, env)
            } else if let Some(&def) = lets.get(v) {
                eval_pure_expr_with_lets_u32(b, def, lets, env, depth + 1)
            } else {
                eval_pure_expr_u32(b, expr, env)
            }
        }
        PureExpr::Binary { op, lhs, rhs, .. } => {
            let l = eval_pure_expr_with_lets_u32(b, lhs, lets, env, depth + 1)?;
            let r = eval_pure_expr_with_lets_u32(b, rhs, lets, env, depth + 1)?;
            match op {
                PureBinaryOp::Add => Ok(b.add_u32(l, r)),
                PureBinaryOp::Sub => Ok(b.sub_u32(l, r)),
                PureBinaryOp::Mul => Ok(b.mul_u32(l, r)),
                _ => eval_pure_expr_u32(b, expr, env),
            }
        }
        _ => eval_pure_expr_u32(b, expr, env),
    }
}

fn collect_contract_operand_offset_exprs<'a>(
    node: &'a ScheduledNode,
    w_tensor: TensorId,
    x_tensor: TensorId,
    ctx: &'a LoweringContext,
) -> ContractOperandOffsetExprs<'a> {
    // Selected maps distinguish two uses of the same tensor without
    // re-reading unrelated loads or depending on their order in the loop.
    if let Some(map) = node.contraction_map() {
        let origin = map.origins.as_deref();
        return ContractOperandOffsetExprs {
            x_batch: Vec::new(),
            x_row_base: origin.and_then(|o| o.a_row.as_ref()),
            x_col_base: origin.and_then(|o| o.a_k.as_ref()),
            w_batch: Vec::new(),
            w_row_base: origin.and_then(|o| o.b_row.as_ref()),
            w_col_base: origin.and_then(|o| o.b_k.as_ref()),
            lets: HashMap::new(),
        };
    }
    let mut lets: HashMap<ValId, &'a PureExpr> = HashMap::new();
    for stmt in ctx.index.source_stmts().values() {
        if let Stmt::Let { dst, expr, .. } = stmt {
            lets.insert(*dst, expr);
        }
    }
    let mut res = ContractOperandOffsetExprs {
        x_batch: Vec::new(),
        x_row_base: None,
        x_col_base: None,
        w_batch: Vec::new(),
        w_row_base: None,
        w_col_base: None,
        lets,
    };
    let ScheduledNodeKind::Contract { stmts, .. } = &node.kind else {
        return res;
    };
    for sid in stmts {
        let Some(Stmt::For { axis: k_ax, body, .. }) = ctx.index.source_stmts().get(sid) else {
            continue;
        };
        for (_, s) in &body.stmts {
            if let Stmt::Let { dst, expr, .. } = s {
                res.lets.insert(*dst, expr);
            }
        }
        for (_, s) in &body.stmts {
            let Stmt::Load {
                tensor, indices, ..
            } = s
            else {
                continue;
            };
            let last_is_linear_k = |idx: &PureExpr, lets: &HashMap<ValId, &PureExpr>| -> bool {
                let mut cur = idx;
                let mut depth = 0usize;
                while let PureExpr::Val(v) = cur {
                    let Some(&next) = lets.get(v) else {
                        break;
                    };
                    cur = next;
                    depth += 1;
                    if depth >= 16 {
                        break;
                    }
                }
                matches!(cur, PureExpr::Axis(a) if *a == *k_ax)
                    || extract_additive_base_expr(cur, lets, Some(*k_ax)).is_some()
            };
            if *tensor == x_tensor {
                if indices.len() >= 3
                    && res.x_batch.is_empty()
                    && last_is_linear_k(&indices[indices.len() - 1], &res.lets)
                {
                    res.x_batch = indices[..indices.len() - 2].iter().collect();
                }
                if indices.len() >= 2 && res.x_row_base.is_none() {
                    res.x_row_base = extract_additive_base_expr(
                        &indices[indices.len() - 2],
                        &res.lets,
                        None,
                    );
                }
                if !indices.is_empty() && res.x_col_base.is_none() {
                    res.x_col_base = extract_additive_base_expr(
                        &indices[indices.len() - 1],
                        &res.lets,
                        Some(*k_ax),
                    );
                }
            } else if *tensor == w_tensor {
                if indices.len() >= 3
                    && res.w_batch.is_empty()
                    && last_is_linear_k(&indices[indices.len() - 1], &res.lets)
                {
                    res.w_batch = indices[..indices.len() - 2].iter().collect();
                }
                if indices.len() >= 2 && res.w_row_base.is_none() {
                    res.w_row_base = extract_additive_base_expr(
                        &indices[indices.len() - 2],
                        &res.lets,
                        None,
                    );
                }
                if !indices.is_empty() && res.w_col_base.is_none() {
                    res.w_col_base = extract_additive_base_expr(
                        &indices[indices.len() - 1],
                        &res.lets,
                        Some(*k_ax),
                    );
                }
            }
        }
    }
    res
}

fn eval_batch_elem_offset<B: SimtBuilder>(
    b: &B,
    tensor: TensorId,
    batch_indices: &[&PureExpr],
    lets: &HashMap<ValId, &PureExpr>,
    env: &LowerEnv<'_, B>,
) -> Result<Option<B::U64>, String> {
    if batch_indices.is_empty() {
        return Ok(None);
    }
    let strides = env.ctx.abi.tensor_strides.get(&tensor);
    let extents = env.ctx.abi.tensor_extents.get(&tensor);
    let mut total: Option<B::U64> = None;
    for (ax, expr) in batch_indices.iter().enumerate() {
        let idx_u = eval_pure_expr_with_lets_u32(b, expr, lets, env, 0)?;
        let stride64 = if let Some(s) = strides
            .and_then(|sv| sv.get(ax))
            .filter(|e| sym_expr_in_scope(e, env))
        {
            SimtVal64::U64(eval_sym_expr_u64(b, s, env)?)
        } else if let Some(exts) = extents {
            let mut prod = SimtVal64::Const(1);
            for ext in exts.iter().skip(ax + 1) {
                if sym_expr_in_scope(ext, env) {
                    let e = SimtVal64::U64(eval_sym_expr_u64(b, ext, env)?);
                    prod = mul_simt64(b, prod, e)?;
                }
            }
            prod
        } else {
            return Err(format!(
                "cannot resolve leading batch stride for {tensor:?} axis {ax}"
            ));
        };
        let term = mul_simt64(b, SimtVal64::U32(idx_u), stride64)?.into_u64(b);
        total = Some(match total {
            Some(prev) => b.add_base_u64(prev, term),
            None => term,
        });
    }
    Ok(total)
}

fn eval_pure_expr_const_u32(
    expr: &PureExpr,
    lets: &HashMap<ValId, &PureExpr>,
    ctx: &LoweringContext,
    depth: usize,
) -> Option<u32> {
    if depth >= 16 {
        return None;
    }
    match expr {
        PureExpr::Const(c) => match c {
            seismic_lang::reference_math::ReferenceScalar::I32(v) => u32::try_from(*v).ok(),
            seismic_lang::reference_math::ReferenceScalar::U32(v) => Some(*v),
            seismic_lang::reference_math::ReferenceScalar::U64(v) => u32::try_from(*v).ok(),
            _ => None,
        },
        PureExpr::Val(v) => lets
            .get(v)
            .and_then(|def| eval_pure_expr_const_u32(def, lets, ctx, depth + 1)),
        PureExpr::Extent { tensor, axis } => ctx
            .abi
            .tensor_extents
            .get(tensor)
            .and_then(|exts| exts.get(*axis))
            .and_then(|e| match e.simplify() {
                SymExpr::Const(v) => u32::try_from(v).ok(),
                _ => None,
            }),
        PureExpr::Cast { arg, .. } => eval_pure_expr_const_u32(arg, lets, ctx, depth + 1),
        PureExpr::Binary { op, lhs, rhs, .. } => {
            let l = eval_pure_expr_const_u32(lhs, lets, ctx, depth + 1)?;
            let r = eval_pure_expr_const_u32(rhs, lets, ctx, depth + 1)?;
            match op {
                PureBinaryOp::Add => l.checked_add(r),
                PureBinaryOp::Sub => l.checked_sub(r),
                PureBinaryOp::Mul => l.checked_mul(r),
                _ => None,
            }
        }
        _ => None,
    }
}

fn expr_proven_multiple_of_u32(
    expr: &PureExpr,
    lets: &HashMap<ValId, &PureExpr>,
    ctx: &LoweringContext,
    divisor: u32,
    depth: usize,
) -> bool {
    if divisor <= 1 {
        return true;
    }
    if depth >= 16 {
        return false;
    }
    if let Some(c) = eval_pure_expr_const_u32(expr, lets, ctx, depth) {
        return c % divisor == 0;
    }
    match expr {
        PureExpr::Val(v) => lets
            .get(v)
            .is_some_and(|def| expr_proven_multiple_of_u32(def, lets, ctx, divisor, depth + 1)),
        PureExpr::Cast { arg, .. } => expr_proven_multiple_of_u32(arg, lets, ctx, divisor, depth + 1),
        PureExpr::Fma { a, b, c, .. } => {
            (expr_proven_multiple_of_u32(a, lets, ctx, divisor, depth + 1)
                || expr_proven_multiple_of_u32(b, lets, ctx, divisor, depth + 1))
                && expr_proven_multiple_of_u32(c, lets, ctx, divisor, depth + 1)
        }
        PureExpr::Binary { op, lhs, rhs, .. } => match op {
            PureBinaryOp::Mul => {
                expr_proven_multiple_of_u32(lhs, lets, ctx, divisor, depth + 1)
                    || expr_proven_multiple_of_u32(rhs, lets, ctx, divisor, depth + 1)
            }
            PureBinaryOp::Add | PureBinaryOp::Sub => {
                expr_proven_multiple_of_u32(lhs, lets, ctx, divisor, depth + 1)
                    && expr_proven_multiple_of_u32(rhs, lets, ctx, divisor, depth + 1)
            }
            PureBinaryOp::Shl if divisor.is_power_of_two() => {
                eval_pure_expr_const_u32(rhs, lets, ctx, depth + 1)
                    .is_some_and(|s| s >= divisor.trailing_zeros())
            }
            _ => false,
        },
        _ => false,
    }
}

pub(super) fn contract_w_row_base_aligned<B: SimtBuilder>(
    node: &ScheduledNode,
    w_tensor: TensorId,
    x_tensor: TensorId,
    divisor: u32,
    env: &LowerEnv<'_, B>,
) -> bool {
    let e = collect_contract_operand_offset_exprs(node, w_tensor, x_tensor, env.ctx);
    match e.w_row_base {
        None => true,
        Some(ex) => expr_proven_multiple_of_u32(ex, &e.lets, env.ctx, divisor, 0),
    }
}

pub(super) fn can_use_e2m1_fast_offsets<B: SimtBuilder>(
    node: &ScheduledNode,
    w_tensor: TensorId,
    x_tensor: TensorId,
    is_resident_mma16_fp4: bool,
    env: &LowerEnv<'_, B>,
) -> bool {
    // This path only consumes a row origin. Batched operands require
    // the physical matrix coordinate as well, even for an implicit group.
    if node.contraction_map().is_some_and(|m| m.batched_rank3.is_some()) {
        return false;
    }
    let e = collect_contract_operand_offset_exprs(node, w_tensor, x_tensor, env.ctx);
    if e.w_col_base.is_some() || !e.w_batch.is_empty() || e.x_col_base.is_some() {
        return false;
    }
    if is_resident_mma16_fp4 {
        if let Some(w_off) = e.w_row_base {
            if !expr_proven_multiple_of_u32(w_off, &e.lets, env.ctx, 16, 0) {
                return false;
            }
        }
    }
    true
}

/// Weight lookup may be broadcast or indirect. Only the weight uses the
/// remapped coordinate. Inputs, output and partials keep the logical group.
pub(super) fn weight_group<B: SimtBuilder>(
    b: &B,
    tensor: TensorId,
    batch: &seismic_schedule::BatchedRank3ContractLayout,
    env: &LowerEnv<'_, B>,
) -> Result<Option<SimtVal64<B>>, String> {
    if env.ctx.abi.tensor_extents.get(&tensor)
        .and_then(|shape| shape.get(batch.b_group_axis))
        .is_some_and(|g| g.simplify() == SymExpr::Const(1))
    {
        Ok(None)
    } else if let Some(expr) = &batch.b_group_expr {
        Ok(Some(SimtVal64::U32(eval_pure_expr_u32(b, expr, env)?)))
    } else {
        Ok(Some(bound_batch_coordinate(b, batch.batch_axis, env)))
    }
}

pub(super) fn resolve_contract_operand_offsets<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    w_tensor: TensorId,
    x_tensor: TensorId,
    env: &LowerEnv<'_, B>,
) -> Result<ContractOperandOffsets<B>, String> {
    if let Some(map) = node.contraction_map() {
        if let Some(b3) = &map.batched_rank3 {
            if (map.a_tensor, map.b_tensor) != (x_tensor, w_tensor) {
                return Err("batched contraction operands disagree with the selected map".to_string());
            }
            let singleton = |tensor: TensorId, axis: usize| {
                env.ctx
                    .abi
                    .tensor_extents
                    .get(&tensor)
                    .and_then(|shape| shape.get(axis))
                    .is_some_and(|g: &SymExpr| g.simplify() == SymExpr::Const(1))
            };
            let a_g_is_one = singleton(x_tensor, b3.a_group_axis);
            let group = bound_batch_coordinate(b, b3.batch_axis, env);
            let w_group = weight_group(b, w_tensor, b3, env)?;
            let resolve_axis_stride = |tensor, axis| {
                contract_axis_stride(b, tensor, axis, env)?
                    .ok_or_else(|| format!("missing physical stride for tensor {tensor:?} axis {axis}"))
            };
            let (x_batch_elem_off, x_batch_stride_const) = if a_g_is_one {
                (None, None)
            } else {
                let stride = resolve_axis_stride(x_tensor, b3.a_group_axis)?;
                let constant = match stride {
                    SimtVal64::Const(value) => Some(value),
                    _ => None,
                };
                let off = mul_simt64(b, group, stride)?.into_u64(b);
                (Some(off), constant)
            };
            let w_batch_elem_off = if let Some(w_group) = w_group {
                let stride64 = resolve_axis_stride(w_tensor, b3.b_group_axis)?;
                Some(mul_simt64(b, w_group, stride64)?.into_u64(b))
            } else {
                None
            };
            let out_tensor = node.outputs.iter().find_map(|edge| match edge.residency {
                ValueResidency::Global(t) => Some(t),
                _ => None,
            });
            let out_batch_elem_off =
                if let Some(out_t) = out_tensor.filter(|&t| !singleton(t, b3.c_group_axis)) {
                    let stride64 = resolve_axis_stride(out_t, b3.c_group_axis)?;
                    Some(mul_simt64(b, group, stride64)?.into_u64(b))
                } else {
                    None
                };
            return Ok(ContractOperandOffsets {
                is_batched_rank3: b3.a_is_group_pitched(),
                x_row_axis: b3.a_m_axis(),
                x_batch_elem_off,
                x_batch_stride_const,
                x_row_base: None,
                x_col_base: None,
                w_batch_elem_off,
                w_batched_rank3_group: w_group,
                w_row_base: None,
                w_row_base_const: Some(0),
                w_col_base: None,
                out_batch_elem_off,
                out_row_base: None,
                out_col_base: None,
            });
        }
    }
    // Scalar stores evaluate the output body itself. Packet stores need
    // the same physical offset in their destination address calculation.
    let out_col_base = node.contraction_map()
        .and_then(|map| map.output_body.as_ref())
        .and_then(|body| node.outputs.iter().find_map(|edge| match edge.residency {
            ValueResidency::Global(t) => body.direct_column_base(t),
            _ => None,
        }))
        .filter(|&base| base != 0)
        .map(|base| b.const_u32(base));
    if node.contraction_map().is_some_and(|map| map.origins.is_none()) {
        return Ok(ContractOperandOffsets {
            is_batched_rank3: false,
            x_row_axis: 0,
            x_batch_elem_off: None,
            x_batch_stride_const: None,
            x_row_base: None,
            x_col_base: None,
            w_batch_elem_off: None,
            w_batched_rank3_group: None,
            w_row_base: None,
            w_row_base_const: Some(0),
            w_col_base: None,
            out_batch_elem_off: None,
            out_row_base: None,
            out_col_base,
        });
    }
    let e = collect_contract_operand_offset_exprs(node, w_tensor, x_tensor, env.ctx);
    let eval_opt = |expr: Option<&PureExpr>| -> Result<Option<B::U32>, String> {
        match expr {
            Some(ex) => Ok(Some(eval_pure_expr_with_lets_u32(b, ex, &e.lets, env, 0)?)),
            None => Ok(None),
        }
    };
    let w_row_base_const = match e.w_row_base {
        None => Some(0),
        Some(ex) => eval_pure_expr_const_u32(ex, &e.lets, env.ctx, 0),
    };
    Ok(ContractOperandOffsets {
        is_batched_rank3: false,
        x_row_axis: e.x_batch.len(),
        x_batch_elem_off: eval_batch_elem_offset(b, x_tensor, &e.x_batch, &e.lets, env)?,
        x_batch_stride_const: None,
        x_row_base: eval_opt(e.x_row_base)?,
        x_col_base: eval_opt(e.x_col_base)?,
        w_batch_elem_off: eval_batch_elem_offset(b, w_tensor, &e.w_batch, &e.lets, env)?,
        w_batched_rank3_group: None,
        w_row_base: eval_opt(e.w_row_base)?,
        w_row_base_const,
        w_col_base: eval_opt(e.w_col_base)?,
        out_batch_elem_off: None,
        out_row_base: None,
        out_col_base,
    })
}

/// Linear output element index for a 2D contraction (`cta_y` = batch row `0..M`,
/// `cta_x` = output column `0..N`).
pub(super) fn contract_output_index<B: SimtBuilder>(
    b: &B,
    cta_y: B::U32,
    cta_x: B::U32,
    n_lim: Option<B::U32>,
) -> B::U32 {
    match n_lim {
        Some(n) => b.add_u32(b.mul_u32(cta_y, n), cta_x),
        None => cta_x,
    }
}

/// Physical output destination mapping for a contraction node.
///
/// Separates logical `(m_row, col_r)` tail-bounds checks from physical element
/// addressing so sliced outputs (`C[m + r0, n + c0]`), strided columns
/// (`stride_col != 1`), wide pitches (`>= 2^32` elements or runtime `u64`
/// `stride_params`), and 3D+ batched/grouped outputs (`u64` batch offset)
/// all map through one wide `u64` element-offset formula without narrowing
/// strides to `u32`.
pub(super) struct ContractOutputDest<B: SimtBuilder> {
    pub(super) row_base: Option<B::U32>,
    pub(super) col_base: Option<B::U32>,
    pub(super) row_stride: Option<SimtVal64<B>>,
    pub(super) col_stride: Option<SimtVal64<B>>,
    pub(super) batch_elem_off: Option<B::U64>,
}

impl<B: SimtBuilder> ContractOutputDest<B> {
    pub(super) fn resolve(
        b: &B,
        node: &ScheduledNode,
        fallback_row_stride: Option<B::U32>,
        offsets: &ContractOperandOffsets<B>,
        env: &LowerEnv<'_, B>,
    ) -> Result<Self, String> {
        let out_tensor = node.outputs.iter().find_map(|edge| match edge.residency {
            ValueResidency::Global(t) => Some(t),
            _ => None,
        });
        let eval_stride64 = |expr: &SymExpr| -> Result<SimtVal64<B>, String> {
            match expr {
                SymExpr::Const(v) if *v >= 0 => Ok(SimtVal64::Const(*v as u64)),
                _ => Ok(SimtVal64::U64(eval_sym_expr_u64(b, expr, env)?)),
            }
        };
        let rank = out_tensor.and_then(|t| {
            env.ctx
                .abi
                .tensor_strides
                .get(&t)
                .map(Vec::len)
                .or_else(|| env.ctx.abi.tensor_extents.get(&t).map(Vec::len))
        });
        let row_stride = match out_tensor {
            Some(t) => {
                let row_axis = match node.contraction_map().and_then(|m| m.batched_rank3.as_ref()) {
                    Some(layout) => Some(layout.c_m_axis()),
                    None => rank.and_then(|r| r.checked_sub(2)),
                };
                if let Some(&w) = row_axis.and_then(|ax| env.ctx.abi.stride_params.get(&(t, ax))) {
                    Some(SimtVal64::U64(b.load_param_u64(w)))
                } else if let Some(expr) = row_axis.and_then(|ax| {
                    env.ctx
                        .abi
                        .tensor_strides
                        .get(&t)
                        .and_then(|s| s.get(ax))
                        .filter(|e| sym_expr_in_scope(e, env))
                }) {
                    Some(eval_stride64(expr)?)
                } else if row_axis == Some(0) && rank == Some(3) {
                    if let Some(exts) = env.ctx.abi.tensor_extents.get(&t) {
                        if exts.len() == 3
                            && sym_expr_in_scope(&exts[1], env)
                            && sym_expr_in_scope(&exts[2], env)
                        {
                            let g64 = eval_stride64(&exts[1])?;
                            let n64 = eval_stride64(&exts[2])?;
                            Some(mul_simt64(b, g64, n64)?)
                        } else {
                            fallback_row_stride.map(SimtVal64::U32)
                        }
                    } else {
                        fallback_row_stride.map(SimtVal64::U32)
                    }
                } else {
                    fallback_row_stride.map(SimtVal64::U32)
                }
            }
            None => fallback_row_stride.map(SimtVal64::U32),
        };
        let col_stride = match out_tensor {
            Some(t) => {
                let col_axis = rank.and_then(|r| (r >= 1).then_some(r - 1));
                if let Some(&w) = col_axis.and_then(|ax| env.ctx.abi.stride_params.get(&(t, ax))) {
                    Some(SimtVal64::U64(b.load_param_u64(w)))
                } else if let Some(expr) = env
                    .ctx
                    .abi
                    .tensor_strides
                    .get(&t)
                    .and_then(|s| s.last())
                    .filter(|e| !matches!(e, SymExpr::Const(1)) && sym_expr_in_scope(e, env))
                {
                    Some(eval_stride64(expr)?)
                } else {
                    None
                }
            }
            None => None,
        };
        Ok(Self {
            row_base: offsets.out_row_base,
            col_base: offsets.out_col_base,
            row_stride,
            col_stride,
            batch_elem_off: offsets.out_batch_elem_off,
        })
    }

    pub(super) fn row_base_elem_u64(&self, b: &B, logical_row: B::U32) -> Option<B::U64> {
        let row_off64 = self.row_stride.map(|rs| {
            let phys_row = match self.row_base {
                Some(off) => b.add_u32(logical_row, off),
                None => logical_row,
            };
            match rs {
                SimtVal64::Const(0) => b.const_u64(0),
                SimtVal64::Const(1) => b.cvt_u32_to_u64(phys_row),
                SimtVal64::Const(c) => match u32::try_from(c) {
                    Ok(c32) => b.mul_wide_u32(phys_row, b.const_u32(c32)),
                    Err(_) => mul_u64_by_u32_exact(b, b.const_u64(c), phys_row),
                },
                SimtVal64::U32(rs32) => b.mul_wide_u32(phys_row, rs32),
                SimtVal64::U64(rs64) => mul_u64_by_u32_exact(b, rs64, phys_row),
            }
        });
        match (self.batch_elem_off, row_off64) {
            (Some(batch_off), Some(r_off)) => Some(b.add_base_u64(batch_off, r_off)),
            (Some(batch_off), None) => Some(batch_off),
            (None, Some(r_off)) => Some(r_off),
            (None, None) => None,
        }
    }

    pub(super) fn elem_index_u64_for_row_base(
        &self,
        b: &B,
        row_base64: Option<B::U64>,
        logical_col: B::U32,
    ) -> SimtVal64<B> {
        let phys_col = match self.col_base {
            Some(off) => b.add_u32(logical_col, off),
            None => logical_col,
        };
        let col_off64 = match self.col_stride {
            Some(SimtVal64::Const(0)) => b.const_u64(0),
            Some(SimtVal64::Const(1)) | None => b.cvt_u32_to_u64(phys_col),
            Some(SimtVal64::Const(c)) => match u32::try_from(c) {
                Ok(c32) => b.mul_wide_u32(phys_col, b.const_u32(c32)),
                Err(_) => mul_u64_by_u32_exact(b, b.const_u64(c), phys_col),
            },
            Some(SimtVal64::U32(cs32)) => b.mul_wide_u32(phys_col, cs32),
            Some(SimtVal64::U64(cs64)) => mul_u64_by_u32_exact(b, cs64, phys_col),
        };
        let idx64 = match row_base64 {
            Some(r_base) => b.add_base_u64(r_base, col_off64),
            None => col_off64,
        };
        SimtVal64::U64(idx64)
    }

    pub(super) fn elem_index_u64(
        &self,
        b: &B,
        logical_row: B::U32,
        logical_col: B::U32,
    ) -> SimtVal64<B> {
        let row_base64 = self.row_base_elem_u64(b, logical_row);
        self.elem_index_u64_for_row_base(b, row_base64, logical_col)
    }
}

