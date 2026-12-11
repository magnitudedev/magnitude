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
    CoeffSemantics, ExecutableOperandRecipe, MmaElem, MmaSpec, NarrowCode, NibbleOrder,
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

pub(super) fn select_driving_recipe(
    recipes: &[(TensorId, ExecutableOperandRecipe)],
) -> Result<(TensorId, &ExecutableOperandRecipe, TensorId), String> {
    if recipes.is_empty() {
        return Err(
            "ScheduledNodeKind::Contract requires at least one operand recipe".to_string(),
        );
    }
    // Prefer the packed/quantized/block-scaled operand recipe so mixed-precision
    // contracts (e.g. A=F16 + W=NVFP4) dispatch on the quantized weight recipe
    // Choose the driving operand recipe: a quantized operand (with `BlockPlaneLayout`
    // planes) always drives over a dense partner, and within the same tier prefer
    // narrow-unpack / SWAR / block-scaled MMA views.
    let primary_idx = recipes
        .iter()
        .enumerate()
        .max_by_key(|(_, (_, r))| {
            let is_quantized = match r.format().kind() {
                RepresentationKind::Dense(_) => 0u8,
                RepresentationKind::PackedRows(_)
                | RepresentationKind::External(_)
                | RepresentationKind::Packed(_) => 1u8,
            };
            let view_prio = match r.view() {
                OperandView::NativeUnpack { .. } => 4u8,
                OperandView::SwarPacked { .. } => 3u8,
                OperandView::DirectNative(_) => {
                    if r.mma().is_some_and(|m| m.block_scaled) {
                        2u8
                    } else {
                        1u8
                    }
                }
                _ => 0u8,
            };
            (is_quantized, view_prio)
        })
        .map_or(0, |(idx, _)| idx);

    let (primary_tensor, primary_recipe) = &recipes[primary_idx];
    let secondary_tensor = recipes
        .iter()
        .enumerate()
        .find(|(idx, _)| *idx != primary_idx)
        .map_or(TensorId(primary_tensor.0 + 1), |(_, (t, _))| *t);
    Ok((*primary_tensor, primary_recipe, secondary_tensor))
}

pub(super) fn secondary_dense_dtype(
    recipes: &[(TensorId, ExecutableOperandRecipe)],
    secondary_tensor: TensorId,
    ctx: &LoweringContext,
) -> DType {
    if let Some(&dt) = ctx.abi.tensor_dtypes.get(&secondary_tensor) {
        return dt;
    }
    if let Some((_, r)) = recipes.iter().find(|(t, _)| *t == secondary_tensor) {
        if let RepresentationKind::Dense(dt) = r.format().kind() {
            return *dt;
        }
    }
    DType::F32
}

/// If `env.state.multi_row_warp_mapping` carries structured segmented horizontal
/// merge slices (`!mapping.segments.is_empty()`), wrap `body` in a CTA-prologue
/// segment dispatch (`cta_x in [seg.cta_base, seg.cta_base + seg.cta_count)`)
/// with `local_cta_x = cta_x - seg.cta_base` and `mapping.logical_n = seg.logical_n`
/// (the sibling's exact output logical width), advancing `segmented_contract_cursor`
/// after `body` (`ms9cv2 #2`).
pub(super) fn with_segmented_contract_dispatch<B: SimtBuilder>(
    b: &B,
    _node: &ScheduledNode,
    _recipes: &[(TensorId, ExecutableOperandRecipe)],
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
                Some((seg.clone(), mapping.logical_n.clone(), mapping.segments.clone()))
            }
            _ => None,
        }
    };

    let Some((seg, orig_logical_n, orig_segments)) = seg_info else {
        return body(b);
    };

    let seg_start_expr = seg.cta_base.simplify();
    let seg_end_expr = SymExpr::Add(Box::new(seg.cta_base), Box::new(seg.cta_count)).simplify();
    let seg_start_is_zero = matches!(seg_start_expr, SymExpr::Const(0));
    let seg_start = eval_sym_expr_u32(b, &seg_start_expr, env)?;
    let seg_end = eval_sym_expr_u32(b, &seg_end_expr, env)?;

    let orig_row = env.contract_row_coord();
    let orig_col = env.contract_col_coord();
    let cta_x = orig_col.unwrap_or_else(|| b.ctaid_x());
    let lt_end = b.cmp_u32(SimtCmp::Lt, cta_x, seg_end);
    let in_seg = if seg_start_is_zero {
        lt_end
    } else {
        let ge_start = b.cmp_u32(SimtCmp::Ge, cta_x, seg_start);
        b.and_pred(ge_start, lt_end)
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
            if let Some(m) = env.state.borrow_mut().multi_row_warp_mapping.as_mut() {
                m.logical_n = seg.logical_n;
                m.segments.clear();
            }
            let inner = body(b);
            env.set_contract_row_col_coords(orig_row, orig_col);
            inner
        },
        |_| Ok(()),
    );
    {
        let mut state = env.state.borrow_mut();
        if let Some(m) = state.multi_row_warp_mapping.as_mut() {
            m.logical_n = orig_logical_n;
            m.segments = orig_segments;
        }
        state.segmented_contract_cursor += 1;
    }
    res
}

#[allow(clippy::too_many_arguments)]
pub(super) fn lower_contract<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    recipes: &[(TensorId, ExecutableOperandRecipe)],
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    stages: u8,
    use_cp_async: bool,
    streaming_loads: bool,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    with_segmented_contract_dispatch(b, node, recipes, env, |b| {
        lower_contract_inner(
            b,
            node,
            recipes,
            tile_m,
            tile_n,
            tile_k,
            stages,
            use_cp_async,
            streaming_loads,
            env,
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn lower_contract_inner<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    recipes: &[(TensorId, ExecutableOperandRecipe)],
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    stages: u8,
    use_cp_async: bool,
    streaming_loads: bool,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let has_rank2_quant_partner = recipes.iter().any(|(tid, r)| {
        !matches!(r.format().kind(), RepresentationKind::Dense(_))
            && env.ctx.abi.tensor_extents.get(tid).is_some_and(|e| e.len() == 2)
    });
    for (tid, r) in recipes {
        if let Some(exts) = env.ctx.abi.tensor_extents.get(tid) {
            let is_reshaped_rank3_dense_a = exts.len() == 3
                && has_rank2_quant_partner
                && matches!(
                    r.format().kind(),
                    RepresentationKind::Dense(DType::F16 | DType::BF16 | DType::F32)
                );
            if exts.len() != 2 && !is_reshaped_rank3_dense_a {
                return Err(format!(
                    "ScheduledNodeKind::Contract requires 2D operand tensors, got {tid:?} with rank {} (non-2D contractions must be routed to PartitionedReduce / ExactOrderedParallelOut by scheduler)",
                    exts.len()
                ));
            }
        }
    }
    if let ScheduledNodeKind::Contract { stmts, .. } = &node.kind {
        if !stmts.is_empty() && stmts.iter().all(|sid| env.ctx.index.source_stmts().contains_key(sid)) {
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

    let (primary_tensor, primary_recipe, secondary_tensor) = select_driving_recipe(recipes)?;
    let x_dtype = secondary_dense_dtype(recipes, secondary_tensor, env.ctx);

    // Single-owner hardware MMA pipeline dispatch (covers DirectNative dense/NVFP4,
    // SwarPacked / NativeUnpack in-register quantized Mma16, etc.).
    if let Some(spec) = primary_recipe.mma() {
        let (a_tensor, a_recipe_opt, b_tensor, b_recipe) = if recipes.len() >= 2 {
            (recipes[0].0, Some(&recipes[0].1), recipes[1].0, &recipes[1].1)
        } else {
            (primary_tensor, None, secondary_tensor, primary_recipe)
        };
        // Detect mixed-precision prefill MMA (e.g. A=F16, W=NVFP4 targeting
        // `m16n8k64.kind::mxf4nvf4.block_scale`): never feed raw F16 bits
        // directly into an `e2m1` MMA operand — quantize A to E2M1 + UE4M3
        // block scale on the fly before `mma_step`.
        let a_needs_e2m1_quant = spec.a == MmaElem::NvFp4
            && a_recipe_opt.is_some_and(|r| {
                r.format()
                    .planes()
                    .is_none_or(|p| p.code_semantics != CodeSemantics::FloatE2M1)
            });
        let a_format = a_recipe_opt.unwrap_or(primary_recipe).format();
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
        let b_format = b_recipe.format();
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
            spec,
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

    match primary_recipe.view() {
        OperandView::NativeUnpack {
            from: NarrowCode::E2M1,
            to: PackedFloat::F16x2,
        } => {
            let group_elems_16 = primary_recipe
                .format()
                .planes()
                .is_some_and(|p| p.group_elems == 16);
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
            let is_resident = resident_geom.is_some();
            let is_resident_rows_seq = resident_geom.as_ref().is_some_and(|g| {
                matches!(
                    (g.code_order, g.scale_order),
                    (
                        seismic_operand::ResidentCodeOrder::RowMajorSequential,
                        seismic_operand::ResidentScaleOrder::RowMajorContiguous,
                    )
                )
            });
            let is_resident_mma16_fp4 = resident_geom.as_ref().is_some_and(|g| {
                matches!(
                    (g.code_order, g.scale_order),
                    (
                        seismic_operand::ResidentCodeOrder::Mma16Fp4BFragment,
                        seismic_operand::ResidentScaleOrder::Mma16TileFactors { .. },
                    )
                )
            });
            let is_resident_native_supported = is_resident_rows_seq || is_resident_mma16_fp4;
            let required_k_align = if is_resident { 64 } else { 32 };
            let mrw_present = env.state.borrow().multi_row_warp_mapping.is_some();
            // Native `Mma16Fp4BFragment` distributes 16 rows across lanes/quads
            // rather than per-warp `rows_per_warp` column slots; when a fused MRW
            // consumer is present, route through the unified `lower_contract_quantized`
            // MRW path so every warp publishes its exact per-column `Vec<B::F32>`.
            let has_fused_mrw_consumer = mrw_present
                && node.outputs.iter().any(|edge| {
                    !edge.consumers.is_empty()
                        || matches!(edge.residency, seismic_schedule::ValueResidency::Register)
                        || env.launch_scratch.is_some_and(|layout| {
                            layout.placement_for_val(edge.val).is_some_and(|alloc| {
                                layout.launch_idx == alloc.producer_launch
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
            let can_use_e2m1_fast = offsets_fast_ok
                && !contract_has_nonstandard_k_domain(node, env)
                && x_dtype == DType::F16
                && group_elems_16
                && x_phys_k_ok
                && (is_resident_native_supported || (!is_resident && !mrw_present))
                && !(is_resident_mma16_fp4 && has_fused_mrw_consumer)
                && const_k_lim.is_some_and(|k| {
                    k > 0
                        && k % required_k_align == 0
                        && w_phys_k_opt.is_some_and(|pk| pk >= k && pk % required_k_align == 0)
                });
            if can_use_e2m1_fast {
                lower_contract_native_unpack_e2m1(
                    b,
                    node,
                    primary_tensor,
                    secondary_tensor,
                    primary_recipe,
                    tile_n,
                    tile_k,
                    streaming_loads,
                    env,
                )
            } else {
                match primary_recipe.format().kind() {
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
                }
            }
        }
        OperandView::NativeUnpack { .. } => match primary_recipe.format().kind() {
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
        OperandView::DirectNative(elem) => {
            let (a_tensor, a_recipe_opt, b_tensor, b_recipe) = if recipes.len() >= 2 {
                (recipes[0].0, Some(&recipes[0].1), recipes[1].0, &recipes[1].1)
            } else {
                (primary_tensor, None, secondary_tensor, primary_recipe)
            };
            match primary_recipe.format().kind() {
                RepresentationKind::Dense(_) => {
                    if matches!(node.mapping, ExecutionMapping::CpuSimd { .. })
                        && (tile_m > 1 || tile_n > 1)
                        && matches!(elem, MmaElem::F32 | MmaElem::F16 | MmaElem::BF16)
                        && node
                            .outputs
                            .iter()
                            .any(|e| matches!(e.residency, ValueResidency::Global(_)))
                    {
                        lower_contract_cpu_tiled_mma(
                            b,
                            node,
                            a_tensor,
                            b_tensor,
                            elem,
                            tile_m,
                            tile_n,
                            tile_k,
                            streaming_loads,
                            env,
                        )
                    } else {
                        let fallback_dt = mma_elem_to_dtype(elem);
                        let a_dt = a_recipe_opt
                            .and_then(|r| match r.format().kind() {
                                RepresentationKind::Dense(dt) => Some(*dt),
                                _ => None,
                            })
                            .unwrap_or(fallback_dt);
                        let b_dt = match b_recipe.format().kind() {
                            RepresentationKind::Dense(dt) => *dt,
                            _ => fallback_dt,
                        };
                        lower_contract_direct_native_fma(
                            b,
                            node,
                            a_tensor,
                            b_tensor,
                            a_dt,
                            b_dt,
                            streaming_loads,
                            env,
                        )
                    }
                }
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
                let (a_tensor, a_dt, b_tensor, b_dt) = if recipes.len() >= 2 {
                    let a_dt = match recipes[0].1.format().kind() {
                        RepresentationKind::Dense(dt) => *dt,
                        _ => *dense_dt,
                    };
                    let b_dt = match recipes[1].1.format().kind() {
                        RepresentationKind::Dense(dt) => *dt,
                        _ => *dense_dt,
                    };
                    (recipes[0].0, a_dt, recipes[1].0, b_dt)
                } else {
                    (primary_tensor, *dense_dt, secondary_tensor, *dense_dt)
                };
                lower_contract_direct_native_fma(
                    b,
                    node,
                    a_tensor,
                    b_tensor,
                    a_dt,
                    b_dt,
                    streaming_loads,
                    env,
                )
            }
        },
        other => Err(format!(
            "Contract OperandView {other:?} is not supported by generic SIMT lowering"
        )),
    }
}

pub(super) fn mma_elem_to_dtype(elem: MmaElem) -> DType {
    match elem {
        MmaElem::F16 => DType::F16,
        MmaElem::BF16 => DType::BF16,
        MmaElem::S8 | MmaElem::S32 => DType::I32,
        _ => DType::F32,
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
            if layout.launch_idx == alloc.producer_launch
                && alloc.local_forwarding == Some(ScratchTier::Shared)
            {
                if let Some(slot) = alloc.shared_slot {
                    let row_addr = env.dag_shared_slot_addr(
                        b,
                        layout.scratch_smem_bytes,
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
    elem: MmaElem,
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    streaming_loads: bool,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let out_tensor = node
        .outputs
        .iter()
        .find_map(|edge| match edge.residency {
            ValueResidency::Global(t) => Some(t),
            _ => None,
        })
        .ok_or_else(|| {
            "CPU tiled MMA contraction requires a Global output tensor".to_string()
        })?;

    let elem_bytes: u32 = match elem {
        MmaElem::F32 => 4,
        MmaElem::F16 | MmaElem::BF16 => 2,
        _ => {
            return Err(format!(
                "CPU tiled MMA contraction does not support dense elem {elem:?}"
            ));
        }
    };

    let (m_ext, n_ext, k_ext) = resolve_mma_extents(b, node, a_tensor, b_tensor, env)?;
    let m_lim = m_ext.runtime;
    let n_lim = n_ext.runtime;
    let k_lim = k_ext.runtime;

    let resolve_row_stride = |tensor: TensorId, fallback: B::U32| -> Result<B::U32, String> {
        if let Some(expr) = env
            .ctx
            .abi.tensor_strides
            .get(&tensor)
            .and_then(|s| (s.len() >= 2).then(|| &s[s.len() - 2]))
            .filter(|e| sym_expr_in_scope(e, env))
        {
            eval_sym_expr_u32(b, expr, env)
        } else {
            Ok(fallback)
        }
    };

    let a_row_stride_elems = resolve_row_stride(a_tensor, k_lim)?;
    let b_row_stride_elems = resolve_row_stride(b_tensor, k_lim)?;
    let c_row_stride_elems = resolve_row_stride(out_tensor, n_lim)?;

    let c_elem_bytes_u = b.const_u32(4);
    let elem_bytes_u = b.const_u32(elem_bytes);
    let a_row_stride_bytes = b.mul_u32(a_row_stride_elems, elem_bytes_u);
    let b_row_stride_bytes = b.mul_u32(b_row_stride_elems, elem_bytes_u);
    let c_row_stride_bytes_u64 = b.mul_wide_u32(c_row_stride_elems, c_elem_bytes_u);

    let a_base = env.buf_base(b, a_tensor)?;
    let b_base = env.buf_base(b, b_tensor)?;
    let c_base = env.buf_base(b, out_tensor)?;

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

    let mr = tile_m.max(1);
    let nr = tile_n.max(1);
    let kc = tile_k.max(1);
    let spec = MmaSpec {
        m: mr,
        n: nr,
        k: kc,
        a: elem,
        b: elem,
        acc: MmaElem::F32,
        block_scaled: false,
    };

    let mr_u = b.const_u32(mr);
    let nr_u = b.const_u32(nr);
    let kc_u = b.const_u32(kc);

    b.for_loop_u32(zero_u, cta_valid_m, mr_u, None, |b, mi| {
        let row_start = b.add_u32(m0, mi);
        let valid_m = b.min_u32(b.sub_u32(cta_valid_m, mi), mr_u);
        let a_row_byte_off = b.mul_wide_u32(row_start, a_row_stride_bytes);
        let c_row_byte_off = mul_u64_by_u32_exact(b, c_row_stride_bytes_u64, row_start);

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

            let c_col_byte_off = b.mul_wide_u32(col_start, c_elem_bytes_u);
            let c_tile_base = b.add_base_u64(b.add_base_u64(c_base, c_row_byte_off), c_col_byte_off);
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
    let resolve_row_stride_elems = |tensor: TensorId, fallback: B::U32| -> Result<B::U32, String> {
        if let Some(expr) = env
            .ctx
            .abi.tensor_strides
            .get(&tensor)
            .and_then(|s| (s.len() >= 2).then(|| &s[s.len() - 2]))
            .filter(|e| sym_expr_in_scope(e, env))
        {
            eval_sym_expr_u32(b, expr, env)
        } else {
            Ok(fallback)
        }
    };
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
    let offsets = resolve_contract_operand_offsets(b, node, b_tensor, a_tensor, env)?;
    let a_row_stride_elems = resolve_row_stride_elems(a_tensor, k_end_u)?;
    let b_row_stride_elems = resolve_row_stride_elems(b_tensor, k_end_u)?;
    let a_col_stride_elems = resolve_col_stride_elems(a_tensor)?;
    let b_col_stride_elems = resolve_col_stride_elems(b_tensor)?;

    let resolve_a_row = |m_idx: B::U32| -> Result<(DenseRowSource<B>, B::U32, bool), String> {
        let a_row_idx = match offsets.x_row_base {
            Some(off) => b.add_u32(m_idx, off),
            None => m_idx,
        };
        let a_row_base_elem = b.mul_wide_u32(a_row_idx, a_row_stride_elems);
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
        let low = a_row_byte_off.low_u32(b);
        let (src, aligned) = resolve_dense_row_source(b, a_tensor, a_row_byte_off, env)?;
        Ok((src, low, aligned))
    };

    let multi_row_warp_mapping = env.state.borrow().multi_row_warp_mapping.clone();
    if let Some(ref mapping) = multi_row_warp_mapping {
        if mapping.row_layout != seismic_schedule::WarpRowLayout::LanePerRow {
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
            let m_lim = if tile_m > 1 {
                if sym_expr_in_scope(&mapping.logical_m, env) {
                    Some(eval_sym_expr_u32(b, &mapping.logical_m, env)?)
                } else if let Some(m) = env.ctx.abi.m_extent {
                    if m == 0 {
                        return Err(
                            "multi-row warp dense contraction requires non-zero LoweringContext::m_extent"
                                .to_string(),
                        );
                    }
                    Some(b.const_u32(m))
                } else {
                    return Err(format!(
                        "multi-row warp dense contraction cannot evaluate logical_m {:?} for tail bounds",
                        mapping.logical_m
                    ));
                }
            } else {
                None
            };
            let m_max_idx = m_lim.map(|m_u| b.sub_u32(m_u, one_u));
            let m_indices: Vec<B::U32> = if tile_m == 1 {
                vec![cta_y]
            } else {
                let m_base = b.mul_u32(cta_y, b.const_u32(mapping.tile_m));
                (0..tile_m)
                    .map(|mi| {
                        if mi == 0 {
                            m_base
                        } else {
                            b.add_u32(m_base, b.const_u32(mi as u32))
                        }
                    })
                    .collect()
            };
            let mut a_row_srcs: Vec<DenseRowSource<B>> = Vec::with_capacity(tile_m);
            let mut a_row_byte_offs: Vec<B::U32> = Vec::with_capacity(tile_m);
            let mut a_all_aligned_16b = true;
            for &m_r in &m_indices {
                let safe_m_r = match m_max_idx {
                    Some(max_idx) => b.min_u32(m_r, max_idx),
                    None => m_r,
                };
                let (a_src, a_low, a_al) = resolve_a_row(safe_m_r)?;
                a_all_aligned_16b &= a_al;
                a_row_srcs.push(a_src);
                a_row_byte_offs.push(a_low);
            }
            let mut b_row_srcs: Vec<DenseRowSource<B>> = Vec::with_capacity(num_cols);
            let mut b_row_byte_offs: Vec<B::U32> = Vec::with_capacity(num_cols);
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
                let b_row_base_elem = b.mul_wide_u32(b_row_idx, b_row_stride_elems);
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
                b_row_byte_offs.push(b_row_byte_off.low_u32(b));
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
                        a_or = b.or_u32(a_or, ao);
                    }
                    let a_mis = b.and_u32(a_or, a_mask);
                    let mut b_or = zero_u;
                    for &bo in &b_row_byte_offs {
                        b_or = b.or_u32(b_or, bo);
                    }
                    let b_mis = b.and_u32(b_or, b_mask);
                    let k0_ok = b.cmp_u32(SimtCmp::Eq, k_start_u, zero_u);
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
                                zero_u,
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
            let is_lane0 = b.cmp_u32(SimtCmp::Eq, lane_id, zero_u);

            let out_dest = ContractOutputDest::resolve(
                b,
                node,
                resolve_contract_n_lim(b, node, b_tensor, env)?,
                &offsets,
                env,
            )?;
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
    let b_row_base_elem = b.mul_wide_u32(b_row_idx, b_row_stride_elems);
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

    let out_cell = (!node.outputs.is_empty()).then(|| b.alloc_f32(b.const_f32(0.0)));

    // 2. Single-subgroup CTA: zero SMEM, zero barrier.
    if block_dim_x <= subgroup {
        let is_lane0 = b.cmp_u32(SimtCmp::Eq, tid, zero_u);
        b.if_else(
            is_lane0,
            |b| {
                if let Some(cell) = out_cell {
                    b.assign_f32(cell, sum);
                }
                emit_scalar_outputs(b, node, sum, cta_x, env)
            },
            |_| Ok(()),
        )?;
        if let Some(cell) = out_cell {
            for edge in &node.outputs {
                if matches!(env.ctx.index.val_dtypes().get(&edge.val), None | Some(DType::F32)) {
                    env.insert_val(edge.val, TypedVal::F32(cell));
                }
            }
        }
        return Ok(());
    }

    // 3. Multi-subgroup CTA: reduce `num_warps` partials through tiny SMEM scratch.
    let smem_base = b.shared_alloc("cta_reduce_partials", 4, num_warps * 4);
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
    b.barrier();

    let is_tid0 = b.cmp_u32(SimtCmp::Eq, tid, zero_u);
    b.if_else(
        is_tid0,
        |b| {
            let mut total = b.ld_shared_f32(smem_base);
            for w in 1..num_warps {
                let w_off = b.add_u32(smem_base, b.const_u32(w * 4));
                let part = b.ld_shared_f32(w_off);
                total = b.add_f32(total, part);
            }
            if let Some(cell) = out_cell {
                b.assign_f32(cell, total);
            }
            emit_scalar_outputs(b, node, total, cta_x, env)
        },
        |_| Ok(()),
    )?;
    if let Some(cell) = out_cell {
        for edge in &node.outputs {
            if matches!(env.ctx.index.val_dtypes().get(&edge.val), None | Some(DType::F32)) {
                env.insert_val(edge.val, TypedVal::F32(cell));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::QuantAccumulationAdmission;
    use crate::ptx::{PtxArch, PtxEmitter};
    use seismic_loop_ir::{SymExpr, WorkDomainId};
    use seismic_operand::{
        derive_recipes, BackendTarget, MmaElem, MmaSpec, OperandFormat, TargetCapabilities,
    };
    use seismic_schedule::{
        derive_tile_pipeline_spec, AccessMode, CodeWordSchedule, ExecutionMapping,
        MultiRowWarpMapping, ResultEdge, ScheduledGraph, ScheduledNode, ScheduledNodeKind,
        SegmentedContractSlice, TargetContext, TargetPhysics, ValueResidency, WarpRowLayout,
    };

    /// `ms9cv2 #1`: `QuantizedInt8GroupFold` (`decode_quantized_tile_to_smem_s8`)
    /// must reject statically pitched quantized `b_tensor` views fail-closed
    /// while still accepting pitched dense `a_tensor` and pitched output views.
    #[test]
    fn ms9cv2_1_quantized_int8_group_fold_rejects_pitched_b_allows_pitched_a_and_out() {
        let mma = MmaSpec {
            m: 16,
            n: 8,
            k: 32,
            a: MmaElem::S8,
            b: MmaElem::S8,
            acc: MmaElem::S32,
            block_scaled: false,
        };
        let f16_fmt = OperandFormat::from_registry_name("f16").unwrap();
        let q8_fmt = OperandFormat::from_registry_name("gguf_q8_0").unwrap();
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 80,
                has_nvfp4_mma: false,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 16,
        };
        let a_recipe = derive_recipes(&f16_fmt, caps).into_iter().next().unwrap();
        let b_recipe = derive_recipes(&q8_fmt, caps)
            .into_iter()
            .find(|r| r.mma() == Some(mma))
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
        let target = TargetContext {
            name: "sm86-test".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 99 * 1024,
            max_smem_bytes_per_sm: 99 * 1024,
            max_regs_per_thread: 256,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![mma],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let pipeline = derive_tile_pipeline_spec(
            &graph,
            [64, 1, 1],
            &target,
            caps,
            &TargetPhysics::reference_for_tests(),
        )
        .expect("derive QuantizedInt8GroupFold TilePipelineSpec");

        let make_ctx = |a_stride0: i64, b_stride0: i64, c_stride0: i64| {
            let mut ctx = LoweringContext::default();
            ctx.policy.admit = seismic_loop_ir::AdmitContract::Standard;
            ctx.policy.quant_accum_admission = QuantAccumulationAdmission::QuantizedActI8;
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
        let err = lower_contract(&ptx_bad, &node, &recipes, 16, 16, 32, 1, false, false, &env_bad)
            .expect_err("ms9cv2 #1: pitched quantized B must fail closed");
        assert!(
            err.contains("contiguous unpitched rank-2 strides"),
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
        lower_contract(&ptx_ok, &node, &recipes, 16, 16, 32, 1, false, false, &env_ok)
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
        with_segmented_contract_dispatch(&ptx1, &dummy_node, &[], &env1, |_b| {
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
        for _ in 0..2 {
            with_segmented_contract_dispatch(&ptx2, &dummy_node, &[], &env2, |_b| {
                let m = env2.state.borrow();
                let mrw = m.multi_row_warp_mapping.as_ref().unwrap();
                seen_logical_ns.push(mrw.logical_n.clone());
                assert!(
                    mrw.segments.is_empty(),
                    "inner body must see non-segmented view for current sibling"
                );
                Ok(())
            })
            .expect("segmented dispatch");
        }
        assert_eq!(
            seen_logical_ns,
            vec![SymExpr::Const(5), sum_ab],
            "ms9cv2 #2: sibling 0 must keep exact output width 5 (not weight 8) and sibling 1 must keep Add(a, b)"
        );
        // A 3rd sibling must fail closed because only 2 segments were scheduled.
        assert!(
            with_segmented_contract_dispatch(&ptx2, &dummy_node, &[], &env2, |_| Ok(())).is_err(),
            "exhausted segments must fail closed"
        );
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

/// Generic split-plane 128-bit `ld.global.v4.u32` decode GEMV for `RowMajorSequential` +
/// `RowMajorContiguous` resident formats (`@rows16`), driven purely by `ResidentRowGeometry`.
///
/// Supports:
/// - `tile_n <= 1` or sub-warp blocks: all `block_dim_x` threads cooperate on row `ctaid_x`.
/// - `tile_n > 1` with multi-warp blocks (`block_dim_x % subgroup == 0`): each warp owns
///   `rows_per_warp = tile_n / warps_per_cta` independent rows with zero SMEM and zero
///   barriers, reusing `x_vec0..x_vec3` across all `rows_per_warp` rows in registers.
/// Decode one pair of 4-bit E2M1 nibbles (`pair_idx` in `0..4`, byte `pair_idx` of `packed_u32`:
/// low nibble -> `.x`, high nibble -> `.y`) into packed `F16x2`.
///
/// Resolve the contraction's exact source `k` loop domain `(start, end, step_sym, step)`
/// so non-zero `k` start and non-unit `k` step preserve `source_k = k_start + ordinal * k_step`
/// when indexing both operands. Falls back to `(0, k_lim, Const(1), 1)` when no in-scope
/// source `Stmt::For` is present.
pub(super) fn resolve_contract_k_domain<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    w_tensor: TensorId,
    x_tensor: TensorId,
    env: &LowerEnv<'_, B>,
) -> Result<(B::U32, B::U32, SymExpr, B::U32), String> {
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

/// Resolve contraction `K` extent from the actual source reduction `Stmt::For`
/// loop domain first (so grouped/sliced operands whose last tensor extent is
/// `G * K` never inflate `K`), falling back to `tensor_extents`, `k_extent`,
/// and `extent_params` only when no source reduction loop is present.
/// Returns `true` when any source reduction `Stmt::For` of `node` has a
/// non-zero `start` or non-unit `step`. Packed quantized contraction fast paths
/// address packed blocks from zero-based unit-step `k` and must decline such loops.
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

pub(super) fn contract_has_nonstandard_k_domain<B: SimtBuilder>(
    node: &ScheduledNode,
    env: &LowerEnv<'_, B>,
) -> bool {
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

pub(super) fn resolve_contract_k_lim<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    w_tensor: TensorId,
    x_tensor: TensorId,
    env: &LowerEnv<'_, B>,
) -> Result<(B::U32, Option<u32>), String> {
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

/// Resolve contraction N extent (output columns / weight rows) when known from
/// `LoweringContext`, operand/output `tensor_extents`, or `extent_params`.
pub(super) fn resolve_contract_n_lim<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    w_tensor: TensorId,
    env: &LowerEnv<'_, B>,
) -> Result<Option<B::U32>, String> {
    if let Some(n) = env.ctx.abi.n_extent {
        return Ok(Some(b.const_u32(n)));
    }
    if let Some(exts) = env.ctx.abi.tensor_extents.get(&w_tensor) {
        if exts.len() >= 2 {
            let n_ext = &exts[exts.len() - 2];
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

/// Per-operand independent group/row/col base offsets extracted from a
/// contraction's `Stmt::Load` (`A`, `B`) and `Stmt::Store` (`C`) index
/// expressions (e.g. `A[r, k]`, `W[c, g * K + k]`, `C[r, g * N + c]`).
pub(super) struct ContractOperandOffsets<B: SimtBuilder> {
    pub(super) x_batch_elem_off: Option<B::U64>,
    pub(super) x_row_base: Option<B::U32>,
    pub(super) x_col_base: Option<B::U32>,
    pub(super) w_batch_elem_off: Option<B::U64>,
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
    out_tensor: Option<TensorId>,
    out_batch: Vec<&'a PureExpr>,
    out_row_base: Option<&'a PureExpr>,
    out_col_base: Option<&'a PureExpr>,
    lets: HashMap<ValId, &'a PureExpr>,
}

fn extract_additive_base_expr<'a>(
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

fn eval_pure_expr_with_lets_u32<B: SimtBuilder>(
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
    node: &ScheduledNode,
    w_tensor: TensorId,
    x_tensor: TensorId,
    ctx: &'a LoweringContext,
) -> ContractOperandOffsetExprs<'a> {
    let mut lets: HashMap<ValId, &'a PureExpr> = HashMap::new();
    for stmt in ctx.index.source_stmts().values() {
        if let Stmt::Let { dst, expr, .. } = stmt {
            lets.insert(*dst, expr);
        }
    }
    let out_edge = node.outputs.iter().find_map(|edge| match edge.residency {
        ValueResidency::Global(t) => Some((edge.val, t)),
        _ => None,
    });
    let out_tensor = out_edge.map(|(_, t)| t);
    let mut res = ContractOperandOffsetExprs {
        x_batch: Vec::new(),
        x_row_base: None,
        x_col_base: None,
        w_batch: Vec::new(),
        w_row_base: None,
        w_col_base: None,
        out_tensor,
        out_batch: Vec::new(),
        out_row_base: None,
        out_col_base: None,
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
    if let Some((out_val, out_t)) = out_edge {
        fn expr_is_direct_val(
            expr: &PureExpr,
            target_val: ValId,
            lets: &HashMap<ValId, &PureExpr>,
            depth: usize,
        ) -> bool {
            if depth >= 16 {
                return false;
            }
            match expr {
                PureExpr::Val(v) => {
                    *v == target_val
                        || lets
                            .get(v)
                            .is_some_and(|e| expr_is_direct_val(e, target_val, lets, depth + 1))
                }
                PureExpr::Cast { arg, .. } | PureExpr::RoundTo { arg, .. } => {
                    expr_is_direct_val(arg, target_val, lets, depth + 1)
                }
                _ => false,
            }
        }
        // Bind strictly from this contraction's own statements first, or otherwise
        // from the unique `Stmt::Store` to `out_t` whose stored value is directly
        // `out_val` (never grabbing an unrelated contraction's `Store` to `out_t`).
        let mut matched_store_indices: Option<&'a [PureExpr]> = None;
        for sid in stmts {
            if let Some(Stmt::Store {
                tensor,
                indices,
                value,
                ..
            }) = ctx.index.source_stmts().get(sid)
            {
                if *tensor == out_t && expr_is_direct_val(value, out_val, &res.lets, 0) {
                    matched_store_indices = Some(indices);
                    break;
                }
            }
        }
        if matched_store_indices.is_none() {
            let mut candidates: Vec<(StmtId, &'a [PureExpr])> = ctx
                .index.source_stmts()
                .iter()
                .filter_map(|(&sid, stmt)| match stmt {
                    Stmt::Store {
                        tensor,
                        indices,
                        value,
                        ..
                    } if *tensor == out_t && expr_is_direct_val(value, out_val, &res.lets, 0) => {
                        Some((sid, indices.as_slice()))
                    }
                    _ => None,
                })
                .collect();
            candidates.sort_by_key(|(sid, _)| sid.0);
            if let Some((_, indices)) = candidates.first() {
                matched_store_indices = Some(indices);
            }
        }
        if let Some(indices) = matched_store_indices {
            if indices.len() >= 3 && res.out_batch.is_empty() {
                res.out_batch = indices[..indices.len() - 2].iter().collect();
            }
            if indices.len() >= 2 && res.out_row_base.is_none() {
                res.out_row_base =
                    extract_additive_base_expr(&indices[indices.len() - 2], &res.lets, None);
            }
            if !indices.is_empty() && res.out_col_base.is_none() {
                res.out_col_base =
                    extract_additive_base_expr(&indices[indices.len() - 1], &res.lets, None);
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
            .and_then(|def| eval_pure_expr_const_u32(def, lets, depth + 1)),
        PureExpr::Binary { op, lhs, rhs, .. } => {
            let l = eval_pure_expr_const_u32(lhs, lets, depth + 1)?;
            let r = eval_pure_expr_const_u32(rhs, lets, depth + 1)?;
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
    divisor: u32,
    depth: usize,
) -> bool {
    if divisor <= 1 {
        return true;
    }
    if depth >= 16 {
        return false;
    }
    if let Some(c) = eval_pure_expr_const_u32(expr, lets, depth) {
        return c % divisor == 0;
    }
    match expr {
        PureExpr::Val(v) => lets
            .get(v)
            .is_some_and(|def| expr_proven_multiple_of_u32(def, lets, divisor, depth + 1)),
        PureExpr::Cast { arg, .. } => expr_proven_multiple_of_u32(arg, lets, divisor, depth + 1),
        PureExpr::Binary { op, lhs, rhs, .. } => match op {
            PureBinaryOp::Mul => {
                expr_proven_multiple_of_u32(lhs, lets, divisor, depth + 1)
                    || expr_proven_multiple_of_u32(rhs, lets, divisor, depth + 1)
            }
            PureBinaryOp::Add | PureBinaryOp::Sub => {
                expr_proven_multiple_of_u32(lhs, lets, divisor, depth + 1)
                    && expr_proven_multiple_of_u32(rhs, lets, divisor, depth + 1)
            }
            PureBinaryOp::Shl if divisor.is_power_of_two() => {
                eval_pure_expr_const_u32(rhs, lets, depth + 1)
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
        Some(ex) => expr_proven_multiple_of_u32(ex, &e.lets, divisor, 0),
    }
}

pub(super) fn can_use_e2m1_fast_offsets<B: SimtBuilder>(
    node: &ScheduledNode,
    w_tensor: TensorId,
    x_tensor: TensorId,
    is_resident_mma16_fp4: bool,
    env: &LowerEnv<'_, B>,
) -> bool {
    let e = collect_contract_operand_offset_exprs(node, w_tensor, x_tensor, env.ctx);
    if e.w_col_base.is_some() || !e.w_batch.is_empty() || e.x_col_base.is_some() {
        return false;
    }
    if is_resident_mma16_fp4 {
        if let Some(w_off) = e.w_row_base {
            if !expr_proven_multiple_of_u32(w_off, &e.lets, 16, 0) {
                return false;
            }
        }
    }
    true
}

pub(super) fn resolve_contract_operand_offsets<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    w_tensor: TensorId,
    x_tensor: TensorId,
    env: &LowerEnv<'_, B>,
) -> Result<ContractOperandOffsets<B>, String> {
    let e = collect_contract_operand_offset_exprs(node, w_tensor, x_tensor, env.ctx);
    let eval_opt = |expr: Option<&PureExpr>| -> Result<Option<B::U32>, String> {
        match expr {
            Some(ex) => Ok(Some(eval_pure_expr_with_lets_u32(b, ex, &e.lets, env, 0)?)),
            None => Ok(None),
        }
    };
    let out_batch_elem_off = match e.out_tensor {
        Some(out_t) => eval_batch_elem_offset(b, out_t, &e.out_batch, &e.lets, env)?,
        None => None,
    };
    let w_row_base_const = match e.w_row_base {
        None => Some(0),
        Some(ex) => eval_pure_expr_const_u32(ex, &e.lets, 0),
    };
    Ok(ContractOperandOffsets {
        x_batch_elem_off: eval_batch_elem_offset(b, x_tensor, &e.x_batch, &e.lets, env)?,
        x_row_base: eval_opt(e.x_row_base)?,
        x_col_base: eval_opt(e.x_col_base)?,
        w_batch_elem_off: eval_batch_elem_offset(b, w_tensor, &e.w_batch, &e.lets, env)?,
        w_row_base: eval_opt(e.w_row_base)?,
        w_row_base_const,
        w_col_base: eval_opt(e.w_col_base)?,
        out_batch_elem_off,
        out_row_base: eval_opt(e.out_row_base)?,
        out_col_base: eval_opt(e.out_col_base)?,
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
                let row_axis = rank.and_then(|r| (r >= 2).then_some(r - 2));
                if let Some(&w) = row_axis.and_then(|ax| env.ctx.abi.stride_params.get(&(t, ax))) {
                    Some(SimtVal64::U64(b.load_param_u64(w)))
                } else if let Some(expr) = env
                    .ctx
                    .abi
                    .tensor_strides
                    .get(&t)
                    .and_then(|s| (s.len() >= 2).then(|| &s[s.len() - 2]))
                    .filter(|e| sym_expr_in_scope(e, env))
                {
                    Some(eval_stride64(expr)?)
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

