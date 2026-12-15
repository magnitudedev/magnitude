//! Single-owner vertical provider for `ScheduledOpKind::{Contract, Map, IndexedAccess}`.
//!
//! Consumes ONLY the frozen Stage 1 interfaces:
//! - [`ValEquiv`] / [`ProofObligation`] (`planning::region_compose`)
//! - [`DeviceSpec`] / [`ResourceGraph`] (`seismic_operand` / `physics`)
//! - [`solve_launch_local_layout`] / [`LocalTempRequest`] (`scratch`)
//! - [`evaluate_physical_candidates`] (`planner`)
//! - [`synthesize_plane_access_recipes`] / [`derive_bind_requirements_for_selected_plans`] (`seismic_operand::recipe`)
//! - [`evaluate_narrowing_admission_with_floors`] (`seismic_operand::views`)
//! - [`DeviceSpec::limits`] (per-axis launch limits)
//!
//! ZERO private SMEM allocators, ZERO duplicate legality checks, ZERO 1-element CTAs.

use seismic_lang::precision::{DeclaredProvenance, ObservableTarget, PrecisionContract};
use seismic_lang::registry::representation_info;
use seismic_lang::types::DType;
use seismic_lang::program::ExactFloorSet;
use seismic_loop_ir::compute::{ContractAxis, ContractOperand, ContractSpec};
use seismic_loop_ir::{AxisId, PhysicalView, PureExpr, StorageId, SymExpr, TensorId};
use seismic_operand::recipe::{
    derive_bind_requirements_for_selected_plans, derive_exact_recipe,
    derive_recipes_for_device_spec_for_role, MatrixAddressMapping, MatrixAtomSpec, MatrixElem,
    MatrixOperandDemand, MatrixOperandLoaderConstraint, MatrixOperandRole, OperandFamilySpec,
    PlaneAccessRecipe, PlaneSynthesisContext, SelectedPlanePlan, StagingMode,
    synthesize_plane_access_recipes,
};
#[cfg(test)]
use seismic_operand::recipe::MatrixAtomScope;
use seismic_operand::views::{
    evaluate_narrowing_admission_with_floors, NarrowingAdmissionReport, NarrowingRangeProof,
    NarrowingTarget,
};
use seismic_operand::{
    BindRequirement, DeviceSpec, DialectVersionFloor, ExecutableOperandRecipe,
    LaunchResourceRequest, OperandFormat, OperandView, RegisterDemand,
};

use crate::planner::{
    CandidateEligibility, DagMaterializationEdge, EventDemand, InstructionDemand, MissingServiceRates,
    PhysicalCandidateSpec,
};
use crate::scratch::{
    solve_launch_local_layout, DerivedFence, LaunchLocalSmemLayout, LocalLayoutSolveResult,
    LocalTempRequest, ParticipantKind, ValueReplicationScope,
};
use crate::planning::plan_graph::{
    ContractAxes, ContractAxisRole, IndexedAccessCollisionLaw, ScheduledIndexedAccess, ScheduledMap,
};
use crate::planning::providers::{
    build_parametric_split_family, linear_thread_capacity, mark_frontier_symbolic,
    score_alternative_locally, singleton_family_from_frontier, whole_subgroups_per_cta,
    ContinuationSignature, ContractMapPayload, ContractMmaRealization, ContractMrwRealization,
    ContractSplit, EffectBarrierContract, ExecutableAlternative, ExecutionPhaseSpec,
    Extent, ExtentProbe, FamilyFrontier, FeasibleFrontier, FrontierAlternative, FrontierCut,
    LaunchScratch, ProviderPlanContext, TypedOpExecutionPayload,
};
use crate::planning::region_compose::{eval_sym_with, ProofObligation, ValEquiv};
use crate::{
    compute_operand_stage_smem_layout, AccessMode, BatchedRank3ContractLayout, CodeWordSchedule,
    CtaSwizzlePolicy, EpilogueFusionPolicy, ExecutionMapping, InlineDequantStage, ContractionMap,
    MultiRowWarpMapping, PhysicalOperandSmemKind, PhysicalOperandSmemQuery, TileAsyncLoadKind,
    TilePipelineSpec, WarpRoleSplit, WarpRowLayout,
};

/// Canonical CTA-local SMEM slot names and alignments shared across schedule
/// providers (`planning::providers::contract_map`, `operand_stage`) and codegen
/// lowering (`lower::contract_pipeline`).
pub const SMEM_SLOT_MMA_STAGE_A: &str = "mma_stage_a";
pub const SMEM_SLOT_MMA_STAGE_A_CODE: &str = "mma_stage_a_code";
pub const SMEM_SLOT_MMA_STAGE_A_SCALE: &str = "mma_stage_a_scale";
pub const SMEM_SLOT_MMA_STAGE_B: &str = "mma_stage_b";
pub const SMEM_SLOT_MMA_STAGE_B_CODE: &str = "mma_stage_b_code";
pub const SMEM_SLOT_MMA_STAGE_B_SCALE: &str = "mma_stage_b_scale";
pub const SMEM_SLOT_MMA_EPILOGUE_C: &str = "mma_epilogue_c";

pub const SMEM_SLOT_PIPELINE_A_CODE: &str = "a_code";
pub const SMEM_SLOT_PIPELINE_B_CODE: &str = "b_code";
pub const SMEM_SLOT_PIPELINE_A_SCALE: &str = "a_scale";
pub const SMEM_SLOT_PIPELINE_B_SCALE: &str = "b_scale";
pub const SMEM_SLOT_PIPELINE_MBAR_FULL: &str = "mbar_full";
pub const SMEM_SLOT_PIPELINE_MBAR_EMPTY: &str = "mbar_empty";
pub const SMEM_SLOT_PIPELINE_S32_STAGE: &str = "s32_stage";
pub const SMEM_SLOT_PIPELINE_EPILOGUE_STAGE: &str = "epilogue_stage";
pub const SMEM_SLOT_PIPELINE_SG_STAGE: &str = "mma_sg_stage";

pub const SMEM_ALIGN_TMA_TILE: u32 = 128;
pub const SMEM_ALIGN_TMA_MBAR_FULL: u32 = 16;
pub const SMEM_ALIGN_TMA_MBAR_EMPTY: u32 = 8;

/// Diagnostic label for Contract, Map, and IndexedAccess alternatives.
pub const PROVIDER_NAME_CONTRACT_MAP: &str = "contract_map";

// ============================================================================
// Contraction classification & three-axis narrowing admission
// ============================================================================

/// Structural form of a [`ContractSpec`] classified directly from its axes,
/// operand access maps, and [`ValEquiv`] layout facts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContractForm {
    /// Standard 2D contraction `[M, K] x [N, K]`.
    Dense2D,
    /// Multi-axis contracting dimension (e.g. `attention_output` `[M, Q, W] x [D, Q*W]`).
    MultiAxisK {
        k_axis_count: usize,
        contiguous_k_proven: bool,
    },
    /// Batched rank-3+ contraction with direct batch-axis indexing (`[M, G, K] x [G, N, K]`).
    BatchedDirect { batch_rank: usize },
    /// Batched rank-3+ contraction with indirect table indexing (e.g. MoE
    /// `[B, T, K] x [placement[blocks[b]], N, K]`).
    BatchedIndirectMoe {
        batch_rank: usize,
        indirect_operand_is_rhs: bool,
    },
}

fn pure_expr_uses_indirect_val(expr: &PureExpr) -> bool {
    match expr {
        PureExpr::Val(_) => true,
        PureExpr::Const(_) | PureExpr::Axis(_) | PureExpr::Extent { .. } => false,
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => pure_expr_uses_indirect_val(arg),
        PureExpr::Math { args, .. } => args.iter().any(pure_expr_uses_indirect_val),
        PureExpr::Binary { lhs, rhs, .. } => {
            pure_expr_uses_indirect_val(lhs) || pure_expr_uses_indirect_val(rhs)
        }
        PureExpr::Fma { a, b, c, .. } => {
            pure_expr_uses_indirect_val(a)
                || pure_expr_uses_indirect_val(b)
                || pure_expr_uses_indirect_val(c)
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            pure_expr_uses_indirect_val(cond)
                || pure_expr_uses_indirect_val(then_val)
                || pure_expr_uses_indirect_val(else_val)
        }
    }
}

/// Classify a [`ContractSpec`] into 2D, multi-axis K, batched direct, or
/// batched indirect MoE using only its typed axes, access maps, and [`ValEquiv`].
pub fn classify_contract_form(spec: &ContractSpec, val_equiv: &ValEquiv) -> ContractForm {
    if !spec.batch_axes.is_empty() {
        let rhs_indirect = spec.rhs.access_map.iter().any(pure_expr_uses_indirect_val);
        let lhs_indirect = spec.lhs.access_map.iter().any(pure_expr_uses_indirect_val);
        if rhs_indirect || lhs_indirect {
            return ContractForm::BatchedIndirectMoe {
                batch_rank: spec.batch_axes.len(),
                indirect_operand_is_rhs: rhs_indirect,
            };
        }
        return ContractForm::BatchedDirect {
            batch_rank: spec.batch_axes.len(),
        };
    }
    if spec.k_axes.len() > 1 {
        let lhs_contig = val_equiv
            .layout_of(spec.lhs.tensor)
            .map_or(true, |f| f.contiguous);
        let rhs_contig = val_equiv
            .layout_of(spec.rhs.tensor)
            .map_or(true, |f| f.contiguous);
        return ContractForm::MultiAxisK {
            k_axis_count: spec.k_axes.len(),
            contiguous_k_proven: lhs_contig && rhs_contig,
        };
    }
    ContractForm::Dense2D
}

fn narrowing_target_for_matrix_elem(elem: MatrixElem) -> Option<NarrowingTarget> {
    match elem {
        MatrixElem::F16 => Some(NarrowingTarget::F16),
        MatrixElem::BF16 => Some(NarrowingTarget::Bf16),
        MatrixElem::TF32 => Some(NarrowingTarget::Tf32),
        MatrixElem::S8 | MatrixElem::U8 => Some(NarrowingTarget::I8),
        MatrixElem::NvFp4
        | MatrixElem::MxFp4
        | MatrixElem::MxFp8
        | MatrixElem::F8E4M3
        | MatrixElem::F8E5M2 => Some(NarrowingTarget::Fp4),
        MatrixElem::F32 | MatrixElem::S32 | MatrixElem::U32 => None,
    }
}

fn payload_mma_target_for_atom(atom: &MatrixAtomSpec) -> NarrowingTarget {
    narrowing_target_for_matrix_elem(atom.a)
        .or_else(|| narrowing_target_for_matrix_elem(atom.b))
        .unwrap_or(NarrowingTarget::Tf32)
}

/// Discharge precision, narrowing admission, range-proof, and storage-capability
/// obligations for ONE operand side (`LhsA -> atom.a` or `RhsB -> atom.b`) of an
/// already-enumerated [`MatrixAtomSpec`] candidate directly against [`DeviceSpec`].
#[allow(clippy::too_many_arguments)]
fn evaluate_matrix_side_admission(
    role: MatrixOperandRole,
    fmt: &OperandFormat,
    recipe: &ExecutableOperandRecipe,
    target_elem: MatrixElem,
    accum_dtype: DType,
    device_spec: &DeviceSpec,
    precision: &PrecisionContract,
    exact_floors: &ExactFloorSet,
    site_exact_floor: bool,
    observable: Option<&ObservableTarget>,
    provenance: &DeclaredProvenance,
    range_proof: NarrowingRangeProof,
) -> Result<Option<NarrowingAdmissionReport>, String> {
    if matches!(
        recipe.view(),
        OperandView::DirectNative(MatrixElem::F16 | MatrixElem::BF16)
    ) && !device_spec.capabilities().storage.storage_buffer_16bit
    {
        return Err(format!(
            "{role:?} direct-native {target_elem:?} requires storage_buffer_16bit"
        ));
    }

    // Native full-precision / integer / exact-coded / native block-scaled operands
    // undergo zero lossy narrowing.
    if matches!(
        target_elem,
        MatrixElem::F32 | MatrixElem::S32 | MatrixElem::U32
    ) {
        return Ok(None);
    }
    // An exact code conversion of stored integer weights does not certify
    // quantization of dense floating-point activations into the same code.
    if matches!(target_elem, MatrixElem::S8 | MatrixElem::U8)
        && !matches!(fmt.kind(), seismic_lang::registry::RepresentationKind::Dense(_))
        && matches!(
            recipe.view(),
            OperandView::DirectNative(MatrixElem::S8 | MatrixElem::U8)
                | OperandView::ExactSignedI8 { .. }
        )
    {
        return Ok(None);
    }
    if target_elem.is_block_scaled()
        && matches!(recipe.view(), OperandView::DirectNative(e) if e == target_elem)
    {
        return Ok(None);
    }

    let Some(narrow_target) = narrowing_target_for_matrix_elem(target_elem) else {
        return Ok(None);
    };

    let has_bind_f16_witness = recipe
        .bind_requirements()
        .contains(&BindRequirement::DecodedWeightFitsF16);

    let (src_dtype, range_proven) = match fmt.kind() {
        seismic_lang::registry::RepresentationKind::Dense(dt) => {
            let proven = match role {
                MatrixOperandRole::LhsA => match (*dt, narrow_target) {
                    (DType::BF16 | DType::F32, NarrowingTarget::F16) => {
                        range_proof.activation_range_proven
                    }
                    _ => true,
                },
                MatrixOperandRole::RhsB => match (*dt, narrow_target) {
                    (DType::BF16 | DType::F32, NarrowingTarget::F16) => range_proof.weight_fits_f16,
                    _ => true,
                },
            };
            (*dt, proven)
        }
        _ => {
            let proven = match narrow_target {
                NarrowingTarget::F16 => {
                    fmt.decoded_range_fits_f16()
                        || range_proof.weight_fits_f16
                        || has_bind_f16_witness
                }
                _ => true,
            };
            (accum_dtype, proven)
        }
    };

    let report = evaluate_narrowing_admission_with_floors(
        src_dtype,
        narrow_target,
        precision,
        exact_floors,
        site_exact_floor,
        observable,
        provenance,
        true,
        range_proven,
        None,
    );
    if !report.numerically_admissible {
        return Err(format!(
            "{role:?} narrowing {src_dtype:?} -> {target_elem:?} rejected (range_req={})",
            report.range_proof_required
        ));
    }
    Ok(Some(report))
}

// ============================================================================
// Shared symbolic extent & grid legalization helpers
// ============================================================================

fn resolve_axes_bound(axes: &[ContractAxis], val_equiv: &ValEquiv) -> Extent {
    if axes.is_empty() {
        return Extent::exact_value(1);
    }
    Extent::product(
        axes.iter()
            .map(|ax| Extent::from_sym_expr(&ax.extent, val_equiv)),
    )
}

fn local_price(
    alternative: &ExecutableAlternative,
    device: &DeviceSpec,
    priced: bool,
) -> Result<f64, String> {
    if priced {
        score_alternative_locally(alternative, device)
    } else {
        Ok(f64::INFINITY)
    }
}

impl ContractAxes {
    /// Resolve the same symbol consistently in every view, including
    /// permuted, flattened and packed views. An unresolved factor makes
    /// the whole expression structural, even if every other factor is served.
    fn cost_extent(
        &self,
        ctx: &ProviderPlanContext<'_>,
        expr: &SymExpr,
        bound: Extent,
        standalone_role: Option<ContractAxisRole>,
    ) -> ExtentProbe {
        if bound.exact().is_some() {
            return bound.probe(None);
        }
        let structural = std::cell::Cell::new(false);
        let estimated = eval_sym_with(expr, &|leaf| {
            let symbol = match leaf {
                SymExpr::Param(id) => {
                    if let Some(value) = ctx.val_equiv.known_const_of(*id) {
                        return Some(value);
                    }
                    SymExpr::Param(ctx.val_equiv.canonical_val(*id))
                }
                _ => leaf.clone(),
            };
            // Standalone contraction requests have no graph. Only the entire
            // axis can inherit its role, never an arbitrary factor of it.
            let role = self
                .roles
                .get(&symbol)
                .copied()
                .or((leaf == expr).then_some(standalone_role).flatten());
            let interval = Extent::from_sym_expr(leaf, ctx.val_equiv);
            let served = self.batch_rows.filter(|_| role == Some(ContractAxisRole::Rows));
            let probe = interval.probe(served.map(u64::from));
            if probe.priced().is_none() {
                structural.set(true);
            }
            Some(probe.point())
        });
        match estimated {
            Some(point) if structural.get() => bound.structural_probe(point),
            served => bound.probe(served),
        }
    }
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Proven positive divisor of a [`SymExpr`] derived strictly from static constants
/// and [`ValEquiv::divisibility_of`] (returns `1` when unproven — fail-closed).
fn sym_expr_proven_divisibility(expr: &SymExpr, val_equiv: &ValEquiv) -> u64 {
    match expr.simplify() {
        SymExpr::Const(c) if c > 0 => c as u64,
        SymExpr::Param(vid) => val_equiv.divisibility_of(vid).unwrap_or(1).max(1),
        SymExpr::Mul(a, b) => {
            let da = sym_expr_proven_divisibility(&a, val_equiv);
            let db = sym_expr_proven_divisibility(&b, val_equiv);
            da.saturating_mul(db).max(1)
        }
        SymExpr::Add(a, b) => {
            let da = sym_expr_proven_divisibility(&a, val_equiv);
            let db = sym_expr_proven_divisibility(&b, val_equiv);
            gcd_u64(da, db).max(1)
        }
        _ => 1,
    }
}

/// Proven positive divisor of the product of contraction axes.
fn resolve_axes_divisibility(axes: &[ContractAxis], val_equiv: &ValEquiv) -> u64 {
    if axes.is_empty() {
        return 1;
    }
    axes.iter().fold(1u64, |acc, ax| {
        acc.saturating_mul(sym_expr_proven_divisibility(&ax.extent, val_equiv))
            .max(1)
    })
}

fn sym_product_expr(axes: &[ContractAxis]) -> SymExpr {
    let mut iter = axes.iter();
    let Some(first) = iter.next() else {
        return SymExpr::Const(1);
    };
    let mut acc = first.extent.clone();
    for ax in iter {
        acc = SymExpr::Mul(Box::new(acc), Box::new(ax.extent.clone()));
    }
    acc
}

fn make_known_intervals_fn<'a>(
    val_equiv: &'a ValEquiv,
) -> impl Fn(&SymExpr) -> Option<(u64, u64)> + 'a {
    move |expr: &SymExpr| match expr.simplify() {
        SymExpr::Const(c) if c >= 0 => Some((c as u64, c as u64)),
        SymExpr::Param(vid) => {
            if let Some(c) = val_equiv.known_const_of(vid) {
                Some((c, c))
            } else if let Some((lo, Some(hi))) = val_equiv.bounds_of(vid) {
                Some((lo.unwrap_or(1), hi))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn repr_to_operand_format(repr: seismic_lang::ids::RepresentationId) -> Result<OperandFormat, String> {
    let info = representation_info(repr);
    OperandFormat::from_registry_name(info.name)
}

/// A matching store needs no conversion through shared memory. Backends
/// with opaque fragments may still require subgroup staging.
pub fn mma_direct_store_matches_out_dtype(acc: MatrixElem, out_dtype: DType) -> bool {
    matches!(
        (acc, out_dtype),
        (MatrixElem::F32, DType::F32)
            | (MatrixElem::F16, DType::F16)
            | (MatrixElem::BF16, DType::BF16)
            | (MatrixElem::S32, DType::I32)
    )
}

pub fn mma_converting_store_supported(acc: MatrixElem, out_dtype: DType) -> bool {
    matches!(
        (acc, out_dtype),
        (MatrixElem::F32, DType::F16 | DType::BF16)
            | (MatrixElem::F16 | MatrixElem::BF16, DType::F32)
            | (MatrixElem::F16, DType::BF16)
            | (MatrixElem::BF16, DType::F16)
    )
}

/// One padded accumulator fragment per subgroup owning work. A subgroup
/// reuses its own slot after each masked scatter. The slot aliases operand
/// staging only across the collective K-loop to epilogue handoff.
pub fn mma_conversion_stage_bytes(
    spec: &MatrixAtomSpec, owners: crate::MmaFragmentOwnership,
) -> (u32, u32) {
    let stride = spec.m * spec.n * MatrixAtomSpec::elem_min_bytes(spec.acc);
    let stride = stride.next_multiple_of(16);
    (stride, stride * owners.active_subgroups())
}

/// Single-owner per-op accumulator precision admission for `TensorCoreMma`.
///
/// Separate from emitter ISA support:
/// - Narrow float accumulators (`F16` / `BF16`) are illegal when `F32` is demanded.
/// - `MatrixElem::S32` is admitted for `DType::F32` ONLY when `b_dequant` is a
///   proven `InlineDequantStage::QuantizedInt8GroupFold` whose per-group S32
///   partial magnitude is within the exact S32 / i23 bound (never bare
///   `InlineDequantStage::None` wholesale `S32` substitution).
/// - `MatrixElem::S32` is directly admitted for integer `DType::I32 | DType::U32`
///   accumulation demands.
fn mma_accumulator_admitted(
    accum_dtype: DType,
    mma_acc: MatrixElem,
    b_dequant: &InlineDequantStage,
) -> bool {
    let has_proven_s32_to_f32_fold = match *b_dequant {
        InlineDequantStage::QuantizedInt8GroupFold {
            group_elems,
            s32_fold_in_registers,
            ..
        } => InlineDequantStage::quantized_int8_group_fold_within_s32_bound(
            group_elems,
            s32_fold_in_registers,
        ),
        _ => false,
    };
    match (accum_dtype, mma_acc) {
        (DType::F32, MatrixElem::F32) => true,
        (DType::F32, MatrixElem::S32) => has_proven_s32_to_f32_fold,
        (DType::F16, MatrixElem::F16 | MatrixElem::F32) => true,
        (DType::BF16, MatrixElem::BF16 | MatrixElem::F32) => true,
        (DType::I32 | DType::U32, MatrixElem::S32) => true,
        _ => false,
    }
}

pub(in crate::planning) fn dtype_bytes(dt: DType) -> u32 {
    match dt {
        DType::Bool => 1,
        DType::F16 | DType::BF16 => 2,
        DType::F32 | DType::U32 | DType::I32 => 4,
        DType::U64 => 8,
    }
}

fn gcd_u32_local(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

fn synth_ctx_for_tensor_device_spec(
    spec: &DeviceSpec,
    tensor: TensorId,
    rank: usize,
    val_equiv: &ValEquiv,
) -> PlaneSynthesisContext {
    // Missing or zero `ValEquiv` facts MUST NOT establish 16-byte alignment:
    // fall back conservatively to 1-byte alignment unless proven by `ValEquiv`.
    let proven_align_bytes = match val_equiv.layout_of(tensor) {
        Some(fact) if fact.origin_align_bytes > 0 => {
            if rank >= 2 && fact.pitch_align_bytes > 0 {
                gcd_u32_local(fact.origin_align_bytes, fact.pitch_align_bytes)
            } else {
                fact.origin_align_bytes
            }
        }
        _ => 1,
    };
    PlaneSynthesisContext::from_device_spec(spec, proven_align_bytes)
}

/// Logical lane payload in 32-bit words. Only the loaded function establishes
/// physical register occupancy, including any overlap with the epilogue.
fn lane_words(elements: u32, elem_bytes: u32) -> u32 {
    elements.saturating_mul(elem_bytes.div_ceil(4))
}

/// Derive the single-owner [`ContractionMap`] directly from `ContractSpec`'s
/// actual axes, operand ranks, and access maps (never hardcoding rank-2 defaults
/// for rank-3 batched or flattened-K contractions).
#[allow(clippy::too_many_arguments)]
fn derive_contraction_map_for_spec(
    spec: &ContractSpec,
    lhs_rank: usize,
    rhs_rank: usize,
    is_batched_rank3: bool,
    is_multi_axis_k_3x2: bool,
    logical_m: &SymExpr,
    logical_n: &SymExpr,
    logical_k: &SymExpr,
) -> Result<ContractionMap, String> {
    let origins = if !is_batched_rank3 && !is_multi_axis_k_3x2 {
        let ([], [m], [n], [k]) = (
            spec.batch_axes.as_slice(), spec.m_axes.as_slice(),
            spec.n_axes.as_slice(), spec.k_axes.as_slice(),
        ) else {
            return Err("matrix tiles require one M, N and K coordinate".into());
        };
        let base = |expr: &PureExpr, axis| {
            let coordinate = PureExpr::Axis(axis);
            if *expr == coordinate {
                return Ok(None);
            }
            if let PureExpr::Binary {
                op: seismic_loop_ir::PureBinaryOp::Add, lhs, rhs, dtype: DType::U32 | DType::I32,
            } = expr {
                for (ordinal, offset) in [(lhs, rhs), (rhs, lhs)] {
                    // The lift recovers unsigned loop coordinates in u32 address arithmetic.
                    let direct = **ordinal == coordinate || matches!(ordinal.as_ref(),
                        PureExpr::Cast { arg, from: DType::I32, to: DType::U32 }
                        if **arg == coordinate
                    );
                    if direct && [m, n, k].iter().all(|a| {
                        !pure_expr_references_axis(offset, a.axis)
                    }) {
                        return Ok(Some((**offset).clone()));
                    }
                }
            }
            Err(format!("unrepresentable matrix coordinate {expr:?} for {axis:?}"))
        };
        let matrix = |access: &[PureExpr], row| match access {
            [] => Ok((None, None)),
            [r, c] => Ok((base(r, row)?, base(c, k.axis)?)),
            _ => Err(format!("expected two matrix coordinates, got {access:?}")),
        };
        let (a_row, a_k) = matrix(&spec.lhs.access_map, m.axis)?;
        let (b_row, b_k) = matrix(&spec.rhs.access_map, n.axis)?;
        let origins = crate::ContractionOrigins { a_row, a_k, b_row, b_k };
        (origins != crate::ContractionOrigins::default()).then(|| Box::new(origins))
    } else {
        None
    };
    let a_is_reshaped_rank3 = is_multi_axis_k_3x2;
    let batched_rank3 = if is_batched_rank3 {
        let ([row], [batch], [col], [k]) = (
            spec.m_axes.as_slice(),
            spec.batch_axes.as_slice(),
            spec.n_axes.as_slice(),
            spec.k_axes.as_slice(),
        ) else {
            return Err("batched rank-3 contraction requires one row, group, column and K axis".into());
        };
        // Locate the row or column first. The other free coordinate is the
        // group selector even when it is indirect, as in B[N,expert(g),K].
        let grouped = |access: &[PureExpr], outer, indirect| {
            let axis = PureExpr::Axis;
            let (position, selector) = match access {
                [] => return Ok((0, None)),
                [first, second, last] if *last == axis(k.axis) && *second == axis(outer) =>
                    (0, first),
                [first, second, last] if *last == axis(k.axis) && *first == axis(outer) =>
                    (1, second),
                _ => return Err(format!("unsupported grouped contraction coordinates {access:?}")),
            };
            if *selector == axis(batch.axis) {
                Ok((position, None))
            } else if indirect && [row, col, k].iter().all(|a| {
                !pure_expr_references_axis(selector, a.axis)
            }) {
                Ok((position, Some(selector.clone())))
            } else {
                Err(format!("invalid or tile-varying group selector {selector:?}"))
            }
        };
        let (a_group_axis, _) = grouped(&spec.lhs.access_map, row.axis, false)?;
        let (b_group_axis, b_group_expr) = grouped(&spec.rhs.access_map, col.axis, true)?;
        let epilogue_output_axis = |axis: AxisId| -> Option<usize> {
            if let Some(pos) = spec.output_axis(axis) {
                return Some(pos);
            }
            if let Some(ep) = &spec.epilogue {
                if let Some(indices) = ep.body.stmts.iter().rev().find_map(|(_, stmt)| match stmt {
                    seismic_loop_ir::compute::Statement::Store { indices, .. } => Some(indices),
                    _ => None,
                }) {
                    return indices.iter().position(|e| *e == PureExpr::Axis(axis));
                }
                return spec.materialized_axes().position(|a| a.axis == axis);
            }
            None
        };
        let c_group_axis = match (
            epilogue_output_axis(row.axis),
            epilogue_output_axis(batch.axis),
            epilogue_output_axis(col.axis),
        ) {
            (Some(0), Some(1), Some(2)) => 1,
            (Some(1), Some(0), Some(2)) => 0,
            _ => return Err("unbound or unsupported batched contraction output coordinates".into()),
        };
        Some(BatchedRank3ContractLayout {
            batch_axis: batch.axis,
            a_group_axis,
            b_group_axis,
            c_group_axis,
            b_group_expr,
            cta_guards: Vec::new(),
        })
    } else {
        None
    };

    // A logical extent may be a strict prefix of a padded physical
    // dimension. Keep a reference to the actual view, even for dynamic K.
    let a_extent = |axis| SymExpr::Extent {
        tensor: spec.lhs.tensor,
        axis,
    };
    let b_extent = |axis| SymExpr::Extent {
        tensor: spec.rhs.tensor,
        axis,
    };
    let b_physical_n_axis = Some(batched_rank3.as_ref().map_or(0, |b| 1 - b.b_group_axis));
    let a_m_axis = batched_rank3
        .as_ref()
        .map_or(0, BatchedRank3ContractLayout::a_m_axis);
    Ok(ContractionMap {
        origins,
        output_body: None,
        logical_m: logical_m.clone(),
        logical_n: logical_n.clone(),
        logical_k: logical_k.clone(),
        k_start: SymExpr::Const(0),
        k_step: SymExpr::Const(1),
        a_tensor: spec.lhs.tensor,
        a_physical_m: Some(a_extent(a_m_axis)),
        a_physical_k: if a_is_reshaped_rank3 {
            None
        } else {
            Some(a_extent(lhs_rank - 1))
        },
        a_is_reshaped_rank3,
        b_tensor: spec.rhs.tensor,
        b_physical_n: b_physical_n_axis.map(b_extent),
        b_physical_n_axis,
        b_physical_k: Some(b_extent(rhs_rank - 1)),
        batched_rank3,
    })
}

fn push_unique_obligation(out: &mut Vec<ProofObligation>, ob: ProofObligation) {
    if !out.contains(&ob) {
        out.push(ob);
    }
}

fn push_unique_bind_req(
    out: &mut Vec<crate::TensorBindRequirement>,
    tensor: TensorId,
    requirement: BindRequirement,
) {
    let req = crate::TensorBindRequirement { tensor, requirement };
    if !out.contains(&req) {
        out.push(req);
    }
}

/// Legalize a 1D/ND element count into a thread-strided multi-thread CTA grid
/// respecting explicit `max_grid: [u32; 3]`. Never emits 1-element CTAs
/// on multi-thread targets, and derives `grid_strided` strictly from the proven
/// symbolic upper bound `total_bound.upper()` (never from placeholder cost estimates).
fn legalize_thread_strided_grid(
    total_bound: Extent,
    est_total_elems: u64,
    block_threads: u32,
    elems_per_thread: u32,
    max_grid: [u32; 3],
) -> ([u32; 3], bool) {
    let elems_per_cta = u64::from(block_threads.max(1))
        .saturating_mul(u64::from(elems_per_thread.max(1)))
        .max(1);
    let raw_ctas_est = est_total_elems.max(1).div_ceil(elems_per_cta).max(1);
    let max_x = u64::from(max_grid[0].max(1));
    // Grid-stride loop is required whenever the proven upper bound is unknown
    // (dynamically unbounded) OR exceeds the hardware grid X limit.
    let requires_grid_stride = match total_bound.upper() {
        None => true,
        Some(proven_hi) => proven_hi.max(1).div_ceil(elems_per_cta) > max_x,
    };
    if raw_ctas_est <= max_x {
        ([raw_ctas_est as u32, 1, 1], requires_grid_stride)
    } else {
        // Grid-stride loop: clamp CTA launch count within hardware grid limit.
        let capped_x = max_x.min(u64::from(u32::MAX)) as u32;
        ([capped_x, 1, 1], true)
    }
}

// ============================================================================
// Part 1: Contraction Vertical Provider (`propose_contract_frontier`)
// ============================================================================

/// Input request for [`propose_contract_frontier_for_device_spec`].
#[derive(Clone, Debug)]
pub struct ContractProviderRequest<'a> {
    /// Lexical context of the contraction, including outer parallel instances
    /// that may broadcast both operands.
    pub guards: &'a [crate::planning::plan_graph::ControlGuard],
    /// Typed graph roles shared by all operations in a region.
    pub contract_axes: &'a ContractAxes,
    /// Deprecated compatibility field retained for cross-crate call sites.
    /// Legality of dense activation i8 quantization is owned solely by
    /// `PrecisionContract` + `DeviceSpec`, and selection is owned solely by
    /// measured `DevicePhysics`.
    pub admit_quantized_act_i8: bool,
    pub origin: &'a str,
    pub spec: &'a ContractSpec,
    pub precision: &'a PrecisionContract,
    pub exact_floors: &'a ExactFloorSet,
    pub provenance: &'a DeclaredProvenance,
    pub range_proof: NarrowingRangeProof,
    pub lhs_storage: Option<StorageId>,
    pub rhs_storage: Option<StorageId>,
    /// Physical destination, when the contraction has a terminal store.
    /// A fissioned accumulator has its own dense representation.
    pub output: Option<(StorageId, seismic_lang::ids::RepresentationId)>,
}

/// Complete frontier output of [`propose_contract_frontier`].
///
/// Carries ZERO local winner authority: all non-dominated feasible alternatives
/// live in [`Self::frontier`] with full output layout, obligations, effects,
/// and per-launch payloads intact for global cut + layout search.
#[derive(Clone, Debug)]
pub struct ContractFrontierResult {
    pub frontier: FeasibleFrontier,
    pub plane_recipes: Vec<PlaneAccessRecipe>,
    pub form: ContractForm,
}

/// Complete compact family-based frontier output of
/// [`propose_contract_families_with_views`] and
/// [`propose_contract_families_for_device_spec`].
///
/// Emits O(1) [`crate::planning::family::RealizationFamily`] entries
/// (`Singleton` for MMA, AMX, direct MRW, exact serial; `Parametric` for
/// Split-K MRW) with ZERO eager per-`S` expansion.
#[derive(Clone, Debug)]
pub struct ContractFamiliesResult {
    pub frontier: FamilyFrontier,
    pub plane_recipes: Vec<PlaneAccessRecipe>,
    pub form: ContractForm,
}

struct SolvedCandidateBundle {
    alternative: ExecutableAlternative,
    local_layout: LaunchLocalSmemLayout,
    derived_fences: Vec<DerivedFence>,
    preserves_exact_order: bool,
}

struct ContractHardwareContext<'a> {
    lhs_synth_ctx: PlaneSynthesisContext,
    rhs_synth_ctx: PlaneSynthesisContext,
    max_grid: [u32; 3],
    max_smem_bytes_per_cta: u32,
    has_workgroup_smem: bool,
    supports_cp_async: bool,
    device_spec: &'a DeviceSpec,
    demand: Option<MatrixOperandDemand>,
}

#[allow(clippy::too_many_arguments)]
pub(in crate::planning) fn check_contract_launch_limits(
    device: &DeviceSpec,
    local_size: [u32; 3],
    static_smem_bytes_per_cta: u32,
    dynamic_smem_bytes_per_cta: u32,
    param_bytes: u32,
    regs_per_thread: u32,
    grid_dim: [u32; 3],
) -> Result<(), String> {
    let req = LaunchResourceRequest {
        local_size,
        static_smem_bytes_per_cta,
        dynamic_smem_bytes_per_cta,
        param_bytes,
        regs_per_thread: RegisterDemand::PreEmissionEstimate(regs_per_thread),
        grid_dim,
        buffer_alignment_bytes: None,
        requires_in_dispatch_host_poll: false,
        pinned_subgroup_size: None,
        require_full_subgroups: false,
    };
    device
        .check_launch_limits(&req)
        .map_err(|v| format!("DeviceSpec::check_launch_limits violation: {v}"))
}

/// Quote pointer and extent words for the selected contraction bindings.
/// Count a shared input or translated destination only once per launch.
/// Anonymous accumulator buffers have no binding to share.
pub(in crate::planning) fn compute_packed_abi_param_bytes<'a>(
    specs: impl IntoIterator<Item = &'a ContractSpec>,
) -> u32 {
    let mut ranks = std::collections::HashMap::<TensorId, usize>::new();
    let mut anonymous_words = 0usize;
    for spec in specs {
        for (operand, axes) in [(&spec.lhs, &spec.m_axes), (&spec.rhs, &spec.n_axes)] {
            let rank = if operand.access_map.is_empty() {
                spec.batch_axes.len() + axes.len() + spec.k_axes.len()
            } else {
                operand.access_map.len()
            };
            ranks.insert(operand.tensor, rank);
            for &plane in &operand.aux_planes {
                ranks.entry(plane).or_default();
            }
        }
        let rank = spec.batch_axes.len() + spec.m_axes.len() + spec.n_axes.len();
        let mut outputs = spec.outputs.len().max(1);
        if let Some(output) = spec.epilogue.as_ref().and_then(|ep| ep.output_tensor) {
            ranks.insert(output, rank);
            outputs -= 1;
        }
        anonymous_words += outputs * (1 + rank);
    }
    let words = anonymous_words + ranks.len() + ranks.values().sum::<usize>();
    u32::try_from(words).unwrap_or(u32::MAX).saturating_mul(8)
}

fn pure_expr_references_axis(expr: &PureExpr, target: AxisId) -> bool {
    match expr {
        PureExpr::Axis(ax) => *ax == target,
        PureExpr::Const(_) | PureExpr::Val(_) | PureExpr::Extent { .. } => false,
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => pure_expr_references_axis(arg, target),
        PureExpr::Math { args, .. } => args.iter().any(|a| pure_expr_references_axis(a, target)),
        PureExpr::Binary { lhs, rhs, .. } => {
            pure_expr_references_axis(lhs, target) || pure_expr_references_axis(rhs, target)
        }
        PureExpr::Fma { a, b, c, .. } => {
            pure_expr_references_axis(a, target)
                || pure_expr_references_axis(b, target)
                || pure_expr_references_axis(c, target)
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            pure_expr_references_axis(cond, target)
                || pure_expr_references_axis(then_val, target)
                || pure_expr_references_axis(else_val, target)
        }
    }
}

fn infer_loader_mapping(
    demand_mapping: Option<MatrixAddressMapping>,
    loader: &MatrixOperandLoaderConstraint,
) -> Option<MatrixAddressMapping> {
    if demand_mapping.is_some() {
        return demand_mapping;
    }
    if loader.allowed_mappings.len() == 1 {
        return Some(loader.allowed_mappings[0]);
    }
    None
}

/// Resolve the real physical pitch (stride-bearing) tensor axis for a contraction
/// operand given its `access_map`, `(batch_axes, outer_axes, k_axes)`, and
/// loader address mapping.
///
/// Never returns the innermost contiguous element axis; returns `None` for
/// rank < 2 tensors.
fn operand_physical_pitch_axis(
    operand: &ContractOperand,
    batch_axes: &[ContractAxis],
    outer_axes: &[ContractAxis],
    k_axes: &[ContractAxis],
    mapping: Option<MatrixAddressMapping>,
) -> Option<usize> {
    let is_col_major = matches!(mapping, Some(MatrixAddressMapping::ColumnMajor { .. }));
    if !operand.access_map.is_empty() {
        let rank = operand.access_map.len();
        if rank < 2 {
            return None;
        }
        let target_axes = if is_col_major { k_axes } else { outer_axes };
        if let Some(target_ax) = target_axes.last() {
            if let Some(idx) = operand
                .access_map
                .iter()
                .position(|expr| pure_expr_references_axis(expr, target_ax.axis))
            {
                if idx + 1 < rank {
                    return Some(idx);
                }
            }
        }
        return Some(rank - 2);
    }
    let rank = batch_axes.len() + outer_axes.len() + k_axes.len();
    if rank < 2 {
        return None;
    }
    if is_col_major {
        Some(batch_axes.len() + k_axes.len().saturating_sub(1))
    } else {
        Some(batch_axes.len() + outer_axes.len().saturating_sub(1))
    }
}

/// Enumerate ALL compatible `(a_recipe, b_recipe, atom)` realizations where
/// BOTH operands agree on the full [`seismic_operand::recipe::MatrixAtomContract`]
/// (including ordered `loader_a`/`loader_b`, mode requirements, and fragment result),
/// [`MatrixAtomSpec`] identity, and side-specific decoded `MatrixElem` / scale
/// requirements (`a_rec` produces `atom.a`, `b_rec` produces `atom.b`), in canonical
/// order independent of atom slice order.
///
/// Supports heterogeneous A/B operand types and NEVER pairs two recipes that share
/// an atom shape while disagreeing on `MatrixAtomContract` / loader proofs or
/// side-specific operand element types.
pub fn enumerate_compatible_mma_recipe_pairs(
    a_recipes: &[ExecutableOperandRecipe],
    b_recipes: &[ExecutableOperandRecipe],
    admitted_a: Option<MatrixElem>,
    admitted_b: Option<MatrixElem>,
) -> Vec<(ExecutableOperandRecipe, ExecutableOperandRecipe, MatrixAtomSpec)> {
    let mut pairs: Vec<(ExecutableOperandRecipe, ExecutableOperandRecipe, MatrixAtomSpec)> =
        Vec::new();
    for a_rec in a_recipes {
        let Some(atom_a) = a_rec.mma() else {
            continue;
        };
        if admitted_a.is_some_and(|want| atom_a.a != want) {
            continue;
        }
        // Verify LHS recipe's decoded view actually produces `atom_a.a` (and satisfies
        // side-specific block-scale requirements when `atom_a.a` is block-scaled).
        if matches!(a_rec.view(), OperandView::PackedLanes { .. })
            || a_rec.view().produced_matrix_elem() != Some(atom_a.a)
        {
            continue;
        }
        if atom_a.a.is_block_scaled() && a_rec.view() != OperandView::QuantizeActivationNvFp4 {
            let Some(req_a) = a_rec.format().block_scale_mma_requirements(atom_a.a) else {
                continue;
            };
            if !req_a.iter().all(|r| a_rec.bind_requirements().contains(r)) {
                continue;
            }
        }
        for b_rec in b_recipes {
            let Some(atom_b) = b_rec.mma() else {
                continue;
            };
            if atom_b != atom_a {
                continue;
            }
            if admitted_b.is_some_and(|want| atom_b.b != want) {
                continue;
            }
            // Verify RHS recipe's decoded view actually produces `atom_b.b` (and satisfies
            // side-specific block-scale requirements when `atom_b.b` is block-scaled).
            if matches!(b_rec.view(), OperandView::PackedLanes { .. }
                | OperandView::QuantizeActivationI8 | OperandView::QuantizeActivationNvFp4)
                || b_rec.view().produced_matrix_elem() != Some(atom_b.b)
            {
                continue;
            }
            if atom_b.b.is_block_scaled() {
                let Some(req_b) = b_rec.format().block_scale_mma_requirements(atom_b.b) else {
                    continue;
                };
                if !req_b.iter().all(|r| b_rec.bind_requirements().contains(r)) {
                    continue;
                }
            }
            // When EITHER recipe carries a DeviceSpec `MatrixAtomContract`, BOTH must
            // carry the EXACT SAME contract (same atom, mode_requirements, fragment_result,
            // AND ordered `loader_a` / `loader_b` proofs).
            match (a_rec.matrix_atom_contract(), b_rec.matrix_atom_contract()) {
                (Some(ca), Some(cb)) if ca != cb => continue,
                (Some(_), None) | (None, Some(_)) => continue,
                _ => {}
            }
            if !pairs.iter().any(|(pa, pb, _)| pa == a_rec && pb == b_rec) {
                pairs.push((a_rec.clone(), b_rec.clone(), atom_a.clone()));
            }
        }
    }
    pairs.sort_by(|(a1, b1, m1), (a2, b2, m2)| {
        let k1 = (
            m1.m,
            m1.n,
            m1.k,
            format!("{:?}", m1.a),
            format!("{:?}", m1.b),
            format!("{:?}", m1.acc),
            a1.matrix_atom_contract().map(|c| c.loader_a.clone()),
            a1.matrix_atom_contract().map(|c| c.loader_b.clone()),
            format!("{:?}", a1.view()),
            format!("{:?}", b1.view()),
        );
        let k2 = (
            m2.m,
            m2.n,
            m2.k,
            format!("{:?}", m2.a),
            format!("{:?}", m2.b),
            format!("{:?}", m2.acc),
            a2.matrix_atom_contract().map(|c| c.loader_a.clone()),
            a2.matrix_atom_contract().map(|c| c.loader_b.clone()),
            format!("{:?}", a2.view()),
            format!("{:?}", b2.view()),
        );
        k1.cmp(&k2)
    });
    pairs
}

/// Cost projection of a tiled launch. The logical grid counts all tiles and
/// determines traffic. Only the capped physical grid contributes parallelism.
/// The participant legalizer consumes the original symbolic grid at emission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ContractGrid {
    logical: [u32; 3],
    physical: [u32; 3],
}

impl ContractGrid {
    fn new(logical: [u64; 3], limits: [u32; 3]) -> Result<Self, String> {
        let mut tiles = [0; 3];
        for (axis, count) in logical.into_iter().enumerate() {
            if count == 0 || limits[axis] == 0 {
                return Err(format!("grid_dim[{axis}] has no legal CTA"));
            }
            tiles[axis] = u32::try_from(count)
                .map_err(|_| format!("grid_dim[{axis}] {count} exceeds u32::MAX"))?;
        }
        Ok(Self {
            logical: tiles,
            physical: std::array::from_fn(|i| tiles[i].min(limits[i])),
        })
    }

    /// Grid strides change who performs the work, not how many
    /// logical tiles read and stage the operands.
    fn tiles(self) -> u64 {
        self.logical.into_iter().map(u64::from).fold(1, u64::saturating_mul)
    }
}

/// Logical operand requests at one priced shape. A request counts the
/// representation payload, including block metadata. It says nothing about
/// cache-line fills, coalescing or reuse by a subsequent load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContractTraffic {
    pub batch: u64,
    pub m: u64,
    pub n: u64,
    pub a_row: u64,
    pub b_row: u64,
    pub first_reads: u64,
    pub stores: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContractRequests {
    pub global_bytes: u64,
    pub repeated_read_bytes: u64,
}

impl ContractTraffic {
    fn new(
        spec: &ContractSpec,
        facts: &ValEquiv,
        [batch, m, n, k]: [u64; 4],
        [a, b, out]: [&OperandFormat; 3],
        [lhs, rhs]: [Option<StorageId>; 2],
    ) -> Self {
        let row = |format: &OperandFormat, width: u64| {
            width.div_ceil(u64::from(format.elems_per_block().max(1)))
                .saturating_mul(u64::from(format.bytes_per_block()))
        };
        // A direct index distinguishes coordinates even when the tensor
        // axes are permuted. A missing axis broadcasts. An indirect index
        // (e.g. expert selection) may repeat, so only count the dimensions
        // known to distinguish addresses in the first-read component.
        let footprint = |op: &ContractOperand, outer: &[ContractAxis], rows, fmt: &OperandFormat| {
            let distinct = |axes: &[ContractAxis], extent: u64| {
                let direct = |ax: &ContractAxis| {
                    op.access_map.is_empty() || op.access_map.contains(&PureExpr::Axis(ax.axis))
                };
                if axes.iter().all(direct) {
                    extent
                } else {
                    axes.iter().filter(|ax| direct(ax))
                        .filter_map(|ax| facts.eval_sym_u64(&ax.extent))
                        .fold(1, u64::saturating_mul).min(extent)
                }
            };
            let width = match spec.k_axes.as_slice() {
                [major, minor] if op.access_map.iter().any(|expr| {
                    is_flat_coordinate(expr, major, minor, facts)
                }) => k,
                axes => distinct(axes, k),
            };
            distinct(&spec.batch_axes, batch)
                .saturating_mul(distinct(outer, rows))
                .saturating_mul(row(fmt, width))
        };
        let a_first = footprint(&spec.lhs, &spec.m_axes, m, a);
        let b_first = footprint(&spec.rhs, &spec.n_axes, n, b);
        // Different views of one backing can overlap. Count their potential
        // intersection as unresolved, never as a guaranteed saving. Even
        // identical views still generate both sets of requests.
        let first_reads = if spec.lhs.tensor == spec.rhs.tensor || (lhs.is_some() && lhs == rhs) {
            a_first.max(b_first)
        } else {
            a_first.saturating_add(b_first)
        };
        // A non-direct absorbed epilogue (`!is_direct_terminal_store()`) keeps
        // the accumulator in registers or shared memory and delegates global
        // output stores to its coupled `ControlGuard::ContractEpilogue` map op,
        // so the contraction itself issues zero global stores.
        let ordered_output = spec
            .epilogue
            .as_ref()
            .is_some_and(|ep| !ep.is_direct_terminal_store());
        Self {
            batch, m, n, a_row: row(a, k), b_row: row(b, k), first_reads,
            stores: if ordered_output {
                0
            } else {
                batch.saturating_mul(m).saturating_mul(row(out, n))
            },
        }
    }

    fn requests(self, a_rows: u64, b_rows: u64) -> ContractRequests {
        let reads = a_rows.saturating_mul(self.a_row)
            .saturating_add(b_rows.saturating_mul(self.b_row));
        ContractRequests {
            global_bytes: self.first_reads.saturating_add(self.stores),
            repeated_read_bytes: reads.saturating_sub(self.first_reads),
        }
    }

    fn serial(self) -> ContractRequests {
        // One K traversal of both operands for each independent output.
        // Subgroup broadcast and transaction amplification require target
        // evidence. Neither is implied by the subgroup width.
        let outputs = self.batch.saturating_mul(self.m).saturating_mul(self.n);
        self.requests(outputs, outputs)
    }

    // Conditional CUDA SM60+ first-interface model (32-byte L1/L2 global load
    // sectors, 32-lane warp). Counts describe issued sector requests, never
    // cache fills or misses.
    const CUDA_SECTOR_BYTES: u64 = 32;

    fn serial_sector_bytes(self, k: u64, block: u32) -> Option<u64> {
        // One output column per lane. At a fixed k, W lanes are at least
        // one physical K row apart. X is uniform within each complete warp.
        if self.b_row < Self::CUDA_SECTOR_BYTES
            || !block.is_multiple_of(32)
            || !self.n.is_multiple_of(32)
        {
            return None;
        }
        let columns = self.n.checked_add(self.n / 32)?;
        self.batch
            .checked_mul(self.m)?
            .checked_mul(columns)?
            .checked_mul(k)?
            .checked_mul(Self::CUDA_SECTOR_BYTES)
    }

    fn vector_sector_bytes(self, requests: ContractRequests) -> Option<u64> {
        // Full contiguous 32-byte sectors along K. Scalar lanes and packed lanes
        // cover each aligned sector once per row visit in this projection.
        if !self.a_row.is_multiple_of(Self::CUDA_SECTOR_BYTES)
            || !self.b_row.is_multiple_of(Self::CUDA_SECTOR_BYTES)
        {
            return None;
        }
        requests
            .global_bytes
            .checked_sub(self.stores)?
            .checked_add(requests.repeated_read_bytes)
    }

    fn staged_sector_bytes(
        self,
        requests: ContractRequests,
        tp: &TilePipelineSpec,
        lhs_elem_bytes: u64,
        rhs_elem_bytes: u64,
    ) -> Option<u64> {
        // A warp covers contiguous 32-byte sectors only when each cooperative
        // copy partitions K on exact 32-byte sector boundaries for both
        // operands. TMA and direct loads have different transaction owners.
        if tp.uses_tma()
            || [&tp.a_load, &tp.b_load].into_iter().any(|load| {
                matches!(load, TileAsyncLoadKind::DirectDeviceTensor { .. })
            })
            || !u64::from(tp.tile_k)
                .saturating_mul(lhs_elem_bytes)
                .is_multiple_of(Self::CUDA_SECTOR_BYTES)
            || !u64::from(tp.tile_k)
                .saturating_mul(rhs_elem_bytes)
                .is_multiple_of(Self::CUDA_SECTOR_BYTES)
        {
            return None;
        }
        self.vector_sector_bytes(requests)
    }

    pub(crate) fn split_vector_sector_bytes(
        self,
        requests: ContractRequests,
        k: u64,
        partitions: u32,
        lhs_elem_bytes: u64,
        rhs_elem_bytes: u64,
    ) -> Option<u64> {
        // Every split-K partition `[p*K/S, (p+1)*K/S)` starts and ends on an
        // exact 32-byte sector boundary iff `K % S == 0` and `(K/S) * elem_bytes`
        // is a multiple of 32 bytes for both operands.
        let s = u64::from(partitions);
        if s == 0 || !k.is_multiple_of(s) {
            return None;
        }
        let slice_k = k / s;
        if !slice_k
            .saturating_mul(lhs_elem_bytes)
            .is_multiple_of(Self::CUDA_SECTOR_BYTES)
            || !slice_k
                .saturating_mul(rhs_elem_bytes)
                .is_multiple_of(Self::CUDA_SECTOR_BYTES)
        {
            return None;
        }
        self.vector_sector_bytes(requests)
    }

    pub(crate) fn split_merge_sector_bytes(
        output_elements: u64,
        partitions: u32,
        subgroup_size: u32,
        is_lane_per_row: bool,
    ) -> Option<u64> {
        // In `emit_split_k_merge_outputs`, a warp-parallel `Contiguous` /
        // `PairedHalfTile` merge (`!is_lane_per_row && subgroup_size >= 8`)
        // strides `p = lane_id, lane_id + sg, ...` over the contiguous
        // `[M, G, N, S]` F32 partial buffer, issuing coalesced 4-byte loads
        // across active lanes per iteration and summing via `reduce_xor`.
        // The starting byte offset mod 32 of output `idx` is `(idx * 4 * S) % 32`
        // (period <= 8), and each warp iteration advances by `4 * sg` bytes
        // (a multiple of 32 bytes for `sg >= 8`).
        if !is_lane_per_row && subgroup_size >= 8 && subgroup_size.is_power_of_two() {
            let s = u64::from(partitions);
            let sg = u64::from(subgroup_size);
            let iters = s.div_ceil(sg);
            let mut total_sectors = 0u64;
            for r in 0..8u64 {
                let count = if output_elements > r {
                    (output_elements - r - 1) / 8 + 1
                } else {
                    0
                };
                if count == 0 {
                    continue;
                }
                let off = (r * 4 * s) % Self::CUDA_SECTOR_BYTES;
                let mut sectors_per_output = 0u64;
                for it in 0..iters {
                    let rem = s - it * sg;
                    let active = rem.min(sg);
                    let span_bytes = active.checked_mul(4)?;
                    let touched = (off + span_bytes - 1) / Self::CUDA_SECTOR_BYTES + 1;
                    sectors_per_output = sectors_per_output.checked_add(touched)?;
                }
                total_sectors = total_sectors.checked_add(count.checked_mul(sectors_per_output)?)?;
            }
            return total_sectors.checked_mul(Self::CUDA_SECTOR_BYTES);
        }
        // Single-lane merge (or strided `LanePerRow` merge): each aligned
        // 4-byte `ld.global.f32` touches one 32-byte sector.
        output_elements
            .checked_mul(u64::from(partitions))?
            .checked_mul(Self::CUDA_SECTOR_BYTES)
    }

    fn vector(self, grid: ContractGrid, map: &MultiRowWarpMapping, dense: bool) -> ContractRequests {
        // Dense lowering reads A inside the output-column loop. Packed
        // lowering shares the activation across columns of the same warp.
        // Each warp reads B once for its M tile. Tails clamp input rows
        // before masking stores, so they still generate requests.
        let tiles = grid.tiles();
        let cols = u64::from(map.tile_n);
        let a_readers = if dense { cols } else { cols / u64::from(map.rows_per_warp) };
        self.requests(
            tiles.saturating_mul(u64::from(map.tile_m)).saturating_mul(a_readers),
            tiles.saturating_mul(cols),
        )
    }

    fn mma(self, grid: ContractGrid, tp: &TilePipelineSpec) -> ContractRequests {
        let owners = tp.fragment_ownership();
        // Shared staging reads each slice once per logical tile. A direct
        // tensor read is issued by each participating subgroup across it.
        let readers = |load: &TileAsyncLoadKind, active: u32| {
            if matches!(load, TileAsyncLoadKind::DirectDeviceTensor { .. }) {
                u64::from(active)
            } else {
                1
            }
        };
        self.requests(
            self.batch.saturating_mul(self.m)
                .saturating_mul(u64::from(grid.logical[0]))
                .saturating_mul(readers(&tp.a_load, owners.active_warps_n)),
            self.batch.saturating_mul(self.n)
                .saturating_mul(u64::from(grid.logical[1]))
                .saturating_mul(readers(&tp.b_load, owners.active_warps_m)),
        )
    }
}

/// One subgroup's work along an output axis. Under grid striding, CTA
/// ordinal zero sees the most whole tiles, and only the final tile's owner
/// sees a partial tile. The same partition holds for fragment ordinals
/// within each CTA, so these four representatives suffice for the maximum.
#[derive(Clone, Copy, Debug)]
struct AxisVisits {
    tiles: u64,
    staged: u64,
    live: u64,
    partial: u64,
}

impl AxisVisits {
    fn representatives(extent: u64, tile: u32, atom: u32, warps: u32, cap: u32) -> [Self; 4] {
        let (tile, atom, warps, cap) = (u64::from(tile), u64::from(atom), u64::from(warps), u64::from(cap));
        let last_tile = extent.saturating_sub(1) / tile;
        let tail = extent - last_tile * tile;
        let last_atom = tail.saturating_sub(1) / atom;
        std::array::from_fn(|i| {
            let cta = if i < 2 { 0 } else { last_tile % cap };
            let warp = if i % 2 == 0 { 0 } else { last_atom % warps };
            let tiles = 1 + (last_tile - cta) / cap;
            let full = tile.div_ceil(atom).saturating_sub(warp).div_ceil(warps);
            let last = tail.div_ceil(atom).saturating_sub(warp).div_ceil(warps);
            let edge = cta == last_tile % cap;
            Self {
                tiles,
                staged: full * tiles,
                live: full * tiles - if edge { full - last } else { 0 },
                partial: u64::from(edge && warp == last_atom % warps && !tail.is_multiple_of(atom)),
            }
        })
    }
}

/// Contraction-invariant facts needed to quote an MMA [`TilePipelineSpec`]'s
/// issued matrix work, dynamic barriers, and SMEM staging bytes at any `M`.
#[derive(Clone, Copy, Debug)]
struct MmaGeometryQuoteContext {
    dialect_floor: DialectVersionFloor,
    subgroup_width: u32,
    static_m: Option<u64>,
    static_k: bool,
    est_k: u64,
    acc_elem_bytes: u32,
    output_dtype: Option<DType>,
    lhs_is_dense: bool,
    rhs_is_dense: bool,
    lhs_elem_b: u64,
    lhs_blk_e: u64,
    rhs_elem_b: u64,
    rhs_blk_e: u64,
}

/// Single-owner geometry quote for one MMA [`TilePipelineSpec`] evaluated at
/// one `M` extent.
#[derive(Clone, Copy, Debug)]
struct MmaGeometryQuote {
    issued_flops: f64,
    subgroup_barriers: EventDemand,
    dynamic_barriers_per_cta: EventDemand,
    workgroup_traffic: crate::planner::WorkgroupTraffic,
}

impl MmaGeometryQuoteContext {
    fn quote_tile_pipeline(
        &self,
        tp: &TilePipelineSpec,
        grid: ContractGrid,
        m_extent: u64,
        m_extent_is_known: bool,
        n_extent: u64,
        exact_shape: bool,
        fold: crate::planner::S32FoldStrategy,
    ) -> MmaGeometryQuote {
        let (k_step, zero_accumulator) = match tp.b_dequant {
            InlineDequantStage::QuantizedInt8GroupFold { group_elems, s32_fold_in_registers, .. } =>
                (group_elems, !s32_fold_in_registers),
            _ => (tp.tile_k, false),
        };
        let k_iters = self.est_k.div_ceil(u64::from(k_step));
        let is_metal_nax = crate::metal_mma_uses_nax(self.dialect_floor, &tp.mma);
        let a_is_direct = matches!(tp.a_load, TileAsyncLoadKind::DirectDeviceTensor { .. });
        let mma_m = u64::from(tp.mma.m.max(1));
        let static_m_exact_mma = self.static_m.is_some_and(|m| m > 0 && m % mma_m == 0);
        let direct_a_emits_tail_guard = a_is_direct
            && !is_metal_nax
            && !static_m_exact_mma
            && tp.mma.m == 8
            && tp.mma.k == 8
            && self.subgroup_width == 32;
        // The double-buffered pipeline publishes the prologue once and
        // synchronizes at the end of every iteration. A single buffer must
        // synchronize both before consumption and before reuse. The SMEM
        // integer fold additionally publishes its zeroed accumulator.
        let any_cp_async = matches!(tp.a_load, TileAsyncLoadKind::CpAsync16 { .. })
            || matches!(tp.b_load, TileAsyncLoadKind::CpAsync16 { .. });
        let barriers = if tp.stage_count == 1 {
            k_iters.saturating_mul(2)
        } else {
            k_iters.saturating_add(1)
        }.saturating_add(u64::from(zero_accumulator))
            // A register accumulator is published once before the ordered
            // output body. A memory-backed fold already published its tile.
            .saturating_add(u64::from(!zero_accumulator
                && tp.epilogue == EpilogueFusionPolicy::SharedStageFusedConsumer))
            // Multi-stage cp.async (stage_count > 2) drains in-flight async
            // copies via `finish_staging`'s extra `bar.sync 0` before reusing
            // staging SMEM for the epilogue tile.
            .saturating_add(u64::from(
                any_cp_async
                    && tp.stage_count > 2
                    && tp.epilogue == EpilogueFusionPolicy::SharedStageFusedConsumer,
            ));

        // At most one M tile has a partial 8-row slice. Each participating
        // N subgroup owns a distinct scratch copy, but their fences overlap.
        let owners = tp.fragment_ownership();
        let tail_steps = if direct_a_emits_tail_guard
            && (!m_extent_is_known || !m_extent.is_multiple_of(mma_m))
        {
            self.est_k.div_ceil(u64::from(tp.mma.k))
        } else {
            0
        };
        let tail_bytes = tail_steps
            .saturating_mul(u64::from(owners.active_warps_n))
            .saturating_mul(u64::from(grid.logical[0]))
            .saturating_mul(u64::from(grid.logical[2]))
            .saturating_mul(mma_m)
            .saturating_mul(u64::from(tp.mma.k))
            .saturating_mul(u64::from(MatrixAtomSpec::elem_min_bytes(tp.mma.a)));

        // Each owned fragment issues one full atom per K substep, including
        // zero-filled tails. Direct A guards whole M fragments and K substeps
        // outside the input. N stays staged in that path. Count each logical
        // tile once even under grid strides or double buffering.
        let [n_tiles, m_tiles, batches] = grid.logical;
        let (m_fragments, k_issues) = if a_is_direct {
            (
                m_extent.div_ceil(mma_m) as f64,
                self.est_k.div_ceil(u64::from(tp.mma.k)) as f64,
            )
        } else {
            (
                f64::from(m_tiles) * f64::from(owners.m_slices),
                k_iters as f64 * f64::from(tp.k_substeps),
            )
        };
        let n_fragments = f64::from(n_tiles) * f64::from(owners.n_slices);
        let atom_flops = 2.0 * f64::from(tp.mma.m) * f64::from(tp.mma.n) * f64::from(tp.mma.k);
        // Count the critical subgroup, never the sum over parallel owners.
        // A CTA fold publishes and releases its S32 tile. Vulkan's staged
        // per-row/column fold also synchronizes before the F32 reload.
        let fold_fences: u64 = match tp.b_dequant {
            InlineDequantStage::QuantizedInt8GroupFold { s32_fold_in_registers: false, .. } => 2,
            InlineDequantStage::QuantizedInt8GroupFold { .. }
                if fold == crate::planner::S32FoldStrategy::SubgroupSmemStaged => 3,
            _ => 0,
        };
        let final_acc = match tp.b_dequant {
            InlineDequantStage::QuantizedInt8GroupFold { .. } => MatrixElem::F32,
            _ => tp.mma.acc,
        };
        let direct_store = tp.epilogue == EpilogueFusionPolicy::DirectStoreMasked && !zero_accumulator;
        let convert = direct_store && !is_metal_nax
            && self.output_dtype.is_some_and(|dt| !mma_direct_store_matches_out_dtype(final_acc, dt));
        let masked = direct_store && tp.smem_layout.allocation(SMEM_SLOT_PIPELINE_SG_STAGE).is_some();
        // Metal's coherent bindings can force staging only on a full
        // fragment. Every live 8x8 store is already staged when either
        // axis fits strictly inside an atom. The corresponding direct A
        // path depends on the row extent alone.
        let metal = matches!(self.dialect_floor, DialectVersionFloor::MetalMsl { .. });
        let mma_n = u64::from(tp.mma.n);
        let all_stores_partial = m_extent < mma_m || n_extent < mma_n;
        // A converting scatter always stages each live fragment, regardless of
        // coherence. In-place S32 folds have their own tile publication protocol.
        let scatter = convert && !matches!(tp.b_dequant, InlineDequantStage::QuantizedInt8GroupFold { .. });
        let staged_fragments = scatter || (metal && !is_metal_nax && masked && !convert
            && exact_shape && all_stores_partial);
        let [a, b, scratch] = self.staged_bytes(tp, k_iters, staged_fragments);
        let scratch = scratch.saturating_mul(grid.tiles()).saturating_add(tail_bytes);
        // simdgroup_store publishes a full fragment to scratch. Its
        // predicated scatter reads only valid elements, never padded rows.
        let (tail_read, tail_write) = if staged_fragments {
            let bytes = u64::from(MatrixAtomSpec::elem_min_bytes(final_acc))
                .saturating_mul(u64::from(batches));
            (m_extent.saturating_mul(n_extent).saturating_mul(bytes),
             m_extent.div_ceil(mma_m).saturating_mul(n_extent.div_ceil(mma_n))
                .saturating_mul(mma_m).saturating_mul(mma_n).saturating_mul(bytes))
        } else { (0, 0) };
        let operand_bytes = |a_readers, b_readers| {
            a.saturating_mul(a_readers)
                .saturating_add(b.saturating_mul(b_readers))
                .saturating_mul(grid.tiles())
                .saturating_add(scratch)
        };
        let subgroup_barriers = if !masked && !convert && !direct_a_emits_tail_guard && fold_fences == 0 {
            EventDemand::Inapplicable
        } else if grid.logical != grid.physical && tp.cta_swizzle != CtaSwizzlePolicy::None {
            EventDemand::Unresolved
        } else {
            let rows = AxisVisits::representatives(
                m_extent, tp.tile_m, tp.mma.m, owners.warps_m, grid.physical[1],
            );
            let cols = AxisVisits::representatives(
                n_extent, tp.tile_n, tp.mma.n, owners.warps_n, grid.physical[0],
            );
            let batches = u64::from(grid.logical[2].div_ceil(grid.physical[2]));
            let events = || -> Option<u64> {
                let mut peak = 0;
                for m in rows {
                    for n in cols {
                        // The corner is one store, even if both axes are partial.
                        let stores = if convert {
                            m.live.checked_mul(n.live)?
                        } else if masked {
                            m.partial.checked_mul(n.live)?.checked_add(n.partial * (m.live - m.partial))?
                        } else {
                            0
                        };
                        let folds = fold_fences.checked_mul(k_iters)?
                            .checked_mul(m.staged)?.checked_mul(n.staged)?;
                        let loads = m.partial.checked_mul(tail_steps)?.checked_mul(n.tiles)?;
                        peak = peak.max(folds.checked_add(loads)?.checked_add(stores.checked_mul(2)?)?);
                    }
                }
                peak.checked_mul(batches)
            };
            // System-coherent Metal inputs/outputs force scratch even on
            // full fragments. Alias coherence is not bound at proposal time.
            let binding_dependent = metal
                && ((masked && !convert && !all_stores_partial) || (direct_a_emits_tail_guard && m_extent >= mma_m));
            match events() {
                Some(count) if exact_shape && binding_dependent => EventDemand::IfDeviceLocal(count),
                Some(count) if exact_shape => EventDemand::Exact(count),
                Some(count) => EventDemand::Conditional(count),
                None => EventDemand::Unresolved,
            }
        };
        MmaGeometryQuote {
            issued_flops: f64::from(batches) * m_fragments * n_fragments * k_issues * atom_flops,
            // The direct tail publishes each warp's own scratch with
            // ExecScope::Subgroup. It never delays the entire CTA.
            subgroup_barriers,
            dynamic_barriers_per_cta: if self.static_k && !tp.uses_tma() {
                EventDemand::Exact(barriers)
            } else {
                // A TMA ring has its own handoff protocol.
                EventDemand::Conditional(barriers)
            },
            workgroup_traffic: crate::planner::WorkgroupTraffic::Launch {
                read_bytes: operand_bytes(u64::from(owners.active_warps_n), u64::from(owners.active_warps_m))
                    .saturating_add(tail_read),
                write_bytes: operand_bytes(1, 1).saturating_add(tail_write),
            },
        }
    }

    fn staged_bytes(&self, tp: &TilePipelineSpec, k_iters: u64, separate_scatter: bool) -> [u64; 3] {
        let Self { acc_elem_bytes, lhs_is_dense, rhs_is_dense, lhs_elem_b, lhs_blk_e,
            rhs_elem_b, rhs_blk_e, .. } = *self;
        let (tile_m, tile_n, tile_k) = (tp.tile_m, tp.tile_n, tp.tile_k);
        let (a_load, b_load, b_dequant) = (&tp.a_load, &tp.b_load, &tp.b_dequant);
        let smem_layout = &tp.smem_layout;
        let elem_a_bytes = MatrixAtomSpec::elem_min_bytes(tp.mma.a);
        let elem_b_bytes = MatrixAtomSpec::elem_min_bytes(tp.mma.b);
        let a_per_k_bytes = if matches!(a_load, TileAsyncLoadKind::DirectDeviceTensor { .. }) {
            0
        } else if let InlineDequantStage::QuantizedInt8GroupFold { has_min_bias, .. } = b_dequant {
            let scale_per_row: u64 = if *has_min_bias { 8 } else { 4 };
            u64::from(tile_m)
                .saturating_mul(u64::from(tile_k))
                .saturating_add(u64::from(tile_m).saturating_mul(scale_per_row))
        } else if lhs_is_dense {
            let base = u64::from(tile_m)
                .saturating_mul(u64::from(tile_k))
                .saturating_mul(u64::from(elem_a_bytes));
            let extra_scales = match a_load {
                TileAsyncLoadKind::CpAsync16 {
                    scale_stage_bytes, ..
                } => u64::from(*scale_stage_bytes),
                _ => 0,
            };
            base.saturating_add(extra_scales)
        } else {
            u64::from(tile_m)
                .saturating_mul(u64::from(tile_k).div_ceil(lhs_blk_e.max(1)))
                .saturating_mul(lhs_elem_b)
        };

        let b_per_k_bytes = if matches!(b_load, TileAsyncLoadKind::DirectDeviceTensor { .. }) {
            0
        } else if let InlineDequantStage::QuantizedInt8GroupFold { has_min_bias, .. } = b_dequant {
            let scale_per_row: u64 = if *has_min_bias { 8 } else { 4 };
            u64::from(tile_n)
                .saturating_mul(u64::from(tile_k))
                .saturating_add(u64::from(tile_n).saturating_mul(scale_per_row))
        } else if matches!(b_dequant, InlineDequantStage::SwarToSmem { .. }) || rhs_is_dense {
            let base = u64::from(tile_n)
                .saturating_mul(u64::from(tile_k))
                .saturating_mul(u64::from(elem_b_bytes));
            let extra_scales = match b_load {
                TileAsyncLoadKind::CpAsync16 {
                    scale_stage_bytes, ..
                } => u64::from(*scale_stage_bytes),
                _ => 0,
            };
            base.saturating_add(extra_scales)
        } else {
            u64::from(tile_n)
                .saturating_mul(u64::from(tile_k).div_ceil(rhs_blk_e.max(1)))
                .saturating_mul(rhs_elem_b)
        };

        let s32_fold_per_k_bytes = if matches!(
            b_dequant,
            InlineDequantStage::QuantizedInt8GroupFold {
                s32_fold_in_registers: false,
                ..
            }
        ) && smem_layout
            .allocations
            .iter()
            .any(|a| a.id == SMEM_SLOT_PIPELINE_S32_STAGE)
        {
            u64::from(tile_m)
                .saturating_mul(u64::from(tile_n))
                .saturating_mul(4)
        } else {
            0
        };

        // A reserved C tile establishes capacity and lifetimes only. A
        // masked direct store can bypass it, while a converting store can
        // reuse one scheduled C fragment per participating subgroup.
        let final_acc = match b_dequant {
            InlineDequantStage::QuantizedInt8GroupFold { .. } => MatrixElem::F32,
            _ => tp.mma.acc,
        };
        let stages_output = tp.epilogue == EpilogueFusionPolicy::SharedStageFusedConsumer
            || s32_fold_per_k_bytes != 0
            || smem_layout.allocation(SMEM_SLOT_PIPELINE_SG_STAGE).is_some()
            || !self.output_dtype.is_some_and(|dt| mma_direct_store_matches_out_dtype(final_acc, dt));
        let epilogue_once_bytes = if stages_output && !separate_scatter {
            u64::from(tile_m)
                .saturating_mul(u64::from(tile_n))
                .saturating_mul(u64::from(acc_elem_bytes.max(4)))
        } else {
            0
        };

        // Each shared integer fold also reads and updates F32. Initial
        // zeroing and the final read contribute one further tile each.
        [
            a_per_k_bytes.saturating_mul(k_iters),
            b_per_k_bytes.saturating_mul(k_iters),
            s32_fold_per_k_bytes.saturating_mul(2).saturating_mul(k_iters)
                .saturating_add(epilogue_once_bytes),
        ]
    }
}

/// A flattened coordinate visits all pairs exactly once only with the
/// matching inner pitch. Both traffic and the loader rely on this fact.
fn is_flat_coordinate(
    expr: &PureExpr,
    major: &ContractAxis,
    minor: &ContractAxis,
    facts: &ValEquiv,
) -> bool {
    use seismic_loop_ir::PureBinaryOp;
    let PureExpr::Binary { op: PureBinaryOp::Add, lhs, rhs, .. } = expr else {
        return false;
    };
    let PureExpr::Binary {
        op: PureBinaryOp::Mul, lhs: high, rhs: stride, ..
    } = lhs.as_ref() else {
        return false;
    };
    let stride_sym = match stride.as_ref() {
        PureExpr::Val(v) => Some(SymExpr::Param(*v)),
        PureExpr::Extent { tensor, axis } => Some(SymExpr::Extent {
            tensor: *tensor,
            axis: *axis,
        }),
        _ => Extent::pure_to_sym_with_facts(stride, facts),
    };
    **high == PureExpr::Axis(major.axis)
        && **rhs == PureExpr::Axis(minor.axis)
        && stride_sym.is_some_and(|s| {
            facts.sym_equal(&s, &minor.extent)
                || facts.eval_sym_u64(&s).is_some_and(|value| {
                    facts.eval_sym_u64(&minor.extent) == Some(value)
                })
        })
}

/// Is this contraction exactly the iteration order consumed by the dense
/// vector emitter? A contiguous view alone does not prove that an index into
/// that view is the dense row-major ordinal.
fn dense_vector_coordinates(
    spec: &ContractSpec,
    map: &ContractionMap,
    facts: &ValEquiv,
) -> bool {
    let ([m], [n]) = (spec.m_axes.as_slice(), spec.n_axes.as_slice()) else {
        return false;
    };
    let a = &spec.lhs.access_map;
    let b = &spec.rhs.access_map;
    let axis = PureExpr::Axis;
    match (spec.batch_axes.as_slice(), spec.k_axes.as_slice()) {
        ([], [k]) => {
            (a.is_empty() || a.as_slice() == [axis(m.axis), axis(k.axis)])
                && (b.is_empty() || b.as_slice() == [axis(n.axis), axis(k.axis)])
        }
        ([g], [k]) => {
            let Some(batch) = &map.batched_rank3 else {
                return false;
            };
            let grouped = |access: &[PureExpr], group_pos: usize, outer: AxisId| {
                let mut expected = [axis(g.axis), axis(outer), axis(k.axis)];
                expected.swap(0, group_pos);
                access.is_empty() || access == expected
            };
            batch.b_group_expr.is_none()
                && grouped(a, batch.a_group_axis, m.axis)
                && grouped(b, batch.b_group_axis, n.axis)
        }
        ([], [major, minor]) if map.a_is_reshaped_rank3 => {
            let [col, index] = b.as_slice() else {
                return false;
            };
            a.as_slice() == [axis(m.axis), axis(major.axis), axis(minor.axis)]
                && *col == axis(n.axis)
                && is_flat_coordinate(index, major, minor, facts)
        }
        _ => false,
    }
}

/// Masked dense tensor rows execute all accumulators before the store
/// predicate. Each split also pays for its own subgroup reduction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseDots {
    pub batch: u64,
    pub m: u64,
    pub n: u64,
    pub k: u64,
}

impl DenseDots {
    pub(crate) fn work_with_fma_width(
        self,
        mapping: &MultiRowWarpMapping,
        slices: u32,
        is_gpu: bool,
        device_gpu_fma_width: u32,
    ) -> Option<(crate::planner::GpuFma, f64)> {
        let rows = u64::from(mapping.tile_m);
        let cols = u64::from(mapping.tile_n);
        let outputs = self.batch.checked_mul(self.m.div_ceil(rows))?.checked_mul(rows)?
            .checked_mul(self.n.div_ceil(cols))?.checked_mul(cols)?;
        let width = mapping.subgroup_size;
        let fma = if is_gpu && device_gpu_fma_width == width {
            crate::planner::GpuFma::subgroup(outputs, self.k, width, slices)?
        } else {
            Default::default()
        };
        let combines = f64::from(width) * f64::from(width.ilog2()) * f64::from(slices);
        Some((fma, outputs as f64 * (2. * self.k as f64 + combines)))
    }

    pub(crate) fn work(self, mapping: &MultiRowWarpMapping, slices: u32, spec: &DeviceSpec)
        -> Option<(crate::planner::GpuFma, f64)>
    {
        self.work_with_fma_width(
            mapping,
            slices,
            spec.cpu_simd_lanes().is_none(),
            spec.gpu_fma_width(),
        )
    }
}

pub(in crate::planning) fn partial_grid(mut grid: [SymExpr; 3], partitions: u32) -> [SymExpr; 3] {
    grid[2] = SymExpr::Mul(
        Box::new(grid[2].clone()),
        Box::new(SymExpr::Const(i64::from(partitions))),
    ).simplify();
    grid
}

/// Work and sector model for Split-K over a direct MRW parent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitWorkModel {
    /// Dense F16/BF16/F32 contraction with `[floor(p*K/S), floor((p+1)*K/S))`
    /// element cuts, GPU FMA chain tracking, and 32-byte CUDA sector proofs.
    Dense {
        lhs_elem_bytes: u64,
        rhs_elem_bytes: u64,
        traffic: ContractTraffic,
    },
    /// Quantized weight contraction with K-subblock / Mma16 K-block
    /// interleaving across `grid.z` (`contract_quantized.rs`).
    Quantized,
}

/// Every non-dominated productive partition count of the masked vector
/// reduction uses the same accumulator view. The direct launch owns the
/// iteration map, formats and arithmetic admission. Only the work
/// distribution changes.
struct ContractSplitDomain<'a> {
    dots: DenseDots,
    work_model: SplitWorkModel,
    deferred: Option<&'a mut Vec<FrontierCut>>,
    priced: bool,
    exact_shape: bool,
    max_partitions: u32,
    output_bytes: u64,
    output_elements: u64,
}

impl ContractSplitDomain<'_> {
    fn candidates(
        &mut self,
        direct: &FrontierAlternative,
        device: &DeviceSpec,
        origin: &str,
        frontier: &mut Vec<FrontierAlternative>,
        rejected: &mut Vec<String>,
        cuts: &mut Vec<FrontierCut>,
    ) {
        let TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractMultiRowWarp {
            realization, ..
        }) = &direct.alternative.payload else {
            return;
        };
        // CPU lane-per-row panels and subwarp-Q8 activation-quantized kernels
        // have their own dedicated lowering paths rather than generic split-K.
        if matches!(realization.mapping, ExecutionMapping::CpuSimd { .. })
            || realization.a_recipe.view() == OperandView::QuantizeActivationI8
        {
            return;
        }
        let base = &direct.alternative.physical_spec;
        // A feasibility visit can try the direct parents first. Report
        // exactly which admitted parent families it must revisit if every
        // direct combination fails verification or driver formation.
        if let Some(deferred) = self.deferred.as_deref_mut() {
            deferred.push(FrontierCut::Provider {
                detail: format!(
                    "{origin} {} experiment deferred split-K S=2..={} pending direct admission",
                    base.id, self.max_partitions,
                ),
            });
            return;
        }
        let output_bytes = self.output_bytes;
        let base_sectors_applicable =
            base.instruction_demand.global_load_sector_bytes != EventDemand::Inapplicable;
        let base_requests = ContractRequests {
            global_bytes: base.global_bytes,
            repeated_read_bytes: base.repeated_read_bytes,
        };

        // Retain every legal productive split ordinal (`2..=max_partitions`):
        // operational `ReadCurve` responses are explicitly non-monotone in
        // working-set size, paired repeat-pass contrasts can vary by footprint,
        // and loaded register/spill counts are not proven identical across `S`
        // before formation. Downstream parametric search and calibrated `DevicePhysics`
        // pricing select the exact winner without unsound pre-pricing deletion.
        for partitions in 2..=self.max_partitions {
            let (partial_load_sectors, merge_load_sectors) = if !base_sectors_applicable {
                (EventDemand::Inapplicable, EventDemand::Inapplicable)
            } else {
                let merge_sectors = match ContractTraffic::split_merge_sector_bytes(
                    self.output_elements,
                    partitions,
                    realization.mrw_mapping.subgroup_size,
                    realization.mrw_mapping.row_layout.is_lane_per_row(),
                ) {
                    Some(b) if self.exact_shape => EventDemand::Exact(b),
                    Some(b) => EventDemand::Conditional(b),
                    None => EventDemand::Unresolved,
                };
                let partial_sectors = match (
                    self.work_model,
                    base.instruction_demand.global_load_sector_bytes,
                ) {
                    (
                        SplitWorkModel::Dense {
                            lhs_elem_bytes,
                            rhs_elem_bytes,
                            traffic,
                        },
                        EventDemand::Exact(_),
                    ) => match traffic.split_vector_sector_bytes(
                        base_requests,
                        self.dots.k,
                        partitions,
                        lhs_elem_bytes,
                        rhs_elem_bytes,
                    ) {
                        Some(bytes) => EventDemand::Exact(bytes),
                        None => EventDemand::Unresolved,
                    },
                    (
                        SplitWorkModel::Dense {
                            lhs_elem_bytes,
                            rhs_elem_bytes,
                            traffic,
                        },
                        EventDemand::Conditional(_),
                    ) => match traffic.split_vector_sector_bytes(
                        base_requests,
                        self.dots.k,
                        partitions,
                        lhs_elem_bytes,
                        rhs_elem_bytes,
                    ) {
                        Some(bytes) => EventDemand::Conditional(bytes),
                        None => EventDemand::Unresolved,
                    },
                    _ => EventDemand::Unresolved,
                };
                (partial_sectors, merge_sectors)
            };

            // The unmerged reads do not change with S. Each phase also
            // touches every partial once. A suffix that cannot represent
            // its traffic must stay visible as an evidence gap.
            let traffic = self.output_elements.checked_mul(4 * u64::from(partitions))
                .and_then(|bytes| Some((
                    bytes,
                    base.global_bytes.checked_sub(output_bytes)?.checked_add(bytes)?,
                    bytes.checked_add(output_bytes)?,
                )));
            let Some((bytes, partial_bytes, merge_bytes)) = traffic else {
                cuts.push(FrontierCut::Provider {
                    detail: format!(
                        "{origin} {} split-K S={partitions}..={} cannot represent launch traffic at the priced extent",
                        base.id, self.max_partitions,
                    ),
                });
                break;
            };
            let partial_work = match self.work_model {
                SplitWorkModel::Dense { .. } => {
                    self.dots.work(&realization.mrw_mapping, partitions, device)
                }
                SplitWorkModel::Quantized => {
                    let rows = u64::from(realization.mrw_mapping.tile_m);
                    let cols = u64::from(realization.mrw_mapping.tile_n);
                    self.dots
                        .batch
                        .checked_mul(self.dots.m.div_ceil(rows))
                        .and_then(|v| v.checked_mul(rows))
                        .and_then(|v| v.checked_mul(self.dots.n.div_ceil(cols)))
                        .and_then(|v| v.checked_mul(cols))
                        .map(|outputs| {
                            let extra_combines = if realization.mrw_mapping.row_layout.is_lane_per_row() {
                                0.0
                            } else {
                                let width = realization.mrw_mapping.subgroup_size;
                                f64::from(width)
                                    * f64::from(width.ilog2())
                                    * f64::from(partitions - 1)
                            };
                            (
                                crate::planner::GpuFma::default(),
                                base.total_flops() + outputs as f64 * extra_combines,
                            )
                        })
                }
            };

            let mut partial = base.clone();
            let mut merge = base.clone();
            partial.union_tax_extra_regs = 0;
            partial.id = format!("{}_partial_{partitions}", base.id);
            partial.estimated_grid[2] = base.estimated_grid[2] * u64::from(partitions);
            partial.global_bytes = partial_bytes;
            partial.instruction_demand.global_load_sector_bytes = partial_load_sectors;
            if let Some((work, flops)) = partial_work {
                partial.instruction_demand.gpu_fma = work;
                partial.compute = crate::planner::ComputeDemand::vector_fp32(flops);
            } else {
                partial.instruction_demand.unresolved |= MissingServiceRates::DEMAND_OVERFLOW;
            }
            merge.id = format!("{}_merge_{partitions}", base.id);
            merge.l2_bytes = 0;
            merge.repeated_read_bytes = 0;
            merge.smem_bytes = 0;
            merge.workgroup_traffic = None;
            merge.dynamic_barriers_per_cta = EventDemand::Exact(0);
            merge.instruction_demand = InstructionDemand::default();
            merge.compute = crate::planner::ComputeDemand::vector_fp32((bytes / 4) as f64);
            merge.global_bytes = merge_bytes;
            merge.instruction_demand.global_load_sector_bytes = merge_load_sectors;

            let mut alternative = direct.alternative.clone();
            let TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractMultiRowWarp {
                realization: selected, ..
            }) = &mut alternative.payload else {
                unreachable!("clone changed the contraction realization");
            };
            let partial_grid = partial_grid(realization.symbolic_grid.clone(), partitions);
            selected.split = Some(ContractSplit { partitions, partial_grid });
            alternative.diagnostic_label = "contract_split_k";
            alternative.physical_spec = partial;
            alternative.phases = vec![
                ExecutionPhaseSpec::single_launch(0, "partial"),
                ExecutionPhaseSpec::launch(1, "merge", merge),
            ];

            match local_price(&alternative, device, self.priced) {
                Ok(local_cost_ns) => {
                    let mut record = FrontierAlternative::new(
                        alternative,
                        direct.local_layout.clone(),
                        direct.derived_fences.clone(),
                        direct.continuation.clone(),
                        direct.effects.clone(),
                        local_cost_ns,
                    );
                    // Partial keeps the direct launch's scratch (including any
                    // CTA-scoped `mma16_tile_reduce` SMEM + fence); merge sums
                    // partials in lane registers with zero SMEM and zero fences.
                    let merge_local_temps: Vec<LocalTempRequest> = direct
                        .alternative
                        .local_temps
                        .iter()
                        .filter(|t| t.scope == ValueReplicationScope::Lane)
                        .cloned()
                        .collect();
                    record.launch_scratch = vec![
                        LaunchScratch {
                            layout: direct.local_layout.clone(),
                            derived_fences: direct.derived_fences.clone(),
                            local_temps: direct.alternative.local_temps.clone(),
                        },
                        LaunchScratch {
                            layout: LaunchLocalSmemLayout {
                                total_smem_bytes: 0,
                                allocations: Vec::new(),
                            },
                            derived_fences: Vec::new(),
                            local_temps: merge_local_temps,
                        },
                    ];
                    record.internal_global_bytes = bytes;
                    // The launch prices already contain the store and read.
                    record.internal_edges.push(DagMaterializationEdge::ordering(0, 1));
                    frontier.push(record);
                }
                Err(err) => rejected.push(format!("split contraction S={partitions}: {err}")),
            }
        }
    }

    /// Construct ONE compact [`crate::planning::family::ParametricSplitFamily`]
    /// directly from a legal MRW direct candidate in O(1) time and O(1) bytes —
    /// ZERO `for partitions in 2..=max_partitions` expansion loop, ZERO per-`S`
    /// heap `String` allocations (`partial_id` / `merge_id`), and ZERO per-`S`
    /// `local_price` calls.
    fn to_parametric_family(
        &mut self,
        direct: &FrontierAlternative,
        origin_id: seismic_loop_ir::compute::SourceOrigin,
        device: &DeviceSpec,
        origin_label: &str,
        rejected: &mut Vec<String>,
        cuts: &mut Vec<FrontierCut>,
    ) -> Option<crate::planning::family::ParametricSplitFamily> {
        let TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractMultiRowWarp {
            realization,
            ..
        }) = &direct.alternative.payload
        else {
            return None;
        };
        // CPU lane-per-row panels and subwarp-Q8 activation-quantized kernels
        // have their own dedicated lowering paths rather than generic split-K.
        if matches!(realization.mapping, ExecutionMapping::CpuSimd { .. })
            || realization.a_recipe.view() == OperandView::QuantizeActivationI8
        {
            return None;
        }
        let base = &direct.alternative.physical_spec;
        if let Some(deferred) = self.deferred.as_deref_mut() {
            deferred.push(FrontierCut::Provider {
                detail: format!(
                    "{origin_label} {} experiment deferred split-K S=2..={} pending direct admission",
                    base.id, self.max_partitions,
                ),
            });
            return None;
        }
        let output_bytes = self.output_bytes;

        // Closed-form O(1) upper bound for representable launch traffic and grid_z * s.
        let Some(unmerged_bytes) = base.global_bytes.checked_sub(output_bytes) else {
            cuts.push(FrontierCut::Provider {
                detail: format!(
                    "{origin_label} {} split-K S=2..={} cannot represent launch traffic at the priced extent",
                    base.id, self.max_partitions,
                ),
            });
            return None;
        };
        let max_bytes = (u64::MAX - unmerged_bytes).min(u64::MAX - output_bytes);
        let max_s_traffic: u64 = if self.output_elements == 0 {
            u64::from(self.max_partitions)
        } else if let Some(per_s) = self.output_elements.checked_mul(4) {
            max_bytes / per_s
        } else {
            0
        };
        let max_s_grid: u64 = if base.estimated_grid[2] == 0 {
            u64::from(self.max_partitions)
        } else {
            u64::MAX / base.estimated_grid[2]
        };
        let representable_max = u64::from(self.max_partitions)
            .min(max_s_traffic)
            .min(max_s_grid) as u32;
        if representable_max < self.max_partitions {
            let omitted_start = representable_max.max(1).saturating_add(1);
            cuts.push(FrontierCut::Provider {
                detail: format!(
                    "{origin_label} {} split-K S={omitted_start}..={} cannot represent launch traffic at the priced extent",
                    base.id, self.max_partitions,
                ),
            });
        }
        if representable_max < 2 {
            return None;
        }

        let mut base_unresolved = base.instruction_demand.unresolved;
        if !self.priced {
            base_unresolved |= MissingServiceRates::SYMBOLIC_DOMAIN;
        }
        let family_spec = crate::planning::family::ContractSplitFamilySpec {
            dots: self.dots,
            work_model: self.work_model,
            output_bytes,
            output_elements: self.output_elements,
            base_sectors_applicable: base.instruction_demand.global_load_sector_bytes
                != EventDemand::Inapplicable,
            base_global_load_sector_bytes: base.instruction_demand.global_load_sector_bytes,
            base_unresolved,
            exact_shape: self.exact_shape,
            base_global_bytes: base.global_bytes,
            base_repeated_read_bytes: base.repeated_read_bytes,
            base_estimated_grid: base.estimated_grid,
            base_flops: base.total_flops(),
            mrw_mapping: std::sync::Arc::clone(&realization.mrw_mapping),
            device_gpu_fma_width: device.gpu_fma_width(),
            is_gpu: device.cpu_simd_lanes().is_none(),
            base_id: base.id.clone(),
        };

        let mut partial = base.clone();
        let mut merge = base.clone();
        partial.union_tax_extra_regs = 0;
        merge.l2_bytes = 0;
        merge.repeated_read_bytes = 0;
        merge.smem_bytes = 0;
        merge.workgroup_traffic = None;
        merge.dynamic_barriers_per_cta = EventDemand::Exact(0);
        merge.instruction_demand = InstructionDemand::default();
        if !self.priced {
            merge.mark_symbolic();
        }
        let bytes_at_2 = family_spec.eval_specs_into(2, &mut partial, &mut merge)?;

        let mut alternative = direct.alternative.clone();
        let TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractMultiRowWarp {
            realization: selected,
            ..
        }) = &mut alternative.payload
        else {
            unreachable!("clone changed the contraction realization");
        };
        let p_grid = partial_grid(realization.symbolic_grid.clone(), 2);
        selected.split = Some(ContractSplit {
            partitions: 2,
            partial_grid: p_grid,
        });
        alternative.diagnostic_label = "contract_split_k";
        alternative.physical_spec = partial;
        alternative.phases = vec![
            ExecutionPhaseSpec::single_launch(0, "partial"),
            ExecutionPhaseSpec::launch(1, "merge", merge),
        ];

        match local_price(&alternative, device, self.priced) {
            Ok(local_cost_ns) => {
                let mut record = FrontierAlternative::new(
                    alternative,
                    direct.local_layout.clone(),
                    direct.derived_fences.clone(),
                    direct.continuation.clone(),
                    direct.effects.clone(),
                    local_cost_ns,
                );
                if !self.priced {
                    mark_frontier_symbolic(&mut record);
                }
                let merge_local_temps: Vec<LocalTempRequest> = direct
                    .alternative
                    .local_temps
                    .iter()
                    .filter(|t| t.scope == ValueReplicationScope::Lane)
                    .cloned()
                    .collect();
                record.launch_scratch = vec![
                    LaunchScratch {
                        layout: direct.local_layout.clone(),
                        derived_fences: direct.derived_fences.clone(),
                        local_temps: direct.alternative.local_temps.clone(),
                    },
                    LaunchScratch {
                        layout: LaunchLocalSmemLayout {
                            total_smem_bytes: 0,
                            allocations: Vec::new(),
                        },
                        derived_fences: Vec::new(),
                        local_temps: merge_local_temps,
                    },
                ];
                record.internal_global_bytes = bytes_at_2;
                record.internal_edges.push(DagMaterializationEdge::ordering(0, 1));

                let coupled = crate::planning::partition::CoupledGroupAlternative::direct(
                    origin_id,
                    2,
                    record,
                );
                Some(build_parametric_split_family(
                    coupled,
                    crate::planning::family::LegalParamDomain::interval(2, representable_max),
                    crate::planning::family::ParametricSplitKind::ContractSplit(family_spec),
                ))
            }
            Err(err) => {
                rejected.push(format!(
                    "split contraction S=2..={representable_max}: {err}"
                ));
                None
            }
        }
    }
}

fn build_contract_hardware_context<'a>(
    ctx: &ProviderPlanContext<'_>,
    spec: &'a DeviceSpec,
    demand: Option<MatrixOperandDemand>,
    req: &ContractProviderRequest<'_>,
) -> Result<ContractHardwareContext<'a>, String> {
    spec.validate().map_err(|e| e.to_string())?;
    let contract = req.spec;
    let limits = spec.limits();
    let has_workgroup_mem = spec
        .hierarchy()
        .memory_levels
        .iter()
        .any(|l| l.role == seismic_operand::MemoryLevelRole::Workgroup)
        || limits.max_smem_bytes_per_cta > 0;

    let lhs_rank = if contract.lhs.access_map.is_empty() {
        contract.batch_axes.len() + contract.m_axes.len() + contract.k_axes.len()
    } else {
        contract.lhs.access_map.len()
    };
    let rhs_rank = if contract.rhs.access_map.is_empty() {
        contract.batch_axes.len() + contract.n_axes.len() + contract.k_axes.len()
    } else {
        contract.rhs.access_map.len()
    };
    let lhs_synth_ctx =
        synth_ctx_for_tensor_device_spec(spec, contract.lhs.tensor, lhs_rank, ctx.val_equiv);
    let rhs_synth_ctx =
        synth_ctx_for_tensor_device_spec(spec, contract.rhs.tensor, rhs_rank, ctx.val_equiv);

    let avail_smem = crate::physics::device_avail_smem_per_cta(spec);
    let supports_cp_async = matches!(
        spec.dialect_floor(),
        DialectVersionFloor::CudaPtx { sm_arch, .. } if sm_arch >= 80
    );
    Ok(ContractHardwareContext {
        lhs_synth_ctx,
        rhs_synth_ctx,
        max_grid: limits.max_grid_dim,
        max_smem_bytes_per_cta: avail_smem,
        has_workgroup_smem: has_workgroup_mem && avail_smem > 0,
        supports_cp_async,
        device_spec: spec,
        demand,
    })
}

/// DeviceSpec-native vertical provider for `ScheduledOpKind::Contract`.
///
/// Consumes `spec: &DeviceSpec` directly via [`derive_recipes_for_device_spec`],
/// [`DeviceSpec::matrix_atom_handles`] (with explicit `loader_a` / `loader_b`
/// constraints), and [`ResourceGraph::from_device_spec`].
pub fn propose_contract_frontier_for_device_spec(
    ctx: &ProviderPlanContext<'_>,
    spec: &DeviceSpec,
    demand: Option<MatrixOperandDemand>,
    req: &ContractProviderRequest<'_>,
) -> Result<ContractFrontierResult, String> {
    propose_contract_with_views(ctx, spec, demand, req, None, None)
}

pub(in crate::planning) fn propose_contract_with_views(
    ctx: &ProviderPlanContext<'_>,
    spec: &DeviceSpec,
    demand: Option<MatrixOperandDemand>,
    req: &ContractProviderRequest<'_>,
    program: Option<&seismic_loop_ir::compute::Computation>,
    deferred: Option<&mut Vec<FrontierCut>>,
) -> Result<ContractFrontierResult, String> {
    let hw = build_contract_hardware_context(ctx, spec, demand, req)?;
    propose_contract_frontier_inner(ctx, req, hw, program, deferred)
}

/// Zero-expansion vertical provider for `ScheduledOpKind::Contract` emitting
/// compact O(1) [`crate::planning::family::RealizationFamily`] entries
/// (`Singleton` for MMA, AMX, direct MRW, exact serial; ONE `Parametric`
/// [`crate::planning::family::ContractSplitFamilySpec`] per legal split-K MRW
/// parent).
pub fn propose_contract_families_for_device_spec(
    ctx: &ProviderPlanContext<'_>,
    spec: &DeviceSpec,
    demand: Option<MatrixOperandDemand>,
    req: &ContractProviderRequest<'_>,
    origin: seismic_loop_ir::compute::SourceOrigin,
) -> Result<ContractFamiliesResult, String> {
    propose_contract_families_with_views(ctx, spec, demand, req, origin, None, None)
}

/// Zero-expansion view-aware vertical provider for `ScheduledOpKind::Contract`.
#[allow(clippy::too_many_arguments)]
pub fn propose_contract_families_with_views(
    ctx: &ProviderPlanContext<'_>,
    spec: &DeviceSpec,
    demand: Option<MatrixOperandDemand>,
    req: &ContractProviderRequest<'_>,
    origin: seismic_loop_ir::compute::SourceOrigin,
    program: Option<&seismic_loop_ir::compute::Computation>,
    deferred: Option<&mut Vec<FrontierCut>>,
) -> Result<ContractFamiliesResult, String> {
    let hw = build_contract_hardware_context(ctx, spec, demand, req)?;
    let device = hw.device_spec;
    let prepared = prepare_contract_candidates(ctx, req, hw, program, deferred)?;
    let PreparedContractCandidates {
        form,
        all_plane_recipes,
        solved_bundles,
        mut split_domain,
        mut rejected_reasons,
        mut cuts,
        b_bound,
        m_bound,
        n_bound,
        k_bound,
        priced,
        output_repr,
    } = prepared;

    let mut families: Vec<crate::planning::family::RealizationFamily> =
        Vec::with_capacity(solved_bundles.len() * 2);
    let output_repr = Some(output_repr);
    for bundle in &solved_bundles {
        if !m_bound.overlaps_eligibility(&bundle.alternative.eligibility) {
            rejected_reasons.push(format!(
                "{}: ineligible for proven M in [{}, {:?}] (min={}, max={:?}, div={})",
                bundle.alternative.diagnostic_label,
                m_bound.lower(),
                m_bound.upper(),
                bundle.alternative.eligibility.min_extent,
                bundle.alternative.eligibility.max_extent,
                bundle.alternative.eligibility.divisibility
            ));
            continue;
        }
        match local_price(&bundle.alternative, device, priced) {
            Ok(local_cost_ns) => {
                let continuation = ContinuationSignature::global_row_major(
                    output_repr,
                    16,
                    &bundle.alternative.eligibility,
                );
                let effects = EffectBarrierContract::from_fences(
                    &bundle.derived_fences,
                    bundle.preserves_exact_order,
                    false,
                );
                let mut direct = FrontierAlternative::new(
                    bundle.alternative.clone(),
                    bundle.local_layout.clone(),
                    bundle.derived_fences.clone(),
                    continuation,
                    effects,
                    local_cost_ns,
                );
                if let Some(domain) = &mut split_domain {
                    if let Some(param_family) = domain.to_parametric_family(
                        &direct,
                        origin,
                        device,
                        req.origin,
                        &mut rejected_reasons,
                        &mut cuts,
                    ) {
                        families.push(crate::planning::family::RealizationFamily::Parametric(
                            std::sync::Arc::new(param_family),
                        ));
                    }
                }
                if !priced {
                    mark_frontier_symbolic(&mut direct);
                }
                families.push(singleton_family_from_frontier(origin, direct));
            }
            Err(err) => {
                rejected_reasons.push(format!(
                    "{}: hardware rejected: {err}",
                    bundle.alternative.physical_spec.id
                ));
            }
        }
    }

    if !priced {
        cuts.push(FrontierCut::Provider {
            detail: format!(
                "{} contraction requires a served point for [B,M,N,K] in {:?}",
                req.origin,
                [b_bound, m_bound, n_bound, k_bound],
            ),
        });
    }
    let frontier = FamilyFrontier::from_families(families, rejected_reasons, cuts)?;
    Ok(ContractFamiliesResult {
        frontier,
        plane_recipes: all_plane_recipes,
        form,
    })
}

/// A CPU packet owns independent output columns. The multiplication stays in
/// the source coordinate, so the binder checks the block ordinal before it
/// can overflow or translate the reduction outside the physical record.
struct CpuPanel {
    lanes: u32,
    width: u32,
    lhs_dtype: DType,
    window: Option<ProofObligation>,
    quantize: bool,
}

/// Joint multi-accumulator tile register budget for coupled horizontal sibling
/// contractions (`dense_expand`'s `gate + up -> SiLU(gate) * up`) sharing one
/// activation operand `A` across `sibling_count` weight streams `B_0..B_{S-1}`.
///
/// Shared `A` is loaded once into SMEM/registers per `K` tile; each sibling
/// owns live register accumulators `acc_s` before running the coupled epilogue
/// directly in registers. When `total_regs > max_regs_per_thread`, joint
/// multi-accum tiling is rejected so the unfused/segmented horizontal frontier
/// candidate competes on DRAM traffic vs occupancy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoupledContractTileBudget {
    pub sibling_count: u32,
    pub shared_a_regs: u32,
    pub per_sibling_accum_regs: u32,
    pub b_frag_regs: u32,
    pub total_regs: u32,
    pub fits_register_limit: bool,
}

/// Evaluate whether `sibling_count` coupled sibling contractions fit inside
/// `device`'s `HardExecutionLimits` register file while sharing `A` in
/// registers/SMEM and holding all `sibling_count` accumulators live.
pub fn evaluate_coupled_contract_tile_budget(
    device: &DeviceSpec,
    sibling_count: u32,
    shared_a_regs: u32,
    per_sibling_accum_regs: u32,
    b_frag_regs: u32,
) -> CoupledContractTileBudget {
    let total_accum_regs = per_sibling_accum_regs.saturating_mul(sibling_count.max(1));
    let total_regs = total_accum_regs
        .saturating_add(shared_a_regs)
        .saturating_add(b_frag_regs);
    let max_regs = device
        .limits()
        .residency
        .reported()
        .map_or(u32::MAX, |r| r.max_regs_per_thread);
    CoupledContractTileBudget {
        sibling_count: sibling_count.max(1),
        shared_a_regs,
        per_sibling_accum_regs,
        b_frag_regs,
        total_regs,
        fits_register_limit: total_regs <= max_regs,
    }
}

fn cpu_window(
    index: &PureExpr,
    params: &[seismic_loop_ir::RegionParam],
    pitch: u32,
    width: u32,
    origin: &str,
) -> Option<ProofObligation> {
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_loop_ir::{PureBinaryOp, RegionParam};
    let PureExpr::Binary { op: PureBinaryOp::Mul, lhs, rhs, dtype: DType::U32 } = index else {
        return None;
    };
    let (value, stride) = match (lhs.as_ref(), rhs.as_ref()) {
        (v, PureExpr::Const(ReferenceScalar::U32(s)))
        | (PureExpr::Const(ReferenceScalar::U32(s)), v) => (v, *s),
        _ => return None,
    };
    // Preserve complete activation blocks and their hierarchical scales.
    if stride == 0 || !u64::from(stride).is_multiple_of(seismic_lang::cpu::CPU_Q8_VALUES) {
        return None;
    }
    let value = match value {
        PureExpr::Cast { arg, from: DType::U32, to: DType::U32 } => arg.as_ref(),
        v => v,
    };
    let PureExpr::Val(id) = value else { return None };
    if !params.contains(&RegionParam::Scalar(*id, DType::U32)) {
        return None;
    }
    Some(ProofObligation::ExtentAtMost {
        origin: origin.to_owned(),
        expr: SymExpr::Param(*id),
        max_cap: u64::from(pitch.checked_sub(width)? / stride),
    })
}

fn cpu_packed_panel(
    program: &seismic_loop_ir::compute::Computation,
    req: &ContractProviderRequest<'_>,
    hw: &ContractHardwareContext<'_>,
    facts: &ValEquiv,
    map: &ContractionMap,
    rhs: &OperandFormat,
    site_exact: bool,
) -> Option<CpuPanel> {
    use seismic_lang::registry::{self, RepresentationKind};
    use crate::planning::partition::find_physical_view;
    let device = hw.device_spec;
    let lanes = device.cpu_simd_lanes().filter(|l| *l > 1 && l.is_power_of_two())?;
    let spec = req.spec;
    // Admit unbatched (`batch_axes = []`) AND grouped batched (`batch_axes = [g]`)
    // contractions over packed-row weights.
    if spec.batch_axes.len() > 1
        || spec.m_axes.len() != 1
        || spec.n_axes.len() != 1
        || spec.k_axes.len() != 1
    {
        return None;
    }
    let RepresentationKind::PackedRows(layout) = rhs.kind() else { return None };
    let profile = registry::decode_axes(rhs.repr())?.profile();
    let group = u32::from(rhs.planes()?.group_elems);
    // Admit dense F32, BF16, and F16 LHS activations (BF16/F16 widen in-register
    // and are priced via calibrated `CpuScalarOp::{Bf16ToF32, F16ToF32}`), AND
    // allow arbitrary validated pointwise or `CoupledContractEpilogue` epilogues
    // executed directly on the register accumulator tile before store.
    let lhs_dtype = if spec.lhs.use_repr == registry::dense(DType::F32) {
        DType::F32
    } else if spec.lhs.use_repr == registry::dense(DType::BF16) {
        DType::BF16
    } else if spec.lhs.use_repr == registry::dense(DType::F16) {
        DType::F16
    } else {
        return None;
    };
    if spec.accum_dtype != DType::F32 || spec.outputs.len() != 1
        || spec.lhs.input_transform.is_some() || spec.rhs.input_transform.is_some()
        || !layout.group().is_power_of_two() || !group.is_power_of_two() || group > layout.group()
    {
        return None;
    }
    let dim = |e: &SymExpr| facts.eval_sym_u32(e);
    let [m, n, width] = [dim(&map.logical_m)?, dim(&map.logical_n)?, dim(&map.logical_k)?];
    let a = find_physical_view(program, spec.lhs.tensor)?;
    let b = find_physical_view(program, spec.rhs.tensor)?;
    let (am, ac, bn, bk, a_inner_contiguous, b_inner_contiguous) = if spec.batch_axes.is_empty() {
        let ([am, ac], [bn, bk]) = (a.extents.as_slice(), b.extents.as_slice()) else {
            return None;
        };
        let pitch = dim(bk)?;
        let a_ok = matches!(a.strides.as_slice(), [r, c] if dim(r) == Some(width) && dim(c) == Some(1));
        let b_ok = matches!(b.strides.as_slice(), [r, c] if dim(r) == Some(pitch) && dim(c) == Some(1));
        (am, ac, bn, bk, a_ok, b_ok)
    } else {
        let batch = map.batched_rank3.as_ref()?;
        let (am, ac, a_ok) = match a.extents.as_slice() {
            [e0, e1, e2] => {
                let (m_ext, k_ext) = if batch.a_group_axis == 0 { (e1, e2) } else { (e0, e2) };
                let ok = a.strides.last().is_some_and(|c| dim(c) == Some(1));
                (m_ext, k_ext, ok)
            }
            [e0, e1] => {
                let ok = matches!(a.strides.as_slice(), [r, c] if dim(r) == Some(width) && dim(c) == Some(1));
                (e0, e1, ok)
            }
            _ => return None,
        };
        let (bn, bk, b_ok) = match b.extents.as_slice() {
            [e0, e1, e2] => {
                let (n_ext, k_ext) = if batch.b_group_axis == 0 { (e1, e2) } else { (e0, e2) };
                let ok = b.strides.last().is_some_and(|c| dim(c) == Some(1));
                (n_ext, k_ext, ok)
            }
            _ => return None,
        };
        (am, ac, bn, bk, a_ok, b_ok)
    };
    let pitch = dim(bk)?;
    if dim(am)? != m || dim(ac)? != width || dim(bn)? != n || pitch < width
        || a.repr != spec.lhs.use_repr || b.repr != spec.rhs.use_repr
        || a.storage == b.storage || req.output.is_some_and(|(o, _)| o == a.storage || o == b.storage)
        || a.slab.is_some() || b.slab.is_some()
        || !a_inner_contiguous || !b_inner_contiguous
        || facts.layout_of(spec.rhs.tensor).is_some_and(|l| !l.contiguous)
    {
        return None;
    }
    let window = if let Some(offset) = &map.origins {
        if offset.a_row.is_some() || offset.a_k.is_some() || offset.b_row.is_some()
            || !matches!(spec.rhs.access_map.last(), Some(PureExpr::Binary { dtype: DType::U32, .. }))
        {
            return None;
        }
        Some(cpu_window(offset.b_k.as_ref()?, &program.params, pitch, width, req.origin)?)
    } else {
        None
    };
    // Legality of CPU Q8 activation quantization is owned solely by
    // `PrecisionContract` + `DeviceSpec` (no sidecar boolean gate).
    let quantize = !site_exact && group >= 16
        && profile.codes.fits_i8() && profile.local.group == group
        && profile.upper.is_none_or(|u| u64::from(u.group) == seismic_lang::cpu::CPU_Q8_VALUES)
        && device.cpu_q8_dot().is_some()
        && evaluate_narrowing_admission_with_floors(
            lhs_dtype, NarrowingTarget::I8, req.precision, req.exact_floors,
            site_exact, spec.precision_target.as_ref(), req.provenance, true, true, None,
        ).numerically_admissible;
    Some(CpuPanel { lanes, width, lhs_dtype, window, quantize })
}

struct PreparedContractCandidates<'a> {
    form: ContractForm,
    all_plane_recipes: Vec<PlaneAccessRecipe>,
    solved_bundles: Vec<SolvedCandidateBundle>,
    split_domain: Option<ContractSplitDomain<'a>>,
    rejected_reasons: Vec<String>,
    cuts: Vec<FrontierCut>,
    b_bound: Extent,
    m_bound: Extent,
    n_bound: Extent,
    k_bound: Extent,
    priced: bool,
    output_repr: seismic_lang::ids::RepresentationId,
}

fn prepare_contract_candidates<'a>(
    ctx: &ProviderPlanContext<'_>,
    req: &ContractProviderRequest<'_>,
    hw: ContractHardwareContext<'_>,
    program: Option<&seismic_loop_ir::compute::Computation>,
    deferred: Option<&'a mut Vec<FrontierCut>>,
) -> Result<PreparedContractCandidates<'a>, String> {
    let spec = req.spec;
    let form = classify_contract_form(spec, ctx.val_equiv);

    // Proven symbolic dimension intervals for legality/proofs/bounds (NEVER placeholders).
    let b_bound = resolve_axes_bound(&spec.batch_axes, ctx.val_equiv);
    let m_bound = resolve_axes_bound(&spec.m_axes, ctx.val_equiv);
    let n_bound = resolve_axes_bound(&spec.n_axes, ctx.val_equiv);
    let k_bound = resolve_axes_bound(&spec.k_axes, ctx.val_equiv);

    let static_m = m_bound.exact();
    let static_n = n_bound.exact();
    let static_k = k_bound.exact();

    // Construct a symbolic launch even when there is no supplied price point.
    let logical_m = sym_product_expr(&spec.m_axes);
    let logical_n = sym_product_expr(&spec.n_axes);
    let logical_k = sym_product_expr(&spec.k_axes);
    let logical_b = sym_product_expr(&spec.batch_axes);
    let estimate = |expr, bound, role| req.contract_axes.cost_extent(ctx, expr, bound, Some(role));
    let probes = [
        estimate(&logical_b, b_bound, ContractAxisRole::Group),
        estimate(&logical_m, m_bound, ContractAxisRole::Rows),
        estimate(&logical_n, n_bound, ContractAxisRole::Width),
        estimate(&logical_k, k_bound, ContractAxisRole::Width),
    ];
    let priced = probes.iter().all(|probe| probe.priced().is_some());
    let [est_b, est_m, est_n, est_k] = probes.map(|probe| probe.point());

    // 1. Synthesize A (lhs) and W (rhs) PlaneAccessRecipes through Lane C.
    let lhs_fmt = repr_to_operand_format(spec.lhs.use_repr)?;
    let rhs_fmt = repr_to_operand_format(spec.rhs.use_repr)?;

    let lhs_synth_ctx = hw.lhs_synth_ctx.clone();
    let rhs_synth_ctx = hw.rhs_synth_ctx.clone();

    let lhs_recipes = synthesize_plane_access_recipes(
        &OperandFamilySpec::Contraction {
            format: lhs_fmt.clone(),
            static_n: static_m,
            static_k,
        },
        &lhs_synth_ctx,
    );
    let rhs_recipes = synthesize_plane_access_recipes(
        &OperandFamilySpec::Contraction {
            format: rhs_fmt.clone(),
            static_n,
            static_k,
        },
        &rhs_synth_ctx,
    );

    let mut all_plane_recipes = Vec::with_capacity(lhs_recipes.len() + rhs_recipes.len());
    all_plane_recipes.extend(lhs_recipes.iter().cloned());
    all_plane_recipes.extend(rhs_recipes.iter().cloned());

    // 2. Hardware limits & precision floor context (per-atom narrowing discharged per candidate).
    let max_grid = hw.max_grid;
    let tiled_grid = |m: u64, tile_m: u32, tile_n: u32| {
        ContractGrid::new(
            [est_n.div_ceil(u64::from(tile_n)), m.div_ceil(u64::from(tile_m)), est_b],
            max_grid,
        )
    };
    let max_smem_bytes_per_cta = hw.max_smem_bytes_per_cta;
    let has_workgroup_smem = hw.has_workgroup_smem;
    let site_exact = ctx.exact_precision
        || crate::planning::contract::contract_requires_exact(
            spec, req.precision, req.exact_floors, req.provenance,
        );

    // 3. Base proof obligations consumed by the contraction.
    let mut base_obligations: Vec<ProofObligation> = Vec::new();
    if let ContractForm::MultiAxisK {
        contiguous_k_proven,
        ..
    } = form
    {
        if contiguous_k_proven {
            let flat_k = sym_product_expr(&spec.k_axes);
            push_unique_obligation(
                &mut base_obligations,
                ProofObligation::DimEqual {
                    origin: req.origin.to_string(),
                    lhs: flat_k.clone(),
                    rhs: flat_k,
                },
            );
            let k_align = lhs_synth_ctx.origin_align_bytes.min(16).max(2);
            if let Some(axis_a) = operand_physical_pitch_axis(
                &spec.lhs,
                &spec.batch_axes,
                &spec.m_axes,
                &spec.k_axes,
                None,
            ) {
                push_unique_obligation(
                    &mut base_obligations,
                    ProofObligation::AlignedStride {
                        origin: req.origin.to_string(),
                        tensor: spec.lhs.tensor,
                        axis: axis_a,
                        align_bytes: k_align,
                    },
                );
            }
            if let Some(axis_b) = operand_physical_pitch_axis(
                &spec.rhs,
                &spec.batch_axes,
                &spec.n_axes,
                &spec.k_axes,
                None,
            ) {
                push_unique_obligation(
                    &mut base_obligations,
                    ProofObligation::AlignedStride {
                        origin: req.origin.to_string(),
                        tensor: spec.rhs.tensor,
                        axis: axis_b,
                        align_bytes: rhs_synth_ctx.origin_align_bytes.min(16).max(2),
                    },
                );
            }
        }
    }
    let output_storage = req.output.map(|(storage, _)| storage);
    if let (Some(out_s), Some(lhs_s)) = (output_storage, req.lhs_storage) {
        if out_s != lhs_s && !ctx.val_equiv.proven_no_alias(out_s, lhs_s) {
            push_unique_obligation(
                &mut base_obligations,
                ProofObligation::NoAlias {
                    origin: req.origin.to_string(),
                    a: out_s,
                    b: lhs_s,
                },
            );
        }
    }
    if let (Some(out_s), Some(rhs_s)) = (output_storage, req.rhs_storage) {
        if out_s != rhs_s && !ctx.val_equiv.proven_no_alias(out_s, rhs_s) {
            push_unique_obligation(
                &mut base_obligations,
                ProofObligation::NoAlias {
                    origin: req.origin.to_string(),
                    a: out_s,
                    b: rhs_s,
                },
            );
        }
    }

    let known_intervals = make_known_intervals_fn(ctx.val_equiv);
    let mut rejected_reasons: Vec<String> = Vec::new();
    let mut solved_bundles: Vec<SolvedCandidateBundle> = Vec::new();

    // Shared traffic / flop accounting.
    let lhs_elem_b = u64::from(lhs_fmt.bytes_per_block()).max(1);
    let lhs_blk_e = u64::from(lhs_fmt.elems_per_block()).max(1);
    let rhs_elem_b = u64::from(rhs_fmt.bytes_per_block()).max(1);
    let rhs_blk_e = u64::from(rhs_fmt.elems_per_block()).max(1);
    // A terminal store may narrow the value. Only a materialized accumulator
    // travels at its arithmetic width. A residual/activation map has its own
    // launch demand and must never be charged to the contraction's partials.
    let output_repr = req.output
        .filter(|_| spec.epilogue.as_ref().is_some_and(|ep| ep.is_direct_terminal_store()))
        .map_or_else(|| seismic_lang::registry::dense(spec.accum_dtype), |(_, repr)| repr);
    let output_format = repr_to_operand_format(output_repr)?;
    let output_elements = est_b.saturating_mul(est_m).saturating_mul(est_n);

    let traffic = ContractTraffic::new(
        spec, ctx.val_equiv, [est_b, est_m, est_n, est_k],
        [&lhs_fmt, &rhs_fmt, &output_format], [req.lhs_storage, req.rhs_storage],
    );
    let total_flops = 2.0 * est_b as f64 * est_m as f64 * est_n as f64 * est_k as f64;

    let sg = hw.device_spec.capabilities().subgroup.full_width_or_scalar();
    // Cooperative launches need whole subgroups. A spare partial warp
    // cannot participate in the reduction or own a matrix fragment.
    let warp_capacity = whole_subgroups_per_cta(hw.device_spec, sg);
    let is_indirect_moe = matches!(form, ContractForm::BatchedIndirectMoe { .. });
    let contiguous_k_ok = !matches!(
        form,
        ContractForm::MultiAxisK {
            contiguous_k_proven: false,
            ..
        }
    );

    let lhs_rank = if spec.lhs.access_map.is_empty() {
        spec.batch_axes.len() + spec.m_axes.len() + spec.k_axes.len()
    } else {
        spec.lhs.access_map.len()
    };
    let rhs_rank = if spec.rhs.access_map.is_empty() {
        spec.batch_axes.len() + spec.n_axes.len() + spec.k_axes.len()
    } else {
        spec.rhs.access_map.len()
    };
    // Helper to select plane plans + bind requirements for per-operand staging preferences.
    let select_planes_and_binds =
        |preferred_a: Option<StagingMode>, preferred_b: Option<StagingMode>| {
            let mut selected = Vec::with_capacity(lhs_recipes.len() + rhs_recipes.len());
            let mut lhs_sel = Vec::with_capacity(lhs_recipes.len());
            let mut rhs_sel = Vec::with_capacity(rhs_recipes.len());
            for r in &lhs_recipes {
                if let Some(plan) = r.select_plan(preferred_a).or_else(|| r.select_plan(None)) {
                    lhs_sel.push(plan.clone());
                    selected.push(plan);
                }
            }
            for r in &rhs_recipes {
                if let Some(plan) = r.select_plan(preferred_b).or_else(|| r.select_plan(None)) {
                    rhs_sel.push(plan.clone());
                    selected.push(plan);
                }
            }
            let mut binds = Vec::new();
            let mut obligations = base_obligations.clone();
            for (tensor, rank, plans) in [
                (spec.lhs.tensor, lhs_rank, &lhs_sel),
                (spec.rhs.tensor, rhs_rank, &rhs_sel),
            ] {
                for requirement in derive_bind_requirements_for_selected_plans(plans) {
                    if let BindRequirement::AlignedStride { plane_index: 0, align_bytes } = &requirement {
                        push_unique_obligation(&mut obligations, ProofObligation::AlignedOrigin {
                            origin: req.origin.to_owned(),
                            tensor,
                            align_bytes: *align_bytes,
                        });
                        // A vector dot has one base and no row-to-row displacement.
                        // Auxiliary planes retain their independent physical ranks.
                        if rank < 2 {
                            continue;
                        }
                    }
                    push_unique_bind_req(&mut binds, tensor, requirement);
                }
            }
            (selected, binds, obligations)
        };

    let param_bytes = compute_packed_abi_param_bytes([spec]);

    let is_standard_2d = lhs_rank == 2 && rhs_rank == 2;
    let is_batched_rank3 = lhs_rank == 3 && rhs_rank == 3 && !spec.batch_axes.is_empty();
    let is_multi_axis_k_3x2 = lhs_rank == 3
        && rhs_rank == 2
        && matches!(
            form,
            ContractForm::MultiAxisK {
                contiguous_k_proven: true,
                ..
            }
        );
    let lhs_is_dense = matches!(
        lhs_fmt.kind(),
        seismic_lang::registry::RepresentationKind::Dense(_)
    );
    let rhs_is_dense = matches!(
        rhs_fmt.kind(),
        seismic_lang::registry::RepresentationKind::Dense(_)
    );
    let mma_quote_ctx = MmaGeometryQuoteContext {
        dialect_floor: hw.device_spec.dialect_floor(),
        subgroup_width: sg,
        static_m,
        static_k: static_k.is_some(),
        est_k,
        acc_elem_bytes: dtype_bytes(spec.accum_dtype).max(4),
        output_dtype: match output_format.kind() {
            seismic_lang::registry::RepresentationKind::Dense(dtype) => Some(*dtype),
            _ => None,
        },
        lhs_is_dense,
        rhs_is_dense,
        lhs_elem_b,
        lhs_blk_e,
        rhs_elem_b,
        rhs_blk_e,
    };
    let mma_operand_ranks_legal = is_standard_2d || is_batched_rank3 || is_multi_axis_k_3x2;

    let mut cpu_panel = None;
    let contraction_map_res = if mma_operand_ranks_legal {
        derive_contraction_map_for_spec(
            spec,
            lhs_rank,
            rhs_rank,
            is_batched_rank3,
            is_multi_axis_k_3x2,
            &logical_m,
            &logical_n,
            &logical_k,
        ).and_then(|mut map| {
            if map.a_is_reshaped_rank3 && !dense_vector_coordinates(spec, &map, ctx.val_equiv) {
                return Err("flattened K requires the row-major coordinate major * width + minor".into());
            }
            cpu_panel = program.and_then(|p| cpu_packed_panel(
                p, req, &hw, ctx.val_equiv, &map, &rhs_fmt, site_exact,
            ));
            if let Some(panel) = &cpu_panel {
                // Specialization may have proved a dimension via its ABI binding.
                // Lowering needs that proven count independently of physical pitch.
                map.logical_k = SymExpr::Const(i64::from(panel.width));
            } else if !rhs_is_dense && map.origins.as_ref().is_some_and(|o| o.b_k.is_some()) {
                return Err("packed weight loader requires zero K origin".into());
            }
            if !rhs_is_dense && ctx.val_equiv.layout_of(spec.rhs.tensor).is_some_and(|f| !f.contiguous) {
                return Err("packed RHS requires contiguous codec storage".into());
            }
            Ok(map)
        })
    } else {
        Err(format!(
            "operand ranks ({lhs_rank}D, {rhs_rank}D) do not satisfy 2D, batched rank-3, or contiguous multi-axis K contract"
        ))
    };

    // A proven row-uniform K translation visits all C columns exactly once.
    // ContractTraffic otherwise sees an indirect axis with unknown reuse.
    let traffic = if cpu_panel.is_some() {
        ContractTraffic {
            first_reads: traffic.a_row.saturating_mul(est_m)
                .saturating_add(traffic.b_row.saturating_mul(est_n)),
            ..traffic
        }
    } else {
        traffic
    };
    let dense_float = |fmt: &OperandFormat| {
        matches!(
            fmt.kind(),
            seismic_lang::registry::RepresentationKind::Dense(DType::F16 | DType::BF16 | DType::F32)
        )
    };
    let dense_vector = dense_float(&lhs_fmt)
        && dense_float(&rhs_fmt)
        && spec.accum_dtype == DType::F32
        && spec.lhs.input_transform.is_none()
        && spec.rhs.input_transform.is_none()
        && contraction_map_res.as_ref().is_ok_and(|map| {
            dense_vector_coordinates(spec, map, ctx.val_equiv)
        });
    let exact_shape = b_bound.exact().is_some() && static_m.is_some()
        && static_n.is_some() && static_k.is_some();
    let proven_sector_align = |tensor: TensorId, rank: usize| -> Option<u32> {
        let layout = ctx.val_equiv.layout_of(tensor)?;
        if !layout.contiguous || layout.origin_align_bytes == 0 {
            return None;
        }
        if rank >= 2 {
            // `ValEquiv::derive_layout_fact` records `pitch_align_bytes == 0`
            // whenever the row stride is a `SymExpr` rather than a literal
            // `SymExpr::Const`. Resolve strictly through `ValEquiv::eval_sym_u64`
            // on the physical view's row stride when available; fail closed if
            // the stride remains symbolic or unproved.
            let pitch_align = if layout.pitch_align_bytes > 0 {
                layout.pitch_align_bytes
            } else {
                let view = program.and_then(|p| {
                    crate::planning::partition::find_physical_view(p, tensor)
                })?;
                if view.strides.len() < 2 {
                    return None;
                }
                let stride_elems = ctx
                    .val_equiv
                    .eval_sym_u64(&view.strides[view.strides.len() - 2])?;
                if stride_elems == 0 {
                    return None;
                }
                let row_bytes = stride_elems
                    .checked_mul(u64::from(dtype_bytes(view.decoded_dtype).max(1)))?;
                (row_bytes & row_bytes.wrapping_neg()).min(64) as u32
            };
            if pitch_align == 0 {
                return None;
            }
            Some(gcd_u32_local(layout.origin_align_bytes, pitch_align))
        } else {
            Some(layout.origin_align_bytes)
        }
    };
    enum LoadSite { Serial, Staged, Repeated }
    let dense_loads = |sectors: Option<u64>, site: LoadSite| {
        if !matches!(hw.device_spec.dialect_floor(), DialectVersionFloor::CudaPtx { sm_arch: 60.., .. })
            || !lhs_is_dense || !rhs_is_dense
        {
            return InstructionDemand::default();
        }
        let canonical = dense_vector && sg == 32
            && [spec.lhs.tensor, spec.rhs.tensor].iter().all(|&tensor|
                ctx.val_equiv.layout_of(tensor).is_none_or(|layout| layout.contiguous));
        // Serial lanes read one aligned element at a time, and adjacent
        // lanes are already at least a sector apart (4B alignment suffices).
        // Coalesced staged copies and contiguous warp-strided MRW loads cover
        // exact 32-byte sectors iff both operand origins (and row pitches) are
        // 32-byte aligned and row lengths are multiples of 32 bytes.
        let (sector_align, mapped) = match site {
            LoadSite::Serial => (4u32, true),
            LoadSite::Staged => (32u32, lhs_elem_b <= 4 && rhs_elem_b <= 4),
            LoadSite::Repeated => (32u32, lhs_elem_b <= 4 && rhs_elem_b <= 4),
        };
        let proven = exact_shape
            && mapped
            && canonical
            && [(spec.lhs.tensor, lhs_rank), (spec.rhs.tensor, rhs_rank)]
                .iter()
                .all(|&(tensor, rank)| {
                    proven_sector_align(tensor, rank).is_some_and(|align| {
                        align >= sector_align && align.is_multiple_of(sector_align)
                    })
                });
        InstructionDemand {
            global_load_sector_bytes: match sectors {
                Some(bytes) if proven => EventDemand::Exact(bytes),
                Some(bytes) if canonical => EventDemand::Conditional(bytes),
                _ => EventDemand::Unresolved,
            },
            ..Default::default()
        }
    };
    // The dense flattened-K route requires a proof of the coordinate map.
    // Keep the packed route on its own existing packet addressing law.
    let mrw_operand_ranks_legal = is_standard_2d
        || is_batched_rank3
        || (is_multi_axis_k_3x2 && (!rhs_is_dense || dense_vector));
    let subgroup_ops = hw.device_spec.capabilities().subgroup_ops;
    let can_reduce = sg > 1 && warp_capacity > 0 && subgroup_ops.shuffle;
    let mut cuts = Vec::new();
    // Direct lowering can prepend an instance axis to its accumulator.
    // Split-K's fixed partial layout cannot distinguish such instances.
    let distinct_partials = req.guards.iter().all(|guard| match guard {
        crate::planning::plan_graph::ControlGuard::ParFor { axes, .. } => axes.iter().all(|axis| {
            spec.materializes_axis(seismic_loop_ir::compute::to_loop_ir::iter_domain_primary_axis(axis))
        }),
        _ => true,
    });
    let dense_geometry = DenseDots { batch: est_b, m: est_m, n: est_n, k: est_k };
    let split_common_legal = lhs_is_dense
        && spec.accum_dtype == DType::F32
        && spec.outputs.len() == 1
        && spec.m_axes.len() == 1
        && spec.n_axes.len() == 1
        && spec.k_axes.len() == 1
        && spec.batch_axes.len() <= 1
        && spec.lhs.input_transform.is_none()
        && spec.rhs.input_transform.is_none()
        && distinct_partials
        && !site_exact
        && can_reduce
        && hw.device_spec.cpu_simd_lanes().is_none()
        && output_storage.is_none_or(|out| {
            Some(out) != req.lhs_storage && Some(out) != req.rhs_storage
        });
    let quant_split_legal = split_common_legal
        && !rhs_is_dense
        && mrw_operand_ranks_legal
        && contiguous_k_ok
        && contraction_map_res.as_ref().is_ok_and(|map| map.origins.is_none())
        // `contract_quantized.rs` uses `grid.z` directly for Split-K partitions
        // and forbids sharing `grid.z` with non-singleton / routed rank-3 groups.
        && (spec.batch_axes.is_empty() || (!is_indirect_moe && b_bound.exact() == Some(1)));
    let split_domain = if split_common_legal && (dense_vector || quant_split_legal) {
        let grid_z = u64::from(max_grid[2]);
        let (max_k_parts_lo, max_k_parts_hi, work_model) = if dense_vector {
            // The emitted cuts floor(p*K/S) are strictly increasing exactly
            // when S <= K. Inactive lanes contribute the additive identity,
            // including for single-element slices. Z encodes g*S+p.
            (
                k_bound.lower(),
                k_bound.upper().unwrap_or(grid_z),
                SplitWorkModel::Dense {
                    lhs_elem_bytes: lhs_elem_b,
                    rhs_elem_bytes: rhs_elem_b,
                    traffic,
                },
            )
        } else {
            // Quantized MRW interleaves K-subblocks (standard) or 64-element
            // K-blocks (`Layout::Mma16`) across `grid.z`. Any partition index
            // past the last non-empty work unit executes zero K iterations
            // and is strictly dominated.
            let mrw_warps = warp_capacity.min(4);
            let mrw_rows_per_warp = if is_indirect_moe { 2u32 } else { 4u32 };
            let mrw_tile_n = mrw_warps * mrw_rows_per_warp;
            let mrw_block_threads = sg * mrw_warps;
            let is_mma16 = matches!(
                rhs_fmt.kind(),
                seismic_lang::registry::RepresentationKind::PackedRows(rl)
                    if rl.layout == seismic_lang::registry::Layout::Mma16
            ) && matches!(sg, 32 | 64)
                && mrw_tile_n >= 16
                && mrw_tile_n.is_multiple_of(16)
                && mrw_block_threads >= 32
                && mrw_block_threads.is_multiple_of(32)
                && (mrw_block_threads / 32).is_multiple_of(mrw_tile_n / 16);
            let k_units = |k_val: u64| -> u64 {
                if is_mma16 {
                    let warps_per_tile = u64::from((mrw_block_threads / 32) / (mrw_tile_n / 16)).max(1);
                    (k_val / 64).div_ceil(warps_per_tile)
                } else {
                    let group_elems = rhs_fmt
                        .planes()
                        .map_or(rhs_fmt.elems_per_block(), |p| u32::from(p.group_elems))
                        .max(1);
                    let total_subs = k_val.div_ceil(u64::from(group_elems));
                    total_subs.div_ceil(u64::from(sg.max(1)))
                }
            };
            (
                k_units(k_bound.lower()),
                k_bound.upper().map_or(grid_z, k_units),
                SplitWorkModel::Quantized,
            )
        };
        let max_parts = max_k_parts_lo.min(
            b_bound.upper().map_or(0, |g| grid_z / g.max(1)),
        );
        let omitted_start = (max_parts + 1).max(2);
        let possible_end = max_k_parts_hi.min(grid_z / b_bound.lower().max(1));
        if omitted_start <= possible_end {
            cuts.push(FrontierCut::Provider {
                detail: format!(
                    "{} split-K S={omitted_start}..={possible_end} requires tighter shape bounds (K={k_bound:?}, G={b_bound:?}, Z={grid_z})",
                    req.origin,
                ),
            });
        }
        (max_parts >= 2).then_some(ContractSplitDomain {
            deferred,
            dots: dense_geometry,
            work_model,
            priced,
            exact_shape,
            max_partitions: max_parts as u32,
            output_bytes: traffic.stores,
            output_elements,
        })
    } else {
        None
    };

    // ------------------------------------------------------------------------
    let ordered_output = spec.epilogue.as_ref().is_some_and(|ep| !ep.is_direct_terminal_store());

    // A thread matrix unit (Intel AMX `BF16`, `F16`, and `S8`) consumes one
    // complete intrinsic tile per worker CTA. The native packer zero-pads the
    // final M/N/K fragments, so traffic counts valid extents and work counts
    // whole instructions. Supports both unbatched and batched (`G`) domains as
    // well as pointwise/multi-accum epilogues executed on the spilled F32 tile
    // register buffer before final store.
    if let (Some(simd_lanes), Ok(map)) = (hw.device_spec.cpu_simd_lanes(), &contraction_map_res) {
        let caps = hw.device_spec.capabilities();
        let amx_rank_ok = (is_standard_2d && spec.batch_axes.is_empty())
            || (spec.batch_axes.len() == 1 && map.batched_rank3.is_some());
        let amx_output_ok = ordered_output
            || output_repr == seismic_lang::registry::dense(DType::F32)
            || output_repr == seismic_lang::registry::dense(DType::I32);
        if !site_exact && lhs_is_dense && amx_rank_ok
            && map.origins.is_none() && spec.outputs.len() == 1 && amx_output_ok
            && [spec.lhs.tensor, spec.rhs.tensor].iter().all(|&t|
                ctx.val_equiv.layout_of(t).is_none_or(|layout| layout.contiguous))
            && caps.matrix_atoms.iter().any(|a| a.amx_input(&caps.execution_mode_edges).is_some())
        {
            let recipes = |fmt: &OperandFormat, role| {
                derive_recipes_for_device_spec_for_role(fmt, hw.device_spec, hw.demand, role)
            };
            for (a_recipe, b_recipe, atom) in enumerate_compatible_mma_recipe_pairs(
                &recipes(&lhs_fmt, MatrixOperandRole::LhsA),
                &recipes(&rhs_fmt, MatrixOperandRole::RhsB), None, None,
            ) {
                let Some(elem @ (MatrixElem::BF16 | MatrixElem::F16 | MatrixElem::S8)) =
                    atom.amx_input(&caps.execution_mode_edges) else { continue };
                // Only dense direct-native AMX tiles are lowered by `lower_contract_cpu_tiled_mma`.
                // Reject `QuantizeActivationI8`, quantized `B` weights, and `DirectNative(S8)`
                // direct stores into `F32` (without an `S32 -> F32` group-fold/conversion path)
                // so raw `int32_t` bits or un-quantized bytes can never reach an AMX tile.
                let (a_dequant, b_dequant) = match elem {
                    MatrixElem::BF16 | MatrixElem::F16 => {
                        if !dense_vector
                            || spec.accum_dtype != DType::F32
                            || a_recipe.view() != OperandView::DirectNative(elem)
                            || b_recipe.view() != OperandView::DirectNative(elem)
                        {
                            continue;
                        }
                        (InlineDequantStage::None, InlineDequantStage::None)
                    }
                    MatrixElem::S8 => {
                        let direct_i32_out = matches!(
                            output_format.kind(),
                            seismic_lang::registry::RepresentationKind::Dense(DType::I32)
                        );
                        if !dense_vector
                            || a_recipe.format().planes().is_some()
                            || b_recipe.format().planes().is_some()
                            || a_recipe.view() != OperandView::DirectNative(MatrixElem::S8)
                            || b_recipe.view() != OperandView::DirectNative(MatrixElem::S8)
                            || spec.accum_dtype != DType::I32
                            || (!ordered_output && !direct_i32_out)
                        {
                            rejected_reasons.push(
                                "CPU AMX S8 rejected: requires dense DirectNative(S8) operands and I32 output (no AMX group-fold lowerer yet)".into(),
                            );
                            continue;
                        }
                        (InlineDequantStage::None, InlineDequantStage::None)
                    }
                    _ => continue,
                };
                let admission = [
                    (MatrixOperandRole::LhsA, &lhs_fmt, &a_recipe),
                    (MatrixOperandRole::RhsB, &rhs_fmt, &b_recipe),
                ].into_iter().try_for_each(|(role, format, recipe)| {
                    evaluate_matrix_side_admission(role, format, recipe, elem, spec.accum_dtype,
                        hw.device_spec, req.precision, req.exact_floors, site_exact,
                        spec.precision_target.as_ref(), req.provenance, req.range_proof).map(|_| ())
                });
                if let Err(err) = admission {
                    rejected_reasons.push(format!("CPU matrix operand rejected: {err}"));
                    continue;
                }
                let (tile_m, tile_n, tile_k) = (atom.m, atom.n, atom.k);
                let index = caps.matrix_atoms.iter().position(|a| a == &atom)
                    .expect("matrix recipe references an opened instruction");
                let id = format!("contract_cpu_matrix_{index}_{elem:?}");
                let tiles = match tiled_grid(est_m, tile_m, tile_n).and_then(|grid| {
                    // One AMX accumulator tile is live. It occupies a tile
                    // register, independent of the SIMD vector register file.
                    check_contract_launch_limits(hw.device_spec, [1; 3], 0, 0, param_bytes, 1,
                        grid.physical).map(|()| grid)
                }) {
                    Ok(grid) => grid,
                    Err(err) => {
                        rejected_reasons.push(format!("{id}: {err}"));
                        continue;
                    }
                };
                let LocalLayoutSolveResult { layout, derived_fences, proof_obligations } =
                    solve_launch_local_layout(&[], max_smem_bytes_per_cta, &known_intervals)?;
                let (selected_planes, bind_requirements, mut obligations) = select_planes_and_binds(
                    Some(StagingMode::DirectLaneRegister), Some(StagingMode::DirectLaneRegister),
                );
                for ob in proof_obligations { push_unique_obligation(&mut obligations, ob); }
                let load = TileAsyncLoadKind::DirectDeviceTensor { access_mode: AccessMode::Default };
                let epilogue = if ordered_output {
                    EpilogueFusionPolicy::SharedStageFusedConsumer
                } else {
                    EpilogueFusionPolicy::DirectStoreMasked
                };
                let tile_pipeline = TilePipelineSpec {
                    mma: atom.clone(), tile_m, tile_n, tile_k, k_substeps: 1, stage_count: 1,
                    register_buffered_copy: false, a_load: load.clone(), b_load: load,
                    a_dequant, b_dequant,
                    warp_split: WarpRoleSplit::Uniform { warps_m: 1, warps_n: 1 },
                    cta_swizzle: CtaSwizzlePolicy::None, smem_layout: layout.clone(),
                    a_swizzle: None, b_swizzle: None, epilogue,
                    cpu_reg_tile: Some((tile_m, tile_n.div_ceil(simd_lanes))),
                };
                let requests = traffic.mma(tiles, &tile_pipeline);
                let issued = tiles.tiles() as f64 * est_k.div_ceil(u64::from(tile_k)) as f64;
                let amx_instr = InstructionDemand::default();
                let grid_axis = |extent: &SymExpr, tile: u32| SymExpr::CeilDiv(
                    Box::new(extent.clone()), Box::new(SymExpr::Const(i64::from(tile))),
                ).simplify();
                let realization = Box::new(ContractMmaRealization {
                    contract_map: map.clone(), a_recipe, b_recipe, tile_pipeline,
                    mapping: ExecutionMapping::CpuSimd { worker_axis: 0, simd_axis: 0, simd_lanes },
                    use_cp_async: false, streaming_loads: false, smem_swizzle: None,
                    symbolic_grid: [
                        grid_axis(&logical_n, tile_n),
                        grid_axis(&logical_m, tile_m),
                        logical_b.clone(),
                    ],
                });
                solved_bundles.push(SolvedCandidateBundle {
                    alternative: ExecutableAlternative {
                        payload: TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractTensorCoreMma {
                            form, mma_target: payload_mma_target_for_atom(&atom), tile_m, tile_n, tile_k,
                            block_threads: 1, realization,
                        }),
                        diagnostic_label: "contract_cpu_matrix",
                        phases: vec![ExecutionPhaseSpec::single_launch(0, "cpu_matrix")],
                        selected_planes, local_temps: Vec::new(),
                        eligibility: CandidateEligibility {
                            min_extent: 1, max_extent: None, divisibility: 1,
                        },
                        proof_obligations: obligations, bind_requirements,
                        physical_spec: PhysicalCandidateSpec {
                            id, block_threads: 1, subgroup_width: sg,
                            estimated_grid: tiles.physical.map(u64::from), smem_bytes: 0,
                            regs_per_thread: 1, union_tax_extra_regs: 0,
                            compute: crate::planner::ComputeDemand::proposed_matrix(
                                index,
                                issued * f64::from(2 * tile_m * tile_n * tile_k),
                            ),
                            link_us: 0.0, global_bytes: requests.global_bytes, l2_bytes: 0,
                            repeated_read_bytes: requests.repeated_read_bytes,
                            instruction_demand: amx_instr, workgroup_traffic: None,
                            dynamic_barriers_per_cta: EventDemand::Exact(0), launch_count: 1,
                        },
                    },
                    local_layout: layout, derived_fences, preserves_exact_order: false,
                });
            }
        }
    }

    // Candidate 1: TensorCoreMma (enumerate ALL compatible (A, B, MatrixAtomContract) pairs)
    // ------------------------------------------------------------------------
    if site_exact {
        rejected_reasons.push(
            "TensorCoreMma rejected: exact precision / exact floor active".to_string(),
        );
    } else if let Err(rank_err) = &contraction_map_res {
        rejected_reasons.push(format!("TensorCoreMma rejected: {rank_err}"));
    } else if ordered_output && spec.accum_dtype != DType::F32 {
        rejected_reasons.push("ordered MMA output body needs F32 accumulator binding".into());
    } else if contraction_map_res.as_ref().is_ok_and(|map| map.origins.is_some()) {
        rejected_reasons.push("TensorCoreMma requires normalized operand origins".into());
    } else if spec.outputs.len() != 1 {
        rejected_reasons.push(format!(
            "TensorCoreMma rejected: single-output contraction required, got {} outputs",
            spec.outputs.len()
        ));
    } else if !has_workgroup_smem || sg == 1 || warp_capacity == 0 {
        rejected_reasons.push(
            "TensorCoreMma rejected: target lacks workgroup SMEM or multi-lane subgroups".to_string(),
        );
    } else if !contiguous_k_ok {
        rejected_reasons.push(
            "TensorCoreMma rejected: multi-axis K contiguity is not proven".to_string(),
        );
    } else if hw.device_spec.capabilities().matrix_atoms.is_empty() {
        rejected_reasons.push(
            "TensorCoreMma rejected: DeviceSpec advertises no enabled matrix_atoms".to_string(),
        );
    } else {
        // Enumerate ALL enabled MatrixAtomSpecs FIRST (no homogeneous-only or
        // F16/BF16-only pre-gate), then discharge side-specific (LhsA -> atom.a,
        // RhsB -> atom.b) precision, narrowing, range, and loader obligations per
        // candidate, leaving speed ranking strictly to search.
        let matrix_recipes = |fmt: &OperandFormat, role| {
            derive_recipes_for_device_spec_for_role(fmt, hw.device_spec, hw.demand, role)
        };
        let compatible_pairs = enumerate_compatible_mma_recipe_pairs(
            &matrix_recipes(&lhs_fmt, MatrixOperandRole::LhsA),
            &matrix_recipes(&rhs_fmt, MatrixOperandRole::RhsB),
            None,
            None,
        );
        if compatible_pairs.is_empty() {
            rejected_reasons.push(
                "TensorCoreMma rejected: no compatible (A, B) executable recipe pair with matching MatrixAtomContract for enabled DeviceSpec matrix_atoms".to_string(),
            );
        }
        let mut sig_counts: std::collections::BTreeMap<String, usize> =
            std::collections::BTreeMap::new();
        for (a_recipe, b_recipe, mma_spec) in compatible_pairs {
            let index = hw.device_spec.capabilities().matrix_atoms.iter()
                .position(|atom| atom == &mma_spec)
                .expect("device operand recipes must refer to an opened matrix atom");
            let mma_atom_index = index;
            if !crate::matrix_atom_supported_by_tiled_mma(&mma_spec, hw.device_spec.dialect_floor())
            {
                rejected_reasons.push(format!(
                    "TensorCoreMma rejected: MatrixAtomScope::{:?} is not supported by GPU tiled MMA pipeline on {:?}",
                    mma_spec.scope,
                    hw.device_spec.dialect_floor()
                ));
                continue;
            }
            let default_tile_k = 32u32
                .max(mma_spec.k)
                .next_multiple_of(mma_spec.k.max(1));
            // Single-owner dequant classification shared with `operand_stage`:
            // derive `probe_a_dequant` / `probe_b_dequant` BEFORE accumulator
            // admission so `(DType::F32, MatrixElem::S32)` is bound strictly to
            // an actual proven `QuantizedInt8GroupFold` (with group scales and
            // exact S32/i23 bounds), never bare `b_dequant = None`.
            let Some(probe_a_dequant) = crate::operand_stage::derive_operand_dequant_stage(
                &a_recipe,
                MatrixOperandRole::LhsA,
                &mma_spec,
                default_tile_k,
                hw.device_spec,
            ) else {
                rejected_reasons.push(
                    "TensorCoreMma rejected: LhsA QuantizedInt8GroupFold violates S32/i23 non-saturation bound".to_string(),
                );
                continue;
            };
            let Some(probe_b_dequant) = crate::operand_stage::derive_operand_dequant_stage(
                &b_recipe,
                MatrixOperandRole::RhsB,
                &mma_spec,
                default_tile_k,
                hw.device_spec,
            ) else {
                rejected_reasons.push(
                    "TensorCoreMma rejected: RhsB QuantizedInt8GroupFold violates S32/i23 non-saturation bound".to_string(),
                );
                continue;
            };
            if let InlineDequantStage::QuantizedInt8GroupFold { group_elems, .. } = probe_b_dequant {
                if a_recipe.view() != OperandView::QuantizeActivationI8
                    || spec.accum_dtype != DType::F32
                    || !matches!(group_elems, 16 | 32)
                    || !matches!(mma_spec.k, 16 | 32)
                {
                    rejected_reasons.push(format!(
                        "TensorCoreMma rejected: i8 fold requires dense A, F32 output and 16/32 element groups (group={group_elems}, atom.k={})",
                        mma_spec.k,
                    ));
                    continue;
                }
            } else if a_recipe.view() == OperandView::QuantizeActivationI8 {
                rejected_reasons.push("TensorCoreMma rejected: no scaled i8 weight group".into());
                continue;
            }
            // Per-op accumulator precision admission (separate from emitter ISA
            // support): an emit-capable narrow accumulator (`BF16` / `F16`) is
            // semantically illegal when the op demands `F32` accumulation, and
            // `MatrixElem::S32` is only admitted for `DType::F32` when
            // `probe_b_dequant` is a proven bounded `QuantizedInt8GroupFold`.
            let acc_admitted =
                mma_accumulator_admitted(spec.accum_dtype, mma_spec.acc, &probe_b_dequant);
            if !acc_admitted {
                rejected_reasons.push(format!(
                    "TensorCoreMma rejected: atom accumulator {:?} does not satisfy demanded accum_dtype {:?} (b_dequant={:?})",
                    mma_spec.acc, spec.accum_dtype, probe_b_dequant
                ));
                continue;
            }
            if let Err(err) = evaluate_matrix_side_admission(
                MatrixOperandRole::LhsA,
                &lhs_fmt,
                &a_recipe,
                mma_spec.a,
                spec.accum_dtype,
                hw.device_spec,
                req.precision,
                req.exact_floors,
                site_exact,
                spec.precision_target.as_ref(),
                req.provenance,
                req.range_proof,
            ) {
                rejected_reasons.push(format!("TensorCoreMma rejected: {err}"));
                continue;
            }
            if let Err(err) = evaluate_matrix_side_admission(
                MatrixOperandRole::RhsB,
                &rhs_fmt,
                &b_recipe,
                mma_spec.b,
                spec.accum_dtype,
                hw.device_spec,
                req.precision,
                req.exact_floors,
                site_exact,
                spec.precision_target.as_ref(),
                req.provenance,
                req.range_proof,
            ) {
                rejected_reasons.push(format!("TensorCoreMma rejected: {err}"));
                continue;
            }
            let mma_target = payload_mma_target_for_atom(&mma_spec);
            let atom_sig = format!(
                "{:?}_{:?}_{:?}_{}x{}x{}",
                mma_spec.a, mma_spec.b, mma_spec.acc, mma_spec.m, mma_spec.n, mma_spec.k
            )
            .to_lowercase();
            let sig_idx = {
                let entry = sig_counts.entry(atom_sig.clone()).or_insert(0);
                let idx = *entry;
                *entry += 1;
                idx
            };
            // Derive per-selected-atom ordered loader contracts strictly from THIS pair.
            let (loader_a, loader_b) = match a_recipe.matrix_atom_contract() {
                Some(contract) => (contract.loader_a.clone(), contract.loader_b.clone()),
                None => (mma_spec.effective_loader_a(), mma_spec.effective_loader_b()),
            };
            let a_stage_align = loader_a.min_align_bytes.max(16).next_power_of_two();
            let b_stage_align = loader_b.min_align_bytes.max(16).next_power_of_two();

            // Row masking makes both the 32- and 64-row templates legal
            // even for short M. Retain both for physical pricing.
            let raw_tile_n: u32 = if n_bound.upper().is_some_and(|h| h <= 16) {
                16
            } else if n_bound.upper().is_some_and(|h| h <= 32) {
                32
            } else {
                64
            };
            let contraction_map = contraction_map_res
                .as_ref()
                .expect("checked Ok above")
                .clone();
            let default_tile_m = 64u32.max(mma_spec.m);
            let default_tile_n = raw_tile_n
                .max(mma_spec.n)
                .next_multiple_of(mma_spec.n.max(1));
            let fallback_tile_n = default_tile_n.min(32u32.max(mma_spec.n));
            // In a cooperative threadgroup every physical SIMD group
            // serves the same logical fragment. Keep physical geometry
            // separate from the output-owner grid.
            let collective = match mma_spec.scope {
                seismic_operand::MatrixAtomScope::Threadgroup { simdgroups } => {
                    let n = u32::from(simdgroups.get());
                    if n > warp_capacity || sg != 32 {
                        rejected_reasons.push(format!("NAX {n} SIMD groups exceed the opened launch geometry"));
                        continue;
                    }
                    Some(n)
                }
                _ => None,
            };
            let warps = warp_capacity.min(4);
            let block_threads = sg * warps;
            let (warps_m, warps_n) = if warps == 4 { (2, 2) } else { (warps, 1) };
            let use_cp_async = hw.supports_cp_async;
            let elem_a_bytes = MatrixAtomSpec::elem_min_bytes(mma_spec.a);
            let elem_b_bytes = MatrixAtomSpec::elem_min_bytes(mma_spec.b);
            if !lhs_is_dense && !mma_spec.is_block_scaled() {
                rejected_reasons.push(format!(
                    "TensorCoreMma ({atom_sig}) rejected: quantized LHS requires block-scaled MMA"
                ));
                continue;
            }
            if let Some(batch) = &contraction_map.batched_rank3 {
                // A packed fragment loader consumes a packet of adjacent
                // matrix rows. A middle group axis packs along G, even
                // if the logical contraction selects just one group.
                let packet = |stage| matches!(stage,
                    InlineDequantStage::SwarToReg { .. }
                    | InlineDequantStage::BlockScaledNative { .. }
                );
                if (batch.a_group_axis == 1 && packet(probe_a_dequant))
                    || (batch.b_group_axis == 1 && packet(probe_b_dequant))
                {
                    rejected_reasons.push(format!(
                        "TensorCoreMma ({atom_sig}) rejected: packed fragment needs adjacent rows"
                    ));
                    continue;
                }
            }
            let a_needs_e2m1_quant = a_recipe.view() == OperandView::QuantizeActivationNvFp4;
            let a_resident = if a_needs_e2m1_quant {
                None
            } else {
                static_k.and_then(|k| lhs_fmt.resident_row_geometry(k).ok())
            };
            let b_resident = static_k.and_then(|k| rhs_fmt.resident_row_geometry(k).ok());
            let a_needs_fp_cast = !a_needs_e2m1_quant
                && crate::dense_operand_needs_fp_cast(&lhs_fmt, &mma_spec, mma_spec.a);

            if !rhs_is_dense
                && !mma_spec.is_block_scaled()
                && matches!(probe_b_dequant, InlineDequantStage::None)
            {
                rejected_reasons.push(format!(
                    "TensorCoreMma ({atom_sig}) rejected: quantized B has no legal InlineDequantStage (view={:?})",
                    b_recipe.view()
                ));
                continue;
            }
            if let InlineDequantStage::SwarToSmem { target_mma_elem, .. } = probe_b_dequant {
                if !matches!(
                    mma_spec.a,
                    MatrixElem::F16 | MatrixElem::BF16 | MatrixElem::F32 | MatrixElem::TF32
                ) || !matches!(
                    target_mma_elem,
                    MatrixElem::F16 | MatrixElem::BF16 | MatrixElem::F32 | MatrixElem::TF32
                ) {
                    rejected_reasons.push(format!(
                        "TensorCoreMma ({atom_sig}) rejected: SwarToSmem unsupported for A={:?}, B={:?}",
                        mma_spec.a, target_mma_elem
                    ));
                    continue;
                }
            }
            if let InlineDequantStage::QuantizedInt8GroupFold {
                group_elems,
                s32_fold_in_registers,
                ..
            } = probe_b_dequant
            {
                if !InlineDequantStage::quantized_int8_group_fold_within_s32_bound(
                    group_elems,
                    s32_fold_in_registers,
                ) {
                    rejected_reasons.push(format!(
                        "TensorCoreMma ({atom_sig}) rejected: QuantizedInt8GroupFold group_elems={group_elems} exceeds S32/i23 bound"
                    ));
                    continue;
                }
            }

            // Metal `DirectDeviceTensor` for dense `A` in `SwarToSmem`:
            // When `A` matches `mma_spec.a` exactly (`F16`/`BF16`/`F32`), is unpitched
            // (contiguous and not batched `[M, G, K]`), and `K % mma_spec.k == 0` is
            // statically proven, Metal can legally load `A` directly from device memory
            // via `simdgroup_load` / `metal::tensor` with 0 B SMEM for `A` (using
            // per-warp `sg_stage` tail scratch on non-NAX 8x8 when `M` is not statically
            // aligned). Correctness legality is kept strictly separate from cost pricing:
            // both `DirectDeviceTensor` and staged `Vector16Copy` candidates enter the
            // feasible frontier and compete on repeated A requests and any
            // lowered dynamic-M tail-guard overhead.
            let is_metal = matches!(
                hw.device_spec.dialect_floor(),
                DialectVersionFloor::MetalMsl { .. }
            );
            let is_metal_nax =
                crate::metal_mma_uses_nax(hw.device_spec.dialect_floor(), &mma_spec);
            let a_matches_mma_dtype = matches!(
                (lhs_fmt.kind(), mma_spec.a),
                (
                    seismic_lang::registry::RepresentationKind::Dense(DType::F16),
                    MatrixElem::F16
                ) | (
                    seismic_lang::registry::RepresentationKind::Dense(DType::BF16),
                    MatrixElem::BF16
                ) | (
                    seismic_lang::registry::RepresentationKind::Dense(DType::F32),
                    MatrixElem::F32
                )
            );
            let mma_k = u64::from(mma_spec.k.max(1));
            let mma_m = u64::from(mma_spec.m.max(1));
            let k_proven_div = resolve_axes_divisibility(&spec.k_axes, ctx.val_equiv);
            let k_exact_mma = static_k.is_some_and(|k| k > 0 && k % mma_k == 0)
                || (k_proven_div >= mma_k && k_proven_div % mma_k == 0);
            // Match `contract_pipeline.rs` (`m_ext.static_val.is_some_and(|v| v % mma_m == 0)`):
            // lowering only elides the per-(k_sub, mp) dynamic-M tail guard when `M` is
            // statically known and divisible by `mma_spec.m`, never from `ValEquiv` alone.
            let static_m_exact_mma = static_m.is_some_and(|m| m > 0 && m % mma_m == 0);
            // Fail-closed on absent layout: only admit `DirectDeviceTensor` when
            // `ValEquiv` explicitly proves `A` is contiguous (unpitched) and not
            // batched `[M, G, K]` with `G != 1`. Unknown/absent or pitched layouts stay staged.
            let lhs_unpitched = ctx
                .val_equiv
                .layout_of(spec.lhs.tensor)
                .is_some_and(|f| f.contiguous)
                && !contraction_map
                    .batched_rank3
                    .as_ref()
                    .is_some_and(|b3| b3.a_group_axis == 1 && b_bound.exact() != Some(1));
            let a_can_direct_metal_base = is_metal
                && a_matches_mma_dtype
                && matches!(probe_a_dequant, InlineDequantStage::None)
                && k_exact_mma
                && lhs_unpitched;

            // `(tile_m, tile_n, tile_k, stages, prefer_direct_a)`
            let mut tile_candidates: Vec<(u32, u32, u32, u8, bool)> = Vec::new();
            match probe_b_dequant {
                InlineDequantStage::SwarToSmem { .. }
                | InlineDequantStage::QuantizedInt8GroupFold { .. } => {
                    let (tile_k, direct) = match probe_b_dequant {
                        InlineDequantStage::QuantizedInt8GroupFold { group_elems, .. } => (
                            group_elems.max(mma_spec.k).next_multiple_of(mma_spec.k),
                            false,
                        ),
                        _ => (default_tile_k, a_can_direct_metal_base),
                    };
                    // Both emitters mask tail rows and columns and support
                    // single and double buffering. Enumerate each template
                    // once even if atom alignment makes two shapes coincide.
                    let mut offer = |m, n, direct_a| {
                        for stages in [2, 1] {
                            let tile = (m, n, tile_k, stages, direct_a);
                            if !tile_candidates.contains(&tile) {
                                tile_candidates.push(tile);
                            }
                        }
                    };
                    let wide_m = 128u32.max(mma_spec.m);
                    let wide_n = 128u32.max(mma_spec.n).next_multiple_of(mma_spec.n);
                    if direct {
                        offer(wide_m, wide_n, true);
                        offer(wide_m, default_tile_n, true);
                        offer(default_tile_m, wide_n, true);
                        offer(default_tile_m, default_tile_n, true);
                        offer(32u32.max(mma_spec.m), default_tile_n, true);
                    }
                    offer(wide_m, wide_n, false);
                    offer(wide_m, default_tile_n, false);
                    offer(default_tile_m, wide_n, false);
                    offer(default_tile_m, default_tile_n, false);
                    offer(32u32.max(mma_spec.m), default_tile_n, false);
                    offer(32u32.max(mma_spec.m), fallback_tile_n, false);
                }
                InlineDequantStage::SwarToReg { .. } => {
                    let base_k = if mma_spec.k == 16 { 64 } else { default_tile_k };
                    // Each subgroup reads a contiguous pair of B fragments
                    // from a 16-column packet. Pad short N to a full packet
                    // per N subgroup before forming the launch geometry.
                    let paired_n = (2 * mma_spec.n * warps_n).max(16);
                    let default_tile_n = default_tile_n.next_multiple_of(paired_n);
                    let fallback_tile_n = fallback_tile_n.next_multiple_of(paired_n);
                    for cand in [
                        (default_tile_m, default_tile_n, base_k, 2, false),
                        (32u32.max(mma_spec.m), default_tile_n, base_k, 2, false),
                        (32u32.max(mma_spec.m), fallback_tile_n, base_k, 2, false),
                    ] {
                        if !tile_candidates.contains(&cand) {
                            tile_candidates.push(cand);
                        }
                    }
                }
                InlineDequantStage::None | InlineDequantStage::BlockScaledNative { .. } => {
                    let mut offer = |m: u32, n: u32, k: u32, stages: u8| {
                        let cand = (m, n, k, stages, false);
                        if !tile_candidates.contains(&cand) {
                            tile_candidates.push(cand);
                        }
                    };
                    let wide_m = 128u32.max(mma_spec.m);
                    let wide_n = 128u32.max(mma_spec.n).next_multiple_of(mma_spec.n);
                    // `DoubleBufferedTileStage::emit` supports arbitrary
                    // `stage_count >= 2` (including 3- and 4-stage `cp.async`
                    // rings) and 128x128 / 128x64 / 64x128 warp-tiled shapes;
                    // SMEM and register limits below prune infeasible tiles.
                    let stage_choices: &[u8] = if use_cp_async { &[4, 3, 2] } else { &[2] };
                    for &stages in stage_choices {
                        offer(wide_m, wide_n, default_tile_k, stages);
                        offer(wide_m, default_tile_n, default_tile_k, stages);
                        offer(default_tile_m, wide_n, default_tile_k, stages);
                        offer(default_tile_m, default_tile_n, default_tile_k, stages);
                    }
                    if lhs_is_dense
                        && rhs_is_dense
                        && mma_spec.k > 0
                        && mma_spec.k <= 16
                        && 16 % mma_spec.k == 0
                        && default_tile_k > 16
                    {
                        offer(default_tile_m, default_tile_n, 16, 2);
                    }
                    offer(32u32.max(mma_spec.m), default_tile_n, default_tile_k, 2);
                    offer(32u32.max(mma_spec.m), fallback_tile_n, default_tile_k, 2);
                }
            }

            type SolvedMmaTile = (
                u32,
                u32,
                u32,
                u8,
                u32,
                u32,
                u32,
                u32,
                TileAsyncLoadKind,
                TileAsyncLoadKind,
                InlineDequantStage,
                InlineDequantStage,
                Vec<LocalTempRequest>,
                LocalLayoutSolveResult,
            );
            let estimate_mma_regs_per_thread =
                |cand_m: u32, cand_n: u32, cand_wm: u32, cand_wn: u32| -> u32 {
                    let owners = crate::MmaFragmentOwnership::from_dims(
                        cand_m, cand_n, mma_spec.m, mma_spec.n, cand_wm, cand_wn,
                    );
                    let acc_elem_regs = MatrixAtomSpec::elem_min_bytes(mma_spec.acc)
                        .div_ceil(4)
                        .max(1);
                    owners.m_passes
                        .saturating_mul(owners.n_passes)
                        .saturating_mul(mma_spec.m)
                        .saturating_mul(mma_spec.n)
                        .saturating_mul(acc_elem_regs)
                        .div_ceil(sg.max(1) * collective.unwrap_or(1))
                };
            // Stage count changes both synchronization and capacity. A
            // higher resident CTA count alone cannot order two schedules.
            // Price every solved tile under the same launch checks below.
            let mut solved_tiles: Vec<SolvedMmaTile> = Vec::new();
            let mut last_smem_err: Option<String> = None;
            for (cand_tile_m, cand_tile_n, cand_tile_k, cand_stages, prefer_direct_a) in
                tile_candidates
            {
                let (cand_block_threads, cand_warps, cand_warps_m, cand_warps_n) =
                    if let Some(n) = collective {
                        (sg * n, n, 1, 1)
                    } else if cand_tile_m >= 128 && warp_capacity >= 8 {
                        let bt = sg.saturating_mul(8);
                        let w = (bt / sg.max(1)).max(1);
                        (bt, w, 4u32, (w / 4).max(1))
                    } else if cand_tile_n >= 128
                        && warp_capacity >= 8
                        && (cand_tile_n / mma_spec.n.max(1)) >= 4
                        && !matches!(probe_b_dequant, InlineDequantStage::SwarToReg { .. })
                    {
                        let bt = sg.saturating_mul(8);
                        let w = (bt / sg.max(1)).max(1);
                        (bt, w, (w / 4).max(1), 4u32)
                    } else {
                        (block_threads, warps, warps_m, warps_n)
                    };
                let k_substeps = (cand_tile_k / mma_spec.k.max(1)).max(1);
                let split_k_substeps_in_smem = !mma_spec.is_block_scaled() && k_substeps > 1;
                let a_smem_rows = cand_tile_m.div_ceil(mma_spec.m.max(1)) * mma_spec.m.max(1);
                let b_smem_rows = cand_tile_n.div_ceil(mma_spec.n.max(1)) * mma_spec.n.max(1);
                let Some(cand_a_dequant) = crate::operand_stage::derive_operand_dequant_stage(
                    &a_recipe,
                    MatrixOperandRole::LhsA,
                    &mma_spec,
                    cand_tile_k,
                    hw.device_spec,
                ) else {
                    last_smem_err = Some(
                        "LhsA QuantizedInt8GroupFold violates S32/i23 non-saturation bound"
                            .to_string(),
                    );
                    continue;
                };
                let Some(cand_b_dequant) = crate::operand_stage::derive_operand_dequant_stage(
                    &b_recipe,
                    MatrixOperandRole::RhsB,
                    &mma_spec,
                    cand_tile_k,
                    hw.device_spec,
                ) else {
                    last_smem_err = Some(
                        "RhsB QuantizedInt8GroupFold violates S32/i23 non-saturation bound"
                            .to_string(),
                    );
                    continue;
                };
                let sg_stage_bytes = crate::mma_subgroup_stage_smem_bytes(
                    hw.device_spec,
                    &mma_spec,
                    cand_warps,
                    &cand_b_dequant,
                    false,
                    false,
                );

                let conversion = !ordered_output && !is_metal_nax && mma_quote_ctx.output_dtype
                    .is_some_and(|out| mma_converting_store_supported(mma_spec.acc, out));
                let output_tile = || {
                    let (elem_bytes, extents) = if conversion {
                        let owners = crate::MmaFragmentOwnership::from_dims(
                            cand_tile_m, cand_tile_n, mma_spec.m, mma_spec.n,
                            cand_warps_m, cand_warps_n,
                        );
                        let (_, bytes) = mma_conversion_stage_bytes(&mma_spec, owners);
                        (1, vec![SymExpr::Const(i64::from(bytes))])
                    } else {
                        (dtype_bytes(spec.accum_dtype).max(4), vec![
                            SymExpr::Const(i64::from(a_smem_rows)),
                            SymExpr::Const(i64::from(b_smem_rows)),
                        ])
                    };
                    LocalTempRequest {
                        id: SMEM_SLOT_MMA_EPILOGUE_C.to_string(),
                        owner_origin: req.origin.to_string(),
                        scope: ValueReplicationScope::Cta,
                        elem_bytes,
                        extents,
                        align_bytes: 16,
                        live_interval: (2, 3),
                        participant: ParticipantKind::CrossLaneCollective,
                        phase_deps: vec![1],
                    }
                };

                match cand_b_dequant {
                    InlineDequantStage::SwarToSmem {
                        padded_row_stride_bytes: b_row_stride_bytes,
                        ..
                    } => {
                        let per_sg_a_tile_bytes = mma_spec
                            .m
                            .saturating_mul(mma_spec.k)
                            .saturating_mul(elem_a_bytes);
                        let metal_direct_m_safe = is_metal_nax
                            || static_m_exact_mma
                            || (mma_spec.m == 8
                                && mma_spec.k == 8
                                && sg == 32
                                && sg_stage_bytes
                                    >= cand_warps.saturating_mul(per_sg_a_tile_bytes));
                        let a_direct_metal = prefer_direct_a
                            && a_can_direct_metal_base
                            && matches!(cand_a_dequant, InlineDequantStage::None)
                            && metal_direct_m_safe;
                        if prefer_direct_a && !a_direct_metal {
                            continue;
                        }
                        let a_row_stride_bytes = crate::bank_conflict_padded_stride(
                            cand_tile_k.saturating_mul(elem_a_bytes),
                        );
                        let a_stage_bytes = if a_direct_metal {
                            0
                        } else {
                            a_smem_rows.saturating_mul(a_row_stride_bytes)
                        };
                        let b_stage_bytes = b_smem_rows.saturating_mul(b_row_stride_bytes);
                        let mut local_temps = Vec::with_capacity(4);
                        if ordered_output || conversion {
                            local_temps.push(output_tile());
                        }
                        if !a_direct_metal {
                            local_temps.push(LocalTempRequest {
                                id: SMEM_SLOT_PIPELINE_A_CODE.to_string(),
                                owner_origin: req.origin.to_string(),
                                scope: ValueReplicationScope::Cta,
                                elem_bytes: 1,
                                extents: vec![
                                    SymExpr::Const(i64::from(cand_stages)),
                                    SymExpr::Const(i64::from(a_stage_bytes)),
                                ],
                                align_bytes: 16,
                                live_interval: (0, 1),
                                participant: ParticipantKind::CrossLaneCollective,
                                phase_deps: vec![],
                            });
                        }
                        local_temps.push(LocalTempRequest {
                            id: SMEM_SLOT_PIPELINE_B_CODE.to_string(),
                            owner_origin: req.origin.to_string(),
                            scope: ValueReplicationScope::Cta,
                            elem_bytes: 1,
                            extents: vec![
                                SymExpr::Const(i64::from(cand_stages)),
                                SymExpr::Const(i64::from(b_stage_bytes)),
                            ],
                            align_bytes: 16,
                            live_interval: (0, 1),
                            participant: ParticipantKind::CrossLaneCollective,
                            phase_deps: vec![],
                        });
                        if sg_stage_bytes > 0 {
                            local_temps.push(LocalTempRequest {
                                id: SMEM_SLOT_PIPELINE_SG_STAGE.to_string(),
                                owner_origin: req.origin.to_string(),
                                scope: ValueReplicationScope::Cta,
                                elem_bytes: 1,
                                extents: vec![SymExpr::Const(i64::from(sg_stage_bytes))],
                                align_bytes: 16,
                                live_interval: (0, 3),
                                participant: ParticipantKind::CrossLaneCollective,
                                phase_deps: vec![],
                            });
                        }
                        match solve_launch_local_layout(
                            &local_temps,
                            max_smem_bytes_per_cta,
                            &known_intervals,
                        ) {
                            Ok(solve_res) => {
                                let a_load = if a_direct_metal {
                                    TileAsyncLoadKind::DirectDeviceTensor {
                                        access_mode: AccessMode::Default,
                                    }
                                } else if use_cp_async && lhs_is_dense && !a_needs_fp_cast {
                                    TileAsyncLoadKind::CpAsync16 {
                                        stage_bytes: a_stage_bytes,
                                        scale_stage_bytes: 0,
                                        scale_async: false,
                                    }
                                } else {
                                    TileAsyncLoadKind::Vector16Copy {
                                        stage_bytes: a_stage_bytes,
                                        padded_row_stride_bytes: a_row_stride_bytes,
                                        access_mode: AccessMode::Default,
                                    }
                                };
                                let b_load = TileAsyncLoadKind::Vector16Copy {
                                    stage_bytes: b_stage_bytes,
                                    padded_row_stride_bytes: b_row_stride_bytes,
                                    access_mode: AccessMode::Default,
                                };
                                solved_tiles.push((
                                    cand_tile_m,
                                    cand_tile_n,
                                    cand_tile_k,
                                    cand_stages,
                                    k_substeps,
                                    cand_block_threads,
                                    cand_warps_m,
                                    cand_warps_n,
                                    a_load,
                                    b_load,
                                    cand_a_dequant,
                                    cand_b_dequant,
                                    local_temps,
                                    solve_res,
                                ));
                            }
                            Err(err) => {
                                last_smem_err =
                                    Some(format!("TensorCoreMma SMEM layout rejected: {err}"));
                            }
                        }
                    }
                    InlineDequantStage::QuantizedInt8GroupFold {
                        has_min_bias,
                        s32_fold_in_registers,
                        padded_row_stride_bytes: b_row_stride_bytes,
                        ..
                    } => {
                        let a_row_stride_bytes = crate::bank_conflict_padded_stride(cand_tile_k);
                        let a_stage_bytes = a_smem_rows.saturating_mul(a_row_stride_bytes);
                        let b_stage_bytes = b_smem_rows.saturating_mul(b_row_stride_bytes);
                        let scale_per_row: u32 = if has_min_bias { 8 } else { 4 };
                        let a_scale_stage_bytes = a_smem_rows
                            .saturating_mul(scale_per_row)
                            .next_multiple_of(16);
                        let b_scale_stage_bytes = b_smem_rows
                            .saturating_mul(scale_per_row)
                            .next_multiple_of(16);
                        let mut local_temps = Vec::with_capacity(7);
                        local_temps.push(LocalTempRequest {
                            id: SMEM_SLOT_PIPELINE_A_CODE.to_string(),
                            owner_origin: req.origin.to_string(),
                            scope: ValueReplicationScope::Cta,
                            elem_bytes: 1,
                            extents: vec![
                                SymExpr::Const(i64::from(cand_stages)),
                                SymExpr::Const(i64::from(a_stage_bytes)),
                            ],
                            align_bytes: 16,
                            live_interval: (0, 3),
                            participant: ParticipantKind::CrossLaneCollective,
                            phase_deps: vec![],
                        });
                        local_temps.push(LocalTempRequest {
                            id: SMEM_SLOT_PIPELINE_B_CODE.to_string(),
                            owner_origin: req.origin.to_string(),
                            scope: ValueReplicationScope::Cta,
                            elem_bytes: 1,
                            extents: vec![
                                SymExpr::Const(i64::from(cand_stages)),
                                SymExpr::Const(i64::from(b_stage_bytes)),
                            ],
                            align_bytes: 16,
                            live_interval: (0, 3),
                            participant: ParticipantKind::CrossLaneCollective,
                            phase_deps: vec![],
                        });
                        local_temps.push(LocalTempRequest {
                            id: SMEM_SLOT_PIPELINE_A_SCALE.to_string(),
                            owner_origin: req.origin.to_string(),
                            scope: ValueReplicationScope::Cta,
                            elem_bytes: 1,
                            extents: vec![
                                SymExpr::Const(i64::from(cand_stages)),
                                SymExpr::Const(i64::from(a_scale_stage_bytes)),
                            ],
                            align_bytes: 16,
                            live_interval: (0, 3),
                            participant: ParticipantKind::CrossLaneCollective,
                            phase_deps: vec![],
                        });
                        local_temps.push(LocalTempRequest {
                            id: SMEM_SLOT_PIPELINE_B_SCALE.to_string(),
                            owner_origin: req.origin.to_string(),
                            scope: ValueReplicationScope::Cta,
                            elem_bytes: 1,
                            extents: vec![
                                SymExpr::Const(i64::from(cand_stages)),
                                SymExpr::Const(i64::from(b_scale_stage_bytes)),
                            ],
                            align_bytes: 16,
                            live_interval: (0, 3),
                            participant: ParticipantKind::CrossLaneCollective,
                            phase_deps: vec![],
                        });
                        if s32_fold_in_registers && ordered_output {
                            local_temps.push(output_tile());
                        }
                        if !s32_fold_in_registers {
                            let active_s32_warps = crate::MmaFragmentOwnership::from_dims(
                                cand_tile_m, cand_tile_n, mma_spec.m, mma_spec.n,
                                cand_warps_m, cand_warps_n,
                            ).active_subgroups();
                            let per_warp_s32 =
                                mma_spec.m.saturating_mul(mma_spec.n).saturating_mul(4);
                            let s32_stage_bytes = active_s32_warps
                                .saturating_mul(per_warp_s32)
                                .next_multiple_of(16);
                            let epilogue_stage_bytes = a_smem_rows
                                .saturating_mul(b_smem_rows)
                                .saturating_mul(4)
                                .next_multiple_of(16);
                            local_temps.push(LocalTempRequest {
                                id: SMEM_SLOT_PIPELINE_S32_STAGE.to_string(),
                                owner_origin: req.origin.to_string(),
                                scope: ValueReplicationScope::Cta,
                                elem_bytes: 1,
                                extents: vec![SymExpr::Const(i64::from(s32_stage_bytes))],
                                align_bytes: 16,
                                live_interval: (0, 3),
                                participant: ParticipantKind::CrossLaneCollective,
                                phase_deps: vec![],
                            });
                            local_temps.push(LocalTempRequest {
                                id: SMEM_SLOT_PIPELINE_EPILOGUE_STAGE.to_string(),
                                owner_origin: req.origin.to_string(),
                                scope: ValueReplicationScope::Cta,
                                elem_bytes: 1,
                                extents: vec![SymExpr::Const(i64::from(epilogue_stage_bytes))],
                                align_bytes: 16,
                                live_interval: (0, 3),
                                participant: ParticipantKind::CrossLaneCollective,
                                phase_deps: vec![],
                            });
                        }
                        if sg_stage_bytes > 0 {
                            local_temps.push(LocalTempRequest {
                                id: SMEM_SLOT_PIPELINE_SG_STAGE.to_string(),
                                owner_origin: req.origin.to_string(),
                                scope: ValueReplicationScope::Cta,
                                elem_bytes: 1,
                                extents: vec![SymExpr::Const(i64::from(sg_stage_bytes))],
                                align_bytes: 16,
                                live_interval: (0, 3),
                                participant: ParticipantKind::CrossLaneCollective,
                                phase_deps: vec![],
                            });
                        }
                        match solve_launch_local_layout(
                            &local_temps,
                            max_smem_bytes_per_cta,
                            &known_intervals,
                        ) {
                            Ok(solve_res) => {
                                let a_load = TileAsyncLoadKind::Vector16Copy {
                                    stage_bytes: a_stage_bytes,
                                    padded_row_stride_bytes: a_row_stride_bytes,
                                    access_mode: AccessMode::Default,
                                };
                                let b_load = TileAsyncLoadKind::Vector16Copy {
                                    stage_bytes: b_stage_bytes,
                                    padded_row_stride_bytes: b_row_stride_bytes,
                                    access_mode: AccessMode::Default,
                                };
                                solved_tiles.push((
                                    cand_tile_m,
                                    cand_tile_n,
                                    cand_tile_k,
                                    cand_stages,
                                    k_substeps,
                                    cand_block_threads,
                                    cand_warps_m,
                                    cand_warps_n,
                                    a_load,
                                    b_load,
                                    cand_a_dequant,
                                    cand_b_dequant,
                                    local_temps,
                                    solve_res,
                                ));
                            }
                            Err(err) => {
                                last_smem_err =
                                    Some(format!("TensorCoreMma SMEM layout rejected: {err}"));
                            }
                        }
                    }
                    InlineDequantStage::None
                    | InlineDequantStage::BlockScaledNative { .. }
                    | InlineDequantStage::SwarToReg { .. } => {
                        let a_row_stride_bytes = cand_tile_k
                            .saturating_mul(elem_a_bytes)
                            .next_multiple_of(loader_a.pitch_multiple_bytes.max(1));
                        let b_row_stride_bytes = cand_tile_k
                            .saturating_mul(elem_b_bytes)
                            .next_multiple_of(loader_b.pitch_multiple_bytes.max(1));

                        // Single-owner physical SMEM sizing shared verbatim with
                        // `seismic-codegen::lower::contract_pipeline::PrefillOperandStage::new_with_env`
                        // so resident encodings (`ResidentRows16` / `ResidentMma16`) declare
                        // `mma_stage_{a,b}_code` + `mma_stage_{a,b}_scale` with exact byte lengths.
                        let b_is_inreg_mma16 =
                            matches!(cand_b_dequant, InlineDequantStage::SwarToReg { .. })
                                && cand_tile_k == 64
                                && k_substeps == 4;
                        let b_needs_fp_cast = !b_is_inreg_mma16
                            && crate::dense_operand_needs_fp_cast(&rhs_fmt, &mma_spec, mma_spec.b);

                        let a_phys = match compute_operand_stage_smem_layout(
                            PhysicalOperandSmemQuery {
                                tile_rows: cand_tile_m,
                                smem_rows: a_smem_rows,
                                eff_tile_k: cand_tile_k,
                                k_substeps,
                                split_k_substeps_in_smem: split_k_substeps_in_smem
                                    && !a_needs_fp_cast,
                                use_cp_async: use_cp_async && !a_needs_fp_cast,
                                base_aligned_16b: true,
                                min_interleaved_bytes: if a_needs_e2m1_quant { 2048 } else { 256 },
                                elems_per_block: if a_needs_fp_cast {
                                    1
                                } else {
                                    lhs_fmt.elems_per_block().max(1)
                                },
                                bytes_per_block: if a_needs_fp_cast {
                                    elem_a_bytes
                                } else {
                                    lhs_fmt.bytes_per_block().max(1)
                                },
                                resident: a_resident,
                            },
                        ) {
                            Ok(layout) => layout,
                            Err(err) => {
                                last_smem_err = Some(format!(
                                    "TensorCoreMma ({atom_sig}) rejected: A SMEM layout failed: {err}"
                                ));
                                continue;
                            }
                        };
                        let b_phys = if b_is_inreg_mma16 {
                            None
                        } else {
                            match compute_operand_stage_smem_layout(PhysicalOperandSmemQuery {
                                tile_rows: cand_tile_n,
                                smem_rows: b_smem_rows,
                                eff_tile_k: cand_tile_k,
                                k_substeps,
                                split_k_substeps_in_smem: split_k_substeps_in_smem
                                    && !b_needs_fp_cast,
                                use_cp_async: use_cp_async && !b_needs_fp_cast,
                                base_aligned_16b: true,
                                min_interleaved_bytes: 256,
                                elems_per_block: if b_needs_fp_cast {
                                    1
                                } else {
                                    rhs_fmt.elems_per_block().max(1)
                                },
                                bytes_per_block: if b_needs_fp_cast {
                                    elem_b_bytes
                                } else {
                                    rhs_fmt.bytes_per_block().max(1)
                                },
                                resident: b_resident,
                            }) {
                                Ok(layout) => Some(layout),
                                Err(err) => {
                                    last_smem_err = Some(format!(
                                        "TensorCoreMma ({atom_sig}) rejected: B SMEM layout failed: {err}"
                                    ));
                                    continue;
                                }
                            }
                        };

                        let a_stage_bytes = match a_phys.kind {
                            PhysicalOperandSmemKind::Interleaved if lhs_is_dense => a_phys
                                .code_stage_bytes
                                .max(a_smem_rows.saturating_mul(a_row_stride_bytes)),
                            PhysicalOperandSmemKind::Interleaved
                            | PhysicalOperandSmemKind::ResidentRows16
                            | PhysicalOperandSmemKind::ResidentMma16 => a_phys.code_stage_bytes,
                        };
                        let b_stage_bytes = match b_phys {
                            Some(bp) => match bp.kind {
                                PhysicalOperandSmemKind::Interleaved if rhs_is_dense => bp
                                    .code_stage_bytes
                                    .max(b_smem_rows.saturating_mul(b_row_stride_bytes)),
                                PhysicalOperandSmemKind::Interleaved
                                | PhysicalOperandSmemKind::ResidentRows16
                                | PhysicalOperandSmemKind::ResidentMma16 => bp.code_stage_bytes,
                            },
                            None => 0,
                        };

                        let mut local_temps = Vec::with_capacity(6);
                        if a_needs_e2m1_quant {
                            // One global activation scale per output row covers
                            // every K tile, independent of the stage ring.
                            local_temps.push(LocalTempRequest {
                                id: SMEM_SLOT_PIPELINE_A_SCALE.to_string(),
                                owner_origin: req.origin.to_string(),
                                scope: ValueReplicationScope::Cta,
                                elem_bytes: 4,
                                extents: vec![SymExpr::Const(i64::from(cand_tile_m))],
                                align_bytes: 16,
                                live_interval: (0, 1),
                                participant: ParticipantKind::CrossLaneCollective,
                                phase_deps: vec![],
                            });
                        }
                        match a_phys.kind {
                            PhysicalOperandSmemKind::Interleaved => {
                                local_temps.push(LocalTempRequest {
                                    id: SMEM_SLOT_MMA_STAGE_A.to_string(),
                                    owner_origin: req.origin.to_string(),
                                    scope: ValueReplicationScope::Cta,
                                    elem_bytes: 1,
                                    extents: vec![
                                        SymExpr::Const(i64::from(cand_stages)),
                                        SymExpr::Const(i64::from(a_stage_bytes)),
                                    ],
                                    align_bytes: a_stage_align,
                                    live_interval: (0, 1),
                                    participant: ParticipantKind::CrossLaneCollective,
                                    phase_deps: vec![],
                                });
                            }
                            PhysicalOperandSmemKind::ResidentRows16
                            | PhysicalOperandSmemKind::ResidentMma16 => {
                                local_temps.push(LocalTempRequest {
                                    id: SMEM_SLOT_MMA_STAGE_A_CODE.to_string(),
                                    owner_origin: req.origin.to_string(),
                                    scope: ValueReplicationScope::Cta,
                                    elem_bytes: 1,
                                    extents: vec![
                                        SymExpr::Const(i64::from(cand_stages)),
                                        SymExpr::Const(i64::from(a_phys.code_stage_bytes)),
                                    ],
                                    align_bytes: a_stage_align,
                                    live_interval: (0, 1),
                                    participant: ParticipantKind::CrossLaneCollective,
                                    phase_deps: vec![],
                                });
                                local_temps.push(LocalTempRequest {
                                    id: SMEM_SLOT_MMA_STAGE_A_SCALE.to_string(),
                                    owner_origin: req.origin.to_string(),
                                    scope: ValueReplicationScope::Cta,
                                    elem_bytes: 1,
                                    extents: vec![
                                        SymExpr::Const(i64::from(cand_stages)),
                                        SymExpr::Const(i64::from(a_phys.scale_stage_bytes)),
                                    ],
                                    align_bytes: a_stage_align,
                                    live_interval: (0, 1),
                                    participant: ParticipantKind::CrossLaneCollective,
                                    phase_deps: vec![],
                                });
                            }
                        }
                        if let Some(bp) = b_phys {
                            match bp.kind {
                                PhysicalOperandSmemKind::Interleaved => {
                                    local_temps.push(LocalTempRequest {
                                        id: SMEM_SLOT_MMA_STAGE_B.to_string(),
                                        owner_origin: req.origin.to_string(),
                                        scope: ValueReplicationScope::Cta,
                                        elem_bytes: 1,
                                        extents: vec![
                                            SymExpr::Const(i64::from(cand_stages)),
                                            SymExpr::Const(i64::from(b_stage_bytes)),
                                        ],
                                        align_bytes: b_stage_align,
                                        live_interval: (0, 1),
                                        participant: ParticipantKind::CrossLaneCollective,
                                        phase_deps: vec![],
                                    });
                                }
                                PhysicalOperandSmemKind::ResidentRows16
                                | PhysicalOperandSmemKind::ResidentMma16 => {
                                    local_temps.push(LocalTempRequest {
                                        id: SMEM_SLOT_MMA_STAGE_B_CODE.to_string(),
                                        owner_origin: req.origin.to_string(),
                                        scope: ValueReplicationScope::Cta,
                                        elem_bytes: 1,
                                        extents: vec![
                                            SymExpr::Const(i64::from(cand_stages)),
                                            SymExpr::Const(i64::from(bp.code_stage_bytes)),
                                        ],
                                        align_bytes: b_stage_align,
                                        live_interval: (0, 1),
                                        participant: ParticipantKind::CrossLaneCollective,
                                        phase_deps: vec![],
                                    });
                                    local_temps.push(LocalTempRequest {
                                        id: SMEM_SLOT_MMA_STAGE_B_SCALE.to_string(),
                                        owner_origin: req.origin.to_string(),
                                        scope: ValueReplicationScope::Cta,
                                        elem_bytes: 1,
                                        extents: vec![
                                            SymExpr::Const(i64::from(cand_stages)),
                                            SymExpr::Const(i64::from(bp.scale_stage_bytes)),
                                        ],
                                        align_bytes: b_stage_align,
                                        live_interval: (0, 1),
                                        participant: ParticipantKind::CrossLaneCollective,
                                        phase_deps: vec![],
                                    });
                                }
                            }
                        }
                        local_temps.push(output_tile());
                        if sg_stage_bytes > 0 {
                            local_temps.push(LocalTempRequest {
                                id: SMEM_SLOT_PIPELINE_SG_STAGE.to_string(),
                                owner_origin: req.origin.to_string(),
                                scope: ValueReplicationScope::Cta,
                                elem_bytes: 1,
                                extents: vec![SymExpr::Const(i64::from(sg_stage_bytes))],
                                align_bytes: 16,
                                live_interval: (0, 3),
                                participant: ParticipantKind::CrossLaneCollective,
                                phase_deps: vec![],
                            });
                        }

                        match solve_launch_local_layout(
                            &local_temps,
                            max_smem_bytes_per_cta,
                            &known_intervals,
                        ) {
                            Ok(solve_res) => {
                                let a_load = if use_cp_async && !a_needs_fp_cast {
                                    TileAsyncLoadKind::CpAsync16 {
                                        stage_bytes: a_stage_bytes,
                                        scale_stage_bytes: a_phys.scale_stage_bytes,
                                        scale_async: a_phys.scale_use_cp_async,
                                    }
                                } else {
                                    TileAsyncLoadKind::Vector16Copy {
                                        stage_bytes: a_stage_bytes,
                                        padded_row_stride_bytes: if lhs_is_dense {
                                            a_phys.row_stride_bytes.max(a_row_stride_bytes)
                                        } else {
                                            a_phys.row_stride_bytes
                                        },
                                        access_mode: AccessMode::Default,
                                    }
                                };
                                let (b_scale_stage_bytes, b_scale_async, b_padded_row_stride) =
                                    match b_phys {
                                        Some(bp) => (
                                            bp.scale_stage_bytes,
                                            bp.scale_use_cp_async,
                                            if rhs_is_dense {
                                                bp.row_stride_bytes.max(b_row_stride_bytes)
                                            } else {
                                                bp.row_stride_bytes
                                            },
                                        ),
                                        None => (0, false, b_row_stride_bytes),
                                    };
                                let b_load = if b_is_inreg_mma16 {
                                    TileAsyncLoadKind::DirectDeviceTensor {
                                        access_mode: AccessMode::Default,
                                    }
                                } else if use_cp_async && !b_needs_fp_cast {
                                    TileAsyncLoadKind::CpAsync16 {
                                        stage_bytes: b_stage_bytes,
                                        scale_stage_bytes: b_scale_stage_bytes,
                                        scale_async: b_scale_async,
                                    }
                                } else {
                                    TileAsyncLoadKind::Vector16Copy {
                                        stage_bytes: b_stage_bytes,
                                        padded_row_stride_bytes: b_padded_row_stride,
                                        access_mode: AccessMode::Default,
                                    }
                                };
                                solved_tiles.push((
                                    cand_tile_m,
                                    cand_tile_n,
                                    cand_tile_k,
                                    cand_stages,
                                    k_substeps,
                                    cand_block_threads,
                                    cand_warps_m,
                                    cand_warps_n,
                                    a_load,
                                    b_load,
                                    cand_a_dequant,
                                    cand_b_dequant,
                                    local_temps,
                                    solve_res,
                                ));
                            }
                            Err(err) => {
                                last_smem_err =
                                    Some(format!("TensorCoreMma SMEM layout rejected: {err}"));
                            }
                        }
                    }
                }
            }

            if solved_tiles.is_empty() {
                if let Some(err) = last_smem_err {
                    rejected_reasons.push(err);
                }
                continue;
            }
            let multi_tile_frontier = solved_tiles.len() > 1;
            for (
                tile_m,
                tile_n,
                tile_k,
                stages,
                k_substeps,
                solved_block_threads,
                solved_warps_m,
                solved_warps_n,
                a_load,
                b_load,
                a_dequant,
                b_dequant,
                local_temps,
                LocalLayoutSolveResult {
                    layout,
                    derived_fences,
                    proof_obligations: layout_obs,
                },
            ) in solved_tiles
            {
                    let total_smem_bytes = layout.total_smem_bytes;
                    let est_regs_per_thread = estimate_mma_regs_per_thread(
                        tile_m,
                        tile_n,
                        solved_warps_m,
                        solved_warps_n,
                    );
                    let limit_check = tiled_grid(est_m, tile_m, tile_n).and_then(|grid| {
                        check_contract_launch_limits(
                            hw.device_spec,
                            [solved_block_threads, 1, 1],
                            total_smem_bytes,
                            0,
                            param_bytes,
                            est_regs_per_thread,
                            grid.physical,
                        )
                        .map(|()| grid)
                    });
                    match limit_check {
                        Ok(tiles) => {
                            let grid = tiles.physical;
                            let a_is_direct =
                                matches!(a_load, TileAsyncLoadKind::DirectDeviceTensor { .. });

                            let b_is_direct =
                                matches!(b_load, TileAsyncLoadKind::DirectDeviceTensor { .. });
                            let staging = |direct, align_bytes| Some(if direct {
                                StagingMode::DirectLaneRegister
                            } else {
                                StagingMode::SmemTile { align_bytes }
                            });
                            let a_preferred_staging = staging(a_is_direct, a_stage_align);
                            let b_preferred_staging = staging(b_is_direct, b_stage_align);
                            let (selected_planes, mut bind_requirements, mut obligations) =
                                select_planes_and_binds(a_preferred_staging, b_preferred_staging);
                            for ob in layout_obs {
                                push_unique_obligation(&mut obligations, ob);
                            }
                            // A staged matrix loader consumes local storage. A direct
                            // loader constrains its source origin and physical pitch
                            // independently of the selected plane transaction width.
                            for (operand, role, recipe, direct, loader, outer, mapping, elem_bytes) in [
                                (&spec.lhs, MatrixOperandRole::LhsA, &a_recipe, a_is_direct,
                                 &loader_a, &spec.m_axes, hw.demand.map(|d| d.a_mapping), elem_a_bytes),
                                (&spec.rhs, MatrixOperandRole::RhsB, &b_recipe, b_is_direct,
                                 &loader_b, &spec.n_axes, hw.demand.map(|d| d.b_mapping), elem_b_bytes),
                            ] {
                                let tensor = operand.tensor;
                                for requirement in recipe.bind_requirements() {
                                    push_unique_bind_req(&mut bind_requirements, tensor, requirement.clone());
                                }
                                if let Some(align_bytes) = recipe.direct_global_origin_alignment(role, direct) {
                                    push_unique_obligation(&mut obligations, ProofObligation::AlignedOrigin {
                                        origin: req.origin.to_owned(), tensor, align_bytes,
                                    });
                                }
                                let align_bytes = loader.pitch_multiple_bytes;
                                if direct && matches!(recipe.view(), OperandView::DirectNative(_))
                                    && align_bytes > elem_bytes
                                {
                                    if let Some(axis) = operand_physical_pitch_axis(
                                        operand, &spec.batch_axes, outer, &spec.k_axes,
                                        infer_loader_mapping(mapping, loader),
                                    ) {
                                        push_unique_obligation(&mut obligations, ProofObligation::AlignedStride {
                                            origin: req.origin.to_owned(), tensor, axis, align_bytes,
                                        });
                                    }
                                }
                            }
                            if mma_spec.b == MatrixElem::F16
                                && (req.range_proof.weight_fits_f16
                                    || b_recipe
                                        .bind_requirements()
                                        .contains(&BindRequirement::DecodedWeightFitsF16))
                            {
                                push_unique_obligation(
                                    &mut obligations,
                                    ProofObligation::DecodedWeightFitsF16 {
                                        origin: req.origin.to_string(),
                                        tensor: spec.rhs.tensor,
                                    },
                                );
                            }
                            if is_indirect_moe {
                                if let Some(max_cap) = b_bound.upper() {
                                    push_unique_obligation(
                                        &mut obligations,
                                        ProofObligation::ExtentAtMost {
                                            origin: req.origin.to_string(),
                                            expr: logical_b.clone(),
                                            max_cap,
                                        },
                                    );
                                }
                            }

                            let epilogue = if ordered_output {
                                EpilogueFusionPolicy::SharedStageFusedConsumer
                            } else {
                                EpilogueFusionPolicy::DirectStoreMasked
                            };
                            let cta_swizzle = if epilogue
                                == EpilogueFusionPolicy::SharedStageFusedConsumer
                            {
                                CtaSwizzlePolicy::None
                            } else {
                                let swizzle_n_ok = n_bound
                                    .upper()
                                    .is_none_or(|h| h >= u64::from(tile_n).saturating_mul(4));
                                let swizzle_m_ok = m_bound
                                    .upper()
                                    .is_none_or(|h| h >= u64::from(tile_m).saturating_mul(4));
                                if swizzle_n_ok && swizzle_m_ok {
                                    let exact_m = m_bound.exact();
                                    let group_m = match exact_m {
                                        Some(em) => {
                                            let exact_grid_m = em.div_ceil(u64::from(tile_m));
                                            if exact_grid_m >= 8 && exact_grid_m % 8 == 0 {
                                                8
                                            } else {
                                                4
                                            }
                                        }
                                        None => 4,
                                    };
                                    CtaSwizzlePolicy::SerpentineM {
                                        group_m,
                                        persistent_sm_count: None,
                                    }
                                } else {
                                    CtaSwizzlePolicy::None
                                }
                            };
                            let tile_pipeline = TilePipelineSpec {
                                mma: mma_spec.clone(),
                                tile_m,
                                tile_n,
                                tile_k,
                                k_substeps,
                                stage_count: stages,
                                register_buffered_copy: false,
                                a_load,
                                b_load,
                                a_dequant,
                                b_dequant,
                                warp_split: WarpRoleSplit::Uniform {
                                    warps_m: solved_warps_m,
                                    warps_n: solved_warps_n,
                                },
                                cta_swizzle,
                                smem_layout: layout.clone(),
                                a_swizzle: None,
                                b_swizzle: None,
                                epilogue,
                                cpu_reg_tile: None,
                            };
                            let symbolic_grid = [
                                SymExpr::CeilDiv(
                                    Box::new(logical_n.clone()),
                                    Box::new(SymExpr::Const(i64::from(tile_n))),
                                )
                                .simplify(),
                                SymExpr::CeilDiv(
                                    Box::new(logical_m.clone()),
                                    Box::new(SymExpr::Const(i64::from(tile_m))),
                                )
                                .simplify(),
                                logical_b.clone(),
                            ];
                            let realization = Box::new(ContractMmaRealization {
                                contract_map: contraction_map.clone(),
                                a_recipe: a_recipe.clone(),
                                b_recipe: b_recipe.clone(),
                                tile_pipeline,
                                mapping: ExecutionMapping::GpuSimt {
                                    cta_axes: [0, 1, 2],
                                    warp_axis: 0,
                                    lane_axis: 0,
                                },
                                use_cp_async,
                                streaming_loads: false,
                                smem_swizzle: None,
                                symbolic_grid,
                            });

                            let mma_quote = mma_quote_ctx.quote_tile_pipeline(
                                &realization.tile_pipeline,
                                tiles,
                                est_m,
                                m_bound.upper().is_some(),
                                est_n,
                                exact_shape,
                                crate::planner::s32_fold_strategy(&realization.tile_pipeline.mma, hw.device_spec),
                            );
                            let requests = traffic.mma(tiles, &realization.tile_pipeline);
                            let a_tag = if a_is_direct { "_da" } else { "" };
                            let variant_id = if multi_tile_frontier {
                                if sig_idx == 0 {
                                    format!(
                                        "contract_tensor_core_mma_{atom_sig}_{tile_m}x{tile_n}x{tile_k}_s{stages}{a_tag}"
                                    )
                                } else {
                                    format!(
                                        "contract_tensor_core_mma_{atom_sig}_{sig_idx}_{tile_m}x{tile_n}x{tile_k}_s{stages}{a_tag}"
                                    )
                                }
                            } else if sig_idx == 0 {
                                format!("contract_tensor_core_mma_{atom_sig}")
                            } else {
                                format!("contract_tensor_core_mma_{atom_sig}_{sig_idx}")
                            };
                            let mut mma_instruction_demand = InstructionDemand {
                                subgroup_barriers: mma_quote.subgroup_barriers,
                                ..dense_loads(
                                    traffic.staged_sector_bytes(
                                        requests,
                                        &realization.tile_pipeline,
                                        lhs_elem_b,
                                        rhs_elem_b,
                                    ),
                                    LoadSite::Staged,
                                )
                            };
                            let mma_workgroup_traffic = if a_needs_e2m1_quant {
                                let (pack_demand, pack_traffic) =
                                    InstructionDemand::gpu_nvfp4_cooperative_a_pack(
                                        hw.device_spec,
                                        est_b,
                                        est_m,
                                        est_k,
                                        tile_m,
                                        tile_k,
                                        solved_block_threads,
                                    );
                                mma_instruction_demand = mma_instruction_demand.combine(pack_demand);
                                let total_ctas = u64::from(grid[0])
                                    .saturating_mul(u64::from(grid[1]))
                                    .saturating_mul(u64::from(grid[2]));
                                let (base_r, base_w) = match mma_quote.workgroup_traffic {
                                    crate::planner::WorkgroupTraffic::StagedPerCta(b) => {
                                        let t = b.saturating_mul(total_ctas);
                                        (t, t)
                                    }
                                    crate::planner::WorkgroupTraffic::Launch {
                                        read_bytes,
                                        write_bytes,
                                    } => (read_bytes, write_bytes),
                                };
                                let (pr, pw) = match pack_traffic {
                                    crate::planner::WorkgroupTraffic::StagedPerCta(b) => {
                                        let t = b.saturating_mul(total_ctas);
                                        (t, t)
                                    }
                                    crate::planner::WorkgroupTraffic::Launch {
                                        read_bytes,
                                        write_bytes,
                                    } => (read_bytes, write_bytes),
                                };
                                crate::planner::WorkgroupTraffic::Launch {
                                    read_bytes: base_r.saturating_add(pr),
                                    write_bytes: base_w.saturating_add(pw),
                                }
                            } else {
                                mma_quote.workgroup_traffic
                            };
                            let physical_spec = PhysicalCandidateSpec {
                                id: variant_id.clone(),
                                block_threads: solved_block_threads,
                                subgroup_width: sg,
                                estimated_grid: grid.map(u64::from),
                                smem_bytes: total_smem_bytes,
                                regs_per_thread: est_regs_per_thread,
                                union_tax_extra_regs: 0,
                                compute: crate::planner::ComputeDemand::proposed_matrix(
                                    mma_atom_index,
                                    mma_quote.issued_flops,
                                ),
                                link_us: 0.0,
                                global_bytes: requests.global_bytes,
                                l2_bytes: 0,
                                repeated_read_bytes: requests.repeated_read_bytes,
                                instruction_demand: mma_instruction_demand,
                                workgroup_traffic: Some(mma_workgroup_traffic),
                                dynamic_barriers_per_cta: mma_quote.dynamic_barriers_per_cta,
                                launch_count: 1,
                            };
                            let eligibility = CandidateEligibility {
                                min_extent: 1,
                                max_extent: None,
                                divisibility: 1,
                            };

                            solved_bundles.push(SolvedCandidateBundle {
                                alternative: ExecutableAlternative {
                                    payload: TypedOpExecutionPayload::ContractMap(
                                        ContractMapPayload::ContractTensorCoreMma {
                                            form,
                                            mma_target,
                                            tile_m,
                                            tile_n,
                                            tile_k,
                                            block_threads: solved_block_threads,
                                            realization,
                                        },
                                    ),
                                    diagnostic_label: "contract_tensor_core_mma",
                                    phases: vec![
                                        ExecutionPhaseSpec::single_launch(0, "mma_stage_ab"),
                                        ExecutionPhaseSpec::single_launch(1, "mma_compute"),
                                        ExecutionPhaseSpec::single_launch(2, "mma_epilogue"),
                                    ],
                                    selected_planes,
                                    local_temps,
                                    eligibility,
                                    proof_obligations: obligations,
                                    bind_requirements,
                                    physical_spec,
                                },
                                local_layout: layout,
                                derived_fences,
                                preserves_exact_order: false,
                            });
                        }
                        Err(err) => {
                            rejected_reasons
                                .push(format!("TensorCoreMma launch limits rejected: {err}"));
                        }
                    }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Candidate 2: MultiRowWarpMapping (register-resident decode / small-M)
    // ------------------------------------------------------------------------
    if site_exact && cpu_panel.is_none() {
        rejected_reasons.push(
            "MultiRowWarpMapping rejected: exact precision / exact floor active".to_string(),
        );
    } else if let Err(rank_err) = &contraction_map_res {
        rejected_reasons.push(format!("MultiRowWarpMapping rejected: {rank_err}"));
    } else if !lhs_is_dense {
        rejected_reasons.push("MultiRowWarpMapping requires dense activations".into());
    } else if !mrw_operand_ranks_legal {
        rejected_reasons.push(format!(
            "MultiRowWarpMapping rejected: operand ranks ({lhs_rank}D, {rhs_rank}D, rhs_dense={rhs_is_dense}) do not satisfy 2D, batched rank-3, or proven contiguous flattened-K contract"
        ));
    } else if spec.outputs.len() != 1 {
        rejected_reasons.push(format!(
            "MultiRowWarpMapping rejected: single-output contraction required, got {} outputs",
            spec.outputs.len()
        ));
    } else if !can_reduce && cpu_panel.is_none() {
        rejected_reasons.push(
            "MultiRowWarpMapping rejected: target lacks a full subgroup with shuffle support".to_string(),
        );
    } else if !contiguous_k_ok {
        rejected_reasons.push(
            "MultiRowWarpMapping rejected: multi-axis K contiguity is not proven".to_string(),
        );
    } else {
        let a_recipe = derive_exact_recipe(&lhs_fmt);
        let b_recipe = derive_exact_recipe(&rhs_fmt);
        let is_mma16_rhs = matches!(
            rhs_fmt.kind(),
            seismic_lang::registry::RepresentationKind::PackedRows(rl)
                if rl.layout == seismic_lang::registry::Layout::Mma16
        );
        let is_rows32_rhs = matches!(
            rhs_fmt.kind(),
            seismic_lang::registry::RepresentationKind::PackedRows(rl)
                if rl.layout == seismic_lang::registry::Layout::Rows32
        );
        // Enumerate physical `(rows_per_warp, actual_warps, is_default)` CTA
        // shapes on GPU so narrow/decode projections can trade X-reuse for
        // higher CTA occupancy across wide GPUs (e.g. 170-SM RTX 5090 or
        // Apple10 GPU cores).
        // - `Layout::Mma16` requires `tile_n >= 16 && tile_n % 16 == 0` with
        //   power-of-two `warps_per_tile` (`(16, 1/2/4)` achieve `warps_per_tile == 1`
        //   with 0 SMEM and 0 CTA barriers!).
        // - `Layout::Rows32` interleaves 32 rows per tile, so GPU `LanePerRow`
        //   (`rows_per_warp = sg`, 1 row/lane) yields 100% coalesced 512B/warp
        //   loads, 0 warp shuffles, and 8x fewer repeated activation reads.
        let mut mrw_shapes: Vec<(u32, u32, u32, &[WarpRowLayout], ExecutionMapping, bool)> =
            Vec::with_capacity(10);
        match &cpu_panel {
            Some(CpuPanel { lanes, quantize, .. }) => {
                mrw_shapes.push((
                    *lanes,
                    1,
                    *lanes,
                    if *quantize {
                        &[WarpRowLayout::LanePerRow, WarpRowLayout::LanePerRowQ8][..]
                    } else {
                        &[WarpRowLayout::LanePerRow][..]
                    },
                    ExecutionMapping::CpuSimd {
                        worker_axis: 0,
                        simd_axis: 0,
                        simd_lanes: *lanes,
                    },
                    true,
                ));
            }
            None => {
                let default_warps = warp_capacity.min(4);
                let default_rpw = if is_indirect_moe { 2u32 } else { 4u32 };
                let gpu_map = ExecutionMapping::GpuSimt {
                    cta_axes: [0, 1, 2],
                    warp_axis: 0,
                    lane_axis: 0,
                };
                mrw_shapes.push((
                    default_rpw,
                    default_warps,
                    sg * default_warps,
                    &[WarpRowLayout::Contiguous][..],
                    gpu_map,
                    true,
                ));
                let mut push_gpu_shape = |rpw: u32, warps: u32, layouts: &'static [WarpRowLayout]| {
                    if warps > 0
                        && warps <= warp_capacity
                        && !mrw_shapes.iter().any(|&(er, ew, _, el, _, _)| {
                            er == rpw && ew == warps && el == layouts
                        })
                    {
                        mrw_shapes.push((rpw, warps, sg * warps, layouts, gpu_map, false));
                    }
                };
                if is_mma16_rhs {
                    for (rpw, warps) in [
                        (16u32, 1u32),
                        (16u32, 2u32),
                        (16u32, 4u32),
                        (8u32, 2u32),
                        (8u32, 4u32),
                        (4u32, 4u32),
                        (2u32, 8u32),
                        (4u32, 8u32),
                    ] {
                        push_gpu_shape(rpw, warps, &[WarpRowLayout::Contiguous][..]);
                    }
                } else {
                    for (rpw, warps) in [
                        (2u32, default_warps),
                        (1u32, default_warps),
                        (2u32, 2u32),
                        (4u32, 2u32),
                    ] {
                        push_gpu_shape(rpw, warps, &[WarpRowLayout::Contiguous][..]);
                    }
                    if is_rows32_rhs && sg >= 32 && sg.is_power_of_two() {
                        for warps in [1u32, 2u32, default_warps] {
                            push_gpu_shape(sg, warps, &[WarpRowLayout::LanePerRow][..]);
                        }
                    }
                }
            }
        }

        // Any `tile_m` exceeding the proven upper bound `m_bound.upper()`
        // yields the exact same grid while allocating strictly more
        // accumulators, registers, clamped A loads, and masked FLOPs.
        let tiles = if cpu_panel.is_some() {
            est_m.min(seismic_lang::cpu::CPU_Q8_ROWS) as u32
        } else {
            m_bound.upper().map_or(8, |hi| hi.min(8).max(1) as u32)
        };
        // Quantizing the activation changes both the numerical contract
        // and the dynamic instruction stream. Legality is owned solely by
        // `PrecisionContract` + `DeviceSpec`, and selection solely by measured
        // `DevicePhysics` (including calibrated pack/scale/shuffle cost).
        let subwarp = !site_exact
            && matches!(hw.device_spec.dialect_floor(), DialectVersionFloor::CudaPtx { .. }
                | DialectVersionFloor::VulkanSpirv { .. })
            && sg >= 8 && sg % 8 == 0 && spec.accum_dtype == DType::F32
            && k_bound.upper().is_none_or(|k| k >= 32)
            && rhs_fmt.supports_subwarp_q8_dot()
            && hw.device_spec.gpu_q8_dot().is_some()
            && evaluate_narrowing_admission_with_floors(
                DType::F32, NarrowingTarget::I8, req.precision, req.exact_floors,
                site_exact, spec.precision_target.as_ref(), req.provenance, true, true, None,
            ).numerically_admissible;
        let activation = subwarp.then(|| ExecutableOperandRecipe::try_new(
            lhs_fmt.clone(), OperandView::QuantizeActivationI8, None,
            seismic_operand::DecodePlacement::InRegister, None, None, vec![], false,
        )).transpose()?;
        for (rows_per_warp, actual_warps, block_threads, layouts, mapping, is_default_shape) in
            mrw_shapes
        {
            let tile_n = actual_warps * rows_per_warp;
            let baseline = layouts
                .iter()
                .flat_map(|&layout| (1..=tiles).map(move |m| (layout, m)))
                .map(|(layout, m)| (layout, m, &a_recipe));
            let dots = activation
                .iter()
                .filter(|_| layouts.contains(&WarpRowLayout::Contiguous))
                .flat_map(|a| {
                    (1..=tiles.min(4)).map(move |m| (WarpRowLayout::Contiguous, m, a))
                });
            for (row_layout, tile_m, a_recipe) in baseline.chain(dots) {
            let quantized = a_recipe.view() == OperandView::QuantizeActivationI8;
            let mrw_sg = if cpu_panel.is_some() { block_threads } else { sg };
            let accumulators = if row_layout.is_lane_per_row() {
                (rows_per_warp / mrw_sg.max(1)).max(1) * tile_m
            } else {
                rows_per_warp * tile_m
            };
            let mrw_mapping = MultiRowWarpMapping {
                logical_n: logical_n.clone(),
                tile_n,
                rows_per_warp,
                subgroup_size: mrw_sg,
                code_word_schedule: CodeWordSchedule::FullSubblockPreload,
                access_mode: AccessMode::Default,
                row_layout,
                tile_m,
                logical_m: logical_m.clone(),
                segments: Vec::new(),
            };

            if let Err(err) = mrw_mapping.validate([block_threads, 1, 1]) {
                rejected_reasons.push(format!(
                    "MultiRowWarpMapping(tile_m={tile_m}) validation rejected: {err}"
                ));
                continue;
            }
            // Lane-SSA accumulator + single-owner `Layout::Mma16` cross-warp
            // reduction scratch (solved via `solve_launch_local_layout` so
            // SMEM size, workgroup traffic, and barrier count match codegen).
            let mut local_temps = vec![LocalTempRequest {
                id: "mrw_lane_acc".to_string(),
                owner_origin: req.origin.to_string(),
                scope: ValueReplicationScope::Lane,
                elem_bytes: dtype_bytes(spec.accum_dtype),
                extents: vec![SymExpr::Const(i64::from(
                    accumulators,
                ))],
                align_bytes: 4,
                live_interval: (0, 1),
                participant: ParticipantKind::LaneSsa,
                phase_deps: vec![],
            }];
            let mma16_column_strided = contraction_map_res
                .as_ref()
                .ok()
                .and_then(|m| m.batched_rank3.as_ref())
                .is_some_and(|b| b.b_group_axis == 1);
            let n_axis_id = spec.n_axes.first().map(|a| a.axis);
            let mma16_row_base_aligned_16b = n_axis_id.is_some_and(|na| {
                spec.rhs
                    .access_map
                    .iter()
                    .any(|e| matches!(e, PureExpr::Axis(a) if *a == na))
            });
            let uses_mma16_reduce = !row_layout.is_lane_per_row()
                && crate::planner::uses_mma16_warp_tile_reduce(
                    &rhs_fmt,
                    mrw_mapping.subgroup_size,
                    tile_n,
                    block_threads,
                    mma16_column_strided,
                    mma16_row_base_aligned_16b,
                );
            let mma16_reduce_smem = if uses_mma16_reduce
                && crate::planner::mma16_warp_tile_reduce_needs_smem(
                    tile_n,
                    block_threads,
                    row_layout,
                )
            {
                let bytes = crate::planner::mma16_warp_tile_reduce_smem_bytes(
                    tile_m,
                    block_threads,
                    32,
                );
                if bytes > 0 {
                    local_temps.push(LocalTempRequest {
                        id: "mma16_tile_reduce".to_string(),
                        owner_origin: req.origin.to_string(),
                        scope: ValueReplicationScope::Cta,
                        elem_bytes: 4,
                        extents: vec![SymExpr::Const(i64::from((bytes / 4).max(1)))],
                        align_bytes: 4,
                        live_interval: (0, 0),
                        participant: ParticipantKind::CrossLaneCollective,
                        phase_deps: vec![0],
                    });
                }
                bytes
            } else {
                0
            };

            match solve_launch_local_layout(
                &local_temps,
                max_smem_bytes_per_cta,
                &known_intervals,
            ) {
                Ok(LocalLayoutSolveResult {
                    layout,
                    derived_fences,
                    proof_obligations: layout_obs,
                }) => {
                    let regs_per_thread = lane_words(
                        accumulators,
                        dtype_bytes(spec.accum_dtype),
                    );
                    let limit_check = tiled_grid(est_m, tile_m, tile_n).and_then(|grid| {
                        check_contract_launch_limits(
                            hw.device_spec,
                            [block_threads, 1, 1],
                            layout.total_smem_bytes,
                            0,
                            param_bytes,
                            regs_per_thread,
                            grid.physical,
                        )
                        .map(|()| grid)
                    });
                    match limit_check {
                        Ok(tiles) => {
                            let grid = tiles.physical;
                            let (selected_planes, bind_requirements, mut obligations) =
                                select_planes_and_binds(
                                    Some(StagingMode::DirectLaneRegister),
                                    Some(StagingMode::DirectLaneRegister),
                                );
                            for ob in layout_obs {
                                push_unique_obligation(&mut obligations, ob);
                            }

                            if let Some(bound) = cpu_panel.as_ref().and_then(|panel| panel.window.as_ref()) {
                                push_unique_obligation(&mut obligations, bound.clone());
                            }
                            let symbolic_grid_m = if tile_m == 1 {
                                logical_m.clone()
                            } else {
                                SymExpr::CeilDiv(
                                    Box::new(logical_m.clone()),
                                    Box::new(SymExpr::Const(i64::from(tile_m))),
                                )
                                .simplify()
                            };
                            let symbolic_grid = [
                                SymExpr::CeilDiv(
                                    Box::new(logical_n.clone()),
                                    Box::new(SymExpr::Const(i64::from(tile_n))),
                                )
                                .simplify(),
                                symbolic_grid_m,
                                logical_b.clone(),
                            ];
                            let realization = Box::new(ContractMrwRealization {
                                split: None,
                                contract_map: contraction_map_res.as_ref().expect("checked above").clone(),
                                a_recipe: a_recipe.clone(),
                                b_recipe: b_recipe.clone(),
                                tile_k: 32,
                                mapping,
                                mrw_mapping: mrw_mapping.into(),
                                symbolic_grid,
                            });

                            let requests = traffic.vector(tiles, &realization.mrw_mapping, rhs_is_dense);
                            let shape_suffix = if is_default_shape {
                                String::new()
                            } else {
                                format!("_w{actual_warps}_r{rows_per_warp}")
                            };
                            let variant_id = if cpu_panel.is_some() {
                                format!("contract_cpu_{row_layout:?}_m{tile_m}")
                            } else if row_layout.is_lane_per_row() {
                                format!("contract_lane_per_row_m{tile_m}{shape_suffix}")
                            } else if quantized {
                                format!("contract_subwarp_q8_m{tile_m}{shape_suffix}")
                            } else if tile_m == 1 && is_default_shape {
                                "contract_multi_row_warp".to_string()
                            } else {
                                format!("contract_multi_row_warp_m{tile_m}{shape_suffix}")
                            };
                            let (mut instruction_demand, total_flops) = if cpu_panel.is_some() {
                                let (mut d, flops) = InstructionDemand::cpu_packed_projection(
                                    hw.device_spec, &rhs_fmt, est_b.saturating_mul(est_m), est_n, est_k, tile_m, tile_n,
                                    row_layout == WarpRowLayout::LanePerRowQ8,
                                );
                                if let Some(panel) = &cpu_panel {
                                    let widen_op = match panel.lhs_dtype {
                                        DType::BF16 => Some(seismic_operand::CpuScalarOp::Bf16ToF32),
                                        DType::F16 => Some(seismic_operand::CpuScalarOp::F16ToF32),
                                        _ => None,
                                    };
                                    if let Some(op) = widen_op {
                                        let mut widen = crate::planner::ArithmeticDemand::default();
                                        let rows_total = EventDemand::Exact(est_b.saturating_mul(est_m))
                                            .repeated(est_n.div_ceil(u64::from(tile_n)))
                                            .repeated(est_k);
                                        widen.set(op, rows_total);
                                        d = d.combine(InstructionDemand {
                                            arithmetic: widen,
                                            ..InstructionDemand::default()
                                        });
                                    }
                                }
                                (d, flops)
                            } else {
                                let mut demand = dense_loads(traffic.vector_sector_bytes(requests), LoadSite::Repeated);
                                let flops = if dense_vector && hw.device_spec.cpu_simd_lanes().is_none() {
                                    if let Some((work, issued)) = dense_geometry.work(&realization.mrw_mapping, 1, hw.device_spec) {
                                        demand.gpu_fma = work;
                                        issued
                                    } else {
                                        demand.unresolved |= MissingServiceRates::DEMAND_OVERFLOW;
                                        total_flops
                                    }
                                } else { total_flops };
                                (demand, flops)
                            };
                            if quantized {
                                // Carry exact GPU dp4a.s32.s32 packed-dot work PLUS
                                // calibrated activation quantize/scale/pack and warp-shuffle
                                // ops via single-owner `InstructionDemand::gpu_subwarp_q8_projection`,
                                // clearing `MissingServiceRates::SCALAR`.
                                let q8_demand = InstructionDemand::gpu_subwarp_q8_projection(
                                    hw.device_spec, est_b, est_m, est_n, est_k,
                                );
                                instruction_demand = instruction_demand.combine(q8_demand);
                            }
                            let compute = if quantized {
                                // Packed-dot + calibrated quantize/scale/pack ops are carried
                                // directly in `instruction_demand.arithmetic`; never rebill
                                // logical FLOPs as `vector_fp32_ops`.
                                crate::planner::ComputeDemand::zero()
                            } else {
                                crate::planner::ComputeDemand::vector_fp32(total_flops)
                            };
                            let physical_spec = PhysicalCandidateSpec {
                                id: variant_id.clone(),
                                block_threads,
                                subgroup_width: sg,
                                estimated_grid: grid.map(u64::from),
                                smem_bytes: layout.total_smem_bytes,
                                regs_per_thread,
                                union_tax_extra_regs: 0,
                                compute,
                                link_us: 0.0,
                                global_bytes: requests.global_bytes,
                                l2_bytes: 0,
                                repeated_read_bytes: requests.repeated_read_bytes,
                                instruction_demand,
                                workgroup_traffic: (mma16_reduce_smem > 0).then_some(
                                    crate::planner::WorkgroupTraffic::StagedPerCta(u64::from(
                                        mma16_reduce_smem,
                                    )),
                                ),
                                dynamic_barriers_per_cta: EventDemand::Exact(derived_fences.len() as u64),
                                launch_count: 1,
                            };
                            let eligibility = CandidateEligibility {
                                min_extent: 1,
                                max_extent: None,
                                divisibility: 1,
                            };

                            let preserves_exact_order = realization.preserves_exact_order();
                            solved_bundles.push(SolvedCandidateBundle {
                                alternative: ExecutableAlternative {
                                    payload: TypedOpExecutionPayload::ContractMap(
                                        ContractMapPayload::ContractMultiRowWarp {
                                            form,
                                            rows_per_warp,
                                            warps_per_cta: actual_warps,
                                            block_threads,
                                            realization,
                                        },
                                    ),
                                    diagnostic_label: if tile_m == 1 {
                                        "contract_multi_row_warp"
                                    } else {
                                        "contract_multi_row_warp_tiled_m"
                                    },
                                    phases: vec![ExecutionPhaseSpec::single_launch(0, "mrw_exec")],
                                    selected_planes,
                                    local_temps,
                                    eligibility,
                                    proof_obligations: obligations,
                                    bind_requirements,
                                    physical_spec,
                                },
                                local_layout: layout,
                                derived_fences,
                                preserves_exact_order,
                            });
                        }
                        Err(err) => {
                            rejected_reasons.push(format!(
                                "MultiRowWarpMapping(tile_m={tile_m}) launch limits rejected: {err}"
                            ));
                        }
                    }
                }
                Err(err) => {
                    rejected_reasons.push(format!(
                        "MultiRowWarpMapping(tile_m={tile_m}) layout rejected: {err}"
                    ));
                }
            }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Candidate 3: ExactSerialFallback (always legal, unbounded generic fallback)
    // ------------------------------------------------------------------------
    {
        let block_threads = hw.device_spec.cpu_simd_lanes()
            .map_or_else(
                || sg * warp_capacity.min(4),
                |lanes| lanes.min(linear_thread_capacity(hw.device_spec)),
            );
        if block_threads == 0 {
            return Err("contraction target cannot launch a full subgroup".into());
        }
        let total_outputs_bound = Extent::product([b_bound, m_bound, n_bound]);
        let total_outputs = est_b.saturating_mul(est_m).saturating_mul(est_n).max(1);
        let grid = if cpu_panel.is_some() {
            tiled_grid(est_m, 1, block_threads)?.physical
        } else {
            legalize_thread_strided_grid(
                total_outputs_bound,
                total_outputs,
                block_threads,
                1,
                max_grid,
            ).0
        };

        let local_temps = vec![LocalTempRequest {
            id: "exact_serial_acc".to_string(),
            owner_origin: req.origin.to_string(),
            scope: ValueReplicationScope::Lane,
            elem_bytes: dtype_bytes(spec.accum_dtype),
            extents: vec![SymExpr::Const(1)],
            align_bytes: 4,
            live_interval: (0, 1),
            participant: ParticipantKind::LaneSsa,
            phase_deps: vec![],
        }];

        let LocalLayoutSolveResult {
            layout,
            derived_fences,
            proof_obligations: layout_obs,
        } = solve_launch_local_layout(
            &local_temps,
            max_smem_bytes_per_cta,
            &known_intervals,
        )?;

        if let Err(err) = check_contract_launch_limits(
            hw.device_spec,
            [block_threads, 1, 1],
            layout.total_smem_bytes,
            0,
            param_bytes,
            lane_words(1, dtype_bytes(spec.accum_dtype)),
            grid,
        ) {
            rejected_reasons.push(format!("ExactSerialFallback launch limits rejected: {err}"));
        } else {
            let (selected_planes, bind_requirements, mut obligations) = select_planes_and_binds(None, None);
            for ob in layout_obs {
                push_unique_obligation(&mut obligations, ob);
            }

            let variant_id = "contract_exact_serial_fallback".to_string();
            let requests = traffic.serial();
            let (instruction_demand, total_flops) = if let Some(panel) = &cpu_panel {
                if let Some(bound) = &panel.window {
                    push_unique_obligation(&mut obligations, bound.clone());
                }
                InstructionDemand::cpu_packed_serial_projection(
                    &rhs_fmt, est_m, est_n, est_k, block_threads,
                )
            } else {
                let mut demand = dense_loads(traffic.serial_sector_bytes(est_k, block_threads), LoadSite::Serial);
                if dense_vector && native_gpu_fma(hw.device_spec, site_exact) && sg == hw.device_spec.gpu_fma_width() {
                    match crate::planner::GpuFma::serial(total_outputs, est_k, sg) {
                        Some(work) => demand.gpu_fma = work,
                        None => demand.unresolved |= MissingServiceRates::DEMAND_OVERFLOW,
                    }
                }
                (demand, total_flops)
            };
            let physical_spec = PhysicalCandidateSpec {
                id: variant_id.clone(),
                block_threads,
                subgroup_width: sg,
                estimated_grid: grid.map(u64::from),
                smem_bytes: layout.total_smem_bytes,
                regs_per_thread: lane_words(1, dtype_bytes(spec.accum_dtype)),
                union_tax_extra_regs: 0,
                compute: crate::planner::ComputeDemand::vector_fp32(total_flops),
                link_us: 0.0,
                global_bytes: requests.global_bytes,
                l2_bytes: 0,
                repeated_read_bytes: requests.repeated_read_bytes,
                instruction_demand,
                workgroup_traffic: None,
                dynamic_barriers_per_cta: EventDemand::Exact(derived_fences.len() as u64),
                launch_count: 1,
            };

            solved_bundles.push(SolvedCandidateBundle {
                alternative: ExecutableAlternative {
                    payload: TypedOpExecutionPayload::ContractMap(
                        ContractMapPayload::ContractExactSerial {
                            form,
                            block_threads,
                        },
                    ),
                    diagnostic_label: "contract_exact_serial_fallback",
                    phases: vec![ExecutionPhaseSpec::single_launch(0, "exact_serial_exec")],
                    selected_planes,
                    local_temps,
                    eligibility: CandidateEligibility::generic(),
                    proof_obligations: obligations,
                    bind_requirements,
                    physical_spec,
                },
                local_layout: layout,
                derived_fences,
                preserves_exact_order: true,
            });
        }
    }

    Ok(PreparedContractCandidates {
        form,
        all_plane_recipes,
        solved_bundles,
        split_domain,
        rejected_reasons,
        cuts,
        b_bound,
        m_bound,
        n_bound,
        k_bound,
        priced,
        output_repr,
    })
}

fn propose_contract_frontier_inner(
    ctx: &ProviderPlanContext<'_>,
    req: &ContractProviderRequest<'_>,
    hw: ContractHardwareContext<'_>,
    program: Option<&seismic_loop_ir::compute::Computation>,
    deferred: Option<&mut Vec<FrontierCut>>,
) -> Result<ContractFrontierResult, String> {
    let device = hw.device_spec;
    let PreparedContractCandidates {
        form,
        all_plane_recipes,
        solved_bundles,
        mut split_domain,
        mut rejected_reasons,
        mut cuts,
        b_bound,
        m_bound,
        n_bound,
        k_bound,
        priced,
        output_repr,
    } = prepare_contract_candidates(ctx, req, hw, program, deferred)?;

    // 4. Filter by proven symbolic Extent eligibility overlap (NEVER placeholder `est_m`)
    //    and score each feasible candidate independently — ZERO local winner picking.
    let mut frontier_candidates: Vec<FrontierAlternative> = Vec::with_capacity(solved_bundles.len());
    let output_repr = Some(output_repr);
    for bundle in &solved_bundles {
        if !m_bound.overlaps_eligibility(&bundle.alternative.eligibility) {
            rejected_reasons.push(format!(
                "{}: ineligible for proven M in [{}, {:?}] (min={}, max={:?}, div={})",
                bundle.alternative.diagnostic_label,
                m_bound.lower(),
                m_bound.upper(),
                bundle.alternative.eligibility.min_extent,
                bundle.alternative.eligibility.max_extent,
                bundle.alternative.eligibility.divisibility
            ));
            continue;
        }
        match local_price(&bundle.alternative, device, priced) {
            Ok(local_cost_ns) => {
                let continuation = ContinuationSignature::global_row_major(
                    output_repr,
                    16,
                    &bundle.alternative.eligibility,
                );
                let effects = EffectBarrierContract::from_fences(
                    &bundle.derived_fences,
                    bundle.preserves_exact_order,
                    false,
                );
                let direct = FrontierAlternative::new(
                    bundle.alternative.clone(),
                    bundle.local_layout.clone(),
                    bundle.derived_fences.clone(),
                    continuation,
                    effects,
                    local_cost_ns,
                );
                if let Some(domain) = &mut split_domain {
                    domain.candidates(
                        &direct,
                        device,
                        req.origin,
                        &mut frontier_candidates,
                        &mut rejected_reasons,
                        &mut cuts,
                    );
                }
                frontier_candidates.push(direct);
            }
            Err(err) => {
                rejected_reasons.push(format!(
                    "{}: hardware rejected: {err}",
                    bundle.alternative.physical_spec.id
                ));
            }
        }
    }

    let mut frontier = if priced {
        FeasibleFrontier::from_candidates(frontier_candidates, rejected_reasons)?
    } else {
        FeasibleFrontier::unpriced(
            frontier_candidates,
            rejected_reasons,
            format!(
                "{} contraction requires a served point for [B,M,N,K] in {:?}",
                req.origin, [b_bound, m_bound, n_bound, k_bound],
            ),
        )?
    };
    frontier.cuts.extend(cuts);

    Ok(ContractFrontierResult {
        frontier,
        plane_recipes: all_plane_recipes,
        form,
    })
}

// ============================================================================
// Part 2: Maps & Indexed Movements (`propose_map_frontier`, `propose_indexed_access_frontier`)
// ============================================================================

/// One source of a movement launch. A materialized contraction result
/// crosses launches before the semantic view is allocated, so it has an
/// accumulator width but no source-level storage identity.
#[derive(Clone, Copy, Debug)]
pub enum MovementRead {
    Tensor(StorageId, DType),
    Accumulator(DType),
}

/// Input request for [`propose_map_frontier_for_device_spec`] and [`propose_indexed_access_frontier_for_device_spec`].
#[derive(Clone, Debug)]
pub struct MovementProviderRequest<'a> {
    /// Typed graph roles shared by all operations in a region.
    pub contract_axes: &'a ContractAxes,
    pub origin: &'a str,
    /// Single coupled primary movement tensor and its resolved [`PhysicalView`]
    /// (sole source of truth for logical extents, decoded dtype, and representation
    /// so `primary_tensor` and its shape/dtype/repr cannot disagree by construction).
    pub primary_view: (Option<TensorId>, &'a PhysicalView),
    pub reads: &'a [MovementRead],
    pub output_storages: &'a [StorageId],
    /// Optional CTA-local staging elements (solved strictly via [`solve_launch_local_layout`]).
    pub staging_tile_elems: Option<u32>,
}

/// Complete frontier output of [`propose_map_frontier`] and [`propose_indexed_access_frontier`].
#[derive(Clone, Debug)]
pub struct MovementFrontierResult {
    pub frontier: FeasibleFrontier,
    pub plane_recipes: Vec<PlaneAccessRecipe>,
}

/// Complete compact family-based frontier output for elementwise `Map` and
/// `IndexedAccess` movement operations (every entry is a
/// [`crate::planning::family::RealizationFamily::Singleton`]).
#[derive(Clone, Debug)]
pub struct MovementFamiliesResult {
    pub frontier: FamilyFrontier,
    pub plane_recipes: Vec<PlaneAccessRecipe>,
}

struct MovementSolvedBundle {
    alternative: ExecutableAlternative,
    local_layout: LaunchLocalSmemLayout,
    derived_fences: Vec<DerivedFence>,
    preserves_exact_order: bool,
    output_align_bytes: u32,
}

#[derive(Clone, Copy)]
pub(crate) enum MovementGrid<'a> {
    Owned,
    Inherited(&'a seismic_loop_ir::compute::Computation, &'a [crate::planning::plan_graph::ScheduledOp]),
    AfterFold(&'a seismic_loop_ir::compute::Computation, &'a [crate::planning::plan_graph::ScheduledOp]),
}

/// Per-evaluation arithmetic, with scalar recipe services independent of
/// ordinary FP32 work. Shared definitions are evaluated once per scope.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ElementWork {
    pub(crate) flops: u64,
    // Independent issues add, dependent depth takes the longest SSA path.
    native_fmas: u64,
    fma_depth: u64,
    pub(crate) arithmetic: crate::planner::ArithmeticDemand,
}

impl ElementWork {
    pub(crate) fn checked_add(self, other: Self) -> Option<Self> {
        Some(Self {
            flops: self.flops.checked_add(other.flops)?,
            native_fmas: self.native_fmas.checked_add(other.native_fmas)?,
            fma_depth: self.fma_depth.max(other.fma_depth),
            arithmetic: self.arithmetic.combine(other.arithmetic),
        })
    }

    pub(crate) fn checked_mul(self, n: u64) -> Option<Self> {
        Some(Self {
            flops: self.flops.checked_mul(n)?,
            native_fmas: self.native_fmas.checked_mul(n)?,
            fma_depth: if n == 0 { 0 } else { self.fma_depth },
            arithmetic: self.arithmetic.repeated(n),
        })
    }

    fn scalar(op: seismic_operand::CpuScalarOp) -> Self {
        let mut work = Self::default();
        work.arithmetic.set(op, crate::planner::EventDemand::Exact(1));
        work
    }
}

/// A narrow load or explicit cast preserves the raw storage value.
/// RoundTo instead returns a widened F32 after canonicalization. Follow
/// aliases before billing a further widening or storage conversion.
fn raw_narrow(
    mut stmts: &[(seismic_loop_ir::StmtId, seismic_loop_ir::compute::Statement)],
    expr: &PureExpr,
    ty: DType,
) -> Option<bool> {
    use seismic_loop_ir::compute::Statement;
    match expr {
        PureExpr::Val(id) => {
            while let Some(((_, stmt), prefix)) = stmts.split_last() {
                match stmt {
                    Statement::Load { dst, dtype, component: None, .. } if dst == id =>
                        return (*dtype == ty).then_some(true),
                    Statement::Let { dst, expr, .. } if dst == id => return raw_narrow(prefix, expr, ty),
                    Statement::If { joins, .. }
                        if joins.iter().any(|(p, _, _)| matches!(
                            p, seismic_loop_ir::RegionParam::Scalar(dst, dt) if dst == id && *dt == ty
                        )) =>
                    {
                        return Some(true);
                    }
                    _ => stmts = prefix,
                }
            }
            None
        }
        PureExpr::Cast { arg, from, to } if from == to => raw_narrow(stmts, arg, ty),
        PureExpr::Cast { from: DType::F32, to, .. } if *to == ty => Some(true),
        PureExpr::Cast { arg, from: DType::I32 | DType::U32 | DType::U64, to }
            if *to == ty
                && matches!(
                    arg.as_ref(),
                    PureExpr::Const(
                        seismic_lang::reference_math::ReferenceScalar::I32(0)
                            | seismic_lang::reference_math::ReferenceScalar::U32(0)
                            | seismic_lang::reference_math::ReferenceScalar::U64(0)
                    )
                ) =>
        {
            Some(true)
        }
        PureExpr::RoundTo { dtype, .. } if *dtype == ty => Some(false),
        PureExpr::Const(seismic_lang::reference_math::ReferenceScalar::F16(_))
            if ty == DType::F16 => Some(true),
        PureExpr::Const(seismic_lang::reference_math::ReferenceScalar::BF16(_))
            if ty == DType::BF16 => Some(true),
        PureExpr::Const(seismic_lang::reference_math::ReferenceScalar::F32(bits))
            if *bits == 0 || *bits == 0x8000_0000 => Some(true),
        PureExpr::Const(seismic_lang::reference_math::ReferenceScalar::F32(_)) => Some(false),
        _ => None,
    }
}

pub(crate) fn checked_store_work(
    services: ElementServices,
    stmts: &[(seismic_loop_ir::StmtId, seismic_loop_ir::compute::Statement)],
    value: &PureExpr,
    view: &seismic_loop_ir::PhysicalView,
) -> Option<ElementWork> {
    use seismic_operand::CpuScalarOp::*;
    let op = match view.decoded_dtype {
        DType::F16 => F32ToF16,
        DType::BF16 => F32ToBf16,
        _ => return Some(ElementWork::default()),
    };
    if raw_narrow(stmts, value, view.decoded_dtype)? {
        return Some(ElementWork::default());
    }
    services.supports_narrow(op).then(|| ElementWork::scalar(op))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct GpuNarrowCvtSupport {
    pub(crate) f16_storage: bool,
    pub(crate) bf16_widen: bool,
    pub(crate) bf16_narrow: bool,
}

impl GpuNarrowCvtSupport {
    #[cfg(test)]
    const ALL: Self = Self {
        f16_storage: true,
        bf16_widen: true,
        bf16_narrow: true,
    };

    fn for_device(device: &DeviceSpec) -> Self {
        Self {
            f16_storage: device.supports_gpu_f16_storage(),
            bf16_widen: device.supports_gpu_bf16_widen(),
            bf16_narrow: device.supports_gpu_bf16_narrow(),
        }
    }

    fn supports(self, op: seismic_operand::CpuScalarOp) -> bool {
        use seismic_operand::CpuScalarOp::*;
        match op {
            F16ToF32 | F32ToF16 => self.f16_storage,
            Bf16ToF32 => self.bf16_widen,
            F32ToBf16 => self.bf16_narrow,
            _ => true,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ElementServices {
    Generic,
    StandardCpu,
    ExactCpu,
    ExactGpu { native_fma: bool, narrow: GpuNarrowCvtSupport },
    StandardGpu { narrow: GpuNarrowCvtSupport },
}

impl ElementServices {
    #[cfg(test)]
    fn with_exact_cpu(exact: bool) -> Self {
        if exact { Self::ExactCpu } else { Self::Generic }
    }

    fn supports_narrow(self, op: seismic_operand::CpuScalarOp) -> bool {
        match self {
            Self::Generic => false,
            Self::StandardCpu | Self::ExactCpu => true,
            Self::ExactGpu { narrow, .. } | Self::StandardGpu { narrow } => narrow.supports(op),
        }
    }
}

/// The PTX emitter implements RoundedF32::Fma natively. Other exact
/// GPU emitters execute the reference integer recipe instead.
pub(crate) fn native_gpu_fma(device: &DeviceSpec, exact: bool) -> bool {
    device.cpu_simd_lanes().is_none()
        && (!exact || matches!(device.dialect_floor(), seismic_operand::DialectVersionFloor::CudaPtx { .. }))
}

// The reverse SSA walk reaches a definition after all its uses. Store
// only the longest downstream FMA path, then visit the definition once.
type ElementUses = std::collections::HashMap<seismic_loop_ir::ValId, u64>;

fn element_work(
    services: ElementServices,
    stmts: &[(seismic_loop_ir::StmtId, seismic_loop_ir::compute::Statement)],
    expr: &PureExpr,
    needed: &mut ElementUses,
    downstream: u64,
) -> Option<ElementWork> {
    use seismic_loop_ir::{PureBinaryOp, PureMathOp};
    use seismic_operand::CpuScalarOp::*;
    let strict = matches!(services, ElementServices::ExactCpu | ElementServices::ExactGpu { .. });
    let mut work = ElementWork::default();
    let mut stack = vec![(expr, downstream)];
    while let Some((expr, downstream)) = stack.pop() {
        let native = matches!(expr, PureExpr::Fma { dtype: DType::F32, .. })
            && matches!(services, ElementServices::StandardGpu { .. } | ElementServices::ExactGpu { native_fma: true, .. });
        let depth = downstream.checked_add(u64::from(native))?;
        match expr {
            PureExpr::Val(id) => {
                needed.entry(*id).and_modify(|d| *d = (*d).max(depth)).or_insert(depth);
            }
            PureExpr::Axis(_) | PureExpr::Const(_) | PureExpr::Extent { .. } => {}
            PureExpr::Binary {
                op: PureBinaryOp::Add | PureBinaryOp::Sub | PureBinaryOp::Mul, lhs, rhs, dtype: DType::F32,
            } => {
                work.flops = work.flops.checked_add(1)?;
                stack.push((rhs, depth));
                stack.push((lhs, depth));
            }
            PureExpr::Binary {
                op: PureBinaryOp::Add | PureBinaryOp::Sub | PureBinaryOp::Mul
                    | PureBinaryOp::Min | PureBinaryOp::Max
                    | PureBinaryOp::BitAnd | PureBinaryOp::BitOr | PureBinaryOp::BitXor
                    | PureBinaryOp::Shl | PureBinaryOp::Shr
                    | PureBinaryOp::Eq | PureBinaryOp::Ne | PureBinaryOp::Lt
                    | PureBinaryOp::Le | PureBinaryOp::Gt | PureBinaryOp::Ge
                    | PureBinaryOp::LogicalAnd | PureBinaryOp::LogicalOr,
                lhs, rhs,
                dtype: DType::I32 | DType::U32 | DType::U64 | DType::Bool,
            } => {
                stack.push((rhs, depth));
                stack.push((lhs, depth));
            }
            PureExpr::Cast { arg, from, to } if from == to => {
                stack.push((arg, depth));
            }
            PureExpr::Cast {
                arg,
                from: DType::I32 | DType::U32 | DType::U64 | DType::Bool,
                to: DType::I32 | DType::U32 | DType::U64 | DType::Bool,
            } => {
                stack.push((arg, depth));
            }
            PureExpr::Cast { arg, from, to } if services != ElementServices::Generic => {
                if matches!(
                    (*from, *to, arg.as_ref()),
                    (
                        DType::F32,
                        DType::F16 | DType::BF16,
                        PureExpr::Const(seismic_lang::reference_math::ReferenceScalar::F32(bits))
                    ) if *bits == 0 || *bits == 0x8000_0000
                ) || matches!(
                    (*from, *to, arg.as_ref()),
                    (
                        DType::I32 | DType::U32 | DType::U64,
                        DType::F16 | DType::BF16 | DType::F32,
                        PureExpr::Const(
                            seismic_lang::reference_math::ReferenceScalar::I32(0)
                                | seismic_lang::reference_math::ReferenceScalar::U32(0)
                                | seismic_lang::reference_math::ReferenceScalar::U64(0)
                        )
                    )
                ) {
                    continue;
                }
                let op = match (*from, *to) {
                    (DType::F16 | DType::BF16, DType::F32) if !raw_narrow(stmts, arg, *from)? => {
                        stack.push((arg, depth));
                        continue;
                    }
                    (DType::I32 | DType::U32, DType::F32)
                    | (DType::F32, DType::I32 | DType::U32) => I32ToF32,
                    (DType::F16, DType::F32) => F16ToF32,
                    (DType::BF16, DType::F32) => Bf16ToF32,
                    (DType::F32, DType::F16) => F32ToF16,
                    (DType::F32, DType::BF16) => F32ToBf16,
                    _ => return None,
                };
                if !services.supports_narrow(op) {
                    return None;
                }
                work.arithmetic.add_one(op);
                stack.push((arg, depth));
            }
            PureExpr::RoundTo { arg, repr, dtype: DType::F32 }
                if *repr == seismic_lang::registry::dense(DType::F32) =>
            {
                stack.push((arg, depth));
            }
            // Standard rounding emits two raw conversions. Only exact
            // rounding includes the calibrated canonicalization step.
            PureExpr::RoundTo { arg, repr, dtype } if matches!(services, ElementServices::StandardCpu | ElementServices::StandardGpu { .. })
                && *repr == seismic_lang::registry::dense(*dtype) =>
            {
                let (narrow, widen) = match dtype {
                    DType::F16 => (F32ToF16, F16ToF32),
                    DType::BF16 => (F32ToBf16, Bf16ToF32),
                    _ => return None,
                };
                if !services.supports_narrow(narrow) || !services.supports_narrow(widen) {
                    return None;
                }
                work.arithmetic.add_one(narrow);
                work.arithmetic.add_one(widen);
                stack.push((arg, depth));
            }
            PureExpr::RoundTo { arg, repr, dtype } if strict && *repr == seismic_lang::registry::dense(*dtype) => {
                let op = match dtype {
                    DType::F16 => F16Roundtrip,
                    DType::BF16 => Bf16Roundtrip,
                    _ => return None,
                };
                work.arithmetic.add_one(op);
                stack.push((arg, depth));
            }
            PureExpr::Fma { a, b, c, dtype: DType::F32 }
                if !matches!(services, ElementServices::ExactGpu { native_fma: false, .. }) =>
            {
                work.flops = work.flops.checked_add(2)?;
                work.native_fmas = work.native_fmas.checked_add(u64::from(native))?;
                work.fma_depth = work.fma_depth.max(depth);
                stack.push((c, depth));
                stack.push((b, depth));
                stack.push((a, depth));
            }
            PureExpr::Select { cond, then_val, else_val, dtype: DType::F32 } if strict => {
                let PureExpr::Binary { op, lhs, rhs, .. } = cond.as_ref() else { return None };
                if then_val != rhs || else_val != lhs || [lhs, rhs].iter().any(|e|
                    !matches!(e.as_ref(), PureExpr::Val(_) | PureExpr::Const(_)))
                {
                    return None;
                }
                let service = match op {
                    PureBinaryOp::Gt => StrictUpperF32,
                    PureBinaryOp::Lt => StrictLowerF32,
                    _ => return None,
                };
                work.arithmetic.add_one(service);
                stack.push((rhs, depth));
                stack.push((lhs, depth));
            }
            PureExpr::Select {
                cond, then_val, else_val,
                dtype: DType::I32 | DType::U32 | DType::U64 | DType::Bool
                    | DType::F16 | DType::BF16,
            } => {
                stack.push((else_val, depth));
                stack.push((then_val, depth));
                stack.push((cond, depth));
            }
            PureExpr::Select { cond, then_val, else_val, dtype: DType::F32 } if !strict => {
                stack.push((else_val, depth));
                stack.push((then_val, depth));
                stack.push((cond, depth));
            }
            // Both unary lowerings XOR the binary32 sign bit. The strict
            // recipe and native path issue the same operation even on NaNs.
            PureExpr::Unary { op: seismic_lang::syntax::ast::UnaryOp::Neg, arg, dtype: DType::F32 }
                if services != ElementServices::Generic =>
            {
                work.arithmetic.add_one(StrictNegF32);
                stack.push((arg, depth));
            }
            PureExpr::Unary {
                op: seismic_lang::syntax::ast::UnaryOp::Not,
                arg,
                dtype: DType::Bool | DType::U32 | DType::I32 | DType::U64,
            }
            | PureExpr::Unary {
                op: seismic_lang::syntax::ast::UnaryOp::Neg,
                arg,
                dtype: DType::I32,
            } => {
                stack.push((arg, depth));
            }
            PureExpr::Math {
                op: PureMathOp::Min | PureMathOp::Max,
                args,
                dtype: DType::I32 | DType::U32 | DType::U64,
            } => match args.as_slice() {
                [x, y] => {
                    stack.push((y, depth));
                    stack.push((x, depth));
                }
                _ => return None,
            },
            PureExpr::Math { op, args, dtype: DType::F32 }
                if matches!(services, ElementServices::StandardCpu | ElementServices::StandardGpu { .. }) =>
            {
                // eval_pure_expr lowers exp(x) to exp2(x * LOG2_E). Native
                // reciprocal square root has its own service, distinct from
                // the reference sqrt followed by division.
                match (op, args.as_slice()) {
                    (PureMathOp::Exp, [x]) => {
                        work.flops = work.flops.checked_add(1)?;
                        work.arithmetic.add_one(Exp2F32);
                        stack.push((x, depth));
                    }
                    (PureMathOp::Exp2, [x]) => {
                        work.arithmetic.add_one(Exp2F32);
                        stack.push((x, depth));
                    }
                    (PureMathOp::Log, [x]) => {
                        work.flops = work.flops.checked_add(1)?;
                        work.arithmetic.add_one(Exp2F32);
                        stack.push((x, depth));
                    }
                    (PureMathOp::Sin | PureMathOp::Cos, [x]) => {
                        work.arithmetic.add_one(Exp2F32);
                        stack.push((x, depth));
                    }
                    (PureMathOp::Rsqrt, [x]) => {
                        work.arithmetic.add_one(RsqrtF32);
                        stack.push((x, depth));
                    }
                    (PureMathOp::Sqrt, [x]) => {
                        work.arithmetic.add_one(StrictSqrtF32);
                        stack.push((x, depth));
                    }
                    (PureMathOp::Tanh, [x]) => {
                        work.arithmetic.add_one(StrictTanhF32);
                        stack.push((x, depth));
                    }
                    (PureMathOp::Abs, [x]) => {
                        work.arithmetic.add_one(StrictNegF32);
                        stack.push((x, depth));
                    }
                    (PureMathOp::Rint, [x]) => {
                        work.flops = work.flops.checked_add(1)?;
                        stack.push((x, depth));
                    }
                    (PureMathOp::Max | PureMathOp::Min, [x, y]) => {
                        work.arithmetic.add_one(CmpSelectF32);
                        stack.push((y, depth));
                        stack.push((x, depth));
                    }
                    _ => return None,
                }
            }
            PureExpr::Math { op, args, dtype: DType::F32 } if strict
                && matches!(op, PureMathOp::Exp | PureMathOp::Tanh | PureMathOp::Max | PureMathOp::Abs | PureMathOp::Rint) =>
            {
                if matches!(op, PureMathOp::Rint) {
                    let [x] = args.as_slice() else { return None };
                    work.flops = work.flops.checked_add(1)?;
                    stack.push((x, depth));
                    continue;
                }
                match (op, args.as_slice()) {
                    (PureMathOp::Exp, [x]) => {
                        work.arithmetic.add_one(StrictExpF32);
                        stack.push((x, depth));
                    }
                    (PureMathOp::Tanh, [x]) => {
                        work.arithmetic.add_one(StrictTanhF32);
                        stack.push((x, depth));
                    }
                    (PureMathOp::Max, [x, y]) => {
                        work.arithmetic.add_one(StrictMaxF32);
                        stack.push((y, depth));
                        stack.push((x, depth));
                    }
                    (PureMathOp::Abs, [x]) => {
                        work.arithmetic.add_one(StrictNegF32);
                        stack.push((x, depth));
                    }
                    _ => return None,
                }
            }
            PureExpr::Math { op: op @ (PureMathOp::Rsqrt | PureMathOp::Sqrt), args, dtype: DType::F32 }
                if strict =>
            {
                use seismic_lang::reference_math::{RecipeStep, ReferenceNode, RoundedF32};
                let [input] = args.as_slice() else { return None };
                // Both strict backends lower this language recipe to its
                // rounded F32 operations.
                for (_, step) in op.reference_recipe(DType::F32).steps(|_| true) {
                    let op = match step {
                        RecipeStep::Terminal(ReferenceNode::Input { .. } | ReferenceNode::Constant(_)) => continue,
                        RecipeStep::Rounded(RoundedF32::Sqrt, _) => StrictSqrtF32,
                        RecipeStep::Rounded(RoundedF32::Div, _) => StrictDivF32,
                        _ => return None,
                    };
                    work.arithmetic.add_one(op);
                }
                stack.push((input, depth));
            }
            _ => return None,
        }
    }
    Some(work)
}

#[cfg(test)]
pub(crate) fn checked_element_work(
    exact_cpu: bool,
    stmts: &[(seismic_loop_ir::StmtId, seismic_loop_ir::compute::Statement)],
    value: &PureExpr,
    load: impl FnMut(TensorId, &[PureExpr], DType) -> Option<()>,
    outer: impl FnMut(seismic_loop_ir::ValId) -> Option<()>,
) -> Result<ElementWork, MissingServiceRates> {
    element_scope_work(false, ElementServices::with_exact_cpu(exact_cpu), stmts, value, load, outer)
}

#[cfg(test)]
fn element_scope_work(
    complete: bool,
    services: ElementServices,
    stmts: &[(seismic_loop_ir::StmtId, seismic_loop_ir::compute::Statement)],
    value: &PureExpr,
    mut load: impl FnMut(TensorId, &[PureExpr], DType) -> Option<()>,
    outer: impl FnMut(seismic_loop_ir::ValId) -> Option<()>,
) -> Result<ElementWork, MissingServiceRates> {
    element_scope_work_with_ids(
        complete,
        services,
        stmts,
        value,
        |_, tensor, indices, dtype| load(tensor, indices, dtype),
        outer,
    )
}

fn element_scope_work_with_ids(
    complete: bool,
    services: ElementServices,
    stmts: &[(seismic_loop_ir::StmtId, seismic_loop_ir::compute::Statement)],
    value: &PureExpr,
    mut load: impl FnMut(seismic_loop_ir::StmtId, TensorId, &[PureExpr], DType) -> Option<()>,
    mut outer: impl FnMut(seismic_loop_ir::ValId) -> Option<()>,
) -> Result<ElementWork, MissingServiceRates> {
    let mut needed = ElementUses::new();
    let work = element_work(services, stmts, value, &mut needed, 0)
        .ok_or(MissingServiceRates::MOVEMENT_BODY)?;
    work.checked_add(checked_scope_work_with_ids(complete, services, stmts, needed, &mut load, &mut outer)?)
        .ok_or(MissingServiceRates::DEMAND_OVERFLOW)
}

fn checked_scope_work(
    complete: bool,
    services: ElementServices,
    stmts: &[(seismic_loop_ir::StmtId, seismic_loop_ir::compute::Statement)],
    needed: ElementUses,
    mut load: impl FnMut(TensorId, &[PureExpr], DType) -> Option<()>,
    mut outer: impl FnMut(seismic_loop_ir::ValId) -> Option<()>,
) -> Result<ElementWork, MissingServiceRates> {
    let mut load_with_id = |_: seismic_loop_ir::StmtId, tensor: TensorId, indices: &[PureExpr], dtype: DType| {
        load(tensor, indices, dtype)
    };
    checked_scope_work_with_ids(
        complete,
        services,
        stmts,
        needed,
        &mut load_with_id,
        &mut outer,
    )
}

fn checked_scope_work_with_ids(
    complete: bool,
    services: ElementServices,
    stmts: &[(seismic_loop_ir::StmtId, seismic_loop_ir::compute::Statement)],
    mut needed: ElementUses,
    load: &mut dyn FnMut(seismic_loop_ir::StmtId, TensorId, &[PureExpr], DType) -> Option<()>,
    outer: &mut dyn FnMut(seismic_loop_ir::ValId) -> Option<()>,
) -> Result<ElementWork, MissingServiceRates> {
    use seismic_loop_ir::compute::Statement;
    let mut work = ElementWork::default();
    for (index, (stmt_id, stmt)) in stmts.iter().enumerate().rev() {
        let instruction = |expr, uses: &mut ElementUses, depth| {
            element_work(services, &stmts[..index], expr, uses, depth)
                .ok_or(MissingServiceRates::MOVEMENT_BODY)
        };
        match stmt {
            Statement::Let { dst, expr, .. } if needed.contains_key(dst) => {
                let depth = needed.remove(dst).unwrap();
                work = work.checked_add(instruction(expr, &mut needed, depth)?).ok_or(MissingServiceRates::DEMAND_OVERFLOW)?;
            }
            Statement::DivRem { dst, is_rem, lhs, rhs, dtype }
                if services != ElementServices::Generic && needed.contains_key(dst) => {
                let depth = needed.remove(dst).unwrap();
                use seismic_operand::CpuScalarOp::*;
                let service = match (*dtype, *is_rem, rhs) {
                    (DType::F32, false, _) if matches!(services, ElementServices::StandardCpu | ElementServices::StandardGpu { .. }) => DivF32,
                    (DType::F32, false, _) => StrictDivF32,
                    // Constant divisors can specialize to shifts or masks. Only
                    // bill the dynamic service for an actual loaded divisor.
                    (DType::I32, rem, PureExpr::Val(id)) if services == ElementServices::ExactCpu && stmts[..index].iter().any(|(_, stmt)|
                        matches!(stmt, Statement::Load { dst, dtype: DType::I32, .. } if dst == id)
                    ) => if rem { RemI32 } else { DivI32 },
                    (DType::I32 | DType::U32 | DType::U64, _, _)
                        if matches!(services, ElementServices::StandardCpu | ElementServices::StandardGpu { .. }) =>
                    {
                        CmpSelectI32
                    }
                    _ => return Err(MissingServiceRates::MOVEMENT_BODY),
                };
                work = work.checked_add(instruction(lhs, &mut needed, depth)?).ok_or(MissingServiceRates::DEMAND_OVERFLOW)?
                    .checked_add(instruction(rhs, &mut needed, depth)?).ok_or(MissingServiceRates::DEMAND_OVERFLOW)?
                    .checked_add(ElementWork::scalar(service))
                    .ok_or(MissingServiceRates::DEMAND_OVERFLOW)?;
            }
            Statement::Load { dst, tensor, indices, dtype, .. }
                if needed.remove(dst).is_some() => {
                load(*stmt_id, *tensor, indices, *dtype).ok_or(MissingServiceRates::MOVEMENT_ACCESS)?;
            }
            Statement::If { cond, then_block, else_block, joins }
                if !complete && joins.iter().any(|(p, _, _)| matches!(p, seismic_loop_ir::RegionParam::Scalar(dst, _) if needed.contains_key(dst))) =>
            {
                let mut then_needed = ElementUses::new();
                let mut else_needed = ElementUses::new();
                for (param, tv, ev) in joins {
                    let seismic_loop_ir::RegionParam::Scalar(dst, _) = param else { continue };
                    let Some(depth) = needed.remove(dst) else { continue };
                    let (seismic_loop_ir::RegionValue::Scalar(te, _), seismic_loop_ir::RegionValue::Scalar(ee, _)) = (tv, ev) else {
                        return Err(MissingServiceRates::MOVEMENT_BODY);
                    };
                    let tw = element_work(services, &then_block.stmts, te, &mut then_needed, depth)
                        .ok_or(MissingServiceRates::MOVEMENT_BODY)?;
                    let ew = element_work(services, &else_block.stmts, ee, &mut else_needed, depth)
                        .ok_or(MissingServiceRates::MOVEMENT_BODY)?;
                    work = work.checked_add(tw).ok_or(MissingServiceRates::DEMAND_OVERFLOW)?
                        .checked_add(ew).ok_or(MissingServiceRates::DEMAND_OVERFLOW)?;
                }
                work = work.checked_add(instruction(cond, &mut needed, 0)?).ok_or(MissingServiceRates::DEMAND_OVERFLOW)?;
                let mut bubble = |sub_block: &seismic_loop_ir::compute::ComputationBlock, sub_needed: ElementUses| -> Result<ElementWork, MissingServiceRates> {
                    let mut forward_outer = |id: seismic_loop_ir::ValId| {
                        needed.entry(id).or_insert(0);
                        Some(())
                    };
                    checked_scope_work_with_ids(
                        false,
                        services,
                        &sub_block.stmts,
                        sub_needed,
                        load,
                        &mut forward_outer,
                    )
                };
                let tw = bubble(then_block, then_needed)?;
                let ew = bubble(else_block, else_needed)?;
                work = work.checked_add(tw).ok_or(MissingServiceRates::DEMAND_OVERFLOW)?
                    .checked_add(ew).ok_or(MissingServiceRates::DEMAND_OVERFLOW)?;
            }
            _ if complete => return Err(MissingServiceRates::MOVEMENT_BODY),
            _ => {}
        }
    }
    for id in needed.into_keys() { outer(id).ok_or(MissingServiceRates::MOVEMENT_BODY)?; }
    Ok(work)
}

struct ServingFactOracle<'a> {
    ctx: &'a ProviderPlanContext<'a>,
    contract_axes: &'a ContractAxes,
}

impl seismic_loop_ir::compute::access::SymFactOracle for ServingFactOracle<'_> {
    fn eval_sym_u64(&self, expr: &SymExpr) -> Option<u64> {
        if let Some(exact) = self.ctx.val_equiv.eval_sym_u64(expr) {
            return Some(exact);
        }
        let bound = Extent::from_sym_expr(expr, self.ctx.val_equiv);
        self.contract_axes
            .cost_extent(self.ctx, expr, bound, None)
            .priced()
    }

    fn static_sym_u64(&self, expr: &SymExpr) -> Option<u64> {
        self.ctx.val_equiv.eval_sym_u64(expr)
    }

    fn known_val_u64(&self, val: seismic_loop_ir::ValId) -> Option<u64> {
        self.ctx.val_equiv.known_const_of(val)
    }

    fn sym_equal(&self, lhs: &SymExpr, rhs: &SymExpr) -> bool {
        self.ctx.val_equiv.sym_equal(lhs, rhs)
            || self
                .ctx
                .val_equiv
                .sym_equal(&lhs.simplify(), &rhs.simplify())
    }

    fn sym_upper_u64(&self, expr: &SymExpr) -> Option<u64> {
        Extent::from_sym_expr(expr, self.ctx.val_equiv).upper()
    }

    fn sym_lower_u64(&self, expr: &SymExpr) -> u64 {
        Extent::from_sym_expr(expr, self.ctx.val_equiv).lower()
    }
}

mod guarded_rows;
pub use guarded_rows::guarded_selectors;
mod rotation;

#[derive(Clone, Copy, Default)]
struct MovementWork {
    guarded: bool,
    native_width_required: bool,
    nested: bool,
    // A unit-stride, one-axis prefix changes traffic and packet tails,
    // never the launch geometry or the destination allocation.
    active_prefix: Option<u64>,
    delegated_extent: Option<u64>,
    stream_bytes: u64,
    broadcast_bytes: u64,
    broadcast_first: u64,
    outer_bytes: u64,
    element: ElementWork,
    outer: ElementWork,
    rows: Option<u64>,
}

impl MovementWork {
    /// Even perfect packing needs a full issue for the final partial
    /// subgroup of each distinct instruction. Row-level definitions
    /// and per-element definitions have separate participation counts.
    fn gpu_fma(self, elements: u64, width: u32) -> Option<crate::planner::GpuFma> {
        let rows = self.rows.unwrap_or(1);
        let issues = |work: ElementWork, n: u64| {
            work.native_fmas.checked_mul(n.div_ceil(u64::from(width)))
        };
        let waves = issues(self.element, elements)?.checked_add(issues(self.outer, rows)?)?;
        let steps = if elements == 0 { 0 } else { self.element.fma_depth }
            .max(if rows == 0 { 0 } else { self.outer.fma_depth });
        Some(crate::planner::GpuFma::lanes(steps, waves))
    }

    fn packet_extent(self, domain: Extent) -> Option<u64> {
        // The served row count alone is not a launch invariant. Monotonicity
        // proves constant active work when both clipped endpoints agree.
        let low = self.active(domain.lower());
        let high = domain.upper().map(|n| self.active(n)).or(self.active_prefix)?;
        (low == high).then_some(low)
    }

    fn active(self, extent: u64) -> u64 {
        self.active_prefix.map_or(extent, |bound| extent.min(bound))
    }
}

/// A true-arm comparison of a zero-origin axis with a nonnegative bound
/// selects exactly the first min(bound, extent) participants. Follow only
/// immutable definitions in this scope. Data-dependent masks need a census.
fn axis_prefix(
    stmts: &[(seismic_loop_ir::StmtId, seismic_loop_ir::compute::Statement)],
    cond: &PureExpr,
    axis: &PureExpr,
) -> Option<u64> {
    use seismic_lang::reference_math::ReferenceScalar::{I32, U32, U64};
    use seismic_loop_ir::compute::Statement;
    let mut resolved = cond;
    for (_, stmt) in stmts.iter().rev() {
        if let (PureExpr::Val(id), Statement::Let { dst, expr, .. }) = (resolved, stmt) {
            if id == dst { resolved = expr; }
        }
    }
    let PureExpr::Binary { op: seismic_loop_ir::PureBinaryOp::Lt, lhs, rhs, .. } = resolved
        else { return None };
    if lhs.as_ref() != axis { return None; }
    match rhs.as_ref() {
        PureExpr::Const(U32(n)) => Some(u64::from(*n)),
        PureExpr::Const(U64(n)) => Some(*n),
        PureExpr::Const(I32(n)) => u64::try_from(*n).ok(),
        _ => None,
    }
}

/// A rectangular read-only gather belongs to its load statement. Its map
/// consumers account for the scalar result, not another copy of the read.
/// The selector is loaded inside the same parallel body or an enclosing
/// scope: bill one stream of selectors and keep all additional requests
/// visible, without assuming either cache hits or uniqueness of the selected rows.
fn checked_row_gather<O: seismic_loop_ir::compute::access::SymFactOracle>(
    oracle: &O,
    program: &seismic_loop_ir::compute::Computation,
    scheduled: &[crate::planning::plan_graph::ScheduledOp],
    op: &ScheduledIndexedAccess,
    primary: Option<TensorId>,
    scan_visits: Option<&seismic_measure::pricing::RecurrentScanVisits>,
) -> Result<MovementWork, MissingServiceRates> {
    use crate::planning::partition::{find_physical_view, physical_view_participant_dims_injective};
    use crate::planning::plan_graph::ControlGuard;
    use seismic_loop_ir::compute::access::{
        analyze_access, AccessDomain, AccessEffect, AxisRole, CoordRelation, DomainAxis,
        LexicalScope,
    };
    use seismic_loop_ir::compute::{IterationDomain, Statement};
    const ACCESS: MissingServiceRates = MissingServiceRates::MOVEMENT_ACCESS;
    const OVERFLOW: MissingServiceRates = MissingServiceRates::DEMAND_OVERFLOW;
    let [id] = op.stmt_ids.as_slice() else { return Err(ACCESS) };
    if op.is_scatter
        || op.collision_law != IndexedAccessCollisionLaw::ReadOnlyGather
        || !op.output_tensors.is_empty()
    {
        return Err(ACCESS);
    }
    let mut block = &program.body;
    let mut axes: Vec<DomainAxis> = Vec::new();
    let mut par_indices: Vec<usize> = Vec::new();
    let mut seq_indices: Vec<usize> = Vec::new();
    let mut scopes: Vec<LexicalScope<'_>> = Vec::new();
    let mut guarded = false;
    for guard in &op.guards {
        // A nested gather has no separate loop. Its enclosing checked
        // fold accounts for selector and payload at the actual fold
        // multiplicity. Retain this operation for its binding obligations.
        if let ControlGuard::ReduceElement { stmt_id } = guard {
            let (_, fold) = block.stmts.iter().find(|(i, _)| i == stmt_id).ok_or(ACCESS)?;
            let owns = scheduled.iter().any(|s| s.stmt_id == *stmt_id && matches!(
                &s.kind, crate::planning::plan_graph::ScheduledOpKind::Reduce(_)
            ));
            return (owns && crate::planning::partition::indexed_fold_load(fold, *id))
                .then(MovementWork::default).ok_or(ACCESS);
        }
        match guard {
            ControlGuard::ParFor { stmt_id, .. } => {
                let pos = block.stmts.iter().position(|(i, _)| i == stmt_id).ok_or(ACCESS)?;
                let Statement::ParFor { axes: domains, body, .. } = &block.stmts[pos].1
                    else { return Err(ACCESS) };
                scopes.push(LexicalScope {
                    stmts: &block.stmts[..pos],
                    active_axes: axes.len(),
                });
                for domain in domains {
                    let IterationDomain::Range { axis, start, end, step } = domain else { return Err(ACCESS) };
                    if *start != SymExpr::Const(0) || *step != SymExpr::Const(1) { return Err(ACCESS); }
                    let idx = axes.len();
                    axes.push(DomainAxis {
                        axis: *axis,
                        role: AxisRole::ParallelOuter,
                        extent_sym: end.clone(),
                        extent: oracle.eval_sym_u64(end),
                        upper: oracle.sym_upper_u64(end),
                    });
                    par_indices.push(idx);
                }
                block = body;
            }
            ControlGuard::SeqFor { stmt_id, axes: g_axes, .. } => {
                let pos = block.stmts.iter().position(|(i, _)| i == stmt_id).ok_or(ACCESS)?;
                let Statement::SeqFor { axes: domains, body, .. } = &block.stmts[pos].1
                    else { return Err(ACCESS) };
                if domains != g_axes { return Err(ACCESS); }
                scopes.push(LexicalScope {
                    stmts: &block.stmts[..pos],
                    active_axes: axes.len(),
                });
                for domain in domains {
                    match domain {
                        IterationDomain::Range { axis, start, end, step } => {
                            if *start != SymExpr::Const(0) || *step != SymExpr::Const(1) {
                                return Err(ACCESS);
                            }
                            let idx = axes.len();
                            axes.push(DomainAxis {
                                axis: *axis,
                                role: AxisRole::Sequential,
                                extent_sym: end.clone(),
                                extent: oracle.eval_sym_u64(end),
                                upper: oracle.sym_upper_u64(end),
                            });
                            seq_indices.push(idx);
                        }
                        IterationDomain::RaggedRange { axis, .. } => {
                            let max_seg = scan_visits
                                .map(|v| v.as_slice().iter().copied().max().unwrap_or(0));
                            let idx = axes.len();
                            axes.push(DomainAxis {
                                axis: *axis,
                                role: AxisRole::Sequential,
                                extent_sym: SymExpr::Const(max_seg.unwrap_or(0) as i64),
                                extent: max_seg,
                                upper: max_seg,
                            });
                            seq_indices.push(idx);
                            guarded = true;
                        }
                        _ => return Err(ACCESS),
                    }
                }
                block = body;
            }
            ControlGuard::ContractEpilogue { stmt_id } => {
                let pos = block.stmts.iter().position(|(i, _)| i == stmt_id).ok_or(ACCESS)?;
                let Statement::Contract(spec) = &block.stmts[pos].1 else { return Err(ACCESS) };
                let ep = spec.epilogue.as_ref().ok_or(ACCESS)?;
                scopes.push(LexicalScope {
                    stmts: &block.stmts[..pos],
                    active_axes: axes.len(),
                });
                for c_axis in spec.batch_axes.iter().chain(&spec.m_axes).chain(&spec.n_axes) {
                    if !axes.iter().any(|a| a.axis == c_axis.axis) {
                        let idx = axes.len();
                        axes.push(DomainAxis {
                            axis: c_axis.axis,
                            role: AxisRole::ParallelOuter,
                            extent_sym: c_axis.extent.clone(),
                            extent: oracle.eval_sym_u64(&c_axis.extent),
                            upper: oracle.sym_upper_u64(&c_axis.extent),
                        });
                        par_indices.push(idx);
                    }
                }
                block = &ep.body;
            }
            ControlGuard::IfThen { stmt_id, cond } => {
                let pos = block.stmts.iter().position(|(i, _)| i == stmt_id).ok_or(ACCESS)?;
                let Statement::If { cond: actual, then_block, .. } = &block.stmts[pos].1
                    else { return Err(ACCESS) };
                if actual != cond { return Err(ACCESS); }
                scopes.push(LexicalScope {
                    stmts: &block.stmts[..pos],
                    active_axes: axes.len(),
                });
                guarded = true;
                block = then_block;
            }
            ControlGuard::IfElse { stmt_id, cond } => {
                let pos = block.stmts.iter().position(|(i, _)| i == stmt_id).ok_or(ACCESS)?;
                let Statement::If { cond: actual, else_block, .. } = &block.stmts[pos].1
                    else { return Err(ACCESS) };
                if actual != cond { return Err(ACCESS); }
                scopes.push(LexicalScope {
                    stmts: &block.stmts[..pos],
                    active_axes: axes.len(),
                });
                guarded = true;
                block = else_block;
            }
            _ => return Err(ACCESS),
        }
    }
    if par_indices.is_empty() { return Err(ACCESS); }
    let pos = block.stmts.iter().position(|(i, _)| i == id).ok_or(ACCESS)?;
    scopes.push(LexicalScope {
        stmts: &block.stmts[..pos],
        active_axes: axes.len(),
    });
    let Statement::Load { tensor, indices, dtype, component: None, .. } = &block.stmts[pos].1
        else { return Err(ACCESS) };
    let domain = AccessDomain { axes, scopes, guarded };
    let rel = analyze_access(program, &domain, oracle, *tensor, indices, AccessEffect::Read)
        .ok_or(ACCESS)?;

    // Guarded sequential dense gather (e.g. `short_conv_rows` window/projection
    // copy under `for tap in 0..(C - 1 + T) { if ... { window[src, taped + ..., ch] } }`):
    // charge full dense element transfer per trip with zero cache credit under the
    // guarded envelope.
    if guarded && !seq_indices.is_empty() && op.input_tensors.contains(tensor) {
        let source = find_physical_view(program, *tensor).ok_or(ACCESS)?;
        let source_fmt = repr_to_operand_format(source.repr).map_err(|_| ACCESS)?;
        if *dtype == source.decoded_dtype
            && source.extents.len() == indices.len()
            && source_fmt.elems_per_block() == 1
            && matches!(source_fmt.kind(), seismic_lang::registry::RepresentationKind::Dense(_))
            && physical_view_participant_dims_injective(source, &vec![true; source.extents.len()])
        {
            let mut par_iters = 1u64;
            for &i in &par_indices {
                let n = domain.axes[i]
                    .extent
                    .ok_or(MissingServiceRates::SYMBOLIC_DOMAIN)?;
                par_iters = par_iters.checked_mul(n).ok_or(OVERFLOW)?;
            }
            let mut seq_trips = 1u64;
            for &i in &seq_indices {
                let n = domain.axes[i]
                    .extent
                    .ok_or(MissingServiceRates::SYMBOLIC_DOMAIN)?;
                seq_trips = seq_trips.checked_mul(n).ok_or(OVERFLOW)?;
            }
            let table_bytes = u64::from(source_fmt.bytes_per_block());
            return Ok(MovementWork {
                guarded: true,
                nested: true,
                rows: Some(par_iters),
                delegated_extent: Some(seq_trips),
                stream_bytes: table_bytes,
                ..MovementWork::default()
            });
        }
    }

    let [selector, table] = op.input_tensors.as_slice() else { return Err(ACCESS) };
    if primary != Some(*selector) {
        return Err(ACCESS);
    }
    let input = find_physical_view(program, *selector).ok_or(ACCESS)?;
    let source = find_physical_view(program, *table).ok_or(ACCESS)?;
    let source_fmt = repr_to_operand_format(source.repr).map_err(|_| ACCESS)?;
    let dense_input = input.slab.is_none()
        && input.access == seismic_loop_ir::StorageAccess::DeviceRead
        && input.repr == seismic_lang::registry::dense(input.decoded_dtype)
        && physical_view_participant_dims_injective(input, &vec![true; input.extents.len()]);
    let valid_source = source.slab.is_none()
        && source.access == seismic_loop_ir::StorageAccess::DeviceRead
        && physical_view_participant_dims_injective(source, &vec![true; source.extents.len()]);

    // Inner sequential-loop 2D scalar gather (e.g. `coordinates[row, comp]` in
    // `rotate_head`, where `row` is an enclosing parallel axis or singleton `0`
    // and `comp = rotary_components[pair]` is indexed by the inner `SeqFor`).
    if !seq_indices.is_empty()
        && rel.coords.len() == 2
        && source.extents.len() == 2
        && *table == *tensor
        && *dtype == source.decoded_dtype
        && source.storage != input.storage
        && dense_input
        && valid_source
        && input.extents.len() == 1
        && matches!(input.decoded_dtype, DType::I32 | DType::U32 | DType::U64)
        && source_fmt.elems_per_block() == 1
    {
        let row_ok = match &rel.coords[0] {
            CoordRelation::Const {
                value: 0,
                singleton_extent: true,
                ..
            } => true,
            CoordRelation::Affine {
                terms,
                surjective: true,
                ..
            } => terms.len() == 1 && par_indices.contains(&terms[0].axis_index),
            _ => false,
        };
        if row_ok {
            if let CoordRelation::Indirect {
                selector: Some(sel),
                ..
            } = &rel.coords[1]
            {
                if sel.tensor == *selector && sel.dtype == input.decoded_dtype {
                    if let [CoordRelation::Affine {
                        terms,
                        surjective: true,
                        ..
                    }] = sel.access.coords.as_slice()
                    {
                        if terms.len() == 1 && seq_indices.contains(&terms[0].axis_index) {
                            let sel_ax_idx = terms[0].axis_index;
                            let mut par_iters = 1u64;
                            for &i in &par_indices {
                                let n = domain.axes[i]
                                    .extent
                                    .ok_or(MissingServiceRates::SYMBOLIC_DOMAIN)?;
                                par_iters = par_iters.checked_mul(n).ok_or(OVERFLOW)?;
                            }
                            let mut seq_trips = 1u64;
                            for &i in &seq_indices {
                                let n = domain.axes[i]
                                    .extent
                                    .ok_or(MissingServiceRates::SYMBOLIC_DOMAIN)?;
                                seq_trips = seq_trips.checked_mul(n).ok_or(OVERFLOW)?;
                            }
                            let sel_len = domain.axes[sel_ax_idx]
                                .extent
                                .ok_or(MissingServiceRates::SYMBOLIC_DOMAIN)?;
                            let selector_bytes = u64::from(dtype_bytes(input.decoded_dtype));
                            let table_bytes = u64::from(source_fmt.bytes_per_block());
                            return Ok(MovementWork {
                                guarded,
                                nested: true,
                                rows: Some(par_iters),
                                delegated_extent: Some(seq_trips),
                                stream_bytes: table_bytes,
                                broadcast_bytes: selector_bytes,
                                broadcast_first: sel_len
                                    .checked_mul(selector_bytes)
                                    .ok_or(OVERFLOW)?,
                                ..MovementWork::default()
                            });
                        }
                    }
                }
            }
        }
    }

    if !seq_indices.is_empty() { return Err(ACCESS); }
    let (row, Some(sel), suffix) = rel.leading_indirect().ok_or(ACCESS)? else {
        return Err(ACCESS);
    };
    if sel.tensor != *selector || sel.dtype != input.decoded_dtype {
        return Err(ACCESS);
    }
    let one = SymExpr::Const(1);
    let (rows_sym, tail_indices): (&SymExpr, Vec<usize>) = match sel.access.coords.as_slice() {
        [CoordRelation::Affine {
            terms,
            surjective: true,
            ..
        }] if terms.len() == 1 && par_indices.contains(&terms[0].axis_index) => {
            let sel_ax_idx = terms[0].axis_index;
            (
                &domain.axes[sel_ax_idx].extent_sym,
                par_indices
                    .iter()
                    .copied()
                    .filter(|&i| i != sel_ax_idx)
                    .collect(),
            )
        }
        [CoordRelation::Const {
            value: 0,
            singleton_extent: true,
            ..
        }] => (&one, par_indices.clone()),
        _ => return Err(ACCESS),
    };
    if *table != *tensor || *dtype != source.decoded_dtype || source.storage == input.storage
        || !dense_input || !valid_source || input.extents.len() != 1
        || !oracle.sym_extent_equal(&input.extents[0], rows_sym)
        || source.extents.len() != indices.len() || suffix.is_empty()
        || !matches!(input.decoded_dtype, DType::I32 | DType::U32 | DType::U64)
    {
        return Err(ACCESS);
    }
    // The selector has exactly one consumer in the innermost block.
    if !block.yields.is_empty() { return Err(ACCESS); }
    let mut uses = std::collections::HashSet::new();
    let mut defs = std::collections::HashSet::new();
    for (other, stmt) in &block.stmts {
        if other != id {
            crate::planning::partition::collect_stmt_defs_and_uses(stmt, &mut defs, &mut uses);
        }
    }
    if uses.contains(&row) { return Err(ACCESS); }
    if rel
        .suffix_relation(1)
        .full_surjection_over(&domain, &tail_indices)
        .is_none()
    {
        return Err(ACCESS);
    }
    let mut width = 1u64;
    for &i in &tail_indices {
        let n = domain.axes[i]
            .extent
            .ok_or(MissingServiceRates::SYMBOLIC_DOMAIN)?;
        width = width.checked_mul(n).ok_or(OVERFLOW)?;
    }
    let selector_bytes = u64::from(dtype_bytes(input.decoded_dtype));
    let row_count = oracle
        .eval_sym_u64(rows_sym)
        .ok_or(MissingServiceRates::SYMBOLIC_DOMAIN)?;
    let observed = program.dim_facts.present_indices.get(selector).copied();
    let stream_bytes = width
        .div_ceil(u64::from(source_fmt.elems_per_block()))
        .checked_mul(u64::from(source_fmt.bytes_per_block()))
        .ok_or(OVERFLOW)?;
    Ok(MovementWork {
        guarded: guarded && observed.is_none() && row_count > 0,
        stream_bytes,
        broadcast_bytes: width.checked_mul(selector_bytes).ok_or(OVERFLOW)?,
        broadcast_first: if width == 0 { 0 } else { row_count.checked_mul(selector_bytes).ok_or(OVERFLOW)? },
        ..MovementWork::default()
    })
}

fn non_singleton_order_matches(
    domain: &seismic_loop_ir::compute::access::AccessDomain<'_>,
    expected_axes: &[usize],
    matched_axes: &[usize],
) -> bool {
    let is_singleton = |ax_idx: usize| {
        domain
            .axes
            .get(ax_idx)
            .is_some_and(|a| a.extent == Some(1) && a.upper == Some(1))
    };
    let dom_axes = expected_axes.iter().copied().filter(|&i| !is_singleton(i));
    let idx_axes = matched_axes.iter().copied().filter(|&i| !is_singleton(i));
    dom_axes.eq(idx_axes)
}

/// Verify that a branch condition in `IfThen`/`IfElse` is built purely from
/// provable operations, parameters, reductions, contractions, or loads in the
/// enclosing lexical scopes. Genuinely opaque conditions fail closed.
fn checked_cond_provable(
    services: ElementServices,
    program: &seismic_loop_ir::compute::Computation,
    scheduled: &[crate::planning::plan_graph::ScheduledOp],
    scopes: &[seismic_loop_ir::compute::access::LexicalScope<'_>],
    cond: &PureExpr,
) -> Result<(), MissingServiceRates> {
    use seismic_loop_ir::compute::Statement;
    let external = |id| {
        program.params.iter().any(|param| {
            matches!(param, seismic_loop_ir::RegionParam::Scalar(v, _) if *v == id)
        })
    };
    let mut needed = ElementUses::new();
    let top_stmts = scopes.last().map_or(&[][..], |f| f.stmts);
    element_work(services, top_stmts, cond, &mut needed, 0)
        .ok_or(MissingServiceRates::MOVEMENT_BODY)?;
    for frame in scopes.iter().rev() {
        if needed.is_empty() {
            break;
        }
        let mut unresolved = ElementUses::new();
        checked_scope_work_with_ids(
            false,
            services,
            frame.stmts,
            needed,
            &mut |_, tensor, _, dtype| {
                let view = crate::planning::partition::find_physical_view(program, tensor)?;
                (view.decoded_dtype == dtype).then_some(())
            },
            &mut |id| {
                if !external(id)
                    && !frame.stmts.iter().any(|(sid, stmt)| match stmt {
                        Statement::Contract(spec) => spec.outputs.iter().any(|(v, _)| *v == id),
                        Statement::Reduce { outputs, .. } => {
                            outputs.iter().any(|out| {
                                matches!(
                                    out,
                                    seismic_loop_ir::compute::ReduceOutput::Scalar { dst, .. }
                                        if *dst == id
                                )
                            }) && scheduled.iter().any(|s| {
                                s.stmt_id == *sid
                                    && matches!(
                                        &s.kind,
                                        crate::planning::plan_graph::ScheduledOpKind::Reduce(_)
                                    )
                            })
                        }
                        _ => false,
                    })
                {
                    unresolved.insert(id, 0);
                }
                Some(())
            },
        )?;
        needed = unresolved;
    }
    if !needed.is_empty() {
        return Err(MissingServiceRates::MOVEMENT_BODY);
    }
    Ok(())
}

/// Prove one dense stream per independent load and a full or prefix output pass.
/// Driven directly from [`seismic_loop_ir::compute::access::AccessRelation`]
/// so coordinate bijectivity, finite-width bounds, broadcast cardinality, and
/// indirect selector witnesses share a single semantic authority.
fn checked_map_work<O: seismic_loop_ir::compute::access::SymFactOracle>(
    services: ElementServices,
    oracle: &O,
    program: &seismic_loop_ir::compute::Computation,
    op: &ScheduledMap,
    scheduled: &[crate::planning::plan_graph::ScheduledOp],
    req: &MovementProviderRequest<'_>,
    scan_visits: Option<&seismic_measure::pricing::RecurrentScanVisits>,
) -> Result<MovementWork, MissingServiceRates> {
    const BODY: MissingServiceRates = MissingServiceRates::MOVEMENT_BODY;
    const ACCESS: MissingServiceRates = MissingServiceRates::MOVEMENT_ACCESS;
    const OVERFLOW: MissingServiceRates = MissingServiceRates::DEMAND_OVERFLOW;
    use crate::planning::partition::find_physical_view;
    use crate::planning::plan_graph::ControlGuard;
    use seismic_loop_ir::compute::access::{
        analyze_access, AccessDomain, AccessEffect, AccessUncertainty, AxisRole, CoordRelation,
        DomainAxis, LexicalScope,
    };
    use seismic_loop_ir::compute::{IterationDomain, Statement};
    use std::collections::HashSet;

    // Projection and packet ownership depend on the CPU loop structure.
    // The arithmetic inside each scope still follows its precision policy.
    let cpu = matches!(services, ElementServices::ExactCpu | ElementServices::StandardCpu);
    let [target] = op.stmt_ids.as_slice() else { return Err(BODY) };
    let (output, view) = req.primary_view;
    let mut block = &program.body;
    let mut axes: Vec<DomainAxis> = Vec::new();
    let mut par_indices: Vec<usize> = Vec::new();
    let mut seq_indices: Vec<usize> = Vec::new();
    let mut scopes: Vec<LexicalScope<'_>> = Vec::new();
    let mut scope_par_counts: Vec<usize> = Vec::new();
    let mut accumulators: Vec<seismic_loop_ir::ValId> = Vec::new();
    let mut active_prefix = None;
    let mut sequential: Option<(seismic_loop_ir::AxisId, &SymExpr, u64)> = None;
    let mut seq_trips = 1u64;
    let mut has_ragged_seq = false;
    let mut par_depth = 0usize;
    let mut outer_par_count = 0usize;
    let mut guarded = false;
    let mut from_contract_epilogue = false;

    for guard in &op.guards {
        if let ControlGuard::SeqFor { stmt_id, axes: g_axes, .. } = guard {
            let pos = block.stmts.iter().position(|(id, _)| id == stmt_id).ok_or(BODY)?;
            let Statement::SeqFor { axes: actual, body, .. } = &block.stmts[pos].1
                else { return Err(BODY) };
            if actual != g_axes { return Err(BODY); }
            scopes.push(LexicalScope {
                stmts: &block.stmts[..pos],
                active_axes: axes.len(),
            });
            scope_par_counts.push(par_indices.len());
            if cpu && op.guards.len() == 1 {
                // One serial worker owns a stationary scalar. The counted
                // source domain, not the destination shape, determines trips.
                let [IterationDomain::Range {
                    axis, start: SymExpr::Const(0), end, step: SymExpr::Const(1),
                }] = actual.as_slice() else { return Err(BODY) };
                let count = oracle.eval_sym_u64(end).ok_or(MissingServiceRates::SYMBOLIC_DOMAIN)?;
                sequential = Some((*axis, end, count));
                axes.push(DomainAxis {
                    axis: *axis,
                    role: AxisRole::Sequential,
                    extent_sym: end.clone(),
                    extent: Some(count),
                    upper: oracle.sym_upper_u64(end),
                });
            } else {
                for domain in actual {
                    match domain {
                        IterationDomain::Range {
                            axis, start: SymExpr::Const(0), end, step: SymExpr::Const(1),
                        } => {
                            let count = oracle
                                .eval_sym_u64(end)
                                .ok_or(MissingServiceRates::SYMBOLIC_DOMAIN)?;
                            seq_trips = seq_trips.checked_mul(count).ok_or(OVERFLOW)?;
                            let idx = axes.len();
                            axes.push(DomainAxis {
                                axis: *axis,
                                role: AxisRole::Sequential,
                                extent_sym: end.clone(),
                                extent: Some(count),
                                upper: oracle.sym_upper_u64(end),
                            });
                            seq_indices.push(idx);
                        }
                        IterationDomain::RaggedRange { axis, .. } => {
                            let visits = scan_visits.ok_or(MissingServiceRates::SYMBOLIC_DOMAIN)?;
                            let max_seg = visits.as_slice().iter().copied().max().unwrap_or(0);
                            seq_trips = seq_trips.checked_mul(max_seg).ok_or(OVERFLOW)?;
                            has_ragged_seq = true;
                            guarded = true;
                            let idx = axes.len();
                            axes.push(DomainAxis {
                                axis: *axis,
                                role: AxisRole::Sequential,
                                extent_sym: SymExpr::Const(max_seg as i64),
                                extent: Some(max_seg),
                                upper: None,
                            });
                            seq_indices.push(idx);
                        }
                        _ => return Err(BODY),
                    }
                }
            }
            block = body;
            continue;
        }
        if let ControlGuard::IfThen { stmt_id, cond } = guard {
            let pos = block.stmts.iter().position(|(id, _)| id == stmt_id).ok_or(BODY)?;
            let Statement::If { cond: actual, then_block, .. } = &block.stmts[pos].1 else { return Err(BODY) };
            if actual != cond { return Err(BODY); }
            scopes.push(LexicalScope {
                stmts: &block.stmts[..pos],
                active_axes: axes.len(),
            });
            scope_par_counts.push(par_indices.len());
            if cpu && par_indices.len() == 1 && seq_indices.is_empty() && view.extents.len() == 1 && accumulators.is_empty() && !guarded {
                let ax_expr = PureExpr::Axis(axes[par_indices[0]].axis);
                if let Some(bound) = axis_prefix(&block.stmts[..pos], cond, &ax_expr) {
                    active_prefix = Some(active_prefix.map_or(bound, |n| bound.min(n)));
                    block = then_block;
                    continue;
                }
            }
            checked_cond_provable(services, program, scheduled, &scopes, cond)?;
            guarded = true;
            block = then_block;
            continue;
        }
        if let ControlGuard::IfElse { stmt_id, cond } = guard {
            let pos = block.stmts.iter().position(|(id, _)| id == stmt_id).ok_or(BODY)?;
            let Statement::If { cond: actual, else_block, .. } = &block.stmts[pos].1 else { return Err(BODY) };
            if actual != cond { return Err(BODY); }
            scopes.push(LexicalScope {
                stmts: &block.stmts[..pos],
                active_axes: axes.len(),
            });
            scope_par_counts.push(par_indices.len());
            checked_cond_provable(services, program, scheduled, &scopes, cond)?;
            guarded = true;
            block = else_block;
            continue;
        }
        if let ControlGuard::ContractEpilogue { stmt_id } = guard {
            let pos = block.stmts.iter().position(|(id, _)| id == stmt_id).ok_or(BODY)?;
            let Statement::Contract(spec) = &block.stmts[pos].1 else { return Err(BODY) };
            let ep = spec.epilogue.as_ref().ok_or(BODY)?;
            scopes.push(LexicalScope {
                stmts: &block.stmts[..pos],
                active_axes: axes.len(),
            });
            scope_par_counts.push(par_indices.len());
            outer_par_count = par_indices.len();
            let role = if par_depth == 0 {
                AxisRole::ParallelOuter
            } else {
                AxisRole::ParallelInner
            };
            for c_axis in spec.batch_axes.iter().chain(&spec.m_axes).chain(&spec.n_axes) {
                if !axes.iter().any(|a| a.axis == c_axis.axis) {
                    let idx = axes.len();
                    axes.push(DomainAxis {
                        axis: c_axis.axis,
                        role,
                        extent_sym: c_axis.extent.clone(),
                        extent: oracle.eval_sym_u64(&c_axis.extent),
                        upper: oracle.sym_upper_u64(&c_axis.extent),
                    });
                    par_indices.push(idx);
                }
            }
            par_depth += 1;
            from_contract_epilogue = true;
            accumulators.clear();
            for (_, prior_st) in &block.stmts[..pos] {
                if let Statement::Contract(prior_spec) = prior_st {
                    for &(v, _) in &prior_spec.outputs {
                        if !accumulators.contains(&v) {
                            accumulators.push(v);
                        }
                    }
                }
            }
            if !accumulators.contains(&ep.accum_val) {
                accumulators.push(ep.accum_val);
            }
            block = &ep.body;
            continue;
        }
        let ControlGuard::ParFor { stmt_id, .. } = guard else { return Err(BODY) };
        let pos = block.stmts.iter().position(|(id, _)| id == stmt_id).ok_or(BODY)?;
        let Statement::ParFor { axes: par_axes, body, .. } = &block.stmts[pos].1 else { return Err(BODY) };
        scopes.push(LexicalScope {
            stmts: &block.stmts[..pos],
            active_axes: axes.len(),
        });
        scope_par_counts.push(par_indices.len());
        outer_par_count = par_indices.len();
        let role = if par_depth == 0 {
            AxisRole::ParallelOuter
        } else {
            AxisRole::ParallelInner
        };
        for domain in par_axes {
            let IterationDomain::Range { axis, start, end, step } = domain else { return Err(BODY) };
            if *start != SymExpr::Const(0) || *step != SymExpr::Const(1) {
                return Err(ACCESS);
            }
            let idx = axes.len();
            axes.push(DomainAxis {
                axis: *axis,
                role,
                extent_sym: end.clone(),
                extent: oracle.eval_sym_u64(end),
                upper: oracle.sym_upper_u64(end),
            });
            par_indices.push(idx);
        }
        par_depth += 1;
        block = body;
    }

    let pos = block.stmts.iter().position(|(id, _)| id == target).ok_or(BODY)?;

    // First-class slice/plane movement (`Statement::Repack`, e.g. `copy_rows`
    // and `attention_kv` KV history append). Accounts for exact trailing-slice
    // traffic across dense, block-packed, and slabbed views.
    if let Statement::Repack {
        src,
        dst,
        src_batch_indices,
        dst_batch_indices,
        ..
    } = &block.stmts[pos].1
    {
        if Some(*dst) != output { return Err(ACCESS); }
        let src_view = find_physical_view(program, *src).ok_or(ACCESS)?;
        let dst_view = find_physical_view(program, *dst).ok_or(ACCESS)?;
        let src_fmt = repr_to_operand_format(src_view.repr).map_err(|_| ACCESS)?;
        let dst_fmt = repr_to_operand_format(dst_view.repr).map_err(|_| ACCESS)?;
        let src_tail = src_view.extents.get(src_batch_indices.len()..).ok_or(ACCESS)?;
        let dst_tail = dst_view.extents.get(dst_batch_indices.len()..).ok_or(ACCESS)?;
        if src_tail.is_empty()
            || src_tail.len() != dst_tail.len()
            || !src_tail.iter().zip(dst_tail).all(|(a, b)| oracle.sym_extent_equal(a, b))
        {
            return Err(ACCESS);
        }
        let mut slice_elems = 1u64;
        for ext in dst_tail {
            let n = oracle
                .eval_sym_u64(ext)
                .ok_or(MissingServiceRates::SYMBOLIC_DOMAIN)?;
            slice_elems = slice_elems.checked_mul(n).ok_or(OVERFLOW)?;
        }
        let mut outer_iters = seq_trips;
        for &i in &par_indices {
            let n = axes[i]
                .extent
                .ok_or(MissingServiceRates::SYMBOLIC_DOMAIN)?;
            outer_iters = outer_iters.checked_mul(n).ok_or(OVERFLOW)?;
        }
        let src_slice_bytes = slice_elems
            .div_ceil(u64::from(src_fmt.elems_per_block()))
            .checked_mul(u64::from(src_fmt.bytes_per_block()))
            .ok_or(OVERFLOW)?;
        let dst_slice_bytes = slice_elems
            .div_ceil(u64::from(dst_fmt.elems_per_block()))
            .checked_mul(u64::from(dst_fmt.bytes_per_block()))
            .ok_or(OVERFLOW)?;
        let total_bytes = outer_iters
            .checked_mul(src_slice_bytes.checked_add(dst_slice_bytes).ok_or(OVERFLOW)?)
            .ok_or(OVERFLOW)?;
        return Ok(MovementWork {
            guarded: guarded && outer_iters > 0,
            nested: true,
            rows: Some(outer_iters),
            delegated_extent: Some(slice_elems),
            outer_bytes: total_bytes,
            ..MovementWork::default()
        });
    }

    let Statement::Store { tensor, indices, value, .. } = &block.stmts[pos].1 else { return Err(BODY) };
    let prefix = &block.stmts[..pos];
    let outer_scopes_len = scopes.len();
    scopes.push(LexicalScope {
        stmts: prefix,
        active_axes: axes.len(),
    });
    let domain = AccessDomain {
        axes,
        scopes,
        guarded,
    };

    let all_axis_indices: Vec<usize> = par_indices
        .iter()
        .chain(seq_indices.iter())
        .copied()
        .collect();
    let inner_par_indices: &[usize] =
        if par_depth >= 2 && outer_par_count > 0 && par_indices.len() > outer_par_count {
            &par_indices[outer_par_count..]
        } else {
            &[]
        };
    let prod_axes = |idxs: &[usize], base: u64| -> Result<u64, MissingServiceRates> {
        let mut total = base;
        for &i in idxs {
            let n = domain.axes[i]
                .extent
                .ok_or(MissingServiceRates::SYMBOLIC_DOMAIN)?;
            total = total.checked_mul(n).ok_or(OVERFLOW)?;
        }
        Ok(total)
    };
    let is_dense_1epb = |v: &PhysicalView| -> bool {
        repr_to_operand_format(v.repr).is_ok_and(|fmt| {
            fmt.elems_per_block() == 1
                && matches!(fmt.kind(), seismic_lang::registry::RepresentationKind::Dense(_))
        })
    };

    let store_rel =
        analyze_access(program, &domain, oracle, *tensor, indices, AccessEffect::Write)
            .ok_or(ACCESS)?;

    let mut nested = false;
    let mut delegated_extent = None;
    let mut row_scope = None;
    let mut local_scratch_store = false;
    let mut store_is_leading_scatter = false;
    let mut indirect_row_vals = HashSet::new();

    if cpu && (op.guards.is_empty() || sequential.is_some()) {
        if !matches!(
            store_rel.coords.as_slice(),
            [CoordRelation::Const {
                value: 0,
                singleton_extent: true,
                ..
            }]
        ) {
            return Err(ACCESS);
        }
    } else if let Some(matched_inner) = (!inner_par_indices.is_empty())
        .then(|| store_rel.full_surjection_over(&domain, inner_par_indices))
        .flatten()
    {
        // Delegated inner loop writing a per-root local scratch (e.g. `qh[c]`,
        // `prepared_q[c]`, or `state_space_gate`'s `gated[local, ch]`).
        if matches!(
            services,
            ElementServices::ExactCpu | ElementServices::StandardCpu | ElementServices::Generic
        ) && !non_singleton_order_matches(&domain, inner_par_indices, &matched_inner)
        {
            return Err(ACCESS);
        }
        let outer_iters = prod_axes(&par_indices[..outer_par_count], seq_trips)?;
        let inner_elems = prod_axes(inner_par_indices, 1)?;
        nested = true;
        local_scratch_store = true;
        row_scope = Some(outer_iters);
        delegated_extent = Some(inner_elems);
    } else if inner_par_indices.len() == 1
        && store_rel.coords.len() == 1
        && matches!(
            &store_rel.coords[0],
            CoordRelation::Affine {
                terms,
                injective: true,
                in_bounds: true,
                ..
            } if terms.len() == 1 && terms[0].axis_index == inner_par_indices[0]
        )
    {
        // Strided/offset affine 1D local scratch store inside an inner `ParFor`
        // (e.g. `rotate_head` writing `out[first + 2*pair]` / `out[first + pair + P]`).
        let outer_iters = prod_axes(&par_indices[..outer_par_count], seq_trips)?;
        let inner_elems = prod_axes(inner_par_indices, 1)?;
        nested = true;
        local_scratch_store = true;
        row_scope = Some(outer_iters);
        delegated_extent = Some(inner_elems);
    } else if !seq_indices.is_empty()
        && !par_indices.is_empty()
        && store_rel.full_surjection_over(&domain, &seq_indices).is_some()
    {
        // Inner `SeqFor` writing a per-root local scratch (e.g. `emit_copy_vec_slice`).
        let outer_iters = prod_axes(&par_indices, 1)?;
        nested = true;
        local_scratch_store = true;
        row_scope = Some(outer_iters);
        delegated_extent = Some(seq_trips);
    } else if seq_indices.len() == 1
        && !par_indices.is_empty()
        && store_rel.coords.len() == 1
        && matches!(
            &store_rel.coords[0],
            CoordRelation::Affine {
                terms,
                injective: true,
                in_bounds: true,
                ..
            } if terms.len() == 1 && terms[0].axis_index == seq_indices[0]
        )
    {
        // Inner `SeqFor` performing strided/offset affine 1D local scratch stores.
        let outer_iters = prod_axes(&par_indices, 1)?;
        nested = true;
        local_scratch_store = true;
        row_scope = Some(outer_iters);
        delegated_extent = Some(seq_trips);
    } else if !seq_indices.is_empty()
        && !par_indices.is_empty()
        && is_dense_1epb(view)
        && store_rel.is_affine_trailing_slice(&domain, &par_indices, &seq_indices)
    {
        // Inner `SeqFor` stack writing an injective in-bounds affine trailing slice
        // of a dense view keyed by the outer `ParFor` domains (e.g. multi-plane KV
        // quantization `coeffs[row, kv, grp * 2 + slot]` and `codes[row, kv, grp * W + w]`).
        let outer_iters = prod_axes(&par_indices, 1)?;
        nested = true;
        local_scratch_store = true;
        row_scope = Some(outer_iters);
        delegated_extent = Some(seq_trips);
    } else if let Some(matched_all) = store_rel.full_surjection_over(&domain, &par_indices) {
        let is_delegated_inner = !inner_par_indices.is_empty()
            && !(from_contract_epilogue
                && inner_par_indices.iter().all(|&i| {
                    domain.axes[i].extent == Some(1) && domain.axes[i].upper == Some(1)
                }));
        if is_delegated_inner {
            if matches!(
                services,
                ElementServices::ExactCpu | ElementServices::StandardCpu | ElementServices::Generic
            ) && !non_singleton_order_matches(&domain, &par_indices, &matched_all)
                && !from_contract_epilogue
            {
                return Err(ACCESS);
            }
            let outer_iters = prod_axes(&par_indices[..outer_par_count], seq_trips)?;
            let inner_elems = prod_axes(inner_par_indices, 1)?;
            nested = true;
            row_scope = Some(outer_iters);
            delegated_extent = Some(inner_elems);
        } else if matches!(
            services,
            ElementServices::ExactCpu | ElementServices::StandardCpu | ElementServices::Generic
        ) && !non_singleton_order_matches(&domain, &par_indices, &matched_all)
        {
            // CPU packet masks still depend on the innermost loop order.
            return Err(ACCESS);
        }
    } else if !seq_indices.is_empty()
        && !par_indices.is_empty()
        && store_rel
            .full_surjection_over(&domain, &all_axis_indices)
            .is_some()
    {
        let outer_iters = prod_axes(&par_indices, 1)?;
        nested = true;
        local_scratch_store = true;
        row_scope = Some(outer_iters);
        delegated_extent = Some(seq_trips);
    } else if (has_ragged_seq || (guarded && !seq_indices.is_empty()))
        && !par_indices.is_empty()
        && is_dense_1epb(view)
    {
        // Guarded/ragged sequential map store over a dense 1-elem-per-block view
        // (e.g. `gated_delta` and `short_conv_rows` `window[dst, tap, ch]`).
        let outer_iters = prod_axes(&par_indices, 1)?;
        nested = true;
        local_scratch_store = true;
        row_scope = Some(outer_iters);
        delegated_extent = Some(seq_trips);
    } else if let Some((dst_row, Some(sel_witness), suffix)) = store_rel.leading_indirect() {
        // Guarded/indexed leading scatter store into a dense row slice
        // (e.g. `history_k[dst, kv, c]`, `history_k_codes[dst, kv, grp * W + w]`,
        // `rows[dst, head, c]`, or `window[dst, tap, ch]`).
        if suffix.is_empty() {
            return Err(ACCESS);
        }
        let sel_active = domain.scopes[sel_witness.scope_idx].active_axes;
        let sel_axes: Vec<usize> = (0..sel_active).collect();
        if !sel_witness.access.is_broadcast_over(&sel_axes) {
            return Err(ACCESS);
        }
        let sel_covered: HashSet<usize> = sel_witness
            .access
            .covered_axes_in_order()
            .unwrap_or_default()
            .into_iter()
            .collect();
        let trailing_par: Vec<usize> = par_indices
            .iter()
            .copied()
            .filter(|ax| !sel_covered.contains(ax))
            .collect();
        let suffix_rel = store_rel.suffix_relation(1);
        let suffix_ok = suffix_rel.full_surjection_over(&domain, &trailing_par).is_some()
            || (!seq_indices.is_empty()
                && is_dense_1epb(view)
                && (suffix_rel
                    .is_affine_trailing_slice(&domain, &trailing_par, &seq_indices)
                    || {
                        let mut trailing_all = trailing_par.clone();
                        trailing_all.extend_from_slice(&seq_indices);
                        suffix_rel
                            .full_surjection_over(&domain, &trailing_all)
                            .is_some()
                    }));
        if !suffix_ok {
            return Err(ACCESS);
        }
        indirect_row_vals.insert(dst_row);
        store_is_leading_scatter = true;
        if !inner_par_indices.is_empty() {
            let outer_iters = prod_axes(&par_indices[..outer_par_count], seq_trips)?;
            let inner_elems = prod_axes(inner_par_indices, 1)?;
            nested = true;
            row_scope = Some(outer_iters);
            delegated_extent = Some(inner_elems);
        } else if !seq_indices.is_empty() && !par_indices.is_empty() {
            let outer_iters = prod_axes(&par_indices, 1)?;
            nested = true;
            local_scratch_store = true;
            row_scope = Some(outer_iters);
            delegated_extent = Some(seq_trips);
        }
    } else {
        return Err(ACCESS);
    }

    if Some(*tensor) != output { return Err(ACCESS); }
    let coordinates = indices;
    let mut streams = HashSet::new();
    let check_dense_view = |tid: TensorId, extents: &[SymExpr], write: bool| -> Option<(StorageId, u64)> {
        let source = find_physical_view(program, tid)?;
        let format = repr_to_operand_format(source.repr).ok()?;
        if source.extents.len() != extents.len()
            || !source
                .extents
                .iter()
                .zip(extents)
                .all(|(a, b)| oracle.sym_extent_equal(a, b))
            // An in-place element update transfers both the read and the
            // write. A distinct tensor alias still needs an overlap proof.
            || (!write && source.storage == view.storage && Some(tid) != output)
            || format.elems_per_block() != 1
            || !crate::planning::partition::physical_view_participant_dims_injective(
                source,
                &vec![true; extents.len()],
            )
            || !matches!(
                format.kind(),
                seismic_lang::registry::RepresentationKind::Dense(_)
            )
        {
            return None;
        }
        Some((source.storage, u64::from(format.bytes_per_block())))
    };
    let stream = |streams: &mut HashSet<(StorageId, bool)>,
                  tid: TensorId,
                  extents: &[SymExpr],
                  write: bool|
     -> Option<u64> {
        let (storage, width) = check_dense_view(tid, extents, write)?;
        streams.insert((storage, write)).then_some(width)
    };
    let mut bytes = stream(&mut streams, *tensor, &view.extents, true).ok_or(ACCESS)?;
    let mut broadcast_bytes = 0u64;
    let mut broadcast_first = 0u64;
    let external = |id| {
        accumulators.contains(&id)
            || program.params.iter().any(|param| {
                matches!(param, seismic_loop_ir::RegionParam::Scalar(v, _) if *v == id)
            })
    };
    let inner_1d_axis_idx: Option<usize> = if seq_indices.len() == 1 {
        Some(seq_indices[0])
    } else if inner_par_indices.len() == 1 {
        Some(inner_par_indices[0])
    } else {
        None
    };
    let requested_events = domain.requested_events().ok();
    let mut parent_values = HashSet::new();
    let mut serial_reads = HashSet::new();
    // For a serial scalar update this store owns the complete body.
    // No sibling or unaccounted definition may disappear into its quote.
    if sequential.is_some() && pos + 1 != block.stmts.len() { return Err(BODY); }
    let element = element_scope_work_with_ids(
        sequential.is_some(),
        services,
        prefix,
        value,
        |load_stmt_id, tensor, load_indices, dtype| {
            let source = find_physical_view(program, tensor)?;
            if source.decoded_dtype != dtype
                || (Some(tensor) == output
                    && !store_is_leading_scatter
                    && !local_scratch_store
                    && load_indices != coordinates.as_slice())
            {
                return None;
            }
            // A separately scheduled load owns both the indexed transfer and
            // its proof. Its own unresolved requests flow through the coupled
            // launch, never through a second read.
            if scheduled.iter().any(|op| {
                op.stmt_id == load_stmt_id
                    && matches!(
                        &op.kind,
                        crate::planning::plan_graph::ScheduledOpKind::IndexedAccess(a)
                            if a.collision_law == IndexedAccessCollisionLaw::ReadOnlyGather
                    )
            }) {
                return Some(());
            }
            // A tensor accumulator produced by a coupled scheduled `Reduce` in
            // the same enclosing scope (e.g. OnlineSoftmax `acc: [W] f32`) lives
            // in CTA registers/SMEM owned by that reduce launch, not DRAM.
            let is_coupled_reduce_tensor = domain.scopes.iter().any(|f| {
                f.stmts.iter().any(|(sid, stmt)| match stmt {
                    Statement::Reduce { outputs, .. } => {
                        outputs.iter().any(|out| {
                            matches!(
                                out,
                                seismic_loop_ir::compute::ReduceOutput::Tensor { dst, .. }
                                    if *dst == tensor
                            )
                        }) && scheduled.iter().any(|s| {
                            s.stmt_id == *sid
                                && matches!(
                                    &s.kind,
                                    crate::planning::plan_graph::ScheduledOpKind::Reduce(_)
                                )
                        })
                    }
                    _ => false,
                })
            });
            if is_coupled_reduce_tensor {
                return Some(());
            }
            if let Some((axis, end, _)) = sequential {
                if Some(tensor) == output {
                    bytes = bytes.checked_add(stream(&mut streams, tensor, &view.extents, false)?)?;
                } else {
                    if load_indices != [PureExpr::Axis(axis)] { return None; }
                    if serial_reads.insert(tensor) {
                        bytes = bytes.checked_add(stream(
                            &mut streams,
                            tensor,
                            std::slice::from_ref(end),
                            false,
                        )?)?;
                    } else {
                        broadcast_bytes =
                            broadcast_bytes.checked_add(u64::from(dtype_bytes(dtype)))?;
                    }
                }
                return Some(());
            }
            if load_indices == coordinates.as_slice() {
                if let Some(width) = stream(&mut streams, tensor, &view.extents, false) {
                    bytes = bytes.checked_add(width)?;
                } else if local_scratch_store {
                    broadcast_bytes =
                        broadcast_bytes.checked_add(u64::from(dtype_bytes(dtype)))?;
                } else {
                    return None;
                }
                return Some(());
            }

            let load_rel =
                analyze_access(program, &domain, oracle, tensor, load_indices, AccessEffect::Read)?;
            let is_full_1to1 = load_rel
                .full_surjection_over(&domain, &all_axis_indices)
                .is_some()
                || (requested_events.is_some()
                    && load_rel.covered_axes_in_order().is_some()
                    && matches!(
                        load_rel.distinct_elements(&domain),
                        Ok(Some(d)) if Some(d) == requested_events
                    ));
            if is_full_1to1 {
                // Full-domain 1-to-1 load across active axes (e.g. `q[row, kv, g, c]`,
                // `gated[row, k / W, k % W]`, `hidden[row, col / H, col % H]`,
                // `projection[row, head * P + ch]` with `J >= G * U * P`, `mixed[row, head, ch]`).
                if let Some(width) = stream(&mut streams, tensor, &source.extents, false) {
                    bytes = bytes.checked_add(width)?;
                } else if let Some((_, width)) = check_dense_view(tensor, &source.extents, false) {
                    broadcast_bytes = broadcast_bytes.checked_add(width)?;
                    if let Some(d) = requested_events {
                        broadcast_first = broadcast_first.checked_add(width.checked_mul(d)?)?;
                    }
                } else {
                    return None;
                }
            } else if local_scratch_store
                && load_rel.coords.len() == 1
                && inner_1d_axis_idx.is_some_and(|ax_idx| {
                    matches!(
                        &load_rel.coords[0],
                        CoordRelation::Affine {
                            terms,
                            injective: true,
                            in_bounds: true,
                            ..
                        } if terms.len() == 1 && terms[0].axis_index == ax_idx
                    )
                })
            {
                // Strided/offset 1D scratch load in `rotate_head` (e.g. `in[first + 2*pair]`).
                if let Some(width) = stream(&mut streams, tensor, &source.extents, false) {
                    bytes = bytes.checked_add(width)?;
                } else if let Some((_, width)) = check_dense_view(tensor, &source.extents, false) {
                    broadcast_bytes = broadcast_bytes.checked_add(width)?;
                } else {
                    return None;
                }
            } else if load_rel.is_bounded_slice_over(&all_axis_indices) {
                // Proven in-bounds non-affine slice (e.g. `q[row, kv, g, w + (c % I)]`
                // in `attention_kv`).
                if let Some(width) = stream(&mut streams, tensor, &source.extents, false) {
                    bytes = bytes.checked_add(width)?;
                } else if let Some((_, width)) = check_dense_view(tensor, &source.extents, false) {
                    broadcast_bytes = broadcast_bytes.checked_add(width)?;
                } else {
                    return None;
                }
            } else if (has_ragged_seq || (guarded && !seq_indices.is_empty()))
                && is_dense_1epb(source)
            {
                // Guarded/ragged sequential map load from a dense 1-elem-per-block view
                // (`gated_delta`, `short_conv_rows`). Charge full element transfer with
                // zero cache credit under the guarded envelope.
                bytes = bytes.checked_add(u64::from(dtype_bytes(dtype)))?;
            } else if let Some((row, Some(sel_witness), suffix)) = load_rel.leading_indirect() {
                // Leading indirect gather with a complete trailing row.
                let sel_active = domain.scopes[sel_witness.scope_idx].active_axes;
                let sel_axes: Vec<usize> = (0..sel_active).collect();
                let sel_covered: HashSet<usize> = sel_witness
                    .access
                    .covered_axes_in_order()
                    .unwrap_or_default()
                    .into_iter()
                    .collect();
                let trailing_par: Vec<usize> = par_indices
                    .iter()
                    .copied()
                    .filter(|ax| !sel_covered.contains(ax))
                    .collect();
                if suffix.is_empty()
                    || !sel_witness.access.is_broadcast_over(&sel_axes)
                    || load_rel
                        .suffix_relation(1)
                        .full_surjection_over(&domain, &trailing_par)
                        .is_none()
                {
                    return None;
                }
                indirect_row_vals.insert(row);
                let width = stream(&mut streams, tensor, &source.extents, false)?;
                bytes = bytes.checked_add(width)?;
            } else if load_rel.is_broadcast_over(&all_axis_indices) {
                let distinct = match load_rel.distinct_elements(&domain) {
                    Ok(Some(d)) => d,
                    Ok(None) | Err(AccessUncertainty::SymbolicDomain | AccessUncertainty::Overflow) => {
                        return None;
                    }
                };
                let (_, width) = check_dense_view(tensor, &source.extents, false)?;
                streams.insert((source.storage, false));
                broadcast_bytes = broadcast_bytes.checked_add(width)?;
                broadcast_first = broadcast_first.checked_add(width.checked_mul(distinct)?)?;
            } else if local_scratch_store
                && load_rel.coords.len() == 2
                && matches!(
                    &load_rel.coords[0],
                    CoordRelation::Const {
                        value: 0,
                        singleton_extent: true,
                        ..
                    } | CoordRelation::Affine {
                        surjective: true,
                        ..
                    }
                )
                && matches!(&load_rel.coords[1], CoordRelation::Indirect { .. })
            {
                // `coordinates[row, comp]` indexed by `comp = rotary_components[pair]`
                // inside `rotate_head`: bounded small table (`[M, 4] i32`).
                let width = u64::from(dtype_bytes(dtype));
                let distinct = oracle
                    .eval_sym_u64(&source.extents[0])
                    .unwrap_or(1)
                    .saturating_mul(oracle.eval_sym_u64(&source.extents[1]).unwrap_or(1));
                broadcast_bytes = broadcast_bytes.checked_add(width)?;
                broadcast_first = broadcast_first.checked_add(width.checked_mul(distinct)?)?;
            } else {
                return None;
            }
            Some(())
        },
        |id| {
            if !external(id) && !prefix.iter().any(|(sid, stmt)| match stmt {
                Statement::Contract(spec) => spec.outputs.iter().any(|(v, _)| *v == id),
                Statement::Reduce { outputs, .. } => outputs.iter().any(|out| matches!(
                    out, seismic_loop_ir::compute::ReduceOutput::Scalar { dst, .. } if *dst == id
                )) && scheduled.iter().any(|s| s.stmt_id == *sid && matches!(
                    &s.kind, crate::planning::plan_graph::ScheduledOpKind::Reduce(_)
                )),
                _ => false,
            }) {
                parent_values.insert(id);
            }
            Some(())
        },
    )?;
    parent_values.extend(indirect_row_vals);
    let store = checked_store_work(services, prefix, value, view).ok_or(BODY)?;
    let element = element.checked_add(store).ok_or(OVERFLOW)?;
    let mut outer = ElementWork::default();
    let mut outer_bytes = 0u64;
    if !parent_values.is_empty() {
        let mut needed: ElementUses = parent_values.into_iter().map(|id| (id, 0)).collect();
        for scope_idx in (0..outer_scopes_len).rev() {
            if needed.is_empty() {
                break;
            }
            let frame = &domain.scopes[scope_idx];
            let rank = scope_par_counts[scope_idx];
            let frame_rows = prod_axes(&par_indices[..rank], seq_trips)?;
            if row_scope.is_none() && rank > 0 {
                row_scope = Some(frame_rows);
            }
            let outer_domain = domain.prefix_at(scope_idx);
            let outer_par: Vec<usize> = (0..outer_domain.axes.len())
                .filter(|&i| !matches!(outer_domain.axes[i].role, AxisRole::Sequential))
                .collect();
            let outer_all: Vec<usize> = (0..outer_domain.axes.len()).collect();
            let mut unresolved = ElementUses::new();
            let frame_work = checked_scope_work_with_ids(
                false,
                services,
                frame.stmts,
                needed,
                &mut |load_stmt_id, tensor, load_indices, dtype| {
                    let source = find_physical_view(program, tensor)?;
                    if source.decoded_dtype != dtype {
                        return None;
                    }
                    if scheduled.iter().any(|op| {
                        op.stmt_id == load_stmt_id
                            && matches!(
                                &op.kind,
                                crate::planning::plan_graph::ScheduledOpKind::IndexedAccess(a)
                                    if a.collision_law == IndexedAccessCollisionLaw::ReadOnlyGather
                            )
                    }) {
                        return Some(());
                    }
                    let outer_rel = analyze_access(
                        program,
                        &outer_domain,
                        oracle,
                        tensor,
                        load_indices,
                        AccessEffect::Read,
                    )?;
                    if !outer_par.is_empty()
                        && outer_rel
                            .full_surjection_over(&outer_domain, &outer_par)
                            .is_some()
                    {
                        if let Some((_, width)) = check_dense_view(tensor, &source.extents, false) {
                            streams.insert((source.storage, false));
                            outer_bytes = outer_bytes.checked_add(frame_rows.checked_mul(width)?)?;
                            Some(())
                        } else if has_ragged_seq || (guarded && !seq_indices.is_empty()) {
                            let width = u64::from(dtype_bytes(dtype));
                            outer_bytes = outer_bytes.checked_add(frame_rows.checked_mul(width)?)?;
                            Some(())
                        } else {
                            None
                        }
                    } else if outer_rel.is_broadcast_over(&outer_all) {
                        let Ok(Some(distinct)) = outer_rel.distinct_elements(&outer_domain) else {
                            return None;
                        };
                        if let Some((_, width)) = check_dense_view(tensor, &source.extents, false) {
                            streams.insert((source.storage, false));
                            outer_bytes = outer_bytes.checked_add(distinct.checked_mul(width)?)?;
                            Some(())
                        } else if has_ragged_seq || (guarded && !seq_indices.is_empty()) {
                            let width = u64::from(dtype_bytes(dtype));
                            outer_bytes = outer_bytes.checked_add(distinct.checked_mul(width)?)?;
                            Some(())
                        } else {
                            None
                        }
                    } else if has_ragged_seq || (guarded && !seq_indices.is_empty()) {
                        let width = u64::from(dtype_bytes(dtype));
                        outer_bytes = outer_bytes.checked_add(frame_rows.checked_mul(width)?)?;
                        Some(())
                    } else {
                        None
                    }
                },
                &mut |id| {
                    if !external(id) && !frame.stmts.iter().any(|(sid, stmt)| match stmt {
                        Statement::Contract(spec) => spec.outputs.iter().any(|(v, _)| *v == id),
                        Statement::Reduce { outputs, .. } => outputs.iter().any(|out| matches!(
                            out, seismic_loop_ir::compute::ReduceOutput::Scalar { dst, .. } if *dst == id
                        )) && scheduled.iter().any(|s| s.stmt_id == *sid && matches!(
                            &s.kind, crate::planning::plan_graph::ScheduledOpKind::Reduce(_)
                        )),
                        _ => false,
                    }) {
                        unresolved.insert(id, 0);
                    }
                    Some(())
                },
            )?;
            outer = outer.checked_add(frame_work).ok_or(OVERFLOW)?;
            needed = unresolved;
        }
        if !needed.is_empty() {
            return Err(BODY);
        }
    }
    for read in req.reads {
        if let MovementRead::Accumulator(dtype) = read {
            bytes = bytes.checked_add(u64::from(dtype_bytes(*dtype))).ok_or(OVERFLOW)?;
        }
    }
    let trips = sequential.map_or(if nested { 1 } else { seq_trips }, |(_, _, n)| n);
    let element = element.checked_mul(trips).ok_or(OVERFLOW)?;
    let bytes = bytes.checked_mul(trips).ok_or(OVERFLOW)?;
    let broadcast_bytes = broadcast_bytes.checked_mul(trips).ok_or(OVERFLOW)?;
    Ok(MovementWork {
        guarded,
        native_width_required: false,
        nested,
        active_prefix,
        delegated_extent,
        stream_bytes: bytes,
        broadcast_bytes,
        broadcast_first,
        outer_bytes,
        element,
        outer,
        rows: row_scope,
    })
}

/// The split inserts a scratch write per row and a matching read per
/// column. Price the two scopes from the actual generated statements.
fn checked_after_fold(
    program: &seismic_loop_ir::compute::Computation,
    scheduled: &[crate::planning::plan_graph::ScheduledOp],
    facts: &ValEquiv,
    op: &ScheduledMap,
    req: &MovementProviderRequest<'_>,
) -> Result<MovementWork, MissingServiceRates> {
    use crate::planning::plan_graph::ControlGuard;
    use seismic_loop_ir::compute::{IterationDomain, Statement as St, ReduceOutput};
    use std::collections::HashSet;
    const BODY: MissingServiceRates = MissingServiceRates::MOVEMENT_BODY;
    const OVERFLOW: MissingServiceRates = MissingServiceRates::DEMAND_OVERFLOW;
    let [ControlGuard::ParFor { stmt_id: original, .. }] = op.guards.as_slice() else { return Err(BODY) };
    let [target] = op.stmt_ids.as_slice() else { return Err(BODY) };
    let pos = program.body.stmts.iter().position(|(id, _)| id == original).ok_or(BODY)?;
    let St::ParFor { body: outer, axes: row, .. } = &program.body.stmts[pos].1 else { return Err(BODY) };
    let [IterationDomain::Range { axis, end, .. }] = row.as_slice() else { return Err(BODY) };
    let Some((id, St::ParFor { axes, domain, body })) = program.body.stmts.get(pos+1) else { return Err(BODY) };
    if axes.len() != 2 || &axes[..1] != row || !body.stmts.iter().any(|(id, _)| id == target)
        || body.stmts.iter().filter(|(_, s)| matches!(s, St::Store { .. })).count() != 1 {
        return Err(BODY);
    }
    let rows = facts.eval_sym_u64(end).ok_or(MissingServiceRates::SYMBOLIC_DOMAIN)?;
    let mut mapped = op.clone();
    mapped.guards = vec![ControlGuard::ParFor { stmt_id: *id, domain: *domain, axes: axes.clone() }];
    let services = if program.precision.is_exact() || program.exact_floors.whole_entry {
        ElementServices::ExactCpu
    } else { ElementServices::StandardCpu };
    let mut work = checked_map_work(services, facts, program, &mapped, scheduled, req, None)?;
    let mut needed = HashSet::new();
    for (_, stmt) in &outer.stmts {
        if let St::Store { tensor, indices, value, .. } = stmt {
            let PureExpr::Val(v) = value else { return Err(BODY) };
            let view = crate::planning::partition::find_physical_view(program, *tensor).ok_or(BODY)?;
            if indices.as_slice() != [PureExpr::Axis(*axis)] || !body.stmts.iter().any(|(_, st)|
                matches!(st, St::Load { tensor: t, indices: ix, .. } if t == tensor && ix == indices))
            { return Err(BODY); }
            needed.insert(*v);
            let n = rows.checked_mul(u64::from(dtype_bytes(view.decoded_dtype))).ok_or(OVERFLOW)?;
            work.outer_bytes = work.outer_bytes.checked_add(n).ok_or(OVERFLOW)?;
        }
    }
    work.outer = checked_scope_work(false, services, &outer.stmts,
        needed.into_iter().map(|id| (id, 0)).collect(),
        |_, _, _| None, |id| (program.params.iter().any(|p| matches!(p,
            seismic_loop_ir::RegionParam::Scalar(v, _) if *v == id)) ||
            outer.stmts.iter().any(|(_, s)| matches!(s, St::Reduce { outputs, .. }
                if outputs.iter().any(|o| matches!(o, ReduceOutput::Scalar { dst, .. } if *dst == id))))).then_some(()))?;
    work.rows = Some(rows);
    Ok(work)
}

fn propose_movement_frontier_common(
    grid_owner: MovementGrid<'_>,
    checked_work: Result<MovementWork, MissingServiceRates>,
    ctx: &ProviderPlanContext<'_>,
    device: &DeviceSpec,
    req: &MovementProviderRequest<'_>,
    exact_required: bool,
    collision_law: Option<IndexedAccessCollisionLaw>,
    op_tag: &'static str,
) -> Result<MovementFrontierResult, String> {
    device.validate().map_err(|e| e.to_string())?;
    let (primary_tensor, view) = req.primary_view;
    let extents = view.extents.as_slice();
    if extents.is_empty() {
        return Err(format!("{op_tag} '{}' requires at least one extent", req.origin));
    }

    let mut total_bound = Extent::exact_value(1);
    let mut est_total_elems: u64 = 1;
    let mut unresolved = checked_work.err().unwrap_or_default();
    let mut inner_static: Option<u64> = None;
    let mut outer_static: Option<u64> = Some(1);
    let mut axis_bounds: Vec<Extent> = Vec::with_capacity(extents.len());
    for (idx, ext) in extents.iter().enumerate() {
        let bound = Extent::from_sym_expr(ext, ctx.val_equiv);
        axis_bounds.push(bound);
        let st = bound.exact();
        total_bound = Extent::product([total_bound, bound]);
        let probe = req.contract_axes.cost_extent(ctx, ext, bound, None);
        if probe.priced().is_none() {
            unresolved |= MissingServiceRates::SYMBOLIC_DOMAIN;
        }
        if est_total_elems.checked_mul(probe.point()).is_none() {
            unresolved |= MissingServiceRates::DEMAND_OVERFLOW;
        }
        est_total_elems = est_total_elems.saturating_mul(probe.point());
        if idx + 1 == extents.len() {
            inner_static = st;
        } else {
            outer_static = match (outer_static, st) {
                (Some(a), Some(b)) => a.checked_mul(b),
                _ => None,
            };
        }
    }

    let elem_bytes = dtype_bytes(view.decoded_dtype);
    let fmt = repr_to_operand_format(view.repr)?;
    // Logical movement alone cannot authorize a physical tensor plane.
    let synth_ctx = primary_tensor.map(|tid| {
        (tid, synth_ctx_for_tensor_device_spec(device, tid, extents.len(), ctx.val_equiv))
    });
    let plane_recipes = synth_ctx.as_ref().map_or_else(Vec::new, |(_, context)| {
        synthesize_plane_access_recipes(
            &OperandFamilySpec::Contraction {
                format: fmt,
                static_n: outer_static,
                static_k: inner_static,
            },
            context,
        )
    });
    let movement_binds = |plans: &[SelectedPlanePlan], vector_align: u32, obligations: &mut Vec<ProofObligation>| {
        let mut binds = Vec::new();
        let Some((tensor, _)) = &synth_ctx else { return binds };
        let mut align_bytes = vector_align;
        for requirement in derive_bind_requirements_for_selected_plans(plans) {
            match requirement {
                BindRequirement::AlignedStride { plane_index: 0, align_bytes: width } => {
                    align_bytes = align_bytes.max(width);
                }
                other => push_unique_bind_req(&mut binds, *tensor, other),
            }
        }
        if align_bytes > 1 {
            push_unique_obligation(obligations, ProofObligation::AlignedOrigin {
                origin: req.origin.to_string(),
                tensor: *tensor,
                align_bytes,
            });
            // Only axes that actually advance an address have a physical
            // pitch. Rank-one views and singleton rows need origin proof alone.
            for (axis, bound) in axis_bounds[..extents.len() - 1].iter().enumerate() {
                if !matches!(bound.upper(), Some(0 | 1)) {
                    push_unique_obligation(obligations, ProofObligation::AlignedStride {
                        origin: req.origin.to_string(),
                        tensor: *tensor,
                        axis,
                        align_bytes,
                    });
                }
            }
        }
        binds
    };

    let mut base_obligations: Vec<ProofObligation> = Vec::new();
    // Emit ProofObligation::NoAlias for every distinct (input, output) storage pair
    // not already proven non-aliasing in `ValEquiv` (e.g. internal `TensorRole::Scratch`).
    for &out_s in req.output_storages {
        for &read in req.reads {
            let MovementRead::Tensor(in_s, _) = read else { continue };
            if out_s != in_s && !ctx.val_equiv.proven_no_alias(out_s, in_s) {
                push_unique_obligation(
                    &mut base_obligations,
                    ProofObligation::NoAlias {
                        origin: req.origin.to_string(),
                        a: out_s,
                        b: in_s,
                    },
                );
            }
        }
    }

    let known_intervals = make_known_intervals_fn(ctx.val_equiv);
    let sg = device.capabilities().subgroup.fixed_width_or_scalar();
    let max_threads_per_cta = linear_thread_capacity(device);
    let avail_smem = crate::physics::device_avail_smem_per_cta(device);
    let max_grid = device.limits().max_grid_dim;
    let is_exact = ctx.exact_precision || exact_required;
    // Each CPU worker receives an independent SIMD packet. Native packet
    // width controls the block only, never collective subgroup permission.
    let block_threads = match device.cpu_simd_lanes() {
        Some(lanes) => lanes.min(max_threads_per_cta),
        None if sg > 1 => sg * whole_subgroups_per_cta(device, sg).min(4),
        None => max_threads_per_cta,
    };
    if block_threads == 0 {
        return Err("movement target cannot launch a full subgroup".into());
    }
    let parallel = block_threads > 1 && (sg > 1 || device.cpu_simd_lanes().is_some());

    // For a structural quote retain the declared streams as diagnostics.
    // A reduction reads its destination before writing the combined value.
    let work = checked_work.unwrap_or_else(|_| {
        let mut bytes = 0u64;
        for read in req.reads {
            let (MovementRead::Tensor(_, ty) | MovementRead::Accumulator(ty)) = read;
            bytes = bytes.saturating_add(u64::from(dtype_bytes(*ty)));
        }
        for _ in req.output_storages {
            bytes = bytes.saturating_add(u64::from(elem_bytes));
            if matches!(collision_law, Some(IndexedAccessCollisionLaw::ScatterReduce { .. })) {
                bytes = bytes.saturating_add(u64::from(elem_bytes));
            }
        }
        MovementWork { stream_bytes: bytes, ..Default::default() }
    });
    // Count one pass over each projected source. Further requests
    // have no cache residency guarantee.
    if work.guarded {
        unresolved |= MissingServiceRates::GUARDED_WORK;
    }
    let active_elems = match (work.nested, work.rows, work.delegated_extent) {
        (true, Some(rows), Some(cols)) => rows.checked_mul(cols)
            .ok_or_else(|| format!("{op_tag} nested movement count overflow"))?,
        // The scratch view covers just one row. External outputs retain
        // the complete allocation even for a partially taken branch.
        (true, Some(rows), None) => rows.checked_mul(inner_static.expect("proved nested width"))
            .ok_or_else(|| format!("{op_tag} nested movement count overflow"))?,
        _ => work.active(est_total_elems),
    };
    let first = if active_elems == 0 { 0 } else { work.broadcast_first };
    let global = active_elems.checked_mul(work.stream_bytes)
        .and_then(|n| n.checked_add(first))
        .and_then(|n| n.checked_add(work.outer_bytes));
    let repeats = active_elems.checked_mul(work.broadcast_bytes).and_then(|n| n.checked_sub(first));
    let ops = work.element.checked_mul(active_elems).and_then(|w| w.checked_add(work.outer.checked_mul(work.rows.unwrap_or(1))?));
    if global.is_none() || repeats.is_none() || ops.is_none() {
        unresolved |= MissingServiceRates::DEMAND_OVERFLOW;
    }
    let total_global_bytes = global.unwrap_or(u64::MAX);
    let repeated_read_bytes = repeats.unwrap_or(u64::MAX);
    let total_flops = ops.map_or(u64::MAX, |w| w.flops) as f64;
    let arithmetic = ops.unwrap_or_default().arithmetic;
    let mut gpu_fma = crate::planner::GpuFma::default();
    if device.cpu_simd_lanes().is_none() && sg == device.gpu_fma_width() {
        if let Some(issue) = work.gpu_fma(active_elems, sg) {
            gpu_fma = issue;
        } else {
            unresolved |= MissingServiceRates::DEMAND_OVERFLOW;
        }
    }

    // A row fold and its scalar dependents run once per participant.
    // A flat map tiles its innermost independent axis.
    let slot = if work.rows.is_some() { 0 } else { extents.len() - 1 };
    // Diagnostic streams have no proven correspondence between the
    // physical view and the launch axes. Only a checked movement can
    // request an independent lane per element of that view.
    let packet_shape = checked_work.ok().and_then(|work| match work.rows {
        Some(rows) if rows != 0 => Some((rows, est_total_elems / rows)),
        Some(_) => Some((0, 0)),
        None => work.packet_extent(axis_bounds[slot]).zip(outer_static),
    });
    if arithmetic.requires_scalar_scope() && !work.nested && packet_shape.is_none() {
        unresolved |= MissingServiceRates::SYMBOLIC_DOMAIN;
    }
    let priced = unresolved.is_empty();
    if !priced && std::env::var_os("SEISMIC_TRACE_PROOF").is_some() {
        eprintln!("unpriced {op_tag} {} output={primary_tensor:?} extents={extents:?} bounds={axis_bounds:?} missing={unresolved:?}", req.origin);
    }
    let packets = |width| {
        // SIMT charges actual live elements. Only CPU workers execute
        // the independently masked SIMD packets below.
        if !crate::planning::device_is_cpu(device) { return arithmetic; }
        if work.nested {
            let repeats = work.rows.unwrap_or(1);
            let columns = work.delegated_extent
                .unwrap_or_else(|| active_elems.checked_div(repeats).unwrap_or(0));
            if work.element.arithmetic.requires_scalar_scope() {
                return work.element.arithmetic.repeated(repeats).delegated(width, columns);
            }
            if work.outer.arithmetic.requires_scalar_scope() {
                return work.outer.arithmetic.repeated(repeats).delegated(width, 1);
            }
            return crate::planner::ArithmeticDemand::default();
        }
        let Some((extent, outer)) = packet_shape else { return arithmetic };
        work.element.arithmetic.packetize(width, extent, outer, slot)
            .combine(work.outer.arithmetic.packetize(width, extent, 1, slot))
    };

    let mut rejected_reasons: Vec<String> = Vec::new();
    let mut solved_bundles: Vec<MovementSolvedBundle> = Vec::new();

    // Candidate A: Vectorized / thread-strided multi-thread CTA (4 elems/thread).
    // A secondary movement has no independent thread loop in lowering.
    // Its scalar per-element work runs on the enclosing launch's lanes,
    // including that launch's tail. A standalone vector width would add
    // unsupported alignment promises and register charges. Keep alternatives
    // that actually change shared storage or a selected operand plane.
    let distinct_mapping = matches!(grid_owner, MovementGrid::Owned)
        || req.staging_tile_elems.is_some()
        || plane_recipes.iter().any(|recipe| {
            let direct = StagingMode::DirectLaneRegister;
            recipe.vector_candidates.first().is_some_and(|c| c.staging != direct)
                && recipe.vector_candidates.iter().any(|c| c.staging == direct)
        });
    let allow_vectorized = distinct_mapping && !is_exact
        && !matches!(total_bound.upper(), Some(0 | 1))
        && !matches!(
            collision_law,
            Some(IndexedAccessCollisionLaw::UncheckedScatterOverwrite)
        );
    if allow_vectorized {
        let elems_per_thread: u32 = if parallel { 4 } else { 64 };
        let (grid, grid_strided) = legalize_thread_strided_grid(
            total_bound,
            est_total_elems,
            block_threads,
            elems_per_thread,
            max_grid,
        );

        let local_temps = if let Some(stage_elems) = req.staging_tile_elems {
            vec![LocalTempRequest {
                id: format!("{op_tag}_cta_stage"),
                owner_origin: req.origin.to_string(),
                scope: ValueReplicationScope::Cta,
                elem_bytes,
                extents: vec![SymExpr::Const(i64::from(stage_elems.max(1)))],
                align_bytes: 16,
                live_interval: (0, 1),
                participant: ParticipantKind::CrossLaneCollective,
                phase_deps: vec![],
            }]
        } else {
            vec![LocalTempRequest {
                id: format!("{op_tag}_vec_reg"),
                owner_origin: req.origin.to_string(),
                scope: ValueReplicationScope::Lane,
                elem_bytes,
                extents: vec![SymExpr::Const(i64::from(elems_per_thread))],
                align_bytes: elem_bytes.min(16).next_power_of_two(),
                live_interval: (0, 1),
                participant: ParticipantKind::LaneSsa,
                phase_deps: vec![],
            }]
        };

        match solve_launch_local_layout(
            &local_temps,
            avail_smem,
            &known_intervals,
        ) {
            Ok(LocalLayoutSolveResult {
                layout,
                derived_fences,
                proof_obligations: layout_obs,
            }) => {
                let selected_planes: Vec<SelectedPlanePlan> = plane_recipes
                    .iter()
                    .filter_map(|r| {
                        r.select_plan(Some(StagingMode::DirectLaneRegister))
                            .or_else(|| r.select_plan(None))
                    })
                    .collect();
                let mut obligations = base_obligations.clone();
                for ob in layout_obs {
                    push_unique_obligation(&mut obligations, ob);
                }
                let vec_align = (elem_bytes.saturating_mul(elems_per_thread))
                    .min(16)
                    .next_power_of_two();
                let bind_requirements = movement_binds(&selected_planes, vec_align, &mut obligations);

                let variant_id = format!("{op_tag}_thread_strided_vec{elems_per_thread}");
                let physical_spec = PhysicalCandidateSpec {
                    id: variant_id.clone(),
                    block_threads,
                    subgroup_width: sg,
                    estimated_grid: grid.map(u64::from),
                    smem_bytes: layout.total_smem_bytes,
                    regs_per_thread: lane_words(elems_per_thread, elem_bytes),
                    union_tax_extra_regs: 0,
                    compute: crate::planner::ComputeDemand::vector_fp32(total_flops),
                    link_us: 0.0,
                    global_bytes: total_global_bytes,
                    l2_bytes: 0,
                    repeated_read_bytes,
                    instruction_demand: InstructionDemand { gpu_fma, arithmetic: packets(block_threads), unresolved, ..Default::default() },
                    workgroup_traffic: None,
                    dynamic_barriers_per_cta: EventDemand::Exact(derived_fences.len() as u64),
                    launch_count: 1,
                };

                let payload = match collision_law {
                    Some(law) => TypedOpExecutionPayload::ContractMap(
                        ContractMapPayload::IndexedAccess {
                            collision_law: law,
                            vectorized: true,
                            elems_per_thread,
                            block_threads,
                            grid_strided,
                        },
                    ),
                    None => TypedOpExecutionPayload::ContractMap(ContractMapPayload::Map {
                        vectorized: true,
                        elems_per_thread,
                        block_threads,
                        grid_strided,
                    }),
                };
                solved_bundles.push(MovementSolvedBundle {
                    alternative: ExecutableAlternative {
                        payload,
                        diagnostic_label: op_tag,
                        phases: vec![ExecutionPhaseSpec::single_launch(0, "movement_vec_exec")],
                        selected_planes,
                        local_temps,
                        eligibility: CandidateEligibility {
                            min_extent: 1,
                            max_extent: None,
                            divisibility: 1,
                        },
                        proof_obligations: obligations,
                        bind_requirements,
                        physical_spec,
                    },
                    local_layout: layout,
                    derived_fences,
                    preserves_exact_order: false,
                    output_align_bytes: (elem_bytes.saturating_mul(elems_per_thread)).min(16),
                });
            }
            Err(err) => {
                rejected_reasons.push(format!("{op_tag} vectorized layout rejected: {err}"));
            }
        }
    } else if is_exact {
        rejected_reasons.push(format!(
            "{op_tag} vectorized candidate rejected: exact precision / exact floor active"
        ));
    }

    // Candidate B: Scalar thread-strided multi-thread CTA (ALWAYS legal generic fallback;
    // still multi-thread on GPU — NEVER 1-element CTAs!).
    let scalar = (crate::planning::device_is_cpu(device) && block_threads > 1
        && !work.native_width_required && arithmetic.requires_scalar_scope()).then_some(1);
    for block_threads in std::iter::once(block_threads).chain(scalar) {
        let elems_per_thread: u32 = if parallel { 1 } else { 32 };
        let (grid, grid_strided) = legalize_thread_strided_grid(
            total_bound,
            est_total_elems,
            block_threads,
            elems_per_thread,
            max_grid,
        );

        let local_temps = vec![LocalTempRequest {
            id: format!("{op_tag}_scalar_reg"),
            owner_origin: req.origin.to_string(),
            scope: ValueReplicationScope::Lane,
            elem_bytes,
            extents: vec![SymExpr::Const(1)],
            align_bytes: elem_bytes.min(16).next_power_of_two(),
            live_interval: (0, 1),
            participant: ParticipantKind::LaneSsa,
            phase_deps: vec![],
        }];

        let LocalLayoutSolveResult {
            layout,
            derived_fences,
            proof_obligations: layout_obs,
        } = solve_launch_local_layout(
            &local_temps,
            avail_smem,
            &known_intervals,
        )?;

        let selected_planes: Vec<SelectedPlanePlan> = plane_recipes
            .iter()
            .filter_map(|recipe| match recipe.codec {
                seismic_operand::recipe::PlaneCodecKind::Dense(_) =>
                    recipe.select_plan_up_to(Some(StagingMode::DirectLaneRegister), elem_bytes),
                _ => recipe.select_plan(None),
            })
            .collect();
        let mut obligations = base_obligations.clone();
        let bind_requirements = movement_binds(&selected_planes, 1, &mut obligations);
        for ob in layout_obs {
            push_unique_obligation(&mut obligations, ob);
        }

        let variant_id = if scalar == Some(block_threads) {
            format!("{op_tag}_single_lane")
        } else {
            format!("{op_tag}_thread_strided_scalar")
        };
        let physical_spec = PhysicalCandidateSpec {
            id: variant_id.clone(),
            block_threads,
            subgroup_width: sg,
            estimated_grid: grid.map(u64::from),
            smem_bytes: layout.total_smem_bytes,
            regs_per_thread: lane_words(1, elem_bytes),
            union_tax_extra_regs: 0,
            compute: crate::planner::ComputeDemand::vector_fp32(total_flops),
            link_us: 0.0,
            global_bytes: total_global_bytes,
            l2_bytes: 0,
            repeated_read_bytes,
            instruction_demand: InstructionDemand { gpu_fma, arithmetic: packets(block_threads), unresolved, ..Default::default() },
            workgroup_traffic: None,
            dynamic_barriers_per_cta: EventDemand::Exact(derived_fences.len() as u64),
            launch_count: 1,
        };

        let payload = match collision_law {
            Some(law) => TypedOpExecutionPayload::ContractMap(ContractMapPayload::IndexedAccess {
                collision_law: law,
                vectorized: false,
                elems_per_thread,
                block_threads,
                grid_strided,
            }),
            None => TypedOpExecutionPayload::ContractMap(ContractMapPayload::Map {
                vectorized: false,
                elems_per_thread,
                block_threads,
                grid_strided,
            }),
        };
        solved_bundles.push(MovementSolvedBundle {
            alternative: ExecutableAlternative {
                payload,
                diagnostic_label: op_tag,
                phases: vec![ExecutionPhaseSpec::single_launch(0, "movement_scalar_exec")],
                selected_planes,
                local_temps,
                eligibility: CandidateEligibility::generic(),
                proof_obligations: obligations,
                bind_requirements,
                physical_spec,
            },
            local_layout: layout,
            derived_fences,
            preserves_exact_order: is_exact,
            output_align_bytes: elem_bytes.min(16).next_power_of_two(),
        });
    }

    let mut frontier_candidates: Vec<FrontierAlternative> = Vec::with_capacity(solved_bundles.len());
    for bundle in solved_bundles {
        match local_price(&bundle.alternative, device, priced) {
            Ok(local_cost_ns) => {
                let continuation = ContinuationSignature::global_row_major(
                    Some(view.repr),
                    bundle.output_align_bytes,
                    &bundle.alternative.eligibility,
                );
                let effects = EffectBarrierContract::from_fences(
                    &bundle.derived_fences,
                    bundle.preserves_exact_order,
                    false,
                );
                frontier_candidates.push(FrontierAlternative::new(
                    bundle.alternative,
                    bundle.local_layout,
                    bundle.derived_fences,
                    continuation,
                    effects,
                    local_cost_ns,
                ));
            }
            Err(err) => {
                rejected_reasons.push(format!(
                    "{}: hardware rejected: {err}",
                    bundle.alternative.physical_spec.id
                ));
            }
        }
    }

    // Every movement alternative is present. Unknown demand belongs
    // to that launch, not to an omitted part of the provider search.
    let frontier = FeasibleFrontier::from_candidates(frontier_candidates, rejected_reasons)?;

    Ok(MovementFrontierResult {
        frontier,
        plane_recipes,
    })
}

/// DeviceSpec-native vertical provider for `ScheduledOpKind::Map`.
pub fn propose_map_frontier_for_device_spec(
    ctx: &ProviderPlanContext<'_>,
    device: &DeviceSpec,
    op: &ScheduledMap,
    req: &MovementProviderRequest<'_>,
) -> Result<MovementFrontierResult, String> {
    propose_map_with_grid(ctx, device, op, req, MovementGrid::Owned)
}

/// Family-native vertical provider for `ScheduledOpKind::Map`, returning all
/// legal map candidates as [`crate::planning::family::RealizationFamily::Singleton`].
pub fn propose_map_families_for_device_spec(
    ctx: &ProviderPlanContext<'_>,
    device: &DeviceSpec,
    op: &ScheduledMap,
    req: &MovementProviderRequest<'_>,
    origin: seismic_loop_ir::compute::SourceOrigin,
) -> Result<MovementFamiliesResult, String> {
    let res = propose_map_frontier_for_device_spec(ctx, device, op, req)?;
    Ok(MovementFamiliesResult {
        frontier: FamilyFrontier::from_feasible_frontier(origin, res.frontier),
        plane_recipes: res.plane_recipes,
    })
}

pub(crate) fn propose_map_with_grid(
    ctx: &ProviderPlanContext<'_>,
    device: &DeviceSpec,
    op: &ScheduledMap,
    req: &MovementProviderRequest<'_>,
    grid: MovementGrid<'_>,
) -> Result<MovementFrontierResult, String> {
    propose_map_with_grid_and_visits(ctx, device, op, req, grid, None)
}

fn movement_services(
    ctx: &ProviderPlanContext<'_>,
    device: &DeviceSpec,
    exact_required: bool,
) -> (ElementServices, bool) {
    let exact_cpu =
        crate::planning::device_is_cpu(device) && (ctx.exact_precision || exact_required);
    let services = if !crate::planning::device_is_cpu(device) {
        let narrow = GpuNarrowCvtSupport::for_device(device);
        if ctx.exact_precision {
            ElementServices::ExactGpu {
                native_fma: native_gpu_fma(device, true),
                narrow,
            }
        } else {
            ElementServices::StandardGpu { narrow }
        }
    } else if exact_cpu {
        ElementServices::ExactCpu
    } else {
        ElementServices::StandardCpu
    };
    (services, exact_cpu)
}

pub(crate) fn propose_map_with_grid_and_visits(
    ctx: &ProviderPlanContext<'_>,
    device: &DeviceSpec,
    op: &ScheduledMap,
    req: &MovementProviderRequest<'_>,
    grid: MovementGrid<'_>,
    scan_visits: Option<&seismic_measure::pricing::RecurrentScanVisits>,
) -> Result<MovementFrontierResult, String> {
    let oracle = ServingFactOracle {
        ctx,
        contract_axes: req.contract_axes,
    };
    let checked = match grid {
        MovementGrid::Inherited(program, scheduled) => {
            let (services, exact_cpu) = movement_services(ctx, device, op.exact_required);
            guarded_rows::checked(services, program, &oracle, op, scheduled)
                .map(Ok)
                .unwrap_or_else(|| {
                    checked_map_work(services, &oracle, program, op, scheduled, req, scan_visits)
                        .or_else(|reason| {
                            if exact_cpu {
                                rotation::checked(program, ctx.val_equiv, op).ok_or(reason)
                            } else {
                                Err(reason)
                            }
                        })
                })
        }
        MovementGrid::AfterFold(program, scheduled) =>
            checked_after_fold(program, scheduled, ctx.val_equiv, op, req),
        MovementGrid::Owned => Err(MissingServiceRates::MOVEMENT_BODY),
    };
    propose_movement_frontier_common(grid, checked, ctx, device, req, op.exact_required, None, "map")
}

/// DeviceSpec-native vertical provider for `ScheduledOpKind::IndexedAccess`.
pub fn propose_indexed_access_frontier_for_device_spec(
    ctx: &ProviderPlanContext<'_>,
    device: &DeviceSpec,
    op: &ScheduledIndexedAccess,
    req: &MovementProviderRequest<'_>,
) -> Result<MovementFrontierResult, String> {
    propose_indexed_access_with_grid(ctx, device, op, req, MovementGrid::Owned)
}

/// Family-native vertical provider for `ScheduledOpKind::IndexedAccess`,
/// returning all legal gather/scatter candidates as
/// [`crate::planning::family::RealizationFamily::Singleton`].
pub fn propose_indexed_access_families_for_device_spec(
    ctx: &ProviderPlanContext<'_>,
    device: &DeviceSpec,
    op: &ScheduledIndexedAccess,
    req: &MovementProviderRequest<'_>,
    origin: seismic_loop_ir::compute::SourceOrigin,
) -> Result<MovementFamiliesResult, String> {
    let res = propose_indexed_access_frontier_for_device_spec(ctx, device, op, req)?;
    Ok(MovementFamiliesResult {
        frontier: FamilyFrontier::from_feasible_frontier(origin, res.frontier),
        plane_recipes: res.plane_recipes,
    })
}

pub(crate) fn propose_indexed_access_with_grid(
    ctx: &ProviderPlanContext<'_>,
    device: &DeviceSpec,
    op: &ScheduledIndexedAccess,
    req: &MovementProviderRequest<'_>,
    grid: MovementGrid<'_>,
) -> Result<MovementFrontierResult, String> {
    propose_indexed_access_with_grid_and_visits(ctx, device, op, req, grid, None)
}

pub(crate) fn propose_indexed_access_with_grid_and_visits(
    ctx: &ProviderPlanContext<'_>,
    device: &DeviceSpec,
    op: &ScheduledIndexedAccess,
    req: &MovementProviderRequest<'_>,
    grid: MovementGrid<'_>,
    scan_visits: Option<&seismic_measure::pricing::RecurrentScanVisits>,
) -> Result<MovementFrontierResult, String> {
    let tag = match op.collision_law {
        IndexedAccessCollisionLaw::ReadOnlyGather => "indexed_gather",
        IndexedAccessCollisionLaw::UncheckedScatterOverwrite => "indexed_scatter_overwrite",
        IndexedAccessCollisionLaw::ScatterReduce {
            index_certified_unique: true,
            ..
        } => "indexed_scatter_reduce_unique",
        IndexedAccessCollisionLaw::ScatterReduce {
            index_certified_unique: false,
            ..
        } => "indexed_scatter_reduce_atomic",
    };
    let oracle = ServingFactOracle {
        ctx,
        contract_axes: req.contract_axes,
    };
    let checked = match grid {
        MovementGrid::Inherited(program, scheduled) => match op.collision_law {
            IndexedAccessCollisionLaw::ReadOnlyGather if !op.is_scatter => {
                checked_row_gather(&oracle, program, scheduled, op, req.primary_view.0, scan_visits)
            }
            IndexedAccessCollisionLaw::UncheckedScatterOverwrite if op.is_scatter => {
                let (services, _) = movement_services(ctx, device, op.exact_required);
                let mapped = ScheduledMap {
                    origin: op.origin,
                    domain: op.domain,
                    memory_effect: op.memory_effect,
                    exact_required: op.exact_required,
                    region: op.region,
                    stmt_ids: op.stmt_ids.clone(),
                    input_tensors: op.input_tensors.clone(),
                    output_tensors: op.output_tensors.clone(),
                    guards: op.guards.clone(),
                };
                checked_map_work(services, &oracle, program, &mapped, scheduled, req, scan_visits)
            }
            _ => Err(MissingServiceRates::MOVEMENT_ACCESS),
        },
        MovementGrid::Owned | MovementGrid::AfterFold(..) => Err(MissingServiceRates::MOVEMENT_ACCESS),
    };
    propose_movement_frontier_common(
        grid,
        checked,
        ctx,
        device,
        req,
        op.exact_required,
        Some(op.collision_law),
        tag,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_loop_ir::compute::{ContractAxis, ContractOperand, ContractSpec};
    use seismic_loop_ir::{AxisId, SymExpr, TensorId, ValId, WorkDomainId};
    use seismic_operand::recipe::{
        MatrixAddressMapping, MatrixAtomSpec, MatrixLayoutTransparency,
        MatrixOperandLoaderConstraint, MatrixScaleSupport, StorageCapabilities, SubgroupContract,
        SubgroupOps,
    };
    use seismic_operand::{
        DeviceCapabilities, HardExecutionLimits, OnChipHierarchySpec, PhysicalIdentity,
        PlaneDialect,
    };

    #[test]
    fn cpu_packed_k_window_tracks_pitch_and_q8_admission() {
        use crate::test_devices::{build_device_spec, TestDeviceParams};
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_loop_ir::{compute::lift::ComputationBuilder, PureBinaryOp, RegionValue, StorageAccess, TensorRole};
        use seismic_operand::recipe::{PackedDotSignMode, PackedDotSpec};

        let (id, mut capabilities, mut limits, dialect, hierarchy) =
            build_device_spec(TestDeviceParams {
                dialect_floor: DialectVersionFloor::CpuIsa {
                    simd_lanes: 8, arch: seismic_operand::CpuArchKind::Aarch64,
                },
                subgroup_sizes: [1, 1],
                ..Default::default()
            }).into_parts();
        limits.residency = seismic_operand::ResidencyLimits::Cpu;
        capabilities.packed_dots.push(PackedDotSpec {
            lanes_per_acc: 4, input_bits: 8, intermediate_bits: 32, acc_bits: 32,
            saturates_intermediate: false, saturates_acc: false,
            packed_4x8_input: true, hardware_accelerated: true,
            sign_modes: vec![PackedDotSignMode::SignedSigned],
        });
        let cpu = DeviceSpec::try_new(id, capabilities, limits, dialect, hierarchy).unwrap();
        let mut builder = ComputationBuilder::new();
        let dense = seismic_lang::registry::dense(DType::F32);
        let weight = OperandFormat::from_registry_name("q8g32s@rows8").unwrap().repr();
        let input = builder.add_physical_param(dense, vec![SymExpr::Const(1), SymExpr::Const(255)],
            StorageAccess::DeviceRead, TensorRole::Input);
        let w = builder.add_physical_param(weight, vec![SymExpr::Const(17), SymExpr::Const(768)],
            StorageAccess::DeviceRead, TensorRole::Input);
        let block = builder.add_scalar_param(DType::U32);
        let body = builder.new_block(WorkDomainId(0));
        let program = builder.build(body, RegionValue::Tuple(vec![]));
        let axis = |i, n| ContractAxis { axis: AxisId(i), extent: SymExpr::Const(n) };
        let operand = |tensor, use_repr, access_map| ContractOperand {
            tensor, use_repr, access_map, input_transform: None, exact_floor: false, aux_planes: vec![],
        };
        let binary = |op, a, b| PureExpr::Binary {
            op, lhs: Box::new(a), rhs: Box::new(b), dtype: DType::U32,
        };
        let k = PureExpr::Axis(AxisId(2));
        let base = binary(PureBinaryOp::Mul, PureExpr::Cast {
            arg: Box::new(PureExpr::Val(block)), from: DType::U32, to: DType::U32,
        }, PureExpr::Const(ReferenceScalar::U32(256)));
        let unsigned_k = PureExpr::Cast {
            arg: Box::new(k.clone()), from: DType::I32, to: DType::U32,
        };
        let spec = ContractSpec {
            domain: WorkDomainId(0), batch_axes: vec![],
            m_axes: vec![axis(0, 1)], n_axes: vec![axis(1, 17)], k_axes: vec![axis(2, 255)],
            lhs: operand(input, dense, vec![PureExpr::Axis(AxisId(0)), k.clone()]),
            rhs: operand(w, weight, vec![PureExpr::Axis(AxisId(1)), binary(PureBinaryOp::Add, base.clone(), unsigned_k)]),
            accum_dtype: DType::F32, outputs: vec![(ValId(7), DType::F32)], epilogue: None,
            precision_target: None, exact_floor: false,
        };
        let facts = ValEquiv::default();
        let ctx = ProviderPlanContext {
            device: &cpu, val_equiv: &facts, is_prefill: false, exact_precision: false,
        };
        for (precision, expect_q8) in [
            (PrecisionContract::relative_rms(0.01).unwrap(), true),
            (PrecisionContract::Exact, false),
            (PrecisionContract::relative_rms(0.0001).unwrap(), false),
        ] {
            let req = ContractProviderRequest {
                guards: &[], contract_axes: &Default::default(), origin: "window", spec: &spec,
                admit_quantized_act_i8: false, precision: &precision,
                exact_floors: &program.exact_floors, provenance: &program.provenance,
                range_proof: NarrowingRangeProof::default(), lhs_storage: Some(StorageId(0)),
                rhs_storage: Some(StorageId(1)), output: None,
            };
            let f = propose_contract_with_views(&ctx, &cpu, None, &req, Some(&program), None).unwrap().frontier;
            let mut layouts = Vec::new();
            for entry in f.entries() {
                let TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractMultiRowWarp {
                    realization: r, ..
                }) = &entry.alternative.payload else { continue };
                assert_eq!(r.contract_map.logical_k, SymExpr::Const(255));
                assert_eq!(r.contract_map.b_physical_k, Some(SymExpr::Extent { tensor: w, axis: 1 }));
                assert_eq!(r.contract_map.origins.as_ref().unwrap().b_k.as_ref(), Some(&base));
                assert_eq!(entry.alternative.physical_spec.estimated_grid, [3, 1, 1]);
                assert_eq!(entry.alternative.physical_spec.subgroup_width, 1);
                assert_eq!(r.mrw_mapping.subgroup_size, 8);
                assert!(entry.alternative.proof_obligations.contains(&ProofObligation::ExtentAtMost {
                    origin: "window".into(), expr: SymExpr::Param(block), max_cap: 2,
                }));
                layouts.push(r.mrw_mapping.row_layout);
            }
            assert!(layouts.contains(&WarpRowLayout::LanePerRow), "{layouts:?}");
            assert_eq!(layouts.contains(&WarpRowLayout::LanePerRowQ8), expect_q8);
        }
        assert!(cpu_window(&base, &program.params, 254, 255, "window").is_none());
        assert!(cpu_window(&base, &[], 768, 255, "window").is_none());
        let off = binary(PureBinaryOp::Mul, PureExpr::Val(block), PureExpr::Const(ReferenceScalar::U32(1)));
        assert!(cpu_window(&off, &program.params, 768, 255, "window").is_none());
    }

    #[test]
    fn phase2b_cpu_packed_panel_admits_bf16_f16_epilogues_and_batched_g() {
        use crate::test_devices::{build_device_spec, TestDeviceParams};
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_loop_ir::{
            compute::{
                lift::ComputationBuilder, ComputationBlock, ContractEpilogue, Statement,
            },
            ControlScopeId, PureBinaryOp, RegionValue, StmtId, StorageAccess, TensorRole,
        };
        use seismic_operand::recipe::{PackedDotSignMode, PackedDotSpec};

        let (id, mut capabilities, mut limits, dialect, hierarchy) =
            build_device_spec(TestDeviceParams {
                dialect_floor: DialectVersionFloor::CpuIsa {
                    simd_lanes: 8,
                    arch: seismic_operand::CpuArchKind::Aarch64,
                },
                subgroup_sizes: [1, 1],
                ..Default::default()
            })
            .into_parts();
        limits.residency = seismic_operand::ResidencyLimits::Cpu;
        capabilities.packed_dots.push(PackedDotSpec {
            lanes_per_acc: 4,
            input_bits: 8,
            intermediate_bits: 32,
            acc_bits: 32,
            saturates_intermediate: false,
            saturates_acc: false,
            packed_4x8_input: true,
            hardware_accelerated: true,
            sign_modes: vec![PackedDotSignMode::SignedSigned],
        });
        let cpu = DeviceSpec::try_new(id, capabilities, limits, dialect, hierarchy).unwrap();
        let weight = OperandFormat::from_registry_name("q8g32s@rows8").unwrap().repr();
        let out_repr = seismic_lang::registry::dense(DType::F32);
        let precision = PrecisionContract::default_fidelity_margin();
        let facts = ValEquiv::default();
        let ctx = ProviderPlanContext {
            device: &cpu,
            val_equiv: &facts,
            is_prefill: false,
            exact_precision: false,
        };

        // Test BF16 and F16 LHS + batched G=2 + non-direct pointwise epilogue (y = acc * 2.0).
        for (lhs_dt, expected_op) in [
            (DType::BF16, seismic_operand::CpuScalarOp::Bf16ToF32),
            (DType::F16, seismic_operand::CpuScalarOp::F16ToF32),
        ] {
            let lhs_repr = seismic_lang::registry::dense(lhs_dt);
            let mut builder = ComputationBuilder::new();
            let input = builder.add_physical_param(
                lhs_repr,
                vec![SymExpr::Const(2), SymExpr::Const(1), SymExpr::Const(128)],
                StorageAccess::DeviceRead,
                TensorRole::Input,
            );
            let w = builder.add_physical_param(
                weight,
                vec![SymExpr::Const(2), SymExpr::Const(16), SymExpr::Const(128)],
                StorageAccess::DeviceRead,
                TensorRole::Input,
            );
            let out = builder.add_physical_param(
                out_repr,
                vec![SymExpr::Const(2), SymExpr::Const(1), SymExpr::Const(16)],
                StorageAccess::DeviceReadWrite,
                TensorRole::Output,
            );
            let body = builder.new_block(WorkDomainId(0));
            let program = builder.build(body, RegionValue::Tuple(vec![]));
            let epilogue = ContractEpilogue {
                accum_val: ValId(7),
                body: ComputationBlock {
                    scope: ControlScopeId(1),
                    domain: WorkDomainId(1),
                    params: vec![],
                    stmts: vec![
                        (
                            StmtId(10),
                            Statement::Let {
                                dst: ValId(8),
                                dtype: DType::F32,
                                expr: PureExpr::Binary {
                                    op: PureBinaryOp::Mul,
                                    lhs: Box::new(PureExpr::Val(ValId(7))),
                                    rhs: Box::new(PureExpr::Const(ReferenceScalar::F32(
                                        2.0f32.to_bits(),
                                    ))),
                                    dtype: DType::F32,
                                },
                            },
                        ),
                        (
                            StmtId(11),
                            Statement::Store {
                                scope: ControlScopeId(1),
                                tensor: out,
                                indices: vec![
                                    PureExpr::Axis(AxisId(3)),
                                    PureExpr::Axis(AxisId(0)),
                                    PureExpr::Axis(AxisId(1)),
                                ],
                                value: PureExpr::Val(ValId(8)),
                            },
                        ),
                    ],
                    yields: vec![],
                    local_scratches: vec![],
                },
                output_tensor: Some(out),
            };
            assert!(!epilogue.is_direct_terminal_store());
            let spec = ContractSpec {
                domain: WorkDomainId(0),
                batch_axes: vec![ContractAxis {
                    axis: AxisId(3),
                    extent: SymExpr::Const(2),
                }],
                m_axes: vec![ContractAxis {
                    axis: AxisId(0),
                    extent: SymExpr::Const(1),
                }],
                n_axes: vec![ContractAxis {
                    axis: AxisId(1),
                    extent: SymExpr::Const(16),
                }],
                k_axes: vec![ContractAxis {
                    axis: AxisId(2),
                    extent: SymExpr::Const(128),
                }],
                lhs: ContractOperand {
                    tensor: input,
                    access_map: vec![
                        PureExpr::Axis(AxisId(3)),
                        PureExpr::Axis(AxisId(0)),
                        PureExpr::Axis(AxisId(2)),
                    ],
                    use_repr: lhs_repr,
                    input_transform: None,
                    exact_floor: false,
                    aux_planes: vec![],
                },
                rhs: ContractOperand {
                    tensor: w,
                    access_map: vec![
                        PureExpr::Axis(AxisId(3)),
                        PureExpr::Axis(AxisId(1)),
                        PureExpr::Axis(AxisId(2)),
                    ],
                    use_repr: weight,
                    input_transform: None,
                    exact_floor: false,
                    aux_planes: vec![],
                },
                accum_dtype: DType::F32,
                outputs: vec![(ValId(7), DType::F32)],
                epilogue: Some(epilogue),
                precision_target: None,
                exact_floor: false,
            };
            let req = ContractProviderRequest {
                guards: &[],
                contract_axes: &Default::default(),
                origin: "cpu_panel_bf16_batched_epi",
                spec: &spec,
                admit_quantized_act_i8: false,
                precision: &precision,
                exact_floors: &program.exact_floors,
                provenance: &program.provenance,
                range_proof: NarrowingRangeProof::default(),
                lhs_storage: Some(StorageId(0)),
                rhs_storage: Some(StorageId(1)),
                output: Some((StorageId(2), out_repr)),
            };
            let res = propose_contract_with_views(&ctx, &cpu, None, &req, Some(&program), None)
                .unwrap();
            let mut found_panel = false;
            let mut found_q8 = false;
            let mut found_widen_op = false;
            for entry in res.frontier.entries() {
                if let TypedOpExecutionPayload::ContractMap(
                    ContractMapPayload::ContractMultiRowWarp { realization: r, .. },
                ) = &entry.alternative.payload
                {
                    if r.mrw_mapping.row_layout == WarpRowLayout::LanePerRow {
                        found_panel = true;
                        if entry
                            .alternative
                            .physical_spec
                            .instruction_demand
                            .arithmetic
                            .iter()
                            .any(|(op, _, _)| op == expected_op)
                        {
                            found_widen_op = true;
                        }
                    } else if r.mrw_mapping.row_layout == WarpRowLayout::LanePerRowQ8 {
                        found_q8 = true;
                    }
                }
            }
            assert!(found_panel, "cpu_packed_panel must admit {lhs_dt:?} + batched G + pointwise epilogue");
            assert!(found_q8, "cpu_packed_panel Q8 must be admitted under FidelityMargin for {lhs_dt:?}");
            assert!(found_widen_op, "cpu_packed_panel must price {expected_op:?} widening ops for {lhs_dt:?}");
        }
    }

    #[test]
    fn projected_reads_omit_only_independent_axes() {
        use seismic_loop_ir::compute::access::{
            analyze_access, AccessDomain, AccessEffect, AxisRole, DomainAxis,
        };
        use seismic_loop_ir::compute::lift::ComputationBuilder;
        use seismic_loop_ir::{RegionValue, StorageAccess, TensorRole};

        let dims = [3u64, 2, 4096];
        let shape = dims.map(|d| SymExpr::Const(d as i64));
        let axes = [0, 1, 2].map(|id| PureExpr::Axis(AxisId(id)));
        let facts = ValEquiv::default();
        let domain = AccessDomain {
            axes: [0, 2, 1]
                .into_iter()
                .map(|i| DomainAxis {
                    axis: AxisId(i as u32),
                    role: AxisRole::ParallelOuter,
                    extent_sym: shape[i].clone(),
                    extent: Some(dims[i]),
                    upper: Some(dims[i]),
                })
                .collect(),
            scopes: vec![],
            guarded: false,
        };
        let mut b = ComputationBuilder::new();
        let dense = seismic_lang::registry::dense(DType::F32);
        let t_ok = b.add_physical_param(
            dense,
            shape.to_vec(),
            StorageAccess::DeviceRead,
            TensorRole::Input,
        );
        let t_perm = b.add_physical_param(
            dense,
            vec![shape[0].clone(), shape[2].clone(), shape[1].clone()],
            StorageAccess::DeviceRead,
            TensorRole::Input,
        );
        let t_rep = b.add_physical_param(
            dense,
            vec![shape[0].clone(), shape[1].clone(), shape[1].clone()],
            StorageAccess::DeviceRead,
            TensorRole::Input,
        );
        let t_02 = b.add_physical_param(
            dense,
            vec![shape[0].clone(), shape[2].clone()],
            StorageAccess::DeviceRead,
            TensorRole::Input,
        );
        let t_12 = b.add_physical_param(
            dense,
            vec![shape[1].clone(), shape[2].clone()],
            StorageAccess::DeviceRead,
            TensorRole::Input,
        );
        let t_22 = b.add_physical_param(
            dense,
            vec![shape[2].clone(), shape[2].clone()],
            StorageAccess::DeviceRead,
            TensorRole::Input,
        );
        let body = b.new_block(WorkDomainId(0));
        let prog = b.build(body, RegionValue::Tuple(vec![]));

        // An interchanged traversal is still one complete pass.
        let rel_ok = analyze_access(&prog, &domain, &facts, t_ok, &axes, AccessEffect::Read).unwrap();
        assert!(rel_ok.full_surjection_over(&domain, &[0, 1, 2]).is_some());
        let rel_perm = analyze_access(&prog, &domain, &facts, t_perm, &axes, AccessEffect::Read).unwrap();
        assert!(rel_perm.full_surjection_over(&domain, &[0, 1, 2]).is_none());
        let duplicate = [0, 1, 1].map(|i| axes[i].clone());
        let rel_dup = analyze_access(&prog, &domain, &facts, t_rep, &duplicate, AccessEffect::Read).unwrap();
        assert!(rel_dup.full_surjection_over(&domain, &[0, 1, 2]).is_none());

        let reads = |tid, a: usize, b: usize| {
            let rel = analyze_access(
                &prog,
                &domain,
                &facts,
                tid,
                &[axes[a].clone(), axes[b].clone()],
                AccessEffect::Read,
            )
            .unwrap();
            rel.is_broadcast_over(&[0, 1, 2])
                .then(|| rel.distinct_elements(&domain).ok().flatten())
                .flatten()
        };
        assert_eq!(reads(t_02, 0, 2), Some(3 * 4096));
        assert_eq!(reads(t_12, 1, 2), Some(2 * 4096));
        assert_eq!(reads(t_22, 2, 2), None);
    }

    #[test]
    fn gpu_map_fma_counts_shared_work_and_longest_chain_separately() {
        use seismic_loop_ir::{compute::Statement, StmtId};
        use crate::planner::GpuFma;

        let v = |id| PureExpr::Val(ValId(id));
        let fma = |a, b, c| PureExpr::Fma {
            a: Box::new(a), b: Box::new(b), c: Box::new(c), dtype: DType::F32,
        };
        let define = |id, expr| (StmtId(id), Statement::Let { dst: ValId(id), dtype: DType::F32, expr });
        // v1 feeds both parallel arms and the result directly. Its shortest
        // use is visited last inside the root, but its longest path wins.
        let statements = [
            define(1, fma(v(0), v(0), v(0))),
            define(2, fma(v(1), v(0), v(1))),
        ];
        let root = fma(v(2), fma(v(1), v(0), v(0)), v(1));
        let work = |services| element_scope_work(
            true, services, &statements, &root, |_, _, _| None, |id| (id == ValId(0)).then_some(()),
        );
        let element = work(ElementServices::StandardGpu { narrow: GpuNarrowCvtSupport::ALL }).unwrap();
        assert_eq!(element.flops, 8);
        assert_eq!(work(ElementServices::ExactGpu { native_fma: true, narrow: GpuNarrowCvtSupport::ALL }), Ok(element));
        assert_eq!(work(ElementServices::ExactGpu { native_fma: false, narrow: GpuNarrowCvtSupport::ALL }),
            Err(MissingServiceRates::MOVEMENT_BODY));
        let streams = MovementWork { element, ..Default::default() };
        assert_eq!(streams.gpu_fma(0, 32), Some(GpuFma::default()));
        assert_eq!(streams.gpu_fma(32, 32), Some(GpuFma::lanes(3, 4)));
        assert_eq!(streams.gpu_fma(33, 32), Some(GpuFma::lanes(3, 8)));
        assert_eq!(streams.gpu_fma(u64::MAX, 1), None);
        assert_eq!(work(ElementServices::StandardCpu).unwrap().native_fmas, 0);
    }

    #[test]
    fn gpu_element_prices_follow_native_or_reference_lowering() {
        use seismic_loop_ir::{compute::Statement, PureMathOp, StmtId};
        use seismic_operand::CpuScalarOp::*;
        let x = PureExpr::Val(ValId(0));
        let math = |op| PureExpr::Math { op, args: vec![x.clone()], dtype: DType::F32 };
        let stmts = [(StmtId(1), Statement::DivRem {
            dst: ValId(1), is_rem: false, lhs: math(PureMathOp::Exp),
            rhs: math(PureMathOp::Rsqrt), dtype: DType::F32,
        })];
        let work = |services| element_scope_work(
            true, services, &stmts, &PureExpr::Val(ValId(1)), |_, _, _| None,
            |id| (id == ValId(0)).then_some(()),
        ).unwrap().checked_mul(13).unwrap();
        let native = work(ElementServices::StandardGpu { narrow: GpuNarrowCvtSupport::ALL });
        assert_eq!(native, work(ElementServices::StandardCpu));
        assert_eq!(native.flops, 13);
        let check = |work: ElementWork, ops: &[(seismic_operand::CpuScalarOp, u64)]| {
            let issued: Vec<_> = work.arithmetic.iter().collect();
            assert_eq!(issued.len(), ops.len());
            for &(op, count) in ops {
                assert!(issued.contains(&(op, 1, EventDemand::Exact(count))));
            }
        };
        check(native, &[(Exp2F32, 13), (RsqrtF32, 13), (DivF32, 13)]);
        let reference = work(ElementServices::ExactGpu { native_fma: false, narrow: GpuNarrowCvtSupport::ALL });
        assert_eq!(reference.flops, 0);
        check(reference, &[(StrictExpF32, 13), (StrictSqrtF32, 13), (StrictDivF32, 26)]);
    }

    #[test]
    fn axis_prefix_proves_only_the_matching_contiguous_mask() {
        use seismic_lang::reference_math::ReferenceScalar::I32;
        use seismic_loop_ir::{compute::Statement, PureBinaryOp, StmtId};
        let axis = PureExpr::Axis(AxisId(1));
        let cmp = |op, rhs| PureExpr::Binary {
            op, lhs: Box::new(axis.clone()), rhs: Box::new(rhs), dtype: DType::Bool,
        };
        let limit = PureExpr::Const(I32(64));
        let pred = cmp(PureBinaryOp::Lt, limit.clone());
        let defs = [(StmtId(7), Statement::Let {
            dst: ValId(9), dtype: DType::Bool, expr: pred.clone(),
        })];
        let work = MovementWork {
            active_prefix: axis_prefix(&defs, &PureExpr::Val(ValId(9)), &axis),
            ..Default::default()
        };
        assert_eq!([0, 31, 64, 65].map(|n| work.active(n)), [0, 31, 64, 64]);
        assert_eq!(work.packet_extent(Extent::interval(64, None)), Some(64));
        assert_eq!(work.packet_extent(Extent::interval(63, Some(65))), None);
        assert_eq!(work.packet_extent(Extent::exact_value(7)), Some(7));
        let div = ElementWork::scalar(seismic_operand::CpuScalarOp::DivI32);
        assert_eq!(div.arithmetic.packetize(8, work.active(65), 1, 0).iter().collect::<Vec<_>>(),
            [(seismic_operand::CpuScalarOp::DivI32, 8, EventDemand::Exact(8))]);
        assert_eq!(axis_prefix(&[], &pred, &PureExpr::Axis(AxisId(0))), None);
        assert_eq!(axis_prefix(&[], &cmp(PureBinaryOp::Gt, limit), &axis), None);
        assert_eq!(axis_prefix(&[], &cmp(PureBinaryOp::Lt, PureExpr::Val(ValId(8))), &axis), None);
    }

    #[test]
    fn strict_cpu_activation_services_follow_the_emitted_recipe() {
        use seismic_loop_ir::PureMathOp;
        use seismic_operand::CpuScalarOp::*;
        let x = PureExpr::Val(ValId(0));
        let neg = PureExpr::Unary {
            op: seismic_lang::syntax::ast::UnaryOp::Neg,
            arg: Box::new(x.clone()), dtype: DType::F32,
        };
        let work = |strict, op, args| checked_element_work(
            strict, &[], &PureExpr::Math { op, args, dtype: DType::F32 },
            |_, _, _| None, |id| (id == ValId(0)).then_some(()),
        );
        for (op, args, service) in [
            (PureMathOp::Exp, vec![neg.clone()], StrictExpF32),
            (PureMathOp::Max, vec![neg.clone(), x], StrictMaxF32),
            (PureMathOp::Tanh, vec![neg], StrictTanhF32),
        ] {
            assert_eq!(work(false, op, args.clone()), Err(MissingServiceRates::MOVEMENT_BODY));
            let result = work(true, op, args).unwrap();
            assert_eq!(result.arithmetic.iter().collect::<Vec<_>>(), [
                (StrictNegF32, 1, EventDemand::Exact(1)),
                (service, 1, EventDemand::Exact(1)),
            ]);
        }
    }

    #[test]
    fn strict_cpu_scalar_demand_follows_exact_rounding_and_conversion_scope() {
        use seismic_loop_ir::{compute::Statement, PureMathOp, StmtId, ControlScopeId};
        use seismic_operand::CpuScalarOp::*;
        for (is_rem, expected) in [(false, DivI32), (true, RemI32)] {
            let work = |rhs| checked_element_work(true, &[
                (StmtId(0), Statement::Load {
                    dst: ValId(0), scope: ControlScopeId(0), tensor: TensorId(0),
                    indices: vec![PureExpr::Axis(AxisId(0))], dtype: DType::I32, component: None,
                }),
                (StmtId(1), Statement::DivRem {
                    dst: ValId(1), is_rem, lhs: PureExpr::Val(ValId(2)), rhs,
                    dtype: DType::I32,
                }),
            ], &PureExpr::Val(ValId(1)), |_, _, _| Some(()), |_| Some(()));
            let dynamic = work(PureExpr::Val(ValId(0))).unwrap();
            assert_eq!(dynamic.arithmetic.iter().collect::<Vec<_>>(),
                [(expected, 1, EventDemand::Exact(1))]);
            let shift = PureExpr::Const(seismic_lang::reference_math::ReferenceScalar::I32(4));
            assert_eq!(work(shift), Err(MissingServiceRates::MOVEMENT_BODY));
        }
        let statements = [(StmtId(1), Statement::DivRem {
            dst: ValId(1), is_rem: false, lhs: PureExpr::Val(ValId(0)),
            rhs: PureExpr::Val(ValId(2)), dtype: DType::F32,
        })];
        let root = PureExpr::Math {
            op: PureMathOp::Rsqrt, args: vec![PureExpr::Val(ValId(1))], dtype: DType::F32,
        };
        let work = |strict| checked_element_work(
            strict, &statements, &root, |_, _, _| None, |id| (id != ValId(1)).then_some(()),
        );
        assert_eq!(work(false), Err(MissingServiceRates::MOVEMENT_BODY));
        let rows = work(true).unwrap().checked_mul(2).unwrap();
        assert_eq!(rows.flops, 0);
        assert_eq!(rows.arithmetic.iter().collect::<Vec<_>>(), vec![
            (StrictDivF32, 1, EventDemand::Exact(4)),
            (StrictSqrtF32, 1, EventDemand::Exact(2)),
        ]);
        let load = [(StmtId(0), Statement::Load {
            dst: ValId(0), tensor: TensorId(0), dtype: DType::F16, component: None,
            scope: ControlScopeId(0), indices: vec![],
        })];
        let widened = PureExpr::Cast {
            arg: Box::new(PureExpr::Val(ValId(0))), from: DType::F16, to: DType::F32,
        };
        let value = PureExpr::RoundTo {
            arg: Box::new(widened), repr: seismic_lang::registry::dense(DType::BF16), dtype: DType::BF16,
        };
        let work = checked_element_work(true, &load, &value, |_, _, _| Some(()), |_| None).unwrap();
        assert_eq!(work.arithmetic.iter().collect::<Vec<_>>(), vec![
            (F16ToF32, 1, EventDemand::Exact(1)),
            (Bf16Roundtrip, 1, EventDemand::Exact(1)),
        ]);
        let cast = || PureExpr::Cast {
            arg: Box::new(PureExpr::Val(ValId(0))), from: DType::F16, to: DType::F32,
        };
        let add = |x: PureExpr| PureExpr::Binary {
            op: seismic_loop_ir::PureBinaryOp::Add, lhs: Box::new(x.clone()),
            rhs: Box::new(x), dtype: DType::F32,
        };
        let twice = checked_element_work(true, &load, &add(cast()), |_, _, _| Some(()), |_| None).unwrap();
        assert_eq!(twice.arithmetic.iter().collect::<Vec<_>>(), vec![(F16ToF32, 1, EventDemand::Exact(2))]);
        let mut shared = load.to_vec();
        shared.push((StmtId(1), Statement::Let { dst: ValId(1), dtype: DType::F32, expr: cast() }));
        let once = checked_element_work(true, &shared, &add(PureExpr::Val(ValId(1))), |_, _, _| Some(()), |_| None).unwrap();
        assert_eq!(once.arithmetic.iter().collect::<Vec<_>>(), vec![(F16ToF32, 1, EventDemand::Exact(1))]);
    }

    #[test]
    fn propose_contract_frontier_for_device_spec_enforces_handles_and_loaders() {
        let atom = MatrixAtomSpec {
            m: 16,
            n: 8,
            k: 16,
            a: MatrixElem::F16,
            b: MatrixElem::F16,
            acc: MatrixElem::F32,
            scope: MatrixAtomScope::Subgroup,
            required_subgroup_size: Some(32),
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::ExplicitLaneMap,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: Some(MatrixOperandLoaderConstraint {
                min_align_bytes: 16,
                pitch_multiple_bytes: 16,
                allowed_mappings: vec![MatrixAddressMapping::RowMajor {
                    transpose_supported: false,
                }],
            }),
            loader_b: Some(MatrixOperandLoaderConstraint {
                min_align_bytes: 16,
                pitch_multiple_bytes: 16,
                allowed_mappings: vec![MatrixAddressMapping::RowMajor {
                    transpose_supported: false,
                }],
            }),
        };
        let device_spec = DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0x22; 16]),
            DeviceCapabilities {
                subgroup: SubgroupContract::GuaranteedFixed(32),
                subgroup_ops: SubgroupOps::FULL,
                matrix_atoms: vec![atom],
                packed_dots: vec![],
                storage: StorageCapabilities {
                    storage_buffer_16bit: true,
                    ..StorageCapabilities::default()
                },
                float_controls: Default::default(),
                execution_mode_edges: vec![],
            },
            HardExecutionLimits {
                max_threads_per_cta: 1024,
                max_subgroups_per_cta: None,
                max_local_size: [1024, 1024, 64],
                residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                    max_ctas_per_sm: 16,
                    max_warps_per_sm: 48,
                    max_regs_per_thread: 255,
                    max_regs_per_sm: 65_536,
                    reg_alloc_granularity: 8,
                }),
                max_smem_bytes_per_cta: 64 * 1024,
                max_static_smem_bytes_per_cta: 48 * 1024,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 4096,
                max_grid_dim: [65535, 65535, 65535],
                min_buffer_alignment_bytes: 256,
                supports_in_dispatch_host_poll: true,
            },
            DialectVersionFloor::CudaPtx {
                sm_arch: 86,
                ptx_major: 8,
                ptx_minor: 0,
            },
            OnChipHierarchySpec::default(),
        )
        .unwrap();

        let mut val_equiv = ValEquiv::default();
        for tensor in [TensorId(0), TensorId(1)] {
            val_equiv.record_layout_fact(tensor, crate::planning::region_compose::LayoutProvenanceFact {
                contiguous: true,
                origin_align_bytes: 16,
                pitch_align_bytes: 16,
            });
        }
        let ctx = ProviderPlanContext {
            device: &device_spec,
            val_equiv: &val_equiv,
            is_prefill: true,
            exact_precision: false,
        };
        let contract = ContractSpec {
            domain: WorkDomainId(0),
            batch_axes: vec![],
            m_axes: vec![ContractAxis {
                axis: AxisId(0),
                extent: SymExpr::Const(128),
            }],
            n_axes: vec![ContractAxis {
                axis: AxisId(1),
                extent: SymExpr::Const(256),
            }],
            k_axes: vec![ContractAxis {
                axis: AxisId(2),
                extent: SymExpr::Const(256),
            }],
            lhs: ContractOperand {
                tensor: TensorId(0),
                use_repr: OperandFormat::from_registry_name("f16").unwrap().repr(),
                access_map: vec![],
                aux_planes: vec![],
                input_transform: None,
                exact_floor: false,
            },
            rhs: ContractOperand {
                tensor: TensorId(1),
                use_repr: OperandFormat::from_registry_name("f16").unwrap().repr(),
                access_map: vec![],
                aux_planes: vec![],
                input_transform: None,
                exact_floor: false,
            },
            accum_dtype: DType::F32,
            outputs: vec![(ValId(0), DType::F32)],
            epilogue: None,
            precision_target: Some(ObservableTarget::result(0)),
            exact_floor: false,
        };
        let precision = PrecisionContract::default();
        let exact_floors = ExactFloorSet::default();
        let provenance = DeclaredProvenance::default();
        let req = ContractProviderRequest {
            guards: &[],
            contract_axes: &Default::default(),
            admit_quantized_act_i8: false,
            origin: "test_contract_ds",
            spec: &contract,
            precision: &precision,
            exact_floors: &exact_floors,
            provenance: &provenance,
            range_proof: NarrowingRangeProof::default(),
            lhs_storage: None,
            rhs_storage: None,
            output: None,
        };

        // 1. Satisfying loader_a/loader_b demand admits TensorCoreMma and propagates AlignedStride(16).
        let ok_demand = MatrixOperandDemand {
            a_align_bytes: 16,
            a_pitch_bytes: 512,
            a_mapping: MatrixAddressMapping::RowMajor {
                transpose_supported: false,
            },
            b_align_bytes: 16,
            b_pitch_bytes: 512,
            b_mapping: MatrixAddressMapping::RowMajor {
                transpose_supported: false,
            },
        };
        let res_ok =
            propose_contract_frontier_for_device_spec(&ctx, &device_spec, Some(ok_demand), &req)
                .expect("device_spec contraction frontier should succeed");
        let mma_alt = res_ok
            .frontier
            .alternatives
            .iter()
            .map(|&id| res_ok.frontier.arena.get(id))
            .find(|a| {
                matches!(
                    a.alternative.payload,
                    TypedOpExecutionPayload::ContractMap(
                        ContractMapPayload::ContractTensorCoreMma { .. }
                    )
                )
            })
            .expect("TensorCoreMma must be admitted when handle & loaders match");
        for tensor in [TensorId(0), TensorId(1)] {
            assert!(mma_alt.alternative.bind_requirements.contains(
                &crate::TensorBindRequirement {
                    tensor,
                    requirement: BindRequirement::AlignedStride { plane_index: 0, align_bytes: 16 },
                }
            ));
        }

        // Row and column are represented by the split buffer. A further
        // parallel axis broadcasting the inputs would race at every partial.
        for (axis, expected) in [(AxisId(0), true), (AxisId(3), false)] {
            let guards = [crate::planning::plan_graph::ControlGuard::ParFor {
                stmt_id: seismic_loop_ir::StmtId(0),
                domain: WorkDomainId(0),
                axes: vec![seismic_loop_ir::compute::IterationDomain::Range {
                    axis, start: SymExpr::Const(0), end: SymExpr::Const(128), step: SymExpr::Const(1),
                }],
            }];
            let nested = ContractProviderRequest { guards: &guards, ..req.clone() };
            let result = propose_contract_frontier_for_device_spec(&ctx, &device_spec, None, &nested).unwrap();
            let mut counts = std::collections::BTreeSet::new();
            for entry in result.frontier.entries() {
                if let TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractMultiRowWarp {
                    realization, ..
                }) = &entry.alternative.payload {
                    counts.insert(realization.split.as_ref().map_or(1, |s| s.partitions));
                }
            }
            // Direct plus every productive split count `S = 2..=K` (zero
            // unsound pre-pricing deletion; downstream parametric search
            // handles exact calibrated pricing).
            let expected_counts: std::collections::BTreeSet<u32> = if expected {
                (1..=256).collect()
            } else {
                [1].into_iter().collect()
            };
            assert_eq!(counts, expected_counts);
            assert!(result.frontier.cuts.is_empty(), "{:?}", result.frontier.cuts);
        }

        // Routed gates have a rank-one RHS. Attention dots have two
        // rank-one operands. Both still require aligned base addresses.
        for vector_lhs in [false, true] {
            let mut dot = contract.clone();
            dot.n_axes.clear();
            dot.rhs.access_map = vec![PureExpr::Axis(AxisId(2))];
            if vector_lhs {
                dot.m_axes.clear();
                dot.lhs.access_map = dot.rhs.access_map.clone();
            }
            let request = ContractProviderRequest { spec: &dot, ..req.clone() };
            let result = propose_contract_frontier_for_device_spec(&ctx, &device_spec, None, &request).unwrap();
            let candidate = &result.frontier.entries().next().expect("dot contraction").alternative;
            for (tensor, matrix) in [(TensorId(0), !vector_lhs), (TensorId(1), false)] {
                assert!(candidate.proof_obligations.contains(&ProofObligation::AlignedOrigin {
                    origin: req.origin.to_owned(), tensor, align_bytes: 16,
                }));
                assert_eq!(candidate.bind_requirements.contains(&crate::TensorBindRequirement {
                    tensor,
                    requirement: BindRequirement::AlignedStride { plane_index: 0, align_bytes: 16 },
                }), matrix);
            }
        }

        // The same legal native F16 atom would reorder accumulation on an
        // exact result. Neither a relaxed default nor a second alias can hide it.
        use seismic_lang::precision::PrecisionBound;
        let state = ObservableTarget::MutableParam(1);
        let mixed = PrecisionContract::try_per_observable(
            PrecisionBound::fidelity_margin_default(),
            [(state.clone(), vec![PrecisionBound::Exact])],
        ).unwrap();
        let mut aliases = DeclaredProvenance::default();
        aliases.add_alias_group(vec![contract.precision_target.clone().unwrap(), state.clone()]);
        let state_floor = ExactFloorSet { whole_entry: false, exact_targets: vec![state] };
        for (precision, exact_floors) in [(&mixed, &exact_floors), (&precision, &state_floor)] {
            let exact_req = ContractProviderRequest {
                precision, exact_floors, provenance: &aliases, ..req.clone()
            };
            let exact = propose_contract_frontier_for_device_spec(
                &ctx, &device_spec, Some(ok_demand), &exact_req,
            ).unwrap();
            assert!(!exact.frontier.alternatives.is_empty());
            for &id in &exact.frontier.alternatives {
                let alt = exact.frontier.arena.get(id);
                assert!(matches!(alt.alternative.payload, TypedOpExecutionPayload::ContractMap(
                    ContractMapPayload::ContractExactSerial { .. }
                )));
                assert!(alt.effects.preserves_exact_order);
            }
        }

        // 2. Under-aligned demand (4B < 16B) violates loader_a -> TensorCoreMma is rejected cleanly.
        let bad_demand = MatrixOperandDemand {
            a_align_bytes: 4,
            ..ok_demand
        };
        let res_bad =
            propose_contract_frontier_for_device_spec(&ctx, &device_spec, Some(bad_demand), &req)
                .expect("fallback candidates must still keep frontier non-empty");
        assert!(
            !res_bad
                .frontier
                .alternatives
                .iter()
                .map(|&id| res_bad.frontier.arena.get(id))
                .any(|a| matches!(
                    a.alternative.payload,
                    TypedOpExecutionPayload::ContractMap(
                        ContractMapPayload::ContractTensorCoreMma { .. }
                    )
                )),
            "TensorCoreMma must be rejected when loader_a rejects alignment"
        );

        // 3. Hard static SMEM limit violation (`max_static_smem_bytes_per_cta = 4096` < 16384 MMA SMEM)
        //    must reject TensorCoreMma via `DeviceSpec::check_launch_limits` BEFORE search!
        let mut tight_limits = device_spec.limits().clone();
        tight_limits.max_static_smem_bytes_per_cta = 4096;
        let tight_spec = DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0x23; 16]),
            device_spec.capabilities().clone(),
            tight_limits,
            device_spec.dialect_floor(),
            OnChipHierarchySpec::default(),
        )
        .unwrap();
        let tight_ctx = ProviderPlanContext {
            device: &tight_spec,
            val_equiv: &val_equiv,
            is_prefill: true,
            exact_precision: false,
        };
        let res_tight =
            propose_contract_frontier_for_device_spec(&tight_ctx, &tight_spec, Some(ok_demand), &req)
                .expect("fallback candidates must keep frontier non-empty");
        assert!(
            !res_tight
                .frontier
                .alternatives
                .iter()
                .map(|&id| res_tight.frontier.arena.get(id))
                .any(|a| matches!(
                    a.alternative.payload,
                    TypedOpExecutionPayload::ContractMap(
                        ContractMapPayload::ContractTensorCoreMma { .. }
                    )
                )),
            "TensorCoreMma must be rejected by DeviceSpec::check_launch_limits when static SMEM exceeds max_static_smem_bytes_per_cta"
        );
        assert!(
            res_tight
                .frontier
                .rejected_reasons
                .iter()
                .any(|r| r.contains("DeviceSpec::check_launch_limits")),
            "expected DeviceSpec::check_launch_limits rejection reason, got: {:?}",
            res_tight.frontier.rejected_reasons
        );
    }

    #[test]
    fn negative_checks_no_backend_inference_loader_mismatch_packed_weight_and_param_bytes() {
        use seismic_operand::recipe::{
            MatrixAtomContract, MatrixFragmentResult, PackedDotSignMode, PackedDotSpec,
        };
        use seismic_operand::{CpuArchKind, DecodePlacement, OperandView};

        // 1. CPU with only one unsigned dot + one thread-scoped matrix atom MUST NOT
        //    reverse-engineer `has_neon_sdot`, `has_avx512_vnni`, or `has_sme2`.
        let cpu_spec = DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0x41; 16]),
            DeviceCapabilities {
                subgroup: SubgroupContract::NoSubgroup,
                subgroup_ops: SubgroupOps::default(),
                matrix_atoms: vec![MatrixAtomSpec {
                    m: 8,
                    n: 8,
                    k: 4,
                    a: MatrixElem::F32,
                    b: MatrixElem::F32,
                    acc: MatrixElem::F32,
                    scope: MatrixAtomScope::Thread,
                    required_subgroup_size: None,
                    scale_support: MatrixScaleSupport::None,
                    layout: MatrixLayoutTransparency::ExplicitLaneMap,
                    saturating_accumulation: false,
                    mode_edge_index: None,
                    loader_a: None,
                    loader_b: None,
                }],
                packed_dots: vec![PackedDotSpec {
                    lanes_per_acc: 4,
                    input_bits: 8,
                    intermediate_bits: 32,
                    acc_bits: 32,
                    saturates_intermediate: false,
                    saturates_acc: false,
                    packed_4x8_input: true,
                    hardware_accelerated: true,
                    sign_modes: vec![PackedDotSignMode::UnsignedUnsigned],
                }],
                storage: StorageCapabilities::default(),
                float_controls: Default::default(),
                execution_mode_edges: vec![],
            },
            HardExecutionLimits {
                max_threads_per_cta: 1,
                max_subgroups_per_cta: None,
                max_local_size: [1, 1, 1],
                residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                    max_ctas_per_sm: 1,
                    max_warps_per_sm: 1,
                    max_regs_per_thread: 32,
                    max_regs_per_sm: 65_536,
                    reg_alloc_granularity: 1,
                }),
                max_smem_bytes_per_cta: 0,
                max_static_smem_bytes_per_cta: 0,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 4096,
                max_grid_dim: [65535, 1, 1],
                min_buffer_alignment_bytes: 64,
                supports_in_dispatch_host_poll: true,
            },
            DialectVersionFloor::CpuIsa {
                simd_lanes: 1,
                arch: CpuArchKind::Aarch64,
            },
            OnChipHierarchySpec::default(),
        )
        .unwrap();
        let cpu_ctx = crate::planning::plane_synthesis_ctx_from_device_spec(&cpu_spec);
        assert_eq!(cpu_ctx.dialect, PlaneDialect::Cpu);
        assert_eq!(cpu_ctx.origin_align_bytes, 1);
        assert_eq!(cpu_ctx.slab_align_bytes, 64);

        // 2. Vulkan with unknown/variable subgroup MUST NOT fabricate `subgroup_size = 32`.
        let vk_var_spec = DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0x42; 16]),
            DeviceCapabilities {
                subgroup: SubgroupContract::VariableDomain { min: 16, max: 64 },
                subgroup_ops: SubgroupOps::FULL,
                matrix_atoms: vec![],
                packed_dots: vec![],
                storage: StorageCapabilities::default(),
                float_controls: Default::default(),
                execution_mode_edges: vec![],
            },
            HardExecutionLimits {
                max_threads_per_cta: 256,
                max_subgroups_per_cta: None,
                max_local_size: [256, 256, 64],
                residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                    max_ctas_per_sm: 8,
                    max_warps_per_sm: 32,
                    max_regs_per_thread: 128,
                    max_regs_per_sm: 32_768,
                    reg_alloc_granularity: 8,
                }),
                max_smem_bytes_per_cta: 32 * 1024,
                max_static_smem_bytes_per_cta: 32 * 1024,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 256,
                max_grid_dim: [65535, 65535, 65535],
                min_buffer_alignment_bytes: 256,
                supports_in_dispatch_host_poll: false,
            },
            DialectVersionFloor::VulkanSpirv {
                api_major: 1,
                api_minor: 3,
                spirv_major: 1,
                spirv_minor: 6,
            },
            OnChipHierarchySpec::default(),
        )
        .unwrap();
        let vk_ctx = crate::planning::plane_synthesis_ctx_from_device_spec(&vk_var_spec);
        assert_eq!(vk_ctx.dialect, PlaneDialect::Vulkan);
        assert_eq!(vk_ctx.origin_align_bytes, 1);
        assert_eq!(vk_ctx.slab_align_bytes, 256);

        // 3. Identical atom shape with incompatible `loader_a`/`loader_b` contracts
        //    MUST NOT be paired by `enumerate_compatible_mma_recipe_pairs`.
        let f16_fmt = OperandFormat::from_registry_name("f16").unwrap();
        let base_atom = MatrixAtomSpec {
            m: 16,
            n: 8,
            k: 16,
            a: MatrixElem::F16,
            b: MatrixElem::F16,
            acc: MatrixElem::F32,
            scope: MatrixAtomScope::Subgroup,
            required_subgroup_size: Some(32),
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::ExplicitLaneMap,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: None,
            loader_b: None,
        };
        let contract_a = MatrixAtomContract {
            atom: base_atom.clone(),
            mode_requirements: None,
            loader_a: MatrixOperandLoaderConstraint {
                min_align_bytes: 16,
                pitch_multiple_bytes: 16,
                allowed_mappings: vec![MatrixAddressMapping::RowMajor {
                    transpose_supported: false,
                }],
            },
            loader_b: MatrixOperandLoaderConstraint {
                min_align_bytes: 16,
                pitch_multiple_bytes: 16,
                allowed_mappings: vec![MatrixAddressMapping::RowMajor {
                    transpose_supported: false,
                }],
            },
            fragment_result: MatrixFragmentResult::ExplicitLaneMap,
        };
        let contract_b = MatrixAtomContract {
            loader_b: MatrixOperandLoaderConstraint {
                min_align_bytes: 32,
                pitch_multiple_bytes: 32,
                allowed_mappings: vec![MatrixAddressMapping::ColumnMajor {
                    transpose_supported: false,
                }],
            },
            ..contract_a.clone()
        };
        let rec_a = ExecutableOperandRecipe::try_new(
            f16_fmt.clone(),
            OperandView::DirectNative(MatrixElem::F16),
            None,
            DecodePlacement::SharedTile,
            Some(base_atom.clone()),
            None,
            vec![],
            false,
        )
        .unwrap()
        .with_matrix_atom_contract(contract_a);
        let rec_b = ExecutableOperandRecipe::try_new(
            f16_fmt.clone(),
            OperandView::DirectNative(MatrixElem::F16),
            None,
            DecodePlacement::SharedTile,
            Some(base_atom.clone()),
            None,
            vec![],
            false,
        )
        .unwrap()
        .with_matrix_atom_contract(contract_b);
        assert!(
            enumerate_compatible_mma_recipe_pairs(&[rec_a], &[rec_b], Some(MatrixElem::F16), None)
                .is_empty(),
            "identical MatrixAtomSpec with incompatible MatrixAtomContract/loaders MUST NOT be paired"
        );

        // 4. Packed weight (`q4g32s`) with no authorized conversion on `DeviceSpec` MUST NOT
        //    fabricate a native `f16`/`bf16` MMA recipe.
        let q4_fmt = OperandFormat::from_registry_name("q4g32s").unwrap();
        let cuda_f16_spec = DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0x43; 16]),
            DeviceCapabilities {
                subgroup: SubgroupContract::GuaranteedFixed(32),
                subgroup_ops: SubgroupOps::FULL,
                matrix_atoms: vec![base_atom],
                packed_dots: vec![],
                storage: StorageCapabilities {
                    storage_buffer_16bit: true,
                    ..StorageCapabilities::default()
                },
                float_controls: Default::default(),
                execution_mode_edges: vec![],
            },
            HardExecutionLimits {
                max_threads_per_cta: 1024,
                max_subgroups_per_cta: None,
                max_local_size: [1024, 1024, 64],
                residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                    max_ctas_per_sm: 16,
                    max_warps_per_sm: 48,
                    max_regs_per_thread: 255,
                    max_regs_per_sm: 65_536,
                    reg_alloc_granularity: 8,
                }),
                max_smem_bytes_per_cta: 64 * 1024,
                max_static_smem_bytes_per_cta: 48 * 1024,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 4096,
                max_grid_dim: [65535, 65535, 65535],
                min_buffer_alignment_bytes: 256,
                supports_in_dispatch_host_poll: true,
            },
            DialectVersionFloor::CudaPtx {
                sm_arch: 86,
                ptx_major: 8,
                ptx_minor: 0,
            },
            OnChipHierarchySpec::default(),
        )
        .unwrap();
        let val_equiv = ValEquiv::default();
        let ctx = ProviderPlanContext {
            device: &cuda_f16_spec,
            val_equiv: &val_equiv,
            is_prefill: true,
            exact_precision: false,
        };
        let packed_contract = ContractSpec {
            domain: WorkDomainId(0),
            batch_axes: vec![],
            m_axes: vec![ContractAxis {
                axis: AxisId(0),
                extent: SymExpr::Const(64),
            }],
            n_axes: vec![ContractAxis {
                axis: AxisId(1),
                extent: SymExpr::Const(64),
            }],
            k_axes: vec![ContractAxis {
                axis: AxisId(2),
                extent: SymExpr::Const(64),
            }],
            lhs: ContractOperand {
                tensor: TensorId(0),
                use_repr: f16_fmt.repr(),
                access_map: vec![],
                aux_planes: vec![],
                input_transform: None,
                exact_floor: false,
            },
            rhs: ContractOperand {
                tensor: TensorId(1),
                use_repr: q4_fmt.repr(),
                access_map: vec![],
                aux_planes: vec![],
                input_transform: None,
                exact_floor: false,
            },
            accum_dtype: DType::F32,
            outputs: vec![(ValId(0), DType::F32)],
            epilogue: None,
            precision_target: Some(ObservableTarget::result(0)),
            exact_floor: false,
        };
        let precision = PrecisionContract::default();
        let exact_floors = ExactFloorSet::default();
        let provenance = DeclaredProvenance::default();
        let packed_req = ContractProviderRequest {
            guards: &[],
            contract_axes: &Default::default(),
            admit_quantized_act_i8: false,
            origin: "packed_no_conv",
            spec: &packed_contract,
            precision: &precision,
            exact_floors: &exact_floors,
            provenance: &provenance,
            range_proof: NarrowingRangeProof::default(),
            lhs_storage: None,
            rhs_storage: None,
            output: None,
        };
        let packed_res =
            propose_contract_frontier_for_device_spec(&ctx, &cuda_f16_spec, None, &packed_req)
                .expect("packed contraction frontier must succeed");
        let mma_alt = packed_res
            .frontier
            .alternatives
            .iter()
            .map(|&id| packed_res.frontier.arena.get(id))
            .find_map(|a| match &a.alternative.payload {
                TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractTensorCoreMma {
                    realization,
                    ..
                }) => Some((a, realization)),
                _ => None,
            })
            .expect("q4g32s with SWAR decode + DecodedWeightFitsF16 witness must admit F16 MMA under Standard");
        assert!(
            matches!(mma_alt.1.b_recipe.view(), OperandView::SwarPacked { .. }),
            "packed weight must use SwarPacked view (never fabricate DirectNative), got {:?}",
            mma_alt.1.b_recipe.view()
        );
        assert!(
            mma_alt
                .0
                .alternative
                .bind_requirements
                .contains(&crate::TensorBindRequirement {
                    tensor: TensorId(1),
                    requirement: BindRequirement::DecodedWeightFitsF16,
                }),
            "admitted F16 MMA for q4g32s must attach BindRequirement::DecodedWeightFitsF16"
        );
        assert!(
            mma_alt.0.alternative.proof_obligations.iter().any(|ob| matches!(
                ob,
                ProofObligation::DecodedWeightFitsF16 {
                    tensor: TensorId(1),
                    ..
                }
            )),
            "admitted F16 MMA for q4g32s must emit ProofObligation::DecodedWeightFitsF16"
        );

        // 5. Actual aligned ABI param bytes exceeding `max_param_bytes` must reject ALL
        //    candidates via `DeviceSpec::check_launch_limits` BEFORE search!
        let actual_param_bytes = compute_packed_abi_param_bytes([&packed_contract]);
        assert!(actual_param_bytes >= 72, "3 pointers (24B) + 6 extents (48B) = 72B, got {actual_param_bytes}");
        let mut tiny_param_limits = cuda_f16_spec.limits().clone();
        tiny_param_limits.max_param_bytes = actual_param_bytes - 8;
        let tiny_param_spec = DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0x44; 16]),
            cuda_f16_spec.capabilities().clone(),
            tiny_param_limits,
            cuda_f16_spec.dialect_floor(),
            OnChipHierarchySpec::default(),
        )
        .unwrap();
        let tiny_ctx = ProviderPlanContext {
            device: &tiny_param_spec,
            val_equiv: &val_equiv,
            is_prefill: true,
            exact_precision: false,
        };
        let err = propose_contract_frontier_for_device_spec(
            &tiny_ctx,
            &tiny_param_spec,
            None,
            &packed_req,
        )
        .expect_err("actual packed ABI param bytes exceeding max_param_bytes MUST reject all candidates");
        assert!(
            err.contains("ParamBytesExceeded") || err.contains("DeviceSpec::check_launch_limits"),
            "expected ParamBytesExceeded rejection, got: {err}"
        );
    }

    #[test]
    fn same_shape_atoms_reversed_order_produce_identical_selected_obligations() {
        let atom_narrow_loader = MatrixAtomSpec {
            m: 16,
            n: 8,
            k: 16,
            a: MatrixElem::F16,
            b: MatrixElem::F16,
            acc: MatrixElem::F32,
            scope: MatrixAtomScope::Subgroup,
            required_subgroup_size: Some(32),
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::ExplicitLaneMap,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: Some(MatrixOperandLoaderConstraint {
                min_align_bytes: 16,
                pitch_multiple_bytes: 16,
                allowed_mappings: vec![MatrixAddressMapping::RowMajor {
                    transpose_supported: false,
                }],
            }),
            loader_b: Some(MatrixOperandLoaderConstraint {
                min_align_bytes: 16,
                pitch_multiple_bytes: 16,
                allowed_mappings: vec![MatrixAddressMapping::RowMajor {
                    transpose_supported: false,
                }],
            }),
        };
        let atom_wide_loader = MatrixAtomSpec {
            loader_a: Some(MatrixOperandLoaderConstraint {
                min_align_bytes: 32,
                pitch_multiple_bytes: 32,
                allowed_mappings: vec![MatrixAddressMapping::RowMajor {
                    transpose_supported: false,
                }],
            }),
            loader_b: Some(MatrixOperandLoaderConstraint {
                min_align_bytes: 64,
                pitch_multiple_bytes: 64,
                allowed_mappings: vec![MatrixAddressMapping::RowMajor {
                    transpose_supported: false,
                }],
            }),
            ..atom_narrow_loader.clone()
        };

        let make_spec = |atoms: Vec<MatrixAtomSpec>| {
            DeviceSpec::try_new(
                PhysicalIdentity::Uuid([0x55; 16]),
                DeviceCapabilities {
                    subgroup: SubgroupContract::GuaranteedFixed(32),
                    subgroup_ops: SubgroupOps::FULL,
                    matrix_atoms: atoms,
                    packed_dots: vec![],
                    storage: StorageCapabilities {
                        storage_buffer_16bit: true,
                        ..StorageCapabilities::default()
                    },
                    float_controls: Default::default(),
                    execution_mode_edges: vec![],
                },
                HardExecutionLimits {
                    max_threads_per_cta: 1024,
                    max_subgroups_per_cta: None,
                    max_local_size: [1024, 1024, 64],
                    residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                        max_ctas_per_sm: 16,
                        max_warps_per_sm: 48,
                        max_regs_per_thread: 255,
                        max_regs_per_sm: 65_536,
                        reg_alloc_granularity: 8,
                    }),
                    max_smem_bytes_per_cta: 64 * 1024,
                    max_static_smem_bytes_per_cta: 48 * 1024,
                    reserved_smem_bytes_per_cta: 0,
                    max_param_bytes: 4096,
                    max_grid_dim: [65535, 65535, 65535],
                    min_buffer_alignment_bytes: 256,
                    supports_in_dispatch_host_poll: true,
                },
                DialectVersionFloor::CudaPtx {
                    sm_arch: 86,
                    ptx_major: 8,
                    ptx_minor: 0,
                },
                OnChipHierarchySpec::default(),
            )
            .unwrap()
        };

        let spec_fwd = make_spec(vec![atom_narrow_loader.clone(), atom_wide_loader.clone()]);
        let spec_rev = make_spec(vec![atom_wide_loader, atom_narrow_loader]);

        let contract = ContractSpec {
            domain: WorkDomainId(0),
            batch_axes: vec![],
            m_axes: vec![ContractAxis {
                axis: AxisId(0),
                extent: SymExpr::Const(128),
            }],
            n_axes: vec![ContractAxis {
                axis: AxisId(1),
                extent: SymExpr::Const(256),
            }],
            k_axes: vec![ContractAxis {
                axis: AxisId(2),
                extent: SymExpr::Const(256),
            }],
            lhs: ContractOperand {
                tensor: TensorId(0),
                use_repr: OperandFormat::from_registry_name("f16").unwrap().repr(),
                access_map: vec![PureExpr::Axis(AxisId(0)), PureExpr::Axis(AxisId(2))],
                aux_planes: vec![],
                input_transform: None,
                exact_floor: false,
            },
            rhs: ContractOperand {
                tensor: TensorId(1),
                use_repr: OperandFormat::from_registry_name("f16").unwrap().repr(),
                access_map: vec![PureExpr::Axis(AxisId(1)), PureExpr::Axis(AxisId(2))],
                aux_planes: vec![],
                input_transform: None,
                exact_floor: false,
            },
            accum_dtype: DType::F32,
            outputs: vec![(ValId(0), DType::F32)],
            epilogue: None,
            precision_target: Some(ObservableTarget::result(0)),
            exact_floor: false,
        };
        let precision = PrecisionContract::default();
        let exact_floors = ExactFloorSet::default();
        let provenance = DeclaredProvenance::default();
        let val_equiv = ValEquiv::default();
        let req = ContractProviderRequest {
            guards: &[],
            contract_axes: &Default::default(),
            admit_quantized_act_i8: false,
            origin: "reversed_atoms_test",
            spec: &contract,
            precision: &precision,
            exact_floors: &exact_floors,
            provenance: &provenance,
            range_proof: NarrowingRangeProof::default(),
            lhs_storage: None,
            rhs_storage: None,
            output: None,
        };

        let ctx_fwd = ProviderPlanContext {
            device: &spec_fwd,
            val_equiv: &val_equiv,
            is_prefill: true,
            exact_precision: false,
        };
        let ctx_rev = ProviderPlanContext {
            device: &spec_rev,
            val_equiv: &val_equiv,
            is_prefill: true,
            exact_precision: false,
        };

        let res_fwd = propose_contract_frontier_for_device_spec(&ctx_fwd, &spec_fwd, None, &req)
            .expect("fwd frontier must succeed");
        let res_rev = propose_contract_frontier_for_device_spec(&ctx_rev, &spec_rev, None, &req)
            .expect("rev frontier must succeed");

        let collect_mma_obligations = |res: &ContractFrontierResult| {
            res.frontier
                .alternatives
                .iter()
                .map(|&id| res.frontier.arena.get(id))
                .filter_map(|a| {
                    let TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractTensorCoreMma {
                        realization, ..
                    }) = &a.alternative.payload else { return None };
                    let tp = &realization.tile_pipeline;
                    let pitches = [
                        tp.mma.effective_loader_a().pitch_multiple_bytes,
                        tp.mma.effective_loader_b().pitch_multiple_bytes,
                    ];
                    for ((tensor, load), align_bytes) in [(TensorId(0), &tp.a_load), (TensorId(1), &tp.b_load)]
                        .into_iter().zip(pitches)
                    {
                        assert_eq!(
                            a.alternative.proof_obligations.contains(&ProofObligation::AlignedStride {
                                origin: "reversed_atoms_test".to_owned(), tensor, axis: 0, align_bytes,
                            }),
                            matches!(load, TileAsyncLoadKind::DirectDeviceTensor { .. }),
                        );
                    }
                    Some((pitches, a.alternative.proof_obligations.clone(), a.alternative.bind_requirements.clone()))
                })
                .collect::<Vec<_>>()
        };

        let mma_fwd = collect_mma_obligations(&res_fwd);
        let mma_rev = collect_mma_obligations(&res_rev);
        // A loader pair can support several tile geometries. Count the
        // distinct loader contracts and compare the entire ordered frontier.
        let loaders = mma_fwd.iter().map(|(pair, _, _)| *pair).collect::<std::collections::BTreeSet<_>>();
        assert_eq!(loaders, std::collections::BTreeSet::from([[16, 16], [32, 64]]));
        assert_eq!(
            mma_fwd, mma_rev,
            "reversing two same-shape atoms with different loaders must yield identical selected obligations & binds"
        );

    }

    #[test]
    fn mma_loader_obligations_per_operand_packed_weight_and_narrow_activation() {
        // Exercise batched 3D narrow f16 activation [B, M, K] x packed q4_0 weight [B, N, K]
        // Direct device loads use activation pitch axis 1. Staged loads consume
        // their local pitch, and the packed weight uses its own plane format.
        let atom = MatrixAtomSpec {
            m: 16,
            n: 8,
            k: 16,
            a: MatrixElem::F16,
            b: MatrixElem::F16,
            acc: MatrixElem::F32,
            scope: MatrixAtomScope::Subgroup,
            required_subgroup_size: Some(32),
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::ExplicitLaneMap,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: Some(MatrixOperandLoaderConstraint {
                min_align_bytes: 16,
                pitch_multiple_bytes: 32,
                allowed_mappings: vec![MatrixAddressMapping::RowMajor {
                    transpose_supported: false,
                }],
            }),
            loader_b: Some(MatrixOperandLoaderConstraint {
                min_align_bytes: 16,
                pitch_multiple_bytes: 64,
                allowed_mappings: vec![MatrixAddressMapping::RowMajor {
                    transpose_supported: false,
                }],
            }),
        };
        let device_spec = DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0x56; 16]),
            DeviceCapabilities {
                subgroup: SubgroupContract::GuaranteedFixed(32),
                subgroup_ops: SubgroupOps::FULL,
                matrix_atoms: vec![atom],
                packed_dots: vec![],
                storage: StorageCapabilities {
                    storage_buffer_16bit: true,
                    ..StorageCapabilities::default()
                },
                float_controls: Default::default(),
                execution_mode_edges: vec![],
            },
            HardExecutionLimits {
                max_threads_per_cta: 1024,
                max_subgroups_per_cta: None,
                max_local_size: [1024, 1024, 64],
                residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                    max_ctas_per_sm: 16,
                    max_warps_per_sm: 48,
                    max_regs_per_thread: 255,
                    max_regs_per_sm: 65_536,
                    reg_alloc_granularity: 8,
                }),
                max_smem_bytes_per_cta: 64 * 1024,
                max_static_smem_bytes_per_cta: 48 * 1024,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 4096,
                max_grid_dim: [65535, 65535, 65535],
                min_buffer_alignment_bytes: 256,
                supports_in_dispatch_host_poll: true,
            },
            DialectVersionFloor::CudaPtx {
                sm_arch: 86,
                ptx_major: 8,
                ptx_minor: 0,
            },
            OnChipHierarchySpec::default(),
        )
        .unwrap();

        let contract = ContractSpec {
            domain: WorkDomainId(0),
            batch_axes: vec![ContractAxis {
                axis: AxisId(0),
                extent: SymExpr::Const(4),
            }],
            m_axes: vec![ContractAxis {
                axis: AxisId(1),
                extent: SymExpr::Const(64),
            }],
            n_axes: vec![ContractAxis {
                axis: AxisId(2),
                extent: SymExpr::Const(128),
            }],
            k_axes: vec![ContractAxis {
                axis: AxisId(3),
                extent: SymExpr::Const(256),
            }],
            lhs: ContractOperand {
                tensor: TensorId(0),
                use_repr: OperandFormat::from_registry_name("f16").unwrap().repr(),
                access_map: vec![
                    PureExpr::Axis(AxisId(0)),
                    PureExpr::Axis(AxisId(1)),
                    PureExpr::Axis(AxisId(3)),
                ],
                aux_planes: vec![],
                input_transform: None,
                exact_floor: false,
            },
            rhs: ContractOperand {
                tensor: TensorId(1),
                use_repr: OperandFormat::from_registry_name("q4_0").unwrap().repr(),
                access_map: vec![
                    PureExpr::Axis(AxisId(0)),
                    PureExpr::Axis(AxisId(2)),
                    PureExpr::Axis(AxisId(3)),
                ],
                aux_planes: vec![],
                input_transform: None,
                exact_floor: false,
            },
            accum_dtype: DType::F32,
            outputs: vec![(ValId(0), DType::F32)],
            epilogue: None,
            precision_target: Some(ObservableTarget::result(0)),
            exact_floor: false,
        };
        let precision = PrecisionContract::default();
        let exact_floors = ExactFloorSet::default();
        let provenance = DeclaredProvenance::default();
        let val_equiv = ValEquiv::default();
        let ctx = ProviderPlanContext {
            device: &device_spec,
            val_equiv: &val_equiv,
            is_prefill: true,
            exact_precision: false,
        };
        let req = ContractProviderRequest {
            guards: &[],
            contract_axes: &Default::default(),
            admit_quantized_act_i8: false,
            origin: "packed_weight_narrow_act",
            spec: &contract,
            precision: &precision,
            exact_floors: &exact_floors,
            provenance: &provenance,
            range_proof: NarrowingRangeProof::default(),
            lhs_storage: None,
            rhs_storage: None,
            output: None,
        };

        let res = propose_contract_frontier_for_device_spec(&ctx, &device_spec, None, &req)
            .expect("batched packed-weight + narrow-activation frontier must succeed");
        if let Some(mma_alt) = res
            .frontier
            .alternatives
            .iter()
            .map(|&id| res.frontier.arena.get(id))
            .find(|a| {
                matches!(
                    a.alternative.payload,
                    TypedOpExecutionPayload::ContractMap(
                        ContractMapPayload::ContractTensorCoreMma { .. }
                    )
                )
            })
        {
            let TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractTensorCoreMma {
                realization, ..
            }) = &mma_alt.alternative.payload else { unreachable!() };
            assert_eq!(
                mma_alt.alternative.proof_obligations.contains(&ProofObligation::AlignedStride {
                    origin: "packed_weight_narrow_act".to_string(),
                    tensor: TensorId(0), axis: 1, align_bytes: 32,
                }),
                matches!(realization.tile_pipeline.a_load, TileAsyncLoadKind::DirectDeviceTensor { .. }),
            );
            // Decoded packed q4_0 weight MUST NOT receive raw-dense MMA pitch AlignedStride(64).
            assert!(
                !mma_alt.alternative.proof_obligations.iter().any(|ob| matches!(
                    ob,
                    ProofObligation::AlignedStride {
                        tensor: TensorId(1),
                        align_bytes: 64,
                        ..
                    }
                )),
                "decoded packed weight must not receive raw-dense MMA loader pitch obligation"
            );
        }
    }

    #[test]
    fn asymmetric_mma_recipe_pairs_enforce_side_specific_views_and_reject_mismatches() {
        use seismic_operand::recipe::{
            derive_recipes_for_device_spec_for_role, MatrixAtomScope, MatrixAtomSpec, MatrixElem,
            MatrixLayoutTransparency, MatrixOperandRole, MatrixScaleSupport, NarrowCode,
            PackedFloat, StorageCapabilities, SubgroupContract, SubgroupOps,
        };
        use seismic_operand::{
            DeviceCapabilities, DeviceSpec, DialectVersionFloor, HardExecutionLimits,
            OnChipHierarchySpec, PhysicalIdentity,
        };

        let asym_atom = MatrixAtomSpec {
            m: 16,
            n: 8,
            k: 16,
            a: MatrixElem::F16,
            b: MatrixElem::BF16,
            acc: MatrixElem::F32,
            scope: MatrixAtomScope::Subgroup,
            required_subgroup_size: Some(32),
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::ExplicitLaneMap,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: None,
            loader_b: None,
        };
        let device_spec = DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0x71; 16]),
            DeviceCapabilities {
                subgroup: SubgroupContract::GuaranteedFixed(32),
                subgroup_ops: SubgroupOps::FULL,
                matrix_atoms: vec![asym_atom.clone()],
                packed_dots: vec![],
                storage: StorageCapabilities {
                    storage_buffer_16bit: true,
                    ..StorageCapabilities::default()
                },
                float_controls: Default::default(),
                execution_mode_edges: vec![],
            },
            HardExecutionLimits {
                max_threads_per_cta: 1024,
                max_subgroups_per_cta: None,
                max_local_size: [1024, 1024, 64],
                residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                    max_ctas_per_sm: 16,
                    max_warps_per_sm: 48,
                    max_regs_per_thread: 255,
                    max_regs_per_sm: 65_536,
                    reg_alloc_granularity: 8,
                }),
                max_smem_bytes_per_cta: 64 * 1024,
                max_static_smem_bytes_per_cta: 48 * 1024,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 4096,
                max_grid_dim: [65535, 65535, 65535],
                min_buffer_alignment_bytes: 256,
                supports_in_dispatch_host_poll: true,
            },
            DialectVersionFloor::CudaPtx {
                sm_arch: 86,
                ptx_major: 8,
                ptx_minor: 0,
            },
            OnChipHierarchySpec::default(),
        )
        .unwrap();

        let f16_fmt = OperandFormat::from_registry_name("f16").unwrap();
        let bf16_fmt = OperandFormat::from_registry_name("bf16").unwrap();
        let q4k_fmt = OperandFormat::from_registry_name("q4k").unwrap();
        let nvfp4_fmt = OperandFormat::from_registry_name("gguf_nvfp4").unwrap();

        let lhs_f16 = derive_recipes_for_device_spec_for_role(
            &f16_fmt,
            &device_spec,
            None,
            MatrixOperandRole::LhsA,
        );
        let rhs_f16 = derive_recipes_for_device_spec_for_role(
            &f16_fmt,
            &device_spec,
            None,
            MatrixOperandRole::RhsB,
        );
        let lhs_bf16 = derive_recipes_for_device_spec_for_role(
            &bf16_fmt,
            &device_spec,
            None,
            MatrixOperandRole::LhsA,
        );
        let rhs_bf16 = derive_recipes_for_device_spec_for_role(
            &bf16_fmt,
            &device_spec,
            None,
            MatrixOperandRole::RhsB,
        );

        // Cross-format float conversion: (F16, F16) against (A=F16, B=BF16) produces
        // DirectNative(F16) on A and ScalarDecoded(BF16) on B (governed downstream by
        // `evaluate_matrix_side_admission`, never cross-matching DirectNative(F16) onto B).
        let conv_pairs =
            enumerate_compatible_mma_recipe_pairs(&lhs_f16, &rhs_f16, Some(MatrixElem::F16), None);
        assert_eq!(conv_pairs.len(), 1);
        assert_eq!(conv_pairs[0].0.view(), OperandView::DirectNative(MatrixElem::F16));
        assert_eq!(conv_pairs[0].1.view(), OperandView::ScalarDecoded(DType::BF16));
        // Even if someone passes `lhs_f16` on BOTH sides, `enumerate_compatible_mma_recipe_pairs`
        // MUST reject it because `DirectNative(F16)` does not produce `atom.b == BF16`!
        assert!(
            enumerate_compatible_mma_recipe_pairs(&lhs_f16, &lhs_f16, Some(MatrixElem::F16), None)
                .is_empty()
        );

        // Reversed (BF16, F16) against (A=F16, B=BF16) produces ScalarDecoded views for both sides
        // (never cross-matching DirectNative onto the opposite side).
        let rev_pairs = enumerate_compatible_mma_recipe_pairs(&lhs_bf16, &rhs_f16, None, None);
        assert_eq!(rev_pairs.len(), 1);
        assert_eq!(rev_pairs[0].0.view(), OperandView::ScalarDecoded(DType::F16));
        assert_eq!(rev_pairs[0].1.view(), OperandView::ScalarDecoded(DType::BF16));

        // Positive 1: (F16, BF16) against (A=F16, B=BF16) MUST succeed.
        let pos_pairs =
            enumerate_compatible_mma_recipe_pairs(&lhs_f16, &rhs_bf16, Some(MatrixElem::F16), None);
        assert_eq!(pos_pairs.len(), 1);
        assert_eq!(pos_pairs[0].0.view(), OperandView::DirectNative(MatrixElem::F16));
        assert_eq!(pos_pairs[0].1.view(), OperandView::DirectNative(MatrixElem::BF16));
        assert_eq!(pos_pairs[0].2, asym_atom);

        // Positive 2: two packed operands eligible for both F16 and BF16 pair with side-specific views.
        let lhs_q4k = derive_recipes_for_device_spec_for_role(
            &q4k_fmt,
            &device_spec,
            None,
            MatrixOperandRole::LhsA,
        );
        let rhs_nvfp4 = derive_recipes_for_device_spec_for_role(
            &nvfp4_fmt,
            &device_spec,
            None,
            MatrixOperandRole::RhsB,
        );
        let packed_pairs = enumerate_compatible_mma_recipe_pairs(
            &lhs_q4k,
            &rhs_nvfp4,
            Some(MatrixElem::F16),
            Some(MatrixElem::BF16),
        );
        assert_eq!(packed_pairs.len(), 1);
        assert!(matches!(
            packed_pairs[0].0.view(),
            OperandView::SwarPacked {
                target: PackedFloat::F16x2,
                ..
            }
        ));
        assert_eq!(
            packed_pairs[0].1.view(),
            OperandView::NativeUnpack {
                from: NarrowCode::E2M1,
                to: PackedFloat::BF16x2,
            }
        );
    }

    #[test]
    fn synth_ctx_for_tensor_never_assumes_unproven_16b_alignment() {
        use crate::planning::region_compose::LayoutProvenanceFact;
        use seismic_operand::recipe::{StorageCapabilities, SubgroupContract, SubgroupOps};
        use seismic_operand::{
            DeviceCapabilities, DeviceSpec, DialectVersionFloor, HardExecutionLimits,
            OnChipHierarchySpec, PhysicalIdentity,
        };

        let device_spec = DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0x72; 16]),
            DeviceCapabilities {
                subgroup: SubgroupContract::GuaranteedFixed(32),
                subgroup_ops: SubgroupOps::FULL,
                matrix_atoms: vec![],
                packed_dots: vec![],
                storage: StorageCapabilities::default(),
                float_controls: Default::default(),
                execution_mode_edges: vec![],
            },
            HardExecutionLimits {
                max_threads_per_cta: 1024,
                max_subgroups_per_cta: None,
                max_local_size: [1024, 1024, 64],
                residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                    max_ctas_per_sm: 16,
                    max_warps_per_sm: 48,
                    max_regs_per_thread: 255,
                    max_regs_per_sm: 65_536,
                    reg_alloc_granularity: 8,
                }),
                max_smem_bytes_per_cta: 64 * 1024,
                max_static_smem_bytes_per_cta: 48 * 1024,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 4096,
                max_grid_dim: [65535, 65535, 65535],
                min_buffer_alignment_bytes: 256,
                supports_in_dispatch_host_poll: true,
            },
            DialectVersionFloor::CudaPtx {
                sm_arch: 86,
                ptx_major: 8,
                ptx_minor: 0,
            },
            OnChipHierarchySpec::default(),
        )
        .unwrap();

        let mut val_equiv = ValEquiv::default();
        // 1. Missing ValEquiv fact -> conservative 1-byte alignment (NEVER 16B).
        let missing_ctx =
            synth_ctx_for_tensor_device_spec(&device_spec, TensorId(10), 2, &val_equiv);
        assert_eq!(missing_ctx.origin_align_bytes, 1);

        // 2. Zero origin_align_bytes -> conservative 1-byte alignment (NEVER 16B).
        val_equiv.record_layout_fact(
            TensorId(11),
            LayoutProvenanceFact {
                contiguous: true,
                origin_align_bytes: 0,
                pitch_align_bytes: 0,
            },
        );
        let zero_ctx = synth_ctx_for_tensor_device_spec(&device_spec, TensorId(11), 2, &val_equiv);
        assert_eq!(zero_ctx.origin_align_bytes, 1);

        // 3. Unaligned 2D source (origin=16B, pitch=4B) -> effective alignment clamped to 4B, NEVER 16B.
        val_equiv.record_layout_fact(
            TensorId(12),
            LayoutProvenanceFact {
                contiguous: false,
                origin_align_bytes: 16,
                pitch_align_bytes: 4,
            },
        );
        let unaligned_pitch_ctx =
            synth_ctx_for_tensor_device_spec(&device_spec, TensorId(12), 2, &val_equiv);
        assert_eq!(unaligned_pitch_ctx.origin_align_bytes, 4);

        let f16_fmt = OperandFormat::from_registry_name("f16").unwrap();
        let recipes = synthesize_plane_access_recipes(
            &OperandFamilySpec::Contraction {
                format: f16_fmt,
                static_n: Some(64),
                static_k: Some(128),
            },
            &unaligned_pitch_ctx,
        );
        assert_eq!(recipes[0].align_proofs.origin_align_bytes, 4);
        assert!(
            recipes[0]
                .vector_candidates
                .iter()
                .all(|c| c.width_bytes <= 4),
            "4B-aligned source must not emit >4B vector loads, got: {:?}",
            recipes[0].vector_candidates
        );
    }

    #[test]
    fn mixed_only_and_integer_only_atoms_proposed_without_homogeneous_pre_gate() {
        let mixed_atom = MatrixAtomSpec {
            m: 16,
            n: 8,
            k: 16,
            a: MatrixElem::F16,
            b: MatrixElem::BF16,
            acc: MatrixElem::F32,
            scope: MatrixAtomScope::Subgroup,
            required_subgroup_size: Some(32),
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::ExplicitLaneMap,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: Some(MatrixOperandLoaderConstraint {
                min_align_bytes: 16,
                pitch_multiple_bytes: 16,
                allowed_mappings: vec![MatrixAddressMapping::RowMajor {
                    transpose_supported: false,
                }],
            }),
            loader_b: Some(MatrixOperandLoaderConstraint {
                min_align_bytes: 16,
                pitch_multiple_bytes: 32,
                allowed_mappings: vec![MatrixAddressMapping::RowMajor {
                    transpose_supported: false,
                }],
            }),
        };
        let s8_atom = MatrixAtomSpec {
            m: 16,
            n: 8,
            k: 32,
            a: MatrixElem::S8,
            b: MatrixElem::S8,
            acc: MatrixElem::S32,
            scope: MatrixAtomScope::Subgroup,
            required_subgroup_size: Some(32),
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::ExplicitLaneMap,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: None,
            loader_b: None,
        };
        let f16_homog_atom = MatrixAtomSpec {
            m: 16,
            n: 8,
            k: 16,
            a: MatrixElem::F16,
            b: MatrixElem::F16,
            acc: MatrixElem::F32,
            scope: MatrixAtomScope::Subgroup,
            required_subgroup_size: Some(32),
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::ExplicitLaneMap,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: None,
            loader_b: None,
        };

        let make_spec = |uuid: u8, atoms: Vec<MatrixAtomSpec>, storage_16bit: bool| {
            DeviceSpec::try_new(
                PhysicalIdentity::Uuid([uuid; 16]),
                DeviceCapabilities {
                    subgroup: SubgroupContract::GuaranteedFixed(32),
                    subgroup_ops: SubgroupOps::FULL,
                    matrix_atoms: atoms,
                    packed_dots: vec![],
                    storage: StorageCapabilities {
                        storage_buffer_16bit: storage_16bit,
                        ..StorageCapabilities::default()
                    },
                    float_controls: Default::default(),
                    execution_mode_edges: vec![],
                },
                HardExecutionLimits {
                    max_threads_per_cta: 1024,
                    max_subgroups_per_cta: None,
                    max_local_size: [1024, 1024, 64],
                    residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                        max_ctas_per_sm: 16,
                        max_warps_per_sm: 48,
                        max_regs_per_thread: 255,
                        max_regs_per_sm: 65_536,
                        reg_alloc_granularity: 8,
                    }),
                    max_smem_bytes_per_cta: 64 * 1024,
                    max_static_smem_bytes_per_cta: 48 * 1024,
                    reserved_smem_bytes_per_cta: 0,
                    max_param_bytes: 4096,
                    max_grid_dim: [65535, 65535, 65535],
                    min_buffer_alignment_bytes: 256,
                    supports_in_dispatch_host_poll: true,
                },
                DialectVersionFloor::CudaPtx {
                    sm_arch: 86,
                    ptx_major: 8,
                    ptx_minor: 0,
                },
                OnChipHierarchySpec::default(),
            )
            .unwrap()
        };

        let make_contract = |lhs_name: &str, rhs_name: &str| ContractSpec {
            domain: WorkDomainId(0),
            batch_axes: vec![],
            m_axes: vec![ContractAxis {
                axis: AxisId(0),
                extent: SymExpr::Const(128),
            }],
            n_axes: vec![ContractAxis {
                axis: AxisId(1),
                extent: SymExpr::Const(256),
            }],
            k_axes: vec![ContractAxis {
                axis: AxisId(2),
                extent: SymExpr::Const(256),
            }],
            lhs: ContractOperand {
                tensor: TensorId(0),
                use_repr: OperandFormat::from_registry_name(lhs_name).unwrap().repr(),
                access_map: vec![PureExpr::Axis(AxisId(0)), PureExpr::Axis(AxisId(2))],
                aux_planes: vec![],
                input_transform: None,
                exact_floor: false,
            },
            rhs: ContractOperand {
                tensor: TensorId(1),
                use_repr: OperandFormat::from_registry_name(rhs_name).unwrap().repr(),
                access_map: vec![PureExpr::Axis(AxisId(1)), PureExpr::Axis(AxisId(2))],
                aux_planes: vec![],
                input_transform: None,
                exact_floor: false,
            },
            accum_dtype: DType::F32,
            outputs: vec![(ValId(0), DType::F32)],
            epilogue: None,
            precision_target: Some(ObservableTarget::result(0)),
            exact_floor: false,
        };

        let precision = PrecisionContract::default();
        let exact_floors = ExactFloorSet::default();
        let provenance = DeclaredProvenance::default();
        let val_equiv = ValEquiv::default();

        let extract_mma = |res: &ContractFrontierResult| {
            res.frontier
                .alternatives
                .iter()
                .map(|&id| res.frontier.arena.get(id))
                .filter(|a| {
                    matches!(
                        a.alternative.payload,
                        TypedOpExecutionPayload::ContractMap(
                            ContractMapPayload::ContractTensorCoreMma { .. }
                        )
                    )
                })
                .map(|a| {
                    (
                        a.alternative.payload.clone(),
                        a.alternative.proof_obligations.clone(),
                        a.alternative.bind_requirements.clone(),
                        a.alternative.eligibility.clone(),
                        a.alternative.physical_spec.id.clone(),
                    )
                })
                .collect::<Vec<_>>()
        };

        // 1. Mixed-only (A=F16, B=BF16) device with (F16, BF16) inputs MUST propose the legal
        //    mixed matrix alternative without needing any homogeneous atom.
        let mixed_contract = make_contract("f16", "bf16");
        let mixed_req = ContractProviderRequest {
            guards: &[],
            contract_axes: &Default::default(),
            admit_quantized_act_i8: false,
            origin: "mixed_only_test",
            spec: &mixed_contract,
            precision: &precision,
            exact_floors: &exact_floors,
            provenance: &provenance,
            range_proof: NarrowingRangeProof::default(),
            lhs_storage: None,
            rhs_storage: None,
            output: None,
        };
        let mixed_only_spec = make_spec(0x81, vec![mixed_atom.clone()], true);
        let mixed_only_ctx = ProviderPlanContext {
            device: &mixed_only_spec,
            val_equiv: &val_equiv,
            is_prefill: true,
            exact_precision: false,
        };
        let res_mixed_only = propose_contract_frontier_for_device_spec(
            &mixed_only_ctx,
            &mixed_only_spec,
            None,
            &mixed_req,
        )
        .expect("mixed-only device must build frontier");
        let mma_mixed_only = extract_mma(&res_mixed_only);
        assert!(!mma_mixed_only.is_empty(), "missing mixed F16 x BF16 matrix alternatives");
        for (payload, proofs, ..) in &mma_mixed_only {
            match payload {
                TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractTensorCoreMma {
                    realization,
                    ..
                }) => {
                    assert_eq!(realization.tile_pipeline.mma, mixed_atom);
                    assert_eq!(
                        realization.a_recipe.view(),
                        OperandView::DirectNative(MatrixElem::F16)
                    );
                    assert_eq!(
                        realization.b_recipe.view(),
                        OperandView::DirectNative(MatrixElem::BF16)
                    );
                    let tp = &realization.tile_pipeline;
                    for (tensor, load, align_bytes) in [
                        (TensorId(0), &tp.a_load, 16),
                        (TensorId(1), &tp.b_load, 32),
                    ] {
                        assert_eq!(
                            proofs.contains(&ProofObligation::AlignedStride {
                                origin: "mixed_only_test".to_string(), tensor, axis: 0, align_bytes,
                            }),
                            matches!(load, TileAsyncLoadKind::DirectDeviceTensor { .. }),
                        );
                    }
                }
                other => panic!("expected ContractTensorCoreMma, got {other:?}"),
            }
        }

        // 2. Adding an irrelevant homogeneous atom (S8xS8->S32 or F16xF16->F32) MUST yield
        //    the EXACT same legal mixed alternative with identical obligations.
        for (uuid, extra_atom) in [(0x82, s8_atom.clone()), (0x83, f16_homog_atom)] {
            let spec_with_extra = make_spec(uuid, vec![extra_atom, mixed_atom.clone()], true);
            let ctx_with_extra = ProviderPlanContext {
                device: &spec_with_extra,
                val_equiv: &val_equiv,
                is_prefill: true,
                exact_precision: false,
            };
            let res_with_extra = propose_contract_frontier_for_device_spec(
                &ctx_with_extra,
                &spec_with_extra,
                None,
                &mixed_req,
            )
            .expect("mixed + irrelevant homogeneous atom must build frontier");
            let mma_with_extra = extract_mma(&res_with_extra);
            assert_eq!(
                mma_with_extra, mma_mixed_only,
                "adding/removing an irrelevant homogeneous atom must never toggle or alter the mixed path"
            );
        }

        // 3. Integer-only (S8xS8->S32) device (with NO F16/BF16 atoms and storage_buffer_16bit=false)
        //    MUST propose its legal integer matrix alternative.
        let int8_contract = make_contract("f32", "gguf_q8_0");
        let int8_req = ContractProviderRequest {
            guards: &[],
            contract_axes: &Default::default(),
            admit_quantized_act_i8: true,
            origin: "int8_only_test",
            spec: &int8_contract,
            precision: &precision,
            exact_floors: &exact_floors,
            provenance: &provenance,
            range_proof: NarrowingRangeProof::default(),
            lhs_storage: None,
            rhs_storage: None,
            output: None,
        };
        let int8_only_spec = make_spec(0x84, vec![s8_atom.clone()], false);
        let int8_only_ctx = ProviderPlanContext {
            device: &int8_only_spec,
            val_equiv: &val_equiv,
            is_prefill: true,
            exact_precision: false,
        };
        let res_int8_only = propose_contract_frontier_for_device_spec(
            &int8_only_ctx,
            &int8_only_spec,
            None,
            &int8_req,
        )
        .expect("integer-only device must build frontier");
        let mma_int8_only = extract_mma(&res_int8_only);
        assert!(
            !mma_int8_only.is_empty(),
            "missing i8 group fold: {:?}", res_int8_only.frontier.rejected_reasons
        );
        match &mma_int8_only[0].0 {
            TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractTensorCoreMma {
                mma_target,
                realization,
                ..
            }) => {
                assert_eq!(*mma_target, NarrowingTarget::I8);
                assert_eq!(realization.tile_pipeline.mma, s8_atom);
                assert_eq!(
                    realization.a_recipe.view(),
                    OperandView::QuantizeActivationI8
                );
                assert_eq!(
                    realization.b_recipe.view(),
                    OperandView::DirectNative(MatrixElem::S8)
                );
                assert!(
                    matches!(
                        realization.tile_pipeline.b_dequant,
                        InlineDequantStage::QuantizedInt8GroupFold { group_elems: 32, .. }
                    ),
                    "F32 demand on S8xS8->S32 must carry proven QuantizedInt8GroupFold, got {:?}",
                    realization.tile_pipeline.b_dequant
                );
            }
            other => panic!("expected ContractTensorCoreMma for S8xS8->S32, got {other:?}"),
        }

        // A plain signed dot device can compete without a matrix atom.
        use seismic_operand::recipe::{PackedDotSignMode, PackedDotSpec};
        let (id, mut caps, limits, dialect, hierarchy) = int8_only_spec.clone().into_parts();
        caps.matrix_atoms.clear();
        caps.packed_dots.push(PackedDotSpec {
            lanes_per_acc: 4, input_bits: 8, intermediate_bits: 32, acc_bits: 32,
            saturates_intermediate: false, saturates_acc: false,
            packed_4x8_input: true, hardware_accelerated: true,
            sign_modes: vec![PackedDotSignMode::SignedSigned],
        });
        let dot_device = DeviceSpec::try_new(id, caps, limits, dialect, hierarchy).unwrap();
        let dot_ctx = ProviderPlanContext { device: &dot_device, ..int8_only_ctx };
        let strict_dot = PrecisionContract::relative_rms(1.0e-4).unwrap();
        for rhs in ["gguf_q8_0", "q8g32s@rows16", "q4k@mma16"] {
            let operands = make_contract("f32", rhs);
            for (contract, legal) in [(&precision, true), (&strict_dot, false), (&PrecisionContract::Exact, false)] {
                let request = ContractProviderRequest {
                    spec: &operands, admit_quantized_act_i8: false, precision: contract, ..int8_req.clone()
                };
                let result = propose_contract_frontier_for_device_spec(
                    &dot_ctx, &dot_device, None, &request,
                ).unwrap();
                let mut alternatives = [false; 2];
                for entry in result.frontier.entries() {
                    let TypedOpExecutionPayload::ContractMap(
                        ContractMapPayload::ContractMultiRowWarp { realization, .. },
                    ) = &entry.alternative.payload else { continue };
                    let selected = realization.a_recipe.view() == OperandView::QuantizeActivationI8;
                    alternatives[usize::from(selected)] = true;
                    if selected {
                        assert!(realization.mrw_mapping.tile_m <= 4);
                        assert!(
                            !entry.alternative.physical_spec.instruction_demand.unresolved.contains(MissingServiceRates::SCALAR),
                            "calibrated GPU subwarp Q8 must clear SCALAR gap"
                        );
                    }
                }
                let expected = legal && rhs != "q4k@mma16";
                let expect_mrw = !contract.is_exact();
                assert_eq!(alternatives, [expect_mrw, expected], "{rhs}: {:?}", result.frontier.rejected_reasons);
            }
        }

        // A stored packed input and an arbitrary integer accumulator cannot
        // implement the dense A + scaled B pipeline. Nor can the caller opt
        // a strict observable into a transform with a larger noise floor.
        let packed_a = make_contract("gguf_q8_0", "gguf_q8_0");
        let mut i32_contract = int8_contract.clone();
        i32_contract.accum_dtype = DType::I32;
        i32_contract.outputs = vec![(ValId(0), DType::I32)];
        let strict = PrecisionContract::relative_rms(1.0e-4).unwrap();
        let mixed = PrecisionContract::try_per_observable(
            seismic_lang::precision::PrecisionBound::fidelity_margin_default(),
            [(ObservableTarget::result(1), vec![seismic_lang::precision::PrecisionBound::Exact])],
        ).unwrap();
        let unrelated_exact = ContractProviderRequest { precision: &mixed, ..int8_req.clone() };
        assert!(!extract_mma(&propose_contract_frontier_for_device_spec(
            &int8_only_ctx, &int8_only_spec, None, &unrelated_exact,
        ).unwrap()).is_empty());
        for request in [
            ContractProviderRequest { spec: &packed_a, ..int8_req.clone() },
            ContractProviderRequest { spec: &i32_contract, ..int8_req.clone() },
            ContractProviderRequest { precision: &strict, ..int8_req.clone() },
            ContractProviderRequest { precision: &PrecisionContract::Exact, ..int8_req.clone() },
        ] {
            let result = propose_contract_frontier_for_device_spec(
                &int8_only_ctx, &int8_only_spec, None, &request,
            ).unwrap();
            assert!(extract_mma(&result).is_empty());
        }
    }

    #[test]
    fn contraction_map_derives_rank3_batched_and_flattened_k_metadata() {
        use seismic_loop_ir::compute::ContractOperand;
        use seismic_loop_ir::{ValId, WorkDomainId};

        let bf16_repr = OperandFormat::from_registry_name("bf16").unwrap().repr();
        let logical_m = SymExpr::Const(32);
        let logical_n = SymExpr::Const(64);
        let logical_k = SymExpr::Const(128);

        // 1. Flattened-K 3x2 contraction: A[M, Q, W] x B[N, K].
        let flat_k_spec = ContractSpec {
            domain: WorkDomainId(0),
            batch_axes: vec![],
            m_axes: vec![ContractAxis {
                axis: AxisId(0),
                extent: SymExpr::Const(32),
            }],
            n_axes: vec![ContractAxis {
                axis: AxisId(1),
                extent: SymExpr::Const(64),
            }],
            k_axes: vec![
                ContractAxis {
                    axis: AxisId(2),
                    extent: SymExpr::Const(4),
                },
                ContractAxis {
                    axis: AxisId(3),
                    extent: SymExpr::Const(32),
                },
            ],
            lhs: ContractOperand {
                tensor: TensorId(0),
                access_map: vec![
                    PureExpr::Axis(AxisId(0)),
                    PureExpr::Axis(AxisId(2)),
                    PureExpr::Axis(AxisId(3)),
                ],
                use_repr: bf16_repr,
                input_transform: None,
                exact_floor: false,
                aux_planes: vec![],
            },
            rhs: ContractOperand {
                tensor: TensorId(1),
                access_map: vec![PureExpr::Axis(AxisId(1)), PureExpr::Axis(AxisId(2))],
                use_repr: bf16_repr,
                input_transform: None,
                exact_floor: false,
                aux_planes: vec![],
            },
            accum_dtype: DType::F32,
            outputs: vec![(ValId(0), DType::F32)],
            epilogue: None,
            exact_floor: false,
            precision_target: Some(ObservableTarget::result(0)),
        };
        let flat_map = derive_contraction_map_for_spec(
            &flat_k_spec,
            3,
            2,
            false,
            true,
            &logical_m,
            &logical_n,
            &logical_k,
        )
        .expect("flattened-K 3x2 must derive ContractionMap");
        assert!(flat_map.a_is_reshaped_rank3);
        assert_eq!(flat_map.a_physical_k, None);
        assert_eq!(flat_map.b_physical_n_axis, Some(0));
        assert_eq!(flat_map.batched_rank3, None);

        // Flat storage alone cannot justify discarding the original
        // coordinate expression. A missing inner coordinate or wrong pitch
        // silently rereads the wrong values.
        let facts = ValEquiv::default();
        assert!(!dense_vector_coordinates(&flat_k_spec, &flat_map, &facts));
        for pitch in [31, 32, 33] {
            let mut indexed = flat_k_spec.clone();
            indexed.rhs.access_map[1] = PureExpr::Binary {
                op: seismic_loop_ir::PureBinaryOp::Add,
                lhs: Box::new(PureExpr::Binary {
                    op: seismic_loop_ir::PureBinaryOp::Mul,
                    lhs: Box::new(PureExpr::Axis(AxisId(2))),
                    rhs: Box::new(PureExpr::Const(
                        seismic_lang::reference_math::ReferenceScalar::U32(pitch),
                    )),
                    dtype: DType::U32,
                }),
                rhs: Box::new(PureExpr::Axis(AxisId(3))),
                dtype: DType::U32,
            };
            assert_eq!(dense_vector_coordinates(&indexed, &flat_map, &facts), pitch == 32);
        }

        // Two argument roles may share the same tensor but use different
        // translations. A translation depending on K cannot be hoisted.
        let mut translated = flat_k_spec.clone();
        translated.k_axes.truncate(1);
        translated.k_axes[0].extent = logical_k.clone();
        translated.lhs.access_map.truncate(2);
        translated.rhs.tensor = translated.lhs.tensor;
        let add = |offset| PureExpr::Binary {
            op: seismic_loop_ir::PureBinaryOp::Add,
            lhs: Box::new(offset),
            rhs: Box::new(PureExpr::Axis(AxisId(1))),
            dtype: DType::U32,
        };
        let matrix = |spec: &ContractSpec| derive_contraction_map_for_spec(
            spec, 2, 2, false, false, &logical_m, &logical_n, &logical_k,
        );
        let shift = PureExpr::Const(seismic_lang::reference_math::ReferenceScalar::U32(8));
        translated.rhs.access_map[0] = add(shift.clone());
        let origins = matrix(&translated).unwrap().origins.unwrap();
        assert_eq!(origins.b_row, Some(shift));
        assert_eq!(origins.a_row, None);
        translated.rhs.access_map[0] = add(PureExpr::Axis(AxisId(2)));
        assert!(matrix(&translated).is_err());

        // 2. Batched rank-3 contraction: A[M, G, K] x B[G, N, K] -> C[M, G, N].
        let batched_spec = ContractSpec {
            domain: WorkDomainId(0),
            batch_axes: vec![ContractAxis {
                axis: AxisId(10),
                extent: SymExpr::Const(8),
            }],
            m_axes: vec![ContractAxis {
                axis: AxisId(11),
                extent: SymExpr::Const(32),
            }],
            n_axes: vec![ContractAxis {
                axis: AxisId(12),
                extent: SymExpr::Const(64),
            }],
            k_axes: vec![ContractAxis {
                axis: AxisId(13),
                extent: SymExpr::Const(128),
            }],
            lhs: ContractOperand {
                tensor: TensorId(2),
                access_map: vec![
                    PureExpr::Axis(AxisId(11)),
                    PureExpr::Axis(AxisId(10)),
                    PureExpr::Axis(AxisId(13)),
                ],
                use_repr: bf16_repr,
                input_transform: None,
                exact_floor: false,
                aux_planes: vec![],
            },
            rhs: ContractOperand {
                tensor: TensorId(3),
                access_map: vec![
                    PureExpr::Axis(AxisId(10)),
                    PureExpr::Axis(AxisId(12)),
                    PureExpr::Axis(AxisId(13)),
                ],
                use_repr: bf16_repr,
                input_transform: None,
                exact_floor: false,
                aux_planes: vec![],
            },
            accum_dtype: DType::F32,
            outputs: vec![(ValId(1), DType::F32)],
            epilogue: None,
            exact_floor: false,
            precision_target: Some(ObservableTarget::result(0)),
        };
        let batched_map = derive_contraction_map_for_spec(
            &batched_spec,
            3,
            3,
            true,
            false,
            &logical_m,
            &logical_n,
            &logical_k,
        )
        .expect("batched rank-3 must derive ContractionMap");
        assert!(!batched_map.a_is_reshaped_rank3);
        assert_eq!(batched_map.b_physical_n_axis, Some(1));
        assert_eq!(
            batched_map.a_physical_m,
            Some(SymExpr::Extent {
                tensor: batched_spec.lhs.tensor,
                axis: 0,
            })
        );
        assert_eq!(
            batched_map.b_physical_n,
            Some(SymExpr::Extent {
                tensor: batched_spec.rhs.tensor,
                axis: 1,
            })
        );
        assert_eq!(
            batched_map.b_physical_k,
            Some(SymExpr::Extent {
                tensor: batched_spec.rhs.tensor,
                axis: 2,
            })
        );
        assert_eq!(
            batched_map.batched_rank3,
            Some(BatchedRank3ContractLayout {
                batch_axis: AxisId(10),
                a_group_axis: 1,
                b_group_axis: 0,
                c_group_axis: 1,
                b_group_expr: None,
                cta_guards: vec![],
            })
        );

        let mut indirect = batched_spec.clone();
        indirect.rhs.access_map.swap(0, 1);
        let grouped_map = |spec: &ContractSpec| derive_contraction_map_for_spec(
            spec, 3, 3, true, false, &logical_m, &logical_n, &logical_k,
        );
        let selector = PureExpr::Val(ValId(7));
        indirect.rhs.access_map[1] = selector.clone();
        let map = grouped_map(&indirect).unwrap();
        assert_eq!(map.b_physical_n_axis, Some(0));
        let group = map.batched_rank3.unwrap();
        assert_eq!(group.b_group_axis, 1);
        assert_eq!(group.b_group_expr, Some(selector));
        for axis in [11, 12, 13] {
            indirect.rhs.access_map[1] = PureExpr::Axis(AxisId(axis));
            assert!(grouped_map(&indirect).is_err());
        }
        indirect.rhs.access_map.swap(1, 2);
        indirect.rhs.access_map[1] = PureExpr::Axis(AxisId(10));
        indirect.rhs.access_map[2] = PureExpr::Axis(AxisId(11));
        assert!(grouped_map(&indirect).is_err());

        // A transposed source changes input addressing alone. A planner that
        // copies the group coordinate from A aliases different output rows.
        let mut group_major = batched_spec;
        group_major.lhs.access_map.swap(0, 1);
        let layout = derive_contraction_map_for_spec(
            &group_major,
            3,
            3,
            true,
            false,
            &logical_m,
            &logical_n,
            &logical_k,
        )
        .unwrap()
        .batched_rank3
        .unwrap();
        assert_eq!((layout.a_group_axis, layout.a_m_axis()), (0, 1));
        assert_eq!((layout.c_group_axis, layout.c_m_axis()), (1, 0));
    }

    #[test]
    fn mma_smem_layout_matches_resident_code_scale_slots_and_full_epilogue_c() {
        use seismic_loop_ir::compute::ContractOperand;
        use seismic_loop_ir::{ValId, WorkDomainId};
        use seismic_operand::device_spec::{
            DeviceCapabilities, HardExecutionLimits, OnChipHierarchySpec, PhysicalIdentity,
        };
        use seismic_operand::recipe::{
            MatrixAtomScope, MatrixAtomSpec, MatrixLayoutTransparency, StorageCapabilities,
            SubgroupContract, SubgroupOps,
        };

        let bf16_repr = OperandFormat::from_registry_name("bf16").unwrap().repr();
        let resident_b_repr = OperandFormat::from_registry_name("nvfp4g16@rows16")
            .unwrap()
            .repr();
        let bf16_atom = MatrixAtomSpec::new_dense(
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
        let device_spec = DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0x99; 16]),
            DeviceCapabilities {
                subgroup: SubgroupContract::GuaranteedFixed(32),
                subgroup_ops: SubgroupOps::FULL,
                matrix_atoms: vec![bf16_atom],
                packed_dots: vec![],
                storage: StorageCapabilities {
                    storage_buffer_16bit: true,
                    ..StorageCapabilities::default()
                },
                float_controls: Default::default(),
                execution_mode_edges: vec![],
            },
            HardExecutionLimits {
                max_threads_per_cta: 1024,
                max_subgroups_per_cta: None,
                max_local_size: [1024, 1024, 64],
                residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                    max_ctas_per_sm: 16,
                    max_warps_per_sm: 48,
                    max_regs_per_thread: 255,
                    max_regs_per_sm: 65_536,
                    reg_alloc_granularity: 8,
                }),
                max_smem_bytes_per_cta: 96 * 1024,
                max_static_smem_bytes_per_cta: 48 * 1024,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 4096,
                max_grid_dim: [65535, 65535, 65535],
                min_buffer_alignment_bytes: 256,
                supports_in_dispatch_host_poll: true,
            },
            DialectVersionFloor::CudaPtx {
                sm_arch: 120,
                ptx_major: 8,
                ptx_minor: 7,
            },
            OnChipHierarchySpec::default(),
        )
        .unwrap();

        let spec = ContractSpec {
            domain: WorkDomainId(0),
            batch_axes: vec![],
            m_axes: vec![ContractAxis {
                axis: AxisId(0),
                extent: SymExpr::Const(64),
            }],
            n_axes: vec![ContractAxis {
                axis: AxisId(1),
                extent: SymExpr::Const(128),
            }],
            k_axes: vec![ContractAxis {
                axis: AxisId(2),
                extent: SymExpr::Const(256),
            }],
            lhs: ContractOperand {
                tensor: TensorId(0),
                access_map: vec![PureExpr::Axis(AxisId(0)), PureExpr::Axis(AxisId(2))],
                use_repr: bf16_repr,
                input_transform: None,
                exact_floor: false,
                aux_planes: vec![],
            },
            rhs: ContractOperand {
                tensor: TensorId(1),
                access_map: vec![PureExpr::Axis(AxisId(1)), PureExpr::Axis(AxisId(2))],
                use_repr: resident_b_repr,
                input_transform: None,
                exact_floor: false,
                aux_planes: vec![],
            },
            accum_dtype: DType::F32,
            outputs: vec![(ValId(0), DType::F32)],
            epilogue: None,
            exact_floor: false,
            precision_target: Some(ObservableTarget::result(0)),
        };
        let precision = PrecisionContract::default_fidelity_margin();
        let exact_floors = ExactFloorSet::default();
        let provenance = DeclaredProvenance::default();
        let val_equiv = ValEquiv::default();
        let ctx = ProviderPlanContext {
            device: &device_spec,
            val_equiv: &val_equiv,
            is_prefill: true,
            exact_precision: false,
        };
        let req = ContractProviderRequest {
            guards: &[],
            contract_axes: &Default::default(),
            admit_quantized_act_i8: false,
            origin: "resident_smem_parity",
            spec: &spec,
            precision: &precision,
            exact_floors: &exact_floors,
            provenance: &provenance,
            range_proof: NarrowingRangeProof::default(),
            lhs_storage: None,
            rhs_storage: None,
            output: None,
        };
        // The dense atom decodes packed values into bank-padded BF16
        // before consumption. Its source scales never occupy a stage.
        let decoded = propose_contract_frontier_for_device_spec(&ctx, &device_spec, None, &req)
            .expect("BF16 × nvfp4g16@rows16");
        let mut checked = false;
        for entry in decoded.frontier.entries() {
            let TypedOpExecutionPayload::ContractMap(
                ContractMapPayload::ContractTensorCoreMma { realization, .. },
            ) = &entry.alternative.payload else { continue };
            let tp = &realization.tile_pipeline;
            let InlineDequantStage::SwarToSmem { padded_row_stride_bytes, .. } = tp.b_dequant
                else { continue };
            let slots = &tp.smem_layout.allocations;
            let stages = u32::from(tp.stage_count);
            for (id, rows, stride) in [
                (SMEM_SLOT_PIPELINE_A_CODE, tp.tile_m, crate::bank_conflict_padded_stride(tp.tile_k * 2)),
                (SMEM_SLOT_PIPELINE_B_CODE, tp.tile_n, padded_row_stride_bytes),
            ] {
                let slot = slots.iter().find(|a| a.id == id).unwrap();
                assert_eq!(slot.byte_len, stages * rows * stride);
            }
            assert!(!slots.iter().any(|a| a.id == SMEM_SLOT_MMA_STAGE_B_SCALE));
            checked = true;
        }
        assert!(checked, "{:?}", decoded.frontier.rejected_reasons);

        // A group-major MoE packet preserves adjacent N rows. In a
        // column-major bank an expert selector separates those rows.
        for (name, grouped) in [("q4k@mma16", None), ("q8g32s@mma16", None),
            ("q8g32s@mma16", Some(0)), ("q8g32s@mma16", Some(1))] {
            let mut packet = spec.clone();
            packet.rhs.use_repr = OperandFormat::from_registry_name(name).unwrap().repr();
            if let Some(group_axis) = grouped {
                packet.batch_axes.push(ContractAxis { axis: AxisId(3), extent: SymExpr::Const(8) });
                packet.lhs.access_map.insert(1, PureExpr::Axis(AxisId(3)));
                packet.rhs.access_map.insert(group_axis, PureExpr::Val(ValId(7)));
            }
            let packet_req = ContractProviderRequest { spec: &packet, ..req.clone() };
            let result = propose_contract_frontier_for_device_spec(&ctx, &device_spec, None, &packet_req).unwrap();
            let mut placements = [false; 2];
            for entry in result.frontier.entries() {
                let TypedOpExecutionPayload::ContractMap(
                    ContractMapPayload::ContractTensorCoreMma { realization, .. },
                ) = &entry.alternative.payload else { continue };
                let tp = &realization.tile_pipeline;
                match tp.b_dequant {
                    InlineDequantStage::SwarToSmem { .. } => placements[0] = true,
                    InlineDequantStage::SwarToReg { .. } => {
                        assert!(!tp.smem_layout.allocations.iter().any(|a| a.id == SMEM_SLOT_PIPELINE_B_CODE));
                        placements[1] = true;
                    }
                    _ => {}
                }
            }
            assert_eq!(placements, [true, grouped != Some(1)], "{name}/{grouped:?}: {:?}", result.frontier.rejected_reasons);
        }

        // Native block-scaled MMA consumes resident codes and scales
        // separately on both sides, retaining the full FP32 output tile.
        use seismic_operand::recipe::{MatrixScaleFormat, MatrixScaleSupport};
        let (id, mut caps, limits, dialect, hierarchy) = device_spec.clone().into_parts();
        let atom = &mut caps.matrix_atoms[0];
        atom.a = MatrixElem::NvFp4;
        atom.b = MatrixElem::NvFp4;
        atom.k = 64;
        atom.scale_support = MatrixScaleSupport::BlockScaled {
            group_elems: 16,
            scale_vec_factor: 4,
            scale_format: MatrixScaleFormat::Ue4m3,
        };
        let native = DeviceSpec::try_new(id, caps, limits, dialect, hierarchy).unwrap();
        let mut packed = spec.clone();
        let repr = OperandFormat::from_registry_name("nvfp4g16a4@mma16").unwrap().repr();
        packed.lhs.use_repr = repr.clone();
        packed.rhs.use_repr = repr;
        let req = ContractProviderRequest { spec: &packed, ..req };
        let ctx = ProviderPlanContext { device: &native, ..ctx };
        let result = propose_contract_frontier_for_device_spec(&ctx, &native, None, &req).unwrap();
        let mut checked = false;
        for entry in result.frontier.entries() {
            let TypedOpExecutionPayload::ContractMap(
                ContractMapPayload::ContractTensorCoreMma { realization, .. },
            ) = &entry.alternative.payload else { continue };
            let tp = &realization.tile_pipeline;
            let slots = &tp.smem_layout.allocations;
            for id in [
                SMEM_SLOT_MMA_STAGE_A_CODE, SMEM_SLOT_MMA_STAGE_A_SCALE,
                SMEM_SLOT_MMA_STAGE_B_CODE, SMEM_SLOT_MMA_STAGE_B_SCALE,
            ] {
                assert!(slots.iter().any(|a| a.id == id && a.byte_len > 0), "{id}: {slots:?}");
            }
            assert!(!slots.iter().any(|a| a.id == SMEM_SLOT_MMA_STAGE_A || a.id == SMEM_SLOT_MMA_STAGE_B));
            let ep = slots.iter().find(|a| a.id == SMEM_SLOT_MMA_EPILOGUE_C).unwrap();
            assert_eq!(ep.byte_len, tp.tile_m * tp.tile_n * 4);
            checked = true;
        }
        assert!(checked, "{:?}", result.frontier.rejected_reasons);
        assert!(result.frontier.entries().all(|e| !matches!(
            e.alternative.payload,
            TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractMultiRowWarp { .. })
        )));

        // A dense activation has no native scale plane. Online conversion
        // must be selected explicitly, and remains subject to the observable.
        let mut online = packed.clone();
        online.lhs.use_repr = OperandFormat::from_registry_name("f16").unwrap().repr();
        for (bound, expected) in [(0.1, true), (1.0e-4, false)] {
            let precision = PrecisionContract::relative_rms(bound).unwrap();
            let online_req = ContractProviderRequest {
                spec: &online, precision: &precision, ..req.clone()
            };
            let result = propose_contract_frontier_for_device_spec(&ctx, &native, None, &online_req).unwrap();
            let admitted = result.frontier.entries().any(|entry| {
                let TypedOpExecutionPayload::ContractMap(
                    ContractMapPayload::ContractTensorCoreMma { realization, .. },
                ) = &entry.alternative.payload else { return false };
                let pipeline = &realization.tile_pipeline;
                let scales = pipeline.smem_layout.allocations.iter()
                    .find(|slot| slot.id == SMEM_SLOT_PIPELINE_A_SCALE)
                    .expect("online conversion needs the activation row scales");
                assert_eq!(scales.byte_len, pipeline.tile_m * 4);
                assert_eq!(realization.a_recipe.view(), OperandView::QuantizeActivationNvFp4);
                assert_eq!(realization.b_recipe.view(), OperandView::DirectNative(MatrixElem::NvFp4));
                true
            });
            assert_eq!(admitted, expected, "{:?}", result.frontier.rejected_reasons);
        }

        // A packed fragment cannot gather interleaved groups. Each side
        // must preserve the packet's 16 adjacent physical rows.
        for (a_axis, b_axis) in [(0, 0), (1, 0), (0, 1)] {
            let mut grouped = packed.clone();
            let group = AxisId(3);
            grouped.batch_axes.push(ContractAxis { axis: group, extent: SymExpr::Const(2) });
            grouped.lhs.access_map.insert(a_axis, PureExpr::Axis(group));
            grouped.rhs.access_map.insert(b_axis, PureExpr::Axis(group));
            let grouped_req = ContractProviderRequest { spec: &grouped, ..req.clone() };
            let result = propose_contract_frontier_for_device_spec(
                &ctx, &native, None, &grouped_req,
            ).unwrap();
            let admitted = result.frontier.entries().any(|e| matches!(
                e.alternative.payload,
                TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractTensorCoreMma { .. })
            ));
            assert_eq!(admitted, (a_axis, b_axis) == (0, 0), "{:?}", result.frontier.rejected_reasons);
        }
    }

    #[test]
    fn mzpz89_s32_accumulator_admission_requires_proven_fold_or_i32_demand() {
        // 1. Dense S8 x S8 -> S32 with F32 demand and NO fold (`b_dequant = None`)
        //    MUST be rejected (never wholesale S32 substitution for F32 demand).
        assert!(
            !mma_accumulator_admitted(DType::F32, MatrixElem::S32, &InlineDequantStage::None),
            "bare b_dequant=None must never admit S32 accumulator for F32 demand"
        );
        assert!(
            !mma_accumulator_admitted(
                DType::F32,
                MatrixElem::S32,
                &InlineDequantStage::SwarToSmem {
                    target_mma_elem: MatrixElem::F16,
                    group_elems: 32,
                    has_min_bias: false,
                    padded_row_stride_bytes: 64,
                },
            ),
            "non-QuantizedInt8GroupFold stage must never admit S32 accumulator for F32 demand"
        );

        // 2. QuantizedInt8GroupFold exceeding the S32/i23 bound MUST be rejected for F32.
        assert!(
            !mma_accumulator_admitted(
                DType::F32,
                MatrixElem::S32,
                &InlineDequantStage::QuantizedInt8GroupFold {
                    group_elems: 256,
                    code_multiplier: 1,
                    has_min_bias: false,
                    s32_fold_in_registers: false,
                    padded_row_stride_bytes: 272,
                },
            ),
            "CTA-staged QuantizedInt8GroupFold exceeding i23 bound (256*128*128 >= 2^22) must be rejected"
        );

        // 3. Genuine scaled q8 fold within bounds MUST be admitted for F32 demand.
        assert!(
            mma_accumulator_admitted(
                DType::F32,
                MatrixElem::S32,
                &InlineDequantStage::QuantizedInt8GroupFold {
                    group_elems: 32,
                    code_multiplier: 1,
                    has_min_bias: false,
                    s32_fold_in_registers: true,
                    padded_row_stride_bytes: 48,
                },
            ),
            "proven bounded QuantizedInt8GroupFold must admit S32 accumulator for F32 demand"
        );

        // 4. Integer-only I32/U32 demand MUST be admitted directly with b_dequant = None.
        assert!(
            mma_accumulator_admitted(DType::I32, MatrixElem::S32, &InlineDequantStage::None),
            "integer-only I32 demand must admit S32 accumulator without F32 fold"
        );
        assert!(
            mma_accumulator_admitted(DType::U32, MatrixElem::S32, &InlineDequantStage::None),
            "integer-only U32 demand must admit S32 accumulator without F32 fold"
        );
    }

    #[test]
    fn apple10_explicit_lane_map_and_nax_use_required_staging() {
        use crate::{
            metal_mma_uses_nax, mma_subgroup_stage_smem_bytes,
        };
        use seismic_operand::{
            DeviceCapabilities, DialectVersionFloor,
            HardExecutionLimits, MatrixAtomScope, MatrixAtomSpec, MatrixElem,
            MatrixLayoutTransparency, MatrixScaleSupport, OnChipHierarchySpec, OperandFormat,
            PhysicalIdentity, StorageCapabilities, SubgroupContract, SubgroupOps,
        };

        let sg_8x8_atom = MatrixAtomSpec {
            m: 8,
            n: 8,
            k: 8,
            a: MatrixElem::F16,
            b: MatrixElem::F16,
            acc: MatrixElem::F32,
            scope: MatrixAtomScope::Subgroup,
            required_subgroup_size: Some(32),
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::ExplicitLaneMap,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: None,
            loader_b: None,
        };
        let nax_32x32_atom = MatrixAtomSpec {
            m: 32,
            n: 32,
            k: 32,
            a: MatrixElem::F16,
            b: MatrixElem::F16,
            acc: MatrixElem::F32,
            scope: MatrixAtomScope::Subgroup,
            required_subgroup_size: Some(32),
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::OpaqueCooperative,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: None,
            loader_b: None,
        };

        let apple10_floor = DialectVersionFloor::MetalMsl {
            gpu_family: 10,
            msl_major: 4,
            msl_minor: 0,
        };
        assert!(
            !metal_mma_uses_nax(apple10_floor, &sg_8x8_atom),
            "Apple10 Metal 4.0 ExplicitLaneMap 8x8 must resolve to simdgroup_matrix, not NAX"
        );
        assert!(
            metal_mma_uses_nax(apple10_floor, &nax_32x32_atom),
            "Apple10 Metal 4.0 OpaqueCooperative 32x32x32 must resolve to NAX"
        );

        let make_apple10_spec = |uuid: u8, atom: MatrixAtomSpec| {
            DeviceSpec::try_new(
                PhysicalIdentity::Uuid([uuid; 16]),
                DeviceCapabilities {
                    subgroup: SubgroupContract::GuaranteedFixed(32),
                    subgroup_ops: SubgroupOps::FULL,
                    matrix_atoms: vec![atom],
                    packed_dots: vec![],
                    storage: StorageCapabilities {
                        storage_buffer_16bit: true,
                        workgroup_16bit: true,
                        shader_float16: true,
                        ..StorageCapabilities::default()
                    },
                    float_controls: Default::default(),
                    execution_mode_edges: vec![],
                },
                HardExecutionLimits {
                    max_threads_per_cta: 1024,
                    max_subgroups_per_cta: Some(32),
                    max_local_size: [1024, 1024, 64],
                    residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                        max_ctas_per_sm: 16,
                        max_warps_per_sm: 32,
                        max_regs_per_thread: 128,
                        max_regs_per_sm: 32_768,
                        reg_alloc_granularity: 4,
                    }),
                    max_smem_bytes_per_cta: 32 * 1024,
                    max_static_smem_bytes_per_cta: 32 * 1024,
                    reserved_smem_bytes_per_cta: 0,
                    max_param_bytes: 4096,
                    max_grid_dim: [65535, 65535, 65535],
                    min_buffer_alignment_bytes: 16,
                    supports_in_dispatch_host_poll: true,
                },
                apple10_floor,
                OnChipHierarchySpec::default(),
            )
            .expect("valid Apple10 DeviceSpec")
        };

        let f16_fmt = OperandFormat::from_registry_name("f16").unwrap();
        let make_f16_contract = || ContractSpec {
            domain: WorkDomainId(0),
            batch_axes: vec![],
            m_axes: vec![ContractAxis {
                axis: AxisId(0),
                extent: SymExpr::Const(64),
            }],
            n_axes: vec![ContractAxis {
                axis: AxisId(1),
                extent: SymExpr::Const(64),
            }],
            k_axes: vec![ContractAxis {
                axis: AxisId(2),
                extent: SymExpr::Const(64),
            }],
            lhs: ContractOperand {
                tensor: TensorId(0),
                use_repr: f16_fmt.repr(),
                access_map: vec![PureExpr::Axis(AxisId(0)), PureExpr::Axis(AxisId(2))],
                aux_planes: vec![],
                input_transform: None,
                exact_floor: false,
            },
            rhs: ContractOperand {
                tensor: TensorId(1),
                use_repr: f16_fmt.repr(),
                access_map: vec![PureExpr::Axis(AxisId(1)), PureExpr::Axis(AxisId(2))],
                aux_planes: vec![],
                input_transform: None,
                exact_floor: false,
            },
            accum_dtype: DType::F32,
            outputs: vec![(ValId(0), DType::F32)],
            epilogue: None,
            precision_target: Some(ObservableTarget::result(0)),
            exact_floor: false,
        };

        let precision = PrecisionContract::default();
        let exact_floors = ExactFloorSet::default();
        let provenance = DeclaredProvenance::default();
        let val_equiv = ValEquiv::default();
        let contract = make_f16_contract();
        let req = ContractProviderRequest {
            guards: &[],
            contract_axes: &Default::default(),
            admit_quantized_act_i8: false,
            origin: "mwughw_apple10_parity",
            spec: &contract,
            precision: &precision,
            exact_floors: &exact_floors,
            provenance: &provenance,
            range_proof: NarrowingRangeProof::default(),
            lhs_storage: None,
            rhs_storage: None,
            output: None,
        };

        let sg_bytes_in_layout = |layout: &crate::LaunchLocalSmemLayout| -> u32 {
            layout
                .allocations
                .iter()
                .find(|a| a.id == SMEM_SLOT_PIPELINE_SG_STAGE)
                .map_or(0, |a| a.byte_len)
        };

        for (uuid, atom, expected_sg_stage_bytes, label) in [
            (0xA1u8, sg_8x8_atom.clone(), 4 * 8 * 8 * 4, "Apple10 ExplicitLaneMap 8x8"),
            (0xA2u8, nax_32x32_atom.clone(), 0, "Apple10 OpaqueCooperative NAX 32x32x32"),
        ] {
            let dev = make_apple10_spec(uuid, atom.clone());

            // Single-owner helper check (including absorbed/shared exemptions).
            assert_eq!(
                mma_subgroup_stage_smem_bytes(
                    &dev,
                    &atom,
                    4,
                    &InlineDequantStage::None,
                    false,
                    false
                ),
                expected_sg_stage_bytes,
                "{label}: helper must return {expected_sg_stage_bytes} B for masked tail"
            );
            assert_eq!(
                mma_subgroup_stage_smem_bytes(
                    &dev,
                    &atom,
                    4,
                    &InlineDequantStage::None,
                    true,
                    false
                ),
                0,
                "{label}: shared output exemption must yield 0 B"
            );
            assert_eq!(
                mma_subgroup_stage_smem_bytes(
                    &dev,
                    &atom,
                    4,
                    &InlineDequantStage::SwarToSmem {
                        target_mma_elem: MatrixElem::F16,
                        group_elems: 32,
                        has_min_bias: false,
                        padded_row_stride_bytes: 64,
                    },
                    false,
                    true
                ),
                0,
                "{label}: SwarToSmem absorbed epilogue exemption must yield 0 B"
            );

            // Composed contract_map path (4 warps = 128 threads).
            let ctx = ProviderPlanContext {
                device: &dev,
                val_equiv: &val_equiv,
                is_prefill: true,
                exact_precision: false,
            };
            let res = propose_contract_frontier_for_device_spec(&ctx, &dev, None, &req)
                .expect("Apple10 frontier must succeed");
            let composed_tp = res
                .frontier
                .alternatives
                .iter()
                .map(|&id| res.frontier.arena.get(id))
                .find_map(|a| match &a.alternative.payload {
                    TypedOpExecutionPayload::ContractMap(
                        ContractMapPayload::ContractTensorCoreMma { realization, .. },
                    ) => Some(&realization.tile_pipeline),
                    _ => None,
                })
                .expect("Apple10 must propose ContractTensorCoreMma");
            let composed_sg_bytes = sg_bytes_in_layout(&composed_tp.smem_layout);

            assert_eq!(
                composed_sg_bytes, expected_sg_stage_bytes,
                "{label}: SG_STAGE bytes mismatch"
            );
        }
    }

    #[test]
    fn apple9_and_cuda_dense_expand_q8g32s_tile_occupancy_and_swizzle() {
        use seismic_operand::{
            DeviceCapabilities, DialectVersionFloor, HardExecutionLimits, MatrixAtomScope,
            MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency, MatrixScaleSupport,
            OnChipHierarchySpec, OperandFormat, PhysicalIdentity, StorageCapabilities,
            SubgroupContract, SubgroupOps,
        };

        let f16_fmt = OperandFormat::from_registry_name("f16").expect("f16");
        let q8_fmt = OperandFormat::from_registry_name("q8g32s").expect("q8g32s");

        let make_dense_expand_spec = |m_ext: SymExpr| ContractSpec {
            domain: WorkDomainId(0),
            batch_axes: vec![],
            m_axes: vec![ContractAxis {
                axis: AxisId(0),
                extent: m_ext,
            }],
            n_axes: vec![ContractAxis {
                axis: AxisId(1),
                extent: SymExpr::Const(8192),
            }],
            k_axes: vec![ContractAxis {
                axis: AxisId(2),
                extent: SymExpr::Const(2048),
            }],
            lhs: ContractOperand {
                tensor: TensorId(10),
                use_repr: f16_fmt.repr(),
                access_map: vec![PureExpr::Axis(AxisId(0)), PureExpr::Axis(AxisId(2))],
                aux_planes: vec![],
                input_transform: None,
                exact_floor: false,
            },
            rhs: ContractOperand {
                tensor: TensorId(11),
                use_repr: q8_fmt.repr(),
                access_map: vec![PureExpr::Axis(AxisId(1)), PureExpr::Axis(AxisId(2))],
                aux_planes: vec![],
                input_transform: None,
                exact_floor: false,
            },
            accum_dtype: DType::F32,
            outputs: vec![(ValId(0), DType::F32)],
            epilogue: None,
            precision_target: Some(ObservableTarget::result(0)),
            exact_floor: false,
        };

        let precision = PrecisionContract::default();
        let exact_floors = ExactFloorSet::default();
        let provenance = DeclaredProvenance::default();
        let mut val_equiv = ValEquiv::default();
        val_equiv.record_layout_fact(
            TensorId(10),
            crate::planning::region_compose::LayoutProvenanceFact {
                contiguous: true,
                origin_align_bytes: 16,
                pitch_align_bytes: 16,
            },
        );

        // 1. Metal Apple9 (M4 Pro): 32 KiB TG-SRAM, 8x8x8 F16->F32 simdgroup_matrix, !cp.async
        let apple9_atom = MatrixAtomSpec {
            m: 8,
            n: 8,
            k: 8,
            a: MatrixElem::F16,
            b: MatrixElem::F16,
            acc: MatrixElem::F32,
            scope: MatrixAtomScope::Subgroup,
            required_subgroup_size: Some(32),
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::ExplicitLaneMap,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: None,
            loader_b: None,
        };
        let apple9_dev = DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0xA9; 16]),
            DeviceCapabilities {
                subgroup: SubgroupContract::GuaranteedFixed(32),
                subgroup_ops: SubgroupOps::FULL,
                matrix_atoms: vec![apple9_atom],
                packed_dots: vec![],
                storage: StorageCapabilities {
                    storage_buffer_16bit: true,
                    storage_buffer_8bit: true,
                    workgroup_16bit: true,
                    shader_float16: true,
                    ..StorageCapabilities::default()
                },
                float_controls: Default::default(),
                execution_mode_edges: vec![],
            },
            HardExecutionLimits {
                max_threads_per_cta: 1024,
                max_subgroups_per_cta: Some(32),
                max_local_size: [1024, 1024, 64],
                residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                    max_ctas_per_sm: 16,
                    max_warps_per_sm: 32,
                    max_regs_per_thread: 128,
                    max_regs_per_sm: 32_768,
                    reg_alloc_granularity: 4,
                }),
                max_smem_bytes_per_cta: 32 * 1024,
                max_static_smem_bytes_per_cta: 32 * 1024,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 4096,
                max_grid_dim: [65_535, 65_535, 65_535],
                min_buffer_alignment_bytes: 16,
                supports_in_dispatch_host_poll: true,
            },
            DialectVersionFloor::MetalMsl {
                gpu_family: 9,
                msl_major: 3,
                msl_minor: 2,
            },
            OnChipHierarchySpec::default(),
        )
        .expect("apple9 DeviceSpec");

        let static_spec = make_dense_expand_spec(SymExpr::Const(2048));
        let static_req = ContractProviderRequest {
            guards: &[],
            contract_axes: &Default::default(),
            admit_quantized_act_i8: false,
            origin: "dense_expand_q8_static",
            spec: &static_spec,
            precision: &precision,
            exact_floors: &exact_floors,
            provenance: &provenance,
            range_proof: NarrowingRangeProof::default(),
            lhs_storage: Some(StorageId(10)),
            rhs_storage: Some(StorageId(11)),
            output: Some((StorageId(12), seismic_lang::registry::dense(seismic_lang::types::DType::F32))),
        };
        let apple9_ctx = ProviderPlanContext {
            device: &apple9_dev,
            val_equiv: &val_equiv,
            is_prefill: true,
            exact_precision: false,
        };
        let apple9_res =
            propose_contract_frontier_for_device_spec(&apple9_ctx, &apple9_dev, None, &static_req)
                .expect("Apple9 dense_expand frontier");
        let (apple9_block, apple9_tp) = apple9_res
            .frontier
            .alternatives
            .iter()
            .map(|&id| apple9_res.frontier.arena.get(id))
            .find_map(|a| match &a.alternative.payload {
                TypedOpExecutionPayload::ContractMap(
                    ContractMapPayload::ContractTensorCoreMma {
                        block_threads,
                        realization,
                        ..
                    },
                ) if {
                    let tp = &realization.tile_pipeline;
                    (tp.tile_m, tp.tile_n, tp.stage_count) == (128, 64, 2) && matches!(
                        tp.a_load, TileAsyncLoadKind::DirectDeviceTensor { .. }
                    )
                } => Some((*block_threads, &realization.tile_pipeline)),
                _ => None,
            })
            .expect("Apple9 must propose ContractTensorCoreMma");
        assert_eq!(apple9_block, 256, "Apple9 128x64x32 must use 256 threads (8 warps)");
        assert_eq!(apple9_tp.tile_k, 32);
        assert_eq!(
            apple9_tp.warp_split,
            WarpRoleSplit::Uniform {
                warps_m: 4,
                warps_n: 2
            }
        );
        assert!(
            apple9_tp.smem_layout.total_smem_bytes <= 16_384,
            "Apple9 SMEM ({} B) must stay <= 16 KiB for 2 CTAs/core occupancy",
            apple9_tp.smem_layout.total_smem_bytes
        );
        assert_eq!(
            apple9_tp.cta_swizzle,
            CtaSwizzlePolicy::SerpentineM {
                group_m: 8,
                persistent_sm_count: None
            },
            "Apple9 static M=2048, N=8192 must enable SerpentineM(8)"
        );

        // Dynamic M (`actual_rows` symbolic): must select SerpentineM(4).
        let dyn_spec = make_dense_expand_spec(SymExpr::Param(ValId(99)));
        let dyn_req = ContractProviderRequest {
            guards: &[],
            contract_axes: &Default::default(),
            admit_quantized_act_i8: false,
            origin: "dense_expand_q8_dyn",
            spec: &dyn_spec,
            precision: &precision,
            exact_floors: &exact_floors,
            provenance: &provenance,
            range_proof: NarrowingRangeProof::default(),
            lhs_storage: Some(StorageId(10)),
            rhs_storage: Some(StorageId(11)),
            output: Some((StorageId(12), seismic_lang::registry::dense(seismic_lang::types::DType::F32))),
        };
        let apple9_dyn_res =
            propose_contract_frontier_for_device_spec(&apple9_ctx, &apple9_dev, None, &dyn_req)
                .expect("Apple9 dynamic-M dense_expand frontier");
        let mut heights = apple9_dyn_res.frontier.entries().filter_map(|candidate| {
            let TypedOpExecutionPayload::ContractMap(
                ContractMapPayload::ContractMultiRowWarp { realization, .. },
            ) = &candidate.alternative.payload else { return None };
            assert!(candidate.alternative.eligibility.admits(1));
            Some(realization.mrw_mapping.tile_m)
        }).collect::<Vec<_>>();
        heights.sort_unstable();
        assert_eq!(heights, [1, 2, 3, 4, 5, 6, 7, 8]);
        let apple9_dyn_tp = apple9_dyn_res
            .frontier
            .alternatives
            .iter()
            .map(|&id| apple9_dyn_res.frontier.arena.get(id))
            .find_map(|a| match &a.alternative.payload {
                TypedOpExecutionPayload::ContractMap(
                    ContractMapPayload::ContractTensorCoreMma { realization, .. },
                ) if {
                    let tp = &realization.tile_pipeline;
                    (tp.tile_m, tp.tile_n, tp.stage_count) == (64, 64, 1) && matches!(
                        tp.a_load, TileAsyncLoadKind::Vector16Copy { .. }
                    )
                } => Some(&realization.tile_pipeline),
                _ => None,
            })
            .expect("Apple9 dynamic-M must propose ContractTensorCoreMma");
        // The branchless staged implementation must remain available
        // alongside the guarded direct load under the same dynamic M.
        assert_eq!(apple9_dyn_tp.tile_k, 32);
        assert_eq!(
            apple9_dyn_tp.cta_swizzle,
            CtaSwizzlePolicy::SerpentineM {
                group_m: 4,
                persistent_sm_count: None
            },
            "Apple9 dynamic M must enable SerpentineM(4)"
        );

        // 2. CUDA sm_86 & sm_120: 99+ KiB SMEM, cp.async enabled -> stages=2, 64x64x32, block=128, SerpentineM(8)
        for (sm_arch, uuid) in [(86u16, 0x86u8), (120u16, 0xC0u8)] {
            let cuda_atom = MatrixAtomSpec {
                m: 16,
                n: 8,
                k: 16,
                a: MatrixElem::F16,
                b: MatrixElem::F16,
                acc: MatrixElem::F32,
                scope: MatrixAtomScope::Subgroup,
                required_subgroup_size: Some(32),
                scale_support: MatrixScaleSupport::None,
                layout: MatrixLayoutTransparency::ExplicitLaneMap,
                saturating_accumulation: false,
                mode_edge_index: None,
                loader_a: None,
                loader_b: None,
            };
            let cuda_dev = DeviceSpec::try_new(
                PhysicalIdentity::Uuid([uuid; 16]),
                DeviceCapabilities {
                    subgroup: SubgroupContract::GuaranteedFixed(32),
                    subgroup_ops: SubgroupOps::FULL,
                    matrix_atoms: vec![cuda_atom],
                    packed_dots: vec![],
                    storage: StorageCapabilities {
                        storage_buffer_16bit: true,
                        storage_buffer_8bit: true,
                        workgroup_16bit: true,
                        shader_float16: true,
                        ..StorageCapabilities::default()
                    },
                    float_controls: Default::default(),
                    execution_mode_edges: vec![],
                },
                HardExecutionLimits {
                    max_threads_per_cta: 1024,
                    max_subgroups_per_cta: Some(32),
                    max_local_size: [1024, 1024, 64],
                    residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                        max_ctas_per_sm: 16,
                        max_warps_per_sm: 48,
                        max_regs_per_thread: 255,
                        max_regs_per_sm: 65_536,
                        reg_alloc_granularity: 4,
                    }),
                    max_smem_bytes_per_cta: 101_376,
                    max_static_smem_bytes_per_cta: 49_152,
                    reserved_smem_bytes_per_cta: 0,
                    max_param_bytes: 4096,
                    max_grid_dim: [u32::MAX, 65_535, 65_535],
                    min_buffer_alignment_bytes: 16,
                    supports_in_dispatch_host_poll: true,
                },
                DialectVersionFloor::CudaPtx {
                    sm_arch,
                    ptx_major: 8,
                    ptx_minor: 5,
                },
                OnChipHierarchySpec::default(),
            )
            .expect("cuda DeviceSpec");
            let cuda_ctx = ProviderPlanContext {
                device: &cuda_dev,
                val_equiv: &val_equiv,
                is_prefill: true,
                exact_precision: false,
            };
            let cuda_res =
                propose_contract_frontier_for_device_spec(&cuda_ctx, &cuda_dev, None, &static_req)
                    .expect("CUDA dense_expand frontier");
            let (cuda_block, cuda_tp) = cuda_res
                .frontier
                .alternatives
                .iter()
                .map(|&id| cuda_res.frontier.arena.get(id))
                .find_map(|a| match &a.alternative.payload {
                    TypedOpExecutionPayload::ContractMap(
                        ContractMapPayload::ContractTensorCoreMma {
                            block_threads,
                            realization,
                            ..
                        },
                    ) if {
                        let tp = &realization.tile_pipeline;
                        (tp.tile_m, tp.tile_n, tp.stage_count) == (128, 128, 2)
                            && matches!(tp.a_load, TileAsyncLoadKind::CpAsync16 { .. })
                    } => Some((*block_threads, &realization.tile_pipeline)),
                    _ => None,
                })
                .expect("CUDA must propose the double-buffered 128×128 cp.async tile");
            assert_eq!(cuda_block, 256);
            assert_eq!(cuda_tp.tile_k, 32);
            assert_eq!(
                cuda_tp.cta_swizzle,
                CtaSwizzlePolicy::SerpentineM {
                    group_m: 8,
                    persistent_sm_count: None
                }
            );
        }
    }

    #[test]
    fn contract_traffic_stage_alternatives_survive_register_and_cta_limits() {
        use seismic_lang::precision::{DeclaredProvenance, ObservableTarget};
        use seismic_operand::{
            DeviceCapabilities, DeviceSpec, DialectVersionFloor, HardExecutionLimits,
            MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency,
            MatrixScaleSupport, OnChipHierarchySpec, OperandFormat, PhysicalIdentity,
            StorageCapabilities, SubgroupContract, SubgroupOps,
        };

        let f16_fmt = OperandFormat::from_registry_name("f16").expect("f16");
        let q8_fmt = OperandFormat::from_registry_name("q8g32s").expect("q8g32s");
        let spec = ContractSpec {
            domain: WorkDomainId(0),
            batch_axes: vec![],
            m_axes: vec![ContractAxis {
                axis: AxisId(0),
                extent: SymExpr::Const(128),
            }],
            n_axes: vec![ContractAxis {
                axis: AxisId(1),
                extent: SymExpr::Const(128),
            }],
            k_axes: vec![ContractAxis {
                axis: AxisId(2),
                extent: SymExpr::Const(128),
            }],
            lhs: ContractOperand {
                tensor: TensorId(10),
                use_repr: f16_fmt.repr(),
                access_map: vec![PureExpr::Axis(AxisId(0)), PureExpr::Axis(AxisId(2))],
                aux_planes: vec![],
                input_transform: None,
                exact_floor: false,
            },
            rhs: ContractOperand {
                tensor: TensorId(11),
                use_repr: q8_fmt.repr(),
                access_map: vec![PureExpr::Axis(AxisId(1)), PureExpr::Axis(AxisId(2))],
                aux_planes: vec![],
                input_transform: None,
                exact_floor: false,
            },
            accum_dtype: DType::F32,
            outputs: vec![(ValId(0), DType::F32)],
            epilogue: None,
            precision_target: Some(ObservableTarget::result(0)),
            exact_floor: false,
        };
        let precision = PrecisionContract::default();
        let exact_floors = ExactFloorSet::default();
        let provenance = DeclaredProvenance::default();
        // Mark LHS as non-contiguous (pitched) so Metal stages A through SMEM,
        // exercising the residency calculation for both stage counts.
        let mut val_equiv = ValEquiv::default();
        val_equiv.record_layout_fact(
            TensorId(10),
            crate::planning::region_compose::LayoutProvenanceFact {
                contiguous: false,
                origin_align_bytes: 16,
                pitch_align_bytes: 16,
            },
        );
        let req = ContractProviderRequest {
            guards: &[],
            contract_axes: &Default::default(),
            admit_quantized_act_i8: false,
            origin: "fits_two_ctas_reg_check",
            spec: &spec,
            precision: &precision,
            exact_floors: &exact_floors,
            provenance: &provenance,
            range_proof: NarrowingRangeProof::default(),
            lhs_storage: Some(StorageId(10)),
            rhs_storage: Some(StorageId(11)),
            output: Some((StorageId(12), seismic_lang::registry::dense(seismic_lang::types::DType::F32))),
        };

        let make_metal_dev =
            |max_regs_per_thread: u32, max_threads_per_cta: u32, max_ctas_per_sm: u32| {
                DeviceSpec::try_new(
                    PhysicalIdentity::Uuid([0xA9; 16]),
                    DeviceCapabilities {
                        subgroup: SubgroupContract::GuaranteedFixed(32),
                        subgroup_ops: SubgroupOps::FULL,
                        matrix_atoms: vec![MatrixAtomSpec {
                            m: 8,
                            n: 8,
                            k: 8,
                            a: MatrixElem::F16,
                            b: MatrixElem::F16,
                            acc: MatrixElem::F32,
                            scope: MatrixAtomScope::Subgroup,
                            required_subgroup_size: Some(32),
                            scale_support: MatrixScaleSupport::None,
                            layout: MatrixLayoutTransparency::ExplicitLaneMap,
                            saturating_accumulation: false,
                            mode_edge_index: None,
                            loader_a: None,
                            loader_b: None,
                        }],
                        packed_dots: vec![],
                        storage: StorageCapabilities {
                            storage_buffer_16bit: true,
                            storage_buffer_8bit: true,
                            workgroup_16bit: true,
                            ..StorageCapabilities::default()
                        },
                        float_controls: Default::default(),
                        execution_mode_edges: vec![],
                    },
                    HardExecutionLimits {
                        max_threads_per_cta,
                        max_subgroups_per_cta: Some(max_threads_per_cta / 32),
                        max_local_size: [max_threads_per_cta, max_threads_per_cta, 64],
                        residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                            max_ctas_per_sm,
                            max_warps_per_sm: 32,
                            max_regs_per_thread,
                            max_regs_per_sm: 65_536,
                            reg_alloc_granularity: 4,
                        }),
                        max_smem_bytes_per_cta: 32 * 1024,
                        max_static_smem_bytes_per_cta: 32 * 1024,
                        reserved_smem_bytes_per_cta: 0,
                        max_param_bytes: 4096,
                        max_grid_dim: [65_535, 65_535, 65_535],
                        min_buffer_alignment_bytes: 256,
                        supports_in_dispatch_host_poll: true,
                    },
                    DialectVersionFloor::MetalMsl {
                        gpu_family: 9,
                        msl_major: 3,
                        msl_minor: 2,
                    },
                    OnChipHierarchySpec::default(),
                )
                .expect("metal DeviceSpec")
            };

        let residency = |dev: &DeviceSpec| {
            let physics = crate::contraction_physics(dev, 9.0, 15.0, 273.0, 1200.0);
            let ctx = ProviderPlanContext {
                device: dev,
                val_equiv: &val_equiv,
                is_prefill: true,
                exact_precision: false,
            };
            let res = propose_contract_frontier_for_device_spec(&ctx, dev, None, &req)
                .expect("metal frontier");
            let mut occupancy = [0; 2];
            for entry in res.frontier.entries() {
                let TypedOpExecutionPayload::ContractMap(
                    ContractMapPayload::ContractTensorCoreMma { realization, .. },
                ) = &entry.alternative.payload else { continue };
                let tp = &realization.tile_pipeline;
                if (tp.tile_m, tp.tile_n, tp.tile_k) == (64, 64, 32) {
                    let quote = crate::planner::evaluate_physical_candidates(
                        std::slice::from_ref(&entry.alternative.physical_spec), &physics,
                    ).unwrap();
                    occupancy[usize::from(tp.stage_count - 1)] = quote.cost.capacity.ctas_per_sm().unwrap();
                }
            }
            occupancy
        };
        // One stage frees enough SMEM for two CTAs, unless registers
        // or the CTA cap binds. Both alternatives are still executable.
        assert_eq!(residency(&make_metal_dev(128, 1024, 16)), [2, 1]);
        assert_eq!(residency(&make_metal_dev(64, 128, 16)), [1, 1]);
        assert_eq!(residency(&make_metal_dev(128, 1024, 1)), [1, 1]);
        // A partial warp in the permitted block size is never dispatched.
        let dev = make_metal_dev(128, 110, 16);
        let ctx = ProviderPlanContext {
            device: &dev, val_equiv: &val_equiv, is_prefill: true, exact_precision: false,
        };
        let res = propose_contract_frontier_for_device_spec(&ctx, &dev, None, &req).unwrap();
        let mut count = 0;
        for candidate in res.frontier.entries() {
            if matches!(candidate.alternative.payload, TypedOpExecutionPayload::ContractMap(
                ContractMapPayload::ContractMultiRowWarp { .. },
            )) {
                assert_eq!(candidate.alternative.physical_spec.block_threads, 96);
                count += 1;
            }
        }
        assert_eq!(count, 8);
        let (id, mut caps, limits, dialect, hierarchy) = dev.clone().into_parts();
        caps.subgroup_ops.shuffle = false;
        let no_shuffle = DeviceSpec::try_new(id, caps, limits, dialect, hierarchy).unwrap();
        let no_shuffle_ctx = ProviderPlanContext { device: &no_shuffle, ..ctx };
        let restricted = propose_contract_frontier_for_device_spec(
            &no_shuffle_ctx, &no_shuffle, None, &req,
        ).unwrap();
        assert!(restricted.frontier.entries().all(|c| !matches!(
            c.alternative.payload,
            TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractMultiRowWarp { .. })
        )));
        let exact = ProviderPlanContext { exact_precision: true, ..ctx };
        let exact = propose_contract_frontier_for_device_spec(&exact, &dev, None, &req).unwrap();
        for c in exact.frontier.entries() {
            assert!(matches!(
                c.alternative.payload,
                TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractExactSerial { .. })
            ));
            assert_eq!(c.alternative.physical_spec.block_threads, 96);
        }
    }

    #[test]
    fn apple9_direct_a_128x64_small_n_and_safety_guards() {
        use seismic_operand::{
            DeviceCapabilities, DialectVersionFloor, HardExecutionLimits, MatrixAtomScope,
            MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency, MatrixScaleSupport,
            OnChipHierarchySpec, OperandFormat, PhysicalIdentity, StorageCapabilities,
            SubgroupContract, SubgroupOps,
        };

        let f16_fmt = OperandFormat::from_registry_name("f16").expect("f16");
        let q8_fmt = OperandFormat::from_registry_name("q8g32s").expect("q8g32s");

        let apple9_atom = MatrixAtomSpec {
            m: 8,
            n: 8,
            k: 8,
            a: MatrixElem::F16,
            b: MatrixElem::F16,
            acc: MatrixElem::F32,
            scope: MatrixAtomScope::Subgroup,
            required_subgroup_size: Some(32),
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::ExplicitLaneMap,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: Some(MatrixOperandLoaderConstraint {
                min_align_bytes: 16,
                pitch_multiple_bytes: 8,
                allowed_mappings: vec![MatrixAddressMapping::RowMajor {
                    transpose_supported: false,
                }],
            }),
            loader_b: None,
        };
        let apple9_dev = DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0xA9; 16]),
            DeviceCapabilities {
                subgroup: SubgroupContract::GuaranteedFixed(32),
                subgroup_ops: SubgroupOps::FULL,
                matrix_atoms: vec![apple9_atom],
                packed_dots: vec![],
                storage: StorageCapabilities {
                    storage_buffer_16bit: true,
                    storage_buffer_8bit: true,
                    workgroup_16bit: true,
                    shader_float16: true,
                    ..StorageCapabilities::default()
                },
                float_controls: Default::default(),
                execution_mode_edges: vec![],
            },
            HardExecutionLimits {
                max_threads_per_cta: 1024,
                max_subgroups_per_cta: Some(32),
                max_local_size: [1024, 1024, 64],
                residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                    max_ctas_per_sm: 16,
                    max_warps_per_sm: 32,
                    max_regs_per_thread: 128,
                    max_regs_per_sm: 32_768,
                    reg_alloc_granularity: 4,
                }),
                max_smem_bytes_per_cta: 32 * 1024,
                max_static_smem_bytes_per_cta: 32 * 1024,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 4096,
                max_grid_dim: [65_535, 65_535, 65_535],
                min_buffer_alignment_bytes: 16,
                supports_in_dispatch_host_poll: true,
            },
            DialectVersionFloor::MetalMsl {
                gpu_family: 9,
                msl_major: 3,
                msl_minor: 2,
            },
            OnChipHierarchySpec::default(),
        )
        .expect("apple9 DeviceSpec");

        let precision = PrecisionContract::default();
        let exact_floors = ExactFloorSet::default();
        let provenance = DeclaredProvenance::default();

        let propose = |m_ext: SymExpr,
                            n_ext: SymExpr,
                            k_ext: SymExpr,
                            val_equiv: &ValEquiv|
         -> Vec<(TilePipelineSpec, PhysicalCandidateSpec)> {
            let spec = ContractSpec {
                domain: WorkDomainId(0),
                batch_axes: vec![],
                m_axes: vec![ContractAxis {
                    axis: AxisId(0),
                    extent: m_ext,
                }],
                n_axes: vec![ContractAxis {
                    axis: AxisId(1),
                    extent: n_ext,
                }],
                k_axes: vec![ContractAxis {
                    axis: AxisId(2),
                    extent: k_ext,
                }],
                lhs: ContractOperand {
                    tensor: TensorId(10),
                    use_repr: f16_fmt.repr(),
                    access_map: vec![PureExpr::Axis(AxisId(0)), PureExpr::Axis(AxisId(2))],
                    aux_planes: vec![],
                    input_transform: None,
                    exact_floor: false,
                },
                rhs: ContractOperand {
                    tensor: TensorId(11),
                    use_repr: q8_fmt.repr(),
                    access_map: vec![PureExpr::Axis(AxisId(1)), PureExpr::Axis(AxisId(2))],
                    aux_planes: vec![],
                    input_transform: None,
                    exact_floor: false,
                },
                accum_dtype: DType::F32,
                outputs: vec![(ValId(0), DType::F32)],
                epilogue: None,
                precision_target: Some(ObservableTarget::result(0)),
                exact_floor: false,
            };
            let req = ContractProviderRequest {
                guards: &[],
                contract_axes: &Default::default(),
                admit_quantized_act_i8: false,
                origin: "apple9_w10_test",
                spec: &spec,
                precision: &precision,
                exact_floors: &exact_floors,
                provenance: &provenance,
                range_proof: NarrowingRangeProof::default(),
                lhs_storage: Some(StorageId(10)),
                rhs_storage: Some(StorageId(11)),
                output: Some((StorageId(12), seismic_lang::registry::dense(seismic_lang::types::DType::F32))),
            };
            let ctx = ProviderPlanContext {
                device: &apple9_dev,
                val_equiv,
                is_prefill: true,
                exact_precision: false,
            };
            let res = propose_contract_frontier_for_device_spec(&ctx, &apple9_dev, None, &req)
                .expect("Apple9 frontier");
            res.frontier.entries().filter_map(|a| match &a.alternative.payload {
                TypedOpExecutionPayload::ContractMap(
                    ContractMapPayload::ContractTensorCoreMma { realization, .. },
                ) => {
                    let direct = matches!(realization.tile_pipeline.a_load, TileAsyncLoadKind::DirectDeviceTensor { .. });
                    let proofs = &a.alternative.proof_obligations;
                    let vector_load = a.alternative.bind_requirements.contains(&crate::TensorBindRequirement {
                        tensor: TensorId(10),
                        requirement: BindRequirement::AlignedStride { plane_index: 0, align_bytes: 16 },
                    });
                    assert_eq!(proofs.contains(&ProofObligation::AlignedOrigin {
                        origin: req.origin.to_string(), tensor: TensorId(10), align_bytes: 16,
                    }), direct || vector_load);
                    assert_eq!(proofs.contains(&ProofObligation::AlignedStride {
                        origin: req.origin.to_string(), tensor: TensorId(10), axis: 0, align_bytes: 8,
                    }), direct);
                    Some((realization.tile_pipeline.clone(), a.alternative.physical_spec.clone()))
                }
                _ => None,
            }).collect()
        };
        let mut facts = ValEquiv::default();
        let layout = crate::planning::region_compose::LayoutProvenanceFact {
            contiguous: true,
            origin_align_bytes: 16,
            pitch_align_bytes: 16,
        };
        facts.record_layout_fact(TensorId(10), layout.clone());
        let (m, k, n) = (ValId(201), ValId(202), ValId(203));
        let mut aligned = facts.clone();
        aligned.record_divisibility(k, 32);
        aligned.record_bounds(n, Some(1), Some(16));

        // A missing rate cannot rank the frontier. Inspect each pipeline
        // by its execution geometry, independent of discovery order.
        let direct = |tp: &TilePipelineSpec| matches!(tp.a_load, TileAsyncLoadKind::DirectDeviceTensor { .. });
        let check_direct = |rows, cols, width, m, n, smem| {
            let cases = propose(rows, cols, width, &aligned);
            let (tp, price) = cases.iter().find(|(tp, _)| {
                direct(tp) && (tp.tile_m, tp.tile_n, tp.tile_k, tp.stage_count) == (m, n, 32, 2)
            }).expect("direct pipeline missing");
            let warps_m = if m == 128 { 4 } else { 2 };
            assert_eq!(tp.warp_split, WarpRoleSplit::Uniform { warps_m, warps_n: 2 });
            assert_eq!(price.block_threads, 64 * warps_m);
            assert_eq!(tp.smem_layout.total_smem_bytes, smem);
        };
        use SymExpr::{Const, Param};
        check_direct(Const(1384), Const(7680), Const(2048), 128, 64, 12_288);
        check_direct(Const(1384), Const(16), Const(2048), 128, 16, 4_608);
        check_direct(Const(64), Const(7680), Const(2048), 64, 64, 11_264);
        check_direct(Const(1384), Param(ValId(204)), Param(k), 128, 64, 12_288);
        check_direct(Const(1384), Param(n), Param(k), 128, 16, 4_608);

        // Unproven M alignment is safe with subgroup tail staging.
        // Both loads must be available, even for a single partial slice.
        for rows in [Param(m), Const(3)] {
            let cases = propose(rows.clone(), Const(7680), Const(2048), &facts);
            if rows == Const(3) {
                // Direct A guards whole missing fragments. Both paths issue
                // a full 8-row atom for a partially live fragment.
                for (tp, p) in &cases {
                    let issued_rows = if direct(tp) { 8 } else { tp.tile_m };
                    assert_eq!(p.total_flops(), 2.0 * f64::from(issued_rows) * 7680.0 * 2048.0);
                }
            }
            assert!(cases.iter().any(|(tp, p)| direct(tp)
                && p.dynamic_barriers_per_cta == EventDemand::Exact(65)
                && if rows == Const(3) {
                    p.instruction_demand.subgroup_barriers == EventDemand::Exact(256 + 2 * 4)
                } else {
                    matches!(p.instruction_demand.subgroup_barriers, EventDemand::Conditional(_))
                }));
            assert!(cases.iter().any(|(tp, p)| {
                (tp.tile_m, tp.tile_n, tp.tile_k, tp.stage_count) == (64, 64, 32, 1)
                    && matches!(tp.a_load, TileAsyncLoadKind::Vector16Copy { .. })
                    && p.block_threads == 128 && tp.smem_layout.total_smem_bytes == 11_264
            }));
        }
        // The absence of a K or layout proof rejects *every* direct load.
        let mut pitched = facts.clone();
        pitched.record_layout_fact(TensorId(10), crate::planning::region_compose::LayoutProvenanceFact {
            contiguous: false, ..layout
        });
        let mut div4 = facts.clone();
        div4.record_divisibility(k, 4);
        for (width, proof) in [
            (Const(2052), &facts),
            (Const(2048), &pitched),
            (Const(2048), &ValEquiv::default()),
            (Param(k), &facts),
            (Param(k), &div4),
        ] {
            let cases = propose(Const(1384), Const(7680), width, proof);
            assert!(!cases.is_empty());
            assert!(cases.iter().all(|(tp, _)| matches!(tp.a_load, TileAsyncLoadKind::Vector16Copy { .. })));
        }

        // At the structural lower endpoint, direct has two A readers across N and one
        // B pass. Staged has the reverse. Neither implies a cache hit.
        let a = 128_u64 * 1024 * 2;
        let w = 7680_u64 * 1024 / u64::from(q8_fmt.elems_per_block())
            * u64::from(q8_fmt.bytes_per_block());
        for div in [1, 8] {
            let mut proof = aligned.clone();
            proof.record_bounds(m, Some(128), None);
            proof.record_bounds(k, Some(1024), None);
            proof.record_divisibility(m, div);
            let cases = propose(Param(m), Const(7680), Param(k), &proof);
            for (height, stages, is_direct, repeats) in [
                (128, 2, true, a * (2 * 120 - 1)),
                (64, 2, true, a * (2 * 120 - 1) + w),
                (64, 1, false, a * (120 - 1) + w),
            ] {
                let (_, p) = cases.iter().find(|(tp, _)| {
                    (tp.tile_m, tp.tile_n, tp.tile_k, tp.stage_count, direct(tp))
                        == (height, 64, 32, stages, is_direct)
                }).expect("symbolic pipeline missing");
                assert_eq!(p.global_bytes, a + w + 128 * 7680 * 4);
                assert_eq!(p.l2_bytes, 0);
                assert_eq!(p.repeated_read_bytes, repeats);
                if is_direct {
                    assert_eq!(p.dynamic_barriers_per_cta, EventDemand::Conditional(33));
                    assert!(matches!(p.instruction_demand.subgroup_barriers, EventDemand::Conditional(_)));
                }
            }
        }
    }

    use crate::contraction_hierarchy;

    #[test]
    fn apple9_and_apple10_dynamic_m_1384_vs_1385_pricing_and_smem_accounting() {
        use crate::planner::{evaluate_physical_candidates, MissingServiceRates, WorkgroupTraffic};
        use crate::planning::region_compose::LayoutProvenanceFact;
        use seismic_loop_ir::ValId;
        use seismic_operand::{
            DeviceCapabilities, DialectVersionFloor, HardExecutionLimits, MatrixAtomSpec, MatrixElem,
            MatrixLayoutTransparency, MatrixScaleSupport, OperandFormat, PhysicalIdentity,
            StorageCapabilities, SubgroupContract, SubgroupOps,
        };

        let make_metal_dev = |uuid: u8,
                              atom: MatrixAtomSpec,
                              floor: DialectVersionFloor,
                              tc_tflops: f64,
                              l2_bw: f64| {
            DeviceSpec::try_new(
                PhysicalIdentity::Uuid([uuid; 16]),
                DeviceCapabilities {
                    subgroup: SubgroupContract::GuaranteedFixed(32),
                    subgroup_ops: SubgroupOps::FULL,
                    matrix_atoms: vec![atom],
                    packed_dots: vec![],
                    storage: StorageCapabilities {
                        storage_buffer_16bit: true,
                        storage_buffer_8bit: true,
                        workgroup_16bit: true,
                        shader_float16: true,
                        ..StorageCapabilities::default()
                    },
                    float_controls: Default::default(),
                    execution_mode_edges: vec![],
                },
                HardExecutionLimits {
                    max_threads_per_cta: 1024,
                    max_subgroups_per_cta: Some(32),
                    max_local_size: [1024, 1024, 64],
                    residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                        max_ctas_per_sm: 16,
                        max_warps_per_sm: 32,
                        max_regs_per_thread: 128,
                        max_regs_per_sm: 32_768,
                        reg_alloc_granularity: 4,
                    }),
                    max_smem_bytes_per_cta: 32 * 1024,
                    max_static_smem_bytes_per_cta: 32 * 1024,
                    reserved_smem_bytes_per_cta: 0,
                    max_param_bytes: 4096,
                    max_grid_dim: [65_535, 65_535, 65_535],
                    min_buffer_alignment_bytes: 16,
                    supports_in_dispatch_host_poll: true,
                },
                floor,
                contraction_hierarchy(20, true, 9.0, tc_tflops, 273.0, l2_bw),
            )
            .expect("valid Metal DeviceSpec")
        };

        let apple9_dev = make_metal_dev(
            0x91,
            MatrixAtomSpec {
                m: 8,
                n: 8,
                k: 8,
                a: MatrixElem::F16,
                b: MatrixElem::F16,
                acc: MatrixElem::F32,
                scope: MatrixAtomScope::Subgroup,
                required_subgroup_size: Some(32),
                scale_support: MatrixScaleSupport::None,
                layout: MatrixLayoutTransparency::ExplicitLaneMap,
                saturating_accumulation: false,
                mode_edge_index: None,
                loader_a: None,
                loader_b: None,
            },
            DialectVersionFloor::MetalMsl {
                gpu_family: 9,
                msl_major: 3,
                msl_minor: 2,
            },
            15.0,
            1200.0,
        );
        let apple10_dev = make_metal_dev(
            0xA0,
            MatrixAtomSpec {
                m: 32,
                n: 32,
                k: 32,
                a: MatrixElem::F16,
                b: MatrixElem::F16,
                acc: MatrixElem::F32,
                scope: MatrixAtomScope::Subgroup,
                required_subgroup_size: Some(32),
                scale_support: MatrixScaleSupport::None,
                layout: MatrixLayoutTransparency::OpaqueCooperative,
                saturating_accumulation: false,
                mode_edge_index: None,
                loader_a: None,
                loader_b: None,
            },
            DialectVersionFloor::MetalMsl {
                gpu_family: 10,
                msl_major: 4,
                msl_minor: 0,
            },
            45.0,
            1200.0,
        );

        let f16_fmt = OperandFormat::from_registry_name("f16").unwrap();
        let q8_fmt = OperandFormat::from_registry_name("q8g32s").unwrap();
        let precision = PrecisionContract::default();
        let exact_floors = ExactFloorSet::default();
        let provenance = DeclaredProvenance::default();

        let eval_dynamic_m = |dev: &DeviceSpec, m_hi: u64, n_dim: i64, k_dim: i64, exact: bool| {
            let sym_m = ValId(301);
            let mut ve = ValEquiv::default();
            ve.record_bounds(sym_m, Some(1), Some(m_hi));
            ve.record_layout_fact(
                TensorId(0),
                LayoutProvenanceFact {
                    contiguous: true,
                    origin_align_bytes: 16,
                    pitch_align_bytes: 16,
                },
            );
            let spec = ContractSpec {
                domain: WorkDomainId(0),
                batch_axes: vec![],
                m_axes: vec![ContractAxis {
                    axis: AxisId(0),
                    extent: if exact { SymExpr::Const(m_hi as i64) } else { SymExpr::Param(sym_m) },
                }],
                n_axes: vec![ContractAxis {
                    axis: AxisId(1),
                    extent: SymExpr::Const(n_dim),
                }],
                k_axes: vec![ContractAxis {
                    axis: AxisId(2),
                    extent: SymExpr::Const(k_dim),
                }],
                lhs: ContractOperand {
                    tensor: TensorId(0),
                    use_repr: f16_fmt.repr(),
                    access_map: vec![PureExpr::Axis(AxisId(0)), PureExpr::Axis(AxisId(2))],
                    aux_planes: vec![],
                    input_transform: None,
                    exact_floor: false,
                },
                rhs: ContractOperand {
                    tensor: TensorId(1),
                    use_repr: q8_fmt.repr(),
                    access_map: vec![PureExpr::Axis(AxisId(1)), PureExpr::Axis(AxisId(2))],
                    aux_planes: vec![],
                    input_transform: None,
                    exact_floor: false,
                },
                accum_dtype: DType::F32,
                precision_target: Some(ObservableTarget::result(0)),
                exact_floor: false,
                epilogue: None,
                outputs: vec![(ValId(0), DType::F32)],
            };
            let req = ContractProviderRequest {
                guards: &[],
                contract_axes: &ContractAxes {
                    batch_rows: Some(m_hi.try_into().unwrap()),
                    ..Default::default()
                },
                admit_quantized_act_i8: false,
                origin: "lfm3_prefill_pricing_check",
                spec: &spec,
                precision: &precision,
                exact_floors: &exact_floors,
                provenance: &provenance,
                range_proof: NarrowingRangeProof::default(),
                lhs_storage: Some(StorageId(10)),
                rhs_storage: Some(StorageId(11)),
                output: Some((StorageId(12), seismic_lang::registry::dense(seismic_lang::types::DType::F32))),
            };
            let ctx = ProviderPlanContext {
                device: dev,
                val_equiv: &ve,
                is_prefill: true,
                exact_precision: false,
            };
            let res = propose_contract_frontier_for_device_spec(&ctx, dev, None, &req)
                .expect("frontier must succeed");
            let specs: Vec<PhysicalCandidateSpec> = res
                .frontier
                .alternatives
                .iter()
                .map(|&id| res.frontier.arena.get(id).alternative.physical_spec.clone())
                .collect();
            let pick = |suffix| specs.iter().find(|s| s.id.ends_with(suffix))
                .unwrap_or_else(|| panic!("missing {suffix}")).clone();
            let physics = crate::contraction_physics(dev, 9.0, 45.0, 273.0, 1200.0);
            let selected = evaluate_physical_candidates(&specs, &physics).unwrap();
            assert!(selected.cost.service_load.missing.contains(MissingServiceRates::MATRIX_IDENTITY));
            if let MatrixAtomScope::Threadgroup { simdgroups } = dev.capabilities().matrix_atoms[0].scope {
                // The widest 128x64 tile alone consumes 256 F32
                // registers per lane at N=1, over the fixture's 128.
                // All remaining candidates must survive for pricing.
                for rejected in &selected.rejected {
                    assert_eq!(simdgroups.get(), 1);
                    assert!(rejected.id.contains("128x64x32"), "{rejected:?}");
                    assert!(matches!(rejected.reason,
                        crate::planner::CandidateRejectReason::RegsExceedThreadLimit { effective_regs, limit: 128 }
                        if effective_regs >= 256
                    ), "{rejected:?}");
                }
                assert_eq!(selected.unresolved.len() + selected.rejected.len() + 1, specs.len());
                return (pick("64x64x32_s2_da"), pick("64x64x32_s1"));
            }
            assert_eq!(selected.unresolved.len() + 1, specs.len());
            (pick("128x64x32_s2_da"), pick("64x64x32_s1"))
        };

        // The geometry constrains physical participants, never the number
        // of independent output owners. Exercise both direct and staged A.
        for count in [1, 2, 3, 4, 8] {
            let simdgroups = std::num::NonZeroU8::new(count).unwrap();
            let mut atom = apple10_dev.capabilities().matrix_atoms[0].clone();
            atom.scope = MatrixAtomScope::Threadgroup { simdgroups };
            let grouped = make_metal_dev(0xB0 + count, atom, apple10_dev.dialect_floor(), 45.0, 1200.0);
            let (direct, staged) = eval_dynamic_m(&grouped, 1384, 2048, 2048, false);
            for quote in [direct, staged] {
                assert_eq!(quote.block_threads, 32 * u32::from(count));
            }
        }

        for (dev, nax) in [(&apple9_dev, false), (&apple10_dev, true)] {
            let dev_physics = crate::contraction_physics(dev, 9.0, if nax { 45.0 } else { 15.0 }, 273.0, 1200.0);
            for n in [8192_u64, 2048] {
                let mut previous = None;
                for m in [1384_u64, 1385] {
                    let (direct, staged) = eval_dynamic_m(dev, m, n as i64, 2048, false);
                    let exact = eval_dynamic_m(dev, m, n as i64, 2048, true);
                    assert_eq!((&direct, &staged), (&exact.0, &exact.1));
                    let partial = !nax && m == 1385;
                    assert_eq!(direct.dynamic_barriers_per_cta, EventDemand::Exact(65));
                    // One direct-A publication per 8-wide K slice, then
                    // publish/release four masked output fragments.
                    let subgroup = if nax {
                        EventDemand::Inapplicable
                    } else {
                        EventDemand::IfDeviceLocal(if partial { 256 + 2 * 4 } else { 0 })
                    };
                    assert_eq!(direct.instruction_demand.subgroup_barriers, subgroup);
                    let epilogue = if nax { 0 } else { 128 * 64 * 4 };
                    let tail = if partial { 2 * 8 * 2048 * 2 * (n / 64) } else { 0 };
                    let tiles = n / 64 * 11;
                    assert_eq!(direct.workgroup_traffic, Some(WorkgroupTraffic::Launch {
                        read_bytes: (4 * 262_144 + epilogue) * tiles + tail,
                        write_bytes: (262_144 + epilogue) * tiles + tail,
                    }));
                    assert_eq!(staged.dynamic_barriers_per_cta, EventDemand::Exact(128));
                    assert_eq!(staged.workgroup_traffic, Some(WorkgroupTraffic::Launch {
                        read_bytes: (2 * 524_288 + epilogue / 2) * tiles * 2,
                        write_bytes: (524_288 + epilogue / 2) * tiles * 2,
                    }));
                    let direct_cost = evaluate_physical_candidates(std::slice::from_ref(&direct), &dev_physics)
                        .unwrap().cost;
                    if let Some(aligned) = previous {
                        assert_eq!(direct_cost.barrier_us, aligned);
                    }
                    assert_eq!(direct_cost.service_load.missing.contains(MissingServiceRates::SUBGROUP_BARRIER_COUNT), !nax);
                    if !partial {
                        previous = Some(direct_cost.barrier_us);
                    }

                    // A second A reader across N costs more requests than
                    // eleven saved passes over B. No assertion about DRAM
                    // reuse follows from the number of requests.
                    let a = m * 2048 * 2;
                    let w = n * 2048 / u64::from(q8_fmt.elems_per_block())
                        * u64::from(q8_fmt.bytes_per_block());
                    assert_eq!(direct.global_bytes, a + w + m * n * 4);
                    assert_eq!(direct.global_bytes, staged.global_bytes);
                    assert_eq!(direct.estimated_grid, [n / 64, 11, 1]);
                    assert_eq!(staged.estimated_grid, [n / 64, 22, 1]);
                    assert_eq!(direct.repeated_read_bytes, a * (2 * n / 64 - 1) + w * 10);
                    assert_eq!(staged.repeated_read_bytes, a * (n / 64 - 1) + w * 21);
                    assert!(direct.repeated_read_bytes > staged.repeated_read_bytes);
                }
            }
        }
    }

    #[test]
    fn contract_traffic_broadcast_shared_view_and_serial_requests() {
        let f16 = OperandFormat::from_registry_name("f16").unwrap();
        let q8 = OperandFormat::from_registry_name("gguf_q8_0").unwrap();
        let axis = |id, n| ContractAxis { axis: AxisId(id), extent: SymExpr::Const(n) };
        let index = |id| PureExpr::Axis(AxisId(id));
        let mut spec = ContractSpec {
            domain: WorkDomainId(0),
            batch_axes: vec![axis(0, 3)],
            m_axes: vec![axis(1, 2)],
            n_axes: vec![axis(2, 5)],
            k_axes: vec![axis(3, 64)],
            lhs: ContractOperand {
                tensor: TensorId(0), use_repr: f16.repr(),
                access_map: vec![index(1), index(0), index(3)],
                input_transform: None, exact_floor: false, aux_planes: vec![],
            },
            rhs: ContractOperand {
                tensor: TensorId(1), use_repr: q8.repr(),
                access_map: vec![index(2), index(3)],
                input_transform: None, exact_floor: false, aux_planes: vec![],
            },
            accum_dtype: DType::F32, outputs: vec![(ValId(0), DType::F32)],
            epilogue: None, precision_target: None, exact_floor: false,
        };
        let serial = |spec: &ContractSpec, rhs: &OperandFormat, storage| {
            ContractTraffic::new(
                spec, &ValEquiv::default(), [3, 2, 5, 64],
                [&f16, rhs, &f16], [Some(StorageId(0)), Some(StorageId(storage))],
            ).serial()
        };
        let broadcast = serial(&spec, &q8, 1);
        // Six A rows, five B rows at two Q8_0 blocks each, thirty stores.
        assert_eq!(broadcast.global_bytes, 6 * 128 + 5 * 68 + 30 * 2);
        assert_eq!(broadcast.repeated_read_bytes, 24 * 128 + 25 * 68);
        spec.rhs.access_map.insert(0, index(0));
        let batched = serial(&spec, &q8, 1);
        assert_eq!(batched.global_bytes, broadcast.global_bytes + 10 * 68);
        assert_eq!(batched.repeated_read_bytes, broadcast.repeated_read_bytes - 10 * 68);
        spec.rhs.access_map[0] = PureExpr::Val(ValId(1));
        assert_eq!(serial(&spec, &q8, 1), broadcast);

        // Same storage gives possible overlap, never a deletion of requests.
        spec.rhs.use_repr = f16.repr();
        spec.rhs.access_map = vec![index(2), index(0), index(3)];
        let independent = serial(&spec, &f16, 1);
        let shared = serial(&spec, &f16, 0);
        assert_eq!(shared.global_bytes, 15 * 128 + 30 * 2);
        assert_eq!(independent.global_bytes - shared.global_bytes, 6 * 128);
        assert_eq!(shared.repeated_read_bytes - independent.repeated_read_bytes, 6 * 128);
    }

    #[test]
    fn subgroup_barrier_owners_cover_whole_and_partial_strided_visits() {
        // Three tiles on two CTAs. The first CTA revisits the tail.
        // Eight atoms per full tile, then three live atoms (one partial).
        let axis = AxisVisits::representatives(2 * 64 + 17, 64, 8, 2, 2);
        assert_eq!((axis[0].tiles, axis[0].staged, axis[0].live, axis[0].partial), (2, 8, 6, 1));
        // The final tile belongs to the second CTA. Its last atom is
        // owned by subgroup one, while zero owns the most full work.
        let axis = AxisVisits::representatives(4 * 64 + 9, 64, 8, 2, 3);
        assert_eq!((axis[0].tiles, axis[0].staged, axis[0].live, axis[0].partial), (2, 8, 8, 0));
        assert_eq!((axis[3].tiles, axis[3].live, axis[3].partial), (2, 5, 1));
    }

    #[test]
    fn contract_traffic_cuda_lane_stride_distinguishes_serial_and_mrw_loads() {
        let mib = 1 << 20;
        let traffic = ContractTraffic {
            batch: 1, m: 128, n: 512, a_row: 1024, b_row: 1024,
            first_reads: 640 * 1024, stores: 128 * 512 * 4,
        };
        // Each warp requests one uniform X sector and 32 separate W
        // sectors per K step. Full MRW rows visit each sector once.
        assert_eq!(traffic.serial_sector_bytes(512, 128), Some(1056 * mib));
        let loads = traffic.requests(128 * 512, 128 * 512);
        assert_eq!(traffic.vector_sector_bytes(loads), Some(128 * mib));
        assert_eq!(ContractTraffic { n: 511, ..traffic }.serial_sector_bytes(512, 128), None);
        let narrow = ContractTraffic { b_row: 16, ..traffic };
        assert_eq!(narrow.serial_sector_bytes(8, 128), None);
        assert_eq!(narrow.vector_sector_bytes(loads), None);
    }

    #[test]
    fn contract_traffic_vector_counts_tail_requests_under_grid_caps() {
        let traffic = ContractTraffic {
            batch: 1, m: 3, n: 7, a_row: 8, b_row: 8, first_reads: 80, stores: 84,
        };
        let map = MultiRowWarpMapping {
            logical_n: SymExpr::Const(7), logical_m: SymExpr::Const(3),
            tile_n: 4, rows_per_warp: 2, tile_m: 2, subgroup_size: 32,
            code_word_schedule: CodeWordSchedule::FullSubblockPreload,
            access_mode: AccessMode::Default, row_layout: WarpRowLayout::Contiguous,
            segments: Vec::new(),
        };
        let grid = ContractGrid::new([2, 2, 1], [1, 1, 1]).unwrap();
        let dense = traffic.vector(grid, &map, true);
        assert_eq!(dense.global_bytes, 80 + 84);
        assert_eq!(dense.repeated_read_bytes, 4 * (2 * 4 + 4) * 8 - 80);
        let packed = traffic.vector(grid, &map, false);
        assert_eq!(packed.global_bytes, dense.global_bytes);
        assert_eq!(packed.repeated_read_bytes, 4 * (2 * 2 + 4) * 8 - 80);
    }

    #[test]
    fn cost_shape_survives_grid_caps_without_discarding_work() {
        let grid = ContractGrid::new([8, 11, 9], [4, 6, 3]).unwrap();
        assert_eq!(grid.physical, [4, 6, 3]);
        assert_eq!(grid.tiles(), 8 * 11 * 9);
        assert!(ContractGrid::new([1, 1, 1 << 32], [u32::MAX; 3]).is_err());
    }

    #[test]
    fn cost_shape_survives_permutation_flattening_and_wired_symbols() {
        use crate::test_devices::{build_device_spec, TestDeviceParams};

        let device = build_device_spec(TestDeviceParams::default());
        let m = SymExpr::Param(ValId(1));
        let g = SymExpr::Param(ValId(2));
        let n = SymExpr::Param(ValId(3));
        let row_alias = SymExpr::Param(ValId(4));
        let axes = ContractAxes {
            batch_rows: Some(37),
            roles: [
                (m.clone(), ContractAxisRole::Rows),
                (g.clone(), ContractAxisRole::Group),
                (n.clone(), ContractAxisRole::Width),
            ]
            .into(),
        };
        let mut equiv = ValEquiv::default();
        equiv.unify_sym_wired("rows", &m, &row_alias, &mut Vec::new());
        let flattened = SymExpr::Mul(Box::new(n.clone()), Box::new(g.clone()));
        let packed = SymExpr::CeilDiv(Box::new(flattened.clone()), Box::new(SymExpr::Const(17)));
        for (known_groups, groups) in [(None, 1), (Some(3), 3)] {
            if let Some(count) = known_groups {
                equiv.record_known_const(ValId(2), count);
            }
            let ctx = ProviderPlanContext {
                device: &device,
                val_equiv: &equiv,
                is_prefill: true,
                exact_precision: false,
            };
            let probe = |expr: &SymExpr| {
                axes.cost_extent(&ctx, expr, Extent::from_sym_expr(expr, &equiv), None)
            };
            let cost = |expr: &SymExpr| probe(expr).point();
            assert_eq!(probe(&m).priced(), Some(37));
            assert_eq!(probe(&n).priced(), None);
            assert_eq!(probe(&packed).priced(), None);
            assert_eq!(probe(&g).priced(), known_groups);
            assert_eq!(cost(&m), 37);
            assert_eq!(cost(&g), groups);
            assert_eq!(cost(&row_alias), cost(&m));
            assert_eq!(
                cost(&n) * cost(&m) * cost(&g),
                cost(&row_alias) * cost(&flattened)
            );
            assert_eq!(cost(&packed), (cost(&n) * groups).div_ceil(17));
            assert_eq!(cost(&m) * cost(&g) * cost(&n), 37 * groups);
            assert_eq!(
                equiv.eval_sym_u64(&packed),
                None,
                "a price must never prove a bound"
            );
        }
        let mut aligned = equiv.clone();
        aligned.record_divisibility(ValId(1), 8);
        let ctx = ProviderPlanContext {
            device: &device,
            val_equiv: &aligned,
            is_prefill: true,
            exact_precision: false,
        };
        let alias = Extent::from_sym_expr(&row_alias, &aligned);
        let incompatible = axes.cost_extent(&ctx, &row_alias, alias, None);
        assert_eq!(incompatible.priced(), None, "37 rows cannot satisfy alignment 8");
        assert_eq!(incompatible.point(), 8);
        let overflow = SymExpr::Mul(
            Box::new(SymExpr::Const(i64::MAX)),
            Box::new(SymExpr::Const(3)),
        );
        assert_eq!(
            axes.cost_extent(&ctx, &overflow, Extent::from_sym_expr(&overflow, &aligned), None).priced(),
            None,
        );
        equiv.record_known_const(ValId(1), 19);
        equiv.record_bounds(ValId(3), Some(8), Some(512));
        let ctx = ProviderPlanContext {
            device: &device,
            val_equiv: &equiv,
            is_prefill: true,
            exact_precision: false,
        };
        let bounded = SymExpr::Mul(Box::new(row_alias), Box::new(flattened));
        assert_eq!(
            axes.cost_extent(
                &ctx,
                &bounded,
                Extent::from_sym_expr(&bounded, &equiv),
                None
            ).priced(),
            None
        );
    }

    #[test]
    fn cuda_sm86_project_rows_q8_prefill_with_absorbed_epilogue_selects_mma() {
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::registry::representation;
        use seismic_lang::program::{check_module, monomorphize_entry, parse_module, StagedBindings};
        use seismic_loop_ir::compute::lift::lift_monomorphized_entry;
        use seismic_operand::{
            DeviceCapabilities, DialectVersionFloor, HardExecutionLimits, MatrixAtomScope,
            MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency, MatrixScaleSupport,
            PhysicalIdentity, StorageCapabilities, SubgroupContract,
            SubgroupOps,
        };

        let dense_src = include_str!("../../../../../../engine/kernels/computations/dense.seismic");
        let parsed = parse_module(dense_src).expect("parse dense.seismic");
        let checked = check_module(dense_src, &parsed).expect("check dense.seismic");

        let cuda_atoms = vec![
            MatrixAtomSpec {
                m: 16,
                n: 8,
                k: 16,
                a: MatrixElem::F16,
                b: MatrixElem::F16,
                acc: MatrixElem::F32,
                scope: MatrixAtomScope::Subgroup,
                required_subgroup_size: Some(32),
                scale_support: MatrixScaleSupport::None,
                layout: MatrixLayoutTransparency::ExplicitLaneMap,
                saturating_accumulation: false,
                mode_edge_index: None,
                loader_a: None,
                loader_b: None,
            },
            MatrixAtomSpec {
                m: 16,
                n: 8,
                k: 16,
                a: MatrixElem::BF16,
                b: MatrixElem::BF16,
                acc: MatrixElem::F32,
                scope: MatrixAtomScope::Subgroup,
                required_subgroup_size: Some(32),
                scale_support: MatrixScaleSupport::None,
                layout: MatrixLayoutTransparency::ExplicitLaneMap,
                saturating_accumulation: false,
                mode_edge_index: None,
                loader_a: None,
                loader_b: None,
            },
            MatrixAtomSpec {
                m: 16,
                n: 8,
                k: 32,
                a: MatrixElem::S8,
                b: MatrixElem::S8,
                acc: MatrixElem::S32,
                scope: MatrixAtomScope::Subgroup,
                required_subgroup_size: Some(32),
                scale_support: MatrixScaleSupport::None,
                layout: MatrixLayoutTransparency::ExplicitLaneMap,
                saturating_accumulation: false,
                mode_edge_index: None,
                loader_a: None,
                loader_b: None,
            },
        ];
        let cuda_dev = DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0x86u8; 16]),
            DeviceCapabilities {
                subgroup: SubgroupContract::GuaranteedFixed(32),
                subgroup_ops: SubgroupOps::FULL,
                matrix_atoms: cuda_atoms,
                packed_dots: vec![],
                storage: StorageCapabilities {
                    storage_buffer_16bit: true,
                    storage_buffer_8bit: true,
                    workgroup_16bit: true,
                    shader_float16: true,
                    ..StorageCapabilities::default()
                },
                float_controls: Default::default(),
                execution_mode_edges: vec![],
            },
            HardExecutionLimits {
                max_threads_per_cta: 1024,
                max_subgroups_per_cta: Some(32),
                max_local_size: [1024, 1024, 64],
                residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                    max_ctas_per_sm: 16,
                    max_warps_per_sm: 48,
                    max_regs_per_thread: 255,
                    max_regs_per_sm: 65_536,
                    reg_alloc_granularity: 4,
                }),
                max_smem_bytes_per_cta: 101_376,
                max_static_smem_bytes_per_cta: 49_152,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 4096,
                max_grid_dim: [u32::MAX, 65_535, 65_535],
                min_buffer_alignment_bytes: 16,
                supports_in_dispatch_host_poll: true,
            },
            DialectVersionFloor::CudaPtx {
                sm_arch: 86,
                ptx_major: 8,
                ptx_minor: 5,
            },
            contraction_hierarchy(82, false, 35.6, 142.0, 936.0, 2800.0),
        )
        .expect("cuda sm_86 DeviceSpec");
        let cuda_physics = crate::contraction_physics(&cuda_dev, 35.6, 142.0, 936.0, 2800.0);
        let uncached_dev = cuda_dev.clone()
            .with_hierarchy(crate::without_l2(cuda_dev.hierarchy().clone()))
            .unwrap();
        let uncached_physics = crate::contraction_physics(&uncached_dev, 35.6, 142.0, 936.0, 2800.0);

        for (a_name, w_name, y_name, has_scale, known_m, set_gkn) in [
            ("bf16", "q8g32s@mma16", "f32", false, Some(1384u32), true),
            ("bf16", "q8g32s@mma16", "f32", true, Some(1384u32), true),
            ("bf16", "q8g32s@mma16", "f32", false, None, false),
            ("bf16", "q8g32s@mma16", "f32", true, None, false),
            ("bf16", "q8g32s@rows16", "f32", false, None, false),
            ("bf16", "gguf_q8_0", "f32", false, None, false),
            ("bf16", "q8g32s", "f32", false, None, false),
            ("f16", "q8g32s@mma16", "f32", false, None, false),
        ] {
            let mut bindings = StagedBindings::default();
            bindings
                .reprs
                .insert("A".to_owned(), representation(a_name).unwrap());
            bindings
                .reprs
                .insert("W".to_owned(), representation(w_name).unwrap());
            bindings
                .reprs
                .insert("Y".to_owned(), representation(y_name).unwrap());
            bindings
                .optional_ports
                .insert("weight_scale".to_owned(), has_scale);
            bindings
                .optional_ports
                .insert("weight_bound".to_owned(), false);
            if let Some(m) = known_m {
                bindings.known_dims.insert("M".to_owned(), m);
            }
            if set_gkn {
                bindings.known_dims.insert("G".to_owned(), 1);
                bindings.known_dims.insert("K".to_owned(), 8192);
                bindings.known_dims.insert("N".to_owned(), 2048);
            } else {
                bindings.known_dims.insert("G".to_owned(), 1);
                bindings.known_dims.insert("K".to_owned(), 1024);
                bindings.known_dims.insert("N".to_owned(), 1024);
            }

            let precision = PrecisionContract::default_fidelity_margin();
            let mono = monomorphize_entry(
                &checked,
                "project_rows",
                bindings,
                precision.clone(),
            )
            .expect("mono project_rows");
            let lifted = lift_monomorphized_entry(&mono).expect("lift project_rows");

            let composed = crate::planning::region_compose::compose_region_for_device_spec(
                &[crate::planning::region_compose::RegionEntryInput {
                    entry_name: "project_rows".to_string(),
                    bindings_signature: "test".to_string(),
                    program: lifted.program.clone(),
                    port_bindings: Vec::new(),
                    parallel_domain: Default::default(),
                    resource_estimate: Default::default(),
                }],
                crate::planning::region_compose::RegionDispatchRegime::Prefill { batch_m: 1384 },
                &cuda_dev,
            )
            .expect("compose_region");
            let plan_graph = crate::planning::plan_graph::build_plan_graph_from_composed_for_device_spec(
                &composed, &cuda_dev, Some(1384), None, None, None,
            ).expect("plan_graph");
            let alts = crate::planning::partition::propose_plan_graph_alternatives_for_device_spec(
                &plan_graph,
                &composed.program,
                true,
                &cuda_dev,
                false,
                None,
            )
            .expect("propose alts").alternatives;
            assert!(alts.iter().all(|alt| alt.alternative.physical_spec.union_tax_extra_regs == 0));
            let specs: Vec<PhysicalCandidateSpec> = alts
                .iter()
                .map(|ra| ra.alternative.physical_spec.clone())
                .collect();
            // Before realization binds the matrix instruction mode, proposed MMA
            // candidates carry `MATRIX_IDENTITY` and remain unresolved challengers.
            let unresolved = crate::planner::evaluate_physical_candidates(&specs, &cuda_physics).unwrap();
            assert!(!unresolved.unresolved.is_empty());
            let realized_specs: Vec<PhysicalCandidateSpec> = specs
                .iter()
                .map(|s| {
                    let mut r = s.clone();
                    r.compute.realize_default_matrices();
                    r
                })
                .collect();
            let sel = crate::planner::evaluate_physical_candidates(&realized_specs, &uncached_physics)
                .expect("calibrated memory service");
            assert!(sel.cost.service_load.missing.is_empty(), "{sel:?}");
            let winner = &alts[sel.winner_index];
            {
                let nominal_rows = 1384_u64;
                let (n, k) = if set_gkn { (2048_u64, 8192_u64) } else { (1024, 1024) };
                let output_elements = nominal_rows * n;
                let (mma, tile_m, tile_n) = winner
                    .origin_sub_dags
                    .iter()
                    .find_map(|origin| {
                        if let TypedOpExecutionPayload::ContractMap(
                            ContractMapPayload::ContractTensorCoreMma { tile_m, tile_n, .. },
                        ) = &origin.alternative.payload
                        {
                            Some((&origin.alternative.physical_spec, u64::from(*tile_m), u64::from(*tile_n)))
                        } else {
                            None
                        }
                    })
                    .expect("synthetic no-reuse projection must select MMA even with a scaled output");
                let issued_rows = nominal_rows.next_multiple_of(tile_m);
                assert_eq!(mma.total_flops(), (2 * issued_rows * n * k) as f64);
                let w = OperandFormat::from_registry_name(w_name).unwrap();
                let weights =
                    n * k.div_ceil(u64::from(w.elems_per_block())) * u64::from(w.bytes_per_block());
                let activations = nominal_rows * k * 2;
                let mma_bytes = activations + weights + output_elements * 4;
                assert_eq!(mma.global_bytes, mma_bytes);
                assert_eq!(mma.l2_bytes, 0);
                assert_eq!(
                    mma.repeated_read_bytes,
                    activations * (n.div_ceil(tile_n) - 1) + weights * (nominal_rows.div_ceil(tile_m) - 1)
                );
                if !has_scale {
                    assert_eq!(winner.alternative.physical_spec.global_bytes, mma_bytes);
                } else {
                    let movement = winner
                        .origin_sub_dags
                        .iter()
                        .find(|origin| {
                            matches!(
                                origin.alternative.payload,
                                TypedOpExecutionPayload::ContractMap(
                                    ContractMapPayload::Map { .. }
                                )
                            )
                        })
                        .expect("scaled output has a movement operation");
                    assert!(
                        !movement.alternative.physical_spec.is_symbolic(),
                        "scale work must be bound at the supplied rows: {:?} {:?}",
                        composed.program.views, plan_graph.ops,
                    );
                    assert_eq!(
                        movement.alternative.physical_spec.total_flops(),
                        output_elements as f64,
                        "one multiplication by the shared scalar per output",
                    );
                    assert_eq!(
                        movement.alternative.physical_spec.global_bytes,
                        8 * output_elements + 4
                    );
                    assert_eq!(
                        movement.alternative.physical_spec.repeated_read_bytes,
                        4 * (output_elements - 1)
                    );
                }
            }
            if !has_scale {
                assert_eq!(
                    plan_graph.ops.len(),
                    1,
                    "project_rows (A={a_name}, W={w_name}, Y={y_name}, scale=false) direct terminal store epilogue must not emit a duplicate Map op in PlanGraph"
                );
                assert_eq!(
                    winner.launch_units.len(),
                    1,
                    "project_rows (A={a_name}, W={w_name}, Y={y_name}, scale=false) must emit 1 launch"
                );
                assert_eq!(
                    winner.alternative.physical_spec.union_tax_extra_regs, 0,
                    "direct terminal store/cast epilogue must incur 0 extra union-tax registers"
                );
                assert!(
                    matches!(
                        winner.alternative.payload,
                        TypedOpExecutionPayload::ContractMap(
                            ContractMapPayload::ContractTensorCoreMma { .. }
                        )
                    ),
                    "project_rows (A={a_name}, W={w_name}, Y={y_name}, scale=false, set_gkn={set_gkn}) synthetic no-reuse winner must be ContractTensorCoreMma, got {:?} (gbytes={})",
                    winner.alternative.diagnostic_label,
                    winner.alternative.physical_spec.global_bytes,
                );
            }
        }

    }

    #[test]
    fn phase2b_intel_amx_s8_admitted_priced_and_precision_gated() {
        use seismic_lang::precision::{DeclaredProvenance, ObservableTarget, PrecisionContract};
        use seismic_lang::program::ExactFloorSet;
        use seismic_loop_ir::compute::{ContractAxis, ContractOperand, ContractSpec};
        use seismic_loop_ir::{AxisId, PureExpr, StorageId, SymExpr, TensorId, ValId, WorkDomainId};
        use seismic_operand::recipe::ExecutionModeKind;
        use seismic_operand::{
            DeviceSpec, DialectVersionFloor, ExecutionModeEdge, MatrixAtomScope, MatrixAtomSpec,
            MatrixElem, MatrixLayoutTransparency, MatrixScaleSupport,
        };

        let (id, mut caps, mut limits, dialect, hierarchy) =
            crate::test_devices::build_device_spec(crate::test_devices::TestDeviceParams {
                dialect_floor: DialectVersionFloor::CpuIsa {
                    simd_lanes: 16,
                    arch: seismic_operand::CpuArchKind::X86_64,
                },
                subgroup_sizes: [1, 1],
                ..Default::default()
            })
            .into_parts();
        limits.residency = seismic_operand::ResidencyLimits::Cpu;
        caps.execution_mode_edges.push(ExecutionModeEdge {
            kind: ExecutionModeKind::TileConfig,
            enter_cost_ns: 20,
            exit_cost_ns: 20,
            clobbers_vector_regs: false,
            cluster_shared_unit: false,
        });
        let amx_s8 = MatrixAtomSpec {
            m: 16,
            n: 16,
            k: 64,
            a: MatrixElem::S8,
            b: MatrixElem::S8,
            acc: MatrixElem::S32,
            scope: MatrixAtomScope::Thread,
            required_subgroup_size: None,
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::ExplicitLaneMap,
            saturating_accumulation: false,
            mode_edge_index: Some(0),
            loader_a: None,
            loader_b: None,
        };
        let amx_bf16 = MatrixAtomSpec {
            m: 16,
            n: 16,
            k: 32,
            a: MatrixElem::BF16,
            b: MatrixElem::BF16,
            acc: MatrixElem::F32,
            scope: MatrixAtomScope::Thread,
            required_subgroup_size: None,
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::ExplicitLaneMap,
            saturating_accumulation: false,
            mode_edge_index: Some(0),
            loader_a: None,
            loader_b: None,
        };
        caps.matrix_atoms.push(amx_s8);
        caps.matrix_atoms.push(amx_bf16);
        let amx_cpu = DeviceSpec::try_new(id, caps, limits, dialect, hierarchy).unwrap();

        let f32_repr = OperandFormat::from_registry_name("f32").unwrap().repr();
        let bf16_repr = OperandFormat::from_registry_name("bf16").unwrap().repr();
        let q8_repr = OperandFormat::from_registry_name("gguf_q8_0").unwrap().repr();
        let make_spec = |lhs_repr, rhs_repr| ContractSpec {
            domain: WorkDomainId(0),
            batch_axes: vec![ContractAxis { axis: AxisId(3), extent: SymExpr::Const(2) }],
            m_axes: vec![ContractAxis { axis: AxisId(0), extent: SymExpr::Const(32) }],
            n_axes: vec![ContractAxis { axis: AxisId(1), extent: SymExpr::Const(64) }],
            k_axes: vec![ContractAxis { axis: AxisId(2), extent: SymExpr::Const(256) }],
            lhs: ContractOperand {
                tensor: TensorId(0),
                access_map: vec![PureExpr::Axis(AxisId(3)), PureExpr::Axis(AxisId(0)), PureExpr::Axis(AxisId(2))],
                use_repr: lhs_repr,
                input_transform: None,
                exact_floor: false,
                aux_planes: vec![],
            },
            rhs: ContractOperand {
                tensor: TensorId(1),
                access_map: vec![PureExpr::Axis(AxisId(3)), PureExpr::Axis(AxisId(1)), PureExpr::Axis(AxisId(2))],
                use_repr: rhs_repr,
                input_transform: None,
                exact_floor: false,
                aux_planes: vec![],
            },
            accum_dtype: DType::F32,
            outputs: vec![(ValId(0), DType::F32)],
            epilogue: None,
            exact_floor: false,
            precision_target: Some(ObservableTarget::result(0)),
        };

        let facts = ValEquiv::default();
        let ctx = ProviderPlanContext {
            device: &amx_cpu,
            val_equiv: &facts,
            is_prefill: true,
            exact_precision: false,
        };
        let floors = ExactFloorSet::default();
        let prov = DeclaredProvenance::default();
        let axes = ContractAxes::default();
        let std_prec = PrecisionContract::default_fidelity_margin();

        // 1. Quantized F32 x gguf_q8_0 MUST be rejected by AMX S8 until a dedicated
        //    AMX group-fold lowerer exists (never pass raw F32/Q8_0 bytes or raw S32 into F32).
        let q8_spec = make_spec(f32_repr, q8_repr);
        let q8_req = ContractProviderRequest {
            guards: &[],
            contract_axes: &axes,
            admit_quantized_act_i8: false,
            origin: "amx_s8_batched_rejected",
            spec: &q8_spec,
            precision: &std_prec,
            exact_floors: &floors,
            provenance: &prov,
            range_proof: NarrowingRangeProof::default(),
            lhs_storage: Some(StorageId(0)),
            rhs_storage: Some(StorageId(1)),
            output: Some((StorageId(2), f32_repr)),
        };
        let q8_res = propose_contract_frontier_for_device_spec(&ctx, &amx_cpu, None, &q8_req)
            .expect("quantized frontier must succeed");
        assert!(
            !q8_res
                .frontier
                .entries()
                .any(|e| e.alternative.diagnostic_label == "contract_cpu_matrix"),
            "AMX S8 must reject unlowered QuantizeActivationI8 / quantized-B inputs"
        );

        // 2. Dense BF16 x BF16 batched G IS admitted & priced on AMX, and rejected under Exact.
        let bf16_spec = make_spec(bf16_repr, bf16_repr);
        let bf16_req = ContractProviderRequest {
            origin: "amx_bf16_batched",
            spec: &bf16_spec,
            ..q8_req.clone()
        };
        let bf16_res = propose_contract_frontier_for_device_spec(&ctx, &amx_cpu, None, &bf16_req)
            .expect("AMX BF16 batched frontier must succeed");
        assert!(
            bf16_res.frontier.entries().any(|e| {
                e.alternative.diagnostic_label == "contract_cpu_matrix"
                    && e.alternative.physical_spec.id.contains("BF16")
                    && e.alternative.physical_spec.instruction_demand.unresolved.is_empty()
            }),
            "Batched Intel AMX BF16 candidate MUST be admitted & priced, rejected: {:?}",
            bf16_res.frontier.rejected_reasons
        );
        let exact_req = ContractProviderRequest {
            precision: &PrecisionContract::Exact,
            ..bf16_req
        };
        let exact_res = propose_contract_frontier_for_device_spec(&ctx, &amx_cpu, None, &exact_req)
            .expect("exact frontier");
        assert!(
            !exact_res
                .frontier
                .entries()
                .any(|e| e.alternative.diagnostic_label == "contract_cpu_matrix"),
            "Intel AMX BF16 must be rejected under PrecisionContract::Exact"
        );
    }

    #[test]
    fn phase2b_coupled_contract_tile_budget_respects_register_limits() {
        let cuda = crate::test_devices::build_device_spec(crate::test_devices::TestDeviceParams::default());
        let fits = evaluate_coupled_contract_tile_budget(&cuda, 2, 16, 32, 16);
        assert!(fits.fits_register_limit);
        assert_eq!(fits.total_regs, 2 * 32 + 16 + 16);

        let overflows = evaluate_coupled_contract_tile_budget(&cuda, 2, 32, 128, 32);
        assert!(!overflows.fits_register_limit);
    }

    #[test]
    fn contract_split_families_o1_and_bit_for_bit_parity_qwen35_ssm_alpha() {
        use crate::identity::{BoundaryContract, CodeFamilyKey};
        use crate::planning::family::{
            LegalParamDomain, ParamBinding, ParametricSplitKind, RealizationFamily,
        };
        use seismic_lang::registry::representation;
        use seismic_loop_ir::compute::{EntryInstanceId, SourceOrigin};
        use seismic_loop_ir::{StmtId, ValId};
        use std::time::Instant;

        let cuda = crate::test_devices::build_device_spec(crate::test_devices::TestDeviceParams {
            dialect_floor: DialectVersionFloor::CudaPtx {
                sm_arch: 120,
                ptx_major: 8,
                ptx_minor: 7,
            },
            max_grid_dim: [65535, 65535, 65535],
            ..Default::default()
        });
        let f32_repr = representation("f32").unwrap();
        let spec = ContractSpec {
            domain: seismic_loop_ir::WorkDomainId(0),
            batch_axes: vec![],
            m_axes: vec![ContractAxis {
                axis: AxisId(0),
                extent: SymExpr::Const(1),
            }],
            n_axes: vec![ContractAxis {
                axis: AxisId(1),
                extent: SymExpr::Const(32),
            }],
            k_axes: vec![ContractAxis {
                axis: AxisId(2),
                extent: SymExpr::Const(2560),
            }],
            lhs: ContractOperand {
                tensor: TensorId(0),
                access_map: vec![],
                use_repr: f32_repr,
                input_transform: None,
                exact_floor: false,
                aux_planes: vec![],
            },
            rhs: ContractOperand {
                tensor: TensorId(1),
                access_map: vec![],
                use_repr: f32_repr,
                input_transform: None,
                exact_floor: false,
                aux_planes: vec![],
            },
            accum_dtype: DType::F32,
            outputs: vec![(ValId(0), DType::F32)],
            epilogue: None,
            exact_floor: false,
            precision_target: Some(ObservableTarget::result(0)),
        };
        let facts = ValEquiv::default();
        let ctx = ProviderPlanContext {
            device: &cuda,
            val_equiv: &facts,
            is_prefill: false,
            exact_precision: false,
        };
        let floors = ExactFloorSet::default();
        let prov = DeclaredProvenance::default();
        let axes = ContractAxes::default();
        let std_prec = PrecisionContract::default_fidelity_margin();
        let req = ContractProviderRequest {
            guards: &[],
            contract_axes: &axes,
            admit_quantized_act_i8: false,
            origin: "qwen35_4b_ssm_alpha",
            spec: &spec,
            precision: &std_prec,
            exact_floors: &floors,
            provenance: &prov,
            range_proof: NarrowingRangeProof::default(),
            lhs_storage: Some(StorageId(0)),
            rhs_storage: Some(StorageId(1)),
            output: Some((StorageId(2), f32_repr)),
        };
        let origin = SourceOrigin {
            entry_instance: EntryInstanceId(0),
            stmt_id: StmtId(7),
        };

        // Warm once then time O(1) zero-expansion family proposal on F32 (1, 32, 2560).
        let _warmup = propose_contract_families_with_views(&ctx, &cuda, None, &req, origin, None, None)
            .expect("warmup family proposal must succeed");
        let start = Instant::now();
        let fam_res = propose_contract_families_with_views(&ctx, &cuda, None, &req, origin, None, None)
            .expect("family proposal must succeed");
        let elapsed = start.elapsed();

        assert!(
            elapsed.as_secs_f64() * 1e3 < 2.0,
            "propose_contract_families_with_views on F32 (2560, 32) took {:.3} ms (must be < 2 ms!)",
            elapsed.as_secs_f64() * 1e3,
        );
        let singleton_count = fam_res.frontier.singleton_count();
        let parametric_count = fam_res.frontier.parametric_count();
        assert!(singleton_count >= 5, "expected direct MRW + exact serial singletons, got {singleton_count}");
        assert!(parametric_count >= 5, "expected parametric split-K families, got {parametric_count}");
        assert!(
            fam_res.frontier.len() <= 20,
            "expected O(1) families (~11), got {}",
            fam_res.frontier.len()
        );

        // Compare bit-for-bit against full flat frontier expansion across sampled S.
        let legacy_res = propose_contract_with_views(&ctx, &cuda, None, &req, None, None)
            .expect("flat frontier proposal must succeed");

        // Index flat split entries by partial physical ID (`{base_id}_partial_{s}`).
        let mut flat_by_partial_id: std::collections::HashMap<&str, &FrontierAlternative> =
            std::collections::HashMap::new();
        for entry in legacy_res.frontier.entries() {
            if let TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractMultiRowWarp {
                realization,
                ..
            }) = &entry.alternative.payload
            {
                if realization.split.is_some() {
                    flat_by_partial_id
                        .insert(entry.alternative.physical_spec.id.as_str(), entry);
                }
            }
        }

        let sampled_s: &[u32] = &[2, 3, 4, 8, 16, 32, 64, 80, 128, 1373, 2560];
        for fam_entry in &fam_res.frontier.families {
            let RealizationFamily::Parametric(fam) = fam_entry else {
                continue;
            };
            assert_eq!(fam.domain, LegalParamDomain::Interval { lo: 2, hi: 2560 });
            assert_eq!(fam.code_family, CodeFamilyKey::from_coupled_group(&fam.base));
            assert_eq!(
                fam.boundary,
                BoundaryContract::from_frontier(&fam.base.merged, None)
            );
            let ParametricSplitKind::ContractSplit(ref spec_fam) = fam.kind else {
                panic!("expected ContractSplit parametric family");
            };

            // Reuse ONE scratch buffer pair across all sampled S (zero-alloc invariant).
            let (mut scratch_partial, mut scratch_merge) = fam.scratch_specs();
            scratch_partial.id = "UNTOUCHED_PARTIAL".to_string();
            scratch_merge.id = "UNTOUCHED_MERGE".to_string();

            for &s in sampled_s {
                let expected_partial_id = format!("{}_partial_{s}", spec_fam.base_id);
                let ref_entry = flat_by_partial_id
                    .get(expected_partial_id.as_str())
                    .unwrap_or_else(|| panic!("missing flat split entry {expected_partial_id}"));
                let ref_partial = &ref_entry.alternative.physical_spec;
                let ref_merge = ref_entry.alternative.phases[1]
                    .launch_spec
                    .as_ref()
                    .expect("flat merge phase");
                let expected_bytes = spec_fam.output_elements * 4 * u64::from(s);

                let fam_bytes = fam
                    .eval_specs_into(s, &mut scratch_partial, &mut scratch_merge)
                    .expect("eval_specs_into must succeed");
                assert_eq!(fam_bytes, expected_bytes, "S={s} internal bytes");
                assert_eq!(scratch_partial.id, "UNTOUCHED_PARTIAL");
                assert_eq!(scratch_merge.id, "UNTOUCHED_MERGE");

                assert_eq!(scratch_partial.block_threads, ref_partial.block_threads, "S={s}");
                assert_eq!(scratch_partial.subgroup_width, ref_partial.subgroup_width, "S={s}");
                assert_eq!(scratch_partial.estimated_grid, ref_partial.estimated_grid, "S={s}");
                assert_eq!(scratch_partial.smem_bytes, ref_partial.smem_bytes, "S={s}");
                assert_eq!(scratch_partial.regs_per_thread, ref_partial.regs_per_thread, "S={s}");
                assert_eq!(
                    scratch_partial.union_tax_extra_regs, ref_partial.union_tax_extra_regs,
                    "S={s}"
                );
                assert_eq!(scratch_partial.global_bytes, ref_partial.global_bytes, "S={s}");
                assert_eq!(scratch_partial.l2_bytes, ref_partial.l2_bytes, "S={s}");
                assert_eq!(
                    scratch_partial.repeated_read_bytes, ref_partial.repeated_read_bytes,
                    "S={s}"
                );
                assert_eq!(scratch_partial.compute, ref_partial.compute, "S={s}");
                assert_eq!(
                    scratch_partial.instruction_demand, ref_partial.instruction_demand,
                    "S={s}"
                );
                assert_eq!(
                    scratch_partial.workgroup_traffic, ref_partial.workgroup_traffic,
                    "S={s}"
                );
                assert_eq!(
                    scratch_partial.dynamic_barriers_per_cta, ref_partial.dynamic_barriers_per_cta,
                    "S={s}"
                );
                assert_eq!(scratch_partial.launch_count, ref_partial.launch_count, "S={s}");

                assert_eq!(scratch_merge.block_threads, ref_merge.block_threads, "S={s}");
                assert_eq!(scratch_merge.subgroup_width, ref_merge.subgroup_width, "S={s}");
                assert_eq!(scratch_merge.estimated_grid, ref_merge.estimated_grid, "S={s}");
                assert_eq!(scratch_merge.smem_bytes, ref_merge.smem_bytes, "S={s}");
                assert_eq!(scratch_merge.regs_per_thread, ref_merge.regs_per_thread, "S={s}");
                assert_eq!(scratch_merge.global_bytes, ref_merge.global_bytes, "S={s}");
                assert_eq!(scratch_merge.l2_bytes, ref_merge.l2_bytes, "S={s}");
                assert_eq!(
                    scratch_merge.repeated_read_bytes, ref_merge.repeated_read_bytes,
                    "S={s}"
                );
                assert_eq!(scratch_merge.compute, ref_merge.compute, "S={s}");
                assert_eq!(
                    scratch_merge.instruction_demand, ref_merge.instruction_demand,
                    "S={s}"
                );
                assert_eq!(
                    scratch_merge.workgroup_traffic, ref_merge.workgroup_traffic,
                    "S={s}"
                );
                assert_eq!(
                    scratch_merge.dynamic_barriers_per_cta, ref_merge.dynamic_barriers_per_cta,
                    "S={s}"
                );
                assert_eq!(scratch_merge.launch_count, ref_merge.launch_count, "S={s}");
            }

            // On-demand materialization preserves CodeFamilyKey and formats lazy IDs.
            let mat = fam.materialize(ParamBinding::Split(64));
            assert_eq!(
                mat.alternative.physical_spec.id,
                format!("{}_partial_64", spec_fam.base_id)
            );
            assert_eq!(
                mat.alternative.phases[1].launch_spec.as_ref().unwrap().id,
                format!("{}_merge_64", spec_fam.base_id)
            );
            let mat_group = crate::planning::partition::CoupledGroupAlternative::direct(origin, 2, mat);
            assert_eq!(CodeFamilyKey::from_coupled_group(&mat_group), fam.code_family);
        }
    }
}
