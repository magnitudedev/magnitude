//! Constructive, admission-gated algebraic prover for loop reductions.
//!
//! Replaces syntactic bag-of-ops pattern matching (`is_online_softmax_carry_pattern`)
//! with a fail-closed AST prover over both SSA scalar carries (`Stmt::For::carries`)
//! and loop-local `TensorRole::Scratch` carries with reduction-invariant indices.
//!
//! Key invariants (EP1-EP3):
//! - **Per-use precision admission:** `ReductionAdmissionPolicy::Exact` forbids
//!   non-associative floating-point rewrites (F32/F16/BF16 `Add`/`Mul`/`Fma` and
//!   `AffineRescaledOnlineMerge`), returning `OrderedOnly`. `Admitted` permits
//!   algebraic rewrites only when the exact zero-residual algebraic law is proven.
//! - **Explicit validity bit:** `AffineRescaledOnlineMerge` partial state always
//!   carries an explicit `valid: bool` bit for empty partitions rather than testing
//!   `denom == 0.0`, preserving exact numerator validity even under signed-zero-mass
//!   cancellation (`+1, -1`).

use std::collections::{HashMap, HashSet};

use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::registry::{representation_info, RepresentationKind};
use seismic_lang::syntax::ast::UnaryOp;
use seismic_lang::types::DType;
use seismic_loop_ir::{
    AxisId, Block, ControlScopeId, LoopProgram, PrecisionContract, PureBinaryOp, PureExpr,
    PureMathOp, RegionParam, RegionValue, ScopeTree, Stmt, StmtId, SymExpr, TensorId, TensorRole,
    ValId, WorkDomainId,
};

use crate::{PartialMergeSpec, ValueResidency};

/// Per-use precision admission policy governing algebraic reduction rewrites.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReductionAdmissionPolicy {
    /// Preserve exact source evaluation order and rounding: forbids non-associative
    /// floating-point reassociation (`F32`/`F16`/`BF16` `Add`/`Mul`/`Fma`/`Exp`/`Exp2`).
    Exact,
    /// Numerically admitted under the precision contract: permits proven associative
    /// monoids and exact zero-residual affine-rescaled online merges.
    Admitted,
}

impl From<&PrecisionContract> for ReductionAdmissionPolicy {
    fn from(precision: &PrecisionContract) -> Self {
        if precision.is_exact() || precision.has_any_exact_observable() {
            Self::Exact
        } else {
            Self::Admitted
        }
    }
}

/// Uniform handle for a loop-carried state variable, whether carried in SSA
/// `Stmt::For::carries` or in a loop-local `TensorRole::Scratch` array whose
/// index tuple is strictly invariant with respect to the reduction axis `R`.
#[derive(Clone, Debug, PartialEq)]
pub enum CarryCarrier {
    Ssa {
        val: ValId,
        dtype: DType,
        init: PureExpr,
        next: PureExpr,
    },
    ScratchTensor {
        tensor: TensorId,
        dtype: DType,
        /// Axes indexing this state element inside the loop body (strictly
        /// independent of the reduction axis `R`).
        state_axes: Vec<AxisId>,
        /// Extents of `state_axes`.
        state_extents: Vec<SymExpr>,
        /// Proven initialization expression before the loop (if statically uniform).
        init: Option<PureExpr>,
        /// Symbolic SSA expression stored back into `tensor[state_axes]` at iteration end.
        next: PureExpr,
    },
}

impl CarryCarrier {
    pub fn dtype(&self) -> DType {
        match self {
            Self::Ssa { dtype, .. } | Self::ScratchTensor { dtype, .. } => *dtype,
        }
    }

    pub fn next_expr(&self) -> &PureExpr {
        match self {
            Self::Ssa { next, .. } | Self::ScratchTensor { next, .. } => next,
        }
    }
}

/// Proven associative binary monoid operator over a single carry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MonoidOp {
    Add,
    Mul,
    Max,
    Min,
    BitAnd,
    BitOr,
    BitXor,
}

/// Proven exact homomorphism `phi(a + b) = phi(a) * phi(b)` used for
/// affine-rescaled online merges.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RescaleHomomorphism {
    Exp,
    Exp2,
}

/// Proven ordering semilattice operator for the running pivot carry `m`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PivotOp {
    /// `m' = max(m, s)` with identity `-inf`, rescale `phi(m - m')`, weight `phi(s - m')`.
    Max,
    /// `m' = min(m, s)` with identity `+inf`, rescale `phi(m' - m)`, weight `phi(m' - s)`.
    Min,
}

/// Constructive algebraic proof of a reduction loop's carry transition law.
#[derive(Clone, Debug, PartialEq)]
pub enum ReductionAlgebraProof {
    /// Independent associative monoids over one or more carries:
    /// `c_i' = op_i(c_i, elem_i)` with zero cross-carry dependence.
    PureMonoid {
        carries: Vec<(CarryCarrier, MonoidOp, PureExpr)>,
    },
    /// Proven affine-rescaled online merge:
    /// - Pivot:   `m' = pivot_op(m, score_expr)`
    /// - Rescale: `carry_scale = phi(signed_diff(m, m'))`
    /// - Weight:  `fresh_weight = phi(signed_diff(score_expr, m'))`
    /// - Mass:    `l_j' = l_j * carry_scale + fresh_weight * mass_weight_j`
    /// - Acc:     `o_k' = o_k * carry_scale + fresh_weight * value_expr_k`
    ///
    /// Partial states always carry an explicit `valid: bool` bit (`validity_bit: true`)
    /// so empty partitions are never confused with signed-zero-mass cancellation.
    AffineRescaledOnlineMerge {
        pivot: CarryCarrier,
        pivot_op: PivotOp,
        homomorphism: RescaleHomomorphism,
        score_expr: PureExpr,
        mass_carries: Vec<(CarryCarrier, PureExpr)>,
        weighted_carries: Vec<(CarryCarrier, PureExpr)>,
        step_guard: Option<PureExpr>,
        validity_bit: bool,
    },
}

/// Fail-closed outcome of algebraic reduction analysis.
#[derive(Clone, Debug, PartialEq)]
pub enum ReductionProofResult {
    Proven(ReductionAlgebraProof),
    OrderedOnly { reason: String },
}

/// Extract loop-local `TensorRole::Scratch` carriers from `loop_body` whose every
/// load and store uses the exact same index tuple independent of `reduction_axis`.
pub fn extract_scratch_carriers(
    reduction_axis: AxisId,
    loop_body: &Block,
    program: &LoopProgram,
    scratch_owners: &HashMap<TensorId, ControlScopeId>,
) -> Vec<CarryCarrier> {
    let scope_tree = ScopeTree::build(&program.body);
    let tensor_map: HashMap<TensorId, _> = program.tensors.iter().map(|t| (t.id, t)).collect();
    let mut loads: HashMap<TensorId, Vec<(ValId, Vec<PureExpr>, Vec<(PureExpr, bool)>)>> =
        HashMap::new();
    let mut stores: HashMap<TensorId, Vec<(PureExpr, Vec<PureExpr>, Vec<(PureExpr, bool)>)>> =
        HashMap::new();

    fn collect_accesses(
        block: &Block,
        path_preds: &mut Vec<(PureExpr, bool)>,
        loads: &mut HashMap<TensorId, Vec<(ValId, Vec<PureExpr>, Vec<(PureExpr, bool)>)>>,
        stores: &mut HashMap<TensorId, Vec<(PureExpr, Vec<PureExpr>, Vec<(PureExpr, bool)>)>>,
    ) {
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::Load {
                    dst,
                    tensor,
                    indices,
                    ..
                } => {
                    loads
                        .entry(*tensor)
                        .or_default()
                        .push((*dst, indices.clone(), path_preds.clone()));
                }
                Stmt::Store {
                    tensor,
                    indices,
                    value,
                    ..
                } => {
                    stores
                        .entry(*tensor)
                        .or_default()
                        .push((value.clone(), indices.clone(), path_preds.clone()));
                }
                Stmt::For { body, .. } => collect_accesses(body, path_preds, loads, stores),
                Stmt::If {
                    cond,
                    then_block,
                    else_block,
                    ..
                } => {
                    path_preds.push((cond.clone(), true));
                    collect_accesses(then_block, path_preds, loads, stores);
                    path_preds.pop();
                    path_preds.push((cond.clone(), false));
                    collect_accesses(else_block, path_preds, loads, stores);
                    path_preds.pop();
                }
                Stmt::While {
                    cond_block,
                    cond,
                    body,
                    ..
                } => {
                    collect_accesses(cond_block, path_preds, loads, stores);
                    path_preds.push((cond.clone(), true));
                    collect_accesses(body, path_preds, loads, stores);
                    path_preds.pop();
                }
                _ => {}
            }
        }
    }

    let mut path_preds = Vec::new();
    collect_accesses(loop_body, &mut path_preds, &mut loads, &mut stores);

    let mut carriers = Vec::new();
    let mut tids: Vec<TensorId> = stores.keys().copied().collect();
    tids.sort_by_key(|t| t.0);

    for tid in tids {
        let Some(decl) = tensor_map.get(&tid) else {
            continue;
        };
        if decl.role != TensorRole::Scratch {
            continue;
        }
        let Some(&owner_scope) = scratch_owners.get(&tid) else {
            continue;
        };
        if owner_scope == loop_body.scope
            || !scope_tree.is_inside(loop_body.scope, owner_scope)
        {
            continue;
        }
        let Some(t_loads) = loads.get(&tid) else {
            continue;
        };
        let Some(t_stores) = stores.get(&tid) else {
            continue;
        };
        if t_stores.len() != 1 || t_loads.is_empty() {
            continue;
        }
        let (next_val, store_idx, store_preds) = &t_stores[0];
        // A conditional store inside `Stmt::If` / `Stmt::While` has a non-empty
        // path predicate and is NOT an unconditional monoid carry update.
        if !store_preds.is_empty() {
            continue;
        }
        if store_idx
            .iter()
            .any(|idx| expr_references_axis(idx, reduction_axis))
        {
            continue;
        }
        if !t_loads
            .iter()
            .all(|(_, idx, load_preds)| idx == store_idx && load_preds.is_empty())
        {
            continue;
        }
        let mut state_axes = Vec::new();
        for idx in store_idx {
            collect_axes_in_expr(idx, &mut state_axes);
        }
        let RepresentationKind::Dense(elem_dtype) = representation_info(decl.view.repr).kind else {
            continue;
        };
        let state_extents = decl.view.extents.clone();
        carriers.push(CarryCarrier::ScratchTensor {
            tensor: tid,
            dtype: elem_dtype,
            state_axes,
            state_extents,
            init: None,
            next: next_val.clone(),
        });
    }
    carriers
}

/// Constructively prove the algebraic reduction law of `loop_body` over `carries`,
/// strictly gated by `admission_policy`.
pub fn prove_reduction_algebra(
    loop_body: &Block,
    carries: &[CarryCarrier],
    admission_policy: ReductionAdmissionPolicy,
) -> ReductionProofResult {
    if carries.is_empty() {
        return ReductionProofResult::OrderedOnly {
            reason: "reduction has zero carries".to_string(),
        };
    }

    let scratch_carry_tensors: HashSet<TensorId> = carries
        .iter()
        .filter_map(|c| match c {
            CarryCarrier::ScratchTensor { tensor, .. } => Some(*tensor),
            CarryCarrier::Ssa { .. } => None,
        })
        .collect();

    if let Some(reason) = check_disallowed_side_effects(loop_body, &scratch_carry_tensors, false) {
        return ReductionProofResult::OrderedOnly { reason };
    }

    // Build canonical SSA definition map and map each carrier to a canonical ValId.
    // For ScratchTensor carries, map every Load from that tensor to a synthetic canonical ValId.
    let mut val_defs: HashMap<ValId, PureExpr> = HashMap::new();
    let mut max_val_id = 0u32;
    collect_val_defs_and_max(loop_body, &mut val_defs, &mut max_val_id);
    for c in carries {
        if let CarryCarrier::Ssa { val, .. } = c {
            max_val_id = max_val_id.max(val.0);
        }
    }

    let mut canonical_vals: Vec<ValId> = Vec::with_capacity(carries.len());
    let mut scratch_tensor_to_val: HashMap<TensorId, ValId> = HashMap::new();
    for c in carries {
        match c {
            CarryCarrier::Ssa { val, .. } => canonical_vals.push(*val),
            CarryCarrier::ScratchTensor { tensor, .. } => {
                max_val_id = max_val_id.saturating_add(1);
                let syn = ValId(max_val_id);
                scratch_tensor_to_val.insert(*tensor, syn);
                canonical_vals.push(syn);
            }
        }
    }
    if !scratch_tensor_to_val.is_empty() {
        bind_scratch_loads_to_canonical(loop_body, &scratch_tensor_to_val, &mut val_defs);
    }

    let carry_set: HashSet<ValId> = canonical_vals.iter().copied().collect();

    // Case A: PureMonoid proof across all carries.
    if let Some(result) =
        try_prove_pure_monoid(carries, &canonical_vals, &carry_set, &val_defs, admission_policy)
    {
        return result;
    }

    // Case B: AffineRescaledOnlineMerge proof.
    try_prove_affine_rescaled_online_merge(
        carries,
        &canonical_vals,
        &carry_set,
        &val_defs,
        admission_policy,
    )
}

fn try_prove_pure_monoid(
    carries: &[CarryCarrier],
    canonical_vals: &[ValId],
    carry_set: &HashSet<ValId>,
    val_defs: &HashMap<ValId, PureExpr>,
    admission_policy: ReductionAdmissionPolicy,
) -> Option<ReductionProofResult> {
    let mut proven_carries = Vec::with_capacity(carries.len());

    for (carrier, &cval) in carries.iter().zip(canonical_vals.iter()) {
        let other_carries: HashSet<ValId> = carry_set
            .iter()
            .copied()
            .filter(|&v| v != cval)
            .collect();
        let expanded = expand_expr(carrier.next_expr(), val_defs, carry_set);
        if depends_on_any(&expanded, &other_carries) {
            return None;
        }

        let (op, fresh, from_select) = match_monoid_update(&expanded, cval)?;
        if depends_on_any(&fresh, carry_set) {
            return None;
        }

        if admission_policy == ReductionAdmissionPolicy::Exact
            && is_float_dtype(carrier.dtype())
            && (matches!(op, MonoidOp::Add | MonoidOp::Mul) || from_select)
        {
            return Some(ReductionProofResult::OrderedOnly {
                reason: if from_select {
                    format!(
                        "Exact admission forbids non-associative {:?} Select(cmp) {:?} reassociation (NaN-sensitive)",
                        carrier.dtype(),
                        op
                    )
                } else {
                    format!(
                        "Exact admission forbids non-associative {:?} {:?} reassociation",
                        carrier.dtype(),
                        op
                    )
                },
            });
        }

        proven_carries.push((carrier.clone(), op, fresh));
    }

    Some(ReductionProofResult::Proven(
        ReductionAlgebraProof::PureMonoid {
            carries: proven_carries,
        },
    ))
}

fn try_prove_affine_rescaled_online_merge(
    carries: &[CarryCarrier],
    canonical_vals: &[ValId],
    carry_set: &HashSet<ValId>,
    val_defs: &HashMap<ValId, PureExpr>,
    admission_policy: ReductionAdmissionPolicy,
) -> ReductionProofResult {
    if carries.len() < 2 {
        return ReductionProofResult::OrderedOnly {
            reason: "affine-rescaled online merge requires at least 2 carries (pivot + accumulator)"
                .to_string(),
        };
    }

    if !carries.iter().all(|c| c.dtype() == DType::F32) {
        return ReductionProofResult::OrderedOnly {
            reason: "affine-rescaled online merge requires F32 carries".to_string(),
        };
    }

    if admission_policy == ReductionAdmissionPolicy::Exact {
        return ReductionProofResult::OrderedOnly {
            reason: "Exact admission forbids non-associative F32 FMA/Exp/Exp2 online-merge rewrites"
                .to_string(),
        };
    }

    // Step B1: Find the unique pivot carry `m' = max(m, S)` or `m' = min(m, S)`
    // with zero dependence on other carries and carry-free `S`.
    let mut pivot_match: Option<(usize, PivotOp, PureExpr, PureExpr)> = None;
    for (idx, (carrier, &cval)) in carries.iter().zip(canonical_vals.iter()).enumerate() {
        let other_carries: HashSet<ValId> = carry_set
            .iter()
            .copied()
            .filter(|&v| v != cval)
            .collect();
        let expanded = expand_expr(carrier.next_expr(), val_defs, carry_set);
        if depends_on_any(&expanded, &other_carries) {
            continue;
        }
        if let Some((op, score, _)) = match_monoid_update(&expanded, cval) {
            let pivot_op = match op {
                MonoidOp::Max => PivotOp::Max,
                MonoidOp::Min => PivotOp::Min,
                _ => continue,
            };
            if depends_on_any(&score, carry_set) {
                continue;
            }
            if pivot_match.is_some() {
                return ReductionProofResult::OrderedOnly {
                    reason: "multiple pivot carries detected; ambiguous online merge".to_string(),
                };
            }
            pivot_match = Some((idx, pivot_op, score, expanded));
        }
    }

    let Some((pivot_idx, pivot_op, score_expr, m_next_expr)) = pivot_match else {
        return ReductionProofResult::OrderedOnly {
            reason: "no unique Max/Min pivot carry with carry-free score expression".to_string(),
        };
    };

    let pivot_val = canonical_vals[pivot_idx];
    let pivot_expr = PureExpr::Val(pivot_val);

    // Step B2: Canonical expected differences for carry rescale and fresh weight.
    let (expected_delta_carry, expected_delta_fresh) = match pivot_op {
        PivotOp::Max => (
            f32_sub(pivot_expr.clone(), m_next_expr.clone()),
            f32_sub(score_expr.clone(), m_next_expr.clone()),
        ),
        PivotOp::Min => (
            f32_sub(m_next_expr.clone(), pivot_expr.clone()),
            f32_sub(m_next_expr.clone(), score_expr.clone()),
        ),
    };

    // Step B3: Verify every remaining carry satisfies the exact zero-residual law:
    //   c_k' == phi(expected_delta_carry) * c_k + phi(expected_delta_fresh) * V_k
    // with the SAME homomorphism `phi` and strictly carry-free `V_k`.
    let mut proven_hom: Option<RescaleHomomorphism> = None;
    let mut mass_carries = Vec::new();
    let mut weighted_carries = Vec::new();

    for (idx, (carrier, &cval)) in carries.iter().zip(canonical_vals.iter()).enumerate() {
        if idx == pivot_idx {
            continue;
        }
        let forbidden_carries: HashSet<ValId> = carry_set
            .iter()
            .copied()
            .filter(|&v| v != cval && v != pivot_val)
            .collect();
        let expanded = expand_expr(carrier.next_expr(), val_defs, carry_set);
        if depends_on_any(&expanded, &forbidden_carries) {
            return ReductionProofResult::OrderedOnly {
                reason: format!("carry {idx} depends on another non-pivot carry"),
            };
        }

        let Some((a_coeff, b_term)) = decompose_affine_in(&expanded, cval) else {
            return ReductionProofResult::OrderedOnly {
                reason: format!("carry {idx} update is not affine in itself"),
            };
        };

        // Zero-residual check on A_k == phi(expected_delta_carry).
        let Some((hom_a, arg_a)) = match_homomorphism(&a_coeff) else {
            return ReductionProofResult::OrderedOnly {
                reason: format!(
                    "carry {idx} rescale coefficient is not Exp/Exp2 homomorphism"
                ),
            };
        };
        if !expr_alg_eq(&arg_a, &expected_delta_carry) {
            return ReductionProofResult::OrderedOnly {
                reason: format!(
                    "carry {idx} rescale argument does not match exact pivot difference"
                ),
            };
        }

        // Zero-residual check on B_k == phi(expected_delta_fresh) * V_k with carry-free V_k.
        let Some((hom_b, value_expr)) =
            extract_fresh_weight_factor(&b_term, &expected_delta_fresh, carry_set)
        else {
            return ReductionProofResult::OrderedOnly {
                reason: format!(
                    "carry {idx} fresh term does not factor as phi(score - m') * V with carry-free V"
                ),
            };
        };

        if hom_a != hom_b {
            return ReductionProofResult::OrderedOnly {
                reason: format!(
                    "carry {idx} mixes {:?} rescale with {:?} fresh weight",
                    hom_a, hom_b
                ),
            };
        }

        if let Some(prev_hom) = proven_hom {
            if prev_hom != hom_a {
                return ReductionProofResult::OrderedOnly {
                    reason: format!(
                        "carries mix incompatible homomorphisms {:?} and {:?}",
                        prev_hom, hom_a
                    ),
                };
            }
        } else {
            proven_hom = Some(hom_a);
        }

        if is_f32_one(&value_expr) {
            mass_carries.push((carrier.clone(), value_expr));
        } else {
            weighted_carries.push((carrier.clone(), value_expr));
        }
    }

    let Some(homomorphism) = proven_hom else {
        return ReductionProofResult::OrderedOnly {
            reason: "no non-pivot carries proven".to_string(),
        };
    };

    ReductionProofResult::Proven(ReductionAlgebraProof::AffineRescaledOnlineMerge {
        pivot: carries[pivot_idx].clone(),
        pivot_op,
        homomorphism,
        score_expr,
        mass_carries,
        weighted_carries,
        step_guard: None,
        validity_bit: true,
    })
}

/// Constructively derive an executable [`PartialMergeSpec`] directly from a proven
/// [`ReductionAlgebraProof`].
///
/// For [`ReductionAlgebraProof::AffineRescaledOnlineMerge`], the partial state layout
/// is `[valid (Bool), pivot (F32), mass_0..M (F32), weighted_0..W (F32)]` so empty
/// partitions are tracked by the explicit `valid: bool` bit rather than `denom == 0.0`.
pub fn derive_partial_merge_spec(
    proof: &ReductionAlgebraProof,
    partitions: SymExpr,
    partial_residency: ValueResidency,
) -> PartialMergeSpec {
    match proof {
        ReductionAlgebraProof::PureMonoid { carries } => {
            let n = carries.len();
            let partial_state_vals: Vec<ValId> = (0..n).map(|i| ValId(i as u32)).collect();
            let empty_identity: Vec<PureExpr> = carries
                .iter()
                .map(|(c, op, _)| monoid_identity(*op, c.dtype()))
                .collect();

            let mut params = Vec::with_capacity(2 * n);
            for (i, (c, _, _)) in carries.iter().enumerate() {
                params.push(RegionParam::Scalar(ValId(i as u32), c.dtype()));
            }
            for (i, (c, _, _)) in carries.iter().enumerate() {
                params.push(RegionParam::Scalar(ValId((n + i) as u32), c.dtype()));
            }

            let mut stmts = Vec::with_capacity(n);
            let mut yields = Vec::with_capacity(n);
            for (i, (c, op, _)) in carries.iter().enumerate() {
                let lhs = ValId(i as u32);
                let rhs = ValId((n + i) as u32);
                let dst = ValId((2 * n + i) as u32);
                let dtype = c.dtype();
                let expr = emit_monoid_combine(*op, PureExpr::Val(lhs), PureExpr::Val(rhs), dtype);
                stmts.push((StmtId(i as u32), Stmt::Let { dst, dtype, expr }));
                yields.push(RegionValue::Scalar(PureExpr::Val(dst), dtype));
            }

            PartialMergeSpec {
                partitions,
                partial_state_vals,
                empty_identity,
                combine_block: Block {
                    scope: ControlScopeId(0),
                    domain: WorkDomainId(0),
                    params,
                    stmts,
                    yields,
                    local_scratches: Vec::new(),
                },
                partial_residency,
            }
        }
        ReductionAlgebraProof::AffineRescaledOnlineMerge {
            pivot_op,
            homomorphism,
            mass_carries,
            weighted_carries,
            ..
        } => {
            let num_accum = mass_carries.len() + weighted_carries.len();
            // State layout: [valid (Bool), pivot (F32), acc_0..num_accum (F32)]
            let state_len = 2 + num_accum;
            let partial_state_vals: Vec<ValId> = (0..state_len).map(|i| ValId(i as u32)).collect();

            let pivot_id = match pivot_op {
                PivotOp::Max => f32_const(f32::NEG_INFINITY),
                PivotOp::Min => f32_const(f32::INFINITY),
            };
            let mut empty_identity = Vec::with_capacity(state_len);
            empty_identity.push(PureExpr::Const(ReferenceScalar::Bool(false)));
            empty_identity.push(pivot_id);
            for _ in 0..num_accum {
                empty_identity.push(f32_const(0.0));
            }

            // Params layout: [lhs_valid, lhs_m, lhs_acc..., rhs_valid, rhs_m, rhs_acc...]
            let mut params = Vec::with_capacity(2 * state_len);
            for side in 0..2 {
                let base = side * state_len;
                params.push(RegionParam::Scalar(ValId(base as u32), DType::Bool));
                for j in 1..state_len {
                    params.push(RegionParam::Scalar(ValId((base + j) as u32), DType::F32));
                }
            }

            let lhs_valid = ValId(0);
            let lhs_m = ValId(1);
            let rhs_valid = ValId(state_len as u32);
            let rhs_m = ValId((state_len + 1) as u32);

            let mut next_val = (2 * state_len) as u32;
            let mut next_stmt = 0u32;
            let mut stmts = Vec::new();
            let mut push_let = |dtype: DType, expr: PureExpr| -> ValId {
                let dst = ValId(next_val);
                next_val += 1;
                let sid = StmtId(next_stmt);
                next_stmt += 1;
                stmts.push((sid, Stmt::Let { dst, dtype, expr }));
                dst
            };

            // valid_new = lhs_valid || rhs_valid  (portable Select over Bool)
            let valid_new = push_let(
                DType::Bool,
                PureExpr::Select {
                    cond: Box::new(PureExpr::Val(lhs_valid)),
                    then_val: Box::new(PureExpr::Const(ReferenceScalar::Bool(true))),
                    else_val: Box::new(PureExpr::Val(rhs_valid)),
                    dtype: DType::Bool,
                },
            );
            // both_valid = lhs_valid && rhs_valid  (portable Select over Bool)
            let both_valid = push_let(
                DType::Bool,
                PureExpr::Select {
                    cond: Box::new(PureExpr::Val(lhs_valid)),
                    then_val: Box::new(PureExpr::Val(rhs_valid)),
                    else_val: Box::new(PureExpr::Const(ReferenceScalar::Bool(false))),
                    dtype: DType::Bool,
                },
            );
            let pivot_math_op = match pivot_op {
                PivotOp::Max => PureMathOp::Max,
                PivotOp::Min => PureMathOp::Min,
            };
            let m_both = push_let(
                DType::F32,
                PureExpr::Math {
                    op: pivot_math_op,
                    args: vec![PureExpr::Val(lhs_m), PureExpr::Val(rhs_m)],
                    dtype: DType::F32,
                },
            );
            let m_one = push_let(
                DType::F32,
                PureExpr::Select {
                    cond: Box::new(PureExpr::Val(lhs_valid)),
                    then_val: Box::new(PureExpr::Val(lhs_m)),
                    else_val: Box::new(PureExpr::Val(rhs_m)),
                    dtype: DType::F32,
                },
            );
            let m_new = push_let(
                DType::F32,
                PureExpr::Select {
                    cond: Box::new(PureExpr::Val(both_valid)),
                    then_val: Box::new(PureExpr::Val(m_both)),
                    else_val: Box::new(PureExpr::Val(m_one)),
                    dtype: DType::F32,
                },
            );

            let (raw_diff_a, raw_diff_b) = match pivot_op {
                PivotOp::Max => (
                    f32_sub(PureExpr::Val(lhs_m), PureExpr::Val(m_new)),
                    f32_sub(PureExpr::Val(rhs_m), PureExpr::Val(m_new)),
                ),
                PivotOp::Min => (
                    f32_sub(PureExpr::Val(m_new), PureExpr::Val(lhs_m)),
                    f32_sub(PureExpr::Val(m_new), PureExpr::Val(rhs_m)),
                ),
            };

            let diff_a = push_let(
                DType::F32,
                PureExpr::Select {
                    cond: Box::new(PureExpr::Val(lhs_valid)),
                    then_val: Box::new(raw_diff_a),
                    else_val: Box::new(f32_const(0.0)),
                    dtype: DType::F32,
                },
            );
            let diff_b = push_let(
                DType::F32,
                PureExpr::Select {
                    cond: Box::new(PureExpr::Val(rhs_valid)),
                    then_val: Box::new(raw_diff_b),
                    else_val: Box::new(f32_const(0.0)),
                    dtype: DType::F32,
                },
            );

            let phi_op = match homomorphism {
                RescaleHomomorphism::Exp => PureMathOp::Exp,
                RescaleHomomorphism::Exp2 => PureMathOp::Exp2,
            };
            let w_a = push_let(
                DType::F32,
                PureExpr::Select {
                    cond: Box::new(PureExpr::Val(lhs_valid)),
                    then_val: Box::new(PureExpr::Math {
                        op: phi_op,
                        args: vec![PureExpr::Val(diff_a)],
                        dtype: DType::F32,
                    }),
                    else_val: Box::new(f32_const(0.0)),
                    dtype: DType::F32,
                },
            );
            let w_b = push_let(
                DType::F32,
                PureExpr::Select {
                    cond: Box::new(PureExpr::Val(rhs_valid)),
                    then_val: Box::new(PureExpr::Math {
                        op: phi_op,
                        args: vec![PureExpr::Val(diff_b)],
                        dtype: DType::F32,
                    }),
                    else_val: Box::new(f32_const(0.0)),
                    dtype: DType::F32,
                },
            );

            let mut yields = Vec::with_capacity(state_len);
            yields.push(RegionValue::Scalar(PureExpr::Val(valid_new), DType::Bool));
            yields.push(RegionValue::Scalar(PureExpr::Val(m_new), DType::F32));

            for j in 0..num_accum {
                let lhs_acc = ValId((2 + j) as u32);
                let rhs_acc = ValId((state_len + 2 + j) as u32);
                let acc_new = push_let(
                    DType::F32,
                    PureExpr::Binary {
                        op: PureBinaryOp::Add,
                        lhs: Box::new(PureExpr::Binary {
                            op: PureBinaryOp::Mul,
                            lhs: Box::new(PureExpr::Val(w_a)),
                            rhs: Box::new(PureExpr::Val(lhs_acc)),
                            dtype: DType::F32,
                        }),
                        rhs: Box::new(PureExpr::Binary {
                            op: PureBinaryOp::Mul,
                            lhs: Box::new(PureExpr::Val(w_b)),
                            rhs: Box::new(PureExpr::Val(rhs_acc)),
                            dtype: DType::F32,
                        }),
                        dtype: DType::F32,
                    },
                );
                yields.push(RegionValue::Scalar(PureExpr::Val(acc_new), DType::F32));
            }

            PartialMergeSpec {
                partitions,
                partial_state_vals,
                empty_identity,
                combine_block: Block {
                    scope: ControlScopeId(0),
                    domain: WorkDomainId(0),
                    params,
                    stmts,
                    yields,
                    local_scratches: Vec::new(),
                },
                partial_residency,
            }
        }
    }
}

// ============================================================================
// Internal algebraic helpers
// ============================================================================

fn is_float_dtype(dt: DType) -> bool {
    matches!(dt, DType::F32 | DType::F16 | DType::BF16)
}

fn f32_const(v: f32) -> PureExpr {
    PureExpr::Const(ReferenceScalar::F32(v.to_bits()))
}

fn f32_sub(lhs: PureExpr, rhs: PureExpr) -> PureExpr {
    PureExpr::Binary {
        op: PureBinaryOp::Sub,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
        dtype: DType::F32,
    }
}

fn f32_add(lhs: PureExpr, rhs: PureExpr) -> PureExpr {
    PureExpr::Binary {
        op: PureBinaryOp::Add,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
        dtype: DType::F32,
    }
}

fn f32_mul(lhs: PureExpr, rhs: PureExpr) -> PureExpr {
    PureExpr::Binary {
        op: PureBinaryOp::Mul,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
        dtype: DType::F32,
    }
}

fn is_f32_zero(expr: &PureExpr) -> bool {
    matches!(expr, PureExpr::Const(ReferenceScalar::F32(bits)) if f32::from_bits(*bits) == 0.0)
}

fn is_f32_one(expr: &PureExpr) -> bool {
    matches!(expr, PureExpr::Const(ReferenceScalar::F32(bits)) if f32::from_bits(*bits) == 1.0)
}

fn monoid_identity(op: MonoidOp, dtype: DType) -> PureExpr {
    match (op, dtype) {
        (MonoidOp::Add | MonoidOp::BitOr | MonoidOp::BitXor, DType::F32) => f32_const(0.0),
        (MonoidOp::Add | MonoidOp::BitOr | MonoidOp::BitXor, DType::F16) => {
            PureExpr::Const(ReferenceScalar::F16(0))
        }
        (MonoidOp::Add | MonoidOp::BitOr | MonoidOp::BitXor, DType::BF16) => {
            PureExpr::Const(ReferenceScalar::BF16(0))
        }
        (MonoidOp::Add | MonoidOp::BitOr | MonoidOp::BitXor, DType::I32) => {
            PureExpr::Const(ReferenceScalar::I32(0))
        }
        (MonoidOp::Add | MonoidOp::BitOr | MonoidOp::BitXor, DType::U32) => {
            PureExpr::Const(ReferenceScalar::U32(0))
        }
        (MonoidOp::Add | MonoidOp::BitOr | MonoidOp::BitXor, DType::U64) => {
            PureExpr::Const(ReferenceScalar::U64(0))
        }
        (MonoidOp::Add | MonoidOp::BitOr | MonoidOp::BitXor, DType::Bool) => {
            PureExpr::Const(ReferenceScalar::Bool(false))
        }
        (MonoidOp::Mul, DType::F32) => f32_const(1.0),
        (MonoidOp::Mul, DType::F16) => PureExpr::Const(ReferenceScalar::F16(0x3C00)),
        (MonoidOp::Mul, DType::BF16) => PureExpr::Const(ReferenceScalar::BF16(0x3F80)),
        (MonoidOp::Mul, DType::I32) => PureExpr::Const(ReferenceScalar::I32(1)),
        (MonoidOp::Mul, DType::U32) => PureExpr::Const(ReferenceScalar::U32(1)),
        (MonoidOp::Mul, DType::U64) => PureExpr::Const(ReferenceScalar::U64(1)),
        (MonoidOp::Mul, DType::Bool) => PureExpr::Const(ReferenceScalar::Bool(true)),
        (MonoidOp::Max, DType::F32) => f32_const(f32::NEG_INFINITY),
        (MonoidOp::Max, DType::F16) => PureExpr::Const(ReferenceScalar::F16(0xFC00)),
        (MonoidOp::Max, DType::BF16) => PureExpr::Const(ReferenceScalar::BF16(0xFF80)),
        (MonoidOp::Max, DType::I32) => PureExpr::Const(ReferenceScalar::I32(i32::MIN)),
        (MonoidOp::Max, DType::U32) => PureExpr::Const(ReferenceScalar::U32(0)),
        (MonoidOp::Max, DType::U64) => PureExpr::Const(ReferenceScalar::U64(0)),
        (MonoidOp::Max, DType::Bool) => PureExpr::Const(ReferenceScalar::Bool(false)),
        (MonoidOp::Min, DType::F32) => f32_const(f32::INFINITY),
        (MonoidOp::Min, DType::F16) => PureExpr::Const(ReferenceScalar::F16(0x7C00)),
        (MonoidOp::Min, DType::BF16) => PureExpr::Const(ReferenceScalar::BF16(0x7F80)),
        (MonoidOp::Min, DType::I32) => PureExpr::Const(ReferenceScalar::I32(i32::MAX)),
        (MonoidOp::Min, DType::U32) => PureExpr::Const(ReferenceScalar::U32(u32::MAX)),
        (MonoidOp::Min, DType::U64) => PureExpr::Const(ReferenceScalar::U64(u64::MAX)),
        (MonoidOp::Min, DType::Bool) => PureExpr::Const(ReferenceScalar::Bool(true)),
        (MonoidOp::BitAnd, DType::I32) => PureExpr::Const(ReferenceScalar::I32(-1)),
        (MonoidOp::BitAnd, DType::U32) => PureExpr::Const(ReferenceScalar::U32(u32::MAX)),
        (MonoidOp::BitAnd, DType::U64) => PureExpr::Const(ReferenceScalar::U64(u64::MAX)),
        (MonoidOp::BitAnd, DType::Bool) => PureExpr::Const(ReferenceScalar::Bool(true)),
        (MonoidOp::BitAnd, DType::F32 | DType::F16 | DType::BF16) => f32_const(0.0),
    }
}

fn emit_monoid_combine(op: MonoidOp, lhs: PureExpr, rhs: PureExpr, dtype: DType) -> PureExpr {
    match op {
        MonoidOp::Max if is_float_dtype(dtype) => PureExpr::Math {
            op: PureMathOp::Max,
            args: vec![lhs, rhs],
            dtype,
        },
        MonoidOp::Min if is_float_dtype(dtype) => PureExpr::Math {
            op: PureMathOp::Min,
            args: vec![lhs, rhs],
            dtype,
        },
        _ => {
            let bin = match op {
                MonoidOp::Add => PureBinaryOp::Add,
                MonoidOp::Mul => PureBinaryOp::Mul,
                MonoidOp::Max => PureBinaryOp::Max,
                MonoidOp::Min => PureBinaryOp::Min,
                MonoidOp::BitAnd => PureBinaryOp::BitAnd,
                MonoidOp::BitOr => PureBinaryOp::BitOr,
                MonoidOp::BitXor => PureBinaryOp::BitXor,
            };
            PureExpr::Binary {
                op: bin,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
                dtype,
            }
        }
    }
}

fn check_disallowed_side_effects(
    block: &Block,
    scratch_carry_tensors: &HashSet<TensorId>,
    in_conditional: bool,
) -> Option<String> {
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::Atomic { .. } => {
                return Some("reduction body contains Stmt::Atomic side effect".to_string());
            }
            Stmt::Check { .. } => {
                return Some("reduction body contains Stmt::Check side effect".to_string());
            }
            Stmt::Return { .. } => {
                return Some("reduction body contains Stmt::Return control transfer".to_string());
            }
            Stmt::Repack { .. } => {
                return Some("reduction body contains Stmt::Repack side effect".to_string());
            }
            Stmt::Store { tensor, .. } => {
                if !scratch_carry_tensors.contains(tensor) {
                    return Some(format!(
                        "reduction body stores to non-carry tensor {tensor:?}"
                    ));
                }
                if in_conditional {
                    return Some(format!(
                        "reduction body conditionally stores to scratch carry tensor {tensor:?} inside control branch"
                    ));
                }
            }
            Stmt::For { body, .. } => {
                if let Some(r) =
                    check_disallowed_side_effects(body, scratch_carry_tensors, in_conditional)
                {
                    return Some(r);
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if let Some(r) =
                    check_disallowed_side_effects(then_block, scratch_carry_tensors, true)
                {
                    return Some(r);
                }
                if let Some(r) =
                    check_disallowed_side_effects(else_block, scratch_carry_tensors, true)
                {
                    return Some(r);
                }
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                if let Some(r) =
                    check_disallowed_side_effects(cond_block, scratch_carry_tensors, in_conditional)
                {
                    return Some(r);
                }
                if let Some(r) = check_disallowed_side_effects(body, scratch_carry_tensors, true) {
                    return Some(r);
                }
            }
            Stmt::Let { .. } | Stmt::DivRem { .. } | Stmt::Load { .. } => {}
        }
    }
    None
}

fn collect_val_defs_and_max(
    block: &Block,
    val_defs: &mut HashMap<ValId, PureExpr>,
    max_val_id: &mut u32,
) {
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::Let { dst, expr, .. } => {
                *max_val_id = (*max_val_id).max(dst.0);
                val_defs.insert(*dst, expr.clone());
            }
            Stmt::Load { dst, .. } | Stmt::DivRem { dst, .. } => {
                *max_val_id = (*max_val_id).max(dst.0);
            }
            Stmt::For { carries, body, .. } => {
                for (v, ..) in carries {
                    *max_val_id = (*max_val_id).max(v.0);
                }
                collect_val_defs_and_max(body, val_defs, max_val_id);
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect_val_defs_and_max(then_block, val_defs, max_val_id);
                collect_val_defs_and_max(else_block, val_defs, max_val_id);
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                collect_val_defs_and_max(cond_block, val_defs, max_val_id);
                collect_val_defs_and_max(body, val_defs, max_val_id);
            }
            _ => {}
        }
    }
}

fn bind_scratch_loads_to_canonical(
    block: &Block,
    scratch_tensor_to_val: &HashMap<TensorId, ValId>,
    val_defs: &mut HashMap<ValId, PureExpr>,
) {
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::Load { dst, tensor, .. } => {
                if let Some(&syn) = scratch_tensor_to_val.get(tensor) {
                    val_defs.insert(*dst, PureExpr::Val(syn));
                }
            }
            Stmt::For { body, .. } => {
                bind_scratch_loads_to_canonical(body, scratch_tensor_to_val, val_defs);
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                bind_scratch_loads_to_canonical(then_block, scratch_tensor_to_val, val_defs);
                bind_scratch_loads_to_canonical(else_block, scratch_tensor_to_val, val_defs);
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                bind_scratch_loads_to_canonical(cond_block, scratch_tensor_to_val, val_defs);
                bind_scratch_loads_to_canonical(body, scratch_tensor_to_val, val_defs);
            }
            _ => {}
        }
    }
}

fn expand_expr(
    expr: &PureExpr,
    val_defs: &HashMap<ValId, PureExpr>,
    stop_vals: &HashSet<ValId>,
) -> PureExpr {
    fn rec(
        expr: &PureExpr,
        val_defs: &HashMap<ValId, PureExpr>,
        stop_vals: &HashSet<ValId>,
        visiting: &mut HashSet<ValId>,
    ) -> PureExpr {
        match expr {
            PureExpr::Val(v) => {
                if stop_vals.contains(v) || !visiting.insert(*v) {
                    return PureExpr::Val(*v);
                }
                let out = if let Some(def) = val_defs.get(v) {
                    rec(def, val_defs, stop_vals, visiting)
                } else {
                    PureExpr::Val(*v)
                };
                visiting.remove(v);
                out
            }
            PureExpr::Fma { a, b, c, dtype } => PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs: Box::new(rec(a, val_defs, stop_vals, visiting)),
                    rhs: Box::new(rec(b, val_defs, stop_vals, visiting)),
                    dtype: *dtype,
                }),
                rhs: Box::new(rec(c, val_defs, stop_vals, visiting)),
                dtype: *dtype,
            },
            PureExpr::Unary { op, arg, dtype } => PureExpr::Unary {
                op: *op,
                arg: Box::new(rec(arg, val_defs, stop_vals, visiting)),
                dtype: *dtype,
            },
            PureExpr::Binary {
                op,
                lhs,
                rhs,
                dtype,
            } => PureExpr::Binary {
                op: *op,
                lhs: Box::new(rec(lhs, val_defs, stop_vals, visiting)),
                rhs: Box::new(rec(rhs, val_defs, stop_vals, visiting)),
                dtype: *dtype,
            },
            PureExpr::Math { op, args, dtype } => PureExpr::Math {
                op: *op,
                args: args
                    .iter()
                    .map(|a| rec(a, val_defs, stop_vals, visiting))
                    .collect(),
                dtype: *dtype,
            },
            PureExpr::Select {
                cond,
                then_val,
                else_val,
                dtype,
            } => PureExpr::Select {
                cond: Box::new(rec(cond, val_defs, stop_vals, visiting)),
                then_val: Box::new(rec(then_val, val_defs, stop_vals, visiting)),
                else_val: Box::new(rec(else_val, val_defs, stop_vals, visiting)),
                dtype: *dtype,
            },
            PureExpr::Cast { arg, from, to } => PureExpr::Cast {
                arg: Box::new(rec(arg, val_defs, stop_vals, visiting)),
                from: *from,
                to: *to,
            },
            PureExpr::Bitcast { arg, to } => PureExpr::Bitcast {
                arg: Box::new(rec(arg, val_defs, stop_vals, visiting)),
                to: *to,
            },
            PureExpr::RoundTo { arg, repr, dtype } => PureExpr::RoundTo {
                arg: Box::new(rec(arg, val_defs, stop_vals, visiting)),
                repr: *repr,
                dtype: *dtype,
            },
            PureExpr::Const(_) | PureExpr::Axis(_) | PureExpr::Extent { .. } => expr.clone(),
        }
    }
    let mut visiting = HashSet::new();
    rec(expr, val_defs, stop_vals, &mut visiting)
}

fn depends_on_any(expr: &PureExpr, targets: &HashSet<ValId>) -> bool {
    if targets.is_empty() {
        return false;
    }
    match expr {
        PureExpr::Val(v) => targets.contains(v),
        PureExpr::Unary { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. }
        | PureExpr::RoundTo { arg, .. } => depends_on_any(arg, targets),
        PureExpr::Binary { lhs, rhs, .. } => {
            depends_on_any(lhs, targets) || depends_on_any(rhs, targets)
        }
        PureExpr::Math { args, .. } => args.iter().any(|a| depends_on_any(a, targets)),
        PureExpr::Fma { a, b, c, .. } => {
            depends_on_any(a, targets) || depends_on_any(b, targets) || depends_on_any(c, targets)
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            depends_on_any(cond, targets)
                || depends_on_any(then_val, targets)
                || depends_on_any(else_val, targets)
        }
        PureExpr::Const(_) | PureExpr::Axis(_) | PureExpr::Extent { .. } => false,
    }
}

fn depends_on_val(expr: &PureExpr, target: ValId) -> bool {
    let mut set = HashSet::new();
    set.insert(target);
    depends_on_any(expr, &set)
}

fn expr_references_axis(expr: &PureExpr, axis: AxisId) -> bool {
    match expr {
        PureExpr::Axis(a) => *a == axis,
        PureExpr::Unary { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. }
        | PureExpr::RoundTo { arg, .. } => expr_references_axis(arg, axis),
        PureExpr::Binary { lhs, rhs, .. } => {
            expr_references_axis(lhs, axis) || expr_references_axis(rhs, axis)
        }
        PureExpr::Math { args, .. } => args.iter().any(|a| expr_references_axis(a, axis)),
        PureExpr::Fma { a, b, c, .. } => {
            expr_references_axis(a, axis)
                || expr_references_axis(b, axis)
                || expr_references_axis(c, axis)
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            expr_references_axis(cond, axis)
                || expr_references_axis(then_val, axis)
                || expr_references_axis(else_val, axis)
        }
        PureExpr::Const(_) | PureExpr::Val(_) | PureExpr::Extent { .. } => false,
    }
}

fn collect_axes_in_expr(expr: &PureExpr, out: &mut Vec<AxisId>) {
    match expr {
        PureExpr::Axis(a) => {
            if !out.contains(a) {
                out.push(*a);
            }
        }
        PureExpr::Unary { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. }
        | PureExpr::RoundTo { arg, .. } => collect_axes_in_expr(arg, out),
        PureExpr::Binary { lhs, rhs, .. } => {
            collect_axes_in_expr(lhs, out);
            collect_axes_in_expr(rhs, out);
        }
        PureExpr::Math { args, .. } => {
            for a in args {
                collect_axes_in_expr(a, out);
            }
        }
        PureExpr::Fma { a, b, c, .. } => {
            collect_axes_in_expr(a, out);
            collect_axes_in_expr(b, out);
            collect_axes_in_expr(c, out);
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            collect_axes_in_expr(cond, out);
            collect_axes_in_expr(then_val, out);
            collect_axes_in_expr(else_val, out);
        }
        PureExpr::Const(_) | PureExpr::Val(_) | PureExpr::Extent { .. } => {}
    }
}

/// Match `expr == op(cval, fresh)` or `op(fresh, cval)` where `fresh` does not depend on `cval`.
fn match_monoid_update(expr: &PureExpr, cval: ValId) -> Option<(MonoidOp, PureExpr, bool)> {
    match expr {
        PureExpr::Binary { op, lhs, rhs, .. } => {
            let mop = match op {
                PureBinaryOp::Add => MonoidOp::Add,
                PureBinaryOp::Mul => MonoidOp::Mul,
                PureBinaryOp::Max => MonoidOp::Max,
                PureBinaryOp::Min => MonoidOp::Min,
                PureBinaryOp::BitAnd => MonoidOp::BitAnd,
                PureBinaryOp::BitOr => MonoidOp::BitOr,
                PureBinaryOp::BitXor => MonoidOp::BitXor,
                _ => return None,
            };
            if matches!(lhs.as_ref(), PureExpr::Val(v) if *v == cval) && !depends_on_val(rhs, cval)
            {
                Some((mop, rhs.as_ref().clone(), false))
            } else if matches!(rhs.as_ref(), PureExpr::Val(v) if *v == cval)
                && !depends_on_val(lhs, cval)
            {
                Some((mop, lhs.as_ref().clone(), false))
            } else {
                None
            }
        }
        PureExpr::Math {
            op: op @ (PureMathOp::Max | PureMathOp::Min),
            args,
            ..
        } if args.len() == 2 => {
            let mop = match op {
                PureMathOp::Max => MonoidOp::Max,
                PureMathOp::Min => MonoidOp::Min,
                _ => unreachable!(),
            };
            if matches!(&args[0], PureExpr::Val(v) if *v == cval) && !depends_on_val(&args[1], cval)
            {
                Some((mop, args[1].clone(), false))
            } else if matches!(&args[1], PureExpr::Val(v) if *v == cval)
                && !depends_on_val(&args[0], cval)
            {
                Some((mop, args[0].clone(), false))
            } else {
                None
            }
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => match_canonical_minmax_select(cond, then_val, else_val, cval)
            .map(|(op, fresh)| (op, fresh, true)),
        _ => None,
    }
}

/// Match exact canonical `Select(cmp(a, b), a, b)` for `Max` or `Min`.
fn match_canonical_minmax_select(
    cond: &PureExpr,
    then_val: &PureExpr,
    else_val: &PureExpr,
    cval: ValId,
) -> Option<(MonoidOp, PureExpr)> {
    let PureExpr::Binary { op, lhs, rhs, .. } = cond else {
        return None;
    };
    let (a, b) = (lhs.as_ref(), rhs.as_ref());
    let mop = match op {
        PureBinaryOp::Gt | PureBinaryOp::Ge => {
            if expr_alg_eq(then_val, a) && expr_alg_eq(else_val, b) {
                MonoidOp::Max
            } else if expr_alg_eq(then_val, b) && expr_alg_eq(else_val, a) {
                MonoidOp::Min
            } else {
                return None;
            }
        }
        PureBinaryOp::Lt | PureBinaryOp::Le => {
            if expr_alg_eq(then_val, a) && expr_alg_eq(else_val, b) {
                MonoidOp::Min
            } else if expr_alg_eq(then_val, b) && expr_alg_eq(else_val, a) {
                MonoidOp::Max
            } else {
                return None;
            }
        }
        _ => return None,
    };
    if matches!(a, PureExpr::Val(v) if *v == cval) && !depends_on_val(b, cval) {
        Some((mop, b.clone()))
    } else if matches!(b, PureExpr::Val(v) if *v == cval) && !depends_on_val(a, cval) {
        Some((mop, a.clone()))
    } else {
        None
    }
}

/// Exact zero-residual affine decomposition `expr == A * target + B` where
/// neither `A` nor `B` depends on `target`. Returns `None` if nonlinear.
fn decompose_affine_in(expr: &PureExpr, target: ValId) -> Option<(PureExpr, PureExpr)> {
    if !depends_on_val(expr, target) {
        return Some((f32_const(0.0), expr.clone()));
    }
    match expr {
        PureExpr::Val(v) if *v == target => Some((f32_const(1.0), f32_const(0.0))),
        PureExpr::Unary {
            op: UnaryOp::Neg,
            arg,
            dtype: DType::F32,
        } => {
            let (a, b) = decompose_affine_in(arg, target)?;
            Some((neg_f32(a), neg_f32(b)))
        }
        PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs,
            rhs,
            dtype: DType::F32,
        } => {
            let (a1, b1) = decompose_affine_in(lhs, target)?;
            let (a2, b2) = decompose_affine_in(rhs, target)?;
            Some((simplify_f32_add(a1, a2), simplify_f32_add(b1, b2)))
        }
        PureExpr::Binary {
            op: PureBinaryOp::Sub,
            lhs,
            rhs,
            dtype: DType::F32,
        } => {
            let (a1, b1) = decompose_affine_in(lhs, target)?;
            let (a2, b2) = decompose_affine_in(rhs, target)?;
            Some((
                simplify_f32_add(a1, neg_f32(a2)),
                simplify_f32_add(b1, neg_f32(b2)),
            ))
        }
        PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs,
            rhs,
            dtype: DType::F32,
        } => {
            let lhs_dep = depends_on_val(lhs, target);
            let rhs_dep = depends_on_val(rhs, target);
            if lhs_dep && rhs_dep {
                return None; // Nonlinear in target!
            }
            if lhs_dep {
                let (a, b) = decompose_affine_in(lhs, target)?;
                Some((
                    simplify_f32_mul(a, rhs.as_ref().clone()),
                    simplify_f32_mul(b, rhs.as_ref().clone()),
                ))
            } else {
                let (a, b) = decompose_affine_in(rhs, target)?;
                Some((
                    simplify_f32_mul(lhs.as_ref().clone(), a),
                    simplify_f32_mul(lhs.as_ref().clone(), b),
                ))
            }
        }
        _ => None,
    }
}

fn neg_f32(expr: PureExpr) -> PureExpr {
    if is_f32_zero(&expr) {
        return expr;
    }
    PureExpr::Unary {
        op: UnaryOp::Neg,
        arg: Box::new(expr),
        dtype: DType::F32,
    }
}

fn simplify_f32_add(lhs: PureExpr, rhs: PureExpr) -> PureExpr {
    if is_f32_zero(&lhs) {
        rhs
    } else if is_f32_zero(&rhs) {
        lhs
    } else {
        f32_add(lhs, rhs)
    }
}

fn simplify_f32_mul(lhs: PureExpr, rhs: PureExpr) -> PureExpr {
    if is_f32_zero(&lhs) || is_f32_zero(&rhs) {
        f32_const(0.0)
    } else if is_f32_one(&lhs) {
        rhs
    } else if is_f32_one(&rhs) {
        lhs
    } else {
        f32_mul(lhs, rhs)
    }
}

fn match_homomorphism(expr: &PureExpr) -> Option<(RescaleHomomorphism, PureExpr)> {
    match expr {
        PureExpr::Math {
            op: PureMathOp::Exp,
            args,
            ..
        } if args.len() == 1 => Some((RescaleHomomorphism::Exp, args[0].clone())),
        PureExpr::Math {
            op: PureMathOp::Exp2,
            args,
            ..
        } if args.len() == 1 => Some((RescaleHomomorphism::Exp2, args[0].clone())),
        _ => None,
    }
}

/// Factor `b_term` as `phi(expected_delta_fresh) * V` where `V` is strictly carry-free.
fn extract_fresh_weight_factor(
    b_term: &PureExpr,
    expected_delta_fresh: &PureExpr,
    carry_set: &HashSet<ValId>,
) -> Option<(RescaleHomomorphism, PureExpr)> {
    // Direct `phi(delta_fresh)` => V = 1.0
    if let Some((hom, arg)) = match_homomorphism(b_term) {
        if expr_alg_eq(&arg, expected_delta_fresh) {
            return Some((hom, f32_const(1.0)));
        }
    }
    // Product `lhs * rhs` where one factor is `phi(delta_fresh)` and the other is carry-free
    if let PureExpr::Binary {
        op: PureBinaryOp::Mul,
        lhs,
        rhs,
        dtype: DType::F32,
    } = b_term
    {
        if let Some((hom, arg)) = match_homomorphism(lhs) {
            if expr_alg_eq(&arg, expected_delta_fresh) && !depends_on_any(rhs, carry_set) {
                return Some((hom, rhs.as_ref().clone()));
            }
        }
        if let Some((hom, arg)) = match_homomorphism(rhs) {
            if expr_alg_eq(&arg, expected_delta_fresh) && !depends_on_any(lhs, carry_set) {
                return Some((hom, lhs.as_ref().clone()));
            }
        }
    }
    None
}

/// Exact structural algebraic equivalence over expanded `PureExpr`s
/// (modulo commutativity of `Add`/`Mul`/`Max`/`Min`, `a - b == a + (-b)`,
/// and `Math::Max/Min` <-> `Binary::Max/Min`).
fn expr_alg_eq(a: &PureExpr, b: &PureExpr) -> bool {
    if a == b {
        return true;
    }
    match (a, b) {
        // Normalize Sub(x, y) <-> Add(x, Neg(y))
        (
            PureExpr::Binary {
                op: PureBinaryOp::Sub,
                lhs: l1,
                rhs: r1,
                dtype: d1,
            },
            PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs: l2,
                rhs: r2,
                dtype: d2,
            },
        ) if d1 == d2 => {
            let neg_r1 = PureExpr::Unary {
                op: UnaryOp::Neg,
                arg: r1.clone(),
                dtype: *d1,
            };
            (expr_alg_eq(l1, l2) && expr_alg_eq(&neg_r1, r2))
                || (expr_alg_eq(l1, r2) && expr_alg_eq(&neg_r1, l2))
        }
        (
            PureExpr::Binary {
                op: PureBinaryOp::Add,
                ..
            },
            PureExpr::Binary {
                op: PureBinaryOp::Sub,
                ..
            },
        ) => expr_alg_eq(b, a),
        // Normalize Math::Max/Min <-> Binary::Max/Min
        (
            PureExpr::Math {
                op: PureMathOp::Max,
                args,
                dtype: d1,
            },
            PureExpr::Binary {
                op: PureBinaryOp::Max,
                lhs,
                rhs,
                dtype: d2,
            },
        ) if d1 == d2 && args.len() == 2 => {
            (expr_alg_eq(&args[0], lhs) && expr_alg_eq(&args[1], rhs))
                || (expr_alg_eq(&args[0], rhs) && expr_alg_eq(&args[1], lhs))
        }
        (
            PureExpr::Math {
                op: PureMathOp::Min,
                args,
                dtype: d1,
            },
            PureExpr::Binary {
                op: PureBinaryOp::Min,
                lhs,
                rhs,
                dtype: d2,
            },
        ) if d1 == d2 && args.len() == 2 => {
            (expr_alg_eq(&args[0], lhs) && expr_alg_eq(&args[1], rhs))
                || (expr_alg_eq(&args[0], rhs) && expr_alg_eq(&args[1], lhs))
        }
        (
            PureExpr::Binary {
                op: PureBinaryOp::Max | PureBinaryOp::Min,
                ..
            },
            PureExpr::Math {
                op: PureMathOp::Max | PureMathOp::Min,
                ..
            },
        ) => expr_alg_eq(b, a),
        (
            PureExpr::Binary {
                op: op1,
                lhs: l1,
                rhs: r1,
                dtype: d1,
            },
            PureExpr::Binary {
                op: op2,
                lhs: l2,
                rhs: r2,
                dtype: d2,
            },
        ) if op1 == op2 && d1 == d2 => {
            let direct = expr_alg_eq(l1, l2) && expr_alg_eq(r1, r2);
            if direct {
                return true;
            }
            let commutative = matches!(
                op1,
                PureBinaryOp::Add
                    | PureBinaryOp::Mul
                    | PureBinaryOp::Max
                    | PureBinaryOp::Min
                    | PureBinaryOp::BitAnd
                    | PureBinaryOp::BitOr
                    | PureBinaryOp::BitXor
                    | PureBinaryOp::Eq
                    | PureBinaryOp::Ne
            );
            commutative && expr_alg_eq(l1, r2) && expr_alg_eq(r1, l2)
        }
        (
            PureExpr::Math {
                op: op1,
                args: a1,
                dtype: d1,
            },
            PureExpr::Math {
                op: op2,
                args: a2,
                dtype: d2,
            },
        ) if op1 == op2 && d1 == d2 && a1.len() == a2.len() => {
            if a1.iter().zip(a2.iter()).all(|(x, y)| expr_alg_eq(x, y)) {
                return true;
            }
            matches!(op1, PureMathOp::Max | PureMathOp::Min)
                && a1.len() == 2
                && expr_alg_eq(&a1[0], &a2[1])
                && expr_alg_eq(&a1[1], &a2[0])
        }
        (
            PureExpr::Unary {
                op: op1,
                arg: a1,
                dtype: d1,
            },
            PureExpr::Unary {
                op: op2,
                arg: a2,
                dtype: d2,
            },
        ) if op1 == op2 && d1 == d2 => expr_alg_eq(a1, a2),
        (
            PureExpr::Select {
                cond: c1,
                then_val: t1,
                else_val: e1,
                dtype: d1,
            },
            PureExpr::Select {
                cond: c2,
                then_val: t2,
                else_val: e2,
                dtype: d2,
            },
        ) if d1 == d2 => expr_alg_eq(c1, c2) && expr_alg_eq(t1, t2) && expr_alg_eq(e1, e2),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{eval_block, EvalEnv, SimMemory, SimValue};

    fn eval_combine_state(
        merge: &PartialMergeSpec,
        lhs: &[SimValue],
        rhs: &[SimValue],
    ) -> Vec<SimValue> {
        let mut env = EvalEnv::default();
        let mut mem = SimMemory::default();
        let combined: Vec<SimValue> = lhs.iter().chain(rhs.iter()).cloned().collect();
        assert_eq!(merge.combine_block.params.len(), combined.len());
        for (param, val) in merge.combine_block.params.iter().zip(combined.into_iter()) {
            let RegionParam::Scalar(vid, _) = param else {
                panic!("expected scalar param");
            };
            env.vals.insert(*vid, val);
        }
        eval_block(&merge.combine_block, &mut env, &mut mem).expect("eval combine_block")
    }

    fn empty_block() -> Block {
        Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![],
            yields: vec![],
            local_scratches: Vec::new(),
        }
    }

    fn make_online_softmax_loop(hom: PureMathOp) -> (Block, Vec<CarryCarrier>) {
        let m = ValId(0);
        let l = ValId(1);
        let o = ValId(2);
        let s = ValId(10); // fresh score
        let v = ValId(11); // fresh value
        let m_next = ValId(20);
        let carry_scale = ValId(21);
        let fresh_w = ValId(22);

        let body = Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![
                (
                    StmtId(0),
                    Stmt::Let {
                        dst: m_next,
                        dtype: DType::F32,
                        expr: PureExpr::Math {
                            op: PureMathOp::Max,
                            args: vec![PureExpr::Val(m), PureExpr::Val(s)],
                            dtype: DType::F32,
                        },
                    },
                ),
                (
                    StmtId(1),
                    Stmt::Let {
                        dst: carry_scale,
                        dtype: DType::F32,
                        expr: PureExpr::Math {
                            op: hom,
                            args: vec![f32_sub(PureExpr::Val(m), PureExpr::Val(m_next))],
                            dtype: DType::F32,
                        },
                    },
                ),
                (
                    StmtId(2),
                    Stmt::Let {
                        dst: fresh_w,
                        dtype: DType::F32,
                        expr: PureExpr::Math {
                            op: hom,
                            args: vec![f32_sub(PureExpr::Val(s), PureExpr::Val(m_next))],
                            dtype: DType::F32,
                        },
                    },
                ),
            ],
            yields: vec![],
            local_scratches: Vec::new(),
        };

        let carries = vec![
            CarryCarrier::Ssa {
                val: m,
                dtype: DType::F32,
                init: f32_const(f32::NEG_INFINITY),
                next: PureExpr::Val(m_next),
            },
            CarryCarrier::Ssa {
                val: l,
                dtype: DType::F32,
                init: f32_const(0.0),
                next: f32_add(
                    f32_mul(PureExpr::Val(l), PureExpr::Val(carry_scale)),
                    PureExpr::Val(fresh_w),
                ),
            },
            CarryCarrier::Ssa {
                val: o,
                dtype: DType::F32,
                init: f32_const(0.0),
                next: PureExpr::Fma {
                    a: Box::new(PureExpr::Val(fresh_w)),
                    b: Box::new(PureExpr::Val(v)),
                    c: Box::new(f32_mul(PureExpr::Val(o), PureExpr::Val(carry_scale))),
                    dtype: DType::F32,
                },
            },
        ];
        (body, carries)
    }

    #[test]
    fn proves_valid_online_softmax_under_admitted_and_rejects_under_exact() {
        let (body, carries) = make_online_softmax_loop(PureMathOp::Exp);

        let exact = prove_reduction_algebra(&body, &carries, ReductionAdmissionPolicy::Exact);
        assert!(
            matches!(exact, ReductionProofResult::OrderedOnly { .. }),
            "Exact admission MUST reject online-softmax F32 Exp/FMA reassociation, got {exact:?}"
        );

        let admitted = prove_reduction_algebra(&body, &carries, ReductionAdmissionPolicy::Admitted);
        match admitted {
            ReductionProofResult::Proven(ReductionAlgebraProof::AffineRescaledOnlineMerge {
                pivot_op,
                homomorphism,
                mass_carries,
                weighted_carries,
                validity_bit,
                ..
            }) => {
                assert_eq!(pivot_op, PivotOp::Max);
                assert_eq!(homomorphism, RescaleHomomorphism::Exp);
                assert_eq!(mass_carries.len(), 1);
                assert_eq!(weighted_carries.len(), 1);
                assert!(validity_bit, "must carry explicit validity bit");
            }
            other => panic!("expected Proven(AffineRescaledOnlineMerge), got {other:?}"),
        }
    }

    #[test]
    fn rejects_non_softmax_3_carry_counterexample_mq4u84() {
        // Counterexample from Astra mq4u84 #1:
        // m' = max(m, x), l' = l + exp(m), o' = o + exp(0)
        let m = ValId(0);
        let l = ValId(1);
        let o = ValId(2);
        let x = ValId(10);

        let carries = vec![
            CarryCarrier::Ssa {
                val: m,
                dtype: DType::F32,
                init: f32_const(f32::NEG_INFINITY),
                next: PureExpr::Binary {
                    op: PureBinaryOp::Max,
                    lhs: Box::new(PureExpr::Val(m)),
                    rhs: Box::new(PureExpr::Val(x)),
                    dtype: DType::F32,
                },
            },
            CarryCarrier::Ssa {
                val: l,
                dtype: DType::F32,
                init: f32_const(0.0),
                next: f32_add(
                    PureExpr::Val(l),
                    PureExpr::Math {
                        op: PureMathOp::Exp,
                        args: vec![PureExpr::Val(m)],
                        dtype: DType::F32,
                    },
                ),
            },
            CarryCarrier::Ssa {
                val: o,
                dtype: DType::F32,
                init: f32_const(0.0),
                next: f32_add(
                    PureExpr::Val(o),
                    PureExpr::Math {
                        op: PureMathOp::Exp,
                        args: vec![f32_const(0.0)],
                        dtype: DType::F32,
                    },
                ),
            },
        ];

        let res =
            prove_reduction_algebra(&empty_block(), &carries, ReductionAdmissionPolicy::Admitted);
        assert!(
            matches!(res, ReductionProofResult::OrderedOnly { .. }),
            "non-softmax 3-carry loop MUST be rejected as OrderedOnly, got {res:?}"
        );
    }

    #[test]
    fn rejects_flipped_sign_rescale_and_mismatched_homomorphism() {
        let m = ValId(0);
        let l = ValId(1);
        let s = ValId(10);
        let m_next = ValId(20);

        // Flipped sign: l' = l * exp(m' - m) + exp(s - m')
        let body = Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(
                StmtId(0),
                Stmt::Let {
                    dst: m_next,
                    dtype: DType::F32,
                    expr: PureExpr::Math {
                        op: PureMathOp::Max,
                        args: vec![PureExpr::Val(m), PureExpr::Val(s)],
                        dtype: DType::F32,
                    },
                },
            )],
            yields: vec![],
            local_scratches: Vec::new(),
        };
        let carries = vec![
            CarryCarrier::Ssa {
                val: m,
                dtype: DType::F32,
                init: f32_const(f32::NEG_INFINITY),
                next: PureExpr::Val(m_next),
            },
            CarryCarrier::Ssa {
                val: l,
                dtype: DType::F32,
                init: f32_const(0.0),
                next: f32_add(
                    f32_mul(
                        PureExpr::Val(l),
                        PureExpr::Math {
                            op: PureMathOp::Exp,
                            args: vec![f32_sub(PureExpr::Val(m_next), PureExpr::Val(m))],
                            dtype: DType::F32,
                        },
                    ),
                    PureExpr::Math {
                        op: PureMathOp::Exp,
                        args: vec![f32_sub(PureExpr::Val(s), PureExpr::Val(m_next))],
                        dtype: DType::F32,
                    },
                ),
            },
        ];
        let res = prove_reduction_algebra(&body, &carries, ReductionAdmissionPolicy::Admitted);
        assert!(
            matches!(res, ReductionProofResult::OrderedOnly { .. }),
            "flipped-sign exp(m' - m) MUST be rejected, got {res:?}"
        );
    }

    #[test]
    fn exact_admission_rejects_f32_sum_reassociation() {
        // Witness: [2^24, 1.0, -2^24] gives 0.0 left-to-right vs 1.0 right-to-left.
        let acc = ValId(0);
        let x = ValId(1);
        let carries = vec![CarryCarrier::Ssa {
            val: acc,
            dtype: DType::F32,
            init: f32_const(0.0),
            next: f32_add(PureExpr::Val(acc), PureExpr::Val(x)),
        }];

        let exact =
            prove_reduction_algebra(&empty_block(), &carries, ReductionAdmissionPolicy::Exact);
        assert!(
            matches!(exact, ReductionProofResult::OrderedOnly { .. }),
            "Exact admission MUST reject F32 Add reassociation, got {exact:?}"
        );

        let admitted =
            prove_reduction_algebra(&empty_block(), &carries, ReductionAdmissionPolicy::Admitted);
        assert!(
            matches!(
                admitted,
                ReductionProofResult::Proven(ReductionAlgebraProof::PureMonoid { .. })
            ),
            "Admitted policy should prove F32 Add PureMonoid, got {admitted:?}"
        );
    }

    #[test]
    fn validity_bit_preserves_signed_zero_mass_and_avoids_empty_nan() {
        let (body, carries) = make_online_softmax_loop(PureMathOp::Exp);
        let ReductionProofResult::Proven(proof) =
            prove_reduction_algebra(&body, &carries, ReductionAdmissionPolicy::Admitted)
        else {
            panic!("expected Proven");
        };
        let merge = derive_partial_merge_spec(&proof, SymExpr::Const(2), ValueResidency::Register);

        // Partition A has signed-zero-mass cancellation (+1, -1 => l = 0.0) while
        // numerator o = 8.0 survives! Because valid = true, merge MUST keep o = 8.0.
        let part_a_signed_zero = vec![
            SimValue::Bool(true),
            SimValue::F32(2.0),
            SimValue::F32(0.0),
            SimValue::F32(8.0),
        ];
        // Partition B is truly empty: valid = false, m = -inf, l = 0.0, o = 0.0.
        let part_b_empty = vec![
            SimValue::Bool(false),
            SimValue::F32(f32::NEG_INFINITY),
            SimValue::F32(0.0),
            SimValue::F32(0.0),
        ];

        let merged_ab = eval_combine_state(&merge, &part_a_signed_zero, &part_b_empty);
        assert_eq!(merged_ab[0], SimValue::Bool(true));
        assert_eq!(merged_ab[1], SimValue::F32(2.0));
        assert_eq!(merged_ab[2], SimValue::F32(0.0));
        assert_eq!(
            merged_ab[3],
            SimValue::F32(8.0),
            "explicit validity bit must preserve numerator 8.0 despite l == 0.0"
        );

        // Merging two truly empty partitions must remain valid=false with zero NaNs.
        let merged_empty = eval_combine_state(&merge, &part_b_empty, &part_b_empty);
        assert_eq!(merged_empty[0], SimValue::Bool(false));
        assert_eq!(merged_empty[1], SimValue::F32(f32::NEG_INFINITY));
        assert_eq!(merged_empty[2], SimValue::F32(0.0));
        assert_eq!(merged_empty[3], SimValue::F32(0.0));

        // Merging signed-zero-mass partition A with normal partition C (m=2.0, l=1.0, o=2.0)
        // must yield valid=true, m=2.0, l=1.0, o=10.0.
        let part_c = vec![
            SimValue::Bool(true),
            SimValue::F32(2.0),
            SimValue::F32(1.0),
            SimValue::F32(2.0),
        ];
        let merged_ac = eval_combine_state(&merge, &part_a_signed_zero, &part_c);
        assert_eq!(merged_ac[0], SimValue::Bool(true));
        assert_eq!(merged_ac[1], SimValue::F32(2.0));
        assert_eq!(merged_ac[2], SimValue::F32(1.0));
        assert_eq!(merged_ac[3], SimValue::F32(10.0));
    }

    #[test]
    fn exact_policy_rejects_float_select_minmax_for_nan_non_associativity() {
        // Floating-point `select(a > b, a, b)` is NOT associative on `[2, NaN, 1]`:
        // left-fold:  select(select(2 > NaN, 2, NaN) > 1, ..., 1) = select(NaN > 1, NaN, 1) = 1.0
        // right-fold: select(2 > select(NaN > 1, NaN, 1), 2, ...) = select(2 > 1, 2, 1)     = 2.0
        let sel_max = |a: f32, b: f32| if a > b { a } else { b };
        let vals = [2.0f32, f32::NAN, 1.0f32];
        let left_fold = sel_max(sel_max(vals[0], vals[1]), vals[2]);
        let right_fold = sel_max(vals[0], sel_max(vals[1], vals[2]));
        assert_eq!(left_fold, 1.0);
        assert_eq!(right_fold, 2.0);
        assert_ne!(left_fold, right_fold);

        let acc = ValId(1);
        let x = ValId(2);
        let next = PureExpr::Select {
            cond: Box::new(PureExpr::Binary {
                op: PureBinaryOp::Gt,
                lhs: Box::new(PureExpr::Val(acc)),
                rhs: Box::new(PureExpr::Val(x)),
                dtype: DType::Bool,
            }),
            then_val: Box::new(PureExpr::Val(acc)),
            else_val: Box::new(PureExpr::Val(x)),
            dtype: DType::F32,
        };
        let carries = vec![CarryCarrier::Ssa {
            val: acc,
            dtype: DType::F32,
            init: PureExpr::Const(ReferenceScalar::F32(f32::NEG_INFINITY.to_bits())),
            next,
        }];

        let exact =
            prove_reduction_algebra(&empty_block(), &carries, ReductionAdmissionPolicy::Exact);
        assert!(
            matches!(exact, ReductionProofResult::OrderedOnly { .. }),
            "Exact admission must reject float Select(a > b, a, b) as OrderedOnly, got {exact:?}"
        );

        let admitted =
            prove_reduction_algebra(&empty_block(), &carries, ReductionAdmissionPolicy::Admitted);
        assert!(
            matches!(
                admitted,
                ReductionProofResult::Proven(ReductionAlgebraProof::PureMonoid { .. })
            ),
            "Admitted policy may prove float Select(a > b, a, b), got {admitted:?}"
        );

        // Integer `Select(a > b, a, b)` IS strictly associative even under `Exact`.
        let int_carries = vec![CarryCarrier::Ssa {
            val: acc,
            dtype: DType::I32,
            init: PureExpr::Const(ReferenceScalar::I32(i32::MIN)),
            next: PureExpr::Select {
                cond: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Gt,
                    lhs: Box::new(PureExpr::Val(acc)),
                    rhs: Box::new(PureExpr::Val(x)),
                    dtype: DType::Bool,
                }),
                then_val: Box::new(PureExpr::Val(acc)),
                else_val: Box::new(PureExpr::Val(x)),
                dtype: DType::I32,
            },
        }];
        let exact_int =
            prove_reduction_algebra(&empty_block(), &int_carries, ReductionAdmissionPolicy::Exact);
        assert!(
            matches!(
                exact_int,
                ReductionProofResult::Proven(ReductionAlgebraProof::PureMonoid { .. })
            ),
            "Exact admission must still prove integer Select(a > b, a, b), got {exact_int:?}"
        );
    }

    #[test]
    fn conditional_if_scratch_update_is_not_proved_as_unconditional_monoid() {
        use seismic_loop_ir::{
            LoopProgram, PhysicalView, PrecisionContract, StorageAccess, StorageId, TensorDecl,
            TensorRole, WorkDomainId,
        };

        let scratch_tid = TensorId(0);
        let root_scope = ControlScopeId(0);
        let loop_scope = ControlScopeId(1);
        let then_scope = ControlScopeId(2);
        let else_scope = ControlScopeId(3);
        let red_axis = AxisId(0);
        let mask_val = ValId(1);
        let x_val = ValId(2);
        let loaded_s = ValId(3);
        let sum_val = ValId(4);

        let then_block = Block {
            scope: then_scope,
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![
                (
                    StmtId(1),
                    Stmt::Load {
                        dst: loaded_s,
                        tensor: scratch_tid,
                        indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                        dtype: DType::I32,
                        scope: then_scope,
                        component: None,
                    },
                ),
                (
                    StmtId(2),
                    Stmt::Let {
                        dst: sum_val,
                        dtype: DType::I32,
                        expr: PureExpr::Binary {
                            op: PureBinaryOp::Add,
                            lhs: Box::new(PureExpr::Val(loaded_s)),
                            rhs: Box::new(PureExpr::Val(x_val)),
                            dtype: DType::I32,
                        },
                    },
                ),
                (
                    StmtId(3),
                    Stmt::Store {
                        scope: then_scope,
                        tensor: scratch_tid,
                        indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                        value: PureExpr::Val(sum_val),
                    },
                ),
            ],
            yields: vec![],
            local_scratches: Vec::new(),
        };
        let else_block = Block {
            scope: else_scope,
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![],
            yields: vec![],
            local_scratches: Vec::new(),
        };
        let loop_body = Block {
            scope: loop_scope,
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(
                StmtId(4),
                Stmt::If {
                    cond: PureExpr::Val(mask_val),
                    then_block,
                    else_block,
                    joins: vec![],
                },
            )],
            yields: vec![],
            local_scratches: Vec::new(),
        };
        let program = LoopProgram {
            source_hash: 0,
            precision: PrecisionContract::default_fidelity_margin(),
            params: vec![],
            tensors: vec![TensorDecl {
                id: scratch_tid,
                view: PhysicalView {
                    storage: StorageId(0),
                    repr: seismic_lang::registry::representation("i32").unwrap(),
                    decoded_dtype: DType::I32,
                    extents: vec![SymExpr::Const(1)],
                    strides: vec![SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 0,
                    access: StorageAccess::DeviceReadWrite,
                    slab: None,
                },
                role: TensorRole::Scratch,
            }],
            result: seismic_loop_ir::RegionValue::Tuple(vec![]),
            use_edges: vec![],
            work_domains: vec![],
            body: Block {
                scope: root_scope,
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![(
                    StmtId(5),
                    Stmt::For {
                        axis: red_axis,
                        start: SymExpr::Const(0),
                        end: SymExpr::Const(16),
                        step: SymExpr::Const(1),
                        parallel: false,
                        domain: WorkDomainId(0),
                        carries: vec![],
                        body: loop_body.clone(),
                    },
                )],
                yields: vec![],
                local_scratches: Vec::new(),
            },
        };
        let scratch_owners = HashMap::from([(scratch_tid, root_scope)]);

        // 1. `extract_scratch_carriers` must NOT extract a conditional `if mask { s[0] = s[0] + x }`
        //    update as an unconditional scratch carrier.
        let extracted = extract_scratch_carriers(red_axis, &loop_body, &program, &scratch_owners);
        assert!(
            extracted.is_empty(),
            "conditional If scratch update must not be extracted as an unconditional carrier, got {extracted:?}"
        );

        // 2. Even if a ScratchTensor carrier is supplied directly to `prove_reduction_algebra`,
        //    the conditional store inside `Stmt::If` must fail closed to `OrderedOnly`.
        let manual_carrier = vec![CarryCarrier::ScratchTensor {
            tensor: scratch_tid,
            dtype: DType::I32,
            state_axes: vec![],
            state_extents: vec![SymExpr::Const(1)],
            init: None,
            next: PureExpr::Val(sum_val),
        }];
        let res = prove_reduction_algebra(
            &loop_body,
            &manual_carrier,
            ReductionAdmissionPolicy::Admitted,
        );
        assert!(
            matches!(res, ReductionProofResult::OrderedOnly { .. }),
            "conditional If scratch update must be OrderedOnly, got {res:?}"
        );
    }
}
