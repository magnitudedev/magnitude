//! Mechanical semantic lifting from `seismic_lang::entry::LogicalEntry`
//! (`SemanticProgram` / `SemanticFunction`) into structured [`LoopProgram`].
//!
//! Zero op-name tables, zero `FamilyId` switches, zero model-specific enums.
//! Every construct lifts purely from checked `SemanticNodeView` structure,
//! `StorageAccess`, `LoopKind`, and dataflow.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;

use seismic_lang::entry::{
    CheckReason, LogicalEntry, LoopKind, ParameterAccess, ParameterKind, PortBinding, RegionKind,
    ScalarRef, SemanticFunction, SemanticNodeView, SemanticProgram, SemanticType, SliceAxis,
    TensorAccess, ViewTransform,
};
use seismic_lang::expr::{
    AnyExpr, BinaryOp as ExprBinaryOp, CmpOp, ExprArena, IntExpr, LoopBinderId, NaryOp, NatExpr,
    NodeView, SymbolId, SymbolKind, UnaryOp as ExprUnaryOp,
};
use seismic_lang::ids::{RegionId, RepresentationId, SemanticValueId};
use seismic_lang::intrinsics::{AtomicOp, FillConstant, MathOp, PrimitiveId, ReduceOp, reduce_schema};
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::registry::{self, RepresentationKind};
use seismic_lang::syntax::ast::{BinaryOp, UnaryOp};
use seismic_lang::types::DType;

use crate::{
    collect_tensor_access_scopes, AdmitContract, AxisId, Block, ControlScopeId, LoopProgram,
    MemoryOrdering, PhysicalView, PureBinaryOp, PureExpr, PureMathOp, RegionParam, RegionValue,
    ScopeTree, SlabBacking, Stmt, StmtId, StorageAccess, StorageId, SymExpr, SyncScope, TensorDecl,
    TensorId, TensorRole, UseEdge, ValId, WorkDomainId, WorkDomainKind, WorkDomainRecord,
    WorkDomainStatus,
};

/// Error returned when a checked [`LogicalEntry`] cannot be mechanically
/// lifted into a well-formed [`LoopProgram`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LiftError {
    /// A `CallDimension` symbol declared in `entry.schema().dimensions()` could
    /// not be solved from input tensor axes (failing closed instead of creating
    /// a dangling `SymExpr::Param` absent from `LoopProgram::params`).
    UnresolvedCallDimension {
        entry_name: String,
        dim_name: String,
    },
    /// A checked primitive cannot be faithfully represented in [`LoopProgram`]
    /// without dropping semantics (e.g., `QuantizedComponentRead` reading a
    /// specific quantized plane rather than the decoded element).
    UnsupportedPrimitive {
        entry_name: String,
        primitive: String,
    },
}

impl fmt::Display for LiftError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnresolvedCallDimension {
                entry_name,
                dim_name,
            } => write!(
                f,
                "cannot resolve CallDimension `{dim_name}` of entry `{entry_name}` from input tensor axes"
            ),
            Self::UnsupportedPrimitive {
                entry_name,
                primitive,
            } => write!(
                f,
                "cannot lift unsupported primitive `{primitive}` in entry `{entry_name}` into LoopProgram"
            ),
        }
    }
}

impl std::error::Error for LiftError {}

/// Mechanically lift a checked [`LogicalEntry`]'s reference function into a
/// structured [`LoopProgram`]. Zero op-name or `FamilyId` dispatch.
///
/// Panics if [`try_lift_entry`] encounters an invariant violation (such as an
/// unsolvable `CallDimension`).
pub fn lift_entry(entry: &LogicalEntry, admit: AdmitContract) -> LoopProgram {
    try_lift_entry(entry, admit).unwrap_or_else(|err| panic!("lift_entry invariant violation: {err}"))
}

/// Fallible mechanical lifting of a checked [`LogicalEntry`] into a structured
/// [`LoopProgram`], failing closed on unsolvable `CallDimension`s.
pub fn try_lift_entry(entry: &LogicalEntry, admit: AdmitContract) -> Result<LoopProgram, LiftError> {
    try_lift_entry_with_statics(entry, admit, &BTreeMap::new())
}

/// Fallible mechanical lifting of a checked [`LogicalEntry`] with caller-supplied
/// static specialization dimension bindings (`NativeSpecialization::statics()`),
/// failing closed on unsolvable `CallDimension`s.
///
/// Only declared `CallDimension`s in `entry.schema().dimensions()` are folded
/// from `statics`; all declared schema parameters remain in their exact ABI
/// positions.
pub fn try_lift_entry_with_statics(
    entry: &LogicalEntry,
    admit: AdmitContract,
    statics: &BTreeMap<String, u64>,
) -> Result<LoopProgram, LiftError> {
    let program = entry.program();
    let root_fn = program.function(program.family(program.root()).reference().function());
    let mut lifter = Lifter::new(
        program,
        entry.arena(),
        admit,
        compute_source_hash(entry),
        program.family(program.root()).name().to_owned(),
    );

    let mut env = FrameEnv::default();
    let mut params = Vec::new();
    let mut param_tensors: Vec<(TensorId, Vec<NatExpr>)> = Vec::new();

    // 1. Bind root parameters (1-to-1 with `entry.schema().parameters()`).
    for (schema_param, fn_param) in entry.schema().parameters().iter().zip(root_fn.parameters()) {
        let info = root_fn.value(fn_param.value);
        match (&schema_param.kind, &info.ty, fn_param.access) {
            (
                ParameterKind::Tensor {
                    access,
                    representation,
                    axes,
                },
                SemanticType::Tensor(_),
                ParameterAccess::Tensor(_),
            ) => {
                let (role, storage_access) = classify_tensor_access(*access, schema_param.binding);
                let tid = lifter.alloc_tensor_placeholder(*representation, axes.len(), role, storage_access);
                param_tensors.push((tid, axes.clone()));
                params.push(RegionParam::Tensor(tid));
                env.tensors.insert(
                    fn_param.value,
                    TensorValue::Materialized(TensorBinding::identity(tid, Vec::new())),
                );
            }
            (ParameterKind::Scalar { dtype, symbol }, _, _) => {
                let val = lifter.fresh_val();
                lifter.val_dtypes.insert(val, *dtype);
                params.push(RegionParam::Scalar(val, *dtype));
                let pure = PureExpr::Val(val);
                let sym = SymExpr::Param(val);
                env.scalars.insert(fn_param.value, (pure.clone(), *dtype));
                env.syms.insert(fn_param.value, sym.clone());
                lifter.symbol_map.insert(*symbol, (sym, *dtype));
            }
            (ParameterKind::Index { symbol, .. }, _, _) => {
                let val = lifter.fresh_val();
                lifter.val_dtypes.insert(val, DType::I32);
                params.push(RegionParam::Scalar(val, DType::I32));
                let pure = PureExpr::Val(val);
                let sym = SymExpr::Param(val);
                env.scalars.insert(fn_param.value, (pure.clone(), DType::I32));
                env.syms.insert(fn_param.value, sym.clone());
                lifter.symbol_map.insert(*symbol, (sym, DType::I32));
            }
            (ParameterKind::Range { start, end, .. }, _, _) => {
                let sv = lifter.fresh_val();
                let ev = lifter.fresh_val();
                lifter.val_dtypes.insert(sv, DType::I32);
                lifter.val_dtypes.insert(ev, DType::I32);
                params.push(RegionParam::Scalar(sv, DType::I32));
                params.push(RegionParam::Scalar(ev, DType::I32));
                let sp = PureExpr::Val(sv);
                let ep = PureExpr::Val(ev);
                let ss = SymExpr::Param(sv);
                let es = SymExpr::Param(ev);
                env.ranges.insert(fn_param.value, ((sp, ss.clone()), (ep, es.clone())));
                lifter.symbol_map.insert(*start, (ss, DType::I32));
                lifter.symbol_map.insert(*end, (es, DType::I32));
            }
            _ => {
                let dtype = scalar_dtype_of(&info.ty);
                let val = lifter.fresh_val();
                lifter.val_dtypes.insert(val, dtype);
                params.push(RegionParam::Scalar(val, dtype));
                env.scalars.insert(fn_param.value, (PureExpr::Val(val), dtype));
                env.syms.insert(fn_param.value, SymExpr::Param(val));
            }
        }
    }

    // 2. Resolve CallDimension symbols from static specialization bindings,
    //    domain equalities, and input tensor axes so extents are expressed as
    //    `SymExpr::Const` when statically specialized or `SymExpr::Extent`
    //    when dynamic.
    lifter.resolve_dimensions(entry, &param_tensors, statics)?;

    // 3. Populate concrete symbolic extents and row-major strides for every
    //    parameter tensor now that dimension symbols are bound. Never write a
    //    self-referential compound expression (e.g. `FloorDiv(Extent(t, a), 4) * 4`)
    //    back into `decl.view.extents[a]` when `SymExpr::Extent { tensor: t, axis: a }`
    //    is already canonical.
    for (tid, nat_axes) in &param_tensors {
        let extents: Vec<SymExpr> = nat_axes
            .iter()
            .enumerate()
            .map(|(axis, &n)| {
                let lowered = lifter.lower_nat(n, &env);
                if lowered.mentions_extent(*tid, axis) {
                    SymExpr::Extent { tensor: *tid, axis }
                } else {
                    lowered
                }
            })
            .collect();
        let strides = row_major_strides(&extents);
        let decl = &mut lifter.tensors[tid.0 as usize];
        decl.view.extents = extents.clone();
        decl.view.strides = strides;
        if let Some(TensorValue::Materialized(binding)) = env.tensors.values_mut().find(|v| {
            matches!(v, TensorValue::Materialized(b) if b.base == *tid)
        }) {
            binding.extents = extents;
        }
    }

    // 4. Lower root region.
    let root_scope = lifter.fresh_scope();
    let root_domain = lifter.fresh_domain();
    let mut root_stmts = Vec::new();
    let mut root_uses = count_value_uses(root_fn);
    lifter.lower_region(root_fn, root_fn.root(), &mut env, &mut root_uses, root_scope, &mut root_stmts)?;

    // 5. Build exact `RegionValue` return preserving tuples, tensor views, and order.
    let mut result = lifter.build_return_value(root_fn, root_fn.results(), &env, root_scope, &mut root_stmts);
    lifter.mark_output_tensors(&result);

    let root_has_effect = stmts_have_side_effect(&root_stmts);
    lifter.record_domain(root_domain, WorkDomainKind::StraightLine, root_has_effect);

    let mut body = Block {
        scope: root_scope,
        domain: root_domain,
        params: params.clone(),
        stmts: root_stmts,
        yields: vec![result.clone()],
        local_scratches: Vec::new(),
    };

    // Ensure work_domains are sorted by id for deterministic inspection.
    lifter.work_domains.sort_by_key(|d| d.id.0);

    // Validate that no snapshot tensor join (`Select` / `If` with distinct arms)
    // diverges from `seismic-lang`'s view-aliasing semantics due to subsequent
    // mutation of the joined tensor or either arm's backing storage.
    validate_snapshot_tensor_joins(
        &body,
        &lifter.tensors,
        &lifter.snapshot_joins,
        &lifter.entry_name,
    )?;

    // Generic structural LoopIR optimizations:
    // - Stream dynamic-extent 2-pass online-softmax spans (Standard contract).
    // - Scalarize single-element dense scratch tensors (all contracts, bit-exact).
    // - Compact unreferenced scratch tensors.
    crate::opt::optimize_lifted_ir(
        admit,
        &mut params,
        &mut lifter.tensors,
        &mut body,
        &mut result,
        &mut lifter.work_domains,
        &mut lifter.scratch_decl_scopes,
        &lifter.sym_bounds,
    );

    // Generic acquire-prefix loop fission: when a sequential loop nest has
    // `LoadAcquireU64` strictly inside a store-free, read-only-input scalar
    // prefix followed by inner-loop compute, split the acquire prefix into a
    // preceding strictly-sequential loop nest so acquires preserve exact
    // sequential ordering while the remaining compute loop nest can parallelize.
    fission_acquire_prefix_loops(&mut lifter, &mut body);

    // Sound 4-rule structural loop-independence pass: upgrades proven-independent
    // `ControlLoop` domains to `WorkDomainKind::Parallel` (zero op-name tables).
    analyze_parallel_loops(
        &mut body,
        &lifter.tensors,
        &mut lifter.work_domains,
        &lifter.scratch_decl_scopes,
    );

    // Generic recurrence independent-axis distribution & state-tensor privatization:
    // operates only on remaining sequential `ControlLoop` nests, consuming whole-program
    // `ProgramAnalysis`, then re-runs `analyze_parallel_loops` on any newly
    // hoisted/fissioned loops.
    let mut program = LoopProgram {
        source_hash: lifter.source_hash,
        params,
        tensors: lifter.tensors,
        body,
        result,
        use_edges: lifter.use_edges,
        admit,
        work_domains: lifter.work_domains,
    };
    if crate::opt::optimize_recurrences(
        &mut program,
        &mut lifter.scratch_decl_scopes,
        &lifter.nonneg_vals,
        &lifter.sym_bounds,
    ) {
        analyze_parallel_loops(
            &mut program.body,
            &program.tensors,
            &mut program.work_domains,
            &lifter.scratch_decl_scopes,
        );
    }

    populate_block_local_scratches(
        &mut program.body,
        &program.tensors,
        &lifter.scratch_decl_scopes,
    );

    if crate::opt_deforest::optimize_deforestation(
        &mut program,
        &mut lifter.scratch_decl_scopes,
        &lifter.sym_bounds,
    ) {
        populate_block_local_scratches(
            &mut program.body,
            &program.tensors,
            &lifter.scratch_decl_scopes,
        );
    }

    Ok(program)
}

fn populate_block_local_scratches(
    root: &mut Block,
    tensors: &[TensorDecl],
    scratch_decl_scopes: &HashMap<TensorId, ControlScopeId>,
) {
    let mut by_scope: HashMap<ControlScopeId, Vec<TensorId>> = HashMap::new();
    for decl in tensors {
        if decl.role == TensorRole::Scratch {
            let scope = scratch_decl_scopes
                .get(&decl.id)
                .copied()
                .unwrap_or(root.scope);
            by_scope.entry(scope).or_default().push(decl.id);
        }
    }
    for tids in by_scope.values_mut() {
        tids.sort_unstable();
        tids.dedup();
    }

    fn assign_recursive(block: &mut Block, by_scope: &mut HashMap<ControlScopeId, Vec<TensorId>>) {
        block.local_scratches = by_scope.remove(&block.scope).unwrap_or_default();
        for (_, stmt) in &mut block.stmts {
            match stmt {
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    assign_recursive(then_block, by_scope);
                    assign_recursive(else_block, by_scope);
                }
                Stmt::For { body, .. } => {
                    assign_recursive(body, by_scope);
                }
                Stmt::While {
                    cond_block, body, ..
                } => {
                    assign_recursive(cond_block, by_scope);
                    assign_recursive(body, by_scope);
                }
                Stmt::Let { .. }
                | Stmt::DivRem { .. }
                | Stmt::Load { .. }
                | Stmt::Store { .. }
                | Stmt::Repack { .. }
                | Stmt::Atomic { .. }
                | Stmt::Check { .. }
                | Stmt::Return { .. } => {}
            }
        }
    }

    assign_recursive(root, &mut by_scope);

    // If any live scratch's recorded scope was eliminated during optimization,
    // attach it conservatively to the root block so every live scratch has a
    // lexical owner in the `Block` tree.
    if !by_scope.is_empty() {
        for (_, tids) in by_scope {
            root.local_scratches.extend(tids);
        }
        root.local_scratches.sort_unstable();
        root.local_scratches.dedup();
    }
}

fn compute_source_hash(entry: &LogicalEntry) -> u64 {
    let digest = entry.program().subject().digest();
    u64::from_le_bytes(digest[..8].try_into().expect("sha256 digest >= 8 bytes"))
}

fn direct_call_dim_symbol(arena: &ExprArena, expr: AnyExpr) -> Option<SymbolId> {
    match arena.view(expr) {
        NodeView::Symbol(sym) if matches!(arena.symbol_kind(sym), SymbolKind::CallDimension(_)) => {
            Some(sym)
        }
        NodeView::Unary {
            op: ExprUnaryOp::IntFromNat | ExprUnaryOp::NatFromInt,
            operand,
        } => direct_call_dim_symbol(arena, operand),
        _ => None,
    }
}

// ============================================================================
// Tensor View Algebra
// ============================================================================

/// A view over a physical `TensorId`, preserving slice offsets, point indices,
/// transpositions, and reshapes as composable index transformations.
#[derive(Clone, Debug, PartialEq)]
struct TensorBinding {
    base: TensorId,
    /// Symbolic extents of this view.
    extents: Vec<SymExpr>,
    /// Chain of transforms from outer (this view) to inner (base tensor).
    transforms: Vec<BoundViewTransform>,
}

#[derive(Clone, Debug, PartialEq)]
enum BoundViewTransform {
    Slice {
        axes: Vec<BoundSliceAxis>,
    },
    Transpose {
        permutation: Vec<usize>,
    },
    Reshape {
        /// Extents of the view (outer shape).
        view_extents: Vec<SymExpr>,
        /// Extents of the underlying tensor before this reshape (inner shape).
        inner_extents: Vec<SymExpr>,
    },
}

#[derive(Clone, Debug, PartialEq)]
enum BoundSliceAxis {
    Point(PureExpr),
    Range { start: Option<PureExpr> },
    Full,
}

impl TensorBinding {
    fn identity(base: TensorId, extents: Vec<SymExpr>) -> Self {
        Self {
            base,
            extents,
            transforms: Vec::new(),
        }
    }

    fn with_transform(&self, transform: BoundViewTransform, new_extents: Vec<SymExpr>) -> Self {
        let mut transforms = self.transforms.clone();
        transforms.push(transform);
        Self {
            base: self.base,
            extents: new_extents,
            transforms,
        }
    }
}

/// Compute the logical view's innermost contiguous bound for `AtomicOp::AwaitSlot`
/// before resolving `binding` to its base physical tensor.
///
/// If every view transform preserves the innermost axis contiguously (unit-stride
/// mapping onto the physical innermost axis), returns `SlotViewBound::Contiguous`
/// carrying the logical view's innermost extent and logical innermost index so
/// codegen intersects BOTH the physical and logical view remaining extents.
/// Otherwise (e.g., transpose moving the last axis, column slice with `Point` on
/// the last axis, reshape, or 0D view), returns `SlotViewBound::NonContiguous`.
fn sym_expr_const_divisor(expr: &SymExpr, divisors: &HashMap<SymExpr, i64>) -> i64 {
    let s = expr.simplify();
    let known = divisors.get(&s).copied().filter(|&d| d > 1).unwrap_or(1);
    let structural = match s {
        SymExpr::Const(v) => v.abs(),
        SymExpr::Mul(a, b) => {
            let da = sym_expr_const_divisor(&a, divisors);
            let db = sym_expr_const_divisor(&b, divisors);
            if da == 0 || db == 0 {
                0
            } else {
                da.saturating_mul(db)
            }
        }
        SymExpr::Add(a, b) | SymExpr::Sub(a, b) => {
            let da = sym_expr_const_divisor(&a, divisors);
            let db = sym_expr_const_divisor(&b, divisors);
            gcd_i64(da, db)
        }
        _ => 1,
    };
    if structural == 0 {
        0
    } else if known > 1 {
        let g = gcd_i64(known, structural);
        if g > 0 {
            (known / g).saturating_mul(structural)
        } else {
            known
        }
    } else {
        structural
    }
}

fn any_expr_const_divisor(
    arena: &ExprArena,
    expr: AnyExpr,
    raw_divisors: &HashMap<SymbolId, i64>,
) -> i64 {
    if let Some(c) = expr_const_i64(arena, expr) {
        return c.abs();
    }
    if let Some(sym) = direct_call_dim_symbol(arena, expr) {
        return raw_divisors.get(&sym).copied().unwrap_or(1);
    }
    match arena.view(expr) {
        NodeView::Binary {
            op: ExprBinaryOp::Mul,
            lhs,
            rhs,
        } => {
            let da = any_expr_const_divisor(arena, lhs, raw_divisors);
            let db = any_expr_const_divisor(arena, rhs, raw_divisors);
            if da == 0 || db == 0 {
                0
            } else {
                da.saturating_mul(db)
            }
        }
        NodeView::Binary {
            op: ExprBinaryOp::Add | ExprBinaryOp::Sub,
            lhs,
            rhs,
        } => {
            let da = any_expr_const_divisor(arena, lhs, raw_divisors);
            let db = any_expr_const_divisor(arena, rhs, raw_divisors);
            gcd_i64(da, db)
        }
        _ => 1,
    }
}

fn any_expr_min_bound(
    arena: &ExprArena,
    expr: AnyExpr,
    raw_bounds: &HashMap<SymbolId, (Option<i64>, Option<i64>)>,
) -> Option<i64> {
    if let Some(c) = expr_const_i64(arena, expr) {
        return Some(c);
    }
    if let Some(sym) = direct_call_dim_symbol(arena, expr) {
        return raw_bounds.get(&sym).and_then(|&(lo, _)| lo).or(Some(0));
    }
    match arena.view(expr) {
        NodeView::Binary {
            op: ExprBinaryOp::Add,
            lhs,
            rhs,
        } => {
            let la = any_expr_min_bound(arena, lhs, raw_bounds)?;
            let lb = any_expr_min_bound(arena, rhs, raw_bounds)?;
            la.checked_add(lb)
        }
        NodeView::Binary {
            op: ExprBinaryOp::Mul,
            lhs,
            rhs,
        } => {
            let la = any_expr_min_bound(arena, lhs, raw_bounds)?;
            let lb = any_expr_min_bound(arena, rhs, raw_bounds)?;
            if la >= 0 && lb >= 0 {
                la.checked_mul(lb)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn sym_expr_min_bound(expr: &SymExpr, bounds: &crate::analysis::SymBoundsMap) -> Option<i64> {
    let s = expr.simplify();
    if let SymExpr::Const(v) = s {
        return Some(v);
    }
    if let Some(&(Some(lo), _)) = bounds.get(&s) {
        return Some(lo);
    }
    match s {
        SymExpr::Add(a, b) => {
            let la = sym_expr_min_bound(&a, bounds)?;
            let lb = sym_expr_min_bound(&b, bounds)?;
            la.checked_add(lb)
        }
        SymExpr::Mul(a, b) => {
            let la = sym_expr_min_bound(&a, bounds)?;
            let lb = sym_expr_min_bound(&b, bounds)?;
            if la >= 0 && lb >= 0 {
                la.checked_mul(lb)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn unwrap_pure_expr_lift<'a>(
    mut expr: &'a PureExpr,
    val_def: &'a HashMap<ValId, PureExpr>,
    depth: u8,
) -> &'a PureExpr {
    if depth >= 12 {
        return expr;
    }
    loop {
        match expr {
            PureExpr::Cast { arg, to, .. }
                if matches!(to, DType::I32 | DType::U32 | DType::U64 | DType::Bool) =>
            {
                expr = arg;
            }
            PureExpr::Val(v) => {
                if let Some(def) = val_def.get(v) {
                    return unwrap_pure_expr_lift(def, val_def, depth + 1);
                }
                return expr;
            }
            _ => return expr,
        }
    }
}

fn try_pure_const_i64_lift(
    expr: &PureExpr,
    val_def: &HashMap<ValId, PureExpr>,
    div_rem_defs: &HashMap<ValId, (bool, PureExpr, PureExpr, DType)>,
    depth: u8,
) -> Option<i64> {
    if depth >= 12 {
        return None;
    }
    match expr {
        PureExpr::Const(ReferenceScalar::I32(v)) => Some(i64::from(*v)),
        PureExpr::Const(ReferenceScalar::U32(v)) => Some(i64::from(*v)),
        PureExpr::Const(ReferenceScalar::U64(v)) => i64::try_from(*v).ok(),
        PureExpr::Val(v) => {
            if let Some(d) = val_def.get(v) {
                return try_pure_const_i64_lift(d, val_def, div_rem_defs, depth + 1);
            }
            if let Some((is_rem, lhs, rhs, _)) = div_rem_defs.get(v) {
                let a = try_pure_const_i64_lift(lhs, val_def, div_rem_defs, depth + 1)?;
                let b = try_pure_const_i64_lift(rhs, val_def, div_rem_defs, depth + 1)?;
                if b == 0 {
                    return None;
                }
                return if *is_rem { a.checked_rem(b) } else { a.checked_div(b) };
            }
            None
        }
        PureExpr::Cast { arg, to, .. }
            if matches!(to, DType::I32 | DType::U32 | DType::U64) =>
        {
            let inner = try_pure_const_i64_lift(arg, val_def, div_rem_defs, depth + 1)?;
            match to {
                DType::U32 | DType::U64 if inner < 0 => None,
                _ => Some(inner),
            }
        }
        PureExpr::Binary { op, lhs, rhs, .. } => {
            let a = try_pure_const_i64_lift(lhs, val_def, div_rem_defs, depth + 1)?;
            let b = try_pure_const_i64_lift(rhs, val_def, div_rem_defs, depth + 1)?;
            match op {
                PureBinaryOp::Add => a.checked_add(b),
                PureBinaryOp::Sub => a.checked_sub(b),
                PureBinaryOp::Mul => a.checked_mul(b),
                _ => None,
            }
        }
        _ => None,
    }
}

fn pure_expr_const_divisor_lift(
    expr: &PureExpr,
    val_def: &HashMap<ValId, PureExpr>,
    div_rem_defs: &HashMap<ValId, (bool, PureExpr, PureExpr, DType)>,
    depth: u8,
) -> i64 {
    if depth >= 12 {
        return 1;
    }
    if let Some(c) = try_pure_const_i64_lift(expr, val_def, div_rem_defs, depth) {
        return c.abs();
    }
    match expr {
        PureExpr::Val(v) => val_def
            .get(v)
            .map_or(1, |d| pure_expr_const_divisor_lift(d, val_def, div_rem_defs, depth + 1)),
        PureExpr::Cast { arg, to, .. }
            if matches!(to, DType::I32 | DType::U32 | DType::U64) =>
        {
            pure_expr_const_divisor_lift(arg, val_def, div_rem_defs, depth + 1)
        }
        PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs,
            rhs,
            ..
        } => {
            let da = pure_expr_const_divisor_lift(lhs, val_def, div_rem_defs, depth + 1);
            let db = pure_expr_const_divisor_lift(rhs, val_def, div_rem_defs, depth + 1);
            if da == 0 || db == 0 {
                0
            } else {
                da.saturating_mul(db)
            }
        }
        PureExpr::Binary {
            op: PureBinaryOp::Add | PureBinaryOp::Sub,
            lhs,
            rhs,
            ..
        } => {
            let da = pure_expr_const_divisor_lift(lhs, val_def, div_rem_defs, depth + 1);
            let db = pure_expr_const_divisor_lift(rhs, val_def, div_rem_defs, depth + 1);
            gcd_i64(da, db)
        }
        PureExpr::Binary {
            op: PureBinaryOp::Shl,
            lhs,
            rhs,
            ..
        } => {
            let da = pure_expr_const_divisor_lift(lhs, val_def, div_rem_defs, depth + 1);
            if da == 0 {
                return 0;
            }
            if let Some(sh) = try_pure_const_i64_lift(rhs, val_def, div_rem_defs, depth + 1) {
                if (0..=30).contains(&sh) {
                    return da.saturating_mul(1i64 << sh);
                }
            }
            da
        }
        _ => 1,
    }
}

fn pure_to_sym_expr_lift(
    expr: &PureExpr,
    val_def: &HashMap<ValId, PureExpr>,
    div_rem_defs: &HashMap<ValId, (bool, PureExpr, PureExpr, DType)>,
    depth: u8,
) -> Option<SymExpr> {
    if depth >= 12 {
        return None;
    }
    if let Some(c) = try_pure_const_i64_lift(expr, val_def, div_rem_defs, depth) {
        return Some(SymExpr::Const(c));
    }
    match expr {
        PureExpr::Extent { tensor, axis } => Some(SymExpr::Extent {
            tensor: *tensor,
            axis: *axis,
        }),
        PureExpr::Axis(ax) => Some(SymExpr::Axis(*ax)),
        PureExpr::Val(v) => {
            if let Some(def) = val_def.get(v) {
                return pure_to_sym_expr_lift(def, val_def, div_rem_defs, depth + 1);
            }
            if let Some((is_rem, lhs, rhs, _)) = div_rem_defs.get(v) {
                if *is_rem {
                    return None;
                }
                let a = pure_to_sym_expr_lift(lhs, val_def, div_rem_defs, depth + 1)?;
                let b = pure_to_sym_expr_lift(rhs, val_def, div_rem_defs, depth + 1)?;
                return Some(SymExpr::FloorDiv(Box::new(a), Box::new(b)).simplify());
            }
            Some(SymExpr::Param(*v))
        }
        PureExpr::Cast { arg, to, .. }
            if matches!(to, DType::I32 | DType::U32 | DType::U64) =>
        {
            pure_to_sym_expr_lift(arg, val_def, div_rem_defs, depth + 1)
        }
        PureExpr::Binary { op, lhs, rhs, .. } => {
            let a = pure_to_sym_expr_lift(lhs, val_def, div_rem_defs, depth + 1)?;
            let b = pure_to_sym_expr_lift(rhs, val_def, div_rem_defs, depth + 1)?;
            let s = match op {
                PureBinaryOp::Add => SymExpr::Add(Box::new(a), Box::new(b)),
                PureBinaryOp::Sub => SymExpr::Sub(Box::new(a), Box::new(b)),
                PureBinaryOp::Mul => SymExpr::Mul(Box::new(a), Box::new(b)),
                _ => return None,
            };
            Some(s.simplify())
        }
        _ => None,
    }
}

/// Extract `(nonneg_proven, strict_upper_bounds)` for `target` from enclosing
/// `path_facts` and `axis_bounds`.
fn collect_path_bounds_for_expr(
    target: &PureExpr,
    val_def: &HashMap<ValId, PureExpr>,
    div_rem_defs: &HashMap<ValId, (bool, PureExpr, PureExpr, DType)>,
    path_facts: &[PureExpr],
    axis_bounds: &HashMap<AxisId, (SymExpr, SymExpr)>,
) -> (bool, Vec<SymExpr>) {
    let target_u = unwrap_pure_expr_lift(target, val_def, 0);
    let mut nonneg = false;
    let mut strict_uppers = Vec::new();

    if let PureExpr::Axis(ax) = target_u {
        if let Some((start, end)) = axis_bounds.get(ax) {
            if matches!(start.simplify(), SymExpr::Const(v) if v >= 0) {
                nonneg = true;
            }
            strict_uppers.push(end.simplify());
        }
    }

    let exprs_eq = |a: &PureExpr, b: &PureExpr| -> bool {
        a == b || unwrap_pure_expr_lift(a, val_def, 0) == unwrap_pure_expr_lift(b, val_def, 0)
    };

    for fact in path_facts {
        let f = unwrap_pure_expr_lift(fact, val_def, 0);
        let PureExpr::Binary { op, lhs, rhs, .. } = f else {
            continue;
        };
        match op {
            PureBinaryOp::Ge => {
                if exprs_eq(lhs, target_u)
                    && try_pure_const_i64_lift(rhs, val_def, div_rem_defs, 0)
                        .is_some_and(|c| c >= 0)
                {
                    nonneg = true;
                } else if exprs_eq(rhs, target_u) {
                    if let Some(u) = pure_to_sym_expr_lift(lhs, val_def, div_rem_defs, 0) {
                        strict_uppers.push(
                            SymExpr::Add(Box::new(u), Box::new(SymExpr::Const(1))).simplify(),
                        );
                    }
                }
            }
            PureBinaryOp::Gt => {
                if exprs_eq(lhs, target_u)
                    && try_pure_const_i64_lift(rhs, val_def, div_rem_defs, 0)
                        .is_some_and(|c| c >= -1)
                {
                    nonneg = true;
                } else if exprs_eq(rhs, target_u) {
                    if let Some(u) = pure_to_sym_expr_lift(lhs, val_def, div_rem_defs, 0) {
                        strict_uppers.push(u.simplify());
                    }
                }
            }
            PureBinaryOp::Lt => {
                if exprs_eq(lhs, target_u) {
                    if let Some(u) = pure_to_sym_expr_lift(rhs, val_def, div_rem_defs, 0) {
                        strict_uppers.push(u.simplify());
                    }
                } else if exprs_eq(rhs, target_u)
                    && try_pure_const_i64_lift(lhs, val_def, div_rem_defs, 0)
                        .is_some_and(|c| c >= -1)
                {
                    nonneg = true;
                }
            }
            PureBinaryOp::Le => {
                if exprs_eq(lhs, target_u) {
                    if let Some(u) = pure_to_sym_expr_lift(rhs, val_def, div_rem_defs, 0) {
                        strict_uppers.push(
                            SymExpr::Add(Box::new(u), Box::new(SymExpr::Const(1))).simplify(),
                        );
                    }
                } else if exprs_eq(rhs, target_u)
                    && try_pure_const_i64_lift(lhs, val_def, div_rem_defs, 0)
                        .is_some_and(|c| c >= 0)
                {
                    nonneg = true;
                }
            }
            _ => {}
        }
    }
    (nonneg, strict_uppers)
}

/// Decompose `expr` into candidate `(scale, base, offset)` decompositions where
/// `expr == scale * base + offset` with `scale >= 1` and `offset >= 0`.
/// Emits outer factorizations (e.g. `10 * round_lane` with `base = round_lane`)
/// BEFORE recursing into `round_lane`'s own definition (`1 + ...`) so path
/// bounds on `round_lane` are matched directly.
fn collect_affine_factorizations_lift<'a>(
    expr: &'a PureExpr,
    val_def: &'a HashMap<ValId, PureExpr>,
    div_rem_defs: &HashMap<ValId, (bool, PureExpr, PureExpr, DType)>,
    depth: u8,
    out: &mut Vec<(i64, &'a PureExpr, i64)>,
) {
    if depth >= 12 {
        return;
    }
    let u = unwrap_pure_expr_lift(expr, val_def, depth);
    out.push((1, u, 0));
    match u {
        PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs,
            rhs,
            ..
        } => {
            if let Some(c) = try_pure_const_i64_lift(rhs, val_def, div_rem_defs, depth + 1) {
                if c >= 0 {
                    let mut sub = Vec::new();
                    collect_affine_factorizations_lift(lhs, val_def, div_rem_defs, depth + 1, &mut sub);
                    for (s, b, off) in sub {
                        if let Some(new_off) = off.checked_add(c) {
                            out.push((s, b, new_off));
                        }
                    }
                }
            }
            if let Some(c) = try_pure_const_i64_lift(lhs, val_def, div_rem_defs, depth + 1) {
                if c >= 0 {
                    let mut sub = Vec::new();
                    collect_affine_factorizations_lift(rhs, val_def, div_rem_defs, depth + 1, &mut sub);
                    for (s, b, off) in sub {
                        if let Some(new_off) = off.checked_add(c) {
                            out.push((s, b, new_off));
                        }
                    }
                }
            }
        }
        PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs,
            rhs,
            ..
        } => {
            if let Some(k) = try_pure_const_i64_lift(rhs, val_def, div_rem_defs, depth + 1) {
                if k > 0 {
                    let mut sub = Vec::new();
                    collect_affine_factorizations_lift(lhs, val_def, div_rem_defs, depth + 1, &mut sub);
                    for (s, b, off) in sub {
                        if let (Some(ns), Some(noff)) = (s.checked_mul(k), off.checked_mul(k)) {
                            out.push((ns, b, noff));
                        }
                    }
                }
            }
            if let Some(k) = try_pure_const_i64_lift(lhs, val_def, div_rem_defs, depth + 1) {
                if k > 0 {
                    let mut sub = Vec::new();
                    collect_affine_factorizations_lift(rhs, val_def, div_rem_defs, depth + 1, &mut sub);
                    for (s, b, off) in sub {
                        if let (Some(ns), Some(noff)) = (s.checked_mul(k), off.checked_mul(k)) {
                            out.push((ns, b, noff));
                        }
                    }
                }
            }
        }
        _ => {}
    }
}

fn try_pure_i64_range_lift(
    expr: &PureExpr,
    val_def: &HashMap<ValId, PureExpr>,
    div_rem_defs: &HashMap<ValId, (bool, PureExpr, PureExpr, DType)>,
    path_facts: &[PureExpr],
    axis_bounds: &HashMap<AxisId, (SymExpr, SymExpr)>,
    depth: u8,
) -> Option<(i64, i64)> {
    if depth >= 12 {
        return None;
    }
    if let Some(c) = try_pure_const_i64_lift(expr, val_def, div_rem_defs, depth) {
        return Some((c, c));
    }
    let (nonneg, uppers) =
        collect_path_bounds_for_expr(expr, val_def, div_rem_defs, path_facts, axis_bounds);
    if nonneg {
        if let Some(hi) = uppers
            .iter()
            .filter_map(|u| match u {
                SymExpr::Const(v) if *v > 0 => Some(*v - 1),
                _ => None,
            })
            .min()
        {
            return Some((0, hi));
        }
    }
    match expr {
        PureExpr::Val(v) => {
            if let Some(d) = val_def.get(v) {
                return try_pure_i64_range_lift(
                    d,
                    val_def,
                    div_rem_defs,
                    path_facts,
                    axis_bounds,
                    depth + 1,
                );
            }
            if let Some((true, lhs, rhs, dtype)) = div_rem_defs.get(v) {
                let m = try_pure_const_i64_lift(rhs, val_def, div_rem_defs, depth + 1)?;
                if m <= 0 {
                    return None;
                }
                if matches!(dtype, DType::U32 | DType::U64) {
                    return Some((0, m - 1));
                }
                let (lo, _) = try_pure_i64_range_lift(
                    lhs,
                    val_def,
                    div_rem_defs,
                    path_facts,
                    axis_bounds,
                    depth + 1,
                )?;
                return (lo >= 0).then_some((0, m - 1));
            }
            None
        }
        PureExpr::Cast { arg, to, .. }
            if matches!(to, DType::I32 | DType::U32 | DType::U64) =>
        {
            let (lo, hi) = try_pure_i64_range_lift(
                arg,
                val_def,
                div_rem_defs,
                path_facts,
                axis_bounds,
                depth + 1,
            )?;
            if matches!(to, DType::U32 | DType::U64) && lo < 0 {
                return None;
            }
            Some((lo, hi))
        }
        PureExpr::Binary { op, lhs, rhs, .. } => match op {
            PureBinaryOp::BitAnd => {
                if let Some(mask) = try_pure_const_i64_lift(rhs, val_def, div_rem_defs, depth + 1) {
                    if mask >= 0 {
                        return Some((0, mask));
                    }
                }
                if let Some(mask) = try_pure_const_i64_lift(lhs, val_def, div_rem_defs, depth + 1) {
                    if mask >= 0 {
                        return Some((0, mask));
                    }
                }
                None
            }
            PureBinaryOp::Mul => {
                let (la, ha) = try_pure_i64_range_lift(
                    lhs,
                    val_def,
                    div_rem_defs,
                    path_facts,
                    axis_bounds,
                    depth + 1,
                )?;
                let (lb, hb) = try_pure_i64_range_lift(
                    rhs,
                    val_def,
                    div_rem_defs,
                    path_facts,
                    axis_bounds,
                    depth + 1,
                )?;
                let p = [
                    la.checked_mul(lb)?,
                    la.checked_mul(hb)?,
                    ha.checked_mul(lb)?,
                    ha.checked_mul(hb)?,
                ];
                Some((*p.iter().min().unwrap(), *p.iter().max().unwrap()))
            }
            PureBinaryOp::Add => {
                let (la, ha) = try_pure_i64_range_lift(
                    lhs,
                    val_def,
                    div_rem_defs,
                    path_facts,
                    axis_bounds,
                    depth + 1,
                )?;
                let (lb, hb) = try_pure_i64_range_lift(
                    rhs,
                    val_def,
                    div_rem_defs,
                    path_facts,
                    axis_bounds,
                    depth + 1,
                )?;
                Some((la.checked_add(lb)?, ha.checked_add(hb)?))
            }
            PureBinaryOp::Sub => {
                let (la, ha) = try_pure_i64_range_lift(
                    lhs,
                    val_def,
                    div_rem_defs,
                    path_facts,
                    axis_bounds,
                    depth + 1,
                )?;
                let (lb, hb) = try_pure_i64_range_lift(
                    rhs,
                    val_def,
                    div_rem_defs,
                    path_facts,
                    axis_bounds,
                    depth + 1,
                )?;
                Some((la.checked_sub(hb)?, ha.checked_sub(lb)?))
            }
            _ => None,
        },
        _ => None,
    }
}

/// Prove that `ext - idx >= min_elems` and `0 <= idx <= ext` statically.
#[allow(clippy::too_many_arguments)]
fn prove_remaining_elems_at_least(
    ext: &SymExpr,
    idx: &PureExpr,
    min_elems: i64,
    proven_min_ext: Option<i64>,
    sym_divisors: &HashMap<SymExpr, i64>,
    val_def: &HashMap<ValId, PureExpr>,
    div_rem_defs: &HashMap<ValId, (bool, PureExpr, PureExpr, DType)>,
    path_facts: &[PureExpr],
    axis_bounds: &HashMap<AxisId, (SymExpr, SymExpr)>,
) -> bool {
    let ext_s = ext.simplify();
    if let Some(i) = try_pure_const_i64_lift(idx, val_def, div_rem_defs, 0) {
        if i < 0 {
            return false;
        }
        if let SymExpr::Const(e) = ext_s {
            return e >= 0 && (e - i) >= min_elems;
        }
        if matches!(
            SymExpr::Sub(Box::new(ext_s.clone()), Box::new(SymExpr::Const(i))).simplify(),
            SymExpr::Const(rem) if rem >= min_elems
        ) {
            return true;
        }
        if proven_min_ext.is_some_and(|min_e| min_e.saturating_sub(i) >= min_elems) {
            return true;
        }
    }

    if let SymExpr::Const(e) = ext_s {
        if let Some((lo, hi)) =
            try_pure_i64_range_lift(idx, val_def, div_rem_defs, path_facts, axis_bounds, 0)
        {
            if lo >= 0 && e >= 0 && hi <= e && (e - hi) >= min_elems {
                return true;
            }
        }
    }

    // Algebraic path-guarded affine block proof:
    // If `idx == scale * base + offset` (`scale >= 1, offset >= 0`), and
    // `0 <= base < upper` is path-proven (or loop-axis proven), and
    // `ext >= scale * upper` (including `upper == ext / scale` with `scale | ext`),
    // then `ext - idx >= scale - offset`.
    let mut factorizations = Vec::new();
    collect_affine_factorizations_lift(idx, val_def, div_rem_defs, 0, &mut factorizations);
    let ext_div = sym_expr_const_divisor(&ext_s, sym_divisors);
    for (scale, base, offset) in factorizations {
        if scale <= offset || (scale - offset) < min_elems {
            continue;
        }
        let (nonneg, strict_uppers) =
            collect_path_bounds_for_expr(base, val_def, div_rem_defs, path_facts, axis_bounds);
        if !nonneg {
            continue;
        }
        for upper in strict_uppers {
            let u = upper.simplify();
            // Exact match `scale * upper == ext_s` or `ext_s - scale * upper >= 0`.
            let scaled =
                SymExpr::Mul(Box::new(SymExpr::Const(scale)), Box::new(u.clone())).simplify();
            if scaled == ext_s {
                return true;
            }
            if matches!(
                SymExpr::Sub(Box::new(ext_s.clone()), Box::new(scaled)).simplify(),
                SymExpr::Const(d) if d >= 0
            ) {
                return true;
            }
            // Exact division match `upper == ext_s / scale` with `scale | ext_s`.
            if let SymExpr::FloorDiv(num, den) = &u {
                if **num == ext_s
                    && **den == SymExpr::Const(scale)
                    && (ext_div == 0 || ext_div % scale == 0)
                {
                    return true;
                }
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn compute_await_slot_view_bound(
    base_tid: TensorId,
    decl: &TensorDecl,
    binding: &TensorBinding,
    logical_indices: &[PureExpr],
    phys_indices: &[PureExpr],
    gen_expr: &PureExpr,
    sym_divisors: &HashMap<SymExpr, i64>,
    sym_bounds: &crate::analysis::SymBoundsMap,
    val_def: &HashMap<ValId, PureExpr>,
    div_rem_defs: &HashMap<ValId, (bool, PureExpr, PureExpr, DType)>,
    path_facts: &[PureExpr],
    axis_bounds: &HashMap<AxisId, (SymExpr, SymExpr)>,
) -> crate::SlotViewBound {
    if binding.extents.is_empty() || logical_indices.len() != binding.extents.len() {
        return crate::SlotViewBound::NonContiguous;
    }
    let mut tracked_ax = binding.extents.len() - 1;
    for transform in binding.transforms.iter().rev() {
        match transform {
            BoundViewTransform::Slice { axes } => {
                if axes.is_empty() {
                    return crate::SlotViewBound::NonContiguous;
                }
                let mut logical_i = 0usize;
                let mut mapped_phys = None;
                for (phys_i, ax) in axes.iter().enumerate() {
                    match ax {
                        BoundSliceAxis::Point(_) => {}
                        BoundSliceAxis::Range { .. } | BoundSliceAxis::Full => {
                            if logical_i == tracked_ax {
                                mapped_phys = Some(phys_i);
                                break;
                            }
                            logical_i += 1;
                        }
                    }
                }
                if mapped_phys != Some(axes.len() - 1) {
                    return crate::SlotViewBound::NonContiguous;
                }
                tracked_ax = axes.len() - 1;
            }
            BoundViewTransform::Transpose { permutation } => {
                let Some(&in_ax) = permutation.get(tracked_ax) else {
                    return crate::SlotViewBound::NonContiguous;
                };
                if in_ax != permutation.len() - 1 {
                    return crate::SlotViewBound::NonContiguous;
                }
                tracked_ax = in_ax;
            }
            BoundViewTransform::Reshape { .. } => {
                return crate::SlotViewBound::NonContiguous;
            }
        }
    }
    let phys_strides = decl.view.strides.as_slice();
    let phys_last_extent = decl.view.extents.last();
    let last_extent = binding.extents.last().expect("non-empty extents").simplify();
    let last_index = logical_indices
        .last()
        .expect("matching logical_indices")
        .clone();
    let mut proven_divisors: Vec<(SymExpr, i64)> = sym_divisors
        .iter()
        .filter(|&(_, &d)| d > 1)
        .map(|(e, &d)| (e.simplify(), d))
        .collect();
    for stride in phys_strides {
        let s = stride.simplify();
        let d = sym_expr_const_divisor(&s, sym_divisors);
        if d > 1 && !matches!(s, SymExpr::Const(_)) && !proven_divisors.iter().any(|(e, _)| *e == s)
        {
            proven_divisors.push((s, d));
        }
    }
    if let Some(pe) = phys_last_extent {
        let s = pe.simplify();
        let d = sym_expr_const_divisor(&s, sym_divisors);
        if d > 1 && !matches!(s, SymExpr::Const(_)) && !proven_divisors.iter().any(|(e, _)| *e == s)
        {
            proven_divisors.push((s, d));
        }
    }
    let view_proven_min_extent = sym_expr_min_bound(&last_extent, sym_bounds);
    let phys_proven_min_extent = phys_last_extent.and_then(|e| sym_expr_min_bound(e, sym_bounds));

    // Owner 1 (`loop-ir` lift): prove typed `RingSlotRef` (alignment, 16B/32B
    // record footprint on both physical and logical views, and writability).
    let elem_bytes: Option<i64> = match decl.view.decoded_dtype {
        DType::I32 | DType::U32 | DType::F32 => Some(4),
        DType::U64 => Some(8),
        _ => None,
    };
    let ring_slot = (|| -> Option<crate::RingSlotRef> {
        let eb = elem_bytes?;
        if phys_strides.len() != phys_indices.len() || phys_strides.is_empty() {
            return None;
        }
        if phys_strides.last()?.simplify() != SymExpr::Const(1) {
            return None;
        }
        if eb == 4 {
            let linear_even = phys_indices.iter().zip(phys_strides.iter()).all(|(idx, stride)| {
                let i_div = pure_expr_const_divisor_lift(idx, val_def, div_rem_defs, 0);
                if i_div == 0 || i_div % 2 == 0 {
                    return true;
                }
                let s_div = sym_expr_const_divisor(stride, sym_divisors);
                s_div == 0 || s_div % 2 == 0
            });
            if !linear_even {
                return None;
            }
        }
        let phys_ext = phys_last_extent?;
        let phys_idx = phys_indices.last()?;
        let min_rec = 16 / eb;
        let min_wd = 32 / eb;
        let phys_16 = prove_remaining_elems_at_least(
            phys_ext,
            phys_idx,
            min_rec,
            phys_proven_min_extent,
            sym_divisors,
            val_def,
            div_rem_defs,
            path_facts,
            axis_bounds,
        );
        let view_16 = prove_remaining_elems_at_least(
            &last_extent,
            &last_index,
            min_rec,
            view_proven_min_extent,
            sym_divisors,
            val_def,
            div_rem_defs,
            path_facts,
            axis_bounds,
        );
        if !phys_16 || !view_16 {
            return None;
        }
        let phys_32 = prove_remaining_elems_at_least(
            phys_ext,
            phys_idx,
            min_wd,
            phys_proven_min_extent,
            sym_divisors,
            val_def,
            div_rem_defs,
            path_facts,
            axis_bounds,
        );
        let view_32 = prove_remaining_elems_at_least(
            &last_extent,
            &last_index,
            min_wd,
            view_proven_min_extent,
            sym_divisors,
            val_def,
            div_rem_defs,
            path_facts,
            axis_bounds,
        );
        let record_bytes = if phys_32 && view_32 { 32u32 } else { 16u32 };
        let writable = match decl.view.access {
            StorageAccess::Awaited => matches!(
                decl.role,
                TensorRole::InOut | TensorRole::Output | TensorRole::Scratch
            ),
            access => access.is_mutable(),
        };
        Some(crate::RingSlotRef {
            tensor: base_tid,
            slot_expr: last_index.clone(),
            gen_expr: gen_expr.clone(),
            record_bytes,
            origin_align_bytes: 8,
            writable,
            min_bytes: u64::from(record_bytes),
        })
    })();

    crate::SlotViewBound::Contiguous {
        last_extent,
        last_index,
        proven_divisors,
        phys_proven_min_extent,
        view_proven_min_extent,
        ring_slot,
    }
}

/// Monotonic arena index for an immutable lazy tensor expression node.
///
/// Every lazy expression allocation (including every inlined call invocation)
/// receives a fresh `LazyExprId`, so:
/// - Two calls `f(a)` and `f(b)` ALWAYS have distinct `LazyExprId`s even though
///   they come from the same callee `SemanticValueId` (eliminating cross-call
///   CSE aliasing by construction).
/// - Diamond DAG reuse (`let y = x * x; y + y`) shares the exact same
///   `LazyExprId` in O(1) with zero tree cloning, and memoizes in O(1) during
///   coordinate evaluation.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct LazyExprId(u32);

/// A tensor value in `FrameEnv`: either a materialized physical tensor (with
/// optional view transforms) or a pure, unmaterialized elementwise expression
/// stored in `Lifter::lazy_arena`.
///
/// Invariant (maintained by construction):
/// Every `TensorValue::Lazy` is sound to evaluate at the current program point:
/// no physical `TensorId` referenced in its leaves has been mutated since it
/// was constructed. Whenever a physical `TensorId` is about to be mutated,
/// any live `Lazy` binding referencing that `TensorId` is materialized first
/// (unless it is the exact same-index, last-use RHS of a `Store` into that `TensorId`).
#[derive(Clone, Debug)]
enum TensorValue {
    Materialized(TensorBinding),
    Lazy(LazyExprId),
}

#[derive(Clone, Debug)]
struct LazyTensorNode {
    /// Target representation of this expression (for materialization if forced).
    repr: RepresentationId,
    /// Decoded scalar dtype of each element.
    dtype: DType,
    /// Logical extents of this tensor expression.
    extents: Vec<SymExpr>,
    /// The lazy expression DAG node.
    kind: LazyTensorKind,
    /// Sorted, deduplicated set of physical leaf `TensorId`s reachable from
    /// this node, computed once on allocation so aliasing checks are O(leaves)
    /// instead of re-traversing diamond DAGs.
    referenced_tids: Vec<TensorId>,
}

#[derive(Clone, Debug)]
enum LazyTensorKind {
    Elementwise {
        primitive: PrimitiveId,
        inputs: Vec<LazyOperand>,
    },
    View {
        inner: LazyExprId,
        transform: BoundViewTransform,
    },
}

#[derive(Clone, Debug)]
enum LazyOperand {
    Tensor(TensorValue),
    Scalar(PureExpr, DType),
}

/// Coordinate-scoped memoization table for [`Lifter::eval_tensor_elem`].
///
/// Deduplicates both arena-backed `LazyExprId` nodes (O(1) per node, distinct
/// across separate inlined calls) and repeated leaf `TensorBinding` loads at
/// the same coordinate tuple.
#[derive(Default)]
struct LazyEvalMemo {
    lazy: HashMap<(LazyExprId, Vec<PureExpr>), (PureExpr, DType)>,
    loads: Vec<((TensorBinding, Vec<PureExpr>), (PureExpr, DType))>,
}

impl TensorValue {
    fn extents<'a>(&'a self, lazy_arena: &'a [LazyTensorNode]) -> &'a [SymExpr] {
        match self {
            TensorValue::Materialized(tb) => &tb.extents,
            TensorValue::Lazy(id) => &lazy_arena[id.0 as usize].extents,
        }
    }

    fn decoded_dtype(&self, tensors: &[TensorDecl], lazy_arena: &[LazyTensorNode]) -> DType {
        match self {
            TensorValue::Materialized(tb) => tensors[tb.base.0 as usize].view.decoded_dtype,
            TensorValue::Lazy(id) => lazy_arena[id.0 as usize].dtype,
        }
    }

    fn repr(&self, tensors: &[TensorDecl], lazy_arena: &[LazyTensorNode]) -> RepresentationId {
        match self {
            TensorValue::Materialized(tb) => tensors[tb.base.0 as usize].view.repr,
            TensorValue::Lazy(id) => lazy_arena[id.0 as usize].repr,
        }
    }

    fn as_materialized(&self) -> Option<&TensorBinding> {
        match self {
            TensorValue::Materialized(tb) => Some(tb),
            TensorValue::Lazy(_) => None,
        }
    }

    fn references_tensor(&self, tid: TensorId, lazy_arena: &[LazyTensorNode]) -> bool {
        match self {
            TensorValue::Materialized(tb) => tb.base == tid,
            TensorValue::Lazy(id) => lazy_arena[id.0 as usize]
                .referenced_tids
                .binary_search(&tid)
                .is_ok(),
        }
    }

    fn collect_referenced_tids(&self, lazy_arena: &[LazyTensorNode], out: &mut HashSet<TensorId>) {
        match self {
            TensorValue::Materialized(tb) => {
                out.insert(tb.base);
            }
            TensorValue::Lazy(id) => {
                out.extend(lazy_arena[id.0 as usize].referenced_tids.iter().copied());
            }
        }
    }

    /// Returns `true` iff evaluating `self` at logical coordinates `coords` and
    /// storing into `dst` at the same `coords` in a single parallel loop has no
    /// cross-iteration aliasing with `dst.base`.
    fn is_same_index_self_read(&self, dst: &TensorBinding, lazy_arena: &[LazyTensorNode]) -> bool {
        let mut visited = HashSet::new();
        self.is_same_index_self_read_inner(dst, lazy_arena, &mut visited)
    }

    fn is_same_index_self_read_inner(
        &self,
        dst: &TensorBinding,
        lazy_arena: &[LazyTensorNode],
        visited: &mut HashSet<LazyExprId>,
    ) -> bool {
        match self {
            TensorValue::Materialized(tb) => {
                tb.base != dst.base
                    || non_identity_transforms(&tb.transforms)
                        == non_identity_transforms(&dst.transforms)
            }
            TensorValue::Lazy(id) => {
                if !visited.insert(*id) {
                    return true;
                }
                let node = &lazy_arena[id.0 as usize];
                if node.referenced_tids.binary_search(&dst.base).is_err() {
                    return true;
                }
                match &node.kind {
                    LazyTensorKind::Elementwise { inputs, .. } => {
                        inputs.iter().all(|op| match op {
                            LazyOperand::Tensor(inner) => {
                                inner.is_same_index_self_read_inner(dst, lazy_arena, visited)
                            }
                            LazyOperand::Scalar(_, _) => true,
                        })
                    }
                    // Any view transform above a leaf may permute/shift coordinates,
                    // so disallow in-place self-aliasing if `dst.base` is referenced.
                    LazyTensorKind::View { inner, .. } => lazy_arena[inner.0 as usize]
                        .referenced_tids
                        .binary_search(&dst.base)
                        .is_err(),
                }
            }
        }
    }
}

fn is_identity_transform(t: &BoundViewTransform) -> bool {
    match t {
        BoundViewTransform::Slice { axes } => {
            axes.iter().all(|ax| matches!(ax, BoundSliceAxis::Full))
        }
        BoundViewTransform::Transpose { permutation } => {
            permutation.iter().enumerate().all(|(i, &p)| p == i)
        }
        BoundViewTransform::Reshape {
            view_extents,
            inner_extents,
        } => view_extents == inner_extents,
    }
}

fn non_identity_transforms(transforms: &[BoundViewTransform]) -> Vec<&BoundViewTransform> {
    transforms
        .iter()
        .filter(|t| !is_identity_transform(t))
        .collect()
}

// ============================================================================
// Lifter State & Frame Environment
// ============================================================================

#[derive(Clone, Default)]
struct FrameEnv {
    scalars: HashMap<SemanticValueId, (PureExpr, DType)>,
    syms: HashMap<SemanticValueId, SymExpr>,
    tensors: HashMap<SemanticValueId, TensorValue>,
    tuples: HashMap<SemanticValueId, Vec<LiftedValue>>,
    ranges: HashMap<SemanticValueId, ((PureExpr, SymExpr), (PureExpr, SymExpr))>,
    /// Maps `RuntimeValue(sv)` symbols bound in this frame.
    runtime_syms: HashMap<SemanticValueId, (PureExpr, SymExpr, DType)>,
}

#[derive(Clone, Debug)]
enum LiftedValue {
    Scalar(PureExpr, DType, Option<SymExpr>),
    Tensor(TensorValue),
    Tuple(Vec<LiftedValue>),
    Range((PureExpr, SymExpr), (PureExpr, SymExpr)),
}

impl FrameEnv {
    fn get_value(&self, id: SemanticValueId) -> Option<LiftedValue> {
        if let Some(t) = self.tensors.get(&id) {
            return Some(LiftedValue::Tensor(t.clone()));
        }
        if let Some(tup) = self.tuples.get(&id) {
            return Some(LiftedValue::Tuple(tup.clone()));
        }
        if let Some((s, e)) = self.ranges.get(&id) {
            return Some(LiftedValue::Range(s.clone(), e.clone()));
        }
        if let Some((p, d)) = self.scalars.get(&id) {
            return Some(LiftedValue::Scalar(p.clone(), *d, self.syms.get(&id).cloned()));
        }
        None
    }

    fn bind_value(&mut self, id: SemanticValueId, val: LiftedValue) {
        match val {
            LiftedValue::Scalar(p, d, sym) => {
                let s = sym.or_else(|| if d.is_int() { try_pure_to_sym(&p) } else { None });
                self.scalars.insert(id, (p.clone(), d));
                if let Some(sym_expr) = s {
                    self.syms.insert(id, sym_expr.clone());
                    self.runtime_syms.insert(id, (p, sym_expr, d));
                }
            }
            LiftedValue::Tensor(t) => {
                self.tensors.insert(id, t);
            }
            LiftedValue::Tuple(items) => {
                self.tuples.insert(id, items);
            }
            LiftedValue::Range(s, e) => {
                self.ranges.insert(id, (s, e));
            }
        }
    }
}

struct Lifter<'a> {
    program: &'a SemanticProgram,
    arena: &'a ExprArena,
    admit: AdmitContract,
    source_hash: u64,
    entry_name: String,
    next_val: u32,
    next_storage: u32,
    next_axis: u32,
    next_scope: u32,
    next_domain: u32,
    next_stmt: u32,
    tensors: Vec<TensorDecl>,
    use_edges: Vec<UseEdge>,
    work_domains: Vec<WorkDomainRecord>,
    symbol_map: HashMap<SymbolId, (SymExpr, DType)>,
    /// Domain-proven inclusive `(min, max)` bounds for resolved symbolic expressions.
    sym_bounds: crate::analysis::SymBoundsMap,
    /// Domain-proven positive divisors (`expr % d == 0`) for resolved symbolic expressions.
    sym_divisors: HashMap<SymExpr, i64>,
    /// `ValId`s lowered from Seismic `AnyExpr::Nat(_)` or tensor extents (proven `>= 0`).
    nonneg_vals: HashSet<ValId>,
    binder_map: HashMap<LoopBinderId, AxisId>,
    /// Tracks whether a `ValId` was loaded from a tensor with a specific repr.
    val_repr: HashMap<ValId, RepresentationId>,
    /// Tracks `ValId -> PureExpr` for structural loop classification.
    val_def: HashMap<ValId, PureExpr>,
    /// Tracks `ValId -> (is_rem, lhs, rhs, dtype)` for `Stmt::DivRem`.
    div_rem_defs: HashMap<ValId, (bool, PureExpr, PureExpr, DType)>,
    /// Path-sensitive boolean facts known true in the current control branch.
    path_facts: Vec<PureExpr>,
    /// Active loop axis `[start, end)` bounds for static index range proofs.
    axis_bounds: HashMap<AxisId, (SymExpr, SymExpr)>,
    /// Entry domain `where` predicate retained for path-sensitive disjunct elimination.
    domain_predicate: Option<AnyExpr>,
    /// Declared `DType` of every `ValId` (root `RegionParam::Scalar`, dim params, and emitted defs).
    val_dtypes: HashMap<ValId, DType>,
    /// Lexical declaration scope of every `TensorRole::Scratch` tensor allocated during lifting.
    scratch_decl_scopes: HashMap<TensorId, ControlScopeId>,
    /// Immutable arena of lazy tensor expression nodes, indexed by [`LazyExprId`].
    lazy_arena: Vec<LazyTensorNode>,
    /// Recorded snapshot tensor joins (`Select` / `If` that allocated a scratch
    /// copy instead of aliasing a single backing tensor), verified post-lift
    /// against `seismic-lang` view-aliasing semantics.
    snapshot_joins: Vec<SnapshotTensorJoin>,
    /// Transitive upstream arm storage provenance for each snapshot join storage,
    /// so nested joins (`s = (f ? b : a); t = (h ? c : s)`) inherit all upstream
    /// backing storages (`a`, `b`) when recording `t`.
    snapshot_storage_provenance: HashMap<StorageId, Vec<StorageId>>,
}

struct SnapshotTensorJoin {
    join_stmt_id: StmtId,
    dst_tid: TensorId,
    arm_storages: Vec<StorageId>,
    kind: &'static str,
}

impl<'a> Lifter<'a> {
    fn new(
        program: &'a SemanticProgram,
        arena: &'a ExprArena,
        admit: AdmitContract,
        source_hash: u64,
        entry_name: String,
    ) -> Self {
        Self {
            program,
            arena,
            admit,
            source_hash,
            entry_name,
            next_val: 0,
            next_storage: 0,
            next_axis: 0,
            next_scope: 0,
            next_domain: 0,
            next_stmt: 0,
            tensors: Vec::new(),
            use_edges: Vec::new(),
            work_domains: Vec::new(),
            symbol_map: HashMap::new(),
            sym_bounds: crate::analysis::SymBoundsMap::new(),
            sym_divisors: HashMap::new(),
            nonneg_vals: HashSet::new(),
            binder_map: HashMap::new(),
            val_repr: HashMap::new(),
            val_def: HashMap::new(),
            div_rem_defs: HashMap::new(),
            path_facts: Vec::new(),
            axis_bounds: HashMap::new(),
            domain_predicate: None,
            val_dtypes: HashMap::new(),
            scratch_decl_scopes: HashMap::new(),
            lazy_arena: Vec::new(),
            snapshot_joins: Vec::new(),
            snapshot_storage_provenance: HashMap::new(),
        }
    }

    fn push_path_fact(&mut self, expr: &PureExpr, depth: u8) {
        if depth >= 12 {
            return;
        }
        match expr {
            PureExpr::Binary {
                op: PureBinaryOp::LogicalAnd,
                lhs,
                rhs,
                ..
            } => {
                self.push_path_fact(lhs, depth + 1);
                self.push_path_fact(rhs, depth + 1);
            }
            PureExpr::Binary {
                op: PureBinaryOp::BitAnd,
                lhs,
                rhs,
                dtype: DType::Bool,
            } => {
                self.push_path_fact(lhs, depth + 1);
                self.push_path_fact(rhs, depth + 1);
            }
            PureExpr::Select {
                cond,
                then_val,
                else_val,
                ..
            } if matches!(
                else_val.as_ref(),
                PureExpr::Const(ReferenceScalar::Bool(false))
            ) =>
            {
                self.push_path_fact(cond, depth + 1);
                self.push_path_fact(then_val, depth + 1);
            }
            PureExpr::Val(v) => {
                if let Some(def) = self.val_def.get(v).cloned() {
                    self.push_path_fact(&def, depth + 1);
                } else {
                    self.path_facts.push(expr.clone());
                }
            }
            PureExpr::Cast { arg, to: DType::Bool, .. } => {
                self.push_path_fact(arg, depth + 1);
            }
            _ => {
                self.path_facts.push(expr.clone());
            }
        }
    }

    fn path_positive_symbols(&self) -> HashSet<SymbolId> {
        let mut pos_sym_exprs = Vec::new();
        for fact in &self.path_facts {
            let f = unwrap_pure_expr_lift(fact, &self.val_def, 0);
            let PureExpr::Binary { op, lhs, rhs, .. } = f else {
                continue;
            };
            let lc = try_pure_const_i64_lift(lhs, &self.val_def, &self.div_rem_defs, 0);
            let rc = try_pure_const_i64_lift(rhs, &self.val_def, &self.div_rem_defs, 0);
            let pos_side = match (op, lc, rc) {
                (PureBinaryOp::Gt, None, Some(c)) if c >= 0 => Some(lhs.as_ref()),
                (PureBinaryOp::Ge, None, Some(c)) if c >= 1 => Some(lhs.as_ref()),
                (PureBinaryOp::Ne, None, Some(0)) => Some(lhs.as_ref()),
                (PureBinaryOp::Lt, Some(c), None) if c >= 0 => Some(rhs.as_ref()),
                (PureBinaryOp::Le, Some(c), None) if c >= 1 => Some(rhs.as_ref()),
                (PureBinaryOp::Ne, Some(0), None) => Some(rhs.as_ref()),
                _ => None,
            };
            if let Some(side) = pos_side {
                if let Some(sym) =
                    pure_to_sym_expr_lift(side, &self.val_def, &self.div_rem_defs, 0)
                {
                    pos_sym_exprs.push(sym.simplify());
                }
            }
        }
        let mut out = HashSet::new();
        if pos_sym_exprs.is_empty() {
            return out;
        }
        for (&sym_id, (sym_expr, _)) in &self.symbol_map {
            let key = sym_expr.simplify();
            if pos_sym_exprs.iter().any(|p| *p == key) {
                out.insert(sym_id);
            }
        }
        out
    }

    fn alloc_lazy_node(
        &mut self,
        repr: RepresentationId,
        dtype: DType,
        extents: Vec<SymExpr>,
        kind: LazyTensorKind,
    ) -> LazyExprId {
        let mut referenced_tids = Vec::new();
        match &kind {
            LazyTensorKind::Elementwise { inputs, .. } => {
                for op in inputs {
                    if let LazyOperand::Tensor(tv) = op {
                        match tv {
                            TensorValue::Materialized(tb) => referenced_tids.push(tb.base),
                            TensorValue::Lazy(id) => referenced_tids
                                .extend(self.lazy_arena[id.0 as usize].referenced_tids.iter().copied()),
                        }
                    }
                }
            }
            LazyTensorKind::View { inner, .. } => {
                referenced_tids
                    .extend(self.lazy_arena[inner.0 as usize].referenced_tids.iter().copied());
            }
        }
        referenced_tids.sort_unstable();
        referenced_tids.dedup();
        let id = LazyExprId(
            u32::try_from(self.lazy_arena.len())
                .expect("lazy expression arena exceeded u32::MAX nodes"),
        );
        self.lazy_arena.push(LazyTensorNode {
            repr,
            dtype,
            extents,
            kind,
            referenced_tids,
        });
        id
    }

    fn fresh_val(&mut self) -> ValId {
        let id = ValId(self.next_val);
        self.next_val += 1;
        id
    }

    fn fresh_storage(&mut self) -> StorageId {
        let id = StorageId(self.next_storage);
        self.next_storage += 1;
        id
    }

    fn fresh_axis(&mut self) -> AxisId {
        let id = AxisId(self.next_axis);
        self.next_axis += 1;
        id
    }

    fn fresh_scope(&mut self) -> ControlScopeId {
        let id = ControlScopeId(self.next_scope);
        self.next_scope += 1;
        id
    }

    fn fresh_domain(&mut self) -> WorkDomainId {
        let id = WorkDomainId(self.next_domain);
        self.next_domain += 1;
        id
    }

    fn fresh_stmt(&mut self) -> StmtId {
        let id = StmtId(self.next_stmt);
        self.next_stmt += 1;
        id
    }

    fn record_domain(
        &mut self,
        id: WorkDomainId,
        kind: WorkDomainKind,
        has_observable_side_effect: bool,
    ) {
        self.work_domains.push(WorkDomainRecord {
            id,
            kind,
            has_observable_side_effect,
            status: WorkDomainStatus::Unassigned,
        });
    }

    fn alloc_tensor_placeholder(
        &mut self,
        repr: RepresentationId,
        rank: usize,
        role: TensorRole,
        access: StorageAccess,
    ) -> TensorId {
        let id = TensorId(self.tensors.len() as u32);
        let storage = self.fresh_storage();
        let info = registry::representation_info(repr);
        let slab = match access {
            StorageAccess::Slab { writable } => Some(SlabBacking {
                table_storage: self.fresh_storage(),
                page_bytes: SymExpr::Const(4096),
                writable,
            }),
            _ => None,
        };
        let extents = (0..rank).map(|axis| SymExpr::Extent { tensor: id, axis }).collect::<Vec<_>>();
        let strides = row_major_strides(&extents);
        self.tensors.push(TensorDecl {
            id,
            view: PhysicalView {
                storage,
                repr,
                decoded_dtype: info.decoded,
                extents,
                strides,
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access,
                slab,
            },
            role,
        });
        id
    }

    fn alloc_scratch_tensor(
        &mut self,
        repr: RepresentationId,
        extents: Vec<SymExpr>,
        scope: ControlScopeId,
    ) -> TensorId {
        let id = TensorId(self.tensors.len() as u32);
        let storage = self.fresh_storage();
        let info = registry::representation_info(repr);
        let extents: Vec<SymExpr> = extents.into_iter().map(|e| e.simplify()).collect();
        let strides = row_major_strides(&extents);
        self.tensors.push(TensorDecl {
            id,
            view: PhysicalView {
                storage,
                repr,
                decoded_dtype: info.decoded,
                extents,
                strides,
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access: StorageAccess::DeviceReadWrite,
                slab: None,
            },
            role: TensorRole::Scratch,
        });
        self.scratch_decl_scopes.insert(id, scope);
        id
    }

    /// Resolve every `CallDimension` symbol from `entry.domain()` equality
    /// constraints and input tensor axes via direct matching and simple
    /// algebraic inversion. Fails closed if any declared `CallDimension`
    /// remains unresolved rather than fabricating a dangling `SymExpr::Param`
    /// absent from `LoopProgram::params`.
    fn resolve_dimensions(
        &mut self,
        entry: &LogicalEntry,
        param_tensors: &[(TensorId, Vec<NatExpr>)],
        statics: &BTreeMap<String, u64>,
    ) -> Result<(), LiftError> {
        // Pre-seed declared `CallDimension` symbols with caller-supplied static
        // specialization values so compile-time constants propagate into
        // `domain_eqs`, parameter tensor extents, loop bounds, and conditions.
        // Only declared `CallDimension`s are matched; runtime scalar parameters
        // are never folded here.
        for dim in entry.schema().dimensions() {
            if let Some(&val) = statics.get(&dim.name) {
                if let Ok(const_val) = i64::try_from(val) {
                    self.symbol_map
                        .insert(dim.symbol, (SymExpr::Const(const_val), DType::I32));
                }
            }
        }

        let empty = FrameEnv::default();
        let mut domain_eqs: Vec<(AnyExpr, AnyExpr)> = Vec::new();
        collect_domain_equalities(
            self.arena,
            AnyExpr::Bool(entry.domain().predicate().node()),
            &mut domain_eqs,
        );
        let mut positive_syms: HashSet<SymbolId> = HashSet::new();
        collect_domain_positive_symbols(
            self.arena,
            AnyExpr::Bool(entry.domain().predicate().node()),
            &mut positive_syms,
        );

        // Record every tensor-axis expression (and constant domain equalities)
        // so composite subexpressions shared across axes (e.g. `2 * NK + NK * GV`
        // paired with `NK * GV`, or `2 * P + S == 256`) substitute cleanly.
        let mut known_exprs: HashMap<AnyExpr, SymExpr> = HashMap::new();
        for &(lhs, rhs) in &domain_eqs {
            if self.expr_all_symbols_known(lhs) {
                let ls = self.lower_any_sym(lhs, &empty).simplify();
                if matches!(ls, SymExpr::Const(c) if c >= 0) {
                    known_exprs.entry(rhs).or_insert(ls);
                }
            }
            if self.expr_all_symbols_known(rhs) {
                let rs = self.lower_any_sym(rhs, &empty).simplify();
                if matches!(rs, SymExpr::Const(c) if c >= 0) {
                    known_exprs.entry(lhs).or_insert(rs);
                }
            }
        }
        for &(tid, ref axes) in param_tensors {
            for (axis_idx, &nat_expr) in axes.iter().enumerate() {
                let sym = if self.expr_all_symbols_known(AnyExpr::Nat(nat_expr)) {
                    let lowered = self.lower_nat(nat_expr, &empty);
                    if matches!(lowered, SymExpr::Const(c) if c >= 0) {
                        lowered
                    } else {
                        SymExpr::Extent {
                            tensor: tid,
                            axis: axis_idx,
                        }
                    }
                } else {
                    SymExpr::Extent {
                        tensor: tid,
                        axis: axis_idx,
                    }
                };
                known_exprs.entry(AnyExpr::Nat(nat_expr)).or_insert(sym);
            }
        }

        // Solve pure domain equalities (e.g. `KV == 4`, `G == 4`, `2 * P + S == 256`)
        // first so compile-time constants take precedence over symbolic `Extent`s.
        self.solve_domain_eqs(&domain_eqs, &empty, &known_exprs, &positive_syms);

        // First pass: bind every directly observed single-symbol `CallDimension`
        // extent (e.g. `C[K]`) BEFORE any algebraic/product inversion so direct
        // extents always take precedence over derived expressions (AS-26).
        for &(tid, ref axes) in param_tensors {
            for (axis_idx, &nat_expr) in axes.iter().enumerate() {
                if let Some(sym) = direct_call_dim_symbol(self.arena, AnyExpr::Nat(nat_expr)) {
                    if !self.symbol_map.contains_key(&sym) {
                        let ext_sym = SymExpr::Extent {
                            tensor: tid,
                            axis: axis_idx,
                        };
                        self.symbol_map.insert(sym, (ext_sym, DType::I32));
                        self.solve_domain_eqs(&domain_eqs, &empty, &known_exprs, &positive_syms);
                    }
                }
            }
        }

        // Fixed-point loop: direct Symbol(d), subexpression substitution, and
        // algebraic inversion. After any axis binds a symbol, immediately re-run
        // domain equalities so constrained combinations (like `2 * P + S == 256`
        // once `P` is bound) resolve to constants before later axes bind them to
        // runtime `Extent`s.
        for _ in 0..8 {
            let mut progress = false;
            for &(tid, ref axes) in param_tensors {
                for (axis_idx, &nat_expr) in axes.iter().enumerate() {
                    let ext_sym = SymExpr::Extent {
                        tensor: tid,
                        axis: axis_idx,
                    };
                    if self.try_solve_dim_eq(
                        AnyExpr::Nat(nat_expr),
                        ext_sym,
                        &empty,
                        &known_exprs,
                        &positive_syms,
                    ) {
                        progress = true;
                        self.solve_domain_eqs(&domain_eqs, &empty, &known_exprs, &positive_syms);
                    }
                }
            }
            if !progress {
                break;
            }
        }
        let entry_name = entry.program().family(entry.program().root()).name();
        for dim in entry.schema().dimensions() {
            if !self.symbol_map.contains_key(&dim.symbol) {
                return Err(LiftError::UnresolvedCallDimension {
                    entry_name: entry_name.to_string(),
                    dim_name: dim.name.clone(),
                });
            }
        }
        // Every Seismic `nat` call dimension satisfies `[0, i32::MAX]` by contract
        // (matching `sym_expr_bounds` and `PureExpr::Extent`'s `I32` representation).
        for dim in entry.schema().dimensions() {
            if let Some((sym_expr, _)) = self.symbol_map.get(&dim.symbol) {
                let key = sym_expr.simplify();
                if matches!(key, SymExpr::Const(_)) {
                    continue;
                }
                let entry = self.sym_bounds.entry(key).or_insert((None, None));
                entry.0 = Some(entry.0.map_or(0, |cur| cur.max(0)));
                entry.1 = Some(
                    entry
                        .1
                        .map_or(i64::from(i32::MAX), |cur| cur.min(i64::from(i32::MAX))),
                );
            }
        }
        let known_consts: HashMap<SymbolId, i64> = self
            .symbol_map
            .iter()
            .filter_map(|(&sym_id, (sym_expr, _))| match sym_expr.simplify() {
                SymExpr::Const(v) => Some((sym_id, v)),
                _ => None,
            })
            .collect();
        let domain_pred = AnyExpr::Bool(entry.domain().predicate().node());
        self.domain_predicate = Some(domain_pred);
        let empty_pos = HashSet::new();
        let mut raw_sym_bounds: HashMap<SymbolId, (Option<i64>, Option<i64>)> = HashMap::new();
        collect_domain_symbol_bounds(
            self.arena,
            domain_pred,
            &known_consts,
            &empty_pos,
            &mut raw_sym_bounds,
        );
        for (&sym_id, &(lo, hi)) in &raw_sym_bounds {
            if let Some((sym_expr, _)) = self.symbol_map.get(&sym_id) {
                let key = sym_expr.simplify();
                if matches!(key, SymExpr::Const(_)) {
                    continue;
                }
                let entry = self.sym_bounds.entry(key).or_insert((None, None));
                if let Some(l) = lo {
                    entry.0 = Some(entry.0.map_or(l, |cur| cur.max(l)));
                }
                if let Some(h) = hi {
                    entry.1 = Some(entry.1.map_or(h, |cur| cur.min(h)));
                }
            }
        }
        let mut raw_sym_divisors: HashMap<SymbolId, i64> = HashMap::new();
        collect_domain_symbol_divisors(
            self.arena,
            domain_pred,
            &known_consts,
            &empty_pos,
            &mut raw_sym_divisors,
        );
        for (&sym_id, &div) in &raw_sym_divisors {
            if let Some((sym_expr, _)) = self.symbol_map.get(&sym_id) {
                let key = sym_expr.simplify();
                if !matches!(key, SymExpr::Const(_)) && div > 1 {
                    record_sym_divisor(&mut self.sym_divisors, key, div);
                }
            }
        }
        // Propagate resolved symbol bounds and divisibility to all parameter
        // tensor extents whose symbolic expression equals a bounded/divisible
        // symbol (e.g. `rest.extent(2) == P` when `P` was resolved from
        // `top.extent(2) - 1`, or `scratch.extent(1) == 10 * LANES`), and seed
        // each Seismic `nat` tensor extent with its `[0, i32::MAX]` contract.
        for &(tid, ref axes) in param_tensors {
            for (axis_idx, &nat_expr) in axes.iter().enumerate() {
                let ext_key = SymExpr::Extent {
                    tensor: tid,
                    axis: axis_idx,
                };
                let entry = self.sym_bounds.entry(ext_key.clone()).or_insert((None, None));
                entry.0 = Some(entry.0.map_or(0, |cur| cur.max(0)));
                entry.1 = Some(
                    entry
                        .1
                        .map_or(i64::from(i32::MAX), |cur| cur.min(i64::from(i32::MAX))),
                );
                if let Some(lo) = any_expr_min_bound(self.arena, AnyExpr::Nat(nat_expr), &raw_sym_bounds) {
                    let entry = self.sym_bounds.entry(ext_key.clone()).or_insert((None, None));
                    entry.0 = Some(entry.0.map_or(lo, |cur| cur.max(lo)));
                }
                let nat_div = any_expr_const_divisor(self.arena, AnyExpr::Nat(nat_expr), &raw_sym_divisors);
                if nat_div > 1 {
                    record_sym_divisor(&mut self.sym_divisors, ext_key.clone(), nat_div);
                }
                if self.expr_all_symbols_known(AnyExpr::Nat(nat_expr)) {
                    let sym = self.lower_nat(nat_expr, &empty).simplify();
                    if let Some(&(lo, hi)) = self.sym_bounds.get(&sym) {
                        let entry = self.sym_bounds.entry(ext_key.clone()).or_insert((None, None));
                        if let Some(l) = lo {
                            entry.0 = Some(entry.0.map_or(l, |cur| cur.max(l)));
                        }
                        if let Some(h) = hi {
                            entry.1 = Some(entry.1.map_or(h, |cur| cur.min(h)));
                        }
                    } else if let Some(lo) = sym_expr_min_bound(&sym, &self.sym_bounds) {
                        let entry = self.sym_bounds.entry(ext_key.clone()).or_insert((None, None));
                        entry.0 = Some(entry.0.map_or(lo, |cur| cur.max(lo)));
                    }
                    let sym_div = sym_expr_const_divisor(&sym, &self.sym_divisors);
                    if sym_div > 1 {
                        record_sym_divisor(&mut self.sym_divisors, ext_key, sym_div);
                    }
                }
            }
        }
        Ok(())
    }

    fn solve_domain_eqs(
        &mut self,
        domain_eqs: &[(AnyExpr, AnyExpr)],
        env: &FrameEnv,
        known_exprs: &HashMap<AnyExpr, SymExpr>,
        positive_syms: &HashSet<SymbolId>,
    ) {
        for _ in 0..8 {
            let mut progress = false;
            for &(lhs, rhs) in domain_eqs {
                if self.expr_all_symbols_known(lhs) {
                    let ls = self.lower_any_sym(lhs, env).simplify();
                    if !sym_contains_param(&ls)
                        && self.try_solve_dim_eq(rhs, ls, env, known_exprs, positive_syms)
                    {
                        progress = true;
                    }
                }
                if self.expr_all_symbols_known(rhs) {
                    let rs = self.lower_any_sym(rhs, env).simplify();
                    if !sym_contains_param(&rs)
                        && self.try_solve_dim_eq(lhs, rs, env, known_exprs, positive_syms)
                    {
                        progress = true;
                    }
                }
            }
            if !progress {
                break;
            }
        }
    }

    fn resolve_known_dim_subexpr(
        &self,
        expr: AnyExpr,
        env: &FrameEnv,
        known_exprs: &HashMap<AnyExpr, SymExpr>,
    ) -> Option<SymExpr> {
        if self.expr_all_symbols_known(expr) {
            return Some(self.lower_any_sym(expr, env));
        }
        if let Some(sym) = known_exprs.get(&expr) {
            return Some(sym.clone());
        }
        None
    }

    fn try_solve_dim_eq(
        &mut self,
        expr: AnyExpr,
        rhs_sym: SymExpr,
        env: &FrameEnv,
        known_exprs: &HashMap<AnyExpr, SymExpr>,
        positive_syms: &HashSet<SymbolId>,
    ) -> bool {
        match self.arena.view(expr) {
            NodeView::Symbol(sym) => {
                if matches!(self.arena.symbol_kind(sym), SymbolKind::CallDimension(_))
                    && !self.symbol_map.contains_key(&sym)
                {
                    let simplified = rhs_sym.simplify();
                    if matches!(simplified, SymExpr::Const(c) if c < 0) {
                        return false;
                    }
                    self.symbol_map.insert(sym, (simplified, DType::I32));
                    return true;
                }
                false
            }
            NodeView::Unary {
                op: ExprUnaryOp::IntFromNat | ExprUnaryOp::NatFromInt,
                operand,
            } => self.try_solve_dim_eq(operand, rhs_sym, env, known_exprs, positive_syms),
            NodeView::Binary { op, lhs, rhs } => {
                let lhs_sym = self.resolve_known_dim_subexpr(lhs, env, known_exprs);
                let rhs_sym_opt = self.resolve_known_dim_subexpr(rhs, env, known_exprs);
                match op {
                    ExprBinaryOp::Add => {
                        if let (Some(ls), None) = (lhs_sym.as_ref(), rhs_sym_opt.as_ref()) {
                            let ns = SymExpr::Sub(Box::new(rhs_sym), Box::new(ls.clone()));
                            return self.try_solve_dim_eq(rhs, ns, env, known_exprs, positive_syms);
                        }
                        if let (None, Some(rs)) = (lhs_sym.as_ref(), rhs_sym_opt.as_ref()) {
                            let ns = SymExpr::Sub(Box::new(rhs_sym), Box::new(rs.clone()));
                            return self.try_solve_dim_eq(lhs, ns, env, known_exprs, positive_syms);
                        }
                    }
                    ExprBinaryOp::Sub => {
                        if let (None, Some(rs)) = (lhs_sym.as_ref(), rhs_sym_opt.as_ref()) {
                            let ns = SymExpr::Add(Box::new(rhs_sym), Box::new(rs.clone()));
                            return self.try_solve_dim_eq(lhs, ns, env, known_exprs, positive_syms);
                        }
                        if let (Some(ls), None) = (lhs_sym.as_ref(), rhs_sym_opt.as_ref()) {
                            let ns = SymExpr::Sub(Box::new(ls.clone()), Box::new(rhs_sym));
                            return self.try_solve_dim_eq(rhs, ns, env, known_exprs, positive_syms);
                        }
                    }
                    ExprBinaryOp::Mul => {
                        if let (Some(ls), None) = (lhs_sym.as_ref(), rhs_sym_opt.as_ref()) {
                            let ls = ls.simplify();
                            if expr_statically_positive(self.arena, lhs, &ls, positive_syms) {
                                let ns = SymExpr::FloorDiv(Box::new(rhs_sym), Box::new(ls));
                                return self.try_solve_dim_eq(
                                    rhs,
                                    ns,
                                    env,
                                    known_exprs,
                                    positive_syms,
                                );
                            }
                        }
                        if let (None, Some(rs)) = (lhs_sym.as_ref(), rhs_sym_opt.as_ref()) {
                            let rs = rs.simplify();
                            if expr_statically_positive(self.arena, rhs, &rs, positive_syms) {
                                let ns = SymExpr::FloorDiv(Box::new(rhs_sym), Box::new(rs));
                                return self.try_solve_dim_eq(
                                    lhs,
                                    ns,
                                    env,
                                    known_exprs,
                                    positive_syms,
                                );
                            }
                        }
                    }
                    _ => {}
                }
                false
            }
            NodeView::Nary {
                op: NaryOp::Product,
                operands,
            } => {
                let mut unknown: Option<AnyExpr> = None;
                let mut known_prod = SymExpr::Const(1);
                for &op_expr in operands {
                    if let Some(s) = self.resolve_known_dim_subexpr(op_expr, env, known_exprs) {
                        let s = s.simplify();
                        if !expr_statically_positive(self.arena, op_expr, &s, positive_syms) {
                            return false;
                        }
                        known_prod = SymExpr::Mul(Box::new(known_prod), Box::new(s)).simplify();
                    } else if unknown.is_none() {
                        unknown = Some(op_expr);
                    } else {
                        return false;
                    }
                }
                if let Some(target) = unknown {
                    let ns = SymExpr::FloorDiv(Box::new(rhs_sym), Box::new(known_prod));
                    return self.try_solve_dim_eq(target, ns, env, known_exprs, positive_syms);
                }
                false
            }
            _ => false,
        }
    }

    fn expr_all_symbols_known(&self, expr: AnyExpr) -> bool {
        self.arena
            .free_symbols(expr)
            .into_iter()
            .all(|s| self.symbol_map.contains_key(&s))
    }

    /// Emit a statement into `out`, mechanically recording `UseEdge`s for every
    /// operand site `(consumer, operand_idx)`.
    fn emit(&mut self, stmt: Stmt, out: &mut Vec<(StmtId, Stmt)>) -> StmtId {
        let id = self.fresh_stmt();
        match &stmt {
            Stmt::Let { dst, dtype, expr } => {
                self.val_def.insert(*dst, expr.clone());
                self.val_dtypes.insert(*dst, *dtype);
            }
            Stmt::DivRem {
                dst,
                is_rem,
                lhs,
                rhs,
                dtype,
            } => {
                self.div_rem_defs
                    .insert(*dst, (*is_rem, lhs.clone(), rhs.clone(), *dtype));
                self.val_dtypes.insert(*dst, *dtype);
            }
            Stmt::Load { dst, dtype, .. } => {
                self.val_dtypes.insert(*dst, *dtype);
            }
            Stmt::Atomic { dst_val, dtype, .. } => {
                self.val_dtypes.insert(*dst_val, *dtype);
            }
            Stmt::For { carries, .. } | Stmt::While { carries, .. } => {
                for (val, dtype, ..) in carries {
                    self.val_dtypes.insert(*val, *dtype);
                }
            }
            Stmt::If { joins, .. } => {
                for (param, _, _) in joins {
                    if let RegionParam::Scalar(val, dtype) = param {
                        self.val_dtypes.insert(*val, *dtype);
                    }
                }
            }
            _ => {}
        }
        self.record_use_edges(id, &stmt);
        out.push((id, stmt));
        id
    }

    fn record_use_edges(&mut self, consumer: StmtId, stmt: &Stmt) {
        let exact_required = self.admit == AdmitContract::Exact;
        match stmt {
            Stmt::Let { expr, .. } => {
                self.collect_expr_uses(consumer, expr, 0, None, exact_required);
            }
            Stmt::DivRem { lhs, rhs, .. } => {
                self.collect_expr_uses(consumer, lhs, 0, None, exact_required);
                self.collect_expr_uses(consumer, rhs, 1, None, exact_required);
            }
            Stmt::Load { indices, .. } => {
                for (i, idx) in indices.iter().enumerate() {
                    self.collect_expr_uses(consumer, idx, i as u16, None, exact_required);
                }
            }
            Stmt::Store {
                tensor,
                indices,
                value,
                ..
            } => {
                let dst_repr = self.tensors[tensor.0 as usize].view.repr;
                let dst_is_narrow = registry::representation_info(dst_repr).decoded != DType::F32
                    || !matches!(
                        registry::representation_info(dst_repr).kind,
                        RepresentationKind::Dense(DType::F32)
                    );
                let round_hint = if dst_is_narrow { Some(dst_repr) } else { None };
                self.collect_expr_uses(consumer, value, 0, round_hint, exact_required);
                for (i, idx) in indices.iter().enumerate() {
                    self.collect_expr_uses(consumer, idx, (i + 1) as u16, None, exact_required);
                }
            }
            Stmt::Repack {
                src_batch_indices,
                src_byte_offset,
                dst_batch_indices,
                row_unit,
                k_unit,
                ..
            } => {
                let mut slot = 0u16;
                for idx in src_batch_indices {
                    self.collect_expr_uses(consumer, idx, slot, None, exact_required);
                    slot += 1;
                }
                if let Some(off) = src_byte_offset {
                    self.collect_expr_uses(consumer, off, slot, None, exact_required);
                    slot += 1;
                }
                for idx in dst_batch_indices {
                    self.collect_expr_uses(consumer, idx, slot, None, exact_required);
                    slot += 1;
                }
                if let Some(ru) = row_unit {
                    self.collect_expr_uses(consumer, ru, slot, None, exact_required);
                    slot += 1;
                }
                self.collect_expr_uses(consumer, k_unit, slot, None, exact_required);
            }
            Stmt::Atomic { indices, args, .. } => {
                let mut slot = 0u16;
                for idx in indices {
                    self.collect_expr_uses(consumer, idx, slot, None, exact_required);
                    slot += 1;
                }
                for arg in args {
                    self.collect_expr_uses(consumer, arg, slot, None, exact_required);
                    slot += 1;
                }
            }
            Stmt::If { cond, .. } => {
                self.collect_expr_uses(consumer, cond, 0, None, exact_required);
            }
            Stmt::For { carries, .. } => {
                for (i, (_, _, init, next)) in carries.iter().enumerate() {
                    self.collect_expr_uses(consumer, init, (i * 2) as u16, None, exact_required);
                    self.collect_expr_uses(consumer, next, (i * 2 + 1) as u16, None, exact_required);
                }
            }
            Stmt::While { cond, carries, .. } => {
                self.collect_expr_uses(consumer, cond, 0, None, exact_required);
                for (i, (_, _, init, next)) in carries.iter().enumerate() {
                    self.collect_expr_uses(consumer, init, (i * 2 + 1) as u16, None, exact_required);
                    self.collect_expr_uses(consumer, next, (i * 2 + 2) as u16, None, exact_required);
                }
            }
            Stmt::Check { cond, .. } => {
                self.collect_expr_uses(consumer, cond, 0, None, exact_required);
            }
            Stmt::Return { value } => {
                self.collect_region_value_uses(consumer, value, 0, exact_required);
            }
        }
    }

    fn collect_region_value_uses(
        &mut self,
        consumer: StmtId,
        rv: &RegionValue,
        base_idx: u16,
        exact_required: bool,
    ) -> u16 {
        match rv {
            RegionValue::Scalar(e, _) => {
                self.collect_expr_uses(consumer, e, base_idx, None, exact_required);
                base_idx + 1
            }
            RegionValue::Tensor(_) => base_idx + 1,
            RegionValue::Tuple(items) => {
                let mut idx = base_idx;
                for item in items {
                    idx = self.collect_region_value_uses(consumer, item, idx, exact_required);
                }
                idx
            }
        }
    }

    fn collect_expr_uses(
        &mut self,
        consumer: StmtId,
        expr: &PureExpr,
        operand_idx: u16,
        enclosing_round: Option<RepresentationId>,
        exact_required: bool,
    ) {
        match expr {
            PureExpr::Val(val) => {
                let rounded_repr = enclosing_round.or_else(|| self.val_repr.get(val).copied());
                self.use_edges.push(UseEdge {
                    consumer,
                    operand_idx,
                    val: *val,
                    rounded_repr,
                    exact_required,
                });
            }
            PureExpr::RoundTo { arg, repr, .. } => {
                self.collect_expr_uses(consumer, arg, operand_idx, Some(*repr), exact_required);
            }
            PureExpr::Unary { arg, .. }
            | PureExpr::Cast { arg, .. }
            | PureExpr::Bitcast { arg, .. } => {
                self.collect_expr_uses(consumer, arg, operand_idx, enclosing_round, exact_required);
            }
            PureExpr::Binary { lhs, rhs, .. } => {
                self.collect_expr_uses(consumer, lhs, operand_idx, enclosing_round, exact_required);
                self.collect_expr_uses(
                    consumer,
                    rhs,
                    operand_idx.saturating_add(1),
                    enclosing_round,
                    exact_required,
                );
            }
            PureExpr::Fma { a, b, c, .. } => {
                self.collect_expr_uses(consumer, a, operand_idx, enclosing_round, exact_required);
                self.collect_expr_uses(
                    consumer,
                    b,
                    operand_idx.saturating_add(1),
                    enclosing_round,
                    exact_required,
                );
                self.collect_expr_uses(
                    consumer,
                    c,
                    operand_idx.saturating_add(2),
                    enclosing_round,
                    exact_required,
                );
            }
            PureExpr::Math { args, .. } => {
                for (i, arg) in args.iter().enumerate() {
                    self.collect_expr_uses(
                        consumer,
                        arg,
                        operand_idx.saturating_add(i as u16),
                        enclosing_round,
                        exact_required,
                    );
                }
            }
            PureExpr::Select {
                cond,
                then_val,
                else_val,
                ..
            } => {
                self.collect_expr_uses(consumer, cond, operand_idx, None, exact_required);
                self.collect_expr_uses(
                    consumer,
                    then_val,
                    operand_idx.saturating_add(1),
                    enclosing_round,
                    exact_required,
                );
                self.collect_expr_uses(
                    consumer,
                    else_val,
                    operand_idx.saturating_add(2),
                    enclosing_round,
                    exact_required,
                );
            }
            PureExpr::Const(_) | PureExpr::Axis(_) | PureExpr::Extent { .. } => {}
        }
    }

    // ========================================================================
    // Region & Node Lowering
    // ========================================================================

    fn lower_region(
        &mut self,
        func: &SemanticFunction,
        region_id: RegionId,
        env: &mut FrameEnv,
        remaining_uses: &mut HashMap<SemanticValueId, usize>,
        scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
    ) -> Result<(), LiftError> {
        for (_node_id, node) in func.nodes(region_id) {
            self.lower_node(func, node.view(), env, remaining_uses, scope, out)?;
        }
        Ok(())
    }

    fn lower_node(
        &mut self,
        func: &SemanticFunction,
        view: SemanticNodeView<'_>,
        env: &mut FrameEnv,
        remaining_uses: &mut HashMap<SemanticValueId, usize>,
        scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
    ) -> Result<(), LiftError> {
        decrement_node_uses(&view, remaining_uses);
        match view {
            SemanticNodeView::Primitive {
                primitive,
                inputs,
                output,
            } => {
                self.lower_primitive(func, primitive, inputs, output, env, scope, out)?;
            }
            SemanticNodeView::Elementwise {
                primitive,
                inputs,
                output,
            } => {
                self.lower_elementwise(func, primitive, inputs, output, env, scope, out);
            }
            SemanticNodeView::Reduce {
                op,
                axis,
                unordered,
                input,
                output,
            } => {
                self.lower_reduce(func, op, axis, unordered, input, output, env, scope, out);
            }
            SemanticNodeView::Call {
                family,
                inputs,
                outputs,
            } => {
                let callee = self
                    .program
                    .function(self.program.family(family).reference().function());
                // Materialize any live lazy tensors in caller `env` whose base
                // tensors may be mutated inside `callee`.
                let mut mutated_tids = HashSet::new();
                self.collect_mutated_tids_in_call(callee, inputs, env, &mut mutated_tids);
                if !mutated_tids.is_empty() {
                    self.flush_lazies_referencing(&mutated_tids, env, remaining_uses, scope, out);
                }
                let mut callee_env = FrameEnv::default();
                for (param, &arg_id) in callee.parameters().iter().zip(inputs) {
                    let val = env.get_value(arg_id).unwrap_or_else(|| {
                        panic!(
                            "lift invariant violation: missing Call argument binding for SemanticValueId({arg_id:?}) (type {:?})",
                            func.value(arg_id).ty
                        )
                    });
                    callee_env.bind_value(param.value, val);
                }
                let mut callee_uses = count_value_uses(callee);
                self.lower_region(callee, callee.root(), &mut callee_env, &mut callee_uses, scope, out)?;
                for (&out_id, &res_id) in outputs.iter().zip(callee.results()) {
                    let val = callee_env.get_value(res_id).unwrap_or_else(|| {
                        panic!(
                            "lift invariant violation: missing Call result binding for SemanticValueId({res_id:?}) (type {:?})",
                            callee.value(res_id).ty
                        )
                    });
                    env.bind_value(out_id, val);
                }
            }
            SemanticNodeView::Alloc { extents, output } => {
                let SemanticType::Tensor(ts) = &func.value(output).ty else {
                    panic!("checked Alloc output is not a tensor");
                };
                let sym_extents: Vec<SymExpr> = if !extents.is_empty() {
                    extents.iter().map(|&e| self.sym_of(func, e, env).simplify()).collect()
                } else {
                    ts.axes.iter().map(|&n| self.lower_nat(n, env).simplify()).collect()
                };
                let tid = self.alloc_scratch_tensor(ts.representation, sym_extents.clone(), scope);
                env.tensors.insert(
                    output,
                    TensorValue::Materialized(TensorBinding::identity(tid, sym_extents)),
                );
            }
            SemanticNodeView::Fill { value, like, output } => {
                let SemanticType::Tensor(ts) = &func.value(output).ty else {
                    panic!("checked Fill output is not a tensor");
                };
                let extents = env
                    .tensors
                    .get(&like)
                    .map(|v| v.extents(&self.lazy_arena).to_vec())
                    .unwrap_or_else(|| ts.axes.iter().map(|&n| self.lower_nat(n, env)).collect());
                let tid = self.alloc_scratch_tensor(ts.representation, extents.clone(), scope);
                let dtype = registry::representation_info(ts.representation).decoded;
                let fill_const = fill_constant_scalar(value, dtype);
                let dst_binding = TensorBinding::identity(tid, extents.clone());
                self.emit_parallel_fill(&dst_binding, PureExpr::Const(fill_const), scope, out);
                env.tensors.insert(output, TensorValue::Materialized(dst_binding));
            }
            SemanticNodeView::Copy { input, output } => {
                let SemanticType::Tensor(ts) = &func.value(output).ty else {
                    panic!("checked Copy output is not a tensor");
                };
                let src = env
                    .tensors
                    .get(&input)
                    .expect("checked Copy input must be a tensor")
                    .clone();
                let extents = src.extents(&self.lazy_arena).to_vec();
                let tid = self.alloc_scratch_tensor(ts.representation, extents.clone(), scope);
                let dst = TensorBinding::identity(tid, extents);
                match &src {
                    TensorValue::Materialized(tb) => {
                        self.emit_parallel_copy(tb, &dst, None, scope, out);
                    }
                    TensorValue::Lazy(_) => {
                        let dst_repr = self.tensors[dst.base.0 as usize].view.repr;
                        let src_repr = src.repr(&self.tensors, &self.lazy_arena);
                        let round = if dst_repr != src_repr { Some(dst_repr) } else { None };
                        self.emit_parallel_store_lazy(&src, &dst, round, scope, out);
                    }
                }
                env.tensors.insert(output, TensorValue::Materialized(dst));
            }
            SemanticNodeView::RepresentationConvert {
                conversion,
                input,
                lead,
                output,
            } => {
                let SemanticType::Tensor(ts) = &func.value(output).ty else {
                    panic!("checked RepresentationConvert output is not a tensor");
                };
                let src_byte_offset = lead.map(|id| {
                    env.scalars
                        .get(&id)
                        .map(|(p, _)| p.clone())
                        .unwrap_or_else(|| {
                            panic!(
                                "lift invariant violation: missing scalar binding for repack lead {id:?}"
                            )
                        })
                });
                let src_val = env
                    .tensors
                    .get(&input)
                    .expect("checked RepresentationConvert input must be a tensor")
                    .clone();
                let src = self.materialize_tensor_value(&src_val, scope, out);
                let extents = src.extents.clone();
                let tid = self.alloc_scratch_tensor(ts.representation, extents.clone(), scope);
                let dst = TensorBinding::identity(tid, extents.clone());
                let geom = crate::repack_unit_geometry(conversion);

                let rank = extents.len();
                let mut loop_axes = Vec::with_capacity(rank);
                let mut loop_extents = Vec::with_capacity(rank);
                let mut batch_indices = Vec::new();

                if rank >= 2 {
                    for ext in &extents[..rank - 2] {
                        let ax = self.fresh_axis();
                        loop_axes.push(ax);
                        loop_extents.push(ext.clone());
                        batch_indices.push(PureExpr::Axis(ax));
                    }
                }

                let row_unit = if rank >= 2 {
                    let n_ext = extents[rank - 2].clone();
                    let row_extent = if geom.tile_rows == 1 {
                        n_ext
                    } else {
                        let tiles = SymExpr::CeilDiv(
                            Box::new(n_ext),
                            Box::new(SymExpr::Const(geom.tile_rows as i64)),
                        );
                        if geom.rows_per_unit == 1 {
                            SymExpr::Mul(
                                Box::new(tiles),
                                Box::new(SymExpr::Const(geom.tile_rows as i64)),
                            )
                        } else {
                            tiles
                        }
                    };
                    let ax = self.fresh_axis();
                    loop_axes.push(ax);
                    loop_extents.push(row_extent);
                    Some(PureExpr::Axis(ax))
                } else {
                    None
                };

                let k_ext = extents[rank - 1].clone();
                let row_packets = SymExpr::CeilDiv(
                    Box::new(k_ext),
                    Box::new(SymExpr::Const(geom.group as i64)),
                );
                let k_extent = if geom.k_unit_packets == 1 {
                    row_packets
                } else {
                    SymExpr::CeilDiv(
                        Box::new(row_packets),
                        Box::new(SymExpr::Const(geom.k_unit_packets as i64)),
                    )
                };
                let k_ax = self.fresh_axis();
                loop_axes.push(k_ax);
                loop_extents.push(k_extent);

                let inner_scope = self.fresh_scope();
                let mut inner_stmts = Vec::new();
                let src_batch_indices = if rank >= 2 {
                    let mut logical = batch_indices.clone();
                    logical.push(PureExpr::Const(ReferenceScalar::I32(0)));
                    logical.push(PureExpr::Const(ReferenceScalar::I32(0)));
                    let (_, mapped) = self.resolve_indices(&src, &logical, inner_scope, &mut inner_stmts);
                    mapped[..mapped.len().saturating_sub(2)].to_vec()
                } else {
                    Vec::new()
                };
                self.emit(
                    Stmt::Repack {
                        scope: inner_scope,
                        op: crate::RepackOp::Convert(conversion),
                        src: src.base,
                        dst: tid,
                        src_batch_indices,
                        src_byte_offset,
                        dst_batch_indices: batch_indices,
                        row_unit,
                        k_unit: PureExpr::Axis(k_ax),
                    },
                    &mut inner_stmts,
                );
                self.wrap_parallel_loops(
                    &loop_axes,
                    &loop_extents,
                    inner_scope,
                    inner_stmts,
                    scope,
                    out,
                );
                env.tensors.insert(output, TensorValue::Materialized(dst));
            }
            SemanticNodeView::View {
                base,
                extents,
                transform,
                output,
            } => {
                let base_val = env
                    .tensors
                    .get(&base)
                    .expect("checked View base must be a tensor")
                    .clone();
                let SemanticType::Tensor(ts) = &func.value(output).ty else {
                    panic!("checked View output is not a tensor");
                };
                let new_extents: Vec<SymExpr> = if !ts.axes.is_empty()
                    && (extents.is_empty() || ts.axes.len() == extents.len())
                {
                    ts.axes
                        .iter()
                        .map(|&n| self.lower_nat(n, env).simplify())
                        .collect()
                } else {
                    extents
                        .iter()
                        .map(|&e| self.sym_of(func, e, env).simplify())
                        .collect()
                };
                let bound_val = match transform {
                    ViewTransform::Identity => match base_val {
                        TensorValue::Materialized(base_binding) => {
                            TensorValue::Materialized(TensorBinding {
                                base: base_binding.base,
                                extents: new_extents,
                                transforms: base_binding.transforms,
                            })
                        }
                        TensorValue::Lazy(id) => {
                            let node = self.lazy_arena[id.0 as usize].clone();
                            if node.extents == new_extents {
                                TensorValue::Lazy(id)
                            } else {
                                let new_id = self.alloc_lazy_node(
                                    node.repr,
                                    node.dtype,
                                    new_extents,
                                    node.kind,
                                );
                                TensorValue::Lazy(new_id)
                            }
                        }
                    },
                    ViewTransform::Plane { .. } => {
                        let mat = self.materialize_tensor_value(&base_val, scope, out);
                        TensorValue::Materialized(TensorBinding {
                            base: mat.base,
                            extents: new_extents,
                            transforms: mat.transforms,
                        })
                    }
                    ViewTransform::Slice { axes } => {
                        let bound_axes = axes
                            .iter()
                            .map(|ax| match ax {
                                SliceAxis::Point { value, .. } => BoundSliceAxis::Point(
                                    self.lower_scalar_ref(func, value, env, scope, out),
                                ),
                                SliceAxis::Range { start, .. } => BoundSliceAxis::Range {
                                    start: start.as_ref().map(|s| {
                                        self.lower_scalar_ref(func, s, env, scope, out)
                                    }),
                                },
                                SliceAxis::Full => BoundSliceAxis::Full,
                            })
                            .collect();
                        let t = BoundViewTransform::Slice { axes: bound_axes };
                        match base_val {
                            TensorValue::Materialized(b) => {
                                TensorValue::Materialized(b.with_transform(t, new_extents))
                            }
                            TensorValue::Lazy(id) => {
                                let (repr, dtype) = {
                                    let lt = &self.lazy_arena[id.0 as usize];
                                    (lt.repr, lt.dtype)
                                };
                                let new_id = self.alloc_lazy_node(
                                    repr,
                                    dtype,
                                    new_extents,
                                    LazyTensorKind::View {
                                        inner: id,
                                        transform: t,
                                    },
                                );
                                TensorValue::Lazy(new_id)
                            }
                        }
                    }
                    ViewTransform::Transpose { permutation } => {
                        let perm = permutation.iter().map(|&p| p as usize).collect();
                        let t = BoundViewTransform::Transpose { permutation: perm };
                        match base_val {
                            TensorValue::Materialized(b) => {
                                TensorValue::Materialized(b.with_transform(t, new_extents))
                            }
                            TensorValue::Lazy(id) => {
                                let (repr, dtype) = {
                                    let lt = &self.lazy_arena[id.0 as usize];
                                    (lt.repr, lt.dtype)
                                };
                                let new_id = self.alloc_lazy_node(
                                    repr,
                                    dtype,
                                    new_extents,
                                    LazyTensorKind::View {
                                        inner: id,
                                        transform: t,
                                    },
                                );
                                TensorValue::Lazy(new_id)
                            }
                        }
                    }
                    ViewTransform::Reshape { .. } => {
                        let inner_extents = base_val.extents(&self.lazy_arena).to_vec();
                        let t = BoundViewTransform::Reshape {
                            view_extents: new_extents.clone(),
                            inner_extents,
                        };
                        match base_val {
                            TensorValue::Materialized(b) => {
                                TensorValue::Materialized(b.with_transform(t, new_extents))
                            }
                            TensorValue::Lazy(id) => {
                                let (repr, dtype) = {
                                    let lt = &self.lazy_arena[id.0 as usize];
                                    (lt.repr, lt.dtype)
                                };
                                let new_id = self.alloc_lazy_node(
                                    repr,
                                    dtype,
                                    new_extents,
                                    LazyTensorKind::View {
                                        inner: id,
                                        transform: t,
                                    },
                                );
                                TensorValue::Lazy(new_id)
                            }
                        }
                    }
                };
                env.tensors.insert(output, bound_val);
            }
            SemanticNodeView::ElementRead {
                place,
                indices,
                output,
            } => {
                let tv = env
                    .tensors
                    .get(&place)
                    .expect("checked ElementRead place must be a tensor")
                    .clone();
                let logical_indices: Vec<PureExpr> = indices
                    .iter()
                    .map(|&i| self.scalar_of(func, i, env).0)
                    .collect();
                let out_dtype = scalar_dtype_of(&func.value(output).ty);
                match tv {
                    TensorValue::Materialized(binding) => {
                        let (base_tid, phys_indices) =
                            self.resolve_indices(&binding, &logical_indices, scope, out);
                        let base_view = &self.tensors[base_tid.0 as usize].view;
                        let base_repr = base_view.repr;
                        let base_dtype = base_view.decoded_dtype;
                        let dst = self.fresh_val();
                        if !matches!(
                            registry::representation_info(base_repr).kind,
                            RepresentationKind::Dense(DType::F32)
                        ) {
                            self.val_repr.insert(dst, base_repr);
                        }
                        self.emit(
                            Stmt::Load {
                                scope,
                                dst,
                                tensor: base_tid,
                                indices: phys_indices,
                                dtype: base_dtype,
                                component: None,
                            },
                            out,
                        );
                        let expr = if out_dtype != base_dtype {
                            PureExpr::Cast {
                                arg: Box::new(PureExpr::Val(dst)),
                                from: base_dtype,
                                to: out_dtype,
                            }
                        } else {
                            PureExpr::Val(dst)
                        };
                        env.bind_value(output, LiftedValue::Scalar(expr, out_dtype, Some(SymExpr::Param(dst))));
                    }
                    TensorValue::Lazy(_) => {
                        let mut memo = LazyEvalMemo::default();
                        let (val_expr, val_dtype) =
                            self.eval_tensor_elem(&tv, &logical_indices, scope, out, &mut memo);
                        let expr = if out_dtype != val_dtype {
                            PureExpr::Cast {
                                arg: Box::new(val_expr),
                                from: val_dtype,
                                to: out_dtype,
                            }
                        } else {
                            val_expr
                        };
                        let bound = self.emit_let_if_nontrivial(expr, out_dtype, out);
                        let sym = match &bound {
                            PureExpr::Val(v) => Some(SymExpr::Param(*v)),
                            _ => None,
                        };
                        env.bind_value(output, LiftedValue::Scalar(bound, out_dtype, sym));
                    }
                }
            }
            SemanticNodeView::ElementWrite {
                place,
                indices,
                value,
                output,
            } => {
                let binding = env
                    .tensors
                    .get(&place)
                    .and_then(|v| v.as_materialized())
                    .expect("checked ElementWrite place must be a materialized tensor")
                    .clone();
                let mut mutated = HashSet::new();
                mutated.insert(binding.base);
                self.flush_lazies_referencing(&mutated, env, remaining_uses, scope, out);
                let logical_indices: Vec<PureExpr> = indices
                    .iter()
                    .map(|&i| self.scalar_of(func, i, env).0)
                    .collect();
                let (val_expr, val_dtype) = self.scalar_of(func, value, env);
                let (base_tid, phys_indices) =
                    self.resolve_indices(&binding, &logical_indices, scope, out);
                let base_repr = self.tensors[base_tid.0 as usize].view.repr;
                let base_dtype = self.tensors[base_tid.0 as usize].view.decoded_dtype;
                let store_val = if base_dtype != val_dtype {
                    PureExpr::RoundTo {
                        arg: Box::new(val_expr),
                        repr: base_repr,
                        dtype: base_dtype,
                    }
                } else {
                    val_expr
                };
                self.emit(
                    Stmt::Store {
                        scope,
                        tensor: base_tid,
                        indices: phys_indices,
                        value: store_val,
                    },
                    out,
                );
                env.tensors.insert(output, TensorValue::Materialized(binding));
            }
            SemanticNodeView::Store {
                destination,
                value,
                output,
            } => {
                let dst = env
                    .tensors
                    .get(&destination)
                    .and_then(|v| v.as_materialized())
                    .expect("checked Store destination must be a materialized tensor")
                    .clone();
                let mut mutated = HashSet::new();
                mutated.insert(dst.base);
                if let Some(src_val) = env.tensors.get(&value).cloned() {
                    match src_val {
                        TensorValue::Lazy(_) => {
                            let dst_repr = self.tensors[dst.base.0 as usize].view.repr;
                            let src_repr = src_val.repr(&self.tensors, &self.lazy_arena);
                            let round = if dst_repr != src_repr { Some(dst_repr) } else { None };
                            if src_val.is_same_index_self_read(&dst, &self.lazy_arena) {
                                // Flush any live lazies referencing `dst.base` (including `value`
                                // itself if `value` still has remaining uses after this `Store`).
                                self.flush_lazies_referencing(
                                    &mutated,
                                    env,
                                    remaining_uses,
                                    scope,
                                    out,
                                );
                                // If `value` was materialized by the flush (because it has later
                                // uses), copy from the materialized tensor; otherwise deforest
                                // directly into `dst` with zero scratch!
                                if let Some(TensorValue::Materialized(src_tb)) = env.tensors.get(&value).cloned() {
                                    self.emit_parallel_copy(&src_tb, &dst, round, scope, out);
                                } else {
                                    self.emit_parallel_store_lazy(&src_val, &dst, round, scope, out);
                                }
                            } else {
                                // Cross-index alias with `dst.base`: materialize `src_val` first.
                                let src_tb = self.materialize_tensor_value(&src_val, scope, out);
                                env.tensors.insert(value, TensorValue::Materialized(src_tb.clone()));
                                self.flush_lazies_referencing(
                                    &mutated,
                                    env,
                                    remaining_uses,
                                    scope,
                                    out,
                                );
                                self.emit_parallel_copy(&src_tb, &dst, round, scope, out);
                            }
                        }
                        TensorValue::Materialized(src) => {
                            self.flush_lazies_referencing(
                                &mutated,
                                env,
                                remaining_uses,
                                scope,
                                out,
                            );
                            // If `value` was just produced by `RepresentationConvert` into a fresh
                            // scratch tensor and stored straight into `destination` (e.g.
                            // `destination[to, :, :] = repack[U = U](source[from, :, :])`), fuse
                            // the destination base and mapped batch indices directly into
                            // `Stmt::Repack` instead of emitting an element-wise copy of packed
                            // quantized bytes.
                            let fused_repack = if src.transforms.is_empty()
                                && self.tensors[src.base.0 as usize].role == TensorRole::Scratch
                            {
                                let existing_batch = out
                                    .last()
                                    .and_then(|(_, s)| find_repack_dst_batch(s, src.base));
                                if let Some(repack_batch) = existing_batch {
                                    let rank = dst.extents.len();
                                    let new_dst_batch = if rank >= 2 {
                                        let mut logical = repack_batch;
                                        logical.push(PureExpr::Const(ReferenceScalar::I32(0)));
                                        logical.push(PureExpr::Const(ReferenceScalar::I32(0)));
                                        let mut pre_stmts = Vec::new();
                                        let (_, mapped) =
                                            self.resolve_indices(&dst, &logical, scope, &mut pre_stmts);
                                        if !pre_stmts.is_empty() {
                                            let last = out.pop().unwrap();
                                            out.extend(pre_stmts);
                                            out.push(last);
                                        }
                                        mapped[..mapped.len().saturating_sub(2)].to_vec()
                                    } else {
                                        Vec::new()
                                    };
                                    out.last_mut().is_some_and(|(_, s)| {
                                        rewrite_repack_dst(s, src.base, dst.base, &new_dst_batch)
                                    })
                                } else {
                                    false
                                }
                            } else {
                                false
                            };
                            if !fused_repack {
                                let dst_repr = self.tensors[dst.base.0 as usize].view.repr;
                                let src_repr = self.tensors[src.base.0 as usize].view.repr;
                                let round = if dst_repr != src_repr { Some(dst_repr) } else { None };
                                self.emit_parallel_copy(&src, &dst, round, scope, out);
                            }
                        }
                    }
                } else {
                    self.flush_lazies_referencing(&mutated, env, remaining_uses, scope, out);
                    let (val_expr, val_dtype) = self.scalar_of(func, value, env);
                    let dst_repr = self.tensors[dst.base.0 as usize].view.repr;
                    let dst_dtype = self.tensors[dst.base.0 as usize].view.decoded_dtype;
                    let fill_val = if dst_dtype != val_dtype {
                        PureExpr::RoundTo {
                            arg: Box::new(val_expr),
                            repr: dst_repr,
                            dtype: dst_dtype,
                        }
                    } else {
                        val_expr
                    };
                    self.emit_parallel_fill(&dst, fill_val, scope, out);
                }
                // Output is the underlying base tensor of the destination view.
                let out_binding = match &func.value(destination).ty {
                    SemanticType::Tensor(ts) => match ts.storage {
                        seismic_lang::entry::TensorStorage::View { base, .. } => env
                            .tensors
                            .get(&base)
                            .cloned()
                            .unwrap_or(TensorValue::Materialized(dst)),
                        _ => TensorValue::Materialized(dst),
                    },
                    _ => TensorValue::Materialized(dst),
                };
                env.tensors.insert(output, out_binding);
            }
            SemanticNodeView::Atomic {
                op,
                place,
                arguments,
                output,
            } => {
                self.lower_atomic(func, op, place, arguments, output, env, remaining_uses, scope, out);
            }
            SemanticNodeView::If {
                condition,
                captures,
                outputs,
                then,
                otherwise,
            } => {
                self.lower_if(
                    func,
                    condition,
                    captures,
                    outputs,
                    then,
                    otherwise,
                    env,
                    remaining_uses,
                    scope,
                    out,
                )?;
            }
            SemanticNodeView::Loop {
                kind,
                start,
                end,
                captures,
                outputs,
                body,
                carries,
            } => {
                self.lower_loop(
                    func,
                    kind,
                    start,
                    end,
                    captures,
                    outputs,
                    body,
                    carries,
                    env,
                    remaining_uses,
                    scope,
                    out,
                )?;
            }
            SemanticNodeView::Check { condition, reason } => {
                let (cond, _) = self.scalar_of(func, condition, env);
                let code = match reason {
                    CheckReason::IndexBound => 1,
                    CheckReason::RangeOrder => 2,
                    CheckReason::Custom(_) => 3,
                };
                self.emit(Stmt::Check { cond, code }, out);
            }
            SemanticNodeView::TuplePack { inputs, output } => {
                let items = inputs
                    .iter()
                    .map(|&id| {
                        env.get_value(id).unwrap_or_else(|| {
                            panic!(
                                "lift invariant violation: missing TuplePack element binding for SemanticValueId({id:?}) (type {:?})",
                                func.value(id).ty
                            )
                        })
                    })
                    .collect();
                env.tuples.insert(output, items);
            }
            SemanticNodeView::TupleGet {
                tuple,
                index,
                output,
            } => {
                let item = env
                    .tuples
                    .get(&tuple)
                    .expect("checked TupleGet input must be a tuple")
                    [index as usize]
                    .clone();
                env.bind_value(output, item);
            }
            SemanticNodeView::Extent {
                tensor,
                axis,
                output,
            } => {
                let tv = env
                    .tensors
                    .get(&tensor)
                    .expect("checked Extent input must be a tensor");
                let dtype = scalar_dtype_of(&func.value(output).ty);
                let (sym_ext, pure_ext, pure_dtype) = match tv {
                    TensorValue::Materialized(binding) => {
                        let sym_ext = binding
                            .extents
                            .get(axis as usize)
                            .cloned()
                            .unwrap_or(SymExpr::Extent {
                                tensor: binding.base,
                                axis: axis as usize,
                            });
                        let (pure_ext, pure_dtype) = if binding.transforms.is_empty()
                            && !matches!(sym_ext, SymExpr::Const(_))
                        {
                            (
                                PureExpr::Extent {
                                    tensor: binding.base,
                                    axis: axis as usize,
                                },
                                DType::I32,
                            )
                        } else {
                            let (p, dt) = self.sym_to_pure(&sym_ext, scope, out);
                            self.record_nonneg_pure(&p);
                            (p, dt)
                        };
                        (sym_ext, pure_ext, pure_dtype)
                    }
                    TensorValue::Lazy(id) => {
                        let sym_ext = self.lazy_arena[id.0 as usize].extents[axis as usize].clone();
                        let (pure_ext, pure_dtype) = self.sym_to_pure(&sym_ext, scope, out);
                        self.record_nonneg_pure(&pure_ext);
                        (sym_ext, pure_ext, pure_dtype)
                    }
                };
                let expr = if dtype == pure_dtype {
                    pure_ext
                } else if pure_dtype == DType::U64 && dtype == DType::I32 {
                    narrow_sym_pure_to_i32_checked(Some(&sym_ext), pure_ext, &self.val_dtypes)
                } else {
                    PureExpr::Cast {
                        arg: Box::new(pure_ext),
                        from: pure_dtype,
                        to: dtype,
                    }
                };
                env.bind_value(output, LiftedValue::Scalar(expr, dtype, Some(sym_ext)));
            }
            SemanticNodeView::Intrinsic { .. } => {
                unreachable!("backend intrinsic cannot appear in a portable reference body");
            }
        }
        Ok(())
    }

    // ========================================================================
    // Primitive Lowering
    // ========================================================================

    #[allow(clippy::too_many_arguments)]
    fn lower_primitive(
        &mut self,
        func: &SemanticFunction,
        primitive: &PrimitiveId,
        inputs: &[SemanticValueId],
        output: SemanticValueId,
        env: &mut FrameEnv,
        scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
    ) -> Result<(), LiftError> {
        let out_ty = &func.value(output).ty;
        match primitive {
            PrimitiveId::Constant(c) => {
                let sym = match *c {
                    ReferenceScalar::I32(v) => Some(SymExpr::Const(v as i64)),
                    ReferenceScalar::U32(v) => Some(SymExpr::Const(v as i64)),
                    ReferenceScalar::U64(v) => Some(SymExpr::Const(v as i64)),
                    _ => None,
                };
                env.bind_value(output, LiftedValue::Scalar(PureExpr::Const(*c), c.dtype(), sym));
            }
            PrimitiveId::Symbolic(int_expr) => {
                let dtype = scalar_dtype_of(out_ty);
                let sym = self.lower_int(*int_expr, env);
                let pure = self.lower_any_pure(AnyExpr::Int(*int_expr), env, scope, out);
                let expr = if dtype != DType::I32 {
                    PureExpr::Cast {
                        arg: Box::new(pure),
                        from: DType::I32,
                        to: dtype,
                    }
                } else {
                    pure
                };
                if matches!(out_ty, SemanticType::Index { .. }) {
                    self.record_nonneg_pure(&expr);
                }
                env.bind_value(output, LiftedValue::Scalar(expr, dtype, Some(sym)));
            }
            PrimitiveId::RangeMake => {
                let (sp, _) = self.scalar_of(func, inputs[0], env);
                let ss = self.sym_of(func, inputs[0], env);
                let (ep, _) = self.scalar_of(func, inputs[1], env);
                let es = self.sym_of(func, inputs[1], env);
                env.ranges.insert(output, ((sp, ss), (ep, es)));
            }
            PrimitiveId::RangeStart => {
                let ((sp, ss), _) = env
                    .ranges
                    .get(&inputs[0])
                    .expect("checked RangeStart input must be a range")
                    .clone();
                env.bind_value(output, LiftedValue::Scalar(sp, DType::I32, Some(ss)));
            }
            PrimitiveId::RangeEnd => {
                let (_, (ep, es)) = env
                    .ranges
                    .get(&inputs[0])
                    .expect("checked RangeEnd input must be a range")
                    .clone();
                env.bind_value(output, LiftedValue::Scalar(ep, DType::I32, Some(es)));
            }
            PrimitiveId::Unary(op) => {
                let (arg, _arg_dtype) = self.scalar_of(func, inputs[0], env);
                let dtype = scalar_dtype_of(out_ty);
                let expr = PureExpr::Unary {
                    op: *op,
                    arg: Box::new(arg),
                    dtype,
                };
                let sym = if *op == UnaryOp::Neg && dtype.is_int() {
                    self.try_sym_of(inputs[0], env).map(|s| {
                        SymExpr::Sub(Box::new(SymExpr::Const(0)), Box::new(s))
                    })
                } else {
                    None
                };
                let dst = self.emit_let_if_nontrivial(expr, dtype, out);
                env.bind_value(output, LiftedValue::Scalar(dst, dtype, sym));
            }
            PrimitiveId::Binary(op) => {
                let (lhs, ld) = self.scalar_of(func, inputs[0], env);
                let (rhs, rd) = self.scalar_of(func, inputs[1], env);
                let out_dtype = scalar_dtype_of(out_ty);
                let is_index = matches!(out_ty, SemanticType::Index { .. });
                let sym = self.try_binary_sym(*op, inputs[0], inputs[1], out_dtype, is_index, env);
                let expr = self.emit_scalar_binary(*op, lhs, ld, rhs, rd, out_dtype, out);
                if is_index {
                    self.record_nonneg_pure(&expr);
                }
                env.bind_value(output, LiftedValue::Scalar(expr, out_dtype, sym));
            }
            PrimitiveId::Cast(to) => {
                let (arg, from) = self.scalar_of(func, inputs[0], env);
                let expr = if from == *to {
                    arg
                } else if from == DType::F32 && matches!(to, DType::F16 | DType::BF16) {
                    PureExpr::RoundTo {
                        arg: Box::new(arg),
                        repr: registry::dense(*to),
                        dtype: *to,
                    }
                } else {
                    PureExpr::Cast {
                        arg: Box::new(arg),
                        from,
                        to: *to,
                    }
                };
                let sym = if to.is_int() {
                    env.syms.get(&inputs[0]).cloned()
                } else {
                    None
                };
                let bound = self.emit_let_if_nontrivial(expr, *to, out);
                env.bind_value(output, LiftedValue::Scalar(bound, *to, sym));
            }
            PrimitiveId::Bitcast(to) => {
                let (arg, _) = self.scalar_of(func, inputs[0], env);
                let expr = PureExpr::Bitcast {
                    arg: Box::new(arg),
                    to: *to,
                };
                let bound = self.emit_let_if_nontrivial(expr, *to, out);
                env.bind_value(output, LiftedValue::Scalar(bound, *to, None));
            }
            PrimitiveId::Math(op) => {
                let args: Vec<(PureExpr, DType)> = inputs
                    .iter()
                    .map(|&i| self.scalar_of(func, i, env))
                    .collect();
                let out_dtype = scalar_dtype_of(out_ty);
                let expr = self.build_math_expr(*op, &args, out_dtype);
                let bound = self.emit_let_if_nontrivial(expr, out_dtype, out);
                env.bind_value(output, LiftedValue::Scalar(bound, out_dtype, None));
            }
            PrimitiveId::Select => {
                let (cond, _) = self.scalar_of(func, inputs[0], env);
                if let (Some(t_then), Some(t_else)) =
                    (env.tensors.get(&inputs[1]).cloned(), env.tensors.get(&inputs[2]).cloned())
                {
                    // Tensor select: materialize any view transforms inside their respective arm
                    // via structured `Stmt::If` so guarded loads never speculate.
                    let mut arm_storages = self.tensor_value_storages(&t_then);
                    for s in self.tensor_value_storages(&t_else) {
                        if !arm_storages.contains(&s) {
                            arm_storages.push(s);
                        }
                    }
                    let then_has_view = matches!(&t_then, TensorValue::Materialized(tb) if !tb.transforms.is_empty());
                    let else_has_view = matches!(&t_else, TensorValue::Materialized(tb) if !tb.transforms.is_empty());
                    let then_scope = self.fresh_scope();
                    let else_scope = self.fresh_scope();
                    let then_domain = self.fresh_domain();
                    let else_domain = self.fresh_domain();
                    let mut then_stmts = Vec::new();
                    let mut else_stmts = Vec::new();
                    let then_tid = self.materialize_to_tid(&t_then, then_scope, &mut then_stmts);
                    let else_tid = self.materialize_to_tid(&t_else, else_scope, &mut else_stmts);
                    let (res_tid, extents, is_snapshot) = self.materialize_if_tensor_join(
                        then_tid,
                        else_tid,
                        scope,
                        then_scope,
                        &mut then_stmts,
                        else_scope,
                        &mut else_stmts,
                    );
                    self.record_domain(
                        then_domain,
                        WorkDomainKind::StraightLine,
                        stmts_have_side_effect(&then_stmts),
                    );
                    self.record_domain(
                        else_domain,
                        WorkDomainKind::StraightLine,
                        stmts_have_side_effect(&else_stmts),
                    );
                    self.emit(
                        Stmt::If {
                            cond,
                            then_block: Block {
                                scope: then_scope,
                                domain: then_domain,
                                params: vec![],
                                stmts: then_stmts,
                                yields: vec![],
                                local_scratches: Vec::new(),
                            },
                            else_block: Block {
                                scope: else_scope,
                                domain: else_domain,
                                params: vec![],
                                stmts: else_stmts,
                                yields: vec![],
                                local_scratches: Vec::new(),
                            },
                            joins: vec![],
                        },
                        out,
                    );
                    if is_snapshot || then_has_view || else_has_view {
                        let join_stmt_id = out.last().expect("emitted Stmt::If").0;
                        self.record_snapshot_join(join_stmt_id, res_tid, arm_storages, "select");
                    }
                    env.tensors.insert(
                        output,
                        TensorValue::Materialized(TensorBinding::identity(res_tid, extents)),
                    );
                } else {
                    let (t_expr, _) = self.scalar_of(func, inputs[1], env);
                    let (e_expr, _) = self.scalar_of(func, inputs[2], env);
                    let dtype = scalar_dtype_of(out_ty);
                    let expr = PureExpr::Select {
                        cond: Box::new(cond),
                        then_val: Box::new(t_expr),
                        else_val: Box::new(e_expr),
                        dtype,
                    };
                    let bound = self.emit_let_if_nontrivial(expr, dtype, out);
                    env.bind_value(output, LiftedValue::Scalar(bound, dtype, None));
                }
            }
            PrimitiveId::QuantizedComponentRead { component, .. } => {
                let tv = env
                    .tensors
                    .get(&inputs[0])
                    .expect("checked QuantizedComponentRead place must be a tensor")
                    .clone();
                let binding = self.materialize_tensor_value(&tv, scope, out);
                let logical_indices: Vec<PureExpr> = inputs[1..]
                    .iter()
                    .map(|&i| self.scalar_of(func, i, env).0)
                    .collect();
                let (base_tid, phys_indices) =
                    self.resolve_indices(&binding, &logical_indices, scope, out);
                let base_repr = self.tensors[base_tid.0 as usize].view.repr;
                let info = registry::representation_info(base_repr);
                let recipe = registry::decode_recipe(base_repr, info.decoded);
                if recipe.and_then(|r| r.component(*component)).is_none() {
                    return Err(LiftError::UnsupportedPrimitive {
                        entry_name: self.entry_name.clone(),
                        primitive: format!("QuantizedComponentRead({component:?})"),
                    });
                }
                let comp_dtype = component.dtype();
                let dst = self.fresh_val();
                self.emit(
                    Stmt::Load {
                        scope,
                        dst,
                        tensor: base_tid,
                        indices: phys_indices,
                        dtype: comp_dtype,
                        component: Some(*component),
                    },
                    out,
                );
                let out_dtype = scalar_dtype_of(out_ty);
                let expr = if out_dtype != comp_dtype {
                    PureExpr::Cast {
                        arg: Box::new(PureExpr::Val(dst)),
                        from: comp_dtype,
                        to: out_dtype,
                    }
                } else {
                    PureExpr::Val(dst)
                };
                env.bind_value(
                    output,
                    LiftedValue::Scalar(expr, out_dtype, Some(SymExpr::Param(dst))),
                );
            }
            other => {
                unreachable!("structural primitive {other:?} cannot survive semantic canonicalization");
            }
        }
        Ok(())
    }

    /// Emit `Stmt::Let` for compound expressions so every SSA value has a
    /// `StmtId` consumer site for `UseEdge` tracking.
    fn emit_let_if_nontrivial(
        &mut self,
        expr: PureExpr,
        dtype: DType,
        out: &mut Vec<(StmtId, Stmt)>,
    ) -> PureExpr {
        match &expr {
            PureExpr::Const(_) | PureExpr::Val(_) | PureExpr::Axis(_) | PureExpr::Extent { .. } => {
                expr
            }
            _ => {
                let dst = self.fresh_val();
                self.emit(Stmt::Let { dst, dtype, expr }, out);
                PureExpr::Val(dst)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_scalar_binary(
        &mut self,
        op: BinaryOp,
        lhs: PureExpr,
        ld: DType,
        rhs: PureExpr,
        rd: DType,
        out_dtype: DType,
        out: &mut Vec<(StmtId, Stmt)>,
    ) -> PureExpr {
        let promote_dtype = DType::promote(ld, rd)
            .or_else(|| out_dtype.is_numeric().then_some(out_dtype))
            .unwrap_or(ld);
        let lhs = if ld != promote_dtype {
            PureExpr::Cast {
                arg: Box::new(lhs),
                from: ld,
                to: promote_dtype,
            }
        } else {
            lhs
        };
        let rhs = if !matches!(op, BinaryOp::Shl | BinaryOp::Shr) && rd != promote_dtype {
            PureExpr::Cast {
                arg: Box::new(rhs),
                from: rd,
                to: promote_dtype,
            }
        } else {
            rhs
        };
        if let Some(pure_op) = PureBinaryOp::from_lang(op) {
            let expr = PureExpr::Binary {
                op: pure_op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
                dtype: out_dtype,
            };
            self.emit_let_if_nontrivial(expr, out_dtype, out)
        } else {
            // Div or Rem — ALWAYS a `Stmt::DivRem`, NEVER inside `PureExpr`!
            let dst = self.fresh_val();
            self.emit(
                Stmt::DivRem {
                    dst,
                    is_rem: matches!(op, BinaryOp::Rem),
                    lhs,
                    rhs,
                    dtype: out_dtype,
                },
                out,
            );
            PureExpr::Val(dst)
        }
    }

    fn build_math_expr(
        &self,
        op: MathOp,
        args: &[(PureExpr, DType)],
        out_dtype: DType,
    ) -> PureExpr {
        let promoted = args
            .iter()
            .skip(1)
            .fold(args[0].1, |acc, &(_, d)| DType::promote(acc, d).unwrap_or(acc));
        let cast_args: Vec<PureExpr> = args
            .iter()
            .map(|(e, d)| {
                if *d != promoted {
                    PureExpr::Cast {
                        arg: Box::new(e.clone()),
                        from: *d,
                        to: promoted,
                    }
                } else {
                    e.clone()
                }
            })
            .collect();
        match op {
            MathOp::Fma => PureExpr::Fma {
                a: Box::new(cast_args[0].clone()),
                b: Box::new(cast_args[1].clone()),
                c: Box::new(cast_args[2].clone()),
                dtype: out_dtype,
            },
            MathOp::Abs => PureExpr::Math { op: PureMathOp::Abs, args: cast_args, dtype: out_dtype },
            MathOp::Min => PureExpr::Math { op: PureMathOp::Min, args: cast_args, dtype: out_dtype },
            MathOp::Max => PureExpr::Math { op: PureMathOp::Max, args: cast_args, dtype: out_dtype },
            MathOp::Sqrt => PureExpr::Math { op: PureMathOp::Sqrt, args: cast_args, dtype: out_dtype },
            MathOp::Rsqrt => PureExpr::Math { op: PureMathOp::Rsqrt, args: cast_args, dtype: out_dtype },
            MathOp::Exp => PureExpr::Math { op: PureMathOp::Exp, args: cast_args, dtype: out_dtype },
            MathOp::Exp2 => PureExpr::Math { op: PureMathOp::Exp2, args: cast_args, dtype: out_dtype },
            MathOp::Log => PureExpr::Math { op: PureMathOp::Log, args: cast_args, dtype: out_dtype },
            MathOp::Sin => PureExpr::Math { op: PureMathOp::Sin, args: cast_args, dtype: out_dtype },
            MathOp::Cos => PureExpr::Math { op: PureMathOp::Cos, args: cast_args, dtype: out_dtype },
            MathOp::Rint => PureExpr::Math { op: PureMathOp::Rint, args: cast_args, dtype: out_dtype },
        }
    }

    // ========================================================================
    // Elementwise, Reduce, Fill, Copy Lowering
    // ========================================================================

    fn eval_elementwise_primitive(
        &mut self,
        primitive: &PrimitiveId,
        scalar_inputs: &[(PureExpr, DType)],
        out_dtype: DType,
        out: &mut Vec<(StmtId, Stmt)>,
    ) -> PureExpr {
        match primitive {
            PrimitiveId::Unary(op) => PureExpr::Unary {
                op: *op,
                arg: Box::new(scalar_inputs[0].0.clone()),
                dtype: out_dtype,
            },
            PrimitiveId::Binary(op) => self.emit_scalar_binary(
                *op,
                scalar_inputs[0].0.clone(),
                scalar_inputs[0].1,
                scalar_inputs[1].0.clone(),
                scalar_inputs[1].1,
                out_dtype,
                out,
            ),
            PrimitiveId::Math(op) => self.build_math_expr(*op, scalar_inputs, out_dtype),
            PrimitiveId::Cast(to) => {
                if scalar_inputs[0].1 == *to {
                    scalar_inputs[0].0.clone()
                } else {
                    PureExpr::Cast {
                        arg: Box::new(scalar_inputs[0].0.clone()),
                        from: scalar_inputs[0].1,
                        to: *to,
                    }
                }
            }
            PrimitiveId::Bitcast(to) => PureExpr::Bitcast {
                arg: Box::new(scalar_inputs[0].0.clone()),
                to: *to,
            },
            PrimitiveId::Select => PureExpr::Select {
                cond: Box::new(scalar_inputs[0].0.clone()),
                then_val: Box::new(scalar_inputs[1].0.clone()),
                else_val: Box::new(scalar_inputs[2].0.clone()),
                dtype: out_dtype,
            },
            other => panic!("unexpected elementwise primitive: {other:?}"),
        }
    }

    /// Evaluates any `TensorValue` (materialized view or pure lazy elementwise
    /// expression DAG) directly at `coords` as scalar SSA without allocating
    /// intermediate scratch tensors. `memo` deduplicates repeated references to
    /// the same `LazyExprId` (and repeated leaf `TensorBinding` loads) at the
    /// same coordinate tuple (e.g. `x * x`), while keeping distinct inlined
    /// calls `f(a)` and `f(b)` strictly separate by construction.
    fn eval_tensor_elem(
        &mut self,
        tv: &TensorValue,
        coords: &[PureExpr],
        scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
        memo: &mut LazyEvalMemo,
    ) -> (PureExpr, DType) {
        match tv {
            TensorValue::Materialized(tb) => {
                if let Some((_, cached)) = memo
                    .loads
                    .iter()
                    .find(|((b, c), _)| b == tb && c.as_slice() == coords)
                {
                    return cached.clone();
                }
                let (base_tid, phys_idx) = self.resolve_indices(tb, coords, scope, out);
                let in_dtype = self.tensors[base_tid.0 as usize].view.decoded_dtype;
                let dst = self.fresh_val();
                self.emit(
                    Stmt::Load {
                        scope,
                        dst,
                        tensor: base_tid,
                        indices: phys_idx,
                        dtype: in_dtype,
                        component: None,
                    },
                    out,
                );
                let result = (PureExpr::Val(dst), in_dtype);
                memo.loads
                    .push(((tb.clone(), coords.to_vec()), result.clone()));
                result
            }
            TensorValue::Lazy(id) => {
                let key = (*id, coords.to_vec());
                if let Some(cached) = memo.lazy.get(&key) {
                    return cached.clone();
                }
                let node = self.lazy_arena[id.0 as usize].clone();
                let result = match node.kind {
                    LazyTensorKind::Elementwise { primitive, inputs } => {
                        let mut scalar_inputs = Vec::with_capacity(inputs.len());
                        for op in inputs {
                            match op {
                                LazyOperand::Tensor(inner) => {
                                    let evaluated =
                                        self.eval_tensor_elem(&inner, coords, scope, out, memo);
                                    scalar_inputs.push(evaluated);
                                }
                                LazyOperand::Scalar(p, d) => {
                                    scalar_inputs.push((p, d));
                                }
                            }
                        }
                        let expr = self.eval_elementwise_primitive(
                            &primitive,
                            &scalar_inputs,
                            node.dtype,
                            out,
                        );
                        let bound = self.emit_let_if_nontrivial(expr, node.dtype, out);
                        (bound, node.dtype)
                    }
                    LazyTensorKind::View { inner, transform } => {
                        let inner_coords = self.apply_view_transform(&transform, coords, scope, out);
                        // Share the coordinate-keyed memo across the view transform so
                        // view/transpose DAG diamonds (e.g. `t = t + t.T`) stay linear.
                        self.eval_tensor_elem(
                            &TensorValue::Lazy(inner),
                            &inner_coords,
                            scope,
                            out,
                            memo,
                        )
                    }
                };
                memo.lazy.insert(key, result.clone());
                result
            }
        }
    }

    fn emit_parallel_store_lazy(
        &mut self,
        src: &TensorValue,
        dst: &TensorBinding,
        round_repr: Option<RepresentationId>,
        outer_scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
    ) {
        let axes: Vec<AxisId> = (0..dst.extents.len()).map(|_| self.fresh_axis()).collect();
        let axis_exprs: Vec<PureExpr> = axes.iter().map(|&a| PureExpr::Axis(a)).collect();
        let inner_scope = if axes.is_empty() {
            outer_scope
        } else {
            self.fresh_scope()
        };
        let mut inner_stmts = Vec::new();
        let mut memo = LazyEvalMemo::default();
        let (val_expr, src_dtype) =
            self.eval_tensor_elem(src, &axis_exprs, inner_scope, &mut inner_stmts, &mut memo);
        let dst_dtype = self.tensors[dst.base.0 as usize].view.decoded_dtype;
        let store_val = if let Some(repr) = round_repr {
            PureExpr::RoundTo {
                arg: Box::new(val_expr),
                repr,
                dtype: dst_dtype,
            }
        } else if dst_dtype != src_dtype {
            PureExpr::Cast {
                arg: Box::new(val_expr),
                from: src_dtype,
                to: dst_dtype,
            }
        } else {
            val_expr
        };
        let (dst_tid, dst_idx) =
            self.resolve_indices(dst, &axis_exprs, inner_scope, &mut inner_stmts);
        self.emit(
            Stmt::Store {
                scope: inner_scope,
                tensor: dst_tid,
                indices: dst_idx,
                value: store_val,
            },
            &mut inner_stmts,
        );
        self.wrap_parallel_loops(&axes, &dst.extents, inner_scope, inner_stmts, outer_scope, out);
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_elementwise(
        &mut self,
        func: &SemanticFunction,
        primitive: &PrimitiveId,
        inputs: &[SemanticValueId],
        output: SemanticValueId,
        env: &mut FrameEnv,
        outer_scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
    ) {
        let SemanticType::Tensor(ts) = &func.value(output).ty else {
            panic!("checked Elementwise output is not a tensor");
        };
        let extents: Vec<SymExpr> = ts.axes.iter().map(|&n| self.lower_nat(n, env)).collect();
        let repr_info = registry::representation_info(ts.representation);
        let out_dtype = repr_info.decoded;

        let lazy_inputs: Vec<LazyOperand> = inputs
            .iter()
            .map(|&in_id| {
                if let Some(tv) = env.tensors.get(&in_id).cloned() {
                    LazyOperand::Tensor(tv)
                } else {
                    let (p, d) = self.scalar_of(func, in_id, env);
                    LazyOperand::Scalar(p, d)
                }
            })
            .collect();

        let lazy_id = self.alloc_lazy_node(
            ts.representation,
            out_dtype,
            extents,
            LazyTensorKind::Elementwise {
                primitive: primitive.clone(),
                inputs: lazy_inputs,
            },
        );
        let lazy_val = TensorValue::Lazy(lazy_id);

        // Pure dense elementwise expressions stay lazy (zero scratch allocation)
        // and deforest directly into `Reduce`, `Store`, `ElementRead`, or
        // downstream elementwise ops. Non-dense representations materialize
        // immediately to preserve packed quantization semantics.
        if matches!(repr_info.kind, RepresentationKind::Dense(_)) {
            env.tensors.insert(output, lazy_val);
        } else {
            let mat = self.materialize_tensor_value(&lazy_val, outer_scope, out);
            env.tensors.insert(output, TensorValue::Materialized(mat));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_reduce(
        &mut self,
        func: &SemanticFunction,
        op: ReduceOp,
        axis: u32,
        unordered: bool,
        input: SemanticValueId,
        output: SemanticValueId,
        env: &mut FrameEnv,
        outer_scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
    ) {
        let src = env
            .tensors
            .get(&input)
            .expect("checked Reduce input must be a tensor")
            .clone();
        let red_axis_idx = axis as usize;
        let in_dtype = src.decoded_dtype(&self.tensors, &self.lazy_arena);
        let schema = reduce_schema(op, in_dtype);
        let src_extents = src.extents(&self.lazy_arena).to_vec();
        let red_extent = src_extents[red_axis_idx].clone();

        let is_tensor_out = matches!(func.value(output).ty, SemanticType::Tensor(_));
        let out_extents: Vec<SymExpr> = src_extents
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != red_axis_idx)
            .map(|(_, e)| e.clone())
            .collect();

        let out_tid = if is_tensor_out {
            let SemanticType::Tensor(ts) = &func.value(output).ty else {
                unreachable!()
            };
            Some(self.alloc_scratch_tensor(ts.representation, out_extents.clone(), outer_scope))
        } else {
            None
        };

        let outer_axes: Vec<AxisId> = (0..out_extents.len()).map(|_| self.fresh_axis()).collect();
        let outer_scope_inner = if outer_axes.is_empty() {
            outer_scope
        } else {
            self.fresh_scope()
        };
        let mut inner_stmts = Vec::new();

        // Helper to build input coordinates given outer axes + reduction coordinate
        let make_in_coords = |red_coord: PureExpr| -> Vec<PureExpr> {
            let mut coords = Vec::with_capacity(src_extents.len());
            let mut oi = 0;
            for dim in 0..src_extents.len() {
                if dim == red_axis_idx {
                    coords.push(red_coord.clone());
                } else {
                    coords.push(PureExpr::Axis(outer_axes[oi]));
                    oi += 1;
                }
            }
            coords
        };

        let red_axis = self.fresh_axis();
        let red_domain = self.fresh_domain();
        let red_scope = self.fresh_scope();
        let mut red_body = Vec::new();

        let (start_sym, carries, final_result_expr) = match op {
            ReduceOp::Sum => {
                let acc_val = self.fresh_val();
                let init = PureExpr::Const(zero_scalar(schema.accumulator));
                let coords = make_in_coords(PureExpr::Axis(red_axis));
                let mut memo = LazyEvalMemo::default();
                let (elem_expr, _) =
                    self.eval_tensor_elem(&src, &coords, red_scope, &mut red_body, &mut memo);
                let cast_elem = if in_dtype != schema.accumulator {
                    PureExpr::Cast {
                        arg: Box::new(elem_expr),
                        from: in_dtype,
                        to: schema.accumulator,
                    }
                } else {
                    elem_expr
                };
                let next_val = self.fresh_val();
                self.emit(
                    Stmt::Let {
                        dst: next_val,
                        dtype: schema.accumulator,
                        expr: PureExpr::Binary {
                            op: PureBinaryOp::Add,
                            lhs: Box::new(PureExpr::Val(acc_val)),
                            rhs: Box::new(cast_elem),
                            dtype: schema.accumulator,
                        },
                    },
                    &mut red_body,
                );
                let result_expr = if schema.result != schema.accumulator {
                    PureExpr::Cast {
                        arg: Box::new(PureExpr::Val(acc_val)),
                        from: schema.accumulator,
                        to: schema.result,
                    }
                } else {
                    PureExpr::Val(acc_val)
                };
                (
                    SymExpr::Const(0),
                    vec![(acc_val, schema.accumulator, init, PureExpr::Val(next_val))],
                    result_expr,
                )
            }
            ReduceOp::Max | ReduceOp::Min => {
                // FirstElement identity: evaluate index 0 before loop, iterate 1..extent
                let init_coords = make_in_coords(PureExpr::Const(ReferenceScalar::I32(0)));
                let mut init_memo = LazyEvalMemo::default();
                let (init_expr, _) = self.eval_tensor_elem(
                    &src,
                    &init_coords,
                    outer_scope_inner,
                    &mut inner_stmts,
                    &mut init_memo,
                );
                let init_bound = self.emit_let_if_nontrivial(init_expr, in_dtype, &mut inner_stmts);
                let acc_val = self.fresh_val();
                let coords = make_in_coords(PureExpr::Axis(red_axis));
                let mut memo = LazyEvalMemo::default();
                let (elem_expr, _) =
                    self.eval_tensor_elem(&src, &coords, red_scope, &mut red_body, &mut memo);
                let elem_bound = self.emit_let_if_nontrivial(elem_expr, in_dtype, &mut red_body);
                let math_op = if op == ReduceOp::Max {
                    PureMathOp::Max
                } else {
                    PureMathOp::Min
                };
                let next_val = self.fresh_val();
                self.emit(
                    Stmt::Let {
                        dst: next_val,
                        dtype: schema.accumulator,
                        expr: PureExpr::Math {
                            op: math_op,
                            args: vec![PureExpr::Val(acc_val), elem_bound],
                            dtype: schema.accumulator,
                        },
                    },
                    &mut red_body,
                );
                (
                    SymExpr::Const(1),
                    vec![(
                        acc_val,
                        schema.accumulator,
                        init_bound,
                        PureExpr::Val(next_val),
                    )],
                    PureExpr::Val(acc_val),
                )
            }
            ReduceOp::Argmax => {
                let init_coords = make_in_coords(PureExpr::Const(ReferenceScalar::I32(0)));
                let mut init_memo = LazyEvalMemo::default();
                let (init_expr, _) = self.eval_tensor_elem(
                    &src,
                    &init_coords,
                    outer_scope_inner,
                    &mut inner_stmts,
                    &mut init_memo,
                );
                let init_bound = self.emit_let_if_nontrivial(init_expr, in_dtype, &mut inner_stmts);
                let best_val = self.fresh_val();
                let best_idx = self.fresh_val();
                let coords = make_in_coords(PureExpr::Axis(red_axis));
                let mut memo = LazyEvalMemo::default();
                let (elem_expr, _) =
                    self.eval_tensor_elem(&src, &coords, red_scope, &mut red_body, &mut memo);
                // Bind once so `Gt` and `Select` share the same SSA value.
                let elem_bound = self.emit_let_if_nontrivial(elem_expr, in_dtype, &mut red_body);
                let gt_val = self.fresh_val();
                self.emit(
                    Stmt::Let {
                        dst: gt_val,
                        dtype: DType::Bool,
                        expr: PureExpr::Binary {
                            op: PureBinaryOp::Gt,
                            lhs: Box::new(elem_bound.clone()),
                            rhs: Box::new(PureExpr::Val(best_val)),
                            dtype: DType::Bool,
                        },
                    },
                    &mut red_body,
                );
                let next_best_val = self.fresh_val();
                self.emit(
                    Stmt::Let {
                        dst: next_best_val,
                        dtype: in_dtype,
                        expr: PureExpr::Select {
                            cond: Box::new(PureExpr::Val(gt_val)),
                            then_val: Box::new(elem_bound),
                            else_val: Box::new(PureExpr::Val(best_val)),
                            dtype: in_dtype,
                        },
                    },
                    &mut red_body,
                );
                let next_best_idx = self.fresh_val();
                self.emit(
                    Stmt::Let {
                        dst: next_best_idx,
                        dtype: DType::I32,
                        expr: PureExpr::Select {
                            cond: Box::new(PureExpr::Val(gt_val)),
                            then_val: Box::new(PureExpr::Axis(red_axis)),
                            else_val: Box::new(PureExpr::Val(best_idx)),
                            dtype: DType::I32,
                        },
                    },
                    &mut red_body,
                );
                (
                    SymExpr::Const(1),
                    vec![
                        (
                            best_val,
                            in_dtype,
                            init_bound,
                            PureExpr::Val(next_best_val),
                        ),
                        (
                            best_idx,
                            DType::I32,
                            PureExpr::Const(ReferenceScalar::I32(0)),
                            PureExpr::Val(next_best_idx),
                        ),
                    ],
                    PureExpr::Val(best_idx),
                )
            }
        };

        let wd_kind = if op == ReduceOp::Argmax || (!unordered && self.admit == AdmitContract::Exact) {
            WorkDomainKind::SequentialCarry
        } else {
            WorkDomainKind::AssociativeReduce
        };
        let has_effect = stmts_have_side_effect(&red_body);
        self.record_domain(red_domain, wd_kind, has_effect);

        self.emit(
            Stmt::For {
                domain: red_domain,
                axis: red_axis,
                start: start_sym.simplify(),
                end: red_extent.simplify(),
                step: SymExpr::Const(1),
                parallel: false,
                carries,
                body: Block {
                    scope: red_scope,
                    domain: red_domain,
                    params: vec![],
                    stmts: red_body,
                    yields: vec![],
                    local_scratches: Vec::new(),
                },
            },
            &mut inner_stmts,
        );

        if let Some(tid) = out_tid {
            let out_coords: Vec<PureExpr> = outer_axes.iter().map(|&a| PureExpr::Axis(a)).collect();
            self.emit(
                Stmt::Store {
                    scope: outer_scope_inner,
                    tensor: tid,
                    indices: out_coords,
                    value: final_result_expr,
                },
                &mut inner_stmts,
            );
            self.wrap_parallel_loops(&outer_axes, &out_extents, outer_scope_inner, inner_stmts, outer_scope, out);
            env.tensors.insert(
                output,
                TensorValue::Materialized(TensorBinding::identity(tid, out_extents)),
            );
        } else {
            out.extend(inner_stmts);
            env.bind_value(output, LiftedValue::Scalar(final_result_expr, schema.result, None));
        }
    }

    fn emit_parallel_fill(
        &mut self,
        dst: &TensorBinding,
        val: PureExpr,
        outer_scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
    ) {
        let axes: Vec<AxisId> = (0..dst.extents.len()).map(|_| self.fresh_axis()).collect();
        let axis_exprs: Vec<PureExpr> = axes.iter().map(|&a| PureExpr::Axis(a)).collect();
        let inner_scope = if axes.is_empty() { outer_scope } else { self.fresh_scope() };
        let mut inner_stmts = Vec::new();
        let (base_tid, phys_idx) =
            self.resolve_indices(dst, &axis_exprs, inner_scope, &mut inner_stmts);
        self.emit(
            Stmt::Store {
                scope: inner_scope,
                tensor: base_tid,
                indices: phys_idx,
                value: val,
            },
            &mut inner_stmts,
        );
        self.wrap_parallel_loops(&axes, &dst.extents, inner_scope, inner_stmts, outer_scope, out);
    }

    fn record_snapshot_join(
        &mut self,
        join_stmt_id: StmtId,
        dst_tid: TensorId,
        arm_storages: Vec<StorageId>,
        kind: &'static str,
    ) {
        let dst_storage = self.tensors[dst_tid.0 as usize].view.storage;
        let entry = self
            .snapshot_storage_provenance
            .entry(dst_storage)
            .or_default();
        for &s in &arm_storages {
            if s != dst_storage && !entry.contains(&s) {
                entry.push(s);
            }
        }
        self.snapshot_joins.push(SnapshotTensorJoin {
            join_stmt_id,
            dst_tid,
            arm_storages,
            kind,
        });
    }

    fn tensor_value_storages(&self, tv: &TensorValue) -> Vec<StorageId> {
        let mut storages = Vec::new();
        let push_with_provenance = |s: StorageId, out: &mut Vec<StorageId>| {
            if !out.contains(&s) {
                out.push(s);
            }
            if let Some(upstream) = self.snapshot_storage_provenance.get(&s) {
                for &u in upstream {
                    if !out.contains(&u) {
                        out.push(u);
                    }
                }
            }
        };
        match tv {
            TensorValue::Materialized(tb) => {
                push_with_provenance(self.tensors[tb.base.0 as usize].view.storage, &mut storages);
            }
            TensorValue::Lazy(id) => {
                for tid in &self.lazy_arena[id.0 as usize].referenced_tids {
                    push_with_provenance(self.tensors[tid.0 as usize].view.storage, &mut storages);
                }
            }
        }
        storages
    }

    /// Materialize a `Stmt::If` tensor join by reusing `then_tid` directly when
    /// `then_tid == else_tid` (preserving `seismic-lang` view-aliasing semantics),
    /// or allocating a single destination scratch tensor when `then_tid != else_tid`
    /// and emitting explicit elementwise/packed copies at the end of both branch arms.
    ///
    /// Returns `(join_tid, extents, is_snapshot)`.
    #[allow(clippy::too_many_arguments)]
    fn materialize_if_tensor_join(
        &mut self,
        then_tid: TensorId,
        else_tid: TensorId,
        scope: ControlScopeId,
        then_scope: ControlScopeId,
        then_stmts: &mut Vec<(StmtId, Stmt)>,
        else_scope: ControlScopeId,
        else_stmts: &mut Vec<(StmtId, Stmt)>,
    ) -> (TensorId, Vec<SymExpr>, bool) {
        let extents = self.tensors[then_tid.0 as usize].view.extents.clone();
        if then_tid == else_tid {
            (then_tid, extents, false)
        } else {
            let repr = self.tensors[then_tid.0 as usize].view.repr;
            let dst_tid = self.alloc_scratch_tensor(repr, extents.clone(), scope);
            let dst_binding = TensorBinding::identity(dst_tid, extents.clone());
            let t_binding = TensorBinding::identity(
                then_tid,
                self.tensors[then_tid.0 as usize].view.extents.clone(),
            );
            let e_binding = TensorBinding::identity(
                else_tid,
                self.tensors[else_tid.0 as usize].view.extents.clone(),
            );
            self.emit_parallel_copy(&t_binding, &dst_binding, None, then_scope, then_stmts);
            self.emit_parallel_copy(&e_binding, &dst_binding, None, else_scope, else_stmts);
            (dst_tid, extents, true)
        }
    }

    fn emit_parallel_copy(
        &mut self,
        src: &TensorBinding,
        dst: &TensorBinding,
        round_repr: Option<RepresentationId>,
        outer_scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
    ) {
        let src_repr = self.tensors[src.base.0 as usize].view.repr;
        let dst_repr = self.tensors[dst.base.0 as usize].view.repr;
        if src_repr == dst_repr && round_repr.is_none() && !dst.extents.is_empty() {
            let repr_info = registry::representation_info(src_repr);
            let is_non_dense_copy = match &repr_info.kind {
                RepresentationKind::PackedRows(_) | RepresentationKind::Packed(_) => true,
                RepresentationKind::External(ext) => ext.planes.is_none(),
                RepresentationKind::Dense(_) => false,
            };
            if is_non_dense_copy {
                self.emit_packed_identity_copy(src, dst, src_repr, outer_scope, out);
                return;
            }
        }
        let axes: Vec<AxisId> = (0..dst.extents.len()).map(|_| self.fresh_axis()).collect();
        let axis_exprs: Vec<PureExpr> = axes.iter().map(|&a| PureExpr::Axis(a)).collect();
        let inner_scope = if axes.is_empty() { outer_scope } else { self.fresh_scope() };
        let mut inner_stmts = Vec::new();
        let (src_tid, src_idx) =
            self.resolve_indices(src, &axis_exprs, inner_scope, &mut inner_stmts);
        let src_dtype = self.tensors[src_tid.0 as usize].view.decoded_dtype;
        let load_val = self.fresh_val();
        self.emit(
            Stmt::Load {
                scope: inner_scope,
                dst: load_val,
                tensor: src_tid,
                indices: src_idx,
                dtype: src_dtype,
                component: None,
            },
            &mut inner_stmts,
        );
        let dst_dtype = self.tensors[dst.base.0 as usize].view.decoded_dtype;
        let store_val = if let Some(repr) = round_repr {
            PureExpr::RoundTo {
                arg: Box::new(PureExpr::Val(load_val)),
                repr,
                dtype: dst_dtype,
            }
        } else if dst_dtype != src_dtype {
            PureExpr::Cast {
                arg: Box::new(PureExpr::Val(load_val)),
                from: src_dtype,
                to: dst_dtype,
            }
        } else {
            PureExpr::Val(load_val)
        };
        let (dst_tid, dst_idx) =
            self.resolve_indices(dst, &axis_exprs, inner_scope, &mut inner_stmts);
        self.emit(
            Stmt::Store {
                scope: inner_scope,
                tensor: dst_tid,
                indices: dst_idx,
                value: store_val,
            },
            &mut inner_stmts,
        );
        self.wrap_parallel_loops(&axes, &dst.extents, inner_scope, inner_stmts, outer_scope, out);
    }

    fn packed_row_stride_bytes_sym(repr_info: &registry::RepresentationInfo, k_extent: &SymExpr) -> SymExpr {
        match &repr_info.kind {
            RepresentationKind::PackedRows(row_layout) => {
                let k_chunks = crate::packed_row_stride_chunks_sym(row_layout, k_extent);
                SymExpr::Mul(Box::new(k_chunks), Box::new(SymExpr::Const(16))).simplify()
            }
            RepresentationKind::Packed(packet) => {
                let k_pkts = SymExpr::CeilDiv(
                    Box::new(k_extent.clone()),
                    Box::new(SymExpr::Const(i64::from(packet.group))),
                );
                SymExpr::Mul(
                    Box::new(k_pkts),
                    Box::new(SymExpr::Const(i64::from(packet.packet_size))),
                )
                .simplify()
            }
            RepresentationKind::External(ext) => {
                let k_pkts = SymExpr::CeilDiv(
                    Box::new(k_extent.clone()),
                    Box::new(SymExpr::Const(i64::from(ext.logical_group))),
                );
                SymExpr::Mul(
                    Box::new(k_pkts),
                    Box::new(SymExpr::Const(i64::from(ext.packet_size))),
                )
                .simplify()
            }
            RepresentationKind::Dense(_) => {
                unreachable!("packed_row_stride_bytes_sym called on dense")
            }
        }
    }

    /// Emit a parallel byte-for-byte copy between two tensors sharing the same
    /// non-dense representation (`PackedRows`, `Packed`, or non-planar `External`).
    fn emit_packed_identity_copy(
        &mut self,
        src: &TensorBinding,
        dst: &TensorBinding,
        repr: RepresentationId,
        outer_scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
    ) {
        let extents = dst.extents.clone();
        let rank = extents.len();
        let repr_info = registry::representation_info(repr);

        let mut loop_axes = Vec::with_capacity(rank);
        let mut loop_extents = Vec::with_capacity(rank);
        let mut batch_indices = Vec::new();

        if rank >= 2 {
            for ext in &extents[..rank - 2] {
                let ax = self.fresh_axis();
                loop_axes.push(ax);
                loop_extents.push(ext.clone());
                batch_indices.push(PureExpr::Axis(ax));
            }
        }

        let (row_unit, k_extent, tile_rows) = match &repr_info.kind {
            RepresentationKind::PackedRows(row_layout) => {
                let tile_rows = row_layout.tile_rows();
                let row_unit = if rank >= 2 {
                    let n_ext = extents[rank - 2].clone();
                    let row_extent = if tile_rows == 1 {
                        n_ext
                    } else {
                        let tiles = SymExpr::CeilDiv(
                            Box::new(n_ext),
                            Box::new(SymExpr::Const(tile_rows as i64)),
                        );
                        SymExpr::Mul(Box::new(tiles), Box::new(SymExpr::Const(tile_rows as i64)))
                    };
                    let ax = self.fresh_axis();
                    loop_axes.push(ax);
                    loop_extents.push(row_extent);
                    Some(PureExpr::Axis(ax))
                } else {
                    None
                };
                let k_extent = crate::packed_row_stride_chunks_sym(row_layout, &extents[rank - 1]);
                (row_unit, k_extent, tile_rows)
            }
            RepresentationKind::Packed(packet) => {
                let row_unit = if rank >= 2 {
                    let ax = self.fresh_axis();
                    loop_axes.push(ax);
                    loop_extents.push(extents[rank - 2].clone());
                    Some(PureExpr::Axis(ax))
                } else {
                    None
                };
                let k_extent = SymExpr::CeilDiv(
                    Box::new(extents[rank - 1].clone()),
                    Box::new(SymExpr::Const(i64::from(packet.group))),
                );
                (row_unit, k_extent, 1u64)
            }
            RepresentationKind::External(ext) => {
                let row_unit = if rank >= 2 {
                    let ax = self.fresh_axis();
                    loop_axes.push(ax);
                    loop_extents.push(extents[rank - 2].clone());
                    Some(PureExpr::Axis(ax))
                } else {
                    None
                };
                let k_extent = SymExpr::CeilDiv(
                    Box::new(extents[rank - 1].clone()),
                    Box::new(SymExpr::Const(i64::from(ext.logical_group))),
                );
                (row_unit, k_extent, 1u64)
            }
            RepresentationKind::Dense(_) => unreachable!("emit_packed_identity_copy called on dense"),
        };

        let k_ax = self.fresh_axis();
        loop_axes.push(k_ax);
        loop_extents.push(k_extent);

        let inner_scope = self.fresh_scope();
        let mut inner_stmts = Vec::new();
        let trailing_drop = if rank >= 2 { 2 } else { 1 };
        let mut logical = batch_indices;
        for _ in 0..trailing_drop {
            logical.push(PureExpr::Const(ReferenceScalar::I32(0)));
        }
        let (src_tid, src_mapped) =
            self.resolve_indices(src, &logical, inner_scope, &mut inner_stmts);
        let src_batch_indices =
            src_mapped[..src_mapped.len().saturating_sub(trailing_drop)].to_vec();
        fn const_eval_nonneg_u64(expr: &PureExpr) -> Option<u64> {
            match expr {
                PureExpr::Const(ReferenceScalar::I32(c)) if *c >= 0 => Some(*c as u64),
                PureExpr::Const(ReferenceScalar::U32(c)) => Some(u64::from(*c)),
                PureExpr::Const(ReferenceScalar::U64(c)) => Some(*c),
                PureExpr::Cast { arg, .. } => const_eval_nonneg_u64(arg),
                PureExpr::Binary {
                    op: PureBinaryOp::Add,
                    lhs,
                    rhs,
                    ..
                } => const_eval_nonneg_u64(lhs)?.checked_add(const_eval_nonneg_u64(rhs)?),
                PureExpr::Binary {
                    op: PureBinaryOp::Sub,
                    lhs,
                    rhs,
                    ..
                } => const_eval_nonneg_u64(lhs)?.checked_sub(const_eval_nonneg_u64(rhs)?),
                PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs,
                    rhs,
                    ..
                } => const_eval_nonneg_u64(lhs)?.checked_mul(const_eval_nonneg_u64(rhs)?),
                _ => None,
            }
        }
        let src_byte_offset = if trailing_drop == 2 && src_mapped.len() >= 2 {
            let src_row_offset = &src_mapped[src_mapped.len() - 2];
            let src_k_offset = &src_mapped[src_mapped.len() - 1];
            assert!(
                const_eval_nonneg_u64(src_k_offset) == Some(0),
                "emit_packed_identity_copy cannot slice along packed inner K dimension: offset={src_k_offset:?}"
            );
            let const_row_off = const_eval_nonneg_u64(src_row_offset);
            if const_row_off == Some(0) {
                None
            } else {
                if tile_rows > 1 {
                    let tr = tile_rows;
                    assert!(
                        const_row_off.is_some_and(|off| off % tr == 0),
                        "emit_packed_identity_copy requires row slice offset to be a multiple of tile_rows={tile_rows}, got {src_row_offset:?}"
                    );
                }
                // Derive source row-origin stride strictly from the physical source tensor's
                // K extent, never from the destination slice's K extent.
                let src_phys_k = self.tensors[src_tid.0 as usize]
                    .view
                    .extents
                    .last()
                    .expect("packed source physical tensor must have non-empty extents")
                    .clone();
                let src_row_stride_bytes_sym =
                    Self::packed_row_stride_bytes_sym(&repr_info, &src_phys_k);
                let (stride_expr, stride_dt) =
                    self.sym_to_pure(&src_row_stride_bytes_sym, inner_scope, &mut inner_stmts);
                let row_stride_pure = widen_sym_operand(stride_expr, stride_dt, DType::U64);
                let byte_off = match (const_row_off, const_eval_nonneg_u64(&row_stride_pure)) {
                    (Some(off), Some(stride)) => PureExpr::Const(ReferenceScalar::U64(
                        off.checked_mul(stride)
                            .expect("packed row slice byte offset overflow"),
                    )),
                    (Some(off), _) => PureExpr::Binary {
                        op: PureBinaryOp::Mul,
                        lhs: Box::new(PureExpr::Const(ReferenceScalar::U64(off))),
                        rhs: Box::new(row_stride_pure),
                        dtype: DType::U64,
                    },
                    (None, _) => {
                        let off_dt = match src_row_offset {
                            PureExpr::Const(c) => c.dtype(),
                            PureExpr::Axis(_) | PureExpr::Extent { .. } => DType::I32,
                            PureExpr::Unary { dtype, .. }
                            | PureExpr::Math { dtype, .. }
                            | PureExpr::Binary { dtype, .. }
                            | PureExpr::Fma { dtype, .. }
                            | PureExpr::Select { dtype, .. }
                            | PureExpr::RoundTo { dtype, .. } => *dtype,
                            PureExpr::Cast { to, .. } | PureExpr::Bitcast { to, .. } => *to,
                            PureExpr::Val(vid) => {
                                self.val_dtypes.get(vid).copied().unwrap_or(DType::I32)
                            }
                        };
                        let off_u64 = widen_sym_operand(src_row_offset.clone(), off_dt, DType::U64);
                        PureExpr::Binary {
                            op: PureBinaryOp::Mul,
                            lhs: Box::new(off_u64),
                            rhs: Box::new(row_stride_pure),
                            dtype: DType::U64,
                        }
                    }
                };
                Some(byte_off)
            }
        } else {
            if let Some(src_k_offset) = src_mapped.last() {
                assert!(
                    const_eval_nonneg_u64(src_k_offset) == Some(0),
                    "emit_packed_identity_copy cannot slice along packed 1D K dimension: offset={src_k_offset:?}"
                );
            }
            None
        };
        let (dst_tid, dst_mapped) =
            self.resolve_indices(dst, &logical, inner_scope, &mut inner_stmts);
        let dst_batch_indices =
            dst_mapped[..dst_mapped.len().saturating_sub(trailing_drop)].to_vec();

        self.emit(
            Stmt::Repack {
                scope: inner_scope,
                op: crate::RepackOp::Identity(repr),
                src: src_tid,
                dst: dst_tid,
                src_batch_indices,
                src_byte_offset,
                dst_batch_indices,
                row_unit,
                k_unit: PureExpr::Axis(k_ax),
            },
            &mut inner_stmts,
        );
        self.wrap_parallel_loops(
            &loop_axes,
            &loop_extents,
            inner_scope,
            inner_stmts,
            outer_scope,
            out,
        );
    }

    fn wrap_parallel_loops(
        &mut self,
        axes: &[AxisId],
        extents: &[SymExpr],
        inner_scope: ControlScopeId,
        inner_stmts: Vec<(StmtId, Stmt)>,
        _outer_scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
    ) {
        if axes.is_empty() {
            out.extend(inner_stmts);
            return;
        }
        let mut current_stmts = inner_stmts;
        let mut current_scope = inner_scope;
        for i in (0..axes.len()).rev() {
            let domain = self.fresh_domain();
            let has_effect = stmts_have_side_effect(&current_stmts);
            self.record_domain(domain, WorkDomainKind::Parallel, has_effect);
            let for_stmt = Stmt::For {
                domain,
                axis: axes[i],
                start: SymExpr::Const(0),
                end: extents[i].simplify(),
                step: SymExpr::Const(1),
                parallel: true,
                carries: vec![],
                body: Block {
                    scope: current_scope,
                    domain,
                    params: vec![],
                    stmts: current_stmts,
                    yields: vec![],
                    local_scratches: Vec::new(),
                },
            };
            if i == 0 {
                self.emit(for_stmt, out);
                return;
            } else {
                let mut next_stmts = Vec::new();
                self.emit(for_stmt, &mut next_stmts);
                current_stmts = next_stmts;
                current_scope = self.fresh_scope();
            }
        }
    }

    // ========================================================================
    // Atomic, If, Loop Lowering
    // ========================================================================

    #[allow(clippy::too_many_arguments)]
    fn lower_atomic(
        &mut self,
        func: &SemanticFunction,
        op: AtomicOp,
        place: SemanticValueId,
        arguments: &[SemanticValueId],
        output: SemanticValueId,
        env: &mut FrameEnv,
        remaining_uses: &HashMap<SemanticValueId, usize>,
        scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
    ) {
        let binding = env
            .tensors
            .get(&place)
            .and_then(|v| v.as_materialized())
            .expect("checked Atomic place must be a materialized tensor")
            .clone();
        if op != AtomicOp::LoadAcquireU64 {
            let mut mutated = HashSet::new();
            mutated.insert(binding.base);
            self.flush_lazies_referencing(&mutated, env, remaining_uses, scope, out);
        }
        let (idx_vals, arg_vals) = match op {
            AtomicOp::LoadAcquireU64 => (arguments, &[][..]),
            AtomicOp::StoreReleaseU64
            | AtomicOp::AwaitSlot
            | AtomicOp::Add
            | AtomicOp::Max
            | AtomicOp::Min => {
                let (last, rest) = arguments
                    .split_last()
                    .expect("checked write/rmw/await atomic must have a value argument");
                (rest, std::slice::from_ref(last))
            }
        };
        let logical_indices: Vec<PureExpr> = idx_vals
            .iter()
            .map(|&i| self.scalar_of(func, i, env).0)
            .collect();
        let args: Vec<PureExpr> = arg_vals
            .iter()
            .map(|&a| self.scalar_of(func, a, env).0)
            .collect();
        let (base_tid, phys_indices) =
            self.resolve_indices(&binding, &logical_indices, scope, out);
        let slot_view = if op == AtomicOp::AwaitSlot {
            let gen_expr = args
                .first()
                .expect("AwaitSlot must have generation operand");
            // Path-sensitive disjunct elimination on the entry's `where`
            // predicate (e.g. `((FLIGHT == 0 and SW == 0) or (FLIGHT > 0 and
            // SW % 2 == 0 and SW >= 8))` inside `if FLIGHT > 0`).
            let mut local_bounds;
            let mut local_divisors;
            let (eff_bounds, eff_divisors) = if !self.path_facts.is_empty() {
                if let Some(domain_pred) = self.domain_predicate {
                    let path_pos_syms = self.path_positive_symbols();
                    if !path_pos_syms.is_empty() {
                        let known_consts: HashMap<SymbolId, i64> = self
                            .symbol_map
                            .iter()
                            .filter_map(|(&sym_id, (sym_expr, _))| match sym_expr.simplify() {
                                SymExpr::Const(v) => Some((sym_id, v)),
                                _ => None,
                            })
                            .collect();
                        let mut raw_b = HashMap::new();
                        collect_domain_symbol_bounds(
                            self.arena,
                            domain_pred,
                            &known_consts,
                            &path_pos_syms,
                            &mut raw_b,
                        );
                        let mut raw_d = HashMap::new();
                        collect_domain_symbol_divisors(
                            self.arena,
                            domain_pred,
                            &known_consts,
                            &path_pos_syms,
                            &mut raw_d,
                        );
                        local_bounds = self.sym_bounds.clone();
                        for (&sym_id, &(lo, hi)) in &raw_b {
                            if let Some((sym_expr, _)) = self.symbol_map.get(&sym_id) {
                                let key = sym_expr.simplify();
                                if !matches!(key, SymExpr::Const(_)) {
                                    let entry = local_bounds.entry(key).or_insert((None, None));
                                    if let Some(l) = lo {
                                        entry.0 = Some(entry.0.map_or(l, |cur| cur.max(l)));
                                    }
                                    if let Some(h) = hi {
                                        entry.1 = Some(entry.1.map_or(h, |cur| cur.min(h)));
                                    }
                                }
                            }
                        }
                        local_divisors = self.sym_divisors.clone();
                        for (&sym_id, &div) in &raw_d {
                            if div > 1 {
                                if let Some((sym_expr, _)) = self.symbol_map.get(&sym_id) {
                                    let key = sym_expr.simplify();
                                    if !matches!(key, SymExpr::Const(_)) {
                                        record_sym_divisor(&mut local_divisors, key, div);
                                    }
                                }
                            }
                        }
                        (&local_bounds, &local_divisors)
                    } else {
                        (&self.sym_bounds, &self.sym_divisors)
                    }
                } else {
                    (&self.sym_bounds, &self.sym_divisors)
                }
            } else {
                (&self.sym_bounds, &self.sym_divisors)
            };
            let decl = &self.tensors[base_tid.0 as usize];
            Some(compute_await_slot_view_bound(
                base_tid,
                decl,
                &binding,
                &logical_indices,
                &phys_indices,
                gen_expr,
                eff_divisors,
                eff_bounds,
                &self.val_def,
                &self.div_rem_defs,
                &self.path_facts,
                &self.axis_bounds,
            ))
        } else {
            None
        };
        let decl = &self.tensors[base_tid.0 as usize];
        let access = decl.view.access;
        let is_device_private =
            matches!(decl.role, TensorRole::Scratch) || matches!(access, StorageAccess::Slab { .. });
        let sync_scope = if op == AtomicOp::AwaitSlot
            || access.is_host_visible()
            || (!is_device_private
                && matches!(op, AtomicOp::LoadAcquireU64 | AtomicOp::StoreReleaseU64))
        {
            SyncScope::System
        } else {
            SyncScope::Device
        };
        let ordering = match op {
            AtomicOp::LoadAcquireU64 => MemoryOrdering::Acquire,
            AtomicOp::StoreReleaseU64 => MemoryOrdering::Release,
            AtomicOp::AwaitSlot | AtomicOp::Add | AtomicOp::Max | AtomicOp::Min => {
                MemoryOrdering::AcqRel
            }
        };
        let dtype = match op {
            AtomicOp::LoadAcquireU64 => DType::U64,
            AtomicOp::StoreReleaseU64 => DType::U64,
            AtomicOp::AwaitSlot => DType::Bool,
            AtomicOp::Add | AtomicOp::Max | AtomicOp::Min => {
                self.tensors[base_tid.0 as usize].view.decoded_dtype
            }
        };

        let dst_val = self.fresh_val();
        self.emit(
            Stmt::Atomic {
                scope_id: scope,
                dst_val,
                op,
                tensor: base_tid,
                indices: phys_indices,
                args,
                ordering,
                scope: sync_scope,
                dtype,
                slot_view,
            },
            out,
        );
        if op == AtomicOp::LoadAcquireU64 {
            env.bind_value(
                output,
                LiftedValue::Scalar(PureExpr::Val(dst_val), DType::U64, Some(SymExpr::Param(dst_val))),
            );
        } else if op == AtomicOp::AwaitSlot {
            env.bind_value(
                output,
                LiftedValue::Scalar(PureExpr::Val(dst_val), DType::Bool, None),
            );
        } else {
            env.tensors.insert(output, TensorValue::Materialized(binding));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_if(
        &mut self,
        func: &SemanticFunction,
        condition: SemanticValueId,
        captures: &[SemanticValueId],
        outputs: &[SemanticValueId],
        then_region: RegionId,
        else_region: RegionId,
        env: &mut FrameEnv,
        remaining_uses: &mut HashMap<SemanticValueId, usize>,
        scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
    ) -> Result<(), LiftError> {
        let (cond, _) = self.scalar_of(func, condition, env);
        // Materialize any live outer lazy tensors referencing a physical tensor
        // that may be mutated inside either branch.
        let mut mutated_tids = HashSet::new();
        let base_map = env_tensor_bases(env, &self.lazy_arena);
        {
            let mut then_bases = base_map.clone();
            for (&param, &cap) in func.region(then_region).parameters().iter().zip(captures) {
                if let Some(s) = base_map.get(&cap) {
                    then_bases.insert(param, s.clone());
                }
            }
            self.collect_mutated_tids_in_region(func, then_region, &mut then_bases, &mut mutated_tids);
        }
        {
            let mut else_bases = base_map.clone();
            for (&param, &cap) in func.region(else_region).parameters().iter().zip(captures) {
                if let Some(s) = base_map.get(&cap) {
                    else_bases.insert(param, s.clone());
                }
            }
            self.collect_mutated_tids_in_region(func, else_region, &mut else_bases, &mut mutated_tids);
        }
        if !mutated_tids.is_empty() {
            self.flush_lazies_referencing(&mutated_tids, env, remaining_uses, scope, out);
        }

        let then_scope = self.fresh_scope();
        let else_scope = self.fresh_scope();
        let then_domain = self.fresh_domain();
        let else_domain = self.fresh_domain();

        let mut then_env = env.clone();
        for (&param, &cap) in func.region(then_region).parameters().iter().zip(captures) {
            if let Some(v) = env.get_value(cap) {
                then_env.bind_value(param, v);
            }
        }
        let mut then_stmts = Vec::new();
        let saved_facts_len = self.path_facts.len();
        self.push_path_fact(&cond, 0);
        let then_res = self.lower_region(
            func,
            then_region,
            &mut then_env,
            remaining_uses,
            then_scope,
            &mut then_stmts,
        );
        self.path_facts.truncate(saved_facts_len);
        then_res?;

        let mut else_env = env.clone();
        for (&param, &cap) in func.region(else_region).parameters().iter().zip(captures) {
            if let Some(v) = env.get_value(cap) {
                else_env.bind_value(param, v);
            }
        }
        let mut else_stmts = Vec::new();
        self.lower_region(func, else_region, &mut else_env, remaining_uses, else_scope, &mut else_stmts)?;

        let then_results = func.region(then_region).results();
        let else_results = func.region(else_region).results();
        for &r in then_results {
            decrement_use(r, remaining_uses);
        }
        for &r in else_results {
            decrement_use(r, remaining_uses);
        }
        let mut joins = Vec::with_capacity(outputs.len());
        let mut then_yields = Vec::with_capacity(outputs.len());
        let mut else_yields = Vec::with_capacity(outputs.len());

        let mut pending_snapshot_joins: Vec<(TensorId, Vec<StorageId>)> = Vec::new();
        for ((&out_id, &t_res), &e_res) in outputs
            .iter()
            .zip(then_results.iter())
            .zip(else_results.iter())
        {
            let mut arm_storages = Vec::new();
            let mut arm_has_view = false;
            if let Some(tv_src) = then_env.tensors.get(&t_res) {
                arm_has_view |= matches!(tv_src, TensorValue::Materialized(tb) if !tb.transforms.is_empty());
                arm_storages.extend(self.tensor_value_storages(tv_src));
            }
            if let Some(ev_src) = else_env.tensors.get(&e_res) {
                arm_has_view |= matches!(ev_src, TensorValue::Materialized(tb) if !tb.transforms.is_empty());
                for s in self.tensor_value_storages(ev_src) {
                    if !arm_storages.contains(&s) {
                        arm_storages.push(s);
                    }
                }
            }
            let tv = self.value_to_region_value(func, t_res, &then_env, then_scope, &mut then_stmts);
            let ev = self.value_to_region_value(func, e_res, &else_env, else_scope, &mut else_stmts);

            match &func.value(out_id).ty {
                SemanticType::Tensor(_) => {
                    let (RegionValue::Tensor(t_tid), RegionValue::Tensor(e_tid)) = (&tv, &ev) else {
                        panic!("checked If tensor output must yield tensors");
                    };
                    let (join_tid, extents, is_snapshot) = self.materialize_if_tensor_join(
                        *t_tid,
                        *e_tid,
                        scope,
                        then_scope,
                        &mut then_stmts,
                        else_scope,
                        &mut else_stmts,
                    );
                    if is_snapshot || arm_has_view {
                        pending_snapshot_joins.push((join_tid, arm_storages));
                    }
                    env.tensors.insert(
                        out_id,
                        TensorValue::Materialized(TensorBinding::identity(join_tid, extents)),
                    );
                }
                SemanticType::Void => {}
                other => {
                    let dtype = scalar_dtype_of(other);
                    let join_val = self.fresh_val();
                    then_yields.push(tv.clone());
                    else_yields.push(ev.clone());
                    joins.push((RegionParam::Scalar(join_val, dtype), tv, ev));
                    env.bind_value(
                        out_id,
                        LiftedValue::Scalar(
                            PureExpr::Val(join_val),
                            dtype,
                            Some(SymExpr::Param(join_val)),
                        ),
                    );
                }
            }
        }

        self.record_domain(
            then_domain,
            WorkDomainKind::StraightLine,
            stmts_have_side_effect(&then_stmts),
        );
        self.record_domain(
            else_domain,
            WorkDomainKind::StraightLine,
            stmts_have_side_effect(&else_stmts),
        );

        for (param, then_yld, else_yld) in &joins {
            if let (
                RegionParam::Scalar(vid, DType::Bool),
                RegionValue::Scalar(te, _),
                RegionValue::Scalar(ee, _),
            ) = (param, then_yld, else_yld)
            {
                if matches!(ee, PureExpr::Const(ReferenceScalar::Bool(false))) {
                    self.val_def.insert(
                        *vid,
                        PureExpr::Binary {
                            op: PureBinaryOp::LogicalAnd,
                            lhs: Box::new(cond.clone()),
                            rhs: Box::new(te.clone()),
                            dtype: DType::Bool,
                        },
                    );
                }
            }
        }

        self.emit(
            Stmt::If {
                cond,
                then_block: Block {
                    scope: then_scope,
                    domain: then_domain,
                    params: vec![],
                    stmts: then_stmts,
                    yields: then_yields,
                    local_scratches: Vec::new(),
                },
                else_block: Block {
                    scope: else_scope,
                    domain: else_domain,
                    params: vec![],
                    stmts: else_stmts,
                    yields: else_yields,
                    local_scratches: Vec::new(),
                },
                joins,
            },
            out,
        );
        if !pending_snapshot_joins.is_empty() {
            let join_stmt_id = out.last().expect("emitted Stmt::If").0;
            for (dst_tid, arm_storages) in pending_snapshot_joins {
                self.record_snapshot_join(join_stmt_id, dst_tid, arm_storages, "if");
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_loop(
        &mut self,
        func: &SemanticFunction,
        kind: LoopKind,
        start: SemanticValueId,
        end: SemanticValueId,
        captures: &[SemanticValueId],
        outputs: &[SemanticValueId],
        body_region: RegionId,
        carries: &[seismic_lang::entry::Carry],
        env: &mut FrameEnv,
        remaining_uses: &mut HashMap<SemanticValueId, usize>,
        outer_scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
    ) -> Result<(), LiftError> {
        // 1. Materialize any `Lazy` tensor passed as a loop carry's `initial`
        //    so the carry has a concrete `TensorId`.
        for carry in carries {
            if matches!(func.value(carry.parameter).ty, SemanticType::Tensor(_))
                && matches!(env.tensors.get(&carry.initial), Some(TensorValue::Lazy(_)))
            {
                let tv = env.tensors.get(&carry.initial).cloned().unwrap();
                let tb = self.materialize_tensor_value(&tv, outer_scope, out);
                env.tensors.insert(carry.initial, TensorValue::Materialized(tb));
            }
        }

        // 2. Materialize any live outer lazy tensors referencing a physical
        //    tensor that may be mutated inside the loop body.
        let region = func.region(body_region);
        let region_params = region.parameters();
        let carry_by_param: HashMap<SemanticValueId, &seismic_lang::entry::Carry> =
            carries.iter().map(|c| (c.parameter, c)).collect();
        {
            let base_map = env_tensor_bases(env, &self.lazy_arena);
            let mut body_bases = base_map.clone();
            for (&rparam, &cap) in region_params[1..].iter().zip(captures) {
                let src_sv = carry_by_param.get(&rparam).map_or(cap, |c| c.initial);
                if let Some(s) = base_map.get(&src_sv) {
                    body_bases.insert(rparam, s.clone());
                }
            }
            let mut mutated_tids = HashSet::new();
            self.collect_mutated_tids_in_region(func, body_region, &mut body_bases, &mut mutated_tids);
            if !mutated_tids.is_empty() {
                self.flush_lazies_referencing(&mutated_tids, env, remaining_uses, outer_scope, out);
            }
        }

        let start_sym = self.sym_of(func, start, env);
        let end_sym = self.sym_of(func, end, env);
        let axis = self.fresh_axis();
        let domain = self.fresh_domain();
        let body_scope = self.fresh_scope();

        let RegionKind::LoopBody {
            expression_binder,
            binder_symbol,
            binder_value,
            ..
        } = *region.kind()
        else {
            panic!("checked Loop body region has non-LoopBody kind");
        };

        let mut body_env = env.clone();
        body_env.bind_value(
            binder_value,
            LiftedValue::Scalar(PureExpr::Axis(axis), DType::I32, Some(SymExpr::Axis(axis))),
        );
        let prev_binder = self.binder_map.insert(expression_binder, axis);
        let prev_sym = self.symbol_map.insert(
            binder_symbol,
            (SymExpr::Axis(axis), DType::I32),
        );

        // Bind captures (region.parameters()[1..])
        let mut scalar_carry_slots: Vec<(SemanticValueId, ValId, DType, PureExpr)> = Vec::new();
        for (&rparam, &cap) in region_params[1..].iter().zip(captures) {
            if let Some(carry) = carry_by_param.get(&rparam) {
                match &func.value(rparam).ty {
                    SemanticType::Tensor(_) => {
                        if let Some(tv) = env.tensors.get(&carry.initial).cloned() {
                            body_env.tensors.insert(rparam, tv);
                        }
                    }
                    other => {
                        let dtype = scalar_dtype_of(other);
                        let (init_expr, _) = self.scalar_of(func, carry.initial, env);
                        let carry_val = self.fresh_val();
                        body_env.bind_value(
                            rparam,
                            LiftedValue::Scalar(
                                PureExpr::Val(carry_val),
                                dtype,
                                Some(SymExpr::Param(carry_val)),
                            ),
                        );
                        scalar_carry_slots.push((carry.yielded, carry_val, dtype, init_expr));
                    }
                }
            } else if let Some(val) = env.get_value(cap) {
                body_env.bind_value(rparam, val);
            }
        }

        self.axis_bounds.insert(axis, (start_sym.clone(), end_sym.clone()));
        let mut body_stmts = Vec::new();
        let body_result = self.lower_region(
            func,
            body_region,
            &mut body_env,
            remaining_uses,
            body_scope,
            &mut body_stmts,
        );
        self.axis_bounds.remove(&axis);

        // Restore binder/symbol maps
        match prev_binder {
            Some(old) => {
                self.binder_map.insert(expression_binder, old);
            }
            None => {
                self.binder_map.remove(&expression_binder);
            }
        }
        match prev_sym {
            Some(old) => {
                self.symbol_map.insert(binder_symbol, old);
            }
            None => {
                self.symbol_map.remove(&binder_symbol);
            }
        }
        body_result?;

        for carry in carries {
            decrement_use(carry.yielded, remaining_uses);
            // Materialize any `Lazy` tensor yielded by a carry inside `body_scope`
            // so loop-local axes never escape the loop body.
            if matches!(func.value(carry.parameter).ty, SemanticType::Tensor(_))
                && matches!(body_env.tensors.get(&carry.yielded), Some(TensorValue::Lazy(_)))
            {
                let tv = body_env.tensors.get(&carry.yielded).cloned().unwrap();
                let tb = self.materialize_tensor_value(&tv, body_scope, &mut body_stmts);
                body_env.tensors.insert(carry.yielded, TensorValue::Materialized(tb));
            }
        }

        let lifted_carries: Vec<(ValId, DType, PureExpr, PureExpr)> = scalar_carry_slots
            .iter()
            .map(|&(yielded_sv, carry_val, dtype, ref init_expr)| {
                let (next_expr, _) = self.scalar_of(func, yielded_sv, &body_env);
                (carry_val, dtype, init_expr.clone(), next_expr)
            })
            .collect();

        // Classify loop WorkDomainKind purely from structure (zero op names!).
        let parallel = matches!(kind, LoopKind::Parallel);
        let wd_kind = self.classify_loop_domain(parallel, &lifted_carries, &body_stmts);
        let has_effect = stmts_have_side_effect(&body_stmts);
        self.record_domain(domain, wd_kind, has_effect);

        self.emit(
            Stmt::For {
                domain,
                axis,
                start: start_sym.simplify_u32_exact(),
                end: end_sym.simplify_u32_exact(),
                step: SymExpr::Const(1),
                parallel,
                carries: lifted_carries.clone(),
                body: Block {
                    scope: body_scope,
                    domain,
                    params: vec![],
                    stmts: body_stmts,
                    yields: vec![],
                    local_scratches: Vec::new(),
                },
            },
            out,
        );

        // Bind loop outputs to final carry values / mutated tensors.
        let mut scalar_idx = 0usize;
        for (&out_id, carry) in outputs.iter().zip(carries) {
            if matches!(func.value(out_id).ty, SemanticType::Tensor(_)) {
                if let Some(tb) = body_env
                    .tensors
                    .get(&carry.yielded)
                    .or_else(|| env.tensors.get(&carry.initial))
                    .cloned()
                {
                    env.tensors.insert(out_id, tb);
                }
            } else {
                let (carry_val, dtype, _, _) = &lifted_carries[scalar_idx];
                scalar_idx += 1;
                env.bind_value(
                    out_id,
                    LiftedValue::Scalar(
                        PureExpr::Val(*carry_val),
                        *dtype,
                        Some(SymExpr::Param(*carry_val)),
                    ),
                );
            }
        }
        Ok(())
    }

    /// Structural classification of a `Stmt::For` work domain — zero op-name
    /// tables or family switches.
    fn classify_loop_domain(
        &self,
        parallel: bool,
        carries: &[(ValId, DType, PureExpr, PureExpr)],
        body_stmts: &[(StmtId, Stmt)],
    ) -> WorkDomainKind {
        if parallel {
            return WorkDomainKind::Parallel;
        }
        if carries.is_empty() {
            return WorkDomainKind::ControlLoop;
        }
        let mut written_tensors = HashSet::new();
        collect_written_tensors(body_stmts, &mut written_tensors);
        let mut carry_tainted: HashSet<ValId> = carries.iter().map(|&(v, _, _, _)| v).collect();
        self.propagate_carry_taint(body_stmts, &written_tensors, &mut carry_tainted);

        let mut has_contraction = false;
        let mut has_associative = false;
        let mut has_sequential = false;
        for &(carry_val, _, _, ref next_expr) in carries {
            let expanded = self.expand_shallow(next_expr);
            match &expanded {
                PureExpr::Fma { a, b, c, .. }
                    if !self.expr_refs_any_tainted(a, &carry_tainted)
                        && !self.expr_refs_any_tainted(b, &carry_tainted)
                        && self.is_linear_contraction_addend(
                            c,
                            carry_val,
                            &carry_tainted,
                            &mut HashSet::new(),
                        ) =>
                {
                    // A self-square `fma(x, x, acc)` is a 1D sum-of-squares norm
                    // reduction (`AssociativeReduce`), never a bilinear matrix
                    // contraction (`Contraction`).
                    if a == b {
                        has_associative = true;
                    } else {
                        has_contraction = true;
                    }
                }
                PureExpr::Binary {
                    op: PureBinaryOp::Add,
                    lhs,
                    rhs,
                    ..
                } => {
                    let (acc_side, term_side) = if self.is_carry_alias(lhs, carry_val) {
                        (lhs, rhs)
                    } else if self.is_carry_alias(rhs, carry_val) {
                        (rhs, lhs)
                    } else {
                        has_sequential = true;
                        continue;
                    };
                    let _ = acc_side;
                    if self.expr_refs_any_tainted(term_side, &carry_tainted) {
                        has_sequential = true;
                        continue;
                    }
                    let term = self.expand_shallow(term_side);
                    match term {
                        PureExpr::Binary {
                            op: PureBinaryOp::Mul,
                            lhs: ml,
                            rhs: mr,
                            ..
                        } if ml != mr => {
                            has_contraction = true;
                        }
                        PureExpr::Fma { a, b, .. } if a != b => {
                            has_contraction = true;
                        }
                        _ => {
                            has_associative = true;
                        }
                    }
                }
                PureExpr::Math {
                    op: PureMathOp::Max | PureMathOp::Min,
                    args,
                    ..
                } if args.len() == 2
                    && ((self.is_carry_alias(&args[0], carry_val)
                        && !self.expr_refs_any_tainted(&args[1], &carry_tainted))
                        || (self.is_carry_alias(&args[1], carry_val)
                            && !self.expr_refs_any_tainted(&args[0], &carry_tainted))) =>
                {
                    has_associative = true;
                }
                _ => {
                    has_sequential = true;
                }
            }
        }
        if has_sequential || stmts_have_side_effect(body_stmts) {
            WorkDomainKind::SequentialCarry
        } else if has_contraction {
            WorkDomainKind::Contraction
        } else if has_associative {
            WorkDomainKind::AssociativeReduce
        } else {
            WorkDomainKind::SequentialCarry
        }
    }

    /// Sound statement-level carry-taint propagation over every statement in a
    /// loop body: any value defined by `Let`, `DivRem`, `Load`, `If`, `For`,
    /// `While`, or `Atomic` that depends on a carry (or is not proven carry-free)
    /// is added to `tainted`.
    fn propagate_carry_taint(
        &self,
        stmts: &[(StmtId, Stmt)],
        written_tensors: &HashSet<TensorId>,
        tainted: &mut HashSet<ValId>,
    ) {
        for (_, stmt) in stmts {
            match stmt {
                Stmt::Let { dst, expr, .. } => {
                    if self.expr_refs_any_tainted(expr, tainted) {
                        tainted.insert(*dst);
                    }
                }
                Stmt::DivRem { dst, lhs, rhs, .. } => {
                    if self.expr_refs_any_tainted(lhs, tainted)
                        || self.expr_refs_any_tainted(rhs, tainted)
                    {
                        tainted.insert(*dst);
                    }
                }
                Stmt::Load {
                    dst,
                    tensor,
                    indices,
                    ..
                } => {
                    if written_tensors.contains(tensor)
                        || indices
                            .iter()
                            .any(|idx| self.expr_refs_any_tainted(idx, tainted))
                    {
                        tainted.insert(*dst);
                    }
                }
                Stmt::If {
                    cond,
                    then_block,
                    else_block,
                    joins,
                } => {
                    let cond_tainted = self.expr_refs_any_tainted(cond, tainted);
                    self.propagate_carry_taint(&then_block.stmts, written_tensors, tainted);
                    self.propagate_carry_taint(&else_block.stmts, written_tensors, tainted);
                    if cond_tainted {
                        collect_all_defined_vals(&then_block.stmts, tainted);
                        collect_all_defined_vals(&else_block.stmts, tainted);
                        for (param, _, _) in joins {
                            if let RegionParam::Scalar(v, _) = param {
                                tainted.insert(*v);
                            }
                        }
                    } else {
                        for (param, then_y, else_y) in joins {
                            if let RegionParam::Scalar(v, _) = param {
                                if self.region_value_refs_tainted(then_y, tainted)
                                    || self.region_value_refs_tainted(else_y, tainted)
                                {
                                    tainted.insert(*v);
                                }
                            }
                        }
                    }
                }
                Stmt::For { carries, body, .. } => {
                    for &(v, _, _, _) in carries {
                        tainted.insert(v);
                    }
                    collect_all_defined_vals(&body.stmts, tainted);
                }
                Stmt::While {
                    cond_block,
                    carries,
                    body,
                    ..
                } => {
                    for &(v, _, _, _) in carries {
                        tainted.insert(v);
                    }
                    collect_all_defined_vals(&cond_block.stmts, tainted);
                    collect_all_defined_vals(&body.stmts, tainted);
                }
                Stmt::Atomic { dst_val, .. } => {
                    tainted.insert(*dst_val);
                }
                Stmt::Store { .. }
                | Stmt::Repack { .. }
                | Stmt::Check { .. }
                | Stmt::Return { .. } => {}
            }
        }
    }

    fn region_value_refs_tainted(&self, rv: &RegionValue, tainted: &HashSet<ValId>) -> bool {
        match rv {
            RegionValue::Scalar(e, _) => self.expr_refs_any_tainted(e, tainted),
            RegionValue::Tensor(_) => false,
            RegionValue::Tuple(items) => items
                .iter()
                .any(|item| self.region_value_refs_tainted(item, tainted)),
        }
    }

    fn expr_refs_any_tainted(&self, expr: &PureExpr, tainted: &HashSet<ValId>) -> bool {
        let mut visited = HashSet::new();
        self.expr_refs_any_val_dag(expr, tainted, &mut visited)
    }

    fn expr_refs_any_val_dag(
        &self,
        expr: &PureExpr,
        targets: &HashSet<ValId>,
        visited: &mut HashSet<ValId>,
    ) -> bool {
        match expr {
            PureExpr::Val(v) => {
                if targets.contains(v) {
                    return true;
                }
                if !visited.insert(*v) {
                    return false;
                }
                self.val_def
                    .get(v)
                    .is_some_and(|def| self.expr_refs_any_val_dag(def, targets, visited))
            }
            PureExpr::Unary { arg, .. }
            | PureExpr::Cast { arg, .. }
            | PureExpr::Bitcast { arg, .. }
            | PureExpr::RoundTo { arg, .. } => self.expr_refs_any_val_dag(arg, targets, visited),
            PureExpr::Binary { lhs, rhs, .. } => {
                self.expr_refs_any_val_dag(lhs, targets, visited)
                    || self.expr_refs_any_val_dag(rhs, targets, visited)
            }
            PureExpr::Fma { a, b, c, .. } => {
                self.expr_refs_any_val_dag(a, targets, visited)
                    || self.expr_refs_any_val_dag(b, targets, visited)
                    || self.expr_refs_any_val_dag(c, targets, visited)
            }
            PureExpr::Math { args, .. } => args
                .iter()
                .any(|a| self.expr_refs_any_val_dag(a, targets, visited)),
            PureExpr::Select {
                cond,
                then_val,
                else_val,
                ..
            } => {
                self.expr_refs_any_val_dag(cond, targets, visited)
                    || self.expr_refs_any_val_dag(then_val, targets, visited)
                    || self.expr_refs_any_val_dag(else_val, targets, visited)
            }
            PureExpr::Const(_) | PureExpr::Axis(_) | PureExpr::Extent { .. } => false,
        }
    }

    fn is_carry_alias(&self, expr: &PureExpr, carry_val: ValId) -> bool {
        let mut cur = expr;
        let mut visited = HashSet::new();
        while let PureExpr::Val(v) = cur {
            if *v == carry_val {
                return true;
            }
            if !visited.insert(*v) {
                return false;
            }
            match self.val_def.get(v) {
                Some(def) => cur = def,
                None => return false,
            }
        }
        false
    }

    fn is_linear_contraction_addend(
        &self,
        expr: &PureExpr,
        carry_val: ValId,
        carry_tainted: &HashSet<ValId>,
        visited: &mut HashSet<ValId>,
    ) -> bool {
        match expr {
            PureExpr::Val(v) if *v == carry_val => true,
            PureExpr::Val(v) => {
                if !visited.insert(*v) {
                    return false;
                }
                self.val_def.get(v).is_some_and(|def| {
                    self.is_linear_contraction_addend(def, carry_val, carry_tainted, visited)
                })
            }
            PureExpr::Fma { a, b, c, .. } => {
                !self.expr_refs_any_tainted(a, carry_tainted)
                    && !self.expr_refs_any_tainted(b, carry_tainted)
                    && self.is_linear_contraction_addend(c, carry_val, carry_tainted, visited)
            }
            _ => false,
        }
    }

    fn expand_shallow(&self, expr: &PureExpr) -> PureExpr {
        match expr {
            PureExpr::Val(v) => self.val_def.get(v).cloned().unwrap_or_else(|| expr.clone()),
            _ => expr.clone(),
        }
    }

    // ========================================================================
    // View Index Resolution
    // ========================================================================

    fn resolve_indices(
        &mut self,
        binding: &TensorBinding,
        logical_indices: &[PureExpr],
        scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
    ) -> (TensorId, Vec<PureExpr>) {
        let mut coords = logical_indices.to_vec();
        for transform in binding.transforms.iter().rev() {
            coords = self.apply_view_transform(transform, &coords, scope, out);
        }
        (binding.base, coords)
    }

    fn apply_view_transform(
        &mut self,
        transform: &BoundViewTransform,
        coords: &[PureExpr],
        scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
    ) -> Vec<PureExpr> {
        match transform {
            BoundViewTransform::Slice { axes } => {
                let mut next = Vec::with_capacity(axes.len());
                let mut li = 0usize;
                for ax in axes {
                    match ax {
                        BoundSliceAxis::Point(p) => {
                            next.push(p.clone());
                        }
                        BoundSliceAxis::Range { start } => {
                            let c = coords[li].clone();
                            li += 1;
                            if let Some(s) = start {
                                next.push(PureExpr::Binary {
                                    op: PureBinaryOp::Add,
                                    lhs: Box::new(s.clone()),
                                    rhs: Box::new(c),
                                    dtype: DType::I32,
                                });
                            } else {
                                next.push(c);
                            }
                        }
                        BoundSliceAxis::Full => {
                            next.push(coords[li].clone());
                            li += 1;
                        }
                    }
                }
                next
            }
            BoundViewTransform::Transpose { permutation } => {
                let mut next = vec![PureExpr::Const(ReferenceScalar::I32(0)); permutation.len()];
                for (out_ax, &in_ax) in permutation.iter().enumerate() {
                    next[in_ax] = coords[out_ax].clone();
                }
                next
            }
            BoundViewTransform::Reshape {
                view_extents,
                inner_extents,
            } => {
                // Linearize `coords` under `view_extents`, then delinearize under `inner_extents`.
                // Promote the flat index arithmetic to `U64` whenever any reshaped extent
                // widened to `U64` (e.g. a product of two dynamic `I32` extents) so flat
                // index computation never overflows or panics on checked `I32` narrowing.
                let view_pure: Vec<(PureExpr, DType)> = view_extents
                    .iter()
                    .map(|ext| self.sym_to_pure(ext, scope, out))
                    .collect();
                let inner_pure: Vec<(PureExpr, DType)> = inner_extents
                    .iter()
                    .map(|ext| self.sym_to_pure(ext, scope, out))
                    .collect();
                let flat_dtype = if view_pure.iter().any(|(_, dt)| *dt == DType::U64)
                    || inner_pure.iter().any(|(_, dt)| *dt == DType::U64)
                {
                    DType::U64
                } else {
                    DType::I32
                };
                let mut flat = match flat_dtype {
                    DType::U64 => PureExpr::Const(ReferenceScalar::U64(0)),
                    _ => PureExpr::Const(ReferenceScalar::I32(0)),
                };
                for (c, (ext_p, ext_dt)) in coords.iter().zip(view_pure.into_iter()) {
                    let c_w = widen_sym_operand(c.clone(), DType::I32, flat_dtype);
                    let ext_w = widen_sym_operand(ext_p, ext_dt, flat_dtype);
                    flat = PureExpr::Binary {
                        op: PureBinaryOp::Add,
                        lhs: Box::new(PureExpr::Binary {
                            op: PureBinaryOp::Mul,
                            lhs: Box::new(flat),
                            rhs: Box::new(ext_w),
                            dtype: flat_dtype,
                        }),
                        rhs: Box::new(c_w),
                        dtype: flat_dtype,
                    };
                }
                let mut rem = self.emit_let_if_nontrivial(flat, flat_dtype, out);
                let mut next = vec![PureExpr::Const(ReferenceScalar::I32(0)); inner_pure.len()];
                for i in (0..inner_pure.len()).rev() {
                    if i == 0 {
                        next[0] = if flat_dtype == DType::I32 {
                            rem.clone()
                        } else {
                            PureExpr::Cast {
                                arg: Box::new(rem.clone()),
                                from: flat_dtype,
                                to: DType::I32,
                            }
                        };
                    } else {
                        let (ext_p, ext_dt) = inner_pure[i].clone();
                        let ext_w = widen_sym_operand(ext_p, ext_dt, flat_dtype);
                        let r = self.fresh_val();
                        self.emit(
                            Stmt::DivRem {
                                dst: r,
                                is_rem: true,
                                lhs: rem.clone(),
                                rhs: ext_w.clone(),
                                dtype: flat_dtype,
                            },
                            out,
                        );
                        let q = self.fresh_val();
                        self.emit(
                            Stmt::DivRem {
                                dst: q,
                                is_rem: false,
                                lhs: rem,
                                rhs: ext_w,
                                dtype: flat_dtype,
                            },
                            out,
                        );
                        next[i] = if flat_dtype == DType::I32 {
                            PureExpr::Val(r)
                        } else {
                            PureExpr::Cast {
                                arg: Box::new(PureExpr::Val(r)),
                                from: flat_dtype,
                                to: DType::I32,
                            }
                        };
                        rem = PureExpr::Val(q);
                    }
                }
                next
            }
        }
    }

    // ========================================================================
    // Scalar, Symbolic & Return Helpers
    // ========================================================================

    fn scalar_of(
        &self,
        func: &SemanticFunction,
        id: SemanticValueId,
        env: &FrameEnv,
    ) -> (PureExpr, DType) {
        env.scalars.get(&id).cloned().unwrap_or_else(|| {
            panic!(
                "lift invariant violation: missing scalar binding for SemanticValueId({id:?}) (type {:?})",
                func.value(id).ty
            )
        })
    }

    fn try_sym_of(&self, id: SemanticValueId, env: &FrameEnv) -> Option<SymExpr> {
        if let Some(s) = env.syms.get(&id) {
            return Some(s.clone());
        }
        if let Some((p, d)) = env.scalars.get(&id) {
            if d.is_int() {
                return try_pure_to_sym(p);
            }
        }
        None
    }

    fn sym_of(&self, func: &SemanticFunction, id: SemanticValueId, env: &FrameEnv) -> SymExpr {
        self.try_sym_of(id, env).unwrap_or_else(|| {
            panic!(
                "lift invariant violation: missing symbolic integer binding for SemanticValueId({id:?}) (type {:?})",
                func.value(id).ty
            )
        })
    }

    fn try_binary_sym(
        &self,
        op: BinaryOp,
        lhs_id: SemanticValueId,
        rhs_id: SemanticValueId,
        out_dtype: DType,
        is_index: bool,
        env: &FrameEnv,
    ) -> Option<SymExpr> {
        if !out_dtype.is_int() {
            return None;
        }
        let l = self.try_sym_of(lhs_id, env)?;
        let r = self.try_sym_of(rhs_id, env)?;
        let expr = match op {
            BinaryOp::Add => Some(SymExpr::Add(Box::new(l), Box::new(r))),
            BinaryOp::Sub => Some(SymExpr::Sub(Box::new(l), Box::new(r))),
            BinaryOp::Mul => Some(SymExpr::Mul(Box::new(l), Box::new(r))),
            BinaryOp::Div => Some(SymExpr::FloorDiv(Box::new(l), Box::new(r))),
            BinaryOp::Rem => Some(SymExpr::Sub(
                Box::new(l.clone()),
                Box::new(SymExpr::Mul(
                    Box::new(SymExpr::FloorDiv(Box::new(l), Box::new(r.clone()))),
                    Box::new(r),
                )),
            )),
            _ => None,
        }?;
        if is_index {
            return Some(expr.simplify());
        }
        match out_dtype {
            // Fixed-width U32/I32 arithmetic wraps modulo 2^32, whereas untyped
            // `SymExpr::simplify()` assumes unbounded integers and would cancel
            // e.g. `(P * 16) / P` to `16` even when `P = 2^28` wraps to `0`.
            // Keep non-constant U32/I32 `Div`/`Rem` bound to their typed runtime
            // `DivRem` SSA `ValId` (`SymExpr::Param`) so no downstream `.simplify()`
            // can cancel across a wrapping numerator; use `simplify_u32_exact()`
            // for `U32` and preserve raw `expr` for `I32` on `Add`/`Sub`/`Mul`.
            DType::U32 if matches!(op, BinaryOp::Div | BinaryOp::Rem) => {
                match expr.simplify_u32_exact() {
                    c @ SymExpr::Const(_) => Some(c),
                    _ => None,
                }
            }
            DType::I32 if matches!(op, BinaryOp::Div | BinaryOp::Rem) => {
                match expr.simplify_u32_exact() {
                    SymExpr::Const(v) if (0..=i64::from(i32::MAX)).contains(&v) => {
                        Some(SymExpr::Const(v))
                    }
                    _ => None,
                }
            }
            DType::U32 => Some(expr.simplify_u32_exact()),
            DType::I32 => Some(expr),
            _ => Some(expr.simplify()),
        }
    }

    fn lower_scalar_ref(
        &mut self,
        func: &SemanticFunction,
        sr: &ScalarRef,
        env: &FrameEnv,
        scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
    ) -> PureExpr {
        match sr {
            ScalarRef::Static(nat) => self.lower_any_pure(AnyExpr::Nat(*nat), env, scope, out),
            ScalarRef::Value(id) => self.scalar_of(func, *id, env).0,
        }
    }

    fn lower_nat(&self, expr: NatExpr, env: &FrameEnv) -> SymExpr {
        self.lower_any_sym(AnyExpr::Nat(expr), env).simplify()
    }

    fn lower_int(&self, expr: IntExpr, env: &FrameEnv) -> SymExpr {
        self.lower_any_sym(AnyExpr::Int(expr), env).simplify()
    }

    fn lower_any_sym(&self, expr: AnyExpr, env: &FrameEnv) -> SymExpr {
        match self.arena.view(expr) {
            NodeView::NatConst(v) => SymExpr::Const(
                i64::try_from(v).expect("lift invariant violation: NatConst exceeds i64::MAX"),
            ),
            NodeView::IntConst(v) => SymExpr::Const(v),
            NodeView::BoolConst(b) => SymExpr::Const(i64::from(b)),
            NodeView::ScalarConst { dtype, bits } => {
                assert!(
                    dtype.is_int(),
                    "lift invariant violation: non-integer ScalarConst({dtype:?}) in symbolic expression"
                );
                SymExpr::Const(bits as i64)
            }
            NodeView::Symbol(sym) => {
                if let Some((s, _)) = self.symbol_map.get(&sym) {
                    return s.clone();
                }
                match self.arena.symbol_kind(sym) {
                    SymbolKind::LoopBinder(lb) => self
                        .binder_map
                        .get(&lb)
                        .map(|&a| SymExpr::Axis(a))
                        .unwrap_or_else(|| {
                            panic!(
                                "lift invariant violation: unbound LoopBinder({lb:?}) in symbolic expression"
                            )
                        }),
                    SymbolKind::RuntimeValue(sv) => env
                        .runtime_syms
                        .get(&sv)
                        .map(|(_, s, _)| s.clone())
                        .or_else(|| env.syms.get(&sv).cloned())
                        .unwrap_or_else(|| {
                            panic!(
                                "lift invariant violation: unbound RuntimeValue({sv:?}) in symbolic expression"
                            )
                        }),
                    kind => panic!(
                        "lift invariant violation: unsupported symbol kind {kind:?} ({sym:?}) in symbolic expression"
                    ),
                }
            }
            NodeView::Unary { op, operand } => match op {
                ExprUnaryOp::IntFromNat | ExprUnaryOp::NatFromInt | ExprUnaryOp::IntFromScalar => {
                    self.lower_any_sym(operand, env)
                }
                ExprUnaryOp::Not | ExprUnaryOp::ScalarIntegerDefined => panic!(
                    "lift invariant violation: unsupported unary op {op:?} in symbolic expression"
                ),
            },
            NodeView::Binary { op, lhs, rhs } => {
                let l = self.lower_any_sym(lhs, env);
                let r = self.lower_any_sym(rhs, env);
                match op {
                    ExprBinaryOp::Add => SymExpr::Add(Box::new(l), Box::new(r)),
                    ExprBinaryOp::Sub => SymExpr::Sub(Box::new(l), Box::new(r)),
                    ExprBinaryOp::Mul => SymExpr::Mul(Box::new(l), Box::new(r)),
                    ExprBinaryOp::Div => SymExpr::FloorDiv(Box::new(l), Box::new(r)),
                    ExprBinaryOp::CeilDiv => SymExpr::CeilDiv(Box::new(l), Box::new(r)),
                    ExprBinaryOp::Rem => SymExpr::Sub(
                        Box::new(l.clone()),
                        Box::new(SymExpr::Mul(
                            Box::new(SymExpr::FloorDiv(Box::new(l), Box::new(r.clone()))),
                            Box::new(r),
                        )),
                    ),
                    ExprBinaryOp::Max => SymExpr::Max(Box::new(l), Box::new(r)),
                    ExprBinaryOp::Min => SymExpr::Min(Box::new(l), Box::new(r)),
                    ExprBinaryOp::AlignUp => SymExpr::Mul(
                        Box::new(SymExpr::CeilDiv(Box::new(l), Box::new(r.clone()))),
                        Box::new(r),
                    ),
                    ExprBinaryOp::And
                    | ExprBinaryOp::Or
                    | ExprBinaryOp::Implies
                    | ExprBinaryOp::Iff => panic!(
                        "lift invariant violation: boolean binary op {op:?} in symbolic integer expression"
                    ),
                }
            }
            NodeView::Nary { op, operands } => match op {
                NaryOp::Product => operands
                    .iter()
                    .map(|&o| self.lower_any_sym(o, env))
                    .reduce(|a, b| SymExpr::Mul(Box::new(a), Box::new(b)))
                    .unwrap_or(SymExpr::Const(1)),
                other => panic!(
                    "lift invariant violation: unsupported n-ary op {other:?} in symbolic expression"
                ),
            },
            NodeView::Select {
                cond,
                then,
                otherwise,
            } => match self.arena.view(AnyExpr::Bool(cond)) {
                NodeView::BoolConst(true) => self.lower_any_sym(then, env),
                NodeView::BoolConst(false) => self.lower_any_sym(otherwise, env),
                _ => panic!(
                    "lift invariant violation: non-constant Select in symbolic expression cannot be lowered to SymExpr"
                ),
            },
            other => panic!(
                "lift invariant violation: unsupported expression node {other:?} in symbolic expression"
            ),
        }
    }

    fn lower_any_pure(
        &mut self,
        expr: AnyExpr,
        env: &FrameEnv,
        scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
    ) -> PureExpr {
        let result = self.lower_any_pure_inner(expr, env, scope, out);
        if matches!(expr, AnyExpr::Nat(_)) {
            self.record_nonneg_pure(&result);
        }
        result
    }

    fn lower_any_pure_inner(
        &mut self,
        expr: AnyExpr,
        env: &FrameEnv,
        scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
    ) -> PureExpr {
        match self.arena.view(expr) {
            NodeView::NatConst(v) => {
                if let Ok(v32) = i32::try_from(v) {
                    PureExpr::Const(ReferenceScalar::I32(v32))
                } else {
                    PureExpr::Const(ReferenceScalar::U64(v))
                }
            }
            NodeView::IntConst(v) => {
                if let Ok(v32) = i32::try_from(v) {
                    PureExpr::Const(ReferenceScalar::I32(v32))
                } else if let Ok(v64) = u64::try_from(v) {
                    PureExpr::Const(ReferenceScalar::U64(v64))
                } else {
                    panic!(
                        "lift invariant violation: integer constant {v} out of representable i32/u64 range"
                    )
                }
            }
            NodeView::BoolConst(b) => PureExpr::Const(ReferenceScalar::Bool(b)),
            NodeView::ScalarConst { dtype, bits } => {
                PureExpr::Const(ReferenceScalar::from_bits(dtype, bits))
            }
            NodeView::Symbol(sym) => {
                if let Some((s, _)) = self.symbol_map.get(&sym).cloned() {
                    return self.sym_to_pure(&s, scope, out).0;
                }
                match self.arena.symbol_kind(sym) {
                    SymbolKind::LoopBinder(lb) => self
                        .binder_map
                        .get(&lb)
                        .map(|&a| PureExpr::Axis(a))
                        .unwrap_or_else(|| {
                            panic!(
                                "lift invariant violation: unbound LoopBinder({lb:?}) in pure expression"
                            )
                        }),
                    SymbolKind::RuntimeValue(sv) => env
                        .runtime_syms
                        .get(&sv)
                        .map(|(p, _, _)| p.clone())
                        .or_else(|| env.scalars.get(&sv).map(|(p, _)| p.clone()))
                        .unwrap_or_else(|| {
                            panic!(
                                "lift invariant violation: unbound RuntimeValue({sv:?}) in pure expression"
                            )
                        }),
                    kind => panic!(
                        "lift invariant violation: unsupported symbol kind {kind:?} ({sym:?}) in pure expression"
                    ),
                }
            }
            NodeView::Unary { op, operand } => match op {
                ExprUnaryOp::IntFromNat | ExprUnaryOp::NatFromInt | ExprUnaryOp::IntFromScalar => {
                    self.lower_any_pure(operand, env, scope, out)
                }
                ExprUnaryOp::Not => PureExpr::Unary {
                    op: UnaryOp::Not,
                    arg: Box::new(self.lower_any_pure(operand, env, scope, out)),
                    dtype: DType::Bool,
                },
                ExprUnaryOp::ScalarIntegerDefined => panic!(
                    "lift invariant violation: unsupported unary op ScalarIntegerDefined in pure expression"
                ),
            },
            NodeView::Binary { op, lhs, rhs } => {
                let l = self.lower_any_pure(lhs, env, scope, out);
                let r = self.lower_any_pure(rhs, env, scope, out);
                match op {
                    ExprBinaryOp::Add => PureExpr::Binary {
                        op: PureBinaryOp::Add,
                        lhs: Box::new(l),
                        rhs: Box::new(r),
                        dtype: DType::I32,
                    },
                    ExprBinaryOp::Sub => PureExpr::Binary {
                        op: PureBinaryOp::Sub,
                        lhs: Box::new(l),
                        rhs: Box::new(r),
                        dtype: DType::I32,
                    },
                    ExprBinaryOp::Mul => PureExpr::Binary {
                        op: PureBinaryOp::Mul,
                        lhs: Box::new(l),
                        rhs: Box::new(r),
                        dtype: DType::I32,
                    },
                    ExprBinaryOp::Div | ExprBinaryOp::Rem => {
                        let dst = self.fresh_val();
                        self.emit(
                            Stmt::DivRem {
                                dst,
                                is_rem: matches!(op, ExprBinaryOp::Rem),
                                lhs: l,
                                rhs: r,
                                dtype: DType::I32,
                            },
                            out,
                        );
                        PureExpr::Val(dst)
                    }
                    ExprBinaryOp::CeilDiv => {
                        // (l + r - 1) / r
                        let num = PureExpr::Binary {
                            op: PureBinaryOp::Sub,
                            lhs: Box::new(PureExpr::Binary {
                                op: PureBinaryOp::Add,
                                lhs: Box::new(l),
                                rhs: Box::new(r.clone()),
                                dtype: DType::I32,
                            }),
                            rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(1))),
                            dtype: DType::I32,
                        };
                        let dst = self.fresh_val();
                        self.emit(
                            Stmt::DivRem {
                                dst,
                                is_rem: false,
                                lhs: num,
                                rhs: r,
                                dtype: DType::I32,
                            },
                            out,
                        );
                        PureExpr::Val(dst)
                    }
                    ExprBinaryOp::Min => PureExpr::Binary {
                        op: PureBinaryOp::Min,
                        lhs: Box::new(l),
                        rhs: Box::new(r),
                        dtype: DType::I32,
                    },
                    ExprBinaryOp::Max => PureExpr::Binary {
                        op: PureBinaryOp::Max,
                        lhs: Box::new(l),
                        rhs: Box::new(r),
                        dtype: DType::I32,
                    },
                    ExprBinaryOp::AlignUp => {
                        let num = PureExpr::Binary {
                            op: PureBinaryOp::Sub,
                            lhs: Box::new(PureExpr::Binary {
                                op: PureBinaryOp::Add,
                                lhs: Box::new(l),
                                rhs: Box::new(r.clone()),
                                dtype: DType::I32,
                            }),
                            rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(1))),
                            dtype: DType::I32,
                        };
                        let q = self.fresh_val();
                        self.emit(
                            Stmt::DivRem {
                                dst: q,
                                is_rem: false,
                                lhs: num,
                                rhs: r.clone(),
                                dtype: DType::I32,
                            },
                            out,
                        );
                        PureExpr::Binary {
                            op: PureBinaryOp::Mul,
                            lhs: Box::new(PureExpr::Val(q)),
                            rhs: Box::new(r),
                            dtype: DType::I32,
                        }
                    }
                    ExprBinaryOp::And => PureExpr::Binary {
                        op: PureBinaryOp::LogicalAnd,
                        lhs: Box::new(l),
                        rhs: Box::new(r),
                        dtype: DType::Bool,
                    },
                    ExprBinaryOp::Or => PureExpr::Binary {
                        op: PureBinaryOp::LogicalOr,
                        lhs: Box::new(l),
                        rhs: Box::new(r),
                        dtype: DType::Bool,
                    },
                    ExprBinaryOp::Implies => PureExpr::Binary {
                        op: PureBinaryOp::LogicalOr,
                        lhs: Box::new(PureExpr::Unary {
                            op: UnaryOp::Not,
                            arg: Box::new(l),
                            dtype: DType::Bool,
                        }),
                        rhs: Box::new(r),
                        dtype: DType::Bool,
                    },
                    ExprBinaryOp::Iff => PureExpr::Binary {
                        op: PureBinaryOp::Eq,
                        lhs: Box::new(l),
                        rhs: Box::new(r),
                        dtype: DType::Bool,
                    },
                }
            }
            NodeView::Cmp { op, lhs, rhs } => {
                let l = self.lower_any_pure(lhs, env, scope, out);
                let r = self.lower_any_pure(rhs, env, scope, out);
                let pop = match op {
                    CmpOp::Eq => PureBinaryOp::Eq,
                    CmpOp::Ne => PureBinaryOp::Ne,
                    CmpOp::Lt => PureBinaryOp::Lt,
                    CmpOp::Le => PureBinaryOp::Le,
                    CmpOp::Gt => PureBinaryOp::Gt,
                    CmpOp::Ge => PureBinaryOp::Ge,
                };
                PureExpr::Binary {
                    op: pop,
                    lhs: Box::new(l),
                    rhs: Box::new(r),
                    dtype: DType::Bool,
                }
            }
            NodeView::Select {
                cond,
                then,
                otherwise,
            } => {
                let c = self.lower_any_pure(AnyExpr::Bool(cond), env, scope, out);
                let t = self.lower_any_pure(then, env, scope, out);
                let e = self.lower_any_pure(otherwise, env, scope, out);
                PureExpr::Select {
                    cond: Box::new(c),
                    then_val: Box::new(t),
                    else_val: Box::new(e),
                    dtype: DType::I32,
                }
            }
            NodeView::Nary { op, operands } => match op {
                NaryOp::Product => operands
                    .iter()
                    .map(|&o| self.lower_any_pure(o, env, scope, out))
                    .reduce(|a, b| PureExpr::Binary {
                        op: PureBinaryOp::Mul,
                        lhs: Box::new(a),
                        rhs: Box::new(b),
                        dtype: DType::I32,
                    })
                    .unwrap_or(PureExpr::Const(ReferenceScalar::I32(1))),
                NaryOp::All => operands
                    .iter()
                    .map(|&o| self.lower_any_pure(o, env, scope, out))
                    .reduce(|a, b| PureExpr::Binary {
                        op: PureBinaryOp::LogicalAnd,
                        lhs: Box::new(a),
                        rhs: Box::new(b),
                        dtype: DType::Bool,
                    })
                    .unwrap_or(PureExpr::Const(ReferenceScalar::Bool(true))),
                NaryOp::Any => operands
                    .iter()
                    .map(|&o| self.lower_any_pure(o, env, scope, out))
                    .reduce(|a, b| PureExpr::Binary {
                        op: PureBinaryOp::LogicalOr,
                        lhs: Box::new(a),
                        rhs: Box::new(b),
                        dtype: DType::Bool,
                    })
                    .unwrap_or(PureExpr::Const(ReferenceScalar::Bool(false))),
                NaryOp::DurationAdd => panic!(
                    "lift invariant violation: unsupported NaryOp::DurationAdd in pure expression"
                ),
            },
            NodeView::In { operand, values } => {
                let val = self.lower_any_pure(operand, env, scope, out);
                let val_dtype = self.infer_pure_dtype(&val, env);
                lower_in_membership(val, val_dtype, values)
            }
            other => panic!(
                "lift invariant violation: unsupported expression node {other:?} in pure expression"
            ),
        }
    }

    fn record_nonneg_pure(&mut self, expr: &PureExpr) {
        let mut cur = expr;
        while let PureExpr::Cast { arg, .. } = cur {
            cur = arg;
        }
        if let PureExpr::Val(v) = cur {
            self.nonneg_vals.insert(*v);
        }
    }

    fn sym_to_pure(
        &mut self,
        sym: &SymExpr,
        _scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
    ) -> (PureExpr, DType) {
        let param_dtypes = self.val_dtypes.clone();
        sym_to_pure_typed(sym, &param_dtypes, &mut |lhs, rhs, dtype| {
            let dst = self.fresh_val();
            self.emit(
                Stmt::DivRem {
                    dst,
                    is_rem: false,
                    lhs,
                    rhs,
                    dtype,
                },
                out,
            );
            dst
        })
    }

    fn infer_pure_dtype(&self, expr: &PureExpr, env: &FrameEnv) -> DType {
        match expr {
            PureExpr::Const(c) => c.dtype(),
            PureExpr::Axis(_) | PureExpr::Extent { .. } => DType::I32,
            PureExpr::Unary { dtype, .. }
            | PureExpr::Math { dtype, .. }
            | PureExpr::Binary { dtype, .. }
            | PureExpr::Fma { dtype, .. }
            | PureExpr::Select { dtype, .. }
            | PureExpr::RoundTo { dtype, .. } => *dtype,
            PureExpr::Cast { to, .. } | PureExpr::Bitcast { to, .. } => *to,
            PureExpr::Val(vid) => {
                for (p, _, dt) in env.runtime_syms.values() {
                    if matches!(p, PureExpr::Val(v) if v == vid) {
                        return *dt;
                    }
                }
                for (p, dt) in env.scalars.values() {
                    if matches!(p, PureExpr::Val(v) if v == vid) {
                        return *dt;
                    }
                }
                if let Some(def) = self.val_def.get(vid) {
                    return self.infer_pure_dtype(def, env);
                }
                DType::I32
            }
        }
    }

    fn materialize_tensor_value(
        &mut self,
        tv: &TensorValue,
        scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
    ) -> TensorBinding {
        match tv {
            TensorValue::Materialized(tb) => tb.clone(),
            TensorValue::Lazy(id) => {
                let (repr, extents) = {
                    let lt = &self.lazy_arena[id.0 as usize];
                    (lt.repr, lt.extents.clone())
                };
                let out_tid = self.alloc_scratch_tensor(repr, extents.clone(), scope);
                let dst = TensorBinding::identity(out_tid, extents);
                self.emit_parallel_store_lazy(tv, &dst, None, scope, out);
                dst
            }
        }
    }

    fn materialize_to_tid(
        &mut self,
        tv: &TensorValue,
        scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
    ) -> TensorId {
        match tv {
            TensorValue::Materialized(tb) => self.materialize_binding(tb, scope, out),
            TensorValue::Lazy(_) => self.materialize_tensor_value(tv, scope, out).base,
        }
    }

    fn flush_lazies_referencing(
        &mut self,
        mutated_tids: &HashSet<TensorId>,
        env: &mut FrameEnv,
        remaining_uses: &HashMap<SemanticValueId, usize>,
        scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
    ) {
        let mut to_flush: Vec<SemanticValueId> = env
            .tensors
            .iter()
            .filter_map(|(&sv, tv)| {
                if remaining_uses.get(&sv).copied().unwrap_or(0) == 0 {
                    return None;
                }
                if matches!(tv, TensorValue::Lazy(_))
                    && mutated_tids
                        .iter()
                        .any(|&tid| tv.references_tensor(tid, &self.lazy_arena))
                {
                    Some(sv)
                } else {
                    None
                }
            })
            .collect();
        to_flush.sort_by_key(|sv| sv.index());
        for sv in to_flush {
            if let Some(tv) = env.tensors.get(&sv).cloned() {
                let tb = self.materialize_tensor_value(&tv, scope, out);
                env.tensors.insert(sv, TensorValue::Materialized(tb));
            }
        }

        // Also flush any live tuple holding a lazy tensor referencing `mutated_tids`.
        let mut tuple_keys: Vec<SemanticValueId> = env
            .tuples
            .iter()
            .filter_map(|(&sv, items)| {
                if remaining_uses.get(&sv).copied().unwrap_or(0) == 0 {
                    return None;
                }
                if items
                    .iter()
                    .any(|v| lifted_value_has_lazy_ref(v, mutated_tids, &self.lazy_arena))
                {
                    Some(sv)
                } else {
                    None
                }
            })
            .collect();
        tuple_keys.sort_by_key(|sv| sv.index());
        for sv in tuple_keys {
            if let Some(items) = env.tuples.get(&sv).cloned() {
                let flushed: Vec<LiftedValue> = items
                    .into_iter()
                    .map(|v| self.flush_lifted_value(v, mutated_tids, scope, out))
                    .collect();
                env.tuples.insert(sv, flushed);
            }
        }
    }

    fn flush_lifted_value(
        &mut self,
        val: LiftedValue,
        mutated_tids: &HashSet<TensorId>,
        scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
    ) -> LiftedValue {
        match val {
            LiftedValue::Tensor(tv)
                if matches!(tv, TensorValue::Lazy(_))
                    && mutated_tids
                        .iter()
                        .any(|&tid| tv.references_tensor(tid, &self.lazy_arena)) =>
            {
                let tb = self.materialize_tensor_value(&tv, scope, out);
                LiftedValue::Tensor(TensorValue::Materialized(tb))
            }
            LiftedValue::Tuple(items) => LiftedValue::Tuple(
                items
                    .into_iter()
                    .map(|item| self.flush_lifted_value(item, mutated_tids, scope, out))
                    .collect(),
            ),
            other => other,
        }
    }

    fn collect_mutated_tids_in_call(
        &self,
        callee: &SemanticFunction,
        inputs: &[SemanticValueId],
        caller_env: &FrameEnv,
        out: &mut HashSet<TensorId>,
    ) {
        let caller_bases = env_tensor_bases(caller_env, &self.lazy_arena);
        let mut callee_bases = HashMap::new();
        for (param, &arg_id) in callee.parameters().iter().zip(inputs) {
            if let Some(s) = caller_bases.get(&arg_id) {
                callee_bases.insert(param.value, s.clone());
            }
        }
        self.collect_mutated_tids_in_region(callee, callee.root(), &mut callee_bases, out);
    }

    fn collect_mutated_tids_in_region(
        &self,
        func: &SemanticFunction,
        region_id: RegionId,
        local_bases: &mut HashMap<SemanticValueId, HashSet<TensorId>>,
        out: &mut HashSet<TensorId>,
    ) {
        for (_node_id, node) in func.nodes(region_id) {
            match node.view() {
                SemanticNodeView::View { base, output, .. } => {
                    if let Some(s) = local_bases.get(&base).cloned() {
                        local_bases.insert(output, s);
                    }
                }
                SemanticNodeView::ElementWrite { place, output, .. } => {
                    if let Some(s) = local_bases.get(&place).cloned() {
                        out.extend(s.iter().copied());
                        local_bases.insert(output, s);
                    }
                }
                SemanticNodeView::Store {
                    destination,
                    output,
                    ..
                } => {
                    if let Some(s) = local_bases.get(&destination).cloned() {
                        out.extend(s.iter().copied());
                        local_bases.insert(output, s);
                    }
                }
                SemanticNodeView::Atomic {
                    op, place, output, ..
                } => {
                    if let Some(s) = local_bases.get(&place).cloned() {
                        if op != AtomicOp::LoadAcquireU64 {
                            out.extend(s.iter().copied());
                        }
                        local_bases.insert(output, s);
                    }
                }
                SemanticNodeView::TuplePack { inputs, output } => {
                    let mut union = HashSet::new();
                    for &id in inputs {
                        if let Some(s) = local_bases.get(&id) {
                            union.extend(s.iter().copied());
                        }
                    }
                    if !union.is_empty() {
                        local_bases.insert(output, union);
                    }
                }
                SemanticNodeView::TupleGet { tuple, output, .. } => {
                    if let Some(s) = local_bases.get(&tuple).cloned() {
                        local_bases.insert(output, s);
                    }
                }
                SemanticNodeView::Primitive {
                    primitive: PrimitiveId::Select,
                    inputs,
                    output,
                } => {
                    let mut union = HashSet::new();
                    for &id in &inputs[1..] {
                        if let Some(s) = local_bases.get(&id) {
                            union.extend(s.iter().copied());
                        }
                    }
                    if !union.is_empty() {
                        local_bases.insert(output, union);
                    }
                }
                SemanticNodeView::If {
                    captures,
                    outputs,
                    then,
                    otherwise,
                    ..
                } => {
                    let mut then_bases = local_bases.clone();
                    for (&p, &cap) in func.region(then).parameters().iter().zip(captures) {
                        if let Some(s) = local_bases.get(&cap) {
                            then_bases.insert(p, s.clone());
                        }
                    }
                    self.collect_mutated_tids_in_region(func, then, &mut then_bases, out);

                    let mut else_bases = local_bases.clone();
                    for (&p, &cap) in func.region(otherwise).parameters().iter().zip(captures) {
                        if let Some(s) = local_bases.get(&cap) {
                            else_bases.insert(p, s.clone());
                        }
                    }
                    self.collect_mutated_tids_in_region(func, otherwise, &mut else_bases, out);

                    for ((&out_id, &t_res), &e_res) in outputs
                        .iter()
                        .zip(func.region(then).results().iter())
                        .zip(func.region(otherwise).results().iter())
                    {
                        let mut union = HashSet::new();
                        if let Some(s) = then_bases.get(&t_res) {
                            union.extend(s.iter().copied());
                        }
                        if let Some(s) = else_bases.get(&e_res) {
                            union.extend(s.iter().copied());
                        }
                        if !union.is_empty() {
                            local_bases.insert(out_id, union);
                        }
                    }
                }
                SemanticNodeView::Loop {
                    captures,
                    outputs,
                    body,
                    carries,
                    ..
                } => {
                    let carry_by_param: HashMap<SemanticValueId, &seismic_lang::entry::Carry> =
                        carries.iter().map(|c| (c.parameter, c)).collect();
                    let mut body_bases = local_bases.clone();
                    for (&p, &cap) in func.region(body).parameters()[1..].iter().zip(captures) {
                        let src = carry_by_param.get(&p).map_or(cap, |c| c.initial);
                        if let Some(s) = local_bases.get(&src) {
                            body_bases.insert(p, s.clone());
                        }
                    }
                    self.collect_mutated_tids_in_region(func, body, &mut body_bases, out);
                    for (&out_id, carry) in outputs.iter().zip(carries) {
                        let mut union = HashSet::new();
                        if let Some(s) = body_bases.get(&carry.yielded) {
                            union.extend(s.iter().copied());
                        }
                        if let Some(s) = local_bases.get(&carry.initial) {
                            union.extend(s.iter().copied());
                        }
                        if !union.is_empty() {
                            local_bases.insert(out_id, union);
                        }
                    }
                }
                SemanticNodeView::Call {
                    family,
                    inputs,
                    outputs,
                } => {
                    let callee = self
                        .program
                        .function(self.program.family(family).reference().function());
                    let mut callee_bases = HashMap::new();
                    for (param, &arg_id) in callee.parameters().iter().zip(inputs) {
                        if let Some(s) = local_bases.get(&arg_id) {
                            callee_bases.insert(param.value, s.clone());
                        }
                    }
                    self.collect_mutated_tids_in_region(
                        callee,
                        callee.root(),
                        &mut callee_bases,
                        out,
                    );
                    for (&out_id, &res_id) in outputs.iter().zip(callee.results()) {
                        if let Some(s) = callee_bases.get(&res_id) {
                            local_bases.insert(out_id, s.clone());
                        }
                    }
                }
                _ => {}
            }
        }
    }

    fn materialize_binding(
        &mut self,
        tb: &TensorBinding,
        scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
    ) -> TensorId {
        if tb.transforms.is_empty() {
            return tb.base;
        }
        let repr = self.tensors[tb.base.0 as usize].view.repr;
        let extents = tb.extents.clone();
        let dst_tid = self.alloc_scratch_tensor(repr, extents.clone(), scope);
        let dst_binding = TensorBinding::identity(dst_tid, extents);
        self.emit_parallel_copy(tb, &dst_binding, None, scope, out);
        dst_tid
    }

    fn lifted_to_region_value(
        &mut self,
        val: &LiftedValue,
        scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
    ) -> RegionValue {
        match val {
            LiftedValue::Scalar(p, d, _) => RegionValue::Scalar(p.clone(), *d),
            LiftedValue::Tensor(tv) => {
                let tid = self.materialize_to_tid(tv, scope, out);
                RegionValue::Tensor(tid)
            }
            LiftedValue::Tuple(items) => RegionValue::Tuple(
                items
                    .iter()
                    .map(|item| self.lifted_to_region_value(item, scope, out))
                    .collect(),
            ),
            LiftedValue::Range((sp, _), (ep, _)) => RegionValue::Tuple(vec![
                RegionValue::Scalar(sp.clone(), DType::I32),
                RegionValue::Scalar(ep.clone(), DType::I32),
            ]),
        }
    }

    fn value_to_region_value(
        &mut self,
        func: &SemanticFunction,
        id: SemanticValueId,
        env: &FrameEnv,
        scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
    ) -> RegionValue {
        if let Some(items) = env.tuples.get(&id).cloned() {
            return RegionValue::Tuple(
                items
                    .iter()
                    .map(|item| self.lifted_to_region_value(item, scope, out))
                    .collect(),
            );
        }
        if let Some(tv) = env.tensors.get(&id).cloned() {
            let tid = self.materialize_to_tid(&tv, scope, out);
            return RegionValue::Tensor(tid);
        }
        let (p, d) = self.scalar_of(func, id, env);
        RegionValue::Scalar(p, d)
    }

    fn build_return_value(
        &mut self,
        func: &SemanticFunction,
        results: &[SemanticValueId],
        env: &FrameEnv,
        scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
    ) -> RegionValue {
        match results {
            [] => RegionValue::Tuple(vec![]),
            [single] => self.value_to_region_value(func, *single, env, scope, out),
            many => RegionValue::Tuple(
                many.iter()
                    .map(|&id| self.value_to_region_value(func, id, env, scope, out))
                    .collect(),
            ),
        }
    }

    fn mark_output_tensors(&mut self, rv: &RegionValue) {
        match rv {
            RegionValue::Tensor(tid) => {
                let decl = &mut self.tensors[tid.0 as usize];
                if decl.role == TensorRole::Scratch {
                    decl.role = TensorRole::Output;
                }
            }
            RegionValue::Tuple(items) => {
                for item in items {
                    self.mark_output_tensors(item);
                }
            }
            RegionValue::Scalar(_, _) => {}
        }
    }
}

fn lifted_value_has_lazy_ref(
    val: &LiftedValue,
    mutated_tids: &HashSet<TensorId>,
    lazy_arena: &[LazyTensorNode],
) -> bool {
    match val {
        LiftedValue::Tensor(tv) => {
            matches!(tv, TensorValue::Lazy(_))
                && mutated_tids
                    .iter()
                    .any(|&tid| tv.references_tensor(tid, lazy_arena))
        }
        LiftedValue::Tuple(items) => items
            .iter()
            .any(|item| lifted_value_has_lazy_ref(item, mutated_tids, lazy_arena)),
        _ => false,
    }
}

fn collect_lifted_value_tids(
    val: &LiftedValue,
    lazy_arena: &[LazyTensorNode],
    out: &mut HashSet<TensorId>,
) {
    match val {
        LiftedValue::Tensor(tv) => tv.collect_referenced_tids(lazy_arena, out),
        LiftedValue::Tuple(items) => {
            for item in items {
                collect_lifted_value_tids(item, lazy_arena, out);
            }
        }
        _ => {}
    }
}

fn env_tensor_bases(
    env: &FrameEnv,
    lazy_arena: &[LazyTensorNode],
) -> HashMap<SemanticValueId, HashSet<TensorId>> {
    let mut map = HashMap::new();
    for (&sv, tv) in &env.tensors {
        let mut s = HashSet::new();
        tv.collect_referenced_tids(lazy_arena, &mut s);
        map.insert(sv, s);
    }
    for (&sv, items) in &env.tuples {
        let mut s = HashSet::new();
        for item in items {
            collect_lifted_value_tids(item, lazy_arena, &mut s);
        }
        if !s.is_empty() {
            map.insert(sv, s);
        }
    }
    map
}

fn for_each_node_input(view: &SemanticNodeView<'_>, f: &mut impl FnMut(SemanticValueId)) {
    match view {
        SemanticNodeView::Primitive { inputs, .. }
        | SemanticNodeView::Elementwise { inputs, .. }
        | SemanticNodeView::Call { inputs, .. }
        | SemanticNodeView::TuplePack { inputs, .. } => {
            for &id in *inputs {
                f(id);
            }
        }
        SemanticNodeView::Reduce { input, .. }
        | SemanticNodeView::Copy { input, .. } => f(*input),
        SemanticNodeView::RepresentationConvert { input, lead, .. } => {
            f(*input);
            if let Some(lead) = lead {
                f(*lead);
            }
        }
        SemanticNodeView::Alloc { extents, .. } => {
            for &e in *extents {
                f(e);
            }
        }
        SemanticNodeView::Fill { like, .. } => f(*like),
        SemanticNodeView::View {
            base,
            extents,
            transform,
            ..
        } => {
            f(*base);
            for &e in *extents {
                f(e);
            }
            if let ViewTransform::Slice { axes } = transform {
                for ax in axes {
                    match ax {
                        SliceAxis::Point { value, .. } => {
                            if let ScalarRef::Value(id) = *value {
                                f(id);
                            }
                        }
                        SliceAxis::Range { start, .. } => {
                            if let Some(ScalarRef::Value(id)) = *start {
                                f(id);
                            }
                        }
                        SliceAxis::Full => {}
                    }
                }
            }
        }
        SemanticNodeView::ElementRead { place, indices, .. } => {
            f(*place);
            for &i in *indices {
                f(i);
            }
        }
        SemanticNodeView::ElementWrite {
            place,
            indices,
            value,
            ..
        } => {
            f(*place);
            for &i in *indices {
                f(i);
            }
            f(*value);
        }
        SemanticNodeView::Store {
            destination, value, ..
        } => {
            f(*destination);
            f(*value);
        }
        SemanticNodeView::Atomic {
            place, arguments, ..
        } => {
            f(*place);
            for &a in *arguments {
                f(a);
            }
        }
        SemanticNodeView::If {
            condition,
            captures,
            ..
        } => {
            f(*condition);
            for &c in *captures {
                f(c);
            }
        }
        SemanticNodeView::Loop {
            start,
            end,
            captures,
            carries,
            ..
        } => {
            f(*start);
            f(*end);
            for &c in *captures {
                f(c);
            }
            for carry in *carries {
                f(carry.initial);
            }
        }
        SemanticNodeView::Check { condition, .. } => f(*condition),
        SemanticNodeView::TupleGet { tuple, .. } => f(*tuple),
        SemanticNodeView::Extent { tensor, .. } => f(*tensor),
        SemanticNodeView::Intrinsic { .. } => {}
    }
}

fn count_region_uses(
    func: &SemanticFunction,
    region_id: RegionId,
    counts: &mut HashMap<SemanticValueId, usize>,
) {
    for (_node_id, node) in func.nodes(region_id) {
        let view = node.view();
        for_each_node_input(&view, &mut |id| {
            *counts.entry(id).or_default() += 1;
        });
        match view {
            SemanticNodeView::If {
                then, otherwise, ..
            } => {
                count_region_uses(func, then, counts);
                count_region_uses(func, otherwise, counts);
                for &r in func.region(then).results() {
                    *counts.entry(r).or_default() += 1;
                }
                for &r in func.region(otherwise).results() {
                    *counts.entry(r).or_default() += 1;
                }
            }
            SemanticNodeView::Loop { body, carries, .. } => {
                count_region_uses(func, body, counts);
                for carry in carries {
                    *counts.entry(carry.yielded).or_default() += 1;
                }
            }
            _ => {}
        }
    }
}

fn count_value_uses(func: &SemanticFunction) -> HashMap<SemanticValueId, usize> {
    let mut counts = HashMap::new();
    count_region_uses(func, func.root(), &mut counts);
    for &r in func.results() {
        *counts.entry(r).or_default() += 1;
    }
    counts
}

fn decrement_use(id: SemanticValueId, remaining_uses: &mut HashMap<SemanticValueId, usize>) {
    if let Some(c) = remaining_uses.get_mut(&id) {
        *c = c.saturating_sub(1);
    }
}

fn decrement_node_uses(
    view: &SemanticNodeView<'_>,
    remaining_uses: &mut HashMap<SemanticValueId, usize>,
) {
    for_each_node_input(view, &mut |id| decrement_use(id, remaining_uses));
}

// ============================================================================
// Pure Structural Helpers
// ============================================================================

fn classify_tensor_access(access: TensorAccess, binding: PortBinding) -> (TensorRole, StorageAccess) {
    match binding {
        PortBinding::Awaited => {
            let role = match access {
                TensorAccess::Mutable | TensorAccess::Host { write: true } => TensorRole::InOut,
                TensorAccess::Shared | TensorAccess::Owned | TensorAccess::Host { write: false } => {
                    TensorRole::Input
                }
            };
            (role, StorageAccess::Awaited)
        }
        PortBinding::Slab { .. } => {
            let writable = matches!(access, TensorAccess::Mutable | TensorAccess::Owned);
            let role = if writable { TensorRole::InOut } else { TensorRole::Input };
            (role, StorageAccess::Slab { writable })
        }
        PortBinding::Ordinary => match access {
            TensorAccess::Shared | TensorAccess::Owned => {
                (TensorRole::Input, StorageAccess::DeviceRead)
            }
            TensorAccess::Mutable => (TensorRole::InOut, StorageAccess::DeviceReadWrite),
            TensorAccess::Host { write: false } => (TensorRole::Input, StorageAccess::HostRead),
            TensorAccess::Host { write: true } => (TensorRole::InOut, StorageAccess::HostWrite),
        },
    }
}

fn row_major_strides(extents: &[SymExpr]) -> Vec<SymExpr> {
    let mut strides = vec![SymExpr::Const(1); extents.len()];
    for i in (0..extents.len().saturating_sub(1)).rev() {
        strides[i] =
            SymExpr::Mul(Box::new(strides[i + 1].clone()), Box::new(extents[i + 1].clone()))
                .simplify();
    }
    strides
}

fn scalar_dtype_of(ty: &SemanticType) -> DType {
    match ty {
        SemanticType::Scalar(d) => *d,
        SemanticType::Integer | SemanticType::Index { .. } | SemanticType::Range { .. } => {
            DType::I32
        }
        SemanticType::Tensor(ts) => registry::representation_info(ts.representation).decoded,
        _ => DType::I32,
    }
}

fn zero_scalar(dtype: DType) -> ReferenceScalar {
    match dtype {
        DType::F16 => ReferenceScalar::F16(0),
        DType::BF16 => ReferenceScalar::BF16(0),
        DType::F32 => ReferenceScalar::F32(0),
        DType::I32 => ReferenceScalar::I32(0),
        DType::U32 => ReferenceScalar::U32(0),
        DType::U64 => ReferenceScalar::U64(0),
        DType::Bool => ReferenceScalar::Bool(false),
    }
}

fn fill_constant_scalar(value: FillConstant, dtype: DType) -> ReferenceScalar {
    seismic_lang::reference_math::integer_literal(dtype, value.value() as i128)
}

fn try_pure_to_sym(expr: &PureExpr) -> Option<SymExpr> {
    match expr {
        PureExpr::Const(ReferenceScalar::I32(v)) => Some(SymExpr::Const(*v as i64)),
        PureExpr::Const(ReferenceScalar::U32(v)) => Some(SymExpr::Const(*v as i64)),
        PureExpr::Const(ReferenceScalar::U64(v)) => i64::try_from(*v).ok().map(SymExpr::Const),
        PureExpr::Val(v) => Some(SymExpr::Param(*v)),
        PureExpr::Axis(a) => Some(SymExpr::Axis(*a)),
        PureExpr::Extent { tensor, axis } => Some(SymExpr::Extent {
            tensor: *tensor,
            axis: *axis,
        }),
        PureExpr::Binary { op, lhs, rhs, .. } => {
            let l = try_pure_to_sym(lhs)?;
            let r = try_pure_to_sym(rhs)?;
            match op {
                PureBinaryOp::Add => Some(SymExpr::Add(Box::new(l), Box::new(r))),
                PureBinaryOp::Sub => Some(SymExpr::Sub(Box::new(l), Box::new(r))),
                PureBinaryOp::Mul => Some(SymExpr::Mul(Box::new(l), Box::new(r))),
                PureBinaryOp::Max => Some(SymExpr::Max(Box::new(l), Box::new(r))),
                PureBinaryOp::Min => Some(SymExpr::Min(Box::new(l), Box::new(r))),
                _ => None,
            }
        }
        _ => None,
    }
}

fn stmts_have_side_effect(stmts: &[(StmtId, Stmt)]) -> bool {
    stmts.iter().any(|(_, s)| match s {
        Stmt::Store { .. }
        | Stmt::Repack { .. }
        | Stmt::Atomic { .. }
        | Stmt::Check { .. } => true,
        Stmt::If {
            then_block,
            else_block,
            ..
        } => stmts_have_side_effect(&then_block.stmts) || stmts_have_side_effect(&else_block.stmts),
        Stmt::For { body, .. } => stmts_have_side_effect(&body.stmts),
        Stmt::While {
            cond_block, body, ..
        } => stmts_have_side_effect(&cond_block.stmts) || stmts_have_side_effect(&body.stmts),
        Stmt::Let { .. } | Stmt::DivRem { .. } | Stmt::Load { .. } | Stmt::Return { .. } => false,
    })
}

fn collect_written_tensors(stmts: &[(StmtId, Stmt)], out: &mut HashSet<TensorId>) {
    for (_, s) in stmts {
        match s {
            Stmt::Store { tensor, .. } | Stmt::Atomic { tensor, .. } => {
                out.insert(*tensor);
            }
            Stmt::Repack { dst, .. } => {
                out.insert(*dst);
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect_written_tensors(&then_block.stmts, out);
                collect_written_tensors(&else_block.stmts, out);
            }
            Stmt::For { body, .. } => collect_written_tensors(&body.stmts, out),
            Stmt::While {
                cond_block, body, ..
            } => {
                collect_written_tensors(&cond_block.stmts, out);
                collect_written_tensors(&body.stmts, out);
            }
            Stmt::Let { .. }
            | Stmt::DivRem { .. }
            | Stmt::Load { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => {}
        }
    }
}

fn collect_all_defined_vals(stmts: &[(StmtId, Stmt)], out: &mut HashSet<ValId>) {
    for (_, s) in stmts {
        match s {
            Stmt::Let { dst, .. } | Stmt::DivRem { dst, .. } | Stmt::Load { dst, .. } => {
                out.insert(*dst);
            }
            Stmt::Atomic { dst_val, .. } => {
                out.insert(*dst_val);
            }
            Stmt::If {
                then_block,
                else_block,
                joins,
                ..
            } => {
                collect_all_defined_vals(&then_block.stmts, out);
                collect_all_defined_vals(&else_block.stmts, out);
                for (param, _, _) in joins {
                    if let RegionParam::Scalar(v, _) = param {
                        out.insert(*v);
                    }
                }
            }
            Stmt::For { carries, body, .. } => {
                for &(v, _, _, _) in carries {
                    out.insert(v);
                }
                collect_all_defined_vals(&body.stmts, out);
            }
            Stmt::While {
                cond_block,
                carries,
                body,
                ..
            } => {
                for &(v, _, _, _) in carries {
                    out.insert(v);
                }
                collect_all_defined_vals(&cond_block.stmts, out);
                collect_all_defined_vals(&body.stmts, out);
            }
            Stmt::Store { .. }
            | Stmt::Repack { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => {}
        }
    }
}

// ============================================================================
// Sound 4-Rule Structural Loop-Independence Analysis
// ============================================================================

/// Whole-program context for structural loop-independence proofs.
struct ParallelAnalysisCtx<'a> {
    tensors: &'a [TensorDecl],
    scope_tree: ScopeTree,
    val_defs: HashMap<ValId, PureExpr>,
    /// `ValId -> (is_rem, lhs, rhs)` from `Stmt::DivRem`, so symbolic floor-division
    /// extents (e.g. `G = Extent(query, 1) / Extent(history_key, 1)`) stay exact.
    divrem_defs: HashMap<ValId, (bool, PureExpr, PureExpr)>,
    storage_alias_count: HashMap<StorageId, usize>,
    tensor_access_scopes: HashMap<TensorId, Vec<ControlScopeId>>,
    scratch_decl_scopes: &'a HashMap<TensorId, ControlScopeId>,
    loop_bounds: HashMap<AxisId, (SymExpr, SymExpr, SymExpr)>,
}

/// Sound 4-rule structural loop-independence pass.
///
/// Upgrades any `Stmt::For` currently classified as `WorkDomainKind::ControlLoop`
/// to `WorkDomainKind::Parallel` (setting `parallel = true`) iff all four
/// structural invariants hold:
///   (a) zero loop-carried SSA values (`carries.is_empty()`, positive constant
///       step, no early `Stmt::Return`),
///   (b) zero cross-iteration observable side effects (no `Stmt::Atomic`, no
///       `HostWrite` / `Awaited` memory access),
///   (c) every write (and co-occurring read) to an external tensor is affine-
///       injective in this loop's induction variable along a common dimension,
///   (d) every written `TensorRole::Scratch` tensor is either strictly
///       iteration-private (declared and accessed exclusively inside this loop)
///       or satisfies (c).
fn analyze_parallel_loops(
    root: &mut Block,
    tensors: &[TensorDecl],
    work_domains: &mut [WorkDomainRecord],
    scratch_decl_scopes: &HashMap<TensorId, ControlScopeId>,
) {
    let scope_tree = ScopeTree::build(root);
    let mut val_defs = HashMap::new();
    let mut divrem_defs = HashMap::new();
    let mut loop_bounds = HashMap::new();
    collect_val_defs_and_bounds(root, &mut val_defs, &mut divrem_defs, &mut loop_bounds);

    let mut storage_alias_count: HashMap<StorageId, usize> = HashMap::new();
    for decl in tensors {
        *storage_alias_count.entry(decl.view.storage).or_insert(0) += 1;
    }

    let mut tensor_access_scopes: HashMap<TensorId, Vec<ControlScopeId>> = HashMap::new();
    collect_tensor_access_scopes(root, &mut tensor_access_scopes);

    let ctx = ParallelAnalysisCtx {
        tensors,
        scope_tree,
        val_defs,
        divrem_defs,
        storage_alias_count,
        tensor_access_scopes,
        scratch_decl_scopes,
        loop_bounds,
    };

    let mut domain_kinds: HashMap<WorkDomainId, usize> = work_domains
        .iter()
        .enumerate()
        .map(|(i, rec)| (rec.id, i))
        .collect();
    let mut enclosing_positive_bounds: Vec<SymExpr> = Vec::new();

    analyze_block_loops(
        root,
        &ctx,
        work_domains,
        &mut domain_kinds,
        &mut enclosing_positive_bounds,
    );
}

fn collect_val_defs_and_bounds(
    block: &Block,
    val_defs: &mut HashMap<ValId, PureExpr>,
    divrem_defs: &mut HashMap<ValId, (bool, PureExpr, PureExpr)>,
    loop_bounds: &mut HashMap<AxisId, (SymExpr, SymExpr, SymExpr)>,
) {
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::Let { dst, expr, .. } => {
                val_defs.insert(*dst, expr.clone());
            }
            Stmt::DivRem {
                dst,
                is_rem,
                lhs,
                rhs,
                ..
            } => {
                divrem_defs.insert(*dst, (*is_rem, lhs.clone(), rhs.clone()));
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect_val_defs_and_bounds(then_block, val_defs, divrem_defs, loop_bounds);
                collect_val_defs_and_bounds(else_block, val_defs, divrem_defs, loop_bounds);
            }
            Stmt::For {
                axis,
                start,
                end,
                step,
                body,
                ..
            } => {
                loop_bounds.insert(
                    *axis,
                    (
                        start.simplify(),
                        end.simplify(),
                        step.simplify(),
                    ),
                );
                collect_val_defs_and_bounds(body, val_defs, divrem_defs, loop_bounds);
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                collect_val_defs_and_bounds(cond_block, val_defs, divrem_defs, loop_bounds);
                collect_val_defs_and_bounds(body, val_defs, divrem_defs, loop_bounds);
            }
            Stmt::Load { .. }
            | Stmt::Store { .. }
            | Stmt::Repack { .. }
            | Stmt::Atomic { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => {}
        }
    }
}

fn analyze_block_loops(
    block: &mut Block,
    ctx: &ParallelAnalysisCtx<'_>,
    work_domains: &mut [WorkDomainRecord],
    domain_idx: &mut HashMap<WorkDomainId, usize>,
    enclosing_positive_bounds: &mut Vec<SymExpr>,
) {
    for (_, stmt) in &mut block.stmts {
        match stmt {
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                analyze_block_loops(
                    then_block,
                    ctx,
                    work_domains,
                    domain_idx,
                    enclosing_positive_bounds,
                );
                analyze_block_loops(
                    else_block,
                    ctx,
                    work_domains,
                    domain_idx,
                    enclosing_positive_bounds,
                );
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                analyze_block_loops(
                    cond_block,
                    ctx,
                    work_domains,
                    domain_idx,
                    enclosing_positive_bounds,
                );
                analyze_block_loops(
                    body,
                    ctx,
                    work_domains,
                    domain_idx,
                    enclosing_positive_bounds,
                );
            }
            Stmt::For {
                domain,
                axis,
                start,
                end,
                step,
                parallel,
                carries,
                body,
            } => {
                let norm_start = start.simplify();
                let norm_end = end.simplify();
                let norm_step = step.simplify();
                let pushed_bound = norm_start == SymExpr::Const(0)
                    && matches!(norm_step, SymExpr::Const(s) if s > 0);
                if pushed_bound {
                    enclosing_positive_bounds.push(norm_end);
                }

                // Recurse into inner loops first.
                analyze_block_loops(
                    body,
                    ctx,
                    work_domains,
                    domain_idx,
                    enclosing_positive_bounds,
                );

                let is_control_loop = domain_idx
                    .get(domain)
                    .is_some_and(|&i| work_domains[i].kind == WorkDomainKind::ControlLoop);
                if !*parallel
                    && is_control_loop
                    && carries.is_empty()
                    && matches!(norm_step, SymExpr::Const(s) if s > 0)
                    && prove_loop_independent(*axis, body, ctx, enclosing_positive_bounds)
                {
                    *parallel = true;
                    if let Some(&i) = domain_idx.get(domain) {
                        work_domains[i].kind = WorkDomainKind::Parallel;
                    }
                }

                if pushed_bound {
                    enclosing_positive_bounds.pop();
                }
            }
            Stmt::Let { .. }
            | Stmt::DivRem { .. }
            | Stmt::Load { .. }
            | Stmt::Store { .. }
            | Stmt::Repack { .. }
            | Stmt::Atomic { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => {}
        }
    }
}

struct LoopBodySummary<'a> {
    has_forbidden_effect: bool,
    defined_inside: HashSet<ValId>,
    inner_axes: HashSet<AxisId>,
    store_writes: HashMap<TensorId, Vec<(&'a [PureExpr], Vec<SymExpr>)>>,
    load_reads: HashMap<TensorId, Vec<(&'a [PureExpr], Vec<SymExpr>)>>,
    repack_writes: HashMap<TensorId, Vec<(Vec<PureExpr>, Vec<SymExpr>)>>,
    repack_reads: HashSet<TensorId>,
}

fn summarize_loop_body<'a>(
    block: &'a Block,
    tensors: &[TensorDecl],
    active_bounds: &mut Vec<SymExpr>,
    summary: &mut LoopBodySummary<'a>,
) {
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::Let { dst, .. } | Stmt::DivRem { dst, .. } => {
                summary.defined_inside.insert(*dst);
            }
            Stmt::Load {
                dst,
                tensor,
                indices,
                ..
            } => {
                summary.defined_inside.insert(*dst);
                if let Some(decl) = tensors.get(tensor.0 as usize) {
                    if matches!(
                        decl.view.access,
                        StorageAccess::HostWrite | StorageAccess::Awaited
                    ) {
                        summary.has_forbidden_effect = true;
                    }
                }
                summary
                    .load_reads
                    .entry(*tensor)
                    .or_default()
                    .push((indices.as_slice(), active_bounds.clone()));
            }
            Stmt::Store {
                tensor, indices, ..
            } => {
                if let Some(decl) = tensors.get(tensor.0 as usize) {
                    if matches!(
                        decl.view.access,
                        StorageAccess::HostWrite | StorageAccess::Awaited
                    ) {
                        summary.has_forbidden_effect = true;
                    }
                }
                summary
                    .store_writes
                    .entry(*tensor)
                    .or_default()
                    .push((indices.as_slice(), active_bounds.clone()));
            }
            Stmt::Repack {
                src,
                dst,
                dst_batch_indices,
                row_unit,
                k_unit,
                ..
            } => {
                for &tid in [src, dst] {
                    if let Some(decl) = tensors.get(tid.0 as usize) {
                        if matches!(
                            decl.view.access,
                            StorageAccess::HostWrite | StorageAccess::Awaited
                        ) {
                            summary.has_forbidden_effect = true;
                        }
                    }
                }
                summary.repack_reads.insert(*src);
                let mut coords = dst_batch_indices.clone();
                if let Some(ru) = row_unit {
                    coords.push(ru.clone());
                }
                coords.push(k_unit.clone());
                summary
                    .repack_writes
                    .entry(*dst)
                    .or_default()
                    .push((coords, active_bounds.clone()));
            }
            Stmt::Atomic { dst_val, .. } => {
                // `LoadAcquireU64` (even on `TensorRole::Input` + `StorageAccess::DeviceRead`)
                // has acquire/volatile ordering against concurrent external/host publishers
                // and must never be reordered across loop iterations.
                summary.defined_inside.insert(*dst_val);
                summary.has_forbidden_effect = true;
            }
            Stmt::Return { .. } => {
                summary.has_forbidden_effect = true;
            }
            Stmt::If {
                then_block,
                else_block,
                joins,
                ..
            } => {
                for (param, _, _) in joins {
                    if let RegionParam::Scalar(v, _) = param {
                        summary.defined_inside.insert(*v);
                    }
                }
                summarize_loop_body(then_block, tensors, active_bounds, summary);
                summarize_loop_body(else_block, tensors, active_bounds, summary);
            }
            Stmt::For {
                axis,
                start,
                end,
                step,
                carries,
                body,
                ..
            } => {
                summary.inner_axes.insert(*axis);
                for &(v, _, _, _) in carries {
                    summary.defined_inside.insert(v);
                }
                let norm_start = start.simplify();
                let norm_end = end.simplify();
                let norm_step = step.simplify();
                let pushed = norm_start == SymExpr::Const(0)
                    && matches!(norm_step, SymExpr::Const(s) if s > 0);
                if pushed {
                    active_bounds.push(norm_end);
                }
                summarize_loop_body(body, tensors, active_bounds, summary);
                if pushed {
                    active_bounds.pop();
                }
            }
            Stmt::While {
                cond_block,
                carries,
                body,
                ..
            } => {
                for &(v, _, _, _) in carries {
                    summary.defined_inside.insert(v);
                }
                summarize_loop_body(cond_block, tensors, active_bounds, summary);
                summarize_loop_body(body, tensors, active_bounds, summary);
            }
            Stmt::Check { .. } => {}
        }
    }
}

fn prove_loop_independent(
    axis: AxisId,
    loop_body: &Block,
    ctx: &ParallelAnalysisCtx<'_>,
    enclosing_positive_bounds: &[SymExpr],
) -> bool {
    let mut summary = LoopBodySummary {
        has_forbidden_effect: false,
        defined_inside: HashSet::new(),
        inner_axes: HashSet::new(),
        store_writes: HashMap::new(),
        load_reads: HashMap::new(),
        repack_writes: HashMap::new(),
        repack_reads: HashSet::new(),
    };
    let mut active_bounds = enclosing_positive_bounds.to_vec();
    summarize_loop_body(loop_body, ctx.tensors, &mut active_bounds, &mut summary);

    // Rule (b): no atomics, no early return, no host-visible/awaited side effects.
    if summary.has_forbidden_effect {
        return false;
    }

    let mut written_tensors: HashSet<TensorId> = HashSet::new();
    written_tensors.extend(summary.store_writes.keys().copied());
    written_tensors.extend(summary.repack_writes.keys().copied());

    for tid in written_tensors {
        let Some(decl) = ctx.tensors.get(tid.0 as usize) else {
            return false;
        };

        // Conservatively reject if another TensorId shares the same StorageId.
        if ctx
            .storage_alias_count
            .get(&decl.view.storage)
            .copied()
            .unwrap_or(0)
            > 1
        {
            return false;
        }

        // Rule (d): strictly iteration-private `TensorRole::Scratch` tensor.
        if is_iteration_private_scratch(tid, decl, loop_body, ctx) {
            continue;
        }

        // Rule (c): injective external stores (and disjoint co-occurring reads).
        let has_stores = summary.store_writes.contains_key(&tid);
        let has_repacks = summary.repack_writes.contains_key(&tid);
        if has_stores && has_repacks {
            return false;
        }

        if has_stores {
            if summary.repack_reads.contains(&tid) {
                return false;
            }
            let writes = &summary.store_writes[&tid];
            let reads = summary
                .load_reads
                .get(&tid)
                .map(|v| v.as_slice())
                .unwrap_or(&[]);
            if !all_accesses_injective_on_common_dim(
                axis,
                writes,
                reads,
                &summary.defined_inside,
                &summary.inner_axes,
                ctx,
            ) {
                return false;
            }
        } else if has_repacks {
            // Conservatively reject if a repacked external tensor is also read in the same loop.
            if summary.repack_reads.contains(&tid) || summary.load_reads.contains_key(&tid) {
                return false;
            }
            let repacks = &summary.repack_writes[&tid];
            let coord_slices: Vec<(&[PureExpr], Vec<SymExpr>)> = repacks
                .iter()
                .map(|(coords, bounds)| (coords.as_slice(), bounds.clone()))
                .collect();
            if !all_accesses_injective_on_common_dim(
                axis,
                &coord_slices,
                &[],
                &summary.defined_inside,
                &summary.inner_axes,
                ctx,
            ) {
                return false;
            }
        }
    }

    true
}

fn is_iteration_private_scratch(
    tid: TensorId,
    decl: &TensorDecl,
    loop_body: &Block,
    ctx: &ParallelAnalysisCtx<'_>,
) -> bool {
    if decl.role != TensorRole::Scratch {
        return false;
    }
    let Some(&decl_scope) = ctx.scratch_decl_scopes.get(&tid) else {
        return false;
    };
    let all_accesses_inside = match ctx.tensor_access_scopes.get(&tid) {
        Some(scopes) => scopes
            .iter()
            .all(|&s| ctx.scope_tree.is_inside(s, loop_body.scope)),
        None => true,
    };
    if !all_accesses_inside {
        return false;
    }
    if ctx.scope_tree.is_inside(decl_scope, loop_body.scope) {
        return true;
    }
    // Hoisted scratch declared outside `loop_body` but accessed exclusively inside
    // it: iteration-private iff dead on entry to every iteration (no path reads
    // `tid` before completely overwriting its full extent within the same iteration).
    analyze_block_kill_state(loop_body, tid, &decl.view.extents) != ScratchKillState::ExposedRead
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScratchKillState {
    Unused,
    SafeNoPriorRead,
    KilledBeforeRead,
    ExposedRead,
}

fn block_reads_tensor(block: &Block, tid: TensorId) -> bool {
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::Load { tensor, .. } if *tensor == tid => return true,
            Stmt::Atomic { tensor, .. } if *tensor == tid => return true,
            Stmt::Repack { src, .. } if *src == tid => return true,
            Stmt::For { body, .. } => {
                if block_reads_tensor(body, tid) {
                    return true;
                }
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                if block_reads_tensor(cond_block, tid) || block_reads_tensor(body, tid) {
                    return true;
                }
            }
            Stmt::If {
                then_block,
                else_block,
                joins,
                ..
            } => {
                for (rp, tv, ev) in joins {
                    if matches!(rp, RegionParam::Tensor(t) if *t == tid)
                        || region_val_mentions_tensor(tv, tid)
                        || region_val_mentions_tensor(ev, tid)
                    {
                        return true;
                    }
                }
                if block_reads_tensor(then_block, tid) || block_reads_tensor(else_block, tid) {
                    return true;
                }
            }
            Stmt::Return { value } => {
                if region_val_mentions_tensor(value, tid) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn region_val_mentions_tensor(val: &RegionValue, tid: TensorId) -> bool {
    match val {
        RegionValue::Tensor(t) => *t == tid,
        RegionValue::Tuple(items) => items.iter().any(|v| region_val_mentions_tensor(v, tid)),
        RegionValue::Scalar(_, _) => false,
    }
}

fn is_const_zero_expr(expr: &PureExpr) -> bool {
    matches!(
        expr,
        PureExpr::Const(ReferenceScalar::I32(0))
            | PureExpr::Const(ReferenceScalar::U32(0))
            | PureExpr::Const(ReferenceScalar::U64(0))
    )
}

fn indices_cover_full_extents(
    indices: &[PureExpr],
    extents: &[SymExpr],
    peeled_axes: &[(AxisId, SymExpr)],
) -> bool {
    if indices.len() != extents.len() {
        return false;
    }
    let mut used_axes: Vec<AxisId> = Vec::with_capacity(indices.len());
    for (idx, ext) in indices.iter().zip(extents.iter()) {
        let norm_ext = ext.simplify();
        if norm_ext == SymExpr::Const(1) && is_const_zero_expr(idx) {
            continue;
        }
        let PureExpr::Axis(ax) = idx else {
            return false;
        };
        // Each tensor dimension must be covered by a DISTINCT peeled loop axis
        // (rejecting partial diagonal writes such as `for j in 0..N { S[j, j] = 0 }`).
        if used_axes.contains(ax) {
            return false;
        }
        let Some((_, ax_end)) = peeled_axes.iter().find(|(a, _)| a == ax) else {
            return false;
        };
        if ax_end.simplify() != norm_ext {
            return false;
        }
        used_axes.push(*ax);
    }
    // Any enclosing peeled loop axis NOT covering a tensor dimension must be
    // provably non-empty (`end > 0`), so a possibly-empty outer loop (e.g.
    // `for k in 0..K { for r in 0..M { S[r] = 0 } }`) cannot skip the overwrite.
    for (ax, ax_end) in peeled_axes {
        if !used_axes.contains(ax) && !matches!(ax_end.simplify(), SymExpr::Const(c) if c > 0) {
            return false;
        }
    }
    true
}

fn is_full_overwrite_loop_nest(
    stmt: &Stmt,
    tid: TensorId,
    extents: &[SymExpr],
    peeled_axes: &mut Vec<(AxisId, SymExpr)>,
) -> bool {
    let Stmt::For {
        axis,
        start,
        end,
        step,
        carries,
        body,
        ..
    } = stmt
    else {
        return false;
    };
    if !carries.is_empty()
        || start.simplify() != SymExpr::Const(0)
        || step.simplify() != SymExpr::Const(1)
        || block_reads_tensor(body, tid)
    {
        return false;
    }
    peeled_axes.push((*axis, end.simplify()));
    let mut found = false;
    for (_, inner) in &body.stmts {
        match inner {
            Stmt::Return { .. } => {
                peeled_axes.pop();
                return false;
            }
            Stmt::Store {
                tensor, indices, ..
            } if *tensor == tid => {
                if indices_cover_full_extents(indices, extents, peeled_axes) {
                    found = true;
                    break;
                }
            }
            Stmt::For { .. } => {
                if is_full_overwrite_loop_nest(inner, tid, extents, peeled_axes) {
                    found = true;
                    break;
                }
            }
            _ => {}
        }
    }
    peeled_axes.pop();
    found
}

fn analyze_block_kill_state(
    block: &Block,
    tid: TensorId,
    extents: &[SymExpr],
) -> ScratchKillState {
    let mut state = ScratchKillState::Unused;
    for (_, stmt) in &block.stmts {
        if state == ScratchKillState::KilledBeforeRead {
            // Once completely overwritten on every path to this point in the
            // current iteration, subsequent reads/writes only observe values
            // from this iteration.
            if let Stmt::Return { value } = stmt {
                if region_val_mentions_tensor(value, tid) {
                    return ScratchKillState::ExposedRead;
                }
            }
            continue;
        }
        match stmt {
            Stmt::Load { tensor, .. } if *tensor == tid => {
                return ScratchKillState::ExposedRead;
            }
            Stmt::Atomic { tensor, .. } if *tensor == tid => {
                return ScratchKillState::ExposedRead;
            }
            Stmt::Repack { src, .. } if *src == tid => {
                return ScratchKillState::ExposedRead;
            }
            Stmt::Store {
                tensor, indices, ..
            } if *tensor == tid => {
                if indices_cover_full_extents(indices, extents, &[]) {
                    state = ScratchKillState::KilledBeforeRead;
                }
            }
            Stmt::For { body, .. } => {
                let mut peeled = Vec::new();
                if is_full_overwrite_loop_nest(stmt, tid, extents, &mut peeled) {
                    state = ScratchKillState::KilledBeforeRead;
                } else {
                    match analyze_block_kill_state(body, tid, extents) {
                        ScratchKillState::ExposedRead => return ScratchKillState::ExposedRead,
                        ScratchKillState::Unused => {}
                        ScratchKillState::SafeNoPriorRead | ScratchKillState::KilledBeforeRead => {
                            // Loop may have trip count 0, so it does not guarantee
                            // full overwrite on exit, only that it never reads prior state.
                            state = ScratchKillState::SafeNoPriorRead;
                        }
                    }
                }
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                if block_reads_tensor(cond_block, tid) {
                    return ScratchKillState::ExposedRead;
                }
                match analyze_block_kill_state(body, tid, extents) {
                    ScratchKillState::ExposedRead => return ScratchKillState::ExposedRead,
                    ScratchKillState::Unused => {}
                    ScratchKillState::SafeNoPriorRead | ScratchKillState::KilledBeforeRead => {
                        state = ScratchKillState::SafeNoPriorRead;
                    }
                }
            }
            Stmt::If {
                then_block,
                else_block,
                joins,
                ..
            } => {
                for (rp, tv, ev) in joins {
                    if matches!(rp, RegionParam::Tensor(t) if *t == tid)
                        || region_val_mentions_tensor(tv, tid)
                        || region_val_mentions_tensor(ev, tid)
                    {
                        return ScratchKillState::ExposedRead;
                    }
                }
                let s_then = analyze_block_kill_state(then_block, tid, extents);
                let s_else = analyze_block_kill_state(else_block, tid, extents);
                match (s_then, s_else) {
                    (ScratchKillState::ExposedRead, _) | (_, ScratchKillState::ExposedRead) => {
                        return ScratchKillState::ExposedRead;
                    }
                    (ScratchKillState::KilledBeforeRead, ScratchKillState::KilledBeforeRead) => {
                        state = ScratchKillState::KilledBeforeRead;
                    }
                    (ScratchKillState::Unused, ScratchKillState::Unused) => {}
                    _ => {
                        state = ScratchKillState::SafeNoPriorRead;
                    }
                }
            }
            Stmt::Return { value } => {
                if region_val_mentions_tensor(value, tid) {
                    return ScratchKillState::ExposedRead;
                }
            }
            _ => {}
        }
    }
    state
}

/// Canonical partition signature `(stride, inv_offset_terms)` proving that an
/// index expression `stride * axis + inner + inv_offset` partitions the axis
/// space disjointly across distinct values of `axis`.
#[derive(Clone, Debug, PartialEq)]
struct InjectivePartition {
    stride: SymExpr,
    inv_terms: Vec<PureExpr>,
}

fn all_accesses_injective_on_common_dim(
    axis: AxisId,
    writes: &[(&[PureExpr], Vec<SymExpr>)],
    reads: &[(&[PureExpr], Vec<SymExpr>)],
    defined_inside: &HashSet<ValId>,
    inner_axes: &HashSet<AxisId>,
    ctx: &ParallelAnalysisCtx<'_>,
) -> bool {
    let Some((first_idxs, _)) = writes.first() else {
        return false;
    };
    let rank = first_idxs.len();
    if rank == 0 {
        return false;
    }
    if writes.iter().any(|(idxs, _)| idxs.len() != rank)
        || reads.iter().any(|(idxs, _)| idxs.len() != rank)
    {
        return false;
    }

    for dim in 0..rank {
        let mut unique_parts: Vec<InjectivePartition> = Vec::new();
        let mut ok = true;
        for &(idxs, ref active_bounds) in writes.iter().chain(reads.iter()) {
            let Some(part) = decompose_injective_index(
                &idxs[dim],
                axis,
                defined_inside,
                inner_axes,
                active_bounds,
                ctx,
            ) else {
                ok = false;
                break;
            };
            if !unique_parts.iter().any(|exp| {
                exp.stride == part.stride && inv_terms_equal(&exp.inv_terms, &part.inv_terms)
            }) {
                unique_parts.push(part);
            }
        }
        if !ok || unique_parts.is_empty() {
            continue;
        }
        if unique_parts.len() == 1 {
            return true;
        }
        if reads.is_empty()
            && partitions_provably_disjoint(axis, &unique_parts, ctx)
        {
            return true;
        }
    }
    false
}

fn sym_is_provably_nonneg(sym: &SymExpr, nonneg_bounds: &[SymExpr]) -> bool {
    let sym = sym.simplify();
    if nonneg_bounds.iter().any(|b| sym_eq(&sym, b)) {
        return true;
    }
    match &sym {
        SymExpr::Const(c) => *c >= 0,
        SymExpr::Extent { .. } => true,
        SymExpr::Add(a, b) | SymExpr::Mul(a, b) | SymExpr::Max(a, b) | SymExpr::Min(a, b) => {
            sym_is_provably_nonneg(a, nonneg_bounds) && sym_is_provably_nonneg(b, nonneg_bounds)
        }
        SymExpr::FloorDiv(a, b) | SymExpr::CeilDiv(a, b) => {
            sym_is_provably_nonneg(a, nonneg_bounds) && sym_is_provably_nonneg(b, nonneg_bounds)
        }
        _ => false,
    }
}

fn partitions_provably_disjoint(
    axis: AxisId,
    parts: &[InjectivePartition],
    ctx: &ParallelAnalysisCtx<'_>,
) -> bool {
    let Some((start, end, step)) = ctx.loop_bounds.get(&axis) else {
        return false;
    };
    if *start != SymExpr::Const(0) || !matches!(step, SymExpr::Const(s) if *s > 0) {
        return false;
    }
    let nonneg_bounds: Vec<SymExpr> = ctx
        .loop_bounds
        .values()
        .filter_map(|(s, e, st)| {
            if *s == SymExpr::Const(0) && matches!(st, SymExpr::Const(c) if *c > 0) {
                Some(e.clone())
            } else {
                None
            }
        })
        .collect();
    if !sym_is_provably_nonneg(end, &nonneg_bounds) {
        return false;
    }

    let mut intervals: Vec<(SymExpr, SymExpr)> = Vec::with_capacity(parts.len());
    for p in parts {
        if !sym_is_provably_nonneg(&p.stride, &nonneg_bounds) {
            return false;
        }
        let mut lo = SymExpr::Const(0);
        for term in &p.inv_terms {
            let Some(ts) = pure_to_exact_sym(term, ctx, &mut HashSet::new()) else {
                return false;
            };
            lo = SymExpr::Add(Box::new(lo), Box::new(ts)).simplify();
        }
        let span = SymExpr::Mul(Box::new(end.clone()), Box::new(p.stride.clone())).simplify();
        let hi = SymExpr::Add(Box::new(lo.clone()), Box::new(span)).simplify();
        intervals.push((lo, hi));
    }

    for i in 0..intervals.len() {
        for j in (i + 1)..intervals.len() {
            let (ref lo_i, ref hi_i) = intervals[i];
            let (ref lo_j, ref hi_j) = intervals[j];
            let gap_ij = SymExpr::Sub(Box::new(lo_j.clone()), Box::new(hi_i.clone())).simplify();
            let gap_ji = SymExpr::Sub(Box::new(lo_i.clone()), Box::new(hi_j.clone())).simplify();
            if !sym_is_provably_nonneg(&gap_ij, &nonneg_bounds)
                && !sym_is_provably_nonneg(&gap_ji, &nonneg_bounds)
            {
                return false;
            }
        }
    }
    true
}

fn inv_terms_equal(a: &[PureExpr], b: &[PureExpr]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut used = vec![false; b.len()];
    for item in a {
        let Some(pos) = b
            .iter()
            .enumerate()
            .position(|(i, cand)| !used[i] && cand == item)
        else {
            return false;
        };
        used[pos] = true;
    }
    true
}

fn decompose_injective_index(
    expr: &PureExpr,
    axis: AxisId,
    defined_inside: &HashSet<ValId>,
    inner_axes: &HashSet<AxisId>,
    active_bounds: &[SymExpr],
    ctx: &ParallelAnalysisCtx<'_>,
) -> Option<InjectivePartition> {
    let mut terms = Vec::new();
    let mut visited = HashSet::new();
    if !flatten_additive_terms(expr, defined_inside, &ctx.val_defs, &mut visited, &mut terms) {
        return None;
    }

    let mut stride_terms: Vec<SymExpr> = Vec::new();
    let mut inv_terms: Vec<PureExpr> = Vec::new();
    let mut inner_terms: Vec<PureExpr> = Vec::new();

    for term in terms {
        let stripped = strip_noop_int_cast(&term);
        if expr_mentions_axis(stripped, axis, defined_inside, ctx, &mut HashSet::new()) {
            let coeff = extract_linear_axis_coeff(stripped, axis, defined_inside, inner_axes, ctx)?;
            stride_terms.push(coeff);
        } else if expr_is_loop_invariant(
            stripped,
            axis,
            defined_inside,
            inner_axes,
            ctx,
            &mut HashSet::new(),
        ) {
            if !is_zero_int_const(stripped) {
                inv_terms.push(stripped.clone());
            }
        } else if expr_uses_only_inner_axes_and_invariants(
            stripped,
            axis,
            defined_inside,
            inner_axes,
            ctx,
            &mut HashSet::new(),
        ) {
            inner_terms.push(stripped.clone());
        } else {
            // Depends on a non-Let value defined inside the loop (e.g., an indirect Load).
            return None;
        }
    }

    if stride_terms.is_empty() {
        return None;
    }
    let stride = stride_terms
        .into_iter()
        .reduce(|a, b| SymExpr::Add(Box::new(a), Box::new(b)).simplify())
        .map(|s| s.simplify())?;

    if inner_terms.is_empty() {
        if !sym_is_provably_nonzero(&stride, active_bounds) {
            return None;
        }
    } else if !prove_inner_terms_bounded(&inner_terms, &stride, inner_axes, ctx) {
        return None;
    }

    Some(InjectivePartition { stride, inv_terms })
}

fn strip_noop_int_cast(expr: &PureExpr) -> &PureExpr {
    match expr {
        PureExpr::Cast { arg, from, to }
            if from == to
                || matches!(
                    (from, to),
                    (DType::I32, DType::U32) | (DType::U32, DType::I32)
                ) =>
        {
            strip_noop_int_cast(arg)
        }
        other => other,
    }
}

fn is_zero_int_const(expr: &PureExpr) -> bool {
    matches!(
        expr,
        PureExpr::Const(ReferenceScalar::I32(0) | ReferenceScalar::U32(0) | ReferenceScalar::U64(0))
    )
}

fn flatten_additive_terms(
    expr: &PureExpr,
    defined_inside: &HashSet<ValId>,
    val_defs: &HashMap<ValId, PureExpr>,
    visited: &mut HashSet<ValId>,
    out: &mut Vec<PureExpr>,
) -> bool {
    let expr = strip_noop_int_cast(expr);
    match expr {
        PureExpr::Val(v) if defined_inside.contains(v) => {
            if let Some(def) = val_defs.get(v) {
                if !visited.insert(*v) {
                    return false;
                }
                let ok = flatten_additive_terms(def, defined_inside, val_defs, visited, out);
                visited.remove(v);
                ok
            } else {
                out.push(expr.clone());
                true
            }
        }
        PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs,
            rhs,
            ..
        } => {
            flatten_additive_terms(lhs, defined_inside, val_defs, visited, out)
                && flatten_additive_terms(rhs, defined_inside, val_defs, visited, out)
        }
        PureExpr::Fma { a, b, c, dtype } => {
            let mul = PureExpr::Binary {
                op: PureBinaryOp::Mul,
                lhs: a.clone(),
                rhs: b.clone(),
                dtype: *dtype,
            };
            out.push(mul);
            flatten_additive_terms(c, defined_inside, val_defs, visited, out)
        }
        other => {
            out.push(other.clone());
            true
        }
    }
}

fn expr_mentions_axis(
    expr: &PureExpr,
    axis: AxisId,
    defined_inside: &HashSet<ValId>,
    ctx: &ParallelAnalysisCtx<'_>,
    visited: &mut HashSet<ValId>,
) -> bool {
    match expr {
        PureExpr::Axis(a) => *a == axis,
        PureExpr::Val(v) if defined_inside.contains(v) => {
            if let Some(def) = ctx.val_defs.get(v) {
                if !visited.insert(*v) {
                    return false;
                }
                let res = expr_mentions_axis(def, axis, defined_inside, ctx, visited);
                visited.remove(v);
                res
            } else if let Some((_, lhs, rhs)) = ctx.divrem_defs.get(v) {
                if !visited.insert(*v) {
                    return false;
                }
                let res = expr_mentions_axis(lhs, axis, defined_inside, ctx, visited)
                    || expr_mentions_axis(rhs, axis, defined_inside, ctx, visited);
                visited.remove(v);
                res
            } else {
                false
            }
        }
        PureExpr::Const(_) | PureExpr::Val(_) | PureExpr::Extent { .. } => false,
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => {
            expr_mentions_axis(arg, axis, defined_inside, ctx, visited)
        }
        PureExpr::Math { args, .. } => args
            .iter()
            .any(|a| expr_mentions_axis(a, axis, defined_inside, ctx, visited)),
        PureExpr::Binary { lhs, rhs, .. } => {
            expr_mentions_axis(lhs, axis, defined_inside, ctx, visited)
                || expr_mentions_axis(rhs, axis, defined_inside, ctx, visited)
        }
        PureExpr::Fma { a, b, c, .. } => {
            expr_mentions_axis(a, axis, defined_inside, ctx, visited)
                || expr_mentions_axis(b, axis, defined_inside, ctx, visited)
                || expr_mentions_axis(c, axis, defined_inside, ctx, visited)
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            expr_mentions_axis(cond, axis, defined_inside, ctx, visited)
                || expr_mentions_axis(then_val, axis, defined_inside, ctx, visited)
                || expr_mentions_axis(else_val, axis, defined_inside, ctx, visited)
        }
    }
}

fn expr_is_loop_invariant(
    expr: &PureExpr,
    axis: AxisId,
    defined_inside: &HashSet<ValId>,
    inner_axes: &HashSet<AxisId>,
    ctx: &ParallelAnalysisCtx<'_>,
    visited: &mut HashSet<ValId>,
) -> bool {
    match expr {
        PureExpr::Axis(a) => *a != axis && !inner_axes.contains(a),
        PureExpr::Val(v) => {
            if !defined_inside.contains(v) {
                true
            } else if let Some(def) = ctx.val_defs.get(v) {
                if !visited.insert(*v) {
                    return false;
                }
                let ok = expr_is_loop_invariant(def, axis, defined_inside, inner_axes, ctx, visited);
                visited.remove(v);
                ok
            } else if let Some((_, lhs, rhs)) = ctx.divrem_defs.get(v) {
                if !visited.insert(*v) {
                    return false;
                }
                let ok = expr_is_loop_invariant(lhs, axis, defined_inside, inner_axes, ctx, visited)
                    && expr_is_loop_invariant(rhs, axis, defined_inside, inner_axes, ctx, visited);
                visited.remove(v);
                ok
            } else {
                false
            }
        }
        PureExpr::Const(_) | PureExpr::Extent { .. } => true,
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => {
            expr_is_loop_invariant(arg, axis, defined_inside, inner_axes, ctx, visited)
        }
        PureExpr::Math { args, .. } => args
            .iter()
            .all(|a| expr_is_loop_invariant(a, axis, defined_inside, inner_axes, ctx, visited)),
        PureExpr::Binary { lhs, rhs, .. } => {
            expr_is_loop_invariant(lhs, axis, defined_inside, inner_axes, ctx, visited)
                && expr_is_loop_invariant(rhs, axis, defined_inside, inner_axes, ctx, visited)
        }
        PureExpr::Fma { a, b, c, .. } => {
            expr_is_loop_invariant(a, axis, defined_inside, inner_axes, ctx, visited)
                && expr_is_loop_invariant(b, axis, defined_inside, inner_axes, ctx, visited)
                && expr_is_loop_invariant(c, axis, defined_inside, inner_axes, ctx, visited)
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            expr_is_loop_invariant(cond, axis, defined_inside, inner_axes, ctx, visited)
                && expr_is_loop_invariant(then_val, axis, defined_inside, inner_axes, ctx, visited)
                && expr_is_loop_invariant(else_val, axis, defined_inside, inner_axes, ctx, visited)
        }
    }
}

fn expr_uses_only_inner_axes_and_invariants(
    expr: &PureExpr,
    axis: AxisId,
    defined_inside: &HashSet<ValId>,
    inner_axes: &HashSet<AxisId>,
    ctx: &ParallelAnalysisCtx<'_>,
    visited: &mut HashSet<ValId>,
) -> bool {
    match expr {
        PureExpr::Axis(a) => *a != axis,
        PureExpr::Val(v) => {
            if !defined_inside.contains(v) {
                true
            } else if let Some(def) = ctx.val_defs.get(v) {
                if !visited.insert(*v) {
                    return false;
                }
                let ok = expr_uses_only_inner_axes_and_invariants(
                    def,
                    axis,
                    defined_inside,
                    inner_axes,
                    ctx,
                    visited,
                );
                visited.remove(v);
                ok
            } else if let Some((_, lhs, rhs)) = ctx.divrem_defs.get(v) {
                if !visited.insert(*v) {
                    return false;
                }
                let ok = expr_is_loop_invariant(lhs, axis, defined_inside, inner_axes, ctx, visited)
                    && expr_is_loop_invariant(rhs, axis, defined_inside, inner_axes, ctx, visited);
                visited.remove(v);
                ok
            } else {
                false
            }
        }
        PureExpr::Const(_) | PureExpr::Extent { .. } => true,
        PureExpr::Cast { arg, .. } => expr_uses_only_inner_axes_and_invariants(
            arg,
            axis,
            defined_inside,
            inner_axes,
            ctx,
            visited,
        ),
        PureExpr::Binary {
            op: PureBinaryOp::Add | PureBinaryOp::Mul,
            lhs,
            rhs,
            ..
        } => {
            expr_uses_only_inner_axes_and_invariants(
                lhs,
                axis,
                defined_inside,
                inner_axes,
                ctx,
                visited,
            ) && expr_uses_only_inner_axes_and_invariants(
                rhs,
                axis,
                defined_inside,
                inner_axes,
                ctx,
                visited,
            )
        }
        _ => false,
    }
}

fn extract_linear_axis_coeff(
    expr: &PureExpr,
    axis: AxisId,
    defined_inside: &HashSet<ValId>,
    inner_axes: &HashSet<AxisId>,
    ctx: &ParallelAnalysisCtx<'_>,
) -> Option<SymExpr> {
    let expr = strip_noop_int_cast(expr);
    match expr {
        PureExpr::Axis(a) if *a == axis => Some(SymExpr::Const(1)),
        PureExpr::Val(v) if defined_inside.contains(v) => {
            let def = ctx.val_defs.get(v)?;
            extract_linear_axis_coeff(def, axis, defined_inside, inner_axes, ctx)
        }
        PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs,
            rhs,
            ..
        } => {
            let lhs_has = expr_mentions_axis(lhs, axis, defined_inside, ctx, &mut HashSet::new());
            let rhs_has = expr_mentions_axis(rhs, axis, defined_inside, ctx, &mut HashSet::new());
            match (lhs_has, rhs_has) {
                (true, false) => {
                    if !expr_is_loop_invariant(
                        rhs,
                        axis,
                        defined_inside,
                        inner_axes,
                        ctx,
                        &mut HashSet::new(),
                    ) {
                        return None;
                    }
                    let c_lhs =
                        extract_linear_axis_coeff(lhs, axis, defined_inside, inner_axes, ctx)?;
                    let s_rhs = pure_to_exact_sym(rhs, ctx, &mut HashSet::new())?;
                    Some(SymExpr::Mul(Box::new(c_lhs), Box::new(s_rhs)).simplify())
                }
                (false, true) => {
                    if !expr_is_loop_invariant(
                        lhs,
                        axis,
                        defined_inside,
                        inner_axes,
                        ctx,
                        &mut HashSet::new(),
                    ) {
                        return None;
                    }
                    let c_rhs =
                        extract_linear_axis_coeff(rhs, axis, defined_inside, inner_axes, ctx)?;
                    let s_lhs = pure_to_exact_sym(lhs, ctx, &mut HashSet::new())?;
                    Some(SymExpr::Mul(Box::new(s_lhs), Box::new(c_rhs)).simplify())
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn pure_to_exact_sym(
    expr: &PureExpr,
    ctx: &ParallelAnalysisCtx<'_>,
    visited: &mut HashSet<ValId>,
) -> Option<SymExpr> {
    let expr = strip_noop_int_cast(expr);
    match expr {
        PureExpr::Const(ReferenceScalar::I32(v)) => Some(SymExpr::Const(*v as i64)),
        PureExpr::Const(ReferenceScalar::U32(v)) => Some(SymExpr::Const(*v as i64)),
        PureExpr::Const(ReferenceScalar::U64(v)) => i64::try_from(*v).ok().map(SymExpr::Const),
        PureExpr::Axis(a) => Some(SymExpr::Axis(*a)),
        PureExpr::Extent { tensor, axis } => Some(SymExpr::Extent {
            tensor: *tensor,
            axis: *axis,
        }),
        PureExpr::Val(v) => {
            if let Some(def) = ctx.val_defs.get(v) {
                if !visited.insert(*v) {
                    return None;
                }
                let res = pure_to_exact_sym(def, ctx, visited);
                visited.remove(v);
                res
            } else if let Some((false, lhs, rhs)) = ctx.divrem_defs.get(v) {
                if !visited.insert(*v) {
                    return None;
                }
                let l = pure_to_exact_sym(lhs, ctx, visited);
                let r = pure_to_exact_sym(rhs, ctx, visited);
                visited.remove(v);
                Some(SymExpr::FloorDiv(Box::new(l?), Box::new(r?)).simplify())
            } else {
                Some(SymExpr::Param(*v))
            }
        }
        PureExpr::Binary { op, lhs, rhs, .. } => {
            let l = pure_to_exact_sym(lhs, ctx, visited)?;
            let r = pure_to_exact_sym(rhs, ctx, visited)?;
            let sym = match op {
                PureBinaryOp::Add => SymExpr::Add(Box::new(l), Box::new(r)),
                PureBinaryOp::Sub => SymExpr::Sub(Box::new(l), Box::new(r)),
                PureBinaryOp::Mul => SymExpr::Mul(Box::new(l), Box::new(r)),
                _ => return None,
            };
            Some(sym.simplify())
        }
        _ => None,
    }
}

fn sym_eq(a: &SymExpr, b: &SymExpr) -> bool {
    let a = a.simplify();
    let b = b.simplify();
    if a == b {
        return true;
    }
    if SymExpr::Sub(Box::new(a.clone()), Box::new(b.clone())).simplify() == SymExpr::Const(0) {
        return true;
    }
    match (&a, &b) {
        (SymExpr::Mul(a1, a2), SymExpr::Mul(b1, b2))
        | (SymExpr::Add(a1, a2), SymExpr::Add(b1, b2))
        | (SymExpr::Max(a1, a2), SymExpr::Max(b1, b2))
        | (SymExpr::Min(a1, a2), SymExpr::Min(b1, b2)) => {
            (sym_eq(a1, b1) && sym_eq(a2, b2)) || (sym_eq(a1, b2) && sym_eq(a2, b1))
        }
        _ => false,
    }
}

/// Lower `operand in {values...}` without lossy `i64 as i32` truncation.
///
/// Any literal outside the representable range of `val_dtype` can never equal a
/// value of `val_dtype` (e.g. `1i64 << 32` can never equal an `i32`, and must
/// NEVER truncate to `0`), so it contributes `false` (omitted from the OR chain).
fn lower_in_membership(val: PureExpr, val_dtype: DType, values: &[i64]) -> PureExpr {
    let mut terms = Vec::with_capacity(values.len());
    for &v in values {
        let rhs_const = match val_dtype {
            DType::I32 => match i32::try_from(v) {
                Ok(v32) => ReferenceScalar::I32(v32),
                Err(_) => continue,
            },
            DType::U32 => match u32::try_from(v) {
                Ok(v32) => ReferenceScalar::U32(v32),
                Err(_) => continue,
            },
            DType::U64 => match u64::try_from(v) {
                Ok(v64) => ReferenceScalar::U64(v64),
                Err(_) => continue,
            },
            other => panic!(
                "lift invariant violation: unsupported membership operand dtype {other:?}"
            ),
        };
        terms.push(PureExpr::Binary {
            op: PureBinaryOp::Eq,
            lhs: Box::new(val.clone()),
            rhs: Box::new(PureExpr::Const(rhs_const)),
            dtype: DType::Bool,
        });
    }
    terms
        .into_iter()
        .reduce(|a, b| PureExpr::Binary {
            op: PureBinaryOp::LogicalOr,
            lhs: Box::new(a),
            rhs: Box::new(b),
            dtype: DType::Bool,
        })
        .unwrap_or(PureExpr::Const(ReferenceScalar::Bool(false)))
}

fn sym_is_provably_nonzero(sym: &SymExpr, active_bounds: &[SymExpr]) -> bool {
    let sym = sym.simplify();
    match &sym {
        SymExpr::Const(c) => *c != 0,
        SymExpr::Mul(a, b) => {
            sym_is_provably_nonzero(a, active_bounds) && sym_is_provably_nonzero(b, active_bounds)
        }
        _ => active_bounds.iter().any(|b| sym_eq(&sym, b)),
    }
}

/// Prove `0 <= sum(inner_terms) < upper_bound` from nested `0..end` loop bounds.
fn prove_inner_terms_bounded(
    inner_terms: &[PureExpr],
    upper_bound: &SymExpr,
    inner_axes: &HashSet<AxisId>,
    ctx: &ParallelAnalysisCtx<'_>,
) -> bool {
    if inner_terms.is_empty() {
        return true;
    }
    // Single inner axis `ax` with `0 <= ax < upper_bound`.
    if inner_terms.len() == 1 {
        if let PureExpr::Axis(ax) = strip_noop_int_cast(&inner_terms[0]) {
            if inner_axes.contains(ax) {
                if let Some((start, end, step)) = ctx.loop_bounds.get(ax) {
                    if *start == SymExpr::Const(0)
                        && matches!(step, SymExpr::Const(s) if *s > 0)
                        && sym_eq(end, upper_bound)
                    {
                        return true;
                    }
                }
            }
        }
    }
    // Multi-axis linearization: find a leading term `ax * s` (with `0 <= ax < end`,
    // `end * s == upper_bound`) and recursively prove `0 <= rest < s`.
    for (idx, term) in inner_terms.iter().enumerate() {
        let Some((ax, factor)) = extract_inner_axis_and_factor(term, inner_axes, ctx) else {
            continue;
        };
        let Some((start, end, step)) = ctx.loop_bounds.get(&ax) else {
            continue;
        };
        if *start != SymExpr::Const(0) || !matches!(step, SymExpr::Const(s) if *s > 0) {
            continue;
        }
        let product = SymExpr::Mul(Box::new(end.clone()), Box::new(factor.clone())).simplify();
        if sym_eq(&product, upper_bound) {
            let rest: Vec<PureExpr> = inner_terms
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != idx)
                .map(|(_, t)| t.clone())
                .collect();
            if prove_inner_terms_bounded(&rest, &factor, inner_axes, ctx) {
                return true;
            }
        }
    }
    false
}

fn extract_inner_axis_and_factor(
    expr: &PureExpr,
    inner_axes: &HashSet<AxisId>,
    ctx: &ParallelAnalysisCtx<'_>,
) -> Option<(AxisId, SymExpr)> {
    let expr = strip_noop_int_cast(expr);
    match expr {
        PureExpr::Axis(ax) if inner_axes.contains(ax) => Some((*ax, SymExpr::Const(1))),
        PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs,
            rhs,
            ..
        } => {
            if let PureExpr::Axis(ax) = strip_noop_int_cast(lhs) {
                if inner_axes.contains(ax) {
                    let s = pure_to_exact_sym(rhs, ctx, &mut HashSet::new())?;
                    return Some((*ax, s));
                }
            }
            if let PureExpr::Axis(ax) = strip_noop_int_cast(rhs) {
                if inner_axes.contains(ax) {
                    let s = pure_to_exact_sym(lhs, ctx, &mut HashSet::new())?;
                    return Some((*ax, s));
                }
            }
            None
        }
        _ => None,
    }
}

fn find_repack_dst_batch(stmt: &Stmt, scratch_tid: TensorId) -> Option<Vec<PureExpr>> {
    match stmt {
        Stmt::Repack {
            dst,
            dst_batch_indices,
            ..
        } if *dst == scratch_tid => Some(dst_batch_indices.clone()),
        Stmt::For { body, .. } => body
            .stmts
            .iter()
            .find_map(|(_, s)| find_repack_dst_batch(s, scratch_tid)),
        _ => None,
    }
}

fn rewrite_repack_dst(
    stmt: &mut Stmt,
    scratch_tid: TensorId,
    new_dst: TensorId,
    new_dst_batch: &[PureExpr],
) -> bool {
    match stmt {
        Stmt::Repack {
            dst,
            dst_batch_indices,
            ..
        } if *dst == scratch_tid => {
            *dst = new_dst;
            *dst_batch_indices = new_dst_batch.to_vec();
            true
        }
        Stmt::For { body, .. } => {
            let mut changed = false;
            for (_, s) in &mut body.stmts {
                if rewrite_repack_dst(s, scratch_tid, new_dst, new_dst_batch) {
                    changed = true;
                }
            }
            changed
        }
        _ => false,
    }
}

fn validate_snapshot_tensor_joins(
    body: &Block,
    tensors: &[TensorDecl],
    joins: &[SnapshotTensorJoin],
    entry_name: &str,
) -> Result<(), LiftError> {
    #[derive(Clone, Copy)]
    struct State {
        seen_join: bool,
        arm_mutated: bool,
    }

    fn check_region_value(
        rv: &RegionValue,
        join: &SnapshotTensorJoin,
        entry_name: &str,
        arm_mutated: bool,
    ) -> Result<(), LiftError> {
        match rv {
            RegionValue::Scalar(_, _) => Ok(()),
            RegionValue::Tensor(tid) => {
                if *tid == join.dst_tid && arm_mutated {
                    return Err(LiftError::UnsupportedPrimitive {
                        entry_name: entry_name.to_owned(),
                        primitive: format!("aliased mutable tensor {} join", join.kind),
                    });
                }
                Ok(())
            }
            RegionValue::Tuple(items) => {
                for item in items {
                    check_region_value(item, join, entry_name, arm_mutated)?;
                }
                Ok(())
            }
        }
    }

    fn walk_block(
        block: &Block,
        tensors: &[TensorDecl],
        join: &SnapshotTensorJoin,
        entry_name: &str,
        state: &mut State,
    ) -> Result<(), LiftError> {
        for (sid, stmt) in &block.stmts {
            if *sid == join.join_stmt_id {
                state.seen_join = true;
                continue;
            }
            walk_stmt(stmt, tensors, join, entry_name, state)?;
        }
        if state.seen_join {
            for rv in &block.yields {
                check_region_value(rv, join, entry_name, state.arm_mutated)?;
            }
        }
        Ok(())
    }

    fn walk_stmt(
        stmt: &Stmt,
        tensors: &[TensorDecl],
        join: &SnapshotTensorJoin,
        entry_name: &str,
        state: &mut State,
    ) -> Result<(), LiftError> {
        if !state.seen_join {
            match stmt {
                Stmt::If {
                    then_block,
                    else_block,
                    joins,
                    ..
                } => {
                    let mut t_st = *state;
                    walk_block(then_block, tensors, join, entry_name, &mut t_st)?;
                    if t_st.seen_join {
                        for (_, tv, _) in joins {
                            check_region_value(tv, join, entry_name, t_st.arm_mutated)?;
                        }
                    }
                    let mut e_st = *state;
                    walk_block(else_block, tensors, join, entry_name, &mut e_st)?;
                    if e_st.seen_join {
                        for (_, _, ev) in joins {
                            check_region_value(ev, join, entry_name, e_st.arm_mutated)?;
                        }
                    }
                    state.seen_join = t_st.seen_join || e_st.seen_join;
                    state.arm_mutated = t_st.arm_mutated || e_st.arm_mutated;
                }
                Stmt::For { body, .. } => {
                    walk_block(body, tensors, join, entry_name, state)?;
                }
                Stmt::While {
                    cond_block, body, ..
                } => {
                    walk_block(cond_block, tensors, join, entry_name, state)?;
                    walk_block(body, tensors, join, entry_name, state)?;
                }
                _ => {}
            }
            return Ok(());
        }

        let check_write = |tid: TensorId, arm_mutated: &mut bool| -> Result<(), LiftError> {
            if tid == join.dst_tid {
                return Err(LiftError::UnsupportedPrimitive {
                    entry_name: entry_name.to_owned(),
                    primitive: format!("mutated tensor {} join", join.kind),
                });
            }
            if let Some(decl) = tensors.get(tid.0 as usize) {
                if join.arm_storages.contains(&decl.view.storage) {
                    *arm_mutated = true;
                }
            }
            Ok(())
        };
        let check_read = |tid: TensorId, arm_mutated: bool| -> Result<(), LiftError> {
            if tid == join.dst_tid && arm_mutated {
                return Err(LiftError::UnsupportedPrimitive {
                    entry_name: entry_name.to_owned(),
                    primitive: format!("aliased mutable tensor {} join", join.kind),
                });
            }
            Ok(())
        };

        match stmt {
            Stmt::Store { tensor, .. } => check_write(*tensor, &mut state.arm_mutated)?,
            Stmt::Load { tensor, .. } => check_read(*tensor, state.arm_mutated)?,
            Stmt::Repack { src, dst, .. } => {
                check_read(*src, state.arm_mutated)?;
                check_write(*dst, &mut state.arm_mutated)?;
            }
            Stmt::Atomic { op, tensor, .. } => {
                check_read(*tensor, state.arm_mutated)?;
                if *op != AtomicOp::LoadAcquireU64 {
                    check_write(*tensor, &mut state.arm_mutated)?;
                }
            }
            Stmt::If {
                then_block,
                else_block,
                joins,
                ..
            } => {
                let mut t_st = *state;
                walk_block(then_block, tensors, join, entry_name, &mut t_st)?;
                for (_, tv, _) in joins {
                    check_region_value(tv, join, entry_name, t_st.arm_mutated)?;
                }
                let mut e_st = *state;
                walk_block(else_block, tensors, join, entry_name, &mut e_st)?;
                for (_, _, ev) in joins {
                    check_region_value(ev, join, entry_name, e_st.arm_mutated)?;
                }
                state.arm_mutated = t_st.arm_mutated || e_st.arm_mutated;
            }
            Stmt::For { body, .. } => {
                // 2-pass fixed point catches mutation at end of iteration k
                // followed by read of `dst_tid` in iteration k+1.
                for _ in 0..2 {
                    walk_block(body, tensors, join, entry_name, state)?;
                }
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                for _ in 0..2 {
                    walk_block(cond_block, tensors, join, entry_name, state)?;
                    walk_block(body, tensors, join, entry_name, state)?;
                }
            }
            Stmt::Return { value } => {
                check_region_value(value, join, entry_name, state.arm_mutated)?;
            }
            Stmt::Let { .. } | Stmt::DivRem { .. } | Stmt::Check { .. } => {}
        }
        Ok(())
    }

    for join in joins {
        let mut state = State {
            seen_join: false,
            arm_mutated: false,
        };
        walk_block(body, tensors, join, entry_name, &mut state)?;
    }
    Ok(())
}

// ============================================================================
// Generic Acquire-Prefix Loop Fission
// ============================================================================

fn block_has_load_acquire(block: &Block) -> bool {
    block.stmts.iter().any(|(_, s)| stmt_has_load_acquire(s))
}

fn stmt_has_load_acquire(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Atomic {
            op: AtomicOp::LoadAcquireU64,
            ..
        } => true,
        Stmt::If {
            then_block,
            else_block,
            ..
        } => block_has_load_acquire(then_block) || block_has_load_acquire(else_block),
        Stmt::For { body, .. } => block_has_load_acquire(body),
        Stmt::While {
            cond_block, body, ..
        } => block_has_load_acquire(cond_block) || block_has_load_acquire(body),
        _ => false,
    }
}

fn block_has_disallowed_for_fission(block: &Block) -> bool {
    block
        .stmts
        .iter()
        .any(|(_, s)| stmt_has_disallowed_for_fission(s))
}

fn stmt_has_disallowed_for_fission(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Atomic { op, .. } => *op != AtomicOp::LoadAcquireU64,
        Stmt::Return { .. } | Stmt::While { .. } => true,
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            block_has_disallowed_for_fission(then_block)
                || block_has_disallowed_for_fission(else_block)
        }
        Stmt::For { body, .. } => block_has_disallowed_for_fission(body),
        _ => false,
    }
}

fn block_has_tensor_write(block: &Block) -> bool {
    block.stmts.iter().any(|(_, s)| stmt_has_tensor_write(s))
}

fn stmt_has_tensor_write(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Store { .. } | Stmt::Repack { .. } => true,
        Stmt::Atomic { op, .. } => *op != AtomicOp::LoadAcquireU64,
        Stmt::If {
            then_block,
            else_block,
            ..
        } => block_has_tensor_write(then_block) || block_has_tensor_write(else_block),
        Stmt::For { body, .. } => block_has_tensor_write(body),
        Stmt::While {
            cond_block, body, ..
        } => block_has_tensor_write(cond_block) || block_has_tensor_write(body),
        _ => false,
    }
}

fn block_has_inner_for(block: &Block) -> bool {
    block.stmts.iter().any(|(_, s)| match s {
        Stmt::For { .. } => true,
        Stmt::If {
            then_block,
            else_block,
            ..
        } => block_has_inner_for(then_block) || block_has_inner_for(else_block),
        _ => false,
    })
}

fn collect_block_written_storages(
    block: &Block,
    tensors: &[TensorDecl],
    out: &mut HashSet<StorageId>,
) {
    for (_, s) in &block.stmts {
        match s {
            Stmt::Store { tensor, .. } => {
                if let Some(d) = tensors.get(tensor.0 as usize) {
                    out.insert(d.view.storage);
                }
            }
            Stmt::Repack { dst, .. } => {
                if let Some(d) = tensors.get(dst.0 as usize) {
                    out.insert(d.view.storage);
                }
            }
            Stmt::Atomic { op, tensor, .. } if *op != AtomicOp::LoadAcquireU64 => {
                if let Some(d) = tensors.get(tensor.0 as usize) {
                    out.insert(d.view.storage);
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect_block_written_storages(then_block, tensors, out);
                collect_block_written_storages(else_block, tensors, out);
            }
            Stmt::For { body, .. } => collect_block_written_storages(body, tensors, out),
            Stmt::While {
                cond_block, body, ..
            } => {
                collect_block_written_storages(cond_block, tensors, out);
                collect_block_written_storages(body, tensors, out);
            }
            _ => {}
        }
    }
}

fn collect_block_read_storages(
    block: &Block,
    tensors: &[TensorDecl],
    out: &mut HashSet<StorageId>,
) {
    for (_, s) in &block.stmts {
        match s {
            Stmt::Load { tensor, .. } | Stmt::Atomic { tensor, .. } => {
                if let Some(d) = tensors.get(tensor.0 as usize) {
                    out.insert(d.view.storage);
                }
            }
            Stmt::Repack { src, .. } => {
                if let Some(d) = tensors.get(src.0 as usize) {
                    out.insert(d.view.storage);
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect_block_read_storages(then_block, tensors, out);
                collect_block_read_storages(else_block, tensors, out);
            }
            Stmt::For { body, .. } => collect_block_read_storages(body, tensors, out),
            Stmt::While {
                cond_block, body, ..
            } => {
                collect_block_read_storages(cond_block, tensors, out);
                collect_block_read_storages(body, tensors, out);
            }
            _ => {}
        }
    }
}

fn pure_uses_any_val(expr: &PureExpr, vals: &HashSet<ValId>) -> bool {
    match expr {
        PureExpr::Val(v) => vals.contains(v),
        PureExpr::Axis(_) | PureExpr::Const(_) | PureExpr::Extent { .. } => false,
        PureExpr::Unary { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. }
        | PureExpr::RoundTo { arg, .. } => pure_uses_any_val(arg, vals),
        PureExpr::Binary { lhs, rhs, .. } => {
            pure_uses_any_val(lhs, vals) || pure_uses_any_val(rhs, vals)
        }
        PureExpr::Fma { a, b, c, .. } => {
            pure_uses_any_val(a, vals) || pure_uses_any_val(b, vals) || pure_uses_any_val(c, vals)
        }
        PureExpr::Math { args, .. } => args.iter().any(|a| pure_uses_any_val(a, vals)),
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            pure_uses_any_val(cond, vals)
                || pure_uses_any_val(then_val, vals)
                || pure_uses_any_val(else_val, vals)
        }
    }
}

fn region_value_uses_any_val(rv: &RegionValue, vals: &HashSet<ValId>) -> bool {
    match rv {
        RegionValue::Scalar(e, _) => pure_uses_any_val(e, vals),
        RegionValue::Tensor(_) => false,
        RegionValue::Tuple(items) => items.iter().any(|it| region_value_uses_any_val(it, vals)),
    }
}

fn stmt_uses_any_val(stmt: &Stmt, vals: &HashSet<ValId>) -> bool {
    if vals.is_empty() {
        return false;
    }
    match stmt {
        Stmt::Let { expr, .. } => pure_uses_any_val(expr, vals),
        Stmt::Load { indices, .. } => indices.iter().any(|e| pure_uses_any_val(e, vals)),
        Stmt::Store { indices, value, .. } => {
            indices.iter().any(|e| pure_uses_any_val(e, vals)) || pure_uses_any_val(value, vals)
        }
        Stmt::Repack {
            src_batch_indices,
            src_byte_offset,
            dst_batch_indices,
            row_unit,
            k_unit,
            ..
        } => {
            src_batch_indices.iter().any(|e| pure_uses_any_val(e, vals))
                || src_byte_offset
                    .as_ref()
                    .is_some_and(|e| pure_uses_any_val(e, vals))
                || dst_batch_indices.iter().any(|e| pure_uses_any_val(e, vals))
                || row_unit
                    .as_ref()
                    .is_some_and(|e| pure_uses_any_val(e, vals))
                || pure_uses_any_val(k_unit, vals)
        }
        Stmt::DivRem { lhs, rhs, .. } => {
            pure_uses_any_val(lhs, vals) || pure_uses_any_val(rhs, vals)
        }
        Stmt::Atomic { indices, args, .. } => {
            indices.iter().any(|e| pure_uses_any_val(e, vals))
                || args.iter().any(|e| pure_uses_any_val(e, vals))
        }
        Stmt::If {
            cond,
            then_block,
            else_block,
            joins,
        } => {
            pure_uses_any_val(cond, vals)
                || then_block.stmts.iter().any(|(_, s)| stmt_uses_any_val(s, vals))
                || else_block.stmts.iter().any(|(_, s)| stmt_uses_any_val(s, vals))
                || joins.iter().any(|(_, tv, ev)| {
                    region_value_uses_any_val(tv, vals) || region_value_uses_any_val(ev, vals)
                })
        }
        Stmt::For { carries, body, .. } => {
            carries
                .iter()
                .any(|(_, _, init, next)| pure_uses_any_val(init, vals) || pure_uses_any_val(next, vals))
                || body.stmts.iter().any(|(_, s)| stmt_uses_any_val(s, vals))
        }
        Stmt::While {
            cond_block,
            cond,
            carries,
            body,
            ..
        } => {
            pure_uses_any_val(cond, vals)
                || carries
                    .iter()
                    .any(|(_, _, init, next)| pure_uses_any_val(init, vals) || pure_uses_any_val(next, vals))
                || cond_block.stmts.iter().any(|(_, s)| stmt_uses_any_val(s, vals))
                || body.stmts.iter().any(|(_, s)| stmt_uses_any_val(s, vals))
        }
        Stmt::Check { cond, .. } => pure_uses_any_val(cond, vals),
        Stmt::Return { value } => region_value_uses_any_val(value, vals),
    }
}

fn collect_stmt_defined_vals(stmt: &Stmt, out: &mut HashSet<ValId>) {
    match stmt {
        Stmt::Let { dst, .. } | Stmt::DivRem { dst, .. } | Stmt::Load { dst, .. } => {
            out.insert(*dst);
        }
        Stmt::Atomic { dst_val, .. } => {
            out.insert(*dst_val);
        }
        Stmt::If {
            then_block,
            else_block,
            joins,
            ..
        } => {
            for (_, s) in &then_block.stmts {
                collect_stmt_defined_vals(s, out);
            }
            for (_, s) in &else_block.stmts {
                collect_stmt_defined_vals(s, out);
            }
            for (p, _, _) in joins {
                if let RegionParam::Scalar(v, _) = *p {
                    out.insert(v);
                }
            }
        }
        Stmt::For { carries, body, .. } => {
            for (v, _, _, _) in carries {
                out.insert(*v);
            }
            for (_, s) in &body.stmts {
                collect_stmt_defined_vals(s, out);
            }
        }
        Stmt::While {
            cond_block,
            carries,
            body,
            ..
        } => {
            for (v, _, _, _) in carries {
                out.insert(*v);
            }
            for (_, s) in &cond_block.stmts {
                collect_stmt_defined_vals(s, out);
            }
            for (_, s) in &body.stmts {
                collect_stmt_defined_vals(s, out);
            }
        }
        Stmt::Store { .. } | Stmt::Repack { .. } | Stmt::Check { .. } | Stmt::Return { .. } => {}
    }
}

fn block_may_fail(block: &Block) -> bool {
    block.stmts.iter().any(|(_, s)| stmt_may_fail(s))
}

fn stmt_may_fail(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Check { .. } | Stmt::DivRem { .. } => true,
        Stmt::If {
            then_block,
            else_block,
            ..
        } => block_may_fail(then_block) || block_may_fail(else_block),
        Stmt::For { body, .. } => block_may_fail(body),
        Stmt::While {
            cond_block, body, ..
        } => block_may_fail(cond_block) || block_may_fail(body),
        Stmt::Let { .. }
        | Stmt::Load { .. }
        | Stmt::Store { .. }
        | Stmt::Repack { .. }
        | Stmt::Atomic { .. }
        | Stmt::Return { .. } => false,
    }
}

fn remap_pure_expr(
    expr: &PureExpr,
    axis_map: &HashMap<AxisId, AxisId>,
    val_map: &HashMap<ValId, ValId>,
) -> PureExpr {
    match expr {
        PureExpr::Axis(a) => PureExpr::Axis(axis_map.get(a).copied().unwrap_or(*a)),
        PureExpr::Val(v) => PureExpr::Val(val_map.get(v).copied().unwrap_or(*v)),
        PureExpr::Const(c) => PureExpr::Const(*c),
        PureExpr::Extent { tensor, axis } => PureExpr::Extent {
            tensor: *tensor,
            axis: *axis,
        },
        PureExpr::Unary { op, arg, dtype } => PureExpr::Unary {
            op: *op,
            arg: Box::new(remap_pure_expr(arg, axis_map, val_map)),
            dtype: *dtype,
        },
        PureExpr::Binary {
            op,
            lhs,
            rhs,
            dtype,
        } => PureExpr::Binary {
            op: *op,
            lhs: Box::new(remap_pure_expr(lhs, axis_map, val_map)),
            rhs: Box::new(remap_pure_expr(rhs, axis_map, val_map)),
            dtype: *dtype,
        },
        PureExpr::Cast { arg, from, to } => PureExpr::Cast {
            arg: Box::new(remap_pure_expr(arg, axis_map, val_map)),
            from: *from,
            to: *to,
        },
        PureExpr::Bitcast { arg, to } => PureExpr::Bitcast {
            arg: Box::new(remap_pure_expr(arg, axis_map, val_map)),
            to: *to,
        },
        PureExpr::Math { op, args, dtype } => PureExpr::Math {
            op: *op,
            args: args
                .iter()
                .map(|a| remap_pure_expr(a, axis_map, val_map))
                .collect(),
            dtype: *dtype,
        },
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            dtype,
        } => PureExpr::Select {
            cond: Box::new(remap_pure_expr(cond, axis_map, val_map)),
            then_val: Box::new(remap_pure_expr(then_val, axis_map, val_map)),
            else_val: Box::new(remap_pure_expr(else_val, axis_map, val_map)),
            dtype: *dtype,
        },
        PureExpr::Fma { a, b, c, dtype } => PureExpr::Fma {
            a: Box::new(remap_pure_expr(a, axis_map, val_map)),
            b: Box::new(remap_pure_expr(b, axis_map, val_map)),
            c: Box::new(remap_pure_expr(c, axis_map, val_map)),
            dtype: *dtype,
        },
        PureExpr::RoundTo { arg, repr, dtype } => PureExpr::RoundTo {
            arg: Box::new(remap_pure_expr(arg, axis_map, val_map)),
            repr: *repr,
            dtype: *dtype,
        },
    }
}

fn remap_sym_expr(
    expr: &SymExpr,
    axis_map: &HashMap<AxisId, AxisId>,
    val_map: &HashMap<ValId, ValId>,
) -> SymExpr {
    match expr {
        SymExpr::Const(c) => SymExpr::Const(*c),
        SymExpr::Param(v) => SymExpr::Param(*val_map.get(v).unwrap_or(v)),
        SymExpr::Axis(ax) => SymExpr::Axis(*axis_map.get(ax).unwrap_or(ax)),
        SymExpr::Extent { tensor, axis } => SymExpr::Extent {
            tensor: *tensor,
            axis: *axis,
        },
        SymExpr::Add(a, b) => SymExpr::Add(
            Box::new(remap_sym_expr(a, axis_map, val_map)),
            Box::new(remap_sym_expr(b, axis_map, val_map)),
        ),
        SymExpr::Sub(a, b) => SymExpr::Sub(
            Box::new(remap_sym_expr(a, axis_map, val_map)),
            Box::new(remap_sym_expr(b, axis_map, val_map)),
        ),
        SymExpr::Mul(a, b) => SymExpr::Mul(
            Box::new(remap_sym_expr(a, axis_map, val_map)),
            Box::new(remap_sym_expr(b, axis_map, val_map)),
        ),
        SymExpr::FloorDiv(a, b) => SymExpr::FloorDiv(
            Box::new(remap_sym_expr(a, axis_map, val_map)),
            Box::new(remap_sym_expr(b, axis_map, val_map)),
        ),
        SymExpr::CeilDiv(a, b) => SymExpr::CeilDiv(
            Box::new(remap_sym_expr(a, axis_map, val_map)),
            Box::new(remap_sym_expr(b, axis_map, val_map)),
        ),
        SymExpr::Max(a, b) => SymExpr::Max(
            Box::new(remap_sym_expr(a, axis_map, val_map)),
            Box::new(remap_sym_expr(b, axis_map, val_map)),
        ),
        SymExpr::Min(a, b) => SymExpr::Min(
            Box::new(remap_sym_expr(a, axis_map, val_map)),
            Box::new(remap_sym_expr(b, axis_map, val_map)),
        ),
    }
}

fn remap_region_value(
    rv: &RegionValue,
    axis_map: &HashMap<AxisId, AxisId>,
    val_map: &HashMap<ValId, ValId>,
) -> RegionValue {
    match rv {
        RegionValue::Scalar(e, dt) => RegionValue::Scalar(remap_pure_expr(e, axis_map, val_map), *dt),
        RegionValue::Tensor(t) => RegionValue::Tensor(*t),
        RegionValue::Tuple(items) => RegionValue::Tuple(
            items
                .iter()
                .map(|i| remap_region_value(i, axis_map, val_map))
                .collect(),
        ),
    }
}

fn collect_pure_used_vals(expr: &PureExpr, out: &mut HashSet<ValId>) {
    match expr {
        PureExpr::Val(v) => {
            out.insert(*v);
        }
        PureExpr::Const(_) | PureExpr::Axis(_) | PureExpr::Extent { .. } => {}
        PureExpr::Unary { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. }
        | PureExpr::RoundTo { arg, .. } => collect_pure_used_vals(arg, out),
        PureExpr::Binary { lhs, rhs, .. } => {
            collect_pure_used_vals(lhs, out);
            collect_pure_used_vals(rhs, out);
        }
        PureExpr::Math { args, .. } => {
            for a in args {
                collect_pure_used_vals(a, out);
            }
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            collect_pure_used_vals(cond, out);
            collect_pure_used_vals(then_val, out);
            collect_pure_used_vals(else_val, out);
        }
        PureExpr::Fma { a, b, c, .. } => {
            collect_pure_used_vals(a, out);
            collect_pure_used_vals(b, out);
            collect_pure_used_vals(c, out);
        }
    }
}

fn collect_sym_used_vals(expr: &SymExpr, out: &mut HashSet<ValId>) {
    match expr {
        SymExpr::Param(v) => {
            out.insert(*v);
        }
        SymExpr::Const(_) | SymExpr::Axis(_) | SymExpr::Extent { .. } => {}
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::FloorDiv(a, b)
        | SymExpr::CeilDiv(a, b)
        | SymExpr::Min(a, b)
        | SymExpr::Max(a, b) => {
            collect_sym_used_vals(a, out);
            collect_sym_used_vals(b, out);
        }
    }
}

fn collect_region_value_used_vals(rv: &RegionValue, out: &mut HashSet<ValId>) {
    match rv {
        RegionValue::Scalar(e, _) => collect_pure_used_vals(e, out),
        RegionValue::Tensor(_) => {}
        RegionValue::Tuple(items) => {
            for item in items {
                collect_region_value_used_vals(item, out);
            }
        }
    }
}

fn collect_stmt_used_vals(stmt: &Stmt, out: &mut HashSet<ValId>) {
    match stmt {
        Stmt::Let { expr, .. } => collect_pure_used_vals(expr, out),
        Stmt::DivRem { lhs, rhs, .. } => {
            collect_pure_used_vals(lhs, out);
            collect_pure_used_vals(rhs, out);
        }
        Stmt::Load { indices, .. } => {
            for idx in indices {
                collect_pure_used_vals(idx, out);
            }
        }
        Stmt::Store { indices, value, .. } => {
            for idx in indices {
                collect_pure_used_vals(idx, out);
            }
            collect_pure_used_vals(value, out);
        }
        Stmt::Repack {
            src_batch_indices,
            dst_batch_indices,
            ..
        } => {
            for idx in src_batch_indices {
                collect_pure_used_vals(idx, out);
            }
            for idx in dst_batch_indices {
                collect_pure_used_vals(idx, out);
            }
        }
        Stmt::Atomic { indices, args, .. } => {
            for idx in indices {
                collect_pure_used_vals(idx, out);
            }
            for arg in args {
                collect_pure_used_vals(arg, out);
            }
        }
        Stmt::If {
            cond,
            then_block,
            else_block,
            joins,
        } => {
            collect_pure_used_vals(cond, out);
            for (_, s) in &then_block.stmts {
                collect_stmt_used_vals(s, out);
            }
            for (_, s) in &else_block.stmts {
                collect_stmt_used_vals(s, out);
            }
            for (_, tv, ev) in joins {
                collect_region_value_used_vals(tv, out);
                collect_region_value_used_vals(ev, out);
            }
        }
        Stmt::For {
            start,
            end,
            step,
            carries,
            body,
            ..
        } => {
            collect_sym_used_vals(start, out);
            collect_sym_used_vals(end, out);
            collect_sym_used_vals(step, out);
            for (_, _, init, next) in carries {
                collect_pure_used_vals(init, out);
                collect_pure_used_vals(next, out);
            }
            for (_, s) in &body.stmts {
                collect_stmt_used_vals(s, out);
            }
        }
        Stmt::While {
            cond_block,
            cond,
            carries,
            body,
            ..
        } => {
            collect_pure_used_vals(cond, out);
            for (_, _, init, next) in carries {
                collect_pure_used_vals(init, out);
                collect_pure_used_vals(next, out);
            }
            for (_, s) in &cond_block.stmts {
                collect_stmt_used_vals(s, out);
            }
            for (_, s) in &body.stmts {
                collect_stmt_used_vals(s, out);
            }
        }
        Stmt::Check { cond, .. } => collect_pure_used_vals(cond, out),
        Stmt::Return { value } => collect_region_value_used_vals(value, out),
    }
}

fn stmt_is_cloneable_for_acquire_prepass(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Let { .. }
        | Stmt::DivRem { .. }
        | Stmt::Load { .. }
        | Stmt::Store { .. }
        | Stmt::Atomic { .. }
        | Stmt::Check { .. } => true,
        Stmt::If {
            then_block,
            else_block,
            joins,
            ..
        } => {
            joins
                .iter()
                .all(|(param, _, _)| matches!(param, RegionParam::Scalar(_, _)))
                && block_is_cloneable_for_acquire_prepass(then_block)
                && block_is_cloneable_for_acquire_prepass(else_block)
        }
        Stmt::For { .. } | Stmt::While { .. } | Stmt::Repack { .. } | Stmt::Return { .. } => false,
    }
}

fn block_is_cloneable_for_acquire_prepass(block: &Block) -> bool {
    block
        .stmts
        .iter()
        .all(|(_, s)| stmt_is_cloneable_for_acquire_prepass(s))
}

fn clone_block_with_fresh_ids(
    lifter: &mut Lifter<'_>,
    block: &Block,
    new_scope: ControlScopeId,
    new_domain: WorkDomainId,
    axis_map: &mut HashMap<AxisId, AxisId>,
    val_map: &mut HashMap<ValId, ValId>,
) -> Option<Block> {
    let mut new_stmts = Vec::with_capacity(block.stmts.len());
    for (_, stmt) in &block.stmts {
        let cloned = match stmt {
            Stmt::Let { dst, expr, dtype } => {
                let new_dst = lifter.fresh_val();
                let new_expr = remap_pure_expr(expr, axis_map, val_map);
                val_map.insert(*dst, new_dst);
                lifter.val_dtypes.insert(new_dst, *dtype);
                Stmt::Let {
                    dst: new_dst,
                    expr: new_expr,
                    dtype: *dtype,
                }
            }
            Stmt::DivRem {
                dst,
                lhs,
                rhs,
                is_rem,
                dtype,
            } => {
                let new_dst = lifter.fresh_val();
                let new_lhs = remap_pure_expr(lhs, axis_map, val_map);
                let new_rhs = remap_pure_expr(rhs, axis_map, val_map);
                val_map.insert(*dst, new_dst);
                lifter.val_dtypes.insert(new_dst, *dtype);
                Stmt::DivRem {
                    dst: new_dst,
                    lhs: new_lhs,
                    rhs: new_rhs,
                    is_rem: *is_rem,
                    dtype: *dtype,
                }
            }
            Stmt::Load {
                dst,
                tensor,
                indices,
                dtype,
                component,
                ..
            } => {
                let new_dst = lifter.fresh_val();
                let new_indices = indices
                    .iter()
                    .map(|e| remap_pure_expr(e, axis_map, val_map))
                    .collect();
                val_map.insert(*dst, new_dst);
                lifter.val_dtypes.insert(new_dst, *dtype);
                Stmt::Load {
                    scope: new_scope,
                    dst: new_dst,
                    tensor: *tensor,
                    indices: new_indices,
                    dtype: *dtype,
                    component: *component,
                }
            }
            Stmt::Store {
                tensor,
                indices,
                value,
                ..
            } => Stmt::Store {
                scope: new_scope,
                tensor: *tensor,
                indices: indices
                    .iter()
                    .map(|e| remap_pure_expr(e, axis_map, val_map))
                    .collect(),
                value: remap_pure_expr(value, axis_map, val_map),
            },
            Stmt::Atomic {
                dst_val,
                op,
                tensor,
                indices,
                args,
                ordering,
                scope,
                dtype,
                slot_view,
                ..
            } => {
                let new_dst = lifter.fresh_val();
                let new_indices = indices
                    .iter()
                    .map(|e| remap_pure_expr(e, axis_map, val_map))
                    .collect();
                let new_args = args
                    .iter()
                    .map(|e| remap_pure_expr(e, axis_map, val_map))
                    .collect();
                let new_slot_view = slot_view.as_ref().map(|sv| match sv {
                    crate::SlotViewBound::Contiguous {
                        last_extent,
                        last_index,
                        proven_divisors,
                        phys_proven_min_extent,
                        view_proven_min_extent,
                        ring_slot,
                    } => crate::SlotViewBound::Contiguous {
                        last_extent: remap_sym_expr(last_extent, axis_map, val_map),
                        last_index: remap_pure_expr(last_index, axis_map, val_map),
                        proven_divisors: proven_divisors
                            .iter()
                            .map(|(e, d)| (remap_sym_expr(e, axis_map, val_map), *d))
                            .collect(),
                        phys_proven_min_extent: *phys_proven_min_extent,
                        view_proven_min_extent: *view_proven_min_extent,
                        ring_slot: ring_slot.as_ref().map(|r| crate::RingSlotRef {
                            tensor: r.tensor,
                            slot_expr: remap_pure_expr(&r.slot_expr, axis_map, val_map),
                            gen_expr: remap_pure_expr(&r.gen_expr, axis_map, val_map),
                            record_bytes: r.record_bytes,
                            origin_align_bytes: r.origin_align_bytes,
                            writable: r.writable,
                            min_bytes: r.min_bytes,
                        }),
                    },
                    crate::SlotViewBound::NonContiguous => crate::SlotViewBound::NonContiguous,
                });
                val_map.insert(*dst_val, new_dst);
                lifter.val_dtypes.insert(new_dst, *dtype);
                Stmt::Atomic {
                    scope_id: new_scope,
                    dst_val: new_dst,
                    op: *op,
                    tensor: *tensor,
                    indices: new_indices,
                    args: new_args,
                    ordering: *ordering,
                    scope: *scope,
                    dtype: *dtype,
                    slot_view: new_slot_view,
                }
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
                joins,
            } => {
                let new_cond = remap_pure_expr(cond, axis_map, val_map);
                let t_scope = lifter.fresh_scope();
                let t_domain = lifter.fresh_domain();
                let mut t_val_map = val_map.clone();
                let new_then = clone_block_with_fresh_ids(
                    lifter,
                    then_block,
                    t_scope,
                    t_domain,
                    axis_map,
                    &mut t_val_map,
                )?;
                lifter.record_domain(
                    t_domain,
                    WorkDomainKind::StraightLine,
                    stmts_have_side_effect(&new_then.stmts),
                );
                let e_scope = lifter.fresh_scope();
                let e_domain = lifter.fresh_domain();
                let mut e_val_map = val_map.clone();
                let new_else = clone_block_with_fresh_ids(
                    lifter,
                    else_block,
                    e_scope,
                    e_domain,
                    axis_map,
                    &mut e_val_map,
                )?;
                lifter.record_domain(
                    e_domain,
                    WorkDomainKind::StraightLine,
                    stmts_have_side_effect(&new_else.stmts),
                );
                let mut new_joins = Vec::with_capacity(joins.len());
                for (param, tv, ev) in joins {
                    let RegionParam::Scalar(orig_v, dt) = param else {
                        return None;
                    };
                    let new_v = lifter.fresh_val();
                    val_map.insert(*orig_v, new_v);
                    lifter.val_dtypes.insert(new_v, *dt);
                    new_joins.push((
                        RegionParam::Scalar(new_v, *dt),
                        remap_region_value(tv, axis_map, &t_val_map),
                        remap_region_value(ev, axis_map, &e_val_map),
                    ));
                }
                Stmt::If {
                    cond: new_cond,
                    then_block: new_then,
                    else_block: new_else,
                    joins: new_joins,
                }
            }
            Stmt::Check { cond, code } => Stmt::Check {
                cond: remap_pure_expr(cond, axis_map, val_map),
                code: *code,
            },
            _ => return None,
        };
        let sid = lifter.fresh_stmt();
        new_stmts.push((sid, cloned));
    }
    let new_yields = block
        .yields
        .iter()
        .map(|rv| remap_region_value(rv, axis_map, val_map))
        .collect();
    Some(Block {
        scope: new_scope,
        domain: new_domain,
        params: Vec::new(),
        stmts: new_stmts,
        yields: new_yields,
        local_scratches: Vec::new(),
    })
}

/// Generic acquire-prefix loop fission:
/// When a carry-free sequential `Stmt::For` nest contains `LoadAcquireU64`
/// strictly inside store-free scalar-producing statements whose read storages
/// are disjoint from all storages written in the nest, and the loop body has
/// inner `Stmt::For` compute work, split the acquire prefix into a preceding
/// strictly-sequential loop nest writing per-iteration scratch tensors, then
/// load those scratch tensors in the remaining compute loop nest.
///
/// This preserves exact sequential `LoadAcquireU64` ordering across all
/// iterations while allowing `analyze_parallel_loops` to parallelize the
/// `LoadAcquireU64`-free compute loop nest.
fn fission_acquire_prefix_loops(lifter: &mut Lifter<'_>, root_body: &mut Block) {
    let mut i = 0usize;
    while i < root_body.stmts.len() {
        let should_try = matches!(
            &root_body.stmts[i].1,
            Stmt::For {
                start,
                step,
                carries,
                parallel: false,
                body,
                ..
            } if start.simplify() == SymExpr::Const(0)
                && step.simplify() == SymExpr::Const(1)
                && carries.is_empty()
                && block_has_load_acquire(body)
                && !block_has_disallowed_for_fission(body)
        );
        if !should_try {
            i += 1;
            continue;
        }
        if let Some(pre_pass_stmt) = try_fission_for_nest(lifter, &mut root_body.stmts[i].1, root_body.scope) {
            let sid = lifter.fresh_stmt();
            root_body.stmts.insert(i, (sid, pre_pass_stmt));
            i += 2;
        } else {
            i += 1;
        }
    }
}

fn try_fission_for_nest(
    lifter: &mut Lifter<'_>,
    outer_stmt: &mut Stmt,
    enclosing_scope: ControlScopeId,
) -> Option<Stmt> {
    // 1. Peel consecutive nested carry-free 0..end step 1 `For` loops that
    //    contain `LoadAcquireU64`, allowing only store-free scalar preamble
    //    stmts before the nested `For` and no stmts after it.
    struct PeeledLevel {
        axis: AxisId,
        end: SymExpr,
        preamble_stmts: Vec<(StmtId, Stmt)>,
    }

    let mut peeled: Vec<PeeledLevel> = Vec::new();
    {
        let mut cur: &Stmt = outer_stmt;
        loop {
            let Stmt::For {
                axis,
                start,
                end,
                step,
                carries,
                parallel: false,
                body,
                ..
            } = cur
            else {
                break;
            };
            if start.simplify() != SymExpr::Const(0)
                || step.simplify() != SymExpr::Const(1)
                || !carries.is_empty()
            {
                return None;
            }
            // Check if this loop body is `[store-free preamble..., nested For with LoadAcquireU64]`
            let acq_for_pos = body.stmts.iter().position(|(_, s)| {
                matches!(
                    s,
                    Stmt::For {
                        start,
                        step,
                        carries,
                        parallel: false,
                        body: inner_b,
                        ..
                    } if start.simplify() == SymExpr::Const(0)
                        && step.simplify() == SymExpr::Const(1)
                        && carries.is_empty()
                        && block_has_load_acquire(inner_b)
                )
            });
            if let Some(pos) = acq_for_pos {
                let prefix_ok = body.stmts[..pos]
                    .iter()
                    .all(|(_, s)| !stmt_has_tensor_write(s) && !stmt_has_load_acquire(s));
                let suffix_empty = pos + 1 == body.stmts.len();
                if prefix_ok && suffix_empty {
                    peeled.push(PeeledLevel {
                        axis: *axis,
                        end: end.clone(),
                        preamble_stmts: body.stmts[..pos].to_vec(),
                    });
                    cur = &body.stmts[pos].1;
                    continue;
                }
            }
            // Innermost loop containing `LoadAcquireU64`.
            if !block_has_inner_for(body) {
                return None;
            }
            peeled.push(PeeledLevel {
                axis: *axis,
                end: end.clone(),
                preamble_stmts: Vec::new(),
            });
            break;
        }
    }
    if peeled.is_empty() {
        return None;
    }

    // 2. Collect all written StorageIds across the entire outer loop nest.
    let mut written_storages = HashSet::new();
    if let Stmt::For { body, .. } = outer_stmt {
        collect_block_written_storages(body, &lifter.tensors, &mut written_storages);
    }

    // 3. Extract the acquire-prefix slice from the innermost peeled loop body,
    //    recording every `(ValId, DType)` produced by acquire leaf stmts.
    struct ExtractedAcquire {
        val: ValId,
        dtype: DType,
    }

    fn extract_acquire_block(
        block: &Block,
        extracted: &mut Vec<ExtractedAcquire>,
        extracted_vals: &mut HashSet<ValId>,
        omitted_vals: &mut HashSet<ValId>,
    ) -> Option<Block> {
        let mut pre_stmts = Vec::new();
        for (sid, stmt) in &block.stmts {
            if stmt_has_load_acquire(stmt) {
                // Case A: store-free acquire leaf (`Atomic(LoadAcquireU64)` or `If` with scalar joins).
                if !stmt_has_tensor_write(stmt) {
                    match stmt {
                        Stmt::Atomic {
                            op: AtomicOp::LoadAcquireU64,
                            dst_val,
                            dtype,
                            ..
                        } => {
                            if stmt_uses_any_val(stmt, omitted_vals) {
                                return None;
                            }
                            extracted.push(ExtractedAcquire {
                                val: *dst_val,
                                dtype: *dtype,
                            });
                            extracted_vals.insert(*dst_val);
                            pre_stmts.push((*sid, stmt.clone()));
                            continue;
                        }
                        Stmt::If { joins, .. }
                            if !joins.is_empty()
                                && joins
                                    .iter()
                                    .all(|(p, _, _)| matches!(p, RegionParam::Scalar(_, _))) =>
                        {
                            if stmt_uses_any_val(stmt, omitted_vals) {
                                return None;
                            }
                            for (p, _, _) in joins {
                                if let RegionParam::Scalar(v, dt) = *p {
                                    extracted.push(ExtractedAcquire { val: v, dtype: dt });
                                    extracted_vals.insert(v);
                                }
                            }
                            pre_stmts.push((*sid, stmt.clone()));
                            continue;
                        }
                        _ => {}
                    }
                }
                // Case B: guarding `Stmt::If { else_block empty, joins empty }` containing acquire + compute.
                if let Stmt::If {
                    cond,
                    then_block,
                    else_block,
                    joins,
                } = stmt
                {
                    if else_block.stmts.is_empty()
                        && joins.is_empty()
                        && !pure_uses_any_val(cond, extracted_vals)
                        && !pure_uses_any_val(cond, omitted_vals)
                    {
                        let sliced_then = extract_acquire_block(
                            then_block,
                            extracted,
                            extracted_vals,
                            omitted_vals,
                        )?;
                        pre_stmts.push((
                            *sid,
                            Stmt::If {
                                cond: cond.clone(),
                                then_block: sliced_then,
                                else_block: else_block.clone(),
                                joins: Vec::new(),
                            },
                        ));
                        continue;
                    }
                }
                return None;
            } else {
                // Non-acquire statement: keep in pre-pass only if store-free and
                // independent of both acquire-produced and omitted values.
                if !stmt_has_tensor_write(stmt)
                    && !stmt_uses_any_val(stmt, extracted_vals)
                    && !stmt_uses_any_val(stmt, omitted_vals)
                {
                    pre_stmts.push((*sid, stmt.clone()));
                } else {
                    collect_stmt_defined_vals(stmt, omitted_vals);
                }
            }
        }
        Some(Block {
            scope: block.scope,
            domain: block.domain,
            params: Vec::new(),
            stmts: pre_stmts,
            yields: Vec::new(),
            local_scratches: Vec::new(),
        })
    }

    // Navigate to innermost peeled loop body.
    let innermost_body_ref: &Block = {
        let mut cur: &Stmt = outer_stmt;
        for _ in 0..(peeled.len() - 1) {
            if let Stmt::For { body, .. } = cur {
                cur = &body.stmts.last()?.1;
            } else {
                return None;
            }
        }
        if let Stmt::For { body, .. } = cur {
            body
        } else {
            return None;
        }
    };

    let mut extracted = Vec::new();
    let mut extracted_vals = HashSet::new();
    let mut omitted_vals = HashSet::new();
    let mut pre_innermost_block = extract_acquire_block(
        innermost_body_ref,
        &mut extracted,
        &mut extracted_vals,
        &mut omitted_vals,
    )?;
    if extracted.is_empty() {
        return None;
    }

    // Reject `MayFail` (`Stmt::Check` / trapping `Stmt::DivRem`) inside the
    // loop body or peeled preambles when the loop writes to caller-visible `InOut`
    // storage, since fission would speculate later-iteration acquires or traps
    // ahead of earlier-iteration observable writes (writes to `Scratch` or fresh
    // return `Output` tensors are not observable if the kernel traps before returning).
    let has_observable_inout_write = lifter
        .tensors
        .iter()
        .any(|d| written_storages.contains(&d.view.storage) && d.role == TensorRole::InOut);
    if has_observable_inout_write {
        let preamble_may_fail = peeled
            .iter()
            .any(|lvl| lvl.preamble_stmts.iter().any(|(_, s)| stmt_may_fail(s)));
        if preamble_may_fail || block_may_fail(&pre_innermost_block) {
            return None;
        }
    }

    // 3b. Prune `pre_innermost_block` and peeled preambles to the true backward
    //     dependency slice of the extracted acquires (plus preceding `Stmt::Check`
    //     guards), so independent unrelated statements (e.g. store-free `Stmt::For`
    //     reductions) are never pulled into the acquire pre-pass.
    fn prune_block_to_acquire_slice(block: &mut Block, needed_vals: &mut HashSet<ValId>) {
        let mut kept_rev = Vec::with_capacity(block.stmts.len());
        let mut seen_acquire = false;
        for (sid, mut stmt) in block.stmts.drain(..).rev() {
            if stmt_has_load_acquire(&stmt) {
                match &mut stmt {
                    Stmt::If {
                        cond,
                        then_block,
                        else_block,
                        joins,
                    } if joins.is_empty() && else_block.stmts.is_empty() => {
                        prune_block_to_acquire_slice(then_block, needed_vals);
                        collect_pure_used_vals(cond, needed_vals);
                    }
                    _ => {
                        collect_stmt_used_vals(&stmt, needed_vals);
                    }
                }
                seen_acquire = true;
                kept_rev.push((sid, stmt));
            } else if matches!(&stmt, Stmt::Check { .. }) && seen_acquire {
                collect_stmt_used_vals(&stmt, needed_vals);
                kept_rev.push((sid, stmt));
            } else {
                let mut defs = HashSet::new();
                collect_stmt_defined_vals(&stmt, &mut defs);
                if defs.iter().any(|v| needed_vals.contains(v)) {
                    collect_stmt_used_vals(&stmt, needed_vals);
                    kept_rev.push((sid, stmt));
                }
            }
        }
        kept_rev.reverse();
        block.stmts = kept_rev;
    }

    let mut needed_vals = HashSet::new();
    prune_block_to_acquire_slice(&mut pre_innermost_block, &mut needed_vals);
    if let Some(last_lvl) = peeled.last() {
        collect_sym_used_vals(&last_lvl.end, &mut needed_vals);
    }
    for lvl in peeled.iter_mut().rev().skip(1) {
        let mut kept_rev = Vec::with_capacity(lvl.preamble_stmts.len());
        for (sid, stmt) in lvl.preamble_stmts.drain(..).rev() {
            if matches!(&stmt, Stmt::Check { .. }) {
                collect_stmt_used_vals(&stmt, &mut needed_vals);
                kept_rev.push((sid, stmt));
            } else {
                let mut defs = HashSet::new();
                collect_stmt_defined_vals(&stmt, &mut defs);
                if defs.iter().any(|v| needed_vals.contains(v)) {
                    collect_stmt_used_vals(&stmt, &mut needed_vals);
                    kept_rev.push((sid, stmt));
                }
            }
        }
        kept_rev.reverse();
        lvl.preamble_stmts = kept_rev;
        collect_sym_used_vals(&lvl.end, &mut needed_vals);
    }

    // 3c. Fail closed cleanly if any statement required by the acquire slice is
    //     unsupported by pre-pass cloning (e.g., an inner `Stmt::For` or `Stmt::While`
    //     whose result feeds an acquire index) — never panic.
    if !block_is_cloneable_for_acquire_prepass(&pre_innermost_block)
        || peeled.iter().any(|lvl| {
            lvl.preamble_stmts
                .iter()
                .any(|(_, s)| !stmt_is_cloneable_for_acquire_prepass(s))
        })
    {
        return None;
    }

    // 4. Verify all read storages in the pre-pass (including peeled preambles)
    //    are disjoint from `written_storages`.
    let mut pre_read_storages = HashSet::new();
    for lvl in &peeled {
        let tmp_block = Block {
            scope: enclosing_scope,
            domain: WorkDomainId(0),
            params: Vec::new(),
            stmts: lvl.preamble_stmts.clone(),
            yields: Vec::new(),
            local_scratches: Vec::new(),
        };
        collect_block_read_storages(&tmp_block, &lifter.tensors, &mut pre_read_storages);
    }
    collect_block_read_storages(&pre_innermost_block, &lifter.tensors, &mut pre_read_storages);
    if pre_read_storages
        .iter()
        .any(|s| written_storages.contains(s))
    {
        return None;
    }

    // 5. Allocate one scratch tensor `[end_0, ..., end_{k-1}]` per extracted scalar.
    let extents: Vec<SymExpr> = peeled.iter().map(|l| l.end.clone()).collect();
    let orig_axes: Vec<AxisId> = peeled.iter().map(|l| l.axis).collect();
    let orig_axis_exprs: Vec<PureExpr> = orig_axes.iter().map(|&a| PureExpr::Axis(a)).collect();

    let mut val_to_scratch: HashMap<ValId, (TensorId, DType)> = HashMap::new();
    for ex in &extracted {
        let repr = registry::dense(ex.dtype);
        let tid = lifter.alloc_scratch_tensor(repr, extents.clone(), enclosing_scope);
        val_to_scratch.insert(ex.val, (tid, ex.dtype));
    }

    // 6. Insert `Stmt::Store` into each scratch tensor right after its acquire leaf
    //    inside `pre_innermost_block` (so it stays under the exact same `if` guards).
    fn append_scratch_stores(
        block: &mut Block,
        val_to_scratch: &HashMap<ValId, (TensorId, DType)>,
        axis_exprs: &[PureExpr],
        lifter: &mut Lifter<'_>,
    ) {
        let mut out_stmts = Vec::with_capacity(block.stmts.len());
        for (sid, mut stmt) in std::mem::take(&mut block.stmts) {
            let mut produced: Vec<ValId> = Vec::new();
            match &mut stmt {
                Stmt::Atomic {
                    op: AtomicOp::LoadAcquireU64,
                    dst_val,
                    ..
                } if val_to_scratch.contains_key(dst_val) => {
                    produced.push(*dst_val);
                }
                Stmt::If {
                    then_block, joins, ..
                } => {
                    if !joins.is_empty() {
                        for (p, _, _) in joins.iter() {
                            if let RegionParam::Scalar(v, _) = *p {
                                if val_to_scratch.contains_key(&v) {
                                    produced.push(v);
                                }
                            }
                        }
                    } else {
                        append_scratch_stores(then_block, val_to_scratch, axis_exprs, lifter);
                    }
                }
                _ => {}
            }
            out_stmts.push((sid, stmt));
            for v in produced {
                let (tid, _) = val_to_scratch[&v];
                let store_sid = lifter.fresh_stmt();
                out_stmts.push((
                    store_sid,
                    Stmt::Store {
                        scope: block.scope,
                        tensor: tid,
                        indices: axis_exprs.to_vec(),
                        value: PureExpr::Val(v),
                    },
                ));
            }
        }
        block.stmts = out_stmts;
    }

    append_scratch_stores(
        &mut pre_innermost_block,
        &val_to_scratch,
        &orig_axis_exprs,
        lifter,
    );

    // 7. Build the fresh sequential acquire pre-pass `Stmt::For` nest with fresh IDs
    //    BEFORE mutating `outer_stmt`, so any unsupported construct declines fission
    //    cleanly without partially rewriting the compute loop.
    let mut axis_map: HashMap<AxisId, AxisId> = HashMap::new();
    let mut val_map: HashMap<ValId, ValId> = HashMap::new();
    let mut fresh_levels: Vec<(AxisId, SymExpr, ControlScopeId, WorkDomainId, Block)> =
        Vec::with_capacity(peeled.len());
    for (idx, lvl) in peeled.iter().enumerate() {
        let new_ax = lifter.fresh_axis();
        axis_map.insert(lvl.axis, new_ax);
        let new_scope = lifter.fresh_scope();
        let new_domain = lifter.fresh_domain();
        let src_block = if idx + 1 == peeled.len() {
            &pre_innermost_block
        } else {
            &Block {
                scope: new_scope,
                domain: new_domain,
                params: Vec::new(),
                stmts: lvl.preamble_stmts.clone(),
                yields: Vec::new(),
                local_scratches: Vec::new(),
            }
        };
        let cloned_block = clone_block_with_fresh_ids(
            lifter,
            src_block,
            new_scope,
            new_domain,
            &mut axis_map,
            &mut val_map,
        )?;
        lifter.record_domain(new_domain, WorkDomainKind::ControlLoop, true);
        fresh_levels.push((new_ax, lvl.end.clone(), new_scope, new_domain, cloned_block));
    }

    // 8. Rewrite the original compute loop nest in-place: replace each acquire
    //    leaf with `Stmt::Load` from its scratch tensor.
    fn replace_acquires_with_loads(
        block: &mut Block,
        val_to_scratch: &HashMap<ValId, (TensorId, DType)>,
        axis_exprs: &[PureExpr],
        lifter: &mut Lifter<'_>,
    ) {
        let mut out_stmts = Vec::with_capacity(block.stmts.len());
        for (sid, mut stmt) in std::mem::take(&mut block.stmts) {
            match &mut stmt {
                Stmt::Atomic {
                    op: AtomicOp::LoadAcquireU64,
                    dst_val,
                    ..
                } if val_to_scratch.contains_key(dst_val) => {
                    let (tid, dt) = val_to_scratch[dst_val];
                    out_stmts.push((
                        sid,
                        Stmt::Load {
                            scope: block.scope,
                            dst: *dst_val,
                            tensor: tid,
                            indices: axis_exprs.to_vec(),
                            dtype: dt,
                            component: None,
                        },
                    ));
                }
                Stmt::If {
                    then_block,
                    else_block,
                    joins,
                    ..
                } => {
                    let is_acq_leaf = !joins.is_empty()
                        && joins.iter().all(|(p, _, _)| {
                            matches!(p, RegionParam::Scalar(v, _) if val_to_scratch.contains_key(v))
                        });
                    if is_acq_leaf {
                        for (p, _, _) in joins.iter() {
                            if let RegionParam::Scalar(v, _) = *p {
                                let (tid, dt) = val_to_scratch[&v];
                                let lsid = lifter.fresh_stmt();
                                out_stmts.push((
                                    lsid,
                                    Stmt::Load {
                                        scope: block.scope,
                                        dst: v,
                                        tensor: tid,
                                        indices: axis_exprs.to_vec(),
                                        dtype: dt,
                                        component: None,
                                    },
                                ));
                            }
                        }
                    } else {
                        replace_acquires_with_loads(then_block, val_to_scratch, axis_exprs, lifter);
                        replace_acquires_with_loads(else_block, val_to_scratch, axis_exprs, lifter);
                        out_stmts.push((sid, stmt));
                    }
                }
                Stmt::For { body, .. } => {
                    replace_acquires_with_loads(body, val_to_scratch, axis_exprs, lifter);
                    out_stmts.push((sid, stmt));
                }
                _ => out_stmts.push((sid, stmt)),
            }
        }
        block.stmts = out_stmts;
    }

    {
        let mut cur: &mut Stmt = outer_stmt;
        for _ in 0..(peeled.len() - 1) {
            if let Stmt::For { body, .. } = cur {
                cur = &mut body.stmts.last_mut()?.1;
            }
        }
        if let Stmt::For { body, .. } = cur {
            replace_acquires_with_loads(body, &val_to_scratch, &orig_axis_exprs, lifter);
        }
    }

    let mut cur_for: Option<Stmt> = None;
    for (new_ax, end, _scope, new_domain, mut blk) in fresh_levels.into_iter().rev() {
        if let Some(inner) = cur_for.take() {
            let sid = lifter.fresh_stmt();
            blk.stmts.push((sid, inner));
        }
        cur_for = Some(Stmt::For {
            domain: new_domain,
            axis: new_ax,
            start: SymExpr::Const(0),
            end,
            step: SymExpr::Const(1),
            parallel: false,
            carries: Vec::new(),
            body: blk,
        });
    }
    cur_for
}

#[cfg(test)]
mod tests {
    use super::*;

    /// me68uy witness (1):
    /// - Elementwise `select(flag, a, a)` produces a fresh tensor in `seismic-lang`
    ///   (`eval_elementwise`), so both oracle and lifted LoopIR preserve `[1, 2, 3, 4]`.
    /// - `If` tensor join (`let mut s = a; if flag: s = a`) aliases backing `a` in
    ///   `seismic-lang`, so both oracle and lifted LoopIR observe `[99, 99, 99, 99]`.
    /// - `If` tensor join with distinct mutable arms (`let mut s = a; if flag: s = b`)
    ///   followed by mutating `a` and reading `s` fails closed instead of silently
    ///   diverging from `seismic-lang` oracle semantics.
    #[test]
    fn me68uy_select_aliasing_matches_oracle_and_distinct_mutable_arms_fail_closed() {
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;
        use seismic_lang::interp::{Arg, Interpreter, TensorData};

        let run_differential = |name: &str, src: &str, expected: [f32; 4]| {
            let module = check_source(SourceSet::new(vec![SourceFile {
                path: format!("{name}.seismic"),
                text: src.to_owned(),
            }]))
            .expect("check");
            let entry_id = module.entry_named(name).expect("entry");
            let entry = module
                .entry(entry_id, &ElementBindings::new())
                .expect("logical_entry");
            let prog = try_lift_entry(&entry, AdmitContract::Standard).expect("lift");

            let loop_out = crate::interp::eval_program(
                &prog,
                &[
                    crate::interp::InterpArg::Tensor(crate::interp::InterpTensor::from_f32(
                        vec![4],
                        &[1.0, 2.0, 3.0, 4.0],
                    )),
                    crate::interp::InterpArg::Scalar(ReferenceScalar::Bool(true)),
                    crate::interp::InterpArg::Tensor(crate::interp::InterpTensor::from_f32(
                        vec![4],
                        &[0.0, 0.0, 0.0, 0.0],
                    )),
                ],
            );
            let loop_vals: Vec<f32> = loop_out.tensors[1]
                .data
                .iter()
                .map(|s| match s {
                    ReferenceScalar::F32(bits) => f32::from_bits(*bits),
                    other => panic!("unexpected scalar {other:?}"),
                })
                .collect();

            let mut oracle = Interpreter::new(&entry);
            let a_id = oracle.add_tensor(TensorData::dense(
                DType::F32,
                vec![4],
                vec![1.0, 2.0, 3.0, 4.0],
            ));
            let out_id = oracle.add_tensor(TensorData::dense(DType::F32, vec![4], vec![0.0; 4]));
            let oracle_out = oracle
                .run(&[
                    Arg::Tensor(a_id),
                    Arg::Scalar(ReferenceScalar::Bool(true)),
                    Arg::Tensor(out_id),
                ])
                .expect("oracle run");
            let out_input = oracle_out
                .inputs()
                .find(|inp| inp.ordinal() == 2)
                .expect("out input");
            let out_reader = out_input.tensor();
            let oracle_vals: Vec<f32> = (0..4)
                .map(|i| out_reader.read(i).expect("oracle read") as f32)
                .collect();

            assert_eq!(oracle_vals, expected.to_vec(), "{name}: oracle expectation");
            assert_eq!(
                loop_vals, oracle_vals,
                "{name}: lifted LoopIR must match seismic-lang oracle bit-for-bit"
            );
        };

        // 1. Elementwise `select(flag, a, a)` allocates a new tensor (snapshot) in oracle & LoopIR.
        run_differential(
            "select_elemwise_same",
            r#"
fn select_elemwise_same(
    a: &mut tensor[4] f32,
    flag: bool,
    out: &mut tensor[4] f32,
):
    let s = select(flag, a, a)
    for i in 0..4:
        a[i] = 99.0
    for i in 0..4:
        out[i] = s[i]
"#,
            [1.0, 2.0, 3.0, 4.0],
        );

        // 2. `If` tensor join with same backing `a` aliases `a` in oracle & LoopIR:
        //    mutating `s[i] = 99.0` updates `a`, so `out[i] = a[i]` observes `[99, 99, 99, 99]`.
        run_differential(
            "if_join_same_alias",
            r#"
fn if_join_same_alias(
    a: &mut tensor[4] f32,
    flag: bool,
    out: &mut tensor[4] f32,
):
    let mut s = a
    if flag:
        s = a
    for i in 0..4:
        s[i] = 99.0
    for i in 0..4:
        out[i] = a[i]
"#,
            [99.0, 99.0, 99.0, 99.0],
        );

        // 3. `validate_snapshot_tensor_joins` must fail closed if a distinct-arm snapshot
        //    join has either (a) its joined tensor mutated after the join, or (b) an arm's
        //    backing storage mutated after the join followed by a read of the joined tensor.
        let f32_repr = registry::dense(DType::F32);
        let mk_decl = |id: u32, role: TensorRole| TensorDecl {
            id: TensorId(id),
            role,
            view: PhysicalView {
                storage: StorageId(id),
                repr: f32_repr,
                decoded_dtype: DType::F32,
                extents: vec![SymExpr::Const(4)],
                strides: vec![SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access: StorageAccess::DeviceReadWrite,
                slab: None,
            },
        };
        let tensors = vec![
            mk_decl(0, TensorRole::InOut),   // arm a
            mk_decl(1, TensorRole::InOut),   // arm b
            mk_decl(2, TensorRole::Scratch), // snapshot dst_tid
        ];
        let join_if = Stmt::If {
            cond: PureExpr::Const(ReferenceScalar::Bool(true)),
            then_block: Block {
                scope: ControlScopeId(1),
                domain: WorkDomainId(1),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: Vec::new(),
            },
            else_block: Block {
                scope: ControlScopeId(2),
                domain: WorkDomainId(2),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: Vec::new(),
            },
            joins: vec![],
        };
        let join_rec = SnapshotTensorJoin {
            join_stmt_id: StmtId(0),
            dst_tid: TensorId(2),
            arm_storages: vec![StorageId(0), StorageId(1)],
            kind: "select",
        };
        // (a) Arm `a` mutated after join, then snapshot `dst_tid` read -> must fail closed.
        let body_arm_mut = Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![
                (StmtId(0), join_if.clone()),
                (
                    StmtId(1),
                    Stmt::Store {
                        scope: ControlScopeId(0),
                        tensor: TensorId(0),
                        indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                        value: PureExpr::Const(ReferenceScalar::F32(99.0f32.to_bits())),
                    },
                ),
                (
                    StmtId(2),
                    Stmt::Load {
                        scope: ControlScopeId(0),
                        dst: ValId(0),
                        tensor: TensorId(2),
                        indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                        dtype: DType::F32,
                        component: None,
                    },
                ),
            ],
            yields: vec![],
            local_scratches: Vec::new(),
        };
        let err_arm = validate_snapshot_tensor_joins(
            &body_arm_mut,
            &tensors,
            std::slice::from_ref(&join_rec),
            "select_distinct_arm_mut",
        )
        .expect_err("mutating arm after snapshot select join then reading joined tensor must fail closed");
        assert!(matches!(err_arm, LiftError::UnsupportedPrimitive { .. }));

        // (b) Joined snapshot `dst_tid` mutated after join -> must fail closed.
        let body_dst_mut = Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![
                (StmtId(0), join_if),
                (
                    StmtId(1),
                    Stmt::Store {
                        scope: ControlScopeId(0),
                        tensor: TensorId(2),
                        indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                        value: PureExpr::Const(ReferenceScalar::F32(99.0f32.to_bits())),
                    },
                ),
            ],
            yields: vec![],
            local_scratches: Vec::new(),
        };
        let err_dst = validate_snapshot_tensor_joins(
            &body_dst_mut,
            &tensors,
            std::slice::from_ref(&join_rec),
            "select_distinct_dst_mut",
        )
        .expect_err("mutating snapshot joined tensor after select join must fail closed");
        assert!(matches!(err_dst, LiftError::UnsupportedPrimitive { .. }));
    }

    /// m8mj6e Lane 61 witness (B): `emit_packed_identity_copy` on a row-sliced packed
    /// tensor `x[1:2, :]` must propagate the row byte offset into `Stmt::Repack.src_byte_offset`
    /// and `eval_program` must copy row 1 rather than row 0.
    #[test]
    fn m8mj6e_packed_slice_row_offset_emits_repack_src_byte_offset_and_reads_row_1() {
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;

        let src = r#"
fn packed_slice_if(
    x: &tensor[4, 64] W,
    flag: bool,
    dst: &mut tensor[1, 64] W,
    out: &mut tensor[1, 64] f32,
):
    if flag:
        dst[:, :] = x[1:2, :]
    else:
        dst[:, :] = x[2:3, :]
    for k in 0..64:
        out[0, k] = f32(dst[0, k])
"#;
        let module = check_source(SourceSet::new(vec![SourceFile {
            path: "packed_slice_if.seismic".to_owned(),
            text: src.to_owned(),
        }]))
        .expect("check packed_slice_if");
        let packed_repr =
            registry::representation("nvfp4g16").expect("nvfp4g16 representation");
        let entry_id = module
            .entry_named("packed_slice_if")
            .expect("entry packed_slice_if");
        let bindings = ElementBindings::new().bind("W", packed_repr);
        let entry = module
            .entry(entry_id, &bindings)
            .expect("logical_entry packed_slice_if");
        let prog = try_lift_entry(&entry, AdmitContract::Standard).expect("lift");

        fn collect_repack_offsets(stmts: &[(StmtId, Stmt)], out: &mut Vec<Option<PureExpr>>) {
            for (_, s) in stmts {
                match s {
                    Stmt::Repack { src_byte_offset, .. } => out.push(src_byte_offset.clone()),
                    Stmt::For { body, .. } => collect_repack_offsets(&body.stmts, out),
                    Stmt::If {
                        then_block,
                        else_block,
                        ..
                    } => {
                        collect_repack_offsets(&then_block.stmts, out);
                        collect_repack_offsets(&else_block.stmts, out);
                    }
                    _ => {}
                }
            }
        }

        let expected_row_bytes =
            seismic_lang::interp::TensorData::encoded_byte_len(packed_repr, &[1, 64]).unwrap()
                as u64;
        let mut offsets = Vec::new();
        collect_repack_offsets(&prog.body.stmts, &mut offsets);
        assert!(
            offsets.contains(&Some(PureExpr::Const(ReferenceScalar::U64(
                expected_row_bytes
            )))),
            "x[1:2, :] packed slice must emit Stmt::Repack with src_byte_offset={expected_row_bytes}, got {offsets:?}"
        );
        assert!(
            offsets.contains(&Some(PureExpr::Const(ReferenceScalar::U64(
                2 * expected_row_bytes
            )))),
            "x[2:3, :] packed slice must emit Stmt::Repack with src_byte_offset={}, got {offsets:?}",
            2 * expected_row_bytes
        );

        let mut x_data = Vec::with_capacity(4 * 64);
        for r in 0..4 {
            for k in 0..64 {
                let val = (r as f32 + 1.0) * 10.0 + (k as f32) * 0.25;
                x_data.push(ReferenceScalar::F32(val.to_bits()));
            }
        }
        let x_interp = crate::interp::InterpTensor {
            shape: vec![4, 64],
            dtype: DType::F32,
            repr: packed_repr,
            data: x_data.clone(),
            encoded_bytes: None,
        };
        let dst_interp = crate::interp::InterpTensor {
            shape: vec![1, 64],
            dtype: DType::F32,
            repr: packed_repr,
            data: vec![ReferenceScalar::F32(0); 64],
            encoded_bytes: None,
        };
        let outcome = crate::interp::eval_program(
            &prog,
            &[
                crate::interp::InterpArg::Tensor(x_interp),
                crate::interp::InterpArg::Scalar(ReferenceScalar::Bool(true)),
                crate::interp::InterpArg::Tensor(dst_interp),
                crate::interp::InterpArg::Tensor(crate::interp::InterpTensor::from_f32(
                    vec![1, 64],
                    &vec![0.0f32; 64],
                )),
            ],
        );
        for k in 0..64 {
            let got = match outcome.tensors[2].data[k] {
                ReferenceScalar::F32(bits) => f32::from_bits(bits),
                other => panic!("unexpected scalar {other:?}"),
            };
            let want = match x_data[64 + k] {
                ReferenceScalar::F32(bits) => f32::from_bits(bits),
                _ => unreachable!(),
            };
            assert!(
                (got - want).abs() < 1e-4,
                "k={k}: expected row 1 value {want}, got {got}"
            );
        }
    }

    /// mk5fjk #1 witness: `validate_snapshot_tensor_joins` must reject a snapshot
    /// tensor join escaping via `Stmt::Return` or `Block::yields` (direct or tuple)
    /// after an arm's backing storage has been mutated.
    #[test]
    fn mk5fjk_1_snapshot_tensor_join_return_and_yield_escape_rejected() {
        let f32_repr = registry::dense(DType::F32);
        let mk_decl = |id: u32, role: TensorRole| TensorDecl {
            id: TensorId(id),
            role,
            view: PhysicalView {
                storage: StorageId(id),
                repr: f32_repr,
                decoded_dtype: DType::F32,
                extents: vec![SymExpr::Const(4)],
                strides: vec![SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access: StorageAccess::DeviceReadWrite,
                slab: None,
            },
        };
        let tensors = vec![
            mk_decl(0, TensorRole::InOut),   // arm a
            mk_decl(1, TensorRole::InOut),   // arm b
            mk_decl(2, TensorRole::Scratch), // snapshot s
        ];
        let join_if = Stmt::If {
            cond: PureExpr::Const(ReferenceScalar::Bool(true)),
            then_block: Block {
                scope: ControlScopeId(1),
                domain: WorkDomainId(1),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: Vec::new(),
            },
            else_block: Block {
                scope: ControlScopeId(2),
                domain: WorkDomainId(2),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: Vec::new(),
            },
            joins: vec![],
        };
        let mutate_a = Stmt::Store {
            scope: ControlScopeId(0),
            tensor: TensorId(0),
            indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
            value: PureExpr::Const(ReferenceScalar::F32(9.0f32.to_bits())),
        };
        let join_rec = SnapshotTensorJoin {
            join_stmt_id: StmtId(0),
            dst_tid: TensorId(2),
            arm_storages: vec![StorageId(0), StorageId(1)],
            kind: "select",
        };

        // Case A: escape through `Stmt::Return { value: Tensor(s) }`.
        let body_ret = Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![
                (StmtId(0), join_if.clone()),
                (StmtId(1), mutate_a.clone()),
                (
                    StmtId(2),
                    Stmt::Return {
                        value: RegionValue::Tensor(TensorId(2)),
                    },
                ),
            ],
            yields: vec![],
            local_scratches: Vec::new(),
        };
        assert!(
            validate_snapshot_tensor_joins(
                &body_ret,
                &tensors,
                std::slice::from_ref(&join_rec),
                "mk5fjk_1_return",
            )
            .is_err(),
            "mk5fjk #1: returning snapshot tensor after arm mutation must fail closed"
        );

        // Case B: escape through outward `Block::yields` inside a tuple.
        let body_yield = Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(StmtId(0), join_if), (StmtId(1), mutate_a)],
            yields: vec![RegionValue::Tuple(vec![
                RegionValue::Scalar(PureExpr::Const(ReferenceScalar::I32(0)), DType::I32),
                RegionValue::Tensor(TensorId(2)),
            ])],
            local_scratches: Vec::new(),
        };
        assert!(
            validate_snapshot_tensor_joins(
                &body_yield,
                &tensors,
                std::slice::from_ref(&join_rec),
                "mk5fjk_1_yield_tuple",
            )
            .is_err(),
            "mk5fjk #1: yielding snapshot tensor in tuple after arm mutation must fail closed"
        );
    }

    /// mk5fjk #2 witness: `emit_packed_identity_copy` must derive `src_byte_offset`
    /// row stride from `src`'s physical K extent (`[3, 64]` -> 36 bytes for `nvfp4g16`),
    /// never `dst`'s narrower slice K extent (`[1, 32]` -> 18 bytes).
    #[test]
    fn mk5fjk_2_packed_identity_copy_row_stride_uses_src_physical_k() {
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;

        let src = r#"
fn packed_subrow_copy(
    x: &tensor[3, 128] W,
    dst: &mut tensor[1, 64] W,
    out: &mut tensor[1, 64] f32,
):
    dst[:, :] = x[1:2, 0:64]
    for k in 0..64:
        out[0, k] = f32(dst[0, k])
"#;
        let module = check_source(SourceSet::new(vec![SourceFile {
            path: "packed_subrow_copy.seismic".to_owned(),
            text: src.to_owned(),
        }]))
        .expect("check packed_subrow_copy");
        let packed_repr =
            registry::representation("nvfp4g16").expect("nvfp4g16 representation");
        let entry_id = module
            .entry_named("packed_subrow_copy")
            .expect("entry packed_subrow_copy");
        let bindings = ElementBindings::new().bind("W", packed_repr);
        let entry = module
            .entry(entry_id, &bindings)
            .expect("logical_entry packed_subrow_copy");
        let prog = try_lift_entry(&entry, AdmitContract::Standard).expect("lift");

        fn collect_repack_offsets(stmts: &[(StmtId, Stmt)], out: &mut Vec<Option<PureExpr>>) {
            for (_, s) in stmts {
                match s {
                    Stmt::Repack {
                        src_byte_offset, ..
                    } => out.push(src_byte_offset.clone()),
                    Stmt::For { body, .. } => collect_repack_offsets(&body.stmts, out),
                    Stmt::If {
                        then_block,
                        else_block,
                        ..
                    } => {
                        collect_repack_offsets(&then_block.stmts, out);
                        collect_repack_offsets(&else_block.stmts, out);
                    }
                    _ => {}
                }
            }
        }

        let mut offsets = Vec::new();
        collect_repack_offsets(&prog.body.stmts, &mut offsets);
        let expected_src_row_bytes =
            seismic_lang::interp::TensorData::encoded_byte_len(packed_repr, &[1, 128]).unwrap()
                as u64;
        let wrong_dst_row_bytes =
            seismic_lang::interp::TensorData::encoded_byte_len(packed_repr, &[1, 64]).unwrap()
                as u64;
        assert_ne!(expected_src_row_bytes, wrong_dst_row_bytes);
        assert!(
            offsets.contains(&Some(PureExpr::Const(ReferenceScalar::U64(
                expected_src_row_bytes
            )))),
            "mk5fjk #2: x[1:2, 0:64] of nvfp4g16[3, 128] must emit src_byte_offset={expected_src_row_bytes} (not {wrong_dst_row_bytes}), got {offsets:?}"
        );
    }

    /// mk5fjk #3 + mv25rt #1 witness: acquire-prefix loop fission must reject
    /// (a) a second acquire depending on an omitted acquire-dependent value
    /// (`q = acquire(x[..]); j = q % 3; z = acquire(y[j])`), and
    /// (b) `MayFail` (`Stmt::Check` from bounds-checked indexing) inside the
    /// extracted pre-pass when the post-pass has observable writes.
    #[test]
    fn mk5fjk_3_and_mv25rt_1_fission_rejects_dependent_acquire_and_may_fail() {
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;

        let count_top_fors = |body: &Block| -> usize {
            body.stmts
                .iter()
                .filter(|(_, s)| matches!(s, Stmt::For { .. }))
                .count()
        };

        // Case A (mk5fjk #3): second acquire depends on acquire-derived `j = i32(q % 3) * 2`.
        {
            let src = r#"
fn dep_acq(
    x: &tensor[4] i32,
    y: &tensor[8] i32,
    out: &mut tensor[2, 4] f32,
):
    for i in 0..2:
        let q = load_acquire_u64(x[i * 2])
        let j = i32(q % u64(3)) * 2
        let z = load_acquire_u64(y[j])
        for k in 0..4:
            out[i, k] = f32(i32(z))
"#;
            let module = check_source(SourceSet::new(vec![SourceFile {
                path: "dep_acq.seismic".to_owned(),
                text: src.to_owned(),
            }]))
            .expect("check dep_acq");
            let entry_id = module.entry_named("dep_acq").expect("entry dep_acq");
            let entry = module
                .entry(entry_id, &ElementBindings::new())
                .expect("logical_entry dep_acq");
            let prog = try_lift_entry(&entry, AdmitContract::Standard).expect("lift dep_acq");
            assert_eq!(
                count_top_fors(&prog.body),
                1,
                "mk5fjk #3: fission must not clone second acquire depending on omitted val"
            );
        }

        // Case B (mv25rt #1): `vals[idx[i]]` emits `Stmt::Check` in the pre-pass;
        // hoisting it ahead of iteration-0 stores would reorder a `MayFail` trap.
        {
            let src = r#"
fn check_acq(
    x: &tensor[4] i32,
    idx: &tensor[2] i32,
    vals: &tensor[1] f32,
    out: &mut tensor[2, 4] f32,
):
    for i in 0..2:
        let q = load_acquire_u64(x[i * 2])
        let v = vals[idx[i]]
        for k in 0..4:
            out[i, k] = v + f32(i32(q))
"#;
            let module = check_source(SourceSet::new(vec![SourceFile {
                path: "check_acq.seismic".to_owned(),
                text: src.to_owned(),
            }]))
            .expect("check check_acq");
            let entry_id = module.entry_named("check_acq").expect("entry check_acq");
            let entry = module
                .entry(entry_id, &ElementBindings::new())
                .expect("logical_entry check_acq");
            let prog = try_lift_entry(&entry, AdmitContract::Standard).expect("lift check_acq");
            assert_eq!(
                count_top_fors(&prog.body),
                1,
                "mv25rt #1: fission must not hoist Stmt::Check ahead of iteration-0 stores"
            );
        }
    }

    /// m8mj6e Lane 63 witness (A): `ScratchKillState` must reject partial diagonal
    /// writes (`for j in 0..N { S[j, j] = 0 }`) and possibly-empty enclosing loops
    /// (`for k in 0..K { for r in 0..M { S[r] = 0 } }`) as full overwrites.
    #[test]
    fn m8mj6e_scratch_kill_state_rejects_diagonal_and_possibly_empty_enclosing_loop() {
        let tid = TensorId(0);
        let ax_j = AxisId(0);
        let ax_k = AxisId(1);
        let ax_r = AxisId(2);
        let ax_c = AxisId(3);
        let sym_n = SymExpr::Const(4);
        let sym_k = SymExpr::Param(ValId(10)); // unknown runtime K, may be 0

        // 1. Diagonal partial write: `for j in 0..4 { S[j, j] = 0 }` does NOT cover [4, 4].
        let diag_for = Stmt::For {
            domain: WorkDomainId(1),
            axis: ax_j,
            start: SymExpr::Const(0),
            end: sym_n.clone(),
            step: SymExpr::Const(1),
            parallel: false,
            carries: Vec::new(),
            body: Block {
                scope: ControlScopeId(1),
                domain: WorkDomainId(1),
                params: Vec::new(),
                stmts: vec![(
                    StmtId(0),
                    Stmt::Store {
                        scope: ControlScopeId(1),
                        tensor: tid,
                        indices: vec![PureExpr::Axis(ax_j), PureExpr::Axis(ax_j)],
                        value: PureExpr::Const(ReferenceScalar::F32(0)),
                    },
                )],
                yields: Vec::new(),
                local_scratches: Vec::new(),
            },
        };
        let mut peeled = Vec::new();
        assert!(
            !is_full_overwrite_loop_nest(&diag_for, tid, &[sym_n.clone(), sym_n.clone()], &mut peeled),
            "diagonal write S[j, j] = 0 must NOT be treated as a full overwrite"
        );

        // 2. Possibly-empty enclosing loop: `for k in 0..K { for r in 0..4 { S[r] = 0 } }`.
        let empty_outer_for = Stmt::For {
            domain: WorkDomainId(2),
            axis: ax_k,
            start: SymExpr::Const(0),
            end: sym_k,
            step: SymExpr::Const(1),
            parallel: false,
            carries: Vec::new(),
            body: Block {
                scope: ControlScopeId(2),
                domain: WorkDomainId(2),
                params: Vec::new(),
                stmts: vec![(
                    StmtId(1),
                    Stmt::For {
                        domain: WorkDomainId(3),
                        axis: ax_r,
                        start: SymExpr::Const(0),
                        end: sym_n.clone(),
                        step: SymExpr::Const(1),
                        parallel: false,
                        carries: Vec::new(),
                        body: Block {
                            scope: ControlScopeId(3),
                            domain: WorkDomainId(3),
                            params: Vec::new(),
                            stmts: vec![(
                                StmtId(2),
                                Stmt::Store {
                                    scope: ControlScopeId(3),
                                    tensor: tid,
                                    indices: vec![PureExpr::Axis(ax_r)],
                                    value: PureExpr::Const(ReferenceScalar::F32(0)),
                                },
                            )],
                            yields: Vec::new(),
                            local_scratches: Vec::new(),
                        },
                    },
                )],
                yields: Vec::new(),
                            local_scratches: Vec::new(),
            },
        };
        peeled.clear();
        assert!(
            !is_full_overwrite_loop_nest(&empty_outer_for, tid, &[sym_n.clone()], &mut peeled),
            "possibly-empty enclosing loop 0..K must NOT be treated as a full overwrite"
        );

        // 3. Genuine full 2D overwrite: `for r in 0..4 { for c in 0..4 { S[r, c] = 0 } }`.
        let full_2d_for = Stmt::For {
            domain: WorkDomainId(4),
            axis: ax_r,
            start: SymExpr::Const(0),
            end: sym_n.clone(),
            step: SymExpr::Const(1),
            parallel: false,
            carries: Vec::new(),
            body: Block {
                scope: ControlScopeId(4),
                domain: WorkDomainId(4),
                params: Vec::new(),
                stmts: vec![(
                    StmtId(3),
                    Stmt::For {
                        domain: WorkDomainId(5),
                        axis: ax_c,
                        start: SymExpr::Const(0),
                        end: sym_n.clone(),
                        step: SymExpr::Const(1),
                        parallel: false,
                        carries: Vec::new(),
                        body: Block {
                            scope: ControlScopeId(5),
                            domain: WorkDomainId(5),
                            params: Vec::new(),
                            stmts: vec![(
                                StmtId(4),
                                Stmt::Store {
                                    scope: ControlScopeId(5),
                                    tensor: tid,
                                    indices: vec![PureExpr::Axis(ax_r), PureExpr::Axis(ax_c)],
                                    value: PureExpr::Const(ReferenceScalar::F32(0)),
                                },
                            )],
                            yields: Vec::new(),
                            local_scratches: Vec::new(),
                        },
                    },
                )],
                yields: Vec::new(),
                            local_scratches: Vec::new(),
            },
        };
        peeled.clear();
        assert!(
            is_full_overwrite_loop_nest(&full_2d_for, tid, &[sym_n.clone(), sym_n], &mut peeled),
            "distinct-axis full 2D overwrite S[r, c] = 0 must be accepted"
        );
    }

    /// me68uy witness (3): `LoadAcquireU64` has acquire/volatile ordering against
    /// concurrent external/host publishers even on `TensorRole::Input` + `DeviceRead`,
    /// so `summarize_loop_body` must ALWAYS set `has_forbidden_effect = true` and
    /// never parallelize/reorder a loop containing `LoadAcquireU64`.
    #[test]
    fn me68uy_load_acquire_u64_never_assumed_reorderable_from_device_read() {
        let u64_repr = registry::dense(DType::U64);
        let mk_decl = |id: u32, role: TensorRole, access: StorageAccess| TensorDecl {
            id: TensorId(id),
            role,
            view: PhysicalView {
                storage: StorageId(id),
                repr: u64_repr,
                decoded_dtype: DType::U64,
                extents: vec![SymExpr::Const(4)],
                strides: vec![SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access,
                slab: None,
            },
        };
        let check_access = |role: TensorRole, access: StorageAccess| -> bool {
            let tensors = vec![mk_decl(0, role, access)];
            let block = Block {
                scope: ControlScopeId(1),
                domain: WorkDomainId(1),
                params: Vec::new(),
                stmts: vec![(
                    StmtId(0),
                    Stmt::Atomic {
                        scope_id: ControlScopeId(1),
                        dst_val: ValId(0),
                        op: AtomicOp::LoadAcquireU64,
                        tensor: TensorId(0),
                        indices: vec![PureExpr::Axis(AxisId(0))],
                        args: Vec::new(),
                        ordering: MemoryOrdering::Acquire,
                        scope: SyncScope::System,
                        dtype: DType::U64,
                        slot_view: None,
                    },
                )],
                yields: Vec::new(),
                local_scratches: Vec::new(),
            };
            let mut summary = LoopBodySummary {
                has_forbidden_effect: false,
                defined_inside: HashSet::new(),
                inner_axes: HashSet::new(),
                store_writes: HashMap::new(),
                load_reads: HashMap::new(),
                repack_writes: HashMap::new(),
                repack_reads: HashSet::new(),
            };
            let mut bounds = vec![SymExpr::Const(4)];
            summarize_loop_body(&block, &tensors, &mut bounds, &mut summary);
            !summary.has_forbidden_effect
        };

        assert!(
            !check_access(TensorRole::Input, StorageAccess::DeviceRead),
            "me68uy: Input + DeviceRead LoadAcquireU64 must NOT be treated as reorderable"
        );
        assert!(
            !check_access(TensorRole::Input, StorageAccess::Slab { writable: false }),
            "me68uy: Input + read-only Slab LoadAcquireU64 must NOT be treated as reorderable"
        );
        assert!(
            !check_access(TensorRole::InOut, StorageAccess::DeviceReadWrite),
            "DeviceReadWrite LoadAcquireU64 must be rejected"
        );
        assert!(
            !check_access(TensorRole::Output, StorageAccess::HostRead),
            "HostRead LoadAcquireU64 must be rejected"
        );
        assert!(
            !check_access(TensorRole::Input, StorageAccess::Slab { writable: true }),
            "writable Slab LoadAcquireU64 must be rejected"
        );
        assert!(
            !check_access(TensorRole::Input, StorageAccess::Awaited),
            "Awaited LoadAcquireU64 must be rejected"
        );
    }

    #[test]
    fn try_pure_to_sym_fails_closed_on_non_symbolic_and_lowers_max_min() {
        // Float constants and unsupported pure ops must return None, never SymExpr::Const(0).
        let float_const = PureExpr::Const(ReferenceScalar::F32(3.5f32.to_bits()));
        assert_eq!(try_pure_to_sym(&float_const), None);

        let cmp_expr = PureExpr::Binary {
            op: PureBinaryOp::Lt,
            lhs: Box::new(PureExpr::Axis(AxisId(0))),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(8))),
            dtype: DType::Bool,
        };
        assert_eq!(try_pure_to_sym(&cmp_expr), None);

        // Max lowers directly to SymExpr::Max without dropping rhs.
        let max_expr = PureExpr::Binary {
            op: PureBinaryOp::Max,
            lhs: Box::new(PureExpr::Axis(AxisId(1))),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(16))),
            dtype: DType::I32,
        };
        assert_eq!(
            try_pure_to_sym(&max_expr),
            Some(SymExpr::Max(
                Box::new(SymExpr::Axis(AxisId(1))),
                Box::new(SymExpr::Const(16))
            ))
        );

        // Min lowers directly to first-class SymExpr::Min without dropping rhs
        // or negating into signed intermediates.
        let min_expr = PureExpr::Binary {
            op: PureBinaryOp::Min,
            lhs: Box::new(PureExpr::Axis(AxisId(2))),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(32))),
            dtype: DType::I32,
        };
        assert_eq!(
            try_pure_to_sym(&min_expr),
            Some(SymExpr::Min(
                Box::new(SymExpr::Axis(AxisId(2))),
                Box::new(SymExpr::Const(32)),
            ))
        );
        assert_eq!(
            SymExpr::Min(
                Box::new(SymExpr::Const(0)),
                Box::new(SymExpr::Const(1)),
            )
            .simplify(),
            SymExpr::Const(0)
        );
    }

    #[test]
    fn in_membership_literal_1_shl_32_does_not_alias_zero() {
        let two_32 = 1i64 << 32;

        // I32 operand: 1i64 << 32 is outside i32 range and must NEVER truncate to 0.
        let lowered_i32 = lower_in_membership(
            PureExpr::Const(ReferenceScalar::I32(0)),
            DType::I32,
            &[two_32],
        );
        assert_eq!(
            lowered_i32,
            PureExpr::Const(ReferenceScalar::Bool(false)),
            "i32 membership against 1i64 << 32 must evaluate to false, not 0 == 0"
        );

        // I32 operand with mixed in-range and out-of-range literals keeps only in-range.
        let lowered_mixed = lower_in_membership(
            PureExpr::Axis(AxisId(0)),
            DType::I32,
            &[two_32, 7],
        );
        assert_eq!(
            lowered_mixed,
            PureExpr::Binary {
                op: PureBinaryOp::Eq,
                lhs: Box::new(PureExpr::Axis(AxisId(0))),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(7))),
                dtype: DType::Bool,
            }
        );

        // U64 operand: 1i64 << 32 compares losslessly in U64 (never aliases 0).
        let lowered_u64 = lower_in_membership(
            PureExpr::Const(ReferenceScalar::U64(0)),
            DType::U64,
            &[two_32],
        );
        assert_eq!(
            lowered_u64,
            PureExpr::Binary {
                op: PureBinaryOp::Eq,
                lhs: Box::new(PureExpr::Const(ReferenceScalar::U64(0))),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(1u64 << 32))),
                dtype: DType::Bool,
            }
        );
    }

    #[test]
    fn try_lift_entry_with_statics_folds_declared_dims_and_preserves_dynamic_axes_and_params() {
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;

        let src = r#"
fn static_dim_test[M, KV, G, P, S](
    x: &tensor[M, KV * G, 2 * P + S] f32,
    k_ref: &tensor[KV] f32,
    p_ref: &tensor[P] f32,
    s_ref: &tensor[S] f32,
    out: &mut tensor[M, KV * G, 2 * P + S] f32,
    scale: f32,
):
    for m in 0..M:
        for h in 0..KV * G:
            for d in 0..2 * P + S:
                out[m, h, d] = x[m, h, d] * scale + k_ref[h % KV] + p_ref[d % P] + s_ref[d % S]
"#;
        let module = check_source(SourceSet::new(vec![SourceFile {
            path: "static_dim_test.seismic".to_owned(),
            text: src.to_owned(),
        }]))
        .expect("check static_dim_test");
        let entry_id = module
            .entry_named("static_dim_test")
            .expect("entry static_dim_test");
        let entry = module
            .entry(entry_id, &ElementBindings::new())
            .expect("logical_entry static_dim_test");

        let mut statics = BTreeMap::new();
        statics.insert("KV".to_owned(), 4);
        statics.insert("G".to_owned(), 4);
        statics.insert("P".to_owned(), 32);
        statics.insert("S".to_owned(), 192);
        // Must NOT fold scalar parameter `scale` even if a matching key is present.
        statics.insert("scale".to_owned(), 99);

        let prog = try_lift_entry_with_statics(&entry, AdmitContract::Standard, &statics)
            .expect("lift with statics");

        // All 6 declared schema parameters (x, k_ref, p_ref, s_ref, out, scale) stay in exact ABI order.
        assert_eq!(prog.params.len(), 6);
        let RegionParam::Tensor(x_tid) = prog.params[0] else {
            panic!("param 0 must be tensor x");
        };
        let RegionParam::Tensor(out_tid) = prog.params[4] else {
            panic!("param 4 must be tensor out");
        };
        assert!(
            matches!(prog.params[5], RegionParam::Scalar(_, DType::F32)),
            "scalar param `scale` must remain a runtime scalar parameter"
        );

        let x_extents = &prog.tensors[x_tid.0 as usize].view.extents;
        assert_eq!(
            x_extents,
            &[
                SymExpr::Extent {
                    tensor: x_tid,
                    axis: 0,
                },
                SymExpr::Const(16),
                SymExpr::Const(256),
            ],
            "M must stay SymExpr::Extent while KV*G -> Const(16) and 2*P+S -> Const(256)"
        );

        let out_extents = &prog.tensors[out_tid.0 as usize].view.extents;
        assert_eq!(
            out_extents,
            &[
                SymExpr::Extent {
                    tensor: x_tid,
                    axis: 0,
                },
                SymExpr::Const(16),
                SymExpr::Const(256),
            ]
        );
    }

    #[test]
    fn as26_direct_symbol_extent_precedes_product_inversion_and_forbids_symbolic_zero_divisor() {
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;

        // Case 1: A[M], B[M * K], C[K] with `where M >= 0` (so M can be 0 at runtime) —
        // K must bind directly to Extent(C, 0), NEVER FloorDiv(Extent(B, 0), Extent(A, 0))
        // which would divide by 0 when M == 0.
        let src_direct = r#"
fn direct_before_product[M, K](
    a: &tensor[M] f32,
    b: &tensor[M * K] f32,
    c: &tensor[K] f32,
    out: &mut tensor[K] f32,
) where M >= 0:
    for k in 0..K:
        let acc = c[k]
        for m in 0..M:
            out[k] = acc + a[m] + b[m * K + k]
"#;
        let mod_direct = check_source(SourceSet::new(vec![SourceFile {
            path: "direct_before_product.seismic".to_owned(),
            text: src_direct.to_owned(),
        }]))
        .expect("check direct_before_product");
        let entry_direct = mod_direct
            .entry(
                mod_direct
                    .entry_named("direct_before_product")
                    .expect("entry"),
                &ElementBindings::new(),
            )
            .expect("logical_entry");
        let prog_direct = try_lift_entry(&entry_direct, AdmitContract::Standard)
            .expect("lift direct_before_product");
        let RegionParam::Tensor(a_tid) = prog_direct.params[0] else {
            panic!("param 0 must be tensor a");
        };
        let RegionParam::Tensor(c_tid) = prog_direct.params[2] else {
            panic!("param 2 must be tensor c");
        };
        let RegionParam::Tensor(out_tid) = prog_direct.params[3] else {
            panic!("param 3 must be tensor out");
        };
        assert_eq!(
            prog_direct.tensors[out_tid.0 as usize].view.extents,
            vec![SymExpr::Extent {
                tensor: c_tid,
                axis: 0,
            }],
            "K must bind directly to Extent(C, 0), not FloorDiv(Extent(B, 0), Extent(A, 0))"
        );

        // Case 2: Verify `expr_statically_positive` rejects potentially-zero `M`
        // (declared `where M >= 0`, absent from `positive_syms`) and `Const(0)`,
        // while admitting `Const(c > 0)` and domain-proven positive `K` (`K >= 1`).
        let mut positive_syms = HashSet::new();
        collect_domain_positive_symbols(
            entry_direct.arena(),
            AnyExpr::Bool(entry_direct.domain().predicate().node()),
            &mut positive_syms,
        );
        let m_dim = entry_direct
            .schema()
            .dimensions()
            .iter()
            .find(|d| d.name == "M")
            .expect("dim M");
        let k_dim = entry_direct
            .schema()
            .dimensions()
            .iter()
            .find(|d| d.name == "K")
            .expect("dim K");
        assert!(
            !positive_syms.contains(&m_dim.symbol),
            "M with `where M >= 0` must NOT be considered statically positive"
        );
        assert!(
            positive_syms.contains(&k_dim.symbol),
            "K without `>= 0` relaxation is domain-proven positive (`>= 1`)"
        );
        let m_axis = match &entry_direct.schema().parameters()[0].kind {
            ParameterKind::Tensor { axes, .. } => AnyExpr::Nat(axes[0]),
            _ => panic!("param 0 must be tensor"),
        };
        let k_axis = match &entry_direct.schema().parameters()[2].kind {
            ParameterKind::Tensor { axes, .. } => AnyExpr::Nat(axes[0]),
            _ => panic!("param 2 must be tensor"),
        };
        let m_ext = SymExpr::Extent {
            tensor: a_tid,
            axis: 0,
        };
        let k_ext = SymExpr::Extent {
            tensor: c_tid,
            axis: 0,
        };
        assert!(!expr_statically_positive(
            entry_direct.arena(),
            m_axis,
            &m_ext,
            &positive_syms
        ));
        assert!(!expr_statically_positive(
            entry_direct.arena(),
            m_axis,
            &SymExpr::Const(0),
            &positive_syms
        ));
        assert!(expr_statically_positive(
            entry_direct.arena(),
            m_axis,
            &SymExpr::Const(4),
            &positive_syms
        ));
        assert!(expr_statically_positive(
            entry_direct.arena(),
            k_axis,
            &k_ext,
            &positive_syms
        ));
    }

    #[test]
    fn sym_to_pure_preserves_64bit_constants_and_min_without_truncating() {
        let mut next_val = 0u32;
        let mut emitted = Vec::new();
        let mut emit_divrem = |lhs: PureExpr, rhs: PureExpr, dtype: DType| {
            let dst = ValId(next_val);
            next_val += 1;
            emitted.push(Stmt::DivRem {
                dst,
                is_rem: false,
                lhs,
                rhs,
                dtype,
            });
            dst
        };

        let empty_params = HashMap::new();
        let two_32 = 1i64 << 32;
        let (expr, dtype) =
            sym_to_pure_typed(&SymExpr::Const(two_32), &empty_params, &mut emit_divrem);
        assert_eq!(dtype, DType::U64);
        assert_eq!(
            expr,
            PureExpr::Const(ReferenceScalar::U64(1u64 << 32)),
            "SymExpr::Const(1i64 << 32) must stay U64(2^32), never truncate to I32(0)"
        );

        let min_sym = SymExpr::Min(
            Box::new(SymExpr::Const(two_32)),
            Box::new(SymExpr::Const(100)),
        );
        let (min_expr, min_dtype) = sym_to_pure_typed(&min_sym, &empty_params, &mut emit_divrem);
        assert_eq!(min_dtype, DType::U64);
        assert_eq!(
            min_expr,
            PureExpr::Binary {
                op: PureBinaryOp::Min,
                lhs: Box::new(PureExpr::Const(ReferenceScalar::U64(1u64 << 32))),
                rhs: Box::new(PureExpr::Cast {
                    arg: Box::new(PureExpr::Const(ReferenceScalar::I32(100))),
                    from: DType::I32,
                    to: DType::U64,
                }),
                dtype: DType::U64,
            }
        );

        // CeilDiv with 64-bit operand emits a U64 DivRem, never I32.
        let ceil_sym = SymExpr::CeilDiv(
            Box::new(SymExpr::Const(two_32)),
            Box::new(SymExpr::Const(16)),
        );
        let (_ceil_expr, ceil_dtype) =
            sym_to_pure_typed(&ceil_sym, &empty_params, &mut emit_divrem);
        assert_eq!(ceil_dtype, DType::U64);
        assert!(matches!(
            emitted.last(),
            Some(Stmt::DivRem {
                dtype: DType::U64,
                ..
            })
        ));
    }

    #[test]
    #[should_panic(expected = "overflows required I32 dtype")]
    fn narrow_sym_pure_to_i32_fails_closed_on_overflow() {
        let empty_params = HashMap::new();
        let _ = narrow_sym_pure_to_i32_checked(
            None,
            PureExpr::Const(ReferenceScalar::U64(1u64 << 32)),
            &empty_params,
        );
    }

    #[test]
    fn sym_to_pure_promotes_overflowing_mul_add_sub_to_u64_and_narrows_range_bounded() {
        let empty_params = HashMap::new();
        let mut emitted = Vec::new();
        let mut next_val = 0u32;
        let mut emit_divrem = |lhs: PureExpr, rhs: PureExpr, dtype: DType| -> ValId {
            let dst = ValId(next_val);
            next_val += 1;
            emitted.push(Stmt::DivRem {
                dst,
                is_rem: false,
                lhs,
                rhs,
                dtype,
            });
            dst
        };

        // Mul(65536, 65536) = 2^32 overflows I32 even though both operands fit in I32.
        let mul_sym = SymExpr::Mul(
            Box::new(SymExpr::Const(65536)),
            Box::new(SymExpr::Const(65536)),
        );
        let (mul_expr, mul_dtype) = sym_to_pure_typed(&mul_sym, &empty_params, &mut emit_divrem);
        assert_eq!(mul_dtype, DType::U64, "Mul(65536, 65536) must promote to U64");
        assert!(matches!(
            mul_expr,
            PureExpr::Binary {
                op: PureBinaryOp::Mul,
                dtype: DType::U64,
                ..
            }
        ));

        // Add(i32::MAX, 1) overflows I32 and must promote to U64.
        let add_sym = SymExpr::Add(
            Box::new(SymExpr::Const(i64::from(i32::MAX))),
            Box::new(SymExpr::Const(1)),
        );
        let (add_expr, add_dtype) = sym_to_pure_typed(&add_sym, &empty_params, &mut emit_divrem);
        assert_eq!(add_dtype, DType::U64, "Add(i32::MAX, 1) must promote to U64");
        assert!(matches!(
            add_expr,
            PureExpr::Binary {
                op: PureBinaryOp::Add,
                dtype: DType::U64,
                ..
            }
        ));

        // Range-bounded U64 expression: Min(Mul(65536, 65536), 100) fits in [0, 100] <= I32,
        // so checked narrowing emits Cast(U64 -> I32) instead of panicking.
        let bounded_sym = SymExpr::Min(Box::new(mul_sym.clone()), Box::new(SymExpr::Const(100)));
        let (bounded_expr, bounded_dtype) =
            sym_to_pure_typed(&bounded_sym, &empty_params, &mut emit_divrem);
        assert_eq!(bounded_dtype, DType::U64);
        let narrowed = narrow_sym_pure_to_i32_checked(
            Some(&bounded_sym),
            bounded_expr,
            &empty_params,
        );
        assert!(matches!(
            narrowed,
            PureExpr::Cast {
                from: DType::U64,
                to: DType::I32,
                ..
            }
        ));
    }

    #[test]
    fn sym_param_preserves_declared_u64_dtype_and_bounds() {
        // A U64 symbolic parameter (e.g. holding 1u64 << 32) must stay U64 with
        // range [0, u64::MAX], never falsely narrowed to I32.
        let mut param_dtypes = HashMap::new();
        let u64_param = ValId(7);
        param_dtypes.insert(u64_param, DType::U64);
        let sym = SymExpr::Param(u64_param);

        let (lo, hi) = sym_expr_bounds(&sym, &param_dtypes);
        assert_eq!(lo, 0);
        assert_eq!(hi, i128::from(u64::MAX));
        assert!(
            !bounds_fit_i32(lo, hi),
            "U64 parameter holding 1u64 << 32 must not be considered I32-bounded"
        );

        let mut next_val = 100u32;
        let mut emit_divrem = |_lhs: PureExpr, _rhs: PureExpr, _dtype: DType| -> ValId {
            let dst = ValId(next_val);
            next_val += 1;
            dst
        };
        let (expr, dtype) = sym_to_pure_typed(&sym, &param_dtypes, &mut emit_divrem);
        assert_eq!(dtype, DType::U64);
        assert_eq!(expr, PureExpr::Val(u64_param));

        // Arithmetic with a U64 parameter promotes the peer I32 constant to U64.
        let add_sym = SymExpr::Add(Box::new(sym.clone()), Box::new(SymExpr::Const(1)));
        let (add_expr, add_dtype) = sym_to_pure_typed(&add_sym, &param_dtypes, &mut emit_divrem);
        assert_eq!(add_dtype, DType::U64);
        assert!(matches!(
            add_expr,
            PureExpr::Binary {
                op: PureBinaryOp::Add,
                dtype: DType::U64,
                ..
            }
        ));

        // Attempting to narrow an unbounded U64 parameter (which can hold 1u64 << 32)
        // to I32 must panic rather than silently truncating.
        let res = std::panic::catch_unwind(|| {
            narrow_sym_pure_to_i32_checked(Some(&sym), PureExpr::Val(u64_param), &param_dtypes)
        });
        assert!(
            res.is_err(),
            "narrowing an unbounded U64 parameter (e.g. 1u64 << 32) to I32 must fail closed"
        );

        // Min(Param(u64_param), Const(100)) IS provably in [0, 100] <= I32, so narrowing succeeds.
        let clamped_sym = SymExpr::Min(Box::new(sym), Box::new(SymExpr::Const(100)));
        let (clamped_expr, clamped_dtype) =
            sym_to_pure_typed(&clamped_sym, &param_dtypes, &mut emit_divrem);
        assert_eq!(clamped_dtype, DType::U64);
        let narrowed = narrow_sym_pure_to_i32_checked(
            Some(&clamped_sym),
            clamped_expr,
            &param_dtypes,
        );
        assert!(matches!(
            narrowed,
            PureExpr::Cast {
                from: DType::U64,
                to: DType::I32,
                ..
            }
        ));
    }

    #[test]
    fn sym_to_pure_keeps_i32_axis_and_extent_arithmetic_in_i32() {
        let mut param_dtypes = HashMap::new();
        let k_param = ValId(30);
        param_dtypes.insert(k_param, DType::I32);

        let mut next_val = 100u32;
        let mut emit_divrem = |_lhs: PureExpr, _rhs: PureExpr, _dtype: DType| -> ValId {
            let dst = ValId(next_val);
            next_val += 1;
            dst
        };

        // Tiled slice extent: (group + 1) * K - group * K (all I32 leaves).
        let tiled_slice_ext = SymExpr::Sub(
            Box::new(SymExpr::Mul(
                Box::new(SymExpr::Add(
                    Box::new(SymExpr::Axis(AxisId(2))),
                    Box::new(SymExpr::Const(1)),
                )),
                Box::new(SymExpr::Param(k_param)),
            )),
            Box::new(SymExpr::Mul(
                Box::new(SymExpr::Axis(AxisId(2))),
                Box::new(SymExpr::Param(k_param)),
            )),
        );
        let (_, slice_dt) = sym_to_pure_typed(&tiled_slice_ext, &param_dtypes, &mut emit_divrem);
        assert_eq!(
            slice_dt,
            DType::I32,
            "I32 tiled slice extent must stay I32 instead of spuriously promoting to U64"
        );

        // Reshaped extent: Extent(0, 1) * Extent(0, 2) (all I32 leaves).
        let reshaped_ext = SymExpr::Mul(
            Box::new(SymExpr::Extent {
                tensor: TensorId(0),
                axis: 1,
            }),
            Box::new(SymExpr::Extent {
                tensor: TensorId(0),
                axis: 2,
            }),
        );
        let (_, reshape_dt) = sym_to_pure_typed(&reshaped_ext, &param_dtypes, &mut emit_divrem);
        assert_eq!(
            reshape_dt,
            DType::I32,
            "I32 reshaped extent product must stay I32 instead of spuriously promoting to U64"
        );

        // Aligned extent: CeilDiv(Extent(0, 1), 16) * 16 (all I32 leaves).
        let aligned_ext = SymExpr::Mul(
            Box::new(SymExpr::CeilDiv(
                Box::new(SymExpr::Extent {
                    tensor: TensorId(0),
                    axis: 1,
                }),
                Box::new(SymExpr::Const(16)),
            )),
            Box::new(SymExpr::Const(16)),
        );
        let (_, aligned_dt) = sym_to_pure_typed(&aligned_ext, &param_dtypes, &mut emit_divrem);
        assert_eq!(
            aligned_dt,
            DType::I32,
            "I32 CeilDiv alignment extent must stay I32 instead of spuriously promoting to U64"
        );

        // Guaranteed > i32::MAX (lower bound > i32::MAX) still promotes to U64.
        let always_over = SymExpr::Add(
            Box::new(SymExpr::Const(i64::from(i32::MAX))),
            Box::new(SymExpr::Add(
                Box::new(SymExpr::Axis(AxisId(0))),
                Box::new(SymExpr::Const(1)),
            )),
        );
        let (_, over_dt) = sym_to_pure_typed(&always_over, &param_dtypes, &mut emit_divrem);
        assert_eq!(over_dt, DType::U64);

        // CeilDiv whose numerator lower bound overflows i32 still promotes to U64.
        let over_ceil = SymExpr::CeilDiv(
            Box::new(SymExpr::Const(i64::from(i32::MAX))),
            Box::new(SymExpr::Const(16)),
        );
        let (_, over_ceil_dt) = sym_to_pure_typed(&over_ceil, &param_dtypes, &mut emit_divrem);
        assert_eq!(over_ceil_dt, DType::U64);
    }

    #[test]
    fn quantized_component_read_lifts_and_interprets_exactly() {
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;
        use seismic_lang::interp::{Arg, Interpreter, TensorData};
        use seismic_lang::registry::QuantizedComponent;

        // 1. `quantized_scale` lifts to `Stmt::Load { component: Some(Scale), dtype: F32, .. }`.
        let scale_src =
            "fn read_scale(x: &tensor[1, 32] q4g32s) -> f32:\n    return quantized_scale(x, 0, 0)\n";
        let module = check_source(SourceSet::new(vec![SourceFile {
            path: "quantized_component_read.seismic".to_owned(),
            text: scale_src.to_owned(),
        }]))
        .expect("check read_scale");
        let info = module
            .entries()
            .iter()
            .find(|e| e.name == "read_scale")
            .expect("read_scale entry");
        let entry = module
            .entry(info.id, &ElementBindings::new())
            .expect("instantiate read_scale");
        let prog = try_lift_entry(&entry, AdmitContract::Standard)
            .expect("QuantizedComponentRead(Scale) must lift cleanly");
        let has_scale_load = prog.body.stmts.iter().any(|(_, s)| {
            matches!(
                s,
                Stmt::Load {
                    component: Some(QuantizedComponent::Scale),
                    dtype: DType::F32,
                    ..
                }
            )
        });
        assert!(has_scale_load, "expected Stmt::Load with component: Some(Scale)");

        // 2. Full `packing_bound` (CodeMin, CodeMax, Code) on `nvfp4g16@rows32` AND `q4g32s`
        //    lifts cleanly and matches `seismic_lang::interp::Interpreter` bit-for-bit.
        let packing_src = r#"
fn packing_bound[N, K, R](weight: &tensor[N, K] W, bound: &mut tensor[R] f32) where R > 0 and K % R == 0:
    parallel for run in 0..R:
        let first = run * (K / R)
        let low = quantized_code_min(weight, 0, first)
        let mut centre = i32(0)
        if low >= 0:
            centre = (quantized_code_max(weight, 0, first) + 1) / 2
        let mut largest = i32(0)
        for n in 0..N:
            let mut squares = i32(0)
            for c in 0..K / R:
                let centred = quantized_code(weight, n, first + c) - centre
                squares = squares + centred * centred
            largest = max(largest, squares)
        bound[run] = f32(largest)
"#;
        let pmod = check_source(SourceSet::new(vec![SourceFile {
            path: "packing_bound_test.seismic".to_owned(),
            text: packing_src.to_owned(),
        }]))
        .expect("check packing_bound");
        let pinfo = pmod
            .entries()
            .iter()
            .find(|e| e.name == "packing_bound")
            .expect("packing_bound entry");

        let all_reps = registry::representations();
        for (repr_name, n, k, r) in [
            ("nvfp4g16@rows32", 2usize, 64usize, 4usize),
            ("q4g32s", 2usize, 64usize, 2usize),
        ] {
            let repr = all_reps
                .iter()
                .find(|ri| ri.name == repr_name)
                .unwrap_or_else(|| panic!("unknown repr {repr_name}"))
                .id;
            let bindings = ElementBindings::new().bind("W", repr);
            let entry = pmod
                .entry(pinfo.id, &bindings)
                .unwrap_or_else(|e| panic!("instantiate packing_bound<{repr_name}>: {e:?}"));
            let prog = try_lift_entry(&entry, AdmitContract::Standard)
                .unwrap_or_else(|e| panic!("lift packing_bound<{repr_name}>: {e:?}"));

            let byte_len =
                registry::canonical_bytes(repr, &[n as u64, k as u64]).expect("canonical_bytes")
                    as usize;
            let bytes: Vec<u8> = (0..byte_len)
                .map(|i| ((i.wrapping_mul(37).wrapping_add(13)) & 0x7F) as u8)
                .collect();

            let mut oracle = Interpreter::new(&entry);
            let w_tid = oracle.add_tensor(
                TensorData::encoded(repr, vec![n, k], bytes.clone())
                    .expect("oracle encoded weight"),
            );
            let out_tid =
                oracle.add_tensor(TensorData::dense(DType::F32, vec![r], vec![0.0; r]));
            let oracle_res = oracle
                .run(&[Arg::Tensor(w_tid), Arg::Tensor(out_tid)])
                .expect("oracle run packing_bound");
            let bound_input = oracle_res.inputs().nth(1).expect("oracle bound input");
            let bound_reader = bound_input.tensor();
            let expected: Vec<f32> = (0..r)
                .map(|i| bound_reader.read(i).expect("oracle bound elem") as f32)
                .collect();

            let interp_w = crate::InterpTensor::from_encoded(repr, vec![n, k], bytes)
                .expect("InterpTensor::from_encoded");
            let interp_out = crate::InterpTensor::from_f32(vec![r], &vec![0.0f32; r]);
            let outcome = crate::eval_program(
                &prog,
                &[
                    crate::InterpArg::Tensor(interp_w),
                    crate::InterpArg::Tensor(interp_out),
                ],
            );
            let actual: Vec<f32> = outcome.tensors[1]
                .data
                .iter()
                .map(|s| s.to_f64() as f32)
                .collect();
            assert_eq!(
                actual, expected,
                "LoopIR interp mismatch vs seismic-lang oracle for packing_bound<{repr_name}>"
            );
        }
    }

    #[test]
    fn entry_param_static_const_extents_and_dynamic_dims() {
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;

        // 1. Literal/arithmetic static schema dims vs dynamic `M`.
        let lit_src = r#"
fn static_lit_dims[M](
    x: &tensor[M, 2 * 64 + 128] f32,
    y: &tensor[4 * 4] f32,
    out: &mut tensor[M, 2 * 64 + 128] f32,
):
    for m in 0..M:
        for c in 0..2 * 64 + 128:
            out[m, c] = x[m, c] + y[c % 16]
"#;
        let lit_mod = check_source(SourceSet::new(vec![SourceFile {
            path: "static_lit_dims.seismic".to_owned(),
            text: lit_src.to_owned(),
        }]))
        .expect("check static_lit_dims");
        let lit_info = lit_mod
            .entries()
            .iter()
            .find(|e| e.name == "static_lit_dims")
            .expect("static_lit_dims entry");
        let lit_entry = lit_mod
            .entry(lit_info.id, &ElementBindings::new())
            .expect("instantiate static_lit_dims");
        let lit_prog = try_lift_entry(&lit_entry, AdmitContract::Standard)
            .expect("lift static_lit_dims");

        assert_eq!(
            lit_prog.tensors[0].view.extents,
            vec![
                SymExpr::Extent {
                    tensor: TensorId(0),
                    axis: 0,
                },
                SymExpr::Const(256),
            ]
        );
        assert_eq!(
            lit_prog.tensors[0].view.strides,
            vec![SymExpr::Const(256), SymExpr::Const(1)]
        );
        assert_eq!(lit_prog.tensors[1].view.extents, vec![SymExpr::Const(16)]);
        assert_eq!(lit_prog.tensors[1].view.strides, vec![SymExpr::Const(1)]);

        // 2. Domain-constrained static schema dims (`KV == 4`, `G == 4`, `2 * P + S == 256`)
        //    with dynamic `M` and `P` remaining `SymExpr::Extent`.
        let where_src = r#"
fn static_where_dims[M, KV, G, P, S](
    q: &tensor[M, KV * G, 2 * P + S] f32,
    kv: &tensor[KV] f32,
    rot: &tensor[P] i32,
    out: &mut tensor[M, KV * G, 2 * P + S] f32,
) where KV == 4 and G == 4 and 2 * P + S == 256:
    for m in 0..M:
        for h in 0..KV * G:
            for c in 0..2 * P + S:
                out[m, h, c] = q[m, h, c] + kv[h / G] + f32(rot[0])
"#;
        let where_mod = check_source(SourceSet::new(vec![SourceFile {
            path: "static_where_dims.seismic".to_owned(),
            text: where_src.to_owned(),
        }]))
        .expect("check static_where_dims");
        let where_info = where_mod
            .entries()
            .iter()
            .find(|e| e.name == "static_where_dims")
            .expect("static_where_dims entry");
        let where_entry = where_mod
            .entry(where_info.id, &ElementBindings::new())
            .expect("instantiate static_where_dims");
        let where_prog = try_lift_entry(&where_entry, AdmitContract::Standard)
            .expect("lift static_where_dims");

        assert_eq!(
            where_prog.tensors[0].view.extents,
            vec![
                SymExpr::Extent {
                    tensor: TensorId(0),
                    axis: 0,
                },
                SymExpr::Const(16),
                SymExpr::Const(256),
            ]
        );
        assert_eq!(
            where_prog.tensors[0].view.strides,
            vec![
                SymExpr::Const(4096),
                SymExpr::Const(256),
                SymExpr::Const(1),
            ]
        );
        assert_eq!(where_prog.tensors[1].view.extents, vec![SymExpr::Const(4)]);
        assert_eq!(
            where_prog.tensors[2].view.extents,
            vec![SymExpr::Extent {
                tensor: TensorId(2),
                axis: 0,
            }]
        );
        assert_eq!(
            where_prog.tensors[3].view.extents,
            vec![
                SymExpr::Extent {
                    tensor: TensorId(0),
                    axis: 0,
                },
                SymExpr::Const(16),
                SymExpr::Const(256),
            ]
        );
    }

    /// mxepya #4 witness: nested mutable tensor joins (`s = (f ? b : a); t = (h ? c : s); a[0] = 9; return t`)
    /// must carry upstream storage provenance transitively so mutating `a` invalidates `t`.
    #[test]
    fn mxepya_4_nested_mutable_tensor_join_provenance_rejected() {
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;

        let dummy_src = "fn dummy(x: &tensor[4] f32) -> f32:\n    return x[0]\n";
        let checked = check_source(SourceSet::new(vec![SourceFile {
            path: "mxepya_4_dummy.seismic".to_string(),
            text: dummy_src.to_string(),
        }]))
        .expect("check dummy");
        let entry = checked
            .entry(
                checked.entry_named("dummy").expect("entry"),
                &ElementBindings::new(),
            )
            .expect("specialize");
        let mut lifter = Lifter::new(
            entry.program(),
            entry.arena(),
            AdmitContract::Standard,
            0,
            "nested_join_alias".to_string(),
        );

        let f32_repr = registry::dense(DType::F32);
        let mk_decl = |id: u32, role: TensorRole| TensorDecl {
            id: TensorId(id),
            role,
            view: PhysicalView {
                storage: StorageId(id),
                repr: f32_repr,
                decoded_dtype: DType::F32,
                extents: vec![SymExpr::Const(4)],
                strides: vec![SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access: StorageAccess::DeviceReadWrite,
                slab: None,
            },
        };
        // TensorId(0)=a, (1)=b, (2)=c, (3)=s (snapshot of f?b:a), (4)=t (snapshot of h?c:s)
        lifter.tensors = vec![
            mk_decl(0, TensorRole::InOut),
            mk_decl(1, TensorRole::InOut),
            mk_decl(2, TensorRole::InOut),
            mk_decl(3, TensorRole::Scratch),
            mk_decl(4, TensorRole::Scratch),
        ];

        // First join: s = (f ? b : a)
        let mut s_arms = lifter.tensor_value_storages(&TensorValue::Materialized(
            TensorBinding::identity(TensorId(1), vec![SymExpr::Const(4)]),
        ));
        for st in lifter.tensor_value_storages(&TensorValue::Materialized(
            TensorBinding::identity(TensorId(0), vec![SymExpr::Const(4)]),
        )) {
            if !s_arms.contains(&st) {
                s_arms.push(st);
            }
        }
        lifter.record_snapshot_join(StmtId(0), TensorId(3), s_arms, "if");

        // Second (nested) join: t = (h ? c : s)
        let mut t_arms = lifter.tensor_value_storages(&TensorValue::Materialized(
            TensorBinding::identity(TensorId(2), vec![SymExpr::Const(4)]),
        ));
        for st in lifter.tensor_value_storages(&TensorValue::Materialized(
            TensorBinding::identity(TensorId(3), vec![SymExpr::Const(4)]),
        )) {
            if !t_arms.contains(&st) {
                t_arms.push(st);
            }
        }
        assert!(
            t_arms.contains(&StorageId(0)) && t_arms.contains(&StorageId(1)),
            "mxepya #4: nested join `t` must transitively inherit upstream storages `a` and `b` from `s`, got {t_arms:?}"
        );
        lifter.record_snapshot_join(StmtId(1), TensorId(4), t_arms, "if");

        // Mutate `a[0] = 9.0` after `t`, then return `t` -> must fail closed.
        let noop_if = || Stmt::If {
            cond: PureExpr::Const(ReferenceScalar::Bool(true)),
            then_block: Block {
                scope: ControlScopeId(1),
                domain: WorkDomainId(1),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: Vec::new(),
            },
            else_block: Block {
                scope: ControlScopeId(2),
                domain: WorkDomainId(2),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: Vec::new(),
            },
            joins: vec![],
        };
        let body = Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![
                (StmtId(0), noop_if()),
                (StmtId(1), noop_if()),
                (
                    StmtId(2),
                    Stmt::Store {
                        scope: ControlScopeId(0),
                        tensor: TensorId(0),
                        indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                        value: PureExpr::Const(ReferenceScalar::F32(9.0f32.to_bits())),
                    },
                ),
            ],
            yields: vec![RegionValue::Tensor(TensorId(4))],
            local_scratches: Vec::new(),
        };
        let err = validate_snapshot_tensor_joins(
            &body,
            &lifter.tensors,
            &lifter.snapshot_joins,
            "nested_join_alias",
        )
        .expect_err("mxepya #4: mutating upstream arm `a` after nested join `t` must fail closed");
        assert!(
            matches!(err, LiftError::UnsupportedPrimitive { .. }),
            "expected UnsupportedPrimitive, got {err:?}"
        );
    }

    /// mxepya #6 witness: acquire extraction must compute the backward dependency
    /// slice (ignoring independent store-free `For` loops) and decline fission
    /// cleanly without panicking when an acquire depends on an unsupported `For`.
    #[test]
    fn mxepya_6_acquire_extraction_store_free_for_no_panic() {
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;

        // Case A: independent store-free `for` inside an acquire loop — backward
        // slice drops the unrelated `for` and fission succeeds without panicking.
        let src_indep = r#"
fn acq_indep_for(
    flags: &tensor[8] i32,
    x: &tensor[4, 8] f32,
    out: &mut tensor[4, 8] f32,
):
    for r in 0..4:
        let mut s = 0.0
        for t in 0..4:
            s = s + x[r, t]
        let ready = load_acquire_u64(flags[r * 2])
        let scale = select(i32(ready) != 0, s, 0.0)
        for c in 0..8:
            out[r, c] = x[r, c] + scale
"#;
        let checked_a = check_source(SourceSet::new(vec![SourceFile {
            path: "mxepya_6a.seismic".to_string(),
            text: src_indep.to_string(),
        }]))
        .expect("check mxepya_6a");
        let entry_a = checked_a
            .entry(
                checked_a.entry_named("acq_indep_for").expect("entry"),
                &ElementBindings::new(),
            )
            .expect("specialize");
        let prog_a = try_lift_entry(&entry_a, AdmitContract::Standard)
            .expect("mxepya #6a: independent store-free For must not panic during acquire fission");
        assert!(
            prog_a.body.stmts.len() >= 2,
            "mxepya #6a: independent store-free For should be sliced out so acquire fission still succeeds"
        );

        // Case B: store-free `for` whose result feeds the acquire index — required
        // by the acquire slice, unsupported by pre-pass clone, must decline cleanly (no panic).
        let src_dep = r#"
fn acq_dep_for(
    flags: &tensor[32] i32,
    idx_src: &tensor[4, 4] i32,
    x: &tensor[4, 8] f32,
    out: &mut tensor[4, 8] f32,
):
    for r in 0..4:
        let mut idx = 0
        for t in 0..4:
            idx = idx + idx_src[r, t]
        let clamped = min(max(idx, 0), 15) * 2
        let ready = load_acquire_u64(flags[clamped])
        let scale = select(i32(ready) != 0, 1.0, 0.0)
        for c in 0..8:
            out[r, c] = x[r, c] * scale
"#;
        let checked_b = check_source(SourceSet::new(vec![SourceFile {
            path: "mxepya_6b.seismic".to_string(),
            text: src_dep.to_string(),
        }]))
        .expect("check mxepya_6b");
        let entry_b = checked_b
            .entry(
                checked_b.entry_named("acq_dep_for").expect("entry"),
                &ElementBindings::new(),
            )
            .expect("specialize");
        let prog_b = try_lift_entry(&entry_b, AdmitContract::Standard)
            .expect("mxepya #6b: dependent store-free For must decline fission cleanly without panicking");
        assert_eq!(
            prog_b.body.stmts.len(),
            1,
            "mxepya #6b: dependent store-free For must decline fission and keep original loop"
        );
    }
}

fn collect_domain_equalities(
    arena: &ExprArena,
    expr: AnyExpr,
    out: &mut Vec<(AnyExpr, AnyExpr)>,
) {
    match arena.view(expr) {
        NodeView::Binary {
            op: ExprBinaryOp::And,
            lhs,
            rhs,
        } => {
            collect_domain_equalities(arena, lhs, out);
            collect_domain_equalities(arena, rhs, out);
        }
        NodeView::Nary {
            op: NaryOp::All,
            operands,
        } => {
            for &op in operands {
                collect_domain_equalities(arena, op, out);
            }
        }
        NodeView::Cmp {
            op: CmpOp::Eq,
            lhs,
            rhs,
        } => {
            out.push((lhs, rhs));
        }
        _ => {}
    }
}

fn expr_const_i64(arena: &ExprArena, expr: AnyExpr) -> Option<i64> {
    match arena.view(expr) {
        NodeView::NatConst(v) => i64::try_from(v).ok(),
        NodeView::IntConst(v) => Some(v),
        NodeView::Unary {
            op: ExprUnaryOp::IntFromNat | ExprUnaryOp::NatFromInt,
            operand,
        } => expr_const_i64(arena, operand),
        _ => None,
    }
}

/// Collect inclusive `(min, max)` constant bounds on `CallDimension` symbols
/// from the top-level conjunction of `entry.domain().predicate()`.
fn eval_domain_const_i64(
    arena: &ExprArena,
    expr: AnyExpr,
    known_consts: &HashMap<SymbolId, i64>,
) -> Option<i64> {
    if let Some(c) = expr_const_i64(arena, expr) {
        return Some(c);
    }
    if let Some(sym) = direct_call_dim_symbol(arena, expr) {
        return known_consts.get(&sym).copied();
    }
    match arena.view(expr) {
        NodeView::Binary { op, lhs, rhs } => {
            let l = eval_domain_const_i64(arena, lhs, known_consts)?;
            let r = eval_domain_const_i64(arena, rhs, known_consts)?;
            match op {
                ExprBinaryOp::Add => l.checked_add(r),
                ExprBinaryOp::Sub => l.checked_sub(r),
                ExprBinaryOp::Mul => l.checked_mul(r),
                ExprBinaryOp::Div if r != 0 => l.checked_div(r),
                ExprBinaryOp::Rem if r != 0 => l.checked_rem(r),
                _ => None,
            }
        }
        _ => None,
    }
}

fn eval_domain_const_bool(
    arena: &ExprArena,
    expr: AnyExpr,
    known_consts: &HashMap<SymbolId, i64>,
    positive_syms: &HashSet<SymbolId>,
) -> Option<bool> {
    match arena.view(expr) {
        NodeView::Binary {
            op: ExprBinaryOp::And,
            lhs,
            rhs,
        } => {
            let l = eval_domain_const_bool(arena, lhs, known_consts, positive_syms);
            let r = eval_domain_const_bool(arena, rhs, known_consts, positive_syms);
            match (l, r) {
                (Some(false), _) | (_, Some(false)) => Some(false),
                (Some(true), Some(true)) => Some(true),
                _ => None,
            }
        }
        NodeView::Binary {
            op: ExprBinaryOp::Or,
            lhs,
            rhs,
        } => {
            let l = eval_domain_const_bool(arena, lhs, known_consts, positive_syms);
            let r = eval_domain_const_bool(arena, rhs, known_consts, positive_syms);
            match (l, r) {
                (Some(true), _) | (_, Some(true)) => Some(true),
                (Some(false), Some(false)) => Some(false),
                _ => None,
            }
        }
        NodeView::Nary {
            op: NaryOp::All,
            operands,
        } => {
            let mut all_true = true;
            for &op in operands {
                match eval_domain_const_bool(arena, op, known_consts, positive_syms) {
                    Some(false) => return Some(false),
                    Some(true) => {}
                    None => all_true = false,
                }
            }
            all_true.then_some(true)
        }
        NodeView::Cmp { op, lhs, rhs } => {
            if let (Some(l), Some(r)) = (
                eval_domain_const_i64(arena, lhs, known_consts),
                eval_domain_const_i64(arena, rhs, known_consts),
            ) {
                return Some(match op {
                    CmpOp::Eq => l == r,
                    CmpOp::Ne => l != r,
                    CmpOp::Lt => l < r,
                    CmpOp::Le => l <= r,
                    CmpOp::Gt => l > r,
                    CmpOp::Ge => l >= r,
                });
            }
            if let (Some(sym), Some(0)) = (
                direct_call_dim_symbol(arena, lhs),
                eval_domain_const_i64(arena, rhs, known_consts),
            ) {
                if positive_syms.contains(&sym) {
                    return Some(match op {
                        CmpOp::Eq | CmpOp::Lt | CmpOp::Le => false,
                        CmpOp::Ne | CmpOp::Gt | CmpOp::Ge => true,
                    });
                }
            }
            if let (Some(0), Some(sym)) = (
                eval_domain_const_i64(arena, lhs, known_consts),
                direct_call_dim_symbol(arena, rhs),
            ) {
                if positive_syms.contains(&sym) {
                    return Some(match op {
                        CmpOp::Eq | CmpOp::Gt | CmpOp::Ge => false,
                        CmpOp::Ne | CmpOp::Lt | CmpOp::Le => true,
                    });
                }
            }
            None
        }
        _ => None,
    }
}

fn collect_domain_symbol_bounds(
    arena: &ExprArena,
    expr: AnyExpr,
    known_consts: &HashMap<SymbolId, i64>,
    positive_syms: &HashSet<SymbolId>,
    out: &mut HashMap<SymbolId, (Option<i64>, Option<i64>)>,
) {
    fn record_lo(
        out: &mut HashMap<SymbolId, (Option<i64>, Option<i64>)>,
        sym: SymbolId,
        lo: i64,
    ) {
        let e = out.entry(sym).or_insert((None, None));
        e.0 = Some(e.0.map_or(lo, |cur| cur.max(lo)));
    }
    fn record_hi(
        out: &mut HashMap<SymbolId, (Option<i64>, Option<i64>)>,
        sym: SymbolId,
        hi: i64,
    ) {
        let e = out.entry(sym).or_insert((None, None));
        e.1 = Some(e.1.map_or(hi, |cur| cur.min(hi)));
    }
    match arena.view(expr) {
        NodeView::Binary {
            op: ExprBinaryOp::And,
            lhs,
            rhs,
        } => {
            collect_domain_symbol_bounds(arena, lhs, known_consts, positive_syms, out);
            collect_domain_symbol_bounds(arena, rhs, known_consts, positive_syms, out);
        }
        NodeView::Binary {
            op: ExprBinaryOp::Or,
            lhs,
            rhs,
        } => {
            if eval_domain_const_bool(arena, lhs, known_consts, positive_syms) == Some(false) {
                collect_domain_symbol_bounds(arena, rhs, known_consts, positive_syms, out);
            } else if eval_domain_const_bool(arena, rhs, known_consts, positive_syms) == Some(false)
            {
                collect_domain_symbol_bounds(arena, lhs, known_consts, positive_syms, out);
            } else {
                let mut l_out = HashMap::new();
                let mut r_out = HashMap::new();
                collect_domain_symbol_bounds(arena, lhs, known_consts, positive_syms, &mut l_out);
                collect_domain_symbol_bounds(arena, rhs, known_consts, positive_syms, &mut r_out);
                for (sym, (l_lo, l_hi)) in l_out {
                    if let Some(&(r_lo, r_hi)) = r_out.get(&sym) {
                        let lo = match (l_lo, r_lo) {
                            (Some(a), Some(b)) => Some(a.min(b)),
                            _ => None,
                        };
                        let hi = match (l_hi, r_hi) {
                            (Some(a), Some(b)) => Some(a.max(b)),
                            _ => None,
                        };
                        if lo.is_some() || hi.is_some() {
                            let entry = out.entry(sym).or_insert((None, None));
                            if let Some(v) = lo {
                                entry.0 = Some(entry.0.map_or(v, |cur| cur.max(v)));
                            }
                            if let Some(v) = hi {
                                entry.1 = Some(entry.1.map_or(v, |cur| cur.min(v)));
                            }
                        }
                    }
                }
            }
        }
        NodeView::Nary {
            op: NaryOp::All,
            operands,
        } => {
            for &op in operands {
                collect_domain_symbol_bounds(arena, op, known_consts, positive_syms, out);
            }
        }
        NodeView::Cmp { op, lhs, rhs } => {
            // Normalize `sym`, `sym - c`, `c - sym` against a constant RHS/LHS.
            // `seismic-lang` canonicalizes `P <= 3` as `(3 - P) >= 0` and `P >= 1`
            // as `(P - 1) >= 0`.
            enum AffineSym {
                /// `+1 * sym + offset`
                Pos(SymbolId, i64),
                /// `-1 * sym + offset`
                Neg(SymbolId, i64),
            }
            fn affine_call_dim(arena: &ExprArena, expr: AnyExpr) -> Option<AffineSym> {
                if let Some(sym) = direct_call_dim_symbol(arena, expr) {
                    return Some(AffineSym::Pos(sym, 0));
                }
                match arena.view(expr) {
                    NodeView::Binary {
                        op: ExprBinaryOp::Sub,
                        lhs,
                        rhs,
                    } => {
                        if let (Some(sym), Some(c)) =
                            (direct_call_dim_symbol(arena, lhs), expr_const_i64(arena, rhs))
                        {
                            return c.checked_neg().map(|neg| AffineSym::Pos(sym, neg));
                        }
                        if let (Some(c), Some(sym)) =
                            (expr_const_i64(arena, lhs), direct_call_dim_symbol(arena, rhs))
                        {
                            return Some(AffineSym::Neg(sym, c));
                        }
                        None
                    }
                    NodeView::Binary {
                        op: ExprBinaryOp::Add,
                        lhs,
                        rhs,
                    } => {
                        if let (Some(sym), Some(c)) =
                            (direct_call_dim_symbol(arena, lhs), expr_const_i64(arena, rhs))
                        {
                            return Some(AffineSym::Pos(sym, c));
                        }
                        if let (Some(c), Some(sym)) =
                            (expr_const_i64(arena, lhs), direct_call_dim_symbol(arena, rhs))
                        {
                            return Some(AffineSym::Pos(sym, c));
                        }
                        None
                    }
                    _ => None,
                }
            }
            let apply_cmp = |out: &mut HashMap<SymbolId, (Option<i64>, Option<i64>)>,
                             aff: AffineSym,
                             op: CmpOp,
                             rhs_c: i64| {
                match aff {
                    AffineSym::Pos(sym, off) => {
                        // `sym + off <op> rhs_c`  <=>  `sym <op> rhs_c - off`
                        let Some(bound) = rhs_c.checked_sub(off) else {
                            return;
                        };
                        match op {
                            CmpOp::Gt => {
                                if let Some(lo) = bound.checked_add(1) {
                                    record_lo(out, sym, lo);
                                }
                            }
                            CmpOp::Ge => record_lo(out, sym, bound),
                            CmpOp::Lt => {
                                if let Some(hi) = bound.checked_sub(1) {
                                    record_hi(out, sym, hi);
                                }
                            }
                            CmpOp::Le => record_hi(out, sym, bound),
                            CmpOp::Eq => {
                                record_lo(out, sym, bound);
                                record_hi(out, sym, bound);
                            }
                            CmpOp::Ne => {}
                        }
                    }
                    AffineSym::Neg(sym, off) => {
                        // `off - sym <op> rhs_c`  <=>  `sym <flipped(op)> off - rhs_c`
                        let Some(bound) = off.checked_sub(rhs_c) else {
                            return;
                        };
                        match op {
                            CmpOp::Gt => {
                                // `off - sym > rhs_c` <=> `sym < off - rhs_c`
                                if let Some(hi) = bound.checked_sub(1) {
                                    record_hi(out, sym, hi);
                                }
                            }
                            CmpOp::Ge => record_hi(out, sym, bound),
                            CmpOp::Lt => {
                                // `off - sym < rhs_c` <=> `sym > off - rhs_c`
                                if let Some(lo) = bound.checked_add(1) {
                                    record_lo(out, sym, lo);
                                }
                            }
                            CmpOp::Le => record_lo(out, sym, bound),
                            CmpOp::Eq => {
                                record_lo(out, sym, bound);
                                record_hi(out, sym, bound);
                            }
                            CmpOp::Ne => {}
                        }
                    }
                }
            };
            if let (Some(aff), Some(c)) = (affine_call_dim(arena, lhs), expr_const_i64(arena, rhs)) {
                apply_cmp(out, aff, op, c);
            } else if let (Some(c), Some(aff)) =
                (expr_const_i64(arena, lhs), affine_call_dim(arena, rhs))
            {
                let flipped = match op {
                    CmpOp::Gt => CmpOp::Lt,
                    CmpOp::Ge => CmpOp::Le,
                    CmpOp::Lt => CmpOp::Gt,
                    CmpOp::Le => CmpOp::Ge,
                    CmpOp::Eq => CmpOp::Eq,
                    CmpOp::Ne => CmpOp::Ne,
                };
                apply_cmp(out, aff, flipped, c);
            } else {
                // Also extract lower bounds from non-constant RHS expressions
                // over non-negative `CallDimension`s, e.g.:
                //   `FW >= FILE_ENTRY(M * K)`  (canonicalized as `FW - (10 + 2 * M * K) >= 0`)
                fn nonneg_expr_min_i64(arena: &ExprArena, expr: AnyExpr) -> Option<i64> {
                    if let Some(c) = expr_const_i64(arena, expr) {
                        return Some(c);
                    }
                    if direct_call_dim_symbol(arena, expr).is_some() {
                        return Some(0);
                    }
                    match arena.view(expr) {
                        NodeView::Binary {
                            op: ExprBinaryOp::Add,
                            lhs,
                            rhs,
                        } => {
                            let l = nonneg_expr_min_i64(arena, lhs)?;
                            let r = nonneg_expr_min_i64(arena, rhs)?;
                            l.checked_add(r)
                        }
                        NodeView::Binary {
                            op: ExprBinaryOp::Mul,
                            lhs,
                            rhs,
                        } => {
                            let l = nonneg_expr_min_i64(arena, lhs)?;
                            let r = nonneg_expr_min_i64(arena, rhs)?;
                            if l >= 0 && r >= 0 {
                                l.checked_mul(r)
                            } else {
                                None
                            }
                        }
                        _ => None,
                    }
                }
                // Case 1: `(sym - rhs_expr) >= c` or `> c`  <=>  `sym >= rhs_expr + c`
                if let (
                    NodeView::Binary {
                        op: ExprBinaryOp::Sub,
                        lhs: sub_l,
                        rhs: sub_r,
                    },
                    Some(c),
                ) = (arena.view(lhs), expr_const_i64(arena, rhs))
                {
                    if let (Some(sym), Some(min_r)) = (
                        direct_call_dim_symbol(arena, sub_l),
                        nonneg_expr_min_i64(arena, sub_r),
                    ) {
                        match op {
                            CmpOp::Ge | CmpOp::Eq => {
                                if let Some(lo) = min_r.checked_add(c) {
                                    record_lo(out, sym, lo);
                                }
                            }
                            CmpOp::Gt => {
                                if let Some(lo) = min_r.checked_add(c).and_then(|v| v.checked_add(1))
                                {
                                    record_lo(out, sym, lo);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                // Case 2: `sym >= rhs_expr` or `sym > rhs_expr`
                if let (Some(sym), Some(min_r)) = (
                    direct_call_dim_symbol(arena, lhs),
                    nonneg_expr_min_i64(arena, rhs),
                ) {
                    match op {
                        CmpOp::Ge | CmpOp::Eq => record_lo(out, sym, min_r),
                        CmpOp::Gt => {
                            if let Some(lo) = min_r.checked_add(1) {
                                record_lo(out, sym, lo);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        _ => {}
    }
}

fn gcd_i64(mut a: i64, mut b: i64) -> i64 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn record_sym_divisor<K: Eq + std::hash::Hash>(map: &mut HashMap<K, i64>, key: K, div: i64) {
    if div <= 1 {
        return;
    }
    map.entry(key)
        .and_modify(|cur| {
            let g = gcd_i64(*cur, div);
            if g > 0 {
                if let Some(lcm) = (*cur / g).checked_mul(div) {
                    *cur = lcm;
                }
            }
        })
        .or_insert(div);
}

/// Collect `CallDimension` symbols statically proven divisible by a positive
/// constant (`sym % d == 0`) from the top-level conjunction of
/// `entry.domain().predicate()`.
fn collect_domain_symbol_divisors(
    arena: &ExprArena,
    expr: AnyExpr,
    known_consts: &HashMap<SymbolId, i64>,
    positive_syms: &HashSet<SymbolId>,
    out: &mut HashMap<SymbolId, i64>,
) {
    match arena.view(expr) {
        NodeView::Binary {
            op: ExprBinaryOp::And,
            lhs,
            rhs,
        } => {
            collect_domain_symbol_divisors(arena, lhs, known_consts, positive_syms, out);
            collect_domain_symbol_divisors(arena, rhs, known_consts, positive_syms, out);
        }
        NodeView::Nary {
            op: NaryOp::All,
            operands,
        } => {
            for &op in operands {
                collect_domain_symbol_divisors(arena, op, known_consts, positive_syms, out);
            }
        }
        NodeView::Binary {
            op: ExprBinaryOp::Or,
            lhs,
            rhs,
        } => {
            if eval_domain_const_bool(arena, lhs, known_consts, positive_syms) == Some(false) {
                collect_domain_symbol_divisors(arena, rhs, known_consts, positive_syms, out);
            } else if eval_domain_const_bool(arena, rhs, known_consts, positive_syms) == Some(false)
            {
                collect_domain_symbol_divisors(arena, lhs, known_consts, positive_syms, out);
            } else {
                let mut l_map = HashMap::new();
                let mut r_map = HashMap::new();
                collect_domain_symbol_divisors(
                    arena,
                    lhs,
                    known_consts,
                    positive_syms,
                    &mut l_map,
                );
                collect_domain_symbol_divisors(
                    arena,
                    rhs,
                    known_consts,
                    positive_syms,
                    &mut r_map,
                );
                for (sym, ld) in l_map {
                    if let Some(&rd) = r_map.get(&sym) {
                        let g = gcd_i64(ld, rd);
                        if g == 0 || g > 1 {
                            if g == 0 {
                                out.insert(sym, 0);
                            } else {
                                record_sym_divisor(out, sym, g);
                            }
                        }
                    }
                }
            }
        }
        NodeView::Cmp {
            op: CmpOp::Eq,
            lhs,
            rhs,
        } => {
            let extract_rem = |e: AnyExpr| -> Option<(SymbolId, i64)> {
                match arena.view(e) {
                    NodeView::Binary {
                        op: ExprBinaryOp::Rem,
                        lhs: rl,
                        rhs: rr,
                    } => {
                        let sym = direct_call_dim_symbol(arena, rl)?;
                        let d = expr_const_i64(arena, rr)?;
                        (d > 1).then_some((sym, d))
                    }
                    _ => None,
                }
            };
            if let (Some((sym, d)), Some(0)) = (extract_rem(lhs), expr_const_i64(arena, rhs)) {
                record_sym_divisor(out, sym, d);
            } else if let (Some(0), Some((sym, d))) = (expr_const_i64(arena, lhs), extract_rem(rhs))
            {
                record_sym_divisor(out, sym, d);
            } else if let (Some(sym), Some(0)) =
                (direct_call_dim_symbol(arena, lhs), expr_const_i64(arena, rhs))
            {
                // `sym == 0` is divisible by every integer (identity under `gcd` in `Or`).
                out.insert(sym, 0);
            } else if let (Some(0), Some(sym)) =
                (expr_const_i64(arena, lhs), direct_call_dim_symbol(arena, rhs))
            {
                out.insert(sym, 0);
            }
        }
        _ => {}
    }
}

/// Collect `CallDimension` symbols statically proven strictly positive (`> 0`)
/// by the top-level conjunction of `entry.domain().predicate()`.
fn collect_domain_positive_symbols(
    arena: &ExprArena,
    expr: AnyExpr,
    out: &mut HashSet<SymbolId>,
) {
    match arena.view(expr) {
        NodeView::Binary {
            op: ExprBinaryOp::And,
            lhs,
            rhs,
        } => {
            collect_domain_positive_symbols(arena, lhs, out);
            collect_domain_positive_symbols(arena, rhs, out);
        }
        NodeView::Nary {
            op: NaryOp::All,
            operands,
        } => {
            for &op in operands {
                collect_domain_positive_symbols(arena, op, out);
            }
        }
        NodeView::Cmp { op, lhs, rhs } => {
            let l_sym = direct_call_dim_symbol(arena, lhs);
            let r_sym = direct_call_dim_symbol(arena, rhs);
            let l_const = expr_const_i64(arena, lhs);
            let r_const = expr_const_i64(arena, rhs);
            match op {
                CmpOp::Gt => {
                    if let (Some(sym), Some(c)) = (l_sym, r_const) {
                        if c >= 0 {
                            out.insert(sym);
                        }
                    }
                }
                CmpOp::Ge => {
                    if let (Some(sym), Some(c)) = (l_sym, r_const) {
                        if c >= 1 {
                            out.insert(sym);
                        }
                    }
                }
                CmpOp::Lt => {
                    if let (Some(c), Some(sym)) = (l_const, r_sym) {
                        if c >= 0 {
                            out.insert(sym);
                        }
                    }
                }
                CmpOp::Le => {
                    if let (Some(c), Some(sym)) = (l_const, r_sym) {
                        if c >= 1 {
                            out.insert(sym);
                        }
                    }
                }
                CmpOp::Ne => {
                    if let (Some(sym), Some(0)) = (l_sym, r_const) {
                        out.insert(sym);
                    }
                    if let (Some(0), Some(sym)) = (l_const, r_sym) {
                        out.insert(sym);
                    }
                }
                CmpOp::Eq => {
                    if let (Some(sym), Some(c)) = (l_sym, r_const) {
                        if c >= 1 {
                            out.insert(sym);
                        }
                    }
                    if let (Some(c), Some(sym)) = (l_const, r_sym) {
                        if c >= 1 {
                            out.insert(sym);
                        }
                    }
                }
            }
        }
        _ => {}
    }
}

/// Returns `true` iff `expr` (whose lowered symbolic value is `sym_val`) is
/// statically proven strictly positive (`> 0`), either via a positive constant
/// or via `entry.domain()` positivity proofs (AS-26).
fn expr_statically_positive(
    arena: &ExprArena,
    expr: AnyExpr,
    sym_val: &SymExpr,
    positive_syms: &HashSet<SymbolId>,
) -> bool {
    if matches!(sym_val, SymExpr::Const(c) if *c > 0) {
        return true;
    }
    fn arena_expr_positive(
        arena: &ExprArena,
        expr: AnyExpr,
        positive_syms: &HashSet<SymbolId>,
    ) -> bool {
        match arena.view(expr) {
            NodeView::NatConst(v) => v > 0,
            NodeView::IntConst(v) => v > 0,
            NodeView::Symbol(sym) => positive_syms.contains(&sym),
            NodeView::Unary {
                op: ExprUnaryOp::IntFromNat | ExprUnaryOp::NatFromInt,
                operand,
            } => arena_expr_positive(arena, operand, positive_syms),
            NodeView::Binary {
                op: ExprBinaryOp::Mul,
                lhs,
                rhs,
            } => {
                arena_expr_positive(arena, lhs, positive_syms)
                    && arena_expr_positive(arena, rhs, positive_syms)
            }
            NodeView::Nary {
                op: NaryOp::Product,
                operands,
            } => {
                !operands.is_empty()
                    && operands
                        .iter()
                        .all(|&op| arena_expr_positive(arena, op, positive_syms))
            }
            _ => false,
        }
    }
    arena_expr_positive(arena, expr, positive_syms)
}

fn sym_contains_param(expr: &SymExpr) -> bool {
    match expr {
        SymExpr::Param(_) => true,
        SymExpr::Const(_) | SymExpr::Axis(_) | SymExpr::Extent { .. } => false,
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::FloorDiv(a, b)
        | SymExpr::CeilDiv(a, b)
        | SymExpr::Max(a, b)
        | SymExpr::Min(a, b) => sym_contains_param(a) || sym_contains_param(b),
    }
}

fn dtype_int_bounds(dt: DType) -> (i128, i128) {
    match dt {
        DType::Bool => (0, 1),
        DType::I32 => (i128::from(i32::MIN), i128::from(i32::MAX)),
        DType::U32 => (0, i128::from(u32::MAX)),
        DType::U64 => (0, i128::from(u64::MAX)),
        DType::F32 | DType::F16 | DType::BF16 => (i128::MIN, i128::MAX),
    }
}

fn sym_expr_bounds(sym: &SymExpr, param_dtypes: &HashMap<ValId, DType>) -> (i128, i128) {
    match sym {
        SymExpr::Const(c) => (i128::from(*c), i128::from(*c)),
        SymExpr::Axis(_) | SymExpr::Extent { .. } => (0, i128::from(i32::MAX)),
        SymExpr::Param(v) => {
            let dt = param_dtypes.get(v).copied().unwrap_or(DType::I32);
            dtype_int_bounds(dt)
        }
        SymExpr::Add(a, b) => {
            let (la, ha) = sym_expr_bounds(a, param_dtypes);
            let (lb, hb) = sym_expr_bounds(b, param_dtypes);
            (la.saturating_add(lb), ha.saturating_add(hb))
        }
        SymExpr::Sub(a, b) => {
            let (la, ha) = sym_expr_bounds(a, param_dtypes);
            let (lb, hb) = sym_expr_bounds(b, param_dtypes);
            (la.saturating_sub(hb), ha.saturating_sub(lb))
        }
        SymExpr::Mul(a, b) => {
            let (la, ha) = sym_expr_bounds(a, param_dtypes);
            let (lb, hb) = sym_expr_bounds(b, param_dtypes);
            let corners = [
                la.saturating_mul(lb),
                la.saturating_mul(hb),
                ha.saturating_mul(lb),
                ha.saturating_mul(hb),
            ];
            let lo = corners.into_iter().min().unwrap_or(i128::MIN);
            let hi = corners.into_iter().max().unwrap_or(i128::MAX);
            (lo, hi)
        }
        SymExpr::Min(a, b) => {
            let (la, ha) = sym_expr_bounds(a, param_dtypes);
            let (lb, hb) = sym_expr_bounds(b, param_dtypes);
            (la.min(lb), ha.min(hb))
        }
        SymExpr::Max(a, b) => {
            let (la, ha) = sym_expr_bounds(a, param_dtypes);
            let (lb, hb) = sym_expr_bounds(b, param_dtypes);
            (la.max(lb), ha.max(hb))
        }
        SymExpr::FloorDiv(a, b) => {
            let (la, ha) = sym_expr_bounds(a, param_dtypes);
            let (lb, hb) = sym_expr_bounds(b, param_dtypes);
            if lb > 0 && la >= 0 {
                (la / hb, ha / lb)
            } else {
                (i128::MIN, i128::MAX)
            }
        }
        SymExpr::CeilDiv(a, b) => {
            let (la, ha) = sym_expr_bounds(a, param_dtypes);
            let (lb, hb) = sym_expr_bounds(b, param_dtypes);
            if lb > 0 && la >= 0 {
                (
                    la.saturating_add(hb.saturating_sub(1)) / hb,
                    ha.saturating_add(lb.saturating_sub(1)) / lb,
                )
            } else {
                (i128::MIN, i128::MAX)
            }
        }
    }
}

fn bounds_fit_i32(lo: i128, hi: i128) -> bool {
    lo >= i128::from(i32::MIN) && hi <= i128::from(i32::MAX)
}

fn widen_sym_operand(expr: PureExpr, from: DType, to: DType) -> PureExpr {
    if from == to {
        expr
    } else {
        PureExpr::Cast {
            arg: Box::new(expr),
            from,
            to,
        }
    }
}

fn narrow_sym_pure_to_i32_checked(
    sym: Option<&SymExpr>,
    expr: PureExpr,
    param_dtypes: &HashMap<ValId, DType>,
) -> PureExpr {
    match expr {
        PureExpr::Const(ReferenceScalar::U64(v)) => {
            let v32 = i32::try_from(v).unwrap_or_else(|_| {
                panic!(
                    "lift invariant violation: symbolic constant {v} overflows required I32 dtype"
                )
            });
            PureExpr::Const(ReferenceScalar::I32(v32))
        }
        other => {
            if let Some(s) = sym {
                let (lo, hi) = sym_expr_bounds(s, param_dtypes);
                if bounds_fit_i32(lo, hi) {
                    return PureExpr::Cast {
                        arg: Box::new(other),
                        from: DType::U64,
                        to: DType::I32,
                    };
                }
            }
            panic!(
                "lift invariant violation: 64-bit symbolic expression {other:?} overflows required I32 dtype"
            )
        }
    }
}

fn sym_to_pure_typed(
    sym: &SymExpr,
    param_dtypes: &HashMap<ValId, DType>,
    emit_divrem: &mut impl FnMut(PureExpr, PureExpr, DType) -> ValId,
) -> (PureExpr, DType) {
    match sym {
        SymExpr::Const(c) => {
            if let Ok(v32) = i32::try_from(*c) {
                (PureExpr::Const(ReferenceScalar::I32(v32)), DType::I32)
            } else if let Ok(v64) = u64::try_from(*c) {
                (PureExpr::Const(ReferenceScalar::U64(v64)), DType::U64)
            } else {
                panic!(
                    "lift invariant violation: symbolic constant {c} out of representable i32/u64 range"
                )
            }
        }
        SymExpr::Param(v) => {
            let dt = param_dtypes.get(v).copied().unwrap_or(DType::I32);
            match dt {
                DType::U64 => (PureExpr::Val(*v), DType::U64),
                DType::I32 => (PureExpr::Val(*v), DType::I32),
                DType::U32 => (
                    PureExpr::Cast {
                        arg: Box::new(PureExpr::Val(*v)),
                        from: DType::U32,
                        to: DType::U64,
                    },
                    DType::U64,
                ),
                other => (PureExpr::Val(*v), other),
            }
        }
        SymExpr::Axis(a) => (PureExpr::Axis(*a), DType::I32),
        SymExpr::Extent { tensor, axis } => (
            PureExpr::Extent {
                tensor: *tensor,
                axis: *axis,
            },
            DType::I32,
        ),
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::Max(a, b)
        | SymExpr::Min(a, b) => {
            let (la, da) = sym_to_pure_typed(a, param_dtypes, emit_divrem);
            let (rb, db) = sym_to_pure_typed(b, param_dtypes, emit_divrem);
            let (lo, hi) = sym_expr_bounds(sym, param_dtypes);
            let needs_u64 = da == DType::U64
                || db == DType::U64
                || (matches!(sym, SymExpr::Add(..) | SymExpr::Sub(..) | SymExpr::Mul(..))
                    && lo > i128::from(i32::MAX));
            if matches!(sym, SymExpr::Add(..) | SymExpr::Sub(..) | SymExpr::Mul(..))
                && !needs_u64
                && hi < i128::from(i32::MIN)
            {
                panic!(
                    "lift invariant violation: signed symbolic arithmetic {sym:?} overflows representable I32 range [{lo}, {hi}]"
                );
            }
            let dtype = if needs_u64 { DType::U64 } else { DType::I32 };
            let op = match sym {
                SymExpr::Add(..) => PureBinaryOp::Add,
                SymExpr::Sub(..) => PureBinaryOp::Sub,
                SymExpr::Mul(..) => PureBinaryOp::Mul,
                SymExpr::Max(..) => PureBinaryOp::Max,
                SymExpr::Min(..) => PureBinaryOp::Min,
                _ => unreachable!(),
            };
            (
                PureExpr::Binary {
                    op,
                    lhs: Box::new(widen_sym_operand(la, da, dtype)),
                    rhs: Box::new(widen_sym_operand(rb, db, dtype)),
                    dtype,
                },
                dtype,
            )
        }
        SymExpr::FloorDiv(a, b) => {
            let (la, da) = sym_to_pure_typed(a, param_dtypes, emit_divrem);
            let (rb, db) = sym_to_pure_typed(b, param_dtypes, emit_divrem);
            let dtype = if da == DType::U64 || db == DType::U64 {
                DType::U64
            } else {
                DType::I32
            };
            let dst = emit_divrem(
                widen_sym_operand(la, da, dtype),
                widen_sym_operand(rb, db, dtype),
                dtype,
            );
            (PureExpr::Val(dst), dtype)
        }
        SymExpr::CeilDiv(a, b) => {
            let (la, da) = sym_to_pure_typed(a, param_dtypes, emit_divrem);
            let (rb, db) = sym_to_pure_typed(b, param_dtypes, emit_divrem);
            let (lo_a, _hi_a) = sym_expr_bounds(a, param_dtypes);
            let (lo_b, _hi_b) = sym_expr_bounds(b, param_dtypes);
            let sum_lo = lo_a.saturating_add(lo_b);
            let dtype = if da == DType::U64
                || db == DType::U64
                || sum_lo > i128::from(i32::MAX)
            {
                DType::U64
            } else {
                DType::I32
            };
            let la = widen_sym_operand(la, da, dtype);
            let rb = widen_sym_operand(rb, db, dtype);
            let one = if dtype == DType::U64 {
                PureExpr::Const(ReferenceScalar::U64(1))
            } else {
                PureExpr::Const(ReferenceScalar::I32(1))
            };
            let num = PureExpr::Binary {
                op: PureBinaryOp::Sub,
                lhs: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Add,
                    lhs: Box::new(la),
                    rhs: Box::new(rb.clone()),
                    dtype,
                }),
                rhs: Box::new(one),
                dtype,
            };
            let dst = emit_divrem(num, rb, dtype);
            (PureExpr::Val(dst), dtype)
        }
    }
}
