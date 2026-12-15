//! A refinement belongs to the logical value before conversion to its storage
//! word. A parameter is certified by binding, a local value by its defining
//! check. Facts follow SSA identities and never a source variable name.
use super::*;
use crate::analysis::{IntRange, RangeEnv};
use crate::compute::lift::{lower_nat_expr, SymbolicLift};
use seismic_lang::expr::SymbolId;
use seismic_lang::program::{LogicalKernelEntry, ParameterKind, RefinedIndexTy, ABSENT_INDEX};
use std::collections::HashMap;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Refinement {
    Index(SymExpr),
    Optional(SymExpr),
    Range(SymExpr),
}

impl Refinement {
    pub(super) fn from_schema(
        ty: &RefinedIndexTy,
        entry: &LogicalKernelEntry,
        symbols: &HashMap<SymbolId, SymExpr>,
    ) -> Result<Option<Self>, LiftError> {
        let lower = |b| lower_nat_expr(b, &entry.arena, symbols);
        Ok(Some(match ty {
            RefinedIndexTy::Index { bound, .. } => Self::Index(lower(*bound)?),
            RefinedIndexTy::OptIndex {
                bound,
                absent_sentinel,
                ..
            } => {
                assert_eq!(*absent_sentinel, u64::from(ABSENT_INDEX));
                Self::Optional(lower(*bound)?)
            }
            RefinedIndexTy::Range { bound, .. } => Self::Range(lower(*bound)?),
            RefinedIndexTy::NicheEnum(_) => return Ok(None),
        }))
    }

    pub(super) fn dimension_binding<'a>(&self, ty: &'a TypeExpr) -> Option<(&'a str, &SymExpr)> {
        let (formal, actual) = match (ty, self) {
            (TypeExpr::Index { bound }, Self::Index(n))
            | (TypeExpr::Range { bound }, Self::Range(n)) => (bound, n),
            (TypeExpr::Option(inner), Self::Optional(n)) => {
                let TypeExpr::Index { bound } = inner.as_ref() else {
                    return None;
                };
                (bound, n)
            }
            _ => return None,
        };
        let ExprKind::Ident(name) = &formal.kind else {
            return None;
        };
        Some((name, actual))
    }

    pub(super) fn implies(&self, target: &Self) -> bool {
        match (self, target) {
            (Self::Index(a), Self::Index(b))
            | (Self::Optional(a), Self::Optional(b))
            | (Self::Range(a), Self::Range(b)) => {
                a == b || matches!((a, b), (SymExpr::Const(x), SymExpr::Const(y)) if x <= y)
            }
            _ => false,
        }
    }

    pub(super) fn storage(&self) -> DType {
        match self {
            Self::Index(_) => DType::U32,
            Self::Optional(_) => DType::I32,
            Self::Range(_) => DType::U64,
        }
    }
}

#[derive(Default)]
pub(super) struct Refinements {
    pub(super) scalars: BTreeMap<ValId, Refinement>,
    pub(super) tensors: BTreeMap<TensorId, Refinement>,
    // A mutable parameter can be output-only; binding does not validate its
    // prior contents. Check a reached read before promising the loaded value.
    unchecked_inputs: BTreeSet<TensorId>,
    pub(super) ranges: RangeEnv,
    dimensions: BTreeSet<ValId>,
    positive: BTreeSet<ValId>,
    non_nan: BTreeSet<ValId>,
}

impl Refinements {
    fn fits_index_word(&self, end: &SymExpr) -> bool {
        match end {
            SymExpr::Const(n) => u32::try_from(*n).is_ok(),
            SymExpr::Param(id) => self.dimensions.contains(id),
            _ => false,
        }
    }

    pub(super) fn record_domain(&mut self, axis: AxisId, start: &SymExpr, end: &SymExpr) {
        self.ranges.record_axis_range(axis, start, end);
        if *start == SymExpr::Const(0) {
            self.ranges.axis_unit_ends.insert(axis, end.clone());
        }
    }

    // Inlining binds each argument to a fresh SSA value. Preserve proven
    // integer ranges across those bindings, including ordinary local aliases.
    pub(super) fn record_let(&mut self, dst: ValId, dtype: DType, expr: &PureExpr) {
        if dtype == DType::F32 && self.excludes_nan(expr) {
            self.non_nan.insert(dst);
        }
        if dtype.is_int() {
            if let Some(range) = self
                .ranges
                .eval_pure_range(expr)
                .filter(|r| r.fits_dtype(dtype))
            {
                self.ranges.val_ranges.insert(dst, range);
            }
        }
    }

    fn excludes_nan(&self, e: &PureExpr) -> bool {
        match e {
            PureExpr::Val(id) => self.non_nan.contains(id),
            PureExpr::Const(ReferenceScalar::F32(bits)) => !f32::from_bits(*bits).is_nan(),
            PureExpr::Unary { op: LangUnaryOp::Neg, arg, .. } => self.excludes_nan(arg),
            _ => false,
        }
    }

    // Comparing an SSA value to itself is an ordered test. Re-evaluating
    // an arbitrary expression in the true branch need not give the same bits.
    pub(super) fn record_float_join(
        &mut self, id: ValId, cond: &PureExpr, left: &PureExpr, right: &PureExpr,
    ) {
        let ordered = matches!(cond, PureExpr::Binary { op: PureBinaryOp::Eq, lhs, rhs, .. }
            if matches!(left, PureExpr::Val(_)) && lhs.as_ref() == left && rhs.as_ref() == left);
        if (ordered || self.excludes_nan(left)) && self.excludes_nan(right) {
            self.non_nan.insert(id);
        }
    }

    pub(super) fn record_positive(&mut self, id: ValId) {
        self.positive.insert(id);
    }

    pub(super) fn positive(&self, id: ValId) -> bool {
        self.positive.contains(&id)
    }

    pub(super) fn is_dimension(&self, id: ValId) -> bool {
        self.dimensions.contains(&id)
    }

    pub(super) fn zero_based_end(&self, axis: AxisId) -> Option<&SymExpr> {
        self.ranges.axis_unit_ends.get(&axis)
    }

    pub(super) fn index_bound(&self, value: &PureExpr) -> Option<SymExpr> {
        match value {
            PureExpr::Axis(axis) => self
                .zero_based_end(*axis)
                .filter(|end| self.fits_index_word(end))
                .cloned(),
            PureExpr::Val(id) => match self.scalars.get(id)? {
                Refinement::Index(n) if self.fits_index_word(n) => Some(n.clone()),
                _ => None,
            },
            _ => None,
        }
    }

    fn optional_word(&self, expr: &PureExpr) -> Option<Refinement> {
        if let PureExpr::Val(id) = expr {
            if let Some(r @ Refinement::Optional(_)) = self.scalars.get(id) {
                return Some(r.clone());
            }
        }
        self.index_bound(expr).map(Refinement::Optional)
    }

    // I32 and U32 transport the same tag bits. Both alternatives must
    // prove the result bound, but absence imposes no payload constraint.
    pub(super) fn joined_word(&self, left: &PureExpr, right: &PureExpr) -> Option<Refinement> {
        let absent =
            |value: &PureExpr| matches!(value, PureExpr::Const(ReferenceScalar::U32(ABSENT_INDEX)));
        if absent(left) {
            return self.optional_word(right);
        }
        if absent(right) {
            return self.optional_word(left);
        }
        let (a, b) = match (self.index_bound(left), self.index_bound(right)) {
            (Some(a), Some(b)) => (Refinement::Index(a), Refinement::Index(b)),
            _ => (self.optional_word(left)?, self.optional_word(right)?),
        };
        if a.implies(&b) {
            Some(b)
        } else if b.implies(&a) {
            Some(a)
        } else {
            None
        }
    }

    // An extremum transports one candidate's index or its empty identity.
    // Only the yielded index (never the number of iterations) proves a bound.
    pub(super) fn candidate(&self, value: &RegionValue) -> Option<Refinement> {
        let RegionValue::Scalar(expr, DType::U32 | DType::I32) = value else {
            return None;
        };
        self.optional_word(expr)
    }

    pub(super) fn entry(
        entry: &LogicalKernelEntry,
        init: &crate::compute::lift::InitializedKernelEntry,
    ) -> Result<Self, LiftError> {
        let mut facts = Self::default();
        for dim in &entry.schema.dimensions {
            if let Some(SymExpr::Param(id)) = init.symbols.get(&dim.symbol) {
                facts.dimensions.insert(*id);
                // Runtime extent binding checks every dimension fits i32.
                let range = entry.bindings.known_dims.get(&dim.name)
                    .and_then(|&n| i32::try_from(n).ok())
                    .map_or(IntRange { lo: 0, hi: i128::from(i32::MAX) },
                        |n| IntRange::exact(i128::from(n)));
                facts.ranges.val_ranges.insert(*id, range);
                if range.lo > 0 {
                    facts.positive.insert(*id);
                }
            }
        }
        for obligation in &entry.schema.bind_obligations {
            if let seismic_lang::program::BindObligation::ScalarPositive { param } = obligation {
                facts.positive.insert(init.param_scalars[param]);
            }
        }
        for param in entry.schema.parameters.iter().filter(|p| p.present) {
            match &param.kind {
                ParameterKind::Refined(r) => {
                    if let Some(fact) = Refinement::from_schema(r, entry, &init.symbols)? {
                        facts.scalars.insert(init.param_scalars[&param.id], fact);
                    }
                }
                ParameterKind::View(view) => {
                    if let ViewElem::Refined(r) = &view.elem {
                        if let Some(fact) = Refinement::from_schema(r, entry, &init.symbols)? {
                            let id = init.param_tensors[&param.id];
                            if matches!(&view.backing, ViewBacking::Storage(storage)
                                if storage.access == seismic_lang::entry::TensorAccess::Mutable)
                            {
                                facts.unchecked_inputs.insert(id);
                            }
                            facts.tensors.insert(id, fact);
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(facts)
    }
}

pub(super) fn predicate(op: PureBinaryOp, lhs: PureExpr, rhs: PureExpr) -> PureExpr {
    PureExpr::Binary {
        op,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
        dtype: DType::Bool,
    }
}

fn invalid(detail: impl Into<String>) -> LiftError {
    LiftError::UnsupportedExpr {
        context: "refined value".into(),
        kind: detail.into(),
    }
}

impl AstLifter<'_> {
    // Only comparisons of the same typed SSA value prove positivity. A
    // cast can discard high bits or change sign. Neither a disjunction nor
    // the result of reloading mutable storage identifies a witness.
    fn record_positive_guard(&mut self, guard: &PureExpr, added: &mut Vec<ValId>) {
        use PureBinaryOp as Op;
        let PureExpr::Binary { op, lhs, rhs, .. } = guard else { return };
        let (value, lower) = match op {
            Op::LogicalAnd => {
                self.record_positive_guard(lhs, added);
                self.record_positive_guard(rhs, added);
                return;
            }
            Op::Gt => (lhs, rhs),
            Op::Lt => (rhs, lhs),
            _ => return,
        };
        let (PureExpr::Val(id), PureExpr::Const(zero)) = (value.as_ref(), lower.as_ref())
            else { return };
        if zero.dtype().is_int() && zero.bits() == 0
            && self.scalars.values().any(|v| *v == (*id, zero.dtype()))
            && self.refinements.positive.insert(*id)
        {
            added.push(*id);
        }
    }

    pub(super) fn lift_true_arm(
        &mut self, guard: &PureExpr, body: &Block, out: &mut ComputationBlock,
    ) -> Result<Option<(PureExpr, DType)>, LiftError> {
        let mut added = Vec::new();
        self.record_positive_guard(guard, &mut added);
        let result = self.lift_block_into(body, out);
        for id in added {
            self.refinements.positive.remove(&id);
        }
        result
    }

    /// A full TopK transports an index, including when every score
    /// is -infinity. A filter, NaN or short domain can leave absent slots.
    pub(super) fn full_topk_bound(
        &self, domain: &IterationDomain, yields: &[RegionValue], k: u32,
    ) -> Option<SymExpr> {
        use seismic_lang::expr::{AnyExpr, CmpOp, NodeView};
        let IterationDomain::Range {
            axis, start: SymExpr::Const(0), step: SymExpr::Const(1), end,
        } = domain else { return None };
        let [RegionValue::Scalar(score, DType::F32), RegionValue::Scalar(index, _)] = yields
            else { return None };
        if !self.refinements.excludes_nan(score) || index != &PureExpr::Axis(*axis)
            || !self.refinements.fits_index_word(end) {
            return None;
        }
        let k = i64::from(k);
        let arena = &self.entry.arena;
        // Specialization can discharge K <= E before lifting. In that
        // case the same bound follows from the fixed dimension itself.
        let enough = self.refinements.ranges.eval_sym_range(end).is_some_and(|r| r.lo >= i128::from(k)) ||
            self.entry.domain.requires_any(|p| {
                let NodeView::Cmp { op, lhs: AnyExpr::Nat(l), rhs: AnyExpr::Nat(r) } =
                    arena.view(p.node().into()) else { return false };
                let (lo, hi) = match op {
                    CmpOp::Le | CmpOp::Lt => (l, r),
                    CmpOp::Ge | CmpOp::Gt => (r, l),
                    _ => return false,
                };
                lower_nat_expr(lo, arena, self.symbols).is_ok_and(|e|
                    matches!(e, SymExpr::Const(n) if n >= k))
                    && lower_nat_expr(hi, arena, self.symbols).is_ok_and(|e| e == *end)
            });
        enough.then(|| end.clone())
    }

    pub(super) fn refinement(&self, ty: &TypeExpr) -> Result<Option<Refinement>, LiftError> {
        Ok(Some(match ty {
            TypeExpr::Index { bound } => Refinement::Index(self.eval_sym_expr(bound)?),
            TypeExpr::Range { bound } => Refinement::Range(self.eval_sym_expr(bound)?),
            TypeExpr::Option(inner) => match inner.as_ref() {
                TypeExpr::Index { bound } => Refinement::Optional(self.eval_sym_expr(bound)?),
                _ => return Ok(None),
            },
            _ => return Ok(None),
        }))
    }

    pub(super) fn check(&mut self, cond: PureExpr, code: CheckReason, out: &mut ComputationBlock) {
        // Keep even a statically false test at its original control position.
        if self.refinements.ranges.eval_pure_bool(&cond) != Some(true) {
            let site = self.builder.push_stmt(out, Statement::Check { cond, code });
            self.check_sites.insert(site, self.source_span);
        }
    }

    // An optional payload must be representable *before* it joins the absent
    // branch. Otherwise a present -1 or 2^32-1 is indistinguishable from None.
    pub(super) fn checked_word(
        &mut self,
        expr: PureExpr,
        dt: DType,
        optional: bool,
        out: &mut ComputationBlock,
    ) -> Result<PureExpr, LiftError> {
        use PureBinaryOp as Op;
        let cond = match dt {
            DType::I32 => predicate(
                Op::Ge,
                expr.clone(),
                PureExpr::Const(ReferenceScalar::I32(0)),
            ),
            DType::U32 if !optional => return Ok(expr),
            DType::U32 => predicate(
                Op::Ne,
                expr.clone(),
                PureExpr::Const(ReferenceScalar::U32(ABSENT_INDEX)),
            ),
            DType::U64 => predicate(
                if optional { Op::Lt } else { Op::Le },
                expr.clone(),
                PureExpr::Const(ReferenceScalar::U64(u64::from(u32::MAX))),
            ),
            _ => return Err(invalid(format!("expected an integer, got {dt:?}"))),
        };
        self.check(
            cond,
            if optional {
                CheckReason::Index
            } else {
                CheckReason::Range
            },
            out,
        );
        Ok(cast_pure_if_needed(expr, dt, DType::U32))
    }

    // The signed storage word is only a tag encoding. Restore its unsigned
    // payload under the dominating Some pattern or successful unwrap.
    pub(super) fn present_payload(
        &mut self,
        id: ValId,
        dt: DType,
        out: &mut ComputationBlock,
    ) -> (ValId, DType) {
        let Some(Refinement::Optional(limit)) = self.refinements.scalars.get(&id).cloned() else {
            return (id, dt);
        };
        let payload = cast_pure_if_needed(PureExpr::Val(id), dt, DType::U32);
        let id = self.emit_let(payload, DType::U32, out);
        self.refinements
            .scalars
            .insert(id, Refinement::Index(limit));
        (id, DType::U32)
    }

    pub(super) fn refine(
        &mut self,
        expected: &Refinement,
        expr: PureExpr,
        dt: DType,
        out: &mut ComputationBlock,
    ) -> Result<PureExpr, LiftError> {
        use PureBinaryOp as Op;
        if let PureExpr::Val(v) = &expr {
            if self
                .refinements
                .scalars
                .get(v)
                .is_some_and(|r| r.implies(expected))
            {
                return Ok(cast_pure_if_needed(expr, dt, expected.storage()));
            }
        }
        if let Refinement::Optional(_) = expected {
            if matches!(
                &expr,
                PureExpr::Const(ReferenceScalar::U32(ABSENT_INDEX) | ReferenceScalar::I32(-1))
            ) {
                return Ok(cast_pure_if_needed(expr, dt, expected.storage()));
            }
        }
        if let Some(end) = self.refinements.index_bound(&expr) {
            if Refinement::Index(end.clone()).implies(expected)
                || Refinement::Optional(end).implies(expected)
            {
                return Ok(cast_pure_if_needed(expr, dt, expected.storage()));
            }
        }
        let limit = match expected {
            Refinement::Index(n) | Refinement::Optional(n) | Refinement::Range(n) => n,
        };
        let bound = super::super::symbolic::lower(
            limit,
            DType::U32,
            &mut SymbolicLift {
                builder: self.builder,
                block: out,
                locals: &self.scalars,
            },
        )
        .map_err(LiftError::UnsupportedNatExpr)?;
        match expected {
            Refinement::Range(_) => {
                if dt != DType::U64 {
                    return Err(invalid("expected a packed range"));
                }
                let [lo, hi] = range::bounds(expr.clone());
                let ordered = predicate(Op::Le, lo, hi.clone());
                self.check(
                    predicate(Op::LogicalAnd, ordered, predicate(Op::Le, hi, bound)),
                    CheckReason::Range,
                    out,
                );
            }
            Refinement::Optional(_) => {
                if !matches!(dt, DType::I32 | DType::U32) {
                    return Err(invalid("expected a tagged index word"));
                }
                let word = cast_pure_if_needed(expr.clone(), dt, DType::U32);
                let absent = predicate(
                    Op::Eq,
                    word.clone(),
                    PureExpr::Const(ReferenceScalar::U32(ABSENT_INDEX)),
                );
                self.check(
                    predicate(Op::LogicalOr, absent, predicate(Op::Lt, word, bound)),
                    CheckReason::Index,
                    out,
                );
            }
            Refinement::Index(_) => {
                let cond = match dt {
                    DType::U64 => predicate(
                        Op::Lt,
                        expr.clone(),
                        cast_pure_if_needed(bound, DType::U32, dt),
                    ),
                    DType::U32 | DType::I32 => {
                        // Negative I32 values become large unsigned numbers,
                        // which can still be < a full-width unsigned bound.
                        let word = cast_pure_if_needed(expr.clone(), dt, DType::U32);
                        let below = predicate(Op::Lt, word, bound);
                        if dt == DType::I32 {
                            let positive = predicate(
                                Op::Ge,
                                expr.clone(),
                                PureExpr::Const(ReferenceScalar::I32(0)),
                            );
                            predicate(Op::LogicalAnd, positive, below)
                        } else {
                            below
                        }
                    }
                    _ => return Err(invalid(format!("expected an integer, got {dt:?}"))),
                };
                self.check(cond, CheckReason::Index, out);
            }
        }
        Ok(cast_pure_if_needed(expr, dt, expected.storage()))
    }

    pub(super) fn loaded_value(
        &mut self,
        tensor: TensorId,
        id: ValId,
        dt: DType,
        out: &mut ComputationBlock,
    ) -> Result<(), LiftError> {
        if let Some(fact) = self.refinements.tensors.get(&tensor).cloned() {
            if self.refinements.unchecked_inputs.contains(&tensor) {
                self.refine(&fact, PureExpr::Val(id), dt, out)?;
            }
            self.refinements.scalars.insert(id, fact);
        }
        Ok(())
    }

    pub(super) fn store_value(
        &mut self,
        tensor: TensorId,
        value: PureExpr,
        from: DType,
        to: DType,
        out: &mut ComputationBlock,
    ) -> Result<PureExpr, LiftError> {
        if let Some(expected) = self.refinements.tensors.get(&tensor).cloned() {
            let checked = self.refine(&expected, value, from, out)?;
            return Ok(cast_pure_if_needed(checked, expected.storage(), to));
        }
        Ok(cast_pure_if_needed(value, from, to))
    }

    pub(super) fn refine_value(
        &mut self,
        ty: &TypeExpr,
        value: &mut RegionValue,
        out: &mut ComputationBlock,
    ) -> Result<(), LiftError> {
        match (ty, value) {
            (TypeExpr::Tuple(fields), RegionValue::Tuple(parts)) => {
                for (field, part) in fields.iter().zip(parts) {
                    self.refine_value(field, part, out)?;
                }
            }
            (_, RegionValue::Scalar(expr, dt)) => {
                if let Some(expected) = self.refinement(ty)? {
                    let checked = self.refine(&expected, expr.clone(), *dt, out)?;
                    *dt = expected.storage();
                    let id = self.emit_let(checked, *dt, out);
                    self.refinements.scalars.insert(id, expected);
                    *expr = PureExpr::Val(id);
                }
            }
            (_, RegionValue::Tensor(id)) => {
                let ty = match ty {
                    TypeExpr::Option(inner) => inner.as_ref(),
                    _ => ty,
                };
                if let TypeExpr::Shaped { elem, .. } | TypeExpr::ViewRef { elem, .. } = ty {
                    if let Some(expected) = self.refinement(elem)? {
                        if !self
                            .refinements
                            .tensors
                            .get(id)
                            .is_some_and(|r| r.implies(&expected))
                        {
                            if matches!(
                                ty,
                                TypeExpr::ViewRef {
                                    modifier: seismic_lang::program::ast::ViewModifier::Mut,
                                    ..
                                }
                            ) {
                                return Err(invalid(
                                    "a mutable view cannot change its backing refinement",
                                ));
                            }
                            *id = self.convert_tensor(*id, expected, out)?;
                        }
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    pub(super) fn certified_tensor(&self, id: TensorId, expected: &Refinement) -> bool {
        !self.refinements.unchecked_inputs.contains(&id)
            && self
                .refinements
                .tensors
                .get(&id)
                .is_some_and(|r| r.implies(expected))
    }

    pub(super) fn convert_tensor(
        &mut self,
        id: TensorId,
        expected: Refinement,
        out: &mut ComputationBlock,
    ) -> Result<TensorId, LiftError> {
        let view = self
            .builder
            .physical_view(id)
            .ok_or_else(|| invalid("expected physical tensor"))?;
        let from = view.decoded_dtype;
        let to = expected.storage();
        if view.repr != registry::dense(from)
            || (from != to && !(matches!(expected, Refinement::Index(_)) && from.is_int()))
        {
            return Err(invalid(format!("cannot convert {from:?} to {expected:?}")));
        }
        let dst = self.alloc_local_scratch(view.extents.clone(), to, out);
        self.refinements.tensors.insert(dst, expected);
        self.copy_tensor(id, dst, from, to, out)?;
        Ok(dst)
    }
}
