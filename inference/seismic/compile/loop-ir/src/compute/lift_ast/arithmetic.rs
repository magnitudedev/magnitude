//! Partial integer operators remain observable when their result is unused.
//! Check operands in their activation scope, before constructing the use.
use super::*;
use refinement::predicate;
use PureBinaryOp as Op;

impl AstLifter<'_> {
    // Only conversions preserving every positive source value qualify.
    // A positive u64 can narrow to zero.
    fn divisor_id(value: &PureExpr) -> Option<ValId> {
        let value = match value {
            PureExpr::Cast {
                arg, from: DType::I32, to: DType::U32 | DType::U64,
            } => arg.as_ref(),
            value => value,
        };
        match value {
            PureExpr::Val(id) => Some(*id),
            _ => None,
        }
    }

    // N % D == 0 implies a positive N/D only where N itself is positive.
    // Match both dimensions and require the equality on every entry path.
    fn positive_exact_quotient(&self, lhs: &PureExpr, rhs: &PureExpr) -> bool {
        use crate::compute::lift::lower_nat_expr;
        use seismic_lang::expr::{AnyExpr, CmpOp, NodeView};

        let (Some(n), Some(d)) = (Self::divisor_id(lhs), Self::divisor_id(rhs)) else {
            return false;
        };
        if !self.refinements.is_dimension(n)
            || !self.refinements.is_dimension(d)
            || !self.positive_divisor(lhs, lhs)
        {
            return false;
        }
        let arena = &self.entry.arena;
        self.entry.domain.requires_any(|predicate| {
            let NodeView::Cmp {
                op: CmpOp::Eq, lhs: AnyExpr::Nat(rem), rhs,
            } = arena.view(predicate.node().into()) else {
                return false;
            };
            let NodeView::Binary {
                op: seismic_lang::expr::BinaryOp::Rem,
                lhs: AnyExpr::Nat(dividend),
                rhs: AnyExpr::Nat(divisor),
            } = arena.view(rem.into()) else {
                return false;
            };
            matches!(arena.view(rhs), NodeView::NatConst(0))
                && lower_nat_expr(dividend, arena, self.symbols).is_ok_and(|v| v == SymExpr::Param(n))
                && lower_nat_expr(divisor, arena, self.symbols).is_ok_and(|v| v == SymExpr::Param(d))
        })
    }

    fn positive_divisor(&self, lhs: &PureExpr, rhs: &PureExpr) -> bool {
        use crate::compute::lift::lower_nat_expr;
        use seismic_lang::expr::{AnyExpr, CmpOp, NodeView};

        let Some(ref id) = Self::divisor_id(rhs) else {
            return false;
        };
        if self.refinements.positive(*id) {
            return true;
        }
        if !self.refinements.is_dimension(*id) {
            return false;
        }
        // A reached iteration of 0..(M*K) proves each dimension
        // factor nonzero, including inside a scatter reduction.
        fn factor(end: &SymExpr, id: ValId) -> bool {
            match end {
                SymExpr::Param(v) => *v == id,
                SymExpr::Mul(a, b) => factor(a, id) || factor(b, id),
                _ => false,
            }
        }
        if self.enclosing_par_axes.iter().any(|(axis, _)| {
            self.refinements
                .zero_based_end(*axis)
                .is_some_and(|end| factor(end, *id))
        }) {
            return true;
        }
        // A reached payload of Index<B*T> witnesses B*T > 0. Casts
        // on the dividend cannot erase that witness. The optional word
        // itself proves nothing, since absence is valid for a zero bound.
        let mut source = lhs;
        while let PureExpr::Cast { arg, .. } = source {
            source = arg;
        }
        if let PureExpr::Val(value) = source {
            if let Some(Refinement::Index(end)) = self.refinements.scalars.get(value) {
                if factor(end, *id) {
                    return true;
                }
            }
        }
        let arena = &self.entry.arena;
        self.entry.domain.requires_any(|predicate| {
            let NodeView::Cmp {
                op,
                lhs: AnyExpr::Nat(lhs),
                rhs,
            } = arena.view(predicate.node().into())
            else {
                return false;
            };
            // A required natural division or remainder must have evaluated
            // successfully at entry. A skipped disjunct proves nothing.
            if let NodeView::Binary {
                op: seismic_lang::expr::BinaryOp::Rem | seismic_lang::expr::BinaryOp::Div
                    | seismic_lang::expr::BinaryOp::CeilDiv,
                rhs: AnyExpr::Nat(divisor),
                ..
            } = arena.view(lhs.into()) {
                if lower_nat_expr(divisor, arena, self.symbols).is_ok_and(|d| d == SymExpr::Param(*id)) {
                    return true;
                }
            }
            let AnyExpr::Nat(rhs) = rhs else { return false };
            let (Ok(left), Ok(right)) = (
                lower_nat_expr(lhs, arena, self.symbols),
                lower_nat_expr(rhs, arena, self.symbols),
            ) else {
                return false;
            };
            // A reached iteration proves its zero-based extent positive.
            // requires_any checks *every* disjunct, so e.g. D == 1 || D == N
            // establishes D > 0 inside 0..N, but not outside that loop.
            let reached = |term: &SymExpr| self.enclosing_par_axes.iter().any(|(axis, _)| {
                self.refinements.zero_based_end(*axis) == Some(term)
            });
            let positive = |term: &SymExpr| reached(term)
                || matches!(term, SymExpr::Const(n) if *n > 0)
                || matches!(term, SymExpr::Param(v) if self.refinements.positive(*v));
            let divisor = SymExpr::Param(*id);
            let zero = SymExpr::Const(0);
            match op {
                CmpOp::Gt => left == divisor,
                CmpOp::Lt => right == divisor,
                CmpOp::Ge => left == divisor && positive(&right),
                CmpOp::Le => right == divisor && positive(&left),
                CmpOp::Ne => (left == divisor && right == zero)
                    || (right == divisor && left == zero),
                CmpOp::Eq => (left == divisor && positive(&right))
                    || (right == divisor && positive(&left))
                    // Equality with zero cannot hold on this path.
                    || (right == zero && reached(&left))
                    || (left == zero && reached(&right)),
            }
        })
    }

    pub(super) fn div_rem(
        &mut self,
        lhs: PureExpr,
        rhs: PureExpr,
        dtype: DType,
        is_rem: bool,
        out: &mut ComputationBlock,
    ) -> PureExpr {
        if dtype.is_int() && !self.positive_divisor(&lhs, &rhs) {
            let zero = PureExpr::Const(seismic_lang::reference_math::integer_literal(dtype, 0));
            self.check(
                predicate(Op::Ne, rhs.clone(), zero),
                CheckReason::DivisionByZero,
                out,
            );
            if dtype == DType::I32 {
                let not_min = predicate(
                    Op::Ne,
                    lhs.clone(),
                    PureExpr::Const(ReferenceScalar::I32(i32::MIN)),
                );
                let not_neg_one = predicate(
                    Op::Ne,
                    rhs.clone(),
                    PureExpr::Const(ReferenceScalar::I32(-1)),
                );
                self.check(
                    predicate(Op::LogicalOr, not_min, not_neg_one),
                    CheckReason::SignedOverflow,
                    out,
                );
            }
        }
        let dst = self.builder.fresh_val();
        self.refinements
            .ranges
            .record_div_rem(dst, &lhs, &rhs, dtype, is_rem);
        if dtype.is_int() && !is_rem && self.positive_exact_quotient(&lhs, &rhs) {
            self.refinements.record_positive(dst);
        }
        self.builder.push_stmt(
            out,
            Statement::DivRem {
                dst,
                lhs,
                rhs,
                dtype,
                is_rem,
            },
        );
        PureExpr::Val(dst)
    }

    pub(super) fn check_shift(
        &mut self,
        dtype: DType,
        rhs: &PureExpr,
        count_type: DType,
        out: &mut ComputationBlock,
    ) {
        // Compare before narrowing. Negative counts become large unsigned
        // words, so a single unsigned bound suffices.
        let word = if count_type == DType::U64 {
            DType::U64
        } else {
            DType::U32
        };
        let width =
            seismic_lang::reference_math::integer_literal(word, i128::from(dtype.bytes() * 8));
        let count = cast_pure_if_needed(rhs.clone(), count_type, word);
        self.check(
            predicate(Op::Lt, count, PureExpr::Const(width)),
            CheckReason::ShiftCount,
            out,
        );
    }

    pub(super) fn ceil_div(
        &mut self,
        n: PureExpr,
        d: PureExpr,
        align: bool,
        out: &mut ComputationBlock,
    ) -> PureExpr {
        let binary = |op, lhs, rhs| PureExpr::Binary {
            op,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
            dtype: DType::U32,
        };
        let zero = PureExpr::Const(ReferenceScalar::U32(0));
        let one = PureExpr::Const(ReferenceScalar::U32(1));
        // n+d-1 may wrap even when the result fits. For n=0, the wrapping
        // subtraction is total and the divisor still needs its normal check.
        let numerator = binary(Op::Sub, n.clone(), one.clone());
        let q = self.div_rem(numerator, d.clone(), DType::U32, false, out);
        let ceil = PureExpr::Select {
            cond: Box::new(predicate(Op::Eq, n, zero.clone())),
            then_val: Box::new(zero),
            else_val: Box::new(binary(Op::Add, q, one)),
            dtype: DType::U32,
        };
        if align {
            binary(Op::Mul, ceil, d)
        } else {
            ceil
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::lift_monomorphized_entry;
    use seismic_lang::expr::{Assignment, SymbolValue};
    use seismic_lang::precision::PrecisionContract;
    use seismic_lang::program::{check_module, monomorphize_entry, parse_module, StagedBindings};

    #[test]
    fn checked_shift_retains_only_unproven_helper_calls() {
        let source = r#"
            exact fn shift(x: u32, n: u32) -> u32 { x >> n }
            fn safe(x: u32) -> u32 {
                let n = 16u32;
                shift(x, n) + shift(x, 31u32)
            }
            fn mixed(x: u32, n: u32) -> u32 { shift(x, 0u32) + shift(x, n) }
            fn invalid(x: u32) -> u32 { shift(x, 32u32) }
        "#;
        let module = parse_module(source).unwrap();
        let checked = check_module(source, &module).unwrap();
        for (name, expected) in [("safe", 0), ("mixed", 1), ("invalid", 1)] {
            let mono = monomorphize_entry(
                &checked,
                name,
                StagedBindings::default(),
                PrecisionContract::Exact,
            )
            .unwrap();
            let lifted = lift_monomorphized_entry(&mono).unwrap();
            assert_eq!(lifted.check_sites.len(), expected, "{name}");
        }
    }

    #[test]
    fn checked_shift_requires_a_nonnegative_bounded_remainder() {
        for (count, checks) in [("i % 32", 0), ("i % 33", 1), ("signed % 32", 1)] {
            let source = format!(
                "fn sample<dim V>(signed: i32, bits: u32, out: &mut [V] u32) {{
                    par for i in 0..V {{ out[i] = bits >> ({count}); }}
                }}"
            );
            let module = parse_module(&source).unwrap();
            let checked = check_module(&source, &module).unwrap();
            let mono = monomorphize_entry(
                &checked,
                "sample",
                StagedBindings::default(),
                PrecisionContract::Exact,
            )
            .unwrap();
            let lifted = lift_monomorphized_entry(&mono).unwrap();
            assert_eq!(lifted.check_sites.len(), checks, "{count}");
        }
    }

    #[test]
    fn checked_divisor_requires_dominating_guard() {
        let source = r#"
            fn runs(width: u32, block: u32) -> u32 {
                if block > 0u32 && width > 0u32 {
                    1u32 + (width - 1u32) / block
                } else { 0u32 }
            }
            fn wrong_arm(block: u32) -> u32 {
                if 0u32 < block { 1u32 % block } else { 1u32 / block }
            }
            fn either(width: u32, block: u32) -> u32 {
                if block > 0u32 || width > 0u32 { width / block } else { 0u32 }
            }
            fn narrowed(block: u64) -> u32 {
                if block > 0u64 { 1u32 / u32(block) } else { 0u32 }
            }
            fn post(block: u32) -> u32 {
                let x = if block > 0u32 { 1u32 / block } else { 0u32 };
                x % block
            }
        "#;
        let module = parse_module(source).unwrap();
        let checked = check_module(source, &module).unwrap();
        for (name, expected) in [
            ("runs", 0), ("wrong_arm", 1), ("either", 1), ("narrowed", 1), ("post", 1),
        ] {
            let mono = monomorphize_entry(
                &checked, name, StagedBindings::default(), PrecisionContract::Exact,
            ).unwrap();
            let lifted = lift_monomorphized_entry(&mono).unwrap();
            assert_eq!(lifted.check_sites.len(), expected, "{name}");
        }
    }

    #[test]
    fn checked_divisor_requires_a_present_product_index() {
        for (bound, absent, checks) in [
            ("B * T", "0u32", 0),
            ("B * T", "1u32 / u32(T)", 1),
            ("B + T", "0u32", 3),
        ] {
            let source = format!(
                "fn sample<dim B, dim T>(x: &[1] Option<Index<{bound}>>) -> u32 {{
                    if let Some(pos) = x[0] {{
                        u32(pos) / u32(T) + pos / T + pos % T
                    }} else {{ {absent} }}
                }}"
            );
            let module = parse_module(&source).unwrap();
            let checked = check_module(&source, &module).unwrap();
            let mono = monomorphize_entry(
                &checked,
                "sample",
                StagedBindings::default(),
                PrecisionContract::Exact,
            )
            .unwrap();
            let lifted = lift_monomorphized_entry(&mono).unwrap();
            assert_eq!(lifted.check_sites.len(), checks, "{source}");
        }
    }

    #[test]
    fn checked_divisor_requires_exact_positive_quotient() {
        let source = r#"
            fn active<dim M, dim N, dim D>(x: Option<&[D] f32>, out: &mut [M, N] u32)
            where x.is_none() || N % D == 0 {
                par for (row, i) in (0..M, 0..N) {
                    if let Some(data) = x { out[row, i] = u32(i / (N / D)); }
                }
            }
            fn empty<dim N, dim D>(x: &[D] f32, y: &[N] f32) -> u32
            where N % D == 0 { 1u32 / (N / D) }
            fn unrelated<dim M, dim N, dim D>(x: &[D] f32, out: &mut [M, N] u32)
            where M % D == 0 {
                par for (row, i) in (0..M, 0..N) { out[row, i] = u32(i / (N / D)); }
            }
            fn skipped<dim N, dim D>(x: &[D] f32, out: &mut [N] u32)
            where D > 0, N == 1 || N % D == 0 {
                par for i in 0..N { out[i] = u32(i / (N / D)); }
            }
            fn remainder<dim N, dim D>(x: &[D] f32, out: &mut [N] u32)
            where N % D == 0 {
                par for i in 0..N { out[i] = u32(i / (N % D)); }
            }
        "#;
        let module = parse_module(source).unwrap();
        let checked = check_module(source, &module).unwrap();
        for name in ["active", "empty", "unrelated", "skipped", "remainder"] {
            let mut bindings = StagedBindings::default();
            if name == "active" {
                bindings.optional_ports.insert("x".into(), true);
            }
            let mono = monomorphize_entry(&checked, name, bindings, PrecisionContract::Exact).unwrap();
            let lifted = lift_monomorphized_entry(&mono).unwrap();
            assert_eq!(lifted.check_sites.is_empty(), name == "active", "{name}");
        }
    }

    #[test]
    fn checked_divisor_requires_active_binding_proof() {
        let source = r#"
            fn sample<dim M, dim U>(gate: Option<&[U] i32>, out: &mut [M] i32)
            where gate.is_none() || M == 0 || U > 0 {
                par for c in 0..M {
                    if let Some(gt) = gate { out[c] = gt[c % U]; }
                }
            }
            fn scalar<dim M, dim U>(x: &[M] i32, y: &[U] i32) -> u32
            where M == 0 || U > 0 { 1u32 % U }
            fn required<dim M, dim U>(x: &[M] i32, y: &[U] i32) -> u32
            where M % U == 0 { 1u32 % U }
            fn skipped<dim M, dim U>(x: &[M] i32, y: &[U] i32) -> u32
            where M == 0 || M % U == 0 { 1u32 % U }
            fn broadcast<dim M, dim U>(x: &[U] i32, out: &mut [M] i32)
            where U == 1 || U == M {
                par for c in 0..M { out[c] = x[c % U]; }
            }
            fn inactive<dim M, dim U>(x: &[M] i32, y: &[U] i32) -> u32
            where U == 1 || U == M { 1u32 % U }
            fn narrow(d: u64) -> u32 where d > 0 { 1u32 % u32(d) }
        "#;
        let module = parse_module(source).unwrap();
        let checked = check_module(source, &module).unwrap();
        let entry = |name, bindings| {
            monomorphize_entry(&checked, name, bindings, PrecisionContract::Exact).unwrap()
        };
        for present in [true, false] {
            let mut bindings = StagedBindings::default();
            bindings.optional_ports.insert("gate".into(), present);
            let mono = entry("sample", bindings);
            let lifted = lift_monomorphized_entry(&mono).unwrap();
            assert!(lifted.check_sites.is_empty());
            for (m, u) in [(1u64, 0u64), (0, 0), (1, 1)] {
                let mut values = Assignment::new();
                for dim in &mono.entry.schema.dimensions {
                    let value = if dim.name == "M" { m } else { u };
                    values.bind(dim.symbol, SymbolValue::Nat(value.into()));
                }
                assert_eq!(
                    mono.entry
                        .domain
                        .evaluate(&mono.entry.arena, &values)
                        .unwrap(),
                    !present || m == 0 || u > 0
                );
            }
        }
        // Without a matching loop the zero arm may hold. A positive scalar
        // wider than the operator can also truncate to zero.
        let required = lift_monomorphized_entry(&entry("required", StagedBindings::default())).unwrap();
        assert!(required.check_sites.is_empty());
        let broadcast = lift_monomorphized_entry(&entry("broadcast", StagedBindings::default())).unwrap();
        assert!(broadcast.check_sites.is_empty());
        for name in ["scalar", "narrow", "skipped", "inactive"] {
            let lifted = lift_monomorphized_entry(&entry(name, StagedBindings::default())).unwrap();
            assert!(!lifted.check_sites.is_empty(), "{name}");
        }
    }
}
