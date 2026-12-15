//! Instantiate a helper in a fresh environment. Expressions in the image of
//! a substitution belong to the caller and must never be substituted again.
use super::*;
use crate::expr::Assignment;

type Axis = Option<Box<Expr>>;

fn binary(op: BinaryOp, lhs: Expr, rhs: Expr) -> Expr {
    Expr {
        span: lhs.span,
        kind: ExprKind::Binary {
            op,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
        },
    }
}

fn extent(start: &Expr, end: &Expr) -> Axis {
    Some(Box::new(if matches!(start.kind, ExprKind::IntLit(0, _)) {
        end.clone()
    } else {
        binary(BinaryOp::Sub, end.clone(), start.clone())
    }))
}

pub(super) fn domain_shape(pat: &Pat, domain: &Expr) -> Vec<Axis> {
    fn axis(d: &Expr) -> Axis {
        match &d.kind {
            ExprKind::Range { start, end } => extent(start, end),
            _ => None,
        }
    }
    match (pat, &domain.kind) {
        (Pat::Tuple(ps, _), ExprKind::Tuple(ds)) if ps.len() == ds.len() => {
            ds.iter().map(axis).collect()
        }
        (Pat::Tuple(ps, _), _) => vec![None; ps.len()],
        _ => vec![axis(domain)],
    }
}

pub(super) fn slice_shape(shape: Vec<Axis>, indices: &[IndexArg]) -> Vec<Axis> {
    shape
        .into_iter()
        .zip(indices)
        .filter_map(|(ax, i)| match i {
            IndexArg::Expr(_) => None,
            IndexArg::FullSlice => Some(ax),
            IndexArg::RangeSlice(start, end) => Some(extent(start, end)),
        })
        .collect()
}

pub(super) fn compatible_shape(a: &[Axis], b: &[Axis]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| match (x, y) {
            (Some(x), Some(y)) => !matches!((&x.kind,&y.kind),
            (ExprKind::IntLit(a,_),ExprKind::IntLit(b,_)) if a != b),
            _ => true,
        })
}

#[derive(Clone, Default)]
pub(super) struct Call {
    name: String,
    values: BTreeMap<String, Expr>,
    reprs: BTreeMap<String, Ty>,
    equations: Vec<Expr>,
    skip: Vec<Expr>,
}

impl Call {
    fn replace(&self, e: &mut Expr) {
        match &mut e.kind {
            ExprKind::Ident(n) => {
                if let Some(x) = self.values.get(n) {
                    *e = x.clone();
                }
            }
            ExprKind::Unary { expr, .. } => self.replace(expr),
            ExprKind::Binary { lhs, rhs, .. } => {
                self.replace(lhs);
                self.replace(rhs);
            }
            ExprKind::Call { args, .. } => {
                for a in args {
                    self.replace(a);
                }
            }
            ExprKind::MethodCall {
                receiver,
                method,
                args,
            } => {
                self.replace(receiver);
                if args.is_empty() && matches!(method.as_str(), "is_none" | "is_some") {
                    if let ExprKind::BoolLit(present) = receiver.kind {
                        e.kind = ExprKind::BoolLit(present == (method == "is_some"));
                    }
                }
            }
            _ => {}
        }
    }

    fn apply(&self, t: &mut Ty) {
        match t {
            Ty::Tensor { shape, elem, .. } => {
                for axis in shape.iter_mut().flatten() {
                    self.replace(axis);
                }
                self.apply(elem);
            }
            Ty::Index(Some(bound)) | Ty::Range(Some(bound)) => self.replace(bound),
            Ty::Repr { name, .. } => {
                if let Some(ty) = self.reprs.get(name) {
                    *t = ty.clone();
                }
            }
            Ty::Option(inner) => self.apply(inner),
            Ty::Tuple(fields) => {
                for field in fields {
                    self.apply(field);
                }
            }
            _ => {}
        }
    }

    fn infer(
        &mut self,
        formal: &Ty,
        actual: &Ty,
        dims: &BTreeSet<String>,
        repr_params: &BTreeMap<String, Option<ReprBoundAst>>,
        refined: bool,
    ) {
        let bind = |map: &mut BTreeMap<String, Expr>, a: &Expr, b: &Expr| {
            if let ExprKind::Ident(n) = &a.kind {
                if dims.contains(n) {
                    map.entry(n.clone()).or_insert_with(|| b.clone());
                }
            }
        };
        match (formal, actual) {
            (Ty::Option(f), Ty::Option(a)) => self.infer(f, a, dims, repr_params, refined),
            (Ty::Option(f), a) => self.infer(f, a, dims, repr_params, refined),
            (
                Ty::Tensor { shape, elem, .. },
                Ty::Tensor {
                    shape: axes,
                    elem: a,
                    ..
                },
            ) => {
                if !refined {
                    for (x, y) in shape.iter().zip(axes) {
                        if let (Some(x), Some(y)) = (x, y) {
                            bind(&mut self.values, x, y);
                        }
                    }
                }
                self.infer(elem, a, dims, repr_params, refined);
            }
            (Ty::Index(Some(f)), Ty::Index(Some(a))) | (Ty::Range(Some(f)), Ty::Range(Some(a)))
                if refined =>
            {
                bind(&mut self.values, f, a)
            }
            (Ty::Tuple(fs), Ty::Tuple(as_)) => {
                for (f, a) in fs.iter().zip(as_) {
                    self.infer(f, a, dims, repr_params, refined);
                }
            }
            // Only declared generic `<repr R>` parameters may be inferred as type variables;
            // concrete representations (e.g. `Q4_0`, `AffineK8`) must match verbatim.
            (Ty::Repr { name, .. }, a)
                if repr_params.contains_key(name) && !matches!(a, Ty::Opaque) =>
            {
                self.reprs.entry(name.clone()).or_insert_with(|| a.clone());
            }
            _ => {}
        }
    }

    fn matches(&mut self, formal: &Ty, actual: &Ty, optional: Option<&Expr>) -> bool {
        match (formal, actual) {
            (Ty::Option(f), Ty::Option(a)) => self.matches(f, a, optional),
            (Ty::Option(f), a @ Ty::Tensor { .. }) => self.matches(f, a, None),
            (Ty::Tuple(fs), Ty::Tuple(as_)) => {
                fs.len() == as_.len()
                    && fs
                        .iter()
                        .zip(as_)
                        .all(|(f, a)| self.matches(f, a, optional))
            }
            (
                Ty::Tensor {
                    shape,
                    elem,
                    is_mut,
                },
                Ty::Tensor {
                    shape: axes,
                    elem: a,
                    is_mut: mutable,
                },
            ) => {
                if (*is_mut && !mutable)
                    || shape.len() != axes.len()
                    || !view_elem_compatible(elem, a)
                {
                    return false;
                }
                for (x, y) in shape.iter().zip(axes) {
                    let (Some(x), Some(y)) = (x, y) else { continue };
                    if x.kind == y.kind {
                        continue;
                    }
                    let mut eq = binary(BinaryOp::Eq, *x.clone(), *y.clone());
                    if let Some(arg) = optional {
                        let absent = presence(arg, false);
                        eq = binary(BinaryOp::Or, absent, eq);
                    }
                    self.equations.push(eq);
                }
                true
            }
            _ => types_compatible(formal, actual),
        }
    }
}

pub(super) fn presence(receiver: &Expr, present: bool) -> Expr {
    Expr {
        span: receiver.span,
        kind: ExprKind::MethodCall {
            receiver: Box::new(receiver.clone()),
            method: if present { "is_some" } else { "is_none" }.into(),
            args: vec![],
        },
    }
}

impl FnChecker<'_> {
    pub(super) fn staged_guard(&self, expr: &Expr) -> Option<Expr> {
        match &expr.kind {
            ExprKind::MethodCall {
                receiver,
                method,
                args,
            } if args.is_empty() && matches!(method.as_str(), "is_none" | "is_some") => {
                let ExprKind::Ident(n) = &receiver.kind else {
                    return None;
                };
                if !matches!(self.lookup_var(n), Some(Ty::Option(t)) if matches!(t.as_ref(),Ty::Tensor{..}))
                {
                    return None;
                }
            }
            ExprKind::Unary {
                op: UnaryOp::Not,
                expr,
            } => {
                self.staged_guard(expr)?;
            }
            ExprKind::BoolLit(_) => {}
            _ => return None,
        }
        Some(expr.clone())
    }

    pub(super) fn guard_sites(&mut self, first: usize, guard: Option<&Expr>, then_arm: bool) {
        let Some(guard) = guard else { return };
        for site in &mut self.sites[first..] {
            site.skip.push(if then_arm {
                Expr {
                    span: guard.span,
                    kind: ExprKind::Unary {
                        op: UnaryOp::Not,
                        expr: Box::new(guard.clone()),
                    },
                }
            } else {
                guard.clone()
            });
        }
    }

    pub(super) fn instantiate(
        &mut self,
        f: &FnDecl,
        generics: &[GenericArgAst],
        args: &[Expr],
        actual: &[Ty],
        span: Span,
    ) -> Result<Ty, CheckError> {
        let mut call = Call {
            name: f.name.clone(),
            ..Default::default()
        };
        let mut dims = BTreeSet::new();
        let mut bounds = BTreeMap::new();
        let mut names = BTreeSet::new();
        let mut explicit = generics.iter();
        for p in &f.staged_params {
            let name = match p {
                StagedParamAst::Dim { name, .. } => {
                    dims.insert(name.clone());
                    names.insert(name.clone());
                    if generics.len() != f.staged_params.len() {
                        continue;
                    }
                    name
                }
                StagedParamAst::Const { name, .. } => {
                    names.insert(name.clone());
                    name
                }
                StagedParamAst::Repr { name, bound, .. } => {
                    bounds.insert(name.clone(), bound.clone());
                    name
                }
            };
            match (p, explicit.next()) {
                (_, None | Some(GenericArgAst::Wildcard)) => {}
                (StagedParamAst::Repr { .. }, Some(GenericArgAst::Type(t))) => {
                    call.reprs.insert(name.clone(), self.resolve_type(t, span)?);
                }
                (_, Some(GenericArgAst::Expr(e))) => {
                    call.values.insert(name.clone(), e.clone());
                }
                (_, Some(GenericArgAst::Type(TypeExpr::Named { name: n, .. }))) => {
                    call.values.insert(
                        name.clone(),
                        Expr {
                            kind: ExprKind::Ident(n.clone()),
                            span,
                        },
                    );
                }
                _ => {
                    return Err(CheckError::TypeMismatch {
                        expected: format!("generic parameter {name} of {}", f.name),
                        found: format!("{generics:?}"),
                        span,
                    })
                }
            }
        }
        for dim in &dims {
            if let Some(expr) = call.values.get(dim) {
                validate_dim_expr_idents(expr, &self.dim_names, self.consts)?;
            }
        }
        if explicit.next().is_some() {
            return Err(CheckError::TypeMismatch {
                expected: format!("staged arguments of {}", f.name),
                found: format!("{generics:?}"),
                span,
            });
        }
        let resolve = |t| {
            validate_type_expr(
                t,
                span,
                &names,
                &bounds,
                self.enums,
                self.structs,
                self.reprs,
                self.consts,
                self.self_repr,
                false,
            )
        };
        let formal = f
            .params
            .iter()
            .map(|p| resolve(&p.ty))
            .collect::<Result<Vec<_>, _>>()?;
        let declared_result = match &f.return_spec {
            None => Ty::Unit,
            Some(ReturnSpec::Single { ty, .. }) => resolve(ty)?,
            Some(ReturnSpec::Tuple(fields)) => Ty::Tuple(
                fields
                    .iter()
                    .map(|(_, t)| resolve(t))
                    .collect::<Result<_, _>>()?,
            ),
        };
        // Mandatory views dominate optional evidence. A helper with
        // multiple optional arguments can have a different binder at
        // each specialization. Select the first *present* witness.
        let mut optional = Vec::new();
        for (((p, a), arg), param) in formal.iter().zip(actual).zip(args).zip(&f.params) {
            let present = match (&arg.kind, a) {
                (ExprKind::Ident(n), _) if n == "None" => Some(false),
                (ExprKind::Call { callee, .. }, _) if matches!(&callee.kind,ExprKind::Ident(n) if n=="Some") => {
                    Some(true)
                }
                (_, Ty::Option(_)) => None,
                _ => Some(true),
            };
            let opt = matches!(p, Ty::Option(_));
            let source = if opt {
                present
                    .map(|v| Expr {
                        kind: ExprKind::BoolLit(v),
                        span: arg.span,
                    })
                    .unwrap_or_else(|| arg.clone())
            } else {
                arg.clone()
            };
            call.values.insert(param.name.clone(), source);
            let conditional = (opt
                && present.is_none()
                && matches!(a,Ty::Option(t) if matches!(t.as_ref(),Ty::Tensor{..})))
            .then_some(arg);
            if conditional.is_none() {
                call.infer(p, a, &dims, &bounds, false);
            }
            optional.push(conditional);
        }
        let mut candidates: BTreeMap<String, Vec<(&Expr, Expr)>> = BTreeMap::new();
        for ((p, a), port) in formal.iter().zip(actual).zip(&optional) {
            if let Some(port) = port {
                let mut bindings = Call::default();
                bindings.infer(p, a, &dims, &bounds, false);
                for (dim, axis) in bindings.values {
                    if !call.values.contains_key(&dim) {
                        candidates.entry(dim).or_default().push((port, axis));
                    }
                }
                for (repr, ty) in bindings.reprs {
                    call.reprs.entry(repr).or_insert(ty);
                }
            }
        }
        let mut cases = vec![call];
        for (dim, sources) in candidates {
            if sources
                .iter()
                .all(|(_, axis)| axis.kind == sources[0].1.kind)
            {
                for case in &mut cases {
                    case.values.insert(dim.clone(), sources[0].1.clone());
                }
                continue;
            }
            let mut branches = Vec::new();
            for mut case in cases {
                for (i, (port, axis)) in sources.iter().enumerate() {
                    let mut active = case.clone();
                    active.values.insert(dim.clone(), axis.clone());
                    if i + 1 < sources.len() {
                        active.skip.push(presence(port, false));
                    }
                    branches.push(active);
                    case.skip.push(presence(port, true));
                }
            }
            cases = branches;
        }
        let mut result = None;
        for mut call in cases {
            // Refined scalar bounds bind only remaining free dimensions.
            for (p, a) in formal.iter().zip(actual) {
                call.infer(p, a, &dims, &bounds, true);
            }
            for ((((p, a), arg), param), port) in formal
                .iter()
                .zip(actual)
                .zip(args)
                .zip(&f.params)
                .zip(&optional)
            {
                let mut expected = p.clone();
                call.apply(&mut expected);
                if !call.matches(&expected, a, *port) {
                    return Err(CheckError::TypeMismatch {
                        expected: format!(
                            "{} of {}: {}",
                            param.name,
                            f.name,
                            expected.display_name()
                        ),
                        found: a.display_name(),
                        span: arg.span,
                    });
                }
            }
            let mut ret = declared_result.clone();
            call.apply(&mut ret);
            if result.as_ref().is_some_and(|previous| previous != &ret) {
                return Err(CheckError::InvalidDimExpr {
                    detail: format!("{} requires an explicit result dimension", f.name),
                    span,
                });
            }
            result = Some(ret);
            self.sites.push(call);
        }
        Ok(result.expect("a helper invocation has at least one substitution"))
    }
}

pub(super) struct Sites {
    calls: Vec<Call>,
    dims: BTreeMap<String, NatExpr>,
    params: BTreeMap<String, ParameterId>,
}

impl Sites {
    pub(super) fn new(
        calls: Vec<Call>,
        dims: BTreeMap<String, NatExpr>,
        params: BTreeMap<String, ParameterId>,
    ) -> Self {
        Self {
            calls,
            dims,
            params,
        }
    }
}

// Work bottom-up so a wrapper imports its helper's *complete* contract,
// independent of declaration order. Every residual predicate goes through
// ordinary entry-domain specialization, including dead optional branches.
pub(super) fn compose(
    entries: &mut BTreeMap<String, CheckedKernelEntry>,
    mut sites: BTreeMap<String, Sites>,
) -> Result<(), CheckError> {
    fn visit(
        name: &str,
        entries: &mut BTreeMap<String, CheckedKernelEntry>,
        sites: &mut BTreeMap<String, Sites>,
        active: &mut BTreeSet<String>,
    ) -> Result<(), CheckError> {
        if active.contains(name) {
            return Err(CheckError::InvalidDimExpr {
                detail: format!("recursive helper {name}"),
                span: entries[name].decl.span,
            });
        }
        let Some(site) = sites.remove(name) else {
            return Ok(());
        };
        active.insert(name.to_owned());
        let mut generated = Vec::new();
        for mut call in site.calls {
            visit(&call.name, entries, sites, active)?;
            let first = generated.len();
            generated.append(&mut call.equations);
            let decl = entries
                .get(&call.name)
                .map(|e| &e.decl)
                .unwrap_or_else(|| &standard_operands()[&call.name].decl);
            for pred in &decl.where_predicates {
                let mut pred = pred.clone();
                call.replace(&mut pred);
                generated.push(pred);
            }
            for skip in call.skip {
                for condition in &mut generated[first..] {
                    *condition = binary(BinaryOp::Or, skip.clone(), condition.clone());
                }
            }
        }
        active.remove(name);
        let entry = entries.get_mut(name).unwrap();
        let arena = std::sync::Arc::get_mut(&mut entry.arena).expect("unpublished checked arena");
        for pred in generated {
            let condition = check_condition(
                &pred,
                &site.params,
                &entry.parameters,
                &site.dims,
                arena,
                &mut entry.bind_obligations,
            )?;
            let constant: Condition<()> = condition.specialize(&mut |atom| {
                let known = match atom {
                    WhereAtom::Dimension(p, _) => {
                        arena.eval_bool(p.node(), &Assignment::new()).ok()
                    }
                    WhereAtom::Staged(expr) => match &expr.kind {
                        ExprKind::BoolLit(b) => Some(*b),
                        _ => None,
                    },
                    _ => None,
                };
                Ok::<_, CheckError>(
                    known
                        .map(Condition::Constant)
                        .unwrap_or(Condition::Atom(())),
                )
            })?;
            match constant {
                Condition::Constant(true) => continue,
                Condition::Constant(false) => {
                    return Err(CheckError::InvalidDimExpr {
                        detail: format!("unsatisfied helper contract in {name}"),
                        span: pred.span,
                    })
                }
                _ => {}
            }
            let span = pred.span;
            entry.decl.where_predicates.push(pred);
            entry.conditions.push((condition, span));
        }
        Ok(())
    }
    let mut active = BTreeSet::new();
    while let Some(name) = sites.keys().next().cloned() {
        visit(&name, entries, &mut sites, &mut active)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::precision::PrecisionContract;
    use crate::program::{monomorphize_entry, parse_module};

    fn check(src: &str) -> Result<CheckedProgram, CheckError> {
        check_module(src, &parse_module(src).unwrap())
    }

    // Evaluate the surface equations by enumerating every possible value
    // for the existential K, independently of binder order and inference.
    fn reference(a: u32, b: u32, p: Option<u32>) -> bool {
        (0..=64).any(|k| k == a && k == b && p.is_none_or(|p| p == k && k % 32 == 0))
    }

    #[test]
    fn exhaustive_helper_domains_match_source() {
        const HELPER:&str = "fn inner<dim K>(x:&[K] f32, y:&[K] f32, extra:Option<&[K] f32>) where extra.is_none() || K % 32 == 0 {}";
        let checked = check(&format!("
            fn outer<dim A, dim B, dim P>(x:&[A] f32,y:&[B] f32,p:Option<&[P] f32>) {{ wrapper(x,y,p); }}
            fn wrapper<dim Q, dim R, dim S>(a:&[Q] f32,b:&[R] f32,c:Option<&[S] f32>) {{inner(a,b,c);}}
            {HELPER}")).unwrap();
        let dims = [0, 1, 32, 33, 64];
        let mut accepted = 0;
        for a in dims {
            for b in dims {
                for p in dims.into_iter().map(Some).chain([None]) {
                    let expected = reference(a, b, p);
                    let mut bindings = StagedBindings::default();
                    bindings
                        .known_dims
                        .extend([("A".into(), a), ("B".into(), b)]);
                    if let Some(n) = p {
                        bindings.known_dims.insert("P".into(), n);
                    }
                    bindings.optional_ports.insert("p".into(), p.is_some());
                    let result =
                        monomorphize_entry(&checked, "outer", bindings, PrecisionContract::Exact);
                    assert_eq!(
                        result.is_ok(),
                        expected,
                        "{a},{b},{p:?}: {:?}",
                        result.err()
                    );
                    let (decl, arg) = match p {
                        Some(n) => (format!(",z:&[{n}] f32"), "z"),
                        None => (String::new(), "None"),
                    };
                    let src=format!("{HELPER} fn outer(x:&[{a}] f32,y:&[{b}] f32{decl}) {{ inner(x,y,{arg}); }}");
                    assert_eq!(check(&src).is_ok(), expected, "{src}");
                    accepted += usize::from(expected);
                }
            }
        }
        assert_eq!(accepted, 8);
    }

    #[test]
    fn inactive_optional_branch_does_not_constrain_the_caller() {
        let src = "fn same<dim K>(x:&[K] f32,y:&[K] f32) {}
            fn outer<dim A,dim B>(x:&[A] f32,y:Option<&[B] f32>) {
                if let Some(z) = y { same(x,z); }
            }";
        let checked = check(src).unwrap();
        for present in [false, true] {
            let mut bindings = StagedBindings::default();
            bindings
                .known_dims
                .extend([("A".into(), 33), ("B".into(), 64)]);
            bindings.optional_ports.insert("y".into(), present);
            let ok =
                monomorphize_entry(&checked, "outer", bindings, PrecisionContract::Exact).is_ok();
            assert_eq!(ok, !present);
        }
    }

    #[test]
    fn first_present_optional_binds_the_shared_axis() {
        let checked = check(
            "fn inner<dim K>(p:Option<&[K] f32>,q:Option<&[K] f32>) where q.is_none() || K%32==0 {}
            fn outer<dim A,dim B>(x:Option<&[A] f32>,y:Option<&[B] f32>) { inner(x,y); }",
        )
        .unwrap();
        for a in [None, Some(32), Some(33)] {
            for b in [None, Some(32), Some(33)] {
                let mut bindings = StagedBindings::default();
                for (dim, port, val) in [("A", "x", a), ("B", "y", b)] {
                    bindings.optional_ports.insert(port.into(), val.is_some());
                    if let Some(n) = val {
                        bindings.known_dims.insert(dim.into(), n);
                    }
                }
                let expected = b.is_none_or(|n| n % 32 == 0 && a.is_none_or(|m| n == m));
                let result =
                    monomorphize_entry(&checked, "outer", bindings, PrecisionContract::Exact);
                assert_eq!(result.is_ok(), expected, "{a:?}, {b:?}: {:?}", result.err());
            }
        }
    }

    #[test]
    fn independent_instantiations_preserve_views_and_refined_returns() {
        let helper = "fn identity<dim K>(x:&[K] f32) -> [K] f32 { par for i in 0..K { x[i] } }";
        for (body, ok) in [
            (
                "let a:[0] f32 = identity(x); let b:[32] f32 = identity(y);",
                true,
            ),
            ("let a:[32] f32 = identity(x);", false),
            ("let b = identity<33>(y);", false),
            ("let b = identity<true>(y);", false),
            ("let b = identity(None);", false),
            ("let b = identity(3u32);", false),
        ] {
            let src = format!("{helper} fn outer(x:&[0] f32,y:&[32] f32) {{ {body} }}");
            assert_eq!(check(&src).is_ok(), ok, "{src}");
        }
        for (ret, ok) in [("Option<Index<M>>", true), ("f32", false)] {
            let src = format!(
                "fn pick<dim K>(x:&[K] f32) -> Option<Index<K>> {{None}}
                fn outer<dim M>(x:&[M] f32) -> {ret} {{ pick(x) }}"
            );
            assert_eq!(check(&src).is_ok(), ok, "{src}");
        }
    }
}
