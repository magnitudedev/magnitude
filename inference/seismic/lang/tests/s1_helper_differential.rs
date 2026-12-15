//! S1 Differential Verification:
//! Independent source-level reference interpreter compared against Seismic's
//! checker (`check_module`) + monomorphizer (`monomorphize_entry`) across:
//! - mixed-width scalar/view types (`bool`, `f16`, `bf16`, `i32`, `u32`, `u64`, `f32`,
//!   plus checking clean rejection of non-scalar integer widths `u8`/`u16`/`i64`),
//! - zero-length views (`N = 0`),
//! - 3-level nested helpers (`entry -> mid1 -> mid2 -> leaf`),
//! - shadowed caller/callee dimension names (`N`/`M` swapped across levels),
//! - inactive/active optional views (`p.is_none() || K % 32 == 0` with `K = 33`),
//! - refined `Index<D>`, `Range<D>`, and `Option<Index<D>>` helper returns.

use std::collections::BTreeMap;

use seismic_lang::precision::PrecisionContract;
use seismic_lang::program::ast::{
    BinaryOp, Block, Expr, ExprKind, FnDecl, IndexArg, Item, MatchArm, ModuleAst, ParamAst, Pat,
    ReturnSpec, StagedParamAst, Stmt, TypeExpr, UnaryOp,
};
use seismic_lang::program::{
    check_module, monomorphize_entry, parse_module, CheckError, MonomorphError, StagedBindings,
};
use seismic_lang::types::DType;

/// Runtime value in the independent source-level reference interpreter.
#[derive(Clone, Debug, PartialEq)]
enum RefVal {
    Unit,
    Bool(bool),
    U32(u32),
    U64(u64),
    I32(i32),
    F32(f32),
    /// Refined `Index<bound>` value.
    Index(u64, u64),
    /// Refined `Range<bound>` half-open `[start, end)`.
    Range(u64, u64),
    Option(Option<Box<RefVal>>),
    Tuple(Vec<RefVal>),
    /// Handle into the heap of mutable/immutable view buffers + shape.
    View {
        buf_id: usize,
        shape: Vec<usize>,
        elem: DType,
    },
}

impl RefVal {
    fn as_u64(&self) -> u64 {
        match *self {
            Self::U32(v) => u64::from(v),
            Self::U64(v) => v,
            Self::I32(v) => v as u64,
            Self::Index(v, _) => v,
            _ => panic!("expected integer-like value, got {self:?}"),
        }
    }

    fn as_i128(&self) -> i128 {
        match *self {
            Self::U32(v) => i128::from(v),
            Self::U64(v) => i128::from(v),
            Self::I32(v) => i128::from(v),
            Self::Index(v, _) => i128::from(v),
            _ => panic!("expected integer-like value, got {self:?}"),
        }
    }

    fn as_bool(&self) -> bool {
        match *self {
            Self::Bool(b) => b,
            _ => panic!("expected bool, got {self:?}"),
        }
    }

    fn as_f32(&self) -> f32 {
        match *self {
            Self::F32(v) => v,
            _ => panic!("expected f32, got {self:?}"),
        }
    }

    fn cast_to(&self, dt: DType) -> RefVal {
        match dt {
            DType::Bool => RefVal::Bool(match *self {
                Self::Bool(b) => b,
                _ => self.as_u64() != 0,
            }),
            DType::U32 => RefVal::U32(self.as_u64() as u32),
            DType::U64 => RefVal::U64(self.as_u64()),
            DType::I32 => RefVal::I32(self.as_u64() as i32),
            DType::F32 | DType::F16 | DType::BF16 => RefVal::F32(match *self {
                Self::F32(v) => v,
                Self::I32(v) => v as f32,
                Self::U32(v) => v as f32,
                Self::U64(v) => v as f32,
                Self::Index(v, _) => v as f32,
                _ => panic!("cannot cast {self:?} to float"),
            }),
        }
    }

    fn dtype(&self) -> Option<DType> {
        match self {
            Self::Bool(_) => Some(DType::Bool),
            Self::U32(_) | Self::Index(_, _) => Some(DType::U32),
            Self::U64(_) => Some(DType::U64),
            Self::I32(_) => Some(DType::I32),
            Self::F32(_) => Some(DType::F32),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
enum EvalErr {
    WhereUnsatisfied(String),
    DimMismatch(String),
    BoundsViolation(String),
}

enum ControlFlow {
    Value(RefVal),
    Return(RefVal),
}

struct Heap {
    buffers: Vec<Vec<RefVal>>,
}

impl Heap {
    fn new() -> Self {
        Self {
            buffers: Vec::new(),
        }
    }

    fn alloc(&mut self, data: Vec<RefVal>, shape: Vec<usize>, elem: DType) -> RefVal {
        let total: usize = shape.iter().product();
        assert_eq!(data.len(), total, "buffer length must match shape product");
        let buf_id = self.buffers.len();
        self.buffers.push(data);
        RefVal::View {
            buf_id,
            shape,
            elem,
        }
    }
}

struct RefInterp {
    fns: BTreeMap<String, FnDecl>,
    heap: Heap,
}

impl RefInterp {
    fn from_module(module: &ModuleAst, heap: Heap) -> Self {
        let mut fns = BTreeMap::new();
        for item in &module.items {
            if let Item::Fn(f) = item {
                fns.insert(f.name.clone(), f.clone());
            }
        }
        Self { fns, heap }
    }

    fn from_fn_decls(fns: BTreeMap<String, FnDecl>, heap: Heap) -> Self {
        Self { fns, heap }
    }

    fn call(
        &mut self,
        name: &str,
        args: Vec<RefVal>,
        explicit_dims: &BTreeMap<String, u64>,
    ) -> Result<RefVal, EvalErr> {
        let decl = self
            .fns
            .get(name)
            .unwrap_or_else(|| panic!("unknown fn `{name}`"))
            .clone();
        self.exec_fn_with_body(&decl, &decl.body, args, explicit_dims)
    }

    fn exec_fn_with_body(
        &mut self,
        decl: &FnDecl,
        body: &Block,
        args: Vec<RefVal>,
        explicit_dims: &BTreeMap<String, u64>,
    ) -> Result<RefVal, EvalErr> {
        assert_eq!(
            decl.params.len(),
            args.len(),
            "arity mismatch calling `{}`",
            decl.name
        );

        // Fresh lexical frame — callee dim names strictly shadow caller dim names.
        let mut dims: BTreeMap<String, u64> = BTreeMap::new();
        for sp in &decl.staged_params {
            if let StagedParamAst::Dim { name, .. } = sp {
                if let Some(&v) = explicit_dims.get(name) {
                    dims.insert(name.clone(), v);
                }
            }
        }

        // Bind dimensions from concrete view arguments (respecting Option presence).
        let mut env: BTreeMap<String, RefVal> = BTreeMap::new();
        for (param, arg) in decl.params.iter().zip(args) {
            self.bind_param_dims(param, &arg, &mut dims)?;
            env.insert(param.name.clone(), arg);
        }

        let mut scopes = vec![env];

        // Validate `where` predicates in source order with short-circuiting.
        for pred in &decl.where_predicates {
            let v = self.eval_expr(pred, &mut scopes, &dims)?;
            if !v.as_bool() {
                return Err(EvalErr::WhereUnsatisfied(format!(
                    "where predicate failed in `{}`",
                    decl.name
                )));
            }
        }

        let ret = match self.eval_block(body, &mut scopes, &dims)? {
            ControlFlow::Value(v) | ControlFlow::Return(v) => v,
        };

        // Check refined return types (`Index<D>`, `Range<D>`, `Option<Index<D>>`, etc.).
        if let Some(ReturnSpec::Single { ty, .. }) = &decl.return_spec {
            let checked_ret = self.validate_return_type(ret, ty, &mut scopes, &dims)?;
            return Ok(checked_ret);
        }
        Ok(ret)
    }

    fn bind_param_dims(
        &self,
        param: &ParamAst,
        arg: &RefVal,
        dims: &mut BTreeMap<String, u64>,
    ) -> Result<(), EvalErr> {
        match (&param.ty, arg) {
            (TypeExpr::ViewRef { shape, .. }, RefVal::View { shape: actual, .. }) => {
                if shape.len() != actual.len() {
                    return Err(EvalErr::DimMismatch(format!(
                        "rank mismatch for `{}`",
                        param.name
                    )));
                }
                for (expr, &len) in shape.iter().zip(actual) {
                    if let ExprKind::Ident(dim_name) = &expr.kind {
                        if let Some(&prev) = dims.get(dim_name) {
                            if prev != len as u64 {
                                return Err(EvalErr::DimMismatch(format!(
                                    "dim `{dim_name}` conflict: {prev} vs {len}"
                                )));
                            }
                        } else {
                            dims.insert(dim_name.clone(), len as u64);
                        }
                    }
                }
            }
            (TypeExpr::Option(inner), RefVal::Option(Some(inner_val))) => {
                let synth = ParamAst {
                    modifier: param.modifier,
                    name: param.name.clone(),
                    ty: (**inner).clone(),
                    span: param.span,
                };
                self.bind_param_dims(&synth, inner_val, dims)?;
            }
            (TypeExpr::Option(_), RefVal::Option(None)) => {
                // Absent optional view does NOT constrain dimensions.
            }
            _ => {}
        }
        Ok(())
    }

    fn validate_return_type(
        &mut self,
        val: RefVal,
        ty: &TypeExpr,
        scopes: &mut Vec<BTreeMap<String, RefVal>>,
        dims: &BTreeMap<String, u64>,
    ) -> Result<RefVal, EvalErr> {
        match (ty, val) {
            (TypeExpr::Index { bound }, v) => {
                let limit = self.eval_expr(bound, scopes, dims)?.as_u64();
                let idx = v.as_u64();
                if idx >= limit {
                    return Err(EvalErr::BoundsViolation(format!(
                        "Index<{limit}> out of bounds: {idx}"
                    )));
                }
                Ok(RefVal::Index(idx, limit))
            }
            (TypeExpr::Range { bound }, RefVal::Range(lo, hi)) => {
                let limit = self.eval_expr(bound, scopes, dims)?.as_u64();
                if lo > hi || hi > limit {
                    return Err(EvalErr::BoundsViolation(format!(
                        "Range<{limit}> out of bounds: {lo}..{hi}"
                    )));
                }
                Ok(RefVal::Range(lo, hi))
            }
            (TypeExpr::Option(inner), RefVal::Option(Some(v))) => {
                let checked = self.validate_return_type(*v, inner, scopes, dims)?;
                Ok(RefVal::Option(Some(Box::new(checked))))
            }
            (TypeExpr::Option(_), RefVal::Option(None)) => Ok(RefVal::Option(None)),
            (_, v) => Ok(v),
        }
    }

    fn lookup(
        &self,
        name: &str,
        scopes: &[BTreeMap<String, RefVal>],
        dims: &BTreeMap<String, u64>,
    ) -> RefVal {
        for scope in scopes.iter().rev() {
            if let Some(v) = scope.get(name) {
                return v.clone();
            }
        }
        if let Some(&d) = dims.get(name) {
            return RefVal::U32(u32::try_from(d).expect("dim fits u32"));
        }
        panic!("unbound identifier `{name}`")
    }

    fn bind_pat(
        &self,
        pat: &Pat,
        val: RefVal,
        scopes: &mut [BTreeMap<String, RefVal>],
    ) -> bool {
        match pat {
            Pat::Ident(name, _) => {
                scopes.last_mut().unwrap().insert(name.clone(), val);
                true
            }
            Pat::Wildcard(_) => true,
            Pat::Tuple(pats, _) => {
                let RefVal::Tuple(vals) = val else {
                    return false;
                };
                if pats.len() != vals.len() {
                    return false;
                }
                pats.iter()
                    .zip(vals)
                    .all(|(p, v)| self.bind_pat(p, v, scopes))
            }
            Pat::Some(inner, _) => match val {
                RefVal::Option(Some(v)) => self.bind_pat(inner, *v, scopes),
                _ => false,
            },
            Pat::None(_) => matches!(val, RefVal::Option(None)),
            Pat::Variant { .. } => panic!("enum variant patterns not used in S1 tests"),
        }
    }

    fn eval_block(
        &mut self,
        block: &Block,
        scopes: &mut Vec<BTreeMap<String, RefVal>>,
        dims: &BTreeMap<String, u64>,
    ) -> Result<ControlFlow, EvalErr> {
        scopes.push(BTreeMap::new());
        for stmt in &block.stmts {
            match self.eval_stmt(stmt, scopes, dims)? {
                ControlFlow::Value(_) => {}
                ControlFlow::Return(v) => {
                    scopes.pop();
                    return Ok(ControlFlow::Return(v));
                }
            }
        }
        let result = if let Some(tail) = &block.tail {
            ControlFlow::Value(self.eval_expr(tail, scopes, dims)?)
        } else {
            ControlFlow::Value(RefVal::Unit)
        };
        scopes.pop();
        Ok(result)
    }

    fn eval_stmt(
        &mut self,
        stmt: &Stmt,
        scopes: &mut Vec<BTreeMap<String, RefVal>>,
        dims: &BTreeMap<String, u64>,
    ) -> Result<ControlFlow, EvalErr> {
        match stmt {
            Stmt::Let { pat, ty, value, .. } => {
                let mut v = self.eval_expr(value, scopes, dims)?;
                if let Some(TypeExpr::Scalar(dt)) = ty {
                    v = v.cast_to(*dt);
                }
                assert!(self.bind_pat(pat, v, scopes), "irrefutable let pattern");
                Ok(ControlFlow::Value(RefVal::Unit))
            }
            Stmt::Assign { target, value, .. } => {
                let rhs = self.eval_expr(value, scopes, dims)?;
                match &target.kind {
                    ExprKind::Ident(name) => {
                        for scope in scopes.iter_mut().rev() {
                            if let Some(slot) = scope.get_mut(name) {
                                *slot = rhs;
                                return Ok(ControlFlow::Value(RefVal::Unit));
                            }
                        }
                        panic!("assign to unbound `{name}`");
                    }
                    ExprKind::Index { receiver, indices } => {
                        let recv = self.eval_expr(receiver, scopes, dims)?;
                        let RefVal::View {
                            buf_id,
                            shape,
                            elem,
                        } = recv
                        else {
                            panic!("index assign on non-view {recv:?}");
                        };
                        let flat = self.eval_flat_index(indices, &shape, scopes, dims)?;
                        self.heap.buffers[buf_id][flat] = rhs.cast_to(elem);
                        Ok(ControlFlow::Value(RefVal::Unit))
                    }
                    other => panic!("unsupported assign target {other:?}"),
                }
            }
            Stmt::ParFor {
                pat, domain, body, ..
            }
            | Stmt::SeqFor {
                pat, domain, body, ..
            } => {
                let (lo, hi) = self.eval_range(domain, scopes, dims)?;
                for i in lo..hi {
                    scopes.push(BTreeMap::new());
                    assert!(self.bind_pat(pat, RefVal::U32(i as u32), scopes));
                    match self.eval_block(body, scopes, dims)? {
                        ControlFlow::Value(_) => {}
                        ControlFlow::Return(v) => {
                            scopes.pop();
                            return Ok(ControlFlow::Return(v));
                        }
                    }
                    scopes.pop();
                }
                Ok(ControlFlow::Value(RefVal::Unit))
            }
            Stmt::Return { value, .. } => {
                let v = match value {
                    Some(e) => self.eval_expr(e, scopes, dims)?,
                    None => RefVal::Unit,
                };
                Ok(ControlFlow::Return(v))
            }
            Stmt::Expr { expr, .. } => {
                let v = self.eval_expr(expr, scopes, dims)?;
                Ok(ControlFlow::Value(v))
            }
            other => panic!("unsupported stmt in S1 reference interpreter: {other:?}"),
        }
    }

    fn eval_range(
        &mut self,
        expr: &Expr,
        scopes: &mut Vec<BTreeMap<String, RefVal>>,
        dims: &BTreeMap<String, u64>,
    ) -> Result<(u64, u64), EvalErr> {
        match &expr.kind {
            ExprKind::Range { start, end } => {
                let lo = self.eval_expr(start, scopes, dims)?.as_u64();
                let hi = self.eval_expr(end, scopes, dims)?.as_u64();
                Ok((lo, hi))
            }
            _ => match self.eval_expr(expr, scopes, dims)? {
                RefVal::Range(lo, hi) => Ok((lo, hi)),
                other => panic!("expected range domain, got {other:?}"),
            },
        }
    }

    fn eval_flat_index(
        &mut self,
        indices: &[IndexArg],
        shape: &[usize],
        scopes: &mut Vec<BTreeMap<String, RefVal>>,
        dims: &BTreeMap<String, u64>,
    ) -> Result<usize, EvalErr> {
        assert_eq!(indices.len(), shape.len(), "index rank mismatch");
        let mut flat = 0usize;
        for (arg, &dim) in indices.iter().zip(shape) {
            let IndexArg::Expr(e) = arg else {
                panic!("slice indexing not expected in scalar element access");
            };
            let idx = self.eval_expr(e, scopes, dims)?.as_u64() as usize;
            if idx >= dim {
                return Err(EvalErr::BoundsViolation(format!(
                    "index {idx} out of bounds for dim {dim}"
                )));
            }
            flat = flat * dim + idx;
        }
        Ok(flat)
    }

    fn eval_expr(
        &mut self,
        expr: &Expr,
        scopes: &mut Vec<BTreeMap<String, RefVal>>,
        dims: &BTreeMap<String, u64>,
    ) -> Result<RefVal, EvalErr> {
        match &expr.kind {
            ExprKind::IntLit(n, suf) => Ok(match suf {
                seismic_lang::program::lexer::IntSuffix::I32 => RefVal::I32(*n as i32),
                seismic_lang::program::lexer::IntSuffix::U64 => RefVal::U64(*n),
                seismic_lang::program::lexer::IntSuffix::U32
                | seismic_lang::program::lexer::IntSuffix::None => RefVal::U32(*n as u32),
            }),
            ExprKind::FloatLit(s, _) => Ok(RefVal::F32(s.parse::<f32>().unwrap())),
            ExprKind::BoolLit(b) => Ok(RefVal::Bool(*b)),
            ExprKind::Ident(name) => {
                if name == "None" {
                    return Ok(RefVal::Option(None));
                }
                Ok(self.lookup(name, scopes, dims))
            }
            ExprKind::Path(segs) if segs.len() == 1 && segs[0] == "None" => {
                Ok(RefVal::Option(None))
            }
            ExprKind::Tuple(elems) => {
                let mut vals = Vec::with_capacity(elems.len());
                for e in elems {
                    vals.push(self.eval_expr(e, scopes, dims)?);
                }
                Ok(RefVal::Tuple(vals))
            }
            ExprKind::Range { start, end } => {
                let lo = self.eval_expr(start, scopes, dims)?.as_u64();
                let hi = self.eval_expr(end, scopes, dims)?.as_u64();
                Ok(RefVal::Range(lo, hi))
            }
            ExprKind::Unary { op, expr } => {
                let v = self.eval_expr(expr, scopes, dims)?;
                Ok(match op {
                    UnaryOp::Not => RefVal::Bool(!v.as_bool()),
                    UnaryOp::Neg => match v {
                        RefVal::I32(x) => RefVal::I32(x.wrapping_neg()),
                        RefVal::F32(x) => RefVal::F32(-x),
                        other => panic!("cannot negate {other:?}"),
                    },
                    UnaryOp::RefMut => v,
                })
            }
            ExprKind::Binary { op, lhs, rhs } => {
                // Short-circuit boolean operators (critical for `p.is_none() || K % 32 == 0`).
                if *op == BinaryOp::Or {
                    let l = self.eval_expr(lhs, scopes, dims)?.as_bool();
                    if l {
                        return Ok(RefVal::Bool(true));
                    }
                    return Ok(RefVal::Bool(self.eval_expr(rhs, scopes, dims)?.as_bool()));
                }
                if *op == BinaryOp::And {
                    let l = self.eval_expr(lhs, scopes, dims)?.as_bool();
                    if !l {
                        return Ok(RefVal::Bool(false));
                    }
                    return Ok(RefVal::Bool(self.eval_expr(rhs, scopes, dims)?.as_bool()));
                }
                let l = self.eval_expr(lhs, scopes, dims)?;
                let r = self.eval_expr(rhs, scopes, dims)?;
                Ok(eval_binary(*op, l, r))
            }
            ExprKind::Index { receiver, indices } => {
                let recv = self.eval_expr(receiver, scopes, dims)?;
                let RefVal::View { buf_id, shape, .. } = recv else {
                    panic!("index read on non-view {recv:?}");
                };
                let flat = self.eval_flat_index(indices, &shape, scopes, dims)?;
                Ok(self.heap.buffers[buf_id][flat].clone())
            }
            ExprKind::Field { receiver, field } => {
                let recv = self.eval_expr(receiver, scopes, dims)?;
                match (recv, field.as_str()) {
                    (RefVal::Range(lo, _), "start") => Ok(RefVal::U32(lo as u32)),
                    (RefVal::Range(_, hi), "end") => Ok(RefVal::U32(hi as u32)),
                    (other, f) => panic!("unsupported field `.{f}` on {other:?}"),
                }
            }
            ExprKind::MethodCall {
                receiver,
                method,
                args,
            } => {
                let recv = self.eval_expr(receiver, scopes, dims)?;
                match method.as_str() {
                    "is_none" => {
                        assert!(args.is_empty());
                        Ok(RefVal::Bool(matches!(recv, RefVal::Option(None))))
                    }
                    "is_some" => {
                        assert!(args.is_empty());
                        Ok(RefVal::Bool(matches!(recv, RefVal::Option(Some(_)))))
                    }
                    "len" => match recv {
                        RefVal::Range(lo, hi) => Ok(RefVal::U32((hi - lo) as u32)),
                        other => panic!(".len() on {other:?}"),
                    },
                    "split_at" => {
                        let delta = self.eval_expr(&args[0], scopes, dims)?.as_u64();
                        match recv {
                            RefVal::Range(lo, hi) => {
                                let mid = (lo + delta).min(hi);
                                Ok(RefVal::Tuple(vec![
                                    RefVal::Range(lo, mid),
                                    RefVal::Range(mid, hi),
                                ]))
                            }
                            other => panic!(".split_at() on {other:?}"),
                        }
                    }
                    other => panic!("unsupported method `.{other}`"),
                }
            }
            ExprKind::Call { callee, args, .. } => {
                let ExprKind::Ident(fname) = &callee.kind else {
                    panic!("unsupported callee {callee:?}");
                };
                let mut eval_args = Vec::with_capacity(args.len());
                for a in args {
                    eval_args.push(self.eval_expr(a, scopes, dims)?);
                }
                match fname.as_str() {
                    "Some" => {
                        assert_eq!(eval_args.len(), 1);
                        Ok(RefVal::Option(Some(Box::new(eval_args.pop().unwrap()))))
                    }
                    "range" => {
                        assert_eq!(eval_args.len(), 2);
                        Ok(RefVal::Range(eval_args[0].as_u64(), eval_args[1].as_u64()))
                    }
                    "u32" => Ok(eval_args[0].cast_to(DType::U32)),
                    "u64" => Ok(eval_args[0].cast_to(DType::U64)),
                    "i32" => Ok(eval_args[0].cast_to(DType::I32)),
                    "f32" => Ok(eval_args[0].cast_to(DType::F32)),
                    "f16" => Ok(eval_args[0].cast_to(DType::F16)),
                    "bf16" => Ok(eval_args[0].cast_to(DType::BF16)),
                    _ => {
                        // Helper call: pass empty explicit_dims so callee dims are inferred
                        // fresh from its arguments (properly shadowing caller dim names!).
                        self.call(fname, eval_args, &BTreeMap::new())
                    }
                }
            }
            ExprKind::Block(b) => match self.eval_block(b, scopes, dims)? {
                ControlFlow::Value(v) | ControlFlow::Return(v) => Ok(v),
            },
            ExprKind::If {
                cond,
                then_branch,
                else_branch,
            } => {
                if self.eval_expr(cond, scopes, dims)?.as_bool() {
                    match self.eval_block(then_branch, scopes, dims)? {
                        ControlFlow::Value(v) | ControlFlow::Return(v) => Ok(v),
                    }
                } else if let Some(eb) = else_branch {
                    self.eval_expr(eb, scopes, dims)
                } else {
                    Ok(RefVal::Unit)
                }
            }
            ExprKind::IfLet {
                pat,
                scrutinee,
                then_branch,
                else_branch,
            } => {
                let sv = self.eval_expr(scrutinee, scopes, dims)?;
                scopes.push(BTreeMap::new());
                let matched = self.bind_pat(pat, sv, scopes);
                if matched {
                    let res = match self.eval_block(then_branch, scopes, dims)? {
                        ControlFlow::Value(v) | ControlFlow::Return(v) => v,
                    };
                    scopes.pop();
                    Ok(res)
                } else {
                    scopes.pop();
                    if let Some(eb) = else_branch {
                        self.eval_expr(eb, scopes, dims)
                    } else {
                        Ok(RefVal::Unit)
                    }
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                let sv = self.eval_expr(scrutinee, scopes, dims)?;
                for MatchArm { pat, body, .. } in arms {
                    scopes.push(BTreeMap::new());
                    if self.bind_pat(pat, sv.clone(), scopes) {
                        let v = self.eval_expr(body, scopes, dims)?;
                        scopes.pop();
                        return Ok(v);
                    }
                    scopes.pop();
                }
                panic!("non-exhaustive match on {sv:?}");
            }
            ExprKind::Reduce {
                pat, domain, body, ..
            } => {
                let (lo, hi) = self.eval_range(domain, scopes, dims)?;
                let mut acc = 0u32;
                for i in lo..hi {
                    scopes.push(BTreeMap::new());
                    assert!(self.bind_pat(pat, RefVal::U32(i as u32), scopes));
                    let v = match self.eval_block(body, scopes, dims)? {
                        ControlFlow::Value(v) | ControlFlow::Return(v) => v,
                    };
                    scopes.pop();
                    acc = acc.wrapping_add(v.as_u64() as u32);
                }
                Ok(RefVal::U32(acc))
            }
            other => panic!("unsupported expr in S1 reference interpreter: {other:?}"),
        }
    }
}

fn eval_binary(op: BinaryOp, l: RefVal, r: RefVal) -> RefVal {
    if let (RefVal::Bool(a), RefVal::Bool(b)) = (&l, &r) {
        return match op {
            BinaryOp::Eq => RefVal::Bool(a == b),
            BinaryOp::Ne => RefVal::Bool(a != b),
            other => panic!("unsupported bool binary op {other:?}"),
        };
    }
    if matches!(l, RefVal::F32(_)) || matches!(r, RefVal::F32(_)) {
        let a = l.as_f32();
        let b = r.as_f32();
        return match op {
            BinaryOp::Add => RefVal::F32(a + b),
            BinaryOp::Sub => RefVal::F32(a - b),
            BinaryOp::Mul => RefVal::F32(a * b),
            BinaryOp::Div => RefVal::F32(a / b),
            BinaryOp::Eq => RefVal::Bool(a == b),
            BinaryOp::Ne => RefVal::Bool(a != b),
            BinaryOp::Lt => RefVal::Bool(a < b),
            BinaryOp::Le => RefVal::Bool(a <= b),
            BinaryOp::Gt => RefVal::Bool(a > b),
            BinaryOp::Ge => RefVal::Bool(a >= b),
            other => panic!("unsupported f32 binary op {other:?}"),
        };
    }

    match op {
        BinaryOp::Eq => return RefVal::Bool(l.as_i128() == r.as_i128()),
        BinaryOp::Ne => return RefVal::Bool(l.as_i128() != r.as_i128()),
        BinaryOp::Lt => return RefVal::Bool(l.as_i128() < r.as_i128()),
        BinaryOp::Le => return RefVal::Bool(l.as_i128() <= r.as_i128()),
        BinaryOp::Gt => return RefVal::Bool(l.as_i128() > r.as_i128()),
        BinaryOp::Ge => return RefVal::Bool(l.as_i128() >= r.as_i128()),
        _ => {}
    }

    let dt = l.dtype().unwrap_or(DType::U32);
    match dt {
        DType::U32 => {
            let (a, b) = (l.as_u64() as u32, r.as_u64() as u32);
            RefVal::U32(match op {
                BinaryOp::Add => a.wrapping_add(b),
                BinaryOp::Sub => a.wrapping_sub(b),
                BinaryOp::Mul => a.wrapping_mul(b),
                BinaryOp::Div => a / b,
                BinaryOp::Rem => a % b,
                BinaryOp::BitAnd => a & b,
                BinaryOp::BitOr => a | b,
                BinaryOp::BitXor => a ^ b,
                BinaryOp::Shl => a.wrapping_shl(b),
                BinaryOp::Shr => a.wrapping_shr(b),
                other => panic!("unsupported u32 op {other:?}"),
            })
        }
        DType::U64 => {
            let (a, b) = (l.as_u64(), r.as_u64());
            RefVal::U64(match op {
                BinaryOp::Add => a.wrapping_add(b),
                BinaryOp::Sub => a.wrapping_sub(b),
                BinaryOp::Mul => a.wrapping_mul(b),
                BinaryOp::Div => a / b,
                BinaryOp::Rem => a % b,
                BinaryOp::BitAnd => a & b,
                BinaryOp::BitOr => a | b,
                BinaryOp::BitXor => a ^ b,
                BinaryOp::Shl => a.wrapping_shl(b as u32),
                BinaryOp::Shr => a.wrapping_shr(b as u32),
                other => panic!("unsupported u64 op {other:?}"),
            })
        }
        DType::I32 => {
            let (a, b) = (l.as_u64() as i32, r.as_u64() as i32);
            RefVal::I32(match op {
                BinaryOp::Add => a.wrapping_add(b),
                BinaryOp::Sub => a.wrapping_sub(b),
                BinaryOp::Mul => a.wrapping_mul(b),
                BinaryOp::Div => a.wrapping_div(b),
                BinaryOp::Rem => a.wrapping_rem(b),
                BinaryOp::BitAnd => a & b,
                BinaryOp::BitOr => a | b,
                BinaryOp::BitXor => a ^ b,
                BinaryOp::Shl => a.wrapping_shl(b as u32),
                BinaryOp::Shr => a.wrapping_shr(b as u32),
                other => panic!("unsupported i32 op {other:?}"),
            })
        }
        other => panic!("unsupported binary dtype {other:?}"),
    }
}

/// Differential harness: compares Seismic (`check_module` + `monomorphize_entry` +
/// evaluation of `mono.specialized_body`) against the independent source-level
/// reference interpreter on the unspecialized `ModuleAst`.
fn assert_differential_parity(
    source: &str,
    entry: &str,
    bindings: StagedBindings,
    build_inputs: impl Fn(&mut Heap) -> (Vec<RefVal>, BTreeMap<String, u64>),
) -> (Vec<Vec<RefVal>>, RefVal) {
    let module = parse_module(source).expect("parse source");
    let checked = check_module(source, &module).expect("check_module");
    let mono = monomorphize_entry(&checked, entry, bindings, PrecisionContract::Exact)
        .expect("monomorphize_entry");

    // 1. Source-level reference execution on the parsed AST.
    let mut ref_heap = Heap::new();
    let (ref_args, ref_dims) = build_inputs(&mut ref_heap);
    let mut ref_interp = RefInterp::from_module(&module, ref_heap);
    let ref_ret = ref_interp
        .call(entry, ref_args, &ref_dims)
        .expect("source reference evaluation must succeed");

    // 2. Monomorphized execution on `mono.specialized_body` + `mono.module_fn_decls`.
    let mut mono_heap = Heap::new();
    let (mono_args, mono_dims) = build_inputs(&mut mono_heap);
    let entry_decl = mono
        .module_fn_decls
        .get(entry)
        .expect("entry decl in mono.module_fn_decls")
        .clone();
    let mut mono_interp = RefInterp::from_fn_decls(mono.module_fn_decls.clone(), mono_heap);
    let mono_ret = mono_interp
        .exec_fn_with_body(&entry_decl, &mono.specialized_body, mono_args, &mono_dims)
        .expect("monomorphized evaluation must succeed");

    assert_eq!(
        mono_ret, ref_ret,
        "return value mismatch between monomorphized body and source reference for `{entry}`"
    );
    assert_eq!(
        mono_interp.heap.buffers, ref_interp.heap.buffers,
        "output buffer mismatch between monomorphized body and source reference for `{entry}`"
    );
    (ref_interp.heap.buffers, ref_ret)
}

#[test]
fn s1_mixed_width_types_differential() {
    let source = r#"
        fn mix_u32(a: u32, b: u32) -> u32 { (a * 3u32) + b }
        fn mix_u64(a: u64, b: u64) -> u64 { (a << 2u64) ^ b }
        fn mix_i32(a: i32, b: i32) -> i32 { (a - b) * 2i32 }
        fn mix_f32(a: f32, b: f32) -> f32 { a * 2.0 + b }
        fn flip_flag(a: bool, b: bool) -> bool { a != b }

        fn entry_widths<dim N>(
            a32: &[N] u32,
            a64: &[N] u64,
            s32: &[N] i32,
            af: &[N] f32,
            flags: &[N] bool,
            o32: &mut [N] u32,
            o64: &mut [N] u64,
            os32: &mut [N] i32,
            of32: &mut [N] f32,
            obool: &mut [N] bool,
        ) {
            par for i in 0..N {
                o32[i] = mix_u32(a32[i], u32(i));
                o64[i] = mix_u64(a64[i], u64(i));
                os32[i] = mix_i32(s32[i], i32(i));
                of32[i] = mix_f32(af[i], f32(i));
                obool[i] = flip_flag(flags[i], (i % 2) == 0);
            }
        }
    "#;

    for n in [0usize, 1, 5] {
        let mut bindings = StagedBindings::default();
        bindings.known_dims.insert("N".into(), n as u32);
        let (bufs, ret) = assert_differential_parity(source, "entry_widths", bindings, |heap| {
            let a32 = heap.alloc(
                (0..n).map(|i| RefVal::U32(100 + i as u32 * 17)).collect(),
                vec![n],
                DType::U32,
            );
            let a64 = heap.alloc(
                (0..n).map(|i| RefVal::U64(0x1_0000_0000u64 + i as u64)).collect(),
                vec![n],
                DType::U64,
            );
            let s32 = heap.alloc(
                (0..n).map(|i| RefVal::I32(-10 + i as i32 * 3)).collect(),
                vec![n],
                DType::I32,
            );
            let af = heap.alloc(
                (0..n).map(|i| RefVal::F32(1.5 + i as f32)).collect(),
                vec![n],
                DType::F32,
            );
            let flags = heap.alloc(
                (0..n).map(|i| RefVal::Bool(i % 3 == 0)).collect(),
                vec![n],
                DType::Bool,
            );
            let o32 = heap.alloc(vec![RefVal::U32(0); n], vec![n], DType::U32);
            let o64 = heap.alloc(vec![RefVal::U64(0); n], vec![n], DType::U64);
            let os32 = heap.alloc(vec![RefVal::I32(0); n], vec![n], DType::I32);
            let of32 = heap.alloc(vec![RefVal::F32(0.0); n], vec![n], DType::F32);
            let obool = heap.alloc(vec![RefVal::Bool(false); n], vec![n], DType::Bool);
            (
                vec![a32, a64, s32, af, flags, o32, o64, os32, of32, obool],
                BTreeMap::from([("N".into(), n as u64)]),
            )
        });
        assert_eq!(ret, RefVal::Unit);
        if n == 5 {
            assert_eq!(bufs[5][0], RefVal::U32(300));
            assert_eq!(bufs[6][1], RefVal::U64(((0x1_0000_0001u64) << 2) ^ 1));
            assert_eq!(bufs[7][0], RefVal::I32(-20));
            assert_eq!(bufs[8][2], RefVal::F32(3.5 * 2.0 + 2.0));
            assert_eq!(bufs[9][0], RefVal::Bool(false));
        }
    }

    // Verify unsupported non-Seismic scalar integer widths (`u8`, `u16`, `i64`) are
    // rejected cleanly by the checker rather than silently accepted.
    for bad_ty in ["u8", "u16", "i64"] {
        let bad_src = format!("fn bad(x: {bad_ty}) -> {bad_ty} {{ x }}");
        let parsed = parse_module(&bad_src);
        let rejected = match parsed {
            Err(_) => true,
            Ok(ast) => check_module(&bad_src, &ast).is_err(),
        };
        assert!(rejected, "non-scalar type `{bad_ty}` should be rejected");
    }
}

#[test]
fn s1_zero_length_views_differential() {
    let source = r#"
        fn leaf<dim K>(x: &[K] u32, out: &mut [K] u32, bias: u32) {
            par for i in 0..K {
                out[i] = x[i] + bias;
            }
        }
        fn outer<dim N>(x: &[N] u32, extra: Option<&[N] u32>, out: &mut [N] u32) {
            leaf(x, out, 5u32);
            if let Some(e) = extra {
                par for i in 0..N {
                    out[i] = out[i] + e[i];
                }
            }
        }
    "#;

    for present in [false, true] {
        for n in [0usize, 1, 4] {
            let mut bindings = StagedBindings::default();
            bindings.known_dims.insert("N".into(), n as u32);
            bindings.optional_ports.insert("extra".into(), present);
            let (bufs, _) = assert_differential_parity(source, "outer", bindings, |heap| {
                let x = heap.alloc(
                    (0..n).map(|i| RefVal::U32(i as u32 * 2)).collect(),
                    vec![n],
                    DType::U32,
                );
                let extra = if present {
                    RefVal::Option(Some(Box::new(heap.alloc(
                        (0..n).map(|i| RefVal::U32(10 + i as u32)).collect(),
                        vec![n],
                        DType::U32,
                    ))))
                } else {
                    RefVal::Option(None)
                };
                let out = heap.alloc(vec![RefVal::U32(99); n], vec![n], DType::U32);
                (vec![x, extra, out], BTreeMap::from([("N".into(), n as u64)]))
            });
            let out_buf = bufs.last().unwrap();
            assert_eq!(out_buf.len(), n);
            for i in 0..n {
                let expected = (i as u32 * 2) + 5 + if present { 10 + i as u32 } else { 0 };
                assert_eq!(out_buf[i], RefVal::U32(expected));
            }
        }
    }
}

#[test]
fn s1_three_level_nested_helpers_differential() {
    let source = r#"
        fn leaf<dim L>(x: &[L] u32, bonus: Option<&[L] u32>, out: &mut [L] u32, scale: u32) {
            par for i in 0..L {
                let b = if let Some(v) = bonus { v[i] } else { 0u32 };
                out[i] = x[i] * scale + b;
            }
        }
        fn mid2<dim M2>(x: &[M2] u32, bonus: Option<&[M2] u32>, out: &mut [M2] u32, scale: u32) {
            leaf(x, bonus, out, scale + 1u32);
        }
        fn mid1<dim M1>(x: &[M1] u32, bonus: Option<&[M1] u32>, out: &mut [M1] u32) {
            mid2(x, bonus, out, 2u32);
        }
        fn entry3<dim N>(x: &[N] u32, bonus: Option<&[N] u32>, out: &mut [N] u32) {
            mid1(x, bonus, out);
        }
    "#;

    for n in [0usize, 1, 6] {
        for present in [false, true] {
            let mut bindings = StagedBindings::default();
            bindings.known_dims.insert("N".into(), n as u32);
            bindings.optional_ports.insert("bonus".into(), present);
            let (bufs, _) = assert_differential_parity(source, "entry3", bindings, |heap| {
                let x = heap.alloc(
                    (0..n).map(|i| RefVal::U32(i as u32 + 1)).collect(),
                    vec![n],
                    DType::U32,
                );
                let bonus = if present {
                    RefVal::Option(Some(Box::new(heap.alloc(
                        (0..n).map(|i| RefVal::U32(100 + i as u32)).collect(),
                        vec![n],
                        DType::U32,
                    ))))
                } else {
                    RefVal::Option(None)
                };
                let out = heap.alloc(vec![RefVal::U32(0); n], vec![n], DType::U32);
                (vec![x, bonus, out], BTreeMap::from([("N".into(), n as u64)]))
            });
            let out_buf = bufs.last().unwrap();
            for i in 0..n {
                let expected = (i as u32 + 1) * 3 + if present { 100 + i as u32 } else { 0 };
                assert_eq!(out_buf[i], RefVal::U32(expected));
            }
        }
    }
}

#[test]
fn s1_shadowed_caller_callee_dim_names_differential() {
    // Every level declares the SAME dim names `<dim N, dim M>`, but swaps which
    // tensor axis binds `N` vs `M` at each call boundary.
    let source = r#"
        fn leaf<dim N, dim M>(a: &[N] u32, b: &[M] u32, out_a: &mut [N] u32, out_b: &mut [M] u32) {
            par for i in 0..N {
                out_a[i] = a[i] + M;
            }
            par for j in 0..M {
                out_b[j] = b[j] + N;
            }
        }
        fn mid<dim N, dim M>(x: &[N] u32, y: &[M] u32, ox: &mut [N] u32, oy: &mut [M] u32) {
            leaf(y, x, oy, ox);
        }
        fn outer<dim N, dim M>(p: &[N] u32, q: &[M] u32, op: &mut [N] u32, oq: &mut [M] u32) {
            mid(q, p, oq, op);
        }
    "#;

    for (n, m) in [(0usize, 0usize), (0, 3), (3, 0), (2, 5), (5, 2)] {
        let mut bindings = StagedBindings::default();
        bindings.known_dims.insert("N".into(), n as u32);
        bindings.known_dims.insert("M".into(), m as u32);
        let (bufs, _) = assert_differential_parity(source, "outer", bindings, |heap| {
            let p = heap.alloc(
                (0..n).map(|i| RefVal::U32(10 + i as u32)).collect(),
                vec![n],
                DType::U32,
            );
            let q = heap.alloc(
                (0..m).map(|j| RefVal::U32(100 + j as u32)).collect(),
                vec![m],
                DType::U32,
            );
            let op = heap.alloc(vec![RefVal::U32(0); n], vec![n], DType::U32);
            let oq = heap.alloc(vec![RefVal::U32(0); m], vec![m], DType::U32);
            (
                vec![p, q, op, oq],
                BTreeMap::from([("N".into(), n as u64), ("M".into(), m as u64)]),
            )
        });
        for i in 0..n {
            assert_eq!(bufs[2][i], RefVal::U32(10 + i as u32 + m as u32));
        }
        for j in 0..m {
            assert_eq!(bufs[3][j], RefVal::U32(100 + j as u32 + n as u32));
        }
    }
}

#[test]
fn s1_optional_views_absent_or_k_mod_32_with_k33_differential() {
    // Explicitly tests `p.is_none() || K % 32 == 0` with `K = 33` (and full grid
    // over `K in [0, 1, 32, 33, 64]`) forwarded through 3-level nested helpers.
    let source = r#"
        fn leaf<dim K>(x: &[K] u32, p: Option<&[K] u32>, out: &mut [K] u32)
            where p.is_none() || K % 32 == 0
        {
            par for i in 0..K {
                let extra = if let Some(pv) = p { pv[i] } else { 1u32 };
                out[i] = x[i] + extra;
            }
        }
        fn mid<dim K>(x: &[K] u32, p: Option<&[K] u32>, out: &mut [K] u32) {
            leaf(x, p, out);
        }
        fn outer<dim A, dim P>(x: &[A] u32, p: Option<&[P] u32>, out: &mut [A] u32) {
            mid(x, p, out);
        }
    "#;

    let module = parse_module(source).expect("parse");
    let checked = check_module(source, &module).expect("check");

    let dims = [0u32, 1, 32, 33, 64];
    for &a in &dims {
        for p_opt in [None, Some(a), Some(32), Some(33)] {
            let mut bindings = StagedBindings::default();
            bindings.known_dims.insert("A".into(), a);
            bindings.optional_ports.insert("p".into(), p_opt.is_some());
            if let Some(pv) = p_opt {
                bindings.known_dims.insert("P".into(), pv);
            }

            let expected_ok = match p_opt {
                None => true,
                Some(pv) => pv == a && a % 32 == 0,
            };

            let mono_res =
                monomorphize_entry(&checked, "outer", bindings.clone(), PrecisionContract::Exact);
            assert_eq!(
                mono_res.is_ok(),
                expected_ok,
                "A={a}, p={p_opt:?}: got {mono_res:?}, expected ok={expected_ok}"
            );

            let mut ref_heap = Heap::new();
            let x = ref_heap.alloc(
                (0..a as usize).map(|i| RefVal::U32(i as u32)).collect(),
                vec![a as usize],
                DType::U32,
            );
            let p_val = match p_opt {
                None => RefVal::Option(None),
                Some(pv) => RefVal::Option(Some(Box::new(ref_heap.alloc(
                    (0..pv as usize).map(|i| RefVal::U32(10 + i as u32)).collect(),
                    vec![pv as usize],
                    DType::U32,
                )))),
            };
            let out =
                ref_heap.alloc(vec![RefVal::U32(0); a as usize], vec![a as usize], DType::U32);
            let mut explicit = BTreeMap::from([("A".into(), u64::from(a))]);
            if let Some(pv) = p_opt {
                explicit.insert("P".into(), u64::from(pv));
            }
            let mut ref_interp = RefInterp::from_module(&module, ref_heap);
            let ref_res = ref_interp.call("outer", vec![x, p_val, out], &explicit);
            assert_eq!(
                ref_res.is_ok(),
                expected_ok,
                "source ref mismatch for A={a}, p={p_opt:?}: {ref_res:?}"
            );

            if expected_ok {
                let mono = mono_res.unwrap();
                let mut mono_heap = Heap::new();
                let x = mono_heap.alloc(
                    (0..a as usize).map(|i| RefVal::U32(i as u32)).collect(),
                    vec![a as usize],
                    DType::U32,
                );
                let p_val = match p_opt {
                    None => RefVal::Option(None),
                    Some(pv) => RefVal::Option(Some(Box::new(mono_heap.alloc(
                        (0..pv as usize).map(|i| RefVal::U32(10 + i as u32)).collect(),
                        vec![pv as usize],
                        DType::U32,
                    )))),
                };
                let out = mono_heap.alloc(
                    vec![RefVal::U32(0); a as usize],
                    vec![a as usize],
                    DType::U32,
                );
                let decl = mono.module_fn_decls["outer"].clone();
                let mut mono_interp =
                    RefInterp::from_fn_decls(mono.module_fn_decls.clone(), mono_heap);
                mono_interp
                    .exec_fn_with_body(&decl, &mono.specialized_body, vec![x, p_val, out], &explicit)
                    .expect("mono eval");
                assert_eq!(
                    mono_interp.heap.buffers, ref_interp.heap.buffers,
                    "buffer mismatch for A={a}, p={p_opt:?}"
                );
            } else {
                assert!(matches!(
                    mono_res,
                    Err(MonomorphError::UnsatisfiedWherePredicate { .. })
                ));
            }
        }
    }
}

#[test]
fn s1_refined_index_range_option_returns_differential() {
    let source = r#"
        fn clamp_index<dim D>(_src: &[D] u32, x: u32) -> Index<D> where D > 0 {
            if x < D { x } else { D - 1u32 }
        }

        fn half_range<dim D>(_src: &[D] u32, take_upper: bool) -> Range<D> {
            let mid = D / 2u32;
            if take_upper { range(mid, D) } else { range(0u32, mid) }
        }

        fn find_valid<dim D>(_src: &[D] u32, x: u32) -> Option<Index<D>> {
            if x < D { Some(x) } else { None }
        }

        fn entry_refined<dim N>(
            src: &[N] u32,
            queries: &[N] u32,
            take_upper: bool,
            out_idx: &mut [N] u32,
            out_opt: &mut [N] u32,
            out_range_sum: &mut [1] u32,
        ) where N > 0 {
            par for i in 0..N {
                let idx = clamp_index(src, queries[i]);
                out_idx[i] = src[idx];
                let opt = find_valid(src, queries[i]);
                out_opt[i] = if let Some(k) = opt { src[k] } else { 777u32 };
            }
            let r = half_range(src, take_upper);
            let total = reduce(Sum) for j in r { src[j] };
            out_range_sum[0] = total;
        }
    "#;

    for n in [1usize, 4, 7] {
        for take_upper in [false, true] {
            let mut bindings = StagedBindings::default();
            bindings.known_dims.insert("N".into(), n as u32);
            let (bufs, _) =
                assert_differential_parity(source, "entry_refined", bindings, |heap| {
                    let src = heap.alloc(
                        (0..n).map(|i| RefVal::U32(10 + i as u32 * 3)).collect(),
                        vec![n],
                        DType::U32,
                    );
                    let queries = heap.alloc(
                        (0..n).map(|i| RefVal::U32((i * 2) as u32)).collect(),
                        vec![n],
                        DType::U32,
                    );
                    let out_idx = heap.alloc(vec![RefVal::U32(0); n], vec![n], DType::U32);
                    let out_opt = heap.alloc(vec![RefVal::U32(0); n], vec![n], DType::U32);
                    let out_sum = heap.alloc(vec![RefVal::U32(0)], vec![1], DType::U32);
                    (
                        vec![
                            src,
                            queries,
                            RefVal::Bool(take_upper),
                            out_idx,
                            out_opt,
                            out_sum,
                        ],
                        BTreeMap::from([("N".into(), n as u64)]),
                    )
                });
            let mid = n / 2;
            let expected_range = if take_upper { mid..n } else { 0..mid };
            let expected_sum: u32 = expected_range.map(|j| 10 + j as u32 * 3).sum();
            assert_eq!(bufs[4][0], RefVal::U32(expected_sum));
            for i in 0..n {
                let q = i * 2;
                let clamped = q.min(n - 1);
                assert_eq!(bufs[2][i], RefVal::U32(10 + clamped as u32 * 3));
                let expected_opt = if q < n { 10 + q as u32 * 3 } else { 777 };
                assert_eq!(bufs[3][i], RefVal::U32(expected_opt));
            }
        }
    }
}

#[test]
fn s1_negative_control_concrete_repr_mismatch_rejected() {
    // Concrete `Ty::Repr` (e.g. `Q4_0`) on a helper parameter must NEVER be bound as a free
    // type variable or silently coerced to/from `Q8_0` or dense `f32`.
    for bad_src in [
        r#"
            fn take_q4<dim N>(x: &[N] Q4_0) {}
            fn caller<dim N>(x: &[N] Q8_0) { take_q4(x); }
        "#,
        r#"
            fn take_q4<dim N>(x: &[N] Q4_0) {}
            fn caller<dim N>(x: &[N] f32) { take_q4(x); }
        "#,
        r#"
            fn take_f32<dim N>(x: &[N] f32) {}
            fn caller<dim N>(x: &[N] Q4_0) { take_f32(x); }
        "#,
        r#"
            fn pair_repr<dim N, R: Repr>(a: &[N] R, b: &[N] R) {}
            fn caller<dim N>(a: &[N] Q4_0, b: &[N] Q8_0) { pair_repr(a, b); }
        "#,
    ] {
        let ast = parse_module(bad_src).expect("parse concrete repr negative control");
        let err = check_module(bad_src, &ast)
            .expect_err("concrete repr mismatch must be rejected by check_module");
        assert!(
            matches!(err, CheckError::TypeMismatch { .. }),
            "expected TypeMismatch for concrete repr mismatch, got {err:?}\n{bad_src}"
        );
    }

    // Positive control: generic `<R: Repr>` with consistent `Q4_0` arguments still succeeds.
    let ok_src = r#"
        fn pair_repr<dim N, R: Repr>(a: &[N] R, b: &[N] R) {}
        fn caller<dim N>(a: &[N] Q4_0, b: &[N] Q4_0) { pair_repr(a, b); }
    "#;
    let ast = parse_module(ok_src).expect("parse generic repr positive control");
    check_module(ok_src, &ast).expect("consistent generic repr arguments must pass");
}

#[test]
fn s1_negative_control_u32_view_to_u64_helper_rejected() {
    // View element types must match width exactly: never admit `u32` <-> `u64` across views.
    for bad_src in [
        r#"
            fn take_u64<dim N>(x: &[N] u64) {}
            fn caller<dim N>(x: &[N] u32) { take_u64(x); }
        "#,
        r#"
            fn take_u32<dim N>(x: &[N] u32) {}
            fn caller<dim N>(x: &[N] u64) { take_u32(x); }
        "#,
        r#"
            fn take_mut_u64<dim N>(x: &mut [N] u64) {}
            fn caller<dim N>(x: &mut [N] u32) { take_mut_u64(x); }
        "#,
        r#"
            fn pair<dim N, R: Repr>(a: &[N] R, b: &[N] R) {}
            fn caller<dim N>(a: &[N] u32, b: &[N] u64) { pair(a, b); }
        "#,
    ] {
        let ast = parse_module(bad_src).expect("parse u32/u64 view negative control");
        let err = check_module(bad_src, &ast)
            .expect_err("u32/u64 view element mismatch must be rejected by check_module");
        assert!(
            matches!(err, CheckError::TypeMismatch { .. }),
            "expected TypeMismatch for u32/u64 view mismatch, got {err:?}\n{bad_src}"
        );
    }
}

#[test]
fn s1_negative_control_float_lit_comprehension_to_packed_repr_rejected() {
    // Raw `{float}` literal comprehensions have no conversion proof to a packed `Repr`
    // view (e.g. `Q4_0`); they must be rejected rather than admitted via `Repr <-> FloatLit`.
    for bad_src in [
        r#"
            fn take_q4<dim N>(x: &[N] Q4_0) {}
            fn caller<dim N>() {
                let t = par for i in 0..N { 0.0 };
                take_q4(t);
            }
        "#,
        r#"
            fn caller<dim N>() {
                let t: [N] Q4_0 = par for i in 0..N { 0.0 };
            }
        "#,
    ] {
        let ast = parse_module(bad_src).expect("parse float-lit to packed repr negative control");
        let err = check_module(bad_src, &ast)
            .expect_err("raw {float} comprehension must not bind to packed Q4_0 view");
        assert!(
            matches!(err, CheckError::TypeMismatch { .. }),
            "expected TypeMismatch for FloatLit -> Q4_0 view, got {err:?}\n{bad_src}"
        );
    }

    // Positive control: raw `{float}` literal comprehension into dense `f32` still succeeds.
    let ok_src = r#"
        fn take_f32<dim N>(x: &[N] f32) {}
        fn caller<dim N>() {
            let t: [N] f32 = par for i in 0..N { 0.0 };
            take_f32(t);
        }
    "#;
    let ast = parse_module(ok_src).expect("parse float-lit to f32 positive control");
    check_module(ok_src, &ast).expect("dense f32 comprehension must pass");
}

#[test]
fn s1_negative_control_opaque_view_elem_rejected() {
    // Top-level `Ty::Opaque` (e.g. from `pack_bits(...)`) must NEVER be treated as
    // universally compatible with concrete view element types (`Q4_0`, `u64`, `f32`).
    for bad_src in [
        r#"
            fn take_q4<dim N>(x: &[N] Q4_0) {}
            fn caller<dim N>() {
                let t = par for i in 0..N { pack_bits(i) };
                take_q4(t);
            }
        "#,
        r#"
            fn take_u64<dim N>(x: &[N] u64) {}
            fn caller<dim N>() {
                let t = par for i in 0..N { pack_bits(i) };
                take_u64(t);
            }
        "#,
    ] {
        let ast = parse_module(bad_src).expect("parse opaque view element negative control");
        let err = check_module(bad_src, &ast)
            .expect_err("Ty::Opaque view element must not match concrete view element type");
        assert!(
            matches!(err, CheckError::TypeMismatch { .. }),
            "expected TypeMismatch for Opaque view element, got {err:?}\n{bad_src}"
        );
    }
}

#[test]
fn s1_checked_program_sealed_read_only_prevents_where_tampering() {
    // `CheckedProgram` and `CheckedKernelEntry` expose only read-only `&` accessors,
    // making post-check mutation of `decl.where_predicates`, `decl.body`, or `entries`
    // unrepresentable at compile time in external crates.
    let src = r#"
        fn guarded<dim K>(x: &[K] u32) where K % 32 == 0 {}
    "#;
    let ast = parse_module(src).expect("parse");
    let checked = check_module(src, &ast).expect("check");
    let entry = checked.entry("guarded").expect("guarded entry");
    assert_eq!(entry.decl().name, "guarded");
    assert_eq!(entry.decl().where_predicates.len(), 1);
    assert_eq!(checked.entries().len(), 1);

    let mut bad_bindings = StagedBindings::default();
    bad_bindings.known_dims.insert("K".into(), 33);
    assert!(matches!(
        monomorphize_entry(&checked, "guarded", bad_bindings, PrecisionContract::Exact),
        Err(MonomorphError::UnsatisfiedWherePredicate { .. })
    ));

    let mut ok_bindings = StagedBindings::default();
    ok_bindings.known_dims.insert("K".into(), 32);
    let mono = monomorphize_entry(&checked, "guarded", ok_bindings, PrecisionContract::Exact)
        .expect("K=32 satisfies where K % 32 == 0");
    assert_eq!(mono.module_fn_decls["guarded"].name, "guarded");
}
