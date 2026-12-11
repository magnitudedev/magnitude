//! Declarations: signatures, `where` predicates, contract families, lowering attachment
//! and explicit target coverage. One flat global namespace.

use super::ir::{DefKind, Ownership, Predicate, WhereConjunct};
use crate::checked::{DiagnosticRule, ElementPredicate, ElementTerm};
use crate::expr::{AnyExpr, BoolExpr, CmpOp, ExprArena, IntExpr, NodeView, SymbolId};
use crate::ids::{CapabilityId, FamilyId, FunctionId, ProgramId};
use crate::registry::{self, BackendName};
use crate::span::{Diagnostic, Span};
use crate::syntax::ast::{self, BinaryOp, ExprKind as A, ShapedHead, TypeKind};
use crate::types::{DType, Elem, NonEmpty, TensorType, ValueType};
use std::collections::{BTreeSet, HashMap};

/// A diagnostic attributed to a source file (index into the compiled file list).
#[derive(Clone, Debug)]
pub(crate) struct Located {
    pub file: usize,
    pub diagnostic: Diagnostic,
}

#[derive(Clone, Debug)]
pub(crate) struct SigParam {
    pub name: String,
    pub ownership: Ownership,
    /// How the parameter's binding reaches its elements
    /// ([`ShapedHead::AwaitTensor`], [`ShapedHead::SlabTensor`]).
    pub binding: super::ir::ParamBinding,
    pub ty: ValueType,
    pub span: Span,
}

/// One shape parameter of a declared signature. The only owner of positivity.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub(crate) struct SignatureDimension {
    pub name: String,
    pub symbol: SymbolId,
    /// `true` iff some `where` conjunct is `NonNegative(e)` with `prove::same(e, dim)`.
    pub admits_zero: bool,
}

/// A declaration's checked interface. Shapes are symbolic extents over its own
/// shape parameters.
#[derive(Debug)]
pub(crate) struct Sig {
    pub name: String,
    pub dimensions: Vec<SignatureDimension>,
    pub elem_params: Vec<String>,
    pub params: Vec<SigParam>,
    pub result: ValueType,
    pub predicates: Vec<WhereConjunct>,
    pub element_predicates: Vec<ElementPredicate>,
    pub arena: ExprArena,
}

/// A declaration's signature rebuilt in the arena of its checked body.
#[derive(Debug)]
pub(crate) struct BodySig {
    pub name: String,
    pub dimensions: Vec<SignatureDimension>,
    pub elem_params: Vec<String>,
    pub params: Vec<SigParam>,
    pub result: ValueType,
    pub predicates: Vec<WhereConjunct>,
    pub element_predicates: Vec<ElementPredicate>,
}

impl BodySig {
    /// The ordinal of a dimension symbol of this signature.
    pub(crate) fn dimension_of(&self, symbol: SymbolId) -> Option<usize> {
        self.dimensions
            .iter()
            .position(|dimension| dimension.symbol == symbol)
    }
}

impl Sig {
    /// Rebuild this immutable declaration signature into the definition arena
    /// that will also own its checked body. No expression handle is copied
    /// across arenas.
    pub(crate) fn for_body(&self) -> (BodySig, ExprArena) {
        let mut arena = ExprArena::new();
        let shape_symbols: Vec<_> = self
            .dimensions
            .iter()
            .enumerate()
            .map(|(ordinal, _)| {
                arena
                    .template_dimension(
                        u32::try_from(ordinal)
                            .expect("signature has more than u32::MAX dimensions"),
                    )
                    .0
            })
            .collect();
        let mut map = |symbol: SymbolId, destination: &mut ExprArena| {
            let ordinal = self
                .dimensions
                .iter()
                .position(|dimension| dimension.symbol == symbol)
                .unwrap_or_else(|| panic!("signature expression mentions a non-dimension symbol"));
            AnyExpr::Int(destination.int_symbol(shape_symbols[ordinal]))
        };
        let params = self
            .params
            .iter()
            .map(|parameter| SigParam {
                name: parameter.name.clone(),
                ownership: parameter.ownership.clone(),
                binding: parameter.binding,
                ty: transfer_type(&self.arena, &parameter.ty, &mut arena, &mut map),
                span: parameter.span,
            })
            .collect();
        let result = transfer_type(&self.arena, &self.result, &mut arena, &mut map);
        let predicates =
            self.predicates
                .iter()
                .map(|conjunct| WhereConjunct {
                    predicate: match conjunct.predicate {
                        Predicate::NonNegative(value) => Predicate::NonNegative(
                            super::xfer::transfer_int(&self.arena, value, &mut arena, &mut map),
                        ),
                        Predicate::Zero(value) => Predicate::Zero(super::xfer::transfer_int(
                            &self.arena,
                            value,
                            &mut arena,
                            &mut map,
                        )),
                        Predicate::NonZero(value) => Predicate::NonZero(super::xfer::transfer_int(
                            &self.arena,
                            value,
                            &mut arena,
                            &mut map,
                        )),
                        Predicate::Boolean(value) => Predicate::Boolean(
                            super::xfer::transfer_bool(&self.arena, value, &mut arena, &mut map),
                        ),
                    },
                    span: conjunct.span,
                })
                .collect();
        (
            BodySig {
                name: self.name.clone(),
                dimensions: self
                    .dimensions
                    .iter()
                    .zip(&shape_symbols)
                    .map(|(dimension, symbol)| SignatureDimension {
                        name: dimension.name.clone(),
                        symbol: *symbol,
                        admits_zero: dimension.admits_zero,
                    })
                    .collect(),
                elem_params: self.elem_params.clone(),
                params,
                result,
                predicates,
                element_predicates: self.element_predicates.clone(),
            },
            arena,
        )
    }
}

fn transfer_type(
    source: &ExprArena,
    ty: &ValueType,
    destination: &mut ExprArena,
    map: &mut super::xfer::SymbolMap<'_>,
) -> ValueType {
    match ty {
        ValueType::Scalar(dtype) => ValueType::Scalar(*dtype),
        ValueType::Integer => ValueType::Integer,
        ValueType::Index { bound } => ValueType::Index {
            bound: super::xfer::transfer_int(source, *bound, destination, map),
        },
        ValueType::Range { bound } => ValueType::Range {
            bound: super::xfer::transfer_int(source, *bound, destination, map),
        },
        ValueType::Tensor(tensor) => ValueType::Tensor(TensorType {
            axes: tensor
                .axes
                .iter()
                .map(|axis| super::xfer::transfer_int(source, *axis, destination, map))
                .collect(),
            elem: tensor.elem.clone(),
            packed_axis: tensor.packed_axis,
        }),
        ValueType::Tuple(items) => ValueType::Tuple(
            NonEmpty::new(
                items
                    .iter()
                    .map(|item| transfer_type(source, item, destination, map))
                    .collect(),
            )
            .expect("checked tuple is nonempty"),
        ),
        ValueType::Opaque { capability, name } => ValueType::Opaque {
            capability: *capability,
            name,
        },
        ValueType::Void => ValueType::Void,
    }
}

/// One definition before its body is checked.
pub(crate) struct Declared<'a> {
    pub sig: Sig,
    pub kind: DefKind,
    pub requires: Vec<(CapabilityId, Span)>,
    pub family: FamilyId,
    pub elem_bindings: Vec<(String, Elem)>,
    pub body: &'a ast::Block,
    /// The declaration this definition was resolved from (an `fn` or a
    /// `lower`): its structure is the definition's own content.
    pub declaration: &'a ast::Decl,
    pub file: usize,
    pub span: Span,
    pub name_span: Span,
}

fn requirements(
    paths: &[ast::CapabilityPath],
    target: Option<&str>,
) -> Result<Vec<(CapabilityId, Span)>, Vec<Diagnostic>> {
    let mut out = Vec::new();
    let mut diagnostics = Vec::new();
    for path in paths {
        let Some(backend) = BackendName::parse(&path.backend.name) else {
            diagnostics.push(Diagnostic::with_rule(
                DiagnosticRule::Resolution,
                path.backend.span,
                format!("`{}` is not a known target", path.backend.name),
            ));
            continue;
        };
        let Some(id) = registry::capability(backend, &path.capability.name) else {
            diagnostics.push(Diagnostic::with_rule(
                DiagnosticRule::Resolution,
                path.span,
                format!(
                    "`{}.{}` is not a known capability namespace",
                    path.backend.name, path.capability.name
                ),
            ));
            continue;
        };
        match target {
            None => diagnostics.push(Diagnostic::with_rule(
DiagnosticRule::Capability,
                path.span,
                format!(
                    "portable functions cannot require backend capability `{}`",
                    format!("{}.{}", path.backend.name, path.capability.name)
                ),
            )),
            Some(backend) if backend != path.backend.name => diagnostics.push(Diagnostic::with_rule(
DiagnosticRule::Capability,
                path.span,
                format!(
                    "capability `{}` belongs to backend `{}`, but this declaration is for `{backend}`",
                    format!("{}.{}", path.backend.name, path.capability.name), path.backend.name
                ),
            )),
            Some(_) if out.iter().any(|(existing, _)| existing == &id) => diagnostics.push(
                Diagnostic::with_rule(DiagnosticRule::Capability, path.span, format!("capability `{}.{}` is required more than once", path.backend.name, path.capability.name)),
            ),
            Some(_) => out.push((id, path.span)),
        }
    }
    if diagnostics.is_empty() {
        Ok(out)
    } else {
        Err(diagnostics)
    }
}

/// The members of one contract family, as resolution attaches them.
#[derive(Clone, Debug)]
pub(crate) struct DeclaredFamily {
    pub name: String,
    /// The first declared portable body: the family's meaning (L2).
    pub contract: FunctionId,
    pub bodies: Vec<FunctionId>,
    pub lowerings: Vec<FunctionId>,
}

pub(crate) struct Resolved<'a> {
    pub declared: Vec<Declared<'a>>,
    pub families: Vec<DeclaredFamily>,
    /// Function name -> indices into `families`.
    pub by_name: HashMap<String, Vec<usize>>,
    pub call_graph: NameCallGraph,
}

/// Names a call dispatches to a builtin meaning before any user family is
/// looked up, plus the quantity type names `index` and `range` (L31). A
/// definition cannot take one, so no call silently reaches a builtin instead of
/// the definition. The one list: `check/call.rs` dispatches exactly these.
pub(crate) fn is_builtin_name(name: &str) -> bool {
    DType::from_name(name).is_some()
        || crate::intrinsics::MathOp::parse(name).is_some()
        || matches!(
            name,
            "to_owned"
                | "zeros_like"
                | "ones_like"
                | "select"
                | "reduce"
                | "reshape"
                | "extent"
                | "atomic"
                | "load_acquire_u64"
                | "store_release_u64"
                | "await_slot"
                | "repack"
                | "index"
                | "range"
        )
}

/// The name-level call graph: every definition bearing a called name is a
/// callee of the caller. Recursion is rejected on this graph.
pub(crate) struct NameCallGraph {
    /// Definition -> definitions it may call.
    callees: Vec<BTreeSet<usize>>,
}

/// Definitions forming a call cycle, in call order.
pub(crate) struct RecursionCycle {
    definitions: Vec<usize>,
}

impl NameCallGraph {
    fn new(
        declared: &[Declared<'_>],
        families: &[DeclaredFamily],
        by_name: &HashMap<String, Vec<usize>>,
    ) -> Self {
        let callees = declared
            .iter()
            .map(|definition| {
                let mut names = BTreeSet::new();
                called_names(definition.body, &mut names);
                names
                    .iter()
                    .filter_map(|name| by_name.get(name))
                    .flatten()
                    .flat_map(|&family| {
                        families[family]
                            .bodies
                            .iter()
                            .chain(&families[family].lowerings)
                            .map(|member| member.index())
                    })
                    .collect()
            })
            .collect();
        Self { callees }
    }

    /// The bottom-up order of every definition that reaches no cycle (each
    /// after all of its callees), and one cycle of every recursive strongly
    /// connected component (L20). A recursion therefore never hides the
    /// definitions outside it.
    /// The definitions `definition` may call.
    pub(crate) fn callees(&self, definition: usize) -> &BTreeSet<usize> {
        &self.callees[definition]
    }

    pub(crate) fn bottom_up_order(&self) -> (Vec<usize>, Vec<RecursionCycle>) {
        let components = self.components();
        let mut blocked = vec![false; self.callees.len()];
        let mut order = Vec::with_capacity(self.callees.len());
        let mut cycles = Vec::new();
        // Components come callees first, so a component's callees outside
        // it are decided before it.
        for component in components {
            let recursive =
                component.len() > 1 || self.callees[component[0]].contains(&component[0]);
            if recursive {
                cycles.push(self.cycle_through(&component));
                for &definition in &component {
                    blocked[definition] = true;
                }
            } else if self.callees[component[0]]
                .iter()
                .any(|&callee| blocked[callee])
            {
                blocked[component[0]] = true;
            } else {
                order.push(component[0]);
            }
        }
        (order, cycles)
    }

    /// The strongly connected components, callees first (Tarjan).
    fn components(&self) -> Vec<Vec<usize>> {
        struct Search<'g> {
            graph: &'g NameCallGraph,
            next: usize,
            index: Vec<Option<usize>>,
            low: Vec<usize>,
            stack: Vec<usize>,
            on_stack: Vec<bool>,
            components: Vec<Vec<usize>>,
        }
        impl Search<'_> {
            fn visit(&mut self, definition: usize) {
                self.index[definition] = Some(self.next);
                self.low[definition] = self.next;
                self.next += 1;
                self.stack.push(definition);
                self.on_stack[definition] = true;
                for &callee in &self.graph.callees[definition] {
                    match self.index[callee] {
                        None => {
                            self.visit(callee);
                            self.low[definition] = self.low[definition].min(self.low[callee]);
                        }
                        Some(index) if self.on_stack[callee] => {
                            self.low[definition] = self.low[definition].min(index);
                        }
                        Some(_) => {}
                    }
                }
                if Some(self.low[definition]) == self.index[definition] {
                    let mut component = Vec::new();
                    loop {
                        let member = self.stack.pop().expect("a component is on the stack");
                        self.on_stack[member] = false;
                        component.push(member);
                        if member == definition {
                            break;
                        }
                    }
                    component.sort_unstable();
                    self.components.push(component);
                }
            }
        }
        let count = self.callees.len();
        let mut search = Search {
            graph: self,
            next: 0,
            index: vec![None; count],
            low: vec![0; count],
            stack: Vec::new(),
            on_stack: vec![false; count],
            components: Vec::new(),
        };
        for definition in 0..count {
            if search.index[definition].is_none() {
                search.visit(definition);
            }
        }
        search.components
    }

    /// One call cycle through the least member of a recursive component, in
    /// call order: the shortest path from it back to itself.
    fn cycle_through(&self, component: &[usize]) -> RecursionCycle {
        let start = component[0];
        let mut previous: HashMap<usize, usize> = HashMap::new();
        let mut frontier = std::collections::VecDeque::from([start]);
        while let Some(definition) = frontier.pop_front() {
            for &callee in &self.callees[definition] {
                if callee == start {
                    // `previous` leads back to `start`, which has no entry.
                    let mut definitions = vec![definition];
                    while let Some(&caller) = previous.get(&definitions[definitions.len() - 1]) {
                        definitions.push(caller);
                    }
                    definitions.reverse();
                    return RecursionCycle { definitions };
                }
                if component.binary_search(&callee).is_ok()
                    && callee != start
                    && !previous.contains_key(&callee)
                {
                    previous.insert(callee, definition);
                    frontier.push_back(callee);
                }
            }
        }
        unreachable!("a recursive component has a cycle through each member")
    }
}

impl RecursionCycle {
    pub(crate) fn diagnostic(&self, declared: &[Declared<'_>]) -> Located {
        let first = &declared[self.definitions[0]];
        let chain = self
            .definitions
            .iter()
            .chain(&self.definitions[..1])
            .map(|&definition| format!("`{}`", declared[definition].sig.name))
            .collect::<Vec<_>>()
            .join(" -> ");
        Located {
            file: first.file,
            diagnostic: Diagnostic::with_rule(
                DiagnosticRule::Recursion,
                first.name_span,
                format!("recursive call chain {chain}: recursion is rejected"),
            ),
        }
    }
}

/// Names called by a body, including calls nested in arguments and shape bindings.
fn called_names(block: &ast::Block, out: &mut BTreeSet<String>) {
    fn index(index: &ast::Index, out: &mut BTreeSet<String>) {
        match index {
            ast::Index::Expr(expression) => expr(expression, out),
            ast::Index::Slice { start, end } => {
                start.iter().chain(end).for_each(|bound| expr(bound, out));
            }
        }
    }

    fn expr(expression: &ast::Expr, out: &mut BTreeSet<String>) {
        match &expression.kind {
            ast::ExprKind::Call {
                callee,
                bindings,
                args,
            } => {
                match &callee.kind {
                    ast::ExprKind::Name(name) => {
                        out.insert(name.name.clone());
                    }
                    _ => expr(callee, out),
                }
                bindings.iter().for_each(|(_, value)| expr(value, out));
                args.iter().for_each(|argument| expr(&argument.value, out));
            }
            ast::ExprKind::Tuple(items) => items.iter().for_each(|item| expr(item, out)),
            ast::ExprKind::Range { lo, hi } => {
                expr(lo, out);
                expr(hi, out);
            }
            ast::ExprKind::Tensor { shape, .. } => shape.iter().for_each(|axis| expr(axis, out)),
            ast::ExprKind::Index { base, indices } => {
                expr(base, out);
                indices.iter().for_each(|item| index(item, out));
            }
            ast::ExprKind::Attr { base, .. } => expr(base, out),
            ast::ExprKind::Unary { expr: operand, .. } => expr(operand, out),
            ast::ExprKind::Binary { lhs, rhs, .. } => {
                expr(lhs, out);
                expr(rhs, out);
            }
            ast::ExprKind::Int(_)
            | ast::ExprKind::Float(_)
            | ast::ExprKind::Inf
            | ast::ExprKind::Bool(_)
            | ast::ExprKind::Name(_) => {}
        }
    }

    for statement in &block.stmts {
        match &statement.kind {
            ast::StmtKind::Let { value, .. } => expr(value, out),
            ast::StmtKind::Assign { target, value, .. } => {
                expr(target, out);
                expr(value, out);
            }
            ast::StmtKind::For { iter, body, .. } => {
                expr(iter, out);
                called_names(body, out);
            }
            ast::StmtKind::If { cond, then, els } => {
                expr(cond, out);
                called_names(then, out);
                if let Some(els) = els {
                    called_names(els, out);
                }
            }
            ast::StmtKind::Return(values) => values.iter().for_each(|value| expr(value, out)),
            ast::StmtKind::Expr(expression) => expr(expression, out),
        }
    }
}

/// A shape expression: integers, shape parameters, and `+ - * / %` over them.
pub(crate) fn shape_expr(
    e: &ast::Expr,
    shape_params: &[String],
    shape_symbols: &[SymbolId],
    arena: &mut ExprArena,
) -> Result<IntExpr, Diagnostic> {
    match &e.kind {
        A::Int(v) => i64::try_from(*v)
            .map(|value| arena.int(value))
            .map_err(|_| {
                Diagnostic::with_rule(
                    DiagnosticRule::Type,
                    e.span,
                    "shape constant does not fit a signed 64-bit integer",
                )
            }),
        A::Name(n) if shape_params.contains(&n.name) => {
            let ordinal = shape_params
                .iter()
                .position(|name| name == &n.name)
                .expect("shape parameter lookup disagrees with contains");
            Ok(arena.int_symbol(shape_symbols[ordinal]))
        }
        A::Call {
            callee,
            bindings,
            args,
        } if bindings.is_empty()
            && args.len() == 2
            && args.iter().all(|arg| arg.name.is_none())
            && matches!(&callee.kind, A::Name(name) if name.name == "min" || name.name == "max") =>
        {
            let lhs = shape_expr(&args[0].value, shape_params, shape_symbols, arena)?;
            let rhs = shape_expr(&args[1].value, shape_params, shape_symbols, arena)?;
            Ok(
                if matches!(&callee.kind, A::Name(name) if name.name == "min") {
                    arena.int_min(lhs, rhs)
                } else {
                    arena.int_max(lhs, rhs)
                },
            )
        }
        A::Name(n) => Err(Diagnostic::with_rule(
            DiagnosticRule::Resolution,
            n.span,
            format!("`{}` is not a declared shape parameter", n.name),
        )),
        A::Binary { op, lhs, rhs } => {
            let l = shape_expr(lhs, shape_params, shape_symbols, arena)?;
            let r = shape_expr(rhs, shape_params, shape_symbols, arena)?;
            return match op {
                BinaryOp::Add => Ok(arena.int_add(l, r)),
                BinaryOp::Sub => Ok(arena.int_sub(l, r)),
                BinaryOp::Mul => Ok(arena.int_mul(l, r)),
                BinaryOp::Div | BinaryOp::Rem => {
                    if super::prove::constant(arena, r).is_some_and(|c| c <= 0) {
                        return Err(Diagnostic::with_rule(
                            DiagnosticRule::Dimension,
                            rhs.span,
                            "shape divisor must be positive",
                        ));
                    }
                    Ok(if *op == BinaryOp::Div {
                        arena.int_div(l, r)
                    } else {
                        arena.int_rem(l, r)
                    })
                }
                _ => Err(Diagnostic::with_rule(
                    DiagnosticRule::Type,
                    e.span,
                    "only + - * / % are allowed in shapes",
                )),
            };
        }
        _ => Err(Diagnostic::with_rule(
            DiagnosticRule::Type,
            e.span,
            "a shape is an integer expression over shape parameters",
        )),
    }
}

/// Element descriptor: dtype, representation, or an implicit element parameter (capitalized name).
pub(crate) fn elem_of(
    name: &ast::Ident,
    elem_params: &mut Vec<String>,
) -> Result<Elem, Diagnostic> {
    if let Some(d) = DType::from_name(&name.name) {
        return Ok(Elem::Dtype(d));
    }
    if let Some(representation) = registry::representation(&name.name) {
        return Ok(Elem::Repr(representation));
    }
    if name
        .name
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_uppercase())
    {
        if !elem_params.contains(&name.name) {
            elem_params.push(name.name.clone());
        }
        return Ok(Elem::Param(name.name.clone()));
    }
    Err(Diagnostic::with_rule(
        DiagnosticRule::Resolution,
        name.span,
        format!(
            "`{}` is not a dtype, a representation, or an element parameter",
            name.name
        ),
    ))
}

fn type_from_ast(
    t: &ast::TypeExpr,
    shape_params: &[String],
    shape_symbols: &[SymbolId],
    arena: &mut ExprArena,
    elem_params: &mut Vec<String>,
) -> Result<ValueType, Diagnostic> {
    match &t.kind {
        TypeKind::Scalar(name) => match DType::from_name(&name.name) {
            Some(d) => Ok(ValueType::Scalar(d)),
            None if name
                .name
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_uppercase()) =>
            {
                Err(Diagnostic::with_rule(
                    DiagnosticRule::Type,
                    name.span,
                    format!(
                        "element parameter `{}` cannot be a scalar type: scalar values have a concrete dtype",
                        name.name
                    ),
                ))
            }
            None => Err(Diagnostic::with_rule(
                DiagnosticRule::Resolution,
                name.span,
                format!("unknown type `{}`", name.name),
            )),
        },
        TypeKind::Index(bound) => Ok(ValueType::Index {
            bound: shape_expr(bound, shape_params, shape_symbols, arena)?,
        }),
        TypeKind::Range(bound) => Ok(ValueType::Range {
            bound: shape_expr(bound, shape_params, shape_symbols, arena)?,
        }),
        TypeKind::Shaped { head, shape, elem } => {
            if shape.is_empty() {
                return Err(Diagnostic::with_rule(
                    DiagnosticRule::Type,
                    t.span,
                    "a tensor type needs a shape",
                ));
            }
            let mut axes = Vec::new();
            for e in shape {
                axes.push(shape_expr(e, shape_params, shape_symbols, arena)?);
            }
            let shaped = TensorType::new(axes, elem_of(elem, elem_params)?);
            let _ = head; // ownership is recorded beside the type, never in it
            Ok(ValueType::Tensor(shaped))
        }
        TypeKind::Tuple(items) => {
            let mut out = Vec::new();
            for item in items.iter() {
                let ty = type_from_ast(item, shape_params, shape_symbols, arena, elem_params)?;
                if ty.is_void() {
                    return Err(Diagnostic::with_rule(
                        DiagnosticRule::Type,
                        item.span,
                        "`void` is not a tuple component",
                    ));
                }
                out.push(ty);
            }
            // An empty tuple component list canonicalizes to `Void`.
            Ok(NonEmpty::new(out)
                .map(ValueType::Tuple)
                .unwrap_or(ValueType::Void))
        }
        TypeKind::Void => Ok(ValueType::Void),
    }
}

/// Conjuncts of a `where` clause: comparisons, divisibility and equalities over
/// shape parameters and integer literals.
fn shape_bool(
    e: &ast::Expr,
    parameters: &[String],
    symbols: &[SymbolId],
    arena: &mut ExprArena,
) -> Result<BoolExpr, Diagnostic> {
    match &e.kind {
        A::Bool(value) => Ok(arena.bool(*value)),
        A::Unary {
            op: ast::UnaryOp::Not,
            expr,
        } => {
            let value = shape_bool(expr, parameters, symbols, arena)?;
            Ok(arena.not(value))
        }
        A::Binary {
            op: BinaryOp::And | BinaryOp::Or,
            lhs,
            rhs,
        } => {
            let l = shape_bool(lhs, parameters, symbols, arena)?;
            let r = shape_bool(rhs, parameters, symbols, arena)?;
            Ok(
                if matches!(
                    &e.kind,
                    A::Binary {
                        op: BinaryOp::And,
                        ..
                    }
                ) {
                    arena.and(l, r)
                } else {
                    arena.or(l, r)
                },
            )
        }
        A::Binary { op, lhs, rhs } => {
            let comparison = match op {
                BinaryOp::Eq => CmpOp::Eq,
                BinaryOp::Ne => CmpOp::Ne,
                BinaryOp::Ge => CmpOp::Ge,
                BinaryOp::Gt => CmpOp::Gt,
                BinaryOp::Le => CmpOp::Le,
                BinaryOp::Lt => CmpOp::Lt,
                _ => {
                    return Err(Diagnostic::with_rule(
                        DiagnosticRule::Type,
                        e.span,
                        "a where condition compares integer shape expressions",
                    ));
                }
            };
            let l = shape_expr(lhs, parameters, symbols, arena)?;
            let r = shape_expr(rhs, parameters, symbols, arena)?;
            Ok(arena.int_cmp(comparison, l, r))
        }
        _ => Err(Diagnostic::with_rule(
            DiagnosticRule::Type,
            e.span,
            "a where condition is a boolean expression over integer shape parameters",
        )),
    }
}

/// The shape conjuncts of a `where` clause into `out`, and its comparisons
/// of element operand recipes into `elements`.
fn predicates_of(
    e: &ast::Expr,
    shape_params: &[String],
    shape_symbols: &[SymbolId],
    elem_params: &[String],
    arena: &mut ExprArena,
    out: &mut Vec<WhereConjunct>,
    elements: &mut Vec<ElementPredicate>,
) -> Result<(), Diagnostic> {
    match &e.kind {
        A::Binary {
            op: BinaryOp::And,
            lhs,
            rhs,
        } => {
            predicates_of(lhs, shape_params, shape_symbols, elem_params, arena, out, elements)?;
            predicates_of(rhs, shape_params, shape_symbols, elem_params, arena, out, elements)
        }
        A::Binary {
            op: op @ (BinaryOp::Eq | BinaryOp::Ne),
            lhs,
            rhs,
        } if operands_call(lhs).is_some() || operands_call(rhs).is_some() => {
            elements.push(ElementPredicate {
                equal: matches!(op, BinaryOp::Eq),
                left: element_term(lhs, elem_params)?,
                right: element_term(rhs, elem_params)?,
            });
            Ok(())
        }
        A::Binary {
            op: BinaryOp::Or, ..
        }
        | A::Unary {
            op: ast::UnaryOp::Not,
            ..
        }
        | A::Bool(_) => {
            out.push(WhereConjunct {
                predicate: Predicate::Boolean(shape_bool(e, shape_params, shape_symbols, arena)?),
                span: e.span,
            });
            Ok(())
        }
        A::Binary { op, lhs, rhs } => {
            let l = shape_expr(lhs, shape_params, shape_symbols, arena)?;
            let r = shape_expr(rhs, shape_params, shape_symbols, arena)?;
            let one = arena.int(1);
            let predicate = match op {
                BinaryOp::Ge => Predicate::NonNegative(arena.int_sub(l, r)),
                BinaryOp::Gt => {
                    let d = arena.int_sub(l, r);
                    Predicate::NonNegative(arena.int_sub(d, one))
                }
                BinaryOp::Le => Predicate::NonNegative(arena.int_sub(r, l)),
                BinaryOp::Lt => {
                    let d = arena.int_sub(r, l);
                    Predicate::NonNegative(arena.int_sub(d, one))
                }
                BinaryOp::Eq => Predicate::Zero(arena.int_sub(l, r)),
                BinaryOp::Ne => Predicate::NonZero(arena.int_sub(l, r)),
                _ => {
                    return Err(Diagnostic::with_rule(
                        DiagnosticRule::Type,
                        e.span,
                        "a `where` predicate is a conjunction of comparisons, divisibility and equalities over shape parameters",
                    ));
                }
            };
            out.push(WhereConjunct {
                predicate,
                span: e.span,
            });
            Ok(())
        }
        _ => Err(Diagnostic::with_rule(
            DiagnosticRule::Type,
            e.span,
            "a `where` predicate is a conjunction of comparisons, divisibility and equalities over shape parameters",
        )),
    }
}

/// The argument of `operands(argument)`.
fn operands_call(e: &ast::Expr) -> Option<&ast::Expr> {
    match &e.kind {
        A::Call {
            callee,
            bindings,
            args,
        } if matches!(&callee.kind, A::Name(name) if name.name == "operands")
            && bindings.is_empty() =>
        {
            match args.as_slice() {
                [arg] if arg.name.is_none() => Some(&arg.value),
                _ => None,
            }
        }
        _ => None,
    }
}

/// A side of an element predicate: `operands(E)` of an element parameter, or
/// a constant.
fn element_term(e: &ast::Expr, elem_params: &[String]) -> Result<ElementTerm, Diagnostic> {
    match (&e.kind, operands_call(e).map(|argument| &argument.kind)) {
        (A::Int(value), _) => Ok(ElementTerm::Constant(*value)),
        (_, Some(A::Name(name))) if elem_params.contains(&name.name) => {
            Ok(ElementTerm::Operands(name.name.clone()))
        }
        _ => Err(Diagnostic::with_rule(
            DiagnosticRule::Type,
            e.span,
            "an element predicate compares `operands` of element parameters and constants",
        )),
    }
}

pub(crate) fn signature_of(
    name: &str,
    s: &ast::Signature,
    extra_predicates: &[ast::Expr],
    body: &ast::Block,
) -> Result<Sig, Diagnostic> {
    let mut arena = ExprArena::new();
    let mut shape_params: Vec<String> = Vec::new();
    for p in &s.shape {
        if shape_params.contains(&p.name) {
            return Err(Diagnostic::with_rule(
                DiagnosticRule::Resolution,
                p.span,
                format!("duplicate shape parameter `{}`", p.name),
            ));
        }
        shape_params.push(p.name.clone());
    }
    // Definition-local shape symbols are lexical binders. They are transferred
    // into call dimensions only when an exported entry is monomorphized.
    let mut shape_symbols = Vec::with_capacity(shape_params.len());
    for _ in &shape_params {
        let (symbol, _) = arena.template_dimension(
            u32::try_from(shape_symbols.len())
                .expect("signature has more than u32::MAX dimensions"),
        );
        shape_symbols.push(symbol);
    }
    let mut elem_params = Vec::new();
    let mut params: Vec<SigParam> = Vec::new();
    let mut pending_slab_rows: Vec<(usize, ast::Ident)> = Vec::new();
    for p in &s.params {
        if params.iter().any(|q| q.name == p.name.name) || shape_params.contains(&p.name.name) {
            return Err(Diagnostic::with_rule(
                DiagnosticRule::Resolution,
                p.name.span,
                format!("duplicate parameter `{}`", p.name.name),
            ));
        }
        let ty = type_from_ast(
            &p.ty,
            &shape_params,
            &shape_symbols,
            &mut arena,
            &mut elem_params,
        )?;
        reject_rank_zero_packed(&ty, p.ty.span)?;
        if ty.is_void() {
            return Err(Diagnostic::with_rule(
                DiagnosticRule::Type,
                p.ty.span,
                "a parameter cannot be `void`",
            ));
        }
        fn ownership(ty: &ast::TypeExpr) -> Ownership {
            match &ty.kind {
                TypeKind::Tuple(parts) => Ownership::Tuple(parts.iter().map(ownership).collect()),
                TypeKind::Shaped {
                    head: ShapedHead::Tensor,
                    ..
                } => Ownership::Owned,
                TypeKind::Shaped {
                    head: ShapedHead::SharedTensor,
                    ..
                } => Ownership::Shared,
                TypeKind::Shaped {
                    head: ShapedHead::MutTensor,
                    ..
                } => Ownership::Exclusive,
                TypeKind::Shaped {
                    head: ShapedHead::HostTensor { write },
                    ..
                } => Ownership::Host { write: *write },
                TypeKind::Shaped {
                    head:
                        ShapedHead::AwaitTensor { write: false }
                        | ShapedHead::SlabTensor { write: false, .. },
                    ..
                } => Ownership::Shared,
                TypeKind::Shaped {
                    head:
                        ShapedHead::AwaitTensor { write: true }
                        | ShapedHead::SlabTensor { write: true, .. },
                    ..
                } => Ownership::Exclusive,
                _ => Ownership::Value,
            }
        }
        let ownership = ownership(&p.ty);
        // An awaited or slab port is a parameter of its own, so its binding
        // is the parameter's.
        fn binding(
            ty: &ast::TypeExpr,
        ) -> Option<(super::ir::ParamBinding, Option<ast::Ident>, &'static str)> {
            match &ty.kind {
                TypeKind::Shaped {
                    head: ShapedHead::AwaitTensor { .. },
                    ..
                } => Some((super::ir::ParamBinding::Awaited, None, "an awaited port")),
                TypeKind::Shaped {
                    head:
                        ShapedHead::SlabTensor {
                            rows_per_slab, ..
                        },
                    ..
                } => Some((
                    super::ir::ParamBinding::Slab {
                        rows_per_slab: None,
                    },
                    rows_per_slab.clone(),
                    "a slab port",
                )),
                TypeKind::Tuple(parts) => parts.iter().find_map(binding),
                _ => None,
            }
        }
        let bound = binding(&p.ty);
        if let (Some((_, _, port)), Ownership::Tuple(_)) = (&bound, &ownership) {
            return Err(Diagnostic::with_rule(
                DiagnosticRule::Ownership,
                p.ty.span,
                format!("{port} is a parameter of its own, never a tuple's part"),
            ));
        }
        let (binding, slab_rows_ident) = match bound {
            Some((binding, rows_ident, _)) => (binding, rows_ident),
            None => (super::ir::ParamBinding::Ordinary, None),
        };
        if let Some(rows_ident) = slab_rows_ident {
            pending_slab_rows.push((params.len(), rows_ident));
        }
        // The body never names a host port, so none is a tuple's part.
        fn holds_host(ownership: &Ownership) -> bool {
            match ownership {
                Ownership::Host { .. } => true,
                Ownership::Tuple(parts) => parts.iter().any(holds_host),
                _ => false,
            }
        }
        if matches!(ownership, Ownership::Tuple(_)) && holds_host(&ownership) {
            return Err(Diagnostic::with_rule(
                DiagnosticRule::Ownership,
                p.ty.span,
                "a host port is a parameter of its own, never a tuple's part",
            ));
        }
        if ownership == Ownership::Exclusive {
            if let ValueType::Tensor(tensor) = &ty {
                if let Elem::Repr(representation) = &tensor.elem {
                    if !crate::registry::record_writable(*representation) {
                        return Err(Diagnostic::with_rule(
                            DiagnosticRule::Type,
                            p.ty.span,
                            format!(
                                "representation `{}` is decode-only and cannot be a mutable tensor parameter",
                                crate::registry::representation_info(*representation).name
                            ),
                        ));
                    }
                }
            }
        }
        params.push(SigParam {
            name: p.name.name.clone(),
            ownership,
            binding,
            ty,
            span: p.name.span,
        });
    }
    for (param_idx, rows_ident) in pending_slab_rows {
        let Some(target_idx) = params.iter().position(|q| q.name == rows_ident.name) else {
            return Err(Diagnostic::with_rule(
                DiagnosticRule::Resolution,
                rows_ident.span,
                format!(
                    "slab rows parameter `{}` is not a parameter of `{}`",
                    rows_ident.name, name
                ),
            ));
        };
        let target = &params[target_idx];
        if !matches!(target.ty, ValueType::Scalar(DType::U32)) || target.ownership != Ownership::Value
        {
            return Err(Diagnostic::with_rule(
                DiagnosticRule::Type,
                rows_ident.span,
                format!(
                    "slab rows parameter `{}` must be a `u32` scalar parameter",
                    rows_ident.name
                ),
            ));
        }
        params[param_idx].binding = super::ir::ParamBinding::Slab {
            rows_per_slab: Some(
                u32::try_from(target_idx).expect("signature has more than u32::MAX parameters"),
            ),
        };
    }
    fn borrowed_result(ty: &ast::TypeExpr) -> bool {
        match &ty.kind {
            TypeKind::Shaped {
                head: ShapedHead::SharedTensor
                    | ShapedHead::MutTensor
                    | ShapedHead::HostTensor { .. }
                    | ShapedHead::AwaitTensor { .. }
                    | ShapedHead::SlabTensor { .. },
                ..
            } => true,
            TypeKind::Tuple(parts) => parts.iter().any(borrowed_result),
            _ => false,
        }
    }
    let result = match &s.result {
        Some(t) if borrowed_result(t) => {
            return Err(Diagnostic::with_rule(
                DiagnosticRule::Ownership,
                t.span,
                "borrowed tensors cannot be returned; return an owned `tensor`",
            ));
        }
        Some(t) => {
            let ty = type_from_ast(
                t,
                &shape_params,
                &shape_symbols,
                &mut arena,
                &mut elem_params,
            )?;
            reject_rank_zero_packed(&ty, t.span)?;
            ty
        }
        None => ValueType::Void,
    };
    collect_body_element_parameters(body, &mut elem_params);
    let mut predicates = Vec::new();
    let mut element_predicates = Vec::new();
    for e in s.predicates.iter().chain(extra_predicates) {
        predicates_of(
            e,
            &shape_params,
            &shape_symbols,
            &elem_params,
            &mut arena,
            &mut predicates,
            &mut element_predicates,
        )?;
    }
    let dimensions = shape_params
        .iter()
        .zip(&shape_symbols)
        .map(|(name, &symbol)| {
            let value = arena.int_symbol(symbol);
            let admits_zero = predicates
                .iter()
                .any(|conjunct: &WhereConjunct| states_zero(&arena, conjunct.predicate, value));
            SignatureDimension {
                name: name.clone(),
                symbol,
                admits_zero,
            }
        })
        .collect();
    Ok(Sig {
        name: name.to_string(),
        dimensions,
        elem_params,
        params,
        result,
        predicates,
        element_predicates,
        arena,
    })
}

/// Whether a lowered `where` conjunct admits `value` zero: `value >= 0`, or
/// `value == 0` as the conjunct or in any branch of a disjunction, a
/// declaration that states a case of zero admitting it as `>= 0` does.
fn states_zero(arena: &ExprArena, predicate: Predicate, value: IntExpr) -> bool {
    match predicate {
        Predicate::NonNegative(expression) | Predicate::Zero(expression) => {
            super::prove::same(arena, expression, value)
        }
        Predicate::NonZero(_) => false,
        Predicate::Boolean(condition) => bool_states_zero(arena, condition, value),
    }
}

fn bool_states_zero(arena: &ExprArena, condition: BoolExpr, value: IntExpr) -> bool {
    match arena.view(condition.into()) {
        NodeView::Binary {
            op: crate::expr::BinaryOp::And | crate::expr::BinaryOp::Or,
            lhs: AnyExpr::Bool(lhs),
            rhs: AnyExpr::Bool(rhs),
        } => bool_states_zero(arena, lhs, value) || bool_states_zero(arena, rhs, value),
        NodeView::Cmp {
            op: CmpOp::Eq,
            lhs: AnyExpr::Int(lhs),
            rhs: AnyExpr::Int(rhs),
        } => {
            let is_zero = |e: IntExpr| super::prove::constant(arena, e) == Some(0);
            (super::prove::same(arena, lhs, value) && is_zero(rhs))
                || (is_zero(lhs) && super::prove::same(arena, rhs, value))
        }
        _ => false,
    }
}

/// Element parameters are implicit lexical binders wherever a tensor element
/// descriptor occurs, including owned allocations in the body. Discover them
/// during resolution so call contracts and generated entry bindings are
/// complete before body checking begins.
fn collect_body_element_parameters(block: &ast::Block, out: &mut Vec<String>) {
    fn element(name: &ast::Ident, out: &mut Vec<String>) {
        if DType::from_name(&name.name).is_none()
            && registry::representation(&name.name).is_none()
            && name
                .name
                .chars()
                .next()
                .is_some_and(|first| first.is_ascii_uppercase())
            && !out.contains(&name.name)
        {
            out.push(name.name.clone());
        }
    }

    fn index(index: &ast::Index, out: &mut Vec<String>) {
        match index {
            ast::Index::Expr(expression) => expr(expression, out),
            ast::Index::Slice { start, end } => {
                if let Some(start) = start {
                    expr(start, out);
                }
                if let Some(end) = end {
                    expr(end, out);
                }
            }
        }
    }

    fn expr(expression: &ast::Expr, out: &mut Vec<String>) {
        match &expression.kind {
            ast::ExprKind::Tuple(items) => {
                for item in items {
                    expr(item, out);
                }
            }
            ast::ExprKind::Range { lo, hi } => {
                expr(lo, out);
                expr(hi, out);
            }
            ast::ExprKind::Tensor { shape, elem } => {
                for dimension in shape {
                    expr(dimension, out);
                }
                element(elem, out);
            }
            ast::ExprKind::Call {
                callee,
                bindings,
                args,
            } => {
                expr(callee, out);
                for (parameter, value) in bindings {
                    // Repack's destination is a representation even when it
                    // appears only in an intermediate, not the signature.
                    if matches!(&callee.kind, ast::ExprKind::Name(name) if name.name == "repack")
                        && parameter.name == "U"
                    {
                        if let ast::ExprKind::Name(name) = &value.kind {
                            element(name, out);
                        }
                    }
                    expr(value, out);
                }
                for argument in args {
                    expr(&argument.value, out);
                }
            }
            ast::ExprKind::Index { base, indices } => {
                expr(base, out);
                for item in indices {
                    index(item, out);
                }
            }
            ast::ExprKind::Attr { base, .. } => expr(base, out),
            ast::ExprKind::Unary { expr: operand, .. } => expr(operand, out),
            ast::ExprKind::Binary { lhs, rhs, .. } => {
                expr(lhs, out);
                expr(rhs, out);
            }
            ast::ExprKind::Int(_)
            | ast::ExprKind::Float(_)
            | ast::ExprKind::Inf
            | ast::ExprKind::Bool(_)
            | ast::ExprKind::Name(_) => {}
        }
    }

    for statement in &block.stmts {
        match &statement.kind {
            ast::StmtKind::Let { value, .. } => expr(value, out),
            ast::StmtKind::Assign { target, value, .. } => {
                expr(target, out);
                expr(value, out);
            }
            ast::StmtKind::For { iter, body, .. } => {
                expr(iter, out);
                collect_body_element_parameters(body, out);
            }
            ast::StmtKind::If { cond, then, els } => {
                expr(cond, out);
                collect_body_element_parameters(then, out);
                if let Some(els) = els {
                    collect_body_element_parameters(els, out);
                }
            }
            ast::StmtKind::Return(values) => {
                for value in values {
                    expr(value, out);
                }
            }
            ast::StmtKind::Expr(expression) => expr(expression, out),
        }
    }
}

fn reject_rank_zero_packed(ty: &ValueType, span: Span) -> Result<(), Diagnostic> {
    match ty {
        ValueType::Tensor(tensor)
            if tensor.axes.is_empty() && matches!(tensor.elem, Elem::Repr(_)) =>
        {
            Err(Diagnostic::with_rule(
                DiagnosticRule::Type,
                span,
                "a packed tensor must have at least one axis because packets run along the last axis",
            ))
        }
        ValueType::Tuple(items) => {
            for item in items.iter() {
                reject_rank_zero_packed(item, span)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn elems_overlap(a: &Elem, b: &Elem) -> bool {
    matches!((a, b), (Elem::Param(_), _) | (_, Elem::Param(_))) || a == b
}

fn constant(arena: &ExprArena, value: IntExpr) -> Option<i64> {
    super::prove::constant(arena, value)
}

fn kinds_overlap(a: &ValueType, aa: &ExprArena, b: &ValueType, ba: &ExprArena) -> bool {
    match (a, b) {
        (
            ValueType::Scalar(_) | ValueType::Index { .. },
            ValueType::Scalar(_) | ValueType::Index { .. },
        ) => a.scalar_dtype() == b.scalar_dtype(),
        (ValueType::Range { .. }, ValueType::Range { .. }) => true,
        (ValueType::Tensor(x), ValueType::Tensor(y)) => {
            x.rank() == y.rank()
                && elems_overlap(&x.elem, &y.elem)
                && x.axes.iter().zip(&y.axes).all(|(p, q)| {
                    match (constant(aa, *p), constant(ba, *q)) {
                        (Some(m), Some(n)) => m == n,
                        _ => true,
                    }
                })
        }
        (ValueType::Tuple(x), ValueType::Tuple(y)) => {
            x.len() == y.len()
                && x.iter()
                    .zip(y.iter())
                    .all(|(p, q)| kinds_overlap(p, aa, q, ba))
        }
        (
            ValueType::Opaque {
                capability: ac,
                name: an,
            },
            ValueType::Opaque {
                capability: bc,
                name: bn,
            },
        ) => ac == bc && an == bn,
        (ValueType::Void, ValueType::Void) => true,
        _ => false,
    }
}

pub(crate) fn structures_overlap(a: &Sig, b: &Sig) -> bool {
    a.params.len() == b.params.len()
        && a.params.iter().zip(&b.params).all(|(p, q)| {
            p.ownership == q.ownership && kinds_overlap(&p.ty, &a.arena, &q.ty, &b.arena)
        })
}

/// Overlapping definitions agree on result, ownership and exact symbolic
/// shape/element relationships after ordinal dimension renaming.
fn contract_mismatch(a: &Sig, b: &Sig) -> Option<String> {
    if let Some((p, q)) = a
        .params
        .iter()
        .zip(&b.params)
        .find(|(p, q)| p.ownership != q.ownership)
    {
        return Some(format!(
            "parameter `{}` has different ownership than `{}` of an overlapping definition of `{}`",
            q.name, p.name, a.name
        ));
    }
    if let Some((p, q)) = a.params.iter().zip(&b.params).find(|(p, q)| p.binding != q.binding) {
        return Some(format!(
            "parameter `{}` has a different binding ({:?}) than `{}` ({:?}) of an overlapping definition of `{}`",
            q.name, q.binding, p.name, p.binding, a.name
        ));
    }
    if let Some((p, q)) = a
        .params
        .iter()
        .zip(&b.params)
        .find(|(p, q)| p.name != q.name)
    {
        return Some(format!(
            "parameter names differ from the contract of `{}`: `{}` here, `{}` in the contract",
            a.name, q.name, p.name
        ));
    }
    if a.dimensions.len() != b.dimensions.len() {
        return Some(format!(
            "overlapping definitions of `{}` must declare the same number of shape parameters",
            a.name
        ));
    }

    let mut common = ExprArena::new();
    let common_symbols: Vec<_> = a
        .dimensions
        .iter()
        .enumerate()
        .map(|(ordinal, _)| {
            common
                .template_dimension(
                    u32::try_from(ordinal).expect("signature has more than u32::MAX dimensions"),
                )
                .0
        })
        .collect();
    let mut map_a = |symbol: SymbolId, arena: &mut ExprArena| {
        let ordinal = a
            .dimensions
            .iter()
            .position(|dimension| dimension.symbol == symbol)
            .unwrap_or_else(|| panic!("signature expression mentions a non-dimension symbol"));
        AnyExpr::Int(arena.int_symbol(common_symbols[ordinal]))
    };
    let mut map_b = |symbol: SymbolId, arena: &mut ExprArena| {
        let ordinal = b
            .dimensions
            .iter()
            .position(|dimension| dimension.symbol == symbol)
            .unwrap_or_else(|| panic!("signature expression mentions a non-dimension symbol"));
        AnyExpr::Int(arena.int_symbol(common_symbols[ordinal]))
    };

    #[derive(Default)]
    struct Elements {
        bindings: HashMap<String, Elem>,
    }
    impl Elements {
        fn constrain(&mut self, contract: &Elem, implementation: &Elem) -> bool {
            match contract {
                Elem::Param(name) => match self.bindings.get(name) {
                    Some(bound) => bound == implementation,
                    None => {
                        self.bindings.insert(name.clone(), implementation.clone());
                        true
                    }
                },
                concrete => concrete == implementation,
            }
        }
    }

    fn equivalent_type(
        a: &ValueType,
        aa: &ExprArena,
        map_a: &mut super::xfer::SymbolMap<'_>,
        b: &ValueType,
        ba: &ExprArena,
        map_b: &mut super::xfer::SymbolMap<'_>,
        common: &mut ExprArena,
        elements: &mut Elements,
    ) -> bool {
        let mut equal = |left: IntExpr, right: IntExpr, common: &mut ExprArena| {
            let left = super::xfer::transfer_int(aa, left, common, map_a);
            let right = super::xfer::transfer_int(ba, right, common, map_b);
            left == right
        };
        match (a, b) {
            (ValueType::Scalar(x), ValueType::Scalar(y)) => x == y,
            (ValueType::Index { bound: x }, ValueType::Index { bound: y })
            | (ValueType::Range { bound: x }, ValueType::Range { bound: y }) => {
                equal(*x, *y, common)
            }
            (ValueType::Tensor(x), ValueType::Tensor(y)) => {
                x.axes.len() == y.axes.len()
                    && x.axes
                        .iter()
                        .zip(&y.axes)
                        .all(|(l, r)| equal(*l, *r, common))
                    && elements.constrain(&x.elem, &y.elem)
            }
            (ValueType::Tuple(x), ValueType::Tuple(y)) => {
                x.len() == y.len()
                    && x.iter()
                        .zip(y.iter())
                        .all(|(l, r)| equivalent_type(l, aa, map_a, r, ba, map_b, common, elements))
            }
            (
                ValueType::Opaque {
                    capability: ac,
                    name: an,
                },
                ValueType::Opaque {
                    capability: bc,
                    name: bn,
                },
            ) => ac == bc && an == bn,
            (ValueType::Void, ValueType::Void) => true,
            _ => false,
        }
    }

    let mut elements = Elements::default();
    if !a.params.iter().zip(&b.params).all(|(x, y)| {
        equivalent_type(
            &x.ty,
            &a.arena,
            &mut map_a,
            &y.ty,
            &b.arena,
            &mut map_b,
            &mut common,
            &mut elements,
        )
    }) {
        return Some(format!(
            "overlapping definitions of `{}` must have equivalent parameter shape and element relationships",
            a.name
        ));
    }
    if !equivalent_type(
        &a.result,
        &a.arena,
        &mut map_a,
        &b.result,
        &b.arena,
        &mut map_b,
        &mut common,
        &mut elements,
    ) {
        return Some(format!(
            "overlapping definitions of `{}` must have equivalent results: {} vs {}",
            a.name, a.result, b.result
        ));
    }
    None
}

/// Element names or concrete elements an implementation binds relative to
/// its family's contract. Generic element names are lexical to one
/// declaration, so two equivalent implementations may spell them differently.
fn elem_bindings(contract: &Sig, lowering: &Sig) -> Vec<(String, Elem)> {
    fn collect(contract: &ValueType, lowering: &ValueType, out: &mut Vec<(String, Elem)>) {
        match (contract, lowering) {
            (ValueType::Tuple(contract), ValueType::Tuple(lowering)) => {
                for (contract, lowering) in contract.iter().zip(lowering.iter()) {
                    collect(contract, lowering, out);
                }
            }
            (ValueType::Tensor(cs), ValueType::Tensor(ls)) => {
                if let Elem::Param(contract_name) = &cs.elem {
                    let implementation = &ls.elem;
                    if let Elem::Param(implementation_name) = implementation {
                        if contract_name != implementation_name
                            && !out.iter().any(|(name, _)| name == implementation_name)
                        {
                            out.push((
                                implementation_name.clone(),
                                Elem::Param(contract_name.clone()),
                            ));
                        }
                    } else if !out.iter().any(|(name, _)| name == contract_name) {
                        out.push((contract_name.clone(), implementation.clone()));
                    }
                }
            }
            _ => {}
        }
    }

    let mut out: Vec<(String, Elem)> = Vec::new();
    for (contract, lowering) in contract.params.iter().zip(&lowering.params) {
        collect(&contract.ty, &lowering.ty, &mut out);
    }
    collect(&contract.result, &lowering.result, &mut out);
    out
}

pub(crate) fn resolve<'a>(
    files: &'a [(usize, ast::File)],
    program: ProgramId,
    diagnostics: &mut Vec<Located>,
) -> Resolved<'a> {
    let mut declared: Vec<Declared<'a>> = Vec::new();
    for (file, parsed) in files {
        for decl in &parsed.decls {
            let ast::Decl::Fn(f) = decl else { continue };
            if is_builtin_name(&f.name.name) {
                diagnostics.push(Located {
                    file: *file,
                    diagnostic: Diagnostic::with_rule(
                        DiagnosticRule::Resolution,
                        f.name.span,
                        format!(
                            "`{}` names a builtin operation; a definition cannot take a builtin's name",
                            f.name.name
                        ),
                    ),
                });
                continue;
            }
            match signature_of(&f.name.name, &f.signature, &[], &f.body) {
                Ok(sig) => {
                    let requires = match requirements(&f.requires, None) {
                        Ok(requires) => requires,
                        Err(found) => {
                            diagnostics.extend(found.into_iter().map(|diagnostic| Located {
                                file: *file,
                                diagnostic,
                            }));
                            continue;
                        }
                    };
                    declared.push(Declared {
                        sig,
                        kind: DefKind::Body,
                        requires,
                        family: FamilyId::new(program, 0),
                        elem_bindings: Vec::new(),
                        body: &f.body,
                        declaration: decl,
                        file: *file,
                        span: f.span,
                        name_span: f.name.span,
                    })
                }
                Err(diagnostic) => diagnostics.push(Located {
                    file: *file,
                    diagnostic,
                }),
            }
        }
    }

    // Contract families: connected components of same-name overloads with overlapping structure.
    let mut component: Vec<usize> = (0..declared.len()).collect();
    fn root(component: &mut [usize], mut i: usize) -> usize {
        while component[i] != i {
            component[i] = component[component[i]];
            i = component[i];
        }
        i
    }
    for i in 0..declared.len() {
        for j in 0..i {
            if declared[i].sig.name != declared[j].sig.name
                || !structures_overlap(&declared[i].sig, &declared[j].sig)
            {
                continue;
            }
            if let Some(message) = contract_mismatch(&declared[j].sig, &declared[i].sig) {
                diagnostics.push(Located {
                    file: declared[i].file,
                    diagnostic: Diagnostic::with_rule(
                        DiagnosticRule::CallContract,
                        declared[i].name_span,
                        message,
                    ),
                });
            }
            let (a, b) = (root(&mut component, i), root(&mut component, j));
            component[a.max(b)] = a.min(b);
        }
    }
    let mut families: Vec<DeclaredFamily> = Vec::new();
    let mut by_name: HashMap<String, Vec<usize>> = HashMap::new();
    let mut family_of_root: HashMap<usize, usize> = HashMap::new();
    for i in 0..declared.len() {
        let r = root(&mut component, i);
        let family = *family_of_root.entry(r).or_insert_with(|| {
            families.push(DeclaredFamily {
                name: declared[i].sig.name.clone(),
                contract: FunctionId::new(
                    program,
                    u32::try_from(i).expect("module has more than u32::MAX definitions"),
                ),
                bodies: Vec::new(),
                lowerings: Vec::new(),
            });
            by_name
                .entry(declared[i].sig.name.clone())
                .or_default()
                .push(families.len() - 1);
            families.len() - 1
        });
        declared[i].family = FamilyId::new(
            program,
            u32::try_from(family).expect("module has more than u32::MAX families"),
        );
        let id = FunctionId::new(
            program,
            u32::try_from(i).expect("module has more than u32::MAX definitions"),
        );
        families[family].bodies.push(id);
    }
    for family in &families {
        let contract = family.contract.index();
        for body in &family.bodies {
            if body.index() != contract {
                declared[body.index()].elem_bindings =
                    elem_bindings(&declared[contract].sig, &declared[body.index()].sig);
            }
        }
    }

    // Lowerings attach to the portable family their restated signature overlaps.
    for (file, parsed) in files {
        for decl in &parsed.decls {
            let ast::Decl::Lower(l) = decl else { continue };
            let Some(named) = by_name.get(&l.name.name).cloned() else {
                diagnostics.push(Located { file: *file, diagnostic: Diagnostic::with_rule(DiagnosticRule::Resolution, l.name.span, format!("`{}` is not declared; a lowering implements a declared function contract", l.name.name)) });
                continue;
            };
            let target = l.target.name.clone();
            let Some(target) = BackendName::parse(&target) else {
                diagnostics.push(Located {
                    file: *file,
                    diagnostic: Diagnostic::with_rule(
                        DiagnosticRule::Resolution,
                        l.target.span,
                        format!("`{target}` is not a known target"),
                    ),
                });
                continue;
            };
            if !target.compiles_planned_code() {
                diagnostics.push(Located {
                    file: *file,
                    diagnostic: Diagnostic::with_rule(
                        DiagnosticRule::Resolution,
                        l.target.span,
                        format!(
                            "`{}` runs only native implementations; a lowering needs a compiler target (write `native {} for {}` instead)",
                            target.as_str(),
                            l.name.name,
                            target.as_str()
                        ),
                    ),
                });
                continue;
            }
            let kind = DefKind::Lower { target };
            let requires = match requirements(&l.requires, Some(&l.target.name)) {
                Ok(requires) => requires,
                Err(found) => {
                    diagnostics.extend(found.into_iter().map(|diagnostic| Located {
                        file: *file,
                        diagnostic,
                    }));
                    continue;
                }
            };
            let body = &l.body;
            let mut attach: Vec<(usize, Sig, Vec<(String, Elem)>)> = Vec::new();
            {
                let sig = match signature_of(&l.name.name, &l.signature, &l.predicates, &l.body) {
                    Ok(sig) => sig,
                    Err(diagnostic) => {
                        diagnostics.push(Located {
                            file: *file,
                            diagnostic,
                        });
                        continue;
                    }
                };
                let matching: Vec<(usize, usize)> = named
                    .iter()
                    .filter_map(|family| {
                        families[*family]
                            .bodies
                            .iter()
                            .map(|id| id.index())
                            .find(|member| {
                                matches!(declared[*member].kind, DefKind::Body)
                                    && structures_overlap(&declared[*member].sig, &sig)
                            })
                            .map(|member| (*family, member))
                    })
                    .collect();
                match matching.as_slice() {
                        [] => diagnostics.push(Located { file: *file, diagnostic: Diagnostic::with_rule(DiagnosticRule::Resolution, l.name.span, format!("no definition of `{}` has this parameter structure (kinds, ranks, element types); a lowering restates the contract it implements", l.name.name)) }),
                        [(family, member)] => {
                            let contract = &declared[*member];
                            if let Some(message) = contract_mismatch(&contract.sig, &sig) {
                                diagnostics.push(Located { file: *file, diagnostic: Diagnostic::with_rule(DiagnosticRule::CallContract, l.name.span, message) });
                            }
                            let bindings = elem_bindings(&contract.sig, &sig);
                            attach.push((*family, sig, bindings));
                        }
                        _ => diagnostics.push(Located { file: *file, diagnostic: Diagnostic::with_rule(DiagnosticRule::Resolution, l.name.span, format!("this lowering overlaps several disjoint contract families of `{}`; restate one family's parameter structure", l.name.name)) }),
                    }
            }
            for (family, sig, elem_bindings) in attach {
                families[family].lowerings.push(FunctionId::new(
                    program,
                    u32::try_from(declared.len())
                        .expect("module has more than u32::MAX definitions"),
                ));
                declared.push(Declared {
                    sig,
                    kind: kind.clone(),
                    requires: requires.clone(),
                    family: FamilyId::new(
                        program,
                        u32::try_from(family).expect("module has more than u32::MAX families"),
                    ),
                    elem_bindings,
                    body,
                    declaration: decl,
                    file: *file,
                    span: l.span,
                    name_span: l.name.span,
                });
            }
        }
    }
    let call_graph = NameCallGraph::new(&declared, &families, &by_name);
    Resolved {
        declared,
        families,
        by_name,
        call_graph,
    }
}
