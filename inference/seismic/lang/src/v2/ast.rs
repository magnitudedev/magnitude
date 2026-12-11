//! Seismic v2 surface AST (final cohesive surface syntax).
//!
//! Represents modules, kind-grouped staged generics (`<dim ...; const ...; T: Bound>`),
//! declarative `repr` blocks, niche enums, ring payload structs, shape-first tensor
//! types (`&[Shape] Elem @ Layout`, `&mut [Shape] Elem`, owned `[Shape] Elem`),
//! `Ring`/`Lease` with token-receiver async methods, unified `[OpHeader] for pat in domain`
//! loops (`for`, `par for`, `contract for`, `reduce`, `reduce_by_index`, `scan`,
//! `stream for`), `publish`, unified `exact` floors, and semantic casts.

use crate::span::Span;
use crate::types::DType;

use super::lexer::{FloatSuffix, IntSuffix};
use super::types::{CollectiveOp, LeaseState, MemoryScope};

#[derive(Clone, Debug, PartialEq)]
pub struct ModuleAst {
    pub items: Vec<Item>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Item {
    Enum(EnumDecl),
    Struct(StructDecl),
    Const(ConstDecl),
    Repr(ReprDecl),
    Fn(FnDecl),
}

#[derive(Clone, Debug, PartialEq)]
pub struct ReprDecl {
    pub name: String,
    pub bound: Option<ReprBoundAst>,
    pub group: Option<u32>,
    pub planes: Vec<ReprPlaneAst>,
    pub methods: Vec<FnDecl>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ReprPlaneAst {
    pub name: String,
    pub ty: TypeExpr,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EnumDecl {
    pub name: String,
    pub staged_params: Vec<StagedParamAst>,
    pub variants: Vec<VariantAst>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub struct VariantAst {
    pub name: String,
    pub payload: Option<TypeExpr>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StructDecl {
    pub name: String,
    pub staged_params: Vec<StagedParamAst>,
    pub fields: Vec<FieldAst>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FieldAst {
    pub name: String,
    pub ty: TypeExpr,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConstDecl {
    pub name: String,
    pub ty: TypeExpr,
    pub value: Expr,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FnDecl {
    pub is_exact: bool,
    pub name: String,
    pub staged_params: Vec<StagedParamAst>,
    pub params: Vec<ParamAst>,
    pub return_spec: Option<ReturnSpec>,
    pub where_predicates: Vec<Expr>,
    pub body: Block,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub enum StagedParamAst {
    Dim {
        name: String,
        span: Span,
    },
    Const {
        name: String,
        ty: ConstTypeAst,
        span: Span,
    },
    Repr {
        name: String,
        bound: Option<ReprBoundAst>,
        span: Span,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReprBoundAst {
    Repr,
    Numeric,
    Float,
    MultiPlane,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConstTypeAst {
    Bool,
    I32,
    U32,
    U64,
    F32,
    Named(String),
    Option(Box<ConstTypeAst>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamModifier {
    None,
    Witness,
    Exact,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ParamAst {
    pub modifier: ParamModifier,
    pub name: String,
    pub ty: TypeExpr,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ReturnSpec {
    Single {
        is_exact: bool,
        ty: TypeExpr,
    },
    Tuple(Vec<(bool, TypeExpr)>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewModifier {
    Shared,
    Mut,
}

#[derive(Clone, Debug, PartialEq)]
pub enum LayoutAttrAst {
    Slab(Box<Expr>),
    Paged(Option<Box<Expr>>),
}

#[derive(Clone, Debug, PartialEq)]
pub enum GenericArgAst {
    Type(TypeExpr),
    Expr(Expr),
    Wildcard,
}

#[derive(Clone, Debug, PartialEq)]
pub enum TypeExpr {
    Scalar(DType),
    /// Borrowed shape-first tensor view: `&[M, K] A`, `&mut [T, KV, W] K @ Slab(slab_rows)`.
    ViewRef {
        modifier: ViewModifier,
        shape: Vec<Expr>,
        elem: Box<TypeExpr>,
        layout: Option<LayoutAttrAst>,
    },
    /// Owned shape-first tensor value: `[W] f32`, `[W, W] f32`, `[O, H] A`.
    Shaped {
        shape: Vec<Expr>,
        elem: Box<TypeExpr>,
    },
    RingRef {
        flight: Box<Expr>,
        lanes: Box<Expr>,
        payload: Box<TypeExpr>,
    },
    Lease {
        payload: Box<TypeExpr>,
        state: LeaseState,
    },
    Index {
        bound: Box<Expr>,
    },
    Range {
        bound: Box<Expr>,
    },
    Option(Box<TypeExpr>),
    Tuple(Vec<TypeExpr>),
    Named {
        name: String,
        args: Vec<GenericArgAst>,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    pub is_exact: bool,
    pub stmts: Vec<Stmt>,
    pub tail: Option<Box<Expr>>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Stmt {
    Let {
        is_exact: bool,
        pat: Pat,
        ty: Option<TypeExpr>,
        value: Expr,
        span: Span,
    },
    Assign {
        target: Expr,
        value: Expr,
        span: Span,
    },
    /// Scatter-contribution statement permitted only inside `reduce_by_index` blocks.
    IntoAssign {
        value: Expr,
        target: Expr,
        span: Span,
    },
    ParFor {
        pat: Pat,
        domain: Expr,
        body: Block,
        span: Span,
    },
    SeqFor {
        pat: Pat,
        domain: Expr,
        body: Block,
        span: Span,
    },
    ReduceByIndex {
        law: LawExpr,
        pat: Pat,
        domain: Expr,
        body: Block,
        span: Span,
    },
    Publish {
        targets: Vec<String>,
        span: Span,
    },
    /// First-class multi-GPU / multi-rank collective communication statement:
    /// `collective all_reduce(sum, src, dst, scope = multi_gpu);`
    /// `collective send_recv(src, dst, peer = r, scope = multi_gpu);`
    Collective {
        op: CollectiveOp,
        src: String,
        dst: String,
        peer_rank: Option<Expr>,
        scope: MemoryScope,
        is_exact: bool,
        span: Span,
    },
    Return {
        value: Option<Expr>,
        span: Span,
    },
    Expr {
        expr: Expr,
        has_semi: bool,
        span: Span,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub enum Pat {
    Ident(String, Span),
    Wildcard(Span),
    Tuple(Vec<Pat>, Span),
    Some(Box<Pat>, Span),
    None(Span),
    /// Enum variant pattern: `ExpertSlot::Tier(tr)` or `PeekStatus::Answered { staged, followed }` or `Ready(r)`.
    Variant {
        path: Vec<String>,
        fields: VariantPatFields,
        span: Span,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub enum VariantPatFields {
    Unit,
    Tuple(Vec<Pat>),
    Struct(Vec<(String, Option<Pat>)>),
}

#[derive(Clone, Debug, PartialEq)]
pub enum LawExpr {
    Named {
        name: String,
        args: Vec<Expr>,
        span: Span,
    },
    Product {
        fields: Vec<(String, LawExpr)>,
        span: Span,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct PruneClause {
    pub rule_name: String,
    pub args: Vec<Expr>,
    pub span: Span,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Not,
    RefMut,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

#[derive(Clone, Debug, PartialEq)]
pub enum IndexArg {
    Expr(Expr),
    FullSlice,
    RangeSlice(Expr, Expr),
}

#[derive(Clone, Debug, PartialEq)]
pub struct MatchArm {
    pub pat: Pat,
    pub body: Expr,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ExprKind {
    IntLit(u64, IntSuffix),
    FloatLit(String, FloatSuffix),
    BoolLit(bool),
    Inf,
    Ident(String),
    Path(Vec<String>),
    StructLit {
        name: String,
        fields: Vec<(String, Option<Expr>)>,
    },
    Tuple(Vec<Expr>),
    Unary {
        op: UnaryOp,
        expr: Box<Expr>,
    },
    Binary {
        op: BinaryOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Range {
        start: Box<Expr>,
        end: Box<Expr>,
    },
    Call {
        callee: Box<Expr>,
        type_args: Vec<GenericArgAst>,
        args: Vec<Expr>,
    },
    MethodCall {
        receiver: Box<Expr>,
        method: String,
        args: Vec<Expr>,
    },
    Field {
        receiver: Box<Expr>,
        field: String,
    },
    Index {
        receiver: Box<Expr>,
        indices: Vec<IndexArg>,
    },
    Block(Block),
    If {
        cond: Box<Expr>,
        then_branch: Block,
        else_branch: Option<Box<Expr>>,
    },
    IfLet {
        pat: Pat,
        scrutinee: Box<Expr>,
        then_branch: Block,
        else_branch: Option<Box<Expr>>,
    },
    Match {
        scrutinee: Box<Expr>,
        arms: Vec<MatchArm>,
    },
    ParFor {
        pat: Pat,
        domain: Box<Expr>,
        body: Block,
    },
    /// `stream for item in ticket { ... }`
    StreamFor {
        pat: Pat,
        domain: Box<Expr>,
        body: Block,
    },
    Reduce {
        law: LawExpr,
        prune: Option<PruneClause>,
        pat: Pat,
        domain: Box<Expr>,
        body: Block,
    },
    Scan {
        recurrence: String,
        init: Box<Expr>,
        pat: Pat,
        domain: Box<Expr>,
        body: Block,
    },
    Contract {
        pat: Pat,
        domain: Box<Expr>,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
}
