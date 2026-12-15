//! Seismic surface AST (final cohesive surface syntax).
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
    Native(NativeDecl),
}

/// An explicit implementation of a declared function for one target.
#[derive(Clone, Debug, PartialEq)]
pub struct NativeDecl {
    pub entry: String,
    pub backend: String,
    pub source_path: String,
    pub launches: Vec<NativeLaunchDecl>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub struct NativeLaunchDecl {
    pub kernel: String,
    pub groups: [Expr; 3],
    pub group_extent: [Expr; 3],
    pub shared_bytes: Option<Expr>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpannedIdent {
    pub name: String,
    pub span: Span,
}

/// Sub-byte integer, narrow integer, and minifloat element types for packed `repr` planes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PackedElemType {
    U1,
    U2,
    U3,
    U4,
    U5,
    U6,
    I4,
    I8,
    U8,
    U16,
    E2M1,
    E4M3,
    UE4M3,
    E8M0,
}

impl PackedElemType {
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "u1" => Self::U1,
            "u2" => Self::U2,
            "u3" => Self::U3,
            "u4" => Self::U4,
            "u5" => Self::U5,
            "u6" => Self::U6,
            "i4" => Self::I4,
            "i8" => Self::I8,
            "u8" => Self::U8,
            "u16" => Self::U16,
            "e2m1" => Self::E2M1,
            "e4m3" => Self::E4M3,
            "ue4m3" => Self::UE4M3,
            "e8m0" => Self::E8M0,
            _ => return None,
        })
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::U1 => "u1",
            Self::U2 => "u2",
            Self::U3 => "u3",
            Self::U4 => "u4",
            Self::U5 => "u5",
            Self::U6 => "u6",
            Self::I4 => "i4",
            Self::I8 => "i8",
            Self::U8 => "u8",
            Self::U16 => "u16",
            Self::E2M1 => "e2m1",
            Self::E4M3 => "e4m3",
            Self::UE4M3 => "ue4m3",
            Self::E8M0 => "e8m0",
        }
    }

    pub const fn bits(self) -> u32 {
        match self {
            Self::U1 => 1,
            Self::U2 => 2,
            Self::U3 => 3,
            Self::U4 | Self::I4 | Self::E2M1 => 4,
            Self::U5 => 5,
            Self::U6 => 6,
            Self::I8 | Self::U8 | Self::E4M3 | Self::UE4M3 | Self::E8M0 => 8,
            Self::U16 => 16,
        }
    }

    pub const fn is_float(self) -> bool {
        matches!(self, Self::E2M1 | Self::E4M3 | Self::UE4M3 | Self::E8M0)
    }

    pub const fn is_int(self) -> bool {
        !self.is_float()
    }
}

/// Grouping scope of a plane inside a declarative `repr`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PlaneScope {
    /// Per logical element (`@elem`).
    Elem,
    /// Per sub-block (`@sub`).
    Sub,
    /// Per super-block (`@super`).
    Super,
    /// Carried inside grid entry high bits in row layouts (`@carried`).
    Carried,
}

impl PlaneScope {
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "elem" => Self::Elem,
            "sub" => Self::Sub,
            "super" => Self::Super,
            "carried" => Self::Carried,
            _ => return None,
        })
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Elem => "elem",
            Self::Sub => "sub",
            Self::Super => "super",
            Self::Carried => "carried",
        }
    }
}

/// Sign-bit encoding for an IQ vector grid declaration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GridSignsAst {
    Parity7,
    Explicit8,
    None,
}

impl GridSignsAst {
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "parity7" => Self::Parity7,
            "explicit8" => Self::Explicit8,
            "none" => Self::None,
            _ => return None,
        })
    }
}

/// Physical storage layout of a packed representation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReprLayoutKind {
    Packet,
    Rows16,
    Rows8,
    Mma16,
    Rows32,
}

impl ReprLayoutKind {
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "packet" => Self::Packet,
            "rows16" => Self::Rows16,
            "rows8" => Self::Rows8,
            "mma16" => Self::Mma16,
            "rows32" => Self::Rows32,
            _ => return None,
        })
    }
}

/// Activation operand recipe for matrix products over a packed weight representation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReprOperandKind {
    Rounded,
    Nvfp4Rows,
    Nvfp4FourOverSixMae,
    Mxfp8Rows,
}

impl ReprOperandKind {
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "rounded" => Self::Rounded,
            "nvfp4_rows" => Self::Nvfp4Rows,
            "nvfp4_four_over_six_mae" => Self::Nvfp4FourOverSixMae,
            "mxfp8_rows" => Self::Mxfp8Rows,
            _ => return None,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReprLutAst {
    pub name: String,
    pub table_ref: String,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReprGridAst {
    pub name: String,
    pub table_ref: String,
    pub lanes: u32,
    pub signs: GridSignsAst,
    pub has_delta: bool,
    pub delta_shift: Option<u32>,
    pub entry_bits: Option<u32>,
    pub span: Span,
}

/// Companion scale-grid tile specification on an external wire format (`1x32`, `32x32`, `128x128`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WireGridPlanesAst {
    pub rows: u32,
    pub cols: u32,
    pub scale: Option<String>,
    pub span: Span,
}

/// Piecewise entry-index segment in a wire bit-route expression.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BitRouteSegment {
    pub from: u32,
    pub route: BitRouteExpr,
    pub span: Span,
}

/// Declarative bit-routing expression mapping external wire packet bits to a resident plane.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BitRouteExpr {
    /// Contiguous run of `bits`-wide entries starting at bit `base`.
    Run { base: u32, bits: u32, span: Span },
    /// ggml low/high split: every `span_elems` values in `span_elems * bits / 8` bytes.
    Split {
        base: u32,
        bits: u32,
        span_elems: u32,
        span: Span,
    },
    /// One `bits`-wide entry every `stride` bits from bit `base`.
    Strided {
        base: u32,
        bits: u32,
        stride: u32,
        span: Span,
    },
    /// Groups of `per` entries `step` bits apart, a group every `stride` bits from `base`.
    Grouped {
        base: u32,
        bits: u32,
        per: u32,
        step: u32,
        stride: u32,
        span: Span,
    },
    /// Entries tiled by 2D mixed-radix `(extent, stride)` dimensions from bit `base`.
    Tiled {
        base: u32,
        bits: u32,
        dims: [(u32, u32); 2],
        span: Span,
    },
    /// Bit-part concatenation (low-order part first): `p0 | p1 | ...`.
    Concat {
        parts: Vec<BitRouteExpr>,
        span: Span,
    },
    /// Piecewise segments by entry index (`0.. => ..., 8.. => ...`).
    Segments {
        segments: Vec<BitRouteSegment>,
        span: Span,
    },
    /// Canonical Q4_K / Q5_K 2-segment 6-bit scale/min split (`K_SCALES`).
    KScales { span: Span },
    /// Binary16 value assembled from bit parts and scaled by `2^exponent`.
    F16 {
        parts: Box<BitRouteExpr>,
        exponent: i32,
        span: Span,
    },
    /// Lookup table repack (e.g. `e2m1_pos_zero`).
    Lookup {
        table: String,
        part: Box<BitRouteExpr>,
        span: Span,
    },
    /// Base-3 ternary digit unpack (`TQ1_DIGITS`) starting at `byte`.
    Tq1Digits { byte: u32, span: Span },
}

impl BitRouteExpr {
    pub fn span(&self) -> Span {
        match self {
            Self::Run { span, .. }
            | Self::Split { span, .. }
            | Self::Strided { span, .. }
            | Self::Grouped { span, .. }
            | Self::Tiled { span, .. }
            | Self::Concat { span, .. }
            | Self::Segments { span, .. }
            | Self::KScales { span }
            | Self::F16 { span, .. }
            | Self::Lookup { span, .. }
            | Self::Tq1Digits { span, .. } => *span,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WireRouteAst {
    pub plane: String,
    pub route: BitRouteExpr,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReprWireAst {
    pub name: String,
    pub packet_bytes: u32,
    pub grid_planes: Option<WireGridPlanesAst>,
    pub routes: Vec<WireRouteAst>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ReprDecl {
    pub name: String,
    pub bound: Option<ReprBoundAst>,
    pub group: Option<u32>,
    pub super_block: Option<u32>,
    pub sub_block: Option<u32>,
    pub planes: Vec<ReprPlaneAst>,
    pub luts: Vec<ReprLutAst>,
    pub grids: Vec<ReprGridAst>,
    pub wires: Vec<ReprWireAst>,
    pub layouts: Option<Vec<SpannedIdent>>,
    pub operands: Option<Vec<SpannedIdent>>,
    pub methods: Vec<FnDecl>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ReprPlaneAst {
    pub name: String,
    pub ty: TypeExpr,
    pub scope: Option<PlaneScope>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EnumDecl {
    pub name: String,
    pub staged_params: Vec<StagedParamAst>,
    pub variants: Vec<VariantAst>,
    pub span: Span,
}

impl EnumDecl {
    /// Payload-free enums store the declaration ordinal. When a payload
    /// occupies the low codes, unit variants instead count down from MAX.
    pub fn unit_code(&self, index: usize) -> Option<u32> {
        let variant = self.variants.get(index)?;
        if variant.payload.is_some() {
            return None;
        }
        let code = if self.has_payload() {
            let preceding = self.variants[..index].iter().filter(|v| v.payload.is_none()).count();
            u32::MAX - u32::try_from(preceding).expect("too many enum variants")
        } else {
            u32::try_from(index).expect("too many enum variants")
        };
        Some(code)
    }

    pub fn has_payload(&self) -> bool {
        self.variants.iter().any(|v| v.payload.is_some())
    }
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
    PackedElem(PackedElemType),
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

pub use crate::syntax::ast::BinaryOp;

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
