//! Seismic v2 static checker:
//! - Real scoped symbol table & expression typechecker across all module items
//!   (`enum`, `struct`, `const`, `repr` + `repr` methods, `fn`, `where` clauses)
//! - Exact symbolic dimension evaluation (`eval_dim_expr` with staged `const` dims)
//! - Positive `par for` injectivity proof & structural `WriteGranularity` checking
//! - Strict linear `Lease<P, InFlight | Ready | Draining>` & `AwaitOutcome` typestate dataflow
//! - `PruneRule::GumbelPhiloxUpperBound` structural candidate certification
//! - Zero-semantic `witness` enforcement
//! - `ExactFloorSet`, `WitnessMeta`, `EntryDomain`, and `BindObligation` derivation

use std::collections::{BTreeMap, BTreeSet};

use crate::entry::TensorAccess;
use crate::expr::{
    BoolExpr, CmpOp, ExprArena, NatExpr, ScalarArgument, ScalarComponent, SymbolId, SymbolSort,
};
use crate::ids::{DimensionId, ParameterId, SchemaId};
use crate::precision::ObservableTarget;
use crate::registry::{self, RepresentationInfo, RepresentationKind};
use crate::span::Span;
use crate::types::DType;

use super::ast::*;
use super::channel::{
    ChannelAbiV2, ChannelPlaneAbi, CHANNEL_ABI_VERSION, CHANNEL_HEADER_ALIGN_BYTES,
};
use super::contract::BindObligation;
use super::lexer::{FloatSuffix, IntSuffix};
use super::types::*;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CheckError {
    DuplicateDeclaration {
        name: String,
        span: Span,
    },
    UnknownType {
        name: String,
        span: Span,
    },
    UnknownIdent {
        name: String,
        span: Span,
    },
    TypeMismatch {
        expected: String,
        found: String,
        span: Span,
    },
    InvalidBinaryOp {
        op: String,
        lhs: String,
        rhs: String,
        span: Span,
    },
    InvalidUnaryOp {
        op: String,
        operand: String,
        span: Span,
    },
    InvalidIndexRank {
        view: String,
        expected: usize,
        found: usize,
        span: Span,
    },
    UnknownField {
        ty: String,
        field: String,
        span: Span,
    },
    UnknownMethod {
        ty: String,
        method: String,
        span: Span,
    },
    InvalidDimExpr {
        detail: String,
        span: Span,
    },
    NonUniqueParWrite {
        view: String,
        index_source: String,
        span: Span,
    },
    NonInjectiveParWrite {
        view: String,
        detail: String,
        span: Span,
    },
    SubGranularityParWrite {
        view: String,
        axis: usize,
        required_granule: u32,
        span: Span,
    },
    ImmutableViewWrite {
        view: String,
        span: Span,
    },
    IntoAssignOutsideReduceByIndex {
        span: Span,
    },
    LeakedLease {
        name: String,
        payload: String,
        state: LeaseState,
        span: Span,
    },
    UseAfterConsumeLease {
        name: String,
        span: Span,
    },
    InvalidLeaseState {
        name: String,
        expected: LeaseState,
        found: LeaseState,
        span: Span,
    },
    LinearShadowing {
        name: String,
        span: Span,
    },
    LinearConsumedInLoop {
        name: String,
        span: Span,
    },
    LinearDropped {
        detail: String,
        span: Span,
    },
    RingPayloadMismatch {
        ring: String,
        expected_payload: String,
        found_payload: String,
        span: Span,
    },
    PayloadViewOutsideReadyArm {
        lease: String,
        state: LeaseState,
        span: Span,
    },
    PeekHasNoPayloadRights {
        name: String,
        span: Span,
    },
    NonExhaustiveAwaitMatch {
        missing: Vec<&'static str>,
        span: Span,
    },
    InconsistentBranchLeaseState {
        name: String,
        span: Span,
    },
    UncertifiedPruneScore {
        rule: String,
        detail: String,
        span: Span,
    },
    WitnessUsedInSemantics {
        name: String,
        span: Span,
    },
    InvalidRingCall {
        method: String,
        detail: String,
        span: Span,
    },
    InvalidCollective {
        detail: String,
        span: Span,
    },
}

impl std::fmt::Display for CheckError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DuplicateDeclaration { name, span } => {
                write!(f, "duplicate declaration `{name}` at {span:?}")
            }
            Self::UnknownType { name, span } => write!(f, "unknown type `{name}` at {span:?}"),
            Self::UnknownIdent { name, span } => {
                write!(f, "unknown identifier `{name}` at {span:?}")
            }
            Self::TypeMismatch {
                expected,
                found,
                span,
            } => write!(
                f,
                "type mismatch at {span:?}: expected `{expected}`, found `{found}`"
            ),
            Self::InvalidBinaryOp {
                op,
                lhs,
                rhs,
                span,
            } => write!(
                f,
                "invalid binary operator `{op}` on `{lhs}` and `{rhs}` at {span:?}"
            ),
            Self::InvalidUnaryOp { op, operand, span } => {
                write!(f, "invalid unary operator `{op}` on `{operand}` at {span:?}")
            }
            Self::InvalidIndexRank {
                view,
                expected,
                found,
                span,
            } => write!(
                f,
                "index rank mismatch on `{view}` at {span:?}: expected {expected} indices, found {found}"
            ),
            Self::UnknownField { ty, field, span } => {
                write!(f, "unknown field `{field}` on type `{ty}` at {span:?}")
            }
            Self::UnknownMethod { ty, method, span } => {
                write!(f, "unknown method `{method}` on type `{ty}` at {span:?}")
            }
            Self::InvalidDimExpr { detail, span } => {
                write!(f, "invalid dimension expression at {span:?}: {detail}")
            }
            Self::NonUniqueParWrite {
                view,
                index_source,
                span,
            } => write!(
                f,
                "non-injective indirect write to `{view}` through non-unique `{index_source}` inside `par for` at {span:?}"
            ),
            Self::NonInjectiveParWrite { view, detail, span } => write!(
                f,
                "non-injective parallel write to `{view}` inside `par for` at {span:?}: {detail}"
            ),
            Self::SubGranularityParWrite {
                view,
                axis,
                required_granule,
                span,
            } => write!(
                f,
                "sub-granularity parallel write to packed view `{view}` on axis {axis} (requires granule {required_granule}) at {span:?}"
            ),
            Self::ImmutableViewWrite { view, span } => {
                write!(f, "cannot write to non-`&mut` view `{view}` at {span:?}")
            }
            Self::IntoAssignOutsideReduceByIndex { span } => {
                write!(
                    f,
                    "`into` scatter-assignment is only permitted inside `reduce_by_index` at {span:?}"
                )
            }
            Self::LeakedLease {
                name,
                payload,
                state,
                span,
            } => write!(
                f,
                "linear lease `{name}: Lease<{payload}, {state:?}>` was not consumed before exit at {span:?}"
            ),
            Self::UseAfterConsumeLease { name, span } => {
                write!(f, "linear lease `{name}` already consumed at {span:?}")
            }
            Self::InvalidLeaseState {
                name,
                expected,
                found,
                span,
            } => write!(
                f,
                "lease `{name}` has state `{found:?}`, expected `{expected:?}` at {span:?}"
            ),
            Self::LinearShadowing { name, span } => {
                write!(
                    f,
                    "cannot shadow live linear binding `{name}` at {span:?}"
                )
            }
            Self::LinearConsumedInLoop { name, span } => {
                write!(
                    f,
                    "cannot consume outer linear binding `{name}` inside a loop at {span:?}"
                )
            }
            Self::LinearDropped { detail, span } => {
                write!(f, "linear value dropped without being consumed at {span:?}: {detail}")
            }
            Self::RingPayloadMismatch {
                ring,
                expected_payload,
                found_payload,
                span,
            } => write!(
                f,
                "cross-ring payload mismatch on `{ring}`: ring expects `{expected_payload}`, but lease carries `{found_payload}` at {span:?}"
            ),
            Self::PayloadViewOutsideReadyArm { lease, state, span } => write!(
                f,
                "cannot project payload `.view()`/`.views()` from lease `{lease}` in state `{state:?}` (only allowed inside `Ready` arm) at {span:?}"
            ),
            Self::PeekHasNoPayloadRights { name, span } => write!(
                f,
                "`ring.peek` status `{name}` grants zero payload rights; cannot call `.view()`/`.views()` at {span:?}"
            ),
            Self::NonExhaustiveAwaitMatch { missing, span } => write!(
                f,
                "non-exhaustive `await`/`stream` match at {span:?}: missing arm(s) {}",
                missing.join(", ")
            ),
            Self::InconsistentBranchLeaseState { name, span } => write!(
                f,
                "branch arms disagree on consumption of linear lease `{name}` at {span:?}"
            ),
            Self::UncertifiedPruneScore { rule, detail, span } => write!(
                f,
                "prune rule `{rule}` rejected uncertified score at {span:?}: {detail}"
            ),
            Self::WitnessUsedInSemantics { name, span } => write!(
                f,
                "`witness` parameter `{name}` may not be used in numerical expressions at {span:?}"
            ),
            Self::InvalidRingCall {
                method,
                detail,
                span,
            } => write!(f, "invalid ring call `.{method}` at {span:?}: {detail}"),
            Self::InvalidCollective { detail, span } => {
                write!(f, "invalid collective at {span:?}: {detail}")
            }
        }
    }
}

impl std::error::Error for CheckError {}

/// A typechecked Seismic v2 module containing all checked entries and declarations.
#[derive(Debug)]
pub struct CheckedModuleV2 {
    pub source: String,
    pub enums: BTreeMap<String, EnumDecl>,
    pub structs: BTreeMap<String, StructDecl>,
    pub consts: BTreeMap<String, ConstDecl>,
    pub reprs: BTreeMap<String, ReprDecl>,
    pub entries: BTreeMap<String, CheckedEntryV2>,
}

/// One typechecked, borrow-/disjointness-/linearity-verified v2 entry ready for monomorphization.
#[derive(Debug)]
pub struct CheckedEntryV2 {
    pub decl: FnDecl,
    #[allow(dead_code)]
    pub(crate) schema_id: SchemaId,
    pub staged_params: Vec<StagedParam>,
    pub dimensions: Vec<crate::entry::Dimension>,
    pub parameters: Vec<ParameterV2>,
    pub bind_obligations: Vec<BindObligation>,
    pub exact_floors: ExactFloorSet,
    pub witnesses: Vec<WitnessMeta>,
    pub optional_ports: Vec<String>,
    pub arena: std::sync::Arc<ExprArena>,
    pub(crate) true_pred: BoolExpr,
    /// Maps each `View` parameter whose element type is a staged repr parameter to that repr's name.
    pub(crate) param_repr_names: BTreeMap<ParameterId, String>,
    /// Pre-lowered return specs (using `arena` `NatExpr`s) for populating `CallSchemaV2::results`.
    pub(crate) result_specs: Vec<CheckedResultSpec>,
}

#[derive(Clone, Debug)]
pub(crate) enum CheckedResultSpec {
    Tensor {
        elem: TypeExpr,
        axes: Vec<NatExpr>,
    },
    Scalar(DType),
    Index {
        bound: NatExpr,
    },
    Range {
        bound: NatExpr,
    },
}

pub fn check_module(source: &str, module: &ModuleAst) -> Result<CheckedModuleV2, CheckError> {
    let mut enums = BTreeMap::new();
    let mut structs = BTreeMap::new();
    let mut consts = BTreeMap::new();
    let mut reprs = BTreeMap::new();
    let mut fns = Vec::new();
    let mut fn_sigs: BTreeMap<String, FnDecl> = BTreeMap::new();

    for item in &module.items {
        match item {
            Item::Enum(e) => {
                if enums.insert(e.name.clone(), e.clone()).is_some() {
                    return Err(CheckError::DuplicateDeclaration {
                        name: e.name.clone(),
                        span: e.span,
                    });
                }
            }
            Item::Struct(s) => {
                if structs.insert(s.name.clone(), s.clone()).is_some() {
                    return Err(CheckError::DuplicateDeclaration {
                        name: s.name.clone(),
                        span: s.span,
                    });
                }
            }
            Item::Const(c) => {
                if consts.insert(c.name.clone(), c.clone()).is_some() {
                    return Err(CheckError::DuplicateDeclaration {
                        name: c.name.clone(),
                        span: c.span,
                    });
                }
            }
            Item::Repr(r) => {
                if reprs.insert(r.name.clone(), r.clone()).is_some() {
                    return Err(CheckError::DuplicateDeclaration {
                        name: r.name.clone(),
                        span: r.span,
                    });
                }
            }
            Item::Fn(f) => {
                if fn_sigs.insert(f.name.clone(), f.clone()).is_some() {
                    return Err(CheckError::DuplicateDeclaration {
                        name: f.name.clone(),
                        span: f.span,
                    });
                }
                fns.push(f.clone());
            }
        }
    }

    // 1. Validate all EnumDecls
    for edecl in enums.values() {
        check_enum_decl(edecl, &enums, &structs, &reprs, &consts)?;
    }
    // 2. Validate all StructDecls
    for sdecl in structs.values() {
        check_struct_decl(sdecl, &enums, &structs, &reprs, &consts)?;
    }
    // 3. Validate all ConstDecls
    for cdecl in consts.values() {
        check_const_decl(cdecl, &enums, &structs, &reprs, &consts, &fn_sigs)?;
    }
    // 4. Validate all ReprDecls and their methods
    for rdecl in reprs.values() {
        check_repr_decl(rdecl, &enums, &structs, &reprs, &consts, &fn_sigs)?;
    }

    // 5. Validate all FnDecls
    let mut entries = BTreeMap::new();
    for f in fns {
        let checked = check_fn(&f, &enums, &structs, &reprs, &consts, &fn_sigs, None)?;
        entries.insert(f.name.clone(), checked);
    }

    Ok(CheckedModuleV2 {
        source: source.to_owned(),
        enums,
        structs,
        consts,
        reprs,
        entries,
    })
}

// ---------------------------------------------------------------------------
// Internal type representation for the scoped expression typechecker
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
enum Ty {
    Scalar(DType),
    /// Unsuffixed integer literal: unifies with `i32`, `u32`, `u64`, `Index`.
    IntLit,
    /// Unsuffixed float literal: unifies with `f16`, `bf16`, `f32`, `Float` reprs.
    FloatLit,
    /// Repr parameter or declared repr.
    Repr {
        name: String,
        bound: Option<ReprBoundAst>,
    },
    /// Shaped tensor or borrowed view.
    Tensor {
        rank: usize,
        elem: Box<Ty>,
        is_mut: bool,
    },
    Index,
    Range,
    Option(Box<Ty>),
    Tuple(Vec<Ty>),
    Struct {
        name: String,
    },
    Enum {
        name: String,
    },
    Ring {
        payload: String,
    },
    Lease {
        payload: String,
        state: LeaseState,
    },
    AwaitOutcome {
        payload: String,
    },
    PeekStatus,
    StreamItem {
        payload: String,
    },
    ChainItem {
        left: Box<Ty>,
        right: Box<Ty>,
    },
    Domain(Box<Ty>),
    PruneCandidate,
    TopKEntry,
    Zeros,
    Unit,
    Never,
    /// Opaque type returned by external/untyped helper intrinsics (never used for undeclared idents).
    Opaque,
}

impl Ty {
    fn display_name(&self) -> String {
        match self {
            Self::Scalar(dt) => dt.name().to_owned(),
            Self::IntLit => "{int}".into(),
            Self::FloatLit => "{float}".into(),
            Self::Repr { name, .. } => name.clone(),
            Self::Tensor { rank, elem, is_mut } => {
                let m = if *is_mut { "&mut " } else { "" };
                format!("{m}[rank={rank}] {}", elem.display_name())
            }
            Self::Index => "Index".into(),
            Self::Range => "Range".into(),
            Self::Option(inner) => format!("Option<{}>", inner.display_name()),
            Self::Tuple(ts) => {
                let inner: Vec<_> = ts.iter().map(Self::display_name).collect();
                format!("({})", inner.join(", "))
            }
            Self::Struct { name } | Self::Enum { name } => name.clone(),
            Self::Ring { payload } => format!("&Ring<{payload}>"),
            Self::Lease { payload, state } => format!("Lease<{payload}, {state:?}>"),
            Self::AwaitOutcome { payload } => format!("AwaitOutcome<{payload}>"),
            Self::PeekStatus => "PeekStatus".into(),
            Self::StreamItem { payload } => format!("StreamItem<{payload}>"),
            Self::ChainItem { left, right } => {
                format!("Chain<{}, {}>", left.display_name(), right.display_name())
            }
            Self::Domain(e) => format!("Domain<{}>", e.display_name()),
            Self::PruneCandidate => "PruneCandidate".into(),
            Self::TopKEntry => "TopKEntry".into(),
            Self::Zeros => "zeros".into(),
            Self::Unit => "()".into(),
            Self::Never => "!".into(),
            Self::Opaque => "<opaque>".into(),
        }
    }

    fn is_bool(&self) -> bool {
        matches!(self, Self::Scalar(DType::Bool))
    }

    fn is_integer_like(&self) -> bool {
        matches!(
            self,
            Self::Scalar(DType::I32 | DType::U32 | DType::U64)
                | Self::IntLit
                | Self::Index
                | Self::Opaque
        )
    }

    fn is_float_like(&self) -> bool {
        matches!(
            self,
            Self::Scalar(DType::F16 | DType::BF16 | DType::F32)
                | Self::FloatLit
                | Self::Repr { .. }
                | Self::Opaque
        )
    }

    fn is_numeric(&self) -> bool {
        self.is_integer_like() || self.is_float_like()
    }

    fn linear_kind(&self) -> Option<LinearKind> {
        match self {
            Self::Lease { payload, state } => Some(LinearKind::Lease {
                payload: payload.clone(),
                state: *state,
                optional: false,
            }),
            Self::Option(inner) => {
                if let Self::Lease { payload, state } = inner.as_ref() {
                    Some(LinearKind::Lease {
                        payload: payload.clone(),
                        state: *state,
                        optional: true,
                    })
                } else {
                    None
                }
            }
            Self::AwaitOutcome { payload } => Some(LinearKind::AwaitOutcome {
                payload: payload.clone(),
            }),
            _ => None,
        }
    }

    fn contains_linear(&self) -> bool {
        match self {
            Self::Lease { .. } | Self::AwaitOutcome { .. } => true,
            Self::Option(inner) => inner.contains_linear(),
            Self::Tuple(ts) => ts.iter().any(Self::contains_linear),
            _ => false,
        }
    }
}

fn types_compatible(expected: &Ty, found: &Ty) -> bool {
    if expected == found {
        return true;
    }
    if matches!(
        (expected, found),
        (Ty::Opaque, _) | (_, Ty::Opaque) | (_, Ty::Never) | (Ty::Never, _) | (_, Ty::Zeros)
    ) {
        return true;
    }
    match (expected, found) {
        (Ty::Scalar(DType::I32 | DType::U32 | DType::U64) | Ty::Index, Ty::IntLit)
        | (Ty::IntLit, Ty::Scalar(DType::I32 | DType::U32 | DType::U64) | Ty::Index)
        | (Ty::Scalar(DType::I32 | DType::U32 | DType::U64), Ty::Index)
        | (Ty::Index, Ty::Scalar(DType::I32 | DType::U32 | DType::U64))
        | (Ty::Scalar(DType::U32 | DType::U64), Ty::Scalar(DType::U32 | DType::U64)) => true,
        (
            Ty::Scalar(DType::F16 | DType::BF16 | DType::F32) | Ty::Repr { .. },
            Ty::FloatLit,
        )
        | (
            Ty::FloatLit,
            Ty::Scalar(DType::F16 | DType::BF16 | DType::F32) | Ty::Repr { .. },
        ) => true,
        (Ty::Option(e), Ty::Option(f)) => types_compatible(e, f),
        (Ty::Tuple(es), Ty::Tuple(fs)) => {
            es.len() == fs.len()
                && es
                    .iter()
                    .zip(fs.iter())
                    .all(|(e, f)| types_compatible(e, f))
        }
        (
            Ty::Tensor {
                rank: r1, elem: e1, ..
            },
            Ty::Tensor {
                rank: r2, elem: e2, ..
            },
        ) => r1 == r2 && types_compatible(e1, e2),
        (
            Ty::Repr { name: n1, .. },
            Ty::Repr { name: n2, .. },
        ) => n1 == n2,
        (Ty::Repr { .. }, Ty::Scalar(DType::F16 | DType::BF16 | DType::F32))
        | (Ty::Scalar(DType::F16 | DType::BF16 | DType::F32), Ty::Repr { .. }) => true,
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Module-level item validation (`EnumDecl`, `StructDecl`, `ConstDecl`, `ReprDecl`)
// ---------------------------------------------------------------------------

fn check_enum_decl(
    edecl: &EnumDecl,
    enums: &BTreeMap<String, EnumDecl>,
    structs: &BTreeMap<String, StructDecl>,
    reprs: &BTreeMap<String, ReprDecl>,
    consts: &BTreeMap<String, ConstDecl>,
) -> Result<(), CheckError> {
    let mut dims = BTreeSet::new();
    let mut repr_params = BTreeMap::new();
    for sp in &edecl.staged_params {
        match sp {
            StagedParamAst::Dim { name, .. } => {
                dims.insert(name.clone());
            }
            StagedParamAst::Const { name, ty, span } => {
                lower_const_type(ty, enums, *span)?;
                dims.insert(name.clone());
            }
            StagedParamAst::Repr { name, bound, .. } => {
                repr_params.insert(name.clone(), bound.clone());
            }
        }
    }
    let mut seen = BTreeSet::new();
    for v in &edecl.variants {
        if !seen.insert(v.name.clone()) {
            return Err(CheckError::DuplicateDeclaration {
                name: format!("{}::{}", edecl.name, v.name),
                span: v.span,
            });
        }
        if let Some(payload) = &v.payload {
            validate_type_expr(
                payload,
                v.span,
                &dims,
                &repr_params,
                enums,
                structs,
                reprs,
                consts,
                None,
                false,
            )?;
        }
    }
    Ok(())
}

fn check_struct_decl(
    sdecl: &StructDecl,
    enums: &BTreeMap<String, EnumDecl>,
    structs: &BTreeMap<String, StructDecl>,
    reprs: &BTreeMap<String, ReprDecl>,
    consts: &BTreeMap<String, ConstDecl>,
) -> Result<(), CheckError> {
    let mut dims = BTreeSet::new();
    let mut repr_params = BTreeMap::new();
    for sp in &sdecl.staged_params {
        match sp {
            StagedParamAst::Dim { name, .. } => {
                dims.insert(name.clone());
            }
            StagedParamAst::Const { name, ty, span } => {
                lower_const_type(ty, enums, *span)?;
                dims.insert(name.clone());
            }
            StagedParamAst::Repr { name, bound, .. } => {
                repr_params.insert(name.clone(), bound.clone());
            }
        }
    }
    let mut seen = BTreeSet::new();
    for fld in &sdecl.fields {
        if !seen.insert(fld.name.clone()) {
            return Err(CheckError::DuplicateDeclaration {
                name: format!("{}.{}", sdecl.name, fld.name),
                span: fld.span,
            });
        }
        validate_type_expr(
            &fld.ty,
            fld.span,
            &dims,
            &repr_params,
            enums,
            structs,
            reprs,
            consts,
            None,
            false,
        )?;
    }
    Ok(())
}

fn check_const_decl(
    cdecl: &ConstDecl,
    enums: &BTreeMap<String, EnumDecl>,
    structs: &BTreeMap<String, StructDecl>,
    reprs: &BTreeMap<String, ReprDecl>,
    consts: &BTreeMap<String, ConstDecl>,
    fn_sigs: &BTreeMap<String, FnDecl>,
) -> Result<(), CheckError> {
    let empty_dims = BTreeSet::new();
    let empty_reprs = BTreeMap::new();
    let expected_ty = validate_type_expr(
        &cdecl.ty,
        cdecl.span,
        &empty_dims,
        &empty_reprs,
        enums,
        structs,
        reprs,
        consts,
        None,
        false,
    )?;

    let mut checker = FnChecker::new_minimal(enums, structs, reprs, consts, fn_sigs, None);
    let val_res = checker.check_expr(&cdecl.value)?;
    if !types_compatible(&expected_ty, &val_res.ty) {
        return Err(CheckError::TypeMismatch {
            expected: expected_ty.display_name(),
            found: val_res.ty.display_name(),
            span: cdecl.span,
        });
    }
    Ok(())
}

fn check_repr_decl(
    rdecl: &ReprDecl,
    enums: &BTreeMap<String, EnumDecl>,
    structs: &BTreeMap<String, StructDecl>,
    reprs: &BTreeMap<String, ReprDecl>,
    consts: &BTreeMap<String, ConstDecl>,
    fn_sigs: &BTreeMap<String, FnDecl>,
) -> Result<(), CheckError> {
    let empty_dims = BTreeSet::new();
    let empty_reprs = BTreeMap::new();
    let mut seen_planes = BTreeSet::new();
    for plane in &rdecl.planes {
        if !seen_planes.insert(plane.name.clone()) {
            return Err(CheckError::DuplicateDeclaration {
                name: format!("{}.{}", rdecl.name, plane.name),
                span: plane.span,
            });
        }
        validate_type_expr(
            &plane.ty,
            plane.span,
            &empty_dims,
            &empty_reprs,
            enums,
            structs,
            reprs,
            consts,
            Some(&rdecl.name),
            false,
        )?;
    }
    let mut seen_methods = BTreeSet::new();
    for method in &rdecl.methods {
        if !seen_methods.insert(method.name.clone()) {
            return Err(CheckError::DuplicateDeclaration {
                name: format!("{}::{}", rdecl.name, method.name),
                span: method.span,
            });
        }
        check_fn(
            method,
            enums,
            structs,
            reprs,
            consts,
            fn_sigs,
            Some(&rdecl.name),
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_type_expr(
    ty: &TypeExpr,
    span: Span,
    dims: &BTreeSet<String>,
    repr_params: &BTreeMap<String, Option<ReprBoundAst>>,
    enums: &BTreeMap<String, EnumDecl>,
    structs: &BTreeMap<String, StructDecl>,
    reprs: &BTreeMap<String, ReprDecl>,
    consts: &BTreeMap<String, ConstDecl>,
    self_repr: Option<&str>,
    allow_external_payload: bool,
) -> Result<Ty, CheckError> {
    match ty {
        TypeExpr::Scalar(dt) => Ok(Ty::Scalar(*dt)),
        TypeExpr::ViewRef {
            modifier,
            shape,
            elem,
            ..
        } => {
            for s in shape {
                validate_dim_expr_idents(s, dims, consts)?;
            }
            let elem_ty = validate_type_expr(
                elem,
                span,
                dims,
                repr_params,
                enums,
                structs,
                reprs,
                consts,
                self_repr,
                false,
            )?;
            Ok(Ty::Tensor {
                rank: shape.len(),
                elem: Box::new(elem_ty),
                is_mut: *modifier == ViewModifier::Mut,
            })
        }
        TypeExpr::Shaped { shape, elem } => {
            for s in shape {
                validate_dim_expr_idents(s, dims, consts)?;
            }
            let elem_ty = validate_type_expr(
                elem,
                span,
                dims,
                repr_params,
                enums,
                structs,
                reprs,
                consts,
                self_repr,
                false,
            )?;
            Ok(Ty::Tensor {
                rank: shape.len(),
                elem: Box::new(elem_ty),
                is_mut: true,
            })
        }
        TypeExpr::RingRef {
            flight,
            lanes,
            payload,
        } => {
            validate_dim_expr_idents(flight, dims, consts)?;
            validate_dim_expr_idents(lanes, dims, consts)?;
            validate_type_expr(
                payload,
                span,
                dims,
                repr_params,
                enums,
                structs,
                reprs,
                consts,
                self_repr,
                true,
            )?;
            Ok(Ty::Ring {
                payload: canonical_type_name(payload),
            })
        }
        TypeExpr::Lease { payload, state } => {
            validate_type_expr(
                payload,
                span,
                dims,
                repr_params,
                enums,
                structs,
                reprs,
                consts,
                self_repr,
                true,
            )?;
            Ok(Ty::Lease {
                payload: canonical_type_name(payload),
                state: *state,
            })
        }
        TypeExpr::Index { bound } => {
            validate_dim_expr_idents(bound, dims, consts)?;
            Ok(Ty::Index)
        }
        TypeExpr::Range { bound } => {
            validate_dim_expr_idents(bound, dims, consts)?;
            Ok(Ty::Range)
        }
        TypeExpr::Option(inner) => {
            let inner_ty = validate_type_expr(
                inner,
                span,
                dims,
                repr_params,
                enums,
                structs,
                reprs,
                consts,
                self_repr,
                allow_external_payload,
            )?;
            Ok(Ty::Option(Box::new(inner_ty)))
        }
        TypeExpr::Tuple(items) => {
            let mut ts = Vec::with_capacity(items.len());
            for item in items {
                ts.push(validate_type_expr(
                    item,
                    span,
                    dims,
                    repr_params,
                    enums,
                    structs,
                    reprs,
                    consts,
                    self_repr,
                    false,
                )?);
            }
            Ok(Ty::Tuple(ts))
        }
        TypeExpr::Named { name, args } => {
            for arg in args {
                match arg {
                    GenericArgAst::Type(t) => {
                        // A bare identifier in generic arg position may be a `dim` or `const`
                        // (e.g. `RoundBundle<L, V, S, F, H, SG, SU, SD>`, `ExpertSlot<S, TR>`).
                        if let TypeExpr::Named {
                            name: aname,
                            args: aargs,
                        } = t
                        {
                            if aargs.is_empty()
                                && (dims.contains(aname) || consts.contains_key(aname))
                            {
                                continue;
                            }
                        }
                        validate_type_expr(
                            t,
                            span,
                            dims,
                            repr_params,
                            enums,
                            structs,
                            reprs,
                            consts,
                            self_repr,
                            false,
                        )?;
                    }
                    GenericArgAst::Expr(e) => {
                        validate_dim_expr_idents(e, dims, consts)?;
                    }
                    GenericArgAst::Wildcard => {}
                }
            }
            if name == "Self" {
                if let Some(sr) = self_repr {
                    return Ok(Ty::Struct {
                        name: sr.to_owned(),
                    });
                }
            }
            if name == "PeekStatus" {
                return Ok(Ty::PeekStatus);
            }
            if let Some(bound) = repr_params.get(name) {
                return Ok(Ty::Repr {
                    name: name.clone(),
                    bound: bound.clone(),
                });
            }
            if enums.contains_key(name) {
                return Ok(Ty::Enum { name: name.clone() });
            }
            if structs.contains_key(name) {
                return Ok(Ty::Struct { name: name.clone() });
            }
            if reprs.contains_key(name)
                || is_known_packed_repr_name(name)
                || lookup_registry_repr(name).is_some()
            {
                return Ok(Ty::Repr {
                    name: name.clone(),
                    bound: None,
                });
            }
            if allow_external_payload {
                return Ok(Ty::Struct { name: name.clone() });
            }
            Err(CheckError::UnknownType {
                name: name.clone(),
                span,
            })
        }
    }
}

fn validate_dim_expr_idents(
    expr: &Expr,
    dims: &BTreeSet<String>,
    consts: &BTreeMap<String, ConstDecl>,
) -> Result<(), CheckError> {
    match &expr.kind {
        ExprKind::IntLit(_, _) => Ok(()),
        ExprKind::Ident(name) => {
            if dims.contains(name) || consts.contains_key(name) {
                Ok(())
            } else {
                Err(CheckError::UnknownIdent {
                    name: name.clone(),
                    span: expr.span,
                })
            }
        }
        ExprKind::Binary { op, lhs, rhs } => {
            if !matches!(
                op,
                BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Rem
            ) {
                return Err(CheckError::InvalidDimExpr {
                    detail: format!("unsupported operator `{op:?}` in dimension expression"),
                    span: expr.span,
                });
            }
            validate_dim_expr_idents(lhs, dims, consts)?;
            validate_dim_expr_idents(rhs, dims, consts)
        }
        _ => Err(CheckError::InvalidDimExpr {
            detail: "expected integer literal, dimension/const identifier, or arithmetic expression"
                .into(),
            span: expr.span,
        }),
    }
}

// ---------------------------------------------------------------------------
// Per-function checker state
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct ParVarId(usize);

#[derive(Clone, Debug)]
struct ViewMeta {
    modifier: ViewModifier,
    granularity: WriteGranularity,
    is_unique_index: bool,
    is_disjoint_range: bool,
    /// `par_depth` at which this view was declared (0 for function parameters).
    decl_par_depth: usize,
    /// If the view's element type is a generic staged `Repr` param (e.g. `U: Numeric`),
    /// stores that repr param's name so element-wise `par for` writes tighten its bound.
    generic_repr_param: Option<String>,
    /// Last axis index (`rank.saturating_sub(1)`).
    last_axis: usize,
}

#[derive(Clone, Debug)]
struct RingMeta {
    payload_name: String,
    param_id: ParameterId,
}

/// Positive injectivity form for an index expression inside `par for`.
#[derive(Clone, Debug, PartialEq, Eq)]
enum IndexForm {
    /// Depends on no active `par for` variables.
    Invariant,
    /// Provably injective function of `vars` (e.g. `p`, `p + c`, `c - p`, `unique_view[p]`,
    /// or mixed-radix `p1 * D2 + p2` where `p2 ∈ 0..D2`).
    /// `bound` is `Some(D)` when the expression is known to lie in `0..D`.
    Injective {
        vars: BTreeSet<ParVarId>,
        bound: Option<String>,
    },
    /// Injective expression scaled by a provably positive stride (e.g. `p * B`, `q * 2 * H`,
    /// or `q * 2 * H + H`), carrying the symbolic dimension factors of the stride so
    /// `Scaled(p, [B]) + Injective(offset, bound=B)` proves mixed-radix injectivity!
    Scaled {
        vars: BTreeSet<ParVarId>,
        stride_factors: BTreeSet<String>,
    },
    /// One half of a Euclidean `(p / D, p % D)` decomposition of a single `ParVarId`.
    /// Neither half alone is injective, so a lone `p / D` or `p % D` is rejected;
    /// ONLY when BOTH `(p, D, is_rem=false)` AND `(p, D, is_rem=true)` appear in the
    /// same write index tuple is `p` uniquely recovered (`p = (p / D) * D + (p % D)`).
    DivModHalf {
        var: ParVarId,
        divisor: String,
        is_rem: bool,
    },
    /// Indirect lookup through a non-unique view indexed by a par-dependent expression.
    NonUnique { source_view: String },
    /// Expression depending on active `par for` var(s) that is NOT provably injective
    /// (e.g. `i * 0`, `i / 4`, `i % 2`, `i + j`, `i * j`, arbitrary function call).
    NonInjective { detail: String },
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum LinearKind {
    Lease {
        payload: String,
        state: LeaseState,
        optional: bool,
    },
    AwaitOutcome {
        payload: String,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct LinearVar {
    kind: LinearKind,
    consumed: bool,
    span: Span,
    /// Loop depth at which this linear variable was introduced.
    loop_depth: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum PruneTrack {
    None,
    CertifiedCandidate,
    CertifiedScore,
}

#[derive(Clone, Debug)]
struct ExprResult {
    ty: Ty,
    prune: PruneTrack,
    diverges: bool,
}

impl ExprResult {
    fn ok(ty: Ty) -> Self {
        Self {
            ty,
            prune: PruneTrack::None,
            diverges: false,
        }
    }
}

struct FnChecker<'a> {
    enums: &'a BTreeMap<String, EnumDecl>,
    structs: &'a BTreeMap<String, StructDecl>,
    reprs: &'a BTreeMap<String, ReprDecl>,
    consts: &'a BTreeMap<String, ConstDecl>,
    fn_sigs: &'a BTreeMap<String, FnDecl>,
    self_repr: Option<&'a str>,

    /// Declared `dim` and staged `const` parameter names (for type checking `TypeExpr`s and generic args).
    dim_names: BTreeSet<String>,
    /// Symbolic upper bound of each `ParVarId` (e.g. `Some("B")` for `offset in 0..B`).
    par_var_bounds: BTreeMap<ParVarId, Option<String>>,
    /// Staged `repr` parameter bounds in this function.
    repr_bounds: BTreeMap<String, Option<ReprBoundAst>>,
    /// Generic `Repr` parameters written element-wise on their last axis inside `par for`
    /// (must be tightened to `ReprBound::DenseOnly` so packed reprs cannot be instantiated).
    elementwise_written_reprs: BTreeSet<String>,

    /// Expected return type of this function (if declared).
    return_ty: Option<Ty>,

    /// Scoped variable symbol table (`scopes.last()` is innermost).
    scopes: Vec<BTreeMap<String, Ty>>,
    /// Scoped view metadata (includes parameters, local owned tensors, and `let`-aliases of views).
    view_scopes: Vec<BTreeMap<String, ViewMeta>>,
    /// Scoped `IndexForm` origins for `par for` injectivity checking.
    origin_scopes: Vec<BTreeMap<String, IndexForm>>,

    rings: BTreeMap<String, RingMeta>,
    witness_params: BTreeSet<String>,
    exact_floors: ExactFloorSet,
    /// Tracks whether each local variable is a `PeekStatus` (zero payload rights).
    peek_vars: BTreeSet<String>,
    /// Tracks whether each local variable is a `StreamItem` (can call `.view()`/`.views()`).
    stream_items: BTreeMap<String, String>,

    /// Stack of active `par for` frames: each frame holds `(ParVarId, par_depth)`.
    active_par_vars: Vec<(ParVarId, usize)>,
    next_par_var_id: usize,
    /// Nesting depth of `par for`.
    par_depth: usize,
    /// Nesting depth of ANY loop (`for`, `par for`, `stream for`, `reduce`, `scan`, `reduce_by_index`).
    loop_depth: usize,
    /// Nesting depth of `reduce_by_index`.
    reduce_by_index_depth: usize,

    /// Linear typestate environment for `Lease` / `AwaitOutcome`.
    linear: BTreeMap<String, LinearVar>,
    /// Certified candidate/score tracking inside `reduce(..., prune_when(...))`.
    prune_track: BTreeMap<String, PruneTrack>,
}

impl<'a> FnChecker<'a> {
    fn new_minimal(
        enums: &'a BTreeMap<String, EnumDecl>,
        structs: &'a BTreeMap<String, StructDecl>,
        reprs: &'a BTreeMap<String, ReprDecl>,
        consts: &'a BTreeMap<String, ConstDecl>,
        fn_sigs: &'a BTreeMap<String, FnDecl>,
        self_repr: Option<&'a str>,
    ) -> Self {
        let mut root_scope = BTreeMap::new();
        let empty_dims = BTreeSet::new();
        let empty_reprs = BTreeMap::new();
        for (cname, cdecl) in consts {
            if let Ok(ty) = validate_type_expr(
                &cdecl.ty,
                cdecl.span,
                &empty_dims,
                &empty_reprs,
                enums,
                structs,
                reprs,
                consts,
                self_repr,
                false,
            ) {
                root_scope.insert(cname.clone(), ty);
            }
        }
        Self {
            enums,
            structs,
            reprs,
            consts,
            fn_sigs,
            self_repr,
            dim_names: BTreeSet::new(),
            par_var_bounds: BTreeMap::new(),
            repr_bounds: BTreeMap::new(),
            elementwise_written_reprs: BTreeSet::new(),
            return_ty: None,
            scopes: vec![root_scope],
            view_scopes: vec![BTreeMap::new()],
            origin_scopes: vec![BTreeMap::new()],
            rings: BTreeMap::new(),
            witness_params: BTreeSet::new(),
            exact_floors: ExactFloorSet::default(),
            peek_vars: BTreeSet::new(),
            stream_items: BTreeMap::new(),
            active_par_vars: Vec::new(),
            next_par_var_id: 0,
            par_depth: 0,
            loop_depth: 0,
            reduce_by_index_depth: 0,
            linear: BTreeMap::new(),
            prune_track: BTreeMap::new(),
        }
    }

    fn push_scope(&mut self) {
        self.scopes.push(BTreeMap::new());
        self.view_scopes.push(BTreeMap::new());
        self.origin_scopes.push(BTreeMap::new());
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
        self.view_scopes.pop();
        self.origin_scopes.pop();
    }

    fn define_var(&mut self, name: String, ty: Ty) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name, ty);
        }
    }

    fn lookup_var(&self, name: &str) -> Option<&Ty> {
        for scope in self.scopes.iter().rev() {
            if let Some(ty) = scope.get(name) {
                return Some(ty);
            }
        }
        None
    }

    fn define_view(&mut self, name: String, meta: ViewMeta) {
        if let Some(scope) = self.view_scopes.last_mut() {
            scope.insert(name, meta);
        }
    }

    fn lookup_view(&self, name: &str) -> Option<&ViewMeta> {
        for scope in self.view_scopes.iter().rev() {
            if let Some(meta) = scope.get(name) {
                return Some(meta);
            }
        }
        None
    }

    fn define_origin(&mut self, name: String, form: IndexForm) {
        if let Some(scope) = self.origin_scopes.last_mut() {
            scope.insert(name, form);
        }
    }

    fn lookup_origin(&self, name: &str) -> IndexForm {
        for scope in self.origin_scopes.iter().rev() {
            if let Some(form) = scope.get(name) {
                return form.clone();
            }
        }
        IndexForm::Invariant
    }

    fn fresh_par_var(&mut self) -> ParVarId {
        let id = ParVarId(self.next_par_var_id);
        self.next_par_var_id += 1;
        id
    }

    fn resolve_type(&self, ty: &TypeExpr, span: Span) -> Result<Ty, CheckError> {
        validate_type_expr(
            ty,
            span,
            &self.dim_names,
            &self.repr_bounds,
            self.enums,
            self.structs,
            self.reprs,
            self.consts,
            self.self_repr,
            false,
        )
    }

    fn check_not_shadowing_live_linear(&self, name: &str, span: Span) -> Result<(), CheckError> {
        if let Some(lv) = self.linear.get(name) {
            if !lv.consumed {
                return Err(CheckError::LinearShadowing {
                    name: name.to_owned(),
                    span,
                });
            }
        }
        Ok(())
    }

    fn bind_pat_with_ty(
        &mut self,
        pat: &Pat,
        ty: &Ty,
        allow_linear_bind: bool,
    ) -> Result<Vec<String>, CheckError> {
        let mut bound_linear = Vec::new();
        self.bind_pat_with_ty_inner(pat, ty, allow_linear_bind, &mut bound_linear)?;
        Ok(bound_linear)
    }

    fn bind_pat_with_ty_inner(
        &mut self,
        pat: &Pat,
        ty: &Ty,
        allow_linear_bind: bool,
        bound_linear: &mut Vec<String>,
    ) -> Result<(), CheckError> {
        match pat {
            Pat::Ident(name, pspan) => {
                self.check_not_shadowing_live_linear(name, *pspan)?;
                self.define_var(name.clone(), ty.clone());
                if let Some(lkind) = ty.linear_kind() {
                    if !allow_linear_bind {
                        return Err(CheckError::LinearDropped {
                            detail: format!("cannot bind linear value `{name}` in this pattern"),
                            span: *pspan,
                        });
                    }
                    self.linear.insert(
                        name.clone(),
                        LinearVar {
                            kind: lkind,
                            consumed: false,
                            span: *pspan,
                            loop_depth: self.loop_depth,
                        },
                    );
                    bound_linear.push(name.clone());
                } else if matches!(ty, Ty::PeekStatus) {
                    self.peek_vars.insert(name.clone());
                } else if let Ty::StreamItem { payload } = ty {
                    self.stream_items.insert(name.clone(), payload.clone());
                }
                Ok(())
            }
            Pat::Wildcard(pspan) => {
                if ty.contains_linear() {
                    return Err(CheckError::LinearDropped {
                        detail: format!(
                            "wildcard `_` drops linear value of type `{}`",
                            ty.display_name()
                        ),
                        span: *pspan,
                    });
                }
                Ok(())
            }
            Pat::Tuple(pats, pspan) => match ty {
                Ty::Tuple(elem_tys) if elem_tys.len() == pats.len() => {
                    for (p, et) in pats.iter().zip(elem_tys.iter()) {
                        self.bind_pat_with_ty_inner(p, et, allow_linear_bind, bound_linear)?;
                    }
                    Ok(())
                }
                Ty::ChainItem { left, right } if types_compatible(left, right) => {
                    self.bind_pat_with_ty_inner(pat, left, allow_linear_bind, bound_linear)
                }
                Ty::Opaque => {
                    for p in pats {
                        self.bind_pat_with_ty_inner(
                            p,
                            &Ty::Opaque,
                            allow_linear_bind,
                            bound_linear,
                        )?;
                    }
                    Ok(())
                }
                _ => Err(CheckError::TypeMismatch {
                    expected: format!("tuple of arity {}", pats.len()),
                    found: ty.display_name(),
                    span: *pspan,
                }),
            },
            Pat::Some(inner, pspan) => {
                let inner_ty = match ty {
                    Ty::Option(t) => t.as_ref().clone(),
                    Ty::Opaque => Ty::Opaque,
                    _ => {
                        return Err(CheckError::TypeMismatch {
                            expected: "Option<_>".into(),
                            found: ty.display_name(),
                            span: *pspan,
                        });
                    }
                };
                self.bind_pat_with_ty_inner(inner, &inner_ty, allow_linear_bind, bound_linear)
            }
            Pat::None(_) => Ok(()),
            Pat::Variant { path, fields, span } => {
                let vname = path.last().map(String::as_str).unwrap_or("");
                match fields {
                    VariantPatFields::Unit => Ok(()),
                    VariantPatFields::Tuple(ps) => {
                        // Determine payload type from known enums (`Chain`, `ExpertSlot`, etc.)
                        let payload_ty = self.variant_tuple_payload_ty(path, vname, ty);
                        for (i, p) in ps.iter().enumerate() {
                            let pt = payload_ty.get(i).cloned().unwrap_or(Ty::Opaque);
                            self.bind_pat_with_ty_inner(p, &pt, allow_linear_bind, bound_linear)?;
                        }
                        let _ = span;
                        Ok(())
                    }
                    VariantPatFields::Struct(fs) => {
                        // E.g. `PeekStatus::Answered { staged, followed }`
                        for (fname, sub) in fs {
                            let fty = if vname == "Answered" {
                                match fname.as_str() {
                                    "staged" => Ty::Scalar(DType::U32),
                                    "followed" => Ty::Scalar(DType::Bool),
                                    _ => Ty::Opaque,
                                }
                            } else {
                                Ty::Opaque
                            };
                            if let Some(sp) = sub {
                                self.bind_pat_with_ty_inner(
                                    sp,
                                    &fty,
                                    allow_linear_bind,
                                    bound_linear,
                                )?;
                            } else {
                                self.check_not_shadowing_live_linear(fname, *span)?;
                                self.define_var(fname.clone(), fty);
                            }
                        }
                        Ok(())
                    }
                }
            }
        }
    }

    fn variant_tuple_payload_ty(&self, path: &[String], vname: &str, scrutinee_ty: &Ty) -> Vec<Ty> {
        if let Ty::ChainItem { left, right } = scrutinee_ty {
            if vname == "Left" {
                return vec![left.as_ref().clone()];
            } else if vname == "Right" {
                return vec![right.as_ref().clone()];
            }
        }
        let enum_name = if path.len() >= 2 {
            Some(path[0].as_str())
        } else if let Ty::Enum { name } = scrutinee_ty {
            Some(name.as_str())
        } else {
            None
        };
        if let Some(ename) = enum_name {
            if let Some(edecl) = self.enums.get(ename) {
                if let Some(v) = edecl.variants.iter().find(|v| v.name == vname) {
                    if let Some(payload) = &v.payload {
                        if let Ok(pt) = validate_type_expr(
                            payload,
                            v.span,
                            &self.dim_names,
                            &self.repr_bounds,
                            self.enums,
                            self.structs,
                            self.reprs,
                            self.consts,
                            self.self_repr,
                            false,
                        ) {
                            return vec![pt];
                        }
                    }
                }
            }
        }
        Vec::new()
    }
}

#[allow(clippy::too_many_arguments)]
fn check_fn(
    f: &FnDecl,
    enums: &BTreeMap<String, EnumDecl>,
    structs: &BTreeMap<String, StructDecl>,
    reprs: &BTreeMap<String, ReprDecl>,
    consts: &BTreeMap<String, ConstDecl>,
    fn_sigs: &BTreeMap<String, FnDecl>,
    self_repr: Option<&str>,
) -> Result<CheckedEntryV2, CheckError> {
    let schema_id = CallSchemaV2::fresh_id();
    let mut arena = ExprArena::new();
    let mut dim_symbols: BTreeMap<String, (DimensionId, SymbolId, NatExpr)> = BTreeMap::new();
    let mut const_dim_nats: BTreeMap<String, NatExpr> = BTreeMap::new();
    let mut staged_params = Vec::new();
    let mut dimensions = Vec::new();
    let mut repr_bounds: BTreeMap<String, Option<ReprBoundAst>> = BTreeMap::new();
    let mut dim_names = BTreeSet::new();

    // Seed module integer consts into `const_dim_nats` so `[M, MODULE_CONST]` evaluates accurately.
    for (cname, cdecl) in consts {
        if let Some(val) = eval_literal_u64(&cdecl.value) {
            const_dim_nats.insert(cname.clone(), arena.nat(val));
        }
    }

    let mut next_dim_ordinal: u32 = 0;
    for sp in &f.staged_params {
        match sp {
            StagedParamAst::Dim { name, .. } => {
                let dim_id = DimensionId::new(schema_id, next_dim_ordinal);
                next_dim_ordinal += 1;
                let (sym, nat) = arena.call_dimension(dim_id);
                dim_symbols.insert(name.clone(), (dim_id, sym, nat));
                dim_names.insert(name.clone());
                dimensions.push(crate::entry::Dimension {
                    id: dim_id,
                    name: name.clone(),
                    symbol: sym,
                    admits_zero: true,
                });
                staged_params.push(StagedParam::Dim {
                    id: dim_id,
                    name: name.clone(),
                    symbol: sym,
                    admits_zero: true,
                });
            }
            StagedParamAst::Const { name, ty, span } => {
                let cty = lower_const_type(ty, enums, *span)?;
                // Record ALL staged `const` params in `dim_names` so they are valid in generic args
                // (e.g. `ROTARY_LAYOUT`, `LAYOUT`), and allocate a real symbolic NatExpr for integer
                // staged `const` params (e.g. `const K: u32`, `const RATE: u32`) so shapes like `[M, K]`
                // preserve `K` instead of collapsing to `1`!
                dim_names.insert(name.clone());
                if matches!(
                    ty,
                    ConstTypeAst::U32 | ConstTypeAst::U64 | ConstTypeAst::I32
                ) {
                    let dim_id = DimensionId::new(schema_id, next_dim_ordinal);
                    next_dim_ordinal += 1;
                    let (_sym, nat) = arena.call_dimension(dim_id);
                    const_dim_nats.insert(name.clone(), nat);
                }
                staged_params.push(StagedParam::Const {
                    name: name.clone(),
                    ty: cty,
                    default: None,
                });
            }
            StagedParamAst::Repr { name, bound, .. } => {
                repr_bounds.insert(name.clone(), bound.clone());
                let rb = match bound {
                    None | Some(ReprBoundAst::Repr | ReprBoundAst::Numeric) => ReprBound::Any,
                    Some(ReprBoundAst::Float) => ReprBound::DenseOnly,
                    Some(ReprBoundAst::MultiPlane) => ReprBound::QuantizedOnly,
                };
                staged_params.push(StagedParam::Repr {
                    name: name.clone(),
                    bound: rb,
                });
            }
        }
    }

    let mut all_dim_nats: BTreeMap<String, NatExpr> = BTreeMap::new();
    for (k, (_, _, nat)) in &dim_symbols {
        all_dim_nats.insert(k.clone(), *nat);
    }
    for (k, nat) in &const_dim_nats {
        all_dim_nats.insert(k.clone(), *nat);
    }

    let mut checker = FnChecker::new_minimal(enums, structs, reprs, consts, fn_sigs, self_repr);
    checker.dim_names = dim_names;
    checker.repr_bounds = repr_bounds.clone();
    checker.exact_floors = ExactFloorSet {
        whole_entry: f.is_exact,
        exact_targets: Vec::new(),
    };

    // Populate staged `dim` and `const` params in the function's root scope.
    for sp in &f.staged_params {
        match sp {
            StagedParamAst::Dim { name, .. } => {
                checker.define_var(name.clone(), Ty::Scalar(DType::U32));
            }
            StagedParamAst::Const { name, ty, .. } => {
                checker.define_var(name.clone(), const_type_ast_to_ty(ty));
            }
            StagedParamAst::Repr { .. } => {}
        }
    }

    // Validate and record return_spec.
    if let Some(ret) = &f.return_spec {
        match ret {
            ReturnSpec::Single { is_exact, ty } => {
                if *is_exact {
                    checker
                        .exact_floors
                        .exact_targets
                        .push(ObservableTarget::ResultLeaf(vec![0]));
                }
                let rty = checker.resolve_type(ty, f.span)?;
                checker.return_ty = Some(rty);
            }
            ReturnSpec::Tuple(items) => {
                let mut rtys = Vec::with_capacity(items.len());
                for (idx, (is_exact, ty)) in items.iter().enumerate() {
                    if *is_exact {
                        checker
                            .exact_floors
                            .exact_targets
                            .push(ObservableTarget::ResultLeaf(vec![idx as u32]));
                    }
                    rtys.push(checker.resolve_type(ty, f.span)?);
                }
                checker.return_ty = Some(Ty::Tuple(rtys));
            }
        }
    }

    let dummy_prog = crate::ids::ProgramId::fresh();
    let dummy_fn = crate::ids::FunctionId::new(dummy_prog, 0);

    let mut parameters = Vec::new();
    let mut param_ids_by_name: BTreeMap<String, ParameterId> = BTreeMap::new();
    let mut param_repr_names: BTreeMap<ParameterId, String> = BTreeMap::new();
    let mut bind_obligations = Vec::new();
    let mut witnesses = Vec::new();
    let mut optional_ports = Vec::new();
    let mut optional_port_set = BTreeSet::new();

    // First pass: register rings & optional ports so leases and where clauses can reference them.
    for (idx, p) in f.params.iter().enumerate() {
        let pid = ParameterId::new(schema_id, idx as u32);
        param_ids_by_name.insert(p.name.clone(), pid);
        if let TypeExpr::RingRef { payload, .. } = &p.ty {
            let payload_name = canonical_type_name(payload);
            checker.rings.insert(
                p.name.clone(),
                RingMeta {
                    payload_name,
                    param_id: pid,
                },
            );
        }
        if let TypeExpr::Option(inner) = &p.ty {
            if !matches!(inner.as_ref(), TypeExpr::Index { .. }) {
                optional_port_set.insert(p.name.clone());
            }
        }
    }

    // Pre-scan `where` predicates for UNCONDITIONAL `unique_present(p)` and `disjoint_segments(p)`.
    // Only conjoined (`&&`) predicates grant unconditional proofs; NEVER `||`!
    let mut unique_present_params = BTreeSet::new();
    let mut disjoint_segment_params = BTreeSet::new();
    for pred in &f.where_predicates {
        collect_where_index_proofs(pred, &mut unique_present_params, &mut disjoint_segment_params);
    }

    // Second pass: validate parameter types and build ParameterV2, ViewMeta, BindObligations, LinearEnv, WitnessMeta.
    for (idx, p) in f.params.iter().enumerate() {
        let pid = ParameterId::new(schema_id, idx as u32);
        let sval = crate::ids::SemanticValueId::new(dummy_fn, idx as u32);

        // Handle `self` parameter in `repr` methods.
        let param_ty = if p.name == "self" {
            if let Some(sr) = self_repr {
                Ty::Struct {
                    name: sr.to_owned(),
                }
            } else {
                checker.resolve_type(&p.ty, p.span)?
            }
        } else {
            checker.resolve_type(&p.ty, p.span)?
        };
        checker.define_var(p.name.clone(), param_ty);

        if p.modifier == ParamModifier::Witness {
            checker.witness_params.insert(p.name.clone());
            witnesses.push(WitnessMeta {
                name: p.name.clone(),
                kind: WitnessKind::PackingBound {
                    param: pid,
                    max_value: u64::MAX,
                },
            });
        } else if p.modifier == ParamModifier::Exact {
            checker
                .exact_floors
                .exact_targets
                .push(ObservableTarget::MutableParam(idx as u32));
        }

        let (optional, inner_ty) = match &p.ty {
            TypeExpr::Option(inner) => match inner.as_ref() {
                TypeExpr::Index { .. } => (false, &p.ty),
                _ => {
                    optional_ports.push(p.name.clone());
                    (true, inner.as_ref())
                }
            },
            other => (false, other),
        };

        let is_unique_present = unique_present_params.contains(&p.name);
        let is_disjoint_segments = disjoint_segment_params.contains(&p.name);

        let kind = match inner_ty {
            TypeExpr::ViewRef {
                modifier,
                shape,
                elem,
                layout,
            } => {
                if let TypeExpr::Named { name, .. } = elem.as_ref() {
                    if repr_bounds.contains_key(name) {
                        param_repr_names.insert(pid, name.clone());
                    }
                }
                let (vt, vmeta, obs) = lower_view_type(
                    pid,
                    *modifier,
                    shape,
                    elem,
                    layout.as_ref(),
                    is_unique_present,
                    is_disjoint_segments,
                    &all_dim_nats,
                    &repr_bounds,
                    enums,
                    reprs,
                    &param_ids_by_name,
                    &mut arena,
                )?;
                checker.define_view(p.name.clone(), vmeta);
                bind_obligations.extend(obs);
                ParameterKindV2::View(vt)
            }
            TypeExpr::RingRef {
                flight,
                lanes,
                payload,
            } => {
                let f_nat = eval_dim_expr(flight, &all_dim_nats, &mut arena)?;
                let l_nat = eval_dim_expr(lanes, &all_dim_nats, &mut arena)?;
                let record_count = arena.nat_mul(f_nat, l_nat);
                let payload_name = canonical_type_name(payload);
                let planes = structs
                    .get(&payload_name)
                    .map(|s| {
                        s.fields
                            .iter()
                            .map(|fld| ChannelPlaneAbi {
                                name: fld.name.clone(),
                                record_align_bytes: CHANNEL_HEADER_ALIGN_BYTES,
                                host_written: true,
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                ParameterKindV2::Ring(RingType {
                    record_count,
                    payload_bundle: Vec::new(),
                    abi: ChannelAbiV2 {
                        version: CHANNEL_ABI_VERSION,
                        header_stride_bytes: CHANNEL_HEADER_ALIGN_BYTES,
                        origin_align_bytes: CHANNEL_HEADER_ALIGN_BYTES,
                        streaming_items: true,
                        payload_planes: planes,
                    },
                })
            }
            TypeExpr::Lease { payload, state } => {
                let payload_name = canonical_type_name(payload);
                let ring_param = checker
                    .rings
                    .values()
                    .find(|r| r.payload_name == payload_name)
                    .map(|r| r.param_id)
                    .unwrap_or(pid);
                checker.linear.insert(
                    p.name.clone(),
                    LinearVar {
                        kind: LinearKind::Lease {
                            payload: payload_name,
                            state: *state,
                            optional,
                        },
                        consumed: false,
                        span: p.span,
                        loop_depth: 0,
                    },
                );
                ParameterKindV2::Lease(LeaseType {
                    ring_param,
                    state: *state,
                    optional,
                })
            }
            TypeExpr::Index { bound } => {
                let b = eval_dim_expr(bound, &all_dim_nats, &mut arena)?;
                bind_obligations.push(BindObligation::IndexBounds {
                    param: pid,
                    bound: b,
                    absent_sentinel: None,
                });
                ParameterKindV2::Refined(RefinedIndexTy::Index {
                    bound: b,
                    storage: DType::U32,
                })
            }
            TypeExpr::Option(inner) => match inner.as_ref() {
                TypeExpr::Index { bound } => {
                    let b = eval_dim_expr(bound, &all_dim_nats, &mut arena)?;
                    let sentinel = (-1i32) as u32 as u64;
                    bind_obligations.push(BindObligation::IndexBounds {
                        param: pid,
                        bound: b,
                        absent_sentinel: Some(sentinel),
                    });
                    ParameterKindV2::Refined(RefinedIndexTy::OptIndex {
                        bound: b,
                        storage: DType::I32,
                        absent_sentinel: sentinel,
                    })
                }
                _ => {
                    let sym = arena.call_scalar(
                        ScalarArgument {
                            parameter: pid,
                            component: ScalarComponent::Value,
                        },
                        SymbolSort::Scalar(DType::U32),
                    );
                    ParameterKindV2::Scalar {
                        dtype: DType::U32,
                        symbol: sym,
                    }
                }
            },
            TypeExpr::Range { bound } => {
                let b = eval_dim_expr(bound, &all_dim_nats, &mut arena)?;
                bind_obligations.push(BindObligation::RangeBounds {
                    param: pid,
                    bound: b,
                });
                ParameterKindV2::Refined(RefinedIndexTy::Range {
                    bound: b,
                    storage: DType::U32,
                })
            }
            TypeExpr::Scalar(dt) => {
                let sym = arena.call_scalar(
                    ScalarArgument {
                        parameter: pid,
                        component: ScalarComponent::Value,
                    },
                    SymbolSort::Scalar(*dt),
                );
                ParameterKindV2::Scalar {
                    dtype: *dt,
                    symbol: sym,
                }
            }
            _ => {
                let sym = arena.call_scalar(
                    ScalarArgument {
                        parameter: pid,
                        component: ScalarComponent::Value,
                    },
                    SymbolSort::Scalar(DType::U32),
                );
                ParameterKindV2::Scalar {
                    dtype: DType::U32,
                    symbol: sym,
                }
            }
        };

        parameters.push(ParameterV2 {
            id: pid,
            name: p.name.clone(),
            kind,
            value: sval,
            optional,
            present: true,
        });
    }

    // Derive BindObligations and EntryDomain predicate from `where` predicates.
    let mut domain_pred = arena.bool(true);
    for pred in &f.where_predicates {
        collect_where_obligations(
            pred,
            &param_ids_by_name,
            &optional_port_set,
            &all_dim_nats,
            &mut arena,
            &mut bind_obligations,
            &mut witnesses,
            &mut domain_pred,
        )?;
    }

    // Check function body (types, disjointness, granularity, linearity, prune rules, witness isolation).
    let body_res = checker.check_block(&f.body, true)?;

    // Validate function tail return type against declared `return_spec` (unless body unconditionally diverged via `return`).
    if !body_res.diverges {
        if let Some(expected_ret) = &checker.return_ty {
            if !types_compatible(expected_ret, &body_res.ty) {
                return Err(CheckError::TypeMismatch {
                    expected: expected_ret.display_name(),
                    found: body_res.ty.display_name(),
                    span: f.body.span,
                });
            }
        }
        // Ensure no linear lease was leaked at function exit.
        checker.check_no_leaked_leases(f.body.span)?;
    }

    // Tighten any generic `T: Numeric` / `T: Repr` staged param that was written element-wise on
    // its last axis inside `par for` to `ReprBound::DenseOnly` so packed reprs cannot be instantiated.
    for sp in &mut staged_params {
        if let StagedParam::Repr { name, bound } = sp {
            if checker.elementwise_written_reprs.contains(name)
                && matches!(bound, ReprBound::Any)
            {
                *bound = ReprBound::DenseOnly;
            }
        }
    }

    // Pre-lower return specs into `arena` `NatExpr`s for `monomorph.rs`.
    let mut result_specs = Vec::new();
    if let Some(ret) = &f.return_spec {
        match ret {
            ReturnSpec::Single { ty, .. } => {
                if let Some(rs) = lower_checked_result_spec(ty, &all_dim_nats, &mut arena)? {
                    result_specs.push(rs);
                }
            }
            ReturnSpec::Tuple(items) => {
                for (_, ty) in items {
                    if let Some(rs) = lower_checked_result_spec(ty, &all_dim_nats, &mut arena)? {
                        result_specs.push(rs);
                    }
                }
            }
        }
    }

    Ok(CheckedEntryV2 {
        decl: f.clone(),
        schema_id,
        staged_params,
        dimensions,
        parameters,
        bind_obligations,
        exact_floors: checker.exact_floors,
        witnesses,
        optional_ports,
        arena: std::sync::Arc::new(arena),
        true_pred: domain_pred,
        param_repr_names,
        result_specs,
    })
}

fn lower_checked_result_spec(
    ty: &TypeExpr,
    dim_nats: &BTreeMap<String, NatExpr>,
    arena: &mut ExprArena,
) -> Result<Option<CheckedResultSpec>, CheckError> {
    match ty {
        TypeExpr::Scalar(dt) => Ok(Some(CheckedResultSpec::Scalar(*dt))),
        TypeExpr::Index { bound } => Ok(Some(CheckedResultSpec::Index {
            bound: eval_dim_expr(bound, dim_nats, arena)?,
        })),
        TypeExpr::Range { bound } => Ok(Some(CheckedResultSpec::Range {
            bound: eval_dim_expr(bound, dim_nats, arena)?,
        })),
        TypeExpr::Shaped { shape, elem } | TypeExpr::ViewRef { shape, elem, .. } => {
            let mut axes = Vec::with_capacity(shape.len());
            for s in shape {
                axes.push(eval_dim_expr(s, dim_nats, arena)?);
            }
            Ok(Some(CheckedResultSpec::Tensor {
                elem: (**elem).clone(),
                axes,
            }))
        }
        TypeExpr::Option(inner) => match inner.as_ref() {
            TypeExpr::Lease { .. } => Ok(Some(CheckedResultSpec::Scalar(DType::U64))),
            TypeExpr::Index { bound } => Ok(Some(CheckedResultSpec::Index {
                bound: eval_dim_expr(bound, dim_nats, arena)?,
            })),
            other => lower_checked_result_spec(other, dim_nats, arena),
        },
        TypeExpr::Lease { .. } => Ok(Some(CheckedResultSpec::Scalar(DType::U64))),
        _ => Ok(None),
    }
}

impl<'a> FnChecker<'a> {
    fn check_block(&mut self, block: &Block, is_return_pos: bool) -> Result<ExprResult, CheckError> {
        if block.is_exact {
            self.exact_floors
                .exact_targets
                .push(ObservableTarget::Checkpoint(block.span.start));
        }
        self.push_scope();
        let outer_linear_keys: BTreeSet<String> = self.linear.keys().cloned().collect();
        let mut diverges = false;

        let res: Result<ExprResult, CheckError> = (|| {
            for stmt in &block.stmts {
                if self.check_stmt(stmt)? {
                    diverges = true;
                }
            }
            if let Some(tail) = &block.tail {
                let mut tr = self.check_expr_with_move(tail, is_return_pos || tail_returns_linear(tail, &self.linear))?;
                if diverges {
                    tr.diverges = true;
                }
                Ok(tr)
            } else {
                Ok(ExprResult {
                    ty: if diverges { Ty::Never } else { Ty::Unit },
                    prune: PruneTrack::None,
                    diverges,
                })
            }
        })();

        // Ensure no block-local linear variables were leaked on non-diverging block exit.
        let result = res?;
        if !result.diverges && !is_return_pos {
            let local_keys: Vec<String> = self
                .linear
                .keys()
                .filter(|k| !outer_linear_keys.contains(*k))
                .cloned()
                .collect();
            for k in local_keys {
                if let Some(lv) = self.linear.remove(&k) {
                    if !lv.consumed {
                        self.pop_scope();
                        let (payload, state) = linear_kind_summary(&lv.kind);
                        return Err(CheckError::LeakedLease {
                            name: k,
                            payload,
                            state,
                            span: lv.span,
                        });
                    }
                }
            }
        }
        self.pop_scope();
        Ok(result)
    }

    /// Returns `Ok(true)` if the statement unconditionally diverges (e.g. `return`).
    fn check_stmt(&mut self, stmt: &Stmt) -> Result<bool, CheckError> {
        match stmt {
            Stmt::Let {
                is_exact,
                pat,
                ty,
                value,
                span,
            } => {
                if *is_exact {
                    self.exact_floors
                        .exact_targets
                        .push(ObservableTarget::Checkpoint(span.start));
                }
                let ann_ty = match ty {
                    Some(t) => Some(self.resolve_type(t, *span)?),
                    None => None,
                };
                // Support `let buf: [M, ...] T = par for ... { buf[...] = ... };` where a shaped
                // local tensor is populated by writes inside its own `par for` initializer.
                let pre_bound_self_tensor = matches!(
                    (&pat, &ann_ty, &value.kind),
                    (
                        Pat::Ident(_, _),
                        Some(Ty::Tensor { .. }),
                        ExprKind::ParFor { .. }
                    )
                );
                if pre_bound_self_tensor {
                    if let (Pat::Ident(name, pspan), Some(ref aty)) = (pat, &ann_ty) {
                        self.check_not_shadowing_live_linear(name, *pspan)?;
                        self.define_var(name.clone(), aty.clone());
                        self.bind_pat_view_meta(pat, value, aty);
                    }
                }
                // Allow moving linear values out of `value` into `pat`.
                let val_res = self.check_expr_with_move(value, true)?;
                if let Some(expected) = &ann_ty {
                    if !(pre_bound_self_tensor && matches!(val_res.ty, Ty::Unit))
                        && !types_compatible(expected, &val_res.ty)
                    {
                        return Err(CheckError::TypeMismatch {
                            expected: expected.display_name(),
                            found: val_res.ty.display_name(),
                            span: *span,
                        });
                    }
                }
                let bind_ty = ann_ty.unwrap_or_else(|| val_res.ty.clone());

                if !pre_bound_self_tensor {
                    // Bind pattern variables into symbol table + linear env (rejects shadowing live leases & `let _ = linear`).
                    self.bind_pat_with_ty(pat, &bind_ty, true)?;

                    // Propagate ViewMeta for local owned tensors or `let alias = view;` aliases!
                    self.bind_pat_view_meta(pat, value, &bind_ty);
                }

                // Track index origin for `par for` disjointness (preserving per-element tuple origins).
                self.bind_pat_origin_from_expr(pat, value);

                // Track certified prune candidate / score.
                if let Pat::Ident(name, _) = pat {
                    if val_res.prune != PruneTrack::None {
                        self.prune_track.insert(name.clone(), val_res.prune);
                    }
                }
                Ok(val_res.diverges)
            }
            Stmt::Assign {
                target,
                value,
                span,
            } => {
                let val_res = self.check_expr(value)?;
                if val_res.ty.contains_linear() {
                    return Err(CheckError::LinearDropped {
                        detail: "cannot assign linear value into a memory view".into(),
                        span: *span,
                    });
                }
                self.check_write_target(target, *span)?;
                Ok(val_res.diverges)
            }
            Stmt::IntoAssign {
                value,
                target,
                span,
            } => {
                if self.reduce_by_index_depth == 0 {
                    return Err(CheckError::IntoAssignOutsideReduceByIndex { span: *span });
                }
                let val_res = self.check_expr(value)?;
                if let Some(view_name) = root_ident(target) {
                    if let Some(meta) = self.lookup_view(&view_name) {
                        if meta.modifier != ViewModifier::Mut {
                            return Err(CheckError::ImmutableViewWrite {
                                view: view_name,
                                span: *span,
                            });
                        }
                    }
                }
                self.check_expr(target)?;
                Ok(val_res.diverges)
            }
            Stmt::ParFor {
                pat, domain, body, ..
            } => {
                let dom_res = self.check_expr(domain)?;
                self.check_par_for_body(pat, domain, &dom_res.ty, body)?;
                Ok(false)
            }
            Stmt::SeqFor {
                pat, domain, body, ..
            } => {
                let dom_res = self.check_expr(domain)?;
                self.check_seq_for_body(pat, domain, &dom_res.ty, body)?;
                Ok(false)
            }
            Stmt::ReduceByIndex {
                pat, domain, body, ..
            } => {
                let dom_res = self.check_expr(domain)?;
                self.reduce_by_index_depth += 1;
                self.loop_depth += 1;
                self.push_scope();
                let elem_ty = domain_element_ty(&dom_res.ty, pat);
                self.bind_pat_with_ty(pat, &elem_ty, false)?;
                self.bind_pat_origin_uniform(pat);
                let res = self.check_block(body, false);
                self.pop_scope();
                self.loop_depth -= 1;
                self.reduce_by_index_depth -= 1;
                res?;
                Ok(false)
            }
            Stmt::Publish { targets, span } => {
                for t in targets {
                    if self.lookup_view(t).is_none() {
                        return Err(CheckError::UnknownIdent {
                            name: t.clone(),
                            span: *span,
                        });
                    }
                }
                Ok(false)
            }
            Stmt::Collective {
                op,
                src,
                dst,
                peer_rank,
                scope,
                is_exact: _,
                span,
            } => {
                if self.lookup_view(src).is_none() {
                    return Err(CheckError::UnknownIdent {
                        name: src.clone(),
                        span: *span,
                    });
                }
                let dst_meta = self.lookup_view(dst).ok_or_else(|| CheckError::UnknownIdent {
                    name: dst.clone(),
                    span: *span,
                })?;
                if dst_meta.modifier != ViewModifier::Mut {
                    return Err(CheckError::ImmutableViewWrite {
                        view: dst.clone(),
                        span: *span,
                    });
                }
                if op.requires_peer_rank() {
                    if peer_rank.is_none() {
                        return Err(CheckError::InvalidCollective {
                            detail: "`send_recv` requires a `peer = <rank>` operand".into(),
                            span: *span,
                        });
                    }
                    if matches!(scope, MemoryScope::Cta | MemoryScope::Device) {
                        return Err(CheckError::InvalidCollective {
                            detail: format!(
                                "`send_recv` requires `multi_gpu` or `system` memory scope, found `{scope:?}`"
                            ),
                            span: *span,
                        });
                    }
                } else if peer_rank.is_some() {
                    return Err(CheckError::InvalidCollective {
                        detail: format!(
                            "group collective `{op:?}` does not accept a `peer` operand"
                        ),
                        span: *span,
                    });
                }
                if let Some(peer) = peer_rank {
                    let pres = self.check_expr(peer)?;
                    if !matches!(
                        pres.ty,
                        Ty::Scalar(DType::I32 | DType::U32 | DType::U64) | Ty::Index
                    ) {
                        return Err(CheckError::TypeMismatch {
                            expected: "integer rank".into(),
                            found: pres.ty.display_name(),
                            span: peer.span,
                        });
                    }
                }
                Ok(false)
            }
            Stmt::Return { value, span } => {
                if let Some(v) = value {
                    let vres = self.check_expr_with_move(v, true)?;
                    if let Some(expected_ret) = &self.return_ty {
                        if !types_compatible(expected_ret, &vres.ty) {
                            return Err(CheckError::TypeMismatch {
                                expected: expected_ret.display_name(),
                                found: vres.ty.display_name(),
                                span: *span,
                            });
                        }
                    }
                } else if let Some(expected_ret) = &self.return_ty {
                    if !types_compatible(expected_ret, &Ty::Unit) {
                        return Err(CheckError::TypeMismatch {
                            expected: expected_ret.display_name(),
                            found: "()".into(),
                            span: *span,
                        });
                    }
                }
                self.check_no_leaked_leases(*span)?;
                Ok(true)
            }
            Stmt::Expr { expr, span, .. } => {
                let eres = self.check_expr(expr)?;
                // Reject dropping a linear value in statement position (e.g. bare `ticket.await();`,
                // bare `stream for item in ticket { ... };`, bare `ring.signal(...);`).
                if eres.ty.contains_linear() {
                    return Err(CheckError::LinearDropped {
                        detail: format!(
                            "expression produces linear value `{}` which is discarded",
                            eres.ty.display_name()
                        ),
                        span: *span,
                    });
                }
                Ok(eres.diverges)
            }
        }
    }

    fn check_par_for_body(
        &mut self,
        pat: &Pat,
        domain: &Expr,
        dom_ty: &Ty,
        body: &Block,
    ) -> Result<ExprResult, CheckError> {
        self.par_depth += 1;
        self.loop_depth += 1;
        self.push_scope();

        let elem_ty = domain_element_ty(dom_ty, pat);
        self.bind_pat_with_ty(pat, &elem_ty, false)?;

        let mut added_names = Vec::new();
        collect_pat_idents(pat, &mut added_names);
        let dom_form = self.domain_elem_form(domain);
        let bounds_by_var = extract_par_domain_bounds(pat, domain);

        let mut pushed_count = 0usize;
        for name in &added_names {
            let pid = self.fresh_par_var();
            let bound = bounds_by_var.get(name).cloned().flatten();
            self.par_var_bounds.insert(pid, bound.clone());
            self.active_par_vars.push((pid, self.par_depth));
            pushed_count += 1;
            let form = match &dom_form {
                IndexForm::NonUnique { .. }
                | IndexForm::NonInjective { .. }
                | IndexForm::DivModHalf { .. } => dom_form.clone(),
                IndexForm::Injective { .. } | IndexForm::Scaled { .. } | IndexForm::Invariant => {
                    let mut vars = BTreeSet::new();
                    vars.insert(pid);
                    IndexForm::Injective { vars, bound }
                }
            };
            self.define_origin(name.clone(), form);
        }

        let res = self.check_block(body, false);

        for _ in 0..pushed_count {
            self.active_par_vars.pop();
        }
        self.pop_scope();
        self.loop_depth -= 1;
        self.par_depth -= 1;

        let body_res = res?;
        // A `par for` expression yields a shaped tensor of rank = number of bound axes.
        let rank = match pat {
            Pat::Tuple(ps, _) => ps.len(),
            _ => 1,
        };
        let out_ty = match body_res.ty {
            Ty::Unit => Ty::Unit,
            Ty::Tensor {
                rank: inner_rank,
                elem,
                ..
            } => Ty::Tensor {
                rank: rank + inner_rank,
                elem,
                is_mut: true,
            },
            other => Ty::Tensor {
                rank,
                elem: Box::new(other),
                is_mut: true,
            },
        };
        Ok(ExprResult::ok(out_ty))
    }

    fn check_seq_for_body(
        &mut self,
        pat: &Pat,
        domain: &Expr,
        dom_ty: &Ty,
        body: &Block,
    ) -> Result<ExprResult, CheckError> {
        self.loop_depth += 1;
        self.push_scope();
        let elem_ty = domain_element_ty(dom_ty, pat);
        self.bind_pat_with_ty(pat, &elem_ty, false)?;
        let elem_form = self.seq_domain_elem_form(domain);
        if let (
            Pat::Tuple(pats, _),
            ExprKind::MethodCall {
                receiver, method, ..
            },
        ) = (pat, &domain.kind)
        {
            if method == "enumerate" && pats.len() == 2 {
                self.bind_pat_origin_form(&pats[0], IndexForm::Invariant);
                let rec_form = self.seq_domain_elem_form(receiver);
                self.bind_pat_origin_form(&pats[1], rec_form);
            } else {
                self.bind_pat_origin_form(pat, elem_form);
            }
        } else {
            self.bind_pat_origin_form(pat, elem_form);
        }
        let res = self.check_block(body, false);
        self.pop_scope();
        self.loop_depth -= 1;
        res
    }

    fn check_expr(&mut self, expr: &Expr) -> Result<ExprResult, CheckError> {
        self.check_expr_with_move(expr, false)
    }

    fn check_expr_with_move(
        &mut self,
        expr: &Expr,
        move_linear: bool,
    ) -> Result<ExprResult, CheckError> {
        match &expr.kind {
            ExprKind::IntLit(_, suffix) => {
                let ty = match suffix {
                    IntSuffix::I32 => Ty::Scalar(DType::I32),
                    IntSuffix::U32 => Ty::Scalar(DType::U32),
                    IntSuffix::U64 => Ty::Scalar(DType::U64),
                    IntSuffix::None => Ty::IntLit,
                };
                Ok(ExprResult::ok(ty))
            }
            ExprKind::FloatLit(_, suffix) => {
                let ty = match suffix {
                    FloatSuffix::F32 => Ty::Scalar(DType::F32),
                    FloatSuffix::F16 => Ty::Scalar(DType::F16),
                    FloatSuffix::BF16 => Ty::Scalar(DType::BF16),
                    FloatSuffix::None => Ty::FloatLit,
                };
                Ok(ExprResult::ok(ty))
            }
            ExprKind::BoolLit(_) => Ok(ExprResult::ok(Ty::Scalar(DType::Bool))),
            ExprKind::Inf => Ok(ExprResult::ok(Ty::FloatLit)),

            ExprKind::Path(segs) => {
                if segs.len() == 2 {
                    let head = &segs[0];
                    let tail = &segs[1];
                    if head == "PeekStatus" {
                        if matches!(tail.as_str(), "Pending" | "Answered" | "Failed") {
                            return Ok(ExprResult::ok(Ty::PeekStatus));
                        }
                    }
                    if head == "Chain" {
                        if matches!(tail.as_str(), "Left" | "Right") {
                            return Ok(ExprResult::ok(Ty::Opaque));
                        }
                    }
                    if let Some(edecl) = self.enums.get(head) {
                        if edecl.variants.iter().any(|v| &v.name == tail) {
                            return Ok(ExprResult::ok(Ty::Enum { name: head.clone() }));
                        }
                        return Err(CheckError::UnknownIdent {
                            name: segs.join("::"),
                            span: expr.span,
                        });
                    }
                    if self.reprs.contains_key(head) {
                        return Ok(ExprResult::ok(Ty::Opaque));
                    }
                }
                Err(CheckError::UnknownIdent {
                    name: segs.join("::"),
                    span: expr.span,
                })
            }

            ExprKind::Ident(name) => {
                if self.witness_params.contains(name) {
                    return Err(CheckError::WitnessUsedInSemantics {
                        name: name.clone(),
                        span: expr.span,
                    });
                }
                if name == "None" {
                    return Ok(ExprResult::ok(Ty::Option(Box::new(Ty::Opaque))));
                }
                if name == "zeros" {
                    return Ok(ExprResult::ok(Ty::Zeros));
                }
                if let Some(lv) = self.linear.get_mut(name) {
                    if lv.consumed {
                        return Err(CheckError::UseAfterConsumeLease {
                            name: name.clone(),
                            span: expr.span,
                        });
                    }
                    if move_linear {
                        if self.loop_depth > lv.loop_depth {
                            return Err(CheckError::LinearConsumedInLoop {
                                name: name.clone(),
                                span: expr.span,
                            });
                        }
                        lv.consumed = true;
                    }
                    let ty = match &lv.kind {
                        LinearKind::Lease {
                            payload,
                            state,
                            optional: false,
                        } => Ty::Lease {
                            payload: payload.clone(),
                            state: *state,
                        },
                        LinearKind::Lease {
                            payload,
                            state,
                            optional: true,
                        } => Ty::Option(Box::new(Ty::Lease {
                            payload: payload.clone(),
                            state: *state,
                        })),
                        LinearKind::AwaitOutcome { payload } => Ty::AwaitOutcome {
                            payload: payload.clone(),
                        },
                    };
                    return Ok(ExprResult::ok(ty));
                }
                let ty = self
                    .lookup_var(name)
                    .cloned()
                    .ok_or_else(|| CheckError::UnknownIdent {
                        name: name.clone(),
                        span: expr.span,
                    })?;
                let prune = self
                    .prune_track
                    .get(name)
                    .cloned()
                    .unwrap_or(PruneTrack::None);
                Ok(ExprResult {
                    ty,
                    prune,
                    diverges: false,
                })
            }

            ExprKind::StructLit { name, fields } => {
                let resolved_name = if name == "Self" {
                    self.self_repr
                        .ok_or_else(|| CheckError::UnknownType {
                            name: "Self".into(),
                            span: expr.span,
                        })?
                        .to_owned()
                } else {
                    name.clone()
                };
                if !self.structs.contains_key(&resolved_name)
                    && !self.reprs.contains_key(&resolved_name)
                {
                    return Err(CheckError::UnknownType {
                        name: resolved_name,
                        span: expr.span,
                    });
                }
                for (fname, val) in fields {
                    if let Some(e) = val {
                        self.check_expr(e)?;
                    } else {
                        // Shorthand field `Foo { x }` refers to local ident `x`.
                        if self.lookup_var(fname).is_none() {
                            return Err(CheckError::UnknownIdent {
                                name: fname.clone(),
                                span: expr.span,
                            });
                        }
                    }
                }
                Ok(ExprResult::ok(Ty::Struct {
                    name: resolved_name,
                }))
            }

            ExprKind::Tuple(elems) => {
                let mut ts = Vec::with_capacity(elems.len());
                for e in elems {
                    let r = self.check_expr_with_move(e, move_linear)?;
                    ts.push(r.ty);
                }
                Ok(ExprResult::ok(Ty::Tuple(ts)))
            }

            ExprKind::Unary { op, expr: inner } => match op {
                UnaryOp::RefMut => {
                    self.check_write_target(inner, expr.span)?;
                    let r = self.check_expr(inner)?;
                    Ok(ExprResult::ok(r.ty))
                }
                UnaryOp::Not => {
                    let r = self.check_expr(inner)?;
                    if !r.ty.is_bool() && !r.ty.is_integer_like() {
                        return Err(CheckError::InvalidUnaryOp {
                            op: "!".into(),
                            operand: r.ty.display_name(),
                            span: expr.span,
                        });
                    }
                    Ok(ExprResult::ok(r.ty))
                }
                UnaryOp::Neg => {
                    let r = self.check_expr(inner)?;
                    if !r.ty.is_numeric() {
                        return Err(CheckError::InvalidUnaryOp {
                            op: "-".into(),
                            operand: r.ty.display_name(),
                            span: expr.span,
                        });
                    }
                    Ok(ExprResult::ok(r.ty))
                }
            },

            ExprKind::Binary { op, lhs, rhs } => {
                let lr = self.check_expr(lhs)?;
                let rr = self.check_expr(rhs)?;
                let res_ty = check_binary_op(*op, &lr.ty, &rr.ty, expr.span)?;
                // Any arithmetic mutation destroys certified prune candidate/score status!
                Ok(ExprResult::ok(res_ty))
            }

            ExprKind::Range { start, end } => {
                let sr = self.check_expr(start)?;
                let er = self.check_expr(end)?;
                if !sr.ty.is_integer_like() {
                    return Err(CheckError::TypeMismatch {
                        expected: "integer/Index".into(),
                        found: sr.ty.display_name(),
                        span: start.span,
                    });
                }
                if !er.ty.is_integer_like() {
                    return Err(CheckError::TypeMismatch {
                        expected: "integer/Index".into(),
                        found: er.ty.display_name(),
                        span: end.span,
                    });
                }
                Ok(ExprResult::ok(Ty::Domain(Box::new(Ty::Index))))
            }

            ExprKind::Call {
                callee,
                type_args,
                args,
            } => self.check_call(callee, type_args, args, move_linear, expr.span),

            ExprKind::MethodCall {
                receiver,
                method,
                args,
            } => self.check_method_call(receiver, method, args, expr.span),

            ExprKind::Field { receiver, field } => {
                let rec = self.check_expr(receiver)?;
                if rec.prune == PruneTrack::CertifiedCandidate && field == "bounded_score" {
                    return Ok(ExprResult {
                        ty: Ty::Scalar(DType::F32),
                        prune: PruneTrack::CertifiedScore,
                        diverges: false,
                    });
                }
                if matches!(rec.ty, Ty::PruneCandidate) {
                    return match field.as_str() {
                        "bounded_score" | "base_value" => {
                            Ok(ExprResult::ok(Ty::Scalar(DType::F32)))
                        }
                        _ => Err(CheckError::UnknownField {
                            ty: "PruneCandidate".into(),
                            field: field.clone(),
                            span: expr.span,
                        }),
                    };
                }
                if matches!(rec.ty, Ty::TopKEntry) {
                    return match field.as_str() {
                        "index" => Ok(ExprResult::ok(Ty::Opaque)),
                        "value" => Ok(ExprResult::ok(Ty::Scalar(DType::F32))),
                        _ => Err(CheckError::UnknownField {
                            ty: "TopKEntry".into(),
                            field: field.clone(),
                            span: expr.span,
                        }),
                    };
                }
                if matches!(rec.ty, Ty::Range) {
                    return match field.as_str() {
                        "start" | "end" => Ok(ExprResult::ok(Ty::Index)),
                        _ => Err(CheckError::UnknownField {
                            ty: "Range".into(),
                            field: field.clone(),
                            span: expr.span,
                        }),
                    };
                }
                if let Ty::Struct { name } = &rec.ty {
                    if let Some(sdecl) = self.structs.get(name) {
                        if let Some(fld) = sdecl.fields.iter().find(|f| &f.name == field) {
                            let fty = validate_type_expr(
                                &fld.ty,
                                fld.span,
                                &self.dim_names,
                                &self.repr_bounds,
                                self.enums,
                                self.structs,
                                self.reprs,
                                self.consts,
                                self.self_repr,
                                false,
                            )
                            .unwrap_or(Ty::Opaque);
                            return Ok(ExprResult::ok(fty));
                        }
                        return Err(CheckError::UnknownField {
                            ty: name.clone(),
                            field: field.clone(),
                            span: expr.span,
                        });
                    }
                    if let Some(rdecl) = self.reprs.get(name) {
                        if let Some(plane) = rdecl.planes.iter().find(|p| &p.name == field) {
                            let pty = validate_type_expr(
                                &plane.ty,
                                plane.span,
                                &self.dim_names,
                                &self.repr_bounds,
                                self.enums,
                                self.structs,
                                self.reprs,
                                self.consts,
                                Some(&rdecl.name),
                                false,
                            )?;
                            return Ok(ExprResult::ok(pty));
                        }
                        return Err(CheckError::UnknownField {
                            ty: name.clone(),
                            field: field.clone(),
                            span: expr.span,
                        });
                    }
                    // External payload struct (e.g. `r.view().field`)
                    return Ok(ExprResult::ok(Ty::Opaque));
                }
                if matches!(rec.ty, Ty::Opaque) {
                    return Ok(ExprResult::ok(Ty::Opaque));
                }
                Err(CheckError::UnknownField {
                    ty: rec.ty.display_name(),
                    field: field.clone(),
                    span: expr.span,
                })
            }

            ExprKind::Index { receiver, indices } => {
                let rec = self.check_expr(receiver)?;
                for idx in indices {
                    match idx {
                        IndexArg::Expr(e) => {
                            let ir = self.check_expr(e)?;
                            if !ir.ty.is_integer_like() {
                                return Err(CheckError::TypeMismatch {
                                    expected: "integer/Index".into(),
                                    found: ir.ty.display_name(),
                                    span: e.span,
                                });
                            }
                        }
                        IndexArg::FullSlice => {}
                        IndexArg::RangeSlice(a, b) => {
                            let ar = self.check_expr(a)?;
                            let br = self.check_expr(b)?;
                            if !ar.ty.is_integer_like() {
                                return Err(CheckError::TypeMismatch {
                                    expected: "integer/Index".into(),
                                    found: ar.ty.display_name(),
                                    span: a.span,
                                });
                            }
                            if !br.ty.is_integer_like() {
                                return Err(CheckError::TypeMismatch {
                                    expected: "integer/Index".into(),
                                    found: br.ty.display_name(),
                                    span: b.span,
                                });
                            }
                        }
                    }
                }
                match rec.ty {
                    Ty::Tensor { rank, elem, is_mut } => {
                        if indices.len() != rank {
                            return Err(CheckError::InvalidIndexRank {
                                view: root_ident(receiver).unwrap_or_else(|| "<expr>".into()),
                                expected: rank,
                                found: indices.len(),
                                span: expr.span,
                            });
                        }
                        let rem_rank = indices
                            .iter()
                            .filter(|i| !matches!(i, IndexArg::Expr(_)))
                            .count();
                        if rem_rank == 0 {
                            Ok(ExprResult::ok(*elem))
                        } else {
                            Ok(ExprResult::ok(Ty::Tensor {
                                rank: rem_rank,
                                elem,
                                is_mut,
                            }))
                        }
                    }
                    Ty::Opaque => Ok(ExprResult::ok(Ty::Opaque)),
                    other => Err(CheckError::TypeMismatch {
                        expected: "indexable tensor/view".into(),
                        found: other.display_name(),
                        span: expr.span,
                    }),
                }
            }

            ExprKind::Block(b) => self.check_block(b, false),

            ExprKind::If {
                cond,
                then_branch,
                else_branch,
            } => {
                let cr = self.check_expr(cond)?;
                if !cr.ty.is_bool() && !matches!(cr.ty, Ty::Opaque) {
                    return Err(CheckError::TypeMismatch {
                        expected: "bool".into(),
                        found: cr.ty.display_name(),
                        span: cond.span,
                    });
                }
                let snap = self.linear.clone();
                let t_res = self.check_block(then_branch, false)?;
                let after_then = self.linear.clone();

                if let Some(eb) = else_branch {
                    self.linear = snap;
                    let e_res = self.check_expr_with_move(eb, move_linear)?;
                    let after_else = self.linear.clone();

                    let (final_lin, diverges) = match (t_res.diverges, e_res.diverges) {
                        (true, true) => (after_then, true),
                        (true, false) => (after_else, false),
                        (false, true) => (after_then, false),
                        (false, false) => {
                            merge_branch_linear_symmetric(&after_then, &after_else, expr.span)?;
                            (after_then, false)
                        }
                    };
                    self.linear = final_lin;
                    let ty = if t_res.diverges {
                        e_res.ty
                    } else if e_res.diverges {
                        t_res.ty
                    } else if types_compatible(&t_res.ty, &e_res.ty) {
                        prefer_concrete_ty(&t_res.ty, &e_res.ty)
                    } else {
                        t_res.ty
                    };
                    let prune = if t_res.prune == e_res.prune {
                        t_res.prune
                    } else {
                        PruneTrack::None
                    };
                    Ok(ExprResult {
                        ty,
                        prune,
                        diverges,
                    })
                } else {
                    // Single-branch `if`:
                    // If `then` diverges (e.g. `if resident { return None; }`), control only continues
                    // when `cond` is false, so linear state after the `if` is `snap`.
                    // If `then` does NOT diverge, `after_then` MUST equal `snap` for all outer linear vars!
                    if !t_res.diverges {
                        merge_branch_linear_symmetric(&snap, &after_then, expr.span)?;
                    }
                    self.linear = snap;
                    Ok(ExprResult::ok(Ty::Unit))
                }
            }

            ExprKind::IfLet {
                pat,
                scrutinee,
                then_branch,
                else_branch,
            } => {
                // Check if unwrapping an `Option<Lease<P, S>>` (consumes the optional lease upfront).
                let unwrapped_lease = self.try_unwrap_optional_lease(pat, scrutinee, expr.span)?;
                let scrut_res = if unwrapped_lease.is_some() {
                    ExprResult::ok(Ty::Opaque)
                } else {
                    self.check_expr(scrutinee)?
                };

                let snap = self.linear.clone();
                self.push_scope();
                self.bind_pat_origin_from_expr(pat, scrutinee);
                self.bind_pat_view_meta_for_if_let(pat, scrutinee);

                if let Some((bound_name, payload, state, pspan)) = &unwrapped_lease {
                    self.check_not_shadowing_live_linear(bound_name, *pspan)?;
                    let inner_ty = Ty::Lease {
                        payload: payload.clone(),
                        state: *state,
                    };
                    self.define_var(bound_name.clone(), inner_ty);
                    self.linear.insert(
                        bound_name.clone(),
                        LinearVar {
                            kind: LinearKind::Lease {
                                payload: payload.clone(),
                                state: *state,
                                optional: false,
                            },
                            consumed: false,
                            span: *pspan,
                            loop_depth: self.loop_depth,
                        },
                    );
                } else {
                    self.bind_pat_with_ty(pat, &scrut_res.ty, true)?;
                }

                let t_res = self.check_block(then_branch, false)?;
                if let Some((bound_name, payload, state, pspan)) = &unwrapped_lease {
                    if let Some(lv) = self.linear.remove(bound_name) {
                        if !t_res.diverges && !lv.consumed {
                            self.pop_scope();
                            return Err(CheckError::LeakedLease {
                                name: bound_name.clone(),
                                payload: payload.clone(),
                                state: *state,
                                span: *pspan,
                            });
                        }
                    }
                }
                let after_then = self.linear.clone();
                self.pop_scope();

                if let Some(eb) = else_branch {
                    self.linear = snap;
                    let e_res = self.check_expr_with_move(eb, move_linear)?;
                    let after_else = self.linear.clone();

                    let (final_lin, diverges) = match (t_res.diverges, e_res.diverges) {
                        (true, true) => (after_then, true),
                        (true, false) => (after_else, false),
                        (false, true) => (after_then, false),
                        (false, false) => {
                            merge_branch_linear_symmetric(&after_then, &after_else, expr.span)?;
                            (after_then, false)
                        }
                    };
                    self.linear = final_lin;
                    let ty = if t_res.diverges {
                        e_res.ty
                    } else if e_res.diverges {
                        t_res.ty
                    } else {
                        prefer_concrete_ty(&t_res.ty, &e_res.ty)
                    };
                    let prune = if t_res.prune == e_res.prune {
                        t_res.prune
                    } else {
                        PruneTrack::None
                    };
                    Ok(ExprResult {
                        ty,
                        prune,
                        diverges,
                    })
                } else {
                    if !t_res.diverges {
                        merge_branch_linear_symmetric(&snap, &after_then, expr.span)?;
                    }
                    self.linear = snap;
                    Ok(ExprResult::ok(Ty::Unit))
                }
            }

            ExprKind::Match { scrutinee, arms } => {
                // Evaluate scrutinee (moving any linear `AwaitOutcome` or `ticket.await()`).
                let scrut_res = self.check_expr_with_move(scrutinee, true)?;
                if let Ty::AwaitOutcome { payload } = &scrut_res.ty {
                    return self.check_await_match(payload, arms, move_linear, expr.span);
                }

                let snap = self.linear.clone();
                let mut first_after: Option<BTreeMap<String, LinearVar>> = None;
                let mut arm_ty: Option<Ty> = None;
                let mut all_diverge = !arms.is_empty();

                for arm in arms {
                    self.linear = snap.clone();
                    self.push_scope();
                    self.bind_pat_with_ty(&arm.pat, &scrut_res.ty, true)?;
                    let ares = self.check_expr_with_move(&arm.body, move_linear)?;
                    self.pop_scope();

                    if !ares.diverges {
                        all_diverge = false;
                        if let Some(ref prev) = first_after {
                            merge_branch_linear_symmetric(prev, &self.linear, arm.span)?;
                        } else {
                            first_after = Some(self.linear.clone());
                        }
                        arm_ty = Some(match arm_ty {
                            None => ares.ty,
                            Some(prev) => prefer_concrete_ty(&prev, &ares.ty),
                        });
                    }
                }
                if let Some(final_lin) = first_after {
                    self.linear = final_lin;
                } else {
                    self.linear = snap;
                }
                Ok(ExprResult {
                    ty: if all_diverge {
                        Ty::Never
                    } else {
                        arm_ty.unwrap_or(Ty::Unit)
                    },
                    prune: PruneTrack::None,
                    diverges: all_diverge,
                })
            }

            ExprKind::ParFor { pat, domain, body } => {
                let dom_res = self.check_expr(domain)?;
                self.check_par_for_body(pat, domain, &dom_res.ty, body)
            }

            ExprKind::StreamFor { pat, domain, body } => {
                // Arbitrary receiver expression evaluating to `Lease<P, InFlight>`!
                let dom_res = self.check_expr_with_move(domain, true)?;
                match dom_res.ty {
                    Ty::Lease {
                        payload,
                        state: LeaseState::InFlight,
                    } => {
                        self.loop_depth += 1;
                        self.push_scope();
                        let item_ty = Ty::StreamItem {
                            payload: payload.clone(),
                        };
                        self.bind_pat_with_ty(pat, &item_ty, false)?;
                        let res = self.check_block(body, false);
                        self.pop_scope();
                        self.loop_depth -= 1;
                        res?;
                        Ok(ExprResult::ok(Ty::AwaitOutcome { payload }))
                    }
                    Ty::Lease { state, .. } => Err(CheckError::InvalidLeaseState {
                        name: root_ident(domain).unwrap_or_else(|| "<lease>".into()),
                        expected: LeaseState::InFlight,
                        found: state,
                        span: domain.span,
                    }),
                    other => Err(CheckError::InvalidRingCall {
                        method: "stream".into(),
                        detail: format!(
                            "`stream for` expects a `Lease<P, InFlight>`, found `{}`",
                            other.display_name()
                        ),
                        span: domain.span,
                    }),
                }
            }

            ExprKind::Reduce {
                law,
                prune,
                pat,
                domain,
                body,
            } => {
                let dom_res = self.check_expr(domain)?;
                self.loop_depth += 1;
                self.push_scope();
                let prev_prune = self.prune_track.clone();
                let elem_ty = domain_element_ty(&dom_res.ty, pat);
                self.bind_pat_with_ty(pat, &elem_ty, false)?;
                self.bind_pat_origin_uniform(pat);
                let body_res = self.check_block(body, false)?;
                if let Some(pclause) = prune {
                    self.check_prune_clause(law, pclause, body)?;
                }
                self.prune_track = prev_prune;
                self.pop_scope();
                self.loop_depth -= 1;

                let ret_ty = reduce_law_result_ty(law, &body_res.ty);
                Ok(ExprResult::ok(ret_ty))
            }

            ExprKind::Scan {
                init,
                pat,
                domain,
                body,
                ..
            } => {
                let init_res = self.check_expr(init)?;
                let dom_res = self.check_expr(domain)?;
                self.loop_depth += 1;
                self.push_scope();
                let elem_ty = domain_element_ty(&dom_res.ty, pat);
                self.bind_pat_with_ty(pat, &elem_ty, false)?;
                let elem_form = self.seq_domain_elem_form(domain);
                self.bind_pat_origin_form(pat, elem_form);
                let _body_res = self.check_block(body, false)?;
                self.pop_scope();
                self.loop_depth -= 1;
                // Scan may return `init_ty` or `(state, outputs)` depending on destructuring;
                // return `Opaque` when state+outputs tuple is used, or `init_res.ty` if known.
                let _ = init_res;
                Ok(ExprResult::ok(Ty::Opaque))
            }

            ExprKind::Contract {
                pat,
                domain,
                lhs,
                rhs,
            } => {
                let dom_res = self.check_expr(domain)?;
                self.loop_depth += 1;
                self.push_scope();
                let elem_ty = domain_element_ty(&dom_res.ty, pat);
                self.bind_pat_with_ty(pat, &elem_ty, false)?;
                self.check_expr(lhs)?;
                self.check_expr(rhs)?;
                self.pop_scope();
                self.loop_depth -= 1;
                Ok(ExprResult::ok(Ty::Scalar(DType::F32)))
            }
        }
    }

    fn check_call(
        &mut self,
        callee: &Expr,
        type_args: &[GenericArgAst],
        args: &[Expr],
        move_linear: bool,
        span: Span,
    ) -> Result<ExprResult, CheckError> {
        // Validate explicit type arguments if any (allowing bare `dim` / staged `const` names).
        for targ in type_args {
            match targ {
                GenericArgAst::Type(t) => {
                    if let TypeExpr::Named { name, args: aargs } = t {
                        if aargs.is_empty()
                            && (self.dim_names.contains(name) || self.consts.contains_key(name))
                        {
                            continue;
                        }
                    }
                    self.resolve_type(t, span)?;
                }
                GenericArgAst::Expr(e) => {
                    self.check_expr(e)?;
                }
                GenericArgAst::Wildcard => {}
            }
        }

        // Handle path callees like `ExpertSlot::Tier(tr)`, `Chain::Left(t)`, `AffineK8::encode(x)`.
        if let ExprKind::Path(segs) = &callee.kind {
            for a in args {
                self.check_expr_with_move(a, move_linear)?;
            }
            if segs.len() == 2 {
                let head = &segs[0];
                let tail = &segs[1];
                if head == "Chain" && matches!(tail.as_str(), "Left" | "Right") {
                    return Ok(ExprResult::ok(Ty::Opaque));
                }
                if let Some(edecl) = self.enums.get(head) {
                    if edecl.variants.iter().any(|v| &v.name == tail) {
                        return Ok(ExprResult::ok(Ty::Enum { name: head.clone() }));
                    }
                    return Err(CheckError::UnknownIdent {
                        name: segs.join("::"),
                        span: callee.span,
                    });
                }
                if let Some(rdecl) = self.reprs.get(head) {
                    if rdecl.methods.iter().any(|m| &m.name == tail) {
                        return Ok(ExprResult::ok(Ty::Opaque));
                    }
                }
            }
            return Err(CheckError::UnknownIdent {
                name: segs.join("::"),
                span: callee.span,
            });
        }

        let ExprKind::Ident(fname) = &callee.kind else {
            self.check_expr(callee)?;
            for a in args {
                self.check_expr(a)?;
            }
            return Ok(ExprResult::ok(Ty::Opaque));
        };

        // Special tape-packing intrinsics (`pack_tape_vh(&mut tape[dst, t_idx, ..], vh, ...)`,
        // `pack_tape_kh(&mut tape[dst, t_idx, ..], kh, ...)`): validate `&mut` target and non-unique
        // indices without requiring `vh`/`kh` to appear inside the `..` slice itself.
        if matches!(fname.as_str(), "pack_tape_vh" | "pack_tape_kh") {
            for (i, a) in args.iter().enumerate() {
                if i == 0 {
                    if let ExprKind::Unary {
                        op: UnaryOp::RefMut,
                        expr: inner,
                    } = &a.kind
                    {
                        self.check_tape_write_target(inner, a.span)?;
                        continue;
                    }
                }
                self.check_expr(a)?;
            }
            return Ok(ExprResult::ok(Ty::Unit));
        }

        // `Some(x)` constructor (allows moving a linear lease, e.g. `Some(ticket)`).
        if fname == "Some" {
            let mut arg_tys = Vec::with_capacity(args.len());
            for a in args {
                arg_tys.push(self.check_expr_with_move(a, move_linear)?.ty);
            }
            let inner = arg_tys.into_iter().next().unwrap_or(Ty::Unit);
            return Ok(ExprResult::ok(Ty::Option(Box::new(inner))));
        }

        // Check all argument expressions.
        let mut arg_tys = Vec::with_capacity(args.len());
        for a in args {
            arg_tys.push(self.check_expr(a)?.ty);
        }

        // Scalar casts: `f32(x)`, `f16(x)`, `bf16(x)`, `i32(x)`, `u32(x)`, `u64(x)`, `bool(x)`.
        if let Some(dt) = scalar_cast_dtype(fname) {
            let target = Ty::Scalar(dt);
            return Ok(ExprResult::ok(lift_cast_over_arg(
                target,
                arg_tys.first(),
            )));
        }

        // Repr casts: `A(x)`, `U(x)`, `AffineK8(x)`.
        if let Some(bound) = self.repr_bounds.get(fname) {
            let target = Ty::Repr {
                name: fname.clone(),
                bound: bound.clone(),
            };
            return Ok(ExprResult::ok(lift_cast_over_arg(
                target,
                arg_tys.first(),
            )));
        }
        if self.reprs.contains_key(fname) || is_known_packed_repr_name(fname) {
            let target = Ty::Repr {
                name: fname.clone(),
                bound: None,
            };
            return Ok(ExprResult::ok(lift_cast_over_arg(
                target,
                arg_tys.first(),
            )));
        }

        // Certified prune candidate constructors.
        if fname == "gumbel_candidate" || fname == "exact_candidate" {
            return Ok(ExprResult {
                ty: Ty::PruneCandidate,
                prune: PruneTrack::CertifiedCandidate,
                diverges: false,
            });
        }

        // `chain(a, b)` iterator combinator.
        if fname == "chain" {
            if args.len() == 2 {
                let lt = domain_elem_from_ty(&arg_tys[0]);
                let rt = domain_elem_from_ty(&arg_tys[1]);
                return Ok(ExprResult::ok(Ty::Domain(Box::new(Ty::ChainItem {
                    left: Box::new(lt),
                    right: Box::new(rt),
                }))));
            }
            return Ok(ExprResult::ok(Ty::Domain(Box::new(Ty::Index))));
        }

        // `encode<T>(x)` / `decode(x)`
        if fname == "encode" {
            if let Some(GenericArgAst::Type(t)) = type_args.first() {
                let target_elem = self.resolve_type(t, span)?;
                if let Some(Ty::Tensor { rank, .. }) = arg_tys.first() {
                    return Ok(ExprResult::ok(Ty::Tensor {
                        rank: *rank,
                        elem: Box::new(target_elem),
                        is_mut: false,
                    }));
                }
                return Ok(ExprResult::ok(target_elem));
            }
            return Ok(ExprResult::ok(Ty::Opaque));
        }
        if fname == "decode" {
            if let Some(Ty::Tensor { rank, .. }) = arg_tys.first() {
                return Ok(ExprResult::ok(Ty::Tensor {
                    rank: *rank,
                    elem: Box::new(Ty::Scalar(DType::F32)),
                    is_mut: false,
                }));
            }
            return Ok(ExprResult::ok(Ty::Scalar(DType::F32)));
        }

        // Module-defined functions.
        if let Some(fdecl) = self.fn_sigs.get(fname) {
            let ret_ty = match &fdecl.return_spec {
                Some(ReturnSpec::Single { ty, .. }) => self
                    .resolve_type(ty, span)
                    .unwrap_or(Ty::Opaque),
                Some(ReturnSpec::Tuple(items)) => Ty::Tuple(
                    items
                        .iter()
                        .map(|(_, ty)| self.resolve_type(ty, span).unwrap_or(Ty::Opaque))
                        .collect(),
                ),
                None => Ty::Unit,
            };
            return Ok(ExprResult::ok(ret_ty));
        }

        // Known built-in math & kernel intrinsics.
        if let Some(ret_ty) = builtin_call_return_ty(fname, &arg_tys) {
            return Ok(ExprResult::ok(ret_ty));
        }

        Err(CheckError::UnknownIdent {
            name: fname.clone(),
            span: callee.span,
        })
    }

    fn check_method_call(
        &mut self,
        receiver: &Expr,
        method: &str,
        args: &[Expr],
        span: Span,
    ) -> Result<ExprResult, CheckError> {
        // Determine whether this method consumes a linear receiver.
        let consumes_receiver = matches!(method, "retire" | "drain_and_retire" | "drain" | "await");

        // Evaluate receiver (moving if consuming a linear lease, or inspecting without moving for `.view()`/`.signal()`/`.peek()`).
        let rec = self.check_expr_with_move(receiver, consumes_receiver)?;

        // 1. `.view()` / `.views()` projection rights on PeekStatus, StreamItem, and Lease (for ANY receiver expr!).
        if method == "view" || method == "views" {
            if matches!(rec.ty, Ty::PeekStatus) {
                return Err(CheckError::PeekHasNoPayloadRights {
                    name: root_ident(receiver).unwrap_or_else(|| "ring.peek(...)".into()),
                    span,
                });
            }
            if let Ty::StreamItem { payload } = &rec.ty {
                return Ok(ExprResult::ok(Ty::Struct {
                    name: payload.clone(),
                }));
            }
            if let Ty::Lease { payload, state } = &rec.ty {
                if *state != LeaseState::Ready {
                    return Err(CheckError::PayloadViewOutsideReadyArm {
                        lease: root_ident(receiver).unwrap_or_else(|| "<lease>".into()),
                        state: *state,
                        span,
                    });
                }
                return Ok(ExprResult::ok(Ty::Struct {
                    name: payload.clone(),
                }));
            }
        }

        // 2. Token-receiver linear lease operations on ANY expression of type `Lease` or `AwaitOutcome`:
        if let Ty::Lease { payload, state } = &rec.ty {
            match method {
                "retire" => {
                    if !args.is_empty() {
                        return Err(CheckError::InvalidRingCall {
                            method: "retire".into(),
                            detail: "token-receiver `.retire()` takes 0 arguments".into(),
                            span,
                        });
                    }
                    if *state != LeaseState::Ready {
                        return Err(CheckError::InvalidLeaseState {
                            name: root_ident(receiver).unwrap_or_else(|| "<lease>".into()),
                            expected: LeaseState::Ready,
                            found: *state,
                            span,
                        });
                    }
                    return Ok(ExprResult::ok(Ty::Unit));
                }
                "drain_and_retire" | "drain" => {
                    if !args.is_empty() {
                        return Err(CheckError::InvalidRingCall {
                            method: method.into(),
                            detail: format!("token-receiver `.{method}()` takes 0 arguments"),
                            span,
                        });
                    }
                    if *state != LeaseState::Draining {
                        return Err(CheckError::InvalidLeaseState {
                            name: root_ident(receiver).unwrap_or_else(|| "<lease>".into()),
                            expected: LeaseState::Draining,
                            found: *state,
                            span,
                        });
                    }
                    return Ok(ExprResult::ok(Ty::Unit));
                }
                "await" => {
                    if !args.is_empty() {
                        return Err(CheckError::InvalidRingCall {
                            method: "await".into(),
                            detail: "token-receiver `.await()` takes 0 arguments".into(),
                            span,
                        });
                    }
                    if *state != LeaseState::InFlight {
                        return Err(CheckError::InvalidLeaseState {
                            name: root_ident(receiver).unwrap_or_else(|| "<lease>".into()),
                            expected: LeaseState::InFlight,
                            found: *state,
                            span,
                        });
                    }
                    return Ok(ExprResult::ok(Ty::AwaitOutcome {
                        payload: payload.clone(),
                    }));
                }
                _ => {}
            }
        }
        if matches!(rec.ty, Ty::Option(ref inner) if matches!(inner.as_ref(), Ty::Lease { .. })) {
            if matches!(method, "retire" | "drain_and_retire" | "drain" | "await") {
                if let Ty::Option(inner) = &rec.ty {
                    if let Ty::Lease { state, .. } = inner.as_ref() {
                        return Err(CheckError::InvalidLeaseState {
                            name: root_ident(receiver).unwrap_or_else(|| "<lease>".into()),
                            expected: LeaseState::Ready,
                            found: *state,
                            span,
                        });
                    }
                }
            }
        }
        if matches!(rec.ty, Ty::AwaitOutcome { .. })
            && matches!(method, "retire" | "drain_and_retire" | "drain" | "await")
        {
            return Err(CheckError::InvalidRingCall {
                method: method.into(),
                detail: "cannot call lease method on an `AwaitOutcome`; match it first".into(),
                span,
            });
        }

        // 3. Ring operations: `ring.signal(slot, lane, epoch)` and `ring.peek(slot, lane, epoch)`.
        if let Ty::Ring { payload } = &rec.ty {
            match method {
                "signal" => {
                    if args.len() != 3 {
                        return Err(CheckError::InvalidRingCall {
                            method: "signal".into(),
                            detail: "expected 3 arguments `(slot, lane, epoch)`".into(),
                            span,
                        });
                    }
                    for a in args {
                        self.check_expr(a)?;
                    }
                    return Ok(ExprResult::ok(Ty::Lease {
                        payload: payload.clone(),
                        state: LeaseState::InFlight,
                    }));
                }
                "peek" => {
                    if args.len() != 3 {
                        return Err(CheckError::InvalidRingCall {
                            method: "peek".into(),
                            detail: "expected 3 arguments `(slot, lane, epoch)`".into(),
                            span,
                        });
                    }
                    for a in args {
                        self.check_expr(a)?;
                    }
                    return Ok(ExprResult::ok(Ty::PeekStatus));
                }
                "retire" | "drain_and_retire" | "drain" | "await" | "stream" => {
                    return Err(CheckError::InvalidRingCall {
                        method: method.into(),
                        detail: format!(
                            "`.{method}` is a token-receiver method on a `Lease`, not a `&Ring` method"
                        ),
                        span,
                    });
                }
                _ => {
                    return Err(CheckError::UnknownMethod {
                        ty: rec.ty.display_name(),
                        method: method.to_owned(),
                        span,
                    });
                }
            }
        }

        // Check method arguments for general methods.
        let mut arg_tys = Vec::with_capacity(args.len());
        for a in args {
            arg_tys.push(self.check_expr(a)?.ty);
        }

        // Builtin methods on standard types.
        match method {
            "len" => Ok(ExprResult::ok(Ty::Scalar(DType::U32))),
            "is_none" | "is_some" | "is_empty" => Ok(ExprResult::ok(Ty::Scalar(DType::Bool))),
            "unwrap" => match rec.ty {
                Ty::Option(inner) => Ok(ExprResult::ok(*inner)),
                Ty::Opaque => Ok(ExprResult::ok(Ty::Opaque)),
                other => Err(CheckError::UnknownMethod {
                    ty: other.display_name(),
                    method: "unwrap".into(),
                    span,
                }),
            },
            "unwrap_or" => match rec.ty {
                Ty::Option(inner) => Ok(ExprResult::ok(*inner)),
                Ty::Opaque => Ok(ExprResult::ok(Ty::Opaque)),
                other => Err(CheckError::UnknownMethod {
                    ty: other.display_name(),
                    method: "unwrap_or".into(),
                    span,
                }),
            },
            "split_at" => Ok(ExprResult::ok(Ty::Tuple(vec![
                Ty::Range,
                Ty::Range,
            ]))),
            "enumerate" => {
                let elem = domain_elem_from_ty(&rec.ty);
                Ok(ExprResult::ok(Ty::Domain(Box::new(Ty::Tuple(vec![
                    Ty::Scalar(DType::U32),
                    elem,
                ])))))
            }
            "zip" => {
                let lt = domain_elem_from_ty(&rec.ty);
                let rt = arg_tys
                    .first()
                    .map(domain_elem_from_ty)
                    .unwrap_or(Ty::Opaque);
                Ok(ExprResult::ok(Ty::Domain(Box::new(Ty::Tuple(vec![lt, rt])))))
            }
            "flatten" => Ok(ExprResult::ok(Ty::Domain(Box::new(Ty::Index)))),
            "meta" => Ok(ExprResult::ok(Ty::Opaque)),
            "saturating_sub" | "saturating_add" | "wrapping_add" | "wrapping_sub"
            | "min" | "max" | "abs" | "clamp" => Ok(ExprResult::ok(rec.ty)),
            _ => {
                // Check methods on declared `repr`s
                if let Ty::Repr { name, .. } | Ty::Struct { name } = &rec.ty {
                    if let Some(rdecl) = self.reprs.get(name) {
                        if rdecl.methods.iter().any(|m| m.name == method) {
                            return Ok(ExprResult::ok(Ty::Opaque));
                        }
                    }
                }
                if matches!(rec.ty, Ty::Opaque) {
                    return Ok(ExprResult::ok(Ty::Opaque));
                }
                Err(CheckError::UnknownMethod {
                    ty: rec.ty.display_name(),
                    method: method.to_owned(),
                    span,
                })
            }
        }
    }

    fn check_await_match(
        &mut self,
        payload: &str,
        arms: &[MatchArm],
        move_linear: bool,
        span: Span,
    ) -> Result<ExprResult, CheckError> {
        let mut saw_ready = false;
        let mut saw_timed_out = false;
        let mut saw_cancelled = false;

        let snap = self.linear.clone();
        let mut first_after: Option<BTreeMap<String, LinearVar>> = None;
        let mut arm_ty: Option<Ty> = None;
        let mut all_diverge = !arms.is_empty();

        for arm in arms {
            let (variant_name, bound_pat) = match &arm.pat {
                Pat::Variant { path, fields, .. } => {
                    let vname = path.last().map(String::as_str).unwrap_or("");
                    let bp = match fields {
                        VariantPatFields::Tuple(ps) if ps.len() == 1 => Some(&ps[0]),
                        _ => None,
                    };
                    (vname, bp)
                }
                _ => ("", None),
            };

            let state = match variant_name {
                "Ready" => {
                    saw_ready = true;
                    LeaseState::Ready
                }
                "TimedOut" => {
                    saw_timed_out = true;
                    LeaseState::Draining
                }
                "Cancelled" => {
                    saw_cancelled = true;
                    LeaseState::Draining
                }
                _ => continue,
            };

            // Reject `Ready(_)` / `TimedOut(_)` / `Cancelled(_)` or missing binding!
            let (bname, bspan) = match bound_pat {
                Some(Pat::Ident(id, sp)) => (id.clone(), *sp),
                _ => {
                    return Err(CheckError::LinearDropped {
                        detail: format!(
                            "await arm `{variant_name}` drops its linear lease payload (must bind to an identifier and consume it)"
                        ),
                        span: arm.span,
                    });
                }
            };

            self.linear = snap.clone();
            self.check_not_shadowing_live_linear(&bname, bspan)?;
            self.push_scope();
            self.define_var(
                bname.clone(),
                Ty::Lease {
                    payload: payload.to_owned(),
                    state,
                },
            );
            self.linear.insert(
                bname.clone(),
                LinearVar {
                    kind: LinearKind::Lease {
                        payload: payload.to_owned(),
                        state,
                        optional: false,
                    },
                    consumed: false,
                    span: bspan,
                    loop_depth: self.loop_depth,
                },
            );

            // Allow arm body to return/move the lease (e.g. `Ready(r) => Some(r)`).
            let ares = self.check_expr_with_move(&arm.body, move_linear || true)?;
            self.pop_scope();

            if let Some(lv) = self.linear.remove(&bname) {
                if !ares.diverges && !lv.consumed {
                    return Err(CheckError::LeakedLease {
                        name: bname,
                        payload: payload.to_owned(),
                        state,
                        span: bspan,
                    });
                }
            }

            if !ares.diverges {
                all_diverge = false;
                if let Some(ref prev) = first_after {
                    merge_branch_linear_symmetric(prev, &self.linear, arm.span)?;
                } else {
                    first_after = Some(self.linear.clone());
                }
                arm_ty = Some(match arm_ty {
                    None => ares.ty,
                    Some(prev) => prefer_concrete_ty(&prev, &ares.ty),
                });
            }
        }

        let mut missing = Vec::new();
        if !saw_ready {
            missing.push("Ready");
        }
        if !saw_timed_out {
            missing.push("TimedOut");
        }
        if !saw_cancelled {
            missing.push("Cancelled");
        }
        if !missing.is_empty() {
            return Err(CheckError::NonExhaustiveAwaitMatch { missing, span });
        }

        if let Some(final_lin) = first_after {
            self.linear = final_lin;
        } else {
            self.linear = snap;
        }
        Ok(ExprResult {
            ty: if all_diverge {
                Ty::Never
            } else {
                arm_ty.unwrap_or(Ty::Unit)
            },
            prune: PruneTrack::None,
            diverges: all_diverge,
        })
    }

    fn try_unwrap_optional_lease(
        &mut self,
        pat: &Pat,
        scrutinee: &Expr,
        span: Span,
    ) -> Result<Option<(String, String, LeaseState, Span)>, CheckError> {
        let ExprKind::Ident(sname) = &scrutinee.kind else {
            return Ok(None);
        };
        let Some(lv) = self.linear.get_mut(sname) else {
            return Ok(None);
        };
        if let LinearKind::Lease {
            payload,
            state,
            optional: true,
        } = &lv.kind
        {
            if lv.consumed {
                return Err(CheckError::UseAfterConsumeLease {
                    name: sname.clone(),
                    span,
                });
            }
            if self.loop_depth > lv.loop_depth {
                return Err(CheckError::LinearConsumedInLoop {
                    name: sname.clone(),
                    span,
                });
            }
            lv.consumed = true;
            let payload = payload.clone();
            let state = *state;
            match pat {
                Pat::Some(inner, _) => match inner.as_ref() {
                    Pat::Ident(bname, bspan) => {
                        return Ok(Some((bname.clone(), payload, state, *bspan)));
                    }
                    Pat::Wildcard(wspan) => {
                        return Err(CheckError::LinearDropped {
                            detail: format!(
                                "wildcard in `if let Some(_)` drops optional lease `{sname}`"
                            ),
                            span: *wspan,
                        });
                    }
                    _ => {}
                },
                Pat::Wildcard(wspan) => {
                    return Err(CheckError::LinearDropped {
                        detail: format!("wildcard drops optional lease `{sname}`"),
                        span: *wspan,
                    });
                }
                _ => {}
            }
        }
        Ok(None)
    }

    fn check_no_leaked_leases(&self, span: Span) -> Result<(), CheckError> {
        for (name, lv) in &self.linear {
            if !lv.consumed {
                let (payload, state) = linear_kind_summary(&lv.kind);
                return Err(CheckError::LeakedLease {
                    name: name.clone(),
                    payload,
                    state,
                    span,
                });
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Positive `par for` Disjointness & Structural `WriteGranularity`
    // -----------------------------------------------------------------------

    fn check_write_target(&mut self, target: &Expr, span: Span) -> Result<(), CheckError> {
        let (view_name, indices) = match &target.kind {
            ExprKind::Index { receiver, indices } => {
                // Validate receiver and index expressions & rank.
                self.check_expr(target)?;
                (root_ident(receiver), Some(indices.as_slice()))
            }
            ExprKind::Ident(name) => {
                self.check_expr(target)?;
                (Some(name.clone()), None)
            }
            _ => {
                self.check_expr(target)?;
                return Ok(());
            }
        };

        let Some(vname) = view_name else {
            return Ok(());
        };
        let Some(vmeta) = self.lookup_view(&vname).cloned() else {
            return Ok(());
        };

        if vmeta.modifier != ViewModifier::Mut {
            return Err(CheckError::ImmutableViewWrite {
                view: vname,
                span,
            });
        }

        // Collect all active `par for` variables whose scope is inside this view's declaration scope.
        let required_par_vars: BTreeSet<ParVarId> = self
            .active_par_vars
            .iter()
            .filter(|(_, depth)| *depth > vmeta.decl_par_depth)
            .map(|(id, _)| *id)
            .collect();

        if !required_par_vars.is_empty() {
            let Some(idxs) = indices else {
                // Whole-view write (`out = val`) inside `par for` is a guaranteed data race!
                return Err(CheckError::NonInjectiveParWrite {
                    view: vname,
                    detail: "whole-view assignment inside `par for` collides across all parallel iterations".into(),
                    span,
                });
            };

            // 1. Positive injectivity proof: every `ParVarId` in `required_par_vars` MUST be
            //    uniquely recovered from an `IndexArg::Expr` coordinate, and NO index may be
            //    `NonUnique` or `NonInjective` or a par-dependent `RangeSlice`.
            let mut covered_par_vars = BTreeSet::new();
            let mut div_halves: BTreeSet<(ParVarId, String)> = BTreeSet::new();
            let mut rem_halves: BTreeSet<(ParVarId, String)> = BTreeSet::new();
            for idx in idxs {
                match idx {
                    IndexArg::Expr(e) => match self.expr_index_form(e) {
                        IndexForm::NonUnique { source_view } => {
                            return Err(CheckError::NonUniqueParWrite {
                                view: vname,
                                index_source: source_view,
                                span,
                            });
                        }
                        IndexForm::NonInjective { detail } => {
                            return Err(CheckError::NonInjectiveParWrite {
                                view: vname,
                                detail,
                                span,
                            });
                        }
                        IndexForm::Injective { vars, .. } | IndexForm::Scaled { vars, .. } => {
                            covered_par_vars.extend(vars);
                        }
                        IndexForm::DivModHalf {
                            var,
                            divisor,
                            is_rem,
                        } => {
                            if is_rem {
                                rem_halves.insert((var, divisor));
                            } else {
                                div_halves.insert((var, divisor));
                            }
                        }
                        IndexForm::Invariant => {}
                    },
                    IndexArg::FullSlice => {
                        // Whole-axis slice covers no `par for` var (valid when other axes cover all par vars).
                    }
                    IndexArg::RangeSlice(a, b) => {
                        // A `RangeSlice` inside `par for` cannot prove disjointness on that axis
                        // (and if either bound depends on a par var, slices may overlap!).
                        let af = self.expr_index_form(a);
                        let bf = self.expr_index_form(b);
                        if !matches!(af, IndexForm::Invariant)
                            || !matches!(bf, IndexForm::Invariant)
                        {
                            return Err(CheckError::NonInjectiveParWrite {
                                view: vname,
                                detail: "parallel `RangeSlice` write is not provably disjoint".into(),
                                span,
                            });
                        }
                    }
                }
            }
            // A `(p / D, p % D)` pair with identical `(p, D)` is bijective and recovers `p`.
            for (var, divisor) in &div_halves {
                if rem_halves.contains(&(*var, divisor.clone())) {
                    covered_par_vars.insert(*var);
                }
            }

            if !required_par_vars.is_subset(&covered_par_vars) {
                return Err(CheckError::NonInjectiveParWrite {
                    view: vname,
                    detail: "write index does not injectively cover all enclosing `par for` loop variables".into(),
                    span,
                });
            }

            // 2. Enforce `WriteGranularity` on the packed axis (including `RangeSlice`!).
            let required_granule = vmeta
                .granularity
                .data_word_elems
                .max(vmeta.granularity.scale_block_elems.unwrap_or(1));
            if let Some(paxis) = vmeta.granularity.packed_axis {
                if required_granule > 1 {
                    match idxs.get(paxis) {
                        Some(IndexArg::Expr(idx_expr)) => {
                            if self.expr_depends_on_par_var(idx_expr) {
                                return Err(CheckError::SubGranularityParWrite {
                                    view: vname,
                                    axis: paxis,
                                    required_granule,
                                    span,
                                });
                            }
                        }
                        Some(IndexArg::RangeSlice(_, _)) => {
                            return Err(CheckError::SubGranularityParWrite {
                                view: vname,
                                axis: paxis,
                                required_granule,
                                span,
                            });
                        }
                        _ => {}
                    }
                }
            } else if let Some(ref repr_param) = vmeta.generic_repr_param {
                // Generic `T: Numeric` / `T: Repr` view written element-wise or via `RangeSlice`
                // on its last axis inside `par for`: tighten its `ReprBound` to `DenseOnly` so
                // monomorphization rejects any packed representation!
                let last = vmeta.last_axis;
                let sub_granule = match idxs.get(last) {
                    Some(IndexArg::Expr(e)) => self.expr_depends_on_par_var(e),
                    Some(IndexArg::RangeSlice(_, _)) => true,
                    _ => false,
                };
                if sub_granule {
                    self.elementwise_written_reprs.insert(repr_param.clone());
                }
            }
        }
        Ok(())
    }

    fn check_tape_write_target(&mut self, target: &Expr, span: Span) -> Result<(), CheckError> {
        self.check_expr(target)?;
        let (view_name, indices) = match &target.kind {
            ExprKind::Index { receiver, indices } => (root_ident(receiver), Some(indices.as_slice())),
            ExprKind::Ident(name) => (Some(name.clone()), None),
            _ => return Ok(()),
        };
        let Some(vname) = view_name else {
            return Ok(());
        };
        let Some(vmeta) = self.lookup_view(&vname).cloned() else {
            return Ok(());
        };
        if vmeta.modifier != ViewModifier::Mut {
            return Err(CheckError::ImmutableViewWrite { view: vname, span });
        }
        if let Some(idxs) = indices {
            for idx in idxs {
                if let IndexArg::Expr(e) = idx {
                    if let IndexForm::NonUnique { source_view } = self.expr_index_form(e) {
                        return Err(CheckError::NonUniqueParWrite {
                            view: vname,
                            index_source: source_view,
                            span,
                        });
                    }
                }
            }
        }
        Ok(())
    }

    fn expr_depends_on_par_var(&self, expr: &Expr) -> bool {
        !matches!(self.expr_index_form(expr), IndexForm::Invariant)
    }

    fn expr_index_form(&self, expr: &Expr) -> IndexForm {
        match &expr.kind {
            ExprKind::IntLit(_, _)
            | ExprKind::FloatLit(_, _)
            | ExprKind::BoolLit(_)
            | ExprKind::Inf
            | ExprKind::Path(_) => IndexForm::Invariant,

            ExprKind::Ident(name) => self.lookup_origin(name),

            ExprKind::Index { receiver, indices } => {
                // Collect par vars across all index arguments.
                let mut combined_vars = BTreeSet::new();
                let mut bad_form: Option<IndexForm> = None;
                for idx in indices {
                    match idx {
                        IndexArg::Expr(e) => match self.expr_index_form(e) {
                            IndexForm::Invariant => {}
                            IndexForm::Injective { vars, .. }
                            | IndexForm::Scaled { vars, .. } => {
                                combined_vars.extend(vars);
                            }
                            f @ (IndexForm::NonUnique { .. } | IndexForm::NonInjective { .. }) => {
                                if bad_form.is_none() {
                                    bad_form = Some(f);
                                }
                            }
                            IndexForm::DivModHalf { .. } => {
                                if bad_form.is_none() {
                                    bad_form = Some(IndexForm::NonInjective {
                                        detail: "partial div/rem index is not injective".into(),
                                    });
                                }
                            }
                        },
                        IndexArg::RangeSlice(a, b) => {
                            if self.expr_depends_on_par_var(a) || self.expr_depends_on_par_var(b) {
                                bad_form = Some(IndexForm::NonInjective {
                                    detail: "par-dependent range slice in index".into(),
                                });
                            }
                        }
                        IndexArg::FullSlice => {}
                    }
                }
                if let Some(bf) = bad_form {
                    return bf;
                }
                if combined_vars.is_empty() {
                    return IndexForm::Invariant;
                }
                if let Some(vname) = root_ident(receiver) {
                    if let Some(vmeta) = self.lookup_view(&vname) {
                        // ONLY a view with `is_unique_index` (unique_present `Index`/`OptIndex`)
                        // or `is_disjoint_range` (disjoint_segments `Range`) preserves injectivity!
                        // ALL other views (including non-unique `Index`, `Option<Index>`, `u32`, etc.)
                        // are `NonUnique`!
                        if vmeta.is_unique_index || vmeta.is_disjoint_range {
                            return IndexForm::Injective {
                                vars: combined_vars,
                                bound: None,
                            };
                        }
                        return IndexForm::NonUnique { source_view: vname };
                    }
                }
                IndexForm::NonInjective {
                    detail: "indirect lookup through uncertified view is not provably injective"
                        .into(),
                }
            }

            ExprKind::Unary {
                op: UnaryOp::Neg,
                expr: inner,
            } => self.expr_index_form(inner),

            ExprKind::Binary { op, lhs, rhs } => {
                let lf = self.expr_index_form(lhs);
                let rf = self.expr_index_form(rhs);
                match (&lf, &rf) {
                    (IndexForm::NonUnique { .. }, _) => lf,
                    (_, IndexForm::NonUnique { .. }) => rf,
                    (IndexForm::NonInjective { .. }, _) => lf,
                    (_, IndexForm::NonInjective { .. }) => rf,
                    (IndexForm::Invariant, IndexForm::Invariant) => IndexForm::Invariant,
                    (IndexForm::Injective { vars, .. }, IndexForm::Invariant) => match op {
                        BinaryOp::Add | BinaryOp::Sub => IndexForm::Injective {
                            vars: vars.clone(),
                            bound: None,
                        },
                        BinaryOp::Mul => {
                            if let Some(factors) = self.positive_stride_factors(rhs) {
                                IndexForm::Scaled {
                                    vars: vars.clone(),
                                    stride_factors: factors,
                                }
                            } else {
                                IndexForm::NonInjective {
                                    detail: "multiplication by zero or unknown factor is not injective".into(),
                                }
                            }
                        }
                        BinaryOp::Div => {
                            if vars.len() == 1 {
                                if let Some(dkey) = positive_divisor_key(rhs, &self.dim_names) {
                                    return IndexForm::DivModHalf {
                                        var: *vars.iter().next().unwrap(),
                                        divisor: dkey,
                                        is_rem: false,
                                    };
                                }
                            }
                            IndexForm::NonInjective {
                                detail: "integer division of parallel index is not injective".into(),
                            }
                        }
                        BinaryOp::Rem => {
                            if vars.len() == 1 {
                                if let Some(dkey) = positive_divisor_key(rhs, &self.dim_names) {
                                    return IndexForm::DivModHalf {
                                        var: *vars.iter().next().unwrap(),
                                        divisor: dkey,
                                        is_rem: true,
                                    };
                                }
                            }
                            IndexForm::NonInjective {
                                detail: "remainder of parallel index is not injective".into(),
                            }
                        }
                        _ => IndexForm::NonInjective {
                            detail: format!("operator `{op:?}` on parallel index is not injective"),
                        },
                    },
                    (IndexForm::Invariant, IndexForm::Injective { vars, .. }) => match op {
                        BinaryOp::Add | BinaryOp::Sub => IndexForm::Injective {
                            vars: vars.clone(),
                            bound: None,
                        },
                        BinaryOp::Mul => {
                            if let Some(factors) = self.positive_stride_factors(lhs) {
                                IndexForm::Scaled {
                                    vars: vars.clone(),
                                    stride_factors: factors,
                                }
                            } else {
                                IndexForm::NonInjective {
                                    detail: "multiplication by zero or unknown factor is not injective".into(),
                                }
                            }
                        }
                        _ => IndexForm::NonInjective {
                            detail: format!("operator `{op:?}` on parallel index is not injective"),
                        },
                    },
                    (IndexForm::Scaled { vars, stride_factors }, IndexForm::Invariant) => match op {
                        BinaryOp::Mul => {
                            if let Some(mut extra) = self.positive_stride_factors(rhs) {
                                extra.extend(stride_factors.iter().cloned());
                                IndexForm::Scaled {
                                    vars: vars.clone(),
                                    stride_factors: extra,
                                }
                            } else {
                                IndexForm::NonInjective {
                                    detail: "multiplication by zero or unknown factor is not injective".into(),
                                }
                            }
                        }
                        BinaryOp::Add | BinaryOp::Sub => IndexForm::Scaled {
                            vars: vars.clone(),
                            stride_factors: stride_factors.clone(),
                        },
                        _ => IndexForm::NonInjective {
                            detail: format!("operator `{op:?}` on scaled parallel index is not injective"),
                        },
                    },
                    (IndexForm::Invariant, IndexForm::Scaled { vars, stride_factors }) => match op {
                        BinaryOp::Mul => {
                            if let Some(mut extra) = self.positive_stride_factors(lhs) {
                                extra.extend(stride_factors.iter().cloned());
                                IndexForm::Scaled {
                                    vars: vars.clone(),
                                    stride_factors: extra,
                                }
                            } else {
                                IndexForm::NonInjective {
                                    detail: "multiplication by zero or unknown factor is not injective".into(),
                                }
                            }
                        }
                        BinaryOp::Add | BinaryOp::Sub => IndexForm::Scaled {
                            vars: vars.clone(),
                            stride_factors: stride_factors.clone(),
                        },
                        _ => IndexForm::NonInjective {
                            detail: format!("operator `{op:?}` on scaled parallel index is not injective"),
                        },
                    },
                    // Mixed-radix linearization: `p1 * stride + p2` where `p2 ∈ 0..D2` and `D2 ∈ stride_factors`!
                    (
                        IndexForm::Scaled {
                            vars: v1,
                            stride_factors,
                        },
                        IndexForm::Injective {
                            vars: v2,
                            bound: Some(d2),
                        },
                    )
                    | (
                        IndexForm::Injective {
                            vars: v2,
                            bound: Some(d2),
                        },
                        IndexForm::Scaled {
                            vars: v1,
                            stride_factors,
                        },
                    ) if *op == BinaryOp::Add
                        && v1.is_disjoint(v2)
                        && stride_factors.contains(d2) =>
                    {
                        let mut combined = v1.clone();
                        combined.extend(v2.iter().copied());
                        IndexForm::Injective {
                            vars: combined,
                            bound: None,
                        }
                    }
                    _ => IndexForm::NonInjective {
                        detail: "combining two parallel indices in one coordinate is not injective".into(),
                    },
                }
            }

            ExprKind::If {
                then_branch,
                else_branch: Some(eb),
                ..
            } => {
                let tf = then_branch
                    .tail
                    .as_ref()
                    .map(|t| self.expr_index_form(t))
                    .unwrap_or(IndexForm::Invariant);
                let ef = self.expr_index_form(eb);
                match (&tf, &ef) {
                    (
                        IndexForm::Injective { vars: v1, .. }
                        | IndexForm::Scaled { vars: v1, .. },
                        IndexForm::Injective { vars: v2, .. }
                        | IndexForm::Scaled { vars: v2, .. },
                    ) if v1 == v2 => IndexForm::Injective {
                        vars: v1.clone(),
                        bound: None,
                    },
                    (IndexForm::Invariant, IndexForm::Invariant) => IndexForm::Invariant,
                    (IndexForm::NonUnique { .. }, _) => tf,
                    (_, IndexForm::NonUnique { .. }) => ef,
                    _ => IndexForm::NonInjective {
                        detail: "conditional index branches do not agree on injective par vars".into(),
                    },
                }
            }

            ExprKind::MethodCall {
                receiver, method, ..
            } => {
                if matches!(method.as_str(), "split_at" | "enumerate" | "zip" | "flatten") {
                    return self.expr_index_form(receiver);
                }
                if self.expr_depends_on_par_var(receiver) {
                    IndexForm::NonInjective {
                        detail: format!("method `.{method}` on parallel index is not injective"),
                    }
                } else {
                    IndexForm::Invariant
                }
            }

            ExprKind::Call { callee, args, .. } => {
                if matches!(&callee.kind, ExprKind::Ident(s) if s == "chain") {
                    let mut found: Option<IndexForm> = None;
                    for a in args {
                        let f = self.expr_index_form(a);
                        match (&found, &f) {
                            (None, _) => found = Some(f),
                            (Some(prev), cur) if prev == cur => {}
                            _ => {
                                return IndexForm::NonInjective {
                                    detail: "chained domains do not share a single injective par var".into(),
                                };
                            }
                        }
                    }
                    return found.unwrap_or(IndexForm::Invariant);
                }
                if args.iter().any(|a| self.expr_depends_on_par_var(a)) {
                    IndexForm::NonInjective {
                        detail: "function call on parallel index is not provably injective".into(),
                    }
                } else {
                    IndexForm::Invariant
                }
            }

            ExprKind::Tuple(elems) => {
                let mut found: Option<IndexForm> = None;
                for e in elems {
                    let f = self.expr_index_form(e);
                    if matches!(f, IndexForm::NonUnique { .. } | IndexForm::NonInjective { .. }) {
                        return f;
                    }
                    if !matches!(f, IndexForm::Invariant) {
                        found = Some(match found {
                            None => f,
                            Some(prev) if prev == f => prev,
                            _ => IndexForm::NonInjective {
                                detail: "tuple combines distinct parallel indices".into(),
                            },
                        });
                    }
                }
                found.unwrap_or(IndexForm::Invariant)
            }

            ExprKind::Block(b) => b
                .tail
                .as_ref()
                .map(|t| self.expr_index_form(t))
                .unwrap_or(IndexForm::Invariant),

            _ => IndexForm::Invariant,
        }
    }

    fn bind_pat_origin_from_expr(&mut self, pat: &Pat, expr: &Expr) {
        match (pat, &expr.kind) {
            (Pat::Tuple(pats, _), ExprKind::Tuple(exprs)) if pats.len() == exprs.len() => {
                for (p, e) in pats.iter().zip(exprs.iter()) {
                    self.bind_pat_origin_from_expr(p, e);
                }
            }
            (Pat::Some(inner, _), _) => {
                self.bind_pat_origin_from_expr(inner, expr);
            }
            _ => {
                let form = self.expr_index_form(expr);
                self.bind_pat_origin_form(pat, form);
            }
        }
    }

    fn bind_pat_origin_form(&mut self, pat: &Pat, form: IndexForm) {
        match pat {
            Pat::Ident(s, _) => {
                self.define_origin(s.clone(), form);
            }
            Pat::Some(inner, _) => self.bind_pat_origin_form(inner, form),
            Pat::Tuple(ps, _) => {
                for p in ps {
                    self.bind_pat_origin_form(p, form.clone());
                }
            }
            Pat::Variant {
                fields: VariantPatFields::Tuple(ps),
                ..
            } => {
                for p in ps {
                    self.bind_pat_origin_form(p, form.clone());
                }
            }
            _ => {}
        }
    }

    fn bind_pat_origin_uniform(&mut self, pat: &Pat) {
        self.bind_pat_origin_form(pat, IndexForm::Invariant);
    }

    fn bind_pat_view_meta(&mut self, pat: &Pat, expr: &Expr, bind_ty: &Ty) {
        match (pat, &expr.kind) {
            (Pat::Ident(name, _), ExprKind::Ident(src)) => {
                // `let alias = out;` — propagate the exact ViewMeta (with original `decl_par_depth`!)
                if let Some(meta) = self.lookup_view(src).cloned() {
                    self.define_view(name.clone(), meta);
                    return;
                }
            }
            (Pat::Tuple(pats, _), ExprKind::Tuple(exprs)) if pats.len() == exprs.len() => {
                for (i, (p, e)) in pats.iter().zip(exprs.iter()).enumerate() {
                    let sub_ty = match bind_ty {
                        Ty::Tuple(ts) => ts.get(i).cloned().unwrap_or(Ty::Opaque),
                        _ => Ty::Opaque,
                    };
                    self.bind_pat_view_meta(p, e, &sub_ty);
                }
                return;
            }
            _ => {}
        }
        // Local owned tensor (e.g. `let x: [O, H] A = par for ...`)
        if let (Pat::Ident(name, _), Ty::Tensor { rank, is_mut, .. }) = (pat, bind_ty) {
            if self.lookup_view(name).is_none() {
                self.define_view(
                    name.clone(),
                    ViewMeta {
                        modifier: if *is_mut {
                            ViewModifier::Mut
                        } else {
                            ViewModifier::Shared
                        },
                        granularity: WriteGranularity {
                            data_word_elems: 1,
                            data_word_bytes: 4,
                            scale_block_elems: None,
                            scale_block_bytes: None,
                            packed_axis: None,
                        },
                        is_unique_index: false,
                        is_disjoint_range: false,
                        decl_par_depth: self.par_depth,
                        generic_repr_param: None,
                        last_axis: rank.saturating_sub(1),
                    },
                );
            }
        }
    }

    fn bind_pat_view_meta_for_if_let(&mut self, pat: &Pat, scrutinee: &Expr) {
        match (pat, &scrutinee.kind) {
            (Pat::Some(inner, _), ExprKind::Ident(src)) => {
                if let Pat::Ident(name, _) = inner.as_ref() {
                    if let Some(meta) = self.lookup_view(src).cloned() {
                        self.define_view(name.clone(), meta);
                    }
                }
            }
            (Pat::Tuple(pats, _), ExprKind::Tuple(exprs)) if pats.len() == exprs.len() => {
                for (p, e) in pats.iter().zip(exprs.iter()) {
                    self.bind_pat_view_meta_for_if_let(p, e);
                }
            }
            _ => {}
        }
    }

    fn seq_domain_elem_form(&self, domain: &Expr) -> IndexForm {
        match &domain.kind {
            ExprKind::Range { .. } => IndexForm::Invariant,
            ExprKind::Tuple(elems)
                if elems
                    .iter()
                    .all(|e| matches!(e.kind, ExprKind::Range { .. })) =>
            {
                IndexForm::Invariant
            }
            _ => self.expr_index_form(domain),
        }
    }

    fn domain_elem_form(&self, domain: &Expr) -> IndexForm {
        match &domain.kind {
            ExprKind::Range { .. } => IndexForm::Invariant,
            ExprKind::Tuple(elems)
                if elems
                    .iter()
                    .all(|e| matches!(e.kind, ExprKind::Range { .. })) =>
            {
                IndexForm::Invariant
            }
            _ => self.expr_index_form(domain),
        }
    }

    // -----------------------------------------------------------------------
    // PruneRule::GumbelPhiloxUpperBound structural certification check
    // -----------------------------------------------------------------------

    fn check_prune_clause(
        &self,
        _law: &LawExpr,
        prune: &PruneClause,
        body: &Block,
    ) -> Result<(), CheckError> {
        if prune.rule_name != "GumbelPhiloxUpperBound" {
            return Ok(());
        }
        if prune.args.len() != 1 {
            return Err(CheckError::UncertifiedPruneScore {
                rule: prune.rule_name.clone(),
                detail: "GumbelPhiloxUpperBound expects 1 upper-bound float argument".into(),
                span: prune.span,
            });
        }
        let mut locals: BTreeMap<String, &Expr> = BTreeMap::new();
        for stmt in &body.stmts {
            if let Stmt::Let {
                pat: Pat::Ident(name, _),
                value,
                ..
            } = stmt
            {
                locals.insert(name.clone(), value);
            }
        }
        let Some(tail) = &body.tail else {
            return Err(CheckError::UncertifiedPruneScore {
                rule: prune.rule_name.clone(),
                detail: "reduction body has no yielded candidate expression".into(),
                span: body.span,
            });
        };

        let best_expr = match &tail.kind {
            ExprKind::Tuple(elems) if elems.len() >= 2 => &elems[1],
            _ => tail.as_ref(),
        };

        if !self.expr_yields_certified_score(best_expr, &locals) {
            return Err(CheckError::UncertifiedPruneScore {
                rule: prune.rule_name.clone(),
                detail: "score must come directly from `cand.bounded_score` of a certified `gumbel_candidate(...)` (or `exact_candidate(...)`) without arbitrary arithmetic mutation".into(),
                span: tail.span,
            });
        }
        Ok(())
    }

    fn expr_yields_certified_score(&self, expr: &Expr, locals: &BTreeMap<String, &Expr>) -> bool {
        match &expr.kind {
            ExprKind::Ident(name) => {
                if self.prune_track.get(name) == Some(&PruneTrack::CertifiedScore) {
                    return true;
                }
                if let Some(def) = locals.get(name) {
                    return self.expr_yields_certified_score(def, locals);
                }
                false
            }
            ExprKind::Field { receiver, field } if field == "bounded_score" => {
                self.expr_is_certified_candidate(receiver, locals)
            }
            ExprKind::Call { callee, args, .. } => {
                if matches!(&callee.kind, ExprKind::Ident(s) if s == "Some") && args.len() == 1 {
                    return self.expr_yields_certified_score(&args[0], locals);
                }
                false
            }
            ExprKind::Tuple(elems) if !elems.is_empty() => {
                self.expr_yields_certified_score(&elems[0], locals)
            }
            ExprKind::If {
                then_branch,
                else_branch,
                ..
            } => {
                let then_ok = self.block_yields_certified_score(then_branch, locals);
                let else_ok = else_branch.as_ref().map_or(true, |eb| {
                    self.is_none_expr(eb) || self.expr_yields_certified_score(eb, locals)
                });
                then_ok && else_ok
            }
            ExprKind::Block(b) => self.block_yields_certified_score(b, locals),
            _ => false,
        }
    }

    fn block_yields_certified_score(
        &self,
        block: &Block,
        outer_locals: &BTreeMap<String, &Expr>,
    ) -> bool {
        let mut locals = outer_locals.clone();
        for stmt in &block.stmts {
            if let Stmt::Let {
                pat: Pat::Ident(name, _),
                value,
                ..
            } = stmt
            {
                locals.insert(name.clone(), value);
            }
        }
        match &block.tail {
            Some(t) => self.is_none_expr(t) || self.expr_yields_certified_score(t, &locals),
            None => false,
        }
    }

    fn expr_is_certified_candidate(&self, expr: &Expr, locals: &BTreeMap<String, &Expr>) -> bool {
        match &expr.kind {
            ExprKind::Ident(name) => {
                if self.prune_track.get(name) == Some(&PruneTrack::CertifiedCandidate) {
                    return true;
                }
                if let Some(def) = locals.get(name) {
                    return self.expr_is_certified_candidate(def, locals);
                }
                false
            }
            ExprKind::Call { callee, .. } => {
                matches!(&callee.kind, ExprKind::Ident(s) if s == "gumbel_candidate" || s == "exact_candidate")
            }
            ExprKind::If {
                then_branch,
                else_branch,
                ..
            } => {
                let t_ok = then_branch
                    .tail
                    .as_ref()
                    .is_some_and(|t| self.expr_is_certified_candidate(t, locals));
                let e_ok = else_branch
                    .as_ref()
                    .is_some_and(|e| self.expr_is_certified_candidate(e, locals));
                t_ok && e_ok
            }
            ExprKind::Block(b) => b
                .tail
                .as_ref()
                .is_some_and(|t| self.expr_is_certified_candidate(t, locals)),
            _ => false,
        }
    }

    fn is_none_expr(&self, expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::Ident(s) => s == "None",
            ExprKind::Block(b) => {
                b.stmts.is_empty() && b.tail.as_ref().is_some_and(|t| self.is_none_expr(t))
            }
            _ => false,
        }
    }
}

// ---------------------------------------------------------------------------
// Helpers for linear branch merging, binary ops, builtins, granularity, dims
// ---------------------------------------------------------------------------

fn linear_kind_summary(kind: &LinearKind) -> (String, LeaseState) {
    match kind {
        LinearKind::Lease { payload, state, .. } => (payload.clone(), *state),
        LinearKind::AwaitOutcome { payload } => (payload.clone(), LeaseState::Streaming),
    }
}

fn tail_returns_linear(expr: &Expr, linear: &BTreeMap<String, LinearVar>) -> bool {
    match &expr.kind {
        ExprKind::Ident(name) => linear.contains_key(name),
        ExprKind::Tuple(es) => es.iter().any(|e| tail_returns_linear(e, linear)),
        ExprKind::Call { callee, args, .. } => {
            matches!(&callee.kind, ExprKind::Ident(s) if s == "Some")
                && args.iter().any(|a| tail_returns_linear(a, linear))
        }
        ExprKind::Block(b) => b
            .tail
            .as_ref()
            .is_some_and(|t| tail_returns_linear(t, linear)),
        _ => false,
    }
}

/// Symmetric linear state merge across the UNION of keys in `lhs` and `rhs`.
fn merge_branch_linear_symmetric(
    lhs: &BTreeMap<String, LinearVar>,
    rhs: &BTreeMap<String, LinearVar>,
    span: Span,
) -> Result<(), CheckError> {
    let mut all_keys = BTreeSet::new();
    for k in lhs.keys() {
        all_keys.insert(k.as_str());
    }
    for k in rhs.keys() {
        all_keys.insert(k.as_str());
    }
    for name in all_keys {
        match (lhs.get(name), rhs.get(name)) {
            (Some(a), Some(b)) => {
                if a.consumed != b.consumed {
                    return Err(CheckError::InconsistentBranchLeaseState {
                        name: name.to_owned(),
                        span,
                    });
                }
            }
            (Some(a), None) if !a.consumed => {
                return Err(CheckError::InconsistentBranchLeaseState {
                    name: name.to_owned(),
                    span,
                });
            }
            (None, Some(b)) if !b.consumed => {
                return Err(CheckError::InconsistentBranchLeaseState {
                    name: name.to_owned(),
                    span,
                });
            }
            _ => {}
        }
    }
    Ok(())
}

fn check_binary_op(op: BinaryOp, lhs: &Ty, rhs: &Ty, span: Span) -> Result<Ty, CheckError> {
    match op {
        BinaryOp::And | BinaryOp::Or => {
            if (!lhs.is_bool() && !matches!(lhs, Ty::Opaque))
                || (!rhs.is_bool() && !matches!(rhs, Ty::Opaque))
            {
                return Err(CheckError::InvalidBinaryOp {
                    op: format!("{op:?}"),
                    lhs: lhs.display_name(),
                    rhs: rhs.display_name(),
                    span,
                });
            }
            Ok(Ty::Scalar(DType::Bool))
        }
        BinaryOp::Eq | BinaryOp::Ne => {
            if !types_compatible(lhs, rhs)
                && !(lhs.is_numeric() && rhs.is_numeric() && lhs.is_integer_like() == rhs.is_integer_like())
            {
                return Err(CheckError::InvalidBinaryOp {
                    op: format!("{op:?}"),
                    lhs: lhs.display_name(),
                    rhs: rhs.display_name(),
                    span,
                });
            }
            Ok(Ty::Scalar(DType::Bool))
        }
        BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge => {
            if !lhs.is_numeric() || !rhs.is_numeric() {
                return Err(CheckError::InvalidBinaryOp {
                    op: format!("{op:?}"),
                    lhs: lhs.display_name(),
                    rhs: rhs.display_name(),
                    span,
                });
            }
            Ok(Ty::Scalar(DType::Bool))
        }
        BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Rem => {
            if !lhs.is_numeric() || !rhs.is_numeric() {
                return Err(CheckError::InvalidBinaryOp {
                    op: format!("{op:?}"),
                    lhs: lhs.display_name(),
                    rhs: rhs.display_name(),
                    span,
                });
            }
            // Reject mixing concrete float with concrete int (e.g. `1u32 + 3.14f32`).
            let lhs_only_int = lhs.is_integer_like() && !matches!(lhs, Ty::Opaque);
            let rhs_only_int = rhs.is_integer_like() && !matches!(rhs, Ty::Opaque);
            let lhs_only_flt = lhs.is_float_like() && !matches!(lhs, Ty::Opaque);
            let rhs_only_flt = rhs.is_float_like() && !matches!(rhs, Ty::Opaque);
            if (lhs_only_int && rhs_only_flt) || (lhs_only_flt && rhs_only_int) {
                return Err(CheckError::InvalidBinaryOp {
                    op: format!("{op:?}"),
                    lhs: lhs.display_name(),
                    rhs: rhs.display_name(),
                    span,
                });
            }
            Ok(prefer_concrete_ty(lhs, rhs))
        }
        BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor | BinaryOp::Shl | BinaryOp::Shr => {
            if !lhs.is_integer_like() || !rhs.is_integer_like() {
                return Err(CheckError::InvalidBinaryOp {
                    op: format!("{op:?}"),
                    lhs: lhs.display_name(),
                    rhs: rhs.display_name(),
                    span,
                });
            }
            Ok(prefer_concrete_ty(lhs, rhs))
        }
    }
}

fn prefer_concrete_ty(a: &Ty, b: &Ty) -> Ty {
    match (a, b) {
        (Ty::IntLit | Ty::FloatLit | Ty::Opaque | Ty::Zeros, other) => other.clone(),
        (other, _) => other.clone(),
    }
}

fn scalar_cast_dtype(name: &str) -> Option<DType> {
    match name {
        "f32" => Some(DType::F32),
        "f16" => Some(DType::F16),
        "bf16" => Some(DType::BF16),
        "i32" => Some(DType::I32),
        "u32" => Some(DType::U32),
        "u64" => Some(DType::U64),
        "bool" => Some(DType::Bool),
        _ => None,
    }
}

fn const_type_ast_to_ty(ty: &ConstTypeAst) -> Ty {
    match ty {
        ConstTypeAst::Bool => Ty::Scalar(DType::Bool),
        ConstTypeAst::I32 => Ty::Scalar(DType::I32),
        ConstTypeAst::U32 => Ty::Scalar(DType::U32),
        ConstTypeAst::U64 => Ty::Scalar(DType::U64),
        ConstTypeAst::F32 => Ty::Scalar(DType::F32),
        ConstTypeAst::Named(n) => Ty::Enum { name: n.clone() },
        ConstTypeAst::Option(inner) => Ty::Option(Box::new(const_type_ast_to_ty(inner))),
    }
}

fn domain_element_ty(dom_ty: &Ty, pat: &Pat) -> Ty {
    match dom_ty {
        Ty::Domain(inner) => inner.as_ref().clone(),
        Ty::Tuple(elems) => {
            if elems.iter().all(|e| matches!(e, Ty::Domain(_))) {
                Ty::Tuple(
                    elems
                        .iter()
                        .map(|e| match e {
                            Ty::Domain(inner) => inner.as_ref().clone(),
                            _ => Ty::Index,
                        })
                        .collect(),
                )
            } else {
                Ty::Opaque
            }
        }
        Ty::Range => Ty::Index,
        _ => match pat {
            Pat::Tuple(ps, _) => Ty::Tuple(vec![Ty::Opaque; ps.len()]),
            _ => Ty::Opaque,
        },
    }
}

fn domain_elem_from_ty(ty: &Ty) -> Ty {
    match ty {
        Ty::Domain(inner) => inner.as_ref().clone(),
        Ty::Range => Ty::Index,
        Ty::Tensor { elem, .. } => elem.as_ref().clone(),
        _ => Ty::Opaque,
    }
}

fn reduce_law_result_ty(law: &LawExpr, body_ty: &Ty) -> Ty {
    match law {
        LawExpr::Named { name, .. } => match name.as_str() {
            "OnlineSoftmax" => Ty::Tuple(vec![
                Ty::Scalar(DType::F32),
                Ty::Scalar(DType::F32),
                Ty::Tensor {
                    rank: 1,
                    elem: Box::new(Ty::Scalar(DType::F32)),
                    is_mut: false,
                },
                Ty::Scalar(DType::Bool),
            ]),
            "TopK" => Ty::Tensor {
                rank: 1,
                elem: Box::new(Ty::TopKEntry),
                is_mut: false,
            },
            "Or" | "And" => Ty::Scalar(DType::Bool),
            "ArgMax" | "ArgMaxTieLowest" | "ArgMaxTieHighest" | "ArgMin" => Ty::Opaque,
            _ => body_ty.clone(),
        },
        LawExpr::Product { fields, .. } => match body_ty {
            Ty::Tuple(ts) if ts.len() == fields.len() => Ty::Tuple(
                fields
                    .iter()
                    .zip(ts.iter())
                    .map(|((_, l), t)| reduce_law_result_ty(l, t))
                    .collect(),
            ),
            _ => Ty::Tuple(
                fields
                    .iter()
                    .map(|(_, l)| reduce_law_result_ty(l, &Ty::Opaque))
                    .collect(),
            ),
        },
    }
}

fn builtin_call_return_ty(name: &str, arg_tys: &[Ty]) -> Option<Ty> {
    let first = arg_tys.first().cloned().unwrap_or(Ty::Scalar(DType::F32));
    match name {
        // Elementwise math (preserves arg type or returns f32)
        "min" | "max" | "clamp" | "abs" => Some(first),
        "sqrt" | "rsqrt" | "exp" | "exp2" | "log" | "log2" | "sin" | "cos" | "tanh" | "silu"
        | "gelu" | "gelu_tanh" | "relu" | "relu_sq" | "sigmoid" | "softplus" | "floor" | "ceil"
        | "round" | "rint" | "trunc" | "fma" | "pow" | "erf" | "atan2" | "copysign" | "gumbel"
        | "softmax_sink" | "rms_norm_elem" | "rotate_elem" | "token_u"
        | "softmax_pool_channel" | "silu_f32" | "gelu_f32" | "gelu_tanh_f32" | "sigmoid_f32"
        | "softplus_f32" | "sqrt_softplus" | "situ" | "logit_softcap" | "rope_cos" | "rope_sin"
        | "alibi_slope"
        | "progressive_coarse_weight"
        | "progressive_mid_weight"
        | "progressive_exact_weight"
        | "philox_gumbel"
        | "cap_logit"
        | "rht256_elem"
        | "rht_sign" => Some(Ty::Scalar(DType::F32)),
        // Predicates & range constructor
        "is_nan" | "is_finite" | "is_inf" => Some(Ty::Scalar(DType::Bool)),
        "range" => Some(Ty::Range),
        // Integer / bit / RNG intrinsics
        "quantized_code" | "quantized_code_min" | "quantized_code_max" => {
            Some(Ty::Scalar(DType::I32))
        }
        "philox" | "philox_u32" | "clz" | "ctz" | "popcnt" | "ceil_div" | "align_up"
        | "bitcast_u32" => Some(Ty::Scalar(DType::U32)),
        "bitcast_f32" => Some(Ty::Scalar(DType::F32)),
        // Domain / structured kernel helpers used across the 32 kernels_v2 files
        "online_softmax_term"
        | "online_softmax_identity"
        | "l2_norm"
        | "l2_norm_scaled"
        | "layer_norm"
        | "rms_norm"
        | "unpack_tape"
        | "unpack_ssm_tape"
        | "unpack_kimi_tape"
        | "delta_replay_step"
        | "kimi_replay_step"
        | "ssm_replay_step"
        | "householder_step"
        | "householder_step_with_innov"
        | "householder_step_taped"
        | "kimi_step"
        | "kimi_step_taped"
        | "ssm_step"
        | "ssm_step_taped"
        | "last_k_checked"
        | "publish_site"
        | "rotary_apply"
        | "rotary_pair"
        | "prepare_head"
        | "rotate_head"
        | "norm_head"
        | "block_round"
        | "fwht_256"
        | "coalesce_selected_ranges"
        | "coalesce_unit_segments"
        | "conv_step"
        | "short_conv_step"
        | "ngram_hash"
        | "markov_gate_step"
        | "select_bit"
        | "pack_bits"
        | "gathered_row" => Some(Ty::Opaque),
        _ => None,
    }
}

fn lift_cast_over_arg(target: Ty, arg: Option<&Ty>) -> Ty {
    match arg {
        Some(Ty::Tensor { rank, .. }) => Ty::Tensor {
            rank: *rank,
            elem: Box::new(target),
            is_mut: false,
        },
        Some(Ty::Opaque) => Ty::Opaque,
        _ => target,
    }
}

fn extract_par_domain_bounds(pat: &Pat, domain: &Expr) -> BTreeMap<String, Option<String>> {
    let mut out = BTreeMap::new();
    match (pat, &domain.kind) {
        (Pat::Ident(name, _), ExprKind::Range { start, end }) => {
            if matches!(start.kind, ExprKind::IntLit(0, _)) {
                match &end.kind {
                    ExprKind::Ident(dim_name) => {
                        out.insert(name.clone(), Some(dim_name.clone()));
                    }
                    ExprKind::IntLit(v, _) if *v > 0 => {
                        out.insert(name.clone(), Some(format!("lit:{v}")));
                    }
                    _ => {}
                }
            }
        }
        (Pat::Tuple(pats, _), ExprKind::Tuple(exprs)) if pats.len() == exprs.len() => {
            for (p, e) in pats.iter().zip(exprs.iter()) {
                out.extend(extract_par_domain_bounds(p, e));
            }
        }
        _ => {}
    }
    out
}

impl<'a> FnChecker<'a> {
    /// Returns the set of symbolic dimension factors if `expr` is a provably positive stride
    /// (nonzero integer literal, declared `dim` / integer `const` param, or product of those).
    /// Returns `None` for `0` or arbitrary runtime expressions!
    fn positive_stride_factors(&self, expr: &Expr) -> Option<BTreeSet<String>> {
        match &expr.kind {
            ExprKind::IntLit(v, _) => (*v != 0).then(|| {
                let mut s = BTreeSet::new();
                s.insert(format!("lit:{v}"));
                s
            }),
            ExprKind::Ident(name) => {
                if self.dim_names.contains(name) {
                    let mut s = BTreeSet::new();
                    s.insert(name.clone());
                    Some(s)
                } else {
                    None
                }
            }
            ExprKind::Binary {
                op: BinaryOp::Mul,
                lhs,
                rhs,
            } => {
                let mut lf = self.positive_stride_factors(lhs)?;
                let rf = self.positive_stride_factors(rhs)?;
                lf.extend(rf);
                Some(lf)
            }
            _ => None,
        }
    }
}

fn positive_divisor_key(expr: &Expr, dim_names: &BTreeSet<String>) -> Option<String> {
    match &expr.kind {
        ExprKind::IntLit(v, _) if *v > 0 => Some(format!("lit:{v}")),
        ExprKind::Ident(name) if dim_names.contains(name) => Some(format!("dim:{name}")),
        _ => None,
    }
}

fn eval_literal_u64(expr: &Expr) -> Option<u64> {
    match &expr.kind {
        ExprKind::IntLit(v, _) => Some(*v),
        _ => None,
    }
}

fn lower_const_type(
    ty: &ConstTypeAst,
    enums: &BTreeMap<String, EnumDecl>,
    span: Span,
) -> Result<ConstTy, CheckError> {
    match ty {
        ConstTypeAst::Bool => Ok(ConstTy::Bool),
        ConstTypeAst::I32 => Ok(ConstTy::I32),
        ConstTypeAst::U32 => Ok(ConstTy::U32),
        ConstTypeAst::U64 => Ok(ConstTy::U64),
        ConstTypeAst::F32 => Ok(ConstTy::F32Bits),
        ConstTypeAst::Option(inner) => lower_const_type(inner, enums, span),
        ConstTypeAst::Named(name) => {
            if let Some(e) = enums.get(name) {
                Ok(ConstTy::Enum {
                    name: e.name.clone(),
                    variants: e.variants.iter().map(|v| v.name.clone()).collect(),
                })
            } else {
                Err(CheckError::UnknownType {
                    name: name.clone(),
                    span,
                })
            }
        }
    }
}

/// Structurally derive `WriteGranularity` from a `registry::RepresentationInfo`.
pub(crate) fn granularity_from_representation_info(
    info: &RepresentationInfo,
    last_axis: usize,
) -> WriteGranularity {
    match &info.kind {
        RepresentationKind::Dense(dt) => WriteGranularity {
            data_word_elems: 1,
            data_word_bytes: dt.bytes(),
            scale_block_elems: None,
            scale_block_bytes: None,
            packed_axis: None,
        },
        RepresentationKind::Packed(p) => WriteGranularity {
            data_word_elems: p.group,
            data_word_bytes: p.packet_size,
            scale_block_elems: Some(p.group),
            scale_block_bytes: Some(p.packet_size),
            packed_axis: Some(last_axis),
        },
        RepresentationKind::PackedRows(r) => WriteGranularity {
            data_word_elems: r.packet.group,
            data_word_bytes: r.packet.packet_size,
            scale_block_elems: Some(r.packet.group),
            scale_block_bytes: Some(r.packet.packet_size),
            packed_axis: Some(last_axis),
        },
        RepresentationKind::External(e) => WriteGranularity {
            data_word_elems: e.logical_group,
            data_word_bytes: e.packet_size,
            scale_block_elems: Some(e.logical_group),
            scale_block_bytes: Some(e.packet_size),
            packed_axis: Some(last_axis),
        },
    }
}

/// Structurally derive `WriteGranularity` from a declarative `ReprDecl`.
fn granularity_from_repr_decl(rdecl: &ReprDecl, last_axis: usize) -> WriteGranularity {
    let group = rdecl.group.unwrap_or(1);
    if group <= 1 {
        return WriteGranularity {
            data_word_elems: 1,
            data_word_bytes: 4,
            scale_block_elems: None,
            scale_block_bytes: None,
            packed_axis: None,
        };
    }
    // Derive data-word granularity structurally from the code plane's `[words] scalar` shape.
    let mut data_word_elems = group;
    let mut data_word_bytes = 4u32;
    for plane in &rdecl.planes {
        if let TypeExpr::Shaped { shape, elem } = &plane.ty {
            if let Some(words) = shape.first().and_then(eval_literal_u64) {
                if words > 0 && u64::from(group) % words == 0 {
                    data_word_elems = (u64::from(group) / words) as u32;
                    if let TypeExpr::Scalar(dt) = elem.as_ref() {
                        data_word_bytes = dt.bytes();
                    }
                    break;
                }
            }
        }
    }
    WriteGranularity {
        data_word_elems,
        data_word_bytes,
        scale_block_elems: Some(group),
        scale_block_bytes: Some(4),
        packed_axis: Some(last_axis),
    }
}

fn lookup_registry_repr(name: &str) -> Option<crate::ids::RepresentationId> {
    registry::representation(name).or_else(|| registry::representation(&name.to_ascii_lowercase()))
}

fn known_builtin_packed_granularity(name: &str, last_axis: usize) -> Option<WriteGranularity> {
    let (data_word_elems, scale_block_elems) = match name {
        "AffineK8" | "Q8_0" | "Packed8" => (4, 32),
        "AffineV4" | "Q4_0" | "Q4_K" | "NVFP4" | "Packed4" => (8, 32),
        _ => return None,
    };
    Some(WriteGranularity {
        data_word_elems,
        data_word_bytes: 4,
        scale_block_elems: Some(scale_block_elems),
        scale_block_bytes: Some(4),
        packed_axis: Some(last_axis),
    })
}

#[allow(clippy::too_many_arguments)]
fn lower_view_type(
    param_id: ParameterId,
    modifier: ViewModifier,
    shape: &[Expr],
    elem: &TypeExpr,
    layout: Option<&LayoutAttrAst>,
    is_unique_present: bool,
    is_disjoint_segments: bool,
    dim_nats: &BTreeMap<String, NatExpr>,
    repr_bounds: &BTreeMap<String, Option<ReprBoundAst>>,
    enums: &BTreeMap<String, EnumDecl>,
    reprs: &BTreeMap<String, ReprDecl>,
    param_ids: &BTreeMap<String, ParameterId>,
    arena: &mut ExprArena,
) -> Result<(ViewType, ViewMeta, Vec<BindObligation>), CheckError> {
    let access = match modifier {
        ViewModifier::Mut => TensorAccess::Mutable,
        ViewModifier::Shared => TensorAccess::Shared,
    };
    let mut obligations = Vec::new();
    let mut dims = Vec::with_capacity(shape.len());
    for e in shape {
        dims.push(eval_dim_expr(e, dim_nats, arena)?);
    }
    let rank = dims.len();
    let last_axis = rank.saturating_sub(1);
    let (view_elem, gran, is_index, is_range, generic_repr_param) = lower_elem_type(
        param_id,
        modifier,
        elem,
        last_axis,
        is_unique_present,
        is_disjoint_segments,
        dim_nats,
        repr_bounds,
        enums,
        reprs,
        arena,
        &mut obligations,
    )?;
    let slab = match layout {
        Some(LayoutAttrAst::Slab(expr)) => {
            let rows_param = root_ident(expr).and_then(|n| param_ids.get(&n).copied());
            Some(SlabSpec {
                rows_per_slab: rows_param,
            })
        }
        _ => None,
    };
    let vt = ViewType {
        domain: ViewDomain::Rectangular(dims),
        layout: None,
        elem: view_elem,
        granularity: gran,
        backing: ViewBacking::Storage(StorageBacking {
            access,
            slab,
            record_addressed: false,
            aux_plane_params: Vec::new(),
        }),
    };
    let vmeta = ViewMeta {
        modifier,
        granularity: gran,
        is_unique_index: is_unique_present && is_index,
        is_disjoint_range: is_disjoint_segments && is_range,
        decl_par_depth: 0,
        generic_repr_param,
        last_axis,
    };
    Ok((vt, vmeta, obligations))
}

#[allow(clippy::too_many_arguments)]
fn lower_elem_type(
    param_id: ParameterId,
    modifier: ViewModifier,
    elem: &TypeExpr,
    last_axis: usize,
    is_unique_present: bool,
    is_disjoint_segments: bool,
    dim_nats: &BTreeMap<String, NatExpr>,
    repr_bounds: &BTreeMap<String, Option<ReprBoundAst>>,
    enums: &BTreeMap<String, EnumDecl>,
    reprs: &BTreeMap<String, ReprDecl>,
    arena: &mut ExprArena,
    obligations: &mut Vec<BindObligation>,
) -> Result<(ViewElem, WriteGranularity, bool, bool, Option<String>), CheckError> {
    match elem {
        TypeExpr::Scalar(dt) => Ok((
            ViewElem::Scalar(*dt),
            WriteGranularity {
                data_word_elems: 1,
                data_word_bytes: dt.bytes(),
                scale_block_elems: None,
                scale_block_bytes: None,
                packed_axis: None,
            },
            false,
            false,
            None,
        )),
        TypeExpr::Index { bound } => {
            let b = eval_dim_expr(bound, dim_nats, arena)?;
            if is_unique_present {
                obligations.push(BindObligation::UniqueIndex {
                    param: param_id,
                    bound: b,
                    ignore_absent_sentinel: None,
                });
            } else if modifier != ViewModifier::Mut {
                obligations.push(BindObligation::IndexBounds {
                    param: param_id,
                    bound: b,
                    absent_sentinel: None,
                });
            }
            Ok((
                ViewElem::Refined(RefinedIndexTy::Index {
                    bound: b,
                    storage: DType::U32,
                }),
                WriteGranularity {
                    data_word_elems: 1,
                    data_word_bytes: 4,
                    scale_block_elems: None,
                    scale_block_bytes: None,
                    packed_axis: None,
                },
                true,
                false,
                None,
            ))
        }
        TypeExpr::Option(inner) => match inner.as_ref() {
            TypeExpr::Index { bound } => {
                let b = eval_dim_expr(bound, dim_nats, arena)?;
                let sentinel = (-1i32) as u32 as u64;
                if is_unique_present {
                    obligations.push(BindObligation::UniqueIndex {
                        param: param_id,
                        bound: b,
                        ignore_absent_sentinel: Some(sentinel),
                    });
                } else if modifier != ViewModifier::Mut {
                    obligations.push(BindObligation::IndexBounds {
                        param: param_id,
                        bound: b,
                        absent_sentinel: Some(sentinel),
                    });
                }
                Ok((
                    ViewElem::Refined(RefinedIndexTy::OptIndex {
                        bound: b,
                        storage: DType::I32,
                        absent_sentinel: sentinel,
                    }),
                    WriteGranularity {
                        data_word_elems: 1,
                        data_word_bytes: 4,
                        scale_block_elems: None,
                        scale_block_bytes: None,
                        packed_axis: None,
                    },
                    true,
                    false,
                    None,
                ))
            }
            _ => Ok((
                ViewElem::Scalar(DType::F32),
                WriteGranularity {
                    data_word_elems: 1,
                    data_word_bytes: 4,
                    scale_block_elems: None,
                    scale_block_bytes: None,
                    packed_axis: None,
                },
                false,
                false,
                None,
            )),
        },
        TypeExpr::Range { bound } => {
            let b = eval_dim_expr(bound, dim_nats, arena)?;
            if modifier != ViewModifier::Mut {
                obligations.push(BindObligation::RangeBounds {
                    param: param_id,
                    bound: b,
                });
                if is_disjoint_segments {
                    obligations.push(BindObligation::SegmentDisjoint {
                        param: param_id,
                        bound: b,
                    });
                }
            }
            Ok((
                ViewElem::Refined(RefinedIndexTy::Range {
                    bound: b,
                    storage: DType::U32,
                }),
                WriteGranularity {
                    data_word_elems: 1,
                    data_word_bytes: 8,
                    scale_block_elems: None,
                    scale_block_bytes: None,
                    packed_axis: None,
                },
                false,
                true,
                None,
            ))
        }
        TypeExpr::Named { name, args } => {
            // 1. Niche-packed enum?
            if let Some(edecl) = enums.get(name) {
                // Bind enum's staged `dim` parameters to the supplied generic arguments (e.g. `WindowPlace<SLOTS>`).
                let mut enum_dim_nats = dim_nats.clone();
                for (sp, arg) in edecl.staged_params.iter().zip(args.iter()) {
                    if let StagedParamAst::Dim { name: pname, .. } = sp {
                        let resolved_nat = match arg {
                            GenericArgAst::Expr(e) => eval_dim_expr(e, dim_nats, arena).ok(),
                            GenericArgAst::Type(TypeExpr::Named { name: aname, args: aargs })
                                if aargs.is_empty() =>
                            {
                                dim_nats.get(aname).copied()
                            }
                            _ => None,
                        };
                        if let Some(nat) = resolved_nat {
                            enum_dim_nats.insert(pname.clone(), nat);
                        }
                    }
                }
                let mut variants = Vec::new();
                let mut offset: Option<NatExpr> = None;
                let mut valid_ranges = Vec::new();
                for v in &edecl.variants {
                    match &v.payload {
                        Some(TypeExpr::Index { bound }) => {
                            let b = eval_dim_expr(bound, &enum_dim_nats, arena)?;
                            let base = match offset {
                                None => NicheOffset::Const(0),
                                Some(prev) => NicheOffset::Expr(prev),
                            };
                            let lo = offset.unwrap_or_else(|| arena.nat(0));
                            let hi = arena.nat_add(lo, b);
                            valid_ranges.push((lo, hi));
                            offset = Some(hi);
                            variants.push(NicheVariant {
                                name: v.name.clone(),
                                payload: NichePayload::BoundedIndex { bound: b },
                                base_code: base,
                            });
                        }
                        _ => {
                            let sentinel = (-1i32) as u32 as u64;
                            variants.push(NicheVariant {
                                name: v.name.clone(),
                                payload: NichePayload::Unit,
                                base_code: NicheOffset::Const(sentinel),
                            });
                        }
                    }
                }
                if modifier != ViewModifier::Mut && !valid_ranges.is_empty() {
                    obligations.push(BindObligation::NicheEnumValid {
                        param: param_id,
                        valid_ranges,
                    });
                }
                let _ = args;
                return Ok((
                    ViewElem::Refined(RefinedIndexTy::NicheEnum(NicheEnumTy {
                        name: name.clone(),
                        storage: DType::I32,
                        variants,
                    })),
                    WriteGranularity {
                        data_word_elems: 1,
                        data_word_bytes: 4,
                        scale_block_elems: None,
                        scale_block_bytes: None,
                        packed_axis: None,
                    },
                    false,
                    false,
                    None,
                ));
            }
            // 2. Declarative `repr` in this module? Derive granularity structurally from `ReprDecl`!
            if let Some(rdecl) = reprs.get(name) {
                let gran = granularity_from_repr_decl(rdecl, last_axis);
                let elem = if rdecl.planes.len() > 1 {
                    ViewElem::MultiPlane(MultiPlaneQuant {
                        name: rdecl.name.clone(),
                        decoded_dtype: DType::F32,
                        planes: Vec::new(),
                        factored_accum: true,
                    })
                } else {
                    ViewElem::Scalar(DType::F32)
                };
                return Ok((elem, gran, false, false, None));
            }
            // 3. Registered representation in `crate::registry`? Derive structurally from `RepresentationInfo`!
            if let Some(repr_id) = lookup_registry_repr(name) {
                let info = registry::representation_info(repr_id);
                let gran = granularity_from_representation_info(info, last_axis);
                let ve = match &info.kind {
                    RepresentationKind::Dense(dt) => ViewElem::Scalar(*dt),
                    _ => ViewElem::Packed(repr_id),
                };
                return Ok((ve, gran, false, false, None));
            }
            // 4. Built-in multi-plane/packed repr name?
            if let Some(gran) = known_builtin_packed_granularity(name, last_axis) {
                let ve = if name.starts_with("Affine") {
                    ViewElem::MultiPlane(MultiPlaneQuant {
                        name: name.clone(),
                        decoded_dtype: DType::F32,
                        planes: Vec::new(),
                        factored_accum: true,
                    })
                } else {
                    ViewElem::Scalar(DType::F32)
                };
                return Ok((ve, gran, false, false, None));
            }
            // 5. Staged `repr` parameter (`A: Float`, `K: Numeric`, `M: MultiPlane`, `R: Repr`)
            if let Some(bound) = repr_bounds.get(name) {
                match bound {
                    Some(ReprBoundAst::MultiPlane) => {
                        let gran = WriteGranularity {
                            data_word_elems: 4,
                            data_word_bytes: 4,
                            scale_block_elems: Some(32),
                            scale_block_bytes: Some(4),
                            packed_axis: Some(last_axis),
                        };
                        return Ok((ViewElem::Scalar(DType::F32), gran, false, false, None));
                    }
                    Some(ReprBoundAst::Float) => {
                        let gran = WriteGranularity {
                            data_word_elems: 1,
                            data_word_bytes: 2,
                            scale_block_elems: None,
                            scale_block_bytes: None,
                            packed_axis: None,
                        };
                        return Ok((ViewElem::Scalar(DType::F32), gran, false, false, None));
                    }
                    None | Some(ReprBoundAst::Repr | ReprBoundAst::Numeric) => {
                        // Generic `Numeric`/`Repr`: track `generic_repr_param` so any element-wise
                        // `par for` write on the last axis tightens its bound to `DenseOnly`!
                        let gran = WriteGranularity {
                            data_word_elems: 1,
                            data_word_bytes: 2,
                            scale_block_elems: None,
                            scale_block_bytes: None,
                            packed_axis: None,
                        };
                        return Ok((
                            ViewElem::Scalar(DType::F32),
                            gran,
                            false,
                            false,
                            Some(name.clone()),
                        ));
                    }
                }
            }
            Ok((
                ViewElem::Scalar(DType::F32),
                WriteGranularity {
                    data_word_elems: 1,
                    data_word_bytes: 4,
                    scale_block_elems: None,
                    scale_block_bytes: None,
                    packed_axis: None,
                },
                false,
                false,
                None,
            ))
        }
        _ => Ok((
            ViewElem::Scalar(DType::F32),
            WriteGranularity {
                data_word_elems: 1,
                data_word_bytes: 4,
                scale_block_elems: None,
                scale_block_bytes: None,
                packed_axis: None,
            },
            false,
            false,
            None,
        )),
    }
}

/// Only conjoined (`&&`) `where` clauses prove unconditional `unique_present` / `disjoint_segments`!
/// NEVER recurse into `||` (so `false || unique_present(dst)` is NEVER treated as unique!).
fn collect_where_index_proofs(
    pred: &Expr,
    unique_present: &mut BTreeSet<String>,
    disjoint_segments: &mut BTreeSet<String>,
) {
    match &pred.kind {
        ExprKind::Binary {
            op: BinaryOp::And,
            lhs,
            rhs,
        } => {
            collect_where_index_proofs(lhs, unique_present, disjoint_segments);
            collect_where_index_proofs(rhs, unique_present, disjoint_segments);
        }
        ExprKind::Call { callee, args, .. } => {
            if let ExprKind::Ident(fname) = &callee.kind {
                if fname == "unique_present" && args.len() == 1 {
                    if let Some(p) = root_ident(&args[0]) {
                        unique_present.insert(p);
                    }
                } else if (fname == "disjoint_segments" || fname == "disjoint_ranges")
                    && args.len() == 1
                {
                    if let Some(p) = root_ident(&args[0]) {
                        disjoint_segments.insert(p);
                    }
                }
            }
        }
        _ => {}
    }
}

fn is_known_packed_repr_name(name: &str) -> bool {
    matches!(
        name,
        "Q4_K" | "Q4_0" | "Q8_0" | "NVFP4" | "AffineK8" | "AffineV4" | "Packed4" | "Packed8"
    )
}

pub(crate) fn eval_dim_expr(
    expr: &Expr,
    dim_nats: &BTreeMap<String, NatExpr>,
    arena: &mut ExprArena,
) -> Result<NatExpr, CheckError> {
    match &expr.kind {
        ExprKind::IntLit(v, _) => Ok(arena.nat(*v)),
        ExprKind::Ident(name) => dim_nats
            .get(name)
            .copied()
            .ok_or_else(|| CheckError::UnknownIdent {
                name: name.clone(),
                span: expr.span,
            }),
        ExprKind::Binary { op, lhs, rhs } => {
            let l = eval_dim_expr(lhs, dim_nats, arena)?;
            let r = eval_dim_expr(rhs, dim_nats, arena)?;
            match op {
                BinaryOp::Add => Ok(arena.nat_add(l, r)),
                BinaryOp::Sub => Ok(arena.nat_sub(l, r)),
                BinaryOp::Mul => Ok(arena.nat_mul(l, r)),
                BinaryOp::Div => Ok(arena.nat_div(l, r)),
                BinaryOp::Rem => Ok(arena.nat_rem(l, r)),
                _ => Err(CheckError::InvalidDimExpr {
                    detail: format!("unsupported operator `{op:?}` in dimension expression"),
                    span: expr.span,
                }),
            }
        }
        _ => Err(CheckError::InvalidDimExpr {
            detail: "unsupported expression in dimension position".into(),
            span: expr.span,
        }),
    }
}

fn is_optional_port_is_none(expr: &Expr, optional_ports: &BTreeSet<String>) -> bool {
    if let ExprKind::MethodCall {
        receiver,
        method,
        args,
    } = &expr.kind
    {
        if method == "is_none" && args.is_empty() {
            if let ExprKind::Ident(name) = &receiver.kind {
                return optional_ports.contains(name);
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn collect_where_obligations(
    pred: &Expr,
    param_ids: &BTreeMap<String, ParameterId>,
    optional_ports: &BTreeSet<String>,
    dim_nats: &BTreeMap<String, NatExpr>,
    arena: &mut ExprArena,
    obligations: &mut Vec<BindObligation>,
    witnesses: &mut Vec<WitnessMeta>,
    domain_pred: &mut BoolExpr,
) -> Result<(), CheckError> {
    match &pred.kind {
        ExprKind::Binary {
            op: BinaryOp::And,
            lhs,
            rhs,
        } => {
            collect_where_obligations(
                lhs,
                param_ids,
                optional_ports,
                dim_nats,
                arena,
                obligations,
                witnesses,
                domain_pred,
            )?;
            collect_where_obligations(
                rhs,
                param_ids,
                optional_ports,
                dim_nats,
                arena,
                obligations,
                witnesses,
                domain_pred,
            )?;
            Ok(())
        }
        ExprKind::Binary {
            op: BinaryOp::Or,
            lhs,
            rhs,
        } => {
            // ONLY allow optional-port guard `opt_port.is_none() || <obligation>`!
            // Never extract unconditional obligations from arbitrary `||` (e.g. `false || ...`).
            if is_optional_port_is_none(lhs, optional_ports) {
                collect_where_obligations(
                    rhs,
                    param_ids,
                    optional_ports,
                    dim_nats,
                    arena,
                    obligations,
                    witnesses,
                    domain_pred,
                )?;
            } else if is_optional_port_is_none(rhs, optional_ports) {
                collect_where_obligations(
                    lhs,
                    param_ids,
                    optional_ports,
                    dim_nats,
                    arena,
                    obligations,
                    witnesses,
                    domain_pred,
                )?;
            }
            Ok(())
        }
        ExprKind::Binary {
            op: op @ (BinaryOp::Eq | BinaryOp::Ne | BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge),
            lhs,
            rhs,
        } => {
            // Scalar parameter `> 0` obligation
            if *op == BinaryOp::Gt {
                if let (ExprKind::Ident(pname), ExprKind::IntLit(0, _)) = (&lhs.kind, &rhs.kind) {
                    if let Some(&pid) = param_ids.get(pname) {
                        obligations.push(BindObligation::ScalarPositive { param: pid });
                        return Ok(());
                    }
                }
            }
            // Divisor witness `D % k == 0`
            if *op == BinaryOp::Eq {
                if let (
                    ExprKind::Binary {
                        op: BinaryOp::Rem,
                        lhs: d,
                        rhs: div,
                    },
                    ExprKind::IntLit(0, _),
                ) = (&lhs.kind, &rhs.kind)
                {
                    if let (ExprKind::Ident(dname), ExprKind::IntLit(divisor, _)) =
                        (&d.kind, &div.kind)
                    {
                        witnesses.push(WitnessMeta {
                            name: format!("{dname}_mod_{divisor}"),
                            kind: WitnessKind::Divisor {
                                dim: dname.clone(),
                                divisor: *divisor,
                            },
                        });
                    }
                }
            }
            // Preserve dim/const arithmetic constraints (`NV % NK == 0`, `K >= 1`, `K <= 64`, `RATE >= 2`)
            // directly in `EntryDomain`!
            if let (Ok(lnat), Ok(rnat)) = (
                eval_dim_expr(lhs, dim_nats, arena),
                eval_dim_expr(rhs, dim_nats, arena),
            ) {
                let cmp = match op {
                    BinaryOp::Eq => CmpOp::Eq,
                    BinaryOp::Ne => CmpOp::Ne,
                    BinaryOp::Lt => CmpOp::Lt,
                    BinaryOp::Le => CmpOp::Le,
                    BinaryOp::Gt => CmpOp::Gt,
                    BinaryOp::Ge => CmpOp::Ge,
                    _ => unreachable!(),
                };
                let b = arena.nat_cmp(cmp, lnat, rnat);
                *domain_pred = arena.and(*domain_pred, b);
            }
            Ok(())
        }
        ExprKind::Call { callee, args, .. } => {
            if let ExprKind::Ident(fname) = &callee.kind {
                if fname == "disjoint_values" && args.len() == 2 {
                    if let (Some(l), Some(r)) = (root_ident(&args[0]), root_ident(&args[1])) {
                        if let (Some(&lpid), Some(&rpid)) = (param_ids.get(&l), param_ids.get(&r)) {
                            obligations.push(BindObligation::IndexValueDisjoint {
                                lhs: lpid,
                                rhs: rpid,
                                allow_same_index: true,
                            });
                        }
                    }
                } else if fname == "selection_capacity" && args.len() >= 3 {
                    let mut span_params = Vec::new();
                    for a in &args[..args.len() - 2] {
                        if let Some(n) = root_ident(a) {
                            if let Some(&pid) = param_ids.get(&n) {
                                span_params.push(pid);
                            }
                        }
                    }
                    if let Some(br_name) = root_ident(&args[args.len() - 2]) {
                        if let Some(&br_pid) = param_ids.get(&br_name) {
                            let bits = eval_dim_expr(&args[args.len() - 1], dim_nats, arena)?;
                            obligations.push(BindObligation::SelectionCapacity {
                                span_params,
                                block_rows_param: br_pid,
                                bitmap_bits: bits,
                            });
                        }
                    }
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn canonical_type_name(ty: &TypeExpr) -> String {
    match ty {
        TypeExpr::Named { name, .. } => name.clone(),
        TypeExpr::Scalar(dt) => dt.name().to_owned(),
        TypeExpr::Option(inner) => format!("Option<{}>", canonical_type_name(inner)),
        _ => "Unknown".into(),
    }
}

fn root_ident(expr: &Expr) -> Option<String> {
    match &expr.kind {
        ExprKind::Ident(s) => Some(s.clone()),
        ExprKind::Index { receiver, .. } | ExprKind::Field { receiver, .. } => root_ident(receiver),
        ExprKind::Unary { expr: inner, .. } => root_ident(inner),
        _ => None,
    }
}

fn collect_pat_idents(pat: &Pat, out: &mut Vec<String>) {
    match pat {
        Pat::Ident(s, _) => out.push(s.clone()),
        Pat::Tuple(ps, _) => {
            for p in ps {
                collect_pat_idents(p, out);
            }
        }
        Pat::Some(inner, _) => collect_pat_idents(inner, out),
        Pat::Variant {
            fields: VariantPatFields::Tuple(ps),
            ..
        } => {
            for p in ps {
                collect_pat_idents(p, out);
            }
        }
        Pat::Variant {
            fields: VariantPatFields::Struct(fs),
            ..
        } => {
            for (fname, sub) in fs {
                if let Some(sp) = sub {
                    collect_pat_idents(sp, out);
                } else {
                    out.push(fname.clone());
                }
            }
        }
        Pat::Wildcard(_) | Pat::None(_) | Pat::Variant { .. } => {}
    }
}
