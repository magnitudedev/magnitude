//! The crate-private checked representation.
//!
//! One `Definition` is a template checked once: its signature, `where`
//! conjuncts and body are symbolic over its own dimensions in its own
//! expression arena. A call names a family, the one argument order of its
//! members, the callee dimensions solved by the family's dimension plan, and
//! the members that apply at the call. The checked call graph is acyclic.
//!
//! Nothing here is constructible outside `check`.

use super::ownership::LocalPlace;
use super::resolve::SignatureDimension;
use crate::checked::ElementDomain;
use crate::expr::{BoolExpr, ErasedScalarExpr, ExprArena, IntExpr, SymbolId};
use crate::ids::{CapabilityId, FamilyId, FunctionId, IntrinsicId, StableFunctionId};
use crate::initialization::{InitializationContract, LoopInitialization, VisitSeparation};
use crate::intrinsics::{PrimitiveFailure, PrimitiveId};
use crate::reference_math::ReferenceScalar;
use crate::registry::BackendName;
use crate::span::Span;
use crate::types::{DType, Elem, ValueType};
use serde::{Deserialize, Serialize};

/// A local of one checked body. Parameters occupy the first locals in
/// parameter order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub(crate) struct LocalId(u32);

/// A decoded local must lie inside the locals of the definition decoding it.
impl<'de> Deserialize<'de> for LocalId {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use serde::de::Error as _;
        let index = u32::deserialize(deserializer)?;
        crate::wire::decode_local(index).map_err(D::Error::custom)?;
        Ok(Self(index))
    }
}

impl LocalId {
    pub(crate) const fn new(index: u32) -> Self {
        Self(index)
    }

    pub(crate) const fn index(self) -> usize {
        self.0 as usize
    }
}

impl std::fmt::Display for LocalId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// What a definition is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(crate) enum DefKind {
    /// A portable `fn` body.
    Body,
    /// `lower … for target:` with a body.
    Lower { target: BackendName },
}

impl DefKind {
    pub(crate) fn target(self) -> Option<BackendName> {
        match self {
            DefKind::Body => None,
            DefKind::Lower { target } => Some(target),
        }
    }
}

/// Logical call ownership of a parameter.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(crate) enum Ownership {
    Tuple(Vec<Ownership>),
    /// A plain value (scalar, index, range, tuple, opaque value).
    Value,
    /// An owned tensor that moves into the callee.
    Owned,
    /// A shared borrow (`&tensor`).
    Shared,
    /// An exclusive mutable borrow (`&mut tensor`).
    Exclusive,
    /// A host port (`&host tensor`, `&host mut tensor`): bound for what the
    /// host does once it sees the launch, reading it or (`write`) rewriting
    /// it; the body never names it.
    Host { write: bool },
}

/// How a checked definition parameter's binding reaches its elements,
/// before call-schema parameter IDs exist.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(crate) enum ParamBinding {
    Ordinary,
    Awaited,
    /// A slab port (`&slab` or `&slab(rows_param)`). When `rows_per_slab` is
    /// `Some(source_ordinal)`, it names the source parameter ordinal of the
    /// `u32` scalar parameter in the same function supplying `rows_per_slab`.
    Slab { rows_per_slab: Option<u32> },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Param {
    pub name: String,
    pub ownership: Ownership,
    /// How the parameter's binding reaches its elements.
    pub binding: ParamBinding,
    pub ty: ValueType,
    pub local: LocalId,
    pub span: Span,
}

/// A decidable applicability predicate over dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum Predicate {
    /// `expr >= 0`
    NonNegative(IntExpr),
    /// `expr == 0` (equalities and divisibility `N % c == 0`)
    Zero(IntExpr),
    /// `expr != 0`
    NonZero(IntExpr),
    /// A boolean relationship (including a disjunction) retained as a whole.
    Boolean(BoolExpr),
}

impl Predicate {
    pub(crate) fn expression(self) -> IntExpr {
        match self {
            Self::NonNegative(e) | Self::Zero(e) | Self::NonZero(e) => e,
            Self::Boolean(_) => panic!("boolean predicate requires boolean transfer"),
        }
    }
}

/// One conjunct of a `where` clause, with the source span of its comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct WhereConjunct {
    pub predicate: Predicate,
    pub span: Span,
}

/// Where a definition may be placed relative to its call site's parallel
/// participants (L13).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Placement {
    /// A `WithinEnclosingParallel` intrinsic is used outside any `parallel
    /// for` of this body.
    pub requires_enclosing_parallel: bool,
    /// A `WholeTensor` intrinsic is used by this body.
    pub forbids_enclosing_parallel: bool,
    /// A cohort intrinsic is used outside any `parallel for` of this body.
    pub requires_uniform_call_site: bool,
}

impl Placement {
    /// Whether a call site with `context` definitely cannot place this
    /// definition. An enclosing parallel loop may still come from the
    /// caller's own call site, so that requirement is decided at entry.
    pub(crate) fn excluded_by(self, context: CallContext) -> bool {
        (self.forbids_enclosing_parallel && context.enclosing_parallel)
            || (self.requires_uniform_call_site && !context.participant_uniform)
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct Definition {
    pub stable: StableFunctionId,
    pub name: String,
    pub kind: DefKind,
    /// Capability namespaces explicitly declared by this body.
    pub requires: Vec<CapabilityId>,
    pub dimensions: Vec<SignatureDimension>,
    pub elem_params: Vec<String>,
    /// Concrete elements this definition fixes where its family's contract
    /// has an element parameter.
    pub elem_bindings: Vec<(String, Elem)>,
    pub params: Vec<Param>,
    pub result: ValueType,
    /// Applicability: every conjunct must hold.
    pub predicates: Vec<WhereConjunct>,
    pub body: Body,
    pub initialization: InitializationContract,
    /// The admissible bindings of each element parameter.
    pub element_domain: ElementDomain,
    /// The one arena of every extent, bound and symbolic value above.
    pub arena: ExprArena,
    /// Index into the module's source files.
    pub file: usize,
    pub span: Span,
}

/// A connected component of same-name implementations with overlapping
/// applicability and a compatible contract.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Family {
    pub name: String,
    /// The contract body: the first declared portable body. Its meaning is
    /// the family's meaning (L2).
    pub contract: FunctionId,
    /// Portable `fn` bodies.
    pub bodies: Vec<FunctionId>,
    /// Backend `lower` bodies.
    pub lowerings: Vec<FunctionId>,
}

// ---------------------------------------------------------------------------
// Bodies
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Local {
    pub ownership: super::ownership::ValueOwnership,
    pub name: String,
    pub ty: ValueType,
    pub mutable: bool,
    pub span: Span,
    /// The symbol standing for this local's runtime integer value (index
    /// parameters, loop binders, word and quantity locals), when it has one.
    pub value: SourceValue,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Body {
    pub locals: Vec<Local>,
    pub root: Block,
    /// The function's one exit: its result values, evaluated after the whole
    /// root block (L5).
    pub result: Vec<Expr>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Block {
    pub statements: Vec<Stmt>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) enum Stmt {
    Let {
        pattern: Pattern,
        value: Expr,
        /// Value identities minted by this declaration, before later versions.
        value_bindings: Vec<(LocalId, SourceValue)>,
    },
    /// `place = value`; compound assignment is desugared by the checker.
    Assign {
        place: Place,
        value: Expr,
        /// Fresh exact-value symbols for the installed local SSA versions.
        value_bindings: Vec<(LocalId, SourceValue)>,
        /// Checker-minted proof for each parallel-captured storage root.
        authorities: Vec<ExclusiveWriteCapability>,
    },
    Loop {
        kind: LoopKind,
        binder: LocalId,
        start: Expr,
        end: Expr,
        body: Block,
        /// Captured quantity/word locals: body parameter and exit result.
        value_versions: Vec<(LocalId, SourceValue, SourceValue)>,
        initialization: LoopInitialization,
        /// L25 (I1)-(I3), recorded by the initialization pass.
        separation: VisitSeparation,
    },
    If {
        condition: Expr,
        then_body: Block,
        else_body: Block,
        /// Active source value version mapped to each branch parameter.
        capture_bindings: Vec<(LocalId, SourceValue)>,
        /// Fresh source value version mapped to each changed join result.
        join_bindings: Vec<(LocalId, SourceValue)>,
    },
    Evaluate(Expr),
}

/// The deepest a body nests: the most statements and expressions on one
/// path from its root ([`Body::nesting`]). The parser refuses source nested
/// deeper as it parses it (`DiagnosticRule::Nesting`), so no walk of the
/// source (the parser's, the checker's) recurses deeper; the checker refuses
/// a checked body nested deeper, so neither does monomorphization nor the
/// encode; and a bundle decodes only the checksummed bytes encoded from a
/// checked module, so no decode recurses deeper either.
///
/// The bound is what makes every walk of a program a bounded stack need
/// ([`WALK_STACK_BYTES`], within `seismic_threads::PROGRAM_BYTES`) rather
/// than one that follows whatever a program nests. On the 2026-11-17 LFM3
/// load's stack, the path being
/// decoded nested 9 statements and 3 expressions; 128 leaves programs an
/// order of magnitude past that.
pub(crate) const MAX_NESTING: usize = 128;

/// The most stack one level of [`MAX_NESTING`] takes in any walk of a
/// program (parsing, checking, monomorphizing, encoding, decoding) in an
/// unoptimized build, from the stack walks of programs nested 60 and 120
/// levels deep need (aarch64 macOS, 2026-11-17): a statement level's
/// monomorphization 12.8 KiB, its check 9.6 KiB and its decode about
/// 11 KiB; an expression level's or a call's 8 to 10.4 KiB. Optimized
/// levels take at most 4.3 KiB.
const WALK_LEVEL_BYTES: usize = 13 << 10;

/// The stack of a walk beside its levels: the frames above the outermost
/// level and below the innermost, which measured 48 KiB. Tuple-shaped parts
/// (patterns, places, value tuples) nest only as deep as a tuple type, a few
/// levels, within it.
const WALK_FRAME_BYTES: usize = 64 << 10;

/// The most stack any walk of a checked program needs (1.69 MiB):
/// [`MAX_NESTING`] levels and the frames around them.
const WALK_STACK_BYTES: usize = MAX_NESTING * WALK_LEVEL_BYTES + WALK_FRAME_BYTES;

// The process's threads are sized for every walk's whole need.
const _: () = assert!(WALK_STACK_BYTES <= seismic_threads::PROGRAM_BYTES);

impl Body {
    /// The most statements and expressions on one path from the body's
    /// root, each statement and each expression a level.
    pub(crate) fn nesting(&self) -> usize {
        self.result.iter().map(Expr::nesting).fold(self.root.nesting(), usize::max)
    }
}

impl Block {
    fn nesting(&self) -> usize {
        self.statements.iter().map(Stmt::nesting).max().unwrap_or(0)
    }
}

impl Stmt {
    fn nesting(&self) -> usize {
        1 + match self {
            Stmt::Let { value, .. } | Stmt::Evaluate(value) => value.nesting(),
            Stmt::Assign { place, value, .. } => place.nesting().max(value.nesting()),
            Stmt::Loop { start, end, body, .. } => start.nesting().max(end.nesting()).max(body.nesting()),
            Stmt::If { condition, then_body, else_body, .. } => {
                condition.nesting().max(then_body.nesting()).max(else_body.nesting())
            }
        }
    }
}

impl Place {
    fn nesting(&self) -> usize {
        match self {
            Place::Local(_) => 0,
            Place::Element { indices, .. } => indices_nesting(indices),
            Place::Tuple(places) => places.iter().map(Place::nesting).max().unwrap_or(0),
        }
    }
}

fn indices_nesting(indices: &[Index]) -> usize {
    indices
        .iter()
        .map(|index| match index {
            Index::Point { value, .. } => value.nesting(),
            Index::Range { start, end, .. } => start.iter().chain(end).map(Expr::nesting).max().unwrap_or(0),
            Index::Full => 0,
        })
        .max()
        .unwrap_or(0)
}

fn deepest(exprs: &[Expr]) -> usize {
    exprs.iter().map(Expr::nesting).max().unwrap_or(0)
}

/// Source-level loop semantics, independent of any physical execution width.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(crate) enum LoopKind {
    /// Ascending `for`; captured mutable values are carried across visits.
    Ordered,
    /// Independent `parallel for`; only proved-disjoint or atomic writes.
    Independent,
}

/// Opaque proof that a parallel write's selected regions are disjoint across
/// the exact enclosing logical participants. Only the checker constructs it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct ExclusiveWriteCapability {
    region: Box<Place>,
    participants: Box<[LocalId]>,
}

impl ExclusiveWriteCapability {
    pub(super) fn checked(region: Place, participants: Vec<LocalId>) -> Self {
        assert!(!participants.is_empty());
        Self {
            region: Box::new(region),
            participants: participants.into_boxed_slice(),
        }
    }
    pub(crate) fn region(&self) -> &Place {
        &self.region
    }
    pub(crate) fn participants(&self) -> &[LocalId] {
        &self.participants
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(crate) enum CheckedAtomicOrder {
    Relaxed,
    Acquire,
    Release,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(crate) enum CheckedAtomicScope {
    Participant,
    Participants(Box<[LocalId]>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(crate) enum CheckedAtomicPublication {
    CommandCompletion,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(crate) enum CheckedAssociationOutcome {
    Exact,
    Reassociated { accumulator: crate::types::DType },
}

/// Opaque, identity-bound authority for one checked atomic RMW.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct AtomicCapability {
    region: Box<Place>,
    participants: Box<[LocalId]>,
    order: CheckedAtomicOrder,
    scope: CheckedAtomicScope,
    publication: CheckedAtomicPublication,
    outcome: CheckedAssociationOutcome,
}

impl AtomicCapability {
    pub(super) fn checked(
        region: Place,
        participants: Vec<LocalId>,
        outcome: CheckedAssociationOutcome,
    ) -> Self {
        Self::checked_with_order(region, participants, CheckedAtomicOrder::Relaxed, outcome)
    }
    pub(super) fn checked_with_order(
        region: Place,
        participants: Vec<LocalId>,
        order: CheckedAtomicOrder,
        outcome: CheckedAssociationOutcome,
    ) -> Self {
        let participants = participants.into_boxed_slice();
        let scope = if participants.is_empty() {
            CheckedAtomicScope::Participant
        } else {
            CheckedAtomicScope::Participants(participants.clone())
        };
        Self {
            region: Box::new(region),
            participants,
            order,
            scope,
            publication: CheckedAtomicPublication::CommandCompletion,
            outcome,
        }
    }
    pub(crate) fn region(&self) -> &Place {
        &self.region
    }
    pub(crate) fn participants(&self) -> &[LocalId] {
        &self.participants
    }
    pub(crate) fn order(&self) -> CheckedAtomicOrder {
        self.order
    }
    pub(crate) fn scope(&self) -> &CheckedAtomicScope {
        &self.scope
    }
    pub(crate) fn publication(&self) -> CheckedAtomicPublication {
        self.publication
    }
    pub(crate) fn outcome(&self) -> CheckedAssociationOutcome {
        self.outcome
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) enum Pattern {
    Local(LocalId),
    Tuple(Vec<Pattern>),
}

/// A mutable place: a local's storage, an element/selection of it, or a
/// tuple of places (tuple assignment).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) enum Place {
    Local(LocalPlace),
    Element {
        root: LocalPlace,
        indices: Vec<Index>,
    },
    Tuple(Vec<Place>),
}

/// One axis of a selection. Every `check*` flag is `true` exactly when the
/// checker did not prove the corresponding bound.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) enum Index {
    Point {
        value: Expr,
        runtime_check: bool,
    },
    /// `lo:hi`; `None` bounds are the axis ends.
    Range {
        start: Option<Expr>,
        end: Option<Expr>,
        check_start: bool,
        check_order: bool,
        check_end: bool,
        /// L24: a `s : s + w` range whose realized width is not proved `w`.
        check_width: bool,
    },
    /// An omitted trailing axis: the whole axis.
    Full,
}

/// Whether `indices` into a tensor of `rank` axes select one contiguous run
/// of whole trailing matrices (the records of packed storage,
/// `registry::record_writable`): points on a prefix of the leading axes, then
/// at most one range of a leading axis, then the whole of every later axis.
pub(crate) fn whole_records(indices: &[Index], rank: usize) -> bool {
    let Some(leading) = rank.checked_sub(2) else {
        return false;
    };
    let whole = |axis: usize| {
        matches!(
            indices.get(axis),
            None | Some(Index::Full)
                | Some(Index::Range {
                    start: None,
                    end: None,
                    ..
                })
        )
    };
    let points = indices
        .iter()
        .take(leading)
        .take_while(|index| matches!(index, Index::Point { .. }))
        .count();
    let run = match indices.get(points) {
        Some(Index::Range { .. }) if points < leading => points + 1,
        _ => points,
    };
    indices.len() <= rank && (run..rank).all(whole)
}

/// Exact [`crate::intrinsics::IndexSlot`] mirror of [`whole_records`], for
/// checked `SliceView` projections passed to `&mut` parameters.
pub(crate) fn whole_record_slots(indices: &[crate::intrinsics::IndexSlot], rank: usize) -> bool {
    use crate::intrinsics::IndexSlot;
    let Some(leading) = rank.checked_sub(2) else {
        return false;
    };
    let whole = |axis: usize| {
        matches!(
            indices.get(axis),
            None | Some(IndexSlot::Full)
                | Some(IndexSlot::Range {
                    start: false,
                    end: false,
                    ..
                })
        )
    };
    let points = indices
        .iter()
        .take(leading)
        .take_while(|index| matches!(index, IndexSlot::Point { .. }))
        .count();
    let run = match indices.get(points) {
        Some(IndexSlot::Range { .. }) if points < leading => points + 1,
        _ => points,
    };
    indices.len() <= rank && (run..rank).all(whole)
}

/// Exact meaning and its dominating source publication are distinct owners.
/// Mathematical/header quantities need no executable publication; words and
/// floating/Boolean source values always name their actual occurrence.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) enum SourceScalar {
    Quantity { meaning: IntExpr, binding: Option<SymbolId> },
    Word { dtype: DType, meaning: IntExpr, binding: SymbolId },
    Scalar { value: ErasedScalarExpr, binding: SymbolId },
}
impl SourceScalar {
    pub(crate) fn integer(self) -> Option<IntExpr> {
        match self {
            Self::Quantity { meaning, .. } | Self::Word { meaning, .. } => Some(meaning),
            Self::Scalar { .. } => None,
        }
    }
    pub(crate) fn binding(self) -> Option<SymbolId> {
        match self {
            Self::Quantity { binding, .. } => binding,
            Self::Word { binding, .. } | Self::Scalar { binding, .. } => Some(binding),
        }
    }
    pub(crate) fn scalar(self) -> Option<ErasedScalarExpr> {
        match self { Self::Scalar { value, .. } => Some(value), _ => None }
    }
}
/// Source publication structure; no additional executable product IR.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) enum SourceValue {
    Untracked,
    Scalar(SourceScalar),
    Tuple(Vec<SourceValue>),
    Range { start: SourceScalar, end: SourceScalar },
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum SourceProjection { Tuple(usize), RangeStart, RangeEnd }
impl SourceValue {
    pub(crate) fn scalar_value(&self) -> Option<SourceScalar> {
        match self { Self::Scalar(value) => Some(*value), _ => None }
    }
    pub(crate) fn integer(&self) -> Option<IntExpr> { self.scalar_value().and_then(SourceScalar::integer) }
    pub(crate) fn binding(&self) -> Option<SymbolId> { self.scalar_value().and_then(SourceScalar::binding) }
    pub(crate) fn scalar(&self) -> Option<ErasedScalarExpr> { self.scalar_value().and_then(SourceScalar::scalar) }
    pub(crate) fn leaf_bindings(&self) -> Vec<(Vec<SourceProjection>, SymbolId)> {
        fn visit(value: &SourceValue, path: &mut Vec<SourceProjection>, out: &mut Vec<(Vec<SourceProjection>, SymbolId)>) {
            match value {
                SourceValue::Untracked => {},
                SourceValue::Scalar(value) => if let Some(binding) = value.binding() { out.push((path.clone(), binding)); },
                SourceValue::Tuple(parts) => for (index, value) in parts.iter().enumerate() {
                    path.push(SourceProjection::Tuple(index)); visit(value, path, out); path.pop();
                },
                SourceValue::Range { start, end } => for (step, value) in [(SourceProjection::RangeStart, start), (SourceProjection::RangeEnd, end)] {
                    if let Some(binding) = value.binding() { path.push(step); out.push((path.clone(), binding)); path.pop(); }
                },
            }
        }
        let mut out = Vec::new(); visit(self, &mut Vec::new(), &mut out); out
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Expr {
    pub kind: ExprKind,
    pub ty: ValueType,
    pub value: SourceValue,
    pub span: Span,
}
impl Expr {
    fn nesting(&self) -> usize {
        1 + match &self.kind {
            ExprKind::Literal(_) | ExprKind::Dimension(_) | ExprKind::Local(_) => 0,
            ExprKind::Primitive { operands, .. } => deepest(operands),
            ExprKind::Intrinsic { args, .. } => deepest(args),
            ExprKind::Call { call, args } => {
                call.seeds.iter().map(|(_, seed)| seed.nesting()).fold(deepest(args), usize::max)
            }
            ExprKind::Atomic { indices, value, .. } => indices_nesting(indices)
                .max(value.as_ref().map_or(0, |v| v.nesting())),
            ExprKind::PlaneView { base, .. } => base.nesting(),
            ExprKind::IndexPosition(word) => word.nesting(),
        }
    }

    pub(crate) fn new(kind: ExprKind, ty: ValueType, meaning: Option<IntExpr>, span: Span) -> Expr {
        Expr { kind, ty, value: meaning.map_or(SourceValue::Untracked, |meaning| SourceValue::Scalar(SourceScalar::Quantity { meaning, binding: None })), span }
    }
    pub(crate) fn integer(&self) -> Option<IntExpr> { self.value.integer() }
    pub(crate) fn binding(&self) -> Option<SymbolId> { self.value.binding() }
    pub(crate) fn scalar(&self) -> Option<ErasedScalarExpr> { self.value.scalar() }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) enum ExprKind {
    Literal(ReferenceScalar),
    /// A dimension of the definition used as a value; ordinal into
    /// `Definition::dimensions`.
    Dimension(
        #[serde(
            serialize_with = "crate::wire::serialize_dimension",
            deserialize_with = "crate::wire::deserialize_dimension"
        )]
        u32,
    ),
    Local(LocalId),
    Primitive {
        id: PrimitiveId,
        operands: Vec<Expr>,
        /// Whether the primitive's scalar recipe can fail at this site.
        failure: PrimitiveFailure,
    },
    /// An atomic RMW or ordered word-pair load/store on a tensor place (L12).
    Atomic {
        op: crate::intrinsics::AtomicOp,
        place: LocalPlace,
        indices: Vec<Index>,
        value: Option<Box<Expr>>,
        authority: AtomicCapability,
    },
    /// A named physical plane of a logical packed representation. This is a
    /// semantic view, not an arithmetic primitive.
    PlaneView {
        base: Box<Expr>,
        plane: u32,
    },
    Intrinsic {
        overload: IntrinsicOverload,
        args: Vec<Expr>,
    },
    Call {
        call: Box<Call>,
        args: Vec<Expr>,
    },
    /// L31: a data word the checker proved in range at an `index[B]` or
    /// `range[B]` position. Typed `index[B]`; its symbol is the word's.
    IndexPosition(Box<Expr>),
}

/// The rows of one capability intrinsic that are compatible with some
/// admissible binding of the call's operands. Never empty; entry
/// construction resolves exactly one row per specialization.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct IntrinsicOverload {
    pub capability: CapabilityId,
    #[serde(
        serialize_with = "crate::registry::serialize_declared_name",
        deserialize_with = "crate::registry::deserialize_declared_name"
    )]
    pub name: crate::registry::DeclaredName,
    pub rows: Vec<IntrinsicId>,
}

/// The participant context of a call site within its own body (L13, L14).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct CallContext {
    /// The call is under a `parallel for` of the calling body.
    pub enclosing_parallel: bool,
    /// Control at the call is uniform across the participants of the
    /// innermost enclosing `parallel for` (or of the body's own call site).
    pub participant_uniform: bool,
}

/// One static call occurrence.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Call {
    pub family: FamilyId,
    /// Explicit dimension bindings `f[D = e]`, in source order before the
    /// value arguments: dimension ordinal and its checked value.
    pub seeds: Vec<(u32, Expr)>,
    /// Argument expression ordinal for each family parameter (L3: one order
    /// for every member).
    pub arg_order: Vec<usize>,
    /// The family's dimensions at this call, in the caller's arena: the
    /// family dimension plan applied to the actual axes and seeds.
    pub dimensions: Vec<IntExpr>,
    pub context: CallContext,
    /// The members that apply at this call; the contract is always first.
    pub candidates: Vec<Candidate>,
    pub span: Span,
}

/// One family member that applies at a call: its element bindings are
/// compatible, its initialization contract applies here with guarantees
/// including the contract's, and its placement is not excluded.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Candidate {
    pub definition: FunctionId,
    /// Callee element parameter -> element (possibly a caller parameter).
    pub elem_args: Vec<(String, Elem)>,
    /// Element parameters of the caller that must equal these concrete
    /// elements for this candidate to apply.
    pub requires_elems: Vec<(String, Elem)>,
}
