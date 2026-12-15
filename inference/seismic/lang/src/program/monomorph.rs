//! Seismic staged monomorphizer:
//! - Validates `StagedBindings` (`const`, `repr` with `ReprBound` enforcement, `Option<&View>` presence)
//! - Materializes omitted `const` defaults before specialization and digesting
//! - Substitutes `bindings.reprs` into `CallSchema::parameters` (`ViewElem` + `WriteGranularity`)
//! - Populates `CallSchema` (`results`, `aliases`, fresh `SchemaId`) and `DeclaredProvenance`
//! - Dead-code-eliminates `if`, `if let`, `match`, and absent `Option` branches with lexical shadowing,
//!   type-aware constant folding, full enum path matching, and valid AST emission
//! - Computes deterministic `stable_digest()`, full-AST `EntryContent`, and full-`PrecisionContract` `StableEntryId`
//! - Produces `LogicalKernelEntry` ready for `seismic-loop-ir` and `seismic-build`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use sha2::{Digest, Sha256};

use crate::entry::{AliasRule, Condition, EntryDomain, TensorAccess};
use crate::expr::{Assignment, EntryPredicate, EvalError, SymbolValue};
use crate::ids::{
    EntryContent, ModuleHash, ParameterId, RepresentationId, StableEntryId,
};
use crate::precision::{
    DeclaredProvenance, hash_precision_contract, PrecisionContract,
};
use crate::registry::{self, RepresentationKind};
use crate::span::Span;

use super::ast::*;
use super::check::{
    granularity_from_representation_info, CheckedKernelEntry, CheckedProgram, WhereAtom,
};
use super::contract::BindObligation;
use super::lexer::{FloatSuffix, IntSuffix};
use super::types::*;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MonomorphError {
    UnknownEntry {
        name: String,
    },
    MissingConstBinding {
        name: String,
    },
    MissingReprBinding {
        name: String,
    },
    ConstTypeMismatch {
        name: String,
        detail: String,
    },
    ReprBoundViolation {
        name: String,
        bound: ReprBound,
        repr: RepresentationId,
    },
    UnknownResultRepresentation { name: String },
    UnsupportedWherePredicate { name: String, span: Span },
    UnsatisfiedWherePredicate {
        name: String,
        span: Span,
    },
    NonExhaustiveConstMatch {
        name: String,
    },
}

impl std::fmt::Display for MonomorphError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownResultRepresentation { name } => write!(f, "no registered representation for result element `{name}`"),
            Self::UnknownEntry { name } => write!(f, "unknown entry `{name}`"),
            Self::MissingConstBinding { name } => {
                write!(f, "missing `const` staged binding `{name}`")
            }
            Self::MissingReprBinding { name } => {
                write!(f, "missing representation staged binding `{name}`")
            }
            Self::ConstTypeMismatch { name, detail } => {
                write!(f, "staged const binding `{name}` mismatch: {detail}")
            }
            Self::ReprBoundViolation { name, bound, repr } => {
                let rname = registry::representation_info(*repr).name;
                write!(
                    f,
                    "staged repr binding `{name} = {rname}` violates bound `{bound:?}`"
                )
            }
            Self::UnsupportedWherePredicate { name, span } => write!(
                f, "cannot represent residual where predicate for `{name}` at {}..{}", span.start, span.end
            ),
            Self::UnsatisfiedWherePredicate { name, span } => write!(
                f,
                "staged bindings for `{name}` violate the where predicate at {}..{}",
                span.start, span.end
            ),
            Self::NonExhaustiveConstMatch { name } => {
                write!(f, "`match const` on `{name}` matched no arm")
            }
        }
    }
}

impl std::error::Error for MonomorphError {}

/// Result of monomorphizing a `CheckedKernelEntry` with `StagedBindings` and a caller `PrecisionContract`.
#[derive(Debug)]
pub struct MonomorphizedKernelEntry {
    pub entry: LogicalKernelEntry,
    /// Name of the monomorphized entry function in `module_fn_decls`.
    pub entry_name: String,
    /// Dead-code-eliminated AST body with all `if`, `if let`, `match`, and absent `Option` branches resolved.
    pub specialized_body: Block,
    /// Deterministic SHA-256 digest of `StagedBindings`.
    pub bindings_digest: [u8; 32],
    /// Names of all helper/entry functions declared in the same module.
    pub module_fns: BTreeSet<String>,
    /// Full AST declarations of all functions declared in the same module for true body inlining.
    pub module_fn_decls: BTreeMap<String, FnDecl>,
    /// Keep payload types so lowering uses the same unit codes as the checked tensor ports.
    pub module_enums: BTreeMap<String, EnumDecl>,
    /// Full AST declarations of all structs declared in the same module (e.g. ring payload bundles).
    pub module_structs: BTreeMap<String, StructDecl>,
}

pub fn monomorphize_entry(
    module: &CheckedProgram,
    entry_name: &str,
    mut bindings: StagedBindings,
    precision: PrecisionContract,
) -> Result<MonomorphizedKernelEntry, MonomorphError> {
    let checked = module
        .entries
        .get(entry_name)
        .ok_or_else(|| MonomorphError::UnknownEntry {
            name: entry_name.to_owned(),
        })?;

    // Collect staged const metadata (including `Option<T>` consts).
    let mut const_names = BTreeSet::new();
    let mut optional_const_names = BTreeSet::new();
    // Validate required staged `const` & `repr` bindings, materialize omitted defaults,
    // and enforce every `ReprBound`!
    for sp in &checked.staged_params {
        match sp {
            StagedParam::Dim { .. } => {}
            StagedParam::Const { name, ty, optional, default, .. } => {
                const_names.insert(name.clone());
                if *optional {
                    optional_const_names.insert(name.clone());
                }
                if let Some(val) = bindings.consts.get(name) {
                    validate_const_value(name, ty, val)?;
                } else if let Some(def) = default {
                    validate_const_value(name, ty, def)?;
                    bindings.consts.insert(name.clone(), def.clone());
                } else if !*optional {
                    return Err(MonomorphError::MissingConstBinding { name: name.clone() });
                }
            }
            StagedParam::Repr { name, bound } => {
                let repr_id = *bindings
                    .reprs
                    .get(name)
                    .ok_or_else(|| MonomorphError::MissingReprBinding { name: name.clone() })?;
                enforce_repr_bound(name, bound, repr_id, &bindings.reprs)?;
            }
        }
    }

    // A staged parameter can shadow a module name. An arbitrary caller
    // binding cannot replace the value already used to check tensor shapes.
    for (name, value) in &module.consts {
        if const_names.contains(name) {
            continue;
        }
        if bindings.consts.get(name).is_some_and(|v| v != value) {
            return Err(MonomorphError::ConstTypeMismatch {
                name: name.clone(),
                detail: "cannot override a module constant".into(),
            });
        }
        bindings.consts.insert(name.clone(), value.clone());
    }

    // Specialize and dead-code-eliminate the AST body with lexical shadowing tracking.
    let mut dce = DceCtx {
        checked,
        enums: &module.enums,
        bindings: &bindings,
        const_names: &const_names,
        optional_const_names: &optional_const_names,
        shadowed: vec![BTreeSet::new()],
    };
    let (domain, witnesses, obligations) = dce.specialize_conditions()?;
    let specialized_body = dce.dce_block(&checked.decl.body)?;

    // Build monomorphized parameters:
    // 1. Resolve `present` flags from `bindings.optional_ports`.
    // 2. Substitute `bindings.reprs` into `ViewType::elem` and `ViewType::granularity`.
    let mut parameters = checked.parameters.clone();
    let mut absent_param_ids = Vec::new();
    for param in &mut parameters {
        if param.optional {
            let present = bindings.port_present(&param.name);
            param.present = present;
            if !present {
                absent_param_ids.push(param.id);
            }
        }
        if let Some(repr_param_name) = checked.param_repr_names.get(&param.id) {
            if let Some(&repr_id) = bindings.reprs.get(repr_param_name) {
                if let ParameterKind::View(ref mut vt) = param.kind {
                    let info = registry::representation_info(repr_id);
                    let last_axis = match &vt.domain {
                        ViewDomain::Rectangular(dims) => dims.len().saturating_sub(1),
                        ViewDomain::Segmented { outer, .. } => outer.len(),
                        ViewDomain::Chained { .. } => 0,
                    };
                    vt.elem = match &info.kind {
                        RepresentationKind::Dense(dt) => ViewElem::Scalar(*dt),
                        RepresentationKind::Packed(_)
                        | RepresentationKind::PackedRows(_)
                        | RepresentationKind::External(_) => ViewElem::Packed(repr_id),
                    };
                    vt.granularity = granularity_from_representation_info(info, last_axis);
                }
            }
        }
    }

    let bind_obligations = obligations.into_iter()
        .filter_map(|ob| filter_obligation_for_absent(ob, &absent_param_ids))
        .collect();
    let arena = Arc::clone(&checked.arena);

    let results = lower_results(checked, &bindings)?;

    // Populate `CallSchema::aliases` between present `View` parameters.
    let aliases = derive_alias_rules(&parameters);

    // Weight noise is known only once individual uses have been lifted.
    let provenance = DeclaredProvenance::default();

    let bindings_digest = bindings.stable_digest();
    let mut source_digest = hash_bytes(b"seismic.module", module.source.as_bytes());
    if !module.helpers.is_empty() {
        let mut hash = Sha256::new();
        hash.update(b"seismic.module.with_standard_helpers");
        hash.update(source_digest);
        for helper in module.helpers.values() {
            hash.update(hash_bytes(b"seismic.helper", format!("{helper:?}").as_bytes()));
        }
        source_digest = hash.finalize().into();
    }
    let module_hash = ModuleHash::new(source_digest);
    let content_hash = compute_content_hash(checked, &bindings_digest);
    let identity = compute_entry_identity(
        module_hash,
        entry_name,
        &content_hash,
        &bindings_digest,
        &precision,
    );

    let schema = Arc::new(CallSchema {
        id: checked.schema_id,
        staged_params: checked.staged_params.clone(),
        dimensions: checked.dimensions.clone(),
        parameter_groups: checked.parameter_groups.clone(),
        parameters,
        result_tree: checked.result_tree.clone(),
        results,
        aliases,
        bind_obligations,
    });

    let entry = LogicalKernelEntry {
        identity,
        content: content_hash,
        module: module_hash,
        bindings,
        schema,
        domain,
        precision,
        exact_floors: checked.exact_floors.clone(),
        provenance,
        witnesses,
        arena,
    };

    let module_fn_decls: BTreeMap<String, FnDecl> = module
        .entries
        .iter()
        .map(|(k, v)| (k.clone(), v.decl.clone()))
        .chain(module.helpers.iter().map(|(k, decl)| (k.clone(), (*decl).clone())))
        .collect();
    Ok(MonomorphizedKernelEntry {
        entry,
        entry_name: entry_name.to_owned(),
        specialized_body,
        bindings_digest,
        module_fns: module_fn_decls.keys().cloned().collect(),
        module_fn_decls,
        module_enums: module.enums.clone(),
        module_structs: module.structs.clone(),
    })
}

fn validate_const_value(
    name: &str,
    ty: &ConstTy,
    val: &ConstValue,
) -> Result<(), MonomorphError> {
    let ok = match (ty, val) {
        (ConstTy::Bool, ConstValue::Bool(_)) => true,
        (ConstTy::U32, ConstValue::U32(_)) => true,
        (ConstTy::U64, ConstValue::U64(_)) => true,
        (ConstTy::I32, ConstValue::I32(_)) => true,
        (ConstTy::F32Bits, ConstValue::F32Bits(_)) => true,
        (
            ConstTy::Enum {
                name: ename,
                variants,
            },
            ConstValue::EnumVariant { enum_name, ordinal },
        ) => ename == enum_name && (*ordinal as usize) < variants.len(),
        _ => false,
    };
    if ok {
        Ok(())
    } else {
        Err(MonomorphError::ConstTypeMismatch {
            name: name.to_owned(),
            detail: format!("expected {ty:?}, got {val:?}"),
        })
    }
}

fn enforce_repr_bound(
    name: &str,
    bound: &ReprBound,
    repr_id: RepresentationId,
    all_reprs: &BTreeMap<String, RepresentationId>,
) -> Result<(), MonomorphError> {
    let info = registry::representation_info(repr_id);
    let ok = match bound {
        ReprBound::Any => true,
        ReprBound::DenseOnly => matches!(info.kind, RepresentationKind::Dense(_)),
        ReprBound::QuantizedOnly => !matches!(info.kind, RepresentationKind::Dense(_)),
        ReprBound::Exact(expected) => repr_id == *expected,
        ReprBound::ConvertibleTo { target_param } => {
            if let Some(&target_id) = all_reprs.get(target_param) {
                repr_id == target_id
                    || registry::representation_conversion(repr_id, target_id).is_some()
            } else {
                false
            }
        }
    };
    if ok {
        Ok(())
    } else {
        Err(MonomorphError::ReprBoundViolation {
            name: name.to_owned(),
            bound: bound.clone(),
            repr: repr_id,
        })
    }
}

/// Narrow an obligation to the ports present in this specialization.
pub fn filter_obligation_for_absent(
    ob: &BindObligation,
    absent: &[ParameterId],
) -> Option<BindObligation> {
    match ob {
        BindObligation::IndexBounds { param, .. }
        | BindObligation::RangeBounds { param, .. }
        | BindObligation::SegmentDisjoint { param, .. }
        | BindObligation::UniqueIndex { param, .. }
        | BindObligation::ScalarPositive { param }
        | BindObligation::NicheEnumValid { param, .. } => {
            if absent.contains(param) {
                None
            } else {
                Some(ob.clone())
            }
        }
        BindObligation::IndexValueDisjoint { lhs, rhs, .. } => {
            if absent.contains(lhs) || absent.contains(rhs) {
                None
            } else {
                Some(ob.clone())
            }
        }
        BindObligation::BufferByteDisjoint { params, .. } => {
            if absent.contains(&params[0]) || absent.contains(&params[1]) {
                None
            } else {
                Some(ob.clone())
            }
        }
        BindObligation::SelectionCapacity {
            span_params,
            block_rows_param,
            bitmap_bits,
        } => {
            if absent.contains(block_rows_param) {
                return None;
            }
            let remaining: Vec<ParameterId> = span_params
                .iter()
                .copied()
                .filter(|p| !absent.contains(p))
                .collect();
            if remaining.is_empty() {
                None
            } else {
                Some(BindObligation::SelectionCapacity {
                    span_params: remaining,
                    block_rows_param: *block_rows_param,
                    bitmap_bits: *bitmap_bits,
                })
            }
        }
    }
}

fn lower_results(
    checked: &CheckedKernelEntry,
    bindings: &StagedBindings,
) -> Result<Vec<ResultLeaf>, MonomorphError> {
    checked.result_specs.iter().map(|leaf| {
        let kind = match &leaf.kind {
            CheckedResultKind::Scalar(dt) => ResultKind::Scalar(*dt),
            CheckedResultKind::Index { bound } => ResultKind::Index { bound: *bound },
            CheckedResultKind::OptIndex { bound } => ResultKind::OptIndex { bound: *bound },
            CheckedResultKind::Range { bound } => ResultKind::Range { bound: *bound },
            CheckedResultKind::Lease { state, optional } => ResultKind::Lease {
                state: *state, optional: *optional,
            },
            CheckedResultKind::RefinedTensor { element, axes } => ResultKind::RefinedTensor {
                element: element.clone(), axes: axes.clone(),
            },
            CheckedResultKind::Tensor { representation, axes } => {
                let representation = match representation {
                    TypeExpr::Scalar(dt) => registry::dense(*dt),
                    TypeExpr::Named { name, .. } => bindings.reprs.get(name).copied()
                        .or_else(|| super::check::lookup_registry_repr(name))
                        .ok_or_else(|| MonomorphError::UnknownResultRepresentation {
                            name: name.clone(),
                        })?,
                    other => return Err(MonomorphError::UnknownResultRepresentation {
                        name: format!("{other:?}"),
                    }),
                };
                ResultKind::Tensor { representation, axes: axes.clone() }
            }
        };
        Ok(ResultLeaf { path: leaf.path.clone(), kind, value: leaf.value })
    }).collect()
}

fn derive_alias_rules(parameters: &[Parameter]) -> Vec<AliasRule> {
    let view_params: Vec<(ParameterId, TensorAccess)> = parameters
        .iter()
        .filter(|p| p.present)
        .filter_map(|p| match &p.kind {
            ParameterKind::View(vt) => match &vt.backing {
                ViewBacking::Storage(sb) => Some((p.id, sb.access)),
            },
            _ => None,
        })
        .collect();

    let mut rules = Vec::new();
    for i in 0..view_params.len() {
        for j in (i + 1)..view_params.len() {
            let (id_a, acc_a) = view_params[i];
            let (id_b, acc_b) = view_params[j];
            if acc_a.writer().is_some() || acc_b.writer().is_some() {
                rules.push(AliasRule::Disjoint(id_a, id_b));
            } else {
                rules.push(AliasRule::MayOverlap(id_a, id_b));
            }
        }
    }
    rules
}

fn hash_bytes(tag: &[u8], data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(tag);
    h.update((data.len() as u64).to_le_bytes());
    h.update(data);
    h.finalize().into()
}

fn compute_content_hash(checked: &CheckedKernelEntry, bindings_digest: &[u8; 32]) -> EntryContent {
    let mut h = Sha256::new();
    h.update(b"seismic.compiler.entry_content");
    let ast_repr = format!("{:?}", checked.decl);
    h.update((ast_repr.len() as u64).to_le_bytes());
    h.update(ast_repr.as_bytes());
    h.update(bindings_digest);
    EntryContent::new(h.finalize().into())
}

fn compute_entry_identity(
    module: ModuleHash,
    entry_name: &str,
    content_hash: &EntryContent,
    bindings_digest: &[u8; 32],
    precision: &PrecisionContract,
) -> StableEntryId {
    let mut h = Sha256::new();
    h.update(b"seismic.compiler.entry_id");
    h.update(module.digest());
    h.update((entry_name.len() as u64).to_le_bytes());
    h.update(entry_name.as_bytes());
    h.update(content_hash.digest());
    h.update(bindings_digest);
    hash_precision_contract(&mut h, precision);
    StableEntryId::new(h.finalize().into())
}

// ---------------------------------------------------------------------------
// Dead-Code Elimination & Constant Substitution with Lexical Shadowing
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum ConstEvalVal {
    Bool(bool),
    U32(u32),
    U64(u64),
    I32(i32),
    UntypedInt(i128),
    F32(f32),
    EnumVariant { enum_name: String, ordinal: u32 },
}

impl ConstEvalVal {
    fn from_const_value(v: &ConstValue) -> Self {
        match v {
            ConstValue::Bool(b) => Self::Bool(*b),
            ConstValue::U32(x) => Self::U32(*x),
            ConstValue::U64(x) => Self::U64(*x),
            ConstValue::I32(x) => Self::I32(*x),
            ConstValue::F32Bits(bits) => Self::F32(f32::from_bits(*bits)),
            ConstValue::EnumVariant { enum_name, ordinal } => Self::EnumVariant {
                enum_name: enum_name.clone(),
                ordinal: *ordinal,
            },
        }
    }

    fn eq_val(&self, other: &Self) -> Option<bool> {
        match (self, other) {
            (Self::Bool(a), Self::Bool(b)) => Some(a == b),
            (Self::U32(a), Self::U32(b)) => Some(a == b),
            (Self::U64(a), Self::U64(b)) => Some(a == b),
            (Self::I32(a), Self::I32(b)) => Some(a == b),
            (Self::UntypedInt(a), Self::UntypedInt(b)) => Some(a == b),
            // Coerce untyped integer literals to match typed integer constants (`CONST_I32 == 0`!)
            (Self::I32(a), Self::UntypedInt(b)) | (Self::UntypedInt(b), Self::I32(a)) => {
                Some(i128::from(*a) == *b)
            }
            (Self::U32(a), Self::UntypedInt(b)) | (Self::UntypedInt(b), Self::U32(a)) => {
                Some(i128::from(*a) == *b)
            }
            (Self::U64(a), Self::UntypedInt(b)) | (Self::UntypedInt(b), Self::U64(a)) => {
                Some(i128::from(*a) == *b)
            }
            (Self::F32(a), Self::F32(b)) => Some(a == b),
            (
                Self::EnumVariant {
                    enum_name: e1,
                    ordinal: o1,
                },
                Self::EnumVariant {
                    enum_name: e2,
                    ordinal: o2,
                },
            ) => Some(e1 == e2 && o1 == o2),
            _ => None,
        }
    }

    fn ord_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        match (self, other) {
            (Self::U32(a), Self::U32(b)) => Some(a.cmp(b)),
            (Self::U64(a), Self::U64(b)) => Some(a.cmp(b)),
            (Self::I32(a), Self::I32(b)) => Some(a.cmp(b)),
            (Self::UntypedInt(a), Self::UntypedInt(b)) => Some(a.cmp(b)),
            (Self::I32(a), Self::UntypedInt(b)) => Some(i128::from(*a).cmp(b)),
            (Self::UntypedInt(a), Self::I32(b)) => Some(a.cmp(&i128::from(*b))),
            (Self::U32(a), Self::UntypedInt(b)) => Some(i128::from(*a).cmp(b)),
            (Self::UntypedInt(a), Self::U32(b)) => Some(a.cmp(&i128::from(*b))),
            (Self::U64(a), Self::UntypedInt(b)) => Some(i128::from(*a).cmp(b)),
            (Self::UntypedInt(a), Self::U64(b)) => Some(a.cmp(&i128::from(*b))),
            (Self::F32(a), Self::F32(b)) => a.partial_cmp(b),
            _ => None,
        }
    }
}

struct DceCtx<'a> {
    checked: &'a CheckedKernelEntry,
    enums: &'a BTreeMap<String, EnumDecl>,
    bindings: &'a StagedBindings,
    const_names: &'a BTreeSet<String>,
    optional_const_names: &'a BTreeSet<String>,
    shadowed: Vec<BTreeSet<String>>,
}

impl<'a> DceCtx<'a> {
    fn specialize_conditions(
        &self,
    ) -> Result<(EntryDomain, Vec<WitnessMeta>, Vec<&'a BindObligation>), MonomorphError> {
        use Condition::*;
        let checked = self.checked;
        let mut known = Assignment::new();
        for dim in &checked.dimensions {
            if let Some(&value) = self.bindings.known_dims.get(&dim.name) {
                known.bind(dim.symbol, SymbolValue::Nat(value.into()));
            }
        }
        for staged in &checked.staged_params {
            if let StagedParam::Const { name, dimension_symbol: Some(symbol), .. } = staged {
                let Some(n) = self.bindings.consts.get(name).and_then(ConstValue::natural) else {
                    continue;
                };
                known.bind(*symbol, SymbolValue::Nat(n.into()));
            }
        }
        let mut witnesses = checked.witnesses.clone();
        let mut obligations: Vec<_> = checked.bind_obligations[..checked.parameter_obligations].iter().collect();
        let mut domain = Constant(true);
        for (condition, span) in &checked.conditions {
            let unsupported = || MonomorphError::UnsupportedWherePredicate {
                name: checked.decl.name.clone(), span: *span,
            };
            let mut residual = condition.specialize(&mut |atom| {
                match atom {
                    WhereAtom::Staged(expr) => self.eval_const_bool(expr).map(Constant).ok_or_else(unsupported),
                    WhereAtom::Dimension(p, _) => match checked.arena.eval_bool(p.node(), &known) {
                        Ok(value) => Ok(Constant(value)),
                        Err(EvalError::Unbound(_)) => Ok(Atom(atom)),
                        // A partial operation behind a dynamic short-circuit
                        // must fail only if its branch is reached.
                        Err(_) => Ok(Atom(atom)),
                    },
                    WhereAtom::PackingBound { bound, .. } if !self.bindings.port_present(bound) => {
                        Ok(Constant(true))
                    }
                    WhereAtom::PackingBound { .. } | WhereAtom::Obligation(_) => Ok(Atom(atom)),
                }
            })?;
            // Only conjuncts surviving specialization can supply a fact.
            // A residual disjunction remains executable in source order.
            fn required<'a>(
                node: &mut Condition<&WhereAtom>,
                checked: &'a CheckedKernelEntry,
                witnesses: &mut Vec<WitnessMeta>,
                obligations: &mut Vec<&'a BindObligation>,
            ) {
                match node {
                    And(a, b) => {
                        required(a, checked, witnesses, obligations);
                        required(b, checked, witnesses, obligations);
                    }
                    Atom(WhereAtom::Dimension(_, Some(w))) => witnesses.push(w.clone()),
                    Atom(WhereAtom::Obligation(idx)) => {
                        obligations.push(&checked.bind_obligations[*idx]);
                        *node = Constant(true);
                    }
                    _ => {}
                }
            }
            required(&mut residual, checked, &mut witnesses, &mut obligations);
            let clause: Condition<EntryPredicate> = residual.specialize(&mut |atom| match atom {
                WhereAtom::Dimension(p, _) => Ok(Atom(*p)),
                WhereAtom::PackingBound { weight, by_run, .. } => {
                    let param = checked.parameters.iter().find(|p| p.id == *weight)
                        .expect("checked packing weight");
                    if param.optional && !self.bindings.port_present(&param.name) {
                        return Ok(Constant(false));
                    }
                    let Some(run) = checked.param_repr_names.get(weight)
                        .and_then(|name| self.bindings.reprs.get(name))
                        .and_then(|&id| crate::forms::packing_run(id))
                    else {
                        return Ok(Constant(false));
                    };
                    let predicate = by_run[&run];
                    match checked.arena.eval_bool(predicate.node(), &known) {
                        Ok(value) => Ok(Constant(value)),
                        Err(_) => Ok(Atom(predicate)),
                    }
                }
                _ => Err(unsupported()),
            })?;
            match clause {
                Constant(false) => return Err(MonomorphError::UnsatisfiedWherePredicate {
                    name: checked.decl.name.clone(), span: *span,
                }),
                Constant(true) => {}
                clause if matches!(domain, Constant(true)) => domain = clause,
                clause => domain = And(Box::new(domain), Box::new(clause)),
            }
        }
        let domain = EntryDomain::specialize(domain, &checked.arena, &known);
        Ok((domain, witnesses, obligations))
    }

    fn push_scope(&mut self) {
        self.shadowed.push(BTreeSet::new());
    }

    fn pop_scope(&mut self) {
        self.shadowed.pop();
    }

    fn shadow_pat(&mut self, pat: &Pat) {
        if let Some(scope) = self.shadowed.last_mut() {
            collect_pat_names(pat, scope);
        }
    }

    fn is_shadowed(&self, name: &str) -> bool {
        self.shadowed.iter().rev().any(|s| s.contains(name))
    }

    fn dce_block(&mut self, block: &Block) -> Result<Block, MonomorphError> {
        self.push_scope();
        let mut stmts = Vec::with_capacity(block.stmts.len());
        for s in &block.stmts {
            stmts.push(self.dce_stmt(s)?);
        }
        let tail = match &block.tail {
            Some(t) => Some(Box::new(self.dce_expr(t)?)),
            None => None,
        };
        self.pop_scope();
        Ok(Block {
            is_exact: block.is_exact,
            stmts,
            tail,
            span: block.span,
        })
    }

    fn dce_stmt(&mut self, stmt: &Stmt) -> Result<Stmt, MonomorphError> {
        Ok(match stmt {
            Stmt::Let {
                is_exact,
                pat,
                ty,
                value,
                span,
            } => {
                // Evaluate RHS BEFORE shadowing `pat` (handles `let K = K + 1;` accurately!).
                let new_val = self.dce_expr(value)?;
                self.shadow_pat(pat);
                Stmt::Let {
                    is_exact: *is_exact,
                    pat: pat.clone(),
                    ty: ty.clone(),
                    value: new_val,
                    span: *span,
                }
            }
            Stmt::Assign {
                target,
                value,
                span,
            } => Stmt::Assign {
                target: self.dce_expr(target)?,
                value: self.dce_expr(value)?,
                span: *span,
            },
            Stmt::IntoAssign {
                value,
                target,
                span,
            } => Stmt::IntoAssign {
                value: self.dce_expr(value)?,
                target: self.dce_expr(target)?,
                span: *span,
            },
            Stmt::ParFor {
                pat,
                domain,
                body,
                span,
            } => {
                let new_dom = self.dce_expr(domain)?;
                self.push_scope();
                self.shadow_pat(pat);
                let new_body = self.dce_block(body)?;
                self.pop_scope();
                Stmt::ParFor {
                    pat: pat.clone(),
                    domain: new_dom,
                    body: new_body,
                    span: *span,
                }
            }
            Stmt::SeqFor {
                pat,
                domain,
                body,
                span,
            } => {
                let new_dom = self.dce_expr(domain)?;
                self.push_scope();
                self.shadow_pat(pat);
                let new_body = self.dce_block(body)?;
                self.pop_scope();
                Stmt::SeqFor {
                    pat: pat.clone(),
                    domain: new_dom,
                    body: new_body,
                    span: *span,
                }
            }
            Stmt::ReduceByIndex {
                law,
                pat,
                domain,
                body,
                span,
            } => {
                let new_law = self.dce_law(law)?;
                let new_dom = self.dce_expr(domain)?;
                self.push_scope();
                self.shadow_pat(pat);
                let new_body = self.dce_block(body)?;
                self.pop_scope();
                Stmt::ReduceByIndex {
                    law: new_law,
                    pat: pat.clone(),
                    domain: new_dom,
                    body: new_body,
                    span: *span,
                }
            }
            Stmt::Publish { targets, span } => Stmt::Publish {
                targets: targets.clone(),
                span: *span,
            },
            Stmt::Collective {
                op,
                src,
                dst,
                peer_rank,
                scope,
                is_exact,
                span,
            } => Stmt::Collective {
                op: *op,
                src: src.clone(),
                dst: dst.clone(),
                peer_rank: match peer_rank {
                    Some(p) => Some(self.dce_expr(p)?),
                    None => None,
                },
                scope: *scope,
                is_exact: *is_exact,
                span: *span,
            },
            Stmt::Return { value, span } => Stmt::Return {
                value: match value {
                    Some(v) => Some(self.dce_expr(v)?),
                    None => None,
                },
                span: *span,
            },
            Stmt::Expr {
                expr,
                has_semi,
                span,
            } => Stmt::Expr {
                expr: self.dce_expr(expr)?,
                has_semi: *has_semi,
                span: *span,
            },
        })
    }

    // A staged Option<T> has a binding or it does not. Its payload is
    // never encoded using the runtime Option<Index> sentinel.
    fn staged_option_method(&self, name: &str, method: &str) -> Result<ConstValue, MonomorphError> {
        let value = self.bindings.consts.get(name);
        match method {
            "is_some" => Ok(ConstValue::Bool(value.is_some())),
            "is_none" => Ok(ConstValue::Bool(value.is_none())),
            "unwrap" => value.cloned().ok_or_else(|| MonomorphError::MissingConstBinding {
                name: name.to_owned(),
            }),
            _ => Err(MonomorphError::ConstTypeMismatch {
                name: name.to_owned(),
                detail: format!("unsupported staged Option method `{method}`"),
            }),
        }
    }

    fn dce_expr(&mut self, expr: &Expr) -> Result<Expr, MonomorphError> {
        let span = expr.span;
        match &expr.kind {
            ExprKind::Ident(name) => {
                // Substitute non-shadowed non-Option staged `const` identifiers!
                if !self.is_shadowed(name) && !self.optional_const_names.contains(name) {
                    if let Some(cval) = self.bindings.consts.get(name) {
                        return Ok(const_value_to_expr(cval, self.enums, span));
                    }
                }
                Ok(expr.clone())
            }

            ExprKind::If {
                cond,
                then_branch,
                else_branch,
            } => {
                if let Some(val) = self.eval_const_bool(cond) {
                    if val {
                        return Ok(Expr {
                            kind: ExprKind::Block(self.dce_block(then_branch)?),
                            span,
                        });
                    } else if let Some(eb) = else_branch {
                        return self.dce_expr(eb);
                    } else {
                        return Ok(empty_block_expr(span));
                    }
                }
                Ok(Expr {
                    kind: ExprKind::If {
                        cond: Box::new(self.dce_expr(cond)?),
                        then_branch: self.dce_block(then_branch)?,
                        else_branch: match else_branch {
                            Some(eb) => Some(Box::new(self.dce_expr(eb)?)),
                            None => None,
                        },
                    },
                    span,
                })
            }

            ExprKind::IfLet {
                pat,
                scrutinee,
                then_branch,
                else_branch,
            } => {
                // 1. Auto-specialize staged `const` Option<T> bindings (both `if let Some(x)` AND `if let None`!)
                if let ExprKind::Ident(cname) = &scrutinee.kind {
                    if !self.is_shadowed(cname) && self.const_names.contains(cname) {
                        let cval_opt = self.bindings.consts.get(cname);
                        match (pat, cval_opt) {
                            (Pat::Some(inner, pspan), Some(cval)) => {
                                self.push_scope();
                                self.shadow_pat(inner);
                                let mut b = self.dce_block(then_branch)?;
                                self.pop_scope();
                                b.stmts.insert(
                                    0,
                                    Stmt::Let {
                                        is_exact: false,
                                        pat: (**inner).clone(),
                                        ty: None,
                                        value: const_value_to_expr(cval, self.enums, *pspan),
                                        span: *pspan,
                                    },
                                );
                                return Ok(Expr {
                                    kind: ExprKind::Block(b),
                                    span,
                                });
                            }
                            (Pat::Some(_, _), None) => {
                                return if let Some(eb) = else_branch {
                                    self.dce_expr(eb)
                                } else {
                                    Ok(empty_block_expr(span))
                                };
                            }
                            (Pat::None(_), None) => {
                                return Ok(Expr {
                                    kind: ExprKind::Block(self.dce_block(then_branch)?),
                                    span,
                                });
                            }
                            (Pat::None(_), Some(_)) => {
                                return if let Some(eb) = else_branch {
                                    self.dce_expr(eb)
                                } else {
                                    Ok(empty_block_expr(span))
                                };
                            }
                            _ => {}
                        }
                    }
                }

                // 2. Dead-code-eliminate absent `Option<&[...]>` / `Option<&mut [...]>` / `Option<Lease>` ports
                //    (handling both `if let Some(...)` AND `if let None`!)
                if let Some(matches_pat) = self.eval_optional_port_if_let(pat, scrutinee) {
                    if matches_pat {
                        self.push_scope();
                        self.shadow_pat(pat);
                        let b = self.dce_block(then_branch)?;
                        self.pop_scope();
                        return Ok(Expr {
                            kind: ExprKind::Block(b),
                            span,
                        });
                    } else {
                        return if let Some(eb) = else_branch {
                            self.dce_expr(eb)
                        } else {
                            Ok(empty_block_expr(span))
                        };
                    }
                }

                let new_scrut = self.dce_expr(scrutinee)?;
                self.push_scope();
                self.shadow_pat(pat);
                let new_then = self.dce_block(then_branch)?;
                self.pop_scope();
                let new_else = match else_branch {
                    Some(eb) => Some(Box::new(self.dce_expr(eb)?)),
                    None => None,
                };
                Ok(Expr {
                    kind: ExprKind::IfLet {
                        pat: pat.clone(),
                        scrutinee: Box::new(new_scrut),
                        then_branch: new_then,
                        else_branch: new_else,
                    },
                    span,
                })
            }

            ExprKind::Match { scrutinee, arms } => {
                // Auto-specialize staged `const` enum/value matches (only if NOT shadowed!).
                if let ExprKind::Ident(cname) = &scrutinee.kind {
                    if !self.is_shadowed(cname) {
                        if let Some(cval) = self.bindings.consts.get(cname) {
                            for arm in arms {
                                if self.pat_matches_const(&arm.pat, cval) {
                                    self.push_scope();
                                    self.shadow_pat(&arm.pat);
                                    let res = self.dce_expr(&arm.body)?;
                                    self.pop_scope();
                                    return Ok(res);
                                }
                            }
                            return Err(MonomorphError::NonExhaustiveConstMatch {
                                name: cname.clone(),
                            });
                        }
                    }
                }
                let new_scrut = self.dce_expr(scrutinee)?;
                let mut new_arms = Vec::with_capacity(arms.len());
                for arm in arms {
                    self.push_scope();
                    self.shadow_pat(&arm.pat);
                    let new_body = self.dce_expr(&arm.body)?;
                    self.pop_scope();
                    new_arms.push(MatchArm {
                        pat: arm.pat.clone(),
                        body: new_body,
                        span: arm.span,
                    });
                }
                Ok(Expr {
                    kind: ExprKind::Match {
                        scrutinee: Box::new(new_scrut),
                        arms: new_arms,
                    },
                    span,
                })
            }

            ExprKind::Block(b) => Ok(Expr {
                kind: ExprKind::Block(self.dce_block(b)?),
                span,
            }),
            ExprKind::ParFor { pat, domain, body } => {
                let new_dom = self.dce_expr(domain)?;
                self.push_scope();
                self.shadow_pat(pat);
                let new_body = self.dce_block(body)?;
                self.pop_scope();
                Ok(Expr {
                    kind: ExprKind::ParFor {
                        pat: pat.clone(),
                        domain: Box::new(new_dom),
                        body: new_body,
                    },
                    span,
                })
            }
            ExprKind::StreamFor { pat, domain, body } => {
                let new_dom = self.dce_expr(domain)?;
                self.push_scope();
                self.shadow_pat(pat);
                let new_body = self.dce_block(body)?;
                self.pop_scope();
                Ok(Expr {
                    kind: ExprKind::StreamFor {
                        pat: pat.clone(),
                        domain: Box::new(new_dom),
                        body: new_body,
                    },
                    span,
                })
            }
            ExprKind::Reduce {
                law,
                prune,
                pat,
                domain,
                body,
            } => {
                let new_law = self.dce_law(law)?;
                let new_prune = match prune {
                    Some(p) => Some(self.dce_prune(p)?),
                    None => None,
                };
                let new_dom = self.dce_expr(domain)?;
                self.push_scope();
                self.shadow_pat(pat);
                let new_body = self.dce_block(body)?;
                self.pop_scope();
                Ok(Expr {
                    kind: ExprKind::Reduce {
                        law: new_law,
                        prune: new_prune,
                        pat: pat.clone(),
                        domain: Box::new(new_dom),
                        body: new_body,
                    },
                    span,
                })
            }
            ExprKind::Scan {
                recurrence,
                init,
                pat,
                domain,
                body,
            } => {
                let new_init = self.dce_expr(init)?;
                let new_dom = self.dce_expr(domain)?;
                self.push_scope();
                self.shadow_pat(pat);
                let new_body = self.dce_block(body)?;
                self.pop_scope();
                Ok(Expr {
                    kind: ExprKind::Scan {
                        recurrence: recurrence.clone(),
                        init: Box::new(new_init),
                        pat: pat.clone(),
                        domain: Box::new(new_dom),
                        body: new_body,
                    },
                    span,
                })
            }
            ExprKind::Contract {
                pat,
                domain,
                lhs,
                rhs,
            } => {
                let new_dom = self.dce_expr(domain)?;
                self.push_scope();
                self.shadow_pat(pat);
                let new_lhs = self.dce_expr(lhs)?;
                let new_rhs = self.dce_expr(rhs)?;
                self.pop_scope();
                Ok(Expr {
                    kind: ExprKind::Contract {
                        pat: pat.clone(),
                        domain: Box::new(new_dom),
                        lhs: Box::new(new_lhs),
                        rhs: Box::new(new_rhs),
                    },
                    span,
                })
            }
            ExprKind::StructLit { name, fields } => {
                let mut out = Vec::with_capacity(fields.len());
                for (fname, fval) in fields {
                    let fv = match fval {
                        Some(e) => Some(self.dce_expr(e)?),
                        None => {
                            if !self.is_shadowed(fname)
                                && !self.optional_const_names.contains(fname)
                            {
                                self.bindings
                                    .consts
                                    .get(fname)
                                    .map(|cval| const_value_to_expr(cval, self.enums, span))
                            } else {
                                None
                            }
                        }
                    };
                    out.push((fname.clone(), fv));
                }
                Ok(Expr {
                    kind: ExprKind::StructLit {
                        name: name.clone(),
                        fields: out,
                    },
                    span,
                })
            }
            ExprKind::Unary { op, expr: inner } => Ok(Expr {
                kind: ExprKind::Unary {
                    op: *op,
                    expr: Box::new(self.dce_expr(inner)?),
                },
                span,
            }),
            ExprKind::Binary { op, lhs, rhs } => {
                if matches!(op, BinaryOp::And | BinaryOp::Or) {
                    if let Some(left) = self.eval_const_bool(lhs) {
                        return if left == (*op == BinaryOp::Or) {
                            Ok(Expr { kind: ExprKind::BoolLit(left), span })
                        } else {
                            self.dce_expr(rhs)
                        };
                    }
                }
                Ok(Expr {
                    kind: ExprKind::Binary {
                        op: *op,
                        lhs: Box::new(self.dce_expr(lhs)?),
                        rhs: Box::new(self.dce_expr(rhs)?),
                    },
                    span,
                })
            }
            ExprKind::Range { start, end } => Ok(Expr {
                kind: ExprKind::Range {
                    start: Box::new(self.dce_expr(start)?),
                    end: Box::new(self.dce_expr(end)?),
                },
                span,
            }),
            ExprKind::Tuple(elems) => {
                let mut out = Vec::with_capacity(elems.len());
                for e in elems {
                    out.push(self.dce_expr(e)?);
                }
                Ok(Expr {
                    kind: ExprKind::Tuple(out),
                    span,
                })
            }
            ExprKind::Call {
                callee,
                type_args,
                args,
            } => {
                let new_type_args = self.dce_generic_args(type_args)?;
                let mut out = Vec::with_capacity(args.len());
                for a in args {
                    out.push(self.dce_expr(a)?);
                }
                Ok(Expr {
                    kind: ExprKind::Call {
                        callee: Box::new(self.dce_expr(callee)?),
                        type_args: new_type_args,
                        args: out,
                    },
                    span,
                })
            }
            ExprKind::MethodCall {
                receiver,
                method,
                args,
            } => {
                if let ExprKind::Ident(name) = &receiver.kind {
                    if args.is_empty() && !self.is_shadowed(name) && self.optional_const_names.contains(name) {
                        let value = self.staged_option_method(name, method)?;
                        return Ok(const_value_to_expr(&value, self.enums, span));
                    }
                }
                let mut out = Vec::with_capacity(args.len());
                for a in args {
                    out.push(self.dce_expr(a)?);
                }
                Ok(Expr {
                    kind: ExprKind::MethodCall {
                        receiver: Box::new(self.dce_expr(receiver)?),
                        method: method.clone(),
                        args: out,
                    },
                    span,
                })
            }
            ExprKind::Field { receiver, field } => Ok(Expr {
                kind: ExprKind::Field {
                    receiver: Box::new(self.dce_expr(receiver)?),
                    field: field.clone(),
                },
                span,
            }),
            ExprKind::Index { receiver, indices } => {
                let mut out = Vec::with_capacity(indices.len());
                for idx in indices {
                    out.push(match idx {
                        IndexArg::Expr(e) => IndexArg::Expr(self.dce_expr(e)?),
                        IndexArg::FullSlice => IndexArg::FullSlice,
                        IndexArg::RangeSlice(a, b) => {
                            IndexArg::RangeSlice(self.dce_expr(a)?, self.dce_expr(b)?)
                        }
                    });
                }
                Ok(Expr {
                    kind: ExprKind::Index {
                        receiver: Box::new(self.dce_expr(receiver)?),
                        indices: out,
                    },
                    span,
                })
            }
            ExprKind::IntLit(_, _)
            | ExprKind::FloatLit(_, _)
            | ExprKind::BoolLit(_)
            | ExprKind::Inf
            | ExprKind::Path(_) => Ok(expr.clone()),
        }
    }

    fn dce_law(&mut self, law: &LawExpr) -> Result<LawExpr, MonomorphError> {
        match law {
            LawExpr::Named { name, args, span } => {
                let mut out = Vec::with_capacity(args.len());
                for a in args {
                    out.push(self.dce_expr(a)?);
                }
                Ok(LawExpr::Named {
                    name: name.clone(),
                    args: out,
                    span: *span,
                })
            }
            LawExpr::Product { fields, span } => {
                let mut out = Vec::with_capacity(fields.len());
                for (fname, flaw) in fields {
                    out.push((fname.clone(), self.dce_law(flaw)?));
                }
                Ok(LawExpr::Product {
                    fields: out,
                    span: *span,
                })
            }
        }
    }

    fn dce_prune(&mut self, prune: &PruneClause) -> Result<PruneClause, MonomorphError> {
        let mut out = Vec::with_capacity(prune.args.len());
        for a in &prune.args {
            out.push(self.dce_expr(a)?);
        }
        Ok(PruneClause {
            rule_name: prune.rule_name.clone(),
            args: out,
            span: prune.span,
        })
    }

    fn dce_generic_args(&mut self, args: &[GenericArgAst]) -> Result<Vec<GenericArgAst>, MonomorphError> {
        let mut out = Vec::with_capacity(args.len());
        for arg in args {
            out.push(match arg {
                GenericArgAst::Expr(e) => GenericArgAst::Expr(self.dce_expr(e)?),
                GenericArgAst::Type(ty) => GenericArgAst::Type(ty.clone()),
                GenericArgAst::Wildcard => GenericArgAst::Wildcard,
            });
        }
        Ok(out)
    }

    /// Conservative check whether evaluating `expr` may trap (division/rem by
    /// zero, out-of-range shift, OOB index, failed check, call, or control
    /// flow with effects). Used to prevent unsound folding of `lhs && false`
    /// or `lhs || true` when `lhs` must still execute for its trap behavior.
    fn expr_can_trap(&self, expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::IntLit(_, _)
            | ExprKind::FloatLit(_, _)
            | ExprKind::BoolLit(_)
            | ExprKind::Inf
            | ExprKind::Ident(_)
            | ExprKind::Path(_) => false,
            ExprKind::Tuple(elems) => elems.iter().any(|e| self.expr_can_trap(e)),
            ExprKind::StructLit { fields, .. } => fields
                .iter()
                .any(|(_, e)| e.as_ref().is_some_and(|inner| self.expr_can_trap(inner))),
            ExprKind::Unary { expr: inner, .. } | ExprKind::Field { receiver: inner, .. } => {
                self.expr_can_trap(inner)
            }
            ExprKind::Binary { op, lhs, rhs } => match op {
                BinaryOp::Div | BinaryOp::Rem | BinaryOp::Shl | BinaryOp::Shr => true,
                BinaryOp::And => {
                    self.expr_can_trap(lhs)
                        || (self.eval_const_bool(lhs) != Some(false) && self.expr_can_trap(rhs))
                }
                BinaryOp::Or => {
                    self.expr_can_trap(lhs)
                        || (self.eval_const_bool(lhs) != Some(true) && self.expr_can_trap(rhs))
                }
                BinaryOp::Eq
                | BinaryOp::Ne
                | BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Gt
                | BinaryOp::Ge
                | BinaryOp::BitOr
                | BinaryOp::BitXor
                | BinaryOp::BitAnd
                | BinaryOp::Add
                | BinaryOp::Sub
                | BinaryOp::Mul => self.expr_can_trap(lhs) || self.expr_can_trap(rhs),
            },
            ExprKind::Block(b) => {
                !b.stmts.is_empty()
                    || b.tail.as_deref().is_some_and(|t| self.expr_can_trap(t))
            }
            ExprKind::If {
                cond,
                then_branch,
                else_branch,
            } => {
                self.expr_can_trap(cond)
                    || !then_branch.stmts.is_empty()
                    || then_branch
                        .tail
                        .as_deref()
                        .is_some_and(|t| self.expr_can_trap(t))
                    || else_branch
                        .as_deref()
                        .is_some_and(|e| self.expr_can_trap(e))
            }
            ExprKind::Range { .. }
            | ExprKind::Index { .. }
            | ExprKind::Call { .. }
            | ExprKind::MethodCall { .. }
            | ExprKind::IfLet { .. }
            | ExprKind::Match { .. }
            | ExprKind::ParFor { .. }
            | ExprKind::StreamFor { .. }
            | ExprKind::Reduce { .. }
            | ExprKind::Scan { .. }
            | ExprKind::Contract { .. } => true,
        }
    }

    /// Evaluates whether an `if let pat = scrutinee` on optional ports is statically known
    /// to match (`Some(true)`), statically known NOT to match (`Some(false)`), or dynamic (`None`).
    fn eval_optional_port_if_let(&self, pat: &Pat, scrutinee: &Expr) -> Option<bool> {
        match (pat, &scrutinee.kind) {
            (Pat::Some(_, _), ExprKind::Ident(name)) if !self.is_shadowed(name) => {
                if self.bindings.optional_ports.get(name) == Some(&false) {
                    Some(false)
                } else {
                    None
                }
            }
            (Pat::None(_), ExprKind::Ident(name)) if !self.is_shadowed(name) => {
                match self.bindings.optional_ports.get(name) {
                    Some(&false) => Some(true),
                    Some(&true) => Some(false),
                    None => None,
                }
            }
            (Pat::Tuple(pats, _), ExprKind::Tuple(exprs)) if pats.len() == exprs.len() => {
                let mut all_true = true;
                for (p, e) in pats.iter().zip(exprs.iter()) {
                    match self.eval_optional_port_if_let(p, e) {
                        Some(false) => return Some(false),
                        Some(true) => {}
                        None => all_true = false,
                    }
                }
                if all_true {
                    Some(true)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn eval_const_bool(&self, expr: &Expr) -> Option<bool> {
        match &expr.kind {
            ExprKind::BoolLit(b) => Some(*b),
            ExprKind::MethodCall { .. } => match self.eval_const_val(expr)? {
                ConstEvalVal::Bool(b) => Some(b),
                _ => None,
            },
            ExprKind::Ident(name) if !self.is_shadowed(name) => match self.bindings.consts.get(name)
            {
                Some(ConstValue::Bool(b)) => Some(*b),
                _ => None,
            },
            ExprKind::Unary {
                op: UnaryOp::Not,
                expr: inner,
            } => self.eval_const_bool(inner).map(|b| !b),
            ExprKind::Binary { op, lhs, rhs } => match op {
                BinaryOp::Eq => {
                    let lv = self.eval_const_val(lhs)?;
                    let rv = self.eval_const_val(rhs)?;
                    lv.eq_val(&rv)
                }
                BinaryOp::Ne => {
                    let lv = self.eval_const_val(lhs)?;
                    let rv = self.eval_const_val(rhs)?;
                    lv.eq_val(&rv).map(|eq| !eq)
                }
                BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge => {
                    let lv = self.eval_const_val(lhs)?;
                    let rv = self.eval_const_val(rhs)?;
                    // An unordered comparison of known NaN operands is false.
                    // Unknown operand types still defer to the caller.
                    if let (ConstEvalVal::F32(l), ConstEvalVal::F32(r)) = (&lv, &rv) {
                        if l.is_nan() || r.is_nan() {
                            return Some(false);
                        }
                    }
                    let order = lv.ord_cmp(&rv)?;
                    Some(match op {
                        BinaryOp::Lt => order.is_lt(),
                        BinaryOp::Le => order.is_le(),
                        BinaryOp::Gt => order.is_gt(),
                        BinaryOp::Ge => order.is_ge(),
                        _ => unreachable!(),
                    })
                }
                BinaryOp::And => match (self.eval_const_bool(lhs), self.eval_const_bool(rhs)) {
                    (Some(false), _) | (Some(true), Some(false)) => Some(false),
                    (None, Some(false)) if !self.expr_can_trap(lhs) => Some(false),
                    (Some(true), Some(true)) => Some(true),
                    _ => None,
                },
                BinaryOp::Or => match (self.eval_const_bool(lhs), self.eval_const_bool(rhs)) {
                    (Some(true), _) | (Some(false), Some(true)) => Some(true),
                    (None, Some(true)) if !self.expr_can_trap(lhs) => Some(true),
                    (Some(false), Some(false)) => Some(false),
                    _ => None,
                },
                _ => None,
            },
            _ => None,
        }
    }

    fn eval_const_val(&self, expr: &Expr) -> Option<ConstEvalVal> {
        match &expr.kind {
            ExprKind::Binary { .. } | ExprKind::Unary { op: UnaryOp::Not, .. } => {
                self.eval_const_bool(expr).map(ConstEvalVal::Bool)
            }
            ExprKind::MethodCall { receiver, method, args } if args.is_empty() => {
                let ExprKind::Ident(name) = &receiver.kind else { return None };
                if self.is_shadowed(name) {
                    return None;
                }
                if self.optional_const_names.contains(name) {
                    let value = self.staged_option_method(name, method).ok()?;
                    return Some(ConstEvalVal::from_const_value(&value));
                }
                let present = if self.checked.parameters.iter().any(|p| p.optional && p.name == *name) {
                    self.bindings.port_present(name)
                } else {
                    return None;
                };
                match method.as_str() {
                    "is_some" => Some(ConstEvalVal::Bool(present)),
                    "is_none" => Some(ConstEvalVal::Bool(!present)),
                    _ => None,
                }
            }
            ExprKind::BoolLit(b) => Some(ConstEvalVal::Bool(*b)),
            ExprKind::IntLit(v, IntSuffix::I32) => i32::try_from(*v).ok().map(ConstEvalVal::I32),
            ExprKind::IntLit(v, IntSuffix::U32) => u32::try_from(*v).ok().map(ConstEvalVal::U32),
            ExprKind::IntLit(v, IntSuffix::U64) => Some(ConstEvalVal::U64(*v)),
            ExprKind::IntLit(v, IntSuffix::None) => Some(ConstEvalVal::UntypedInt(i128::from(*v))),
            ExprKind::FloatLit(s, _) => s.parse::<f32>().ok().map(ConstEvalVal::F32),
            ExprKind::Inf => Some(ConstEvalVal::F32(f32::INFINITY)),
            ExprKind::Unary { op: UnaryOp::Neg, expr: inner }
                if super::constants::signed_minimum(inner) => Some(ConstEvalVal::I32(i32::MIN)),
            ExprKind::Unary {
                op: UnaryOp::Neg,
                expr: inner,
            } => match self.eval_const_val(inner)? {
                ConstEvalVal::I32(v) => Some(ConstEvalVal::I32(v.wrapping_neg())),
                ConstEvalVal::UntypedInt(v) => Some(ConstEvalVal::UntypedInt(-v)),
                ConstEvalVal::F32(v) => Some(ConstEvalVal::F32(-v)),
                _ => None,
            },
            ExprKind::Ident(name) if !self.is_shadowed(name) => self
                .bindings
                .consts
                .get(name)
                .map(ConstEvalVal::from_const_value),
            ExprKind::Path(segs) if segs.len() == 2 => {
                let edecl = self.enums.get(&segs[0])?;
                let ord = edecl.variants.iter().position(|v| v.name == segs[1])? as u32;
                Some(ConstEvalVal::EnumVariant {
                    enum_name: segs[0].clone(),
                    ordinal: ord,
                })
            }
            _ => None,
        }
    }

    fn pat_matches_const(&self, pat: &Pat, val: &ConstValue) -> bool {
        match (pat, val) {
            (Pat::Wildcard(_), _) => true,
            (
                Pat::Variant { path, .. },
                ConstValue::EnumVariant { enum_name, ordinal },
            ) => {
                if let Some(edecl) = self.enums.get(enum_name) {
                    if let Some(expected_variant) = edecl.variants.get(*ordinal as usize) {
                        return match path.as_slice() {
                            [ename, vname] => {
                                ename == enum_name && vname == &expected_variant.name
                            }
                            [vname] => vname == &expected_variant.name,
                            _ => false,
                        };
                    }
                }
                false
            }
            _ => false,
        }
    }
}

fn collect_pat_names(pat: &Pat, out: &mut BTreeSet<String>) {
    match pat {
        Pat::Ident(s, _) => {
            out.insert(s.clone());
        }
        Pat::Tuple(ps, _) => {
            for p in ps {
                collect_pat_names(p, out);
            }
        }
        Pat::Some(inner, _) => collect_pat_names(inner, out),
        Pat::Variant {
            fields: VariantPatFields::Tuple(ps),
            ..
        } => {
            for p in ps {
                collect_pat_names(p, out);
            }
        }
        Pat::Variant {
            fields: VariantPatFields::Struct(fs),
            ..
        } => {
            for (fname, sub) in fs {
                if let Some(sp) = sub {
                    collect_pat_names(sp, out);
                } else {
                    out.insert(fname.clone());
                }
            }
        }
        Pat::Variant {
            path,
            fields: VariantPatFields::Unit,
            ..
        } if path.len() == 1 => {
            out.insert(path[0].clone());
        }
        Pat::Wildcard(_) | Pat::None(_) | Pat::Variant { .. } => {}
    }
}

fn empty_block_expr(span: Span) -> Expr {
    Expr {
        kind: ExprKind::Block(Block {
            is_exact: false,
            stmts: Vec::new(),
            tail: None,
            span,
        }),
        span,
    }
}

fn format_finite_pos_f32(v: f32) -> String {
    let s = format!("{v}");
    if s.contains('.') || s.contains('e') || s.contains('E') {
        s
    } else {
        format!("{s}.0")
    }
}

fn const_value_to_expr(
    val: &ConstValue,
    enums: &BTreeMap<String, EnumDecl>,
    span: Span,
) -> Expr {
    let kind = match val {
        ConstValue::Bool(b) => ExprKind::BoolLit(*b),
        ConstValue::U32(v) => ExprKind::IntLit(u64::from(*v), IntSuffix::U32),
        ConstValue::U64(v) => ExprKind::IntLit(*v, IntSuffix::U64),
        ConstValue::I32(v) => {
            if *v < 0 {
                ExprKind::Unary {
                    op: UnaryOp::Neg,
                    expr: Box::new(Expr {
                        kind: ExprKind::IntLit(u64::from(v.unsigned_abs()), IntSuffix::I32),
                        span,
                    }),
                }
            } else {
                ExprKind::IntLit(*v as u64, IntSuffix::I32)
            }
        }
        ConstValue::F32Bits(bits) => {
            let f = f32::from_bits(*bits);
            if f.is_nan() {
                ExprKind::Binary {
                    op: BinaryOp::Div,
                    lhs: Box::new(Expr {
                        kind: ExprKind::FloatLit("0.0".into(), FloatSuffix::F32),
                        span,
                    }),
                    rhs: Box::new(Expr {
                        kind: ExprKind::FloatLit("0.0".into(), FloatSuffix::F32),
                        span,
                    }),
                }
            } else if f.is_infinite() {
                if f.is_sign_negative() {
                    ExprKind::Unary {
                        op: UnaryOp::Neg,
                        expr: Box::new(Expr {
                            kind: ExprKind::Inf,
                            span,
                        }),
                    }
                } else {
                    ExprKind::Inf
                }
            } else if f.is_sign_negative() {
                ExprKind::Unary {
                    op: UnaryOp::Neg,
                    expr: Box::new(Expr {
                        kind: ExprKind::FloatLit(
                            format_finite_pos_f32(f.abs()),
                            FloatSuffix::F32,
                        ),
                        span,
                    }),
                }
            } else {
                ExprKind::FloatLit(format_finite_pos_f32(f), FloatSuffix::F32)
            }
        }
        ConstValue::EnumVariant { enum_name, ordinal } => {
            let vname = enums
                .get(enum_name)
                .and_then(|e| e.variants.get(*ordinal as usize))
                .map(|v| v.name.clone())
                .unwrap_or_else(|| format!("variant_{ordinal}"));
            ExprKind::Path(vec![enum_name.clone(), vname])
        }
    };
    Expr { kind, span }
}
