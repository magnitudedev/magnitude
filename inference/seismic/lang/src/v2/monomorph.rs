//! Seismic v2 staged monomorphizer:
//! - Validates `StagedBindings` (`const`, `repr` with `ReprBound` enforcement, `Option<&View>` presence)
//! - Materializes omitted `const` defaults before specialization and digesting
//! - Substitutes `bindings.reprs` into `CallSchemaV2::parameters` (`ViewElem` + `WriteGranularity`)
//! - Populates `CallSchemaV2` (`results`, `aliases`, fresh `SchemaId`) and `DeclaredProvenance`
//! - Dead-code-eliminates `if`, `if let`, `match`, and absent `Option` branches with lexical shadowing,
//!   type-aware constant folding, full enum path matching, and valid AST emission
//! - Computes deterministic `stable_digest()`, full-AST `EntryContent`, and full-`PrecisionContract` `StableEntryId`
//! - Produces `LogicalEntryV2` ready for `seismic-loop-ir` and `seismic-build`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use sha2::{Digest, Sha256};

use crate::checked::{SourceFile, SourceSet};
use crate::entry::{
    AliasRule, Candidate, CandidateKind, CheckedProgramSubject, EntryDomain, Family, NumericalRole,
    Region, RegionKind, ResultKind, ResultLeaf, SemanticFunction, SemanticProgram, TensorAccess,
};
use crate::expr::{ExprArena, TargetPredicate};
use crate::ids::{
    EntryContent, FamilyId, FunctionId, ModuleHash, ParameterId, ProgramId, RegionId,
    RepresentationId, SemanticValueId, StableEntryId, StableFunctionId,
};
use crate::initialization::InitializationContract;
use crate::precision::{
    DeclaredProvenance, Finite, ObservableTarget, PrecisionBound, PrecisionContract,
};
use crate::registry::{self, RepresentationKind};
use crate::span::Span;

use super::ast::*;
use super::check::{
    granularity_from_representation_info, CheckedEntryV2, CheckedModuleV2, CheckedResultSpec,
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
    NonExhaustiveConstMatch {
        name: String,
    },
}

impl std::fmt::Display for MonomorphError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownEntry { name } => write!(f, "unknown v2 entry `{name}`"),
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
            Self::NonExhaustiveConstMatch { name } => {
                write!(f, "`match const` on `{name}` matched no arm")
            }
        }
    }
}

impl std::error::Error for MonomorphError {}

/// Result of monomorphizing a `CheckedEntryV2` with `StagedBindings` and a caller `PrecisionContract`.
#[derive(Debug)]
pub struct MonomorphizedEntryV2 {
    pub entry: LogicalEntryV2,
    /// Dead-code-eliminated AST body with all `if`, `if let`, `match`, and absent `Option` branches resolved.
    pub specialized_body: Block,
    /// Deterministic SHA-256 digest of `StagedBindings`.
    pub bindings_digest: [u8; 32],
    /// Names of all helper/entry functions declared in the same module.
    pub module_fns: BTreeSet<String>,
    /// Full AST declarations of all functions declared in the same module for true body inlining.
    pub module_fn_decls: BTreeMap<String, FnDecl>,
    /// Module enum variant lists (`enum_name -> [variant_name; ...]`) for const enum resolution in inlined helpers.
    pub module_enums: BTreeMap<String, Vec<String>>,
}

pub fn monomorphize_entry(
    module: &CheckedModuleV2,
    entry_name: &str,
    mut bindings: StagedBindings,
    precision: PrecisionContract,
) -> Result<MonomorphizedEntryV2, MonomorphError> {
    let checked = module
        .entries
        .get(entry_name)
        .ok_or_else(|| MonomorphError::UnknownEntry {
            name: entry_name.to_owned(),
        })?;

    // Collect staged const metadata (including `Option<T>` consts).
    let mut const_names = BTreeSet::new();
    let mut optional_const_names = BTreeSet::new();
    for sp in &checked.decl.staged_params {
        if let StagedParamAst::Const { name, ty, .. } = sp {
            const_names.insert(name.clone());
            if matches!(ty, ConstTypeAst::Option(_)) {
                optional_const_names.insert(name.clone());
            }
        }
    }

    // Validate required staged `const` & `repr` bindings, materialize omitted defaults,
    // and enforce every `ReprBound`!
    for sp in &checked.staged_params {
        match sp {
            StagedParam::Dim { .. } => {}
            StagedParam::Const { name, ty, default } => {
                if let Some(val) = bindings.consts.get(name) {
                    validate_const_value(name, ty, val)?;
                } else if let Some(def) = default {
                    validate_const_value(name, ty, def)?;
                    bindings.consts.insert(name.clone(), def.clone());
                } else if !optional_const_names.contains(name) {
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

    // Materialize module-level `const` declarations (e.g. `const LAND_GROUPS: u32 = 64u32;`)
    // into `bindings.consts` so downstream IR lifting sees every module constant.
    for (cname, cdecl) in &module.consts {
        if !bindings.consts.contains_key(cname) {
            if let Some(cval) = eval_const_decl_value(&cdecl.value, &bindings.consts) {
                bindings.consts.insert(cname.clone(), cval);
            }
        }
    }

    // Specialize and dead-code-eliminate the AST body with lexical shadowing tracking.
    let mut dce = DceCtx {
        enums: &module.enums,
        bindings: &bindings,
        const_names: &const_names,
        optional_const_names: &optional_const_names,
        shadowed: vec![BTreeSet::new()],
    };
    let specialized_body = dce.dce_block(&checked.decl.body)?;

    // Build monomorphized parameters:
    // 1. Resolve `present` flags from `bindings.optional_ports`.
    // 2. Substitute `bindings.reprs` into `ViewType::elem` and `ViewType::granularity`.
    let mut parameters = checked.parameters.clone();
    let mut absent_param_ids = Vec::new();
    for param in &mut parameters {
        if param.optional {
            let present = bindings
                .optional_ports
                .get(&param.name)
                .copied()
                .unwrap_or(true);
            param.present = present;
            if !present {
                absent_param_ids.push(param.id);
            }
        }
        if let Some(repr_param_name) = checked.param_repr_names.get(&param.id) {
            if let Some(&repr_id) = bindings.reprs.get(repr_param_name) {
                if let ParameterKindV2::View(ref mut vt) = param.kind {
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

    // Filter out/narrow bind obligations for absent optional ports (preserving `SelectionCapacity`
    // when at least one span param remains present and `block_rows_param` is present!).
    let bind_obligations: Vec<BindObligation> = checked
        .bind_obligations
        .iter()
        .filter_map(|ob| filter_obligation_for_absent(ob, &absent_param_ids))
        .collect();

    // Preserve the checked ExprArena so all `ViewDomain` / `BindObligation` / `ResultKind` `NatExpr`s remain valid.
    let arena = Arc::clone(&checked.arena);
    let true_pred = checked.true_pred;

    // Build a valid SemanticProgram shell for LogicalEntryV2::body.
    let (program, root_fn_id) = build_v2_semantic_program(
        &module.source,
        entry_name,
        checked.decl.span,
        &bindings,
        &arena,
        true_pred,
    );

    // Populate `CallSchemaV2::results` from pre-lowered `checked.result_specs`.
    let results = lower_results(&checked.result_specs, root_fn_id, &bindings);

    // Populate `CallSchemaV2::aliases` between present `View` parameters.
    let aliases = derive_alias_rules(&parameters);

    // Populate `DeclaredProvenance` from present input representations' rounding noise.
    let provenance = derive_provenance(&parameters, &results);

    let domain = EntryDomain::new(&arena, true_pred);

    let bindings_digest = bindings.stable_digest();
    let module_hash = ModuleHash::new(hash_bytes(b"seismic.v2.module", module.source.as_bytes()));
    let content_hash = compute_content_hash(checked, &bindings_digest);
    let identity = compute_entry_identity(
        module_hash,
        entry_name,
        &content_hash,
        &bindings_digest,
        &precision,
    );

    let schema = Arc::new(CallSchemaV2 {
        id: CallSchemaV2::fresh_id(),
        staged_params: checked.staged_params.clone(),
        dimensions: checked.dimensions.clone(),
        parameters,
        results,
        aliases,
        bind_obligations,
    });

    let entry = LogicalEntryV2 {
        identity,
        content: content_hash,
        module: module_hash,
        bindings,
        schema,
        domain,
        precision,
        exact_floors: checked.exact_floors.clone(),
        provenance,
        witnesses: checked.witnesses.clone(),
        arena,
        body: program,
    };

    let module_fn_decls: BTreeMap<String, FnDecl> = module
        .entries
        .iter()
        .map(|(k, v)| (k.clone(), v.decl.clone()))
        .collect();
    let module_enums: BTreeMap<String, Vec<String>> = module
        .enums
        .iter()
        .map(|(k, v)| (k.clone(), v.variants.iter().map(|var| var.name.clone()).collect()))
        .collect();

    Ok(MonomorphizedEntryV2 {
        entry,
        specialized_body,
        bindings_digest,
        module_fns: module.entries.keys().cloned().collect(),
        module_fn_decls,
        module_enums,
    })
}

fn eval_const_decl_value(expr: &Expr, known: &BTreeMap<String, ConstValue>) -> Option<ConstValue> {
    match &expr.kind {
        ExprKind::BoolLit(b) => Some(ConstValue::Bool(*b)),
        ExprKind::IntLit(v, suffix) => match suffix {
            IntSuffix::I32 => Some(ConstValue::I32(*v as i32)),
            IntSuffix::U64 => Some(ConstValue::U64(*v)),
            _ => Some(ConstValue::U32(*v as u32)),
        },
        ExprKind::FloatLit(f, _) => f.parse::<f32>().ok().map(ConstValue::from_f32),
        ExprKind::Ident(name) => known.get(name).cloned(),
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr: inner,
        } => match eval_const_decl_value(inner, known)? {
            ConstValue::I32(v) => Some(ConstValue::I32(-v)),
            ConstValue::U32(v) => Some(ConstValue::I32(-(v as i32))),
            ConstValue::F32Bits(bits) => Some(ConstValue::from_f32(-f32::from_bits(bits))),
            _ => None,
        },
        ExprKind::Binary { op, lhs, rhs } => {
            let l = eval_const_decl_value(lhs, known)?;
            let r = eval_const_decl_value(rhs, known)?;
            match (l, r) {
                (ConstValue::U32(a), ConstValue::U32(b)) => match op {
                    BinaryOp::Add => Some(ConstValue::U32(a.wrapping_add(b))),
                    BinaryOp::Sub => Some(ConstValue::U32(a.wrapping_sub(b))),
                    BinaryOp::Mul => Some(ConstValue::U32(a.wrapping_mul(b))),
                    BinaryOp::Div if b != 0 => Some(ConstValue::U32(a / b)),
                    BinaryOp::Rem if b != 0 => Some(ConstValue::U32(a % b)),
                    BinaryOp::Shl => Some(ConstValue::U32(a.wrapping_shl(b))),
                    BinaryOp::Shr => Some(ConstValue::U32(a.wrapping_shr(b))),
                    BinaryOp::BitOr => Some(ConstValue::U32(a | b)),
                    BinaryOp::BitAnd => Some(ConstValue::U32(a & b)),
                    _ => None,
                },
                (ConstValue::U64(a), ConstValue::U64(b)) => match op {
                    BinaryOp::Add => Some(ConstValue::U64(a.wrapping_add(b))),
                    BinaryOp::Sub => Some(ConstValue::U64(a.wrapping_sub(b))),
                    BinaryOp::Mul => Some(ConstValue::U64(a.wrapping_mul(b))),
                    BinaryOp::Div if b != 0 => Some(ConstValue::U64(a / b)),
                    BinaryOp::Shl => Some(ConstValue::U64(a.wrapping_shl(b as u32))),
                    BinaryOp::Shr => Some(ConstValue::U64(a.wrapping_shr(b as u32))),
                    _ => None,
                },
                _ => None,
            }
        }
        _ => None,
    }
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
        ReprBound::Any | ReprBound::Uses(_) => true,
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

fn filter_obligation_for_absent(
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
    result_specs: &[CheckedResultSpec],
    root_fn_id: FunctionId,
    bindings: &StagedBindings,
) -> Vec<ResultLeaf> {
    let mut leaves = Vec::with_capacity(result_specs.len());
    for (idx, spec) in result_specs.iter().enumerate() {
        let kind = match spec {
            CheckedResultSpec::Scalar(dt) => Some(ResultKind::Scalar(*dt)),
            CheckedResultSpec::Index { bound } => Some(ResultKind::Index { bound: *bound }),
            CheckedResultSpec::Range { bound } => Some(ResultKind::Range { bound: *bound }),
            CheckedResultSpec::Tensor { elem, axes } => {
                resolve_elem_repr_id(elem, bindings).map(|representation| ResultKind::Tensor {
                    representation,
                    axes: axes.clone(),
                })
            }
        };
        if let Some(kind) = kind {
            leaves.push(ResultLeaf {
                path: vec![idx as u32],
                kind,
                value: SemanticValueId::new(root_fn_id, idx as u32),
            });
        }
    }
    leaves
}

fn resolve_elem_repr_id(ty: &TypeExpr, bindings: &StagedBindings) -> Option<RepresentationId> {
    match ty {
        TypeExpr::Scalar(dt) => registry::representation(dt.name()),
        TypeExpr::Named { name, .. } => bindings
            .reprs
            .get(name)
            .copied()
            .or_else(|| registry::representation(name))
            .or_else(|| registry::representation(&name.to_ascii_lowercase())),
        _ => None,
    }
}

fn derive_alias_rules(parameters: &[ParameterV2]) -> Vec<AliasRule> {
    let view_params: Vec<(ParameterId, TensorAccess)> = parameters
        .iter()
        .filter(|p| p.present)
        .filter_map(|p| match &p.kind {
            ParameterKindV2::View(vt) => match &vt.backing {
                ViewBacking::Storage(sb) => Some((p.id, sb.access)),
                ViewBacking::LazyTable(_) => None,
            },
            _ => None,
        })
        .collect();

    let mut rules = Vec::new();
    for i in 0..view_params.len() {
        for j in (i + 1)..view_params.len() {
            let (id_a, acc_a) = view_params[i];
            let (id_b, acc_b) = view_params[j];
            if acc_a == TensorAccess::Mutable || acc_b == TensorAccess::Mutable {
                rules.push(AliasRule::Disjoint(id_a, id_b));
            } else {
                rules.push(AliasRule::MayOverlap(id_a, id_b));
            }
        }
    }
    rules
}

fn derive_provenance(parameters: &[ParameterV2], results: &[ResultLeaf]) -> DeclaredProvenance {
    let mut provenance = DeclaredProvenance::default();
    let mut max_input_noise: Option<f64> = None;
    for p in parameters.iter().filter(|p| p.present) {
        if let ParameterKindV2::View(vt) = &p.kind {
            let repr_id = match &vt.elem {
                ViewElem::Packed(id) => Some(*id),
                ViewElem::Scalar(dt) => registry::representation(dt.name()),
                _ => None,
            };
            if let Some(id) = repr_id {
                if let Some(noise) = registry::representation_info(id).relative_rounding_noise() {
                    if noise.is_finite() {
                        max_input_noise = Some(match max_input_noise {
                            Some(prev) => prev.max(noise),
                            None => noise,
                        });
                    }
                }
            }
        }
    }
    if let Some(noise) = max_input_noise.and_then(|n| Finite::new(n).ok()) {
        for (idx, p) in parameters.iter().enumerate() {
            if !p.present {
                continue;
            }
            if let ParameterKindV2::View(vt) = &p.kind {
                if matches!(
                    &vt.backing,
                    ViewBacking::Storage(StorageBacking {
                        access: TensorAccess::Mutable,
                        ..
                    })
                ) {
                    provenance
                        .weight_noise_by_target
                        .insert(ObservableTarget::MutableParam(idx as u32), noise);
                }
            }
        }
        for leaf in results {
            provenance
                .weight_noise_by_target
                .insert(ObservableTarget::ResultLeaf(leaf.path.clone()), noise);
        }
    }
    provenance
}

fn hash_bytes(tag: &[u8], data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(tag);
    h.update((data.len() as u64).to_le_bytes());
    h.update(data);
    h.finalize().into()
}

fn compute_content_hash(checked: &CheckedEntryV2, bindings_digest: &[u8; 32]) -> EntryContent {
    let mut h = Sha256::new();
    h.update(b"seismic.v2.entry_content.v2");
    let ast_repr = format!("{:?}", checked.decl);
    h.update((ast_repr.len() as u64).to_le_bytes());
    h.update(ast_repr.as_bytes());
    h.update(bindings_digest);
    EntryContent::new(h.finalize().into())
}

fn hash_precision_bound(h: &mut Sha256, bound: &PrecisionBound) {
    match bound {
        PrecisionBound::Exact => h.update([0u8]),
        PrecisionBound::FidelityMargin {
            margin_bits,
            floor_rms,
        } => {
            h.update([1u8]);
            h.update(margin_bits.get().to_bits().to_le_bytes());
            h.update(floor_rms.get().to_bits().to_le_bytes());
        }
        PrecisionBound::RelativeRms(limit) => {
            h.update([2u8]);
            h.update(limit.get().to_bits().to_le_bytes());
        }
    }
}

fn hash_observable_target(h: &mut Sha256, target: &ObservableTarget) {
    match target {
        ObservableTarget::ResultLeaf(path) => {
            h.update([0u8]);
            h.update((path.len() as u64).to_le_bytes());
            for &p in path {
                h.update(p.to_le_bytes());
            }
        }
        ObservableTarget::MutableParam(idx) => {
            h.update([1u8]);
            h.update(idx.to_le_bytes());
        }
        ObservableTarget::Checkpoint(id) => {
            h.update([2u8]);
            h.update(id.to_le_bytes());
        }
    }
}

fn hash_precision_contract(h: &mut Sha256, precision: &PrecisionContract) {
    match precision {
        PrecisionContract::Exact => h.update([0u8]),
        PrecisionContract::FidelityMargin {
            margin_bits,
            floor_rms,
        } => {
            h.update([1u8]);
            h.update(margin_bits.get().to_bits().to_le_bytes());
            h.update(floor_rms.get().to_bits().to_le_bytes());
        }
        PrecisionContract::RelativeRms(limit) => {
            h.update([2u8]);
            h.update(limit.get().to_bits().to_le_bytes());
        }
        PrecisionContract::PerObservable {
            default,
            per_observable,
        } => {
            h.update([3u8]);
            hash_precision_bound(h, default);
            h.update((per_observable.len() as u64).to_le_bytes());
            for (target, bounds) in per_observable {
                hash_observable_target(h, target);
                let slice = bounds.as_slice();
                h.update((slice.len() as u64).to_le_bytes());
                for b in slice {
                    hash_precision_bound(h, b);
                }
            }
        }
    }
}

fn compute_entry_identity(
    module: ModuleHash,
    entry_name: &str,
    content_hash: &EntryContent,
    bindings_digest: &[u8; 32],
    precision: &PrecisionContract,
) -> StableEntryId {
    let mut h = Sha256::new();
    h.update(b"seismic.v2.entry_id.v2");
    h.update(module.digest());
    h.update((entry_name.len() as u64).to_le_bytes());
    h.update(entry_name.as_bytes());
    h.update(content_hash.digest());
    h.update(bindings_digest);
    hash_precision_contract(&mut h, precision);
    StableEntryId::new(h.finalize().into())
}

fn build_v2_semantic_program(
    source: &str,
    entry_name: &str,
    span: Span,
    bindings: &StagedBindings,
    arena: &ExprArena,
    true_pred: crate::expr::BoolExpr,
) -> (SemanticProgram, FunctionId) {
    let program_id = ProgramId::fresh();
    let root_family_id = FamilyId::new(program_id, 0);
    let root_fn_id = FunctionId::new(program_id, 0);
    let root_region_id = RegionId::new(root_fn_id, 0);

    let region = Region::new(RegionKind::Root, Vec::new(), Vec::new(), Vec::new(), None);
    let stable_fn = StableFunctionId::new(hash_bytes(b"seismic.v2.fn", entry_name.as_bytes()));
    let func = SemanticFunction::new(crate::entry::internals::Function::new(
        root_fn_id,
        stable_fn,
        0,
        entry_name.to_owned(),
        span,
        Vec::new(),
        Vec::new(),
        root_region_id,
        vec![region],
        Vec::new(),
        InitializationContract::empty(),
    ));

    let applicability = TargetPredicate::new(arena, true_pred)
        .unwrap_or_else(|_| TargetPredicate::new(arena, true_pred).unwrap());
    let candidate = Candidate {
        function: root_fn_id,
        kind: CandidateKind::Portable,
        requires: Vec::new(),
        applicability,
        numerical: NumericalRole::Reference,
    };
    let family = Family::new(entry_name.to_owned(), vec![candidate]);

    let sources = Arc::new(SourceSet::new(vec![SourceFile {
        path: format!("{entry_name}.seismic"),
        text: source.to_owned(),
    }]));
    let elements: Vec<_> = bindings
        .reprs
        .iter()
        .map(|(k, v)| (k.clone(), *v))
        .collect();
    let subject = Arc::new(CheckedProgramSubject::new(sources, elements));

    let prog = SemanticProgram::new(crate::entry::internals::Program::new(
        program_id,
        subject,
        root_family_id,
        vec![family],
        vec![func],
    ));
    (prog, root_fn_id)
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
    enums: &'a BTreeMap<String, EnumDecl>,
    bindings: &'a StagedBindings,
    const_names: &'a BTreeSet<String>,
    optional_const_names: &'a BTreeSet<String>,
    shadowed: Vec<BTreeSet<String>>,
}

impl<'a> DceCtx<'a> {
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
                let new_dom = self.dce_expr(domain)?;
                self.push_scope();
                self.shadow_pat(pat);
                let new_body = self.dce_block(body)?;
                self.pop_scope();
                Stmt::ReduceByIndex {
                    law: law.clone(),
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
                let new_dom = self.dce_expr(domain)?;
                self.push_scope();
                self.shadow_pat(pat);
                let new_body = self.dce_block(body)?;
                self.pop_scope();
                Ok(Expr {
                    kind: ExprKind::Reduce {
                        law: law.clone(),
                        prune: prune.clone(),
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
            ExprKind::Binary { op, lhs, rhs } => Ok(Expr {
                kind: ExprKind::Binary {
                    op: *op,
                    lhs: Box::new(self.dce_expr(lhs)?),
                    rhs: Box::new(self.dce_expr(rhs)?),
                },
                span,
            }),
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
                let mut out = Vec::with_capacity(args.len());
                for a in args {
                    out.push(self.dce_expr(a)?);
                }
                Ok(Expr {
                    kind: ExprKind::Call {
                        callee: Box::new(self.dce_expr(callee)?),
                        type_args: type_args.clone(),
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
            _ => Ok(expr.clone()),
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
                BinaryOp::Lt => {
                    let lv = self.eval_const_val(lhs)?;
                    let rv = self.eval_const_val(rhs)?;
                    lv.ord_cmp(&rv).map(|o| o.is_lt())
                }
                BinaryOp::Le => {
                    let lv = self.eval_const_val(lhs)?;
                    let rv = self.eval_const_val(rhs)?;
                    lv.ord_cmp(&rv).map(|o| o.is_le())
                }
                BinaryOp::Gt => {
                    let lv = self.eval_const_val(lhs)?;
                    let rv = self.eval_const_val(rhs)?;
                    lv.ord_cmp(&rv).map(|o| o.is_gt())
                }
                BinaryOp::Ge => {
                    let lv = self.eval_const_val(lhs)?;
                    let rv = self.eval_const_val(rhs)?;
                    lv.ord_cmp(&rv).map(|o| o.is_ge())
                }
                BinaryOp::And => match (self.eval_const_bool(lhs), self.eval_const_bool(rhs)) {
                    (Some(false), _) | (_, Some(false)) => Some(false),
                    (Some(true), Some(true)) => Some(true),
                    _ => None,
                },
                BinaryOp::Or => match (self.eval_const_bool(lhs), self.eval_const_bool(rhs)) {
                    (Some(true), _) | (_, Some(true)) => Some(true),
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
            ExprKind::BoolLit(b) => Some(ConstEvalVal::Bool(*b)),
            ExprKind::IntLit(v, IntSuffix::I32) => Some(ConstEvalVal::I32(*v as i32)),
            ExprKind::IntLit(v, IntSuffix::U32) => Some(ConstEvalVal::U32(*v as u32)),
            ExprKind::IntLit(v, IntSuffix::U64) => Some(ConstEvalVal::U64(*v)),
            ExprKind::IntLit(v, IntSuffix::None) => Some(ConstEvalVal::UntypedInt(i128::from(*v))),
            ExprKind::FloatLit(s, _) => s.parse::<f32>().ok().map(ConstEvalVal::F32),
            ExprKind::Inf => Some(ConstEvalVal::F32(f32::INFINITY)),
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
