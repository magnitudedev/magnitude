//! Seismic v2 Rust ABI code generator (Gate 0B Contract 4).
//!
//! Emits clean Rust bindings for a v2 entry:
//! - `pub struct Spec` (`#[derive(Clone, Debug, PartialEq, Eq, Hash)]`):
//!   - Runtime `<const, repr>` fields (floats encoded via canonical `seismic::v2::F32Bits`)
//!   - Deduplicated `has_<opt>: bool` presence flags for optional ports (ZERO duplicate
//!     `has_bias` vs `has_opt_bias`!)
//!   - Sole caller `precision: seismic::PrecisionContract`
//! - `pub struct Args<'a>` (`Option<&Tensor>`, `CertifiedTensor<'a>`, `&RingHandle`,
//!   `Option<LeaseHandle>`, etc.)
//! - `pub struct Results` and `pub struct OutputArgs<'a>`
//! - `unsafe impl seismic::v2::EntryV2 for Entry`
//! - Single-owner `derive_bind_obligations` helper filtering post-monomorphization
//!   obligations ONCE from the prepared artifact (never duplicated on `EntryV2`).

use std::collections::{BTreeMap, HashSet};
use std::fmt::{self, Write as _};
use std::path::{Path, PathBuf};

use seismic_lang::entry::TensorAccess;
use seismic_lang::types::DType;
use seismic_lang::v2::ast::{ConstTypeAst, ReturnSpec, StagedParamAst, TypeExpr};
use seismic_lang::v2::check::{CheckedEntryV2, CheckedModuleV2};
use seismic_lang::v2::contract::BindObligation;
use seismic_lang::v2::types::{
    CallSchemaV2, ConstTy, ParameterKindV2, ParameterV2, RefinedIndexTy, StagedBindings,
    StagedParam, ViewBacking, ViewElem,
};
use sha2::{Digest, Sha256};

/// Errors produced while generating Seismic v2 Rust bindings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CodegenV2Error {
    InvalidIdentifier { name: String },
    /// A `const` parameter collided with or duplicated an optional port's
    /// `has_<port>` presence flag (violating EP2 single-source-of-truth).
    DuplicatePresenceFlag { entry: String, field: String },
    DuplicateFieldName { entry: String, struct_name: &'static str, field: String },
    /// An optional port in `CallSchemaV2` has no explicit presence binding in
    /// `StagedBindings::optional_ports`.
    MissingOptionalPortBinding { port: String },
}

impl fmt::Display for CodegenV2Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidIdentifier { name } => write!(f, "invalid Rust identifier `{name}`"),
            Self::DuplicatePresenceFlag { entry, field } => write!(
                f,
                "entry `{entry}` defines duplicate optional-port presence flag `{field}`"
            ),
            Self::DuplicateFieldName {
                entry,
                struct_name,
                field,
            } => write!(
                f,
                "entry `{entry}` has duplicate field `{field}` in `{struct_name}`"
            ),
            Self::MissingOptionalPortBinding { port } => write!(
                f,
                "optional port `{port}` is missing an explicit presence binding in StagedBindings::optional_ports"
            ),
        }
    }
}

impl std::error::Error for CodegenV2Error {}

/// Const field descriptor for `Spec`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConstSpecField {
    /// Original staged parameter name (e.g. `"TOP_K"`, `"GLU_LIMIT"`).
    pub staged_name: String,
    /// Rust snake_case field name in `Spec` (e.g. `"top_k"`, `"glu_limit"`).
    pub field_name: String,
    pub ty: ConstTy,
    /// True when the const parameter is `Option<T>` (e.g. `const GLU_LIMIT: Option<f32>`).
    pub optional: bool,
}

/// Representation parameter descriptor for `Spec`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReprSpecField {
    /// Original staged parameter name (e.g. `"W"`, `"A"`).
    pub staged_name: String,
    /// Rust snake_case field name in `Spec` (e.g. `"w"`, `"a"`).
    pub field_name: String,
}

/// Parameter kind in generated `Args<'a>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArgParamKindV2 {
    /// Dense or packed immutable tensor `&'a seismic::Tensor`.
    TensorShared,
    /// Mutable tensor `&'a mut seismic::Tensor`.
    TensorMutable,
    /// Owned tensor `seismic::Tensor`.
    TensorOwned,
    /// Certified index/range/niche-enum view `seismic::v2::CertifiedTensor<'a>`.
    CertifiedTensor,
    /// Plain scalar value (`f32`, `u32`, `u64`, `i32`, `bool`, etc.).
    Scalar(DType),
    /// Refined scalar index/range (`u64`, `(u64, u64)`, `Option<u64>`).
    RefinedScalar(RefinedScalarKind),
    /// Shared multi-lane async ring handle `&'a seismic::v2::RingHandle`.
    Ring,
    /// Linear cross-kernel lease token `seismic::v2::LeaseHandle`.
    Lease,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefinedScalarKind {
    Index,
    Range,
    OptIndex,
    NicheEnum,
}

/// One parameter in generated `Args<'a>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArgParamV2 {
    pub name: String,
    pub kind: ArgParamKindV2,
    pub optional: bool,
}

/// One result field in generated `Results` (and `OutputArgs<'a>` if tensor).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResultFieldV2 {
    pub name: String,
    pub kind: ResultFieldKindV2,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResultFieldKindV2 {
    Tensor,
    CertifiedTensor,
    Scalar(DType),
    Range,
    Lease,
}

/// Complete, backend-agnostic binding specification for one Seismic v2 entry.
/// Can be constructed directly from a [`CallSchemaV2`] or built programmatically.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EntryV2BindingSpec {
    pub entry_name: String,
    pub const_params: Vec<ConstSpecField>,
    pub repr_params: Vec<ReprSpecField>,
    pub params: Vec<ArgParamV2>,
    pub results: Vec<ResultFieldV2>,
}

impl EntryV2BindingSpec {
    /// Derive an [`EntryV2BindingSpec`] directly from a checked [`CallSchemaV2`].
    pub fn from_schema(entry_name: impl Into<String>, schema: &CallSchemaV2) -> Self {
        let mut const_params = Vec::new();
        let mut repr_params = Vec::new();
        for sp in &schema.staged_params {
            match sp {
                StagedParam::Dim { .. } => {}
                StagedParam::Const { name, ty, .. } => {
                    const_params.push(ConstSpecField {
                        staged_name: name.clone(),
                        field_name: to_snake_case(name),
                        ty: ty.clone(),
                        optional: false,
                    });
                }
                StagedParam::Repr { name, .. } => {
                    repr_params.push(ReprSpecField {
                        staged_name: name.clone(),
                        field_name: to_snake_case(name),
                    });
                }
            }
        }

        let params = schema
            .parameters
            .iter()
            .map(arg_param_from_schema)
            .collect();

        let results = schema
            .results
            .iter()
            .map(|leaf| {
                let name = if leaf.path.is_empty() {
                    "value".to_owned()
                } else {
                    format!(
                        "r{}",
                        leaf.path
                            .iter()
                            .map(u32::to_string)
                            .collect::<Vec<_>>()
                            .join("_")
                    )
                };
                let kind = match &leaf.kind {
                    seismic_lang::entry::ResultKind::Tensor { .. } => ResultFieldKindV2::Tensor,
                    seismic_lang::entry::ResultKind::Scalar(dt) => ResultFieldKindV2::Scalar(*dt),
                    seismic_lang::entry::ResultKind::Index { .. } => {
                        ResultFieldKindV2::Scalar(DType::U64)
                    }
                    seismic_lang::entry::ResultKind::Range { .. } => {
                        ResultFieldKindV2::Range
                    }
                };
                ResultFieldV2 { name, kind }
            })
            .collect();

        Self {
            entry_name: entry_name.into(),
            const_params,
            repr_params,
            params,
            results,
        }
    }

    /// Derive an [`EntryV2BindingSpec`] directly from a typechecked
    /// [`CheckedEntryV2`] (pre-monomorphization) so build scripts can emit
    /// typed `Spec`/`Args`/`Results`/`OutputArgs`/`Entry` bindings for every
    /// entry in a v2 `.seismic` module.
    pub fn from_checked_entry(entry_name: impl Into<String>, entry: &CheckedEntryV2) -> Self {
        let optional_consts: HashSet<&str> = entry
            .decl
            .staged_params
            .iter()
            .filter_map(|sp| match sp {
                StagedParamAst::Const {
                    name,
                    ty: ConstTypeAst::Option(_),
                    ..
                } => Some(name.as_str()),
                _ => None,
            })
            .collect();

        let mut const_params = Vec::new();
        let mut repr_params = Vec::new();
        for sp in &entry.staged_params {
            match sp {
                StagedParam::Dim { .. } => {}
                StagedParam::Const { name, ty, .. } => {
                    const_params.push(ConstSpecField {
                        staged_name: name.clone(),
                        field_name: to_snake_case(name),
                        ty: ty.clone(),
                        optional: optional_consts.contains(name.as_str()),
                    });
                }
                StagedParam::Repr { name, .. } => {
                    repr_params.push(ReprSpecField {
                        staged_name: name.clone(),
                        field_name: to_snake_case(name),
                    });
                }
            }
        }

        let params = entry.parameters.iter().map(arg_param_from_schema).collect();

        let results = match &entry.decl.return_spec {
            None => Vec::new(),
            Some(ReturnSpec::Single { ty, .. }) => vec![ResultFieldV2 {
                name: "value".to_owned(),
                kind: result_kind_from_type_expr(ty),
            }],
            Some(ReturnSpec::Tuple(elems)) => elems
                .iter()
                .enumerate()
                .map(|(i, (_, ty))| ResultFieldV2 {
                    name: format!("r{i}"),
                    kind: result_kind_from_type_expr(ty),
                })
                .collect(),
        };

        Self {
            entry_name: entry_name.into(),
            const_params,
            repr_params,
            params,
            results,
        }
    }
}

fn result_kind_from_type_expr(ty: &TypeExpr) -> ResultFieldKindV2 {
    match ty {
        TypeExpr::Scalar(dt) => ResultFieldKindV2::Scalar(*dt),
        TypeExpr::Shaped { elem, .. } | TypeExpr::ViewRef { elem, .. } => {
            if matches!(
                elem.as_ref(),
                TypeExpr::Index { .. } | TypeExpr::Range { .. }
            ) {
                ResultFieldKindV2::CertifiedTensor
            } else {
                ResultFieldKindV2::Tensor
            }
        }
        TypeExpr::Index { .. } => ResultFieldKindV2::Scalar(DType::U64),
        TypeExpr::Range { .. } => ResultFieldKindV2::Range,
        TypeExpr::Lease { .. } => ResultFieldKindV2::Lease,
        TypeExpr::Option(inner) => result_kind_from_type_expr(inner),
        TypeExpr::Named { .. } => ResultFieldKindV2::Scalar(DType::U32),
        TypeExpr::RingRef { .. } | TypeExpr::Tuple(_) => ResultFieldKindV2::Tensor,
    }
}

fn arg_param_from_schema(p: &ParameterV2) -> ArgParamV2 {
    let kind = match &p.kind {
        ParameterKindV2::View(view) => {
            let is_refined = matches!(view.elem, ViewElem::Refined(_));
            match &view.backing {
                ViewBacking::Storage(storage) => match storage.access {
                    TensorAccess::Mutable | TensorAccess::Host { write: true } => {
                        ArgParamKindV2::TensorMutable
                    }
                    TensorAccess::Owned => ArgParamKindV2::TensorOwned,
                    TensorAccess::Shared | TensorAccess::Host { write: false } => {
                        if is_refined {
                            ArgParamKindV2::CertifiedTensor
                        } else {
                            ArgParamKindV2::TensorShared
                        }
                    }
                },
                ViewBacking::LazyTable(_) => {
                    if is_refined {
                        ArgParamKindV2::CertifiedTensor
                    } else {
                        ArgParamKindV2::TensorShared
                    }
                }
            }
        }
        ParameterKindV2::Scalar { dtype, .. } => ArgParamKindV2::Scalar(*dtype),
        ParameterKindV2::Refined(r) => ArgParamKindV2::RefinedScalar(match r {
            RefinedIndexTy::Index { .. } => RefinedScalarKind::Index,
            RefinedIndexTy::Range { .. } => RefinedScalarKind::Range,
            RefinedIndexTy::OptIndex { .. } => RefinedScalarKind::OptIndex,
            RefinedIndexTy::NicheEnum(_) => RefinedScalarKind::NicheEnum,
        }),
        ParameterKindV2::Ring(_) => ArgParamKindV2::Ring,
        ParameterKindV2::Lease(_) => ArgParamKindV2::Lease,
    };
    ArgParamV2 {
        name: p.name.clone(),
        kind,
        optional: p.optional,
    }
}

/// Derive the post-monomorphization `BindObligation` list ONCE from a prepared
/// `CallSchemaV2` + `StagedBindings`, resolving optional port presence solely
/// from `bindings.optional_ports` (failing closed if any optional port binding
/// is missing, and never dropping obligations for present optional ports).
pub fn derive_bind_obligations(
    schema: &CallSchemaV2,
    bindings: &StagedBindings,
) -> Result<Vec<BindObligation>, CodegenV2Error> {
    let mut absent_params = HashSet::new();
    for p in &schema.parameters {
        if p.optional {
            match bindings.optional_ports.get(&p.name) {
                Some(true) => {}
                Some(false) => {
                    absent_params.insert(p.id);
                }
                None => {
                    return Err(CodegenV2Error::MissingOptionalPortBinding {
                        port: p.name.clone(),
                    });
                }
            }
        }
    }

    let mut out = Vec::with_capacity(schema.bind_obligations.len());
    for ob in &schema.bind_obligations {
        match ob {
            BindObligation::SelectionCapacity {
                span_params,
                block_rows_param,
                bitmap_bits,
            } => {
                if absent_params.contains(block_rows_param) {
                    continue;
                }
                let present_spans: Vec<_> = span_params
                    .iter()
                    .copied()
                    .filter(|p| !absent_params.contains(p))
                    .collect();
                if !present_spans.is_empty() {
                    out.push(BindObligation::SelectionCapacity {
                        span_params: present_spans,
                        block_rows_param: *block_rows_param,
                        bitmap_bits: bitmap_bits.clone(),
                    });
                }
            }
            other => {
                if !obligation_references_any(other, &absent_params) {
                    out.push(other.clone());
                }
            }
        }
    }
    Ok(out)
}

fn obligation_references_any(
    ob: &BindObligation,
    absent: &HashSet<seismic_lang::ids::ParameterId>,
) -> bool {
    match ob {
        BindObligation::IndexBounds { param, .. }
        | BindObligation::RangeBounds { param, .. }
        | BindObligation::SegmentDisjoint { param, .. }
        | BindObligation::UniqueIndex { param, .. }
        | BindObligation::ScalarPositive { param }
        | BindObligation::NicheEnumValid { param, .. } => absent.contains(param),
        BindObligation::IndexValueDisjoint { lhs, rhs, .. } => {
            absent.contains(lhs) || absent.contains(rhs)
        }
        BindObligation::BufferByteDisjoint { params, .. } => {
            absent.contains(&params[0]) || absent.contains(&params[1])
        }
        BindObligation::SelectionCapacity {
            span_params,
            block_rows_param,
            ..
        } => {
            absent.contains(block_rows_param)
                || span_params.iter().all(|p| absent.contains(p))
        }
    }
}

/// Render clean Rust bindings for a Seismic v2 entry (`Spec`, `Args<'a>`,
/// `Results`, `OutputArgs<'a>`, `Entry`, `unsafe impl EntryV2`, and `prepare`).
pub fn render_entry_v2(spec: &EntryV2BindingSpec) -> Result<String, CodegenV2Error> {
    validate_ident(&spec.entry_name)?;

    // Collect deduplicated optional port presence fields (`has_<param>`).
    let optional_ports: Vec<&ArgParamV2> = spec.params.iter().filter(|p| p.optional).collect();
    let presence_names: HashSet<String> = optional_ports
        .iter()
        .map(|p| format!("has_{}", p.name))
        .collect();
    let opt_presence_alias_names: HashSet<String> = optional_ports
        .iter()
        .map(|p| format!("has_opt_{}", p.name))
        .collect();

    // Validate no duplicate fields and no redundant `has_<opt>` / `has_opt_<opt>` consts!
    let mut spec_fields_seen = HashSet::new();
    for c in &spec.const_params {
        validate_ident(&c.field_name)?;
        if presence_names.contains(&c.field_name)
            || opt_presence_alias_names.contains(&c.field_name)
        {
            return Err(CodegenV2Error::DuplicatePresenceFlag {
                entry: spec.entry_name.clone(),
                field: c.field_name.clone(),
            });
        }
        if !spec_fields_seen.insert(c.field_name.clone()) {
            return Err(CodegenV2Error::DuplicateFieldName {
                entry: spec.entry_name.clone(),
                struct_name: "Spec",
                field: c.field_name.clone(),
            });
        }
    }
    for r in &spec.repr_params {
        validate_ident(&r.field_name)?;
        if !spec_fields_seen.insert(r.field_name.clone()) {
            return Err(CodegenV2Error::DuplicateFieldName {
                entry: spec.entry_name.clone(),
                struct_name: "Spec",
                field: r.field_name.clone(),
            });
        }
    }
    for opt in &optional_ports {
        let field = format!("has_{}", opt.name);
        validate_ident(&field)?;
        if !spec_fields_seen.insert(field.clone()) {
            return Err(CodegenV2Error::DuplicateFieldName {
                entry: spec.entry_name.clone(),
                struct_name: "Spec",
                field,
            });
        }
    }
    if !spec_fields_seen.insert("precision".to_owned()) {
        return Err(CodegenV2Error::DuplicateFieldName {
            entry: spec.entry_name.clone(),
            struct_name: "Spec",
            field: "precision".to_owned(),
        });
    }

    let mut arg_fields_seen = HashSet::new();
    for p in &spec.params {
        validate_ident(&p.name)?;
        if !arg_fields_seen.insert(p.name.clone()) {
            return Err(CodegenV2Error::DuplicateFieldName {
                entry: spec.entry_name.clone(),
                struct_name: "Args",
                field: p.name.clone(),
            });
        }
    }

    let mut out = String::new();
    let _ = writeln!(out, "pub mod {} {{", spec.entry_name);

    // 1. Emit finite const enums declared in staged const parameters.
    let mut emitted_enums: BTreeMap<&str, &[String]> = BTreeMap::new();
    for c in &spec.const_params {
        if let ConstTy::Enum { name, variants } = &c.ty {
            emitted_enums.entry(name.as_str()).or_insert(variants.as_slice());
        }
    }
    for (enum_name, variants) in &emitted_enums {
        validate_ident(enum_name)?;
        let _ = writeln!(
            out,
            "    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]"
        );
        let _ = writeln!(out, "    pub enum {enum_name} {{");
        for (ordinal, variant) in variants.iter().enumerate() {
            validate_ident(variant)?;
            let _ = writeln!(out, "        {variant} = {ordinal},");
        }
        let _ = writeln!(out, "    }}\n");
    }

    // 2. Emit `pub struct Spec` (total `Eq + Hash`, canonical `F32Bits`, deduplicated optionals).
    let _ = writeln!(out, "    #[derive(Clone, Debug, PartialEq, Eq, Hash)]");
    let _ = writeln!(out, "    pub struct Spec {{");
    for c in &spec.const_params {
        let base_ty = render_const_ty(&c.ty);
        if c.optional {
            let _ = writeln!(out, "        pub {}: Option<{base_ty}>,", c.field_name);
        } else {
            let _ = writeln!(out, "        pub {}: {base_ty},", c.field_name);
        }
    }
    for r in &spec.repr_params {
        let _ = writeln!(out, "        pub {}: seismic::Element,", r.field_name);
    }
    for opt in &optional_ports {
        let _ = writeln!(out, "        pub has_{}: bool,", opt.name);
    }
    let _ = writeln!(out, "        pub precision: seismic::PrecisionContract,");
    let _ = writeln!(out, "    }}\n");

    // 3. Emit `pub struct Args<'a>`.
    let needs_lifetime = spec.params.iter().any(|p| param_uses_lifetime(&p.kind));
    let _ = writeln!(out, "    pub struct Args<'a> {{");
    for p in &spec.params {
        let ty = render_arg_ty(&p.kind, p.optional);
        let _ = writeln!(out, "        pub {}: {ty},", p.name);
    }
    if !needs_lifetime {
        let _ = writeln!(out, "        pub _marker: core::marker::PhantomData<&'a ()>,");
    }
    let _ = writeln!(out, "    }}\n");

    // 4. Emit `pub struct Results`.
    let _ = writeln!(out, "    pub struct Results {{");
    for r in &spec.results {
        validate_ident(&r.name)?;
        let ty = render_result_ty(&r.kind);
        let _ = writeln!(out, "        pub {}: {ty},", r.name);
    }
    let _ = writeln!(out, "    }}\n");

    // 5. Emit `pub struct OutputArgs<'a>`.
    let tensor_results: Vec<&ResultFieldV2> = spec
        .results
        .iter()
        .filter(|r| {
            matches!(
                r.kind,
                ResultFieldKindV2::Tensor | ResultFieldKindV2::CertifiedTensor
            )
        })
        .collect();
    if tensor_results.is_empty() {
        let _ = writeln!(out, "    #[derive(Default)]");
    }
    let _ = writeln!(out, "    pub struct OutputArgs<'a> {{");
    if tensor_results.is_empty() {
        let _ = writeln!(out, "        pub _marker: core::marker::PhantomData<&'a ()>,");
    } else {
        for r in &tensor_results {
            let _ = writeln!(out, "        pub {}: &'a mut seismic::Tensor,", r.name);
        }
    }
    let _ = writeln!(out, "    }}\n");

    // 6. Emit `pub struct Entry;` and `unsafe impl seismic::v2::EntryV2 for Entry`.
    let _ = writeln!(out, "    pub struct Entry;\n");
    let _ = writeln!(out, "    unsafe impl seismic::v2::EntryV2 for Entry {{");
    let _ = writeln!(out, "        type Spec = Spec;");
    let _ = writeln!(out, "        type Args<'a> = Args<'a>;");
    let _ = writeln!(out, "        type Results = Results;");
    let _ = writeln!(out, "        type OutputArgs<'a> = OutputArgs<'a>;");
    let _ = writeln!(out, "        const NAME: &'static str = \"{}\";\n", spec.entry_name);

    // `encode_spec`
    let _ = writeln!(
        out,
        "        fn encode_spec(spec: &Self::Spec) -> seismic::v2::StagedBindings {{"
    );
    let _ = writeln!(out, "            let mut bindings = seismic::v2::StagedBindings::default();");
    for c in &spec.const_params {
        if c.optional {
            let _ = writeln!(
                out,
                "            if let Some(val) = spec.{} {{",
                c.field_name
            );
            let _ = writeln!(
                out,
                "                bindings.consts.insert(\"{}\".to_owned(), {});",
                c.staged_name,
                render_const_value_expr(&c.ty, "val")
            );
            let _ = writeln!(out, "            }}");
        } else {
            let _ = writeln!(
                out,
                "            bindings.consts.insert(\"{}\".to_owned(), {});",
                c.staged_name,
                render_const_value_expr(&c.ty, &format!("spec.{}", c.field_name))
            );
        }
    }
    for r in &spec.repr_params {
        let _ = writeln!(
            out,
            "            bindings.reprs.insert(\"{}\".to_owned(), spec.{}.id());",
            r.staged_name, r.field_name
        );
    }
    for opt in &optional_ports {
        let _ = writeln!(
            out,
            "            bindings.optional_ports.insert(\"{}\".to_owned(), spec.has_{});",
            opt.name, opt.name
        );
    }
    let _ = writeln!(out, "            bindings");
    let _ = writeln!(out, "        }}\n");

    // `spec_precision`
    let _ = writeln!(
        out,
        "        fn spec_precision(spec: &Self::Spec) -> &seismic::PrecisionContract {{"
    );
    let _ = writeln!(out, "            &spec.precision");
    let _ = writeln!(out, "        }}\n");

    // `validate_optional_ports`
    let _ = writeln!(
        out,
        "        fn validate_optional_ports(spec: &Self::Spec, args: &Self::Args<'_>) -> Result<(), seismic::v2::OptionalPortMismatch> {{"
    );
    if optional_ports.is_empty() {
        let _ = writeln!(out, "            let _ = (spec, args);");
    } else {
        for opt in &optional_ports {
            let _ = writeln!(
                out,
                "            if args.{0}.is_some() != spec.has_{0} {{",
                opt.name
            );
            let _ = writeln!(
                out,
                "                return Err(seismic::v2::OptionalPortMismatch {{ port: \"{0}\", spec_present: spec.has_{0}, arg_present: args.{0}.is_some() }});",
                opt.name
            );
            let _ = writeln!(out, "            }}");
        }
    }
    let _ = writeln!(out, "            Ok(())");
    let _ = writeln!(out, "        }}");
    let _ = writeln!(out, "    }}");
    let _ = writeln!(out, "}}");

    Ok(out)
}

fn render_const_ty(ty: &ConstTy) -> String {
    match ty {
        ConstTy::Bool => "bool".to_owned(),
        ConstTy::U32 => "u32".to_owned(),
        ConstTy::U64 => "u64".to_owned(),
        ConstTy::I32 => "i32".to_owned(),
        ConstTy::F32Bits => "seismic::v2::F32Bits".to_owned(),
        ConstTy::Enum { name, .. } => name.clone(),
    }
}

fn render_const_value_expr(ty: &ConstTy, expr: &str) -> String {
    match ty {
        ConstTy::Bool => format!("seismic::v2::ConstValue::Bool({expr})"),
        ConstTy::U32 => format!("seismic::v2::ConstValue::U32({expr})"),
        ConstTy::U64 => format!("seismic::v2::ConstValue::U64({expr})"),
        ConstTy::I32 => format!("seismic::v2::ConstValue::I32({expr})"),
        ConstTy::F32Bits => format!("seismic::v2::ConstValue::F32Bits({expr}.0)"),
        ConstTy::Enum { name, .. } => format!(
            "seismic::v2::ConstValue::EnumVariant {{ enum_name: \"{name}\".to_owned(), ordinal: {expr} as u32 }}"
        ),
    }
}

fn param_uses_lifetime(kind: &ArgParamKindV2) -> bool {
    matches!(
        kind,
        ArgParamKindV2::TensorShared
            | ArgParamKindV2::TensorMutable
            | ArgParamKindV2::CertifiedTensor
            | ArgParamKindV2::Ring
    )
}

fn render_arg_ty(kind: &ArgParamKindV2, optional: bool) -> String {
    let base = match kind {
        ArgParamKindV2::TensorShared => "&'a seismic::Tensor".to_owned(),
        ArgParamKindV2::TensorMutable => "&'a mut seismic::Tensor".to_owned(),
        ArgParamKindV2::TensorOwned => "seismic::Tensor".to_owned(),
        ArgParamKindV2::CertifiedTensor => "seismic::v2::CertifiedTensor<'a>".to_owned(),
        ArgParamKindV2::Scalar(dt) => render_dtype(*dt).to_owned(),
        ArgParamKindV2::RefinedScalar(RefinedScalarKind::Index)
        | ArgParamKindV2::RefinedScalar(RefinedScalarKind::NicheEnum) => "u64".to_owned(),
        ArgParamKindV2::RefinedScalar(RefinedScalarKind::Range) => "(u64, u64)".to_owned(),
        ArgParamKindV2::RefinedScalar(RefinedScalarKind::OptIndex) => "Option<u64>".to_owned(),
        ArgParamKindV2::Ring => "&'a seismic::v2::RingHandle".to_owned(),
        ArgParamKindV2::Lease => "seismic::v2::LeaseHandle".to_owned(),
    };
    if optional {
        format!("Option<{base}>")
    } else {
        base
    }
}

fn render_result_ty(kind: &ResultFieldKindV2) -> String {
    match kind {
        ResultFieldKindV2::Tensor => "seismic::Tensor".to_owned(),
        ResultFieldKindV2::CertifiedTensor => {
            "(seismic::Tensor, seismic::v2::BufferCert)".to_owned()
        }
        ResultFieldKindV2::Scalar(dt) => render_dtype(*dt).to_owned(),
        ResultFieldKindV2::Range => "(u64, u64)".to_owned(),
        ResultFieldKindV2::Lease => "seismic::v2::LeaseHandle".to_owned(),
    }
}

fn render_dtype(dt: DType) -> &'static str {
    match dt {
        DType::F32 => "f32",
        DType::F16 | DType::BF16 => "u16",
        DType::I32 => "i32",
        DType::U32 => "u32",
        DType::U64 => "u64",
        DType::Bool => "bool",
    }
}

fn to_snake_case(ident: &str) -> String {
    ident.to_ascii_lowercase()
}

fn is_rust_keyword(name: &str) -> bool {
    matches!(
        name,
        "_" | "as"
            | "async"
            | "await"
            | "break"
            | "const"
            | "continue"
            | "crate"
            | "dyn"
            | "else"
            | "enum"
            | "extern"
            | "false"
            | "fn"
            | "for"
            | "if"
            | "impl"
            | "in"
            | "let"
            | "loop"
            | "match"
            | "mod"
            | "move"
            | "mut"
            | "pub"
            | "ref"
            | "return"
            | "self"
            | "Self"
            | "static"
            | "struct"
            | "super"
            | "trait"
            | "true"
            | "type"
            | "unsafe"
            | "use"
            | "where"
            | "while"
            | "abstract"
            | "become"
            | "box"
            | "do"
            | "final"
            | "gen"
            | "macro"
            | "override"
            | "priv"
            | "try"
            | "typeof"
            | "unsized"
            | "virtual"
            | "yield"
    )
}

fn validate_ident(name: &str) -> Result<(), CodegenV2Error> {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return Err(CodegenV2Error::InvalidIdentifier {
            name: name.to_owned(),
        });
    };
    if !(first.is_ascii_alphabetic() || first == '_')
        || !chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
        || is_rust_keyword(name)
    {
        return Err(CodegenV2Error::InvalidIdentifier {
            name: name.to_owned(),
        });
    }
    Ok(())
}

/// Errors returned by [`BuildV2::run`].
#[derive(Debug)]
pub enum BuildV2Error {
    Io(std::io::Error),
    Environment(String),
    Parse {
        file: PathBuf,
        error: seismic_lang::v2::ParseError,
    },
    Check {
        file: PathBuf,
        error: seismic_lang::v2::CheckError,
    },
    DuplicateEntry {
        name: String,
    },
    Codegen(CodegenV2Error),
    EmptySources,
}

impl fmt::Display for BuildV2Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "seismic v2 build I/O error: {e}"),
            Self::Environment(msg) => write!(f, "seismic v2 build environment error: {msg}"),
            Self::Parse { file, error } => {
                write!(f, "seismic v2 parse error in {}: {error:?}", file.display())
            }
            Self::Check { file, error } => {
                write!(f, "seismic v2 typecheck error in {}: {error}", file.display())
            }
            Self::DuplicateEntry { name } => {
                write!(f, "duplicate seismic v2 entry `{name}` across source files")
            }
            Self::Codegen(e) => write!(f, "seismic v2 codegen error: {e}"),
            Self::EmptySources => write!(f, "seismic v2 build found no `.seismic` source files"),
        }
    }
}

impl std::error::Error for BuildV2Error {}

impl From<std::io::Error> for BuildV2Error {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<CodegenV2Error> for BuildV2Error {
    fn from(e: CodegenV2Error) -> Self {
        Self::Codegen(e)
    }
}

/// Render a full Rust module for one or more typechecked Seismic v2 modules:
/// - `pub const IDENTITY: &str`
/// - `pub const ENTRY_NAMES: &[&str]`
/// - `pub mod constants` (integer `const` declarations)
/// - One `pub mod <entry>` per checked entry with `Spec`, `Args<'a>`,
///   `Results`, `OutputArgs<'a>`, `Entry`, and `unsafe impl EntryV2`.
pub fn render_modules_v2(
    modules: &[CheckedModuleV2],
    identity: &str,
) -> Result<String, BuildV2Error> {
    let mut entry_names: BTreeMap<&str, &CheckedEntryV2> = BTreeMap::new();
    let mut consts: BTreeMap<&str, u64> = BTreeMap::new();
    for module in modules {
        for (name, decl) in &module.consts {
            if let seismic_lang::v2::ast::ExprKind::IntLit(val, _) = decl.value.kind {
                validate_ident(name)?;
                consts.entry(name.as_str()).or_insert(val);
            }
        }
        for (name, entry) in &module.entries {
            if entry_names.insert(name.as_str(), entry).is_some() {
                return Err(BuildV2Error::DuplicateEntry {
                    name: name.clone(),
                });
            }
        }
    }

    let mut out = String::new();
    let _ = writeln!(out, "// Generated by seismic-build::v2 — do not edit.");
    let _ = writeln!(out, "pub const IDENTITY: &str = \"{identity}\";");
    let _ = writeln!(out, "pub const ENTRY_NAMES: &[&str] = &[");
    for name in entry_names.keys() {
        let _ = writeln!(out, "    \"{name}\",");
    }
    let _ = writeln!(out, "];\n");

    let _ = writeln!(out, "pub mod constants {{");
    for (name, val) in &consts {
        let _ = writeln!(out, "    pub const {name}: u64 = {val};");
    }
    let _ = writeln!(out, "}}\n");

    for (name, entry) in &entry_names {
        let spec = EntryV2BindingSpec::from_checked_entry(*name, entry);
        let entry_code = render_entry_v2(&spec)?;
        out.push_str(&entry_code);
        out.push('\n');
    }

    Ok(out)
}

/// Convenience wrapper around [`render_modules_v2`] for a single module.
pub fn render_module_v2(
    module: &CheckedModuleV2,
    identity: &str,
) -> Result<String, BuildV2Error> {
    render_modules_v2(std::slice::from_ref(module), identity)
}

/// Outputs produced by [`BuildV2::run`].
#[derive(Clone, Debug)]
pub struct BuildV2Artifacts {
    pub rust_source_path: PathBuf,
    pub identity: String,
    pub entry_count: usize,
    pub source_files: Vec<PathBuf>,
}

/// Build-script driver for Seismic v2 `.seismic` source directories.
///
/// Parses and typechecks all `.seismic` files together as one v2 module,
/// emits `<OUT_DIR>/<module_name>.rs`, and prints `cargo:rerun-if-changed`
/// directives for every source file and directory.
pub struct BuildV2 {
    module_name: String,
    sources: Vec<PathBuf>,
    out_dir: Option<PathBuf>,
}

impl BuildV2 {
    pub fn new(module_name: impl Into<String>) -> Self {
        Self {
            module_name: module_name.into(),
            sources: Vec::new(),
            out_dir: None,
        }
    }

    /// Add a `.seismic` file or directory of `.seismic` files.
    pub fn source(mut self, path: impl Into<PathBuf>) -> Self {
        self.sources.push(path.into());
        self
    }

    /// Override `OUT_DIR` (primarily for unit tests).
    pub fn out_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.out_dir = Some(path.into());
        self
    }

    /// Parse, typecheck, and emit `<OUT_DIR>/<module_name>.rs`.
    pub fn run(self) -> Result<BuildV2Artifacts, BuildV2Error> {
        let out_dir = match self.out_dir {
            Some(dir) => dir,
            None => PathBuf::from(
                std::env::var_os("OUT_DIR")
                    .ok_or_else(|| BuildV2Error::Environment("OUT_DIR is not set".to_owned()))?,
            ),
        };

        let mut files = Vec::new();
        for src in &self.sources {
            println!("cargo:rerun-if-changed={}", src.display());
            collect_seismic_files(src, &mut files)?;
        }
        files.sort();
        files.dedup();
        if files.is_empty() {
            return Err(BuildV2Error::EmptySources);
        }

        let mut hasher = Sha256::new();
        hasher.update(b"seismic-v2:");
        let mut checked_modules = Vec::with_capacity(files.len());
        for file in &files {
            println!("cargo:rerun-if-changed={}", file.display());
            let content = std::fs::read_to_string(file)?;
            let rel = file.file_name().and_then(|n| n.to_str()).unwrap_or("");
            hasher.update(rel.as_bytes());
            hasher.update([0]);
            hasher.update(content.as_bytes());
            hasher.update([0]);
            let ast = seismic_lang::v2::parse_module(&content).map_err(|error| {
                BuildV2Error::Parse {
                    file: file.clone(),
                    error,
                }
            })?;
            let checked = seismic_lang::v2::check_module(&content, &ast).map_err(|error| {
                BuildV2Error::Check {
                    file: file.clone(),
                    error,
                }
            })?;
            checked_modules.push(checked);
        }

        let digest = hasher.finalize();
        let identity: String = digest.iter().take(16).map(|b| format!("{b:02x}")).collect();

        let entry_count: usize = checked_modules.iter().map(|m| m.entries.len()).sum();
        let rust_code = render_modules_v2(&checked_modules, &identity)?;

        let rust_source_path = out_dir.join(format!("{}.rs", self.module_name));
        if std::fs::read_to_string(&rust_source_path).ok().as_deref() != Some(rust_code.as_str()) {
            std::fs::write(&rust_source_path, rust_code)?;
        }

        Ok(BuildV2Artifacts {
            rust_source_path,
            identity,
            entry_count,
            source_files: files,
        })
    }
}

fn collect_seismic_files(path: &Path, out: &mut Vec<PathBuf>) -> Result<(), std::io::Error> {
    if path.is_file() {
        if path.extension().and_then(|e| e.to_str()) == Some("seismic") {
            out.push(path.to_path_buf());
        }
        return Ok(());
    }
    for entry in std::fs::read_dir(path)? {
        let entry = entry?;
        let p = entry.path();
        if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("seismic") {
            out.push(p);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_lang::v2::types::F32Bits;
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    fn dense_expand_spec() -> EntryV2BindingSpec {
        EntryV2BindingSpec {
            entry_name: "dense_expand".to_owned(),
            const_params: vec![
                ConstSpecField {
                    staged_name: "ACT".to_owned(),
                    field_name: "act".to_owned(),
                    ty: ConstTy::Enum {
                        name: "Activation".to_owned(),
                        variants: vec!["Silu".into(), "Gelu".into(), "Relu2".into()],
                    },
                    optional: false,
                },
                ConstSpecField {
                    staged_name: "GLU_LIMIT".to_owned(),
                    field_name: "glu_limit".to_owned(),
                    ty: ConstTy::F32Bits,
                    optional: true,
                },
            ],
            repr_params: vec![
                ReprSpecField {
                    staged_name: "W".to_owned(),
                    field_name: "w".to_owned(),
                },
                ReprSpecField {
                    staged_name: "A".to_owned(),
                    field_name: "a".to_owned(),
                },
            ],
            params: vec![
                ArgParamV2 {
                    name: "x".to_owned(),
                    kind: ArgParamKindV2::TensorShared,
                    optional: false,
                },
                ArgParamV2 {
                    name: "gate_w".to_owned(),
                    kind: ArgParamKindV2::TensorShared,
                    optional: false,
                },
                ArgParamV2 {
                    name: "up_w".to_owned(),
                    kind: ArgParamKindV2::TensorShared,
                    optional: false,
                },
                ArgParamV2 {
                    name: "bias".to_owned(),
                    kind: ArgParamKindV2::TensorShared,
                    optional: true,
                },
                ArgParamV2 {
                    name: "out".to_owned(),
                    kind: ArgParamKindV2::TensorMutable,
                    optional: false,
                },
            ],
            results: vec![],
        }
    }

    fn routed_round_spec() -> EntryV2BindingSpec {
        EntryV2BindingSpec {
            entry_name: "routed_round".to_owned(),
            const_params: vec![
                ConstSpecField {
                    staged_name: "TOP_K".to_owned(),
                    field_name: "top_k".to_owned(),
                    ty: ConstTy::U32,
                    optional: false,
                },
                ConstSpecField {
                    staged_name: "GLU_LIMIT".to_owned(),
                    field_name: "glu_limit".to_owned(),
                    ty: ConstTy::F32Bits,
                    optional: true,
                },
            ],
            repr_params: vec![
                ReprSpecField {
                    staged_name: "W".to_owned(),
                    field_name: "w".to_owned(),
                },
                ReprSpecField {
                    staged_name: "A".to_owned(),
                    field_name: "a".to_owned(),
                },
            ],
            params: vec![
                ArgParamV2 {
                    name: "x".to_owned(),
                    kind: ArgParamKindV2::TensorShared,
                    optional: false,
                },
                ArgParamV2 {
                    name: "w".to_owned(),
                    kind: ArgParamKindV2::TensorShared,
                    optional: false,
                },
                ArgParamV2 {
                    name: "bias".to_owned(),
                    kind: ArgParamKindV2::TensorShared,
                    optional: true,
                },
                ArgParamV2 {
                    name: "routes".to_owned(),
                    kind: ArgParamKindV2::CertifiedTensor,
                    optional: false,
                },
                ArgParamV2 {
                    name: "ring".to_owned(),
                    kind: ArgParamKindV2::Ring,
                    optional: false,
                },
                ArgParamV2 {
                    name: "ticket".to_owned(),
                    kind: ArgParamKindV2::Lease,
                    optional: true,
                },
                ArgParamV2 {
                    name: "out".to_owned(),
                    kind: ArgParamKindV2::TensorMutable,
                    optional: false,
                },
            ],
            results: vec![ResultFieldV2 {
                name: "value".to_owned(),
                kind: ResultFieldKindV2::Lease,
            }],
        }
    }

    #[test]
    fn emits_valid_dense_expand_with_canonical_f32_bits_and_dedup_presence() {
        let code = render_entry_v2(&dense_expand_spec()).expect("dense_expand renders cleanly");

        // Total Eq + Hash on Spec with canonical F32Bits (never raw f32).
        assert!(code.contains("pub mod dense_expand {"));
        assert!(code.contains("#[derive(Clone, Debug, PartialEq, Eq, Hash)]"));
        assert!(code.contains("pub enum Activation {"));
        assert!(code.contains("pub act: Activation,"));
        assert!(code.contains("pub glu_limit: Option<seismic::v2::F32Bits>,"));
        assert!(!code.contains("Option<f32>"));

        // Single deduplicated `has_bias: bool` (zero `has_opt_bias`).
        assert_eq!(code.matches("pub has_bias: bool,").count(), 1);
        assert!(!code.contains("has_opt_bias"));

        // Single precision authority & EntryV2 impl without duplicated bind_obligations.
        assert!(code.contains("pub precision: seismic::PrecisionContract,"));
        assert!(code.contains("unsafe impl seismic::v2::EntryV2 for Entry {"));
        assert!(!code.contains("fn bind_obligations"));

        // Verify F32Bits canonical hashing in Spec-like key.
        let hash_of = |v: F32Bits| {
            let mut h = DefaultHasher::new();
            v.hash(&mut h);
            h.finish()
        };
        let nan_a = F32Bits::from_f32(f32::NAN);
        let nan_b = F32Bits::from_f32(f32::from_bits(0x7FFF_ABCD));
        assert_eq!(nan_a, nan_b);
        assert_eq!(hash_of(nan_a), hash_of(nan_b));
        assert_ne!(hash_of(F32Bits::from_f32(7.0)), hash_of(F32Bits::from_f32(8.0)));
    }

    #[test]
    fn emits_valid_routed_round_with_certified_tensor_ring_and_optional_lease() {
        let code = render_entry_v2(&routed_round_spec()).expect("routed_round renders cleanly");

        assert!(code.contains("pub mod routed_round {"));
        assert!(code.contains("pub top_k: u32,"));
        assert!(code.contains("pub glu_limit: Option<seismic::v2::F32Bits>,"));
        assert!(code.contains("pub w: seismic::Element,"));
        assert!(code.contains("pub a: seismic::Element,"));
        assert_eq!(code.matches("pub has_bias: bool,").count(), 1);
        assert_eq!(code.matches("pub has_ticket: bool,").count(), 1);
        assert!(!code.contains("has_opt_bias"));
        assert!(!code.contains("has_opt_ticket"));

        // Args<'a> uses CertifiedTensor, RingHandle, Option<LeaseHandle>, Option<&Tensor>.
        assert!(code.contains("pub bias: Option<&'a seismic::Tensor>,"));
        assert!(code.contains("pub routes: seismic::v2::CertifiedTensor<'a>,"));
        assert!(code.contains("pub ring: &'a seismic::v2::RingHandle,"));
        assert!(code.contains("pub ticket: Option<seismic::v2::LeaseHandle>,"));
        assert!(code.contains("pub out: &'a mut seismic::Tensor,"));
        assert!(code.contains("pub value: seismic::v2::LeaseHandle,"));

        // Single presence check between Spec and Args.
        assert!(code.contains("if args.bias.is_some() != spec.has_bias"));
        assert!(code.contains("if args.ticket.is_some() != spec.has_ticket"));
    }

    #[test]
    fn rejects_duplicate_has_bias_or_has_opt_bias_const() {
        let mut bad = dense_expand_spec();
        bad.const_params.push(ConstSpecField {
            staged_name: "HAS_BIAS".to_owned(),
            field_name: "has_bias".to_owned(),
            ty: ConstTy::Bool,
            optional: false,
        });
        assert_eq!(
            render_entry_v2(&bad),
            Err(CodegenV2Error::DuplicatePresenceFlag {
                entry: "dense_expand".to_owned(),
                field: "has_bias".to_owned(),
            })
        );

        let mut bad_opt = dense_expand_spec();
        bad_opt.const_params.push(ConstSpecField {
            staged_name: "HAS_OPT_BIAS".to_owned(),
            field_name: "has_opt_bias".to_owned(),
            ty: ConstTy::Bool,
            optional: false,
        });
        assert_eq!(
            render_entry_v2(&bad_opt),
            Err(CodegenV2Error::DuplicatePresenceFlag {
                entry: "dense_expand".to_owned(),
                field: "has_opt_bias".to_owned(),
            })
        );
    }

    #[test]
    fn from_schema_preserves_range_result_and_mutable_refined_views() {
        use seismic_lang::entry::{ResultKind, ResultLeaf};
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::v2::{check_module, monomorphize_entry, parse_module};

        let src = r#"
fn range_and_mut_idx<dim M, dim N>(
    in_idx: &[M] Index<N>,
    out_idx: &mut [M] Index<N>,
) {
    par for i in 0..M {
        out_idx[i] = in_idx[i];
    }
}
"#;
        let ast = parse_module(src).expect("parse v2");
        let checked = check_module(src, &ast).expect("check v2");
        let mut mono = monomorphize_entry(
            &checked,
            "range_and_mut_idx",
            StagedBindings::default(),
            PrecisionContract::Exact,
        )
        .expect("monomorphize");

        // Attach a `ResultKind::Range` leaf to verify `from_schema` preserves it
        // as `(u64, u64)` instead of truncating to `u64`.
        let schema = std::sync::Arc::get_mut(&mut mono.entry.schema).expect("unique schema");
        let n_expr = match &schema.parameters[0].kind {
            ParameterKindV2::View(v) => match &v.elem {
                ViewElem::Refined(RefinedIndexTy::Index { bound, .. }) => *bound,
                other => panic!("expected refined index elem, got {other:?}"),
            },
            other => panic!("expected view param, got {other:?}"),
        };
        let leaf_val = schema.parameters[0].value;
        schema.results.push(ResultLeaf {
            path: vec![],
            value: leaf_val,
            kind: ResultKind::Range { bound: n_expr },
        });

        let spec = EntryV2BindingSpec::from_schema("range_and_mut_idx", schema);
        assert_eq!(spec.params[0].kind, ArgParamKindV2::CertifiedTensor);
        assert_eq!(spec.params[1].kind, ArgParamKindV2::TensorMutable);
        assert_eq!(spec.results[0].kind, ResultFieldKindV2::Range);

        let code = render_entry_v2(&spec).expect("renders cleanly");
        assert!(code.contains("pub in_idx: seismic::v2::CertifiedTensor<'a>,"));
        assert!(code.contains("pub out_idx: &'a mut seismic::Tensor,"));
        assert!(code.contains("pub value: (u64, u64),"));
        // Empty OutputArgs<'a> MUST be constructible (public _marker + Default).
        assert!(code.contains("#[derive(Default)]\n    pub struct OutputArgs<'a> {\n        pub _marker: core::marker::PhantomData<&'a ()>,"));
    }

    #[test]
    fn derive_bind_obligations_uses_bindings_optional_ports_and_fails_closed_if_missing() {
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::v2::{check_module, monomorphize_entry, parse_module};

        let src = r#"
fn opt_obligations<dim M, dim N>(
    opt_a: Option<&[M] Index<N>>,
    opt_b: Option<&[M] Index<N>>,
    block_rows: u64,
    out: &mut [M] f32,
) {
    par for i in 0..M {
        out[i] = 0.0f32;
    }
}
"#;
        let ast = parse_module(src).expect("parse v2");
        let checked = check_module(src, &ast).expect("check v2");
        let mut init_bindings = StagedBindings::default();
        init_bindings.optional_ports.insert("opt_a".to_owned(), false);
        init_bindings.optional_ports.insert("opt_b".to_owned(), false);
        let mut mono = monomorphize_entry(
            &checked,
            "opt_obligations",
            init_bindings,
            PrecisionContract::Exact,
        )
        .expect("monomorphize");

        let schema = std::sync::Arc::get_mut(&mut mono.entry.schema).expect("unique schema");
        let p_opt_a = schema.parameters[0].id;
        let p_opt_b = schema.parameters[1].id;
        let p_block = schema.parameters[2].id;
        let n_expr = match &schema.parameters[0].kind {
            ParameterKindV2::View(v) => match &v.elem {
                ViewElem::Refined(RefinedIndexTy::Index { bound, .. }) => *bound,
                other => panic!("expected refined index elem, got {other:?}"),
            },
            other => panic!("expected view param, got {other:?}"),
        };

        // Ensure `p.present == false` in schema to prove `derive_bind_obligations`
        // resolves presence solely from `bindings.optional_ports`!
        schema.parameters[0].present = false;
        schema.parameters[1].present = false;
        schema.bind_obligations = vec![
            BindObligation::IndexBounds {
                param: p_opt_a,
                bound: n_expr,
                absent_sentinel: None,
            },
            BindObligation::SelectionCapacity {
                span_params: vec![p_opt_a, p_opt_b],
                block_rows_param: p_block,
                bitmap_bits: n_expr,
            },
        ];

        // 1. Missing optional port in `bindings.optional_ports` MUST fail closed.
        let mut partial = StagedBindings::default();
        partial.optional_ports.insert("opt_a".to_owned(), true);
        assert_eq!(
            derive_bind_obligations(schema, &partial),
            Err(CodegenV2Error::MissingOptionalPortBinding {
                port: "opt_b".to_owned(),
            })
        );

        // 2. opt_a present (even though schema.present == false!), opt_b absent:
        //    MUST keep IndexBounds(opt_a) AND keep SelectionCapacity narrowed to [opt_a]!
        partial.optional_ports.insert("opt_b".to_owned(), false);
        let obs = derive_bind_obligations(schema, &partial).expect("valid bindings");
        assert_eq!(obs.len(), 2);
        assert!(matches!(obs[0], BindObligation::IndexBounds { param, .. } if param == p_opt_a));
        assert!(matches!(
            &obs[1],
            BindObligation::SelectionCapacity { span_params, .. } if span_params == &[p_opt_a]
        ));
    }

    #[test]
    fn validate_ident_rejects_rust_keywords() {
        for kw in ["type", "match", "fn", "self", "Self", "crate", "async", "gen", "_"] {
            let mut spec = dense_expand_spec();
            spec.entry_name = kw.to_owned();
            assert_eq!(
                render_entry_v2(&spec),
                Err(CodegenV2Error::InvalidIdentifier {
                    name: kw.to_owned()
                })
            );
        }
    }

    #[test]
    fn build_v2_checks_and_emits_all_32_engine_kernels_v2() {
        let kernels_v2_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../engine/kernels/kernels_v2");
        if !kernels_v2_dir.is_dir() {
            return;
        }
        let tmp = std::env::temp_dir().join(format!(
            "seismic_build_v2_test_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&tmp);
        let artifacts = BuildV2::new("kernels_v2")
            .source(&kernels_v2_dir)
            .out_dir(&tmp)
            .run()
            .expect("all 32 engine kernels_v2/*.seismic files must parse, typecheck, and emit v2 bindings");
        assert_eq!(artifacts.source_files.len(), 32);
        assert!(artifacts.entry_count > 0);
        let emitted = std::fs::read_to_string(&artifacts.rust_source_path).unwrap();
        assert!(emitted.contains("pub mod project_rows {"));
        assert!(emitted.contains("pub mod copy_rows {"));
        assert!(emitted.contains("unsafe impl seismic::v2::EntryV2 for Entry {"));
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
