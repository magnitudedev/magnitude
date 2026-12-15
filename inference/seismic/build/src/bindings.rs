//! Generate Rust bindings from the checked call schema. Arguments retain the
//! source tuple structure while each runtime binding uses its canonical leaf
//! name. Results are collected in the same order as the checked result tree.

use std::collections::{BTreeMap, HashSet};
use std::fmt::{self, Write as _};
use std::path::{Path, PathBuf};

use seismic_lang::bundle::ProgramAssets;
use seismic_lang::entry::TensorAccess;
use seismic_lang::program::channel::{ChannelAbi, ChannelPlaneAbi};
use seismic_lang::program::check::CheckedKernelEntry;
use seismic_lang::program::types::{
    result_port_name, CallSchema, ConstTy, Parameter, ParameterGroup, ParameterKind,
    RefinedIndexTy, ResultKind, ResultLeaf, StagedParam, ValueTreeShape, ViewBacking, ViewElem,
};
use seismic_lang::source;
use seismic_lang::types::DType;
use sha2::{Digest, Sha256};

/// Errors produced while generating Seismic Rust bindings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CodegenError {
    InvalidIdentifier {
        name: String,
    },
    /// A staged constant collides with a generated presence flag.
    DuplicatePresenceFlag {
        entry: String,
        field: String,
    },
    DuplicateFieldName {
        entry: String,
        struct_name: &'static str,
        field: String,
    },
}

impl fmt::Display for CodegenError {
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
        }
    }
}

impl std::error::Error for CodegenError {}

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
pub enum ArgParamKind {
    /// Dense or packed immutable tensor `&'a seismic::Tensor`.
    TensorShared,
    /// Mutable tensor `&'a mut seismic::Tensor`.
    TensorMutable,
    /// Owned tensor `seismic::Tensor`.
    TensorOwned,
    /// Certified index/range/niche-enum view `seismic::kernel::CertifiedTensor<'a>`.
    CertifiedTensor,
    /// Plain scalar value (`f32`, `u32`, `u64`, `i32`, `bool`, etc.).
    Scalar(DType),
    /// Refined scalar index/range (`u64`, `(u64, u64)`, `Option<u64>`).
    RefinedScalar(RefinedScalarKind),
    /// Shared multi-lane async ring handle with its checked payload schema.
    Ring(ChannelAbi),
    /// Linear cross-kernel lease token `seismic::kernel::LeaseHandle`.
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
pub struct ArgParam {
    pub name: String,
    pub kind: ArgParamKind,
    pub optional: bool,
}

/// One result field in generated `Results` (and `OutputArgs<'a>` if tensor).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResultField {
    pub name: String,
    pub kind: ResultFieldKind,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResultFieldKind {
    Tensor,
    CertifiedTensor,
    Scalar(DType),
    Index,
    OptIndex,
    Range,
    Lease { optional: bool },
}

/// Complete, backend-agnostic binding specification for one Seismic entry.
/// Can be constructed directly from a [`CallSchema`] or built programmatically.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EntryBindingSpec {
    pub entry_name: String,
    pub const_params: Vec<ConstSpecField>,
    /// Word-valued enums used by tensor ports. Payload-bearing enums require
    /// dynamic bounds and cannot be represented by a Rust discriminant.
    pub port_enums: BTreeMap<String, Vec<String>>,
    pub repr_params: Vec<ReprSpecField>,
    /// Public arguments retain their source grouping. ABI slots use the checked DFS order.
    pub parameter_groups: Vec<ParameterGroup>,
    pub params: Vec<ArgParam>,
    pub result_tree: ValueTreeShape,
    pub results: Vec<ResultField>,
}

impl EntryBindingSpec {
    pub fn from_schema(entry_name: impl Into<String>, schema: &CallSchema) -> Self {
        Self::project(
            entry_name.into(),
            &schema.staged_params,
            &schema.parameter_groups,
            &schema.parameters,
            &schema.result_tree,
            &schema.results,
        )
    }

    pub fn from_checked_entry(entry_name: impl Into<String>, entry: &CheckedKernelEntry) -> Self {
        Self::project(
            entry_name.into(),
            entry.staged_params(),
            entry.parameter_groups(),
            entry.parameters(),
            entry.result_tree(),
            entry.result_specs(),
        )
    }

    /// Specialization resolves representations. It cannot change the public tuple
    /// shape, result kinds, port order or argument ownership.
    fn project<T>(
        entry_name: String,
        staged: &[StagedParam],
        groups: &[ParameterGroup],
        parameters: &[Parameter],
        tree: &ValueTreeShape,
        leaves: &[ResultLeaf<T>],
    ) -> Self {
        let mut const_params = Vec::new();
        let mut repr_params = Vec::new();
        for sp in staged {
            match sp {
                StagedParam::Dim { .. } => {}
                StagedParam::Const {
                    name, ty, optional, ..
                } => const_params.push(ConstSpecField {
                    staged_name: name.clone(),
                    field_name: to_snake_case(name),
                    ty: ty.clone(),
                    optional: *optional,
                }),
                StagedParam::Repr { name, .. } => repr_params.push(ReprSpecField {
                    staged_name: name.clone(),
                    field_name: to_snake_case(name),
                }),
            }
        }
        let results = leaves
            .iter()
            .map(|leaf| {
                // Observable [0] can mean a single result or a tuple's first
                // field. The source tree distinguishes their Rust bindings.
                let name = if matches!(tree, ValueTreeShape::Leaf(_)) {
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
                    ResultKind::Tensor { .. } => ResultFieldKind::Tensor,
                    ResultKind::RefinedTensor { .. } => ResultFieldKind::CertifiedTensor,
                    ResultKind::Scalar(dt) => ResultFieldKind::Scalar(*dt),
                    ResultKind::Index { .. } => ResultFieldKind::Index,
                    ResultKind::OptIndex { .. } => ResultFieldKind::OptIndex,
                    ResultKind::Range { .. } => ResultFieldKind::Range,
                    ResultKind::Lease { optional, .. } => ResultFieldKind::Lease {
                        optional: *optional,
                    },
                };
                ResultField { name, kind }
            })
            .collect();

        let mut port_enums = BTreeMap::new();
        for param in parameters {
            let ty = match &param.kind {
                ParameterKind::View(view) => match &view.elem {
                    ViewElem::Refined(ty) => ty,
                    _ => continue,
                },
                ParameterKind::Refined(ty) => ty,
                _ => continue,
            };
            if let RefinedIndexTy::NicheEnum(en) = ty {
                if en.variants.iter().all(|variant| matches!(variant.payload, seismic_lang::program::types::NichePayload::Unit)) {
                    port_enums.entry(en.name.clone()).or_insert_with(|| {
                        en.variants.iter().map(|v| v.name.clone()).collect()
                    });
                }
            }
        }

        Self {
            entry_name,
            port_enums,
            const_params,
            repr_params,
            parameter_groups: groups.to_vec(),
            params: parameters.iter().map(arg_param_from_schema).collect(),
            result_tree: tree.clone(),
            results,
        }
    }
}

/// Rust needs a trailing comma for a one-element tuple, including nested ones.
fn render_tree(tree: &ValueTreeShape, leaf: &impl Fn(usize) -> String) -> String {
    match tree {
        ValueTreeShape::Unit => "()".to_owned(),
        ValueTreeShape::Leaf(index) => leaf(*index),
        ValueTreeShape::Tuple(children) => {
            let fields = children
                .iter()
                .map(|child| render_tree(child, leaf))
                .collect::<Vec<_>>();
            let comma = if fields.len() == 1 { "," } else { "" };
            format!("({}{comma})", fields.join(", "))
        }
    }
}

impl ArgParam {
    fn presence_field(&self) -> String {
        format!("has_{}", self.name.replace('.', "_"))
    }
}

fn arg_param_from_schema(p: &Parameter) -> ArgParam {
    let kind = match &p.kind {
        ParameterKind::View(view) => {
            let is_refined = matches!(view.elem, ViewElem::Refined(_));
            let ViewBacking::Storage(storage) = &view.backing;
            match storage.access {
                TensorAccess::Mutable | TensorAccess::Host { write: true } => {
                    ArgParamKind::TensorMutable
                }
                TensorAccess::Owned => ArgParamKind::TensorOwned,
                TensorAccess::Shared | TensorAccess::Host { write: false } => {
                    if is_refined {
                        ArgParamKind::CertifiedTensor
                    } else {
                        ArgParamKind::TensorShared
                    }
                }
            }
        }
        ParameterKind::Scalar { dtype, .. } => ArgParamKind::Scalar(*dtype),
        ParameterKind::Refined(r) => ArgParamKind::RefinedScalar(match r {
            RefinedIndexTy::Index { .. } => RefinedScalarKind::Index,
            RefinedIndexTy::Range { .. } => RefinedScalarKind::Range,
            RefinedIndexTy::OptIndex { .. } => RefinedScalarKind::OptIndex,
            RefinedIndexTy::NicheEnum(_) => RefinedScalarKind::NicheEnum,
        }),
        ParameterKind::Ring(ring) => ArgParamKind::Ring(ring.abi.clone()),
        ParameterKind::Lease(_) => ArgParamKind::Lease,
    };
    ArgParam {
        name: p.name.clone(),
        kind,
        optional: p.optional,
    }
}

/// Inspect a single call schema as Rust declarations. A schema alone has
/// no executable source. Use [`BindingBuild`] to generate runnable entries.
pub fn render_entry(spec: &EntryBindingSpec) -> Result<String, CodegenError> {
    render_entry_with_source(spec, "\"\"", &ProgramAssets::new())
}

/// Render clean Rust bindings for a Seismic entry with an explicit Rust
/// `&'static str` expression for `KernelEntry::SOURCE_MODULE` (e.g.
/// `"super::SOURCE_MODULE_0"` or a string literal).
fn render_entry_with_source(
    spec: &EntryBindingSpec,
    source_module_expr: &str,
    assets: &ProgramAssets,
) -> Result<String, CodegenError> {
    validate_ident(&spec.entry_name)?;

    // Collect deduplicated optional port presence fields (`has_<param>`).
    let optional_ports: Vec<&ArgParam> = spec.params.iter().filter(|p| p.optional).collect();
    let presence_names: HashSet<String> =
        optional_ports.iter().map(|p| p.presence_field()).collect();
    let opt_presence_alias_names: HashSet<String> = optional_ports
        .iter()
        .map(|p| format!("has_opt_{}", p.name.replace('.', "_")))
        .collect();

    // A port has one presence flag. A staged constant cannot declare another.
    let mut spec_fields_seen = HashSet::new();
    for c in &spec.const_params {
        validate_ident(&c.field_name)?;
        if presence_names.contains(&c.field_name)
            || opt_presence_alias_names.contains(&c.field_name)
        {
            return Err(CodegenError::DuplicatePresenceFlag {
                entry: spec.entry_name.clone(),
                field: c.field_name.clone(),
            });
        }
        if !spec_fields_seen.insert(c.field_name.clone()) {
            return Err(CodegenError::DuplicateFieldName {
                entry: spec.entry_name.clone(),
                struct_name: "Spec",
                field: c.field_name.clone(),
            });
        }
    }
    for r in &spec.repr_params {
        validate_ident(&r.field_name)?;
        if !spec_fields_seen.insert(r.field_name.clone()) {
            return Err(CodegenError::DuplicateFieldName {
                entry: spec.entry_name.clone(),
                struct_name: "Spec",
                field: r.field_name.clone(),
            });
        }
    }
    for opt in &optional_ports {
        let field = opt.presence_field();
        validate_ident(&field)?;
        if !spec_fields_seen.insert(field.clone()) {
            return Err(CodegenError::DuplicateFieldName {
                entry: spec.entry_name.clone(),
                struct_name: "Spec",
                field,
            });
        }
    }
    if !spec_fields_seen.insert("precision".to_owned()) {
        return Err(CodegenError::DuplicateFieldName {
            entry: spec.entry_name.clone(),
            struct_name: "Spec",
            field: "precision".to_owned(),
        });
    }

    let mut arg_fields_seen = HashSet::new();
    for p in &spec.parameter_groups {
        validate_ident(&p.name)?;
        if !arg_fields_seen.insert(p.name.clone()) {
            return Err(CodegenError::DuplicateFieldName {
                entry: spec.entry_name.clone(),
                struct_name: "Args",
                field: p.name.clone(),
            });
        }
    }

    // A canonical leaf is emitted as a Rust field expression, e.g. pair.1.0.
    for param in &spec.params {
        let mut path = param.name.split('.');
        validate_ident(path.next().unwrap())?;
        if path.any(|part| {
            part.parse::<u32>().is_err()
                || part.starts_with('+')
                || (part.len() > 1 && part.starts_with('0'))
        }) {
            return Err(CodegenError::InvalidIdentifier {
                name: param.name.clone(),
            });
        }
    }
    let mut out = String::new();
    let _ = writeln!(out, "pub mod {} {{", spec.entry_name);

    // A staged and a dynamic use of the same declaration share one Rust type.
    let mut emitted_enums: BTreeMap<&str, &[String]> = spec.port_enums.iter()
        .map(|(name, variants)| (name.as_str(), variants.as_slice())).collect();
    for c in &spec.const_params {
        if let ConstTy::Enum { name, variants } = &c.ty {
            emitted_enums
                .entry(name.as_str())
                .or_insert(variants.as_slice());
        }
    }
    for (enum_name, variants) in &emitted_enums {
        validate_ident(enum_name)?;
        let _ = writeln!(
            out,
            "    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]"
        );
        let _ = writeln!(out, "    #[repr(u32)]");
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
        let _ = writeln!(out, "        pub {}: bool,", opt.presence_field());
    }
    let _ = writeln!(out, "        pub precision: seismic::PrecisionContract,");
    let _ = writeln!(out, "    }}\n");

    // Borrow only when the generated arguments actually carry references.
    let needs_lifetime = spec.params.iter().any(|p| param_uses_lifetime(&p.kind));
    let args_ty = if needs_lifetime { "Args<'a>" } else { "Args" };
    let _ = writeln!(out, "    pub struct {args_ty} {{");
    for group in &spec.parameter_groups {
        let ty = render_tree(&group.tree, &|i| {
            let p = &spec.params[i];
            render_arg_ty(&p.kind, p.optional)
        });
        let _ = writeln!(out, "        pub {}: {ty},", group.name);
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

    if matches!(spec.result_tree, ValueTreeShape::Tuple(_)) {
        let return_ty = render_tree(&spec.result_tree, &|i| {
            render_result_ty(&spec.results[i].kind)
        });
        let value = render_tree(&spec.result_tree, &|i| {
            format!("self.{}", spec.results[i].name)
        });
        let _ = writeln!(out, "    impl Results {{");
        let _ = writeln!(
            out,
            "        pub fn into_value(self) -> {return_ty} {{ {value} }}"
        );
        let _ = writeln!(out, "    }}");
    }
    render_result_decoder(&mut out, &spec.results);

    // 5. Caller-provided tensor destinations keep their original leaf ordinals.
    let tensor_results: Vec<_> = spec
        .results
        .iter()
        .enumerate()
        .filter(|(_, r)| {
            matches!(
                r.kind,
                ResultFieldKind::Tensor | ResultFieldKind::CertifiedTensor
            )
        })
        .collect();
    if tensor_results.is_empty() {
        let _ = writeln!(out, "    #[derive(Default)]");
    }
    let _ = writeln!(out, "    pub struct OutputArgs<'a> {{");
    if tensor_results.is_empty() {
        let _ = writeln!(
            out,
            "        pub _marker: core::marker::PhantomData<&'a ()>,"
        );
    } else {
        for (_, r) in &tensor_results {
            let _ = writeln!(out, "        pub {}: &'a mut seismic::Tensor,", r.name);
        }
    }
    let _ = writeln!(out, "    }}\n");

    // 6. Emit `pub struct Entry;` and `unsafe impl seismic::kernel::KernelEntry for Entry`.
    let _ = writeln!(out, "    pub struct Entry;\n");
    // The same checked schema owns both the dispatch signature and the
    // host allocation contract. A consumer can create a ring without
    // re-parsing the source or maintaining a second set of payload fields.
    let mut ring_methods = HashSet::new();
    for param in &spec.params {
        let ArgParamKind::Ring(abi) = &param.kind else { continue };
        let method = format!("{}_abi", param.name.replace('.', "_"));
        if !ring_methods.insert(method.clone()) {
            return Err(CodegenError::DuplicateFieldName {
                entry: spec.entry_name.clone(),
                struct_name: "Entry",
                field: method,
            });
        }
        render_ring_abi(&mut out, &method, abi);
    }
    // A borrowed dispatch cannot consume an owned input or return scalar values.
    if tensor_results.len() == spec.results.len()
        && !spec
            .params
            .iter()
            .any(|p| matches!(p.kind, ArgParamKind::TensorOwned | ArgParamKind::Lease))
    {
        let _ = writeln!(out, "    impl seismic::kernel::DirectEntry for Entry {{}}");
    }
    let _ = writeln!(
        out,
        "    unsafe impl seismic::kernel::KernelEntry for Entry {{"
    );
    let _ = writeln!(out, "        type Spec = Spec;");
    let _ = writeln!(out, "        type Args<'a> = {args_ty};");
    let _ = writeln!(out, "        type Results = Results;");
    let _ = writeln!(out, "        type OutputArgs<'a> = OutputArgs<'a>;");
    let _ = writeln!(
        out,
        "        const NAME: &'static str = \"{}\";",
        spec.entry_name
    );
    let _ = writeln!(
        out,
        "        const ENTRY_NAME: &'static str = \"{}\";",
        spec.entry_name
    );
    let _ = writeln!(
        out,
        "        const SOURCE_MODULE: &'static str = {source_module_expr};\n"
    );

    let mut shaders = assets
        .iter()
        .filter(|((entry, _), _)| entry == &spec.entry_name)
        .peekable();
    if shaders.peek().is_some() {
        let _ = writeln!(
            out,
            "        const NATIVE_SOURCES: &'static [(seismic::BackendName, &'static str)] = &["
        );
        for ((_, backend), shader) in shaders {
            let _ = writeln!(
                out,
                "            (seismic::BackendName::{backend:?}, {shader:?}),"
            );
        }
        let _ = writeln!(out, "        ];");
    }

    // `encode_spec`
    let _ = writeln!(
        out,
        "        fn encode_spec(spec: &Self::Spec) -> seismic::kernel::StagedBindings {{"
    );
    let _ = writeln!(
        out,
        "            let mut bindings = seismic::kernel::StagedBindings::default();"
    );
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
            "            bindings.optional_ports.insert(\"{}\".to_owned(), spec.{});",
            opt.name,
            opt.presence_field()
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
        "        fn validate_optional_ports(spec: &Self::Spec, args: &Self::Args<'_>) -> Result<(), seismic::kernel::OptionalPortMismatch> {{"
    );
    if optional_ports.is_empty() {
        let _ = writeln!(out, "            let _ = (spec, args);");
    } else {
        for opt in &optional_ports {
            let _ = writeln!(
                out,
                "            if args.{0}.is_some() != spec.{1} {{",
                opt.name,
                opt.presence_field()
            );
            let _ = writeln!(
                out,
                "                return Err(seismic::kernel::OptionalPortMismatch {{ port: \"{0}\", spec_present: spec.{1}, arg_present: args.{0}.is_some() }});",
                opt.name, opt.presence_field()
            );
            let _ = writeln!(out, "            }}");
        }
    }
    let _ = writeln!(out, "            Ok(())");
    let _ = writeln!(out, "        }}\n");

    // `bind_args`
    let _ = writeln!(
        out,
        "        fn bind_args<'a>(args: &'a Self::Args<'_>, outputs: Option<&'a Self::OutputArgs<'_>>) -> seismic::kernel::DispatchEncoder<'a> {{"
    );
    let _ = writeln!(
        out,
        "            let mut encoded = seismic::kernel::DispatchEncoder::with_capacity({}, {});",
        spec.params.len(),
        tensor_results.len()
    );
    if spec.params.is_empty() {
        let _ = writeln!(out, "            let _ = args;");
    }
    for p in &spec.params {
        let stmt = render_bind_arg_stmt(p);
        let _ = writeln!(out, "            {stmt}");
    }
    if tensor_results.is_empty() {
        let _ = writeln!(out, "            let _ = outputs;");
    } else {
        let _ = writeln!(out, "            if let Some(outputs) = outputs {{");
        for (ordinal, r) in &tensor_results {
            let _ = writeln!(
                out,
                "                encoded.push_output({:?}, &*outputs.{});",
                result_port_name(*ordinal),
                r.name
            );
        }
        let _ = writeln!(out, "            }}");
    }
    let _ = writeln!(out, "            encoded");
    let _ = writeln!(out, "        }}");
    let _ = writeln!(out, "    }}");
    let _ = writeln!(out, "}}");

    Ok(out)
}

/// A lease is produced by a protocol transition. A certified tensor needs the
/// producer's sealed proof. Neither can be decoded from raw output storage.
fn render_result_decoder(out: &mut String, results: &[ResultField]) {
    let mut fields = String::new();
    for result in results {
        let read = match result.kind {
            ResultFieldKind::Tensor => "decoder.tensor()".to_owned(),
            ResultFieldKind::Scalar(dt) => format!("decoder.scalar_{}()?", dt.name()),
            ResultFieldKind::Index => "u64::from(decoder.scalar_u32()?)".to_owned(),
            ResultFieldKind::OptIndex => "decoder.opt_index()?".to_owned(),
            ResultFieldKind::Range => "decoder.range()?".to_owned(),
            ResultFieldKind::Lease { .. } | ResultFieldKind::CertifiedTensor => return,
        };
        let _ = writeln!(fields, "                {}: {read},", result.name);
    }
    let decoder = if results.is_empty() { "_" } else { "decoder" };
    let _ = writeln!(
        out,
        "    impl seismic::kernel::DecodeResults for Results {{"
    );
    let _ = writeln!(out, "        fn decode({decoder}: &mut seismic::kernel::ResultDecoder) -> Result<Self, seismic::kernel::DispatchError> {{");
    let _ = writeln!(out, "            Ok(Self {{");
    out.push_str(&fields);
    let _ = writeln!(out, "            }})");
    let _ = writeln!(out, "        }}");
    let _ = writeln!(out, "    }}");
}

fn render_ring_abi(out: &mut String, method: &str, abi: &ChannelAbi) {
    let ChannelAbi {
        version, header_stride_bytes, origin_align_bytes, streaming_items, payload_planes,
    } = abi;
    let _ = writeln!(out, "    impl Entry {{");
    let _ = writeln!(out, "        pub fn {method}() -> seismic::kernel::ChannelAbi {{");
    let _ = writeln!(out, "            seismic::kernel::ChannelAbi {{");
    let _ = writeln!(out, "                version: {version},");
    let _ = writeln!(out, "                header_stride_bytes: {header_stride_bytes},");
    let _ = writeln!(out, "                origin_align_bytes: {origin_align_bytes},");
    let _ = writeln!(out, "                streaming_items: {streaming_items},");
    let _ = writeln!(out, "                payload_planes: vec![");
    for ChannelPlaneAbi { name, record_align_bytes, host_written } in payload_planes {
        let _ = writeln!(out, "                    seismic::kernel::ChannelPlaneAbi {{ name: {name:?}.into(), record_align_bytes: {record_align_bytes}, host_written: {host_written} }},");
    }
    let _ = writeln!(out, "                ],");
    let _ = writeln!(out, "            }}");
    let _ = writeln!(out, "        }}");
    let _ = writeln!(out, "    }}");
}

fn render_const_ty(ty: &ConstTy) -> String {
    match ty {
        ConstTy::Bool => "bool".to_owned(),
        ConstTy::U32 => "u32".to_owned(),
        ConstTy::U64 => "u64".to_owned(),
        ConstTy::I32 => "i32".to_owned(),
        ConstTy::F32Bits => "seismic::kernel::F32Bits".to_owned(),
        ConstTy::Enum { name, .. } => name.clone(),
    }
}

fn render_const_value_expr(ty: &ConstTy, expr: &str) -> String {
    match ty {
        ConstTy::Bool => format!("seismic::kernel::ConstValue::Bool({expr})"),
        ConstTy::U32 => format!("seismic::kernel::ConstValue::U32({expr})"),
        ConstTy::U64 => format!("seismic::kernel::ConstValue::U64({expr})"),
        ConstTy::I32 => format!("seismic::kernel::ConstValue::I32({expr})"),
        ConstTy::F32Bits => format!("seismic::kernel::ConstValue::F32Bits({expr}.0)"),
        ConstTy::Enum { name, .. } => format!(
            "seismic::kernel::ConstValue::EnumVariant {{ enum_name: \"{name}\".to_owned(), ordinal: {expr} as u32 }}"
        ),
    }
}

fn param_uses_lifetime(kind: &ArgParamKind) -> bool {
    matches!(
        kind,
        ArgParamKind::TensorShared
            | ArgParamKind::TensorMutable
            | ArgParamKind::CertifiedTensor
            | ArgParamKind::Ring(_)
    )
}

fn render_arg_ty(kind: &ArgParamKind, optional: bool) -> String {
    let base = match kind {
        ArgParamKind::TensorShared => "&'a seismic::Tensor".to_owned(),
        ArgParamKind::TensorMutable => "&'a mut seismic::Tensor".to_owned(),
        ArgParamKind::TensorOwned => "seismic::Tensor".to_owned(),
        ArgParamKind::CertifiedTensor => "seismic::kernel::CertifiedTensor<'a>".to_owned(),
        ArgParamKind::Scalar(dt) => render_dtype(*dt).to_owned(),
        ArgParamKind::RefinedScalar(RefinedScalarKind::Index)
        | ArgParamKind::RefinedScalar(RefinedScalarKind::NicheEnum) => "u64".to_owned(),
        ArgParamKind::RefinedScalar(RefinedScalarKind::Range) => "(u64, u64)".to_owned(),
        ArgParamKind::RefinedScalar(RefinedScalarKind::OptIndex) => "Option<u64>".to_owned(),
        ArgParamKind::Ring(_) => "&'a seismic::kernel::RingHandle".to_owned(),
        ArgParamKind::Lease => "seismic::kernel::LeaseHandle".to_owned(),
    };
    if optional {
        format!("Option<{base}>")
    } else {
        base
    }
}

fn render_result_ty(kind: &ResultFieldKind) -> String {
    match kind {
        ResultFieldKind::Tensor => "seismic::Tensor".to_owned(),
        ResultFieldKind::CertifiedTensor => {
            "(seismic::Tensor, seismic::kernel::BufferCert)".to_owned()
        }
        ResultFieldKind::Scalar(dt) => render_dtype(*dt).to_owned(),
        ResultFieldKind::Range => "(u64, u64)".to_owned(),
        ResultFieldKind::Index => "u64".to_owned(),
        ResultFieldKind::OptIndex => "Option<u64>".to_owned(),
        ResultFieldKind::Lease { optional: true } => {
            "Option<seismic::kernel::LeaseHandle>".to_owned()
        }
        ResultFieldKind::Lease { optional: false } => "seismic::kernel::LeaseHandle".to_owned(),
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

fn render_bind_arg_stmt(p: &ArgParam) -> String {
    let name = &p.name;
    match (&p.kind, p.optional) {
        (ArgParamKind::TensorShared, false) => {
            format!("encoded.push_tensor(\"{name}\", args.{name}, false);")
        }
        (ArgParamKind::TensorShared, true) => {
            format!("encoded.push_opt_tensor(\"{name}\", args.{name}, false);")
        }
        (ArgParamKind::TensorMutable, false) => {
            format!("encoded.push_tensor(\"{name}\", &*args.{name}, true);")
        }
        (ArgParamKind::TensorMutable, true) => {
            format!("encoded.push_opt_tensor(\"{name}\", args.{name}.as_deref(), true);")
        }
        (ArgParamKind::TensorOwned, false) => {
            format!("encoded.push_tensor(\"{name}\", &args.{name}, true);")
        }
        (ArgParamKind::TensorOwned, true) => {
            format!("encoded.push_opt_tensor(\"{name}\", args.{name}.as_ref(), true);")
        }
        (ArgParamKind::CertifiedTensor, false) => {
            format!("encoded.push_certified_tensor(\"{name}\", &args.{name});")
        }
        (ArgParamKind::CertifiedTensor, true) => {
            format!("encoded.push_opt_certified_tensor(\"{name}\", args.{name}.as_ref());")
        }
        (ArgParamKind::Scalar(dt), false) => {
            let method = match dt {
                DType::F32 => "push_scalar_f32",
                DType::F16 | DType::BF16 => "push_scalar_u16",
                DType::I32 => "push_scalar_i32",
                DType::U32 => "push_scalar_u32",
                DType::U64 => "push_scalar_u64",
                DType::Bool => "push_scalar_bool",
            };
            format!("encoded.{method}(\"{name}\", args.{name});")
        }
        (ArgParamKind::Scalar(dt), true) => {
            let method = match dt {
                DType::F32 => "push_opt_scalar_f32",
                DType::F16 | DType::BF16 => "push_opt_scalar_u16",
                DType::I32 => "push_opt_scalar_i32",
                DType::U32 => "push_opt_scalar_u32",
                DType::U64 => "push_opt_scalar_u64",
                DType::Bool => "push_opt_scalar_bool",
            };
            format!("encoded.{method}(\"{name}\", args.{name});")
        }
        (
            ArgParamKind::RefinedScalar(RefinedScalarKind::Index | RefinedScalarKind::NicheEnum),
            false,
        ) => format!("encoded.push_scalar_u64(\"{name}\", args.{name});"),
        (
            ArgParamKind::RefinedScalar(RefinedScalarKind::Index | RefinedScalarKind::NicheEnum),
            true,
        ) => format!("encoded.push_opt_scalar_u64(\"{name}\", args.{name});"),
        (ArgParamKind::RefinedScalar(RefinedScalarKind::Range), false) => {
            format!("encoded.push_scalar_range(\"{name}\", args.{name});")
        }
        (ArgParamKind::RefinedScalar(RefinedScalarKind::Range), true) => {
            format!("encoded.push_opt_scalar_range(\"{name}\", args.{name});")
        }
        (ArgParamKind::RefinedScalar(RefinedScalarKind::OptIndex), false) => {
            format!("encoded.push_scalar_opt_index(\"{name}\", args.{name});")
        }
        (ArgParamKind::RefinedScalar(RefinedScalarKind::OptIndex), true) => {
            format!("encoded.push_opt_scalar_opt_index(\"{name}\", args.{name});")
        }
        (ArgParamKind::Ring(_), false) => {
            format!("encoded.push_ring(\"{name}\", args.{name});")
        }
        (ArgParamKind::Ring(_), true) => {
            format!("encoded.push_opt_ring(\"{name}\", args.{name});")
        }
        (ArgParamKind::Lease, false) => {
            format!("encoded.push_lease(\"{name}\", &args.{name});")
        }
        (ArgParamKind::Lease, true) => {
            format!("encoded.push_opt_lease(\"{name}\", args.{name}.as_ref());")
        }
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

fn validate_ident(name: &str) -> Result<(), CodegenError> {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return Err(CodegenError::InvalidIdentifier {
            name: name.to_owned(),
        });
    };
    if !(first.is_ascii_alphabetic() || first == '_')
        || !chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
        || is_rust_keyword(name)
    {
        return Err(CodegenError::InvalidIdentifier {
            name: name.to_owned(),
        });
    }
    Ok(())
}

/// Errors returned by [`BindingBuild::run`].
#[derive(Debug)]
pub enum BindingBuildError {
    Io(std::io::Error),
    Environment(String),
    Source(source::LoadError),
    DuplicateEntry { name: String },
    ConflictingConstant { name: String },
    Codegen(CodegenError),
    EmptySources,
}

impl fmt::Display for BindingBuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "seismic build I/O error: {e}"),
            Self::Environment(msg) => write!(f, "seismic build environment error: {msg}"),
            Self::Source(e) => e.fmt(f),
            Self::DuplicateEntry { name } => {
                write!(f, "duplicate seismic entry `{name}` across source files")
            }
            Self::ConflictingConstant { name } => {
                write!(f, "conflicting values for exported constant `{name}`")
            }
            Self::Codegen(e) => write!(f, "seismic codegen error: {e}"),
            Self::EmptySources => write!(f, "seismic build found no `.seismic` source files"),
        }
    }
}

impl std::error::Error for BindingBuildError {}

impl From<std::io::Error> for BindingBuildError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<CodegenError> for BindingBuildError {
    fn from(e: CodegenError) -> Self {
        Self::Codegen(e)
    }
}

pub use seismic_lang::source::SourceModule;

fn render_modules(modules: &[SourceModule]) -> Result<String, BindingBuildError> {
    let mut entry_names: BTreeMap<&str, (usize, &CheckedKernelEntry)> = BTreeMap::new();
    let mut consts: BTreeMap<&str, u64> = BTreeMap::new();
    for (mod_idx, module) in modules.iter().enumerate() {
        for (name, value) in module.checked.consts() {
            if let Some(val) = value.natural() {
                validate_ident(name)?;
                if *consts.entry(name.as_str()).or_insert(val) != val {
                    return Err(BindingBuildError::ConflictingConstant { name: name.clone() });
                }
            }
        }
        for (name, entry) in module.checked.entries() {
            if entry_names
                .insert(name.as_str(), (mod_idx, entry))
                .is_some()
            {
                return Err(BindingBuildError::DuplicateEntry { name: name.clone() });
            }
        }
    }

    let mut out = String::new();
    let _ = writeln!(
        out,
        "// Generated by seismic-build::bindings — do not edit."
    );
    let _ = writeln!(out, "pub const ENTRY_NAMES: &[&str] = &[");
    for name in entry_names.keys() {
        let _ = writeln!(out, "    \"{name}\",");
    }
    let _ = writeln!(out, "];\n");

    for (mod_idx, module) in modules.iter().enumerate() {
        let _ = writeln!(
            out,
            "pub const SOURCE_MODULE_{mod_idx}: &str = {:?};",
            module.checked.source()
        );
    }
    let _ = writeln!(out, "pub const SOURCE_MODULES: &[(&str, &str)] = &[");
    for (mod_idx, module) in modules.iter().enumerate() {
        let _ = writeln!(out, "    ({:?}, SOURCE_MODULE_{mod_idx}),", module.name);
    }
    let _ = writeln!(out, "];\n");

    let _ = writeln!(out, "pub mod constants {{");
    for (name, val) in &consts {
        let _ = writeln!(out, "    pub const {name}: u64 = {val};");
    }
    let _ = writeln!(out, "}}\n");

    for (name, (mod_idx, entry)) in &entry_names {
        let spec = EntryBindingSpec::from_checked_entry(*name, entry);
        let source_expr = format!("super::SOURCE_MODULE_{mod_idx}");
        let entry_code = render_entry_with_source(&spec, &source_expr, &modules[*mod_idx].assets)?;
        out.push_str(&entry_code);
        out.push('\n');
    }

    Ok(out)
}

/// Outputs produced by [`BindingBuild::run`].
#[derive(Clone, Debug)]
pub struct BindingBuildArtifacts {
    pub rust_source_path: PathBuf,
    pub identity: String,
    pub entry_count: usize,
    pub source_files: Vec<PathBuf>,
}

/// Build-script driver for Seismic `.seismic` source directories.
///
/// Parses and checks each `.seismic` file as a closed module,
/// emits `<OUT_DIR>/<module_name>.rs`, and prints `cargo:rerun-if-changed`
/// directives for every source file and directory.
pub struct BindingBuild {
    module_name: String,
    sources: Vec<PathBuf>,
    native_library: &'static [(&'static str, &'static str)],
    out_dir: Option<PathBuf>,
}

impl BindingBuild {
    pub fn new(module_name: impl Into<String>) -> Self {
        Self {
            module_name: module_name.into(),
            sources: Vec::new(),
            native_library: &[],
            out_dir: None,
        }
    }

    /// Add a `.seismic` file or directory of `.seismic` files.
    pub fn source(mut self, path: impl Into<PathBuf>) -> Self {
        self.sources.push(path.into());
        self
    }

    /// Resolve explicit `<seismic/…>` includes in authored native kernels.
    pub fn native_library(mut self, library: &'static [(&'static str, &'static str)]) -> Self {
        self.native_library = library;
        self
    }

    /// Override `OUT_DIR` (primarily for unit tests).
    pub fn out_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.out_dir = Some(path.into());
        self
    }

    /// Parse, typecheck, and emit `<OUT_DIR>/<module_name>.rs`.
    pub fn run(self) -> Result<BindingBuildArtifacts, BindingBuildError> {
        let out_dir =
            match self.out_dir {
                Some(dir) => dir,
                None => PathBuf::from(std::env::var_os("OUT_DIR").ok_or_else(|| {
                    BindingBuildError::Environment("OUT_DIR is not set".to_owned())
                })?),
            };

        for src in &self.sources {
            println!("cargo:rerun-if-changed={}", src.display());
        }
        let modules = checked_modules(&self.sources, self.native_library, |path| {
            println!("cargo:rerun-if-changed={}", path.display());
        })?;
        let entry_count = modules.iter().map(|m| m.checked.entries().len()).sum();
        let mut rust_code = render_modules(&modules)?;

        // Hash the complete emitted interface, including every source and
        // expanded shader, before appending its own identity.
        let mut hasher = Sha256::new();
        hasher.update(b"seismic-bindings:\0");
        hasher.update(seismic_lang::bundle::COMPILER_SEMANTIC_VERSION.as_bytes());
        hasher.update([0]);
        hasher.update(seismic_lang::registry::REGISTRY_REVISION.as_bytes());
        hasher.update([0]);
        hasher.update(rust_code.as_bytes());
        let identity = format!("{:x}", hasher.finalize());
        let _ = writeln!(rust_code, "pub const IDENTITY: &str = {identity:?};");

        let rust_source_path = out_dir.join(format!("{}.rs", self.module_name));
        if std::fs::read_to_string(&rust_source_path).ok().as_deref() != Some(rust_code.as_str()) {
            std::fs::write(&rust_source_path, rust_code)?;
        }

        Ok(BindingBuildArtifacts {
            rust_source_path,
            identity,
            entry_count,
            source_files: modules.into_iter().map(|module| module.path).collect(),
        })
    }
}

/// Read and check each file as a closed module. The CLI and build scripts
/// resolve the same native declarations, including transitive dependencies.
pub fn checked_modules(
    sources: &[PathBuf],
    native_library: &[(&'static str, &'static str)],
    on_file: impl FnMut(&Path),
) -> Result<Vec<SourceModule>, BindingBuildError> {
    let modules = source::checked_modules(sources, native_library, on_file).map_err(|error| {
        match error {
            source::LoadError::Io(error) => BindingBuildError::Io(error),
            other => BindingBuildError::Source(other),
        }
    })?;
    if modules.is_empty() {
        return Err(BindingBuildError::EmptySources);
    }
    Ok(modules)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_lang::program::types::{F32Bits, StagedBindings};
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    fn dense_expand_spec() -> EntryBindingSpec {
        let params = vec![
            ArgParam {
                name: "x".to_owned(),
                kind: ArgParamKind::TensorShared,
                optional: false,
            },
            ArgParam {
                name: "gate_w".to_owned(),
                kind: ArgParamKind::TensorShared,
                optional: false,
            },
            ArgParam {
                name: "up_w".to_owned(),
                kind: ArgParamKind::TensorShared,
                optional: false,
            },
            ArgParam {
                name: "bias".to_owned(),
                kind: ArgParamKind::TensorShared,
                optional: true,
            },
            ArgParam {
                name: "out".to_owned(),
                kind: ArgParamKind::TensorMutable,
                optional: false,
            },
        ];
        EntryBindingSpec {
            port_enums: BTreeMap::new(),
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
            parameter_groups: params
                .iter()
                .enumerate()
                .map(|(i, p)| ParameterGroup {
                    name: p.name.clone(),
                    tree: ValueTreeShape::Leaf(i),
                })
                .collect(),
            params,
            result_tree: ValueTreeShape::Unit,
            results: vec![],
        }
    }

    fn routed_round_spec() -> EntryBindingSpec {
        let params = vec![
            ArgParam {
                name: "x".to_owned(),
                kind: ArgParamKind::TensorShared,
                optional: false,
            },
            ArgParam {
                name: "w".to_owned(),
                kind: ArgParamKind::TensorShared,
                optional: false,
            },
            ArgParam {
                name: "bias".to_owned(),
                kind: ArgParamKind::TensorShared,
                optional: true,
            },
            ArgParam {
                name: "routes".to_owned(),
                kind: ArgParamKind::CertifiedTensor,
                optional: false,
            },
            ArgParam {
                name: "ring".to_owned(),
                kind: ArgParamKind::Ring(ChannelAbi {
                    version: seismic_lang::program::channel::CHANNEL_ABI_VERSION,
                    header_stride_bytes: 128,
                    origin_align_bytes: 256,
                    streaming_items: false,
                    payload_planes: vec![ChannelPlaneAbi {
                        name: "counts".into(),
                        record_align_bytes: 128,
                        host_written: false,
                    }],
                }),
                optional: false,
            },
            ArgParam {
                name: "ticket".to_owned(),
                kind: ArgParamKind::Lease,
                optional: true,
            },
            ArgParam {
                name: "out".to_owned(),
                kind: ArgParamKind::TensorMutable,
                optional: false,
            },
        ];
        EntryBindingSpec {
            port_enums: BTreeMap::new(),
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
            parameter_groups: params
                .iter()
                .enumerate()
                .map(|(i, p)| ParameterGroup {
                    name: p.name.clone(),
                    tree: ValueTreeShape::Leaf(i),
                })
                .collect(),
            params,
            result_tree: ValueTreeShape::Leaf(0),
            results: vec![ResultField {
                name: "value".to_owned(),
                kind: ResultFieldKind::Lease { optional: false },
            }],
        }
    }

    #[test]
    fn emits_valid_dense_expand_with_canonical_f32_bits_and_dedup_presence() {
        let code = render_entry(&dense_expand_spec()).expect("dense_expand renders cleanly");

        // Total Eq + Hash on Spec with canonical F32Bits (never raw f32).
        assert!(code.contains("pub mod dense_expand {"));
        assert!(code.contains("impl seismic::kernel::DirectEntry for Entry {}"));
        assert!(code.contains("#[derive(Clone, Debug, PartialEq, Eq, Hash)]"));
        assert!(code.contains("pub enum Activation {"));
        assert!(code.contains("pub act: Activation,"));
        assert!(code.contains("pub glu_limit: Option<seismic::kernel::F32Bits>,"));
        assert!(!code.contains("Option<f32>"));

        // Single deduplicated `has_bias: bool` (zero `has_opt_bias`).
        assert_eq!(code.matches("pub has_bias: bool,").count(), 1);
        assert!(!code.contains("has_opt_bias"));

        // Single precision authority & KernelEntry impl without duplicated bind_obligations.
        assert!(code.contains("pub precision: seismic::PrecisionContract,"));
        assert!(code.contains("unsafe impl seismic::kernel::KernelEntry for Entry {"));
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
        assert_ne!(
            hash_of(F32Bits::from_f32(7.0)),
            hash_of(F32Bits::from_f32(8.0))
        );
    }

    #[test]
    fn emits_valid_routed_round_with_certified_tensor_ring_and_optional_lease() {
        let code = render_entry(&routed_round_spec()).expect("routed_round renders cleanly");

        assert!(code.contains("pub mod routed_round {"));
        assert!(code.contains("pub top_k: u32,"));
        assert!(code.contains("pub glu_limit: Option<seismic::kernel::F32Bits>,"));
        assert!(code.contains("pub w: seismic::Element,"));
        assert!(code.contains("pub a: seismic::Element,"));
        assert_eq!(code.matches("pub has_bias: bool,").count(), 1);
        assert_eq!(code.matches("pub has_ticket: bool,").count(), 1);
        assert!(!code.contains("has_opt_bias"));
        assert!(!code.contains("has_opt_ticket"));

        // Args<'a> uses CertifiedTensor, RingHandle, Option<LeaseHandle>, Option<&Tensor>.
        assert!(code.contains("pub bias: Option<&'a seismic::Tensor>,"));
        assert!(code.contains("pub routes: seismic::kernel::CertifiedTensor<'a>,"));
        assert!(code.contains("pub ring: &'a seismic::kernel::RingHandle,"));
        assert!(code.contains("pub fn ring_abi() -> seismic::kernel::ChannelAbi"));
        assert!(code.contains("header_stride_bytes: 128,"));
        assert!(code.contains("origin_align_bytes: 256,"));
        assert!(code.contains("streaming_items: false,"));
        assert!(code.contains(r#"name: "counts".into(), record_align_bytes: 128, host_written: false"#));
        assert!(code.contains("pub ticket: Option<seismic::kernel::LeaseHandle>,"));
        assert!(code.contains("pub out: &'a mut seismic::Tensor,"));
        assert!(code.contains("pub value: seismic::kernel::LeaseHandle,"));
        assert!(!code.contains("impl seismic::kernel::DecodeResults"));
        assert!(!code.contains("impl seismic::kernel::DirectEntry"));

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
            render_entry(&bad),
            Err(CodegenError::DuplicatePresenceFlag {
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
            render_entry(&bad_opt),
            Err(CodegenError::DuplicatePresenceFlag {
                entry: "dense_expand".to_owned(),
                field: "has_opt_bias".to_owned(),
            })
        );
    }

    #[test]
    fn enum_port_tags_agree_with_lowering_and_host_bindings() {
        use seismic_lang::program::{check_module, parse_module};
        use seismic_lang::program::types::NicheOffset;
        let src = r#"
enum Phase { None, Active, Complete }
fn update<dim N>(states: &[N] Phase, out: &mut [N] Phase) {
    par for i in 0..N { out[i] = states[i]; }
}
"#;
        let checked = check_module(src, &parse_module(src).unwrap()).unwrap();
        let entry = &checked.entries()["update"];
        let code = render_entry(&EntryBindingSpec::from_checked_entry("update", entry)).unwrap();
        assert_eq!(code.matches("pub enum Phase {").count(), 1);
        for param in entry.parameters() {
            let ParameterKind::View(view) = &param.kind else { panic!() };
            let ViewElem::Refined(RefinedIndexTy::NicheEnum(en)) = &view.elem else { panic!() };
            assert_eq!(en.storage, DType::U32);
            for (ordinal, variant) in en.variants.iter().enumerate() {
                let tag = checked.enums()["Phase"].unit_code(ordinal).unwrap();
                assert_eq!(tag as usize, ordinal);
                assert_eq!(variant.base_code, NicheOffset::Const(u64::from(tag)));
                assert!(code.contains(&format!("{} = {tag},", variant.name)));
            }
        }
    }

    #[test]
    fn tuple_bindings_preserve_groups_owned_access_and_result_ordinals() {
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::program::{check_module, monomorphize_entry, parse_module};

        let src = r#"
fn regroup<dim M>(pair: (f32, (u32, i32)), x: [M] f32) -> (f32, ([M] f32, (u32, i32))) {
    let (scale, indices) = pair;
    (scale, (x, indices))
}
"#;
        let ast = parse_module(src).expect("parse nested tuples");
        let checked = check_module(src, &ast).expect("check nested tuples");
        let spec = EntryBindingSpec::from_checked_entry("regroup", &checked.entries()["regroup"]);
        let mono = monomorphize_entry(
            &checked,
            "regroup",
            StagedBindings::default(),
            PrecisionContract::Exact,
        )
        .expect("monomorphize nested tuples");
        assert_eq!(
            spec,
            EntryBindingSpec::from_schema("regroup", &mono.entry.schema)
        );

        let code = render_entry(&spec).expect("render nested tuples");
        assert!(code.contains("pub struct Args {"));
        assert!(!code.contains("impl seismic::kernel::DirectEntry"));
        assert!(code.contains("pub pair: (f32, (u32, i32)),"));
        assert!(code.contains("pub x: seismic::Tensor,"));
        assert!(code.contains(r#"encoded.push_scalar_u32("pair.1.0", args.pair.1.0);"#));
        assert!(code.contains(r#"encoded.push_tensor("x", &args.x, true);"#));
        assert!(code.contains(r#"encoded.push_output("$result1", &*outputs.r1_0);"#));
        assert!(code.contains("pub fn into_value(self) -> (f32, (seismic::Tensor, (u32, i32)))"));
        assert!(code.contains("(self.r0, (self.r1_0, (self.r1_1_0, self.r1_1_1)))"));
        assert!(code.contains("r1_0: decoder.tensor(),"));
        assert!(code.contains("r1_1_1: decoder.scalar_i32()?,"));
    }

    #[test]
    fn tuple_bindings_keep_optional_leaves_distinct_from_niche_values() {
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::program::{check_module, monomorphize_entry, parse_module};

        let src = r#"
fn choose<dim M, const LIMIT: Option<f32>>(
    pair: (Option<&[M] f32>, Option<Index<M>>),
    i: Option<Index<M>>,
) -> Option<Index<M>> {
    i
}
"#;
        let ast = parse_module(src).expect("parse optional tuple leaves");
        let checked = check_module(src, &ast).expect("check optional tuple leaves");
        let spec = EntryBindingSpec::from_checked_entry("choose", &checked.entries()["choose"]);
        let mut bindings = StagedBindings::default();
        bindings.optional_ports.insert("pair.0".into(), false);
        let mono = monomorphize_entry(&checked, "choose", bindings, PrecisionContract::Exact)
            .expect("specialize with one absent port");
        assert_eq!(
            spec,
            EntryBindingSpec::from_schema("choose", &mono.entry.schema)
        );
        let code = render_entry(&spec).expect("render optional tuple leaves");
        assert!(code.contains("pub pair: (Option<&'a seismic::Tensor>, Option<u64>),"));
        assert!(code.contains("pub limit: Option<seismic::kernel::F32Bits>,"));
        assert!(code.contains("if args.pair.0.is_some() != spec.has_pair_0"));
        assert!(!code.contains("has_pair_1"));
        assert!(code.contains(r#"encoded.push_scalar_opt_index("pair.1", args.pair.1);"#));
        assert!(code.contains("value: decoder.opt_index()?,"));
    }

    #[test]
    fn from_schema_preserves_range_result_and_mutable_refined_views() {
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::program::{check_module, monomorphize_entry, parse_module};

        let src = r#"
fn range_and_mut_idx<dim M, dim N>(
    in_idx: &[M] Index<N>,
    out_idx: &mut [M] Index<N>,
    window: Range<N>,
) -> Range<N> {
    par for i in 0..M {
        out_idx[i] = in_idx[i];
    }
    window
}
"#;
        let ast = parse_module(src).expect("parse source");
        let checked = check_module(src, &ast).expect("check source");
        let mono = monomorphize_entry(
            &checked,
            "range_and_mut_idx",
            StagedBindings::default(),
            PrecisionContract::Exact,
        )
        .expect("monomorphize");

        assert_eq!(mono.entry.schema.results[0].path, [0]);
        let spec = EntryBindingSpec::from_schema("range_and_mut_idx", &mono.entry.schema);
        assert_eq!(spec.params[0].kind, ArgParamKind::CertifiedTensor);
        assert_eq!(spec.params[1].kind, ArgParamKind::TensorMutable);
        assert_eq!(spec.results[0].kind, ResultFieldKind::Range);

        let code = render_entry(&spec).expect("renders cleanly");
        assert!(code.contains("pub in_idx: seismic::kernel::CertifiedTensor<'a>,"));
        assert!(code.contains("pub out_idx: &'a mut seismic::Tensor,"));
        assert!(code.contains("pub value: (u64, u64),"));
        assert!(code.contains("value: decoder.range()?,"));
        assert!(!code.contains("impl seismic::kernel::DirectEntry"));
        // Empty OutputArgs<'a> MUST be constructible (public _marker + Default).
        assert!(code.contains("#[derive(Default)]\n    pub struct OutputArgs<'a> {\n        pub _marker: core::marker::PhantomData<&'a ()>,"));
    }

    #[test]
    fn specialization_narrows_obligations_without_changing_public_arguments() {
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::program::{
            check_module, monomorphize_entry, parse_module, BindObligation,
        };

        let src = r#"
fn opt_obligations<dim M, dim N>(
    opt_a: Option<&[M] Range<N>>,
    opt_b: Option<&[M] Range<N>>,
    block_rows: u32,
    out: &mut [M] f32,
) where selection_capacity(opt_a, opt_b, block_rows, N * 32) {
    par for i in 0..M { out[i] = 0.0f32; }
}
"#;
        let ast = parse_module(src).expect("parse source");
        let checked = check_module(src, &ast).expect("check source");
        let mut bindings = StagedBindings::default();
        bindings.optional_ports.insert("opt_a".into(), true);
        bindings.optional_ports.insert("opt_b".into(), false);
        let mono = monomorphize_entry(
            &checked,
            "opt_obligations",
            bindings,
            PrecisionContract::Exact,
        )
        .expect("monomorphize optional ports");

        let schema = &mono.entry.schema;
        let present = schema.parameters[0].id;
        let absent = schema.parameters[1].id;
        assert!(schema.bind_obligations.iter().any(|ob| matches!(
            ob, BindObligation::RangeBounds { param, .. } if *param == present
        )));
        assert!(!schema.bind_obligations.iter().any(|ob| matches!(
            ob, BindObligation::RangeBounds { param, .. } if *param == absent
        )));
        assert!(schema.bind_obligations.iter().any(|ob| matches!(
            ob, BindObligation::SelectionCapacity { span_params, .. } if span_params == &[present]
        )));
        let spec = EntryBindingSpec::from_schema("opt_obligations", schema);
        let code = render_entry(&spec).expect("render both optional arguments");
        for name in ["opt_a", "opt_b"] {
            assert!(code.contains(&format!("pub has_{name}: bool,")));
            assert!(code.contains(&format!("if args.{name}.is_some() != spec.has_{name}")));
        }
    }

    #[test]
    fn validate_ident_rejects_rust_keywords() {
        for kw in [
            "type", "match", "fn", "self", "Self", "crate", "async", "gen", "_",
        ] {
            let mut spec = dense_expand_spec();
            spec.entry_name = kw.to_owned();
            assert_eq!(
                render_entry(&spec),
                Err(CodegenError::InvalidIdentifier {
                    name: kw.to_owned()
                })
            );
        }
    }

    #[test]
    fn typed_bindings_embed_native_dependencies_and_track_their_content() {
        use std::fs;

        let tmp = std::env::temp_dir().join(format!("seismic_build_assets_{}", std::process::id()));
        let source = r#"
fn copy_buf<dim N>(x: &[N] f32, out: &mut [N] f32) {
    par for i in 0..N { out[i] = x[i]; }
}
native copy_buf for metal from "copy.metal" {
    launch copy_kernel {
        threadgroups(ceil_div(N, 32), 1, 1);
        threads_per_threadgroup(32, 1, 1);
    }
}
"#;
        let build = |directory: &str, input: &str, shader: &str, header: &str| {
            let root = tmp.join(directory);
            fs::create_dir_all(&root).unwrap();
            fs::write(root.join("copy.seismic"), input).unwrap();
            fs::write(
                root.join("copy.metal"),
                format!("#include \"value.h\"\n{shader}\n"),
            )
            .unwrap();
            fs::write(root.join("value.h"), header).unwrap();
            let built = BindingBuild::new("copy")
                .source(root.join("copy.seismic"))
                .out_dir(&root)
                .run()
                .unwrap();
            assert_eq!(built.entry_count, 1);
            let code = fs::read_to_string(built.rust_source_path).unwrap();
            assert!(!code.contains(root.to_str().unwrap()));
            assert!(code.contains("const NATIVE_SOURCES:"));
            assert!(code.contains("seismic::BackendName::Metal"));
            assert!(code.contains(shader));
            assert!(code.contains(header));
            assert!(code.contains(&built.identity));
            (built.identity, code)
        };
        let shader = "kernel void copy_kernel() {}";
        let header = "constant int value = 1;";
        let initial = build("a", source, shader, header);
        assert_eq!(initial, build("b", source, shader, header));
        assert_ne!(
            initial.0,
            build("a", source, shader, "constant int value = 2;").0
        );
        assert_ne!(
            initial.0,
            build("a", source, "kernel void copy_kernel() { return; }", header).0
        );
        assert_ne!(
            initial.0,
            build("a", &format!("{source}\n// changed"), shader, header).0
        );
        fs::remove_dir_all(tmp).unwrap();
    }

    #[test]
    fn module_constant_contract_emits_resolved_shape_constants() {
        use seismic_lang::program::{check_module, parse_module};
        let src = "const SIZE: u32 = Z << 2u64; const Z: u32 = 3u32;";
        let module = SourceModule {
            path: PathBuf::from("computed.seismic"),
            name: "computed".to_owned(),
            checked: check_module(src, &parse_module(src).unwrap()).unwrap(),
            assets: ProgramAssets::new(),
        };
        assert!(render_modules(&[module]).unwrap().contains("pub const SIZE: u64 = 12;"));
    }

    #[test]
    fn catalog_rejects_ambiguous_entry_and_constant_names() {
        use seismic_lang::program::{check_module, parse_module};
        let x = "const SIZE: u32 = 3u32; fn copy_buf<dim N>(x: &[N] f32, out: &mut [N] f32) { par for i in 0..N { out[i] = x[i]; } }";
        let y = "const SIZE: u32 = 4u32; fn other<dim N>(x: &[N] f32, out: &mut [N] f32) { par for i in 0..N { out[i] = x[i]; } }";
        let single = |name: &str, src: &str| SourceModule {
            path: PathBuf::from(name),
            name: name.to_owned(),
            checked: check_module(src, &parse_module(src).unwrap()).unwrap(),
            assets: ProgramAssets::new(),
        };
        assert!(matches!(
            render_modules(&[single("x", x), single("x2", x)]),
            Err(BindingBuildError::DuplicateEntry { name }) if name == "copy_buf"
        ));
        assert!(matches!(
            render_modules(&[single("x", x), single("y", y)]),
            Err(BindingBuildError::ConflictingConstant { name }) if name == "SIZE"
        ));
    }

    #[test]
    fn independent_source_failures_are_reported_together_before_emission() {
        let root = std::env::temp_dir().join(format!("seismic_errors_{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        for name in ["b.seismic", "a.seismic"] {
            std::fs::write(root.join(name), "fn invalid(").unwrap();
        }
        let result = BindingBuild::new("invalid")
            .source(&root)
            .out_dir(&root)
            .run();
        let emitted = root.join("invalid.rs").exists();
        std::fs::remove_dir_all(root).unwrap();
        let Err(BindingBuildError::Source(source::LoadError::Source(errors))) = result else {
            panic!("expected both source failures");
        };
        assert!(!emitted);
        let paths = errors.diagnostics().items().iter()
            .map(|item| item.location.path.as_str()).collect::<Vec<_>>();
        assert_eq!(paths, ["a.seismic", "b.seismic"]);
    }

    #[test]
    fn build_checks_and_emits_every_engine_source() {
        let computations_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../engine/kernels/computations");
        let tmp = std::env::temp_dir().join(format!("seismic_build_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);
        let artifacts = BindingBuild::new("computations")
            .source(&computations_dir)
            .out_dir(&tmp)
            .run()
            .expect("every engine computation must parse, typecheck, and emit bindings");
        let mut sources: Vec<_> = std::fs::read_dir(&computations_dir)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "seismic"))
            .map(|path| path.canonicalize().unwrap())
            .collect();
        sources.sort();
        let mut checked = artifacts.source_files;
        checked.sort();
        assert_eq!(checked, sources, "each authored module must be checked once");
        assert!(artifacts.entry_count > 0);
        let emitted = std::fs::read_to_string(&artifacts.rust_source_path).unwrap();
        assert!(emitted.contains("pub const SOURCE_MODULES: &[(&str, &str)] = &["));
        assert!(emitted.contains("pub const SOURCE_MODULE_0: &str = "));
        for name in ["project_rows", "pool_identity", "pool_rows", "indexer_keys", "indexer_score"] {
            assert!(emitted.contains(&format!("pub mod {name} {{")), "missing {name}");
        }
        assert!(emitted.contains("pub mod copy_rows {"));
        assert!(emitted.contains("unsafe impl seismic::kernel::KernelEntry for Entry {"));
        assert!(emitted.contains("const ENTRY_NAME: &'static str = \"copy_rows\";"));
        assert!(emitted.contains("const SOURCE_MODULE: &'static str = super::SOURCE_MODULE_"));
        assert!(emitted.contains("fn bind_args<'a>("));
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
