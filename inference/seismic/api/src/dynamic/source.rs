//! Dynamic modules retain the checked program that owns every reflected leaf.
//! A saved module carries its canonical source and captured assets, never host paths.
use super::{ElementSummary, Error, PrecisionPolicy, SignatureType, TensorAccess};
use seismic_lang::bundle::{self, ProgramAssets};
use seismic_lang::program::{
    ast::TypeExpr, CheckedKernelEntry, CheckedProgram, CheckedResultKind, ParameterKind,
    RefinedIndexTy, StagedParam, ValueTreeShape, ViewBacking, ViewDomain, ViewElem,
};
use seismic_lang::registry::{self, BackendName};
use seismic_lang::source::{self, ProgramSources, SourceFile, SourceSet};
use seismic_runtime::observation;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Clone)]
pub struct Module(Arc<Loaded>);

struct Loaded {
    program: CheckedProgram,
    assets: ProgramAssets,
    snapshot: Vec<u8>,
    identity: String,
}

fn prelude(include_std: bool) -> SourceSet {
    if include_std {
        SourceSet::std_kernels()
    } else {
        SourceSet::default()
    }
}

impl Module {
    pub fn load(paths: &[PathBuf], include_std: bool) -> Result<Self, Error> {
        if paths.is_empty() {
            return Err(Error::new("ValueError", "load requires at least one path"));
        }
        if paths.len() == 1 && paths[0].extension().is_some_and(|s| s == "seismicbundle") {
            let path = &paths[0];
            if !include_std {
                return Err(Error::new(
                    "ValueError",
                    "std cannot be disabled for a checked bundle",
                ));
            }
            let bytes = std::fs::read(path).map_err(|e| Error::new("OSError", e))?;
            return Self::from_snapshot(&bytes);
        }

        let roots = source::source_roots(paths)?;
        let mut files = prelude(include_std);
        let mut physical = BTreeMap::new();
        for path in source::source_paths(paths)? {
            let logical = source::logical_source_path(&path, &roots);
            files.push(SourceFile {
                path: logical.clone(),
                text: std::fs::read_to_string(&path).map_err(|e| Error::new("OSError", e))?,
            });
            physical.insert(logical, path);
        }
        if physical.is_empty() {
            return Err(Error::new("ValueError", "no .seismic files found"));
        }
        Self::capture(files, &roots, |file| physical.get(&file.path)?.parent())
    }

    pub fn source(
        text: &str,
        name: &str,
        include_std: bool,
        base: Option<&Path>,
    ) -> Result<Self, Error> {
        let mut files = prelude(include_std);
        files.push(SourceFile {
            path: name.into(),
            text: text.into(),
        });
        // Inline labels identify diagnostics. Only the explicit base authorizes reads.
        let roots = match base {
            Some(dir) => source::source_roots(&[dir.to_path_buf()])?,
            None => Vec::new(),
        };
        Self::capture(files, &roots, |_| base)
    }

    fn capture<'a>(
        files: SourceSet,
        roots: &[PathBuf],
        directory: impl Fn(&SourceFile) -> Option<&'a Path>,
    ) -> Result<Self, Error> {
        let (checked, assets) = source::load_program(
            files,
            roots,
            directory,
            crate::source::NATIVE_LIBRARY,
            |_| {},
        )?;
        Ok(Self::new(checked, assets))
    }

    fn from_snapshot(bytes: &[u8]) -> Result<Self, Error> {
        let (checked, assets) =
            bundle::decode_source_bundle(bytes).map_err(|e| Error::new("BundleError", e))?;
        Ok(Self::new(checked, assets))
    }

    fn new(checked: ProgramSources, assets: ProgramAssets) -> Self {
        let snapshot = bundle::encode_source_bundle(checked.files(), &assets);
        let identity = format!("{:x}", Sha256::digest(&snapshot));
        Self(Arc::new(Loaded {
            program: checked.program,
            assets,
            snapshot,
            identity,
        }))
    }

    pub fn identity(&self) -> String {
        self.0.identity.clone()
    }

    pub fn save(&self, path: &Path) -> Result<(), Error> {
        std::fs::write(path, &self.0.snapshot).map_err(|e| Error::new("OSError", e))
    }

    /// Callable entries. A program may also contain internal entries with
    /// protocol-only types. Looking those up by name reports the offending port.
    pub fn functions(&self) -> Vec<Function> {
        self.0
            .program
            .entries()
            .keys()
            .filter_map(|name| self.function(name).ok())
            .collect()
    }

    pub fn function(&self, name: &str) -> Result<Function, Error> {
        let entry = self
            .0
            .program
            .entries()
            .get(name)
            .ok_or_else(|| Error::new("KeyError", name))?;
        Ok(Function {
            module: self.clone(),
            name: name.into(),
            signature: Arc::new(Signature::reflect(entry)?),
        })
    }
}

#[derive(Clone)]
pub struct Function {
    pub(super) module: Module,
    name: String,
    signature: Arc<Signature>,
}

impl Function {
    pub(super) fn program(&self) -> &CheckedProgram {
        &self.module.0.program
    }

    pub(super) fn source(&self) -> &str {
        self.program().source()
    }

    pub(super) fn native_source(&self, backend: BackendName) -> Option<&str> {
        self.module
            .0
            .assets
            .get(&(self.name.clone(), backend))
            .map(String::as_str)
    }

    pub(super) fn entry(&self) -> &CheckedKernelEntry {
        &self.program().entries()[&self.name]
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn dimensions(&self) -> &[String] {
        &self.signature.dimensions
    }

    pub fn elements(&self) -> &[String] {
        &self.signature.elements
    }

    pub fn parameters(&self) -> &[(String, SignatureType)] {
        &self.signature.parameters
    }

    pub fn result_type(&self) -> &SignatureType {
        &self.signature.result
    }

    pub fn numerical_subjects(&self) -> Vec<String> {
        observation::numerical_subjects(self.entry())
    }

    pub(super) fn validate_policy(&self, policy: &PrecisionPolicy) -> Result<(), Error> {
        observation::validate_policy(self.entry(), policy)
            .map_err(|e| Error::new("ValueError", e))
    }

    pub fn scope_parameters(&self) -> Vec<(String, SignatureType)> {
        fn visit(name: &str, ty: &SignatureType, out: &mut Vec<(String, SignatureType)>) {
            match ty {
                SignatureType::Tuple(items) => {
                    for (index, item) in items.iter().enumerate() {
                        visit(&format!("{name}[{index}]"), item, out);
                    }
                }
                SignatureType::Tensor { .. } | SignatureType::Unit => {}
                _ => out.push((name.into(), ty.clone())),
            }
        }
        let mut out = Vec::new();
        for (name, ty) in self.parameters() {
            visit(name, ty, &mut out);
        }
        out
    }
}

struct Signature {
    dimensions: Vec<String>,
    elements: Vec<String>,
    parameters: Vec<(String, SignatureType)>,
    result: SignatureType,
}

impl Signature {
    fn reflect(entry: &CheckedKernelEntry) -> Result<Self, Error> {
        let dimensions = entry.dimensions().iter().map(|d| d.name.clone()).collect();
        let mut elements = Vec::new();
        for param in entry.staged_params() {
            match param {
                StagedParam::Dim { .. } => {}
                StagedParam::Repr { name, .. } => elements.push(name.clone()),
                StagedParam::Const { name, .. } => return Err(unsupported(name)),
            }
        }
        let parameters = entry
            .parameter_groups()
            .iter()
            .map(|group| {
                let ty = project(&group.tree, &|index| {
                    let param = &entry.parameters()[index];
                    Ok(match &param.kind {
                        ParameterKind::Scalar { dtype, .. } => SignatureType::Scalar(*dtype),
                        ParameterKind::Refined(RefinedIndexTy::Index { .. }) => {
                            SignatureType::Index
                        }
                        ParameterKind::Refined(RefinedIndexTy::OptIndex { .. }) => {
                            SignatureType::OptIndex
                        }
                        ParameterKind::Refined(RefinedIndexTy::Range { .. }) => {
                            SignatureType::Range
                        }
                        ParameterKind::View(view) => {
                            let (ViewDomain::Rectangular(axes), ViewBacking::Storage(storage)) =
                                (&view.domain, &view.backing)
                            else {
                                return Err(unsupported(&param.name));
                            };
                            let element = match entry.param_repr_names().get(&param.id) {
                                Some(name) => ElementSummary::Parameter(name.clone()),
                                None => ElementSummary::Fixed(match &view.elem {
                                    ViewElem::Scalar(dtype) => dtype.name().into(),
                                    ViewElem::Packed(id) => {
                                        registry::representation_info(*id).name.into()
                                    }
                                    ViewElem::Refined(index) => index.storage_dtype().name().into(),
                                    ViewElem::MultiPlane(_) => {
                                        return Err(unsupported(&param.name))
                                    }
                                }),
                            };
                            SignatureType::Tensor {
                                access: storage.access,
                                rank: axes.len() as u32,
                                element,
                            }
                        }
                        _ => return Err(unsupported(&param.name)),
                    })
                })?;
                Ok((group.name.clone(), ty))
            })
            .collect::<Result<_, Error>>()?;
        let result = project(entry.result_tree(), &|index| {
            Ok(match &entry.result_specs()[index].kind {
                CheckedResultKind::Scalar(dtype) => SignatureType::Scalar(*dtype),
                CheckedResultKind::Index { .. } => SignatureType::Index,
                CheckedResultKind::Range { .. } => SignatureType::Range,
                CheckedResultKind::Tensor {
                    representation,
                    axes,
                } => {
                    let element = match representation {
                        TypeExpr::Scalar(dtype) => ElementSummary::Fixed(dtype.name().into()),
                        TypeExpr::Named { name, .. } if elements.contains(name) => {
                            ElementSummary::Parameter(name.clone())
                        }
                        TypeExpr::Named { name, .. } => {
                            let id = seismic_lang::program::check::lookup_registry_repr(name)
                                .ok_or_else(|| unsupported(name))?;
                            ElementSummary::Fixed(registry::representation_info(id).name.into())
                        }
                        _ => return Err(unsupported("result element")),
                    };
                    SignatureType::Tensor {
                        access: TensorAccess::Owned,
                        rank: axes.len() as u32,
                        element,
                    }
                }
                CheckedResultKind::RefinedTensor { element, axes } => SignatureType::Tensor {
                    access: TensorAccess::Owned,
                    rank: axes.len() as u32,
                    element: ElementSummary::Fixed(element.storage_dtype().name().into()),
                },
                CheckedResultKind::OptIndex { .. } => SignatureType::OptIndex,
                CheckedResultKind::Lease { .. } => {
                    return Err(unsupported("result"));
                }
            })
        })?;
        Ok(Self {
            dimensions,
            elements,
            parameters,
            result,
        })
    }
}

fn unsupported(port: &str) -> Error {
    Error::new(
        "SourceError",
        format!("dynamic signature cannot represent port `{port}`"),
    )
}

/// Reassemble the public value exactly as grouped by the checker. This is the
/// same tree used to flatten calls and collect returned values at execution.
fn project(
    tree: &ValueTreeShape,
    leaf: &impl Fn(usize) -> Result<SignatureType, Error>,
) -> Result<SignatureType, Error> {
    match tree {
        ValueTreeShape::Unit => Ok(SignatureType::Unit),
        ValueTreeShape::Leaf(index) => leaf(*index),
        ValueTreeShape::Tuple(items) => items
            .iter()
            .map(|item| project(item, leaf))
            .collect::<Result<_, _>>()
            .map(SignatureType::Tuple),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_lang::types::DType;

    #[test]
    fn checked_trees_drive_reflection_and_scopes() {
        let module = Module::source(
            r#"fn flip(pair: (f32, i32)) -> (i32, f32) {
                let (a, b) = pair;
                return (b, a);
            }
            fn consume<dim N>(x: [N] f32) -> [N] f32 { x }"#,
            "reflect.seismic",
            false,
            None,
        )
        .unwrap();
        let flip = module.function("flip").unwrap();
        assert_eq!(
            flip.scope_parameters(),
            vec![
                ("pair[0]".into(), SignatureType::Scalar(DType::F32)),
                ("pair[1]".into(), SignatureType::Scalar(DType::I32)),
            ]
        );
        assert_eq!(
            flip.result_type(),
            &SignatureType::Tuple(vec![
                SignatureType::Scalar(DType::I32),
                SignatureType::Scalar(DType::F32),
            ])
        );
        let consume = module.function("consume").unwrap();
        assert_eq!(consume.dimensions(), &["N"]);
        assert_eq!(&consume.parameters()[0].1, consume.result_type());
        assert_eq!(
            consume.result_type(),
            &SignatureType::Tensor {
                access: TensorAccess::Owned,
                rank: 1,
                element: ElementSummary::Fixed("f32".into()),
            }
        );
        assert_eq!(consume.numerical_subjects(), ["i0", "value"]);
    }

    #[test]
    fn bundled_program_rechecks_captured_sources_without_a_filesystem() {
        let files = SourceSet::new(vec![SourceFile {
            path: "file.seismic".into(),
            text: r#"fn increment<dim N>(x: &[N] f32) -> [N] f32 {
                par for i in 0..N { x[i] + 1.0 }
            }
            native increment for metal from "increment.metal" {
                launch increment {
                    threadgroups(ceil_div(N, 32), 1, 1);
                    threads_per_threadgroup(32, 1, 1);
                }
            }"#
            .into(),
        }]);
        let key = ("increment".into(), BackendName::Metal);
        let mut assets = ProgramAssets::new();
        let missing = bundle::encode_source_bundle(&files, &assets);
        assert!(matches!(Module::from_snapshot(&missing), Err(e) if e.kind == "BundleError"));
        assets.insert(key, "captured".into());
        let mut bytes = bundle::encode_source_bundle(&files, &assets);
        let loaded = Module::from_snapshot(&bytes).unwrap();
        assert_eq!(loaded.0.snapshot, bytes);
        assert_eq!(
            loaded
                .function("increment")
                .unwrap()
                .native_source(BackendName::Metal),
            Some("captured")
        );
        *bytes.last_mut().unwrap() ^= 1;
        assert!(matches!(Module::from_snapshot(&bytes), Err(e) if e.kind == "BundleError"));
    }

    #[test]
    fn current_standard_catalog_is_checked_with_the_user_module() {
        let module =
            Module::source("fn scalar(x: f32) -> f32 { x }", "demo.seismic", true, None).unwrap();
        let linear = module.function("linear").unwrap();
        assert_eq!(linear.dimensions(), &["M", "N", "K"]);
        assert_eq!(linear.elements(), &["T", "U", "V"]);
        assert_eq!(module.function("scalar").unwrap().parameters()[0].0, "x");
        let restored = Module::from_snapshot(&module.0.snapshot).unwrap();
        assert_eq!(restored.identity(), module.identity());
    }

    #[test]
    fn staged_const_entry_is_rejected_by_dynamic_reflection() {
        let module = Module::source(
            r#"fn with_const<dim N, const SCALE: u32>(x: &[N] f32) -> [N] f32 {
                par for i in 0..N { x[i] + f32(SCALE) }
            }
            fn plain<dim N>(x: &[N] f32) -> [N] f32 {
                par for i in 0..N { x[i] }
            }"#,
            "staged_const.seismic",
            false,
            None,
        )
        .unwrap();
        let err = module.function("with_const").err().expect("const param must be rejected");
        assert_eq!(err.kind, "SourceError");
        assert!(err.message.contains("SCALE"), "unexpected error: {err}");
        let callable: Vec<_> = module.functions().into_iter().map(|f| f.name().to_owned()).collect();
        assert_eq!(callable, vec!["plain"]);
    }
}
