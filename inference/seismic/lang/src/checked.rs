//! The opaque checked module (spec §3.2).
//!
//! Exactly two constructors exist, one per kind of input:
//!
//! - [`check_source`] parses and checks source text: files, the dynamic
//!   API's inline source, development overrides, and the source section of a
//!   bundle file that arrives from outside the binary
//!   ([`crate::bundle::check_bundle_sources`]).
//! - [`crate::bundle::decode_checked_bundle`] decodes the checked module a
//!   bundle embedded by `seismic-build` carries: the output of the build's
//!   checker, validated structurally and never re-checked.
//!
//! There is no struct literal, `Default`, deserializer outside the bundle
//! decoder's context, arena mutation, or constructor that accepts
//! already-typed nodes. Consumers read through accessors and obtain a
//! [`LogicalEntry`] through [`CheckedModule::entry`], the only builder of
//! entry semantics.
//!
//! W1 owns the internals behind `internals::Module`.

use crate::device::DeviceValues;
pub use crate::entry::TensorAccess;
use crate::entry::{ElementBindings, LogicalEntry, ResultClass};
pub use crate::expr::CmpOp;
use crate::ids::{EntryContent, EntryId, ModuleHash, RepresentationId, StableEntryId};
use crate::registry::{self, BackendName, RepresentationAccess, RepresentationKind};
use crate::span::Span;
use crate::types::DType;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::sync::Arc;

/// One source file. Paths are diagnostic labels; they grant nothing.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SourceFile {
    pub path: String,
    pub text: String,
}

/// The closed set of sources checked as one module.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct SourceSet {
    files: Vec<SourceFile>,
}

impl SourceSet {
    pub fn new(files: Vec<SourceFile>) -> Self {
        Self { files }
    }

    pub fn push(&mut self, file: SourceFile) {
        self.files.push(file);
    }

    pub fn extend(&mut self, files: impl IntoIterator<Item = SourceFile>) {
        self.files.extend(files);
    }

    pub fn files(&self) -> &[SourceFile] {
        &self.files
    }

    pub(crate) fn canonicalized(mut self) -> Result<Self, Diagnostics> {
        for file in &mut self.files {
            file.path = canonical_path(&file.path);
        }
        self.files.sort_by(|a, b| a.path.cmp(&b.path));
        let diagnostics = self
            .files
            .windows(2)
            .filter(|pair| pair[0].path == pair[1].path)
            .map(|pair| {
                SourceDiagnostic::new(
                    &pair[1],
                    Span::default(),
                    DiagnosticRule::Resolution,
                    "duplicate source path in one module",
                )
            })
            .collect();
        match Diagnostics::new(diagnostics) {
            Some(diagnostics) => Err(diagnostics),
            None => Ok(self),
        }
    }
}

fn canonical_path(path: &str) -> String {
    let normalized = path.replace('\\', "/");
    let absolute = normalized.starts_with('/');
    let mut components: Vec<&str> = Vec::new();
    for component in normalized.split('/') {
        match component {
            "" | "." => {}
            ".." => {
                if components.last().is_some_and(|last| *last != "..") {
                    components.pop();
                } else if !absolute {
                    components.push("..");
                }
            }
            value => components.push(value),
        }
    }
    let body = components.join("/");
    if absolute { format!("/{body}") } else { body }
}

/// The language rule a diagnostic reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DiagnosticRule {
    Syntax,
    Resolution,
    Type,
    Ownership,
    Initialization,
    Independence,
    CallContract,
    Dimension,
    Capability,
    Placement,
    Atomic,
    Recursion,
    /// A body nested deeper than a checked program may be, which bounds the
    /// stack its decode needs.
    Nesting,
    NativeDeclaration,
}

impl DiagnosticRule {
    pub fn name(self) -> &'static str {
        match self {
            Self::Syntax => "Syntax",
            Self::Resolution => "Resolution",
            Self::Type => "Type",
            Self::Ownership => "Ownership",
            Self::Initialization => "Initialization",
            Self::Independence => "Independence",
            Self::CallContract => "CallContract",
            Self::Dimension => "Dimension",
            Self::Capability => "Capability",
            Self::Placement => "Placement",
            Self::Atomic => "Atomic",
            Self::Recursion => "Recursion",
            Self::Nesting => "Nesting",
            Self::NativeDeclaration => "NativeDeclaration",
        }
    }
}

impl std::fmt::Display for DiagnosticRule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// One-based line and column (in characters) of a span's start in `text`.
pub(crate) fn line_column(text: &str, span: Span) -> (u32, u32) {
    let offset = (span.start as usize).min(text.len());
    let before = &text[..offset];
    let line_start = before.rfind('\n').map_or(0, |newline| newline + 1);
    let line = before.matches('\n').count() + 1;
    let column = before[line_start..].chars().count() + 1;
    (
        u32::try_from(line).expect("source has more than u32::MAX lines"),
        u32::try_from(column).expect("source line has more than u32::MAX characters"),
    )
}

/// Where a diagnostic is anchored: a span of one source file, with its
/// one-based line and column and the text of that line.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SourceLocation {
    pub path: String,
    pub span: Span,
    pub line: u32,
    pub column: u32,
    source_line: String,
}

impl SourceLocation {
    fn new(file: &SourceFile, span: Span) -> Self {
        let (line, column) = line_column(&file.text, span);
        let source_line = file
            .text
            .lines()
            .nth(line as usize - 1)
            .unwrap_or("")
            .to_owned();
        Self {
            path: file.path.clone(),
            span,
            line,
            column,
            source_line,
        }
    }

    /// The source line containing the span's start.
    pub fn source_line(&self) -> &str {
        &self.source_line
    }
}

/// One diagnostic anchored in source.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SourceDiagnostic {
    pub location: SourceLocation,
    pub rule: DiagnosticRule,
    pub message: String,
}

impl SourceDiagnostic {
    pub(crate) fn new(
        file: &SourceFile,
        span: Span,
        rule: DiagnosticRule,
        message: impl Into<String>,
    ) -> Self {
        Self {
            location: SourceLocation::new(file, span),
            rule,
            message: message.into(),
        }
    }

    pub(crate) fn located(file: &SourceFile, diagnostic: crate::span::Diagnostic) -> Self {
        Self::new(file, diagnostic.span, diagnostic.rule, diagnostic.message)
    }
}

impl std::fmt::Display for SourceDiagnostic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let location = &self.location;
        write!(
            f,
            "{}:{}:{}: {}: {}",
            location.path, location.line, location.column, self.rule, self.message
        )?;
        let line = location.source_line();
        let before = location.column as usize - 1;
        let span_bytes = location.span.end.saturating_sub(location.span.start) as usize;
        let start = line
            .char_indices()
            .nth(before)
            .map_or(line.len(), |(offset, _)| offset);
        let width = line[start..]
            .char_indices()
            .take_while(|(offset, _)| *offset < span_bytes)
            .count()
            .max(1);
        write!(
            f,
            "\n  {line}\n  {}{}",
            " ".repeat(before),
            "^".repeat(width)
        )
    }
}

/// A non-empty, ordered, deduplicated set of diagnostics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diagnostics {
    items: Vec<SourceDiagnostic>,
}

impl Diagnostics {
    /// Orders the items by path, span, rule and message, and drops repeated
    /// items. Sorting on the whole key makes equal items adjacent.
    pub(crate) fn new(mut items: Vec<SourceDiagnostic>) -> Option<Self> {
        items.sort_by(|left, right| {
            (
                &left.location.path,
                left.location.span.start,
                left.location.span.end,
                left.rule,
                &left.message,
            )
                .cmp(&(
                    &right.location.path,
                    right.location.span.start,
                    right.location.span.end,
                    right.rule,
                    &right.message,
                ))
        });
        items.dedup();
        (!items.is_empty()).then_some(Self { items })
    }

    pub fn items(&self) -> &[SourceDiagnostic] {
        &self.items
    }

    pub(crate) fn single(item: SourceDiagnostic) -> Self {
        Self { items: vec![item] }
    }
}

/// A rejected source set: every diagnostic the checker produced.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceError {
    diagnostics: Diagnostics,
}

impl SourceError {
    pub(crate) fn new(diagnostics: Diagnostics) -> Self {
        Self { diagnostics }
    }

    pub fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }
}

impl std::fmt::Display for SourceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (ordinal, item) in self.diagnostics.items().iter().enumerate() {
            if ordinal > 0 {
                f.write_str("\n")?;
            }
            write!(f, "{item}")?;
        }
        Ok(())
    }
}

impl std::error::Error for SourceError {}

/// Reads a native implementation's source, includes inlined, given its
/// entry's name and its declaration (`declared_in`, `source_path`,
/// `backend`): `None` when no source is given for it.
pub type NativeReader<'a, E> =
    dyn FnMut(&str, &NativeImplementation) -> Result<Option<Cow<'static, str>>, E> + 'a;

/// The native sources a module holds, by entry and backend.
pub(crate) type NativeSources = std::collections::BTreeMap<(EntryId, BackendName), Cow<'static, str>>;

/// Why a source set fails to check with its native sources.
#[derive(Debug)]
pub enum CheckFailure<E> {
    /// The sources, a native source among them, do not check.
    Source(SourceError),
    /// Reading a native source failed.
    Read(E),
}

/// Parses and checks a source set as one closed module, with no native
/// source: an implementation whose launches take code parameters from its
/// source (a launch-scoped Metal or CUDA implementation) does not check
/// without it ([`check_source_with`]).
pub fn check_source(sources: SourceSet) -> Result<CheckedModule, SourceError> {
    check_source_with(sources, &mut |_entry: &str, _native: &NativeImplementation| {
        Ok::<_, std::convert::Infallible>(None)
    })
    .map_err(|failure| match failure {
        CheckFailure::Source(error) => error,
        CheckFailure::Read(never) => match never {},
    })
}

/// Parses and checks a source set as one closed module, reading each native
/// implementation's source with `read`: which of its parameters change
/// generated code is derived from the source read, and every declared
/// parameter must be read by it or by the declaration. The only
/// source-side constructor of a [`CheckedModule`].
/// Like [`check_source_with`], but skips reading and source-deriving GPU
/// native implementations (checking only `.seismic` declarations and CPU
/// native assets). Used by `source::NativeAssets::CpuOnly`.
pub(crate) fn check_source_cpu_only<E>(
    sources: SourceSet,
    read: &mut NativeReader<'_, E>,
) -> Result<CheckedModule, CheckFailure<E>> {
    let sources = sources
        .canonicalized()
        .map_err(|diagnostics| CheckFailure::Source(SourceError::new(diagnostics)))?;
    let (module, assets) = internals::check_cpu_only(sources, read)?;
    let mut checked = CheckedModule::decoded(module);
    checked.assets = assets;
    Ok(checked)
}

pub fn check_source_with<E>(
    sources: SourceSet,
    read: &mut NativeReader<'_, E>,
) -> Result<CheckedModule, CheckFailure<E>> {
    let sources = sources
        .canonicalized()
        .map_err(|diagnostics| CheckFailure::Source(SourceError::new(diagnostics)))?;
    let (module, assets) = internals::check(sources, read)?;
    let mut checked = CheckedModule::decoded(module);
    checked.assets = assets;
    Ok(checked)
}

/// A native implementation's source, includes expanded, and the constants and
/// constant functions of its module: a rendered source defines
/// `SEISMIC_CONST_NAME` for each it names.
#[derive(Clone, Copy, Debug)]
pub struct NativeAsset<'a> {
    pub text: &'a str,
    pub constants: &'a [(String, u64)],
    pub functions: &'a [ConstantFunction],
}

/// An opaque checked semantic object: source semantics, types, effects,
/// canonical bodies, lowering declarations, capability requirements, and
/// stable identities. It decides nothing about targets, schedules,
/// allocations, or native code (§2.1).
#[derive(Clone, Debug)]
pub struct CheckedModule {
    inner: Arc<internals::Module>,
    /// Native asset sources, borrowed from the bundle a build embedded
    /// (`decode_checked_bundle`), so a process holds none of them on its
    /// heap: they are most of a bundle, and a process reads one backend's.
    pub(crate) assets: std::collections::BTreeMap<(EntryId, BackendName), Cow<'static, str>>,
    /// Each native implementation's declarations at element bindings, one
    /// per vector of the values of the element reads it makes at bindings
    /// asked for, formed when first asked for (`native_implementation_at`).
    bound: Arc<[std::sync::OnceLock<BoundImplementation>]>,
}

/// A native implementation's declarations at element bindings: one per
/// vector of the values its element reads (`operands(W)`, `form(W, NAME)`,
/// ..) take at the bindings asked for, so what it holds grows with the
/// formations asked for, never with every combination the registry's
/// representations could give.
#[derive(Debug)]
struct BoundImplementation {
    /// The reads, each once: element i of a key is read i's value.
    reads: Vec<(String, ElementQuery)>,
    formed: Formed,
}

/// Formed implementations by key, append-only: a key's position is taken
/// once under the lock, and its implementation lives in a chunk that never
/// moves (chunk k holds positions 2^k - 1 .. 2^(k+1) - 1), so a reference to
/// it lives as long as the module.
#[derive(Debug)]
struct Formed {
    positions: std::sync::Mutex<std::collections::HashMap<Vec<u64>, usize>>,
    chunks: [std::sync::OnceLock<Box<[std::sync::OnceLock<NativeImplementation>]>>; usize::BITS as usize],
}

impl Formed {
    fn new() -> Self {
        Self {
            positions: Default::default(),
            chunks: std::array::from_fn(|_| std::sync::OnceLock::new()),
        }
    }

    /// The implementation at `key`, formed by `form` when first asked for.
    fn get_or_form(&self, key: Vec<u64>, form: impl FnOnce() -> NativeImplementation) -> &NativeImplementation {
        let position = {
            let mut positions = self.positions.lock().expect("no thread panics holding the positions");
            let next = positions.len();
            *positions.entry(key).or_insert(next)
        };
        let chunk = (position + 1).ilog2() as usize;
        let chunk_start = (1usize << chunk) - 1;
        self.chunks[chunk]
            .get_or_init(|| (0..1usize << chunk).map(|_| std::sync::OnceLock::new()).collect())[position - chunk_start]
            .get_or_init(form)
    }
}

impl CheckedModule {
    /// Content-derived semantic hash; the cache identity of this module.
    pub fn semantic_hash(&self) -> ModuleHash {
        self.inner.semantic_hash()
    }

    /// The module constants (`const NAME = INTEGER`), in source order: every
    /// native reads each as `SEISMIC_CONST_NAME`, and the generated Rust API
    /// exports them.
    pub fn constants(&self) -> &[(String, u64)] {
        &self.inner.constants
    }

    /// The module constant functions (`const NAME(P, ..) = EXPR`), in
    /// source order: any expression of the module calls each, every native
    /// reads each as `SEISMIC_CONST_NAME(ARG, ..)`, and the generated Rust
    /// API exports them.
    pub fn constant_functions(&self) -> &[ConstantFunction] {
        &self.inner.constant_functions
    }

    /// Every exported entry, in declaration order.
    pub fn entries(&self) -> &[EntryInfo] {
        self.inner.entries()
    }

    pub fn entry_named(&self, name: &str) -> Option<EntryId> {
        self.inner
            .entries()
            .iter()
            .find(|e| e.name == name)
            .map(|e| e.id)
    }

    /// The explicitly authored top-level native implementation for an entry
    /// and backend, when one exists.
    pub fn native_implementation(
        &self,
        entry: EntryId,
        backend: BackendName,
    ) -> Option<&NativeImplementation> {
        self.inner
            .native_implementations
            .iter()
            .find(|native| native.entry == entry && native.backend == backend)
    }

    /// The native implementation of an entry for a backend at element
    /// bindings `bindings`, every element read substituted: formed once per
    /// vector of the values it reads there, and shared by every caller
    /// after. `None` when the backend has none, or it does not form at
    /// `bindings` ([`NativeImplementation::at_elements`]).
    pub fn native_implementation_at(
        &self,
        entry: EntryId,
        backend: BackendName,
        bindings: &ElementBindings,
    ) -> Option<&NativeImplementation> {
        let index = self
            .inner
            .native_implementations
            .iter()
            .position(|native| native.entry == entry && native.backend == backend)?;
        let native = &self.inner.native_implementations[index];
        let bound = self.bound[index]
            .get_or_init(|| BoundImplementation { reads: native.element_reads(), formed: Formed::new() });
        if bound.reads.is_empty() {
            return Some(native);
        }
        let key = bound
            .reads
            .iter()
            .map(|(element, query)| {
                query.of(
                    bindings
                        .get(element)
                        .unwrap_or_else(|| panic!("element parameter `{element}` is bound")),
                )
            })
            .collect::<Option<Vec<u64>>>()?;
        Some(bound.formed.get_or_form(key, || {
            native
                .at_elements(bindings)
                .expect("every element read has a value at these bindings")
        }))
    }

    /// Builds the monomorphized semantics of one entry under one set of
    /// compile-time element bindings. This is the only constructor of
    /// `LogicalEntry` (§3.4). An entry with no element parameters takes
    /// `ElementBindings::default()`.
    pub fn entry(
        &self,
        entry: EntryId,
        bindings: &ElementBindings,
    ) -> Result<LogicalEntry, SourceError> {
        self.inner.entry(entry, bindings)
    }

    /// Attach the native asset of a decoded bundle's implementation for one
    /// backend: a decoded bundle's implementations hold the code parameters
    /// derived when its sources were checked.
    pub(crate) fn capture_native_asset(
        &mut self,
        entry: EntryId,
        backend: BackendName,
        source: Cow<'static, str>,
    ) -> Result<(), String> {
        if self.native_implementation(entry, backend).is_none() {
            return Err(format!(
                "entry `{}` has no native implementation for `{}`",
                self.entries()[entry.index()].name,
                backend.as_str()
            ));
        }
        self.assets.insert((entry, backend), source);
        Ok(())
    }

    /// The native source `entry` declares for `backend`, with the module
    /// constants its rendered prefix defines.
    pub fn native_asset(&self, entry: EntryId, backend: BackendName) -> Option<NativeAsset<'_>> {
        self.assets.get(&(entry, backend)).map(|source| NativeAsset {
            text: source,
            constants: self.constants(),
            functions: self.constant_functions(),
        })
    }

    /// Raw stored native asset source for `entry` and `backend` (`Cow::Borrowed`
    /// for embedded release bundles), for zero-copy cache keying.
    pub fn native_asset_cow(
        &self,
        entry: EntryId,
        backend: BackendName,
    ) -> Option<&Cow<'static, str>> {
        self.assets.get(&(entry, backend))
    }

    /// The source set this module was checked from, for diagnostics and
    /// build-script fingerprinting only.
    pub fn sources(&self) -> &SourceSet {
        self.inner.sources()
    }

    pub(crate) fn internal(&self) -> &internals::Module {
        &self.inner
    }

    /// The bundle decoder's constructor: a module the build's checker
    /// produced, decoded and structurally validated by
    /// [`crate::bundle::decode_checked_bundle`].
    pub(crate) fn decoded(inner: internals::Module) -> Self {
        let bound = inner
            .native_implementations
            .iter()
            .map(|_| std::sync::OnceLock::new())
            .collect();
        Self {
            inner: Arc::new(inner),
            assets: Default::default(),
            bound,
        }
    }
}

/// Summary of one entry sufficient for binding generation before
/// monomorphization.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntryInfo {
    pub id: EntryId,
    pub stable: StableEntryId,
    /// What the entry's meaning depends on and nothing else
    /// ([`EntryContent`]): what identifies its implementation across
    /// modules, where its stable identity names its whole module.
    pub content: EntryContent,
    pub name: String,
    /// Shape dimensions, in contract order: each inferred at a call, or
    /// `static` (bound by its specialization).
    pub dimensions: Vec<String>,
    /// Compile-time element parameters (`T`, `U`) an entry is polymorphic in.
    pub element_parameters: Vec<String>,
    /// Complete source structure, including unit values, for dynamic callers.
    pub parameter_types: Vec<(String, SignatureType)>,
    pub result_type: SignatureType,
    pub parameters: Vec<ParameterSummary>,
    pub results: Vec<ResultSummary>,
    /// The admissible bindings of the element parameters.
    pub element_domain: ElementDomain,
    /// Element parameters binding contraction/matrix weights (rank >= 2,
    /// read-only), resolved structurally from typed contraction and projection
    /// roles on the entry's contract and native declarations.
    pub matrix_weights: Vec<String>,
}

/// The admissible bindings of an entry's element parameters, computed by the
/// checker. The only owner of binding legality.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElementDomain {
    parameters: Vec<ElementParameter>,
    conversions: Vec<ElementConversion>,
    predicates: Vec<ElementPredicate>,
}

/// How a CPU form binds an element parameter, decided by the entry's uses of
/// it ([`ElementDomain::cpu_binding`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuBinding {
    /// A typed buffer of one dense element type: the entry stores it or
    /// copies part of its packing axis.
    Dense,
    /// A weight operand: read through its decoded rows or components.
    Weights,
    /// An external source an entry only converts.
    External,
    /// A packed result a conversion writes.
    Packed,
}

/// One element parameter and every use the entry makes of it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElementParameter {
    pub name: String,
    pub uses: ElementUses,
}

/// How an entry uses the elements of one element parameter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ElementUses {
    pub decoded_read: bool,
    /// A logical component of the registered packed decode recipe.
    pub component_read: bool,
    /// The component additionally requires an interpreted integer code.
    pub integer_code_read: bool,
    /// A same-element sub-record store, `tensor[...]` allocation, or writable
    /// intrinsic operand requiring `ReadWrite` dense storage (any dense dtype,
    /// including integer and bool).
    pub stored: bool,
    /// A scalar/elementwise float store requiring `ReadWrite` dense float
    /// storage (`f32`, `f16`, `bf16`).
    pub float_stored: bool,
    /// A `&mut` parameter, a result tensor leaf, or a store of whole trailing
    /// matrices (`registry::record_writable`).
    pub record_stored: bool,
    pub conversion_source: bool,
    /// `to_owned` of a view selecting part of the packing axis.
    pub partial_copy: bool,
}

/// `repack[U = target](t)` with `t: tensor[..] source`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElementConversion {
    pub source: String,
    pub target: ElementTarget,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ElementTarget {
    Parameter(String),
    Concrete(RepresentationId),
}

/// A `where` conjunct over the elements' operand recipes
/// (`operands(QW) == operands(KW)`, `operands(RW) == 0`): decided when the
/// elements are bound, so a binding outside it is not an entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElementPredicate {
    /// `==` when true, `!=` when false.
    pub equal: bool,
    pub left: ElementTerm,
    pub right: ElementTerm,
}

/// A term of an [`ElementPredicate`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ElementTerm {
    /// The operand recipe code of the representation the element parameter
    /// is bound to.
    Operands(String),
    Constant(u64),
}

impl ElementTerm {
    fn value(&self, bound: impl Fn(&str) -> RepresentationId) -> u64 {
        match self {
            Self::Operands(parameter) => registry::representation_info(bound(parameter))
                .operands
                .code(),
            Self::Constant(value) => *value,
        }
    }
}

impl std::fmt::Display for ElementTerm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Operands(parameter) => write!(f, "operands({parameter})"),
            Self::Constant(value) => write!(f, "{value}"),
        }
    }
}

impl std::fmt::Display for ElementPredicate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let comparison = if self.equal { "==" } else { "!=" };
        write!(f, "{} {comparison} {}", self.left, self.right)
    }
}

/// Element bindings outside an entry's [`ElementDomain`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ElementBindingError {
    Missing {
        parameter: String,
    },
    Unexpected {
        parameter: String,
    },
    Inadmissible {
        parameter: String,
        representation: RepresentationId,
        uses: ElementUses,
    },
    NoConversion {
        source: RepresentationId,
        target: RepresentationId,
    },
    Excluded {
        predicate: ElementPredicate,
    },
}

impl std::fmt::Display for ElementBindingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name =
            |representation: &RepresentationId| registry::representation_info(*representation).name;
        match self {
            Self::Missing { parameter } => {
                write!(f, "element parameter `{parameter}` is not bound")
            }
            Self::Unexpected { parameter } => {
                write!(f, "`{parameter}` is not an element parameter of this entry")
            }
            Self::Inadmissible {
                parameter,
                representation,
                uses,
            } => write!(
                f,
                "representation `{}` is not admissible for element parameter `{parameter}` ({uses:?})",
                name(representation)
            ),
            Self::NoConversion { source, target } => write!(
                f,
                "no exact representation conversion is registered from `{}` to `{}`",
                name(source),
                name(target)
            ),
            Self::Excluded { predicate } => {
                write!(f, "the bindings do not hold `where {predicate}`")
            }
        }
    }
}

impl std::error::Error for ElementBindingError {}

impl ElementUses {
    /// Adds every use of `other`: the uses of a parameter seen through two
    /// paths are the union of each path's.
    pub fn merge(&mut self, other: ElementUses) {
        let ElementUses {
            decoded_read,
            component_read,
            integer_code_read,
            stored,
            float_stored,
            record_stored,
            conversion_source,
            partial_copy,
        } = other;
        self.decoded_read |= decoded_read;
        self.component_read |= component_read;
        self.integer_code_read |= integer_code_read;
        self.stored |= stored;
        self.float_stored |= float_stored;
        self.record_stored |= record_stored;
        self.conversion_source |= conversion_source;
        self.partial_copy |= partial_copy;
    }

    /// Whether an element parameter with these uses may be bound to `representation`.
    pub fn admits(self, representation: RepresentationId) -> bool {
        let info = registry::representation_info(representation);
        let dense = matches!(info.kind, RepresentationKind::Dense(_));
        let dense_float = matches!(
            info.kind,
            RepresentationKind::Dense(DType::F32 | DType::F16 | DType::BF16)
        );
        let decodable = dense_float
            || (matches!(
                info.kind,
                RepresentationKind::Packed(_) | RepresentationKind::PackedRows(_)
            ) && registry::decode_recipe(representation, DType::F32).is_some());
        (!self.stored || (info.access == RepresentationAccess::ReadWrite && dense))
            && (!self.float_stored
                || (info.access == RepresentationAccess::ReadWrite && dense_float))
            && (!self.record_stored || registry::record_writable(representation))
            && (!self.decoded_read
                || (info.decoded.is_float()
                    && matches!(
                        info.access,
                        RepresentationAccess::ReadWrite | RepresentationAccess::ReadOnly
                    )
                    && decodable))
            && (!self.component_read
                || (info.decoded.is_float()
                    && registry::decode_recipe(representation, DType::F32).is_some()))
            && (!self.integer_code_read
                || (info.decoded.is_float()
                    && registry::decode_recipe(representation, DType::F32).is_some_and(|recipe| {
                        recipe
                            .component(registry::QuantizedComponent::Code)
                            .is_some()
                    })))
            && (!self.partial_copy || (info.decoded.is_float() && dense))
    }
}

impl ElementDomain {
    pub(crate) fn new(
        parameters: Vec<ElementParameter>,
        conversions: Vec<ElementConversion>,
        predicates: Vec<ElementPredicate>,
    ) -> Self {
        Self {
            parameters,
            conversions,
            predicates,
        }
    }

    pub fn parameters(&self) -> &[ElementParameter] {
        &self.parameters
    }

    pub fn conversions(&self) -> &[ElementConversion] {
        &self.conversions
    }

    pub fn predicates(&self) -> &[ElementPredicate] {
        &self.predicates
    }

    /// How a CPU form binds element parameter `name`, derived from how the
    /// entry uses it; `None` when it uses it in no way a binding serves
    /// (never reads, stores or converts it), which the CPU native
    /// declaration rejects.
    ///
    /// Weights is the binding of every read: it decodes any readable
    /// representation, dense included, so a read needs no other. Dense is
    /// the binding of a store or a copy of part of the packing axis, which
    /// only a typed buffer of a dense element type accepts.
    pub fn cpu_binding(&self, name: &str) -> Option<CpuBinding> {
        if self
            .conversions
            .iter()
            .any(|conversion| conversion.target == ElementTarget::Parameter(name.to_owned()))
        {
            return Some(CpuBinding::Packed);
        }
        let uses = self
            .parameters
            .iter()
            .find(|parameter| parameter.name == name)?
            .uses;
        if uses.stored || uses.float_stored || uses.partial_copy {
            Some(CpuBinding::Dense)
        } else if uses.decoded_read || uses.component_read {
            Some(CpuBinding::Weights)
        } else if uses.conversion_source {
            Some(CpuBinding::External)
        } else {
            None
        }
    }

    /// Whether parameter names are unique and every conversion and predicate
    /// names its own parameters, as the checker constructs every domain. A
    /// decoded domain is used only once this holds.
    pub(crate) fn well_formed(&self) -> bool {
        let named = |name: &str| {
            self.parameters
                .iter()
                .filter(|parameter| parameter.name == name)
                .count()
                == 1
        };
        self.parameters.iter().all(|parameter| named(&parameter.name))
            && self.conversions.iter().all(|conversion| {
                named(&conversion.source)
                    && match &conversion.target {
                        ElementTarget::Parameter(name) => named(name),
                        ElementTarget::Concrete(_) => true,
                    }
            })
            && self.predicates.iter().all(|predicate| {
                [&predicate.left, &predicate.right]
                    .into_iter()
                    .all(|term| match term {
                        ElementTerm::Operands(name) => named(name),
                        ElementTerm::Constant(_) => true,
                    })
            })
    }

    /// Decides whether `bindings` bind exactly this domain's parameters to
    /// admissible representations with every required conversion registered
    /// and every element predicate holding.
    pub fn admit(&self, bindings: &ElementBindings) -> Result<(), ElementBindingError> {
        for parameter in &self.parameters {
            if bindings.get(&parameter.name).is_none() {
                return Err(ElementBindingError::Missing {
                    parameter: parameter.name.clone(),
                });
            }
        }
        for (name, _) in bindings.iter() {
            if !self
                .parameters
                .iter()
                .any(|parameter| parameter.name == name)
            {
                return Err(ElementBindingError::Unexpected {
                    parameter: name.to_owned(),
                });
            }
        }
        let bound = |name: &str| {
            bindings
                .get(name)
                .expect("element domain names a parameter outside its own parameter list")
        };
        for parameter in &self.parameters {
            let representation = bound(&parameter.name);
            if !parameter.uses.admits(representation) {
                return Err(ElementBindingError::Inadmissible {
                    parameter: parameter.name.clone(),
                    representation,
                    uses: parameter.uses,
                });
            }
        }
        for conversion in &self.conversions {
            let source = bound(&conversion.source);
            let target = match &conversion.target {
                ElementTarget::Parameter(name) => bound(name),
                ElementTarget::Concrete(representation) => *representation,
            };
            if registry::representation_conversion(source, target).is_none()
                && registry::dense_conversion(source, target).is_none()
            {
                return Err(ElementBindingError::NoConversion { source, target });
            }
        }
        self.hold(bindings)
    }

    /// Decides whether this domain's element predicates hold at `bindings`,
    /// which bind every parameter.
    pub fn hold(&self, bindings: &ElementBindings) -> Result<(), ElementBindingError> {
        let bound = |name: &str| {
            bindings
                .get(name)
                .expect("an element predicate names a bound parameter")
        };
        for predicate in &self.predicates {
            if (predicate.left.value(bound) == predicate.right.value(bound)) != predicate.equal {
                return Err(ElementBindingError::Excluded {
                    predicate: predicate.clone(),
                });
            }
        }
        Ok(())
    }
}

/// Read-only signature structure projected from checked source types.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SignatureType {
    Unit,
    Tuple(Vec<SignatureType>),
    Tensor {
        access: TensorAccess,
        rank: u32,
        element: ElementSummary,
    },
    Scalar(DType),
    Index,
    Range,
}

/// The most segments a `segmented` projection has
/// ([`NativeImplementation::segments`]).
pub const PROJECTION_SEGMENTS: usize = 8;

/// One direct top-level native implementation attached to a checked entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeImplementation {
    pub entry: EntryId,
    pub backend: BackendName,
    /// Canonical module source label containing the declaration.
    pub declared_in: String,
    /// The native source path, relative to the declaring source file.
    pub source_path: String,
    /// Entry dimensions whose values are fixed when the implementation is
    /// prepared, in declaration order.
    pub statics: Vec<String>,
    /// Tuning parameters, in declaration order.
    pub params: Vec<NativeParameter>,
    /// On CPU, the dense element types the form is compiled for, for element
    /// parameters that do not take the default (`f32`, `bf16`, `f16`).
    pub elements: Vec<NativeElementCoverage>,
    /// Tensor ports bound through a table of their records' device
    /// addresses (`records`) by every launch without its own.
    pub records: Vec<RecordPort>,
    /// The launches that list their own record ports in place of
    /// `records`, by ordinal, in order ([`Self::launch_records`]). Launches
    /// of one kernel list the same.
    pub launch_records: Vec<(usize, Vec<RecordPort>)>,
    /// The `where` condition restricting admissible parameter
    /// configurations. It reads only static dimensions, parameters and the
    /// elements (`operands(W)`, `form(W, NAME)`, `packed(W)`, `dense_bytes(W)`, `unit_columns(W)`, `axis(W, NAME)`, `row_bytes(W, PART, VALUES)`), whose reads make the
    /// configurations the implementation's at its bindings
    /// ([`Self::at_elements`]).
    pub constraint: Option<NativeCondition>,
    /// Call-private scratch buffers, in ABI order.
    pub scratch: Vec<NativeScratch>,
    /// Ordered dispatches of one call. Never empty.
    pub launches: Vec<NativeLaunch>,
    /// The launches a call dispatches more than once.
    pub repeat: Option<NativeRepeat>,
    /// The CPU operator's formation of the operands its `project` line
    /// names: a launch whose body the build generates.
    pub formation: Option<NativeFormation>,
    /// A `segmented` projection's grouping of its weights: the weights each
    /// segment serves (one, or a pair), segment by segment. Its kernel never
    /// states it: the ABI prefix renders it (`SEISMIC_PROJECTION_SEGMENTS`,
    /// `SEISMIC_SEGMENT_WEIGHTS_<s>`), and the projection library reads it
    /// from there alone.
    pub segments: Option<Vec<usize>>,
    /// For a `segmented` projection, whether each segment's weights accumulate
    /// in the reference order (`SEISMIC_SEGMENT_ORDERED_<s>`), parallel to
    /// `segments`; empty otherwise.
    pub ordered_segments: Vec<bool>,
}

/// The CPU operator's formation launch (`<entry>_form`, ordinal `launch`)
/// and the operands it forms, in order. Its grid is the operator's: one
/// work item a part of a row of every operand's rows in turn, a row's parts
/// whole Q8 blocks (`ceil_div(width, Q8_VALUES * rows)` a row, `rows`
/// every operand's together), a row taken as NVFP4 operands formed whole
/// by its first part.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeFormation {
    pub launch: u32,
    pub operands: Vec<NativeFormedOperand>,
}

/// One operand a formation forms: `rows` rows of `width` values from
/// `values`, in `groups` runs of `width` columns of each row (group-major).
/// The formed rows go to scratch buffer `staged` and, where `formed` holds,
/// their Q8 blocks to `quantized` (both by ordinal), as
/// tiles where the condition `tiles` holds and every one of `weights` (its
/// products' weight parameters, by ordinal) takes them; the rows are NVFP4
/// operands where every weight takes them, and where only some do, the
/// buffer holds the NVFP4 copy after the rows.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeFormedOperand {
    pub values: NativeFormedValues,
    pub rows: NativeNatExpr,
    pub width: NativeNatExpr,
    pub groups: NativeNatExpr,
    pub staged: u32,
    pub quantized: u32,
    pub formed: NativeCondition,
    pub weights: Vec<u32>,
    pub tiles: NativeCondition,
}

/// The values a formation forms an operand from.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NativeFormedValues {
    /// The rows of the tensor parameter the buffer `staged`'s operand names
    /// (`NativeOperand::Formed`, with its norm), each the row `at` (a
    /// `tensor[ROWS] i32` parameter, by ordinal) names where it names one,
    /// only rows `first[0]` to `first[0] + count[0]` where `within` names
    /// the `[first, count]` (`tensor[1] i32` parameters, by ordinal).
    Parameter { at: Option<u32>, within: Option<[u32; 2]> },
    /// The rows the entry's function computes, one whole row a call
    /// (`fn FUNCTION(cx, row, out, shared)`).
    Function(String),
}

/// Consecutive launches a call dispatches in order `count` times, each round
/// with the call's one set of arguments: a kernel learns its round from
/// scratch the launches themselves advance. A count of zero dispatches none.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeRepeat {
    /// Ordinal of the block's first launch.
    pub first: usize,
    /// Number of launches in the block.
    pub launches: usize,
    /// Reads entry dimensions and entry parameters.
    pub count: NativeNatExpr,
}

/// A native implementation bound to a device: it reads no `device.NAME`
/// (each read is the device's value), so its defaults are the device's.
/// Only binding makes one ([`NativeImplementation::at_device`], or
/// [`NativeImplementation::device_independent`] for an implementation that
/// reads no device property), so a default is never computed for an
/// implementation whose defaults depend on a device it is not bound to.
/// `I` holds the implementation: owned ([`OnDevice`]) or borrowed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceBound<I = NativeImplementation>(I);

/// A bound implementation that owns its declaration.
pub type OnDevice = DeviceBound<NativeImplementation>;

impl<I: std::borrow::Borrow<NativeImplementation>> std::ops::Deref for DeviceBound<I> {
    type Target = NativeImplementation;
    fn deref(&self) -> &NativeImplementation {
        self.0.borrow()
    }
}

impl<I: std::borrow::Borrow<NativeImplementation>> DeviceBound<I> {
    /// Each parameter's default at the static dimensions `dimension`
    /// supplies, in declaration order: the implementation's own, then each
    /// launch's. Later defaults may read earlier parameters in scope.
    pub fn parameter_defaults(
        &self,
        dimension: &impl Fn(&str) -> Option<u64>,
    ) -> Result<Vec<u64>, NativeSpecializationError> {
        self.implementation()
            .resolve_choices(dimension, |parameter| &parameter.default)
    }

    /// The bound implementation.
    pub fn implementation(&self) -> &NativeImplementation {
        self.0.borrow()
    }

    /// The bound implementation, owning its declaration.
    pub fn owned(&self) -> OnDevice {
        DeviceBound(self.0.borrow().clone())
    }

    /// The bound implementation at `bindings`
    /// ([`NativeImplementation::at_elements`]), still bound: substituting
    /// element reads reads no device. `None` where it does not form.
    pub fn at_elements(&self, bindings: &ElementBindings) -> Option<OnDevice> {
        self.0.borrow().at_elements(bindings).map(DeviceBound)
    }

    /// The default configuration at the given static values: every
    /// parameter at its declared default when that configuration is
    /// admissible; otherwise the first admissible configuration of the walk
    /// in which each parameter tries its default before its other values,
    /// in declaration order. `Inadmissible` exactly when the statics lie
    /// outside the implementation's domain; `Default` when a default has
    /// no value at them.
    pub fn default_specialization(
        &self,
        statics: &NativeSpecialization,
    ) -> Result<NativeSpecialization, NativeSpecializationError> {
        self.preferred_specialization(statics, |parameter| &parameter.default)
    }

    /// Whether any declared entry or launch parameter specifies a numerical
    /// validation `reference` distinct from its `default`. When `false`,
    /// [`Self::reference_specialization`] is guaranteed to equal
    /// [`Self::default_specialization`].
    pub fn has_distinct_reference(&self) -> bool {
        let implementation = self.implementation();
        implementation
            .params
            .iter()
            .chain(
                implementation
                    .launches
                    .iter()
                    .flat_map(|launch| &launch.params),
            )
            .any(|parameter| parameter.reference.is_some())
    }

    /// The numerical-validation reference configuration at the given static
    /// values: every parameter at its declared `reference` (falling back to
    /// `default` when `reference` is `None`) when that configuration is
    /// admissible; otherwise the first admissible configuration trying each
    /// parameter's reference value first.
    pub fn reference_specialization(
        &self,
        statics: &NativeSpecialization,
    ) -> Result<NativeSpecialization, NativeSpecializationError> {
        self.preferred_specialization(statics, |parameter| {
            parameter.reference.as_ref().unwrap_or(&parameter.default)
        })
    }

    fn preferred_specialization(
        &self,
        statics: &NativeSpecialization,
        pick: impl Fn(&NativeParameter) -> &NativeDefault,
    ) -> Result<NativeSpecialization, NativeSpecializationError> {
        let implementation = self.implementation();
        if let Some(name) = implementation
            .statics
            .iter()
            .find(|name| statics.static_value(name).is_none())
        {
            return Err(NativeSpecializationError::MissingStatic(name.clone()));
        }
        let ordered = implementation.ordered_first(statics, pick)?;
        let mut first = None;
        ordered.as_ref().walk_admissible(statics, |configuration| {
            first = Some(configuration.clone());
            false
        })?;
        first.ok_or(NativeSpecializationError::Inadmissible)
    }

    /// Check a complete specialization against the device-bound declaration.
    pub fn validate(
        &self,
        specialization: &NativeSpecialization,
    ) -> Result<(), NativeSpecializationError> {
        self.implementation().validate(specialization)
    }

    /// Whether `launch` is reachable under `specialization` on this device.
    pub fn reachable(&self, specialization: &NativeSpecialization, launch: usize) -> bool {
        self.implementation().reachable(specialization, launch)
    }

    /// Whether some configuration satisfies the declaration's `where` at `statics`.
    pub fn admits(&self, statics: &NativeSpecialization) -> Result<(), NativeSpecializationError> {
        self.implementation().admits(statics)
    }

    /// Each scratch buffer's largest charge at `dimension` across admitted configurations.
    pub fn scratch_bound(
        &self,
        dimension: &impl Fn(&str) -> Option<u64>,
    ) -> Result<Vec<u64>, NativeScratchBoundError> {
        self.implementation().scratch_bound(dimension)
    }

    /// Admitted configurations distinct on scratch-reading parameters at `statics`.
    pub fn scratch_configurations(
        &self,
        statics: &NativeSpecialization,
    ) -> Result<Vec<NativeSpecialization>, NativeSpecializationError> {
        self.implementation().scratch_configurations(statics)
    }

    /// Each scratch buffer's largest charge at `dimension` over `configurations`.
    pub fn scratch_bound_over(
        &self,
        configurations: &[NativeSpecialization],
        dimension: &impl Fn(&str) -> Option<u64>,
    ) -> Result<Vec<u64>, NativeScratchBoundError> {
        self.implementation().scratch_bound_over(configurations, dimension)
    }

    /// Admitted configurations distinct on launch-guard and repeat-count parameters at `statics`.
    pub fn launch_configurations(
        &self,
        statics: &NativeSpecialization,
    ) -> Result<Vec<NativeSpecialization>, NativeSpecializationError> {
        self.implementation().launch_configurations(statics)
    }

    /// Active-launch bitmasks per configuration in `configurations` at `dimension`.
    pub fn launch_masks_over(
        &self,
        configurations: &[NativeSpecialization],
        dimension: &impl Fn(&str) -> Option<u64>,
    ) -> Result<Vec<u64>, NativeScratchBoundError> {
        self.implementation().launch_masks_over(configurations, dimension)
    }

    /// Repeat-expanded active launch counts (`before + body * rounds + after`)
    /// per configuration in `configurations` at `dimension`.
    pub fn launch_counts_over(
        &self,
        configurations: &[NativeSpecialization],
        dimension: &impl Fn(&str) -> Option<u64>,
    ) -> Result<Vec<u64>, NativeScratchBoundError> {
        self.implementation().launch_counts_over(configurations, dimension)
    }

    /// Visit the admissible specializations at `statics` until `visit` returns false.
    pub fn walk_admissible(
        &self,
        statics: &NativeSpecialization,
        visit: impl FnMut(&NativeSpecialization) -> bool,
    ) -> Result<(), NativeSpecializationError> {
        self.implementation().walk_admissible(statics, visit)
    }

    /// Like [`Self::walk_admissible`], checking `keep_going` on rejected prefixes too.
    pub fn walk_admissible_while(
        &self,
        statics: &NativeSpecialization,
        keep_going: impl FnMut() -> bool,
        visit: impl FnMut(&NativeSpecialization) -> bool,
    ) -> Result<(), NativeSpecializationError> {
        self.implementation().walk_admissible_while(statics, keep_going, visit)
    }

    /// Visit the first admissible configuration for each `leading` assignment satisfying `within`.
    pub fn walk_admitted_within(
        &self,
        statics: &NativeSpecialization,
        leading: &[(Option<usize>, &str)],
        within: impl FnMut(&NativeSpecialization) -> bool,
        visit: impl FnMut(&NativeSpecialization) -> bool,
    ) -> Result<(), NativeSpecializationError> {
        self.implementation().walk_admitted_within(statics, leading, within, visit)
    }

    /// Visit the first admissible configuration for each admitted assignment of `leading`.
    pub fn walk_admitted_of(
        &self,
        statics: &NativeSpecialization,
        leading: &[String],
        visit: impl FnMut(&NativeSpecialization) -> bool,
    ) -> Result<(), NativeSpecializationError> {
        self.implementation().walk_admitted_of(statics, leading, visit)
    }

    /// Visit admissible specializations changing exactly `moved` parameters from `base`.
    pub fn walk_admissible_moving(
        &self,
        base: &NativeSpecialization,
        moved: &[(Option<usize>, &str)],
        after: Option<&[u64]>,
        keep_going: impl FnMut() -> bool,
        visit: impl FnMut(&NativeSpecialization) -> bool,
    ) -> Result<(), NativeSpecializationError> {
        self.implementation().walk_admissible_moving(base, moved, after, keep_going, visit)
    }
}

impl OnDevice {
    /// The implementation with every parameter's default (and validation
    /// reference, when distinct) resolved at `statics` and stated as its
    /// value: a change to the parameters' listed values ([`Self::adjusted`])
    /// then keeps each default and reference where its declaration put it,
    /// whatever `least` or `greatest` would pick over the new values.
    pub fn with_defaults_at(
        mut self,
        statics: &NativeSpecialization,
    ) -> Result<Self, NativeSpecializationError> {
        let dimension = |name: &str| statics.static_value(name);
        let defaults = self.0.resolve_choices(&dimension, |parameter| &parameter.default)?;
        let references = self.0.resolve_choices(&dimension, |parameter| {
            parameter.reference.as_ref().unwrap_or(&parameter.default)
        })?;
        let implementation = &mut self.0;
        for ((parameter, default_value), reference_value) in implementation
            .params
            .iter_mut()
            .chain(implementation.launches.iter_mut().flat_map(|launch| &mut launch.params))
            .zip(defaults)
            .zip(references)
        {
            parameter.default = NativeDefault::Value(NativeNatExpr::Constant(default_value));
            if parameter.reference.is_some() || reference_value != default_value {
                parameter.reference = Some(NativeDefault::Value(NativeNatExpr::Constant(reference_value)));
            }
        }
        Ok(self)
    }

    pub fn into_implementation(self) -> NativeImplementation {
        self.0
    }

    /// The bound implementation changed by `change`, which narrows or
    /// widens its parameters' domains (a fixed parameter, a survey's
    /// widened values). A change never introduces a `device.NAME` read; one
    /// that did is an invariant violation.
    pub fn adjusted<E>(
        mut self,
        change: impl FnOnce(&mut NativeImplementation) -> Result<(), E>,
    ) -> Result<Self, E> {
        change(&mut self.0)?;
        assert!(
            !self.0.reads_device(),
            "a change to a bound implementation introduced a device read"
        );
        Ok(self)
    }
}

impl NativeImplementation {
    /// The implementation as formed at `bindings`: every element read
    /// (`operands(W)`, `form(W, NAME)`, `packed(W)`, `dense_bytes(W)`, `unit_columns(W)`, `axis(W, NAME)`, `row_bytes(W, PART, VALUES)`) is its value for the representation
    /// `W` is bound to. The checker admits element reads only over the
    /// entry's element parameters, and a formation binds every one of them.
    /// `None` when a read has no value at its binding (`unit_columns(U)`
    /// with `U` bound to no conversion's packed destination): the
    /// implementation does not form there.
    pub fn at_elements(&self, bindings: &ElementBindings) -> Option<Self> {
        let value = |element: &str, query: ElementQuery| {
            let representation = bindings
                .get(element)
                .unwrap_or_else(|| panic!("element parameter `{element}` is bound"));
            query.of(representation)
        };
        let unformed = std::cell::Cell::new(false);
        let formed = self.at_codes(&|element: &str, query: ElementQuery| {
            value(element, query).unwrap_or_else(|| {
                unformed.set(true);
                0
            })
        });
        (!unformed.get()).then_some(formed)
    }

    /// The implementation on a device: every `device.NAME` read is that
    /// device's value. Every name an implementation reads is one its
    /// backend provides (the checker admits no other), so every read has a
    /// value.
    pub fn at_device(&self, device: &dyn DeviceValues) -> OnDevice {
        let read = |name: &str| NativeNatExpr::Constant(device.value(name));
        DeviceBound(self.mapped(
            &|expression: &NativeNatExpr| expression.with_device(&read),
            &|condition: &NativeCondition| condition.with_device(&read),
        ))
    }

    /// The implementation as every device offers it, when it reads no
    /// `device.NAME` anywhere, its launches' geometry included: bound as it
    /// is. `None` when it reads one; it is then bound only on a device
    /// ([`Self::at_device`]). Its default needs less, and is had only by
    /// [`Self::default_specialization_without_device`].
    pub fn device_independent(&self) -> Option<DeviceBound<&Self>> {
        (!self.reads_device()).then_some(DeviceBound(self))
    }

    /// The default configuration at the given static values on no device:
    /// the one device-free default, had when neither the parameters'
    /// defaults nor the domain's constraints read a device property
    /// (`device.NAME`), whatever its launches' geometry reads; `None` when
    /// either does, so a default is only computed where it does not depend
    /// on a device.
    pub fn default_specialization_without_device(
        &self,
        statics: &NativeSpecialization,
    ) -> Option<Result<NativeSpecialization, NativeSpecializationError>> {
        (!self.specialization_reads_device())
            .then(|| DeviceBound(self).default_specialization(statics))
    }

    pub fn reference_specialization_without_device(
        &self,
        statics: &NativeSpecialization,
    ) -> Option<Result<NativeSpecialization, NativeSpecializationError>> {
        (!self.specialization_reads_device())
            .then(|| DeviceBound(self).reference_specialization(statics))
    }

    /// Whether any parameter default, reference, or domain constraint reads `device.NAME`.
    fn specialization_reads_device(&self) -> bool {
        let mut reads = Vec::new();
        for parameter in self
            .params
            .iter()
            .chain(self.launches.iter().flat_map(|launch| &launch.params))
        {
            for choice in std::iter::once(&parameter.default).chain(parameter.reference.iter()) {
                match choice {
                    NativeDefault::Value(value) => value.device_reads(&mut reads),
                    NativeDefault::Least(bound) | NativeDefault::Greatest(bound) => {
                        bound.device_reads(&mut reads);
                    }
                }
            }
        }
        if let Some(constraint) = &self.constraint {
            constraint.device_reads(&mut reads);
        }
        !reads.is_empty()
    }

    /// How this CPU native binds element parameter `name`: [`CpuBinding::Dense`]
    /// where the declaration forms operands (for `A` and the formed source
    /// parameter), [`CpuBinding::Weights`] where an operand is formed or
    /// emitted under a norm of `name`, and otherwise the entry's binding
    /// ([`ElementDomain::cpu_binding`]).
    pub fn cpu_binding(&self, entry: &EntryInfo, name: &str) -> Option<CpuBinding> {
        Self::cpu_binding_with_scratch(entry, &self.scratch, name)
    }

    pub(crate) fn cpu_binding_with_scratch(
        entry: &EntryInfo,
        scratch: &[NativeScratch],
        name: &str,
    ) -> Option<CpuBinding> {
        let declared = entry
            .element_domain
            .parameters()
            .iter()
            .find(|parameter| parameter.name == name)?;
        let parameter_has = |ordinal: u32| {
            entry.parameters.get(ordinal as usize).is_some_and(|parameter| {
                matches!(
                    &parameter.kind,
                    ParameterSummaryKind::Tensor {
                        element: ElementSummary::Parameter(element),
                        ..
                    } if element == name
                )
            })
        };
        let operand_dense = scratch.iter().any(|scratch| match &scratch.operand {
            Some(NativeOperand::Formed { parameter, .. }) => name == "A" || parameter_has(*parameter),
            _ => false,
        });
        let operand_norm = scratch.iter().any(|scratch| match &scratch.operand {
            Some(NativeOperand::Formed { norm: Some(norm), .. })
            | Some(NativeOperand::Emitted { norm: Some(norm), .. }) => parameter_has(norm.weight),
            _ => false,
        });
        let base = entry.element_domain.cpu_binding(name);
        if operand_dense && operand_norm {
            None
        } else if operand_dense {
            let dense_ok = matches!(base, None | Some(CpuBinding::Dense | CpuBinding::Weights))
                && !declared.uses.component_read
                && !declared.uses.integer_code_read;
            dense_ok.then_some(CpuBinding::Dense)
        } else if operand_norm {
            matches!(base, None | Some(CpuBinding::Weights)).then_some(CpuBinding::Weights)
        } else {
            base
        }
    }

    /// Whether any expression or condition of the implementation reads
    /// `device.NAME`.
    fn reads_device(&self) -> bool {
        // Both visitors collect into one list.
        let reads = std::cell::RefCell::new(Vec::new());
        self.visit(
            &mut |expression: &NativeNatExpr| expression.device_reads(&mut reads.borrow_mut()),
            &mut |condition: &NativeCondition| condition.device_reads(&mut reads.borrow_mut()),
        );
        !reads.into_inner().is_empty()
    }

    /// Visit every expression and condition the implementation holds, its
    /// parameters' defaults among them: the fields [`Self::mapped`] maps.
    fn visit(
        &self,
        expression: &mut impl FnMut(&NativeNatExpr),
        condition: &mut impl FnMut(&NativeCondition),
    ) {
        fn parameter(
            parameter: &NativeParameter,
            expression: &mut dyn FnMut(&NativeNatExpr),
            condition: &mut dyn FnMut(&NativeCondition),
        ) {
            for choice in std::iter::once(&parameter.default).chain(parameter.reference.iter()) {
                match choice {
                    NativeDefault::Value(value) => expression(value),
                    NativeDefault::Least(bound) | NativeDefault::Greatest(bound) => condition(bound),
                }
            }
        }
        for declared in &self.params {
            parameter(declared, &mut *expression, &mut *condition);
        }
        self.constraint.iter().for_each(&mut *condition);
        for scratch in &self.scratch {
            expression(&scratch.bytes);
            scratch.when.iter().for_each(&mut *condition);
            if let Some(NativeOperand::Formed { pairs, formed, recipe, .. }) = &scratch.operand {
                condition(pairs);
                condition(formed);
                expression(recipe);
            }
        }
        for launch in &self.launches {
            for declared in &launch.params {
                parameter(declared, &mut *expression, &mut *condition);
            }
            launch.when.iter().for_each(&mut *condition);
            launch.groups.iter().for_each(&mut *expression);
            launch.group_extent.iter().for_each(&mut *expression);
            expression(&launch.shared_bytes);
        }
        if let Some(repeat) = &self.repeat {
            expression(&repeat.count);
        }
        for operand in self.formation.iter().flat_map(|formation| &formation.operands) {
            expression(&operand.rows);
            expression(&operand.width);
            expression(&operand.groups);
        }
    }

    /// The implementation with every expression and condition it holds,
    /// its parameters' defaults among them, replaced by its image.
    fn mapped(
        &self,
        expression: &impl Fn(&NativeNatExpr) -> NativeNatExpr,
        condition: &impl Fn(&NativeCondition) -> NativeCondition,
    ) -> Self {
        let parameter = |parameter: &NativeParameter| NativeParameter {
            default: parameter.default.mapped(expression, condition),
            reference: parameter.reference.as_ref().map(|r| r.mapped(expression, condition)),
            ..parameter.clone()
        };
        Self {
            params: self.params.iter().map(parameter).collect(),
            constraint: self.constraint.as_ref().map(condition),
            scratch: self
                .scratch
                .iter()
                .map(|scratch| NativeScratch {
                    bytes: expression(&scratch.bytes),
                    when: scratch.when.as_ref().map(condition),
                    operand: scratch.operand.as_ref().map(|operand| match operand {
                        NativeOperand::Formed { parameter, formation, pairs, rows, norm, formed, recipe } => {
                            NativeOperand::Formed {
                                parameter: *parameter,
                                formation: *formation,
                                pairs: condition(pairs),
                                rows: *rows,
                                norm: *norm,
                                formed: condition(formed),
                                recipe: expression(recipe),
                            }
                        }
                        NativeOperand::Emitted { result, rows, norm } => {
                            NativeOperand::Emitted { result: *result, rows: *rows, norm: *norm }
                        }
                    }),
                    ..scratch.clone()
                })
                .collect(),
            launches: self
                .launches
                .iter()
                .map(|launch| NativeLaunch {
                    params: launch.params.iter().map(parameter).collect(),
                    when: launch.when.as_ref().map(condition),
                    groups: launch.groups.each_ref().map(expression),
                    group_extent: launch.group_extent.each_ref().map(expression),
                    shared_bytes: expression(&launch.shared_bytes),
                    ..launch.clone()
                })
                .collect(),
            repeat: self.repeat.as_ref().map(|repeat| NativeRepeat {
                count: expression(&repeat.count),
                ..repeat.clone()
            }),
            formation: self.formation.as_ref().map(|formation| NativeFormation {
                operands: formation
                    .operands
                    .iter()
                    .map(|operand| NativeFormedOperand {
                        rows: expression(&operand.rows),
                        width: expression(&operand.width),
                        groups: expression(&operand.groups),
                        ..operand.clone()
                    })
                    .collect(),
                ..formation.clone()
            }),
            ..self.clone()
        }
    }

    /// The element reads of every expression of the implementation, each
    /// once, in order.
    fn element_reads(&self) -> Vec<(String, ElementQuery)> {
        let reads = std::cell::RefCell::new(std::collections::BTreeSet::new());
        self.at_codes(&|element: &str, query: ElementQuery| {
            reads.borrow_mut().insert((element.to_owned(), query));
            0
        });
        reads.into_inner().into_iter().collect()
    }

    /// Whether the configurations of the implementation are those of every
    /// formation of it on every device: its `where` reads no element, as it
    /// does once instantiated at its bindings ([`Self::at_elements`]), and no
    /// device property, as it does once bound on a device
    /// ([`Self::at_device`]). Otherwise which configurations are admissible
    /// depends on the bindings or the device, and enumerating or validating
    /// them is `Unbound`.
    fn enumerable(&self) -> Result<(), NativeSpecializationError> {
        let Some(constraint) = &self.constraint else {
            return Ok(());
        };
        if let Some((element, query)) = constraint.element_read() {
            return Err(NativeSpecializationError::Unbound(query.spelled(element)));
        }
        let mut devices = Vec::new();
        constraint.device_reads(&mut devices);
        match devices.first() {
            None => Ok(()),
            Some(name) => Err(NativeSpecializationError::Unbound(format!("device.{name}"))),
        }
    }

    /// The implementation with every element read replaced by
    /// `code(W, query)`.
    fn at_codes(&self, code: &impl Fn(&str, ElementQuery) -> u64) -> Self {
        self.mapped(
            &|expression: &NativeNatExpr| expression.at_elements(&code),
            &|condition: &NativeCondition| condition.at_elements(&code),
        )
    }

    /// The launch ordinals of one call in dispatch order when its repeat
    /// block runs `rounds` times.
    pub fn dispatch_order(&self, rounds: u64) -> impl Iterator<Item = usize> + '_ {
        let (first, end) = self.repeat.as_ref().map_or((0, 0), |repeat| {
            (repeat.first, repeat.first + repeat.launches)
        });
        (0..first)
            .chain((0..rounds).flat_map(move |_| first..end))
            .chain(end..self.launches.len())
    }

    /// Total launches dispatched by one call when its repeat block runs
    /// `rounds` times and `is_active(i)` identifies which static launch
    /// ordinals are active (`dispatch_order(rounds).filter(is_active).count()`).
    pub fn dispatch_count(&self, rounds: u64, is_active: impl Fn(usize) -> bool) -> u64 {
        let (first, end) = self.repeat.as_ref().map_or((0, 0), |repeat| {
            (repeat.first, repeat.first + repeat.launches)
        });
        let before = (0..first).filter(|&i| is_active(i)).count() as u64;
        let body = (first..end).filter(|&i| is_active(i)).count() as u64;
        let after = (end..self.launches.len()).filter(|&i| is_active(i)).count() as u64;
        before
            .checked_add(body.checked_mul(rounds).expect("repeat launch count fits u64"))
            .and_then(|n| n.checked_add(after))
            .expect("dispatch launch count fits u64")
    }
}

/// A native tensor port bound through a table of its records' device
/// addresses: a tensor parameter by name, or a tensor result by its result
/// ordinal.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RecordPort {
    Parameter(String),
    Result(u32),
}

/// The dense element types a build-time compiled native form binds one
/// element parameter to.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeElementCoverage {
    pub parameter: String,
    pub dtypes: Vec<DType>,
}

impl NativeElementCoverage {
    /// The coverage of an element parameter a CPU form stores when its
    /// declaration lists none: the floating element types.
    pub const DEFAULT: [DType; 3] = [DType::F32, DType::BF16, DType::F16];
}

/// A tuning parameter with its finite domain and its default.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeParameter {
    pub name: String,
    /// Its value changes generated kernel code and must be fixed when that
    /// launch's function is formed: the source reads it as a template
    /// parameter. Derived from the source when the module is checked
    /// ([`crate::native_source::derive_codes`]), never declared.
    pub code: bool,
    /// The parameter changes the arithmetic order of a row's result. Other
    /// parameters must produce bit-identical results across their values.
    pub arithmetic: bool,
    /// Its values select structurally different algorithms (for example a
    /// vector or a matrix form), whose best settings of the other parameters
    /// are unrelated: tuning searches each form from a start of its own.
    pub form: bool,
    pub values: Vec<u64>,
    pub default: NativeDefault,
    /// Optional numerical-validation oracle value. Declarations only permit
    /// `reference` on `arithmetic` parameters, and [`OnDevice::with_defaults_at`]
    /// also materializes it on dependent parameters whose resolved reference
    /// differs from their resolved default. When `None`, `default` is also the
    /// validation reference.
    pub reference: Option<NativeDefault>,
    pub role: NativeParameterRole,
}

impl NativeParameter {
    /// Narrow this parameter's domain to the single value `value`, updating
    /// both its default and its optional validation reference so neither can
    /// stay outside its listed values.
    pub fn fix(&mut self, value: u64) {
        self.values = vec![value];
        self.default = NativeDefault::Value(NativeNatExpr::Constant(value));
        self.reference = None;
    }
}

/// How a parameter's default is chosen, over the static dimensions (the
/// device's properties are substituted first, [`NativeImplementation::at_device`]).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NativeDefault {
    /// `default EXPR`: its value, which must be one of the listed values.
    Value(NativeNatExpr),
    /// `default least where CONDITION`: the least listed value at which the
    /// condition holds, the parameter reading as that value.
    Least(NativeCondition),
    /// `default greatest where CONDITION`: the greatest such value.
    Greatest(NativeCondition),
}

impl NativeDefault {
    /// The default of parameter `name` over `values` at the static
    /// dimensions `dimension` supplies and the already-chosen earlier
    /// parameters `prior` supplies.
    pub(crate) fn value(
        &self,
        name: &str,
        values: &[u64],
        dimension: &impl Fn(&str) -> Option<u64>,
        prior: &impl Fn(&str) -> Option<u64>,
    ) -> Result<u64, NativeSpecializationError> {
        self.chosen(name, values, dimension, prior).map_err(|reason| NativeSpecializationError::Default {
            parameter: name.to_owned(),
            reason,
        })
    }

    /// [`Self::value`], failing with the reason the default has no value.
    fn chosen(
        &self,
        name: &str,
        values: &[u64],
        dimension: &impl Fn(&str) -> Option<u64>,
        prior: &impl Fn(&str) -> Option<u64>,
    ) -> Result<u64, String> {
        match self {
            Self::Value(expression) => {
                let value =
                    expression.evaluate(dimension, prior).map_err(|error| error.to_string())?;
                if values.contains(&value) {
                    Ok(value)
                } else {
                    Err(format!("its value {value} is not a listed value"))
                }
            }
            Self::Least(condition) | Self::Greatest(condition) => {
                for value in self.order(values) {
                    let parameter = |read: &str| {
                        if read == name {
                            Some(value)
                        } else {
                            prior(read)
                        }
                    };
                    if condition.holds(dimension, &parameter).map_err(|error| error.to_string())? {
                        return Ok(value);
                    }
                }
                Err("no listed value satisfies its condition".to_owned())
            }
        }
    }

    /// The listed values in the order `least` or `greatest` tries them.
    fn order(&self, values: &[u64]) -> Vec<u64> {
        let mut order = values.to_vec();
        order.sort_unstable();
        if matches!(self, Self::Greatest(_)) {
            order.reverse();
        }
        order
    }

    /// Check, as the module is checked, that a default reading no
    /// dimension and no element has a value on every device of `backend`,
    /// whose properties it may read: at both values of every `Support` it
    /// reads, and at every whole number of every `Count`. With no `Count`
    /// read it is evaluated at each assignment of its `Support`s, as a
    /// device evaluates it. A `Count` has too many values to evaluate at
    /// each, so a default reading one is bounded over all of them instead:
    /// `default EXPR` holds when every value within its bounds is listed;
    /// `least`/`greatest` when, in the order it tries them, some listed value
    /// satisfies its condition on every device and each value before it
    /// evaluates on every device. Both are sufficient, not necessary: a
    /// refused default is stated so that its bounds show its value, such as
    /// a `least where` with a listed value that always holds. Any earlier
    /// parameters the default reads (`prior`) are checked at every value of
    /// their declared domains.
    pub(crate) fn on_every_device(
        &self,
        name: &str,
        values: &[u64],
        backend: BackendName,
        prior: &[(&str, &[u64])],
    ) -> Result<(), NativeSpecializationError> {
        use crate::device::{provided, PropertyKind};
        let mut reads = Vec::new();
        let mut read_params = Vec::new();
        match self {
            Self::Value(expression) => {
                expression.device_reads(&mut reads);
                expression.parameters(&mut read_params);
            }
            Self::Least(condition) | Self::Greatest(condition) => {
                condition.device_reads(&mut reads);
                condition.parameters(&mut read_params);
            }
        }
        read_params.retain(|param| param != name);
        read_params.sort();
        read_params.dedup();
        let mut combinations: Vec<Vec<(&str, u64)>> = vec![Vec::new()];
        for &(pname, pvals) in prior {
            if !read_params.iter().any(|read| read == pname) {
                continue;
            }
            let mut next = Vec::with_capacity(combinations.len() * pvals.len());
            for combo in &combinations {
                for &v in pvals {
                    let mut extended = combo.clone();
                    extended.push((pname, v));
                    next.push(extended);
                }
            }
            combinations = next;
        }
        let (supports, counts): (Vec<String>, Vec<String>) = reads.into_iter().partition(|read| {
            match provided(backend, read) {
                Some(PropertyKind::Support) => true,
                Some(PropertyKind::Count) => false,
                other => unreachable!("the checker admits `device.{read}` of {backend:?} as {other:?}"),
            }
        });
        // A `Count` stands as a dimension of its own name, ranging over
        // every whole number: the default reads no other dimension.
        let every = |read: &str| counts.iter().any(|count| count == read).then_some((0, u64::MAX));
        for combo in &combinations {
            let prior_value = |read: &str| combo.iter().find(|(p, _)| *p == read).map(|(_, v)| *v);
            let prior_bounds = |read: &str| prior_value(read).map(|v| (v, v));
            let parameter = |value: u64| {
                move |read: &str| {
                    if read == name {
                        Some((value, value))
                    } else {
                        prior_bounds(read)
                    }
                }
            };
            for assignment in 0u64..1 << supports.len() {
                let support = |read: &str| {
                    supports.iter().position(|support| support == read).map(|bit| assignment >> bit & 1)
                };
                let read = |read: &str| {
                    support(read).map_or_else(|| NativeNatExpr::Dimension(read.to_owned()), NativeNatExpr::Constant)
                };
                let default = self.mapped(&|expression| expression.with_device(&read), &|condition| {
                    condition.with_device(&read)
                });
                let failed = |reason: String| NativeSpecializationError::Default {
                    parameter: name.to_owned(),
                    reason: if supports.is_empty() {
                        reason
                    } else {
                        let device = supports
                            .iter()
                            .map(|read| format!("device.{read} = {}", support(read).unwrap()))
                            .collect::<Vec<_>>()
                            .join(", ");
                        format!("on a device where {device}: {reason}")
                    },
                };
                if counts.is_empty() {
                    default.chosen(name, values, &|_| None, &prior_value).map_err(failed)?;
                    continue;
                }
                match &default {
                    Self::Value(expression) => {
                        let (low, high) = expression
                            .bounds(&every, &prior_bounds)
                            .ok_or_else(|| failed("it may fail to evaluate on some device".to_owned()))?;
                        if let Some(unlisted) = (low..=high).find(|value| !values.contains(value)) {
                            return Err(failed(format!(
                                "on some device it may be {unlisted}, which is not a listed value"
                            )));
                        }
                    }
                    Self::Least(condition) | Self::Greatest(condition) => {
                        let mut satisfied = false;
                        for value in self.order(values) {
                            match condition.bounded(&every, &parameter(value)) {
                                NativeBounded::Always(true) => {
                                    satisfied = true;
                                    break;
                                }
                                NativeBounded::Fallible => {
                                    return Err(failed(format!(
                                        "its condition may fail to evaluate on some device at {value}"
                                    )));
                                }
                                NativeBounded::Always(false) | NativeBounded::Infallible => {}
                            }
                        }
                        if !satisfied {
                            return Err(failed(
                                "no listed value satisfies its condition on every device".to_owned(),
                            ));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// The default with its expression or condition replaced by its image.
    fn mapped(
        &self,
        expression: &impl Fn(&NativeNatExpr) -> NativeNatExpr,
        condition: &impl Fn(&NativeCondition) -> NativeCondition,
    ) -> Self {
        match self {
            Self::Value(value) => Self::Value(expression(value)),
            Self::Least(least) => Self::Least(condition(least)),
            Self::Greatest(greatest) => Self::Greatest(condition(greatest)),
        }
    }
}

/// What a native tuning parameter chooses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NativeParameterRole {
    /// Declared in the `params` clause; the implementation's source and
    /// launch geometry read it.
    Declared,
    /// Seismic-owned, on CPU devices: how many pool participants claim the
    /// work items of launch `launch`. `0` is every participant.
    Workers { launch: u32 },
    /// Seismic-owned, on CPU devices: the instruction-set tier the
    /// implementation runs at. `0` is the device's detected tier; `t` is the
    /// tier of stable id `t` (`seismic_cpu_tiers::Tier::id`).
    Tier,
}

impl NativeParameter {
    /// The Seismic-owned parameters a CPU device adds to an implementation
    /// with `launches` launches: one participant count per launch (every
    /// participant, then each power of two below `participants`), then the
    /// tier (the detected one, then each tier in `lower`, by its stable id).
    /// Their names contain `.`, which no
    /// declared parameter name can.
    pub fn cpu_parameters(
        launches: usize,
        participants: usize,
        lower: &[seismic_cpu_tiers::Tier],
    ) -> Vec<NativeParameter> {
        let counts = std::iter::once(0)
            .chain(
                (0..)
                    .map(|power| 1u64 << power)
                    .take_while(|count| *count < participants as u64),
            )
            .collect::<Vec<_>>();
        let tiers = std::iter::once(0)
            .chain(lower.iter().map(|tier| tier.id()))
            .collect();
        (0..launches)
            .map(|launch| NativeParameter {
                name: format!("cpu.workers.{launch}"),
                code: false,
                arithmetic: false,
                form: false,
                values: counts.clone(),
                default: NativeDefault::Value(NativeNatExpr::Constant(0)),
                reference: None,
                role: NativeParameterRole::Workers {
                    launch: launch as u32,
                },
            })
            .chain(std::iter::once(NativeParameter {
                name: "cpu.tier".to_owned(),
                code: false,
                arithmetic: false,
                form: false,
                values: tiers,
                default: NativeDefault::Value(NativeNatExpr::Constant(0)),
                reference: None,
                role: NativeParameterRole::Tier,
            }))
            .collect()
    }
}

/// A boolean formula over native natural-number expressions: a native
/// `where` or `when` condition.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NativeCondition {
    Compare {
        comparison: CmpOp,
        left: NativeNatExpr,
        right: NativeNatExpr,
    },
    And(Box<Self>, Box<Self>),
    Or(Box<Self>, Box<Self>),
}

/// Call-private device memory of one native call.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeScratch {
    pub name: String,
    pub bytes: NativeNatExpr,
    /// Arrival counters, placed apart from every other buffer: zero when a
    /// launch starts, restored to zero by the call's kernels before it ends
    /// (so one zeroed region serves every call and graph that uses it). One
    /// word is the exception: a resident launch's barrier's give-up word
    /// (`registry::RESIDENT_GIVE_UP_BYTE`) stays set once a wait gave up,
    /// and the device is lost to its load.
    pub sync: bool,
    /// The buffer is sized by `bytes` only when this holds; otherwise it
    /// keeps its ABI slot at the minimum charge and `bytes` is not
    /// evaluated. `None` is always active.
    pub when: Option<NativeCondition>,
    /// The buffer holds one form of an operand of the call
    /// (`NativeOperand`): the Q8 blocks of activation rows a CPU projection
    /// multiplies, or their formed F32 rows, which the producer of those
    /// rows may write in its epilogue. `None` for every other buffer.
    pub operand: Option<NativeOperand>,
    /// The result whose emitted operand the buffer serves (a producer's
    /// `for emits` buffers: its `Emitted` forms and their arrival counters
    /// alike). A call that emits no operand of it, which no graph pairs,
    /// reads only its word and leaves these buffers unread. `None` for every
    /// other buffer.
    pub emission: Option<u32>,
}

/// An operand buffer (`projection quantized for cpu`'s `operand` buffers, a
/// consumer's `operand rows`): one form of the activation operand of a
/// tensor, formed once: its Q8 blocks, or (`rows`) its formed F32 rows, which
/// exact products and NVFP4-free weights read. A graph places a consumer's
/// buffer where the producer of its tensor emits that form, so the
/// producer's epilogue writes it and the consumer reads it; the consumer
/// forms it itself in a standalone call, where its tensor has no producer
/// that emits it, and where `pairs` does not hold.
///
/// A consumer's operand is every form its formation writes: the Q8 blocks
/// where `formed` holds (`INT8 == 1`), and its rows, always, which take the
/// operand recipe `recipe` (`OperandRecipe::code`). A producer writes the
/// forms a graph pairs it with, each as the consumer's formation would: the
/// rows (`form_input` under the norm, else the stored values staged), the Q8
/// blocks quantized from them, then the operand recipe applied to the rows.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NativeOperand {
    /// The operand of tensor parameter `parameter` (its ordinal in the
    /// entry's parameters), which launch `formation` (its ordinal) forms,
    /// with the rows of every other buffer it reads, under `norm` where its
    /// rows are normalized. The launch is left out where the graph pairs
    /// every operand form it writes with an emitting producer under the same
    /// norm and `pairs` holds of each: the call then reads only the operands,
    /// in the producer's layout. The launch writes this form only where
    /// `formed` holds; a rows form's rows are transformed under `recipe`
    /// (`OperandRecipe::code`, 0 for a Q8 form).
    Formed {
        parameter: u32,
        formation: u32,
        pairs: NativeCondition,
        rows: bool,
        norm: Option<NativeOperandNorm>,
        formed: NativeCondition,
        recipe: NativeNatExpr,
    },
    /// The operand of result `result` (the buffer's `emission`), which the
    /// call's launches write: its Q8 blocks, or its rows, formed under `norm`
    /// where it has one, else the result's stored values.
    Emitted { result: u32, rows: bool, norm: Option<NativeOperandNorm> },
}

/// The norm an operand's rows are formed under: the entry's norm weight
/// port (`weight`) and epsilon scalar (`epsilon`), by parameter ordinal. A
/// producer's operand stands for a consumer's only where both are bound to
/// the same weight and epsilon.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeOperandNorm {
    pub weight: u32,
    pub epsilon: u32,
}

/// One ordered dispatch of a native call.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeLaunch {
    /// Kernel function name in the native source.
    pub kernel: String,
    /// Parameters scoped to this launch. Another launch may reuse a name.
    pub params: Vec<NativeParameter>,
    /// Entry parameters used by this kernel beyond its launch expressions.
    pub reads: Vec<String>,
    /// The launch of this native that computes each of this launch's rows
    /// alone (`alike`), by ordinal: the launch's rows do not depend on how
    /// many rows its call carries. `None` for every other launch, the
    /// one-row launch included.
    pub alike: Option<usize>,
    /// The launch is a staging pass (`staging`): it forms operands another
    /// launch reads and computes no row's result, so no row count's choice of
    /// it makes it a row class.
    pub staging: bool,
    /// The launch runs only when this holds; an inactive launch is not
    /// encoded, not limit-checked, and its geometry is not evaluated. It
    /// keeps its ordinal. `None` is always active.
    pub when: Option<NativeCondition>,
    /// Number of groups on each axis; with `grid`, the most the grid holds.
    pub groups: [NativeNatExpr; 3],
    /// The three `i32` group counts the launch dispatches, written by an
    /// earlier launch and read when this one runs. It is a read like any
    /// other, so the launch is ordered after its writer. Nothing gates a
    /// written grid's launch on its words: an empty grid runs nothing by
    /// itself where it is dispatched indirectly (Metal, Vulkan) or read as
    /// the launch runs (the CPU), and on CUDA, which loops over it with the
    /// device's resident blocks, costs about what any launch does, which a
    /// conditional graph node would cost more than on every replay (on an
    /// RTX 3090, an empty grid 0.7 us at one block and 1.3 us at 656 blocks
    /// of 256 threads, a conditional node holding its launch
    /// 7.4 us, and 112 KiB more of an instantiated graph).
    pub grid: Option<LaunchGrid>,
    /// The launch conditions it is encoded under (`if (w)`, `unless (w)`),
    /// a conjunction of distinct host-written words: encoded while every
    /// one holds.
    pub conditions: Vec<LaunchCondition>,
    /// Participants of one group on each axis.
    pub group_extent: [NativeNatExpr; 3],
    /// Dynamic group-shared memory in bytes.
    pub shared_bytes: NativeNatExpr,
    /// A resident launch's barrier: its grid is `RESIDENT` (the backend's
    /// co-resident threadgroups for the formed pipeline, at most `groups`'
    /// first axis), never an expression; `None` dispatches `groups`.
    pub resident: Option<ResidentLaunch>,
}

/// A resident launch (`launch K resident (BARRIER)`): every threadgroup of
/// its one-axis grid is co-resident (`BackendName::resident_launches`), so they meet
/// at grid barriers, held at the start of the `sync` scratch buffer
/// `barrier` (`registry::RESIDENT_BARRIER_BYTES`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidentLaunch {
    pub barrier: String,
}

/// Where a launch's written grid lives.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LaunchGrid {
    /// An entry tensor parameter (`&tensor[3] i32`): an earlier call wrote
    /// it.
    Parameter(String),
    /// A 12-byte scratch buffer of the implementation: an earlier launch of
    /// the same call wrote it.
    Scratch(String),
}

/// A launch's condition: word `index` of an entry tensor parameter
/// `word` (`&tensor[N] i32`, `index` < N, checked as the program forms),
/// written by the host between submissions and read when the run is
/// encoded; under the other value the launch is not encoded at all, so it
/// costs nothing, not even a dispatch.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaunchCondition {
    pub word: String,
    pub index: u64,
    pub encoded: Encoded,
}

/// The value of a launch condition's word the launch is encoded under.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Encoded {
    /// `if (w)`: while the word is nonzero.
    WhileSet,
    /// `unless (w)`: while the word is zero.
    WhileClear,
}

impl Encoded {
    /// Its clause's keyword.
    pub fn keyword(self) -> &'static str {
        match self {
            Encoded::WhileSet => "if",
            Encoded::WhileClear => "unless",
        }
    }

    /// Whether a launch under this condition is encoded while its word is
    /// `word`.
    pub fn encodes(self, word: u32) -> bool {
        (word != 0) == (self == Encoded::WhileSet)
    }
}

/// A module constant function (`const NAME(P, ..) = EXPR`): its body reads
/// its parameters and nothing else but literals, so it has a value wherever
/// its arguments do. A call of it in any expression of the module is its
/// body at the call's arguments, and a native reads it as a preprocessor
/// macro of every dialect (`SEISMIC_CONST_NAME(..)`), which substitutes each
/// argument where its parameter is read and leaves each operation to the
/// native's own arithmetic. So it is made only by [`Self::new`] (the
/// checker's and the bundle decode's), which admits a body only where that
/// substitution means what the declarations and the host compute: each
/// parameter read at most once (an argument is evaluated once), and only the
/// operations every dialect spells and types alike ([`ConstantBody`]).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "ConstantFunctionParts")]
pub struct ConstantFunction {
    name: String,
    parameters: Vec<String>,
    body: ConstantBody,
}

/// A constant function's body: integers, its parameters' reads and the
/// operations every dialect's arithmetic has one meaning of over any
/// integer types. `ceil_div` (whose divisor its expansion reads twice),
/// `min` and `max` (which a Metal integer call needs both arguments of one
/// type for) have no representation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConstantBody {
    Constant(u64),
    Parameter(String),
    Add(Box<Self>, Box<Self>),
    Sub(Box<Self>, Box<Self>),
    Mul(Box<Self>, Box<Self>),
    Div(Box<Self>, Box<Self>),
    Rem(Box<Self>, Box<Self>),
}

impl ConstantBody {
    /// The body in the native integer language, each parameter read a
    /// [`NativeNatExpr::Dimension`], as a host evaluates and renders it.
    pub fn nat(&self) -> NativeNatExpr {
        let binary = |left: &Self, right: &Self, make: fn(Box<NativeNatExpr>, Box<NativeNatExpr>) -> NativeNatExpr| {
            make(Box::new(left.nat()), Box::new(right.nat()))
        };
        match self {
            Self::Constant(value) => NativeNatExpr::Constant(*value),
            Self::Parameter(name) => NativeNatExpr::Dimension(name.clone()),
            Self::Add(left, right) => binary(left, right, NativeNatExpr::Add),
            Self::Sub(left, right) => binary(left, right, NativeNatExpr::Sub),
            Self::Mul(left, right) => binary(left, right, NativeNatExpr::Mul),
            Self::Div(left, right) => binary(left, right, NativeNatExpr::Div),
            Self::Rem(left, right) => binary(left, right, NativeNatExpr::Rem),
        }
    }

    /// Each parameter read, in order, as often as it is read.
    fn reads<'a>(&'a self, out: &mut Vec<&'a str>) {
        match self {
            Self::Constant(_) => {}
            Self::Parameter(name) => out.push(name),
            Self::Add(left, right)
            | Self::Sub(left, right)
            | Self::Mul(left, right)
            | Self::Div(left, right)
            | Self::Rem(left, right) => {
                left.reads(out);
                right.reads(out);
            }
        }
    }
}

/// [`ConstantFunction`] as a bundle stores it, admitted by
/// [`ConstantFunction::new`].
#[derive(Deserialize)]
struct ConstantFunctionParts {
    name: String,
    parameters: Vec<String>,
    body: ConstantBody,
}

impl TryFrom<ConstantFunctionParts> for ConstantFunction {
    type Error = String;

    fn try_from(parts: ConstantFunctionParts) -> Result<Self, String> {
        Self::new(parts.name, parts.parameters, parts.body)
    }
}

impl ConstantFunction {
    /// Function `name` of `parameters` (each named once) and `body`, which
    /// reads only those parameters, each at most once.
    pub fn new(name: String, parameters: Vec<String>, body: ConstantBody) -> Result<Self, String> {
        for (at, parameter) in parameters.iter().enumerate() {
            if parameters[..at].contains(parameter) {
                return Err(format!("`{parameter}` is a parameter of `{name}` twice"));
            }
        }
        let mut reads = Vec::new();
        body.reads(&mut reads);
        for (at, read) in reads.iter().enumerate() {
            if !parameters.iter().any(|parameter| parameter == read) {
                return Err(format!("`{name}` reads `{read}`, which is none of its parameters"));
            }
            if reads[..at].contains(read) {
                return Err(format!(
                    "`{name}` reads its parameter `{read}` twice: a native's macro would evaluate its argument twice"
                ));
            }
        }
        Ok(Self { name, parameters, body })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn parameters(&self) -> &[String] {
        &self.parameters
    }

    pub fn body(&self) -> &ConstantBody {
        &self.body
    }
}

/// Closed integer language used by native declarations.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NativeNatExpr {
    Constant(u64),
    Dimension(String),
    Parameter(String),
    /// `query` of the representation element parameter `W` is bound to
    /// (`operands(W)`, `form(W, NAME)`, `packed(W)`, `dense_bytes(W)`, `unit_columns(W)`, `axis(W, NAME)`, `row_bytes(W, PART, VALUES)`). It has a value only in an
    /// implementation instantiated at its bindings
    /// ([`NativeImplementation::at_elements`]).
    Element(String, ElementQuery),
    /// `device.NAME`: a property the implementation's backend provides
    /// ([`crate::device::provided`]). It has a value only in an
    /// implementation instantiated on a device
    /// ([`NativeImplementation::at_device`]).
    Device(String),
    Add(Box<Self>, Box<Self>),
    Sub(Box<Self>, Box<Self>),
    Mul(Box<Self>, Box<Self>),
    Div(Box<Self>, Box<Self>),
    Rem(Box<Self>, Box<Self>),
    CeilDiv(Box<Self>, Box<Self>),
    Min(Box<Self>, Box<Self>),
    Max(Box<Self>, Box<Self>),
}

/// What a native expression reads of the representation an element
/// parameter is bound to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ElementQuery {
    /// `operands(W)`: the operand recipe code
    /// ([`crate::registry::OperandRecipe::code`]).
    Operands,
    /// `form(W, NAME)`: the admitted value of the implementation backend's
    /// form NAME ([`crate::forms::Form::of`]).
    Form(crate::forms::Form),
    /// `unit_columns(W)`: the columns of a unit of the code planes' words of
    /// a conversion into packed `W`, which a converter places together
    /// ([`crate::repack::conversion_unit_columns`]). The checker admits it
    /// only over an entry's conversion destination (`repack[U = W]`). It has
    /// a value only where `W` is bound to a packed destination: a dense
    /// destination (the element cast `repack` forms between dense floats)
    /// has none, and an implementation reading it does not form there.
    UnitColumns,
    /// `packed(W)`: 1 where `W` is a packed representation (a packet or row
    /// layout), else 0 (dense or external).
    Packed,
    /// `dense_bytes(W)`: the bytes of one element where `W` is a dense
    /// dtype, else 0 (packed or external).
    DenseBytes,
    /// `axis(W, NAME)`: the value of decode axis NAME of `W`'s packed rows,
    /// as the native ABI renders it (`SEISMIC_AXIS_<NAME>`,
    /// [`crate::producers::Weight::value`]), 0 for other storage.
    Axis(#[serde(with = "axis_name")] crate::producers::Axis),
    /// `row_bytes(W, PART, VALUES)`: per row, the bytes of `VALUES` values
    /// in `W`'s code-bearing or coefficient-bearing planes
    /// ([`crate::registry::PackedRowLayout::row_bytes`]), 0 for other
    /// storage.
    RowBytes(crate::registry::RowPart, u64),
    /// `dense_kind(W)`: a stable integer identifying `W`'s dense
    /// [`crate::types::DType`] (`F16 = 1`, `BF16 = 2`, `F32 = 3`, `I32 = 4`,
    /// `U32 = 5`, `Bool = 6`, `U64 = 7`), else 0 (packed or external).
    DenseKind,
}

/// An axis as a bundle records it: by its ABI name.
mod axis_name {
    use crate::producers::Axis;

    pub fn serialize<S: serde::Serializer>(axis: &Axis, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(axis.name())
    }

    pub fn deserialize<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<Axis, D::Error> {
        let name = <String as serde::Deserialize>::deserialize(deserializer)?;
        Axis::named(&name).ok_or_else(|| serde::de::Error::custom(format!("no decode axis `{name}`")))
    }
}

impl ElementQuery {
    /// The query's value for `representation`; `unit_columns` has none for
    /// a representation no conversion packs into.
    pub fn of(self, representation: RepresentationId) -> Option<u64> {
        let info = registry::representation_info(representation);
        match self {
            Self::Operands => Some(info.operands.code()),
            Self::Form(form) => Some(u64::from(form.of(representation))),
            Self::UnitColumns => registry::representation_conversions()
                .iter()
                .find(|conversion| conversion.destination == representation)
                .map(|conversion| {
                    u64::from(crate::repack::conversion_unit_columns(conversion.destination_layout))
                }),
            Self::Packed => Some(u64::from(matches!(
                info.kind,
                registry::RepresentationKind::Packed(_) | registry::RepresentationKind::PackedRows(_)
            ))),
            Self::DenseBytes => Some(match info.kind {
                registry::RepresentationKind::Dense(dtype) => u64::from(dtype.bytes()),
                _ => 0,
            }),
            Self::DenseKind => Some(match info.kind {
                registry::RepresentationKind::Dense(dtype) => match dtype {
                    crate::types::DType::F16 => 1,
                    crate::types::DType::BF16 => 2,
                    crate::types::DType::F32 => 3,
                    crate::types::DType::I32 => 4,
                    crate::types::DType::U32 => 5,
                    crate::types::DType::Bool => 6,
                    crate::types::DType::U64 => 7,
                },
                _ => 0,
            }),
            Self::Axis(axis) => Some(crate::producers::Weight::of(info).map_or(0, |weight| {
                u64::try_from(weight.value(axis).number()).expect("a decode axis is a natural number")
            })),
            Self::RowBytes(part, values) => Some(match &info.kind {
                registry::RepresentationKind::PackedRows(rows) => rows.row_bytes(part, values),
                _ => 0,
            }),
        }
    }

    /// The query as a declaration spells it over element parameter `element`.
    fn spelled(self, element: &str) -> String {
        match self {
            Self::Operands => format!("operands({element})"),
            Self::Form(form) => format!("form({element}, {})", form.name()),
            Self::UnitColumns => format!("unit_columns({element})"),
            Self::Packed => format!("packed({element})"),
            Self::DenseBytes => format!("dense_bytes({element})"),
            Self::DenseKind => format!("dense_kind({element})"),
            Self::Axis(axis) => format!("axis({element}, {})", axis.name()),
            Self::RowBytes(part, values) => format!("row_bytes({element}, {}, {values})", part.name()),
        }
    }
}

/// What a native condition is over ranges of the names it reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeBounded {
    /// It evaluates to this value at every assignment within the ranges.
    Always(bool),
    /// It evaluates, to either value, at every assignment within the ranges.
    Infallible,
    /// It may fail to evaluate at some assignment within the ranges.
    Fallible,
}

/// A native expression could not be evaluated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NativeEvalError {
    /// A name has no value in the evaluation environment.
    Unbound(String),
    /// Overflow, underflow, or division by zero.
    Arithmetic,
}

impl std::fmt::Display for NativeEvalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unbound(name) => write!(f, "native expression name `{name}` has no value"),
            Self::Arithmetic => {
                f.write_str("native expression overflowed, underflowed, or divided by zero")
            }
        }
    }
}

impl NativeNatExpr {
    /// The expression with every element read replaced by `code(W, query)`.
    fn at_elements(&self, code: &impl Fn(&str, ElementQuery) -> u64) -> Self {
        let binary = |left: &Self, right: &Self, make: fn(Box<Self>, Box<Self>) -> Self| {
            make(Box::new(left.at_elements(code)), Box::new(right.at_elements(code)))
        };
        match self {
            Self::Element(element, query) => Self::Constant(code(element, *query)),
            Self::Constant(_) | Self::Dimension(_) | Self::Parameter(_) | Self::Device(_) => {
                self.clone()
            }
            Self::Add(left, right) => binary(left, right, Self::Add),
            Self::Sub(left, right) => binary(left, right, Self::Sub),
            Self::Mul(left, right) => binary(left, right, Self::Mul),
            Self::Div(left, right) => binary(left, right, Self::Div),
            Self::Rem(left, right) => binary(left, right, Self::Rem),
            Self::CeilDiv(left, right) => binary(left, right, Self::CeilDiv),
            Self::Min(left, right) => binary(left, right, Self::Min),
            Self::Max(left, right) => binary(left, right, Self::Max),
        }
    }

    /// Evaluate with `dimension` and `parameter` supplying named values.
    pub fn evaluate(
        &self,
        dimension: &impl Fn(&str) -> Option<u64>,
        parameter: &impl Fn(&str) -> Option<u64>,
    ) -> Result<u64, NativeEvalError> {
        let binary = |left: &Self, right: &Self, operation: fn(u64, u64) -> Option<u64>| {
            let left = left.evaluate(dimension, parameter)?;
            let right = right.evaluate(dimension, parameter)?;
            operation(left, right).ok_or(NativeEvalError::Arithmetic)
        };
        match self {
            Self::Constant(value) => Ok(*value),
            Self::Dimension(name) => {
                dimension(name).ok_or_else(|| NativeEvalError::Unbound(name.clone()))
            }
            Self::Parameter(name) => {
                parameter(name).ok_or_else(|| NativeEvalError::Unbound(name.clone()))
            }
            Self::Element(element, query) => Err(NativeEvalError::Unbound(query.spelled(element))),
            Self::Device(name) => Err(NativeEvalError::Unbound(format!("device.{name}"))),
            Self::Add(left, right) => binary(left, right, u64::checked_add),
            Self::Sub(left, right) => binary(left, right, u64::checked_sub),
            Self::Mul(left, right) => binary(left, right, u64::checked_mul),
            Self::Div(left, right) => binary(left, right, u64::checked_div),
            Self::Rem(left, right) => binary(left, right, u64::checked_rem),
            Self::CeilDiv(left, right) => binary(left, right, |left, right| {
                if right == 0 {
                    None
                } else {
                    Some(left.div_ceil(right))
                }
            }),
            Self::Min(left, right) => binary(left, right, |left, right| Some(left.min(right))),
            Self::Max(left, right) => binary(left, right, |left, right| Some(left.max(right))),
        }
    }

    /// The least and greatest value the expression takes when every name
    /// ranges over the inclusive bounds `dimension` and `parameter` supply,
    /// or `None` when it may fail to evaluate at some value within them (a
    /// name without bounds, overflow, underflow or division by zero).
    pub fn bounds(
        &self,
        dimension: &impl Fn(&str) -> Option<(u64, u64)>,
        parameter: &impl Fn(&str) -> Option<(u64, u64)>,
    ) -> Option<(u64, u64)> {
        let operands = |left: &Self, right: &Self| {
            Some((
                left.bounds(dimension, parameter)?,
                right.bounds(dimension, parameter)?,
            ))
        };
        match self {
            Self::Constant(value) => Some((*value, *value)),
            Self::Dimension(name) => dimension(name),
            Self::Parameter(name) => parameter(name),
            Self::Element(..) | Self::Device(_) => None,
            Self::Add(left, right) => {
                let ((a, b), (c, d)) = operands(left, right)?;
                Some((a + c, b.checked_add(d)?))
            }
            Self::Sub(left, right) => {
                let ((a, b), (c, d)) = operands(left, right)?;
                Some((a.checked_sub(d)?, b - c))
            }
            Self::Mul(left, right) => {
                let ((a, b), (c, d)) = operands(left, right)?;
                Some((a * c, b.checked_mul(d)?))
            }
            Self::Div(left, right) => {
                let ((a, b), (c, d)) = operands(left, right)?;
                (c > 0).then(|| (a / d, b / c))
            }
            Self::Rem(left, right) => {
                let ((a, b), (c, d)) = operands(left, right)?;
                (c > 0).then(|| if b < c { (a, b) } else { (0, b.min(d - 1)) })
            }
            Self::CeilDiv(left, right) => {
                let ((a, b), (c, d)) = operands(left, right)?;
                (c > 0).then(|| (a.div_ceil(d), b.div_ceil(c)))
            }
            Self::Min(left, right) => {
                let ((a, b), (c, d)) = operands(left, right)?;
                Some((a.min(c), b.min(d)))
            }
            Self::Max(left, right) => {
                let ((a, b), (c, d)) = operands(left, right)?;
                Some((a.max(c), b.max(d)))
            }
        }
    }

    /// Every dimension name the expression reads.
    pub fn dimensions(&self, out: &mut Vec<String>) {
        match self {
            Self::Constant(_) | Self::Parameter(_) | Self::Element(..) | Self::Device(_) => {}
            Self::Dimension(name) => {
                if !out.contains(name) {
                    out.push(name.clone());
                }
            }
            Self::Add(left, right)
            | Self::Sub(left, right)
            | Self::Mul(left, right)
            | Self::Div(left, right)
            | Self::Rem(left, right)
            | Self::CeilDiv(left, right)
            | Self::Min(left, right)
            | Self::Max(left, right) => {
                left.dimensions(out);
                right.dimensions(out);
            }
        }
    }

    /// Every tuning parameter name the expression reads.
    pub fn parameters(&self, out: &mut Vec<String>) {
        match self {
            Self::Constant(_) | Self::Dimension(_) | Self::Element(..) | Self::Device(_) => {}
            Self::Parameter(name) => {
                if !out.contains(name) {
                    out.push(name.clone());
                }
            }
            Self::Add(left, right)
            | Self::Sub(left, right)
            | Self::Mul(left, right)
            | Self::Div(left, right)
            | Self::Rem(left, right)
            | Self::CeilDiv(left, right)
            | Self::Min(left, right)
            | Self::Max(left, right) => {
                left.parameters(out);
                right.parameters(out);
            }
        }
    }

    /// The first element read of the expression, if it makes one.
    pub(crate) fn element_read(&self) -> Option<(&str, ElementQuery)> {
        match self {
            Self::Element(element, query) => Some((element, *query)),
            Self::Constant(_) | Self::Dimension(_) | Self::Parameter(_) | Self::Device(_) => None,
            Self::Add(left, right)
            | Self::Sub(left, right)
            | Self::Mul(left, right)
            | Self::Div(left, right)
            | Self::Rem(left, right)
            | Self::CeilDiv(left, right)
            | Self::Min(left, right)
            | Self::Max(left, right) => left.element_read().or_else(|| right.element_read()),
        }
    }

    /// Every integer literal the expression contains.
    pub fn constants(&self, out: &mut std::collections::BTreeSet<u64>) {
        match self {
            Self::Constant(value) => {
                out.insert(*value);
            }
            Self::Dimension(_) | Self::Parameter(_) | Self::Element(..) | Self::Device(_) => {}
            Self::Add(left, right)
            | Self::Sub(left, right)
            | Self::Mul(left, right)
            | Self::Div(left, right)
            | Self::Rem(left, right)
            | Self::CeilDiv(left, right)
            | Self::Min(left, right)
            | Self::Max(left, right) => {
                left.constants(out);
                right.constants(out);
            }
        }
    }
}

impl NativeCondition {
    /// The condition with every element read replaced by `code(W, query)`.
    fn at_elements(&self, code: &impl Fn(&str, ElementQuery) -> u64) -> Self {
        match self {
            Self::Compare {
                comparison,
                left,
                right,
            } => Self::Compare {
                comparison: *comparison,
                left: left.at_elements(code),
                right: right.at_elements(code),
            },
            Self::And(left, right) => Self::And(
                Box::new(left.at_elements(code)),
                Box::new(right.at_elements(code)),
            ),
            Self::Or(left, right) => Self::Or(
                Box::new(left.at_elements(code)),
                Box::new(right.at_elements(code)),
            ),
        }
    }

    /// The first element read of the condition, if it makes one.
    pub(crate) fn element_read(&self) -> Option<(&str, ElementQuery)> {
        match self {
            Self::Compare { left, right, .. } => left.element_read().or_else(|| right.element_read()),
            Self::And(left, right) | Self::Or(left, right) => {
                left.element_read().or_else(|| right.element_read())
            }
        }
    }

    /// The top-level `and` operands, in order.
    pub fn conjuncts<'c>(&'c self, out: &mut Vec<&'c Self>) {
        match self {
            Self::And(left, right) => {
                left.conjuncts(out);
                right.conjuncts(out);
            }
            Self::Compare { .. } | Self::Or(..) => out.push(self),
        }
    }

    /// Every integer literal the condition contains.
    pub fn constants(&self, out: &mut std::collections::BTreeSet<u64>) {
        match self {
            Self::Compare { left, right, .. } => {
                left.constants(out);
                right.constants(out);
            }
            Self::And(left, right) | Self::Or(left, right) => {
                left.constants(out);
                right.constants(out);
            }
        }
    }

    /// Evaluate with `dimension` and `parameter` supplying named values.
    /// `and` and `or` evaluate their right side only when the left side
    /// does not decide the result.
    pub fn holds(
        &self,
        dimension: &impl Fn(&str) -> Option<u64>,
        parameter: &impl Fn(&str) -> Option<u64>,
    ) -> Result<bool, NativeEvalError> {
        match self {
            Self::Compare {
                comparison,
                left,
                right,
            } => {
                let left = left.evaluate(dimension, parameter)?;
                let right = right.evaluate(dimension, parameter)?;
                Ok(match comparison {
                    CmpOp::Lt => left < right,
                    CmpOp::Le => left <= right,
                    CmpOp::Gt => left > right,
                    CmpOp::Ge => left >= right,
                    CmpOp::Eq => left == right,
                    CmpOp::Ne => left != right,
                })
            }
            Self::And(left, right) => {
                Ok(left.holds(dimension, parameter)? && right.holds(dimension, parameter)?)
            }
            Self::Or(left, right) => {
                Ok(left.holds(dimension, parameter)? || right.holds(dimension, parameter)?)
            }
        }
    }

    /// The condition's value when `dimension` and `parameter` supply only
    /// some of the names it reads, or `None` while they do not decide it.
    /// Unlike [`Self::holds`], an operand that cannot be evaluated does not
    /// hide one that decides the result: `and` is false with either operand
    /// false, `or` true with either true.
    pub fn decided(
        &self,
        dimension: &impl Fn(&str) -> Option<u64>,
        parameter: &impl Fn(&str) -> Option<u64>,
    ) -> Option<bool> {
        match self {
            Self::Compare { .. } => self.holds(dimension, parameter).ok(),
            Self::And(left, right) => {
                match (left.decided(dimension, parameter), right.decided(dimension, parameter)) {
                    (Some(false), _) | (_, Some(false)) => Some(false),
                    (Some(true), Some(true)) => Some(true),
                    _ => None,
                }
            }
            Self::Or(left, right) => {
                match (left.decided(dimension, parameter), right.decided(dimension, parameter)) {
                    (Some(true), _) | (_, Some(true)) => Some(true),
                    (Some(false), Some(false)) => Some(false),
                    _ => None,
                }
            }
        }
    }

    /// Whether the condition can hold at some values of the names within the
    /// inclusive bounds `dimension` and `parameter` supply. Unlike
    /// [`Self::bounded`], an operand that cannot be bounded does not hide one
    /// that is false throughout: `and` cannot hold with either operand false
    /// throughout, `or` only with both.
    pub fn may_hold(
        &self,
        dimension: &impl Fn(&str) -> Option<(u64, u64)>,
        parameter: &impl Fn(&str) -> Option<(u64, u64)>,
    ) -> bool {
        match self {
            Self::Compare { .. } => self.bounded(dimension, parameter) != NativeBounded::Always(false),
            Self::And(left, right) => left.may_hold(dimension, parameter) && right.may_hold(dimension, parameter),
            Self::Or(left, right) => left.may_hold(dimension, parameter) || right.may_hold(dimension, parameter),
        }
    }

    /// What the condition is when every name ranges over the inclusive
    /// bounds `dimension` and `parameter` supply, evaluated as
    /// [`Self::holds`] evaluates it: `and` and `or` read their right side
    /// only when the left does not decide.
    pub fn bounded(
        &self,
        dimension: &impl Fn(&str) -> Option<(u64, u64)>,
        parameter: &impl Fn(&str) -> Option<(u64, u64)>,
    ) -> NativeBounded {
        match self {
            Self::Compare {
                comparison,
                left,
                right,
            } => {
                let (Some((a, b)), Some((c, d))) = (
                    left.bounds(dimension, parameter),
                    right.bounds(dimension, parameter),
                ) else {
                    return NativeBounded::Fallible;
                };
                let decided = match comparison {
                    CmpOp::Lt => (b < c).then_some(true).or((a >= d).then_some(false)),
                    CmpOp::Le => (b <= c).then_some(true).or((a > d).then_some(false)),
                    CmpOp::Gt => (a > d).then_some(true).or((b <= c).then_some(false)),
                    CmpOp::Ge => (a >= d).then_some(true).or((b < c).then_some(false)),
                    CmpOp::Eq => (a == b && b == c && c == d)
                        .then_some(true)
                        .or((b < c || d < a).then_some(false)),
                    CmpOp::Ne => (b < c || d < a)
                        .then_some(true)
                        .or((a == b && b == c && c == d).then_some(false)),
                };
                decided.map_or(NativeBounded::Infallible, NativeBounded::Always)
            }
            Self::And(left, right) | Self::Or(left, right) => {
                // The value at which the left side decides the result.
                let deciding = matches!(self, Self::Or(..));
                match left.bounded(dimension, parameter) {
                    NativeBounded::Always(value) if value == deciding => {
                        NativeBounded::Always(deciding)
                    }
                    NativeBounded::Always(_) => right.bounded(dimension, parameter),
                    NativeBounded::Infallible => match right.bounded(dimension, parameter) {
                        NativeBounded::Always(value) if value == deciding => {
                            NativeBounded::Always(deciding)
                        }
                        NativeBounded::Always(_) | NativeBounded::Infallible => {
                            NativeBounded::Infallible
                        }
                        NativeBounded::Fallible => NativeBounded::Fallible,
                    },
                    NativeBounded::Fallible => NativeBounded::Fallible,
                }
            }
        }
    }

    /// Every dimension name the condition reads.
    pub fn dimensions(&self, out: &mut Vec<String>) {
        match self {
            Self::Compare { left, right, .. } => {
                left.dimensions(out);
                right.dimensions(out);
            }
            Self::And(left, right) | Self::Or(left, right) => {
                left.dimensions(out);
                right.dimensions(out);
            }
        }
    }

    /// Every tuning parameter name the condition reads.
    pub fn parameters(&self, out: &mut Vec<String>) {
        match self {
            Self::Compare { left, right, .. } => {
                left.parameters(out);
                right.parameters(out);
            }
            Self::And(left, right) | Self::Or(left, right) => {
                left.parameters(out);
                right.parameters(out);
            }
        }
    }
}

impl NativeNatExpr {
    /// The expression with every device read `device.NAME` replaced by
    /// `read(NAME)`.
    fn with_device(&self, read: &impl Fn(&str) -> Self) -> Self {
        let binary = |left: &Self, right: &Self, make: fn(Box<Self>, Box<Self>) -> Self| {
            make(Box::new(left.with_device(read)), Box::new(right.with_device(read)))
        };
        match self {
            Self::Device(name) => read(name),
            Self::Constant(_) | Self::Dimension(_) | Self::Parameter(_) | Self::Element(..) => {
                self.clone()
            }
            Self::Add(left, right) => binary(left, right, Self::Add),
            Self::Sub(left, right) => binary(left, right, Self::Sub),
            Self::Mul(left, right) => binary(left, right, Self::Mul),
            Self::Div(left, right) => binary(left, right, Self::Div),
            Self::Rem(left, right) => binary(left, right, Self::Rem),
            Self::CeilDiv(left, right) => binary(left, right, Self::CeilDiv),
            Self::Min(left, right) => binary(left, right, Self::Min),
            Self::Max(left, right) => binary(left, right, Self::Max),
        }
    }

    /// Every device property the expression reads.
    pub fn device_reads(&self, out: &mut Vec<String>) {
        match self {
            Self::Device(name) => {
                if !out.contains(name) {
                    out.push(name.clone());
                }
            }
            Self::Constant(_) | Self::Dimension(_) | Self::Parameter(_) | Self::Element(..) => {}
            Self::Add(left, right)
            | Self::Sub(left, right)
            | Self::Mul(left, right)
            | Self::Div(left, right)
            | Self::Rem(left, right)
            | Self::CeilDiv(left, right)
            | Self::Min(left, right)
            | Self::Max(left, right) => {
                left.device_reads(out);
                right.device_reads(out);
            }
        }
    }
}

impl NativeCondition {
    /// The condition with every device read `device.NAME` replaced by
    /// `read(NAME)`.
    fn with_device(&self, read: &impl Fn(&str) -> NativeNatExpr) -> Self {
        match self {
            Self::Compare {
                comparison,
                left,
                right,
            } => Self::Compare {
                comparison: *comparison,
                left: left.with_device(read),
                right: right.with_device(read),
            },
            Self::And(left, right) => {
                Self::And(Box::new(left.with_device(read)), Box::new(right.with_device(read)))
            }
            Self::Or(left, right) => {
                Self::Or(Box::new(left.with_device(read)), Box::new(right.with_device(read)))
            }
        }
    }

    /// Every device property the condition reads.
    pub fn device_reads(&self, out: &mut Vec<String>) {
        match self {
            Self::Compare { left, right, .. } => {
                left.device_reads(out);
                right.device_reads(out);
            }
            Self::And(left, right) | Self::Or(left, right) => {
                left.device_reads(out);
                right.device_reads(out);
            }
        }
    }
}

impl NativeScratch {
    /// This buffer's charge in one configuration: its bytes at the
    /// dimension and parameter values, or the minimum charge of one byte
    /// (its ABI slot) when its guard does not hold.
    pub fn charge(
        &self,
        dimension: &impl Fn(&str) -> Option<u64>,
        parameter: &impl Fn(&str) -> Option<u64>,
    ) -> Result<u64, NativeEvalError> {
        if let Some(condition) = &self.when {
            if !condition.holds(dimension, parameter)? {
                return Ok(1);
            }
        }
        self.bytes.evaluate(dimension, parameter).map(|bytes| bytes.max(1))
    }

    /// Every dimension name the charge or its guard reads.
    pub fn dimensions(&self) -> Vec<String> {
        let mut names = Vec::new();
        self.bytes.dimensions(&mut names);
        if let Some(condition) = &self.when {
            condition.dimensions(&mut names);
        }
        names
    }

    /// Every tuning parameter the charge or its guard reads into `out`:
    /// entry-wide ones alone, as a launch's parameters stay in its scope.
    pub fn parameters(&self, out: &mut Vec<String>) {
        self.bytes.parameters(out);
        if let Some(condition) = &self.when {
            condition.parameters(out);
        }
    }
}

impl NativeImplementation {
    /// Whether preparation must choose any declared tuning parameter, either
    /// for the entry as a whole or for an individual launch.
    pub fn has_tuning_parameters(&self) -> bool {
        !self.params.is_empty() || self.launches.iter().any(|launch| !launch.params.is_empty())
    }

    /// `specialization` with every Seismic-owned parameter it leaves unset at
    /// its default. Callers choose declared parameters; Seismic-owned ones
    /// are chosen by tuning or default.
    pub fn with_owned_defaults(
        &self,
        specialization: NativeSpecialization,
    ) -> NativeSpecialization {
        self.params
            .iter()
            .filter(|parameter| parameter.role != NativeParameterRole::Declared)
            .fold(specialization, |specialization, parameter| {
                if specialization.param(&parameter.name).is_some() {
                    specialization
                } else {
                    let default = parameter
                        .default
                        .value(&parameter.name, &parameter.values, &|_| None, &|_| None)
                        .expect("a Seismic-owned parameter's default is a listed constant");
                    specialization.with_param(parameter.name.clone(), default)
                }
            })
    }

    /// `specialization` as preparation takes it: its unset Seismic-owned
    /// parameters at their defaults ([`Self::with_owned_defaults`]),
    /// checked against the declaration ([`Self::validate`]).
    pub fn prepared(
        &self,
        specialization: NativeSpecialization,
    ) -> Result<NativeSpecialization, NativeSpecializationError> {
        let specialization = self.with_owned_defaults(specialization);
        self.validate(&specialization)?;
        Ok(specialization)
    }

    /// The parameters of the `params` clause, in declaration order.
    pub fn declared_params(&self) -> impl Iterator<Item = &NativeParameter> {
        self.params
            .iter()
            .filter(|parameter| parameter.role == NativeParameterRole::Declared)
    }

    /// Every tuning parameter launch `launch` reads: those its declaration
    /// reads, and its Seismic-owned participant count.
    pub fn launch_parameters(&self, launch: usize) -> Vec<String> {
        let mut out = self.launches[launch].parameters();
        for parameter in &self.launches[launch].params {
            if !out.contains(&parameter.name) {
                out.push(parameter.name.clone());
            }
        }
        out.extend(
            self.params
                .iter()
                .filter(|parameter| {
                    parameter.role
                        == NativeParameterRole::Workers {
                            launch: launch as u32,
                        }
                })
                .map(|parameter| parameter.name.clone()),
        );
        out
    }

    /// The code parameters of launch `launch`'s template header, in
    /// declaration order, each with whether it is launch-local: the entry's
    /// code parameters the launch reads (each, where no launch reads it),
    /// then the launch's own.
    pub fn code_parameters(&self, launch: usize) -> Vec<(bool, &str)> {
        let reads = self.launches[launch].parameters();
        self.params
            .iter()
            .filter(|parameter| {
                parameter.code
                    && (reads.contains(&parameter.name)
                        || !self
                            .launches
                            .iter()
                            .any(|candidate| candidate.parameters().contains(&parameter.name)))
            })
            .map(|parameter| (false, parameter.name.as_str()))
            .chain(
                self.launches[launch]
                    .params
                    .iter()
                    .filter(|parameter| parameter.code)
                    .map(|parameter| (true, parameter.name.as_str())),
            )
            .collect()
    }

    /// A launch-local choice or an explicit kernel read needs per-launch
    /// source formation rather than entry-wide tuning macros, and so does a
    /// written grid authored as a block: its launch's whole source sees the
    /// grid's blocks (the runtime's `abi::WRITTEN_GRID_BLOCK`), and so does
    /// a launch's own record ports: its source reads them as tables, and
    /// every other port as its view.
    pub fn launch_scoped(&self) -> bool {
        !self.launch_records.is_empty()
            || self.launches.iter().any(|launch| {
                !launch.params.is_empty()
                    || !launch.reads.is_empty()
                    || (self.backend.authors_written_grid_blocks() && launch.grid.is_some())
            })
    }

    /// The record ports of launch `launch`: its own, else the native's.
    pub fn launch_records(&self, launch: usize) -> &[RecordPort] {
        self.launch_records
            .iter()
            .find(|(ordinal, _)| *ordinal == launch)
            .map_or(&self.records, |(_, records)| records)
    }

    pub fn declared_records(&self) -> Vec<&RecordPort> {
        let mut declared = Vec::new();
        for port in (0..self.launches.len()).flat_map(|launch| self.launch_records(launch)) {
            if !declared.contains(&port) {
                declared.push(port);
            }
        }
        declared
    }
}

impl NativeLaunch {
    /// Every tuning parameter the launch's declaration reads: its `when`
    /// condition, groups, group extent and shared bytes.
    pub fn parameters(&self) -> Vec<String> {
        self.collect_parameters(true)
    }

    /// Every tuning parameter the launch's dispatch reads: [`Self::parameters`]
    /// without its `when` condition, which selects the launch and is not read
    /// by what the launch computes.
    pub fn dispatch_parameters(&self) -> Vec<String> {
        self.collect_parameters(false)
    }

    fn collect_parameters(&self, with_condition: bool) -> Vec<String> {
        let mut out = self.reads.clone();
        if let Some(when) = self.when.as_ref().filter(|_| with_condition) {
            when.parameters(&mut out);
        }
        for expression in self.groups.iter().chain(&self.group_extent) {
            expression.parameters(&mut out);
        }
        self.shared_bytes.parameters(&mut out);
        out
    }
}

/// One value for every static dimension and tuning parameter of a native
/// implementation, and the range of any call-time dimension its calls are
/// held to. It is the complete compile-time input of native formation beyond
/// element bindings.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NativeSpecialization {
    statics: std::collections::BTreeMap<String, u64>,
    params: std::collections::BTreeMap<String, u64>,
    launch_params: std::collections::BTreeMap<(usize, String), u64>,
    ranges: std::collections::BTreeMap<String, (u64, u64)>,
}

impl NativeSpecialization {
    pub fn new() -> Self {
        Self::default()
    }
    /// Fix a static dimension.
    pub fn with_static(mut self, name: impl Into<String>, value: u64) -> Self {
        self.statics.insert(name.into(), value);
        self
    }
    /// Choose a tuning parameter value.
    pub fn with_param(mut self, name: impl Into<String>, value: u64) -> Self {
        self.params.insert(name.into(), value);
        self
    }
    /// Choose a parameter in one launch's lexical scope.
    pub fn with_launch_param(mut self, launch: usize, name: impl Into<String>, value: u64) -> Self {
        self.launch_params.insert((launch, name.into()), value);
        self
    }
    /// Hold every call to call-time dimension `name` in `low..=high`: a
    /// launch no value in the range activates is not formed, and a call
    /// outside it is refused.
    pub fn with_range(mut self, name: impl Into<String>, low: u64, high: u64) -> Self {
        self.ranges.insert(name.into(), (low, high));
        self
    }
    pub fn ranges(&self) -> &std::collections::BTreeMap<String, (u64, u64)> {
        &self.ranges
    }
    pub fn statics(&self) -> &std::collections::BTreeMap<String, u64> {
        &self.statics
    }
    pub fn params(&self) -> &std::collections::BTreeMap<String, u64> {
        &self.params
    }
    pub fn launch_params(&self) -> &std::collections::BTreeMap<(usize, String), u64> {
        &self.launch_params
    }
    pub fn static_value(&self, name: &str) -> Option<u64> {
        self.statics.get(name).copied()
    }
    pub fn param(&self, name: &str) -> Option<u64> {
        self.params.get(name).copied()
    }
    pub fn launch_param(&self, launch: usize, name: &str) -> Option<u64> {
        // A launch declares few parameters; scanning its range allocates no key.
        self.launch_params
            .range((launch, String::new())..(launch + 1, String::new()))
            .find(|((_, key), _)| key == name)
            .map(|(_, value)| *value)
    }
}

/// A specialization does not match its native implementation's declaration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NativeSpecializationError {
    MissingStatic(String),
    UnknownStatic(String),
    MissingParameter(String),
    UnknownParameter(String),
    OutsideDomain {
        parameter: String,
        value: u64,
    },
    MissingLaunchParameter {
        launch: usize,
        name: String,
    },
    UnknownLaunchParameter {
        launch: usize,
        name: String,
    },
    OutsideLaunchDomain {
        launch: usize,
        name: String,
        value: u64,
    },
    /// The configuration violates the `where` condition.
    Inadmissible,
    /// A parameter's default has no listed value at the statics, or, as
    /// the module is checked, may have none on some device.
    Default {
        parameter: String,
        reason: String,
    },
    Evaluation(NativeEvalError),
    /// A range is given for a static dimension, whose value is fixed.
    RangedStatic(String),
    /// A range admits no value.
    EmptyRange {
        name: String,
        low: u64,
        high: u64,
    },
    /// The `where` condition reads an element or a device property (this
    /// read), so the configurations are those of the implementation at its
    /// bindings ([`NativeImplementation::at_elements`]) or on a device
    /// ([`NativeImplementation::at_device`]), not of the declaration.
    Unbound(String),
}

impl std::fmt::Display for NativeSpecializationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingStatic(name) => write!(f, "static dimension `{name}` has no value"),
            Self::UnknownStatic(name) => write!(f, "`{name}` is not a static dimension"),
            Self::MissingParameter(name) => write!(f, "native parameter `{name}` has no value"),
            Self::UnknownParameter(name) => write!(f, "`{name}` is not a native parameter"),
            Self::OutsideDomain { parameter, value } => {
                write!(f, "native parameter `{parameter}` does not admit {value}")
            }
            Self::MissingLaunchParameter { launch, name } => {
                write!(f, "launch {launch} parameter `{name}` has no value")
            }
            Self::UnknownLaunchParameter { launch, name } => {
                write!(f, "`{name}` is not a parameter of launch {launch}")
            }
            Self::OutsideLaunchDomain {
                launch,
                name,
                value,
            } => {
                write!(
                    f,
                    "launch {launch} parameter `{name}` does not admit {value}"
                )
            }
            Self::Inadmissible => {
                f.write_str("configuration violates the native `where` condition")
            }
            Self::Default { parameter, reason } => {
                write!(f, "the default of native parameter `{parameter}` has no value: {reason}")
            }
            Self::Evaluation(error) => write!(f, "{error}"),
            Self::RangedStatic(name) => {
                write!(f, "`{name}` is a static dimension and takes no range")
            }
            Self::EmptyRange { name, low, high } => {
                write!(f, "the range {low}..={high} of `{name}` admits no value")
            }
            Self::Unbound(read) => write!(
                f,
                "native `where` reads `{read}`: its configurations are the implementation's at element bindings"
            ),
        }
    }
}

impl std::error::Error for NativeSpecializationError {}

/// A declaration's scratch bound could not be formed: its statics name no
/// admitted configuration, or an admitted configuration's charge does not
/// evaluate (an invariant violation of the declaration).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NativeScratchBoundError {
    Specialization(NativeSpecializationError),
    /// Buffer `scratch` of the admitted configuration with tuning `params`.
    Charge {
        scratch: String,
        params: std::collections::BTreeMap<String, u64>,
        error: NativeEvalError,
    },
}

impl From<NativeSpecializationError> for NativeScratchBoundError {
    fn from(error: NativeSpecializationError) -> Self {
        Self::Specialization(error)
    }
}

impl std::fmt::Display for NativeScratchBoundError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Specialization(error) => write!(f, "{error}"),
            Self::Charge { scratch, params, error } => {
                write!(f, "scratch `{scratch}` of the admitted configuration {params:?}: {error}")
            }
        }
    }
}

impl std::error::Error for NativeScratchBoundError {}

impl NativeImplementation {
    /// Check a complete specialization against the declaration.
    fn validate(
        &self,
        specialization: &NativeSpecialization,
    ) -> Result<(), NativeSpecializationError> {
        self.enumerable()?;
        self.validate_enumerable(specialization)
    }

    /// [`Self::validate`] of an implementation that is enumerable.
    fn validate_enumerable(
        &self,
        specialization: &NativeSpecialization,
    ) -> Result<(), NativeSpecializationError> {
        for name in &self.statics {
            if specialization.static_value(name).is_none() {
                return Err(NativeSpecializationError::MissingStatic(name.clone()));
            }
        }
        for (name, &(low, high)) in specialization.ranges() {
            if self.statics.contains(name) {
                return Err(NativeSpecializationError::RangedStatic(name.clone()));
            }
            if low > high {
                return Err(NativeSpecializationError::EmptyRange {
                    name: name.clone(),
                    low,
                    high,
                });
            }
        }
        if let Some(name) = specialization
            .statics()
            .keys()
            .find(|name| !self.statics.contains(name))
        {
            return Err(NativeSpecializationError::UnknownStatic(name.clone()));
        }
        for parameter in &self.params {
            let value = specialization.param(&parameter.name).ok_or_else(|| {
                NativeSpecializationError::MissingParameter(parameter.name.clone())
            })?;
            if !parameter.values.contains(&value) {
                return Err(NativeSpecializationError::OutsideDomain {
                    parameter: parameter.name.clone(),
                    value,
                });
            }
        }
        if let Some(name) = specialization
            .params()
            .keys()
            .find(|name| !self.params.iter().any(|parameter| &parameter.name == *name))
        {
            return Err(NativeSpecializationError::UnknownParameter(name.clone()));
        }
        for (launch, declaration) in self.launches.iter().enumerate() {
            for parameter in &declaration.params {
                let value = specialization
                    .launch_param(launch, &parameter.name)
                    .ok_or_else(|| NativeSpecializationError::MissingLaunchParameter {
                        launch,
                        name: parameter.name.clone(),
                    })?;
                if !parameter.values.contains(&value) {
                    return Err(NativeSpecializationError::OutsideLaunchDomain {
                        launch,
                        name: parameter.name.clone(),
                        value,
                    });
                }
            }
        }
        if let Some(((launch, name), _)) =
            specialization
                .launch_params()
                .iter()
                .find(|((launch, name), _)| {
                    !self.launches.get(*launch).is_some_and(|declaration| {
                        declaration
                            .params
                            .iter()
                            .any(|parameter| &parameter.name == name)
                    })
                })
        {
            return Err(NativeSpecializationError::UnknownLaunchParameter {
                launch: *launch,
                name: name.clone(),
            });
        }
        match self.where_holds(specialization)? {
            true => Ok(()),
            false => Err(NativeSpecializationError::Inadmissible),
        }
    }

    /// Whether the `where` condition holds of `specialization`, whose
    /// statics and parameters are known to be the declaration's: a
    /// parameter's name reads the entry parameter of that name, else the
    /// one launch parameter of it.
    fn where_holds(&self, specialization: &NativeSpecialization) -> Result<bool, NativeSpecializationError> {
        let Some(constraint) = &self.constraint else {
            return Ok(true);
        };
        let dimension = |name: &str| specialization.static_value(name);
        let parameter = |name: &str| {
            specialization.param(name).or_else(|| {
                let mut owners =
                    self.launches
                        .iter()
                        .enumerate()
                        .filter_map(|(launch, declaration)| {
                            declaration
                                .params
                                .iter()
                                .any(|parameter| parameter.name == name)
                                .then_some(launch)
                        });
                let launch = owners.next()?;
                owners
                    .next()
                    .is_none()
                    .then(|| specialization.launch_param(launch, name))
                    .flatten()
            })
        };
        constraint
            .holds(&dimension, &parameter)
            .map_err(NativeSpecializationError::Evaluation)
    }

    /// Whether some call `specialization` admits activates launch `launch`:
    /// false only when its `when` condition is false at every value of the
    /// call-time dimensions within the specialization's ranges (a dimension
    /// without one ranges over every value).
    fn reachable(&self, specialization: &NativeSpecialization, launch: usize) -> bool {
        let Some(when) = &self.launches[launch].when else {
            return true;
        };
        let dimension = |name: &str| {
            specialization
                .static_value(name)
                .map(|value| (value, value))
                .or_else(|| specialization.ranges().get(name).copied())
        };
        let parameter = |name: &str| {
            specialization
                .launch_param(launch, name)
                .or_else(|| specialization.param(name))
                .map(|value| (value, value))
        };
        when.may_hold(&dimension, &parameter)
    }

    /// The group size of launch `launch` under `specialization`, when every
    /// axis reads only static dimensions and parameters (none when one reads
    /// a call-time dimension).
    pub fn static_group_size(
        &self,
        specialization: &NativeSpecialization,
        launch: usize,
    ) -> Option<[u64; 3]> {
        let declaration = &self.launches[launch];
        let mut size = [0u64; 3];
        for (axis, extent) in declaration.group_extent.iter().enumerate() {
            let mut dimensions = Vec::new();
            extent.dimensions(&mut dimensions);
            if dimensions.iter().any(|name| !self.statics.contains(name)) {
                return None;
            }
            size[axis] = extent
                .evaluate(&|name| specialization.static_value(name), &|name| {
                    specialization
                        .launch_param(launch, name)
                        .or_else(|| specialization.param(name))
                })
                .ok()?;
        }
        Some(size)
    }

    /// Whether the statics lie inside the implementation's domain: some
    /// configuration is admissible at them (`Inadmissible` when none is).
    /// Unlike [`OnDevice::default_specialization`] it reads no default, so
    /// it needs no device.
    fn admits(&self, statics: &NativeSpecialization) -> Result<(), NativeSpecializationError> {
        let mut admitted = false;
        self.walk_admissible(statics, |_| {
            admitted = true;
            false
        })?;
        if admitted {
            Ok(())
        } else {
            Err(NativeSpecializationError::Inadmissible)
        }
    }

    /// Each scratch buffer's bound at a call's dimensions (statics among
    /// them): its largest charge over the configurations the declaration
    /// admits at those statics ([`Self::walk_admissible`], the admission
    /// dispatch prepares by), so a configuration the `where` refuses is
    /// never sized. An admitted configuration whose charge cannot be
    /// evaluated is an error naming it.
    ///
    /// A charge reads only entry-wide parameters, so the walk visits one
    /// admitted configuration for each admitted assignment of the
    /// parameters the buffers read ([`Self::walk_admitted_of`]), not the
    /// product of every domain: the configurations it skips charge what the
    /// one it visits does.
    fn scratch_bound(
        &self,
        dimension: &impl Fn(&str) -> Option<u64>,
    ) -> Result<Vec<u64>, NativeScratchBoundError> {
        let mut statics = NativeSpecialization::new();
        for name in &self.statics {
            let value = dimension(name)
                .ok_or_else(|| NativeSpecializationError::MissingStatic(name.clone()))?;
            statics = statics.with_static(name.clone(), value);
        }
        self.scratch_bound_over(&self.scratch_configurations(&statics)?, dimension)
    }

    /// The configurations [`Self::scratch_bound`] charges at `statics`: one
    /// admitted configuration for each admitted assignment of the
    /// parameters the scratch buffers read, in the walk's order. A function
    /// of the statics alone, so a caller may keep it for every call at them;
    /// `Inadmissible` where none is admitted.
    fn scratch_configurations(
        &self,
        statics: &NativeSpecialization,
    ) -> Result<Vec<NativeSpecialization>, NativeSpecializationError> {
        let mut read = Vec::new();
        for buffer in &self.scratch {
            buffer.parameters(&mut read);
        }
        let mut configurations = Vec::new();
        self.walk_admitted_of(statics, &read, |configuration| {
            configurations.push(configuration.clone());
            true
        })?;
        if configurations.is_empty() {
            return Err(NativeSpecializationError::Inadmissible);
        }
        Ok(configurations)
    }

    /// Each scratch buffer's largest charge at `dimension` over
    /// `configurations` ([`Self::scratch_configurations`] at the statics
    /// `dimension` holds): the bound [`Self::scratch_bound`] walks to, as
    /// arithmetic. The first configuration in order whose charge cannot be
    /// evaluated is an error naming it.
    fn scratch_bound_over(
        &self,
        configurations: &[NativeSpecialization],
        dimension: &impl Fn(&str) -> Option<u64>,
    ) -> Result<Vec<u64>, NativeScratchBoundError> {
        let mut bound = vec![0u64; self.scratch.len()];
        for configuration in configurations {
            for (buffer, bytes) in self.scratch.iter().zip(&mut bound) {
                let charge = buffer
                    .charge(dimension, &|name| configuration.param(name))
                    .map_err(|error| NativeScratchBoundError::Charge {
                        scratch: buffer.name.clone(),
                        params: configuration.params().clone(),
                        error,
                    })?;
                *bytes = (*bytes).max(charge);
            }
        }
        Ok(bound)
    }

    /// Every dimension name referenced in any launch's `when` guard or in the
    /// implementation's `repeat` count.
    pub fn launch_dimensions(&self) -> Vec<String> {
        let mut names = Vec::new();
        for launch in &self.launches {
            if let Some(when) = &launch.when {
                when.dimensions(&mut names);
            }
        }
        if let Some(repeat) = &self.repeat {
            repeat.count.dimensions(&mut names);
        }
        names
    }

    /// The configurations [`Self::launch_masks_over`] and
    /// [`Self::launch_counts_over`] evaluate at `statics`: one admitted
    /// configuration for each admitted assignment of the parameters any
    /// launch's `when` guard or the implementation's `repeat` count reads
    /// (entry-wide or launch-scoped), in the walk's order. A function of the
    /// statics alone, so a caller may keep it for every call at them;
    /// `Inadmissible` where none is admitted.
    fn launch_configurations(
        &self,
        statics: &NativeSpecialization,
    ) -> Result<Vec<NativeSpecialization>, NativeSpecializationError> {
        let mut entry_read = Vec::new();
        let mut launch_read: Vec<(usize, String)> = Vec::new();
        for (ordinal, launch) in self.launches.iter().enumerate() {
            if let Some(when) = &launch.when {
                let mut names = Vec::new();
                when.parameters(&mut names);
                for name in names {
                    if launch.params.iter().any(|p| p.name == name) {
                        if !launch_read.iter().any(|(o, n)| *o == ordinal && n == &name) {
                            launch_read.push((ordinal, name));
                        }
                    } else if !entry_read.contains(&name) {
                        entry_read.push(name);
                    }
                }
            }
        }
        if let Some(repeat) = &self.repeat {
            let mut names = Vec::new();
            repeat.count.parameters(&mut names);
            for name in names {
                if !entry_read.contains(&name) {
                    entry_read.push(name);
                }
            }
        }
        let launch_read = launch_read.as_slice();
        let first = self
            .params
            .iter()
            .filter(|parameter| entry_read.contains(&parameter.name))
            .map(|parameter| (None, parameter.name.as_str()))
            .chain(
                self.launches
                    .iter()
                    .enumerate()
                    .flat_map(|(ordinal, launch)| {
                        launch
                            .params
                            .iter()
                            .filter(move |parameter| {
                                launch_read
                                    .iter()
                                    .any(|(o, n)| *o == ordinal && n == &parameter.name)
                            })
                            .map(move |parameter| (Some(ordinal), parameter.name.as_str()))
                    }),
            )
            .collect::<Vec<_>>();
        let mut configurations = Vec::new();
        self.walk(
            statics,
            &first,
            true,
            &entry_held(statics),
            None,
            None,
            || true,
            |configuration| {
                configurations.push(configuration.clone());
                true
            },
        )?;
        if configurations.is_empty() {
            return Err(NativeSpecializationError::Inadmissible);
        }
        Ok(configurations)
    }

    /// For each configuration in `configurations`
    /// ([`Self::launch_configurations`] at the statics `dimension` holds), the
    /// active-launch bitmask at `dimension`: bit `i` is set iff launch `i` has
    /// no `when` guard or its guard holds at `(dimension, configuration)`.
    fn launch_masks_over(
        &self,
        configurations: &[NativeSpecialization],
        dimension: &impl Fn(&str) -> Option<u64>,
    ) -> Result<Vec<u64>, NativeScratchBoundError> {
        assert!(
            self.launches.len() <= 64,
            "a call declares at most 64 launches"
        );
        let mut masks = Vec::with_capacity(configurations.len());
        for configuration in configurations {
            let mut mask = 0u64;
            for (ordinal, launch) in self.launches.iter().enumerate() {
                let active = match &launch.when {
                    None => true,
                    Some(when) => when
                        .holds(dimension, &|name| {
                            configuration
                                .launch_param(ordinal, name)
                                .or_else(|| configuration.param(name))
                        })
                        .map_err(|error| NativeScratchBoundError::Charge {
                            scratch: launch.kernel.clone(),
                            params: configuration.params().clone(),
                            error,
                        })?,
                };
                if active {
                    mask |= 1u64 << ordinal;
                }
            }
            masks.push(mask);
        }
        Ok(masks)
    }

    /// For each configuration in `configurations`
    /// ([`Self::launch_configurations`] at the statics `dimension` holds), the
    /// repeat-expanded active launch count at `dimension`:
    /// `before + body * rounds + after` ([`Self::dispatch_count`]).
    fn launch_counts_over(
        &self,
        configurations: &[NativeSpecialization],
        dimension: &impl Fn(&str) -> Option<u64>,
    ) -> Result<Vec<u64>, NativeScratchBoundError> {
        let mut counts = Vec::with_capacity(configurations.len());
        let mut active = Vec::with_capacity(self.launches.len());
        for configuration in configurations {
            let rounds = match &self.repeat {
                Some(repeat) => repeat
                    .count
                    .evaluate(dimension, &|name| configuration.param(name))
                    .map_err(|error| NativeScratchBoundError::Charge {
                        scratch: "repeat".to_owned(),
                        params: configuration.params().clone(),
                        error,
                    })?,
                None => 1,
            };
            active.clear();
            for (ordinal, launch) in self.launches.iter().enumerate() {
                let is_active = match &launch.when {
                    None => true,
                    Some(when) => when
                        .holds(dimension, &|name| {
                            configuration
                                .launch_param(ordinal, name)
                                .or_else(|| configuration.param(name))
                        })
                        .map_err(|error| NativeScratchBoundError::Charge {
                            scratch: launch.kernel.clone(),
                            params: configuration.params().clone(),
                            error,
                        })?,
                };
                active.push(is_active);
            }
            counts.push(self.dispatch_count(rounds, |i| active[i]));
        }
        Ok(counts)
    }

    /// Evaluate each parameter's chosen default or reference sequentially in
    /// declaration order (entry parameters first, then each launch's
    /// parameters), so later expressions may read earlier already-chosen
    /// parameters in scope.
    fn resolve_choices(
        &self,
        dimension: &impl Fn(&str) -> Option<u64>,
        pick: impl Fn(&NativeParameter) -> &NativeDefault,
    ) -> Result<Vec<u64>, NativeSpecializationError> {
        let total = self.params.len()
            + self.launches.iter().map(|launch| launch.params.len()).sum::<usize>();
        let mut out = Vec::with_capacity(total);
        let mut entry_chosen: Vec<(&str, u64)> = Vec::with_capacity(self.params.len());
        for parameter in &self.params {
            let prior = |read: &str| {
                entry_chosen.iter().find(|(name, _)| *name == read).map(|(_, value)| *value)
            };
            let value =
                pick(parameter).value(&parameter.name, &parameter.values, dimension, &prior)?;
            entry_chosen.push((&parameter.name, value));
            out.push(value);
        }
        for launch in &self.launches {
            let mut launch_chosen: Vec<(&str, u64)> = Vec::with_capacity(launch.params.len());
            for parameter in &launch.params {
                let prior = |read: &str| {
                    launch_chosen
                        .iter()
                        .find(|(name, _)| *name == read)
                        .or_else(|| entry_chosen.iter().find(|(name, _)| *name == read))
                        .map(|(_, value)| *value)
                };
                let value = pick(parameter).value(
                    &parameter.name,
                    &parameter.values,
                    dimension,
                    &prior,
                )?;
                launch_chosen.push((&parameter.name, value));
                out.push(value);
            }
        }
        Ok(out)
    }

    /// The declaration with each parameter's values reordered so its
    /// chosen value (`pick`) at `statics` comes first, the others keeping
    /// their declared order: the declaration itself where every chosen value
    /// is its first value.
    fn ordered_first(
        &self,
        statics: &NativeSpecialization,
        pick: impl Fn(&NativeParameter) -> &NativeDefault,
    ) -> Result<Cow<'_, Self>, NativeSpecializationError> {
        let dimension = |name: &str| statics.static_value(name);
        let chosen = self.resolve_choices(&dimension, pick)?;
        let parameters = self
            .params
            .iter()
            .chain(self.launches.iter().flat_map(|launch| &launch.params));
        let first = parameters
            .zip(&chosen)
            .all(|(parameter, &value)| parameter.values.first() == Some(&value));
        if first {
            return Ok(Cow::Borrowed(self));
        }
        let ordered = |parameter: &NativeParameter, value: u64| -> NativeParameter {
            let values = std::iter::once(value)
                .chain(parameter.values.iter().copied().filter(|other| *other != value))
                .collect();
            NativeParameter {
                values,
                ..parameter.clone()
            }
        };
        let mut cursor = chosen.into_iter();
        let mut declaration = self.clone();
        declaration.params = self
            .params
            .iter()
            .map(|parameter| ordered(parameter, cursor.next().expect("resolved choice")))
            .collect();
        for (launch, original) in declaration.launches.iter_mut().zip(&self.launches) {
            launch.params = original
                .params
                .iter()
                .map(|parameter| ordered(parameter, cursor.next().expect("resolved choice")))
                .collect();
        }
        Ok(Cow::Owned(declaration))
    }

    /// The values a static search tries, most preferred first: powers of two
    /// up to 4096, then the `where` condition's other literals above one,
    /// then one and zero.
    pub fn static_candidates(&self) -> Vec<u64> {
        let mut literals = std::collections::BTreeSet::new();
        if let Some(constraint) = &self.constraint {
            constraint.constants(&mut literals);
        }
        let powers = (1..=12).map(|exponent| 1u64 << exponent);
        let mut candidates: Vec<u64> = powers.clone().collect();
        candidates.extend(
            literals
                .into_iter()
                .filter(|value| *value > 1 && !powers.clone().any(|power| power == *value)),
        );
        candidates.extend([1, 0]);
        candidates
    }

    /// The first static values, in [`Self::static_candidates`] order, at
    /// which every specialization walk succeeds and admits at least one
    /// configuration, with `fixed` holding the statics it names. A
    /// depth-first search over the statics in declaration order: every
    /// top-level conjunct of `where` that the assigned and fixed statics
    /// decide as false prunes a partial assignment. `None` when no
    /// assignment over the candidates is admitted; `Unbound` where the
    /// admitted assignments depend on the element bindings.
    pub fn search_statics(
        &self,
        fixed: &[(&str, u64)],
    ) -> Result<Option<NativeSpecialization>, NativeSpecializationError> {
        self.enumerable()?;
        Ok(self.search(fixed, &|_| None, &|statics| {
            // A walk that cannot fail succeeds once it admits one.
            let infallible = self.infallible(statics);
            let mut admitted = false;
            self.walk_admissible(statics, |_| {
                admitted = true;
                !infallible
            })
            .ok()?;
            admitted.then(|| statics.clone())
        }))
    }

    /// The first admissible configuration that holds the tuning parameter
    /// `name` (of `launch`, or the entry's) at `value`, over the static
    /// assignments [`Self::search_statics`] walks, in its order: the
    /// configuration of a form that only some statics admit (a head width,
    /// say). The value of an entry parameter joins the assigned statics in
    /// pruning. `None` when no assignment over the candidates admits it;
    /// `Unbound` where the admitted configurations depend on the element
    /// bindings.
    pub fn search_form(
        &self,
        launch: Option<usize>,
        name: &str,
        value: u64,
    ) -> Result<Option<NativeSpecialization>, NativeSpecializationError> {
        self.enumerable()?;
        let held = |configuration: &NativeSpecialization| match launch {
            None => configuration.param(name),
            Some(launch) => configuration.launch_param(launch, name),
        };
        // The declaration with the parameter at `value` alone. Where no walk
        // of this one can fail, the first configuration of its walk is the
        // first of this one's that holds the value: both walks visit every
        // configuration of their product the condition admits, in order.
        let mut holding = self.clone();
        let parameters = match launch {
            None => &mut holding.params,
            Some(launch) => &mut holding.launches[launch].params,
        };
        // A walk holds a parameter only at a value of its domain.
        if !parameters
            .iter()
            .any(|parameter| parameter.name == name && parameter.values.contains(&value))
        {
            return Ok(None);
        }
        for parameter in parameters
            .iter_mut()
            .filter(|parameter| parameter.name == name)
        {
            parameter.values = vec![value];
        }
        let parameter = |parameter: &str| (launch.is_none() && parameter == name).then_some(value);
        // The statics are searched under the parameter domains a
        // configuration holding the value can have: those it alone narrows,
        // at no statics (`RESIDUE == 2` needs `PACK == 1`, which needs
        // `D % 256 == 0`). Every assignment those domains refute admits no
        // such configuration, so the first assignment found is the same,
        // and none is searched for a value no configuration holds.
        let Some(narrowed) = holding.narrowed(&NativeSpecialization::new()) else {
            return Ok(None);
        };
        Ok(narrowed.search(&[], &parameter, &|statics| {
            let mut found = None;
            if self.infallible(statics) {
                holding
                    .walk_admissible(statics, |configuration| {
                        if held(configuration) == Some(value) {
                            found = Some(configuration.clone());
                        }
                        found.is_none()
                    })
                    .ok()?;
            } else {
                self.walk_admissible(statics, |configuration| {
                    if held(configuration) == Some(value) {
                        found = Some(configuration.clone());
                    }
                    found.is_none()
                })
                .ok()?;
            }
            found
        }))
    }

    /// The bounds of every tuning parameter a specialization walk resolves
    /// by name: the entry's and the launches' that no other declares.
    fn parameter_bounds(&self) -> std::collections::BTreeMap<&str, Option<(u64, u64)>> {
        let mut bounds = std::collections::BTreeMap::<&str, Option<(u64, u64)>>::new();
        for parameter in self
            .params
            .iter()
            .chain(self.launches.iter().flat_map(|launch| &launch.params))
        {
            let range = parameter
                .values
                .iter()
                .min()
                .zip(parameter.values.iter().max())
                .map(|(least, greatest)| (*least, *greatest));
            bounds
                .entry(parameter.name.as_str())
                .and_modify(|bound| *bound = None)
                .or_insert(range);
        }
        bounds
    }

    /// Whether the `where` condition can hold at some configuration of the
    /// parameter domains with each static dimension within the inclusive
    /// bounds `statics` supplies: false only where it is false throughout
    /// ([`NativeCondition::may_hold`]).
    pub fn may_admit(&self, statics: &impl Fn(&str) -> Option<(u64, u64)>) -> bool {
        let Some(constraint) = &self.constraint else {
            return true;
        };
        let bounds = self.parameter_bounds();
        constraint.may_hold(statics, &|name| bounds.get(name).copied().flatten())
    }

    /// Whether the `where` condition evaluates without failing at `statics`
    /// under every configuration of the parameter domains. A walk at such
    /// statics never fails: it visits exactly the configurations of the
    /// product the condition admits, in order, and so does a walk of the
    /// declaration with any parameter's domain narrowed.
    pub fn infallible(&self, statics: &NativeSpecialization) -> bool {
        let Some(constraint) = &self.constraint else {
            return true;
        };
        let bounds = self.parameter_bounds();
        constraint.bounded(
            &|name| statics.static_value(name).map(|value| (value, value)),
            &|name| bounds.get(name).copied().flatten(),
        ) != NativeBounded::Fallible
    }

    /// The declaration with each tuning parameter's domain narrowed to the
    /// values some configuration a walk at `statics` admits can hold, or
    /// `None` when it admits none. A value goes when a top-level conjunct of
    /// `where` is false at `statics` under every configuration of the domains
    /// holding it, until none goes: a walk evaluates the conjunct on each
    /// configuration it does not skip, and skips only configurations sharing
    /// a rejected one's values of it, so it admits none holding the value.
    /// The walk of the narrowed declaration admits the same configurations
    /// in the same order wherever the condition cannot fail.
    pub fn narrowed(&self, statics: &NativeSpecialization) -> Option<Self> {
        let mut conjuncts = Vec::new();
        if let Some(constraint) = &self.constraint {
            constraint.conjuncts(&mut conjuncts);
        }
        let mut narrowed = self.clone();
        let dimension = |name: &str| statics.static_value(name).map(|value| (value, value));
        loop {
            let bounds = narrowed
                .parameter_bounds()
                .into_iter()
                .map(|(name, bound)| (name.to_owned(), bound))
                .collect::<std::collections::BTreeMap<_, _>>();
            let refuted = |held: Option<(&str, u64)>| {
                let parameter = |name: &str| match held {
                    Some((held, value)) if held == name => Some((value, value)),
                    _ => bounds.get(name).copied().flatten(),
                };
                conjuncts.iter().any(|conjunct| {
                    conjunct.bounded(&dimension, &parameter) == NativeBounded::Always(false)
                })
            };
            if refuted(None) {
                return None;
            }
            let mut changed = false;
            for parameter in narrowed.params.iter_mut().chain(
                narrowed
                    .launches
                    .iter_mut()
                    .flat_map(|launch| launch.params.iter_mut()),
            ) {
                if parameter.values.len() < 2
                    || bounds.get(&parameter.name).copied().flatten().is_none()
                {
                    continue;
                }
                let before = parameter.values.len();
                let name = parameter.name.clone();
                parameter
                    .values
                    .retain(|value| !refuted(Some((&name, *value))));
                if parameter.values.is_empty() {
                    return None;
                }
                changed |= parameter.values.len() < before;
            }
            if !changed {
                return Some(narrowed);
            }
        }
    }

    /// The first complete static assignment, in candidate order, at which
    /// `found` yields: statics in declaration order, `fixed` holding the
    /// ones it names, a partial assignment pruned when it, the fixed statics
    /// and `parameter` decide a top-level conjunct of `where` as false.
    ///
    /// Two further prunings skip only assignments at which `found` cannot
    /// yield, so the first one found is the same. A top-level conjunct that
    /// reads only known statics and parameters a walk resolves, and that is
    /// false under every value of their domains (`parameter` holding the ones
    /// it supplies), rejects every configuration of every walk below: the
    /// walk evaluates it on each configuration it does not skip, and skips
    /// only configurations sharing a rejected one's values of it. And whether
    /// `found` yields depends on the statics only through the `where`
    /// condition, which is all a walk reads of them, so a static the
    /// condition does not read is tried at its first candidate only.
    fn search(
        &self,
        fixed: &[(&str, u64)],
        parameter: &dyn Fn(&str) -> Option<u64>,
        found: &dyn Fn(&NativeSpecialization) -> Option<NativeSpecialization>,
    ) -> Option<NativeSpecialization> {
        let mut conjuncts = Vec::new();
        let mut read = Vec::new();
        if let Some(constraint) = &self.constraint {
            constraint.conjuncts(&mut conjuncts);
            constraint.dimensions(&mut read);
        }
        let candidates = self.static_candidates();
        let domains = self
            .statics
            .iter()
            .map(
                |name| match fixed.iter().find(|(candidate, _)| *candidate == name) {
                    Some((_, value)) => (vec![*value], true),
                    None if read.contains(name) => (candidates.clone(), false),
                    None => (vec![candidates[0]], false),
                },
            )
            .collect::<Vec<_>>();
        let mut assigned = self
            .statics
            .iter()
            .zip(&domains)
            .filter(|(_, (_, fixed))| *fixed)
            .map(|(name, (values, _))| (name.clone(), values[0]))
            .collect();
        let bounds = self.parameter_bounds();
        let bounds = |name: &str| {
            let bound = bounds.get(name).copied().flatten()?;
            Some(parameter(name).map_or(bound, |value| (value, value)))
        };
        let reads = conjuncts
            .iter()
            .map(|conjunct| {
                let mut names = Vec::new();
                conjunct.dimensions(&mut names);
                self.statics
                    .iter()
                    .enumerate()
                    .filter(|(_, name)| names.contains(name))
                    .map(|(index, _)| index)
                    .collect()
            })
            .collect();
        let search = Search {
            domains,
            conjuncts,
            reads,
            parameter,
            bounds: &bounds,
            found,
        };
        self.search_from(0, &search, &mut assigned)
    }

    /// Whether no assignment extending `assigned` can yield: a top-level
    /// conjunct is refuted at `assigned`, or every value of one further
    /// static is refuted by some conjunct that reads no other.
    fn refuted(
        &self,
        search: &Search<'_>,
        assigned: &std::collections::BTreeMap<String, u64>,
    ) -> bool {
        let refutes = |conjunct: &NativeCondition, open: Option<(&str, u64)>| {
            let dimension = |dimension: &str| match open {
                Some((name, value)) if name == dimension => Some(value),
                _ => assigned.get(dimension).copied(),
            };
            let known = |name: &str| dimension(name).map(|value| (value, value));
            conjunct.decided(&dimension, &search.parameter) == Some(false)
                || conjunct.bounded(&known, &search.bounds) == NativeBounded::Always(false)
        };
        // The values of each static not yet assigned that no conjunct refutes.
        let mut open: Vec<Option<Vec<bool>>> = vec![None; self.statics.len()];
        for (conjunct, reads) in search.conjuncts.iter().zip(&search.reads) {
            if refutes(conjunct, None) {
                return true;
            }
            let mut unknown = reads
                .iter()
                .filter(|index| !assigned.contains_key(&self.statics[**index]));
            match (unknown.next(), unknown.next()) {
                (Some(&index), None) => {
                    let values = &search.domains[index].0;
                    let alive = open[index].get_or_insert_with(|| vec![true; values.len()]);
                    for (alive, value) in alive.iter_mut().zip(values) {
                        if *alive && refutes(conjunct, Some((&self.statics[index], *value))) {
                            *alive = false;
                        }
                    }
                    if !alive.contains(&true) {
                        return true;
                    }
                }
                _ => {}
            }
        }
        false
    }

    fn search_from(
        &self,
        depth: usize,
        search: &Search<'_>,
        assigned: &mut std::collections::BTreeMap<String, u64>,
    ) -> Option<NativeSpecialization> {
        let Some(name) = self.statics.get(depth) else {
            let statics = assigned
                .iter()
                .fold(NativeSpecialization::new(), |statics, (name, value)| {
                    statics.with_static(name.clone(), *value)
                });
            return (search.found)(&statics);
        };
        let (values, fixed) = &search.domains[depth];
        for &value in values {
            assigned.insert(name.clone(), value);
            if !self.refuted(search, assigned) {
                if let Some(found) = self.search_from(depth + 1, search, assigned) {
                    return Some(found);
                }
            }
        }
        if !fixed {
            assigned.remove(name);
        }
        None
    }

    /// Visit the admissible specializations at `statics` (the cartesian
    /// product of the parameter domains in declaration order, filtered by
    /// the `where` condition) in that order until `visit` returns false.
    /// Their number is the product of the parameter domains, so a caller
    /// takes what it needs of them here (the nearest to one, the distinct
    /// values of a field), never all at once.
    fn walk_admissible(
        &self,
        statics: &NativeSpecialization,
        visit: impl FnMut(&NativeSpecialization) -> bool,
    ) -> Result<(), NativeSpecializationError> {
        self.walk_admissible_while(statics, || true, visit)
    }

    /// Cancellation is checked for rejected prefixes too, so a sparse legal
    /// domain cannot strand its caller between admissible configurations.
    fn walk_admissible_while(
        &self,
        statics: &NativeSpecialization,
        keep_going: impl FnMut() -> bool,
        visit: impl FnMut(&NativeSpecialization) -> bool,
    ) -> Result<(), NativeSpecializationError> {
        self.walk(statics, &[], false, &entry_held(statics), None, None, keep_going, visit)
    }

    /// Visit, until `visit` returns false, the first admissible
    /// configuration at `statics` every prefix of which `within` holds of,
    /// for each assignment of the `leading` parameters (each an entry
    /// parameter, `None`, or a launch's, `Some(ordinal)`, with its name)
    /// that one such configuration takes. A prefix is the statics with the
    /// parameters walked so far, those of one value known throughout, so
    /// the last is the whole configuration; one `within` refuses is not
    /// extended. The assignments come in the order of the walk of
    /// [`Self::walk_admissible`] with the `leading` parameters moved first,
    /// in the order given. What a caller that tells configurations apart by
    /// the leading parameters alone needs, its condition false at every
    /// configuration extending a prefix it is false at: the walk follows
    /// the leading assignments, never the product of the other domains.
    fn walk_admitted_within(
        &self,
        statics: &NativeSpecialization,
        leading: &[(Option<usize>, &str)],
        mut within: impl FnMut(&NativeSpecialization) -> bool,
        visit: impl FnMut(&NativeSpecialization) -> bool,
    ) -> Result<(), NativeSpecializationError> {
        self.walk(statics, leading, true, &entry_held(statics), None, Some(&mut within), || true, visit)
    }

    /// Visit, until `visit` returns false, the first admissible
    /// configuration at `statics` holding each admitted assignment of the
    /// entry-wide parameters `leading` names (names it holds that are not
    /// one are ignored): what a caller reading only those parameters can
    /// tell apart, with no walk over the product of the others once one of
    /// their completions is admitted. The assignments come in the order of
    /// the walk of [`Self::walk_admissible`] with those parameters moved
    /// first, keeping their declared order.
    fn walk_admitted_of(
        &self,
        statics: &NativeSpecialization,
        leading: &[String],
        visit: impl FnMut(&NativeSpecialization) -> bool,
    ) -> Result<(), NativeSpecializationError> {
        let first = self
            .params
            .iter()
            .filter(|parameter| leading.contains(&parameter.name))
            .map(|parameter| (None, parameter.name.as_str()))
            .collect::<Vec<_>>();
        self.walk(statics, &first, true, &entry_held(statics), None, None, || true, visit)
    }

    /// Visit, until `visit` returns false, the admissible specializations
    /// that change from `base` exactly the `moved` parameters (each an
    /// entry parameter, `None`, or a launch's, `Some(ordinal)`, with its
    /// name): every other parameter as `base` values it, each moved one
    /// walking its declared values other than `base`'s. What a caller
    /// moving a few parameters of a configuration needs, with no walk over
    /// the product of the others, nor over the assignments that keep some
    /// moved parameter where it was. The moved parameters walk first in the
    /// order given, each over its values in declaration order, the last
    /// varying fastest.
    ///
    /// With `after` (the values of the moved parameters, in that order, of
    /// an assignment the walk yields), the walk resumes strictly after it:
    /// what sorts at or before it is passed over a depth at a time, never
    /// visited, so a walk taken up in batches costs, per batch, the
    /// prefixes it reads for the batch and no more. `keep_going` is asked
    /// at every prefix the walk reads.
    fn walk_admissible_moving(
        &self,
        base: &NativeSpecialization,
        moved: &[(Option<usize>, &str)],
        after: Option<&[u64]>,
        keep_going: impl FnMut() -> bool,
        visit: impl FnMut(&NativeSpecialization) -> bool,
    ) -> Result<(), NativeSpecializationError> {
        if let Some(after) = after {
            assert_eq!(after.len(), moved.len(), "a walk resumes after an assignment of its moved parameters");
        }
        let walked = |launch: Option<usize>, parameter: &NativeParameter| {
            let at = match launch {
                None => base.param(&parameter.name),
                Some(launch) => base.launch_param(launch, &parameter.name),
            };
            if moved.contains(&(launch, parameter.name.as_str())) {
                return Ok(parameter.values.iter().copied().filter(|value| Some(*value) != at).collect());
            }
            held_at(parameter, at)
        };
        self.walk(base, moved, false, &walked, after, None, keep_going, visit)
    }

    /// The walk of [`Self::walk_admissible_while`], or, with `first` the
    /// entry-wide parameters of [`Self::walk_admitted_of`] and `led`, or,
    /// with `walked` and `after`, that of [`Self::walk_admissible_moving`]:
    /// each parameter is walked over the values `walked` gives it, none
    /// leaving nothing to walk; the `first` parameters walk first, in that
    /// order, and with `led` each admitted configuration ends the walk over
    /// the parameters after them; with `after`, an assignment of the first
    /// parameters, what sorts at or before it is passed over; with
    /// `within`, that of [`Self::walk_admitted_within`]. A prefix
    /// is not extended once the `where` condition, read with the parameters
    /// not yet walked unknown, is false ([`NativeCondition::decided`]), or
    /// `within` refuses it: the work follows what the conditions leave
    /// open, not the product of the domains.
    fn walk(
        &self,
        statics: &NativeSpecialization,
        first: &[(Option<usize>, &str)],
        led: bool,
        walked: &dyn Fn(Option<usize>, &NativeParameter) -> Result<Vec<u64>, NativeSpecializationError>,
        after: Option<&[u64]>,
        within: Option<&mut dyn FnMut(&NativeSpecialization) -> bool>,
        keep_going: impl FnMut() -> bool,
        visit: impl FnMut(&NativeSpecialization) -> bool,
    ) -> Result<(), NativeSpecializationError> {
        self.enumerable()?;
        let mut base = NativeSpecialization::new();
        for name in &self.statics {
            let value = statics
                .static_value(name)
                .ok_or_else(|| NativeSpecializationError::MissingStatic(name.clone()))?;
            base = base.with_static(name.clone(), value);
        }
        if let Some(name) = statics
            .statics()
            .keys()
            .find(|name| !self.statics.contains(name))
        {
            return Err(NativeSpecializationError::UnknownStatic(name.clone()));
        }
        let declared = self
            .params
            .iter()
            .map(|parameter| (None, parameter))
            .chain(self.launches.iter().enumerate().flat_map(|(launch, declaration)| {
                declaration.params.iter().map(move |parameter| (Some(launch), parameter))
            }))
            .collect::<Vec<_>>();
        let leading = first
            .iter()
            .filter_map(|(launch, name)| {
                declared.iter().find(|(at, parameter)| at == launch && parameter.name == *name)
            })
            .copied()
            .collect::<Vec<_>>();
        let lead = led.then_some(leading.len());
        let domains = leading
            .iter()
            .copied()
            .chain(declared.iter().copied().filter(|(launch, parameter)| {
                !first.iter().any(|(at, name)| at == launch && *name == parameter.name)
            }))
            .collect::<Vec<_>>();
        // The values each parameter is walked over.
        let values = domains
            .iter()
            .map(|(launch, parameter)| walked(*launch, parameter))
            .collect::<Result<Vec<_>, _>>()?;
        if values.iter().any(Vec::is_empty) {
            return Ok(());
        }
        // Where `after` takes each of the first parameters it assigns.
        let after = after.map(|after| {
            after
                .iter()
                .zip(&values)
                .map(|(value, candidates)| {
                    candidates
                        .iter()
                        .position(|candidate| candidate == value)
                        .expect("a walk resumes after an assignment it yields")
                })
                .collect::<Vec<_>>()
        });
        let valued = |specialization: NativeSpecialization, (launch, parameter): &(Option<usize>, &NativeParameter), value| match launch {
            None => specialization.with_param(parameter.name.clone(), value),
            Some(launch) => specialization.with_launch_param(*launch, parameter.name.clone(), value),
        };
        // The prefix `within` reads holds the parameters of one value from
        // the start, and each other one while the walk assigns it.
        let within = within.map(|condition| Within {
            prefix: domains
                .iter()
                .zip(&values)
                .filter(|(_, values)| values.len() == 1)
                .fold(base.clone(), |prefix, (parameter, values)| valued(prefix, parameter, values[0])),
            condition,
        });
        let configuration = domains
            .iter()
            .zip(&values)
            .fold(base, |configuration, (parameter, values)| valued(configuration, parameter, values[0]));
        // The position a name in `where` is walked at; none when two
        // parameters share it, which the condition then reads as unknown.
        let mut owners = std::collections::BTreeMap::<&str, Option<usize>>::new();
        for (position, (_, parameter)) in domains.iter().enumerate() {
            owners
                .entry(parameter.name.as_str())
                .and_modify(|owner| *owner = None)
                .or_insert(Some(position));
        }
        let launch_keys = domains
            .iter()
            .map(|(launch, parameter)| launch.map(|launch| (launch, parameter.name.clone())))
            .collect::<Vec<_>>();
        let resuming = after.is_some();
        let mut walk = Walk {
            implementation: self,
            configuration,
            domains,
            values,
            owners,
            launch_keys,
            lead,
            after: after.unwrap_or_default(),
            within,
            keep_going,
            visit,
        };
        let verdict = walk.verdict(0);
        if verdict == Some(false) || !walk.within() {
            return Ok(());
        }
        walk.descend(0, verdict, resuming).map(|_| ())
    }
}

/// The values a walk takes `parameter` over: `held` alone when given, which
/// must be one it declares, else every declared value.
fn held_at(
    parameter: &NativeParameter,
    held: Option<u64>,
) -> Result<Vec<u64>, NativeSpecializationError> {
    match held {
        Some(value) if parameter.values.contains(&value) => Ok(vec![value]),
        Some(value) => Err(NativeSpecializationError::OutsideDomain {
            parameter: parameter.name.clone(),
            value,
        }),
        None => Ok(parameter.values.clone()),
    }
}

/// The entry-wide parameters `statics` values, held at those values by a
/// walk; launch parameters are not.
fn entry_held(
    statics: &NativeSpecialization,
) -> impl Fn(Option<usize>, &NativeParameter) -> Result<Vec<u64>, NativeSpecializationError> + '_ {
    |launch, parameter| {
        held_at(parameter, launch.is_none().then(|| statics.param(&parameter.name)).flatten())
    }
}

/// How a walk's frame ends: its caller goes on, the whole walk is over, or
/// the frames below position `0` are over and that frame takes its next
/// value.
enum Flow {
    Continue,
    Stop,
    Resume(usize),
}

/// One walk of an implementation's admissible configurations: the
/// parameters in `domains` order, each over its `values`, the last varying
/// fastest, in `configuration`.
struct Walk<'w, K, V> {
    implementation: &'w NativeImplementation,
    configuration: NativeSpecialization,
    domains: Vec<(Option<usize>, &'w NativeParameter)>,
    values: Vec<Vec<u64>>,
    owners: std::collections::BTreeMap<&'w str, Option<usize>>,
    launch_keys: Vec<Option<(usize, String)>>,
    lead: Option<usize>,
    /// The position in `values` of each of the first parameters of the
    /// assignment the walk resumes after; empty when it does not.
    after: Vec<usize>,
    within: Option<Within<'w>>,
    keep_going: K,
    visit: V,
}

/// The condition of [`NativeImplementation::walk_admitted_within`] and the
/// prefix it reads: the statics and the parameters assigned so far.
struct Within<'w> {
    condition: &'w mut dyn FnMut(&NativeSpecialization) -> bool,
    prefix: NativeSpecialization,
}

impl<K: FnMut() -> bool, V: FnMut(&NativeSpecialization) -> bool> Walk<'_, K, V> {
    /// Whether the `where` condition holds, does not, or is not yet decided,
    /// with the parameters before position `assigned` walked and the rest
    /// unknown, those of one value known throughout.
    fn verdict(&self, assigned: usize) -> Option<bool> {
        let Some(constraint) = &self.implementation.constraint else {
            return Some(true);
        };
        let parameter = |name: &str| {
            let position = self.owners.get(name).copied().flatten()?;
            if position >= assigned && self.values[position].len() > 1 {
                return None;
            }
            match self.domains[position].0 {
                None => self.configuration.param(name),
                Some(launch) => self.configuration.launch_param(launch, name),
            }
        };
        constraint.decided(&|name| self.configuration.static_value(name), &parameter)
    }

    /// Whether the walk's `within` condition, if any, holds of its prefix.
    fn within(&mut self) -> bool {
        self.within.as_mut().is_none_or(|within| (within.condition)(&within.prefix))
    }

    /// Walk the parameters from `depth` on, `verdict` being the condition's
    /// at the prefix before it: a condition decided true stays so. On the
    /// `edge` the prefix is that of the assignment the walk resumes after:
    /// this depth's values before that assignment's are passed over, and
    /// once the whole assignment is the prefix, all that extends it.
    fn descend(
        &mut self,
        depth: usize,
        verdict: Option<bool>,
        edge: bool,
    ) -> Result<Flow, NativeSpecializationError> {
        if edge && depth == self.after.len() {
            return Ok(Flow::Continue);
        }
        if depth == self.domains.len() {
            // The walk holds the declared statics and values every
            // parameter from its declaration, so the `where` condition
            // alone admits: read whole, as validation reads it, never taken
            // from a prefix's verdict.
            if !self.implementation.where_holds(&self.configuration)? {
                return Ok(Flow::Continue);
            }
            if !(self.visit)(&self.configuration) {
                return Ok(Flow::Stop);
            }
            return Ok(match self.lead {
                Some(0) => Flow::Stop,
                Some(lead) => Flow::Resume(lead - 1),
                None => Flow::Continue,
            });
        }
        let flow = self.extend(depth, verdict, edge);
        // A parameter of one value stays in the prefix throughout.
        if let Some(within) = self.within.as_mut().filter(|_| self.values[depth].len() > 1) {
            match &self.launch_keys[depth] {
                None => within.prefix.params.remove(&self.domains[depth].1.name),
                Some(key) => within.prefix.launch_params.remove(key),
            };
        }
        flow
    }

    /// Walk the parameter at `depth` over its values, and from each the
    /// parameters after it ([`Self::descend`]).
    fn extend(
        &mut self,
        depth: usize,
        verdict: Option<bool>,
        edge: bool,
    ) -> Result<Flow, NativeSpecializationError> {
        let first = if edge { self.after[depth] } else { 0 };
        for step in first..self.values[depth].len() {
            if !(self.keep_going)() {
                return Ok(Flow::Stop);
            }
            let value = self.values[depth][step];
            match &self.launch_keys[depth] {
                None => {
                    let name = &self.domains[depth].1.name;
                    *self.configuration.params.get_mut(name).expect("every parameter was valued") = value;
                    if let Some(within) = &mut self.within {
                        match within.prefix.params.get_mut(name) {
                            Some(held) => *held = value,
                            None => {
                                within.prefix.params.insert(name.clone(), value);
                            }
                        }
                    }
                }
                Some(key) => {
                    *self
                        .configuration
                        .launch_params
                        .get_mut(key)
                        .expect("every launch parameter was valued") = value;
                    if let Some(within) = &mut self.within {
                        match within.prefix.launch_params.get_mut(key) {
                            Some(held) => *held = value,
                            None => {
                                within.prefix.launch_params.insert(key.clone(), value);
                            }
                        }
                    }
                }
            }
            let verdict = if verdict == Some(true) { verdict } else { self.verdict(depth + 1) };
            if verdict == Some(false) || !self.within() {
                continue;
            }
            match self.descend(depth + 1, verdict, edge && step == first)? {
                Flow::Continue => {}
                Flow::Resume(at) if at == depth => {}
                flow => return Ok(flow),
            }
        }
        Ok(Flow::Continue)
    }
}

/// One static search: each static's values, in declaration order (with
/// whether it is fixed), the `where` condition's top-level conjuncts with
/// the statics each reads, the parameter values supplied and the parameter
/// bounds they narrow.
struct Search<'s> {
    domains: Vec<(Vec<u64>, bool)>,
    conjuncts: Vec<&'s NativeCondition>,
    reads: Vec<Vec<usize>>,
    parameter: &'s dyn Fn(&str) -> Option<u64>,
    bounds: &'s dyn Fn(&str) -> Option<(u64, u64)>,
    found: &'s dyn Fn(&NativeSpecialization) -> Option<NativeSpecialization>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParameterSummary {
    /// Authored parameter ordinal and tuple path. The summary is leaf-flat;
    /// generated bindings group leaves by these canonical coordinates.
    pub source: u32,
    pub path: Vec<u32>,
    pub name: String,
    pub kind: ParameterSummaryKind,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ParameterSummaryKind {
    Tensor {
        access: TensorAccess,
        rank: u32,
        element: ElementSummary,
    },
    Scalar(DType),
    Index,
    Range,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ElementSummary {
    /// A fixed dtype or packed representation, by registry name.
    Fixed(String),
    /// Bound at `for_device` time by an element parameter name.
    Parameter(String),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResultSummary {
    /// Ordinal tuple path; empty for a non-tuple result.
    pub path: Vec<u32>,
    pub kind: ResultSummaryKind,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ResultSummaryKind {
    Tensor { rank: u32, element: ElementSummary },
    Scalar(DType),
    Index,
    Range,
}

impl ResultSummaryKind {
    pub fn class(&self) -> ResultClass {
        match self {
            Self::Tensor { .. } => ResultClass::Tensor,
            Self::Scalar(_) => ResultClass::Scalar,
            Self::Index => ResultClass::Index,
            Self::Range => ResultClass::Range,
        }
    }
}

pub(crate) mod internals {
    //! W1-owned. Must satisfy: private arenas, region-qualified node ids,
    //! typed registry ids, content-derived stable identities, and no
    //! constructor reachable from outside `seismic-lang` other than
    //! `check` and the bundle decoder. Every field other than the owners,
    //! the semantic hash and the sources is the bundle's checked section.

    use super::{Diagnostics, EntryInfo, NativeImplementation, SourceError, SourceSet};
    use crate::entry::{ElementBindings, LogicalEntry};
    use crate::ids::{EntryId, ModuleHash, ModuleId, ProgramId};

    #[derive(Debug)]
    pub(crate) struct Module {
        pub(crate) id: ModuleId,
        /// The owner of every `FunctionId` and `FamilyId` below.
        pub(crate) program: ProgramId,
        pub(crate) semantic_hash: ModuleHash,
        /// Shared with every entry built from the module (its program's
        /// subject), never copied per entry.
        pub(crate) sources: std::sync::Arc<SourceSet>,
        pub(crate) entries: Vec<EntryInfo>,
        pub(crate) native_implementations: Vec<NativeImplementation>,
        pub(crate) entry_families: Vec<usize>,
        pub(crate) definitions: Vec<crate::check::ir::Definition>,
        pub(crate) families: Vec<crate::check::ir::Family>,
        /// The module constants (`const NAME = INTEGER`), in source order.
        pub(crate) constants: Vec<(String, u64)>,
        /// The module constant functions (`const NAME(P, ..) = EXPR`), in
        /// source order.
        pub(crate) constant_functions: Vec<super::ConstantFunction>,
    }

    pub(crate) fn check<E>(
        sources: SourceSet,
        read: &mut super::NativeReader<'_, E>,
    ) -> Result<(Module, super::NativeSources), super::CheckFailure<E>> {
        let id = ModuleId::fresh();
        crate::check::check_closed(sources, id, ProgramId::fresh(), read, false)
    }

    pub(crate) fn check_cpu_only<E>(
        sources: SourceSet,
        read: &mut super::NativeReader<'_, E>,
    ) -> Result<(Module, super::NativeSources), super::CheckFailure<E>> {
        let id = ModuleId::fresh();
        crate::check::check_closed(sources, id, ProgramId::fresh(), read, true)
    }

    impl Module {
        pub(crate) fn semantic_hash(&self) -> ModuleHash {
            self.semantic_hash
        }
        pub(crate) fn entries(&self) -> &[EntryInfo] {
            &self.entries
        }
        pub(crate) fn entry(
            &self,
            entry: EntryId,
            bindings: &ElementBindings,
        ) -> Result<LogicalEntry, SourceError> {
            assert_eq!(
                entry.module(),
                self.id,
                "CheckedModule received an EntryId owned by another module (§13.3.2)"
            );
            assert!(
                entry.index() < self.entries.len(),
                "CheckedModule received an EntryId outside its entry arena (§13.3.2)"
            );
            crate::check::build_entry(self, entry, bindings)
                .map_err(|diagnostic| SourceError::new(Diagnostics::single(diagnostic)))
        }
        pub(crate) fn sources(&self) -> &SourceSet {
            &self.sources
        }
    }
}

#[cfg(test)]
mod native_tests {
    use super::*;

    /// The configurations a test's domain admits at `statics`, in walk order.
    fn walked(
        native: &NativeImplementation,
        statics: &NativeSpecialization,
    ) -> Result<Vec<NativeSpecialization>, NativeSpecializationError> {
        let mut walked = Vec::new();
        native.walk_admissible(statics, |configuration| {
            walked.push(configuration.clone());
            true
        })?;
        Ok(walked)
    }

    #[test]
    fn a_repeat_block_dispatches_in_order_on_metal_and_vulkan() {
        let check = |target: &str| {
            let launch = |name: &str, indent: &str| {
                format!(
                    "{indent}launch {name}:\n{indent}    threadgroups (1, 1, 1)\n{indent}    threads_per_threadgroup (1, 1, 1)\n"
                )
            };
            check_source(SourceSet::new(vec![SourceFile {
                path: "scale.seismic".into(),
                text: format!(
                    "fn scale[N](x: &tensor[N] f32) -> tensor[N] f32:\n    return to_owned(x)\n\nnative scale for {target} from \"scale.{target}\":\n{}    repeat (ceil_div(N, 4)):\n{}{}{}",
                    launch("prepare", "    "),
                    launch("decode", "        "),
                    launch("attend", "        "),
                    launch("merge", "    "),
                ),
            }]))
        };
        for (target, backend) in [("metal", BackendName::Metal), ("vulkan", BackendName::Vulkan)] {
            let module = check(target).unwrap();
            let native = module
                .native_implementation(module.entries()[0].id, backend)
                .unwrap();
            assert_eq!(
                native.dispatch_order(2).collect::<Vec<_>>(),
                [0, 1, 2, 1, 2, 3]
            );
            assert_eq!(native.dispatch_order(0).collect::<Vec<_>>(), [0, 3]);
        }
        let refused = format!("{:?}", check("cuda").err().unwrap());
        assert!(
            refused.contains("`repeat` is not implemented for cuda"),
            "{refused}"
        );
    }

    /// Terms are names for expressions: a declaration that names them checks
    /// to the implementation of the one that writes them out, wherever a
    /// native expression or condition may stand.
    #[test]
    fn named_terms_check_to_the_declaration_that_writes_them_out() {
        let check = |body: &str| {
            let module = check_source(SourceSet::new(vec![SourceFile {
                path: "scale.seismic".into(),
                text: format!(
                    "fn scale[N](x: &tensor[N] f32) -> tensor[N] f32:\n    return to_owned(x)\n\nnative scale for metal from \"scale.metal\":\n    static (N)\n    params (PARTS in [1, 2, 4] default 1)\n{body}"
                ),
            }]))
            .map_err(|error| format!("{error:?}"))?;
            Ok::<_, String>(
                module
                    .native_implementation(module.entries()[0].id, BackendName::Metal)
                    .unwrap()
                    .clone(),
            )
        };
        let named = check(
            "    let MOST = ceil_div(64, N)\n    let SPARE = (MOST - PARTS) * N - 1\n    let ROUNDS = max(1, ceil_div(N, SPARE))\n    where PARTS <= MOST\n    scratch window bytes (SPARE * 4) when ROUNDS > 1\n    launch prepare when ROUNDS > 1:\n        threadgroups (MOST, 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n        shared_bytes (SPARE)\n    repeat (ROUNDS):\n        launch attend:\n            threadgroups (ceil_div(N, 32), PARTS, 1)\n            threads_per_threadgroup (min(SPARE, 32), 1, 1)\n",
        )
        .unwrap();
        let written = check(
            "    where PARTS <= ceil_div(64, N)\n    scratch window bytes (((ceil_div(64, N) - PARTS) * N - 1) * 4) when max(1, ceil_div(N, (ceil_div(64, N) - PARTS) * N - 1)) > 1\n    launch prepare when max(1, ceil_div(N, (ceil_div(64, N) - PARTS) * N - 1)) > 1:\n        threadgroups (ceil_div(64, N), 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n        shared_bytes ((ceil_div(64, N) - PARTS) * N - 1)\n    repeat (max(1, ceil_div(N, (ceil_div(64, N) - PARTS) * N - 1))):\n        launch attend:\n            threadgroups (ceil_div(N, 32), PARTS, 1)\n            threads_per_threadgroup (min((ceil_div(64, N) - PARTS) * N - 1, 32), 1, 1)\n",
        )
        .unwrap();
        // Each source is its own module; everything else is equal.
        assert_eq!(
            named,
            NativeImplementation {
                entry: named.entry,
                ..written
            }
        );

        let launch = "    launch scale:\n        threadgroups (1, 1, 1)\n        threads_per_threadgroup (1, 1, 1)\n";
        for (terms, message) in [
            (
                "    let N = 4\n",
                "term `N` is already a dimension, a parameter or a term",
            ),
            ("    let PARTS = 4\n", "term `PARTS` is already"),
            ("    let A = 1\n    let A = 2\n", "term `A` is already"),
            ("    let A = B + 1\n    let B = 2\n", "references `B`"),
            ("    let A = ROWS\n", "references `ROWS`"),
        ] {
            let refused = check(&format!("{terms}{launch}")).unwrap_err();
            assert!(refused.contains(message), "{terms}: {refused}");
        }
    }

    #[test]
    fn scratch_charge_evaluates_guards_and_charges_exactly() {
        let rows = || NativeNatExpr::Dimension("M".into());
        let scratch = NativeScratch {
            name: "groups".into(),
            bytes: NativeNatExpr::Mul(Box::new(rows()), Box::new(NativeNatExpr::Constant(4))),
            sync: false,
            when: Some(NativeCondition::And(
                Box::new(NativeCondition::Compare {
                    comparison: CmpOp::Gt,
                    left: rows(),
                    right: NativeNatExpr::Constant(16),
                }),
                Box::new(NativeCondition::Compare {
                    comparison: CmpOp::Le,
                    left: rows(),
                    right: NativeNatExpr::Constant(64),
                }),
            )),
            operand: None,
            emission: None,
        };
        let at = |value: u64| {
            scratch
                .charge(&|name| (name == "M").then_some(value), &|_| None)
                .unwrap()
        };
        assert_eq!([at(16), at(32), at(64), at(128)], [1, 128, 256, 1]);
        assert_eq!(scratch.dimensions(), vec!["M".to_owned()]);
        let overflow = NativeScratch {
            name: "overflow".into(),
            bytes: NativeNatExpr::Mul(
                Box::new(rows()),
                Box::new(NativeNatExpr::Constant(u64::MAX)),
            ),
            sync: false,
            when: None,
            operand: None,
            emission: None,
        };
        assert_eq!(
            overflow.charge(&|_| Some(2), &|_| None),
            Err(NativeEvalError::Arithmetic)
        );
    }

    fn source(native: &str) -> SourceSet {
        let mut sources = SourceSet::default();
        sources.push(SourceFile {
            path: "ops.seismic".to_owned(),
            text: format!(
                "fn scale[N](x: &tensor[N] f32, factor: f32, output: &mut tensor[N] f32):\n    parallel for i in 0..N:\n        output[i] = x[i] * factor\n\n{native}"
            ),
        });
        sources
    }

    #[test]
    fn observed_composed_products_survive_entry_monomorphization() {
        let mut sources = SourceSet::default();
        sources.push(SourceFile {
            path: "shapes.seismic".into(),
            text: "fn dimensions[NK, GV, W](q: &tensor[(2 * NK + NK * GV) * W] f32, p: &tensor[NK * GV] f32, w: &tensor[W] f32):\n    let value = w[0]\n".into(),
        });
        let module = check_source(sources).expect("composed observations determine dimensions");
        let entry = module
            .entry(
                module.entry_named("dimensions").unwrap(),
                &ElementBindings::default(),
            )
            .expect("monomorphization retains the same dimension equations");
        let plan = entry
            .schema()
            .compile_dimension_inference(entry.arena(), &crate::expr::PartialAssignment::new());
        let mut values = crate::expr::compiled::InvocationValues::new();
        plan.infer(&[40, 6, 4], &mut values)
            .expect("all dimensions solve before checking original equations");
        assert!(
            plan.infer(
                &[41, 6, 4],
                &mut crate::expr::compiled::InvocationValues::new()
            )
            .is_err()
        );
    }

    #[test]
    fn private_parallel_storage_does_not_require_shared_write_authority() {
        let mut sources = SourceSet::default();
        sources.push(SourceFile {
            path: "private.seismic".into(),
            text: "fn update[N, W](x: &tensor[N, W] f32, output: &mut tensor[N, W] f32):\n    parallel for i in 0..N:\n        let mut row = to_owned(x[i])\n        for j in 0..W:\n            row[j] = row[j] + 1.0\n        output[i] = row\n".into(),
        });
        let module = check_source(sources).expect("private writes and disjoint publication check");
        module
            .entry(
                module.entry_named("update").unwrap(),
                &ElementBindings::default(),
            )
            .expect("lowering preserves checked private and shared ownership");
    }

    #[test]
    fn shared_parallel_storage_still_requires_disjoint_writes() {
        let mut sources = SourceSet::default();
        sources.push(SourceFile {
            path: "shared.seismic".into(),
            text: "fn update[N](output: &mut tensor[N] f32):\n    parallel for i in 0..N:\n        output[0] = 1.0\n".into(),
        });
        assert!(check_source(sources).is_err());
    }

    #[test]
    fn native_implementation_attaches_to_the_portable_entry() {
        let module = check_source(source(
            "native scale for metal from \"scale.metal\":\n    launch scale:\n        threadgroups (ceil_div(N, 256), 1, 1)\n        threads_per_threadgroup (256, 1, 1)\n",
        ))
        .expect("native declaration should check");
        let entry = &module.entries()[0];
        let native = module
            .native_implementation(entry.id, BackendName::Metal)
            .expect("native implementation");
        assert_eq!(entry.dimensions, ["N"]);
        assert_eq!(native.source_path, "scale.metal");
        assert_eq!(native.launches.len(), 1);
        assert_eq!(native.launches[0].kernel, "scale");
        assert!(matches!(
            native.launches[0].groups[0],
            NativeNatExpr::CeilDiv(_, _)
        ));
        assert_eq!(native.launches[0].shared_bytes, NativeNatExpr::Constant(0));
    }

    const SPECIALIZED: &str = "native scale for cuda from \"scale.cu\":\n    static (N)\n    params (arithmetic PARTS in [1, 2, 4] default 1, WIDTH in [64, 128] default 64)\n    where PARTS * WIDTH <= N and WIDTH >= 64\n    scratch partials bytes (PARTS * N * 4)\n    launch scale_partial:\n        threadgroups (ceil_div(N, WIDTH), PARTS, 1)\n        threads_per_threadgroup (WIDTH, 1, 1)\n        shared_bytes (max(WIDTH * 4, 256))\n    launch scale_merge:\n        threadgroups (ceil_div(N, 256), 1, 1)\n        threads_per_threadgroup (min(N, 256), 1, 1)\n";

    #[test]
    fn specialized_multi_launch_declaration_checks() {
        let module = check_source(source(SPECIALIZED)).expect("specialized declaration checks");
        let entry = &module.entries()[0];
        let native = module
            .native_implementation(entry.id, BackendName::Cuda)
            .expect("cuda native implementation");
        assert_eq!(native.statics, ["N"]);
        assert_eq!(native.params.len(), 2);
        assert!(native.params[0].arithmetic);
        assert!(!native.params[1].arithmetic);
        assert_eq!(native.params[1].values, [64, 128]);
        assert!(matches!(native.constraint, Some(NativeCondition::And(..))));
        assert_eq!(native.scratch[0].name, "partials");
        assert_eq!(native.launches.len(), 2);
        assert_eq!(native.launches[1].kernel, "scale_merge");
    }

    #[test]
    fn launch_parameters_have_independent_scopes_and_domains() {
        let module = crate::native_source::check_fixture(source(
            "native scale for metal from \"scale.metal\":\n    params (BOUND in [8, 16] default 8)\n    launch small when N < BOUND:\n        params (ROWS in [1, 2] default 1)\n        threadgroups (ceil_div(N, ROWS), 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n    launch large when N >= BOUND:\n        params (ROWS in [4, 8] default 4)\n        threadgroups (ceil_div(N, ROWS), 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n",
        ), &[])
        .expect("launch-local parameters check");
        let native = module
            .native_implementation(module.entries()[0].id, BackendName::Metal)
            .unwrap();
        let configurations = walked(native, &NativeSpecialization::new()).unwrap();
        assert_eq!(configurations.len(), 8);
        let default = native
            .default_specialization_without_device(&NativeSpecialization::new()).unwrap()
            .unwrap();
        assert_eq!(default.launch_param(0, "ROWS"), Some(1));
        assert_eq!(default.launch_param(1, "ROWS"), Some(4));
        assert!(matches!(
            native.validate(&default.clone().with_launch_param(1, "ROWS", 2)),
            Err(NativeSpecializationError::OutsideLaunchDomain { launch: 1, .. })
        ));
    }

    /// A launch `alike` another computes each row as that launch computes it
    /// alone: neither declares a reduction order (`arithmetic` parameter) of
    /// its own, and both read the same ones, the native's. A `when` that
    /// reads one only selects the launch.
    #[test]
    fn alike_launches_share_their_reduction_orders() {
        // The one-row launch's clauses and extent; the `alike` launch's
        // `when` condition, clauses before its `alike` line, and extent.
        let declaration = |params: &str, one: (&str, &str), several: (&str, &str, &str)| {
            source(&format!(
                concat!(
                    "native scale for metal from \"scale.metal\":\n{params}",
                    "    launch one when N < 2:\n",
                    "{one_clauses}",
                    "        threadgroups (ceil_div(N, {one_extent}), 1, 1)\n",
                    "        threads_per_threadgroup (32, 1, 1)\n",
                    "    launch several when {when}:\n",
                    "{several_clauses}",
                    "        alike (one)\n",
                    "        threadgroups (ceil_div(N, {several_extent}), 1, 1)\n",
                    "        threads_per_threadgroup (32, 1, 1)\n",
                ),
                params = params,
                one_clauses = one.0,
                one_extent = one.1,
                when = several.0,
                several_clauses = several.1,
                several_extent = several.2,
            ))
        };
        let both = "    params (arithmetic LANES in [16, 8] default 16, arithmetic SPLIT in [1, 2] default 1)\n";
        let reads_split = "        reads (SPLIT)\n";
        // The `alike` launch's `when` reads a setting neither launch reads
        // otherwise: it selects, and no order is read.
        let module = crate::native_source::check_fixture(
            declaration(both, ("", "LANES"), ("N >= 2 and N >= SPLIT", "", "LANES")),
            &[],
        )
        .expect("launches reading the same orders check");
        let native = module
            .native_implementation(module.entries()[0].id, BackendName::Metal)
            .unwrap();
        assert_eq!(native.launches[0].alike, None);
        assert_eq!(native.launches[1].alike, Some(0));
        let refused = [
            (
                "an order one reads and the other does not",
                declaration(both, (reads_split, "LANES"), ("N >= 2", "", "LANES")),
                "must read the same reduction orders",
            ),
            (
                "an order of its own",
                declaration(
                    "    params (arithmetic SPLIT in [1, 2] default 1)\n",
                    ("", "SPLIT"),
                    ("N >= 2", "        params (arithmetic LANES in [8, 16] default 8)\n", "LANES * SPLIT"),
                ),
                "of its own",
            ),
        ];
        for (what, declaration, expected) in refused {
            let error = crate::native_source::check_fixture(declaration, &[]).expect_err(what);
            assert!(error.to_string().contains(expected), "{what}: {error}");
        }
    }

    /// A `staging` launch is recorded on the checked launch, and a launch
    /// cannot be both `staging` and `alike`.
    #[test]
    fn a_staging_launch_is_declared_and_is_not_alike() {
        let declaration = |several_clauses: &str| {
            source(&format!(
                concat!(
                    "native scale for metal from \"scale.metal\":\n",
                    "    launch one when N < 2:\n",
                    "        threadgroups (N, 1, 1)\n",
                    "        threads_per_threadgroup (32, 1, 1)\n",
                    "    launch several when N >= 2:\n",
                    "{several_clauses}",
                    "        threadgroups (N, 1, 1)\n",
                    "        threads_per_threadgroup (32, 1, 1)\n",
                ),
                several_clauses = several_clauses,
            ))
        };
        let module = crate::native_source::check_fixture(declaration("        staging\n"), &[])
            .expect("a staging launch checks");
        let native = module
            .native_implementation(module.entries()[0].id, BackendName::Metal)
            .unwrap();
        assert!(!native.launches[0].staging);
        assert!(native.launches[1].staging);
        let error = crate::native_source::check_fixture(declaration("        alike (one)\n        staging\n"), &[])
            .expect_err("a launch is not both");
        assert!(error.to_string().contains("not both"), "{error}");
    }

    /// A range on a call-time dimension leaves unreachable exactly the
    /// launches no value in it activates; static and empty ranges are refused.
    #[test]
    fn a_range_reaches_only_the_launches_its_values_activate() {
        let module = check_source(source(
            "native scale for metal from \"scale.metal\":\n    launch small when N < 8:\n        threadgroups (N, 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n    launch large when N >= 8:\n        threadgroups (N, 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n",
        ))
        .expect("conditional launches check");
        let native = module
            .native_implementation(module.entries()[0].id, BackendName::Metal)
            .unwrap();
        let reached = |specialization: &NativeSpecialization| {
            native.validate(specialization).unwrap();
            [0, 1].map(|launch| native.reachable(specialization, launch))
        };
        assert_eq!(reached(&NativeSpecialization::new()), [true, true]);
        assert_eq!(
            reached(&NativeSpecialization::new().with_range("N", 1, 7)),
            [true, false]
        );
        assert_eq!(
            reached(&NativeSpecialization::new().with_range("N", 8, 8)),
            [false, true]
        );
        assert_eq!(
            reached(&NativeSpecialization::new().with_range("N", 7, 8)),
            [true, true]
        );
        assert!(matches!(
            native.validate(&NativeSpecialization::new().with_range("N", 5, 4)),
            Err(NativeSpecializationError::EmptyRange { .. })
        ));
        let fixed = check_source(source(
            "native scale for metal from \"scale.metal\":\n    static (N)\n    launch all:\n        threadgroups (N, 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n",
        ))
        .expect("static native checks");
        let fixed = fixed
            .native_implementation(fixed.entries()[0].id, BackendName::Metal)
            .unwrap();
        assert!(matches!(
            fixed.validate(&NativeSpecialization::new().with_static("N", 4).with_range("N", 4, 4)),
            Err(NativeSpecializationError::RangedStatic(name)) if name == "N"
        ));
    }

    #[test]
    fn ordinary_boolean_shape_domain_is_retained_and_not_split() {
        let module = check_source(SourceSet::new(vec![SourceFile {
            path: "boolean-domain.seismic".into(),
            text: "fn choose[N, FLAG](x: &tensor[N] f32, flag: &tensor[FLAG + 1] f32) -> tensor[N] f32 where FLAG >= 0 and (FLAG == 0 or FLAG == 1):\n    let mut y = tensor[N] f32\n    for i in 0..N:\n        y[i] = x[i]\n    return y\n".into(),
        }])).unwrap();
        let logical = module
            .entry(
                module.entry_named("choose").unwrap(),
                &ElementBindings::new(),
            )
            .unwrap();
        let predicate = logical
            .arena()
            .compile_bool(logical.domain().predicate().node());
        let mut values = crate::expr::compiled::InvocationValues::new();
        for dimension in logical.schema().dimensions() {
            values.bind(dimension.symbol, crate::expr::SymbolValue::Nat(1u64.into()));
        }
        let flag = logical
            .schema()
            .dimensions()
            .iter()
            .find(|dimension| dimension.name == "FLAG")
            .unwrap()
            .symbol;
        for (value, admitted) in [(0u64, true), (1, true), (2, false)] {
            values.bind(flag, crate::expr::SymbolValue::Nat(value.into()));
            assert_eq!(predicate.evaluate(&values).unwrap(), admitted);
        }
        let rejected = check_source(SourceSet::new(vec![SourceFile {
            path: "boolean-call.seismic".into(),
            text: "fn zero_only[N, FLAG](x: &tensor[N] f32) -> tensor[N] f32 where FLAG >= 0 and FLAG == 0:\n    let mut y = tensor[N] f32\n    for i in 0..N:\n        y[i] = x[i]\n    return y\n\nfn unsafe_call[N, FLAG](x: &tensor[N] f32) -> tensor[N] f32 where FLAG >= 0 and (FLAG == 0 or FLAG == 1):\n    return zero_only[FLAG = FLAG](x)\n".into(),
        }]));
        assert!(
            rejected.is_err(),
            "a disjunction cannot establish its zero arm"
        );
    }

    #[test]
    fn integer_min_max_uses_exact_quantity_semantics() {
        let module = check_source(SourceSet::new(vec![SourceFile {
            path: "integer-min-max.seismic".into(),
            text: "fn cap[N](x: &tensor[N] f32) -> i32:\n    return i32(min(N, max(2, 4)))\n"
                .into(),
        }]))
        .unwrap();
        assert!(
            module
                .entry(module.entry_named("cap").unwrap(), &ElementBindings::new())
                .is_ok()
        );
    }





    #[test]
    fn launch_parameters_cannot_escape_their_launch() {
        let sibling = "native scale for metal from \"scale.metal\":\n    launch small:\n        params (ROWS in [1, 2] default 1)\n        threadgroups (ceil_div(N, ROWS), 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n    launch large:\n        threadgroups (ceil_div(N, ROWS), 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n";
        let scratch = "native scale for metal from \"scale.metal\":\n    scratch temporary bytes (ROWS * 4)\n    launch small:\n        params (ROWS in [1, 2] default 1)\n        threadgroups (ceil_div(N, ROWS), 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n";
        for declaration in [sibling, scratch] {
            let error = check_source(source(declaration)).expect_err("launch scope is local");
            assert!(error.to_string().contains("references `ROWS`"), "{error}");
        }
    }

    #[test]
    fn where_conjuncts_keep_launch_ownership() {
        let source_text = |condition: &str| {
            format!(
                "native scale for metal from \"scale.metal\":\n    where {condition}\n    launch small:\n        params (ROWS in [1, 2] default 1)\n        threadgroups (ceil_div(N, ROWS), 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n    launch large:\n        params (TILE in [4, 8] default 4)\n        threadgroups (ceil_div(N, TILE), 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n"
            )
        };
        let module = crate::native_source::check_fixture(source(&source_text("ROWS == 1 and TILE >= 4")), &[]).unwrap();
        let native = module
            .native_implementation(module.entries()[0].id, BackendName::Metal)
            .unwrap();
        let configurations = walked(native, &NativeSpecialization::new()).unwrap();
        assert_eq!(configurations.len(), 2);
        let error =
            crate::native_source::check_fixture(source(&source_text("ROWS < TILE")), &[]).expect_err("cross-launch conjunct");
        assert!(error.to_string().contains("only one launch"), "{error}");
    }

    /// A conjunct that pins a launch's parameters outside its form rejects
    /// whole prefixes of the walk; the configurations and their order are
    /// those of filtering the full product.
    #[test]
    fn rejected_prefixes_leave_the_admissible_configurations_unchanged() {
        let text = "native scale for metal from \"scale.metal\":\n    params (form WIDE in [0, 1] default 0)\n    where (WIDE == 1 or TILE == 4) and (WIDE == 0 or ROWS == 1)\n    launch small when WIDE == 0:\n        params (ROWS in [1, 2, 4] default 1)\n        threadgroups (ceil_div(N, ROWS), 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n    launch large when WIDE == 1:\n        params (TILE in [4, 8] default 4)\n        threadgroups (ceil_div(N, TILE), 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n";
        let module = crate::native_source::check_fixture(source(text), &[]).unwrap();
        let native = module
            .native_implementation(module.entries()[0].id, BackendName::Metal)
            .unwrap();
        let configurations = walked(native, &NativeSpecialization::new()).unwrap();
        let values = configurations
            .iter()
            .map(|configuration| {
                (
                    configuration.param("WIDE").unwrap(),
                    configuration.launch_param(0, "ROWS").unwrap(),
                    configuration.launch_param(1, "TILE").unwrap(),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(
            values,
            [(0, 1, 4), (0, 2, 4), (0, 4, 4), (1, 1, 4), (1, 1, 8)]
        );
        for configuration in &configurations {
            native.validate(configuration).unwrap();
        }
    }

    /// A walk led by some parameters within a condition visits, for each
    /// leading assignment some configuration the condition holds of takes,
    /// the first such configuration, in the walk's order, and extends no
    /// prefix the condition refuses nor any once that one is visited.
    #[test]
    fn a_led_walk_within_a_condition_visits_one_configuration_per_leading_assignment() {
        let text = "native scale for metal from \"scale.metal\":\n    params (form WIDE in [0, 1] default 0)\n    where (WIDE == 1 or TILE == 4) and (WIDE == 0 or ROWS == 1)\n    launch small when WIDE == 0:\n        params (ROWS in [1, 2, 4] default 1)\n        threadgroups (ceil_div(N, ROWS), 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n    launch large when WIDE == 1:\n        params (TILE in [4, 8] default 4)\n        threadgroups (ceil_div(N, TILE), 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n";
        let module = crate::native_source::check_fixture(source(text), &[]).unwrap();
        let native = module
            .native_implementation(module.entries()[0].id, BackendName::Metal)
            .unwrap();
        let values = |configuration: &NativeSpecialization| {
            (
                configuration.param("WIDE"),
                configuration.launch_param(0, "ROWS"),
                configuration.launch_param(1, "TILE"),
            )
        };
        let (mut visited, mut prefixes) = (Vec::new(), Vec::new());
        native
            .walk_admitted_within(
                &NativeSpecialization::new(),
                &[(None, "WIDE"), (Some(0), "ROWS")],
                |prefix| {
                    prefixes.push(values(prefix));
                    prefix.launch_param(0, "ROWS").is_none_or(|rows| rows < 4)
                },
                |configuration| {
                    visited.push(values(configuration));
                    true
                },
            )
            .unwrap();
        assert_eq!(
            visited,
            [(Some(0), Some(1), Some(4)), (Some(0), Some(2), Some(4)), (Some(1), Some(1), Some(4))]
        );
        assert!(
            !prefixes.iter().any(|prefix| matches!(prefix, (_, Some(4), Some(_)) | (Some(1), Some(1), Some(8)))),
            "a refused or visited leading assignment is not extended: {prefixes:?}"
        );
    }

    /// A walk moving some parameters changes exactly those, in the order
    /// given, each over its other declared values; taken up in batches,
    /// each resuming after the last one's final assignment, it visits what
    /// the whole walk does, in its order.
    #[test]
    fn a_moving_walk_resumes_where_its_last_batch_ended() {
        let text = concat!(
            "native scale for metal from \"scale.metal\":\n",
            "    params (A in [1, 2, 3, 4, 5, 6] default 1, B in [5, 6, 7, 8] default 5, C in [1, 2, 3] default 2)\n",
            "    where (A + B + C) % 2 == 0\n",
            "    launch small:\n",
            "        params (ROWS in [1, 2] default 1)\n",
            "        threadgroups (ceil_div(N, A * B * C * ROWS), 1, 1)\n",
            "        threads_per_threadgroup (32, 1, 1)\n",
        );
        let module = crate::native_source::check_fixture(source(text), &[]).unwrap();
        let native = module
            .native_implementation(module.entries()[0].id, BackendName::Metal)
            .unwrap();
        let base = walked(native, &NativeSpecialization::new()).unwrap()[0].clone();
        assert_eq!(
            (base.param("A"), base.param("B"), base.param("C"), base.launch_param(0, "ROWS")),
            (Some(1), Some(5), Some(2), Some(1))
        );
        let moved = [(None, "B"), (None, "A"), (Some(0), "ROWS")];
        let walk = |after: Option<&[u64]>, limit: usize| {
            let mut visited = Vec::new();
            native
                .walk_admissible_moving(&base, &moved, after, || true, |configuration| {
                    assert_eq!(configuration.param("C"), Some(2), "what is not moved stays");
                    visited.push(vec![
                        configuration.param("B").unwrap(),
                        configuration.param("A").unwrap(),
                        configuration.launch_param(0, "ROWS").unwrap(),
                    ]);
                    visited.len() < limit
                })
                .unwrap();
            visited
        };
        let whole = walk(None, usize::MAX);
        assert_eq!(
            whole,
            [
                [6, 2, 2],
                [6, 4, 2],
                [6, 6, 2],
                [7, 3, 2],
                [7, 5, 2],
                [8, 2, 2],
                [8, 4, 2],
                [8, 6, 2],
            ]
        );
        for size in [1, 3] {
            let mut batched = Vec::new();
            loop {
                let batch = walk(batched.last().map(Vec::as_slice), size);
                let ended = batch.len() < size;
                batched.extend(batch);
                if ended {
                    break;
                }
            }
            assert_eq!(batched, whole, "batches of {size}");
        }
        // After the last assignment, nothing is left.
        assert!(walk(Some(&[8, 6, 2][..]), usize::MAX).is_empty());
    }

    /// A form only some statics admit is found by the search that takes its
    /// value: the first statics, in candidate order, at which a configuration
    /// holds it, where the plain search stops at the first admitted statics.
    #[test]
    fn a_form_is_searched_at_the_statics_that_admit_it() {
        let declaration = |condition: &str| {
            format!(
                "native scale for metal from \"scale.metal\":\n    static (N)\n    params (form WIDE in [0, 1] default 0, ROWS in [8, 4] default 8)\n    where N >= 2 and {condition}\n    launch scale:\n        threadgroups (ceil_div(N, ROWS), 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n"
            )
        };
        let module = check_source(source(&declaration(
            "(WIDE == 0 or (N == 96 and ROWS == 4))",
        )))
        .unwrap();
        let native = module
            .native_implementation(module.entries()[0].id, BackendName::Metal)
            .unwrap();
        let first = native.search_statics(&[]).unwrap().unwrap();
        assert_eq!(first.static_value("N"), Some(2));
        let narrow = native.search_form(None, "WIDE", 0).unwrap().unwrap();
        assert_eq!(
            (narrow.static_value("N"), narrow.param("ROWS")),
            (Some(2), Some(8))
        );
        let wide = native.search_form(None, "WIDE", 1).unwrap().unwrap();
        assert_eq!(wide.static_value("N"), Some(96));
        assert_eq!((wide.param("WIDE"), wide.param("ROWS")), (Some(1), Some(4)));
        assert!(native.validate(&wide).is_ok());
        assert!(native.search_form(None, "WIDE", 2).unwrap().is_none());

        let module = check_source(source(&declaration("(WIDE == 0 or N < 1)"))).unwrap();
        let native = module
            .native_implementation(module.entries()[0].id, BackendName::Metal)
            .unwrap();
        assert!(native.search_form(None, "WIDE", 1).unwrap().is_none());
    }

    /// A form value that constrains the statics only through another
    /// parameter it implies is searched under that implication: the statics
    /// it refutes are never walked, and a value no configuration holds is
    /// refuted before any statics are.
    #[test]
    fn a_form_is_searched_under_the_parameters_it_implies() {
        let declaration = |condition: &str| {
            format!(
                "native scale for metal from \"scale.metal\":\n    static (N)\n    params (form RESIDUE in [1, 2] default 1, form PACK in [0, 1] default 0, ROWS in [8, 4] default 8)\n    where N >= 2 and (RESIDUE == 1 or PACK == 1) and (PACK == 0 or ({condition}))\n    launch scale:\n        threadgroups (ceil_div(N, ROWS), 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n"
            )
        };
        let module = check_source(source(&declaration("N % 256 == 0 and ROWS == 4"))).unwrap();
        let native = module
            .native_implementation(module.entries()[0].id, BackendName::Metal)
            .unwrap();
        let packed = native.search_form(None, "RESIDUE", 2).unwrap().unwrap();
        assert_eq!(packed.static_value("N"), Some(256));
        assert_eq!(
            (packed.param("PACK"), packed.param("ROWS")),
            (Some(1), Some(4))
        );
        let module = check_source(source(&declaration("N < 1"))).unwrap();
        let native = module
            .native_implementation(module.entries()[0].id, BackendName::Metal)
            .unwrap();
        assert!(native.search_form(None, "RESIDUE", 2).unwrap().is_none());
    }

    /// Over ranges of the names it reads, a condition is decided only where
    /// every assignment within them decides it alike, and is fallible where
    /// some assignment may not evaluate.
    #[test]
    fn a_condition_is_bounded_over_ranges() {
        use NativeNatExpr::{Constant, Dimension, Parameter, Sub};
        let product = || {
            NativeNatExpr::Mul(
                Box::new(Parameter("ROWS".into())),
                Box::new(Dimension("N".into())),
            )
        };
        let at_most = |left: NativeNatExpr, right: NativeNatExpr| NativeCondition::Compare {
            comparison: CmpOp::Le,
            left,
            right,
        };
        let bounded = |condition: &NativeCondition, n: u64| {
            condition.bounded(&|name| (name == "N").then_some((n, n)), &|name| {
                (name == "ROWS").then_some((4, 8))
            })
        };
        let fits = at_most(product(), Constant(64));
        assert_eq!(bounded(&fits, 8), NativeBounded::Always(true));
        assert_eq!(bounded(&fits, 10), NativeBounded::Infallible);
        assert_eq!(bounded(&fits, 32), NativeBounded::Always(false));
        let under = at_most(
            Sub(Box::new(Constant(6)), Box::new(Parameter("ROWS".into()))),
            Constant(1),
        );
        assert_eq!(bounded(&under, 0), NativeBounded::Fallible);
        // `and` reads its right side only when the left does not decide.
        let guarded =
            NativeCondition::And(Box::new(at_most(product(), Constant(16))), Box::new(under));
        assert_eq!(bounded(&guarded, 8), NativeBounded::Always(false));
    }

    /// A fixed static that no configuration admits refutes the search before
    /// the statics declared ahead of it are enumerated, through a conjunct
    /// false under every parameter value and one static the conjunct reads.
    #[test]
    fn a_search_refutes_a_fixed_static_through_its_conjuncts() {
        let mut sources = SourceSet::default();
        sources.push(SourceFile {
            path: "ops.seismic".to_owned(),
            text: "fn scale[A, B, N](x: &tensor[A] f32, y: &tensor[B] f32, output: &mut tensor[N] f32):\n    parallel for i in 0..N:\n        output[i] = x[0] * y[0]\n\nnative scale for metal from \"scale.metal\":\n    static (A, B, N)\n    params (ROWS in [8, 4] default 8)\n    where A == B and N == B and N * ROWS >= 16\n    launch scale:\n        threadgroups (ceil_div(N, ROWS), 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n".to_owned(),
        });
        let module = check_source(sources).unwrap();
        let native = module
            .native_implementation(module.entries()[0].id, BackendName::Metal)
            .unwrap();
        let found = |fixed: &[(&str, u64)]| {
            native.search_statics(fixed).unwrap().map(|statics| {
                (
                    statics.static_value("A"),
                    statics.static_value("B"),
                    statics.static_value("N"),
                )
            })
        };
        assert_eq!(found(&[]), Some((Some(2), Some(2), Some(2))));
        assert_eq!(found(&[("N", 1)]), None);
        assert_eq!(found(&[("N", 0)]), None);
        assert_eq!(found(&[("A", 64)]), Some((Some(64), Some(64), Some(64))));
    }

    /// Narrowing drops a parameter value every configuration holding it
    /// violates, then the values that relied on it.
    #[test]
    fn narrowing_drops_values_no_configuration_admits() {
        let module = check_source(source(
            "native scale for metal from \"scale.metal\":\n    static (N)\n    params (WIDE in [0, 1] default 0, ROWS in [8, 4] default 8)\n    where (WIDE == 0 or N >= 8) and (ROWS == 8 or WIDE == 1)\n    launch scale:\n        threadgroups (ceil_div(N, ROWS), 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n",
        ))
        .unwrap();
        let native = module
            .native_implementation(module.entries()[0].id, BackendName::Metal)
            .unwrap();
        let domains = |n: u64| {
            native
                .narrowed(&NativeSpecialization::new().with_static("N", n))
                .map(|narrowed| {
                    narrowed
                        .params
                        .iter()
                        .map(|parameter| parameter.values.clone())
                        .collect::<Vec<_>>()
                })
        };
        assert_eq!(domains(2), Some(vec![vec![0], vec![8]]));
        assert_eq!(domains(8), Some(vec![vec![0, 1], vec![8, 4]]));
    }

    /// A partial assignment decides a condition when an operand it can
    /// evaluate settles the result, whichever side that operand is on.
    #[test]
    fn a_condition_is_decided_by_the_operands_it_can_evaluate() {
        let module = check_source(source(
            "native scale for metal from \"scale.metal\":\n    static (N)\n    params (form WIDE in [0, 1] default 0)\n    where (WIDE == 0 or N == 96) and (N <= 512 or WIDE == 1)\n    launch scale:\n        threadgroups (N, 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n",
        ))
        .unwrap();
        let native = module
            .native_implementation(module.entries()[0].id, BackendName::Metal)
            .unwrap();
        let mut conjuncts = Vec::new();
        native
            .constraint
            .as_ref()
            .unwrap()
            .conjuncts(&mut conjuncts);
        let none = |_: &str| None;
        let wide = |name: &str| (name == "WIDE").then_some(1);
        let at = |n: u64| move |name: &str| (name == "N").then_some(n);
        assert_eq!(conjuncts[0].decided(&at(96), &none), Some(true));
        assert_eq!(conjuncts[0].decided(&at(32), &none), None);
        assert_eq!(conjuncts[0].decided(&at(32), &wide), Some(false));
        assert!(conjuncts[0].holds(&at(96), &none).is_err());
        assert_eq!(conjuncts[1].decided(&none, &wide), Some(true));
        assert_eq!(conjuncts[1].decided(&none, &none), None);
    }

    /// A row tile of WARPS * 16 / N tokens, admitted only where it holds a
    /// token (`where N <= WARPS * 16`), as CUDA's prefill sizes its tiles,
    /// and a buffer only the widest configurations charge.
    fn tiled(constraint: &str) -> NativeImplementation {
        let module = check_source(source(&format!(
            "native scale for cuda from \"scale.cu\":\n    static (N)\n    params (arithmetic WARPS in [4, 2, 8, 1] default 4)\n    where {constraint}\n    scratch tiles bytes (ceil_div(N, WARPS * 16 / N) * 4)\n    scratch wide bytes (N * WARPS) when WARPS > 4\n    launch scale:\n        threadgroups (ceil_div(N, WARPS * 16 / N), 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n"
        )))
        .expect("tiled declaration checks");
        module
            .native_implementation(module.entries()[0].id, BackendName::Cuda)
            .unwrap()
            .clone()
    }

    #[test]
    fn scratch_bound_sizes_only_admitted_configurations() {
        let at = |n: u64| move |name: &str| (name == "N").then_some(n);
        // At N = 64, WARPS 2 and 1 are refused, and their tiles would divide
        // by zero; WARPS 4 holds 1 token a tile, 8 holds 2 and alone charges
        // the guarded buffer.
        let native = tiled("N <= WARPS * 16");
        assert_eq!(native.scratch_bound(&at(64)), Ok(vec![256, 512]));
        // At N = 16 every WARPS is admitted.
        assert_eq!(native.scratch_bound(&at(16)), Ok(vec![64, 128]));
        assert_eq!(
            native.scratch_bound(&at(1024)),
            Err(NativeScratchBoundError::Specialization(NativeSpecializationError::Inadmissible))
        );
        assert_eq!(
            native.scratch_bound(&|_| None),
            Err(NativeScratchBoundError::Specialization(NativeSpecializationError::MissingStatic(
                "N".into()
            )))
        );
    }

    #[test]
    fn launch_masks_over_tracks_conditional_launches() {
        let mut sources = SourceSet::default();
        sources.push(SourceFile {
            path: "ops.seismic".to_owned(),
            text: "fn scale[M, N](x: &tensor[M, N] f32, factor: f32, output: &mut tensor[M, N] f32):\n\
                   \x20\x20\x20\x20parallel for i in 0..M:\n\
                   \x20\x20\x20\x20\x20\x20\x20\x20parallel for j in 0..N:\n\
                   \x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20output[i, j] = x[i, j] * factor\n\n\
                   native scale for cuda from \"scale.cu\":\n\
                   \x20\x20\x20\x20static (N)\n\
                   \x20\x20\x20\x20params (arithmetic MODE in [0, 1] default 0, arithmetic UNUSED in [1, 2] default 1)\n\
                   \x20\x20\x20\x20where N >= 16\n\
                   \x20\x20\x20\x20launch always_on:\n\
                   \x20\x20\x20\x20\x20\x20\x20\x20threadgroups (1, 1, 1)\n\
                   \x20\x20\x20\x20\x20\x20\x20\x20threads_per_threadgroup (32, 1, 1)\n\
                   \x20\x20\x20\x20launch mode_one when MODE == 1:\n\
                   \x20\x20\x20\x20\x20\x20\x20\x20threadgroups (1, 1, 1)\n\
                   \x20\x20\x20\x20\x20\x20\x20\x20threads_per_threadgroup (32, 1, 1)\n\
                   \x20\x20\x20\x20launch multi_row when M > 1:\n\
                   \x20\x20\x20\x20\x20\x20\x20\x20threadgroups (1, 1, 1)\n\
                   \x20\x20\x20\x20\x20\x20\x20\x20threads_per_threadgroup (32, 1, 1)\n"
                .to_owned(),
        });
        let module = check_source(sources).expect("conditional launches check");
        let native = module
            .native_implementation(module.entries()[0].id, BackendName::Cuda)
            .unwrap();
        assert_eq!(native.launch_dimensions(), vec!["M".to_owned()]);
        let statics = NativeSpecialization::new().with_static("N", 32);
        // Only MODE is read by `launch.when`, so UNUSED is not cross-producted.
        let configs = native.launch_configurations(&statics).unwrap();
        assert_eq!(configs.len(), 2);
        let at = |m: u64| move |name: &str| match name {
            "N" => Some(32),
            "M" => Some(m),
            _ => None,
        };
        // At M = 1: bit 0 always set, bit 1 set for MODE == 1, bit 2 clear.
        assert_eq!(native.launch_masks_over(&configs, &at(1)), Ok(vec![0b001, 0b011]));
        // At M = 4: bit 2 also set.
        assert_eq!(native.launch_masks_over(&configs, &at(4)), Ok(vec![0b101, 0b111]));
    }

    #[test]
    fn launch_counts_over_expands_repeat_rounds_and_walks_repeat_params() {
        let mut sources = SourceSet::default();
        sources.push(SourceFile {
            path: "ops.seismic".to_owned(),
            text: "fn prefill[M, T, N](x: &tensor[M, N] f32, output: &mut tensor[M, N] f32):\n\
                   \x20\x20\x20\x20parallel for i in 0..M:\n\
                   \x20\x20\x20\x20\x20\x20\x20\x20parallel for j in 0..N:\n\
                   \x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20output[i, j] = x[i, j]\n\n\
                   native prefill for vulkan from \"prefill.comp\":\n\
                   \x20\x20\x20\x20static (N)\n\
                   \x20\x20\x20\x20params (arithmetic STEP in [1, 2] default 1, arithmetic UNUSED in [1, 2] default 1)\n\
                   \x20\x20\x20\x20let ROUNDS = max(1, ceil_div(T, STEP * 16))\n\
                   \x20\x20\x20\x20where N >= 16\n\
                   \x20\x20\x20\x20launch prepare:\n\
                   \x20\x20\x20\x20\x20\x20\x20\x20threadgroups (1, 1, 1)\n\
                   \x20\x20\x20\x20\x20\x20\x20\x20threads_per_threadgroup (32, 1, 1)\n\
                   \x20\x20\x20\x20repeat (ROUNDS):\n\
                   \x20\x20\x20\x20\x20\x20\x20\x20launch attend:\n\
                   \x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20threadgroups (1, 1, 1)\n\
                   \x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20threads_per_threadgroup (32, 1, 1)\n\
                   \x20\x20\x20\x20\x20\x20\x20\x20launch advance when ROUNDS > 1:\n\
                   \x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20threadgroups (1, 1, 1)\n\
                   \x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20threads_per_threadgroup (32, 1, 1)\n\
                   \x20\x20\x20\x20launch merge:\n\
                   \x20\x20\x20\x20\x20\x20\x20\x20threadgroups (1, 1, 1)\n\
                   \x20\x20\x20\x20\x20\x20\x20\x20threads_per_threadgroup (32, 1, 1)\n"
                .to_owned(),
        });
        let module = check_source(sources).expect("repeat launches check");
        let native = module
            .native_implementation(module.entries()[0].id, BackendName::Vulkan)
            .unwrap();
        assert!(native.launch_dimensions().contains(&"T".to_owned()));
        let statics = NativeSpecialization::new().with_static("N", 32);
        // STEP is read by `repeat (ROUNDS)` and `when ROUNDS > 1`, UNUSED is not.
        let configs = native.launch_configurations(&statics).unwrap();
        assert_eq!(configs.len(), 2);
        let at = |t: u64| move |name: &str| match name {
            "N" => Some(32),
            "M" => Some(16),
            "T" => Some(t),
            _ => None,
        };
        // At T = 16: ROUNDS = 1 for both STEP=1 and STEP=2 -> before(1) + body(1)*1 + after(1) = 3.
        assert_eq!(native.launch_counts_over(&configs, &at(16)), Ok(vec![3, 3]));
        // At T = 1600: STEP=1 -> ROUNDS=100 (1 + 2*100 + 1 = 202), STEP=2 -> ROUNDS=50 (1 + 2*50 + 1 = 102).
        assert_eq!(native.launch_counts_over(&configs, &at(1600)), Ok(vec![202, 102]));
    }

    /// Each buffer's largest charge over every configuration of the full
    /// product of the domains that [`NativeImplementation::validate`]
    /// admits, `None` where it admits none: the bound by definition.
    fn brute_scratch_bound(native: &NativeImplementation, n: u64) -> Option<Vec<u64>> {
        let domains = native
            .params
            .iter()
            .map(|parameter| (None, parameter))
            .chain(native.launches.iter().enumerate().flat_map(|(launch, declaration)| {
                declaration.params.iter().map(move |parameter| (Some(launch), parameter))
            }))
            .collect::<Vec<_>>();
        let dimension = |name: &str| (name == "N").then_some(n);
        let mut bound: Option<Vec<u64>> = None;
        let mut steps = vec![0usize; domains.len()];
        loop {
            let configuration = domains.iter().zip(&steps).fold(
                NativeSpecialization::new().with_static("N", n),
                |configuration, ((launch, parameter), &step)| match launch {
                    None => configuration.with_param(parameter.name.clone(), parameter.values[step]),
                    Some(launch) => configuration.with_launch_param(
                        *launch,
                        parameter.name.clone(),
                        parameter.values[step],
                    ),
                },
            );
            if native.validate(&configuration).is_ok() {
                let charges = native.scratch.iter().map(|buffer| {
                    buffer
                        .charge(&dimension, &|name| configuration.param(name))
                        .expect("an admitted configuration is sized")
                });
                bound = Some(match bound {
                    None => charges.collect(),
                    Some(bound) => bound.iter().zip(charges).map(|(a, b)| (*a).max(b)).collect(),
                });
            }
            let Some(position) =
                (0..domains.len()).rev().find(|&position| steps[position] + 1 < domains[position].1.values.len())
            else {
                return bound;
            };
            steps[position] += 1;
            steps[position + 1..].fill(0);
        }
    }

    #[test]
    fn scratch_bound_equals_the_maximum_over_every_admitted_configuration() {
        // STAGES leads the declaration and no buffer reads it; the launch's
        // LANES and ROWS are refused by `where` alongside the entry's. WARPS
        // 1 and 2 at N = 64 are refused, and their tiles divide by zero.
        let module = crate::native_source::check_fixture(source(
            "native scale for cuda from \"scale.cu\":\n    static (N)\n    params (arithmetic STAGES in [1, 2] default 1, arithmetic WARPS in [4, 2, 8, 1] default 4, arithmetic SPLIT in [1, 2, 4] default 1, form PACK in [0, 1] default 0)\n    where N <= WARPS * 16 and (PACK == 0 or LANES == 8) and (SPLIT == 1 or ROWS == 2) and (STAGES == 1 or PACK == 1) and (SPLIT < 4 or WARPS < 8 or LANES == 32)\n    scratch tiles bytes (ceil_div(N, WARPS * 16 / N) * 4)\n    scratch wide bytes (N * WARPS * SPLIT) when WARPS > 4 and PACK == 0\n    scratch packed bytes (N * SPLIT * 3) when PACK == 1\n    launch scale:\n        params (LANES in [16, 8, 32] default 16, ROWS in [1, 2] default 1)\n        threadgroups (ceil_div(N, WARPS * 16 / N) * LANES, ROWS, 1)\n        threads_per_threadgroup (32, 1, 1)\n",
        ), &[])
        .expect("scaled declaration checks");
        let native = module
            .native_implementation(module.entries()[0].id, BackendName::Cuda)
            .unwrap();
        for n in [1, 16, 32, 48, 64, 96, 128, 1024] {
            let at = |name: &str| (name == "N").then_some(n);
            match brute_scratch_bound(native, n) {
                Some(bound) => assert_eq!(native.scratch_bound(&at), Ok(bound), "N = {n}"),
                None => assert_eq!(
                    native.scratch_bound(&at),
                    Err(NativeScratchBoundError::Specialization(
                        NativeSpecializationError::Inadmissible
                    )),
                    "N = {n}"
                ),
            }
        }
    }

    #[test]
    fn scratch_bound_refuses_an_admitted_configuration_it_cannot_size() {
        // A `where` that admits WARPS 2 at N = 64, whose tile holds no token.
        let native = tiled("N <= WARPS * 64");
        assert_eq!(
            native.scratch_bound(&|name: &str| (name == "N").then_some(64)),
            Err(NativeScratchBoundError::Charge {
                scratch: "tiles".into(),
                params: [("WARPS".to_owned(), 2)].into_iter().collect(),
                error: NativeEvalError::Arithmetic,
            })
        );
    }

    #[test]
    fn native_domain_enumerates_admissible_configurations() {
        let module = check_source(source(SPECIALIZED)).expect("specialized declaration checks");
        let native = module
            .native_implementation(module.entries()[0].id, BackendName::Cuda)
            .unwrap();
        let statics = NativeSpecialization::new().with_static("N", 256);
        let admissible = walked(native, &statics).expect("statics are complete");
        // PARTS * WIDTH <= 256 admits (1,64) (1,128) (2,64) (2,128) (4,64).
        assert_eq!(admissible.len(), 5);
        assert!(
            admissible
                .iter()
                .all(|configuration| configuration.static_value("N") == Some(256))
        );
        let default = native.default_specialization_without_device(&statics).unwrap().unwrap();
        assert_eq!(default.param("PARTS"), Some(1));
        assert_eq!(default.param("WIDTH"), Some(64));
        let small = NativeSpecialization::new().with_static("N", 32);
        assert!(matches!(
            native.default_specialization_without_device(&small).unwrap(),
            Err(NativeSpecializationError::Inadmissible)
        ));
        assert!(matches!(native.admits(&small), Err(NativeSpecializationError::Inadmissible)));
        assert!(matches!(
            native.validate(&default.clone().with_param("WIDTH", 96)),
            Err(NativeSpecializationError::OutsideDomain { .. })
        ));
        assert!(matches!(
            native.admits(&NativeSpecialization::new()),
            Err(NativeSpecializationError::MissingStatic(_))
        ));
    }

    /// A default is a listed value, the least or the greatest at which its
    /// condition holds over the statics; a launch's `where` is one more
    /// conjunct of the declaration's.
    #[test]
    fn defaults_are_declared_and_the_walk_starts_from_them() {
        let module = crate::native_source::check_fixture(source(
            "native scale for metal from \"scale.metal\":\n    static (N)\n    params (WIDTH in [64, 128, 256] default least where WIDTH * 4 >= N, ROWS in [1, 2, 4] default 2)\n    launch scale:\n        params (LANES in [8, 16, 32] default greatest where LANES <= 16)\n        where ROWS * LANES <= 32\n        threadgroups (ceil_div(N, WIDTH * ROWS), 1, 1)\n        threads_per_threadgroup (LANES, 1, 1)\n",
        ), &[])
        .expect("declaration checks");
        let native = module
            .native_implementation(module.entries()[0].id, BackendName::Metal)
            .unwrap();
        let at = |n| NativeSpecialization::new().with_static("N", n);
        let small = native.default_specialization_without_device(&at(300)).unwrap().unwrap();
        assert_eq!(
            (small.param("WIDTH"), small.param("ROWS"), small.launch_param(0, "LANES")),
            (Some(128), Some(2), Some(16))
        );
        // No width reaches N: the default has no value.
        assert!(matches!(
            native.default_specialization_without_device(&at(4096)).unwrap(),
            Err(NativeSpecializationError::Default { .. })
        ));
        // The launch's `where` is one of the declaration's conjuncts.
        assert!(walked(native, &at(300))
            .unwrap()
            .iter()
            .all(|configuration| configuration.param("ROWS").unwrap()
                * configuration.launch_param(0, "LANES").unwrap()
                <= 32));
    }

    /// Later parameter defaults may read earlier already-defaulted parameters
    /// in declaration order (entry parameters, then each launch's parameters).
    #[test]
    fn parameter_defaults_evaluate_sequentially() {
        let module = crate::native_source::check_fixture(
            source(
                "native scale for metal from \"scale.metal\":\n    static (N)\n    params (WARPS in [4, 8] default greatest where WARPS * 64 <= N or WARPS == 4, SLICES in [1, 2, 4, 8] default greatest where WARPS % SLICES == 0 and SLICES <= 8)\n    launch scale:\n        params (SUB in [1, 2, 4] default greatest where SLICES % SUB == 0 and SUB <= 2, DOUBLE in [2, 4, 8] default SUB * 2)\n        threadgroups (ceil_div(N, WARPS * 32), 1, 1)\n        threads_per_threadgroup (WARPS * 32, 1, 1)\n",
            ),
            &[],
        )
        .expect("sequential defaults check");
        let native = module
            .native_implementation(module.entries()[0].id, BackendName::Metal)
            .unwrap();
        let at = |n| NativeSpecialization::new().with_static("N", n);
        let small = native.default_specialization_without_device(&at(256)).unwrap().unwrap();
        assert_eq!(
            (
                small.param("WARPS"),
                small.param("SLICES"),
                small.launch_param(0, "SUB"),
                small.launch_param(0, "DOUBLE"),
            ),
            (Some(4), Some(4), Some(2), Some(4))
        );
        let wide = native.default_specialization_without_device(&at(512)).unwrap().unwrap();
        assert_eq!(
            (
                wide.param("WARPS"),
                wide.param("SLICES"),
                wide.launch_param(0, "SUB"),
                wide.launch_param(0, "DOUBLE"),
            ),
            (Some(8), Some(8), Some(2), Some(4))
        );
        // Reading a later (not yet defaulted) parameter is rejected.
        let forward_ref = check_source(source(
            "native scale for metal from \"scale.metal\":\n    static (N)\n    params (A in [1, 2] default B, B in [1, 2] default 1)\n    launch scale:\n        threadgroups (N, 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n",
        ));
        assert!(forward_ref.is_err(), "a default cannot read a parameter declared after it");
    }

    #[test]
    fn defaults_must_name_a_listed_value_over_the_device_and_statics() {
        let launch = "    launch scale:\n        threadgroups (N, 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n";
        let cases = [
            ("    params (ROWS in [1, 2])\n", "expected `default`"),
            ("    params (ROWS in [1, 2] default 3)\n", "is not a listed value"),
            ("    params (ROWS in [1, 2] default N)\n", "is not static"),
            ("    params (ROWS in [1, 2] default least where ROWS > 4)\n", "no listed value satisfies"),
            ("    params (ROWS in [1, 2] default device.no_such_property)\n", "is not a property `metal` provides"),
        ];
        for (params, expected) in cases {
            let declaration = format!("native scale for metal from \"scale.metal\":\n{params}{launch}");
            let error = check_source(source(&declaration)).expect_err(expected).to_string();
            assert!(error.contains(expected), "expected {expected:?}, got {error}");
        }
        let measured = format!(
            "native scale for vulkan from \"vulkan/scale.comp\":\n    params (ROWS in [1, 2] default least where ROWS * 128 <= device.registers_per_group)\n{launch}"
        );
        let error = check_source(source(&measured)).expect_err("a measured property").to_string();
        assert!(error.contains("`device.registers_per_group` is measured"), "{error}");
    }

    /// A default that reads the device but no dimension and no element is
    /// checked as the module is checked, on every device of its backend:
    /// at both values of each capability it reads, and over every whole
    /// number of each count.
    #[test]
    fn device_defaults_are_checked_on_every_device() {
        let declaration = |params: &str| {
            format!(
                "native scale for vulkan from \"vulkan/scale.comp\":\n    params ({params})\n    launch scale:\n        threadgroups (N, 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n"
            )
        };
        for params in [
            "ROWS in [1, 2] default 1 + device.matrix",
            "ROWS in [1, 2] default 2 - device.float16 * device.matrix",
            "ROWS in [1, 2, 4] default least where ROWS * 32 >= device.subgroup_width or ROWS == 4",
            "LANES in [16, 32] default greatest where LANES <= device.subgroup_width or LANES == 16",
            "ROWS in [1, 2, 4] default min(device.subgroup_width, 4) / 4 + 1",
        ] {
            check_source(source(&declaration(params)))
                .unwrap_or_else(|error| panic!("{params}: {error}"));
        }
        for (params, expected) in [
            (
                "ROWS in [1, 2] default 2 + device.matrix",
                "on a device where device.matrix = 1: its value 3 is not a listed value",
            ),
            (
                "ROWS in [1, 2] default 1 + device.float16 + device.matrix",
                "on a device where device.float16 = 1, device.matrix = 1: its value 3",
            ),
            ("LANES in [16, 32] default device.subgroup_width", "on some device it may be 0"),
            ("ROWS in [1, 2] default device.subgroup_width * 2", "may fail to evaluate on some device"),
            (
                "ROWS in [1, 2, 4] default least where ROWS * 32 >= device.subgroup_width",
                "no listed value satisfies its condition on every device",
            ),
            (
                "ROWS in [1, 2] default least where 64 / (ROWS - 1) >= device.subgroup_width or ROWS == 2",
                "its condition may fail to evaluate on some device at 1",
            ),
        ] {
            let error = check_source(source(&declaration(params))).expect_err(params).to_string();
            assert!(error.contains(expected), "{params}: expected {expected:?}, got {error}");
        }
    }

    #[test]
    fn reference_specialization_separates_oracle_from_default() {
        let ok = check_source(source(
            "native scale for cpu from \"cpu/scale.rs\":\n    params (arithmetic form INT8 in [0, 1] default 1 reference 0, ROWS in [8, 4] default 8)\n    launch scale:\n        threadgroups (ceil_div(N, ROWS), 1, 1)\n        threads_per_threadgroup (1, 1, 1)\n",
        ))
        .expect("arithmetic parameter with reference checks");
        let entry = ok.entry_named("scale").unwrap();
        let native = ok.native_implementation(entry, BackendName::Cpu).unwrap();
        let statics = NativeSpecialization::new();
        let default = native.default_specialization_without_device(&statics).unwrap().unwrap();
        let reference = native.reference_specialization_without_device(&statics).unwrap().unwrap();
        assert_eq!(default.param("INT8"), Some(1));
        assert_eq!(default.param("ROWS"), Some(8));
        assert_eq!(reference.param("INT8"), Some(0));
        assert_eq!(reference.param("ROWS"), Some(8));

        // Non-arithmetic parameter with `reference` is rejected.
        let err = check_source(source(
            "native scale for cpu from \"cpu/scale.rs\":\n    params (ROWS in [8, 4] default 8 reference 4)\n    launch scale:\n        threadgroups (ceil_div(N, ROWS), 1, 1)\n        threads_per_threadgroup (1, 1, 1)\n",
        ))
        .expect_err("non-arithmetic reference must be rejected")
        .to_string();
        assert!(err.contains("only permitted on `arithmetic` parameters"), "{err}");
    }

    #[test]
    fn fixing_an_arithmetic_parameter_keeps_reference_specialization_valid() {
        let ok = check_source(source(
            "native scale for vulkan from \"vulkan/scale.comp\":\n    static (N)\n    params (arithmetic LANES in [8, 16, 32] default least where LANES == 32 or N / (32 * LANES) <= 4 reference 32, ROWS in [2, 1, 4] default 2)\n    launch scale:\n        threadgroups (ceil_div(N, ROWS), 1, 1)\n        threads_per_threadgroup (64, 1, 1)\n",
        ))
        .expect("arithmetic parameter with reference checks");
        let entry = ok.entry_named("scale").unwrap();
        let native = ok.native_implementation(entry, BackendName::Vulkan).unwrap();
        let statics = NativeSpecialization::new().with_static("N", 512).with_param("LANES", 8);
        let fixed = DeviceBound(native.clone())
            .with_defaults_at(&statics)
            .unwrap()
            .adjusted::<std::convert::Infallible>(|implementation| {
                implementation
                    .params
                    .iter_mut()
                    .find(|parameter| parameter.name == "LANES")
                    .unwrap()
                    .fix(8);
                Ok(())
            })
            .unwrap();
        let default = fixed.default_specialization(&statics).unwrap();
        let reference = fixed.reference_specialization(&statics).unwrap();
        assert_eq!(default.param("LANES"), Some(8));
        assert_eq!(reference.param("LANES"), Some(8));
    }

    #[test]
    fn with_defaults_at_preserves_dependent_launch_param_reference() {
        let ok = crate::native_source::check_fixture(
            source(
                "native scale for metal from \"scale.metal\":\n    static (N)\n    params (arithmetic PACK in [0, 1] default 1 reference 0)\n    launch scale:\n        params (TALL_K in [64, 128] default greatest where TALL_K == 64 or (TALL_K == 128 and PACK == 0))\n        threadgroups (ceil_div(N, TALL_K), 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n",
            ),
            &[],
        )
        .expect("dependent launch parameter checks");
        let entry = ok.entry_named("scale").unwrap();
        let native = ok.native_implementation(entry, BackendName::Metal).unwrap();
        let statics = NativeSpecialization::new().with_static("N", 512);
        let before = DeviceBound(native.clone());
        let after = before.clone().with_defaults_at(&statics).unwrap();
        let default_before = before.default_specialization(&statics).unwrap();
        let default_after = after.default_specialization(&statics).unwrap();
        let reference_before = before.reference_specialization(&statics).unwrap();
        let reference_after = after.reference_specialization(&statics).unwrap();
        assert_eq!(default_before.param("PACK"), Some(1));
        assert_eq!(default_before.launch_param(0, "TALL_K"), Some(64));
        assert_eq!(default_after, default_before);
        assert_eq!(reference_before.param("PACK"), Some(0));
        assert_eq!(reference_before.launch_param(0, "TALL_K"), Some(128));
        assert_eq!(reference_after, reference_before);
    }

    /// The declared defaults are only the first candidate: at statics where
    /// they violate `where` but another configuration satisfies it, the
    /// default is the first admissible configuration of the walk in which
    /// each parameter tries its default before its other values.
    #[test]
    fn default_is_the_first_admissible_configuration() {
        let module = check_source(source(
            "native scale for metal from \"scale.metal\":\n    static (N)\n    params (ROWS in [2, 1, 4] default 2, LANES in [16, 32] default 16)\n    where ceil_div(N, 32 * LANES) * ROWS <= 8\n    launch scale:\n        threadgroups (ceil_div(N, ROWS), 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n",
        ))
        .expect("declaration checks");
        let native = module
            .native_implementation(module.entries()[0].id, BackendName::Metal)
            .unwrap();
        let at = |n| NativeSpecialization::new().with_static("N", n);
        let narrow = native.default_specialization_without_device(&at(512)).unwrap().unwrap();
        assert_eq!(
            (narrow.param("ROWS"), narrow.param("LANES")),
            (Some(2), Some(16))
        );
        // At N = 4096, ROWS = 2 with LANES = 16 needs 16 packets; ROWS = 2
        // with LANES = 32 needs 8.
        let wide = native.default_specialization_without_device(&at(4096)).unwrap().unwrap();
        assert_eq!(
            (wide.param("ROWS"), wide.param("LANES")),
            (Some(2), Some(32))
        );
        assert_eq!(Some(&wide), walked(native, &at(4096)).unwrap().first());
        assert!(matches!(
            native.default_specialization_without_device(&at(65_536)).unwrap(),
            Err(NativeSpecializationError::Inadmissible)
        ));
    }

    #[test]
    fn conditions_gate_launches_and_scratch_and_restrict_configurations() {
        let module = check_source(source(
            "native scale for cuda from \"scale.cu\":\n    params (PARTS in [1, 2, 4] default 1)\n    where PARTS == 1 or (PARTS >= 2 and PARTS < 4)\n    scratch partials bytes (PARTS * N * 4) when PARTS > 1 and N > 256\n    launch scale_small when N <= 256:\n        threadgroups (1, 1, 1)\n        threads_per_threadgroup (N, 1, 1)\n    launch scale_large when N > 256 or PARTS > 1:\n        threadgroups (ceil_div(N, 256), PARTS, 1)\n        threads_per_threadgroup (256, 1, 1)\n    launch scale_merge:\n        threadgroups (1, 1, 1)\n        threads_per_threadgroup (1, 1, 1)\n",
        ))
        .expect("`when` may read a dimension that is not static");
        let native = module
            .native_implementation(module.entries()[0].id, BackendName::Cuda)
            .unwrap();
        // `where` gained `or`: PARTS 4 is outside it.
        let admissible = walked(native, &NativeSpecialization::new()).unwrap();
        assert_eq!(
            admissible
                .iter()
                .map(|configuration| configuration.param("PARTS").unwrap())
                .collect::<Vec<_>>(),
            [1, 2]
        );
        let at = |n: u64, parts: u64| {
            move |condition: &NativeCondition| {
                condition
                    .holds(&|name| (name == "N").then_some(n), &|name| {
                        (name == "PARTS").then_some(parts)
                    })
                    .unwrap()
            }
        };
        let small = native.launches[0].when.as_ref().unwrap();
        let large = native.launches[1].when.as_ref().unwrap();
        let partials = native.scratch[0].when.as_ref().unwrap();
        assert!(native.launches[2].when.is_none());
        assert!(at(64, 1)(small) && !at(64, 1)(large) && !at(64, 1)(partials));
        assert!(!at(1024, 1)(small) && at(1024, 1)(large) && !at(1024, 1)(partials));
        assert!(at(64, 2)(small) && at(64, 2)(large) && !at(64, 2)(partials));
        assert!(at(1024, 2)(partials));
        let mut read = Vec::new();
        large.dimensions(&mut read);
        assert_eq!(read, ["N"]);
        // `and` and `or` evaluate their right side only when needed.
        let unbound = NativeCondition::Compare {
            comparison: CmpOp::Eq,
            left: NativeNatExpr::Dimension("Z".into()),
            right: NativeNatExpr::Constant(0),
        };
        let never = NativeCondition::Compare {
            comparison: CmpOp::Lt,
            left: NativeNatExpr::Constant(1),
            right: NativeNatExpr::Constant(0),
        };
        let none = |_: &str| None;
        assert_eq!(
            NativeCondition::And(Box::new(never.clone()), Box::new(unbound.clone()))
                .holds(&none, &none),
            Ok(false)
        );
        assert_eq!(
            NativeCondition::Or(Box::new(never), Box::new(unbound)).holds(&none, &none),
            Err(NativeEvalError::Unbound("Z".into()))
        );
    }

    #[test]
    fn vulkan_launch_geometry_reads_only_static_dimensions_and_parameters() {
        let module = check_source(SourceSet::new(vec![SourceFile {
            path: "rows.seismic".to_owned(),
            text: "fn rows[M, N](x: &tensor[M, N] f32) -> tensor[M] f32:\n    let mut output = tensor[M] f32\n    for i in 0..M:\n        output[i] = x[i, 0]\n    return output\n\nnative rows for vulkan from \"vulkan/rows.comp\":\n    static (N)\n    params (WIDTH in [64, 128] default 64)\n    scratch partials bytes (M * 4) when M > 1\n    launch rows when M > 0:\n        threadgroups (ceil_div(M, WIDTH), 1, 1)\n        threads_per_threadgroup (WIDTH, 1, 1)\n        shared_bytes (min(N, 8) * WIDTH * 4)\n".to_owned(),
        }]))
        .expect("group counts, `when` and scratch may read per-call dimensions");
        let native = module
            .native_implementation(module.entries()[0].id, BackendName::Vulkan)
            .expect("vulkan implementation");
        assert_eq!(native.backend.as_str(), "vulkan");
        for (property, expected) in [
            (
                "threads_per_threadgroup (M, 1, 1)",
                "`M` is only known per call",
            ),
            (
                "threads_per_threadgroup (64, 1, 1)\n        shared_bytes (min(M, 8) * 72)",
                "`M` is only known per call",
            ),
        ] {
            let error = check_source(SourceSet::new(vec![SourceFile {
                path: "rows.seismic".to_owned(),
                text: format!("fn rows[M, N](x: &tensor[M, N] f32) -> tensor[M] f32:\n    let mut output = tensor[M] f32\n    for i in 0..M:\n        output[i] = x[i, 0]\n    return output\n\nnative rows for vulkan from \"vulkan/rows.comp\":\n    static (N)\n    launch rows:\n        threadgroups (1, 1, 1)\n        {property}\n"),
            }]))
            .expect_err("per-call launch geometry is rejected on Vulkan");
            let text = error.to_string();
            assert!(
                text.contains(expected) && text.contains("Vulkan fixes the group size"),
                "{text}"
            );
        }
        // The same declaration is admitted for CUDA, where geometry is per launch.
        check_source(SourceSet::new(vec![SourceFile {
            path: "rows.seismic".to_owned(),
            text: "fn rows[M, N](x: &tensor[M, N] f32) -> tensor[M] f32:\n    let mut output = tensor[M] f32\n    for i in 0..M:\n        output[i] = x[i, 0]\n    return output\n\nnative rows for cuda from \"cuda/rows.cu\":\n    launch rows:\n        threadgroups (1, 1, 1)\n        threads_per_threadgroup (M, 1, 1)\n        shared_bytes (min(M, 8) * 72)\n".to_owned(),
        }]))
        .expect("CUDA launch geometry may read per-call dimensions");
    }

    #[test]
    fn lowerings_are_rejected_for_the_native_only_vulkan_backend() {
        let source = |target: &str| {
            SourceSet::new(vec![SourceFile {
                path: "copy.seismic".to_owned(),
                text: format!(
                    "fn copy[N](x: &tensor[N] f32) -> tensor[N] f32:\n    let mut output = tensor[N] f32\n    for i in 0..N:\n        output[i] = x[i]\n    return output\n\nlower copy[N](x: &tensor[N] f32) -> tensor[N] f32\n    for {target}:\n    let mut output = tensor[N] f32\n    for i in 0..N:\n        output[i] = x[i]\n    return output\n"
                ),
            }])
        };
        check_source(source("cpu")).expect("a lowering for a compiler target is admitted");
        let text = check_source(source("vulkan"))
            .expect_err("vulkan has no compiler target")
            .to_string();
        assert!(
            text.contains("`vulkan` runs only native implementations"),
            "{text}"
        );
    }

    #[test]
    fn duplicate_native_implementations_are_rejected() {
        let declaration = "native scale for metal from \"scale.metal\":\n    launch scale:\n        threadgroups (1, 1, 1)\n        threads_per_threadgroup (1, 1, 1)\n";
        let error = check_source(source(&format!("{declaration}\n{declaration}")))
            .expect_err("duplicate implementation must fail");
        assert!(
            error
                .to_string()
                .contains("already has a native implementation")
        );
    }

    /// `unit_columns(U)` has a value only where `U` is a conversion's packed
    /// destination: at a dense destination, the element cast `repack` forms
    /// between dense floats, or a packed representation no conversion packs
    /// into, an implementation reading it does not form, and says so rather
    /// than panicking.
    #[test]
    fn an_implementation_reading_unit_columns_forms_only_at_packed_destinations() {
        let mut sources = SourceSet::default();
        sources.push(SourceFile {
            path: "convert.seismic".to_owned(),
            text: "fn convert[N, K](source: &tensor[N, K] E) -> tensor[N, K] U:\n    return repack[U = U](source)\n\nnative convert for cuda from \"convert.cu\":\n    launch convert:\n        threadgroups (ceil_div(K, 256) * (256 / unit_columns(U)), N, 1)\n        threads_per_threadgroup (32, 1, 1)\n".to_owned(),
        });
        let module = check_source(sources).expect("`unit_columns` reads a conversion destination");
        let entry = module.entry_named("convert").unwrap();
        let native = module.native_implementation(entry, BackendName::Cuda).unwrap();
        let at = |source: RepresentationId, destination: RepresentationId| {
            let bindings = ElementBindings::new().bind("E", source).bind("U", destination);
            (
                module
                    .native_implementation_at(entry, BackendName::Cuda, &bindings)
                    .is_some(),
                native.at_elements(&bindings).is_some(),
            )
        };
        let packed = registry::storage("q4k", registry::Layout::Mma16).unwrap();
        assert_eq!(at(registry::representation("gguf_q4_k").unwrap(), packed), (true, true));
        assert_eq!(
            at(registry::dense(DType::F16), registry::dense(DType::F32)),
            (false, false)
        );
        // A packed representation no conversion packs into has no unit (its
        // 16-column groups have no unit of whole words).
        let unconverted = registry::storage("nvfp4_e2m1_block16", registry::Layout::Packet).unwrap();
        assert_eq!(at(registry::representation("gguf_q4_k").unwrap(), unconverted), (false, false));
    }

    /// A native over several weights, each read as a segmented projection
    /// reads its weights, holds one formation per vector of read values
    /// asked for: never one per combination the registry's representations
    /// give, which is the weights' read tuples to the power of their number.
    #[test]
    fn an_implementation_holds_only_the_formations_asked_for() {
        let mut sources = SourceSet::default();
        let reads = ["QW", "GW", "KW", "VW"]
            .map(|w| format!("row_bytes({w}, codes, 64) + row_bytes({w}, coefficients, 256) + axis({w}, COEFF_GROUP) + form({w}, INT8) + dense_bytes({w})"))
            .join(" + ");
        sources.push(SourceFile {
            path: "project.seismic".to_owned(),
            text: format!(
                "fn project[N](src: &tensor[N] A, dst: &mut tensor[N] A, q: &tensor[N] QW, g: &tensor[N] GW, k: &tensor[N] KW, v: &tensor[N] VW):\n    dst[0:N] = src[0:N]\n\nnative project for cuda from \"project.cu\":\n    launch project:\n        threadgroups ({reads}, 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n"
            ),
        });
        let module = check_source(sources).expect("the projection checks");
        let entry = module.entry_named("project").unwrap();
        let native = module.native_implementation(entry, BackendName::Cuda).unwrap();
        let combinations: usize = ["QW", "GW", "KW", "VW"]
            .iter()
            .map(|weight| {
                let reads: Vec<_> =
                    native.element_reads().into_iter().filter(|(element, _)| element == weight).collect();
                registry::representations()
                    .iter()
                    .filter_map(|info| reads.iter().map(|(_, query)| query.of(info.id)).collect::<Option<Vec<_>>>())
                    .collect::<std::collections::BTreeSet<_>>()
                    .len()
            })
            .product();
        assert!(combinations > 10_000, "{combinations}");
        let formed = || module.bound[0].get().map_or(0, |bound| bound.formed.positions.lock().unwrap().len());
        let at = |q: RepresentationId, rest: RepresentationId| {
            let bindings = ElementBindings::new()
                .bind("A", registry::dense(DType::F32))
                .bind("QW", q)
                .bind("GW", rest)
                .bind("KW", rest)
                .bind("VW", rest);
            let bound = module.native_implementation_at(entry, BackendName::Cuda, &bindings).unwrap();
            assert_eq!(Some(bound), native.at_elements(&bindings).as_ref());
            std::ptr::from_ref(bound)
        };
        let q4k = registry::storage("q4k", registry::Layout::Mma16).unwrap();
        assert_eq!(formed(), 0);
        let packed = at(q4k, q4k);
        assert_eq!((formed(), at(q4k, q4k)), (1, packed), "asked again, it is the one formed");
        let bf16 = at(q4k, registry::dense(DType::BF16));
        assert_ne!(bf16, packed);
        assert_eq!(
            (formed(), at(q4k, registry::dense(DType::F16))),
            (2, bf16),
            "a representation of the same reads shares its formation"
        );
    }

    /// `form(W, NAME)` is the backend's admission of form NAME for the
    /// representation `W` is bound to, and `where` may read it: the
    /// configurations are the implementation's at its bindings, and the
    /// declaration's own are `Unbound`. A name the backend has no form of is
    /// a declaration error.
    #[test]
    fn where_reads_the_forms_of_the_bound_elements() {
        let check = |native: &str| {
            let mut sources = SourceSet::default();
            sources.push(SourceFile {
                path: "ops.seismic".to_owned(),
                text: format!(
                    "fn copy[N](src: &tensor[N] A, dst: &mut tensor[N] A, w: &tensor[N] W):\n    dst[0:N] = src[0:N]\n\n{native}"
                ),
            });
            check_source(sources)
        };
        let declaration = |form: &str| {
            format!(
                "native copy for cuda from \"copy.cu\":\n    params (INT8 in [0, 1] default 0)\n    where INT8 == 0 or form(W, {form}) == 1\n    launch copy:\n        threadgroups (1, 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n"
            )
        };
        let module = check(&declaration("INT8")).expect("`where` reads a CUDA form");
        let entry = module.entry_named("copy").unwrap();
        let native = module.native_implementation(entry, BackendName::Cuda).unwrap();
        let statics = NativeSpecialization::new();
        assert_eq!(
            native.default_specialization_without_device(&statics).unwrap(),
            Err(NativeSpecializationError::Unbound("form(W, INT8)".to_owned()))
        );
        assert!(matches!(
            native.search_statics(&[]),
            Err(NativeSpecializationError::Unbound(_))
        ));
        let int8 = |weight: RepresentationId| {
            let storage = registry::representation_info(weight).name;
            let bindings = ElementBindings::new()
                .bind("A", registry::dense(DType::F32))
                .bind("W", weight);
            let bound = module
                .native_implementation_at(entry, BackendName::Cuda, &bindings)
                .unwrap();
            assert_eq!(Some(bound), native.at_elements(&bindings).as_ref(), "{storage}");
            walked(bound, &statics)
                .unwrap()
                .iter()
                .map(|configuration| configuration.param("INT8").unwrap())
                .collect::<Vec<_>>()
        };
        let mma16 = |storage| registry::storage(storage, registry::Layout::Mma16).unwrap();
        assert_eq!(int8(mma16("q4k")), [0, 1]);
        assert_eq!(int8(mma16("nvfp4g16a4")), [0]);
        assert_eq!(int8(registry::dense(DType::BF16)), [0]);
        for (form, message) in [
            ("INT9", "`INT9` is not a form of `cuda`; its forms are GEMM_FOLD, INT8, GEMV_RECORDS, INT8_LOCAL, INT8_LOCAL_NEGATED"),
            ("PACK", "`PACK` is not a form of `cuda`"),
        ] {
            let error = check(&declaration(form)).expect_err("a misspelled form fails checking");
            assert!(error.to_string().contains(message), "{error}");
        }
        let error = check(&declaration("INT8").replace("form(W,", "form(N,"))
            .expect_err("a form reads an element parameter");
        assert!(error.to_string().contains("`form` reads one of the entry's element parameters"), "{error}");
    }

    /// `elements` lists the dense types a CPU form compiles a stored element
    /// parameter for, and is rejected anywhere else.
    #[test]
    fn cpu_element_coverage_names_stored_element_parameters() {
        let check = |native: &str| {
            let mut sources = SourceSet::default();
            sources.push(SourceFile {
                path: "ops.seismic".to_owned(),
                text: format!(
                    "fn copy[N](src: &tensor[N] A, dst: &mut tensor[N] A, w: &tensor[N] W):\n    let weight = f32(w[0])\n    dst[0:N] = src[0:N]\n\nfn widen[N](w: &tensor[N] W) -> tensor[N] U:\n    return repack[U = U](w)\n\n{native}"
                ),
            });
            check_source(sources)
        };
        let launch = "    launch copy:\n        threadgroups (1, 1, 1)\n        threads_per_threadgroup (1, 1, 1)\n";
        let module = check(&format!(
            "native copy for cpu from \"copy.rs\":\n    elements (A in [f32, u32, i32])\n{launch}"
        ))
        .expect("CPU element coverage checks");
        let native = module
            .native_implementation(module.entry_named("copy").unwrap(), BackendName::Cpu)
            .expect("cpu native implementation");
        assert_eq!(
            native.elements,
            [NativeElementCoverage {
                parameter: "A".to_owned(),
                dtypes: vec![DType::F32, DType::U32, DType::I32]
            }]
        );
        let widen = "    launch widen:\n        threadgroups (1, 1, 1)\n        threads_per_threadgroup (1, 1, 1)\n";
        for (native, message) in [
            (
                format!(
                    "native copy for metal from \"copy.metal\":\n    elements (A in [f32])\n{launch}"
                ),
                "other backends compile each binding",
            ),
            (
                format!(
                    "native copy for cpu from \"copy.rs\":\n    elements (B in [f32])\n{launch}"
                ),
                "`B` is not an element parameter",
            ),
            (
                format!(
                    "native copy for cpu from \"copy.rs\":\n    elements (W in [f32])\n{launch}"
                ),
                "`W` is not stored",
            ),
            (
                format!(
                    "native widen for cpu from \"widen.rs\":\n    elements (U in [f32])\n{widen}"
                ),
                "`U` is not stored",
            ),
            (
                format!(
                    "native copy for cpu from \"copy.rs\":\n    elements (A in [f32, f32])\n{launch}"
                ),
                "`f32` is listed twice",
            ),
            (
                format!(
                    "native copy for cpu from \"copy.rs\":\n    elements (A in [bool])\n{launch}"
                ),
                "`bool` is not a CPU element type",
            ),
            (
                format!(
                    "native copy for cpu from \"copy.rs\":\n    elements (A in [f32], A in [u32])\n{launch}"
                ),
                "declared twice",
            ),
        ] {
            let error = check(&native).expect_err(message).to_string();
            assert!(error.contains(message), "{message}: {error}");
        }
    }

    /// A CPU form binds each element parameter by how the entry uses it: a
    /// store is dense, a read is a weight, a conversion's source is external
    /// and its target packed; a parameter the entry never uses has none, and
    /// its CPU native declaration is rejected.
    #[test]
    fn cpu_element_binding_follows_the_entry_uses() {
        use super::CpuBinding;
        let check = |entry: &str, native: &str| {
            let mut sources = SourceSet::default();
            sources.push(SourceFile {
                path: "ops.seismic".to_owned(),
                text: format!("{entry}\n\n{native}"),
            });
            check_source(sources)
        };
        let launch = "    launch run:\n        threadgroups (1, 1, 1)\n        threads_per_threadgroup (1, 1, 1)\n";
        let binding = |entry: &str, name: &str| {
            let module = check(
                entry,
                &format!("native run for cpu from \"run.rs\":\n{launch}"),
            )
            .expect("every element parameter has a CPU binding");
            module
                .entries()
                .iter()
                .find(|entry| entry.name == "run")
                .expect("the entry")
                .element_domain
                .cpu_binding(name)
        };
        let stored_and_read = "fn run[N](src: &tensor[N] W, dst: &mut tensor[N] A):\n    dst[0] = f32(src[0])";
        assert_eq!(binding(stored_and_read, "A"), Some(CpuBinding::Dense));
        assert_eq!(binding(stored_and_read, "W"), Some(CpuBinding::Weights));
        let converted = "fn run[N](w: &tensor[N] W) -> tensor[N] U:\n    return repack[U = U](w)";
        assert_eq!(binding(converted, "W"), Some(CpuBinding::External));
        assert_eq!(binding(converted, "U"), Some(CpuBinding::Packed));
        // A weight also read as a plain value keeps the binding every read
        // has: a weight view decodes any readable representation.
        let mixed = "fn run[N](w: &tensor[N] W, out: &mut tensor[N] f32):\n    let mut sum = f32(0.0)\n    for i in 0..N:\n        sum = sum + f32(w[i])\n    out[0] = sum + f32(w[0])";
        assert_eq!(binding(mixed, "W"), Some(CpuBinding::Weights));
        let unused = "fn run[N](a: &tensor[N] A, w: &tensor[N] W, out: &mut tensor[N] f32):\n    out[0] = f32(a[0])";
        let error = check(
            unused,
            &format!("native run for cpu from \"run.rs\":\n{launch}"),
        )
        .expect_err("an unused element parameter has no CPU binding")
        .to_string();
        assert!(error.contains("`W` has no CPU binding in `run`"), "{error}");
        check(
            unused,
            &format!("native run for metal from \"run.metal\":\n{launch}"),
        )
        .expect("other backends bind each representation when prepared");
        let emitted_norm = "fn run[N](a: &tensor[N] f32, w: &tensor[N] W, eps: f32) -> tensor[N] f32:\n    let mut out = tensor[N] f32\n    for i in 0..N:\n        out[i] = a[i]\n    return out";
        let operator = "projection quantized for cpu:\n    scratch quantized bytes (N * 4) operand for emits\n    scratch rows bytes (N * 4) operand rows for emits\n";
        let module = check(
            emitted_norm,
            &format!("{operator}\nnative run for cpu from \"run.rs\":\n    project quantized emits (result 0 over (1, N) normed (w, eps))\n{launch}"),
        )
        .expect("an emitted operand norm binds its weight element on CPU");
        let info = module.entries().iter().find(|entry| entry.name == "run").expect("the entry");
        let cpu_impl = module.native_implementation(info.id, crate::registry::BackendName::Cpu).expect("CPU native");
        assert_eq!(info.element_domain.cpu_binding("W"), None);
        assert_eq!(cpu_impl.cpu_binding(info, "W"), Some(CpuBinding::Weights));
        let stored_norm = "fn run[N](w: &mut tensor[N] W, eps: f32) -> tensor[N] f32:\n    w[0] = 0.0\n    let mut out = tensor[N] f32\n    for i in 0..N:\n        out[i] = 0.0\n    return out";
        let error = check(
            stored_norm,
            &format!("{operator}\nnative run for cpu from \"run.rs\":\n    project quantized emits (result 0 over (1, N) normed (w, eps))\n{launch}"),
        )
        .expect_err("a stored tensor is not a CPU weight norm")
        .to_string();
        assert!(error.contains("`w` is not read as a weight in `run`"), "{error}");
        let read_only_activation = "fn run[N](x: &tensor[N] A, w: &tensor[N] W) -> tensor[N] f32:\n    let mut out = tensor[N] f32\n    for i in 0..N:\n        out[i] = f32(x[i]) + f32(w[i])\n    return out";
        let consumer = "projection quantized for cpu:\n    scratch quantized bytes (M * K * 4) operand for rows\n    scratch rows bytes (M * K * 4) operand rows for rows\n    launch form for rows:\n        threadgroups (1, 1, 1)\n        threads_per_threadgroup (1, 1, 1)\n";
        let module = check(
            read_only_activation,
            &format!("{consumer}\nnative run for cpu from \"run.rs\":\n    project quantized rows (W) over (1, N) operand (x)\n{launch}"),
        )
        .expect("a formed operand binds A and its source parameter as dense on CPU");
        let info = module.entries().iter().find(|entry| entry.name == "run").expect("the entry");
        let cpu_impl = module.native_implementation(info.id, crate::registry::BackendName::Cpu).expect("CPU native");
        assert_eq!(info.element_domain.cpu_binding("A"), Some(CpuBinding::Weights));
        assert_eq!(cpu_impl.cpu_binding(info, "A"), Some(CpuBinding::Dense));
        assert_eq!(cpu_impl.cpu_binding(info, "W"), Some(CpuBinding::Weights));
    }

    #[test]
    fn native_implementation_rejects_unknown_contract_facts() {
        let launch = "    launch scale:\n        threadgroups (1, 1, 1)\n        threads_per_threadgroup (1, 1, 1)\n";
        let cases = [
            (
                format!("native missing for metal from \"scale.metal\":\n{launch}"),
                "unknown portable function `missing`",
            ),
            (
                "native scale for metal from \"scale.metal\":\n    launch scale:\n        threadgroups (ceil_div(M, 256), 1, 1)\n        threads_per_threadgroup (256, 1, 1)\n".to_owned(),
                "references `M`, which is neither a dimension, a native parameter nor a constant",
            ),
            (
                format!("native scale for tpu from \"scale.c\":\n{launch}"),
                "unknown native backend `tpu`",
            ),
            (
                format!("native scale for metal from \"scale.metal\":\n    static (K)\n{launch}"),
                "`K` is not a shape dimension of `scale`",
            ),
            (
                format!("native scale for metal from \"scale.metal\":\n    params (N in [1] default 1)\n{launch}"),
                "native parameter `N` shadows a dimension",
            ),
            (
                format!("native scale for metal from \"scale.metal\":\n    params (P in [1, 1] default 1)\n{launch}"),
                "lists 1 twice",
            ),
            (
                format!("native scale for metal from \"scale.metal\":\n    params (P in [1] default 1)\n    where P <= N\n{launch}"),
                "reads dimension `N`, which is not static",
            ),
            (
                format!("native scale for metal from \"scale.metal\":\n    params (P in [1] default 1)\n    where P + 1\n{launch}"),
                "a native `where` condition is a comparison",
            ),
            (
                format!("native scale for metal from \"scale.metal\":\n    params (P in [1] default 1)\n    where P == 1 or P < N\n{launch}"),
                "reads dimension `N`, which is not static",
            ),
            (
                "native scale for metal from \"scale.metal\":\n    launch scale when N:\n        threadgroups (1, 1, 1)\n        threads_per_threadgroup (1, 1, 1)\n".to_owned(),
                "a native `when` condition is a comparison",
            ),
            (
                "native scale for metal from \"scale.metal\":\n    launch scale when N + 1:\n        threadgroups (1, 1, 1)\n        threads_per_threadgroup (1, 1, 1)\n".to_owned(),
                "a native `when` condition is a comparison",
            ),
            (
                "native scale for metal from \"scale.metal\":\n    launch scale when N > 1 and (N < 8 or N):\n        threadgroups (1, 1, 1)\n        threads_per_threadgroup (1, 1, 1)\n".to_owned(),
                "a native `when` condition is a comparison",
            ),
            (
                "native scale for metal from \"scale.metal\":\n    launch scale when M > 1:\n        threadgroups (1, 1, 1)\n        threads_per_threadgroup (1, 1, 1)\n".to_owned(),
                "references `M`, which is neither a dimension, a native parameter nor a constant",
            ),
            (
                format!("native scale for metal from \"scale.metal\":\n    scratch partials bytes (N * 4) when N\n{launch}"),
                "a native `when` condition is a comparison",
            ),
            (
                format!("native scale for metal from \"scale.metal\":\n    scratch partials bytes (N * 4) when Q >= 2\n{launch}"),
                "references `Q`, which is neither a dimension, a native parameter nor a constant",
            ),
            (
                format!("native scale for metal from \"scale.metal\":\n    scratch partials bytes (device.units * 4)\n{launch}"),
                "scratch buffer `partials` reads `device.units`, which has no value before a device is opened",
            ),
            (
                format!("native scale for metal from \"scale.metal\":\n    scratch partials bytes (N * 4) when device.units > 1\n{launch}"),
                "scratch buffer `partials` reads `device.units`, which has no value before a device is opened",
            ),
            (
                "native scale for metal from \"scale.metal\":\n    static (N)\n".to_owned(),
                "expected `launch <kernel>:`",
            ),
        ];

        for (declaration, expected) in cases {
            let error = check_source(source(&declaration))
                .expect_err("invalid native declaration must fail checking");
            assert!(
                error.to_string().contains(expected),
                "expected diagnostic containing {expected:?}, got {error}"
            );
        }
    }

    /// A launch grid is a `&tensor[3] i32` the launch reads, or a 12-byte
    /// scratch buffer of the implementation, on every backend: any other
    /// extent, element, access or scratch declaration is refused.
    #[test]
    fn a_launch_grid_is_three_words_an_earlier_launch_wrote() {
        let declaration = |parameter: &str, scratch: &str, grid: &str, backend: &str| {
            format!(
                "fn fill[N](grid: {parameter}, x: &mut tensor[N] f32):\n    for i in 0..N:\n        x[i] = 0.0\n\nnative fill for {backend} from \"fill.src\":\n{scratch}    launch fill:\n        threadgroups (N, 1, 1)\n        grid ({grid})\n        threads_per_threadgroup (1, 1, 1)\n"
            )
        };
        // A CUDA written grid is a block of the launch's source.
        let check = |text: String| {
            crate::native_source::check_fixture(
                SourceSet::new(vec![SourceFile {
                    path: "fill.seismic".to_owned(),
                    text,
                }]),
                &[],
            )
        };
        for (backend, name) in [
            ("metal", BackendName::Metal),
            ("cuda", BackendName::Cuda),
            ("vulkan", BackendName::Vulkan),
            ("cpu", BackendName::Cpu),
        ] {
            for (scratch, grid, expected) in [
                ("", "grid", LaunchGrid::Parameter("grid".to_owned())),
                ("    scratch written bytes (12)\n", "written", LaunchGrid::Scratch("written".to_owned())),
            ] {
                let module = check(declaration("&tensor[3] i32", scratch, grid, backend)).expect("a three-word grid checks");
                let native = module
                    .native_implementation(module.entries()[0].id, name)
                    .expect("native implementation");
                assert_eq!(native.launches[0].grid, Some(expected), "{backend}");
            }
        }
        for (parameter, scratch, grid, expected) in [
            ("&tensor[4] i32", "", "grid", "must be a `&tensor[3] i32`"),
            ("&tensor[N] i32", "", "grid", "must be a `&tensor[3] i32`"),
            ("&tensor[3] u32", "", "grid", "must be a `&tensor[3] i32`"),
            ("&mut tensor[3] i32", "", "grid", "must be a `&tensor[3] i32`"),
            ("&tensor[3] i32", "    scratch written bytes (16)\n", "written", "must be a scratch buffer of `bytes (12)`"),
            ("&tensor[3] i32", "    scratch written bytes (12) sync\n", "written", "must be a scratch buffer of `bytes (12)`"),
            ("&tensor[3] i32", "    scratch grid bytes (12)\n", "grid", "names both"),
            ("&tensor[3] i32", "", "written", "is not an entry parameter or scratch buffer"),
        ] {
            let error = check(declaration(parameter, scratch, grid, "metal"))
                .expect_err("an inadmissible grid must fail checking");
            assert!(
                error.to_string().contains(expected),
                "{parameter} {scratch:?} {grid}: expected {expected:?}, got {error}"
            );
        }
    }

    /// A resident launch (`launch K resident (BARRIER)`) is declared on a
    /// backend that runs resident launches, with a one-axis work bound, no
    /// written grid and a barrier of `sync` scratch of at least
    /// `RESIDENT_BARRIER_BYTES`; every launch of its kernel is resident.
    #[test]
    fn a_resident_launch_names_a_sync_barrier_on_a_backend_that_runs_it() {
        let declaration = |scratch: &str, launch: &str, backend: &str| {
            format!(
                "fn fill[N](grid: &tensor[3] i32, x: &mut tensor[N] f32):\n    for i in 0..N:\n        x[i] = 0.0\n\nnative fill for {backend} from \"fill.src\":\n{scratch}{launch}"
            )
        };
        let resident = |head: &str, groups: &str, grid: &str| {
            format!("    launch {head}:\n        threadgroups ({groups})\n{grid}        threads_per_threadgroup (32, 1, 1)\n")
        };
        let check = |text: String| {
            crate::native_source::check_fixture(
                SourceSet::new(vec![SourceFile {
                    path: "fill.seismic".to_owned(),
                    text,
                }]),
                &[],
            )
        };
        let barrier = "    scratch barrier bytes (16) sync\n";
        let module = check(declaration(barrier, &resident("fill resident (barrier)", "N, 1, 1", ""), "metal"))
            .expect("a resident launch checks on Metal");
        let native = module
            .native_implementation(module.entries()[0].id, BackendName::Metal)
            .expect("native implementation");
        assert_eq!(
            native.launches[0].resident,
            Some(ResidentLaunch { barrier: "barrier".to_owned() })
        );
        let two = format!(
            "{}{}",
            resident("fill resident (barrier)", "N, 1, 1", ""),
            resident("fill", "N, 1, 1", "")
        );
        for (scratch, launch, backend, expected) in [
            (barrier, resident("fill resident (barrier)", "N, 1, 1", ""), "cuda", "cuda does not"),
            (barrier, resident("fill resident (barrier)", "N, 1, 1", ""), "vulkan", "vulkan does not"),
            (barrier, resident("fill resident (barrier)", "N, 1, 1", ""), "cpu", "cpu does not"),
            (barrier, resident("fill resident (barrier)", "N, 1, 1", "        grid (grid)\n"), "metal", "reads no written grid"),
            (barrier, resident("fill resident (barrier)", "N, 2, 1", ""), "metal", "has one axis"),
            ("    scratch barrier bytes (8) sync\n", resident("fill resident (barrier)", "N, 1, 1", ""), "metal", "at least `bytes (16)`"),
            ("    scratch barrier bytes (16)\n", resident("fill resident (barrier)", "N, 1, 1", ""), "metal", "at least `bytes (16)`"),
            ("    scratch barrier bytes (16) sync when N > 1\n", resident("fill resident (barrier)", "N, 1, 1", ""), "metal", "without `when`"),
            ("", resident("fill resident (barrier)", "N, 1, 1", ""), "metal", "must be a `sync` scratch buffer"),
            (barrier, two, "metal", "not all resident or all dispatched"),
        ] {
            let error = check(declaration(scratch, &launch, backend))
                .expect_err("an inadmissible resident launch must fail checking");
            assert!(
                error.to_string().contains(expected),
                "{backend} {scratch:?} {launch:?}: expected {expected:?}, got {error}"
            );
        }
    }

    /// A record port is a device tensor parameter or tensor result with a
    /// leading record axis, named once, on every backend: anything else is
    /// refused.
    #[test]
    fn a_record_port_is_a_device_tensor_named_once() {
        let declaration = |records: &str, backend: &str| {
            format!(
                "fn scale[M, N](x: &tensor[M, N] f32, served: &host tensor[4] i32, factor: f32) -> tensor[M, N] f32:\n    let mut result = zeros_like(x)\n    parallel for row in 0..M:\n        parallel for column in 0..N:\n            result[row, column] = x[row, column] * factor\n    return result\n\nnative scale for {backend} from \"scale.src\":\n    records ({records})\n    launch scale:\n        threadgroups (M, 1, 1)\n        threads_per_threadgroup (1, 1, 1)\n"
            )
        };
        let check = |text: String| {
            check_source(SourceSet::new(vec![SourceFile {
                path: "scale.seismic".to_owned(),
                text,
            }]))
        };
        let module = check(declaration("x, result 0", "metal")).expect("record ports check");
        let native = module
            .native_implementation(module.entries()[0].id, BackendName::Metal)
            .expect("native implementation");
        assert_eq!(
            native.records,
            vec![RecordPort::Parameter("x".to_owned()), RecordPort::Result(0)]
        );
        for backend in ["vulkan", "cuda", "cpu"] {
            check(declaration("x, result 0", backend)).expect("every backend binds record tables");
        }
        for (records, backend, expected) in [
            ("served", "metal", "record port `served` must be a device tensor"),
            ("factor", "metal", "record port `factor` must be a device tensor"),
            ("y", "metal", "record port `y` is not an entry parameter"),
            ("result 1", "metal", "record port `result 1` is not an entry result"),
            ("x, x", "metal", "record port `x` is listed twice"),
            ("result 0, result 0", "metal", "record port `result 0` is listed twice"),
        ] {
            let error = check(declaration(records, backend))
                .expect_err("an inadmissible record port must fail checking");
            assert!(
                error.to_string().contains(expected),
                "{records} {backend}: expected {expected:?}, got {error}"
            );
        }
    }

    /// A launch's own `records` replaces its native's for that launch, which
    /// then forms its own source (`launch_scoped`); launches of one kernel
    /// list the same record ports.
    #[test]
    fn a_launch_lists_its_own_record_ports() {
        let declaration = |second: &str, kernel: &str| {
            format!(
                "fn scale[M, N](x: &tensor[M, N] f32, factor: f32) -> tensor[M, N] f32:\n    let mut result = zeros_like(x)\n    parallel for row in 0..M:\n        parallel for column in 0..N:\n            result[row, column] = x[row, column] * factor\n    return result\n\nnative scale for metal from \"scale.src\":\n    records (x, result 0)\n    launch scale when M > 1:\n        threadgroups (M, 1, 1)\n        threads_per_threadgroup (1, 1, 1)\n    launch {kernel} when M == 1:\n        {second}\n        threadgroups (M, 1, 1)\n        threads_per_threadgroup (1, 1, 1)\n"
            )
        };
        // A launch-scoped native's launches take their code parameters from
        // its source, which the fixture forms.
        let check = |text: String| {
            crate::native_source::check_fixture(
                SourceSet::new(vec![SourceFile {
                    path: "scale.seismic".to_owned(),
                    text,
                }]),
                &[],
            )
        };
        let module = check(declaration("records (result 0)", "scale_one")).expect("a launch's own record ports check");
        let native = module
            .native_implementation(module.entries()[0].id, BackendName::Metal)
            .expect("native implementation");
        assert_eq!(native.launch_records(0), [RecordPort::Parameter("x".to_owned()), RecordPort::Result(0)]);
        assert_eq!(native.launch_records(1), [RecordPort::Result(0)]);
        assert!(native.launch_scoped(), "launches of different record ports form their own sources");
        let error = check(declaration("records (result 0)", "scale"))
            .expect_err("launches of one kernel must list the same record ports");
        assert!(error.to_string().contains("launches of kernel `scale` list different record ports"), "{error}");
    }

    /// A launch condition is one `i32` word the host writes, on a backend
    /// that encodes each run's launches (`BackendName::encodes_runs`): word
    /// 0 of a `&tensor[1] i32` (`(w)`), or word INDEX of a `&tensor[N] i32`
    /// (`(w[INDEX])`, INDEX a constant below N). Any other element, rank,
    /// access, index past the extent, or backend, is refused.
    #[test]
    fn a_launch_condition_is_one_word_a_run_encoding_backend_reads() {
        let declaration = |clause: &str, word: &str, parameter: &str, backend: &str| {
            format!(
                "fn fill[N](whole: {parameter}, x: &mut tensor[N] f32):\n    for i in 0..N:\n        x[i] = 0.0\n\nnative fill for {backend} from \"fill.src\":\n    launch fill:\n        threadgroups (N, 1, 1)\n        {clause} ({word})\n        threads_per_threadgroup (1, 1, 1)\n"
            )
        };
        let check = |text: String| {
            check_source(SourceSet::new(vec![SourceFile {
                path: "fill.seismic".to_owned(),
                text,
            }]))
        };
        for (clause, encoded) in [("unless", Encoded::WhileClear), ("if", Encoded::WhileSet)] {
            for (word, parameter, index) in
                [("whole", "&tensor[1] i32", 0), ("whole[0]", "&tensor[1] i32", 0), ("whole[2]", "&tensor[3] i32", 2)]
            {
                for backend in BackendName::ALL {
                    let checked = check(declaration(clause, word, parameter, backend.as_str()));
                    if !backend.encodes_runs() {
                        let error = checked.expect_err("a backend encoding no run refuses a condition");
                        let expected = format!("{} does not encode each run", backend.as_str());
                        assert!(error.to_string().contains(&expected), "{clause} on {backend:?}: got {error}");
                        continue;
                    }
                    let module = checked.expect("a one-word condition checks");
                    let native = module
                        .native_implementation(module.entries()[0].id, backend)
                        .expect("native implementation");
                    assert_eq!(
                        native.launches[0].conditions,
                        [LaunchCondition {
                            word: "whole".to_owned(),
                            index,
                            encoded,
                        }],
                        "{clause} ({word}) on {backend:?}"
                    );
                }
            }
            for (word, parameter, expected) in [
                ("whole", "&tensor[1] f32", "must be a word of a `&tensor[N] i32`"),
                ("whole", "&mut tensor[1] i32", "must be a word of a `&tensor[N] i32`"),
                ("whole", "&tensor[1, 1] i32", "must be a word of a `&tensor[N] i32`"),
                ("whole[1]", "&tensor[1] i32", "`whole[1]` indexes past its `&tensor[1] i32`"),
                ("whole[3]", "&tensor[3] i32", "`whole[3]` indexes past its `&tensor[3] i32`"),
                ("whole[0]", "&tensor[N] i32", "of a constant N"),
            ] {
                let error = check(declaration(clause, word, parameter, "metal"))
                    .expect_err("an inadmissible condition must fail checking");
                assert!(
                    error.to_string().contains(expected),
                    "{clause} {word} {parameter}: expected {expected:?}, got {error}"
                );
            }
        }
        // A conjunction names each word once; distinct words of one tensor
        // are distinct conditions.
        for second in ["if", "unless"] {
            let repeated = declaration("unless", "whole", "&tensor[1] i32", "metal")
                .replace("unless (whole)\n", &format!("unless (whole)\n        {second} (whole[0])\n"));
            let error = check(repeated).expect_err("a word named twice must fail checking");
            assert!(error.to_string().contains("`whole[0]` is named twice"), "{second}: got {error}");
        }
        let distinct = declaration("unless", "whole[0]", "&tensor[2] i32", "metal")
            .replace("unless (whole[0])\n", "unless (whole[0])\n        if (whole[1])\n");
        let module = check(distinct).expect("distinct words of one tensor check");
        let native = module.native_implementation(module.entries()[0].id, BackendName::Metal).unwrap();
        assert_eq!(native.launches[0].conditions.iter().map(|condition| condition.index).collect::<Vec<_>>(), [0, 1]);
        assert!(Encoded::WhileSet.encodes(1) && !Encoded::WhileSet.encodes(0));
        assert!(Encoded::WhileClear.encodes(0) && !Encoded::WhileClear.encodes(1));
    }

    /// A written grid's word gates no launch, its own or another, on any
    /// backend (`NativeLaunch::grid`).
    #[test]
    fn a_written_grids_word_gates_no_launch() {
        let declaration = |backend: &str, launches: &str| {
            format!(
                "fn fill[N](grid: &tensor[3] i32, x: &mut tensor[N] f32):\n    for i in 0..N:\n        x[i] = 0.0\n\nnative fill for {backend} from \"fill.src\":\n{launches}"
            )
        };
        let check = |text: String| {
            check_source(SourceSet::new(vec![SourceFile {
                path: "fill.seismic".to_owned(),
                text,
            }]))
        };
        let gridded = "    launch fill:\n        threadgroups (N, 1, 1)\n        grid (grid)\n        threads_per_threadgroup (1, 1, 1)\n";
        for backend in BackendName::ALL {
            for launches in [
                gridded.replace("grid (grid)\n", "grid (grid)\n        if (grid[1])\n"),
                format!("{gridded}    launch other:\n        threadgroups (1, 1, 1)\n        unless (grid[0])\n        threads_per_threadgroup (1, 1, 1)\n"),
            ] {
                let error = check(declaration(backend.as_str(), &launches)).expect_err("a grid word's condition fails");
                assert!(error.to_string().contains("a written grid's word gates no launch"), "{backend:?}: got {error}");
            }
        }
    }

    #[test]
    fn equivalent_family_bodies_propagate_renamed_element_bindings() {
        let module = check_source(SourceSet::new(vec![SourceFile {
            path: "repack.seismic".to_owned(),
            text: "fn repack_weight[N](source: &tensor[N] E) -> tensor[N] U:\n    return repack[U = U](source)\n\nfn repack_weight[N](source: &tensor[N] T) -> tensor[N] V:\n    return repack[U = V](source)\n"
                .to_owned(),
        }]))
        .expect("equivalent generic spellings form one checked family");
        let entry = module.entry_named("repack_weight").unwrap();
        let bindings = ElementBindings::new()
            .bind("E", registry::representation("gguf_q8_0").unwrap())
            .bind("U", registry::representation("q8g32s").unwrap());
        let logical = module
            .entry(entry, &bindings)
            .expect("every family body inherits the contract element binding");
        assert_eq!(
            logical
                .program()
                .family(logical.program().root())
                .candidates()
                .len(),
            2
        );
    }

    #[test]
    fn equivalent_family_bodies_propagate_renamed_tuple_result_bindings() {
        let module = check_source(SourceSet::new(vec![SourceFile {
            path: "repack_tuple.seismic".to_owned(),
            text: "fn repack_pair[N](source: &tensor[N] E) -> (tensor[N] U, f32):\n    return (repack[U = U](source), f32(0.0))\n\nfn repack_pair[N](source: &tensor[N] T) -> (tensor[N] V, f32):\n    return (repack[U = V](source), f32(0.0))\n"
                .to_owned(),
        }]))
        .expect("equivalent tuple result generics form one checked family");
        let entry = module.entry_named("repack_pair").unwrap();
        let bindings = ElementBindings::new()
            .bind("E", registry::representation("gguf_q8_0").unwrap())
            .bind("U", registry::representation("q8g32s").unwrap());
        let logical = module
            .entry(entry, &bindings)
            .expect("tuple result generic binding reaches every family body");
        assert_eq!(
            logical
                .program()
                .family(logical.program().root())
                .candidates()
                .len(),
            2
        );
    }
}

#[cfg(test)]
mod diagnostic_tests {
    use super::*;

    fn rejected(text: &str) -> SourceError {
        check_source(SourceSet::new(vec![SourceFile {
            path: "probe.seismic".into(),
            text: text.into(),
        }]))
        .expect_err("the source must be rejected")
    }

    fn single(error: &SourceError) -> &SourceDiagnostic {
        let [item] = error.diagnostics().items() else {
            panic!("expected one diagnostic, got {error}")
        };
        item
    }

    #[test]
    fn display_renders_location_rule_message_and_caret() {
        let error = rejected("fn h(x: f32) -> f32 for cpu:\n    return x\n");
        let item = single(&error);
        assert_eq!(item.rule, DiagnosticRule::Syntax);
        assert_eq!((item.location.line, item.location.column), (1, 21));
        assert_eq!(
            error.to_string(),
            "probe.seismic:1:21: Syntax: backend code is written as `lower NAME … for BACKEND`; a `fn` is portable\n  fn h(x: f32) -> f32 for cpu:\n                      ^^^"
        );
    }

    #[test]
    fn diagnostics_drop_every_repeated_item() {
        let file = SourceFile {
            path: "probe.seismic".into(),
            text: "fn f() -> i32:\n    return 0\n".into(),
        };
        let item = |end: usize, message: &str| {
            SourceDiagnostic::new(&file, Span::new(3, end), DiagnosticRule::Type, message)
        };
        let diagnostics =
            Diagnostics::new(vec![item(4, "first"), item(5, "other"), item(4, "first")])
                .expect("the items are not empty");
        assert_eq!(diagnostics.items(), &[item(4, "first"), item(5, "other")]);
    }

    #[test]
    fn line_column_counts_characters_from_one() {
        let text = "ab\n→cd\n";
        assert_eq!(line_column(text, Span::new(0, 1)), (1, 1));
        assert_eq!(line_column(text, Span::new(3, 4)), (2, 1));
        assert_eq!(line_column(text, Span::new(6, 7)), (2, 2));
    }

    #[test]
    fn a_call_binds_a_dimension_at_most_once() {
        let error = rejected(
            "fn fill[N](output: &mut tensor[N] i32):\n    output[0] = 1\n\nfn caller[N](output: &mut tensor[N] i32):\n    fill[N = 3, N = 4](output)\n",
        );
        assert!(error.to_string().contains("binds `fill`'s dimension `N` twice"), "{error}");
    }

    #[test]
    fn resolution_rules_are_typed() {
        let recursion = rejected(
            "fn a[N](x: &tensor[N] i32) -> i32:\n    return b(x)\n\nfn b[N](x: &tensor[N] i32) -> i32:\n    return a(x)\n",
        );
        let item = single(&recursion);
        assert_eq!(item.rule, DiagnosticRule::Recursion);
        assert!(item.message.contains("`a` -> `b` -> `a`"), "{recursion}");

        let names = rejected(
            "fn diff(a: i32, b: i32) -> i32:\n    return a - b\n\nfn diff(b: i32, a: i32) -> i32:\n    return a - b\n",
        );
        let item = single(&names);
        assert_eq!(item.rule, DiagnosticRule::CallContract);
        assert_eq!(item.location.line, 4);
        assert!(item.message.contains("parameter names differ"), "{names}");

        for builtin in ["max", "index", "range", "f32", "to_owned"] {
            let error = rejected(&format!("fn {builtin}(a: f32) -> f32:\n    return a\n"));
            let item = single(&error);
            assert_eq!(item.rule, DiagnosticRule::Resolution, "{error}");
            assert!(
                item.message.contains("names a builtin operation"),
                "{error}"
            );
        }
        // L20: each recursion is one diagnostic and hides no other definition.
        let recursions = rejected(
            "fn a(x: i32) -> i32:\n    return b(x)\n\nfn b(x: i32) -> i32:\n    return a(x)\n\nfn c(x: i32) -> i32:\n    return c(x)\n\nfn d(x: i32) -> i32:\n    return a(x)\n\nfn e(x: i32) -> i32:\n    return x + true\n",
        );
        let items = recursions.diagnostics().items();
        let rules = items.iter().map(|item| item.rule).collect::<Vec<_>>();
        assert_eq!(
            rules,
            [
                DiagnosticRule::Recursion,
                DiagnosticRule::Recursion,
                DiagnosticRule::Type
            ],
            "{recursions}"
        );
        assert!(
            items[0].message.contains("`a` -> `b` -> `a`"),
            "{recursions}"
        );
        assert!(items[1].message.contains("`c` -> `c`"), "{recursions}");

        // L8: retired spellings are ordinary names.
        for retired in [
            "exp_fast", "load", "clone", "decode", "valid", "capacity", "coord",
        ] {
            check_source(SourceSet::new(vec![SourceFile {
                path: "probe.seismic".into(),
                text: format!("fn {retired}(a: f32) -> f32:\n    return a\n"),
            }]))
            .unwrap_or_else(|error| panic!("`{retired}` is an ordinary name: {error}"));
        }
    }

    #[test]
    fn retired_keywords_are_ordinary_names() {
        check_source(SourceSet::new(vec![SourceFile {
            path: "names.seismic".into(),
            text:
                "fn f(x: f32) -> f32:\n    let stage = x\n    let tile = stage\n    return tile\n"
                    .into(),
        }]))
        .expect("retired keywords are ordinary names");
    }

    #[test]
    fn element_uses_admit_by_representation() {
        let dense = registry::dense;
        let q4g64 = registry::representation("q4g64").unwrap();
        let external = registry::representation("gguf_q4_k").unwrap();
        let stored = ElementUses {
            stored: true,
            ..ElementUses::default()
        };
        let float_stored = ElementUses {
            float_stored: true,
            ..ElementUses::default()
        };
        let record_stored = ElementUses {
            record_stored: true,
            ..ElementUses::default()
        };
        let read = ElementUses {
            decoded_read: true,
            ..ElementUses::default()
        };
        let copied = ElementUses {
            decoded_read: true,
            partial_copy: true,
            ..ElementUses::default()
        };
        let component = ElementUses {
            component_read: true,
            integer_code_read: true,
            ..ElementUses::default()
        };
        assert!(component.admits(registry::representation("q4g32s").unwrap()));
        assert!(!component.admits(dense(DType::F32)));
        assert!(!component.admits(external));
        assert!(stored.admits(dense(DType::BF16)));
        assert!(stored.admits(dense(DType::I32)));
        assert!(stored.admits(dense(DType::U32)));
        assert!(stored.admits(dense(DType::Bool)));
        assert!(!stored.admits(q4g64));
        assert!(!stored.admits(external));
        assert!(float_stored.admits(dense(DType::BF16)));
        assert!(float_stored.admits(dense(DType::F32)));
        assert!(!float_stored.admits(dense(DType::I32)));
        assert!(!float_stored.admits(dense(DType::U32)));
        assert!(!float_stored.admits(dense(DType::Bool)));
        assert!(!float_stored.admits(q4g64));
        assert!(!float_stored.admits(external));
        assert!(record_stored.admits(dense(DType::BF16)));
        assert!(record_stored.admits(dense(DType::Bool)));
        assert!(record_stored.admits(q4g64));
        assert!(!record_stored.admits(external));
        assert!(read.admits(q4g64));
        assert!(!read.admits(external));
        assert!(!read.admits(dense(DType::I32)));
        assert!(!copied.admits(q4g64));
        assert!(!copied.admits(dense(DType::I32)));
        assert!(ElementUses::default().admits(external));
        assert!(ElementUses::default().admits(dense(DType::Bool)));
    }

    #[test]
    fn element_domain_admits_exactly_its_bindings() {
        let external = registry::representation("gguf_q4_k").unwrap();
        let q4k = registry::representation("q4k").unwrap();
        let domain = ElementDomain::new(
            vec![
                ElementParameter {
                    name: "T".into(),
                    uses: ElementUses {
                        conversion_source: true,
                        ..ElementUses::default()
                    },
                },
                ElementParameter {
                    name: "U".into(),
                    uses: ElementUses {
                        stored: true,
                        ..ElementUses::default()
                    },
                },
            ],
            vec![ElementConversion {
                source: "T".into(),
                target: ElementTarget::Concrete(q4k),
            }],
            Vec::new(),
        );
        let f32 = registry::dense(DType::F32);
        assert_eq!(
            domain.admit(&ElementBindings::new().bind("T", external).bind("U", f32)),
            Ok(())
        );
        assert_eq!(
            domain.admit(&ElementBindings::new().bind("T", external)),
            Err(ElementBindingError::Missing {
                parameter: "U".into()
            })
        );
        assert_eq!(
            domain.admit(
                &ElementBindings::new()
                    .bind("T", external)
                    .bind("U", f32)
                    .bind("V", f32)
            ),
            Err(ElementBindingError::Unexpected {
                parameter: "V".into()
            })
        );
        assert_eq!(
            domain.admit(&ElementBindings::new().bind("T", external).bind("U", q4k)),
            Err(ElementBindingError::Inadmissible {
                parameter: "U".into(),
                representation: q4k,
                uses: ElementUses {
                    stored: true,
                    ..ElementUses::default()
                },
            })
        );
        assert_eq!(
            domain.admit(&ElementBindings::new().bind("T", f32).bind("U", f32)),
            Err(ElementBindingError::NoConversion {
                source: f32,
                target: q4k
            })
        );
    }

    #[test]
    fn element_predicates_decide_the_bound_operand_recipes() {
        let parameter = |name: &str| ElementParameter {
            name: name.into(),
            uses: ElementUses {
                decoded_read: true,
                ..ElementUses::default()
            },
        };
        let operands = |name: &str| ElementTerm::Operands(name.into());
        let shared = ElementPredicate {
            equal: true,
            left: operands("Q"),
            right: operands("K"),
        };
        let rounded = ElementPredicate {
            equal: true,
            left: operands("R"),
            right: ElementTerm::Constant(0),
        };
        let domain = ElementDomain::new(
            vec![parameter("Q"), parameter("K"), parameter("R")],
            Vec::new(),
            vec![shared.clone(), rounded.clone()],
        );
        assert!(domain.well_formed());
        let w4a16 = registry::representation("nvfp4g16").unwrap();
        let w4a4 = registry::representation("nvfp4g16a4").unwrap();
        let bf16 = registry::dense(DType::BF16);
        let bind = |q, k, r| ElementBindings::new().bind("Q", q).bind("K", k).bind("R", r);
        assert_eq!(domain.admit(&bind(w4a4, w4a4, w4a16)), Ok(()));
        assert_eq!(domain.admit(&bind(w4a16, bf16, bf16)), Ok(()));
        assert_eq!(
            domain.admit(&bind(w4a4, bf16, bf16)),
            Err(ElementBindingError::Excluded { predicate: shared })
        );
        assert_eq!(
            domain.admit(&bind(bf16, bf16, w4a4)),
            Err(ElementBindingError::Excluded { predicate: rounded })
        );
    }
}
