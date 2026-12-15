//! Shared filesystem source collection and native-asset capture.
//!
//! A Metal, CUDA or Vulkan native asset may include library files written for
//! its backend (`.h` Metal, `.cuh` CUDA, `.glsl` Vulkan): `#include "<path>"`,
//! resolved relative to the file containing the directive, whose canonical
//! target must lie inside one of the load's source roots. Capture inlines each
//! included file once, at its first directive, so the captured asset (and with
//! it the source bundle and every identity derived from it) contains exactly
//! the text that is compiled. Vendor and system headers, absolute paths and
//! files outside the source roots are rejected.
//!
//! `#include <seismic/<name>>` names a file of Seismic's native library for the
//! asset's backend (`seismic_native_library::NATIVE_LIBRARY`): dense element
//! types, packed weight decoders, weight slot bindings and slab address
//! helpers, owned by Seismic because Seismic owns representation and storage
//! binding semantics. Library files are inlined once like any include and
//! may include only other library files.
use crate::span::Span;
use crate::registry::BackendName;
use std::path::{Path, PathBuf};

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

    pub fn std_kernels() -> Self {
        Self::new(
            seismic_std::KERNEL_SOURCES
                .iter()
                .map(|(path, text)| SourceFile {
                    path: (*path).to_owned(),
                    text: (*text).to_owned(),
                })
                .collect(),
        )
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

    /// Preserve each module's logical paths and report diagnostics in source order.
    pub fn combine(errors: impl IntoIterator<Item = Self>) -> Option<Self> {
        Diagnostics::new(errors.into_iter().flat_map(|e| e.diagnostics.items).collect()).map(Self::new)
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

/// The extension of a relative include that every GPU backend's assets admit:
/// a header written in the language MSL, CUDA C++ and GLSL have in common,
/// over definitions each backend's including files provide.
const SHARED_EXTENSION: &str = "hpp";

#[derive(Debug)]
pub enum LoadError {
    Io(std::io::Error),
    Source(SourceError),
    Invalid(String),
    NativeInclude(NativeIncludeError),
}
impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => e.fmt(f),
            Self::Source(e) => e.fmt(f),
            Self::Invalid(e) => e.fmt(f),
            Self::NativeInclude(e) => e.fmt(f),
        }
    }
}
impl std::error::Error for LoadError {}
impl From<std::io::Error> for LoadError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// A rejected `#include` directive in a native asset or an included file.
#[derive(Debug)]
pub struct NativeIncludeError {
    /// The file containing the directive.
    pub path: PathBuf,
    /// One-based line of the directive.
    pub line: usize,
    pub directive: String,
    pub reason: NativeIncludeReason,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeIncludeReason {
    /// `#include <…>` other than `<seismic/…>`: vendor and system headers are
    /// not part of the packaged runtime; the generated prefix provides the
    /// toolchain header.
    System,
    /// A relative include inside a Seismic library file, which may include
    /// only other library files.
    LibraryRelative,
    /// Not a `#include "…"` directive (`#import`, macro-expanded, …).
    Malformed,
    /// An absolute path: includes are relative to the including file.
    Absolute,
    /// A path without the backend's library extension.
    Extension,
    /// The resolved file lies outside every source root of the load.
    OutsideSourceRoots,
    /// The named file does not exist or is not readable.
    Missing,
}

impl std::fmt::Display for NativeIncludeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let reason = match self.reason {
            NativeIncludeReason::System => {
                "vendor and system headers are not admitted; `<seismic/…>` names Seismic's native library"
            }
            NativeIncludeReason::LibraryRelative => {
                "a Seismic library file may include only `<seismic/…>` files"
            }
            NativeIncludeReason::Malformed => {
                "only `#include \"<relative path>\"` directives are admitted"
            }
            NativeIncludeReason::Absolute => "include paths are relative to the including file",
            NativeIncludeReason::Extension => {
                "only `.h` (Metal), `.cuh` (CUDA) or `.glsl` (Vulkan) files of the asset's backend, or `.hpp` files the GPU backends share (relative includes), may be included"
            }
            NativeIncludeReason::OutsideSourceRoots => {
                "the included file lies outside the build's source roots"
            }
            NativeIncludeReason::Missing => {
                "the included file does not exist (in the source roots or Seismic's native library)"
            }
        };
        write!(
            f,
            "native include {}:{}: `{}`: {reason}",
            self.path.display(),
            self.line,
            self.directive.trim()
        )
    }
}

/// One authored file of a captured native asset.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeAssetFile {
    pub path: PathBuf,
    pub text: String,
}

pub fn collect(path: &Path, files: &mut Vec<PathBuf>) -> Result<(), LoadError> {
    let meta = std::fs::metadata(path)?;
    if meta.is_file() {
        if path.extension().is_none_or(|e| e != "seismic") {
            return Err(LoadError::Invalid(format!(
                "{} is not a .seismic source",
                path.display()
            )));
        }
        files.push(path.canonicalize()?);
    } else if meta.is_dir() {
        for child in std::fs::read_dir(path)? {
            let child = child?;
            let kind = child.file_type()?;
            if kind.is_symlink() {
                continue;
            }
            if kind.is_dir() || child.path().extension().is_some_and(|e| e == "seismic") {
                collect(&child.path(), files)?;
            }
        }
    } else {
        return Err(LoadError::Invalid(format!(
            "{} is not a file or directory",
            path.display()
        )));
    }
    Ok(())
}

/// A closed program and its source map. Diagnostics and native declarations
/// resolve through the same offsets in the exact text supplied to the compiler.
pub struct ProgramSources {
    pub program: crate::program::CheckedProgram,
    files: SourceSet,
    starts: Vec<u32>,
}

impl ProgramSources {
    pub fn files(&self) -> &SourceSet {
        &self.files
    }

    pub fn file_at(&self, offset: u32) -> &SourceFile {
        &self.files.files()[self.starts.partition_point(|start| *start <= offset) - 1]
    }
}

/// Parse and check the complete module once, including its selected prelude.
pub fn check_program(files: SourceSet) -> Result<ProgramSources, LoadError> {
    let files = files
        .canonicalized()
        .map_err(|e| LoadError::Source(SourceError::new(e)))?;
    if files.files().is_empty() {
        return Err(LoadError::Invalid("empty program".into()));
    }
    let mut source = String::new();
    let mut starts = Vec::with_capacity(files.files().len());
    for file in files.files() {
        if !starts.is_empty() {
            source.push('\n');
        }
        if source.len().saturating_add(file.text.len()) >= u32::MAX as usize {
            return Err(LoadError::Invalid("program exceeds source span limit".into()));
        }
        starts.push(source.len() as u32);
        source.push_str(&file.text);
    }
    let diagnostic = |span: Span, rule, message: String| {
        let idx = starts.partition_point(|start| *start <= span.start) - 1;
        let file = &files.files()[idx];
        let local = Span {
            start: span.start - starts[idx],
            end: (span.end - starts[idx]).min(file.text.len() as u32),
        };
        LoadError::Source(SourceError::new(Diagnostics::single(
            SourceDiagnostic::new(file, local, rule, message),
        )))
    };
    let ast = crate::program::parse_module(&source)
        .map_err(|e| diagnostic(e.span, DiagnosticRule::Syntax, e.message))?;
    let program = crate::program::check_module(&source, &ast).map_err(|e| {
        let (span, rule) = e.diagnostic_site();
        diagnostic(span, rule, e.to_string())
    })?;
    Ok(ProgramSources {
        program,
        files,
        starts,
    })
}

/// File-local identity, checked declarations and the native assets they reference.
pub struct SourceModule {
    pub path: PathBuf,
    pub name: String,
    pub checked: crate::program::CheckedProgram,
    pub assets: crate::bundle::ProgramAssets,
}

/// Check each file as a closed module. Report every source and transitive
/// asset to dependency trackers, and combine independent source diagnostics.
pub fn checked_modules(
    sources: &[PathBuf],
    native_library: &[(&'static str, &'static str)],
    mut on_file: impl FnMut(&Path),
) -> Result<Vec<SourceModule>, LoadError> {
    let files = source_paths(sources)?;
    if files.is_empty() {
        return Ok(Vec::new());
    }
    let roots = source_roots(sources)?;
    let mut modules = Vec::with_capacity(files.len());
    let mut rejected = Vec::new();
    for path in files {
        on_file(&path);
        let name = logical_source_path(&path, &roots);
        let sources = SourceSet::new(vec![SourceFile {
            path: name.clone(),
            text: std::fs::read_to_string(&path)?,
        }]);
        let (checked, assets) = match load_program(
            sources,
            &roots,
            |_| path.parent(),
            native_library,
            &mut on_file,
        ) {
            Ok(module) => module,
            Err(LoadError::Source(error)) => {
                rejected.push(error);
                continue;
            }
            Err(error) => return Err(error),
        };
        modules.push(SourceModule {
            path,
            name,
            checked: checked.program,
            assets,
        });
    }
    if let Some(error) = SourceError::combine(rejected) {
        return Err(LoadError::Source(error));
    }
    // Keep generated module indices independent of checkout location.
    modules.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(modules)
}

/// Resolve a file/directory selection once, independent of traversal order.
pub fn source_paths(paths: &[PathBuf]) -> Result<Vec<PathBuf>, LoadError> {
    let mut files = Vec::new();
    for path in paths {
        collect(path, &mut files)?;
    }
    files.sort();
    files.dedup();
    Ok(files)
}

pub fn logical_source_path(path: &Path, roots: &[PathBuf]) -> String {
    // Store checkout-independent logical relative paths so identical trees
    // in different directories produce byte-identical checked bundles and
    // identical bundle/build identities. When multiple roots are given,
    // prefix with the root index so paths across roots never collide.
    roots
        .iter()
        .enumerate()
        .find_map(|(idx, root)| {
            let rel = path.strip_prefix(root).ok()?;
            let rel = dunce::simplified(rel).to_string_lossy().replace('\\', "/");
            Some(if roots.len() > 1 {
                format!("root{idx}/{rel}")
            } else {
                rel
            })
        })
        .unwrap_or_else(|| dunce::simplified(path).to_string_lossy().replace('\\', "/"))
}

/// The directories native includes may resolve into: each source directory,
/// and the containing directory of each source file, canonical.
pub fn source_roots(paths: &[PathBuf]) -> Result<Vec<PathBuf>, LoadError> {
    let mut roots = Vec::new();
    for path in paths {
        let path = path.canonicalize()?;
        let root = if path.is_dir() {
            path
        } else {
            path.parent()
                .expect("a canonical file path has a parent directory")
                .to_path_buf()
        };
        if !roots.contains(&root) {
            roots.push(root);
        }
    }
    Ok(roots)
}

/// Check one closed program and snapshot its native dependencies. Declarations
/// are resolved relative to the source that owns their span. An inline label
/// only identifies diagnostics, so callers must explicitly supply its base.
/// `on_file` observes each asset and its transitive filesystem includes.
pub fn load_program<'a>(
    files: SourceSet,
    roots: &[PathBuf],
    directory: impl Fn(&SourceFile) -> Option<&'a Path>,
    native_library: &[(&'static str, &'static str)],
    mut on_file: impl FnMut(&Path),
) -> Result<(ProgramSources, crate::bundle::ProgramAssets), LoadError> {
    let checked = check_program(files)?;
    let mut assets = crate::bundle::ProgramAssets::new();
    for (key, declaration) in &checked.program.native {
        let file = checked.file_at(declaration.span.start);
        let base = directory(file)
            .ok_or_else(|| LoadError::Invalid("inline native assets require base_dir".into()))?;
        let (asset, expanded) =
            read_asset_file(base, &declaration.source_path, key.1, roots, native_library)?;
        on_file(&asset.path);
        for include in &expanded.includes {
            on_file(&include.path);
        }
        assets.insert(key.clone(), expanded.source);
    }
    Ok((checked, assets))
}

fn read_asset_file(
    root: &Path,
    source_path: &str,
    backend: BackendName,
    roots: &[PathBuf],
    native_library: &[(&'static str, &'static str)],
) -> Result<(NativeAssetFile, Expanded), LoadError> {
    let path = root.join(source_path).canonicalize()?;
    if !roots.iter().any(|allowed| path.starts_with(allowed)) {
        return Err(LoadError::Invalid(format!(
            "native asset {} lies outside the source roots", path.display()
        )));
    }
    let asset = NativeAssetFile {
        text: std::fs::read_to_string(&path)?,
        path,
    };
    // CPU assets are Rust and have no include set.
    let expansion = match backend {
        BackendName::Cpu => Expanded {
            source: asset.text.clone(),
            includes: Vec::new(),
            library: Vec::new(),
        },
        BackendName::Metal => expand_includes(&asset, "h", roots, native_library)?,
        BackendName::Cuda => expand_includes(&asset, "cuh", roots, native_library)?,
        BackendName::Vulkan => expand_includes(&asset, "glsl", roots, native_library)?,
    };
    Ok((asset, expansion))
}

/// Expand every include of `asset` against `roots` and `native_library`,
/// returning `(expanded_source, included_files, included_library_names)`.
#[doc(hidden)]
pub fn expand_includes_with_library(
    asset: &NativeAssetFile,
    extension: &'static str,
    roots: &[PathBuf],
    native_library: &[(&'static str, &'static str)],
) -> Result<(String, Vec<NativeAssetFile>, Vec<&'static str>), LoadError> {
    let Expanded {
        source,
        includes,
        library,
    } = expand_includes(asset, extension, roots, native_library)?;
    Ok((source, includes, library))
}

/// An asset's source with every include inlined, and the files inlined.
#[derive(Debug)]
struct Expanded {
    source: String,
    includes: Vec<NativeAssetFile>,
    library: Vec<&'static str>,
}

/// Inlines every include of a Metal, CUDA or Vulkan asset, each file once at
/// its first directive (later directives naming it expand to an empty line).
/// `#line` markers keep toolchain diagnostics attributed to the authored
/// files; their labels are paths relative to the asset's directory (library
/// files: `seismic/<name>`), so the expansion is host-independent.
fn expand_includes(
    asset: &NativeAssetFile,
    extension: &'static str,
    roots: &[PathBuf],
    native_library: &[(&'static str, &'static str)],
) -> Result<Expanded, LoadError> {
    let directory = asset
        .path
        .parent()
        .expect("a canonical asset path has a parent directory");
    let label = asset
        .path
        .file_name()
        .expect("a canonical asset path names a file")
        .to_string_lossy()
        .into_owned();
    let mut expansion = Expansion {
        asset_directory: directory,
        extension,
        roots,
        native_library,
        includes: Vec::new(),
        library: Vec::new(),
    };
    let source = expansion.expand(&asset.path, &label, &asset.text, false)?;
    Ok(Expanded {
        source,
        includes: expansion.includes,
        library: expansion.library,
    })
}

struct Expansion<'a> {
    asset_directory: &'a Path,
    extension: &'static str,
    roots: &'a [PathBuf],
    native_library: &'a [(&'static str, &'static str)],
    includes: Vec<NativeAssetFile>,
    library: Vec<&'static str>,
}

/// What an include directive names.
enum Include {
    /// A path relative to the including file.
    Relative(String),
    /// A file of [`NATIVE_LIBRARY`]: its name and text.
    Library(&'static str, &'static str),
}

/// `to` relative to the directory `from`, with `/` separators. Both are
/// canonical.
fn relative_label(from: &Path, to: &Path) -> String {
    let from: Vec<_> = from.components().collect();
    let to: Vec<_> = to.components().collect();
    let shared = from
        .iter()
        .zip(&to)
        .take_while(|(left, right)| left == right)
        .count();
    std::iter::repeat_n("..".to_owned(), from.len() - shared)
        .chain(
            to[shared..]
                .iter()
                .map(|component| component.as_os_str().to_string_lossy().into_owned()),
        )
        .collect::<Vec<_>>()
        .join("/")
}

impl Expansion<'_> {
    /// `in_library`: `text` is a Seismic library file, whose `path` is only a
    /// diagnostic label.
    fn expand(
        &mut self,
        path: &Path,
        label: &str,
        text: &str,
        in_library: bool,
    ) -> Result<String, LoadError> {
        let mut out = String::with_capacity(text.len());
        for (index, line) in text.split_inclusive('\n').enumerate() {
            let Some(directive) = include_directive(line) else {
                out.push_str(line);
                continue;
            };
            let failure = |reason| {
                LoadError::NativeInclude(NativeIncludeError {
                    path: path.to_path_buf(),
                    line: index + 1,
                    directive: line.trim_end().to_owned(),
                    reason,
                })
            };
            let target = match self.resolve(directive).map_err(failure)? {
                Include::Library(name, library_text) => {
                    if !self.library.contains(&name) {
                        self.library.push(name);
                        let library_label = format!("seismic/{name}");
                        out.push_str(&format!("#line 1 \"{library_label}\"\n"));
                        out.push_str(&self.expand(
                            &PathBuf::from(format!("<seismic>/{name}")),
                            &library_label,
                            library_text,
                            true,
                        )?);
                        if !out.ends_with('\n') {
                            out.push('\n');
                        }
                        out.push_str(&format!("#line {} \"{label}\"\n", index + 2));
                    } else {
                        out.push('\n');
                    }
                    continue;
                }
                Include::Relative(_) if in_library => {
                    return Err(failure(NativeIncludeReason::LibraryRelative));
                }
                Include::Relative(target) => target,
            };
            let directory = path
                .parent()
                .expect("a canonical native file path has a parent directory");
            let included = directory
                .join(&target)
                .canonicalize()
                .map_err(|_| failure(NativeIncludeReason::Missing))?;
            // Canonical: `..` and symlinks are followed before the boundary check.
            if !self.roots.iter().any(|root| included.starts_with(root)) {
                return Err(failure(NativeIncludeReason::OutsideSourceRoots));
            }
            if self.includes.iter().any(|file| file.path == included) {
                out.push('\n');
                continue;
            }
            let text = std::fs::read_to_string(&included)
                .map_err(|_| failure(NativeIncludeReason::Missing))?;
            self.includes.push(NativeAssetFile {
                path: included.clone(),
                text: text.clone(),
            });
            let included_label = relative_label(self.asset_directory, &included);
            out.push_str(&format!("#line 1 \"{included_label}\"\n"));
            out.push_str(&self.expand(&included, &included_label, &text, false)?);
            if !out.ends_with('\n') {
                out.push('\n');
            }
            out.push_str(&format!("#line {} \"{label}\"\n", index + 2));
        }
        Ok(out)
    }

    /// What a directive names: a relative path, or a Seismic library file.
    fn resolve(&self, directive: &str) -> Result<Include, NativeIncludeReason> {
        let Some(operand) = directive.strip_prefix("include") else {
            return Err(NativeIncludeReason::Malformed);
        };
        if !operand.starts_with(char::is_whitespace) && !operand.starts_with(['"', '<']) {
            return Err(NativeIncludeReason::Malformed);
        }
        let operand = operand.trim();
        let (target, rest, angled) = if let Some(angled) = operand.strip_prefix('<') {
            let Some((target, rest)) = angled.split_once('>') else {
                return Err(NativeIncludeReason::Malformed);
            };
            (target, rest, true)
        } else if let Some(quoted) = operand.strip_prefix('"') {
            let Some((target, rest)) = quoted.split_once('"') else {
                return Err(NativeIncludeReason::Malformed);
            };
            (target, rest, false)
        } else {
            return Err(NativeIncludeReason::Malformed);
        };
        let rest = rest.trim();
        if !(rest.is_empty() || rest.starts_with("//")) {
            return Err(NativeIncludeReason::Malformed);
        }
        if target.is_empty() {
            return Err(NativeIncludeReason::Malformed);
        }
        let extension_of = |name: &str| {
            Path::new(name)
                .extension()
                .and_then(|extension| extension.to_str())
                .map(str::to_owned)
        };
        if angled {
            let Some(name) = target.strip_prefix("seismic/") else {
                return Err(NativeIncludeReason::System);
            };
            if extension_of(name).as_deref() != Some(self.extension) {
                return Err(NativeIncludeReason::Extension);
            }
            return self
                .native_library
                .iter()
                .find(|(library_name, _)| *library_name == name)
                .map(|(library_name, text)| Include::Library(library_name, text))
                .ok_or(NativeIncludeReason::Missing);
        }
        if Path::new(target).is_absolute() {
            return Err(NativeIncludeReason::Absolute);
        }
        // The asset's backend's own files, and the headers written in the
        // language the GPU backends share.
        let extension = extension_of(target);
        let shared = matches!(self.extension, "h" | "cuh" | "glsl") && extension.as_deref() == Some(SHARED_EXTENSION);
        if extension.as_deref() != Some(self.extension) && !shared {
            return Err(NativeIncludeReason::Extension);
        }
        Ok(Include::Relative(target.to_owned()))
    }
}

/// The text after `#` of an include-like preprocessor directive.
fn include_directive(line: &str) -> Option<&str> {
    let directive = line.trim_start().strip_prefix('#')?.trim_start();
    ["include", "import"]
        .iter()
        .any(|keyword| directive.starts_with(keyword))
        .then_some(directive)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagnostics_drop_every_repeated_item() {
        let file = SourceFile {
            path: "probe.seismic".into(),
            text: "fn f() -> i32 { return 0; }\n".into(),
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
    fn program_sources_map_diagnostics_to_canonical_files() {
        let a = SourceFile {
            path: "a.seismic".into(),
            text: "fn first(x: f32) -> f32 { x }".into(),
        };
        let mut b = SourceFile {
            path: "./nested/b.seismic".into(),
            text: "fn second(x: f32) -> f32 { x }".into(),
        };
        let checked = check_program(SourceSet::new(vec![b.clone(), a.clone()])).unwrap();
        let offset = checked.program.source.find("fn second").unwrap() as u32;
        assert_eq!(checked.file_at(0).path, a.path);
        assert_eq!(checked.file_at(offset).path, "nested/b.seismic");
        b.text = "\nfn second(x: f32) -> f32 { unknown }".into();
        let Err(LoadError::Source(error)) = check_program(SourceSet::new(vec![b, a])) else {
            panic!("unresolved symbol must fail checking");
        };
        let location = &error.diagnostics().items()[0].location;
        assert_eq!(location.path, "nested/b.seismic");
        assert_eq!(location.line, 2);
        assert!(location.source_line().contains("unknown"));
    }

    fn fixture(name: &str) -> PathBuf {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "seismic-include-{name}-{}-{unique}",
            std::process::id()
        ));
        std::fs::create_dir_all(root.join("metal/common")).expect("fixture directory");
        root.canonicalize().expect("canonical fixture")
    }

    fn asset(root: &Path, text: &str) -> NativeAssetFile {
        let path = root.join("metal/kernel.metal");
        std::fs::write(&path, text).expect("asset");
        NativeAssetFile {
            path,
            text: text.to_owned(),
        }
    }

    #[test]
    fn inlines_included_files_once_in_first_inclusion_order() {
        let root = fixture("order");
        std::fs::write(root.join("metal/common/a.h"), "#include \"b.h\"\nA\n").unwrap();
        std::fs::write(root.join("metal/common/b.h"), "B\n").unwrap();
        let asset = asset(
            &root,
            "#include \"common/a.h\"\n#include \"common/b.h\" // again\nBODY\n",
        );
        let Expanded {
            source, includes, ..
        } = expand_includes(&asset, "h", &[root.clone()], &[]).unwrap();
        assert_eq!(
            source,
            "#line 1 \"common/a.h\"\n#line 1 \"common/b.h\"\nB\n#line 2 \"common/a.h\"\nA\n#line 2 \"kernel.metal\"\n\nBODY\n"
        );
        let names = includes
            .iter()
            .map(|file| file.path.file_name().unwrap().to_str().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(names, ["a.h", "b.h"]);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn gpu_backends_share_hpp_headers() {
        let root = fixture("shared");
        std::fs::create_dir_all(root.join("shared")).unwrap();
        std::fs::write(root.join("shared/protocol.hpp"), "PROTOCOL\n").unwrap();
        let shared = asset(&root, "#include \"../shared/protocol.hpp\"\nBODY\n");
        for extension in ["h", "cuh", "glsl"] {
            let Expanded { source, .. } = expand_includes(&shared, extension, &[root.clone()], &[]).unwrap();
            assert_eq!(
                source,
                "#line 1 \"../shared/protocol.hpp\"\nPROTOCOL\n#line 2 \"kernel.metal\"\nBODY\n",
                "{extension}"
            );
        }
        // Seismic's library stays per backend.
        let library = asset(&root, "#include <seismic/element.hpp>\n");
        match expand_includes(&library, "h", &[root.clone()], &[]) {
            Err(LoadError::NativeInclude(error)) => assert_eq!(error.reason, NativeIncludeReason::Extension),
            other => panic!("unexpected {other:?}"),
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn nested_includes_resolve_relative_to_their_own_file() {
        let root = fixture("relative");
        std::fs::create_dir_all(root.join("metal/attention")).unwrap();
        std::fs::write(
            root.join("metal/attention/softmax.h"),
            "#include \"../common/element.h\"\nSOFTMAX\n",
        )
        .unwrap();
        std::fs::write(root.join("metal/common/element.h"), "ELEMENT\n").unwrap();
        let asset = asset(&root, "#include \"attention/softmax.h\"\nBODY\n");
        let Expanded {
            source, includes, ..
        } = expand_includes(&asset, "h", &[root.clone()], &[]).unwrap();
        assert_eq!(
            source,
            "#line 1 \"attention/softmax.h\"\n#line 1 \"common/element.h\"\nELEMENT\n#line 2 \"attention/softmax.h\"\nSOFTMAX\n#line 2 \"kernel.metal\"\nBODY\n"
        );
        assert_eq!(includes.len(), 2);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn vulkan_assets_inline_glsl_files() {
        let root = fixture("vulkan");
        std::fs::create_dir_all(root.join("vulkan/common")).unwrap();
        std::fs::write(
            root.join("vulkan/common/reduce.glsl"),
            "float reduce_sum(float x) { return x; }\n",
        )
        .unwrap();
        std::fs::write(root.join("vulkan/common/other.h"), "X\n").unwrap();
        let path = root.join("vulkan/kernel.comp");
        let text = "#include \"common/reduce.glsl\"\nvoid kernel() {}\n";
        std::fs::write(&path, text).unwrap();
        let asset = NativeAssetFile {
            path,
            text: text.to_owned(),
        };
        let Expanded {
            source, includes, ..
        } = expand_includes(&asset, "glsl", &[root.clone()], &[]).unwrap();
        assert_eq!(
            source,
            "#line 1 \"common/reduce.glsl\"\nfloat reduce_sum(float x) { return x; }\n#line 2 \"kernel.comp\"\nvoid kernel() {}\n"
        );
        assert_eq!(includes.len(), 1);
        let wrong = NativeAssetFile {
            path: asset.path.clone(),
            text: "#include \"common/other.h\"\n".to_owned(),
        };
        match expand_includes(&wrong, "glsl", &[root.clone()], &[]) {
            Err(LoadError::NativeInclude(error)) => {
                assert_eq!(error.reason, NativeIncludeReason::Extension)
            }
            other => panic!("unexpected {other:?}"),
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn admits_any_file_of_the_backend_inside_the_source_roots() {
        let root = fixture("admit");
        std::fs::write(root.join("metal/outside_common.h"), "X\n").unwrap();
        let asset = asset(&root, "  #  include \"outside_common.h\"\n");
        let Expanded { source, .. } = expand_includes(&asset, "h", &[root.clone()], &[]).unwrap();
        assert!(source.starts_with("#line 1 \"outside_common.h\"\nX\n"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn rejects_system_absolute_foreign_missing_and_escaping_includes() {
        let root = fixture("reject");
        std::fs::write(root.join("metal/common/a.h"), "A\n").unwrap();
        // A file beside the fixture root, outside it; reachable by `..` and by a symlink.
        let outside = root.with_extension("outside.h");
        std::fs::write(&outside, "X\n").unwrap();
        let outside_name = outside.file_name().unwrap().to_str().unwrap().to_owned();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&outside, root.join("metal/common/link.h")).unwrap();
        let escape = format!("#include \"../../{outside_name}\"\n");
        let mut cases = vec![
            (
                "#include <metal_stdlib>\n".to_owned(),
                NativeIncludeReason::System,
            ),
            (escape, NativeIncludeReason::OutsideSourceRoots),
            (
                "#include \"/tmp/a.h\"\n".to_owned(),
                NativeIncludeReason::Absolute,
            ),
            (
                "#include \"common/a.cuh\"\n".to_owned(),
                NativeIncludeReason::Extension,
            ),
            (
                "#include \"common/missing.h\"\n".to_owned(),
                NativeIncludeReason::Missing,
            ),
            (
                "#import \"common/a.h\"\n".to_owned(),
                NativeIncludeReason::Malformed,
            ),
            (
                "#include COMMON_HEADER\n".to_owned(),
                NativeIncludeReason::Malformed,
            ),
            ("#include \"\"\n".to_owned(), NativeIncludeReason::Malformed),
            (
                "#include <seismic/missing.h>\n".to_owned(),
                NativeIncludeReason::Missing,
            ),
            (
                "#include <seismic/element.cuh>\n".to_owned(),
                NativeIncludeReason::Extension,
            ),
            (
                "#include <seismic/element.h\n".to_owned(),
                NativeIncludeReason::Malformed,
            ),
        ];
        #[cfg(unix)]
        cases.push((
            "#include \"common/link.h\"\n".to_owned(),
            NativeIncludeReason::OutsideSourceRoots,
        ));
        for (text, reason) in cases {
            let asset = asset(&root, &format!("// header\n{text}"));
            match expand_includes(&asset, "h", &[root.clone()], &[]) {
                Err(LoadError::NativeInclude(error)) => {
                    assert_eq!(error.reason, reason, "{text}");
                    assert_eq!(error.line, 2);
                    assert_eq!(error.path, asset.path);
                }
                other => panic!("{text}: unexpected {other:?}"),
            }
        }
        std::fs::remove_file(outside).unwrap();
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn source_roots_are_directories_and_the_parents_of_files() {
        let root = fixture("roots");
        let file = root.join("metal/ops.seismic");
        std::fs::write(&file, "").unwrap();
        let roots = source_roots(&[root.clone(), file, root.join("metal")]).unwrap();
        assert_eq!(roots, [root.clone(), root.join("metal")]);
        std::fs::remove_dir_all(root).unwrap();
    }
}
