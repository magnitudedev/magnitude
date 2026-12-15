//! The checked-bundle boundary (spec §3.2).
//!
//! A bundle is the serialized form of one [`CheckedModule`]. `seismic-build`
//! encodes it from the module its checker produced and embeds it into the
//! generated bindings. One wire format carries, in order:
//!
//! - a header: magic, format version, compiler semantic version, registry
//!   revision, source hash and semantic hash;
//! - the canonical source text, inert data behind `CheckedModule::sources`;
//! - the native asset snapshots, keyed by entry name and backend;
//! - the checked section: every field of the checked module the checker
//!   produced (entries, native implementations, definitions with their
//!   bodies, arenas, initialization contracts and loop facts, and families
//!   with their dimension plans), serialized with serde and `postcard`;
//!
//! followed by a SHA-256 checksum of everything before it.
//!
//! Two decoders read it, one per kind of input:
//!
//! - [`decode_checked_bundle`] reads a bundle embedded by the build. It
//!   validates the versions, the checksum and the structure of the checked
//!   section (every handle, arena index and body-local ordinal in range, every
//!   identity unique), and rebuilds the module under owners allocated fresh
//!   for this decode (`crate::wire`). It neither parses nor checks: the
//!   build's checker already did, in the same build as this decoder.
//! - [`check_bundle_sources`] reads a bundle that arrives from outside the
//!   binary (a `.seismicbundle` file). It checks the source section, with
//!   its native assets, as [`check_source_with`] does, and ignores the
//!   checked section.
//!
//! A corrupt or incompatible bundle is a typed error on both paths; after
//! decoding, an out-of-range private arena id is a compiler panic (§13.3.2).
//!
//! W1 owns the wire format.

use crate::check::ir::{Definition, Family};
use crate::checked::internals::Module;
use crate::checked::{
    AssetText, CheckedModule, ConstantFunction, EntryInfo, NativeImplementation, SourceFile,
    SourceSet,
    check_source_with,
};
use crate::registry::BackendName;
use crate::wire::{self, Scope};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::borrow::Cow;

/// Format version of the bundle wire schema. Bumped on any wire change.
pub const BUNDLE_FORMAT_VERSION: u32 = 19;

/// Semantic version of the checker whose output this crate can decode.
/// Bundles produced under a different semantic version are incompatible.
pub const COMPILER_SEMANTIC_VERSION: &str = "seismic-semantics-v10";

const MAGIC: &[u8; 8] = b"SEISBND6";

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CheckedBundleError {
    Corrupt,
    IncompatibleVersion,
    HashMismatch,
}

impl std::fmt::Display for CheckedBundleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Corrupt => f.write_str("checked bundle is corrupt"),
            Self::IncompatibleVersion => {
                f.write_str("checked bundle was produced by an incompatible compiler version")
            }
            Self::HashMismatch => f.write_str("checked bundle content hash does not match"),
        }
    }
}

impl std::error::Error for CheckedBundleError {}

/// `text` split before every `#line` marker, the boundaries
/// include expansion writes around each inlined file. Concatenating the
/// pieces restores `text`.
fn asset_pieces(text: &str) -> impl Iterator<Item = &str> {
    let mut starts: Vec<usize> = text.match_indices("\n#line ").map(|(at, _)| at + 1).collect();
    starts.insert(0, 0);
    starts.push(text.len());
    starts.dedup();
    (0..starts.len().saturating_sub(1)).map(move |i| &text[starts[i]..starts[i + 1]])
}

/// Serializes a checked module. Deterministic: equal modules yield equal
/// bytes.
pub fn encode_checked_bundle(module: &CheckedModule) -> Vec<u8> {
    let inner = module.internal();
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&BUNDLE_FORMAT_VERSION.to_le_bytes());
    string(&mut out, COMPILER_SEMANTIC_VERSION);
    string(&mut out, crate::registry::REGISTRY_REVISION);
    out.extend_from_slice(&source_hash(&inner.sources));
    out.extend_from_slice(inner.semantic_hash.digest());
    count(&mut out, inner.sources.files().len());
    for file in inner.sources.files() {
        string(&mut out, &file.path);
        string(&mut out, &file.text);
    }
    // each asset is its `#line`-delimited pieces, each distinct
    // piece stored once (every kernel inlines the same library headers).
    let mut table: Vec<&str> = Vec::new();
    let mut ids = std::collections::HashMap::new();
    let assets: Vec<_> = module
        .assets
        .iter()
        .map(|(key, source)| {
            let pieces = asset_pieces(source.as_str())
                .map(|piece| {
                    *ids.entry(piece).or_insert_with(|| {
                        table.push(piece);
                        (table.len() - 1) as u32
                    })
                })
                .collect::<Vec<u32>>();
            (key, pieces)
        })
        .collect();
    count(&mut out, table.len());
    for piece in &table {
        string(&mut out, piece);
    }
    count(&mut out, assets.len());
    for ((entry, backend), pieces) in assets {
        string(&mut out, &module.entries()[entry.index()].name);
        string(&mut out, backend.as_str());
        count(&mut out, pieces.len());
        for id in pieces {
            out.extend_from_slice(&id.to_le_bytes());
        }
    }
    let checked = wire::encode(inner.id, inner.program, || {
        postcard::to_stdvec(&CheckedFields::of(inner))
    })
    .unwrap_or_else(|error| panic!("a checked module holds a foreign handle (§13.3.2): {error}"));
    out.extend_from_slice(&(checked.len() as u64).to_le_bytes());
    out.extend_from_slice(&checked);
    let digest = Sha256::digest(&out);
    out.extend_from_slice(&digest);
    out
}

/// The bundle-side constructor of a [`CheckedModule`], for a bundle the
/// build embedded: validates and decodes the checked section. No parsing or
/// checking happens. The module borrows its native assets from `bytes`.
pub fn decode_checked_bundle(bytes: &'static [u8]) -> Result<CheckedModule, CheckedBundleError> {
    let frame = Frame::read(verified(bytes)?)?;
    let (parts, decoded) = wire::decode(|| {
        postcard::from_bytes::<CheckedParts>(frame.checked)
            .map_err(|_| wire::WireError("checked section does not decode"))
    })
    .map_err(|_| CheckedBundleError::Corrupt)?;
    let files = frame
        .files
        .into_iter()
        .map(|(path, text)| SourceFile { path, text })
        .collect();
    let module = parts
        .into_module(
            decoded,
            crate::ids::ModuleHash::new(frame.semantic_hash),
            SourceSet::new(files),
        )
        .ok_or(CheckedBundleError::Corrupt)?;
    with_assets(
        CheckedModule::decoded(module),
        frame
            .assets
            .into_iter()
            .map(|(entry, backend, pieces)| {
                (entry, backend, AssetText::Pieces(pieces.into_boxed_slice(), Default::default()))
            }),
    )
}

/// Checks the source section of a bundle that arrives from outside the
/// binary, with its native assets, exactly as [`check_source_with`] checks
/// source text, and ignores its checked section. A source section that
/// fails to check is `Corrupt`.
pub fn check_bundle_sources(bytes: &[u8]) -> Result<CheckedModule, CheckedBundleError> {
    let frame = Frame::read(verified(bytes)?)?;
    let files = frame
        .files
        .into_iter()
        .map(|(path, text)| SourceFile { path, text })
        .collect();
    let sources = SourceSet::new(files);
    let canonical = sources
        .clone()
        .canonicalized()
        .map_err(|_| CheckedBundleError::Corrupt)?;
    if canonical != sources {
        return Err(CheckedBundleError::Corrupt);
    }
    if source_hash(&canonical) != frame.source_hash {
        return Err(CheckedBundleError::HashMismatch);
    }
    // Each implementation's source is the bundle's asset of its entry and
    // backend, which checking reads once; an implementation without its
    // asset, or an asset no implementation reads, is corrupt.
    let mut assets = std::collections::BTreeMap::new();
    for (entry, backend, pieces) in frame.assets {
        if assets.insert((entry.to_owned(), backend), pieces.concat()).is_some() {
            return Err(CheckedBundleError::Corrupt);
        }
    }
    let checked = check_source_with(
        canonical,
        &mut |entry: &str, native: &NativeImplementation| {
            assets
                .remove(&(entry.to_owned(), native.backend))
                .map(|source| Some(Cow::Owned(source)))
                .ok_or(CheckedBundleError::Corrupt)
        },
    )
    .map_err(|_| CheckedBundleError::Corrupt)?;
    if !assets.is_empty() {
        return Err(CheckedBundleError::Corrupt);
    }
    if checked.semantic_hash().digest() != &frame.semantic_hash {
        return Err(CheckedBundleError::HashMismatch);
    }
    Ok(checked)
}

/// The payload of a bundle whose checksum trailer matches.
fn verified(bytes: &[u8]) -> Result<&[u8], CheckedBundleError> {
    let split = bytes
        .len()
        .checked_sub(32)
        .ok_or(CheckedBundleError::Corrupt)?;
    let (payload, checksum) = bytes.split_at(split);
    if Sha256::digest(payload)[..] != *checksum {
        return Err(CheckedBundleError::HashMismatch);
    }
    Ok(payload)
}

fn with_assets<'a>(
    mut module: CheckedModule,
    assets: impl IntoIterator<Item = (&'a str, BackendName, AssetText)>,
) -> Result<CheckedModule, CheckedBundleError> {
    for (name, backend, source) in assets {
        let entry = module
            .entry_named(name)
            .ok_or(CheckedBundleError::Corrupt)?;
        if module.native_asset(entry, backend).is_some() {
            return Err(CheckedBundleError::Corrupt);
        }
        module
            .capture_native_asset(entry, backend, source)
            .map_err(|_| CheckedBundleError::Corrupt)?;
    }
    Ok(module)
}

/// The checked section: every field of [`Module`] that the header and the
/// source section do not already carry.
#[derive(Serialize)]
struct CheckedFields<'a> {
    entries: &'a [EntryInfo],
    native_implementations: &'a [NativeImplementation],
    entry_families: &'a [usize],
    definitions: &'a [Definition],
    families: &'a [Family],
    constants: &'a [(String, u64)],
    constant_functions: &'a [ConstantFunction],
}

impl<'a> CheckedFields<'a> {
    fn of(module: &'a Module) -> Self {
        // Exhaustive: a new module field fails to compile here until the
        // wire format carries it.
        let Module {
            id: _,
            program: _,
            semantic_hash: _,
            sources: _,
            entries,
            native_implementations,
            entry_families,
            definitions,
            families,
            constants,
            constant_functions,
        } = module;
        Self {
            entries,
            native_implementations,
            entry_families,
            definitions,
            families,
            constants,
            constant_functions,
        }
    }
}

/// The owned form of [`CheckedFields`]. Each definition and family decodes
/// in its own [`Scope`], which [`CheckedParts::into_module`] checks. It
/// writes what [`CheckedFields`] writes, scopes left out.
#[derive(Serialize, Deserialize)]
struct CheckedParts {
    entries: Vec<EntryInfo>,
    native_implementations: Vec<NativeImplementation>,
    entry_families: Vec<usize>,
    #[serde(serialize_with = "wire::serialize_scoped", deserialize_with = "wire::deserialize_scoped")]
    definitions: Vec<(Definition, Scope)>,
    #[serde(serialize_with = "wire::serialize_scoped", deserialize_with = "wire::deserialize_scoped")]
    families: Vec<(Family, Scope)>,
    constants: Vec<(String, u64)>,
    constant_functions: Vec<ConstantFunction>,
}

impl CheckedParts {
    /// Checks the cross-references the handle types cannot check themselves
    /// and assembles the module. `None` is a corrupt checked section.
    fn into_module(
        self,
        decoded: wire::Decoded,
        semantic_hash: crate::ids::ModuleHash,
        sources: SourceSet,
    ) -> Option<Module> {
        let CheckedParts {
            entries,
            native_implementations,
            entry_families,
            definitions,
            families,
            constants,
            constant_functions,
        } = self;
        let within = |reached: u32, length: usize| reached as usize <= length;
        let valid = within(decoded.entries, entries.len())
            && within(decoded.functions, definitions.len())
            && within(decoded.families, families.len())
            && entries
                .iter()
                .enumerate()
                .all(|(ordinal, entry)| entry.id.index() == ordinal)
            && unique(entries.iter().map(|entry| entry.name.as_str()))
            && unique(entries.iter().map(|entry| entry.stable))
            && unique(
                constants
                    .iter()
                    .map(|(name, _)| name.as_str())
                    .chain(constant_functions.iter().map(ConstantFunction::name)),
            )
            && entry_families.len() == entries.len()
            && entry_families.iter().all(|family| *family < families.len())
            && entries
                .iter()
                .all(|entry| entry.element_domain.well_formed())
            && unique(
                native_implementations
                    .iter()
                    .map(|native| (native.entry, native.backend)),
            );
        let valid = valid
            && native_implementations.iter().all(|native| {
                entries
                    .get(native.entry.index())
                    .is_some()
            });
        if !valid {
            return None;
        }
        let mut arenas = Vec::with_capacity(definitions.len());
        for (definition, scope) in &definitions {
            let arena = scope.defined?;
            let valid = scope.arena == Some(arena)
                && within(scope.locals, definition.body.locals.len())
                && within(scope.dimensions, definition.dimensions.len())
                && definition.file < sources.files().len();
            if !valid {
                return None;
            }
            arenas.push(arena);
        }
        if !unique(arenas.iter()) {
            return None;
        }
        for (family, scope) in &families {
            let contract = family.contract.index();
            let valid = scope.defined.is_none()
                && scope.locals == 0
                && scope.arena.is_none_or(|arena| arena == arenas[contract])
                && within(scope.dimensions, definitions[contract].0.dimensions.len());
            if !valid {
                return None;
            }
        }
        Some(Module {
            id: decoded.module,
            program: decoded.program,
            semantic_hash,
            sources: std::sync::Arc::new(sources),
            entries,
            native_implementations,
            entry_families,
            definitions: definitions
                .into_iter()
                .map(|(definition, _)| definition)
                .collect(),
            families: families.into_iter().map(|(family, _)| family).collect(),
            constants,
            constant_functions,
        })
    }
}

fn unique<T: Eq + std::hash::Hash>(items: impl IntoIterator<Item = T>) -> bool {
    let mut seen = std::collections::HashSet::new();
    items.into_iter().all(|item| seen.insert(item))
}

/// The framed sections of a verified payload.
struct Frame<'a> {
    source_hash: [u8; 32],
    semantic_hash: [u8; 32],
    files: Vec<(String, String)>,
    assets: Vec<(&'a str, BackendName, Vec<&'a str>)>,
    checked: &'a [u8],
}

impl<'a> Frame<'a> {
    fn read(payload: &'a [u8]) -> Result<Self, CheckedBundleError> {
        let mut reader = Reader {
            bytes: payload,
            offset: 0,
        };
        if reader.take(MAGIC.len())? != MAGIC {
            return Err(CheckedBundleError::Corrupt);
        }
        if reader.u32()? != BUNDLE_FORMAT_VERSION {
            return Err(CheckedBundleError::IncompatibleVersion);
        }
        if reader.string()? != COMPILER_SEMANTIC_VERSION
            || reader.string()? != crate::registry::REGISTRY_REVISION
        {
            return Err(CheckedBundleError::IncompatibleVersion);
        }
        let source_hash = reader.digest()?;
        let semantic_hash = reader.digest()?;
        let files = reader
            .counted(|reader| Ok((reader.string()?.to_owned(), reader.string()?.to_owned())))?;
        let table = reader.counted(|reader| reader.string())?;
        let assets = reader.counted(|reader| {
            let entry = reader.string()?;
            let backend =
                BackendName::parse(reader.string()?).ok_or(CheckedBundleError::Corrupt)?;
            let pieces = reader.counted(|reader| {
                let id = usize::try_from(reader.u32()?).map_err(|_| CheckedBundleError::Corrupt)?;
                table.get(id).copied().ok_or(CheckedBundleError::Corrupt)
            })?;
            Ok((entry, backend, pieces))
        })?;
        let length = usize::try_from(reader.u64()?).map_err(|_| CheckedBundleError::Corrupt)?;
        let checked = reader.take(length)?;
        if reader.offset != payload.len() {
            return Err(CheckedBundleError::Corrupt);
        }
        Ok(Self {
            source_hash,
            semantic_hash,
            files,
            assets,
            checked,
        })
    }
}

fn source_hash(sources: &SourceSet) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(COMPILER_SEMANTIC_VERSION.as_bytes());
    hash.update(crate::registry::REGISTRY_REVISION.as_bytes());
    for file in sources.files() {
        hash.update((file.path.len() as u64).to_le_bytes());
        hash.update(file.path.as_bytes());
        hash.update((file.text.len() as u64).to_le_bytes());
        hash.update(file.text.as_bytes());
    }
    hash.finalize().into()
}

fn count(out: &mut Vec<u8>, count: usize) {
    let count = u32::try_from(count).expect("checked-bundle section has more than u32::MAX items");
    out.extend_from_slice(&count.to_le_bytes());
}

fn string(out: &mut Vec<u8>, value: &str) {
    count(out, value.len());
    out.extend_from_slice(value.as_bytes());
}

struct Reader<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, length: usize) -> Result<&'a [u8], CheckedBundleError> {
        let end = self
            .offset
            .checked_add(length)
            .ok_or(CheckedBundleError::Corrupt)?;
        let value = self
            .bytes
            .get(self.offset..end)
            .ok_or(CheckedBundleError::Corrupt)?;
        self.offset = end;
        Ok(value)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], CheckedBundleError> {
        self.take(N)?
            .try_into()
            .map_err(|_| CheckedBundleError::Corrupt)
    }

    fn u32(&mut self) -> Result<u32, CheckedBundleError> {
        self.array().map(u32::from_le_bytes)
    }

    fn u64(&mut self) -> Result<u64, CheckedBundleError> {
        self.array().map(u64::from_le_bytes)
    }

    fn digest(&mut self) -> Result<[u8; 32], CheckedBundleError> {
        self.array()
    }

    fn string(&mut self) -> Result<&'a str, CheckedBundleError> {
        let length = usize::try_from(self.u32()?).map_err(|_| CheckedBundleError::Corrupt)?;
        std::str::from_utf8(self.take(length)?).map_err(|_| CheckedBundleError::Corrupt)
    }

    /// A `u32` count followed by that many items. Every item occupies at
    /// least four bytes, which bounds the count before allocating.
    fn counted<T>(
        &mut self,
        mut item: impl FnMut(&mut Self) -> Result<T, CheckedBundleError>,
    ) -> Result<Vec<T>, CheckedBundleError> {
        let count = usize::try_from(self.u32()?).map_err(|_| CheckedBundleError::Corrupt)?;
        if count > (self.bytes.len() - self.offset) / 4 {
            return Err(CheckedBundleError::Corrupt);
        }
        (0..count).map(|_| item(self)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checked::check_source;
    use crate::entry::ElementBindings;

    const SOURCE: &str = "fn twice(x: f32) -> f32:\n    return x + x\n\nfn scale[N](x: &tensor[N] f32, factor: f32, output: &mut tensor[N] f32):\n    parallel for i in 0..N:\n        output[i] = twice(x[i]) * factor\n\nfn prefix[N](x: &tensor[N] f32) -> tensor[N] f32:\n    let mut output = tensor[N] f32\n    let mut total = 0.0\n    for i in 0..N:\n        if x[i] > 0.0:\n            total = total + x[i]\n        output[i] = total\n    return output\n\nnative twice for metal from \"twice.metal\":\n    launch twice:\n        threadgroups (1, 1, 1)\n        threads_per_threadgroup (1, 1, 1)\n";

    fn checked() -> CheckedModule {
        let mut module = check_source(SourceSet::new(vec![SourceFile {
            path: "snapshot.seismic".into(),
            text: SOURCE.into(),
        }]))
        .unwrap();
        let twice = module.entry_named("twice").unwrap();
        module
            .capture_native_asset(twice, BackendName::Metal, "kernel version one".into())
            .unwrap();
        module
    }

    /// Replaces the checksum trailer so only the payload decides the outcome.
    fn resealed(mut bytes: Vec<u8>) -> Vec<u8> {
        let payload = bytes.len() - 32;
        let digest = Sha256::digest(&bytes[..payload]);
        bytes[payload..].copy_from_slice(&digest);
        bytes
    }

    /// `bytes` held for the process, as a build embeds a bundle.
    fn embedded(bytes: Vec<u8>) -> &'static [u8] {
        bytes.leak()
    }

    /// A module constant declared in one file is the integer it names in
    /// every file, the checked module exports it, and its bundle carries it;
    /// two of one name, or one named like a function, are refused.
    #[test]
    fn module_constants_are_shared_by_the_source_set_and_carried_by_the_bundle() {
        let file = |path: &str, text: &str| SourceFile { path: path.into(), text: text.into() };
        let words = file("words.seismic", "const FIRST = 2\nconst STRIDE = 3\n");
        let user = file(
            "user.seismic",
            "fn pick[C](control: &tensor[C] i32) -> i32 where C >= FIRST + STRIDE:\n    return control[FIRST + STRIDE - 1]\n",
        );
        let module = check_source(SourceSet::new(vec![words.clone(), user])).unwrap();
        let expected = [("FIRST".to_owned(), 2), ("STRIDE".to_owned(), 3)];
        assert_eq!(module.constants(), expected);
        let decoded = decode_checked_bundle(embedded(encode_checked_bundle(&module))).unwrap();
        assert_eq!(decoded.constants(), expected);
        let twice = file("twice.seismic", "const FIRST = 5\n");
        assert!(check_source(SourceSet::new(vec![words.clone(), twice])).is_err());
        let clash = file("clash.seismic", "fn FIRST() -> i32:\n    return 1\n");
        assert!(check_source(SourceSet::new(vec![words, clash])).is_err());
    }

    /// A module constant function declared in one file is its body at the
    /// arguments wherever an expression of another calls it, a portable
    /// one's or a native one's, the checked module exports it, and its
    /// bundle carries it. Two of one
    /// name (or one named like a constant or a function), a call of another
    /// arity, and a body reading anything but its parameters are refused.
    #[test]
    fn module_constant_functions_are_called_by_natives_and_carried_by_the_bundle() {
        use crate::checked::ConstantBody as B;
        let file = |path: &str, text: &str| SourceFile { path: path.into(), text: text.into() };
        let shapes = file("shapes.seismic", "const WIDE = 64\nconst GROUPS(STAGED) = 1 + STAGED * (WIDE - 1)\n");
        let native = |call: &str| {
            file(
                "scale.seismic",
                &format!("fn scale[N](x: &tensor[N] f32, output: &mut tensor[N] f32) where N >= GROUPS(0):\n    parallel for i in 0..N:\n        output[i] = x[i]\n\nnative scale for metal from \"scale.metal\":\n    launch scale:\n        threadgroups ({call}, 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n"),
            )
        };
        let module = check_source(SourceSet::new(vec![shapes.clone(), native("GROUPS(min(N, 1))")])).unwrap();
        let expected = [ConstantFunction::new(
            "GROUPS".to_owned(),
            vec!["STAGED".to_owned()],
            B::Add(
                Box::new(B::Constant(1)),
                Box::new(B::Mul(
                    Box::new(B::Parameter("STAGED".to_owned())),
                    Box::new(B::Sub(Box::new(B::Constant(64)), Box::new(B::Constant(1)))),
                )),
            ),
        )
        .unwrap()];
        assert_eq!(module.constant_functions(), expected);
        let scale = module.entry_named("scale").unwrap();
        let groups = &module.native_implementation(scale, BackendName::Metal).unwrap().launches[0].groups[0];
        for (n, value) in [(0, 1), (3, 64)] {
            assert_eq!(groups.evaluate(&|name| (name == "N").then_some(n), &|_| None), Ok(value));
        }
        let decoded = decode_checked_bundle(embedded(encode_checked_bundle(&module))).unwrap();
        assert_eq!(decoded.constant_functions(), expected);
        for refused in [
            vec![shapes.clone(), native("GROUPS(N, 1)")],
            vec![shapes.clone(), file("twice.seismic", "const GROUPS(A) = A\n")],
            vec![shapes.clone(), file("constant.seismic", "const WIDE(A) = A\n")],
            vec![shapes.clone(), file("function.seismic", "fn GROUPS() -> i32:\n    return 1\n")],
            vec![file("reads.seismic", "const SPAN(A) = A + B\n")],
            vec![file("parameters.seismic", "const SPAN(A, A) = A\n")],
            vec![file("repeats.seismic", "const SPAN(A) = A * A\n")],
            vec![file("ceil.seismic", "const SPAN(A) = ceil_div(A, 4)\n")],
            vec![file("least.seismic", "const SPAN(A) = min(A, 4)\n")],
            vec![file("most.seismic", "const SPAN(A) = max(A, 4)\n")],
        ] {
            assert!(check_source(SourceSet::new(refused)).is_err());
        }
    }

    /// The checked section's owned form writes exactly the bytes it was read
    /// from: its scoped elements, dimension ordinals and declared names
    /// serialize as the borrowed form's derive wrote them.
    #[test]
    fn the_checked_parts_write_the_section_they_were_read_from() {
        let encoded = embedded(encode_checked_bundle(&checked()));
        let frame = Frame::read(verified(encoded).unwrap()).unwrap();
        let (parts, decoded) = wire::decode(|| {
            postcard::from_bytes::<CheckedParts>(frame.checked)
                .map_err(|_| wire::WireError("checked section does not decode"))
        })
        .unwrap();
        assert!(!parts.definitions.is_empty());
        let rewritten = wire::encode(decoded.module, decoded.program, || postcard::to_stdvec(&parts)).unwrap();
        assert_eq!(rewritten, frame.checked);
    }

    #[test]
    fn decoding_rebuilds_the_checked_module_under_fresh_owners() {
        let module = checked();
        let encoded = embedded(encode_checked_bundle(&module));
        let first = decode_checked_bundle(encoded).unwrap();
        let second = decode_checked_bundle(encoded).unwrap();
        assert_eq!(encode_checked_bundle(&first), encoded);
        assert_eq!(first.semantic_hash(), module.semantic_hash());
        assert_eq!(first.sources(), module.sources());
        assert_eq!(first.entries().len(), module.entries().len());
        for (decoded, original) in first.entries().iter().zip(module.entries()) {
            assert_eq!(decoded.stable, original.stable);
            assert_eq!(decoded.content, original.content);
            assert_eq!(decoded.parameter_types, original.parameter_types);
            assert_eq!(decoded.element_domain, original.element_domain);
        }
        // Two decodes allocate distinct owners, like two checks of one source.
        assert_ne!(first.entries()[0].id, second.entries()[0].id);
        let twice = first.entry_named("twice").unwrap();
        assert_eq!(
            first.native_asset(twice, BackendName::Metal).map(|asset| asset.text),
            Some("kernel version one")
        );
        for info in first.entries() {
            first
                .entry(info.id, &ElementBindings::default())
                .expect("a decoded entry builds its logical entry");
        }
    }

    #[test]
    fn external_bundles_check_their_sources() {
        let module = checked();
        let encoded = encode_checked_bundle(&module);
        let checked = check_bundle_sources(&encoded).unwrap();
        assert_eq!(encode_checked_bundle(&checked), encoded);
        // A source section that no longer checks is rejected even though the
        // checked section still decodes.
        let broken = SOURCE.replacen("return x + x", "return x + y", 1);
        let mut bytes = encoded.clone();
        let at = bytes
            .windows(SOURCE.len())
            .position(|window| window == SOURCE.as_bytes())
            .unwrap();
        bytes[at..at + broken.len()].copy_from_slice(broken.as_bytes());
        assert_eq!(
            check_bundle_sources(&resealed(bytes.clone())).err(),
            Some(CheckedBundleError::HashMismatch),
            "the header's source hash no longer matches"
        );
        let hash_at = 8
            + 4
            + 4
            + COMPILER_SEMANTIC_VERSION.len()
            + 4
            + crate::registry::REGISTRY_REVISION.len();
        let broken_sources = SourceSet::new(vec![SourceFile {
            path: "snapshot.seismic".into(),
            text: broken,
        }]);
        bytes[hash_at..hash_at + 32].copy_from_slice(&source_hash(&broken_sources));
        let bytes = embedded(resealed(bytes));
        assert!(decode_checked_bundle(bytes).is_ok());
        assert_eq!(
            check_bundle_sources(bytes).err(),
            Some(CheckedBundleError::Corrupt)
        );
    }

    /// An asset's `#line`-delimited pieces are stored once however often
    /// they repeat (every kernel inlines the same headers), and the asset
    /// still decodes, and checks, to exactly its text.
    #[test]
    fn repeated_asset_pieces_are_stored_once_and_decode_exactly() {
        for text in ["", "plain", "#line 1 \"a\"\nx\n", "a\n#line 1 \"h\"\nh\n#line 2 \"k\"\nk"] {
            assert_eq!(asset_pieces(text).collect::<String>(), text);
        }
        let header = format!("\n#line 1 \"shared.h\"\n{}", "constant float SHARED = 1.0;\n".repeat(200));
        let with_asset = |text: String| {
            let mut module = checked();
            let twice = module.entry_named("twice").unwrap();
            module
                .capture_native_asset(twice, BackendName::Metal, AssetText::Text(text.into()))
                .unwrap();
            encode_checked_bundle(&module)
        };
        let once = with_asset(format!("kernel{header}\n#line 3 \"twice.metal\"\nbody"));
        let text = format!("kernel{header}\n#line 3 \"twice.metal\"\nbody{header}\n#line 9 \"twice.metal\"\ntail");
        let repeated = with_asset(text.clone());
        assert!(
            repeated.len() - once.len() < header.len() / 4,
            "the repeated header is stored again: {} -> {} bytes",
            once.len(),
            repeated.len()
        );
        let decoded = decode_checked_bundle(embedded(repeated.clone())).unwrap();
        let twice = decoded.entry_named("twice").unwrap();
        assert_eq!(decoded.native_asset(twice, BackendName::Metal).unwrap().text, text);
        assert_eq!(encode_checked_bundle(&decoded), repeated);
        let checked = check_bundle_sources(&repeated).unwrap();
        let twice = checked.entry_named("twice").unwrap();
        assert_eq!(checked.native_asset(twice, BackendName::Metal).unwrap().text, text);
    }

    #[test]
    fn assets_affect_the_bytes() {
        let mut module = checked();
        let first = encode_checked_bundle(&module);
        let twice = module.entry_named("twice").unwrap();
        module
            .capture_native_asset(twice, BackendName::Metal, "kernel version two".into())
            .unwrap();
        assert_ne!(first, encode_checked_bundle(&module));
    }

    #[test]
    fn corruption_and_incompatible_wire_fail_closed() {
        let encoded = embedded(encode_checked_bundle(&checked()));
        assert_eq!(
            decode_checked_bundle(&[]).err(),
            Some(CheckedBundleError::Corrupt)
        );
        assert_eq!(
            decode_checked_bundle(&encoded[..31]).err(),
            Some(CheckedBundleError::Corrupt)
        );
        let truncated = resealed(encoded[..encoded.len() - 40].to_vec());
        assert_eq!(
            decode_checked_bundle(embedded(truncated)).err(),
            Some(CheckedBundleError::Corrupt)
        );
        let mut flipped = encoded.to_vec();
        flipped[encoded.len() / 2] ^= 1;
        assert_eq!(
            decode_checked_bundle(embedded(flipped)).err(),
            Some(CheckedBundleError::HashMismatch)
        );
        let mut version = encoded.to_vec();
        version[8..12].copy_from_slice(&3u32.to_le_bytes());
        assert_eq!(
            decode_checked_bundle(embedded(resealed(version))).err(),
            Some(CheckedBundleError::IncompatibleVersion)
        );
    }

    #[test]
    fn previous_checker_semantic_version_cannot_reuse_a_bundle() {
        let mut encoded = encode_checked_bundle(&checked());
        let version_start = 8 + 4 + 4;
        let version_end = version_start + COMPILER_SEMANTIC_VERSION.len();
        encoded[version_start..version_end].copy_from_slice(b"seismic-semantics-v09");
        let encoded = embedded(resealed(encoded));
        assert_eq!(
            decode_checked_bundle(encoded).err(),
            Some(CheckedBundleError::IncompatibleVersion)
        );
    }

    /// Every single-byte change to the checked section, resealed, either
    /// still decodes (a changed span, flag or constant is structurally
    /// valid) or fails as `Corrupt`; none panics.
    #[test]
    fn damaged_checked_sections_fail_closed() {
        let encoded = encode_checked_bundle(&checked());
        let payload = encoded.len() - 32;
        let frame = Frame::read(&encoded[..payload]).unwrap();
        let start = payload - frame.checked.len();
        let mut rejected = 0;
        for position in start..payload {
            for change in [0x01, 0x80, 0xff] {
                let mut bytes = encoded.clone();
                bytes[position] ^= change;
                let bytes = embedded(resealed(bytes));
                let outcome = std::panic::catch_unwind(|| decode_checked_bundle(bytes));
                match outcome.unwrap_or_else(|_| panic!("byte {position} ^ {change:#x} panics")) {
                    Ok(_) => {}
                    Err(error) => {
                        assert_eq!(error, CheckedBundleError::Corrupt);
                        rejected += 1;
                    }
                }
            }
        }
        assert!(rejected > 0);
    }
}
