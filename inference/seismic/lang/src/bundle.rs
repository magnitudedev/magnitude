//! A Seismic bundle contains canonical source files and the native assets
//! declared by those files. Decoding checks the complete program with the
//! same frontend as an ordinary source load, without accessing the filesystem.

use crate::registry::{BackendName, REGISTRY_REVISION};
use crate::source::{ProgramSources, SourceFile, SourceSet, check_program};
use sha2::{Digest, Sha256};

const MAGIC: &[u8; 8] = b"SEISBND6";
const CHECKSUM_BYTES: usize = 32;

/// Version of the source snapshot layout.
pub const BUNDLE_FORMAT_VERSION: u32 = 19;

/// Included with the registry revision in the snapshot's content identity.
pub const COMPILER_SEMANTIC_VERSION: &str = "seismic-semantics-v10";

/// One captured source for each declared entry and backend.
pub type ProgramAssets = std::collections::BTreeMap<(String, BackendName), String>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CheckedBundleError {
    Corrupt,
    IncompatibleVersion,
    HashMismatch,
}

impl std::fmt::Display for CheckedBundleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Corrupt => f.write_str("source bundle is corrupt"),
            Self::IncompatibleVersion => {
                f.write_str("source bundle requires a different format, compiler or registry")
            }
            Self::HashMismatch => f.write_str("source bundle content hash does not match"),
        }
    }
}

impl std::error::Error for CheckedBundleError {}

fn count(out: &mut Vec<u8>, n: usize) {
    let n = u32::try_from(n).expect("source bundle field exceeds the u32 length limit");
    out.extend_from_slice(&n.to_le_bytes());
}

fn string(out: &mut Vec<u8>, text: &str) {
    count(out, text.len());
    out.extend_from_slice(text.as_bytes());
}

/// Encode the files returned by [`ProgramSources::files`] and their captured
/// assets. The checksum covers the compiler identity, paths and all content.
pub fn encode_source_bundle(sources: &SourceSet, assets: &ProgramAssets) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&BUNDLE_FORMAT_VERSION.to_le_bytes());
    string(&mut out, COMPILER_SEMANTIC_VERSION);
    string(&mut out, REGISTRY_REVISION);
    count(&mut out, sources.files().len());
    for file in sources.files() {
        string(&mut out, &file.path);
        string(&mut out, &file.text);
    }
    count(&mut out, assets.len());
    for ((entry, backend), source) in assets {
        string(&mut out, entry);
        string(&mut out, backend.as_str());
        string(&mut out, source);
    }
    let checksum = Sha256::digest(&out);
    out.extend_from_slice(&checksum);
    out
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], CheckedBundleError> {
        let (value, rest) = self
            .0
            .split_at_checked(n)
            .ok_or(CheckedBundleError::Corrupt)?;
        self.0 = rest;
        Ok(value)
    }

    fn u32(&mut self) -> Result<u32, CheckedBundleError> {
        let bytes = self.take(4)?.try_into().expect("four-byte field");
        Ok(u32::from_le_bytes(bytes))
    }

    fn string(&mut self) -> Result<&'a str, CheckedBundleError> {
        let n = self.u32()? as usize;
        std::str::from_utf8(self.take(n)?).map_err(|_| CheckedBundleError::Corrupt)
    }
}

/// Recheck source semantics and require one asset for every native declaration.
/// Reject alternative encodings that would change identity after a round trip.
pub fn decode_source_bundle(
    bytes: &[u8],
) -> Result<(ProgramSources, ProgramAssets), CheckedBundleError> {
    use CheckedBundleError::{Corrupt, HashMismatch, IncompatibleVersion};

    let split = bytes.len().checked_sub(CHECKSUM_BYTES).ok_or(Corrupt)?;
    let (payload, checksum) = bytes.split_at(split);
    if Sha256::digest(payload)[..] != *checksum {
        return Err(HashMismatch);
    }
    let mut reader = Reader(payload);
    if reader.take(MAGIC.len())? != MAGIC {
        return Err(Corrupt);
    }
    if reader.u32()? != BUNDLE_FORMAT_VERSION
        || reader.string()? != COMPILER_SEMANTIC_VERSION
        || reader.string()? != REGISTRY_REVISION
    {
        return Err(IncompatibleVersion);
    }

    // Counts are untrusted. Allocate only for records already read.
    let mut files = SourceSet::default();
    let mut paths = Vec::new();
    for _ in 0..reader.u32()? {
        let path = reader.string()?;
        paths.push(path);
        files.push(SourceFile {
            path: path.to_owned(),
            text: reader.string()?.to_owned(),
        });
    }
    let mut assets = ProgramAssets::new();
    for _ in 0..reader.u32()? {
        let entry = reader.string()?.to_owned();
        let backend = BackendName::parse(reader.string()?).ok_or(Corrupt)?;
        let key = (entry, backend);
        if assets
            .last_key_value()
            .is_some_and(|(last, _)| last >= &key)
        {
            return Err(Corrupt);
        }
        assets.insert(key, reader.string()?.to_owned());
    }
    if !reader.0.is_empty() {
        return Err(Corrupt);
    }
    let checked = check_program(files).map_err(|_| Corrupt)?;
    let canonical_paths = checked
        .files()
        .files()
        .iter()
        .map(|file| file.path.as_str());
    if !canonical_paths.eq(paths) || !checked.program.native.keys().eq(assets.keys()) {
        return Err(Corrupt);
    }
    Ok((checked, assets))
}

#[cfg(test)]
mod tests {
    use super::*;
    use CheckedBundleError::{Corrupt, HashMismatch, IncompatibleVersion};

    const SOURCE: &str = r#"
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

    fn files(path: &str, text: &str) -> SourceSet {
        SourceSet::new(vec![SourceFile {
            path: path.into(),
            text: text.into(),
        }])
    }

    fn assets() -> ProgramAssets {
        ProgramAssets::from([(("copy_buf".into(), BackendName::Metal), "captured".into())])
    }

    fn reseal(payload: &mut Vec<u8>) {
        let checksum = Sha256::digest(&*payload);
        payload.extend_from_slice(&checksum);
    }

    #[test]
    fn snapshot_identity_covers_source_path_text_and_declared_assets() {
        let sources = files("copy.seismic", SOURCE);
        let mut assets = assets();
        let encoded = encode_source_bundle(&sources, &assets);
        let (checked, captured) = decode_source_bundle(&encoded).unwrap();
        assert_eq!(checked.files(), &sources);
        assert_eq!(captured, assets);
        assert_eq!(encode_source_bundle(checked.files(), &captured), encoded);

        assert_ne!(
            encode_source_bundle(&files("renamed.seismic", SOURCE), &assets),
            encoded
        );
        assert_ne!(
            encode_source_bundle(&files("copy.seismic", SOURCE.trim()), &assets),
            encoded
        );
        assets.values_mut().next().unwrap().push_str(" changed");
        assert_ne!(encode_source_bundle(&sources, &assets), encoded);
    }

    #[test]
    fn rechecks_source_and_requires_exact_asset_coverage() {
        let sources = files("copy.seismic", SOURCE);
        let mut extra = assets();
        extra.insert(("copy_buf".into(), BackendName::Cuda), "extra".into());
        let invalid = SOURCE.replace("x[i]", "absent[i]");
        for snapshot in [
            encode_source_bundle(&files("copy.seismic", &invalid), &assets()),
            encode_source_bundle(&files("./copy.seismic", SOURCE), &assets()),
            encode_source_bundle(&sources, &ProgramAssets::new()),
            encode_source_bundle(&sources, &extra),
        ] {
            assert_eq!(decode_source_bundle(&snapshot).err(), Some(Corrupt));
        }
    }

    #[test]
    fn rejects_corruption_and_incompatible_identities() {
        let mut encoded = encode_source_bundle(&files("copy.seismic", SOURCE), &assets());
        let payload_end = encoded.len() - CHECKSUM_BYTES;
        encoded[payload_end - 1] ^= 1;
        assert_eq!(decode_source_bundle(&encoded).err(), Some(HashMismatch));
        encoded[payload_end - 1] ^= 1;
        encoded.truncate(payload_end);

        let format = MAGIC.len();
        let compiler = format + 4 + 4;
        let registry = compiler + COMPILER_SEMANTIC_VERSION.len() + 4;
        for byte in [format, compiler, registry] {
            let mut changed = encoded.clone();
            changed[byte] ^= 1;
            reseal(&mut changed);
            assert_eq!(
                decode_source_bundle(&changed).err(),
                Some(IncompatibleVersion)
            );
        }
        for split in [0, format, registry, payload_end - 1] {
            let mut truncated = encoded[..split].to_vec();
            reseal(&mut truncated);
            assert_eq!(decode_source_bundle(&truncated).err(), Some(Corrupt));
        }
        encoded.push(0);
        reseal(&mut encoded);
        assert_eq!(decode_source_bundle(&encoded).err(), Some(Corrupt));
    }
}
