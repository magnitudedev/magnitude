//! Test fixtures: synthetic GGUF files (real headers with small F32 tensors), and directories
//! Magnitude can't read.

use std::path::{Path, PathBuf};

pub(crate) enum Meta<'a> {
    Str(&'a str),
    U32(u32),
    Bool(bool),
    Strs(&'a [&'a str]),
}

const ALIGNMENT: usize = 32;
const TENSOR_ELEMENTS: u64 = 32;

fn push_string(bytes: &mut Vec<u8>, value: &str) {
    bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
    bytes.extend_from_slice(value.as_bytes());
}

pub(crate) fn gguf_bytes(metadata: &[(&str, Meta<'_>)], tensors: &[&str]) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"GGUF");
    bytes.extend_from_slice(&3_u32.to_le_bytes());
    bytes.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
    for (key, value) in metadata {
        push_string(&mut bytes, key);
        match value {
            Meta::Str(value) => {
                bytes.extend_from_slice(&8_u32.to_le_bytes());
                push_string(&mut bytes, value);
            }
            Meta::U32(value) => {
                bytes.extend_from_slice(&4_u32.to_le_bytes());
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            Meta::Bool(value) => {
                bytes.extend_from_slice(&7_u32.to_le_bytes());
                bytes.push(u8::from(*value));
            }
            Meta::Strs(values) => {
                bytes.extend_from_slice(&9_u32.to_le_bytes());
                bytes.extend_from_slice(&8_u32.to_le_bytes());
                bytes.extend_from_slice(&(values.len() as u64).to_le_bytes());
                for value in *values {
                    push_string(&mut bytes, value);
                }
            }
        }
    }
    let tensor_bytes = TENSOR_ELEMENTS * 4;
    for (index, name) in tensors.iter().enumerate() {
        push_string(&mut bytes, name);
        bytes.extend_from_slice(&1_u32.to_le_bytes());
        bytes.extend_from_slice(&TENSOR_ELEMENTS.to_le_bytes());
        bytes.extend_from_slice(&0_u32.to_le_bytes());
        bytes.extend_from_slice(&(index as u64 * tensor_bytes).to_le_bytes());
    }
    bytes.resize(bytes.len().next_multiple_of(ALIGNMENT), 0);
    bytes.resize(bytes.len() + tensors.len() * tensor_bytes as usize, 0);
    bytes
}

pub(crate) fn write_gguf(path: &Path, metadata: &[(&str, Meta<'_>)], tensors: &[&str]) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(path, gguf_bytes(metadata, tensors)).unwrap();
}

/// A model whose header is distinguished by `name`.
pub(crate) fn write_model(path: &Path, name: &str) {
    write_gguf(
        path,
        &[
            ("general.architecture", Meta::Str("llama")),
            ("general.name", Meta::Str(name)),
        ],
        &["token_embd.weight", "blk.0.attn_q.weight"],
    );
}

/// A model with built-in prediction heads, whatever its name says.
pub(crate) fn write_mtp_model(path: &Path, name: &str) {
    write_gguf(
        path,
        &[
            ("general.architecture", Meta::Str("qwen35")),
            ("general.name", Meta::Str(name)),
            ("qwen35.nextn_predict_layers", Meta::U32(1)),
        ],
        &[
            "token_embd.weight",
            "blk.0.attn_q.weight",
            "blk.1.nextn.eh_proj.weight",
        ],
    );
}

pub(crate) fn write_dflash_drafter(path: &Path, name: &str) {
    write_gguf(
        path,
        &[
            ("general.architecture", Meta::Str("dflash")),
            ("general.name", Meta::Str(name)),
        ],
        &["blk.0.attn_q.weight"],
    );
}

pub(crate) fn write_projector(path: &Path, name: &str) {
    write_gguf(
        path,
        &[
            ("general.architecture", Meta::Str("clip")),
            ("general.name", Meta::Str(name)),
        ],
        &["v.patch_embd.weight"],
    );
}

/// The reason the engine's DeepSeek V4.1 family is withheld from serving.
pub(crate) const DEEPSEEK41_WITHHELD: &str = "DeepSeek V4.1 Flash is withheld: its output diverges \
     from the reference on long non-repeating text (an unresolved precision defect)";

/// Architecture sets shaped like the engine's: the service never holds its own, so tests supply
/// these the way the server supplies the engine's.
pub(crate) fn engine_architectures() -> crate::candidate_files::RecognizedArchitectures {
    crate::candidate_files::RecognizedArchitectures::new(
        ["llama", "qwen35", "qwen35moe", "qwen4exp", "nemotron_h_moe", "gemma4", "deepseek41"],
        ["dflash", "gemma4-assistant", "qwen4exp"],
    )
    .withholding([("deepseek41", DEEPSEEK41_WITHHELD)])
}

/// The engine's assessment fixtures, found through the crate directory cargo
/// names to the running test.
pub(crate) fn assessment_fixtures() -> PathBuf {
    manifest_dir().join("../../engine/fixtures/assessment")
}

/// This crate's directory, as cargo names it to the running test.
pub(crate) fn manifest_dir() -> PathBuf {
    PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"))
}

/// A real GGUF header from the engine's assessment fixtures, decompressed.
pub(crate) fn fixture_header(name: &str) -> Vec<u8> {
    use std::io::Read;
    let path = assessment_fixtures()
        .join("headers")
        .join(format!("{name}.gguf.gz"));
    let mut bytes = Vec::new();
    flate2::read::GzDecoder::new(std::fs::File::open(&path).expect("fixture"))
        .read_to_end(&mut bytes)
        .expect("gzipped fixture");
    bytes
}

/// A directory whose permissions deny reading it, restored when dropped so the temporary tree can
/// be removed.
pub(crate) struct LockedDirectory(#[cfg_attr(not(unix), allow(dead_code))] std::path::PathBuf);

impl LockedDirectory {
    /// Locks `path`, or `None` when it stays readable (such as for root or on non-Unix platforms),
    /// so a test can skip.
    #[cfg(unix)]
    pub(crate) fn lock(path: &Path) -> Option<Self> {
        use std::os::unix::fs::PermissionsExt;
        std::fs::create_dir_all(path).unwrap();
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o000)).unwrap();
        let locked = Self(path.to_path_buf());
        std::fs::read_dir(path).is_err().then_some(locked)
    }

    /// Non-Unix platforms do not support POSIX mode `0o000` directory locks.
    #[cfg(not(unix))]
    pub(crate) fn lock(_path: &Path) -> Option<Self> {
        None
    }
}

impl Drop for LockedDirectory {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o755));
        }
    }
}
