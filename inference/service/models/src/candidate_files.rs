//! The files of a candidate (a Hugging Face repository at a commit, or a local folder) grouped
//! into versions and companions. A file's role comes from its header, never its name; names
//! only group shards and label versions for presentation.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use magnitude_artifacts::gguf::{Directory, PROJECTOR_ARCHITECTURE, Value};
use magnitude_service_contracts::InventoryError;
use serde::{Deserialize, Serialize};

/// The `general.architecture` values the engine recognizes as targets and as separate drafters,
/// and the target architectures whose family is withheld from serving, each with why. The service
/// holds no list of its own; the server supplies the engine's.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RecognizedArchitectures {
    pub targets: BTreeSet<String>,
    pub drafters: BTreeSet<String>,
    pub withheld: BTreeMap<String, String>,
}

impl RecognizedArchitectures {
    /// A stable key for these sets, the withheld ones and their reasons among them, for caches of
    /// results that depend on them.
    #[must_use]
    pub fn key(&self) -> String {
        format!(
            "{}|{}|{}",
            self.targets.iter().cloned().collect::<Vec<_>>().join(","),
            self.drafters.iter().cloned().collect::<Vec<_>>().join(","),
            self.withheld
                .iter()
                .map(|(architecture, reason)| format!("{architecture}={reason}"))
                .collect::<Vec<_>>()
                .join(",")
        )
    }

    #[must_use]
    pub fn new<'a>(
        targets: impl IntoIterator<Item = &'a str>,
        drafters: impl IntoIterator<Item = &'a str>,
    ) -> Self {
        Self {
            targets: targets.into_iter().map(ToOwned::to_owned).collect(),
            drafters: drafters.into_iter().map(ToOwned::to_owned).collect(),
            withheld: BTreeMap::new(),
        }
    }

    /// These sets with `withheld` target architectures, each with why its family is withheld.
    #[must_use]
    pub fn withholding<'a>(
        mut self,
        withheld: impl IntoIterator<Item = (&'a str, &'a str)>,
    ) -> Self {
        self.withheld = withheld
            .into_iter()
            .map(|(architecture, reason)| (architecture.to_owned(), reason.to_owned()))
            .collect();
        self
    }

    /// Why a model declaring `architecture` is withheld from serving, when it is.
    #[must_use]
    pub fn withheld(&self, architecture: &str) -> Option<&str> {
        self.withheld.get(architecture).map(String::as_str)
    }

    /// Whether the service serves a model declaring `architecture`: one the engine runs as a
    /// target, of a family not withheld.
    #[must_use]
    pub fn serves(&self, architecture: &str) -> bool {
        self.targets.contains(architecture) && self.withheld(architecture).is_none()
    }

    /// Whether search lists a repository whose Hub-level architecture is `architecture` as
    /// supported: one the service serves. The Hub describes one file it picks, sometimes a
    /// projector, so `clip` and an absent architecture stay for the per-file check.
    #[must_use]
    pub fn admits_repository(&self, architecture: Option<&str>) -> bool {
        match architecture {
            None | Some(PROJECTOR_ARCHITECTURE) => true,
            Some(architecture) => self.serves(architecture),
        }
    }

    /// Whether a GGUF declaring `architecture` is a separate drafter by its architecture alone:
    /// one the engine binds only as a drafter. An architecture the engine also runs as a target (a
    /// prediction head) is told apart by its tensors.
    #[must_use]
    pub fn is_separate_drafter(&self, architecture: &str) -> bool {
        self.drafters.contains(architecture) && !self.targets.contains(architecture)
    }

    /// Whether a GGUF header declares a drafter: an architecture the engine binds only as a
    /// drafter, or an architecture the engine doesn't run as a target whose `general.tags` mark
    /// it for speculative decoding (a drafter architecture the engine doesn't know yet, such as
    /// a community DFlash conversion). An architecture the engine runs as a target is told apart
    /// by its tensors.
    #[must_use]
    pub fn declares_drafter(&self, architecture: &str, tags: &[String]) -> bool {
        self.is_separate_drafter(architecture)
            || (!self.targets.contains(architecture) && speculative_decoding_tags(tags))
    }
}

/// Whether tags (a Hub repository's, or a GGUF header's `general.tags`) mark a drafter for
/// speculative decoding.
#[must_use]
pub fn speculative_decoding_tags(tags: &[String]) -> bool {
    tags.iter().any(|tag| {
        matches!(
            tag.to_ascii_lowercase().as_str(),
            "speculative-decoding" | "speculative-decoding-draft" | "draft-model" | "speculator"
        )
    })
}

/// What a GGUF is for, read from its header.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CandidateFileRole {
    Target {
        architecture: Option<String>,
    },
    Projector,
    Drafter {
        architecture: String,
    },
    /// A file that is not a model: quantization data such as an importance matrix, or a GGUF that
    /// holds no weights.
    Auxiliary,
}

/// The GGUF split header fields that identify a file's slot in a multi-part split GGUF.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SplitMetadata {
    /// Zero-based shard index (`split.no`).
    pub index: u32,
    /// Total shard count (`split.count`).
    pub count: u32,
    /// Optional total tensor count across all shards (`split.tensors.count`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tensors_count: Option<u64>,
}

impl SplitMetadata {
    /// Extract `(split.no, split.count, split.tensors.count)` from a GGUF header when the file
    /// belongs to a multi-part split (`split.count > 1` and `split.no < split.count`).
    #[must_use]
    pub fn of(directory: &Directory) -> Option<Self> {
        let index = directory
            .value("split.no")
            .and_then(Value::unsigned)
            .and_then(|value| u32::try_from(value).ok())?;
        let count = directory
            .value("split.count")
            .and_then(Value::unsigned)
            .and_then(|value| u32::try_from(value).ok())?;
        (count > 1 && index < count).then(|| Self {
            index,
            count,
            tensors_count: directory
                .value("split.tensors.count")
                .and_then(Value::unsigned),
        })
    }
}

impl CandidateFileRole {
    /// The role of the file with this header directory and its `general.tags`
    /// ([`crate::gguf::header_tags`]).
    #[must_use]
    pub fn of(
        directory: &Directory,
        tags: &[String],
        architectures: &RecognizedArchitectures,
    ) -> Self {
        if directory.value("general.type").and_then(Value::string) == Some("imatrix") {
            return Self::Auxiliary;
        }
        // A later shard (`split.no > 0`) is never a standalone model, drafter, or projector.
        if SplitMetadata::of(directory).is_some_and(|split| split.index > 0) {
            return Self::Auxiliary;
        }
        // A split's first shard may hold only metadata; any other file without tensors holds no
        // weights.
        let split = directory
            .value("split.count")
            .and_then(Value::unsigned)
            .is_some_and(|count| count > 1);
        if directory.tensors.is_empty() && !split {
            return Self::Auxiliary;
        }
        let architecture = directory
            .value("general.architecture")
            .and_then(Value::string)
            .map(ToOwned::to_owned);
        let tensors = crate::gguf::GgufTensors::of(directory, architecture.as_deref());
        match crate::gguf::role(architecture.as_deref(), tags, tensors, architectures) {
            crate::gguf::GgufRole::Projector => Self::Projector,
            crate::gguf::GgufRole::Drafter => match architecture {
                Some(architecture) => Self::Drafter { architecture },
                None => Self::Target { architecture: None },
            },
            crate::gguf::GgufRole::Model { .. } => Self::Target { architecture },
        }
    }
}

/// Inspect one GGUF header held in memory for both its directory and its catalog-facing metadata
/// (the `general.file_type` quantization among them). The header is parsed once, and its bytes
/// become the directory's: its arrays' payloads are spans of them.
pub fn header_inspection(
    header: Vec<u8>,
) -> Result<(Directory, crate::gguf::GgufInspection), InventoryError> {
    use sha2::Digest;
    let digest = format!("{:x}", sha2::Sha256::digest(&header));
    let length = header.len() as u64;
    let (directory, unknown_types) =
        crate::gguf::known_tensors_and_unknown_types(magnitude_artifacts::gguf::read_header(header))
            .and_then(|(directory, unknown)| {
                directory.require_execution_byte_order().map(|()| (directory, unknown))
            })
            .map_err(|error| InventoryError::Integrity(error.to_string()))?;
    let header_bytes = crate::gguf::header_extent(&directory, length);
    let inspection = crate::gguf::interpret(&directory, &unknown_types, digest, header_bytes)
        .map_err(|error| InventoryError::Integrity(error.to_string()))?;
    Ok((directory, inspection))
}

/// What one GGUF header says about its file, which a candidate needs to group, label and match
/// it. It is a function of the header bytes and the recognized architectures, so it is cached by
/// both.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HeaderClassification {
    pub role: CandidateFileRole,
    pub base_repositories: BTreeSet<String>,
    pub quantization: Option<String>,
    pub declared_bytes: u64,
    pub embedded_mtp: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split: Option<SplitMetadata>,
}

impl HeaderClassification {
    /// This header's classification for a file of `size_bytes`. A file shorter than the tensor
    /// data its header declares, such as a shard set's skeleton whose directory describes weights
    /// stored in other files, holds no weights: it is auxiliary, never a version, drafter or
    /// projector.
    #[must_use]
    pub fn for_file(mut self, size_bytes: u64) -> Self {
        if size_bytes < self.declared_bytes {
            self.role = CandidateFileRole::Auxiliary;
        }
        self
    }
}

/// Classify one GGUF header held in memory.
pub fn classify_header(
    header: Vec<u8>,
    architectures: &RecognizedArchitectures,
) -> Result<HeaderClassification, InventoryError> {
    let (directory, inspection) = header_inspection(header)?;
    Ok(classify(&directory, &inspection, architectures))
}

/// Classify the GGUF header with this directory and inspection.
pub(crate) fn classify(
    directory: &Directory,
    inspection: &crate::gguf::GgufInspection,
    architectures: &RecognizedArchitectures,
) -> HeaderClassification {
    let architecture = directory
        .value("general.architecture")
        .and_then(Value::string);
    HeaderClassification {
        embedded_mtp: matches!(
            crate::gguf::GgufTensors::of(directory, architecture),
            crate::gguf::GgufTensors::Model { embedded_mtp: true }
        ),
        role: CandidateFileRole::of(directory, &inspection.tags, architectures),
        base_repositories: header_base_repositories(directory),
        quantization: inspection.quantization.clone(),
        declared_bytes: crate::gguf::declared_length(directory),
        split: SplitMetadata::of(directory),
    }
}

/// The header directory of a GGUF on disk (every shard's, for a split file's first shard).
pub fn local_directory(path: &Path) -> Result<Directory, InventoryError> {
    crate::gguf::known_tensors(magnitude_artifacts::gguf::inspect_header(path))
        .map_err(|error| InventoryError::Integrity(format!("{}: {error}", path.display())))
}

/// The lowercase hex sha256 of a GGUF's header bytes on disk, through the aligned tensor-data
/// offset: what assessments and drafter bytes are matched by.
pub fn local_header_digest(path: &Path) -> Result<String, InventoryError> {
    crate::gguf::file_header_digest(path)
        .map_err(|error| InventoryError::Integrity(format!("{}: {error}", path.display())))
}

/// The `local:` digest of a model on disk, from its shards first shard first (see
/// [`crate::gguf::local_model_digest`]).
pub fn local_model_digest(shards: &[PathBuf]) -> Result<String, InventoryError> {
    crate::gguf::local_model_digest_of(shards)
        .map_err(|error| InventoryError::Integrity(error.to_string()))
}

/// The Hugging Face repositories a GGUF names as its base models: `general.base_model.N.repo_url`,
/// or else the repository its organization and name spell (`Qwen` and `Qwen3.5 4B` give
/// `qwen/qwen3.5-4b`), lowercased for lineage comparison.
#[must_use]
pub fn header_base_repositories(directory: &Directory) -> BTreeSet<String> {
    base_model_repositories(&crate::gguf::base_models(directory))
}

/// The repositories `general.base_model.N.*` entries name, lowercased: each one's repository URL,
/// else its organization and name.
#[must_use]
pub fn base_model_repositories(base_models: &[crate::gguf::GgufBaseModel]) -> BTreeSet<String> {
    let field = |value: &Option<String>| {
        value
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(ToOwned::to_owned)
    };
    base_models
        .iter()
        .filter_map(|base| {
            field(&base.repo_url)
                .as_deref()
                .and_then(hugging_face_repository_from_url)
                .or_else(|| {
                    let organization = field(&base.organization)?;
                    let name = field(&base.name)?;
                    let repository = format!("{organization}/{}", name.replace(' ', "-"));
                    (!organization.contains(['/', ' ']) && !name.contains('/'))
                        .then(|| repository.to_lowercase())
                })
        })
        .collect()
}

/// `owner/repository` from a Hugging Face model URL, lowercased for lineage comparison.
#[must_use]
pub fn hugging_face_repository_from_url(url: &str) -> Option<String> {
    let url = url.trim();
    let url = url
        .strip_prefix("https://")
        .or_else(|| url.strip_prefix("http://"))
        .unwrap_or(url);
    let url = url.strip_prefix("www.").unwrap_or(url);
    let rest = url
        .strip_prefix("huggingface.co/")
        .or_else(|| url.strip_prefix("hf.co/"))?;
    let mut parts = rest.split(['/', '?', '#']).filter(|part| !part.is_empty());
    let owner = parts.next()?;
    let repository = parts.next()?;
    Some(format!("{owner}/{repository}").to_lowercase())
}

/// One GGUF of a candidate: its path relative to the candidate root and its size.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CandidateGguf {
    pub path: PathBuf,
    pub size_bytes: u64,
}

/// One complete GGUF: a standalone file, or every shard of a split file in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GgufGroup {
    pub files: Vec<CandidateGguf>,
}

impl GgufGroup {
    #[must_use]
    pub fn primary(&self) -> &CandidateGguf {
        &self.files[0]
    }

    #[must_use]
    pub fn size_bytes(&self) -> u64 {
        self.files
            .iter()
            .map(|file| file.size_bytes)
            .fold(0_u64, u64::saturating_add)
    }
}

/// A stem-matched split set (`<prefix>-NNNNN-of-MMMMM.gguf`) that is missing at least one shard
/// under that naming pattern.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IncompleteShardSet {
    pub parent: PathBuf,
    pub prefix: String,
    pub total: u32,
    pub present: BTreeMap<u32, CandidateGguf>,
}

impl IncompleteShardSet {
    /// A present shard whose header is cheap to inspect for `split.tensors.count` (prefers a later
    /// shard since shard 1 carries the tokenizer before `split.*`, falling back to the first
    /// present shard).
    #[must_use]
    pub fn probe_shard(&self) -> Option<&CandidateGguf> {
        self.present
            .iter()
            .find(|(index, _)| **index > 1)
            .or_else(|| self.present.iter().next())
            .map(|(_, file)| file)
    }
}

/// The stem-based partition of a repository or directory's `.gguf` files before header-based
/// completion of any incomplete split sets.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PartitionedGgufs {
    pub complete_splits: Vec<GgufGroup>,
    pub incomplete_splits: Vec<IncompleteShardSet>,
    pub unstemmed: Vec<CandidateGguf>,
}

/// Partition GGUFs by `<prefix>-NNNNN-of-MMMMM.gguf` stem: complete sets (`1..=total`), incomplete
/// sets missing one or more slots, and unstemmed files.
#[must_use]
pub fn partition_ggufs(files: &[CandidateGguf]) -> PartitionedGgufs {
    let mut unstemmed = Vec::new();
    let mut shard_sets = BTreeMap::<(PathBuf, String, u32), BTreeMap<u32, CandidateGguf>>::new();
    for file in files {
        match split_shard(&file.path) {
            Some((prefix, index, total)) => {
                let parent = file
                    .path
                    .parent()
                    .map(Path::to_path_buf)
                    .unwrap_or_default();
                shard_sets
                    .entry((parent, prefix, total))
                    .or_default()
                    .insert(index, file.clone());
            }
            None => unstemmed.push(file.clone()),
        }
    }
    let mut complete_splits = Vec::new();
    let mut incomplete_splits = Vec::new();
    for ((parent, prefix, total), present) in shard_sets {
        if (1..=total).all(|index| present.contains_key(&index)) {
            complete_splits.push(GgufGroup {
                files: present.into_values().collect(),
            });
        } else {
            incomplete_splits.push(IncompleteShardSet {
                parent,
                prefix,
                total,
                present,
            });
        }
    }
    PartitionedGgufs {
        complete_splits,
        incomplete_splits,
        unstemmed,
    }
}

/// Resolve complete GGUF groups using GGUF split header metadata (`split.no`, `split.count`,
/// `split.tensors.count`) as the single authority for missing/shared shards:
/// - Unstemmed files whose header declares `split.no > 0` are later shards, never standalone
///   models.
/// - For each incomplete stem-matched set, every missing slot `k` (`1..=total`) is matched against
///   the unique unstemmed later shard in the set's directory, else nearest ancestor directory,
///   else descendant directories, else sibling subtrees under its immediate parent directory
///   (depth 1 up, strictly authenticated by matching `split.tensors.count`), whose header declares
///   `split.no == k - 1`, `split.count == total`, and matching `split.tensors.count`.
/// - Incomplete or ambiguous sets are dropped rather than guessed.
#[must_use]
pub fn resolve_split_groups(
    partitioned: PartitionedGgufs,
    headers: &BTreeMap<PathBuf, Option<SplitMetadata>>,
) -> Vec<GgufGroup> {
    let mut groups = partitioned.complete_splits;
    let mut stray_later_shards = Vec::<(CandidateGguf, SplitMetadata)>::new();
    for file in partitioned.unstemmed {
        match headers.get(&file.path).copied().flatten() {
            Some(meta) if meta.index > 0 => stray_later_shards.push((file, meta)),
            _ => groups.push(GgufGroup { files: vec![file] }),
        }
    }
    for incomplete in partitioned.incomplete_splits {
        if let Ok(group) =
            complete_split_with_declared(&incomplete, &[], &stray_later_shards, headers)
        {
            groups.push(group);
        }
    }
    groups.sort_by(|left, right| left.primary().path.cmp(&right.primary().path));
    groups
}

/// Complete an incomplete split set using explicitly declared shared later shards (for example
/// an n-gram table when a repository publishes multiple precision variants of the same slot),
/// falling back to unique stray shards for any slot not covered by `declared`.
///
/// Every file in `declared` must carry valid split header metadata (`split.no > 0`, matching
/// `split.count` and `split.tensors.count`) and fill a distinct missing slot of `incomplete`.
pub fn complete_split_with_declared(
    incomplete: &IncompleteShardSet,
    declared: &[CandidateGguf],
    stray: &[(CandidateGguf, SplitMetadata)],
    headers: &BTreeMap<PathBuf, Option<SplitMetadata>>,
) -> Result<GgufGroup, String> {
    let expected_tensors = incomplete
        .present
        .values()
        .find_map(|file| headers.get(&file.path).copied().flatten()?.tensors_count);
    let mut declared_slots = BTreeMap::<u32, CandidateGguf>::new();
    for file in declared {
        let Some(meta) = headers.get(&file.path).copied().flatten() else {
            return Err(format!(
                "declared shared shard {} has no GGUF split metadata",
                file.path.display()
            ));
        };
        if meta.index == 0 {
            return Err(format!(
                "declared shared shard {} is a first shard (split.no == 0)",
                file.path.display()
            ));
        }
        let slot = meta.index + 1;
        if slot > incomplete.total
            || !matches_split_slot(&meta, slot, incomplete.total, expected_tensors)
        {
            return Err(format!(
                "declared shared shard {} does not match split metadata of {}-shard set",
                file.path.display(),
                incomplete.total
            ));
        }
        if incomplete.present.contains_key(&slot) {
            return Err(format!(
                "declared shared shard {} duplicates already-present shard slot {slot}",
                file.path.display()
            ));
        }
        if declared_slots.insert(slot, file.clone()).is_some() {
            return Err(format!(
                "multiple declared shared shards claim shard slot {slot}"
            ));
        }
    }
    let mut resolved = Vec::with_capacity(incomplete.total as usize);
    for slot in 1..=incomplete.total {
        if let Some(file) = incomplete.present.get(&slot) {
            resolved.push(file.clone());
        } else if let Some(file) = declared_slots.get(&slot) {
            resolved.push(file.clone());
        } else if let Some(file) = match_stray_shard(
            &incomplete.parent,
            slot,
            incomplete.total,
            expected_tensors,
            stray,
        ) {
            resolved.push(file.clone());
        } else {
            return Err(format!(
                "missing or ambiguous shard slot {slot} of {}",
                incomplete.total
            ));
        }
    }
    Ok(GgufGroup { files: resolved })
}

fn matches_split_slot(
    meta: &SplitMetadata,
    slot: u32,
    total: u32,
    expected_tensors: Option<u64>,
) -> bool {
    meta.index + 1 == slot
        && meta.count == total
        && match (expected_tensors, meta.tensors_count) {
            (Some(expected), Some(actual)) => expected == actual,
            _ => true,
        }
}

fn match_stray_shard<'a>(
    parent: &Path,
    slot: u32,
    total: u32,
    expected_tensors: Option<u64>,
    stray: &'a [(CandidateGguf, SplitMetadata)],
) -> Option<&'a CandidateGguf> {
    let mut scope: Option<&Path> = Some(parent);
    while let Some(dir) = scope {
        let candidates = stray
            .iter()
            .filter(|(file, meta)| {
                file.path.parent().unwrap_or_else(|| Path::new("")) == dir
                    && matches_split_slot(meta, slot, total, expected_tensors)
            })
            .map(|(file, _)| file)
            .collect::<Vec<_>>();
        if !candidates.is_empty() {
            return (candidates.len() == 1).then(|| candidates[0]);
        }
        scope = dir.parent();
    }
    let descendants = stray
        .iter()
        .filter(|(file, meta)| {
            file.path
                .parent()
                .is_some_and(|dir| dir != parent && dir.starts_with(parent))
                && matches_split_slot(meta, slot, total, expected_tensors)
        })
        .map(|(file, _)| file)
        .collect::<Vec<_>>();
    if !descendants.is_empty() {
        return (descendants.len() == 1).then(|| descendants[0]);
    }
    // Tier (4): sibling subtrees under immediate parent `parent.parent()` ONLY (depth 1 up),
    // strictly authenticated by matching `split.tensors.count` on both sides so unrelated models
    // in neighboring directories can never cross-match.
    let expected = expected_tensors?;
    let sibling_root = parent.parent()?;
    if sibling_root.is_absolute() && sibling_root.parent().is_none() {
        return None;
    }
    let siblings = stray
        .iter()
        .filter(|(file, meta)| {
            meta.tensors_count == Some(expected)
                && matches_split_slot(meta, slot, total, Some(expected))
                && file.path.parent().is_some_and(|dir| {
                    dir != parent
                        && dir != sibling_root
                        && !dir.starts_with(parent)
                        && dir.starts_with(sibling_root)
                })
        })
        .map(|(file, _)| file)
        .collect::<Vec<_>>();
    (siblings.len() == 1).then(|| siblings[0])
}

/// Resolve complete local GGUF groups from `files`, reading GGUF split headers on disk (resolving
/// relative candidate paths against `base`) so incomplete split sets complete from shared later
/// shards and unstemmed later shards (`split.no > 0`) are never listed as standalone models.
#[must_use]
pub fn resolve_local_split_groups(base: &Path, files: &[CandidateGguf]) -> Vec<GgufGroup> {
    let partitioned = partition_ggufs(files);
    if partitioned.incomplete_splits.is_empty() && partitioned.unstemmed.is_empty() {
        return resolve_split_groups(partitioned, &BTreeMap::new());
    }
    let mut split_headers = BTreeMap::new();
    for file in &partitioned.unstemmed {
        let split = local_directory(&base.join(&file.path))
            .ok()
            .and_then(|directory| SplitMetadata::of(&directory));
        split_headers.insert(file.path.clone(), split);
    }
    for incomplete in &partitioned.incomplete_splits {
        if let Some(probe) = incomplete.probe_shard() {
            let split = local_directory(&base.join(&probe.path))
                .ok()
                .and_then(|directory| SplitMetadata::of(&directory));
            split_headers.insert(probe.path.clone(), split);
        }
    }
    resolve_split_groups(partitioned, &split_headers)
}

/// Group GGUFs into complete files by filename stem alone (used only where headers have not been
/// read, such as approximate search counts). Incomplete shard sets are dropped.
#[must_use]
pub fn group_ggufs(files: &[CandidateGguf]) -> Vec<GgufGroup> {
    let partitioned = partition_ggufs(files);
    resolve_split_groups(
        PartitionedGgufs {
            complete_splits: partitioned.complete_splits,
            incomplete_splits: Vec::new(),
            unstemmed: partitioned.unstemmed,
        },
        &BTreeMap::new(),
    )
}

/// `(prefix, index, total)` of a split shard name.
#[must_use]
pub fn split_shard(path: &Path) -> Option<(String, u32, u32)> {
    let name = path.file_name()?.to_str()?;
    let stem = name
        .strip_suffix(".gguf")
        .or_else(|| name.strip_suffix(".GGUF"))?;
    let (left, total) = stem.rsplit_once("-of-")?;
    let (prefix, index) = left.rsplit_once('-')?;
    if index.len() != 5 || total.len() != 5 {
        return None;
    }
    let index = index.parse::<u32>().ok()?;
    let total = total.parse::<u32>().ok()?;
    (index >= 1 && index <= total && total <= 256).then(|| (prefix.to_owned(), index, total))
}

/// Every shard of the split set whose first shard is the repository path `path`, in order, beside
/// it; any other file alone.
#[must_use]
pub fn split_set(path: &str) -> Vec<String> {
    let Some((prefix, 1, total)) = split_shard(Path::new(path)) else {
        return vec![path.to_owned()];
    };
    let (folder, name) = path.rsplit_once('/').map_or(("", path), |(folder, name)| (folder, name));
    let extension = name.rsplit_once('.').map_or("gguf", |(_, extension)| extension);
    (1..=total)
        .map(|index| {
            let shard = format!("{prefix}-{index:05}-of-{total:05}.{extension}");
            if folder.is_empty() {
                shard
            } else {
                format!("{folder}/{shard}")
            }
        })
        .collect()
}

/// The bit width a quantization label names: 4 for `UD-Q4_K_XL`, `IQ4_XS` or `EQ4`, 16 for `BF16`.
fn label_bits(label: &str) -> Option<u32> {
    let label = label.to_ascii_uppercase();
    let label = label.strip_prefix("UD-").unwrap_or(&label);
    let digits = |rest: &str| rest.chars().take_while(char::is_ascii_digit).collect::<String>().parse().ok();
    ["IQ", "TQ", "EQ", "Q"]
        .iter()
        .find_map(|prefix| label.strip_prefix(prefix).and_then(digits))
        .or_else(|| ["BF", "FP", "F", "MXFP", "NVFP"].iter().find_map(|prefix| label.strip_prefix(prefix).and_then(digits)))
}

/// A version's presentation label: its header's quantization (what its weights mostly are), spelled
/// by the file or folder name when that names the same bit width the way its publisher lists it on
/// the Hub (`UD-Q4_K_XL`, `Q4_K_P` for a Q4_K header, `UD-Q2_K_XL` for a mostly IQ2_XS one); a name
/// of another width is ignored, since files are renamed freely. With nothing in the header, the
/// quantization the name spells, else its file stem. Labels never decide compatibility.
#[must_use]
pub fn version_label(path: &Path, header_quantization: Option<&str>) -> String {
    let stem = path
        .file_name()
        .and_then(|name| name.to_str())
        .map(|name| {
            let name = name
                .strip_suffix(".gguf")
                .or_else(|| name.strip_suffix(".GGUF"))
                .unwrap_or(name);
            match name.rsplit_once("-of-") {
                Some((left, _)) if split_shard(path).is_some() => left
                    .rsplit_once('-')
                    .map_or(left, |(prefix, _)| prefix)
                    .to_owned(),
                _ => name.to_owned(),
            }
        })
        .unwrap_or_default();
    let directory = path
        .parent()
        .and_then(|parent| parent.file_name())
        .and_then(|name| name.to_str())
        .unwrap_or_default();
    let named = quantization_label(&stem).or_else(|| quantization_label(directory));
    match (header_label(header_quantization), named) {
        (Some(header), Some(named)) if label_bits(&named).is_some() && label_bits(&named) == label_bits(&header) => named,
        (Some(header), _) => header,
        (None, Some(named)) => named,
        (None, None) => stem,
    }
}


fn header_label(header_quantization: Option<&str>) -> Option<String> {
    header_quantization
        .and_then(crate::gguf::quantization_label)
        .map(str::to_owned)
}

fn quantization_label(text: &str) -> Option<String> {
    let tokens = text.split(['-', '.']).collect::<Vec<_>>();
    tokens.iter().enumerate().rev().find_map(|(index, token)| {
        let upper = token.to_ascii_uppercase();
        let quantization = is_quantization_token(&upper);
        quantization.then(|| {
            match index
                .checked_sub(1)
                .and_then(|previous| tokens.get(previous))
            {
                Some(previous) if previous.eq_ignore_ascii_case("UD") => format!("UD-{upper}"),
                _ => upper,
            }
        })
    })
}

fn is_quantization_token(token: &str) -> bool {
    const FLOATS: &[&str] = &["F32", "F16", "BF16", "FP16", "FP32", "MXFP4", "NVFP4"];
    if FLOATS.contains(&token) || token.starts_with("MXFP4_") || token.starts_with("NVFP4_") {
        return true;
    }
    let rest = token
        .strip_prefix("IQ")
        .or_else(|| token.strip_prefix("TQ"))
        .or_else(|| token.strip_prefix("EQ"))
        .or_else(|| token.strip_prefix('Q'));
    let Some(rest) = rest else {
        return false;
    };
    // One digit of bits: `Q4_0`, `IQ2_XXS`, `EQ4`; `q40` is no quantization name.
    let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
    digits == 1
        && rest[digits..]
            .split('_')
            .all(|part| part.bytes().all(|byte| byte.is_ascii_alphanumeric()))
        && (rest.len() == digits || rest.as_bytes()[digits] == b'_')
}

/// Whether `name` is a standalone quantization directory name (such as `EQ4`, `Q4_K_M`,
/// `UD-IQ3_XXS`, `BF16`, or `MXFP4_MOE`) used by Hugging Face GGUF repositories to organize
/// per-quantization shards below a shared repository root.
#[must_use]
pub fn is_quantization_dir_name(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    let token = upper.strip_prefix("UD-").unwrap_or(&upper);
    is_quantization_token(token)
}

/// When a local model's primary file lives in a quantization subdirectory (such as `EQ4/` or
/// `UD-IQ3_XXS/`) or its split shards already span its immediate parent directory (such as
/// `EQ4/shard1` + `ngram/shard2`), returns that immediate parent directory (`parent.parent()`),
/// never climbing higher or returning a filesystem root.
#[must_use]
pub fn folder_model_repo_root<'a>(primary: &'a Path, shards: &[PathBuf]) -> Option<&'a Path> {
    let parent = primary.parent()?;
    let repo_dir = parent.parent()?;
    if repo_dir.is_absolute() && repo_dir.parent().is_none() {
        return None;
    }
    let in_quant_dir = parent
        .file_name()
        .and_then(|name| name.to_str())
        .is_some_and(is_quantization_dir_name);
    let spans_repo_dir = shards
        .iter()
        .any(|shard| shard.parent() != Some(parent) && shard.starts_with(repo_dir));
    (in_quant_dir || spans_repo_dir).then_some(repo_dir)
}

/// A display name from a repository or folder name: separators become spaces and a trailing
/// `GGUF` is dropped, with the `i1` before it that marks a repository of imatrix quants
/// (`mradermacher/Qwen3.5-4B-i1-GGUF` is `Qwen3.5 4B`).
#[must_use]
pub fn display_name(name: &str) -> String {
    let name = name.rsplit('/').next().unwrap_or(name);
    let trimmed = ["-GGUF", "-gguf", "_GGUF", "_gguf", "-Gguf"]
        .iter()
        .find_map(|suffix| name.strip_suffix(suffix))
        .map_or(name, |trimmed| trimmed.strip_suffix("-i1").unwrap_or(trimmed));
    trimmed.replace(['-', '_'], " ")
}

/// How a model on this computer is named: its display name and the quantization label of the
/// variant, the one its file names (`Q4_K_M`, `UD-Q4_K_XL`) or else its header's. The name is the repository's when
/// the file has a Hub identity (`Qwen3.5 4B` for `lmstudio-community/Qwen3.5-4B-GGUF`), else the
/// GGUF's `general.name`, else the file name, else the one base model the header declares, the
/// first that identifies anything (`identifies`), each without its quantization and with
/// separators as spaces. Names are presentation only.
#[must_use]
pub fn model_presentation(
    primary: &Path,
    repository: Option<&str>,
    header_name: Option<&str>,
    header_base_models: &[crate::gguf::GgufBaseModel],
    header_quantization: Option<&str>,
) -> (String, Option<String>) {
    let stem = primary
        .file_name()
        .and_then(|name| name.to_str())
        .map(|name| {
            name.strip_suffix(".gguf")
                .or_else(|| name.strip_suffix(".GGUF"))
                .unwrap_or(name)
        })
        .unwrap_or_default();
    // Header first, as for a candidate version (`version_label`): files are renamed freely.
    let label = match header_quantization {
        Some(quantization) if header_label(Some(quantization)).is_some() => {
            Some(version_label(primary, Some(quantization)))
        }
        _ => quantization_label(stem),
    };
    let without_label = |text: &str| {
        let cleaned = match quantization_label(text) {
            Some(label) => {
                let lower = text.to_ascii_lowercase();
                match lower.rfind(&label.to_ascii_lowercase()) {
                    Some(index) => text[..index].to_owned(),
                    None => text.to_owned(),
                }
            }
            None => text.to_owned(),
        };
        display_name(cleaned.trim_end_matches(['-', '_', '.', ' ']))
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    };
    // A merge declares several bases, and none of them alone names it.
    let base_model = match header_base_models {
        [base] => base.name.as_deref(),
        _ => None,
    };
    let name = repository
        .map(display_name)
        .filter(|name| !name.trim().is_empty())
        .unwrap_or_else(|| {
            [header_name, Some(stem), base_model]
                .into_iter()
                .flatten()
                .map(without_label)
                .find(|name| identifies(name))
                .unwrap_or_else(|| without_label(stem))
        });
    let name = if name.trim().is_empty() {
        stem.to_owned()
    } else {
        name
    };
    (name, label)
}

/// Whether a name tells a model apart, judged by its form alone and never against a list of names:
/// it has at least three letters or digits, which a converter's placeholder (`Hf`, from a source
/// directory named `hf`) lacks, and is not only a digest (a source commit, a content address).
fn identifies(name: &str) -> bool {
    name.chars().filter(|c| c.is_alphanumeric()).count() >= 3 && !is_digest(name)
}

/// Whether a name is only a hexadecimal digest: a commit hash (`2639448d…`), or a content digest
/// after its algorithm's name (`sha256 4cd5…` for an Ollama blob, once separators are spaces).
fn is_digest(name: &str) -> bool {
    let is_hex = |text: &str, lengths: std::ops::RangeInclusive<usize>| {
        lengths.contains(&text.len())
            && text.bytes().all(|byte| byte.is_ascii_hexdigit())
            && text.bytes().any(|byte| byte.is_ascii_digit())
    };
    let name = name.trim();
    is_hex(name, 7..=64)
        || name
            .split_once([' ', '-', ':'])
            .is_some_and(|(algorithm, digest)| {
                algorithm.bytes().all(|byte| byte.is_ascii_alphanumeric())
                    && is_hex(digest, 32..=128)
            })
}

/// Whether a version's quantization (the GGUF's `general.file_type` name) is in the Q4_K class,
/// which the repository step recommends among fitting versions.
#[must_use]
pub fn is_q4_k_class(quantization: &str) -> bool {
    quantization.to_ascii_uppercase().starts_with("Q4_K")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gguf(path: &str, size_bytes: u64) -> CandidateGguf {
        CandidateGguf {
            path: PathBuf::from(path),
            size_bytes,
        }
    }

    #[test]
    fn shards_group_in_order_and_incomplete_sets_drop() {
        let groups = group_ggufs(&[
            gguf("Q8_0/model-Q8_0-00002-of-00002.gguf", 2),
            gguf("Q8_0/model-Q8_0-00001-of-00002.gguf", 1),
            gguf("model-Q4_K_M.gguf", 4),
            gguf("broken-00001-of-00003.gguf", 1),
            gguf("broken-00003-of-00003.gguf", 1),
        ]);
        assert_eq!(groups.len(), 2);
        assert_eq!(
            groups[0]
                .files
                .iter()
                .map(|file| file.path.to_str().unwrap())
                .collect::<Vec<_>>(),
            [
                "Q8_0/model-Q8_0-00001-of-00002.gguf",
                "Q8_0/model-Q8_0-00002-of-00002.gguf"
            ]
        );
        assert_eq!(groups[0].size_bytes(), 3);
        assert_eq!(groups[1].primary().path, Path::new("model-Q4_K_M.gguf"));
    }

    #[test]
    fn labels_follow_writer_conventions_and_fall_back_to_the_stem() {
        for (path, label) in [
            (
                "Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf",
                "Q4_K_P",
            ),
            ("model-IQ2_M.gguf", "IQ2_M"),
            ("Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf", "UD-Q4_K_XL"),
            ("Q8_0/model-Q8_0-00001-of-00002.gguf", "Q8_0"),
            ("BF16/model-00001-of-00002.gguf", "BF16"),
            ("huihui-model.Q4_K.gguf", "Q4_K"),
            ("model-bf16.gguf", "BF16"),
            ("weights.gguf", "weights"),
        ] {
            assert_eq!(version_label(Path::new(path), None), label, "{path}");
        }
        assert_eq!(
            version_label(Path::new("new-q40.gguf"), Some("Q4_0")),
            "Q4_0",
            "a name that isn't a quantization label gives way to the header's"
        );
        assert_eq!(
            version_label(Path::new("weights.gguf"), Some("Q4_K - Medium")),
            "Q4_K_M"
        );
        assert_eq!(
            version_label(Path::new("model-UD-Q4_K_XL.gguf"), Some("Q4_K - Medium")),
            "UD-Q4_K_XL"
        );
        assert_eq!(
            version_label(Path::new("Model-Q4_K_P.gguf"), Some("Q4_K - Medium")),
            "Q4_K_P"
        );
        assert_eq!(
            version_label(Path::new("Model-UD-Q2_K_XL.gguf"), Some("IQ2_XS - 2.3125 bpw")),
            "UD-Q2_K_XL",
            "a mixed quantization keeps its publisher's name of the same bit width as its weights"
        );
        assert_eq!(
            version_label(Path::new("renamed-q8.gguf"), Some("Q4_K - Medium")),
            "Q4_K_M",
            "a renamed file is labelled by its header, not its name"
        );
        assert_eq!(
            version_label(Path::new("Q8_0/renamed.gguf"), Some("IQ4_XS - 4.25 bpw")),
            "IQ4_XS",
            "a folder name that contradicts the header gives way to it"
        );
        assert_eq!(
            version_label(Path::new("my-model-final.gguf"), Some("Q6_K")),
            "Q6_K",
            "a name with no quantization takes the header's, never the whole name"
        );
        assert_eq!(
            version_label(Path::new("qwen35-9b-instruct-mxfp4.gguf"), Some("MXFP4")),
            "MXFP4",
            "weights an undeclared file type names label it as the header's do"
        );
        assert_eq!(
            model_presentation(
                Path::new("qwen35-9b-instruct-mxfp4.gguf"),
                Some("FreedomAISVR/Qwen3.5-9B-Instruct-MXFP4-GGUF"),
                None,
                &[],
                Some("MXFP4"),
            )
            .1,
            model_presentation(
                Path::new("qwen35-9b-instruct-mxfp4.gguf"),
                Some("FreedomAISVR/Qwen3.5-9B-Instruct-MXFP4-GGUF"),
                None,
                &[],
                None,
            )
            .1,
            "an installed model is labelled as its file arriving is"
        );
    }

    #[test]
    fn repository_urls_and_display_names_normalize() {
        assert_eq!(
            hugging_face_repository_from_url("https://huggingface.co/Qwen/Qwen3.6-35B-A3B"),
            Some("qwen/qwen3.6-35b-a3b".to_owned())
        );
        assert_eq!(
            hugging_face_repository_from_url("https://example.com/a/b"),
            None
        );
        assert_eq!(
            display_name("HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-GGUF"),
            "Qwen3.6 35B A3B Uncensored HauhauCS Aggressive"
        );
        assert_eq!(display_name("mradermacher/Qwen3.5-4B-Heretic-i1-GGUF"), "Qwen3.5 4B Heretic");
        assert_eq!(display_name("someone/Model-i1"), "Model i1");
    }

    #[test]
    fn a_qwen4exp_full_target_declaring_prediction_layers_stays_a_target_and_its_head_file_is_a_drafter()
     {
        use crate::test_gguf::{Meta, gguf_bytes};
        let architectures = RecognizedArchitectures::new(["qwen4exp"], ["dflash", "qwen4exp"]);
        let full = [
            ("general.architecture", Meta::Str("qwen4exp")),
            ("qwen4exp.block_count", Meta::U32(3)),
            ("qwen4exp.nextn_predict_layers", Meta::U32(1)),
        ];
        let full_tensors = [
            "token_embd.weight",
            "output.weight",
            "output_norm.weight",
            "blk.0.attn_q.weight",
            "blk.1.attn_q.weight",
            "blk.2.attn_q.weight",
            "blk.2.nextn.eh_proj.weight",
            "blk.2.nextn.enorm.weight",
        ];
        assert_eq!(
            classify_header(gguf_bytes(&full, &full_tensors), &architectures)
                .unwrap()
                .role,
            CandidateFileRole::Target {
                architecture: Some("qwen4exp".to_owned())
            }
        );
        let head = [
            ("general.architecture", Meta::Str("qwen4exp")),
            ("qwen4exp.block_count", Meta::U32(3)),
            ("qwen4exp.nextn_predict_layers", Meta::U32(1)),
            ("qwen4exp.nextn_shared_target_tensors", Meta::Bool(true)),
        ];
        let head_tensors = [
            "blk.2.attn_q.weight",
            "blk.2.ffn_up_exps.weight",
            "blk.2.nextn.eh_proj.weight",
            "blk.2.nextn.enorm.weight",
            "blk.2.nextn.hnorm.weight",
        ];
        assert_eq!(
            classify_header(gguf_bytes(&head, &head_tensors), &architectures)
                .unwrap()
                .role,
            CandidateFileRole::Drafter {
                architecture: "qwen4exp".to_owned()
            }
        );
    }

    /// A withheld family's architecture is recognized but not served, and the withheld set is part
    /// of the key that cached classifications follow.
    #[test]
    fn a_withheld_architecture_is_recognized_but_not_served() {
        let recognized = RecognizedArchitectures::new(["llama", "deepseek41"], ["dflash"]);
        let withheld = recognized.clone().withholding([("deepseek41", "withheld for a defect")]);
        assert!(recognized.serves("deepseek41") && recognized.admits_repository(Some("deepseek41")));
        assert!(!withheld.serves("deepseek41") && !withheld.admits_repository(Some("deepseek41")));
        assert!(withheld.serves("llama") && withheld.admits_repository(Some("llama")));
        assert_ne!(recognized.key(), withheld.key());
    }

    #[test]
    fn repository_prefilter_keeps_projector_and_unknown_architectures() {
        let architectures = RecognizedArchitectures::new(["qwen35moe"], ["dflash"]);
        assert!(architectures.admits_repository(Some("qwen35moe")));
        assert!(architectures.admits_repository(Some("clip")));
        assert!(architectures.admits_repository(None));
        assert!(!architectures.admits_repository(Some("deepseek4")));
        assert!(!architectures.admits_repository(Some("dflash")));
    }

    #[test]
    fn an_importance_matrix_is_auxiliary_not_a_version() {
        use magnitude_artifacts::gguf::{ByteOrder, Metadata, Scalar};
        let directory = |entries: &[(&str, &str)]| Directory {
            version: 3,
            byte_order: ByteOrder::Little,
            alignment: 32,
            data_offset: 0,
            metadata: entries
                .iter()
                .map(|(name, value)| Metadata {
                    name: (*name).to_owned(),
                    value: Value::Scalar(Scalar::String((*value).to_owned())),
                })
                .collect(),
            tensors: Vec::new(),
        };
        let architectures = RecognizedArchitectures::new(["qwen35"], ["dflash"]);
        assert_eq!(
            CandidateFileRole::of(
                &directory(&[("general.type", "imatrix")]),
                &[],
                &architectures
            ),
            CandidateFileRole::Auxiliary
        );
        let model = crate::test_gguf::gguf_bytes(
            &[
                ("general.type", crate::test_gguf::Meta::Str("model")),
                (
                    "general.architecture",
                    crate::test_gguf::Meta::Str("qwen35"),
                ),
            ],
            &["token_embd.weight"],
        );
        assert_eq!(
            classify_header(model, &architectures).unwrap().role,
            CandidateFileRole::Target {
                architecture: Some("qwen35".to_owned())
            }
        );
    }

    /// bartowski's Nemotron-H `mtp-*.gguf` keeps the model's architecture and metadata (its
    /// `nextn_predict_layers` too) but only the trailing prediction block (`blk.52`, a full layer
    /// beside its `nextn.*` combine and head norm), the embedding and the head. The full model
    /// declares the same metadata and holds every block.
    #[test]
    fn a_nemotron_h_mtp_file_is_a_drafter_and_its_model_a_target() {
        use crate::test_gguf::{Meta, gguf_bytes};
        let architectures = RecognizedArchitectures::new(["nemotron_h_moe"], ["dflash"]);
        let metadata = [
            ("general.architecture", Meta::Str("nemotron_h_moe")),
            ("general.type", Meta::Str("model")),
            ("nemotron_h_moe.block_count", Meta::U32(53)),
            ("nemotron_h_moe.nextn_predict_layers", Meta::U32(1)),
        ];
        let head_block = [
            "blk.52.attn_k.weight",
            "blk.52.attn_norm.weight",
            "blk.52.attn_output.weight",
            "blk.52.attn_q.weight",
            "blk.52.attn_v.weight",
            "blk.52.exp_probs_b.bias",
            "blk.52.ffn_down_exps.weight",
            "blk.52.ffn_down_shexp.weight",
            "blk.52.ffn_gate_inp.weight",
            "blk.52.ffn_up_exps.weight",
            "blk.52.ffn_up_shexp.weight",
            "blk.52.nextn.eh_proj.weight",
            "blk.52.nextn.enorm.weight",
            "blk.52.nextn.hnorm.weight",
            "blk.52.nextn.shared_head_norm.weight",
            "blk.52.post_attention_norm.weight",
        ];
        let mtp = ["output.weight", "output_norm.weight", "token_embd.weight"]
            .into_iter()
            .chain(head_block)
            .collect::<Vec<_>>();
        assert_eq!(
            classify_header(gguf_bytes(&metadata, &mtp), &architectures)
                .unwrap()
                .role,
            CandidateFileRole::Drafter {
                architecture: "nemotron_h_moe".to_owned()
            }
        );
        let model = [
            "output.weight",
            "output_norm.weight",
            "token_embd.weight",
            "blk.0.ssm_in.weight",
            "blk.1.ffn_up_exps.weight",
            "blk.5.attn_q.weight",
        ]
        .into_iter()
        .chain(head_block)
        .collect::<Vec<_>>();
        assert_eq!(
            classify_header(gguf_bytes(&metadata, &model), &architectures)
                .unwrap()
                .role,
            CandidateFileRole::Target {
                architecture: Some("nemotron_h_moe".to_owned())
            }
        );
    }

    /// Arki05's `skeleton.gguf` (the real header) is a whole Qwen3.5 4B header: 426 tensors whose
    /// directory declares 8.41 GB of data after its 3 MB header, in a file of 10,968,000 bytes. It
    /// holds none of the weights it describes, so at its real size it is auxiliary, never a
    /// version; the same header on a file holding its data is a target.
    #[test]
    fn a_file_shorter_than_its_declared_tensor_data_holds_no_weights() {
        let architectures = RecognizedArchitectures::new(["qwen35"], ["dflash"]);
        let classification = classify_header(
            crate::test_gguf::fixture_header("skeleton"),
            &architectures,
        )
        .unwrap();
        assert_eq!(classification.declared_bytes, 3_017_952 + 8_413_425_664);
        let target = CandidateFileRole::Target {
            architecture: Some("qwen35".to_owned()),
        };
        assert_eq!(classification.role, target);
        assert_eq!(
            classification.clone().for_file(10_968_000).role,
            CandidateFileRole::Auxiliary
        );
        assert_eq!(
            classification.for_file(3_017_952 + 8_413_425_664).role,
            target
        );
    }

    #[test]
    fn a_file_without_tensors_holds_no_weights_unless_it_is_a_splits_first_shard() {
        use crate::test_gguf::{Meta, gguf_bytes};
        let architectures = RecognizedArchitectures::new(["qwen35"], ["dflash"]);
        let classify = |metadata: &[(&str, Meta<'_>)]| {
            classify_header(gguf_bytes(metadata, &[]), &architectures)
                .unwrap()
                .role
        };
        assert_eq!(
            classify(&[("general.architecture", Meta::Str("qwen35"))]),
            CandidateFileRole::Auxiliary
        );
        assert_eq!(
            classify(&[
                ("general.architecture", Meta::Str("qwen35")),
                ("split.count", Meta::U32(3)),
            ]),
            CandidateFileRole::Target {
                architecture: Some("qwen35".to_owned())
            }
        );
    }

    /// HauhauCS's FastMTP file (the real header) declares the target's `qwen35` architecture,
    /// metadata and `general.file_type`, but holds only the trailing prediction block, a
    /// reduced-vocabulary output and an I32 `d2t` map. Its sibling holds every block.
    #[test]
    fn a_fastmtp_head_file_is_a_drafter_and_its_sibling_a_target() {
        let architectures = RecognizedArchitectures::new(
            ["qwen35", "qwen4exp"],
            ["dflash", "gemma4-assistant", "qwen4exp"],
        );
        let classify = |name: &str| {
            classify_header(crate::test_gguf::fixture_header(name), &architectures).unwrap()
        };
        assert_eq!(
            classify("Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-FastMTP-32K").role,
            CandidateFileRole::Drafter {
                architecture: "qwen35".to_owned()
            }
        );
        assert_eq!(
            classify("Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-IQ3_XS").role,
            CandidateFileRole::Target {
                architecture: Some("qwen35".to_owned())
            }
        );
    }

    /// FadedRedStar's Qwen3.5 9B MTP draft files (the real headers) declare `qwen35` with 33
    /// blocks and one prediction layer, but hold only the token embedding, output norm and output
    /// head: no block at all. They are head files whose blocks are missing, so they are drafters
    /// the engine judges, never models. Their sibling holds the 32 model blocks.
    #[test]
    fn a_head_file_without_its_prediction_blocks_is_a_drafter() {
        let architectures = RecognizedArchitectures::new(
            ["qwen35", "qwen4exp"],
            ["dflash", "gemma4-assistant", "qwen4exp"],
        );
        let classify = |name: &str| {
            classify_header(crate::test_gguf::fixture_header(name), &architectures).unwrap()
        };
        for head in ["mtp-Qwen3.5-9B-heretic-Q8_0", "mtp-Qwen3.5-9B-heretic-BF16"] {
            assert_eq!(
                classify(head).role,
                CandidateFileRole::Drafter {
                    architecture: "qwen35".to_owned()
                },
                "{head}"
            );
        }
        assert_eq!(
            classify("Qwen3.5-9B-heretic-Q4_K_M").role,
            CandidateFileRole::Target {
                architecture: Some("qwen35".to_owned())
            }
        );
        assert_eq!(
            classify("Qwen3.5-4B-Q3_K_M").role,
            CandidateFileRole::Target {
                architecture: Some("qwen35".to_owned())
            },
            "a model with built-in prediction blocks holds every block"
        );
    }

    /// The Arch round 3b files (the real headers): the catalog's UD-Q6_K_XL and the Q6_K beside
    /// it declare `nextn_predict_layers` 1 of 33 blocks, and their MTP block is the last of the
    /// 33 they hold. Each is a full model with built-in heads, never a head file.
    #[test]
    fn a_full_model_declaring_prediction_layers_is_a_target_with_built_in_heads() {
        let architectures = RecognizedArchitectures::new(
            ["qwen35", "qwen4exp"],
            ["dflash", "gemma4-assistant", "qwen4exp"],
        );
        for name in ["Qwen3.5-4B-UD-Q6_K_XL", "Qwen3.5-4B-Q6_K"] {
            let header = crate::test_gguf::fixture_header(name);
            assert_eq!(
                classify_header(header.clone(), &architectures)
                    .unwrap()
                    .role,
                CandidateFileRole::Target {
                    architecture: Some("qwen35".to_owned())
                },
                "{name}"
            );
            let directory = tempfile::tempdir().unwrap();
            let file = directory.path().join(format!("{name}.gguf"));
            std::fs::write(&file, &header).unwrap();
            let inspection = crate::gguf::inspect(&file).unwrap();
            assert_eq!(inspection.nextn_predict_layers, Some(1), "{name}");
            assert_eq!(
                inspection.role(&architectures),
                crate::gguf::GgufRole::Model { embedded_mtp: true },
                "{name}"
            );
        }
    }

    #[test]
    fn base_repositories_come_from_repo_urls_or_else_organization_and_name() {
        use magnitude_artifacts::gguf::{ByteOrder, Metadata, Scalar};
        let metadata = |name: &str, value: Scalar| Metadata {
            name: name.to_owned(),
            value: Value::Scalar(value),
        };
        let directory = Directory {
            version: 3,
            byte_order: ByteOrder::Little,
            alignment: 32,
            data_offset: 0,
            metadata: vec![
                metadata("general.base_model.count", Scalar::Unsigned(2)),
                metadata(
                    "general.base_model.0.repo_url",
                    Scalar::String("https://huggingface.co/Qwen/Qwen3.6-35B-A3B".to_owned()),
                ),
                metadata(
                    "general.base_model.1.organization",
                    Scalar::String("Qwen".to_owned()),
                ),
                metadata(
                    "general.base_model.1.name",
                    Scalar::String("Qwen3.5 4B".to_owned()),
                ),
            ],
            tensors: Vec::new(),
        };
        assert_eq!(
            header_base_repositories(&directory),
            BTreeSet::from([
                "qwen/qwen3.6-35b-a3b".to_owned(),
                "qwen/qwen3.5-4b".to_owned()
            ])
        );
    }

    #[test]
    fn models_are_named_by_repository_then_header_then_file_without_their_quantization() {
        assert_eq!(
            model_presentation(
                Path::new("MiniCPM5-1B-Q3_K_M.gguf"),
                Some("NANI-Nithin/MiniCPM5-1B-GGUF"),
                Some("MiniCPM5-1B"),
                &[],
                Some("Q3_K - Medium")
            ),
            ("MiniCPM5 1B".to_owned(), Some("Q3_K_M".to_owned()))
        );
        assert_eq!(
            model_presentation(
                Path::new("blobs/sha256-abc"),
                None,
                Some("Qwen3.5-4B-Q4_K_M"),
                &[],
                None
            ),
            ("Qwen3.5 4B".to_owned(), None)
        );
        assert_eq!(
            model_presentation(
                Path::new("blobs/sha256-abc"),
                None,
                Some("Qwen3.5-4B-Q4_K_M"),
                &[],
                Some("Q4_K - Medium")
            ),
            ("Qwen3.5 4B".to_owned(), Some("Q4_K_M".to_owned()))
        );
        assert_eq!(
            model_presentation(
                Path::new("models/new-q40.gguf"),
                None,
                None,
                &[],
                Some("Q4_0")
            ),
            ("new q40".to_owned(), Some("Q4_0".to_owned()))
        );
        assert_eq!(
            model_presentation(
                Path::new("models/MiniCPM5-1B-q4_k_s.gguf"),
                None,
                None,
                &[],
                None
            ),
            ("MiniCPM5 1B".to_owned(), Some("Q4_K_S".to_owned()))
        );
        assert_eq!(
            model_presentation(
                Path::new("Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"),
                None,
                None,
                &[],
                None
            ),
            ("Qwen3.6 35B A3B".to_owned(), Some("UD-Q4_K_XL".to_owned()))
        );
    }

    /// QA (linux-arch and mac-m1, round 3c): a found Q4_K_M or Q5_K_M file renamed
    /// `renamed-q8.gguf` was labelled "Q8" from its name, while inspecting it said its header's
    /// type. A found model's label is its header's, as a candidate version's is; a name keeps its
    /// writer's spelling only of that same weight type.
    #[test]
    fn a_found_models_label_comes_from_its_header_before_its_file_name() {
        assert_eq!(
            model_presentation(
                Path::new("models/R/renamed-q8.gguf"),
                None,
                Some("Qwen3.5-0.8B"),
                &[],
                Some("Q4_K - Medium")
            ),
            ("Qwen3.5 0.8B".to_owned(), Some("Q4_K_M".to_owned()))
        );
        assert_eq!(
            model_presentation(
                Path::new("renamed-q8.gguf"),
                None,
                Some("4cd563d5"),
                &[],
                Some("Q5_K - Medium")
            )
            .1,
            Some("Q5_K_M".to_owned())
        );
        assert_eq!(
            model_presentation(
                Path::new("Qwen3.5-4B-UD-Q4_K_XL.gguf"),
                Some("unsloth/Qwen3.5-4B-GGUF"),
                None,
                &[],
                Some("Q4_K - Medium")
            )
            .1,
            Some("UD-Q4_K_XL".to_owned()),
            "a name spelling the header's type more precisely keeps it"
        );
        assert_eq!(
            model_presentation(Path::new("renamed-q8.gguf"), None, None, &[], None).1,
            Some("Q8".to_owned()),
            "without a header type, the name's"
        );
    }

    #[test]
    fn elastic_filenames_extract_version_labels_bit_widths_and_strip_from_display_names() {
        for (label, bits) in [
            ("EQ1", 1),
            ("EQ2", 2),
            ("EQ3", 3),
            ("EQ4", 4),
            ("EQ6", 6),
            ("EQ8", 8),
            ("UD-EQ4", 4),
            ("EQ2_RHT256", 2),
        ] {
            assert_eq!(label_bits(label), Some(bits), "{label}");
        }
        assert!(is_quantization_token("EQ4"));
        assert!(is_quantization_token("EQ2_RHT256"));
        assert!(!is_quantization_token("EQ40"));
        assert!(!is_quantization_token("RHT256"));
        assert!(!is_quantization_token("REQ4"));

        assert_eq!(
            version_label(Path::new("Qwen3-8B-EQ4.gguf"), Some("EQ4")),
            "EQ4"
        );
        assert_eq!(
            version_label(Path::new("Qwen3-8B-EQ4.gguf"), None),
            "EQ4"
        );
        assert_eq!(
            version_label(Path::new("Model-EQ2_RHT256.gguf"), Some("EQ2")),
            "EQ2_RHT256"
        );
        assert_eq!(
            version_label(Path::new("Qwen4-35B-A3B-EQ6.gguf"), Some("EQ6")),
            "EQ6"
        );
        assert_eq!(
            version_label(Path::new("Qwen4-35B-A3B-UD-EQ4.gguf"), Some("EQ4")),
            "UD-EQ4"
        );
        assert_eq!(
            version_label(Path::new("renamed-EQ4.gguf"), Some("EQ8")),
            "EQ8",
            "mismatched filename bit width yields to header quantization"
        );

        assert_eq!(
            model_presentation(Path::new("Qwen3-8B-EQ4.gguf"), None, None, &[], Some("EQ4")),
            ("Qwen3 8B".to_owned(), Some("EQ4".to_owned()))
        );
        assert_eq!(
            model_presentation(Path::new("Model-EQ2_RHT256.gguf"), None, None, &[], Some("EQ2")),
            ("Model".to_owned(), Some("EQ2_RHT256".to_owned()))
        );
        assert_eq!(
            model_presentation(Path::new("Qwen4-35B-A3B-EQ6.gguf"), None, None, &[], Some("EQ6")),
            ("Qwen4 35B A3B".to_owned(), Some("EQ6".to_owned()))
        );
        assert_eq!(
            model_presentation(Path::new("Qwen4-35B-A3B-UD-EQ4.gguf"), None, None, &[], Some("EQ4")),
            ("Qwen4 35B A3B".to_owned(), Some("UD-EQ4".to_owned()))
        );
    }

    /// QA (windows, round 4): `LFM2.5-230M-Q8_0.gguf` from LiquidAI/LFM2.5-230M-GGUF names a
    /// source commit as its `general.name`, and was shown as that hash. A digest is no name, so the
    /// file names the model.
    #[test]
    fn a_digest_header_name_gives_way_to_the_file_name() {
        assert_eq!(
            model_presentation(
                Path::new("models/LFM2.5-230M-Q8_0.gguf"),
                None,
                Some("2639448dbae4a4cc657be3a5a8fcce8e531ee6c4"),
                &[],
                Some("Q8_0")
            ),
            ("LFM2.5 230M".to_owned(), Some("Q8_0".to_owned()))
        );
        assert_eq!(
            model_presentation(Path::new("weights.gguf"), None, Some("4cd563d"), &[], None).0,
            "weights"
        );
        assert_eq!(
            model_presentation(
                Path::new("weights.gguf"),
                None,
                Some("Qwen3-8B-abcdef"),
                &[],
                None
            )
            .0,
            "Qwen3 8B abcdef"
        );
    }

    /// QA (linux-cpu-10): Google's `gemma-4-E4B_q4_0-it.gguf` names its converter's source folder
    /// as its `general.name` (`Hf`), and was shown as "Hf". A placeholder identifies nothing, so the
    /// file names the model, and the header's one base model when the file name is no better.
    #[test]
    fn a_placeholder_header_name_gives_way_to_the_file_then_the_base_model() {
        let gemma = [crate::gguf::GgufBaseModel {
            name: Some("Gemma 4 E4B It".to_owned()),
            organization: Some("Google".to_owned()),
            repo_url: None,
        }];
        assert_eq!(
            model_presentation(
                Path::new("models/gemma-4-E4B_q4_0-it.gguf"),
                None,
                Some("Hf"),
                &gemma,
                Some("Q4_0")
            ),
            ("gemma 4 E4B q4 0 it".to_owned(), Some("Q4_0".to_owned()))
        );
        assert_eq!(
            model_presentation(
                Path::new(
                    "blobs/sha256-4cd563d5f1e2a3b4c5d6e7f8091a2b3c4d5e6f708192a3b4c5d6e7f8091a2b3c"
                ),
                None,
                Some("Hf"),
                &gemma,
                None
            )
            .0,
            "Gemma 4 E4B It"
        );
        assert_eq!(
            model_presentation(Path::new("m.gguf"), None, Some("2639448d"), &gemma, None).0,
            "Gemma 4 E4B It"
        );
        let merge = [gemma[0].clone(), gemma[0].clone()];
        assert_eq!(
            model_presentation(Path::new("m.gguf"), None, Some("Hf"), &merge, None).0,
            "m",
            "a merge's bases do not name it, and nothing better than the file name is left"
        );
        for name in [
            "Phi 4",
            "Qwen3.5 4B",
            "Gemma 4 E2B It",
            "Yi 6B",
            "deadbeefcafe",
            "LFM2.5 230M",
        ] {
            assert_eq!(
                model_presentation(Path::new("other.gguf"), None, Some(name), &gemma, None).0,
                name,
                "a real name, however short, names the model"
            );
        }
        for name in [
            "Hf",
            "",
            "4cd563d",
            "sha256 4cd563d5f1e2a3b4c5d6e7f8091a2b3c4d5e",
        ] {
            assert!(!identifies(name), "{name}");
        }
    }

    #[test]
    fn header_resolver_completes_shared_and_cross_directory_shards_and_rejects_ambiguity() {
        let mut files = Vec::new();
        for quant in ["IQ1_M", "IQ2_XXS"] {
            for idx in 1..=5 {
                files.push(gguf(
                    &format!("DeepSeek-V4.1-Flash-{quant}-{idx:05}-of-00006.gguf"),
                    10,
                ));
            }
        }
        // Cross-directory quant (Coder layout: shards 1..5 in subdir, shared shard 6 at root).
        for idx in 1..=5 {
            files.push(gguf(
                &format!("IQ2_XXS/DeepSeek-V4.1-Flash-Coder-{idx:05}-of-00006.gguf"),
                10,
            ));
        }
        files.push(gguf("DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf", 110));
        files.push(gguf("mmproj-BF16.gguf", 1));

        let shared = SplitMetadata {
            index: 5,
            count: 6,
            tensors_count: Some(1043),
        };
        let probe = SplitMetadata {
            index: 1,
            count: 6,
            tensors_count: Some(1043),
        };
        let mut headers = BTreeMap::new();
        headers.insert(
            PathBuf::from("DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf"),
            Some(shared),
        );
        headers.insert(PathBuf::from("mmproj-BF16.gguf"), None);
        headers.insert(
            PathBuf::from("DeepSeek-V4.1-Flash-IQ1_M-00002-of-00006.gguf"),
            Some(probe),
        );
        headers.insert(
            PathBuf::from("DeepSeek-V4.1-Flash-IQ2_XXS-00002-of-00006.gguf"),
            Some(probe),
        );
        headers.insert(
            PathBuf::from("IQ2_XXS/DeepSeek-V4.1-Flash-Coder-00002-of-00006.gguf"),
            Some(probe),
        );

        let resolved = resolve_split_groups(partition_ggufs(&files), &headers);
        assert_eq!(resolved.len(), 4); // 3 completed 6-shard models + 1 mmproj (Engram NOT standalone)
        assert!(
            resolved
                .iter()
                .all(|group| group.primary().path != Path::new("DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf"))
        );
        for group in resolved.iter().filter(|group| group.files.len() > 1) {
            assert_eq!(group.files.len(), 6);
            assert_eq!(
                group.files[5].path,
                PathBuf::from("DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf")
            );
        }

        // Ambiguous second stray file claiming the same slot drops incomplete sets rather than guessing.
        let mut ambiguous_files = files.clone();
        ambiguous_files.push(gguf("DeepSeek-V4.1-Flash-Engram-Q6_K.gguf", 160));
        let mut ambiguous_headers = headers.clone();
        ambiguous_headers.insert(
            PathBuf::from("DeepSeek-V4.1-Flash-Engram-Q6_K.gguf"),
            Some(shared),
        );
        let ambiguous =
            resolve_split_groups(partition_ggufs(&ambiguous_files), &ambiguous_headers);
        assert_eq!(ambiguous.len(), 1); // only mmproj survives
        assert_eq!(ambiguous[0].primary().path, PathBuf::from("mmproj-BF16.gguf"));
    }

    #[test]
    fn header_resolver_matches_unique_descendant_shard_and_declared_shard_breaks_ambiguity() {
        let primary = gguf("Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf", 13);
        let ngram_q8 = gguf("ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf", 21);
        let ngram_bf16 = gguf("ngram/Qwen4-35B-A3B-ngram-BF16.gguf", 40);
        let mmproj = gguf("mmproj-Qwen4-35B-A3B-BF16.gguf", 1);

        let shard0 = SplitMetadata {
            index: 0,
            count: 2,
            tensors_count: Some(912),
        };
        let shard1 = SplitMetadata {
            index: 1,
            count: 2,
            tensors_count: Some(912),
        };

        // 1. Unique descendant shard (e.g. managed cache after downloading Q8_0 only) resolves.
        let single_files = vec![primary.clone(), ngram_q8.clone(), mmproj.clone()];
        let mut headers = BTreeMap::new();
        headers.insert(primary.path.clone(), Some(shard0));
        headers.insert(ngram_q8.path.clone(), Some(shard1));
        headers.insert(mmproj.path.clone(), None);
        let resolved = resolve_split_groups(partition_ggufs(&single_files), &headers);
        assert_eq!(resolved.len(), 2);
        let model = resolved
            .iter()
            .find(|group| group.primary().path == primary.path)
            .expect("unique descendant ngram shard completes model");
        assert_eq!(model.files.len(), 2);
        assert_eq!(model.files[1].path, ngram_q8.path);

        // 2. Two descendant shards for the same slot are ambiguous without declaration.
        let both_files = vec![
            primary.clone(),
            ngram_q8.clone(),
            ngram_bf16.clone(),
            mmproj.clone(),
        ];
        headers.insert(ngram_bf16.path.clone(), Some(shard1));
        let ambiguous = resolve_split_groups(partition_ggufs(&both_files), &headers);
        assert_eq!(ambiguous.len(), 1);
        assert_eq!(ambiguous[0].primary().path, mmproj.path);

        // 3. Explicit declaration picks Q8_0 unambiguously and rejects mismatched/wrong metadata.
        let partitioned = partition_ggufs(&both_files);
        let incomplete = &partitioned.incomplete_splits[0];
        let completed =
            complete_split_with_declared(incomplete, std::slice::from_ref(&ngram_q8), &[], &headers)
                .expect("declared shared shard resolves slot 2");
        assert_eq!(completed.files.len(), 2);
        assert_eq!(completed.files[0].path, primary.path);
        assert_eq!(completed.files[1].path, ngram_q8.path);

        // Rejects non-split file (mmproj) and duplicate slot claims.
        assert!(complete_split_with_declared(incomplete, &[mmproj], &[], &headers).is_err());
        assert!(
            complete_split_with_declared(incomplete, &[ngram_q8, ngram_bf16], &[], &headers)
                .is_err()
        );
    }

    #[test]
    fn header_resolver_matches_sibling_subtree_shared_shard_and_rejects_unauthenticated_or_distant() {
        let eq1 = gguf("EQ1/Qwen4-35B-A3B-EQ1-00001-of-00002.gguf", 7);
        let eq2 = gguf("EQ2/Qwen4-35B-A3B-EQ2-00001-of-00002.gguf", 9);
        let eq3 = gguf("EQ3/Qwen4-35B-A3B-EQ3-00001-of-00002.gguf", 11);
        let eq4 = gguf("EQ4/Qwen4-35B-A3B-EQ4-00001-of-00002.gguf", 13);
        let ngram = gguf("ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf", 12);
        let mmproj = gguf("mmproj-BF16.gguf", 1);

        let shard0 = SplitMetadata {
            index: 0,
            count: 2,
            tensors_count: Some(1962),
        };
        let shard1 = SplitMetadata {
            index: 1,
            count: 2,
            tensors_count: Some(1962),
        };

        // 1. All EQ1..EQ4 variants match the unique sibling ngram shard under the same parent.
        let files = vec![
            eq1.clone(),
            eq2.clone(),
            eq3.clone(),
            eq4.clone(),
            ngram.clone(),
            mmproj.clone(),
        ];
        let mut headers = BTreeMap::new();
        for primary in [&eq1, &eq2, &eq3, &eq4] {
            headers.insert(primary.path.clone(), Some(shard0));
        }
        headers.insert(ngram.path.clone(), Some(shard1));
        headers.insert(mmproj.path.clone(), None);

        let resolved = resolve_split_groups(partition_ggufs(&files), &headers);
        assert_eq!(resolved.len(), 5); // 4 completed 2-shard models + 1 mmproj (ngram NOT standalone)
        for primary in [&eq1, &eq2, &eq3, &eq4] {
            let group = resolved
                .iter()
                .find(|group| group.primary().path == primary.path)
                .expect("sibling ngram shard completes variant");
            assert_eq!(group.files.len(), 2);
            assert_eq!(group.files[1].path, ngram.path);
        }
        assert!(resolved.iter().all(|group| group.primary().path != ngram.path));

        // 2. Negative control: mismatched split.tensors.count MUST NOT match.
        let mut mismatched_headers = headers.clone();
        mismatched_headers.insert(
            ngram.path.clone(),
            Some(SplitMetadata {
                index: 1,
                count: 2,
                tensors_count: Some(912),
            }),
        );
        let mismatched = resolve_split_groups(partition_ggufs(&files), &mismatched_headers);
        assert_eq!(mismatched.len(), 1);
        assert_eq!(mismatched[0].primary().path, mmproj.path);

        // 3. Negative control: missing split.tensors.count on primary OR sibling MUST NOT match.
        let mut untagged_primary_headers = headers.clone();
        untagged_primary_headers.insert(
            eq1.path.clone(),
            Some(SplitMetadata {
                index: 0,
                count: 2,
                tensors_count: None,
            }),
        );
        let untagged_primary =
            resolve_split_groups(partition_ggufs(&[eq1.clone(), ngram.clone()]), &untagged_primary_headers);
        assert!(untagged_primary.is_empty());

        let mut untagged_sibling_headers = headers.clone();
        untagged_sibling_headers.insert(
            ngram.path.clone(),
            Some(SplitMetadata {
                index: 1,
                count: 2,
                tensors_count: None,
            }),
        );
        let untagged_sibling =
            resolve_split_groups(partition_ggufs(&[eq1.clone(), ngram.clone()]), &untagged_sibling_headers);
        assert!(untagged_sibling.is_empty());

        // 4. Negative control: ambiguous 2 sibling shards claiming slot 2 MUST NOT match.
        let ngram_bf16 = gguf("ngram/Qwen4-35B-A3B-ngram-BF16.gguf", 40);
        let ambiguous_files = vec![eq1.clone(), ngram.clone(), ngram_bf16.clone()];
        let mut ambiguous_headers = headers.clone();
        ambiguous_headers.insert(ngram_bf16.path.clone(), Some(shard1));
        let ambiguous = resolve_split_groups(partition_ggufs(&ambiguous_files), &ambiguous_headers);
        assert!(ambiguous.is_empty());

        // 5. Negative control: cousin directory 2 levels up (model-a/EQ4 vs model-b/ngram) MUST NOT match.
        let model_a_eq4 = gguf("model-a/EQ4/Qwen4-35B-A3B-EQ4-00001-of-00002.gguf", 13);
        let model_b_ngram = gguf("model-b/ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf", 12);
        let mut cousin_headers = BTreeMap::new();
        cousin_headers.insert(model_a_eq4.path.clone(), Some(shard0));
        cousin_headers.insert(model_b_ngram.path.clone(), Some(shard1));
        let cousin =
            resolve_split_groups(partition_ggufs(&[model_a_eq4, model_b_ngram]), &cousin_headers);
        assert!(cousin.is_empty());

        // 6. Precedence: ancestor/same-dir shard wins over sibling subtree shard.
        let root_ngram = gguf("Qwen4-35B-A3B-ngram-Root.gguf", 12);
        let mut prec_headers = headers.clone();
        prec_headers.insert(root_ngram.path.clone(), Some(shard1));
        let prec = resolve_split_groups(
            partition_ggufs(&[eq1.clone(), root_ngram.clone(), ngram.clone()]),
            &prec_headers,
        );
        assert_eq!(prec.len(), 1);
        assert_eq!(prec[0].files[1].path, root_ngram.path);
    }

    #[test]
    fn gguf_group_size_bytes_saturates_instead_of_overflowing() {
        let group = GgufGroup {
            files: vec![
                gguf("shard-00001-of-00002.gguf", u64::MAX - 10),
                gguf("shard-00002-of-00002.gguf", 100),
            ],
        };
        assert_eq!(group.size_bytes(), u64::MAX);
    }
}
