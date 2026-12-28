//! What Hugging Face search learns from a repository's model file: its architecture, its shape and
//! the engine's verdict on its header.
//!
//! A result's model file is found by size, never by name: its GGUFs (shards counted together,
//! projectors excluded) largest first, skipping files whose header names no architecture, a
//! projector's or a drafter's (see `RecognizedArchitectures::declares_drafter`), or declares fewer tensors than blocks (a piece of a
//! layer-split model), up to [`MAX_MODEL_FILE_READS`] files. Each is read from its
//! first [`SHAPE_PREFIX_BYTES`] with one ranged GET: the metadata up to the tokenizer's token list,
//! whose element count is the vocabulary size. When the prefix holds no shape (its writer put the
//! shape keys after the token list) or a near miss of a catalog model's (a key after the token
//! list, such as an appended MTP head count, may settle it), the whole header is read by the remote
//! header reader, header bytes only. The shape comes from metadata alone, never tensor types. It is
//! the engine's `ModelFingerprint` without the token table digest, and a result is a variant of the first
//! catalog model (in catalog order) whose fingerprint has the same shape. The engine judges the
//! header search holds ([`HeaderVerdicts`]): the whole header when a single-file model's whole
//! header was read, else its leading metadata (including for split GGUFs, whose first shard lacks
//! sibling shards' tensors), which settles the architecture and the tokenizer it declares while
//! leaving tensor-directory checks to full inspection. What a repository's commit holds is cached,
//! so it is read once per engine build.

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use futures_util::future::BoxFuture;
use magnitude_artifacts::gguf::{
    Directory, Kind, PROJECTOR_ARCHITECTURE, StoredType, Value, ValueType, Walk, read_header,
    read_prefix, walk,
};
use magnitude_service_contracts::models::{ModelFingerprint, ModelId, UnsupportedReason};
use magnitude_service_contracts::{
    HuggingFaceRecommendedVersion, HuggingFaceRepositoryRequest, InventoryError,
};
use reqwest::header::RANGE;
use serde::{Deserialize, Serialize};

use crate::cache::ModelIndexKind;
use crate::candidate_files::{CandidateGguf, RecognizedArchitectures, SplitMetadata, partition_ggufs};
use crate::inventory::ManagedModelStore;

/// The bytes read from the start of a search result's GGUF.
pub const SHAPE_PREFIX_BYTES: usize = 64 * 1024;
/// The most GGUFs read to find a repository's model file.
pub const MAX_MODEL_FILE_READS: usize = 3;
/// How long finding and reading a repository's model file may take before its result is shown
/// without what it would tell.
const MODEL_READ_TIMEOUT: Duration = Duration::from_secs(15);
/// Versions the cached outcome: a change to how the model file is found or what is kept of it
/// drops older entries.
const CACHE_VERSION: &str = "model-file.v10";
const TOKENS_KEY: &str = "tokenizer.ggml.tokens";

/// Each catalog model's shape fingerprint, as its first variant's model ID, in catalog order.
pub trait CatalogFingerprints: Send + Sync {
    fn catalog_fingerprints(&self) -> BoxFuture<'_, Vec<(ModelId, ModelFingerprint)>>;
}

/// What search shows of a repository's versions at a commit.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SearchRecommendation {
    /// The version candidate inspection would recommend, or, when none fits, the smallest with
    /// its verdict.
    Version(HuggingFaceRecommendedVersion),
    /// No version runs on this engine, for these reasons.
    Unsupported(Vec<UnsupportedReason>),
    /// The versions couldn't be read or assessed.
    Unknown,
}

/// A repository's versions at a commit as search shows them, chosen and assessed as candidate
/// inspection chooses and assesses them. The server supplies its inspection.
pub trait RecommendedVersions: Send + Sync {
    fn recommended_version(
        &self,
        repository: String,
        commit: String,
        background: bool,
    ) -> BoxFuture<'_, SearchRecommendation>;
}

/// How much of a model file's header search holds: all of it through its tensor directory, or
/// only its leading metadata entries (a prefix ending in the tokenizer's arrays).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeaderExtent {
    Whole,
    Leading,
}

/// The engine's verdict on a model file's header alone: why no version with this header can run,
/// whatever its weight types and wherever it runs. The service holds no rules of its own; the
/// server supplies the engine's.
pub trait HeaderVerdicts: Send + Sync {
    /// What the verdicts depend on besides the header (the engine build), which keys their cache.
    fn identity(&self) -> String;

    /// Why `header` can't run, empty when it refuses nothing. Of `Leading` metadata only what
    /// those entries settle refuses; entries it doesn't reach never do.
    fn refusal(&self, header: &Directory, extent: HeaderExtent) -> Vec<UnsupportedReason>;
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelShape {
    architecture: String,
    block_count: u32,
    embedding_length: u32,
    head_count: u32,
    head_count_kv: u32,
    key_length: u32,
    vocab_size: u32,
    expert_count: Option<u32>,
}

/// What a repository's commit holds for search: the model file's architecture, shape (absent
/// when its header doesn't state one), the repositories its header declares as base models (in
/// its order) and
/// the engine's refusal of its header (empty when it refuses nothing), headers read that hold no model file, headers read that are all drafters'
/// (a drafter repository, never a model result), or headers read that are all projectors' (no GGUF
/// model at all, never a result).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum RepositoryModel {
    Model {
        architecture: String,
        shape: Option<ModelShape>,
        base_repositories: Vec<String>,
        unsupported: Vec<UnsupportedReason>,
    },
    Unreadable,
    Drafter,
    Projector,
}

/// The header metadata in a GGUF prefix: its complete entries, as a header of their own without
/// tensors ([`read_prefix`]), and the token list's element count when the prefix reaches it.
fn prefix_metadata(bytes: &Arc<Vec<u8>>) -> Option<(Directory, Option<u64>)> {
    let (directory, open) = read_prefix(bytes).ok()??;
    let vocab_size = match directory.value(TOKENS_KEY) {
        Some(Value::Array(tokens)) => {
            (tokens.kind() == Kind::String).then_some(tokens.len() as u64)
        }
        _ => open
            .filter(|head| {
                head.key == TOKENS_KEY && head.stored == StoredType::Array(ValueType::String)
            })
            .map(|head| head.count),
    };
    Some((directory, vocab_size))
}

impl ModelShape {
    /// The shape of a GGUF from any prefix that holds its token list's element count and the
    /// metadata entries the shape needs (writers put them before the tokenizer, but not all do),
    /// read the way the engine reads its fingerprint: the decoder's block count without MTP prediction
    /// layers, a per-layer count as its largest layer's, an absent key-value head count as the
    /// head count, an absent key length as the embedding length per head, and a zero expert count
    /// as a dense model. A prefix whose metadata doesn't decode, like one that doesn't walk, states
    /// no shape.
    pub fn from_header_prefix(bytes: &Arc<Vec<u8>>) -> Option<Self> {
        let (directory, vocab_size) = prefix_metadata(bytes)?;
        Self::from_directory(&directory, vocab_size?)
    }

    /// The shape of a whole header's directory, as [`Self::from_header_prefix`] reads it, its
    /// vocabulary the token list's element count.
    pub fn from_header_directory(directory: &Directory) -> Option<Self> {
        match directory.value(TOKENS_KEY) {
            Some(Value::Array(tokens)) if tokens.kind() == Kind::String => {
                Self::from_directory(directory, tokens.len() as u64)
            }
            _ => None,
        }
    }

    fn from_directory(directory: &Directory, vocab_size: u64) -> Option<Self> {
        let architecture = directory
            .value("general.architecture")?
            .string()?
            .to_owned();
        let count = |name: &str| -> Option<Option<u64>> {
            match directory.value(&format!("{architecture}.{name}")) {
                None => Some(None),
                Some(Value::Array(values)) => {
                    let values = values.elements().ok()?;
                    values.iter().try_fold(None, |largest: Option<u64>, value| {
                        Some(Some(largest.unwrap_or(0).max(value.unsigned()?)))
                    })
                }
                Some(value) => value.unsigned().map(Some),
            }
        };
        let positive = |name: &str| Some(count(name)?.filter(|value| *value > 0));
        let block_count = positive("block_count")??
            .checked_sub(count("nextn_predict_layers")?.unwrap_or(0))
            .filter(|blocks| *blocks > 0)?;
        let embedding_length = positive("embedding_length")??;
        let head_count = positive("attention.head_count")??;
        let head_count_kv = positive("attention.head_count_kv")?.unwrap_or(head_count);
        let key_length = positive("attention.key_length")?.unwrap_or(embedding_length / head_count);
        let narrow = |value: u64| u32::try_from(value).ok();
        let expert_count = match positive("expert_count")? {
            Some(count) => Some(narrow(count)?),
            None => None,
        };
        Some(Self {
            block_count: narrow(block_count)?,
            embedding_length: narrow(embedding_length)?,
            head_count: narrow(head_count)?,
            head_count_kv: narrow(head_count_kv)?,
            key_length: narrow(key_length)?,
            vocab_size: narrow(vocab_size).filter(|size| *size > 0)?,
            expert_count,
            architecture,
        })
    }

    /// The shape of an engine fingerprint: every dimension but the token table.
    #[must_use]
    pub fn of(fingerprint: &ModelFingerprint) -> Self {
        Self {
            architecture: fingerprint.architecture.clone(),
            block_count: fingerprint.block_count,
            embedding_length: fingerprint.embedding_length,
            head_count: fingerprint.head_count,
            head_count_kv: fingerprint.head_count_kv,
            key_length: fingerprint.key_length,
            vocab_size: fingerprint.vocab_size,
            expert_count: fingerprint.expert_count,
        }
    }

    /// The catalog model a model of this shape is a variant of: the first in `catalog` (each
    /// catalog model's fingerprint, in catalog order) of the same shape. Names and declared
    /// lineage never decide; search and inspection both answer by this alone.
    #[must_use]
    pub fn variant_of(&self, catalog: &[(ModelId, ModelFingerprint)]) -> Option<ModelId> {
        catalog
            .iter()
            .find(|(_, fingerprint)| self.matches(fingerprint))
            .map(|(model_id, _)| model_id.clone())
    }

    /// Whether `fingerprint` is of this shape's architecture, width and vocabulary: the dimensions
    /// no key that may follow the token list changes.
    fn resembles(&self, fingerprint: &ModelFingerprint) -> bool {
        self.architecture == fingerprint.architecture
            && self.embedding_length == fingerprint.embedding_length
            && self.vocab_size == fingerprint.vocab_size
    }

    /// Whether `fingerprint` has this shape: every dimension but the token table.
    pub fn matches(&self, fingerprint: &ModelFingerprint) -> bool {
        self.architecture == fingerprint.architecture
            && self.block_count == fingerprint.block_count
            && self.embedding_length == fingerprint.embedding_length
            && self.head_count == fingerprint.head_count
            && self.head_count_kv == fingerprint.head_count_kv
            && self.key_length == fingerprint.key_length
            && self.vocab_size == fingerprint.vocab_size
            && self.expert_count == fingerprint.expert_count
    }
}

#[cfg(test)]
impl ModelShape {
    /// A catalog fingerprint of this shape, for tests.
    pub(crate) fn fingerprint(&self) -> ModelFingerprint {
        ModelFingerprint {
            architecture: self.architecture.clone(),
            block_count: self.block_count,
            embedding_length: self.embedding_length,
            head_count: self.head_count,
            head_count_kv: self.head_count_kv,
            key_length: self.key_length,
            vocab_size: self.vocab_size,
            expert_count: self.expert_count,
            tokenizer_digest: String::new(),
        }
    }
}

/// What a GGUF read from its prefix is for search.
#[derive(Clone, Copy, PartialEq, Eq)]
enum FileKind {
    Model,
    Drafter,
    Projector,
    Other,
}

/// A single file declaring fewer tensors than its blocks can't hold the decoder: a prediction head
/// alone when it declares prediction layers (an MTP block, a drafter), else a piece of a
/// layer-split model, which repeats the whole model's metadata over a few tensors (one layer, the
/// output head). A split set's shards hold part of the set by design and are never asked (they are
/// grouped by the listing, since `split.count` comes after the tokenizer where writers append it);
/// a block count the prefix doesn't reach says nothing.
fn single_file_kind(directory: &Directory, prefix: &[u8], architecture: &str) -> FileKind {
    let count = |key: &str| {
        directory
            .value(&format!("{architecture}.{key}"))
            .and_then(Value::unsigned)
    };
    let split = directory
        .value("split.count")
        .and_then(Value::unsigned)
        .is_some_and(|count| count > 1);
    let tensors = prefix
        .get(8..16)
        .and_then(|bytes| bytes.try_into().ok())
        .map(u64::from_le_bytes);
    let partial = !split
        && count("block_count")
            .zip(tensors)
            .is_some_and(|(blocks, tensors)| tensors < blocks);
    match (partial, count("nextn_predict_layers").unwrap_or(0) > 0) {
        (false, _) => FileKind::Model,
        (true, true) => FileKind::Drafter,
        (true, false) => FileKind::Other,
    }
}

/// How many versions a repository's GGUF paths offer: its complete GGUFs, split shards counted
/// once (including shared-shard split sets whose first shard is paired with an unstemmed later
/// shard such as a shared n-gram table), without projectors. Names alone cannot tell a drafter
/// from a model, so this is approximate. `None` when it offers none.
pub(crate) fn version_count<'a>(paths: impl IntoIterator<Item = &'a Path>) -> Option<u32> {
    let files = paths
        .into_iter()
        .filter(|path| !crate::catalog::is_projector_path(path))
        .map(|path| CandidateGguf {
            path: path.to_path_buf(),
            size_bytes: 0,
        })
        .collect::<Vec<_>>();
    let partitioned = partition_ggufs(&files);
    let shared_incomplete = if partitioned.unstemmed.is_empty() {
        0
    } else {
        partitioned
            .incomplete_splits
            .iter()
            .filter(|set| set.present.contains_key(&1))
            .count()
    };
    let unstemmed = if shared_incomplete > 0 {
        partitioned.unstemmed.len().saturating_sub(1)
    } else {
        partitioned.unstemmed.len()
    };
    u32::try_from(partitioned.complete_splits.len() + shared_incomplete + unstemmed)
        .ok()
        .filter(|count| *count > 0)
}

/// What `repository` at `commit` holds for search: cached, else found and read (see the module
/// documentation). `None` is a failed or slow read (a refused gated file among them), which is
/// tried again next time. A `restricted` (gated or private) repository's read is cached for the
/// credential that made it only, and every read for the engine build that judged it only.
pub(crate) async fn repository_model(
    models: &Arc<ManagedModelStore>,
    architectures: &RecognizedArchitectures,
    verdicts: &dyn HeaderVerdicts,
    catalog: &[(ModelId, ModelFingerprint)],
    repository: &str,
    commit: &str,
    restricted: bool,
) -> Option<RepositoryModel> {
    let key = format!(
        "{CACHE_VERSION}:{}:{}:{repository}@{commit}{}",
        verdicts.identity(),
        models.client.endpoint(),
        models.restricted_access_scope(restricted)
    );
    if let Some(cached) = models
        .cache
        .read_index::<RepositoryModel>(ModelIndexKind::HuggingFaceSearchShape, &key)
    {
        return Some(cached);
    }
    let read = read_repository_model(models, architectures, verdicts, catalog, repository, commit);
    let model = match tokio::time::timeout(MODEL_READ_TIMEOUT, read).await {
        Ok(Ok(model)) => model,
        Ok(Err(error)) => {
            tracing::debug!(%repository, %error, "search model file read failed");
            return None;
        }
        Err(_) => {
            tracing::debug!(%repository, "search model file read timed out");
            return None;
        }
    };
    models
        .cache
        .write_index(ModelIndexKind::HuggingFaceSearchShape, &key, &model);
    Some(model)
}

async fn read_repository_model(
    models: &Arc<ManagedModelStore>,
    architectures: &RecognizedArchitectures,
    verdicts: &dyn HeaderVerdicts,
    catalog: &[(ModelId, ModelFingerprint)],
    repository: &str,
    commit: &str,
) -> Result<RepositoryModel, InventoryError> {
    let snapshot = match crate::preview::pinned_hugging_face_repository(
        models,
        HuggingFaceRepositoryRequest {
            repository: repository.to_owned(),
            revision: commit.to_owned(),
        },
    )
    .await
    {
        Ok(snapshot) => snapshot,
        Err(error) => return Err(error),
    };
    let files = |projectors: bool| {
        snapshot
            .gguf_files
            .iter()
            .filter(|file| projectors || !crate::catalog::is_projector_path(&file.path))
            .map(|file| CandidateGguf {
                path: file.path.clone(),
                size_bytes: file.size_bytes,
            })
            .collect::<Vec<_>>()
    };
    struct SearchCandidate {
        primary: CandidateGguf,
        size_bytes: u64,
        is_split: bool,
    }
    let collect_candidates = |files: &[CandidateGguf]| -> Vec<SearchCandidate> {
        let partitioned = partition_ggufs(files);
        let mut candidates = Vec::new();
        for group in &partitioned.complete_splits {
            candidates.push(SearchCandidate {
                primary: group.primary().clone(),
                size_bytes: group.size_bytes(),
                is_split: true,
            });
        }
        // Shared-shard split sets (e.g. `EQ4/*-00001-of-00002.gguf` sharing an unstemmed
        // `ngram/*.gguf` later shard) cannot be matched by stem alone; include their first shard
        // whenever an unstemmed file is present so search reads the model header and lets full
        // inspection strictly authenticate every split shard.
        if !partitioned.unstemmed.is_empty() {
            for set in &partitioned.incomplete_splits {
                if let Some(first) = set.present.get(&1) {
                    let present_bytes: u64 = set.present.values().map(|file| file.size_bytes).sum();
                    candidates.push(SearchCandidate {
                        primary: first.clone(),
                        size_bytes: present_bytes,
                        is_split: true,
                    });
                }
            }
        }
        for file in partitioned.unstemmed {
            let size_bytes = file.size_bytes;
            candidates.push(SearchCandidate {
                primary: file,
                size_bytes,
                is_split: false,
            });
        }
        candidates.sort_by(|left, right| {
            right
                .size_bytes
                .cmp(&left.size_bytes)
                .then_with(|| right.is_split.cmp(&left.is_split))
                .then_with(|| left.primary.path.cmp(&right.primary.path))
        });
        candidates
    };
    // `mmproj` names only order the reads: when every GGUF is so named, their headers decide.
    let mut candidates = collect_candidates(&files(false));
    if candidates.is_empty() {
        candidates = collect_candidates(&files(true));
    }
    let mut read_any = false;
    let mut drafters_only = true;
    let mut projectors_only = true;
    for candidate in candidates.iter().take(MAX_MODEL_FILE_READS) {
        let primary = &candidate.primary;
        let prefix = Arc::new(
            models
                .read_prefix(repository, commit, &primary.path)
                .await?,
        );
        read_any = true;
        let metadata = prefix_metadata(&prefix).map(|(directory, _)| directory);
        // An unstemmed continuation shard (`split.no > 0`, e.g. a shared n-gram table) is never a
        // standalone model file; skip it so the shard-1 model file can decide the repository.
        if !candidate.is_split
            && metadata
                .as_ref()
                .and_then(SplitMetadata::of)
                .is_some_and(|split| split.index > 0)
        {
            drafters_only = false;
            projectors_only = false;
            continue;
        }
        let architecture = metadata.as_ref().and_then(|directory| {
            directory
                .value("general.architecture")
                .and_then(Value::string)
                .map(ToOwned::to_owned)
        });
        let tags = metadata
            .as_ref()
            .map(crate::gguf::header_tags)
            .transpose()
            .map_err(|error| InventoryError::Integrity(error.to_string()))?;
        let file = match (&architecture, &metadata) {
            (Some(architecture), _) if architecture == PROJECTOR_ARCHITECTURE => FileKind::Projector,
            (Some(architecture), Some(_))
                if architectures
                    .declares_drafter(architecture, tags.as_deref().unwrap_or_default()) =>
            {
                FileKind::Drafter
            }
            (Some(_), _) if candidate.is_split => FileKind::Model,
            (Some(architecture), Some(directory)) => {
                single_file_kind(directory, &prefix, architecture)
            }
            (Some(_), None) => FileKind::Model,
            (None, _) => FileKind::Other,
        };
        let Some(architecture) = architecture.filter(|_| file == FileKind::Model) else {
            drafters_only &= file == FileKind::Drafter;
            projectors_only &= file == FileKind::Projector;
            continue;
        };
        // In the header's order: its first base model is the one it derives from.
        let mut base_repositories = Vec::new();
        for base in metadata.as_ref().map(crate::gguf::base_models).unwrap_or_default() {
            let named = crate::candidate_files::base_model_repositories(std::slice::from_ref(&base));
            for repository in named {
                if !base_repositories.contains(&repository) {
                    base_repositories.push(repository);
                }
            }
        }
        // Keys a writer put after the token list (some put the shape's, or an appended MTP head
        // count) are seen only in the whole header. A prefix's shape stands when the header ends
        // in the prefix, when it is a catalog model's, or when no catalog model is even of its
        // architecture, width and vocabulary; otherwise (no shape yet, or a near miss) the whole
        // header is read.
        let single_file = !candidate.is_split;
        let prefix_shape = ModelShape::from_header_prefix(&prefix);
        let walked = walk(&prefix);
        let complete = matches!(walked, Ok(Walk::Complete(_)));
        let settled = match walked {
            Ok(Walk::Incomplete(_)) => prefix_shape.as_ref().is_some_and(|shape| {
                catalog
                    .iter()
                    .any(|(_, fingerprint)| shape.matches(fingerprint))
                    || !catalog
                        .iter()
                        .any(|(_, fingerprint)| shape.resembles(fingerprint))
            }),
            _ => true,
        };
        let (shape, whole) = match settled {
            true => (prefix_shape, complete && single_file),
            false => {
                // The header's metadata only: the remote reader walks the tensor directory's
                // layout but never judges its tensor types, which inspection decides. The
                // repository's cached headers are references for its tokenizer.
                let references = snapshot
                    .gguf_files
                    .iter()
                    .filter(|other| other.path != primary.path)
                    .filter_map(|other| {
                        models.hugging_face_reference_header(repository, commit, other)
                    })
                    .collect::<Vec<_>>();
                let references = references.iter().map(Vec::as_slice).collect::<Vec<_>>();
                let token = models.hub_token();
                let mut remote = crate::preview::RemoteRanges::new(
                    &models.http,
                    token.as_deref(),
                    models.client.endpoint(),
                    repository,
                    commit,
                    &primary.path,
                    primary.size_bytes,
                )?;
                let sharing = crate::remote_header::cached_sharing(&models.cache);
                match crate::remote_header::read_header(&mut remote, &references, &sharing).await {
                    Ok(header) => {
                        let header = Arc::new(header);
                        return Ok(RepositoryModel::Model {
                            shape: ModelShape::from_header_prefix(&header),
                            unsupported: header_refusal(verdicts, &header, single_file),
                            architecture,
                            base_repositories,
                        });
                    }
                    Err(InventoryError::Integrity(_)) => (prefix_shape, false),
                    Err(error) => return Err(error),
                }
            }
        };
        return Ok(RepositoryModel::Model {
            unsupported: header_refusal(verdicts, &prefix, whole),
            architecture,
            shape,
            base_repositories,
        });
    }
    // Only headers actually read and naming no model architecture make a repository unreadable;
    // without a model file to read, nothing is known.
    if read_any && drafters_only {
        Ok(RepositoryModel::Drafter)
    } else if read_any && projectors_only {
        Ok(RepositoryModel::Projector)
    } else if read_any {
        Ok(RepositoryModel::Unreadable)
    } else {
        Err(InventoryError::NotFound(format!(
            "{repository} lists no model GGUF"
        )))
    }
}

/// The engine's refusal of the header search holds: the whole header when `prefix` is all of a
/// single-file model (`whole`, and it parses through its tensor directory without declaring
/// additional split shards), else its leading metadata entries.
fn header_refusal(
    verdicts: &dyn HeaderVerdicts,
    prefix: &Arc<Vec<u8>>,
    whole: bool,
) -> Vec<UnsupportedReason> {
    if let Some(directory) = whole
        .then(|| read_header(Arc::clone(prefix)).ok())
        .flatten()
    {
        let split = directory
            .value("split.count")
            .and_then(Value::unsigned)
            .is_some_and(|count| count > 1);
        let extent = if split {
            HeaderExtent::Leading
        } else {
            HeaderExtent::Whole
        };
        return verdicts.refusal(&directory, extent);
    }
    prefix_metadata(prefix)
        .map(|(directory, _)| verdicts.refusal(&directory, HeaderExtent::Leading))
        .unwrap_or_default()
}

impl ManagedModelStore {
    /// At most the first [`SHAPE_PREFIX_BYTES`] of a repository file, in one ranged GET.
    async fn read_prefix(
        &self,
        repository: &str,
        commit: &str,
        path: &Path,
    ) -> Result<Vec<u8>, InventoryError> {
        let url = crate::preview::resolve_url(self.client.endpoint(), repository, commit, path)?;
        let range = format!("bytes=0-{}", SHAPE_PREFIX_BYTES - 1);
        let token = self.hub_token();
        let (mut response, credentialed) =
            crate::preview::send_with_credential_fallback(token.as_deref(), || {
                self.http.get(url.clone()).header(RANGE, &range)
            })
            .await?;
        if let Some(refusal) =
            crate::hugging_face::classify_hub_response_refusal(&response, credentialed)
        {
            return Err(crate::preview::hub_refusal_error(refusal));
        }
        if !response.status().is_success() {
            return Err(InventoryError::Upstream(format!(
                "GGUF prefix request returned HTTP {}",
                response.status()
            )));
        }
        let mut bytes = Vec::with_capacity(SHAPE_PREFIX_BYTES);
        while bytes.len() < SHAPE_PREFIX_BYTES
            && let Some(chunk) = response
                .chunk()
                .await
                .map_err(|error| InventoryError::Upstream(error.to_string()))?
        {
            let take = chunk.len().min(SHAPE_PREFIX_BYTES - bytes.len());
            bytes.extend_from_slice(&chunk[..take]);
        }
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_gguf::fixture_header;

    #[test]
    fn version_count_groups_shards_and_excludes_projectors() {
        let paths = [
            "Model-Q4_K_M.gguf",
            "Model-Q8_0.gguf",
            "BF16/Model-BF16-00001-of-00003.gguf",
            "BF16/Model-BF16-00002-of-00003.gguf",
            "BF16/Model-BF16-00003-of-00003.gguf",
            "mmproj-Model-F16.gguf",
            "Model-mmproj-BF16.gguf",
        ]
        .map(Path::new);
        assert_eq!(version_count(paths), Some(3));
        assert_eq!(version_count([Path::new("mmproj-F16.gguf")]), None);
    }

    #[test]
    fn version_count_counts_shared_shard_split_sets() {
        let elastic = [
            "EQ1/Qwen4-35B-A3B-EQ1-00001-of-00002.gguf",
            "EQ2/Qwen4-35B-A3B-EQ2-00001-of-00002.gguf",
            "EQ3/Qwen4-35B-A3B-EQ3-00001-of-00002.gguf",
            "EQ4/Qwen4-35B-A3B-EQ4-00001-of-00002.gguf",
            "ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf",
            "mmproj-BF16.gguf",
        ]
        .map(Path::new);
        assert_eq!(version_count(elastic), Some(4));

        // An orphaned split shard with no unstemmed file to pair with still counts as none.
        assert_eq!(
            version_count([Path::new("EQ4/Qwen4-35B-A3B-EQ4-00001-of-00002.gguf")]),
            None
        );
    }

    /// The shape [`ModelShape::from_header_prefix`] reads from `bytes`.
    fn shape_of(bytes: &[u8]) -> Option<ModelShape> {
        ModelShape::from_header_prefix(&std::sync::Arc::new(bytes.to_vec()))
    }

    #[test]
    fn a_prefix_ending_inside_the_token_list_has_the_whole_header_s_shape() {
        for name in [
            "gemma-4-E2B-it-qat-UD-Q4_K_XL",
            "Qwen3.5-9B-heretic-Q4_K_M",
            "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004",
        ] {
            let header = fixture_header(name);
            let whole = shape_of(&header).expect(name);
            assert_eq!(
                shape_of(&header[..SHAPE_PREFIX_BYTES]).as_ref(),
                Some(&whole),
                "{name}"
            );
        }
    }

    #[test]
    fn finetunes_share_their_base_s_shape_and_other_models_do_not() {
        let shape = |name: &str| shape_of(&fixture_header(name)[..SHAPE_PREFIX_BYTES]).unwrap();
        let gemma = shape("gemma-4-E2B-it-qat-UD-Q4_K_XL");
        assert_eq!(
            shape("Gemma-4-E2B-Uncensored-HauhauCS-Aggressive-Q2_K_P"),
            gemma
        );
        assert_ne!(shape("Qwen3.5-4B-Q3_K_M"), gemma);
        assert_ne!(
            shape("Qwen3.5-4B-Q3_K_M"),
            shape("Qwen3.5-9B-heretic-Q4_K_M")
        );
    }

    #[test]
    fn a_prefix_that_ends_before_the_token_count_has_no_shape() {
        let header = fixture_header("gemma-4-E2B-it-qat-UD-Q4_K_XL");
        assert_eq!(shape_of(&header[..512]), None);
        assert_eq!(shape_of(b"not a gguf"), None);
    }
}
