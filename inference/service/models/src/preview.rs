use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use futures_util::future::BoxFuture;
use magnitude_service_contracts::models::{
    KnownUnsupportedReason, ModelId, ModelPackage, UnsupportedReason,
};
use magnitude_artifacts::catalog_headers::ArtifactHeader;
use magnitude_service_contracts::{
    ComponentRelationship, ComponentRole, ContentIdentity, HuggingFaceCredential,
    HuggingFaceModelCatalog,
    HuggingFaceBaseRelation, HuggingFaceModelBase, HuggingFaceModelSearchRequest,
    HuggingFaceModelSearchResult, HuggingFaceModelSearchResults, HuggingFaceRepositoryCheck,
    HuggingFaceRepositoryCheckRequest, HuggingFaceRepositoryFile, HuggingFaceRepositoryRequest, HuggingFaceRepositorySnapshot,
    Integrity, InventoryEntryId, InventoryError, ModelComponent, ModelLocation, ModelPreviewSource,
    ModelSource, ResolvedComponent, ResolvedModel,
};
use reqwest::header::{CONTENT_RANGE, ETAG, IF_NONE_MATCH, RANGE};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::cache::{ModelCacheWorkspace, ModelIndexKind};
use crate::candidate_files::RecognizedArchitectures;
use crate::catalog::write_header_file;
use crate::developers::DeveloperEvidence;
use crate::hugging_face::{
    HubAccessRefusal, classify_hub_response_refusal, error_chain, hub_forbidden_message,
    is_proxy_auth_reqwest_error, require_requested_revision, revision_metadata_url,
};
use crate::identity::content_id;
use crate::inventory::{ManagedModelStore, build_model, now};
use crate::lineage::CatalogLineage;
use crate::search_shape::{CatalogFingerprints, HeaderVerdicts, RecommendedVersions, RepositoryModel};

const MAX_HUB_METADATA_BYTES: usize = 16 * 1024 * 1024;
const MAX_HUB_SIBLINGS: usize = 100_000;
const MAX_HUB_SEARCH_RESULTS: u32 = 50;
const MAX_HUB_SEARCH_QUERY_BYTES: usize = 200;
const HUB_SEARCH_TTL: Duration = Duration::from_secs(300);
const MAX_HUB_SEARCH_CACHE_ENTRIES: usize = 256;
const MAX_MODEL_COMPONENTS: u32 = 256;
const MAX_COMPONENT_LOGICAL_BYTES: u64 = 1024 * 1024 * 1024 * 1024;
const HUB_REQUEST_ATTEMPTS: usize = 3;
const HUB_RETRY_BASE_DELAY: Duration = Duration::from_millis(250);
/// How long inspecting a result's repository for its recommended version may take before the
/// result is shown without one.
const RECOMMENDATION_TIMEOUT: Duration = Duration::from_secs(30);
/// Repository checks run at once, whoever asks. Header reads are network-bound, so allow
/// more checks in flight while the engine scheduler still caps CPU assessments.
const CONCURRENT_CHECKS: usize = 8;
/// Times a check is run again after Hugging Face's rate limit cut it short, each once the limit's
/// pause has passed.
const RATE_LIMITED_CHECK_RETRIES: usize = 2;

/// Live Hub search and immutable resolution for the service's API. Catalog publication and
/// managed inventory do not depend on these queries.
pub struct HuggingFaceDiscovery {
    models: Arc<ManagedModelStore>,
    architectures: RecognizedArchitectures,
    verdicts: Arc<dyn HeaderVerdicts>,
    lineage: Arc<CatalogLineage>,
    catalog: Arc<dyn CatalogFingerprints>,
    recommendations: Arc<dyn RecommendedVersions>,
    searches: tokio::sync::Mutex<BTreeMap<String, (Instant, HuggingFaceModelSearchResults)>>,
    checks: tokio::sync::Semaphore,
}

impl HuggingFaceDiscovery {
    #[must_use]
    pub fn new(
        models: Arc<ManagedModelStore>,
        architectures: RecognizedArchitectures,
        verdicts: Arc<dyn HeaderVerdicts>,
        lineage: Arc<CatalogLineage>,
        catalog: Arc<dyn CatalogFingerprints>,
        recommendations: Arc<dyn RecommendedVersions>,
    ) -> Self {
        Self {
            models,
            architectures,
            verdicts,
            lineage,
            catalog,
            recommendations,
            searches: tokio::sync::Mutex::new(BTreeMap::new()),
            checks: tokio::sync::Semaphore::new(CONCURRENT_CHECKS),
        }
    }

    async fn search_uncached(
        &self,
        query: &str,
        include_catalog: bool,
        request: &HuggingFaceModelSearchRequest,
    ) -> Result<HuggingFaceModelSearchResults, InventoryError> {
        let mut url = reqwest::Url::parse(self.models.client.endpoint())
            .map_err(|error| InventoryError::Internal(error.to_string()))?;
        url.path_segments_mut()
            .map_err(|()| InventoryError::Internal("invalid hub endpoint".to_owned()))?
            .pop_if_empty()
            .push("api")
            .push("models");
        {
            let mut pairs = url.query_pairs_mut();
            if !query.is_empty() {
                pairs.append_pair("search", query);
            }
            pairs
                .append_pair("filter", "gguf")
                .append_pair("sort", if query.is_empty() { "trendingScore" } else { "downloads" })
                .append_pair("direction", "-1")
                .append_pair("limit", &request.limit.to_string());
        }
        if let Some(cursor) = &request.cursor {
            url.query_pairs_mut().append_pair("cursor", cursor);
        }
        for field in [
            "sha",
            "lastModified",
            "downloads",
            "likes",
            "tags",
            "private",
            "gated",
            "gguf",
            "siblings",
            "baseModels",
        ] {
            url.query_pairs_mut().append_pair("expand", field);
        }
        let token = self.models.hub_token();
        let search_started = std::time::Instant::now();
        let response = send_hub_get(&self.models.http, token.as_deref(), url.clone()).await?;
        if response.status() == reqwest::StatusCode::TOO_MANY_REQUESTS {
            return Err(hub_rate_limited(hub_pause(&url).unwrap_or(DEFAULT_RATE_LIMIT_PAUSE)));
        }
        if !response.status().is_success() {
            return Err(InventoryError::Upstream(format!(
                "Hugging Face search returned HTTP {}",
                response.status()
            )));
        }
        let next_cursor = next_page_cursor(response.headers());
        let metadata: Vec<HubSearchModel> = serde_json::from_slice(
            &bounded_response_bytes(response, MAX_HUB_METADATA_BYTES).await?,
        )
        .map_err(|error| InventoryError::Upstream(error.to_string()))?;
        let catalog_repositories = self.lineage.repositories();
        let mut kept = Vec::new();
        for model in metadata {
            // A listing the search itself returned that names no GGUF: nothing in it can be added
            // (the Hub's gguf filter also matches a tag). No listing says nothing.
            if model
                .siblings
                .as_ref()
                .is_some_and(|siblings| !siblings.iter().any(|sibling| valid_gguf_path(Path::new(&sibling.rfilename))))
            {
                continue;
            }
            let Some(mut result) = model.into_contract() else {
                continue;
            };
            // The Hub describes a repository by one GGUF it picks, sometimes its projector: a
            // projector's architecture is never the model's.
            result.architecture = result
                .architecture
                .filter(|architecture| architecture != magnitude_artifacts::gguf::PROJECTOR_ARCHITECTURE);
            // A repository of drafters alone is told by its files' headers when it is checked,
            // never by its Hub tags: a model built with a prediction head is tagged as a drafter.
            if !include_catalog && catalog_repositories.contains(&result.repository.to_lowercase()) {
                continue;
            }
            kept.push(result);
        }
        tracing::debug!(hub_ms = search_started.elapsed().as_millis(), results = kept.len(), "search hub query");
        Ok(HuggingFaceModelSearchResults {
            results: kept,
            next_cursor,
        })
    }

    /// What the listed repository at `request.commit` holds on this machine (see
    /// `HuggingFaceRepositoryCheck`). Its model file's header comes first: its architecture, which
    /// replaces the Hub's and is unsupported when the service doesn't serve it (the engine doesn't
    /// run it, or its family is withheld), the engine's refusal of the header itself (reasons that
    /// hold for every version, never weight types or this machine's), and the first catalog model
    /// whose shape fingerprint it has. Names and declared lineage never decide. A repository whose
    /// headers were read and hold no model file (no architecture, a projector's or a drafter's, or
    /// a layer-split piece) is unreadable; when the read failed or timed out (a gated repository's
    /// refused files among them), the Hub's architecture is all there is to judge. A repository whose files read are all drafters' (a
    /// separate drafter architecture, one the engine doesn't run tagged for speculative decoding,
    /// or a prediction head alone, as an MTP block) or projectors' is not a model: drafters are
    /// offered only in drafter lists. Only a repository the engine may run has its versions
    /// assessed, for the one inspection would recommend.
    async fn check_repository(
        &self,
        request: HuggingFaceRepositoryCheckRequest,
    ) -> HuggingFaceRepositoryCheck {
        let catalog = self.catalog.catalog_fingerprints().await;
        let mut architecture = None;
        let mut variant_of = None;
        let mut base_repositories = Vec::new();
        let mut unsupported = Vec::new();
        // Read the model file header and assess the versions at the same time: both do
        // network header reads, and running them in series doubles the wait for a result.
        let mut recommendation = None;
        let model = {
            let model_future = crate::search_shape::repository_model(
                &self.models,
                &self.architectures,
                self.verdicts.as_ref(),
                &catalog,
                &request.repository,
                &request.commit,
                request.restricted,
            );
            let recommendation_future = self.recommended_version(&request);
            tokio::pin!(model_future);
            tokio::pin!(recommendation_future);
            tokio::select! {
                model = &mut model_future => {
                    if matches!(
                        &model,
                        Some(RepositoryModel::Model { .. }) | None
                    ) {
                        recommendation = Some(recommendation_future.await);
                    }
                    model
                }
                rec = &mut recommendation_future => {
                    recommendation = Some(rec);
                    model_future.await
                }
            }
        };
        match model {
            Some(RepositoryModel::Model {
                architecture: read,
                shape,
                base_repositories: bases,
                unsupported: refused,
            }) => {
                variant_of = shape.and_then(|shape| shape.variant_of(&catalog));
                base_repositories = bases;
                unsupported = if self.architectures.serves(&read) {
                    refused
                } else {
                    vec![UnsupportedReason::Known(KnownUnsupportedReason::Architecture {
                        architecture: read.clone(),
                    })]
                };
                architecture = Some(read);
            }
            Some(RepositoryModel::Unreadable) => {
                unsupported = vec![UnsupportedReason::Known(KnownUnsupportedReason::Unreadable)];
            }
            Some(RepositoryModel::Drafter | RepositoryModel::Projector) => {
                return HuggingFaceRepositoryCheck::NotAModel;
            }
            None => {
                if request
                    .architecture
                    .as_deref()
                    .is_some_and(|listed| self.architectures.is_separate_drafter(listed))
                {
                    return HuggingFaceRepositoryCheck::NotAModel;
                }
                if let Some(listed) = request
                    .architecture
                    .clone()
                    .filter(|listed| !self.architectures.admits_repository(Some(listed)))
                {
                    unsupported = vec![UnsupportedReason::Known(KnownUnsupportedReason::Architecture {
                        architecture: listed,
                    })];
                }
            }
        }
        let developer = crate::model_developers().resolve(DeveloperEvidence {
            repository: Some(&request.repository),
            base_repositories: &base_repositories,
            variant_of: variant_of.as_ref(),
            architecture: architecture.as_deref().or(request.architecture.as_deref()),
        });
        let mut recommended = None;
        if unsupported.is_empty() {
            let recommendation = match recommendation {
                Some(recommendation) => recommendation,
                None => self.recommended_version(&request).await,
            };
            match recommendation {
                crate::search_shape::SearchRecommendation::Version(version) => {
                    recommended = Some(version);
                }
                crate::search_shape::SearchRecommendation::Unsupported(reasons) => {
                    unsupported = reasons;
                }
                crate::search_shape::SearchRecommendation::Unknown => {}
            }
        }
        HuggingFaceRepositoryCheck::Model {
            architecture,
            variant_of: unsupported.is_empty().then_some(variant_of).flatten(),
            developer,
            base: base_repositories.first().map(|repository| HuggingFaceModelBase {
                repository: repository.clone(),
                relation: HuggingFaceBaseRelation::Unknown,
            }),
            unsupported,
            recommended,
        }
    }

    /// The version inspection would recommend for `request`'s repository at its commit; unknown
    /// when its versions can't be assessed within [`RECOMMENDATION_TIMEOUT`].
    async fn recommended_version(
        &self,
        request: &HuggingFaceRepositoryCheckRequest,
    ) -> crate::search_shape::SearchRecommendation {
        let inspect = self.recommendations.recommended_version(
            request.repository.clone(),
            request.commit.clone(),
            request.background,
        );
        tokio::time::timeout(RECOMMENDATION_TIMEOUT, inspect)
            .await
            .map_err(|_| {
                tracing::debug!(repository = %request.repository, "search recommendation timed out");
            })
            .unwrap_or(crate::search_shape::SearchRecommendation::Unknown)
    }
}

/// The Hub's cursor for the page after this one, from the `Link: <…cursor=…>; rel="next"` header.
fn next_page_cursor(headers: &reqwest::header::HeaderMap) -> Option<String> {
    headers
        .get_all(reqwest::header::LINK)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(','))
        .find(|link| link.contains("rel=\"next\""))
        .and_then(|link| {
            let target = link.trim().strip_prefix('<')?.split_once('>')?.0;
            reqwest::Url::parse(target).ok()?.query_pairs().find(|(key, _)| key == "cursor").map(|(_, value)| value.into_owned())
        })
}

/// The repository a pasted Hugging Face reference names, read the way a model is added: a link
/// (`https://huggingface.co/owner/repo/…`, `hf.co/owner/repo`), or `owner/repo` naming a version
/// (`:QUANT`, `:path.gguf`), a revision (`@revision`) or a file (`/path.gguf`), with or without
/// `hf:`. Anything else, `owner/repo` alone among it, is searched as typed.
fn pasted_repository(query: &str) -> Option<String> {
    let query = query.trim();
    if let Some(repository) = crate::candidate_files::hugging_face_repository_from_url(query) {
        return Some(repository);
    }
    let (prefixed, reference) = match query.strip_prefix("hf:") {
        Some(reference) => (true, reference),
        None => (false, query),
    };
    let (head, version) = match reference.split_once(':') {
        Some((head, version)) => (head, Some(version)),
        None => (reference, None),
    };
    let (head, revision) = match head.split_once('@') {
        Some((head, revision)) => (head, Some(revision)),
        None => (head, None),
    };
    let mut parts = head.splitn(3, '/');
    let owner = parts.next()?;
    let name = parts.next()?;
    let file = parts.next();
    let qualified = prefixed
        || version.is_some_and(|version| !version.is_empty())
        || revision.is_some_and(valid_hub_revision)
        || file.is_some_and(|file| file.to_ascii_lowercase().ends_with(".gguf"));
    (qualified && valid_repository_part(owner) && valid_repository_part(name))
        .then(|| format!("{owner}/{name}"))
}

impl HuggingFaceModelCatalog for HuggingFaceDiscovery {
    fn search(
        &self,
        request: HuggingFaceModelSearchRequest,
    ) -> BoxFuture<'_, Result<HuggingFaceModelSearchResults, InventoryError>> {
        Box::pin(async move {
            let repository = pasted_repository(&request.query);
            let query = repository.as_deref().unwrap_or(request.query.trim());
            let include_catalog = repository.is_some()
                || query
                    .split_once('/')
                    .is_some_and(|(owner, name)| !name.contains('/') && valid_repository_part(owner) && valid_repository_part(name));
            if query.len() > MAX_HUB_SEARCH_QUERY_BYTES
                || request.limit == 0
                || request.limit > MAX_HUB_SEARCH_RESULTS
            {
                return Err(InventoryError::InvalidRequest(format!(
                    "Hugging Face search requires a query of at most {MAX_HUB_SEARCH_QUERY_BYTES} bytes and a limit between 1 and {MAX_HUB_SEARCH_RESULTS}"
                )));
            }
            let cache_key = format!(
                "{}:{}:{}:{}",
                query.to_lowercase(),
                include_catalog,
                request.limit,
                request.cursor.as_deref().unwrap_or_default()
            );
            {
                let mut searches = self.searches.lock().await;
                searches.retain(|_, (captured, _)| captured.elapsed() <= HUB_SEARCH_TTL);
                if let Some((_, result)) = searches.get(&cache_key) {
                    return Ok(result.clone());
                }
            }
            let result = self.search_uncached(query, include_catalog, &request).await?;
            let mut searches = self.searches.lock().await;
            searches.insert(cache_key, (Instant::now(), result.clone()));
            if searches.len() > MAX_HUB_SEARCH_CACHE_ENTRIES
                && let Some(oldest) = searches
                    .iter()
                    .min_by_key(|(_, (captured, _))| *captured)
                    .map(|(key, _)| key.clone())
            {
                searches.remove(&oldest);
            }
            Ok(result)
        })
    }

    fn check(
        &self,
        request: HuggingFaceRepositoryCheckRequest,
    ) -> BoxFuture<'_, Result<HuggingFaceRepositoryCheck, InventoryError>> {
        Box::pin(async move {
            if request.repository.is_empty() || !valid_hub_revision(&request.commit) {
                return Err(InventoryError::InvalidRequest(
                    "a repository check requires a repository and a commit".to_owned(),
                ));
            }
            let _turn = self.checks.acquire().await.map_err(|error| InventoryError::Internal(error.to_string()))?;
            let endpoint = reqwest::Url::parse(self.models.client.endpoint())
                .map_err(|error| InventoryError::Internal(error.to_string()))?;
            let mut retries = 0;
            loop {
                if let Some(pause) = hub_pause(&endpoint) {
                    tokio::time::sleep(pause).await;
                }
                let check = self.check_repository(request.clone()).await;
                if check.is_complete() || retries == RATE_LIMITED_CHECK_RETRIES || hub_pause(&endpoint).is_none() {
                    return Ok(check);
                }
                retries += 1;
            }
        })
    }

    fn resolve(
        &self,
        request: HuggingFaceRepositoryRequest,
    ) -> BoxFuture<'_, Result<HuggingFaceRepositorySnapshot, InventoryError>> {
        Box::pin(refresh_hugging_face_repository(&self.models, request))
    }

    fn configure_credential(
        &self,
        credential: HuggingFaceCredential,
    ) -> BoxFuture<'_, Result<(), InventoryError>> {
        Box::pin(async move {
            self.models.configure_hub_credential(credential.token)?;
            // Search rows hold what this credential could read; the next search reads again.
            self.searches.lock().await.clear();
            Ok(())
        })
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct CachedHuggingFaceRepositorySnapshot {
    captured_at: u64,
    #[serde(default)]
    etag: Option<String>,
    snapshot: HuggingFaceRepositorySnapshot,
}

pub async fn refresh_hugging_face_repository(
    models: &Arc<ManagedModelStore>,
    request: HuggingFaceRepositoryRequest,
) -> Result<HuggingFaceRepositorySnapshot, InventoryError> {
    validate_repository_request(&request)?;
    let cache_key = repository_cache_key(models.client.endpoint(), &request);
    let cached = models
        .cache
        .read_index::<CachedHuggingFaceRepositorySnapshot>(
            ModelIndexKind::HuggingFaceRepositorySnapshot,
            &cache_key,
        );
    refresh_hub_repository_snapshot(
        models,
        &models.http,
        models.client.endpoint(),
        request,
        cache_key,
        cached,
    )
    .await
}

fn validate_repository_request(
    request: &HuggingFaceRepositoryRequest,
) -> Result<(), InventoryError> {
    if !valid_repository(&request.repository) {
        return Err(InventoryError::InvalidRequest(
            "Hugging Face repository must use owner/repository form".to_owned(),
        ));
    }
    if !valid_hub_revision(&request.revision) {
        return Err(InventoryError::InvalidRequest(
            "Hugging Face revision contains unsupported characters".to_owned(),
        ));
    }
    Ok(())
}

fn repository_cache_key(endpoint: &str, request: &HuggingFaceRepositoryRequest) -> String {
    format!("{endpoint}:{}@{}", request.repository, request.revision)
}

pub struct PreparedPreview {
    pub model: ResolvedModel,
    pub repository: String,
    pub commit: String,
    pub components: Vec<ModelComponent>,
    pub headers: Vec<PreparedPreviewHeader>,
    pub artifact_fingerprint: String,
    _workspace: ModelCacheWorkspace,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedPreviewHeader {
    pub path: PathBuf,
    pub digest: String,
}

/// One remote GGUF component's virtual header metadata, backed directly by the content-addressed
/// header cache without materializing temporary files in `.work`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VirtualPreviewHeader {
    pub path: PathBuf,
    pub size_bytes: u64,
    pub digest: String,
}

/// Header-cache-backed assessment material for a Hugging Face repository snapshot selection,
/// requiring zero temporary `.work` files or sparse file writes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VirtualPreviewHeaders {
    pub repository: String,
    pub commit: String,
    pub target_shards: Vec<VirtualPreviewHeader>,
    pub projector: Option<VirtualPreviewHeader>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct CachedArtifact {
    repository: String,
    commit: String,
    primary_gguf: PathBuf,
    components: Vec<CachedComponent>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct CachedComponent {
    component: ModelComponent,
    header_digest: String,
    #[serde(skip)]
    acquired_header: Option<Vec<u8>>,
}

#[derive(Debug, Deserialize)]
struct HubModel {
    #[serde(default)]
    id: Option<String>,
    sha: Option<String>,
    #[serde(default, rename = "lastModified")]
    last_modified: Option<String>,
    #[serde(default)]
    downloads: Option<u64>,
    #[serde(default)]
    likes: Option<u64>,
    #[serde(default)]
    gated: Option<serde_json::Value>,
    #[serde(default)]
    private: Option<bool>,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default, rename = "cardData")]
    card_data: Option<serde_json::Value>,
    #[serde(default)]
    siblings: Vec<HubSibling>,
}

#[derive(Debug, Deserialize)]
struct HubSearchModel {
    id: String,
    sha: Option<String>,
    #[serde(default, rename = "lastModified")]
    last_modified: Option<String>,
    #[serde(default)]
    downloads: Option<u64>,
    #[serde(default)]
    likes: Option<u64>,
    #[serde(default)]
    gated: Option<serde_json::Value>,
    #[serde(default)]
    private: Option<bool>,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    gguf: Option<serde_json::Value>,
    #[serde(default)]
    siblings: Option<Vec<HubSearchSibling>>,
    #[serde(default, rename = "baseModels")]
    base_models: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct HubSearchSibling {
    rfilename: String,
}

impl HubSearchModel {
    fn into_contract(self) -> Option<HuggingFaceModelSearchResult> {
        let architecture = self
            .gguf
            .as_ref()
            .and_then(|gguf| gguf.get("architecture"))
            .and_then(serde_json::Value::as_str)
            .map(ToOwned::to_owned);
        let version_count = self.siblings.as_ref().and_then(|siblings| {
            crate::search_shape::version_count(
                siblings
                    .iter()
                    .map(|sibling| Path::new(&sibling.rfilename))
                    .filter(|path| valid_gguf_path(path)),
            )
        });
        let base = self
            .base_models
            .as_ref()
            .and_then(crate::lineage::hub_base_model);
        let base_repositories = base
            .as_ref()
            .map(|entry| entry.repository.clone())
            .into_iter()
            .collect::<Vec<_>>();
        let developer = crate::model_developers().resolve(DeveloperEvidence {
            repository: Some(&self.id),
            base_repositories: &base_repositories,
            architecture: architecture.as_deref(),
            ..DeveloperEvidence::default()
        });
        Some(HuggingFaceModelSearchResult {
            repository: self.id,
            commit: immutable_commit(self.sha?)?,
            last_modified: self.last_modified,
            downloads: self.downloads,
            likes: self.likes,
            gated: hub_gated(self.gated.as_ref()),
            private: self.private.unwrap_or(false),
            tags: self.tags,
            architecture,
            developer,
            version_count,
            base,
        })
    }
}

impl HubModel {
    fn into_snapshot(
        self,
        requested_repository: String,
        requested_revision: &str,
    ) -> Result<HuggingFaceRepositorySnapshot, InventoryError> {
        if self.siblings.len() > MAX_HUB_SIBLINGS {
            return Err(InventoryError::Integrity(
                "Hugging Face metadata contains too many files".to_owned(),
            ));
        }
        let commit = self.sha.and_then(immutable_commit).ok_or_else(|| {
            InventoryError::Integrity(
                "Hugging Face repository did not resolve to an immutable commit".to_owned(),
            )
        })?;
        validate_snapshot_revision(requested_revision, &commit)
            .map_err(InventoryError::Integrity)?;
        let mut gguf_files = self
            .siblings
            .iter()
            .filter(|sibling| valid_gguf_path(Path::new(&sibling.rfilename)))
            .map(|sibling| {
                let (size_bytes, content) = sibling_identity(sibling)?;
                Ok(HuggingFaceRepositoryFile {
                    path: PathBuf::from(&sibling.rfilename),
                    size_bytes,
                    content,
                })
            })
            .collect::<Result<Vec<_>, InventoryError>>()?;
        gguf_files.sort_by(|left, right| left.path.cmp(&right.path));
        if gguf_files.is_empty() {
            return Err(hub_repository_without_gguf());
        }
        let card = self.card_data.as_ref();
        let license = card
            .and_then(|value| value.get("license"))
            .and_then(serde_json::Value::as_str)
            .map(ToOwned::to_owned)
            .or_else(|| tag_value(&self.tags, "license:"));
        let license_url = card
            .and_then(|value| value.get("license_link"))
            .and_then(serde_json::Value::as_str)
            .map(ToOwned::to_owned);
        let mut base_models = card
            .and_then(|value| value.get("base_model"))
            .map(json_strings)
            .unwrap_or_default();
        if base_models.is_empty() {
            base_models = self
                .tags
                .iter()
                .filter_map(|tag| {
                    tag.strip_prefix("base_model:quantized:")
                        .or_else(|| tag.strip_prefix("base_model:"))
                        .map(ToOwned::to_owned)
                })
                .collect();
        }
        base_models.sort();
        base_models.dedup();
        Ok(HuggingFaceRepositorySnapshot {
            repository: self.id.unwrap_or(requested_repository),
            commit,
            last_modified: self.last_modified,
            downloads: self.downloads,
            likes: self.likes,
            gated: hub_gated(self.gated.as_ref()),
            private: self.private.unwrap_or(false),
            license,
            license_url,
            base_models,
            tags: self.tags,
            gguf_files,
        })
    }
}

#[derive(Debug, Deserialize)]
struct HubSibling {
    rfilename: String,
    size: Option<u64>,
    #[serde(rename = "blobId")]
    blob_id: Option<String>,
    lfs: Option<HubLfs>,
}

#[derive(Debug, Deserialize)]
struct HubLfs {
    sha256: String,
    size: u64,
}

enum HubModelFetch {
    NotModified,
    Modified {
        model: HubModel,
        etag: Option<String>,
    },
}

async fn refresh_hub_repository_snapshot(
    models: &ManagedModelStore,
    http: &reqwest::Client,
    endpoint: &str,
    request: HuggingFaceRepositoryRequest,
    cache_key: String,
    cached: Option<CachedHuggingFaceRepositorySnapshot>,
) -> Result<HuggingFaceRepositorySnapshot, InventoryError> {
    let fetched = fetch_hub_model(
        http,
        models.hub_token().as_deref(),
        endpoint,
        &request.repository,
        request.revision.as_str(),
        cached.as_ref().and_then(|cached| cached.etag.as_deref()),
    )
    .await?;
    let (snapshot, etag) = match fetched {
        HubModelFetch::NotModified => {
            let cached = cached.ok_or_else(|| {
                InventoryError::Upstream(
                    "Hugging Face returned not modified without cached metadata".to_owned(),
                )
            })?;
            (cached.snapshot, cached.etag)
        }
        HubModelFetch::Modified { model, etag } => (
            model.into_snapshot(request.repository, request.revision.as_str())?,
            etag,
        ),
    };
    models.cache.write_index(
        ModelIndexKind::HuggingFaceRepositorySnapshot,
        &cache_key,
        &CachedHuggingFaceRepositorySnapshot {
            captured_at: now(),
            etag,
            snapshot: snapshot.clone(),
        },
    );
    Ok(snapshot)
}

async fn fetch_hub_model(
    http: &reqwest::Client,
    token: Option<&str>,
    endpoint: &str,
    repository: &str,
    revision: &str,
    etag: Option<&str>,
) -> Result<HubModelFetch, InventoryError> {
    let url =
        revision_metadata_url(endpoint, repository, revision).map_err(InventoryError::Internal)?;
    let (response, credentialed) = send_with_credential_fallback(token, || {
        let request = http.get(url.clone()).query(&[("blobs", "true")]);
        match etag {
            Some(etag) => request.header(IF_NONE_MATCH, etag),
            None => request,
        }
    })
    .await?;
    if response.status() == reqwest::StatusCode::NOT_MODIFIED {
        return Ok(HubModelFetch::NotModified);
    }
    if matches!(
        response.status(),
        reqwest::StatusCode::UNAUTHORIZED | reqwest::StatusCode::NOT_FOUND
    ) {
        return Err(hub_repository_not_found());
    }
    if let Some(refusal) = classify_hub_response_refusal(&response, credentialed) {
        return Err(hub_refusal_error(refusal));
    }
    if !response.status().is_success() {
        return Err(InventoryError::Upstream(format!(
            "Hugging Face metadata returned HTTP {}",
            response.status()
        )));
    }
    let etag = response
        .headers()
        .get(ETAG)
        .and_then(|value| value.to_str().ok())
        .map(ToOwned::to_owned);
    let model =
        serde_json::from_slice(&bounded_response_bytes(response, MAX_HUB_METADATA_BYTES).await?)
            .map_err(|error| InventoryError::Upstream(error.to_string()))?;
    Ok(HubModelFetch::Modified { model, etag })
}

fn retryable_hub_status(status: reqwest::StatusCode) -> bool {
    status.is_server_error()
}

/// The longest pause a Hub `Retry-After` imposes, and the pause when it names none.
const MAX_RATE_LIMIT_PAUSE: Duration = Duration::from_secs(60);
const DEFAULT_RATE_LIMIT_PAUSE: Duration = Duration::from_secs(30);

/// Until when each host (`host:port`) asked this process to stop sending requests (HTTP 429). A
/// host's rate limit covers every request to it, so no request goes out until it passes.
static HUB_PAUSES: std::sync::LazyLock<std::sync::Mutex<BTreeMap<String, Instant>>> =
    std::sync::LazyLock::new(|| std::sync::Mutex::new(BTreeMap::new()));

fn host_key(url: &reqwest::Url) -> String {
    format!(
        "{}:{}",
        url.host_str().unwrap_or_default(),
        url.port_or_known_default().unwrap_or_default()
    )
}

/// How long `url`'s host has asked this process to wait, if it has.
pub(crate) fn hub_pause(url: &reqwest::Url) -> Option<Duration> {
    let pauses = HUB_PAUSES.lock().ok()?;
    pauses
        .get(&host_key(url))
        .and_then(|until| until.checked_duration_since(Instant::now()))
        .filter(|left| !left.is_zero())
}

fn note_rate_limit(url: &reqwest::Url, response: &reqwest::Response) {
    let pause = response
        .headers()
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.trim().parse::<u64>().ok())
        .map_or(DEFAULT_RATE_LIMIT_PAUSE, Duration::from_secs)
        .min(MAX_RATE_LIMIT_PAUSE);
    if let Ok(mut pauses) = HUB_PAUSES.lock() {
        pauses.insert(host_key(url), Instant::now() + pause);
    }
}

pub(crate) fn hub_rate_limited(left: Duration) -> InventoryError {
    InventoryError::ModelOperation {
        code: "hugging_face_rate_limited".to_owned(),
        message: format!(
            "Hugging Face is limiting requests from this computer. Try again in {} seconds, or sign in to Hugging Face for a higher limit.",
            left.as_secs().max(1)
        ),
        retryable: true,
    }
}

pub(crate) fn hub_proxy_auth_required() -> InventoryError {
    InventoryError::ModelOperation {
        code: "proxy_authentication_required".to_owned(),
        message: "Proxy authentication required. Check your system proxy credentials or HTTP_PROXY / HTTPS_PROXY settings, then try again.".to_owned(),
        retryable: false,
    }
}

/// One Hub request, retried on server failures. A rate limit (HTTP 429) is never retried: it
/// pauses every request to that host for its `Retry-After` (at most a minute), and a request
/// during a pause fails at once without being sent. Proxy authentication failures (HTTP 407) also
/// fail immediately without retrying.
pub(crate) async fn send_hub_request(
    mut request: impl FnMut() -> reqwest::RequestBuilder,
) -> Result<reqwest::Response, InventoryError> {
    let mut last_failure = None;
    for attempt in 0..HUB_REQUEST_ATTEMPTS {
        let (client, built) = request().build_split();
        let built = built.map_err(|error| InventoryError::Internal(error.to_string()))?;
        let url = built.url().clone();
        if let Some(left) = hub_pause(&url) {
            return Err(hub_rate_limited(left));
        }
        match client.execute(built).await {
            Ok(response) if response.status() == reqwest::StatusCode::TOO_MANY_REQUESTS => {
                note_rate_limit(&url, &response);
                return Ok(response);
            }
            Ok(response)
                if response.status() == reqwest::StatusCode::PROXY_AUTHENTICATION_REQUIRED =>
            {
                return Err(hub_proxy_auth_required());
            }
            Ok(response)
                if retryable_hub_status(response.status())
                    && attempt + 1 < HUB_REQUEST_ATTEMPTS =>
            {
                last_failure = Some(format!("HTTP {}", response.status()));
            }
            Ok(response) => return Ok(response),
            Err(error) if is_proxy_auth_reqwest_error(&error) => {
                return Err(hub_proxy_auth_required());
            }
            Err(error) if attempt + 1 < HUB_REQUEST_ATTEMPTS => {
                last_failure = Some(error_chain(&error));
            }
            Err(error) => return Err(InventoryError::Upstream(error_chain(&error))),
        }
        let multiplier = u32::try_from(attempt + 1).unwrap_or(u32::MAX);
        tokio::time::sleep(HUB_RETRY_BASE_DELAY.saturating_mul(multiplier)).await;
    }
    Err(InventoryError::Upstream(last_failure.unwrap_or_else(
        || "Hugging Face request failed".to_owned(),
    )))
}

fn immutable_commit(value: String) -> Option<String> {
    ((40..=64).contains(&value.len())
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)))
    .then_some(value)
}

fn validate_snapshot_revision(requested: &str, commit: &str) -> Result<(), String> {
    if immutable_commit(requested.to_owned()).is_some() {
        require_requested_revision(requested, Some(commit))?;
    }
    Ok(())
}

fn hub_gated(value: Option<&serde_json::Value>) -> bool {
    value.is_some_and(|value| {
        !matches!(
            value,
            serde_json::Value::Bool(false) | serde_json::Value::Null
        )
    })
}

fn tag_value(tags: &[String], prefix: &str) -> Option<String> {
    tags.iter()
        .find_map(|tag| tag.strip_prefix(prefix).map(ToOwned::to_owned))
}

fn json_strings(value: &serde_json::Value) -> Vec<String> {
    match value {
        serde_json::Value::String(value) => vec![value.clone()],
        serde_json::Value::Array(values) => values
            .iter()
            .filter_map(serde_json::Value::as_str)
            .map(ToOwned::to_owned)
            .collect(),
        _ => Vec::new(),
    }
}

struct SelectedComponent<'a> {
    sibling: &'a HubSibling,
    role: ComponentRole,
    shard_index: Option<u32>,
    relationship: Option<ComponentRelationship>,
}

impl ManagedModelStore {
    fn cached_preview_artifact(&self, source: &ModelPreviewSource) -> Option<CachedArtifact> {
        let evidence = serde_json::to_string(source).ok()?;
        self.cache
            .read_index::<CachedArtifact>(ModelIndexKind::Artifact, &evidence)
            .filter(|artifact| artifact_matches_source(artifact, source))
    }

    pub async fn prepare_preview(
        &self,
        source: &ModelPreviewSource,
    ) -> Result<PreparedPreview, InventoryError> {
        let artifact = self.preview_artifact(source).await?;
        self.materialize_preview(artifact)
    }

    /// Resolve the explicit ordered shard paths for `primary` inside `snapshot` using GGUF split
    /// header metadata (`split.no`, `split.count`, `split.tensors.count`) as the single authority.
    pub async fn resolve_snapshot_shards(
        &self,
        snapshot: &HuggingFaceRepositorySnapshot,
        primary: &Path,
    ) -> Result<Vec<PathBuf>, InventoryError> {
        Box::pin(self.resolve_snapshot_shards_with_shared(snapshot, primary, &[])).await
    }

    /// Resolve the explicit ordered shard paths for `primary` inside `snapshot`, using any
    /// explicitly declared `shared_shards` to disambiguate shared split slots (for example an
    /// n-gram table published in multiple precisions).
    pub async fn resolve_snapshot_shards_with_shared(
        &self,
        snapshot: &HuggingFaceRepositorySnapshot,
        primary: &Path,
        shared_shards: &[PathBuf],
    ) -> Result<Vec<PathBuf>, InventoryError> {
        let mut declared = Vec::with_capacity(shared_shards.len());
        for path in shared_shards {
            let Some(file) = snapshot.gguf_files.iter().find(|file| file.path == *path) else {
                return Err(InventoryError::Integrity(format!(
                    "declared shared shard {} does not exist in {}",
                    path.display(),
                    snapshot.repository
                )));
            };
            declared.push(crate::candidate_files::CandidateGguf {
                path: file.path.clone(),
                size_bytes: file.size_bytes,
            });
        }
        let files = snapshot
            .gguf_files
            .iter()
            .map(|file| crate::candidate_files::CandidateGguf {
                path: file.path.clone(),
                size_bytes: file.size_bytes,
            })
            .collect::<Vec<_>>();
        let partitioned = crate::candidate_files::partition_ggufs(&files);
        if let Some(group) = partitioned
            .complete_splits
            .iter()
            .find(|group| group.primary().path == primary)
        {
            if !declared.is_empty() {
                return Err(InventoryError::Integrity(format!(
                    "preview GGUF {} already has a complete split set in {}, so declared shared shards are unused",
                    primary.display(),
                    snapshot.repository
                )));
            }
            return Ok(group.files.iter().map(|file| file.path.clone()).collect());
        }
        if partitioned.unstemmed.iter().any(|file| file.path == primary) {
            if !declared.is_empty() {
                return Err(InventoryError::Integrity(format!(
                    "preview GGUF {} is not a split GGUF in {}, so declared shared shards are unused",
                    primary.display(),
                    snapshot.repository
                )));
            }
            return Ok(vec![primary.to_path_buf()]);
        }
        Box::pin(self.complete_snapshot_shards(snapshot, primary, partitioned, declared)).await
    }

    async fn complete_snapshot_shards(
        &self,
        snapshot: &HuggingFaceRepositorySnapshot,
        primary: &Path,
        partitioned: crate::candidate_files::PartitionedGgufs,
        declared: Vec<crate::candidate_files::CandidateGguf>,
    ) -> Result<Vec<PathBuf>, InventoryError> {
        let Some(incomplete) = partitioned
            .incomplete_splits
            .iter()
            .find(|set| set.present.get(&1).is_some_and(|file| file.path == primary))
        else {
            return Err(InventoryError::Integrity(format!(
                "preview GGUF {} does not exist in the repository snapshot",
                primary.display()
            )));
        };
        let missing_slots = (incomplete.total as usize).saturating_sub(incomplete.present.len());
        let mut to_inspect = std::collections::BTreeSet::new();
        if let Some(probe) = incomplete.probe_shard() {
            to_inspect.insert(probe.path.clone());
        }
        for file in &declared {
            to_inspect.insert(file.path.clone());
        }
        if declared.len() < missing_slots {
            for file in &partitioned.unstemmed {
                to_inspect.insert(file.path.clone());
            }
        }
        let fetched = futures_util::stream::iter(to_inspect)
            .map(|path| async move {
                let Some(file) = snapshot.gguf_files.iter().find(|file| file.path == path) else {
                    return Ok::<_, InventoryError>((path, None));
                };
                let header = self
                    .hugging_face_gguf_header(&snapshot.repository, &snapshot.commit, file, &[])
                    .await?;
                let split = crate::gguf::known_tensors(magnitude_artifacts::gguf::read_header(
                    header.bytes,
                ))
                .ok()
                .and_then(|directory| crate::candidate_files::SplitMetadata::of(&directory));
                Ok((path, split))
            })
            .buffer_unordered(6)
            .collect::<Vec<_>>()
            .await;
        let mut headers = std::collections::BTreeMap::new();
        for item in fetched {
            let (path, split) = item?;
            headers.insert(path, split);
        }
        let stray_later_shards = partitioned
            .unstemmed
            .iter()
            .filter_map(|file| {
                let meta = headers.get(&file.path).copied().flatten()?;
                (meta.index > 0).then(|| (file.clone(), meta))
            })
            .collect::<Vec<_>>();
        crate::candidate_files::complete_split_with_declared(
            incomplete,
            &declared,
            &stray_later_shards,
            &headers,
        )
        .map(|group| group.files.into_iter().map(|file| file.path).collect())
        .map_err(|detail| {
            InventoryError::Integrity(format!(
                "preview GGUF {} in {}: {detail}",
                primary.display(),
                snapshot.repository
            ))
        })
    }

    /// Write `artifact`'s exact header, every shard's of a split GGUF, each extended sparsely
    /// to its file's size, under `root` at `<repository>/<revision>/<path>`, read as a preview
    /// of its pinned source reads it (from the derived cache when it holds it).
    pub async fn export_artifact_header(
        &self,
        artifact: &ArtifactHeader,
        root: &Path,
    ) -> Result<(), InventoryError> {
        let shards = crate::candidate_files::split_set(&artifact.path.to_string_lossy())
            .into_iter()
            .map(PathBuf::from)
            .collect();
        let source = ModelPreviewSource {
            repository: artifact.repository.clone(),
            revision: artifact.revision.clone(),
            shards,
            additional_components: Vec::new(),
        };
        let cached = self.preview_artifact(&source).await?;
        for component in &cached.components {
            let header = self
                .cache
                .read_header(&component.header_digest)
                .or_else(|| component.acquired_header.clone())
                .ok_or_else(|| InventoryError::Internal("preview header cache miss".to_owned()))?;
            write_header_file(
                &header,
                component.component.size_bytes,
                &artifact.component_file(root, &component.component.path),
            )?;
        }
        Ok(())
    }

    /// The preview artifact of `source`: its components and their header digests, from the
    /// derived cache when it holds every header, else fetched and cached.
    async fn preview_artifact(
        &self,
        source: &ModelPreviewSource,
    ) -> Result<CachedArtifact, InventoryError> {
        validate_source(source)?;
        let evidence = serde_json::to_string(source)
            .map_err(|error| InventoryError::Internal(error.to_string()))?;
        let cached = self.cached_preview_artifact(source).filter(|artifact| {
            artifact
                .components
                .iter()
                .all(|component| self.cache.has_header(&component.header_digest))
        });
        Ok(match cached {
            Some(artifact) => artifact,
            None => {
                let artifact = self.acquire_preview_artifact(source).await?;
                self.cache
                    .write_index(ModelIndexKind::Artifact, &evidence, &artifact);
                artifact
            }
        })
    }

    /// Ensures every header named by `source` in `snapshot` is stored in the deduplicated header
    /// cache and returns virtual component metadata without materializing `.work` sparse files or
    /// running local file inspection.
    pub async fn prepare_preview_headers_from_repository_snapshot(
        &self,
        source: &ModelPreviewSource,
        snapshot: &HuggingFaceRepositorySnapshot,
    ) -> Result<VirtualPreviewHeaders, InventoryError> {
        validate_source(source)?;
        if snapshot.repository != source.repository || snapshot.commit != source.revision {
            return Err(InventoryError::Integrity(
                "repository snapshot does not match the preview source".to_owned(),
            ));
        }
        let selected = select_repository_snapshot_components(&snapshot.gguf_files, source)?;
        let fetched = futures_util::stream::iter(selected.into_iter().enumerate())
            .map(|(index, component)| async move {
                let file = HuggingFaceRepositoryFile {
                    path: component.path.clone(),
                    size_bytes: component.size_bytes,
                    content: component.content.clone(),
                };
                let digest = self
                    .ensure_hugging_face_gguf_header(&source.repository, &snapshot.commit, &file)
                    .await?;
                Ok::<_, InventoryError>((
                    index,
                    component.role,
                    VirtualPreviewHeader {
                        path: component.path,
                        size_bytes: component.size_bytes,
                        digest,
                    },
                ))
            })
            .buffer_unordered(6)
            .collect::<Vec<_>>()
            .await;
        let mut components = fetched
            .into_iter()
            .collect::<Result<Vec<_>, InventoryError>>()?;
        components.sort_by_key(|(index, _, _)| *index);
        let mut target_shards = Vec::new();
        let mut projector = None;
        for (_, role, header) in components {
            match role {
                ComponentRole::Weights | ComponentRole::Shard | ComponentRole::Draft => {
                    target_shards.push(header);
                }
                ComponentRole::Projector => {
                    if projector.is_some() {
                        return Err(InventoryError::InvalidRequest(
                            "model resolves more than one projector".to_owned(),
                        ));
                    }
                    projector = Some(header);
                }
                ComponentRole::Mtp | ComponentRole::Auxiliary => {}
            }
        }
        if target_shards.is_empty() {
            return Err(InventoryError::NotReady(
                "model has no runnable weights".to_owned(),
            ));
        }
        Ok(VirtualPreviewHeaders {
            repository: source.repository.clone(),
            commit: snapshot.commit.clone(),
            target_shards,
            projector,
        })
    }

    pub async fn prepare_preview_from_repository_snapshot(
        &self,
        source: &ModelPreviewSource,
        snapshot: &HuggingFaceRepositorySnapshot,
    ) -> Result<PreparedPreview, InventoryError> {
        validate_source(source)?;
        if snapshot.repository != source.repository || snapshot.commit != source.revision {
            return Err(InventoryError::Integrity(
                "repository snapshot does not match the preview source".to_owned(),
            ));
        }
        // A gated or private repository's saved read is served only to the credential that made it.
        let evidence = serde_json::to_string(source)
            .map_err(|error| InventoryError::Internal(error.to_string()))?
            + &self.restricted_access_scope(snapshot.gated || snapshot.private);
        let cached = self
            .cache
            .read_index::<CachedArtifact>(ModelIndexKind::Artifact, &evidence)
            .filter(|artifact| artifact_matches_source(artifact, source))
            .filter(|artifact| {
                artifact
                    .components
                    .iter()
                    .all(|component| self.cache.has_header(&component.header_digest))
            });
        let artifact = match cached {
            Some(artifact) => artifact,
            None => {
                let artifact = self
                    .acquire_preview_artifact_from_repository_snapshot(source, snapshot)
                    .await?;
                self.cache
                    .write_index(ModelIndexKind::Artifact, &evidence, &artifact);
                artifact
            }
        };
        let store = self.clone();
        magnitude_service_utils::blocking::run(move || store.materialize_preview(artifact))
            .await
    }

    async fn acquire_preview_artifact(
        &self,
        source: &ModelPreviewSource,
    ) -> Result<CachedArtifact, InventoryError> {
        let metadata = fetch_hub_model(
            &self.http,
            self.hub_token().as_deref(),
            self.client.endpoint(),
            &source.repository,
            &source.revision,
            None,
        )
        .await?;
        let HubModelFetch::Modified {
            model: metadata, ..
        } = metadata
        else {
            return Err(InventoryError::Upstream(
                "Hugging Face returned not modified without cached metadata".to_owned(),
            ));
        };
        if metadata.siblings.len() > MAX_HUB_SIBLINGS {
            return Err(InventoryError::Integrity(
                "Hugging Face metadata contains too many files".to_owned(),
            ));
        }
        let commit = metadata
            .sha
            .filter(|commit| commit == &source.revision)
            .ok_or_else(|| {
                InventoryError::Integrity(
                    "preview revision did not resolve to the requested immutable commit".to_owned(),
                )
            })?;
        let selected = select_artifact_components(&metadata.siblings, source)?;
        let mut components = Vec::with_capacity(selected.len());
        for selected in selected {
            let sibling = selected.sibling;
            let (size, content) = sibling_identity(sibling)?;
            let component = ModelComponent {
                path: PathBuf::from(&sibling.rfilename),
                role: selected.role,
                size_bytes: size,
                content,
                shard_index: selected.shard_index,
                relationship: selected.relationship,
            };
            let header = fetch_header(
                &self.http,
                self.hub_token().as_deref(),
                self.client.endpoint(),
                &source.repository,
                &commit,
                &component.path,
                size,
                &crate::remote_header::cached_sharing(&self.cache),
            )
            .await?;
            let header_digest = self.write_header(&header);
            components.push(CachedComponent {
                component,
                header_digest,
                acquired_header: Some(header),
            });
        }
        Ok(CachedArtifact {
            repository: source.repository.clone(),
            commit,
            primary_gguf: source.shards[0].clone(),
            components,
        })
    }

    async fn acquire_preview_artifact_from_repository_snapshot(
        &self,
        source: &ModelPreviewSource,
        snapshot: &HuggingFaceRepositorySnapshot,
    ) -> Result<CachedArtifact, InventoryError> {
        let selected = select_repository_snapshot_components(&snapshot.gguf_files, source)?;
        let fetched = futures_util::stream::iter(selected.into_iter().enumerate())
            .map(|(index, component)| async move {
                let header = self
                    .hugging_face_gguf_header(
                        &source.repository,
                        &snapshot.commit,
                        &HuggingFaceRepositoryFile {
                            path: component.path.clone(),
                            size_bytes: component.size_bytes,
                            content: component.content.clone(),
                        },
                        &[],
                    )
                    .await?;
                Ok::<_, InventoryError>((
                    index,
                    CachedComponent {
                        component,
                        header_digest: header.digest,
                        acquired_header: Some(header.bytes),
                    },
                ))
            })
            .buffer_unordered(6)
            .collect::<Vec<_>>()
            .await;
        let mut components = fetched
            .into_iter()
            .collect::<Result<Vec<_>, InventoryError>>()?;
        components.sort_by_key(|(index, _)| *index);
        Ok(CachedArtifact {
            repository: source.repository.clone(),
            commit: snapshot.commit.clone(),
            primary_gguf: source.shards[0].clone(),
            components: components
                .into_iter()
                .map(|(_, component)| component)
                .collect(),
        })
    }

    fn materialize_preview(
        &self,
        artifact: CachedArtifact,
    ) -> Result<PreparedPreview, InventoryError> {
        let workspace = self
            .cache
            .workspace()
            .map_err(|error| InventoryError::Io(error.to_string()))?;
        for cached in &artifact.components {
            let loaded;
            let bytes: &[u8] = match &cached.acquired_header {
                Some(bytes) => bytes,
                None => {
                    loaded = self
                        .cache
                        .read_header(&cached.header_digest)
                        .ok_or_else(|| {
                            InventoryError::Internal("preview header cache miss".to_owned())
                        })?;
                    &loaded
                }
            };
            write_header_file(
                bytes,
                cached.component.size_bytes,
                &workspace.path().join(&cached.component.path),
            )?;
        }
        let components = artifact
            .components
            .iter()
            .map(|component| component.component.clone())
            .collect::<Vec<_>>();
        let content = content_id(&components);
        let source_fingerprint =
            format!("{}:{}:{}", artifact.repository, artifact.commit, content.0);
        let id = InventoryEntryId(format!(
            "mdl_{:x}",
            Sha256::digest(source_fingerprint.as_bytes())
        ));
        let timestamp = now();
        let location = ModelLocation::Directory {
            source_id: "remote_preview".to_owned(),
            root: workspace.path().to_path_buf(),
            components: components.clone(),
            total_bytes: components
                .iter()
                .map(|component| component.size_bytes)
                .fold(0_u64, u64::saturating_add),
            integrity: Integrity::Verified {
                method: "immutable_huggingface_revision_and_header_digest".to_owned(),
            },
        };
        let source = ModelSource::HuggingFace {
            repository: artifact.repository.clone(),
            requested_revision: artifact.commit.clone(),
            commit: artifact.commit.clone(),
            metadata: None,
        };
        let primary = workspace.path().join(&artifact.primary_gguf);
        let model = build_model(
            id,
            content,
            timestamp,
            timestamp,
            source,
            location,
            &primary,
            false,
            &self.cache,
        )?;
        let resolved = ResolvedModel {
            model,
            components: components
                .iter()
                .map(|component| ResolvedComponent {
                    path: workspace.path().join(&component.path),
                    role: component.role.clone(),
                    shard_index: component.shard_index,
                    relationship: component.relationship.clone(),
                })
                .collect(),
        };
        Ok(PreparedPreview {
            model: resolved,
            repository: artifact.repository,
            commit: artifact.commit,
            components,
            headers: artifact
                .components
                .iter()
                .map(|component| PreparedPreviewHeader {
                    path: component.component.path.clone(),
                    digest: component.header_digest.clone(),
                })
                .collect(),
            artifact_fingerprint: source_fingerprint,
            _workspace: workspace,
        })
    }
}

fn validate_source(source: &ModelPreviewSource) -> Result<(), InventoryError> {
    let valid_repository = valid_repository(&source.repository);
    let valid_revision = (40..=64).contains(&source.revision.len())
        && source
            .revision
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte));
    let mut selected_paths = std::collections::BTreeSet::new();
    let valid_shards = !source.shards.is_empty()
        && source.shards.len() <= MAX_MODEL_COMPONENTS as usize
        && source
            .shards
            .iter()
            .all(|path| valid_gguf_path(path) && selected_paths.insert(path));
    let valid_additional = source.shards.len() + source.additional_components.len()
        <= MAX_MODEL_COMPONENTS as usize
        && source.additional_components.iter().all(|component| {
            valid_gguf_path(&component.path)
                && crate::candidate_files::split_shard(&component.path).is_none()
                && selected_paths.insert(&component.path)
        });
    if valid_repository && valid_revision && valid_shards && valid_additional {
        Ok(())
    } else {
        Err(InventoryError::InvalidRequest(
            "preview requires owner/repository, an immutable hexadecimal commit, and unique relative GGUF components with supported execution roles"
                .to_owned(),
        ))
    }
}

fn valid_repository(repository: &str) -> bool {
    let mut parts = repository.split('/');
    parts.next().is_some_and(valid_repository_part)
        && parts.next().is_some_and(valid_repository_part)
        && parts.next().is_none()
}

fn valid_repository_part(part: &str) -> bool {
    !part.is_empty()
        && part != "."
        && part != ".."
        && part
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
}

fn valid_hub_revision(revision: &str) -> bool {
    !revision.is_empty()
        && revision.len() <= 200
        && revision != "."
        && revision != ".."
        && revision
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'/'))
        && revision
            .split('/')
            .all(|part| !part.is_empty() && part != "." && part != "..")
}

fn valid_gguf_path(path: &Path) -> bool {
    !path.as_os_str().is_empty()
        && path.is_relative()
        && path
            .components()
            .all(|component| matches!(component, std::path::Component::Normal(_)))
        && path
            .extension()
            .and_then(|value| value.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("gguf"))
}

fn artifact_matches_source(artifact: &CachedArtifact, source: &ModelPreviewSource) -> bool {
    let Some(primary_gguf) = source.primary_gguf() else {
        return false;
    };
    if artifact.repository != source.repository
        || artifact.commit != source.revision
        || artifact.primary_gguf != primary_gguf
    {
        return false;
    }
    let primary_paths = &source.shards;
    if artifact.components.len() != primary_paths.len() + source.additional_components.len() {
        return false;
    }
    let mut paths = std::collections::BTreeSet::new();
    let structurally_valid = artifact.components.iter().all(|cached| {
        cached.component.size_bytes > 0
            && valid_hex_digest(&cached.header_digest, 64, 64)
            && valid_published_identity(&cached.component.content)
            && paths.insert(&cached.component.path)
    });
    let primary_valid = primary_paths.iter().enumerate().all(|(index, path)| {
        artifact.components.iter().any(|cached| {
            cached.component.path == *path
                && if primary_paths.len() == 1 {
                    cached.component.role == ComponentRole::Weights
                        && cached.component.shard_index.is_none()
                } else {
                    cached.component.role == ComponentRole::Shard
                        && cached.component.shard_index == Some(index as u32 + 1)
                }
        })
    });
    let additional_valid = source.additional_components.iter().all(|expected| {
        artifact.components.iter().any(|cached| {
            cached.component.path == expected.path
                && cached.component.role == expected.role.component_role()
                && cached.component.shard_index.is_none()
                && cached.component.relationship
                    == Some(component_relationship(expected, primary_gguf))
        })
    });
    structurally_valid && primary_valid && additional_valid
}

fn select_artifact_components<'a>(
    siblings: &'a [HubSibling],
    source: &ModelPreviewSource,
) -> Result<Vec<SelectedComponent<'a>>, InventoryError> {
    let primary_gguf = source
        .primary_gguf()
        .ok_or_else(|| InventoryError::InvalidRequest("preview has no shards".to_owned()))?;
    let split = source.shards.len() > 1;
    let mut selected = source
        .shards
        .iter()
        .enumerate()
        .map(|(index, path)| {
            let sibling = siblings
                .iter()
                .find(|sibling| Path::new(&sibling.rfilename) == path)
                .ok_or_else(|| {
                    InventoryError::Integrity(format!("missing preview shard {}", path.display()))
                })?;
            Ok(SelectedComponent {
                sibling,
                role: if split {
                    ComponentRole::Shard
                } else {
                    ComponentRole::Weights
                },
                shard_index: split.then_some(index as u32 + 1),
                relationship: None,
            })
        })
        .collect::<Result<Vec<_>, InventoryError>>()?;
    for additional in &source.additional_components {
        let sibling = siblings
            .iter()
            .find(|sibling| Path::new(&sibling.rfilename) == additional.path)
            .ok_or_else(|| {
                InventoryError::Integrity(format!(
                    "preview component {} does not exist",
                    additional.path.display()
                ))
            })?;
        selected.push(SelectedComponent {
            sibling,
            role: additional.role.component_role(),
            shard_index: None,
            relationship: Some(component_relationship(additional, primary_gguf)),
        });
    }
    if selected.len() > MAX_MODEL_COMPONENTS as usize {
        return Err(InventoryError::Integrity(
            "preview artifact contains too many selected components".to_owned(),
        ));
    }
    Ok(selected)
}

fn select_repository_snapshot_components(
    files: &[HuggingFaceRepositoryFile],
    source: &ModelPreviewSource,
) -> Result<Vec<ModelComponent>, InventoryError> {
    let primary_gguf = source
        .primary_gguf()
        .ok_or_else(|| InventoryError::InvalidRequest("preview has no shards".to_owned()))?;
    let primary_paths = &source.shards;
    let mut selected = primary_paths
        .iter()
        .enumerate()
        .map(|(index, path)| {
            let file = files
                .iter()
                .find(|file| file.path == *path)
                .ok_or_else(|| {
                    InventoryError::Integrity(format!(
                        "preview GGUF {} does not exist in the repository snapshot",
                        path.display()
                    ))
                })?;
            Ok(ModelComponent {
                path: file.path.clone(),
                role: if primary_paths.len() == 1 {
                    ComponentRole::Weights
                } else {
                    ComponentRole::Shard
                },
                size_bytes: file.size_bytes,
                content: file.content.clone(),
                shard_index: (primary_paths.len() > 1).then_some(index as u32 + 1),
                relationship: None,
            })
        })
        .collect::<Result<Vec<_>, InventoryError>>()?;
    for additional in &source.additional_components {
        let file = files
            .iter()
            .find(|file| file.path == additional.path)
            .ok_or_else(|| {
                InventoryError::Integrity(format!(
                    "preview component {} does not exist in the repository snapshot",
                    additional.path.display()
                ))
            })?;
        selected.push(ModelComponent {
            path: file.path.clone(),
            role: additional.role.component_role(),
            size_bytes: file.size_bytes,
            content: file.content.clone(),
            shard_index: None,
            relationship: Some(component_relationship(additional, primary_gguf)),
        });
    }
    if selected.len() > MAX_MODEL_COMPONENTS as usize {
        return Err(InventoryError::Integrity(
            "preview artifact contains too many selected components".to_owned(),
        ));
    }
    Ok(selected)
}

fn component_relationship(
    component: &magnitude_service_contracts::ModelPreviewComponentSource,
    primary: &Path,
) -> ComponentRelationship {
    match &component.role {
        magnitude_service_contracts::ModelPreviewComponentRole::Projector => {
            ComponentRelationship::ProjectorFor {
                projector: component.path.clone(),
                model: primary.to_path_buf(),
            }
        }
        magnitude_service_contracts::ModelPreviewComponentRole::Draft { method } => {
            ComponentRelationship::DraftFor {
                draft: component.path.clone(),
                model: primary.to_path_buf(),
                method: method.clone(),
            }
        }
        magnitude_service_contracts::ModelPreviewComponentRole::Mtp => {
            ComponentRelationship::MtpFor {
                mtp: component.path.clone(),
                model: primary.to_path_buf(),
            }
        }
    }
}

fn sibling_identity(sibling: &HubSibling) -> Result<(u64, ContentIdentity), InventoryError> {
    if let Some(lfs) = sibling.lfs.as_ref() {
        validate_component_size(&sibling.rfilename, lfs.size)?;
        if sibling.size.is_some_and(|size| size != lfs.size)
            || !valid_hex_digest(&lfs.sha256, 64, 64)
        {
            return Err(InventoryError::Integrity(format!(
                "{} has inconsistent LFS identity metadata",
                sibling.rfilename
            )));
        }
        return Ok((
            lfs.size,
            ContentIdentity::Sha256 {
                value: lfs.sha256.to_ascii_lowercase(),
            },
        ));
    }
    let size = sibling.size.ok_or_else(|| {
        InventoryError::Integrity(format!("{} has no published size", sibling.rfilename))
    })?;
    validate_component_size(&sibling.rfilename, size)?;
    let oid = sibling.blob_id.clone().ok_or_else(|| {
        InventoryError::Integrity(format!("{} has no content identity", sibling.rfilename))
    })?;
    if !valid_hex_digest(&oid, 40, 64) {
        return Err(InventoryError::Integrity(format!(
            "{} has an invalid Git object identity",
            sibling.rfilename
        )));
    }
    Ok((size, ContentIdentity::GitOid { value: oid }))
}

fn valid_hex_digest(value: &str, minimum: usize, maximum: usize) -> bool {
    (minimum..=maximum).contains(&value.len())
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn valid_published_identity(identity: &ContentIdentity) -> bool {
    match identity {
        ContentIdentity::Sha256 { value } => valid_hex_digest(value, 64, 64),
        ContentIdentity::GitOid { value } => valid_hex_digest(value, 40, 64),
        _ => false,
    }
}

fn validate_component_size(path: &str, size: u64) -> Result<(), InventoryError> {
    if size == 0 || size > MAX_COMPONENT_LOGICAL_BYTES {
        return Err(InventoryError::Integrity(format!(
            "{path} has an invalid logical size"
        )));
    }
    Ok(())
}

pub(crate) async fn bounded_response_bytes(
    mut response: reqwest::Response,
    maximum_bytes: usize,
) -> Result<Vec<u8>, InventoryError> {
    if response
        .content_length()
        .is_some_and(|length| length > maximum_bytes as u64)
    {
        return Err(InventoryError::Upstream(
            "upstream metadata response exceeds its size bound".to_owned(),
        ));
    }
    let mut bytes = Vec::with_capacity(
        response
            .content_length()
            .and_then(|length| usize::try_from(length).ok())
            .unwrap_or(0),
    );
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|error| InventoryError::Upstream(error.to_string()))?
    {
        if bytes.len().saturating_add(chunk.len()) > maximum_bytes {
            return Err(InventoryError::Upstream(
                "upstream metadata response exceeds its size bound".to_owned(),
            ));
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

/// The Hub URL of one file of a repository at a commit.
pub(crate) fn resolve_url(
    endpoint: &str,
    repository: &str,
    commit: &str,
    path: &Path,
) -> Result<reqwest::Url, InventoryError> {
    let mut url = reqwest::Url::parse(endpoint)
        .map_err(|error| InventoryError::Internal(error.to_string()))?;
    {
        let mut segments = url
            .path_segments_mut()
            .map_err(|()| InventoryError::Internal("invalid hub endpoint".to_owned()))?;
        segments.pop_if_empty();
        for segment in repository.split('/') {
            segments.push(segment);
        }
        segments.push("resolve").push(commit);
        for component in path.components() {
            if let std::path::Component::Normal(segment) = component {
                segments.push(&segment.to_string_lossy());
            }
        }
    }
    Ok(url)
}

/// One remote file read by exact range requests. After the first request it reads from the
/// location the Hub redirected to, without the Hub credential, so later ranges skip the redirect.
#[derive(Clone)]
pub(crate) struct RemoteRanges<'a> {
    http: &'a reqwest::Client,
    token: Option<&'a str>,
    url: reqwest::Url,
    hub_host: Option<String>,
    logical_size: u64,
}

impl<'a> RemoteRanges<'a> {
    pub(crate) fn new(
        http: &'a reqwest::Client,
        token: Option<&'a str>,
        endpoint: &str,
        repository: &str,
        commit: &str,
        path: &Path,
        logical_size: u64,
    ) -> Result<Self, InventoryError> {
        let url = resolve_url(endpoint, repository, commit, path)?;
        Ok(Self {
            http,
            token,
            hub_host: url.host_str().map(ToOwned::to_owned),
            url,
            logical_size,
        })
    }

    /// The file at `url` outside the Hub, read without a credential. Its length is the total of
    /// the server's answer to a one-byte range request.
    pub(crate) async fn open_url(
        http: &'a reqwest::Client,
        url: reqwest::Url,
    ) -> Result<Self, InventoryError> {
        let response =
            send_hub_request(|| http.get(url.clone()).header(RANGE, "bytes=0-0")).await?;
        let logical_size = response
            .headers()
            .get(CONTENT_RANGE)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.strip_prefix("bytes 0-0/"))
            .and_then(|total| total.parse::<u64>().ok())
            .filter(|_| response.status() == reqwest::StatusCode::PARTIAL_CONTENT)
            .ok_or_else(|| {
                InventoryError::Upstream(format!(
                    "{url} did not answer a range request (HTTP {})",
                    response.status()
                ))
            })?;
        Ok(Self {
            http,
            token: None,
            url: response.url().clone(),
            hub_host: None,
            logical_size,
        })
    }

    pub(crate) fn logical_length(&self) -> usize {
        usize::try_from(self.logical_size).unwrap_or(usize::MAX)
    }

    /// Exactly the bytes `start..end` of the file.
    pub(crate) async fn read(
        &mut self,
        start: usize,
        end: usize,
    ) -> Result<Vec<u8>, InventoryError> {
        let range_length = end.saturating_sub(start);
        let expected_start = u64::try_from(start)
            .map_err(|_| InventoryError::Internal("range length overflow".to_owned()))?;
        let expected_length = u64::try_from(range_length)
            .map_err(|_| InventoryError::Internal("range length overflow".to_owned()))?;
        let expected_end = u64::try_from(end)
            .map_err(|_| InventoryError::Internal("range length overflow".to_owned()))?;
        if range_length == 0 || expected_end > self.logical_size {
            return Err(InventoryError::Internal("invalid header range".to_owned()));
        }
        let range = format!("bytes={start}-{}", end - 1);
        let token = self
            .token
            .filter(|_| self.url.host_str() == self.hub_host.as_deref());
        let url = self.url.clone();
        let (mut response, credentialed) = send_with_credential_fallback(token, || {
            self.http.get(url.clone()).header(RANGE, &range)
        })
        .await?;
        if let Some(refusal) = classify_hub_response_refusal(&response, credentialed) {
            return Err(hub_refusal_error(refusal));
        }
        if !response.status().is_success() {
            return Err(InventoryError::Upstream(format!(
                "GGUF header request returned HTTP {}",
                response.status()
            )));
        }
        let complete_response = expected_start == 0
            && expected_end == self.logical_size
            && response.status().as_u16() == 200;
        let valid_partial = response.status().as_u16() == 206
            && response
                .headers()
                .get(CONTENT_RANGE)
                .and_then(|value| value.to_str().ok())
                .is_some_and(|value| {
                    valid_content_range(value, expected_start, expected_end, self.logical_size)
                });
        if !complete_response && !valid_partial {
            return Err(InventoryError::Upstream(
                "GGUF source did not honor the exact bounded range request".to_owned(),
            ));
        }
        if response.content_length() != Some(expected_length) {
            return Err(InventoryError::Upstream(
                "GGUF header response length did not match its content range".to_owned(),
            ));
        }
        self.url = response.url().clone();
        let mut bytes = Vec::with_capacity(range_length);
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|error| InventoryError::Upstream(error.to_string()))?
        {
            if bytes.len().saturating_add(chunk.len()) > range_length {
                return Err(InventoryError::Upstream(
                    "GGUF header response exceeded its requested range".to_owned(),
                ));
            }
            bytes.extend_from_slice(&chunk);
        }
        if bytes.len() != range_length {
            return Err(InventoryError::Upstream(
                "GGUF header response ended before its requested range".to_owned(),
            ));
        }
        Ok(bytes)
    }
}

/// Every byte of a remote GGUF through its aligned tensor-data offset (see `remote_header`),
/// when the engine's parser accepts it.
async fn fetch_header(
    http: &reqwest::Client,
    token: Option<&str>,
    endpoint: &str,
    repository: &str,
    commit: &str,
    path: &Path,
    logical_size: u64,
    sharing: &crate::remote_header::Sharing<'_>,
) -> Result<Vec<u8>, InventoryError> {
    let mut remote = RemoteRanges::new(
        http,
        token,
        endpoint,
        repository,
        commit,
        path,
        logical_size,
    )?;
    let header = crate::remote_header::read_header(&mut remote, &[], sharing).await?;
    match header_verdict(header).await? {
        (header, Ok(())) => Ok(header),
        (_, Err(detail)) => Err(InventoryError::Integrity(detail)),
    }
}

/// A complete header and whether the engine's parser accepts it, or why not.
async fn header_verdict(header: Vec<u8>) -> Result<(Vec<u8>, Result<(), String>), InventoryError> {
    magnitude_service_utils::blocking::run(move || {
        let header = Arc::new(header);
        let verdict = match header_prefix(&header) {
            Ok(HeaderPrefix::Complete(length)) if length >= header.len() => Ok(()),
            Ok(_) => Err("the GGUF header's layout is inconsistent".to_owned()),
            Err(InventoryError::Integrity(detail)) => Err(detail),
            Err(error) => return Err(error),
        };
        // The directory read for the verdict, which shared the bytes, is gone.
        Ok((Arc::unwrap_or_clone(header), verdict))
    })
    .await
}

/// What a GGUF prefix says about its header.
pub(crate) enum HeaderPrefix {
    Complete(usize),
    Truncated,
}

/// The aligned tensor-data offset of a GGUF prefix, `Truncated` when the prefix ends before the
/// header does, or an integrity error when the header itself is invalid: reading further can't
/// change that verdict.
pub(crate) fn header_prefix(prefix: &Arc<Vec<u8>>) -> Result<HeaderPrefix, InventoryError> {
    let parsed = magnitude_artifacts::gguf::read_header(Arc::clone(prefix)).and_then(|directory| {
        directory.require_execution_byte_order()?;
        Ok(directory)
    });
    let directory = match crate::gguf::known_tensors(parsed) {
        Ok(directory) => directory,
        Err(magnitude_artifacts::Error::Truncated { .. }) => return Ok(HeaderPrefix::Truncated),
        Err(error) => return Err(InventoryError::Integrity(error.to_string())),
    };
    usize::try_from(directory.data_offset)
        .map(HeaderPrefix::Complete)
        .map_err(|_| InventoryError::Integrity("GGUF header is too large".to_owned()))
}

/// The aligned tensor-data offset of a GGUF prefix, or an error when the prefix is too short to
/// hold the whole header.
#[cfg(test)]
fn header_length(prefix: &[u8]) -> Result<usize, InventoryError> {
    match header_prefix(&Arc::new(prefix.to_vec()))? {
        HeaderPrefix::Complete(length) => Ok(length),
        HeaderPrefix::Truncated => Err(InventoryError::Integrity(
            "the GGUF prefix ends before its header".to_owned(),
        )),
    }
}

fn valid_content_range(
    value: &str,
    expected_start: u64,
    expected_end: u64,
    logical_size: u64,
) -> bool {
    let Some(value) = value.strip_prefix("bytes ") else {
        return false;
    };
    let Some((range, total)) = value.split_once('/') else {
        return false;
    };
    let Some((start, end)) = range.split_once('-') else {
        return false;
    };
    start.parse::<u64>().ok() == Some(expected_start)
        && end.parse::<u64>().ok() == expected_end.checked_sub(1)
        && total.parse::<u64>().ok() == Some(logical_size)
}

/// A gated or private repository's files refused with 401: no token was presented, or the Hub
/// rejected it even after the anonymous retry. A `GatedRepo` 403 without a token means the same.
pub(crate) fn hub_sign_in_required() -> InventoryError {
    InventoryError::ModelOperation {
        code: "hugging_face_sign_in_required".to_owned(),
        message: "Sign in to Hugging Face to use this model.".to_owned(),
        retryable: false,
    }
}

/// A gated repository's files refused with 403 (`X-Error-Code: GatedRepo`) to a presented token:
/// the account is signed in but hasn't accepted the repository's terms or hasn't been granted
/// access.
pub(crate) fn hub_terms_required() -> InventoryError {
    InventoryError::ModelOperation {
        code: "hugging_face_terms_required".to_owned(),
        message: "Accept this model's terms on Hugging Face, then try again. Some models also need the author's approval.".to_owned(),
        retryable: false,
    }
}

/// A non-gated HTTP 403 refusal from Hugging Face (for example, a regional block carrying
/// `x-error-message: This model is not available in your region.`).
pub(crate) fn hub_access_refused(reason: Option<String>) -> InventoryError {
    InventoryError::ModelOperation {
        code: "hugging_face_access_refused".to_owned(),
        message: hub_forbidden_message(reason.as_deref()),
        retryable: false,
    }
}

pub(crate) fn hub_refusal_error(refusal: HubAccessRefusal) -> InventoryError {
    match refusal {
        HubAccessRefusal::SignInRequired => hub_sign_in_required(),
        HubAccessRefusal::TermsRequired => hub_terms_required(),
        HubAccessRefusal::Forbidden { reason } => hub_access_refused(reason),
    }
}

/// A repository whose metadata the Hub refuses: it doesn't exist, or it's private or gated and this
/// request has no access. The Hub answers an anonymous request for a missing repository with 401,
/// so neither status tells them apart. A gated repository shows its metadata, and its refused files
/// get [`hub_sign_in_required`] or [`hub_terms_required`].
pub(crate) fn hub_repository_not_found() -> InventoryError {
    InventoryError::ModelOperation {
        code: "hugging_face_repository_not_found".to_owned(),
        message: "Repository not found, or it's private or gated. Check the name, or sign in to Hugging Face if you have access.".to_owned(),
        retryable: false,
    }
}

/// A repository whose commit lists no GGUF file (safetensors only, say): nothing in it can be used.
pub(crate) fn hub_repository_without_gguf() -> InventoryError {
    InventoryError::ModelOperation {
        code: "hugging_face_repository_without_gguf".to_owned(),
        message: "This repository has no GGUF files Magnitude can use.".to_owned(),
        retryable: false,
    }
}

/// One Hub request with the configured token as its Bearer credential when there is one, through
/// [`send_hub_request`]. Hugging Face rejects an expired or revoked token outright (401), even for
/// public repositories, so a rejected credential falls back to an anonymous request. Also returns
/// whether the final response answered a request that presented the token.
pub(crate) async fn send_with_credential_fallback(
    token: Option<&str>,
    request: impl Fn() -> reqwest::RequestBuilder,
) -> Result<(reqwest::Response, bool), InventoryError> {
    if let Some(token) = token {
        let response = send_hub_request(|| request().bearer_auth(token)).await?;
        if response.status() != reqwest::StatusCode::UNAUTHORIZED {
            return Ok((response, true));
        }
        tracing::debug!("Hugging Face rejected the configured token; retrying anonymously");
    }
    Ok((send_hub_request(&request).await?, false))
}

/// A Hub metadata GET through [`send_with_credential_fallback`].
pub(crate) async fn send_hub_get(
    http: &reqwest::Client,
    token: Option<&str>,
    url: reqwest::Url,
) -> Result<reqwest::Response, InventoryError> {
    send_with_credential_fallback(token, || http.get(url.clone()))
        .await
        .map(|(response, _)| response)
}

impl ManagedModelStore {
    /// Resolves which repository file each unresolved `hf.co` Ollama pull is, by matching the
    /// pull's SHA-256 against the repository's files, and caches the answer (no match included).
    /// Returns the enabled Ollama locations to rescan when any pull resolved to a file; a pull
    /// whose repository can't be read stays unresolved and is tried again on a later scan.
    pub(crate) async fn resolve_ollama_hub_files(&self) -> BTreeSet<PathBuf> {
        let Ok(configuration) = self.local_models_configuration() else {
            return BTreeSet::new();
        };
        let roots = configuration.roots;
        let cache = self.cache.clone();
        let scanned = roots.clone();
        let unresolved = magnitude_service_utils::blocking::run(move || {
            crate::local_roots::unresolved_ollama_hub_pulls(&scanned, &cache)
        })
        .await;
        let store = Arc::new(self.clone());
        let mut resolved_any = false;
        for (repository, sha256) in unresolved {
            let snapshot = match refresh_hugging_face_repository(
                &store,
                HuggingFaceRepositoryRequest {
                    repository: repository.clone(),
                    revision: "main".to_owned(),
                },
            )
            .await
            {
                Ok(snapshot) => snapshot,
                Err(InventoryError::NotFound(_)) => {
                    crate::local_roots::write_ollama_hub_file(
                        &self.cache,
                        &repository,
                        &sha256,
                        &crate::local_roots::OllamaHubFile { file: None },
                    );
                    continue;
                }
                Err(error) => {
                    tracing::debug!(%error, repository = %repository, "Ollama pull's repository is unavailable");
                    continue;
                }
            };
            let file = snapshot
                .gguf_files
                .iter()
                .find(|file| matches!(&file.content, ContentIdentity::Sha256 { value } if value == &sha256))
                .map(|file| file.path.to_string_lossy().replace('\\', "/"));
            resolved_any |= file.is_some();
            crate::local_roots::write_ollama_hub_file(
                &self.cache,
                &repository,
                &sha256,
                &crate::local_roots::OllamaHubFile { file },
            );
        }
        if !resolved_any {
            return BTreeSet::new();
        }
        roots
            .into_iter()
            .filter(|root| {
                root.enabled
                    && root.kind == magnitude_service_contracts::models::ModelRootKind::Ollama
            })
            .map(|root| crate::identity::stable_path(&root.path))
            .collect()
    }
}

/// A repository snapshot. An immutable commit already cached is served without a request, since
/// its files and lineage can never change; anything else is refreshed.
pub async fn pinned_hugging_face_repository(
    models: &Arc<ManagedModelStore>,
    request: HuggingFaceRepositoryRequest,
) -> Result<HuggingFaceRepositorySnapshot, InventoryError> {
    validate_repository_request(&request)?;
    if immutable_commit(request.revision.clone()).is_some()
        && let Some(cached) = cached_hugging_face_repository(models, &request)
    {
        return Ok(cached);
    }
    refresh_hugging_face_repository(models, request).await
}

/// The repository snapshot last read for `request`, without a request: an immutable commit's
/// own snapshot, or a branch's latest known one.
#[must_use]
pub fn cached_hugging_face_repository(
    models: &ManagedModelStore,
    request: &HuggingFaceRepositoryRequest,
) -> Option<HuggingFaceRepositorySnapshot> {
    validate_repository_request(request).ok()?;
    let cache_key = repository_cache_key(models.client.endpoint(), request);
    models
        .cache
        .read_index::<CachedHuggingFaceRepositorySnapshot>(
            ModelIndexKind::HuggingFaceRepositorySnapshot,
            &cache_key,
        )
        .filter(|cached| {
            immutable_commit(request.revision.clone()).is_none()
                || cached.snapshot.commit == request.revision
        })
        .map(|cached| cached.snapshot)
}

fn classification_evidence(
    digest: &str,
    architectures: &crate::candidate_files::RecognizedArchitectures,
) -> String {
    format!(
        "candidate-classification-v8:{}:{digest}:{}",
        crate::gguf::RULES,
        architectures.key()
    )
}

fn remote_header_evidence(endpoint: &str, repository: &str, commit: &str, path: &Path) -> String {
    format!("{endpoint}:{repository}@{commit}/{}", path.display())
}

/// One remote GGUF header: every byte through the aligned tensor-data offset, and its sha256.
#[derive(Clone, Debug)]
pub struct RemoteGgufHeader {
    pub digest: String,
    pub bytes: Vec<u8>,
}

/// What reading one remote file's header found: its bytes (stored in the header cache by
/// digest), or why the engine can't read it, with the bytes when the header is complete but
/// invalid (a tensor type the engine doesn't know). Both are facts of the immutable file, so
/// neither is fetched again.
#[derive(Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct CachedRemoteGgufHeader {
    content: ContentIdentity,
    header: CachedRemoteHeader,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(tag = "_tag", rename_all = "PascalCase", deny_unknown_fields)]
enum CachedRemoteHeader {
    Read {
        digest: String,
    },
    Unreadable {
        detail: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        digest: Option<String>,
    },
}

impl CachedRemoteHeader {
    fn digest(&self) -> Option<&str> {
        match self {
            Self::Read { digest } => Some(digest),
            Self::Unreadable { digest, .. } => digest.as_deref(),
        }
    }
}

impl ManagedModelStore {
    /// Ensures the header of one file of an immutable repository snapshot is in the deduplicated
    /// header cache and returns its sha256 digest without reassembling the full header bytes on a
    /// cache hit.
    pub async fn ensure_hugging_face_gguf_header(
        &self,
        repository: &str,
        commit: &str,
        file: &HuggingFaceRepositoryFile,
    ) -> Result<String, InventoryError> {
        let store = self.clone();
        let repo = repository.to_owned();
        let rev = commit.to_owned();
        let cached_file = file.clone();
        let cached = magnitude_service_utils::blocking::run(move || {
            match store.cached_hugging_face_header(&repo, &rev, &cached_file) {
                Some(CachedRemoteHeader::Unreadable { detail, .. }) => {
                    Some(Err(InventoryError::Integrity(detail)))
                }
                Some(CachedRemoteHeader::Read { digest }) if store.cache.has_header(&digest) => {
                    Some(Ok(digest))
                }
                _ => None,
            }
        })
        .await;
        if let Some(result) = cached {
            return result;
        }
        self.hugging_face_gguf_header(repository, commit, file, &[])
            .await
            .map(|header| header.digest)
    }

    /// The header of one file of an immutable repository snapshot, fetched by range requests once
    /// and then served from the header cache. `references` are headers of other files of the same
    /// repository, whose large metadata entries (a shared tokenizer) this file's header most
    /// likely holds too (see `remote_header`).
    pub async fn hugging_face_gguf_header(
        &self,
        repository: &str,
        commit: &str,
        file: &HuggingFaceRepositoryFile,
        references: &[&[u8]],
    ) -> Result<RemoteGgufHeader, InventoryError> {
        let evidence =
            remote_header_evidence(self.client.endpoint(), repository, commit, &file.path);
        match self.cached_hugging_face_header(repository, commit, file) {
            Some(CachedRemoteHeader::Unreadable { detail, .. }) => {
                return Err(InventoryError::Integrity(detail));
            }
            Some(CachedRemoteHeader::Read { digest }) => {
                let cache = self.cache.clone();
                let cached = magnitude_service_utils::blocking::run(move || {
                    cache
                        .read_header(&digest)
                        .map(|bytes| RemoteGgufHeader { digest, bytes })
                })
                .await;
                if let Some(cached) = cached {
                    return Ok(cached);
                }
            }
            None => {}
        }
        let token = self.hub_token();
        let mut remote = RemoteRanges::new(
            &self.http,
            token.as_deref(),
            self.client.endpoint(),
            repository,
            commit,
            &file.path,
            file.size_bytes,
        )?;
        // Entries this read fetches because no stored header holds them and no other read is
        // fetching them: claimed until this header is stored below, so reads of the same
        // tokenizer wait and borrow it instead of fetching it too.
        let claims = std::sync::Mutex::new(Vec::new());
        let held = &claims;
        let cache = &self.cache;
        let sharing = move |head: Vec<u8>| -> futures_util::future::BoxFuture<'_, Vec<Vec<u8>>> {
            Box::pin(async move {
                match cache.lend_or_claim(&head).await {
                    crate::header_cache::Lending::Lent(headers) => headers,
                    crate::header_cache::Lending::Claimed(claim) => {
                        if let Ok(mut claims) = held.lock() {
                            claims.push(claim);
                        }
                        Vec::new()
                    }
                }
            })
        };
        let (bytes, verdict) =
            match crate::remote_header::read_header(&mut remote, references, &sharing).await {
                Ok(bytes) => header_verdict(bytes).await?,
                Err(InventoryError::Integrity(detail)) => (Vec::new(), Err(detail)),
                Err(error) => return Err(error),
            };
        let store = self.clone();
        let content = file.content.clone();
        magnitude_service_utils::blocking::run(move || {
            let digest = (!bytes.is_empty()).then(|| store.write_header(&bytes));
            let header = match (&verdict, digest.clone()) {
                (Ok(()), Some(digest)) => CachedRemoteHeader::Read { digest },
                (Ok(()), None) => CachedRemoteHeader::Unreadable {
                    detail: "the GGUF header is empty".to_owned(),
                    digest: None,
                },
                (Err(detail), digest) => CachedRemoteHeader::Unreadable {
                    detail: detail.clone(),
                    digest,
                },
            };
            store.cache.write_index(
                ModelIndexKind::HuggingFaceGgufHeader,
                &evidence,
                &CachedRemoteGgufHeader { content, header },
            );
            match (verdict, digest) {
                (Ok(()), Some(digest)) => Ok(RemoteGgufHeader { digest, bytes }),
                (Ok(()), None) => Err(InventoryError::Integrity(
                    "the GGUF header is empty".to_owned(),
                )),
                (Err(detail), _) => Err(InventoryError::Integrity(detail)),
            }
        })
        .await
    }

    /// Exactly the bytes `range` of the file `path` of `snapshot`, by one range request.
    pub async fn hub_file_range(
        &self,
        snapshot: &HuggingFaceRepositorySnapshot,
        path: &Path,
        range: std::ops::Range<u64>,
    ) -> Result<Vec<u8>, InventoryError> {
        let file = snapshot
            .gguf_files
            .iter()
            .find(|file| file.path == path)
            .ok_or_else(|| {
                InventoryError::NotFound(format!(
                    "{} has no {}",
                    snapshot.repository,
                    path.display()
                ))
            })?;
        let (Ok(start), Ok(end)) = (usize::try_from(range.start), usize::try_from(range.end)) else {
            return Err(InventoryError::Internal(
                "range exceeds the host address range".to_owned(),
            ));
        };
        let token = self.hub_token();
        RemoteRanges::new(
            &self.http,
            token.as_deref(),
            self.client.endpoint(),
            &snapshot.repository,
            &snapshot.commit,
            path,
            file.size_bytes,
        )?
        .read(start, end)
        .await
    }

    /// The cached header of one file of a repository snapshot, readable or not, when it holds
    /// large metadata entries other files of the repository may share: a reference for reading
    /// their headers (see `remote_header`). Nothing is fetched.
    #[must_use]
    pub fn hugging_face_reference_header(
        &self,
        repository: &str,
        commit: &str,
        file: &HuggingFaceRepositoryFile,
    ) -> Option<Vec<u8>> {
        let cached = self.cached_hugging_face_header(repository, commit, file)?;
        let bytes = self.cache.read_header(cached.digest()?)?;
        matches!(
            magnitude_artifacts::gguf::walk(&bytes),
            Ok(magnitude_artifacts::gguf::Walk::Complete(header))
                if header.entries.iter().any(crate::header_cache::shared)
        )
        .then_some(bytes)
    }

    /// Stores a header in the header cache.
    pub(crate) fn write_header(&self, header: &[u8]) -> String {
        self.cache.write_header(header)
    }

    /// Pin the headers installed packages and the release catalog need, as they are now, for
    /// every cache's eviction: at opening and whenever the installed packages change.
    pub(crate) fn pin_headers(&self) {
        self.cache.pin_headers(self.pinned_header_digests());
    }

    /// The headers the header cache never evicts: the release catalog's, and those of every file
    /// of an installed Hugging Face package.
    fn pinned_header_digests(&self) -> BTreeSet<String> {
        let mut pinned = self
            .config
            .catalog_header_digests
            .values()
            .cloned()
            .collect::<BTreeSet<_>>();
        if let Ok(snapshot) = self.installed_packages.read() {
            for record in snapshot.records.values() {
                let package = &record.installed.package;
                let magnitude_service_contracts::models::ModelPackageSource::HuggingFace {
                    repository,
                    revision,
                } = &package.source
                else {
                    continue;
                };
                for file in &package.files {
                    if let Some(digest) = self
                        .cache
                        .read_index::<CachedRemoteGgufHeader>(
                            ModelIndexKind::HuggingFaceGgufHeader,
                            &remote_header_evidence(
                                self.client.endpoint(),
                                repository,
                                revision,
                                &file.path,
                            ),
                        )
                        .and_then(|cached| cached.header.digest().map(ToOwned::to_owned))
                    {
                        pinned.insert(digest);
                    }
                }
            }
        }
        pinned
    }

    /// A local GGUF's facts and classification. Its header is read only when the file changed or
    /// was never classified, and then from the header cache when it holds it; a file read here is
    /// classified from that read.
    pub fn classify_local_gguf(
        &self,
        path: &Path,
        architectures: &crate::candidate_files::RecognizedArchitectures,
    ) -> Result<(crate::gguf::LocalGguf, crate::candidate_files::HeaderClassification), InventoryError>
    {
        let mut classified = None;
        let gguf = crate::inventory::local_gguf_cached(&self.cache, path, |local| {
            self.write_header(&local.header);
            classified = Some(crate::candidate_files::classify(
                &local.directory,
                &local.gguf.inspection,
                architectures,
            ));
        })?;
        let size_bytes = std::fs::metadata(path)
            .map_err(|error| InventoryError::Integrity(format!("{}: {error}", path.display())))?
            .len();
        let evidence = classification_evidence(&gguf.inspection.header_digest, architectures);
        if let Some(classification) = self
            .cache
            .read_index::<crate::candidate_files::HeaderClassification>(
                ModelIndexKind::CandidateClassification,
                &evidence,
            )
        {
            return Ok((gguf, classification.for_file(size_bytes)));
        }
        let classification = match classified {
            Some(classification) => classification,
            None => {
                let header = match self.cache.read_header(&gguf.inspection.header_digest) {
                    Some(header) => header,
                    None => self.local_gguf_header(path)?.1,
                };
                crate::candidate_files::classify_header(header, architectures)?
            }
        };
        self.cache
            .write_index(ModelIndexKind::CandidateClassification, &evidence, &classification);
        Ok((gguf, classification.for_file(size_bytes)))
    }

    /// The header digest and classification of one file of an immutable repository snapshot.
    /// Once classified, a file costs one index read: neither its header nor the network is
    /// touched again.
    pub async fn classify_hugging_face_gguf(
        &self,
        repository: &str,
        commit: &str,
        file: &HuggingFaceRepositoryFile,
        architectures: &crate::candidate_files::RecognizedArchitectures,
        references: &[&[u8]],
    ) -> Result<(String, crate::candidate_files::HeaderClassification), InventoryError> {
        if let Some(classified) =
            self.cached_hugging_face_classification(repository, commit, file, architectures)
        {
            return Ok(classified);
        }
        let header = self
            .hugging_face_gguf_header(repository, commit, file, references)
            .await?;
        let classifier = architectures.clone();
        let classification = magnitude_service_utils::blocking::run(move || {
            crate::candidate_files::classify_header(header.bytes, &classifier)
        })
        .await?;
        self.cache.write_index(
            ModelIndexKind::CandidateClassification,
            &classification_evidence(&header.digest, architectures),
            &classification,
        );
        Ok((header.digest, classification.for_file(file.size_bytes)))
    }

    /// A file's header digest and classification when it was classified before.
    #[must_use]
    pub fn cached_hugging_face_classification(
        &self,
        repository: &str,
        commit: &str,
        file: &HuggingFaceRepositoryFile,
        architectures: &crate::candidate_files::RecognizedArchitectures,
    ) -> Option<(String, crate::candidate_files::HeaderClassification)> {
        let digest = self.cached_hugging_face_header_digest(repository, commit, file)?;
        let classification = self
            .cache
            .read_index::<crate::candidate_files::HeaderClassification>(
                ModelIndexKind::CandidateClassification,
                &classification_evidence(&digest, architectures),
            )?;
        Some((digest, classification.for_file(file.size_bytes)))
    }

    /// The header digest of one readable file of an immutable repository snapshot when its
    /// header was fetched before, without reading the header itself.
    #[must_use]
    pub fn cached_hugging_face_header_digest(
        &self,
        repository: &str,
        commit: &str,
        file: &HuggingFaceRepositoryFile,
    ) -> Option<String> {
        match self.cached_hugging_face_header(repository, commit, file)? {
            CachedRemoteHeader::Read { digest } => Some(digest),
            CachedRemoteHeader::Unreadable { .. } => None,
        }
    }

    fn cached_hugging_face_header(
        &self,
        repository: &str,
        commit: &str,
        file: &HuggingFaceRepositoryFile,
    ) -> Option<CachedRemoteHeader> {
        if let Some(header) = self
            .cache
            .read_index::<CachedRemoteGgufHeader>(
                ModelIndexKind::HuggingFaceGgufHeader,
                &remote_header_evidence(self.client.endpoint(), repository, commit, &file.path),
            )
            .filter(|cached| cached.content == file.content)
            .map(|cached| cached.header)
        {
            return Some(header);
        }
        let sha256 = match &file.content {
            ContentIdentity::Sha256 { value } => Some(value.as_str()),
            _ => None,
        };
        let path_str = file.path.to_string_lossy();
        self.cache
            .lookup_seeded_header(repository, commit, &path_str, sha256)
            .map(|digest| CachedRemoteHeader::Read { digest })
    }

    /// The exact package a repository-snapshot preview describes, identified as the same package
    /// a rescan of its downloaded files produces.
    pub async fn hugging_face_package(
        &self,
        source: &ModelPreviewSource,
        snapshot: &HuggingFaceRepositorySnapshot,
    ) -> Result<(ModelPackage, PreparedPreview), InventoryError> {
        let prepared = self
            .prepare_preview_from_repository_snapshot(source, snapshot)
            .await?;
        let package = crate::package_service::preview_package(&prepared.model)?;
        Ok((package, prepared))
    }

    /// The bytes of a release-catalog package file: its Hub SHA-256 and size, and the header
    /// digest the release catalog records for it, so a copy found anywhere (a folder holds no
    /// Hub SHA-256) is recognised by its header and size as found models recognise it.
    pub(crate) fn catalog_file_content(
        &self,
        sha256: &str,
        size_bytes: u64,
    ) -> crate::DrafterContent {
        crate::DrafterContent {
            header_digest: self.config.catalog_header_digests.get(sha256).cloned(),
            sha256: Some(sha256.to_owned()),
            size_bytes,
        }
    }

    /// Whether an installed package, in any location, another app's included, holds these
    /// drafter bytes.
    #[must_use]
    pub fn has_installed_content(&self, content: &crate::DrafterContent) -> bool {
        self.installed_packages.read().is_ok_and(|snapshot| {
            snapshot
                .records
                .values()
                .any(|record| content.held_by(record))
        })
    }

    /// The installed model, in any location, whose primary weights have these bytes: the `local:`
    /// digest and primary size of a file on disk.
    #[must_use]
    pub fn installed_model_with_content(
        &self,
        local_digest: &str,
        primary_size: u64,
    ) -> Option<ModelId> {
        let snapshot = self.installed_packages.read().ok()?;
        snapshot.records.values().find_map(|record| {
            let primary = record.installed.package.primary_weights()?;
            (primary.size_bytes == primary_size
                && record
                    .primary
                    .as_ref()
                    .and_then(|evidence| evidence.local_digest.as_deref())
                    == Some(local_digest))
            .then(|| record.model_id())
            .flatten()
        })
    }

    /// Whether an installed package, in any location, is exactly `package_id`.
    #[must_use]
    pub fn has_installed_package(
        &self,
        package_id: &magnitude_service_contracts::models::ModelPackageId,
    ) -> bool {
        self.installed_packages.read().is_ok_and(|snapshot| {
            snapshot
                .records
                .values()
                .any(|record| record.installed.package.id == *package_id)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shape [`crate::search_shape::ModelShape::from_header_prefix`] reads from `bytes`.
    fn shape_of(bytes: &[u8]) -> Option<crate::search_shape::ModelShape> {
        crate::search_shape::ModelShape::from_header_prefix(&Arc::new(bytes.to_vec()))
    }
    use std::fs;

    use magnitude_service_contracts::{HuggingFaceRecommendedVersion, LocalDeclaration};
    use magnitude_service_contracts::models::ModelFingerprint;

    #[test]
    fn a_pasted_reference_searches_for_its_repository() {
        for (query, repository) in [
            ("unsloth/Qwen3.5-0.8B-GGUF:Q4_K_M", "unsloth/Qwen3.5-0.8B-GGUF"),
            ("  unsloth/Qwen3.5-0.8B-GGUF:UD-Q4_K_XL ", "unsloth/Qwen3.5-0.8B-GGUF"),
            ("owner/repo/sub/model-Q4_K_M.gguf", "owner/repo"),
            ("hf:owner/repo/model.gguf", "owner/repo"),
            ("hf:owner/repo", "owner/repo"),
            ("owner/repo@main:Q8_0", "owner/repo"),
            ("owner/repo@refs/pr/3:draft/model.gguf", "owner/repo"),
            ("https://huggingface.co/bartowski/Qwen_Qwen3.5-2B-GGUF", "bartowski/qwen_qwen3.5-2b-gguf"),
            ("hf.co/owner/repo/blob/main/model.gguf", "owner/repo"),
        ] {
            assert_eq!(pasted_repository(query).as_deref(), Some(repository), "{query}");
        }
        for query in [
            "owner/repo",
            "Qwen3.5 4B",
            "qwen 3.5:Q4",
            "owner/repo:",
            "owner/repo/notes.txt",
            "../repo:Q4_0",
            "Qwen3.5-4B-DFlash",
        ] {
            assert_eq!(pasted_repository(query), None, "{query}");
        }
    }

    #[test]
    fn hub_coordinates_reject_path_traversal_but_allow_branch_names() {
        assert!(valid_repository("owner/model.gguf"));
        assert!(!valid_repository("../model"));
        assert!(!valid_repository("owner/model/extra"));
        assert!(valid_hub_revision("refs/pr/123"));
        assert!(valid_hub_revision("feature/catalog-v2"));
        assert!(!valid_hub_revision("../main"));
        assert!(!valid_hub_revision("main?blobs=true"));
    }

    #[test]
    fn hub_snapshot_pins_symbolic_revisions_and_preserves_immutable_requests() {
        let commit = "a".repeat(40);
        assert!(validate_snapshot_revision("main", &commit).is_ok());
        assert!(validate_snapshot_revision(&commit, &commit).is_ok());
        assert!(validate_snapshot_revision(&"b".repeat(40), &commit).is_err());
    }

    #[test]
    fn hub_snapshot_keeps_only_identified_gguf_files_and_live_metadata() {
        let snapshot = HubModel {
            id: Some("owner/model-gguf".to_owned()),
            sha: Some("b".repeat(40)),
            last_modified: None,
            downloads: Some(11),
            likes: Some(3),
            gated: Some(serde_json::Value::String("manual".to_owned())),
            private: Some(false),
            tags: vec![
                "gguf".to_owned(),
                "license:apache-2.0".to_owned(),
                "base_model:quantized:owner/base".to_owned(),
            ],
            card_data: Some(serde_json::json!({
                "license": "apache-2.0",
                "license_link": "https://example.invalid/license",
                "base_model": ["owner/base"]
            })),
            siblings: vec![
                HubSibling {
                    rfilename: "model-Q4_K_M.gguf".to_owned(),
                    size: Some(123),
                    blob_id: Some("c".repeat(40)),
                    lfs: Some(HubLfs {
                        sha256: "d".repeat(64),
                        size: 123,
                    }),
                },
                HubSibling {
                    rfilename: "README.md".to_owned(),
                    size: Some(5),
                    blob_id: Some("e".repeat(40)),
                    lfs: None,
                },
            ],
        }
        .into_snapshot("owner/model-gguf".to_owned(), &"b".repeat(40))
        .unwrap();

        assert_eq!(snapshot.commit, "b".repeat(40));
        assert!(snapshot.gated);
        assert_eq!(snapshot.license.as_deref(), Some("apache-2.0"));
        assert_eq!(snapshot.base_models, vec!["owner/base"]);
        assert_eq!(snapshot.gguf_files.len(), 1);
        assert_eq!(snapshot.gguf_files[0].size_bytes, 123);
        assert!(matches!(
            snapshot.gguf_files[0].content,
            ContentIdentity::Sha256 { .. }
        ));
    }

    #[test]
    fn a_repository_without_gguf_files_says_so_in_product_words() {
        let error = HubModel {
            id: Some("meta-llama/Llama-3.2-1B-Instruct".to_owned()),
            sha: Some("b".repeat(40)),
            last_modified: None,
            downloads: None,
            likes: None,
            gated: None,
            private: Some(false),
            tags: Vec::new(),
            card_data: None,
            siblings: vec![HubSibling {
                rfilename: "model.safetensors".to_owned(),
                size: Some(5),
                blob_id: Some("e".repeat(40)),
                lfs: None,
            }],
        }
        .into_snapshot("meta-llama/Llama-3.2-1B-Instruct".to_owned(), &"b".repeat(40))
        .unwrap_err();
        let InventoryError::ModelOperation {
            code,
            message,
            retryable,
        } = error
        else {
            panic!("a repository without GGUFs is a model operation failure: {error:?}");
        };
        assert_eq!(code, "hugging_face_repository_without_gguf");
        assert_eq!(message, "This repository has no GGUF files Magnitude can use.");
        assert!(!retryable);
    }

    #[test]
    fn repository_snapshot_supplies_exact_preview_components_without_metadata_refetch() {
        let source = ModelPreviewSource {
            repository: "owner/model-gguf".to_owned(),
            revision: "a".repeat(40),
            shards: vec![
                PathBuf::from("model-00001-of-00002.gguf"),
                PathBuf::from("model-00002-of-00002.gguf"),
            ],
            additional_components: Vec::new(),
        };
        let files = vec![
            HuggingFaceRepositoryFile {
                path: PathBuf::from("model-00001-of-00002.gguf"),
                size_bytes: 10,
                content: ContentIdentity::Sha256 {
                    value: "b".repeat(64),
                },
            },
            HuggingFaceRepositoryFile {
                path: PathBuf::from("model-00002-of-00002.gguf"),
                size_bytes: 20,
                content: ContentIdentity::Sha256 {
                    value: "c".repeat(64),
                },
            },
        ];

        let selected = select_repository_snapshot_components(&files, &source).unwrap();
        assert_eq!(selected.len(), 2);
        assert_eq!(selected[0].role, ComponentRole::Shard);
        assert_eq!(selected[0].shard_index, Some(1));
        assert_eq!(selected[1].shard_index, Some(2));
        assert_eq!(selected[1].size_bytes, 20);
    }

    fn sibling(path: &str, size: u64) -> HubSibling {
        HubSibling {
            rfilename: path.to_owned(),
            size: Some(size),
            blob_id: Some("a".repeat(40)),
            lfs: None,
        }
    }

    #[test]
    fn source_validation_requires_an_immutable_commit_and_safe_gguf_path() {
        let valid = ModelPreviewSource {
            repository: "owner/repository".to_owned(),
            revision: "a".repeat(40),
            shards: vec![PathBuf::from("models/model.gguf")],
            additional_components: Vec::new(),
        };
        assert!(validate_source(&valid).is_ok());
        assert!(
            validate_source(&ModelPreviewSource {
                revision: "main".to_owned(),
                ..valid.clone()
            })
            .is_err()
        );
        assert!(
            validate_source(&ModelPreviewSource {
                shards: vec![PathBuf::from("../model.gguf")],
                ..valid.clone()
            })
            .is_err()
        );
        assert!(
            validate_source(&ModelPreviewSource {
                shards: Vec::new(),
                ..valid
            })
            .is_err()
        );
    }

    #[tokio::test]
    async fn fresh_preview_survives_an_unusable_persistent_cache() {
        let temporary = tempfile::tempdir().unwrap();
        let store = temporary.path().join("model-store");
        let cache_root = temporary.path().join("cache");
        let mut config =
            crate::inventory::InventoryConfig::with_roots(store.clone(), cache_root.clone())
                .unwrap();
        config.local_models.roots.clear();
        let manager = ManagedModelStore::open_unbounded(config).await.unwrap();
        let _ = fs::remove_dir_all(&cache_root);
        fs::write(&cache_root, b"not a directory").unwrap();

        let mut header = Vec::new();
        header.extend_from_slice(b"GGUF");
        header.extend_from_slice(&3_u32.to_le_bytes());
        header.extend_from_slice(&0_u64.to_le_bytes());
        header.extend_from_slice(&0_u64.to_le_bytes());
        header.resize(32, 0);
        let header_digest = format!("{:x}", Sha256::digest(&header));
        let prepared = manager
            .materialize_preview(CachedArtifact {
                repository: "owner/repository".to_owned(),
                commit: "a".repeat(40),
                primary_gguf: PathBuf::from("model.gguf"),
                components: vec![CachedComponent {
                    component: ModelComponent {
                        path: PathBuf::from("model.gguf"),
                        role: ComponentRole::Weights,
                        size_bytes: header.len() as u64,
                        content: ContentIdentity::Sha256 {
                            value: header_digest.clone(),
                        },
                        shard_index: None,
                        relationship: None,
                    },
                    header_digest,
                    acquired_header: Some(header),
                }],
            })
            .unwrap();
        assert!(matches!(
            prepared.model.model.properties,
            magnitude_service_contracts::InventoryProperties::Inspected { .. }
        ));
    }

    #[test]
    fn sharded_preview_resolves_the_complete_ordered_set() {
        let siblings = vec![
            sibling("weights/model-00002-of-00003.gguf", 2),
            sibling("weights/model-00001-of-00003.gguf", 1),
            sibling("shared-engram.gguf", 3),
            sibling("weights/unrelated.gguf", 4),
        ];
        let source = ModelPreviewSource {
            repository: "owner/repository".to_owned(),
            revision: "a".repeat(40),
            shards: vec![
                PathBuf::from("weights/model-00001-of-00003.gguf"),
                PathBuf::from("weights/model-00002-of-00003.gguf"),
                PathBuf::from("shared-engram.gguf"),
            ],
            additional_components: Vec::new(),
        };
        let selected = select_artifact_components(&siblings, &source).unwrap();
        assert_eq!(
            selected
                .iter()
                .map(|item| (item.sibling.rfilename.as_str(), item.shard_index))
                .collect::<Vec<_>>(),
            vec![
                ("weights/model-00001-of-00003.gguf", Some(1)),
                ("weights/model-00002-of-00003.gguf", Some(2)),
                ("shared-engram.gguf", Some(3)),
            ]
        );

        let incomplete = vec![
            sibling("model-00001-of-00002.gguf", 1),
            sibling("other.gguf", 2),
        ];
        let missing_source = ModelPreviewSource {
            repository: "owner/repository".to_owned(),
            revision: "a".repeat(40),
            shards: vec![
                PathBuf::from("model-00001-of-00002.gguf"),
                PathBuf::from("model-00002-of-00002.gguf"),
            ],
            additional_components: Vec::new(),
        };
        assert!(select_artifact_components(&incomplete, &missing_source).is_err());
    }

    #[test]
    fn preview_selects_explicit_execution_companions_with_typed_relationships() {
        let siblings = vec![
            sibling("model.gguf", 1),
            sibling("projector.gguf", 2),
            sibling("draft.gguf", 3),
        ];
        let source = ModelPreviewSource {
            repository: "owner/repository".to_owned(),
            revision: "a".repeat(40),
            shards: vec![PathBuf::from("model.gguf")],
            additional_components: vec![
                magnitude_service_contracts::ModelPreviewComponentSource {
                    path: PathBuf::from("projector.gguf"),
                    role: magnitude_service_contracts::ModelPreviewComponentRole::Projector,
                },
                magnitude_service_contracts::ModelPreviewComponentSource {
                    path: PathBuf::from("draft.gguf"),
                    role: magnitude_service_contracts::ModelPreviewComponentRole::Draft {
                        method: magnitude_service_contracts::models::SpeculativeMethod::DFlash,
                    },
                },
            ],
        };
        validate_source(&source).unwrap();
        let selected = select_artifact_components(&siblings, &source).unwrap();
        assert_eq!(selected.len(), 3);
        assert_eq!(selected[0].role, ComponentRole::Weights);
        assert!(matches!(
            selected[1].relationship,
            Some(ComponentRelationship::ProjectorFor { .. })
        ));
        assert!(matches!(
            selected[2].relationship,
            Some(ComponentRelationship::DraftFor { .. })
        ));

        let duplicate = ModelPreviewSource {
            additional_components: vec![magnitude_service_contracts::ModelPreviewComponentSource {
                path: PathBuf::from("model.gguf"),
                role: magnitude_service_contracts::ModelPreviewComponentRole::Mtp,
            }],
            ..source
        };
        assert!(validate_source(&duplicate).is_err());
    }

    #[test]
    fn content_identity_prefers_published_lfs_digest() {
        let sibling = HubSibling {
            rfilename: "model.gguf".to_owned(),
            size: Some(42),
            blob_id: Some("git-oid".to_owned()),
            lfs: Some(HubLfs {
                sha256: "a".repeat(64),
                size: 42,
            }),
        };
        assert_eq!(
            sibling_identity(&sibling).unwrap(),
            (
                42,
                ContentIdentity::Sha256 {
                    value: "a".repeat(64)
                }
            )
        );
    }

    #[test]
    fn content_range_must_cover_the_exact_prefix_and_logical_file() {
        assert!(valid_content_range("bytes 0-1023/4096", 0, 1024, 4096));
        assert!(valid_content_range(
            "bytes 1024-2047/4096",
            1024,
            2048,
            4096
        ));
        assert!(!valid_content_range("bytes 1-1024/4096", 0, 1024, 4096));
        assert!(!valid_content_range("bytes 0-1024/4096", 0, 1024, 4096));
        assert!(!valid_content_range("bytes 0-1023/8192", 0, 1024, 4096));
    }

    #[test]
    fn retries_only_server_failures_never_a_rate_limit() {
        assert!(!retryable_hub_status(reqwest::StatusCode::TOO_MANY_REQUESTS));
        assert!(retryable_hub_status(reqwest::StatusCode::BAD_GATEWAY));
        assert!(!retryable_hub_status(reqwest::StatusCode::NOT_FOUND));
        assert!(!retryable_hub_status(reqwest::StatusCode::UNAUTHORIZED));
    }

    #[tokio::test]
    async fn sparse_preview_headers_produce_the_same_properties_as_complete_models() {
        use std::io::Read;

        let inference_root = crate::test_gguf::manifest_dir().join("../..");
        let fixtures = [
            inference_root.join("target/parity-models/tinyllamas/stories15M-q4_0.gguf"),
            inference_root
                .join("target/parity-models/qwen3.6-35b-a3b/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"),
        ];
        let fixtures = fixtures
            .into_iter()
            .filter(|path| path.is_file())
            .collect::<Vec<_>>();
        if fixtures.is_empty() {
            return;
        }

        let temporary = tempfile::tempdir().unwrap();
        let mut config = crate::inventory::InventoryConfig::with_roots(
            temporary.path().join("model-store"),
            temporary.path().join("cache"),
        )
        .unwrap();
        config.local_models.roots.clear();
        let manager = ManagedModelStore::open_unbounded(config).await.unwrap();

        for (index, fixture) in fixtures.into_iter().enumerate() {
            let inspection = crate::gguf::inspect(&fixture).unwrap();
            let mut header = vec![0_u8; usize::try_from(inspection.header_bytes).unwrap()];
            std::fs::File::open(&fixture)
                .unwrap()
                .read_exact(&mut header)
                .unwrap();
            let header_digest = manager.write_header(&header);
            let relative =
                PathBuf::from(fixture.file_name().and_then(|name| name.to_str()).unwrap());
            let preview_component = ModelComponent {
                path: relative.clone(),
                role: ComponentRole::Weights,
                size_bytes: fixture.metadata().unwrap().len(),
                content: ContentIdentity::FileIdentity {
                    value: format!("fixture-{index}"),
                },
                shard_index: None,
                relationship: None,
            };
            let prepared = manager
                .materialize_preview(CachedArtifact {
                    repository: "test/fixtures".to_owned(),
                    commit: format!("{index:040x}"),
                    primary_gguf: relative,
                    components: vec![CachedComponent {
                        component: preview_component.clone(),
                        header_digest,
                        acquired_header: None,
                    }],
                })
                .unwrap();

            let full_component = ModelComponent {
                path: fixture.clone(),
                ..preview_component
            };
            let full = build_model(
                InventoryEntryId(format!("mdl_{index:064x}")),
                content_id(std::slice::from_ref(&full_component)),
                1,
                1,
                ModelSource::Local {
                    declared_by: LocalDeclaration::Discovery,
                },
                ModelLocation::File {
                    path: fixture.clone(),
                    component: full_component,
                    integrity: Integrity::Unverified {
                        reason: "test fixture".to_owned(),
                    },
                },
                &fixture,
                false,
                &manager.cache,
            )
            .unwrap();
            assert_eq!(
                prepared.model.model.properties,
                full.properties,
                "preview metadata diverged for {}",
                fixture.display()
            );
        }
    }

    /// A minimal Hub: search and commit-pinned repository metadata, from a route table.
    fn serve_hub(
        routes: impl Fn(&str, &str) -> Option<serde_json::Value> + Send + Sync + 'static,
    ) -> (String, Arc<std::sync::atomic::AtomicUsize>) {
        use std::io::{BufRead, BufReader, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("hub listener");
        let endpoint = format!("http://{}", listener.local_addr().expect("hub address"));
        let requests = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counted = Arc::clone(&requests);
        let routes = Arc::new(routes);
        std::thread::spawn(move || {
            for connection in listener.incoming() {
                let Ok(mut connection) = connection else {
                    return;
                };
                counted.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let mut reader = BufReader::new(connection.try_clone().expect("stream"));
                let mut request_line = String::new();
                if reader.read_line(&mut request_line).is_err() {
                    continue;
                }
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                }
                let target = request_line
                    .split_whitespace()
                    .nth(1)
                    .unwrap_or("/")
                    .to_owned();
                let (path, query) = target.split_once('?').unwrap_or((&target, ""));
                let (status, body) = match routes(path, query) {
                    Some(body) => ("200 OK", serde_json::to_vec(&body).unwrap()),
                    None => ("404 Not Found", Vec::new()),
                };
                let _ = write!(
                    connection,
                    "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = connection.write_all(&body);
            }
        });
        (endpoint, requests)
    }

    /// A file server that honors exact range requests on files named by their last path segment,
    /// and counts the bytes it sends.
    fn serve_ranges(
        files: Vec<(&'static str, Vec<u8>)>,
    ) -> (
        String,
        Arc<std::sync::atomic::AtomicUsize>,
        Arc<std::sync::atomic::AtomicUsize>,
    ) {
        use std::io::{BufRead, BufReader, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("range listener");
        let endpoint = format!("http://{}", listener.local_addr().expect("range address"));
        let requests = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let sent = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (counted, sent_counted) = (Arc::clone(&requests), Arc::clone(&sent));
        let files = Arc::new(files.into_iter().collect::<BTreeMap<_, _>>());
        std::thread::spawn(move || {
            for connection in listener.incoming() {
                let Ok(mut connection) = connection else {
                    return;
                };
                let (files, counted, sent) = (
                    Arc::clone(&files),
                    Arc::clone(&counted),
                    Arc::clone(&sent_counted),
                );
                std::thread::spawn(move || {
                    counted.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    let mut reader = BufReader::new(connection.try_clone().expect("stream"));
                    let mut request_line = String::new();
                    let _ = reader.read_line(&mut request_line);
                    let name = request_line
                        .split_whitespace()
                        .nth(1)
                        .and_then(|target| target.rsplit('/').next())
                        .unwrap_or_default()
                        .to_owned();
                    let mut range = None;
                    loop {
                        let mut line = String::new();
                        if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                            break;
                        }
                        if let Some((header, value)) = line.split_once(':')
                            && header.eq_ignore_ascii_case("range")
                        {
                            let (start, end) = value
                                .trim()
                                .trim_start_matches("bytes=")
                                .split_once('-')
                                .unwrap();
                            range = Some((
                                start.parse::<usize>().unwrap(),
                                end.parse::<usize>().unwrap(),
                            ));
                        }
                    }
                    let file = &files[name.as_str()];
                    let (start, end) = range.unwrap_or((0, file.len() - 1));
                    let body = &file[start..=end];
                    sent.fetch_add(body.len(), std::sync::atomic::Ordering::SeqCst);
                    let _ = write!(
                        connection,
                        "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {start}-{end}/{}\r\nConnection: close\r\n\r\n",
                        body.len(),
                        file.len()
                    );
                    let _ = connection.write_all(body);
                });
            }
        });
        (endpoint, requests, sent)
    }

    /// A model file with a token list of `tokens` entries (`renamed` replaces the middle one), a
    /// file type and `weights` bytes of tensor data.
    fn model_file(name: &str, tokens: usize, renamed: Option<&str>, file_type: u32) -> Vec<u8> {
        let mut file = crate::test_gguf::gguf_bytes(
            &[
                ("general.architecture", crate::test_gguf::Meta::Str("llama")),
                ("general.name", crate::test_gguf::Meta::Str(name)),
            ],
            &["token_embd.weight"],
        );
        let tensor_data = file.split_off(file.len() - 128);
        let tensor_info_start = file
            .windows(b"token_embd.weight".len())
            .position(|window| window == b"token_embd.weight")
            .unwrap()
            - 8;
        let mut tail = file.split_off(tensor_info_start);
        while tail.last() == Some(&0) {
            tail.pop();
        }
        let mut tokenizer = Vec::new();
        let push_string = |bytes: &mut Vec<u8>, value: &str| {
            bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
            bytes.extend_from_slice(value.as_bytes());
        };
        push_string(&mut tokenizer, "tokenizer.ggml.tokens");
        tokenizer.extend_from_slice(&9_u32.to_le_bytes());
        tokenizer.extend_from_slice(&8_u32.to_le_bytes());
        tokenizer.extend_from_slice(&(tokens as u64).to_le_bytes());
        for token in 0..tokens {
            let value = format!("token-{token:07}");
            push_string(
                &mut tokenizer,
                renamed.filter(|_| token == tokens / 2).unwrap_or(&value),
            );
        }
        push_string(&mut tokenizer, "general.file_type");
        tokenizer.extend_from_slice(&4_u32.to_le_bytes());
        tokenizer.extend_from_slice(&file_type.to_le_bytes());
        file[16..24].copy_from_slice(&4_u64.to_le_bytes());
        file.extend_from_slice(&tokenizer);
        file.extend_from_slice(&tail);
        file.resize(file.len().next_multiple_of(32), 0);
        file.extend_from_slice(&tensor_data);
        file.resize(file.len() + 4 * 1024 * 1024, 0);
        file
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_sibling_header_shares_its_tokenizer_and_a_different_one_is_read_whole() {
        let sibling_file = model_file("Model Q8_0", 150_000, None, 7);
        let same = model_file("Model Q4_K_M", 150_000, None, 15);
        let renamed = model_file("Model Q4_K_M", 150_000, Some("token-RENAMED"), 15);
        let (endpoint, _, sent) = serve_ranges(vec![
            ("sibling.gguf", sibling_file.clone()),
            ("same.gguf", same.clone()),
            ("renamed.gguf", renamed.clone()),
        ]);
        let (_temporary, store) = stub_store(endpoint).await;
        let file = |path: &str, bytes: &[u8]| HuggingFaceRepositoryFile {
            path: PathBuf::from(path),
            size_bytes: bytes.len() as u64,
            content: ContentIdentity::Sha256 {
                value: format!("{:x}", Sha256::digest(bytes)),
            },
        };
        let commit = "a".repeat(40);
        let sibling = store
            .hugging_face_gguf_header(
                "owner/repo",
                &commit,
                &file("sibling.gguf", &sibling_file),
                &[],
            )
            .await
            .unwrap();
        let same_length = header_length(&same).unwrap();
        assert!(same_length > 2 * 1024 * 1024);
        let before = sent.load(std::sync::atomic::Ordering::SeqCst);
        let shared = store
            .hugging_face_gguf_header(
                "owner/repo",
                &commit,
                &file("same.gguf", &same),
                &[&sibling.bytes],
            )
            .await
            .unwrap();
        assert_eq!(
            shared.bytes,
            same[..same_length],
            "the shared header is exactly the file's"
        );
        assert!(
            sent.load(std::sync::atomic::Ordering::SeqCst) - before < 512 * 1024,
            "only the prefix, the verification windows and the remainder are read"
        );
        let different = store
            .hugging_face_gguf_header(
                "owner/repo",
                &commit,
                &file("renamed.gguf", &renamed),
                &[&sibling.bytes],
            )
            .await
            .unwrap();
        assert_eq!(
            different.bytes,
            renamed[..header_length(&renamed).unwrap()],
            "a tokenizer that differs inside a verification window is read from the file"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_header_is_read_in_about_its_own_length_in_two_requests() {
        let description = "x".repeat(3 * 1024 * 1024);
        let mut file = crate::test_gguf::gguf_bytes(
            &[
                ("general.architecture", crate::test_gguf::Meta::Str("llama")),
                (
                    "general.description",
                    crate::test_gguf::Meta::Str(&description),
                ),
            ],
            &["token_embd.weight"],
        );
        file.resize(file.len() + 8 * 1024 * 1024, 0);
        let size = u64::try_from(file.len()).unwrap();
        let (endpoint, requests, sent) = serve_ranges(vec![("model-Q4_K_M.gguf", file.clone())]);
        let header = fetch_header(
            &reqwest::Client::new(),
            None,
            &endpoint,
            "owner/repo",
            &"a".repeat(40),
            Path::new("model-Q4_K_M.gguf"),
            size,
            &crate::remote_header::no_sharing,
        )
        .await
        .unwrap();
        assert!(header.len() > 3 * 1024 * 1024 && file.starts_with(&header));
        assert_eq!(
            requests.load(std::sync::atomic::Ordering::SeqCst),
            2,
            "a probe, then the rest its layout declares"
        );
        assert!(sent.load(std::sync::atomic::Ordering::SeqCst) <= header.len() + 64 * 1024);
    }

    /// A split's metadata-only first shard: no tensors, its header unpadded at the end of the file,
    /// as unsloth's `Qwen3.8-Flash-Next-UD-Q5_K_XL-00001-of-00006.gguf` (10,946,618 bytes) is.
    fn metadata_only_shard(description_bytes: usize) -> Vec<u8> {
        (description_bytes..)
            .map(|length| {
                let description = "x".repeat(length);
                let mut file = crate::test_gguf::gguf_bytes(
                    &[
                        (
                            "general.architecture",
                            crate::test_gguf::Meta::Str("qwen35moe"),
                        ),
                        ("split.count", crate::test_gguf::Meta::U32(6)),
                        (
                            "general.description",
                            crate::test_gguf::Meta::Str(&description),
                        ),
                    ],
                    &[],
                );
                while file.last() == Some(&0) {
                    file.pop();
                }
                file
            })
            .find(|file| file.len() % 32 != 0)
            .unwrap()
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_metadata_only_shard_without_trailing_padding_is_its_whole_header() {
        for description_bytes in [6 * 1024, 10 * 1024 * 1024] {
            let file = metadata_only_shard(description_bytes);
            assert_ne!(
                file.len() % 32,
                0,
                "the file ends before its aligned data offset"
            );
            assert!(
                matches!(
                    header_prefix(&Arc::new(file.clone())),
                    Ok(HeaderPrefix::Complete(length)) if length > file.len()
                )
            );
            let size = u64::try_from(file.len()).unwrap();
            let (endpoint, _, _) = serve_ranges(vec![("model-00001-of-00006.gguf", file.clone())]);
            let header = fetch_header(
                &reqwest::Client::new(),
                None,
                &endpoint,
                "owner/repo",
                &"a".repeat(40),
                Path::new("model-00001-of-00006.gguf"),
                size,
                &crate::remote_header::no_sharing,
            )
            .await
            .unwrap();
            assert_eq!(header, file);
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_header_larger_than_the_probe_by_far_is_read_whole() {
        let description = "x".repeat(40 * 1024 * 1024);
        let mut file = crate::test_gguf::gguf_bytes(
            &[
                ("general.architecture", crate::test_gguf::Meta::Str("llama")),
                (
                    "general.description",
                    crate::test_gguf::Meta::Str(&description),
                ),
            ],
            &["token_embd.weight"],
        );
        let header_end = header_length(&file).unwrap();
        file.resize(file.len() + 1024 * 1024, 0);
        let size = u64::try_from(file.len()).unwrap();
        let (endpoint, _, _) = serve_ranges(vec![("model.gguf", file.clone())]);
        let header = fetch_header(
            &reqwest::Client::new(),
            None,
            &endpoint,
            "owner/repo",
            &"a".repeat(40),
            Path::new("model.gguf"),
            size,
            &crate::remote_header::no_sharing,
        )
        .await
        .unwrap();
        assert_eq!(header, file[..header_end]);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_file_that_ends_inside_its_header_is_reported_as_truncated() {
        let description = "x".repeat(2 * 1024 * 1024);
        let mut file = crate::test_gguf::gguf_bytes(
            &[
                ("general.architecture", crate::test_gguf::Meta::Str("llama")),
                (
                    "general.description",
                    crate::test_gguf::Meta::Str(&description),
                ),
            ],
            &["token_embd.weight"],
        );
        file.truncate(1024 * 1024 + 7);
        let size = u64::try_from(file.len()).unwrap();
        let (endpoint, _, _) = serve_ranges(vec![("model.gguf", file)]);
        let error = fetch_header(
            &reqwest::Client::new(),
            None,
            &endpoint,
            "owner/repo",
            &"a".repeat(40),
            Path::new("model.gguf"),
            size,
            &crate::remote_header::no_sharing,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(&error, InventoryError::Integrity(detail) if detail == "the file ends before its GGUF header does"),
            "{error:?}"
        );
    }

    /// A Hub that answers every request with `status` (and `extra` header lines), recording each
    /// request's `Authorization` header.
    fn serve_refusals(
        status: &'static str,
        extra: &'static str,
    ) -> (String, Arc<std::sync::Mutex<Vec<Option<String>>>>) {
        use std::io::{BufRead, BufReader, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("gated listener");
        let endpoint = format!("http://{}", listener.local_addr().expect("gated address"));
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let recorded = Arc::clone(&seen);
        std::thread::spawn(move || {
            for connection in listener.incoming() {
                let Ok(mut connection) = connection else {
                    return;
                };
                let mut reader = BufReader::new(connection.try_clone().expect("stream"));
                let mut authorization = None;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                    if let Some((name, value)) = line.split_once(':')
                        && name.eq_ignore_ascii_case("authorization")
                    {
                        authorization = Some(value.trim().to_owned());
                    }
                }
                recorded.lock().unwrap().push(authorization);
                let _ = write!(
                    connection,
                    "HTTP/1.1 {status}\r\n{extra}Content-Length: 0\r\nConnection: close\r\n\r\n"
                );
            }
        });
        (endpoint, seen)
    }

    /// 401 means Hugging Face wants a signed-in account: no token was sent, or it rejected the
    /// token even after the anonymous retry. 403 with `X-Error-Code: GatedRepo` means the account
    /// must accept the repository's terms (when a token was sent) or sign in (without one).
    #[tokio::test(flavor = "multi_thread")]
    async fn a_gated_repository_refusing_its_files_asks_to_sign_in_or_accept_its_terms() {
        let bearer = Some("Bearer hf_test".to_owned());
        for (status, extra, token, code, requests) in [
            (
                "401 Unauthorized",
                "",
                None,
                "hugging_face_sign_in_required",
                vec![None],
            ),
            (
                "401 Unauthorized",
                "X-Error-Code: GatedRepo\r\n",
                None,
                "hugging_face_sign_in_required",
                vec![None],
            ),
            (
                "401 Unauthorized",
                "",
                Some("hf_test"),
                "hugging_face_sign_in_required",
                vec![bearer.clone(), None],
            ),
            (
                "403 Forbidden",
                "X-Error-Code: GatedRepo\r\n",
                Some("hf_test"),
                "hugging_face_terms_required",
                vec![bearer.clone()],
            ),
            (
                "403 Forbidden",
                "X-Error-Code: GatedRepo\r\n",
                None,
                "hugging_face_sign_in_required",
                vec![None],
            ),
        ] {
            let (endpoint, seen) = serve_refusals(status, extra);
            let error = fetch_header(
                &reqwest::Client::new(),
                token,
                &endpoint,
                "google/gated-model-GGUF",
                &"a".repeat(40),
                Path::new("model.gguf"),
                1024 * 1024 * 1024,
                &crate::remote_header::no_sharing,
            )
            .await
            .unwrap_err();
            let InventoryError::ModelOperation {
                code: refused,
                message: _,
                retryable,
            } = error
            else {
                panic!("a refused gated file is a model operation failure: {error:?}");
            };
            assert_eq!(refused, code, "{status} with {token:?}");
            assert!(!retryable);
            assert_eq!(*seen.lock().unwrap(), requests, "{status} with {token:?}");
        }
    }

    /// A non-gated 403 (such as a region block returning `x-error-message` with no
    /// `X-Error-Code: GatedRepo`) surfaces the Hub's refusal reason instead of prompting to sign in
    /// or accept terms, both with and without a token.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_non_gated_403_refusal_surfaces_the_hub_message_instead_of_sign_in() {
        let bearer = Some("Bearer hf_test".to_owned());
        for (extra, token, expected_message, requests) in [
            (
                "x-error-message: This model is not available in your region.\r\n",
                None,
                "This model is not available in your region.",
                vec![None],
            ),
            (
                "x-error-message: This model is not available in your region.\r\n",
                Some("hf_test"),
                "This model is not available in your region.",
                vec![bearer.clone()],
            ),
            (
                "",
                None,
                "Hugging Face refused access to this model (HTTP 403).",
                vec![None],
            ),
            (
                "",
                Some("hf_test"),
                "Hugging Face refused access to this model (HTTP 403).",
                vec![bearer.clone()],
            ),
        ] {
            let (endpoint, seen) = serve_refusals("403 Forbidden", extra);
            let error = fetch_header(
                &reqwest::Client::new(),
                token,
                &endpoint,
                "meta-models/Muse-Glimmer-1.5-30B-GGUF",
                &"a".repeat(40),
                Path::new("model.gguf"),
                1024 * 1024 * 1024,
                &crate::remote_header::no_sharing,
            )
            .await
            .unwrap_err();
            let InventoryError::ModelOperation {
                code,
                message,
                retryable,
            } = error
            else {
                panic!("a non-gated 403 refusal is a model operation failure: {error:?}");
            };
            assert_eq!(code, "hugging_face_access_refused", "{extra:?} with {token:?}");
            assert_eq!(message, expected_message, "{extra:?} with {token:?}");
            assert!(!retryable);
            assert_eq!(*seen.lock().unwrap(), requests, "{extra:?} with {token:?}");
        }

        // Metadata endpoints returning a non-gated 403 also surface the Hub refusal message.
        let (endpoint, _) = serve_refusals(
            "403 Forbidden",
            "x-error-message: This model is not available in your region.\r\n",
        );
        let error = match fetch_hub_model(
            &reqwest::Client::new(),
            None,
            &endpoint,
            "meta-models/Muse-Glimmer-1.5-30B-GGUF",
            "main",
            None,
        )
        .await
        {
            Err(error) => error,
            Ok(_) => panic!("403 metadata refusal must fail"),
        };
        assert!(matches!(
            error,
            InventoryError::ModelOperation {
                code,
                message,
                retryable: false,
            } if code == "hugging_face_access_refused"
                && message == "This model is not available in your region."
        ));
    }

    /// The Hub answers an anonymous metadata request for a repository that doesn't exist with 401,
    /// and one with a token with 404; neither confirms the repository exists, so both say it may
    /// be missing, private or gated.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_refused_repository_says_it_may_be_missing_private_or_gated() {
        use std::io::{BufRead, BufReader, Write};
        for status in ["401 Unauthorized", "404 Not Found"] {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("hub listener");
            let endpoint = format!("http://{}", listener.local_addr().expect("hub address"));
            std::thread::spawn(move || {
                for connection in listener.incoming() {
                    let Ok(mut connection) = connection else {
                        return;
                    };
                    let mut reader = BufReader::new(connection.try_clone().expect("stream"));
                    loop {
                        let mut line = String::new();
                        if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                            break;
                        }
                    }
                    let _ = write!(
                        connection,
                        "HTTP/1.1 {status}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    );
                }
            });
            let error = match fetch_hub_model(
                &reqwest::Client::new(),
                None,
                &endpoint,
                "nobody-xyz/does-not-exist-GGUF",
                "main",
                None,
            )
            .await
            {
                Err(error) => error,
                Ok(_) => panic!("{status}: a refused repository fails"),
            };
            let InventoryError::ModelOperation {
                code,
                message,
                retryable,
            } = error
            else {
                panic!("{status}: a refused repository is a model operation failure: {error:?}");
            };
            assert_eq!(code, "hugging_face_repository_not_found", "{status}");
            assert_eq!(
                message,
                "Repository not found, or it's private or gated. Check the name, or sign in to Hugging Face if you have access."
            );
            assert!(!retryable);
        }
    }

    /// The Linux QA lanes saw one inspect pull 446 MB to 1.1 GB for files with invalid headers,
    /// and every retry pull it again. A header proven invalid stops at the probe that
    /// proves it, and the verdict is cached for the immutable file, so a retry fetches nothing.
    #[tokio::test(flavor = "multi_thread")]
    async fn an_unreadable_header_costs_one_probe_once_and_nothing_on_retry() {
        let mut file = crate::test_gguf::gguf_bytes(
            &[("general.architecture", crate::test_gguf::Meta::Str("llama"))],
            &["token_embd.weight"],
        );
        let mut name = ("token_embd.weight".len() as u64).to_le_bytes().to_vec();
        name.extend(b"token_embd.weight");
        let type_at = file
            .windows(name.len())
            .position(|window| window == name)
            .unwrap()
            + name.len();
        // A rank no GGUF tensor has: the header's structure reads to its end, and the parser
        // refuses it.
        file[type_at..type_at + 4].copy_from_slice(&5_u32.to_le_bytes());
        file.resize(file.len() + 256 * 1024 * 1024, 0);
        let (endpoint, _, sent) = serve_ranges(vec![("model-Q4_0_4_4.gguf", file.clone())]);
        let (_temporary, store) = stub_store(endpoint).await;
        let repository_file = HuggingFaceRepositoryFile {
            path: PathBuf::from("model-Q4_0_4_4.gguf"),
            size_bytes: file.len() as u64,
            content: ContentIdentity::Sha256 {
                value: "c".repeat(64),
            },
        };
        let commit = "a".repeat(40);
        for attempt in 0..2 {
            let error = store
                .hugging_face_gguf_header("owner/repo", &commit, &repository_file, &[])
                .await
                .unwrap_err();
            assert!(
                matches!(&error, InventoryError::Integrity(detail) if detail.contains("invalid or duplicate tensor directory entry")),
                "attempt {attempt}: {error:?}"
            );
        }
        assert_eq!(
            sent.load(std::sync::atomic::Ordering::SeqCst),
            crate::remote_header::INITIAL_READ_BYTES,
            "one probe, and nothing on the retry"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn an_invalid_header_stops_the_read_once_its_entries_are_in_hand() {
        let description = "x".repeat(3 * 1024 * 1024);
        let mut file = crate::test_gguf::gguf_bytes(
            &[
                ("general.architecture", crate::test_gguf::Meta::Str("llama")),
                (
                    "general.description",
                    crate::test_gguf::Meta::Str(&description),
                ),
            ],
            &["token_embd.weight"],
        );
        let mut name = ("token_embd.weight".len() as u64).to_le_bytes().to_vec();
        name.extend(b"token_embd.weight");
        let type_at = file
            .windows(name.len())
            .position(|window| window == name)
            .unwrap()
            + name.len();
        // A rank no GGUF tensor has: the header's structure reads to its end, and the parser
        // refuses it.
        file[type_at..type_at + 4].copy_from_slice(&5_u32.to_le_bytes());
        file.resize(file.len() + 64 * 1024 * 1024, 0);
        let size = u64::try_from(file.len()).unwrap();
        let (endpoint, requests, _) = serve_ranges(vec![("model-Q4_0_4_4.gguf", file)]);
        let error = fetch_header(
            &reqwest::Client::new(),
            None,
            &endpoint,
            "owner/repo",
            &"a".repeat(40),
            Path::new("model-Q4_0_4_4.gguf"),
            size,
            &crate::remote_header::no_sharing,
        )
        .await
        .unwrap_err();

        assert!(
            matches!(&error, InventoryError::Integrity(detail) if detail.contains("invalid or duplicate tensor directory entry")),
            "{error:?}"
        );
        assert_eq!(
            requests.load(std::sync::atomic::Ordering::SeqCst),
            2,
            "a truncated probe reads on; an invalid header ends the read"
        );
    }

    /// A configured Hugging Face token is presented as a bearer credential on every Hub request:
    /// search, repository resolution and header reads. Clearing it makes them anonymous.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_configured_token_is_sent_on_search_resolve_and_header_reads_until_cleared() {
        use std::io::{BufRead, BufReader, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("hub listener");
        let endpoint = format!("http://{}", listener.local_addr().expect("hub address"));
        let seen = Arc::new(std::sync::Mutex::new(Vec::<(String, Option<String>)>::new()));
        let recorded = Arc::clone(&seen);
        let commit = "a".repeat(40);
        let metadata = revision_metadata("owner/Repo-GGUF", &commit, &[]);
        std::thread::spawn(move || {
            for connection in listener.incoming() {
                let Ok(mut connection) = connection else {
                    return;
                };
                let mut reader = BufReader::new(connection.try_clone().expect("stream"));
                let mut request_line = String::new();
                if reader.read_line(&mut request_line).is_err() {
                    continue;
                }
                let mut authorization = None;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                    if let Some((name, value)) = line.split_once(':')
                        && name.eq_ignore_ascii_case("authorization")
                    {
                        authorization = Some(value.trim().to_owned());
                    }
                }
                let target = request_line
                    .split_whitespace()
                    .nth(1)
                    .unwrap_or("/")
                    .to_owned();
                let path = target
                    .split_once('?')
                    .map_or(target.as_str(), |(path, _)| path)
                    .to_owned();
                recorded.lock().unwrap().push((path.clone(), authorization));
                let body = if path == "/api/models" {
                    b"[]".to_vec()
                } else if path.starts_with("/api/models/owner/Repo-GGUF/revision/") {
                    serde_json::to_vec(&metadata).unwrap()
                } else {
                    vec![0_u8; 10]
                };
                let _ = write!(
                    connection,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = connection.write_all(&body);
            }
        });
        let temporary = tempfile::tempdir().unwrap();
        let mut config = crate::inventory::InventoryConfig::with_roots(
            temporary.path().join("model-store"),
            temporary.path().join("cache"),
        )
        .unwrap();
        config.local_models.roots.clear();
        config.hub_endpoint = Some(endpoint);
        let store = Arc::new(ManagedModelStore::open_unbounded(config).await.unwrap());

        let discovery = HuggingFaceDiscovery::new(
            Arc::clone(&store),
            RecognizedArchitectures::new(["llama"], ["dflash"]),
            NoRefusals::new(),
            CatalogLineage::new(
                Arc::clone(&store),
                catalog_with_target("catalog/Llama-GGUF", &commit),
            ),
            StubCatalog::empty(),
            NoRecommendations::new(),
        );
        let exercise = || async {
            discovery
                .search(HuggingFaceModelSearchRequest {
                    query: "repo".to_owned(),
                    limit: 5,
                    cursor: None,
                })
                .await
                .expect("search");
            let snapshot = refresh_hugging_face_repository(
                &store,
                HuggingFaceRepositoryRequest {
                    repository: "owner/Repo-GGUF".to_owned(),
                    revision: "main".to_owned(),
                },
            )
            .await
            .expect("resolve");
            let _ = store
                .hugging_face_gguf_header(
                    "owner/Repo-GGUF",
                    &snapshot.commit,
                    &snapshot.gguf_files[0],
                    &[],
                )
                .await;
            std::mem::take(&mut *seen.lock().unwrap())
        };
        let kinds = |seen: &[(String, Option<String>)], predicate: fn(&str) -> bool| {
            seen.iter()
                .filter(|(path, _)| predicate(path))
                .map(|(_, authorization)| authorization.clone())
                .collect::<Vec<_>>()
        };

        discovery
            .configure_credential(HuggingFaceCredential {
                token: Some("hf_test-token".to_owned()),
            })
            .await
            .expect("configure the token");
        assert_eq!(store.hub_token().as_deref(), Some("hf_test-token"));
        let credentialed = exercise().await;
        let bearer = Some("Bearer hf_test-token".to_owned());
        for (kind, requests) in [
            ("search", kinds(&credentialed, |path| path == "/api/models")),
            ("resolve", kinds(&credentialed, |path| path.contains("/revision/"))),
            ("header read", kinds(&credentialed, |path| path.contains("/resolve/"))),
        ] {
            assert!(!requests.is_empty(), "no {kind} request: {credentialed:?}");
            assert!(
                requests
                    .iter()
                    .all(|authorization| *authorization == bearer),
                "{kind}: {credentialed:?}"
            );
        }

        discovery
            .configure_credential(HuggingFaceCredential { token: None })
            .await
            .expect("clear the token");
        assert_eq!(store.hub_token(), None);
        let anonymous = exercise().await;
        for (kind, requests) in [
            ("search", kinds(&anonymous, |path| path == "/api/models")),
            ("resolve", kinds(&anonymous, |path| path.contains("/revision/"))),
        ] {
            assert!(!requests.is_empty(), "no {kind} request: {anonymous:?}");
        }
        assert!(
            anonymous.iter().all(|(_, authorization)| authorization.is_none()),
            "{anonymous:?}"
        );
    }

    #[tokio::test]
    async fn an_empty_token_is_refused_and_clones_share_the_credential() {
        let (_temporary, store) = stub_store("http://127.0.0.1:9".to_owned()).await;
        let clone = (*store).clone();
        assert!(matches!(
            store.configure_hub_credential(Some("  ".to_owned())),
            Err(InventoryError::InvalidRequest(_))
        ));
        store
            .configure_hub_credential(Some("hf_shared".to_owned()))
            .unwrap();
        assert_eq!(clone.hub_token().as_deref(), Some("hf_shared"));
        clone.configure_hub_credential(None).unwrap();
        assert_eq!(store.hub_token(), None);
    }

    /// Signing out, or into another account, must not show a gated or private repository's files
    /// from a read made with another credential, while a public repository's reads stay shared.
    #[tokio::test]
    async fn a_restricted_repository_is_read_again_for_each_credential() {
        let (_temporary, store) = stub_store("http://127.0.0.1:9".to_owned()).await;
        let anonymous = store.restricted_access_scope(true);
        store.configure_hub_credential(Some("hf_first".to_owned())).unwrap();
        let first = store.restricted_access_scope(true);
        assert_eq!(store.restricted_access_scope(false), "");
        store.configure_hub_credential(Some("hf_second".to_owned())).unwrap();
        let second = store.restricted_access_scope(true);
        store.configure_hub_credential(None).unwrap();
        assert_eq!(store.restricted_access_scope(true), anonymous);
        assert_ne!(anonymous, first);
        assert_ne!(first, second);
        assert!(!first.contains("hf_first") && !second.contains("hf_second"));
    }

    async fn stub_store(endpoint: String) -> (tempfile::TempDir, Arc<ManagedModelStore>) {
        let temporary = tempfile::tempdir().unwrap();
        let mut config = crate::inventory::InventoryConfig::with_roots(
            temporary.path().join("model-store"),
            temporary.path().join("cache"),
        )
        .unwrap();
        config.local_models.roots.clear();
        config.hub_endpoint = Some(endpoint);
        let store = Arc::new(ManagedModelStore::open_unbounded(config).await.unwrap());
        (temporary, store)
    }

    fn catalog_with_target(
        repository: &str,
        commit: &str,
    ) -> crate::catalog::RecommendableModelCatalog {
        use crate::catalog::{CatalogBaseId, CatalogQuant, CatalogVariantId, RecommendableModel, RecommendableModelCatalog};
        use magnitude_service_contracts::models::*;
        let package = ModelPackage {
            id: ModelPackageId("package_catalog".to_owned()),
            source: ModelPackageSource::HuggingFace {
                repository: repository.to_owned(),
                revision: commit.to_owned(),
            },
            files: vec![ModelFile {
                id: ModelFileId("file_catalog".to_owned()),
                path: PathBuf::from("llama-Q8_0.gguf"),
                role: ModelFileRole::Weights,
                size_bytes: 1,
                tensor_storage_bytes: None,
                sha256: "a".repeat(64),
            }],
            relationships: Vec::new(),
            properties: ModelPackageProperties {
                format: "gguf".to_owned(),
                quantization: "Q8_0".to_owned(),
                quantization_name: "8-bit".to_owned(),
                architecture: "llama".to_owned(),
                maximum_context_length: Some(8192),
                intrinsic_model_id: None,
                intrinsic_quality_id: None,
            },
        };
        RecommendableModelCatalog {
            models: vec![RecommendableModel {
                model_id: CatalogBaseId::new("llama-test").unwrap(),
                variant_id: CatalogVariantId::new("gguf:q8").unwrap(),
                configuration: ModelServingConfiguration {
                    bundle: ServableModelBundle::Standalone {
                        package,
                        vision: magnitude_service_contracts::models::VisionChoice::Auto,
                    },
                    profile: ServingProfile {
                        context_length: 8192,
                    },
                },
                display_name: "Llama Test".to_owned(),
                variant_label: "Q8".to_owned(),
                description: "A test model".to_owned(),
                release_date: ModelReleaseDate::new("2026-01-01").unwrap(),
                license: "apache-2.0".to_owned(),
                parameterization: ModelParameterization::Dense {
                    total_parameters: 1,
                },
                developer: magnitude_service_contracts::models::ModelDeveloper {
                    lab: magnitude_service_contracts::models::LabId("alibaba".to_owned()),
                    name: "Alibaba".to_owned(),
                    country: "CN".to_owned(),
                },
                intelligence: 1,
                quant: crate::CatalogQuant {
                    repository: "publisher/model-GGUF".to_owned(),
                    name: "Q4_K_M".to_owned(),
                },
                quantization_aware: false,
            }],
            diagnostics: Vec::new(),
        }
    }

    fn revision_metadata(
        repository: &str,
        commit: &str,
        base_models: &[&str],
    ) -> serde_json::Value {
        serde_json::json!({
            "id": repository,
            "sha": commit,
            "tags": ["gguf"],
            "cardData": { "base_model": base_models },
            "siblings": [{
                "rfilename": "llama-Q8_0.gguf",
                "size": 10,
                "lfs": { "sha256": "b".repeat(64), "size": 10 },
            }],
        })
    }

    fn search_hub() -> (String, Arc<std::sync::atomic::AtomicUsize>) {
        serve_hub(|path, query| {
            let result = |id: &str, seed: char, architecture: &str, base: &[&str]| {
                serde_json::json!({
                    "id": id,
                    "sha": seed.to_string().repeat(40),
                    "downloads": 7,
                    "tags": ["gguf"],
                    "gguf": { "architecture": architecture, "total": 8_030_000_000_u64 },
                    "siblings": [{ "rfilename": "model-Q4_K_M.gguf" }],
                    "baseModels": {
                        "relation": "quantized",
                        "models": base.iter().map(|id| serde_json::json!({ "id": id })).collect::<Vec<_>>(),
                    },
                })
            };
            let speculative = |mut result: serde_json::Value| {
                result["tags"] = serde_json::json!(["gguf", "speculative-decoding"]);
                result
            };
            match path {
                "/api/models" if query.contains("search=") => Some(serde_json::json!([
                    result("catalog/Llama-GGUF", 'a', "llama", &["base/Llama"]),
                    result("unsloth/DeepSeek-V4-GGUF", 'f', "deepseek4", &[]),
                    result("someone/Llama-DFlash-GGUF", 'd', "dflash", &["base/Llama"]),
                    speculative(result(
                        "someone/Llama-EAGLE3-GGUF",
                        'b',
                        "eagle3",
                        &["base/Llama"]
                    )),
                    result("someone/Llama-MTP-GGUF", '9', "llama", &[]),
                    result("vision/Llama-Vision-GGUF", 'e', "clip", &[]),
                    result("community/Llama-Finetune-GGUF", 'c', "llama", &["base/Llama"]),
                    result("anonymous/Llama-Uncensored-GGUF", '7', "llama", &[]),
                ])),
                path if path.starts_with("/api/models/catalog/Llama-GGUF/revision/") => Some(
                    revision_metadata("catalog/Llama-GGUF", &"a".repeat(40), &["base/Llama"]),
                ),
                _ => None,
            }
        })
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn search_lists_unknown_architectures_as_unsupported_and_excludes_the_catalog_and_drafter_architectures()
     {
        let (endpoint, _) = search_hub();
        let (_temporary, store) = stub_store(endpoint).await;
        let catalog = catalog_with_target("catalog/Llama-GGUF", &"a".repeat(40));
        let recommended = HuggingFaceRecommendedVersion {
            label: "Q4_K_M".to_owned(),
            model_id: "hf:community/Llama-Finetune-GGUF/model-Q4_K_M.gguf".parse().unwrap(),
            size_bytes: 4_000_000_000,
            download_bytes: 4_000_000_000,
            assessment: magnitude_service_contracts::models::ModelAssessment::Unsupported {
                profile: None,
                reasons: Vec::new(),
                detail: String::new(),
            },
        };
        let discovery = HuggingFaceDiscovery::new(
            Arc::clone(&store),
            RecognizedArchitectures::new(["llama"], ["dflash"]),
            NoRefusals::new(),
            CatalogLineage::new(Arc::clone(&store), catalog),
            StubCatalog::empty(),
            Arc::new(StubRecommendations(crate::search_shape::SearchRecommendation::Version(recommended.clone()))),
        );
        let results = search_checked(
            &discovery,
            HuggingFaceModelSearchRequest {
                query: "llama".to_owned(),
                limit: 10,
                cursor: None,
            },
        )
        .await;
        assert_eq!(
            results
                .results
                .iter()
                .map(|result| result.repository.as_str())
                .collect::<Vec<_>>(),
            [
                "unsloth/DeepSeek-V4-GGUF",
                "someone/Llama-EAGLE3-GGUF",
                "someone/Llama-MTP-GGUF",
                "vision/Llama-Vision-GGUF",
                "community/Llama-Finetune-GGUF",
                "anonymous/Llama-Uncensored-GGUF",
            ],
            "a repository whose name says MTP is a model result: names never decide; a drafter \
             architecture's repository is never a model result, and Hub tags never decide either"
        );
        assert!(
            results.results[2..]
                .iter()
                .all(|result| result.unsupported.is_empty() && result.variant_of.is_none()),
            "declared lineage never makes a result a variant"
        );
        assert_eq!(
            results.results[3].architecture, None,
            "a repository the Hub describes by its projector, whose model file can't be read, is \
             shown without an architecture or a verdict: a projector never stands in for the model"
        );
        assert_eq!(
            results.results[0].unsupported,
            [UnsupportedReason::Known(
                KnownUnsupportedReason::Architecture {
                    architecture: "deepseek4".to_owned()
                }
            )],
            "an unsupported architecture is listed with its reason"
        );
        assert_eq!(
            results.results[1].unsupported,
            [UnsupportedReason::Known(
                KnownUnsupportedReason::Architecture {
                    architecture: "eagle3".to_owned()
                }
            )],
            "a repository tagged for speculative decoding whose header can't be read is judged by \
             the Hub's architecture alone"
        );
        assert_eq!(
            results.results[4].base,
            Some(HuggingFaceModelBase {
                repository: "base/Llama".to_owned(),
                relation: HuggingFaceBaseRelation::Quantized,
            }),
            "a result's base is the Hub's baseModels with its relation"
        );
        assert_eq!(results.results[2].base, None, "baseModels naming no model is no base");
        assert!(
            results.results[2..]
                .iter()
                .all(|result| result.recommended.as_ref() == Some(&recommended)),
            "a supported result carries its repository's recommended version"
        );
        assert!(
            results.results[..2].iter().all(|result| result.recommended.is_none()),
            "an unsupported result is never inspected"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn empty_search_queries_trending_ggufs_and_pasted_catalog_link_is_not_excluded() {
        let seen_queries = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let seen_for_hub = Arc::clone(&seen_queries);
        let (endpoint, _) = serve_hub(move |path, query| {
            if path == "/api/models" {
                seen_for_hub.lock().unwrap().push(query.to_owned());
                return Some(serde_json::json!([
                    {
                        "id": "catalog/Llama-GGUF",
                        "sha": "a".repeat(40),
                        "downloads": 50_000,
                        "tags": ["gguf"],
                        "gguf": { "architecture": "llama", "total": 8_030_000_000_u64 },
                        "siblings": [{ "rfilename": "model-Q4_K_M.gguf" }],
                    },
                    {
                        "id": "community/Hot-Finetune-GGUF",
                        "sha": "b".repeat(40),
                        "downloads": 25_000,
                        "tags": ["gguf"],
                        "gguf": { "architecture": "llama", "total": 8_030_000_000_u64 },
                        "siblings": [{ "rfilename": "model-Q4_K_M.gguf" }],
                    },
                ]));
            }
            None
        });
        let (_temporary, store) = stub_store(endpoint).await;
        let catalog = catalog_with_target("catalog/Llama-GGUF", &"a".repeat(40));
        let discovery = HuggingFaceDiscovery::new(
            Arc::clone(&store),
            RecognizedArchitectures::new(["llama"], []),
            NoRefusals::new(),
            CatalogLineage::new(Arc::clone(&store), catalog),
            StubCatalog::empty(),
            Arc::new(StubRecommendations(crate::search_shape::SearchRecommendation::Unknown)),
        );

        let trending = discovery
            .search(HuggingFaceModelSearchRequest {
                query: "   ".to_owned(),
                limit: 10,
                cursor: None,
            })
            .await
            .expect("empty query trending search");
        assert_eq!(
            trending
                .results
                .iter()
                .map(|result| result.repository.as_str())
                .collect::<Vec<_>>(),
            ["community/Hot-Finetune-GGUF"],
            "trending feed omits catalog repositories already featured in Magnitude Picks"
        );

        let direct = discovery
            .search(HuggingFaceModelSearchRequest {
                query: "https://huggingface.co/catalog/Llama-GGUF".to_owned(),
                limit: 10,
                cursor: None,
            })
            .await
            .expect("pasted catalog URL search");
        assert!(
            direct.results.iter().any(|result| result.repository == "catalog/Llama-GGUF"),
            "explicitly pasted Hugging Face link is never hidden by catalog exclusion"
        );

        let recorded = seen_queries.lock().unwrap().clone();
        assert_eq!(recorded.len(), 2);
        assert!(
            !recorded[0].contains("search=") && recorded[0].contains("sort=trendingScore"),
            "empty query requests trendingScore without search=: {}",
            recorded[0]
        );
        assert!(
            recorded[1].contains("search=catalog%2Fllama-gguf") && recorded[1].contains("sort=downloads"),
            "pasted link searches for the repository sorted by downloads: {}",
            recorded[1]
        );
    }

    /// A listed result with its check, as clients show it: a repository of drafters or projectors
    /// alone is dropped, and the check's architecture and base stand in for what the Hub left out.
    struct Checked {
        repository: String,
        gated: bool,
        architecture: Option<String>,
        base: Option<HuggingFaceModelBase>,
        variant_of: Option<ModelId>,
        unsupported: Vec<UnsupportedReason>,
        recommended: Option<magnitude_service_contracts::HuggingFaceRecommendedVersion>,
    }

    struct CheckedPage {
        results: Vec<Checked>,
    }

    async fn search_checked(discovery: &HuggingFaceDiscovery, request: HuggingFaceModelSearchRequest) -> CheckedPage {
        let listed = discovery.search(request).await.unwrap().results;
        let mut results = Vec::new();
        for result in listed {
            let check = discovery
                .check(HuggingFaceRepositoryCheckRequest {
                    repository: result.repository.clone(),
                    commit: result.commit.clone(),
                    architecture: result.architecture.clone(),
                    restricted: result.gated || result.private,
                    background: false,
                })
                .await
                .unwrap();
            if let HuggingFaceRepositoryCheck::Model { architecture, variant_of, base, unsupported, recommended, .. } = check {
                results.push(Checked {
                    repository: result.repository,
                    gated: result.gated,
                    architecture: architecture.or(result.architecture),
                    base: result.base.or(base),
                    variant_of,
                    unsupported,
                    recommended,
                });
            }
        }
        CheckedPage { results }
    }

    /// Each catalog model's fingerprint, supplied directly.
    struct StubCatalog(Vec<(ModelId, ModelFingerprint)>);

    impl StubCatalog {
        fn empty() -> Arc<dyn CatalogFingerprints> {
            Arc::new(Self(Vec::new()))
        }
    }

    impl CatalogFingerprints for StubCatalog {
        fn catalog_fingerprints(&self) -> BoxFuture<'_, Vec<(ModelId, ModelFingerprint)>> {
            Box::pin(async move { self.0.clone() })
        }
    }

    /// Recommendations of one fixed version for every repository; the inspection that chooses
    /// them is the server's, tested there.
    struct StubRecommendations(crate::search_shape::SearchRecommendation);

    struct NoRecommendations;

    impl NoRecommendations {
        fn new() -> Arc<dyn RecommendedVersions> {
            Arc::new(StubRecommendations(crate::search_shape::SearchRecommendation::Unknown))
        }
    }

    impl RecommendedVersions for StubRecommendations {
        fn recommended_version(
            &self,
            _: String,
            _: String,
            _: bool,
        ) -> BoxFuture<'_, crate::search_shape::SearchRecommendation> {
            Box::pin(async move { self.0.clone() })
        }
    }

    /// Header verdicts that refuse nothing; the engine's are the server's, tested there.
    struct NoRefusals;

    impl NoRefusals {
        fn new() -> Arc<dyn HeaderVerdicts> {
            Arc::new(Self)
        }
    }

    impl HeaderVerdicts for NoRefusals {
        fn identity(&self) -> String {
            "no-refusals".to_owned()
        }

        fn refusal(
            &self,
            _: &magnitude_artifacts::gguf::Directory,
            _: crate::search_shape::HeaderExtent,
        ) -> Vec<UnsupportedReason> {
            Vec::new()
        }
    }

    /// One repository of a stub Hub: its search fields and its GGUFs, each with its listed size
    /// and the bytes served for it (`None`: the file refuses reads).
    struct StubRepository {
        id: &'static str,
        architecture: Option<&'static str>,
        gated: bool,
        files: Vec<(&'static str, u64, Option<Vec<u8>>)>,
        listing_429s: usize,
        file_429s: usize,
    }

    impl StubRepository {
        fn new(id: &'static str, architecture: Option<&'static str>) -> Self {
            Self {
                id,
                architecture,
                gated: false,
                files: Vec::new(),
                listing_429s: 0,
                file_429s: 0,
            }
        }

        /// The first `listing` requests for its file listing and the first `files` requests for
        /// its files are refused with HTTP 429 (`Retry-After: 1`), whose body is `body` (a GGUF
        /// header, to prove a refusal is never read as one).
        fn throttled(mut self, listing: usize, files: usize) -> Self {
            self.listing_429s = listing;
            self.file_429s = files;
            self
        }

        fn file(mut self, path: &'static str, size: u64, bytes: Option<Vec<u8>>) -> Self {
            self.files.push((path, size, bytes));
            self
        }

        fn commit(&self) -> String {
            let digest = Sha256::digest(self.id.as_bytes());
            digest.iter().take(20).map(|byte| format!("{byte:02x}")).collect()
        }
    }

    /// A Hub that answers search with `repositories`, their commit-pinned metadata, and range
    /// requests for their files, counting the file requests and the file bytes it serves.
    fn serve_repositories(
        repositories: Vec<StubRepository>,
    ) -> (
        String,
        Arc<std::sync::atomic::AtomicUsize>,
        Arc<std::sync::atomic::AtomicUsize>,
    ) {
        use std::io::{BufRead, BufReader, Write};
        use std::sync::atomic::Ordering;
        let search = serde_json::to_vec(&repositories
            .iter()
            .map(|repository| {
                let mut gguf = serde_json::json!({});
                if let Some(architecture) = repository.architecture {
                    gguf["architecture"] = serde_json::json!(architecture);
                }
                serde_json::json!({
                    "id": repository.id,
                    "sha": repository.commit(),
                    "downloads": 7,
                    "gated": if repository.gated { serde_json::json!("auto") } else { serde_json::json!(false) },
                    "tags": ["gguf"],
                    "gguf": gguf,
                    "siblings": repository.files.iter().map(|(path, ..)| serde_json::json!({ "rfilename": path })).collect::<Vec<_>>(),
                })
            })
            .collect::<Vec<_>>())
        .unwrap();
        let mut routes = BTreeMap::<String, Vec<u8>>::new();
        let mut files = BTreeMap::<String, Vec<u8>>::new();
        let mut throttled = BTreeMap::<String, usize>::new();
        for repository in &repositories {
            let commit = repository.commit();
            let siblings = repository
                .files
                .iter()
                .map(|(path, size, _)| {
                    let digest = Sha256::digest(format!("{}/{path}", repository.id).as_bytes());
                    serde_json::json!({
                        "rfilename": path,
                        "size": size,
                        "lfs": {
                            "sha256": digest.iter().map(|byte| format!("{byte:02x}")).collect::<String>(),
                            "size": size,
                        },
                    })
                })
                .collect::<Vec<_>>();
            throttled.insert(
                format!("/api/models/{}/revision/{commit}", repository.id),
                repository.listing_429s,
            );
            routes.insert(
                format!("/api/models/{}/revision/{commit}", repository.id),
                serde_json::to_vec(&serde_json::json!({
                    "id": repository.id,
                    "sha": commit,
                    "tags": ["gguf"],
                    "siblings": siblings,
                }))
                .unwrap(),
            );
            for (path, _, bytes) in &repository.files {
                throttled.insert(format!("/{}/resolve/{commit}/{path}", repository.id), repository.file_429s);
                if let Some(bytes) = bytes {
                    files.insert(format!("/{}/resolve/{commit}/{path}", repository.id), bytes.clone());
                }
            }
        }
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("hub listener");
        let endpoint = format!("http://{}", listener.local_addr().expect("hub address"));
        let requests = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let sent = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (counted, sent_counted) = (Arc::clone(&requests), Arc::clone(&sent));
        let shared = Arc::new((search, routes, files, std::sync::Mutex::new(throttled)));
        std::thread::spawn(move || {
            for connection in listener.incoming() {
                let Ok(mut connection) = connection else {
                    return;
                };
                let (shared, counted, sent) = (
                    Arc::clone(&shared),
                    Arc::clone(&counted),
                    Arc::clone(&sent_counted),
                );
                std::thread::spawn(move || {
                    let (search, routes, files, throttled) = &*shared;
                    let mut reader = BufReader::new(connection.try_clone().expect("stream"));
                    let mut request_line = String::new();
                    let _ = reader.read_line(&mut request_line);
                    let target = request_line
                        .split_whitespace()
                        .nth(1)
                        .unwrap_or("/")
                        .to_owned();
                    let path = target.split_once('?').map_or(target.as_str(), |(path, _)| path);
                    let mut range = None;
                    loop {
                        let mut line = String::new();
                        if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                            break;
                        }
                        if let Some((header, value)) = line.split_once(':')
                            && header.eq_ignore_ascii_case("range")
                        {
                            let (start, end) = value
                                .trim()
                                .trim_start_matches("bytes=")
                                .split_once('-')
                                .unwrap();
                            range = Some((
                                start.parse::<usize>().unwrap(),
                                end.parse::<usize>().unwrap(),
                            ));
                        }
                    }
                    let json = |connection: &mut std::net::TcpStream, body: &[u8]| {
                        let _ = write!(
                            connection,
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = connection.write_all(body);
                    };
                    if path == "/api/models" {
                        return json(&mut connection, search);
                    }
                    if !path.starts_with("/api/") {
                        counted.fetch_add(1, Ordering::SeqCst);
                    }
                    let refused = throttled
                        .lock()
                        .unwrap()
                        .get_mut(path)
                        .is_some_and(|left| *left > 0 && { *left -= 1; true });
                    if refused {
                        // A refusal whose body is a well-formed GGUF header of a projector: read as
                        // file bytes, it would make the repository look like it holds no model.
                        let body = crate::test_gguf::gguf_bytes(
                            &[("general.architecture", crate::test_gguf::Meta::Str("clip"))],
                            &["v.patch_embd.weight"],
                        );
                        let _ = write!(
                            connection,
                            "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = connection.write_all(&body);
                        return;
                    }
                    if let Some(body) = routes.get(path) {
                        return json(&mut connection, body);
                    }
                    if path.starts_with("/api/") {
                        let _ = write!(connection, "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                        return;
                    }
                    let Some(file) = files.get(path) else {
                        let _ = write!(connection, "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                        return;
                    };
                    let (start, end) = range.unwrap_or((0, file.len() - 1));
                    let end = end.min(file.len() - 1);
                    let body = &file[start..=end];
                    sent.fetch_add(body.len(), Ordering::SeqCst);
                    let _ = write!(
                        connection,
                        "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {start}-{end}/{}\r\nConnection: close\r\n\r\n",
                        body.len(),
                        file.len()
                    );
                    let _ = connection.write_all(body);
                });
            }
        });
        (endpoint, requests, sent)
    }

    /// A discovery over `store` running `targets` (and `dflash` as a drafter), whose catalog is
    /// `catalog`.
    fn shape_discovery(
        store: &Arc<ManagedModelStore>,
        targets: &[&str],
        catalog: Vec<(ModelId, ModelFingerprint)>,
    ) -> HuggingFaceDiscovery {
        HuggingFaceDiscovery::new(
            Arc::clone(store),
            RecognizedArchitectures::new(targets.iter().copied(), ["dflash"]),
            NoRefusals::new(),
            CatalogLineage::new(
                Arc::clone(store),
                catalog_with_target("catalog/Llama-GGUF", &"a".repeat(40)),
            ),
            Arc::new(StubCatalog(catalog)),
            NoRecommendations::new(),
        )
    }

    async fn search_all(discovery: &HuggingFaceDiscovery) -> BTreeMap<String, Checked> {
        search_checked(
            discovery,
            HuggingFaceModelSearchRequest {
                query: "model".to_owned(),
                limit: 10,
                cursor: None,
            },
        )
        .await
        .results
            .into_iter()
            .map(|result| (result.repository.clone(), result))
            .collect()
    }

    fn catalog_fingerprint(fixture: &str) -> ModelFingerprint {
        let header = Arc::new(crate::test_gguf::fixture_header(fixture));
        crate::search_shape::ModelShape::from_header_prefix(&header)
            .unwrap()
            .fingerprint()
    }

    /// An importance matrix: quantization data with no architecture.
    fn imatrix() -> Vec<u8> {
        crate::test_gguf::gguf_bytes(
            &[("general.type", crate::test_gguf::Meta::Str("imatrix"))],
            &["blk.0.attn_q.weight.in_sum2"],
        )
    }

    fn architecture_only(architecture: &str) -> Vec<u8> {
        crate::test_gguf::gguf_bytes(
            &[("general.architecture", crate::test_gguf::Meta::Str(architecture))],
            &["token_embd.weight"],
        )
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_result_is_a_variant_of_the_catalog_model_whose_shape_its_header_has() {
        use crate::test_gguf::fixture_header;
        use std::sync::atomic::Ordering;
        let (endpoint, requests, sent) = serve_repositories(vec![
            StubRepository::new("HauhauCS/Gemma-4-E2B-Uncensored-HauhauCS-Aggressive", Some("gemma4"))
                .file("mmproj-Gemma-4-E2B-f16.gguf", 9_000_000_000, None)
                .file(
                    "Gemma-4-E2B-Uncensored-HauhauCS-Aggressive-Q2_K_P.gguf",
                    2_000_000_000,
                    Some(fixture_header("Gemma-4-E2B-Uncensored-HauhauCS-Aggressive-Q2_K_P")),
                ),
            StubRepository::new("someone/Qwen3.5-4B-GGUF", Some("qwen35")).file(
                "Qwen3.5-4B-Q3_K_M.gguf",
                2_000_000_000,
                Some(fixture_header("Qwen3.5-4B-Q3_K_M")),
            ),
            StubRepository::new("broken/Gemma-4-GGUF", Some("gemma4"))
                .file("missing-Q4_K_M.gguf", 2_000_000_000, None),
        ]);
        let (_temporary, store) = stub_store(endpoint).await;
        let gemma: ModelId = "hf:unsloth/gemma-4-E2B-it-GGUF/gemma-4-E2B-it-UD-Q4_K_XL.gguf".parse().unwrap();
        let catalog = vec![(gemma.clone(), catalog_fingerprint("gemma-4-E2B-it-qat-UD-Q4_K_XL"))];
        let variants = |results: BTreeMap<String, Checked>| {
            results
                .into_iter()
                .map(|(repository, result)| (repository, result.variant_of, result.unsupported.is_empty()))
                .collect::<Vec<_>>()
        };
        let expected = vec![
            ("HauhauCS/Gemma-4-E2B-Uncensored-HauhauCS-Aggressive".to_owned(), Some(gemma.clone()), true),
            ("broken/Gemma-4-GGUF".to_owned(), None, true),
            ("someone/Qwen3.5-4B-GGUF".to_owned(), None, true),
        ];
        let discovery = shape_discovery(&store, &["gemma4", "qwen35"], catalog.clone());
        assert_eq!(
            variants(search_all(&discovery).await),
            expected,
            "a repository declaring no lineage is a variant by its header's shape; an unknown \
             shape and a failed read are variants of none, and a failed read never fails a row the \
             Hub names a runnable architecture for"
        );
        assert_eq!(requests.load(Ordering::SeqCst), 3, "one read per result");
        assert!(
            sent.load(Ordering::SeqCst) <= 2 * crate::search_shape::SHAPE_PREFIX_BYTES,
            "each read is one prefix"
        );

        let sent_before = sent.load(Ordering::SeqCst);
        let discovery = shape_discovery(&store, &["gemma4", "qwen35"], catalog);
        assert_eq!(variants(search_all(&discovery).await), expected);
        assert_eq!(
            requests.load(Ordering::SeqCst),
            4,
            "what a repository holds is cached; only the failed read is tried again"
        );
        assert_eq!(sent.load(Ordering::SeqCst), sent_before);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn the_model_file_is_the_largest_gguf_whose_header_is_a_model() {
        use crate::test_gguf::fixture_header;
        use std::sync::atomic::Ordering;
        let (endpoint, requests, _) = serve_repositories(vec![
            StubRepository::new("someone/Gemma-4-E2B-GGUF", Some("gemma4"))
                .file("mmproj-F16.gguf", 20_000_000_000, None)
                .file("imatrix_unsloth.gguf", 9_000_000_000, Some(imatrix()))
                .file(
                    "MTP/mtp-Gemma-4-E2B-BF16.gguf",
                    8_000_000_000,
                    Some(fixture_header("Qwen3.5-4B-DFlash-Q8_0")),
                )
                .file(
                    "BF16/Gemma-4-E2B-BF16-00001-of-00002.gguf",
                    3_500_000_000,
                    Some(fixture_header("Gemma-4-E2B-Uncensored-HauhauCS-Aggressive-Q2_K_P")),
                )
                .file("BF16/Gemma-4-E2B-BF16-00002-of-00002.gguf", 3_500_000_000, None)
                .file(
                    "Gemma-4-E2B-Q4_K_M.gguf",
                    5_000_000_000,
                    Some(fixture_header("Qwen3.5-4B-Q3_K_M")),
                ),
        ]);
        let (_temporary, store) = stub_store(endpoint).await;
        let gemma: ModelId = "hf:unsloth/gemma-4-E2B-it-GGUF/gemma-4-E2B-it-UD-Q4_K_XL.gguf".parse().unwrap();
        let discovery = shape_discovery(
            &store,
            &["gemma4", "qwen35"],
            vec![(gemma.clone(), catalog_fingerprint("gemma-4-E2B-it-qat-UD-Q4_K_XL"))],
        );
        let result = &search_all(&discovery).await["someone/Gemma-4-E2B-GGUF"];
        assert_eq!(
            result.variant_of,
            Some(gemma),
            "the projector is never read, the importance matrix and the drafter are skipped by \
             their headers, and a sharded set counts its total size (7 GB, above the 5 GB file)"
        );
        assert_eq!(result.architecture.as_deref(), Some("gemma4"));
        assert_eq!(requests.load(Ordering::SeqCst), 3);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_missing_hub_architecture_comes_from_the_model_file() {
        use crate::test_gguf::fixture_header;
        let mut refused = StubRepository::new("someone/Refused-GGUF", None)
            .file("Refused-Q4_K_M.gguf", 2_000_000_000, None);
        refused.gated = true;
        let (endpoint, _, _) = serve_repositories(vec![
            StubRepository::new("someone/Qwen3.5-4B-GGUF", None).file(
                "Qwen3.5-4B-Q3_K_M.gguf",
                2_000_000_000,
                Some(fixture_header("Qwen3.5-4B-Q3_K_M")),
            ),
            StubRepository::new("someone/Image-GGUF", None)
                .file("image-Q8_0.gguf", 2_000_000_000, Some(architecture_only("qwen_image"))),
            StubRepository::new("someone/Matrix-GGUF", None)
                .file("imatrix.gguf", 13_000_000, Some(imatrix())),
            StubRepository::new("someone/Unreachable-GGUF", None)
                .file("model-Q4_K_M.gguf", 2_000_000_000, None),
            StubRepository::new("someone/Mistral-7B-GGUF", None)
                .file("Mistral-7B-Q8_0.gguf", 2_000_000_000, Some(fixture_header("Qwen3.5-4B-Q3_K_M")))
                .file("Mistral-7B-bf16.gguf", 0, None),
            refused,
        ]);
        let (_temporary, store) = stub_store(endpoint).await;
        let results = search_all(&shape_discovery(&store, &["qwen35"], Vec::new())).await;
        let state = |repository: &str| {
            let result = &results[repository];
            (result.architecture.clone(), result.unsupported.clone(), result.gated)
        };
        let unreadable = vec![UnsupportedReason::Known(KnownUnsupportedReason::Unreadable)];
        assert_eq!(state("someone/Qwen3.5-4B-GGUF"), (Some("qwen35".to_owned()), Vec::new(), false));
        assert_eq!(
            state("someone/Image-GGUF"),
            (
                Some("qwen_image".to_owned()),
                vec![UnsupportedReason::Known(KnownUnsupportedReason::Architecture {
                    architecture: "qwen_image".to_owned()
                })],
                false
            )
        );
        assert_eq!(
            state("someone/Matrix-GGUF"),
            (None, unreadable, false),
            "headers read that name no model architecture are unreadable"
        );
        assert_eq!(
            state("someone/Unreachable-GGUF"),
            (None, Vec::new(), false),
            "a failed read leaves the row as the Hub describes it"
        );
        assert_eq!(
            state("someone/Mistral-7B-GGUF"),
            (None, Vec::new(), false),
            "a listing that can't be resolved (an empty file in it) is a failed read, not an \
             unreadable repository"
        );
        assert_eq!(
            state("someone/Refused-GGUF"),
            (None, Vec::new(), true),
            "a gated repository whose files are refused stays listed; the client says it needs access"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_near_miss_is_read_from_the_whole_header_where_later_keys_settle_it() {
        use crate::search_shape::SHAPE_PREFIX_BYTES;
        use crate::test_gguf::fixture_header;
        use magnitude_artifacts::gguf::{Walk, walk};
        let fixture = "Qwen3.5-4B-Q3_K_M";
        let header = fixture_header(fixture);
        // The MTP head count moved after the token list, as tools that append MTP heads write it.
        let Ok(Walk::Complete(layout)) = walk(&header) else {
            panic!("complete header");
        };
        let entry = |key: &str| layout.entries.iter().find(|entry| entry.head().key == key).unwrap();
        let (nextn, tokens) = (entry("qwen35.nextn_predict_layers"), entry("tokenizer.ggml.tokens"));
        let mut moved = header[..nextn.head().start].to_vec();
        moved.extend_from_slice(&header[nextn.end..tokens.end]);
        moved.extend_from_slice(&header[nextn.head().start..nextn.end]);
        moved.extend_from_slice(&header[tokens.end..]);
        let prefix_shape = shape_of(&moved[..SHAPE_PREFIX_BYTES]).unwrap();
        let catalog_shape = shape_of(&header).unwrap();
        assert_ne!(prefix_shape, catalog_shape, "the prefix counts the MTP layer as a block");
        assert_eq!(shape_of(&moved), Some(catalog_shape.clone()));
        let length = moved.len() as u64;
        let (endpoint, _, sent) = serve_repositories(vec![
            StubRepository::new("someone/Qwen3.5-4B-MTP-GGUF", Some("qwen35"))
                .file("Qwen3.5-4B-MTP-Q3_K_M.gguf", length, Some(moved)),
        ]);
        let (_temporary, store) = stub_store(endpoint).await;
        let qwen: ModelId = "hf:unsloth/Qwen3.5-4B-GGUF/Qwen3.5-4B-UD-Q4_K_XL.gguf".parse().unwrap();
        let results = search_all(&shape_discovery(
            &store,
            &["qwen35"],
            vec![(qwen.clone(), catalog_shape.fingerprint())],
        ))
        .await;
        assert_eq!(results["someone/Qwen3.5-4B-MTP-GGUF"].variant_of, Some(qwen));
        assert!(sent.load(std::sync::atomic::Ordering::SeqCst) > SHAPE_PREFIX_BYTES);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn an_unknown_tensor_type_never_affects_the_shape() {
        use crate::search_shape::SHAPE_PREFIX_BYTES;
        use crate::test_gguf::fixture_header;
        let fixture = "Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-IQ3_XS";
        let mut header = fixture_header(fixture);
        let catalog_shape = shape_of(&header).unwrap();
        // The output head's type becomes one no parser knows, as a new quantization's would be.
        let name = b"output.weight";
        let at = header
            .windows(8 + name.len())
            .rposition(|window| window[..8] == (name.len() as u64).to_le_bytes() && &window[8..] == name)
            .unwrap()
            + 8
            + name.len();
        let rank = u32::from_le_bytes(header[at..at + 4].try_into().unwrap()) as usize;
        let encoding = at + 4 + 8 * rank;
        header[encoding..encoding + 4].copy_from_slice(&200_u32.to_le_bytes());
        assert!(magnitude_artifacts::gguf::read_header(header.clone()).is_err());
        assert_eq!(shape_of(&header[..SHAPE_PREFIX_BYTES]), None);
        let length = header.len() as u64;
        let (endpoint, _, _) = serve_repositories(vec![
            StubRepository::new("someone/Bonsai-27B-GGUF", Some("qwen35"))
                .file("Bonsai-27B-PTQ1_0.gguf", length, Some(header)),
        ]);
        let (_temporary, store) = stub_store(endpoint).await;
        let qwen: ModelId = "hf:unsloth/Qwen3.5-4B-GGUF/Qwen3.5-4B-UD-Q4_K_XL.gguf".parse().unwrap();
        let results = search_all(&shape_discovery(
            &store,
            &["qwen35"],
            vec![(qwen.clone(), catalog_shape.fingerprint())],
        ))
        .await;
        let result = &results["someone/Bonsai-27B-GGUF"];
        assert_eq!(result.variant_of, Some(qwen), "the shape comes from metadata alone");
        assert!(result.unsupported.is_empty(), "weight support is decided at inspection");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_pasted_hugging_face_link_searches_for_its_repository() {
        let (endpoint, _) = serve_hub(|path, query| {
            (path == "/api/models").then(|| {
                if query.contains("search=unsloth%2Fqwen3.5-9b-gguf&") {
                    serde_json::json!([{
                        "id": "unsloth/Qwen3.5-9B-GGUF",
                        "sha": "a".repeat(40),
                        "downloads": 7,
                        "tags": ["gguf"],
                        "gguf": { "architecture": "qwen35" },
                    }])
                } else {
                    serde_json::json!([])
                }
            })
        });
        let (_temporary, store) = stub_store(endpoint).await;
        let discovery = shape_discovery(&store, &["qwen35"], Vec::new());
        for query in [
            "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF",
            "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/blob/main/Qwen3.5-9B-Q4_K_M.gguf",
            "hf.co/unsloth/Qwen3.5-9B-GGUF",
            "unsloth/Qwen3.5-9B-GGUF",
            "unsloth/Qwen3.5-9B-GGUF:Q4_K_M",
            "unsloth/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf",
            "hf:unsloth/Qwen3.5-9B-GGUF:Q4_K_M",
        ] {
            let results = discovery
                .search(HuggingFaceModelSearchRequest {
                    query: query.to_owned(),
                    limit: 10,
                    cursor: None,
                })
                .await
                .unwrap();
            assert_eq!(
                results
                    .results
                    .iter()
                    .map(|result| result.repository.as_str())
                    .collect::<Vec<_>>(),
                ["unsloth/Qwen3.5-9B-GGUF"],
                "{query}"
            );
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn repositories_without_a_model_file_are_left_out_or_unreadable() {
        let piece = crate::test_gguf::gguf_bytes(
            &[
                ("general.architecture", crate::test_gguf::Meta::Str("llama")),
                ("llama.block_count", crate::test_gguf::Meta::U32(32)),
            ],
            &["output.weight"],
        );
        let head = crate::test_gguf::gguf_bytes(
            &[
                ("general.architecture", crate::test_gguf::Meta::Str("qwen4exp")),
                ("qwen4exp.block_count", crate::test_gguf::Meta::U32(49)),
                ("qwen4exp.nextn_predict_layers", crate::test_gguf::Meta::U32(1)),
            ],
            &["blk.48.nextn.eh_proj.weight"],
        );
        let (endpoint, requests, _) = serve_repositories(vec![
            StubRepository::new("someone/Roleplay-1B", None),
            StubRepository::new("paperniuk/Qwen3.8-Flash-Next-MTP-block", Some("qwen4exp"))
                .file("Qwen3.8-Flash-Next-MTP-block.gguf", 1_519_036_352, Some(head)),
            StubRepository::new("meshllm/Llama-8B-layers", Some("llama"))
                .file("projectors/projector-00000.gguf", 3_000_000_000, Some(architecture_only("clip")))
                .file("shared/output.gguf", 900_000_000, Some(piece.clone()))
                .file("layers/layer-00000.gguf", 280_000_000, Some(piece.clone())),
            // A split set's first shard holds only some of the set's tensors, fewer than its
            // blocks too, and is still the model.
            StubRepository::new("someone/Llama-405B-GGUF", Some("llama"))
                .file("BF16/Llama-405B-BF16-00001-of-00002.gguf", 50_000_000_000, Some(piece))
                .file("BF16/Llama-405B-BF16-00002-of-00002.gguf", 50_000_000_000, None),
        ]);
        let (_temporary, store) = stub_store(endpoint).await;
        let results = search_all(&shape_discovery(&store, &["llama", "qwen4exp"], Vec::new())).await;
        assert!(
            !results.contains_key("someone/Roleplay-1B"),
            "a repository holding no GGUF at all is no result: nothing in it can be added"
        );
        assert_eq!(
            results["meshllm/Llama-8B-layers"].unsupported,
            [UnsupportedReason::Known(KnownUnsupportedReason::Unreadable)],
            "pieces of a layer-split model repeat its metadata over fewer tensors than its blocks: \
             no file holds the model"
        );
        assert_eq!(
            results["someone/Llama-405B-GGUF"].unsupported,
            Vec::new(),
            "a split set's shards are never taken for layer-split pieces"
        );
        assert_eq!(results["someone/Llama-405B-GGUF"].architecture.as_deref(), Some("llama"));
        assert!(
            !results.contains_key("paperniuk/Qwen3.8-Flash-Next-MTP-block"),
            "a prediction head alone (prediction layers over fewer tensors than blocks) is a \
             drafter repository, offered only in drafter lists"
        );
        assert_eq!(requests.load(std::sync::atomic::Ordering::SeqCst), 5);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn shared_shard_split_repositories_resolve_through_search_shape() {
        use crate::test_gguf::Meta;
        let eq_shard1 = crate::test_gguf::gguf_bytes(
            &[
                ("general.architecture", Meta::Str("qwen4exp")),
                ("qwen4exp.block_count", Meta::U32(41)),
                ("qwen4exp.nextn_predict_layers", Meta::U32(1)),
                ("qwen4exp.embedding_length", Meta::U32(2048)),
                ("qwen4exp.attention.head_count", Meta::U32(16)),
                ("qwen4exp.attention.head_count_kv", Meta::U32(2)),
                ("qwen4exp.attention.key_length", Meta::U32(256)),
                ("qwen4exp.expert_count", Meta::U32(256)),
            ],
            &["token_embd.weight"],
        );
        let shared_ngram = crate::test_gguf::gguf_bytes(
            &[
                ("split.no", Meta::U32(1)),
                ("split.count", Meta::U32(2)),
                ("split.tensors.count", Meta::U32(1962)),
            ],
            &["per_layer_token_embd.weight"],
        );
        let dflash = crate::test_gguf::gguf_bytes(
            &[("general.architecture", Meta::Str("dflash"))],
            &["blk.0.attn_q.weight"],
        );
        let (endpoint, _, _) = serve_repositories(vec![
            // Exact layout of `magnitudedev/Qwen4-35B-A3B-Magnitude`: Hub picks the root-level
            // `dflash` drafter as repo architecture while EQ1-EQ4 shard 1 files pair with a
            // shared unstemmed `ngram` shard 2.
            StubRepository::new("magnitudedev/Qwen4-35B-A3B-Magnitude", Some("dflash"))
                .file("EQ1/Qwen4-35B-A3B-EQ1-00001-of-00002.gguf", 6_902_563_872, Some(eq_shard1.clone()))
                .file("EQ4/Qwen4-35B-A3B-EQ4-00001-of-00002.gguf", 19_798_070_304, Some(eq_shard1.clone()))
                .file("ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf", 11_520_258_240, Some(shared_ngram.clone()))
                .file("Qwen4-35B-A3B-DFlash2-EQ4.gguf", 281_891_808, Some(dflash.clone()))
                .file("mmproj-BF16.gguf", 902_822_368, Some(architecture_only("clip"))),
            // Even when the shared continuation shard is larger than the only shard-1 model file
            // (e.g. EQ1 6.9 GB + ngram 11.5 GB), search skips the continuation shard and reads EQ1.
            StubRepository::new("magnitudedev/Qwen4-EQ1-Only", Some("dflash"))
                .file("EQ1/Qwen4-35B-A3B-EQ1-00001-of-00002.gguf", 6_902_563_872, Some(eq_shard1))
                .file("ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf", 11_520_258_240, Some(shared_ngram))
                .file("Qwen4-35B-A3B-DFlash2-EQ4.gguf", 281_891_808, Some(dflash)),
        ]);
        let (_temporary, store) = stub_store(endpoint).await;
        let discovery = shape_discovery(&store, &["qwen4exp"], Vec::new());
        let results = search_all(&discovery).await;
        for repo in [
            "magnitudedev/Qwen4-35B-A3B-Magnitude",
            "magnitudedev/Qwen4-EQ1-Only",
        ] {
            let check = results
                .get(repo)
                .unwrap_or_else(|| panic!("{repo} must resolve as a model, not NotAModel"));
            assert_eq!(check.architecture.as_deref(), Some("qwen4exp"), "{repo}");
            assert!(
                check.unsupported.is_empty(),
                "{repo} must not be marked Unreadable: {:?}",
                check.unsupported
            );
        }
    }

    /// Without the Hub's `baseModels`, a result's base is the first base model its model file's
    /// header names, in the header's order, of a relation the header doesn't state.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_result_without_hub_lineage_takes_its_base_from_its_header() {
        use crate::test_gguf::Meta;
        let header = crate::test_gguf::gguf_bytes(
            &[
                ("general.architecture", Meta::Str("llama")),
                ("general.base_model.count", Meta::U32(2)),
                ("general.base_model.0.repo_url", Meta::Str("https://huggingface.co/Zeta/Base-8B")),
                ("general.base_model.1.repo_url", Meta::Str("https://huggingface.co/Alpha/Other-8B")),
            ],
            &["token_embd.weight"],
        );
        let (endpoint, _, _) = serve_repositories(vec![
            StubRepository::new("someone/Base-8B-Finetune-GGUF", Some("llama"))
                .file("Base-8B-Finetune-Q4_K_M.gguf", 5_000_000_000, Some(header)),
        ]);
        let (_temporary, store) = stub_store(endpoint).await;
        let results = search_all(&shape_discovery(&store, &["llama"], Vec::new())).await;
        assert_eq!(
            results["someone/Base-8B-Finetune-GGUF"].base,
            Some(HuggingFaceModelBase {
                repository: "zeta/base-8b".to_owned(),
                relation: HuggingFaceBaseRelation::Unknown,
            })
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_projector_never_stands_in_for_the_model() {
        let llama = || {
            crate::test_gguf::gguf_bytes(
                &[("general.architecture", crate::test_gguf::Meta::Str("llama"))],
                &["token_embd.weight"],
            )
        };
        let (endpoint, requests, _) = serve_repositories(vec![
            // The Hub took its architecture from the projector, and the model file's read fails.
            StubRepository::new("Jackrong/Qwopus3.6-35B-A3B-Coder-MTP-GGUF", Some("clip"))
                .file("Qwopus3.6-35B-A3B-Coder-Q4_K_M.gguf", 21_000_000_000, None)
                .file("mmproj-F32.gguf", 1_800_000_000, Some(architecture_only("clip"))),
            StubRepository::new("someone/Llama-Vision-GGUF", Some("clip"))
                .file("Llama-Q4_K_M.gguf", 5_000_000_000, Some(llama()))
                .file("mmproj-F16.gguf", 900_000_000, Some(architecture_only("clip"))),
            // Safetensors and one projector GGUF: no GGUF model at all.
            StubRepository::new("huihui-ai/Huihui-Qwen3.5-4B-abliterated", Some("clip"))
                .file("mmproj-model-f16.gguf", 670_000_000, Some(architecture_only("clip"))),
        ]);
        let (_temporary, store) = stub_store(endpoint).await;
        let results = search_all(&shape_discovery(&store, &["llama"], Vec::new())).await;
        let qwopus = &results["Jackrong/Qwopus3.6-35B-A3B-Coder-MTP-GGUF"];
        assert_eq!(
            (qwopus.architecture.as_deref(), qwopus.unsupported.as_slice(), &qwopus.variant_of),
            (None, &[][..], &None),
            "an unread model file leaves the row without an architecture, a variant or a verdict"
        );
        let vision = &results["someone/Llama-Vision-GGUF"];
        assert_eq!(vision.architecture.as_deref(), Some("llama"));
        assert!(vision.unsupported.is_empty(), "the model file's header decides");
        assert!(
            !results.contains_key("huihui-ai/Huihui-Qwen3.5-4B-abliterated"),
            "a repository whose only GGUF is a projector holds no GGUF model"
        );
        assert!(
            requests.load(std::sync::atomic::Ordering::SeqCst) == 3,
            "one header read per repository: the first file read decides, or fails"
        );
    }

    /// A previewed model of a withheld family is listed as unsupported for its architecture, as its
    /// custom load is refused; a model of an architecture the service serves is listed as before.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_previewed_model_of_a_withheld_family_is_unsupported() {
        let (endpoint, _, _) = serve_repositories(vec![
            StubRepository::new("someone/DeepSeek-V4.1-Flash-GGUF", Some("deepseek41"))
                .file("model.gguf", 2_000_000_000, Some(architecture_only("deepseek41"))),
            StubRepository::new("someone/Llama-8B-GGUF", Some("llama"))
                .file("model.gguf", 2_000_000_000, Some(architecture_only("llama"))),
        ]);
        let (_temporary, store) = stub_store(endpoint).await;
        let discovery = HuggingFaceDiscovery::new(
            Arc::clone(&store),
            RecognizedArchitectures::new(["llama", "deepseek41"], ["dflash"])
                .withholding([("deepseek41", crate::test_gguf::DEEPSEEK41_WITHHELD)]),
            NoRefusals::new(),
            CatalogLineage::new(
                Arc::clone(&store),
                catalog_with_target("catalog/Llama-GGUF", &"a".repeat(40)),
            ),
            Arc::new(StubCatalog(Vec::new())),
            NoRecommendations::new(),
        );
        let results = search_all(&discovery).await;
        assert_eq!(
            results["someone/DeepSeek-V4.1-Flash-GGUF"].unsupported,
            [UnsupportedReason::Known(KnownUnsupportedReason::Architecture {
                architecture: "deepseek41".to_owned()
            })],
            "a withheld family's model is listed as unsupported"
        );
        assert!(
            results["someone/Llama-8B-GGUF"].unsupported.is_empty(),
            "a served architecture's model is listed as supported"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_drafter_of_an_architecture_the_engine_does_not_know_is_no_result() {
        use crate::test_gguf::Meta;
        let dflash = crate::test_gguf::gguf_bytes(
            &[
                ("general.architecture", Meta::Str("dflash-draft")),
                ("general.tags", Meta::Strs(&["dflash", "speculative-decoding", "block-diffusion"])),
                ("dflash-draft.block_count", Meta::U32(1)),
            ],
            &["blk.0.attn_q.weight"],
        );
        let (endpoint, _, _) = serve_repositories(vec![
            StubRepository::new("psychopenguin/Qwen3.5-4B-DFlash-FP16-GGUF", Some("dflash-draft"))
                .file("Qwen3.5-4B-DFlash-FP16.gguf", 1_080_000_000, Some(dflash.clone()))
                .file("Qwen3.5-4B-DFlash-Q4_K_M.gguf", 300_000_000, Some(dflash)),
            StubRepository::new("someone/DeepSeek-V4-GGUF", Some("deepseek4"))
                .file("model.gguf", 2_000_000_000, Some(architecture_only("deepseek4"))),
            StubRepository::new("someone/Mislabelled-GGUF", Some("qwen3moe"))
                .file("model.gguf", 2_000_000_000, Some(architecture_only("llama"))),
        ]);
        let (_temporary, store) = stub_store(endpoint).await;
        let results = search_all(&shape_discovery(&store, &["llama"], Vec::new())).await;
        assert!(
            !results.contains_key("psychopenguin/Qwen3.5-4B-DFlash-FP16-GGUF"),
            "a drafter architecture the engine doesn't know is told by its header's tags, not \
             listed as a model it can't run"
        );
        assert_eq!(
            results["someone/DeepSeek-V4-GGUF"].unsupported,
            [UnsupportedReason::Known(KnownUnsupportedReason::Architecture {
                architecture: "deepseek4".to_owned()
            })],
            "a model of an architecture the engine doesn't run is still listed as unsupported"
        );
        assert!(
            results["someone/Mislabelled-GGUF"].unsupported.is_empty(),
            "the header's architecture replaces the Hub's"
        );
    }

    /// A rate limit (HTTP 429) on a file listing or a header read is unknown, never a verdict: the
    /// row stays as the Hub's search describes it, its refusal body is never read as a GGUF, the
    /// outcome isn't cached, and no further request goes to the Hub until its `Retry-After` passes.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_check_cut_short_by_a_rate_limit_runs_again_once_the_pause_passes() {
        use crate::test_gguf::fixture_header;
        let gemma = || Some(fixture_header("Gemma-4-E2B-Uncensored-HauhauCS-Aggressive-Q2_K_P"));
        let (endpoint, _, _) = serve_repositories(vec![
            StubRepository::new("someone/Listing-Refused-GGUF", Some("gemma4"))
                .file("model-Q4_K_M.gguf", 2_000_000_000, gemma())
                .throttled(1, 0),
            StubRepository::new("someone/Header-Refused-GGUF", Some("gemma4"))
                .file("model-Q4_K_M.gguf", 2_000_000_000, gemma())
                .throttled(0, 1),
        ]);
        let (_temporary, store) = stub_store(endpoint).await;
        let catalog = vec![(
            "hf:unsloth/gemma-4-E2B-it-GGUF/gemma-4-E2B-it-UD-Q4_K_XL.gguf".parse::<ModelId>().unwrap(),
            catalog_fingerprint("gemma-4-E2B-it-qat-UD-Q4_K_XL"),
        )];
        let results = search_all(&shape_discovery(&store, &["gemma4"], catalog)).await;
        for repository in ["someone/Listing-Refused-GGUF", "someone/Header-Refused-GGUF"] {
            assert_eq!(
                results[repository].variant_of,
                Some("hf:unsloth/gemma-4-E2B-it-GGUF/gemma-4-E2B-it-UD-Q4_K_XL.gguf".parse::<ModelId>().unwrap()),
                "{repository}: a refused read was never cached, and the check ran again once \
                 Retry-After passed"
            );
        }
    }

    /// The listing shapes of real large repositories: shard sets in subfolders whose first shard
    /// holds the metadata and only a few tensors (AtomicChat's Qwen3.8 Flash Next sets, 693 MB of
    /// 85 GB), a 19-shard set at the root (a 405B llama), and large single files beside them
    /// (projectors, an importance matrix). Each set's first shard is the model.
    #[tokio::test(flavor = "multi_thread")]
    async fn shard_sets_with_a_metadata_first_shard_are_the_model() {
        let metadata_shard = |architecture: &'static str| {
            crate::test_gguf::gguf_bytes(
                &[
                    ("general.architecture", crate::test_gguf::Meta::Str(architecture)),
                    ("llama.block_count", crate::test_gguf::Meta::U32(126)),
                    ("qwen4exp.block_count", crate::test_gguf::Meta::U32(48)),
                ],
                &["token_embd.weight"],
            )
        };
        let mut flash = StubRepository::new("AtomicChat/Qwen3.8-Flash-Next-GGUF", Some("qwen4exp"))
            .file("mmproj-Qwen3.8-Flash-Next-BF16.gguf", 907_542_784, Some(architecture_only("clip")))
            .file("imatrix.gguf", 580_038_688, Some(imatrix()));
        const FLASH: [&str; 28] = [
            "Q4/Flash-Q4-00001-of-00028.gguf", "Q4/Flash-Q4-00002-of-00028.gguf", "Q4/Flash-Q4-00003-of-00028.gguf",
            "Q4/Flash-Q4-00004-of-00028.gguf", "Q4/Flash-Q4-00005-of-00028.gguf", "Q4/Flash-Q4-00006-of-00028.gguf",
            "Q4/Flash-Q4-00007-of-00028.gguf", "Q4/Flash-Q4-00008-of-00028.gguf", "Q4/Flash-Q4-00009-of-00028.gguf",
            "Q4/Flash-Q4-00010-of-00028.gguf", "Q4/Flash-Q4-00011-of-00028.gguf", "Q4/Flash-Q4-00012-of-00028.gguf",
            "Q4/Flash-Q4-00013-of-00028.gguf", "Q4/Flash-Q4-00014-of-00028.gguf", "Q4/Flash-Q4-00015-of-00028.gguf",
            "Q4/Flash-Q4-00016-of-00028.gguf", "Q4/Flash-Q4-00017-of-00028.gguf", "Q4/Flash-Q4-00018-of-00028.gguf",
            "Q4/Flash-Q4-00019-of-00028.gguf", "Q4/Flash-Q4-00020-of-00028.gguf", "Q4/Flash-Q4-00021-of-00028.gguf",
            "Q4/Flash-Q4-00022-of-00028.gguf", "Q4/Flash-Q4-00023-of-00028.gguf", "Q4/Flash-Q4-00024-of-00028.gguf",
            "Q4/Flash-Q4-00025-of-00028.gguf", "Q4/Flash-Q4-00026-of-00028.gguf", "Q4/Flash-Q4-00027-of-00028.gguf",
            "Q4/Flash-Q4-00028-of-00028.gguf",
        ];
        for (index, path) in FLASH.iter().enumerate() {
            flash = if index == 0 {
                flash.file(path, 693_000_000, Some(metadata_shard("qwen4exp")))
            } else {
                flash.file(path, 3_000_000_000, None)
            };
        }
        let mut llama = StubRepository::new("etemiz/Llama-3.1-405B-Inst-GGUF", Some("llama"));
        const LLAMA: [&str; 19] = [
            "llama-3.1-405b-IQ1_M-00001-of-00019.gguf", "llama-3.1-405b-IQ1_M-00002-of-00019.gguf",
            "llama-3.1-405b-IQ1_M-00003-of-00019.gguf", "llama-3.1-405b-IQ1_M-00004-of-00019.gguf",
            "llama-3.1-405b-IQ1_M-00005-of-00019.gguf", "llama-3.1-405b-IQ1_M-00006-of-00019.gguf",
            "llama-3.1-405b-IQ1_M-00007-of-00019.gguf", "llama-3.1-405b-IQ1_M-00008-of-00019.gguf",
            "llama-3.1-405b-IQ1_M-00009-of-00019.gguf", "llama-3.1-405b-IQ1_M-00010-of-00019.gguf",
            "llama-3.1-405b-IQ1_M-00011-of-00019.gguf", "llama-3.1-405b-IQ1_M-00012-of-00019.gguf",
            "llama-3.1-405b-IQ1_M-00013-of-00019.gguf", "llama-3.1-405b-IQ1_M-00014-of-00019.gguf",
            "llama-3.1-405b-IQ1_M-00015-of-00019.gguf", "llama-3.1-405b-IQ1_M-00016-of-00019.gguf",
            "llama-3.1-405b-IQ1_M-00017-of-00019.gguf", "llama-3.1-405b-IQ1_M-00018-of-00019.gguf",
            "llama-3.1-405b-IQ1_M-00019-of-00019.gguf",
        ];
        for (index, path) in LLAMA.iter().enumerate() {
            llama = if index == 0 {
                llama.file(path, 5_000_000_000, Some(metadata_shard("llama")))
            } else {
                llama.file(path, 5_000_000_000, None)
            };
        }
        let (endpoint, requests, _) = serve_repositories(vec![flash, llama]);
        let (_temporary, store) = stub_store(endpoint).await;
        let results = search_all(&shape_discovery(&store, &["qwen4exp", "llama"], Vec::new())).await;
        for (repository, architecture) in [
            ("AtomicChat/Qwen3.8-Flash-Next-GGUF", "qwen4exp"),
            ("etemiz/Llama-3.1-405B-Inst-GGUF", "llama"),
        ] {
            assert_eq!(results[repository].unsupported, Vec::new(), "{repository}");
            assert_eq!(results[repository].architecture.as_deref(), Some(architecture));
        }
        assert_eq!(
            requests.load(std::sync::atomic::Ordering::SeqCst),
            2,
            "each set's first shard is read once, the largest group first"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn shape_keys_after_the_token_list_are_read_from_the_whole_header() {
        use crate::search_shape::SHAPE_PREFIX_BYTES;
        use crate::test_gguf::fixture_header;
        use std::sync::atomic::Ordering;
        let fixture = "Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-IQ3_XS";
        let header = fixture_header(fixture);
        assert_eq!(
            shape_of(&header[..SHAPE_PREFIX_BYTES]),
            None,
            "this writer puts the embedding length and head counts after the token list"
        );
        let header_length = header.len();
        let (endpoint, requests, sent) = serve_repositories(vec![
            StubRepository::new("HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF", Some("qwen35"))
                .file(
                    "Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-IQ3_XS.gguf",
                    header_length as u64,
                    Some(header),
                ),
        ]);
        let (_temporary, store) = stub_store(endpoint).await;
        let qwen: ModelId = "hf:unsloth/Qwen3.5-4B-GGUF/Qwen3.5-4B-UD-Q4_K_XL.gguf".parse().unwrap();
        let catalog = vec![(qwen.clone(), catalog_fingerprint(fixture))];
        let variant = || async {
            search_all(&shape_discovery(&store, &["qwen35"], catalog.clone()))
                .await
                .into_values()
                .next()
                .unwrap()
                .variant_of
        };
        assert_eq!(variant().await, Some(qwen.clone()));
        let (read_requests, read_bytes) =
            (requests.load(Ordering::SeqCst), sent.load(Ordering::SeqCst));
        assert!(
            read_bytes <= header_length + 2 * SHAPE_PREFIX_BYTES,
            "the fallback reads header bytes only: {read_bytes} for {header_length}"
        );
        assert_eq!(variant().await, Some(qwen));
        assert_eq!(
            requests.load(Ordering::SeqCst),
            read_requests,
            "a shape read from the whole header is cached like any other"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn search_lists_the_hubs_results_most_downloaded_first() {
        let (endpoint, _) = serve_hub(|path, query| {
            let result = |id: &str, seed: char, architecture: &str, downloads: u64| {
                serde_json::json!({
                    "id": id,
                    "sha": seed.to_string().repeat(40),
                    "downloads": downloads,
                    "tags": ["gguf"],
                    "gguf": { "architecture": architecture },
                })
            };
            (path == "/api/models"
                && query.contains("search=")
                && query.contains("sort=downloads")
                && query.contains("direction=-1"))
                .then(|| {
                    serde_json::json!([
                        result("unsupported/Llama-8B-GGUF", 'a', "deepseek4", 5_000),
                        result("someone/Llama-8B-Uncensored-GGUF", 'b', "llama", 900),
                        result("community/Llama-8B-GGUF", 'c', "llama", 100),
                        result("other/Llama-8B-Instruct-GGUF", 'e', "llama", 70),
                        result("bartowski/Meta_Llama-8B-GGUF", 'd', "llama", 50),
                    ])
                })
        });
        let (_temporary, store) = stub_store(endpoint).await;
        let discovery = HuggingFaceDiscovery::new(
            Arc::clone(&store),
            RecognizedArchitectures::new(["llama"], ["dflash"]),
            NoRefusals::new(),
            CatalogLineage::new(
                Arc::clone(&store),
                catalog_with_target("catalog/Llama-GGUF", &"a".repeat(40)),
            ),
            StubCatalog::empty(),
            NoRecommendations::new(),
        );
        let results = discovery
            .search(HuggingFaceModelSearchRequest {
                query: "llama 8b".to_owned(),
                limit: 10,
                cursor: None,
            })
            .await
            .unwrap();
        assert_eq!(
            results
                .results
                .iter()
                .map(|result| result.repository.as_str())
                .collect::<Vec<_>>(),
            [
                "unsupported/Llama-8B-GGUF",
                "someone/Llama-8B-Uncensored-GGUF",
                "community/Llama-8B-GGUF",
                "other/Llama-8B-Instruct-GGUF",
                "bartowski/Meta_Llama-8B-GGUF",
            ],
            "the Hub's own order, most downloaded first: whether each runs is its check's"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn an_undecodable_cached_snapshot_is_a_miss_and_a_pinned_one_needs_no_request() {
        let (endpoint, requests) = search_hub();
        let (_temporary, store) = stub_store(endpoint).await;
        let request = HuggingFaceRepositoryRequest {
            repository: "catalog/Llama-GGUF".to_owned(),
            revision: "a".repeat(40),
        };
        let key = repository_cache_key(store.client.endpoint(), &request);
        store.cache.write_index(
            ModelIndexKind::HuggingFaceRepositorySnapshot,
            &key,
            &serde_json::json!({
                "captured_at": 1,
                "snapshot": {
                    "repository": "catalog/Llama-GGUF",
                    "commit": "a".repeat(40),
                    "license_url": null,
                    "base_models": [],
                    "gguf_files": [],
                },
            }),
        );
        let snapshot = pinned_hugging_face_repository(&store, request.clone())
            .await
            .expect("an old cache entry is refetched");
        assert_eq!(snapshot.base_models, ["base/Llama"]);
        let observed = requests.load(std::sync::atomic::Ordering::SeqCst);
        pinned_hugging_face_repository(&store, request)
            .await
            .unwrap();
        assert_eq!(requests.load(std::sync::atomic::Ordering::SeqCst), observed);
    }

    #[tokio::test]
    async fn an_undecodable_cached_assessment_is_a_miss() {
        let temporary = tempfile::tempdir().unwrap();
        let mut config = crate::inventory::InventoryConfig::with_roots(
            temporary.path().join("model-store"),
            temporary.path().join("cache"),
        )
        .unwrap();
        config.local_models.roots.clear();
        let store = ManagedModelStore::open_unbounded(config).await.unwrap();
        store.cache.write_index(
            ModelIndexKind::ModelAssessment,
            "old evidence",
            &serde_json::json!({
                "capabilities": {
                    "vision": false,
                    "tools": false,
                    "structuredOutput": false,
                    "reasoning": { "supported": false, "efforts": [] },
                },
                "template_fingerprint": "",
                "profile": {
                    "_tag": "Unsupported",
                    "profile": { "contextLength": 8192 },
                    "failure": { "code": "unsupported", "message": "old", "retryable": false },
                },
            }),
        );
        assert!(store.read_model_assessment("old evidence").is_none());
        store.cache.write_index(
            ModelIndexKind::ModelAssessment,
            "fits without a drafter verdict",
            &serde_json::json!({
                "capabilities": {
                    "vision": false,
                    "tools": false,
                    "structuredOutput": false,
                    "reasoning": { "supported": false, "efforts": [] },
                },
                "template_fingerprint": "",
                "profile": {
                    "_tag": "Fits",
                    "profile": { "contextLength": 8192 },
                    "assessmentId": "assessment_old",
                    "memory": [],
                    "performance": { "_tag": "Pending" },
                },
            }),
        );
        assert!(
            store
                .read_model_assessment("fits without a drafter verdict")
                .is_none()
        );
    }

    #[tokio::test]
    async fn send_hub_request_fails_fast_on_proxy_407_without_retrying() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind proxy");
        let addr = listener.local_addr().expect("proxy addr");
        let hits = Arc::new(AtomicUsize::new(0));
        let server_hits = Arc::clone(&hits);
        let server = tokio::spawn(async move {
            while let Ok((mut socket, _)) = listener.accept().await {
                server_hits.fetch_add(1, Ordering::SeqCst);
                let mut buf = [0_u8; 1024];
                let _ = socket.read(&mut buf).await;
                let _ = socket
                    .write_all(
                        b"HTTP/1.1 407 Proxy Authentication Required\r\nProxy-Authenticate: Basic realm=\"test\"\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    )
                    .await;
            }
        });

        let http = reqwest::Client::builder()
            .proxy(reqwest::Proxy::all(format!("http://{addr}")).expect("proxy"))
            .build()
            .expect("client");
        let err = send_hub_request(|| http.get("https://huggingface.co/api/models"))
            .await
            .expect_err("expected proxy auth failure");
        match err {
            InventoryError::ModelOperation {
                code, retryable, ..
            } => {
                assert_eq!(code, "proxy_authentication_required");
                assert!(!retryable);
            }
            other => panic!("expected ModelOperation proxy_authentication_required, got {other:?}"),
        }
        assert_eq!(hits.load(Ordering::SeqCst), 1);

        server.abort();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn virtual_preview_headers_deduplicate_chunks_without_work_or_inspection_files() {
        use std::sync::atomic::Ordering;

        let q8 = model_file("Model Q8_0", 150_000, None, 7);
        let q4 = model_file("Model Q4_K_M", 150_000, None, 15);
        let (endpoint, requests, _sent) = serve_ranges(vec![
            ("model-Q8_0.gguf", q8.clone()),
            ("model-Q4_K_M.gguf", q4.clone()),
        ]);
        let (temporary, store) = stub_store(endpoint).await;
        let cache_root = temporary.path().join("cache");
        let commit = "a".repeat(40);
        let make_file = |path: &str, bytes: &[u8]| HuggingFaceRepositoryFile {
            path: PathBuf::from(path),
            size_bytes: bytes.len() as u64,
            content: ContentIdentity::Sha256 {
                value: format!("{:x}", Sha256::digest(bytes)),
            },
        };
        let snapshot = HuggingFaceRepositorySnapshot {
            repository: "owner/repo".to_owned(),
            commit: commit.clone(),
            last_modified: None,
            downloads: None,
            likes: None,
            gated: false,
            private: false,
            license: None,
            license_url: None,
            base_models: Vec::new(),
            tags: Vec::new(),
            gguf_files: vec![
                make_file("model-Q8_0.gguf", &q8),
                make_file("model-Q4_K_M.gguf", &q4),
            ],
        };

        let first = store
            .prepare_preview_headers_from_repository_snapshot(
                &ModelPreviewSource {
                    repository: snapshot.repository.clone(),
                    revision: commit.clone(),
                    shards: vec![PathBuf::from("model-Q8_0.gguf")],
                    additional_components: Vec::new(),
                },
                &snapshot,
            )
            .await
            .expect("first virtual preview headers");
        let second = store
            .prepare_preview_headers_from_repository_snapshot(
                &ModelPreviewSource {
                    repository: snapshot.repository.clone(),
                    revision: commit.clone(),
                    shards: vec![PathBuf::from("model-Q4_K_M.gguf")],
                    additional_components: Vec::new(),
                },
                &snapshot,
            )
            .await
            .expect("second virtual preview headers");

        assert_eq!(first.target_shards.len(), 1);
        assert_eq!(first.target_shards[0].path, PathBuf::from("model-Q8_0.gguf"));
        assert_eq!(first.target_shards[0].size_bytes, q8.len() as u64);
        assert_eq!(second.target_shards.len(), 1);
        assert_eq!(second.target_shards[0].path, PathBuf::from("model-Q4_K_M.gguf"));
        assert_eq!(second.target_shards[0].size_bytes, q4.len() as u64);
        assert_ne!(first.target_shards[0].digest, second.target_shards[0].digest);

        // Both headers are readable directly from the deduplicated HeaderCache skeleton.
        assert!(
            store
                .cached_header_directory(&first.target_shards[0].digest)
                .is_some_and(|dir| dir.is_ok())
        );
        assert!(
            store
                .cached_header_directory(&second.target_shards[0].digest)
                .is_some_and(|dir| dir.is_ok())
        );

        // Shared tokenizer chunk must be deduplicated into a single chunk file.
        let chunk_files = fs::read_dir(cache_root.join("blobs/gguf-header-chunks"))
            .expect("header chunks directory")
            .filter_map(Result::ok)
            .filter(|entry| entry.path().is_file())
            .count();
        assert_eq!(
            chunk_files, 1,
            "shared tokenizer chunk across two quants must be written once"
        );

        // Zero files/directories in .work and zero orphaned GGUF inspections.
        assert!(
            !cache_root.join(".work").exists(),
            "virtual preview must never create cache/.work"
        );
        assert!(
            !cache_root.join("indexes/inspections/gguf").exists(),
            "virtual preview must never write indexes/inspections/gguf"
        );

        // Cache hit makes zero additional Hub requests.
        let requests_after_cold = requests.load(Ordering::SeqCst);
        let repeat = store
            .prepare_preview_headers_from_repository_snapshot(
                &ModelPreviewSource {
                    repository: snapshot.repository.clone(),
                    revision: commit,
                    shards: vec![PathBuf::from("model-Q4_K_M.gguf")],
                    additional_components: Vec::new(),
                },
                &snapshot,
            )
            .await
            .expect("cached virtual preview headers");
        assert_eq!(repeat, second);
        assert_eq!(
            requests.load(Ordering::SeqCst),
            requests_after_cold,
            "cached virtual preview must not re-fetch from Hub"
        );
    }
}
