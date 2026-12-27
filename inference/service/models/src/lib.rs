//! Durable local model inventory, storage, and Hugging Face acquisition.

#![cfg_attr(test, allow(clippy::disallowed_methods, reason = "tests start threads of their own; the code they test starts its threads through seismic-threads"))]
#![cfg_attr(
    test,
    allow(
        clippy::large_stack_frames,
        reason = "libtest's generated main holds a description of each of the crate's tests in its one frame"
    )
)]

mod cache;
pub mod candidate_files;
mod catalog;
mod catalog_acquisition;
mod custom_models;
pub mod developers;
mod download;
mod download_service;
pub mod gguf;
mod header_cache;
mod http_tls;
mod hugging_face;
mod identity;
mod inventory;
mod local_roots;
mod local_watch;
pub mod lineage;
mod model_domains;
mod model_projection;
mod requested_downloads;
mod package_service;
mod preview;
mod remote_header;
mod search_shape;
mod service;
mod snapshot_blobs;
mod store_fs;
#[cfg(test)]
mod test_gguf;
mod upstream_updates;
mod validation;
mod weight_lineage;
#[cfg(any(windows, test))]
mod windows_watch;

pub use cache::{
    CachedCatalogFacts, CachedExploreDrafterFit, CachedLocalModelEnrichment, CachedModelAssessment,
    CachedModelPresentation, ModelCache, ModelCacheWorkspace, ModelIndexKind,
};
pub use catalog::{
    CatalogBaseId, CatalogDiagnostic, CatalogLockAdvance, CatalogQuant, CatalogVariantId,
    GeneratedReleaseCatalog, RecommendableModel, RecommendableModelCatalog, ReleaseBundleHeaders,
    ReleaseCatalog, ReleaseRecommendableCatalog, ResolvingRecommendableCatalog,
    advance_model_catalog_lock, catalog_intelligence_check, catalog_lock_digest,
    catalog_source_digest, explore_model_id, load_release_catalog, model_catalog_lock,
    model_developers, model_families, IntelligenceCheck,
};
pub use catalog_acquisition::{AcquiredCatalogModel, AcquiredDrafter, AcquiredFile};
pub use custom_models::{
    CustomModelEnrichment, CustomModelEnrichmentResult, CustomModelFacts, DrafterContent,
    ManagedLocalModels, ServingModelSnapshot,
};
pub use download_service::{ManagedModelDownloads, ModelAcquisition};
pub use header_cache::HeaderSeed;
pub use http_tls::{extra_ca_certificates_from_env, with_extra_ca_certificates};
pub use inventory::{DownloadSpace, InventoryConfig, ManagedModelStore};
pub use local_roots::llama_cpp_flat_prefix;
pub use model_domains::{
    ManagedExploreCatalog, ManagedModelServices, ModelDomainResolver, managed_model_services,
};
pub use package_service::{
    ServableModelBundleKey, canonical_package_id, servable_model_bundle_key,
    servable_model_bundle_key_for_bundle, serving_configuration_fingerprint,
    speculative_servable_model_bundle_key,
};
pub use search_shape::{
    CatalogFingerprints, HeaderExtent, HeaderVerdicts, ModelShape, RecommendedVersions,
    SHAPE_PREFIX_BYTES, SearchRecommendation,
};
pub use weight_lineage::{SampleRead, WeightSample};
pub use preview::{
    HuggingFaceDiscovery, PreparedPreview, PreparedPreviewHeader, RemoteGgufHeader,
    VirtualPreviewHeader, VirtualPreviewHeaders, cached_hugging_face_repository,
    pinned_hugging_face_repository, refresh_hugging_face_repository,
};
