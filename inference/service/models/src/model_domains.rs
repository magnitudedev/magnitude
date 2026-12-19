use std::collections::BTreeMap;
use std::sync::{Arc, Weak};

use futures_util::future::BoxFuture;
use futures_util::stream::{BoxStream, StreamExt};
use magnitude_service_contracts::InventoryError;
use magnitude_service_contracts::models::{
    ExploreCatalog, ExploreResponse, ModelDomainInvalidation, ModelId, ModelOptimizer,
    PackageRemover,
};

use crate::ManagedModelDownloads;
use crate::catalog::{RecommendableModelCatalog, build_explore_response};
use crate::custom_models::{LocalModelsContext, ManagedLocalModels};
use crate::inventory::{InstalledPackagesObserver, ManagedModelStore};
use crate::upstream_updates::UpstreamUpdates;

pub struct ModelDomainResolver {
    pub(crate) inventory: Arc<ManagedModelStore>,
    pub(crate) catalog: RecommendableModelCatalog,
    pub(crate) local: LocalModelsContext,
    pub(crate) upstream: UpstreamUpdates,
}

impl ModelDomainResolver {
    #[must_use]
    pub fn new(inventory: Arc<ManagedModelStore>, catalog: RecommendableModelCatalog) -> Arc<Self> {
        Self::with_initial_generation(inventory, catalog, 0)
    }

    #[must_use]
    pub fn with_initial_generation(
        inventory: Arc<ManagedModelStore>,
        catalog: RecommendableModelCatalog,
        initial_generation: u64,
    ) -> Arc<Self> {
        Arc::new(Self {
            inventory,
            catalog,
            local: LocalModelsContext::with_initial_generation(initial_generation),
            upstream: UpstreamUpdates::new(),
        })
    }

    /// The local-models generation counter used to keep revisions strictly monotonic across
    /// compute-device swaps that reuse the same underlying model store.
    #[must_use]
    pub fn local_generation(&self) -> u64 {
        self.local.generation()
    }

    /// Read-only Explore overlay (curated recommended models, supported families, and legacy
    /// alias migration tables including any retired models read once at startup from
    /// `catalog-affiliations.json`).
    pub fn explore_snapshot(&self) -> Result<ExploreResponse, InventoryError> {
        let retired = self.retired_legacy_aliases()?;
        Ok(build_explore_response(&self.catalog, &retired))
    }

    pub fn local_models_snapshot(&self) -> Result<magnitude_service_contracts::models::LocalModelsResponse, InventoryError> {
        Ok(self.local_projection()?.response())
    }

    /// Maps legacy `<base>:<variant>` strings from a pre-upgrade `catalog-affiliations.json` to
    /// the canonical `hf:`/`local:` ID of their installed Magnitude package, when unambiguous.
    pub(crate) fn retired_legacy_aliases(&self) -> Result<BTreeMap<String, ModelId>, InventoryError> {
        let legacy_by_pkg = &self.inventory.legacy_package_aliases;
        if legacy_by_pkg.is_empty() {
            return Ok(BTreeMap::new());
        }
        let records = self
            .inventory
            .installed_packages
            .read()
            .map_err(|_| InventoryError::Internal("installed package lock poisoned".to_owned()))?;
        let mut by_legacy: BTreeMap<String, std::collections::BTreeSet<ModelId>> = BTreeMap::new();
        for record in records.records.values() {
            if record.installed.origin
                != magnitude_service_contracts::models::ModelPackageInstallationOrigin::Magnitude
            {
                continue;
            }
            let Some(aliases) = legacy_by_pkg.get(&record.installed.package.id) else {
                continue;
            };
            let Some(model_id) = record.model_id() else {
                continue;
            };
            for alias in aliases {
                by_legacy.entry(alias.clone()).or_default().insert(model_id.clone());
            }
        }
        Ok(by_legacy
            .into_iter()
            .filter_map(|(alias, ids)| {
                let mut iter = ids.into_iter();
                match (iter.next(), iter.next()) {
                    (Some(id), None) => Some((alias, id)),
                    _ => None,
                }
            })
            .collect())
    }
}

/// Read-only Explore catalog service backed by [`ModelDomainResolver`].
pub struct ManagedExploreCatalog {
    resolver: Arc<ModelDomainResolver>,
}

impl ManagedExploreCatalog {
    pub(crate) fn new(resolver: Arc<ModelDomainResolver>) -> Arc<Self> {
        Arc::new(Self { resolver })
    }
}

impl ExploreCatalog for ManagedExploreCatalog {
    fn explore(&self) -> BoxFuture<'_, Result<ExploreResponse, InventoryError>> {
        Box::pin(async { self.resolver.explore_snapshot() })
    }
}

struct ModelInventoryObserver {
    local: Weak<ManagedLocalModels>,
}

impl InstalledPackagesObserver for ModelInventoryObserver {
    fn installed_packages_changed(&self, revision: u64) {
        if let Some(local) = self.local.upgrade() {
            local.installed_packages_changed(revision);
        }
    }
}

pub struct ManagedModelServices {
    pub explore: Arc<ManagedExploreCatalog>,
    pub local: Arc<ManagedLocalModels>,
}

pub fn managed_model_services(
    resolver: Arc<ModelDomainResolver>,
    downloads: Arc<ManagedModelDownloads>,
    remover: Arc<dyn PackageRemover>,
    optimizer: Arc<dyn ModelOptimizer>,
) -> Result<ManagedModelServices, InventoryError> {
    downloads.set_optimizer(optimizer);
    crate::upstream_updates::start(&resolver, remover.clone());
    let local = ManagedLocalModels::new(resolver.clone(), downloads, remover);
    let observer = Arc::new(ModelInventoryObserver {
        local: Arc::downgrade(&local),
    });
    local.attach_inventory_observer(observer)?;
    let explore = ManagedExploreCatalog::new(resolver);
    Ok(ManagedModelServices { explore, local })
}

pub(crate) fn domain_changes(
    initial_revision: u64,
    receiver: tokio::sync::watch::Receiver<u64>,
) -> BoxStream<'static, ModelDomainInvalidation> {
    let changes = futures_util::stream::unfold(receiver, |mut receiver| async move {
        receiver.changed().await.ok()?;
        let revision = *receiver.borrow_and_update();
        Some((ModelDomainInvalidation { revision }, receiver))
    });
    Box::pin(
        futures_util::stream::once(async move {
            ModelDomainInvalidation {
                revision: initial_revision,
            }
        })
        .chain(changes),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn domain_changes_coalesces_bursts_without_dropping_latest_revision() {
        let (tx, _rx) = tokio::sync::watch::channel(0u64);
        let mut stream = domain_changes(1, tx.subscribe());
        assert_eq!(stream.next().await.expect("initial").revision, 1);

        for rev in 2..=128 {
            tx.send_replace(rev);
        }

        let next = tokio::time::timeout(std::time::Duration::from_secs(1), stream.next())
            .await
            .expect("coalesced wakeup arrived")
            .expect("stream open");
        assert_eq!(next.revision, 128);
    }
}
