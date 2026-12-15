//! Visit each supported catalog load while its typed planning inputs are live.

use std::path::Path;

use anyhow::{Context, anyhow};
use magnitude_engine::assessment::{KernelInventory, kernel_inventory};
pub use magnitude_engine::assessment::{KernelSpecialization, PlannedKernels, offline_verify};
use magnitude_engine::options::standard_service_limits;
use magnitude_service_models::{load_release_catalog, servable_model_bundle_key_for_bundle};
use seismic::BackendName;

use super::assessor::engine_material;
use super::environment::serving_policy;

/// Stream the admitted plans, returning every supported variant the engine
/// cannot plan on this backend. A drafted package contributes both load modes.
pub fn visit_catalog_kernels(
    planner_bundle: &Path,
    backend: BackendName,
    mut visit: impl FnMut(&str, &PlannedKernels),
) -> anyhow::Result<Vec<(String, String)>> {
    let catalog = load_release_catalog(planner_bundle)
        .map_err(|error| anyhow!("{error:?}"))
        .with_context(|| format!("loading the release catalog {}", planner_bundle.display()))?;
    let mut unsupported = Vec::new();
    for model in &catalog.catalog().models {
        let name = format!("{}:{}", model.model_id, model.variant_id);
        let key = servable_model_bundle_key_for_bundle(&model.configuration.bundle);
        let resolve = || -> anyhow::Result<KernelInventory> {
            let resolved = catalog
                .resolve_bundle(&key)
                .map_err(|error| anyhow!("{error:?}"))?
                .ok_or_else(|| anyhow!("missing planner inputs"))?;
            let package = engine_material(&resolved).map_err(|error| anyhow!("{error:?}"))?;
            kernel_inventory(
                &package,
                &serving_policy(),
                &standard_service_limits(),
                backend,
            )
            .map_err(|error| anyhow!("planning for {}: {error}", backend.as_str()))
        };
        match resolve() {
            Ok(KernelInventory::Plans { plain, drafted }) => {
                visit(&name, &plain);
                if let Some(drafted) = drafted {
                    visit(&format!("{name} (drafting)"), &drafted);
                }
            }
            Ok(KernelInventory::Unsupported(reason)) => {
                unsupported.push((name, format!("{reason:?}")))
            }
            Err(error) => unsupported.push((name, format!("{error:#}"))),
        }
    }
    Ok(unsupported)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A supported catalog variant the engine refuses on any backend (weight types it can't
    /// import, such as the `UD-Q2_K_XL` variants' Q2_K tensors) is a release defect: it must leave
    /// the catalog until the engine runs it.
    #[test]
    #[ignore = "requires MAGNITUDE_CATALOG_BUNDLE, the release planner bundle (bun run icn:catalog:build-bundle)"]
    fn every_supported_catalog_variant_runs_on_every_backend() {
        let bundle = std::path::PathBuf::from(
            std::env::var_os("MAGNITUDE_CATALOG_BUNDLE").expect("set MAGNITUDE_CATALOG_BUNDLE"),
        );
        let unsupported = BackendName::ALL
            .into_iter()
            .flat_map(|backend| {
                visit_catalog_kernels(&bundle, backend, |_, _| {})
                    .unwrap_or_else(|error| panic!("{}: {error:#}", backend.as_str()))
                    .into_iter()
                    .map(move |(model, reason)| format!("{} {model}: {reason}", backend.as_str()))
            })
            .collect::<Vec<_>>();
        assert!(unsupported.is_empty(), "{unsupported:#?}");
    }
}
