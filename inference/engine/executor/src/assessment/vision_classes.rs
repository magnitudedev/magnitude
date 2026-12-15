//! Verify the live tensor dependencies and peak allocation of each served projector.
use super::catalog::{LIMITS, served_targets};
use crate::programs::native_vision::{image_patch_classes, verify_vision_classes};
use crate::{
    ComponentSelection, ExecutionPath, ModelLoadPlan, PlannedMethod, ResourceLimits,
    image_cell_limit, max_image_cells, resident_layout,
};
use magnitude_artifacts::catalog_headers::ComponentRole;
use magnitude_artifacts::{
    ArtifactIdentity, ComponentFile, ComponentManifest, PackageIdentity, PackageManifest,
};
use magnitude_family_common::headers;
use magnitude_family_registry::FAMILIES;
use seismic::BackendName;
fn every_served_projector_sizes_its_live_steps(backend: BackendName) {
    let identity = PackageIdentity {
        target: ArtifactIdentity([7; 32]),
        projector: Some(ArtifactIdentity([8; 32])),
    };
    let (mut rows, mut failures) = (0, Vec::new());
    for (name, _, manifest) in served_targets() {
        let component = |role| {
            headers::index()
                .iter()
                .find(|component| component.model == name && component.role == role)
        };
        let Some(projector_component) = component(ComponentRole::Projector) else {
            continue;
        };
        let target = headers::component(component(ComponentRole::Target).expect("a served target"));
        let projector = headers::component(projector_component);
        let definition = FAMILIES
            .iter()
            .find(|family| family.recognizes(&target))
            .expect("a family recognizes the served target")
            .inspect(&target, Some(&projector), identity)
            .unwrap_or_else(|error| {
                panic!("{name}: its family inspects it with its projector: {error}")
            });
        let description = definition
            .vision
            .as_deref()
            .expect("a projector's definition has vision");
        let manifest = PackageManifest {
            identity,
            projector: Some(ComponentManifest {
                files: vec![ComponentFile {
                    path: projector_component.file().to_path_buf(),
                    size: projector.tensors.iter().map(|tensor| tensor.nbytes).sum(),
                }],
                identity: identity.projector.expect("a projector identity"),
                tensors: projector.tensors.clone(),
            }),
            ..manifest
        };
        let cells = image_cell_limit(
            &definition,
            LIMITS.max_launch_rows,
            max_image_cells(backend),
        )
        .unwrap_or_else(|error| panic!("{name}: its image cells: {error}"));
        let limits = ResourceLimits {
            max_image_cells: cells,
            ..LIMITS
        };
        // A target need not have a resident form on every backend.
        let Ok(load) = ModelLoadPlan::derive(
            &manifest,
            &definition,
            ComponentSelection {
                head: false,
                vision: true,
            },
            resident_layout(ExecutionPath::Native, backend),
            PlannedMethod::Plain,
            limits,
        ) else {
            continue;
        };
        let classes = image_patch_classes(cells, description)
            .unwrap_or_else(|error| panic!("{name}: its patch classes: {error}"));

        rows += 1;
        if let Err(error) = verify_vision_classes(&load, description, &classes) {
            failures.push(format!("{name} on {}: {error}", backend.as_str()));
        }
    }
    assert!(rows > 0);
    assert!(
        failures.is_empty(),
        "{} of {rows} rows differ:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
#[ignore = "the served catalog's headers: run on a rig host"]
fn every_served_projector_sizes_its_live_steps_on_cpu() {
    every_served_projector_sizes_its_live_steps(BackendName::Cpu);
}

#[test]
#[ignore = "the served catalog's headers: run on a rig host"]
fn every_served_projector_sizes_its_live_steps_on_metal() {
    every_served_projector_sizes_its_live_steps(BackendName::Metal);
}

#[test]
#[ignore = "the served catalog's headers: run on a rig host"]
fn every_served_projector_sizes_its_live_steps_on_cuda() {
    every_served_projector_sizes_its_live_steps(BackendName::Cuda);
}

#[test]
#[ignore = "the served catalog's headers: run on a rig host"]
fn every_served_projector_sizes_its_live_steps_on_vulkan() {
    every_served_projector_sizes_its_live_steps(BackendName::Vulkan);
}
