//! Verify physical decoder storage for every served catalog variant.

use super::catalog::{
    LIMITS, SELECTION, bind_catalog_draft, catalog_method, recorded_substrate,
    refused_by_the_device, serves, target_manifest,
};
use crate::{
    AssessmentGraphResourceBounds, ComponentSelection, ExecutionPath, ModelLoadPlan, PlanError,
    UnstreamedExperts, resident_layout,
};
use magnitude_artifacts::catalog_headers::ComponentRole;
use magnitude_artifacts::{ArtifactIdentity, ComponentFile, ComponentManifest, PackageIdentity};
use magnitude_family_common::headers;
use magnitude_family_registry::FAMILIES;
use magnitude_state::KvCodec;
use seismic::BackendName;

/// The production bound takes a shortcut over history segment classes.
/// Compute every decoder class independently and require exact per-contract
/// maxima for plain, drafted, resident and banked forms.
fn every_served_target_outlines_its_family_as_its_load_lays_it_out(backend: BackendName) {
    let identity = PackageIdentity {
        target: ArtifactIdentity([7; 32]),
        projector: None,
    };
    let served = serves();
    let (mut rows, mut failures) = (0u32, Vec::new());
    let index = headers::index();
    for component in index
        .iter()
        .filter(|component| component.role == ComponentRole::Target)
    {
        let name = component.model.as_str();
        if !served(name) {
            continue;
        }
        let target = headers::component(component);
        let family = FAMILIES
            .iter()
            .find(|family| family.recognizes(&target))
            .unwrap_or_else(|| panic!("{name}: a family recognizes the served target"));
        let declared = family
            .inspect(&target, None, identity)
            .unwrap_or_else(|error| panic!("{name}: its family inspects it: {error}"));
        if crate::operators::admit(&declared, false).is_err() {
            continue;
        }
        // Plain, with its embedded heads, and with its catalog draft.
        let mut loads = vec![("plain", SELECTION, declared.clone(), None)];
        if declared.head.is_some() {
            loads.push((
                "mtp",
                ComponentSelection {
                    head: true,
                    vision: false,
                },
                declared.clone(),
                None,
            ));
        }
        let draft = index
            .iter()
            .find(|draft| draft.model == component.model && draft.role == ComponentRole::Draft);
        if let Some(draft) = draft {
            let directory = headers::component(draft);
            let definition = bind_catalog_draft(*family, &declared, &directory)
                .unwrap_or_else(|error| panic!("{name}: its catalog draft binds: {error}"));
            let manifest = ComponentManifest {
                files: vec![ComponentFile {
                    path: draft.file().to_path_buf(),
                    size: directory.tensors.iter().map(|tensor| tensor.nbytes).sum(),
                }],
                identity: ArtifactIdentity([9; 32]),
                tensors: directory.tensors.clone(),
            };
            loads.push((
                "drafter",
                ComponentSelection {
                    head: true,
                    vision: false,
                },
                definition,
                Some(manifest),
            ));
        }
        for (method, selection, definition, draft) in loads {
            if crate::operators::admit(&definition, selection.head).is_err() {
                continue;
            }
            let manifest = magnitude_artifacts::PackageManifest {
                draft,
                ..target_manifest(component.file(), &target, identity)
            };
            let layout = resident_layout(ExecutionPath::Native, backend);
            let planned = catalog_method(&definition, selection.head);
            // A load need not have a resident form on every backend.
            let Ok(load) =
                ModelLoadPlan::derive(&manifest, &definition, selection, layout, planned, LIMITS)
            else {
                continue;
            };
            // Experts are banked where they stream: a model that routes
            // none, or a device that streams none, has no banked form.
            let banked = match recorded_substrate(&definition, backend) {
                Ok(substrate) => Some(
                    load.bank_floor(&definition, 1, LIMITS.flights(), substrate)
                        .and_then(|floor| {
                            load.clone().with_expert_bank(
                                &definition,
                                floor,
                                None,
                                1,
                                LIMITS.flights(),
                                substrate,
                            )
                        }),
                ),
                Err(PlanError::Unstreamed(reason))
                    if matches!(reason, UnstreamedExperts::Unrouted)
                        || refused_by_the_device(&reason) =>
                {
                    None
                }
                Err(error) => Some(Err(error)),
            };
            let forms = std::iter::once(("resident", Ok(load)))
                .chain(banked.map(|banked| ("banked", banked)));
            for (form, load) in forms {
                let line = format!("{name} {method} {} {form}", backend.as_str());
                let program = match load.and_then(|load| {
                    let program = load.program_plan(&definition, KvCodec::AffineK8V4)?;
                    Ok((load, program))
                }) {
                    Ok(planned) => planned,
                    Err(error) => {
                        failures.push(format!("{line}: it plans: {error}"));
                        continue;
                    }
                };
                let (load, program) = program;
                let check = || -> Result<(), String> {
                    let device_spec =
                        crate::offline_verify::default_device_spec_for_backend(backend);
                    let state = crate::offline_verify::offline_state_plan(
                        &definition,
                        &load,
                        planned,
                        KvCodec::AffineK8V4,
                        LIMITS,
                        &device_spec,
                    )?;
                    let graph = AssessmentGraphResourceBounds::derive(
                        &definition,
                        &load,
                        &state,
                        planned,
                        KvCodec::AffineK8V4,
                        LIMITS,
                        backend,
                    )
                    .map_err(|error| error.to_string())?;
                    let streamed = load.target().iter().any(|weight| {
                        weight.role.kind == magnitude_family_contracts::WeightKind::Embedding
                            && weight.streamed().is_some()
                    });
                    let mut peak = [0u64; 11];
                    let sizes = |a: crate::memory::ClaimDemand,
                                 b: crate::memory::ClaimDemand,
                                 largest: u64| {
                        [
                            a.device, a.upload, a.shared, a.staged, a.host, b.device, b.upload,
                            b.shared, b.staged, b.host, largest,
                        ]
                    };
                    for (class, demand) in
                        crate::planning::target_classes(program.target(), &state, LIMITS)
                    {
                        let storage = crate::programs::decoder::bind::target_plan_storage(
                            &definition.decoder,
                            program.target(),
                            &state,
                            class,
                            demand,
                            streamed,
                            None,
                        )?;
                        for (max, bytes) in peak.iter_mut().zip(sizes(
                            storage.activation,
                            storage.output,
                            storage.largest_allocation,
                        )) {
                            *max = (*max).max(bytes);
                        }
                    }
                    let charge = &graph.target.charge;
                    let charged = sizes(
                        charge.activation,
                        charge.output,
                        charge.largest_slot_allocation(),
                    );
                    if peak != charged || peak == [0; 11] {
                        return Err(format!("physical slots {peak:?}, assessed {charged:?}"));
                    }
                    let constants =
                        crate::programs::decoder::DecoderProgram::binding_constants_allocations(
                            &definition.decoder,
                        )?;
                    if constants != graph.target.binding_constant_allocations {
                        return Err("binding constant allocations differ".into());
                    }
                    let prepared = crate::native::target_specializations(&definition.decoder, &load, program.target(), seismic::PrecisionContract::default()).unwrap();
                    if prepared.is_empty() || !prepared.is_subset(&graph.specializations(&program))
                    {
                        return Err("missing prepared target kernels".into());
                    }
                    Ok(())
                };
                rows += 1;
                if let Err(error) = check() {
                    failures.push(format!("{line}: {error}"));
                }
            }
        }
    }
    assert!(rows > 0);
    assert!(
        failures.is_empty(),
        "{} differences:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
#[ignore = "the served catalog's headers: run on a rig host"]
fn every_served_target_outlines_its_family_as_its_load_lays_it_out_on_cpu() {
    every_served_target_outlines_its_family_as_its_load_lays_it_out(BackendName::Cpu);
}

#[test]
#[ignore = "the served catalog's headers: run on a rig host"]
fn every_served_target_outlines_its_family_as_its_load_lays_it_out_on_metal() {
    every_served_target_outlines_its_family_as_its_load_lays_it_out(BackendName::Metal);
}

#[test]
#[ignore = "the served catalog's headers: run on a rig host"]
fn every_served_target_outlines_its_family_as_its_load_lays_it_out_on_cuda() {
    every_served_target_outlines_its_family_as_its_load_lays_it_out(BackendName::Cuda);
}

#[test]
#[ignore = "the served catalog's headers: run on a rig host"]
fn every_served_target_outlines_its_family_as_its_load_lays_it_out_on_vulkan() {
    every_served_target_outlines_its_family_as_its_load_lays_it_out(BackendName::Vulkan);
}
