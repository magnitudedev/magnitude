//! Serving envelopes are the maxima of the physical typed programs for
//! the admitted shape classes. Check every draft method, codec, placement,
//! proposal width and target against individually formed classes.

use super::catalog::{recorded_substrate, served_drafted_targets, LIMITS};
use crate::programs::graph::draft::DraftCensus;
use crate::programs::native_draft::{draft_graph_classes, DraftGeometry, PreparedDraftGraphs};
use crate::{
    resident_layout, ComponentSelection, DraftWidths, ExecutionPath, ModelLoadPlan, PlannedMethod,
    ResourceCapacity, ResourcePlanner,
};
use magnitude_state::{kv_codec_policy, KvCodec};
use seismic::BackendName;
use std::collections::BTreeSet;

/// The codecs a native load may serve: the native path refuses rotated
/// K4/V4 (`ExecutionPlan::backend_plan`).
const NATIVE_CODECS: [KvCodec; 2] = [KvCodec::Dense, KvCodec::AffineK8V4];

fn every_served_draft_matches_individual_shape_censuses(backend: BackendName) {
    let selection = ComponentSelection {
        head: true,
        vision: false,
    };
    let (mut rows, mut failures) = (0, Vec::new());
    let (mut methods, mut codecs) = (BTreeSet::new(), BTreeSet::new());
    for (name, definition, manifest) in served_drafted_targets() {
        // A separate draft only: a head drafts through its own families.
        let Some(bound) = definition.draft.as_ref() else {
            continue;
        };
        methods.insert(format!("{:?}", bound.method.variant()));
        let served_codecs = NATIVE_CODECS
            .into_iter()
            .filter(|&codec| kv_codec_policy(&definition.decoder, Some(codec)).is_ok())
            .collect::<Vec<_>>();
        codecs.extend(served_codecs.iter().map(|codec| format!("{codec:?}")));
        let proposals = crate::draft_proposals(bound);
        let widths =
            std::iter::once(DraftWidths::Adaptive).chain((0..=proposals).map(DraftWidths::Fixed));
        for widths in widths {
            let method = PlannedMethod::DFlash { proposals, widths };
            let line = format!("{name} {widths:?} {}", backend.as_str());
            let layout = resident_layout(ExecutionPath::Native, backend);
            // A target that serves derives its drafted load on every backend.
            let load = match ModelLoadPlan::derive(
                &manifest,
                &definition,
                selection,
                layout,
                method,
                LIMITS,
            ) {
                Ok(load) => load,
                Err(error) => {
                    failures.push(format!("{line}: its drafted load: {error}"));
                    continue;
                }
            };
            for &codec in &served_codecs {
                let banked = recorded_substrate(&definition, backend)
                    .ok()
                    .map(|substrate| {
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
                            })
                    });
                let loads = std::iter::once(("resident", Ok(load.clone())))
                    .chain(banked.map(|banked| ("banked", banked)));
                for (form, load) in loads {
                    let load = match load {
                        Ok(load) => load,
                        Err(error) => {
                            failures.push(format!("{line} {form} {codec:?}: its load: {error}"));
                            continue;
                        }
                    };
                    let line = format!("{line} {form} {codec:?}");
                    let device_spec =
                        crate::offline_verify::default_device_spec_for_backend(backend);
                    let state = ResourcePlanner::state_plan(
                        &definition,
                        &load,
                        method,
                        codec,
                        LIMITS,
                        ResourceCapacity {
                            domain_bytes: 64 << 30,
                            tensor_operations: crate::TensorOperations::from_device_spec(
                                &device_spec,
                            ),
                            allocations: seismic::NativeAllocations::EXACT,
                        },
                    )
                    .unwrap_or_else(|error| panic!("{line}: its state plans: {error}"));
                    let programs = load
                        .program_plan(&definition, codec)
                        .unwrap_or_else(|error| panic!("{line}: its programs plan: {error}"));
                    let plan = programs
                        .draft()
                        .unwrap_or_else(|| panic!("{line}: a separate draft plans a program"));
                    let geometry = DraftGeometry::new(&definition, state.head_state().unwrap())
                        .unwrap_or_else(|error| panic!("{line}: its draft geometry: {error}"));
                    let classes = draft_graph_classes(
                        LIMITS,
                        method.draft_rows(),
                        &method.block_widths(),
                        bound,
                        plan.has_bank(),
                    )
                    .unwrap_or_else(|error| panic!("{line}: its draft classes: {error}"));
                    rows += 1;
                    if let Err(error) = check_classes(backend, &classes, |catalog, classes| {
                        PreparedDraftGraphs::census(
                            catalog,
                            &load,
                            plan,
                            &geometry,
                            classes.iter().copied(),
                        )
                    }) {
                        failures.push(format!("{line}: {error}"));
                    }
                }
            }
        }
    }
    assert!(rows > 0, "no served drafts across {methods:?}, {codecs:?}");
    assert!(
        failures.is_empty(),
        "{} of {rows} rows differ:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
#[ignore = "the served catalog's headers: run on a rig host"]
fn every_served_draft_matches_individual_shape_censuses_on_cpu() {
    every_served_draft_matches_individual_shape_censuses(BackendName::Cpu);
}

#[test]
#[ignore = "the served catalog's headers: run on a rig host"]
fn every_served_draft_matches_individual_shape_censuses_on_metal() {
    every_served_draft_matches_individual_shape_censuses(BackendName::Metal);
}

#[test]
#[ignore = "the served catalog's headers: run on a rig host"]
fn every_served_draft_matches_individual_shape_censuses_on_cuda() {
    every_served_draft_matches_individual_shape_censuses(BackendName::Cuda);
}

#[test]
#[ignore = "the served catalog's headers: run on a rig host"]
fn every_served_draft_matches_individual_shape_censuses_on_vulkan() {
    every_served_draft_matches_individual_shape_censuses(BackendName::Vulkan);
}

/// A production family can share a subprogram among several classes. The
/// family and individually declared classes must agree on its specialization
/// set and the maximum storage in each lease.
pub(crate) fn check_classes<C>(
    backend: BackendName,
    classes: &[C],
    mut census: impl FnMut(
        &mut DraftCensus,
        &[C],
    ) -> Result<(crate::ProgramStorage, usize), crate::SubmitError>,
) -> Result<crate::ProgramStorage, String> {
    if classes.is_empty() {
        return Err("an admitted family needs a graph class".into());
    }
    let new = || DraftCensus::for_backend(seismic::PrecisionContract::Exact, backend);
    let mut family = new();
    let actual = census(&mut family, classes).map_err(|e| e.to_string())?;
    let mut singles = new();
    let mut expected = (crate::ProgramStorage::default(), 0usize);
    for class in classes {
        let (storage, count) =
            census(&mut singles, std::slice::from_ref(class)).map_err(|e| e.to_string())?;
        expected = (expected.0.most(storage), expected.1.max(count));
    }
    if actual != expected || family.kernels != singles.kernels {
        return Err(format!(
            "family {actual:?} with {} specializations, individual classes {expected:?} with {}",
            family.kernels.len(),
            singles.kernels.len()
        ));
    }
    if family.calls.len() != family.weights.len() || family.calls.is_empty() {
        return Err("missing typed calls or weight census".into());
    }
    Ok(actual.0)
}
