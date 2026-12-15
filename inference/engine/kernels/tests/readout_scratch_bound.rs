//! Issue #355. Wide readout pays only for the selected workspace. Narrow
//! projections must still be able to partition K and merge their partials.

#[path = "common/evaluate.rs"]
mod evaluate;
#[path = "common/formation.rs"]
mod formation;

use formation::{floor, selected_workspace, shape_bindings};
use magnitude_kernels::entries::{
    attention_output, project_rows, readout_head_rows, readout_project_rows,
};
use seismic::kernel::{DeviceSpec, KernelEntry, RegionEntrySourceSpec};
use seismic::{BackendName, Element};
use seismic_lang::registry::Layout;
use seismic_runtime::execution::step_graph::builder::plan_region_entries;
use seismic_schedule::planning::providers::{ContractMapPayload, TypedOpExecutionPayload};
use seismic_schedule::SplitReduceRole;

/// Vary only the number of independent execution domains. Other capabilities
/// stay at the backend floor so these tests do not require accelerator access.
fn target(backend: BackendName, units: u32) -> DeviceSpec {
    let device = floor(backend);
    let mut hierarchy = device.hierarchy().clone();
    hierarchy.execution_domain_ids = (0..units).collect();
    device.with_hierarchy(hierarchy).unwrap()
}

#[test]
fn wide_vocab_readout_prunes_dead_split_k_scratch_across_gpu_backends() {
    // Qwen3.5-4B + DFlash. Two F32 partials per logit cost 953,548,800
    // bytes. Four cost 1,907,097,600. These limits allow normalization and
    // packed tables while excluding even a single abandoned logit buffer.
    const ROWS: u32 = 480;
    const VOCAB: u32 = 248_320;
    const WIDTH: u32 = 2560;
    let bf16 = Element::bf16();
    let packed = Element::stored("q2g64", Layout::Rows16).unwrap();
    for device in [
        target(BackendName::Vulkan, 80),
        floor(BackendName::Vulkan),
        target(BackendName::Metal, 20),
        target(BackendName::Metal, 80),
        target(BackendName::Cuda, 82),
        target(BackendName::Cuda, 170),
    ] {
        let limit = match device.dialect_floor() {
            seismic_operand::DialectVersionFloor::MetalMsl { .. } => 128 << 20,
            _ => 16 << 20,
        };
        for ow in [bf16, packed] {
            let project = selected_workspace::<readout_project_rows::Entry>(
                &device,
                &readout_project_rows::Spec {
                    a: bf16,
                    ow,
                    has_token_rows: false,
                    has_weight_scale: false,
                    precision: Default::default(),
                },
                "O",
                &[("O", ROWS), ("V", VOCAB), ("D", WIDTH), ("S", VOCAB)],
                &[("weight", &[VOCAB, WIDTH]), ("logits", &[ROWS, VOCAB])],
            );
            let head = selected_workspace::<readout_head_rows::Entry>(
                &device,
                &readout_head_rows::Spec {
                    a: bf16,
                    nw: bf16,
                    ow,
                    has_norm: true,
                    has_weight_scale: false,
                    softcap: None,
                    precision: Default::default(),
                },
                "M",
                &[
                    ("M", ROWS),
                    ("O", ROWS),
                    ("V", VOCAB),
                    ("D", WIDTH),
                    ("PT", 1),
                ],
                &[("norm", &[WIDTH]), ("out", &[ROWS, VOCAB])],
            );
            for result in [project, head] {
                let bytes = result.padded_bytes;
                assert!(
                    bytes <= limit,
                    "{} on {:?} (units={}, OW={ow:?}) reserved {bytes} B, limit {limit} B",
                    result.program.entry_name(),
                    result.program.target(),
                    device.hierarchy().execution_domain_ids.len()
                );
            }
        }
    }
}

/// These entries each have one contraction and no other reduction. A
/// split-K candidate must carry two dependent launches for that same
/// contraction and reserve the partials. A generic temporary, two unrelated
/// launches or a scheduling hint alone cannot establish that it is runnable.
fn admits_split_k<E: KernelEntry>(
    device: &DeviceSpec,
    spec: &E::Spec,
    dims: &[(&str, u32)],
    columns: &str,
) -> bool {
    let bindings = shape_bindings::<E>(spec, dims);
    let rows = bindings.known_dims["M"];
    let groups = bindings.known_dims.get("G").copied().unwrap_or(1);
    let output_elements =
        u64::from(rows) * u64::from(groups) * u64::from(bindings.known_dims[columns]);
    let precision = E::spec_precision(spec);
    let entry = RegionEntrySourceSpec {
        source: E::SOURCE_MODULE,
        entry_name: E::ENTRY_NAME.to_owned(),
        bindings,
        precision: precision.clone(),
        port_wires: vec![],
        barrier_flags: Default::default(),
        shared_input_key: None,
        parallel_domain: Default::default(),
        resource_estimate: Default::default(),
    };
    let search = plan_region_entries(
        &[entry],
        evaluate::row_regime(rows as usize),
        rows,
        device,
        precision,
        &Default::default(),
        None,
    )
    .unwrap_or_else(|e| {
        panic!(
            "{} {dims:?} on {:?}: {e}",
            E::ENTRY_NAME,
            device.dialect_floor()
        )
    });
    // The arena retains the production candidates that passed realization
    // and coverage verification. The fastest one need not use a split.
    let mut admitted = false;
    for (_, candidate) in search.arena.iter() {
        for sub in &candidate.origin_sub_dags {
            let TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractMultiRowWarp {
                realization,
                ..
            }) = &sub.alternative.payload
            else {
                continue;
            };
            let Some(split) = &realization.split else {
                continue;
            };
            let parts = split.partitions;
            assert!(parts >= 2);
            let [first, second] = &sub.phase_provenance[..] else {
                panic!("{} must have partial and merge phases", E::ENTRY_NAME);
            };
            assert_eq!(
                split.role(first.local_launch_index),
                SplitReduceRole::Partial
            );
            assert_eq!(
                split.role(second.local_launch_index),
                SplitReduceRole::Merge
            );
            let partial = first.physical_launch_index;
            let merge = second.physical_launch_index;
            assert_eq!(sub.launch_indices, [partial, merge]);
            assert_ne!(partial, merge);
            assert!(
                candidate
                    .internal_edges
                    .iter()
                    .any(|e| { e.from == partial as usize && e.to == merge as usize }),
                "merge must consume the partial launch"
            );
            let launch = |index: u32| &candidate.launch_units[index as usize];
            let z = |index| launch(index).launch_payload.physical_spec.estimated_grid[2];
            assert_eq!(z(partial), u64::from(groups) * u64::from(parts));
            assert_eq!(z(merge), u64::from(groups));
            let partial_bytes =
                u64::from(parts) * output_elements * std::mem::size_of::<f32>() as u64;
            assert!(candidate.internal_global_bytes >= partial_bytes,
                "{} {dims:?} requires {partial_bytes} B for {parts} F32 partials per output, got {}",
                E::ENTRY_NAME,candidate.internal_global_bytes);
            admitted = true;
        }
    }
    admitted
}

const GROUPED_DIMS: &[(&str, u32)] = &[("M", 4), ("G", 3), ("K", 256), ("N", 40)];

fn grouped(precision: seismic::PrecisionContract) -> project_rows::Spec {
    let a = Element::bf16();
    project_rows::Spec {
        a,
        w: a,
        y: a,
        has_weight_scale: false,
        has_weight_bound: false,
        precision,
    }
}

#[test]
fn split_requires_reassociation_and_space_for_every_group() {
    let device = target(BackendName::Vulkan, 80);
    assert!(!admits_split_k::<project_rows::Entry>(
        &device,
        &grouped(seismic::PrecisionContract::Exact),
        GROUPED_DIMS,
        "N"
    ));
    let (id, caps, mut limits, dialect, hierarchy) = device.into_parts();
    // Each group can run, but the partial grid would require G*S >= 6.
    limits.max_grid_dim[2] = 3;
    let direct_only = DeviceSpec::try_new(id, caps, limits, dialect, hierarchy).unwrap();
    assert!(!admits_split_k::<project_rows::Entry>(
        &direct_only,
        &grouped(Default::default()),
        GROUPED_DIMS,
        "N"
    ));
}

#[test]
fn narrow_under_occupied_single_projections_retain_split_k() {
    let a = Element::bf16();
    let mut missing = Vec::new();
    for (backend, units) in [
        (BackendName::Vulkan, 80),
        (BackendName::Metal, 40),
        (BackendName::Cuda, 170),
    ] {
        // Two 512 × 5120 buffers require 20 MiB of global scratch.
        if !admits_split_k::<attention_output::Entry>(
            &target(backend, units),
            &attention_output::Spec {
                a,
                ow: a,
                unrounded: false,
                has_output_scale: false,
                has_output_bound: false,
                precision: Default::default(),
            },
            &[("M", 512), ("D", 5120), ("Q", 8), ("W", 1024)],
            "D",
        ) {
            missing.push(("attention_output", backend, units));
        }
    }
    for (backend, units) in [(BackendName::Vulkan, 80), (BackendName::Metal, 20)] {
        if !admits_split_k::<project_rows::Entry>(
            &target(backend, units),
            &grouped(Default::default()),
            GROUPED_DIMS,
            "N",
        ) {
            missing.push(("project_rows", backend, units));
        }
    }
    assert!(
        missing.is_empty(),
        "no admitted split-K partial + merge for {missing:?}"
    );
}
