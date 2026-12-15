//! Regressions coupling several production entries. Each input is small
//! enough for identical integer arithmetic on the CPU and every GPU.
use super::*;
use entries::{routed_experts, routed_group, routed_pass_map};
use seismic::PrecisionContract;

/// 411 choices cross six histogram chunk boundaries. Each expert has a
/// partial final tile and every row permutes the expert order. Two passes
/// reuse the same scratch slot, visiting the last expert before the first.
#[test]
fn grouped_experts_preserve_other_windows_and_partial_tiles() {
    const M: u64 = 137;
    const T: u64 = 32;
    const E: u64 = 3;
    const PER_EXPERT: u64 = M.div_ceil(T);
    const B: u64 = E * PER_EXPERT;
    let _placement = crate::test_support::process_placement();
    let device = crate::test_support::open_backend(
        &seismic::Devices::discover(&[]).unwrap(),
        seismic::testing::requested_backend().unwrap_or(seismic::BackendName::Cpu),
    )
    .unwrap();
    let f = Element::f32();
    let charges = Charges::tally(&device);
    let regime = RowRegime::Prefill;
    let catalog = TargetCatalog::new(device).unwrap();
    let group = routed_group::Spec {
        precision: PrecisionContract::Exact,
    };
    let map = routed_pass_map::Spec {
        precision: PrecisionContract::Exact,
    };
    let experts = routed_experts::Spec {
        act: routed_experts::GluActivation::Relu,
        glu_limit: None,
        gate_cap: None,
        up_cap: None,
        a: f,
        egw: f,
        euw: f,
        edw: f,
        has_records_gate: true,
        has_records_up: true,
        has_records_down: true,
        has_gate_scale: false,
        has_up_scale: false,
        precision: PrecisionContract::Exact,
    };
    let specs = DiagnosticSpecs::default();
    let probes = RefCell::new(Vec::new());
    let check = Checks {
        audit: None,
        comparison_failed: &std::cell::Cell::new(false),
        charges: &charges,
        catalog: &catalog,
        specs: &specs,
        probes: &probes,
        regime,
    };
    let route_ids: Vec<i32> = (0..M)
        .flat_map(|row| (0..E).map(move |i| ((row + i) % E) as i32))
        .collect();
    let routes = check.signed(&[M, E], &route_ids).unwrap();
    let mut counts = check.zeros(Element::u32(), &[E]).unwrap();
    let mut order = check.zeros(Element::i32(), &[B, T]).unwrap();
    let mut inverse = check.zeros(Element::i32(), &[M, E]).unwrap();
    let mut blocks = check.zeros(Element::u32(), &[B]).unwrap();
    let mut used = check.zeros(Element::u32(), &[1]).unwrap();
    check
        .run::<routed_group::Entry>(
            &group,
            &routed_group::Args {
                first: 0,
                active_rows: M as u32,
                routes: CertifiedTensor::host(&routes),
                counts: &mut counts,
                order: &mut order,
                inverse: &mut inverse,
                blocks: &mut blocks,
                used: &mut used,
            },
            &[],
        )
        .unwrap();
    let row_stride = PER_EXPERT * T;
    let expected_inverse: Vec<_> = route_ids
        .iter()
        .enumerate()
        .map(|(index, &e)| (e as u64 * row_stride + index as u64 / E) as u32)
        .collect();
    check
        .expect_words("routed_group", &inverse, &expected_inverse)
        .unwrap();
    check
        .expect_words("routed_group", &counts, &[M as u32; E as usize])
        .unwrap();
    check
        .expect_words("routed_group", &used, &[B as u32])
        .unwrap();
    let expected_blocks: Vec<_> = (0..B).map(|b| (b / PER_EXPERT) as u32).collect();
    check
        .expect_words("routed_group", &blocks, &expected_blocks)
        .unwrap();
    let expected_order: Vec<_> = (0..B * T)
        .map(|idx| {
            let row = idx % row_stride;
            if row < M { row as u32 } else { u32::MAX }
        })
        .collect();
    check
        .expect_words("routed_group", &order, &expected_order)
        .unwrap();
    for tensor in [&blocks, &order] {
        record_host_tensor_shadow(tensor, &tensor.read_to_host().unwrap());
    }
    let row_value = |row: u64| (row % 7 + 1) as f32;
    let inputs: Vec<_> = (0..M).flat_map(|r| [row_value(r), 0.]).collect();
    let normalized = check.tensor(f, &[M, 2], &inputs).unwrap();
    let bank_map = check.signed(&[E], &[-1, 0, -1]).unwrap();
    let ones = check.tensor(f, &[1, 2, 2], &[1.; 4]).unwrap();
    let bank_down = check.tensor(f, &[1, 2, 2], &[2.; 4]).unwrap();
    let mut scratch = check.tensor(f, &[1, 2, 2], &[4.; 4]).unwrap();
    let mut out = check
        .tensor(f, &[B, T, 2], &[-7.; (B * T * 2) as usize])
        .unwrap();
    for (pass, window) in [[-1, -2, 0], [0, -1, -1]].into_iter().enumerate() {
        if pass == 1 {
            scratch.write_from_host(&dense_bytes(f, &[1.; 4])).unwrap();
        }
        let mut resolved = check.zeros(Element::i32(), &[E]).unwrap();
        let window = check.signed(&[E], &window).unwrap();
        check
            .run::<routed_pass_map::Entry>(
                &map,
                &routed_pass_map::Args {
                    bank_map: CertifiedTensor::host(&bank_map),
                    window: CertifiedTensor::host(&window),
                    resolved: &mut resolved,
                },
                &[("R", 1), ("S", 1)],
            )
            .unwrap();
        record_host_tensor_shadow(&resolved, &resolved.read_to_host().unwrap());
        check
            .run::<routed_experts::Entry>(
                &experts,
                &routed_experts::Args {
                    normalized: &normalized,
                    order: CertifiedTensor::host(&order),
                    blocks: CertifiedTensor::host(&blocks),
                    used: &used,
                    placement: CertifiedTensor::host(&resolved),
                    expert_gate: &ones,
                    expert_up: &ones,
                    expert_down: &scratch,
                    records_gate: Some(&ones),
                    records_up: Some(&ones),
                    records_down: Some(&bank_down),
                    gate_scale: None,
                    up_scale: None,
                    out: &mut out,
                },
                &[],
            )
            .unwrap();
        let expected: Vec<f32> = (0..B * T)
            .flat_map(|idx| {
                let row = idx % row_stride;
                let expert = idx / row_stride;
                let value = if row >= M || (expert == 0 && pass == 0) {
                    -7.
                } else {
                    2. * row_value(row).powi(2) * (1u32 << expert) as f32
                };
                [value, value]
            })
            .collect();
        check.expect("routed_experts", &out, &expected).unwrap();
    }
}

/// Gate B: live Metal qualification of `gated_delta` and `kimi_delta` under
/// the default serving precision contract (matching `qwen3.5-4b:gguf:q4` on
/// `m5-pro-01`) in both Decode (`M = 1`) and Prefill (`M = 32`).
#[test]
fn metal_qualifies_all_ragged_recurrent_and_ssm_mixers() {
    let _placement = crate::test_support::process_placement();
    let devices = seismic::Devices::discover(&[]).unwrap();
    let Ok(device) = crate::test_support::open_backend(&devices, seismic::BackendName::Metal)
    else {
        return;
    };
    let charges = Charges::tally(&device);
    let catalog = TargetCatalog::with_precision(device, PrecisionContract::default()).unwrap();
    let specs = DiagnosticSpecs::default();
    let probes = RefCell::new(Vec::new());
    let check = Checks {
        audit: None,
        comparison_failed: &std::cell::Cell::new(false),
        charges: &charges,
        catalog: &catalog,
        specs: &specs,
        probes: &probes,
        regime: RowRegime::Decode,
    };
    mixer::qualify_recurrent_mixers_for_test(&check)
        .expect("gated_delta and kimi_delta must qualify cleanly on live Metal");
}

/// Full `qwen3.5-4b:gguf:q4` live Metal + calibrated offline CUDA `sm_120`
/// qualification gate exercising BOTH `KvCodec::AffineK8V4` and `KvCodec::Dense`
/// across every target section (embedding, streams, projections, gated_delta +
/// attention_kv Decode/Prefill, feed-forward, readout, sampling, imports, state copies)
/// including GPU `authorize_selection` and static `BarrierSites` reconciliation.
#[test]
fn qwen35_4b_full_qualification_audit_metal_and_cuda_sm120() {
    use crate::native::preparation::ordinary_steps;
    use crate::programs::decoder::{TargetStepInputs, bind::RegionWeights};
    use crate::{ComponentSelection, ModelLoadPlan, PlannedMethod};
    use magnitude_family_contracts::ModelFamily;
    use magnitude_state::KvCodec;
    use seismic::{DeviceId, Layout};

    if std::env::var_os("MAGNITUDE_CATALOG_HEADERS").is_none() {
        return;
    }
    let identity = magnitude_artifacts::PackageIdentity {
        target: magnitude_artifacts::ArtifactIdentity([7; 32]),
        projector: None,
    };
    let target = magnitude_family_common::headers::target("qwen3.5-4b:gguf:q4");
    let mut definition = magnitude_family_qwen35::Qwen35Family
        .inspect(&target, None, identity)
        .unwrap();
    definition.decoder.context_limit = 4096;
    let manifest = magnitude_artifacts::PackageManifest {
        identity,
        target: magnitude_artifacts::ComponentManifest {
            files: vec![magnitude_artifacts::ComponentFile {
                path: "qwen3.5-4b-q4.gguf".into(),
                size: target.tensors.iter().map(|t| t.nbytes).sum(),
            }],
            identity: identity.target,
            tensors: target.tensors.clone(),
        },
        projector: None,
        draft: None,
    };
    let mut limits = crate::domain::fixtures::limits(512, 4, false);
    limits.max_launch_slots = 4;
    let cuda_load = ModelLoadPlan::derive(
        &manifest,
        &definition,
        ComponentSelection {
            head: false,
            vision: false,
        },
        Layout::Mma16,
        PlannedMethod::Plain,
        limits.clone(),
    )
    .unwrap();
    let metal_load = ModelLoadPlan::derive(
        &manifest,
        &definition,
        ComponentSelection {
            head: false,
            vision: false,
        },
        Layout::Rows32,
        PlannedMethod::Plain,
        limits,
    )
    .unwrap();
    let precision = crate::ResolvedNumericalProfile::standard().contract();

    let _placement = crate::test_support::process_placement();
    let devices = seismic::Devices::discover(&[]).unwrap();
    let cpu = crate::test_support::open_backend(&devices, seismic::BackendName::Cpu).unwrap();
    let cpu_catalog = TargetCatalog::with_precision(cpu, precision.clone()).unwrap();
    let cuda_spec = seismic::step::assessment::InspectionTarget::Cuda {
        properties: None,
        capability: (12, 0),
    }
    .spec();
    let metal_device = crate::test_support::open_backend(&devices, seismic::BackendName::Metal).ok();
    let metal_charges = metal_device.as_ref().map(Charges::tally);
    let metal_catalog = metal_device
        .map(|d| TargetCatalog::with_precision(d, precision.clone()).unwrap());

    for codec in [KvCodec::AffineK8V4, KvCodec::Dense] {
        // 1. Offline calibrated CUDA sm_120 (Layout::Mma16) bind + authorize_selection + BarrierSites audit.
        let cuda_programs = cuda_load.program_plan(&definition, codec).unwrap();
        let mut cuda_diagnostics = DiagnosticSpecs::default();
        for key in ordinary_steps(cuda_programs.target(), &precision, limits.max_launch_rows) {
            TargetStepInputs::build(
                DeviceId(0),
                &definition.decoder,
                cuda_programs.target(),
                RegionWeights::Planned(&cuda_load),
                None,
                &key,
                TargetStepInputs::DEFAULT_CAPTURE,
                Some(&mut cuda_diagnostics),
            )
            .unwrap();
        }
        let cuda_entries = inspect_probe_bindings(
            &cpu_catalog,
            &cuda_spec,
            definition.decoder.hidden,
            &cuda_programs,
            &cuda_diagnostics,
        )
        .unwrap_or_else(|e| panic!("qwen3.5-4b {codec:?} CUDA sm_120 (Mma16) bind audit failed: {e:?}"));
        let cuda_failures: Vec<String> = cuda_entries
            .into_iter()
            .filter_map(|(entry, regime, res)| {
                res.err().map(|e| format!("{codec:?} cuda_sm120 {entry} {regime:?}: {e}"))
            })
            .collect();
        assert!(
            cuda_failures.is_empty(),
            "qwen3.5-4b {codec:?} CUDA sm_120 (Mma16) qualification bind/barrier failures:\n{}",
            cuda_failures.join("\n")
        );

        // 2. Live Metal Apple10 (Layout::Rows32) numerical + execution qualification (when Metal device present).
        if let (Some(charges), Some(catalog)) = (&metal_charges, &metal_catalog) {
            let metal_programs = metal_load.program_plan(&definition, codec).unwrap();
            let mut metal_diagnostics = DiagnosticSpecs::default();
            for key in ordinary_steps(metal_programs.target(), &precision, limits.max_launch_rows) {
                TargetStepInputs::build(
                    DeviceId(0),
                    &definition.decoder,
                    metal_programs.target(),
                    RegionWeights::Planned(&metal_load),
                    None,
                    &key,
                    TargetStepInputs::DEFAULT_CAPTURE,
                    Some(&mut metal_diagnostics),
                )
                .unwrap();
            }
            let report = qualify_target(charges, &metal_programs, catalog, &metal_diagnostics)
                .unwrap_or_else(|e| {
                    panic!("qwen3.5-4b {codec:?} must qualify cleanly on live Metal (Rows32): {e:?}")
                });
            assert!(
                report.cases.contains(&QualificationCase::TargetAttention),
                "expected TargetAttention in {codec:?} Metal report: {:?}",
                report.cases
            );
        }
    }
}
