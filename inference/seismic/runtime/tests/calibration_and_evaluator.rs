//! Unit tests for the single shared resource-service evaluator (`planner.rs` +
//! `execution/quote.rs`) and the P0 calibration probe soundness fixes
//! (`hardware_profile.rs`).

use seismic_codegen::cpu::CpuDeviceInfo;
use seismic_lang::device::{DeviceProperties, DeviceValues};
use seismic_lang::program::DeviceId;
use seismic_operand::recipe::{StorageCapabilities, SubgroupContract, SubgroupOps};
use seismic_operand::{
    DeviceCapabilities, DevicePhysics, DeviceSpec, DialectVersionFloor, GpuScalarOp,
    GpuUniversalScalarOp, HardExecutionLimits, HostNode, MatrixElem, MemoryBackingKind,
    MemoryLevelSpec, OnChipHierarchySpec, PhysicalIdentity,
};
use seismic_runtime::compile_bridge::{
    attach_measured_hardware_profile, build_device_spec_from_discovery, CpuAmxSupport,
    OpenedDeviceBackendDiscovery,
};
use seismic_runtime::hardware_profile::{
    asymmetric_mma_init_word, build_single_cycle_permutation, estimate_two_point_slope_intercept,
    fill_non_cancelling_stream_words, HardwareProfile, StreamMeasurement, HARDWARE_PROBE_REV,
    PROBE_FMA_SEED_A, PROBE_FMA_SEED_C, PROBE_FMA_SEED_X0,
};
use seismic_runtime::execution::quote::StepQuote;
use seismic_runtime::execution::step_graph::{
    ComposedStepGraphBuilder, NodeWorkloadMetrics, StepLaunchNode, StepNodeId, StepNodeKind,
};
use seismic_schedule::planner::{
    evaluate_physical_candidates, evaluate_resource_services, ComputeDemand, MissingServiceRates,
    PhysicalCandidateSpec, ResourceServiceDemand,
};

struct DummyCpuQueries;
impl seismic_lang::device::cpu::Queries for DummyCpuQueries {
    fn worker_cores(&self) -> Option<u64> {
        Some(8)
    }
    fn bf16_tiles(&self) -> Option<bool> {
        Some(false)
    }
}

fn matrix_rates(fp: f64, signed: Option<f64>) -> seismic_runtime::hardware_profile::MatrixMeasurements {
    use seismic_operand::recipe::{MatrixAtomScope, MatrixAtomSpec, MatrixLayoutTransparency};
    let mut samples = seismic_runtime::hardware_profile::MatrixMeasurements::default();
    for (elem, acc, k, rate) in [
        (MatrixElem::F16, MatrixElem::F32, 16, Some(fp)),
        (MatrixElem::S8, MatrixElem::S32, 32, signed),
    ] {
        if let Some(tops) = rate {
            let atom = MatrixAtomSpec::new_dense(
                16, 8, k, elem, elem, acc, MatrixAtomScope::Subgroup,
                Some(32), MatrixLayoutTransparency::ExplicitLaneMap,
            );
            samples.record(&atom, 32, 64, 128, tops).unwrap();
        }
    }
    samples
}

fn sample_hardware_profile() -> HardwareProfile {
    HardwareProfile {
        stream: StreamMeasurement::from_reported_cache(128 << 20, 32 << 20, [400.0; 5]),
        working_set_reads: Vec::new(),
        launch_trials: Vec::new(),
        traversal_trials: Vec::new(),
        vector_samples: Vec::new(),
        l2_bw_gb_s: Some(1200.0),
        vec_fp32_tflops: 20.0,
        matrix: matrix_rates(160.0, Some(320.0)),
        launch_overhead_us: 3.5,
        l1d_bytes: 0,
    }
}

fn sample_device_spec(_hp: &HardwareProfile) -> DeviceSpec {
    let l2_bytes = Some(32 * 1024 * 1024);
    DeviceSpec::try_new(
        PhysicalIdentity::Registry(0),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: seismic_operand::recipe::cuda_matrix_candidates(80, false, false)
                .into_iter().filter(|atom| atom.acc != MatrixElem::F16).collect(),
            packed_dots: Vec::new(),
            storage: StorageCapabilities::default(),
            float_controls: Default::default(),
            execution_mode_edges: Vec::new(),
        },
        HardExecutionLimits {
            max_threads_per_cta: 1024,
            max_local_size: [1024, 1024, 64],
            residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                max_ctas_per_sm: 8,
                max_warps_per_sm: 32,
                max_regs_per_thread: 255,
                max_regs_per_sm: 65_536,
                reg_alloc_granularity: 4,
            }),
            max_smem_bytes_per_cta: 64 * 1024,
            max_static_smem_bytes_per_cta: 64 * 1024,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [2_147_483_647, 65_535, 65_535],
            min_buffer_alignment_bytes: 256,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: Some(32),
        },
        DialectVersionFloor::CudaPtx {
            sm_arch: 80,
            ptx_major: 7,
            ptx_minor: 0,
        },
        OnChipHierarchySpec {
            memory_levels: vec![
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Workgroup,
                    level_name: "smem".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: Some(64 * 1024),
                    shared_pool_id: None,
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::L2,
                    level_name: "l2".into(),
                    backing: MemoryBackingKind::CacheBacked,
                    capacity_bytes: l2_bytes,
                    shared_pool_id: None,
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Dram,
                    level_name: "dram".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: None,
                    shared_pool_id: None,
                },
            ],
            shared_pools: Vec::new(),
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..32).collect(),
        },
    )
    .expect("valid sample DeviceSpec")
}

// Synthetic service census. The two declared atoms are exactly those
// exercised by matrix_rates. Device-wide rates use ops/ns and bytes/ns.
// This fixture issues 800 bytes/ns, stages 1000 bytes/ns, and exposes
// 32 worker groups with 50 ns workgroup and 10 ns subgroup barriers.
fn sample_physics(
    spec: &DeviceSpec,
    hp: &HardwareProfile,
) -> Result<DevicePhysics, seismic_operand::CalibrationFailure> {
    use seismic_operand::PhysicalService::*;
    DevicePhysics::test_fixture(spec, |service| Ok(match service {
        DramRead => hp.dram_bw_gb_s().ok_or("missing stream")?,
        L2Read => hp.l2_bw_gb_s.ok_or("missing cache")?,
        VectorF32 => hp.vec_fp32_tflops * 1e3,
        LoadStore => 800.0,
        WorkgroupMemory => 1000.0,
        WorkgroupBarrier => 50.0,
        SubgroupBarrier => 10.0,
        Launch => hp.launch_overhead_us * 1e3,
        GpuScalar(GpuScalarOp::Universal(GpuUniversalScalarOp::Exp2F32)) => 8.0,
        GpuScalar(_) | GpuGroup | GpuFmaStep | GpuFmaWave => 2.0,
        Matrix(id) => match spec.capabilities().matrix_atoms[id.capability_index()].a {
            MatrixElem::F16 => hp.matrix.fp_tflops().ok_or("missing F16")? * 1e3,
            MatrixElem::S8 => hp.matrix.s8_tops().ok_or("missing S8")? * 1e3,
            other => panic!("unexpected test atom {other:?}"),
        },
        PackedIntDot(..) | CpuScalar(..) | CpuQ8(..) | CpuTileSession => {
            unreachable!("GPU fixture without packed dots")
        }
    }))
}

#[test]
fn gpu_issue_services_roundtrip_independent_units_and_mandatory_windows() {
    use seismic_operand::{CalibrationFailure, PhysicalService::*, SampledRate};
    let spec = sample_device_spec(&sample_hardware_profile());
    let rates = [
        (GpuGroup, SampledRate::new(1., 2., 3., 3).unwrap()),
        (GpuFmaStep, SampledRate::new(4., 5., 6., 3).unwrap().inclusive()),
        (GpuFmaWave, SampledRate::new(7., 8., 9., 3).unwrap()),
    ];
    let physics = spec.calibrate_sampled_fixture(|key| {
        if let Some((_, sample)) = rates.iter().find(|(k, _)| *k == key) {
            return Ok(*sample);
        }
        SampledRate::single(1.)
    }).unwrap();
    let restored = spec.restore_calibration(physics.observations()).unwrap();
    for (key, sample) in rates {
        assert_eq!(restored.get_samples(key).unwrap(), sample);
        let missing = DevicePhysics::test_fixture(&spec, |k| {
            if k == key { Err("absent".into()) } else { Ok(1.) }
        }).unwrap_err();
        let CalibrationFailure::Measurements(gaps) = missing else {
            panic!("missing issue service must retain its identity");
        };
        assert_eq!(gaps, [(key, "absent".to_owned())]);
    }
}

#[test]
fn gpu_scalar_uses_its_own_rate_and_bills_dispatch_once() {
    use seismic_operand::{
        CpuScalarOp::{Exp2F32, StrictDivF32},
        PhysicalService::*,
        SampledRate,
    };
    use seismic_schedule::planner::EventDemand;

    let spec = sample_device_spec(&sample_hardware_profile());
    for inclusive in [false, true] {
        let physics = spec.calibrate_sampled_fixture(|service| match service {
            GpuScalar(GpuScalarOp::Universal(GpuUniversalScalarOp::StrictDivF32)) => {
                let rate = SampledRate::single(2.)?;
                Ok(if inclusive { rate.inclusive() } else { rate })
            }
            GpuScalar(GpuScalarOp::Universal(GpuUniversalScalarOp::Exp2F32)) => {
                SampledRate::single(8.)
            }
            Launch => SampledRate::single(3000.),
            _ => SampledRate::single(1.),
        }).unwrap();
        let mut demand = ResourceServiceDemand { launch_count: 1, ..Default::default() };
        for (count, compute_us) in [(2000, 1.), (8000, 4.)] {
            demand.arithmetic.set(StrictDivF32, EventDemand::Exact(count));
            let quote = evaluate_resource_services(&demand, &physics).unwrap();
            assert_eq!(quote.launch_us, 3.);
            assert_eq!(quote.compute_us, compute_us);
            assert_eq!(quote.total_us, if inclusive { compute_us.max(3.) } else { compute_us + 3. });
        }
        demand.arithmetic = demand.arithmetic.packetize(1, 1, 1, 0);
        assert!(evaluate_resource_services(&demand, &physics).is_err());

        // Native exp2 is priced through the universal GPU scalar service table.
        assert_eq!(
            physics
                .get(GpuScalar(GpuScalarOp::Universal(
                    GpuUniversalScalarOp::Exp2F32
                )))
                .unwrap(),
            8.0
        );
        let mut exp = ResourceServiceDemand::default();
        exp.arithmetic.set(Exp2F32, EventDemand::Exact(8000));
        assert_eq!(evaluate_resource_services(&exp, &physics).unwrap().total_us, 1.);
    }
}

#[test]
fn planner_and_quote_agree_identically_via_shared_evaluator() {
    let hp = sample_hardware_profile();
    let spec = sample_device_spec(&hp);
    let physics = sample_physics(&spec, &hp).unwrap();

    // StepQuote and the raw evaluator describe unconditioned work. Compare
    // that case first, then test an underfilled launch separately.
    let flops: u64 = 200_000_000; // 0.2 GFLOPs -> 10.0 us @ 20 TFLOP/s
    let dram_bytes: u64 = 6_000_000; // 6 MB -> 15.0 us @ 400 GB/s
    let l2_bytes: u64 = 12_000_000; // 12 MB -> 10.0 us @ 1200 GB/s

    // 1. Evaluate via `schedule::planner::evaluate_physical_candidates`.
    // 32 CTAs on 32 SMs, each with eight active warps. Reserved workgroup
    // storage limits residency but no bytes are staged in this launch.
    let cand = PhysicalCandidateSpec {
        id: "shared_eval_cand".to_string(),
        block_threads: 256,
        subgroup_width: 32,
        estimated_grid: [32, 1, 1],
        smem_bytes: 48 * 1024, // 48 KiB -> 1 CTA/SM
        regs_per_thread: 64,
        union_tax_extra_regs: 0,
        compute: ComputeDemand::vector_fp32(flops as f64),
        link_us: 0.0,
        global_bytes: dram_bytes,
        l2_bytes,
        repeated_read_bytes: 0,
        instruction_demand: Default::default(),
        workgroup_traffic: Some(seismic_schedule::planner::WorkgroupTraffic::StagedPerCta(0)),
        dynamic_barriers_per_cta: seismic_schedule::planner::EventDemand::Exact(0),
        launch_count: 1,
    };
    let selected = evaluate_physical_candidates(std::slice::from_ref(&cand), &physics)
        .expect("planner evaluate_physical_candidates succeeds");
    assert_eq!(selected.cost.capacity.ctas_per_sm().unwrap(), 1);
    assert_eq!(selected.cost.capacity.active_warps_per_sm().unwrap(), 8);
    assert!(selected.cost.service_load.missing.is_empty(), "{:?}", selected.cost);

    // 2. Evaluate the exact same launch via `runtime::execution::quote::StepQuote::analyze`.
    let mut b = ComposedStepGraphBuilder::new();
    b.add_node(StepLaunchNode {
        id: StepNodeId(0),
        name: "shared_eval_cand".to_string(),
        device: DeviceId(0),
        predecessors: Vec::new(),
        pdl_eligible: false,
        kind: StepNodeKind::KernelLaunch {
            scratch_reads: Vec::new(),
            scratch_writes: Vec::new(),
            external_writes: Vec::new(),
            cascade_groups: Vec::new(),
            cert_inputs: Vec::new(),
            lease_transitions: Vec::new(),
            indirect_grid: None,
        },
        workload: NodeWorkloadMetrics {
            compute: ComputeDemand::vector_fp32(flops as f64),
            dram_bytes,
            l2_bytes,
            ..NodeWorkloadMetrics::default()
        },
    })
    .expect("add_node succeeds");
    let graph = b.finalize().expect("step graph finalizes");
    let quote = StepQuote::analyze(DeviceId(0), &physics, &graph, 0, 0, 0, 1, None)
        .expect("StepQuote::analyze succeeds");

    // 3. Evaluate directly via `evaluate_resource_services`.
    let direct = evaluate_resource_services(
        &ResourceServiceDemand {
            compute: ComputeDemand::vector_fp32(flops as f64),
            dram_bytes,
            l2_bytes,
            launch_count: 1,
            ..ResourceServiceDemand::default()
        },
        &physics,
    )
    .expect("direct evaluate_resource_services succeeds");

    // Expected: max(compute=10.0, dram=15.0, l2=10.0) + launch=3.5 = 18.5 us.
    // All three consumers MUST agree identically!
    assert!((direct.total_us - 18.5).abs() < 1e-9, "direct={direct:?}");
    assert!(
        (selected.cost.predicted_critical_path_us - direct.total_us).abs() < 1e-9,
        "planner ({}) must match direct shared evaluator ({})",
        selected.cost.predicted_critical_path_us,
        direct.total_us
    );
    assert!(
        (quote.predicted_latency_us.unwrap() - direct.total_us).abs() < 1e-9,
        "quote ({:?}) must match direct shared evaluator ({})",
        quote.predicted_latency_us,
        direct.total_us
    );

    // A single live warp does not prove a throughput penalty. The same
    // 32 CTAs still cover all 32 workers.
    let narrow = PhysicalCandidateSpec { block_threads: 32, ..cand.clone() };
    let narrow = evaluate_physical_candidates(&[narrow], &physics).unwrap();
    assert!(narrow.cost.service_load.missing.is_empty());
    assert_eq!(narrow.cost.capacity.active_warps_per_sm().unwrap(), 1);
    assert_eq!(narrow.cost.service_load.vector_fp32_us, direct.compute_us);
    assert_eq!(narrow.cost.compute_us, direct.compute_us);
    assert_eq!(narrow.cost.predicted_critical_path_us, direct.total_us);

    // Four CTAs can reach only four of the 32 workers. The conditional
    // span changes while the aggregate resource demand stays fixed.
    let partial = PhysicalCandidateSpec { estimated_grid: [4, 1, 1], ..cand.clone() };
    let partial = evaluate_physical_candidates(&[partial], &physics).unwrap();
    assert_eq!(partial.cost.service_load.vector_fp32_us, direct.compute_us);
    assert_eq!(partial.cost.service_load.dram_us, direct.dram_us);
    assert_eq!(partial.cost.compute_us, 8.0 * direct.compute_us);
    assert_eq!(partial.cost.memory_us, 8.0 * direct.dram_us);
    assert_eq!(partial.cost.predicted_critical_path_us, partial.cost.memory_us + direct.launch_us);

    // Identical allocation and barrier count with actual staging now charges
    // calibrated workgroup traffic; a GPU calibration without WorkgroupMemory fails closed.
    let staged = PhysicalCandidateSpec { workgroup_traffic: Some(seismic_schedule::planner::WorkgroupTraffic::StagedPerCta(4096)), ..cand };
    assert!(
        DevicePhysics::test_fixture(&spec, |svc| {
            if svc == seismic_operand::PhysicalService::WorkgroupMemory {
                Err("missing workgroup memory rate".into())
            } else {
                Ok(1.0)
            }
        })
        .is_err()
    );
    let priced = evaluate_physical_candidates(&[staged], &physics).unwrap();
    assert!(priced.cost.service_load.missing.is_empty());
    assert!(priced.cost.service_load.smem_us > 0.0);
}

#[test]
fn analytical_quote_preserves_footprint_and_all_unpriced_dependencies() {
    use seismic_runtime::execution::step_graph::{EventOpKind, TransferDirection};

    let transfer = || StepNodeKind::Transfer {
        direction: TransferDirection::DeviceToDevice,
        byte_len: 16,
        src_scratch: None,
        dst_scratch: None,
    };
    let barrier = StepNodeKind::EventFence {
        event_id: 0,
        kind: EventOpKind::Barrier,
    };
    let mut builder = ComposedStepGraphBuilder::new();
    for (id, device, kind) in [(0u32, 1, transfer()), (1, 0, transfer()), (2, 0, barrier)] {
        builder
            .add_node(StepLaunchNode {
                id: StepNodeId(id),
                name: format!("node_{id}"),
                device: DeviceId(device),
                predecessors: id.checked_sub(1).map(StepNodeId).into_iter().collect(),
                pdl_eligible: false,
                kind,
                workload: NodeWorkloadMetrics::default(),
            })
            .unwrap();
    }
    let graph = builder.finalize().unwrap();
    let hp = sample_hardware_profile();
    let physics = sample_physics(&sample_device_spec(&hp), &hp).unwrap();
    let quote = |id| StepQuote::analyze(DeviceId(id), &physics, &graph, 16, 0, 0, 1, None).unwrap();
    let local = quote(0);
    assert_eq!(local.peak_vram_bytes, 16);
    let mut gaps = MissingServiceRates::TRANSFER;
    gaps |= MissingServiceRates::CONTROL;
    gaps |= MissingServiceRates::REMOTE_RELEASE;
    assert_eq!(local.predicted_latency_us, Err(gaps));
    assert_eq!(local.predicted_tok_per_s(), Err(gaps));
    let idle = quote(2);
    assert_eq!(idle.predicted_latency_us, Ok(0.0));
    assert_eq!(idle.predicted_tok_per_s(), Err(MissingServiceRates::ELAPSED));
}

#[test]
fn unknown_s8_never_borrows_float_throughput_in_quote_or_evaluator() {
    let mut hp = sample_hardware_profile();
    hp.matrix = matrix_rates(160.0, None); // S8 rate is explicitly unknown

    let mut b = ComposedStepGraphBuilder::new();
    b.add_node(StepLaunchNode {
        id: StepNodeId(0),
        name: "s8_gemm".to_string(),
        device: DeviceId(0),
        predecessors: Vec::new(),
        pdl_eligible: false,
        kind: StepNodeKind::KernelLaunch {
            scratch_reads: Vec::new(),
            scratch_writes: Vec::new(),
            external_writes: Vec::new(),
            cascade_groups: Vec::new(),
            cert_inputs: Vec::new(),
            lease_transitions: Vec::new(),
            indirect_grid: None,
        },
        workload: NodeWorkloadMetrics {
            compute: ComputeDemand::unpriced_residual(1_000_000_000.0),
            dram_bytes: 1_000_000,
            l2_bytes: 0,
            ..NodeWorkloadMetrics::default()
        },
    })
    .expect("add_node succeeds");
    let graph = b.finalize().expect("step graph finalizes");

    let spec = sample_device_spec(&hp);
    let missing = sample_physics(&spec, &hp).unwrap_err();
    let seismic_operand::CalibrationFailure::Measurements(gaps) = missing else {
        panic!("expected a missing matrix observation")
    };
    let signed = spec
        .legal_matrix_atoms()
        .into_iter()
        .find(|atom| atom.spec().a == MatrixElem::S8)
        .unwrap()
        .id();
    assert!(gaps.iter().any(|(service, _)| *service == seismic_operand::PhysicalService::Matrix(signed)));

    // A calibrated atom has a real observation. The workload only names a
    // coarse class, so neither consumer can assign that atom to this graph.
    hp.matrix = matrix_rates(160.0, Some(500.0));
    let physics = sample_physics(&spec, &hp).unwrap();
    assert_eq!(physics.get(seismic_operand::PhysicalService::Matrix(signed)).unwrap(), 500_000.0);
    let unpriced = StepQuote::analyze(DeviceId(0), &physics, &graph, 0, 0, 0, 1, None).unwrap();
    assert_eq!(unpriced.predicted_latency_us, Err(MissingServiceRates::UNSUPPORTED));
    assert_eq!(unpriced.predicted_tok_per_s(), Err(MissingServiceRates::UNSUPPORTED));
    let coarse = ResourceServiceDemand {
        compute: ComputeDemand::unpriced_residual(1e9),
        dram_bytes: 1_000_000,
        launch_count: 1,
        ..Default::default()
    };
    assert!(evaluate_resource_services(&coarse, &physics).is_err());
    hp.stream = None;
    let seismic_operand::CalibrationFailure::Measurements(gaps) = sample_physics(&spec, &hp).unwrap_err() else {
        panic!("expected a missing stream observation")
    };
    assert!(gaps.iter().any(|(service, _)| *service == seismic_operand::PhysicalService::DramRead));

}

#[test]
fn target_physics_from_hardware_profile_never_clamps_matrix_or_l2() {
    // Deliberately set tc_tflops < vec_fp32_tflops and l2_bw_gb_s < stream_bw_gb_s
    // to verify neither is clamped.
    let hp = HardwareProfile {
        stream: StreamMeasurement::from_reported_cache(128 << 20, 32 << 20, [300.0; 5]),
        working_set_reads: Vec::new(),
        launch_trials: Vec::new(),
        traversal_trials: Vec::new(),
        vector_samples: Vec::new(),
        l2_bw_gb_s: Some(180.0),
        vec_fp32_tflops: 12.0,
        matrix: matrix_rates(7.5, None),
        launch_overhead_us: 2.0,
        l1d_bytes: 64 * 1024,
    };
    assert_eq!(hp.matrix.fp_tflops(), Some(7.5));
    assert_eq!(hp.vec_fp32_tflops, 12.0);

    let props = DeviceProperties::Cpu(
        seismic_lang::device::cpu::describe(&DummyCpuQueries, &Default::default())
            .expect("cpu describe"),
    );
    let _ = props.value("units");
    let cpu_info = CpuDeviceInfo {
        arch: "x86_64",
        isa: None,
        logical_cores: 8,
        physical_cores: 8,
        has_avx512vnni: false,
        has_avx512f: false,
        has_avx2: true,
        has_neon: false,
        has_neon_dotprod: false,
        has_neon_i8mm: false,
        ..Default::default()
    };
    let spec = build_device_spec_from_discovery(
        PhysicalIdentity::Host {
            machine: "test-cpu".into(),
        },
        HostNode::Node(0),
        &OpenedDeviceBackendDiscovery::Cpu {
            info: &cpu_info,
            props: Some(&props),
            has_sme2: false,
            amx: CpuAmxSupport::NONE,
        },
        Some(&hp),
    )
    .expect("build_device_spec_from_discovery must succeed");
    let mut physics = DevicePhysics::test_fixture(&spec, |_| Ok(1.0))
        .expect("valid DevicePhysics test fixture");
    attach_measured_hardware_profile(&mut physics, &hp);
    let exec_key = spec.default_executor_key();
    let tc_tflops = physics
        .pipe_rates(&exec_key)
        .expect("pipe rates must be recorded on DevicePhysics")
        .rates_gops
        .iter()
        .find_map(|(kind, rate)| match kind {
            seismic_measure::PipeKind::Matrix(_) => Some(rate.get().get() / 1e3),
            _ => None,
        })
        .expect("Matrix pipe rate must be recorded");
    assert!(
        (tc_tflops - 7.5).abs() < 1e-9,
        "tc_tflops must not be clamped against vec_fp32_tflops: got {tc_tflops}"
    );
    let l2_store_key = seismic_measure::StoreKey::new(format!("l2-cache:{}", spec.device_id()));
    let l2_bw_gb_s = physics
        .memory_tier_physics(&l2_store_key)
        .expect("l2 memory tier physics must be recorded")
        .sustained_bw_gbs
        .get()
        .get();
    assert!(
        (l2_bw_gb_s - 180.0).abs() < 1e-9,
        "l2_bw_gb_s must not be clamped against stream_bw_gb_s: got {l2_bw_gb_s}"
    );
}

#[test]
fn shared_services_sum_and_independent_services_overlap() {
    let mut hp = sample_hardware_profile();
    hp.vec_fp32_tflops = 10.0;
    hp.stream = StreamMeasurement::from_reported_cache(128 << 20, 32 << 20, [100.0; 5]);
    hp.l2_bw_gb_s = Some(500.0);
    hp.launch_overhead_us = 2.0;
    let rates = sample_physics(&sample_device_spec(&hp), &hp).unwrap();
    let demand = ResourceServiceDemand {
        compute: ComputeDemand::vector_fp32(50_000_000.0), // 5.0 us @ 10 TFLOP/s
        dram_bytes: 400_000,         // 4.0 us @ 100 GB/s
        l2_bytes: 1_500_000,         // 3.0 us @ 500 GB/s
        smem_read_bytes: 6_000_000,  // 6.0 us
        smem_write_bytes: 2_000_000, // 2.0 us -> sum on shared SMEM service = 8.0 us
        lsu_service_bytes: 4_800_000, // 6.0 us @ 800 GB/s
        barrier_count: seismic_schedule::planner::EventDemand::Exact(4),      // 2 waves * 4 * 50 ns = 0.4 us
        launch_count: 1,             // 2.0 us
        wave_efficiency: 1.0,
        waves: 2.0,
        ..ResourceServiceDemand::default()
    };
    let out = evaluate_resource_services(&demand, &rates).expect("service eval succeeds");
    assert!((out.compute_us - 5.0).abs() < 1e-9);
    assert!((out.dram_us - 4.0).abs() < 1e-9);
    assert!((out.l2_us - 3.0).abs() < 1e-9);
    assert!((out.smem_us - 8.0).abs() < 1e-9, "SMEM read+write must sum");
    assert!((out.lsu_us - 6.0).abs() < 1e-9);
    assert!(
        (out.memory_us - 8.0).abs() < 1e-9,
        "independent memory services must overlap via max"
    );
    assert!((out.barrier_us - 0.4).abs() < 1e-9);
    assert!((out.launch_us - 2.0).abs() < 1e-9);
    assert!((out.total_us - 10.4).abs() < 1e-9);
}

#[test]
fn non_cancelling_stream_words_and_checksum() {
    let mut words = vec![0u32; 4096];
    let checksum = fill_non_cancelling_stream_words(&mut words, 0xA5A5_5A5B);
    assert_ne!(checksum, 0);
    assert!(words.iter().all(|&w| w != 0), "no zero words allowed");

    // Verify wrapping sum matches checksum and no 16-byte vec4 sums to 0.
    let mut recomputed = 0u32;
    for chunk in words.chunks_exact(4) {
        let s = chunk[0]
            .wrapping_add(chunk[1])
            .wrapping_add(chunk[2])
            .wrapping_add(chunk[3]);
        recomputed = recomputed.wrapping_add(s);
    }
    assert_eq!(recomputed, checksum);
}

#[test]
fn single_cycle_permutation_covers_all_nodes_in_exactly_one_cycle() {
    for &n in &[2usize, 3, 17, 1024, 16_384] {
        let perm = build_single_cycle_permutation(n, 0x5EED_CAFE_BABE_1234);
        assert_eq!(perm.len(), n);

        let mut visited = vec![false; n];
        let mut cur = 0usize;
        let mut distinct_deltas = std::collections::HashSet::new();
        for step in 0..n {
            assert!(
                !visited[cur],
                "sub-cycle detected at step {step} for n={n}"
            );
            visited[cur] = true;
            let next = perm[cur];
            assert_ne!(next, cur, "fixed point detected at {cur} for n={n}");
            distinct_deltas.insert((next + n - cur) % n);
            cur = next;
        }
        assert_eq!(cur, 0, "cycle did not return to 0 after {n} steps");
        assert!(visited.into_iter().all(|v| v), "not all nodes visited");
        if n >= 1024 {
            // Randomized permutation must defeat constant-stride prefetchers.
            assert!(
                distinct_deltas.len() > n / 4,
                "expected randomized hop deltas, got only {} distinct deltas for n={n}",
                distinct_deltas.len()
            );
        }
    }
}

#[test]
fn non_constant_fma_chain_does_not_round_to_fixed_point() {
    // Contrast with the broken `1.0f32.mul_add(0.999_999, 0.000_001) == 1.0`.
    assert_eq!(1.0f32.mul_add(0.999_999f32, 0.000_001f32), 1.0f32);

    let mut x = PROBE_FMA_SEED_X0;
    for step in 0..16_384u32 {
        let next = x.mul_add(PROBE_FMA_SEED_A, PROBE_FMA_SEED_C);
        assert!(next.is_finite(), "non-finite at step {step}");
        assert_ne!(next, x, "hit fixed point at step {step}: {next}");
        assert_ne!(
            next.is_sign_positive(),
            x.is_sign_positive(),
            "expected alternating sign at step {step}"
        );
        x = next;
    }
    assert!((x - 1.0).abs() > 0.5);
    assert!(x.abs() > 0.1, "chain decayed too close to zero: {x}");
}

#[test]
fn asymmetric_mma_init_words_are_finite_and_not_all_ones() {
    for elem in [MatrixElem::F16, MatrixElem::BF16, MatrixElem::S8] {
        let w0 = asymmetric_mma_init_word(elem, 0);
        let w1 = asymmetric_mma_init_word(elem, 1);
        let w2 = asymmetric_mma_init_word(elem, 2);
        assert_ne!(w0, w1);
        assert_ne!(w1, w2);
        assert_ne!(w0, 0x3C00_3C00);
        assert_ne!(w0, 0x3F80_3F80);
        assert_ne!(w0, 0x0101_0101);
    }
}

#[test]
fn two_point_slope_intercept_separates_overhead_from_per_unit_cost() {
    let true_intercept = 4.25;
    let true_slope = 0.75;
    let t_lo = true_intercept + true_slope * 16.0;
    let t_hi = true_intercept + true_slope * 64.0;
    for unresolved in [0.0, t_lo, f64::INFINITY, f64::NAN] {
        assert!(estimate_two_point_slope_intercept(16.0, t_lo, 64.0, unresolved).is_err());
    }
    let (slope, intercept) = estimate_two_point_slope_intercept(16.0, t_lo, 64.0, t_hi).unwrap();
    assert!((slope - true_slope).abs() < 1e-12);
    assert!((intercept - true_intercept).abs() < 1e-12);
}

#[test]
fn hardware_probe_rev_bumped_for_p0_fixes() {
    assert!(
        HARDWARE_PROBE_REV >= 32,
        "HARDWARE_PROBE_REV must be bumped to invalidate stale profiles"
    );
}

#[cfg(feature = "fixtures")]
#[test]
fn rtx5090_executor_costs_warm_kernels_complete_fast_under_optimize() {
    use seismic_lang::precision::PrecisionContract;
    use seismic_lang::program::{ConstValue, StagedBindings};
    use seismic_lang::registry::representation;
    use seismic_measure::pricing::ObservedHistory;
    use seismic_runtime::execution::{
        step_graph::builder::optimize_region_entries, RegionEntrySourceSpec, RowRegime,
    };
    use seismic_schedule::planning::OpBarrierFlags;
    use std::collections::BTreeMap;
    use std::time::Instant;

    let rtx5090 = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0x50; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: seismic_operand::recipe::cuda_matrix_candidates(120, false, false)
                .into_iter()
                .filter(|atom| atom.acc != MatrixElem::F16)
                .collect(),
            packed_dots: Vec::new(),
            storage: StorageCapabilities::default(),
            float_controls: Default::default(),
            execution_mode_edges: Vec::new(),
        },
        HardExecutionLimits {
            max_threads_per_cta: 1024,
            max_local_size: [1024, 1024, 64],
            residency: seismic_operand::ResidencyLimits::Reported(
                seismic_operand::ReportedResidency {
                    max_ctas_per_sm: 24,
                    max_warps_per_sm: 48,
                    max_regs_per_thread: 255,
                    max_regs_per_sm: 65_536,
                    reg_alloc_granularity: 4,
                },
            ),
            max_smem_bytes_per_cta: 99 * 1024,
            max_static_smem_bytes_per_cta: 48 * 1024,
            reserved_smem_bytes_per_cta: 1024,
            max_param_bytes: 32_764,
            max_grid_dim: [2_147_483_647, 65_535, 65_535],
            min_buffer_alignment_bytes: 256,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: Some(32),
        },
        DialectVersionFloor::CudaPtx {
            sm_arch: 120,
            ptx_major: 8,
            ptx_minor: 7,
        },
        OnChipHierarchySpec {
            memory_levels: vec![
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Workgroup,
                    level_name: "smem".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: Some(100 * 1024),
                    shared_pool_id: None,
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::L2,
                    level_name: "l2".into(),
                    backing: MemoryBackingKind::CacheBacked,
                    capacity_bytes: Some(96 * 1024 * 1024),
                    shared_pool_id: None,
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Dram,
                    level_name: "dram".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: None,
                    shared_pool_id: None,
                },
            ],
            shared_pools: Vec::new(),
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..170).collect(),
        },
    )
    .expect("valid rtx5090 DeviceSpec");

    let precision = PrecisionContract::default();
    let attn_src = include_str!("../../../engine/kernels/computations/attention.seismic");
    for (label, k_repr, v_repr) in [("dense_bf16", "bf16", "bf16")] {
        let mut b = StagedBindings::default();
        b.consts.insert(
            "ROTARY_LAYOUT".into(),
            ConstValue::EnumVariant { enum_name: "RotaryLayout".into(), ordinal: 0 },
        );
        b.consts.insert(
            "ROTARY_PLACEMENT".into(),
            ConstValue::EnumVariant { enum_name: "RotaryPlacement".into(), ordinal: 0 },
        );
        b.consts.insert("OUTPUT_ROTARY".into(), ConstValue::Bool(false));
        b.consts.insert("STORED_KEY_VALUE".into(), ConstValue::Bool(false));
        b.consts.insert("KEY_ROUNDING".into(), ConstValue::Bool(false));
        b.consts.insert(
            "GATE_FN".into(),
            ConstValue::EnumVariant { enum_name: "GateFunction".into(), ordinal: 0 },
        );
        b.consts.insert("INTERLEAVED_GATE".into(), ConstValue::Bool(false));
        b.reprs.insert("A".into(), representation("bf16").unwrap());
        b.reprs.insert("K".into(), representation(k_repr).unwrap());
        b.reprs.insert("V".into(), representation(v_repr).unwrap());
        for (p, present) in [
            ("gate", false),
            ("fresh_k", true),
            ("fresh_v", true),
            ("query_norm", false),
            ("key_norm", false),
            ("value_norm", false),
            ("sinks", false),
            ("selection", false),
            ("selected_rows", false),
            ("selected", false),
            ("history_v", true),
        ] {
            b.optional_ports.insert(p.into(), present);
        }
        for (d, v) in [
            ("M", 1u32),
            ("KV", 4),
            ("G", 4),
            ("P", 32),
            ("S", 192),
            ("I", 0),
            ("U", 0),
            ("R", 1),
            ("B", 0),
            ("KS", 0),
            ("TS", 0),
            ("T", 8193),
        ] {
            b.known_dims.insert(d.into(), v);
        }
        let mut history = BTreeMap::new();
        history.insert(0usize, ObservedHistory::from(8192u32));
        let t0 = Instant::now();
        let res = optimize_region_entries(
            &[RegionEntrySourceSpec {
                source: attn_src,
                entry_name: "attention_kv".to_string(),
                bindings: b,
                precision: precision.clone(),
                port_wires: Vec::new(),
                barrier_flags: OpBarrierFlags::default(),
                shared_input_key: None,
                parallel_domain: Default::default(),
                resource_estimate: Default::default(),
            }],
            RowRegime::Decode,
            1,
            &rtx5090,
            &precision,
            &history,
            None,
        );
        let dt = t0.elapsed();
        assert!(
            res.is_ok(),
            "warm_attention({label}, 8192) must optimize cleanly: {res:?}"
        );
        assert!(
            dt.as_secs() < 15,
            "warm_attention({label}, 8192) must not explode in certify_groups (took {dt:?})"
        );
    }

    let ff_src = include_str!("../../../engine/kernels/computations/feed_forward.seismic");
    for w_name in ["bf16", "q4k"] {
        for (rows, regime) in [(1u32, RowRegime::Decode), (2048u32, RowRegime::Prefill)] {
            let mut b = StagedBindings::default();
            b.consts.insert(
                "ACT".into(),
                ConstValue::EnumVariant { enum_name: "GluActivation".into(), ordinal: 0 },
            );
            b.optional_ports.insert("GLU_LIMIT".into(), false);
            b.reprs.insert("A".into(), representation("bf16").unwrap());
            b.reprs.insert("NW".into(), representation("f32").unwrap());
            b.reprs.insert("GW".into(), representation(w_name).unwrap());
            b.reprs.insert("UW".into(), representation(w_name).unwrap());
            b.optional_ports.insert("norm".into(), true);
            b.optional_ports.insert("gate_scale".into(), false);
            b.optional_ports.insert("up_scale".into(), false);
            b.optional_ports.insert("gate_bound".into(), false);
            b.optional_ports.insert("up_bound".into(), false);
            b.known_dims.insert("M".into(), rows);
            b.known_dims.insert("O".into(), rows);
            b.known_dims.insert("H".into(), 4096);
            b.known_dims.insert("F".into(), 16384);
            let t1 = Instant::now();
            let res = optimize_region_entries(
                &[RegionEntrySourceSpec {
                    source: ff_src,
                    entry_name: "dense_expand".to_string(),
                    bindings: b,
                    precision: precision.clone(),
                    port_wires: Vec::new(),
                    barrier_flags: OpBarrierFlags::default(),
                    shared_input_key: None,
                    parallel_domain: Default::default(),
                    resource_estimate: Default::default(),
                }],
                regime,
                rows,
                &rtx5090,
                &precision,
                &BTreeMap::new(),
                None,
            );
            eprintln!(
                "[rtx5090_repro] dense_expand({w_name}, M={rows}): {:.1}ms -> {:?}",
                t1.elapsed().as_secs_f64() * 1e3,
                res.as_ref().map(|s| &s[..s.len().min(120)])
            );
            res.expect("dense_expand must optimize cleanly");
        }
    }
}
