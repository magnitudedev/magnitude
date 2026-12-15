//! Offline adversarial invariance & obscure-hardware test suite for
//! `seismic_schedule::physics` (`ResourceGraph`, `ComputeTopology`,
//! `ExecutionModeEdge`, `CostInterval`, `ServiceRatio`, and generic
//! capability-driven `score_compute_primitives`).
//!
//! Zero GPU required; zero vendor/backend/arch branching allowed.

mod common;

use std::num::NonZeroU32;

use seismic_operand::recipe::{StorageCapabilities, SubgroupContract, SubgroupOps};
use seismic_operand::{
    DeviceCapabilities, DevicePhysics, DeviceSpec, DialectVersionFloor, HardExecutionLimits,
    HostNode, MemoryBackingKind, MemoryLevelSpec, OnChipHierarchySpec, PhysicalIdentity,
    PhysicalService, SampledRate, SharedPoolSpec,
};
use seismic_measure::floor::{
    ComputeOpConvention, ComputeServiceAxis, FloorComparison, MeasuredExecutionTime,
    PhysicalTensorSlice, ProblemIdentity, ResidencyScope, Service, ServiceDemand, ServiceEnvelope,
    ServiceRatio, ServiceTimeBound, ServiceWindow, TimingBoundary, UnknownGapReason,
};
use seismic_schedule::physics::{
    CalibratedRate, CostInterval, EmpiricalDiagnosticRatio, MemoryBacking, MemoryLevelRate,
    ResourceGraph, TierLatency,
};

fn sampled_with_uncertainty(nominal: f64, rel_u: f64) -> SampledRate {
    let lo = (nominal * (1.0 - rel_u)).max(1e-9);
    let hi = nominal * (1.0 + rel_u);
    SampledRate::new(lo, nominal, hi, 16)
        .expect("synthetic SampledRate must be valid")
}

fn synthetic_memory_tier(
    stream_bw_gb_s: f64,
    mem_latency_ns: f64,
) -> seismic_measure::MemoryTierPhysics {
    use seismic_measure::{Gauge, Measure, MemoryHierarchyProbe, Pending, Stop, Work};
    struct FixedPending(f64);
    impl Pending<std::convert::Infallible> for FixedPending {
        fn seconds(&self) -> Result<f64, std::convert::Infallible> {
            Ok(self.0)
        }
        fn wait(&self) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
    }
    struct FixedWork(f64);
    impl Gauge<std::convert::Infallible> for FixedWork {
        fn submit(
            &self,
            passes: usize,
        ) -> Result<Box<dyn Pending<std::convert::Infallible>>, std::convert::Infallible> {
            Ok(Box::new(FixedPending(self.0 * passes as f64)))
        }
    }
    impl Work for FixedWork {
        type Error = std::convert::Infallible;
        type Pending = FixedPending;
        type Clock = ();
        fn submit(&self, passes: usize) -> Result<Self::Pending, Self::Error> {
            Ok(FixedPending(self.0 * passes as f64))
        }
        fn calls_per_pass(&self) -> usize {
            1
        }
        fn submit_cold(&self, passes: usize) -> Result<Self::Pending, Self::Error> {
            Work::submit(self, passes)
        }
        fn cold_calls_per_pass(&self) -> usize {
            1
        }
        fn clock(&self) -> Option<Self::Clock> {
            None
        }
        fn gauge(&self) -> Result<Box<dyn Gauge<Self::Error>>, Self::Error> {
            Ok(Box::new(FixedWork(self.0)))
        }
    }
    let how = Measure {
        stop: Stop::Count(std::num::NonZeroUsize::new(1).unwrap()),
        min_sample_seconds: 1e-12,
    };
    let probe = MemoryHierarchyProbe::default();
    let stream_bytes = 1u64 << 30;
    let stream = probe
        .measure_streaming_point(
            stream_bytes,
            stream_bytes,
            FixedWork(stream_bytes as f64 / (stream_bw_gb_s * 1e9)),
            &how,
            None,
        )
        .unwrap();
    let chase = probe
        .measure_pointer_chase_point(
            stream_bytes,
            1,
            FixedWork(mem_latency_ns * 1e-9),
            &how,
            None,
        )
        .unwrap();
    probe.reduce(&[stream], &[chase], None).expect("valid MemoryTierPhysics")
}

fn calibrate_gpu_physics(
    spec: &DeviceSpec,
    rel_u: f64,
    barrier_ns: f64,
) -> DevicePhysics {
    let mut physics = spec
        .calibrate_sampled_fixture(|service| {
            Ok(match service {
                PhysicalService::DramRead => sampled_with_uncertainty(512.0, rel_u),
                PhysicalService::L2Read => sampled_with_uncertainty(2048.0, rel_u),
                PhysicalService::LoadStore => sampled_with_uncertainty(5120.0, rel_u),
                PhysicalService::WorkgroupMemory => sampled_with_uncertainty(2048.0 * 3.0, rel_u),
                PhysicalService::WorkgroupBarrier => sampled_with_uncertainty(barrier_ns, rel_u),
                PhysicalService::SubgroupBarrier => {
                    sampled_with_uncertainty((barrier_ns * 0.5).max(1.0), rel_u)
                }
                PhysicalService::Launch => sampled_with_uncertainty(2_000.0, rel_u),
                PhysicalService::VectorF32 => sampled_with_uncertainty(16.0 * 1_000.0, rel_u),
                PhysicalService::Matrix(_) => sampled_with_uncertainty(64.0 * 1_000.0, rel_u),
                _ => sampled_with_uncertainty(16.0 * 1_000.0, rel_u),
            })
        })
        .expect("synthetic GPU DevicePhysics must be valid");
    physics
        .record_memory_tier_physics(spec.default_store_key(), synthetic_memory_tier(512.0, 200.0))
        .expect("valid GPU dram latency tier");
    physics
}

fn synthetic_gpu_device_physics(
    uuid_byte: u8,
    sg: u32,
    smem_bytes: u32,
    rel_u: f64,
) -> DevicePhysics {
    let wg_level = MemoryLevelSpec {
        role: seismic_operand::MemoryLevelRole::Workgroup,
        level_name: "workgroup".to_string(),
        backing: MemoryBackingKind::Dedicated,
        capacity_bytes: Some(u64::from(smem_bytes)),
        shared_pool_id: None,
    };
    let l2_level = MemoryLevelSpec {
        role: seismic_operand::MemoryLevelRole::L2,
        level_name: "l2".to_string(),
        backing: MemoryBackingKind::CacheBacked,
        capacity_bytes: Some(16 * 1024 * 1024),
        shared_pool_id: None,
    };
    let dram_level = MemoryLevelSpec {
        role: seismic_operand::MemoryLevelRole::Dram,
        level_name: "dram".to_string(),
        backing: MemoryBackingKind::Dedicated,
        capacity_bytes: None,
        shared_pool_id: None,
    };
    let spec = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([uuid_byte; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(sg),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: Vec::new(),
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
                max_regs_per_thread: 128,
                max_regs_per_sm: 32_768,
                reg_alloc_granularity: 4,
            }),
            max_smem_bytes_per_cta: smem_bytes,
            max_static_smem_bytes_per_cta: smem_bytes,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [65535, 65535, 65535],
            min_buffer_alignment_bytes: 256,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::VulkanSpirv {
            api_major: 1,
            api_minor: 3,
            spirv_major: 1,
            spirv_minor: 6,
        },
        OnChipHierarchySpec {
            memory_levels: vec![
                wg_level,
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::L1,
                    level_name: "l1".into(),
                    backing: MemoryBackingKind::CacheBacked,
                    capacity_bytes: Some(128 * 1024),
                    shared_pool_id: None,
                },
                l2_level,
                dram_level,
            ],
            shared_pools: Vec::new(),
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..32).collect(),
        },
    )
    .expect("synthetic GPU DeviceSpec must be valid");
    calibrate_gpu_physics(&spec, rel_u, 20.0)
}

fn synthetic_cpu_device_physics() -> DevicePhysics {
    let spec = common::cpu_device_spec();
    let mut physics = DevicePhysics::test_fixture(&spec, |service| {
        Ok(match service {
            PhysicalService::DramRead => 100.0,
            PhysicalService::L2Read => 400.0,
            PhysicalService::LoadStore => 1_600.0,
            PhysicalService::Launch => 500.0,
            PhysicalService::VectorF32 => 1_500.0,
            _ => 1_500.0,
        })
    })
    .expect("synthetic CPU DevicePhysics must be valid");
    physics
        .record_memory_tier_physics(spec.default_store_key(), synthetic_memory_tier(100.0, 80.0))
        .expect("valid CPU dram latency tier");
    physics
}

#[test]
fn calibration_uncertainty_interval_and_floor_ratio_bounds_match_r7_law() {
    // R7.2 empirical diagnostic vector:
    // Q_DRAM* = 4.0e9 B, empirical B_stream = 877 ± 9 GB/s ([868, 886] B/ns),
    // N_dep* = 120 barriers @ 2.0 ± 0.2 us ([1.8, 2.2] us).
    let bw = CalibratedRate::new(868.0, 877.0, 886.0).unwrap();
    let mem_iv = CostInterval::from_work_and_rate(4.0e9, bw).unwrap();
    let span_iv = CostInterval::new(120.0 * 1_800.0, 120.0 * 2_000.0, 120.0 * 2_200.0).unwrap();
    let empirical_est = mem_iv.max(span_iv);

    // E^- = 4.0e9 / 886 ≈ 4,514,672.7 ns (4.515 ms); E^+ = 4.0e9 / 868 ≈ 4,608,294.9 ns (4.608 ms)
    assert!((empirical_est.lo_ns - 4_514_672.686).abs() < 10.0);
    assert!((empirical_est.hi_ns - 4_608_294.931).abs() < 10.0);

    // Empirical diagnostic ratio strictly lives in EmpiricalDiagnosticRatio (never a certified floor).
    let diag = EmpiricalDiagnosticRatio::compute(4_820_000.0, 50_000.0, empirical_est).unwrap();
    assert!(diag.consistent_with_estimate);
    assert!((diag.ratio_lo - 1.035).abs() < 0.002);
    assert!((diag.ratio_hi - 1.079).abs() < 0.002);

    // Conditional service bound derived from explicit streaming physical backing slices
    // (1.0e9 f16 elements in + 1.0e9 f16 elements out on distinct backings = 4.0e9 B) at R_arch^+ = 886 B/ns:
    let in_slice = PhysicalTensorSlice::from_elements(1, 0, 1_000_000_000, 2).unwrap();
    let out_slice = PhysicalTensorSlice::from_elements(2, 0, 1_000_000_000, 2).unwrap();
    let stream_problem = ProblemIdentity::for_streaming(
        &[in_slice],
        &[out_slice],
        true,
        "dev-uuid-0001",
        "f16",
        ResidencyScope::ColdDram,
        TimingBoundary::DeviceBusy,
        1,
        ServiceWindow { initial_state: "idle, empty queues", completion: "all declared outputs visible" },
    )
    .unwrap();
    let compulsory_bytes =
        ServiceDemand::cold_dram(&stream_problem, "dram_peak_bw").unwrap();
    let bound_scope = stream_problem.scope().clone();
    assert_eq!(
        compulsory_bytes.scope().problem_fingerprint(),
        stream_problem.problem_fingerprint()
    );
    let bandwidth = ServiceEnvelope::every_prefix(
        &stream_problem, Service::ColdDramBytes, "dram_peak_bw", 886, 1,
        "Independent fluid-port premise, no initial burst",
    ).unwrap();
    let service_bound = ServiceTimeBound::try_new(compulsory_bytes, &bandwidth).unwrap();
    assert!((service_bound.lower_bound_ns() - 4_514_672.686).abs() < 10.0);

    // Measured U = 4.82 ± 0.05 ms on exact matching scope -> within the service margin at eps = 0.10.
    let measured =
        MeasuredExecutionTime::try_new(4_820_000.0, 50_000.0, bound_scope.clone()).unwrap();
    let cert = ServiceRatio::compute(&service_bound, &measured);
    let bounds = cert
        .conditional()
        .expect("matching ComparisonScope with architectural bound must compare");
    assert_eq!(bounds.timing_boundary(), TimingBoundary::DeviceBusy);
    assert_eq!(bounds.residency(), ResidencyScope::ColdDram);
    assert!((bounds.ratio_hi() - 1.079).abs() < 0.002);
    assert!(bounds.within_service_margin(0.10));
    assert!(!bounds.within_service_margin(0.05));

    // Boundary Integrity violation: warm-cache claim U = 3.0 ± 0.05 ms < L (4.515 ms).
    let impossible_fast =
        MeasuredExecutionTime::try_new(3_000_000.0, 50_000.0, bound_scope).unwrap();
    let invalid_cert = ServiceRatio::compute(&service_bound, &impossible_fast);
    assert!(matches!(invalid_cert, FloorComparison::UnknownGap {
        reason: UnknownGapReason::MeasurementBelowBound, ..
    }));
}

/// A 4.1 ms sample matches a 4 ms estimate closely but takes 4.1 times
/// the 1 ms service bound. Operation, scope, and provenance must match.
#[test]
fn service_bound_rejects_missing_evidence_and_boundary_mismatch() {
    // Compulsory cold-DRAM work for streaming 250M f16 in + 250M f16 out = 1.0e9 B
    // at architectural ceiling 1000 B/ns => L = 1.0 ms.
    let in_slice = PhysicalTensorSlice::from_elements(10, 0, 250_000_000, 2).unwrap();
    let out_slice = PhysicalTensorSlice::from_elements(11, 0, 250_000_000, 2).unwrap();
    let stream_problem = ProblemIdentity::for_streaming(
        &[in_slice],
        &[out_slice],
        true,
        "dev-uuid-0001",
        "fp16",
        ResidencyScope::ColdDram,
        TimingBoundary::DeviceBusy,
        1,
        ServiceWindow { initial_state: "idle, empty queues", completion: "all declared outputs visible" },
    )
    .unwrap();
    let compulsory_dram =
        ServiceDemand::cold_dram(&stream_problem, "dram_arch_ceiling").unwrap();
    let cold_device_scope = stream_problem.scope().clone();
    let dram = ServiceEnvelope::every_prefix(
        &stream_problem, Service::ColdDramBytes, "dram_arch_ceiling", 1000, 1,
        "Cold fluid port with no initial service credits",
    ).unwrap();
    let service_bound = ServiceTimeBound::try_new(compulsory_dram, &dram).unwrap();
    assert!((service_bound.lower_bound_ns() - 1_000_000.0).abs() < 1e-6);

    // Selected plan predicts 4.0 ms (excess traffic / empirical rate) and measures 4.1 ± 0.05 ms.
    let plan_empirical_cost = CostInterval::new(3_950_000.0, 4_000_000.0, 4_050_000.0).unwrap();
    let measured_device =
        MeasuredExecutionTime::try_new(4_100_000.0, 50_000.0, cold_device_scope.clone()).unwrap();

    // Empirical diagnostic ratio sees ~1.025x against the candidate's own prediction...
    let diag = EmpiricalDiagnosticRatio::compute(
        measured_device.median_ns(),
        measured_device.delta_ns(),
        plan_empirical_cost,
    )
    .unwrap();
    assert!((diag.ratio_nominal - 1.025).abs() < 1e-6);

    // ...while the ratio to this service bound is 4.1x.
    let cert = ServiceRatio::compute(&service_bound, &measured_device);
    let bounds = cert
        .conditional()
        .expect("matching ComparisonScope must compare");
    assert!((bounds.ratio_nominal() - 4.1).abs() < 1e-6);
    assert!((bounds.ratio_lo() - 4.05).abs() < 1e-6);
    assert!((bounds.ratio_hi() - 4.15).abs() < 1e-6);
    assert!(!bounds.within_service_margin(0.10));

    // Negative Test A (timing boundary): DeviceBusy floor vs WallClock measurement -> UnknownGap.
    let wall_scope = cold_device_scope.with_timing_boundary(TimingBoundary::WallClock);
    let measured_wall =
        MeasuredExecutionTime::try_new(4_100_000.0, 50_000.0, wall_scope).unwrap();
    assert_eq!(
        ServiceRatio::compute(&service_bound, &measured_wall),
        FloorComparison::UnknownGap {
            measured_ns: 4_100_000.0,
            reason: UnknownGapReason::TimingBoundaryMismatch {
                floor_boundary: TimingBoundary::DeviceBusy,
                measured_boundary: TimingBoundary::WallClock,
            },
        }
    );

    // Negative Test B (Astra exact case — residency): ColdDram bound paired with WarmCache timing -> UnknownGap!
    let warm_device_scope = cold_device_scope.with_residency(ResidencyScope::WarmCache);
    let measured_warm =
        MeasuredExecutionTime::try_new(400_000.0, 10_000.0, warm_device_scope).unwrap();
    assert_eq!(
        ServiceRatio::compute(&service_bound, &measured_warm),
        FloorComparison::UnknownGap {
            measured_ns: 400_000.0,
            reason: UnknownGapReason::ResidencyMismatch {
                floor_residency: ResidencyScope::ColdDram,
                measured_residency: ResidencyScope::WarmCache,
            },
        }
    );
    // Minting a cold-DRAM byte bound under WarmCache residency is also forbidden by construction.
    let warm_contraction = ProblemIdentity::for_contraction(
        512,
        512,
        512,
        PhysicalTensorSlice::from_elements(1, 0, 512 * 512, 2).unwrap(),
        PhysicalTensorSlice::from_elements(2, 0, 512 * 512, 2).unwrap(),
        PhysicalTensorSlice::from_elements(3, 0, 512 * 512, 2).unwrap(),
        true,
        "dev-uuid-0001",
        "fp16",
        ResidencyScope::WarmCache,
        TimingBoundary::DeviceBusy,
        1,
        ServiceWindow { initial_state: "idle, empty queues", completion: "all declared outputs visible" },
    )
    .unwrap();
    assert!(ServiceDemand::cold_dram(&warm_contraction, "dram_arch_ceiling")
        .is_err());

    // Different operation on the same service.
    // MatrixCompute work scoped to `"fp16_mma"` paired with `"f32_vec"` rate on MatrixCompute -> UnknownGap!
    let mma_problem = ProblemIdentity::for_contraction(
        1024,
        1024,
        1024,
        PhysicalTensorSlice::from_elements(1, 0, 1024 * 1024, 2).unwrap(),
        PhysicalTensorSlice::from_elements(2, 0, 1024 * 1024, 2).unwrap(),
        PhysicalTensorSlice::from_elements(3, 0, 1024 * 1024, 2).unwrap(),
        true,
        "dev-uuid-0001",
        "fp16_f32acc",
        ResidencyScope::ColdDram,
        TimingBoundary::DeviceBusy,
        1,
        ServiceWindow { initial_state: "idle, empty queues", completion: "all declared outputs visible" },
    )
    .unwrap();
    let mma_work = ServiceDemand::from_contraction_compute_ops(
        &mma_problem,
        "fp16_mma",
        ComputeOpConvention::Flops,
        ComputeServiceAxis::MatrixCompute,
    )
    .unwrap();
    let matrix_flops = Service::StandardContraction(
        ComputeServiceAxis::MatrixCompute, ComputeOpConvention::Flops,
    );
    let wrong_op = ServiceEnvelope::every_prefix(
        &mma_problem, matrix_flops, "f32_vec", 50_000, 1, "No pre-issued products",
    ).unwrap();
    let measured_mma =
        MeasuredExecutionTime::try_new(25_000.0, 500.0, mma_problem.scope().clone()).unwrap();
    assert_eq!(
        ServiceTimeBound::try_new(mma_work.clone(), &wrong_op),
        Err(UnknownGapReason::OperationMismatch {
            expected_operation: "fp16_mma".to_string(),
            actual_operation: "f32_vec".to_string(),
        })
    );

    // Negative Test D (precision mismatch): fp16 floor vs bf16 measurement -> UnknownGap.
    let bf16_scope = cold_device_scope.with_precision_tag("bf16").unwrap();
    let measured_bf16 =
        MeasuredExecutionTime::try_new(4_100_000.0, 50_000.0, bf16_scope).unwrap();
    assert_eq!(
        ServiceRatio::compute(&service_bound, &measured_bf16),
        FloorComparison::UnknownGap {
            measured_ns: 4_100_000.0,
            reason: UnknownGapReason::PrecisionMismatch {
                floor_precision: "fp16".to_string(),
                measured_precision: "bf16".to_string(),
            },
        }
    );

    // An operation and achieved throughput alone do not establish an envelope.
    assert_eq!(
        ServiceEnvelope::every_prefix(
            &stream_problem, Service::ColdDramBytes, "dram_arch_ceiling", 1000, 1, "",
        ),
        Err(UnknownGapReason::InvalidEnvelope),
    );

    let envelope = ServiceEnvelope::every_prefix(
        &mma_problem, matrix_flops, "fp16_mma", 100_000, 1, "No pre-issued products",
    ).unwrap();
    let mma_bound = ServiceTimeBound::try_new(mma_work, &envelope).unwrap();
    let mma_cert = ServiceRatio::compute(&mma_bound, &measured_mma);
    let mma_bounds = mma_cert
        .conditional()
        .expect("exact matching scope + operation + convention must compare");
    assert!((mma_bounds.floor_lower_bound_ns() - 21_474.83648).abs() < 1e-2);

    // Roofline max rejects combining floors with mismatched timing boundaries.
    let wall_problem = ProblemIdentity::for_streaming(
        &[in_slice],
        &[out_slice],
        true,
        "dev-uuid-0001",
        "fp16",
        ResidencyScope::ColdDram,
        TimingBoundary::WallClock,
        1,
        ServiceWindow { initial_state: "idle, empty queues", completion: "all declared outputs visible" },
    )
    .unwrap();
    let wall_work =
        ServiceDemand::cold_dram(&wall_problem, "dram_arch_ceiling").unwrap();
    assert!(matches!(ServiceTimeBound::try_new(wall_work.clone(), &dram),
        Err(UnknownGapReason::TimingBoundaryMismatch { .. })));
    let wall_envelope = ServiceEnvelope::every_prefix(
        &wall_problem, Service::ColdDramBytes, "dram_arch_ceiling", 1000, 1,
        "Cold fluid port with no initial service credits",
    ).unwrap();
    let wall_floor = ServiceTimeBound::try_new(wall_work, &wall_envelope).unwrap();
    assert_eq!(
        ServiceTimeBound::roofline_max(&service_bound, &wall_floor),
        Err(UnknownGapReason::TimingBoundaryMismatch {
            floor_boundary: TimingBoundary::DeviceBusy,
            measured_boundary: TimingBoundary::WallClock,
        })
    );
}

/// Keep timing scopes distinct, count aliases once, exclude non-materialized
/// outputs and retain the exact unit of arithmetic.
#[test]
fn service_bound_rejects_shape_aliasing_fused_c_and_mac_flop_counterexamples() {
    // 1. 4096² floor vs 128² timing MUST fail closed with ProblemFingerprintMismatch!
    let a_4096 = PhysicalTensorSlice::from_elements(1, 0, 4096 * 4096, 2).unwrap();
    let b_4096 = PhysicalTensorSlice::from_elements(2, 0, 4096 * 4096, 2).unwrap();
    let c_4096 = PhysicalTensorSlice::from_elements(3, 0, 4096 * 4096, 2).unwrap();
    let problem_4096 = ProblemIdentity::for_contraction(
        4096,
        4096,
        4096,
        a_4096,
        b_4096,
        c_4096,
        true,
        "gpu-uuid-a100-0",
        "fp16",
        ResidencyScope::ColdDram,
        TimingBoundary::DeviceBusy,
        1,
        ServiceWindow { initial_state: "idle, empty queues", completion: "all declared outputs visible" },
    )
    .unwrap();
    let work_4096 =
        ServiceDemand::cold_dram(&problem_4096, "dram_stream").unwrap();
    let dram = ServiceEnvelope::every_prefix(
        &problem_4096, Service::ColdDramBytes, "dram_stream", 1000, 1,
        "Cold fluid port with no initial service credits",
    ).unwrap();
    let floor_4096 =
        ServiceTimeBound::try_new(work_4096.clone(), &dram).unwrap();

    let a_128 = PhysicalTensorSlice::from_elements(1, 0, 128 * 128, 2).unwrap();
    let b_128 = PhysicalTensorSlice::from_elements(2, 0, 128 * 128, 2).unwrap();
    let c_128 = PhysicalTensorSlice::from_elements(3, 0, 128 * 128, 2).unwrap();
    let problem_128 = ProblemIdentity::for_contraction(
        128,
        128,
        128,
        a_128,
        b_128,
        c_128,
        true,
        "gpu-uuid-a100-0",
        "fp16",
        ResidencyScope::ColdDram,
        TimingBoundary::DeviceBusy,
        1,
        ServiceWindow { initial_state: "idle, empty queues", completion: "all declared outputs visible" },
    )
    .unwrap();
    assert_ne!(
        problem_4096.problem_fingerprint(),
        problem_128.problem_fingerprint()
    );
    let measured_128 =
        MeasuredExecutionTime::try_new(5_000.0, 100.0, problem_128.scope().clone()).unwrap();
    assert_eq!(
        ServiceRatio::compute(&floor_4096, &measured_128),
        FloorComparison::UnknownGap {
            measured_ns: 5_000.0,
            reason: UnknownGapReason::ProblemFingerprintMismatch {
                floor_fingerprint: *floor_4096.scope().problem_fingerprint(),
                measured_fingerprint: *measured_128.scope().problem_fingerprint(),
            },
        }
    );

    // Device identity and concurrency mismatches also fail closed to UnknownGap.
    let other_dev_scope = work_4096
        .scope()
        .with_device_identity("gpu-uuid-other-1")
        .unwrap();
    let measured_other_dev =
        MeasuredExecutionTime::try_new(120_000.0, 1_000.0, other_dev_scope).unwrap();
    assert_eq!(
        ServiceRatio::compute(&floor_4096, &measured_other_dev),
        FloorComparison::UnknownGap {
            measured_ns: 120_000.0,
            reason: UnknownGapReason::DeviceIdentityMismatch {
                floor_device: "gpu-uuid-a100-0".to_string(),
                measured_device: "gpu-uuid-other-1".to_string(),
            },
        }
    );
    let other_conc_scope = work_4096.scope().with_concurrency(4).unwrap();
    let measured_other_conc =
        MeasuredExecutionTime::try_new(120_000.0, 1_000.0, other_conc_scope).unwrap();
    assert_eq!(
        ServiceRatio::compute(&floor_4096, &measured_other_conc),
        FloorComparison::UnknownGap {
            measured_ns: 120_000.0,
            reason: UnknownGapReason::ConcurrencyMismatch {
                floor_concurrency: 1,
                measured_concurrency: 4,
            },
        }
    );

    // 2. Aliased physical backing views are deduplicated by (backing_id, byte_range) union:
    //    symmetric A * A^T where A and B share identical backing_id=7 [0..N) counts A ONCE!
    let shared_slice = PhysicalTensorSlice::from_elements(7, 0, 1024 * 1024, 2).unwrap(); // 2 MiB
    let out_slice = PhysicalTensorSlice::from_elements(8, 0, 1024 * 1024, 2).unwrap(); // 2 MiB
    let aliased_problem = ProblemIdentity::for_contraction(
        1024,
        1024,
        1024,
        shared_slice,
        shared_slice, // exact alias of A
        out_slice,
        true,
        "gpu-uuid-a100-0",
        "fp16",
        ResidencyScope::ColdDram,
        TimingBoundary::DeviceBusy,
        1,
        ServiceWindow { initial_state: "idle, empty queues", completion: "all declared outputs visible" },
    )
    .unwrap();
    let aliased_work =
        ServiceDemand::cold_dram(&aliased_problem, "dram_stream").unwrap();
    // 2 MiB (deduped A/B) + 2 MiB (C) = 4 MiB, NOT 6 MiB!
    assert_eq!(aliased_work.amount(), 4 * 1024 * 1024);

    // Overlapping slices on the same backing ([0..1024] and [512..1536]) union to 1536 B, NOT 2048 B.
    let s1 = PhysicalTensorSlice {
        backing_id: 99,
        byte_offset: 0,
        byte_len: 1024,
    };
    let s2 = PhysicalTensorSlice {
        backing_id: 99,
        byte_offset: 512,
        byte_len: 1024,
    };
    let overlap_problem = ProblemIdentity::for_streaming(
        &[s1, s2],
        &[],
        false,
        "gpu-uuid-a100-0",
        "fp16",
        ResidencyScope::ColdDram,
        TimingBoundary::DeviceBusy,
        1,
        ServiceWindow { initial_state: "idle, empty queues", completion: "all declared outputs visible" },
    )
    .unwrap();
    let overlap_stream =
        ServiceDemand::cold_dram(&overlap_problem, "dram_stream").unwrap();
    assert_eq!(overlap_stream.amount(), 1536);

    // 3. Fused-C (output_materialized_to_dram = false) excludes C from compulsory DRAM bytes!
    let fused_c_problem = ProblemIdentity::for_contraction(
        1024,
        1024,
        1024,
        PhysicalTensorSlice::from_elements(1, 0, 1024 * 1024, 2).unwrap(), // 2 MiB
        PhysicalTensorSlice::from_elements(2, 0, 1024 * 1024, 2).unwrap(), // 2 MiB
        PhysicalTensorSlice::from_elements(3, 0, 1024 * 1024, 2).unwrap(), // 2 MiB (fused!)
        false,
        "gpu-uuid-a100-0",
        "fp16",
        ResidencyScope::ColdDram,
        TimingBoundary::DeviceBusy,
        1,
        ServiceWindow { initial_state: "idle, empty queues", completion: "all declared outputs visible" },
    )
    .unwrap();
    let fused_c_work =
        ServiceDemand::cold_dram(&fused_c_problem, "dram_stream").unwrap();
    assert_eq!(fused_c_work.amount(), 4 * 1024 * 1024); // A + B only, C excluded

    let fused_stream_problem = ProblemIdentity::for_streaming(
        &[PhysicalTensorSlice::from_elements(1, 0, 1000, 2).unwrap()], // 2000 B
        &[PhysicalTensorSlice::from_elements(2, 0, 1000, 2).unwrap()], // 2000 B (fused!)
        false,
        "gpu-uuid-a100-0",
        "fp16",
        ResidencyScope::ColdDram,
        TimingBoundary::DeviceBusy,
        1,
        ServiceWindow { initial_state: "idle, empty queues", completion: "all declared outputs visible" },
    )
    .unwrap();
    let fused_stream =
        ServiceDemand::cold_dram(&fused_stream_problem, "dram_stream").unwrap();
    assert_eq!(fused_stream.amount(), 2000);

    // 4. MAC vs FLOP convention mismatch MUST be rejected by construction via trusted ServiceEnvelope!
    let mac_problem = ProblemIdentity::for_contraction(
        1024,
        1024,
        1024,
        PhysicalTensorSlice::from_elements(1, 0, 1024 * 1024, 2).unwrap(),
        PhysicalTensorSlice::from_elements(2, 0, 1024 * 1024, 2).unwrap(),
        PhysicalTensorSlice::from_elements(3, 0, 1024 * 1024, 2).unwrap(),
        true,
        "gpu-uuid-a100-0",
        "fp16_f32acc",
        ResidencyScope::ColdDram,
        TimingBoundary::DeviceBusy,
        1,
        ServiceWindow { initial_state: "idle, empty queues", completion: "all declared outputs visible" },
    )
    .unwrap();
    let mac_work = ServiceDemand::from_contraction_compute_ops(
        &mac_problem,
        "fp16_mma",
        ComputeOpConvention::Macs, // 1 op/MAC
        ComputeServiceAxis::MatrixCompute,
    )
    .unwrap();
    let flop_envelope = ServiceEnvelope::every_prefix(
        &mac_problem,
        Service::StandardContraction(ComputeServiceAxis::MatrixCompute, ComputeOpConvention::Flops),
        "fp16_mma", 200_000, 1, "No pre-issued products",
    ).unwrap();
    assert_eq!(
        ServiceTimeBound::try_new(mac_work, &flop_envelope),
        Err(UnknownGapReason::OpConventionMismatch {
            work_convention: ComputeOpConvention::Macs,
            envelope_convention: ComputeOpConvention::Flops,
        })
    );
}

/// Only combine service bounds for the same physical problem.
#[test]
fn roofline_max_combines_shared_problem_identity_and_rejects_different_layout_same_dims() {
    let m = 1024_u64;
    let n = 1024_u64;
    let k = 1024_u64;

    // Problem A: contiguous disjoint backings (backing 1, 2, 3 at offset 0).
    let a_layout_1 = PhysicalTensorSlice::from_elements(1, 0, m * k, 2).unwrap(); // 2 MiB
    let b_layout_1 = PhysicalTensorSlice::from_elements(2, 0, k * n, 2).unwrap(); // 2 MiB
    let c_layout_1 = PhysicalTensorSlice::from_elements(3, 0, m * n, 2).unwrap(); // 2 MiB
    let problem_1 = ProblemIdentity::for_contraction(
        m,
        n,
        k,
        a_layout_1,
        b_layout_1,
        c_layout_1,
        true,
        "gpu-uuid-h100-0",
        "fp16_f32acc",
        ResidencyScope::ColdDram,
        TimingBoundary::DeviceBusy,
        1,
        ServiceWindow { initial_state: "idle, empty queues", completion: "all declared outputs visible" },
    )
    .unwrap();

    // Independent memory + compute derivations attached to the SAME ProblemIdentity.
    let mem_work = ServiceDemand::cold_dram(&problem_1, "dram_stream").unwrap();
    let compute_work = ServiceDemand::from_contraction_compute_ops(
        &problem_1,
        "fp16_mma",
        ComputeOpConvention::Flops,
        ComputeServiceAxis::MatrixCompute,
    )
    .unwrap();

    // Both derivations preserve the EXACT same problem_fingerprint without overwriting it.
    assert_eq!(
        mem_work.scope().problem_fingerprint(),
        problem_1.problem_fingerprint()
    );
    assert_eq!(
        compute_work.scope().problem_fingerprint(),
        problem_1.problem_fingerprint()
    );

    // DRAM floor: 6 MiB / 1000 B/ns = 6,291.456 ns.
    let dram = ServiceEnvelope::every_prefix(
        &problem_1, Service::ColdDramBytes, "dram_stream", 1000, 1,
        "Cold fluid port with no initial service credits",
    ).unwrap();
    let matrix = Service::StandardContraction(ComputeServiceAxis::MatrixCompute, ComputeOpConvention::Flops);
    let mma = ServiceEnvelope::every_prefix(
        &problem_1, matrix, "fp16_mma", 100_000, 1, "No pre-issued products",
    ).unwrap();
    let mem_floor = ServiceTimeBound::try_new(mem_work, &dram).unwrap();
    let compute_floor = ServiceTimeBound::try_new(compute_work, &mma).unwrap();
    assert!((mem_floor.lower_bound_ns() - 6_291.456).abs() < 1e-3);
    assert!((compute_floor.lower_bound_ns() - 21_474.83648).abs() < 1e-2);

    // Combining memory + compute floors for ONE contraction succeeds in either order!
    let combined = ServiceTimeBound::roofline_max(&mem_floor, &compute_floor)
        .expect("memory and compute floors from the same ProblemIdentity must combine");
    let combined_rev = ServiceTimeBound::roofline_max(&compute_floor, &mem_floor)
        .expect("roofline_max must be symmetric for the same ProblemIdentity");
    assert_eq!(
        combined.scope().problem_fingerprint(),
        problem_1.problem_fingerprint()
    );
    assert!(
        (combined.lower_bound_ns() - compute_floor.lower_bound_ns()).abs() < 1e-9,
        "roofline_max must select max(mem_floor_ns, compute_floor_ns)"
    );
    assert_eq!(
        combined.lower_bound_ns().to_bits(),
        combined_rev.lower_bound_ns().to_bits()
    );

    // Matching measurement compares accurately against the combined roofline floor.
    let measured_matching =
        MeasuredExecutionTime::try_new(25_000.0, 500.0, problem_1.scope().clone()).unwrap();
    let cert = ServiceRatio::compute(&combined, &measured_matching);
    let bounds = cert
        .conditional()
        .expect("matching ProblemIdentity measurement must compare against combined roofline floor");
    assert!((bounds.floor_lower_bound_ns() - 21_474.83648).abs() < 1e-2);
    assert!((bounds.ratio_nominal() - (25_000.0 / 21_474.83648)).abs() < 1e-6);

    // Problem B: IDENTICAL (M, N, K) dimensions, device, precision, residency, timing, concurrency,
    // and even identical byte counts — ONLY a different physical layout (shifted offset on backing 10).
    let a_layout_2 = PhysicalTensorSlice::from_elements(10, 4096, m * k, 2).unwrap();
    let b_layout_2 = PhysicalTensorSlice::from_elements(2, 0, k * n, 2).unwrap();
    let c_layout_2 = PhysicalTensorSlice::from_elements(3, 0, m * n, 2).unwrap();
    let problem_diff_layout = ProblemIdentity::for_contraction(
        m,
        n,
        k,
        a_layout_2,
        b_layout_2,
        c_layout_2,
        true,
        "gpu-uuid-h100-0",
        "fp16_f32acc",
        ResidencyScope::ColdDram,
        TimingBoundary::DeviceBusy,
        1,
        ServiceWindow { initial_state: "idle, empty queues", completion: "all declared outputs visible" },
    )
    .unwrap();
    assert_ne!(
        problem_1.problem_fingerprint(),
        problem_diff_layout.problem_fingerprint(),
        "different physical layout with identical (M, N, K) must mint a distinct problem_fingerprint"
    );

    // Pairing the combined roofline floor with the different-layout measurement MUST fail closed!
    let measured_diff_layout =
        MeasuredExecutionTime::try_new(25_000.0, 500.0, problem_diff_layout.scope().clone())
            .unwrap();
    assert_eq!(
        ServiceRatio::compute(&combined, &measured_diff_layout),
        FloorComparison::UnknownGap {
            measured_ns: 25_000.0,
            reason: UnknownGapReason::ProblemFingerprintMismatch {
                floor_fingerprint: *combined.scope().problem_fingerprint(),
                measured_fingerprint: *measured_diff_layout.scope().problem_fingerprint(),
            },
        }
    );

    // Problem C: IDENTICAL (M, N, K) dimensions, but A and B aliased onto the same backing ->
    // compute floor retains physical layout identity and cannot be combined with Problem A's mem_floor!
    let problem_aliased = ProblemIdentity::for_contraction(
        m,
        n,
        k,
        a_layout_1,
        a_layout_1, // aliased!
        c_layout_1,
        true,
        "gpu-uuid-h100-0",
        "fp16_f32acc",
        ResidencyScope::ColdDram,
        TimingBoundary::DeviceBusy,
        1,
        ServiceWindow { initial_state: "idle, empty queues", completion: "all declared outputs visible" },
    )
    .unwrap();
    let aliased_compute_work = ServiceDemand::from_contraction_compute_ops(
        &problem_aliased,
        "fp16_mma",
        ComputeOpConvention::Flops,
        ComputeServiceAxis::MatrixCompute,
    )
    .unwrap();
    assert!(matches!(ServiceTimeBound::try_new(aliased_compute_work.clone(), &mma),
        Err(UnknownGapReason::ProblemFingerprintMismatch { .. })));
    let aliased_mma = ServiceEnvelope::every_prefix(
        &problem_aliased, matrix, "fp16_mma", 100_000, 1, "No pre-issued products",
    ).unwrap();
    let aliased_compute_floor = ServiceTimeBound::try_new(aliased_compute_work, &aliased_mma).unwrap();
    assert_eq!(
        ServiceTimeBound::roofline_max(&mem_floor, &aliased_compute_floor),
        Err(UnknownGapReason::ProblemFingerprintMismatch {
            floor_fingerprint: *mem_floor.scope().problem_fingerprint(),
            measured_fingerprint: *aliased_compute_floor.scope().problem_fingerprint(),
        })
    );
}

/// 12. `ResourceGraph::from_physics` is the single source of truth for
/// memory backing (`Dedicated` vs `SharedCapacity` with `register_union_tax`),
/// workgroup presence, and calibrated barrier latency — with zero `is_cpu` or
/// `dynamic_caching_union_tax` barrier-latency hardcodes.
#[test]
fn resource_graph_from_device_spec_unifies_backing_and_barrier_latency() {
    let phys_ded = synthetic_gpu_device_physics(0x71, 32, 64 * 1024, 0.0);
    let g_ded = ResourceGraph::from_physics(&phys_ded);
    assert_eq!(g_ded.workgroup_backing(), Some(MemoryBacking::Dedicated));
    assert!(!g_ded.has_register_union_tax());
    assert!(g_ded.has_workgroup_memory());
    assert_eq!(g_ded.barrier_latency_ns().unwrap(), 20.0);

    // SharedCapacity workgroup SRAM (union tax = 1.0) with identical barrier overhead:
    // backing flips to SharedCapacity with register_union_tax, while barrier latency
    // stays strictly derived from WorkgroupBarrier physics.
    let spec_ded = phys_ded.spec();
    let mut shared_hierarchy = spec_ded.hierarchy().clone();
    shared_hierarchy.shared_pools = vec![SharedPoolSpec {
        id: 0,
        total_bytes: 128 * 1024,
        register_union_tax: 1.0,
    }];
    if let Some(wg) = shared_hierarchy
        .memory_levels
        .iter_mut()
        .find(|l| l.role == seismic_operand::MemoryLevelRole::Workgroup)
    {
        wg.backing = MemoryBackingKind::SharedCapacity;
        wg.shared_pool_id = Some(0);
    }
    let spec_shared = DeviceSpec::try_new(
        spec_ded.device_id().clone(),
        spec_ded.capabilities().clone(),
        spec_ded.limits().clone(),
        spec_ded.dialect_floor().clone(),
        shared_hierarchy,
    )
    .expect("valid shared-capacity DeviceSpec");
    let phys_shared = calibrate_gpu_physics(&spec_shared, 0.0, 20.0);
    let g_shared = ResourceGraph::from_physics(&phys_shared);
    assert_eq!(
        g_shared.workgroup_backing(),
        Some(MemoryBacking::SharedCapacity { shared_pool_id: 0 })
    );
    assert!(g_shared.has_register_union_tax());
    assert_eq!(
        g_shared.barrier_latency_ns().unwrap().to_bits(),
        g_ded.barrier_latency_ns().unwrap().to_bits(),
        "barrier latency must derive from calibrated WorkgroupBarrier physics, never branch on backing"
    );

    // Faster barrier overhead scales barrier latency monotonically.
    let phys_fast = calibrate_gpu_physics(spec_ded, 0.0, 10.0);
    let g_fast = ResourceGraph::from_physics(&phys_fast);
    assert!(g_fast.barrier_latency_ns().unwrap() < g_ded.barrier_latency_ns().unwrap());

    // No workgroup SRAM (e.g. host CPU): ResourceGraph omits workgroup tier,
    // preserves L1/L2/DRAM bandwidth, and never fabricates a GPU workgroup barrier latency.
    let phys_cpu = synthetic_cpu_device_physics();
    let g_cpu = ResourceGraph::from_physics(&phys_cpu);
    assert!(!g_cpu.has_workgroup_memory());
    assert_eq!(g_cpu.workgroup_backing(), None);
    assert!(g_cpu.l1_level().is_some());
    assert_eq!(g_cpu.dram_level().read_bw_gb_s().unwrap(), 100.0);
    assert!(g_cpu.barrier_latency_ns().is_err());
}

#[test]
fn alternative_compute_services_cannot_be_combined_as_compulsory_work() {
    let matrix = |id| PhysicalTensorSlice::from_elements(id, 0, 10_000, 2).unwrap();
    let problem = ProblemIdentity::for_contraction(
        100,
        100,
        100,
        matrix(1),
        matrix(2),
        matrix(3),
        true,
        "example-device",
        "fp16",
        ResidencyScope::ColdDram,
        TimingBoundary::DeviceBusy,
        1,
        ServiceWindow { initial_state: "idle, empty queues", completion: "all declared outputs visible" },
    )
    .unwrap();
    let service = |axis, op: &str, rate| {
        let demand = ServiceDemand::from_contraction_compute_ops(
            &problem,
            op,
            ComputeOpConvention::Macs,
            axis,
        )
        .unwrap();
        let envelope = ServiceEnvelope::every_prefix(
            &problem, Service::StandardContraction(axis, ComputeOpConvention::Macs),
            op, rate, 1, "No pre-issued products",
        ).unwrap();
        ServiceTimeBound::try_new(demand, &envelope).unwrap()
    };
    let vector = service(ComputeServiceAxis::VectorCompute, "vector", 100);
    let matrix = service(ComputeServiceAxis::MatrixCompute, "matrix", 1_000);
    let measured = MeasuredExecutionTime::try_new(10_000.0, 0.0, problem.scope().clone()).unwrap();
    let outcome = ServiceRatio::compute(&vector, &measured);
    let ratio = outcome.conditional().unwrap();
    assert_eq!(ratio.ratio_nominal(), 1.0);
    assert_eq!(
        ratio.bound().work().service(),
        Service::StandardContraction(ComputeServiceAxis::VectorCompute, ComputeOpConvention::Macs)
    );
    assert_eq!(matrix.lower_bound_ns(), 1_000.0);
    for (a, b) in [(&matrix, &vector), (&vector, &matrix)] {
        assert_eq!(
            ServiceTimeBound::roofline_max(a, b),
            Err(UnknownGapReason::AlternativeComputeServices)
        );
    }
}

// ---------------------------------------------------------------------------
// H3 Negative Controls: fail-closed optionality purge in `physics.rs`
// ---------------------------------------------------------------------------

#[test]
fn h3_unreported_l2_capacity_returns_none_and_fails_closed() {
    let base = synthetic_gpu_device_physics(0xA1, 32, 64 * 1024, 0.01);
    let mut no_l2_cap = base.spec().hierarchy().clone();
    for lvl in &mut no_l2_cap.memory_levels {
        if lvl.role == seismic_operand::MemoryLevelRole::L2 {
            lvl.capacity_bytes = None;
        }
    }
    let spec = base.spec().as_ref().clone().with_hierarchy(no_l2_cap).unwrap();
    assert_eq!(seismic_schedule::physics::reported_l2_bytes_for_spec(&spec), None);
    let panicked = std::panic::catch_unwind(|| {
        let _ = seismic_schedule::physics::device_l2_bytes_for_spec(&spec);
    })
    .is_err();
    assert!(
        panicked,
        "device_l2_bytes_for_spec must panic instead of silently returning 0 when L2 capacity is unreported"
    );
}

#[test]
fn h3_resource_graph_try_from_physics_rejects_broken_shared_capacity_and_hybrid() {
    let base = synthetic_gpu_device_physics(0xA2, 32, 64 * 1024, 0.01);

    // 1. SharedCapacity without shared_pool_id must return Err instead of silently downgrading to Opaque.
    let mut missing_pool_id = base.spec().hierarchy().clone();
    for lvl in &mut missing_pool_id.memory_levels {
        if lvl.role == seismic_operand::MemoryLevelRole::Workgroup {
            lvl.backing = MemoryBackingKind::SharedCapacity;
            lvl.shared_pool_id = None;
        }
    }
    let spec_missing = base
        .spec()
        .as_ref()
        .clone()
        .with_hierarchy(missing_pool_id)
        .unwrap();
    let phys_missing = calibrate_gpu_physics(&spec_missing, 0.01, 20.0);
    let err_missing = ResourceGraph::try_from_physics(&phys_missing).unwrap_err();
    assert!(
        err_missing.contains("without shared_pool_id"),
        "expected missing shared_pool_id error, got: {err_missing}"
    );

    // 2. SharedCapacity pointing to a non-existent pool id must return Err.
    let mut dangling_pool = base.spec().hierarchy().clone();
    for lvl in &mut dangling_pool.memory_levels {
        if lvl.role == seismic_operand::MemoryLevelRole::Workgroup {
            lvl.backing = MemoryBackingKind::SharedCapacity;
            lvl.shared_pool_id = Some(99);
        }
    }
    let spec_dangling = base
        .spec()
        .as_ref()
        .clone()
        .with_hierarchy(dangling_pool)
        .unwrap();
    let phys_dangling = calibrate_gpu_physics(&spec_dangling, 0.01, 20.0);
    let err_dangling = ResourceGraph::try_from_physics(&phys_dangling).unwrap_err();
    assert!(
        err_dangling.contains("missing shared_pool_id 99"),
        "expected dangling shared_pool_id error, got: {err_dangling}"
    );

    // 3. Hybrid on DRAM (no lower spill tier) must return Err instead of silently downgrading to Opaque.
    let mut hybrid_dram = base.spec().hierarchy().clone();
    for lvl in &mut hybrid_dram.memory_levels {
        if lvl.role == seismic_operand::MemoryLevelRole::Dram {
            lvl.backing = MemoryBackingKind::Hybrid;
        }
    }
    let spec_hybrid = base
        .spec()
        .as_ref()
        .clone()
        .with_hierarchy(hybrid_dram)
        .unwrap();
    let phys_hybrid = calibrate_gpu_physics(&spec_hybrid, 0.01, 20.0);
    let err_hybrid = ResourceGraph::try_from_physics(&phys_hybrid).unwrap_err();
    assert!(
        err_hybrid.contains("without a lower spill tier"),
        "expected missing spill tier error, got: {err_hybrid}"
    );
}

