//! Bind a measurement to the schedule invocation that supplied its work.
//! Compile timing stays outside the device-time comparison.
use seismic_loop_ir::TensorId;
use seismic_measure::floor::execution;
pub use seismic_measure::floor::execution::*;
use seismic_schedule::{BoundVariant, RetirementReceipt};

pub type TrafficTotals = execution::TrafficTotals<TensorId>;
pub type ExecFloorSummary = execution::ExecFloorSummary<TensorId>;
pub type TensorTraffic = seismic_schedule::TensorTraffic;

/// Full execution report binding a `RetirementReceipt`, its [`ExecFloorSummary`]
/// (backed by [`seismic_measure::FloorLedger`] when evaluated against
/// [`MeasuredCeilings`]), and strictly separated `CompileTiming`.
#[derive(Clone, Debug, PartialEq)]
pub struct ExecutionReport {
    /// Timing and traffic for this invocation. The receipt has no independently
    /// recorded semantic problem or residency. Attaching either after retirement
    /// would allow an unrelated workload to inherit this time.
    pub receipt: RetirementReceipt,
    pub ledger: ExecFloorSummary,
    pub compile: CompileTiming,
}

impl ExecutionReport {
    fn retire(
        bound: &BoundVariant<'_>,
        ledger: ExecFloorSummary,
        compile: CompileTiming,
        cancelled_waits: u32,
        released_leases: u32,
    ) -> Self {
        let receipt = bound.retire_measured(&ledger, cancelled_waits, released_leases);
        Self {
            receipt,
            ledger,
            compile,
        }
    }

    /// Single source of truth for this report's execution gap.
    pub fn execution_gap(&self) -> ExecutionGap {
        self.ledger.gap
    }

    pub fn bound_provenance(&self) -> FloorBoundProvenance {
        self.ledger.bound_provenance()
    }
}

/// Construct a [`RetirementReceipt`] and [`FloorLedger`] from a GPU-measured
/// `observed_gpu_ns` (strictly excluding `compile` timings).
#[allow(clippy::too_many_arguments)]
pub fn build_execution_report(
    bound: &BoundVariant<'_>,
    spec: HardwareFloorSpec,
    traffic: TrafficTotals,
    flops: u64,
    observed_gpu_ns: f64,
    ptxas: PtxasStats,
    compile: CompileTiming,
    cancelled_waits: u32,
    released_leases: u32,
) -> ExecutionReport {
    let ledger = ExecFloorSummary::from_profile(spec, traffic, flops, observed_gpu_ns, ptxas);
    ExecutionReport::retire(bound, ledger, compile, cancelled_waits, released_leases)
}

/// Construct an [`ExecutionReport`] whose service estimates are computed
/// strictly by [`seismic_measure::FloorLedger`] from empirically calibrated
/// [`MeasuredCeilings`] (such as `&DevicePhysics`).
#[allow(clippy::too_many_arguments)]
pub fn build_execution_report_with_ceilings<C: MeasuredCeilings>(
    bound: &BoundVariant<'_>,
    ceilings: &C,
    device_name: impl Into<String>,
    executor: &ExecutorKey,
    store: &StoreKey,
    pipe: &PipeKind,
    rung: FloorRung,
    traffic: TrafficTotals,
    flops: u64,
    observed_gpu_ns: f64,
    launch_boundary_us: f64,
    ptxas: PtxasStats,
    compile: CompileTiming,
    cancelled_waits: u32,
    released_leases: u32,
) -> Result<ExecutionReport, FloorError> {
    let ledger = ExecFloorSummary::from_ceilings(
        ceilings,
        device_name,
        executor,
        store,
        pipe,
        rung,
        traffic,
        flops,
        observed_gpu_ns,
        launch_boundary_us,
        ptxas,
    )?;
    Ok(ExecutionReport::retire(
        bound,
        ledger,
        compile,
        cancelled_waits,
        released_leases,
    ))
}

/// Build an [`ExecutionReport`] for a bound launch when only a caller-supplied
/// [`HardwareFloorSpec`] is available (without an opened [`DevicePhysics`]).
///
/// [`DeviceSpec`](seismic_operand::DeviceSpec) carries pure static legality and
/// topology only; callers with calibrated [`DevicePhysics`](seismic_operand::DevicePhysics)
/// should use [`build_execution_report_with_ceilings`].
#[allow(clippy::too_many_arguments)]
pub fn build_execution_report_from_bound(
    bound: &BoundVariant<'_>,
    fallback_spec: HardwareFloorSpec,
    traffic: TrafficTotals,
    flops: u64,
    observed_gpu_ns: f64,
    ptxas: PtxasStats,
    compile: CompileTiming,
    cancelled_waits: u32,
    released_leases: u32,
) -> ExecutionReport {
    build_execution_report(
        bound,
        fallback_spec,
        traffic,
        flops,
        observed_gpu_ns,
        ptxas,
        compile,
        cancelled_waits,
        released_leases,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_loop_ir::{
        Block, ControlScopeId, LoopProgram, PrecisionContract, RegionValue, WorkDomainId,
        WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
    };
    use seismic_operand::{
        DeviceCapabilities, DeviceSpec, DialectVersionFloor, HardExecutionLimits, HostNode,
        MemoryBackingKind, MemoryLevelSpec, OnChipHierarchySpec, PhysicalIdentity,
        StorageCapabilities, SubgroupContract, SubgroupOps,
    };
    use seismic_schedule::{InvocationId, PlanBuilder, PlanOptimality};

    fn dummy_bound_artifact() -> seismic_schedule::CompiledArtifact {
        let prog = LoopProgram {
            source_hash: 0xF100_0001,
            params: vec![],
            tensors: vec![],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: Vec::new(),
            },
            result: RegionValue::Tensor(TensorId(0)),
            use_edges: vec![],
            precision: PrecisionContract::default_fidelity_margin(),
            work_domains: vec![WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::Contraction,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            }],
        };
        let target = DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0xF1; 16]),
            DeviceCapabilities {
                subgroup: SubgroupContract::GuaranteedFixed(32),
                subgroup_ops: SubgroupOps::FULL,
                matrix_atoms: vec![],
                packed_dots: vec![],
                storage: StorageCapabilities {
                    workgroup_16bit: true,
                    ..StorageCapabilities::default()
                },
                float_controls: Default::default(),
                execution_mode_edges: vec![],
            },
            HardExecutionLimits {
                max_threads_per_cta: 1024,
                max_local_size: [1024, 1024, 64],
                residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                    max_ctas_per_sm: 16,
                    max_warps_per_sm: 32,
                    max_regs_per_thread: 128,
                    max_regs_per_sm: 32_768,
                    reg_alloc_granularity: 8,
                }),
                max_smem_bytes_per_cta: 32 * 1024,
                max_static_smem_bytes_per_cta: 32 * 1024,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 4096,
                max_grid_dim: [65535, 65535, 65535],
                min_buffer_alignment_bytes: 256,
                supports_in_dispatch_host_poll: false,
                max_subgroups_per_cta: None,
            },
            DialectVersionFloor::CudaPtx {
                sm_arch: 86,
                ptx_major: 8,
                ptx_minor: 0,
            },
            OnChipHierarchySpec {
                memory_levels: vec![
                    MemoryLevelSpec {
                        role: seismic_operand::MemoryLevelRole::Workgroup,
                        level_name: "workgroup".into(),
                        backing: MemoryBackingKind::Dedicated,
                        capacity_bytes: Some(64 * 1024),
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
                shared_pools: vec![],
                host_numa_node: HostNode::Node(0),
                execution_domain_ids: (0..32).collect(),
            },
        )
        .expect("valid floor unit DeviceSpec");
        let mut pb = PlanBuilder::new(&prog, target);
        pb.mark_domain_eliminated(WorkDomainId(0), "floor unit test".into())
            .expect("eliminate domain");
        pb.finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish artifact")
    }

    #[test]
    fn independent_transfer_hides_launch_without_overstating_lower_bound() {
        let art = dummy_bound_artifact();
        let bound = art.bind(InvocationId(1), vec![]).expect("bind");

        // 100 MB at 1000 GB/s = 100_000 ns (100 us) transfer; 10_000 ns (10 us) launch.
        // An independent 100 us transfer can hide a 10 us launch, so the true lower
        // bound is max(100 us, 10 us) = 100 us, NOT 110 us.
        let traffic = TrafficTotals::from_per_tensor(vec![TensorTraffic {
            tensor: TensorId(0),
            read_bytes: 100_000_000,
            write_bytes: 0,
        }]);
        let spec = HardwareFloorSpec::measured("test-gpu", 1_000.0, 100.0, 10_000.0)
            .with_io_floor_ns(100_000.0);
        let report = build_execution_report(
            &bound,
            spec,
            traffic,
            1_000_000_000, // 1 GFLOP at 100 TFLOP/s = 10_000 ns (10 us)
            125_000.0,     // 125 us observed -> 1.25x over 100 us
            PtxasStats::default(),
            CompileTiming::default(),
            0,
            0,
        );

        assert!((report.ledger.unpadded_bytes_floor_ns - 100_000.0).abs() < 1e-6);
        assert!((report.ledger.unpadded_compute_floor_ns - 10_000.0).abs() < 1e-6);
        assert!((report.ledger.unpadded_io_floor_ns - 100_000.0).abs() < 1e-6);
        assert!((report.ledger.launch_floor_ns - 10_000.0).abs() < 1e-6);
        assert!(
            (report.ledger.strengthened_lower_bound_ns - 100_000.0).abs() < 1e-6,
            "lower bound must be max(100 us, 10 us) = 100 us, never 110 us; got {}",
            report.ledger.strengthened_lower_bound_ns
        );
        assert!((report.ledger.partial_lower_bound_ns - 100_000.0).abs() < 1e-6);
        assert_eq!(
            report.ledger.measured_axes,
            vec![
                FloorAxis::Bytes,
                FloorAxis::Compute,
                FloorAxis::Io,
                FloorAxis::Launch,
            ]
        );
        assert!(report.ledger.unknown_axes.is_empty());
        assert_eq!(report.ledger.gap, ExecutionGap::Ratio(1.25));
        assert_eq!(report.receipt.execution_gap(), ExecutionGap::Ratio(1.25));
    }

    #[test]
    fn unmeasured_active_axis_fails_closed_with_explicit_unknown_axes_and_partial_bound() {
        let art = dummy_bound_artifact();
        let bound = art.bind(InvocationId(2), vec![]).expect("bind");

        // Active bytes (measured -> 100 us) + active flops (UNMEASURED) + launch (10 us).
        // Must fail closed to ExecutionGap::Unknown with explicit unknown_axes = [Compute],
        // while still surfacing partial_lower_bound_ns = 100 us for diagnostics.
        let traffic = TrafficTotals::from_per_tensor(vec![TensorTraffic {
            tensor: TensorId(0),
            read_bytes: 100_000_000,
            write_bytes: 0,
        }]);
        let partial_spec = HardwareFloorSpec {
            device_name: "partial-gpu".into(),
            peak_hbm_gb_s: Some(1_000.0),
            peak_compute_tflops: None,
            io_floor_ns: None,
            launch_floor_ns: Some(10_000.0),
        };
        assert!(!partial_spec.has_measured_floor_for(traffic.total_bytes(), 1_000_000));

        let report = build_execution_report(
            &bound,
            partial_spec,
            traffic,
            1_000_000,
            120_000.0,
            PtxasStats::default(),
            CompileTiming::default(),
            0,
            0,
        );

        assert_eq!(report.ledger.gap, ExecutionGap::Unknown);
        assert_eq!(report.execution_gap(), ExecutionGap::Unknown);
        assert_eq!(report.receipt.execution_gap(), ExecutionGap::Unknown);
        assert_eq!(
            report.ledger.measured_axes,
            vec![FloorAxis::Bytes, FloorAxis::Launch]
        );
        assert_eq!(report.ledger.unknown_axes, vec![FloorAxis::Compute]);
        assert!((report.ledger.partial_lower_bound_ns - 100_000.0).abs() < 1e-6);
        assert_eq!(report.ledger.unpadded_max_ns, 0.0);
        assert_eq!(report.ledger.strengthened_lower_bound_ns, 0.0);
    }

    #[test]
    fn io_transfer_alone_dominates_launch_without_summing() {
        let art = dummy_bound_artifact();
        let bound = art.bind(InvocationId(3), vec![]).expect("bind");

        // 100 us independent I/O transfer + 10 us launch, zero HBM/FLOPs.
        let spec = HardwareFloorSpec {
            device_name: "io-gpu".into(),
            peak_hbm_gb_s: None,
            peak_compute_tflops: None,
            io_floor_ns: Some(100_000.0),
            launch_floor_ns: Some(10_000.0),
        };
        let report = build_execution_report(
            &bound,
            spec,
            TrafficTotals::default(),
            0,
            105_000.0,
            PtxasStats::default(),
            CompileTiming::default(),
            0,
            0,
        );

        assert_eq!(
            report.ledger.measured_axes,
            vec![FloorAxis::Io, FloorAxis::Launch]
        );
        assert!(report.ledger.unknown_axes.is_empty());
        assert!((report.ledger.strengthened_lower_bound_ns - 100_000.0).abs() < 1e-6);
        assert_eq!(report.ledger.gap, ExecutionGap::Ratio(1.05));
        assert_eq!(report.receipt.execution_gap(), report.ledger.gap);

        // An I/O-only invocation with missing dispatch evidence has work,
        // even with no tensor traffic and no arithmetic.
        let incomplete = build_execution_report(
            &bound,
            HardwareFloorSpec::unmeasured("io-gpu").with_io_floor_ns(100_000.0),
            TrafficTotals::default(),
            0,
            105_000.0,
            PtxasStats::default(),
            CompileTiming::default(),
            0,
            0,
        );
        assert_eq!(incomplete.ledger.unknown_axes, [FloorAxis::Launch]);
        assert_eq!(incomplete.execution_gap(), ExecutionGap::Unknown);
        assert_eq!(incomplete.receipt.execution_gap(), ExecutionGap::Unknown);
    }

    #[test]
    fn materialized_intermediate_writes_and_littles_law_cliff_integrate_with_floor_ledger() {
        let art = dummy_bound_artifact();
        let bound = art.bind(InvocationId(4), vec![]).expect("bind");

        let dram_pool = ResourcePoolDescriptor::bytes(
            ResourcePoolId(0),
            "device_dram",
            None,
            1_000.0,
            RateCeilingKind::Architectural,
            false,
        );
        let step_work = CompulsoryStepWork {
            batch_size: 4,
            dense_weight_bytes_star: 4_000_000,
            actual_dense_weight_bytes: 4_000_000,
            unique_shared_prefix_bytes_star: 2_000_000,
            actual_shared_prefix_bytes: 2_000_000,
            distinct_routed_partitions: 0,
            routed_partition_bytes_star: 0,
            actual_routed_partition_bytes: 0,
            dirty_write_pool: dram_pool.id,
            compulsory_persistent_write_bytes: 1_000_000,
            actual_dirty_write_bytes: 3_500_000, // 2.5 MB materialized scratch
        };
        assert_eq!(step_work.materialized_intermediate_write_bytes(), 2_500_000);

        let dram = step_work.to_pool_resource_audit(&dram_pool, WorkEvidenceKind::Observed);
        // Little's Law: B = 1000 GB/s, L = 400 ns -> C_min = 400 KB; F = 128 KB -> cliff!
        let cliff = LittlesLawCheck::new(dram_pool.id, 1_000e9, 400.0, 128_000.0);
        assert!((cliff.required_in_flight_bytes() - 400_000.0).abs() < 1e-6);
        assert!(cliff.is_latency_cliff());
        assert!((cliff.effective_bandwidth_bytes_per_s() - 320e9).abs() < 1e-3);

        let tf = ThreeFactorFloorReport::from_audits(
            vec![dram],
            0.0,
            9.5, // matches actual_time_us = 9.5 MB / 1000 GB/s = 9.5 us
            12.0,
            None,
        )
        .with_compulsory_step_work(step_work)
        .with_littles_law_check(cliff);

        let exec_report = build_execution_report(
            &bound,
            HardwareFloorSpec::measured("test-gpu", 1_000.0, 100.0, 1_000.0),
            TrafficTotals::from_per_tensor(vec![TensorTraffic {
                tensor: TensorId(0),
                read_bytes: 6_000_000,
                write_bytes: 3_500_000,
            }]),
            0,
            12_000.0,
            PtxasStats::default(),
            CompileTiming::default(),
            0,
            0,
        );
        let ledger = exec_report.ledger.with_three_factor_report(tf);
        let triggers = ledger.evaluate_audit_triggers();

        assert!(
            triggers.iter().any(|t| matches!(
                t,
                FloorAuditTrigger::MaterializedIntermediateWriteTrigger {
                    pool_id,
                    materialized_intermediate_bytes: 2_500_000,
                    ..
                } if *pool_id == dram_pool.id
            )),
            "expected MaterializedIntermediateWriteTrigger, got {triggers:?}"
        );
        assert!(
            triggers.iter().any(|t| matches!(
                t,
                FloorAuditTrigger::OverlapAndLittlesLawTrigger {
                    littles_law_cliffs,
                    ..
                } if littles_law_cliffs.len() == 1 && littles_law_cliffs[0].pool_id == dram_pool.id
            )),
            "expected OverlapAndLittlesLawTrigger for Little's Law cliff, got {triggers:?}"
        );
    }

    #[test]
    fn execution_report_with_ceilings_delegates_to_single_owner_floor_ledger() {
        use seismic_measure::{
            CalibrationError, MemoryHierarchyProbe, PipeThroughputProbe, SubmissionQuantumProbe,
        };

        let art = dummy_bound_artifact();
        let bound = art.bind(InvocationId(7), vec![]).expect("bind");
        let exec = ExecutorKey::from("cuda:0");
        let store = StoreKey::from("device-memory:cuda:0");
        let traffic = TrafficTotals::from_per_tensor(vec![TensorTraffic {
            tensor: TensorId(0),
            read_bytes: 100_000_000,
            write_bytes: 0,
        }]);

        // DevicePhysics without recorded ceilings fails closed through MeasuredCeilings.
        let uncalibrated = bound
            .artifact()
            .target()
            .calibrate_fixture(|_| Ok(1.0))
            .expect("fixture DevicePhysics");
        let err = build_execution_report_with_ceilings(
            &bound,
            &uncalibrated,
            "uncalibrated-gpu",
            &exec,
            &store,
            &PipeKind::ScalarF32Fma,
            FloorRung::Rung0ExactM1,
            traffic.clone(),
            1_000_000_000,
            125_000.0,
            10.0,
            PtxasStats::default(),
            CompileTiming::default(),
            0,
            0,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            FloorError::Calibration(CalibrationError::MissingExecutor(_))
        ));

        // Calibrate DevicePhysics with seismic-measure probe outputs (distinct peak vs sustained)
        // and build ExecutionReport.
        let calibrated = uncalibrated
            .with_memory_tier_physics(
                store.clone(),
                MemoryHierarchyProbe::from_measured_peak_and_sustained(
                    1_000.0, 900.0, 0.01, None, "test:hbm",
                )
                .unwrap(),
            )
            .unwrap()
            .with_pipe_rates(
                exec.clone(),
                PipeThroughputProbe::from_measured_rates(
                    &[(PipeKind::ScalarF32Fma, 100_000.0)],
                    0.01,
                    "test:pipes",
                )
                .unwrap(),
            )
            .with_submission_physics(
                exec.clone(),
                SubmissionQuantumProbe::from_measured_timings(10.0, 15.0, 0.01, "test:submit")
                    .unwrap(),
            );

        let report = build_execution_report_with_ceilings(
            &bound,
            &calibrated,
            "calibrated-gpu",
            &exec,
            &store,
            &PipeKind::ScalarF32Fma,
            FloorRung::Rung0ExactM1,
            traffic,
            1_000_000_000, // 1 GFLOP / 100,000 GOps/s = 0.01 ms = 10_000 ns
            125_000.0,     // 125 us observed vs 100 us floor -> 1.25x
            10.0,          // 10 us launch boundary
            PtxasStats::default(),
            CompileTiming::default(),
            0,
            0,
        )
        .expect("calibrated DevicePhysics produces ExecutionReport");

        let single_owner = report
            .ledger
            .floor_ledger
            .as_ref()
            .expect("single-owner seismic_measure::FloorLedger attached");
        assert!((single_owner.l_bytes_ms - 0.1).abs() < 1e-9);
        assert!((single_owner.l_compute_ms - 0.01).abs() < 1e-9);
        assert!((single_owner.l_floor_ms - 0.1).abs() < 1e-9);
        assert!((report.ledger.unpadded_bytes_floor_ns - 100_000.0).abs() < 1e-6);
        assert!((report.ledger.unpadded_compute_floor_ns - 10_000.0).abs() < 1e-6);
        assert!((report.ledger.strengthened_lower_bound_ns - 100_000.0).abs() < 1e-6);
        assert_eq!(report.ledger.gap, ExecutionGap::Ratio(1.25));
        assert_eq!(
            report.bound_provenance(),
            FloorBoundProvenance::EmpiricalRanking
        );
    }

    #[test]
    fn timing_and_matching_audits_cannot_establish_compulsory_work() {
        let art = dummy_bound_artifact();
        let bound = art.bind(InvocationId(9), vec![]).expect("bind");
        let traffic = TrafficTotals::from_per_tensor(vec![TensorTraffic {
            tensor: TensorId(0),
            read_bytes: 10_000_000,
            write_bytes: 0,
        }]);
        let base = build_execution_report(
            &bound,
            HardwareFloorSpec::measured("test-gpu", 1_000.0, 100.0, 1_000.0),
            traffic,
            0,
            20_000.0, // 20 us observed
            PtxasStats::default(),
            CompileTiming::default(),
            0,
            0,
        );
        assert_eq!(
            base.bound_provenance(),
            FloorBoundProvenance::EmpiricalRanking
        );

        // 1. Mutating public `conditional_lower_bound_us` / `architectural_lower_bound_us` on an
        //    EmpiricalProbe-only report must leave provenance unchanged.
        let emp_pool = ResourcePoolDescriptor::bytes(
            ResourcePoolId(0),
            "empirical_dram",
            None,
            1_000.0,
            RateCeilingKind::EmpiricalProbe,
            false,
        );
        let emp_audit =
            ResourceWorkAudit::from_pool(&emp_pool, 10_000_000.0, None, Some(10_000_000.0));
        let mut forged = ThreeFactorFloorReport::from_audits(
            vec![emp_audit],
            1.0, // positive dag_span_us alone sets conditional_lower_bound_us = Some(1.0)
            10.0,
            20.0,
            None,
        );
        forged.conditional_lower_bound_us = Some(10.0);
        forged.architectural_lower_bound_us = Some(10.0);
        let after_forged = base.ledger.clone().with_three_factor_report(forged);
        assert_eq!(
            after_forged.bound_provenance(),
            FloorBoundProvenance::EmpiricalRanking
        );

        // 2. Real Architectural audit bound to a DIFFERENT observed time (actual_us = 50 us != 20 us)
        //    MUST NOT upgrade provenance.
        let arch_pool = ResourcePoolDescriptor::bytes(
            ResourcePoolId(0),
            "arch_dram",
            None,
            1_000.0,
            RateCeilingKind::Architectural,
            false,
        );
        let arch_audit =
            ResourceWorkAudit::from_pool(&arch_pool, 10_000_000.0, None, Some(10_000_000.0));
        let mismatched = ThreeFactorFloorReport::from_audits(
            vec![arch_audit.clone()],
            0.0,
            10.0,
            50.0, // does not match summary.observed_gpu_ns (20_000 ns)
            None,
        );
        let after_mismatched = base.ledger.clone().with_three_factor_report(mismatched);
        assert_eq!(
            after_mismatched.bound_provenance(),
            FloorBoundProvenance::EmpiricalRanking
        );

        // Even matching aggregate work and timing cannot identify a
        // problem. A mutable three-factor breakdown carries no such proof.
        let valid_arch =
            ThreeFactorFloorReport::from_audits(vec![arch_audit], 0.0, 10.0, 20.0, None);
        let attached = base.ledger.clone().with_three_factor_report(valid_arch);
        assert_eq!(
            attached.bound_provenance(),
            FloorBoundProvenance::EmpiricalRanking
        );
    }
}
