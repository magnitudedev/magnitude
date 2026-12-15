//! Claim F5: Compulsory Issue, Synchronization, Barrier, and Launch-Overhead Bounds Oracle.
//!
//! Exercises the real production `seismic_schedule::planner` (`FormationBounds`,
//! `FormationFloor`, `FormedCeiling`, `evaluate_dag_plan_critical_path*`,
//! `evaluate_resource_services`, `project_resource_services`, `EventDemand`,
//! `ComputeDemand`, `ArithmeticDemand`, `GpuFma`) and `seismic_schedule::planning::partition`
//! (`search_optimal_partition_plan_with_resources`, `search_partition_stream`,
//! `propose_plan_graph_alternatives_for_device_spec`, `DecisionOutcome`, `PlanObligation`)
//! to prove:
//!
//! 1. **Monotonicity (`Fast <= Nominal <= Slow`) & Non-Understatement**:
//!    Compulsory launch overhead (`Launch * launch_count`), GPU workgroup issue
//!    (`GpuGroup`), workgroup barriers (`EventDemand::Exact(k) * waves`),
//!    subgroup barriers (`EventDemand::Exact(k) * waves`), real provider-derived
//!    GPU FMA chains & waves (`GpuFmaWave` / `GpuFmaStep`), and scalar issue
//!    demands (`ArithmeticDemand` / `CpuScalarOp`) are never understated across
//!    `ResponsePoint::Fast <= Nominal <= Slow` (both differential and
//!    `includes_dispatch = true` calibrations), and `FormationBounds::node().lower_us()
//!    <= Fast <= Nominal <= Slow <= ceiling`.
//! 2. **Fail-Closed Barrier & Emission Accounting**:
//!    `EventDemand::Unresolved`, `EventDemand::Conditional(_)`, and
//!    `EventDemand::IfDeviceLocal(_)` — as well as `BarrierEmission::Opaque`,
//!    `BarrierSites { async_wait > 0 }`, and emitted barrier sites paired with
//!    `Exact(0)` / `Inapplicable` — fail closed with `MissingServiceRates::BARRIER_COUNT`
//!    / `SUBGROUP_BARRIER_COUNT` across `evaluate_resource_services`,
//!    `evaluate_dag_plan_critical_path`, `FormationBounds::ceiling`, and
//!    `search_optimal_partition_plan_with_resources` (`Decision::authorize` returns `Err`),
//!    never silently billed as `0.0`.
//! 3. **Multi-Launch DAG Compulsory Overhead & Barrier Waves**:
//!    Multi-launch nodes (`launch_count > 1`), parallel multi-launch DAGs, serial
//!    chains, diamond DAGs, and multi-launch `RegionPrice`s never drop per-launch
//!    compulsory overhead or barrier waves under `FormationBounds::node`,
//!    `FormationBounds::region`, `FormationFloor::combine`, `FormationFloor::share`,
//!    and `FormationBounds::ceiling`.
//! 4. **Adversarial Differential Sweep Across Four Architectures (0 False Exclusions)**:
//!    Dense adversarial sweep across calibrated SM120 CUDA, Apple9 Metal
//!    (`Reported` + `CompilerManaged`), Vulkan RDNA3 (`Reported` Wave32 +
//!    `CompilerManaged` `RequestableSet {32, 64}`), and CPU fixtures verifying
//!    `FormationFloor::lower_us() <= actual_loaded_dag_us` and
//!    `!floor.strictly_slower_than(&ceiling)` for every legal barrier, issue,
//!    launch, load-sector, and residency configuration (0 false exclusions,
//!    exact tie preservation, and strictly slower dominated rival pruning).

mod common;

use std::num::NonZeroU32;

use seismic_lang::precision::PrecisionContract;
use seismic_lang::program::{StagedBindings, check_module, monomorphize_entry, parse_module};
use seismic_lang::registry::representation;
use seismic_lang::types::DType;
use seismic_loop_ir::TensorRole;
use seismic_loop_ir::compute::ViewDecl;
use seismic_loop_ir::compute::lift_ast::lift_monomorphized_entry;
use seismic_operand::{
    CpuScalarOp, DevicePhysics, DeviceSpec, PhysicalService, ResidencyLimits, SampledRate,
    SubgroupContract,
};
use seismic_schedule::ScheduleProgramOptions;
use seismic_schedule::physics::ResourceGraph;
use seismic_schedule::planner::{
    ArithmeticDemand, BarrierEmission, BarrierSites, CandidateEligibility, ComputeDemand,
    DagLaunchNode, DagMaterializationEdge, DagPlanCandidate, DecisionOutcome, EventDemand,
    FormationBounds, FormedKernelResources, GpuFma, InstructionDemand, MissingServiceRates,
    PhysicalCandidateSpec, PlanObligation, ResourceServiceDemand,
    default_resource_graph_for_device, evaluate_dag_plan_critical_path_with_resources,
    evaluate_resource_services, project_resource_services,
};
use seismic_schedule::planning::partition::{
    GlobalSearchConfig, OpBarrierFlags, RegionAlternative, RegionProposals, StepOpPortDesc,
    StepOperatorNode, WireGeometry, propose_plan_graph_alternatives_for_device_spec,
    search_optimal_partition_plan_with_resources,
};
use seismic_schedule::planning::plan_graph::build_plan_graph_from_composed_for_device_spec;
use seismic_schedule::planning::providers::{
    ContinuationSignature, ContractMapPayload, EffectBarrierContract, ExecutableAlternative,
    ExecutionPhaseSpec, FrontierAlternative, TypedOpExecutionPayload,
};
use seismic_schedule::planning::region_compose::{
    EntryPortBinding, EntryResourceEstimate, ParallelDomainSummary, RegionDispatchRegime,
    RegionEntryInput, RegionPortTarget, RegionValueId, compose_region_for_device_spec,
};
use seismic_schedule::scratch::LaunchLocalSmemLayout;

// ---------------------------------------------------------------------------
// Helpers: Device Fixtures, Real Seismic Provider Extraction, & Region Builders
// ---------------------------------------------------------------------------

fn sampled_physics_for_spec(
    spec: &DeviceSpec,
    inclusive_barriers: bool,
    inclusive_issue: bool,
    inclusive_scalar: bool,
) -> DevicePhysics {
    let wrap_issue = |lo: f64, nom: f64, hi: f64| -> Result<SampledRate, String> {
        let rate = SampledRate::new(lo, nom, hi, 5)?;
        Ok(if inclusive_issue {
            rate.inclusive()
        } else {
            rate
        })
    };
    let wrap_barrier = |lo: f64, nom: f64, hi: f64| -> Result<SampledRate, String> {
        let rate = SampledRate::new(lo, nom, hi, 5)?;
        Ok(if inclusive_barriers {
            rate.inclusive()
        } else {
            rate
        })
    };
    let wrap_scalar = |lo: f64, nom: f64, hi: f64| -> Result<SampledRate, String> {
        let rate = SampledRate::new(lo, nom, hi, 5)?;
        Ok(if inclusive_scalar {
            rate.inclusive()
        } else {
            rate
        })
    };
    spec.calibrate_sampled_fixture(|service| match service {
        PhysicalService::DramRead => SampledRate::new(800.0, 1_000.0, 1_250.0, 5),
        PhysicalService::L2Read => SampledRate::new(2_400.0, 3_000.0, 3_600.0, 5),
        PhysicalService::LoadStore | PhysicalService::WorkgroupMemory => {
            SampledRate::new(4_000.0, 5_000.0, 6_000.0, 5)
        }
        PhysicalService::VectorF32 => SampledRate::new(20_000.0, 40_000.0, 60_000.0, 5),
        PhysicalService::Matrix(_) => SampledRate::new(100_000.0, 150_000.0, 200_000.0, 5),
        PhysicalService::Launch => SampledRate::new(1_500.0, 2_000.0, 3_000.0, 5),
        PhysicalService::WorkgroupBarrier => wrap_barrier(20.0, 35.0, 55.0),
        PhysicalService::SubgroupBarrier => wrap_barrier(8.0, 14.0, 22.0),
        PhysicalService::GpuGroup => wrap_issue(0.02, 0.04, 0.08),
        PhysicalService::GpuFmaWave => wrap_issue(4.0, 8.0, 16.0),
        PhysicalService::GpuFmaStep => wrap_issue(0.25, 0.5, 1.0),
        PhysicalService::GpuScalar(_) => wrap_scalar(2.0, 4.0, 8.0),
        PhysicalService::CpuScalar(_, _) => wrap_scalar(1.0, 2.0, 4.0),
        PhysicalService::CpuQ8(_) | PhysicalService::PackedIntDot(_, _) => {
            SampledRate::new(1.0, 2.0, 4.0, 5)
        }
        PhysicalService::CpuTileSession => SampledRate::new(0.002, 0.004, 0.008, 5),
    })
    .expect("valid sampled DevicePhysics fixture")
}

fn rdna3_reported_wave32_spec() -> DeviceSpec {
    let base = common::rdna3_device_spec();
    let (id, mut caps, limits, dialect, hierarchy) = base.into_parts();
    caps.subgroup = SubgroupContract::GuaranteedFixed(32);
    DeviceSpec::try_new(id, caps, limits, dialect, hierarchy)
        .expect("valid RDNA3 Wave32 Reported spec")
}

fn rdna3_compiler_managed_spec() -> DeviceSpec {
    let base = common::rdna3_device_spec();
    let (id, caps, mut limits, dialect, hierarchy) = base.into_parts();
    limits.residency = ResidencyLimits::CompilerManaged;
    DeviceSpec::try_new(id, caps, limits, dialect, hierarchy)
        .expect("valid RDNA3 CompilerManaged spec")
}

fn apple9_compiler_managed_spec() -> DeviceSpec {
    let base = common::apple9_device_spec();
    let (id, caps, mut limits, dialect, hierarchy) = base.into_parts();
    limits.residency = ResidencyLimits::CompilerManaged;
    DeviceSpec::try_new(id, caps, limits, dialect, hierarchy)
        .expect("valid Apple9 CompilerManaged spec")
}

fn make_port(name: &str, vid: Option<RegionValueId>) -> StepOpPortDesc {
    StepOpPortDesc {
        port_name: name.to_string(),
        value_id: vid,
        dtype: DType::F32,
        repr: representation("f32").expect("builtin f32 repr"),
        geometry: WireGeometry::dense_row(256, DType::F32),
        byte_size: 1024,
        escaped_external: false,
        has_implicit_or_inverse_consumer: false,
        has_external_state_effect: false,
    }
}

fn make_step_node(
    idx: usize,
    name: &str,
    in_vid: Option<RegionValueId>,
    out_vid: Option<RegionValueId>,
) -> StepOperatorNode {
    StepOperatorNode {
        node_idx: idx,
        entry_name: name.to_string(),
        bindings_signature: name.to_string(),
        regime: RegionDispatchRegime::Decode { batch_m: 1 },
        parallel_domain: ParallelDomainSummary {
            row_extent: Some("1".to_string()),
            col_extent: Some("256".to_string()),
            row_owned_cta: true,
        },
        barrier_flags: OpBarrierFlags::default(),
        resource_estimate: EntryResourceEstimate {
            smem_bytes: 0,
            regs_per_thread: 32,
        },
        shared_input_key: None,
        inputs: in_vid
            .map(|v| vec![make_port("in", Some(v))])
            .unwrap_or_default(),
        outputs: out_vid
            .map(|v| vec![make_port("out", Some(v))])
            .unwrap_or_default(),
    }
}

fn make_loaded_resources(
    block_threads: u32,
    registers_per_thread: u32,
    static_shared_bytes: u32,
    max_blocks_per_sm: u32,
    workgroup_sites: u32,
    subgroup_sites: u32,
) -> FormedKernelResources {
    FormedKernelResources {
        emission: BarrierEmission::Generated(BarrierSites {
            workgroup: workgroup_sites,
            subgroup: subgroup_sites,
            async_wait: 0,
        }),
        block_threads,
        registers_per_thread,
        local_bytes_per_thread: 0,
        static_shared_bytes,
        dynamic_shared_bytes: 0,
        max_blocks_per_sm: NonZeroU32::new(max_blocks_per_sm).expect("positive ctas"),
    }
}

fn make_region_alternative_from_launches(
    launches: Vec<(PhysicalCandidateSpec, Option<FormedKernelResources>)>,
    internal_edges: Vec<DagMaterializationEdge>,
) -> RegionAlternative {
    assert!(!launches.is_empty());
    let first_spec = launches[0].0.clone();
    let phases: Vec<ExecutionPhaseSpec> = launches
        .iter()
        .enumerate()
        .map(|(li, (spec, _))| {
            ExecutionPhaseSpec::launch(u32::try_from(li).unwrap(), "f5_launch", spec.clone())
        })
        .collect();
    let elig = CandidateEligibility::generic();
    let alt = ExecutableAlternative {
        payload: TypedOpExecutionPayload::ContractMap(ContractMapPayload::Map {
            vectorized: true,
            elems_per_thread: 4,
            block_threads: first_spec.block_threads,
            grid_strided: false,
        }),
        diagnostic_label: "f5_oracle",
        physical_spec: first_spec,
        phases,
        local_temps: Vec::new(),
        selected_planes: Vec::new(),
        proof_obligations: Vec::new(),
        bind_requirements: Vec::new(),
        eligibility: elig.clone(),
    };
    let mut record = FrontierAlternative::new(
        alt,
        LaunchLocalSmemLayout::default(),
        Vec::new(),
        ContinuationSignature::global_row_major(None, 16, &elig),
        EffectBarrierContract::from_fences(&[], false, false),
        1.0,
    );
    record.internal_edges = internal_edges;
    let mut region = RegionAlternative::from_frontier_alternative(record);
    assert_eq!(region.launch_units.len(), launches.len());
    for (unit, (_, loaded)) in region.launch_units.iter_mut().zip(launches) {
        unit.loaded = loaded;
    }
    region
}

/// Evaluate a single-region candidate through production `search_optimal_partition_plan_with_resources`
/// (which exercises `DecisionFold` -> `evaluate_dag_at` at `Fast`, `Nominal`, and `Slow`)
/// and return `(fast_us, nominal_us, slow_us)`.
fn observe_fast_nominal_slow(
    physics: &DevicePhysics,
    resources: &ResourceGraph,
    spec: PhysicalCandidateSpec,
    loaded: Option<FormedKernelResources>,
) -> (f64, f64, f64) {
    let nodes = [make_step_node(0, "f5_op", None, None)];
    let alt = make_region_alternative_from_launches(vec![(spec, loaded)], Vec::new());
    let config = GlobalSearchConfig::default();
    let (search, _) = search_optimal_partition_plan_with_resources(
        &nodes,
        physics,
        resources,
        &config,
        |_| Ok(RegionProposals::from(vec![(alt.clone(), ())])),
    )
    .expect("search_optimal_partition_plan_with_resources must succeed");
    search
        .decision
        .authorize(&search.winning_dag.id)
        .expect("complete calibrated plan must be authorized");
    match search.decision.outcome() {
        DecisionOutcome::Observed {
            fastest_us,
            nominal_us,
            slowest_us,
            ..
        } => (*fastest_us, *nominal_us, *slowest_us),
        DecisionOutcome::Priced { wall_us, .. } => (*wall_us, *wall_us, *wall_us),
        other => panic!("expected Observed or Priced decision, got {other:?}"),
    }
}

/// Lift and propose a real Seismic contraction kernel on SM120 through the real
/// production provider (`propose_plan_graph_alternatives_for_device_spec`) to obtain
/// genuine compiler-emitted `GpuFma` work (zero fabricated `GpuFma` structs).
fn real_provider_gpu_fma_launch(spec: &DeviceSpec) -> PhysicalCandidateSpec {
    const CONTRACT_SRC: &str = r#"
fn f5_dot_projection<dim M, dim N, dim K>(
    x: &[M, K] f32,
    w: &[N, K] f32,
    out: &mut [M, N] f32,
) {
    par for (r, c) in (0..M, 0..N) {
        let acc: f32 = contract for k in 0..K { (x[r, k], w[c, k]) };
        out[r, c] = acc;
    }
}
"#;
    let parsed = parse_module(CONTRACT_SRC).expect("parse contraction source");
    let checked = check_module(CONTRACT_SRC, &parsed).expect("check contraction source");
    let mut bindings = StagedBindings::default();
    bindings.known_dims.insert("M".into(), 1);
    bindings.known_dims.insert("N".into(), 1024);
    bindings.known_dims.insert("K".into(), 2048);
    let precision = PrecisionContract::default_fidelity_margin();
    let mono = monomorphize_entry(&checked, "f5_dot_projection", bindings, precision.clone())
        .expect("monomorphize f5_dot_projection");
    let lifted = lift_monomorphized_entry(&mono).expect("lift f5_dot_projection");
    let ports: Vec<EntryPortBinding> = lifted
        .program
        .views
        .iter()
        .filter_map(|view| match view {
            ViewDecl::Physical { id, role, .. } if *role != TensorRole::Scratch => {
                let name = format!("arg_{}", id.0);
                Some(EntryPortBinding {
                    local_tensor: *id,
                    port_name: name.clone(),
                    target: RegionPortTarget::External {
                        name,
                        is_mut: *role != TensorRole::Input,
                    },
                })
            }
            _ => None,
        })
        .collect();
    let mut program = lifted.program;
    program.precision = program.precision.intersect(&precision);
    let input = RegionEntryInput {
        entry_name: "f5_dot_projection".into(),
        bindings_signature: "m1_n1024_k2048".into(),
        program,
        port_bindings: ports,
        parallel_domain: ParallelDomainSummary::default(),
        resource_estimate: EntryResourceEstimate::default(),
    };
    let composed = compose_region_for_device_spec(
        &[input],
        RegionDispatchRegime::Decode { batch_m: 1 },
        spec,
    )
    .expect("compose contraction region");
    let options = ScheduleProgramOptions::for_device(spec)
        .with_precision(composed.program.precision.clone())
        .with_row_range(1..2);
    let pg = build_plan_graph_from_composed_for_device_spec(
        &composed,
        spec,
        Some(1),
        Some(&options),
        None,
        None,
    )
    .expect("build PlanGraph");
    let proposals = propose_plan_graph_alternatives_for_device_spec(
        &pg,
        &composed.program,
        false,
        spec,
        options.admit_quantized_act_i8,
        None,
    )
    .expect("propose contraction alternatives");
    proposals
        .alternatives
        .into_iter()
        .flat_map(|ra| ra.launch_units.into_iter())
        .map(|u| u.launch_payload.physical_spec)
        .find(|ps| ps.instruction_demand.gpu_fma != GpuFma::default() && !ps.is_symbolic())
        .expect("real production contraction provider must emit non-zero GpuFma demand")
}

// ---------------------------------------------------------------------------
// Test 1: Monotonicity (Fast <= Nominal <= Slow) & Non-Understatement
// ---------------------------------------------------------------------------

#[test]
fn f5_monotonicity_fast_nominal_slow_for_issue_launch_barriers_fma_and_scalar() {
    let spec = common::sm120_device_spec();

    for (inc_bar, inc_issue, inc_scalar) in [
        (false, false, false),
        (true, false, false),
        (false, true, false),
        (false, false, true),
        (true, true, true),
    ] {
        let physics = sampled_physics_for_spec(&spec, inc_bar, inc_issue, inc_scalar);
        let resources = default_resource_graph_for_device(&physics);
        let bounds = FormationBounds::new(&physics, &resources, 1);

        // (a) Compulsory launch overhead across launch_count in {1, 2, 4}.
        let mut prev_nom = 0.0_f64;
        for launch_count in [1u32, 2, 4] {
            let launch = PhysicalCandidateSpec {
                id: format!("launch_x{launch_count}"),
                block_threads: 128,
                subgroup_width: 32,
                estimated_grid: [170, 1, 1],
                smem_bytes: 0,
                regs_per_thread: 32,
                union_tax_extra_regs: 0,
                compute: ComputeDemand::vector_fp32(0.0),
                link_us: 0.0,
                global_bytes: 0,
                l2_bytes: 0,
                repeated_read_bytes: 0,
                instruction_demand: InstructionDemand::default(),
                workgroup_traffic: None,
                dynamic_barriers_per_cta: EventDemand::Exact(0),
                launch_count,
            };
            let loaded = make_loaded_resources(128, 32, 0, 4, 0, 0);
            let (fast, nom, slow) =
                observe_fast_nominal_slow(&physics, &resources, launch.clone(), Some(loaded));
            assert!(
                fast <= nom && nom <= slow,
                "launch_count={launch_count} violated Fast({fast}) <= Nom({nom}) <= Slow({slow})"
            );
            // Compulsory launch overhead cannot be understated below launch_count * lo_launch_us (1.5 us)
            // in Fast, or below launch_count * nom_launch_us (2.0 us) in Nominal.
            let min_launch_fast_us = f64::from(launch_count) * 1.5;
            let min_launch_nom_us = f64::from(launch_count) * 2.0;
            assert!(
                fast >= min_launch_fast_us - 1e-12,
                "Fast ({fast}) understated compulsory launch overhead ({min_launch_fast_us})"
            );
            assert!(
                nom >= min_launch_nom_us - 1e-12,
                "Nominal ({nom}) understated compulsory launch overhead ({min_launch_nom_us})"
            );
            if !inc_issue {
                assert!(
                    nom > prev_nom,
                    "differential nominal must strictly grow with launch_count ({nom} <= {prev_nom})"
                );
            } else {
                assert!(
                    nom >= prev_nom,
                    "inclusive nominal must be monotone in launch_count ({nom} < {prev_nom})"
                );
            }
            prev_nom = nom;

            let node = DagLaunchNode {
                id: launch.id.clone(),
                launch,
                residency: Some(loaded),
            };
            let floor = bounds.node(&node);
            let dag = DagPlanCandidate {
                id: "d".into(),
                nodes: vec![node],
                edges: vec![],
                exchanges: vec![],
            };
            let ceiling = bounds.ceiling(&dag).expect("loaded ceiling");
            assert!(floor.lower_us() >= min_launch_fast_us - 1e-9);
            assert!(floor.lower_us() <= fast + 1e-9);
            assert!(!floor.strictly_slower_than(&ceiling));
        }

        // (b) Compulsory GPU workgroup issue (GpuGroup) scaling with physical_ctas.
        for grid_ctas in [170u64, 1024, 4096] {
            let launch = PhysicalCandidateSpec {
                id: format!("issue_{grid_ctas}"),
                block_threads: 128,
                subgroup_width: 32,
                estimated_grid: [grid_ctas, 1, 1],
                smem_bytes: 0,
                regs_per_thread: 32,
                union_tax_extra_regs: 0,
                compute: ComputeDemand::vector_fp32(0.0),
                link_us: 0.0,
                global_bytes: 0,
                l2_bytes: 0,
                repeated_read_bytes: 0,
                instruction_demand: InstructionDemand::default(),
                workgroup_traffic: None,
                dynamic_barriers_per_cta: EventDemand::Exact(0),
                launch_count: 1,
            };
            let loaded = make_loaded_resources(128, 32, 0, 4, 0, 0);
            let (fast, nom, slow) =
                observe_fast_nominal_slow(&physics, &resources, launch.clone(), Some(loaded));
            assert!(fast <= nom && nom <= slow);

            // Fast GpuGroup rate is hi=0.08 groups/ns = 80 groups/us.
            let compulsory_group_fast_us = grid_ctas as f64 / (0.08 * 1000.0);
            assert!(
                fast >= compulsory_group_fast_us - 1e-9,
                "Fast ({fast}) understated GpuGroup issue ({compulsory_group_fast_us}) for {grid_ctas} CTAs"
            );
            let dag = DagPlanCandidate {
                id: "issue_dag".into(),
                nodes: vec![DagLaunchNode {
                    id: "n".into(),
                    launch: launch.clone(),
                    residency: Some(loaded),
                }],
                edges: vec![],
                exchanges: vec![],
            };
            let nom_eval =
                evaluate_dag_plan_critical_path_with_resources(&dag, &physics, &resources).unwrap();
            let expected_nom_group_us = grid_ctas as f64 / (0.04 * 1000.0);
            assert!(
                (nom_eval.service_load.group_issue_us - expected_nom_group_us).abs() < 1e-9,
                "group_issue_us mismatch: got {}, expected {expected_nom_group_us}",
                nom_eval.service_load.group_issue_us
            );
            let floor = bounds.node(&dag.nodes[0]);
            let ceiling = bounds.ceiling(&dag).unwrap();
            assert!(floor.lower_us() <= fast + 1e-9);
            assert!(floor.lower_us() >= compulsory_group_fast_us - 1e-9);
            assert!(!floor.strictly_slower_than(&ceiling));
        }

        // (c) Workgroup barriers (`EventDemand::Exact(k)`) + Subgroup barriers (`Exact(s)`)
        // across multi-wave occupancies.
        for (wg_k, sg_k, ctas_per_sm) in [(16u64, 0u64, 1u32), (0, 32, 2), (24, 16, 1), (8, 8, 4)]
        {
            let grid_ctas = 680u64; // 170 SMs * 4 -> waves = 4 / ctas_per_sm
            let expected_waves = grid_ctas.div_ceil(170 * u64::from(ctas_per_sm)) as f64;
            let mut inst = InstructionDemand::default();
            inst.subgroup_barriers = if sg_k > 0 {
                EventDemand::Exact(sg_k)
            } else {
                EventDemand::Inapplicable
            };
            let launch = PhysicalCandidateSpec {
                id: format!("bar_wg{wg_k}_sg{sg_k}_c{ctas_per_sm}"),
                block_threads: 128,
                subgroup_width: 32,
                estimated_grid: [grid_ctas, 1, 1],
                smem_bytes: 0,
                regs_per_thread: 32,
                union_tax_extra_regs: 0,
                compute: ComputeDemand::vector_fp32(1e6),
                link_us: 0.0,
                global_bytes: 65_536,
                l2_bytes: 0,
                repeated_read_bytes: 0,
                instruction_demand: inst,
                workgroup_traffic: None,
                dynamic_barriers_per_cta: EventDemand::Exact(wg_k),
                launch_count: 1,
            };
            let loaded = make_loaded_resources(
                128,
                32,
                0,
                ctas_per_sm,
                u32::from(wg_k > 0),
                u32::from(sg_k > 0),
            );
            let (fast, nom, slow) =
                observe_fast_nominal_slow(&physics, &resources, launch.clone(), Some(loaded));
            assert!(
                fast <= nom && nom <= slow,
                "barrier(wg={wg_k}, sg={sg_k}, ctas={ctas_per_sm}, inc_bar={inc_bar}) broke monotonicity: {fast} <= {nom} <= {slow}"
            );
            if !inc_bar {
                // Differential barriers MUST be serialized onto barrier_us in ALL response points.
                let min_bar_fast_us =
                    expected_waves * (wg_k as f64 * 0.020 + sg_k as f64 * 0.008);
                let min_bar_nom_us =
                    expected_waves * (wg_k as f64 * 0.035 + sg_k as f64 * 0.014);
                assert!(
                    fast >= min_bar_fast_us + 1.5 - 1e-9,
                    "Fast ({fast}) understated differential barrier waves ({min_bar_fast_us}) + launch (1.5)"
                );
                let dag = DagPlanCandidate {
                    id: "bar_dag".into(),
                    nodes: vec![DagLaunchNode {
                        id: "n".into(),
                        launch: launch.clone(),
                        residency: Some(loaded),
                    }],
                    edges: vec![],
                    exchanges: vec![],
                };
                let nom_eval =
                    evaluate_dag_plan_critical_path_with_resources(&dag, &physics, &resources)
                        .unwrap();
                assert!(
                    (nom_eval.node_costs()[0].barrier_us - min_bar_nom_us).abs() < 1e-9,
                    "expected nominal barrier_us {min_bar_nom_us}, got {}",
                    nom_eval.node_costs()[0].barrier_us
                );
            }
            let node = DagLaunchNode {
                id: "n".into(),
                launch,
                residency: Some(loaded),
            };
            let floor = bounds.node(&node);
            let ceiling = bounds
                .ceiling(&DagPlanCandidate {
                    id: "c".into(),
                    nodes: vec![node],
                    edges: vec![],
                    exchanges: vec![],
                })
                .unwrap();
            assert!(floor.lower_us() <= fast + 1e-9);
            assert!(!floor.strictly_slower_than(&ceiling));
        }

        // (d) Real provider-derived GPU FMA chains & waves (both serial and warp_tiled).
        let base_fma = real_provider_gpu_fma_launch(&spec);
        for warp_tiled in [false, true] {
            let mut launch = base_fma.clone();
            if warp_tiled {
                launch.instruction_demand.gpu_fma = launch.instruction_demand.gpu_fma.warp_tiled();
            }
            // Strip any conditional/unresolved workgroup/sector fields so the launch is fully priced.
            launch.smem_bytes = 0;
            launch.workgroup_traffic = None;
            launch.repeated_read_bytes = 0;
            launch.instruction_demand.possible_reuse_bytes = 0;
            launch.instruction_demand.global_load_sector_bytes = EventDemand::Inapplicable;
            launch.instruction_demand.subgroup_barriers = EventDemand::Inapplicable;
            launch.dynamic_barriers_per_cta = EventDemand::Exact(0);
            let loaded = make_loaded_resources(launch.block_threads, 32, 0, 4, 0, 0);
            let (fast, nom, slow) =
                observe_fast_nominal_slow(&physics, &resources, launch.clone(), Some(loaded));
            assert!(
                fast <= nom && nom <= slow,
                "GPU FMA (warp_tiled={warp_tiled}, inc_issue={inc_issue}) violated Fast({fast}) <= Nom({nom}) <= Slow({slow})"
            );
            let dag = DagPlanCandidate {
                id: "fma_dag".into(),
                nodes: vec![DagLaunchNode {
                    id: "fma".into(),
                    launch,
                    residency: Some(loaded),
                }],
                edges: vec![],
                exchanges: vec![],
            };
            let eval =
                evaluate_dag_plan_critical_path_with_resources(&dag, &physics, &resources).unwrap();
            assert!(
                eval.service_load.fma_wave_us > 0.0,
                "real provider GPU FMA must produce positive fma_wave_us"
            );
            let floor = bounds.node(&dag.nodes[0]);
            let ceiling = bounds.ceiling(&dag).unwrap();
            assert!(floor.lower_us() <= fast + 1e-9);
            assert!(!floor.strictly_slower_than(&ceiling));
        }

        // (e) GPU scalar issue demands (multiple simultaneous scalar ops + vector compute).
        let mut arithmetic = ArithmeticDemand::default();
        arithmetic.set(CpuScalarOp::StrictDivF32, EventDemand::Exact(80_000));
        arithmetic.set(CpuScalarOp::StrictExpF32, EventDemand::Exact(40_000));
        let launch = PhysicalCandidateSpec {
            id: "gpu_scalar_mix".into(),
            block_threads: 128,
            subgroup_width: 32,
            estimated_grid: [170, 1, 1],
            smem_bytes: 0,
            regs_per_thread: 32,
            union_tax_extra_regs: 0,
            compute: ComputeDemand::vector_fp32(100_000_000.0),
            link_us: 0.0,
            global_bytes: 65_536,
            l2_bytes: 0,
            repeated_read_bytes: 0,
            instruction_demand: InstructionDemand {
                arithmetic,
                ..Default::default()
            },
            workgroup_traffic: None,
            dynamic_barriers_per_cta: EventDemand::Exact(0),
            launch_count: 1,
        };
        let loaded = make_loaded_resources(128, 32, 0, 4, 0, 0);
        let (fast, nom, slow) =
            observe_fast_nominal_slow(&physics, &resources, launch.clone(), Some(loaded));
        assert!(
            fast <= nom && nom <= slow,
            "GPU scalar mix (inc_scalar={inc_scalar}) violated Fast({fast}) <= Nom({nom}) <= Slow({slow})"
        );
        // Peak scalar chain at Fast (hi=8.0 op/ns = 8000 op/us): 80_000 / 8000 = 10.0 us!
        assert!(
            fast >= 10.0 - 1e-9,
            "Fast ({fast}) understated peak GPU scalar chain (10.0 us)"
        );
        let node = DagLaunchNode {
            id: "scalar".into(),
            launch,
            residency: Some(loaded),
        };
        let floor = bounds.node(&node);
        let ceiling = bounds
            .ceiling(&DagPlanCandidate {
                id: "s".into(),
                nodes: vec![node],
                edges: vec![],
                exchanges: vec![],
            })
            .unwrap();
        assert!(floor.lower_us() >= 10.0 - 1e-9);
        assert!(floor.lower_us() <= fast + 1e-9);
        assert!(!floor.strictly_slower_than(&ceiling));
    }

    // (f) CPU packetized scalar issue monotonicity (Fast <= Nominal <= Slow).
    let cpu_spec = common::cpu_device_spec();
    let cpu_physics = sampled_physics_for_spec(&cpu_spec, false, false, false);
    let cpu_resources = default_resource_graph_for_device(&cpu_physics);
    let mut cpu_arith = ArithmeticDemand::default();
    cpu_arith.set(CpuScalarOp::StrictDivF32, EventDemand::Exact(2_000));
    cpu_arith.set(CpuScalarOp::StrictSqrtF32, EventDemand::Exact(1_000));
    let cpu_arith = cpu_arith.packetize(1, 16, 4, 0);
    let cpu_launch = PhysicalCandidateSpec {
        id: "cpu_scalar".into(),
        block_threads: 1,
        subgroup_width: 1,
        estimated_grid: [16, 1, 1],
        smem_bytes: 0,
        regs_per_thread: 16,
        union_tax_extra_regs: 0,
        compute: ComputeDemand::vector_fp32(10_000_000.0),
        link_us: 0.0,
        global_bytes: 4096,
        l2_bytes: 0,
        repeated_read_bytes: 0,
        instruction_demand: InstructionDemand {
            arithmetic: cpu_arith,
            ..Default::default()
        },
        workgroup_traffic: None,
        dynamic_barriers_per_cta: EventDemand::Exact(0),
        launch_count: 1,
    };
    let (c_fast, c_nom, c_slow) =
        observe_fast_nominal_slow(&cpu_physics, &cpu_resources, cpu_launch, None);
    assert!(
        c_fast <= c_nom && c_nom <= c_slow && c_fast > 0.0,
        "CPU scalar violated Fast({c_fast}) <= Nom({c_nom}) <= Slow({c_slow})"
    );
}

// ---------------------------------------------------------------------------
// Test 2: Unresolved / Conditional / Opaque Barriers Fail Closed
// ---------------------------------------------------------------------------

#[test]
fn f5_unresolved_conditional_and_mismatched_barriers_fail_closed_never_zeroed() {
    let spec = common::sm120_device_spec();
    let physics = sampled_physics_for_spec(&spec, false, false, false);
    let resources = default_resource_graph_for_device(&physics);
    let bounds = FormationBounds::new(&physics, &resources, 1);

    // Part A: Direct ResourceServiceDemand & DAG & partition decision for every non-exact EventDemand.
    for bad_demand in [
        EventDemand::Unresolved,
        EventDemand::Conditional(0),
        EventDemand::Conditional(8),
        EventDemand::IfDeviceLocal(4),
    ] {
        let is_positive_conditional = matches!(bad_demand, EventDemand::Conditional(c) if c > 0);
        // 1. Workgroup barrier demand -> MissingServiceRates::BARRIER_COUNT.
        let wg_rsd = ResourceServiceDemand {
            barrier_count: bad_demand,
            launch_count: 1,
            ..ResourceServiceDemand::default()
        };
        assert!(
            evaluate_resource_services(&wg_rsd, &physics).is_err(),
            "evaluate_resource_services must fail closed for workgroup {bad_demand:?}"
        );
        let (_, wg_load) = project_resource_services(&wg_rsd, &physics).unwrap();
        assert!(
            wg_load.missing.contains(MissingServiceRates::BARRIER_COUNT),
            "project_resource_services must flag BARRIER_COUNT for {bad_demand:?}, got {:?}",
            wg_load.missing
        );

        let wg_launch = PhysicalCandidateSpec {
            id: format!("wg_{bad_demand:?}"),
            block_threads: 128,
            subgroup_width: 32,
            estimated_grid: [170, 1, 1],
            smem_bytes: 0,
            regs_per_thread: 32,
            union_tax_extra_regs: 0,
            compute: ComputeDemand::vector_fp32(1e6),
            link_us: 0.0,
            global_bytes: 4096,
            l2_bytes: 0,
            repeated_read_bytes: 0,
            instruction_demand: InstructionDemand::default(),
            workgroup_traffic: None,
            dynamic_barriers_per_cta: bad_demand,
            launch_count: 1,
        };
        let loaded_wg = make_loaded_resources(128, 32, 0, 4, 1, 0);
        let dag = DagPlanCandidate {
            id: "bad_wg_dag".into(),
            nodes: vec![DagLaunchNode {
                id: "n".into(),
                launch: wg_launch.clone(),
                residency: Some(loaded_wg),
            }],
            edges: vec![],
            exchanges: vec![],
        };
        let eval =
            evaluate_dag_plan_critical_path_with_resources(&dag, &physics, &resources).unwrap();
        assert!(eval
            .service_load
            .missing
            .contains(MissingServiceRates::BARRIER_COUNT));
        assert!(eval.predicted_us().is_err());
        assert!(
            bounds.ceiling(&dag).is_err(),
            "FormationBounds::ceiling must reject unresolved workgroup barrier {bad_demand:?}"
        );

        let nodes = [make_step_node(0, "op", None, None)];
        let alt = make_region_alternative_from_launches(
            vec![(wg_launch.clone(), Some(loaded_wg))],
            vec![],
        );
        let (search, _) = search_optimal_partition_plan_with_resources(
            &nodes,
            &physics,
            &resources,
            &GlobalSearchConfig::default(),
            |_| Ok(RegionProposals::from(vec![(alt.clone(), ())])),
        )
        .unwrap();
        if is_positive_conditional {
            assert!(
                search.decision.authorize(&search.winning_dag.id).is_ok(),
                "sole positive Conditional workgroup barrier {bad_demand:?} should form a sound [0, c] envelope"
            );
            let mut rival_wg = wg_launch.clone();
            rival_wg.id = "wg_rival_mid".into();
            rival_wg.dynamic_barriers_per_cta = EventDemand::Exact(4);
            let alt_rival = make_region_alternative_from_launches(
                vec![(rival_wg, Some(loaded_wg))],
                vec![],
            );
            let (overlap_search, _) = search_optimal_partition_plan_with_resources(
                &nodes,
                &physics,
                &resources,
                &GlobalSearchConfig::default(),
                |_| Ok(RegionProposals::from(vec![(alt.clone(), ()), (alt_rival.clone(), ())])),
            )
            .unwrap();
            assert!(
                overlap_search
                    .decision
                    .authorize(&overlap_search.winning_dag.id)
                    .is_err(),
                "Conditional(8) must not silently beat interior rival Exact(4)"
            );
            let mut opaque_wg = loaded_wg;
            opaque_wg.emission = BarrierEmission::Opaque;
            let alt_opaque = make_region_alternative_from_launches(
                vec![(wg_launch.clone(), Some(opaque_wg))],
                vec![],
            );
            let (opaque_search, _) = search_optimal_partition_plan_with_resources(
                &nodes,
                &physics,
                &resources,
                &GlobalSearchConfig::default(),
                |_| Ok(RegionProposals::from(vec![(alt_opaque.clone(), ())])),
            )
            .unwrap();
            assert!(
                opaque_search
                    .decision
                    .authorize(&opaque_search.winning_dag.id)
                    .is_err(),
                "Conditional(8) with Opaque barrier emission must still fail closed"
            );
        } else {
            assert!(search.decision.authorize(&search.winning_dag.id).is_err());
            match search.decision.outcome() {
                DecisionOutcome::NeedsEvidence(gaps) => {
                    assert!(
                        gaps.iter().any(|g| matches!(
                            g,
                            PlanObligation::Unpriced { missing, .. }
                                if missing.contains(MissingServiceRates::BARRIER_COUNT)
                        )),
                        "expected Unpriced(BARRIER_COUNT) obligation for {bad_demand:?}, got {gaps:?}"
                    );
                }
                other => panic!("expected NeedsEvidence for {bad_demand:?}, got {other:?}"),
            }
        }

        // 2. Subgroup barrier demand -> MissingServiceRates::SUBGROUP_BARRIER_COUNT.
        let sg_rsd = ResourceServiceDemand {
            subgroup_barriers: bad_demand,
            launch_count: 1,
            ..ResourceServiceDemand::default()
        };
        assert!(
            evaluate_resource_services(&sg_rsd, &physics).is_err(),
            "evaluate_resource_services must fail closed for subgroup {bad_demand:?}"
        );
        let (_, sg_load) = project_resource_services(&sg_rsd, &physics).unwrap();
        assert!(
            sg_load
                .missing
                .contains(MissingServiceRates::SUBGROUP_BARRIER_COUNT),
            "project_resource_services must flag SUBGROUP_BARRIER_COUNT for {bad_demand:?}, got {:?}",
            sg_load.missing
        );

        let sg_launch = PhysicalCandidateSpec {
            id: format!("sg_{bad_demand:?}"),
            block_threads: 128,
            subgroup_width: 32,
            estimated_grid: [170, 1, 1],
            smem_bytes: 0,
            regs_per_thread: 32,
            union_tax_extra_regs: 0,
            compute: ComputeDemand::vector_fp32(1e6),
            link_us: 0.0,
            global_bytes: 4096,
            l2_bytes: 0,
            repeated_read_bytes: 0,
            instruction_demand: InstructionDemand {
                subgroup_barriers: bad_demand,
                ..Default::default()
            },
            workgroup_traffic: None,
            dynamic_barriers_per_cta: EventDemand::Exact(0),
            launch_count: 1,
        };
        let loaded_sg = make_loaded_resources(128, 32, 0, 4, 0, 1);
        let sg_dag = DagPlanCandidate {
            id: "bad_sg_dag".into(),
            nodes: vec![DagLaunchNode {
                id: "n".into(),
                launch: sg_launch.clone(),
                residency: Some(loaded_sg),
            }],
            edges: vec![],
            exchanges: vec![],
        };
        let sg_eval =
            evaluate_dag_plan_critical_path_with_resources(&sg_dag, &physics, &resources).unwrap();
        assert!(sg_eval
            .service_load
            .missing
            .contains(MissingServiceRates::SUBGROUP_BARRIER_COUNT));
        assert!(sg_eval.predicted_us().is_err());
        assert!(bounds.ceiling(&sg_dag).is_err());

        let alt_sg = make_region_alternative_from_launches(
            vec![(sg_launch.clone(), Some(loaded_sg))],
            vec![],
        );
        let (sg_search, _) = search_optimal_partition_plan_with_resources(
            &nodes,
            &physics,
            &resources,
            &GlobalSearchConfig::default(),
            |_| Ok(RegionProposals::from(vec![(alt_sg.clone(), ())])),
        )
        .unwrap();
        if is_positive_conditional {
            assert!(
                sg_search
                    .decision
                    .authorize(&sg_search.winning_dag.id)
                    .is_ok(),
                "sole positive Conditional subgroup barrier {bad_demand:?} should form a sound [0, c] envelope"
            );
            let mut rival_sg = sg_launch.clone();
            rival_sg.id = "sg_rival_mid".into();
            rival_sg.instruction_demand.subgroup_barriers = EventDemand::Exact(4);
            let alt_rival_sg = make_region_alternative_from_launches(
                vec![(rival_sg, Some(loaded_sg))],
                vec![],
            );
            let (overlap_sg, _) = search_optimal_partition_plan_with_resources(
                &nodes,
                &physics,
                &resources,
                &GlobalSearchConfig::default(),
                |_| Ok(RegionProposals::from(vec![(alt_sg.clone(), ()), (alt_rival_sg.clone(), ())])),
            )
            .unwrap();
            assert!(
                overlap_sg
                    .decision
                    .authorize(&overlap_sg.winning_dag.id)
                    .is_err(),
                "subgroup Conditional(8) must not silently beat interior rival Exact(4)"
            );
            let mut opaque_sg = loaded_sg;
            opaque_sg.emission = BarrierEmission::Opaque;
            let alt_opaque_sg = make_region_alternative_from_launches(
                vec![(sg_launch.clone(), Some(opaque_sg))],
                vec![],
            );
            let (opaque_sg_search, _) = search_optimal_partition_plan_with_resources(
                &nodes,
                &physics,
                &resources,
                &GlobalSearchConfig::default(),
                |_| Ok(RegionProposals::from(vec![(alt_opaque_sg.clone(), ())])),
            )
            .unwrap();
            assert!(
                opaque_sg_search
                    .decision
                    .authorize(&opaque_sg_search.winning_dag.id)
                    .is_err(),
                "subgroup Conditional(8) with Opaque barrier emission must still fail closed"
            );
        } else {
            assert!(sg_search
                .decision
                .authorize(&sg_search.winning_dag.id)
                .is_err());
            match sg_search.decision.outcome() {
                DecisionOutcome::NeedsEvidence(gaps) => {
                    assert!(
                        gaps.iter().any(|g| matches!(
                            g,
                            PlanObligation::Unpriced { missing, .. }
                                if missing.contains(MissingServiceRates::SUBGROUP_BARRIER_COUNT)
                        )),
                        "expected Unpriced(SUBGROUP_BARRIER_COUNT) for {bad_demand:?}, got {gaps:?}"
                    );
                }
                other => panic!("expected NeedsEvidence for subgroup {bad_demand:?}, got {other:?}"),
            }
        }
    }

    // Part B: Static emission mismatches MUST fail closed even when pre-load claimed Exact(0):
    //   - BarrierEmission::Opaque
    //   - BarrierSites { async_wait: 1 } (PTX mbarrier polling wait)
    //   - BarrierSites { workgroup: 1 } paired with dynamic_barriers_per_cta = Exact(0)
    //   - BarrierSites { subgroup: 1 } paired with subgroup_barriers = Exact(0)
    let base_zero_launch = PhysicalCandidateSpec {
        id: "claimed_zero".into(),
        block_threads: 128,
        subgroup_width: 32,
        estimated_grid: [170, 1, 1],
        smem_bytes: 0,
        regs_per_thread: 32,
        union_tax_extra_regs: 0,
        compute: ComputeDemand::vector_fp32(1e6),
        link_us: 0.0,
        global_bytes: 4096,
        l2_bytes: 0,
        repeated_read_bytes: 0,
        instruction_demand: InstructionDemand {
            subgroup_barriers: EventDemand::Exact(0),
            ..Default::default()
        },
        workgroup_traffic: None,
        dynamic_barriers_per_cta: EventDemand::Exact(0),
        launch_count: 1,
    };
    let mut both_barrier_missing = MissingServiceRates::BARRIER_COUNT;
    both_barrier_missing |= MissingServiceRates::SUBGROUP_BARRIER_COUNT;
    let mismatch_cases = [
        (
            "opaque_emission",
            BarrierEmission::Opaque,
            both_barrier_missing,
        ),
        (
            "async_mbarrier_wait",
            BarrierEmission::Generated(BarrierSites {
                workgroup: 0,
                subgroup: 0,
                async_wait: 1,
            }),
            MissingServiceRates::BARRIER_COUNT,
        ),
        (
            "unaccounted_workgroup_site",
            BarrierEmission::Generated(BarrierSites {
                workgroup: 1,
                subgroup: 0,
                async_wait: 0,
            }),
            MissingServiceRates::BARRIER_COUNT,
        ),
        (
            "unaccounted_subgroup_site",
            BarrierEmission::Generated(BarrierSites {
                workgroup: 0,
                subgroup: 1,
                async_wait: 0,
            }),
            MissingServiceRates::SUBGROUP_BARRIER_COUNT,
        ),
    ];
    for (label, emission, expected_missing) in mismatch_cases {
        let residency = FormedKernelResources {
            emission,
            block_threads: 128,
            registers_per_thread: 32,
            local_bytes_per_thread: 0,
            static_shared_bytes: 0,
            dynamic_shared_bytes: 0,
            max_blocks_per_sm: NonZeroU32::new(4).unwrap(),
        };
        let dag = DagPlanCandidate {
            id: label.into(),
            nodes: vec![DagLaunchNode {
                id: "n".into(),
                launch: base_zero_launch.clone(),
                residency: Some(residency),
            }],
            edges: vec![],
            exchanges: vec![],
        };
        let eval =
            evaluate_dag_plan_critical_path_with_resources(&dag, &physics, &resources).unwrap();
        assert!(
            eval.service_load.missing.contains(expected_missing),
            "case '{label}': expected missing {expected_missing:?}, got {:?}",
            eval.service_load.missing
        );
        assert!(eval.predicted_us().is_err());
        assert!(bounds.ceiling(&dag).is_err());
    }

    // Positive control: zero static sites + Exact(0) prices cleanly and authorizes!
    let clean_res = make_loaded_resources(128, 32, 0, 4, 0, 0);
    let clean_dag = DagPlanCandidate {
        id: "clean_zero".into(),
        nodes: vec![DagLaunchNode {
            id: "n".into(),
            launch: base_zero_launch,
            residency: Some(clean_res),
        }],
        edges: vec![],
        exchanges: vec![],
    };
    let clean_eval =
        evaluate_dag_plan_critical_path_with_resources(&clean_dag, &physics, &resources).unwrap();
    assert!(clean_eval.service_load.missing.is_empty());
    assert!(clean_eval.predicted_us().is_ok());
    assert!(bounds.ceiling(&clean_dag).is_ok());
}

// ---------------------------------------------------------------------------
// Test 3: Multi-Launch DAGs Never Drop Launch Overhead or Barrier Waves
// ---------------------------------------------------------------------------

#[test]
fn f5_multi_launch_dags_preserve_per_launch_overhead_and_barrier_waves() {
    let spec = common::sm120_device_spec();
    let physics = sampled_physics_for_spec(&spec, false, false, false);
    let resources = default_resource_graph_for_device(&physics);
    let bounds = FormationBounds::new(&physics, &resources, 1);

    let make_node = |id: &str, grid: u64, wg_barriers: u64, sg_barriers: u64, ctas: u32, dram: u64| {
        let launch = PhysicalCandidateSpec {
            id: id.into(),
            block_threads: 128,
            subgroup_width: 32,
            estimated_grid: [grid, 1, 1],
            smem_bytes: 0,
            regs_per_thread: 32,
            union_tax_extra_regs: 0,
            compute: ComputeDemand::vector_fp32(1e6),
            link_us: 0.0,
            global_bytes: dram,
            l2_bytes: 0,
            repeated_read_bytes: 0,
            instruction_demand: InstructionDemand {
                subgroup_barriers: if sg_barriers > 0 {
                    EventDemand::Exact(sg_barriers)
                } else {
                    EventDemand::Inapplicable
                },
                ..Default::default()
            },
            workgroup_traffic: None,
            dynamic_barriers_per_cta: EventDemand::Exact(wg_barriers),
            launch_count: 1,
        };
        let loaded = make_loaded_resources(
            128,
            32,
            0,
            ctas,
            u32::from(wg_barriers > 0),
            u32::from(sg_barriers > 0),
        );
        DagLaunchNode {
            id: id.into(),
            launch,
            residency: Some(loaded),
        }
    };

    // 3 saturated launches on 170 SMs:
    // L0: 680 CTAs, 1 CTA/SM -> 4 waves, 20 wg + 10 sg barriers
    // L1: 680 CTAs, 2 CTA/SM -> 2 waves, 30 wg + 0 sg barriers
    // L2: 340 CTAs, 1 CTA/SM -> 2 waves, 15 wg + 20 sg barriers
    let l0 = make_node("L0", 680, 20, 10, 1, 500_000);
    let l1 = make_node("L1", 680, 30, 0, 2, 750_000);
    let l2 = make_node("L2", 340, 15, 20, 1, 600_000);
    let l3 = make_node("L3", 340, 10, 5, 1, 400_000);

    // Expected per-launch nominal barrier_us (wg=35ns, sg=14ns):
    let b0 = 4.0 * (20.0 * 0.035 + 10.0 * 0.014); // 3.36 us
    let b1 = 2.0 * (30.0 * 0.035); // 2.10 us
    let b2 = 2.0 * (15.0 * 0.035 + 20.0 * 0.014); // 1.61 us
    let b3 = 2.0 * (10.0 * 0.035 + 5.0 * 0.014); // 0.84 us

    // (A) Serial chain L0 -> L1 -> L2: MUST sum all 3 launch overheads and all 3 barrier waves!
    let serial_dag = DagPlanCandidate {
        id: "serial_3".into(),
        nodes: vec![l0.clone(), l1.clone(), l2.clone()],
        edges: vec![
            DagMaterializationEdge::ordering(0, 1),
            DagMaterializationEdge::ordering(1, 2),
        ],
        exchanges: vec![],
    };
    let serial_cost =
        evaluate_dag_plan_critical_path_with_resources(&serial_dag, &physics, &resources).unwrap();
    assert!(serial_cost.service_load.missing.is_empty());
    let sum_node_barriers: f64 = serial_cost.node_costs().iter().map(|c| c.barrier_us).sum();
    let sum_node_launches: f64 = serial_cost.node_costs().iter().map(|c| c.launch_us).sum();
    assert!((sum_node_barriers - (b0 + b1 + b2)).abs() < 1e-9);
    assert!((sum_node_launches - 6.0).abs() < 1e-9); // 3 * 2.0 us nominal launch
    assert!(
        serial_cost.critical_path_us >= sum_node_launches + sum_node_barriers - 1e-9,
        "serial DAG dropped launch or barrier waves: cp={}, launches={sum_node_launches}, barriers={sum_node_barriers}",
        serial_cost.critical_path_us
    );
    let serial_floor = bounds
        .node(&l0)
        .combine(bounds.node(&l1))
        .combine(bounds.node(&l2));
    let serial_ceiling = bounds.ceiling(&serial_dag).unwrap();
    assert!(
        serial_floor.lower_us() <= serial_cost.effective_wall_us + 1e-9,
        "serial floor {} exceeded nominal wall {}",
        serial_floor.lower_us(),
        serial_cost.effective_wall_us
    );
    assert!(!serial_floor.strictly_slower_than(&serial_ceiling));

    // Combined floor on saturated launches MUST accumulate occupied_sm_us (including barrier waves!),
    // strictly exceeding any single launch's floor!
    let max_single = bounds
        .node(&l0)
        .lower_us()
        .max(bounds.node(&l1).lower_us())
        .max(bounds.node(&l2).lower_us());
    // Sum of fast occupied_sm_us across L0+L1+L2 exceeds max single launch span!
    assert!(
        serial_floor.lower_us() > max_single,
        "combined 3-launch floor ({}) must exceed max single launch ({max_single}) via accumulated occupied_sm_us/barrier waves",
        serial_floor.lower_us()
    );

    // (B) Parallel 3-launch DAG (no edges): combined floor still <= actual parallel DAG wall!
    let parallel_dag = DagPlanCandidate {
        id: "parallel_3".into(),
        nodes: vec![l0.clone(), l1.clone(), l2.clone()],
        edges: vec![],
        exchanges: vec![],
    };
    let par_cost =
        evaluate_dag_plan_critical_path_with_resources(&parallel_dag, &physics, &resources)
            .unwrap();
    let par_ceiling = bounds.ceiling(&parallel_dag).unwrap();
    assert!(serial_floor.lower_us() <= par_cost.effective_wall_us + 1e-9);
    assert!(!serial_floor.strictly_slower_than(&par_ceiling));

    // (C) Diamond DAG L0 -> {L1, L2} -> L3: critical path pays L0 + max(L1, L2) + L3 launches & barriers,
    // and aggregate service accumulates all 4 launches' occupied_sm_us (incl. b0+b1+b2+b3)!
    let diamond_dag = DagPlanCandidate {
        id: "diamond_4".into(),
        nodes: vec![l0.clone(), l1.clone(), l2.clone(), l3.clone()],
        edges: vec![
            DagMaterializationEdge::ordering(0, 1),
            DagMaterializationEdge::ordering(0, 2),
            DagMaterializationEdge::ordering(1, 3),
            DagMaterializationEdge::ordering(2, 3),
        ],
        exchanges: vec![],
    };
    let dia_cost =
        evaluate_dag_plan_critical_path_with_resources(&diamond_dag, &physics, &resources).unwrap();
    let dia_ceiling = bounds.ceiling(&diamond_dag).unwrap();
    let dia_floor = bounds
        .node(&l0)
        .combine(bounds.node(&l1))
        .combine(bounds.node(&l2))
        .combine(bounds.node(&l3));
    assert!(dia_floor.lower_us() <= dia_cost.effective_wall_us + 1e-9);
    assert!(!dia_floor.strictly_slower_than(&dia_ceiling));
    let expected_cp_min_barriers = b0 + b1.max(b2) + b3;
    assert!(
        dia_cost.critical_path_us >= 6.0 + expected_cp_min_barriers - 1e-9,
        "diamond critical path dropped launch or barrier waves"
    );

    // (D) Multi-launch `RegionAlternative::into_price()` -> `FormationBounds::region` + `share`.
    let region_alt = make_region_alternative_from_launches(
        vec![
            (l0.launch.clone(), l0.residency),
            (l1.launch.clone(), l1.residency),
        ],
        vec![DagMaterializationEdge::ordering(0, 1)],
    );
    let region_price = region_alt.into_price();
    let region_floor = bounds.region(&region_price);
    let two_launch_dag = DagPlanCandidate {
        id: "two_launch".into(),
        nodes: vec![l0.clone(), l1.clone()],
        edges: vec![DagMaterializationEdge::ordering(0, 1)],
        exchanges: vec![],
    };
    let two_cost =
        evaluate_dag_plan_critical_path_with_resources(&two_launch_dag, &physics, &resources)
            .unwrap();
    let two_ceiling = bounds.ceiling(&two_launch_dag).unwrap();
    assert!(region_floor.lower_us() > 0.0);
    assert!(region_floor.lower_us() <= two_cost.effective_wall_us + 1e-9);
    assert!(!region_floor.strictly_slower_than(&two_ceiling));
    // Share(2) + combine(share(2)) must also never falsely exclude the ceiling.
    let half = region_floor.share(2);
    let reconstructed = half.combine(half);
    assert!(!reconstructed.strictly_slower_than(&two_ceiling));
}

// ---------------------------------------------------------------------------
// Test 4: Adversarial Differential Sweep Across 4 Architectures (0 False Exclusions)
// ---------------------------------------------------------------------------

#[test]
fn f5_adversarial_differential_sweep_zero_false_exclusions_across_four_architectures() {
    // Part A: Reported-residency GPUs (SM120, Apple9 Reported, Vulkan RDNA3 Reported Wave32).
    let reported_targets: Vec<(&str, DeviceSpec)> = vec![
        ("cuda_sm120", common::sm120_device_spec()),
        ("metal_apple9_reported", common::apple9_device_spec()),
        ("vulkan_rdna3_reported_w32", rdna3_reported_wave32_spec()),
    ];

    let mut total_checked = 0usize;
    let mut total_dominated_pruned = 0usize;

    for (target_name, spec) in &reported_targets {
        let reported = spec.limits().residency.reported().expect("reported limits");
        for inclusive_barriers in [false, true] {
            let physics = sampled_physics_for_spec(spec, inclusive_barriers, false, false);
            let resources = default_resource_graph_for_device(&physics);
            let bounds = FormationBounds::new(&physics, &resources, 1);

            for &grid_ctas in &[1u64, 19, 170, 512] {
                for &block_threads in &[64u32, 128, 256] {
                    let warps_per_cta = block_threads / 32;
                    let max_legal_ctas = reported
                        .max_ctas_per_sm
                        .min(reported.max_warps_per_sm / warps_per_cta);
                    assert!(max_legal_ctas >= 1);

                    for &(wg_k, sg_k) in &[(0u64, 0u64), (1, 0), (16, 4)] {
                        for &launch_count in &[1u32, 3] {
                            for &preload_regs in &[16u32, 128, reported.max_regs_per_thread + 32] {
                                for &preload_sectors in &[
                                    EventDemand::Inapplicable,
                                    EventDemand::Unresolved,
                                    EventDemand::Exact(524_288),
                                ] {
                                    let pending_launch = PhysicalCandidateSpec {
                                        id: format!("{target_name}_pending"),
                                        block_threads,
                                        subgroup_width: 32,
                                        estimated_grid: [grid_ctas, 1, 1],
                                        smem_bytes: 0,
                                        regs_per_thread: preload_regs,
                                        union_tax_extra_regs: 0,
                                        compute: ComputeDemand::vector_fp32(4_000_000.0),
                                        link_us: 0.0,
                                        global_bytes: 1_000_000,
                                        l2_bytes: 0,
                                        repeated_read_bytes: 0,
                                        instruction_demand: InstructionDemand {
                                            global_load_sector_bytes: preload_sectors,
                                            subgroup_barriers: if sg_k > 0 {
                                                EventDemand::Exact(sg_k)
                                            } else {
                                                EventDemand::Inapplicable
                                            },
                                            ..Default::default()
                                        },
                                        workgroup_traffic: None,
                                        dynamic_barriers_per_cta: EventDemand::Exact(wg_k),
                                        launch_count,
                                    };
                                    let pending_node = DagLaunchNode {
                                        id: "pending".into(),
                                        launch: pending_launch.clone(),
                                        residency: None,
                                    };
                                    let unformed_floor = bounds.node(&pending_node);
                                    assert!(
                                        unformed_floor.lower_us() > 0.0,
                                        "{target_name}: unformed floor must stay > 0 (got {})",
                                        unformed_floor.lower_us()
                                    );

                                    // Realize every legal loaded CTA residency and barrier emission!
                                    let ctas_samples = if max_legal_ctas > 2 {
                                        vec![1, 2, max_legal_ctas]
                                    } else {
                                        vec![1, max_legal_ctas]
                                    };
                                    for ctas in ctas_samples {
                                        let mut realized = pending_launch.clone();
                                        // Resolve unresolved sectors to concrete realized sectors.
                                        if matches!(preload_sectors, EventDemand::Unresolved) {
                                            realized.instruction_demand.global_load_sector_bytes =
                                                EventDemand::Exact(2_000_000);
                                        }
                                        let loaded_regs =
                                            32u32.min(reported.max_regs_per_thread);
                                        realized.regs_per_thread = loaded_regs;
                                        let loaded = make_loaded_resources(
                                            block_threads,
                                            loaded_regs,
                                            0,
                                            ctas,
                                            u32::from(wg_k > 0),
                                            u32::from(sg_k > 0),
                                        );
                                        let loaded_node = DagLaunchNode {
                                            id: "loaded".into(),
                                            launch: realized,
                                            residency: Some(loaded),
                                        };
                                        let dag = DagPlanCandidate {
                                            id: "realized_dag".into(),
                                            nodes: vec![loaded_node.clone()],
                                            edges: vec![],
                                            exchanges: vec![],
                                        };
                                        let actual_nom =
                                            evaluate_dag_plan_critical_path_with_resources(
                                                &dag, &physics, &resources,
                                            )
                                            .expect("legal loaded DAG must evaluate");
                                        let actual_nom_us = actual_nom
                                            .predicted_us()
                                            .expect("legal loaded DAG must be fully priced");
                                        let ceiling = bounds
                                            .ceiling(&dag)
                                            .expect("legal loaded DAG must yield ceiling");
                                        let loaded_floor = bounds.node(&loaded_node);

                                        // ZERO FALSE EXCLUSIONS:
                                        assert!(
                                            unformed_floor.lower_us() <= actual_nom_us + 1e-9,
                                            "{target_name}: unformed floor {} > actual nominal {} (grid={grid_ctas}, thr={block_threads}, ctas={ctas}, wg={wg_k}, sg={sg_k}, inc_bar={inclusive_barriers})",
                                            unformed_floor.lower_us(),
                                            actual_nom_us
                                        );
                                        assert!(
                                            !unformed_floor.strictly_slower_than(&ceiling),
                                            "{target_name}: FALSE EXCLUSION by unformed floor! floor={} > ceiling",
                                            unformed_floor.lower_us()
                                        );
                                        assert!(
                                            loaded_floor.lower_us() <= actual_nom_us + 1e-9,
                                            "{target_name}: loaded floor {} > actual nominal {}",
                                            loaded_floor.lower_us(),
                                            actual_nom_us
                                        );
                                        assert!(
                                            !loaded_floor.strictly_slower_than(&ceiling),
                                            "{target_name}: FALSE EXCLUSION by loaded floor!"
                                        );
                                        total_checked += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Negative control: strictly slower heavy rival IS excluded by FormationBounds!
            let fast_launch = PhysicalCandidateSpec {
                id: "fast_witness".into(),
                block_threads: 128,
                subgroup_width: 32,
                estimated_grid: [170, 1, 1],
                smem_bytes: 0,
                regs_per_thread: 32,
                union_tax_extra_regs: 0,
                compute: ComputeDemand::vector_fp32(1e6),
                link_us: 0.0,
                global_bytes: 1_000_000,
                l2_bytes: 0,
                repeated_read_bytes: 0,
                instruction_demand: InstructionDemand::default(),
                workgroup_traffic: None,
                dynamic_barriers_per_cta: EventDemand::Exact(0),
                launch_count: 1,
            };
            let fast_loaded = make_loaded_resources(128, 32, 0, 4, 0, 0);
            let fast_ceiling = bounds
                .ceiling(&DagPlanCandidate {
                    id: "fast_witness".into(),
                    nodes: vec![DagLaunchNode {
                        id: "w".into(),
                        launch: fast_launch.clone(),
                        residency: Some(fast_loaded),
                    }],
                    edges: vec![],
                    exchanges: vec![],
                })
                .unwrap();
            let mut dominated_rival = fast_launch;
            dominated_rival.id = "dominated_heavy".into();
            dominated_rival.global_bytes = 50_000_000; // 40+ us even at Fast DRAM rate!
            let dominated_floor = bounds.node(&DagLaunchNode {
                id: "dom".into(),
                launch: dominated_rival,
                residency: None,
            });
            assert!(
                dominated_floor.strictly_slower_than(&fast_ceiling),
                "{target_name}: strictly slower heavy rival must be excluded by FormationBounds"
            );
            total_dominated_pruned += 1;
        }
    }

    assert!(
        total_checked >= 1000,
        "expected dense adversarial sweep (>= 1000 legal cases), got {total_checked}"
    );
    assert_eq!(total_dominated_pruned, 6);

    // Part B: CompilerManaged / CPU targets (Apple9 Metal production, Vulkan RDNA3
    // RequestableSet {32, 64}, CPU 16-core):
    // Verify FormationBounds::node returns 0.0 (never falsely excludes without reported
    // residency) AND production search preserves Fast <= Nominal <= Slow across every
    // legal barrier/issue/launch configuration!
    let managed_targets: Vec<(&str, DeviceSpec, u32, u32, bool)> = vec![
        ("metal_apple9_managed", apple9_compiler_managed_spec(), 128, 32, true),
        ("vulkan_rdna3_w32_managed", rdna3_compiler_managed_spec(), 128, 32, true),
        ("vulkan_rdna3_w64_managed", rdna3_compiler_managed_spec(), 128, 64, true),
        ("cpu_aarch64_16c", common::cpu_device_spec(), 1, 1, false),
    ];

    for (name, spec, block_threads, subgroup_width, is_gpu) in managed_targets {
        let physics = sampled_physics_for_spec(&spec, false, false, false);
        let resources = default_resource_graph_for_device(&physics);
        let bounds = FormationBounds::new(&physics, &resources, 1);

        for &grid_ctas in &[1u64, 16, 128] {
            for &launch_count in &[1u32, 2] {
                let (wg_k, sg_k) = if is_gpu { (8u64, 4u64) } else { (0u64, 0u64) };
                let launch = PhysicalCandidateSpec {
                    id: format!("{name}_g{grid_ctas}_l{launch_count}"),
                    block_threads,
                    subgroup_width,
                    estimated_grid: [grid_ctas, 1, 1],
                    smem_bytes: 0,
                    regs_per_thread: 32,
                    union_tax_extra_regs: 0,
                    compute: ComputeDemand::vector_fp32(2_000_000.0),
                    link_us: 0.0,
                    global_bytes: 256_000,
                    l2_bytes: 0,
                    repeated_read_bytes: 0,
                    instruction_demand: InstructionDemand {
                        subgroup_barriers: if sg_k > 0 {
                            EventDemand::Exact(sg_k)
                        } else {
                            EventDemand::Inapplicable
                        },
                        ..Default::default()
                    },
                    workgroup_traffic: None,
                    dynamic_barriers_per_cta: EventDemand::Exact(wg_k),
                    launch_count,
                };
                let floor = bounds.node(&DagLaunchNode {
                    id: "m".into(),
                    launch: launch.clone(),
                    residency: None,
                });
                assert_eq!(
                    floor.lower_us(),
                    0.0,
                    "{name}: CompilerManaged/CPU FormationBounds::node must be 0.0 (never falsely prune)"
                );
                let (fast, nom, slow) =
                    observe_fast_nominal_slow(&physics, &resources, launch, None);
                assert!(
                    fast <= nom && nom <= slow && fast >= f64::from(launch_count) * 1.5 - 1e-9,
                    "{name}: violated Fast({fast}) <= Nom({nom}) <= Slow({slow}) or understated launch overhead"
                );
            }
        }
    }
}
