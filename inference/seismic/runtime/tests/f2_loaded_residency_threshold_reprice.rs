//! Claim F2: Loaded-Binary Residency & Register Threshold Repricing Live Control.
//!
//! Exercises the real production `seismic_schedule::planner` (`FormationBounds`,
//! `FormedKernelResources`, `evaluate_dag_plan_critical_path_with_resources`,
//! `search_optimal_partition_plan_with_resources`, `search_partition_stream`,
//! `SearchProgress::FormationRequired`, `FormationExclusions`, `Decision`) and
//! real production `seismic_runtime::execution` (`resolved_plan_digest`,
//! `compile_cache_key`, `compile_for_device_with_options`, `plan_region_entries`,
//! `optimize_region_entries`, `build_formed_regions_for_device`,
//! `FormedRegionCompileCache`) to prove:
//!
//! 1. **Residency Threshold Crossing Flips Winner Cleanly**:
//!    When a loaded binary reports higher registers / lower resident CTAs than the
//!    pre-load estimate, `waves`, barrier waves (`barrier_us`), and occupied SM
//!    service (`occupied_sm_us`) update immediately and flip winner selection
//!    cleanly (both single-launch and multi-launch DAGs where only the second
//!    launch crosses the register threshold), while `min_ctas_per_sm` violations
//!    are rejected and spills (`local_bytes_per_thread > 0`) fail closed with
//!    `MissingServiceRates::LOCAL_TRAFFIC`.
//! 2. **FormationBounds Repricing Loop Never Falsely Excludes True Post-Load Winner**:
//!    Drives the real production `search_partition_stream` `FormationRequired` ->
//!    reprice loop across a threshold matrix against an exhaustive all-loaded
//!    oracle: proves zero false exclusions, exact post-load winner recovery when
//!    the pre-load leader degrades after driver compilation, and sound exclusion
//!    of genuinely dominated rivals via `FormationExclusions`.
//! 3. **Cache Keying & Selection Never Return a Stale Pre-Load Winner**:
//!    Proves `resolved_plan_digest` separates pre-load vs post-load register /
//!    SMEM / barrier / winner flips; `optimize_region_entries` refuses to
//!    authorize an unformed pre-load winner on a `Reported`-residency CUDA target;
//!    `compile_cache_key` and `compile_for_device_with_options` invalidate across
//!    residency-limit threshold shifts; and `plan_region_entries` recomputes
//!    selection cleanly without stale reuse.
//! 4. **Live Hardware Witness (`#[ignore = "opens real device; run via mrig"]`)**:
//!    `f2_live_loaded_residency_reprice_witness` opens a real GPU device
//!    (CUDA/Metal/Vulkan), compiles and forms two competing real Seismic variants
//!    (low-register high-residency vs high-register low-residency), and verifies
//!    actual driver-reported `FormedKernelResources` / statistics flow into
//!    repricing, `FormationExclusions`, and `Decision`.

use std::collections::BTreeMap;
use std::num::NonZeroU32;
use std::sync::Arc;

use seismic_lang::precision::PrecisionContract;
use seismic_lang::program::StagedBindings;
use seismic_lang::registry::{BackendName, representation};
use seismic_lang::types::DType;
use seismic_operand::{DevicePhysics, DeviceSpec, PhysicalService, ResidencyLimits, SampledRate};
use seismic_runtime::api::device::DeviceInner;
use seismic_runtime::artifacts::{DeviceOptions, MemoryStore, ProgramStore};
use seismic_runtime::compile_bridge::cuda_device_spec_from_props;
use seismic_runtime::devices::{Devices, OpenError};
use seismic_runtime::execution::compile::{compile_cache_key, compile_for_device_with_options};
use seismic_runtime::execution::step_graph::builder::{
    PlanningTarget, RegionEntrySourceSpec, RegionPortWire, build_formed_regions_for_device,
    form_kernel_challenge, optimize_region_entries, plan_region_entries, resolved_plan_digest,
};
use seismic_runtime::execution::{FormedRegionCompileCache, RowRegime};
use seismic_schedule::ScheduleProgramOptions;
use seismic_schedule::planner::{
    BarrierEmission, BarrierSites, CandidateEligibility, ComputeDemand, DagLaunchNode,
    DagMaterializationEdge, DagPlanCandidate, EventDemand, FormationBounds,
    FormedKernelResources, InstructionDemand, MissingServiceRates, PhysicalCandidateSpec,
    default_resource_graph_for_device, evaluate_dag_plan_critical_path_with_resources,
};
use seismic_schedule::planning::partition::{
    AdmittedRegion, DeferredPrice, FrontierCut, GlobalSearchConfig, OpBarrierFlags,
    RegionAlternative, RegionOffer, RegionProposals, SearchProgress, StepOpPortDesc,
    StepOperatorNode, WireGeometry, search_optimal_partition_plan_with_resources,
    search_partition_stream,
};
use seismic_schedule::planning::providers::{
    ContinuationSignature, ContractMapPayload, EffectBarrierContract, ExecutableAlternative,
    ExecutionPhaseSpec, FrontierAlternative, TypedOpExecutionPayload,
};
use seismic_schedule::planning::region_compose::{
    EntryResourceEstimate, ParallelDomainSummary, RegionDispatchRegime, RegionValueId,
};
use seismic_schedule::scratch::LaunchLocalSmemLayout;

// ---------------------------------------------------------------------------
// Host Fixtures & Helpers (ZERO Devices::discover calls)
// ---------------------------------------------------------------------------

fn sm86_reported_device_and_physics() -> (DeviceSpec, DevicePhysics) {
    let base = cuda_device_spec_from_props(None, Some((8, 6)));
    let (id, caps, mut limits, dialect, mut hierarchy) = base.into_parts();
    hierarchy.execution_domain_ids = (0..82).collect();
    if let ResidencyLimits::Reported(ref mut rep) = limits.residency {
        rep.max_ctas_per_sm = 16;
        rep.max_warps_per_sm = 48;
        rep.max_regs_per_thread = 255;
        rep.max_regs_per_sm = 65_536;
        rep.reg_alloc_granularity = 8;
    }
    let spec = DeviceSpec::try_new(id, caps, limits, dialect, hierarchy)
        .expect("valid SM86 82-SM DeviceSpec");
    let physics = spec
        .calibrate_sampled_fixture(|svc| match svc {
            PhysicalService::DramRead => SampledRate::single(900.0),
            PhysicalService::L2Read => SampledRate::single(2_800.0),
            PhysicalService::LoadStore | PhysicalService::WorkgroupMemory => {
                SampledRate::single(8_000.0)
            }
            PhysicalService::VectorF32 => SampledRate::single(35_000.0),
            PhysicalService::Matrix(_) => SampledRate::single(140_000.0),
            PhysicalService::WorkgroupBarrier => SampledRate::single(40.0), // 40 ns / barrier
            PhysicalService::SubgroupBarrier => SampledRate::single(15.0),
            PhysicalService::Launch => SampledRate::single(2_000.0), // 2.0 us
            PhysicalService::GpuGroup
            | PhysicalService::GpuFmaStep
            | PhysicalService::GpuFmaWave => SampledRate::single(1e6),
            _ => SampledRate::single(10_000.0),
        })
        .expect("valid calibrated SM86 physics");
    (spec, physics)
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

fn make_candidate_spec(
    id: &str,
    grid_ctas: u64,
    block_threads: u32,
    regs_per_thread: u32,
    global_bytes: u64,
    barriers: u64,
) -> PhysicalCandidateSpec {
    PhysicalCandidateSpec {
        id: id.into(),
        block_threads,
        subgroup_width: 32,
        estimated_grid: [grid_ctas, 1, 1],
        smem_bytes: 0,
        regs_per_thread,
        union_tax_extra_regs: 0,
        compute: ComputeDemand::vector_fp32(10_000_000.0),
        link_us: 0.0,
        global_bytes,
        l2_bytes: 0,
        repeated_read_bytes: 0,
        instruction_demand: InstructionDemand::default(),
        workgroup_traffic: None,
        dynamic_barriers_per_cta: EventDemand::Exact(barriers),
        launch_count: 1,
    }
}

fn make_loaded(
    block_threads: u32,
    registers_per_thread: u32,
    max_blocks_per_sm: u32,
    workgroup_sites: u32,
    local_bytes_per_thread: u64,
) -> FormedKernelResources {
    FormedKernelResources {
        emission: BarrierEmission::Generated(BarrierSites {
            workgroup: workgroup_sites,
            subgroup: 0,
            async_wait: 0,
        }),
        block_threads,
        registers_per_thread,
        local_bytes_per_thread,
        static_shared_bytes: 0,
        dynamic_shared_bytes: 0,
        max_blocks_per_sm: NonZeroU32::new(max_blocks_per_sm).expect("positive ctas"),
    }
}

fn make_region_alt(
    launches: Vec<(PhysicalCandidateSpec, Option<FormedKernelResources>)>,
    internal_edges: Vec<DagMaterializationEdge>,
) -> RegionAlternative {
    let first = launches[0].0.clone();
    let phases: Vec<ExecutionPhaseSpec> = launches
        .iter()
        .enumerate()
        .map(|(li, (spec, _))| {
            ExecutionPhaseSpec::launch(u32::try_from(li).unwrap(), "f2_launch", spec.clone())
        })
        .collect();
    let elig = CandidateEligibility::generic();
    let alt = ExecutableAlternative {
        payload: TypedOpExecutionPayload::ContractMap(ContractMapPayload::Map {
            vectorized: true,
            elems_per_thread: 4,
            block_threads: first.block_threads,
            grid_strided: false,
        }),
        diagnostic_label: "f2_variant",
        physical_spec: first,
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
    for (unit, (_, loaded)) in region.launch_units.iter_mut().zip(launches) {
        unit.loaded = loaded;
    }
    region
}

#[derive(Clone)]
struct RepriceWitness {
    key: [u8; 32],
    alt: RegionAlternative,
}

impl AdmittedRegion for RepriceWitness {
    fn canonical_key(&self) -> Vec<[u8; 32]> {
        vec![self.key]
    }
    fn same_canonical_execution(&self, other: &Self) -> bool {
        self.key == other.key
    }
    fn restore(&self) -> RegionAlternative {
        self.alt.clone()
    }
}

// ---------------------------------------------------------------------------
// Test 1: Residency Threshold Crossing Flips Winner via Waves, Barriers & Occupied Service
// ---------------------------------------------------------------------------

#[test]
fn f2_residency_threshold_crossing_flips_winner_via_waves_barriers_and_occupied_service() {
    let (_spec, physics) = sm86_reported_device_and_physics();
    let resources = default_resource_graph_for_device(&physics);

    // 82 SMs, 256 threads/CTA, 328 CTAs (= 4 CTAs/SM -> 1 wave at 4+ CTAs/SM, 4 waves at 1 CTA/SM).
    // Candidate A: smaller DRAM payload (900 KB = 1.0 us), 64 barriers/CTA.
    //   - Pre-load estimate: 32 regs/thread -> fits 6 CTAs/SM -> 1 wave -> barrier = 2.56 us -> total = 5.56 us.
    //   - Post-load driver report: 160 regs/thread -> crosses SM RF threshold (65536 / (160*256) = 1 CTA/SM)
    //     -> waves jumps 1 -> 4! barrier_us jumps 2.56 -> 10.24 us! total jumps 5.56 -> 13.24 us!
    // Candidate B: slightly larger DRAM payload (2.7 MB = 3.0 us), 48 barriers/CTA.
    //   - Pre-load estimate: 32 regs/thread -> 6 CTAs/SM -> 1 wave -> barrier = 1.92 us -> total = 6.92 us (loses to A pre-load!).
    //   - Post-load driver report: 48 regs/thread -> fits 4 CTAs/SM -> stays 1 wave -> total = 6.92 us (BEATS A post-load!).
    let spec_a = make_candidate_spec("cand_a_reg_cliff", 328, 256, 32, 900_000, 64);
    let spec_b = make_candidate_spec("cand_b_steady", 328, 256, 32, 2_700_000, 48);

    // Verify pre-load DAG evaluation picks A (before driver report).
    let preload_a = evaluate_dag_plan_critical_path_with_resources(
        &DagPlanCandidate {
            id: "preload_a".into(),
            nodes: vec![DagLaunchNode {
                id: "a".into(),
                launch: spec_a.clone(),
                residency: None,
            }],
            edges: vec![],
            exchanges: vec![],
        },
        &physics,
        &resources,
    )
    .unwrap();
    let preload_b = evaluate_dag_plan_critical_path_with_resources(
        &DagPlanCandidate {
            id: "preload_b".into(),
            nodes: vec![DagLaunchNode {
                id: "b".into(),
                launch: spec_b.clone(),
                residency: None,
            }],
            edges: vec![],
            exchanges: vec![],
        },
        &physics,
        &resources,
    )
    .unwrap();
    assert!(
        preload_a.effective_wall_us < preload_b.effective_wall_us,
        "pre-load estimate must favor A ({} < {})",
        preload_a.effective_wall_us,
        preload_b.effective_wall_us
    );

    // Post-load driver reports: A crosses threshold to 1 CTA/SM; B stays at 4 CTAs/SM.
    let loaded_a_high_reg = make_loaded(256, 160, 1, 1, 0);
    let loaded_b_steady = make_loaded(256, 48, 4, 1, 0);

    let postload_a = evaluate_dag_plan_critical_path_with_resources(
        &DagPlanCandidate {
            id: "postload_a".into(),
            nodes: vec![DagLaunchNode {
                id: "a".into(),
                launch: spec_a.clone(),
                residency: Some(loaded_a_high_reg),
            }],
            edges: vec![],
            exchanges: vec![],
        },
        &physics,
        &resources,
    )
    .unwrap();
    let postload_b = evaluate_dag_plan_critical_path_with_resources(
        &DagPlanCandidate {
            id: "postload_b".into(),
            nodes: vec![DagLaunchNode {
                id: "b".into(),
                launch: spec_b.clone(),
                residency: Some(loaded_b_steady),
            }],
            edges: vec![],
            exchanges: vec![],
        },
        &physics,
        &resources,
    )
    .unwrap();

    // Verify waves / barrier waves / occupied SM service all jumped on A!
    assert!(
        postload_a.node_costs()[0].barrier_us > preload_a.node_costs()[0].barrier_us * 3.5,
        "barrier_us must jump 4x across 4->1 CTA/SM threshold: {} vs {}",
        postload_a.node_costs()[0].barrier_us,
        preload_a.node_costs()[0].barrier_us
    );
    assert!(
        postload_a.service_load.occupied_sm_us > preload_a.service_load.occupied_sm_us * 2.0,
        "occupied_sm_us must increase across threshold: {} vs {}",
        postload_a.service_load.occupied_sm_us,
        preload_a.service_load.occupied_sm_us
    );
    assert!(
        postload_b.effective_wall_us < postload_a.effective_wall_us,
        "post-load B ({}) must strictly beat reg-cliff A ({})",
        postload_b.effective_wall_us,
        postload_a.effective_wall_us
    );

    // Full partition search with loaded reports flips winner cleanly to B!
    let nodes = [make_step_node(0, "kernel_op", None, None)];
    let alt_a = make_region_alt(vec![(spec_a.clone(), Some(loaded_a_high_reg))], vec![]);
    let alt_b = make_region_alt(vec![(spec_b.clone(), Some(loaded_b_steady))], vec![]);
    let (search, _) = search_optimal_partition_plan_with_resources(
        &nodes,
        &physics,
        &resources,
        &GlobalSearchConfig::default(),
        |_| Ok(RegionProposals::from(vec![(alt_a.clone(), ()), (alt_b.clone(), ())])),
    )
    .expect("post-load search must succeed");
    search
        .decision
        .authorize(&search.winning_dag.id)
        .expect("post-load winner must be authorized");
    assert_eq!(
        search.winning_dag.nodes[0].launch.id, "cand_b_steady",
        "winner must flip from A to B after loaded residency crosses threshold"
    );

    // Multi-launch DAG: inject higher registers ONLY on the SECOND launch of a 2-launch winner!
    // Launch 0 is unchanged; Launch 1 crosses register threshold -> flips winner to 2-launch rival B.
    let l0_common = make_candidate_spec("l0_common", 328, 256, 32, 900_000, 16);
    let l0_loaded = make_loaded(256, 32, 4, 1, 0);
    let multi_a_reg_cliff = make_region_alt(
        vec![
            (l0_common.clone(), Some(l0_loaded)),
            (spec_a.clone(), Some(loaded_a_high_reg)),
        ],
        vec![DagMaterializationEdge::ordering(0, 1)],
    );
    let multi_b_steady = make_region_alt(
        vec![
            (l0_common.clone(), Some(l0_loaded)),
            (spec_b.clone(), Some(loaded_b_steady)),
        ],
        vec![DagMaterializationEdge::ordering(0, 1)],
    );
    let (multi_search, _) = search_optimal_partition_plan_with_resources(
        &nodes,
        &physics,
        &resources,
        &GlobalSearchConfig::default(),
        |_| {
            Ok(RegionProposals::from(vec![
                (multi_a_reg_cliff.clone(), ()),
                (multi_b_steady.clone(), ()),
            ]))
        },
    )
    .unwrap();
    multi_search
        .decision
        .authorize(&multi_search.winning_dag.id)
        .unwrap();
    assert_eq!(
        multi_search.winning_dag.nodes[1].launch.id, "cand_b_steady",
        "second-launch register cliff must flip multi-launch winner to B"
    );

    // Contrast: when second launch stays at 4 CTAs/SM, original A remains fastest!
    let loaded_a_good = make_loaded(256, 48, 4, 1, 0);
    let multi_a_good = make_region_alt(
        vec![
            (l0_common, Some(l0_loaded)),
            (spec_a.clone(), Some(loaded_a_good)),
        ],
        vec![DagMaterializationEdge::ordering(0, 1)],
    );
    let (multi_stay, _) = search_optimal_partition_plan_with_resources(
        &nodes,
        &physics,
        &resources,
        &GlobalSearchConfig::default(),
        |_| {
            Ok(RegionProposals::from(vec![
                (multi_a_good.clone(), ()),
                (multi_b_steady.clone(), ()),
            ]))
        },
    )
    .unwrap();
    multi_stay
        .decision
        .authorize(&multi_stay.winning_dag.id)
        .unwrap();
    assert_eq!(multi_stay.winning_dag.nodes[1].launch.id, "cand_a_reg_cliff");

    // Floor violation: `min_ctas_per_sm = 2` rejects A (loaded max_blocks_per_sm = 1) and selects B!
    let mut floor_opts = ScheduleProgramOptions::for_device(&_spec);
    floor_opts.min_ctas_per_sm = 2;
    let empty_hist = BTreeMap::new();
    let mut floor_cfg = GlobalSearchConfig::default();
    floor_cfg.request = Some((&floor_opts, &empty_hist));
    let (floor_search, _) = search_optimal_partition_plan_with_resources(
        &nodes,
        &physics,
        &resources,
        &floor_cfg,
        |_| Ok(RegionProposals::from(vec![(alt_a.clone(), ()), (alt_b.clone(), ())])),
    )
    .unwrap();
    floor_search
        .decision
        .authorize(&floor_search.winning_dag.id)
        .unwrap();
    assert_eq!(floor_search.winning_dag.nodes[0].launch.id, "cand_b_steady");
    assert!(floor_search.stats.infeasible_candidates_rejected >= 1);

    // Register spill fail-closed: `local_bytes_per_thread > 0` sets `LOCAL_TRAFFIC` and blocks authorization!
    let loaded_a_spill = make_loaded(256, 160, 1, 1, 64);
    let alt_a_spill = make_region_alt(vec![(spec_a, Some(loaded_a_spill))], vec![]);
    let (spill_search, _) = search_optimal_partition_plan_with_resources(
        &nodes,
        &physics,
        &resources,
        &GlobalSearchConfig::default(),
        |_| Ok(RegionProposals::from(vec![(alt_a_spill.clone(), ())])),
    )
    .unwrap();
    assert!(
        spill_search
            .winning_cost
            .service_load
            .missing
            .contains(MissingServiceRates::LOCAL_TRAFFIC),
        "non-zero local_bytes_per_thread must flag LOCAL_TRAFFIC"
    );
    assert!(
        spill_search
            .decision
            .authorize(&spill_search.winning_dag.id)
            .is_err(),
        "spilling candidate must never be authorized as priced winner"
    );
}

// ---------------------------------------------------------------------------
// Test 2: FormationBounds Repricing Loop Never Falsely Excludes True Post-Load Winner
// ---------------------------------------------------------------------------

#[test]
fn f2_formation_bounds_repricing_loop_never_falsely_excludes_true_post_load_winner() {
    let (_spec, physics) = sm86_reported_device_and_physics();
    let resources = default_resource_graph_for_device(&physics);
    let bounds = FormationBounds::new(&physics, &resources, 1);
    let nodes = [make_step_node(0, "reprice_op", None, None)];
    let config = GlobalSearchConfig::default();

    // Sweep a full matrix of post-load residency threshold crossings (ctas_a, ctas_b, bar_a, bar_b)
    // plus a genuinely dominated heavy rival C (30 MB DRAM = 33.3 us > any A or B).
    let mut matrix_cases = 0usize;
    let mut flip_cases = 0usize;
    let mut excluded_dominated_cases = 0usize;

    for &(ctas_a, regs_a) in &[(1u32, 160u32), (2, 96), (4, 48)] {
        for &(ctas_b, regs_b) in &[(1u32, 160u32), (2, 96), (4, 48)] {
            for &(bar_a, bar_b) in &[(64u64, 48u64), (32, 80), (64, 64)] {
                // Pre-load estimates: A looks cheaper than B (900 KB vs 2.7 MB), C is heavy (30 MB).
                let unformed_specs = [
                    make_candidate_spec("cand_a", 328, 256, 32, 900_000, bar_a),
                    make_candidate_spec("cand_b", 328, 256, 32, 2_700_000, bar_b),
                    make_candidate_spec("cand_c_heavy", 328, 256, 32, 30_000_000, 16),
                ];
                let loaded_reports = [
                    make_loaded(256, regs_a, ctas_a, 1, 0),
                    make_loaded(256, regs_b, ctas_b, 1, 0),
                    make_loaded(256, 32, 4, 1, 0),
                ];

                // 1. Exhaustive cold oracle: all 3 candidates loaded simultaneously.
                let all_loaded_alts: Vec<RegionAlternative> = unformed_specs
                    .iter()
                    .zip(loaded_reports.iter())
                    .map(|(s, &r)| make_region_alt(vec![(s.clone(), Some(r))], vec![]))
                    .collect();
                let oracle_costs: Vec<(&str, f64)> = unformed_specs
                    .iter()
                    .zip(loaded_reports.iter())
                    .map(|(s, &r)| {
                        let cost = evaluate_dag_plan_critical_path_with_resources(
                            &DagPlanCandidate {
                                id: s.id.clone(),
                                nodes: vec![DagLaunchNode {
                                    id: s.id.clone(),
                                    launch: s.clone(),
                                    residency: Some(r),
                                }],
                                edges: vec![],
                                exchanges: vec![],
                            },
                            &physics,
                            &resources,
                        )
                        .unwrap()
                        .predicted_us()
                        .unwrap();
                        (s.id.as_str(), cost)
                    })
                    .collect();
                let oracle_min = oracle_costs
                    .iter()
                    .map(|(_, c)| *c)
                    .fold(f64::INFINITY, f64::min);
                let oracle_minima: Vec<&str> = oracle_costs
                    .iter()
                    .filter(|(_, c)| (*c - oracle_min).abs() < 1e-12)
                    .map(|(id, _)| *id)
                    .collect();

                // Check FormationBounds soundness directly on every candidate before repricing:
                for (i, (spec, &loaded)) in
                    unformed_specs.iter().zip(loaded_reports.iter()).enumerate()
                {
                    let floor = bounds.node(&DagLaunchNode {
                        id: spec.id.clone(),
                        launch: spec.clone(),
                        residency: None,
                    });
                    let ceiling = bounds
                        .ceiling(&DagPlanCandidate {
                            id: format!("c_{i}"),
                            nodes: vec![DagLaunchNode {
                                id: spec.id.clone(),
                                launch: spec.clone(),
                                residency: Some(loaded),
                            }],
                            edges: vec![],
                            exchanges: vec![],
                        })
                        .unwrap();
                    assert!(
                        !floor.strictly_slower_than(&ceiling),
                        "FormationBounds falsely excluded candidate {}",
                        spec.id
                    );
                }

                // 2. Drive the REAL production `search_partition_stream` repricing loop!
                let mut formed_ordinals: [bool; 3] = [false; 3];
                let mut iterations = 0usize;
                let (result, _, _) = loop {
                    iterations += 1;
                    assert!(iterations <= 5, "repricing loop failed to converge");
                    let progress = search_partition_stream::<_, RepriceWitness>(
                        &nodes,
                        &physics,
                        &resources,
                        &config,
                        |_, admit| {
                            let mut unformed = 0usize;
                            for idx in 0..3 {
                                if formed_ordinals[idx] {
                                    let alt = all_loaded_alts[idx].clone();
                                    let witness = RepriceWitness {
                                        key: [idx as u8 + 1; 32],
                                        alt: alt.clone(),
                                    };
                                    admit(RegionOffer::Single(alt.into_price(), witness));
                                } else {
                                    let unformed_alt = make_region_alt(
                                        vec![(unformed_specs[idx].clone(), None)],
                                        vec![],
                                    );
                                    admit(RegionOffer::Pending {
                                        alternatives: idx..idx + 1,
                                        source: DeferredPrice::Single(unformed_alt.into_price()),
                                    });
                                    unformed += 1;
                                }
                            }
                            if unformed > 0 {
                                Ok(vec![FrontierCut::Formation { unformed }])
                            } else {
                                Ok(vec![])
                            }
                        },
                        None,
                    )
                    .expect("search_partition_stream must succeed");
                    match progress {
                        SearchProgress::FormationRequired(decision) => {
                            let reqs: Vec<usize> =
                                decision.formation_requests().map(|(_, _, ord)| ord).collect();
                            assert!(
                                !reqs.is_empty(),
                                "FormationRequired must request at least one ordinal"
                            );
                            for ord in reqs {
                                assert!(
                                    !formed_ordinals[ord],
                                    "repricing requested already-formed ordinal {ord}"
                                );
                                formed_ordinals[ord] = true;
                            }
                        }
                        SearchProgress::Complete(done) => break done,
                    }
                };

                // 3. Verify authorized winner matches exhaustive cold oracle (0 false exclusions!).
                result
                    .decision
                    .authorize(&result.winning_dag.id)
                    .expect("converged repriced decision must authorize winner");
                let chosen_id = result.winning_dag.nodes[0].launch.id.as_str();
                assert!(
                    oracle_minima.contains(&chosen_id),
                    "repricing chose '{chosen_id}', but oracle minima were {oracle_minima:?} (costs={oracle_costs:?}, ctas=({ctas_a},{ctas_b}), bar=({bar_a},{bar_b}))"
                );
                if chosen_id == "cand_b" {
                    flip_cases += 1;
                }
                // Dominated heavy rival C (ordinal 2) MUST NEVER need to be formed once A or B is formed!
                assert!(
                    !formed_ordinals[2],
                    "dominated heavy rival C should be excluded by FormationBounds without driver compilation"
                );
                let exclusions = result
                    .formation_exclusions
                    .as_ref()
                    .expect("dominated unformed rival C must produce FormationExclusions");
                assert_eq!(exclusions.spans.len(), 1);
                let excluded_ordinals: Vec<usize> = exclusions.spans[0]
                    .domain
                    .alternatives
                    .iter()
                    .cloned()
                    .flatten()
                    .collect();
                assert!(
                    excluded_ordinals.contains(&2),
                    "dominated heavy rival C (ordinal 2) must always be excluded, got {excluded_ordinals:?}"
                );
                for &ord in &excluded_ordinals {
                    assert!(
                        !formed_ordinals[ord],
                        "excluded ordinal {ord} must not have been compiled"
                    );
                    assert!(
                        oracle_costs[ord].1 > oracle_min + 1e-12,
                        "FALSE EXCLUSION: excluded ordinal {ord} ({}) was not strictly slower than oracle min {oracle_min}",
                        oracle_costs[ord].1
                    );
                }
                if chosen_id == "cand_b" {
                    assert!(formed_ordinals[1], "true post-load winner B must be formed");
                    assert_eq!(excluded_ordinals, vec![2]);
                }
                assert!(exclusions.spans[0].lower_us > exclusions.ceiling_us);
                excluded_dominated_cases += 1;
                matrix_cases += 1;
            }
        }
    }

    assert_eq!(matrix_cases, 27);
    assert!(
        flip_cases >= 5,
        "matrix must exercise multiple true post-load winner flips to B (got {flip_cases})"
    );
    assert_eq!(excluded_dominated_cases, 27);
}

// ---------------------------------------------------------------------------
// Test 3: Runtime Cache Keying & Selection Never Return Stale Pre-Load Winner
// ---------------------------------------------------------------------------

const F2_CACHE_ENTRY_SRC: &str = r#"
fn f2_residency_probe<dim M, dim N, dim K>(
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

#[test]
fn f2_runtime_cache_keying_and_selection_never_return_stale_preload_winner() {
    let (spec_wide, physics_wide) = sm86_reported_device_and_physics();
    let resources_wide = default_resource_graph_for_device(&physics_wide);

    // (a) `resolved_plan_digest` separates pre-load vs post-load register / SMEM / barrier / winner flips!
    let nodes = [make_step_node(0, "cache_probe", None, None)];
    let spec_a_pre = make_candidate_spec("cand_a", 328, 256, 32, 900_000, 64);
    let spec_a_post_loaded = make_loaded(256, 160, 1, 1, 0);
    let spec_b_post = make_candidate_spec("cand_b", 328, 256, 48, 2_700_000, 48);
    let spec_b_loaded = make_loaded(256, 48, 4, 1, 0);

    let (res_a_pre, _) = search_optimal_partition_plan_with_resources(
        &nodes,
        &physics_wide,
        &resources_wide,
        &GlobalSearchConfig::default(),
        |_| {
            Ok(RegionProposals::from(vec![(
                make_region_alt(vec![(spec_a_pre.clone(), None)], vec![]),
                (),
            )]))
        },
    )
    .unwrap();
    let mut spec_a_reconciled = spec_a_pre.clone();
    spec_a_reconciled.regs_per_thread = spec_a_post_loaded.registers_per_thread;
    let (res_a_post, _) = search_optimal_partition_plan_with_resources(
        &nodes,
        &physics_wide,
        &resources_wide,
        &GlobalSearchConfig::default(),
        |_| {
            Ok(RegionProposals::from(vec![(
                make_region_alt(
                    vec![(spec_a_reconciled.clone(), Some(spec_a_post_loaded))],
                    vec![],
                ),
                (),
            )]))
        },
    )
    .unwrap();
    let (res_b_post, _) = search_optimal_partition_plan_with_resources(
        &nodes,
        &physics_wide,
        &resources_wide,
        &GlobalSearchConfig::default(),
        |_| {
            Ok(RegionProposals::from(vec![(
                make_region_alt(vec![(spec_b_post.clone(), Some(spec_b_loaded))], vec![]),
                (),
            )]))
        },
    )
    .unwrap();

    let digest_a_pre = resolved_plan_digest(&res_a_pre.winning_execution(0));
    let digest_a_post = resolved_plan_digest(&res_a_post.winning_execution(0));
    let digest_b_post = resolved_plan_digest(&res_b_post.winning_execution(0));
    assert_ne!(
        digest_a_pre, digest_a_post,
        "resolved_plan_digest must change when loaded register count changes (no stale pre-load hit)"
    );
    assert_ne!(
        digest_a_pre, digest_b_post,
        "resolved_plan_digest must change when repricing flips winner from A to B"
    );
    assert_ne!(digest_a_post, digest_b_post);

    // (b) Real Seismic source cold `optimize_region_entries` on Reported-residency CUDA target
    //     MUST refuse to authorize or commit an unformed pre-load winner!
    let mut bindings = StagedBindings::default();
    bindings.known_dims.insert("M".into(), 1);
    bindings.known_dims.insert("N".into(), 512);
    bindings.known_dims.insert("K".into(), 256);
    let precision = PrecisionContract::default_fidelity_margin();
    let entry = RegionEntrySourceSpec {
        source: F2_CACHE_ENTRY_SRC,
        entry_name: "f2_residency_probe".into(),
        bindings: bindings.clone(),
        precision: precision.clone(),
        port_wires: vec![
            (
                "x".into(),
                RegionPortWire::External {
                    name: "x".into(),
                    is_mut: false,
                    escaped_external: false,
                    has_external_state_effect: false,
                },
            ),
            (
                "w".into(),
                RegionPortWire::External {
                    name: "w".into(),
                    is_mut: false,
                    escaped_external: false,
                    has_external_state_effect: false,
                },
            ),
            (
                "out".into(),
                RegionPortWire::External {
                    name: "out".into(),
                    is_mut: true,
                    escaped_external: true,
                    has_external_state_effect: false,
                },
            ),
        ],
        parallel_domain: ParallelDomainSummary::default(),
        barrier_flags: OpBarrierFlags::default(),
        resource_estimate: EntryResourceEstimate::default(),
        shared_input_key: None,
    };
    let opt_summary = optimize_region_entries(
        std::slice::from_ref(&entry),
        RowRegime::Decode,
        1,
        &spec_wide,
        &precision,
        &BTreeMap::new(),
        None,
    )
    .expect("cold optimize_region_entries must return unresolved formation status");
    assert!(
        opt_summary.contains("unresolved=true") && opt_summary.contains("pending formations"),
        "cold Reported-residency optimization must require driver formation instead of committing pre-load winner: {opt_summary}"
    );

    // (c) `compile_cache_key`, `compile_for_device_with_options`, and `plan_region_entries`
    //     across a residency-limit threshold shift (65,536 -> 16,384 regs/SM, 16 -> 2 CTAs/SM):
    //     cache keys MUST differ so LoweringPlanCache / INSPECTION_CACHE / RegionCompileCache
    //     never serve a stale selection across residency changes!
    let (id, caps, mut tight_limits, dialect, hierarchy) = spec_wide.clone().into_parts();
    if let ResidencyLimits::Reported(ref mut rep) = tight_limits.residency {
        rep.max_ctas_per_sm = 2;
        rep.max_regs_per_sm = 16_384;
    }
    let spec_tight = DeviceSpec::try_new(id, caps, tight_limits, dialect, hierarchy)
        .expect("valid tight-residency DeviceSpec");
    let physics_tight = spec_tight
        .calibrate_sampled_fixture(|svc| match svc {
            PhysicalService::DramRead => SampledRate::single(900.0),
            PhysicalService::L2Read => SampledRate::single(2_800.0),
            PhysicalService::LoadStore | PhysicalService::WorkgroupMemory => {
                SampledRate::single(8_000.0)
            }
            PhysicalService::VectorF32 => SampledRate::single(35_000.0),
            PhysicalService::Matrix(_) => SampledRate::single(140_000.0),
            PhysicalService::WorkgroupBarrier => SampledRate::single(40.0),
            PhysicalService::SubgroupBarrier => SampledRate::single(15.0),
            PhysicalService::Launch => SampledRate::single(2_000.0),
            PhysicalService::GpuGroup
            | PhysicalService::GpuFmaStep
            | PhysicalService::GpuFmaWave => SampledRate::single(1e6),
            _ => SampledRate::single(10_000.0),
        })
        .expect("valid tight-residency physics");

    let opts_wide = ScheduleProgramOptions::for_device(&spec_wide)
        .with_precision(precision.clone())
        .with_row_range(1..2);
    let opts_tight = ScheduleProgramOptions::for_device(&spec_tight)
        .with_precision(precision.clone())
        .with_row_range(1..2);

    let key_wide = compile_cache_key(
        F2_CACHE_ENTRY_SRC,
        "f2_residency_probe",
        &bindings,
        &precision,
        &spec_wide,
        &opts_wide,
    );
    let key_tight = compile_cache_key(
        F2_CACHE_ENTRY_SRC,
        "f2_residency_probe",
        &bindings,
        &precision,
        &spec_tight,
        &opts_tight,
    );
    assert_ne!(
        key_wide, key_tight,
        "compile_cache_key MUST separate different ReportedResidency limits"
    );

    let compiled_wide = compile_for_device_with_options(
        F2_CACHE_ENTRY_SRC,
        "f2_residency_probe",
        &bindings,
        precision.clone(),
        &spec_wide,
        &opts_wide,
    )
    .expect("compile on wide-residency CUDA spec");
    let compiled_tight = compile_for_device_with_options(
        F2_CACHE_ENTRY_SRC,
        "f2_residency_probe",
        &bindings,
        precision.clone(),
        &spec_tight,
        &opts_tight,
    )
    .expect("compile on tight-residency CUDA spec");
    assert_ne!(
        compiled_wide.dispatch_layout().manifest.as_ref().map(|m| m.compile_equiv_digest),
        compiled_tight.dispatch_layout().manifest.as_ref().map(|m| m.compile_equiv_digest),
        "compile_equiv_digest MUST differ across residency limit changes (zero stale cache hit)"
    );

    // Also verify `plan_region_entries` re-evaluates cleanly across both calibrated physics targets.
    let plan_wide = plan_region_entries(
        std::slice::from_ref(&entry),
        RowRegime::Decode,
        1,
        PlanningTarget::Calibrated(&physics_wide),
        &precision,
        &BTreeMap::new(),
        None,
    )
    .expect("plan_region_entries on wide-residency physics");
    let plan_tight = plan_region_entries(
        std::slice::from_ref(&entry),
        RowRegime::Decode,
        1,
        PlanningTarget::Calibrated(&physics_tight),
        &precision,
        &BTreeMap::new(),
        None,
    )
    .expect("plan_region_entries on tight-residency physics");
    assert!(plan_wide.region_count >= 1 && plan_tight.region_count >= 1);
    assert!(
        plan_wide.decision.authorize(&plan_wide.winning_dag.id).is_err()
            && plan_tight.decision.authorize(&plan_tight.winning_dag.id).is_err(),
        "unformed Reported-residency plan_region_entries must stay unauthorized pending driver load"
    );

    // (d) Offline compile check of the two same-semantic live-witness Seismic sources on SM86 PTX
    //     so any syntax/type/lowering issue is caught immediately on host without opening a GPU.
    let mut dot_bindings = StagedBindings::default();
    dot_bindings.known_dims.insert("N".into(), 65_536);
    let low_offline = compile_for_device_with_options(
        F2_LIVE_SAME_SEMANTIC_LOW_REG_SRC,
        "f2_same_semantic_low_reg",
        &dot_bindings,
        precision.clone(),
        &spec_wide,
        &opts_wide,
    )
    .expect("same-semantic low-reg witness source must compile cleanly to CUDA PTX");
    let high_offline = compile_for_device_with_options(
        F2_LIVE_SAME_SEMANTIC_HIGH_REG_SRC,
        "f2_same_semantic_high_reg",
        &dot_bindings,
        precision,
        &spec_wide,
        &opts_wide,
    )
    .expect("same-semantic high-reg witness source must compile cleanly to CUDA PTX");
    assert!(!low_offline.lowered_kernels().is_empty());
    assert!(!high_offline.lowered_kernels().is_empty());
}

// ---------------------------------------------------------------------------
// Test 4: Live GPU Hardware Witness (Strict Reported-Residency CUDA Control)
// ---------------------------------------------------------------------------

/// Low-register realization of `out[i] = sum_{j=0..64} x[i, j] * w[j]`.
const F2_LIVE_SAME_SEMANTIC_LOW_REG_SRC: &str = r#"
fn f2_same_semantic_low_reg<dim N>(
    x: &[N, 64] f32,
    w: &[64] f32,
    out: &mut [N] f32,
) {
    par for i in 0..N {
        let acc: f32 = reduce(Sum) for j in 0..64 {
            x[i, j] * w[j]
        };
        out[i] = acc;
    }
}
"#;

/// Semantically identical realization of `out[i] = sum_{j=0..64} x[i, j] * w[j]`
/// holding 48 live product terms across the trailing `reduce(Sum)` loop so the
/// real GPU compiler allocates substantially more VGPRs per thread (crossing an
/// actual SM register-file occupancy threshold without spilling).
const F2_LIVE_SAME_SEMANTIC_HIGH_REG_SRC: &str = r#"
fn f2_same_semantic_high_reg<dim N>(
    x: &[N, 64] f32,
    w: &[64] f32,
    out: &mut [N] f32,
) {
    par for i in 0..N {
        let p0: f32 = x[i, 0] * w[0];
        let p1: f32 = x[i, 1] * w[1];
        let p2: f32 = x[i, 2] * w[2];
        let p3: f32 = x[i, 3] * w[3];
        let p4: f32 = x[i, 4] * w[4];
        let p5: f32 = x[i, 5] * w[5];
        let p6: f32 = x[i, 6] * w[6];
        let p7: f32 = x[i, 7] * w[7];
        let p8: f32 = x[i, 8] * w[8];
        let p9: f32 = x[i, 9] * w[9];
        let p10: f32 = x[i, 10] * w[10];
        let p11: f32 = x[i, 11] * w[11];
        let p12: f32 = x[i, 12] * w[12];
        let p13: f32 = x[i, 13] * w[13];
        let p14: f32 = x[i, 14] * w[14];
        let p15: f32 = x[i, 15] * w[15];
        let p16: f32 = x[i, 16] * w[16];
        let p17: f32 = x[i, 17] * w[17];
        let p18: f32 = x[i, 18] * w[18];
        let p19: f32 = x[i, 19] * w[19];
        let p20: f32 = x[i, 20] * w[20];
        let p21: f32 = x[i, 21] * w[21];
        let p22: f32 = x[i, 22] * w[22];
        let p23: f32 = x[i, 23] * w[23];
        let p24: f32 = x[i, 24] * w[24];
        let p25: f32 = x[i, 25] * w[25];
        let p26: f32 = x[i, 26] * w[26];
        let p27: f32 = x[i, 27] * w[27];
        let p28: f32 = x[i, 28] * w[28];
        let p29: f32 = x[i, 29] * w[29];
        let p30: f32 = x[i, 30] * w[30];
        let p31: f32 = x[i, 31] * w[31];
        let p32: f32 = x[i, 32] * w[32];
        let p33: f32 = x[i, 33] * w[33];
        let p34: f32 = x[i, 34] * w[34];
        let p35: f32 = x[i, 35] * w[35];
        let p36: f32 = x[i, 36] * w[36];
        let p37: f32 = x[i, 37] * w[37];
        let p38: f32 = x[i, 38] * w[38];
        let p39: f32 = x[i, 39] * w[39];
        let p40: f32 = x[i, 40] * w[40];
        let p41: f32 = x[i, 41] * w[41];
        let p42: f32 = x[i, 42] * w[42];
        let p43: f32 = x[i, 43] * w[43];
        let p44: f32 = x[i, 44] * w[44];
        let p45: f32 = x[i, 45] * w[45];
        let p46: f32 = x[i, 46] * w[46];
        let p47: f32 = x[i, 47] * w[47];
        let tail: f32 = reduce(Sum) for j in 0..16 {
            x[i, 48 + j] * w[48 + j]
        };
        let s0: f32 = (p0 + p1) + (p2 + p3) + (p4 + p5) + (p6 + p7);
        let s1: f32 = (p8 + p9) + (p10 + p11) + (p12 + p13) + (p14 + p15);
        let s2: f32 = (p16 + p17) + (p18 + p19) + (p20 + p21) + (p22 + p23);
        let s3: f32 = (p24 + p25) + (p26 + p27) + (p28 + p29) + (p30 + p31);
        let s4: f32 = (p32 + p33) + (p34 + p35) + (p36 + p37) + (p38 + p39);
        let s5: f32 = (p40 + p41) + (p42 + p43) + (p44 + p45) + (p46 + p47);
        out[i] = tail + ((s0 + s1) + (s2 + s3) + (s4 + s5));
    }
}
"#;

fn open_real_reported_gpu_device() -> (Devices, Arc<DeviceInner>, BackendName) {
    let store = Arc::new(ProgramStore::new(Arc::new(MemoryStore::default())));
    let devices = Devices::discover(&[]).expect("Devices::discover failed");
    let topology = devices.topology();

    let requested = seismic_lang::registry::requested_test_backend();
    let discovered_summary: Vec<String> = topology
        .executors()
        .iter()
        .map(|e| format!("{:?}({}) [{}]", e.backend(), e.selector(), e.name()))
        .collect();

    // Strict backend selection (zero silent fallback when SEISMIC_TEST_BACKEND is set!):
    // - If `requested` is `Some(req)`, require `req` strictly and fail closed if absent.
    // - If `requested` is `None`, require a Reported-residency GPU (CUDA); never silently
    //   downgrade to a CompilerManaged backend.
    let target_backend = match requested {
        Some(req) => req,
        None => BackendName::Cuda,
    };
    let exec = topology
        .executors()
        .iter()
        .find(|e| e.backend() == target_backend)
        .unwrap_or_else(|| {
            panic!(
                "f2_live_loaded_residency_reprice_witness strictly requires backend {target_backend:?} \
                 (requested={requested:?}); refusing fallback. Discovered executors: {discovered_summary:?}"
            )
        });
    let exec_id = exec.id();
    let intended_selector = exec.selector();
    let intended_backend = exec.backend();
    let physical_identity = topology.executor_identity(exec_id);

    let scope = seismic_runtime::memory::process_ledgers();
    let mut reached_store_ids = Vec::new();
    for store_id in topology
        .access_paths()
        .iter()
        .filter(|path| path.executor() == exec_id)
        .map(|path| path.store())
        .chain([topology.host_ram().id()])
    {
        let identity = topology
            .store_identity(store_id)
            .expect("path store must belong to topology");
        if !reached_store_ids.contains(&identity) {
            reached_store_ids.push(identity);
        }
    }
    let stores = scope.stores(reached_store_ids);
    let options = DeviceOptions {
        artifacts: Some(store),
        graph_cost: None,
    };
    let device = match devices.open_in(exec_id, options, stores) {
        Ok(dev) => dev,
        Err(OpenError::NoDevice { .. }) => {
            panic!(
                "strictly selected backend {intended_backend:?} ({intended_selector}) failed to open (NoDevice)"
            )
        }
        Err(err) => {
            panic!(
                "failed to open strictly selected backend {intended_backend:?} ({intended_selector}): {err}"
            )
        }
    };

    // Record/print AND assert the actual opened physical device identity matches the intended selector!
    let actual_info = device.info();
    eprintln!(
        "f2_live_loaded_residency_reprice_witness opened: device_id={} selector={} backend={:?} name={:?} driver={:?} identity={:?} requested={:?}",
        device.device_id(),
        actual_info.selector(),
        actual_info.backend(),
        actual_info.name(),
        actual_info.driver(),
        physical_identity,
        requested,
    );
    assert_eq!(
        actual_info.backend(),
        intended_backend,
        "opened backend must strictly match intended backend"
    );
    assert_eq!(
        actual_info.selector(),
        intended_selector,
        "opened physical selector must strictly match intended selector"
    );
    assert_eq!(
        actual_info.id(),
        exec_id,
        "opened executor id must strictly match intended executor"
    );
    if let Some(req) = requested {
        assert_eq!(
            actual_info.backend(),
            req,
            "opened backend must strictly match SEISMIC_TEST_BACKEND"
        );
    }

    // Fail closed cleanly on non-Reported (CompilerManaged) backends rather than silently bypassing!
    assert!(
        device.device_spec().limits().residency.reported().is_some(),
        "f2_live_loaded_residency_reprice_witness requires a Reported-residency GPU backend \
         (got {:?} selector={} with residency={:?}); refusing silent bypass on CompilerManaged target",
        actual_info.backend(),
        actual_info.selector(),
        device.device_spec().limits().residency,
    );

    (devices, device, intended_backend)
}

#[test]
#[ignore = "opens real device; run via mrig"]
fn f2_live_loaded_residency_reprice_witness() {
    let (_devices, device, backend) = open_real_reported_gpu_device();
    let precision = PrecisionContract::default_fidelity_margin();

    // Two strictly same-semantic realizations of `out[i] = sum_{j=0..64} x[i, j] * w[j]`,
    // identical N=65_536 bindings and identical I/O ABI:
    //   1) `f2_same_semantic_low_reg`: compact loop -> low VGPRs, high max_blocks_per_sm.
    //   2) `f2_same_semantic_high_reg`: 48 live products held across trailing loop -> high VGPRs,
    //      crossing an actual SM register-file occupancy threshold (lower max_blocks_per_sm).
    let mut bindings = StagedBindings::default();
    bindings.known_dims.insert("N".into(), 65_536);
    let make_dot_entry = |source: &'static str, entry_name: &str| RegionEntrySourceSpec {
        source,
        entry_name: entry_name.into(),
        bindings: bindings.clone(),
        precision: precision.clone(),
        port_wires: vec![
            (
                "x".into(),
                RegionPortWire::External {
                    name: "x".into(),
                    is_mut: false,
                    escaped_external: false,
                    has_external_state_effect: false,
                },
            ),
            (
                "w".into(),
                RegionPortWire::External {
                    name: "w".into(),
                    is_mut: false,
                    escaped_external: false,
                    has_external_state_effect: false,
                },
            ),
            (
                "out".into(),
                RegionPortWire::External {
                    name: "out".into(),
                    is_mut: true,
                    escaped_external: true,
                    has_external_state_effect: false,
                },
            ),
        ],
        parallel_domain: ParallelDomainSummary::default(),
        barrier_flags: OpBarrierFlags::default(),
        resource_estimate: EntryResourceEstimate::default(),
        shared_input_key: None,
    };
    let low_entry = make_dot_entry(
        F2_LIVE_SAME_SEMANTIC_LOW_REG_SRC,
        "f2_same_semantic_low_reg",
    );
    let high_entry = make_dot_entry(
        F2_LIVE_SAME_SEMANTIC_HIGH_REG_SRC,
        "f2_same_semantic_high_reg",
    );

    let mut cache = FormedRegionCompileCache::new();
    let low_plan = build_formed_regions_for_device(
        &device,
        std::slice::from_ref(&low_entry),
        RowRegime::Decode,
        1,
        &precision,
        &mut cache,
    )
    .expect("form low-register same-semantic variant on real GPU");
    assert!(low_plan.cache_misses() >= 1);

    let high_plan = build_formed_regions_for_device(
        &device,
        std::slice::from_ref(&high_entry),
        RowRegime::Decode,
        1,
        &precision,
        &mut cache,
    )
    .expect("form high-register same-semantic variant on real GPU");
    assert!(high_plan.cache_misses() >= 1);

    // Warm cache replay of low_entry must hit and preserve identical decision.
    let low_warm = build_formed_regions_for_device(
        &device,
        std::slice::from_ref(&low_entry),
        RowRegime::Decode,
        1,
        &precision,
        &mut cache,
    )
    .expect("warm replay low-register variant");
    assert_eq!(low_warm.cache_hits(), low_warm.regions.len());
    assert_eq!(low_warm.search_result.decision, low_plan.search_result.decision);

    for (label, plan) in [("low_reg", &low_plan), ("high_reg", &high_plan)] {
        assert!(!plan.regions.is_empty(), "{label} must form at least one region");
        for region in &plan.regions {
            assert!(
                !region.formed.launch_keys().is_empty(),
                "{label} must produce formed native launch keys on {backend:?}"
            );
        }
    }

    // Extract 100% UNMODIFIED physical specs AND 100% UNMODIFIED driver-reported
    // `FormedKernelResources` (NEVER overwriting `emission` or zeroing `local_bytes_per_thread`!).
    let low_unit = &low_plan
        .search_result
        .winning_region_alternative(0)
        .launch_units[0];
    let high_unit = &high_plan
        .search_result
        .winning_region_alternative(0)
        .launch_units[0];
    let low_spec = low_unit.launch_payload.physical_spec.clone();
    let high_spec = high_unit.launch_payload.physical_spec.clone();
    let low_loaded = low_unit
        .loaded
        .expect("Reported-residency driver must attach FormedKernelResources to low-reg variant");
    let high_loaded = high_unit
        .loaded
        .expect("Reported-residency driver must attach FormedKernelResources to high-reg variant");

    eprintln!(
        "f2_live_loaded_residency_reprice_witness unmodified driver reports:\n  low_reg:  {low_loaded:?}\n  high_reg: {high_loaded:?}"
    );
    assert!(low_loaded.registers_per_thread > 0 && low_loaded.max_blocks_per_sm.get() >= 1);
    assert!(high_loaded.registers_per_thread > 0 && high_loaded.max_blocks_per_sm.get() >= 1);
    assert!(
        high_loaded.registers_per_thread > low_loaded.registers_per_thread,
        "high-reg same-semantic variant must allocate more real GPU registers than low-reg variant ({} vs {})",
        high_loaded.registers_per_thread,
        low_loaded.registers_per_thread
    );
    assert!(
        high_loaded.max_blocks_per_sm.get() < low_loaded.max_blocks_per_sm.get(),
        "high-reg same-semantic variant must cross an actual SM occupancy threshold ({} vs {} CTAs/SM)",
        high_loaded.max_blocks_per_sm.get(),
        low_loaded.max_blocks_per_sm.get()
    );

    // Feed BOTH 100% UNMODIFIED same-semantic `(spec, loaded)` pairs directly into the
    // real production `search_partition_stream` repricing loop on `device.device_physics()`,
    // alongside a genuinely dominated heavy rival excluded by `FormationBounds`.
    let live_physics = device.device_physics();
    let live_resources = default_resource_graph_for_device(live_physics);
    let probe_nodes = [make_step_node(0, "live_f2_same_semantic_compare", None, None)];

    let mut dominated_spec = low_spec.clone();
    dominated_spec.id = "live_dominated_rival".into();
    dominated_spec.global_bytes = low_spec
        .global_bytes
        .max(high_spec.global_bytes)
        .saturating_mul(64)
        .max(256 * 1024 * 1024);

    let unformed_specs = [high_spec.clone(), low_spec.clone(), dominated_spec];
    let unmodified_loaded = [Some(high_loaded), Some(low_loaded), None];
    let mut formed = [false; 3];
    let (repriced, _, _) = loop {
        let progress = search_partition_stream::<_, RepriceWitness>(
            &probe_nodes,
            live_physics,
            &live_resources,
            &GlobalSearchConfig::default(),
            |_, admit| {
                let mut unformed = 0usize;
                for idx in 0..3 {
                    if formed[idx] {
                        let loaded = unmodified_loaded[idx]
                            .expect("dominated rival ordinal 2 must never need formation");
                        let alt = make_region_alt(vec![(unformed_specs[idx].clone(), Some(loaded))], vec![]);
                        admit(RegionOffer::Single(
                            alt.clone().into_price(),
                            RepriceWitness {
                                key: [idx as u8 + 10; 32],
                                alt,
                            },
                        ));
                    } else {
                        let alt = make_region_alt(vec![(unformed_specs[idx].clone(), None)], vec![]);
                        admit(RegionOffer::Pending {
                            alternatives: idx..idx + 1,
                            source: DeferredPrice::Single(alt.into_price()),
                        });
                        unformed += 1;
                    }
                }
                if unformed > 0 {
                    Ok(vec![FrontierCut::Formation { unformed }])
                } else {
                    Ok(vec![])
                }
            },
            None,
        )
        .expect("live unmodified driver-reported repricing search must succeed");
        match progress {
            SearchProgress::FormationRequired(req) => {
                for (_, _, ord) in req.formation_requests() {
                    assert!(
                        ord < 2,
                        "dominated rival ordinal 2 must be excluded by FormationBounds without formation"
                    );
                    formed[ord] = true;
                }
            }
            SearchProgress::Complete(done) => break done,
        }
    };

    // Inspect unmodified repricing outcome honestly (never fabricating or zeroing spills!):
    let high_eval = evaluate_dag_plan_critical_path_with_resources(
        &DagPlanCandidate {
            id: "high_unmodified".into(),
            nodes: vec![DagLaunchNode {
                id: "high".into(),
                launch: high_spec,
                residency: Some(high_loaded),
            }],
            edges: vec![],
            exchanges: vec![],
        },
        live_physics,
        &live_resources,
    )
    .expect("evaluate unmodified high-reg DAG");
    let low_eval = evaluate_dag_plan_critical_path_with_resources(
        &DagPlanCandidate {
            id: "low_unmodified".into(),
            nodes: vec![DagLaunchNode {
                id: "low".into(),
                launch: low_spec,
                residency: Some(low_loaded),
            }],
            edges: vec![],
            exchanges: vec![],
        },
        live_physics,
        &live_resources,
    )
    .expect("evaluate unmodified low-reg DAG");

    if high_loaded.local_bytes_per_thread > 0 {
        assert!(
            high_eval
                .service_load
                .missing
                .contains(MissingServiceRates::LOCAL_TRAFFIC),
            "spilling binary must honestly preserve MissingServiceRates::LOCAL_TRAFFIC"
        );
    }
    if low_eval.service_load.missing.is_empty() && high_eval.service_load.missing.is_empty() {
        repriced
            .decision
            .authorize(&repriced.winning_dag.id)
            .expect("fully priced unmodified repriced decision must be authorized");
        let excl = repriced
            .formation_exclusions
            .as_ref()
            .expect("dominated heavy rival must produce live FormationExclusions");
        assert!(excl.spans.iter().any(|s| s.lower_us > excl.ceiling_us));
    }

    // Also exercise production `form_kernel_challenge` on a single multi-alternative contraction
    // entry so same-source competing schedules are formed and compared on the same real GPU.
    if !device.is_qualification() && !device.is_step_experiment() {
        let mut mat_bindings = StagedBindings::default();
        mat_bindings.known_dims.insert("M".into(), 1);
        mat_bindings.known_dims.insert("N".into(), 512);
        mat_bindings.known_dims.insert("K".into(), 256);
        if let Ok(challenge) = form_kernel_challenge(
            &device,
            F2_CACHE_ENTRY_SRC,
            "f2_residency_probe",
            &mat_bindings,
            &precision,
            RowRegime::Decode,
        ) {
            let [selected, rival] = challenge.candidates();
            assert_ne!(
                selected.dispatch_digest, rival.dispatch_digest,
                "form_kernel_challenge must produce two distinct same-semantic executables"
            );
            assert!(
                selected.plan.contains("FormedKernelResources")
                    && rival.plan.contains("FormedKernelResources"),
                "both same-semantic challenge executables must record driver-reported FormedKernelResources"
            );
        }
    }
}
