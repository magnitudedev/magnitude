use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU32;

use seismic_lang::types::DType;
use seismic_measure::links::{LinkCalibrationSource, ResolvedGroupLinkCurve};
use seismic_operand::{
    DeviceCapabilities, DevicePhysics, DeviceSpec, DialectVersionFloor, HardExecutionLimits,
    OnChipHierarchySpec, PhysicalIdentity, PhysicalService, ReportedResidency, SampledRate,
    StorageCapabilities, SubgroupContract, SubgroupOps,
};
use seismic_schedule::physics::ResourceGraph;
use seismic_schedule::planner::{
    evaluate_dag_plan_critical_path_with_resources, BarrierEmission, CandidateEligibility,
    DagCriticalPathCost, DagExchange, DagLaunchNode, DagMaterializationEdge, DagPlanCandidate,
    DecisionOutcome, EventDemand, FormedKernelResources, MissingServiceRates,
    PhysicalCandidateSpec, PlanObligation, TransferBytes, WorkgroupTraffic,
};
use seismic_schedule::planning::collective::{
    CollectiveBackend, CollectiveRealization, CollectiveTarget, CollectiveTransport, LinkCurve,
    TransportCurve,
};
use seismic_schedule::planning::partition::{
    search_optimal_partition_plan, search_optimal_partition_plan_with_resources, AlternativeId,
    GlobalPartitionSearchResult, GlobalSearchConfig, IdealTransitionObserver, OpBarrierFlags,
    PartitionError, RegionAlternative, RegionProposals, StepOpPortDesc, StepOperatorNode,
    WireGeometry,
};
use seismic_schedule::planning::providers::{
    ContinuationSignature, ContractMapPayload, EffectBarrierContract, ExecutableAlternative,
    ExecutionPhaseSpec, FrontierAlternative, TypedOpExecutionPayload,
};
use seismic_schedule::planning::region_compose::{
    EntryResourceEstimate, ParallelDomainSummary, RegionDispatchRegime, RegionValueId,
};
use seismic_schedule::scratch::LaunchLocalSmemLayout;
use seismic_topology::{BackendName, Identity};

/// Exact canonical identity of a complete partition plan: ordered list of
/// `(region_node_positions, launch_spec_id)` tuples covering `0..n`.
type PlanIdentity = Vec<(Vec<usize>, String)>;

fn fixture_device() -> DeviceSpec {
    DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0x86; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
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
            residency: seismic_operand::ResidencyLimits::Reported(ReportedResidency {
                max_ctas_per_sm: 8,
                max_warps_per_sm: 48,
                max_regs_per_thread: 255,
                max_regs_per_sm: 65_536,
                reg_alloc_granularity: 8,
            }),
            max_smem_bytes_per_cta: 64 * 1024,
            max_static_smem_bytes_per_cta: 64 * 1024,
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
                seismic_operand::MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::L2,
                    level_name: "l2".to_string(),
                    backing: seismic_operand::MemoryBackingKind::Dedicated,
                    capacity_bytes: Some(64 * 1024 * 1024),
                    shared_pool_id: None,
                },
                seismic_operand::MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Dram,
                    level_name: "dram".to_string(),
                    backing: seismic_operand::MemoryBackingKind::Dedicated,
                    capacity_bytes: None,
                    shared_pool_id: None,
                },
            ],
            ..Default::default()
        },
    )
    .expect("valid fixture device")
}

fn fixed_calibrated_physics() -> DevicePhysics {
    fixed_calibrated_physics_with_vec_rate(16_000.0)
}

fn fixed_calibrated_physics_with_vec_rate(vector_f32_gflops: f64) -> DevicePhysics {
    fixture_device()
        .calibrate_fixture(|service| {
            use PhysicalService::*;
            Ok(match service {
                DramRead => 100.0,
                L2Read => 300.0,
                VectorF32 => vector_f32_gflops,
                LoadStore | WorkgroupMemory => 300.0,
                WorkgroupBarrier | SubgroupBarrier | Launch | GpuScalar(_) | GpuGroup
                | GpuFmaStep | GpuFmaWave => 1.0,
                Matrix(_) | PackedIntDot(..) | CpuScalar(..) | CpuQ8(..) | CpuTileSession => {
                    unreachable!()
                }
            })
        })
        .expect("fixed calibrated physics")
}

fn sampled_calibrated_physics() -> DevicePhysics {
    fixture_device()
        .calibrate_sampled_fixture(|service| match service {
            PhysicalService::VectorF32 => SampledRate::new(8_000.0, 16_000.0, 32_000.0, 3),
            PhysicalService::DramRead => SampledRate::single(100.0),
            PhysicalService::L2Read
            | PhysicalService::LoadStore
            | PhysicalService::WorkgroupMemory => SampledRate::single(300.0),
            _ => SampledRate::single(1.0),
        })
        .expect("sampled calibrated physics")
}

fn make_port_with_bytes(name: &str, vid: Option<RegionValueId>, byte_size: u64) -> StepOpPortDesc {
    StepOpPortDesc {
        port_name: name.to_string(),
        value_id: vid,
        dtype: DType::F16,
        repr: seismic_lang::registry::representation("f16").expect("builtin f16 repr"),
        geometry: WireGeometry::dense_row(1024, DType::F16),
        byte_size,
        escaped_external: false,
        has_implicit_or_inverse_consumer: false,
        has_external_state_effect: false,
    }
}

fn make_port(name: &str, vid: Option<RegionValueId>) -> StepOpPortDesc {
    make_port_with_bytes(name, vid, 2048)
}

fn make_node(
    idx: usize,
    name: &str,
    in_vid: Option<RegionValueId>,
    out_vid: Option<RegionValueId>,
) -> StepOperatorNode {
    make_node_with_wire_bytes(idx, name, in_vid.map(|v| (v, 2048)), out_vid.map(|v| (v, 2048)))
}

fn make_node_with_wire_bytes(
    idx: usize,
    name: &str,
    in_wire: Option<(RegionValueId, u64)>,
    out_wire: Option<(RegionValueId, u64)>,
) -> StepOperatorNode {
    StepOperatorNode {
        node_idx: idx,
        entry_name: name.to_string(),
        bindings_signature: name.to_string(),
        regime: RegionDispatchRegime::Decode { batch_m: 1 },
        parallel_domain: ParallelDomainSummary {
            row_extent: Some("1".to_string()),
            col_extent: Some("1024".to_string()),
            row_owned_cta: true,
        },
        barrier_flags: OpBarrierFlags::default(),
        resource_estimate: EntryResourceEstimate {
            smem_bytes: 0,
            regs_per_thread: 32,
        },
        shared_input_key: None,
        inputs: in_wire
            .map(|(v, b)| vec![make_port_with_bytes("in", Some(v), b)])
            .unwrap_or_default(),
        outputs: out_wire
            .map(|(v, b)| vec![make_port_with_bytes("out", Some(v), b)])
            .unwrap_or_default(),
    }
}

fn default_loaded() -> FormedKernelResources {
    FormedKernelResources {
        emission: BarrierEmission::Generated(Default::default()),
        block_threads: 256,
        registers_per_thread: 32,
        local_bytes_per_thread: 0,
        static_shared_bytes: 0,
        dynamic_shared_bytes: 0,
        max_blocks_per_sm: NonZeroU32::new(4).unwrap(),
    }
}

fn make_loaded_alt(
    id: &str,
    ops: f64,
    global_bytes: u64,
    elig: CandidateEligibility,
    loaded: Option<FormedKernelResources>,
) -> RegionAlternative {
    let block_threads = loaded.map_or(256, |r| r.block_threads);
    let smem_bytes = loaded.map_or(0, FormedKernelResources::shared_bytes_per_block);
    let spec = PhysicalCandidateSpec {
        id: id.to_string(),
        block_threads,
        subgroup_width: 32,
        estimated_grid: [1, 1, 1],
        smem_bytes,
        regs_per_thread: loaded.map_or(32, |r| r.registers_per_thread),
        union_tax_extra_regs: 0,
        compute: seismic_schedule::planner::ComputeDemand::vector_fp32(ops),
        link_us: 0.0,
        global_bytes,
        l2_bytes: 0,
        repeated_read_bytes: 0,
        instruction_demand: Default::default(),
        workgroup_traffic: (smem_bytes > 0)
            .then(|| WorkgroupTraffic::StagedPerCta(u64::from(smem_bytes))),
        dynamic_barriers_per_cta: EventDemand::Exact(0),
        launch_count: 1,
    };
    let alt = ExecutableAlternative {
        payload: TypedOpExecutionPayload::ContractMap(ContractMapPayload::Map {
            vectorized: true,
            elems_per_thread: 4,
            block_threads,
            grid_strided: false,
        }),
        diagnostic_label: "s4_map",
        physical_spec: spec.clone(),
        phases: vec![ExecutionPhaseSpec::launch(0, "s4_map", spec)],
        local_temps: Vec::new(),
        selected_planes: Vec::new(),
        proof_obligations: Vec::new(),
        bind_requirements: Vec::new(),
        eligibility: elig.clone(),
    };
    let record = FrontierAlternative::new(
        alt,
        LaunchLocalSmemLayout::default(),
        Vec::new(),
        ContinuationSignature::global_row_major(None, 16, &elig),
        EffectBarrierContract::from_fences(&[], false, false),
        10.0,
    );
    let mut region = RegionAlternative::from_frontier_alternative(record);
    region.launch_units[0].loaded = loaded;
    region
}

fn make_collective_target(latency_us: f64) -> CollectiveTarget {
    let gpu = |tag: u8| Identity {
        physical: seismic_topology::PhysicalIdentity::Uuid([tag; 16]),
        backend: BackendName::Cuda,
        driver: "cuda 12080".into(),
    };
    CollectiveTarget::new(
        vec![gpu(1), gpu(2)],
        CollectiveBackend::Cuda {
            transport: CollectiveTransport::DirectP2p,
            staged_capacity: 0,
            lossy_wire: false,
        },
        ResolvedGroupLinkCurve {
            curve: LinkCurve::from_transports(
                vec![TransportCurve {
                    mechanism: CollectiveTransport::DirectP2p,
                    latency_us,
                    bandwidth_gb_s: 20.0,
                    deterministic_order: true,
                }],
                2,
            ),
            source: LinkCalibrationSource::MeasuredAuthorizedPairs,
            shared_contention_domains: Vec::new(),
        },
    )
    .expect("valid collective target")
}

fn make_exchange(target: &CollectiveTarget, bytes: u64) -> CollectiveRealization {
    target
        .allreduce_sum(bytes, true)
        .expect("allreduce frontier")
        .only()
        .expect("single direct p2p realization")
}

fn alt_spec_id(alt: &RegionAlternative) -> String {
    alt.launch_units[0].launch_payload.physical_spec.id.clone()
}

// ---------------------------------------------------------------------------
// Independent DAG Composer, Suffix Response Evaluator & Brute-Force Oracle
// (ZERO calls to `search_optimal_partition_plan*` anywhere in the oracle!)
// ---------------------------------------------------------------------------

/// Build a `DagPlanCandidate` directly from the underlying `RegionAlternative`
/// launch units, intra-region edges, inter-region precedence / wire
/// materialization edges, and exchanges.
///
/// Completely independent of `search_optimal_partition_plan*`.
fn compose_independent_dag(
    id: String,
    nodes: &[StepOperatorNode],
    predecessors: &[Vec<usize>],
    regions: &[(Vec<usize>, &RegionAlternative)],
) -> (DagPlanCandidate, Vec<(usize, usize)>) {
    let mut dag_nodes = Vec::new();
    let mut dag_edges = Vec::new();
    let mut dag_exchanges = Vec::new();
    let mut region_launch_ranges = Vec::with_capacity(regions.len());
    let mut region_sinks = Vec::with_capacity(regions.len());
    let mut region_roots = Vec::with_capacity(regions.len());
    let mut node_to_region = BTreeMap::new();

    for (r_idx, (positions, alt)) in regions.iter().enumerate() {
        for &p in positions {
            let prev = node_to_region.insert(p, r_idx);
            assert!(prev.is_none(), "overlapping regions in independent DAG composition");
        }
        let base = dag_nodes.len();
        for unit in &alt.launch_units {
            let mut spec = unit.launch_payload.physical_spec.clone();
            if let Some(loaded) = unit.loaded {
                assert_eq!(spec.block_threads, loaded.block_threads);
                spec.regs_per_thread = loaded.registers_per_thread;
                spec.union_tax_extra_regs = 0;
                spec.smem_bytes = loaded.shared_bytes_per_block();
            }
            dag_nodes.push(DagLaunchNode {
                id: spec.id.clone(),
                launch: spec,
                residency: unit.loaded,
            });
        }
        let end = dag_nodes.len();
        let count = end - base;
        let mut has_out = vec![false; count];
        let mut has_in = vec![false; count];
        for e in &alt.internal_edges {
            has_out[e.from] = true;
            has_in[e.to] = true;
            let mut shifted = DagMaterializationEdge::ordering(base + e.from, base + e.to);
            shifted.traffic = e.traffic;
            dag_edges.push(shifted);
        }
        let sinks: Vec<usize> = (0..count).filter(|&i| !has_out[i]).map(|i| base + i).collect();
        let roots: Vec<usize> = (0..count).filter(|&i| !has_in[i]).map(|i| base + i).collect();
        if let Some(ex) = &alt.exchange {
            dag_exchanges.push(DagExchange {
                producers: sinks.clone(),
                realization: ex.clone(),
            });
        }
        region_launch_ranges.push((base, end));
        region_sinks.push(sinks);
        region_roots.push(roots);
    }

    // Index every wire producer (`RegionValueId -> (producer_node_pos, byte_size)`).
    let mut wire_producers: BTreeMap<RegionValueId, (usize, u64)> = BTreeMap::new();
    for (pos, node) in nodes.iter().enumerate() {
        for out in &node.outputs {
            if let Some(vid) = out.value_id {
                wire_producers.insert(vid, (pos, out.byte_size));
            }
        }
    }

    // Collect ordered inter-region dependencies `(prod_r, cons_r) -> direct_wires`.
    let mut pair_wires: BTreeMap<(usize, usize), BTreeMap<RegionValueId, u64>> = BTreeMap::new();
    let mut pair_ordered: BTreeSet<(usize, usize)> = BTreeSet::new();

    for (cons_pos, preds) in predecessors.iter().enumerate() {
        let Some(&cons_r) = node_to_region.get(&cons_pos) else {
            continue;
        };
        for &pred_pos in preds {
            let Some(&prod_r) = node_to_region.get(&pred_pos) else {
                continue;
            };
            if prod_r != cons_r {
                assert!(prod_r < cons_r, "non-topological region order {prod_r} -> {cons_r}");
                pair_ordered.insert((prod_r, cons_r));
            }
        }
    }
    for (cons_pos, node) in nodes.iter().enumerate() {
        let Some(&cons_r) = node_to_region.get(&cons_pos) else {
            continue;
        };
        for inp in &node.inputs {
            if let Some(vid) = inp.value_id {
                if let Some(&(prod_pos, byte_size)) = wire_producers.get(&vid) {
                    if let Some(&prod_r) = node_to_region.get(&prod_pos) {
                        if prod_r != cons_r {
                            assert!(prod_r < cons_r, "non-topological wire {prod_r} -> {cons_r}");
                            pair_ordered.insert((prod_r, cons_r));
                            pair_wires
                                .entry((prod_r, cons_r))
                                .or_default()
                                .insert(vid, byte_size);
                        }
                    }
                }
            }
        }
    }

    // Charge each wire's write once (on its first consuming region) and read once
    // per consuming region; wires entirely inside one multi-node region incur 0 bytes.
    let mut published_wires: BTreeSet<(usize, RegionValueId)> = BTreeSet::new();
    for (prod_r, cons_r) in pair_ordered {
        let mut traffic_global = 0u64;
        if let Some(wires) = pair_wires.get(&(prod_r, cons_r)) {
            for (&vid, &byte_size) in wires {
                traffic_global += byte_size; // consumer read
                if published_wires.insert((prod_r, vid)) {
                    traffic_global += byte_size; // producer write (charged once)
                }
            }
        }
        let mut first_edge = true;
        for &u in &region_sinks[prod_r] {
            for &v in &region_roots[cons_r] {
                let mut edge = DagMaterializationEdge::ordering(u, v);
                if first_edge {
                    edge.traffic = TransferBytes {
                        global: traffic_global,
                        l2: 0,
                    };
                    first_edge = false;
                }
                dag_edges.push(edge);
            }
        }
    }

    (
        DagPlanCandidate {
            id,
            exchanges: dag_exchanges,
            nodes: dag_nodes,
            edges: dag_edges,
        },
        region_launch_ranges,
    )
}

/// Independent suffix response evaluation directly from the underlying
/// `DagLaunchNode`s & `evaluate_dag_plan_critical_path_with_resources`
/// (NEVER calls `search_optimal_partition_plan*`).
struct IndependentSuffixResponse {
    suffix_only_cost: DagCriticalPathCost,
    composed_cost: DagCriticalPathCost,
}

fn evaluate_suffix_response_independently(
    nodes: &[StepOperatorNode],
    predecessors: &[Vec<usize>],
    physics: &DevicePhysics,
    resources: &ResourceGraph,
    prefix: &[(Vec<usize>, &RegionAlternative)],
    suffix: &[(Vec<usize>, &RegionAlternative)],
) -> IndependentSuffixResponse {
    let (suffix_dag, _) = compose_independent_dag(
        "independent_suffix_only".into(),
        nodes,
        predecessors,
        suffix,
    );
    let suffix_only_cost =
        evaluate_dag_plan_critical_path_with_resources(&suffix_dag, physics, resources)
            .expect("independent suffix-only DAG must evaluate");

    let mut full = Vec::with_capacity(prefix.len() + suffix.len());
    full.extend_from_slice(prefix);
    full.extend_from_slice(suffix);
    let (full_dag, _) = compose_independent_dag(
        "independent_prefix_plus_suffix".into(),
        nodes,
        predecessors,
        &full,
    );
    let composed_cost =
        evaluate_dag_plan_critical_path_with_resources(&full_dag, physics, resources)
            .expect("independent composed prefix+suffix DAG must evaluate");

    IndependentSuffixResponse {
        suffix_only_cost,
        composed_cost,
    }
}

/// Result of an independent exhaustive brute-force partition enumeration over
/// BOTH singleton AND multi-node fused offers (ZERO calls to
/// `search_optimal_partition_plan*`).
struct BruteForceOracleResult {
    optimal_wall_us: f64,
    tied_identities: BTreeSet<PlanIdentity>,
    all_plan_walls: BTreeMap<PlanIdentity, f64>,
}

fn enumerate_contiguous_partitions(
    n: usize,
    start: usize,
    offers: &BTreeMap<Vec<usize>, Vec<RegionAlternative>>,
    current: &mut Vec<Vec<usize>>,
    out: &mut Vec<Vec<Vec<usize>>>,
) {
    if start == n {
        out.push(current.clone());
        return;
    }
    for end in (start + 1)..=n {
        let span: Vec<usize> = (start..end).collect();
        if offers.get(&span).is_some_and(|v| !v.is_empty()) {
            current.push(span);
            enumerate_contiguous_partitions(n, end, offers, current, out);
            current.pop();
        }
    }
}

fn brute_force_partition_oracle(
    nodes: &[StepOperatorNode],
    predecessors: &[Vec<usize>],
    physics: &DevicePhysics,
    resources: &ResourceGraph,
    offers: &BTreeMap<Vec<usize>, Vec<RegionAlternative>>,
) -> BruteForceOracleResult {
    let mut partitions = Vec::new();
    enumerate_contiguous_partitions(nodes.len(), 0, offers, &mut Vec::new(), &mut partitions);
    assert!(
        !partitions.is_empty(),
        "brute-force oracle requires at least one legal partition"
    );

    let mut all_plan_walls = BTreeMap::new();
    let mut optimal_wall_us = f64::INFINITY;
    let mut tied_identities = BTreeSet::new();

    for partition in partitions {
        let k = partition.len();
        let mut indices = vec![0usize; k];
        loop {
            let chosen: Vec<(Vec<usize>, &RegionAlternative)> = partition
                .iter()
                .enumerate()
                .map(|(i, span)| (span.clone(), &offers[span][indices[i]]))
                .collect();
            let identity: PlanIdentity = chosen
                .iter()
                .map(|(span, alt)| (span.clone(), alt_spec_id(alt)))
                .collect();
            let (dag, _) = compose_independent_dag(
                format!("oracle_{}", all_plan_walls.len()),
                nodes,
                predecessors,
                &chosen,
            );
            let cost = evaluate_dag_plan_critical_path_with_resources(&dag, physics, resources)
                .expect("independent brute-force DAG must evaluate");
            let wall = cost
                .predicted_us()
                .expect("independent brute-force DAG must be priced");

            let prev = all_plan_walls.insert(identity.clone(), wall);
            assert!(prev.is_none(), "duplicate plan identity {identity:?} in oracle");

            if wall < optimal_wall_us {
                optimal_wall_us = wall;
                tied_identities.clear();
                tied_identities.insert(identity);
            } else if wall == optimal_wall_us {
                tied_identities.insert(identity);
            }

            let Some(pos) = (0..k)
                .rev()
                .find(|&i| indices[i] + 1 < offers[&partition[i]].len())
            else {
                break;
            };
            indices[pos] += 1;
            indices[pos + 1..].fill(0);
        }
    }

    BruteForceOracleResult {
        optimal_wall_us,
        tied_identities,
        all_plan_walls,
    }
}

/// Evaluate every legal plan across explicit `(fast, nominal, slow)` physics
/// endpoints using ONLY `evaluate_dag_plan_critical_path_with_resources`
/// (ZERO calls to `search_optimal_partition_plan*`).
fn brute_force_sampled_interval_oracle(
    nodes: &[StepOperatorNode],
    predecessors: &[Vec<usize>],
    fast_physics: &DevicePhysics,
    nominal_physics: &DevicePhysics,
    slow_physics: &DevicePhysics,
    offers: &BTreeMap<Vec<usize>, Vec<RegionAlternative>>,
) -> (BruteForceOracleResult, BTreeMap<PlanIdentity, (f64, f64, f64)>) {
    let fast_res = ResourceGraph::from_physics(fast_physics);
    let nom_res = ResourceGraph::from_physics(nominal_physics);
    let slow_res = ResourceGraph::from_physics(slow_physics);

    let fast = brute_force_partition_oracle(nodes, predecessors, fast_physics, &fast_res, offers);
    let nominal =
        brute_force_partition_oracle(nodes, predecessors, nominal_physics, &nom_res, offers);
    let slow = brute_force_partition_oracle(nodes, predecessors, slow_physics, &slow_res, offers);

    let mut intervals = BTreeMap::new();
    for (id, &nom_w) in &nominal.all_plan_walls {
        let f_w = fast.all_plan_walls[id];
        let s_w = slow.all_plan_walls[id];
        assert!(f_w <= nom_w && nom_w <= s_w, "non-monotone sampled interval for {id:?}");
        intervals.insert(id.clone(), (f_w, nom_w, s_w));
    }
    (nominal, intervals)
}

// ---------------------------------------------------------------------------
// Exact PlanMinima ID Decoder -> Canonical `BTreeSet<PlanIdentity>`
// (Zero use of `opt_wall_us`: decodes purely from production arena, observer,
//  and structural DP prefix order, then cross-checks against observer & winner!)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct IndependentPrefixState {
    regions: Vec<Vec<usize>>,
    alt_ids: Vec<usize>,
    nominal_cost: DagCriticalPathCost,
    fast_cost: Option<DagCriticalPathCost>,
    slow_cost: Option<DagCriticalPathCost>,
    live_readiness_nom: Vec<f64>,
    live_readiness_fast: Vec<f64>,
    live_readiness_slow: Vec<f64>,
    exchanges: Vec<DagExchange>,
    shape_keys: Vec<CandidateEligibility>,
    loaded_revs: Vec<Option<FormedKernelResources>>,
    launches_sig: Vec<DagLaunchNode>,
    edges_sig: Vec<DagMaterializationEdge>,
}

fn live_producer_readiness(
    nodes: &[StepOperatorNode],
    predecessors: &[Vec<usize>],
    regions: &[Vec<usize>],
    ranges: &[(usize, usize)],
    cost: &DagCriticalPathCost,
) -> Vec<f64> {
    let covered: BTreeSet<usize> = regions.iter().flat_map(|r| r.iter().copied()).collect();
    let mut node_to_r = BTreeMap::new();
    for (r_idx, r) in regions.iter().enumerate() {
        for &p in r {
            node_to_r.insert(p, r_idx);
        }
    }
    let mut live_regions = BTreeSet::new();
    for (cons_pos, preds) in predecessors.iter().enumerate() {
        if covered.contains(&cons_pos) {
            continue;
        }
        for &pred_pos in preds {
            if let Some(&r_idx) = node_to_r.get(&pred_pos) {
                live_regions.insert(r_idx);
            }
        }
    }
    for (prod_pos, node) in nodes.iter().enumerate() {
        let Some(&prod_r) = node_to_r.get(&prod_pos) else {
            continue;
        };
        for out in &node.outputs {
            if let Some(vid) = out.value_id {
                let has_outside_consumer = nodes.iter().enumerate().any(|(c_pos, c_node)| {
                    !covered.contains(&c_pos)
                        && c_node.inputs.iter().any(|inp| inp.value_id == Some(vid))
                });
                if has_outside_consumer {
                    live_regions.insert(prod_r);
                }
            }
        }
    }
    live_regions
        .into_iter()
        .map(|r_idx| {
            let (lo, hi) = ranges[r_idx];
            cost.earliest_finish_us[lo..hi]
                .iter()
                .copied()
                .fold(0.0_f64, f64::max)
        })
        .collect()
}

fn service_load_no_greater(
    a: &seismic_schedule::planner::DeviceServiceLoad,
    b: &seismic_schedule::planner::DeviceServiceLoad,
) -> bool {
    a.dram_us <= b.dram_us
        && a.l2_us <= b.l2_us
        && a.smem_us <= b.smem_us
        && a.lsu_us <= b.lsu_us
        && a.vector_fp32_us <= b.vector_fp32_us
        && a.matrix_fp_us <= b.matrix_fp_us
        && a.matrix_s8_us <= b.matrix_s8_us
        && a.scalar_us <= b.scalar_us
        && a.working_set_us <= b.working_set_us
}

fn cost_dominates(
    a: &DagCriticalPathCost,
    a_ready: &[f64],
    b: &DagCriticalPathCost,
    b_ready: &[f64],
) -> bool {
    a.critical_path_us <= b.critical_path_us
        && a.total_work_us <= b.total_work_us
        && service_load_no_greater(&a.service_load, &b.service_load)
        && a_ready.len() == b_ready.len()
        && a_ready.iter().zip(b_ready).all(|(x, y)| x <= y)
}

fn independent_prefix_dominates(a: &IndependentPrefixState, b: &IndependentPrefixState) -> bool {
    if a.exchanges != b.exchanges
        || a.shape_keys != b.shape_keys
        || a.loaded_revs != b.loaded_revs
        || a.nominal_cost.service_load.varies != b.nominal_cost.service_load.varies
    {
        return false;
    }
    if !cost_dominates(
        &a.nominal_cost,
        &a.live_readiness_nom,
        &b.nominal_cost,
        &b.live_readiness_nom,
    ) {
        return false;
    }
    if !a.nominal_cost.service_load.varies {
        return true;
    }
    let identical = a.edges_sig == b.edges_sig
        && a.exchanges == b.exchanges
        && a.launches_sig.len() == b.launches_sig.len()
        && a.launches_sig
            .iter()
            .zip(&b.launches_sig)
            .all(|(x, y)| x.launch == y.launch && x.residency == y.residency);
    if identical {
        return true;
    }
    match (&a.slow_cost, &b.fast_cost) {
        (Some(slow_a), Some(fast_b)) => {
            cost_dominates(slow_a, &a.live_readiness_slow, fast_b, &b.live_readiness_fast)
        }
        _ => false,
    }
}

/// Reconstruct the exact surviving prefix frontier `dp[cut]` (`1..n`) using ONLY
/// independent `evaluate_dag_plan_critical_path_with_resources` evaluations in
/// production's exact admission order, then cross-check against production's
/// `IdealTransitionObserver` and `winning_dag`.
#[allow(clippy::too_many_arguments)]
fn reconstruct_dp_frontiers_for_decoder(
    nodes: &[StepOperatorNode],
    predecessors: &[Vec<usize>],
    physics: &DevicePhysics,
    resources: &ResourceGraph,
    sampled_endpoints: Option<(&DevicePhysics, &DevicePhysics)>,
    proposals_in_order: &[(Vec<usize>, Vec<usize>)],
    arena: &seismic_schedule::planning::partition::AlternativeArena,
) -> Vec<Vec<IndependentPrefixState>> {
    let n = nodes.len();
    let fast_res = sampled_endpoints.map(|(f, _)| ResourceGraph::from_physics(f));
    let slow_res = sampled_endpoints.map(|(_, s)| ResourceGraph::from_physics(s));

    let mut dp: Vec<Vec<IndependentPrefixState>> = vec![Vec::new(); n];
    for cut in 1..n {
        let mut candidates = Vec::new();
        for (span, alt_ids) in proposals_in_order {
            let start = span[0];
            if start + span.len() != cut {
                continue;
            }
            let parent_count = if start == 0 { 1 } else { dp[start].len() };
            for sidx in 0..parent_count {
                let parent = (start > 0).then(|| &dp[start][sidx]);
                for &alt_id in alt_ids {
                    let mut regions = parent.map_or_else(Vec::new, |p| p.regions.clone());
                    regions.push(span.clone());
                    let mut chosen_ids = parent.map_or_else(Vec::new, |p| p.alt_ids.clone());
                    chosen_ids.push(alt_id);

                    let chosen_refs: Vec<(Vec<usize>, &RegionAlternative)> = regions
                        .iter()
                        .zip(&chosen_ids)
                        .map(|(r, &aid)| (r.clone(), arena.get(AlternativeId(aid))))
                        .collect();
                    let (dag, ranges) = compose_independent_dag(
                        format!("dp_cut{cut}_{}", candidates.len()),
                        nodes,
                        predecessors,
                        &chosen_refs,
                    );
                    let nominal_cost = evaluate_dag_plan_critical_path_with_resources(
                        &dag, physics, resources,
                    )
                    .expect("prefix DAG must evaluate");
                    let live_readiness_nom =
                        live_producer_readiness(nodes, predecessors, &regions, &ranges, &nominal_cost);

                    let (fast_cost, live_readiness_fast, slow_cost, live_readiness_slow) =
                        if let (Some((f_phys, s_phys)), Some(f_r), Some(s_r)) =
                            (sampled_endpoints, fast_res.as_ref(), slow_res.as_ref())
                        {
                            let fc = evaluate_dag_plan_critical_path_with_resources(&dag, f_phys, f_r)
                                .expect("fast prefix DAG");
                            let sc = evaluate_dag_plan_critical_path_with_resources(&dag, s_phys, s_r)
                                .expect("slow prefix DAG");
                            let fr = live_producer_readiness(nodes, predecessors, &regions, &ranges, &fc);
                            let sr = live_producer_readiness(nodes, predecessors, &regions, &ranges, &sc);
                            (Some(fc), fr, Some(sc), sr)
                        } else {
                            (None, Vec::new(), None, Vec::new())
                        };

                    let shape_keys: Vec<CandidateEligibility> = chosen_refs
                        .iter()
                        .map(|(_, a)| a.alternative.eligibility.clone())
                        .collect();
                    let loaded_revs: Vec<Option<FormedKernelResources>> = chosen_refs
                        .iter()
                        .flat_map(|(_, a)| a.launch_units.iter().map(|u| u.loaded))
                        .collect();

                    candidates.push(IndependentPrefixState {
                        regions,
                        alt_ids: chosen_ids,
                        nominal_cost,
                        fast_cost,
                        slow_cost,
                        live_readiness_nom,
                        live_readiness_fast,
                        live_readiness_slow,
                        exchanges: dag.exchanges.clone(),
                        shape_keys,
                        loaded_revs,
                        launches_sig: dag.nodes.clone(),
                        edges_sig: dag.edges.clone(),
                    });
                }
            }
        }
        // Apply exact Pareto dominance retention in generation order.
        let mut frontier: Vec<usize> = Vec::new();
        for i in 0..candidates.len() {
            if !frontier
                .iter()
                .any(|&j| independent_prefix_dominates(&candidates[j], &candidates[i]))
            {
                frontier.retain(|&j| !independent_prefix_dominates(&candidates[i], &candidates[j]));
                frontier.push(i);
            }
        }
        frontier.sort_unstable();
        dp[cut] = frontier.into_iter().map(|i| candidates[i].clone()).collect();
    }
    dp
}

struct ParsedMinimaId {
    sidx: usize,
    start: usize,
    last_alt: usize,
    replay_alts: Option<Vec<usize>>,
    twin_alts: Option<Vec<usize>>,
}

fn parse_minima_id(raw: &str) -> ParsedMinimaId {
    let (base, twin_alts) = match raw.split_once('~') {
        Some((b, t)) => {
            let twins: Vec<usize> = t
                .split('.')
                .map(|part| part.parse::<usize>().expect("valid twin AlternativeId"))
                .collect();
            (b, Some(twins))
        }
        None => (raw, None),
    };
    let (coord_part, replay_alts) = match base.split_once("_d") {
        Some((c, rest)) => {
            let alts: Vec<usize> = rest
                .split("_d")
                .map(|part| part.parse::<usize>().expect("valid replay AlternativeId"))
                .collect();
            (c, Some(alts))
        }
        None => (base, None),
    };
    let parts: Vec<&str> = coord_part.split('_').collect();
    assert_eq!(
        parts.len(),
        5,
        "unexpected PlanCoordinate format in minima ID: {raw}"
    );
    let sidx = parts[1]
        .strip_prefix('s')
        .expect("s{sidx}")
        .parse::<usize>()
        .expect("sidx usize");
    let start = parts[2]
        .strip_prefix("from")
        .expect("from{start}")
        .parse::<usize>()
        .expect("start usize");
    let last_alt = parts[3]
        .strip_prefix('a')
        .expect("a{alt}")
        .parse::<usize>()
        .expect("alt usize");
    ParsedMinimaId {
        sidx,
        start,
        last_alt,
        replay_alts,
        twin_alts,
    }
}

/// Run production `search_optimal_partition_plan_with_resources`, decode EVERY
/// member of `DecisionOutcome::{Priced, Observed}.minima` into its exact
/// `PlanIdentity = Vec<(Vec<usize>, String)>`, and verify FULL `BTreeSet`
/// identity equality against the independent brute-force oracle.
fn run_and_verify_exact_s4_differential(
    label: &str,
    nodes: &[StepOperatorNode],
    predecessors: &[Vec<usize>],
    physics: &DevicePhysics,
    sampled_endpoints: Option<(&DevicePhysics, &DevicePhysics)>,
    offers: &BTreeMap<Vec<usize>, Vec<RegionAlternative>>,
) -> (GlobalPartitionSearchResult, BruteForceOracleResult, BTreeSet<PlanIdentity>) {
    let resources = ResourceGraph::from_physics(physics);
    let oracle = brute_force_partition_oracle(nodes, predecessors, physics, &resources, offers);

    // Record exact proposal spans in admission order and every terminal transition
    // from production's `IdealTransitionObserver`.
    let spec_to_span: BTreeMap<String, Vec<usize>> = offers
        .iter()
        .flat_map(|(span, alts)| alts.iter().map(move |a| (alt_spec_id(a), span.clone())))
        .collect();
    let terminal_transitions: RefCell<Vec<(Vec<usize>, Vec<usize>, Vec<Vec<usize>>)>> =
        RefCell::new(Vec::new());

    let observer_fn = |tr: seismic_schedule::planning::partition::ProductionIdealTransition| {
        if tr.to_ideal.len() == nodes.len() {
            terminal_transitions
                .borrow_mut()
                .push((tr.from_ideal, tr.group, tr.prefix_regions));
        }
    };

    let (result, _) = search_optimal_partition_plan_with_resources(
        nodes,
        physics,
        &resources,
        &GlobalSearchConfig {
            predecessors: Some(predecessors),
            transition_observer: Some(IdealTransitionObserver(&observer_fn)),
            ..Default::default()
        },
        |ctx| {
            let span = ctx.node_positions.to_vec();
            let alts = offers.get(&span).cloned().unwrap_or_default();
            Ok(RegionProposals::from(
                alts.into_iter().map(|a| (a, ())).collect::<Vec<_>>(),
            ))
        },
    )
    .expect("production search_optimal_partition_plan_with_resources must succeed");

    // Map every `AlternativeId` in production's arena to `(region_positions, spec_id)`.
    let mut alt_id_to_info: BTreeMap<usize, (Vec<usize>, String)> = BTreeMap::new();
    let mut proposals_in_order: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();
    for (aid, alt) in result.arena.iter() {
        let spec_id = alt_spec_id(alt);
        let span = spec_to_span
            .get(&spec_id)
            .expect("arena alternative must come from offered set")
            .clone();
        alt_id_to_info.insert(aid.0, (span.clone(), spec_id));
        if let Some(last) = proposals_in_order.last_mut().filter(|(s, _)| *s == span) {
            last.1.push(aid.0);
        } else {
            proposals_in_order.push((span, vec![aid.0]));
        }
    }

    // Reconstruct exact surviving prefix frontiers independently and cross-check
    // every terminal `(from_ideal, group, sidx)` against production's observer!
    let dp_frontiers = reconstruct_dp_frontiers_for_decoder(
        nodes,
        predecessors,
        physics,
        &resources,
        sampled_endpoints,
        &proposals_in_order,
        &result.arena,
    );
    {
        let obs = terminal_transitions.borrow();
        let mut grouped: BTreeMap<(Vec<usize>, Vec<usize>), Vec<Vec<Vec<usize>>>> = BTreeMap::new();
        for (from_ideal, group, prefix_regions) in obs.iter() {
            grouped
                .entry((from_ideal.clone(), group.clone()))
                .or_default()
                .push(prefix_regions.clone());
        }
        for ((from_ideal, group), seen) in grouped {
            let group_alt_count = offers[&group].len();
            assert_eq!(
                seen.len() % group_alt_count,
                0,
                "{label}: terminal observer count must be multiple of group alt count"
            );
            let observed_sidx_count = seen.len() / group_alt_count;
            let start = from_ideal.len();
            let expected_sidx_count = if start == 0 { 1 } else { dp_frontiers[start].len() };
            assert_eq!(
                observed_sidx_count, expected_sidx_count,
                "{label}: dp[{start}] surviving frontier size mismatch with production observer"
            );
            if start > 0 {
                for sidx in 0..observed_sidx_count {
                    let observed_regions = &seen[sidx * group_alt_count];
                    let mut expected_regions = dp_frontiers[start][sidx].regions.clone();
                    expected_regions.push(group.clone());
                    assert_eq!(
                        observed_regions, &expected_regions,
                        "{label}: dp[{start}][{sidx}] region structure mismatch with observer"
                    );
                }
            }
        }
    }

    let (actual_wall_us, minima) = match result.decision.outcome() {
        DecisionOutcome::Priced { minima, wall_us } => (*wall_us, minima),
        DecisionOutcome::Observed {
            nominal_us, minima, ..
        } => (*nominal_us, minima),
        other => panic!("{label}: expected Priced or Observed outcome, got {other:?}"),
    };
    assert_eq!(
        actual_wall_us, oracle.optimal_wall_us,
        "{label}: optimum wall mismatch vs independent brute-force oracle"
    );

    let mut raw_ids = BTreeSet::new();
    let mut decoded_identities = BTreeSet::new();

    for raw_id in minima.iter() {
        assert!(
            raw_ids.insert(raw_id.clone()),
            "{label}: duplicate raw ID `{raw_id}` in minima"
        );
        result
            .decision
            .authorize(&raw_id)
            .unwrap_or_else(|e| panic!("{label}: minimum `{raw_id}` failed authorize: {e}"));

        let parsed = parse_minima_id(&raw_id);
        let mut alt_ids: Vec<usize> = if let Some(replay) = parsed.replay_alts {
            replay
        } else if parsed.start == 0 {
            vec![parsed.last_alt]
        } else {
            let mut ids = dp_frontiers[parsed.start][parsed.sidx].alt_ids.clone();
            ids.push(parsed.last_alt);
            ids
        };

        if let Some(twins) = parsed.twin_alts {
            for twin_aid in twins {
                let (twin_span, _) = &alt_id_to_info[&twin_aid];
                let slot_idx = alt_ids
                    .iter()
                    .position(|aid| &alt_id_to_info[aid].0 == twin_span)
                    .unwrap_or_else(|| {
                        panic!(
                            "{label}: twin AlternativeId({twin_aid}) span {twin_span:?} not found in base {alt_ids:?} for `{raw_id}`"
                        )
                    });
                alt_ids[slot_idx] = twin_aid;
            }
        }

        // Cross-check winning_dag identity directly against `result.chosen_alternatives`.
        if raw_id == result.winning_dag.id {
            let chosen_raw: Vec<usize> = result.chosen_alternatives.iter().map(|a| a.0).collect();
            assert_eq!(
                alt_ids, chosen_raw,
                "{label}: decoded winning_dag identity mismatch with result.chosen_alternatives"
            );
        }

        let identity: PlanIdentity = alt_ids
            .iter()
            .map(|aid| alt_id_to_info[aid].clone())
            .collect();
        assert!(
            decoded_identities.insert(identity.clone()),
            "{label}: duplicate decoded identity {identity:?} from raw ID `{raw_id}`"
        );
    }

    assert_eq!(
        minima.checked_len(),
        Some(raw_ids.len()),
        "{label}: checked_len mismatch with minima.iter() count"
    );
    assert_eq!(
        decoded_identities, oracle.tied_identities,
        "{label}: EXACT tied identity-set mismatch between production minima and independent brute-force oracle"
    );

    let winner_identity: PlanIdentity = result
        .chosen_alternatives
        .iter()
        .map(|aid| alt_id_to_info[&aid.0].clone())
        .collect();
    assert!(
        oracle.tied_identities.contains(&winner_identity),
        "{label}: winning plan {winner_identity:?} not in oracle tied identity set"
    );

    (result, oracle, decoded_identities)
}

#[test]
fn dag_index_rejects_duplicate_producer_value_id() {
    let physics = fixed_calibrated_physics();
    let dup = RegionValueId(42);
    // Case 1: two distinct entries declare the same produced RegionValueId.
    let nodes = [
        make_node(0, "prod_a", None, Some(dup)),
        make_node(1, "prod_b", None, Some(dup)),
    ];
    let err = search_optimal_partition_plan(
        &nodes,
        &physics,
        &GlobalSearchConfig::default(),
        |_| {
            vec![make_loaded_alt(
                "k",
                16e6,
                0,
                CandidateEligibility::generic(),
                Some(default_loaded()),
            )]
        },
    )
    .expect_err("duplicate producer RegionValueId across entries must fail");
    assert!(
        matches!(&err, PartitionError::InvalidProposal { detail } if detail.contains("duplicate producer")),
        "expected InvalidProposal for duplicate producer, got {err:?}"
    );

    // Case 2: one entry declares two outputs with the same RegionValueId.
    let mut single = make_node(0, "self_dup", None, Some(dup));
    single.outputs.push(make_port("out2", Some(dup)));
    let err = search_optimal_partition_plan(
        &[single],
        &physics,
        &GlobalSearchConfig::default(),
        |_| {
            vec![make_loaded_alt(
                "k",
                16e6,
                0,
                CandidateEligibility::generic(),
                Some(default_loaded()),
            )]
        },
    )
    .expect_err("duplicate producer RegionValueId on one entry must fail");
    assert!(
        matches!(&err, PartitionError::InvalidProposal { detail } if detail.contains("duplicate producer")),
        "expected InvalidProposal for duplicate producer on one entry, got {err:?}"
    );
}

#[test]
fn s4_differential_ties_and_hidden_savings_match_unpruned_enumeration() {
    let physics = fixed_calibrated_physics();
    let nodes = [
        make_node(0, "p0", None, None),
        make_node(1, "p1", None, None),
        make_node(2, "suffix", None, None),
    ];
    for (label, order, suffix_choices) in [
        (
            "parallel_dram_hides_compute_ties",
            vec![vec![], vec![0], vec![]],
            vec![
                make_loaded_alt(
                    "s_dram",
                    0.0,
                    1_000_000,
                    CandidateEligibility::generic(),
                    Some(default_loaded()),
                ),
                make_loaded_alt(
                    "s_dram_twin",
                    0.0,
                    1_000_000,
                    CandidateEligibility::generic(),
                    Some(default_loaded()),
                ),
            ],
        ),
        (
            "serial_breaks_strict_saving",
            vec![vec![], vec![0], vec![1]],
            vec![
                make_loaded_alt(
                    "s_serial",
                    16e6,
                    0,
                    CandidateEligibility::generic(),
                    Some(default_loaded()),
                ),
                make_loaded_alt(
                    "s_serial_slow",
                    32e6,
                    0,
                    CandidateEligibility::generic(),
                    Some(default_loaded()),
                ),
            ],
        ),
    ] {
        let mut offers = BTreeMap::new();
        offers.insert(
            vec![0],
            vec![
                make_loaded_alt("a0", 16e6, 0, CandidateEligibility::generic(), Some(default_loaded())),
                make_loaded_alt("a1_twin", 16e6, 0, CandidateEligibility::generic(), Some(default_loaded())),
                make_loaded_alt("a2_slower", 32e6, 0, CandidateEligibility::generic(), Some(default_loaded())),
            ],
        );
        offers.insert(
            vec![1],
            vec![
                make_loaded_alt("b0", 16e6, 0, CandidateEligibility::generic(), Some(default_loaded())),
                make_loaded_alt("b1_slower", 48e6, 0, CandidateEligibility::generic(), Some(default_loaded())),
            ],
        );
        offers.insert(vec![2], suffix_choices);

        let (result, oracle, decoded) = run_and_verify_exact_s4_differential(
            label, &nodes, &order, &physics, None, &offers,
        );
        assert!(
            result.stats.states_dominance_pruned > 0,
            "{label}: expected suffix dominance pruning to fire"
        );
        assert_eq!(decoded, oracle.tied_identities);
    }
}

#[test]
fn s4_differential_unknown_and_missing_costs_preserve_all_obligations() {
    let physics = fixed_calibrated_physics();
    let nodes = [
        make_node(0, "prefix", None, None),
        make_node(1, "mid", None, None),
        make_node(2, "tail", None, None),
    ];
    let order = [vec![], vec![0], vec![1]];

    let mut sym =
        make_loaded_alt("sym", 16e6, 0, CandidateEligibility::generic(), Some(default_loaded()));
    sym.launch_units[0]
        .launch_payload
        .physical_spec
        .mark_symbolic();
    let mut mov =
        make_loaded_alt("mov", 24e6, 0, CandidateEligibility::generic(), Some(default_loaded()));
    mov.launch_units[0]
        .launch_payload
        .physical_spec
        .instruction_demand
        .unresolved |= MissingServiceRates::MOVEMENT_ACCESS;
    let known = make_loaded_alt(
        "known",
        16e6,
        0,
        CandidateEligibility::generic(),
        Some(default_loaded()),
    );

    let per_node = [
        vec![known.clone(), sym.clone()],
        vec![known.clone(), mov.clone()],
        vec![sym.clone(), mov.clone()],
    ];

    let result = search_optimal_partition_plan(
        &nodes,
        &physics,
        &GlobalSearchConfig {
            predecessors: Some(&order),
            ..Default::default()
        },
        |ctx| match ctx.node_positions {
            [p] => per_node[*p].clone(),
            _ => Vec::new(),
        },
    )
    .unwrap();

    let DecisionOutcome::NeedsEvidence(gaps) = result.decision.outcome() else {
        panic!("expected NeedsEvidence, got {:?}", result.decision);
    };
    let mut observed = BTreeMap::new();
    for gap in gaps {
        let PlanObligation::Unpriced { plans, missing } = gap else {
            panic!("unexpected gap {gap:?}");
        };
        for obs in plans.iter().flat_map(|r| r.observations()) {
            assert!(
                observed.insert(obs.admissions, *missing).is_none(),
                "duplicate unpriced observation"
            );
        }
    }
    // 2 * 2 * 2 = 8 complete paths, all unpriced because node 2 is always unpriced.
    assert_eq!(observed.len(), 8);
    for b0 in 0..2usize {
        for b1 in 0..2usize {
            for b2 in 0..2usize {
                let admissions = vec![b0, 2 + b1, 4 + b2];
                let mut expected = MissingServiceRates::default();
                if b0 == 1 {
                    expected |= MissingServiceRates::SYMBOLIC_DOMAIN;
                }
                if b1 == 1 {
                    expected |= MissingServiceRates::MOVEMENT_ACCESS;
                }
                if b2 == 0 {
                    expected |= MissingServiceRates::SYMBOLIC_DOMAIN;
                } else {
                    expected |= MissingServiceRates::MOVEMENT_ACCESS;
                }
                assert_eq!(observed[&admissions], expected);
            }
        }
    }
    assert!(result.decision.authorize(&result.winning_dag.id).is_err());
}

#[test]
fn s4_differential_interior_crossings_match_unpruned_enumeration() {
    let physics = sampled_calibrated_physics();
    let fast_physics = fixed_calibrated_physics_with_vec_rate(32_000.0);
    let slow_physics = fixed_calibrated_physics_with_vec_rate(8_000.0);
    let nodes = [
        make_node(0, "crossing_prefix", None, None),
        make_node(1, "suffix", None, None),
    ];
    let order = [vec![], vec![0]];
    // Prefix 0: pure vector compute (scales steeply with VectorF32 rate).
    // Prefix 1: mixed vector + DRAM (switches bottleneck inside the sampled interval).
    let prefix_choices = vec![
        make_loaded_alt(
            "vec_heavy",
            32e6,
            0,
            CandidateEligibility::generic(),
            Some(default_loaded()),
        ),
        make_loaded_alt(
            "mixed",
            16e6,
            150_000,
            CandidateEligibility::generic(),
            Some(default_loaded()),
        ),
        make_loaded_alt(
            "mixed_twin",
            16e6,
            150_000,
            CandidateEligibility::generic(),
            Some(default_loaded()),
        ),
    ];
    for suffix_ops in [1.0, 16e6, 64e6, 128e6] {
        let mut offers = BTreeMap::new();
        offers.insert(vec![0], prefix_choices.clone());
        offers.insert(
            vec![1],
            vec![make_loaded_alt(
                "tail",
                suffix_ops,
                0,
                CandidateEligibility::generic(),
                Some(default_loaded()),
            )],
        );
        let label = format!("interior_crossing_suffix_{suffix_ops}");
        let (result, oracle, decoded) = run_and_verify_exact_s4_differential(
            &label,
            &nodes,
            &order,
            &physics,
            Some((&fast_physics, &slow_physics)),
            &offers,
        );
        assert!(result.winning_cost.service_load.varies);
        assert_eq!(result.winning_cost.predicted_us().unwrap(), oracle.optimal_wall_us);
        let DecisionOutcome::Observed {
            nominal_us, minima, ..
        } = result.decision.outcome()
        else {
            panic!("expected Observed outcome for sampled rates, got {:?}", result.decision);
        };
        assert_eq!(*nominal_us, oracle.optimal_wall_us);
        assert_eq!(minima.checked_len(), Some(oracle.tied_identities.len()));
        assert_eq!(decoded, oracle.tied_identities);
    }
}

#[test]
fn s4_differential_nonuniform_shape_predicates_prevent_cross_guard_pruning() {
    let physics = fixed_calibrated_physics();
    let nodes = [
        make_node(0, "guarded_prefix", None, None),
        make_node(1, "suffix", None, None),
    ];
    let guard_generic = CandidateEligibility::generic();
    let guard_div16 = CandidateEligibility {
        min_extent: 1,
        max_extent: None,
        divisibility: 16,
    };
    let guard_range = CandidateEligibility {
        min_extent: 16,
        max_extent: Some(64),
        divisibility: 1,
    };
    let guard_div8 = CandidateEligibility {
        min_extent: 1,
        max_extent: None,
        divisibility: 8,
    };

    let prefix_choices = vec![
        make_loaded_alt("generic_fast", 16e6, 0, guard_generic.clone(), Some(default_loaded())),
        make_loaded_alt("div16_fast", 24e6, 0, guard_div16.clone(), Some(default_loaded())),
        make_loaded_alt("div16_slower", 32e6, 0, guard_div16, Some(default_loaded())),
        make_loaded_alt("range_only", 40e6, 0, guard_range, Some(default_loaded())),
        make_loaded_alt("div8_only", 48e6, 0, guard_div8, Some(default_loaded())),
    ];

    for (label, order, suffix) in [
        (
            "shape_pred_serial",
            vec![vec![], vec![0]],
            make_loaded_alt("serial_tail", 16e6, 0, guard_generic.clone(), Some(default_loaded())),
        ),
        (
            "shape_pred_parallel_dram",
            vec![vec![], vec![]],
            make_loaded_alt("dram_hider", 0.0, 1_000_000, guard_generic, Some(default_loaded())),
        ),
    ] {
        let mut offers = BTreeMap::new();
        offers.insert(vec![0], prefix_choices.clone());
        offers.insert(vec![1], vec![suffix]);
        let (result, oracle, decoded) = run_and_verify_exact_s4_differential(
            label, &nodes, &order, &physics, None, &offers,
        );
        assert!(!result.winning_cost.service_load.varies);
        assert_eq!(result.stats.peak_prefix_states, 4);
        assert_eq!(decoded, oracle.tied_identities);
    }
}

#[test]
fn s4_differential_loaded_resource_revisions_prevent_pruning_when_varies_false() {
    let physics = fixed_calibrated_physics();
    let nodes = [
        make_node(0, "loaded_prefix", None, None),
        make_node(1, "suffix", None, None),
    ];
    let rev_a = default_loaded();
    let mut rev_b = default_loaded();
    rev_b.registers_per_thread = 40;
    let mut rev_c = default_loaded();
    rev_c.max_blocks_per_sm = NonZeroU32::new(2).unwrap();

    let prefix_choices = vec![
        make_loaded_alt("rev_a_fast", 16e6, 0, CandidateEligibility::generic(), Some(rev_a)),
        make_loaded_alt("rev_a_slower", 28e6, 0, CandidateEligibility::generic(), Some(rev_a)),
        make_loaded_alt("rev_b", 24e6, 0, CandidateEligibility::generic(), Some(rev_b)),
        make_loaded_alt("rev_c", 32e6, 0, CandidateEligibility::generic(), Some(rev_c)),
    ];

    for (label, order, suffix) in [
        (
            "loaded_rev_serial",
            vec![vec![], vec![0]],
            make_loaded_alt("serial_tail", 16e6, 0, CandidateEligibility::generic(), Some(rev_a)),
        ),
        (
            "loaded_rev_parallel_dram",
            vec![vec![], vec![]],
            make_loaded_alt("dram_hider", 0.0, 1_000_000, CandidateEligibility::generic(), Some(rev_a)),
        ),
    ] {
        let mut offers = BTreeMap::new();
        offers.insert(vec![0], prefix_choices.clone());
        offers.insert(vec![1], vec![suffix]);
        let (result, oracle, decoded) = run_and_verify_exact_s4_differential(
            label, &nodes, &order, &physics, None, &offers,
        );
        assert!(
            !result.winning_cost.service_load.varies,
            "this test specifically verifies varies == false"
        );
        assert_eq!(result.stats.peak_prefix_states, 3);
        assert_eq!(decoded, oracle.tied_identities);
    }
}

#[test]
fn s4_differential_exchange_bearing_replay_preserves_all_tied_deviations() {
    let physics = fixed_calibrated_physics();
    let target = make_collective_target(10.0);
    let ex_primary = make_exchange(&target, 4096);
    let ex_alt = make_exchange(&target, 8192);

    // Case A: Same exchange on prefix choices, with dominated slower prefix + twin.
    // An independent DRAM bottleneck suffix hides the prefix compute difference so
    // all 3 prefix choices tie at the terminal wall time and must be recovered by replay.
    {
        let nodes = [
            make_node(0, "ex_prefix", None, None),
            make_node(1, "dram_suffix", None, None),
        ];
        let order = [vec![], vec![]];
        let with_ex = |id, ops| {
            let mut alt = make_loaded_alt(
                id,
                ops,
                0,
                CandidateEligibility::generic(),
                Some(default_loaded()),
            );
            alt.exchange = Some(ex_primary.clone());
            alt
        };
        let mut offers = BTreeMap::new();
        offers.insert(
            vec![0],
            vec![
                with_ex("ex_fast", 16e6),
                with_ex("ex_fast_twin", 16e6),
                with_ex("ex_slower", 32e6),
            ],
        );
        offers.insert(
            vec![1],
            vec![make_loaded_alt(
                "dram_hider",
                0.0,
                5_000_000,
                CandidateEligibility::generic(),
                Some(default_loaded()),
            )],
        );
        let (result, oracle, decoded) = run_and_verify_exact_s4_differential(
            "exchange_replay_ties",
            &nodes,
            &order,
            &physics,
            None,
            &offers,
        );
        assert_eq!(result.stats.peak_prefix_states, 1);
        assert_eq!(oracle.tied_identities.len(), 3);
        assert_eq!(decoded, oracle.tied_identities);
    }

    // Case B: Distinct exchanges on prefix choices must never prune each other.
    {
        let nodes = [
            make_node(0, "ex_prefix", None, None),
            make_node(1, "ex_suffix", None, None),
        ];
        let order = [vec![], vec![0]];
        let mut a = make_loaded_alt(
            "ex_a",
            16e6,
            0,
            CandidateEligibility::generic(),
            Some(default_loaded()),
        );
        a.exchange = Some(ex_primary.clone());
        let mut b = make_loaded_alt(
            "ex_b",
            24e6,
            0,
            CandidateEligibility::generic(),
            Some(default_loaded()),
        );
        b.exchange = Some(ex_alt);
        let mut s = make_loaded_alt(
            "ex_s",
            16e6,
            0,
            CandidateEligibility::generic(),
            Some(default_loaded()),
        );
        s.exchange = Some(ex_primary);

        let mut offers = BTreeMap::new();
        offers.insert(vec![0], vec![a, b]);
        offers.insert(vec![1], vec![s]);
        let (result, oracle, decoded) = run_and_verify_exact_s4_differential(
            "exchange_distinct_no_prune",
            &nodes,
            &order,
            &physics,
            None,
            &offers,
        );
        assert_eq!(result.stats.peak_prefix_states, 2);
        assert_eq!(decoded, oracle.tied_identities);
    }
}

/// Astra `mu9ae9` S4 closure test #1:
/// Independent suffix response evaluator + exact complete tied identity-set
/// comparison across BOTH singleton AND multi-node fused offers (`[0]`, `[1]`,
/// `[2]`, `[0, 1]`, `[1, 2]`, `[0, 1, 2]`), verifying:
/// 1. Independent suffix response `R(P, S)` directly via `evaluate_dag_plan_critical_path_with_resources`
///    confirms prefix dominance monotonicity across every singleton AND multi-node suffix,
/// 2. Production `search_optimal_partition_plan_with_resources` fires suffix dominance
///    pruning and recovers the EXACT `BTreeSet<PlanIdentity>` matching an independent
///    brute-force partition enumerator — including exact cross-cover ties between
///    single-node partitions, 2-node fused prefixes/suffixes, and full-graph fused covers!
#[test]
fn s4_independent_suffix_response_and_exact_tied_identity_set_with_multi_node_offers() {
    let physics = fixed_calibrated_physics();
    let resources = ResourceGraph::from_physics(&physics);
    // Connect `0 --(wire v01, 0 B)--> 1 <--(shared s12)--> 2` so EVERY contiguous
    // multi-node span (`[0, 1]`, `[1, 2]`, `[0, 1, 2]`) is legally fusible in
    // production while non-contiguous `[0, 2]` remains disconnected (`NoConnectingEdgeOrSharedInput`).
    let wire_01 = RegionValueId(101);
    let mut n1 = make_node_with_wire_bytes(1, "n1", Some((wire_01, 0)), None);
    n1.shared_input_key = Some("s12".into());
    let mut n2 = make_node_with_wire_bytes(2, "n2", None, None);
    n2.shared_input_key = Some("s12".into());
    let nodes = [
        make_node_with_wire_bytes(0, "n0", None, Some((wire_01, 0))),
        n1,
        n2,
    ];

    // Topology A: `0 -> 1` chain in parallel with DRAM-bound `2`.
    // - Singleton `[0]` + `[1]` + `[2]` AND fused `[0, 1]` + `[2]` AND full-graph
    //   fused `[0, 1, 2]` ALL compete and tie at exact `wall_us = 10.001 µs`
    //   (`1_000_000` DRAM bytes / `100_000 B/µs` + `0.001 µs` launch)!
    // - Meanwhile `[1, 2]` fused and strictly slower singletons / multi-node offers
    //   also enter the search space and are proven absent or present with exact identity!
    let order = [vec![], vec![0], vec![]];

    let a_fast = make_loaded_alt("n0_fast", 16e6, 0, CandidateEligibility::generic(), Some(default_loaded()));
    let a_twin = make_loaded_alt("n0_twin", 16e6, 0, CandidateEligibility::generic(), Some(default_loaded()));
    let a_slow = make_loaded_alt("n0_slow", 32e6, 0, CandidateEligibility::generic(), Some(default_loaded()));

    let b_fast = make_loaded_alt("n1_fast", 16e6, 0, CandidateEligibility::generic(), Some(default_loaded()));
    let b_slow = make_loaded_alt("n1_slow", 48e6, 0, CandidateEligibility::generic(), Some(default_loaded()));

    let f01_fast = make_loaded_alt("fused01_fast", 16e6, 0, CandidateEligibility::generic(), Some(default_loaded()));
    let f01_twin = make_loaded_alt("fused01_twin", 16e6, 0, CandidateEligibility::generic(), Some(default_loaded()));
    let f01_slow = make_loaded_alt("fused01_slow", 64e6, 0, CandidateEligibility::generic(), Some(default_loaded()));
    let f01_too_slow = make_loaded_alt(
        "fused01_too_slow",
        240e6, // 15.001 µs > 10.001 µs -> strictly slower rival!
        0,
        CandidateEligibility::generic(),
        Some(default_loaded()),
    );

    let c_dram = make_loaded_alt("n2_dram", 0.0, 1_000_000, CandidateEligibility::generic(), Some(default_loaded()));
    let c_dram_twin =
        make_loaded_alt("n2_dram_twin", 0.0, 1_000_000, CandidateEligibility::generic(), Some(default_loaded()));
    let c_dram_slower =
        make_loaded_alt("n2_dram_slower", 0.0, 1_500_000, CandidateEligibility::generic(), Some(default_loaded()));

    let f12_tie = make_loaded_alt("fused12_tie", 0.0, 1_000_000, CandidateEligibility::generic(), Some(default_loaded()));
    let f12_slower =
        make_loaded_alt("fused12_slower", 0.0, 1_200_000, CandidateEligibility::generic(), Some(default_loaded()));

    let f012_tie =
        make_loaded_alt("fused012_tie", 0.0, 1_000_000, CandidateEligibility::generic(), Some(default_loaded()));
    let f012_slower =
        make_loaded_alt("fused012_slower", 0.0, 1_100_000, CandidateEligibility::generic(), Some(default_loaded()));

    // Part 1: Direct independent suffix response check across BOTH singleton (`[2]`)
    // and multi-node (`[1, 2]`) suffixes — ZERO calls to `search_optimal_partition_plan*`.
    for (prefix_dom, prefix_sub) in [
        (
            vec![(vec![0, 1], &f01_fast)],
            vec![(vec![0, 1], &f01_slow)],
        ),
        (
            vec![(vec![0, 1], &f01_fast)],
            vec![(vec![0], &a_slow), (vec![1], &b_slow)],
        ),
    ] {
        let suffix_singleton = vec![(vec![2], &c_dram)];
        let r_dom = evaluate_suffix_response_independently(
            &nodes,
            &order,
            &physics,
            &resources,
            &prefix_dom,
            &suffix_singleton,
        );
        let r_sub = evaluate_suffix_response_independently(
            &nodes,
            &order,
            &physics,
            &resources,
            &prefix_sub,
            &suffix_singleton,
        );
        assert!(
            r_dom.composed_cost.predicted_us().unwrap() <= r_sub.composed_cost.predicted_us().unwrap(),
            "independent suffix response must preserve prefix dominance"
        );
        // The parallel DRAM suffix (`10.001 µs`) hides prefix compute differences,
        // forcing an exact terminal tie that replay MUST recover!
        assert_eq!(
            r_dom.suffix_only_cost.predicted_us().unwrap(),
            r_dom.composed_cost.predicted_us().unwrap()
        );
        assert_eq!(
            r_dom.composed_cost.predicted_us().unwrap(),
            r_sub.composed_cost.predicted_us().unwrap()
        );
    }
    // Multi-node suffix `[1, 2]` attached after prefix `[0]`:
    {
        let r_dom = evaluate_suffix_response_independently(
            &nodes,
            &order,
            &physics,
            &resources,
            &[(vec![0], &a_fast)],
            &[(vec![1, 2], &f12_tie)],
        );
        let r_sub = evaluate_suffix_response_independently(
            &nodes,
            &order,
            &physics,
            &resources,
            &[(vec![0], &a_slow)],
            &[(vec![1, 2], &f12_tie)],
        );
        assert!(
            r_dom.composed_cost.predicted_us().unwrap() < r_sub.composed_cost.predicted_us().unwrap(),
            "serial precedence 0 -> [1, 2] breaks the tie between n0_fast and n0_slow!"
        );
    }

    // Part 2: Full differential test with ALL singleton + multi-node fused offers.
    let mut offers = BTreeMap::new();
    offers.insert(vec![0], vec![a_fast, a_twin, a_slow]);
    offers.insert(vec![1], vec![b_fast, b_slow]);
    offers.insert(vec![0, 1], vec![f01_fast, f01_twin, f01_slow, f01_too_slow]);
    offers.insert(vec![2], vec![c_dram, c_dram_twin, c_dram_slower]);
    offers.insert(vec![1, 2], vec![f12_tie, f12_slower]);
    offers.insert(vec![0, 1, 2], vec![f012_tie, f012_slower]);

    let (result, oracle, decoded) = run_and_verify_exact_s4_differential(
        "multi_node_mixed_covers",
        &nodes,
        &order,
        &physics,
        None,
        &offers,
    );

    // Pruning MUST have collapsed prefix states at cut 1 and cut 2, and replay
    // MUST have recovered EVERY single-node, 2-node, and 3-node tied cover!
    assert!(
        result.stats.states_dominance_pruned > 0,
        "expected suffix dominance pruning across singleton + multi-node prefixes"
    );

    // Confirm all three distinct cover topologies appear in the EXACT tied identity set:
    // 1. 3-region singleton cover `[0], [1], [2]` (e.g. n0_slow + n1_slow + n2_dram_twin!)
    assert!(decoded.contains(&vec![
        (vec![0], "n0_slow".into()),
        (vec![1], "n1_slow".into()),
        (vec![2], "n2_dram_twin".into()),
    ]));
    // 2. 2-region fused-prefix cover `[0, 1], [2]` (including dominated `fused01_slow`!)
    assert!(decoded.contains(&vec![
        (vec![0, 1], "fused01_slow".into()),
        (vec![2], "n2_dram".into()),
    ]));
    // 3. 1-region full-graph fused cover `[0, 1, 2]`
    assert!(decoded.contains(&vec![(vec![0, 1, 2], "fused012_tie".into())]));

    // Confirm strictly slower rivals (both multi-node and singleton) are EXCLUDED:
    assert!(!decoded.contains(&vec![
        (vec![0, 1], "fused01_too_slow".into()),
        (vec![2], "n2_dram".into()),
    ]));
    assert!(!decoded.contains(&vec![(vec![0, 1, 2], "fused012_slower".into())]));
    assert!(!decoded.contains(&vec![
        (vec![0], "n0_fast".into()),
        (vec![1, 2], "fused12_tie".into()),
    ]));

    // Exact count check:
    // - `[0],[1],[2]`: 3 * 2 * 2 = 12 tied covers
    // - `[0,1],[2]`: 3 * 2 = 6 tied covers
    // - `[0,1,2]`: 1 tied cover
    // Total = 19 exact tied identities across 3 distinct partition structures!
    assert_eq!(oracle.tied_identities.len(), 19);
    assert_eq!(decoded, oracle.tied_identities);
}

/// Astra `mu9ae9` S4 closure test #2:
/// Sampled service-rate interval (`VectorF32 = [8_000, 16_000, 32_000]`) with BOTH
/// singleton AND multi-node fused offers and non-dominated interior-crossing prefix
/// branches. Independently evaluates `[fastest_us, nominal_us, slowest_us]` for EVERY
/// legal cover directly via `evaluate_dag_plan_critical_path_with_resources` and
/// verifies exact `DecisionOutcome::Observed` bounds AND exact `BTreeSet<PlanIdentity>`.
#[test]
fn s4_independent_sampled_interval_and_non_dominated_suffix_branches_exact_identities() {
    // Use exact dyadic rates (`DramRead = 1000 GB/s -> 1M B/µs`, `Launch = 1000 ns -> 1.0 µs`,
    // `VectorF32 = [8_000, 16_000, 32_000] GFLOP/s`) so cross-cover nominal ties
    // are bit-for-bit exact in IEEE-754 without rounding drift.
    let make_dyadic_fixed = |vec_gflops: f64| {
        fixture_device()
            .calibrate_fixture(|service| {
                use PhysicalService::*;
                Ok(match service {
                    DramRead => 1000.0,
                    L2Read => 2000.0,
                    VectorF32 => vec_gflops,
                    LoadStore | WorkgroupMemory => 4000.0,
                    Launch => 1000.0,
                    WorkgroupBarrier | SubgroupBarrier | GpuScalar(_) | GpuGroup | GpuFmaStep
                    | GpuFmaWave => 1.0,
                    Matrix(_) | PackedIntDot(..) | CpuScalar(..) | CpuQ8(..) | CpuTileSession => {
                        unreachable!()
                    }
                })
            })
            .expect("dyadic fixed physics")
    };
    let physics = fixture_device()
        .calibrate_sampled_fixture(|service| match service {
            PhysicalService::VectorF32 => SampledRate::new(8_000.0, 16_000.0, 32_000.0, 3),
            PhysicalService::DramRead => SampledRate::single(1000.0),
            PhysicalService::L2Read => SampledRate::single(2000.0),
            PhysicalService::LoadStore | PhysicalService::WorkgroupMemory => {
                SampledRate::single(4000.0)
            }
            PhysicalService::Launch => SampledRate::single(1000.0),
            _ => SampledRate::single(1.0),
        })
        .expect("dyadic sampled physics");
    let fast_physics = make_dyadic_fixed(32_000.0);
    let nominal_physics = make_dyadic_fixed(16_000.0);
    let slow_physics = make_dyadic_fixed(8_000.0);

    let wire_01 = RegionValueId(201);
    let wire_12 = RegionValueId(202);
    let nodes = [
        make_node_with_wire_bytes(0, "p0", None, Some((wire_01, 0))),
        make_node_with_wire_bytes(1, "p1", Some((wire_01, 0)), Some((wire_12, 0))),
        make_node_with_wire_bytes(2, "tail", Some((wire_12, 0)), None),
    ];
    // Serial `0 -> 1 -> 2` connected by data wires so `[0, 1]`, `[1, 2]`, and `[0, 1, 2]`
    // are ALL legally fusible spans with zero SearchCoverage gaps!
    let order = [vec![], vec![0], vec![1]];

    // At cut 1 (`[0]`):
    // - `vec_heavy`: 32e6 ops -> [1+1, 2+1, 4+1] = [2.0, 3.0, 5.0] µs
    // - `mixed` (+ twin): 16e6 ops + 2_000_000 B -> [2+1, 2+1, 2+1] = [3.0, 3.0, 3.0] µs
    //   (`vec_heavy` and `mixed` cross inside the sampled interval and tie at nominal 3.0 µs!)
    // - `vec_heavy_dom`: 128e6 ops -> [4+1, 8+1, 16+1] = [5.0, 9.0, 17.0] µs
    //   (strictly dominated by `mixed`: slow(mixed)=3.0 < fast(vec_heavy_dom)=5.0!)
    let mut offers = BTreeMap::new();
    offers.insert(
        vec![0],
        vec![
            make_loaded_alt("vec_heavy", 32e6, 0, CandidateEligibility::generic(), Some(default_loaded())),
            make_loaded_alt("mixed", 16e6, 2_000_000, CandidateEligibility::generic(), Some(default_loaded())),
            make_loaded_alt("mixed_twin", 16e6, 2_000_000, CandidateEligibility::generic(), Some(default_loaded())),
            make_loaded_alt("vec_heavy_dom", 128e6, 0, CandidateEligibility::generic(), Some(default_loaded())),
        ],
    );
    offers.insert(
        vec![1],
        vec![
            make_loaded_alt("mid_fast", 16e6, 0, CandidateEligibility::generic(), Some(default_loaded())),
            make_loaded_alt("mid_slow", 64e6, 0, CandidateEligibility::generic(), Some(default_loaded())),
        ],
    );
    // Multi-node fused `[0, 1]` that ties `[0](vec_heavy/mixed) + [1](mid_fast)` at
    // nominal `3.0 + 2.0 = 5.0 µs` (`64e6 ops -> 4.0 + 1.0 = 5.0 µs`)!
    offers.insert(
        vec![0, 1],
        vec![
            make_loaded_alt("fused01_tie", 64e6, 0, CandidateEligibility::generic(), Some(default_loaded())),
            make_loaded_alt("fused01_slow", 160e6, 0, CandidateEligibility::generic(), Some(default_loaded())),
        ],
    );
    // Multi-node fused `[1, 2]` and singleton `[2]` suffixes:
    offers.insert(
        vec![2],
        vec![
            make_loaded_alt("tail_fast", 16e6, 0, CandidateEligibility::generic(), Some(default_loaded())),
            make_loaded_alt("tail_twin", 16e6, 0, CandidateEligibility::generic(), Some(default_loaded())),
        ],
    );
    offers.insert(
        vec![1, 2],
        vec![make_loaded_alt(
            "fused12_tie",
            48e6, // 3.0 + 1.0 = 4.0 µs, matching mid_fast (2.0) + tail_fast (2.0)!
            0,
            CandidateEligibility::generic(),
            Some(default_loaded()),
        )],
    );
    offers.insert(
        vec![0, 1, 2],
        vec![make_loaded_alt(
            "fused012_slower",
            192e6, // 12.0 + 1.0 = 13.0 µs > 7.0 µs -> strictly slower rival covering [0, 1, 2]
            0,
            CandidateEligibility::generic(),
            Some(default_loaded()),
        )],
    );

    // Independently compute exact `[fast, nominal, slow]` response intervals for EVERY cover.
    let (oracle_nom, intervals) = brute_force_sampled_interval_oracle(
        &nodes,
        &order,
        &fast_physics,
        &nominal_physics,
        &slow_physics,
        &offers,
    );

    let (result, oracle, decoded) = run_and_verify_exact_s4_differential(
        "sampled_non_dominated_multi_node",
        &nodes,
        &order,
        &physics,
        Some((&fast_physics, &slow_physics)),
        &offers,
    );
    assert_eq!(oracle.tied_identities, oracle_nom.tied_identities);
    assert_eq!(decoded, oracle_nom.tied_identities);
    assert!(
        result.stats.states_dominance_pruned > 0,
        "expected dominated branches to be pruned even with non-dominated crossing branches"
    );

    let DecisionOutcome::Observed {
        nominal_us,
        order_uncertain,
        minima,
        fastest_us,
        slowest_us,
        rival_fastest_us,
    } = result.decision.outcome()
    else {
        panic!("expected Observed outcome, got {:?}", result.decision);
    };

    let expected_fastest = oracle_nom
        .tied_identities
        .iter()
        .map(|id| intervals[id].0)
        .fold(f64::INFINITY, f64::min);
    let expected_slowest = oracle_nom
        .tied_identities
        .iter()
        .map(|id| intervals[id].2)
        .fold(0.0_f64, f64::max);
    let expected_rival_fastest = intervals
        .iter()
        .filter(|(id, _)| !oracle_nom.tied_identities.contains(*id))
        .map(|(_, &(f, _, _))| f)
        .fold(f64::INFINITY, f64::min);

    assert_eq!(*nominal_us, oracle_nom.optimal_wall_us);
    assert!(*order_uncertain, "multiple nominal co-minima must mark order_uncertain");
    assert_eq!(*fastest_us, expected_fastest);
    assert_eq!(*slowest_us, expected_slowest);
    assert_eq!(*rival_fastest_us, expected_rival_fastest);
    assert_eq!(minima.checked_len(), Some(oracle_nom.tied_identities.len()));
    assert!(
        result.decision.unique_plan_id().is_err(),
        "tied Observed minima must never fabricate a unique_plan_id"
    );

    // Explicitly verify all three winning cover structures appear in the exact tied set:
    assert!(decoded.contains(&vec![
        (vec![0], "vec_heavy".into()),
        (vec![1], "mid_fast".into()),
        (vec![2], "tail_fast".into()),
    ]));
    assert!(decoded.contains(&vec![
        (vec![0], "mixed_twin".into()),
        (vec![1, 2], "fused12_tie".into()),
    ]));
    assert!(decoded.contains(&vec![
        (vec![0, 1], "fused01_tie".into()),
        (vec![2], "tail_twin".into()),
    ]));
}

/// Astra `mu9ae9` S4 closure test #3:
/// Multi-node wire elision vs materialized cut-wire traffic across a 3-node DAG
/// with an explicit `RegionValueId` wire `0 -> 1` and a parallel DRAM suffix `2`.
/// Verifies that the independent DAG builder's wire materialization & elision
/// matches production bit-for-bit and that the exact tied identity set spans
/// BOTH wire-eliding fused covers and wire-materializing singleton covers!
#[test]
fn s4_multi_node_wire_elision_exact_tied_identities_and_pruning_replay() {
    // Use exact dyadic rates (`DramRead = 1000 GB/s -> 1M B/µs`, `Launch = 1000 ns -> 1.0 µs`,
    // `VectorF32 = 16_000 GFLOP/s -> 16e6 ops/µs`).
    let physics = fixture_device()
        .calibrate_fixture(|service| {
            use PhysicalService::*;
            Ok(match service {
                DramRead => 1000.0,
                L2Read => 2000.0,
                VectorF32 => 16_000.0,
                LoadStore | WorkgroupMemory => 4000.0,
                Launch => 1000.0,
                WorkgroupBarrier | SubgroupBarrier | GpuScalar(_) | GpuGroup | GpuFmaStep
                | GpuFmaWave => 1.0,
                Matrix(_) | PackedIntDot(..) | CpuScalar(..) | CpuQ8(..) | CpuTileSession => {
                    unreachable!()
                }
            })
        })
        .expect("dyadic fixed physics");
    let resources = ResourceGraph::from_physics(&physics);
    let wire_01 = RegionValueId(7);
    // Wire byte_size = 3_000_000 B -> cut materialization = 2 * 3_000_000 = 6_000_000 B = 6.0 µs!
    // Unfused `0 -> wire -> 1` span = 2.0 + 6.0 + 2.0 = 10.0 µs > parallel `n2_dram` (7.0 µs),
    // so wire elision inside fused `[0, 1]` strictly eliminates the unfused cover while
    // `n2_dram` (7.0 µs) hides compute differences among wire-eliding `[0, 1]` alternatives!
    let mut cons1 = make_node_with_wire_bytes(1, "cons1", Some((wire_01, 3_000_000)), None);
    cons1.shared_input_key = Some("s12".into());
    let mut par2 = make_node_with_wire_bytes(2, "par_dram", None, None);
    par2.shared_input_key = Some("s12".into());
    let nodes = [
        make_node_with_wire_bytes(0, "prod0", None, Some((wire_01, 3_000_000))),
        cons1,
        par2,
    ];
    let order = [vec![], vec![0], vec![]];

    let f01_elided = make_loaded_alt(
        "fused01_elided",
        16e6, // 1.0 + 1.0 launch = 2.0 µs
        0,
        CandidateEligibility::generic(),
        Some(default_loaded()),
    );
    let f01_elided_twin = make_loaded_alt(
        "fused01_elided_twin",
        16e6,
        0,
        CandidateEligibility::generic(),
        Some(default_loaded()),
    );
    let f01_elided_slower_compute = make_loaded_alt(
        "fused01_elided_slower_compute",
        64e6, // 4.0 + 1.0 launch = 5.0 µs <= 7.0 µs -> dominated at cut 2, replayed on tie!
        0,
        CandidateEligibility::generic(),
        Some(default_loaded()),
    );
    let f01_with_dram = make_loaded_alt(
        "fused01_with_dram",
        16e6,
        3_000_000, // pushes total DRAM to 6.0 + 3.0 = 9.0 µs > 7.0 µs -> strictly slower!
        CandidateEligibility::generic(),
        Some(default_loaded()),
    );

    let n0_fast = make_loaded_alt("n0_fast", 16e6, 0, CandidateEligibility::generic(), Some(default_loaded()));
    let n1_fast = make_loaded_alt("n1_fast", 16e6, 0, CandidateEligibility::generic(), Some(default_loaded()));
    let n2_dram = make_loaded_alt(
        "n2_dram",
        0.0,
        6_000_000, // 6.0 + 1.0 launch = 7.0 µs
        CandidateEligibility::generic(),
        Some(default_loaded()),
    );
    let f012_tie = make_loaded_alt(
        "fused012_tie",
        0.0,
        6_000_000, // 6.0 + 1.0 launch = 7.0 µs
        CandidateEligibility::generic(),
        Some(default_loaded()),
    );

    // Independent suffix response check: wire-eliding fused `[0, 1]` (7.0 µs) strictly beats
    // wire-materializing `[0] -> [1]` (span = 10.0 µs) when paired with parallel DRAM suffix `[2]`.
    let r_fused = evaluate_suffix_response_independently(
        &nodes,
        &order,
        &physics,
        &resources,
        &[(vec![0, 1], &f01_elided)],
        &[(vec![2], &n2_dram)],
    );
    let r_unfused = evaluate_suffix_response_independently(
        &nodes,
        &order,
        &physics,
        &resources,
        &[(vec![0], &n0_fast), (vec![1], &n1_fast)],
        &[(vec![2], &n2_dram)],
    );
    assert_eq!(r_fused.composed_cost.predicted_us().unwrap(), 7.0);
    assert_eq!(r_unfused.composed_cost.critical_path_us, 10.0);
    assert!(
        r_fused.composed_cost.predicted_us().unwrap()
            < r_unfused.composed_cost.predicted_us().unwrap()
    );

    let mut offers = BTreeMap::new();
    offers.insert(vec![0], vec![n0_fast]);
    offers.insert(vec![1], vec![n1_fast]);
    offers.insert(
        vec![0, 1],
        vec![f01_elided, f01_elided_twin, f01_elided_slower_compute, f01_with_dram],
    );
    offers.insert(vec![2], vec![n2_dram]);
    offers.insert(
        vec![1, 2],
        vec![make_loaded_alt(
            "fused12_slower",
            0.0,
            10_000_000,
            CandidateEligibility::generic(),
            Some(default_loaded()),
        )],
    );
    offers.insert(vec![0, 1, 2], vec![f012_tie]);

    let (result, oracle, decoded) = run_and_verify_exact_s4_differential(
        "multi_node_wire_elision",
        &nodes,
        &order,
        &physics,
        None,
        &offers,
    );
    assert!(result.stats.states_dominance_pruned > 0);
    assert_eq!(oracle.optimal_wall_us, 7.0);
    // Exact 4 tied identities: 3 wire-eliding `[0, 1] + [2]` covers + 1 `[0, 1, 2]` cover!
    // Unfused `[0] + [1] + [2]` (span 10.0 µs) and `fused01_with_dram` (DRAM 9.0 µs) are strictly excluded!
    let expected: BTreeSet<PlanIdentity> = [
        vec![(vec![0, 1], "fused01_elided".into()), (vec![2], "n2_dram".into())],
        vec![(vec![0, 1], "fused01_elided_twin".into()), (vec![2], "n2_dram".into())],
        vec![
            (vec![0, 1], "fused01_elided_slower_compute".into()),
            (vec![2], "n2_dram".into()),
        ],
        vec![(vec![0, 1, 2], "fused012_tie".into())],
    ]
    .into_iter()
    .collect();
    assert_eq!(oracle.tied_identities, expected);
    assert_eq!(decoded, expected);
}
