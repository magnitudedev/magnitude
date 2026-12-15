//! Track 3 Claim `H4` Oracle: Issued Action -> Physical Demand / Calibrated Evidence
//! Traceability, Full Exact Tie-Set Preservation, Explicit Lexicographic Secondary
//! Tie-Break Rule (Permutation-Checked), and Fail-Closed Negative Controls.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU32;

use seismic_lang::types::DType;
use seismic_operand::{
    DeviceCapabilities, DevicePhysics, DeviceSpec, DialectVersionFloor, HardExecutionLimits,
    OnChipHierarchySpec, PhysicalIdentity, PhysicalService, ReportedResidency, SampledRate,
    StorageCapabilities, SubgroupContract, SubgroupOps,
};
use seismic_schedule::physics::ResourceGraph;
use seismic_schedule::planner::{
    evaluate_dag_plan_critical_path_with_resources, BarrierEmission, CandidateEligibility,
    ComputeDemand, DagLaunchNode, DagMaterializationEdge, DagPlanCandidate, DecisionOutcome,
    EventDemand, FormedKernelResources, MissingServiceRates, PhysicalCandidateSpec, PlanObligation,
    TransferBytes, WorkgroupTraffic,
};
use seismic_schedule::planning::partition::{
    inspect_legal_partition_stream, search_optimal_partition_plan_with_resources, AdmittedRegion,
    GlobalSearchConfig, IdealTransitionObserver, OpBarrierFlags, PartitionError,
    ProductionIdealTransition, RegionAlternative, RegionOffer, RegionProposals, SearchObjective,
    StepOpPortDesc, StepOperatorNode, WireGeometry,
};
use seismic_schedule::planning::providers::{
    ContinuationSignature, ContractMapPayload, EffectBarrierContract, ExecutableAlternative,
    ExecutionPhaseSpec, FrontierAlternative, TypedOpExecutionPayload,
};
use seismic_schedule::planning::region_compose::{
    EntryResourceEstimate, ParallelDomainSummary, RegionDispatchRegime, RegionValueId,
};
use seismic_schedule::scratch::LaunchLocalSmemLayout;

/// Canonical plan identity: ordered `(region_node_positions, launch_spec_id)` tuples.
type PlanIdentity = Vec<(Vec<usize>, String)>;

fn fixture_device() -> DeviceSpec {
    DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0x44; 16]),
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
        OnChipHierarchySpec::default(),
    )
    .expect("valid fixture device")
}

#[derive(Clone, Copy)]
struct FixedRates {
    dram_gb_s: f64,
    l2_gb_s: f64,
    vec_gflops: f64,
    smem_gb_s: f64,
    launch_ns: f64,
}

fn fixed_physics(rates: FixedRates) -> DevicePhysics {
    fixture_device()
        .calibrate_fixture(|service| {
            use PhysicalService::*;
            Ok(match service {
                DramRead => rates.dram_gb_s,
                L2Read => rates.l2_gb_s,
                VectorF32 => rates.vec_gflops,
                LoadStore | WorkgroupMemory => rates.smem_gb_s,
                Launch => rates.launch_ns,
                WorkgroupBarrier | SubgroupBarrier | GpuScalar(_) | GpuGroup | GpuFmaStep
                | GpuFmaWave => 1.0,
                Matrix(_) | PackedIntDot(..) | CpuScalar(..) | CpuQ8(..) | CpuTileSession => {
                    unreachable!()
                }
            })
        })
        .expect("fixed calibrated physics")
}

/// Exact integer/dyadic physics for clean, zero-rounding-noise ties:
/// - DramRead = 1000.0 GB/s -> 1_000_000 B/µs
/// - L2Read = 2000.0 GB/s -> 2_000_000 B/µs
/// - VectorF32 = 16_000.0 GFLOP/s -> 16e6 ops/µs
/// - WorkgroupMemory = 4000.0 GB/s -> 4_000_000 B/µs
/// - Launch = 1000.0 ns -> 1.0 µs
fn exact_tie_rates() -> FixedRates {
    FixedRates {
        dram_gb_s: 1000.0,
        l2_gb_s: 2000.0,
        vec_gflops: 16_000.0,
        smem_gb_s: 4000.0,
        launch_ns: 1000.0,
    }
}

fn sampled_physics() -> DevicePhysics {
    fixture_device()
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
        .expect("sampled calibrated physics")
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

fn make_port(name: &str, vid: RegionValueId, byte_size: u64) -> StepOpPortDesc {
    StepOpPortDesc {
        port_name: name.to_string(),
        value_id: Some(vid),
        dtype: DType::F16,
        repr: seismic_lang::registry::representation("f16").expect("builtin f16 repr"),
        geometry: WireGeometry::dense_row(1024, DType::F16),
        byte_size,
        escaped_external: false,
        has_implicit_or_inverse_consumer: false,
        has_external_state_effect: false,
    }
}

fn make_node(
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
            .map(|(v, b)| vec![make_port("in", v, b)])
            .unwrap_or_default(),
        outputs: out_wire
            .map(|(v, b)| vec![make_port("out", v, b)])
            .unwrap_or_default(),
    }
}

#[derive(Clone, Copy)]
struct AltDemand {
    vec_ops: f64,
    global_bytes: u64,
    l2_bytes: u64,
    repeated_read_bytes: u64,
    static_smem_bytes: u32,
    loaded: Option<FormedKernelResources>,
}

impl Default for AltDemand {
    fn default() -> Self {
        Self {
            vec_ops: 0.0,
            global_bytes: 0,
            l2_bytes: 0,
            repeated_read_bytes: 0,
            static_smem_bytes: 0,
            loaded: Some(default_loaded()),
        }
    }
}

fn make_alt(id: &str, label: &'static str, demand: AltDemand) -> RegionAlternative {
    let loaded = demand.loaded.map(|mut r| {
        r.static_shared_bytes = demand.static_smem_bytes;
        r
    });
    let block_threads = loaded.map_or(256, |r| r.block_threads);
    let smem_bytes = loaded.map_or(demand.static_smem_bytes, FormedKernelResources::shared_bytes_per_block);
    let spec = PhysicalCandidateSpec {
        id: id.to_string(),
        block_threads,
        subgroup_width: 32,
        estimated_grid: [1, 1, 1],
        smem_bytes,
        regs_per_thread: loaded.map_or(32, |r| r.registers_per_thread),
        union_tax_extra_regs: 0,
        compute: ComputeDemand::vector_fp32(demand.vec_ops),
        link_us: 0.0,
        global_bytes: demand.global_bytes,
        l2_bytes: demand.l2_bytes,
        repeated_read_bytes: demand.repeated_read_bytes,
        instruction_demand: Default::default(),
        workgroup_traffic: (smem_bytes > 0)
            .then(|| WorkgroupTraffic::StagedPerCta(u64::from(smem_bytes))),
        dynamic_barriers_per_cta: EventDemand::Exact(0),
        launch_count: 1,
    };
    let elig = CandidateEligibility::generic();
    let alt = ExecutableAlternative {
        payload: TypedOpExecutionPayload::ContractMap(ContractMapPayload::Map {
            vectorized: true,
            elems_per_thread: 4,
            block_threads,
            grid_strided: false,
        }),
        diagnostic_label: label,
        physical_spec: spec.clone(),
        phases: vec![ExecutionPhaseSpec::launch(0, label, spec)],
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

fn alt_spec_id(alt: &RegionAlternative) -> String {
    alt.launch_units[0].launch_payload.physical_spec.id.clone()
}

/// Independent brute-force partition enumerator evaluating EVERY legal contiguous
/// partition + alternative tuple directly via `evaluate_dag_plan_critical_path_with_resources`
/// (zero pruning, zero calls to `search_optimal_partition_plan*`).
fn brute_force_tied_identities(
    nodes: &[StepOperatorNode],
    predecessors: &[Vec<usize>],
    physics: &DevicePhysics,
    resources: &ResourceGraph,
    offers: &BTreeMap<Vec<usize>, Vec<RegionAlternative>>,
) -> (f64, BTreeSet<PlanIdentity>, BTreeMap<PlanIdentity, f64>) {
    fn enum_parts(
        n: usize,
        start: usize,
        offers: &BTreeMap<Vec<usize>, Vec<RegionAlternative>>,
        cur: &mut Vec<Vec<usize>>,
        out: &mut Vec<Vec<Vec<usize>>>,
    ) {
        if start == n {
            out.push(cur.clone());
            return;
        }
        for end in (start + 1)..=n {
            let span: Vec<usize> = (start..end).collect();
            if offers.get(&span).is_some_and(|v| !v.is_empty()) {
                cur.push(span);
                enum_parts(n, end, offers, cur, out);
                cur.pop();
            }
        }
    }

    let mut wire_producers = BTreeMap::new();
    for (pos, node) in nodes.iter().enumerate() {
        for out in &node.outputs {
            if let Some(vid) = out.value_id {
                wire_producers.insert(vid, (pos, out.byte_size));
            }
        }
    }

    let mut partitions = Vec::new();
    enum_parts(nodes.len(), 0, offers, &mut Vec::new(), &mut partitions);

    let mut best = f64::INFINITY;
    let mut tied = BTreeSet::new();
    let mut all = BTreeMap::new();

    for part in partitions {
        let k = part.len();
        let mut idx = vec![0usize; k];
        loop {
            let mut dag_nodes = Vec::new();
            let mut dag_edges = Vec::new();
            let mut node_to_r = BTreeMap::new();
            let mut identity = Vec::with_capacity(k);

            for (r, span) in part.iter().enumerate() {
                for &p in span {
                    node_to_r.insert(p, r);
                }
                let alt = &offers[span][idx[r]];
                identity.push((span.clone(), alt_spec_id(alt)));
                let unit = &alt.launch_units[0];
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

            let mut pair_wires: BTreeMap<(usize, usize), BTreeMap<RegionValueId, u64>> =
                BTreeMap::new();
            let mut pair_ordered = BTreeSet::new();
            for (c_pos, preds) in predecessors.iter().enumerate() {
                let c_r = node_to_r[&c_pos];
                for &p_pos in preds {
                    let p_r = node_to_r[&p_pos];
                    if p_r != c_r {
                        pair_ordered.insert((p_r, c_r));
                    }
                }
            }
            for (c_pos, node) in nodes.iter().enumerate() {
                let c_r = node_to_r[&c_pos];
                for inp in &node.inputs {
                    if let Some(vid) = inp.value_id {
                        if let Some(&(p_pos, bytes)) = wire_producers.get(&vid) {
                            let p_r = node_to_r[&p_pos];
                            if p_r != c_r {
                                pair_ordered.insert((p_r, c_r));
                                pair_wires.entry((p_r, c_r)).or_default().insert(vid, bytes);
                            }
                        }
                    }
                }
            }
            let mut published = BTreeSet::new();
            for (p_r, c_r) in pair_ordered {
                let mut global = 0u64;
                if let Some(ws) = pair_wires.get(&(p_r, c_r)) {
                    for (&vid, &b) in ws {
                        global += b;
                        if published.insert((p_r, vid)) {
                            global += b;
                        }
                    }
                }
                let mut edge = DagMaterializationEdge::ordering(p_r, c_r);
                edge.traffic = TransferBytes { global, l2: 0 };
                dag_edges.push(edge);
            }

            let dag = DagPlanCandidate {
                id: format!("bf_{}", all.len()),
                exchanges: Vec::new(),
                nodes: dag_nodes,
                edges: dag_edges,
            };
            let cost = evaluate_dag_plan_critical_path_with_resources(&dag, physics, resources)
                .expect("oracle DAG must evaluate");
            let wall = cost.predicted_us().expect("oracle DAG must be priced");
            all.insert(identity.clone(), wall);
            if wall < best {
                best = wall;
                tied.clear();
                tied.insert(identity);
            } else if wall == best {
                tied.insert(identity);
            }

            let Some(pos) = (0..k).rev().find(|&i| idx[i] + 1 < offers[&part[i]].len()) else {
                break;
            };
            idx[pos] += 1;
            idx[pos + 1..].fill(0);
        }
    }
    (best, tied, all)
}

/// Decode EVERY raw ID in `PlanMinima::iter()` into its exact `PlanIdentity`
/// using production's `arena`, `IdealTransitionObserver`, and `chosen_alternatives`
/// (with zero filtering by optimal cost).
fn decode_minima_for_single_surviving_prefix_per_cut(
    result: &seismic_schedule::planning::partition::GlobalPartitionSearchResult,
    offers: &BTreeMap<Vec<usize>, Vec<RegionAlternative>>,
    terminal_observer: &[(Vec<usize>, Vec<usize>, Vec<Vec<usize>>)],
) -> BTreeSet<PlanIdentity> {
    decode_minima_with_cut_survivors(result, offers, terminal_observer, &BTreeMap::new())
}

fn decode_minima_with_cut_survivors(
    result: &seismic_schedule::planning::partition::GlobalPartitionSearchResult,
    offers: &BTreeMap<Vec<usize>, Vec<RegionAlternative>>,
    terminal_observer: &[(Vec<usize>, Vec<usize>, Vec<Vec<usize>>)],
    cut_survivors: &BTreeMap<usize, Vec<Vec<usize>>>,
) -> BTreeSet<PlanIdentity> {
    let spec_to_span: BTreeMap<String, Vec<usize>> = offers
        .iter()
        .flat_map(|(span, alts)| alts.iter().map(move |a| (alt_spec_id(a), span.clone())))
        .collect();
    let alt_id_to_info: BTreeMap<usize, (Vec<usize>, String)> = result
        .arena
        .iter()
        .map(|(aid, alt)| {
            let sid = alt_spec_id(alt);
            let span = spec_to_span[&sid].clone();
            (aid.0, (span, sid))
        })
        .collect();
    let span_first_alt: BTreeMap<Vec<usize>, usize> = {
        let mut m = BTreeMap::new();
        for (&aid, (span, _)) in &alt_id_to_info {
            m.entry(span.clone()).or_insert(aid);
        }
        m
    };

    let mut grouped_obs: BTreeMap<(usize, Vec<usize>), Vec<Vec<Vec<usize>>>> = BTreeMap::new();
    for (from_ideal, group, prefix_regions) in terminal_observer {
        grouped_obs
            .entry((from_ideal.len(), group.clone()))
            .or_default()
            .push(prefix_regions.clone());
    }

    let minima = match result.decision.outcome() {
        DecisionOutcome::Priced { minima, .. } | DecisionOutcome::Observed { minima, .. } => minima,
        other => panic!("expected Priced or Observed, got {other:?}"),
    };

    let mut decoded = BTreeSet::new();
    for raw_id in minima.iter() {
        let (base, twin_alts) = match raw_id.split_once('~') {
            Some((b, t)) => (
                b,
                Some(
                    t.split('.')
                        .map(|s| s.parse::<usize>().expect("twin AlternativeId"))
                        .collect::<Vec<_>>(),
                ),
            ),
            None => (raw_id.as_str(), None),
        };
        let (coord, replay_alts) = match base.split_once("_d") {
            Some((c, rest)) => (
                c,
                Some(
                    rest.split("_d")
                        .map(|s| s.parse::<usize>().expect("replay AlternativeId"))
                        .collect::<Vec<_>>(),
                ),
            ),
            None => (base, None),
        };
        let parts: Vec<&str> = coord.split('_').collect();
        let sidx: usize = parts[1].strip_prefix('s').unwrap().parse().unwrap();
        let start: usize = parts[2].strip_prefix("from").unwrap().parse().unwrap();
        let last_alt: usize = parts[3].strip_prefix('a').unwrap().parse().unwrap();

        let mut alt_ids = if let Some(replay) = replay_alts {
            replay
        } else if start == 0 {
            vec![last_alt]
        } else if let Some(survivors) = cut_survivors.get(&start) {
            let mut ids = survivors[sidx].clone();
            ids.push(last_alt);
            ids
        } else if base == result.winning_dag.id {
            result.chosen_alternatives.iter().map(|a| a.0).collect()
        } else {
            let group = &alt_id_to_info[&last_alt].0;
            let seen = &grouped_obs[&(start, group.clone())];
            let group_alt_count = offers[group].len();
            let prefix_regions = &seen[sidx * group_alt_count];
            let mut ids: Vec<usize> = prefix_regions[..prefix_regions.len() - 1]
                .iter()
                .map(|r| span_first_alt[r])
                .collect();
            ids.push(last_alt);
            ids
        };

        if let Some(twins) = twin_alts {
            for t in twins {
                let (t_span, _) = &alt_id_to_info[&t];
                let slot = alt_ids
                    .iter_mut()
                    .find(|aid| &alt_id_to_info[aid].0 == t_span)
                    .expect("twin span matches one region");
                *slot = t;
            }
        }
        let identity: PlanIdentity = alt_ids.iter().map(|aid| alt_id_to_info[aid].clone()).collect();
        assert!(decoded.insert(identity), "duplicate decoded identity for {raw_id}");
    }
    decoded
}

fn run_search(
    nodes: &[StepOperatorNode],
    predecessors: &[Vec<usize>],
    physics: &DevicePhysics,
    offers: &BTreeMap<Vec<usize>, Vec<RegionAlternative>>,
) -> (
    seismic_schedule::planning::partition::GlobalPartitionSearchResult,
    Vec<(Vec<usize>, Vec<usize>, Vec<Vec<usize>>)>,
) {
    let resources = ResourceGraph::from_physics(physics);
    let terminal_obs: RefCell<Vec<(Vec<usize>, Vec<usize>, Vec<Vec<usize>>)>> =
        RefCell::new(Vec::new());
    let observer_fn = |tr: ProductionIdealTransition| {
        if tr.to_ideal.len() == nodes.len() {
            terminal_obs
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
    .expect("search_optimal_partition_plan_with_resources must succeed");
    (result, terminal_obs.into_inner())
}

// ============================================================================
// Test 1: Issued Action -> Physical Demand & Calibrated Evidence Traceability
// ============================================================================

#[test]
fn h4_issued_action_traces_to_exact_physical_demand_and_calibrated_evidence() {
    // Two distinct calibrated physics profiles over the EXACT SAME candidate set:
    // - Profile A: fast compute (32_000 GFLOP/s), slow DRAM (250 GB/s) -> compute-heavy / low-DRAM candidate wins.
    // - Profile B: slow compute (4_000 GFLOP/s), fast DRAM (2_000 GB/s) -> DRAM-heavy / low-compute candidate wins.
    let rates_a = FixedRates {
        dram_gb_s: 250.0,
        l2_gb_s: 1000.0,
        vec_gflops: 32_000.0,
        smem_gb_s: 2000.0,
        launch_ns: 500.0, // 0.5 µs
    };
    let rates_b = FixedRates {
        dram_gb_s: 2000.0,
        l2_gb_s: 4000.0,
        vec_gflops: 4_000.0,
        smem_gb_s: 2000.0,
        launch_ns: 500.0, // 0.5 µs
    };

    let wire_01 = RegionValueId(11);
    let nodes = [
        make_node(0, "stage0", None, Some((wire_01, 250_000))),
        make_node(1, "stage1", Some((wire_01, 250_000)), None),
    ];
    let order = [vec![], vec![0]];

    // Candidate 1 (`compute_heavy`): 64e6 ops, 500_000 B DRAM, 2_000_000 B L2, 16_384 B SMEM
    // Candidate 2 (`dram_heavy`):    8e6 ops, 4_000_000 B DRAM, 0 B L2, 0 B SMEM
    let demand_compute = AltDemand {
        vec_ops: 64e6,
        global_bytes: 500_000,
        l2_bytes: 2_000_000,
        static_smem_bytes: 16_384,
        ..Default::default()
    };
    let demand_dram = AltDemand {
        vec_ops: 8e6,
        global_bytes: 4_000_000,
        l2_bytes: 0,
        static_smem_bytes: 0,
        ..Default::default()
    };
    let demand_tail = AltDemand {
        vec_ops: 16e6,
        global_bytes: 500_000,
        l2_bytes: 0,
        static_smem_bytes: 0,
        ..Default::default()
    };

    for (label, rates, expected_winner_id, expected_demand) in [
        ("compute_fast_dram_slow", rates_a, "cand_compute_heavy", demand_compute),
        ("dram_fast_compute_slow", rates_b, "cand_dram_heavy", demand_dram),
    ] {
        let physics = fixed_physics(rates);
        let resources = ResourceGraph::from_physics(&physics);

        // Verify zero ungrounded heuristic override: test both proposal orders AND
        // deliberately misleading diagnostic labels ("heuristic_preferred" vs "fallback").
        for reverse in [false, true] {
            let mut n0_alts = vec![
                make_alt("cand_compute_heavy", "fallback_label", demand_compute),
                make_alt("cand_dram_heavy", "heuristic_preferred_label", demand_dram),
            ];
            if reverse {
                n0_alts.reverse();
            }
            let mut offers = BTreeMap::new();
            offers.insert(vec![0], n0_alts);
            offers.insert(vec![1], vec![make_alt("tail_stage", "tail", demand_tail)]);
            // Cover the legally fusible `[0, 1]` wire span with a strictly slower fused
            // alternative so search coverage is 100% closed with zero `SearchCoverage` gap.
            offers.insert(
                vec![0, 1],
                vec![make_alt(
                    "fused_01_slow",
                    "slow_fused",
                    AltDemand {
                        vec_ops: 512e6,
                        global_bytes: 50_000_000,
                        ..Default::default()
                    },
                )],
            );

            let (result, _) = run_search(&nodes, &order, &physics, &offers);

            // 1. Authorized unique optimum matches issued `winning_dag`.
            assert_eq!(
                result.decision.unique_plan_id().expect("unique calibrated optimum"),
                result.winning_dag.id,
                "{label} (reverse={reverse}): unique_plan_id must equal winning_dag.id"
            );
            result
                .decision
                .authorize(&result.winning_dag.id)
                .expect("winning_dag must be authorized");
            assert_eq!(
                result.winning_dag.nodes[0].id, expected_winner_id,
                "{label} (reverse={reverse}): physical rates must dictate winner independent of order/labels"
            );

            // 2. Direct bit-for-bit replay of `winning_dag` through
            //    `evaluate_dag_plan_critical_path_with_resources` reproduces `winning_cost`.
            let reevaluated = evaluate_dag_plan_critical_path_with_resources(
                &result.winning_dag,
                &physics,
                &resources,
            )
            .expect("winning_dag must re-evaluate cleanly");
            assert_eq!(reevaluated, result.winning_cost);

            // 3. Exact closed-form derivation from physical demand & calibrated rates:
            let launch_us = rates.launch_ns / 1000.0;
            let expected_node0_compute = expected_demand.vec_ops / (rates.vec_gflops * 1000.0);
            let expected_node0_dram = expected_demand.global_bytes as f64 / (rates.dram_gb_s * 1000.0);
            let expected_node0_l2 = expected_demand.l2_bytes as f64 / (rates.l2_gb_s * 1000.0);
            // StagedPerCta charges read + write of static_smem_bytes (= 2 * static_smem_bytes).
            let expected_node0_smem =
                (2 * u64::from(expected_demand.static_smem_bytes)) as f64 / (rates.smem_gb_s * 1000.0);
            let expected_node0_us = expected_node0_compute
                .max(expected_node0_dram)
                .max(expected_node0_l2)
                .max(expected_node0_smem)
                + launch_us;

            let expected_wire_bytes = 2 * 250_000_u64; // 1 write + 1 read across cut
            let expected_wire_us = expected_wire_bytes as f64 / (rates.dram_gb_s * 1000.0);

            let expected_node1_compute = demand_tail.vec_ops / (rates.vec_gflops * 1000.0);
            let expected_node1_dram = demand_tail.global_bytes as f64 / (rates.dram_gb_s * 1000.0);
            let expected_node1_us = expected_node1_compute.max(expected_node1_dram) + launch_us;

            let expected_total_wall = expected_node0_us + expected_wire_us + expected_node1_us;

            assert_eq!(
                result.winning_cost.node_costs()[0].predicted_critical_path_us,
                expected_node0_us,
                "{label}: node 0 cost must trace directly to demand / calibrated rate"
            );
            assert_eq!(
                result.winning_cost.node_costs()[1].predicted_critical_path_us,
                expected_node1_us,
                "{label}: node 1 cost must trace directly to demand / calibrated rate"
            );
            assert_eq!(
                result.winning_cost.predicted_us().unwrap(),
                expected_total_wall,
                "{label}: winning DAG wall time must trace exactly to demand + wire + launch"
            );
            assert_eq!(
                result.winning_dag.edges[0].traffic.global, expected_wire_bytes,
                "{label}: materialized wire traffic must match exact wire byte size"
            );
            assert_eq!(
                result.winning_dag.nodes[0].residency,
                expected_demand.loaded.map(|mut r| {
                    r.static_shared_bytes = expected_demand.static_smem_bytes;
                    r
                }),
                "{label}: issued launch must carry exact loaded residency evidence"
            );
        }
    }
}

// ============================================================================
// Test 2: Full Exact Tie-Set Preservation & Authorize / Unique-ID Soundness
// ============================================================================

#[test]
fn h4_full_tie_set_preserved_and_authorize_accepts_all_minima_rejects_non_minima() {
    // Connect `0 --(wire v01, 0 B)--> 1 <--(shared s12)--> 2` so EVERY contiguous
    // multi-node span (`[0, 1]`, `[1, 2]`, `[0, 1, 2]`) is legally fusible with
    // zero non-contiguous spans and zero SearchCoverage gaps.
    let wire_01 = RegionValueId(50);
    let mut r1 = make_node(1, "r1", Some((wire_01, 0)), None);
    r1.shared_input_key = Some("s12".into());
    let mut r2 = make_node(2, "r2", None, None);
    r2.shared_input_key = Some("s12".into());
    let nodes = [make_node(0, "r0", None, Some((wire_01, 0))), r1, r2];
    // `0 -> 1` in parallel with DRAM-bound `2`.
    let order = [vec![], vec![0], vec![]];

    let mut offers = BTreeMap::new();
    offers.insert(
        vec![0],
        vec![
            make_alt("r0_a", "a", AltDemand { vec_ops: 16e6, ..Default::default() }),
            make_alt("r0_b", "b", AltDemand { vec_ops: 16e6, ..Default::default() }),
            make_alt("r0_slow", "s", AltDemand { vec_ops: 32e6, ..Default::default() }),
        ],
    );
    offers.insert(
        vec![1],
        vec![
            make_alt("r1_a", "a", AltDemand { vec_ops: 16e6, ..Default::default() }),
            make_alt("r1_slow", "s", AltDemand { vec_ops: 32e6, ..Default::default() }),
        ],
    );
    // Multi-node fused `[0, 1]` ties singleton `[0]+[1]` when paired with parallel `[2]`!
    offers.insert(
        vec![0, 1],
        vec![
            make_alt("fused01_fast", "f", AltDemand { vec_ops: 32e6, ..Default::default() }),
            make_alt("fused01_too_slow", "fs", AltDemand { vec_ops: 320e6, ..Default::default() }),
        ],
    );
    // Node 2 sets wall_us = 10.0 + 1.0 = 11.0 µs for all tied covers; `r2_slower` is 15.0 µs.
    offers.insert(
        vec![2],
        vec![
            make_alt("r2_tie_0", "d0", AltDemand { global_bytes: 10_000_000, ..Default::default() }),
            make_alt("r2_tie_1", "d1", AltDemand { global_bytes: 10_000_000, ..Default::default() }),
            make_alt("r2_slower", "ds", AltDemand { global_bytes: 14_000_000, ..Default::default() }),
        ],
    );
    offers.insert(
        vec![1, 2],
        vec![make_alt(
            "fused12_slower",
            "f12s",
            AltDemand {
                global_bytes: 15_000_000,
                ..Default::default()
            },
        )],
    );
    // Full-graph fused `[0, 1, 2]` also ties at exact `11.0 µs`, alongside a strictly slower rival!
    offers.insert(
        vec![0, 1, 2],
        vec![
            make_alt("fused012_tie", "fg", AltDemand { global_bytes: 10_000_000, ..Default::default() }),
            make_alt("fused012_slower", "fgs", AltDemand { global_bytes: 12_000_000, ..Default::default() }),
        ],
    );

    // Part A: Fixed calibrated rates -> `DecisionOutcome::Priced`.
    {
        let physics = fixed_physics(exact_tie_rates());
        let resources = ResourceGraph::from_physics(&physics);
        let (expected_wall, expected_tied, all_walls) =
            brute_force_tied_identities(&nodes, &order, &physics, &resources, &offers);
        let (result, obs) = run_search(&nodes, &order, &physics, &offers);

        let DecisionOutcome::Priced { minima, wall_us } = result.decision.outcome() else {
            panic!("expected Priced outcome, got {:?}", result.decision);
        };
        assert_eq!(*wall_us, expected_wall);
        assert_eq!(expected_wall, 11.0);
        // 3*2*2 (singletons) + 1*2 (fused [0,1] + [2]) + 1 (fused [0,1,2]) = 15 exact ties!
        assert_eq!(expected_tied.len(), 15);
        assert_eq!(minima.checked_len(), Some(15));

        let decoded = decode_minima_for_single_surviving_prefix_per_cut(&result, &offers, &obs);
        assert_eq!(decoded, expected_tied, "minima must retain the FULL exact tie set");

        // `unique_plan_id()` MUST return `Err("15 calibrated minima")` — never claim uniqueness!
        assert_eq!(
            result.decision.unique_plan_id(),
            Err("15 calibrated minima".to_string())
        );

        // `authorize` accepts EVERY member of `minima` and rejects every non-member / slower plan!
        let all_min_ids: BTreeSet<String> = minima.iter().collect();
        assert_eq!(all_min_ids.len(), 15);
        assert!(all_min_ids.contains(&result.winning_dag.id));
        for id in &all_min_ids {
            result
                .decision
                .authorize(id)
                .unwrap_or_else(|e| panic!("tie-set member `{id}` must authorize: {e}"));
        }

        // Find arena IDs of strictly slower alternatives (`fused012_slower`, `r2_slower`, `fused01_too_slow`)
        // and verify every forged / strictly slower plan ID is rejected by `authorize`.
        let slower_arena_ids: Vec<usize> = result
            .arena
            .iter()
            .filter_map(|(aid, alt)| {
                matches!(
                    alt_spec_id(alt).as_str(),
                    "fused012_slower" | "r2_slower" | "fused01_too_slow"
                )
                .then_some(aid.0)
            })
            .collect();
        assert_eq!(slower_arena_ids.len(), 3);
        for slow_aid in slower_arena_ids {
            let forged_direct = format!("p3_s0_from0_a{slow_aid}_k1");
            let forged_twin = format!("{}~{slow_aid}", result.winning_dag.id);
            let forged_replay = format!("{}_d{slow_aid}", result.winning_dag.id);
            for bad in [forged_direct, forged_twin, forged_replay] {
                assert!(
                    !minima.contains(&bad),
                    "strictly slower rival `{bad}` must never be in minima"
                );
                assert!(
                    result.decision.authorize(&bad).is_err(),
                    "strictly slower rival `{bad}` must fail authorize"
                );
            }
        }
        assert!(result.decision.authorize("nonexistent_plan_id").is_err());

        // Confirm every non-winning plan in `all_walls` is strictly slower than `expected_wall`.
        for (id, &w) in &all_walls {
            if !expected_tied.contains(id) {
                assert!(w > expected_wall);
            }
        }
    }

    // Part B: Sampled calibrated rates -> `DecisionOutcome::Observed` preserves full tie set
    // and refuses to fabricate a unique optimum.
    {
        let physics = sampled_physics();
        let resources = ResourceGraph::from_physics(&physics);
        // Simple 2-node serial graph with exact ties + strictly slower rival under sampled rates.
        let s_nodes = [make_node(0, "s0", None, None), make_node(1, "s1", None, None)];
        let s_order = [vec![], vec![0]];
        let mut s_offers = BTreeMap::new();
        s_offers.insert(
            vec![0],
            vec![
                make_alt("v_tie_0", "v0", AltDemand { vec_ops: 32e6, ..Default::default() }),
                make_alt("v_tie_1", "v1", AltDemand { vec_ops: 32e6, ..Default::default() }),
                make_alt("v_slow", "vs", AltDemand { vec_ops: 96e6, ..Default::default() }),
            ],
        );
        s_offers.insert(
            vec![1],
            vec![
                make_alt("t_tie_0", "t0", AltDemand { vec_ops: 16e6, ..Default::default() }),
                make_alt("t_tie_1", "t1", AltDemand { vec_ops: 16e6, ..Default::default() }),
            ],
        );
        let (expected_wall, expected_tied, _) =
            brute_force_tied_identities(&s_nodes, &s_order, &physics, &resources, &s_offers);
        let (result, obs) = run_search(&s_nodes, &s_order, &physics, &s_offers);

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
        assert_eq!(*nominal_us, expected_wall);
        assert!(*order_uncertain);
        assert!(fastest_us < nominal_us && nominal_us < slowest_us);
        assert!(rival_fastest_us.is_finite());
        assert_eq!(minima.checked_len(), Some(4));
        // Under sampled rates (`varies == true`), distinct launch IDs (`v_tie_0` = aid 0,
        // `v_tie_1` = aid 1) both survive cut 1 while `v_slow` (aid 2) is strictly dominated.
        let cut1_survivors = BTreeMap::from([(1usize, vec![vec![0usize], vec![1usize]])]);
        let decoded = decode_minima_with_cut_survivors(&result, &s_offers, &obs, &cut1_survivors);
        assert_eq!(decoded, expected_tied);
        for id in minima.iter() {
            result.decision.authorize(&id).expect("Observed co-minimum must authorize");
        }
        assert!(
            result.decision.unique_plan_id().is_err(),
            "Observed tie set must never claim uniqueness"
        );
    }
}

// ============================================================================
// Test 3: Explicit Lexicographic Secondary Tie-Break Rule (Permutation-Checked)
//
// Production tie-break order at equal `effective_wall_us`:
//   1. `critical_path_us` (span)
//   2. `materialized_bytes`
//   3. `total_work_us`
//   4. `total_launch_count`
//   5. canonical admission order (for complete 5-tuple exact twins)
// ============================================================================

#[test]
fn h4_secondary_tie_break_hierarchy_is_explicit_and_permutation_invariant() {
    let physics = fixed_physics(exact_tie_rates());

    // ------------------------------------------------------------------------
    // Tier 1 beats Tier 2 & Tier 4: `critical_path_us` beats `materialized_bytes` & `launch_count`
    // ------------------------------------------------------------------------
    {
        let wire_01 = RegionValueId(21);
        let mut p1 = make_node(1, "p1", Some((wire_01, 500_000)), None);
        p1.shared_input_key = Some("s12".into());
        let mut p2 = make_node(2, "p2", None, None);
        p2.shared_input_key = Some("s12".into());
        let nodes = [make_node(0, "p0", None, Some((wire_01, 500_000))), p1, p2];
        let order = [vec![], vec![0], vec![]];

        // Unfused `[0] -> [1]` + parallel `[2]`:
        // - `[0]`: 4M B DRAM + 1 µs launch = 5.0 µs
        // - wire `0 -> 1`: 2 * 500_000 B = 1M B = 1.0 µs working-set transfer (`materialized_bytes = 500_000`)
        // - `[1]`: 1M B DRAM + 1 µs launch = 2.0 µs
        // - `[2]`: 6M B DRAM + 1 µs launch = 7.0 µs
        // => chain span = 8.0 µs, total DRAM = 4 + 1 + 6 = 11.0 µs -> `wall = 11.0`, `span = 8.0`, `bytes > 0`, `launches = 3`.
        //
        // Fused `[0, 1, 2]`:
        // - 10M B DRAM + 1 µs launch = 11.0 µs
        // => `wall = 11.0`, `span = 11.0`, `bytes = 0`, `launches = 1`.
        //
        // Cover legal `[0, 1]` and `[1, 2]` spans with strictly slower alternatives so search is closed.
        let mut offers = BTreeMap::new();
        offers.insert(vec![0], vec![make_alt("n0", "n0", AltDemand { global_bytes: 4_000_000, ..Default::default() })]);
        offers.insert(vec![1], vec![make_alt("n1", "n1", AltDemand { global_bytes: 1_000_000, ..Default::default() })]);
        offers.insert(vec![2], vec![make_alt("n2", "n2", AltDemand { global_bytes: 6_000_000, ..Default::default() })]);
        offers.insert(vec![0, 1], vec![make_alt("f01_slow", "f01", AltDemand { global_bytes: 20_000_000, ..Default::default() })]);
        offers.insert(vec![1, 2], vec![make_alt("f12_slow", "f12", AltDemand { global_bytes: 20_000_000, ..Default::default() })]);
        offers.insert(
            vec![0, 1, 2],
            vec![make_alt("fused012", "f", AltDemand { global_bytes: 10_000_000, ..Default::default() })],
        );

        let (result, _) = run_search(&nodes, &order, &physics, &offers);
        let DecisionOutcome::Priced { minima, wall_us } = result.decision.outcome() else {
            panic!("expected Priced outcome");
        };
        assert_eq!(*wall_us, 11.0);
        assert_eq!(minima.checked_len(), Some(2));
        assert_eq!(result.decision.unique_plan_id(), Err("2 calibrated minima".into()));
        for id in minima.iter() {
            result.decision.authorize(&id).unwrap();
        }
        // Smaller `critical_path_us` (8.0 < 11.0) wins `winning_dag` even with larger `materialized_bytes` and `launch_count`!
        assert_eq!(result.winning_cost.effective_wall_us, 11.0);
        assert_eq!(result.winning_cost.critical_path_us, 8.0);
        assert_eq!(result.total_launch_count, 3);
    }

    // ------------------------------------------------------------------------
    // Tier 2 beats Tier 3: `materialized_bytes` beats `total_work_us`
    // ------------------------------------------------------------------------
    {
        let wire_01 = RegionValueId(22);
        let nodes = [
            make_node(0, "p0", None, Some((wire_01, 500_000))),
            make_node(1, "p1", Some((wire_01, 500_000)), None),
            make_node(2, "p2", None, None),
        ];
        let order = [vec![], vec![0], vec![]];

        // Node 2 fixes `wall = 11.0`, `span = 11.0` (`10M B DRAM + 1 µs launch`).
        // - Fused `[0, 1]` + `[2]`: wire elided (`materialized_bytes = 0`), `[0, 1]` takes 4.0 + 1.0 = 5.0 µs -> `total_work = 16.0`.
        // - Unfused `[0]` + `[1]` + `[2]`: wire materialized (`1M B = 1.0 µs`), `[0]` = 1.5 µs, `[1]` = 1.5 µs -> chain = 4.0 µs,
        //   total DRAM = 10 + 1 = 11.0 µs, `wall = 11.0`, `span = 11.0`, `total_work = 15.0 < 16.0`!
        let mut offers = BTreeMap::new();
        offers.insert(vec![0], vec![make_alt("n0", "n0", AltDemand { vec_ops: 8e6, ..Default::default() })]);
        offers.insert(vec![1], vec![make_alt("n1", "n1", AltDemand { vec_ops: 8e6, ..Default::default() })]);
        offers.insert(vec![0, 1], vec![make_alt("fused01", "f", AltDemand { vec_ops: 64e6, ..Default::default() })]);
        offers.insert(vec![2], vec![make_alt("n2", "n2", AltDemand { global_bytes: 10_000_000, ..Default::default() })]);

        let (result, _) = run_search(&nodes, &order, &physics, &offers);
        let DecisionOutcome::Priced { minima, wall_us } = result.decision.outcome() else {
            panic!("expected Priced outcome");
        };
        assert_eq!(*wall_us, 11.0);
        assert_eq!(minima.checked_len(), Some(2));
        assert_eq!(result.decision.unique_plan_id(), Err("2 calibrated minima".into()));
        for id in minima.iter() {
            result.decision.authorize(&id).unwrap();
        }
        // Lower `materialized_bytes` (0) beats lower `total_work_us` (15.0 < 16.0)!
        assert_eq!(result.winning_cost.effective_wall_us, 11.0);
        assert_eq!(result.winning_cost.critical_path_us, 11.0);
        assert_eq!(result.winning_cost.total_work_us, 16.0);
        assert_eq!(result.winning_dag.nodes[0].id, "fused01");
    }

    // ------------------------------------------------------------------------
    // Tier 3 beats Tier 4 + All 6 Permutations: `total_work_us` beats `total_launch_count`
    // ------------------------------------------------------------------------
    {
        let mut p1 = make_node(1, "p1", None, None);
        p1.shared_input_key = Some("s12".into());
        let mut p2 = make_node(2, "p2", None, None);
        p2.shared_input_key = Some("s12".into());
        let nodes = [make_node(0, "p0", None, None), p1, p2];
        let order = [vec![], vec![], vec![]];

        // Node 0 fixes `wall = 10.0`, `span = 10.0`, `materialized_bytes = 0` (`9M B + 1 µs`).
        // - Unfused `[0], [1](low), [2]`: 3 launches, `total_work = 10 + 2 + 2 = 14.0` (WINNER!)
        // - Fused `[0], [1, 2]`: 2 launches, `total_work = 10 + 6 = 16.0` (fewer launches, more work!)
        // - Unfused `[0], [1](high), [2]`: 3 launches, `total_work = 10 + 5 + 2 = 17.0`
        let n1_low = make_alt("n1_low_work", "l", AltDemand { vec_ops: 16e6, ..Default::default() });
        let n1_mid = make_alt("n1_mid_work", "m", AltDemand { vec_ops: 48e6, ..Default::default() });
        let n1_high = make_alt("n1_high_work", "h", AltDemand { vec_ops: 64e6, ..Default::default() });
        let n1_pool = [n1_low, n1_mid, n1_high];
        let perms = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        for perm in perms {
            let mut offers = BTreeMap::new();
            offers.insert(vec![0], vec![make_alt("n0", "n0", AltDemand { global_bytes: 9_000_000, ..Default::default() })]);
            offers.insert(vec![1], perm.iter().map(|&i| n1_pool[i].clone()).collect());
            offers.insert(vec![2], vec![make_alt("n2", "n2", AltDemand { vec_ops: 16e6, ..Default::default() })]);
            offers.insert(
                vec![1, 2],
                vec![make_alt("fused12_fewer_launches", "f12", AltDemand { vec_ops: 80e6, ..Default::default() })],
            );

            let (result, _) = run_search(&nodes, &order, &physics, &offers);
            let DecisionOutcome::Priced { minima, wall_us } = result.decision.outcome() else {
                panic!("expected Priced outcome");
            };
            assert_eq!(*wall_us, 10.0);
            assert_eq!(minima.checked_len(), Some(4));
            assert_eq!(result.decision.unique_plan_id(), Err("4 calibrated minima".into()));
            for id in minima.iter() {
                result.decision.authorize(&id).unwrap();
            }
            // Under EVERY permutation, `n1_low_work` (`total_work = 14.0`, 3 launches)
            // beats both `fused12_fewer_launches` (`total_work = 16.0`, 2 launches) and higher-work singletons!
            assert_eq!(result.winning_cost.total_work_us, 14.0, "perm={perm:?}");
            assert_eq!(result.total_launch_count, 3, "perm={perm:?}");
            assert_eq!(result.winning_dag.nodes[1].id, "n1_low_work", "perm={perm:?}");
        }
    }

    // ------------------------------------------------------------------------
    // Tier 4: `total_launch_count` breaks ties when `(wall, span, bytes, work)` all tie
    // ------------------------------------------------------------------------
    {
        let wire_01 = RegionValueId(24);
        let nodes = [
            make_node(0, "p0", None, Some((wire_01, 0))),
            make_node(1, "p1", Some((wire_01, 0)), None),
        ];
        let order = [vec![], vec![0]];

        // Unfused `[0] -> [1]`: each `16e6 ops (1 µs) + 1 µs launch = 2.0 µs` -> `wall = 4.0`, `span = 4.0`, `bytes = 0`, `work = 4.0`, `launches = 2`.
        // Fused `[0, 1]`: `48e6 ops (3 µs) + 1 µs launch = 4.0 µs` -> `wall = 4.0`, `span = 4.0`, `bytes = 0`, `work = 4.0`, `launches = 1`.
        let mut offers = BTreeMap::new();
        offers.insert(vec![0], vec![make_alt("n0", "n0", AltDemand { vec_ops: 16e6, ..Default::default() })]);
        offers.insert(vec![1], vec![make_alt("n1", "n1", AltDemand { vec_ops: 16e6, ..Default::default() })]);
        offers.insert(vec![0, 1], vec![make_alt("fused01_1launch", "f", AltDemand { vec_ops: 48e6, ..Default::default() })]);

        let (result, _) = run_search(&nodes, &order, &physics, &offers);
        let DecisionOutcome::Priced { minima, wall_us } = result.decision.outcome() else {
            panic!("expected Priced outcome");
        };
        assert_eq!(*wall_us, 4.0);
        assert_eq!(minima.checked_len(), Some(2));
        assert_eq!(result.decision.unique_plan_id(), Err("2 calibrated minima".into()));
        for id in minima.iter() {
            result.decision.authorize(&id).unwrap();
        }
        assert_eq!(result.winning_cost.total_work_us, 4.0);
        assert_eq!(result.total_launch_count, 1);
        assert_eq!(result.winning_dag.nodes[0].id, "fused01_1launch");
    }

    // ------------------------------------------------------------------------
    // Tier 5: Complete 5-tuple exact twins — full observable equivalence across
    // EVERY member of the tie set and ALL 6 permutations!
    //
    // Production `compare_states` (`partition.rs:11989`/`14130`, `calibrated.rs:589`)
    // orders priced plans strictly by the 5-tuple
    // `(wall_us, critical_path_us, materialized_bytes, total_work_us, total_launch_count)`
    // and keeps the full tie set in `DecisionOutcome::Priced.minima` without
    // claiming uniqueness (`unique_plan_id()` returns `Err("3 calibrated minima")`).
    // When all 5 cost axes tie on exact twins, prove that:
    //   1. The full authorized tie set `BTreeSet<PlanIdentity>` is 100%
    //      permutation-invariant,
    //   2. Every member of the tie set (and every permutation's `winning_dag` /
    //      `winning_cost` / `winning_region_alternative`) is **observably
    //      equivalent** on every physical demand, execution payload, residency,
    //      continuation, effect barrier, and cost metric (differing ONLY in the
    //      opaque diagnostic `spec.id` / `plan_id` label!).
    // ------------------------------------------------------------------------
    {
        let nodes = [make_node(0, "p0", None, None), make_node(1, "p1", None, None)];
        let order = [vec![], vec![0]];
        let twins = [
            make_alt("twin_alpha", "a", AltDemand { vec_ops: 16e6, ..Default::default() }),
            make_alt("twin_beta", "b", AltDemand { vec_ops: 16e6, ..Default::default() }),
            make_alt("twin_gamma", "g", AltDemand { vec_ops: 16e6, ..Default::default() }),
        ];

        // First assert pairwise observable equivalence of every offered twin's
        // execution payload, continuation, effects, layout, fences, residency,
        // and physical demand (modulo only the diagnostic `id` string).
        let strip_launch_id = |mut spec: PhysicalCandidateSpec| -> PhysicalCandidateSpec {
            spec.id.clear();
            spec
        };
        let baseline_alt = &twins[0];
        for peer in &twins[1..] {
            assert_eq!(peer.alternative.payload, baseline_alt.alternative.payload);
            assert_eq!(peer.alternative.eligibility, baseline_alt.alternative.eligibility);
            assert_eq!(peer.continuation, baseline_alt.continuation);
            assert_eq!(peer.effects, baseline_alt.effects);
            assert_eq!(peer.local_layout, baseline_alt.local_layout);
            assert_eq!(peer.derived_fences, baseline_alt.derived_fences);
            assert_eq!(peer.exchange, baseline_alt.exchange);
            assert_eq!(peer.internal_edges, baseline_alt.internal_edges);
            assert_eq!(peer.launch_units.len(), baseline_alt.launch_units.len());
            for (pu, bu) in peer.launch_units.iter().zip(&baseline_alt.launch_units) {
                assert_eq!(pu.loaded, bu.loaded);
                assert_eq!(
                    strip_launch_id(pu.launch_payload.physical_spec.clone()),
                    strip_launch_id(bu.launch_payload.physical_spec.clone())
                );
            }
        }

        let perms = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        let mut baseline_outcome: Option<(
            f64,
            f64,
            f64,
            seismic_schedule::planner::DeviceServiceLoad,
            Vec<f64>,
            usize,
            usize,
            Vec<DagMaterializationEdge>,
            Vec<(PhysicalCandidateSpec, Option<FormedKernelResources>)>,
        )> = None;

        for perm in perms {
            let mut offers = BTreeMap::new();
            offers.insert(vec![0], perm.iter().map(|&i| twins[i].clone()).collect());
            offers.insert(
                vec![1],
                vec![make_alt("tail", "t", AltDemand { vec_ops: 16e6, ..Default::default() })],
            );

            let (result, obs) = run_search(&nodes, &order, &physics, &offers);
            let DecisionOutcome::Priced { minima, wall_us } = result.decision.outcome() else {
                panic!("expected Priced outcome");
            };
            assert_eq!(minima.checked_len(), Some(3));
            assert_eq!(result.decision.unique_plan_id(), Err("3 calibrated minima".into()));
            for id in minima.iter() {
                result.decision.authorize(&id).unwrap();
            }
            let decoded = decode_minima_for_single_surviving_prefix_per_cut(&result, &offers, &obs);
            let expected: BTreeSet<PlanIdentity> = ["twin_alpha", "twin_beta", "twin_gamma"]
                .into_iter()
                .map(|name| vec![(vec![0], name.to_string()), (vec![1], "tail".to_string())])
                .collect();
            assert_eq!(decoded, expected, "perm={perm:?}: full twin tie set must be invariant");

            // Every permutation's issued `winning_dag` and `winning_cost` must be
            // observably identical on EVERY cost, topology, demand, and residency axis!
            let normalized_nodes: Vec<(PhysicalCandidateSpec, Option<FormedKernelResources>)> =
                result
                    .winning_dag
                    .nodes
                    .iter()
                    .map(|n| (strip_launch_id(n.launch.clone()), n.residency))
                    .collect();
            let snapshot = (
                *wall_us,
                result.winning_cost.critical_path_us,
                result.winning_cost.total_work_us,
                result.winning_cost.service_load,
                result.winning_cost.earliest_finish_us.clone(),
                result.total_launch_count,
                result.region_count,
                result.winning_dag.edges.clone(),
                normalized_nodes,
            );
            if let Some(ref base) = baseline_outcome {
                assert_eq!(
                    &snapshot, base,
                    "perm={perm:?}: exact-twin winning execution must be observably equivalent across all permutations"
                );
            } else {
                baseline_outcome = Some(snapshot);
            }
            assert_eq!(
                result.winning_region_alternative(0).alternative.payload,
                baseline_alt.alternative.payload,
                "perm={perm:?}: winning execution payload must match exact-twin equivalence class"
            );
            assert!(
                expected.contains(&vec![
                    (vec![0], result.winning_dag.nodes[0].id.clone()),
                    (vec![1], result.winning_dag.nodes[1].id.clone()),
                ]),
                "perm={perm:?}: winning_dag must belong to the authorized tie set"
            );
        }
    }
}

// ============================================================================
// Test 4: Negative Controls — Dominated Rivals Excluded & Missing / Uncalibrated
// Evidence Fails Closed in `Decision::authorize` and `unique_plan_id`
// ============================================================================

#[test]
fn h4_negative_controls_dominated_rivals_excluded_and_missing_evidence_fails_closed() {
    let physics = fixed_physics(exact_tie_rates());
    let nodes = [make_node(0, "s0", None, None), make_node(1, "s1", None, None)];
    let order = [vec![], vec![0]];

    // Negative Control 1: Strictly dominated rival (even +1 FLOP slower) never enters tie set.
    {
        let mut offers = BTreeMap::new();
        offers.insert(
            vec![0],
            vec![
                make_alt("exact_best", "b", AltDemand { vec_ops: 16e6, ..Default::default() }),
                make_alt("eps_slower", "s", AltDemand { vec_ops: 16e6 + 1.0, ..Default::default() }),
            ],
        );
        offers.insert(vec![1], vec![make_alt("tail", "t", AltDemand { vec_ops: 16e6, ..Default::default() })]);

        let (result, _) = run_search(&nodes, &order, &physics, &offers);
        let DecisionOutcome::Priced { minima, .. } = result.decision.outcome() else {
            panic!("expected Priced outcome");
        };
        assert_eq!(minima.checked_len(), Some(1));
        assert_eq!(
            result.decision.unique_plan_id().unwrap(),
            result.winning_dag.id
        );
        assert_eq!(result.winning_dag.nodes[0].id, "exact_best");
        result.decision.authorize(&result.winning_dag.id).unwrap();
        let slow_aid = result
            .arena
            .iter()
            .find(|(_, a)| alt_spec_id(a) == "eps_slower")
            .unwrap()
            .0
            .0;
        let slow_replay = format!("{}_d{slow_aid}_d2", result.winning_dag.id);
        assert!(!minima.contains(&slow_replay));
        assert!(result.decision.authorize(&slow_replay).is_err());
    }

    // Negative Control 2: Missing service rate (`SYMBOLIC_DOMAIN` or `MOVEMENT_ACCESS`)
    // fails closed in `authorize` and `unique_plan_id`, even when a priced rival exists!
    for (case_name, mutate) in [
        (
            "symbolic_domain",
            Box::new(|alt: &mut RegionAlternative| {
                alt.launch_units[0].launch_payload.physical_spec.mark_symbolic();
            }) as Box<dyn Fn(&mut RegionAlternative)>,
        ),
        (
            "movement_access",
            Box::new(|alt: &mut RegionAlternative| {
                alt.launch_units[0]
                    .launch_payload
                    .physical_spec
                    .instruction_demand
                    .unresolved |= MissingServiceRates::MOVEMENT_ACCESS;
            }) as Box<dyn Fn(&mut RegionAlternative)>,
        ),
    ] {
        let mut unpriced = make_alt("unpriced_rival", "u", AltDemand { vec_ops: 8e6, ..Default::default() });
        mutate(&mut unpriced);
        let mut offers = BTreeMap::new();
        offers.insert(
            vec![0],
            vec![
                make_alt("priced_best", "p", AltDemand { vec_ops: 16e6, ..Default::default() }),
                unpriced,
            ],
        );
        offers.insert(vec![1], vec![make_alt("tail", "t", AltDemand { vec_ops: 16e6, ..Default::default() })]);

        let (result, _) = run_search(&nodes, &order, &physics, &offers);
        assert!(
            matches!(result.decision.outcome(), DecisionOutcome::NeedsEvidence(gaps) if !gaps.is_empty()),
            "{case_name}: missing service rate must produce NeedsEvidence, got {:?}",
            result.decision
        );
        assert!(
            result.decision.authorize(&result.winning_dag.id).is_err(),
            "{case_name}: authorize must fail closed when any rival lacks service rates"
        );
        assert!(
            result.decision.unique_plan_id().is_err(),
            "{case_name}: unique_plan_id must fail closed"
        );
    }

    // Negative Control 3: Missing loaded residency (`loaded = None`) fails closed!
    {
        let mut offers = BTreeMap::new();
        offers.insert(
            vec![0],
            vec![
                make_alt("formed", "f", AltDemand { vec_ops: 16e6, loaded: Some(default_loaded()), ..Default::default() }),
                make_alt("unformed", "u", AltDemand { vec_ops: 16e6, loaded: None, ..Default::default() }),
            ],
        );
        offers.insert(vec![1], vec![make_alt("tail", "t", AltDemand { vec_ops: 16e6, ..Default::default() })]);

        let (result, _) = run_search(&nodes, &order, &physics, &offers);
        let DecisionOutcome::NeedsEvidence(gaps) = result.decision.outcome() else {
            panic!("unformed candidate must yield NeedsEvidence, got {:?}", result.decision);
        };
        let has_formation_gap = gaps.iter().any(|g| match g {
            PlanObligation::Unpriced { plans, .. } => plans
                .iter()
                .flat_map(|r| r.observations())
                .any(|obs| !obs.formation.is_empty()),
            _ => false,
        });
        assert!(has_formation_gap, "missing residency must report a formation obligation");
        assert!(result.decision.authorize(&result.winning_dag.id).is_err());
        assert!(result.decision.unique_plan_id().is_err());
    }

    // Negative Control 4: Uncalibrated `DeviceSpec`-only search (`inspect_legal_partition_stream`)
    // rejects `SearchObjective::Optimize` AND fails closed on `SearchObjective::Qualify`.
    {
        #[derive(Clone, Debug)]
        struct QualWitness(u8, RegionAlternative);
        impl AdmittedRegion for QualWitness {
            fn canonical_key(&self) -> Vec<[u8; 32]> {
                vec![[self.0; 32]]
            }
            fn same_canonical_execution(&self, other: &Self) -> bool {
                self.0 == other.0
            }
            fn restore(&self) -> RegionAlternative {
                self.1.clone()
            }
        }

        let device = fixture_device();
        let opt_err = inspect_legal_partition_stream::<_, QualWitness>(
            &nodes,
            &device,
            &GlobalSearchConfig {
                objective: SearchObjective::Optimize,
                predecessors: Some(&order),
                ..Default::default()
            },
            |_, _| Ok(Vec::new()),
        )
        .expect_err("uncalibrated Optimize must fail closed");
        assert!(
            matches!(opt_err, PartitionError::InvalidProposal { ref detail } if detail.contains("DevicePhysics")),
            "expected DevicePhysics error, got {opt_err:?}"
        );

        let (qual_result, _) = inspect_legal_partition_stream(
            &nodes,
            &device,
            &GlobalSearchConfig {
                objective: SearchObjective::Qualify,
                predecessors: Some(&order),
                ..Default::default()
            },
            |ctx, emit| {
                if ctx.node_positions.len() == 1 {
                    let alt = make_alt(
                        "qual_alt",
                        "q",
                        AltDemand {
                            vec_ops: 16e6,
                            ..Default::default()
                        },
                    );
                    let w = QualWitness(ctx.node_positions[0] as u8, alt);
                    emit(RegionOffer::Single(w.restore().into_price(), w));
                }
                Ok(Vec::new())
            },
        )
        .expect("Qualify legality check succeeds")
        .complete();
        assert_eq!(
            qual_result.decision.outcome(),
            &DecisionOutcome::NeedsEvidence(vec![PlanObligation::QualificationOnly])
        );
        assert!(qual_result.decision.authorize(&qual_result.winning_dag.id).is_err());
        assert!(qual_result.decision.unique_plan_id().is_err());
    }

    // Negative Control 5: Work-envelope (`MissingServiceRates::GUARDED_WORK`):
    // - Overlapping envelopes fail closed with `PlanObligation::WorkEnvelopeOverlap`.
    // - Strictly separated envelopes yield `DecisionOutcome::Bounded`, authorizing ONLY the
    //   strictly separated winner and rejecting slower rivals.
    {
        let resources = ResourceGraph::from_physics(&physics);
        // Overlap case:
        // - `guarded_a`: global=6M with GUARDED_WORK -> lower=1.0 µs (zero-trip), upper=7.0 µs (full-trip)
        //   (+ tail 2.0 µs = [3.0, 9.0] µs)
        // - `exact_b`: global=5M -> exact=6.0 µs (+ tail 2.0 µs = 8.0 µs, inside [3.0, 9.0] -> OVERLAP!)
        let mut guarded_a = make_alt(
            "guarded_a",
            "ga",
            AltDemand {
                global_bytes: 6_000_000,
                ..Default::default()
            },
        );
        guarded_a.launch_units[0]
            .launch_payload
            .physical_spec
            .instruction_demand
            .unresolved = MissingServiceRates::GUARDED_WORK;

        let mut overlap_offers = BTreeMap::new();
        overlap_offers.insert(
            vec![0],
            vec![
                guarded_a,
                make_alt(
                    "exact_b",
                    "eb",
                    AltDemand {
                        global_bytes: 5_000_000,
                        ..Default::default()
                    },
                ),
            ],
        );
        overlap_offers.insert(
            vec![1],
            vec![make_alt("tail", "t", AltDemand { vec_ops: 16e6, ..Default::default() })],
        );
        let (overlap_res, _) = search_optimal_partition_plan_with_resources(
            &nodes,
            &physics,
            &resources,
            &GlobalSearchConfig {
                predecessors: Some(&order),
                ..Default::default()
            },
            |ctx| {
                Ok(RegionProposals::from(
                    overlap_offers
                        .get(ctx.node_positions)
                        .cloned()
                        .unwrap_or_default()
                        .into_iter()
                        .map(|a| (a, ()))
                        .collect::<Vec<_>>(),
                ))
            },
        )
        .unwrap();
        assert!(
            matches!(
                overlap_res.decision.outcome(),
                DecisionOutcome::NeedsEvidence(gaps)
                    if gaps.iter().any(|g| matches!(g, PlanObligation::WorkEnvelopeOverlap { .. }))
            ),
            "overlapping guarded work envelopes must fail closed, got {:?}",
            overlap_res.decision
        );
        assert!(overlap_res.decision.authorize(&overlap_res.winning_dag.id).is_err());
        assert!(overlap_res.decision.unique_plan_id().is_err());

        // Strict separation case:
        // - `guarded_fast`: global=2M with GUARDED_WORK -> [1.0, 3.0] (+ tail 2.0 = [3.0, 5.0])
        // - `exact_slow`:   global=10M -> exact=11.0 (+ tail 2.0 = 13.0 > 5.0 -> STRICT!)
        let mut guarded_fast = make_alt(
            "guarded_fast",
            "gf",
            AltDemand {
                global_bytes: 2_000_000,
                ..Default::default()
            },
        );
        guarded_fast.launch_units[0]
            .launch_payload
            .physical_spec
            .instruction_demand
            .unresolved = MissingServiceRates::GUARDED_WORK;

        let mut sep_offers = BTreeMap::new();
        sep_offers.insert(
            vec![0],
            vec![
                guarded_fast,
                make_alt(
                    "exact_slow",
                    "es",
                    AltDemand {
                        global_bytes: 10_000_000,
                        ..Default::default()
                    },
                ),
            ],
        );
        sep_offers.insert(
            vec![1],
            vec![make_alt("tail", "t", AltDemand { vec_ops: 16e6, ..Default::default() })],
        );
        let (sep_res, _) = search_optimal_partition_plan_with_resources(
            &nodes,
            &physics,
            &resources,
            &GlobalSearchConfig {
                predecessors: Some(&order),
                ..Default::default()
            },
            |ctx| {
                Ok(RegionProposals::from(
                    sep_offers
                        .get(ctx.node_positions)
                        .cloned()
                        .unwrap_or_default()
                        .into_iter()
                        .map(|a| (a, ()))
                        .collect::<Vec<_>>(),
                ))
            },
        )
        .unwrap();
        let DecisionOutcome::Bounded {
            plan,
            lower_us,
            upper_us,
            rival_lower_us,
            ..
        } = sep_res.decision.outcome()
        else {
            panic!("strictly separated work envelope must yield Bounded, got {:?}", sep_res.decision);
        };
        assert!(lower_us <= upper_us && upper_us < rival_lower_us);
        assert_eq!(plan, &sep_res.winning_dag.id);
        assert_eq!(sep_res.decision.unique_plan_id().unwrap(), sep_res.winning_dag.id);
        sep_res.decision.authorize(&sep_res.winning_dag.id).unwrap();
        assert!(sep_res.decision.authorize("p2_s1_from1_a2_k0").is_err());
    }
}
