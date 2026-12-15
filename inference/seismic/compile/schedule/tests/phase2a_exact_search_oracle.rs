//! Phase 2A Exact Search Unification & Algorithmic Scaling Oracle Suite:
//!
//! 1. Exhaustive small-DAG multi-strategy exact equivalence (unpruned brute-force
//!    oracle vs `OrderIdealDp` vs `OrderIdealDpWithDiffBounds` vs `OOfWRamDfsBnB`
//!    vs mid-DP spill-to-DFS `OrderIdealDpSpilledToDfsBnB`), permutation
//!    invariance under shuffled proposal order, and `#2` Challenger parity.
//! 2. Adversarial Astra `m4de3p` 2D Jackson `(0,0),(2,2)` vs `(0,2),(2,0)`
//!    counterexample (unit-level `certify_hidden_jackson_axes` + end-to-end
//!    `search_optimal_partition_plan` in both proposal orders).
//! 3. Adversarial binary64 `1 + 2^-52` reassociation trap (`add_up`/`add_down`/
//!    `sub_up` + `CutDifferenceBounds::vector_dominates` + end-to-end tie safety).
//! 4. Adversarial 33-choice independent service + mixed 16-stage guarded/unguarded
//!    chain + distinct-L2 drop-replay DFS-BnB challenger control.
//! 5. Repeated-block associative transfer squaring (`WitnessTree` 4-layer
//!    equivalence, 32-layer scaling, single-block `F2` loaded-residency mutation,
//!    4-state `solve_slot_mask_dp` brute-force oracle, and separator exact DP).
//! 6. Unified coupled search (`JointCouplingConfig`) with `GUARDED_WORK` and
//!    asymmetric 2D Jackson `(head, tail)` branches (zero S5 hard-fail).
//! 7. Multi-group 6x16 (= 16.7M raw product) non-Cartesian scaling benchmark.

use std::collections::BTreeMap;
use std::num::NonZeroU32;
use std::time::Instant;

use seismic_lang::types::DType;
use seismic_measure::links::{LinkCalibrationSource, ResolvedGroupLinkCurve};
use seismic_operand::{
    DeviceCapabilities, DevicePhysics, DeviceSpec, DialectVersionFloor, HardExecutionLimits,
    MemoryBackingKind, MemoryLevelRole, MemoryLevelSpec, OnChipHierarchySpec, PhysicalIdentity,
    PhysicalService, ReportedResidency, StorageCapabilities, SubgroupContract, SubgroupOps,
};
use seismic_schedule::physics::ResourceGraph;
use seismic_schedule::planner::makespan::{
    jackson_wall_bound, HeadTailEvent, PrefixServiceEvent, PrefixServiceProfile,
};
use seismic_schedule::planner::{
    evaluate_dag_plan_critical_path_with_resources, BarrierEmission, CandidateEligibility,
    ComputeDemand, DagLaunchNode, DagMaterializationEdge, DagPlanCandidate, DeviceServiceLoad,
    EventDemand, FormedKernelResources, MissingServiceRates, PhysicalCandidateSpec,
    WorkgroupTraffic,
};
use seismic_schedule::planning::collective::{
    CollectiveBackend, CollectiveRealization, CollectiveTarget, CollectiveTransport, LinkCurve,
    TransportCurve,
};
use seismic_topology::{BackendName, Identity};
use seismic_schedule::planning::joint_search::{JointCouplingConfig, JointOpeningPolicy};
use seismic_schedule::planning::partition::{
    search_optimal_partition_plan, search_optimal_partition_plan_with_challenger,
    search_optimal_partition_plan_with_resources, GlobalSearchConfig, OpBarrierFlags,
    RegionAlternative, RegionProposals, StepOpPortDesc, StepOperatorNode, WireGeometry,
};
use seismic_schedule::planning::providers::{
    ContinuationSignature, ContractMapPayload, EffectBarrierContract, ExecutableAlternative,
    ExecutionPhaseSpec, FrontierAlternative, TypedOpExecutionPayload,
};
use seismic_schedule::planning::region_compose::{
    EntryResourceEstimate, ParallelDomainSummary, RegionDispatchRegime, RegionValueId,
};
use seismic_schedule::planning::search::backward_bounds::{
    add_down, add_up, certify_hidden_jackson_axes, sub_up, CutDifferenceBounds,
};
use seismic_schedule::planning::search::strategy::{
    analyze_separators, split_connected_components,
};
use seismic_schedule::planning::search::transfer::{
    compose_template_sequence, solve_slot_mask_dp, ExchangeSlotSite, TransferCost, TransferMatrix,
    WitnessTree,
};
use seismic_schedule::planning::search::{ExactStrategyUsed, SearchExecutionConfig};
use seismic_schedule::scratch::LaunchLocalSmemLayout;

const LIFTED_SERVICE_COUNT: usize = 16;

// ---------------------------------------------------------------------------
// Deterministic Discrete-Hierarchy Calibrated Test Fixtures
// ---------------------------------------------------------------------------

fn discrete_cuda_device() -> DeviceSpec {
    let mut hierarchy = OnChipHierarchySpec::default();
    hierarchy.memory_levels.push(MemoryLevelSpec {
        level_name: "l2".to_string(),
        role: MemoryLevelRole::L2,
        capacity_bytes: Some(4 * 1024 * 1024),
        backing: MemoryBackingKind::CacheBacked,
        shared_pool_id: None,
    });
    hierarchy.memory_levels.push(MemoryLevelSpec {
        level_name: "dram".to_string(),
        role: MemoryLevelRole::Dram,
        capacity_bytes: Some(16 * 1024 * 1024 * 1024),
        backing: MemoryBackingKind::Dedicated,
        shared_pool_id: None,
    });
    DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0x2A; 16]),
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
        hierarchy,
    )
    .expect("valid discrete CUDA fixture device")
}

/// Dyadic calibrated physics:
/// - DramRead = 100 GB/s (100_000 bytes / us)
/// - L2Read = 400 GB/s (400_000 bytes / us)
/// - VectorF32 = 16_000 GFLOP/s (16_000_000 ops / us)
/// - LoadStore / WorkgroupMemory = 400 GB/s
/// - Launch = 1.0 ns (0.001 us)
fn phase2a_physics() -> DevicePhysics {
    discrete_cuda_device()
        .calibrate_fixture(|service| {
            use PhysicalService::*;
            Ok(match service {
                DramRead => 100.0,
                L2Read => 400.0,
                VectorF32 => 16_000.0,
                LoadStore | WorkgroupMemory => 400.0,
                WorkgroupBarrier | SubgroupBarrier | Launch | GpuScalar(_) | GpuGroup
                | GpuFmaStep | GpuFmaWave => 1.0,
                Matrix(_) | PackedIntDot(..) | CpuScalar(..) | CpuQ8(..) | CpuTileSession => {
                    unreachable!()
                }
            })
        })
        .expect("calibrated phase2a physics")
}

fn default_residency(regs: u32, smem: u32, max_blocks: u32) -> FormedKernelResources {
    FormedKernelResources {
        emission: BarrierEmission::Generated(Default::default()),
        block_threads: 128,
        registers_per_thread: regs,
        local_bytes_per_thread: 0,
        static_shared_bytes: smem,
        dynamic_shared_bytes: 0,
        max_blocks_per_sm: NonZeroU32::new(max_blocks).unwrap(),
    }
}

fn make_port(name: &str, vid: Option<RegionValueId>, bytes: u64) -> StepOpPortDesc {
    StepOpPortDesc {
        port_name: name.to_string(),
        value_id: vid,
        dtype: DType::F16,
        repr: seismic_lang::registry::representation("f16").expect("builtin f16 repr"),
        geometry: WireGeometry::dense_row(1024, DType::F16),
        byte_size: bytes,
        escaped_external: false,
        has_implicit_or_inverse_consumer: false,
        has_external_state_effect: false,
    }
}

fn make_node(
    idx: usize,
    name: &str,
    inputs: Vec<StepOpPortDesc>,
    outputs: Vec<StepOpPortDesc>,
) -> StepOperatorNode {
    StepOperatorNode {
        node_idx: idx,
        entry_name: name.to_string(),
        bindings_signature: format!("sig_{name}"),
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
        inputs,
        outputs,
    }
}

fn make_spec(
    id: &str,
    dram_bytes: u64,
    l2_bytes: u64,
    vec_flops: f64,
    smem_bytes: u32,
) -> PhysicalCandidateSpec {
    PhysicalCandidateSpec {
        id: id.to_string(),
        block_threads: 128,
        subgroup_width: 32,
        estimated_grid: [1, 1, 1],
        smem_bytes,
        regs_per_thread: 32,
        union_tax_extra_regs: 0,
        compute: ComputeDemand::vector_fp32(vec_flops),
        link_us: 0.0,
        global_bytes: dram_bytes,
        l2_bytes,
        repeated_read_bytes: 0,
        instruction_demand: Default::default(),
        workgroup_traffic: Some(WorkgroupTraffic::Launch {
            read_bytes: 0,
            write_bytes: 0,
        }),
        dynamic_barriers_per_cta: EventDemand::Exact(0),
        launch_count: 1,
    }
}

fn make_alt_full(
    spec: PhysicalCandidateSpec,
    loaded: Option<FormedKernelResources>,
    exchange: Option<CollectiveRealization>,
) -> RegionAlternative {
    let elig = CandidateEligibility::generic();
    let exe = ExecutableAlternative {
        payload: TypedOpExecutionPayload::ContractMap(ContractMapPayload::Map {
            vectorized: true,
            elems_per_thread: 4,
            block_threads: spec.block_threads,
            grid_strided: false,
        }),
        diagnostic_label: "phase2a_map",
        physical_spec: spec.clone(),
        phases: vec![ExecutionPhaseSpec::launch(0, "phase2a_map", spec)],
        local_temps: Vec::new(),
        selected_planes: Vec::new(),
        proof_obligations: Vec::new(),
        bind_requirements: Vec::new(),
        eligibility: elig.clone(),
    };
    let record = FrontierAlternative::new(
        exe,
        LaunchLocalSmemLayout::default(),
        Vec::new(),
        ContinuationSignature::global_row_major(None, 16, &elig),
        EffectBarrierContract::from_fences(&[], false, false),
        10.0,
    );
    let mut alt = RegionAlternative::from_frontier_alternative(record);
    alt.launch_units[0].loaded = loaded;
    alt.exchange = exchange;
    alt
}

fn make_alt(id: &str, dram_bytes: u64, l2_bytes: u64, vec_flops: f64) -> RegionAlternative {
    make_alt_full(
        make_spec(id, dram_bytes, l2_bytes, vec_flops, 0),
        Some(default_residency(32, 0, 4)),
        None,
    )
}

fn make_multi_launch_alt(
    id: &str,
    specs: Vec<PhysicalCandidateSpec>,
    internal_edges: Vec<DagMaterializationEdge>,
) -> RegionAlternative {
    let loaded = Some(default_residency(32, 0, 4));
    let mut base = make_alt_full(specs[0].clone(), loaded, None);
    base.alternative.physical_spec.id = id.to_string();
    base.launch_units.clear();
    for s in specs {
        let mut u = make_alt_full(s, loaded, None).launch_units.pop().unwrap();
        u.loaded = loaded;
        base.launch_units.push(u);
    }
    base.internal_edges = internal_edges;
    base
}

fn alt_id_seq(res: &seismic_schedule::planning::partition::GlobalPartitionSearchResult) -> Vec<String> {
    res.chosen_alternatives
        .iter()
        .map(|&id| res.arena.get(id).alternative.physical_spec.id.clone())
        .collect()
}

/// Independent brute-force partition oracle for small DAGs (enumerates every
/// valid order-ideal sequence of offered spans and every alternative tuple).
fn brute_force_best_wall_us(
    nodes: &[StepOperatorNode],
    predecessors: &[Vec<usize>],
    physics: &DevicePhysics,
    resources: &ResourceGraph,
    offers: &BTreeMap<Vec<usize>, Vec<RegionAlternative>>,
) -> (f64, Vec<(Vec<usize>, String)>) {
    let n = nodes.len();
    let mut best: Option<(f64, Vec<(Vec<usize>, String)>)> = None;

    fn dfs(
        covered: u32,
        n: usize,
        nodes: &[StepOperatorNode],
        predecessors: &[Vec<usize>],
        physics: &DevicePhysics,
        resources: &ResourceGraph,
        offers: &BTreeMap<Vec<usize>, Vec<RegionAlternative>>,
        chosen: &mut Vec<(Vec<usize>, usize)>,
        best: &mut Option<(f64, Vec<(Vec<usize>, String)>)>,
    ) {
        if covered == (1u32 << n) - 1 {
            let mut dag_nodes = Vec::new();
            let mut dag_edges = Vec::new();
            let mut pos_range: Vec<(usize, usize)> = vec![(0, 0); n];
            let mut sig = Vec::new();
            for (span, alt_idx) in chosen.iter() {
                let alt = &offers[span][*alt_idx];
                sig.push((span.clone(), alt.alternative.physical_spec.id.clone()));
                let base = dag_nodes.len();
                for u in &alt.launch_units {
                    dag_nodes.push(DagLaunchNode {
                        id: u.launch_payload.physical_spec.id.clone(),
                        launch: u.launch_payload.physical_spec.clone(),
                        residency: u.loaded,
                    });
                }
                for e in &alt.internal_edges {
                    let mut edge = e.clone();
                    edge.from += base;
                    edge.to += base;
                    dag_edges.push(edge);
                }
                let end = dag_nodes.len();
                for &p in span {
                    pos_range[p] = (base, end);
                }
            }
            for (v, preds) in predecessors.iter().enumerate() {
                let (v_lo, _) = pos_range[v];
                for &u in preds {
                    let (u_lo, u_hi) = pos_range[u];
                    if u_lo != v_lo {
                        dag_edges.push(DagMaterializationEdge::ordering(u_hi - 1, v_lo));
                    }
                }
            }
            let cand = DagPlanCandidate {
                id: "oracle".into(),
                nodes: dag_nodes,
                edges: dag_edges,
                exchanges: Vec::new(),
            };
            if let Ok(cost) =
                evaluate_dag_plan_critical_path_with_resources(&cand, physics, resources)
            {
                let wall = cost.effective_wall_us;
                if best.as_ref().is_none_or(|(bw, _)| wall < *bw) {
                    *best = Some((wall, sig));
                }
            }
            return;
        }
        for (span, alts) in offers {
            let mut mask = 0u32;
            let mut overlap = false;
            for &p in span {
                if (covered & (1u32 << p)) != 0 {
                    overlap = true;
                    break;
                }
                mask |= 1u32 << p;
            }
            if overlap {
                continue;
            }
            let ready = span.iter().all(|&p| {
                predecessors[p].iter().all(|&pred| {
                    ((covered | mask) & (1u32 << pred)) != 0
                        && ((covered & (1u32 << pred)) != 0 || span.contains(&pred))
                })
            });
            if !ready {
                continue;
            }
            for idx in 0..alts.len() {
                chosen.push((span.clone(), idx));
                dfs(
                    covered | mask,
                    n,
                    nodes,
                    predecessors,
                    physics,
                    resources,
                    offers,
                    chosen,
                    best,
                );
                chosen.pop();
            }
        }
    }

    let mut chosen = Vec::new();
    dfs(
        0,
        n,
        nodes,
        predecessors,
        physics,
        resources,
        offers,
        &mut chosen,
        &mut best,
    );
    best.expect("oracle must find at least one legal partition")
}

// ---------------------------------------------------------------------------
// 1. Exhaustive Small-DAG Multi-Strategy Equivalence, Spill-to-DFS & Permutation
// ---------------------------------------------------------------------------

#[test]
fn phase2a_exhaustive_small_dag_all_strategies_and_permutation_invariance() {
    let physics = phase2a_physics();
    let resources = ResourceGraph::from_physics(&physics);

    // 5-node asymmetric fork-join DAG: 0 -> {1, 2}, 1 -> 3, {2, 3} -> 4.
    let v01 = RegionValueId(1);
    let v02 = RegionValueId(2);
    let v13 = RegionValueId(3);
    let v24 = RegionValueId(4);
    let v34 = RegionValueId(5);
    let nodes = vec![
        make_node(
            0,
            "n0",
            vec![],
            vec![make_port("a", Some(v01), 0), make_port("b", Some(v02), 0)],
        ),
        make_node(
            1,
            "n1",
            vec![make_port("a", Some(v01), 0)],
            vec![make_port("c", Some(v13), 0)],
        ),
        make_node(
            2,
            "n2",
            vec![make_port("b", Some(v02), 0)],
            vec![make_port("d", Some(v24), 0)],
        ),
        make_node(
            3,
            "n3",
            vec![make_port("c", Some(v13), 0)],
            vec![make_port("e", Some(v34), 0)],
        ),
        make_node(
            4,
            "n4",
            vec![make_port("d", Some(v24), 0), make_port("e", Some(v34), 0)],
            vec![],
        ),
    ];
    let preds = vec![vec![], vec![0], vec![0], vec![1], vec![2, 3]];

    let mut offers: BTreeMap<Vec<usize>, Vec<RegionAlternative>> = BTreeMap::new();
    offers.insert(
        vec![0],
        vec![
            make_alt("n0_dram", 300_000, 0, 16e6),
            make_alt("n0_vec", 100_000, 0, 48e6),
            make_alt("n0_l2", 150_000, 400_000, 16e6),
        ],
    );
    offers.insert(
        vec![1],
        vec![
            make_alt("n1_dram", 400_000, 0, 16e6),
            make_alt("n1_vec", 100_000, 0, 64e6),
            make_alt("n1_mid", 250_000, 200_000, 32e6),
        ],
    );
    offers.insert(
        vec![2],
        vec![
            make_alt("n2_dram", 500_000, 0, 16e6),
            make_alt("n2_vec", 100_000, 0, 80e6),
            make_alt("n2_mid", 300_000, 200_000, 32e6),
        ],
    );
    offers.insert(
        vec![3],
        vec![
            make_alt("n3_dram", 200_000, 0, 16e6),
            make_alt("n3_vec", 50_000, 0, 48e6),
        ],
    );
    offers.insert(
        vec![4],
        vec![
            make_alt("n4_dram", 600_000, 0, 16e6),
            make_alt("n4_vec", 100_000, 0, 96e6),
        ],
    );
    offers.insert(
        vec![1, 3],
        vec![
            make_alt("f13_fast", 200_000, 0, 64e6),
            make_alt("f13_dram", 550_000, 0, 16e6),
        ],
    );

    let (oracle_wall, _oracle_sig) =
        brute_force_best_wall_us(&nodes, &preds, &physics, &resources, &offers);

    let run = |exec: SearchExecutionConfig, reversed: bool| {
        let cfg = GlobalSearchConfig {
            predecessors: Some(&preds),
            execution: exec,
            ..Default::default()
        };
        search_optimal_partition_plan(&nodes, &physics, &cfg, |ctx| {
            let mut v = offers.get(ctx.node_positions).cloned().unwrap_or_default();
            if reversed {
                v.reverse();
            }
            v
        })
        .expect("search must succeed")
    };

    let dp_diff = run(
        SearchExecutionConfig {
            target_table_bytes: 64 * 1024 * 1024,
            enable_diff_bounds: true,
            enable_transfer_squaring: true,
        },
        false,
    );
    let dp_plain = run(
        SearchExecutionConfig {
            target_table_bytes: 64 * 1024 * 1024,
            enable_diff_bounds: false,
            enable_transfer_squaring: false,
        },
        false,
    );
    let dfs_bnb = run(SearchExecutionConfig::with_target_table_bytes(0), false);
    let dp_rev = run(
        SearchExecutionConfig {
            target_table_bytes: 64 * 1024 * 1024,
            enable_diff_bounds: true,
            enable_transfer_squaring: true,
        },
        true,
    );
    let dfs_rev = run(SearchExecutionConfig::with_target_table_bytes(0), true);

    assert_eq!(
        dfs_bnb.selection_receipt.strategy_used,
        ExactStrategyUsed::OOfWRamDfsBnB
    );
    assert!(
        dfs_bnb.selection_receipt.pruned_by_formation_floor > 0,
        "DFS-BnB should prune dominated branches via suffix FormationFloor"
    );

    for (name, res) in [
        ("dp_diff", &dp_diff),
        ("dp_plain", &dp_plain),
        ("dfs_bnb", &dfs_bnb),
        ("dp_rev", &dp_rev),
        ("dfs_rev", &dfs_rev),
    ] {
        assert!(res.selection_receipt.zero_approximations, "{name}");
        assert!(
            (res.winning_cost.effective_wall_us - oracle_wall).abs() < 1e-9,
            "{name} wall {} != oracle {oracle_wall}",
            res.winning_cost.effective_wall_us
        );
    }

    // Mid-DP seamless spill-to-DFS equivalence on a 4-stage serial chain where
    // initial `estimate_dp_table_bytes = 2 * 4 * 256 = 2048 B`, so DP starts
    // cleanly at `target_table_bytes = 2048` and then spills mid-DP at cut 2
    // once the incomparable Pareto frontier exceeds 2048 B!
    let chain_nodes: Vec<_> = (0..4)
        .map(|i| make_node(i, &format!("sp{i}"), vec![], vec![]))
        .collect();
    let chain_preds = vec![vec![], vec![0], vec![1], vec![2]];
    let mut chain_offers: BTreeMap<Vec<usize>, Vec<RegionAlternative>> = BTreeMap::new();
    for pos in 0..4 {
        chain_offers.insert(
            vec![pos],
            vec![
                make_alt(&format!("c{pos}_a"), 500_000, 0, 16e6),
                make_alt(&format!("c{pos}_b"), 100_000, 0, 80e6),
                make_alt(&format!("c{pos}_c"), 250_000, 1_200_000, 32e6),
                make_alt(&format!("c{pos}_d"), 350_000, 600_000, 24e6),
            ],
        );
    }
    let chain_ref = search_optimal_partition_plan(
        &chain_nodes,
        &physics,
        &GlobalSearchConfig {
            predecessors: Some(&chain_preds),
            execution: SearchExecutionConfig {
                target_table_bytes: 64 * 1024 * 1024,
                enable_diff_bounds: true,
                enable_transfer_squaring: false,
            },
            ..Default::default()
        },
        |ctx| chain_offers.get(ctx.node_positions).cloned().unwrap_or_default(),
    )
    .expect("chain ref DP must succeed");
    let chain_peak = chain_ref.selection_receipt.peak_table_bytes;
    assert!(
        chain_peak > 2048,
        "expected Pareto frontier peak_table_bytes > 2048, got {chain_peak}"
    );
    let spill_budget = chain_peak.saturating_sub(256).max(2048);
    let spill_res = search_optimal_partition_plan(
        &chain_nodes,
        &physics,
        &GlobalSearchConfig {
            predecessors: Some(&chain_preds),
            execution: SearchExecutionConfig {
                target_table_bytes: spill_budget,
                enable_diff_bounds: true,
                enable_transfer_squaring: false,
            },
            ..Default::default()
        },
        |ctx| chain_offers.get(ctx.node_positions).cloned().unwrap_or_default(),
    )
    .expect("mid-DP spill search must succeed");
    assert!(spill_res.selection_receipt.zero_approximations);
    assert!(
        spill_res.selection_receipt.spilled_to_dfs,
        "expected true mid-DP spill-to-DFS at target_table_bytes={spill_budget} (peak={chain_peak}), got {:?}",
        spill_res.selection_receipt
    );
    assert_eq!(
        spill_res.selection_receipt.strategy_used,
        ExactStrategyUsed::OrderIdealDpSpilledToDfsBnB
    );
    assert!(
        (spill_res.winning_cost.effective_wall_us - chain_ref.winning_cost.effective_wall_us)
            .abs()
            < 1e-9,
        "spilled wall {} != reference DP wall {}",
        spill_res.winning_cost.effective_wall_us,
        chain_ref.winning_cost.effective_wall_us
    );

    // Paired `#1` + `#2` Challenger parity across DP+D[i,j] vs O(w)-RAM DFS-BnB.
    let run_chal = |exec: SearchExecutionConfig| {
        search_optimal_partition_plan_with_challenger(
            &nodes,
            &physics,
            &resources,
            &GlobalSearchConfig {
                predecessors: Some(&preds),
                execution: exec,
                ..Default::default()
            },
            |ctx| {
                Ok(RegionProposals::from(
                    offers
                        .get(ctx.node_positions)
                        .cloned()
                        .unwrap_or_default()
                        .into_iter()
                        .map(|a| {
                            let id = a.alternative.physical_spec.id.clone();
                            (a, id)
                        })
                        .collect::<Vec<_>>(),
                ))
            },
            &|_, a, _, b| a == b,
        )
        .expect("paired search must succeed")
    };
    let (dp_c_win, _, dp_c_rival) = run_chal(SearchExecutionConfig::default());
    let (dfs_c_win, _, dfs_c_rival) = run_chal(SearchExecutionConfig::with_target_table_bytes(0));
    assert_eq!(
        dfs_c_win.selection_receipt.strategy_used,
        ExactStrategyUsed::OOfWRamDfsBnB
    );
    assert!(
        (dp_c_win.winning_cost.effective_wall_us - dfs_c_win.winning_cost.effective_wall_us).abs()
            < 1e-9
    );
    let dp_r = dp_c_rival.expect("DP must find challenger #2");
    let dfs_r = dfs_c_rival.expect("DFS-BnB must find challenger #2");
    assert!(
        (dp_r.cost.effective_wall_us - dfs_r.cost.effective_wall_us).abs() < 1e-9,
        "DFS-BnB challenger #2 wall {} != DP challenger #2 wall {}",
        dfs_r.cost.effective_wall_us,
        dp_r.cost.effective_wall_us
    );
}

// ---------------------------------------------------------------------------
// 2. Adversarial Astra `m4de3p` 2D Jackson `(0,0),(2,2)` vs `(0,2),(2,0)`
// ---------------------------------------------------------------------------

#[test]
fn phase2a_adversarial_2d_jackson_astra_m4de3p_counterexample() {
    // (a) Direct unit-level proof of Astra's `m4de3p` 2D Jackson counterexample:
    //     Prefix A: unit DRAM jobs at (head=0, tail=0) and (head=2, tail=2) -> makespan 5.0
    //     Prefix B: unit DRAM jobs at (head=0, tail=2) and (head=2, tail=0) -> makespan 3.0
    //     Identical marginals: sum_p = 2.0, max_head = 2.0, max_tail = 2.0!
    let unit_dram = DeviceServiceLoad {
        dram_us: 1.0,
        ..Default::default()
    };
    let events_a = [
        HeadTailEvent {
            head_us: 0.0,
            tail_us: 0.0,
            load: unit_dram,
        },
        HeadTailEvent {
            head_us: 2.0,
            tail_us: 2.0,
            load: unit_dram,
        },
    ];
    let events_b = [
        HeadTailEvent {
            head_us: 0.0,
            tail_us: 2.0,
            load: unit_dram,
        },
        HeadTailEvent {
            head_us: 2.0,
            tail_us: 0.0,
            load: unit_dram,
        },
    ];
    let total_dram = DeviceServiceLoad {
        dram_us: 2.0,
        ..Default::default()
    };
    let wb_a = jackson_wall_bound(3.0, total_dram, &events_a);
    let wb_b = jackson_wall_bound(3.0, total_dram, &events_b);
    assert_eq!(
        wb_a.complete_wall_us(),
        Ok(5.0),
        "A=(0,0),(2,2) must have Jackson makespan 5.0"
    );
    assert_eq!(
        wb_b.complete_wall_us(),
        Ok(3.0),
        "B=(0,2),(2,0) must have Jackson makespan 3.0"
    );

    let p_a = PrefixServiceProfile::from_events(
        3.0,
        vec![3.0],
        vec![
            PrefixServiceEvent {
                head_us: 0.0,
                internal_tail_us: 0.0,
                live_distances_us: vec![None],
                load: unit_dram,
            },
            PrefixServiceEvent {
                head_us: 2.0,
                internal_tail_us: 0.0,
                live_distances_us: vec![Some(0.0)],
                load: unit_dram,
            },
        ],
    )
    .expect("valid profile A");
    let p_b = PrefixServiceProfile::from_events(
        3.0,
        vec![3.0],
        vec![
            PrefixServiceEvent {
                head_us: 0.0,
                internal_tail_us: 0.0,
                live_distances_us: vec![Some(0.0)],
                load: unit_dram,
            },
            PrefixServiceEvent {
                head_us: 2.0,
                internal_tail_us: 0.0,
                live_distances_us: vec![None],
                load: unit_dram,
            },
        ],
    )
    .expect("valid profile B");
    assert!(
        !p_a.prefix_covered_by(&p_b),
        "A=(0,0),(2,2) MUST NEVER cover B=(0,2),(2,0) despite identical marginals"
    );
    assert!(
        !p_b.prefix_covered_by(&p_a),
        "B=(0,2),(2,0) does not cover A in the opposite live-tail orientation"
    );

    // Verify `certify_hidden_jackson_axes` keeps DRAM (axis 4) NON-HIDDEN!
    let mut bounds = CutDifferenceBounds::terminal(5, 1);
    bounds.span[4 * 5 + 1] = 2.0;
    bounds.wall[4 * 5 + 1] = 2.0;
    bounds.live_positions = vec![0];
    bounds.max_suffix_service[4] = 0.0;
    let a_ev = vec![
        PrefixServiceEvent {
            head_us: 0.0,
            internal_tail_us: 0.0,
            live_distances_us: vec![None],
            load: unit_dram,
        },
        PrefixServiceEvent {
            head_us: 2.0,
            internal_tail_us: 0.0,
            live_distances_us: vec![Some(0.0)],
            load: unit_dram,
        },
    ];
    let mut a_tot = [0.0; LIFTED_SERVICE_COUNT];
    a_tot[4] = 2.0;
    let a_hi = [0.0, 3.0, 2.0, 2.0, 3.0];
    let b_lo = [0.0, 3.0, 2.0, 2.0, 3.0];
    let hidden = certify_hidden_jackson_axes(
        &bounds,
        &a_ev,
        &a_tot,
        &a_hi,
        &b_lo,
        &[0],
        4,
        true,
        1,
    );
    assert!(
        !hidden[4],
        "DRAM axis 4 MUST stay non-hidden under Astra m4de3p 2D (head, tail) interaction (5.0 vs 3.0)!"
    );

    // (b) End-to-end `search_optimal_partition_plan` in BOTH proposal orders `[A, B]`
    //     and `[B, A]` across `D[i,j]` DP, plain DP, and `O(w)`-RAM DFS-BnB.
    let physics = phase2a_physics();
    let w1 = RegionValueId(101);
    let nodes_2d = vec![
        make_node(0, "term_branch", vec![], vec![]),
        make_node(1, "live_branch", vec![], vec![make_port("w1", Some(w1), 0)]),
        make_node(2, "tail_2us", vec![make_port("w1", Some(w1), 0)], vec![]),
    ];
    let preds_2d = vec![vec![], vec![], vec![1]];

    let a_0 = make_alt("a0_dram1", 100_000, 0, 0.0);
    let a_1 = make_multi_launch_alt(
        "a1_vec2_then_dram1",
        vec![
            make_spec("a1_vec2", 0, 0, 32e6, 0),
            make_spec("a1_dram1", 100_000, 0, 0.0, 0),
        ],
        vec![DagMaterializationEdge::ordering(0, 1)],
    );
    let b_0 = make_multi_launch_alt(
        "b0_vec2_then_dram1",
        vec![
            make_spec("b0_vec2", 0, 0, 32e6, 0),
            make_spec("b0_dram1", 100_000, 0, 0.0, 0),
        ],
        vec![DagMaterializationEdge::ordering(0, 1)],
    );
    let b_1 = make_alt("b1_dram1", 100_000, 0, 0.0);
    let tail_2 = make_alt("n2_l2_2us", 0, 800_000, 0.0);

    for reversed in [false, true] {
        for (tag, exec) in [
            ("dp_diff", SearchExecutionConfig::default()),
            (
                "dp_plain",
                SearchExecutionConfig {
                    enable_diff_bounds: false,
                    enable_transfer_squaring: false,
                    ..Default::default()
                },
            ),
            ("dfs_bnb", SearchExecutionConfig::with_target_table_bytes(0)),
        ] {
            let res = search_optimal_partition_plan(
                &nodes_2d,
                &physics,
                &GlobalSearchConfig {
                    predecessors: Some(&preds_2d),
                    execution: exec,
                    ..Default::default()
                },
                |ctx| {
                    let mut alts = match ctx.node_positions {
                        [0] => vec![a_0.clone(), b_0.clone()],
                        [1] => vec![a_1.clone(), b_1.clone()],
                        [2] => vec![tail_2.clone()],
                        _ => vec![],
                    };
                    if reversed {
                        alts.reverse();
                    }
                    alts
                },
            )
            .expect("2D Jackson counterexample search must succeed");

            let ids = alt_id_seq(&res);
            assert!(
                res.winning_cost.effective_wall_us < 3.5,
                "{tag} (rev={reversed}): 2D Jackson optimum ~3us missed! got {} with {ids:?}",
                res.winning_cost.effective_wall_us
            );
            assert!(
                ids.iter().any(|id| id == "b1_dram1"),
                "{tag} (rev={reversed}): MUST pick b1_dram1 (tail=2, head=0), got {ids:?}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Adversarial Binary64 `1 + 2^-52` Reassociation Trap
// ---------------------------------------------------------------------------

#[test]
fn phase2a_adversarial_binary64_reassociation_trap() {
    let half_ulp = f64::EPSILON / 2.0; // 2^-53
    assert_eq!(1.0 + half_ulp, 1.0);
    assert!(
        add_up(1.0, half_ulp) > 1.0,
        "add_up(1.0, 2^-53) must round UP above 1.0"
    );
    assert!(add_down(1.0, half_ulp) <= 1.0);
    assert!(
        sub_up(1.0, 1.0 - half_ulp) > 0.0,
        "sub_up must round UP to preserve positive residual"
    );

    let dim = 2;
    let table = vec![half_ulp, f64::INFINITY, f64::INFINITY, 0.0];
    let active = vec![true, true];
    assert!(
        !CutDifferenceBounds::vector_dominates(dim, &table, &active, &[1.0, 1.0], &[1.0, 1.0]),
        "outward-rounded vector_dominates MUST NOT let a 2^-53 larger bound prune a true minimum"
    );

    let physics = phase2a_physics();
    let nodes = vec![
        make_node(0, "p0", vec![], vec![]),
        make_node(1, "p1", vec![], vec![]),
    ];
    let preds = vec![vec![], vec![0]];
    let eps_alt_slow = make_alt("slow_eps", 0, 0, 16_000_000.0 + 1e-4);
    let eps_alt_fast = make_alt("fast_eps", 0, 0, 16_000_000.0);
    let tail = make_alt("tail", 0, 0, 16_000_000.0);

    for enable_diff in [true, false] {
        let res = search_optimal_partition_plan(
            &nodes,
            &physics,
            &GlobalSearchConfig {
                predecessors: Some(&preds),
                execution: SearchExecutionConfig {
                    enable_diff_bounds: enable_diff,
                    enable_transfer_squaring: false,
                    ..Default::default()
                },
                ..Default::default()
            },
            |ctx| match ctx.node_positions {
                [0] => vec![eps_alt_slow.clone(), eps_alt_fast.clone()],
                [1] => vec![tail.clone()],
                _ => vec![],
            },
        )
        .expect("near-tie search must succeed");
        assert_eq!(alt_id_seq(&res)[0], "fast_eps");
    }
}

// ---------------------------------------------------------------------------
// 4. Adversarial 33-Choice + Mixed 16-Stage Guarded Chain + Distinct-L2 DFS
// ---------------------------------------------------------------------------

#[test]
fn phase2a_adversarial_33_choice_and_mixed_16_stage_guarded_and_distinct_l2_dfs() {
    let physics = phase2a_physics();
    let resources = ResourceGraph::from_physics(&physics);

    // (a) 33 choices per stage across 3 stages.
    {
        let nodes = vec![
            make_node(0, "s0", vec![], vec![]),
            make_node(1, "s1", vec![], vec![]),
            make_node(2, "s2", vec![], vec![]),
        ];
        let preds = vec![vec![], vec![0], vec![1]];
        let mut stage_alts: Vec<Vec<RegionAlternative>> = Vec::new();
        for s in 0..3 {
            let mut v = Vec::with_capacity(33);
            for k in 0..33 {
                let dram = if k == 19 { 100_000 } else { 150_000 + (k as u64) * 20_000 };
                let flops = if k == 19 { 16e6 } else { 32e6 + ((32 - k) as f64) * 2e6 };
                v.push(make_alt(&format!("s{s}_k{k}"), dram, 0, flops));
            }
            stage_alts.push(v);
        }

        let dp_diff = search_optimal_partition_plan(
            &nodes,
            &physics,
            &GlobalSearchConfig {
                predecessors: Some(&preds),
                execution: SearchExecutionConfig {
                    enable_diff_bounds: true,
                    enable_transfer_squaring: false,
                    ..Default::default()
                },
                ..Default::default()
            },
            |ctx| match ctx.node_positions {
                [i] => stage_alts[*i].clone(),
                _ => vec![],
            },
        )
        .expect("33-choice DP+D[i,j] must succeed");

        let dfs_bnb = search_optimal_partition_plan(
            &nodes,
            &physics,
            &GlobalSearchConfig {
                predecessors: Some(&preds),
                execution: SearchExecutionConfig::with_target_table_bytes(0),
                ..Default::default()
            },
            |ctx| match ctx.node_positions {
                [i] => stage_alts[*i].clone(),
                _ => vec![],
            },
        )
        .expect("33-choice DFS-BnB must succeed");

        assert_eq!(alt_id_seq(&dp_diff), vec!["s0_k19", "s1_k19", "s2_k19"]);
        assert_eq!(alt_id_seq(&dfs_bnb), alt_id_seq(&dp_diff));
        assert!(
            (dp_diff.winning_cost.effective_wall_us - dfs_bnb.winning_cost.effective_wall_us).abs()
                < 1e-9
        );
        assert!(
            dp_diff.selection_receipt.pruned_by_componentwise
                + dp_diff.selection_receipt.pruned_by_diff_bounds
                > 0
        );
        assert!(dfs_bnb.selection_receipt.pruned_by_formation_floor > 0);
    }

    // (b) Mixed 16-stage guarded (`GUARDED_WORK`) + unguarded (`Point`) chain.
    {
        let n = 16;
        let nodes: Vec<_> = (0..n)
            .map(|i| make_node(i, &format!("g{i}"), vec![], vec![]))
            .collect();
        let preds: Vec<Vec<usize>> = (0..n)
            .map(|i| if i == 0 { vec![] } else { vec![i - 1] })
            .collect();

        let make_guarded_alt = |id: &str, dram_bytes: u64, flops: f64| {
            let mut spec = make_spec(id, dram_bytes, 0, flops, 0);
            spec.instruction_demand.unresolved |= MissingServiceRates::GUARDED_WORK;
            make_alt_full(spec, Some(default_residency(32, 0, 4)), None)
        };

        let mut offers: Vec<Vec<RegionAlternative>> = Vec::with_capacity(n);
        for i in 0..n {
            if i % 4 == 2 {
                offers.push(vec![
                    make_guarded_alt(&format!("g{i}_guarded_slow"), 800_000, 64e6),
                    make_alt(&format!("g{i}_point_fast"), 100_000, 0, 16e6),
                ]);
            } else {
                offers.push(vec![
                    make_alt(&format!("g{i}_slow"), 500_000, 0, 32e6),
                    make_alt(&format!("g{i}_fast"), 100_000, 0, 16e6),
                ]);
            }
        }

        let dp_res = search_optimal_partition_plan(
            &nodes,
            &physics,
            &GlobalSearchConfig {
                predecessors: Some(&preds),
                execution: SearchExecutionConfig {
                    enable_diff_bounds: true,
                    enable_transfer_squaring: false,
                    ..Default::default()
                },
                ..Default::default()
            },
            |ctx| match ctx.node_positions {
                [i] => offers[*i].clone(),
                _ => vec![],
            },
        )
        .expect("16-stage mixed guarded DP must succeed");

        let dfs_res = search_optimal_partition_plan(
            &nodes,
            &physics,
            &GlobalSearchConfig {
                predecessors: Some(&preds),
                execution: SearchExecutionConfig::with_target_table_bytes(0),
                ..Default::default()
            },
            |ctx| match ctx.node_positions {
                [i] => offers[*i].clone(),
                _ => vec![],
            },
        )
        .expect("16-stage mixed guarded DFS-BnB must succeed");

        assert_eq!(alt_id_seq(&dp_res), alt_id_seq(&dfs_res));
        assert!(
            (dp_res.winning_cost.effective_wall_us - dfs_res.winning_cost.effective_wall_us).abs()
                < 1e-9
        );
    }

    // (c) Distinct-L2 drop-replay DFS-BnB control: `#1` and `#2` differ only in
    //     L2 bytes on stage 1; forced DFS-BnB (`target_table_bytes: 0`) MUST
    //     preserve exact `#2` challenger without pruning it against `#1`'s ceiling!
    {
        let nodes = vec![
            make_node(0, "c0", vec![], vec![]),
            make_node(1, "c1", vec![], vec![]),
            make_node(2, "c2", vec![], vec![]),
        ];
        let preds = vec![vec![], vec![0], vec![1]];
        let offers: BTreeMap<Vec<usize>, Vec<RegionAlternative>> = BTreeMap::from([
            (vec![0], vec![make_alt("c0_a", 100_000, 0, 16e6)]),
            (
                vec![1],
                vec![
                    make_alt("c1_l2_best", 100_000, 400_000, 16e6),
                    make_alt("c1_l2_second", 100_000, 600_000, 16e6),
                    make_alt("c1_l2_worst", 100_000, 1_200_000, 16e6),
                ],
            ),
            (vec![2], vec![make_alt("c2_a", 100_000, 0, 16e6)]),
        ]);

        let (dfs_win, _, dfs_chal) = search_optimal_partition_plan_with_challenger(
            &nodes,
            &physics,
            &resources,
            &GlobalSearchConfig {
                predecessors: Some(&preds),
                execution: SearchExecutionConfig::with_target_table_bytes(0),
                ..Default::default()
            },
            |ctx| {
                Ok(RegionProposals::from(
                    offers
                        .get(ctx.node_positions)
                        .cloned()
                        .unwrap_or_default()
                        .into_iter()
                        .map(|a| {
                            let id = a.alternative.physical_spec.id.clone();
                            (a, id)
                        })
                        .collect::<Vec<_>>(),
                ))
            },
            &|_, a, _, b| a == b,
        )
        .expect("distinct-L2 DFS-BnB challenger search must succeed");

        assert_eq!(
            dfs_win.selection_receipt.strategy_used,
            ExactStrategyUsed::OOfWRamDfsBnB
        );
        assert_eq!(alt_id_seq(&dfs_win), vec!["c0_a", "c1_l2_best", "c2_a"]);
        let chal = dfs_chal.expect("distinct-L2 challenger #2 must NOT be pruned by #1 ceiling");
        let chal_ids: Vec<String> = chal.regions.iter().map(|(_, id)| id.clone()).collect();
        assert_eq!(chal_ids, vec!["c0_a", "c1_l2_second", "c2_a"]);
    }
}

// ---------------------------------------------------------------------------
// 5. Repeated-Block Transfer Squaring, F2 Mutation, Slot-Mask DP & Separators
// ---------------------------------------------------------------------------

#[test]
fn phase2a_repeated_block_transfer_squaring_and_f2_mutation_and_slot_mask_dp() {
    let physics = phase2a_physics();

    let build_chain = |num_blocks: usize, mutate_block: Option<usize>| {
        let n = num_blocks * 2;
        let nodes: Vec<_> = (0..n)
            .map(|i| {
                let blk = i / 2;
                let wire = RegionValueId(1000 + blk as u32);
                if i % 2 == 0 {
                    make_node(i, "blk_norm", vec![], vec![make_port("mid", Some(wire), 0)])
                } else {
                    make_node(i, "blk_proj", vec![make_port("mid", Some(wire), 0)], vec![])
                }
            })
            .collect();
        let preds: Vec<Vec<usize>> = (0..n)
            .map(|i| if i == 0 { vec![] } else { vec![i - 1] })
            .collect();

        let offers = move |ctx: &seismic_schedule::planning::partition::RegionCandidateContext<'_>| -> Vec<RegionAlternative> {
            match ctx.node_positions {
                [pos] => {
                    let blk = pos / 2;
                    let is_mut = mutate_block == Some(blk);
                    let res_fast = if is_mut {
                        default_residency(48, 0, 2)
                    } else {
                        default_residency(32, 0, 4)
                    };
                    if pos % 2 == 0 {
                        vec![
                            make_alt_full(
                                make_spec("norm_slow", 300_000, 0, 0.0, 0),
                                Some(res_fast),
                                None,
                            ),
                            make_alt_full(
                                make_spec(
                                    if is_mut { "norm_mut_fast" } else { "norm_fast" },
                                    if is_mut { 50_000 } else { 100_000 },
                                    0,
                                    0.0,
                                    0,
                                ),
                                Some(res_fast),
                                None,
                            ),
                        ]
                    } else {
                        vec![
                            make_alt_full(
                                make_spec("proj_slow", 400_000, 0, 0.0, 0),
                                Some(res_fast),
                                None,
                            ),
                            make_alt_full(
                                make_spec("proj_fast", 200_000, 0, 0.0, 0),
                                Some(res_fast),
                                None,
                            ),
                        ]
                    }
                }
                [a, b] if a % 2 == 0 && *b == a + 1 => {
                    let blk = a / 2;
                    let is_mut = mutate_block == Some(blk);
                    let res = if is_mut {
                        default_residency(48, 0, 2)
                    } else {
                        default_residency(32, 0, 4)
                    };
                    vec![make_alt_full(
                        make_spec(
                            if is_mut { "fused_mut_blk" } else { "fused_blk" },
                            if is_mut { 220_000 } else { 250_000 },
                            0,
                            0.0,
                            0,
                        ),
                        Some(res),
                        None,
                    )]
                }
                _ => vec![],
            }
        };
        (nodes, preds, offers)
    };

    // (a) 4-block equivalence: RepeatedBlockTransfer vs OrderIdealDpWithDiffBounds.
    {
        let (nodes, preds, offers) = build_chain(4, None);
        let transfer_res = search_optimal_partition_plan(
            &nodes,
            &physics,
            &GlobalSearchConfig {
                predecessors: Some(&preds),
                execution: SearchExecutionConfig {
                    enable_transfer_squaring: true,
                    ..Default::default()
                },
                ..Default::default()
            },
            &offers,
        )
        .expect("4-block transfer squaring must succeed");

        let dp_res = search_optimal_partition_plan(
            &nodes,
            &physics,
            &GlobalSearchConfig {
                predecessors: Some(&preds),
                execution: SearchExecutionConfig {
                    enable_transfer_squaring: false,
                    ..Default::default()
                },
                ..Default::default()
            },
            &offers,
        )
        .expect("4-block DP must succeed");

        assert_eq!(
            transfer_res.selection_receipt.strategy_used,
            ExactStrategyUsed::RepeatedBlockTransfer
        );
        // First block (in_deg=0) + repeated blocks 1..r (in_deg=1) = 2 canonical templates.
        assert_eq!(transfer_res.selection_receipt.distinct_templates_solved, 2);
        assert_eq!(transfer_res.selection_receipt.blocks_composed, 4);
        assert!(
            (transfer_res.winning_cost.effective_wall_us - dp_res.winning_cost.effective_wall_us)
                .abs()
                < 1e-9
        );
        assert_eq!(alt_id_seq(&transfer_res), alt_id_seq(&dp_res));
    }

    // (b) 32-block scaling (`2^32` raw combinations solved in milliseconds!).
    {
        let (nodes, preds, offers) = build_chain(32, None);
        let t0 = Instant::now();
        let res = search_optimal_partition_plan(
            &nodes,
            &physics,
            &GlobalSearchConfig {
                predecessors: Some(&preds),
                max_region_nodes: 2,
                execution: SearchExecutionConfig {
                    enable_transfer_squaring: true,
                    ..Default::default()
                },
                ..Default::default()
            },
            &offers,
        )
        .expect("32-block transfer squaring must succeed");
        let elapsed = t0.elapsed();
        assert_eq!(
            res.selection_receipt.strategy_used,
            ExactStrategyUsed::RepeatedBlockTransfer
        );
        // Block 0 + all 31 repeated blocks collapse to 2 canonical templates total.
        assert_eq!(res.selection_receipt.distinct_templates_solved, 2);
        assert_eq!(res.selection_receipt.blocks_composed, 32);
        assert_eq!(res.region_count, 32);
        assert!(
            elapsed.as_secs_f64() < 2.0,
            "32-block transfer squaring took too long: {elapsed:?}"
        );
    }

    // (c) Single-block `F2` loaded-residency mutation on layer 17 of 32.
    {
        let (nodes, preds, offers) = build_chain(32, Some(17));
        let res = search_optimal_partition_plan(
            &nodes,
            &physics,
            &GlobalSearchConfig {
                predecessors: Some(&preds),
                max_region_nodes: 2,
                execution: SearchExecutionConfig {
                    enable_transfer_squaring: true,
                    ..Default::default()
                },
                ..Default::default()
            },
            &offers,
        )
        .expect("32-block with F2 mutation must succeed");

        assert_eq!(
            res.selection_receipt.strategy_used,
            ExactStrategyUsed::RepeatedBlockTransfer
        );
        assert_eq!(
            res.selection_receipt.distinct_templates_solved, 3,
            "single-block F2 residency mutation MUST create a distinct canonical template (2 -> 3)"
        );
        assert_eq!(res.selection_receipt.blocks_composed, 32);
        let ids = alt_id_seq(&res);
        assert_eq!(ids[17], "fused_mut_blk");
        assert_eq!(ids[16], "fused_blk");
        assert_eq!(ids[18], "fused_blk");
    }

    // (d) 4-state `solve_slot_mask_dp` exact brute-force oracle for `r = 1..=6` sites.
    for r in 1..=6 {
        let sites: Vec<ExchangeSlotSite> = (0..r)
            .map(|i| ExchangeSlotSite {
                slot0_cost_ps: 100 + ((i * 37) % 50) as i64,
                slot1_cost_ps: 110 + ((i * 23) % 45) as i64,
            })
            .collect();
        let (setup_a, setup_b) = (45i64, 15i64);
        let top = solve_slot_mask_dp(&sites, [setup_a, setup_b], 1);
        let (dp_cost, dp_assign) = &top[0];
        assert_eq!(dp_assign.len(), r);

        let mut best_bf = i64::MAX;
        for mask in 0u32..(1u32 << r) {
            let mut cost = 0i64;
            let mut used_a = false;
            let mut used_b = false;
            for (i, s) in sites.iter().enumerate() {
                if (mask & (1u32 << i)) == 0 {
                    cost += s.slot0_cost_ps;
                    used_a = true;
                } else {
                    cost += s.slot1_cost_ps;
                    used_b = true;
                }
            }
            if used_a {
                cost += setup_a;
            }
            if used_b {
                cost += setup_b;
            }
            best_bf = best_bf.min(cost);
        }
        assert_eq!(*dp_cost, best_bf, "4-state slot-mask DP mismatch at r={r}");
    }

    // (e) `WitnessTree` + `compose_template_sequence` + `analyze_separators` unit checks.
    let mut m = TransferMatrix::<usize>::empty(2);
    m.insert(
        0,
        0,
        TransferCost {
            wall_ps: 10,
            materialized_bytes: 0,
            total_work_ps: 10,
            launch_count: 1,
        },
        WitnessTree::leaf(7),
        2,
    );
    let seq = vec![0usize; 32];
    let composed = compose_template_sequence(&[m], &seq, 2).expect("compose 32 blocks");
    let (cost, tree) = &composed.cell(0, 0)[0];
    assert_eq!(cost.wall_ps, 320);
    assert_eq!(tree.flatten(), vec![7usize; 32]);

    let comps = split_connected_components(5, &[vec![0, 1], vec![2, 3], vec![3, 4]]);
    assert_eq!(comps, vec![vec![0, 1], vec![2, 3, 4]]);
    let sep = analyze_separators(4, &[2, 2, 2, 2], &[(0, 1), (1, 2), (2, 3)]);
    assert!(sep.exact_dp_used);
    assert_eq!(sep.treewidth_bound, 1);
    assert_eq!(sep.clique_lower_bound, 1);
}

// ---------------------------------------------------------------------------
// 6. Unified Coupled Search with `GUARDED_WORK` & Asymmetric 2D Jackson Tails
// ---------------------------------------------------------------------------

#[test]
fn phase2a_unified_coupled_search_guarded_work_and_2d_jackson() {
    let physics = phase2a_physics();
    let resources = ResourceGraph::from_physics(&physics);

    let make_opening = |tag: u8, latency_us: f64| -> CollectiveTarget {
        let gpu = |id: u8| Identity {
            physical: seismic_topology::PhysicalIdentity::Uuid([id; 16]),
            backend: BackendName::Cuda,
            driver: "cuda 12080".into(),
        };
        CollectiveTarget::new(
            vec![gpu(tag), gpu(tag + 1)],
            CollectiveBackend::Cuda {
                transport: CollectiveTransport::DirectP2p,
                staged_capacity: 16384,
                lossy_wire: false,
            },
            ResolvedGroupLinkCurve {
                curve: LinkCurve::from_transports(
                    vec![
                        TransportCurve {
                            mechanism: CollectiveTransport::HostStaged,
                            latency_us: latency_us + 1.0,
                            bandwidth_gb_s: 10.0,
                            deterministic_order: true,
                        },
                        TransportCurve {
                            mechanism: CollectiveTransport::DirectP2p,
                            latency_us,
                            bandwidth_gb_s: 20.0,
                            deterministic_order: true,
                        },
                    ],
                    2,
                ),
                source: LinkCalibrationSource::MeasuredGroup,
                shared_contention_domains: Vec::new(),
            },
        )
        .expect("valid CollectiveTarget")
    };
    let open_fast_setup = make_opening(0x10, 2.0);
    let open_slow_setup = make_opening(0x20, 1.0);
    let route_a = open_fast_setup
        .allreduce_sum(4096, true)
        .expect("routes A")[0]
        .clone();
    let route_b = open_slow_setup
        .allreduce_sum(4096, true)
        .expect("routes B")[0]
        .clone();

    let coupling = JointCouplingConfig {
        max_host_staging_bytes: Some(16384),
        opening_policies: vec![
            JointOpeningPolicy {
                target: open_fast_setup.clone(),
                max_staging_bytes: Some(16384),
                opening_setup_us: 0.5,
                staging_setup_us_per_byte: 0.0,
            },
            JointOpeningPolicy {
                target: open_slow_setup.clone(),
                max_staging_bytes: Some(16384),
                opening_setup_us: 50.0,
                staging_setup_us_per_byte: 0.0,
            },
        ],
        pinned_opening: None,
        keep_k: 2,
        record_discards: false,
    };

    // (a) Coupled search with `GUARDED_WORK` succeeds via unified DP/DFS-BnB!
    {
        let mut coll = OpBarrierFlags::default();
        coll.has_collective = true;
        let mut n0 = make_node(0, "guarded_coll", vec![], vec![]);
        n0.barrier_flags = coll;
        let nodes = vec![n0, make_node(1, "tail", vec![], vec![])];
        let preds = vec![vec![], vec![0]];

        let mut g_spec_a = make_spec("n0_guarded_openA", 100_000, 0, 16e6, 0);
        g_spec_a.instruction_demand.unresolved |= MissingServiceRates::GUARDED_WORK;
        let alt_a =
            make_alt_full(g_spec_a, Some(default_residency(32, 0, 4)), Some(route_a.clone()));

        let mut g_spec_b = make_spec("n0_guarded_openB", 100_000, 0, 16e6, 0);
        g_spec_b.instruction_demand.unresolved |= MissingServiceRates::GUARDED_WORK;
        let alt_b =
            make_alt_full(g_spec_b, Some(default_residency(32, 0, 4)), Some(route_b.clone()));

        let tail = make_alt("n1_tail", 100_000, 0, 16e6);

        let (res_dp, _) = search_optimal_partition_plan_with_resources(
            &nodes,
            &physics,
            &resources,
            &GlobalSearchConfig {
                predecessors: Some(&preds),
                joint_coupling: Some(&coupling),
                ..Default::default()
            },
            |ctx| match ctx.node_positions {
                [0] => Ok(RegionProposals::from(vec![
                    (alt_b.clone(), ()),
                    (alt_a.clone(), ()),
                ])),
                [1] => Ok(RegionProposals::from(vec![(tail.clone(), ())])),
                _ => Ok(RegionProposals::from(vec![])),
            },
        )
        .expect("coupled search with GUARDED_WORK must succeed via unified DP");

        assert_eq!(
            res_dp.selection_receipt.strategy_used,
            ExactStrategyUsed::OrderIdealDpWithDiffBounds
        );
        assert_eq!(alt_id_seq(&res_dp)[0], "n0_guarded_openA");
        assert!(res_dp.selection_receipt.zero_approximations);

        let (res_dfs, _) = search_optimal_partition_plan_with_resources(
            &nodes,
            &physics,
            &resources,
            &GlobalSearchConfig {
                predecessors: Some(&preds),
                joint_coupling: Some(&coupling),
                execution: SearchExecutionConfig::with_target_table_bytes(0),
                ..Default::default()
            },
            |ctx| match ctx.node_positions {
                [0] => Ok(RegionProposals::from(vec![
                    (alt_b.clone(), ()),
                    (alt_a.clone(), ()),
                ])),
                [1] => Ok(RegionProposals::from(vec![(tail.clone(), ())])),
                _ => Ok(RegionProposals::from(vec![])),
            },
        )
        .expect("coupled search with GUARDED_WORK must succeed via DFS-BnB");

        assert_eq!(alt_id_seq(&res_dfs), alt_id_seq(&res_dp));
        assert!(
            (res_dfs.winning_cost.effective_wall_us - res_dp.winning_cost.effective_wall_us).abs()
                < 1e-9
        );
    }

    // (b) Coupled search on asymmetric 2D Jackson branches (`0` terminal, `1 -> 2`).
    {
        let w1 = RegionValueId(201);
        let mut coll = OpBarrierFlags::default();
        coll.has_collective = true;
        let mut n0 = make_node(0, "asym_term", vec![], vec![]);
        n0.barrier_flags = coll;
        let nodes = vec![
            n0,
            make_node(1, "asym_live", vec![], vec![make_port("w1", Some(w1), 0)]),
            make_node(2, "asym_tail", vec![make_port("w1", Some(w1), 0)], vec![]),
        ];
        let preds = vec![vec![], vec![], vec![1]];

        let n0_a = make_alt_full(
            make_spec("n0_openA", 100_000, 0, 0.0, 0),
            Some(default_residency(32, 0, 4)),
            Some(route_a.clone()),
        );
        let n0_b = make_alt_full(
            make_spec("n0_openB", 100_000, 0, 0.0, 0),
            Some(default_residency(32, 0, 4)),
            Some(route_b.clone()),
        );
        let n1_a = make_alt("n1_dram", 200_000, 0, 0.0);
        let n1_b = make_alt("n1_vec", 0, 0, 32e6);
        let n2 = make_alt("n2_tail", 0, 800_000, 0.0);

        let (res_dp, _) = search_optimal_partition_plan_with_resources(
            &nodes,
            &physics,
            &resources,
            &GlobalSearchConfig {
                predecessors: Some(&preds),
                joint_coupling: Some(&coupling),
                ..Default::default()
            },
            |ctx| match ctx.node_positions {
                [0] => Ok(RegionProposals::from(vec![
                    (n0_b.clone(), ()),
                    (n0_a.clone(), ()),
                ])),
                [1] => Ok(RegionProposals::from(vec![
                    (n1_a.clone(), ()),
                    (n1_b.clone(), ()),
                ])),
                [2] => Ok(RegionProposals::from(vec![(n2.clone(), ())])),
                _ => Ok(RegionProposals::from(vec![])),
            },
        )
        .expect("coupled asymmetric 2D Jackson search must succeed");

        let (res_dfs, _) = search_optimal_partition_plan_with_resources(
            &nodes,
            &physics,
            &resources,
            &GlobalSearchConfig {
                predecessors: Some(&preds),
                joint_coupling: Some(&coupling),
                execution: SearchExecutionConfig::with_target_table_bytes(0),
                ..Default::default()
            },
            |ctx| match ctx.node_positions {
                [0] => Ok(RegionProposals::from(vec![
                    (n0_b.clone(), ()),
                    (n0_a.clone(), ()),
                ])),
                [1] => Ok(RegionProposals::from(vec![
                    (n1_a.clone(), ()),
                    (n1_b.clone(), ()),
                ])),
                [2] => Ok(RegionProposals::from(vec![(n2.clone(), ())])),
                _ => Ok(RegionProposals::from(vec![])),
            },
        )
        .expect("coupled asymmetric 2D Jackson DFS-BnB must succeed");

        assert_eq!(
            res_dp.selection_receipt.strategy_used,
            ExactStrategyUsed::OrderIdealDpWithDiffBounds
        );
        assert_eq!(alt_id_seq(&res_dp)[0], "n0_openA");
        assert!(
            (res_dp.winning_cost.effective_wall_us - res_dfs.winning_cost.effective_wall_us).abs()
                < 1e-9
        );
    }
}

// ---------------------------------------------------------------------------
// 7. Multi-Group 6x16 (= 16,777,216 Raw Products) Millisecond Scaling Test
// ---------------------------------------------------------------------------

#[test]
fn phase2a_multi_group_6x16_non_cartesian_millisecond_scaling() {
    let physics = phase2a_physics();
    let n = 6;
    let nodes: Vec<_> = (0..n)
        .map(|i| make_node(i, &format!("mg{i}"), vec![], vec![]))
        .collect();
    let preds: Vec<Vec<usize>> = (0..n)
        .map(|i| if i == 0 { vec![] } else { vec![i - 1] })
        .collect();

    let mut offers: Vec<Vec<RegionAlternative>> = Vec::with_capacity(n);
    for g in 0..n {
        let mut alts = Vec::with_capacity(16);
        for k in 0..16 {
            let smem = if k < 3 { 128 * 1024 } else { 0 };
            let dram = if k == 11 {
                100_000 + (g as u64) * 10_000
            } else {
                250_000 + (k as u64) * 30_000
            };
            let flops = if k == 11 { 16e6 } else { 48e6 + ((15 - k) as f64) * 4e6 };
            alts.push(make_alt_full(
                make_spec(&format!("g{g}_t{k}"), dram, 0, flops, smem),
                Some(default_residency(32, smem, 4)),
                None,
            ));
        }
        offers.push(alts);
    }

    let t0 = Instant::now();
    let res = search_optimal_partition_plan(
        &nodes,
        &physics,
        &GlobalSearchConfig {
            predecessors: Some(&preds),
            execution: SearchExecutionConfig {
                enable_diff_bounds: true,
                enable_transfer_squaring: false,
                ..Default::default()
            },
            ..Default::default()
        },
        |ctx| match ctx.node_positions {
            [g] => offers[*g].clone(),
            _ => vec![],
        },
    )
    .expect("6x16 multi-group search must succeed cleanly");
    let elapsed = t0.elapsed();

    assert!(
        elapsed.as_millis() < 500,
        "6x16 (= 16.7M raw products) must solve in milliseconds, took {elapsed:?}"
    );
    let expected: Vec<String> = (0..n).map(|g| format!("g{g}_t11")).collect();
    assert_eq!(alt_id_seq(&res), expected);
    assert!(
        res.stats.infeasible_candidates_rejected >= 18,
        "all 6*3=18 physically infeasible variants must be cleanly rejected"
    );
    assert!(res.selection_receipt.zero_approximations);

    let t1 = Instant::now();
    let res_dfs = search_optimal_partition_plan(
        &nodes,
        &physics,
        &GlobalSearchConfig {
            predecessors: Some(&preds),
            execution: SearchExecutionConfig::with_target_table_bytes(0),
            ..Default::default()
        },
        |ctx| match ctx.node_positions {
            [g] => offers[*g].clone(),
            _ => vec![],
        },
    )
    .expect("6x16 DFS-BnB must succeed cleanly");
    let elapsed_dfs = t1.elapsed();
    assert!(
        elapsed_dfs.as_millis() < 500,
        "6x16 DFS-BnB must solve in milliseconds, took {elapsed_dfs:?}"
    );
    assert_eq!(alt_id_seq(&res_dfs), expected);
    assert!(
        (res.winning_cost.effective_wall_us - res_dfs.winning_cost.effective_wall_us).abs() < 1e-9
    );
}
