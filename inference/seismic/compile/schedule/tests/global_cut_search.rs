//! Global partitioning, materialization and kernel search.
//!
//! Verifies:
//! 1. Fusion is chosen when elided DRAM materialization + saved launches beat fusion overhead.
//! 2. Unfused alternative is chosen when fusing exceeds SMEM or register caps (including
//!    Apple8 dynamic-caching union tax).
//! 3. Unfused alternative is chosen even when fusing IS feasible, if fusing increases
//!    predicted critical path (proving the search does NOT blindly fuse!).
//! 4. Exact Pareto dominance pruning prunes strictly dominated partial partitions while
//!    retaining the globally optimal complete plan.
//! 5. Protocol/effect/barrier/fan-out cut legality is strictly enforced.
//! 6. Region count is strictly separated from launch count (`total_launch_count != region_count`
//!    for multi-launch regions such as Split-KV Partial + Merge).

mod common;

use seismic_lang::registry;
use seismic_lang::types::DType;
use seismic_loop_ir::compute::{EntryInstanceId, SourceOrigin};
use seismic_loop_ir::{StmtId, SymExpr};
use seismic_operand::{DeviceSpec, MemoryBackingKind};
use seismic_schedule::planner::{
    CandidateEligibility, DagMaterializationEdge, PhysicalCandidateSpec, WorkgroupTraffic,
};
use seismic_schedule::scratch::{
    solve_launch_local_layout, LaunchLocalSmemLayout, LocalTempAllocation, LocalTempRequest,
    ParticipantKind, ValueReplicationScope,
};
use seismic_schedule::planning::partition::{
    combine_mandatory_op_frontiers, combine_mandatory_op_sub_dags, enumerate_legal_region_spans,
    partition_step_dag, search_optimal_partition_plan, search_optimal_partition_plan_from_frontiers,
    search_optimal_partition_plan_with_resources, CombineFrontierError, GlobalSearchConfig,
    OpBarrierFlags, PartitionCutReason, PartitionError, RegionAlternative, RegionCandidateContext,
    FrontierCut, RegionProposals, SearchGap,
    StepOpPortDesc, WireGeometry, StepOperatorNode,
};
use seismic_schedule::planning::providers::contract_map::ContractForm;
use seismic_schedule::planning::providers::{
    BoundaryTensorLayout, ContinuationSignature, ContractMapPayload, EffectBarrierContract,
    ExecutableAlternative, ExecutionPhaseSpec, FeasibleFrontier, FrontierAlternative,
    OutputLayoutOrder, OutputPlacement, ReduceAttentionPayload, RegionCompositePayload,
    ScanWyPayload, TypedOpExecutionPayload,
};
use seismic_schedule::planning::region_compose::{
    EntryResourceEstimate, ParallelDomainSummary, RegionDispatchRegime, RegionValueId,
};

fn f32_port(name: &str, vid: Option<RegionValueId>, cols: i64, bytes: u64) -> StepOpPortDesc {
    StepOpPortDesc {
        port_name: name.to_string(),
        value_id: vid,
        dtype: DType::F32,
        repr: registry::representation("f32").expect("f32 repr"),
        geometry: WireGeometry::dense_row(cols, DType::F32),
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
    smem_bytes: u64,
    regs_per_thread: u32,
) -> StepOperatorNode {
    StepOperatorNode {
        node_idx: idx,
        entry_name: name.to_string(),
        bindings_signature: "M=1,H=4096".to_string(),
        regime: RegionDispatchRegime::Decode { batch_m: 1 },
        parallel_domain: ParallelDomainSummary {
            row_extent: Some("1".to_string()),
            col_extent: Some("4096".to_string()),
            row_owned_cta: true,
        },
        barrier_flags: OpBarrierFlags::default(),
        resource_estimate: EntryResourceEstimate {
            smem_bytes,
            regs_per_thread,
        },
        shared_input_key: None,
        inputs,
        outputs,
    }
}

fn make_spec(
    id: &str,
    device: &DeviceSpec,
    grid_ctas: u64,
    smem_bytes: u32,
    regs_per_thread: u32,
    union_tax_extra_regs: u32,
    total_flops: f64,
    global_bytes: u64,
    dynamic_barriers_per_cta: u32,
) -> PhysicalCandidateSpec {
    PhysicalCandidateSpec {
        id: id.to_string(),
        block_threads: 128,
        subgroup_width: device.capabilities().subgroup.fixed_width_or_scalar(),
        estimated_grid: [grid_ctas, 1, 1],
        smem_bytes,
        regs_per_thread,
        union_tax_extra_regs,
        compute: seismic_schedule::planner::ComputeDemand::vector_fp32(total_flops),
        link_us: 0.0,
        global_bytes,
        l2_bytes: 0,
        repeated_read_bytes: 0,
        instruction_demand: Default::default(),
        // This synthetic kernel stages one full tile per workgroup. The
        // barrier count can vary independently of the bytes transferred.
        workgroup_traffic: Some(WorkgroupTraffic::StagedPerCta(u64::from(smem_bytes))),
        dynamic_barriers_per_cta: seismic_schedule::planner::EventDemand::Exact(u64::from(dynamic_barriers_per_cta)),
        launch_count: 1,
    }
}

fn make_region_alt(
    ctx: &RegionCandidateContext<'_>,
    label: &'static str,
    primary_id: impl Into<String>,
    launches: Vec<PhysicalCandidateSpec>,
    internal_edges: Vec<DagMaterializationEdge>,
    internal_global_bytes: u64,
) -> RegionAlternative {
    let mut primary = launches[0].clone();
    primary.id = primary_id.into();
    let phases = if launches.len() == 1 {
        vec![ExecutionPhaseSpec::single_launch(0, label)]
    } else {
        launches
            .into_iter()
            .enumerate()
            .map(|(i, spec)| ExecutionPhaseSpec::launch(i as u32, label, spec))
            .collect()
    };
    let node_indices = ctx
        .node_positions
        .iter()
        .map(|&p| ctx.nodes[p].node_idx)
        .collect();
    let smem_bytes = primary.smem_bytes;
    RegionAlternative {
        exchange: None,
        alternative: ExecutableAlternative {
            payload: TypedOpExecutionPayload::RegionComposite(RegionCompositePayload {
                node_indices,
                is_horizontal_sibling: ctx.is_horizontal_sibling,
                equal_col_extent: ctx.equal_col_extent,
            }),
            diagnostic_label: label,
            phases,
            selected_planes: Vec::new(),
            local_temps: Vec::new(),
            eligibility: CandidateEligibility::generic(),
            proof_obligations: Vec::new(),
            bind_requirements: Vec::new(),
            physical_spec: primary,
        },
        local_layout: LaunchLocalSmemLayout {
            total_smem_bytes: smem_bytes,
            allocations: Vec::new(),
        },
        derived_fences: Vec::new(),
        continuation: ContinuationSignature::global_row_major(
            None,
            16,
            &CandidateEligibility::generic(),
        ),
        effects: EffectBarrierContract::from_fences(&[], false, false),
        internal_edges,
        internal_global_bytes,
        origin_sub_dags: Vec::new(),
        launch_units: Vec::new(),
    }
}

// ---------------------------------------------------------------------------
// Test 1: Fusion Chosen When Elided Materialization Beats Fusion Overhead
// ---------------------------------------------------------------------------

#[test]
fn fusion_chosen_when_elided_materialization_beats_overhead() {
    let profile = common::sm86_device_spec();
    let mid_bytes = 2 * 1024 * 1024u64; // 2 MiB per intermediate wire

    let nodes = vec![
        make_node(
            0,
            "rms_norm",
            vec![f32_port("x", None, 4096, mid_bytes)],
            vec![f32_port("y", Some(RegionValueId(1)), 4096, mid_bytes)],
            4096,
            32,
        ),
        make_node(
            1,
            "up_proj",
            vec![f32_port("x", Some(RegionValueId(1)), 4096, mid_bytes)],
            vec![f32_port("h", Some(RegionValueId(2)), 4096, mid_bytes)],
            8192,
            48,
        ),
        make_node(
            2,
            "silu_mul",
            vec![f32_port("h", Some(RegionValueId(2)), 4096, mid_bytes)],
            vec![f32_port("out", None, 4096, mid_bytes)],
            4096,
            32,
        ),
    ];

    let proposer = |ctx: &RegionCandidateContext<'_>| -> Vec<RegionAlternative> {
        let n = ctx.node_positions.len();
        if n == 1 {
            let node = &ctx.nodes[ctx.node_positions[0]];
            let id = format!("unfused_{}", node.entry_name);
            vec![make_region_alt(
                ctx,
                "unfused",
                id.clone(),
                vec![make_spec(
                    &id,
                    ctx.device,
                    164,
                    node.resource_estimate.smem_bytes as u32,
                    node.resource_estimate.regs_per_thread,
                    0,
                    4.0e7,
                    mid_bytes * 2,
                    0,
                )],
                Vec::new(),
                0,
            )]
        } else {
            let id = format!("fused_{}ops", n);
            // Fused kernel elides `ctx.elided_bytes` of DRAM round-trip and pays
            // only modest SMEM + barrier overhead.
            vec![make_region_alt(
                ctx,
                "fused",
                id.clone(),
                vec![make_spec(
                    &id,
                    ctx.device,
                    164,
                    24 * 1024,
                    64,
                    0,
                    4.0e7 * n as f64,
                    mid_bytes * 2, // Only external input + output; intermediates elided!
                    (n - 1) as u32,
                )],
                Vec::new(),
                0,
            )]
        }
    };

    let res = search_optimal_partition_plan(
        &nodes,
        &profile,
        &GlobalSearchConfig::default(),
        proposer,
    )
    .expect("global search must succeed");

    assert_eq!(res.region_count, 1, "all 3 ops should fuse into 1 region");
    assert_eq!(res.total_launch_count, 1, "fused region uses 1 launch");
    assert_eq!(res.plan.fused_launch_count, 1);
    assert_eq!(res.plan.scratch_backings.len(), 0, "all intermediates elided");
    assert_eq!(res.plan.elided_dram_bytes(), mid_bytes * 2);

    // First both internal values use the same backing. One live external
    // wire then prevents its removal, regardless of iteration order.
    let mut backings = std::collections::HashMap::from([
        (RegionValueId(1), 7),
        (RegionValueId(2), 7),
    ]);
    assert_eq!(res.plan.fully_elided_backings(&backings), std::collections::HashSet::from([7]));
    backings.insert(RegionValueId(3), 7);
    assert!(res.plan.fully_elided_backings(&backings).is_empty());
    backings.insert(RegionValueId(1), 8);
    assert_eq!(res.plan.fully_elided_backings(&backings), std::collections::HashSet::from([8]));

    // Compare against forced unfused (max_region_nodes = 1) to verify strictly lower wall time.
    let unfused_res = search_optimal_partition_plan(
        &nodes,
        &profile,
        &GlobalSearchConfig {
            max_region_nodes: 1,
            ..GlobalSearchConfig::default()
        },
        proposer,
    )
    .expect("unfused search must succeed");
    assert_eq!(unfused_res.region_count, 3);
    assert!(
        res.winning_cost.effective_wall_us < unfused_res.winning_cost.effective_wall_us,
        "fused ({:.3} us) must beat unfused ({:.3} us)",
        res.winning_cost.effective_wall_us,
        unfused_res.winning_cost.effective_wall_us
    );

    // Verify per-origin manifests and arena-retained typed ExecutableAlternative.
    assert_eq!(res.chosen_alternatives.len(), 1);
    let chosen_entry = res.arena.get(res.chosen_alternatives[0]);
    assert!(matches!(
        chosen_entry.alternative.payload,
        TypedOpExecutionPayload::RegionComposite(RegionCompositePayload { ref node_indices, .. })
            if node_indices == &[0, 1, 2]
    ));
    assert_eq!(res.origin_manifests.len(), 3);
    for (idx, m) in res.origin_manifests.iter().enumerate() {
        assert_eq!(m.node_idx, idx);
        assert_eq!(m.region_idx, 0);
        assert_eq!(m.chosen_recipe, "fused_3ops");
        assert_eq!(m.realized_kernels, vec![0]);
        assert_eq!(m.bytes_by_tier.elided_dram_bytes, mid_bytes * 2);
        assert!(m.critical_path_us() > 0.0);
    }
}

// ---------------------------------------------------------------------------
// Test 2: Unfused Chosen When Fusing Exceeds SMEM Cap or Register/Union-Tax Cap
// ---------------------------------------------------------------------------

#[test]
fn unfused_chosen_when_fusion_exceeds_smem_or_register_union_tax_cap() {
    let apple8 = common::apple8_device_spec(); // 32 KiB SMEM cap, 128 regs, union tax = true

    // Case A: SMEM cap exceeded by fused kernel (48 KiB > 32 KiB).
    let smem_nodes = vec![
        make_node(
            0,
            "stage_a",
            vec![f32_port("x", None, 1024, 4096)],
            vec![f32_port("mid", Some(RegionValueId(10)), 1024, 4096)],
            16 * 1024,
            40,
        ),
        make_node(
            1,
            "stage_b",
            vec![f32_port("mid", Some(RegionValueId(10)), 1024, 4096)],
            vec![f32_port("y", None, 1024, 4096)],
            16 * 1024,
            40,
        ),
    ];

    let smem_res = search_optimal_partition_plan(
        &smem_nodes,
        &apple8,
        &GlobalSearchConfig::default(),
        |ctx| {
            if ctx.node_positions.len() == 1 {
                let n = &ctx.nodes[ctx.node_positions[0]];
                let id = format!("unfused_{}", n.entry_name);
                vec![make_region_alt(
                    ctx,
                    "unfused",
                    id.clone(),
                    vec![make_spec(&id, ctx.device, 38, 16 * 1024, 40, 0, 1.0e6, 8192, 0)],
                    Vec::new(),
                    0,
                )]
            } else {
                vec![make_region_alt(
                    ctx,
                    "fused_48k_smem",
                    "fused_48k_smem",
                    vec![make_spec(
                        "fused_48k_smem",
                        ctx.device,
                        38,
                        48 * 1024, // Exceeds Apple8 32 KiB TG-SRAM cap!
                        64,
                        0,
                        2.0e6,
                        8192,
                        1,
                    )],
                    Vec::new(),
                    0,
                )]
            }
        },
    )
    .expect("unfused fallback must succeed when fused exceeds SMEM");

    assert_eq!(smem_res.region_count, 2, "must choose unfused 2-region plan");
    assert_eq!(smem_res.total_launch_count, 2);
    assert_eq!(smem_res.plan.scratch_backings.len(), 1);
    assert!(smem_res.stats.infeasible_candidates_rejected >= 1);
    assert!(matches!(
        smem_res.plan.cuts[0].reason,
        PartitionCutReason::SmemBudgetExceeded {
            required_bytes: 49152,
            limit_bytes: 32768
        }
    ));
    assert!(
        smem_res.origin_manifests[0]
            .rejected_reasons
            .iter()
            .any(|r| r.contains("fused_48k_smem")),
        "origin manifest must record rejected fused SMEM candidate"
    );

    // Case B: Apple8 dynamic-caching union tax causes fused kernel to exceed 128 regs
    // (80 hot regs + 56 union_tax_extra_regs = 136 > 128).
    let reg_res = search_optimal_partition_plan(
        &smem_nodes,
        &apple8,
        &GlobalSearchConfig::default(),
        |ctx| {
            if ctx.node_positions.len() == 1 {
                let n = &ctx.nodes[ctx.node_positions[0]];
                let id = format!("unfused_{}", n.entry_name);
                vec![make_region_alt(
                    ctx,
                    "unfused",
                    id.clone(),
                    vec![make_spec(&id, ctx.device, 38, 8192, 64, 0, 1.0e6, 8192, 0)],
                    Vec::new(),
                    0,
                )]
            } else {
                vec![make_region_alt(
                    ctx,
                    "fused_union_tax_spill",
                    "fused_union_tax_spill",
                    vec![make_spec(
                        "fused_union_tax_spill",
                        ctx.device,
                        38,
                        16 * 1024,
                        80,
                        56, // 80 + 56 = 136 > 128 on Apple8!
                        2.0e6,
                        8192,
                        1,
                    )],
                    Vec::new(),
                    0,
                )]
            }
        },
    )
    .expect("unfused fallback must succeed when fused exceeds Apple8 union-tax reg cap");

    assert_eq!(reg_res.region_count, 2);
    assert!(matches!(
        reg_res.plan.cuts[0].reason,
        PartitionCutReason::RegisterBudgetExceeded {
            required_regs: 136,
            limit_regs: 128
        }
    ));
}

// ---------------------------------------------------------------------------
// Test 3: Unfused Chosen When Fusing Is Feasible But Increases Critical Path
// ---------------------------------------------------------------------------

#[test]
fn unfused_chosen_when_feasible_fusion_increases_critical_path() {
    let apple8 = common::apple8_device_spec();
    let tiny_wire = 1024u64; // Tiny 1 KiB intermediate: eliding it saves ~0.01 us

    let nodes = vec![
        make_node(
            0,
            "heavy_a",
            vec![f32_port("x", None, 256, 4 * 1024 * 1024)],
            vec![f32_port("t", Some(RegionValueId(20)), 256, tiny_wire)],
            4096,
            32,
        ),
        make_node(
            1,
            "heavy_b",
            vec![f32_port("t", Some(RegionValueId(20)), 256, tiny_wire)],
            vec![f32_port("y", None, 256, 4 * 1024 * 1024)],
            4096,
            32,
        ),
    ];

    let res = search_optimal_partition_plan(
        &nodes,
        &apple8,
        &GlobalSearchConfig::default(),
        |ctx| {
            if ctx.node_positions.len() == 1 {
                let n = &ctx.nodes[ctx.node_positions[0]];
                let id = format!("unfused_{}", n.entry_name);
                // High occupancy (32 regs, 4 KiB SMEM), fast latency hiding.
                vec![make_region_alt(
                    ctx,
                    "unfused",
                    id.clone(),
                    vec![make_spec(
                        &id,
                        ctx.device,
                        76,
                        4096,
                        32,
                        0,
                        2.0e8,
                        4 * 1024 * 1024,
                        0,
                    )],
                    Vec::new(),
                    0,
                )]
            } else {
                // Fused kernel IS feasible (28 KiB <= 32 KiB, 120 regs <= 128),
                // but collapses occupancy to 1 CTA/SM and adds 500 dynamic CTA barriers
                // + recomputed work, strictly increasing critical path!
                vec![make_region_alt(
                    ctx,
                    "fused_low_occ_slow",
                    "fused_low_occ_slow",
                    vec![make_spec(
                        "fused_low_occ_slow",
                        ctx.device,
                        76,
                        28 * 1024,
                        120,
                        0,
                        6.0e8,
                        8 * 1024 * 1024,
                        500,
                    )],
                    Vec::new(),
                    0,
                )]
            }
        },
    )
    .expect("search must succeed");

    assert_eq!(
        res.region_count, 2,
        "search must NOT blindly fuse when unfused has strictly lower critical path"
    );
    assert_eq!(res.total_launch_count, 2);
    assert_eq!(res.stats.infeasible_candidates_rejected, 0, "fused candidate was feasible");
    assert!(res.plan.unresolved.is_empty(), "comparison requires priced competitors");
    assert!(
        matches!(
            res.plan.cuts[0].reason,
            PartitionCutReason::CostModelPrefersUnfused {
                fused_wall_us_x1000,
                unfused_wall_us_x1000,
            } if unfused_wall_us_x1000 < fused_wall_us_x1000
        ),
        "cut reason must record CostModelPrefersUnfused, got {:?}",
        res.plan.cuts[0].reason
    );
    assert_eq!(res.origin_manifests[0].chosen_recipe, "unfused_heavy_a");
    assert_eq!(res.origin_manifests[1].chosen_recipe, "unfused_heavy_b");
}

// ---------------------------------------------------------------------------
// Test 4: Dominance Pruning + Bounded Search Optimality
// ---------------------------------------------------------------------------

#[test]
fn unpriced_prefix_needs_a_strict_completion_bound_to_displace_a_priced_plan() {
    let device = common::sm86_device_spec();
    let nodes = [
        make_node(0, "producer", vec![], vec![], 0, 16),
        make_node(1, "tail", vec![], vec![], 0, 16),
    ];
    let order = [vec![], vec![0]];
    // A tie preserves the priced path. The 512-byte case wins even if
    // every request charges both services. With an additional 2800 L2
    // bytes, the no-reuse projection still wins but the upper bound loses
    // (3312 / 2800 ns exceeds 1024 / 936 ns).
    for (requests, l2, expected) in [
        (1024, 0, "priced"), (512, 0, "replay"), (512, 2800, "priced"),
    ] {
        let result = search_optimal_partition_plan(
            &nodes, &device,
            &GlobalSearchConfig { predecessors: Some(&order), ..Default::default() },
            |ctx| {
                let alt = |spec: PhysicalCandidateSpec| {
                    let id = spec.id.clone();
                    make_region_alt(ctx, "map", id, vec![spec], vec![], 0)
                };
                let base = |name| make_spec(name, &device, 164, 0, 16, 0, 0.0, 0, 0);
                match ctx.node_positions {
                    [0] => {
                        let mut replay = base("replay");
                        replay.repeated_read_bytes = requests;
                        replay.l2_bytes = l2;
                        let mut priced = base("priced");
                        priced.global_bytes = 1024;
                        priced.l2_bytes = 1024;
                        vec![alt(replay), alt(priced)]
                    }
                    [1] => vec![alt(base("tail"))],
                    _ => panic!("no fusion wire"),
                }
            },
        ).unwrap();
        assert_eq!(result.stats.complete_plans_evaluated, 2);
        assert_eq!(result.winning_dag.nodes[0].id, expected);
        assert_eq!(result.winning_cost.predicted_us().is_ok(), expected == "priced");
        assert!(matches!(result.plan.unresolved.as_slice(),
            [SearchGap::MissingRates { services }] if *services == seismic_schedule::planner::MissingServiceRates::CACHE_REUSE));
    }
}

#[test]
fn dominance_pruning_eliminates_strictly_worse_partial_partitions() {
    let profile = common::sm86_device_spec();
    let wire_bytes = 512 * 1024u64;

    let nodes = vec![
        make_node(
            0,
            "op0",
            vec![f32_port("in", None, 1024, wire_bytes)],
            vec![f32_port("w1", Some(RegionValueId(1)), 1024, wire_bytes)],
            4096,
            32,
        ),
        make_node(
            1,
            "op1",
            vec![f32_port("w1", Some(RegionValueId(1)), 1024, wire_bytes)],
            vec![f32_port("w2", Some(RegionValueId(2)), 1024, wire_bytes)],
            4096,
            32,
        ),
        make_node(
            2,
            "op2",
            vec![f32_port("w2", Some(RegionValueId(2)), 1024, wire_bytes)],
            vec![f32_port("w3", Some(RegionValueId(3)), 1024, wire_bytes)],
            4096,
            32,
        ),
        make_node(
            3,
            "op3",
            vec![f32_port("w3", Some(RegionValueId(3)), 1024, wire_bytes)],
            vec![f32_port("out", None, 1024, wire_bytes)],
            4096,
            32,
        ),
    ];

    // Propose 3 alternatives per region: fast/clean, slow/bloated (strictly dominated),
    // and medium/high-scratch (also strictly dominated).
    let res = search_optimal_partition_plan(
        &nodes,
        &profile,
        &GlobalSearchConfig::default(),
        |ctx| {
            let k = ctx.node_positions.len();
            let tag = format!("r{}_{}", ctx.node_positions[0], k);
            vec![
                make_region_alt(
                    ctx,
                    "fast",
                    format!("{tag}_fast"),
                    vec![make_spec(
                        &format!("{tag}_fast"),
                        ctx.device,
                        164,
                        8192,
                        40,
                        0,
                        2.0e7 * k as f64,
                        wire_bytes * 2,
                        0,
                    )],
                    Vec::new(),
                    0,
                ),
                make_region_alt(
                    ctx,
                    "dominated_slow",
                    format!("{tag}_dominated_slow"),
                    vec![make_spec(
                        &format!("{tag}_dominated_slow"),
                        ctx.device,
                        164,
                        24 * 1024,
                        96,
                        0,
                        8.0e7 * k as f64,
                        wire_bytes * 4,
                        50,
                    )],
                    Vec::new(),
                    256 * 1024,
                ),
                make_region_alt(
                    ctx,
                    "dominated_mid",
                    format!("{tag}_dominated_mid"),
                    vec![make_spec(
                        &format!("{tag}_dominated_mid"),
                        ctx.device,
                        164,
                        16 * 1024,
                        64,
                        0,
                        5.0e7 * k as f64,
                        wire_bytes * 3,
                        20,
                    )],
                    Vec::new(),
                    128 * 1024,
                ),
            ]
        },
    )
    .expect("dominance search must succeed");
    assert!(res.plan.unresolved.is_empty(), "dominance uses fully specified alternatives");

    assert!(
        res.stats.states_dominance_pruned > 0,
        "strictly dominated partial partitions must be pruned, got stats={:?}",
        res.stats
    );
    assert_eq!(res.region_count, 1, "fully fused fast recipe should win");
    assert_eq!(res.origin_manifests[0].chosen_recipe, "r0_4_fast");
}

// ---------------------------------------------------------------------------
// Test 5: Protocol / Effect / Barrier / Fan-Out Cut Legality
// ---------------------------------------------------------------------------

#[test]
fn protocol_and_effect_cut_legality_forbids_illegal_fusion() {
    let profile = common::sm86_device_spec();

    let mut n0 = make_node(
        0,
        "pre_allreduce",
        vec![],
        vec![f32_port("w1", Some(RegionValueId(1)), 512, 2048)],
        2048,
        32,
    );
    let mut n1 = make_node(
        1,
        "ring_allreduce",
        vec![f32_port("w1", Some(RegionValueId(1)), 512, 2048)],
        vec![f32_port("w2", Some(RegionValueId(2)), 512, 2048)],
        2048,
        32,
    );
    n1.barrier_flags.has_ring_protocol = true;

    let mut n2 = make_node(
        2,
        "post_norm",
        vec![f32_port("w2", Some(RegionValueId(2)), 512, 2048)],
        vec![f32_port("w3", Some(RegionValueId(3)), 512, 2048)],
        2048,
        32,
    );
    n2.outputs[0].escaped_external = true;

    let n3 = make_node(
        3,
        "consumer",
        vec![f32_port("w3", Some(RegionValueId(3)), 512, 2048)],
        vec![],
        2048,
        32,
    );

    let mut n4 = make_node(
        4,
        "cross_step_pub",
        vec![],
        vec![],
        2048,
        32,
    );
    n4.barrier_flags.has_cross_step_publish = true;
    n0.outputs[0].has_external_state_effect = false;

    let nodes = vec![n0, n1, n2, n3, n4];

    // Legal region spans MUST ONLY contain singletons (no multi-node span crosses
    // ring protocol, escaped external read, or cross-step publish).
    let spans = enumerate_legal_region_spans(&nodes, 5);
    assert_eq!(
        spans,
        vec![(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)],
        "no multi-node fusion may cross protocol, escaped-external, or publish boundaries"
    );

    let res = search_optimal_partition_plan(
        &nodes,
        &profile,
        &GlobalSearchConfig::default(),
        |ctx| {
            let node = &ctx.nodes[ctx.node_positions[0]];
            let id = format!("single_{}", node.entry_name);
            vec![make_region_alt(
                ctx,
                "single",
                id.clone(),
                vec![make_spec(&id, ctx.device, 82, 2048, 32, 0, 1.0e6, 4096, 0)],
                Vec::new(),
                0,
            )]
        },
    )
    .expect("legal cut search must succeed");

    assert_eq!(res.region_count, 5);
    assert_eq!(res.plan.cuts.len(), 4);
    assert_eq!(
        res.plan.cuts[0].reason,
        PartitionCutReason::CollectiveOrRingProtocol
    );
    assert_eq!(
        res.plan.cuts[1].reason,
        PartitionCutReason::CollectiveOrRingProtocol
    );
    assert_eq!(
        res.plan.cuts[2].reason,
        PartitionCutReason::EscapedExternalRead {
            value_id: RegionValueId(3)
        }
    );
    assert_eq!(
        res.plan.cuts[3].reason,
        PartitionCutReason::CrossStepPublish
    );
    assert_eq!(res.plan.scratch_backings.len(), 3);
}

// ---------------------------------------------------------------------------
// Test 6: Launch Count != Region Count (Multi-Launch Split-KV Region)
// ---------------------------------------------------------------------------

#[test]
fn region_count_strictly_separated_from_launch_count_for_split_kv() {
    let profile = common::sm86_device_spec();

    let mut qkv = make_node(
        0,
        "qkv_proj",
        vec![f32_port("x", None, 4096, 16384)],
        vec![f32_port("qkv", Some(RegionValueId(50)), 4096, 16384)],
        4096,
        48,
    );
    qkv.barrier_flags.has_sync_or_event_barrier = true; // Force clean 2-region boundary

    let attn = make_node(
        1,
        "attention_decode",
        vec![f32_port("qkv", Some(RegionValueId(50)), 4096, 16384)],
        vec![f32_port("o", None, 4096, 16384)],
        16 * 1024,
        64,
    );

    let nodes = vec![qkv, attn];
    let split_kv_partial_bytes = 64 * 1024u64;

    let res = search_optimal_partition_plan(
        &nodes,
        &profile,
        &GlobalSearchConfig::default(),
        |ctx| {
            let pos = ctx.node_positions[0];
            if pos == 0 {
                vec![make_region_alt(
                    ctx,
                    "qkv_1launch",
                    "qkv_1launch",
                    vec![make_spec(
                        "qkv_launch",
                        ctx.device,
                        82,
                        4096,
                        48,
                        0,
                        2.0e7,
                        32768,
                        0,
                    )],
                    Vec::new(),
                    0,
                )]
            } else {
                // Compare 1-launch slow attention vs 2-launch Split-KV (Partial + Merge)
                // that achieves much higher SM utilization and wins on critical path!
                vec![
                    make_region_alt(
                        ctx,
                        "attn_1launch_underutilized",
                        "attn_1launch_underutilized",
                        vec![make_spec(
                            "attn_single",
                            ctx.device,
                            8, // Only 8 CTAs on 82-SM GPU -> severely underutilized!
                            16 * 1024,
                            64,
                            0,
                            8.0e7,
                            8 * 1024 * 1024,
                            16,
                        )],
                        Vec::new(),
                        0,
                    ),
                    make_region_alt(
                        ctx,
                        "attn_split_kv_2launch",
                        "attn_split_kv_2launch",
                        vec![
                            make_spec(
                                "attn_split_kv_partial",
                                ctx.device,
                                164, // Full GPU saturation!
                                16 * 1024,
                                64,
                                0,
                                8.0e7,
                                8 * 1024 * 1024 + split_kv_partial_bytes,
                                4,
                            ),
                            make_spec(
                                "attn_split_kv_merge",
                                ctx.device,
                                32,
                                4096,
                                32,
                                0,
                                1.0e6,
                                split_kv_partial_bytes + 16384,
                                1,
                            ),
                        ],
                        vec![DagMaterializationEdge::ordering(0, 1)],
                        split_kv_partial_bytes,
                    ),
                ]
            }
        },
    )
    .expect("split-KV search must succeed");

    // 2 regions, but 3 launches (1 for qkv_proj + 2 for attention_decode Split-KV)!
    assert_eq!(res.region_count, 2);
    assert_eq!(res.plan.regions.len(), 2);
    assert_eq!(res.total_launch_count, 3);
    assert_eq!(res.plan.fused_launch_count, 3);
    assert_ne!(
        res.region_count, res.total_launch_count,
        "region count and launch count must be tracked independently"
    );
    assert_eq!(res.winning_dag.nodes.len(), 3);
    assert_eq!(res.origin_manifests[0].realized_kernels, vec![0]);
    assert_eq!(res.origin_manifests[1].chosen_recipe, "attn_split_kv_2launch");
    assert_eq!(res.origin_manifests[1].realized_kernels, vec![1, 2]);
    assert_eq!(
        res.origin_manifests[1].bytes_by_tier.global_bytes,
        8 * 1024 * 1024 + 2 * split_kv_partial_bytes + 16384,
        "one partial write and one merge read"
    );
}

// ---------------------------------------------------------------------------
// Test 7: `partition_step_dag` Requires Calibrated Profile & Propagates Infeasibility
// ---------------------------------------------------------------------------

#[test]
fn partition_step_dag_uses_calibrated_profile_and_propagates_typed_infeasibility() {
    let base = common::sm86_device_spec();
    let mut limits = base.limits().clone();
    limits.residency.reported_mut().unwrap().max_regs_per_thread = 100;
    let profile = DeviceSpec::try_new(
        base.device_id().clone(),
        base.capabilities().clone(),
        limits,
        base.dialect_floor().clone(),
        base.hierarchy().clone(),
    )
    .expect("valid sm86 device with 100 reg cap");

    let mut gate = make_node(0, "gate", vec![], vec![], 2048, 64);
    gate.shared_input_key = Some("x_act".to_string());
    let mut up = make_node(1, "up", vec![], vec![], 2048, 64);
    up.shared_input_key = Some("x_act".to_string());

    let plan = partition_step_dag(&[gate, up], &profile).expect("feasible singletons must succeed");
    assert_eq!(plan.regions.len(), 2);
    assert_eq!(plan.fused_launch_count, 2);
    assert!(matches!(
        plan.cuts[0].reason,
        PartitionCutReason::RegisterBudgetExceeded {
            required_regs: 128,
            limit_regs: 100
        }
    ));

    // Singleton node exceeding target SMEM must propagate `Err(PartitionError::InfeasiblePrefix)`
    // — NEVER silently clamping SMEM/regs!
    let oversized = make_node(0, "oversized_smem", vec![], vec![], 512 * 1024, 32);
    let err = partition_step_dag(&[oversized], &profile)
        .expect_err("oversized singleton must return typed PartitionError, never silently clamp");
    assert!(matches!(
        err,
        PartitionError::InfeasiblePrefix { prefix_len: 1, .. }
    ));
}

// ---------------------------------------------------------------------------
// Test 8: Global Continuation Pricing (A = 1 + 8 vs B = 2 + 0) + Sole Constructor
// ---------------------------------------------------------------------------

#[test]
fn global_continuation_pricing_selects_b_over_locally_cheaper_mismatched_a() {
    let profile = common::sm86_device_spec();
    let f32_repr = registry::representation("f32").expect("f32 repr");
    let wire_bytes = 2 * 1024 * 1024u64; // 2 MiB boundary wire

    // Force a cut between node 0 and node 1 (e.g. cross-step publish on node 0)
    // so the global search must pick between predecessor frontier alternatives A and B.
    let mut prod = make_node(
        0,
        "producer_proj",
        vec![f32_port("x", None, 4096, wire_bytes)],
        vec![f32_port("mid", Some(RegionValueId(99)), 4096, wire_bytes)],
        2048,
        32,
    );
    prod.barrier_flags.has_cross_step_publish = true;

    let cons = make_node(
        1,
        "consumer_scan",
        vec![f32_port("mid", Some(RegionValueId(99)), 4096, wire_bytes)],
        vec![f32_port("out", None, 4096, wire_bytes)],
        2048,
        32,
    );
    let nodes = vec![prod, cons];

    // Solve real SMEM layouts + derived fences for A, B, and consumer.
    let temp_req = |id: &str, bytes: i64| -> Vec<LocalTempRequest> {
        vec![LocalTempRequest {
            id: id.to_string(),
            owner_origin: id.to_string(),
            scope: ValueReplicationScope::Cta,
            elem_bytes: 1,
            extents: vec![SymExpr::Const(bytes)],
            align_bytes: 16,
            live_interval: (0, 1),
            participant: ParticipantKind::CrossLaneCollective,
            phase_deps: vec![0],
        }]
    };
    let solved_a =
        solve_launch_local_layout(&temp_req("smem_a", 1024), profile.limits().max_smem_bytes_per_cta, &|_| {
            None
        })
        .expect("solve_a");
    let solved_b =
        solve_launch_local_layout(&temp_req("smem_b", 2048), profile.limits().max_smem_bytes_per_cta, &|_| {
            None
        })
        .expect("solve_b");
    let solved_c = solve_launch_local_layout(
        &temp_req("smem_cons", 1024),
        profile.limits().max_smem_bytes_per_cta,
        &|_| None,
    )
    .expect("solve_c");

    let alt_a_spec = make_spec(
        "prod_alt_A_col_major_fast_local",
        &profile,
        82,
        solved_a.layout.total_smem_bytes,
        32,
        0,
        1.0e7,
        wire_bytes, // Locally cheaper (~1 unit)
        solved_a.derived_fences.len() as u32,
    );
    let alt_b_spec = make_spec(
        "prod_alt_B_row_major_matched",
        &profile,
        82,
        solved_b.layout.total_smem_bytes,
        40,
        0,
        2.0e7,
        wire_bytes + 256 * 1024, // Slightly more expensive locally (~2 units)
        solved_b.derived_fences.len() as u32,
    );
    let cons_spec = make_spec(
        "cons_row_major",
        &profile,
        82,
        solved_c.layout.total_smem_bytes,
        32,
        0,
        1.0e7,
        wire_bytes,
        solved_c.derived_fences.len() as u32,
    );

    let cont_a = ContinuationSignature::global_row_major(
        Some(f32_repr),
        16,
        &CandidateEligibility::generic(),
    )
    .with_escaping_outputs(vec![BoundaryTensorLayout {
        port_name: "mid".to_string(),
        placement: OutputPlacement::GlobalDram,
        layout: OutputLayoutOrder::ColMajorContiguous, // MISMATCHED with consumer!
        repr: Some(f32_repr),
        align_bytes: 16,
    }]);
    let cont_b = ContinuationSignature::global_row_major(
        Some(f32_repr),
        16,
        &CandidateEligibility::generic(),
    )
    .with_escaping_outputs(vec![BoundaryTensorLayout {
        port_name: "mid".to_string(),
        placement: OutputPlacement::GlobalDram,
        layout: OutputLayoutOrder::RowMajorContiguous, // MATCHES consumer!
        repr: Some(f32_repr),
        align_bytes: 16,
    }]);
    let cont_cons = ContinuationSignature::global_row_major(
        Some(f32_repr),
        16,
        &CandidateEligibility::generic(),
    )
    .with_inputs(vec![BoundaryTensorLayout {
        port_name: "mid".to_string(),
        placement: OutputPlacement::GlobalDram,
        layout: OutputLayoutOrder::RowMajorContiguous,
        repr: Some(f32_repr),
        align_bytes: 16,
    }]);

    let prod_frontier = FeasibleFrontier::from_candidates(
        vec![
            FrontierAlternative::new(
                ExecutableAlternative {
                    payload: TypedOpExecutionPayload::RegionComposite(RegionCompositePayload {
                        node_indices: vec![0],
                        is_horizontal_sibling: false,
                        equal_col_extent: false,
                    }),
                    diagnostic_label: "prod_alt_A",
                    phases: vec![ExecutionPhaseSpec::single_launch(0, "prod_alt_A")],
                    selected_planes: Vec::new(),
                    local_temps: temp_req("smem_a", 1024),
                    eligibility: CandidateEligibility::generic(),
                    proof_obligations: solved_a.proof_obligations,
                    bind_requirements: Vec::new(),
                    physical_spec: alt_a_spec,
                },
                solved_a.layout,
                solved_a.derived_fences.clone(),
                cont_a,
                EffectBarrierContract::from_fences(&solved_a.derived_fences, false, true),
                1_000.0,
            ),
            FrontierAlternative::new(
                ExecutableAlternative {
                    payload: TypedOpExecutionPayload::RegionComposite(RegionCompositePayload {
                        node_indices: vec![0],
                        is_horizontal_sibling: false,
                        equal_col_extent: false,
                    }),
                    diagnostic_label: "prod_alt_B",
                    phases: vec![ExecutionPhaseSpec::single_launch(0, "prod_alt_B")],
                    selected_planes: Vec::new(),
                    local_temps: temp_req("smem_b", 2048),
                    eligibility: CandidateEligibility::generic(),
                    proof_obligations: solved_b.proof_obligations,
                    bind_requirements: Vec::new(),
                    physical_spec: alt_b_spec,
                },
                solved_b.layout.clone(),
                solved_b.derived_fences.clone(),
                cont_b,
                EffectBarrierContract::from_fences(&solved_b.derived_fences, false, true),
                2_000.0,
            ),
        ],
        Vec::new(),
    )
    .expect("producer frontier must retain both A and B");
    assert_eq!(
        prod_frontier.len(),
        2,
        "provider frontier must NOT prune B when A has a different escaping layout"
    );

    let cons_frontier = FeasibleFrontier::from_candidates(
        vec![FrontierAlternative::new(
            ExecutableAlternative {
                payload: TypedOpExecutionPayload::RegionComposite(RegionCompositePayload {
                    node_indices: vec![1],
                    is_horizontal_sibling: false,
                    equal_col_extent: false,
                }),
                diagnostic_label: "cons_row_major",
                phases: vec![ExecutionPhaseSpec::single_launch(0, "cons_row_major")],
                selected_planes: Vec::new(),
                local_temps: temp_req("smem_cons", 1024),
                eligibility: CandidateEligibility::generic(),
                proof_obligations: solved_c.proof_obligations,
                bind_requirements: Vec::new(),
                physical_spec: cons_spec,
            },
            solved_c.layout,
            solved_c.derived_fences.clone(),
            cont_cons,
            EffectBarrierContract::from_fences(&solved_c.derived_fences, false, false),
            1_000.0,
        )],
        Vec::new(),
    )
    .expect("consumer frontier");

    let res = search_optimal_partition_plan_from_frontiers(
        &nodes,
        &profile,
        &GlobalSearchConfig::default(),
        |ctx| match ctx.node_positions {
            [0] => Some(prod_frontier.clone()),
            [1] => Some(cons_frontier.clone()),
            _ => None,
        },
    )
    .expect("global continuation search must succeed");

    assert_eq!(res.region_count, 2);
    assert_eq!(
        res.origin_manifests[0].chosen_recipe,
        "prod_alt_B_row_major_matched",
        "only B supplies the requested layout without an unimplemented conversion"
    );
    assert_eq!(
        res.total_launch_count, 2,
        "winning plan with B must require ZERO boundary conversion launches"
    );

    // Move owned winning regions out of the arena intact (zero cloning/dropping).
    let (_plan, winning_regions) = res.into_winning_regions();
    assert_eq!(winning_regions.len(), 2);
    assert_eq!(winning_regions[0].alternative.diagnostic_label, "prod_alt_B");
    assert_eq!(winning_regions[0].local_layout.total_smem_bytes, 2048);
    assert_eq!(winning_regions[0].derived_fences, solved_b.derived_fences);
}

// ---------------------------------------------------------------------------
// Test 9: Mandatory AND/OR Composition Witness (No Survivor Omits Mandatory Ops;
//         Missing Required Scan Fails Infeasible With Explicit Reason)
// ---------------------------------------------------------------------------

#[test]
fn mandatory_and_or_witness_never_omits_required_ops_and_rejects_missing_scan() {
    let profile = common::sm86_device_spec();
    let f32_repr = registry::representation("f32").expect("f32 repr");

    let mk_cand = |id: &str, label: &'static str, cost_ns: f64, bytes: u64| -> FrontierAlternative {
        FrontierAlternative::new(
            ExecutableAlternative {
                payload: TypedOpExecutionPayload::RegionComposite(RegionCompositePayload {
                    node_indices: vec![0],
                    is_horizontal_sibling: false,
                    equal_col_extent: false,
                }),
                diagnostic_label: label,
                phases: vec![ExecutionPhaseSpec::single_launch(0, label)],
                selected_planes: Vec::new(),
                local_temps: Vec::new(),
                eligibility: CandidateEligibility::generic(),
                proof_obligations: Vec::new(),
                bind_requirements: Vec::new(),
                physical_spec: make_spec(id, &profile, 82, 1024, 32, 0, 1.0e6, bytes, 0),
            },
            LaunchLocalSmemLayout {
                total_smem_bytes: 1024,
                allocations: Vec::new(),
            },
            Vec::new(),
            ContinuationSignature::global_row_major(
                Some(f32_repr),
                16,
                &CandidateEligibility::generic(),
            ),
            EffectBarrierContract::from_fences(&[], false, false),
            cost_ns,
        )
    };

    // Mandatory op 1: 2 distinct choices (differing in continuation alignment so both survive).
    let mut op1_c1 = mk_cand("op1_choice1", "op1_c1", 5_000.0, 65536);
    op1_c1.continuation.escaping_outputs[0].align_bytes = 16;
    let mut op1_c2 = mk_cand("op1_choice2", "op1_c2", 6_000.0, 32768);
    op1_c2.continuation.escaping_outputs[0].align_bytes = 32;
    let op1_frontier = FeasibleFrontier::from_candidates(vec![op1_c1, op1_c2], Vec::new()).unwrap();
    assert_eq!(op1_frontier.len(), 2);

    // Mandatory op 2: 2 distinct choices.
    let mut op2_c1 = mk_cand("op2_choice1", "op2_c1", 7_000.0, 65536);
    op2_c1.continuation.escaping_outputs[0].layout = OutputLayoutOrder::RowMajorContiguous;
    let mut op2_c2 = mk_cand("op2_choice2", "op2_c2", 8_000.0, 32768);
    op2_c2.continuation.escaping_outputs[0].layout = OutputLayoutOrder::ColMajorContiguous;
    let op2_frontier = FeasibleFrontier::from_candidates(vec![op2_c1, op2_c2], Vec::new()).unwrap();
    assert_eq!(op2_frontier.len(), 2);

    // Cheap unrelated map op (100 ns — orders of magnitude cheaper than op1 and op2!).
    let cheap_map = FeasibleFrontier::from_candidates(
        vec![mk_cand("cheap_map", "cheap_map", 100.0, 1024)],
        Vec::new(),
    )
    .unwrap();

    // Combine via AND-over-obligations: EVERY survivor MUST cover op1 AND op2 AND cheap_map!
    let combined = combine_mandatory_op_frontiers(
        vec![
            (StmtId(1), op1_frontier.clone()),
            (StmtId(2), op2_frontier.clone()),
            (StmtId(3), cheap_map.clone()),
        ],
    )
    .expect("AND combination of feasible mandatory ops must succeed");

    assert!(!combined.is_empty());
    for entry in combined.entries() {
        let launches = entry.alternative.launch_payloads();
        assert_eq!(
            launches.len(),
            3,
            "every survivor must contain all 3 mandatory op launches (op1 AND op2 AND cheap_map), got {}",
            launches.len()
        );
        assert!(
            launches.iter().any(|l| l.physical_spec.id.starts_with("op1_")),
            "survivor must cover mandatory op1"
        );
        assert!(
            launches.iter().any(|l| l.physical_spec.id.starts_with("op2_")),
            "survivor must cover mandatory op2"
        );
        assert!(
            launches.iter().any(|l| l.physical_spec.id == "cheap_map"),
            "survivor must cover cheap_map"
        );
        assert!(
            entry.local_cost_ns >= 12_100.0,
            "combined cost ({}) must sum all mandatory ops (cheap_map cannot pretend to cover the region!)",
            entry.local_cost_ns
        );
    }

    // Missing required scan -> MUST fail closed with explicit infeasible reason!
    let missing_scan = FeasibleFrontier::from_candidates(
        Vec::new(),
        vec!["scan_wy: required HouseholderDelta scan has no feasible realization".to_string()],
    );
    let err = missing_scan.expect_err("missing required scan must return Err");
    assert!(
        err.contains("HouseholderDelta"),
        "error must explain missing required scan, got: {err}"
    );
}

// ---------------------------------------------------------------------------
// Test 11: ResourceGraph Backing Flip (`Dedicated` vs `CacheBacked`) Changes
// Real `partition.rs` Winner Selection While Both Candidates Remain Legal
// ---------------------------------------------------------------------------

#[test]
fn resource_graph_backing_flip_changes_real_partition_winner_while_both_legal() {
    let profile = common::sm86_device_spec();
    let dedicated_rg = common::sm86_resource_graph(MemoryBackingKind::Dedicated);
    let cache_backed_rg = common::sm86_resource_graph(MemoryBackingKind::CacheBacked);

    let node = make_node(
        0,
        "staged_vs_direct",
        vec![f32_port("x", None, 4096, 1024 * 1024)],
        vec![f32_port("y", None, 4096, 1024 * 1024)],
        0,
        32,
    );

    // Two candidates that are BOTH legal under both Dedicated and CacheBacked:
    // - `staged_smem`: stages 8 KiB per CTA in workgroup memory across 512 CTAs
    //   (saving 8 MiB of DRAM traffic vs direct, at the cost of workgroup staging).
    // - `direct_cached`: 0 SMEM, slightly higher DRAM traffic (no workgroup staging).
    // On `Dedicated`, dedicated SRAM staging is cheap so `staged_smem` wins;
    // flipping ONLY `ResourceGraph` backing to `CacheBacked` charges `(2+R)*Q`
    // LSU/L1 + dirty writeback L2 traffic, flipping the real winner to `direct_cached`!
    let proposer = |ctx: &RegionCandidateContext<'_>| {
        let staged = make_region_alt(
            ctx,
            "staged_smem",
            "staged_smem",
            vec![make_spec(
                "staged_smem",
                ctx.device,
                512,
                8 * 1024,
                32,
                0,
                1.0e8,
                64 * 1024 * 1024,
                2,
            )],
            Vec::new(),
            0,
        );
        let direct = make_region_alt(
            ctx,
            "direct_cached",
            "direct_cached",
            vec![make_spec(
                "direct_cached",
                ctx.device,
                512,
                0,
                32,
                0,
                1.0e8,
                72 * 1024 * 1024,
                0,
            )],
            Vec::new(),
            0,
        );
        Ok(RegionProposals::from(vec![(staged, ()), (direct, ())]))
    };

    let config = GlobalSearchConfig::default();
    let (res_dedicated, _) = search_optimal_partition_plan_with_resources(
        std::slice::from_ref(&node),
        &profile,
        &dedicated_rg,
        &config,
        proposer,
    )
    .expect("Dedicated ResourceGraph search must succeed");

    let (res_cache_backed, _) = search_optimal_partition_plan_with_resources(
        std::slice::from_ref(&node),
        &profile,
        &cache_backed_rg,
        &config,
        proposer,
    )
    .expect("CacheBacked ResourceGraph search must succeed");

    // Both candidates remained legal on both backings (zero infeasible rejections).
    assert_eq!(res_dedicated.stats.infeasible_candidates_rejected, 0);
    assert_eq!(res_cache_backed.stats.infeasible_candidates_rejected, 0);

    let win_ded = res_dedicated.winning_region_alternative(0).alternative.diagnostic_label;
    let win_cb = res_cache_backed
        .winning_region_alternative(0)
        .alternative
        .diagnostic_label;
    assert_eq!(
        win_ded, "staged_smem",
        "Dedicated SRAM backing should select staged_smem"
    );
    assert_eq!(
        win_cb, "direct_cached",
        "Flipping ONLY ResourceGraph backing to CacheBacked must flip real winner to direct_cached"
    );
}

#[test]
fn exhaustive_global_search_matches_all_singleton_plans_across_topological_orders() {
    // A -> C plus independent B. The oracle covers this fixture's eight
    // singleton plans. All costs are synthetic model predictions.
    // Each operation offers a vector launch filling the device or a slower
    // memory launch using a quarter of its slots. Dispatch costs 2.5 us, and
    // a bare cut costs one write and one read at 936 GB/s.
    let times = [[10.0_f64, 11.0], [18.0, 19.0], [12.0, 15.0]];
    let wire_bytes = 936_000;
    let transfer = 2.0 * wire_bytes as f64 / 936_000.0;
    let mut costs = [0.0; 8];
    for (mask, wall) in costs.iter_mut().enumerate() {
        let mut service = [0.0, transfer];
        let mut busy = 0.0;
        let [a, b, c] = std::array::from_fn(|i| {
            let choice = (mask >> i) & 1;
            let time = times[i][choice];
            service[choice] += time - 2.5;
            busy += (time - 2.5) * [1.0, 0.25][choice];
            time
        });
        *wall = (a + transfer + c).max(b).max(busy).max(service[0]).max(service[1]);
    }
    let optimum = costs.into_iter().fold(f64::INFINITY, f64::min);
    assert_eq!(optimum, 24.0);

    let device = common::sm86_device_spec();
    for order in [[0, 1, 2], [1, 0, 2], [0, 2, 1]] {
        let wire = || f32_port("wire", Some(RegionValueId(1)), 234_000, wire_bytes);
        let nodes: Vec<_> = order
            .iter()
            .enumerate()
            .map(|(position, &op)| {
                make_node(
                    position,
                    ["a", "b", "c"][op],
                    if op == 2 { vec![wire()] } else { vec![] },
                    if op == 0 { vec![wire()] } else { vec![] },
                    0,
                    16,
                )
            })
            .collect();
        {
            let config = GlobalSearchConfig {
                max_region_nodes: 1,
                ..Default::default()
            };
            let result = search_optimal_partition_plan(&nodes, &device, &config, |ctx| {
                let [position] = ctx.node_positions else {
                    return Vec::new();
                };
                let op = order[*position];
                // 82 SMs x 48 warps / 4 warps per CTA. Both placements
                // have at least eight resident warps on every SM.
                [("wide", 82 * 12), ("narrow", 82 * 3)]
                    .into_iter()
                    .enumerate()
                    .map(|(choice, (label, grid))| {
                        let mut spec = make_spec(label, &device, grid, 0, 16, 0, 0.0, 0, 0);
                        let duration = times[op][choice] - 2.5;
                        if choice == 0 {
                            spec.compute = seismic_schedule::planner::ComputeDemand::vector_fp32(duration * 35_600_000.0);
                        } else {
                            spec.global_bytes = (duration * 936_000.0) as u64;
                        }
                        make_region_alt(ctx, label, format!("{op}_{label}"), vec![spec], vec![], 0)
                    })
                    .collect()
            })
            .unwrap();
            assert_eq!(result.winning_dag.edges.len(), 1);
            assert_eq!(
                result.winning_dag.edges[0].traffic.global,
                wire_bytes * 2
            );
            let mut mask = 0usize;
            for (position, op) in order.into_iter().enumerate() {
                let launch = &result
                    .winning_region_alternative(position)
                    .alternative
                    .physical_spec;
                if launch.grid_ctas() == 82 * 3 {
                    mask |= 1 << op;
                }
            }
            let actual = result.winning_cost.effective_wall_us;
            assert_eq!(actual, costs[mask], "order {order:?}");
            assert_eq!(actual, optimum, "order {order:?}");
        }
    }
}

// ---------------------------------------------------------------------------
// Test 12: Exhaustive mandatory group products
// ---------------------------------------------------------------------------

fn product_candidate(id: &str, cost_ns: f64, layout: OutputLayoutOrder) -> FrontierAlternative {
    let profile = common::sm86_device_spec();
    let f32_repr = registry::representation("f32").unwrap();
    let elig = CandidateEligibility::generic();
    let spec = make_spec(id, &profile, 32, 0, 32, 0, 1e6, 4096, 0);
    let alt = ExecutableAlternative {
        payload: TypedOpExecutionPayload::ContractMap(ContractMapPayload::Map {
            vectorized: true,
            elems_per_thread: 4,
            block_threads: 128,
            grid_strided: false,
        }),
        diagnostic_label: "cand",
        phases: vec![ExecutionPhaseSpec::single_launch(0, "exec")],
        selected_planes: Vec::new(),
        local_temps: Vec::new(),
        eligibility: elig.clone(),
        proof_obligations: Vec::new(),
        bind_requirements: Vec::new(),
        physical_spec: spec,
    };
    let mut cont = ContinuationSignature::global_row_major(Some(f32_repr), 16, &elig);
    cont.escaping_outputs = vec![BoundaryTensorLayout {
        port_name: "y".to_string(),
        placement: OutputPlacement::GlobalDram,
        layout,
        repr: Some(f32_repr),
        align_bytes: 16,
    }];
    FrontierAlternative::new(
        alt,
        LaunchLocalSmemLayout {
            total_smem_bytes: 0,
            allocations: Vec::new(),
        },
        Vec::new(),
        cont,
        EffectBarrierContract::from_fences(&[], false, false),
        cost_ns,
    )
}

fn combine_pair(
    first: Vec<FrontierAlternative>,
    second: Vec<FrontierAlternative>,
    edges: &[(usize, usize)],
) -> Vec<RegionAlternative> {
    let op = |stmt_id, records| {
        (
            SourceOrigin {
                entry_instance: EntryInstanceId(0),
                stmt_id: StmtId(stmt_id),
            },
            FeasibleFrontier::from_candidates(records, Vec::new()).unwrap(),
        )
    };
    let inputs = vec![op(1, first), op(2, second)];
    let combined = combine_mandatory_op_sub_dags(inputs, edges).unwrap();
    assert!(combined.cuts.is_empty());
    combined.alternatives
}

#[test]
fn partial_provider_coverage_survives_combination_and_selection() {
    let profile = common::sm86_device_spec();
    let partial = FrontierCut::Provider {
        detail: "unexplored launch widths".into(),
    };
    let row = OutputLayoutOrder::RowMajorContiguous;
    let mut first = FeasibleFrontier::from_candidates(
        vec![
            product_candidate("first", 1.0, row),
            product_candidate("second", 2.0, OutputLayoutOrder::ColMajorContiguous),
        ],
        Vec::new(),
    )
    .unwrap();
    first.cuts.push(partial.clone());
    let second =
        FeasibleFrontier::from_candidates(vec![product_candidate("third", 1.0, row)], Vec::new())
            .unwrap();
    let frontier =
        combine_mandatory_op_frontiers(vec![(StmtId(0), first), (StmtId(1), second)]).unwrap();
    let result = search_optimal_partition_plan_from_frontiers(
        &[make_node(0, "region", vec![], vec![], 0, 32)],
        &profile,
        &GlobalSearchConfig::default(),
        |_| Some(frontier.clone()),
    )
    .unwrap();
    assert_eq!(
        result.plan.unresolved,
        [SearchGap::Frontier {
            positions: vec![0],
            cut: partial
        }]
    );
}

#[test]
fn partial_plans_preserve_every_distinct_product_across_topological_orders() {
    let row = OutputLayoutOrder::RowMajorContiguous;
    let combine = |edges: &[(usize, usize)]| {
        let variants = |name: &str| {
            (1..=5)
                .map(|n| product_candidate(&format!("{name}{n}"), f64::from(n), row))
                .collect()
        };
        combine_pair(variants("a"), variants("b"), edges)
    };
    let names = |plans: Vec<RegionAlternative>| {
        plans
            .into_iter()
            .map(|plan| plan.alternative.physical_spec.id)
            .collect::<std::collections::BTreeSet<_>>()
    };
    let expected = |first, second| {
        (1..=5)
            .flat_map(|i| (1..=5).map(move |j| format!("{first}{i}+{second}{j}")))
            .collect::<std::collections::BTreeSet<_>>()
    };
    // No nominal work, span or provider order can remove a distinct payload.
    assert_eq!(names(combine(&[])), expected("a", "b"));
    assert_eq!(names(combine(&[(0, 1)])), expected("a", "b"));
    let reversed = combine(&[(1, 0)]);
    assert!(reversed.iter().all(|p| p.internal_edges.len() == 1
        && p.internal_edges[0].from == 0
        && p.internal_edges[0].to == 1));
    assert_eq!(names(reversed), expected("b", "a"));
}

#[test]
fn partial_plans_intern_identical_records_before_multiplication() {
    let row = OutputLayoutOrder::RowMajorContiguous;
    let plans = combine_pair(
        vec![product_candidate("first", 1.0, row); 100],
        vec![product_candidate("second", 2.0, row); 100],
        &[],
    );
    assert_eq!(plans.len(), 1);
    assert_eq!(plans[0].alternative.physical_spec.id, "first+second");
}

#[test]
fn partial_plans_connect_all_parallel_roots_and_leaves() {
    let group = |name: &'static str| {
        let mut record = product_candidate(name, 10.0, OutputLayoutOrder::RowMajorContiguous);
        let spec = &record.alternative.physical_spec;
        record.alternative.phases = vec![
            ExecutionPhaseSpec::launch(0, name, spec.clone()),
            ExecutionPhaseSpec::launch(1, name, spec.clone()),
            ExecutionPhaseSpec::launch(2, name, spec.clone()),
        ];
        record.resources = seismic_schedule::planning::providers::ResourceVector::from_alternative(
            &record.alternative,
        );
        // 0 -> 1 plus an independent launch 2. Routing must preserve both
        // leaves and both roots when composing two such groups.
        record
            .internal_edges
            .push(DagMaterializationEdge::ordering(0, 1));
        record.internal_global_bytes = 1024;
        record
    };
    let plans = combine_pair(vec![group("producer")], vec![group("consumer")], &[(0, 1)]);
    let plan = &plans[0];
    let mut edges: Vec<_> = plan.internal_edges.iter().map(|e| (e.from, e.to)).collect();
    edges.sort_unstable();
    assert_eq!(edges, [(0, 1), (1, 3), (1, 5), (2, 3), (2, 5), (3, 4)]);
    assert_eq!(plan.internal_global_bytes, 2048);
}

#[test]
fn partial_plans_preserve_an_unconditional_bind_path() {
    let row = OutputLayoutOrder::RowMajorContiguous;
    let restricted = |id, cost| {
        let mut candidate = product_candidate(id, cost, row);
        candidate
            .alternative
            .bind_requirements
            .push(seismic_schedule::TensorBindRequirement {
                tensor: seismic_loop_ir::TensorId(0),
                requirement: seismic_operand::BindRequirement::ContiguousLayout,
            });
        candidate
    };
    let plans = combine_pair(
        vec![
            restricted("fast", 1.0),
            restricted("second", 2.0),
            product_candidate("general", 3.0, row),
        ],
        vec![product_candidate("tail", 1.0, row)],
        &[(0, 1)],
    );
    assert_eq!(plans.len(), 3);
    assert_eq!(plans[0].alternative.physical_spec.id, "fast+tail");
    assert_eq!(plans[1].alternative.physical_spec.id, "second+tail");
    assert_eq!(plans[2].alternative.physical_spec.id, "general+tail");
    assert!(plans[2].alternative.bind_requirements.is_empty());
}

#[test]
fn partial_plans_preserve_distinct_boundary_classes() {
    // Both cheaper candidates are row-major. Coverage keeps the only
    // column-major candidate even when it ranks third locally.
    let a1 = product_candidate("a1", 10.0, OutputLayoutOrder::RowMajorContiguous);
    let a2 = product_candidate("a2", 20.0, OutputLayoutOrder::RowMajorContiguous);
    let b1 = product_candidate("b1", 50.0, OutputLayoutOrder::ColMajorContiguous);

    let survivors = combine_pair(
        vec![a1, a2, b1],
        vec![product_candidate(
            "op1",
            10.0,
            OutputLayoutOrder::RowMajorContiguous,
        )],
        &[(0, 1)],
    );
    assert_eq!(survivors.len(), 3);
    let has_col_major = survivors.iter().any(|ra| {
        ra.continuation
            .escaping_outputs
            .iter()
            .any(|o| o.layout == OutputLayoutOrder::ColMajorContiguous)
    });
    assert!(
        has_col_major,
        "the only ColMajorContiguous continuation must survive composition"
    );
}

// ---------------------------------------------------------------------------
// Test 13: BoundedSearchExhausted vs ProvenInfeasible
// ---------------------------------------------------------------------------

#[test]
fn bounded_search_exhausted_distinguished_from_proven_infeasible() {
    let profile = common::sm86_device_spec();

    // Case A: ProvenInfeasible when an op has zero feasible alternatives.
    let bad_node = make_node(
        0,
        "impossible_smem",
        vec![f32_port("x", None, 4096, 4096)],
        vec![f32_port("y", None, 4096, 4096)],
        256 * 1024, // exceeds SM86 SMEM cap
        32,
    );
    let err_infeasible = search_optimal_partition_plan(
        std::slice::from_ref(&bad_node),
        &profile,
        &GlobalSearchConfig::default(),
        |ctx| {
            vec![make_region_alt(
                ctx,
                "too_big",
                "too_big",
                vec![make_spec(
                    "too_big",
                    ctx.device,
                    32,
                    256 * 1024,
                    32,
                    0,
                    1e6,
                    4096,
                    0,
                )],
                Vec::new(),
                0,
            )]
        },
    )
    .expect_err("physically infeasible node must fail");
    assert!(err_infeasible.is_proven_infeasible());
    assert!(!err_infeasible.is_bounded_search_exhausted());
    assert!(matches!(
        err_infeasible,
        PartitionError::InfeasiblePrefix { prefix_len: 1, node_rejections, .. }
            if node_rejections.iter().any(|why| why.contains("too_big"))
    ));

    // Both producer layouts and the consumer fit in 16 registers. No
    // implementation of the necessary layout conversion was admitted.
    let mut limits = profile.limits().clone();
    limits.residency.reported_mut().unwrap().max_regs_per_thread = 16;
    let limited = DeviceSpec::try_new(
        profile.device_id().clone(),
        profile.capabilities().clone(),
        limits,
        profile.dialect_floor().clone(),
        profile.hierarchy().clone(),
    )
    .expect("valid device with a 16-register cap");
    let wire = Some(RegionValueId(1));
    let nodes = [
        make_node(
            0,
            "producer",
            vec![f32_port("x", None, 1024, 4096)],
            vec![f32_port("t", wire, 1024, 4096)],
            0,
            16,
        ),
        make_node(
            1,
            "consumer",
            vec![f32_port("t", wire, 1024, 4096)],
            vec![f32_port("y", None, 1024, 4096)],
            0,
            16,
        ),
    ];
    let search = |propose_consumer| {
        let config = GlobalSearchConfig {
            max_region_nodes: 1,
            ..GlobalSearchConfig::default()
        };
        search_optimal_partition_plan(&nodes, &limited, &config, |ctx| {
            let alternative = |id: &'static str, bytes| {
                make_region_alt(
                    ctx,
                    id,
                    id,
                    vec![make_spec(id, ctx.device, 64, 0, 16, 0, 1e6, bytes, 0)],
                    Vec::new(),
                    0,
                )
            };
            let row = BoundaryTensorLayout::global_row_major("t", None, 16);
            match ctx.node_positions {
                [0] => {
                    let mut fast = alternative("fast_column", 4096);
                    fast.continuation.escaping_outputs = vec![BoundaryTensorLayout {
                        layout: OutputLayoutOrder::ColMajorContiguous,
                        ..row.clone()
                    }];
                    let mut matched = alternative("matched_row", 16_000_000);
                    matched.continuation.escaping_outputs = vec![row];
                    vec![fast, matched]
                }
                [1] if propose_consumer => {
                    let mut consumer = alternative("consumer", 4096);
                    consumer.continuation.inputs = vec![row];
                    vec![consumer]
                }
                _ => Vec::new(),
            }
        })
    };

    assert!(matches!(
        search(false),
        Err(PartitionError::NoProviderCoverage { prefix_len: 2, unresolved, .. })
            if unresolved.iter().any(|g| matches!(g, SearchGap::NoProviderCoverage { positions, .. } if positions == &[1]))
    ));
    let recovered = search(true).expect("retain the only compatible producer");
    assert_eq!(recovered.winning_dag.nodes[0].id, "matched_row");
    assert_eq!(recovered.plan.unresolved, [
        SearchGap::RegionWidth { max_region_nodes: 1, node_count: 2 },
        SearchGap::BoundaryConversion { value_id: RegionValueId(1) },
    ]);
    assert_eq!(recovered.plan.cuts[0].reason, PartitionCutReason::NoCompleteFusedPlan);
    assert_eq!(recovered.stats.infeasible_candidates_rejected, 1);

    // CombineFrontierError also distinguishes ProvenInfeasible cleanly.
    let empty_err = combine_mandatory_op_sub_dags(Vec::new(), &[])
        .expect_err("empty mandatory ops must fail");
    assert_eq!(empty_err, CombineFrontierError::EmptyMandatoryOps);
}

// ---------------------------------------------------------------------------
// Test 14: Persistent Per-Origin Sub-DAGs (Zero Priority Erasure, Distinct SMEM
// Slot Namespaces, Preserved Parallel Fan-Out DAG Edges)
// ---------------------------------------------------------------------------

#[test]
fn combine_mandatory_op_sub_dags_preserves_all_origins_smem_namespaces_and_parallel_edges() {
    let profile = common::sm86_device_spec();
    let elig = CandidateEligibility::generic();
    let cont = ContinuationSignature::global_row_major(None, 16, &elig);
    let eff = EffectBarrierContract::from_fences(&[], false, false);

    let make_op = |id: &str,
                   payload: TypedOpExecutionPayload,
                   smem_bytes: u32,
                   alloc_name: &str|
     -> FeasibleFrontier {
        let spec = make_spec(id, &profile, 64, smem_bytes, 32, 0, 1e7, 65536, 1);
        let alt = ExecutableAlternative {
            payload,
            diagnostic_label: "op",
            phases: vec![ExecutionPhaseSpec::single_launch(0, "exec")],
            selected_planes: Vec::new(),
            local_temps: Vec::new(),
            eligibility: elig.clone(),
            proof_obligations: Vec::new(),
            bind_requirements: Vec::new(),
            physical_spec: spec,
        };
        let layout = LaunchLocalSmemLayout {
            total_smem_bytes: smem_bytes,
            allocations: vec![LocalTempAllocation {
                id: alloc_name.to_string(),
                byte_offset: 0,
                byte_len: smem_bytes,
                align_bytes: 16,
                participant: ParticipantKind::CrossLaneCollective,
            }],
        };
        FeasibleFrontier::from_candidates(
            vec![FrontierAlternative::new(
                alt,
                layout,
                Vec::new(),
                cont.clone(),
                eff.clone(),
                1_000.0,
            )],
            Vec::new(),
        )
        .unwrap()
    };

    let o0 = SourceOrigin {
        entry_instance: EntryInstanceId(1),
        stmt_id: StmtId(10),
    };
    let o1 = SourceOrigin {
        entry_instance: EntryInstanceId(1),
        stmt_id: StmtId(20),
    };
    let o2 = SourceOrigin {
        entry_instance: EntryInstanceId(1),
        stmt_id: StmtId(30),
    };

    let f16_fmt = seismic_operand::OperandFormat::from_registry_name("f16").expect("f16");
    let vec_recipe = seismic_operand::ExecutableOperandRecipe::try_new(
        f16_fmt,
        seismic_operand::OperandView::DirectNative(seismic_operand::MatrixElem::F16),
        None,
        seismic_operand::DecodePlacement::InRegister,
        None,
        None,
        vec![],
        false,
    )
    .expect("f16 vec recipe");
    let f0 = make_op(
        "contract_op",
        TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractMultiRowWarp {
            form: ContractForm::Dense2D,
            rows_per_warp: 4,
            warps_per_cta: 4,
            block_threads: 128,
            realization: Box::new(seismic_schedule::planning::providers::ContractMrwRealization {
                split: None,
                contract_map: seismic_schedule::ContractionMap {
                    output_body: None,
                    logical_m: SymExpr::Const(2),
                    logical_n: SymExpr::Const(256),
                    logical_k: SymExpr::Const(32),
                    k_start: SymExpr::Const(0),
                    k_step: SymExpr::Const(1),
                    a_tensor: seismic_loop_ir::TensorId(0),
                    a_physical_m: Some(SymExpr::Const(2)),
                    a_physical_k: Some(SymExpr::Const(32)),
                    origins: None,
                    a_is_reshaped_rank3: false,
                    b_tensor: seismic_loop_ir::TensorId(1),
                    b_physical_n: Some(SymExpr::Const(256)),
                    b_physical_n_axis: Some(0),
                    b_physical_k: Some(SymExpr::Const(32)),
                    batched_rank3: None,
                },
                a_recipe: vec_recipe.clone(),
                b_recipe: vec_recipe,
                tile_k: 32,
                mapping: seismic_schedule::ExecutionMapping::GpuSimt {
                    cta_axes: [0, 1, 2],
                    warp_axis: 0,
                    lane_axis: 0,
                },
                mrw_mapping: seismic_schedule::MultiRowWarpMapping {
                    logical_n: SymExpr::Const(256),
                    tile_n: 16,
                    rows_per_warp: 4,
                    subgroup_size: 32,
                    code_word_schedule: seismic_schedule::CodeWordSchedule::FullSubblockPreload,
                    access_mode: seismic_schedule::AccessMode::Default,
                    row_layout: seismic_schedule::WarpRowLayout::Contiguous,
                    tile_m: 1,
                    logical_m: SymExpr::Const(2),
                    segments: Vec::new(),
                }.into(),
                symbolic_grid: [SymExpr::Const(16), SymExpr::Const(2), SymExpr::Const(1)],
            }),
        }),
        4096,
        "tile_buf",
    );
    let f1 = make_op(
        "scan_op",
        TypedOpExecutionPayload::ScanWy(ScanWyPayload::TokenByToken {
            block_threads: 128,
            subgroup_width: 32,
            row_capacity: 0,
        }),
        2048,
        "tile_buf", // intentionally identical local name — must be namespaced per launch!
    );
    let f2 = make_op(
        "reduce_op",
        TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::PreparedKNorm {
            head_dim_max_cap: 128,
            block_threads: 128,
            subgroup_width: 32,
            normed_smem_offset: 0,
            normed_smem_bytes: 1024,
        }),
        1024,
        "tile_buf",
    );

    // Fan-out DAG: op0 -> op1 AND op0 -> op2 (op1 and op2 are independent — NO edge 1 -> 2!).
    let combined = combine_mandatory_op_sub_dags(
        vec![(o0, f0), (o1, f1), (o2, f2)],
        &[(0, 1), (0, 2)],
    )
    .expect("combine_mandatory_op_sub_dags must succeed").alternatives;

    assert_eq!(combined.len(), 1);
    let ra = &combined[0];

    // 1. All 3 SourceOrigins retained intact with their full ExecutableAlternatives (ZERO priority erasure!).
    assert_eq!(ra.origin_sub_dags.len(), 3);
    assert_eq!(ra.origin_sub_dags[0].origin, o0);
    assert_eq!(ra.origin_sub_dags[1].origin, o1);
    assert_eq!(ra.origin_sub_dags[2].origin, o2);
    assert!(matches!(
        ra.origin_sub_dags[0].alternative.payload,
        TypedOpExecutionPayload::ContractMap(_)
    ));
    assert!(matches!(
        ra.origin_sub_dags[1].alternative.payload,
        TypedOpExecutionPayload::ScanWy(_)
    ));
    assert!(matches!(
        ra.origin_sub_dags[2].alternative.payload,
        TypedOpExecutionPayload::ReduceAttention(_)
    ));

    // 2. All 3 launches retain distinct typed payloads and independent per-launch SMEM layouts
    //    preserving exact canonical slot names (no `l{n}::` prefix mangling).
    assert_eq!(ra.launch_units.len(), 3);
    assert!(matches!(
        ra.launch_units[0].payload,
        TypedOpExecutionPayload::ContractMap(_)
    ));
    assert!(matches!(
        ra.launch_units[1].payload,
        TypedOpExecutionPayload::ScanWy(_)
    ));
    assert!(matches!(
        ra.launch_units[2].payload,
        TypedOpExecutionPayload::ReduceAttention(_)
    ));
    assert_eq!(ra.launch_units[0].local_layout.allocations[0].id, "tile_buf");
    assert_eq!(ra.launch_units[0].local_layout.total_smem_bytes, 4096);
    assert_eq!(ra.launch_units[0].local_layout.allocations[0].byte_len, 4096);
    assert_eq!(ra.launch_units[1].local_layout.allocations[0].id, "tile_buf");
    assert_eq!(ra.launch_units[1].local_layout.total_smem_bytes, 2048);
    assert_eq!(ra.launch_units[1].local_layout.allocations[0].byte_len, 2048);
    assert_eq!(ra.launch_units[2].local_layout.allocations[0].id, "tile_buf");
    assert_eq!(ra.launch_units[2].local_layout.total_smem_bytes, 1024);
    assert_eq!(ra.launch_units[2].local_layout.allocations[0].byte_len, 1024);

    // 3. Original parallel fan-out edges preserved (0 -> 1, 0 -> 2), ZERO fabricated 1 -> 2 edge!
    let edge_pairs: Vec<(usize, usize)> = ra
        .internal_edges
        .iter()
        .map(|e| (e.from, e.to))
        .collect();
    assert!(edge_pairs.contains(&(0, 1)), "must preserve edge 0 -> 1");
    assert!(edge_pairs.contains(&(0, 2)), "must preserve edge 0 -> 2");
    assert!(
        !edge_pairs.contains(&(1, 2)),
        "must NOT serialize independent parallel branches 1 and 2!"
    );
}

#[test]
fn rejected_proposals_consume_no_arena_slots() {
    let profile = common::sm120_device_spec();
    let node = make_node(0, "single_op", vec![], vec![], 4096, 32);
    let config = GlobalSearchConfig::default();
    let result = search_optimal_partition_plan(&[node], &profile, &config, |ctx| {
        let mut alts = Vec::new();
        let illegal_smem = profile.limits().max_smem_bytes_per_cta + 1;
        for i in 0..3 {
            let id = format!("illegal_over_smem_{i}");
            let spec = make_spec(&id, &profile, 16, illegal_smem, 32, 0, 1e6, 65536, 0);
            alts.push(make_region_alt(
                ctx,
                "illegal_over_smem",
                id,
                vec![spec],
                vec![],
                0,
            ));
        }
        let legal_spec = make_spec("legal", &profile, 16, 4096, 32, 0, 1e6, 65536, 0);
        alts.push(make_region_alt(ctx, "legal", "legal", vec![legal_spec], vec![], 0));
        alts
    })
    .expect("the sole legal alternative must survive earlier physical rejections");

    assert_eq!(result.region_count, 1);
    assert_eq!(result.stats.region_proposals_evaluated, 4);
    assert_eq!(result.stats.infeasible_candidates_rejected, 3);
    assert_eq!(result.stats.complete_plans_evaluated, 1);
    assert_eq!(result.arena.len(), 1);
    let (_plan, winners) = result.into_winning_regions();
    assert_eq!(winners[0].alternative.physical_spec.id, "legal");
}

#[test]
fn ninth_feasible_proposal_can_win_in_any_order() {
    let device = common::sm86_device_spec();
    let nodes = [make_node(0, "map", vec![], vec![], 0, 16)];
    // Each grid fills the fixture's 82 SMs. With no compute, the independent
    // cost is 2.5 us for dispatch plus bytes / (936,000 bytes/us). Exactly one
    // candidate transfers 936,000 bytes. The other eight need 2..=9 times that.
    let mut transfers = [9_u64, 8, 7, 6, 5, 4, 3, 2, 1];
    for _ in 0..transfers.len() {
        let result = search_optimal_partition_plan(
            &nodes,
            &device,
            &GlobalSearchConfig::default(),
            |ctx| {
                transfers
                    .iter()
                    .map(|&units| {
                        let bytes = 936_000 * units;
                        let spec = make_spec("map", &device, 82 * 12, 0, 16, 0, 0.0, bytes, 0);
                        make_region_alt(ctx, "map", "map", vec![spec], vec![], 0)
                    })
                    .collect()
            },
        )
        .unwrap();
        assert_eq!(result.stats.region_proposals_evaluated, transfers.len());
        assert_eq!(result.stats.infeasible_candidates_rejected, 0);
        assert_eq!(result.arena.len(), transfers.len());
        assert_eq!(result.stats.complete_plans_evaluated, transfers.len());
        assert!(result.plan.unresolved.is_empty());
        assert_eq!(result.winning_cost.effective_wall_us, 3.5);
        assert_eq!(result.winning_dag.nodes[0].launch.global_bytes, 936_000);
        transfers.rotate_right(1);
    }
}

#[test]
fn selected_evidence_follows_admitted_alternatives_with_identical_labels() {
    // Non-Clone, like the admitted schedule. Neither IDs nor the proposal order
    // can be reconstructed from these intentionally repeated diagnostics.
    #[derive(Debug, PartialEq)]
    struct Evidence(usize, u32);
    let device = common::sm86_device_spec();
    let resources = common::sm86_resource_graph(MemoryBackingKind::Dedicated);
    let nodes = [
        make_node(0, "map", vec![], vec![], 0, 32),
        make_node(1, "map", vec![], vec![], 0, 32),
    ];
    let config = GlobalSearchConfig {
        max_region_nodes: 1,
        ..Default::default()
    };
    let (search, evidence) = search_optimal_partition_plan_with_resources(
        &nodes,
        &device,
        &resources,
        &config,
        |ctx| {
            let node = ctx.node_positions[0];
            let candidate = |width, smem, bytes| {
                let spec = make_spec("map", &device, 256, smem, 32, 0, 1e6, bytes, 0);
                let mut alt = make_region_alt(ctx, "map", "map", vec![spec], vec![], 0);
                alt.alternative.payload = TypedOpExecutionPayload::ContractMap(ContractMapPayload::Map {
                    vectorized: width > 1,
                    elems_per_thread: width,
                    block_threads: 128,
                    grid_strided: false,
                });
                (alt, Evidence(node, width))
            };
            let rejected = candidate(8, device.limits().max_smem_bytes_per_cta + 1, 1024);
            let medium = candidate(4, 0, 1 << 24);
            let costly = candidate(1, 0, 1 << 28);
            let cheap = candidate(2, 0, 4096);
            let proposals = if node == 0 {
                vec![rejected, medium, costly, cheap]
            } else {
                vec![costly, rejected, cheap, medium]
            };
            Ok(RegionProposals::from(proposals))
        },
    ).unwrap();
    assert_eq!(search.stats.infeasible_candidates_rejected, 2);
    assert_eq!(search.stats.region_proposals_evaluated, 8);
    assert_eq!(search.arena.len(), 6);
    assert_eq!(evidence, [Evidence(0, 2), Evidence(1, 2)]);
    for (region, Evidence(node, width)) in evidence.into_iter().enumerate() {
        let winner = search.winning_region_alternative(region);
        assert_eq!(search.plan.regions[region].node_indices, [node]);
        assert!(matches!(
            &winner.alternative.payload,
            TypedOpExecutionPayload::ContractMap(ContractMapPayload::Map { elems_per_thread, .. })
                if *elems_per_thread == width
        ));
    }
}
