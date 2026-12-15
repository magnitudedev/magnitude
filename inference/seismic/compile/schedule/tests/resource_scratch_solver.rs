mod common;

use seismic_loop_ir::{
    Block, ControlScopeId, LoopProgram, PrecisionContract, RegionValue, SymExpr, ValId, WorkDomainId,
};
use seismic_schedule::planner::{
    evaluate_dag_plan_critical_path, evaluate_physical_candidates,
    select_best_dag_plan, CandidateEligibility, CandidateRejectReason, DagLaunchNode,
    DagMaterializationEdge, DagPlanCandidate, PhysicalCandidateSpec,
};
use seismic_schedule::scratch::{
    compute_logical_strides, solve_launch_local_layout, DerivedFenceScope, LocalTempRequest,
    ParticipantKind, ValueReplicationScope,
};
use seismic_schedule::planning::region_compose::ProofObligation;
use seismic_schedule::verify::{
    verify_sealed_kernel_bijection, EmittedKernelFacts, EmittedSmemAlloc, EmittedSyncEvent,
};
use seismic_schedule::{
    DispatchGrid, PlanBuilder, PlanOptimality, ResourceBudget, ScheduledGraph,
    StepNode,
};

fn make_temp(
    id: &str,
    scope: ValueReplicationScope,
    elem_bytes: u32,
    extents: Vec<SymExpr>,
    align_bytes: u32,
    live_interval: (u32, u32),
    participant: ParticipantKind,
    phase_deps: Vec<u32>,
) -> LocalTempRequest {
    LocalTempRequest {
        id: id.to_string(),
        owner_origin: "test_provider".to_string(),
        scope,
        elem_bytes,
        extents,
        align_bytes,
        live_interval,
        participant,
        phase_deps,
    }
}

#[test]
fn fa2_non_overlapping_interval_reuse_inserts_fence_while_overlapping_forbids_aliasing() {
    let requests = vec![
        make_temp(
            "Q",
            ValueReplicationScope::Cta,
            2,
            vec![SymExpr::Const(32), SymExpr::Const(64)],
            16,
            (0, 5),
            ParticipantKind::CrossLaneCollective,
            vec![],
        ),
        make_temp(
            "S",
            ValueReplicationScope::Cta,
            4,
            vec![SymExpr::Const(32), SymExpr::Const(32)],
            16,
            (1, 2),
            ParticipantKind::CrossLaneCollective,
            vec![0],
        ),
        make_temp(
            "PV",
            ValueReplicationScope::Cta,
            4,
            vec![SymExpr::Const(32), SymExpr::Const(32)],
            16,
            (3, 4),
            ParticipantKind::CrossLaneCollective,
            vec![],
        ),
        make_temp(
            "P_touch",
            ValueReplicationScope::Cta,
            4,
            vec![SymExpr::Const(32), SymExpr::Const(32)],
            16,
            (4, 5),
            ParticipantKind::CrossLaneCollective,
            vec![],
        ),
    ];

    let solved =
        solve_launch_local_layout(&requests, 16 * 1024, &|_| None).expect("FA2 layout must fit");
    let layout = &solved.layout;
    let fences = &solved.derived_fences;

    let by_id = |name: &str| {
        layout
            .allocations
            .iter()
            .find(|a| a.id == name)
            .expect("allocation exists")
    };

    let q = by_id("Q");
    let s = by_id("S");
    let pv = by_id("PV");
    let p_touch = by_id("P_touch");

    assert_eq!(q.byte_offset, 0);
    assert_eq!(s.byte_offset, 4096);
    assert_eq!(
        pv.byte_offset, s.byte_offset,
        "PV (live 3..4) must reuse S (live 1..2) slot"
    );
    assert_ne!(
        p_touch.byte_offset, pv.byte_offset,
        "P_touch (live 4..5) touches PV (live 3..4) at phase 4 and MUST NOT alias PV"
    );
    assert_eq!(layout.total_smem_bytes, 12 * 1024);

    let reuse_fence = fences
        .iter()
        .find(|f| f.after_phase == 2 && f.before_phase == 3)
        .expect("reuse of S by PV must emit DerivedFence(2 -> 3)");
    assert_eq!(reuse_fence.scope, DerivedFenceScope::Threadgroup);
    assert!(reuse_fence.reason.contains("smem slot reuse"));
}

#[test]
fn loop_backedge_prevents_slot_reuse_and_cross_subgroup_reader_requires_threadgroup_fence() {
    // 1. Backedge-carrying temp A (live 0..1, backedge dep 4) must NOT alias with B (live 2..3)
    //    or C (live 5..6) because A participates in a loop backedge.
    let backedge_reqs = vec![
        make_temp(
            "carry_a",
            ValueReplicationScope::Cta,
            4,
            vec![SymExpr::Const(256)],
            16,
            (0, 1),
            ParticipantKind::CrossLaneCollective,
            vec![4],
        ),
        make_temp(
            "mid_b",
            ValueReplicationScope::Cta,
            4,
            vec![SymExpr::Const(256)],
            16,
            (2, 3),
            ParticipantKind::CrossLaneCollective,
            vec![],
        ),
    ];
    let solved_be =
        solve_launch_local_layout(&backedge_reqs, 4096, &|_| None).expect("backedge layout fits");
    let a = solved_be.layout.allocations.iter().find(|x| x.id == "carry_a").unwrap();
    let b = solved_be.layout.allocations.iter().find(|x| x.id == "mid_b").unwrap();
    assert_ne!(a.byte_offset, b.byte_offset);
    assert!(solved_be
        .derived_fences
        .iter()
        .any(|f| f.after_phase == 4 && f.before_phase == 0 && f.scope == DerivedFenceScope::Threadgroup));

    // 2. Producer is Lane-scoped (Subgroup), consumer is Cta-scoped (cross-subgroup reader!):
    //    derived fence MUST widen to Threadgroup, NOT Subgroup!
    //    And vice versa: Cta-scoped producer with Lane-scoped consumer MUST also widen to Threadgroup!
    let cross_sg_reqs = vec![
        make_temp(
            "lane_prod",
            ValueReplicationScope::Lane,
            4,
            vec![SymExpr::Const(32)],
            16,
            (0, 0),
            ParticipantKind::CrossLaneCollective,
            vec![],
        ),
        make_temp(
            "cta_reader",
            ValueReplicationScope::Cta,
            4,
            vec![SymExpr::Const(32)],
            16,
            (1, 1),
            ParticipantKind::CrossLaneCollective,
            vec![0],
        ),
        make_temp(
            "lane_after_cta",
            ValueReplicationScope::Lane,
            4,
            vec![SymExpr::Const(32)],
            16,
            (2, 2),
            ParticipantKind::CrossLaneCollective,
            vec![1],
        ),
    ];
    let solved_csg = solve_launch_local_layout(&cross_sg_reqs, 4096, &|_| None)
        .expect("cross-subgroup layout fits");
    let f01 = solved_csg
        .derived_fences
        .iter()
        .find(|f| f.after_phase == 0 && f.before_phase == 1)
        .expect("fence 0 -> 1 must exist");
    assert_eq!(
        f01.scope,
        DerivedFenceScope::Threadgroup,
        "cross-subgroup reader must require Threadgroup fence"
    );
    let f12 = solved_csg
        .derived_fences
        .iter()
        .find(|f| f.after_phase == 1 && f.before_phase == 2)
        .expect("fence 1 -> 2 must exist");
    assert_eq!(
        f12.scope,
        DerivedFenceScope::Threadgroup,
        "CTA-scoped producer read by lane consumer must require Threadgroup fence"
    );
}

#[test]
fn participant_kinds_enforce_lane_ssa_collective_and_reject_cross_cta_global() {
    let requests = vec![
        make_temp(
            "acc_reg",
            ValueReplicationScope::Lane,
            4,
            vec![SymExpr::Const(64)],
            4,
            (0, 4),
            ParticipantKind::LaneSsa,
            vec![],
        ),
        make_temp(
            "warp_ml",
            ValueReplicationScope::Lane,
            4,
            vec![SymExpr::Const(32)],
            16,
            (1, 2),
            ParticipantKind::CrossLaneCollective,
            vec![0],
        ),
        make_temp(
            "normed",
            ValueReplicationScope::Cta,
            4,
            vec![SymExpr::Const(128)],
            16,
            (2, 3),
            ParticipantKind::CrossLaneCollective,
            vec![1],
        ),
    ];

    let solved =
        solve_launch_local_layout(&requests, 4096, &|_| None).expect("mixed layout must succeed");
    let reg = solved.layout.allocations.iter().find(|a| a.id == "acc_reg").unwrap();
    assert_eq!(reg.byte_len, 0);
    assert_eq!(reg.participant, ParticipantKind::LaneSsa);

    assert!(solved
        .derived_fences
        .iter()
        .any(|f| f.after_phase == 0 && f.before_phase == 1 && f.scope == DerivedFenceScope::Subgroup));
    assert!(solved
        .derived_fences
        .iter()
        .any(|f| f.after_phase == 1 && f.before_phase == 2 && f.scope == DerivedFenceScope::Threadgroup));

    let reg_only =
        solve_launch_local_layout(&requests[0..1], 0, &|_| None).expect("LaneSsa needs 0 SMEM");
    assert_eq!(reg_only.layout.total_smem_bytes, 0);
    assert!(reg_only.derived_fences.is_empty());

    let cross_cta = vec![make_temp(
        "split_partials_global",
        ValueReplicationScope::Invocation,
        4,
        vec![SymExpr::Const(1024)],
        16,
        (0, 1),
        ParticipantKind::CrossCtaGlobal,
        vec![],
    )];
    let err = solve_launch_local_layout(&cross_cta, 65_536, &|_| None)
        .expect_err("CrossCtaGlobal must be rejected from CTA-local SMEM");
    assert!(err.contains("CrossCtaGlobal"));
}

#[test]
fn interval_arithmetic_bounds_sub_and_div_soundly_and_emits_proof_obligations() {
    // Astra audit witness:
    // For D in [1, 8]:
    //   - `64 - D` must have upper bound 63 (NOT 64 - 8 = 56!)
    //   - `64 / D` must have upper bound 64 (NOT 64 / 8 = 8!)
    // For D in [0, 8]:
    //   - `64 / D` MUST BE REJECTED because divisor lower bound is 0!
    let sym_d = SymExpr::Param(ValId(42));
    let sub_expr = SymExpr::Sub(Box::new(SymExpr::Const(64)), Box::new(sym_d.clone()));
    let div_expr = SymExpr::FloorDiv(Box::new(SymExpr::Const(64)), Box::new(sym_d.clone()));

    let sub_req = make_temp(
        "sub_tile",
        ValueReplicationScope::Cta,
        4,
        vec![sub_expr.clone()],
        16,
        (0, 0),
        ParticipantKind::CrossLaneCollective,
        vec![],
    );
    let div_req = make_temp(
        "div_tile",
        ValueReplicationScope::Cta,
        4,
        vec![div_expr.clone()],
        16,
        (0, 0),
        ParticipantKind::CrossLaneCollective,
        vec![],
    );

    // 64 - D with D in [1, 8] => hi = 63 => 63 * 4 = 252 B (aligned to 16 = 256 B)
    let sub_solved = solve_launch_local_layout(&[sub_req.clone()], 4096, &|e| {
        (*e == sym_d).then_some((1, 8))
    })
    .expect("64 - D with D in [1, 8] must succeed");
    assert_eq!(sub_solved.layout.allocations[0].byte_len, 63 * 4);
    assert_eq!(sub_solved.layout.total_smem_bytes, 256);
    assert!(
        sub_solved.proof_obligations.iter().any(|ob| matches!(
            ob,
            ProofObligation::ExtentAtMost { expr, max_cap, .. } if *expr == sym_d && *max_cap == 8
        )),
        "must emit ProofObligation::ExtentAtMost for dynamic bound D"
    );

    // 64 / D with D in [1, 8] => hi = 64 => 64 * 4 = 256 B
    let div_solved = solve_launch_local_layout(&[div_req.clone()], 4096, &|e| {
        (*e == sym_d).then_some((1, 8))
    })
    .expect("64 / D with D in [1, 8] must succeed");
    assert_eq!(div_solved.layout.allocations[0].byte_len, 64 * 4);
    assert_eq!(div_solved.layout.total_smem_bytes, 256);

    // 64 / D with D in [0, 8] => MUST REJECT (divisor lower bound == 0)!
    let div_zero_err = solve_launch_local_layout(&[div_req], 4096, &|e| {
        (*e == sym_d).then_some((0, 8))
    })
    .expect_err("64 / D with D in [0, 8] must be rejected");
    assert!(div_zero_err.contains("divisor lower bound is 0"));

    // Logical strides remain symbolic even when backing capacity is sized via known_intervals.
    let sym_w = SymExpr::Param(ValId(7));
    let logical_extents = vec![SymExpr::Const(4), sym_w.clone()];
    assert_eq!(
        compute_logical_strides(&logical_extents),
        vec![sym_w.clone(), SymExpr::Const(1)]
    );

    // Overflow & SMEM cap rejection.
    let overflow_req = make_temp(
        "overflow_tile",
        ValueReplicationScope::Cta,
        4,
        vec![SymExpr::Const(1 << 20), SymExpr::Const(1 << 20)],
        16,
        (0, 1),
        ParticipantKind::CrossLaneCollective,
        vec![],
    );
    assert!(solve_launch_local_layout(&[overflow_req], u32::MAX, &|_| None).is_err());
    assert!(solve_launch_local_layout(&[sub_req], 128, &|e| (*e == sym_d).then_some((1, 8))).is_err());
}

#[test]
fn joint_critical_path_ranking_across_apple8_rdna3_sm86_sm120_and_cpu() {
    let apple8 = common::apple8_device_spec();
    let rdna3 = common::rdna3_device_spec();
    let sm86 = common::sm86_device_spec();
    let sm120 = common::sm120_device_spec();

    let cands = vec![
        PhysicalCandidateSpec {
            id: "fused_heavy".to_string(),
            block_threads: 128,
            subgroup_width: 32,
            estimated_grid: [256, 1, 1],
            smem_bytes: 16 * 1024,
            regs_per_thread: 80,
            union_tax_extra_regs: 64,
            compute: seismic_schedule::planner::ComputeDemand::unpriced_residual(1e9),
            link_us: 0.0,
            global_bytes: 16 * 1024 * 1024,
            l2_bytes: 0,
            repeated_read_bytes: 0,
            instruction_demand: Default::default(),
            workgroup_traffic: None,
            dynamic_barriers_per_cta: seismic_schedule::planner::EventDemand::Exact(4),
            launch_count: 1,
        },
        PhysicalCandidateSpec {
            id: "unfused_clean".to_string(),
            block_threads: 128,
            subgroup_width: 32,
            estimated_grid: [256, 1, 1],
            smem_bytes: 16 * 1024,
            regs_per_thread: 64,
            union_tax_extra_regs: 16,
            compute: seismic_schedule::planner::ComputeDemand::unpriced_residual(1e9),
            link_us: 0.0,
            global_bytes: 24 * 1024 * 1024,
            l2_bytes: 0,
            repeated_read_bytes: 0,
            instruction_demand: Default::default(),
            workgroup_traffic: None,
            dynamic_barriers_per_cta: seismic_schedule::planner::EventDemand::Exact(4),
            launch_count: 2,
        },
        PhysicalCandidateSpec {
            id: "smem_overflow".to_string(),
            block_threads: 256,
            subgroup_width: 32,
            estimated_grid: [256, 1, 1],
            smem_bytes: 48 * 1024,
            regs_per_thread: 48,
            union_tax_extra_regs: 0,
            compute: seismic_schedule::planner::ComputeDemand::unpriced_residual(1e9),
            link_us: 0.0,
            global_bytes: 12 * 1024 * 1024,
            l2_bytes: 0,
            repeated_read_bytes: 0,
            instruction_demand: Default::default(),
            workgroup_traffic: None,
            dynamic_barriers_per_cta: seismic_schedule::planner::EventDemand::Exact(2),
            launch_count: 1,
        },
    ];

    let apple8_sel =
        evaluate_physical_candidates(&cands, &apple8).expect("Apple8 must pick unfused_clean");
    assert_eq!(apple8_sel.winner.id, "unfused_clean");
    assert!(apple8_sel.rejected.iter().any(|r| {
        r.id == "fused_heavy"
            && matches!(r.reason, CandidateRejectReason::RegsExceedThreadLimit { .. })
    }));
    assert!(apple8_sel.rejected.iter().any(|r| {
        r.id == "smem_overflow" && matches!(r.reason, CandidateRejectReason::SmemExceedsCap { .. })
    }));

    let sm86_sel =
        evaluate_physical_candidates(&cands, &sm86).expect("sm_86 must pick smem_overflow");
    assert_eq!(sm86_sel.winner.id, "smem_overflow");

    // Lower occupancy with 0.5x DRAM traffic beats higher occupancy (never optimize occupancy alone).
    let occ_trap = vec![
        PhysicalCandidateSpec {
            id: "high_occ_high_traffic".to_string(),
            block_threads: 128,
            subgroup_width: 32,
            estimated_grid: [1024, 1, 1],
            smem_bytes: 16 * 1024,
            regs_per_thread: 48,
            union_tax_extra_regs: 0,
            compute: seismic_schedule::planner::ComputeDemand::unpriced_residual(5e9),
            link_us: 0.0,
            global_bytes: 64 * 1024 * 1024,
            l2_bytes: 0,
            repeated_read_bytes: 0,
            instruction_demand: Default::default(),
            workgroup_traffic: None,
            dynamic_barriers_per_cta: seismic_schedule::planner::EventDemand::Exact(8),
            launch_count: 1,
        },
        PhysicalCandidateSpec {
            id: "packed_low_traffic".to_string(),
            block_threads: 128,
            subgroup_width: 32,
            estimated_grid: [1024, 1, 1],
            smem_bytes: 48 * 1024,
            regs_per_thread: 96,
            union_tax_extra_regs: 0,
            compute: seismic_schedule::planner::ComputeDemand::unpriced_residual(5e9),
            link_us: 0.0,
            global_bytes: 32 * 1024 * 1024,
            l2_bytes: 0,
            repeated_read_bytes: 0,
            instruction_demand: Default::default(),
            workgroup_traffic: None,
            dynamic_barriers_per_cta: seismic_schedule::planner::EventDemand::Exact(8),
            launch_count: 1,
        },
    ];
    let sm120_sel =
        evaluate_physical_candidates(&occ_trap, &sm120).expect("sm_120 must pick lower traffic");
    assert_eq!(sm120_sel.winner.id, "packed_low_traffic");

    // Vulkan RDNA3 Wave64 accepted, subgroup width 16 rejected.
    let rdna3_cands = vec![
        PhysicalCandidateSpec {
            id: "bad_sg16".to_string(),
            block_threads: 128,
            subgroup_width: 16,
            estimated_grid: [512, 1, 1],
            smem_bytes: 16 * 1024,
            regs_per_thread: 64,
            union_tax_extra_regs: 0,
            compute: seismic_schedule::planner::ComputeDemand::unpriced_residual(2e9),
            link_us: 0.0,
            global_bytes: 16 * 1024 * 1024,
            l2_bytes: 0,
            repeated_read_bytes: 0,
            instruction_demand: Default::default(),
            workgroup_traffic: None,
            dynamic_barriers_per_cta: seismic_schedule::planner::EventDemand::Exact(4),
            launch_count: 1,
        },
        PhysicalCandidateSpec {
            id: "wave64_coopmat".to_string(),
            block_threads: 256,
            subgroup_width: 64,
            estimated_grid: [512, 1, 1],
            smem_bytes: 32 * 1024,
            regs_per_thread: 64,
            union_tax_extra_regs: 0,
            compute: seismic_schedule::planner::ComputeDemand::unpriced_residual(2e9),
            link_us: 0.0,
            global_bytes: 16 * 1024 * 1024,
            l2_bytes: 0,
            repeated_read_bytes: 0,
            instruction_demand: Default::default(),
            workgroup_traffic: None,
            dynamic_barriers_per_cta: seismic_schedule::planner::EventDemand::Exact(4),
            launch_count: 1,
        },
    ];
    let rdna3_sel =
        evaluate_physical_candidates(&rdna3_cands, &rdna3).expect("RDNA3 must accept Wave64");
    assert_eq!(rdna3_sel.winner.id, "wave64_coopmat");
    assert!(rdna3_sel.rejected.iter().any(|r| {
        r.id == "bad_sg16" && matches!(r.reason, CandidateRejectReason::InvalidSubgroupWidth { .. })
    }));
}

#[test]
fn dag_critical_path_evaluator_prefers_parallel_over_equal_work_serial_plan() {
    let sm86 = common::sm86_device_spec();
    // Each node uses half the GPU (41 CTAs at 1 CTA/SM on 82-SM RTX 3090), identical work.
    let make_node = |id: &str| DagLaunchNode {
        residency: None,
        id: id.to_string(),
        launch: PhysicalCandidateSpec {
            id: id.to_string(),
            block_threads: 128,
            subgroup_width: 32,
            estimated_grid: [41, 1, 1],
            smem_bytes: 64 * 1024,
            regs_per_thread: 64,
            union_tax_extra_regs: 0,
            compute: seismic_schedule::planner::ComputeDemand::unpriced_residual(1e10),
            link_us: 0.0,
            global_bytes: 64 * 1024 * 1024,
            l2_bytes: 0,
            repeated_read_bytes: 0,
            instruction_demand: Default::default(),
            workgroup_traffic: None,
            dynamic_barriers_per_cta: seismic_schedule::planner::EventDemand::Exact(4),
            launch_count: 1,
        },
    };

    let parallel_plan = DagPlanCandidate {
        exchanges: Vec::new(),
        id: "parallel_branches".to_string(),
        nodes: vec![make_node("branch_a"), make_node("branch_b")],
        edges: vec![],
    };
    let serial_plan = DagPlanCandidate {
        exchanges: Vec::new(),
        id: "serial_chain".to_string(),
        nodes: vec![make_node("stage_a"), make_node("stage_b")],
        edges: vec![DagMaterializationEdge::ordering(0, 1)],
    };

    let par_cost = evaluate_dag_plan_critical_path(&parallel_plan, &sm86).unwrap();
    let ser_cost = evaluate_dag_plan_critical_path(&serial_plan, &sm86).unwrap();
    assert!(
        (par_cost.total_work_us - ser_cost.total_work_us).abs() < 1e-6,
        "both plans must have equal total work"
    );
    assert!(
        par_cost.effective_wall_us < ser_cost.effective_wall_us,
        "parallel DAG ({:.2} us) must strictly beat serial DAG ({:.2} us)",
        par_cost.effective_wall_us,
        ser_cost.effective_wall_us
    );

    let (win_idx, win_cost, rejected) =
        select_best_dag_plan(&[serial_plan, parallel_plan], &sm86).unwrap();
    assert_eq!(win_idx, 1);
    assert_eq!(win_cost.plan_id, "parallel_branches");
    assert_eq!(rejected.len(), 1);
    assert_eq!(rejected[0].0, "serial_chain");
}

fn shape_spec(id: &str, bytes: u64) -> PhysicalCandidateSpec {
    PhysicalCandidateSpec {
        id: id.to_string(),
        block_threads: 128,
        subgroup_width: 32,
        estimated_grid: [128, 1, 1],
        smem_bytes: 8 * 1024,
        regs_per_thread: 64,
        union_tax_extra_regs: 0,
        compute: seismic_schedule::planner::ComputeDemand::unpriced_residual(1.0),
        link_us: 0.0,
        global_bytes: bytes,
        l2_bytes: 0,
        repeated_read_bytes: 0,
        instruction_demand: Default::default(),
        workgroup_traffic: None,
        dynamic_barriers_per_cta: seismic_schedule::planner::EventDemand::Exact(2),
        launch_count: 1,
    }
}

#[test]
fn shape_class_prices_the_requested_extent_including_interior_crossings() {
    let device = common::sm86_device_spec();
    // Separate and tiled implementations win at disjoint sets of extents.
    // Both endpoints of [4,8] prefer the tile, 5 prefers separate work.
    // The third implementation wins only on multiples of eight in [9,31].
    let guarded = CandidateEligibility {
        min_extent: 9,
        max_extent: Some(31),
        divisibility: 8,
    };
    for m in 1..=40u64 {
        let mib = 1 << 20;
        let mut candidates = vec![
            shape_spec("separate", (m + 4) * mib),
            shape_spec("tiled", (2 + 4 * m.div_ceil(4)) * mib),
        ];
        if guarded.admits(m) {
            candidates.push(shape_spec("aligned", mib));
        }
        let result = evaluate_physical_candidates(&candidates, &device).unwrap();
        // Ties go to the first otherwise identical candidate.
        let expected = match m {
            16 | 24 => "aligned",
            _ if m % 4 == 1 || m % 4 == 2 => "separate",
            _ => "tiled",
        };
        assert_eq!(result.winner.id, expected, "m={m}");
    }
}

#[test]
fn shape_class_eligibility_guards_cap_and_divisibility_and_zero_extent() {
    use seismic_schedule::planning::providers::Extent;

    for divisibility in 1..=8 {
        let guard = CandidateEligibility {
            min_extent: 3,
            max_extent: Some(17),
            divisibility,
        };
        for lo in 1..=20 {
            for hi in lo..=20 {
                let expected = (lo..=hi).any(|n| (3..=17).contains(&n) && n % divisibility == 0);
                let range = Extent::interval(lo, Some(hi));
                assert_eq!(range.overlaps_eligibility(&guard), expected, "{range:?} {guard:?}");
            }
        }
    }
    let mut guard = CandidateEligibility::generic();
    assert!(!guard.admits(0));
    assert!(guard.admits(u64::MAX));
    guard.divisibility = 8;
    assert!(!guard.intersects(u64::MAX - 6, None));
    assert!(guard.intersects(u64::MAX - 7, None));
    guard.divisibility = 0;
    assert!(!guard.intersects(1, None));
}

#[test]
fn verify_sealed_kernel_bijection_enforces_exact_allocs_and_uniform_fence_discharge() {
    let reqs = vec![
        make_temp(
            "S",
            ValueReplicationScope::Cta,
            4,
            vec![SymExpr::Const(512)],
            16,
            (0, 1),
            ParticipantKind::CrossLaneCollective,
            vec![],
        ),
        make_temp(
            "PV",
            ValueReplicationScope::Cta,
            4,
            vec![SymExpr::Const(512)],
            16,
            (2, 3),
            ParticipantKind::CrossLaneCollective,
            vec![],
        ),
    ];
    let solved = solve_launch_local_layout(&reqs, 4096, &|_| None).expect("solve must succeed");
    assert_eq!(solved.layout.total_smem_bytes, 2048);
    assert_eq!(solved.derived_fences.len(), 1);

    let empty_prog = LoopProgram {
        source_hash: 1,
        params: vec![],
        tensors: vec![],
        work_domains: vec![],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![],
            yields: vec![],
            local_scratches: vec![],
        },
        result: RegionValue::Tuple(vec![]),
        use_edges: vec![],
        precision: PrecisionContract::default_fidelity_margin(),
    };
    let target = common::sm86_device_spec();
    let mut builder = PlanBuilder::new(&empty_prog, target.clone());
    builder
        .push_kernel(
            ScheduledGraph { nodes: vec![] },
            DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
            [128, 1, 1],
            ResourceBudget {
                regs_per_thread: 64,
                smem_bytes: 2048,
                min_ctas_per_sm: 1,
                required_subgroup_size: Some(32),
            },
        )
        .expect("push_kernel must succeed");
    let artifact = builder
        .finish(PlanOptimality::AnalyticalHeuristic { stages: 1 })
        .expect("PlanBuilder::finish must succeed");
    let kernel = match &artifact.step_graph().nodes()[0] {
        StepNode::Kernel(k) => k.clone(),
        other => panic!("expected StepNode::Kernel, got {other:?}"),
    };

    let valid_facts = EmittedKernelFacts {
        total_emitted_smem_bytes: 2048,
        emitted_allocs: vec![
            EmittedSmemAlloc {
                id: "S".to_string(),
                byte_offset: 0,
                byte_len: 2048,
            },
            EmittedSmemAlloc {
                id: "PV".to_string(),
                byte_offset: 0,
                byte_len: 2048,
            },
        ],
        emitted_syncs: vec![EmittedSyncEvent {
            phase: 1,
            scope: DerivedFenceScope::Threadgroup,
            uniform: true,
        }],
    };

    // Without resolved_alternative -> fail closed.
    assert!(verify_sealed_kernel_bijection(&kernel, &valid_facts).is_err());

    // Build a resolved ScheduledKernel strictly through PlanBuilder::push_resolved_kernel
    // (which delegates to the sole module-private ScheduledKernel::from_resolved_alternative).
    let mut resolved_builder = PlanBuilder::new(&empty_prog, target);
    let alt = seismic_schedule::planning::providers::ExecutableAlternative {
        payload: seismic_schedule::planning::providers::TypedOpExecutionPayload::ReduceAttention(
            seismic_schedule::planning::providers::ReduceAttentionPayload::PreparedKNorm {
                head_dim_max_cap: 512,
                block_threads: 128,
                subgroup_width: 32,
                normed_smem_offset: 0,
                normed_smem_bytes: 2048,
            },
        ),
        diagnostic_label: "scratch_bijection",
        phases: vec![seismic_schedule::planning::providers::ExecutionPhaseSpec::single_launch(
            0,
            "scratch_bijection",
        )],
        selected_planes: Vec::new(),
        local_temps: reqs,
        eligibility: CandidateEligibility::generic(),
        proof_obligations: solved.proof_obligations,
        bind_requirements: Vec::new(),
        physical_spec: PhysicalCandidateSpec {
            id: "scratch_bijection".to_string(),
            block_threads: 128,
            subgroup_width: 32,
            estimated_grid: [1, 1, 1],
            smem_bytes: solved.layout.total_smem_bytes,
            regs_per_thread: 64,
            union_tax_extra_regs: 0,
            compute: seismic_schedule::planner::ComputeDemand::vector_fp32(1.0),
            link_us: 0.0,
            global_bytes: 2048,
            l2_bytes: 0,
            repeated_read_bytes: 0,
            instruction_demand: Default::default(),
            workgroup_traffic: None,
            dynamic_barriers_per_cta: seismic_schedule::planner::EventDemand::Exact(solved.derived_fences.len() as u64),
            launch_count: 1,
        },
    };
    resolved_builder
        .push_resolved_kernel(
            alt,
            solved.layout,
            solved.derived_fences,
            ScheduledGraph { nodes: vec![] },
            DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
            [128, 1, 1],
            ResourceBudget {
                regs_per_thread: 64,
                smem_bytes: 2048,
                min_ctas_per_sm: 1,
                required_subgroup_size: Some(32),
            },
        )
        .expect("push_resolved_kernel must succeed");
    let resolved_artifact = resolved_builder
        .finish(PlanOptimality::AnalyticalHeuristic { stages: 1 })
        .expect("resolved PlanBuilder::finish must succeed");
    let kernel = match &resolved_artifact.step_graph().nodes()[0] {
        StepNode::Kernel(k) => k.clone(),
        other => panic!("expected StepNode::Kernel, got {other:?}"),
    };

    // Exact bijection + uniform Threadgroup barrier in [1, 2] -> OK.
    verify_sealed_kernel_bijection(&kernel, &valid_facts).expect("exact bijection must pass");

    // 1. Emitted SMEM == 0 when planned is 2048 -> REJECTED!
    let mut zero_smem = valid_facts.clone();
    zero_smem.total_emitted_smem_bytes = 0;
    assert!(verify_sealed_kernel_bijection(&kernel, &zero_smem).is_err());

    // 2. Wrong offset for PV -> REJECTED!
    let mut wrong_offset = valid_facts.clone();
    wrong_offset.emitted_allocs[1].byte_offset = 1024;
    let off_err = verify_sealed_kernel_bijection(&kernel, &wrong_offset)
        .expect_err("wrong offset must fail bijection");
    assert!(off_err.contains("bijection mismatch"));

    // 3. Insufficient barrier scope (Subgroup instead of Threadgroup) -> REJECTED!
    let mut weak_scope = valid_facts.clone();
    weak_scope.emitted_syncs[0].scope = DerivedFenceScope::Subgroup;
    let scope_err = verify_sealed_kernel_bijection(&kernel, &weak_scope)
        .expect_err("Subgroup barrier must NOT discharge Threadgroup fence");
    assert!(scope_err.contains("missing uniform Threadgroup barrier"));

    // 4. Non-uniform (divergent) barrier -> REJECTED!
    let mut divergent_bar = valid_facts.clone();
    divergent_bar.emitted_syncs[0].uniform = false;
    assert!(verify_sealed_kernel_bijection(&kernel, &divergent_bar).is_err());
}

#[test]
fn extent_probes_preserve_zero_divisibility_and_unknown_cost() {
    use seismic_schedule::planning::{providers::Extent, region_compose::ValEquiv};
    let mut facts = ValEquiv::default();
    let id = ValId(1);
    facts.record_bounds(id, Some(0), Some(23));
    facts.record_divisibility(id, 8);
    let axis = Extent::from_sym_expr(&SymExpr::Param(id), &facts);
    assert_eq!(axis.upper(), Some(16));
    assert_eq!(axis.probe(None).point(), 8);
    assert_eq!(axis.probe(None).priced(), None);
    assert_eq!(axis.probe(Some(3)).priced(), None);
    assert_eq!(axis.probe(Some(24)).priced(), None);
    assert_eq!(axis.probe(Some(16)).priced(), Some(16));
    assert_eq!(axis.probe(Some(0)).priced(), Some(0));
    let mut guard = CandidateEligibility::generic();
    guard.divisibility = 6;
    assert!(!axis.overlaps_eligibility(&guard));
    facts.record_bounds(id, None, Some(7));
    let zero = Extent::from_sym_expr(&SymExpr::Param(id), &facts);
    assert_eq!(zero.probe(None).priced(), Some(0));
    assert_eq!(Extent::product([Extent::unbounded(), zero]).exact(), Some(0));
    let large = Box::new(SymExpr::Const(i64::MAX));
    let overflow = SymExpr::Mul(large.clone(), large.clone());
    let invalid = SymExpr::FloorDiv(large, Box::new(SymExpr::Const(0)));
    for expr in [overflow, invalid] {
        assert_eq!(Extent::from_sym_expr(&expr, &facts).probe(None).priced(), None);
    }
}
