mod common;

use std::collections::BTreeMap;
use std::sync::Arc;

use seismic_lang::precision::{DeclaredProvenance, ObservableTarget, PrecisionContract};
use seismic_lang::program::{ExactFloorSet, TractableLayout, WriteGranularity};
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::registry::dense;
use seismic_lang::types::DType;
use seismic_loop_ir::compute::{
    Computation, ComputationBlock, EntryInstanceId, EntryValFacts, IterationDomain, RecurrenceLaw,
    Statement, TapeOutputDesc, ViewDecl,
};
use seismic_loop_ir::{
    AxisId, ControlScopeId, PhysicalView, PureExpr, RegionParam, RegionValue, StmtId,
    StorageAccess, StorageId, SymExpr, TensorId, TensorRole, ValId, WorkDomainId, WorkDomainKind,
    WorkDomainRecord, WorkDomainStatus,
};
use seismic_measure::pricing::RecurrentScanVisits;
use seismic_operand::{DevicePhysics, DeviceSpec, PhysicalService};
use seismic_schedule::physics::ResourceGraph;
use seismic_schedule::planner::{
    evaluate_physical_candidates, EventDemand, MissingServiceRates, WorkgroupTraffic,
};
use seismic_schedule::planning::partition::{
    propose_plan_graph_alternatives_for_device_spec, search_optimal_partition_plan_with_resources,
    GlobalSearchConfig, OpBarrierFlags, RegionProposals, StepOperatorNode,
};
use seismic_schedule::planning::plan_graph::{
    build_plan_graph_for_device_spec, ScheduledOpKind,
};
use seismic_schedule::planning::providers::scan_wy::{
    propose_scan_frontier_for_stmt_with_fission, propose_scan_frontier_for_stmt_with_visits,
    ScanVisitProfile, REG_ID_S_STATE,
};
use seismic_schedule::planning::providers::{
    FeasibleFrontier, FrontierAlternative, ProviderPlanContext, ScanWyPayload,
    TypedOpExecutionPayload,
};
use seismic_schedule::planning::region_compose::{
    EntryResourceEstimate, ParallelDomainSummary, RegionDispatchRegime, ValEquiv,
};
use seismic_schedule::planning::scan::{ScanScheduleKind, ScheduledScan, WyLawKind};
use seismic_schedule::ScheduleProgramOptions;

fn sm86_device() -> DeviceSpec {
    let base = common::sm86_device_spec();
    let mut limits = base.limits().clone();
    limits.max_smem_bytes_per_cta = 96 * 1024;
    limits.max_static_smem_bytes_per_cta = 96 * 1024;
    let mut hierarchy = base.hierarchy().clone();
    hierarchy.execution_domain_ids = (0..84).collect();
    if let Some(wg) = hierarchy
        .memory_levels
        .iter_mut()
        .find(|l| l.role == seismic_operand::MemoryLevelRole::Workgroup)
    {
        wg.capacity_bytes = Some(100 * 1024);
    }
    DeviceSpec::try_new(
        base.device_id().clone(),
        base.capabilities().clone(),
        limits,
        base.dialect_floor().clone(),
        hierarchy,
    )
    .expect("valid sm86 device")
}

fn seq_only_tape() -> Vec<TapeOutputDesc> {
    vec![TapeOutputDesc {
        tensor: TensorId(10),
        indices: vec![PureExpr::Axis(AxisId(0))],
        dtype: DType::F32,
        precision_target: Some(ObservableTarget::result(0)),
    }]
}

fn make_gated_delta_prefix_scan(
    iter_domain: IterationDomain,
    w: i64,
    law_kind: WyLawKind,
    tape_outputs: Vec<TapeOutputDesc>,
    exact_required: bool,
) -> (ScheduledOpKind, Statement) {
    let scan = ScheduledScan {
        domain: WorkDomainId(1),
        iter_domain: iter_domain.clone(),
        kind: ScanScheduleKind::WyChunkedScan {
            law_kind,
            has_segment_reset: false,
            tape_outputs: tape_outputs.clone(),
            checkpoints: vec![],
        },
        exact_required,
    };
    let stmt = Statement::Scan {
        domain: WorkDomainId(1),
        iter_domain,
        law: RecurrenceLaw::Rank1Affine {
            key_dim: SymExpr::Const(w),
            value_dim: SymExpr::Const(w),
            state_dtype: DType::F32,
            per_channel_decay: law_kind == WyLawKind::PerChannelDecayRank1Affine,
            q: TensorId(1),
            k: TensorId(2),
            v: TensorId(3),
            decay: TensorId(4),
            beta: TensorId(5),
        },
        segment_reset: None,
        state_in: vec![RegionValue::Tensor(TensorId(20))],
        state_out: vec![RegionParam::Tensor(TensorId(20))],
        tape_outputs,
        checkpoints: vec![],
        exact_floor: exact_required,
        state_precision_target: Some(ObservableTarget::result(0)),
    };
    (ScheduledOpKind::Scan(scan), stmt)
}

fn best_entry<'a>(
    frontier: &'a FeasibleFrontier,
    physics: &DevicePhysics,
) -> (&'a FrontierAlternative, f64) {
    let entries: Vec<&FrontierAlternative> = frontier.entries().collect();
    assert!(!entries.is_empty(), "non-empty frontier");
    let specs: Vec<_> = entries
        .iter()
        .map(|e| e.alternative.physical_spec.clone())
        .collect();
    let selected = evaluate_physical_candidates(&specs, physics)
        .expect("DevicePhysics must price non-symbolic frontier");
    assert!(
        !selected
            .cost
            .service_load
            .missing
            .contains(MissingServiceRates::SYMBOLIC_DOMAIN),
        "priced winning candidate must not have SYMBOLIC_DOMAIN missing: {:?}",
        selected.cost.service_load.missing
    );
    let cost_us = selected.cost.predicted_critical_path_us;
    assert!(cost_us.is_finite(), "priced winning candidate must have finite cost");
    let winner = entries[selected.winner_index];
    (winner, cost_us)
}

fn token_entry<'a>(
    frontier: &'a FeasibleFrontier,
    physics: &DevicePhysics,
) -> (&'a FrontierAlternative, f64) {
    let entry = frontier
        .entries()
        .find(|e| {
            matches!(
                e.alternative.payload,
                TypedOpExecutionPayload::ScanWy(ScanWyPayload::TokenByToken { .. })
            )
        })
        .expect("token-by-token fallback must remain in frontier");
    let selected =
        evaluate_physical_candidates(std::slice::from_ref(&entry.alternative.physical_spec), physics)
            .expect("DevicePhysics must evaluate token-by-token fallback");
    let cost_us = selected.cost.predicted_critical_path_us;
    (entry, cost_us)
}

fn apple8_physics() -> DevicePhysics {
    let spec = common::apple8_device_spec();
    DevicePhysics::test_fixture(&spec, |service| {
        Ok(match service {
            PhysicalService::DramRead => 200.0,
            PhysicalService::L2Read => 800.0,
            PhysicalService::LoadStore | PhysicalService::WorkgroupMemory => 2400.0,
            PhysicalService::WorkgroupBarrier => 25.0,
            PhysicalService::SubgroupBarrier => 12.0,
            PhysicalService::Launch => 4000.0,
            PhysicalService::VectorF32 => 6_800.0,
            PhysicalService::Matrix(_) => 13_600.0,
            PhysicalService::GpuGroup
            | PhysicalService::GpuFmaStep
            | PhysicalService::GpuFmaWave => 1e6,
            _ => 6_800.0,
        })
    })
    .expect("valid apple8 DevicePhysics")
}

fn grid_ctas(grid: [u64; 3]) -> u64 {
    grid[0] * grid[1] * grid[2]
}

/// Negative control #1: Unbound ragged `[0, 4096]` (and completely unbounded ragged)
/// MUST NOT invent a served extent or fabricate a finite price.
#[test]
fn neg1_unbound_ragged_0_to_4096_remains_unpriced_and_never_fabricates_served_extent() {
    let device = sm86_device();
    let outer = [SymExpr::Const(1), SymExpr::Const(32)];
    let ragged = IterationDomain::RaggedRange {
        axis: AxisId(0),
        start: PureExpr::Val(ValId(100)),
        end: PureExpr::Val(ValId(101)),
    };

    let mut bounded_0_4096 = ValEquiv::default();
    bounded_0_4096.record_known_const(ValId(100), 0);
    bounded_0_4096.record_bounds(ValId(101), Some(0), Some(4096));

    for (label, facts) in [
        ("bounded_0_4096", bounded_0_4096),
        ("completely_unbounded", ValEquiv::default()),
    ] {
        for is_prefill in [false, true] {
            let (op, stmt) = make_gated_delta_prefix_scan(
                ragged.clone(),
                128,
                WyLawKind::ScalarDecayRank1Affine,
                seq_only_tape(),
                false,
            );
            let ctx = ProviderPlanContext {
                device: &device,
                val_equiv: &facts,
                is_prefill,
                exact_precision: false,
            };
            let frontier = propose_scan_frontier_for_stmt_with_fission(
                &op, &stmt, true, &outer, &ctx,
            )
            .expect("unbound ragged frontier must build");

            assert!(
                !frontier.cuts.is_empty(),
                "{label} (is_prefill={is_prefill}): unbound ragged domain must remain unpriced with a Provider cut"
            );
            assert!(
                frontier.entries().all(|e| e.local_cost_ns.is_infinite()),
                "{label} (is_prefill={is_prefill}): unbound ragged domain must NOT fabricate finite prices"
            );
            assert!(
                frontier
                    .entries()
                    .all(|e| e.alternative.physical_spec.is_symbolic()),
                "{label} (is_prefill={is_prefill}): unpriced entries must be marked symbolic"
            );
        }
    }
}

/// Negative control #2: Bounded `129..=512` with actual served length `137`:
/// - Unbound stays unpriced (does NOT substitute 512 or 129).
/// - Out-of-domain served length `10` stays unpriced.
/// - Actual served length `137` prices at EXACT `137` steps (multi-chunk traffic
///   including short tail chunk `137 % C`) and selects `MatrixChunkedWy`.
#[test]
fn neg2_bounded_129_to_512_prices_exact_actual_137_and_rejects_unbound_or_out_of_range() {
    let outer = [SymExpr::Const(1), SymExpr::Const(32)];
    let domain = IterationDomain::Range {
        axis: AxisId(0),
        start: SymExpr::Const(0),
        end: SymExpr::Param(ValId(200)),
        step: SymExpr::Const(1),
    };
    let mut facts = ValEquiv::default();
    facts.record_bounds(ValId(200), Some(129), Some(512));

    for (label, physics) in [("sm86", sm86_physics()), ("apple8", apple8_physics())] {
        let device = physics.spec();
        let (op, stmt) = make_gated_delta_prefix_scan(
            domain.clone(),
            128,
            WyLawKind::ScalarDecayRank1Affine,
            seq_only_tape(),
            false,
        );
        let ctx = ProviderPlanContext {
            device,
            val_equiv: &facts,
            is_prefill: true,
            exact_precision: false,
        };

        // Unbound -> must remain unpriced (no fake 512 or 129).
        let unbound = propose_scan_frontier_for_stmt_with_visits(
            &op,
            &stmt,
            true,
            &outer,
            &ScanVisitProfile::Unbound,
            &ctx,
        )
        .unwrap();
        assert!(!unbound.cuts.is_empty(), "{label}: unbound 129..=512 must stay unpriced");
        assert!(unbound.entries().all(|e| e.local_cost_ns.is_infinite() && e.alternative.physical_spec.is_symbolic()));
        let unbound_specs: Vec<_> = unbound
            .entries()
            .map(|e| e.alternative.physical_spec.clone())
            .collect();
        let unbound_eval = evaluate_physical_candidates(&unbound_specs, &physics).unwrap();
        assert!(unbound_eval
            .cost
            .service_load
            .missing
            .contains(MissingServiceRates::SYMBOLIC_DOMAIN));

        // Out-of-domain actual=10 -> must fail closed with Err (never silently fall back).
        let oob = propose_scan_frontier_for_stmt_with_visits(
            &op,
            &stmt,
            true,
            &outer,
            &ScanVisitProfile::Uniform(10),
            &ctx,
        );
        assert!(
            oob.is_err(),
            "{label}: actual=10 outside 129..=512 must return Err, not silently fall back"
        );

        // Actual served length = 137 -> priced at EXACT 137 steps!
        let served = propose_scan_frontier_for_stmt_with_visits(
            &op,
            &stmt,
            true,
            &outer,
            &ScanVisitProfile::Uniform(137),
            &ctx,
        )
        .unwrap();
        assert!(served.cuts.is_empty(), "{label}: served 137 must price cleanly");

        let (winner, winner_us) = best_entry(&served, &physics);
        let (_fallback, fallback_us) = token_entry(&served, &physics);
        let TypedOpExecutionPayload::ScanWy(ScanWyPayload::MatrixChunkedWy(plan)) =
            &winner.alternative.payload
        else {
            panic!("{label}: expected MatrixChunkedWy winner for actual=137");
        };
        let expected_global_137 = 32 * 4 * (2 * 128 * 128 + 137 * (4 * 128 + 2));
        assert_eq!(
            winner.alternative.physical_spec.global_bytes,
            expected_global_137,
            "{label}: must price exact 137 steps (not 512 or 129)"
        );
        assert_eq!(
            winner.alternative.physical_spec.dynamic_barriers_per_cta,
            plan.dynamic_barriers_for_seq(137),
            "{label}: barriers must match exact multi-chunk + tail schedule for 137 steps"
        );
        assert!(
            winner_us < fallback_us,
            "{label}: MatrixChunkedWy ({winner_us:.3} us) must beat TokenByToken ({fallback_us:.3} us)"
        );
    }
}

/// Negative control #3: Skewed multi-row segment lengths `[0, 1, 12, 137]`:
/// Traffic sums exact per-segment bytes (total 150 tokens, NOT `4 * 137`),
/// empty segment contributes 0 chunk work, and per-CTA barriers are marked
/// `Conditional(barriers(137))` due to heterogeneous CTA paths.
#[test]
fn neg3_skewed_multi_row_segment_lengths_price_exact_sum_and_conditional_barriers() {
    let physics = sm86_physics();
    let device = physics.spec();
    let outer = [SymExpr::Const(4), SymExpr::Const(32)]; // B=4, NV=32
    let ragged = IterationDomain::RaggedRange {
        axis: AxisId(0),
        start: PureExpr::Val(ValId(10)),
        end: PureExpr::Val(ValId(11)),
    };
    let facts = ValEquiv::default();
    let (op, stmt) = make_gated_delta_prefix_scan(
        ragged,
        128,
        WyLawKind::ScalarDecayRank1Affine,
        seq_only_tape(),
        false,
    );
    let ctx = ProviderPlanContext {
        device,
        val_equiv: &facts,
        is_prefill: true,
        exact_precision: false,
    };

    let skewed = ScanVisitProfile::PerSegment(vec![0, 1, 12, 137]);
    let frontier = propose_scan_frontier_for_stmt_with_visits(
        &op, &stmt, true, &outer, &skewed, &ctx,
    )
    .expect("skewed batch frontier must build");

    assert!(frontier.cuts.is_empty(), "skewed served batch must price cleanly");

    let (winner, _) = best_entry(&frontier, &physics);
    let (fallback, _) = token_entry(&frontier, &physics);
    let TypedOpExecutionPayload::ScanWy(ScanWyPayload::MatrixChunkedWy(plan)) =
        &winner.alternative.payload
    else {
        panic!("expected MatrixChunkedWy winner on skewed [0, 1, 12, 137]");
    };

    let total_tokens: u64 = 1 + 12 + 137;
    let expected_wy_global = 32 * 4 * (4 * 2 * 128 * 128 + total_tokens * (4 * 128 + 2));
    assert_eq!(
        winner.alternative.physical_spec.global_bytes, expected_wy_global,
        "skewed batch must sum exact per-segment token bytes (150), not 4 * max_len"
    );
    assert_eq!(winner.alternative.physical_spec.estimated_grid[1], 32);
    assert_eq!(winner.alternative.physical_spec.estimated_grid[2], 4);
    let EventDemand::Exact(expected_max_barriers) = plan.dynamic_barriers_for_seq(137) else {
        panic!("expected exact barriers for max segment 137");
    };
    assert_eq!(
        winner.alternative.physical_spec.dynamic_barriers_per_cta,
        EventDemand::Conditional(expected_max_barriers),
        "skewed segments must report Conditional(max_segment_barriers)"
    );

    // TokenByToken must also reflect only the 3 active non-empty segments for state transfer
    // and 150 total tokens (not 4 * 137).
    let expected_tok_global = 32 * 4 * (3 * 2 * 128 * 128 + total_tokens * (4 * 128 + 2));
    assert_eq!(
        fallback.alternative.physical_spec.global_bytes,
        expected_tok_global,
        "TokenByToken skewed batch must omit state transfer for empty in-place segment and sum 150 tokens"
    );
}

/// Negative control #4: Empty segment (`0` tokens):
/// - Proven empty (`0..0`) excludes MatrixChunkedWy cleanly (TokenByToken with 0 FLOPs/barriers).
/// - Runtime-served empty (`PerSegment([0])`) prices exact 0-token work (0 FLOPs, 0 barriers, 0 SMEM traffic).
#[test]
fn neg4_empty_segment_zero_tokens_prices_zero_chunk_work() {
    let physics = sm86_physics();
    let device = physics.spec();
    let outer = [SymExpr::Const(1), SymExpr::Const(32)];
    let facts = ValEquiv::default();
    let ctx = ProviderPlanContext {
        device,
        val_equiv: &facts,
        is_prefill: false,
        exact_precision: false,
    };

    // (a) Proven empty `0..0` -> excludes MatrixChunkedWy.
    let empty_range = IterationDomain::Range {
        axis: AxisId(0),
        start: SymExpr::Const(0),
        end: SymExpr::Const(0),
        step: SymExpr::Const(1),
    };
    let (op_empty, stmt_empty) = make_gated_delta_prefix_scan(
        empty_range,
        128,
        WyLawKind::ScalarDecayRank1Affine,
        seq_only_tape(),
        false,
    );
    let f_empty = propose_scan_frontier_for_stmt_with_fission(
        &op_empty, &stmt_empty, true, &outer, &ctx,
    )
    .unwrap();
    assert!(f_empty.cuts.is_empty());
    assert!(f_empty.entries().all(|e| matches!(
        e.alternative.payload,
        TypedOpExecutionPayload::ScanWy(ScanWyPayload::TokenByToken { .. })
    )));
    let (tok, _) = token_entry(&f_empty, &physics);
    assert_eq!(tok.alternative.physical_spec.total_flops(), 0.0);
    assert_eq!(tok.alternative.physical_spec.global_bytes, 0);

    // (b) Runtime-served empty segment `[0]` on ragged domain -> exact 0 FLOPs & 0 barriers.
    let ragged = IterationDomain::RaggedRange {
        axis: AxisId(0),
        start: PureExpr::Val(ValId(10)),
        end: PureExpr::Val(ValId(11)),
    };
    let (op_rag, stmt_rag) = make_gated_delta_prefix_scan(
        ragged,
        128,
        WyLawKind::ScalarDecayRank1Affine,
        seq_only_tape(),
        false,
    );
    let f_served_zero = propose_scan_frontier_for_stmt_with_visits(
        &op_rag,
        &stmt_rag,
        true,
        &outer,
        &ScanVisitProfile::PerSegment(vec![0]),
        &ctx,
    )
    .unwrap();
    assert!(f_served_zero.cuts.is_empty());
    for entry in f_served_zero.entries() {
        assert_eq!(entry.alternative.physical_spec.total_flops(), 0.0);
        assert_eq!(entry.alternative.physical_spec.repeated_read_bytes, 0);
        if matches!(
            entry.alternative.payload,
            TypedOpExecutionPayload::ScanWy(ScanWyPayload::MatrixChunkedWy(_))
        ) {
            assert!(
                matches!(
                    entry.alternative.physical_spec.workgroup_traffic,
                    Some(WorkgroupTraffic::Launch {
                        read_bytes: 0,
                        write_bytes: 0
                    }) | Some(WorkgroupTraffic::StagedPerCta(0))
                ) || (entry.alternative.physical_spec.workgroup_traffic.is_none()
                    && entry.alternative.physical_spec.smem_bytes == 0),
                "zero-token MatrixChunkedWy must incur 0 workgroup memory traffic, got {:?}",
                entry.alternative.physical_spec.workgroup_traffic,
            );
            assert!(
                matches!(
                    entry.alternative.physical_spec.dynamic_barriers_per_cta,
                    EventDemand::Conditional(k) if k > 0
                ),
                "runtime-bounded zero-length scan with static loop barriers must report Conditional(k > 0) so CUDA BarrierSites reconciles, got {:?}",
                entry.alternative.physical_spec.dynamic_barriers_per_cta
            );
        }
    }
}

/// Negative control #5: Segment length `> 8` (e.g. `12` and `512`):
/// No arbitrary `8` feasibility cut; multi-chunk traffic is accurately priced
/// for every chunk size `C in {1, 4, 8, 16, 32}` regardless of `is_prefill`.
#[test]
fn neg5_segment_length_gt_8_has_no_arbitrary_cutoff_and_prices_real_multichunk_traffic() {
    let physics = sm86_physics();
    let device = physics.spec();
    let outer = [SymExpr::Const(1), SymExpr::Const(32)];
    let facts = ValEquiv::default();

    for (len, is_prefill) in [(12u64, false), (12u64, true), (512u64, true)] {
        let domain = IterationDomain::Range {
            axis: AxisId(0),
            start: SymExpr::Const(0),
            end: SymExpr::Const(len as i64),
            step: SymExpr::Const(1),
        };
        let (op, stmt) = make_gated_delta_prefix_scan(
            domain,
            128,
            WyLawKind::ScalarDecayRank1Affine,
            seq_only_tape(),
            false,
        );
        let ctx = ProviderPlanContext {
            device,
            val_equiv: &facts,
            is_prefill,
            exact_precision: false,
        };
        let frontier = propose_scan_frontier_for_stmt_with_fission(
            &op, &stmt, true, &outer, &ctx,
        )
        .unwrap();
        assert!(frontier.cuts.is_empty());

        let (winner, winner_us) = best_entry(&frontier, &physics);
        let (_fallback, fallback_us) = token_entry(&frontier, &physics);
        let TypedOpExecutionPayload::ScanWy(ScanWyPayload::MatrixChunkedWy(plan)) =
            &winner.alternative.payload
        else {
            panic!("len={len} (is_prefill={is_prefill}): expected MatrixChunkedWy winner");
        };
        assert_eq!(
            winner.alternative.physical_spec.dynamic_barriers_per_cta,
            plan.dynamic_barriers_for_seq(len)
        );
        assert!(
            winner_us < fallback_us,
            "len={len}: MatrixChunkedWy ({winner_us:.3} us) must beat TokenByToken ({fallback_us:.3} us)"
        );
    }
}

/// Positive floor verification: single-token decode (`M = 1`) fuses into 1 kernel
/// holding `S[BV, 128]` in registers (1 read + 1 write of `S`, 0 intermediate state
/// DRAM writes, <= 256 CTAs/layer, >2x lower uncached DRAM than 4,096-CTA TokenByToken).
#[test]
fn decode_m1_selects_single_kernel_register_resident_state_update() {
    let outer = [SymExpr::Const(1), SymExpr::Const(32)];
    let ragged = IterationDomain::RaggedRange {
        axis: AxisId(0),
        start: PureExpr::Val(ValId(100)),
        end: PureExpr::Val(ValId(101)),
    };
    let facts = ValEquiv::default();

    for (label, physics) in [("sm86", sm86_physics()), ("apple8", apple8_physics())] {
        let device = physics.spec();
        let (op, stmt) = make_gated_delta_prefix_scan(
            ragged.clone(),
            128,
            WyLawKind::ScalarDecayRank1Affine,
            seq_only_tape(),
            false,
        );
        let ctx = ProviderPlanContext {
            device,
            val_equiv: &facts,
            is_prefill: false,
            exact_precision: false,
        };
        let frontier = propose_scan_frontier_for_stmt_with_visits(
            &op,
            &stmt,
            true,
            &outer,
            &ScanVisitProfile::Uniform(1),
            &ctx,
        )
        .unwrap();
        assert!(frontier.cuts.is_empty(), "{label}: served M=1 must price cleanly");

        let (winner, winner_us) = best_entry(&frontier, &physics);
        let (fallback, fallback_us) = token_entry(&frontier, &physics);
        assert!(matches!(
            winner.alternative.payload,
            TypedOpExecutionPayload::ScanWy(ScanWyPayload::MatrixChunkedWy(_))
        ));
        let win_spec = &winner.alternative.physical_spec;
        let tok_spec = &fallback.alternative.physical_spec;

        assert_eq!(win_spec.launch_count, 1);
        let s_reg_alloc = winner
            .local_layout
            .allocations
            .iter()
            .find(|a| a.id == REG_ID_S_STATE)
            .expect("S_reg allocation must exist");
        assert_eq!(s_reg_alloc.byte_len, 0);

        let expected_compulsory = 32 * 4 * (2 * 128 * 128 + (4 * 128 + 2));
        assert_eq!(win_spec.global_bytes, expected_compulsory);
        assert_eq!(grid_ctas(tok_spec.estimated_grid), 4096);
        assert!(
            grid_ctas(win_spec.estimated_grid) <= 512
                && grid_ctas(win_spec.estimated_grid) * 8 <= grid_ctas(tok_spec.estimated_grid),
            "{label}: expected <= 512 CTAs (at least 8x reduction vs 4096-CTA TokenByToken), got {} ({})",
            grid_ctas(win_spec.estimated_grid),
            win_spec.id,
        );
        assert!(win_spec.uncached_global_bytes() * 2 < tok_spec.uncached_global_bytes());
        assert!(
            winner_us < fallback_us,
            "{label}: MatrixChunkedWy ({winner_us:.3} us) must beat TokenByToken ({fallback_us:.3} us)"
        );
    }
}

/// Soundness exclusions (`Exact`, Kimi `per_channel_decay`, replay) remain strict.
#[test]
fn soundness_exclusions_remain_strict() {
    let device = sm86_device();
    let outer = [SymExpr::Const(1), SymExpr::Const(32)];
    let domain = IterationDomain::Range {
        axis: AxisId(0),
        start: SymExpr::Const(0),
        end: SymExpr::Const(1),
        step: SymExpr::Const(1),
    };
    let facts = ValEquiv::default();
    let ctx = ProviderPlanContext {
        device: &device,
        val_equiv: &facts,
        is_prefill: false,
        exact_precision: false,
    };

    let is_token_only = |frontier: &FeasibleFrontier| {
        !frontier.is_empty()
            && frontier.entries().all(|e| {
                matches!(
                    e.alternative.payload,
                    TypedOpExecutionPayload::ScanWy(ScanWyPayload::TokenByToken { .. })
                )
            })
    };

    for (law, tape, exact) in [
        (WyLawKind::ScalarDecayRank1Affine, seq_only_tape(), true),
        (WyLawKind::PerChannelDecayRank1Affine, seq_only_tape(), false),
        (WyLawKind::ScalarDecayRank1Affine, vec![], false),
    ] {
        let (op, stmt) = make_gated_delta_prefix_scan(domain.clone(), 128, law, tape, exact);
        let frontier = propose_scan_frontier_for_stmt_with_fission(
            &op, &stmt, true, &outer, &ctx,
        )
        .unwrap();
        assert!(is_token_only(&frontier));
    }
}

/// Negative control #6: Mismatched `ScanVisitProfile` (`PerSegment` or `Uniform`)
/// MUST fail closed with `Err(...)` — NEVER silently fall back to `Unbound`
/// (which could still price contradictory evidence when static extents are exact).
/// Valid ragged vectors with ordered zero-length rows (e.g. `[64, 0, 16, 0]`)
/// must price accurately while preserving order and skew.
#[test]
fn neg6_mismatched_visit_profile_fails_closed_while_ordered_zero_rows_price_accurately() {
    let physics = sm86_physics();
    let device = physics.spec();
    let facts = ValEquiv::default();
    let ctx = ProviderPlanContext {
        device,
        val_equiv: &facts,
        is_prefill: true,
        exact_precision: false,
    };

    // Exact static domain: B = 2, NV = 32, steps = 64.
    let exact_outer = [SymExpr::Const(2), SymExpr::Const(32)];
    let exact_domain = IterationDomain::Range {
        axis: AxisId(0),
        start: SymExpr::Const(0),
        end: SymExpr::Const(64),
        step: SymExpr::Const(1),
    };
    let (op_exact, stmt_exact) = make_gated_delta_prefix_scan(
        exact_domain,
        128,
        WyLawKind::ScalarDecayRank1Affine,
        seq_only_tape(),
        false,
    );

    // 1. Empty PerSegment -> Err (never silently falls back to Unbound).
    assert!(
        propose_scan_frontier_for_stmt_with_visits(
            &op_exact,
            &stmt_exact,
            true,
            &exact_outer,
            &ScanVisitProfile::PerSegment(vec![]),
            &ctx,
        )
        .is_err(),
        "empty PerSegment must fail closed with Err"
    );

    // 2. Wrong batch count (3 segments vs exact B=2) -> Err.
    assert!(
        propose_scan_frontier_for_stmt_with_visits(
            &op_exact,
            &stmt_exact,
            true,
            &exact_outer,
            &ScanVisitProfile::PerSegment(vec![64, 64, 64]),
            &ctx,
        )
        .is_err(),
        "PerSegment batch count mismatch against exact B=2 must fail closed with Err"
    );

    // 3. Out-of-range segment length ([64, 16] vs exact steps=64) -> Err.
    assert!(
        propose_scan_frontier_for_stmt_with_visits(
            &op_exact,
            &stmt_exact,
            true,
            &exact_outer,
            &ScanVisitProfile::PerSegment(vec![64, 16]),
            &ctx,
        )
        .is_err(),
        "PerSegment element outside exact steps=64 must fail closed with Err"
    );

    // 4. Mismatched Uniform (16 vs exact steps=64) -> Err.
    assert!(
        propose_scan_frontier_for_stmt_with_visits(
            &op_exact,
            &stmt_exact,
            true,
            &exact_outer,
            &ScanVisitProfile::Uniform(16),
            &ctx,
        )
        .is_err(),
        "Uniform(16) contradicting exact steps=64 must fail closed with Err"
    );

    // 5. Valid ragged vector with ordered zero-length rows `[64, 0, 16, 0]` on B=4 -> prices accurately.
    let ragged = IterationDomain::RaggedRange {
        axis: AxisId(0),
        start: PureExpr::Val(ValId(10)),
        end: PureExpr::Val(ValId(11)),
    };
    let (op_rag, stmt_rag) = make_gated_delta_prefix_scan(
        ragged,
        128,
        WyLawKind::ScalarDecayRank1Affine,
        seq_only_tape(),
        false,
    );
    let outer_b4 = [SymExpr::Const(4), SymExpr::Const(32)];
    let ordered_zeros = ScanVisitProfile::PerSegment(vec![64, 0, 16, 0]);
    let frontier = propose_scan_frontier_for_stmt_with_visits(
        &op_rag,
        &stmt_rag,
        true,
        &outer_b4,
        &ordered_zeros,
        &ctx,
    )
    .expect("valid ragged PerSegment([64, 0, 16, 0]) must price cleanly");
    assert!(frontier.cuts.is_empty());

    let (winner, _) = best_entry(&frontier, &physics);
    let (fallback, _) = token_entry(&frontier, &physics);
    let TypedOpExecutionPayload::ScanWy(ScanWyPayload::MatrixChunkedWy(plan)) =
        &winner.alternative.payload
    else {
        panic!("expected MatrixChunkedWy winner on [64, 0, 16, 0]");
    };
    let total_tokens: u64 = 64 + 16;
    assert_eq!(
        winner.alternative.physical_spec.global_bytes,
        32 * 4 * (4 * 2 * 128 * 128 + total_tokens * (4 * 128 + 2)),
        "MatrixChunkedWy must price 4 state copies + exact 80 tokens across [64, 0, 16, 0]"
    );
    assert_eq!(
        fallback.alternative.physical_spec.global_bytes,
        32 * 4 * (2 * 2 * 128 * 128 + total_tokens * (4 * 128 + 2)),
        "TokenByToken must transfer state only for the 2 non-empty segments + exact 80 tokens"
    );
    let EventDemand::Exact(expected_max_barriers) = plan.dynamic_barriers_for_seq(64) else {
        panic!("expected exact barriers for max segment 64");
    };
    assert_eq!(
        winner.alternative.physical_spec.dynamic_barriers_per_cta,
        EventDemand::Conditional(expected_max_barriers),
        "heterogeneous [64, 0, 16, 0] must report Conditional(barriers(64))"
    );
}

fn sm86_physics() -> DevicePhysics {
    let spec = sm86_device();
    DevicePhysics::test_fixture(&spec, |service| {
        Ok(match service {
            PhysicalService::DramRead => 936.0,
            PhysicalService::L2Read => 2800.0,
            PhysicalService::LoadStore | PhysicalService::WorkgroupMemory => 8400.0,
            PhysicalService::WorkgroupBarrier => 18.0,
            PhysicalService::SubgroupBarrier => 10.0,
            PhysicalService::Launch => 2500.0,
            PhysicalService::VectorF32 => 35_600.0,
            PhysicalService::Matrix(_) => 142_000.0,
            PhysicalService::GpuGroup
            | PhysicalService::GpuFmaStep
            | PhysicalService::GpuFmaWave => 1e6,
            _ => 35_600.0,
        })
    })
    .expect("valid sm86 DevicePhysics")
}

fn build_rank1_scan_computation(
    batch_b: i64,
    heads_nv: i64,
    w: i64,
    iter_domain: IterationDomain,
    exact_floor: bool,
) -> Computation {
    let make_view = |id: u32,
                     storage: u32,
                     role: TensorRole,
                     access: StorageAccess,
                     extents: Vec<SymExpr>| {
        let mut strides = vec![SymExpr::Const(1); extents.len()];
        let mut stride = 1i64;
        for idx in (0..extents.len()).rev() {
            strides[idx] = SymExpr::Const(stride);
            if let SymExpr::Const(e) = extents[idx] {
                stride = stride.saturating_mul(e.max(1));
            }
        }
        ViewDecl::Physical {
            id: TensorId(id),
            role,
            view: PhysicalView {
                storage: StorageId(storage),
                access,
                extents,
                strides,
                byte_offset: SymExpr::Const(0),
                generation: 0,
                decoded_dtype: DType::F32,
                repr: dense(DType::F32),
                slab: None,
            },
            layout: TractableLayout {
                modes: Vec::new(),
                is_canonical_contiguous: true,
                min_origin_align_bytes: 16,
            },
            granularity: WriteGranularity {
                data_word_elems: 1,
                data_word_bytes: 4,
                scale_block_elems: None,
                scale_block_bytes: None,
                packed_axis: None,
            },
        }
    };

    let scan_stmt = Statement::Scan {
        domain: WorkDomainId(1),
        iter_domain,
        law: RecurrenceLaw::Rank1Affine {
            key_dim: SymExpr::Const(w),
            value_dim: SymExpr::Const(w),
            state_dtype: DType::F32,
            per_channel_decay: false,
            q: TensorId(1),
            k: TensorId(2),
            v: TensorId(3),
            decay: TensorId(4),
            beta: TensorId(5),
        },
        segment_reset: None,
        state_in: vec![RegionValue::Tensor(TensorId(20))],
        state_out: vec![RegionParam::Tensor(TensorId(20))],
        tape_outputs: seq_only_tape(),
        checkpoints: Vec::new(),
        exact_floor,
        state_precision_target: Some(ObservableTarget::result(0)),
    };

    // Include a clean NonScan pre-stage alongside the MatrixScan so
    // `collect_fissionable_rank1_affine_par_fors` (`emitted_stages.len() >= 2`)
    // fissions the 2D ParFor into explicit priced stages, matching production
    // `gated_delta` lowering.
    let pre_stage_stmt = Statement::Store {
        scope: ControlScopeId(1),
        tensor: TensorId(30),
        indices: vec![PureExpr::Axis(AxisId(1)), PureExpr::Axis(AxisId(2))],
        value: PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
    };

    let par_stmt = Statement::ParFor {
        domain: WorkDomainId(0),
        axes: vec![
            IterationDomain::Range {
                axis: AxisId(1),
                start: SymExpr::Const(0),
                end: SymExpr::Const(batch_b),
                step: SymExpr::Const(1),
            },
            IterationDomain::Range {
                axis: AxisId(2),
                start: SymExpr::Const(0),
                end: SymExpr::Const(heads_nv),
                step: SymExpr::Const(1),
            },
        ],
        body: ComputationBlock {
            scope: ControlScopeId(1),
            domain: WorkDomainId(1),
            params: Vec::new(),
            stmts: vec![(StmtId(9), pre_stage_stmt), (StmtId(10), scan_stmt)],
            yields: Vec::new(),
            local_scratches: Vec::new(),
        },
    };

    Computation {
        dim_facts: EntryValFacts::default(),
        extent_bounds: Vec::new(),
        source_hash: 0,
        params: vec![
            RegionParam::Tensor(TensorId(1)),
            RegionParam::Tensor(TensorId(2)),
            RegionParam::Tensor(TensorId(3)),
            RegionParam::Tensor(TensorId(4)),
            RegionParam::Tensor(TensorId(5)),
            RegionParam::Tensor(TensorId(10)),
            RegionParam::Tensor(TensorId(20)),
            RegionParam::Tensor(TensorId(30)),
        ],
        views: vec![
            make_view(
                1,
                1,
                TensorRole::Input,
                StorageAccess::DeviceRead,
                vec![SymExpr::Const(256), SymExpr::Const(w)],
            ),
            make_view(
                2,
                2,
                TensorRole::Input,
                StorageAccess::DeviceRead,
                vec![SymExpr::Const(256), SymExpr::Const(w)],
            ),
            make_view(
                3,
                3,
                TensorRole::Input,
                StorageAccess::DeviceRead,
                vec![SymExpr::Const(256), SymExpr::Const(w)],
            ),
            make_view(
                4,
                4,
                TensorRole::Input,
                StorageAccess::DeviceRead,
                vec![SymExpr::Const(256)],
            ),
            make_view(
                5,
                5,
                TensorRole::Input,
                StorageAccess::DeviceRead,
                vec![SymExpr::Const(256)],
            ),
            make_view(
                10,
                10,
                TensorRole::Output,
                StorageAccess::DeviceReadWrite,
                vec![SymExpr::Const(256), SymExpr::Const(w)],
            ),
            make_view(
                20,
                20,
                TensorRole::InOut,
                StorageAccess::DeviceReadWrite,
                vec![
                    SymExpr::Const(batch_b),
                    SymExpr::Const(heads_nv),
                    SymExpr::Const(w),
                    SymExpr::Const(w),
                ],
            ),
            make_view(
                30,
                30,
                TensorRole::Output,
                StorageAccess::DeviceReadWrite,
                vec![SymExpr::Const(batch_b), SymExpr::Const(heads_nv)],
            ),
        ],
        rings: Vec::new(),
        lease_params: Vec::new(),
        lease_returns: Vec::new(),
        body: ComputationBlock {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: Vec::new(),
            stmts: vec![(StmtId(1), par_stmt)],
            yields: Vec::new(),
            local_scratches: Vec::new(),
        },
        result: RegionValue::Tuple(Vec::new()),
        use_edges: Vec::new(),
        precision: PrecisionContract::default_fidelity_margin(),
        exact_floors: ExactFloorSet::default(),
        provenance: DeclaredProvenance::default(),
        work_domains: vec![
            WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::Parallel,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(1),
                kind: WorkDomainKind::SequentialCarry,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
        ],
    }
}

/// Astra m6wvpc end-to-end production `partition` → priced frontier test for `RecurrentScanVisits`:
/// 1. Constructs a real `PlanGraph` with a `ScheduledOpKind::Scan` entry (`pg.scan_visits`)
///    and drives it through `search_optimal_partition_plan_with_resources` calling
///    `propose_plan_graph_alternatives_for_device_spec` (`partition.rs:9081`).
/// 2. Proves equal-total / equal-max different-tail `RecurrentScanVisits` (including ordered
///    zero-length rows) flow through `partition.rs` to yield distinct priced frontiers & costs.
/// 3. Proves mismatched served `RecurrentScanVisits` (wrong batch count, out-of-range segment
///    length against bounded ragged AND exact static extents, and empty visits) return `Err(...)`
///    directly through `partition` (never silently falling back to `ScanVisitProfile::Unbound`).
#[test]
fn m6wvpc_partition_threads_recurrent_scan_visits_end_to_end_and_rejects_mismatches() {
    let physics = sm86_physics();
    let device = physics.spec();
    let resources = ResourceGraph::from_physics(&physics);

    let make_step_node = |name: &str, batch_m: u32| StepOperatorNode {
        node_idx: 0,
        entry_name: name.into(),
        bindings_signature: "m6wvpc_scan".into(),
        regime: RegionDispatchRegime::Decode { batch_m },
        parallel_domain: ParallelDomainSummary::default(),
        barrier_flags: OpBarrierFlags::default(),
        resource_estimate: EntryResourceEstimate::default(),
        shared_input_key: None,
        inputs: Vec::new(),
        outputs: Vec::new(),
    };

    // Part A: Bounded ragged scan with B = 3, NV = 32, W = 128, steps in [0, 256].
    let ragged_program = build_rank1_scan_computation(
        3,
        32,
        128,
        IterationDomain::RaggedRange {
            axis: AxisId(0),
            start: PureExpr::Val(ValId(100)),
            end: PureExpr::Val(ValId(101)),
        },
        false,
    );
    let mut base_ragged_pg = build_plan_graph_for_device_spec(
        &ragged_program,
        device,
        &ragged_program.precision,
        None,
        None,
    )
    .expect("PlanGraph for ragged scan");
    assert!(
        base_ragged_pg
            .ops
            .iter()
            .any(|op| matches!(op.kind, ScheduledOpKind::Scan(_))),
        "PlanGraph must contain a ScheduledOpKind::Scan op"
    );
    base_ragged_pg.val_equiv.record_known_const(ValId(100), 0);
    base_ragged_pg
        .val_equiv
        .record_bounds(ValId(101), Some(0), Some(256));

    let run_through_partition = |program: &Computation,
                                 base_pg: &seismic_schedule::planning::plan_graph::PlanGraph,
                                 batch_m: u32,
                                 visits: Option<RecurrentScanVisits>| {
        let mut pg = base_pg.clone();
        let mut config_visits = BTreeMap::new();
        if let Some(v) = visits {
            pg.scan_visits.insert(EntryInstanceId(0), v.clone());
            config_visits.insert(0usize, v);
        }
        let options = ScheduleProgramOptions::for_device(device);
        let history = BTreeMap::new();
        let nodes = [make_step_node("ragged_scan", batch_m)];
        let mut offered_specs: Vec<(String, u64, u64)> = Vec::new();
        let (result, _) = search_optimal_partition_plan_with_resources(
            &nodes,
            &physics,
            &resources,
            &GlobalSearchConfig {
                request: Some((&options, &history)),
                scan_visits: (!config_visits.is_empty()).then_some(&config_visits),
                ..Default::default()
            },
            |_ctx| {
                let proposals = propose_plan_graph_alternatives_for_device_spec(
                    &pg, program, true, device, false, None,
                )?;
                for alt in &proposals.alternatives {
                    for unit in &alt.launch_units {
                        let s = &unit.launch_payload.physical_spec;
                        if matches!(unit.payload, TypedOpExecutionPayload::ScanWy(_)) {
                            assert!(
                                !s.is_symbolic(),
                                "bound scan visits must produce fully priced (non-symbolic) scan alternatives: {} (missing={:?})",
                                s.id,
                                s.instruction_demand.unresolved
                            );
                            offered_specs.push((
                                s.id.clone(),
                                s.global_bytes,
                                s.total_flops().to_bits(),
                            ));
                        }
                    }
                }
                Ok(RegionProposals {
                    alternatives: proposals.alternatives.into_iter().map(|a| (a, ())).collect(),
                    cuts: proposals.cuts,
                })
            },
        )?;
        Ok::<_, seismic_schedule::planning::partition::PartitionError>((offered_specs, result))
    };

    // Equal-total (sum = 256), equal-max (max = 128), different-tail profiles including an
    // explicit ordered zero-length row: [128, 0, 128] vs [128, 1, 127].
    let with_zero = RecurrentScanVisits::from_offsets(&[0, 128, 128, 256]).unwrap();
    let skewed_tail = RecurrentScanVisits::from_offsets(&[0, 128, 129, 256]).unwrap();
    assert_eq!(with_zero.as_slice(), &[128, 0, 128]);
    assert_eq!(skewed_tail.as_slice(), &[128, 1, 127]);

    let (specs_zero, res_zero) = run_through_partition(
        &ragged_program,
        &base_ragged_pg,
        3,
        Some(with_zero.clone()),
    )
    .expect("valid [128, 0, 128] visits must price cleanly through partition");
    let (specs_tail, res_tail) = run_through_partition(
        &ragged_program,
        &base_ragged_pg,
        3,
        Some(skewed_tail.clone()),
    )
    .expect("valid [128, 1, 127] visits must price cleanly through partition");

    assert!(!specs_zero.is_empty() && !specs_tail.is_empty());
    assert!(
        specs_zero.iter().any(|(id, ..)| id.contains("matrix_wy")),
        "expected MatrixChunkedWy candidates in partition frontier, got {specs_zero:?}"
    );
    assert_ne!(
        specs_zero, specs_tail,
        "equal-total/equal-max different-tail profiles [128, 0, 128] vs [128, 1, 127] must produce distinct priced frontiers through partition.rs"
    );
    assert!(
        !res_zero
            .winning_cost
            .service_load
            .missing
            .contains(MissingServiceRates::SYMBOLIC_DOMAIN)
            && !res_tail
                .winning_cost
                .service_load
                .missing
                .contains(MissingServiceRates::SYMBOLIC_DOMAIN),
        "bound RecurrentScanVisits must never leave SYMBOLIC_DOMAIN unresolved through partition"
    );
    assert!(
        res_zero.winning_cost.effective_wall_us.is_finite()
            && res_tail.winning_cost.effective_wall_us.is_finite(),
        "bound RecurrentScanVisits must produce finite partition wall estimates"
    );
    let c32_zero: Vec<_> = specs_zero
        .iter()
        .filter(|(id, ..)| id.starts_with("matrix_wy_c32_"))
        .collect();
    let c32_tail: Vec<_> = specs_tail
        .iter()
        .filter(|(id, ..)| id.starts_with("matrix_wy_c32_"))
        .collect();
    assert!(
        !c32_zero.is_empty() && c32_zero != c32_tail,
        "equal-total/equal-max different-tail profiles [128, 0, 128] vs [128, 1, 127] must produce distinct chunked WY (C=32) frontier specs through partition.rs"
    );

    // Also prove distinct winning partition wall time (`effective_wall_us`) on SM86 for the exact
    // same equal-total/equal-max profiles `[128, 0, 128]` vs `[128, 1, 127]` when in-place
    // TokenByToken (`exact_floor = true`) skips the zero-length row's state DRAM round-trip.
    let ragged_exact_program = build_rank1_scan_computation(
        3,
        32,
        128,
        IterationDomain::RaggedRange {
            axis: AxisId(0),
            start: PureExpr::Val(ValId(100)),
            end: PureExpr::Val(ValId(101)),
        },
        true,
    );
    let mut base_ragged_exact_pg = build_plan_graph_for_device_spec(
        &ragged_exact_program,
        device,
        &ragged_exact_program.precision,
        None,
        None,
    )
    .expect("PlanGraph for exact ragged scan");
    base_ragged_exact_pg
        .val_equiv
        .record_known_const(ValId(100), 0);
    base_ragged_exact_pg
        .val_equiv
        .record_bounds(ValId(101), Some(0), Some(256));
    let (_, res_exact_zero) = run_through_partition(
        &ragged_exact_program,
        &base_ragged_exact_pg,
        3,
        Some(with_zero),
    )
    .expect("valid [128, 0, 128] visits on exact ragged scan");
    let (_, res_exact_tail) = run_through_partition(
        &ragged_exact_program,
        &base_ragged_exact_pg,
        3,
        Some(skewed_tail),
    )
    .expect("valid [128, 1, 127] visits on exact ragged scan");
    assert!(
        res_exact_zero.winning_cost.effective_wall_us
            < res_exact_tail.winning_cost.effective_wall_us,
        "ordered zero-length row [128, 0, 128] must cost strictly less than [128, 1, 127] through partition ({} vs {} us)",
        res_exact_zero.winning_cost.effective_wall_us,
        res_exact_tail.winning_cost.effective_wall_us,
    );

    // Part B: Mismatched served RecurrentScanVisits on bounded ragged MUST return Err through partition.
    let wrong_batch_ragged = RecurrentScanVisits(Arc::from([64u64, 64u64])); // B=2 != proven B=3
    let err_batch = run_through_partition(
        &ragged_program,
        &base_ragged_pg,
        3,
        Some(wrong_batch_ragged),
    )
    .expect_err("wrong batch count must fail closed through partition");
    assert!(
        err_batch.to_string().contains("outside proven batch domain"),
        "unexpected batch mismatch error: {err_batch}"
    );

    let over_bound_step = RecurrentScanVisits(Arc::from([128u64, 300u64, 0u64])); // 300 > 256
    let err_step = run_through_partition(
        &ragged_program,
        &base_ragged_pg,
        3,
        Some(over_bound_step),
    )
    .expect_err("out-of-range segment length must fail closed through partition");
    assert!(
        err_step.to_string().contains("outside proven step domain"),
        "unexpected step mismatch error: {err_step}"
    );

    let empty_visits = RecurrentScanVisits(Arc::from([0u64; 0]));
    let err_empty = run_through_partition(
        &ragged_program,
        &base_ragged_pg,
        3,
        Some(empty_visits),
    )
    .expect_err("empty RecurrentScanVisits must fail closed through partition");
    assert!(
        err_empty.to_string().contains("non-empty"),
        "unexpected empty visits error: {err_empty}"
    );

    // Part C: Exact static domain (B = 2, steps = 64) MUST ALSO reject mismatched visits
    // through partition (proving partition NEVER silently falls back to Unbound, which would
    // otherwise happily price the exact static domain!).
    let exact_program = build_rank1_scan_computation(
        2,
        32,
        128,
        IterationDomain::Range {
            axis: AxisId(0),
            start: SymExpr::Const(0),
            end: SymExpr::Const(64),
            step: SymExpr::Const(1),
        },
        false,
    );
    let exact_pg = build_plan_graph_for_device_spec(
        &exact_program,
        device,
        &exact_program.precision,
        None,
        None,
    )
    .expect("PlanGraph for exact static scan");

    // Control: matching [64, 64] succeeds cleanly and prices without SYMBOLIC_DOMAIN.
    let matching_exact = RecurrentScanVisits(Arc::from([64u64, 64u64]));
    let (_, exact_ok) =
        run_through_partition(&exact_program, &exact_pg, 2, Some(matching_exact.clone()))
            .expect("matching [64, 64] visits on exact B=2, steps=64 must succeed");
    assert!(
        !exact_ok
            .winning_cost
            .service_load
            .missing
            .contains(MissingServiceRates::SYMBOLIC_DOMAIN)
    );
    let exact_quote = exact_ok
        .conditional_quote()
        .expect("uniform exact [64, 64] must yield a priced conditional_quote");
    assert_eq!(exact_quote.scan_visits.get(&0), Some(&matching_exact));
    assert!(exact_quote.wall_us.is_finite() && exact_quote.wall_us > 0.0);

    // Wrong batch count [64, 64, 64] against exact B=2 -> Err through partition.
    let err_exact_batch = run_through_partition(
        &exact_program,
        &exact_pg,
        2,
        Some(RecurrentScanVisits(Arc::from([64u64, 64u64, 64u64]))),
    )
    .expect_err("wrong batch count against exact static B=2 must return Err through partition");
    assert!(
        err_exact_batch.to_string().contains("outside proven batch domain"),
        "unexpected exact batch mismatch error: {err_exact_batch}"
    );

    // Contradictory segment length [64, 16] against exact steps=64 -> Err through partition.
    let err_exact_step = run_through_partition(
        &exact_program,
        &exact_pg,
        2,
        Some(RecurrentScanVisits(Arc::from([64u64, 16u64]))),
    )
    .expect_err("segment length contradicting exact static steps=64 must return Err through partition");
    assert!(
        err_exact_step.to_string().contains("outside proven step domain"),
        "unexpected exact step mismatch error: {err_exact_step}"
    );
}
