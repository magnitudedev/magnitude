mod common;

use seismic_lang::precision::ObservableTarget;
use seismic_lang::types::DType;
use seismic_loop_ir::compute::{CheckpointDesc, IterationDomain, RecurrenceLaw, Statement, TapeOutputDesc};
use seismic_loop_ir::{AxisId, PureExpr, SymExpr, TensorId, ValId, WorkDomainId};
use seismic_operand::DeviceSpec;
use seismic_schedule::scratch::DerivedFenceScope;
use seismic_schedule::planning::plan_graph::ScheduledOpKind;
use seismic_schedule::planning::providers::scan_wy::{
    propose_scan_frontier_for_stmt, propose_scan_frontier_with_dims,
    REG_ID_S_STATE, SMEM_ID_A,
    SMEM_ID_B_C, SMEM_ID_CUM_D_C, SMEM_ID_D_C, SMEM_ID_GAMMA, SMEM_ID_K_C, SMEM_ID_M,
    SMEM_ID_Q_C, SMEM_ID_REDUCE, SMEM_ID_U_WY, SMEM_ID_V_C, SMEM_ID_W_WY, SMEM_ID_W_WY_Q,
};
use seismic_schedule::planning::providers::{
    canonical_structural_key, FeasibleFrontier, FrontierAlternative, ProviderAlternativeId,
    ProviderPlanContext, ScanWyPayload, TypedOpExecutionPayload,
};
use seismic_schedule::planning::region_compose::{ProofObligation, ValEquiv};

fn propose_scan_frontier(
    op: &ScheduledOpKind,
    ctx: &ProviderPlanContext<'_>,
) -> Result<FeasibleFrontier, String> {
    let ScheduledOpKind::Scan(scan) = op else { panic!("scan fixture") };
    propose_scan_frontier_with_dims(scan, &SymExpr::Param(ValId(0)), None, ctx)
}

fn unpriced_matrix(frontier: &FeasibleFrontier) -> &FrontierAlternative {
    assert!(!frontier.cuts.is_empty());
    assert!(frontier.entries().all(|entry| entry.local_cost_ns.is_infinite()
        && entry.alternative.physical_spec.is_symbolic()));
    frontier.entries().find(|entry| matches!(entry.alternative.payload,
        TypedOpExecutionPayload::ScanWy(ScanWyPayload::MatrixChunkedWy(_))))
        .expect("symbolic width retains conditional matrix candidate")
}

trait FrontierTestExt {
    fn select_with_continuation_cost<F>(
        &self,
        continuation_cost_ns: F,
    ) -> Option<(ProviderAlternativeId, f64)>
    where
        F: FnMut(&FrontierAlternative) -> f64;
}

impl FrontierTestExt for FeasibleFrontier {
    fn select_with_continuation_cost<F>(
        &self,
        mut continuation_cost_ns: F,
    ) -> Option<(ProviderAlternativeId, f64)>
    where
        F: FnMut(&FrontierAlternative) -> f64,
    {
        let mut best: Option<(ProviderAlternativeId, f64, _)> = None;
        for (id, entry) in self.iter() {
            let total = entry.local_cost_ns + continuation_cost_ns(entry);
            let key = canonical_structural_key(entry);
            match &best {
                None => best = Some((id, total, key)),
                Some((_, best_total, best_key)) => {
                    if total < *best_total
                        || ((total - *best_total).abs() <= 1e-12 && key < *best_key)
                    {
                        best = Some((id, total, key));
                    }
                }
            }
        }
        best.map(|(id, total, _)| (id, total))
    }
}
use seismic_schedule::planning::scan::{
    ScanScheduleKind, ScheduledScan, SerialScanReason, WyLawKind,
};

fn cuda_sm86_device() -> DeviceSpec {
    let base = common::sm86_device_spec();
    let mut limits = base.limits().clone();
    limits.max_smem_bytes_per_cta = 96 * 1024;
    limits.max_static_smem_bytes_per_cta = 96 * 1024;
    let mut hierarchy = base.hierarchy().clone();
    hierarchy.execution_domain_ids = (0..84).collect();
    if let Some(wg) = hierarchy.memory_levels.iter_mut().find(|l| l.role == seismic_operand::MemoryLevelRole::Workgroup) {
        wg.capacity_bytes = Some(100 * 1024);
        wg.effective_knee_bytes = Some(96 * 1024);
    }
    DeviceSpec::try_new(
        base.device_id().clone(),
        base.capabilities().clone(),
        limits,
        base.dialect_floor().clone(),
        hierarchy,
    )
    .expect("valid cuda sm86 device")
}

fn untaped_prefix_rank1_scan(
    law_kind: WyLawKind,
    tape_outputs: Vec<TapeOutputDesc>,
    checkpoints: Vec<CheckpointDesc>,
    has_segment_reset: bool,
    exact_required: bool,
) -> ScheduledScan {
    ScheduledScan {
        domain: WorkDomainId(7),
        iter_domain: IterationDomain::Range {
            axis: AxisId(0),
            start: SymExpr::Const(0),
            end: SymExpr::Const(128),
            step: SymExpr::Const(1),
        },
        kind: ScanScheduleKind::WyChunkedScan {
            law_kind,
            has_segment_reset,
            tape_outputs,
            checkpoints,
        },
        exact_required,
    }
}

fn seq_only_tape() -> Vec<TapeOutputDesc> {
    vec![TapeOutputDesc {
        tensor: TensorId(10),
        indices: vec![PureExpr::Axis(AxisId(0))],
        dtype: DType::F32,
        precision_target: Some(ObservableTarget::result(0)),
    }]
}

fn taped_suffix_tapes() -> Vec<TapeOutputDesc> {
    vec![
        TapeOutputDesc {
            tensor: TensorId(10),
            indices: vec![PureExpr::Axis(AxisId(0))],
            dtype: DType::F32,
            precision_target: Some(ObservableTarget::result(0)),
        },
        TapeOutputDesc {
            tensor: TensorId(11),
            indices: vec![
                PureExpr::Axis(AxisId(1)),
                PureExpr::Axis(AxisId(0)),
                PureExpr::Axis(AxisId(2)),
                PureExpr::Axis(AxisId(3)),
                PureExpr::Axis(AxisId(4)),
            ],
            dtype: DType::F32,
            precision_target: Some(ObservableTarget::result(0)),
        },
    ]
}

#[test]
fn eligible_untaped_prefix_selects_matrix_wy_with_packed_smem_reuse_fences_and_obligation() {
    let device = common::apple8_device_spec();
    let val_equiv = ValEquiv::default();
    let ctx = ProviderPlanContext {
        device: &device,
        val_equiv: &val_equiv,
        is_prefill: true,
        exact_precision: false,
    };

    let scan = untaped_prefix_rank1_scan(
        WyLawKind::ScalarDecayRank1Affine,
        seq_only_tape(),
        vec![],
        false,
        false,
    );
    let op = ScheduledOpKind::Scan(scan);
    let frontier = propose_scan_frontier(&op, &ctx).expect("eligible prefill scan must build frontier");
    // Dynamic W frontier retains BOTH MatrixChunkedWy and unbounded TokenByToken fallback.
    assert!(
        frontier.entries().any(|e| matches!(
            e.alternative.payload,
            seismic_schedule::planning::providers::TypedOpExecutionPayload::ScanWy(
                seismic_schedule::planning::providers::ScanWyPayload::TokenByToken { .. }
            )
        )),
        "dynamic W frontier must preserve unbounded TokenByToken fallback"
    );
    let evaluated = unpriced_matrix(&frontier);

    let TypedOpExecutionPayload::ScanWy(ScanWyPayload::MatrixChunkedWy(plan)) =
        &evaluated.alternative.payload
    else {
        panic!("expected Matrix-State Chunked WY winner on prefill, got: {:?}", evaluated.alternative.payload);
    };
    assert!(
        evaluated.local_layout.total_smem_bytes > 0
            && evaluated.local_layout.total_smem_bytes <= device.limits().max_smem_bytes_per_cta,
        "packed SMEM {} B must be > 0 and <= {} B",
        evaluated.local_layout.total_smem_bytes,
        device.limits().max_smem_bytes_per_cta
    );

    let find = |id: &str| {
        evaluated
            .local_layout
            .allocations
            .iter()
            .find(|a| a.id == id)
            .unwrap_or_else(|| panic!("missing allocation '{id}'"))
    };

    // Register-resident S[BV, W] must consume 0 SMEM bytes.
    assert_eq!(find(REG_ID_S_STATE).byte_len, 0);

    // All simultaneous aligned SMEM slices must exist and be 16-byte aligned.
    for id in [
        SMEM_ID_K_C,
        SMEM_ID_Q_C,
        SMEM_ID_V_C,
        SMEM_ID_D_C,
        SMEM_ID_B_C,
        SMEM_ID_CUM_D_C,
        SMEM_ID_GAMMA,
        SMEM_ID_M,
        SMEM_ID_A,
        SMEM_ID_W_WY,
        SMEM_ID_W_WY_Q,
        SMEM_ID_U_WY,
    ] {
        let alloc = find(id);
        assert!(alloc.byte_len > 0, "SMEM slice {id} must have byte_len > 0");
        assert_eq!(
            alloc.byte_offset % 16,
            0,
            "SMEM slice {id} offset {} must be 16B aligned",
            alloc.byte_offset
        );
    }

    if plan.tile.num_subgroups() > 1 {
        assert_eq!(find(SMEM_ID_REDUCE).byte_len, plan.tile.num_subgroups() * 4);
    } else {
        assert!(evaluated.local_layout.allocations.iter().all(|a| a.id != SMEM_ID_REDUCE));
    }

    // The logical phase 2 -> 3 reuse maps to the selected physical phases.
    let m_alloc = find(SMEM_ID_M);
    let a_alloc = find(SMEM_ID_A);
    assert!(
        a_alloc.byte_offset <= m_alloc.byte_offset,
        "expected A (off={}) to reuse dead SMEM space (M off={})",
        a_alloc.byte_offset,
        m_alloc.byte_offset
    );
    assert!(
        evaluated.derived_fences.iter().any(|f| {
            f.after_phase == plan.p_phase2_read && f.before_phase == plan.p_phase3ab_write
                && f.scope == DerivedFenceScope::Threadgroup
        }),
        "expected Threadgroup DerivedFence(2 -> 3), got: {:?}",
        evaluated.derived_fences
    );

    // Dynamic W must emit ProofObligation::ExtentAtMost { expr: Param(ValId(0)), max_cap <= 128 }.
    assert!(
        evaluated.alternative.proof_obligations.iter().any(|ob| matches!(
            ob,
            ProofObligation::ExtentAtMost {
                expr: SymExpr::Param(ValId(0)),
                max_cap,
                ..
            } if *max_cap == 64 || *max_cap == 128
        )),
        "expected ExtentAtMost obligation for dynamic W, got: {:?}",
        evaluated.alternative.proof_obligations
    );
}

#[test]
fn matrix_wy_uses_only_pinnable_subgroups_and_allocates_the_physical_row_stride() {
    let device = common::rdna3_device_spec();
    let val_equiv = ValEquiv::default();
    let ctx = ProviderPlanContext {
        device: &device,
        val_equiv: &val_equiv,
        is_prefill: true,
        exact_precision: false,
    };
    let scan = untaped_prefix_rank1_scan(
        WyLawKind::ScalarDecayRank1Affine, seq_only_tape(), vec![], false, false,
    );
    let frontier = propose_scan_frontier_with_dims(&scan, &SymExpr::Const(31), Some(128), &ctx)
        .expect("narrow row");
    let mut widths = std::collections::BTreeSet::new();
    for entry in frontier.entries() {
        if let TypedOpExecutionPayload::ScanWy(ScanWyPayload::MatrixChunkedWy(plan)) =
            &entry.alternative.payload
        {
            widths.insert(plan.tile.subgroup_width);
            for id in [SMEM_ID_K_C, SMEM_ID_Q_C] {
                let alloc = entry.local_layout.allocations.iter().find(|a| a.id == id).unwrap();
                assert_eq!(alloc.byte_len, plan.tile.chunk_c * plan.tile.w_cap * 4);
            }
        }
    }
    assert_eq!(widths, [32, 64].into_iter().collect());
    let mut caps = device.capabilities().clone();
    caps.subgroup = seismic_operand::SubgroupContract::VariableDomain { min: 32, max: 64 };
    let variable = DeviceSpec::try_new(
        device.device_id().clone(), caps, device.limits().clone(),
        device.dialect_floor().clone(), device.hierarchy().clone(),
    ).unwrap();
    let unpinned = ProviderPlanContext { device: &variable, ..ctx };
    let fallback = propose_scan_frontier_with_dims(&scan, &SymExpr::Const(31), Some(128), &unpinned)
        .expect("token-by-token scan");
    assert!(fallback.entries().all(|entry| matches!(
        entry.alternative.payload, TypedOpExecutionPayload::ScanWy(ScanWyPayload::TokenByToken { .. })
    )));
}

#[test]
fn excludes_kimi_per_channel_taped_suffix_replay_decode_and_exact() {
    let device = cuda_sm86_device();
    let val_equiv = ValEquiv::default();
    let prefill_ctx = ProviderPlanContext {
        device: &device,
        val_equiv: &val_equiv,
        is_prefill: true,
        exact_precision: false,
    };
    let decode_ctx = ProviderPlanContext {
        device: &device,
        val_equiv: &val_equiv,
        is_prefill: false,
        exact_precision: false,
    };
    let exact_ctx = ProviderPlanContext {
        device: &device,
        val_equiv: &val_equiv,
        is_prefill: true,
        exact_precision: true,
    };

    let is_token_only = |frontier: &FeasibleFrontier| {
        !frontier.is_empty()
            && frontier.entries().all(|e| {
                matches!(
                    e.alternative.payload,
                    seismic_schedule::planning::providers::TypedOpExecutionPayload::ScanWy(
                        seismic_schedule::planning::providers::ScanWyPayload::TokenByToken { .. }
                    )
                )
            })
    };

    // 1. Kimi per_channel_decay -> excluded.
    let kimi = untaped_prefix_rank1_scan(
        WyLawKind::PerChannelDecayRank1Affine,
        seq_only_tape(),
        vec![],
        false,
        false,
    );
    let p_kimi = propose_scan_frontier(&ScheduledOpKind::Scan(kimi), &prefill_ctx).unwrap();
    assert!(is_token_only(&p_kimi));
    assert!(
        p_kimi
            .rejected_reasons
            .iter()
            .any(|r| r.contains("per_channel_decay")),
        "expected per_channel_decay rejection reason, got: {:?}",
        p_kimi.rejected_reasons
    );

    // 2. Taped suffix writes (recurrent.seismic:147) -> excluded.
    let taped_suffix = untaped_prefix_rank1_scan(
        WyLawKind::ScalarDecayRank1Affine,
        taped_suffix_tapes(),
        vec![],
        false,
        false,
    );
    let p_taped =
        propose_scan_frontier(&ScheduledOpKind::Scan(taped_suffix), &prefill_ctx).unwrap();
    assert!(is_token_only(&p_taped));
    assert!(
        p_taped
            .rejected_reasons
            .iter()
            .any(|r| r.contains("taped suffix")),
        "expected taped suffix rejection reason, got: {:?}",
        p_taped.rejected_reasons
    );

    // 3. previous_tape replay (recurrent.seismic:122, empty tape_outputs) -> excluded.
    let replay = untaped_prefix_rank1_scan(
        WyLawKind::ScalarDecayRank1Affine,
        vec![],
        vec![],
        false,
        false,
    );
    let p_replay = propose_scan_frontier(&ScheduledOpKind::Scan(replay), &prefill_ctx).unwrap();
    assert!(is_token_only(&p_replay));
    assert!(
        p_replay
            .rejected_reasons
            .iter()
            .any(|r| r.contains("previous_tape replay")),
        "expected previous_tape replay rejection reason, got: {:?}",
        p_replay.rejected_reasons
    );

    // 4. Decode (is_prefill == false) -> excluded.
    let prefix = untaped_prefix_rank1_scan(
        WyLawKind::ScalarDecayRank1Affine,
        seq_only_tape(),
        vec![],
        false,
        false,
    );
    let p_decode =
        propose_scan_frontier(&ScheduledOpKind::Scan(prefix.clone()), &decode_ctx).unwrap();
    assert!(is_token_only(&p_decode));

    // 5. Exact precision (context exact_precision == true OR scan.exact_required == true) -> excluded.
    let p_exact =
        propose_scan_frontier(&ScheduledOpKind::Scan(prefix.clone()), &exact_ctx).unwrap();
    assert!(is_token_only(&p_exact));

    let scan_exact = untaped_prefix_rank1_scan(
        WyLawKind::ScalarDecayRank1Affine,
        seq_only_tape(),
        vec![],
        false,
        true,
    );
    let p_scan_exact =
        propose_scan_frontier(&ScheduledOpKind::Scan(scan_exact), &prefill_ctx).unwrap();
    assert!(is_token_only(&p_scan_exact));

    // 6. Segment reset & periodic checkpoints -> excluded.
    let seg_reset = untaped_prefix_rank1_scan(
        WyLawKind::ScalarDecayRank1Affine,
        seq_only_tape(),
        vec![],
        true,
        false,
    );
    assert!(is_token_only(
        &propose_scan_frontier(&ScheduledOpKind::Scan(seg_reset), &prefill_ctx).unwrap()
    ));

    let with_ckpt = untaped_prefix_rank1_scan(
        WyLawKind::ScalarDecayRank1Affine,
        seq_only_tape(),
        vec![CheckpointDesc {
            tensor: TensorId(20),
            stride_steps: Some(SymExpr::Const(16)),
            target: ObservableTarget::Checkpoint(0),
        }],
        false,
        false,
    );
    assert!(is_token_only(
        &propose_scan_frontier(&ScheduledOpKind::Scan(with_ckpt), &prefill_ctx).unwrap()
    ));

    // 7. SerialScan & SsdChunkedScan -> excluded.
    let serial = ScheduledScan {
        domain: WorkDomainId(8),
        iter_domain: IterationDomain::Range {
            axis: AxisId(0),
            start: SymExpr::Const(0),
            end: SymExpr::Const(128),
            step: SymExpr::Const(1),
        },
        kind: ScanScheduleKind::SerialScan {
            reason: SerialScanReason::NonFactorizableLaw,
            has_segment_reset: false,
            tape_outputs: seq_only_tape(),
            checkpoints: vec![],
        },
        exact_required: false,
    };
    assert!(is_token_only(
        &propose_scan_frontier(&ScheduledOpKind::Scan(serial), &prefill_ctx).unwrap()
    ));
}

#[test]
fn falls_back_cleanly_when_w_exceeds_w_cap_or_smem_is_too_small() {
    let device = cuda_sm86_device();
    let val_equiv = ValEquiv::default();
    let ctx = ProviderPlanContext {
        device: &device,
        val_equiv: &val_equiv,
        is_prefill: true,
        exact_precision: false,
    };
    let scan = untaped_prefix_rank1_scan(
        WyLawKind::ScalarDecayRank1Affine,
        seq_only_tape(),
        vec![],
        false,
        false,
    );

    // W = 256 > w_cap (128) -> guaranteed token-by-token fallback.
    let w256 = propose_scan_frontier_with_dims(&scan, &SymExpr::Const(256), Some(128), &ctx)
        .expect("W > w_cap must fall back cleanly");
    let (w256_id, _) = w256.select_with_continuation_cost(|_| 0.0).unwrap();
    assert!(matches!(
        w256.get(w256_id).alternative.payload,
        seismic_schedule::planning::providers::TypedOpExecutionPayload::ScanWy(
            seismic_schedule::planning::providers::ScanWyPayload::TokenByToken { .. }
        )
    ));
    assert!(
        w256.rejected_reasons
            .iter()
            .any(|r| r.contains("exceeds w_cap")),
        "expected w_cap rejection reason, got: {:?}",
        w256.rejected_reasons
    );

    // W = 48 <= w_cap (64) -> Matrix-State Chunked WY has lowest local cost.
    let w48 = propose_scan_frontier_with_dims(&scan, &SymExpr::Const(48), Some(128), &ctx)
        .expect("W = 48 must propose Matrix WY");
    let (w48_id, _) = w48.select_with_continuation_cost(|_| 0.0).unwrap();
    assert!(
        matches!(
            w48.get(w48_id).alternative.payload,
            seismic_schedule::planning::providers::TypedOpExecutionPayload::ScanWy(
                seismic_schedule::planning::providers::ScanWyPayload::MatrixChunkedWy(_)
            )
        ),
        "expected Matrix WY for W = 48, got: {:?}",
        w48.get(w48_id).alternative.payload
    );

    // Tiny SMEM cap (4096 B) -> all Matrix WY candidates fail solve_launch_local_layout -> fallback.
    let base = cuda_sm86_device();
    let mut tiny_limits = base.limits().clone();
    tiny_limits.max_smem_bytes_per_cta = 4096;
    tiny_limits.max_static_smem_bytes_per_cta = 4096;
    let mut tiny_hierarchy = base.hierarchy().clone();
    if let Some(wg) = tiny_hierarchy.memory_levels.iter_mut().find(|l| l.role == seismic_operand::MemoryLevelRole::Workgroup) {
        wg.capacity_bytes = Some(4096);
        wg.effective_knee_bytes = Some(4096);
    }
    let tiny_device = DeviceSpec::try_new(
        base.device_id().clone(),
        base.capabilities().clone(),
        tiny_limits,
        base.dialect_floor().clone(),
        tiny_hierarchy,
    )
    .expect("valid tiny device");
    let tiny_ctx = ProviderPlanContext {
        device: &tiny_device,
        val_equiv: &val_equiv,
        is_prefill: true,
        exact_precision: false,
    };
    let tiny = propose_scan_frontier_with_dims(&scan, &SymExpr::Const(128), Some(128), &tiny_ctx)
        .expect("tiny SMEM cap must fall back cleanly");
    let (tiny_id, _) = tiny.select_with_continuation_cost(|_| 0.0).unwrap();
    assert!(matches!(
        tiny.get(tiny_id).alternative.payload,
        seismic_schedule::planning::providers::TypedOpExecutionPayload::ScanWy(
            seismic_schedule::planning::providers::ScanWyPayload::TokenByToken { .. }
        )
    ));
    assert!(
        tiny.rejected_reasons
            .iter()
            .any(|r| r.contains("smem layout failed")),
        "expected smem layout rejection reason, got: {:?}",
        tiny.rejected_reasons
    );
}

#[test]
fn propose_scan_frontier_for_stmt_extracts_actual_key_dim_not_val0() {
    let device = common::apple8_device_spec();
    let val_equiv = ValEquiv::default();
    let ctx = ProviderPlanContext {
        device: &device,
        val_equiv: &val_equiv,
        is_prefill: true,
        exact_precision: false,
    };

    let scan = untaped_prefix_rank1_scan(
        WyLawKind::ScalarDecayRank1Affine,
        seq_only_tape(),
        vec![],
        false,
        false,
    );
    let actual_w = ValId(42);
    let stmt = Statement::Scan {
        domain: scan.domain,
        iter_domain: scan.iter_domain.clone(),
        law: RecurrenceLaw::Rank1Affine {
            key_dim: SymExpr::Param(actual_w),
            value_dim: SymExpr::Param(actual_w),
            state_dtype: DType::F32,
            per_channel_decay: false,
            q: TensorId(1),
            k: TensorId(2),
            v: TensorId(3),
            decay: TensorId(4),
            beta: TensorId(5),
        },
        segment_reset: None,
        state_in: vec![],
        state_out: vec![],
        tape_outputs: seq_only_tape(),
        checkpoints: vec![],
        exact_floor: false,
        state_precision_target: Some(ObservableTarget::result(0)),
    };
    let op = ScheduledOpKind::Scan(scan);
    let frontier = propose_scan_frontier_for_stmt(&op, Some(&stmt), &ctx)
        .expect("propose_scan_frontier_for_stmt must succeed");
    let winner = unpriced_matrix(&frontier);
    assert!(matches!(
        winner.alternative.payload,
        seismic_schedule::planning::providers::TypedOpExecutionPayload::ScanWy(
            seismic_schedule::planning::providers::ScanWyPayload::MatrixChunkedWy(_)
        )
    ));
    assert!(
        winner.alternative.proof_obligations.iter().any(|ob| matches!(
            ob,
            ProofObligation::ExtentAtMost { expr, max_cap, .. }
                if *expr == SymExpr::Param(actual_w) && *max_cap <= 128
        )),
        "ExtentAtMost must target actual key_dim Param(ValId(42)), not placeholder ValId(0): {:?}",
        winner.alternative.proof_obligations
    );
    assert!(
        !winner.alternative.proof_obligations.iter().any(|ob| matches!(
            ob,
            ProofObligation::ExtentAtMost { expr, .. } if *expr == SymExpr::Param(ValId(0))
        )),
        "ExtentAtMost must NOT reference placeholder ValId(0): {:?}",
        winner.alternative.proof_obligations
    );
}
