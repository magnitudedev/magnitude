mod common;

use seismic_schedule::TensorBindRequirement;

use seismic_schedule::planning::providers::Extent;
use seismic_loop_ir::{SymExpr, TensorId, ValId};
use seismic_operand::{
    BackendTarget, BindRequirement, DeviceSpec, OperandFormat, StagingMode, TargetCapabilities,
};
use seismic_schedule::scratch::DerivedFenceScope;
use seismic_schedule::planning::providers::reduce_attention::{
    propose_decode_attention_frontier_for_device_spec,
    propose_fa2_prefill_frontier_for_device_spec, propose_prepared_k_norm_frontier,
    propose_progressive_readout_frontier, DecodeAttentionConfig, DecodeAttentionProblem,
    Fa2PrefillProblem, PrefillHistory, Fa2TileConfig, PreparedKNormProblem,
    ProgressiveReadoutProblem, ReadoutPlaneBinding,
};
use seismic_schedule::planning::providers::{
    canonical_structural_key, FeasibleFrontier, FrontierAlternative, ProviderAlternativeId,
    ProviderPlanContext, ReduceAttentionPayload, TypedOpExecutionPayload,
};
use seismic_schedule::planning::region_compose::{ProofObligation, ValEquiv};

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

fn apple8_caps() -> TargetCapabilities {
    TargetCapabilities::from_backend(
        BackendTarget::Metal {
            gpu_family: 8,
            has_simdgroup_matrix: true,
            has_nax_int8: false,
            has_bf16: false,
        },
        1,
    )
}

fn make_ctx<'a>(
    device: &'a DeviceSpec,
    val_equiv: &'a ValEquiv,
    is_prefill: bool,
    exact_precision: bool,
) -> ProviderPlanContext<'a> {
    ProviderPlanContext {
        device,
        val_equiv,
        is_prefill,
        exact_precision,
    }
}

/// Symbolic `W = 2 * P + S` expression (never `q.last`).
fn sym_two_p_plus_s() -> SymExpr {
    SymExpr::Add(
        Box::new(SymExpr::Mul(
            Box::new(SymExpr::Const(2)),
            Box::new(SymExpr::Param(ValId(10))),
        )),
        Box::new(SymExpr::Param(ValId(11))),
    )
}

fn extract_fa2_cfg(entry: &FrontierAlternative) -> Fa2TileConfig {
    match &entry.alternative.payload {
        TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::Fa2Prefill(cfg)) => {
            cfg.clone()
        }
        other => panic!("expected Fa2Prefill payload, got {other:?}"),
    }
}

fn extract_decode_cfg(entry: &FrontierAlternative) -> DecodeAttentionConfig {
    match &entry.alternative.payload {
        TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::DecodeSplitKv(cfg)) => {
            *cfg
        }
        other => panic!("expected DecodeSplitKv payload, got {other:?}"),
    }
}

#[test]
fn fa2_prefill_spv_interval_graph_aliasing_and_cross_target_ranking() {
    let val_equiv = ValEquiv::default();
    let problem = Fa2PrefillProblem {
        origin: "fa2_prefill_gqa4".to_string(),
        k_tensor: TensorId(10),
        v_tensor: TensorId(11),
        batch_m: Extent::exact_value(512).probe(None),
        history: PrefillHistory::Causal { last_row: Extent::exact_value(1024).probe(None) },
        num_kv_heads: Extent::exact_value(4).probe(None),
        group_heads: Extent::exact_value(4).probe(None),
        head_dim_k: Extent::exact_value(128).probe(None),
        head_dim_v: Extent::exact_value(128).probe(None),
        operand_bytes: 2,
    };

    // 1. Metal Apple8 (32 KiB TG-SRAM, dynamic_caching_union_tax = true).
    let apple8 = common::with_mma_atoms(common::apple8_device_spec(), vec![
        common::mma_atom(8, 8, 8, seismic_operand::MatrixElem::F16, 32),
    ]);
    let ctx_apple8 = make_ctx(&apple8, &val_equiv, true, false);
    let frontier_apple8 =
        propose_fa2_prefill_frontier_for_device_spec(&problem, &apple8, &ctx_apple8)
            .expect("Apple8 FA2 must build frontier");
    let (apple8_id, _) = frontier_apple8
        .select_with_continuation_cost(|_| 0.0)
        .unwrap();
    let best_apple8 = frontier_apple8.get(apple8_id);
    assert!(matches!(
        best_apple8.alternative.payload,
        TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::Fa2Prefill(_))
    ));
    assert!(
        best_apple8.local_layout.total_smem_bytes <= apple8.limits().max_smem_bytes_per_cta,
        "Apple8 SMEM must fit within 32 KiB"
    );

    // Verify all 15 FA2 MMA temps exist and `fa_spv_pv` aliases `fa_spv_s` at the exact same offset!
    let allocs = &best_apple8.local_layout.allocations;
    for expected in [
        "fa_q",
        "fa_kv",
        "fa_spv_s",
        "fa_spv_pv",
        "fa_p",
        "fa_m",
        "fa_l",
        "fa_so",
        "fa_elem",
        "fa_tag",
        "fa_vis_s",
        "fa_vis_e",
        "fa_row_ord",
        "fa_red",
    ] {
        assert!(
            allocs.iter().any(|a| a.id == expected),
            "missing FA2 temp '{expected}'"
        );
    }
    assert_eq!(
        allocs.iter().any(|a| a.id == "fa_acc"),
        extract_fa2_cfg(best_apple8).layout.resident_w > 0,
    );
    let s_alloc = allocs.iter().find(|a| a.id == "fa_spv_s").unwrap();
    let pv_alloc = allocs.iter().find(|a| a.id == "fa_spv_pv").unwrap();
    assert_eq!(
        pv_alloc.byte_offset, s_alloc.byte_offset,
        "fa_spv_pv (phase 2) must automatically alias fa_spv_s (phase 1) via solve_launch_local_layout"
    );
    assert!(
        best_apple8.derived_fences.iter().any(|f| {
            f.after_phase == 1
                && f.before_phase == 2
                && f.scope == DerivedFenceScope::Threadgroup
                && f.reason.contains("smem slot reuse")
        }),
        "aliasing fa_spv_pv onto fa_spv_s must emit Threadgroup reuse fence (1 -> 2)"
    );
    assert!(
        best_apple8
            .derived_fences
            .iter()
            .all(|f| f.scope != DerivedFenceScope::Device),
        "FA2 CTA-local layout must never emit Device fences"
    );

    // 2. Vulkan without a matrix atom needs explicit mixed-width LDS.
    let bare = common::rdna3_device_spec();
    assert!(propose_fa2_prefill_frontier_for_device_spec(
        &problem, &bare, &make_ctx(&bare, &val_equiv, true, false),
    ).is_err());
    let (id, mut caps, limits, dialect, hierarchy) = bare.into_parts();
    caps.storage.workgroup_explicit_layout_16bit = true;
    caps.storage.workgroup_16bit = true;
    caps.storage.shader_int16 = true;
    caps.storage.shader_float16 = true;
    let rdna3 = DeviceSpec::try_new(id, caps, limits, dialect, hierarchy).unwrap();
    assert!(propose_fa2_prefill_frontier_for_device_spec(
        &problem, &rdna3, &make_ctx(&rdna3, &val_equiv, true, true),
    ).is_err());
    let ctx_rdna3 = make_ctx(&rdna3, &val_equiv, true, false);
    let frontier_rdna3 =
        propose_fa2_prefill_frontier_for_device_spec(&problem, &rdna3, &ctx_rdna3)
            .expect("RDNA3 FA2 must build frontier");
    let (rdna3_id, _) = frontier_rdna3
        .select_with_continuation_cost(|_| 0.0)
        .unwrap();
    let best_rdna3 = frontier_rdna3.get(rdna3_id);
    let rdna3_cfg = extract_fa2_cfg(best_rdna3);
    assert!(
        best_rdna3.local_layout.total_smem_bytes <= rdna3.limits().max_smem_bytes_per_cta,
        "RDNA3 SMEM must fit within 64 KiB"
    );
    assert!(
        rdna3_cfg.subgroup_width() == 64 || rdna3_cfg.subgroup_width() == 32,
        "RDNA3 must pick a supported subgroup width"
    );
    for (_, entry) in frontier_rdna3.iter() {
        let cfg = extract_fa2_cfg(entry);
        let layout = cfg.layout;
        let spec = &entry.alternative.physical_spec;
        assert!(matches!(cfg.product, seismic_schedule::FlashAttentionProduct::Simt) && !cfg.uses_coopmat() && !spec.uses_matrix_unit());
        assert_eq!(layout.total_smem_bytes, spec.smem_bytes);
        assert_eq!(layout.total_smem_bytes, entry.local_layout.total_smem_bytes);
        assert_eq!(layout.fa_acc_bytes, 0);
        assert_eq!(layout.q_tile_eff, 16);
        assert_eq!(layout.kv_tile % (layout.block_threads / 4), 0);
        assert_eq!(layout.w_tile % (layout.block_threads / 4), 0);
        let blocks = 512u64 / u64::from(cfg.layout.q_tile);
        let visits = (1..=blocks).map(|i|
            (512 + i * u64::from(cfg.layout.q_tile)).div_ceil(u64::from(cfg.layout.kv_tile))
        ).sum::<u64>();
        let heads = 4 * (4 / u64::from(cfg.layout.packed_g));
        let flops = (visits * 4 * u64::from(cfg.layout.kv_tile) + visits - blocks) * heads * 16 * 128;
        assert_eq!(spec.total_flops(), flops as f64);
        assert!(spec.workgroup_traffic.is_some());
        if cfg.subgroup_width() == 32 && layout.num_subgroups == 2 && cfg.layout.kv_tile == 64 {
            assert!(spec.regs_per_thread >= 56);
        }
    }

    // At W=512 keep the historical Wave64 control's 32 live output
    // floats per lane within reach, even on a 32 KiB workgroup budget.
    let wide = Fa2PrefillProblem {
        head_dim_k: Extent::exact_value(512).probe(None),
        head_dim_v: Extent::exact_value(512).probe(None),
        ..problem.clone()
    };
    let variants = propose_fa2_prefill_frontier_for_device_spec(&wide, &rdna3, &ctx_rdna3).unwrap();
    // Reorder real candidates and oppose the register ordering with
    // diagnostic names. The timing objective and candidate set survive.
    let mut records = variants.entries().collect::<Vec<_>>();
    records.sort_by_key(|entry| entry.resources.peak_regs_per_thread);
    let mut small = records[0].clone();
    let mut large = records[records.len() - 1].clone();
    assert!(small.resources.peak_regs_per_thread < large.resources.peak_regs_per_thread);
    small.alternative.physical_spec.id = "z".into();
    large.alternative.physical_spec.id = "a".into();
    for (cost_a, cost_z, first) in [(1., 1., "z"), (1., 2., "a"), (f64::INFINITY, f64::INFINITY, "z")] {
        large.local_cost_ns = cost_a;
        small.local_cost_ns = cost_z;
        for order in [[large.clone(), small.clone()], [small.clone(), large.clone()]] {
            let all = FeasibleFrontier::from_candidates(order.into(), vec![]).unwrap();
            assert_eq!(all.len(), 2);
            assert_eq!(all.entries().next().unwrap().alternative.physical_spec.id, first);
        }
    }
    for sg in [32, 64] {
        assert!(variants.iter().any(|(_, entry)| {
            let cfg = extract_fa2_cfg(entry);
            let lay = cfg.layout;
            cfg.subgroup_width() == sg && lay.total_smem_bytes <= 32 * 1024
                && 16 * 512 / lay.block_threads == 32 && lay.w_tile == 64
        }), "no bounded register window for subgroup {sg}");
    }

    // 3. CUDA sm_86 & sm_120 (100 KiB SMEM, no dynamic_caching_union_tax).
    let sm86 = common::with_mma_atoms(common::sm86_device_spec(), vec![
        common::mma_atom(16, 8, 16, seismic_operand::MatrixElem::F16, 32),
    ]);
    let ctx_sm86 = make_ctx(&sm86, &val_equiv, true, false);
    let frontier_sm86 =
        propose_fa2_prefill_frontier_for_device_spec(&problem, &sm86, &ctx_sm86)
            .expect("CUDA sm_86 FA2 must build frontier");
    let (sm86_id, _) = frontier_sm86
        .select_with_continuation_cost(|_| 0.0)
        .unwrap();
    let best_sm86 = frontier_sm86.get(sm86_id);
    assert!(best_sm86.local_layout.total_smem_bytes <= sm86.limits().max_smem_bytes_per_cta);
    assert!(
        best_sm86.local_layout.total_smem_bytes > 16 * 1024,
        "CUDA 100 KiB SMEM must not be artificially capped by any hardcoded 16 KiB veto"
    );

    let sm120 = common::with_mma_atoms(common::sm120_device_spec(), vec![
        common::mma_atom(16, 8, 16, seismic_operand::MatrixElem::F16, 32),
    ]);
    let ctx_sm120 = make_ctx(&sm120, &val_equiv, true, false);
    let frontier_sm120 =
        propose_fa2_prefill_frontier_for_device_spec(&problem, &sm120, &ctx_sm120)
            .expect("CUDA sm_120 FA2 must build frontier");
    let (sm120_id, _) = frontier_sm120
        .select_with_continuation_cost(|_| 0.0)
        .unwrap();
    let best_sm120 = frontier_sm120.get(sm120_id);
    assert!(best_sm120.local_layout.total_smem_bytes <= sm120.limits().max_smem_bytes_per_cta);
    assert!(
        best_sm120.local_cost_ns < best_apple8.local_cost_ns,
        "sm_120 critical-path time should beat Apple8"
    );

    // 4. Wide head dim W=256 on 32 KiB Apple8 still builds via resident_w=false chunking.
    let wide_problem = Fa2PrefillProblem {
        head_dim_k: Extent::exact_value(256).probe(None),
        head_dim_v: Extent::exact_value(256).probe(None),
        ..problem
    };
    let frontier_wide =
        propose_fa2_prefill_frontier_for_device_spec(&wide_problem, &apple8, &ctx_apple8)
            .expect("Wide W=256 FA2 must build frontier on Apple8 via W-chunking");
    let (wide_id, _) = frontier_wide
        .select_with_continuation_cost(|_| 0.0)
        .unwrap();
    assert!(
        frontier_wide.get(wide_id).local_layout.total_smem_bytes
            <= apple8.limits().max_smem_bytes_per_cta
    );
}

#[test]
fn fa2_prefill_apple10_metal4_nax_fits_128_reg_budget_via_legal_mma_atom() {
    use seismic_operand::{
        DeviceSpec, DialectVersionFloor, MatrixAtomScope, MatrixAtomSpec, MatrixElem,
        MatrixLayoutTransparency, MatrixScaleSupport, PhysicalIdentity,
    };

    let val_equiv = ValEquiv::default();
    let (_, mut caps, limits, _, hierarchy) = common::apple8_device_spec().into_parts();
    assert_eq!(limits.residency.reported().unwrap().max_regs_per_thread, 128);

    // Apple10 Metal 4 NAX advertises BOTH 32x32x32 NAX (`OpaqueCooperative`)
    // AND 8x8x8 `simdgroup_matrix` (`ExplicitLaneMap`), just like `m5-pro-01`.
    let nax_32 = MatrixAtomSpec {
        m: 32,
        n: 32,
        k: 32,
        a: MatrixElem::F16,
        b: MatrixElem::F16,
        acc: MatrixElem::F32,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(32),
        scale_support: MatrixScaleSupport::None,
        layout: MatrixLayoutTransparency::OpaqueCooperative,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    };
    let sg_8 = MatrixAtomSpec {
        m: 8,
        n: 8,
        k: 8,
        a: MatrixElem::F16,
        b: MatrixElem::F16,
        acc: MatrixElem::F32,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(32),
        scale_support: MatrixScaleSupport::None,
        layout: MatrixLayoutTransparency::ExplicitLaneMap,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    };
    caps.matrix_atoms = vec![nax_32.clone(), sg_8];
    let apple10_nax = DeviceSpec::try_new(
        PhysicalIdentity::Registry(0xA10),
        caps.clone(),
        limits.clone(),
        DialectVersionFloor::MetalMsl {
            gpu_family: 10,
            msl_major: 4,
            msl_minor: 0,
        },
        hierarchy.clone(),
    )
    .expect("Apple10 Metal 4 NAX DeviceSpec");

    let ctx = make_ctx(&apple10_nax, &val_equiv, true, false);
    for problem in [
        // lfm3-1.7b-like GQA prefill (short & medium prompt, head_dim=64)
        Fa2PrefillProblem {
            origin: "lfm3_1_7b_fa2_prefill_d64".to_string(),
            k_tensor: TensorId(10),
            v_tensor: TensorId(11),
            batch_m: Extent::exact_value(16).probe(None),
            history: PrefillHistory::Causal { last_row: Extent::exact_value(128).probe(None) },
            num_kv_heads: Extent::exact_value(8).probe(None),
            group_heads: Extent::exact_value(4).probe(None),
            head_dim_k: Extent::exact_value(64).probe(None),
            head_dim_v: Extent::exact_value(64).probe(None),
            operand_bytes: 2,
        },
        // Standard head_dim=128 GQA prefill
        Fa2PrefillProblem {
            origin: "apple10_nax_fa2_prefill_d128".to_string(),
            k_tensor: TensorId(10),
            v_tensor: TensorId(11),
            batch_m: Extent::exact_value(512).probe(None),
            history: PrefillHistory::Causal { last_row: Extent::exact_value(1024).probe(None) },
            num_kv_heads: Extent::exact_value(4).probe(None),
            group_heads: Extent::exact_value(4).probe(None),
            head_dim_k: Extent::exact_value(128).probe(None),
            head_dim_v: Extent::exact_value(128).probe(None),
            operand_bytes: 2,
        },
    ] {
        let frontier = propose_fa2_prefill_frontier_for_device_spec(&problem, &apple10_nax, &ctx)
            .expect("Apple10 Metal 4 NAX FA2 prefill must find a legal candidate within 128 regs");
        let (win_id, _) = frontier.select_with_continuation_cost(|_| 0.0).unwrap();
        let best = frontier.get(win_id);
        let spec = &best.alternative.physical_spec;
        let effective_regs = spec
            .regs_per_thread
            .saturating_add(spec.union_tax_extra_regs);
        assert!(
            effective_regs <= 128,
            "{}: winning effective_regs ({effective_regs}) must fit max_regs_per_thread=128",
            problem.origin
        );
        assert!(
            best.local_layout.total_smem_bytes <= apple10_nax.limits().max_smem_bytes_per_cta,
            "{}: winning SMEM must fit 32 KiB",
            problem.origin
        );
        let cfg = extract_fa2_cfg(best);
        assert!(
            matches!(cfg.product, seismic_schedule::FlashAttentionProduct::Matrix(_)),
            "{}: Apple10 Metal 4 NAX should select an MMA FA2 candidate (8x8x8), got {:?}",
            problem.origin,
            cfg.product
        );
        assert!(
            spec.uses_matrix_unit(),
            "{}: Apple10 Metal 4 NAX winner must use hardware matrix unit",
            problem.origin
        );
    }

    // Also verify a synthetic NAX-only DeviceSpec (32x32x32 ONLY, 128 regs)
    // still produces a legal FA2 candidate within max_regs_per_thread=128.
    caps.matrix_atoms = vec![nax_32];
    let apple10_nax_only = DeviceSpec::try_new(
        PhysicalIdentity::Registry(0xA11),
        caps,
        limits,
        DialectVersionFloor::MetalMsl {
            gpu_family: 10,
            msl_major: 4,
            msl_minor: 0,
        },
        hierarchy,
    )
    .expect("Apple10 NAX-only DeviceSpec");
    let ctx_only = make_ctx(&apple10_nax_only, &val_equiv, true, false);
    let nax_only_problem = Fa2PrefillProblem {
        origin: "apple10_nax_only_d64".to_string(),
        k_tensor: TensorId(10),
        v_tensor: TensorId(11),
        batch_m: Extent::exact_value(16).probe(None),
        history: PrefillHistory::Causal { last_row: Extent::exact_value(128).probe(None) },
        num_kv_heads: Extent::exact_value(8).probe(None),
        group_heads: Extent::exact_value(4).probe(None),
        head_dim_k: Extent::exact_value(64).probe(None),
        head_dim_v: Extent::exact_value(64).probe(None),
        operand_bytes: 2,
    };
    let frontier_only =
        propose_fa2_prefill_frontier_for_device_spec(&nax_only_problem, &apple10_nax_only, &ctx_only)
            .expect("NAX-only 128-reg DeviceSpec must still find a legal FA2 candidate");
    let (win_only_id, _) = frontier_only.select_with_continuation_cost(|_| 0.0).unwrap();
    let best_only = frontier_only.get(win_only_id);
    let eff_only = best_only
        .alternative
        .physical_spec
        .regs_per_thread
        .saturating_add(best_only.alternative.physical_spec.union_tax_extra_regs);
    assert!(
        eff_only <= 128,
        "NAX-only winner effective_regs ({eff_only}) must fit 128"
    );
}

#[test]
fn decode_launches_bind_the_priced_plan_and_keep_cooperative_execution_distinct() {
    use seismic_schedule::planning::providers::reduce_attention::DecodeExecution;

    let device = common::sm86_device_spec();
    let facts = ValEquiv::default();
    let ctx = make_ctx(&device, &facts, false, false);
    let f16 = OperandFormat::from_registry_name("f16").unwrap();
    let mut problem = DecodeAttentionProblem {
        origin: "decode".into(),
        head_dim_expr: sym_two_p_plus_s(),
        head_dim: Extent::exact_value(128).probe(None),
        group_heads: Extent::exact_value(4).probe(None),
        num_kv_heads: Extent::exact_value(4).probe(None),
        kv_seq_len: Extent::exact_value(2048).probe(None),
        batch_m: Extent::exact_value(1).probe(None),
        k_format: f16.clone(),
        v_format: f16,
        k_channel_independent: true,
        v_channel_independent: true,
        k_tensor: TensorId(1),
        v_tensor: TensorId(2),
        origin_align_bytes: 16,
        origin_byte_offset: 0,
    };
    let result = propose_decode_attention_frontier_for_device_spec(&problem, &device, &ctx).unwrap();
    let mut saw_register = false;
    let mut saw_cooperative = false;
    let mut saw_direct = false;
    for (_, candidate) in result.iter() {
        let cfg = extract_decode_cfg(candidate);
        let launches = candidate.alternative.launch_payloads();
        assert_eq!(launches.len(), if cfg.uses_split_merge_launch() { 2 } else { 1 });
        match cfg.execution {
            DecodeExecution::RegisterSplit(plan) => {
                assert_eq!(plan.split_count, cfg.split_count);
                assert_eq!(plan.g_tile, cfg.g_tile);
                assert_eq!(plan.sg_width * plan.num_sg, launches[0].physical_spec.block_threads);
                assert_eq!(plan.sg_width, launches[1].physical_spec.block_threads);
                assert_eq!(plan.w_proven_within_cap, cfg.w_cap.is_some());
                assert_eq!(cfg.merge_grid_dims(4, 1, 4), [4, 1, 4]);
                saw_register |= plan.split_count > 2;
            }
            DecodeExecution::CooperativeSplit => {
                assert_eq!(cfg.merge_grid_dims(4, 1, 4), [4, 1, 1]);
                assert!(candidate.alternative.selected_planes.is_empty());
                assert!(candidate.launch_scratch.iter().all(|scratch|
                    scratch.derived_fences.is_empty() && scratch.local_temps.is_empty()));
                assert_eq!(cfg.w_cap, None);
                saw_cooperative = true;
            }
            DecodeExecution::Direct => {
                assert_eq!(cfg.split_count, 1);
                assert_eq!(candidate.internal_global_bytes, 0);
                assert!(candidate.alternative.selected_planes.is_empty());
                let expected = if cfg.num_sg == 1 { 0 } else { cfg.num_sg * 4 };
                assert_eq!(candidate.local_layout.total_smem_bytes, expected);
                assert_eq!(candidate.derived_fences.is_empty(), expected == 0);
                saw_direct = true;
            }
        }
    }
    assert!(saw_register && saw_cooperative && saw_direct);
    for len in [0, 1] {
        problem.kv_seq_len = Extent::exact_value(len as u64).probe(None);
        let tiny = propose_decode_attention_frontier_for_device_spec(&problem, &device, &ctx).unwrap();
        for (_, entry) in tiny.iter() {
            let cfg = extract_decode_cfg(entry);
            assert_eq!(cfg.execution, DecodeExecution::Direct);
            let alt = &entry.alternative;
            assert_eq!(alt.launch_payloads().len(), 1);
            assert!(alt.selected_planes.is_empty());
            assert!(cfg.register_plan().is_none());
            if len == 0 {
                assert_eq!(alt.physical_spec.total_flops(), 0.0);
                assert!(alt.physical_spec.global_bytes > 0);
                assert!(entry.local_layout.allocations.iter().all(|a|
                    a.id != "decode_k_smem" && a.id != "decode_v_smem"));
                assert!(!alt.proof_obligations.iter().any(|ob|
                    matches!(ob, ProofObligation::AlignedOrigin { .. })));
                assert!(alt.proof_obligations.iter().any(|ob|
                    matches!(ob, ProofObligation::DimEqual { rhs: SymExpr::Const(128), .. })));
            }
        }
    }
    problem.kv_seq_len = Extent::unbounded().probe(Some(0));
    let forecast = propose_decode_attention_frontier_for_device_spec(&problem, &device, &ctx).unwrap();
    assert!(!forecast.cuts.is_empty());
    for entry in forecast.entries() {
        let expected = if extract_decode_cfg(entry).register_plan().is_some() { 2 } else { 0 };
        assert_eq!(entry.alternative.selected_planes.len(), expected);
    }
    problem.kv_seq_len = Extent::exact_value(5).probe(None);
    let short = propose_decode_attention_frontier_for_device_spec(&problem, &device, &ctx).unwrap();
    let mut counts = std::collections::BTreeSet::new();
    let mut partial_g = false;
    for candidate in short.entries() {
        let cfg = extract_decode_cfg(candidate);
        counts.insert(cfg.split_count);
        let spec = &candidate.alternative.physical_spec;
        assert_eq!(spec.total_flops(), 4.0 * 5.0 * 4.0 * 4.0 * 128.0);
        if let DecodeExecution::RegisterSplit(plan) = cfg.execution {
            if cfg.g_tile == 3 && plan.num_sg == 2 && cfg.split_count == 3 {
                // G=4 runs two groups but flushes four heads. The last
                // split has one token and no fictitious second token.
                assert_eq!(spec.dynamic_barriers_per_cta, seismic_schedule::planner::EventDemand::Exact(u64::from(8 + 2 + 8 * plan.merge_passes)));
                let p_bytes = 4 * 4 * 3 * (128 + 2) * 4;
                let kv = 5 * 4 * 2 * 128 * 2 * 2;
                let q = 4 * 4 * 128 * 2;
                assert_eq!(spec.global_bytes, kv + 2 * q + 2 * p_bytes);
                assert_eq!(spec.repeated_read_bytes, 2 * q);
                partial_g = true;
            }
        }
    }
    assert_eq!(counts.into_iter().collect::<Vec<_>>(), [1, 2, 3, 5]);
    assert!(partial_g);
    let exact = make_ctx(&device, &facts, false, true);
    let serial = propose_decode_attention_frontier_for_device_spec(&problem, &device, &exact).unwrap();
    assert!(serial.entries().all(|entry| extract_decode_cfg(entry).execution == DecodeExecution::Direct));

}

#[test]
fn shape_class_uses_row_width_for_kv_proofs_even_under_the_same_cap() {
    use seismic_operand::address::LiveByteBound;

    let val_equiv = ValEquiv::default();
    let profile = common::sm86_device_spec();
    let ctx = make_ctx(&profile, &val_equiv, false, false);
    let f16 = OperandFormat::from_registry_name("f16").unwrap();
    for width in [
        Extent::exact_value(96).probe(None),
        Extent::exact_value(97).probe(None),
        Extent::unbounded().probe(Some(96)),
        Extent::exact_value(1024).probe(None),
    ] {
        let problem = DecodeAttentionProblem {
            origin: "decode_width".into(),
            head_dim_expr: sym_two_p_plus_s(),
            head_dim: width,
            group_heads: Extent::exact_value(4).probe(None),
            num_kv_heads: Extent::exact_value(4).probe(None),
            kv_seq_len: Extent::exact_value(2048).probe(None),
            batch_m: Extent::exact_value(1).probe(None),
            k_format: f16.clone(),
            v_format: f16.clone(),
            k_channel_independent: true,
            v_channel_independent: true,
            k_tensor: TensorId(1),
            v_tensor: TensorId(2),
            origin_align_bytes: 16,
            origin_byte_offset: 0,
        };
        let frontier = propose_decode_attention_frontier_for_device_spec(&problem, &profile, &ctx)
            .expect("legal staged decode");
        let mut saw_direct = false;
        for r in frontier.entries() {
            let cfg = extract_decode_cfg(r);
            let guard = &r.alternative.eligibility;
            assert!(!guard.admits(0) && guard.admits(width.point()));
            if width.extent().exact().is_none() || width.extent().exact() == Some(1024) {
                assert_eq!(cfg.w_cap, None);
                assert_eq!(guard.max_extent, None);
            }
            let bound_width = r.alternative.proof_obligations.iter().find_map(|ob| match ob {
                ProofObligation::DimEqual { lhs, rhs: SymExpr::Const(w), .. }
                    if lhs == &problem.head_dim_expr => Some(*w as u64),
                _ => None,
            });
            assert_eq!(bound_width, width.extent().exact());
            if cfg.register_plan().is_none() {
                assert!(r.alternative.selected_planes.is_empty());
                continue;
            }
            assert_eq!(r.alternative.selected_planes.len(), 2);
            for plane in &r.alternative.selected_planes {
                let bound = width.extent().exact()
                    .map_or(LiveByteBound::Dynamic, |w| LiveByteBound::Known(2 * w));
                assert_eq!(plane.per_access_live_bound, bound);
                if plane.selected_candidate.staging == StagingMode::DirectLaneRegister {
                    assert_eq!(width.extent().exact(), Some(96));
                    saw_direct = true;
                }
            }
        }
        assert_eq!(saw_direct, width.extent().exact() == Some(96));
    }
}

#[test]
fn decode_split_kv_dense_f16_w128_g4_and_w256_g8_with_shape_classes_and_sym_bound() {
    let val_equiv = ValEquiv::default();
    let f16 = OperandFormat::from_registry_name("f16").expect("f16 format");
    let w_expr = sym_two_p_plus_s();

    for &(w_dim, g_heads) in &[(64u64, 4u32), (128, 4), (256, 8)] {
        let problem = DecodeAttentionProblem {
            origin: format!("decode_f16_w{w_dim}_g{g_heads}"),
            head_dim_expr: w_expr.clone(),
            head_dim: Extent::exact_value(w_dim as u64).probe(None),
            group_heads: Extent::exact_value(g_heads as u64).probe(None),
            num_kv_heads: Extent::exact_value(4).probe(None),
            kv_seq_len: Extent::exact_value(2048).probe(None),
            batch_m: Extent::exact_value(1).probe(None),
            k_format: f16.clone(),
            v_format: f16.clone(),
            k_channel_independent: true,
            v_channel_independent: true,
            k_tensor: TensorId(1),
            v_tensor: TensorId(2),
            origin_align_bytes: 16,
            origin_byte_offset: 0,
        };

        for profile in [common::apple8_device_spec(), common::sm86_device_spec()] {
            let ctx = make_ctx(&profile, &val_equiv, false, false);
            let plan =
                propose_decode_attention_frontier_for_device_spec(&problem, &profile, &ctx)
                    .expect("dense F16 decode attention must build frontier");
            let best = plan.entries().find(|candidate| {
                let cfg = extract_decode_cfg(candidate);
                cfg.w_cap == Some(w_dim as u32) && cfg.split_count == 3
            }).expect("bounded register split");
            let cfg = extract_decode_cfg(best);

            assert!(cfg.register_plan().unwrap().direct_kv_regs);
            assert!(!best.launch_scratch[0].derived_fences.iter()
                .any(|f| f.scope == seismic_schedule::scratch::DerivedFenceScope::Subgroup));
            assert!(
                best.launch_scratch[0].layout.allocation("ad_v").is_none(),
                "DirectLaneRegister must allocate zero KV SMEM staging buffers"
            );

            // Verify explicit per-launch payloads for split-KV Partial + Merge!
            let launches = best.alternative.launch_payloads();
            if cfg.uses_split_merge_launch() {
                assert_eq!(launches.len(), 2, "split-KV must emit 2 explicit launches");
                assert_eq!(launches[0].launch_index, 0);
                assert_eq!(launches[1].launch_index, 1);
                assert_eq!(launches[1].physical_spec.smem_bytes, w_dim as u32 * 4 + 32);
                assert_eq!(best.launch_scratch[1].layout.len_of("adm_acc"), w_dim as u32 * 4);
            } else {
                assert_eq!(launches.len(), 1);
            }

            assert!(plan.entries().all(|r| r.alternative.eligibility.admits(w_dim)));
            // Whenever a bounded w_cap specialization is selected, ProofObligation::ExtentAtMost
            // MUST reference the exact `W = 2P + S` SymExpr (never `q.last`).
            if let Some(cap) = cfg.w_cap {
                assert!(
                    best.alternative.proof_obligations.iter().any(|ob| matches!(
                        ob,
                        ProofObligation::ExtentAtMost { expr, max_cap, .. }
                            if *expr == w_expr && *max_cap == u64::from(cap)
                    )),
                    "bounded w_cap={cap} must emit ProofObligation::ExtentAtMost against W = 2P + S"
                );
            }
        }
    }
}

#[test]
fn decode_split_kv_affine_k8_v4_direct_lane_vs_smem_tile_fallback() {
    let val_equiv = ValEquiv::default();
    let apple8 = common::apple8_device_spec();
    let ctx = make_ctx(&apple8, &val_equiv, false, false);
    let k8 = OperandFormat::from_registry_name("AffineK8").expect("AffineK8 format");
    let v4 = OperandFormat::from_registry_name("AffineV4").expect("AffineV4 format");
    let w_expr = sym_two_p_plus_s();

    // 1. Channel-independent AffineK8/AffineV4 -> DirectLaneRegister (0 KV SMEM, 0 inner barriers).
    let direct_problem = DecodeAttentionProblem {
        origin: "decode_affine_k8v4_direct".to_string(),
        head_dim_expr: w_expr.clone(),
        head_dim: Extent::exact_value(128).probe(None),
        group_heads: Extent::exact_value(4).probe(None),
        num_kv_heads: Extent::exact_value(4).probe(None),
        kv_seq_len: Extent::exact_value(4096).probe(None),
        batch_m: Extent::exact_value(1).probe(None),
        k_format: k8.clone(),
        v_format: v4.clone(),
        k_channel_independent: true,
        v_channel_independent: true,
        k_tensor: TensorId(10),
        v_tensor: TensorId(11),
        origin_align_bytes: 16,
        origin_byte_offset: 0,
    };
    let direct_plan =
        propose_decode_attention_frontier_for_device_spec(&direct_problem, &apple8, &ctx)
            .expect("channel-independent AffineK8V4 must build frontier");
    let direct_best = direct_plan.entries().find(|candidate| {
        let cfg = extract_decode_cfg(candidate);
        cfg.w_cap == Some(128) && cfg.split_count == 3
    }).expect("bounded register split");
    let direct_cfg = extract_decode_cfg(direct_best);
    assert!(direct_cfg.register_plan().unwrap().direct_kv_regs);
    assert!(!direct_best.launch_scratch[0].derived_fences.iter()
        .any(|f| f.scope == seismic_schedule::scratch::DerivedFenceScope::Subgroup));
    // 2 planes for K (codes + coeffs) + 2 planes for V (codes + coeffs) = 4 selected planes.
    assert_eq!(direct_best.alternative.selected_planes.len(), 4);
    for (tensor, planes) in [direct_problem.k_tensor, direct_problem.v_tensor]
        .into_iter()
        .zip(direct_best.alternative.selected_planes.chunks_exact(2))
    {
        for (index, plan) in planes.iter().enumerate() {
            assert_eq!(plan.plane_index, index as u8);
            let align_bytes = u32::from(plan.selected_candidate.width_bytes);
            if align_bytes > 1 {
                assert!(direct_best.alternative.bind_requirements.contains(&TensorBindRequirement {
                    tensor,
                    requirement: BindRequirement::AlignedStride { plane_index: index as u8, align_bytes },
                }));
            }
        }
    }
    assert!(
        direct_best.launch_scratch[0].layout.allocation("ad_v").is_none(),
        "DirectLaneRegister AffineK8V4 must use zero KV SMEM staging"
    );

    // 2. Channel-dependent AffineK8/AffineV4 -> SmemTile fallback via solve_launch_local_layout.
    let smem_problem = DecodeAttentionProblem {
        origin: "decode_affine_k8v4_smem_fallback".to_string(),
        k_channel_independent: false,
        v_channel_independent: false,
        ..direct_problem
    };
    let smem_plan =
        propose_decode_attention_frontier_for_device_spec(&smem_problem, &apple8, &ctx)
            .expect("channel-dependent AffineK8V4 must fall back to SmemTile");
    let smem_best = smem_plan.entries().find(|candidate| {
        let cfg = extract_decode_cfg(candidate);
        cfg.w_cap == Some(128) && cfg.split_count == 3 && cfg.num_sg == 2
    }).expect("staged register split");
    let smem_cfg = extract_decode_cfg(smem_best);
    assert!(!smem_cfg.register_plan().unwrap().direct_kv_regs);
    use seismic_schedule::planner::EventDemand;
    assert_eq!(direct_best.alternative.physical_spec.instruction_demand.subgroup_barriers, EventDemand::Exact(0));
    assert_eq!(smem_best.alternative.physical_spec.instruction_demand.subgroup_barriers,
        EventDemand::Exact(2 * 683 * 4u64.div_ceil(u64::from(smem_cfg.g_tile))));
    let edges: Vec<_> = smem_best.launch_scratch[0].derived_fences.iter()
        .filter(|f| f.scope == seismic_schedule::scratch::DerivedFenceScope::Subgroup)
        .map(|f| (f.after_phase, f.before_phase)).collect();
    assert!(edges.contains(&(2, 3)) && edges.contains(&(3, 2)),
        "staged tokens must be published and released before reuse");
    let k_smem = smem_best
        .local_layout
        .allocations
        .iter()
        .find(|a| a.id == "ad_k")
        .expect("SmemTile fallback must allocate ad_k");
    let v_smem = smem_best
        .local_layout
        .allocations
        .iter()
        .find(|a| a.id == "ad_v")
        .expect("SmemTile fallback must allocate ad_v");
    assert_eq!(k_smem.byte_len, 2 * 128 * 4);
    assert_eq!(v_smem.byte_len, 2 * 128 * 4);
    assert_ne!(k_smem.byte_offset, v_smem.byte_offset,
        "K and V occupy simultaneous per-subgroup f32 staging buffers");
    let partial = &smem_best.launch_scratch[0].layout;
    // Each subgroup publishes its (max, sum) pair and owns one additional
    // F32 word for the cooperative CTA reduction in this same launch.
    let stats = partial.allocation("ad_wml").expect("cross-subgroup statistics");
    let words = partial.allocation(seismic_schedule::scratch::CTA_REDUCE_PARTIALS)
        .expect("cooperative reduction partials");
    assert_eq!(stats.byte_len, 2 * 8);
    assert_eq!(words.byte_len, 2 * 4);
    let expected = 2 * 2 * 128 * 4 + stats.byte_len + words.byte_len;
    assert_eq!(partial.total_smem_bytes, expected);
    assert_eq!(smem_best.local_layout.total_smem_bytes, expected);
    assert_eq!(smem_best.alternative.physical_spec.smem_bytes, expected);
}

#[test]
fn prepared_k_normed_cta_smem_threadgroup_fence_and_zero_device_barriers() {
    let val_equiv = ValEquiv::default();
    let apple8 = common::apple8_device_spec();
    let ctx = make_ctx(&apple8, &val_equiv, false, false);
    let w_expr = sym_two_p_plus_s();

    let problem = PreparedKNormProblem {
        origin: "prepared_k#0".to_string(),
        head_dim_expr: w_expr.clone(),
        head_dim_max_cap: 128,
        num_kv_heads: 4,
        batch_m: 1,
        operand_bytes: 2,
    };

    let frontier = propose_prepared_k_norm_frontier(&problem, &ctx)
        .expect("#0 prepared_k normed must build frontier in CTA SMEM");
    let (best_id, _) = frontier.select_with_continuation_cost(|_| 0.0).unwrap();
    let best = frontier.get(best_id);
    let (normed_smem_offset, normed_smem_bytes) = match &best.alternative.payload {
        TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::PreparedKNorm {
            normed_smem_offset,
            normed_smem_bytes,
            ..
        }) => (*normed_smem_offset, *normed_smem_bytes),
        other => panic!("expected PreparedKNorm payload, got {other:?}"),
    };
    assert_eq!(normed_smem_bytes, 128 * 4);
    assert_eq!(normed_smem_offset % 16, 0);
    assert!(
        best.derived_fences
            .iter()
            .any(|f| f.scope == DerivedFenceScope::Threadgroup),
        "#0 prepared_k must derive a Threadgroup fence between RMS reduce and normed consumer"
    );
    assert!(
        best.derived_fences
            .iter()
            .all(|f| f.scope != DerivedFenceScope::Device),
        "#0 prepared_k must emit ZERO Device (mem_device) barriers"
    );
    assert!(
        best.alternative.proof_obligations.iter().any(|ob| matches!(
            ob,
            ProofObligation::ExtentAtMost { expr, max_cap: 128, .. } if *expr == w_expr
        )),
        "#0 prepared_k must emit ProofObligation::ExtentAtMost against exact SymExpr W"
    );
}

#[test]
fn progressive_readout_p3_p1_offset_padded_pitch_and_exact_mode() {
    let val_equiv = ValEquiv::default();
    let apple8 = common::apple8_device_spec();
    let apple8_c = apple8_caps();
    let ctx_std = make_ctx(&apple8, &val_equiv, false, false);
    let ctx_exact = make_ctx(&apple8, &val_equiv, false, true);

    let base_problem = ProgressiveReadoutProblem {
        origin: "progressive_readout".to_string(),
        vocab_rows: 32_000,
        batch_rows: 1,
        feature_dim: 2048, // G = 64 groups of 32
        p_planes: 3,
        top: ReadoutPlaneBinding::aligned_contiguous(TensorId(20)),
        bit3: Some(ReadoutPlaneBinding::aligned_contiguous(TensorId(21))),
        scales: ReadoutPlaneBinding::aligned_contiguous(TensorId(22)),
        features: ReadoutPlaneBinding::aligned_contiguous(TensorId(23)),
    };

    // 1. P=3 aligned contiguous: top=16B (uint4), bit3=4B, scales=2B, features=16B.
    let plan_p3 = propose_progressive_readout_frontier(&base_problem, &apple8_c, &ctx_std)
        .expect("P=3 readout must build frontier");
    let (p3_id, _) = plan_p3.frontier.select_with_continuation_cost(|_| 0.0).unwrap();
    let best_p3 = plan_p3.frontier.get(p3_id);
    assert_eq!(plan_p3.top_plan.selected_candidate.width_bytes, 16);
    assert_eq!(
        plan_p3.bit3_plan.as_ref().unwrap().selected_candidate.width_bytes,
        4
    );
    assert_eq!(plan_p3.scales_plan.selected_candidate.width_bytes, 2);
    assert_eq!(plan_p3.features_plan.selected_candidate.width_bytes, 16);
    assert!(!plan_p3.preserves_exact_order);
    for (tensor, align_bytes) in [(TensorId(21), 4), (TensorId(22), 2), (TensorId(23), 16)] {
        assert!(best_p3.alternative.bind_requirements.contains(&TensorBindRequirement {
            tensor,
            requirement: BindRequirement::AlignedStride { plane_index: 0, align_bytes },
        }));
    }
    assert!(best_p3
        .alternative
        .bind_requirements
        .contains(&TensorBindRequirement {
            tensor: TensorId(20),
            requirement: BindRequirement::AlignedStride { plane_index: 0, align_bytes: 16 },
        }));
    assert!(best_p3
        .alternative
        .proof_obligations
        .contains(&ProofObligation::AlignedOrigin {
            origin: "progressive_readout".to_string(),
            tensor: TensorId(20),
            align_bytes: 16,
        }));

    // 2. P=1 aligned contiguous: top=8B (uint2).
    let p1_problem = ProgressiveReadoutProblem {
        p_planes: 1,
        ..base_problem.clone()
    };
    let plan_p1 = propose_progressive_readout_frontier(&p1_problem, &apple8_c, &ctx_std)
        .expect("P=1 readout must build frontier");
    let (p1_id, _) = plan_p1.frontier.select_with_continuation_cost(|_| 0.0).unwrap();
    let best_p1 = plan_p1.frontier.get(p1_id);
    assert_eq!(plan_p1.top_plan.selected_candidate.width_bytes, 8);
    assert!(best_p1
        .alternative
        .bind_requirements
        .contains(&TensorBindRequirement {
            tensor: TensorId(20),
            requirement: BindRequirement::AlignedStride { plane_index: 0, align_bytes: 8 },
        }));
    assert!(best_p1
        .alternative
        .proof_obligations
        .contains(&ProofObligation::AlignedOrigin {
            origin: "progressive_readout".to_string(),
            tensor: TensorId(20),
            align_bytes: 8,
        }));

    // 3. Offset origin (origin_byte_offset = 4) on top P=3: downgrades cleanly to 4B.
    let mut offset_problem = base_problem.clone();
    offset_problem.top.origin_byte_offset = 4;
    let plan_offset = propose_progressive_readout_frontier(&offset_problem, &apple8_c, &ctx_std)
        .expect("offset readout must build frontier");
    let (off_id, _) = plan_offset
        .frontier
        .select_with_continuation_cost(|_| 0.0)
        .unwrap();
    assert_eq!(plan_offset.top_plan.selected_candidate.width_bytes, 4);
    assert!(plan_offset
        .frontier
        .get(off_id)
        .alternative
        .bind_requirements
        .contains(&TensorBindRequirement {
            tensor: TensorId(20),
            requirement: BindRequirement::AlignedStride { plane_index: 0, align_bytes: 4 },
        }));

    // 4. Padded pitch (`[5*G, 5, 1]` on top P=3 => 20B group stride => 4B pitch alignment):
    //    downgrades cleanly to 4B without reading across padding!
    let mut padded_problem = base_problem.clone();
    let g = padded_problem.feature_dim / 32;
    padded_problem.top.element_strides = Some(vec![5 * g, 5, 1]);
    let plan_padded = propose_progressive_readout_frontier(&padded_problem, &apple8_c, &ctx_std)
        .expect("padded-pitch readout must build frontier");
    let (pad_id, _) = plan_padded
        .frontier
        .select_with_continuation_cost(|_| 0.0)
        .unwrap();
    assert_eq!(plan_padded.top_plan.selected_candidate.width_bytes, 4);
    assert!(plan_padded
        .frontier
        .get(pad_id)
        .alternative
        .proof_obligations
        .contains(&ProofObligation::AlignedOrigin {
            origin: "progressive_readout".to_string(),
            tensor: TensorId(20),
            align_bytes: 4,
        }));

    // 5. Exact mode preserved untouched: exact serial order, single subgroup, exact proofs.
    let plan_exact = propose_progressive_readout_frontier(&base_problem, &apple8_c, &ctx_exact)
        .expect("Exact-mode readout must build frontier");
    assert!(plan_exact.preserves_exact_order);
    let (exact_id, _) = plan_exact
        .frontier
        .select_with_continuation_cost(|_| 0.0)
        .unwrap();
    let (exact_block_threads, exact_sg_width) = match &plan_exact
        .frontier
        .get(exact_id)
        .alternative
        .payload
    {
        TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::ProgressiveReadout {
            block_threads,
            subgroup_width,
            ..
        }) => (*block_threads, *subgroup_width),
        other => panic!("expected ProgressiveReadout payload, got {other:?}"),
    };
    assert_eq!(exact_block_threads, exact_sg_width);
    assert_eq!(plan_exact.top_plan.selected_candidate.width_bytes, 16);
}

#[test]
fn fa2_single_owner_committed_layout_matches_emitted_plan_and_forbids_budget_inflation() {
    use seismic_loop_ir::compute::to_loop_ir::{FlashAttentionQSource, LoweredFlashAttentionTiledMeta};
    use seismic_loop_ir::compute::{EntryInstanceId, SoftmaxHomomorphism, SourceOrigin};
    use seismic_loop_ir::{AxisId, StmtId, TensorId, ValId, WorkDomainId};
    use seismic_operand::recipe::{
        MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency, MatrixScaleSupport,
    };
    use seismic_operand::{
        DeviceCapabilities, DeviceSpec, DialectVersionFloor, HardExecutionLimits,
        MemoryBackingKind, OnChipHierarchySpec, PhysicalIdentity,
    };
    use seismic_schedule::planning::providers::LaunchPayloadSpec;
    use seismic_schedule::{DispatchGrid, FlashAttentionMmaPlan, ResolvedLaunchPayload};

    let mma_16x8x16 = MatrixAtomSpec {
        scope: MatrixAtomScope::Subgroup,
        layout: MatrixLayoutTransparency::OpaqueCooperative,
        m: 16,
        n: 8,
        k: 16,
        a: MatrixElem::F16,
        b: MatrixElem::F16,
        acc: MatrixElem::F32,
        scale_support: MatrixScaleSupport::None,
        required_subgroup_size: Some(32),
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    };

    let build_mma_device = |cta_smem: u32, sm_smem: u32| -> DeviceSpec {
        let base = common::sm86_device_spec();
        let mut caps: DeviceCapabilities = base.capabilities().clone();
        caps.matrix_atoms = vec![mma_16x8x16.clone()];
        let mut limits: HardExecutionLimits = base.limits().clone();
        limits.max_smem_bytes_per_cta = cta_smem;
        limits.max_static_smem_bytes_per_cta = cta_smem;
        let mut hierarchy: OnChipHierarchySpec = base.hierarchy().clone();
        for level in &mut hierarchy.memory_levels {
            if level.role == seismic_operand::MemoryLevelRole::Workgroup {
                level.capacity_bytes = Some(sm_smem as u64);
                level.backing = MemoryBackingKind::Dedicated;
            }
        }
        DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0xFA; 16]),
            caps,
            limits,
            DialectVersionFloor::CudaPtx {
                sm_arch: 86,
                ptx_major: 8,
                ptx_minor: 0,
            },
            hierarchy,
        )
        .expect("MMA DeviceSpec must be valid")
    };

    let problem = Fa2PrefillProblem {
        origin: "fa2_single_owner_gqa4".to_string(),
        k_tensor: TensorId(10),
        v_tensor: TensorId(11),
        batch_m: Extent::exact_value(128).probe(None),
        history: PrefillHistory::Causal { last_row: Extent::exact_value(512).probe(None) },
        num_kv_heads: Extent::exact_value(4).probe(None),
        group_heads: Extent::exact_value(4).probe(None),
        head_dim_k: Extent::exact_value(128).probe(None),
        head_dim_v: Extent::exact_value(128).probe(None),
        operand_bytes: 2,
    };

    let val_equiv = ValEquiv::default();
    let device = build_mma_device(100 * 1024, 100 * 1024);
    let ctx = make_ctx(&device, &val_equiv, true, false);
    let frontier = propose_fa2_prefill_frontier_for_device_spec(&problem, &device, &ctx)
        .expect("MMA FA2 frontier must succeed");

    // Every emitted candidate must carry a concrete committed `mma_layout` whose
    // `total_smem_bytes` matches `local_layout.total_smem_bytes` and `physical_spec.smem_bytes`.
    let mut g1_entry: Option<&FrontierAlternative> = None;
    let mut g_packed_entry: Option<&FrontierAlternative> = None;
    for (_, entry) in frontier.iter() {
        let cfg = extract_fa2_cfg(entry);
        let lay = cfg.layout;
        assert_eq!(
            lay.total_smem_bytes, entry.local_layout.total_smem_bytes,
            "committed mma_layout SMEM must match solved local_layout SMEM identically"
        );
        assert_eq!(
            lay.total_smem_bytes, entry.alternative.physical_spec.smem_bytes,
            "committed mma_layout SMEM must match priced physical_spec.smem_bytes identically"
        );
        assert_eq!(lay.block_threads, entry.alternative.physical_spec.block_threads);
        assert_eq!(cfg.subgroup_width(), entry.alternative.physical_spec.subgroup_width);
        if cfg.layout.packed_g == 1 && g1_entry.is_none() {
            g1_entry = Some(entry);
        }
        if cfg.layout.packed_g > 1 && g_packed_entry.is_none() {
            g_packed_entry = Some(entry);
        }
    }

    let g1 = g1_entry.expect("frontier must contain a packed_g=1 eligible config");
    let gp = g_packed_entry.expect("frontier must contain a non-default packed_g>1 eligible config");

    let make_meta = |q_tile: u32, kv_tile: u32| LoweredFlashAttentionTiledMeta {
        source_origin: SourceOrigin {
            entry_instance: EntryInstanceId(0),
            stmt_id: StmtId(0),
        },
        reduce_domain: WorkDomainId(0),
        q_blk_axis: AxisId(0),
        kv_axis: AxisId(1),
        q_off_axis: AxisId(3),
        row_axis: AxisId(4),
        g_axis: Some(AxisId(2)),
        m_extent: SymExpr::Const(128),
        kv_extent: SymExpr::Const(512),
        g_extent: SymExpr::Const(4),
        w_extent: SymExpr::Const(128),
        q_tile,
        kv_tile,
        homomorphism: SoftmaxHomomorphism::Exp,
        m_tile: TensorId(10),
        l_tile: TensorId(11),
        acc_tid: TensorId(12),
        q_source: FlashAttentionQSource::PromotedScratch(TensorId(0)),
        k_vec_tid: TensorId(1),
        v_vec_tid: TensorId(2),
        outer_par_for_sid: StmtId(0),
        prologue_for_sid: StmtId(1),
        kv_blk_for_sid: StmtId(2),
        epilogue_for_sid: StmtId(3),
        kv_lookup_and_decode_stmts: Vec::new(),
        total_len_val: ValId(0),
        kv_ord_val: ValId(1),
        kv_elem_val: ValId(2),
        kv_tag_val: None,
        row: ValId(3),
        row_ord_val: None,
        dot_stmt_id: StmtId(4),
        dot_val: ValId(4),
        score_body_stmts: Vec::new(),
        score_val: ValId(5),
        span_cursor_tid: None,
        chained: None,
    };

    // For BOTH eligible configs (packed_g=1 AND non-default packed_g>1), constructing
    // `FlashAttentionMmaPlan::from_committed_layout` and attaching via
    // `with_flash_attention_mma` MUST preserve the winning config's exact geometry,
    // `packed_g`, residency, and SMEM bytes without re-searching or inflating budget.
    for entry in [g1, gp] {
        let cfg = extract_fa2_cfg(entry);
        let committed = cfg.layout;
        let meta = make_meta(cfg.layout.q_tile, cfg.layout.kv_tile);
        let plan = FlashAttentionMmaPlan::from_committed_layout(
            cfg.product.clone(),
            cfg.subgroup_width(),
            committed,
            meta,
            device.limits().max_smem_bytes_per_cta,
        )
        .expect("from_committed_layout must accept winning config");

        assert_eq!(plan.layout.packed_g, cfg.layout.packed_g);
        assert_eq!(plan.layout, committed);

        let lp = LaunchPayloadSpec {
            launch_index: 0,
            phases: entry.alternative.phases.clone(),
            physical_spec: entry.alternative.physical_spec.clone(),
        };
        let resolved = ResolvedLaunchPayload::from_owned(
            entry.alternative.clone(),
            lp,
            entry.local_layout.clone(),
            entry.derived_fences.clone(),
            DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
        )
        .with_flash_attention_mma(plan.clone())
        .expect("with_flash_attention_mma must accept matching committed plan");

        assert_eq!(resolved.budget.smem_bytes, committed.total_smem_bytes);
        assert_eq!(resolved.local_layout.total_smem_bytes, committed.total_smem_bytes);
        assert_eq!(
            resolved.flash_attention_mma.as_ref().expect("attached plan").layout,
            committed
        );
    }

    // Negative witness: `with_flash_attention_mma` MUST reject a plan whose SMEM
    // exceeds the winning launch's solved budget instead of silently inflating via `max`.
    let g1_cfg = extract_fa2_cfg(g1);
    let gp_cfg = extract_fa2_cfg(gp);
    let (smaller_entry, larger_entry) = if g1_cfg.layout.total_smem_bytes
        < gp_cfg.layout.total_smem_bytes
    {
        (g1, gp)
    } else {
        (gp, g1)
    };
    let larger_cfg = extract_fa2_cfg(larger_entry);
    let larger_lay = larger_cfg.layout;
    let smaller_lay = extract_fa2_cfg(smaller_entry).layout;
    if larger_lay.total_smem_bytes > smaller_lay.total_smem_bytes {
        let mismatched_plan = FlashAttentionMmaPlan::from_committed_layout(
            larger_cfg.product.clone(),
            larger_cfg.subgroup_width(),
            larger_lay,
            make_meta(larger_cfg.layout.q_tile, larger_cfg.layout.kv_tile),
            device.limits().max_smem_bytes_per_cta,
        )
        .expect("larger plan valid on its own");
        let lp = LaunchPayloadSpec {
            launch_index: 0,
            phases: smaller_entry.alternative.phases.clone(),
            physical_spec: smaller_entry.alternative.physical_spec.clone(),
        };
        let err = ResolvedLaunchPayload::from_owned(
            smaller_entry.alternative.clone(),
            lp,
            smaller_entry.local_layout.clone(),
            smaller_entry.derived_fences.clone(),
            DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
        )
        .with_flash_attention_mma(mismatched_plan)
        .expect_err("with_flash_attention_mma must refuse silent budget inflation");
        assert!(
            err.contains("exceeds") || err.contains("mismatches"),
            "unexpected error: {err}"
        );
    }
}
