use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::types::DType;
use seismic_loop_ir::{
    AxisId, Block, ControlScopeId, PureExpr, Stmt, StmtId, SymExpr, TensorId, ValId, WorkDomainId,
};
use seismic_operand::{MmaElem, MmaSpec};
use seismic_schedule::{
    attention_pipe_balance_policy, detect_fixed_point_micro_loop, partition_and_fuse_stages,
    schedule_fixed_point_micro_loop, select_recurrence_strategy, ExecutionMapping,
    FixedPointMicroLoopSpec, FusionRejectReason, FusionRule, FusionStage, MicroLoopResidency,
    NormAxis, RecurrenceAlgebra, RecurrenceProblem, RecurrenceStrategy, ResultEdge,
    ScatterDisjointness, ScheduledNode, ScheduledNodeKind, SoftmaxExp2Strategy, StageAccess,
    TargetContext, TargetPhysics, ValueResidency, SM120_NVFP4_MMA,
};

const BF16_MMA_16X8X16: MmaSpec = MmaSpec {
    m: 16,
    n: 8,
    k: 16,
    a: MmaElem::BF16,
    b: MmaElem::BF16,
    acc: MmaElem::F32,
    block_scaled: false,
};

const WMMA_16X16X16_FP16: MmaSpec = MmaSpec {
    m: 16,
    n: 16,
    k: 16,
    a: MmaElem::F16,
    b: MmaElem::F16,
    acc: MmaElem::F32,
    block_scaled: false,
};

const NAX_16X16X16_F16: MmaSpec = MmaSpec {
    m: 16,
    n: 16,
    k: 16,
    a: MmaElem::F16,
    b: MmaElem::F16,
    acc: MmaElem::F32,
    block_scaled: false,
};

// ---- Pure Physical Target Profiles (Zero SKU-Name Checks) ----

fn sm120_rtx5090_profile(name: &str, operand_bytes: u32, tc_fma_per_clk: f64, tc_tflops: f64) -> (TargetContext, TargetPhysics) {
    let target = TargetContext {
        name: name.to_string(),
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 16,
        max_smem_bytes_per_cta: 99 * 1024,
        max_smem_bytes_per_sm: 99 * 1024,
        max_regs_per_thread: 255,
        max_regs_per_sm: 65_536,
        reg_alloc_granularity: 8,
        supported_subgroup_sizes: [32, 32],
        supported_mmas: vec![BF16_MMA_16X8X16, SM120_NVFP4_MMA],
        supports_in_dispatch_host_poll: true,
        supports_shared_u16: true,
        max_grid_dim: None,
    };
    let physics = TargetPhysics {
        num_sms: 170,
        l2_bytes: 96 * 1024 * 1024,
        stream_bw_gb_s: 1792.0,
        vec_fp32_tflops: 105.2,
        tc_tflops,
        tc_fma_ops_per_clk: tc_fma_per_clk,
        sfu_ops_per_clk: 16.0,
        clock_ghz: 2.41,
        launch_overhead_us: 1.5,
        has_pdl: true,
        dynamic_caching_union_tax: false,
        has_opaque_cooperative_tensor: false,
        active_operand_bytes: operand_bytes,
        mem_latency_ns: 350.0,
        l2_bw_gb_s: 6000.0,
        max_warps_per_sm: 48,
        max_load_vector_bytes: 16,
    };
    (target, physics)
}

fn gb10_profile(name: &str) -> (TargetContext, TargetPhysics) {
    let target = TargetContext {
        name: name.to_string(),
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 16,
        max_smem_bytes_per_cta: 99 * 1024,
        max_smem_bytes_per_sm: 99 * 1024,
        max_regs_per_thread: 255,
        max_regs_per_sm: 65_536,
        reg_alloc_granularity: 8,
        supported_subgroup_sizes: [32, 32],
        supported_mmas: vec![BF16_MMA_16X8X16, SM120_NVFP4_MMA],
        supports_in_dispatch_host_poll: true,
        supports_shared_u16: true,
        max_grid_dim: None,
    };
    let physics = TargetPhysics {
        num_sms: 48,
        l2_bytes: 24 * 1024 * 1024,
        stream_bw_gb_s: 242.0,
        vec_fp32_tflops: 31.0,
        tc_tflops: 125.0,
        tc_fma_ops_per_clk: 256.0,
        sfu_ops_per_clk: 16.0,
        clock_ghz: 2.0,
        launch_overhead_us: 1.5,
        has_pdl: true,
        dynamic_caching_union_tax: false,
        has_opaque_cooperative_tensor: false,
        active_operand_bytes: 2,
        mem_latency_ns: 280.0,
        l2_bw_gb_s: 1500.0,
        max_warps_per_sm: 48,
        max_load_vector_bytes: 16,
    };
    (target, physics)
}

fn apple_m4_profile(name: &str) -> (TargetContext, TargetPhysics) {
    let target = TargetContext {
        name: name.to_string(),
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 8,
        max_smem_bytes_per_cta: 32 * 1024,
        max_smem_bytes_per_sm: 32 * 1024,
        max_regs_per_thread: 128,
        max_regs_per_sm: 53_248, // ~208 KiB RF / core
        reg_alloc_granularity: 8,
        supported_subgroup_sizes: [32, 32],
        supported_mmas: vec![NAX_16X16X16_F16],
        supports_in_dispatch_host_poll: true,
        supports_shared_u16: true,
        max_grid_dim: None,
    };
    let physics = TargetPhysics {
        num_sms: 20,
        l2_bytes: 24 * 1024 * 1024,
        stream_bw_gb_s: 273.0,
        vec_fp32_tflops: 8.04,
        tc_tflops: 16.0,
        tc_fma_ops_per_clk: 256.0,
        sfu_ops_per_clk: 16.0,
        clock_ghz: 1.4,
        launch_overhead_us: 2.0,
        has_pdl: false,
        dynamic_caching_union_tax: true,
        has_opaque_cooperative_tensor: false,
        active_operand_bytes: 2,
        mem_latency_ns: 180.0,
        l2_bw_gb_s: 900.0,
        max_warps_per_sm: 32,
        max_load_vector_bytes: 16,
    };
    (target, physics)
}

fn apple_m5_nax_profile(name: &str) -> (TargetContext, TargetPhysics) {
    let target = TargetContext {
        name: name.to_string(),
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 8,
        max_smem_bytes_per_cta: 32 * 1024,
        max_smem_bytes_per_sm: 32 * 1024,
        max_regs_per_thread: 128,
        max_regs_per_sm: 53_248, // ~208 KiB RF / core
        reg_alloc_granularity: 8,
        supported_subgroup_sizes: [32, 32],
        supported_mmas: vec![NAX_16X16X16_F16],
        supports_in_dispatch_host_poll: true,
        supports_shared_u16: true,
        max_grid_dim: None,
    };
    let physics = TargetPhysics {
        num_sms: 40,
        l2_bytes: 48 * 1024 * 1024,
        stream_bw_gb_s: 273.0,
        vec_fp32_tflops: 8.04,
        tc_tflops: 64.0,
        tc_fma_ops_per_clk: 1024.0,
        sfu_ops_per_clk: 32.0,
        clock_ghz: 1.5,
        launch_overhead_us: 2.0,
        has_pdl: false,
        dynamic_caching_union_tax: true,
        has_opaque_cooperative_tensor: true,
        active_operand_bytes: 2,
        mem_latency_ns: 180.0,
        l2_bw_gb_s: 1200.0,
        max_warps_per_sm: 32,
        max_load_vector_bytes: 16,
    };
    (target, physics)
}

fn amd_rdna3_profile(name: &str) -> (TargetContext, TargetPhysics) {
    let target = TargetContext {
        name: name.to_string(),
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 16,
        max_smem_bytes_per_cta: 64 * 1024,
        max_smem_bytes_per_sm: 64 * 1024,
        max_regs_per_thread: 256,
        max_regs_per_sm: 49_152, // 1,536 VGPRs * 32 lanes
        reg_alloc_granularity: 24,
        supported_subgroup_sizes: [32, 64],
        supported_mmas: vec![WMMA_16X16X16_FP16],
        supports_in_dispatch_host_poll: false,
        supports_shared_u16: true,
        max_grid_dim: None,
    };
    let physics = TargetPhysics {
        num_sms: 96,
        l2_bytes: 96 * 1024 * 1024,
        stream_bw_gb_s: 960.0,
        vec_fp32_tflops: 61.4,
        tc_tflops: 122.8,
        tc_fma_ops_per_clk: 128.0,
        sfu_ops_per_clk: 4.0,
        clock_ghz: 2.5,
        launch_overhead_us: 3.5,
        has_pdl: false,
        dynamic_caching_union_tax: false,
        has_opaque_cooperative_tensor: false,
        active_operand_bytes: 2,
        mem_latency_ns: 320.0,
        l2_bw_gb_s: 3200.0,
        max_warps_per_sm: 32,
        max_load_vector_bytes: 16,
    };
    (target, physics)
}

fn amd_rdna4_profile(name: &str, operand_bytes: u32, tc_fma_per_clk: f64, tc_tflops: f64) -> (TargetContext, TargetPhysics) {
    let target = TargetContext {
        name: name.to_string(),
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 16,
        max_smem_bytes_per_cta: 64 * 1024,
        max_smem_bytes_per_sm: 64 * 1024,
        max_regs_per_thread: 256,
        max_regs_per_sm: 49_152, // 1,536 VGPRs * 32 lanes per SIMD32
        reg_alloc_granularity: 24,
        supported_subgroup_sizes: [32, 64],
        supported_mmas: vec![WMMA_16X16X16_FP16],
        supports_in_dispatch_host_poll: false,
        supports_shared_u16: true,
        max_grid_dim: None,
    };
    let physics = TargetPhysics {
        num_sms: 64,
        l2_bytes: 64 * 1024 * 1024,
        stream_bw_gb_s: 640.0,
        vec_fp32_tflops: 48.7,
        tc_tflops,
        tc_fma_ops_per_clk: tc_fma_per_clk,
        sfu_ops_per_clk: 4.0,
        clock_ghz: 2.97,
        launch_overhead_us: 3.5,
        has_pdl: false,
        dynamic_caching_union_tax: false,
        has_opaque_cooperative_tensor: false,
        active_operand_bytes: operand_bytes,
        mem_latency_ns: 300.0,
        l2_bw_gb_s: 2800.0,
        max_warps_per_sm: 32,
        max_load_vector_bytes: 16,
    };
    (target, physics)
}

fn gdn_problem(m: u32, h_v: u32, speculative_stop: bool) -> RecurrenceProblem {
    RecurrenceProblem {
        algebra: RecurrenceAlgebra::ScalarGatedHouseholder,
        seq_len_m: m,
        num_v_heads: h_v,
        head_dim_k: 128,
        head_dim_v: 128,
        model_dim: 4096,
        operand_elem_bytes: 2,
        requires_step_exact_stop: speculative_stop,
        output_proj_liveness_disjoint: true,
    }
}

fn ssd_problem(m: u32) -> RecurrenceProblem {
    RecurrenceProblem {
        algebra: RecurrenceAlgebra::ScalarDecay,
        seq_len_m: m,
        num_v_heads: 64,
        head_dim_k: 128,
        head_dim_v: 64,
        model_dim: 4096,
        operand_elem_bytes: 2,
        requires_step_exact_stop: false,
        output_proj_liveness_disjoint: true,
    }
}

// ---- Test 1: Universal Pareto Chunk Sizing & M_chunk* Crossover ----

#[test]
fn recurrence_decode_m_le_8_always_selects_zero_scratch_fused_step() {
    let targets = [
        sm120_rtx5090_profile("opaque-0", 2, 256.0, 209.5),
        gb10_profile("opaque-1"),
        apple_m4_profile("opaque-2"),
        apple_m5_nax_profile("opaque-3"),
        amd_rdna3_profile("opaque-4"),
        amd_rdna4_profile("opaque-5", 2, 256.0, 195.0),
    ];

    for (idx, (target, physics)) in targets.iter().enumerate() {
        for m in [1u32, 4, 8] {
            let sel = select_recurrence_strategy(&gdn_problem(m, 32, false), target, physics)
                .unwrap_or_else(|e| panic!("target {idx} M={m} failed: {e}"));
            match sel.strategy {
                RecurrenceStrategy::FusedRecurrentStep {
                    block_v,
                    ctas_per_head,
                    scratch_bytes,
                    uses_atomics,
                    pdl_state_preload,
                    ..
                } => {
                    assert_eq!(block_v, 128, "target {idx} should keep full head B_v = d_v = 128");
                    assert_eq!(ctas_per_head, 1, "target {idx} must use 1 CTA/head");
                    assert_eq!(scratch_bytes, 0, "full-head FusedRecurrentStep must use 0 scratch");
                    assert!(!uses_atomics, "full-head FusedRecurrentStep must use 0 atomics");
                    assert_eq!(pdl_state_preload, physics.has_pdl);
                }
                other => panic!("target {idx} M={m} expected FusedRecurrentStep, got {other:?}"),
            }
            assert!(
                sel.m_chunk_crossover >= 9,
                "M_chunk* must be >= 9 on target {idx}, got {}",
                sel.m_chunk_crossover
            );
            assert!(
                (sel.arithmetic_intensity_seq - 0.75 * f64::from(m)).abs() < 1e-6,
                "GDN sequential intensity must be 0.75 * M"
            );
        }
    }
}

#[test]
fn recurrence_prefill_derives_universal_pareto_chunk_sizes_across_all_silicon() {
    // 1. SM120 (99 KiB SMEM) & GB10 (99 KiB SMEM): C=64, B_k=64, B_v=64, 2-stage (48 KiB), 2 CTAs/SM (96 KiB <= 99 KiB).
    for (target, physics) in [
        sm120_rtx5090_profile("opaque-a", 2, 256.0, 209.5),
        gb10_profile("opaque-b"),
    ] {
        let sel = select_recurrence_strategy(&gdn_problem(512, 32, false), &target, &physics)
            .expect("SM120/GB10 prefill");
        match sel.strategy {
            RecurrenceStrategy::ChunkedWy {
                chunk_size,
                block_k,
                block_v,
                stages,
                smem_bytes_per_cta,
                ctas_per_sm,
                block_recursive_solve_tril,
                solve_tril_block,
                intra_chunk_flop_overhead_ratio,
                ..
            } => {
                assert_eq!((chunk_size, block_k, block_v, stages), (64, 64, 64, 2));
                assert_eq!(smem_bytes_per_cta, 48 * 1024);
                assert_eq!(ctas_per_sm, 2);
                assert!(block_recursive_solve_tril);
                assert_eq!(solve_tril_block, 16);
                assert!(intra_chunk_flop_overhead_ratio <= 0.50);
            }
            other => panic!("expected ChunkedWy on 99 KiB SMEM target, got {other:?}"),
        }
    }

    // 2. RDNA3 & RDNA4 (64 KiB LDS): C=64, B_k=64, B_v=64, 2-stage (48 KiB <= 64 KiB).
    for (target, physics) in [
        amd_rdna3_profile("opaque-c"),
        amd_rdna4_profile("opaque-d", 2, 256.0, 195.0),
    ] {
        let sel = select_recurrence_strategy(&gdn_problem(512, 32, false), &target, &physics)
            .expect("RDNA3/4 prefill");
        match sel.strategy {
            RecurrenceStrategy::ChunkedWy {
                chunk_size,
                block_k,
                block_v,
                stages,
                smem_bytes_per_cta,
                block_recursive_solve_tril,
                ..
            } => {
                // On 64 KiB LDS, `(64, 32, 64, 2)` (32 KiB) doubles CU occupancy (`2` CTAs/CU)
                // while preserving double-buffered `C=64` state amortization.
                assert_eq!((chunk_size, block_k, block_v, stages), (64, 32, 64, 2));
                assert!(smem_bytes_per_cta <= target.max_smem_bytes_per_cta);
                assert!(block_recursive_solve_tril);
            }
            other => panic!("expected ChunkedWy on 64 KiB LDS target, got {other:?}"),
        }
    }

    // 3. Apple M5 NAX (32 KiB TG-SRAM + opaque cooperative_tensor): 2-stage C=32, B_k=32, B_v=64 (16 KiB -> 2 CTAs/core).
    let (m5_t, m5_p) = apple_m5_nax_profile("opaque-e");
    let m5_sel =
        select_recurrence_strategy(&gdn_problem(512, 32, false), &m5_t, &m5_p).expect("M5 NAX");
    match m5_sel.strategy {
        RecurrenceStrategy::ChunkedWy {
            chunk_size,
            block_k,
            block_v,
            stages,
            smem_bytes_per_cta,
            ..
        } => {
            assert_eq!((chunk_size, block_k, block_v, stages), (32, 32, 64, 2));
            assert!(smem_bytes_per_cta <= m5_t.max_smem_bytes_per_cta);
        }
        other => panic!("expected 2-stage C=32 ChunkedWy on M5 NAX, got {other:?}"),
    }
    assert!(
        m5_sel.m_chunk_crossover <= 20,
        "M5 NAX high TC/vec ratio should cross over early (~16), got {}",
        m5_sel.m_chunk_crossover
    );

    // 4. Apple M4 (32 KiB TG-SRAM, non-opaque simdgroup_matrix): 2-stage C=32, B_k=32, B_v=64 (16 KiB -> 2 CTAs/core).
    let (m4_t, m4_p) = apple_m4_profile("opaque-f");
    let m4_sel =
        select_recurrence_strategy(&gdn_problem(512, 32, false), &m4_t, &m4_p).expect("M4");
    match m4_sel.strategy {
        RecurrenceStrategy::ChunkedWy {
            chunk_size,
            block_k,
            block_v,
            stages,
            smem_bytes_per_cta,
            ..
        } => {
            assert_eq!((chunk_size, block_k, block_v, stages), (32, 32, 64, 2));
            assert!(smem_bytes_per_cta <= m4_t.max_smem_bytes_per_cta);
        }
        other => panic!("expected 2-stage C=32 ChunkedWy on M4, got {other:?}"),
    }

    // 5. Mamba-2 SSD selects ChunkedSsd with C=64, B_k=64, B_v=64 on SM120.
    let (sm120_t, sm120_p) = sm120_rtx5090_profile("opaque-g", 2, 256.0, 209.5);
    let ssd_sel = select_recurrence_strategy(&ssd_problem(512), &sm120_t, &sm120_p).expect("SSD");
    match ssd_sel.strategy {
        RecurrenceStrategy::ChunkedSsd {
            chunk_size,
            block_k,
            block_v,
            stages,
            intra_chunk_flop_overhead_ratio,
            ..
        } => {
            assert_eq!((chunk_size, block_k, block_v, stages), (64, 128, 64, 2));
            assert!((intra_chunk_flop_overhead_ratio - 0.375).abs() < 1e-6);
        }
        other => panic!("expected ChunkedSsd for ScalarDecay prefill, got {other:?}"),
    }
}

#[test]
fn recurrence_speculative_stop_and_output_proj_fusion_gate() {
    let (sm120_t, sm120_p) = sm120_rtx5090_profile("opaque-sm120", 2, 256.0, 209.5);
    let (rdna4_t, rdna4_p) = amd_rdna4_profile("opaque-rdna4", 2, 256.0, 195.0);
    let (m5_t, m5_p) = apple_m5_nax_profile("opaque-m5");

    // Step-exact stop with `requires_step_exact_stop == true` forces FusedRecurrentStep even at M=64.
    let spec_sel = select_recurrence_strategy(&gdn_problem(64, 32, true), &sm120_t, &sm120_p)
        .expect("speculative stop");
    assert!(matches!(
        spec_sel.strategy,
        RecurrenceStrategy::FusedRecurrentStep { .. }
    ));

    // Rule R3 output_proj fusion gate:
    // - SM120 (170 SMs) with H_v=32 -> H_v < N_SM -> false (keep separate PDL launch).
    let sm120_m1 = select_recurrence_strategy(&gdn_problem(1, 32, false), &sm120_t, &sm120_p)
        .expect("SM120 M=1");
    assert!(matches!(
        sm120_m1.strategy,
        RecurrenceStrategy::FusedRecurrentStep {
            fuse_output_proj: false,
            pdl_state_preload: true,
            ..
        }
    ));

    // - RDNA4 (64 CUs, 64 MiB L2) with Kimi H_v=96 -> H_v >= 64, disjoint, no union tax, 1.5 MiB <= 16 MiB -> true!
    let rdna4_kimi = select_recurrence_strategy(&gdn_problem(1, 96, false), &rdna4_t, &rdna4_p)
        .expect("RDNA4 Kimi M=1");
    assert!(matches!(
        rdna4_kimi.strategy,
        RecurrenceStrategy::FusedRecurrentStep {
            fuse_output_proj: true,
            ..
        }
    ));

    // - Apple M5 NAX (40 cores) with H_v=96 -> dynamic_caching_union_tax == true -> false!
    let m5_kimi = select_recurrence_strategy(&gdn_problem(1, 96, false), &m5_t, &m5_p)
        .expect("M5 Kimi M=1");
    assert!(matches!(
        m5_kimi.strategy,
        RecurrenceStrategy::FusedRecurrentStep {
            fuse_output_proj: false,
            ..
        }
    ));
}

// ---- Test 2: FixedPointMicroLoop (mHC 20-iter 4x4 Sinkhorn-Knopp) ----

#[test]
fn fixed_point_micro_loop_sinkhorn_4x4_schedules_as_zero_smem_warp_shuffle() {
    let empty_block = |stmts: Vec<(StmtId, Stmt)>| Block {
        scope: ControlScopeId(0),
        domain: WorkDomainId(0),
        params: Vec::new(),
        stmts,
        yields: Vec::new(),
        local_scratches: Vec::new(),
    };

    // Build a bounded 20-iter pure Loop-IR block (zero global stores inside).
    let pure_loop = empty_block(vec![(
        StmtId(0),
        Stmt::For {
            domain: WorkDomainId(0),
            axis: AxisId(0),
            start: SymExpr::Const(0),
            end: SymExpr::Const(20),
            step: SymExpr::Const(1),
            parallel: false,
            carries: Vec::new(),
            body: empty_block(vec![(
                StmtId(1),
                Stmt::Let {
                    dst: ValId(1),
                    dtype: DType::F32,
                    expr: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
                },
            )]),
        },
    )]);
    let detected = detect_fixed_point_micro_loop(&pure_loop, [4, 4])
        .expect("20-iter 4x4 pure loop must be detected");
    assert_eq!(detected.iterations, 20);
    assert_eq!(detected.matrix_extent, [4, 4]);
    assert_eq!(detected.axes, [NormAxis::RowSum, NormAxis::ColSum]);

    // A loop containing a global store inside MUST NOT be detected as a pure micro-loop.
    let mutating_loop = empty_block(vec![(
        StmtId(0),
        Stmt::For {
            domain: WorkDomainId(0),
            axis: AxisId(0),
            start: SymExpr::Const(0),
            end: SymExpr::Const(20),
            step: SymExpr::Const(1),
            parallel: false,
            carries: Vec::new(),
            body: empty_block(vec![(
                StmtId(1),
                Stmt::Store {
                    scope: ControlScopeId(0),
                    tensor: TensorId(0),
                    indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                    value: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
                },
            )]),
        },
    )]);
    assert!(detect_fixed_point_micro_loop(&mutating_loop, [4, 4]).is_none());

    // Schedule across SM120, GB10, M4, M5 NAX, RDNA3, RDNA4: ALL yield 0-SMEM, 0-DRAM, 16-lane warp-shuffle!
    for (target, _) in [
        sm120_rtx5090_profile("opaque-0", 2, 256.0, 209.5),
        gb10_profile("opaque-1"),
        apple_m4_profile("opaque-2"),
        apple_m5_nax_profile("opaque-3"),
        amd_rdna3_profile("opaque-4"),
        amd_rdna4_profile("opaque-5", 1, 512.0, 389.0),
    ] {
        let sched = schedule_fixed_point_micro_loop(&detected, &target).expect("Sinkhorn 4x4");
        assert_eq!(sched.smem_bytes, 0);
        assert_eq!(sched.dram_roundtrip_bytes, 0);
        assert_eq!(sched.barrier_count, 0);
        assert_eq!(sched.shuffles_per_iter, 4);
        assert_eq!(sched.eliminated_launches, 19);
        assert_eq!(
            sched.residency,
            MicroLoopResidency::WarpShuffleRegisters {
                active_lanes: 16,
                subgroup_width: 32,
                row_xor_masks: vec![1, 2],
                col_xor_masks: vec![4, 8],
            }
        );
    }

    // Larger 8x8 (64 floats > 32 lanes) stays 0-DRAM in ThreadgroupSmem (256 B).
    let (sm120_t, _) = sm120_rtx5090_profile("opaque-sm120", 2, 256.0, 209.5);
    let spec_8x8 = FixedPointMicroLoopSpec {
        matrix_extent: [8, 8],
        iterations: 20,
        axes: [NormAxis::RowSum, NormAxis::ColSum],
        elem_bytes: 4,
    };
    let sched_8x8 = schedule_fixed_point_micro_loop(&spec_8x8, &sm120_t).expect("8x8 SMEM");
    assert_eq!(sched_8x8.dram_roundtrip_bytes, 0);
    assert_eq!(
        sched_8x8.residency,
        MicroLoopResidency::ThreadgroupSmem { smem_bytes: 256 }
    );

    // Oversized 32x32 (1024 elems > 256 cap) is rejected.
    let spec_32x32 = FixedPointMicroLoopSpec {
        matrix_extent: [32, 32],
        iterations: 20,
        axes: [NormAxis::RowSum, NormAxis::ColSum],
        elem_bytes: 4,
    };
    assert!(schedule_fixed_point_micro_loop(&spec_32x32, &sm120_t).is_err());
}

#[test]
fn fixed_point_micro_loop_fuses_mhc_site_into_single_launch_and_respects_split_k() {
    let mapping = ExecutionMapping::GpuSimt {
        cta_axes: [0, 1, 2],
        warp_axis: 0,
        lane_axis: 1,
    };
    let make_node = |wd: u32, out_val: u32| ScheduledNode {
        work_domains: vec![WorkDomainId(wd)],
        kind: ScheduledNodeKind::ControlOrScalar {
            block: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(wd),
                params: Vec::new(),
                stmts: Vec::new(),
                yields: Vec::new(),
                local_scratches: Vec::new(),
            },
        },
        mapping,
        outputs: vec![ResultEdge {
            val: ValId(out_val),
            residency: ValueResidency::Global(TensorId(wd)),
            consumers: Vec::new(),
        }],
    };
    let sinkhorn_spec = FixedPointMicroLoopSpec {
        matrix_extent: [4, 4],
        iterations: 20,
        axes: [NormAxis::RowSum, NormAxis::ColSum],
        elem_bytes: 4,
    };

    // Stage 0: Reordered single-pass RMSNorm + W_mhc proj (24 scalars >= 16 floats).
    // Stage 1: 20-iter 4x4 Sinkhorn FixedPointMicroLoop.
    // Stage 2: Disjoint scatter (`stream_join`).
    let stages = vec![
        FusionStage {
            node: make_node(0, 0),
            output_tile_extent: 24,
            split_k: 1,
            access: StageAccess::Root,
        },
        FusionStage {
            node: make_node(1, 1),
            output_tile_extent: 16,
            split_k: 1,
            access: StageAccess::FixedPointMicroLoop {
                producer: 0,
                spec: sinkhorn_spec,
            },
        },
        FusionStage {
            node: make_node(2, 2),
            output_tile_extent: 16,
            split_k: 1,
            access: StageAccess::DisjointScatter {
                producers: vec![1],
                disjointness: ScatterDisjointness::ProvenDisjoint {
                    injective_axes: vec![0, 1],
                },
            },
        },
    ];

    let plan = partition_and_fuse_stages(&stages).expect("mHC fusion");
    assert_eq!(plan.launches.len(), 1, "entire mHC site must collapse to 1 launch");
    assert!(plan.cuts.is_empty());
    assert!(plan.launches[0]
        .applied_rules
        .contains(&(0, 1, FusionRule::FixedPointMicroLoop)));
    assert!(plan.launches[0]
        .applied_rules
        .contains(&(1, 2, FusionRule::DisjointScatterWrite)));
    // Producer->Sinkhorn edge promoted to Register residency (0 DRAM round-trip).
    assert_eq!(
        plan.launches[0].graph.nodes[0].outputs[0].residency,
        ValueResidency::Register
    );

    // Anti-fusion invariant: split_k > 1 producer MUST NOT fuse with FixedPointMicroLoop.
    let mut split_k_stages = stages.clone();
    split_k_stages[0].split_k = 4;
    let split_plan = partition_and_fuse_stages(&split_k_stages).expect("split_k cut");
    assert_eq!(split_plan.launches.len(), 2);
    assert!(matches!(
        split_plan.cuts[0].reason,
        FusionRejectReason::SplitKReductionBoundary {
            producer: 0,
            split_k: 4
        }
    ));
}

// ---- Test 3: Attention Pipe-Balance Ratio (rho = 2 * D * R_SFU / R_TC) ----

#[test]
fn attention_pipe_balance_policy_matches_sm120_rdna4_and_m5_nax_physics() {
    // 1. SM120 BF16 (D=128): R_SFU=16, R_TC=256 -> rho = 16.0 (6.25% MUFU) -> HardwareSfu.
    let (sm120_bf16_t, sm120_bf16_p) = sm120_rtx5090_profile("opaque-sm120-bf16", 2, 256.0, 209.5);
    let pol_bf16 = attention_pipe_balance_policy(128, &sm120_bf16_t, &sm120_bf16_p).unwrap();
    assert!((pol_bf16.pipe_balance_rho - 16.0).abs() < 1e-9);
    assert!((pol_bf16.sfu_to_gemm_ratio - 0.0625).abs() < 1e-9);
    assert_eq!(pol_bf16.exp2_strategy, SoftmaxExp2Strategy::HardwareSfu);
    assert!(!pol_bf16.conditional_rescaling);
    assert!(!pol_bf16.require_two_wave_sfu_ping_pong);
    assert_eq!((pol_bf16.tile.br, pol_bf16.tile.bc, pol_bf16.tile.bd), (128, 64, 128));

    // 2. SM120 FP8 (D=128): R_SFU=16, R_TC=1024 -> rho = 4.0 (25%).
    //    Under exact pipe balance `max(T_GEMM_phase, T_SFU + T_vec_softmax)`,
    //    `T_SFU + T_vec_softmax` (0.117 clk) < `T_GEMM_phase` (0.125 clk) -> HardwareSfu.
    let (sm120_fp8_t, sm120_fp8_p) = sm120_rtx5090_profile("opaque-sm120-fp8", 1, 1024.0, 838.0);
    let pol_fp8 = attention_pipe_balance_policy(128, &sm120_fp8_t, &sm120_fp8_p).unwrap();
    assert!((pol_fp8.pipe_balance_rho - 4.0).abs() < 1e-9);
    assert_eq!(pol_fp8.exp2_strategy, SoftmaxExp2Strategy::HardwareSfu);
    assert!(!pol_fp8.conditional_rescaling);

    // 3. SM120 FP4 (D=128): R_SFU=16, R_TC=2048 -> rho = 2.0 (50%) -> HybridPolyExp2ConditionalRescale.
    let (sm120_fp4_t, sm120_fp4_p) = sm120_rtx5090_profile("opaque-sm120-fp4", 1, 2048.0, 1676.0);
    let pol_fp4 = attention_pipe_balance_policy(128, &sm120_fp4_t, &sm120_fp4_p).unwrap();
    assert!((pol_fp4.pipe_balance_rho - 2.0).abs() < 1e-9);
    assert_eq!(
        pol_fp4.exp2_strategy,
        SoftmaxExp2Strategy::HybridPolyExp2ConditionalRescale
    );
    assert!(pol_fp4.conditional_rescaling);

    // 4. SM120 MLA (D=576): auto-chunks Bd = 128 to fit 99 KiB SMEM.
    let pol_mla_sm120 = attention_pipe_balance_policy(576, &sm120_bf16_t, &sm120_bf16_p).unwrap();
    assert_eq!(pol_mla_sm120.tile.bd, 128);

    // 5. AMD RDNA4 FP8 (D=128): R_SFU=4, R_TC=512 -> rho = D/64 = 2.0 (50%) ->
    //    Br_wave=16, 168 VGPRs, 8 waves/SIMD32, 2-wave ping-pong, nontemporal K/V only.
    let (rdna4_fp8_t, rdna4_fp8_p) = amd_rdna4_profile("opaque-rdna4-fp8", 1, 512.0, 389.0);
    let pol_rdna4_128 = attention_pipe_balance_policy(128, &rdna4_fp8_t, &rdna4_fp8_p).unwrap();
    assert!((pol_rdna4_128.pipe_balance_rho - 2.0).abs() < 1e-9);
    assert!((pol_rdna4_128.sfu_to_gemm_ratio - 0.5).abs() < 1e-9);
    assert_eq!(
        pol_rdna4_128.exp2_strategy,
        SoftmaxExp2Strategy::HybridPolyExp2ConditionalRescale
    );
    assert!(pol_rdna4_128.require_two_wave_sfu_ping_pong);
    assert_eq!(pol_rdna4_128.tile.br_wave, 16);
    assert_eq!(pol_rdna4_128.tile.estimated_vgprs_per_thread, 168);
    assert_eq!(pol_rdna4_128.tile.waves_per_simd, 8);
    assert!(pol_rdna4_128.tile.nontemporal_kv_only);

    // 6. AMD RDNA4 FP8 (D=64): 64/D = 100% (rho=1.0); MLA (D=544): 64/544 = 11.8% (rho=8.5 -> HardwareSfu).
    let pol_rdna4_64 = attention_pipe_balance_policy(64, &rdna4_fp8_t, &rdna4_fp8_p).unwrap();
    assert!((pol_rdna4_64.pipe_balance_rho - 1.0).abs() < 1e-9);
    assert!(pol_rdna4_64.require_two_wave_sfu_ping_pong);

    let pol_rdna4_mla = attention_pipe_balance_policy(544, &rdna4_fp8_t, &rdna4_fp8_p).unwrap();
    assert!((pol_rdna4_mla.pipe_balance_rho - 8.5).abs() < 1e-9);
    assert_eq!(pol_rdna4_mla.exp2_strategy, SoftmaxExp2Strategy::HardwareSfu);
    assert!(!pol_rdna4_mla.require_two_wave_sfu_ping_pong);

    // 7. AMD RDNA4 FP16 (D=128): Br_wave=16, 192 VGPRs, 8 waves/SIMD32.
    let (rdna4_fp16_t, rdna4_fp16_p) = amd_rdna4_profile("opaque-rdna4-fp16", 2, 256.0, 195.0);
    let pol_rdna4_fp16 = attention_pipe_balance_policy(128, &rdna4_fp16_t, &rdna4_fp16_p).unwrap();
    assert_eq!(pol_rdna4_fp16.tile.br_wave, 16);
    assert_eq!(pol_rdna4_fp16.tile.estimated_vgprs_per_thread, 192);
    assert_eq!(pol_rdna4_fp16.tile.waves_per_simd, 8);

    // 8. Apple M5 NAX (D=128): double-buffered KV (16 KiB TG-SRAM), zero-TG score residency,
    //    br_wave=16, 8 resident waves/core (`128x32x128` maximizes KV DRAM reuse within 16 KiB TG-SRAM).
    let (m5_t, m5_p) = apple_m5_nax_profile("opaque-m5");
    let pol_m5 = attention_pipe_balance_policy(128, &m5_t, &m5_p).unwrap();
    assert!((pol_m5.pipe_balance_rho - 8.0).abs() < 1e-9);
    assert_eq!(pol_m5.exp2_strategy, SoftmaxExp2Strategy::HardwareSfu);
    assert_eq!((pol_m5.tile.br, pol_m5.tile.bc, pol_m5.tile.bd), (128, 32, 128));
    assert_eq!(pol_m5.tile.br_wave, 16);
    assert_eq!(pol_m5.tile.kv_stages, 2);
    assert_eq!(pol_m5.tile.smem_bytes_per_cta, 16 * 1024);
    assert!(pol_m5.tile.zero_smem_score_residency);

    // 9. Apple M5 NAX MLA (D=576): D-split `Bd = 128` within 32 KiB TG-SRAM.
    let pol_m5_mla = attention_pipe_balance_policy(576, &m5_t, &m5_p).unwrap();
    assert_eq!(pol_m5_mla.tile.bd, 128);
    assert!(pol_m5_mla.tile.smem_bytes_per_cta <= m5_t.max_smem_bytes_per_cta);
    assert!(pol_m5_mla.tile.zero_smem_score_residency);

    // 10. Apple M4 (32 KiB TG-SRAM, non-opaque): fits 32 KiB TG-SRAM, zero_smem_score_residency == false.
    let (m4_t, m4_p) = apple_m4_profile("opaque-m4");
    let pol_m4 = attention_pipe_balance_policy(128, &m4_t, &m4_p).unwrap();
    assert_eq!(pol_m4.tile.bd, 128);
    assert!(pol_m4.tile.smem_bytes_per_cta <= m4_t.max_smem_bytes_per_cta);
    assert!(!pol_m4.tile.zero_smem_score_residency);
}

#[test]
fn zero_sku_name_invariance_adversarial_target_names_produce_identical_schedules() {
    // Prove mathematically that swapping `TargetContext::name` to adversarial SKU strings
    // has ZERO effect on `select_recurrence_strategy`, `schedule_fixed_point_micro_loop`,
    // or `attention_pipe_balance_policy`.
    let (sm120_real, sm120_p) = sm120_rtx5090_profile("cuda-sm120-rtx5090", 1, 2048.0, 1676.0);
    let (sm120_spoof, _) = sm120_rtx5090_profile("apple-m5-nax-rdna4-gfx12", 1, 2048.0, 1676.0);

    let (m5_real, m5_p) = apple_m5_nax_profile("apple-m5-nax");
    let (m5_spoof, _) = apple_m5_nax_profile("nvidia-blackwell-sm120-rtx5090");

    let sinkhorn = FixedPointMicroLoopSpec {
        matrix_extent: [4, 4],
        iterations: 20,
        axes: [NormAxis::RowSum, NormAxis::ColSum],
        elem_bytes: 4,
    };

    for m in [1u32, 8, 512] {
        assert_eq!(
            select_recurrence_strategy(&gdn_problem(m, 32, false), &sm120_real, &sm120_p),
            select_recurrence_strategy(&gdn_problem(m, 32, false), &sm120_spoof, &sm120_p),
        );
        assert_eq!(
            select_recurrence_strategy(&gdn_problem(m, 32, false), &m5_real, &m5_p),
            select_recurrence_strategy(&gdn_problem(m, 32, false), &m5_spoof, &m5_p),
        );
    }
    assert_eq!(
        schedule_fixed_point_micro_loop(&sinkhorn, &sm120_real),
        schedule_fixed_point_micro_loop(&sinkhorn, &sm120_spoof),
    );
    assert_eq!(
        attention_pipe_balance_policy(128, &sm120_real, &sm120_p),
        attention_pipe_balance_policy(128, &sm120_spoof, &sm120_p),
    );
    assert_eq!(
        attention_pipe_balance_policy(128, &m5_real, &m5_p),
        attention_pipe_balance_policy(128, &m5_spoof, &m5_p),
    );
}

#[test]
fn recurrence_crossover_derives_below_m_8_when_physics_favors_chunked() {
    // Low launch overhead + extreme TC/vec ratio proves `select_recurrence_strategy`
    // has no hardcoded `M <= 8` cutoff and solves `T_chunked(m) < T_seq(m)` from `m = 1`.
    let (target, mut physics) = sm120_rtx5090_profile("synthetic-low-tau", 2, 1024.0, 1000.0);
    physics.launch_overhead_us = 0.05;
    physics.vec_fp32_tflops = 10.0;

    let sel = select_recurrence_strategy(&gdn_problem(4, 32, false), &target, &physics)
        .expect("synthetic low-tau recurrence");
    assert!(
        sel.m_chunk_crossover <= 4,
        "expected analytical crossover <= 4 without hardcoded M<=8 floor, got {}",
        sel.m_chunk_crossover
    );
    assert!(
        matches!(sel.strategy, RecurrenceStrategy::ChunkedWy { .. }),
        "M=4 >= M_chunk* should select ChunkedWy, got {:?}",
        sel.strategy
    );
    assert!(sel.t_chunked_us < sel.t_seq_us);
}

#[test]
fn attention_pareto_solver_handles_intermediate_smem_and_preserves_geometry_invariants() {
    // Synthetic 48 KiB SMEM target with 16-reg granularity (between the old 32/64 KiB
    // regime boundaries) must cleanly derive a valid tile satisfying all invariants.
    let (mut target, physics) = amd_rdna4_profile("synthetic-48k", 2, 256.0, 195.0);
    target.max_smem_bytes_per_cta = 48 * 1024;
    target.max_smem_bytes_per_sm = 48 * 1024;
    target.reg_alloc_granularity = 16;

    let pol = attention_pipe_balance_policy(128, &target, &physics).expect("48 KiB Pareto tile");
    assert_eq!(pol.tile.br_wave * pol.tile.waves_per_cta, pol.tile.br);
    assert!(pol.tile.smem_bytes_per_cta <= target.max_smem_bytes_per_cta);
    assert!(pol.tile.estimated_vgprs_per_thread <= target.max_regs_per_thread);
    assert_eq!(
        pol.tile.estimated_vgprs_per_thread % target.reg_alloc_granularity,
        0
    );
    assert!(pol.tile.waves_per_simd >= 8);
    assert_eq!(pol.tile.resident_waves_per_cu(), pol.tile.waves_per_simd);
}

#[test]
fn attention_issue_domain_scoring_is_continuous_across_max_warps_per_sm() {
    // Regression guard for Astra m8w39e #4: varying `max_warps_per_sm` across the
    // former hardcoded `48` cliff (44, 46, 48, 50) must not trigger a discontinuous
    // jump in tile geometry or fail to satisfy resource invariants.
    let (target, base_physics) = sm120_rtx5090_profile("synthetic-smooth-warps", 2, 256.0, 209.5);
    let mut schedules = Vec::new();
    for max_warps in [44u32, 46, 48, 50] {
        let mut physics = base_physics;
        physics.max_warps_per_sm = max_warps;
        let pol = attention_pipe_balance_policy(128, &target, &physics)
            .unwrap_or_else(|e| panic!("max_warps={max_warps} failed: {e}"));
        assert_eq!(pol.tile.br_wave * pol.tile.waves_per_cta, pol.tile.br);
        assert!(pol.tile.smem_bytes_per_cta <= target.max_smem_bytes_per_cta);
        assert!(pol.tile.resident_waves_per_cu() <= max_warps);
        schedules.push(pol.tile);
    }
    assert_eq!(
        schedules[0], schedules[2],
        "44 vs 48 max_warps_per_sm must not exhibit a discontinuous magic cliff at 48"
    );
}
