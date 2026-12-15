//! Matrix pipeline planning and emitted tile access.

use super::*;
// These are emission tests. Exercise a real admitted proposal without
// assuming which mapping wins on a synthetic device with no measured rates.
fn inspect_metal_mma(
    input: seismic_loop_ir::compute::Computation,
    device: &DeviceSpec,
    rows: u32,
    atom: &MatrixAtomSpec,
    select: impl Fn(&seismic_schedule::TilePipelineSpec) -> bool,
) -> seismic_runtime::execution::compile::InspectedRegion {
    use seismic_schedule::planning::{
        RegionDispatchRegime, RegionEntryInput, build_plan_graph_from_composed_for_device_spec,
        compose_region_for_device_spec, propose_plan_graph_alternatives_for_device_spec,
        providers::{ContractMapPayload, TypedOpExecutionPayload},
    };

    let options = seismic_schedule::ScheduleProgramOptions::for_device(device)
        .with_precision(seismic_lang::precision::PrecisionContract::default_fidelity_margin())
        .with_row_range(u64::from(rows)..u64::from(rows) + 1);
    let composed = compose_region_for_device_spec(
        &[RegionEntryInput {
            entry_name: "linear".into(),
            bindings_signature: String::new(),
            port_bindings: crate::contraction::external_ports(&input),
            program: input,
            parallel_domain: Default::default(),
            resource_estimate: Default::default(),
        }],
        RegionDispatchRegime::General,
        device,
    )
    .expect("compose Metal contraction");
    let graph = build_plan_graph_from_composed_for_device_spec(
        &composed,
        device,
        Some(rows),
        Some(&options),
        None,
        None,
    )
    .expect("plan Metal contraction");
    let proposal = propose_plan_graph_alternatives_for_device_spec(
        &graph,
        &composed.program,
        false,
        device,
        options.admit_quantized_act_i8,
        None,
    )
    .expect("schedule Metal contraction")
    .alternatives
    .into_iter()
    .find(|alt| {
        let [unit] = alt.launch_units.as_slice() else {
            return false;
        };
        matches!(&unit.payload, TypedOpExecutionPayload::ContractMap(
                ContractMapPayload::ContractTensorCoreMma { realization, .. }
            ) if &realization.tile_pipeline.mma == atom && select(&realization.tile_pipeline))
    })
    .unwrap_or_else(|| panic!("missing Metal MMA proposal for {atom:?}"));
    seismic_runtime::execution::compile::inspect_selected_region(
        "linear",
        &composed,
        &proposal.into_execution(0, vec![0]),
        device,
        &options,
    )
    .expect("emit selected Metal contraction")
}

#[test]
fn msl_metal32_m4_pro_quantized_prefill_emits_8x8x8_simdgroup_dequant_to_smem() {
    use seismic_lang::registry::dense;
    use seismic_lang::types::DType;
    use seismic_operand::OperandFormat;
    use seismic_schedule::{InlineDequantStage, StepNode, verify_artifact};

    let sg_f16 = test_metal_atom(8, 8, 8, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32);
    let sg_bf16 = test_metal_atom(8, 8, 8, MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32);
    let sg_f32 = test_metal_atom(8, 8, 8, MatrixElem::F32, MatrixElem::F32, MatrixElem::F32);
    let device = test_metal_device_spec(
        9,
        3,
        2,
        vec![sg_f16.clone(), sg_bf16.clone(), sg_f32.clone()],
    );

    for (repr_name, a_dtype, expected_atom, expected_tk, expected_sg_ty) in [
        (
            "gguf_q8_0",
            DType::BF16,
            &sg_bf16,
            32u32,
            "simdgroup_matrix<bfloat, 8, 8>",
        ),
        (
            "gguf_q4_0",
            DType::BF16,
            &sg_bf16,
            32u32,
            "simdgroup_matrix<bfloat, 8, 8>",
        ),
        (
            "gguf_nvfp4",
            DType::F16,
            &sg_f16,
            32u32,
            "simdgroup_matrix<half, 8, 8>",
        ),
    ] {
        let w_repr = OperandFormat::from_registry_name(repr_name)
            .expect("registered weight repr")
            .repr();
        let input = crate::contraction::linear(
            ["2048", "2048", "2048"],
            dense(a_dtype),
            w_repr,
            dense(DType::F32),
            seismic_lang::precision::PrecisionContract::default_fidelity_margin(),
        );
        let (artifact, _, sources, _) =
            inspect_metal_mma(input, &device, 2048, expected_atom, |tp| {
                tp.tile_m >= 32 && tp.tile_n >= 32 && tp.tile_k == expected_tk
            });
        verify_artifact(&artifact)
            .unwrap_or_else(|e| panic!("verify_artifact M4 Pro {repr_name} failed: {e}"));

        let StepNode::Kernel(kernel) = &artifact.step_graph().nodes()[0] else {
            panic!("expected StepNode::Kernel for {repr_name}");
        };
        let tp = kernel
            .tile_pipeline()
            .unwrap_or_else(|| panic!("expected TilePipelineSpec for M4 Pro {repr_name}"));
        assert_eq!(
            (tp.mma.m, tp.mma.n, tp.mma.k, tp.mma.a, tp.mma.b, tp.mma.acc),
            (
                expected_atom.m,
                expected_atom.n,
                expected_atom.k,
                expected_atom.a,
                expected_atom.b,
                expected_atom.acc,
            ),
            "{repr_name}: wrong MMA spec"
        );
        assert!(
            tp.tile_m >= 32 && tp.tile_n >= 32 && tp.tile_k == expected_tk,
            "{repr_name}: expected multi-warp tile (>=32x>=32x{expected_tk}), got {}x{}x{}",
            tp.tile_m,
            tp.tile_n,
            tp.tile_k
        );
        assert!(
            tp.smem_layout.total_smem_bytes <= 32 * 1024,
            "{repr_name}: SMEM ({} B) exceeds 32 KiB",
            tp.smem_layout.total_smem_bytes
        );
        assert!(
            matches!(tp.b_dequant, InlineDequantStage::SwarToSmem { .. }),
            "{repr_name}: expected SwarToSmem on B, got {:?}",
            tp.b_dequant
        );

        assert_eq!(
            MslVersion::from_device_spec(&device),
            Ok(MslVersion::Metal3_2)
        );
        let [source] = sources.as_slice() else {
            panic!("expected one Metal kernel")
        };
        let msl = source.payload.as_text().expect("MSL source");
        assert!(
            msl.contains(expected_sg_ty),
            "{repr_name}: missing {expected_sg_ty} in MSL:\n{msl}"
        );
        assert!(
            msl.contains("simdgroup_multiply_accumulate("),
            "{repr_name}: missing simdgroup_multiply_accumulate in MSL:\n{msl}"
        );
    }
}

#[test]
fn msl_apple9_dense_expand_q8g32s_hoists_simdgroup_loads_swizzles_and_elides_guards() {
    use seismic_lang::registry::dense;
    use seismic_lang::types::DType;
    use seismic_operand::OperandFormat;
    use seismic_schedule::{StepNode, WarpRoleSplit, verify_artifact};

    let q8_fmt = OperandFormat::from_registry_name("q8g32s").expect("q8g32s");
    // 1. Metal Apple9 (M4 Pro): verify hoisted simdgroup_load (4x reduction), zero per-MMA guards,
    //    zero per-element k < 2048 checks, and clean try_finish_module().
    let sg_f16 = test_metal_atom(8, 8, 8, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32);
    let apple9_dev = test_metal_device_spec(9, 3, 2, vec![sg_f16.clone()]);
    let input = crate::contraction::linear(
        ["2048", "8192", "2048"],
        dense(DType::F16),
        q8_fmt.repr(),
        dense(DType::F32),
        seismic_lang::precision::PrecisionContract::default_fidelity_margin(),
    );
    let (artifact, _, sources, _) = inspect_metal_mma(input, &apple9_dev, 2048, &sg_f16, |tp| {
        (tp.tile_m, tp.tile_n, tp.tile_k, tp.stage_count) == (64, 64, 32, 1)
            && matches!(
                tp.a_load,
                seismic_schedule::TileAsyncLoadKind::Vector16Copy { .. }
            )
    });
    verify_artifact(&artifact).expect("verify Apple9 artifact");
    let StepNode::Kernel(kernel) = &artifact.step_graph().nodes()[0] else {
        panic!("expected StepNode::Kernel");
    };
    let tp = kernel.tile_pipeline().expect("Apple9 TilePipelineSpec");
    let (warps_m, warps_n) = match tp.warp_split {
        WarpRoleSplit::Uniform { warps_m, warps_n } => (warps_m, warps_n),
        WarpRoleSplit::ProducerConsumer {
            warps_m, warps_n, ..
        } => (warps_m, warps_n),
    };
    let m_passes = tp.tile_m.div_ceil(8).div_ceil(warps_m);
    let n_passes = tp.tile_n.div_ceil(8).div_ceil(warps_n);
    let k_substeps = tp.k_substeps;

    let [source] = sources.as_slice() else {
        panic!("expected one Metal kernel")
    };
    let msl = source.payload.as_text().expect("MSL source");
    let sg_mma_count = msl.matches("simdgroup_multiply_accumulate(").count();
    let sg_load_count = msl.matches("simdgroup_load(").count();
    let expected_mmas = (m_passes * n_passes * k_substeps) as usize;
    let expected_loads = ((m_passes + n_passes) * k_substeps) as usize;
    assert_eq!(expected_loads * 4, expected_mmas * 2, "4x fragment reuse");
    assert_eq!(
        sg_mma_count, expected_mmas,
        "expected {expected_mmas} simdgroup_multiply_accumulate calls, got {sg_mma_count}"
    );
    assert_eq!(
        sg_load_count,
        expected_loads,
        "hoisted A/B fragments must emit {expected_loads} simdgroup_load calls (down from {}), got {sg_load_count}",
        expected_mmas * 2
    );
    // Zero per-MMA `if (...)` guards around `simdgroup_multiply_accumulate`!
    let guarded_mma = msl.lines().collect::<Vec<_>>().windows(2).any(|w| {
        w[0].trim().starts_with("if (") && w[1].contains("simdgroup_multiply_accumulate(")
    });
    assert!(
        !guarded_mma,
        "SMEM-staged MMA tile must emit ZERO per-MMA if-guards:\n{msl}"
    );
    // Exact K=2048 (multiple of 32) must elide per-element `k < 2048` checks in SWAR dequant!
    assert!(
        !msl.contains("< 2048u"),
        "static K=2048 (K % 32 == 0) must elide per-element k < 2048 checks in SWAR dequant"
    );

    // 2. Verify apply_cta_swizzle_mn bijection property on full & partial strips (e.g. M=1384 -> grid_m=22).
    for (grid_m, grid_n, group_m) in [(22u32, 128u32, 4u32), (22, 128, 8), (32, 128, 8)] {
        let g_shift = group_m.trailing_zeros();
        let g_mask = group_m - 1;
        let mut seen = std::collections::HashSet::new();
        for raw_m in 0..grid_m {
            for raw_n in 0..grid_n {
                let group_id = raw_m >> g_shift;
                let first_pid_m = group_id << g_shift;
                let (swz_m, swz_n) = if first_pid_m + group_m <= grid_m {
                    let m_in_group = raw_m & g_mask;
                    let pid_in_group = m_in_group * grid_n + raw_n;
                    (
                        first_pid_m | (pid_in_group & g_mask),
                        pid_in_group >> g_shift,
                    )
                } else {
                    (raw_m, raw_n)
                };
                assert!(swz_m < grid_m && swz_n < grid_n);
                assert!(
                    seen.insert((swz_m, swz_n)),
                    "duplicate swizzled CTA ({swz_m}, {swz_n}) for ({grid_m}, {grid_n}, {group_m})"
                );
            }
        }
        assert_eq!(seen.len(), (grid_m * grid_n) as usize);
    }
}

#[test]
fn msl_metal_apple8_m2_pro_q8g32s_prefill_emits_8x8x8_f32_simdgroup_dequant_to_smem() {
    use seismic_lang::registry::dense;
    use seismic_lang::types::DType;
    use seismic_operand::OperandFormat;
    use seismic_schedule::{InlineDequantStage, StepNode, verify_artifact};

    let sg_f16 = test_metal_atom(8, 8, 8, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32);
    let sg_f32 = test_metal_atom(8, 8, 8, MatrixElem::F32, MatrixElem::F32, MatrixElem::F32);
    let device = test_metal_device_spec(8, 3, 1, vec![sg_f16.clone(), sg_f32.clone()]);

    for (repr_name, a_dtype, expected_atom, expected_tk, expected_sg_ty) in [
        (
            "gguf_q8_0",
            DType::F16,
            &sg_f16,
            32u32,
            "simdgroup_matrix<half, 8, 8>",
        ),
        (
            "gguf_q8_0",
            DType::F32,
            &sg_f32,
            32u32,
            "simdgroup_matrix<float, 8, 8>",
        ),
        (
            "gguf_q4_0",
            DType::F16,
            &sg_f16,
            32u32,
            "simdgroup_matrix<half, 8, 8>",
        ),
        (
            "gguf_nvfp4",
            DType::F16,
            &sg_f16,
            32u32,
            "simdgroup_matrix<half, 8, 8>",
        ),
    ] {
        let w_repr = OperandFormat::from_registry_name(repr_name)
            .expect("registered weight repr")
            .repr();
        let input = crate::contraction::linear(
            ["2048", "2048", "2048"],
            dense(a_dtype),
            w_repr,
            dense(DType::F32),
            seismic_lang::precision::PrecisionContract::default_fidelity_margin(),
        );
        let (artifact, _, sources, _) =
            inspect_metal_mma(input, &device, 2048, expected_atom, |tp| {
                tp.tile_m >= 32 && tp.tile_n >= 32 && tp.tile_k == expected_tk
            });
        verify_artifact(&artifact).unwrap_or_else(|e| {
            panic!("verify_artifact M2 Pro {repr_name} (a={a_dtype:?}) failed: {e}")
        });

        let StepNode::Kernel(kernel) = &artifact.step_graph().nodes()[0] else {
            panic!("expected StepNode::Kernel for {repr_name}");
        };
        let tp = kernel.tile_pipeline().unwrap_or_else(|| {
            panic!("expected TilePipelineSpec for M2 Pro {repr_name} (a={a_dtype:?})")
        });
        assert_eq!(
            (tp.mma.m, tp.mma.n, tp.mma.k, tp.mma.a, tp.mma.b, tp.mma.acc),
            (
                expected_atom.m,
                expected_atom.n,
                expected_atom.k,
                expected_atom.a,
                expected_atom.b,
                expected_atom.acc,
            ),
            "{repr_name} (a={a_dtype:?}): wrong MMA spec"
        );
        assert!(
            tp.tile_m >= 32 && tp.tile_n >= 32 && tp.tile_k == expected_tk,
            "{repr_name} (a={a_dtype:?}): expected multi-warp tile (>=32x>=32x{expected_tk}), got {}x{}x{}",
            tp.tile_m,
            tp.tile_n,
            tp.tile_k
        );
        assert!(
            tp.smem_layout.total_smem_bytes <= 32 * 1024,
            "{repr_name} (a={a_dtype:?}): SMEM ({} B) exceeds 32 KiB",
            tp.smem_layout.total_smem_bytes
        );
        assert!(
            matches!(tp.b_dequant, InlineDequantStage::SwarToSmem { .. }),
            "{repr_name} (a={a_dtype:?}): expected SwarToSmem on B, got {:?}",
            tp.b_dequant
        );

        assert_eq!(
            MslVersion::from_device_spec(&device),
            Ok(MslVersion::Metal3_1)
        );
        let [source] = sources.as_slice() else {
            panic!("expected one Metal kernel")
        };
        let msl = source.payload.as_text().expect("MSL source");
        assert!(
            msl.contains(expected_sg_ty),
            "{repr_name} (a={a_dtype:?}): missing {expected_sg_ty} in MSL:\n{msl}"
        );
        assert!(
            msl.contains("simdgroup_multiply_accumulate("),
            "{repr_name} (a={a_dtype:?}): missing simdgroup_multiply_accumulate in MSL:\n{msl}"
        );
        assert!(
            !msl.contains("bfloat"),
            "{repr_name} (a={a_dtype:?}): Apple8 (!has_bf16) MSL must not reference bfloat:\n{msl}"
        );
    }
}

#[test]
fn mg54kc_2_msl_masked_store_consumes_planned_smem_without_raw_bypass() {
    use seismic_lang::registry::dense;
    use seismic_lang::types::DType;
    use seismic_operand::OperandFormat;
    use seismic_schedule::planning::providers::contract_map::SMEM_SLOT_PIPELINE_SG_STAGE;
    use seismic_schedule::{StepNode, verify_artifact};

    // 1. Direct unit check: Metal 3.2 tail masked store fails closed when no
    //    planned `mma_sg_stage` slot is bound (no raw `shared_alloc` bypass).
    let sg_spec = test_metal_atom(8, 8, 8, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32);
    let m32_dev = test_metal_device_spec(9, 3, 2, vec![sg_spec.clone()]);
    let e_unbound =
        MslEmitter::from_device_spec(&m32_dev, "m32_unbound_tail", DirectLaunchAbi::new(1, 0))
            .expect("Metal 3.2 emitter");
    e_unbound.set_kernel_meta(KernelMeta {
        block_threads: 128,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 0,
        required_subgroup_size: None,
        max_smem_bytes: 32 * 1024,
        pdl_policy: crate::PdlPolicy::disabled(),
    });
    let acc_u = e_unbound.mma_zero_atom(&sg_spec).expect("mma_zero");
    let dst_u = e_unbound.load_buf_base(0);
    let err = e_unbound
        .mma_store_global_masked_atom(
            &sg_spec,
            &acc_u,
            dst_u,
            e_unbound.const_u32(0),
            e_unbound.const_u64(32),
            e_unbound.const_u32(5),
            e_unbound.const_u32(7),
        )
        .expect_err("unbound tail masked store must fail closed");
    assert!(
        err.contains("bind_mma_subgroup_stage"),
        "unexpected unbound error: {err}"
    );
    assert_eq!(
        e_unbound.smem_total_bytes(),
        0,
        "failed masked store must allocate 0 SMEM"
    );

    // 2. Statically full interior tile (valid_m=8, valid_n=8) on non-coherent
    //    dst emits direct `simdgroup_store` with 0 staging SMEM.
    let e_full =
        MslEmitter::from_device_spec(&m32_dev, "m32_static_full_tile", DirectLaunchAbi::new(1, 0))
            .expect("Metal 3.2 emitter");
    let acc_f = e_full.mma_zero_atom(&sg_spec).expect("mma_zero");
    let dst_f = e_full.load_buf_base(0);
    e_full
        .mma_store_global_masked_atom(
            &sg_spec,
            &acc_f,
            dst_f,
            e_full.const_u32(0),
            e_full.const_u64(32),
            e_full.const_u32(8),
            e_full.const_u32(8),
        )
        .expect("static full tile needs no staging slot");
    assert_eq!(
        e_full.smem_total_bytes(),
        0,
        "static full interior tile must allocate 0 staging SMEM"
    );
    let full_msl = e_full.try_finish().expect("try_finish full tile");
    assert!(full_msl.contains("simdgroup_store(sg_acc_0,"));
    assert!(!full_msl.contains("smem_arena"));

    // 3. Full scheduled+lowered Metal 3.2 masked-store contractions (both dense F16
    //    and quantized gguf_q8_0): emitted SMEM <= priced SMEM (planned slot).

    for (label, b_repr) in [
        ("dense_f16", dense(DType::F16)),
        (
            "gguf_q8_0",
            OperandFormat::from_registry_name("gguf_q8_0")
                .expect("gguf_q8_0")
                .repr(),
        ),
    ] {
        let input = crate::contraction::linear(
            ["130", "130", "256"],
            dense(DType::F16),
            b_repr,
            dense(DType::F32),
            seismic_lang::precision::PrecisionContract::default_fidelity_margin(),
        );
        let (artifact, _, sources, _) = inspect_metal_mma(input, &m32_dev, 130, &sg_spec, |_| true);
        verify_artifact(&artifact).unwrap_or_else(|e| panic!("verify {label} failed: {e}"));
        let StepNode::Kernel(kernel) = &artifact.step_graph().nodes()[0] else {
            panic!("expected kernel for {label}");
        };
        let tp = kernel.tile_pipeline().expect("TilePipelineSpec");
        assert!(
            tp.smem_layout
                .allocations
                .iter()
                .any(|a| a.id == SMEM_SLOT_PIPELINE_SG_STAGE && a.byte_len > 0),
            "{label}: Metal 3.2 masked-store pipeline must plan {SMEM_SLOT_PIPELINE_SG_STAGE}"
        );
        let [source] = sources.as_slice() else {
            panic!("expected one Metal kernel")
        };
        assert_eq!(source.dynamic_smem_bytes, 0);
        let emitted_smem = source
            .payload
            .as_text()
            .expect("MSL source")
            .split_once("threadgroup uint8_t smem_arena[")
            .expect("static SMEM arena")
            .1
            .split_once(']')
            .expect("arena length")
            .0
            .parse::<u32>()
            .expect("literal arena size");
        let priced_smem = tp.smem_layout.total_smem_bytes;
        assert!(
            emitted_smem <= priced_smem,
            "{label}: emitted Metal workgroup SMEM ({emitted_smem} B) exceeds priced total_smem_bytes ({priced_smem} B)"
        );
    }

    // 4. Metal 4.0 NAX must NOT charge `SMEM_SLOT_PIPELINE_SG_STAGE`.
    let nax_spec = test_metal_atom(
        32,
        32,
        32,
        MatrixElem::F16,
        MatrixElem::F16,
        MatrixElem::F32,
    );
    let nax_dev = test_metal_device_spec(10, 4, 0, vec![nax_spec.clone()]);
    let input = crate::contraction::linear(
        ["256", "256", "256"],
        dense(DType::F16),
        dense(DType::F16),
        dense(DType::F32),
        seismic_lang::precision::PrecisionContract::default_fidelity_margin(),
    );
    let (artifact, _, _, _) = inspect_metal_mma(input, &nax_dev, 256, &nax_spec, |_| true);
    let StepNode::Kernel(kernel) = &artifact.step_graph().nodes()[0] else {
        panic!("expected NAX kernel");
    };
    let tp = kernel.tile_pipeline().expect("NAX TilePipelineSpec");
    assert!(
        !tp.smem_layout
            .allocations
            .iter()
            .any(|a| a.id == SMEM_SLOT_PIPELINE_SG_STAGE),
        "Metal 4.0 NAX must not plan {SMEM_SLOT_PIPELINE_SG_STAGE}"
    );
}

#[test]
fn apple10_nax_quantized_projection_stages_converted_output_in_planned_c_slot() {
    use seismic_lang::{registry::dense, types::DType};
    use seismic_operand::OperandFormat;
    use seismic_schedule::planning::providers::contract_map::{
        SMEM_SLOT_MMA_EPILOGUE_C, SMEM_SLOT_PIPELINE_A_CODE, SMEM_SLOT_PIPELINE_B_CODE,
    };

    let atom = test_metal_atom(32, 32, 32, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32);
    let device = test_metal_device_spec(10, 4, 0, vec![atom.clone()]);
    let input = crate::contraction::linear(
        ["256", "2048", "2560"],
        dense(DType::F16),
        OperandFormat::from_registry_name("gguf_q4_k").unwrap().repr(),
        dense(DType::F16),
        seismic_lang::precision::PrecisionContract::default_fidelity_margin(),
    );
    // A single staged Q4 weight panel cannot hold even one 32x32 F32
    // fragment. The conversion must therefore have its own phase in the plan.
    let fragment = 32 * 32 * 4;
    let (artifact, _, sources, _) = inspect_metal_mma(input, &device, 256, &atom, |tp| {
        tp.smem_layout.allocation(SMEM_SLOT_PIPELINE_A_CODE).is_some()
            && tp.smem_layout.allocation(SMEM_SLOT_PIPELINE_B_CODE)
                .is_some_and(|slot| slot.byte_len < fragment)
    });
    seismic_schedule::verify_artifact(&artifact).expect("verified M5 projection");
    let seismic_schedule::StepNode::Kernel(kernel) = &artifact.step_graph().nodes()[0] else {
        panic!("expected projection kernel");
    };
    let tp = kernel.tile_pipeline().expect("NAX projection");
    let slot = tp.smem_layout.allocation(SMEM_SLOT_MMA_EPILOGUE_C).expect("conversion");
    assert_eq!(slot.byte_len, tp.fragment_ownership().active_subgroups() * fragment);
    let msl = sources[0].payload.as_text().expect("MSL projection");
    let emitted = msl.split_once("threadgroup uint8_t smem_arena[").unwrap().1
        .split_once(']').unwrap().0.parse::<u32>().unwrap();
    assert!(emitted <= tp.smem_layout.total_smem_bytes);
}
