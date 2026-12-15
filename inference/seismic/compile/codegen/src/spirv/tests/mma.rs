use super::*;

#[test]
fn spirv_mma_fold_s32_to_f32_validates_with_spirv_val_and_zero_smem() {
    let target = SpirvTarget::vulkan_1_3_coop_mat();
    let e = SpirvEmitter::new(target, "fold_s32_spv", DirectLaunchAbi::new(1, 0));
    e.set_kernel_meta(KernelMeta {
        block_threads: 32,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
        max_smem_bytes: 2048,
        pdl_policy: crate::PdlPolicy::disabled(),
    });
    let s32_spec = test_coop_mat_atom(MatrixElem::S8, MatrixElem::S8, MatrixElem::S32, false);
    let f32_spec = test_coop_mat_atom(MatrixElem::F16, MatrixElem::F16, MatrixElem::F32, false);
    let smem_a = e.shared_alloc("a_s8", 16, 16 * 16);
    let smem_b = e.shared_alloc("b_s8", 16, 16 * 16);
    let acc_s32 = e.coop_mat_zero(&s32_spec).expect("s32 zero");
    let acc_f32 = e.coop_mat_zero(&f32_spec).expect("f32 zero");
    let a_op = MmaOperand::SmemTile {
        offset: smem_a,
        row_stride_bytes: 16,
        transpose: false,
        elem_dtype: MatrixElem::S8,
    };
    let b_op = MmaOperand::SmemTile {
        offset: smem_b,
        row_stride_bytes: 16,
        transpose: false,
        elem_dtype: MatrixElem::S8,
    };
    let mut acc_s32 = e
        .coop_mat_step(&s32_spec, &a_op, &b_op, acc_s32, None)
        .expect("coopmat s8 step");
    let mut acc_f32 = acc_f32;
    e.coop_mat_fold_s32_to_f32(
        &s32_spec,
        &f32_spec,
        &mut acc_s32,
        &mut acc_f32,
        crate::MmaFoldScales::Uniform {
            scale_a: e.const_f32(0.25),
            scale_b: e.const_f32(0.5),
            bias: Some(e.const_f32(-0.125)),
        },
    )
    .expect("coop_mat_fold_s32_to_f32");
    // Non-uniform scales must fail closed on opaque SPV_KHR_cooperative_matrix.
    let err = e
        .coop_mat_fold_s32_to_f32(
            &s32_spec,
            &f32_spec,
            &mut acc_s32,
            &mut acc_f32,
            crate::MmaFoldScales::Fragment2x2 {
                a_scales: [e.const_f32(1.0), e.const_f32(2.0)],
                b_scales: [e.const_f32(1.0), e.const_f32(3.0)],
                biases: None,
            },
        )
        .expect_err("non-uniform scales must fail closed on SPIR-V cooperative matrix");
    assert!(err.contains("opaque element coordinate mapping"), "unexpected error: {err}");
    let module = e.finish();
    validate_with_spirv_val(&module);

    let decoded = decode_words(&module.words);
    assert!(
        decoded.iter().any(|i| i.opcode == op::CONVERT_S_TO_F),
        "expected OpConvertSToF on cooperative matrix"
    );
    assert!(
        decoded.iter().any(|i| i.opcode == op::MATRIX_TIMES_SCALAR),
        "expected OpMatrixTimesScalar on cooperative matrix"
    );
    assert!(
        decoded.iter().any(|i| i.opcode == op::COMPOSITE_CONSTRUCT),
        "expected OpCompositeConstruct bias splat on cooperative matrix"
    );
    assert!(
        !decoded.iter().any(|i| i.opcode == op::COOPERATIVE_MATRIX_STORE_KHR),
        "mma_fold_s32_to_f32 must emit 0 SMEM/global cooperative matrix stores"
    );
    assert!(
        !decoded.iter().any(|i| i.opcode == op::CONTROL_BARRIER),
        "mma_fold_s32_to_f32 must emit 0 barriers"
    );
}

#[test]
fn spirv_s8_coop_mat_saturating_accumulation_emits_bit_0x10_and_validates() {
    let target = SpirvTarget::vulkan_1_3_coop_mat();
    let e = SpirvEmitter::new(target, "s8_sat_spv", DirectLaunchAbi::new(1, 0));
    e.set_kernel_meta(KernelMeta {
        block_threads: 32,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
        max_smem_bytes: 2048,
        pdl_policy: crate::PdlPolicy::disabled(),
    });
    let s32_spec = test_coop_mat_atom(MatrixElem::S8, MatrixElem::S8, MatrixElem::S32, true);
    let smem_a = e.shared_alloc("a_s8", 16, 16 * 16);
    let smem_b = e.shared_alloc("b_s8", 16, 16 * 16);
    let acc_s32 = e.coop_mat_zero(&s32_spec).expect("s32 zero");
    let a_op = MmaOperand::SmemTile {
        offset: smem_a,
        row_stride_bytes: 16,
        transpose: false,
        elem_dtype: MatrixElem::S8,
    };
    let b_op = MmaOperand::SmemTile {
        offset: smem_b,
        row_stride_bytes: 16,
        transpose: false,
        elem_dtype: MatrixElem::S8,
    };
    let _acc_s32 = e
        .coop_mat_step(&s32_spec, &a_op, &b_op, acc_s32, None)
        .expect("coopmat s8 saturating step");
    let module = e.finish();
    validate_with_spirv_val(&module);

    let decoded = decode_words(&module.words);
    let mul_add = decoded
        .iter()
        .find(|i| i.opcode == op::COOPERATIVE_MATRIX_MUL_ADD_KHR)
        .expect("expected OpCooperativeMatrixMulAddKHR");
    assert_eq!(
        mul_add.operands.last().copied(),
        Some(COOP_SIGNED_ALL | COOP_SATURATING_ACCUMULATION),
        "expected SaturatingAccumulation bit 0x10 alongside COOP_SIGNED_ALL"
    );
}

#[test]
fn spirv_mma_fold_s32_to_f32_smem_staged_per_row_col_wave32_and_wave64() {
    for sg_size in [32u32, 64u32] {
        let mut target = SpirvTarget::vulkan_1_3_coop_mat();
        target.subgroup_size = sg_size;
        let e = SpirvEmitter::new(
            target,
            &format!("fold_s32_per_rc_w{sg_size}"),
            DirectLaunchAbi::new(3, 0),
        );
        e.set_kernel_meta(KernelMeta {
            block_threads: 128,
            min_ctas_per_sm: 1,
            required_min_ctas_per_sm: 1,
            required_subgroup_size: Some(sg_size),
            max_smem_bytes: 16384,
            pdl_policy: crate::PdlPolicy::disabled(),
        });
        let s32_spec =
            test_coop_mat_atom(MatrixElem::S8, MatrixElem::S8, MatrixElem::S32, false);
        let f32_spec =
            test_coop_mat_atom(MatrixElem::F16, MatrixElem::F16, MatrixElem::F32, false);
        let smem_a = e.shared_alloc("a_s8", 16, 16 * 16);
        let smem_b = e.shared_alloc("b_s8", 16, 16 * 16);
        let smem_sa = e.shared_alloc("sa", 16, 16 * 4);
        let smem_sb = e.shared_alloc("sb", 16, 16 * 4);
        let smem_sum_a = e.shared_alloc("sum_a", 16, 16 * 4);
        let smem_bias_b = e.shared_alloc("bias_b", 16, 16 * 4);
        let sg_stage_bytes = (128 / sg_size) * 1024;
        let smem_sg_stage = e.shared_alloc("coopmat_sg_stage", 16, sg_stage_bytes);
        e.bind_mma_subgroup_stage(smem_sg_stage, sg_stage_bytes)
            .expect("bind planned coopmat_sg_stage");

        let a_op = MmaOperand::SmemTile {
            offset: smem_a,
            row_stride_bytes: 16,
            transpose: false,
            elem_dtype: MatrixElem::S8,
        };
        let b_op = MmaOperand::SmemTile {
            offset: smem_b,
            row_stride_bytes: 16,
            transpose: true,
            elem_dtype: MatrixElem::S8,
        };
        let mut acc_s32 = e.coop_mat_zero(&s32_spec).expect("s32 zero");
        let mut acc_f32 = e.coop_mat_zero(&f32_spec).expect("f32 zero");

        // Group 0: PerRowColShared with min_bias
        acc_s32 = e
            .coop_mat_step(&s32_spec, &a_op, &b_op, acc_s32, None)
            .expect("s8 step 0");
        e.coop_mat_fold_s32_to_f32(
            &s32_spec,
            &f32_spec,
            &mut acc_s32,
            &mut acc_f32,
            crate::MmaFoldScales::PerRowColShared {
                scale_a_smem_off: smem_sa,
                scale_b_smem_off: smem_sb,
                min_bias: Some((smem_sum_a, smem_bias_b)),
            },
        )
        .expect("PerRowColShared fold");

        // Group 1: PerRowColGlobal with bias
        acc_s32 = e
            .coop_mat_step(&s32_spec, &a_op, &b_op, acc_s32, None)
            .expect("s8 step 1");
        let base_sa = e.load_buf_base(0);
        let base_sb = e.load_buf_base(1);
        let base_bias = e.load_buf_base(2);
        e.coop_mat_fold_s32_to_f32(
            &s32_spec,
            &f32_spec,
            &mut acc_s32,
            &mut acc_f32,
            crate::MmaFoldScales::PerRowColGlobal {
                scale_a_base: base_sa,
                scale_a_byte_off: e.const_u32(0),
                scale_b_base: base_sb,
                scale_b_byte_off: e.const_u32(0),
                bias: Some((base_bias, e.const_u32(0), e.const_u32(16))),
            },
        )
        .expect("PerRowColGlobal fold");

        // Tail masked global store reusing the same per-subgroup SMEM stage.
        e.coop_mat_store_global_masked(
            &f32_spec,
            &acc_f32,
            base_bias,
            e.const_u32(0),
            e.const_u64(16 * 4),
            e.const_u32(7),
            e.const_u32(16),
        )
        .expect("masked store");

        let module = e.finish();
        validate_with_spirv_val(&module);

        let decoded = decode_words(&module.words);
        let store_count = decoded
            .iter()
            .filter(|i| i.opcode == op::COOPERATIVE_MATRIX_STORE_KHR)
            .count();
        let load_count = decoded
            .iter()
            .filter(|i| i.opcode == op::COOPERATIVE_MATRIX_LOAD_KHR)
            .count();
        let cvt_count = decoded
            .iter()
            .filter(|i| i.opcode == op::CONVERT_S_TO_F)
            .count();
        let barrier_count = decoded
            .iter()
            .filter(|i| i.opcode == op::CONTROL_BARRIER)
            .count();
        assert!(
            store_count >= 2,
            "Wave{sg_size}: expected SMEM CoopMat stores for PerRowCol folds, got {store_count}"
        );
        assert!(
            load_count >= 6,
            "Wave{sg_size}: expected A/B + F32-reload CoopMat loads, got {load_count}"
        );
        assert!(
            cvt_count >= 2,
            "Wave{sg_size}: expected scalar OpConvertSToF in SMEM folds, got {cvt_count}"
        );
        // 3 subgroup barriers per fold * 2 folds + 2 subgroup barriers in tail store = 8
        assert!(
            barrier_count >= 8,
            "Wave{sg_size}: expected >= 8 uniform subgroup barriers protecting load/read/reuse, got {barrier_count}"
        );
        assert!(
            !decoded.iter().any(|i| i.opcode == op::COMPOSITE_EXTRACT),
            "Wave{sg_size}: SMEM-staged fold must emit 0 OpCompositeExtract instructions"
        );
        assert!(
            decoded
                .iter()
                .any(|i| i.opcode == op::CAPABILITY && i.operands == [cap::GROUP_NON_UNIFORM]),
            "Wave{sg_size}: SMEM-staged fold must declare Capability GroupNonUniform"
        );
        assert!(
            decoded.iter().any(|i| i.opcode == op::DECORATE
                && i.operands.len() == 3
                && i.operands[1] == dec::BUILT_IN
                && i.operands[2] == builtin::SUBGROUP_ID),
            "Wave{sg_size}: SMEM-staged fold must use BuiltIn SubgroupId (40)"
        );
        assert!(
            decoded.iter().any(|i| i.opcode == op::DECORATE
                && i.operands.len() == 3
                && i.operands[1] == dec::BUILT_IN
                && i.operands[2] == builtin::SUBGROUP_LOCAL_INVOCATION_ID),
            "Wave{sg_size}: SMEM-staged fold must use BuiltIn SubgroupLocalInvocationId (41)"
        );
        assert!(
            !decoded.iter().any(|i| i.opcode == op::DECORATE
                && i.operands.len() == 3
                && i.operands[1] == dec::BUILT_IN
                && i.operands[2] == builtin::LOCAL_INVOCATION_ID),
            "Wave{sg_size}: SMEM-staged fold must not infer subgroup ID/lane from LocalInvocationId"
        );
    }
}

#[test]
fn mg54kc_2_spirv_coopmat_stage_consumes_planned_smem_without_raw_bypass() {
    use crate::lower::{lower_scheduled_kernel, LoweringContext};
    use seismic_lang::registry::dense;
    use seismic_lang::types::DType;
    use seismic_operand::recipe::{
        MatrixAtomScope, MatrixAtomSpec, MatrixLayoutTransparency, MatrixScaleSupport,
        StorageCapabilities, SubgroupContract, SubgroupOps,
    };
    use seismic_operand::{
        DeviceCapabilities, DeviceSpec, DialectVersionFloor, HardExecutionLimits, HostNode,
        MatrixElem, MemoryBackingKind, MemoryLevelSpec, OnChipHierarchySpec, OperandFormat,
        PhysicalIdentity,
    };
    use seismic_schedule::planning::providers::contract_map::SMEM_SLOT_PIPELINE_SG_STAGE;
    use seismic_schedule::{
        verify_artifact, ScheduleProgramOptions, StepNode,
    };

    // 1. Direct unit check: tail masked store without bound planned slot fails closed.
    let e_unbound = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3_coop_mat(),
        "spv_unbound_tail",
        DirectLaunchAbi::new(1, 0),
    );
    e_unbound.set_kernel_meta(KernelMeta {
        block_threads: 128,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
        max_smem_bytes: 32_768,
        pdl_policy: crate::PdlPolicy::disabled(),
    });
    let f32_spec = test_coop_mat_atom(MatrixElem::F16, MatrixElem::F16, MatrixElem::F32, false);
    let acc = e_unbound.coop_mat_zero(&f32_spec).expect("zero");
    let dst = e_unbound.load_buf_base(0);
    let err = e_unbound
        .coop_mat_store_global_masked(
            &f32_spec,
            &acc,
            dst,
            e_unbound.const_u32(0),
            e_unbound.const_u64(64),
            e_unbound.const_u32(13),
            e_unbound.const_u32(11),
        )
        .expect_err("unbound tail masked store must fail closed");
    assert!(
        err.contains("bind_mma_subgroup_stage"),
        "unexpected unbound error: {err}"
    );

    // 2. Statically full interior tile (valid_m=16, valid_n=16) emits direct
    //    OpCooperativeMatrixStoreKHR with 0 Workgroup staging SMEM.
    let e_full = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3_coop_mat(),
        "spv_static_full_tile",
        DirectLaunchAbi::new(1, 0),
    );
    e_full.set_kernel_meta(KernelMeta {
        block_threads: 128,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
        max_smem_bytes: 0,
        pdl_policy: crate::PdlPolicy::disabled(),
    });
    let acc_f = e_full.coop_mat_zero(&f32_spec).expect("zero");
    let dst_f = e_full.load_buf_base(0);
    e_full
        .coop_mat_store_global_masked(
            &f32_spec,
            &acc_f,
            dst_f,
            e_full.const_u32(0),
            e_full.const_u64(64),
            e_full.const_u32(16),
            e_full.const_u32(16),
        )
        .expect("static full tile needs no staging slot");
    let full_mod = e_full.try_finish().expect("try_finish full tile");
    assert_eq!(
        full_mod.smem_bytes, 0,
        "static full interior tile must allocate 0 Workgroup staging SMEM"
    );
    validate_with_spirv_val(&full_mod);

    // 3. Full scheduled+lowered Vulkan SPIR-V masked-store contractions (dense F16->F32
    //    and quantized gguf_q8_0): emitted Workgroup SMEM <= priced total_smem_bytes.
    let matrix_atoms = vec![
        MatrixAtomSpec::new_dense(
            16,
            16,
            16,
            MatrixElem::F16,
            MatrixElem::F16,
            MatrixElem::F32,
            MatrixAtomScope::Subgroup,
            Some(32),
            MatrixLayoutTransparency::OpaqueCooperative,
        ),
        MatrixAtomSpec {
            m: 16,
            n: 16,
            k: 16,
            a: MatrixElem::S8,
            b: MatrixElem::S8,
            acc: MatrixElem::S32,
            scope: MatrixAtomScope::Subgroup,
            required_subgroup_size: Some(32),
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::OpaqueCooperative,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: None,
            loader_b: None,
        },
    ];
    let make_vk_device = |max_smem: u32| {
        DeviceSpec::try_new(
            PhysicalIdentity::Registry(1),
            DeviceCapabilities {
                subgroup: SubgroupContract::GuaranteedFixed(32),
                subgroup_ops: SubgroupOps::FULL,
                matrix_atoms: matrix_atoms.clone(),
                packed_dots: Vec::new(),
                storage: StorageCapabilities {
                    storage_buffer_16bit: true,
                    workgroup_16bit: true,
                    workgroup_explicit_layout_16bit: true,
                    buffer_device_address: true,
                    shader_int64: true,
                    shader_int8: true,
                    shader_int16: true,
                    shader_float16: true,
                    ..StorageCapabilities::default()
                },
                float_controls: FloatControlCapabilities::default(),
                execution_mode_edges: Vec::new(),
            },
            HardExecutionLimits {
                max_threads_per_cta: 1024,
                max_local_size: [1024, 1024, 64],
                residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                    max_ctas_per_sm: 16,
                    max_warps_per_sm: 32,
                    max_regs_per_thread: 256,
                    max_regs_per_sm: 65_536,
                    reg_alloc_granularity: 8,
                }),
                max_smem_bytes_per_cta: max_smem,
                max_static_smem_bytes_per_cta: max_smem,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 256,
                max_grid_dim: [65535, 65535, 65535],
                min_buffer_alignment_bytes: 16,
                supports_in_dispatch_host_poll: false,
                max_subgroups_per_cta: None,
            },
            DialectVersionFloor::VulkanSpirv {
                api_major: 1,
                api_minor: 3,
                spirv_major: 1,
                spirv_minor: 6,
            },
            OnChipHierarchySpec {
                memory_levels: vec![
                    MemoryLevelSpec {
                        role: seismic_operand::MemoryLevelRole::Workgroup,
                        level_name: "workgroup".into(),
                        backing: MemoryBackingKind::Dedicated,
                        capacity_bytes: Some(u64::from(max_smem)),
                        shared_pool_id: None,
                    },
                    MemoryLevelSpec {
                        role: seismic_operand::MemoryLevelRole::Dram,
                        level_name: "dram".into(),
                        backing: MemoryBackingKind::Dedicated,
                        capacity_bytes: None,
                        shared_pool_id: None,
                    },
                ],
                shared_pools: vec![],
                host_numa_node: HostNode::Node(0),
                execution_domain_ids: (0..96).collect(),
            },
        )
        .expect("valid Vulkan 1.3 DeviceSpec")
    };

    for (label, b_repr, max_smem, expect_sg_slot) in [
        ("dense_f16", dense(DType::F16), 65_536u32, true),
        (
            "gguf_q8_0_tight_sg_fold",
            OperandFormat::from_registry_name("gguf_q8_0")
                .expect("gguf_q8_0")
                .repr(),
            16_384u32,
            true,
        ),
    ] {
        let device = make_vk_device(max_smem);
        let input = crate::contraction::linear(
            ["130", "130", "256"], dense(DType::F16), b_repr, dense(DType::F32),
            seismic_lang::precision::PrecisionContract::default_fidelity_margin(),
        );
        let options = ScheduleProgramOptions::for_device(&device).with_row_range(130..131);
        let (artifact, lowered, _, _) = seismic_runtime::execution::compile::inspect_program(
            &input, &device, &options,
        ).expect("compile Vulkan contraction");
        let program = lowered.program;
        verify_artifact(&artifact).unwrap_or_else(|e| panic!("verify {label} failed: {e}"));
        let StepNode::Kernel(kernel) = &artifact.step_graph().nodes()[0] else {
            panic!("expected kernel for {label}");
        };
        let tp = kernel.tile_pipeline().expect("TilePipelineSpec");
        let mut ctx = LoweringContext::default().with_program(&program);
        for (ord, decl) in program.tensors.iter().enumerate() {
            ctx.abi.tensor_ordinals.entry(decl.id).or_insert(ord);
        }
        let emitter = SpirvEmitter::new(
            SpirvTarget::vulkan_1_3_coop_mat().with_max_smem_bytes(max_smem),
            &format!("vk_{label}_budget"),
            ctx.direct_launch_abi(),
        );
        lower_scheduled_kernel(&emitter, kernel, &ctx)
            .unwrap_or_else(|e| panic!("lower {label} failed: {e}"));
        let spv_mod = emitter.try_finish().expect("try_finish");
        let priced_smem = tp.smem_layout.total_smem_bytes;
        assert!(
            spv_mod.smem_bytes <= priced_smem,
            "{label}: emitted SPIR-V Workgroup SMEM ({} B) exceeds priced total_smem_bytes ({priced_smem} B)",
            spv_mod.smem_bytes
        );
        if expect_sg_slot {
            assert!(
                tp.smem_layout
                    .allocations
                    .iter()
                    .any(|a| a.id == SMEM_SLOT_PIPELINE_SG_STAGE && a.byte_len > 0),
                "{label}: Vulkan masked-store/SubgroupSmemStaged pipeline must plan {SMEM_SLOT_PIPELINE_SG_STAGE}"
            );
        }
        validate_with_spirv_val(&spv_mod);
    }
}

#[test]
fn spirv_mma_load_tile_hoists_coopmat_loads_and_passes_spirv_val() {
    let e = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3_coop_mat(),
        "spv_mma_load_tile_hoist",
        DirectLaunchAbi::new(1, 0),
    );
    e.set_kernel_meta(KernelMeta {
        block_threads: 32,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
        max_smem_bytes: 8192,
        pdl_policy: crate::PdlPolicy::disabled(),
    });
    let smem_a = e.shared_alloc("a_f16", 16, 2048);
    let smem_b = e.shared_alloc("b_f16", 16, 4096);
    let spec = test_coop_mat_atom(MatrixElem::F16, MatrixElem::F16, MatrixElem::F32, false);

    // Hoist 2 A tiles and 4 B tiles out of a 2 x 4 = 8 MMA step loop:
    // must emit 2 + 4 = 6 OpCooperativeMatrixLoadKHR instead of 2 * 8 = 16.
    let mut a_frags = Vec::new();
    for mp in 0..2u32 {
        let off = e.add_u32(smem_a, e.const_u32(mp * 512));
        let op_a = MmaOperand::SmemTile {
            offset: off,
            row_stride_bytes: 32,
            transpose: false,
            elem_dtype: MatrixElem::F16,
        };
        let frag = e
            .mma_load_tile(&spec, MmaFragRole::A, &op_a)
            .expect("mma_load_tile A")
            .expect("SPIR-V mma_load_tile must return Some(SpirvMmaFrag)");
        a_frags.push(MmaOperand::OpaqueFragment(frag));
    }

    let mut b_frags = Vec::new();
    for np in 0..4u32 {
        let off = e.add_u32(smem_b, e.const_u32(np * 512));
        let op_b = MmaOperand::SmemTile {
            offset: off,
            row_stride_bytes: 32,
            transpose: true,
            elem_dtype: MatrixElem::F16,
        };
        let frag = e
            .mma_load_tile(&spec, MmaFragRole::B, &op_b)
            .expect("mma_load_tile B")
            .expect("SPIR-V mma_load_tile must return Some(SpirvMmaFrag)");
        b_frags.push(MmaOperand::OpaqueFragment(frag));
    }

    // Role mismatch must fail closed.
    let acc_check = e.mma_zero(&spec).expect("zero");
    let role_err = e
        .mma_step(&spec, &b_frags[0], &b_frags[0], acc_check, None)
        .expect_err("passing B fragment as A must fail closed");
    assert!(
        role_err.contains("OpaqueFragment mismatch"),
        "unexpected role mismatch error: {role_err}"
    );

    let dst = e.load_buf_base(0);
    for mp in 0..2usize {
        for np in 0..4usize {
            let acc = e.mma_zero(&spec).expect("zero");
            let acc = e
                .mma_step(&spec, &a_frags[mp], &b_frags[np], acc, None)
                .expect("mma_step with hoisted fragments");
            let out_off = e.const_u32(((mp * 4 + np) * 16 * 16 * 4) as u32);
            e.coop_mat_store_global_masked(
                &spec,
                &acc,
                dst,
                out_off,
                e.const_u64(64),
                e.const_u32(16),
                e.const_u32(16),
            )
            .expect("store full tile");
        }
    }

    let module = e.try_finish().expect("try_finish hoisted mma_load_tile");
    let insts = decode_words(&module.words);
    let load_count = insts
        .iter()
        .filter(|i| i.opcode == op::COOPERATIVE_MATRIX_LOAD_KHR)
        .count();
    let mma_count = insts
        .iter()
        .filter(|i| i.opcode == op::COOPERATIVE_MATRIX_MUL_ADD_KHR)
        .count();
    assert_eq!(mma_count, 8, "expected 2x4 = 8 OpCooperativeMatrixMulAddKHR");
    assert_eq!(
        load_count, 6,
        "expected 2 + 4 = 6 hoisted OpCooperativeMatrixLoadKHR (not 16), got {load_count}"
    );
    validate_with_spirv_val(&module);
}

#[test]
fn spirv_coopmat_load_and_store_propagate_awaited_volatile_coherence() {
    let e = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3_coop_mat(),
        "spv_coopmat_awaited_volatile",
        DirectLaunchAbi::new(3, 0),
    );
    e.set_kernel_meta(KernelMeta {
        block_threads: 32,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
        max_smem_bytes: 0,
        pdl_policy: crate::PdlPolicy::disabled(),
    });
    e.set_buffer_coherence(0, StorageCoherence::Awaited);
    e.set_buffer_coherence(1, StorageCoherence::DeviceLocal);
    e.set_buffer_coherence(2, StorageCoherence::Awaited);

    let base_a = e.load_buf_base(0);
    let base_b = e.load_buf_base(1);
    let base_c = e.load_buf_base(2);
    let spec = test_coop_mat_atom(MatrixElem::F16, MatrixElem::F16, MatrixElem::F32, false);
    let acc = e.mma_zero(&spec).unwrap();
    let op_a = MmaOperand::DeviceTensorTile {
        base: base_a,
        byte_offset: e.const_u64(0),
        rows: e.const_u32(16),
        cols: e.const_u32(16),
        row_stride_elems: e.const_u32(16),
        transpose: false,
        elem_dtype: MatrixElem::F16,
        access_mode: seismic_schedule::AccessMode::Streaming,
    };
    let op_b = MmaOperand::DeviceTensorTile {
        base: base_b,
        byte_offset: e.const_u64(0),
        rows: e.const_u32(16),
        cols: e.const_u32(16),
        row_stride_elems: e.const_u32(16),
        transpose: false,
        elem_dtype: MatrixElem::F16,
        access_mode: seismic_schedule::AccessMode::Streaming,
    };
    let acc = e.mma_step(&spec, &op_a, &op_b, acc, None).unwrap();
    e.mma_store_global_masked(
        &spec,
        &acc,
        base_c,
        e.const_u32(0),
        e.const_u64(64),
        e.const_u32(16),
        e.const_u32(16),
    )
    .unwrap();

    let module = e.try_finish().expect("try_finish");
    validate_with_spirv_val(&module);
    let insts = decode_words(&module.words);
    let loads: Vec<u32> = insts
        .iter()
        .filter(|i| i.opcode == op::COOPERATIVE_MATRIX_LOAD_KHR)
        .map(|i| i.operands[5])
        .collect();
    assert_eq!(
        loads,
        vec![
            // Awaited A: Volatile | Aligned | NonPrivatePointer (no NonTemporal).
            MEM_ACCESS_VOLATILE | MEM_ACCESS_ALIGNED | MEM_ACCESS_NON_PRIVATE_POINTER,
            // DeviceLocal Streaming B: Aligned | NonTemporal | NonPrivatePointer.
            MEM_ACCESS_ALIGNED | MEM_ACCESS_NONTEMPORAL | MEM_ACCESS_NON_PRIVATE_POINTER,
        ]
    );
    let store = insts
        .iter()
        .find(|i| i.opcode == op::COOPERATIVE_MATRIX_STORE_KHR)
        .expect("OpCooperativeMatrixStoreKHR");
    assert_eq!(
        store.operands[4],
        MEM_ACCESS_VOLATILE | MEM_ACCESS_ALIGNED | MEM_ACCESS_NON_PRIVATE_POINTER
    );
}
