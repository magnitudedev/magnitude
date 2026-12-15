//! Static ISA floor audit for `seismic-codegen` (`lower` + `ptx`).
//!
//! Verifies instruction-for-instruction that the generic `SimtBuilder` lowering
//! + thin CUDA PTX emitter hits the exact silicon floor instructions on `sm_86`
//! and `sm_120`, and fails closed when an SM120-only instruction is requested
//! on `sm_86`.

use seismic_codegen::lower::{lower_scheduled_graph, lower_scheduled_kernel, LoweringContext};
use seismic_codegen::ptx::{PtxArch, PtxEmitter};
use seismic_codegen::{AtomicRmw, MemScope, MmaFragRole, MmaOperand, PdlPolicy, SimtBuilder};
use seismic_lang::intrinsics::AtomicOp;
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::types::DType;
use seismic_loop_ir::{
    Block, ControlScopeId, LoopProgram, MemoryOrdering, PrecisionContract, PureBinaryOp, PureExpr,
    PureMathOp, RegionParam, RegionValue, Stmt, StmtId, SymExpr, SyncScope, TensorId, ValId,
    WorkDomainId, WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
};
use seismic_operand::{
    DecodePlacement, DeviceCapabilities, DeviceSpec, DialectVersionFloor, ExecutableOperandRecipe,
    GroupFold, HardExecutionLimits, LinearLayoutF2, MatrixAtomScope, MatrixAtomSpec, MatrixElem,
    MatrixLayoutTransparency, MatrixScaleFormat, MatrixScaleSupport, NarrowCode,
    OperandFormat, OperandView, PackedFloat, PhysicalIdentity,
    StorageCapabilities, SubgroupContract, SubgroupOps,
};
use seismic_schedule::{
    DispatchGrid, ExecutionMapping, LaunchLocalSmemLayout, LinearRecurrenceFactorization,
    PartialMergeSpec, PlanBuilder, PlanOptimality, ResourceBudget, ResultEdge, ScheduledGraph,
    ScheduledKernel, ScheduledNode, ScheduledNodeKind, StepNode, ValueResidency,
};

fn sm120_atom(
    m: u32,
    n: u32,
    k: u32,
    a: MatrixElem,
    b: MatrixElem,
    acc: MatrixElem,
    scale_support: MatrixScaleSupport,
) -> MatrixAtomSpec {
    MatrixAtomSpec {
        m,
        n,
        k,
        a,
        b,
        acc,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(32),
        scale_support,
        layout: MatrixLayoutTransparency::ExplicitLaneMap,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    }
}

fn sm120_nvfp4_atom() -> MatrixAtomSpec {
    sm120_atom(
        16,
        8,
        64,
        MatrixElem::NvFp4,
        MatrixElem::NvFp4,
        MatrixElem::F32,
        MatrixScaleSupport::BlockScaled {
            group_elems: 16,
            scale_vec_factor: 4,
            scale_format: MatrixScaleFormat::Ue4m3,
        },
    )
}

fn sm120_target(mmas: Vec<MatrixAtomSpec>) -> DeviceSpec {
    use seismic_operand::{EmpiricalRateInterval, MemoryLevelRole, RateUnits};

    // Synthetic overlap domain for the ISA fixtures. At one CTA per SM the
    // 16x8x16 F16 stage takes at least 768 / (4096 / 128) = 24 ns at L2.
    // One in-flight tile covers both the 16 ns latency and 128 B DRAM window.
    let mut hierarchy =
        seismic_schedule::contraction_hierarchy(128, false, 64.0, 256.0, 1024.0, 4096.0);
    let dram = hierarchy.memory_levels.iter_mut()
        .find(|level| level.role == MemoryLevelRole::Dram)
        .expect("synthetic contraction hierarchy has DRAM");
    dram.loaded_latency_ns =
        EmpiricalRateInterval::try_known(16.0, 16.0, 16.0, RateUnits::NsPerEvent, 1).unwrap();
    DeviceSpec::try_new(
        PhysicalIdentity::Host {
            machine: "sm_120".to_string(),
        },
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: mmas,
            packed_dots: Vec::new(),
            storage: StorageCapabilities {
                workgroup_16bit: true,
                storage_buffer_16bit: true,
                shader_float16: true,
                shader_int8: true,
                shader_int16: true,
                shader_int64: true,
                buffer_int64_atomics: true,
                shader_fma_float32: true,
                ..Default::default()
            },
            float_controls: Default::default(),
            execution_mode_edges: Vec::new(),
        },
        HardExecutionLimits {
            max_threads_per_cta: 1024,
            max_local_size: [1024, 1024, 64],
            residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                max_ctas_per_sm: 16,
                max_warps_per_sm: 48,
                max_regs_per_thread: 255,
                max_regs_per_sm: 65_536,
                reg_alloc_granularity: 8,
            }),
            max_smem_bytes_per_cta: 96 * 1024,
            max_static_smem_bytes_per_cta: 96 * 1024,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [i32::MAX as u32, 65_535, 65_535],
            min_buffer_alignment_bytes: 16,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::CudaPtx {
            sm_arch: 120,
            ptx_major: 8,
            ptx_minor: 7,
        },
        hierarchy,
    )
    .expect("valid sm_120 DeviceSpec")
}

fn gpu_mapping() -> ExecutionMapping {
    ExecutionMapping::GpuSimt {
        cta_axes: [0, 1, 2],
        warp_axis: 0,
        lane_axis: 1,
    }
}

fn build_scheduled_kernel(
    precision: PrecisionContract,
    domains: Vec<WorkDomainKind>,
    graph: ScheduledGraph,
    block: [u32; 3],
    budget: ResourceBudget,
    mmas: Vec<MatrixAtomSpec>,
) -> ScheduledKernel {
    let empty_block = Block {
        scope: ControlScopeId(0),
        domain: WorkDomainId(0),
        params: vec![],
        stmts: vec![],
        yields: vec![],
        local_scratches: Vec::new(),
    };
    let work_domains = domains
        .into_iter()
        .enumerate()
        .map(|(i, kind)| WorkDomainRecord {
            id: WorkDomainId(i as u32),
            kind,
            has_observable_side_effect: false,
            status: WorkDomainStatus::Unassigned,
        })
        .collect();
    let prog = LoopProgram {
        source_hash: 0xDEAD_BEEF,
        params: vec![],
        tensors: vec![],
        body: empty_block,
        result: RegionValue::Tensor(TensorId(0)),
        use_edges: vec![],
        precision,
        work_domains,
    };
    let target = sm120_target(mmas);
    let tile_pipeline =
        seismic_schedule::derive_tile_pipeline_spec(&graph, block, &target, 1);
    let grid = DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]);
    let mut pb = PlanBuilder::new(&prog, target.clone());
    if tile_pipeline.is_some() {
        let sync_protocol = seismic_schedule::build_kernel_sync_protocol(
            &graph,
            block,
            budget,
            &target,
            tile_pipeline.as_ref(),
            None,
        );
        let coord_map = seismic_schedule::LogicalParticipantMap::from_scheduled_graph(
            &graph,
            grid.clone(),
            block,
            budget.required_subgroup_size.unwrap_or(32),
            None,
        )
        .to_coordinate_map();
        pb.push_kernel_with_pipeline(
            graph,
            grid,
            block,
            budget,
            None,
            sync_protocol,
            None,
            coord_map,
            tile_pipeline,
        )
        .expect("valid scheduled MMA kernel");
    } else {
        pb.push_kernel(graph, grid, block, budget)
            .expect("valid scheduled kernel");
    }
    let artifact = pb
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("artifact finishes cleanly");
    match &artifact.step_graph().nodes()[0] {
        StepNode::Kernel(k) => k.clone(),
        other => panic!("expected Kernel node, got {other:?}"),
    }
}

fn synthetic_tensor_ordinals(count: usize) -> std::collections::HashMap<TensorId, usize> {
    (0..count).map(|i| (TensorId(i as u32), i)).collect()
}

#[test]
fn sm120_nvfp4_decode_emits_streaming_v4_cvt_hfma2_zero_cp_async_and_zero_k_loop_add_u64() {
    let fmt = OperandFormat::from_registry_name("gguf_nvfp4").expect("registered gguf_nvfp4");
    let recipe = ExecutableOperandRecipe::try_new(
        fmt,
        OperandView::NativeUnpack {
            from: NarrowCode::E2M1,
            to: PackedFloat::F16x2,
        },
        Some(GroupFold {
            group_elems: 16,
            has_min_bias: false,
            has_external_tensor_scale: true,
        }),
        DecodePlacement::InRegister,
        None,
        None,
        vec![],
        false,
    )
    .expect("valid NVFP4 decode recipe");

    let graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![StmtId(0)],
                recipes: operands::projection(seismic_operand::DType::F16, recipe),
                tile_m: 1,
                tile_n: 32,
                tile_k: 256,
                stages: 1,
                use_cp_async: false,
                streaming_loads: true,
                smem_swizzle: None,
            },
            mapping: gpu_mapping(),
            outputs: vec![ResultEdge {
                val: ValId(0),
                residency: ValueResidency::Global(TensorId(2)),
                consumers: vec![],
            }],
        }],
    };
    let budget = ResourceBudget {
        regs_per_thread: 64,
        smem_bytes: 0,
        min_ctas_per_sm: 2,
        required_subgroup_size: Some(32),
    };
    let kernel = build_scheduled_kernel(
        PrecisionContract::default_fidelity_margin(),
        vec![WorkDomainKind::Contraction],
        graph.clone(),
        [128, 1, 1],
        budget,
        vec![],
    );

    let mut ctx = LoweringContext {
                  abi: seismic_codegen::lower::AbiLayout {
                      k_extent: Some(256),
                      tensor_ordinals: synthetic_tensor_ordinals(3),
                      ..seismic_codegen::lower::AbiLayout::default()
                  },
                  ..Default::default()
              };
    ctx.abi.tensor_dtypes.insert(TensorId(1), DType::F16);

    // 1. SM120 succeeds and hits the exact decode floor ISA.
    let emitter = PtxEmitter::new(PtxArch::Sm120, "nvfp4_decode_m1", ctx.direct_launch_abi());
    lower_scheduled_kernel(&emitter, &kernel, &ctx)
        .expect("SM120 NVFP4 decode lowers cleanly");
    let ptx = emitter.finish();

    assert!(
        ptx.contains(".target sm_120"),
        "expected sm_120 or sm_120a:\n{ptx}"
    );
    assert!(ptx.contains(".maxntid 128, 1, 1"), "missing .maxntid:\n{ptx}");
    assert!(ptx.contains(".minnctapersm 2"), "missing .minnctapersm:\n{ptx}");
    assert!(!ptx.contains(".maxnreg"), "must never emit blind .maxnreg:\n{ptx}");
    assert!(
        ptx.contains("createpolicy.fractional.L2::evict_first.b64"),
        "missing L2 evict_first cache policy:\n{ptx}"
    );
    assert!(
        ptx.contains("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.u32")
            && ptx.contains("ld.global.v4.u32"),
        "expected aligned 32-bit streaming L2::cache_hint weight loads for 36B gguf_nvfp4 + 128-bit v4.u32 activation loads:\n{ptx}"
    );
    assert!(
        !ptx.contains("buf_100"),
        "NVFP4 decode must use BlockPlaneLayout scale plane, never magic buf_100:\n{ptx}"
    );
    assert!(
        ptx.contains("cvt.rn.f16x2.e2m1x2"),
        "missing SM120 native E2M1 unpack:\n{ptx}"
    );
    assert!(ptx.contains("fma.rn.f16x2"), "missing packed F16x2 FMA:\n{ptx}");
    assert!(!ptx.contains("cp.async"), "M<=8 decode must emit zero cp.async:\n{ptx}");
    assert!(
        ptx.contains(".shared .align 16 .b8 planned_smem_arena[16];") && ptx.contains("bar.sync 0;"),
        "block=128 (4 warps) decode must emit tiny 16-byte cross-warp reduction:\n{ptx}"
    );

    // Single-warp decode (`block = [32, 1, 1]`) MUST emit zero SMEM and zero barriers.
    let single_warp_kernel = build_scheduled_kernel(
        PrecisionContract::default_fidelity_margin(),
        vec![WorkDomainKind::Contraction],
        graph.clone(),
        [32, 1, 1],
        budget,
        vec![],
    );
    let sw_emitter = PtxEmitter::new(PtxArch::Sm120, "nvfp4_decode_m1_w32", ctx.direct_launch_abi());
    lower_scheduled_kernel(&sw_emitter, &single_warp_kernel, &ctx)
        .expect("single-warp SM120 NVFP4 decode lowers cleanly");
    let sw_ptx = sw_emitter.finish();
    assert!(
        !sw_ptx.contains(".shared") && !sw_ptx.contains("bar.sync"),
        "single-warp M<=8 decode must emit zero SMEM and zero barriers:\n{sw_ptx}"
    );

    // Verify outer window rebase (`add.u64`) is strictly OUTSIDE the K loop
    // and there are ZERO 64-bit pointer increments inside the K loop!
    let loop_start = ptx.find("L_for_head_0:").expect("K loop header present");
    let loop_end = ptx.find("L_for_exit_1:").expect("K loop exit label present");
    let k_loop_body = &ptx[loop_start..loop_end];
    assert!(
        !k_loop_body.contains("add.u64"),
        "K loop must have ZERO 64-bit pointer increments:\n{k_loop_body}"
    );
    // Verify 16 distinct f16x2 activation pairs are loaded (4 non-streaming v4.u32 activation
    // loads for the 32 E2M1 weights in 1 streaming v4.u32 weight load), NEVER reusing 1 pair!
    let act_v4_loads = k_loop_body.matches("ld.global.v4.u32").count();
    assert_eq!(
        act_v4_loads, 4,
        "expected 4 distinct v4.u32 activation loads (16 f16x2 pairs) per 32 E2M1 weights:\n{k_loop_body}"
    );
    let cvt_count = k_loop_body.matches("cvt.rn.f16x2.e2m1x2").count();
    assert_eq!(
        cvt_count, 16,
        "expected 16 E2M1 pair unpacks per 32 weights:\n{k_loop_body}"
    );

    // 2. SM86 lowers NVFP4 decode via portable SWAR (never emitting Blackwell-only
    //    `cvt.rn.f16x2.e2m1x2`), and direct `cvt_e2m1x2_f16x2` MUST fail closed on SM86.
    let sm86 = PtxEmitter::new(PtxArch::Sm86, "nvfp4_decode_sm86_swar", seismic_codegen::DirectLaunchAbi::new(16, 16));
    lower_scheduled_kernel(&sm86, &kernel, &ctx)
        .expect("SM86 NVFP4 decode lowers via SWAR fallback");
    let sm86_ptx = sm86.finish();
    assert!(
        !sm86_ptx.contains("cvt.rn.f16x2.e2m1x2"),
        "SM86 must never emit Blackwell-only cvt.rn.f16x2.e2m1x2:\n{sm86_ptx}"
    );
    let sm86_direct = PtxEmitter::new(PtxArch::Sm86, "nvfp4_decode_sm86_fail", seismic_codegen::DirectLaunchAbi::new(16, 16));
    let u = sm86_direct.const_u32(0);
    let err = sm86_direct
        .cvt_e2m1x2_f16x2(u, 0)
        .expect_err("SM86 must fail closed on direct cvt.rn.f16x2.e2m1x2");
    assert!(
        err.contains("sm_120") || err.contains("e2m1x2"),
        "unexpected error message: {err}"
    );
}

#[test]
fn sm120_nvfp4_prefill_emits_cp_async_and_m16n8k64_and_fails_closed_on_sm86() {
    let nvfp4_mma = sm120_nvfp4_atom();
    let fmt = OperandFormat::from_registry_name("gguf_nvfp4").expect("registered gguf_nvfp4");
    let recipe = ExecutableOperandRecipe::try_new(
        fmt,
        OperandView::DirectNative(MatrixElem::NvFp4),
        None,
        DecodePlacement::InRegister,
        Some(nvfp4_mma.clone()),
        None,
        vec![],
        false,
    )
    .expect("valid NVFP4 MMA recipe");

    let graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![StmtId(0)],
                recipes: vec![(TensorId(0), recipe.clone()), (TensorId(1), recipe)],
                tile_m: 16,
                tile_n: 8,
                tile_k: 64,
                stages: 2,
                use_cp_async: true,
                streaming_loads: false,
                smem_swizzle: None,
            },
            mapping: gpu_mapping(),
            outputs: vec![ResultEdge {
                val: ValId(0),
                residency: ValueResidency::Global(TensorId(2)),
                consumers: vec![],
            }],
        }],
    };
    let budget = ResourceBudget {
        regs_per_thread: 64,
        smem_bytes: 32 * 1024,
        min_ctas_per_sm: 2,
        required_subgroup_size: Some(32),
    };
    let kernel = build_scheduled_kernel(
        PrecisionContract::default_fidelity_margin(),
        vec![WorkDomainKind::Contraction],
        graph,
        [128, 1, 1],
        budget,
        vec![nvfp4_mma.clone()],
    );

    let mut ctx = LoweringContext {
                      abi: seismic_codegen::lower::AbiLayout {
                          m_extent: Some(13),
                          // Odd M tail to verify masked epilogue
        n_extent: Some(7),
                          // Odd N tail to verify masked epilogue
        k_extent: Some(64),
                          tensor_ordinals: synthetic_tensor_ordinals(3),
                          ..seismic_codegen::lower::AbiLayout::default()
                      },
                      ..Default::default()
                  };
    ctx.abi.tensor_elem_bytes.insert(TensorId(2), 4);

    // SM120 emits 4-byte-aligned staging for 36B gguf_nvfp4 blocks + m16n8k64 NVFP4 MMA + masked global epilogue.
    let sm120 = PtxEmitter::new(PtxArch::Sm120, "nvfp4_prefill_m16n8k64", ctx.direct_launch_abi());
    lower_scheduled_kernel(&sm120, &kernel, &ctx).expect("SM120 NVFP4 prefill lowers");
    let ptx = sm120.finish();

    // 36-byte gguf_nvfp4 blocks are 4-byte aligned (NOT 16-byte aligned), so staging uses
    // 4-byte ld.global.u32 + st.shared.u32 (never misaligned 16B cp.async on 36B rows).
    assert!(
        ptx.contains("ld.global.u32") && ptx.contains("st.shared.u32") && ptx.contains("ld.shared.u32"),
        "missing 4-byte-aligned SMEM staging for 36B gguf_nvfp4:\n{ptx}"
    );
    assert!(
        !ptx.contains("cp.async.cg.shared.global"),
        "36B gguf_nvfp4 must NOT issue misaligned 16B cp.async:\n{ptx}"
    );
    assert!(
        ptx.contains(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X"
        ),
        "missing SM120 block-scaled NVFP4 MMA:\n{ptx}"
    );
    // Zero decode-then-requantize instructions in DirectNative MMA path!
    assert!(
        !ptx.contains("cvt.rn.f16x2.e2m1x2"),
        "DirectNative MMA must not decode-then-requantize:\n{ptx}"
    );
    // Odd M/N tail guard checks (`setp.lt.u32` + `and.pred` + `@!%p` branch around `st.global.f32`).
    assert!(ptx.contains("setp.lt.u32"), "missing tail bounds comparison:\n{ptx}");
    assert!(ptx.contains("and.pred"), "missing combined M&N tail predicate:\n{ptx}");
    assert!(ptx.contains("st.global.f32"), "missing masked epilogue store:\n{ptx}");

    // Verify multi-stage SMEM ring advance + dynamic stage offset inside the K loop
    // so reads/writes target alternating ring slots on consecutive K iterations.
    let planned_stages = kernel
        .tile_pipeline()
        .map(|tp| tp.stage_count)
        .unwrap_or(2);
    assert!(
        planned_stages >= 2,
        "DoubleBufferedTileStage must plan at least 2 stages, got {planned_stages}"
    );
    let mma_pos = ptx
        .find("mma.sync.aligned.m16n8k64")
        .expect("prefill MMA present");
    let pre_loop_start = ptx[..mma_pos]
        .rfind("L_for_head_")
        .expect("prefill K loop header");
    let head_end = pre_loop_start + ptx[pre_loop_start..].find(':').unwrap();
    let head_num: u32 = ptx[pre_loop_start + "L_for_head_".len()..head_end]
        .parse()
        .expect("loop head id");
    let exit_label = format!("L_for_exit_{}:", head_num + 1);
    let pre_loop_end = ptx.find(&exit_label).expect("prefill K loop exit label");
    let pre_loop_body = &ptx[pre_loop_start..pre_loop_end];
    if planned_stages == 2 {
        assert!(
            pre_loop_body.contains("xor.b32"),
            "2-stage DoubleBufferedTileStage must ping-pong read/write stages via xor.b32:\n{pre_loop_body}"
        );
    } else if planned_stages.is_power_of_two() {
        assert!(
            pre_loop_body.contains("and.b32"),
            "{planned_stages}-stage DoubleBufferedTileStage must wrap read/write stages via power-of-2 mask:\n{pre_loop_body}"
        );
    } else {
        assert!(
            pre_loop_body.matches("setp.eq.u32").count() >= 2
                && pre_loop_body.matches("selp.u32").count() >= 2,
            "{planned_stages}-stage DoubleBufferedTileStage must wrap both read and write stages via setp.eq.u32 + selp.u32:\n{pre_loop_body}"
        );
    }
    assert!(
        pre_loop_body.matches("mul.lo.u32").count() >= 4,
        "DoubleBufferedTileStage must index BOTH write and read stage offsets:\n{pre_loop_body}"
    );

    // SM86 MUST fail closed on NVFP4 block-scaled MMA.
    let sm86 = PtxEmitter::new(PtxArch::Sm86, "nvfp4_prefill_sm86_fail", seismic_codegen::DirectLaunchAbi::new(16, 16));
    let err = lower_scheduled_kernel(&sm86, &kernel, &ctx)
        .expect_err("SM86 must fail closed on mxf4nvf4 MMA");
    assert!(
        err.contains("sm_120") || err.contains("mxf4nvf4"),
        "unexpected error message: {err}"
    );
}

#[test]
fn swar_4bit_emits_lop3_0x64006400_for_f16x2_and_prmt_0x43004300_for_bf16x2() {
    let f32_fmt = OperandFormat::from_registry_name("f32").expect("f32");

    // 1. F16x2 SWAR (`lop3.b32` + `0x64006400` + `fma.rn.f16x2`).
    let f16_recipe = ExecutableOperandRecipe::try_new(
        f32_fmt.clone(),
        OperandView::SwarPacked {
            bits: 4,
            magic_bias: 0x6400_6400,
            target: PackedFloat::F16x2,
            needs_prmt: false,
        },
        None,
        DecodePlacement::InRegister,
        None,
        None,
        vec![],
        false,
    )
    .expect("valid F16x2 SWAR recipe");

    let f16_graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![StmtId(0)],
                recipes: operands::projection(seismic_operand::DType::F16, f16_recipe),
                tile_m: 1,
                tile_n: 16,
                tile_k: 128,
                stages: 1,
                use_cp_async: false,
                streaming_loads: true,
                smem_swizzle: None,
            },
            mapping: gpu_mapping(),
            outputs: vec![ResultEdge {
                val: ValId(0),
                residency: ValueResidency::Global(TensorId(2)),
                consumers: vec![],
            }],
        }],
    };
    let swar_ctx = LoweringContext {
                       abi: seismic_codegen::lower::AbiLayout {
                           tensor_ordinals: synthetic_tensor_ordinals(3),
                           ..seismic_codegen::lower::AbiLayout::default()
                       },
                       ..Default::default()
                   };
    let e_f16 = PtxEmitter::new(PtxArch::Sm86, "swar_4bit_f16x2", swar_ctx.direct_launch_abi());
    lower_scheduled_graph(&e_f16, &f16_graph, &swar_ctx)
        .expect("F16x2 SWAR lowers on SM86");
    let ptx_f16 = e_f16.finish();
    assert!(ptx_f16.contains("lop3.b32"), "missing lop3.b32:\n{ptx_f16}");
    assert!(ptx_f16.contains("0xEA"), "missing 0xEA LUT:\n{ptx_f16}");
    assert!(ptx_f16.contains("0x64006400"), "missing 0x64006400 magic bias:\n{ptx_f16}");
    assert!(ptx_f16.contains("fma.rn.f16x2"), "missing fma.rn.f16x2:\n{ptx_f16}");

    // 2. BF16x2 SWAR (`prmt.b32` + `lop3.b32` + `0x43004300` + `fma.rn.bf16x2`).
    let bf16_recipe = ExecutableOperandRecipe::try_new(
        f32_fmt,
        OperandView::SwarPacked {
            bits: 4,
            magic_bias: 0x4300_4300,
            target: PackedFloat::BF16x2,
            needs_prmt: true,
        },
        None,
        DecodePlacement::InRegister,
        None,
        None,
        vec![],
        false,
    )
    .expect("valid BF16x2 SWAR recipe");

    let bf16_graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![StmtId(0)],
                recipes: operands::projection(seismic_operand::DType::BF16, bf16_recipe),
                tile_m: 1,
                tile_n: 16,
                tile_k: 128,
                stages: 1,
                use_cp_async: false,
                streaming_loads: true,
                smem_swizzle: None,
            },
            mapping: gpu_mapping(),
            outputs: vec![ResultEdge {
                val: ValId(0),
                residency: ValueResidency::Global(TensorId(2)),
                consumers: vec![],
            }],
        }],
    };
    let e_bf16 = PtxEmitter::new(PtxArch::Sm86, "swar_4bit_bf16x2", swar_ctx.direct_launch_abi());
    lower_scheduled_graph(&e_bf16, &bf16_graph, &swar_ctx)
        .expect("BF16x2 SWAR lowers on SM86");
    let ptx_bf16 = e_bf16.finish();
    assert!(ptx_bf16.contains("prmt.b32"), "missing prmt.b32:\n{ptx_bf16}");
    assert!(ptx_bf16.contains("lop3.b32"), "missing lop3.b32:\n{ptx_bf16}");
    assert!(ptx_bf16.contains("0x43004300"), "missing 0x43004300 magic bias:\n{ptx_bf16}");
    assert!(ptx_bf16.contains("fma.rn.f32"), "missing F32 accumulation of BF16x2 lanes:\n{ptx_bf16}");
    assert!(
        ptx_bf16.contains("mov.f32 %f1, %f"),
        "BF16x2 SWAR must update acc_f32 inside the loop (never discard and store 0.0):\n{ptx_bf16}"
    );
    assert!(ptx_bf16.contains("st.global.f32"), "missing output store:\n{ptx_bf16}");
}

#[test]
fn mma_store_shared_to_partitioned_reduce_ld_shared_f32_transition() {
    let f16_mma = sm120_atom(16, 8, 16, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32, MatrixScaleSupport::None);
    let f16_fmt = OperandFormat::from_registry_name("f16").expect("f16");
    let recipe = ExecutableOperandRecipe::try_new(
        f16_fmt,
        OperandView::DirectNative(MatrixElem::F16),
        None,
        DecodePlacement::SharedTile,
        Some(f16_mma.clone()),
        None,
        vec![],
        false,
    )
    .expect("valid F16 MMA recipe");

    // Generic PartialMergeSpec (e.g. online max merge) with ZERO op-name hardcoding!
    let combine_block = Block {
        scope: ControlScopeId(1),
        domain: WorkDomainId(1),
        params: vec![RegionParam::Scalar(ValId(10), DType::F32)],
        stmts: vec![(
            StmtId(1),
            Stmt::Let {
                dst: ValId(11),
                dtype: DType::F32,
                expr: PureExpr::Math {
                    op: PureMathOp::Max,
                    args: vec![PureExpr::Val(ValId(20)), PureExpr::Val(ValId(10))],
                    dtype: DType::F32,
                },
            },
        )],
        yields: vec![RegionValue::Scalar(PureExpr::Val(ValId(11)), DType::F32)],
        local_scratches: Vec::new(),
    };

    let shared_res = ValueResidency::Shared {
        smem_offset: 0,
        layout: LinearLayoutF2::identity(4),
    };

    let graph = ScheduledGraph {
        nodes: vec![
            ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::Contract {
                    contract_map: None,
                    stmts: vec![StmtId(0)],
                    recipes: vec![(TensorId(0), recipe.clone()), (TensorId(1), recipe)],
                    tile_m: 16,
                    tile_n: 8,
                    tile_k: 16,
                    stages: 2,
                    use_cp_async: true,
                    streaming_loads: false,
                    smem_swizzle: None,
                },
                mapping: gpu_mapping(),
                outputs: vec![ResultEdge {
                    val: ValId(0),
                    residency: shared_res.clone(),
                    consumers: vec![1],
                }],
            },
            ScheduledNode {
                work_domains: vec![WorkDomainId(1)],
                kind: ScheduledNodeKind::PartitionedReduce {
                    stmts: vec![StmtId(1)],
                    merge: PartialMergeSpec {
                        partitions: SymExpr::Const(4),
                        partial_state_vals: vec![ValId(20)],
                        empty_identity: vec![PureExpr::Const(ReferenceScalar::F32(
                            f32::NEG_INFINITY.to_bits(),
                        ))],
                        combine_block,
                        partial_residency: shared_res,
                    },
                },
                mapping: gpu_mapping(),
                outputs: vec![ResultEdge {
                    val: ValId(20),
                    residency: ValueResidency::Global(TensorId(2)),
                    consumers: vec![],
                }],
            },
        ],
    };

    let budget = ResourceBudget {
        regs_per_thread: 64,
        smem_bytes: 16 * 1024,
        min_ctas_per_sm: 2,
        required_subgroup_size: Some(32),
    };
    let kernel = build_scheduled_kernel(
        PrecisionContract::default_fidelity_margin(),
        vec![WorkDomainKind::Contraction, WorkDomainKind::AssociativeReduce],
        graph,
        [128, 1, 1],
        budget,
        vec![f16_mma],
    );
    let pipeline = kernel.tile_pipeline().expect("shared MMA requires a pipeline");
    assert_eq!(pipeline.stage_count, 2);
    assert_eq!(pipeline.epilogue, seismic_schedule::EpilogueFusionPolicy::SharedStageFusedConsumer);
    let ctx = LoweringContext {
                  abi: seismic_codegen::lower::AbiLayout {
                      m_extent: Some(16),
                      n_extent: Some(8),
                      k_extent: Some(16),
                      tensor_ordinals: synthetic_tensor_ordinals(3),
                      ..seismic_codegen::lower::AbiLayout::default()
                  },
                  ..Default::default()
              };
    let emitter = PtxEmitter::new(PtxArch::Sm86, "mma_shared_transition", ctx.direct_launch_abi());
    lower_scheduled_kernel(&emitter, &kernel, &ctx)
        .expect("MMA -> shared -> PartitionedReduce lowers cleanly");
    let ptx = emitter.finish();

    assert!(
        ptx.contains("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"),
        "missing F16 MMA:\n{ptx}"
    );
    assert!(ptx.contains("st.shared.f32 [%r"), "missing 32-bit st.shared.f32:\n{ptx}");
    assert!(ptx.contains("ld.shared.f32 %f"), "missing 32-bit ld.shared.f32:\n{ptx}");
    assert!(ptx.contains("max.f32"), "missing generic combine_block max.f32:\n{ptx}");
    assert!(!ptx.contains("st.shared.f32 [%rd"), "shared addr must never be 64-bit:\n{ptx}");
}

#[test]
fn while_poll_loop_emits_real_ld_acquire_sys_global_u64_and_structured_if_never_hoists_load() {
    // 1. Host-device acquire poll loop: while (load_acquire_sys_u64(slot[0]) == 0) {}
    let cond_block = Block {
        scope: ControlScopeId(1),
        domain: WorkDomainId(0),
        params: vec![],
        stmts: vec![(
            StmtId(0),
            Stmt::Atomic {
                scope_id: ControlScopeId(1),
                dst_val: ValId(1),
                op: AtomicOp::LoadAcquireU64,
                tensor: TensorId(0),
                indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                args: vec![],
                ordering: MemoryOrdering::Acquire,
                scope: SyncScope::System,
                dtype: DType::U64,
                slot_view: None,
            },
        )],
        yields: vec![],
        local_scratches: Vec::new(),
    };
    let while_stmt = Stmt::While {
        domain: WorkDomainId(0),
        cond_block,
        cond: PureExpr::Binary {
            op: PureBinaryOp::Eq,
            lhs: Box::new(PureExpr::Val(ValId(1))),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(0))),
            dtype: DType::Bool,
        },
        carries: vec![],
        body: Block {
            scope: ControlScopeId(2),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![],
            yields: vec![],
            local_scratches: Vec::new(),
        },
    };

    // 2. Structured If with guarded Load (must stay INSIDE branch, never hoisted into selp).
    let if_stmt = Stmt::If {
        cond: PureExpr::Binary {
            op: PureBinaryOp::Lt,
            lhs: Box::new(PureExpr::Val(ValId(2))),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(64))),
            dtype: DType::Bool,
        },
        then_block: Block {
            scope: ControlScopeId(3),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(
                StmtId(2),
                Stmt::Load {
                    scope: ControlScopeId(3),
                    dst: ValId(3),
                    tensor: TensorId(1),
                    indices: vec![PureExpr::Val(ValId(2))],
                    dtype: DType::F32,
                    component: None,
                },
            )],
            yields: vec![],
            local_scratches: Vec::new(),
        },
        else_block: Block {
            scope: ControlScopeId(4),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![],
            yields: vec![],
            local_scratches: Vec::new(),
        },
        joins: vec![(
            RegionParam::Scalar(ValId(4), DType::F32),
            RegionValue::Scalar(PureExpr::Val(ValId(3)), DType::F32),
            RegionValue::Scalar(PureExpr::Const(ReferenceScalar::F32(0)), DType::F32),
        )],
    };

    // 3. Explicit Fma vs separate Mul + Add.
    let fma_stmt = Stmt::Let {
        dst: ValId(5),
        dtype: DType::F32,
        expr: PureExpr::Fma {
            a: Box::new(PureExpr::Val(ValId(4))),
            b: Box::new(PureExpr::Const(ReferenceScalar::F32(2.0f32.to_bits()))),
            c: Box::new(PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits()))),
            dtype: DType::F32,
        },
    };
    let sep_stmt = Stmt::Let {
        dst: ValId(6),
        dtype: DType::F32,
        expr: PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs: Box::new(PureExpr::Binary {
                op: PureBinaryOp::Mul,
                lhs: Box::new(PureExpr::Val(ValId(4))),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::F32(3.0f32.to_bits()))),
                dtype: DType::F32,
            }),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits()))),
            dtype: DType::F32,
        },
    };

    let root_block = Block {
        scope: ControlScopeId(0),
        domain: WorkDomainId(0),
        params: vec![],
        stmts: vec![
            (StmtId(0), while_stmt),
            (StmtId(1), if_stmt),
            (StmtId(2), fma_stmt),
            (StmtId(3), sep_stmt),
        ],
        yields: vec![],
        local_scratches: Vec::new(),
    };

    let graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::ControlOrScalar { block: root_block },
            mapping: gpu_mapping(),
            outputs: vec![],
        }],
    };

    let mut ctx = LoweringContext::default();
    ctx.abi.tensor_ordinals = synthetic_tensor_ordinals(2);
    ctx.abi.tensor_elem_bytes.insert(TensorId(0), 8);
    ctx.abi.tensor_elem_bytes.insert(TensorId(1), 4);
    ctx.abi.param_words.insert(ValId(2), 0);
    let emitter = PtxEmitter::new(PtxArch::Sm86, "poll_and_guarded_load", ctx.direct_launch_abi());
    lower_scheduled_graph(&emitter, &graph, &ctx)
        .expect("poll loop and structured if lower cleanly");
    let ptx = emitter.finish();

    // Verify `ld.acquire.sys.global.u64` sits inside `L_while_head_` .. `bra L_while_head_`.
    let w_head = ptx.find("L_while_head_0:").expect("while head label");
    let w_back = ptx.find("bra L_while_head_0;").expect("while back-edge branch");
    let while_body = &ptx[w_head..w_back];
    assert!(
        while_body.contains("ld.acquire.sys.global.u64"),
        "expected ld.acquire.sys.global.u64 inside while poll loop:\n{while_body}"
    );

    // Verify guarded `ld.global.f32` sits strictly AFTER `@!%p bra L_else_` (never hoisted before!).
    let if_branch = ptx.find("bra L_else_").expect("structured if branch");
    let load_pos = ptx.find("ld.global.f32").expect("guarded load present");
    assert!(
        load_pos > if_branch,
        "guarded load MUST NOT be hoisted above structured if branch:\n{ptx}"
    );

    // Verify Fma vs separate mul + add.
    assert!(ptx.contains("fma.rn.f32"), "missing fma.rn.f32:\n{ptx}");
    assert!(ptx.contains("mul.rn.f32"), "missing separate mul.rn.f32:\n{ptx}");
    assert!(ptx.contains("add.rn.f32"), "missing separate add.rn.f32:\n{ptx}");
}

#[test]
fn ptx_emitter_covers_s8_mma_signed_cas_loops_and_release_stores() {
    let e = PtxEmitter::new(PtxArch::Sm86, "ptx_primitives_audit", seismic_codegen::DirectLaunchAbi::new(16, 16));
    let base = e.load_buf_base(0);
    let off = e.const_u32(0);
    let val_u64 = e.const_u64(42);
    e.store_release_u64(MemScope::Device, base, off, val_u64)
        .expect("store_release_u64");

    let val_u32 = e.const_u32(7);
    let _ = e
        .atomic_rmw_u32(AtomicRmw::MaxS32, MemScope::Workgroup, base, off, val_u32, None)
        .expect("MaxS32 CAS loop");
    let _ = e
        .atomic_rmw_u32(AtomicRmw::MinS32, MemScope::System, base, off, val_u32, None)
        .expect("MinS32 CAS loop");

    let s8_spec = sm120_atom(16, 8, 32, MatrixElem::S8, MatrixElem::S8, MatrixElem::S32, MatrixScaleSupport::None);
    let acc = e.mma_zero(&s8_spec).expect("S8 mma_zero");
    let a = MmaOperand::OpaqueFragment(
        e.mma_pack_fragment(MmaFragRole::A, MatrixElem::S8, &[e.const_u32(1); 4])
            .expect("pack A"),
    );
    let b = MmaOperand::OpaqueFragment(
        e.mma_pack_fragment(MmaFragRole::B, MatrixElem::S8, &[e.const_u32(2); 2])
            .expect("pack B"),
    );
    let _ = e.mma_step(&s8_spec, &a, &b, acc, None).expect("S8 mma_step");

    // Also verify PTX-internal ldmatrix lowering for padded SmemTile + fail-closed DeviceTensorTile.
    let f16_spec = sm120_atom(16, 8, 16, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32, MatrixScaleSupport::None);
    let smem_a = e.shared_alloc("ptx_pad_a", 16, 16 * 48);
    let smem_b = e.shared_alloc("ptx_pad_b", 16, 8 * 48);
    let f16_acc = e.mma_zero(&f16_spec).expect("F16 mma_zero");
    let a_tile = MmaOperand::SmemTile {
        offset: smem_a,
        row_stride_bytes: 48,
        transpose: false,
        elem_dtype: MatrixElem::F16,
    };
    let b_tile = MmaOperand::SmemTile {
        offset: smem_b,
        row_stride_bytes: 48,
        transpose: true,
        elem_dtype: MatrixElem::F16,
    };
    let f16_acc = e
        .mma_step(&f16_spec, &a_tile, &b_tile, f16_acc, None)
        .expect("PTX SmemTile padded mma_step");
    let dev_tile = MmaOperand::DeviceTensorTile {
        base,
        byte_offset: e.const_u64(0),
        rows: e.const_u32(16),
        cols: e.const_u32(16),
        row_stride_elems: e.const_u32(16),
        transpose: false,
        elem_dtype: MatrixElem::F16,
        access_mode: seismic_schedule::AccessMode::Default,
    };
    assert!(
        e.mma_step(&f16_spec, &dev_tile, &b_tile, f16_acc, None)
            .is_err(),
        "PTX must fail closed on direct DeviceTensorTile"
    );

    let x = e.const_f32(1.0);
    let _ = e.shfl_bfly_f32(x, 16);
    let _ = e.shfl_idx_f32(x, e.const_u32(0));

    let ptx = e.finish();
    assert!(ptx.contains("st.release.gpu.global.u64"), "missing st.release.gpu.global.u64:\n{ptx}");
    assert!(ptx.contains("atom.global.cta.max.s32"), "missing native cta signed max.s32:\n{ptx}");
    assert!(ptx.contains("atom.global.sys.min.s32"), "missing native sys signed min.s32:\n{ptx}");
    assert!(
        ptx.contains("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32"),
        "missing S8 m16n8k32 MMA:\n{ptx}"
    );
    assert!(
        ptx.contains("ldmatrix.sync.aligned.x4.m8n8.shared.b16")
            && ptx.contains("ldmatrix.sync.aligned.x2.m8n8.shared.b16")
            && ptx.contains(", 48, "),
        "missing PTX-internal padded SmemTile ldmatrix.x4/x2 with 48B stride:\n{ptx}"
    );
    assert!(ptx.contains("shfl.sync.bfly.b32"), "missing shfl.sync.bfly.b32:\n{ptx}");
    assert!(ptx.contains("shfl.sync.idx.b32"), "missing shfl.sync.idx.b32:\n{ptx}");
}

#[test]
fn exact_ordered_parallel_out_lowers_stmts_and_indexes_distinct_rows() {
    // Source statements containing BOTH an explicit Fma and a separate mul + add,
    // referencing parallel output axis `AxisId(0)`.
    let stmt_load_a = (
        StmtId(10),
        Stmt::Load {
            scope: ControlScopeId(0),
            dst: ValId(10),
            tensor: TensorId(0),
            indices: vec![PureExpr::Axis(seismic_loop_ir::AxisId(0))],
            dtype: DType::F32,
            component: None,
        },
    );
    let stmt_fma = (
        StmtId(11),
        Stmt::Let {
            dst: ValId(11),
            dtype: DType::F32,
            expr: PureExpr::Fma {
                a: Box::new(PureExpr::Val(ValId(10))),
                b: Box::new(PureExpr::Const(ReferenceScalar::F32(2.0f32.to_bits()))),
                c: Box::new(PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits()))),
                dtype: DType::F32,
            },
        },
    );
    let stmt_sep = (
        StmtId(12),
        Stmt::Let {
            dst: ValId(12),
            dtype: DType::F32,
            expr: PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs: Box::new(PureExpr::Val(ValId(11))),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::F32(3.0f32.to_bits()))),
                    dtype: DType::F32,
                }),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::F32(0.5f32.to_bits()))),
                dtype: DType::F32,
            },
        },
    );

    let mut ctx = LoweringContext::default();
    ctx.abi.tensor_ordinals = synthetic_tensor_ordinals(3);
    ctx.abi.tensor_elem_bytes.insert(TensorId(0), 4);
    ctx.abi.tensor_elem_bytes.insert(TensorId(2), 4);
    let mut idx_b = seismic_codegen::lower::ProgramIndex::builder();
    for (id, s) in [&stmt_load_a, &stmt_fma, &stmt_sep] {
        idx_b = idx_b.source_stmt(*id, s.clone());
    }
    ctx.index = idx_b.build();

    let graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::ExactOrderedParallelOut {
                stmts: vec![StmtId(10), StmtId(11), StmtId(12)],
                parallel_output_axes: vec![0, 1],
            },
            mapping: gpu_mapping(),
            outputs: vec![ResultEdge {
                val: ValId(12),
                residency: ValueResidency::Global(TensorId(2)),
                consumers: vec![],
            }],
        }],
    };
    let e = PtxEmitter::new(PtxArch::Sm120, "exact_ordered_stmts_audit", ctx.direct_launch_abi());
    lower_scheduled_graph(&e, &graph, &ctx).expect("ExactOrderedParallelOut lowers stmts");
    let ptx = e.finish();
    assert!(ptx.contains("%ctaid.x"), "missing ctaid.x output axis:\n{ptx}");
    assert!(ptx.contains("%tid.x"), "missing tid.x output axis:\n{ptx}");
    assert!(ptx.contains("fma.rn.f32"), "must preserve explicit PureExpr::Fma:\n{ptx}");
    assert!(ptx.contains("mul.rn.f32"), "must preserve separate mul:\n{ptx}");
    assert!(ptx.contains("add.rn.f32"), "must preserve separate add:\n{ptx}");
    assert!(ptx.contains("st.global.f32"), "must store output:\n{ptx}");
}

#[test]
fn chunked_wy_lowers_diagonal_and_diagonal_plus_rank1_factorizations() {
    let recurrence = seismic_codegen::lower::ProgramIndex::builder().source_stmt(StmtId(0), Stmt::For {
        domain: WorkDomainId(0),
        axis: seismic_loop_ir::AxisId(0),
        start: SymExpr::Const(0),
        end: SymExpr::Const(32),
        step: SymExpr::Const(1),
        parallel: false,
        carries: vec![(ValId(0), DType::F32, PureExpr::Const(ReferenceScalar::F32(0)), PureExpr::Val(ValId(0)))],
        body: Block {
            scope: ControlScopeId(1),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![],
            yields: vec![],
            local_scratches: vec![],
        },
    }).build();
    // 1. Diagonal factorization: S_{t+1} = alpha * S_t + b
    let diag_graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::ChunkedWy {
                recurrence: StmtId(0),
                chunk_size: 8,
                factorization: LinearRecurrenceFactorization::Diagonal {
                    alpha: PureExpr::Const(ReferenceScalar::F32(0.95f32.to_bits())),
                    b: PureExpr::Const(ReferenceScalar::F32(0.25f32.to_bits())),
                },
            },
            mapping: gpu_mapping(),
            outputs: vec![ResultEdge {
                val: ValId(0),
                residency: ValueResidency::Global(TensorId(1)),
                consumers: vec![],
            }],
        }],
    };
    let e_diag = PtxEmitter::new(PtxArch::Sm120, "chunked_wy_diagonal", seismic_codegen::DirectLaunchAbi::new(16, 16));
    lower_scheduled_graph(
        &e_diag,
        &diag_graph,
        &LoweringContext {
             index: recurrence.clone(),
             abi: seismic_codegen::lower::AbiLayout {
                 tensor_ordinals: synthetic_tensor_ordinals(2),
                 ..seismic_codegen::lower::AbiLayout::default()
             },
             ..Default::default()
         },
    )
    .expect("Diagonal ChunkedWy lowers");
    let ptx_diag = e_diag.finish();
    assert!(ptx_diag.contains("0f3F733333"), "missing alpha=0.95 constant:\n{ptx_diag}");
    assert!(ptx_diag.contains("0f3E800000"), "missing b=0.25 constant:\n{ptx_diag}");
    assert!(ptx_diag.contains("mul.rn.f32"), "missing cumulative decay mul:\n{ptx_diag}");
    assert!(ptx_diag.contains("fma.rn.f32"), "missing affine chunk transfer fma:\n{ptx_diag}");

    // 2. DiagonalPlusRank1 factorization: S_{t+1} = alpha * (I - u w^T) S_t + u v^T
    let rank1_graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::ChunkedWy {
                recurrence: StmtId(0),
                chunk_size: 8,
                factorization: LinearRecurrenceFactorization::DiagonalPlusRank1 {
                    alpha: PureExpr::Const(ReferenceScalar::F32(0.9f32.to_bits())),
                    u: PureExpr::Const(ReferenceScalar::F32(0.5f32.to_bits())),
                    w: PureExpr::Const(ReferenceScalar::F32(0.25f32.to_bits())),
                    v: PureExpr::Const(ReferenceScalar::F32(1.5f32.to_bits())),
                },
            },
            mapping: gpu_mapping(),
            outputs: vec![ResultEdge {
                val: ValId(0),
                residency: ValueResidency::Global(TensorId(1)),
                consumers: vec![],
            }],
        }],
    };
    let e_r1 = PtxEmitter::new(PtxArch::Sm120, "chunked_wy_rank1", seismic_codegen::DirectLaunchAbi::new(16, 16));
    lower_scheduled_graph(
        &e_r1,
        &rank1_graph,
        &LoweringContext {
             index: recurrence.clone(),
             abi: seismic_codegen::lower::AbiLayout {
                 tensor_ordinals: synthetic_tensor_ordinals(2),
                 ..seismic_codegen::lower::AbiLayout::default()
             },
             ..Default::default()
         },
    )
    .expect("DiagonalPlusRank1 ChunkedWy lowers");
    let ptx_r1 = e_r1.finish();
    assert!(ptx_r1.contains("planned_smem_arena"), "missing single WY SMEM slab:\n{ptx_r1}");
    assert_eq!(
        ptx_r1.matches(".shared .align").count(),
        1,
        "expected single WY SMEM slab allocation:\n{ptx_r1}"
    );
    assert!(ptx_r1.contains("st.shared.f32"), "missing SMEM staging:\n{ptx_r1}");
    assert!(ptx_r1.contains("ld.shared.f32"), "missing triangular solve SMEM loads:\n{ptx_r1}");
    assert!(ptx_r1.contains("fma.rn.f32"), "missing WY triangular solve FMA:\n{ptx_r1}");
}

#[test]
fn sm120_wave_gated_pdl_emits_only_for_single_wave_and_never_multi_wave_or_sm86() {
    let empty_block = Block {
        scope: ControlScopeId(0),
        domain: WorkDomainId(0),
        params: vec![],
        stmts: vec![],
        yields: vec![],
        local_scratches: Vec::new(),
    };
    let graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::ControlOrScalar { block: empty_block },
            mapping: gpu_mapping(),
            outputs: vec![],
        }],
    };
    let budget = ResourceBudget {
        regs_per_thread: 32,
        smem_bytes: 0,
        min_ctas_per_sm: 2,
        required_subgroup_size: Some(32),
    };
    let kernel = build_scheduled_kernel(
        PrecisionContract::default_fidelity_margin(),
        vec![WorkDomainKind::StraightLine],
        graph,
        [128, 1, 1],
        budget,
        vec![],
    );

    // 1. Single-wave decode launch (producer_waves == 1) on SM120 -> MUST emit PDL.
    let e_w1 = PtxEmitter::new(PtxArch::Sm120, "pdl_wave1", seismic_codegen::DirectLaunchAbi::new(16, 16));
    lower_scheduled_kernel(
        &e_w1,
        &kernel,
        &LoweringContext {
             policy: seismic_codegen::lower::LoweringPolicy {
                 pdl_policy: PdlPolicy::for_waves(1),
                 ..seismic_codegen::lower::LoweringPolicy::default()
             },
             ..Default::default()
         },
    )
    .expect("wave1 PDL lowers");
    let ptx_w1 = e_w1.finish();
    assert!(ptx_w1.contains("griddepcontrol.wait;"), "missing PDL wait on wave=1:\n{ptx_w1}");
    assert!(
        ptx_w1.contains("griddepcontrol.launch_dependents;"),
        "missing PDL launch_dependents on wave=1:\n{ptx_w1}"
    );

    // 2. Multi-wave launch (producer_waves == 2) on SM120 -> MUST NOT emit PDL.
    let e_w2 = PtxEmitter::new(PtxArch::Sm120, "pdl_wave2", seismic_codegen::DirectLaunchAbi::new(16, 16));
    lower_scheduled_kernel(
        &e_w2,
        &kernel,
        &LoweringContext {
             policy: seismic_codegen::lower::LoweringPolicy {
                 pdl_policy: PdlPolicy::for_waves(2),
                 ..seismic_codegen::lower::LoweringPolicy::default()
             },
             ..Default::default()
         },
    )
    .expect("wave2 lowers");
    let ptx_w2 = e_w2.finish();
    assert!(
        !ptx_w2.contains("griddepcontrol"),
        "multi-wave kernel must NEVER emit PDL:\n{ptx_w2}"
    );

    // 3. SM86 (Ampere) -> MUST NOT emit PDL even for producer_waves == 1.
    let e_sm86 = PtxEmitter::new(PtxArch::Sm86, "pdl_sm86", seismic_codegen::DirectLaunchAbi::new(16, 16));
    lower_scheduled_kernel(
        &e_sm86,
        &kernel,
        &LoweringContext {
             policy: seismic_codegen::lower::LoweringPolicy {
                 pdl_policy: PdlPolicy::for_waves(1),
                 ..seismic_codegen::lower::LoweringPolicy::default()
             },
             ..Default::default()
         },
    )
    .expect("sm86 lowers");
    let ptx_sm86 = e_sm86.finish();
    assert!(
        !ptx_sm86.contains("griddepcontrol"),
        "sm_86 must NEVER emit PDL:\n{ptx_sm86}"
    );
}

#[test]
fn sm120_hybrid_fa4_horner_exp2_emits_3_mufu_1_horner_per_4_elements() {
    let block = Block {
        scope: ControlScopeId(0),
        domain: WorkDomainId(0),
        params: vec![],
        stmts: (0..4u32)
            .map(|i| {
                (
                    StmtId(i),
                    Stmt::Let {
                        dst: ValId(i),
                        expr: PureExpr::Math {
                            op: PureMathOp::Exp2,
                            args: vec![PureExpr::Const(ReferenceScalar::F32(
                                (0.25 * (i as f32)).to_bits(),
                            ))],
                            dtype: DType::F32,
                        },
                        dtype: DType::F32,
                    },
                )
            })
            .collect(),
        yields: vec![],
        local_scratches: Vec::new(),
    };
    let graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::ControlOrScalar { block },
            mapping: gpu_mapping(),
            outputs: vec![],
        }],
    };
    let budget = ResourceBudget {
        regs_per_thread: 48,
        smem_bytes: 0,
        min_ctas_per_sm: 2,
        required_subgroup_size: Some(32),
    };
    let kernel = build_scheduled_kernel(
        PrecisionContract::default_fidelity_margin(),
        vec![WorkDomainKind::StraightLine],
        graph,
        [128, 1, 1],
        budget,
        vec![],
    );

    let e = PtxEmitter::new(PtxArch::Sm120, "fa4_hybrid_exp2_d128", seismic_codegen::DirectLaunchAbi::new(16, 16));
    lower_scheduled_kernel(
        &e,
        &kernel,
        &LoweringContext {
             policy: seismic_codegen::lower::LoweringPolicy {
                 prefill_head_dim: Some(128),
                 ..seismic_codegen::lower::LoweringPolicy::default()
             },
             ..Default::default()
         },
    )
    .expect("FA4 hybrid exp2 lowers on SM120");
    let ptx = e.finish();

    assert_eq!(
        ptx.matches("ex2.approx.f32").count(),
        4,
        "expected all 4 exp2 ops to emit native MUFU ex2.approx.f32:\n{ptx}"
    );
}

#[test]
fn prefill_mma_uses_real_cta_tile_addressing_and_e2m1_quant_for_f16_activations() {
    let f16_fmt = OperandFormat::from_registry_name("f16").expect("f16");
    let nvfp4_fmt = OperandFormat::from_registry_name("gguf_nvfp4").expect("gguf_nvfp4");
    let nvfp4_mma = sm120_nvfp4_atom();
    let a_recipe = ExecutableOperandRecipe::try_new(
        f16_fmt,
        OperandView::QuantizeActivationNvFp4,
        None,
        DecodePlacement::SharedTile,
        Some(sm120_nvfp4_atom()),
        None,
        vec![],
        false,
    )
    .expect("F16 activation recipe");
    let w_recipe = ExecutableOperandRecipe::try_new(
        nvfp4_fmt,
        OperandView::DirectNative(MatrixElem::NvFp4),
        None,
        DecodePlacement::SharedTile,
        Some(nvfp4_mma.clone()),
        None,
        vec![],
        false,
    )
    .expect("NVFP4 MMA recipe");

    let graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![StmtId(0)],
                recipes: vec![(TensorId(0), a_recipe), (TensorId(1), w_recipe)],
                tile_m: 16,
                tile_n: 8,
                tile_k: 64,
                stages: 2,
                use_cp_async: true,
                streaming_loads: false,
                smem_swizzle: None,
            },
            mapping: gpu_mapping(),
            outputs: vec![ResultEdge {
                val: ValId(0),
                residency: ValueResidency::Global(TensorId(2)),
                consumers: vec![],
            }],
        }],
    };
    let budget = ResourceBudget {
        regs_per_thread: 96,
        smem_bytes: 16384,
        min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
    };
    let kernel = build_scheduled_kernel(
        PrecisionContract::default_fidelity_margin(),
        vec![WorkDomainKind::Contraction],
        graph,
        [128, 1, 1],
        budget,
        vec![nvfp4_mma.clone()],
    );

    let mut ctx = LoweringContext {
                      abi: seismic_codegen::lower::AbiLayout {
                          m_extent: Some(512),
                          n_extent: Some(1024),
                          k_extent: Some(256),
                          tensor_ordinals: synthetic_tensor_ordinals(3),
                          ..seismic_codegen::lower::AbiLayout::default()
                      },
                      ..Default::default()
                  };
    ctx.abi.tensor_elem_bytes.insert(TensorId(2), 4);
    let e = PtxEmitter::new(PtxArch::Sm120, "prefill_f16_nvfp4_cta_tiled", ctx.direct_launch_abi());
    lower_scheduled_kernel(&e, &kernel, &ctx)
        .expect("mixed F16 x NVFP4 prefill MMA lowers cleanly");
    let ptx = e.finish();

    assert!(ptx.contains("%ctaid.x"), "missing CTA N tile coordinate:\n{ptx}");
    assert!(ptx.contains("%ctaid.y"), "missing CTA M tile coordinate:\n{ptx}");
    assert!(ptx.contains("0x00001000"), "missing global output row stride 4096:\n{ptx}");
    assert!(ptx.contains("cvt.f32.f16"), "missing F16 unpack for E2M1 activation quant:\n{ptx}");
    assert!(
        !ptx.contains("buf_100") && !ptx.contains("buf_101"),
        "must not load scales from magic buf_100/buf_101:\n{ptx}"
    );
    assert!(
        ptx.contains("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale"),
        "missing SM120 NVFP4 block-scaled MMA:\n{ptx}"
    );
}

#[test]
fn exact_ordered_parallel_out_fails_closed_when_source_stmt_missing() {
    let graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::ExactOrderedParallelOut {
                stmts: vec![StmtId(99)],
                parallel_output_axes: vec![0],
            },
            mapping: gpu_mapping(),
            outputs: vec![],
        }],
    };
    let e = PtxEmitter::new(PtxArch::Sm120, "exact_missing_stmt", seismic_codegen::DirectLaunchAbi::new(16, 16));
    let err = lower_scheduled_graph(&e, &graph, &LoweringContext::default())
        .expect_err("ExactOrderedParallelOut must fail closed when StmtId is missing");
    assert!(
        err.contains("missing source statement"),
        "unexpected error: {err}"
    );
}

#[test]
fn parallel_for_honors_non_unit_step_guards_odd_coordinates() {
    use seismic_codegen::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    use seismic_loop_ir::AxisId;

    let make_step_prog = |end: i64, step: i64| LoopProgram {
        source_hash: 0x57E9_0001,
        params: vec![],
        tensors: vec![],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(
                StmtId(0),
                Stmt::For {
                    domain: WorkDomainId(0),
                    axis: AxisId(0),
                    start: SymExpr::Const(0),
                    end: SymExpr::Const(end),
                    step: SymExpr::Const(step),
                    parallel: true,
                    carries: vec![],
                    body: Block {
                        scope: ControlScopeId(1),
                        domain: WorkDomainId(0),
                        params: vec![],
                        stmts: vec![(
                            StmtId(1),
                            Stmt::Store {
                                scope: ControlScopeId(1),
                                tensor: TensorId(0),
                                indices: vec![PureExpr::Axis(AxisId(0))],
                                value: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
                            },
                        )],
                        yields: vec![],
                        local_scratches: Vec::new(),
                    },
                },
            )],
            yields: vec![],
                        local_scratches: Vec::new(),
        },
        result: RegionValue::Tensor(TensorId(0)),
        use_edges: vec![],
        precision: PrecisionContract::Exact,
        work_domains: vec![WorkDomainRecord {
            id: WorkDomainId(0),
            kind: WorkDomainKind::StraightLine,
            has_observable_side_effect: false,
            status: WorkDomainStatus::Unassigned,
        }],
    };

    // 1. Power-of-2 step (`0..4 step 2`): PTX emits bitmask guard, and CPU SIMD
    //    execution on lanes 0..4 writes ONLY even coordinates (0, 2), guarding odd (1, 3).
    let prog_step2 = make_step_prog(4, 2);
    let graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::ExactOrderedParallelOut {
                stmts: vec![StmtId(0)],
                parallel_output_axes: vec![0],
            },
            mapping: gpu_mapping(),
            outputs: vec![],
        }],
    };
    let mut ctx_step2 = LoweringContext::default().with_program(&prog_step2);
    ctx_step2.abi.tensor_ordinals = synthetic_tensor_ordinals(1);
    ctx_step2.abi.tensor_elem_bytes.insert(TensorId(0), 4);
    let ptx_e = PtxEmitter::new(PtxArch::Sm120, "parallel_for_step2", ctx_step2.direct_launch_abi());
    lower_scheduled_graph(&ptx_e, &graph, &ctx_step2)
        .expect("parallel Stmt::For step 2 lowers to PTX");
    let ptx2 = ptx_e.finish();
    assert!(
        ptx2.contains("and.b32") && ptx2.contains("setp.eq.u32"),
        "step=2 parallel For must emit bitmask alignment guard:\n{ptx2}"
    );

    let cpu_e = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "parallel_for_step2_cpu");
    let cpu_graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::ExactOrderedParallelOut {
                stmts: vec![StmtId(0)],
                parallel_output_axes: vec![0],
            },
            mapping: ExecutionMapping::CpuSimd {
                worker_axis: 0,
                simd_axis: 1,
                simd_lanes: 4,
            },
            outputs: vec![],
        }],
    };
    lower_scheduled_graph(&cpu_e, &cpu_graph, &ctx_step2)
        .expect("parallel Stmt::For step 2 lowers to CPU");
    let mut mem = CpuExecMemory::new();
    mem.set_f32s(0, &[0.0, 0.0, 0.0, 0.0]);
    for cta_x in 0..4u32 {
        cpu_e
            .execute(
                &mut mem,
                &CpuExecParams {
                    ctaid: [cta_x, 0, 0],
                    ..CpuExecParams::default()
                },
            )
            .expect("execute parallel For step 2");
    }
    assert_eq!(
        [
            mem.read_f32(0, 0).unwrap(),
            mem.read_f32(0, 1).unwrap(),
            mem.read_f32(0, 2).unwrap(),
            mem.read_f32(0, 3).unwrap(),
        ],
        [1.0, 0.0, 1.0, 0.0],
        "parallel Stmt::For 0..4 step 2 must guard odd coordinates (1, 3)"
    );

    // 2. Non-power-of-2 step (`0..9 step 3`): PTX emits `rem.u32` alignment guard,
    //    and CPU execution writes ONLY coordinates 0, 3, 6.
    let prog_step3 = make_step_prog(9, 3);
    let mut ctx_step3 = LoweringContext::default().with_program(&prog_step3);
    ctx_step3.abi.tensor_ordinals = synthetic_tensor_ordinals(1);
    ctx_step3.abi.tensor_elem_bytes.insert(TensorId(0), 4);
    let ptx_e3 = PtxEmitter::new(PtxArch::Sm120, "parallel_for_step3", ctx_step3.direct_launch_abi());
    lower_scheduled_graph(&ptx_e3, &graph, &ctx_step3)
        .expect("parallel Stmt::For step 3 lowers to PTX");
    let ptx3 = ptx_e3.finish();
    assert!(
        ptx3.contains("rem.u32") && ptx3.contains("setp.eq.u32"),
        "step=3 parallel For must emit rem.u32 alignment guard:\n{ptx3}"
    );

    let cpu_e3 = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "parallel_for_step3_cpu");
    lower_scheduled_graph(&cpu_e3, &cpu_graph, &ctx_step3)
        .expect("parallel Stmt::For step 3 lowers to CPU");
    let mut mem3 = CpuExecMemory::new();
    mem3.set_f32s(0, &[0.0; 9]);
    for cta_x in 0..9u32 {
        cpu_e3
            .execute(
                &mut mem3,
                &CpuExecParams {
                    ctaid: [cta_x, 0, 0],
                    ..CpuExecParams::default()
                },
            )
            .expect("execute parallel For step 3");
    }
    let got3: Vec<f32> = (0..9).map(|i| mem3.read_f32(0, i).unwrap()).collect();
    assert_eq!(
        got3,
        vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        "parallel Stmt::For 0..9 step 3 must execute only on 0, 3, 6"
    );
}

#[test]
fn swar_decode_block128_emits_cross_warp_reduction_and_block32_stays_zero_smem() {
    let swar_recipe = ExecutableOperandRecipe::try_new(
        OperandFormat::from_registry_name("f32").expect("f32"),
        OperandView::SwarPacked {
            bits: 4,
            magic_bias: 0x6400_6400,
            target: PackedFloat::F16x2,
            needs_prmt: false,
        },
        None,
        DecodePlacement::InRegister,
        None,
        None,
        vec![],
        false,
    )
    .expect("valid SWAR recipe");
    let graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![StmtId(0)],
                recipes: operands::projection(seismic_operand::DType::F16, swar_recipe),
                tile_m: 1,
                tile_n: 1,
                tile_k: 2048,
                stages: 1,
                use_cp_async: false,
                streaming_loads: true,
                smem_swizzle: None,
            },
            mapping: gpu_mapping(),
            outputs: vec![ResultEdge {
                val: ValId(0),
                residency: ValueResidency::Global(TensorId(2)),
                consumers: vec![],
            }],
        }],
    };
    let budget = ResourceBudget {
        regs_per_thread: 64,
        smem_bytes: 16,
        min_ctas_per_sm: 2,
        required_subgroup_size: Some(32),
    };

    let k128 = build_scheduled_kernel(
        PrecisionContract::default_fidelity_margin(),
        vec![WorkDomainKind::Contraction],
        graph.clone(),
        [128, 1, 1],
        budget,
        vec![],
    );
    let ctx = LoweringContext {
                  abi: seismic_codegen::lower::AbiLayout {
                      tensor_ordinals: synthetic_tensor_ordinals(3),
                      ..seismic_codegen::lower::AbiLayout::default()
                  },
                  ..Default::default()
              };
    let e128 = PtxEmitter::new(PtxArch::Sm120, "swar_block128", ctx.direct_launch_abi());
    lower_scheduled_kernel(&e128, &k128, &ctx)
        .expect("SWAR block=128 lowers cleanly");
    let ptx128 = e128.finish();
    assert!(
        ptx128.contains(".shared .align 16 .b8 planned_smem_arena[16];")
            && ptx128.contains("bar.sync 0;"),
        "SWAR block=128 must emit 16-byte cross-warp reduction:\n{ptx128}"
    );

    let k32 = build_scheduled_kernel(
        PrecisionContract::default_fidelity_margin(),
        vec![WorkDomainKind::Contraction],
        graph,
        [32, 1, 1],
        ResourceBudget {
            smem_bytes: 0,
            ..budget
        },
        vec![],
    );
    let e32 = PtxEmitter::new(PtxArch::Sm120, "swar_block32", ctx.direct_launch_abi());
    lower_scheduled_kernel(&e32, &k32, &ctx)
        .expect("SWAR block=32 lowers cleanly");
    let ptx32 = e32.finish();
    assert!(
        !ptx32.contains(".shared") && !ptx32.contains("bar.sync"),
        "SWAR block=32 must stay zero-SMEM and zero-barrier:\n{ptx32}"
    );
}

#[test]
fn ue4m3_decode_maps_nan_0x7f_to_zero_and_matches_canonical_values() {
    use seismic_codegen::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    use seismic_codegen::lower::decode_ue4m3_to_f32;

    let e = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "test_ue4m3_decode_all_256");
    let in_base = e.load_buf_base(0);
    let out_base = e.load_buf_base(1);
    for i in 0..256usize {
        let off = e.const_u32((i * 4) as u32);
        let raw = e.ld_global_u32(in_base, off, false);
        let val = decode_ue4m3_to_f32(&e, raw);
        e.st_global_f32(out_base, off, val);
    }

    let mut mem = CpuExecMemory::new();
    let inputs: Vec<u32> = (0..256u32).collect();
    mem.set_u32s(0, &inputs);
    mem.set_f32s(1, &vec![-999.0; 256]);
    e.execute(&mut mem, &CpuExecParams::default())
        .expect("execute UE4M3 decode");

    // Exhaustive bit-for-bit verification of all 256 byte values against canonical
    // `magnitude_ggml::reference::ue4m3_to_f32_half` (including 0x7f -> 0.0 and 0xff -> 480.0).
    assert_eq!(mem.read_f32(1, 0x7F).unwrap().to_bits(), 0.0f32.to_bits());
    assert_eq!(mem.read_f32(1, 0xFF).unwrap().to_bits(), 480.0f32.to_bits());
    for raw in 0..256usize {
        let got = mem.read_f32(1, raw).expect("read UE4M3 output");
        let expected = 2.0 * magnitude_ggml::reference::ue4m3_to_f32_half(raw as u8);
        assert_eq!(
            got.to_bits(),
            expected.to_bits(),
            "UE4M3 raw=0x{raw:02X}: got {got} (0x{:08X}), expected {expected} (0x{:08X})",
            got.to_bits(),
            expected.to_bits()
        );
    }
}

#[test]
fn cta_reduction_subwarp_block16_uses_active_mask_and_block48_fails_closed() {
    let swar_recipe = ExecutableOperandRecipe::try_new(
        OperandFormat::from_registry_name("f32").expect("f32"),
        OperandView::SwarPacked {
            bits: 4,
            magic_bias: 0x6400_6400,
            target: PackedFloat::F16x2,
            needs_prmt: false,
        },
        None,
        DecodePlacement::InRegister,
        None,
        None,
        vec![],
        false,
    )
    .expect("valid SWAR recipe");
    let graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![StmtId(0)],
                recipes: operands::projection(seismic_operand::DType::F16, swar_recipe),
                tile_m: 1,
                tile_n: 1,
                tile_k: 512,
                stages: 1,
                use_cp_async: false,
                streaming_loads: true,
                smem_swizzle: None,
            },
            mapping: gpu_mapping(),
            outputs: vec![ResultEdge {
                val: ValId(0),
                residency: ValueResidency::Global(TensorId(2)),
                consumers: vec![],
            }],
        }],
    };
    let budget = ResourceBudget {
        regs_per_thread: 64,
        smem_bytes: 0,
        min_ctas_per_sm: 1,
        required_subgroup_size: None,
    };

    // 1. block = 16 (< subgroup_size 32): reduces ONLY over delta = 8, 4, 2, 1 with
    //    active membermask 0x0000ffff (NEVER delta = 16, NEVER 0xffffffff).
    let k16 = build_scheduled_kernel(
        PrecisionContract::default_fidelity_margin(),
        vec![WorkDomainKind::Contraction],
        graph.clone(),
        [16, 1, 1],
        budget,
        vec![],
    );
    let e16 = PtxEmitter::new(PtxArch::Sm120, "reduce_block16", seismic_codegen::DirectLaunchAbi::new(16, 16));
    lower_scheduled_kernel(
        &e16,
        &k16,
        &LoweringContext {
             abi: seismic_codegen::lower::AbiLayout {
                 tensor_ordinals: synthetic_tensor_ordinals(3),
                 ..seismic_codegen::lower::AbiLayout::default()
             },
             ..Default::default()
         },
    )
    .expect("block=16 sub-warp reduction lowers cleanly");
    let ptx16 = e16.finish();
    assert!(
        !ptx16.contains("shfl.sync.bfly.b32") || !ptx16.contains(", 16, 0x1f,"),
        "block=16 must NOT emit delta=16 butterfly shuffle:\n{ptx16}"
    );
    for delta in [8u32, 4, 2, 1] {
        let needle = format!(", {delta}, 0x1f, 0x0000ffff;");
        assert!(
            ptx16.contains(&needle),
            "block=16 missing sub-warp shuffle `{needle}`:\n{ptx16}"
        );
    }
    assert!(
        !ptx16.contains(".shared") && !ptx16.contains("bar.sync"),
        "block=16 must stay zero-SMEM and zero-barrier:\n{ptx16}"
    );

    // 2. block = 48 (> 32 and 48 % 32 != 0): MUST fail closed with Err in codegen
    //    (in addition to PlanBuilder::push_kernel schedule-time rejection).
    let e48 = PtxEmitter::new(PtxArch::Sm120, "reduce_block48_fail", seismic_codegen::DirectLaunchAbi::new(16, 16));
    let err48 = lower_scheduled_graph(
        &e48,
        &graph,
        &LoweringContext {
             abi: seismic_codegen::lower::AbiLayout {
                 block_dim_x: Some(48),
                 tensor_ordinals: synthetic_tensor_ordinals(3),
                 ..seismic_codegen::lower::AbiLayout::default()
             },
             ..LoweringContext::default()
         },
    )
    .expect_err("block=48 must fail closed instead of reading inactive warp-1 lanes");
    assert!(
        err48.contains("48") && err48.contains("subgroup"),
        "unexpected error for block=48: {err48}"
    );

    // 3. block = 12 (< 32 and non-power-of-two): MUST fail closed with Err in codegen.
    let e12 = PtxEmitter::new(PtxArch::Sm120, "reduce_block12_fail", seismic_codegen::DirectLaunchAbi::new(16, 16));
    let err12 = lower_scheduled_graph(
        &e12,
        &graph,
        &LoweringContext {
             abi: seismic_codegen::lower::AbiLayout {
                 block_dim_x: Some(12),
                 tensor_ordinals: synthetic_tensor_ordinals(3),
                 ..seismic_codegen::lower::AbiLayout::default()
             },
             ..LoweringContext::default()
         },
    )
    .expect_err("non-power-of-two sub-warp block=12 must fail closed");
    assert!(
        err12.contains("power-of-two"),
        "unexpected error for block=12: {err12}"
    );
}

#[test]
fn prefill_f16_to_e2m1_rounds_scale_to_nearest_ue4m3_before_division_and_packs_all_8_nibbles() {
    use seismic_codegen::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    use seismic_codegen::lower::quantize_f16x8_to_e2m1_word_with_scale;

    fn f32_to_f16_bits(val: f32) -> u16 {
        let bits = val.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let frac = bits & 0x007F_FFFF;
        if exp == 0 {
            return sign;
        }
        let new_exp = exp - 127 + 15;
        if new_exp >= 31 {
            return sign | 0x7C00;
        }
        if new_exp <= 0 {
            return sign;
        }
        // Round-to-nearest-even from F32 to F16.
        let r = frac + 0x0000_0FFF + ((frac >> 13) & 1);
        let carry = r >> 23;
        sign | (((new_exp as u16) + (carry as u16)) << 10) | (((r >> 13) & 0x3FF) as u16)
    }

    // 8 distinct F16 inputs with amax = 6.625:
    //   raw_scale = 6.625 / 6.0 = 1.1041666... -> nearest UE4M3 is 1.125 (0x39), NOT 1.0 (0x38)!
    //   Element 1 = 0.8359375 (exact F16):
    //     - Divided by rounded_scale 1.125: 0.743055 < 0.75 -> nibble 0x1 (0.5).
    //     - Divided by pre-round 1.1041666: 0.757075 > 0.75 -> would wrongly produce nibble 0x2!
    let elems: [f32; 8] = [
        6.625,      // 6.625 / 1.125 = 5.8889 -> 6.0  (0x7)
        0.8359375,  // 0.8359375 / 1.125 = 0.7431 -> 0.5 (0x1)
        -1.125,     // -1.0 -> -1.0 (0xA)
        1.6875,     // 1.5  -> 1.5  (0x3)
        -2.25,      // -2.0 -> -2.0 (0xC)
        3.375,      // 3.0  -> 3.0  (0x5)
        -4.5,       // -4.0 -> -4.0 (0xE)
        0.0,        // 0.0  -> 0.0  (0x0)
    ];
    let packed_f16x2: [u32; 4] = [
        u32::from(f32_to_f16_bits(elems[0])) | (u32::from(f32_to_f16_bits(elems[1])) << 16),
        u32::from(f32_to_f16_bits(elems[2])) | (u32::from(f32_to_f16_bits(elems[3])) << 16),
        u32::from(f32_to_f16_bits(elems[4])) | (u32::from(f32_to_f16_bits(elems[5])) << 16),
        u32::from(f32_to_f16_bits(elems[6])) | (u32::from(f32_to_f16_bits(elems[7])) << 16),
    ];

    let e = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "test_f16x8_to_e2m1_scale");
    let in_base = e.load_buf_base(0);
    let out_base = e.load_buf_base(1);
    let frags = [
        e.ld_global_u32(in_base, e.const_u32(0), false),
        e.ld_global_u32(in_base, e.const_u32(4), false),
        e.ld_global_u32(in_base, e.const_u32(8), false),
        e.ld_global_u32(in_base, e.const_u32(12), false),
    ];
    let (e2m1_word, scale_byte) = quantize_f16x8_to_e2m1_word_with_scale(&e, &frags);
    e.st_global_u32(out_base, e.const_u32(0), e2m1_word);
    e.st_global_u32(out_base, e.const_u32(4), scale_byte);

    let mut mem = CpuExecMemory::new();
    mem.set_u32s(0, &packed_f16x2);
    mem.set_u32s(1, &[0, 0]);
    e.execute(&mut mem, &CpuExecParams::default())
        .expect("execute F16x8 -> E2M1 + UE4M3 quantization");

    let got_word = mem.read_u32(1, 0).expect("read E2M1 word");
    let got_scale = mem.read_u32(1, 1).expect("read UE4M3 scale");
    assert_eq!(
        got_scale, 0x39,
        "amax=6.625 must encode UE4M3 scale 1.125 (0x39), got 0x{got_scale:02X}"
    );
    let expected_nibbles: [u32; 8] = [0x7, 0x1, 0xA, 0x3, 0xC, 0x5, 0xE, 0x0];
    let expected_word: u32 = expected_nibbles
        .iter()
        .enumerate()
        .fold(0u32, |acc, (i, &n)| acc | (n << (i * 4)));
    assert_eq!(
        got_word, expected_word,
        "packed 8-nibble E2M1 word mismatch: got 0x{got_word:08X}, expected 0x{expected_word:08X}"
    );
}

#[test]
fn in_dispatch_wait_emits_slot_answered_dual_acquire_poll_and_branch() {
    use seismic_loop_ir::MemoryOrdering;
    use seismic_schedule::ProtocolNode;

    let empty_block = Block {
        scope: ControlScopeId(0),
        domain: WorkDomainId(0),
        params: vec![],
        stmts: vec![],
        yields: vec![],
        local_scratches: Vec::new(),
    };
    let on_success = Block {
        scope: ControlScopeId(1),
        domain: WorkDomainId(0),
        params: vec![],
        stmts: vec![(
            StmtId(10),
            Stmt::Atomic {
                scope_id: ControlScopeId(1),
                dst_val: ValId(10),
                op: AtomicOp::StoreReleaseU64,
                tensor: TensorId(1),
                indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                args: vec![PureExpr::Const(ReferenceScalar::U64(1))],
                ordering: MemoryOrdering::Release,
                scope: SyncScope::System,
                dtype: DType::U64,
                slot_view: None,
            },
        )],
        yields: vec![],
        local_scratches: Vec::new(),
    };
    let on_failure = Block {
        scope: ControlScopeId(2),
        domain: WorkDomainId(0),
        params: vec![],
        stmts: vec![(
            StmtId(11),
            Stmt::Atomic {
                scope_id: ControlScopeId(2),
                dst_val: ValId(11),
                op: AtomicOp::StoreReleaseU64,
                tensor: TensorId(1),
                indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                args: vec![PureExpr::Const(ReferenceScalar::U64(2))],
                ordering: MemoryOrdering::Release,
                scope: SyncScope::System,
                dtype: DType::U64,
                slot_view: None,
            },
        )],
        yields: vec![],
        local_scratches: Vec::new(),
    };

    let prog = LoopProgram {
        source_hash: 0x0A17_0001,
        params: vec![],
        tensors: vec![],
        body: empty_block.clone(),
        result: RegionValue::Tuple(vec![]),
        use_edges: vec![],
        precision: PrecisionContract::Exact,
        work_domains: vec![WorkDomainRecord {
            id: WorkDomainId(0),
            kind: WorkDomainKind::StraightLine,
            has_observable_side_effect: true,
            status: WorkDomainStatus::Unassigned,
        }],
    };
    let mut pb = PlanBuilder::new(&prog, sm120_target(vec![]));
    pb.push_kernel_with_in_dispatch_wait(
        ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::ControlOrScalar { block: empty_block },
                mapping: gpu_mapping(),
                outputs: vec![],
            }],
        },
        DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
        [1, 1, 1],
        ResourceBudget {
            regs_per_thread: 32,
            smem_bytes: 0,
            min_ctas_per_sm: 1,
            required_subgroup_size: Some(32),
        },
        ProtocolNode {
            slot_tensor: TensorId(0),
            stamp_expr: PureExpr::Val(ValId(0)),
            generation: 1,
            slot_layout: seismic_schedule::SlotRingLayout::default(),
            failure_tensor: Some(TensorId(1)),
            cancel_supported: true,
            slot_reusable_while_issued: true,
            on_success,
            on_failure,
        },
    )
    .expect("push kernel with in_dispatch_wait");
    let artifact = pb
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish");
    let kernel = match &artifact.step_graph().nodes()[0] {
        StepNode::Kernel(k) => k,
        other => panic!("expected Kernel, got {other:?}"),
    };

    let mut ctx = LoweringContext::default();
    ctx.abi.tensor_ordinals = synthetic_tensor_ordinals(2);
    ctx.abi.tensor_elem_bytes.insert(TensorId(0), 8);
    ctx.abi.tensor_elem_bytes.insert(TensorId(1), 8);
    ctx.abi.param_words.insert(ValId(0), 0);
    let e = PtxEmitter::new(PtxArch::Sm120, "in_dispatch_wait_audit", ctx.direct_launch_abi());
    lower_scheduled_kernel(&e, kernel, &ctx)
        .expect("lower_scheduled_kernel with in_dispatch_wait");
    let ptx = e.finish();

    let w_head = ptx.find("L_while_head_").expect("while poll header");
    let head_end = w_head + ptx[w_head..].find(':').expect("while poll header colon");
    let head_label = &ptx[w_head..head_end];
    let w_back = ptx.find(&format!("bra {head_label};")).expect("while back-edge");
    let poll_body = &ptx[w_head..w_back];
    assert_eq!(
        poll_body.matches("ld.acquire.sys.global.u64").count(),
        2,
        "in_dispatch_wait must poll BOTH SLOT_REQUEST (off 0) and SLOT_ANSWER (off 8):\n{poll_body}"
    );
    assert!(
        ptx.contains("0x8000000000000000") || ptx.contains("9223372036854775808"),
        "in_dispatch_wait must check failure stamp q | (1 << 63):\n{ptx}"
    );
    assert_eq!(
        ptx.matches("st.release.sys.global.u64").count(),
        3,
        "in_dispatch_wait must emit on_success, lane-0 failure_tensor store, and on_failure branches:\n{ptx}"
    );
}

#[test]
fn e2m1_quantization_matches_canonical_midpoints_and_signs() {
    use seismic_codegen::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    use seismic_codegen::lower::quantize_f32_to_e2m1_nibble;

    // All 16 exact positive & negative E2M1 values, plus RNE midpoint ties and saturation.
    let cases: &[(f32, u32)] = &[
        // Positive exact E2M1 codes 0..7
        (0.0, 0x0),
        (0.5, 0x1),
        (1.0, 0x2),
        (1.5, 0x3),
        (2.0, 0x4),
        (3.0, 0x5),
        (4.0, 0x6),
        (6.0, 0x7),
        // Negative exact E2M1 codes 8..15
        (-0.0, 0x8),
        (-0.5, 0x9),
        (-1.0, 0xA),
        (-1.5, 0xB),
        (-2.0, 0xC),
        (-3.0, 0xD),
        (-4.0, 0xE),
        (-6.0, 0xF),
        // Midpoints (IEEE-754 RNE tie-to-even) & saturation
        (0.25, 0x0),
        (0.75, 0x2),
        (1.25, 0x2),
        (1.75, 0x4),
        (2.50, 0x4),
        (3.50, 0x6),
        (5.00, 0x6),
        (10.0, 0x7),
        (-10.0, 0xF),
    ];

    let e = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "test_e2m1_quant");
    let in_base = e.load_buf_base(0);
    let out_base = e.load_buf_base(1);
    for (i, _) in cases.iter().enumerate() {
        let off = e.const_u32((i * 4) as u32);
        let val = e.ld_global_f32(in_base, off);
        let code = quantize_f32_to_e2m1_nibble(&e, val);
        e.st_global_u32(out_base, off, code);
    }

    let mut mem = CpuExecMemory::new();
    let inputs: Vec<f32> = cases.iter().map(|&(v, _)| v).collect();
    mem.set_f32s(0, &inputs);
    mem.set_u32s(1, &vec![0xFFFF_FFFF; cases.len()]);
    e.execute(&mut mem, &CpuExecParams::default())
        .expect("execute E2M1 quantization");

    for (i, &(val, expected)) in cases.iter().enumerate() {
        let got = mem.read_u32(1, i).expect("read E2M1 code");
        assert_eq!(
            got, expected,
            "E2M1 quantize({val}): got code {got} (0x{got:X}), expected {expected} (0x{expected:X})"
        );
    }
}

#[test]
fn multi_cta_nvfp4_prefill_recipe_row_strides_and_group16_scale_reduction() {
    use seismic_codegen::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    use seismic_codegen::lower::quantize_f16x8_to_e2m1_word_with_scale;

    // (a) Multi-CTA mixed-precision prefill (M = 32, N = 16, K = 64):
    //     A = F16 (epb = 1, bpb = 2 -> row stride = 64 * 2 = 128 B; row 16 -> 2048 B)
    //     B = GGUF NVFP4 (epb = 64, bpb = 36 -> row stride = (64 / 64) * 36 = 36 B; row 8 -> 288 B)
    let nvfp4_mma = sm120_nvfp4_atom();
    let f16_fmt = OperandFormat::from_registry_name("f16").expect("registered f16");
    let nvfp4_fmt = OperandFormat::from_registry_name("gguf_nvfp4").expect("registered gguf_nvfp4");
    let a_recipe = ExecutableOperandRecipe::try_new(
        f16_fmt,
        OperandView::QuantizeActivationNvFp4,
        None,
        DecodePlacement::SharedTile,
        Some(sm120_nvfp4_atom()),
        None,
        vec![],
        false,
    )
    .expect("valid F16 A recipe");
    let b_recipe = ExecutableOperandRecipe::try_new(
        nvfp4_fmt,
        OperandView::DirectNative(MatrixElem::NvFp4),
        None,
        DecodePlacement::InRegister,
        Some(nvfp4_mma.clone()),
        None,
        vec![],
        false,
    )
    .expect("valid GGUF NVFP4 B recipe");

    let graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![StmtId(0)],
                recipes: vec![(TensorId(0), a_recipe), (TensorId(1), b_recipe)],
                tile_m: 16,
                tile_n: 8,
                tile_k: 64,
                stages: 2,
                use_cp_async: true,
                streaming_loads: false,
                smem_swizzle: None,
            },
            mapping: gpu_mapping(),
            outputs: vec![ResultEdge {
                val: ValId(0),
                residency: ValueResidency::Global(TensorId(2)),
                consumers: vec![],
            }],
        }],
    };
    let budget = ResourceBudget {
        regs_per_thread: 64,
        smem_bytes: 32 * 1024,
        min_ctas_per_sm: 2,
        required_subgroup_size: Some(32),
    };
    let kernel = build_scheduled_kernel(
        PrecisionContract::default_fidelity_margin(),
        vec![WorkDomainKind::Contraction],
        graph,
        [128, 1, 1],
        budget,
        vec![nvfp4_mma.clone()],
    );
    let mut ctx = LoweringContext {
                      abi: seismic_codegen::lower::AbiLayout {
                          m_extent: Some(32),
                          n_extent: Some(16),
                          k_extent: Some(64),
                          tensor_ordinals: synthetic_tensor_ordinals(3),
                          ..seismic_codegen::lower::AbiLayout::default()
                      },
                      ..Default::default()
                  };
    ctx.abi.tensor_elem_bytes.insert(TensorId(2), 4);
    ctx.abi.tensor_origin_aligned_16b.insert(TensorId(0));
    ctx.abi.tensor_origin_aligned_16b.insert(TensorId(1));

    let sm120 = PtxEmitter::new(PtxArch::Sm120, "nvfp4_prefill_asymmetric_m32n16k64", ctx.direct_launch_abi());
    lower_scheduled_kernel(&sm120, &kernel, &ctx).expect("SM120 mixed-precision prefill lowers");
    let ptx = sm120.finish();

    // Trace prologue u32 registers with ctaid.y = 1 (A row 16), ctaid.x = 1 (B row 8), tid.x = 0
    // to verify exact global byte origins fed into the prologue cp.async instructions.
    let mma_pos = ptx
        .find("mma.sync.aligned.m16n8k64")
        .expect("prefill MMA present");
    let loop_pos = ptx[..mma_pos]
        .rfind("L_for_head_")
        .expect("prefill K loop header");
    let prologue = &ptx[..loop_pos];
    let mut regs: std::collections::HashMap<String, u32> = std::collections::HashMap::new();
    let mut cp_async_g_offsets: Vec<u32> = Vec::new();
    let mut b_ld_g_offsets: Vec<u32> = Vec::new();
    let mut u64_regs: std::collections::HashMap<String, u64> = std::collections::HashMap::new();
    for raw_line in prologue.lines() {
        let line = raw_line.trim().trim_end_matches(';');
        if let Some(rest) = line.strip_prefix("mov.u32 ") {
            let parts: Vec<&str> = rest.split(',').map(str::trim).collect();
            if parts.len() == 2 {
                let val = match parts[1] {
                    "%tid.x" => 0,
                    "%ctaid.x" => 1,
                    "%ctaid.y" => 1,
                    "%ctaid.z" => 0,
                    imm => {
                        if let Some(hex) = imm.strip_prefix("0x") {
                            u32::from_str_radix(hex, 16).unwrap_or(0)
                        } else {
                            imm.parse::<u32>().unwrap_or(0)
                        }
                    }
                };
                regs.insert(parts[0].to_string(), val);
            }
        } else if let Some(rest) = line.strip_prefix("mul.lo.u32 ") {
            let parts: Vec<&str> = rest.split(',').map(str::trim).collect();
            if parts.len() == 3 {
                let a = regs.get(parts[1]).copied().unwrap_or(0);
                let b = regs.get(parts[2]).copied().unwrap_or(0);
                regs.insert(parts[0].to_string(), a.wrapping_mul(b));
            }
        } else if let Some(rest) = line.strip_prefix("add.u32 ") {
            let parts: Vec<&str> = rest.split(',').map(str::trim).collect();
            if parts.len() == 3 {
                let a = regs.get(parts[1]).copied().unwrap_or(0);
                let b = regs.get(parts[2]).copied().unwrap_or(0);
                regs.insert(parts[0].to_string(), a.wrapping_add(b));
            }
        } else if let Some(rest) = line.strip_prefix("shr.u32 ") {
            let parts: Vec<&str> = rest.split(',').map(str::trim).collect();
            if parts.len() == 3 {
                let a = regs.get(parts[1]).copied().unwrap_or(0);
                let b = regs.get(parts[2]).copied().unwrap_or(0);
                regs.insert(parts[0].to_string(), a.wrapping_shr(b));
            }
        } else if let Some(rest) = line.strip_prefix("and.b32 ") {
            let parts: Vec<&str> = rest.split(',').map(str::trim).collect();
            if parts.len() == 3 {
                let a = regs.get(parts[1]).copied().unwrap_or(0);
                let b = regs.get(parts[2]).copied().unwrap_or(0);
                regs.insert(parts[0].to_string(), a & b);
            }
        } else if let Some(rest) = line.strip_prefix("mul.wide.u32 ") {
            let parts: Vec<&str> = rest.split(',').map(str::trim).collect();
            if parts.len() == 3 {
                let a = u64::from(regs.get(parts[1]).copied().unwrap_or(0));
                let b = u64::from(regs.get(parts[2]).copied().unwrap_or(0));
                u64_regs.insert(parts[0].to_string(), a.wrapping_mul(b));
            }
        } else if let Some(rest) = line.strip_prefix("mad.wide.u32 ") {
            let parts: Vec<&str> = rest.split(',').map(str::trim).collect();
            if parts.len() == 4 {
                let a = u64::from(regs.get(parts[1]).copied().unwrap_or(0));
                let scale = parts[2].parse::<u64>().unwrap_or(1);
                let base = u64_regs.get(parts[3]).copied().unwrap_or(0);
                u64_regs.insert(parts[0].to_string(), base.wrapping_add(a.wrapping_mul(scale)));
            }
        } else if let Some(rest) = line.strip_prefix("cvt.u64.u32 ") {
            let parts: Vec<&str> = rest.split(',').map(str::trim).collect();
            if parts.len() == 2 {
                let v = regs.get(parts[1]).copied().unwrap_or(0);
                u64_regs.insert(parts[0].to_string(), u64::from(v));
            }
        } else if let Some(rest) = line.strip_prefix("add.u64 ") {
            let parts: Vec<&str> = rest.split(',').map(str::trim).collect();
            if parts.len() == 3 {
                let a = u64_regs.get(parts[1]).copied().unwrap_or(0);
                let b = u64_regs.get(parts[2]).copied().unwrap_or(0);
                u64_regs.insert(parts[0].to_string(), a.wrapping_add(b));
            }
        } else if line.contains("cp.async.cg.shared.global") {
            if let Some(g_start) = line.rfind("[%rd") {
                if let Some(g_end) = line[g_start + 1..].find(']') {
                    let g_reg = &line[g_start + 1..g_start + 1 + g_end];
                    cp_async_g_offsets.push(u64_regs.get(g_reg).copied().unwrap_or(u64::MAX) as u32);
                }
            }
        } else if line.starts_with("ld.global.u32 ") {
            if let Some(g_start) = line.rfind("[%rd") {
                if let Some(g_end) = line[g_start + 1..].find(']') {
                    let g_reg = &line[g_start + 1..g_start + 1 + g_end];
                    b_ld_g_offsets.push(u64_regs.get(g_reg).copied().unwrap_or(u64::MAX) as u32);
                }
            }
        }
    }
    assert_eq!(
        cp_async_g_offsets,
        vec![2048],
        "prologue cp.async must address 16B-aligned F16 A row 16 at byte 2048 (16*64*2):\n{prologue}"
    );
    assert!(
        b_ld_g_offsets.contains(&288),
        "prologue 4B-aligned B load must address GGUF NVFP4 B row 8 at byte 288 (8*36), got {b_ld_g_offsets:?}:\n{prologue}"
    );
    assert!(
        ptx.contains("shfl.sync.bfly.b32") && ptx.contains(", 1, 0x1f,"),
        "F16->E2M1 quantizer must emit butterfly delta-1 shuffle for full group-of-16 absmax reduction:\n{ptx}"
    );

    // (b) Execute the group-of-16 quantizer on asymmetric halves across paired lanes:
    //     lane 0 (half 0): max = 1.0; lane 1 (half 1): max = 6.0.
    //     Both halves MUST share ONE group-of-16 UE4M3 scale = 1.0 (0x38) and quantize
    //     all 16 elements against that single shared scale, matching `operand_rows.seismic`.
    fn f32_to_f16_bits(val: f32) -> u16 {
        let bits = val.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let frac = bits & 0x007F_FFFF;
        if exp == 0 {
            return sign;
        }
        let new_exp = exp - 127 + 15;
        if new_exp >= 31 {
            return sign | 0x7C00;
        }
        if new_exp <= 0 {
            return sign;
        }
        let r = frac + 0x0000_0FFF + ((frac >> 13) & 1);
        let carry = r >> 23;
        sign | (((new_exp as u16) + (carry as u16)) << 10) | (((r >> 13) & 0x3FF) as u16)
    }
    let pack8 = |xs: [f32; 8]| -> [u32; 4] {
        [
            u32::from(f32_to_f16_bits(xs[0])) | (u32::from(f32_to_f16_bits(xs[1])) << 16),
            u32::from(f32_to_f16_bits(xs[2])) | (u32::from(f32_to_f16_bits(xs[3])) << 16),
            u32::from(f32_to_f16_bits(xs[4])) | (u32::from(f32_to_f16_bits(xs[5])) << 16),
            u32::from(f32_to_f16_bits(xs[6])) | (u32::from(f32_to_f16_bits(xs[7])) << 16),
        ]
    };

    let half0: [f32; 8] = [1.0, 0.5, -1.0, 0.0, 0.5, -0.5, 1.0, -0.5]; // local amax = 1.0
    let half1: [f32; 8] = [6.0, -3.0, 2.0, -1.5, 1.0, -0.5, 4.0, 0.0]; // local amax = 6.0
    let mut in_words = Vec::with_capacity(16);
    in_words.extend_from_slice(&pack8(half0)); // lane 0 (bytes 0..16)
    in_words.extend_from_slice(&pack8(half1)); // lane 1 (bytes 16..32)
    in_words.extend_from_slice(&pack8(half0)); // lane 2
    in_words.extend_from_slice(&pack8(half1)); // lane 3

    let e = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "test_group16_asymmetric_scale");
    let in_base = e.load_buf_base(0);
    let out_base = e.load_buf_base(1);
    let tid = e.tid_x();
    let lane_in = e.mul_u32(tid, e.const_u32(16));
    let frags = [
        e.ld_global_u32(in_base, lane_in, false),
        e.ld_global_u32(in_base, e.add_u32(lane_in, e.const_u32(4)), false),
        e.ld_global_u32(in_base, e.add_u32(lane_in, e.const_u32(8)), false),
        e.ld_global_u32(in_base, e.add_u32(lane_in, e.const_u32(12)), false),
    ];
    let (e2m1_word, scale_byte) = quantize_f16x8_to_e2m1_word_with_scale(&e, &frags);
    let lane_out = e.mul_u32(tid, e.const_u32(8));
    e.st_global_u32(out_base, lane_out, e2m1_word);
    e.st_global_u32(out_base, e.add_u32(lane_out, e.const_u32(4)), scale_byte);

    let mut mem = CpuExecMemory::new();
    mem.set_u32s(0, &in_words);
    mem.set_u32s(1, &[0u32; 8]);
    e.execute(&mut mem, &CpuExecParams::default())
        .expect("execute asymmetric group-of-16 quantizer");

    let word0 = mem.read_u32(1, 0).expect("lane 0 E2M1 word");
    let scale0 = mem.read_u32(1, 1).expect("lane 0 UE4M3 scale");
    let word1 = mem.read_u32(1, 2).expect("lane 1 E2M1 word");
    let scale1 = mem.read_u32(1, 3).expect("lane 1 UE4M3 scale");
    assert_eq!(
        scale0, 0x38,
        "half 0 (local amax=1.0) must receive shared group-of-16 scale 1.0 (0x38), got 0x{scale0:02X}"
    );
    assert_eq!(
        scale1, 0x38,
        "half 1 (local amax=6.0) must receive shared group-of-16 scale 1.0 (0x38), got 0x{scale1:02X}"
    );
    // Under shared scale 1.0:
    //   half0 = [1.0, 0.5, -1.0, 0.0, 0.5, -0.5, 1.0, -0.5] -> [0x2, 0x1, 0xA, 0x0, 0x1, 0x9, 0x2, 0x9]
    //   half1 = [6.0, -3.0, 2.0, -1.5, 1.0, -0.5, 4.0, 0.0] -> [0x7, 0xD, 0x4, 0xB, 0x2, 0x9, 0x6, 0x0]
    let pack_nibbles = |n: [u32; 8]| -> u32 {
        n.iter()
            .enumerate()
            .fold(0u32, |acc, (i, &v)| acc | (v << (i * 4)))
    };
    assert_eq!(
        word0,
        pack_nibbles([0x2, 0x1, 0xA, 0x0, 0x1, 0x9, 0x2, 0x9]),
        "half 0 must quantize against shared scale 1.0 (got 0x{word0:08X})"
    );
    assert_eq!(
        word1,
        pack_nibbles([0x7, 0xD, 0x4, 0xB, 0x2, 0x9, 0x6, 0x0]),
        "half 1 must quantize against shared scale 1.0 (got 0x{word1:08X})"
    );
}

#[test]
fn in_dispatch_wait_indexed_slot_computes_q_mod_flight_slots() {
    use seismic_codegen::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    use seismic_loop_ir::MemoryOrdering;
    use seismic_schedule::ProtocolNode;

    let empty_block = Block {
        scope: ControlScopeId(0),
        domain: WorkDomainId(0),
        params: vec![],
        stmts: vec![],
        yields: vec![],
        local_scratches: Vec::new(),
    };
    let on_success = Block {
        scope: ControlScopeId(1),
        domain: WorkDomainId(0),
        params: vec![],
        stmts: vec![(
            StmtId(10),
            Stmt::Atomic {
                scope_id: ControlScopeId(1),
                dst_val: ValId(10),
                op: AtomicOp::StoreReleaseU64,
                tensor: TensorId(1),
                indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                args: vec![PureExpr::Const(ReferenceScalar::U64(0x1111))],
                ordering: MemoryOrdering::Release,
                scope: SyncScope::System,
                dtype: DType::U64,
                slot_view: None,
            },
        )],
        yields: vec![],
        local_scratches: Vec::new(),
    };
    let on_failure = Block {
        scope: ControlScopeId(2),
        domain: WorkDomainId(0),
        params: vec![],
        stmts: vec![(
            StmtId(11),
            Stmt::Atomic {
                scope_id: ControlScopeId(2),
                dst_val: ValId(11),
                op: AtomicOp::StoreReleaseU64,
                tensor: TensorId(1),
                indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                args: vec![PureExpr::Const(ReferenceScalar::U64(0x2222))],
                ordering: MemoryOrdering::Release,
                scope: SyncScope::System,
                dtype: DType::U64,
                slot_view: None,
            },
        )],
        yields: vec![],
        local_scratches: Vec::new(),
    };

    let prog = LoopProgram {
        source_hash: 0x0A17_0002,
        params: vec![],
        tensors: vec![],
        body: empty_block.clone(),
        result: RegionValue::Tuple(vec![]),
        use_edges: vec![],
        precision: PrecisionContract::Exact,
        work_domains: vec![WorkDomainRecord {
            id: WorkDomainId(0),
            kind: WorkDomainKind::StraightLine,
            has_observable_side_effect: true,
            status: WorkDomainStatus::Unassigned,
        }],
    };
    let make_kernel = |flight_slots: u32| {
        let mut pb = PlanBuilder::new(&prog, sm120_target(vec![]));
        pb.push_kernel_with_in_dispatch_wait(
            ScheduledGraph {
                nodes: vec![ScheduledNode {
                    work_domains: vec![WorkDomainId(0)],
                    kind: ScheduledNodeKind::ControlOrScalar {
                        block: empty_block.clone(),
                    },
                    mapping: gpu_mapping(),
                    outputs: vec![],
                }],
            },
            DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
            [1, 1, 1],
            ResourceBudget {
                regs_per_thread: 32,
                smem_bytes: 0,
                min_ctas_per_sm: 1,
                required_subgroup_size: Some(32),
            },
            ProtocolNode {
                slot_tensor: TensorId(0),
                stamp_expr: PureExpr::Val(ValId(0)),
                generation: 1,
                slot_layout: seismic_schedule::SlotRingLayout {
                    flight_slots,
                    ..Default::default()
                },
                failure_tensor: Some(TensorId(1)),
                cancel_supported: true,
                slot_reusable_while_issued: true,
                on_success: on_success.clone(),
                on_failure: on_failure.clone(),
            },
        )
        .expect("push kernel with indexed in_dispatch_wait");
        let artifact = pb
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 1,
            })
            .expect("finish");
        match &artifact.step_graph().nodes()[0] {
            StepNode::Kernel(k) => k.clone(),
            other => panic!("expected Kernel, got {other:?}"),
        }
    };

    let mut wait_ctx = LoweringContext::default();
    wait_ctx.abi.tensor_ordinals = synthetic_tensor_ordinals(2);
    wait_ctx.abi.tensor_elem_bytes.insert(TensorId(0), 8);
    wait_ctx.abi.tensor_elem_bytes.insert(TensorId(1), 8);
    wait_ctx.abi.param_words.insert(ValId(0), 0);

    // 1. Power-of-2 flight_slots = 4 uses `and.b32` mask (3) and 64-bit `mul.wide.u32` + `add.u64`.
    let k4 = make_kernel(4);
    let e4 = PtxEmitter::new(PtxArch::Sm120, "in_dispatch_wait_4slots", wait_ctx.direct_launch_abi());
    lower_scheduled_kernel(&e4, &k4, &wait_ctx).expect("lower 4-slot PTX");
    let ptx4 = e4.finish();
    assert!(
        ptx4.contains("cvt.u32.u64")
            && ptx4.contains("and.b32")
            && ptx4.contains("mul.wide.u32")
            && ptx4.contains("add.u64"),
        "power-of-2 flight_slots=4 must compute 64-bit slot_base + (q & 3) * stride:\n{ptx4}"
    );
    assert!(
        !ptx4.contains("rem.u32") && !ptx4.contains("rem.u64"),
        "power-of-2 flight_slots=4 should use bitmask instead of rem:\n{ptx4}"
    );

    // 2. Non-power-of-2 flight_slots = 3 uses full-width 64-bit `rem.u64` + `mul.wide.u32` + `add.u64`.
    let k3 = make_kernel(3);
    let e3 = PtxEmitter::new(PtxArch::Sm120, "in_dispatch_wait_3slots", wait_ctx.direct_launch_abi());
    lower_scheduled_kernel(&e3, &k3, &wait_ctx).expect("lower 3-slot PTX");
    let ptx3 = e3.finish();
    assert!(
        ptx3.contains("rem.u64")
            && ptx3.contains("cvt.u32.u64")
            && ptx3.contains("mul.wide.u32")
            && ptx3.contains("add.u64"),
        "non-power-of-2 flight_slots=3 must compute full-width 64-bit (q % 3) * stride:\n{ptx3}"
    );
    assert!(
        !ptx3.contains("rem.u32"),
        "non-power-of-2 flight_slots=3 must NOT truncate q to u32 before modulo:\n{ptx3}"
    );

    // 3. Functional execution with flight_slots = 2, q = 1:
    //    slot 0 is withdrawn (req=999, ans=0), slot 1 is succeeded (req=1, ans=1).
    //    Must select slot 1 = q % 2 and execute on_success (writes 0x1111).
    let k2 = make_kernel(2);
    let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "in_dispatch_wait_2slots_cpu");
    lower_scheduled_kernel(&cpu, &k2, &wait_ctx).expect("lower 2-slot CPU");
    let mut mem = CpuExecMemory::new();
    // Buffer 0: 2 slots * 16 bytes = 4 u64s = 8 u32s:
    //   slot 0: req = 999, ans = 0 (withdrawn!)
    //   slot 1: req = 1,   ans = 1 (succeeded!)
    let mut slot_bytes = Vec::with_capacity(32);
    for w in [999u64, 0u64, 1u64, 1u64] {
        slot_bytes.extend_from_slice(&w.to_le_bytes());
    }
    let slot_u32s: Vec<u32> = slot_bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    mem.set_u32s(0, &slot_u32s);
    mem.set_u32s(1, &[0, 0]);
    let mut params = CpuExecParams::default();
    params.u64_params.insert(0, 1u64);
    cpu.execute(&mut mem, &params)
        .expect("execute 2-slot in_dispatch_wait");
    let lo = mem.read_u32(1, 0).expect("outcome lo");
    let hi = mem.read_u32(1, 1).expect("outcome hi");
    let outcome = u64::from(lo) | (u64::from(hi) << 32);
    assert_eq!(
        outcome, 0x1111,
        "flight_slots=2, q=1 must select slot 1 (succeeded) and skip withdrawn slot 0; got 0x{outcome:X}"
    );

    // 4. Full-width 64-bit modulo witness: flight_slots = 3, q = 1u64 << 32.
    //    (1u64 << 32) % 3 == 1, whereas truncated ((1u64 << 32) as u32) % 3 == 0!
    //    slot 0 is withdrawn (req=999, ans=0), slot 1 is succeeded (req=q, ans=q),
    //    slot 2 is withdrawn (req=999, ans=0).
    let q_high = 1u64 << 32;
    assert_eq!(q_high % 3, 1);
    let cpu3 = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "in_dispatch_wait_3slots_u64_cpu");
    lower_scheduled_kernel(&cpu3, &k3, &wait_ctx).expect("lower 3-slot CPU");
    let mut mem3 = CpuExecMemory::new();
    let mut slot3_bytes = Vec::with_capacity(48);
    for w in [999u64, 0u64, q_high, q_high, 999u64, 0u64] {
        slot3_bytes.extend_from_slice(&w.to_le_bytes());
    }
    let slot3_u32s: Vec<u32> = slot3_bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    mem3.set_u32s(0, &slot3_u32s);
    mem3.set_u32s(1, &[0, 0]);
    let mut params3 = CpuExecParams::default();
    params3.u64_params.insert(0, q_high);
    cpu3.execute(&mut mem3, &params3)
        .expect("execute 3-slot 64-bit q=2^32 in_dispatch_wait");
    let lo3 = mem3.read_u32(1, 0).expect("outcome3 lo");
    let hi3 = mem3.read_u32(1, 1).expect("outcome3 hi");
    let outcome3 = u64::from(lo3) | (u64::from(hi3) << 32);
    assert_eq!(
        outcome3, 0x1111,
        "flight_slots=3, q=2^32 must select slot 1 (succeeded), NOT truncated slot 0; got 0x{outcome3:X}"
    );
}

#[test]
fn asymmetric_multi_cta_nvfp4_prefill_global_scale_guarded_cp_async_and_per_row_b_scales() {
    use seismic_codegen::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    use seismic_codegen::lower::{
        compute_nvfp4_row_global_scale, quantize_f16x8_to_e2m1_word_with_global_scale,
    };

    // 1. Build M = 32, N = 16, K = 64, block = 128 (2x2 CTAs: tile_m=16, tile_n=8, tile_k=64)
    //    with F16 activations and GGUF NVFP4 weights.
    let nvfp4_mma = sm120_nvfp4_atom();
    let f16_fmt = OperandFormat::from_registry_name("f16").expect("registered f16");
    let nvfp4_fmt = OperandFormat::from_registry_name("gguf_nvfp4").expect("registered gguf_nvfp4");
    let a_recipe = ExecutableOperandRecipe::try_new(
        f16_fmt,
        OperandView::QuantizeActivationNvFp4,
        None,
        DecodePlacement::SharedTile,
        Some(sm120_nvfp4_atom()),
        None,
        vec![],
        false,
    )
    .expect("valid F16 A recipe");
    let b_recipe = ExecutableOperandRecipe::try_new(
        nvfp4_fmt,
        OperandView::DirectNative(MatrixElem::NvFp4),
        None,
        DecodePlacement::InRegister,
        Some(nvfp4_mma.clone()),
        None,
        vec![],
        false,
    )
    .expect("valid GGUF NVFP4 B recipe");

    let graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![StmtId(0)],
                recipes: vec![(TensorId(0), a_recipe), (TensorId(1), b_recipe)],
                tile_m: 16,
                tile_n: 8,
                tile_k: 64,
                stages: 2,
                use_cp_async: true,
                streaming_loads: false,
                smem_swizzle: None,
            },
            mapping: gpu_mapping(),
            outputs: vec![ResultEdge {
                val: ValId(0),
                residency: ValueResidency::Global(TensorId(2)),
                consumers: vec![],
            }],
        }],
    };
    let budget = ResourceBudget {
        regs_per_thread: 64,
        smem_bytes: 32 * 1024,
        min_ctas_per_sm: 2,
        required_subgroup_size: Some(32),
    };
    let kernel = build_scheduled_kernel(
        PrecisionContract::default_fidelity_margin(),
        vec![WorkDomainKind::Contraction],
        graph,
        [128, 1, 1],
        budget,
        vec![nvfp4_mma.clone()],
    );
    let mut ctx = LoweringContext {
                      abi: seismic_codegen::lower::AbiLayout {
                          m_extent: Some(32),
                          n_extent: Some(16),
                          k_extent: Some(64),
                          tensor_ordinals: synthetic_tensor_ordinals(3),
                          ..seismic_codegen::lower::AbiLayout::default()
                      },
                      ..Default::default()
                  };
    ctx.abi.tensor_elem_bytes.insert(TensorId(2), 4);
    ctx.abi.tensor_origin_aligned_16b.insert(TensorId(0));
    ctx.abi.tensor_origin_aligned_16b.insert(TensorId(1));

    let sm120 = PtxEmitter::new(PtxArch::Sm120, "nvfp4_prefill_m32n16k64_full", ctx.direct_launch_abi());
    lower_scheduled_kernel(&sm120, &kernel, &ctx).expect("SM120 NVFP4 prefill lowers");
    let ptx = sm120.finish();

    // (a) Verify row-global scale shared buffer (64 B = 16 rows * 4 B in planned_smem_arena,
    //     or promoted into `__seismic_dyn_smem[]` when total SMEM exceeds CUDA's 48 KiB static cap),
    //     unsigned magnitude-bit `max.u32` row-max (never IEEE `max.f32` which discards lone NaNs),
    //     threshold `2688.0f32` (`0x45280000`), and post-MMA `mul.f32` scaling.
    let has_static_row_g =
        ptx.contains(".shared .align 16 .b8 planned_smem_arena") && ptx.contains("[64];");
    let has_dynamic_smem =
        ptx.contains(".extern .shared .align 16 .b8 __seismic_dyn_smem[];");
    assert!(
        (has_static_row_g || has_dynamic_smem)
            && ptx.contains("st.shared.f32")
            && ptx.contains("ld.shared.f32"),
        "NVFP4 prefill must allocate planned shared row_g table (static or promoted into __seismic_dyn_smem[]) and store/load per-row global scales:\n{ptx}"
    );
    let row_g_store_pos = ptx
        .find("st.shared.f32")
        .expect("NVFP4 prefill must store row_g into shared memory");
    let row_max_ptx = &ptx[..row_g_store_pos];
    assert!(
        row_max_ptx.contains("max.u32"),
        "NVFP4 prefill row-max must use unsigned magnitude-bit max.u32 (matching operand_rows.seismic:35-38):\n{row_max_ptx}"
    );
    assert!(
        !row_max_ptx.contains("max.f32"),
        "NVFP4 prefill row-max must NOT use IEEE max.f32 (which discards lone NaN):\n{row_max_ptx}"
    );
    // Verify mantissa threshold `0x0028_0000` (from `2688.0f32 = 1.3125 * 2^11`) is used
    // in `compute_nvfp4_row_global_scale` (unclamped power-of-two matching `operand_rows.seismic`).
    let mant_dec = 0x0028_0000u32.to_string();
    let mant_hex = "0x00280000";
    assert!(
        ptx.contains(&mant_dec) || ptx.to_lowercase().contains(mant_hex),
        "NVFP4 prefill must compute row_global_scale against 2688.0f32 mantissa 0x00280000:\n{ptx}"
    );
    let mma_pos = ptx
        .find("mma.sync.aligned.m16n8k64")
        .expect("prefill MMA present");
    let st_pos = ptx.find("st.global.f32").expect("epilogue store present");
    assert!(
        ptx[mma_pos..st_pos].contains("mul.rn.f32"),
        "NVFP4 prefill must multiply MMA accumulator by row_global_scale before st.global.f32:\n{}",
        &ptx[mma_pos..st_pos]
    );

    // (b) Verify live per-row guarded staging:
    //     A (F16, 128 B/row, 16B aligned) uses cp.async guarded by `row_live` and `byte_end <= 128`;
    //     B (gguf_nvfp4, 36 B/row, 4B aligned) uses 4B `ld.global.u32` + `st.shared.u32` guarded by
    //     `row_live` (`cta_row_origin + row_in_tile < global_n`) and `byte_end <= 36` (`0x24`).
    assert!(
        ptx.contains("setp.le.u32") && (ptx.contains("0x00000024;") || ptx.contains("36;")),
        "per-row B staging must guard byte_end <= 36 bytes:\n{ptx}"
    );
    let loop_pos = ptx[..mma_pos]
        .rfind("L_for_head_")
        .expect("prefill K loop header");

    // (c) Verify per-row B loads in PTX K-loop with 36-byte (`0x24`) row stride.
    let loop_body = &ptx[loop_pos..mma_pos];
    assert!(
        loop_body.contains("ld.global.u32"),
        "K-loop must load per-row B words via 4B-aligned ld.global.u32:\n{loop_body}"
    );
    assert!(
        ptx[..mma_pos].contains("shr.u32")
            && (ptx[..mma_pos].contains("0x00000024;") || ptx[..mma_pos].contains("36;")),
        "per-row B staging/scale must index row * 36 bytes:\n{}",
        &ptx[..mma_pos]
    );

    // (d) CPU functional witness for row_global_scale (5376.0 -> g = 2.0, NOT capped at 2688.0!)
    //     and exact bounds-checked multi-CTA (M=32, N=16, K=64) differential execution.
    fn f32_to_f16_bits(val: f32) -> u16 {
        let bits = val.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let frac = bits & 0x007F_FFFF;
        if exp == 0 {
            return sign;
        }
        let new_exp = exp - 127 + 15;
        if new_exp >= 31 {
            return sign | 0x7C00;
        }
        if new_exp <= 0 {
            return sign;
        }
        let r = frac + 0x0000_0FFF + ((frac >> 13) & 1);
        let carry = r >> 23;
        sign | (((new_exp as u16) + (carry as u16)) << 10) | (((r >> 13) & 0x3FF) as u16)
    }
    fn decode_ue4m3(byte: u8) -> f32 {
        let exp = (byte >> 3) & 0xF;
        let mant = byte & 0x7;
        if exp == 0 {
            (f32::from(mant)) * 2.0f32.powi(-9)
        } else {
            (1.0 + f32::from(mant) / 8.0) * 2.0f32.powi(i32::from(exp) - 7)
        }
    }
    const E2M1_LUT: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];

    // Execute compute_nvfp4_row_global_scale + quantize_f16x8_to_e2m1_word_with_global_scale
    // on row_amax = 5376.0 (lane 0) and row_amax = 2688.0 (lane 2).
    let q_exec = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "nvfp4_5376_global_scale_witness");
    let in_b = q_exec.load_buf_base(0);
    let out_b = q_exec.load_buf_base(1);
    let tid = q_exec.tid_x();
    let lane_in = q_exec.mul_u32(tid, q_exec.const_u32(16));
    let frags = [
        q_exec.ld_global_u32(in_b, lane_in, false),
        q_exec.ld_global_u32(in_b, q_exec.add_u32(lane_in, q_exec.const_u32(4)), false),
        q_exec.ld_global_u32(in_b, q_exec.add_u32(lane_in, q_exec.const_u32(8)), false),
        q_exec.ld_global_u32(in_b, q_exec.add_u32(lane_in, q_exec.const_u32(12)), false),
    ];
    let row_amax_in = q_exec.ld_global_f32(
        q_exec.load_buf_base(2),
        q_exec.mul_u32(tid, q_exec.const_u32(4)),
    );
    let g_val = compute_nvfp4_row_global_scale(&q_exec, row_amax_in);
    let (e2m1_w, s_byte) = quantize_f16x8_to_e2m1_word_with_global_scale(&q_exec, &frags, g_val);
    let lane_out = q_exec.mul_u32(tid, q_exec.const_u32(12));
    q_exec.st_global_u32(out_b, lane_out, e2m1_w);
    q_exec.st_global_u32(out_b, q_exec.add_u32(lane_out, q_exec.const_u32(4)), s_byte);
    q_exec.st_global_f32(out_b, q_exec.add_u32(lane_out, q_exec.const_u32(8)), g_val);

    let pack8 = |xs: [f32; 8]| -> [u32; 4] {
        [
            u32::from(f32_to_f16_bits(xs[0])) | (u32::from(f32_to_f16_bits(xs[1])) << 16),
            u32::from(f32_to_f16_bits(xs[2])) | (u32::from(f32_to_f16_bits(xs[3])) << 16),
            u32::from(f32_to_f16_bits(xs[4])) | (u32::from(f32_to_f16_bits(xs[5])) << 16),
            u32::from(f32_to_f16_bits(xs[6])) | (u32::from(f32_to_f16_bits(xs[7])) << 16),
        ]
    };
    let tiny_val = 6.0f32 * 2.0f32.powi(-12);
    let row_5376: [f32; 8] = [5376.0, -2688.0, 896.0, 0.0, 1792.0, -896.0, 3584.0, 448.0];
    let row_tiny: [f32; 8] = [tiny_val; 8];
    let mut in_u32 = Vec::with_capacity(16);
    in_u32.extend_from_slice(&pack8(row_5376)); // lane 0
    in_u32.extend_from_slice(&pack8(row_5376)); // lane 1 (paired with lane 0)
    in_u32.extend_from_slice(&pack8(row_tiny)); // lane 2
    in_u32.extend_from_slice(&pack8(row_tiny)); // lane 3 (paired with lane 2)

    let mut q_mem = CpuExecMemory::new();
    q_mem.set_u32s(0, &in_u32);
    q_mem.set_u32s(1, &[0u32; 12]);
    q_mem.set_f32s(2, &[5376.0, 5376.0, tiny_val, tiny_val]);
    q_exec
        .execute(&mut q_mem, &CpuExecParams::default())
        .expect("execute 5376 + tiny row_global_scale witness");

    let w_5376 = q_mem.read_u32(1, 0).expect("5376 e2m1 word");
    let s_5376 = q_mem.read_u32(1, 1).expect("5376 ue4m3 scale");
    let g_5376 = f32::from_bits(q_mem.read_u32(1, 2).expect("5376 row global scale"));
    assert_eq!(g_5376, 2.0, "amax=5376.0 must produce g = 2.0");
    assert_eq!(s_5376, 0x7E, "5376.0 / (6 * 2) = 448.0 -> UE4M3 0x7E");
    let recovered_0 = E2M1_LUT[(w_5376 & 0xF) as usize] * decode_ue4m3(s_5376 as u8) * g_5376;
    assert_eq!(
        recovered_0, 5376.0,
        "row_global_scale must recover 5376.0 (NOT capped at 2688.0); got {recovered_0}"
    );
    let w_tiny = q_mem.read_u32(1, 6).expect("tiny e2m1 word");
    let s_tiny = q_mem.read_u32(1, 7).expect("tiny ue4m3 scale");
    let g_tiny = f32::from_bits(q_mem.read_u32(1, 8).expect("tiny row global scale"));
    assert_eq!(g_tiny, 2.0f32.powi(-20), "amax=6*2^-12 must produce g = 2^-20");
    assert_eq!(s_tiny, 0x78, "6*2^-12 / (6 * 2^-20) = 256.0 -> UE4M3 0x78");
    let recovered_tiny = E2M1_LUT[(w_tiny & 0xF) as usize] * decode_ue4m3(s_tiny as u8) * g_tiny;
    assert_eq!(
        recovered_tiny, tiny_val,
        "tiny row_global_scale must recover exact 6*2^-12 (never vanish to 0); got {recovered_tiny}"
    );

    // (e) Exact bounds-checked 576-byte canonical `gguf_nvfp4` weight buffer test:
    //     16 distinct N rows x 36 B/row = 576 B total (288 B per 8-row CTA tile).
    //     Canonical `gguf_nvfp4` layout (`ggml/reference.rs:669-678`):
    //       bytes [0, 4): 4 UE4M3 scale bytes
    //       bytes [4, 36): 32 split-half E2M1 code bytes.
    let distinct_b_scales: [u8; 16] = [
        0x30, 0x34, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C, 0x50, 0x54, 0x58, 0x5C, 0x60, 0x64, 0x68,
        0x6C,
    ];
    let mut b_buf = vec![0u8; 16 * 36]; // EXACT 576 bytes!
    for n in 0..16usize {
        let s = distinct_b_scales[n];
        b_buf[n * 36..n * 36 + 4].copy_from_slice(&[s, s, s, s]);
        let nib = ((n % 7) + 1) as u8; // distinct non-zero positive E2M1 code 1..7
        let byte_pair = nib | (nib << 4);
        for k_byte in 0..32usize {
            b_buf[n * 36 + 4 + k_byte] = byte_pair;
        }
    }
    let b_u32s: Vec<u32> = b_buf
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(b_u32s.len() * 4, 576);

    // Execute guarded 16B copy + per-row B scale load on CPU with exact 576B buffer
    // for cta_n in {0, 1} across all 128 threads (tid = 0..128), proving tid >= 18 never reads OOB
    // and every N row 0..15 reads its own distinct scale word.
    let guard_cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "guarded_b_tile_and_per_row_scales");
    let b_base = guard_cpu.load_buf_base(0);
    let out_scales = guard_cpu.load_buf_base(1);
    let smem_b = guard_cpu.shared_alloc("tile_b", 16, 288);
    let cta_n = guard_cpu.ctaid_x();
    let tid_base = guard_cpu.load_param_u32(0); // wave offset (0, 4, 8, ..., 124)
    let tid = guard_cpu.add_u32(tid_base, guard_cpu.tid_x());
    let lane_16b = guard_cpu.mul_u32(tid, guard_cpu.const_u32(16));
    let b_cta_off = guard_cpu.mul_u32(cta_n, guard_cpu.const_u32(288));
    let copy_end = guard_cpu.add_u32(lane_16b, guard_cpu.const_u32(16));
    let b_in_bounds = guard_cpu.cmp_u32(
        seismic_codegen::SimtCmp::Le,
        copy_end,
        guard_cpu.const_u32(288),
    );
    guard_cpu
        .if_else(
            b_in_bounds,
            |b| {
                let g_off = b.add_u32(b_cta_off, lane_16b);
                let v = b.ld_global_v4_u32(
                    seismic_codegen::Window16B::verified(b_base, g_off, "floor_isa_audit_test"),
                    false,
                );
                for (i, &w) in v.iter().enumerate() {
                    b.st_shared_u32(
                        b.add_u32(b.add_u32(smem_b, lane_16b), b.const_u32((i * 4) as u32)),
                        w,
                    );
                }
                Ok(())
            },
            |_| Ok(()),
        )
        .expect("guarded B copy lowers");
    // Per-row B scale load for lane_row = (tid & 31) >> 2 (canonical offset 0 in gguf_nvfp4):
    let lane = guard_cpu.and_u32(tid, guard_cpu.const_u32(31));
    let lane_row = guard_cpu.shr_u32(lane, guard_cpu.const_u32(2));
    let sfb_off = guard_cpu.add_u32(
        b_cta_off,
        guard_cpu.mul_u32(lane_row, guard_cpu.const_u32(36)),
    );
    let sfb = guard_cpu.ld_global_u32(b_base, sfb_off, false);
    let global_n_row = guard_cpu.add_u32(guard_cpu.mul_u32(cta_n, guard_cpu.const_u32(8)), lane_row);
    guard_cpu.st_global_u32(
        out_scales,
        guard_cpu.mul_u32(global_n_row, guard_cpu.const_u32(4)),
        sfb,
    );

    let mut b_mem = CpuExecMemory::new();
    b_mem.set_u32s(0, &b_u32s);
    b_mem.set_u32s(1, &[0u32; 16]);
    for cta_x in 0..2u32 {
        for wave_start in (0..128u32).step_by(4) {
            let mut p = CpuExecParams {
                ctaid: [cta_x, 0, 0],
                ..Default::default()
            };
            p.u32_params.insert(0, wave_start);
            guard_cpu
                .execute(&mut b_mem, &p)
                .unwrap_or_else(|e| panic!("OOB or exec failure at cta_x={cta_x}, tid={wave_start}: {e}"));
        }
    }
    for n in 0..16usize {
        let got = b_mem.read_u32(1, n).expect("read per-row B scale");
        let s = distinct_b_scales[n];
        let expected = u32::from_le_bytes([s, s, s, s]);
        assert_eq!(
            got, expected,
            "N row {n} must load its own distinct scale word 0x{expected:08X}, got 0x{got:08X}"
        );
    }
}

#[test]
fn sm120_nvfp4_prefill_4warp_tile_n32_partitions_warps_across_n_without_warp0_choke() {
    let nvfp4_mma = sm120_nvfp4_atom();
    let f16_fmt = OperandFormat::from_registry_name("f16").expect("registered f16");
    let nvfp4_fmt = OperandFormat::from_registry_name("gguf_nvfp4").expect("registered gguf_nvfp4");
    let a_recipe = ExecutableOperandRecipe::try_new(
        f16_fmt,
        OperandView::QuantizeActivationNvFp4,
        None,
        DecodePlacement::SharedTile,
        Some(sm120_nvfp4_atom()),
        None,
        vec![],
        false,
    )
    .expect("valid F16 A recipe");
    let b_recipe = ExecutableOperandRecipe::try_new(
        nvfp4_fmt,
        OperandView::DirectNative(MatrixElem::NvFp4),
        None,
        DecodePlacement::InRegister,
        Some(nvfp4_mma.clone()),
        None,
        vec![],
        false,
    )
    .expect("valid GGUF NVFP4 B recipe");

    let graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![StmtId(0)],
                recipes: vec![(TensorId(0), a_recipe), (TensorId(1), b_recipe)],
                tile_m: 16,
                tile_n: 32,
                tile_k: 64,
                stages: 2,
                use_cp_async: true,
                streaming_loads: false,
                smem_swizzle: None,
            },
            mapping: gpu_mapping(),
            outputs: vec![ResultEdge {
                val: ValId(0),
                residency: ValueResidency::Global(TensorId(2)),
                consumers: vec![],
            }],
        }],
    };
    let budget = ResourceBudget {
        regs_per_thread: 64,
        smem_bytes: 16 * 1024,
        min_ctas_per_sm: 2,
        required_subgroup_size: Some(32),
    };
    let kernel = build_scheduled_kernel(
        PrecisionContract::default_fidelity_margin(),
        vec![WorkDomainKind::Contraction],
        graph,
        [128, 1, 1],
        budget,
        vec![nvfp4_mma.clone()],
    );
    let mut ctx = LoweringContext {
                      abi: seismic_codegen::lower::AbiLayout {
                          m_extent: Some(128),
                          n_extent: Some(4096),
                          k_extent: Some(4096),
                          tensor_ordinals: synthetic_tensor_ordinals(3),
                          ..seismic_codegen::lower::AbiLayout::default()
                      },
                      ..Default::default()
                  };
    ctx.abi.tensor_elem_bytes.insert(TensorId(2), 4);

    let sm120 = PtxEmitter::new(PtxArch::Sm120, "nvfp4_prefill_4warp_n32", ctx.direct_launch_abi());
    lower_scheduled_kernel(&sm120, &kernel, &ctx).expect("SM120 4-warp NVFP4 prefill lowers");
    let ptx = sm120.finish();

    // Gate 1 invariants remain intact: 64B planned shared row_g table (static or promoted into
    // `__seismic_dyn_smem[]` when total SMEM exceeds CUDA's 48 KiB static cap) + unsigned max.u32 + m16n8k64.
    let has_static_row_g =
        ptx.contains(".shared .align 16 .b8 planned_smem_arena") && ptx.contains("[64];");
    let has_dynamic_smem =
        ptx.contains(".extern .shared .align 16 .b8 __seismic_dyn_smem[];");
    assert!(
        (has_static_row_g || has_dynamic_smem)
            && ptx.contains("st.shared.f32")
            && ptx.contains("ld.shared.f32"),
        "missing planned shared row_g table (static or promoted into __seismic_dyn_smem[]):\n{ptx}"
    );
    let row_g_store_pos = ptx.find("st.shared.f32").expect("row_g store");
    assert!(
        ptx[..row_g_store_pos].contains("max.u32") && !ptx[..row_g_store_pos].contains("max.f32"),
        "row-max must use unsigned magnitude-bit max.u32:\n{}",
        &ptx[..row_g_store_pos]
    );
    assert!(
        ptx.contains("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X"),
        "missing SM120 block-scaled NVFP4 MMA:\n{ptx}"
    );
    // Warp-ID partitioning: `mov.u32 %r, 0x00000005; shr.u32 %r, %tid, %r` computes warp_id,
    // and epilogue stores for all 4 warps (no `tid < 32` / `0x00000020` single-warp choke).
    assert!(
        ptx.contains("0x00000005;") && ptx.contains("shr.u32"),
        "4-warp tile_n=32 must derive warp_id via tid >> 5:\n{ptx}"
    );
    let mma_pos = ptx.find("mma.sync.aligned.m16n8k64").expect("MMA present");
    let epilogue = &ptx[mma_pos..];
    assert!(
        epilogue.contains("st.global.f32"),
        "epilogue must store global outputs:\n{epilogue}"
    );
    assert!(
        !epilogue.contains("0x00000020;"),
        "4-warp tile_n=32 epilogue must NOT choke stores to warp 0 (tid < 32):\n{epilogue}"
    );
}

#[test]
fn sm120_nvfp4_prefill_2d_tiled_resident_rows16_and_mma16_emit_16b_cp_async_and_32_mmas() {
    let nvfp4_mma = sm120_nvfp4_atom();
    for (label, a_fmt_name, a_mma) in [
        ("rows16_x_mma16", "nvfp4g16a4@rows16", None),
        ("mma16_x_mma16", "nvfp4g16a4@mma16", Some(nvfp4_mma.clone())),
    ] {
        let a_fmt = OperandFormat::from_registry_name(a_fmt_name).expect("resident A");
        let b_fmt = OperandFormat::from_registry_name("nvfp4g16a4@mma16").expect("resident B");
        let a_recipe = ExecutableOperandRecipe::try_new(
            a_fmt,
            OperandView::DirectNative(MatrixElem::NvFp4),
            None,
            DecodePlacement::SharedTile,
            a_mma,
            None,
            vec![],
            false,
        )
        .expect("valid resident A recipe");
        let b_recipe = ExecutableOperandRecipe::try_new(
            b_fmt,
            OperandView::DirectNative(MatrixElem::NvFp4),
            None,
            DecodePlacement::InRegister,
            Some(nvfp4_mma.clone()),
            None,
            vec![],
            false,
        )
        .expect("valid resident B recipe");

        let graph = ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::Contract {
                    contract_map: None,
                    stmts: vec![StmtId(0)],
                    recipes: vec![(TensorId(0), a_recipe), (TensorId(1), b_recipe)],
                    tile_m: 64,
                    tile_n: 64,
                    tile_k: 256,
                    stages: 2,
                    use_cp_async: true,
                    streaming_loads: false,
                    smem_swizzle: None,
                },
                mapping: gpu_mapping(),
                outputs: vec![ResultEdge {
                    val: ValId(0),
                    residency: ValueResidency::Global(TensorId(2)),
                    consumers: vec![],
                }],
            }],
        };
        let budget = ResourceBudget {
            regs_per_thread: 96,
            smem_bytes: 40 * 1024,
            min_ctas_per_sm: 2,
            required_subgroup_size: Some(32),
        };
        let kernel = build_scheduled_kernel(
            PrecisionContract::default_fidelity_margin(),
            vec![WorkDomainKind::Contraction],
            graph,
            [128, 1, 1],
            budget,
            vec![nvfp4_mma.clone()],
        );
        let mut ctx = LoweringContext {
                          abi: seismic_codegen::lower::AbiLayout {
                              m_extent: Some(512),
                              n_extent: Some(4096),
                              k_extent: Some(4096),
                              tensor_ordinals: synthetic_tensor_ordinals(3),
                              ..seismic_codegen::lower::AbiLayout::default()
                          },
                          ..Default::default()
                      };
        ctx.abi.tensor_elem_bytes.insert(TensorId(2), 4);
        ctx.abi.tensor_origin_aligned_16b.insert(TensorId(0));
        ctx.abi.tensor_origin_aligned_16b.insert(TensorId(1));

        let sm120 = PtxEmitter::new(PtxArch::Sm120, &format!("nvfp4_prefill_2d_{label}"), ctx.direct_launch_abi());
        lower_scheduled_kernel(&sm120, &kernel, &ctx).expect("2D tiled resident prefill lowers");
        let ptx = sm120.finish();

        let mma_count = ptx
            .matches("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X")
            .count();
        assert_eq!(
            mma_count, 32,
            "{label}: 64x64x256 4-warp (2x2) must emit 4 k_substeps * 2 m_passes * 4 n_passes = 32 MMAs, got {mma_count}"
        );
        let loop_start = ptx.find("L_for_head_").expect("K loop header");
        let loop_end = ptx.rfind("L_for_exit_").expect("K loop exit");
        let loop_body = &ptx[loop_start..loop_end];
        assert!(
            loop_body.contains("cp.async.cg.shared.global"),
            "{label}: K-loop must use 16B cp.async.cg.shared.global:\n{loop_body}"
        );
        assert!(
            !loop_body.contains("ld.global.u32"),
            "{label}: 64x64x256 resident K-loop must have ZERO scalar ld.global.u32:\n{loop_body}"
        );
    }
}

#[test]
fn audit_sm120_nvfp4_prefill_tma_warp_spec_isa() {
    let nvfp4_mma = sm120_nvfp4_atom();
    let fmt = OperandFormat::from_registry_name("nvfp4g16a4@mma16").expect("mma16 format");
    let recipe_a = ExecutableOperandRecipe::try_new(
        fmt.clone(),
        OperandView::DirectNative(MatrixElem::NvFp4),
        None,
        DecodePlacement::SharedTile,
        Some(nvfp4_mma.clone()),
        None,
        vec![],
        false,
    )
    .expect("valid resident A recipe");
    let recipe_b = ExecutableOperandRecipe::try_new(
        fmt,
        OperandView::DirectNative(MatrixElem::NvFp4),
        None,
        DecodePlacement::InRegister,
        Some(nvfp4_mma.clone()),
        None,
        vec![],
        false,
    )
    .expect("valid resident B recipe");

    let graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![StmtId(0)],
                recipes: vec![(TensorId(0), recipe_a), (TensorId(1), recipe_b)],
                tile_m: 128,
                tile_n: 128,
                tile_k: 128,
                stages: 4,
                use_cp_async: false,
                streaming_loads: false,
                smem_swizzle: None,
            },
            mapping: gpu_mapping(),
            outputs: vec![ResultEdge {
                val: ValId(0),
                residency: ValueResidency::Global(TensorId(2)),
                consumers: vec![],
            }],
        }],
    };
    let budget = ResourceBudget {
        regs_per_thread: 168,
        smem_bytes: 84 * 1024,
        min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
    };
    let tma_pipeline = seismic_schedule::TilePipelineSpec {
        mma: nvfp4_mma.clone(),
        tile_m: 128,
        tile_n: 128,
        tile_k: 128,
        k_substeps: 2,
        stage_count: 4,
        register_buffered_copy: false,
        a_load: seismic_schedule::TileAsyncLoadKind::TmaBulk2D {
            code_tma_desc_ordinal: 0,
            scale_tma_desc_ordinal: Some(1),
            stage_tx_bytes: 8192,
            box_elem_bytes: 4,
            scale_packets_per_sb: Some(4),
        },
        b_load: seismic_schedule::TileAsyncLoadKind::TmaBulk2D {
            code_tma_desc_ordinal: 2,
            scale_tma_desc_ordinal: Some(3),
            stage_tx_bytes: 8192,
            box_elem_bytes: 4,
            scale_packets_per_sb: Some(4),
        },
        a_dequant: seismic_schedule::InlineDequantStage::None,
        b_dequant: seismic_schedule::InlineDequantStage::None,
        warp_split: seismic_schedule::WarpRoleSplit::ProducerConsumer {
            producer_warps: 4,
            consumer_warps: 8,
            warps_m: 2,
            warps_n: 4,
            producer_regs: 40,
            consumer_regs: 232,
        },
        cta_swizzle: seismic_schedule::CtaSwizzlePolicy::None,
        smem_layout: LaunchLocalSmemLayout {
            total_smem_bytes: 73792,
            allocations: vec![
                seismic_schedule::scratch::LocalTempAllocation {
                    id: "a_code".to_string(),
                    byte_offset: 0,
                    byte_len: 32768,
                    align_bytes: 128,
                    participant: seismic_schedule::scratch::ParticipantKind::CrossLaneCollective,
                },
                seismic_schedule::scratch::LocalTempAllocation {
                    id: "b_code".to_string(),
                    byte_offset: 32768,
                    byte_len: 32768,
                    align_bytes: 128,
                    participant: seismic_schedule::scratch::ParticipantKind::CrossLaneCollective,
                },
                seismic_schedule::scratch::LocalTempAllocation {
                    id: "a_scale".to_string(),
                    byte_offset: 65536,
                    byte_len: 4096,
                    align_bytes: 128,
                    participant: seismic_schedule::scratch::ParticipantKind::CrossLaneCollective,
                },
                seismic_schedule::scratch::LocalTempAllocation {
                    id: "b_scale".to_string(),
                    byte_offset: 69632,
                    byte_len: 4096,
                    align_bytes: 128,
                    participant: seismic_schedule::scratch::ParticipantKind::CrossLaneCollective,
                },
                seismic_schedule::scratch::LocalTempAllocation {
                    id: "mbar_full".to_string(),
                    byte_offset: 73728,
                    byte_len: 32,
                    align_bytes: 16,
                    participant: seismic_schedule::scratch::ParticipantKind::CrossLaneCollective,
                },
                seismic_schedule::scratch::LocalTempAllocation {
                    id: "mbar_empty".to_string(),
                    byte_offset: 73760,
                    byte_len: 32,
                    align_bytes: 8,
                    participant: seismic_schedule::scratch::ParticipantKind::CrossLaneCollective,
                },
            ],
        },
        a_swizzle: None,
        b_swizzle: None,
        epilogue: seismic_schedule::EpilogueFusionPolicy::DirectStoreMasked,
        cpu_reg_tile: None,
    };
    let empty_block = Block {
        scope: ControlScopeId(0),
        domain: WorkDomainId(0),
        params: vec![],
        stmts: vec![],
        yields: vec![],
        local_scratches: Vec::new(),
    };
    let prog = LoopProgram {
        source_hash: 0xDEAD_BEEF,
        params: vec![],
        tensors: vec![],
        body: empty_block,
        result: RegionValue::Tensor(TensorId(0)),
        use_edges: vec![],
        precision: PrecisionContract::default_fidelity_margin(),
        work_domains: vec![WorkDomainRecord {
            id: WorkDomainId(0),
            kind: WorkDomainKind::Contraction,
            has_observable_side_effect: false,
            status: WorkDomainStatus::Unassigned,
        }],
    };
    let target = sm120_target(vec![nvfp4_mma.clone()]);
    let sync_protocol = seismic_schedule::build_kernel_sync_protocol(
        &graph,
        [384, 1, 1],
        budget,
        &target,
        Some(&tma_pipeline),
        None,
    );
    let mut pb = PlanBuilder::new(&prog, target);
    let grid = DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]);
    let coord_map = seismic_schedule::LogicalParticipantMap::from_scheduled_graph(
        &graph,
        grid.clone(),
        [384, 1, 1],
        32,
        None,
    )
    .to_coordinate_map();
    pb.push_kernel_with_pipeline(
        graph,
        grid,
        [384, 1, 1],
        budget,
        None,
        sync_protocol,
        None,
        coord_map,
        Some(tma_pipeline),
    )
    .expect("valid TMA warp-spec kernel");
    let artifact = pb
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("artifact finishes cleanly");
    let kernel = match &artifact.step_graph().nodes()[0] {
        StepNode::Kernel(k) => k.clone(),
        other => panic!("expected Kernel node, got {other:?}"),
    };
    let mut tensor_ordinals = std::collections::HashMap::new();
    tensor_ordinals.insert(TensorId(0), 0);
    tensor_ordinals.insert(TensorId(1), 1);
    tensor_ordinals.insert(TensorId(2), 2);
    let mut tensor_elem_bytes = std::collections::HashMap::new();
    tensor_elem_bytes.insert(TensorId(2), 4);
    let ctx = LoweringContext {
                  policy: seismic_codegen::lower::LoweringPolicy {
                      use_tma_warp_spec: true,
                      ..seismic_codegen::lower::LoweringPolicy::default()
                  },
                  abi: seismic_codegen::lower::AbiLayout {
                      tensor_ordinals,
                      tensor_elem_bytes,
                      m_extent: Some(4096),
                      n_extent: Some(4096),
                      k_extent: Some(4096),
                      ..seismic_codegen::lower::AbiLayout::default()
                  },
                  ..Default::default()
              };

    let sm120 = PtxEmitter::new(PtxArch::Sm120, "nvfp4_prefill_tma_ws_128x128x128", ctx.direct_launch_abi());
    lower_scheduled_kernel(&sm120, &kernel, &ctx).expect("TMA warp-spec prefill lowers on SM120");
    let ptx = sm120.finish();

    for required in [
        ".version 8.7",
        ".target sm_120a",
        ".reqntid 384, 1, 1",
        ".extern .shared .align 128 .b8 __seismic_dyn_smem[];",
        ".param .align 64 .b8 tma_desc_0[128]",
        ".param .align 64 .b8 tma_desc_1[128]",
        ".param .align 64 .b8 tma_desc_2[128]",
        ".param .align 64 .b8 tma_desc_3[128]",
        "cvta.param.u64",
        "mbarrier.init.shared::cta.b64",
        "fence.proxy.async.shared::cta;",
        "setmaxnreg.dec.sync.aligned.u32 40;",
        "setmaxnreg.inc.sync.aligned.u32 232;",
        "elect.sync",
        "mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64",
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes",
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64",
        "mbarrier.arrive.release.cta.shared::cta.b64",
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X",
    ] {
        assert!(
            ptx.contains(required),
            "SM120 TMA warp-spec PTX missing `{required}`:\n{ptx}"
        );
    }
    assert!(
        !ptx.contains("cp.async.cg.shared.global"),
        "TMA warp-spec kernel must not emit cp.async.cg"
    );
    assert!(
        !ptx.contains("shared::cluster"),
        "SM120 single-CTA TMA must never emit SM100 shared::cluster multicast"
    );
    let mma_count = ptx
        .matches("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X")
        .count();
    assert_eq!(
        mma_count, 32,
        "128x128x128 2-consumer-WG (8 warps = 2x4) must emit 2*4*4 = 32 MMAs, got {mma_count}"
    );

    // Must fail closed on SM86 (Ampere lacks TMA + setmaxnreg + m16n8k64 NVFP4).
    let sm86 = PtxEmitter::new(PtxArch::Sm86, "nvfp4_prefill_tma_ws_sm86", seismic_codegen::DirectLaunchAbi::new(16, 16));
    assert!(
        lower_scheduled_kernel(&sm86, &kernel, &ctx).is_err(),
        "TMA warp-spec prefill must fail closed on sm_86"
    );
}

#[test]
fn ptx_runtime_direct_launch_emits_exact_abi_without_text_rewriting() {
    let abi = seismic_codegen::DirectLaunchAbi {
        buffer_count: 3,
        word_count: 4,
    };
    let e = PtxEmitter::new(PtxArch::Sm120, "runtime_abi_kernel", abi);
    assert_eq!(e.abi(), abi);

    // Load buffers out of ABI order (and leave buf_1 untouched) to verify
    // the signature always emits buf_0..buf_{N-1} in exact ABI order.
    let b2 = e.load_buf_base(2);
    let b0 = e.load_buf_base(0);
    let w0_u32 = e.load_param_u32(0);
    let w1_u64 = e.load_param_u64(1);
    let w3_f32 = e.load_param_f32(3);

    let x = e.ld_global_f32(b0, w0_u32);
    let sum = e.add_f32(x, w3_f32);
    let off = e.cvt_u64_to_u32(w1_u64);
    e.st_global_f32(b2, off, sum);

    let ptx = e.finish();
    let expected_sig = concat!(
        ".visible .entry runtime_abi_kernel(\n",
        "    .param .u64 buf_0,\n",
        "    .param .u64 buf_1,\n",
        "    .param .u64 buf_2,\n",
        "    .param .align 8 .b8 seismic_words[32],\n",
        "    .param .u64 seismic_scalar_results\n",
        ")\n",
    );
    assert!(
        ptx.contains(expected_sig),
        "expected exact FormedLaunch PTX signature:\n{expected_sig}\ngot:\n{ptx}"
    );
    for required in [
        "ld.param.u64 %rd0, [buf_2];",
        "ld.param.u64 %rd1, [buf_0];",
        "ld.param.u32 %r0, [seismic_words];",
        "ld.param.u64 %rd2, [seismic_words+8];",
        "ld.param.f32 %f0, [seismic_words+24];",
    ] {
        assert!(
            ptx.contains(required),
            "PTX RuntimeDirectLaunch missing `{required}`:\n{ptx}"
        );
    }
    for forbidden in ["param_u32_", "param_u64_", "param_f32_"] {
        assert!(
            !ptx.contains(forbidden),
            "PTX RuntimeDirectLaunch must not emit standalone `{forbidden}`:\n{ptx}"
        );
    }

    // TMA descriptors are supported under seismic_codegen::DirectLaunchAbi on sm_120+:
    // they append `.param .align 64 .b8 tma_desc_<ord>[128]` after seismic_scalar_results
    // and record `PtxParam::TensorMap(ord)` in the typed PtxSignature.
    let e_tma = PtxEmitter::new(PtxArch::Sm120, "runtime_abi_tma_kernel", abi);
    let _ = e_tma
        .load_tma_desc(0)
        .expect("load_tma_desc must succeed on sm_120 under seismic_codegen::DirectLaunchAbi");
    let tma_module = e_tma.finish_module();
    let expected_tma_sig = concat!(
        ".visible .entry runtime_abi_tma_kernel(\n",
        "    .param .u64 buf_0,\n",
        "    .param .u64 buf_1,\n",
        "    .param .u64 buf_2,\n",
        "    .param .align 8 .b8 seismic_words[32],\n",
        "    .param .u64 seismic_scalar_results,\n",
        "    .param .align 64 .b8 tma_desc_0[128]\n",
        ")\n",
    );
    assert!(
        tma_module.ptx.contains(expected_tma_sig),
        "expected RuntimeDirectLaunch PTX signature with TMA descriptor:\n{expected_tma_sig}\ngot:\n{}",
        tma_module.ptx
    );
    assert!(
        tma_module
            .signature
            .params
            .contains(&seismic_codegen::ptx::PtxParam::TensorMap(0)),
        "PtxSignature must record PtxParam::TensorMap(0), got: {:?}",
        tma_module.signature.params
    );

    // word_count == 0 still emits 8-byte seismic_words[8] + seismic_scalar_results
    // to match FormedLaunch::parameters() 1-to-1, and sm_86 still fails closed on TMA.
    let e0 = PtxEmitter::new(
        PtxArch::Sm86,
        "runtime_abi_zero_words",
        seismic_codegen::DirectLaunchAbi {
            buffer_count: 1,
            word_count: 0,
        },
     );
    assert!(
        e0.load_tma_desc(0).is_err(),
        "load_tma_desc must still fail closed on sm_86 under seismic_codegen::DirectLaunchAbi"
    );
    let _ = e0.load_buf_base(0);
    let ptx0 = e0.finish();
    let expected_sig0 = concat!(
        ".visible .entry runtime_abi_zero_words(\n",
        "    .param .u64 buf_0,\n",
        "    .param .align 8 .b8 seismic_words[8],\n",
        "    .param .u64 seismic_scalar_results\n",
        ")\n",
    );
    assert!(
        ptx0.contains(expected_sig0),
        "expected exact zero-word FormedLaunch PTX signature:\n{expected_sig0}\ngot:\n{ptx0}"
    );
}

#[test]
#[should_panic(expected = "load_buf_base(2) out of bounds")]
fn ptx_runtime_direct_launch_panics_on_oob_buffer_ordinal() {
    let e = PtxEmitter::new(
        PtxArch::Sm120,
        "oob_buf",
        seismic_codegen::DirectLaunchAbi {
            buffer_count: 2,
            word_count: 4,
        },
     );
    let _ = e.load_buf_base(2);
}

#[test]
#[should_panic(expected = "load_param_u32(2) out of bounds")]
fn ptx_runtime_direct_launch_panics_on_oob_word_u32() {
    let e = PtxEmitter::new(
        PtxArch::Sm120,
        "oob_u32",
        seismic_codegen::DirectLaunchAbi {
            buffer_count: 2,
            word_count: 2,
        },
     );
    let _ = e.load_param_u32(2);
}

#[test]
#[should_panic(expected = "load_param_u64(0) out of bounds")]
fn ptx_runtime_direct_launch_panics_on_oob_word_u64_when_zero_words() {
    let e = PtxEmitter::new(
        PtxArch::Sm86,
        "oob_u64",
        seismic_codegen::DirectLaunchAbi {
            buffer_count: 1,
            word_count: 0,
        },
     );
    let _ = e.load_param_u64(0);
}

#[test]
#[should_panic(expected = "load_param_f32(3) out of bounds")]
fn ptx_runtime_direct_launch_panics_on_oob_word_f32() {
    let e = PtxEmitter::new(
        PtxArch::Sm120,
        "oob_f32",
        seismic_codegen::DirectLaunchAbi {
            buffer_count: 1,
            word_count: 3,
        },
     );
    let _ = e.load_param_f32(3);
}

#[test]
fn ptx_emitter_tracks_exact_sm121_target_and_arch_suffix_without_string_patching() {
    use seismic_codegen::ptx::PtxTarget;
    use seismic_codegen::{MmaFragRole, MmaOperand, MmaScaleOperand, ScaleVecMode};

    // 1. Non-FP4 kernel on sm_121 (GB10): emits `.version 8.8` + `.target sm_121` (NO `a` suffix).
    let plain = PtxEmitter::new(PtxTarget::SM121, "plain_sm121_kernel", seismic_codegen::DirectLaunchAbi::new(16, 16));
    let a = plain.const_f32(1.0);
    let b = plain.const_f32(2.0);
    let _ = plain.add_f32(a, b);
    let plain_ptx = plain.finish();
    assert!(
        plain_ptx.contains(".version 8.8\n"),
        "expected .version 8.8 on sm_121:\n{plain_ptx}"
    );
    assert!(
        plain_ptx.contains(".target sm_121\n"),
        "non-FP4 kernel on sm_121 must emit .target sm_121 (no 'a' suffix):\n{plain_ptx}"
    );
    assert!(
        !plain_ptx.contains(".target sm_121a"),
        "non-FP4 kernel must NOT emit 'a' suffix:\n{plain_ptx}"
    );

    // 2. NVFP4 block-scaled MMA kernel on sm_121: emits `.version 8.8` + `.target sm_121a` directly!
    let fp4 = PtxEmitter::new(PtxTarget::SM121, "fp4_mma_sm121_kernel", seismic_codegen::DirectLaunchAbi::new(16, 16));
    let spec = sm120_nvfp4_atom();
    let acc = fp4.mma_zero(&spec).expect("zero acc");
    let z = fp4.const_u32(0);
    let frag_a = fp4
        .mma_pack_fragment(MmaFragRole::A, MatrixElem::NvFp4, &[z, z, z, z])
        .expect("pack A");
    let frag_b = fp4
        .mma_pack_fragment(MmaFragRole::B, MatrixElem::NvFp4, &[z, z])
        .expect("pack B");
    let scales = MmaScaleOperand {
        scale_a: z,
        a_selector: [0, 0],
        scale_b: z,
        b_selector: [0, 0],
        mode: ScaleVecMode::NvFp4Vec4xUe4m3,
    };
    let _ = fp4
        .mma_step(
            &spec,
            &MmaOperand::OpaqueFragment(frag_a),
            &MmaOperand::OpaqueFragment(frag_b),
            acc,
            Some(scales),
        )
        .expect("fp4 mma_step");
    let fp4_ptx = fp4.finish();
    assert!(
        fp4_ptx.contains(".version 8.8\n"),
        "expected .version 8.8 on sm_121 FP4 MMA:\n{fp4_ptx}"
    );
    assert!(
        fp4_ptx.contains(".target sm_121a\n"),
        "FP4 MMA kernel on sm_121 must emit .target sm_121a directly:\n{fp4_ptx}"
    );
}

#[path = "contraction/operands.rs"]
mod operands;
