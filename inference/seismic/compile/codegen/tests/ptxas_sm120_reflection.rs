//! Live NVIDIA `ptxas -v -arch=sm_120a` reflection check for `seismic-codegen`.
//!
//! Compiles our emitted SM120 NVFP4 decode GEMV, SM120 NVFP4 prefill MMA, and
//! 4-bit SWAR F16x2 PTX kernels through real `ptxas`, asserting:
//! - Valid PTX syntax & ISA legality on `sm_120a`
//! - `0 bytes spill stores` and `0 bytes spill loads`
//! - Prints exact register and SMEM counts for `FloorLedger` reflection.

use std::process::Command;

use seismic_codegen::lower::{lower_scheduled_kernel, LoweringContext};
use seismic_codegen::ptx::{PtxArch, PtxEmitter};
use seismic_loop_ir::{
    AdmitContract, Block, ControlScopeId, LoopProgram, RegionValue, StmtId, SymExpr, TensorId,
    WorkDomainId, WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
};
use seismic_operand::{
    DecodePlacement, ExecutableOperandRecipe, GroupFold, MmaElem, MmaSpec, NarrowCode,
    OperandFormat, OperandView, PackedFloat,
};
use seismic_schedule::{
    DispatchGrid, ExecutionMapping, PlanBuilder, PlanOptimality, ResourceBudget, ScheduledGraph,
    ScheduledKernel, ScheduledNode, ScheduledNodeKind, StepNode, TargetContext,
};

fn build_single_kernel(
    graph: ScheduledGraph,
    block: [u32; 3],
    budget: ResourceBudget,
    mmas: Vec<MmaSpec>,
) -> ScheduledKernel {
    let empty_block = Block {
        scope: ControlScopeId(0),
        domain: WorkDomainId(0),
        params: vec![],
        stmts: vec![],
        yields: vec![],
        local_scratches: Vec::new(),
    };
    let prog = LoopProgram {
        source_hash: 0x5090_120a,
        params: vec![],
        tensors: vec![],
        body: empty_block,
        result: RegionValue::Tensor(TensorId(0)),
        use_edges: vec![],
        admit: AdmitContract::Standard,
        work_domains: vec![WorkDomainRecord {
            id: WorkDomainId(0),
            kind: WorkDomainKind::Contraction,
            has_observable_side_effect: false,
            status: WorkDomainStatus::Unassigned,
        }],
    };
    let target = TargetContext {
        name: "sm_120".to_string(),
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 16,
        max_smem_bytes_per_cta: 96 * 1024,
        max_smem_bytes_per_sm: 128 * 1024,
        max_regs_per_thread: 255,
        max_regs_per_sm: 65536,
        reg_alloc_granularity: 8,
        supported_subgroup_sizes: [32, 32],
        supported_mmas: mmas,
        supports_in_dispatch_host_poll: true,
        supports_shared_u16: true,
        max_grid_dim: None,
    };
    let mut builder = PlanBuilder::new(&prog, target);
    builder
        .push_kernel(
            graph,
            DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
            block,
            budget,
        )
        .expect("valid kernel");
    let artifact = builder
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("valid artifact");
    match &artifact.step_graph().nodes()[0] {
        StepNode::Kernel(k) => k.clone(),
        _ => panic!("expected kernel node"),
    }
}

fn verify_with_ptxas(kernel_name: &str, ptx: &str, arch: &str) {
    let ptxas_ok = Command::new("ptxas").arg("--version").output().is_ok();
    if !ptxas_ok {
        eprintln!("[skip] ptxas not found on host; emitted {} bytes for {kernel_name}", ptx.len());
        return;
    }
    let tmp_dir = std::env::temp_dir();
    let ptx_path = tmp_dir.join(format!("seismic_{kernel_name}.ptx"));
    let cubin_path = tmp_dir.join(format!("seismic_{kernel_name}.cubin"));
    std::fs::write(&ptx_path, ptx).expect("write temp ptx");

    let out = Command::new("ptxas")
        .args(["-v", "-O3", &format!("-arch={arch}"), "-o"])
        .arg(&cubin_path)
        .arg(&ptx_path)
        .output()
        .expect("run ptxas");

    let stderr = String::from_utf8_lossy(&out.stderr);
    let stdout = String::from_utf8_lossy(&out.stdout);
    eprintln!("=== ptxas ({arch}) {kernel_name} ===\n{stderr}{stdout}");

    assert!(
        out.status.success(),
        "ptxas failed on {kernel_name} ({arch}):\n{stderr}\n--- PTX ---\n{ptx}"
    );
    // Zero register spills allowed by construction!
    assert!(
        !stderr.contains("spill stores") || stderr.contains("0 bytes spill stores"),
        "non-zero register spill stores in {kernel_name}:\n{stderr}"
    );
    assert!(
        !stderr.contains("spill loads") || stderr.contains("0 bytes spill loads"),
        "non-zero register spill loads in {kernel_name}:\n{stderr}"
    );
}

#[test]
fn ptxas_sm120a_compiles_nvfp4_decode_prefill_and_swar_with_zero_spills() {
    let mapping = ExecutionMapping::GpuSimt {
        cta_axes: [0, 1, 2],
        warp_axis: 0,
        lane_axis: 1,
    };

    // 1. SM120 NVFP4 M<=8 decode GEMV (register-only streaming v4 + cvt.e2m1x2 + hfma2)
    let nvfp4_fmt = OperandFormat::from_registry_name("gguf_nvfp4").expect("gguf_nvfp4");
    let decode_recipe = ExecutableOperandRecipe::try_new(
        nvfp4_fmt.clone(),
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
    .expect("decode recipe");

    let decode_kernel = build_single_kernel(
        ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::Contract {
                    stmts: vec![StmtId(0)],
                    recipes: vec![(TensorId(0), decode_recipe)],
                    tile_m: 1,
                    tile_n: 64,
                    tile_k: 64,
                    stages: 1,
                    use_cp_async: false,
                    streaming_loads: true,
                    smem_swizzle: None,
                },
                mapping,
                outputs: vec![],
            }],
        },
        [128, 1, 1],
        ResourceBudget {
            regs_per_thread: 64,
            smem_bytes: 0,
            min_ctas_per_sm: 2,
            required_subgroup_size: Some(32),
        },
        vec![],
    );
    let mut ctx = LoweringContext {
                      abi: seismic_codegen::lower::AbiLayout {
                          m_extent: Some(16),
                          n_extent: Some(64),
                          k_extent: Some(64),
                          ..seismic_codegen::lower::AbiLayout::default()
                      },
                      ..Default::default()
                  };
    ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
    ctx.abi.tensor_ordinals.insert(TensorId(1), 1);
    ctx.abi.tensor_ordinals.insert(TensorId(2), 2);
    let emitter_dec = PtxEmitter::new(PtxArch::Sm120, "nvfp4_decode_gemv", ctx.direct_launch_abi());
    lower_scheduled_kernel(&emitter_dec, &decode_kernel, &ctx)
        .expect("lower decode");
    verify_with_ptxas("nvfp4_decode_gemv", &emitter_dec.finish(), "sm_120a");

    // 2. SM120 NVFP4 M>8 prefill MMA (cp.async + mma.sync.m16n8k64.block_scale)
    let mma_spec = MmaSpec {
        m: 16,
        n: 8,
        k: 64,
        a: MmaElem::NvFp4,
        b: MmaElem::NvFp4,
        acc: MmaElem::F32,
        block_scaled: true,
    };
    let prefill_recipe = ExecutableOperandRecipe::try_new(
        nvfp4_fmt,
        OperandView::DirectNative(MmaElem::NvFp4),
        None,
        DecodePlacement::SharedTile,
        Some(mma_spec),
        None,
        vec![],
        false,
    )
    .expect("prefill recipe");
    let prefill_kernel = build_single_kernel(
        ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::Contract {
                    stmts: vec![StmtId(0)],
                    recipes: vec![(TensorId(0), prefill_recipe)],
                    tile_m: 16,
                    tile_n: 8,
                    tile_k: 64,
                    stages: 2,
                    use_cp_async: true,
                    streaming_loads: false,
                    smem_swizzle: None,
                },
                mapping,
                outputs: vec![],
            }],
        },
        [128, 1, 1],
        ResourceBudget {
            regs_per_thread: 96,
            smem_bytes: 32 * 1024,
            min_ctas_per_sm: 2,
            required_subgroup_size: Some(32),
        },
        vec![mma_spec],
    );
    let emitter_pre = PtxEmitter::new(PtxArch::Sm120, "nvfp4_prefill_mma", ctx.direct_launch_abi());
    lower_scheduled_kernel(&emitter_pre, &prefill_kernel, &ctx)
        .expect("lower prefill");
    verify_with_ptxas("nvfp4_prefill_mma", &emitter_pre.finish(), "sm_120a");

    // 3. 4-bit SWAR F16x2 (lop3.b32 + 0x64006400 + hfma2)
    let q4k_fmt = OperandFormat::from_registry_name("q4k").expect("q4k");
    let swar_recipe = ExecutableOperandRecipe::try_new(
        q4k_fmt,
        OperandView::SwarPacked {
            bits: 4,
            magic_bias: 0x6400_6400,
            target: PackedFloat::F16x2,
            needs_prmt: false,
        },
        Some(GroupFold {
            group_elems: 32,
            has_min_bias: true,
            has_external_tensor_scale: false,
        }),
        DecodePlacement::InRegister,
        None,
        None,
        vec![],
        false,
    )
    .expect("swar recipe");
    let swar_kernel = build_single_kernel(
        ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::Contract {
                    stmts: vec![StmtId(0)],
                    recipes: vec![(TensorId(0), swar_recipe)],
                    tile_m: 1,
                    tile_n: 64,
                    tile_k: 64,
                    stages: 1,
                    use_cp_async: false,
                    streaming_loads: true,
                    smem_swizzle: None,
                },
                mapping,
                outputs: vec![],
            }],
        },
        [128, 1, 1],
        ResourceBudget {
            regs_per_thread: 64,
            smem_bytes: 0,
            min_ctas_per_sm: 2,
            required_subgroup_size: Some(32),
        },
        vec![],
    );
    let emitter_swar = PtxEmitter::new(PtxArch::Sm120, "q4k_swar_f16x2", seismic_codegen::DirectLaunchAbi::new(16, 16));
    lower_scheduled_kernel(&emitter_swar, &swar_kernel, &ctx)
        .expect("lower swar");
    verify_with_ptxas("q4k_swar_f16x2", &emitter_swar.finish(), "sm_120a");
}
