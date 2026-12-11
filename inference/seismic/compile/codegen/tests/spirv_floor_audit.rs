//! Static ISA floor audit & `spirv-val` verification for `seismic-codegen::spirv`.
//!
//! Lowers real [`ScheduledKernel`]s through `lower_scheduled_kernel(&SpirvEmitter::new(...))`
//! and validates:
//! 1. Binary SPIR-V 1.6 magic, version, bound, and instruction framing.
//! 2. Exact Vulkan 1.3 floor ISA contracts (`SPV_KHR_physical_storage_buffer`,
//!    `SPV_KHR_maximal_reconvergence`, `Wave32` subgroup size metadata, `uvec4`
//!    128-bit loads, `f16vec2` FMA + `(a & b) | c` SWAR `0x64006400`,
//!    `SPV_KHR_cooperative_matrix`, `Int64Atomics` `Device`-scope acquire/release,
//!    signed `OpAtomicSMax`/`OpAtomicSMin`, `OpGroupNonUniformShuffleXor`/
//!    `OpGroupNonUniformShuffle`, and `OpSDot`).
//! 3. Fail-closed `Err` on `MemScope::System`, disabled CoopMat, SM120-only
//!    `NvFp4` / `cvt_e2m1x2_f16x2`, and `cp.async`.
//! 4. Zero validation errors from `spirv-val --target-env vulkan1.3` when installed.

use std::io::Write;
use std::process::{Command, Stdio};

use seismic_codegen::lower::{lower_scheduled_kernel, LoweringContext};
use seismic_codegen::spirv::{
    SpirvEmitter, SpirvModule, SpirvTarget, SPIRV_MAGIC, SPIRV_VERSION_1_6,
};
use seismic_codegen::{AtomicRmw, MemScope, MmaFragRole, MmaOperand, SimtBuilder};
use seismic_lang::intrinsics::AtomicOp;
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::types::DType;
use seismic_loop_ir::{
    AdmitContract, Block, ControlScopeId, LoopProgram, MemoryOrdering, PureBinaryOp, PureExpr,
    PureMathOp, RegionParam, RegionValue, Stmt, StmtId, SymExpr, SyncScope, TensorId, ValId,
    WorkDomainId, WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
};
use seismic_operand::{
    DecodePlacement, ExecutableOperandRecipe, LinearLayoutF2, MmaElem, MmaSpec, NarrowCode,
    OperandFormat, OperandView, PackedFloat,
};
use seismic_schedule::{
    DispatchGrid, ExecutionMapping, PartialMergeSpec, PlanBuilder, PlanOptimality, ResourceBudget,
    ResultEdge, ScheduledGraph, ScheduledKernel, ScheduledNode, ScheduledNodeKind, StepNode,
    TargetContext, ValueResidency,
};

// ---------------------------------------------------------------------------
// Binary SPIR-V Decoder & `spirv-val` Runner
// ---------------------------------------------------------------------------

struct DecodedInst<'a> {
    opcode: u16,
    operands: &'a [u32],
}

fn decode_spirv(words: &[u32]) -> Vec<DecodedInst<'_>> {
    assert!(words.len() >= 5, "SPIR-V binary shorter than 5-word header");
    assert_eq!(words[0], SPIRV_MAGIC, "invalid SPIR-V magic");
    assert_eq!(words[1], SPIRV_VERSION_1_6, "expected SPIR-V 1.6");
    let bound = words[3];
    assert!(bound > 1, "invalid SPIR-V ID bound {bound}");
    assert_eq!(words[4], 0, "SPIR-V schema must be 0");

    let mut insts = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let header = words[i];
        let wc = (header >> 16) as usize;
        let opcode = (header & 0xFFFF) as u16;
        assert!(wc >= 1, "zero-length instruction at word {i}");
        assert!(
            i + wc <= words.len(),
            "truncated instruction at word {i} (wc={wc}, len={})",
            words.len()
        );
        insts.push(DecodedInst {
            opcode,
            operands: &words[i + 1..i + wc],
        });
        i += wc;
    }
    assert_eq!(i, words.len());
    insts
}

fn decode_spirv_string(words: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        for b in w.to_le_bytes() {
            if b == 0 {
                return String::from_utf8(bytes).expect("valid UTF-8 SPIR-V string");
            }
            bytes.push(b);
        }
    }
    String::from_utf8(bytes).expect("valid UTF-8 SPIR-V string")
}

fn has_opcode(insts: &[DecodedInst<'_>], opcode: u16) -> bool {
    insts.iter().any(|inst| inst.opcode == opcode)
}

fn has_capability(insts: &[DecodedInst<'_>], cap: u32) -> bool {
    insts
        .iter()
        .any(|inst| inst.opcode == 17 && inst.operands.first().copied() == Some(cap))
}

fn has_extension(insts: &[DecodedInst<'_>], name: &str) -> bool {
    insts
        .iter()
        .any(|inst| inst.opcode == 10 && decode_spirv_string(inst.operands) == name)
}

fn has_execution_mode(insts: &[DecodedInst<'_>], mode: u32) -> bool {
    insts
        .iter()
        .any(|inst| inst.opcode == 16 && inst.operands.get(1).copied() == Some(mode))
}

fn has_u32_const(insts: &[DecodedInst<'_>], val: u32) -> bool {
    insts
        .iter()
        .any(|inst| inst.opcode == 43 && inst.operands.len() == 3 && inst.operands[2] == val)
}

fn validate_with_spirv_val(module: &SpirvModule) {
    let bytes = module.to_bytes();
    let child = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn();

    let mut child = match child {
        Ok(c) => c,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return,
        Err(e) => panic!("failed to spawn spirv-val: {e}"),
    };

    child
        .stdin
        .as_mut()
        .expect("stdin")
        .write_all(&bytes)
        .expect("write SPIR-V bytes to spirv-val");
    let output = child.wait_with_output().expect("wait spirv-val");
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let dis = disassemble_spirv(&bytes);
        panic!(
            "spirv-val --target-env vulkan1.3 failed for `{}`:\n{stderr}\n--- disassembly ---\n{dis}",
            module.entry_point
        );
    }
}

fn disassemble_spirv(bytes: &[u8]) -> String {
    let Ok(mut child) = Command::new("spirv-dis")
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    else {
        return "<spirv-dis unavailable>".to_string();
    };
    let _ = child.stdin.as_mut().unwrap().write_all(bytes);
    let out = child.wait_with_output().unwrap();
    String::from_utf8_lossy(&out.stdout).into_owned()
}

// ---------------------------------------------------------------------------
// ScheduledKernel Test Builders
// ---------------------------------------------------------------------------

fn vulkan_target_context(mmas: Vec<MmaSpec>) -> TargetContext {
    TargetContext {
        name: "vulkan_rdna3_wave32".to_string(),
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 16,
        max_smem_bytes_per_cta: 64 * 1024,
        max_smem_bytes_per_sm: 64 * 1024,
        max_regs_per_thread: 256,
        max_regs_per_sm: 65536,
        reg_alloc_granularity: 8,
        supported_subgroup_sizes: [32, 32],
        supported_mmas: mmas,
        supports_in_dispatch_host_poll: false,
        supports_shared_u16: true,
        max_grid_dim: None,
    }
}

fn gpu_mapping() -> ExecutionMapping {
    ExecutionMapping::GpuSimt {
        cta_axes: [0, 1, 2],
        warp_axis: 0,
        lane_axis: 1,
    }
}

fn build_scheduled_kernel(
    admit: AdmitContract,
    domains: Vec<WorkDomainKind>,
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
        source_hash: 0x51C0_CAFE,
        params: vec![],
        tensors: vec![],
        body: empty_block,
        result: RegionValue::Tensor(TensorId(0)),
        use_edges: vec![],
        admit,
        work_domains,
    };
    let target = vulkan_target_context(mmas);
    let mut pb = PlanBuilder::new(&prog, target.clone());
    let has_mma = graph.nodes.iter().any(|n| {
        matches!(
            &n.kind,
            ScheduledNodeKind::Contract { recipes, .. }
                if recipes.iter().any(|(_, r)| r.mma().is_some())
        )
    });
    if has_mma {
        let caps = seismic_operand::TargetCapabilities {
            backend: seismic_operand::BackendTarget::Vulkan {
                subgroup_size: 32,
                has_coop_mat: true,
                has_int8_coop_mat: true,
                has_int_dot: true,
                has_bf16: true,
            },
            batch_m: 16,
        };
        let tp = seismic_schedule::derive_tile_pipeline_spec(&graph, block, &target, caps, None)
            .expect("derive Vulkan TilePipelineSpec for MMA test kernel");
        let mut eff_budget = budget;
        eff_budget.smem_bytes = eff_budget.smem_bytes.max(tp.smem_layout.total_bytes);
        let sync_protocol = seismic_schedule::build_kernel_sync_protocol(
            &graph,
            block,
            eff_budget,
            &target,
            Some(&tp),
            None,
        );
        let sg = eff_budget
            .required_subgroup_size
            .unwrap_or(target.supported_subgroup_sizes[0]);
        let grid = DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]);
        let coord_map = seismic_schedule::LogicalParticipantMap::from_scheduled_graph(
            &graph,
            grid.clone(),
            block,
            sg,
            None,
        )
        .to_coordinate_map();
        pb.push_kernel_with_pipeline(
            graph,
            grid,
            block,
            eff_budget,
            None,
            sync_protocol,
            None,
            coord_map,
            Some(tp),
        )
        .expect("valid scheduled MMA kernel");
    } else {
        pb.push_kernel(
            graph,
            DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
            block,
            budget,
        )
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

// ---------------------------------------------------------------------------
// Floor ISA Audit Tests
// ---------------------------------------------------------------------------

#[test]
fn spirv_4bit_swar_f16vec2_decode_hits_floor_isa_and_validates() {
    let f32_fmt = OperandFormat::from_registry_name("f32").expect("f32");
    let recipe = ExecutableOperandRecipe::try_new(
        f32_fmt,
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

    let graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                stmts: vec![StmtId(0)],
                recipes: vec![(TensorId(0), recipe)],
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
        AdmitContract::Standard,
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

    let emitter = SpirvEmitter::new(SpirvTarget::vulkan_1_3(), "swar_4bit_f16vec2_decode", ctx.direct_launch_abi());
    lower_scheduled_kernel(&emitter, &kernel, &ctx)
        .expect("4-bit SWAR f16vec2 decode lowers cleanly");
    let module = emitter.finish();

    assert_eq!(module.local_size, [128, 1, 1]);
    assert_eq!(module.required_subgroup_size, Some(32));
    assert_eq!(module.push_constant_bytes, 16, "fixed 16B DirectLaunchAbi push constants");
    assert_eq!(
        module.smem_bytes, 16,
        "block=128 (4 subgroups) decode must allocate 16B cross-subgroup reduction SMEM"
    );

    // Single-subgroup decode (`block = [32, 1, 1]`) MUST allocate zero SMEM.
    let w32_kernel = build_scheduled_kernel(
        AdmitContract::Standard,
        vec![WorkDomainKind::Contraction],
        graph,
        [32, 1, 1],
        budget,
        vec![],
    );
    let w32_emitter = SpirvEmitter::new(SpirvTarget::vulkan_1_3(), "swar_4bit_f16vec2_decode_w32", ctx.direct_launch_abi());
    lower_scheduled_kernel(&w32_emitter, &w32_kernel, &ctx)
        .expect("single-subgroup 4-bit SWAR decode lowers cleanly");
    assert_eq!(
        w32_emitter.finish().smem_bytes,
        0,
        "single-subgroup M<=8 decode must allocate zero SMEM"
    );

    let insts = decode_spirv(&module.words);
    assert!(has_extension(&insts, "SPV_KHR_physical_storage_buffer"));
    assert!(has_extension(&insts, "SPV_KHR_maximal_reconvergence"));
    assert!(has_capability(&insts, 5347), "PhysicalStorageBufferAddresses");
    assert!(has_capability(&insts, 9), "Float16");
    assert!(has_execution_mode(&insts, 6023), "MaximallyReconvergesKHR");
    assert!(has_execution_mode(&insts, 17), "LocalSize");

    // 128-bit uvec4 load (OpTypeVector %u32 4 + OpLoad Aligned 16)
    assert!(
        insts
            .iter()
            .any(|i| i.opcode == 23 && i.operands.get(2).copied() == Some(4)),
        "missing uvec4 type for 128-bit coalesced load"
    );
    assert!(
        insts
            .iter()
            .any(|i| i.opcode == 61 && i.operands.get(3) == Some(&(0x20 | 0x2)) && i.operands.get(4) == Some(&16)),
        "missing 16-byte aligned NonPrivatePointer uvec4 BDA OpLoad"
    );

    // f16vec2 (OpTypeVector %f16 2), 0x64006400 magic bias, (a & b) | c, and GLSL Fma (50)
    assert!(
        insts
            .iter()
            .any(|i| i.opcode == 23 && i.operands.get(2).copied() == Some(2)),
        "missing f16vec2 type"
    );
    assert!(has_u32_const(&insts, 0x6400_6400), "missing 0x64006400 SWAR magic bias");
    assert!(has_opcode(&insts, 199), "missing OpBitwiseAnd for SWAR (a & b) | c");
    assert!(has_opcode(&insts, 197), "missing OpBitwiseOr for SWAR (a & b) | c");
    assert!(
        insts
            .iter()
            .any(|i| i.opcode == 12 && i.operands.get(3).copied() == Some(50)),
        "missing GLSL.std.450 Fma on f16vec2"
    );

    // Zero SSBO StorageBuffer descriptors (storage class 12)
    assert!(
        !insts
            .iter()
            .any(|i| i.opcode == 59 && i.operands.get(2).copied() == Some(12)),
        "BDA kernel must not declare StorageBuffer SSBO variables"
    );

    validate_with_spirv_val(&module);
}

#[test]
fn spirv_coopmat_16x16x16_prefill_validates_and_fails_closed_when_disabled_or_nvfp4() {
    let coop_mma = MmaSpec {
        m: 16,
        n: 16,
        k: 16,
        a: MmaElem::F16,
        b: MmaElem::F16,
        acc: MmaElem::F32,
        block_scaled: false,
    };
    let f16_fmt = OperandFormat::from_registry_name("f16").expect("f16");
    let recipe = ExecutableOperandRecipe::try_new(
        f16_fmt,
        OperandView::DirectNative(MmaElem::F16),
        None,
        DecodePlacement::SharedTile,
        Some(coop_mma),
        None,
        vec![],
        false,
    )
    .expect("valid F16 CoopMat recipe");

    let graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                stmts: vec![StmtId(0)],
                recipes: vec![(TensorId(0), recipe.clone()), (TensorId(1), recipe)],
                tile_m: 16,
                tile_n: 16,
                tile_k: 16,
                stages: 2,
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
        regs_per_thread: 64,
        smem_bytes: 16 * 1024,
        min_ctas_per_sm: 2,
        required_subgroup_size: Some(32),
    };
    let kernel = build_scheduled_kernel(
        AdmitContract::Standard,
        vec![WorkDomainKind::Contraction],
        graph,
        [128, 1, 1],
        budget,
        vec![coop_mma],
    );

    let mut ctx = LoweringContext {
                      abi: seismic_codegen::lower::AbiLayout {
                          m_extent: Some(13),
                          // Odd M tail exercises masked epilogue
        n_extent: Some(11),
                          // Odd N tail exercises masked epilogue
        k_extent: Some(64),
                          tensor_ordinals: synthetic_tensor_ordinals(3),
                          ..seismic_codegen::lower::AbiLayout::default()
                      },
                      ..Default::default()
                  };
    ctx.abi.tensor_elem_bytes.insert(TensorId(2), 4);

    // 1. Target with CoopMat enabled lowers cleanly and passes spirv-val.
    let emitter = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3_coop_mat(),
        "coopmat_16x16x16_prefill",
     ctx.direct_launch_abi(), );
    lower_scheduled_kernel(&emitter, &kernel, &ctx).expect("CoopMat 16x16x16 prefill lowers");
    let module = emitter.finish();

    let insts = decode_spirv(&module.words);
    assert!(has_extension(&insts, "SPV_KHR_cooperative_matrix"));
    assert!(has_capability(&insts, 6022), "CooperativeMatrixKHR");
    assert!(has_opcode(&insts, 4456), "OpTypeCooperativeMatrixKHR");
    assert!(has_opcode(&insts, 4457), "OpCooperativeMatrixLoadKHR");
    assert!(has_opcode(&insts, 4459), "OpCooperativeMatrixMulAddKHR");
    assert!(has_opcode(&insts, 4458), "OpCooperativeMatrixStoreKHR");

    validate_with_spirv_val(&module);

    // 2. Target WITHOUT CoopMat enabled MUST fail closed.
    let no_coop = SpirvEmitter::new(SpirvTarget::vulkan_1_3(), "coopmat_disabled_fail", ctx.direct_launch_abi());
    let err = lower_scheduled_kernel(&no_coop, &kernel, &ctx)
        .expect_err("target without CoopMat must fail closed");
    assert!(
        err.contains("cooperative_matrix"),
        "unexpected error: {err}"
    );

    // 3. SM120-only NVFP4 MMA, cvt_e2m1x2_f16x2, and cp.async MUST fail closed.
    let coop_emitter = SpirvEmitter::new(SpirvTarget::vulkan_1_3_coop_mat(), "sm120_fail", seismic_codegen::DirectLaunchAbi::new(16, 16));
    let nvfp4_spec = MmaSpec {
        m: 16,
        n: 8,
        k: 64,
        a: MmaElem::NvFp4,
        b: MmaElem::NvFp4,
        acc: MmaElem::F32,
        block_scaled: true,
    };
    assert!(coop_emitter.mma_zero(nvfp4_spec).is_err());

    let packed = coop_emitter.const_u32(0x1234_5678);
    assert!(coop_emitter.cvt_e2m1x2_f16x2(packed, 0).is_err());

    let base = coop_emitter.load_buf_base(0);
    let zero = coop_emitter.const_u32(0);
    let p_true = coop_emitter.const_pred(true);
    assert!(coop_emitter.cp_async_g2s_16b(zero, base, zero, p_true).is_err());
    assert!(coop_emitter.cp_async_commit().is_err());
    assert!(coop_emitter.cp_async_wait_group(0).is_err());

    // Also verify ScheduledKernel with `NativeUnpack { E2M1 -> F16x2 }` fails closed via lower_scheduled_kernel.
    let nvfp4_fmt = OperandFormat::from_registry_name("gguf_nvfp4").expect("gguf_nvfp4");
    let nvfp4_decode_recipe = ExecutableOperandRecipe::try_new(
        nvfp4_fmt,
        OperandView::NativeUnpack {
            from: NarrowCode::E2M1,
            to: PackedFloat::F16x2,
        },
        None,
        DecodePlacement::InRegister,
        None,
        None,
        vec![],
        false,
    )
    .expect("valid NVFP4 decode recipe");
    let nvfp4_graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                stmts: vec![StmtId(0)],
                recipes: vec![(TensorId(0), nvfp4_decode_recipe)],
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
    let nvfp4_kernel = build_scheduled_kernel(
        AdmitContract::Standard,
        vec![WorkDomainKind::Contraction],
        nvfp4_graph,
        [128, 1, 1],
        budget,
        vec![],
    );
    let nvfp4_emitter = SpirvEmitter::new(SpirvTarget::vulkan_1_3_coop_mat(), "nvfp4_swar_spirv", seismic_codegen::DirectLaunchAbi::new(16, 16));
    lower_scheduled_kernel(&nvfp4_emitter, &nvfp4_kernel, &ctx)
        .expect("NVFP4 E2M1 decode lowers via branchless SWAR F16 decode on Vulkan SPIR-V");
    validate_with_spirv_val(&nvfp4_emitter.finish());

    // Direct Blackwell-only cvt_e2m1x2_f16x2 must still fail closed on Vulkan SPIR-V.
    let direct = SpirvEmitter::new(SpirvTarget::vulkan_1_3_coop_mat(), "nvfp4_direct_fail", seismic_codegen::DirectLaunchAbi::new(16, 16));
    let u = direct.const_u32(0);
    assert!(
        direct.cvt_e2m1x2_f16x2(u, 0).is_err(),
        "direct cvt_e2m1x2_f16x2 must fail closed on Vulkan SPIR-V"
    );
}

#[test]
fn spirv_mma_store_shared_to_ld_shared_f32_transition_validates() {
    let coop_mma = MmaSpec {
        m: 16,
        n: 16,
        k: 16,
        a: MmaElem::F16,
        b: MmaElem::F16,
        acc: MmaElem::F32,
        block_scaled: false,
    };
    let f16_fmt = OperandFormat::from_registry_name("f16").expect("f16");
    let recipe = ExecutableOperandRecipe::try_new(
        f16_fmt,
        OperandView::DirectNative(MmaElem::F16),
        None,
        DecodePlacement::SharedTile,
        Some(coop_mma),
        None,
        vec![],
        false,
    )
    .expect("valid F16 CoopMat recipe");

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
                    stmts: vec![StmtId(0)],
                    recipes: vec![(TensorId(0), recipe.clone()), (TensorId(1), recipe)],
                    tile_m: 16,
                    tile_n: 16,
                    tile_k: 16,
                    stages: 2,
                    use_cp_async: false,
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
        AdmitContract::Standard,
        vec![WorkDomainKind::Contraction, WorkDomainKind::AssociativeReduce],
        graph,
        [128, 1, 1],
        budget,
        vec![coop_mma],
    );

    let ctx = LoweringContext {
                  abi: seismic_codegen::lower::AbiLayout {
                      m_extent: Some(16),
                      n_extent: Some(16),
                      k_extent: Some(16),
                      tensor_ordinals: synthetic_tensor_ordinals(3),
                      ..seismic_codegen::lower::AbiLayout::default()
                  },
                  ..Default::default()
              };
    let emitter = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3_coop_mat(),
        "mma_shared_to_reduce",
     ctx.direct_launch_abi(), );
    lower_scheduled_kernel(&emitter, &kernel, &ctx)
        .expect("mma_store_shared -> ld_shared_f32 lowers cleanly");
    let module = emitter.finish();

    let insts = decode_spirv(&module.words);
    assert!(has_opcode(&insts, 4458), "OpCooperativeMatrixStoreKHR");
    assert!(has_opcode(&insts, 224), "OpControlBarrier between store and ld_shared_f32");
    assert!(
        insts
            .iter()
            .any(|i| i.opcode == 12 && i.operands.get(3).copied() == Some(80)),
        "missing GLSL.std.450 NMax in combine_block"
    );

    validate_with_spirv_val(&module);
}

#[test]
fn spirv_device_scope_64bit_acquire_release_validates_and_system_scope_fails_closed() {
    let make_poll_kernel = |scope: SyncScope| {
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
                    scope,
                    dtype: DType::U64,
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
        let release_stmt = Stmt::Atomic {
            scope_id: ControlScopeId(0),
            dst_val: ValId(2),
            op: AtomicOp::StoreReleaseU64,
            tensor: TensorId(0),
            indices: vec![PureExpr::Const(ReferenceScalar::U32(1))],
            args: vec![PureExpr::Const(ReferenceScalar::U64(1))],
            ordering: MemoryOrdering::Release,
            scope,
            dtype: DType::U64,
        };
        let root_block = Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(StmtId(0), while_stmt), (StmtId(1), release_stmt)],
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
        let budget = ResourceBudget {
            regs_per_thread: 32,
            smem_bytes: 0,
            min_ctas_per_sm: 1,
            required_subgroup_size: Some(32),
        };
        build_scheduled_kernel(
            AdmitContract::Standard,
            vec![WorkDomainKind::ControlLoop],
            graph,
            [64, 1, 1],
            budget,
            vec![],
        )
    };

    let mut ctx = LoweringContext {
                      abi: seismic_codegen::lower::AbiLayout {
                          tensor_ordinals: synthetic_tensor_ordinals(1),
                          ..seismic_codegen::lower::AbiLayout::default()
                      },
                      ..Default::default()
                  };
    ctx.abi.tensor_elem_bytes.insert(TensorId(0), 8);

    // 1. Device scope lowers cleanly with Int64Atomics + OpAtomicLoad/OpAtomicStore and passes spirv-val.
    let device_kernel = make_poll_kernel(SyncScope::Device);
    let device_emitter = SpirvEmitter::new(SpirvTarget::vulkan_1_3(), "device_acquire_release", ctx.direct_launch_abi());
    lower_scheduled_kernel(&device_emitter, &device_kernel, &ctx)
        .expect("Device-scope 64-bit acquire/release lowers cleanly");
    let module = device_emitter.finish();

    let insts = decode_spirv(&module.words);
    assert!(has_capability(&insts, 12), "Int64Atomics capability");
    assert!(has_opcode(&insts, 227), "OpAtomicLoad");
    assert!(has_opcode(&insts, 228), "OpAtomicStore");
    assert!(has_opcode(&insts, 246), "OpLoopMerge");

    validate_with_spirv_val(&module);

    // 2. System scope MUST fail closed (Vulkan non-parked boundary rule).
    let sys_kernel = make_poll_kernel(SyncScope::System);
    let sys_emitter = SpirvEmitter::new(SpirvTarget::vulkan_1_3(), "system_scope_fail", ctx.direct_launch_abi());
    let err = lower_scheduled_kernel(&sys_emitter, &sys_kernel, &ctx)
        .expect_err("MemScope::System must fail closed on Vulkan SPIR-V");
    assert!(
        err.contains("System") && err.contains("Vulkan"),
        "unexpected error: {err}"
    );
}

fn test_kernel_meta(block_threads: u32) -> seismic_codegen::KernelMeta {
    seismic_codegen::KernelMeta {
        block_threads,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
        max_smem_bytes: 0,
        pdl_policy: seismic_codegen::PdlPolicy::disabled(),
    }
}

#[test]
fn spirv_signed_atomics_shuffles_and_dp4a_validate() {
    let e = SpirvEmitter::new(SpirvTarget::vulkan_1_3(), "primitives_audit", seismic_codegen::DirectLaunchAbi::new(16, 16));
    e.set_kernel_meta(test_kernel_meta(64));
    let base = e.load_buf_base(0);
    let off = e.const_u32(0);
    let val = e.const_u32(7);
    let cmp = e.const_u32(3);

    // Signed atomic max/min + standard unsigned RMWs on Device/Workgroup scope.
    let _ = e
        .atomic_rmw_u32(AtomicRmw::MaxS32, MemScope::Device, base, off, val, None)
        .expect("OpAtomicSMax");
    let _ = e
        .atomic_rmw_u32(AtomicRmw::MinS32, MemScope::Workgroup, base, off, val, None)
        .expect("OpAtomicSMin");
    let _ = e
        .atomic_rmw_u32(AtomicRmw::CasU32, MemScope::Device, base, off, val, Some(cmp))
        .expect("OpAtomicCompareExchange");

    // System scope fails closed on store_release_u64 and atomic_rmw_u32 too.
    assert!(e
        .store_release_u64(MemScope::System, base, off, e.const_u64(1))
        .is_err());
    assert!(e
        .atomic_rmw_u32(AtomicRmw::MaxS32, MemScope::System, base, off, val, None)
        .is_err());

    // Subgroup shuffles + dp4a.
    let x = e.const_f32(1.5);
    let bfly = e.shfl_bfly_f32(x, 16);
    let idx = e.shfl_idx_f32(bfly, e.const_u32(0));
    e.st_global_f32(base, e.const_u32(16), idx);

    let acc_s32 = e.const_s32(0);
    let dot = e.dp4a_s32(val, cmp, acc_s32).expect("OpSDot");
    let dot_f = e.cvt_s32_to_f32(dot);
    e.st_global_f32(base, e.const_u32(20), dot_f);

    let module = e.finish();
    let insts = decode_spirv(&module.words);

    assert!(has_opcode(&insts, 238), "OpAtomicSMax");
    assert!(has_opcode(&insts, 236), "OpAtomicSMin");
    assert!(has_opcode(&insts, 230), "OpAtomicCompareExchange");
    assert!(has_opcode(&insts, 346), "OpGroupNonUniformShuffleXor");
    assert!(has_opcode(&insts, 345), "OpGroupNonUniformShuffle");
    assert!(has_opcode(&insts, 4450), "OpSDot");

    validate_with_spirv_val(&module);
}

#[test]
fn spirv_cold_weight_loads_emit_nontemporal_hint_and_validate() {
    let e = SpirvEmitter::new(SpirvTarget::vulkan_1_3(), "cold_weight_nontemporal", seismic_codegen::DirectLaunchAbi::new(16, 16));
    e.set_kernel_meta(test_kernel_meta(64));
    let w_base = e.load_buf_base(0);
    let x_base = e.load_buf_base(1);
    let out_base = e.load_buf_base(2);
    let zero = e.const_u32(0);

    // Cold weight streaming loads (streaming=true) -> MemoryAccess Aligned | Nontemporal | NonPrivatePointer (0x26).
    let w_vec = e.ld_global_v4_u32(w_base, zero, true);
    let w_scalar = e.ld_global_u32(w_base, e.const_u32(16), true);
    // Hot activation load (streaming=false) -> MemoryAccess Aligned | NonPrivatePointer (0x22).
    let x_vec = e.ld_global_v4_u32(x_base, zero, false);

    let combined = e.xor_u32(e.xor_u32(w_vec[0], x_vec[0]), w_scalar);
    e.st_global_u32(out_base, zero, combined);

    let module = e.finish();
    let insts = decode_spirv(&module.words);

    // OpLoad (opcode 61): operands = [ResultType, ResultId, Pointer, MemoryAccess, Alignment]
    let nontemporal_loads = insts
        .iter()
        .filter(|inst| {
            inst.opcode == 61
                && inst.operands.len() >= 4
                && (inst.operands[3] & 0x4) != 0
                && (inst.operands[3] & 0x20) != 0
        })
        .count();
    let temporal_v4_loads = insts
        .iter()
        .filter(|inst| {
            inst.opcode == 61
                && inst.operands.len() >= 5
                && inst.operands[3] == (0x20 | 0x2)
                && inst.operands[4] == 16
        })
        .count();

    assert_eq!(
        nontemporal_loads, 2,
        "expected 2 Nontemporal | NonPrivatePointer OpLoads for streaming v4.u32 + u32 cold weights"
    );
    assert_eq!(
        temporal_v4_loads, 1,
        "expected 1 non-Nontemporal Aligned | NonPrivatePointer (0x22) 16 OpLoad for activation v4.u32"
    );

    validate_with_spirv_val(&module);
}

#[test]
fn spirv_transcendentals_u64_divrem_bitnot_and_signed_minmax_validate() {
    let e = SpirvEmitter::new(SpirvTarget::vulkan_1_3(), "math_int_ops_audit", seismic_codegen::DirectLaunchAbi::new(16, 16));
    e.set_kernel_meta(test_kernel_meta(64));
    let out_base = e.load_buf_base(0);
    let x = e.load_param_f32(0);
    let lx = e.log_f32(x);
    let cx = e.cos_f32(lx);
    let sx = e.sin_f32(lx);
    let sum_f = e.add_f32(cx, sx);
    e.st_global_f32(out_base, e.const_u32(0), sum_f);

    let a64 = e.load_param_u64(1);
    let b64 = e.const_u64(7);
    let q64 = e.div_u64(a64, b64);
    let r64 = e.rem_u64(q64, b64);
    let r32 = e.cvt_u64_to_u32(r64);

    let inv = e.not_u32(r32);
    let mn = e.min_i32(inv, e.const_u32((-5i32) as u32));
    let mx = e.max_i32(mn, e.const_u32((-100i32) as u32));
    e.st_global_u32(out_base, e.const_u32(4), mx);

    let module = e.finish();
    let insts = decode_spirv(&module.words);
    assert!(has_opcode(&insts, 134), "OpUDiv");
    assert!(has_opcode(&insts, 137), "OpUMod");
    assert!(has_opcode(&insts, 200), "OpNot");
    validate_with_spirv_val(&module);
}

fn has_u64_const(insts: &[DecodedInst<'_>], val: u64) -> bool {
    let lo = val as u32;
    let hi = (val >> 32) as u32;
    insts.iter().any(|inst| {
        inst.opcode == 43
            && inst.operands.len() == 4
            && inst.operands[2] == lo
            && inst.operands[3] == hi
    })
}

#[test]
fn spirv_runtime_indirect_arg_block_abi_emits_direct_launch_layout_and_validates() {
    let abi = seismic_codegen::DirectLaunchAbi {
        buffer_count: 3,
        word_count: 3,
    };
    let e = SpirvEmitter::new(SpirvTarget::vulkan_1_3(), "direct_launch_abi_audit", abi);
    e.set_kernel_meta(test_kernel_meta(64));
    assert_eq!(e.abi(), abi);

    // Load all 3 buffer bases (offsets 0, 8, 16) and 3 scalar words
    // (skipping scalar_results at offset 24 -> words at offsets 32, 40, 48).
    let buf0 = e.load_buf_base(0);
    let buf1 = e.load_buf_base(1);
    let buf2 = e.load_buf_base(2);
    let p_u32 = e.load_param_u32(0);
    let p_u64 = e.load_param_u64(1);
    let p_f32 = e.load_param_f32(2);

    // Exercise loaded values inside a branch too (verifies SSA dominance of arguments_addr loads).
    let pred = e.cmp_u32(seismic_codegen::SimtCmp::Lt, e.tid_x(), p_u32);
    e.if_else(
        pred,
        |b| {
            let x = b.ld_global_f32(buf0, b.const_u32(0));
            let y = b.ld_global_f32(buf1, b.cvt_u64_to_u32(p_u64));
            let out = b.fma_f32(x, p_f32, y);
            b.st_global_f32(buf2, b.const_u32(0), out);
            Ok(())
        },
        |_| Ok(()),
    )
    .expect("if_else emits cleanly");

    let module = e.finish();
    assert_eq!(
        module.push_constant_bytes, 16,
        "DirectLaunch ABI must emit exact 16-byte push constant block (arguments_addr, tables_addr)"
    );

    let insts = decode_spirv(&module.words);

    // Locate the PushConstant variable -> pointer type -> struct type.
    let pc_var = insts
        .iter()
        .find(|i| i.opcode == 59 && i.operands.get(2).copied() == Some(9))
        .expect("missing PushConstant OpVariable");
    let pc_ptr_ty_id = pc_var.operands[0];
    let pc_ptr_ty = insts
        .iter()
        .find(|i| i.opcode == 32 && i.operands.first().copied() == Some(pc_ptr_ty_id))
        .expect("missing PushConstant OpTypePointer");
    assert_eq!(pc_ptr_ty.operands[1], 9, "storage class must be PushConstant");
    let pc_struct_id = pc_ptr_ty.operands[2];

    let pc_struct = insts
        .iter()
        .find(|i| i.opcode == 30 && i.operands.first().copied() == Some(pc_struct_id))
        .expect("missing PushConstant OpTypeStruct");
    assert_eq!(
        pc_struct.operands.len(),
        3,
        "PushConstant struct must have exactly 2 fields (arguments_addr, tables_addr)"
    );
    let u64_ty_id = insts
        .iter()
        .find(|i| i.opcode == 21 && i.operands.get(1) == Some(&64) && i.operands.get(2) == Some(&0))
        .expect("missing u64 OpTypeInt")
        .operands[0];
    assert_eq!(pc_struct.operands[1], u64_ty_id, "field 0 must be u64 arguments_addr");
    assert_eq!(pc_struct.operands[2], u64_ty_id, "field 1 must be u64 tables_addr");

    // Verify OpMemberDecorate offsets 0 and 8 on the PushConstant struct.
    let pc_offsets: Vec<(u32, u32)> = insts
        .iter()
        .filter(|i| {
            i.opcode == 72
                && i.operands.first().copied() == Some(pc_struct_id)
                && i.operands.get(2).copied() == Some(35)
        })
        .map(|i| (i.operands[1], i.operands[3]))
        .collect();
    assert_eq!(pc_offsets, vec![(0, 0), (1, 8)]);

    // Verify exact DirectLaunch argument-block byte offsets:
    // buf_1 = 8, buf_2 = 16, scalar_results (24) skipped, word_0 = 32, word_1 = 40, word_2 = 48.
    assert!(has_u64_const(&insts, 8), "missing buf_1 offset 8");
    assert!(has_u64_const(&insts, 16), "missing buf_2 offset 16");
    assert!(!has_u64_const(&insts, 24), "scalar_results slot at offset 24 must be skipped");
    assert!(has_u64_const(&insts, 32), "missing seismic_words[0] offset 32");
    assert!(has_u64_const(&insts, 40), "missing seismic_words[1] offset 40");
    assert!(has_u64_const(&insts, 48), "missing seismic_words[2] offset 48");

    // Validate with `spirv-val --target-env vulkan1.3`.
    validate_with_spirv_val(&module);

    // Also verify a full lowered ScheduledKernel + an empty kernel validate under RuntimeIndirectArgBlock.
    let f32_fmt = OperandFormat::from_registry_name("f32").expect("f32");
    let recipe = ExecutableOperandRecipe::try_new(
        f32_fmt,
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
    let graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                stmts: vec![StmtId(0)],
                recipes: vec![(TensorId(0), recipe)],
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
    let kernel = build_scheduled_kernel(
        AdmitContract::Standard,
        vec![WorkDomainKind::Contraction],
        graph,
        [128, 1, 1],
        ResourceBudget {
            regs_per_thread: 64,
            smem_bytes: 0,
            min_ctas_per_sm: 2,
            required_subgroup_size: Some(32),
        },
        vec![],
    );
    let lowered_emitter = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3(),
        "swar_decode_direct_launch",
        seismic_codegen::DirectLaunchAbi {
            buffer_count: 3,
            word_count: 8,
        },
     );
    let ctx = LoweringContext {
                  abi: seismic_codegen::lower::AbiLayout {
                      tensor_ordinals: synthetic_tensor_ordinals(3),
                      ..seismic_codegen::lower::AbiLayout::default()
                  },
                  ..Default::default()
              };
    lower_scheduled_kernel(&lowered_emitter, &kernel, &ctx)
        .expect("ScheduledKernel lowers cleanly with RuntimeIndirectArgBlock ABI");
    let lowered_module = lowered_emitter.finish();
    assert_eq!(lowered_module.push_constant_bytes, 16);
    validate_with_spirv_val(&lowered_module);

    let empty_emitter = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3(),
        "empty_direct_launch",
        seismic_codegen::DirectLaunchAbi {
            buffer_count: 0,
            word_count: 0,
        },
     );
    empty_emitter.set_kernel_meta(test_kernel_meta(64));
    let empty_module = empty_emitter.finish();
    assert_eq!(empty_module.push_constant_bytes, 16);
    validate_with_spirv_val(&empty_module);

    // Out-of-bounds buffer or word index must panic immediately.
    assert!(std::panic::catch_unwind(|| {
        let oob = SpirvEmitter::new(
            SpirvTarget::vulkan_1_3(),
            "oob_buf",
        seismic_codegen::DirectLaunchAbi {
                buffer_count: 2,
                word_count: 1,
            },
         );
        let _ = oob.load_buf_base(2);
    })
    .is_err());
    assert!(std::panic::catch_unwind(|| {
        let oob = SpirvEmitter::new(
            SpirvTarget::vulkan_1_3(),
            "oob_word",
        seismic_codegen::DirectLaunchAbi {
                buffer_count: 2,
                word_count: 1,
            },
         );
        let _ = oob.load_param_u32(1);
    })
    .is_err());
}

#[test]
fn spirv_coopmat_strided_uniform_broadcast_length_and_bf16() {
    use seismic_codegen::KernelMeta;

    // 1. FP16 -> FP32 strided cooperative matrix + subgroup-uniform broadcast + length + tail staging reuse.
    let e = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3_coop_mat(),
        "coopmat_strided_multi_sg",
     seismic_codegen::DirectLaunchAbi::new(16, 16), );
    e.set_kernel_meta(KernelMeta {
        block_threads: 128,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
        max_smem_bytes: 0,
        pdl_policy: seismic_codegen::PdlPolicy::disabled(),
    });
    let dst = e.load_buf_base(0);
    let smem_a = e.shared_alloc("tile_a", 16, 64 * 32 * 2);
    let smem_b = e.shared_alloc("tile_b", 16, 64 * 32 * 2);
    let spec = MmaSpec {
        m: 16,
        n: 16,
        k: 16,
        a: MmaElem::F16,
        b: MmaElem::F16,
        acc: MmaElem::F32,
        block_scaled: false,
    };
    let acc0 = e.mma_zero(spec).expect("mma_zero 0");
    let acc1 = e.mma_zero(spec).expect("mma_zero 1");
    let _len = e.coop_mat_length(&acc0);
    let a_op = MmaOperand::SmemTile {
        offset: smem_a,
        row_stride_bytes: 32,
        transpose: false,
        elem_dtype: MmaElem::F16,
    };
    let b_op = MmaOperand::SmemTile {
        offset: smem_b,
        row_stride_bytes: 32,
        transpose: true,
        elem_dtype: MmaElem::F16,
    };
    let acc0 = e.mma_step(spec, &a_op, &b_op, acc0, None).expect("mma 0");
    let acc1 = e.mma_step(spec, &a_op, &b_op, acc1, None).expect("mma 1");
    let zero = e.const_u32(0);
    let stride_off = e.const_u32(256);
    let stride = e.const_u64(256);
    let vm = e.const_u32(13);
    let vn = e.const_u32(11);
    e.mma_store_global_masked(spec, &acc0, dst, zero, stride, vm, vn)
        .expect("store 0");
    e.mma_store_global_masked(spec, &acc1, dst, stride_off, stride, vm, vn)
        .expect("store 1");

    let module = e.finish();
    let insts = decode_spirv(&module.words);
    assert!(has_extension(&insts, "SPV_KHR_cooperative_matrix"));
    assert!(
        !has_opcode(&insts, 337),
        "typed MmaOperand::SmemTile eliminates OpGroupNonUniformBroadcast"
    );
    assert!(has_opcode(&insts, 4460), "OpCooperativeMatrixLengthKHR");
    assert!(has_opcode(&insts, 4457), "OpCooperativeMatrixLoadKHR");
    assert!(has_opcode(&insts, 4459), "OpCooperativeMatrixMulAddKHR");
    assert!(has_opcode(&insts, 4458), "OpCooperativeMatrixStoreKHR");
    // 4 subgroups * 1024 B tail stage reused across both stores: 4096 + 4096 + 4096 = 12288 B.
    assert_eq!(module.smem_bytes, 12288);
    validate_with_spirv_val(&module);

    // 2. BF16 -> FP32 cooperative matrix emits SPV_KHR_bfloat16 cleanly.
    let bf16_e = SpirvEmitter::new(SpirvTarget::vulkan_1_3_coop_mat(), "coopmat_bf16_audit", seismic_codegen::DirectLaunchAbi::new(16, 16));
    bf16_e.set_kernel_meta(test_kernel_meta(64));
    let bf16_spec = MmaSpec {
        m: 16,
        n: 16,
        k: 16,
        a: MmaElem::BF16,
        b: MmaElem::BF16,
        acc: MmaElem::F32,
        block_scaled: false,
    };
    let bf_acc = bf16_e.mma_zero(bf16_spec).expect("bf16 mma_zero");
    let bf_smem = bf16_e.shared_alloc("bf_tile", 16, 16 * 16 * 2);
    let bf_a = MmaOperand::SmemTile {
        offset: bf_smem,
        row_stride_bytes: 32,
        transpose: false,
        elem_dtype: MmaElem::BF16,
    };
    let bf_b = MmaOperand::SmemTile {
        offset: bf_smem,
        row_stride_bytes: 32,
        transpose: true,
        elem_dtype: MmaElem::BF16,
    };
    let _ = bf16_e
        .mma_step(bf16_spec, &bf_a, &bf_b, bf_acc, None)
        .expect("bf16 mma_step");
    let bf_mod = bf16_e.finish();
    let bf_insts = decode_spirv(&bf_mod.words);
    assert!(has_extension(&bf_insts, "SPV_KHR_bfloat16"));
    assert!(has_capability(&bf_insts, 5116), "BFloat16TypeKHR");
    assert!(
        has_capability(&bf_insts, 5118),
        "BFloat16CooperativeMatrixKHR"
    );
    validate_with_spirv_val(&bf_mod);
}

#[test]
fn spirv_typed_mma_operand_padded_stride_device_tensor_and_fail_closed() {
    let spec = MmaSpec {
        m: 16,
        n: 16,
        k: 16,
        a: MmaElem::F16,
        b: MmaElem::F16,
        acc: MmaElem::F32,
        block_scaled: false,
    };

    // 1. ldmatrix_x4 and mma_pack_fragment fail closed on SPIR-V.
    let e_fail = SpirvEmitter::new(SpirvTarget::vulkan_1_3_coop_mat(), "coopmat_fail_closed", seismic_codegen::DirectLaunchAbi::new(16, 16));
    e_fail.set_kernel_meta(test_kernel_meta(64));
    let smem = e_fail.shared_alloc("tile", 16, 16 * 40);
    assert!(
        e_fail.ldmatrix_x4(smem, false).is_err(),
        "ldmatrix_x4 must fail closed on SPIR-V"
    );
    let zero = e_fail.const_u32(0);
    assert!(
        e_fail
            .mma_pack_fragment(MmaFragRole::A, MmaElem::F16, &[zero; 4])
            .is_err(),
        "mma_pack_fragment must fail closed on SPIR-V"
    );
    // Misaligned row_stride_bytes (not divisible by 4) fails closed.
    let acc_bad = e_fail.mma_zero(spec).expect("mma_zero");
    let bad_a = MmaOperand::SmemTile {
        offset: smem,
        row_stride_bytes: 34,
        transpose: false,
        elem_dtype: MmaElem::F16,
    };
    let ok_b = MmaOperand::SmemTile {
        offset: smem,
        row_stride_bytes: 40,
        transpose: true,
        elem_dtype: MmaElem::F16,
    };
    let err = e_fail
        .mma_step(spec, &bad_a, &ok_b, acc_bad, None)
        .expect_err("non-4B-aligned row_stride_bytes must fail closed");
    assert!(
        err.contains("multiple of 4"),
        "unexpected stride alignment error: {err}"
    );

    // 2. Padded SmemTile (row_stride_bytes = 40 -> stride_words = 10) +
    //    BDA DeviceTensorTile (streaming = true -> NonTemporal) both validate cleanly.
    let e = SpirvEmitter::new(SpirvTarget::vulkan_1_3_coop_mat(), "coopmat_padded_and_bda", seismic_codegen::DirectLaunchAbi::new(16, 16));
    e.set_kernel_meta(test_kernel_meta(64));
    let a_smem = e.shared_alloc("a_padded", 16, 16 * 40);
    let b_base = e.load_buf_base(0);
    let acc = e.mma_zero(spec).expect("mma_zero");
    let a_padded = MmaOperand::SmemTile {
        offset: a_smem,
        row_stride_bytes: 40,
        transpose: false,
        elem_dtype: MmaElem::F16,
    };
    let b_dev = MmaOperand::DeviceTensorTile {
        base: b_base,
        byte_offset: e.const_u64(0),
        rows: e.const_u32(16),
        cols: e.const_u32(16),
        row_stride_elems: e.const_u32(64),
        transpose: true,
        elem_dtype: MmaElem::F16,
        access_mode: seismic_schedule::AccessMode::Streaming,
    };
    let _ = e
        .mma_step(spec, &a_padded, &b_dev, acc, None)
        .expect("padded SmemTile + streaming DeviceTensorTile");
    let module = e.finish();
    let insts = decode_spirv(&module.words);
    // Verify OpCooperativeMatrixLoadKHR emitted with NonTemporal (0x2 | 0x4 = 0x6) for B.
    let has_nt_coop_load = insts.iter().any(|inst| {
        inst.opcode == 4457 && inst.operands.len() >= 7 && (inst.operands[5] & 0x6) == 0x6
    });
    assert!(
        has_nt_coop_load,
        "streaming DeviceTensorTile must emit OpCooperativeMatrixLoadKHR with Aligned|Nontemporal"
    );
    validate_with_spirv_val(&module);
}

#[test]
fn spirv_rejects_unset_block_threads_in_finish_and_mma_store_global_masked() {
    let e = SpirvEmitter::new(SpirvTarget::vulkan_1_3_coop_mat(), "unset_meta_fail", seismic_codegen::DirectLaunchAbi::new(16, 16));
    let spec = MmaSpec {
        m: 16,
        n: 16,
        k: 16,
        a: MmaElem::F16,
        b: MmaElem::F16,
        acc: MmaElem::F32,
        block_scaled: false,
    };
    let acc = e.mma_zero(spec).expect("mma_zero");
    let dst = e.load_buf_base(0);
    let zero = e.const_u32(0);
    let stride = e.const_u64(64);
    let valid = e.const_u32(16);

    // mma_store_global_masked must fail closed when KernelMeta is unset (no silent 64 default).
    let store_err = e
        .mma_store_global_masked(spec, &acc, dst, zero, stride, valid, valid)
        .expect_err("unset KernelMeta must fail closed in mma_store_global_masked");
    assert!(
        store_err.contains("block_threads"),
        "unexpected store error: {store_err}"
    );

    // try_finish must fail closed when KernelMeta is unset.
    let finish_err = e
        .try_finish()
        .expect_err("unset KernelMeta must fail closed in try_finish");
    assert!(
        finish_err.contains("block_threads"),
        "unexpected finish error: {finish_err}"
    );

    // block_threads == 0 must also fail closed.
    e.set_kernel_meta(test_kernel_meta(0));
    assert!(e.try_finish().is_err());
    assert!(e
        .mma_store_global_masked(spec, &acc, dst, zero, stride, valid, valid)
        .is_err());
}

#[test]
fn spirv_coopmat_quantized_prefill_q8_0_f16_and_nvfp4_exact_i8_validates() {
    use seismic_lang::checked::{check_source, SourceFile, SourceSet};
    use seismic_lang::entry::ElementBindings;
    use seismic_lang::registry::dense;
    use seismic_lang::types::DType;
    use seismic_loop_ir::lift_entry;
    use seismic_operand::{BackendTarget, OperandFormat, TargetCapabilities};
    use seismic_schedule::{
        schedule_program, verify_artifact, InlineDequantStage, OperandConversion, StepNode,
        TargetContext,
    };

    const SRC: &str = "\
fn matmul_vk[M, N, K](a: &tensor[M, K] T, b: &tensor[N, K] U, c: &mut tensor[M, N] V):
    parallel for row in 0..M:
        parallel for col in 0..N:
            let mut acc = f32(0.0)
            for k in 0..K:
                acc = fma(f32(a[row, k]), f32(b[col, k]), acc)
            c[row, col] = acc
";
    let module = check_source(SourceSet::new(vec![SourceFile {
        path: "matmul_vk_quant.seismic".into(),
        text: SRC.into(),
    }]))
    .expect("check matmul_vk_quant");
    let info = &module.entries()[0];

    let coop_f16 = MmaSpec {
        m: 16,
        n: 16,
        k: 16,
        a: MmaElem::F16,
        b: MmaElem::F16,
        acc: MmaElem::F32,
        block_scaled: false,
    };
    let coop_bf16 = MmaSpec {
        m: 16,
        n: 16,
        k: 16,
        a: MmaElem::BF16,
        b: MmaElem::BF16,
        acc: MmaElem::F32,
        block_scaled: false,
    };
    let coop_s8 = MmaSpec {
        m: 16,
        n: 16,
        k: 16,
        a: MmaElem::S8,
        b: MmaElem::S8,
        acc: MmaElem::S32,
        block_scaled: false,
    };
    let target = TargetContext {
        name: "rdna4_vulkan_coopmat".into(),
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 16,
        max_smem_bytes_per_cta: 65_536,
        max_smem_bytes_per_sm: 65_536,
        max_regs_per_thread: 256,
        max_regs_per_sm: 65_536,
        reg_alloc_granularity: 8,
        supported_subgroup_sizes: [32, 64],
        supported_mmas: vec![coop_f16, coop_bf16, coop_s8],
        supports_in_dispatch_host_poll: false,
        supports_shared_u16: false,
        max_grid_dim: Some([65_535, 65_535, 65_535]),
    };
    let caps = TargetCapabilities {
        backend: BackendTarget::Vulkan {
            subgroup_size: 32,
            has_coop_mat: true,
            has_int8_coop_mat: true,
            has_int_dot: true,
            has_bf16: true,
        },
        batch_m: 64,
    };

    // 1. Q8_0 via DequantToSmem(BF16) -> 16x16x16 BF16 coopmat, validated by spirv-val.
    {
        let bindings = ElementBindings::new()
            .bind("T", dense(DType::F16))
            .bind(
                "U",
                OperandFormat::from_registry_name("gguf_q8_0")
                    .expect("gguf_q8_0")
                    .repr(),
            )
            .bind("V", dense(DType::F32));
        let entry = module.entry(info.id, &bindings).expect("instantiate q8_0");
        let program = lift_entry(&entry, AdmitContract::Standard);
        let artifact = schedule_program(&program, &target, caps).expect("schedule q8_0 vulkan");
        verify_artifact(&artifact).expect("verify q8_0 vulkan");
        let StepNode::Kernel(kernel) = &artifact.step_graph().nodes()[0] else {
            panic!("expected StepNode::Kernel");
        };
        let tp = kernel
            .tile_pipeline()
            .expect("expected TilePipelineSpec for Vulkan Q8_0 M=64");
        assert_eq!(tp.mma, coop_bf16);
        assert!(
            matches!(tp.b_dequant, InlineDequantStage::SwarToSmem { .. }),
            "Q8_0 must use SwarToSmem(BF16), got {:?}",
            tp.b_dequant
        );
        assert_eq!(
            tp.b_operand_stage().conversion,
            OperandConversion::DequantToSmem {
                target_elem: MmaElem::BF16
            }
        );

        let mut ctx = LoweringContext::default().with_program(&program);
        for (ord, decl) in program.tensors.iter().enumerate() {
            ctx.abi.tensor_ordinals.entry(decl.id).or_insert(ord);
        }
        ctx.abi.m_extent = Some(64);
        ctx.abi.n_extent = Some(128);
        ctx.abi.k_extent = Some(128);
        let emitter = SpirvEmitter::new(SpirvTarget::vulkan_1_3_coop_mat(), "vk_q8_0_coopmat", ctx.direct_launch_abi());
        lower_scheduled_kernel(&emitter, kernel, &ctx).expect("lower Vulkan Q8_0 coopmat");
        let spv = emitter.finish();
        let insts = decode_spirv(&spv.words);
        assert!(
            insts.iter().any(|i| i.opcode == 4459),
            "Q8_0 Vulkan prefill must emit OpCooperativeMatrixMulAddKHR (4459)"
        );
        validate_with_spirv_val(&spv);
    }

    // 2. NVFP4 via E2M1×2 -> ExactSignedI8 -> 16x16x16 INT8 coopmat, validated by spirv-val.
    //    Requires explicit QuantizedActI8 admission (both at schedule and codegen time).
    {
        use seismic_codegen::lower::QuantAccumulationAdmission;
        use seismic_schedule::{schedule_program_with_options, ScheduleProgramOptions};

        let bindings = ElementBindings::new()
            .bind("T", dense(DType::F16))
            .bind(
                "U",
                OperandFormat::from_registry_name("gguf_nvfp4")
                    .expect("gguf_nvfp4")
                    .repr(),
            )
            .bind("V", dense(DType::F32));
        let entry = module.entry(info.id, &bindings).expect("instantiate nvfp4");
        let program = lift_entry(&entry, AdmitContract::Standard);

        // m93dsb #1: default WideF32 scheduling must NOT select QuantizedInt8GroupFold.
        let wide_artifact =
            schedule_program(&program, &target, caps).expect("schedule nvfp4 vulkan wide_f32");
        verify_artifact(&wide_artifact).expect("verify nvfp4 vulkan wide_f32");
        let StepNode::Kernel(wide_kernel) = &wide_artifact.step_graph().nodes()[0] else {
            panic!("expected StepNode::Kernel");
        };
        let wide_tp = wide_kernel
            .tile_pipeline()
            .expect("expected TilePipelineSpec for Vulkan NVFP4 WideF32");
        assert!(
            !wide_tp.uses_quantized_int8_group_fold(),
            "m93dsb #1: default WideF32 must decline QuantizedInt8GroupFold, got {:?}",
            wide_tp.b_dequant
        );
        assert_eq!(
            wide_tp.mma, coop_f16,
            "m93dsb #1: WideF32 NVFP4 with F16 A on Vulkan should fall back to lossless F16 coopmat"
        );

        // Explicit QuantizedActI8 admission enables QuantizedInt8GroupFold.
        let i8_opts = ScheduleProgramOptions::for_tests().with_admit_quantized_act_i8(true);
        let artifact = schedule_program_with_options(&program, &target, caps, &i8_opts)
            .expect("schedule nvfp4 vulkan QuantizedActI8");
        verify_artifact(&artifact).expect("verify nvfp4 vulkan QuantizedActI8");
        let StepNode::Kernel(kernel) = &artifact.step_graph().nodes()[0] else {
            panic!("expected StepNode::Kernel");
        };
        let tp = kernel
            .tile_pipeline()
            .expect("expected TilePipelineSpec for Vulkan NVFP4 M=64");
        assert_eq!(tp.mma, coop_s8);
        assert!(
            matches!(tp.b_dequant, InlineDequantStage::QuantizedInt8GroupFold { .. }),
            "NVFP4 on INT8 coopmat must use QuantizedInt8GroupFold, got {:?}",
            tp.b_dequant
        );
        assert_eq!(
            tp.b_operand_stage().conversion,
            OperandConversion::QuantizedInt8GroupFold
        );

        let mut ctx = LoweringContext::default().with_program(&program);
        for (ord, decl) in program.tensors.iter().enumerate() {
            ctx.abi.tensor_ordinals.entry(decl.id).or_insert(ord);
        }
        ctx.abi.m_extent = Some(64);
        ctx.abi.n_extent = Some(128);
        ctx.abi.k_extent = Some(128);

        // m93dsb #1: codegen MUST also reject ExactSignedI8Scale2 under default WideF32!
        let wide_emitter =
            SpirvEmitter::new(SpirvTarget::vulkan_1_3_coop_mat(), "vk_nvfp4_i8_wide_err", ctx.direct_launch_abi());
        assert!(
            lower_scheduled_kernel(&wide_emitter, kernel, &ctx).is_err(),
            "m93dsb #1: codegen must refuse ExactSignedI8Scale2 under WideF32"
        );

        // With explicit QuantizedActI8 admission, codegen succeeds and uses canonical
        // ties-to-even (1.5 * 2^23 = 0x4B40_0000) + NaN-masking (0x7F80_0000).
        ctx.policy = ctx
            .policy
            .with_quant_accum_admission(QuantAccumulationAdmission::QuantizedActI8);
        let emitter = SpirvEmitter::new(SpirvTarget::vulkan_1_3_coop_mat(), "vk_nvfp4_i8_coopmat", ctx.direct_launch_abi());
        lower_scheduled_kernel(&emitter, kernel, &ctx).expect("lower Vulkan NVFP4 INT8 coopmat");
        let spv = emitter.finish();
        let insts = decode_spirv(&spv.words);
        assert!(
            insts.iter().any(|i| i.opcode == 4459),
            "NVFP4 Vulkan INT8 prefill must emit OpCooperativeMatrixMulAddKHR (4459)"
        );
        assert!(
            spv.words.contains(&0x4B40_0000),
            "m93dsb #1: ExactSignedI8Scale2 must emit canonical ties-to-even magic 12582912.0 (0x4B400000)"
        );
        assert!(
            spv.words.contains(&0x7F80_0000),
            "m93dsb #1: ExactSignedI8Scale2 must emit canonical NaN mask constant 0x7F800000"
        );
        validate_with_spirv_val(&spv);

        // m93dsb #5 (view-ownership guard): pitched output strides or rank-3 grouped weights
        // must be rejected cleanly rather than silently assuming batch=0 or pitch=N.
        {
            let mut pitched_ctx = ctx.clone();
            let out_tid = program.tensors[2].id;
            pitched_ctx.abi.tensor_extents.insert(
                out_tid,
                vec![seismic_loop_ir::SymExpr::Const(64), seismic_loop_ir::SymExpr::Const(128)],
            );
            pitched_ctx.abi.tensor_strides.insert(
                out_tid,
                vec![seismic_loop_ir::SymExpr::Const(256), seismic_loop_ir::SymExpr::Const(1)],
            );
            let pitched_emitter =
                SpirvEmitter::new(SpirvTarget::vulkan_1_3_coop_mat(), "vk_nvfp4_pitched_err", pitched_ctx.direct_launch_abi());
            assert!(
                lower_scheduled_kernel(&pitched_emitter, kernel, &pitched_ctx).is_err(),
                "m93dsb #5: pitched output strides must be declined by rank-2-only pipeline"
            );

            let mut grouped_ctx = ctx.clone();
            let b_tid = program.tensors[1].id;
            grouped_ctx.abi.tensor_extents.insert(
                b_tid,
                vec![
                    seismic_loop_ir::SymExpr::Const(4),
                    seismic_loop_ir::SymExpr::Const(128),
                    seismic_loop_ir::SymExpr::Const(128),
                ],
            );
            let grouped_emitter =
                SpirvEmitter::new(SpirvTarget::vulkan_1_3_coop_mat(), "vk_nvfp4_grouped_err", grouped_ctx.direct_launch_abi());
            assert!(
                lower_scheduled_kernel(&grouped_emitter, kernel, &grouped_ctx).is_err(),
                "m93dsb #5: rank-3 grouped weight tensor must be declined by QuantizedRowReader / rank-2 pipeline"
            );
        }
    }
}

/// m93dsb #3 witness: single 16x16 tile with 2 subgroups (64 threads / 32) on Vulkan
/// INT8 coopmat must guard fragment load, OpCooperativeMatrixMulAddKHR, and scale-fold
/// on subgroup ownership (`warp_id < 1`) while keeping CTA barriers uniform, and must
/// pass `spirv-val --target-env vulkan1.3`.
#[test]
fn m93dsb_3_vulkan_int8_coopmat_single_tile_two_subgroups_guarded_and_valid() {
    use seismic_codegen::lower::QuantAccumulationAdmission;
    use seismic_lang::checked::{check_source, SourceFile, SourceSet};
    use seismic_lang::entry::ElementBindings;
    use seismic_lang::registry::dense;
    use seismic_lang::types::DType;
    use seismic_loop_ir::lift_entry;
    use seismic_operand::{
        BackendTarget, DecodePlacement, ExecutableOperandRecipe, MmaElem, MmaSpec, OperandFormat,
        OperandView, TargetCapabilities,
    };
    use seismic_schedule::{
        build_kernel_sync_protocol, derive_tile_pipeline_spec, DispatchGrid, ExecutionMapping,
        PlanBuilder, PlanOptimality, ResourceBudget, ResultEdge, ScheduledCoordinateMap,
        ScheduledGraph, ScheduledNode, ScheduledNodeKind, StepNode, TargetContext, ValueResidency,
    };

    const SRC: &str = "\
fn matmul_nvfp4_16[M, N, K](a: &tensor[M, K] T, b: &tensor[N, K] U, c: &mut tensor[M, N] V):
    parallel for row in 0..M:
        parallel for col in 0..N:
            let mut acc = f32(0.0)
            for k in 0..K:
                acc = fma(f32(a[row, k]), f32(b[col, k]), acc)
            c[row, col] = acc
";
    let module = check_source(SourceSet::new(vec![SourceFile {
        path: "matmul_nvfp4_16.seismic".into(),
        text: SRC.into(),
    }]))
    .expect("check matmul_nvfp4_16");
    let info = &module.entries()[0];
    let bindings = ElementBindings::new()
        .bind("T", dense(DType::F16))
        .bind(
            "U",
            OperandFormat::from_registry_name("gguf_nvfp4")
                .expect("gguf_nvfp4")
                .repr(),
        )
        .bind("V", dense(DType::F32));
    let entry = module.entry(info.id, &bindings).expect("instantiate");
    let program = lift_entry(&entry, AdmitContract::Standard);

    let coop_s8 = MmaSpec {
        m: 16,
        n: 16,
        k: 16,
        a: MmaElem::S8,
        b: MmaElem::S8,
        acc: MmaElem::S32,
        block_scaled: false,
    };
    let target = TargetContext {
        name: "vulkan-coopmat-2sg".to_string(),
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 16,
        max_smem_bytes_per_cta: 48 * 1024,
        max_smem_bytes_per_sm: 48 * 1024,
        max_regs_per_thread: 128,
        max_regs_per_sm: 65536,
        reg_alloc_granularity: 8,
        supported_subgroup_sizes: [32, 32],
        supported_mmas: vec![coop_s8],
        supports_in_dispatch_host_poll: false,
        supports_shared_u16: false,
        max_grid_dim: Some([65_535, 65_535, 65_535]),
    };
    let caps = TargetCapabilities {
        backend: BackendTarget::Vulkan {
            subgroup_size: 32,
            has_coop_mat: true,
            has_int8_coop_mat: true,
            has_int_dot: true,
            has_bf16: true,
        },
        batch_m: 16,
    };
    let a_recipe = ExecutableOperandRecipe::try_new(
        OperandFormat::from_registry_name("f16").unwrap(),
        OperandView::DirectNative(MmaElem::F16),
        None,
        DecodePlacement::InRegister,
        None,
        None,
        vec![],
        false,
    )
    .unwrap();
    let b_recipe = ExecutableOperandRecipe::try_new(
        OperandFormat::from_registry_name("gguf_nvfp4").unwrap(),
        OperandView::ExactSignedI8 { code_multiplier: 2 },
        None,
        DecodePlacement::SharedTile,
        Some(coop_s8),
        None,
        vec![],
        false,
    )
    .unwrap();
    let a_tid = program.tensors[0].id;
    let b_tid = program.tensors[1].id;
    let c_tid = program.tensors[2].id;
    let graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: program.work_domains.iter().map(|d| d.id).collect(),
            kind: ScheduledNodeKind::Contract {
                stmts: vec![],
                recipes: vec![(a_tid, a_recipe), (b_tid, b_recipe)],
                tile_m: 16,
                tile_n: 16,
                tile_k: 16,
                stages: 1,
                use_cp_async: false,
                streaming_loads: false,
                smem_swizzle: None,
            },
            mapping: ExecutionMapping::GpuSimt {
                cta_axes: [0, 1, 2],
                warp_axis: 0,
                lane_axis: 1,
            },
            outputs: vec![ResultEdge {
                val: seismic_loop_ir::ValId(0),
                residency: ValueResidency::Global(c_tid),
                consumers: vec![],
            }],
        }],
    };
    // Single 16x16 tile with 2 subgroups (64 threads / 32) => extra subgroup must be guarded!
    let tp = derive_tile_pipeline_spec(&graph, [64, 1, 1], &target, caps, None)
        .expect("single 16x16 tile with 2 subgroups fits in SMEM");
    assert_eq!(tp.tile_m, 16);
    assert_eq!(tp.tile_n, 16);
    let budget = ResourceBudget {
        smem_bytes: tp.smem_layout.total_bytes,
        regs_per_thread: 64,
        min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
    };
    let sync = build_kernel_sync_protocol(&graph, [64, 1, 1], budget, &target, Some(&tp), None);
    let mut builder = PlanBuilder::new(&program, target);
    builder
        .push_kernel_with_pipeline(
            graph,
            DispatchGrid::Direct([
                seismic_loop_ir::SymExpr::Const(1),
                seismic_loop_ir::SymExpr::Const(1),
                seismic_loop_ir::SymExpr::Const(1),
            ]),
            [64, 1, 1],
            budget,
            None,
            sync,
            None,
            ScheduledCoordinateMap {
                root_mode: seismic_schedule::RootExecutionMode::ParallelGrid,
                subgroup_size: 32,
                bindings: vec![],
                grid_stride_domains: Vec::new(),
            },
            Some(tp),
        )
        .expect("push 16x16 2-subgroup kernel");
    let artifact = builder
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish 16x16 2-subgroup artifact");
    let StepNode::Kernel(kernel) = &artifact.step_graph().nodes()[0] else {
        panic!("expected StepNode::Kernel");
    };
    let mut ctx = LoweringContext::default().with_program(&program);
    for (ord, decl) in program.tensors.iter().enumerate() {
        ctx.abi.tensor_ordinals.entry(decl.id).or_insert(ord);
    }
    ctx.abi.m_extent = Some(16);
    ctx.abi.n_extent = Some(16);
    ctx.abi.k_extent = Some(64);
    ctx.policy = ctx
        .policy
        .with_quant_accum_admission(QuantAccumulationAdmission::QuantizedActI8);
    let emitter = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3_coop_mat(),
        "vk_nvfp4_i8_16x16_2sg",
     ctx.direct_launch_abi(), );
    lower_scheduled_kernel(&emitter, kernel, &ctx)
        .expect("lower single 16x16 tile with 2 subgroups");
    let spv = emitter.finish();
    let insts = decode_spirv(&spv.words);
    let muladd_pos = insts
        .iter()
        .position(|i| i.opcode == 4459)
        .expect("must emit OpCooperativeMatrixMulAddKHR (4459)");
    // Verify there is an OpBranchConditional (250) guarding the fragment region before MulAdd.
    assert!(
        insts[..muladd_pos].iter().any(|i| i.opcode == 250),
        "m93dsb #3: single 16x16 tile with 2 subgroups must guard fragment work with OpBranchConditional"
    );
    validate_with_spirv_val(&spv);
}

/// Regression witness for `OnlineSoftmaxSplit` with `opt_online_softmax_fusion`'s
/// trailing all-`-inf` NaN finalizer (`if hi > lo: if m[h] == -inf { l[h] = NaN; acc[h,:] = NaN; }`)
/// and mutually-exclusive `scale < 0` fallback:
/// - Schedules `KV = 1` GQA decode on Vulkan (`Outer2dCtaCoop` -> `OnlineSoftmaxSplit`).
/// - Verifies `Partial` + `Merge` record `neg_inf_nan_finalizer_stmts` and `split0_only_stmts`.
/// - Verifies both `Partial` and `Merge` emit valid SPIR-V 1.6 (`spirv-val`).
/// - Executes `Partial` + `Merge` on `CpuSimd` interpreter across all 4 regimes:
///   1. Empty span (`hi = 0`, prefill) -> finite `0.0` (no NaN).
///   2. Short decode (`hi = 4 < split_count = 16`, finite scores) -> exact softmax parity (no NaN).
///   3. Mixed `-inf` on split 0 + finite on later split -> exact softmax parity (no NaN).
///   4. All-`-inf` scores on non-empty span (`hi = 4`) -> exact `NaN` propagation.
#[test]
fn online_softmax_split_neg_inf_finalizer_short_context_spirv_and_parity() {
    use std::collections::{HashMap, HashSet};
    use seismic_codegen::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    use seismic_codegen::lower::{
        lower_scheduled_kernel_with_scratch, LaunchScratchLayout,
    };
    use seismic_lang::checked::{check_source, SourceFile, SourceSet};
    use seismic_lang::entry::ElementBindings;
    use seismic_loop_ir::{lift_entry, TensorRole};
    use seismic_operand::{BackendTarget, TargetCapabilities};
    use seismic_schedule::{
        plan_program_scratch_workspace, plan_program_scratch_workspace_with_smem_cap,
        schedule_program_with_options, OnlineSoftmaxSplitRole, ScheduleProgramOptions,
    };

    let src = r#"
fn attn_update_inline[G, K, W](
    qt: &tensor[G, W] f32,
    kt: &tensor[K, W] f32,
    vt: &tensor[K, W] f32,
    m: &mut tensor[G] f32,
    l: &mut tensor[G] f32,
    acc: &mut tensor[G, W] f32,
    scale: f32):
    let mut s = tensor[G, K] f32
    for i in 0..G:
        for j in 0..K:
            let mut dot = 0.0
            for c in 0..W:
                dot = fma(qt[i, c], kt[j, c], dot)
            s[i, j] = dot
    let mut rowmax = tensor[G] f32
    for i in 0..G:
        let mut mx = -inf
        for j in 0..K:
            mx = max(mx, s[i, j])
        rowmax[i] = mx
    let mut m2 = tensor[G] f32
    for i in 0..G:
        m2[i] = max(m[i], rowmax[i] * scale)
    for i in 0..G:
        for j in 0..K:
            s[i, j] = exp(s[i, j] * scale - m2[i])
    let mut a = tensor[G] f32
    for i in 0..G:
        a[i] = exp(m[i] - m2[i])
    let mut rowsum = tensor[G] f32
    for i in 0..G:
        let mut sm = 0.0
        for j in 0..K:
            sm = sm + s[i, j]
        rowsum[i] = sm
    for i in 0..G:
        l[i] = fma(l[i], a[i], rowsum[i])
    for i in 0..G:
        for j in 0..W:
            acc[i, j] = acc[i, j] * a[i]
    for k in 0..K:
        for i in 0..G:
            for j in 0..W:
                acc[i, j] = fma(s[i, k], vt[k, j], acc[i, j])
    for i in 0..G:
        m[i] = m2[i]

fn gqa_kv1_split_decode[M, T](
    q: &tensor[M, 1, 2, 64] f32,
    k: &tensor[T, 1, 64] f32,
    v: &tensor[T, 1, 64] f32,
    span_hi: &tensor[M] i32,
    scale: f32) -> tensor[M, 1, 2, 64] f32:
    let mut out = tensor[M, 1, 2, 64] f32
    for row in 0..M:
        for kv_head in 0..1:
            let mut qt = tensor[2, 64] f32
            let mut m = tensor[2] f32
            let mut l = tensor[2] f32
            let mut acc = tensor[2, 64] f32
            for head in 0..2:
                m[head] = -inf
                l[head] = 0.0
                for col in 0..64:
                    qt[head, col] = q[row, kv_head, head, col]
                    acc[head, col] = 0.0
            for span in 0..1:
                let hi = span_hi[row]
                if hi > 0 and hi <= T:
                    attn_update_inline(qt, k[0 : hi, kv_head], v[0 : hi, kv_head], m, l, acc, scale)
            for head in 0..2:
                let denom = max(l[head], 1e-30)
                for col in 0..64:
                    out[row, kv_head, head, col] = acc[head, col] / denom
    return out
"#;
    let checked = check_source(SourceSet::new(vec![SourceFile {
        path: "gqa_kv1_split_decode.seismic".to_string(),
        text: src.to_string(),
    }]))
    .expect("check gqa_kv1_split_decode");
    let entry_info = checked
        .entries()
        .iter()
        .find(|e| e.name == "gqa_kv1_split_decode")
        .expect("find gqa_kv1_split_decode");
    let entry = checked
        .entry(entry_info.id, &ElementBindings::new())
        .expect("specialize gqa_kv1_split_decode");
    let program = lift_entry(&entry, AdmitContract::Standard);

    let target = TargetContext {
        name: "amd-rdna3-vulkan".to_string(),
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 16,
        max_smem_bytes_per_cta: 65536,
        max_smem_bytes_per_sm: 65536,
        max_regs_per_thread: 255,
        max_regs_per_sm: 65536,
        reg_alloc_granularity: 8,
        supported_subgroup_sizes: [32, 64],
        supported_mmas: vec![],
        supports_in_dispatch_host_poll: false,
        supports_shared_u16: true,
        max_grid_dim: None,
    };
    let caps = TargetCapabilities {
        backend: BackendTarget::Vulkan {
            subgroup_size: 32,
            has_coop_mat: false,
            has_int8_coop_mat: false,
            has_int_dot: true,
            has_bf16: true,
        },
        batch_m: 1,
    };
    let artifact = schedule_program_with_options(
        &program,
        &target,
        caps,
        &ScheduleProgramOptions {
            physics: seismic_schedule::TargetPhysics { num_sms: 40, ..seismic_schedule::TargetPhysics::reference_for_tests() },
            ..Default::default()
        },
    )
    .expect("schedule gqa_kv1_split_decode on Vulkan");

    let kernels: Vec<&ScheduledKernel> = artifact
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();
    assert_eq!(kernels.len(), 2, "KV=1 decode must split into Partial + Merge");
    let partial_spec = kernels[0]
        .online_softmax_split()
        .expect("k0 must be OnlineSoftmaxSplit Partial");
    let merge_spec = kernels[1]
        .online_softmax_split()
        .expect("k1 must be OnlineSoftmaxSplit Merge");
    assert_eq!(partial_spec.role, OnlineSoftmaxSplitRole::Partial);
    assert_eq!(merge_spec.role, OnlineSoftmaxSplitRole::Merge);
    assert!(
        !partial_spec.neg_inf_nan_finalizer_stmts.is_empty(),
        "Partial must classify opt_online_softmax_fusion's trailing -inf NaN finalizer"
    );
    assert!(
        !partial_spec.split0_only_stmts.is_empty(),
        "Partial must classify the mutually-exclusive scale < 0 fallback as split0-only"
    );

    let scratch_decls: Vec<_> = program
        .tensors
        .iter()
        .filter(|d| d.role == TensorRole::Scratch)
        .collect();
    let all_scratches: HashSet<TensorId> = scratch_decls.iter().map(|d| d.id).collect();
    let kernel_refs: Vec<(HashSet<ValId>, HashSet<TensorId>)> = kernels
        .iter()
        .map(|_| (HashSet::new(), all_scratches.clone()))
        .collect();
    let ws_plan = plan_program_scratch_workspace_with_smem_cap(
        &program,
        artifact.dag_scratch_plans(),
        &kernels,
        &scratch_decls,
        &HashSet::new(),
        &kernel_refs,
        target.max_smem_bytes_per_cta,
        true,
    )
    .expect("plan workspace");

    let mut ctx = LoweringContext::default().with_program(&program);
    let mut external_ord = 0usize;
    let mut ext_ordinals = HashMap::new();
    for decl in &program.tensors {
        if decl.role != TensorRole::Scratch {
            ctx.abi.tensor_ordinals.insert(decl.id, external_ord);
            ext_ordinals.insert(decl.id, external_ord);
            external_ord += 1;
        }
    }
    let ws_ord = external_ord;
    for alloc in &ws_plan.intra_stage_allocations {
        ctx.abi.tensor_ordinals.insert(alloc.tensor, ws_ord);
    }
    let mut param_word = 0usize;
    let mut scale_param_word = None;
    for param in &program.params {
        if let RegionParam::Scalar(val, _) = param {
            ctx.abi.param_words.insert(*val, param_word);
            scale_param_word = Some(param_word);
            param_word += 1;
        }
    }
    for decl in &program.tensors {
        if decl.role != TensorRole::Scratch {
            for (ax, ext) in decl.view.extents.iter().enumerate() {
                if matches!(ext, SymExpr::Extent { tensor, axis } if *tensor == decl.id && *axis == ax)
                {
                    ctx.abi.extent_params.insert((decl.id, ax), param_word);
                    param_word += 1;
                }
            }
        }
    }

    let build_layouts = |plans: &[seismic_schedule::DagScratchPlan],
                         ws: &seismic_schedule::ProgramScratchWorkspacePlan| {
        ws.launch_specs
            .iter()
            .enumerate()
            .map(|(k_idx, spec)| {
                LaunchScratchLayout::from_dag_scratch_plan(
                    &plans[spec.plan_index],
                    spec.local_launch_idx,
                    Some(ws_ord),
                    spec.global_arena_base.clone(),
                    spec.cta_privatization.clone(),
                )
                .expect("from_dag_scratch_plan")
                .with_intra_stage_allocations(&ws.intra_stage_allocations)
                .with_intra_stage_shared_allocations(k_idx, &ws.intra_stage_shared_allocations)
            })
            .collect::<Vec<_>>()
    };
    let vk_layouts = build_layouts(artifact.dag_scratch_plans(), &ws_plan);

    // 1. Validate SPIR-V 1.6 emission for both Partial and Merge kernels.
    for (idx, (k, lay)) in [(kernels[0], &vk_layouts[0]), (kernels[1], &vk_layouts[1])]
        .into_iter()
        .enumerate()
    {
        let emitter = SpirvEmitter::new(
            SpirvTarget::vulkan_1_3(),
            format!("gqa_kv1_split_k{idx}"),
         seismic_codegen::DirectLaunchAbi::new(16, 16), );
        lower_scheduled_kernel_with_scratch(&emitter, k, &ctx, Some(lay))
            .expect("lower split kernel to SPIR-V");
        let spv = emitter.finish();
        let _ = decode_spirv(&spv.words);
        validate_with_spirv_val(&spv);
    }

    // 2. Execute Partial + Merge through CpuSimd interpreter (1-thread-per-CTA split)
    //    for all 4 regimes (empty, short decode len < S, mixed -inf split 0, all -inf).
    let cpu_target = TargetContext {
        max_threads_per_cta: 4,
        supported_subgroup_sizes: [4, 4],
        ..target.clone()
    };
    let cpu_art = schedule_program_with_options(
        &program,
        &cpu_target,
        caps,
        &ScheduleProgramOptions {
            physics: seismic_schedule::TargetPhysics { num_sms: 40, ..seismic_schedule::TargetPhysics::reference_for_tests() },
            ..Default::default()
        },
    )
    .expect("schedule CPU interpreter split");
    let cpu_ks: Vec<&ScheduledKernel> = cpu_art
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();
    assert_eq!(cpu_ks.len(), 2);
    let cpu_ws = plan_program_scratch_workspace(
        &program,
        cpu_art.dag_scratch_plans(),
        &cpu_ks,
        &scratch_decls,
        &HashSet::new(),
        &kernel_refs,
    )
    .expect("plan cpu workspace");
    let cpu_layouts = build_layouts(cpu_art.dag_scratch_plans(), &cpu_ws);
    let cpu_p = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "partial");
    lower_scheduled_kernel_with_scratch(&cpu_p, cpu_ks[0], &ctx, Some(&cpu_layouts[0]))
        .expect("lower partial to CpuSimd");
    let cpu_m = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "merge");
    lower_scheduled_kernel_with_scratch(&cpu_m, cpu_ks[1], &ctx, Some(&cpu_layouts[1]))
        .expect("lower merge to CpuSimd");

    let out_tid = program
        .tensors
        .iter()
        .find(|d| d.role == TensorRole::Output)
        .expect("output tensor")
        .id;

    let run_case = |hi: i32, k_vals: &[f32]| -> Vec<f32> {
        let m_dim = 1usize;
        let t_dim = 8usize;
        let g_dim = 2usize;
        let w_dim = 64usize;
        let scale = 1.0f32 / (w_dim as f32).sqrt();

        let q_vals: Vec<f32> = (0..g_dim * w_dim)
            .map(|i| ((i as f32) * 0.031 - 0.5).sin() * 0.25)
            .collect();
        let v_vals: Vec<f32> = (0..t_dim * w_dim)
            .map(|i| ((i as f32) * 0.017 + 0.3).cos() * 0.5)
            .collect();

        let mut mem = CpuExecMemory::new();
        let to_bytes_f32 = |vs: &[f32]| -> Vec<u8> {
            vs.iter().flat_map(|x| x.to_le_bytes()).collect()
        };
        mem.set_bytes(ext_ordinals[&TensorId(0)], to_bytes_f32(&q_vals));
        mem.set_bytes(ext_ordinals[&TensorId(1)], to_bytes_f32(k_vals));
        mem.set_bytes(ext_ordinals[&TensorId(2)], to_bytes_f32(&v_vals));
        mem.set_bytes(ext_ordinals[&TensorId(3)], hi.to_le_bytes().to_vec());
        mem.set_bytes(ext_ordinals[&out_tid], vec![0u8; g_dim * w_dim * 4]);
        mem.set_bytes(ws_ord, vec![0u8; 256 * 1024]);

        let mut base_params = CpuExecParams::default();
        for (&(tid, ax), &w) in &ctx.abi.extent_params {
            let val = match (tid.0, ax) {
                (0, 0) | (3, 0) => m_dim as u32,
                (1, 0) | (2, 0) => t_dim as u32,
                _ if tid == out_tid && ax == 0 => m_dim as u32,
                _ => 1,
            };
            base_params.u32_params.insert(w, val);
        }
        base_params
            .f32_params
            .insert(scale_param_word.expect("scale param word"), scale);

        for s in 0..16u32 {
            let mut p = base_params.clone();
            p.ctaid = [0, 0, s];
            cpu_p.execute(&mut mem, &p).expect("execute partial CTA");
        }
        let mut pm = base_params;
        pm.ctaid = [0, 0, 0];
        cpu_m.execute(&mut mem, &pm).expect("execute merge CTA");

        let out_bytes = mem.bytes(ext_ordinals[&out_tid]).expect("out buffer");
        out_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };

    let t_dim = 8usize;
    let g_dim = 2usize;
    let w_dim = 64usize;
    let scale = 1.0f32 / (w_dim as f32).sqrt();
    let q_vals: Vec<f32> = (0..g_dim * w_dim)
        .map(|i| ((i as f32) * 0.031 - 0.5).sin() * 0.25)
        .collect();
    let v_vals: Vec<f32> = (0..t_dim * w_dim)
        .map(|i| ((i as f32) * 0.017 + 0.3).cos() * 0.5)
        .collect();
    let k_finite: Vec<f32> = (0..t_dim * w_dim)
        .map(|i| ((i as f32) * 0.023 + 0.1).sin() * 0.4)
        .collect();

    // Case 1: Empty span (hi = 0) -> all 0.0, zero NaNs.
    let out_empty = run_case(0, &k_finite);
    assert!(
        out_empty.iter().all(|&x| x == 0.0),
        "empty span must produce 0.0, got {:?}",
        &out_empty[..4]
    );

    // Case 2: Short decode (hi = 4 < split_count = 16) -> exact softmax parity, zero NaNs!
    let out_short = run_case(4, &k_finite);
    for h in 0..g_dim {
        let mut scores = [0.0f32; 4];
        let mut max_s = f32::NEG_INFINITY;
        for t in 0..4 {
            let mut dot = 0.0f32;
            for c in 0..w_dim {
                dot += q_vals[h * w_dim + c] * k_finite[t * w_dim + c];
            }
            scores[t] = dot * scale;
            max_s = max_s.max(scores[t]);
        }
        let exps: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
        let denom: f32 = exps.iter().sum();
        for c in 0..w_dim {
            let expected: f32 = (0..4)
                .map(|t| exps[t] * v_vals[t * w_dim + c])
                .sum::<f32>()
                / denom;
            let got = out_short[h * w_dim + c];
            assert!(
                got.is_finite() && (got - expected).abs() < 1e-5,
                "short decode mismatch at h={h}, c={c}: got={got}, expected={expected}"
            );
        }
    }

    // Case 3: Mixed `-inf` on split 0 (token 0) + finite on tokens 1..4 -> exact parity, zero NaNs!
    let same_sign_col = (0..w_dim)
        .find(|&c| q_vals[c] > 0.0 && q_vals[w_dim + c] > 0.0)
        .expect("col where both heads have positive q");
    let mut k_mixed_all = k_finite.clone();
    for c in 0..w_dim {
        k_mixed_all[c] = if c == same_sign_col {
            f32::NEG_INFINITY
        } else {
            0.0
        };
    }
    let out_mixed = run_case(4, &k_mixed_all);
    for h in 0..g_dim {
        let mut scores = [0.0f32; 3];
        let mut max_s = f32::NEG_INFINITY;
        for t in 1..4 {
            let mut dot = 0.0f32;
            for c in 0..w_dim {
                dot += q_vals[h * w_dim + c] * k_mixed_all[t * w_dim + c];
            }
            scores[t - 1] = dot * scale;
            max_s = max_s.max(scores[t - 1]);
        }
        let exps: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
        let denom: f32 = exps.iter().sum();
        for c in 0..w_dim {
            let expected: f32 = (1..4)
                .map(|t| exps[t - 1] * v_vals[t * w_dim + c])
                .sum::<f32>()
                / denom;
            let got = out_mixed[h * w_dim + c];
            assert!(
                got.is_finite() && (got - expected).abs() < 1e-5,
                "mixed -inf split 0 mismatch at h={h}, c={c}: got={got}, expected={expected}"
            );
        }
    }

    // Case 4: All 4 tokens have score `-inf` across all splits -> exact NaN propagation!
    let mut k_all_neg_inf = vec![0.0f32; t_dim * w_dim];
    for t in 0..4 {
        k_all_neg_inf[t * w_dim + same_sign_col] = f32::NEG_INFINITY;
    }
    let out_all_neg_inf = run_case(4, &k_all_neg_inf);
    assert!(
        out_all_neg_inf.iter().all(|x| x.is_nan()),
        "all -inf non-empty span must preserve exact NaN semantics, got {:?}",
        &out_all_neg_inf[..4]
    );
}
