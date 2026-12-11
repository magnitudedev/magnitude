//! Static ISA floor audit & optional `xcrun -sdk macosx metal -c` compile check
//! for `seismic-codegen` (`lower` + `msl`).
//!
//! Verifies that lowering real [`ScheduledKernel`]s through [`MslEmitter`]
//! (`Metal3_2` and `Metal4_0`) hits the exact Apple Silicon floor primitives:
//! - Standard `uint4` 128-bit coalesced device loads over hoisted
//!   `device const uint8_t*` bases + 32-bit `uint` inner-loop byte offsets.
//! - Packed `half2` / `bfloat2` FMA + portable `(val & mask) | magic` SWAR
//!   dequantization (`0x64006400` / `0x54005400` / `0x43004300`).
//! - `simd_shuffle_xor` / `simd_shuffle` subgroup reductions (zero threadgroup
//!   memory for `M = 1` decode).
//! - `simdgroup_matrix<float, 8, 8>` (`simdgroup_multiply_accumulate`) on
//!   Metal 3.2 and `mpp::tensor_ops::matmul2d` (`Apple10` NAX) on Metal 4.0,
//!   with ZERO undocumented `air.*` / `__metal_simdgroup_async_copy_2d` calls.
//! - Real 64-bit `volatile` device `ulong` load + fence (acquire) and
//!   fence + `volatile` device `ulong` store (release)
//!   plus signed `atomic_fetch_max/min_explicit` on `device atomic_int*`.
//! - Fail-closed `Err(...)` for CUDA-only `cp_async_*` and `cvt_e2m1x2_f16x2`.
//! - `16,384`-byte UMA page alignment enforcement.

use std::process::Command;

use seismic_codegen::lower::{lower_scheduled_kernel, LoweringContext};
use seismic_codegen::msl::{
    align_up_uma_page, check_uma_page_aligned, is_uma_page_aligned, MslEmitter, MslVersion,
    METAL_UMA_PAGE_ALIGN_BYTES,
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
    DecodePlacement, ExecutableOperandRecipe, GroupFold, LinearLayoutF2, MmaElem, MmaSpec,
    NarrowCode, OperandFormat, OperandView, PackedFloat,
};
use seismic_schedule::{
    DispatchGrid, ExecutionMapping, PartialMergeSpec, PlanBuilder, PlanOptimality, ResourceBudget,
    ResultEdge, ScheduledGraph, ScheduledKernel, ScheduledNode, ScheduledNodeKind, StepNode,
    TargetContext, ValueResidency,
};

fn metal_target(name: &str, mmas: Vec<MmaSpec>) -> TargetContext {
    TargetContext {
        name: name.to_string(),
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 16,
        max_smem_bytes_per_cta: 32 * 1024,
        max_smem_bytes_per_sm: 32 * 1024,
        max_regs_per_thread: 128,
        max_regs_per_sm: 65536,
        reg_alloc_granularity: 4,
        supported_subgroup_sizes: [32, 32],
        supported_mmas: mmas,
        supports_in_dispatch_host_poll: true,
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
    target_name: &str,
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
        source_hash: 0xA991_E320,
        params: vec![],
        tensors: vec![],
        body: empty_block,
        result: RegionValue::Tensor(TensorId(0)),
        use_edges: vec![],
        admit,
        work_domains,
    };
    let target = metal_target(target_name, mmas);
    let mut pb = PlanBuilder::new(&prog, target.clone());
    let has_mma = graph.nodes.iter().any(|n| {
        matches!(
            &n.kind,
            ScheduledNodeKind::Contract { recipes, .. }
                if recipes.iter().any(|(_, r)| r.mma().is_some())
        )
    });
    if has_mma {
        let is_metal4 = target_name.contains("4.0");
        let caps = seismic_operand::TargetCapabilities {
            backend: seismic_operand::BackendTarget::Metal {
                gpu_family: if is_metal4 { 10 } else { 9 },
                has_simdgroup_matrix: true,
                has_nax_int8: is_metal4,
                has_bf16: true,
            },
            batch_m: 32,
        };
        let tp = seismic_schedule::derive_tile_pipeline_spec(
            &graph,
            block,
            &target,
            caps,
            &seismic_schedule::TargetPhysics::reference_for_tests(),
        )
        .expect("derive Metal TilePipelineSpec for MMA test kernel");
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

fn assert_no_forbidden_metal_intrinsics(msl: &str) {
    assert!(
        !msl.contains("air."),
        "MSL must NEVER emit undocumented air.* intrinsics:\n{msl}"
    );
    assert!(
        !msl.contains("__metal_simdgroup_async_copy_2d"),
        "MSL must NEVER emit undocumented __metal_simdgroup_async_copy_2d:\n{msl}"
    );
}

fn compile_msl_if_xcrun_available(kernel_name: &str, msl: &str, version: MslVersion) {
    let probe = Command::new("xcrun")
        .args(["-sdk", "macosx", "metal", "--version"])
        .output();
    let xcrun_available = matches!(probe, Ok(ref out) if out.status.success());
    if xcrun_available {
        let tmp_dir = std::env::temp_dir();
        let metal_path = tmp_dir.join(format!("seismic_{kernel_name}.metal"));
        let air_path = tmp_dir.join(format!("seismic_{kernel_name}.air"));
        std::fs::write(&metal_path, msl).expect("write temp .metal file");

        let out = Command::new("xcrun")
            .args([
                "-sdk",
                "macosx",
                "metal",
                "-c",
                version.std_flag(),
                "-o",
                air_path.to_str().expect("utf8 air path"),
                metal_path.to_str().expect("utf8 metal path"),
            ])
            .output()
            .expect("invoke xcrun metal compiler");

        let _ = std::fs::remove_file(&metal_path);
        let _ = std::fs::remove_file(&air_path);

        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success(),
            "xcrun metal compilation failed for {kernel_name} ({}):\n--- stderr ---\n{stderr}\n--- msl ---\n{msl}",
            version.std_flag()
        );
        return;
    }

    // Fallback on macOS hosts without full Xcode (e.g. Apple Silicon runners that
    // ship Metal.framework / GPUCompiler.framework without `xcrun metal`): compile
    // live via `MTLCreateSystemDefaultDevice().makeLibrary(source:options:)`.
    #[cfg(target_os = "macos")]
    if version == MslVersion::Metal3_2 {
        let tmp_dir = std::env::temp_dir();
        let metal_path = tmp_dir.join(format!("seismic_{kernel_name}.metal"));
        std::fs::write(&metal_path, msl).expect("write temp .metal file");
        let swift_script = r#"
import Foundation
import Metal
guard let dev = MTLCreateSystemDefaultDevice() else {
    fputs("SKIP_NO_METAL_DEVICE\n", stderr)
    exit(0)
}
let path = CommandLine.arguments[1]
let src = try String(contentsOfFile: path, encoding: .utf8)
let opts = MTLCompileOptions()
opts.languageVersion = .version3_2
do {
    let _ = try dev.makeLibrary(source: src, options: opts)
} catch {
    fputs("\(error)\n", stderr)
    exit(1)
}
"#;
        let out = Command::new("swift")
            .args(["-e", swift_script, metal_path.to_str().expect("utf8 metal path")])
            .output();
        let _ = std::fs::remove_file(&metal_path);
        if let Ok(out) = out {
            let stderr = String::from_utf8_lossy(&out.stderr);
            if stderr.contains("SKIP_NO_METAL_DEVICE") {
                eprintln!(
                    "[skip] no Metal device available on host; emitted {} bytes for {kernel_name}",
                    msl.len()
                );
                return;
            }
            assert!(
                out.status.success(),
                "Metal.framework GPUCompiler failed for {kernel_name} ({}):\n--- stderr ---\n{stderr}\n--- msl ---\n{msl}",
                version.std_flag()
            );
            return;
        }
    }

    eprintln!(
        "[skip] xcrun -sdk macosx metal not available on host; emitted {} bytes for {kernel_name}",
        msl.len()
    );
}

#[test]
fn msl_swar_4bit_half2_and_bfloat2_decode_hits_uint4_fma_and_zero_threadgroup() {
    let f32_fmt = OperandFormat::from_registry_name("f32").expect("f32");

    // 1. 4-bit SWAR F16x2 decode with 0x64006400 magic bias.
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
                stmts: vec![StmtId(0)],
                recipes: vec![(TensorId(0), f16_recipe)],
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
    let f16_kernel = build_scheduled_kernel(
        "apple_m4",
        AdmitContract::Standard,
        vec![WorkDomainKind::Contraction],
        f16_graph.clone(),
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

    let e_f16 = MslEmitter::new(MslVersion::Metal3_2, "swar_4bit_half2_decode", ctx.direct_launch_abi());
    lower_scheduled_kernel(&e_f16, &f16_kernel, &ctx)
        .expect("F16x2 SWAR decode lowers cleanly on Metal 3.2");
    let msl_f16 = e_f16.finish();

    assert_no_forbidden_metal_intrinsics(&msl_f16);
    assert!(
        msl_f16.contains("[[max_total_threads_per_threadgroup(128)]]"),
        "missing max_total_threads_per_threadgroup:\n{msl_f16}"
    );
    assert!(
        msl_f16.contains("device const uint8_t* buf_0"),
        "weight buffer must be hoisted device const uint8_t*:\n{msl_f16}"
    );
    assert!(
        msl_f16.contains("device const uint8_t* buf_1"),
        "activation buffer must be hoisted device const uint8_t*:\n{msl_f16}"
    );
    assert!(
        msl_f16.contains("device uint8_t* buf_2"),
        "output buffer must be writable device uint8_t*:\n{msl_f16}"
    );
    assert!(
        msl_f16.contains("const uint4 v4_") && msl_f16.contains("reinterpret_cast<device const uint4*>"),
        "missing 128-bit uint4 coalesced device load:\n{msl_f16}"
    );
    assert!(
        msl_f16.contains("0x64006400u"),
        "missing 0x64006400 magic bias:\n{msl_f16}"
    );
    assert!(
        msl_f16.contains(" & ") && msl_f16.contains(") | "),
        "missing portable (val & mask) | magic SWAR unpack:\n{msl_f16}"
    );
    assert!(
        msl_f16.contains("const half2 h2_") && msl_f16.contains("fma(h2_"),
        "missing packed half2 FMA:\n{msl_f16}"
    );
    assert!(
        msl_f16.contains("smem_arena")
            && (msl_f16.contains("threadgroup_barrier(mem_flags::mem_threadgroup);")
                || msl_f16.contains(
                    "threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);"
                )),
        "block=128 (4 simdgroups) decode must emit cross-simdgroup reduction:\n{msl_f16}"
    );
    // Single-simdgroup decode (`block = [32, 1, 1]`) MUST emit zero threadgroup memory and zero barriers.
    let f16_w32_kernel = build_scheduled_kernel(
        "apple_m4",
        AdmitContract::Standard,
        vec![WorkDomainKind::Contraction],
        f16_graph,
        [32, 1, 1],
        budget,
        vec![],
    );
    let e_f16_w32 = MslEmitter::new(MslVersion::Metal3_2, "swar_4bit_half2_decode_w32", seismic_codegen::DirectLaunchAbi::new(16, 16));
    lower_scheduled_kernel(&e_f16_w32, &f16_w32_kernel, &ctx)
        .expect("single-simdgroup F16x2 SWAR decode lowers cleanly");
    let msl_f16_w32 = e_f16_w32.finish();
    assert!(
        !msl_f16_w32.contains("smem_arena") && !msl_f16_w32.contains("threadgroup_barrier"),
        "single-simdgroup M=1 decode must emit zero threadgroup memory:\n{msl_f16_w32}"
    );
    // Verify inner K loop uses 32-bit uint induction variable (zero 64-bit pointer increments).
    assert!(
        msl_f16.contains("for (uint u32_"),
        "missing 32-bit uint K loop:\n{msl_f16}"
    );
    compile_msl_if_xcrun_available("swar_4bit_half2_decode", &msl_f16, MslVersion::Metal3_2);

    // 2. 4-bit SWAR BF16x2 decode with 0x43004300 magic bias + byte permute.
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
                stmts: vec![StmtId(0)],
                recipes: vec![(TensorId(0), bf16_recipe)],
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
    let bf16_kernel = build_scheduled_kernel(
        "apple_m4",
        AdmitContract::Standard,
        vec![WorkDomainKind::Contraction],
        bf16_graph,
        [128, 1, 1],
        budget,
        vec![],
    );

    let e_bf16 = MslEmitter::new(MslVersion::Metal3_2, "swar_4bit_bfloat2_decode", seismic_codegen::DirectLaunchAbi::new(16, 16));
    lower_scheduled_kernel(&e_bf16, &bf16_kernel, &ctx)
        .expect("BF16x2 SWAR decode lowers cleanly on Metal 3.2");
    let msl_bf16 = e_bf16.finish();

    assert_no_forbidden_metal_intrinsics(&msl_bf16);
    assert!(
        msl_bf16.contains("0x43004300u"),
        "missing 0x43004300 magic bias:\n{msl_bf16}"
    );
    assert!(
        msl_bf16.contains("as_type<float>(")
            && msl_bf16.contains("fma(f32_")
            && msl_bf16.contains("0xFFFF0000u"),
        "missing BF16->F32 unpack and loop-carried fma accumulation:\n{msl_bf16}"
    );
    assert!(
        msl_bf16.contains("<< 16u"),
        "missing portable byte-permute shift/mask lowering:\n{msl_bf16}"
    );
    compile_msl_if_xcrun_available("swar_4bit_bfloat2_decode", &msl_bf16, MslVersion::Metal3_2);
}

#[test]
fn msl_simdgroup_matrix_8x8_prefill_on_metal32_and_nax_matmul2d_on_metal40() {
    let sg_mma = MmaSpec {
        m: 8,
        n: 8,
        k: 8,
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
        Some(sg_mma),
        None,
        vec![],
        false,
    )
    .expect("valid F16 8x8 MMA recipe");

    let graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                stmts: vec![StmtId(0)],
                recipes: vec![(TensorId(0), recipe.clone()), (TensorId(1), recipe)],
                tile_m: 8,
                tile_n: 8,
                tile_k: 8,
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
        "apple_m4",
        AdmitContract::Standard,
        vec![WorkDomainKind::Contraction],
        graph,
        [128, 1, 1],
        budget,
        vec![sg_mma],
    );
    let mut ctx = LoweringContext {
                      abi: seismic_codegen::lower::AbiLayout {
                          m_extent: Some(5),
                          // Odd M tail
        n_extent: Some(7),
                          // Odd N tail
        k_extent: Some(64),
                          tensor_ordinals: synthetic_tensor_ordinals(3),
                          ..seismic_codegen::lower::AbiLayout::default()
                      },
                      ..Default::default()
                  };
    ctx.abi.tensor_elem_bytes.insert(TensorId(2), 4);

    // 1. Metal 3.2 emits simdgroup_matrix<float, 8, 8> + simdgroup_multiply_accumulate.
    let m32 = MslEmitter::new(MslVersion::Metal3_2, "simdgroup_8x8_prefill", ctx.direct_launch_abi());
    lower_scheduled_kernel(&m32, &kernel, &ctx).expect("Metal 3.2 8x8 prefill lowers cleanly");
    let msl32 = m32.finish();

    assert_no_forbidden_metal_intrinsics(&msl32);
    assert!(
        msl32.contains("simdgroup_matrix<float, 8, 8>"),
        "missing simdgroup_matrix<float, 8, 8>:\n{msl32}"
    );
    assert!(
        msl32.contains("simdgroup_load("),
        "missing simdgroup_load:\n{msl32}"
    );
    assert!(
        msl32.contains("simdgroup_multiply_accumulate("),
        "missing simdgroup_multiply_accumulate:\n{msl32}"
    );
    assert!(
        msl32.contains("simdgroup_store("),
        "missing simdgroup_store:\n{msl32}"
    );
    assert!(
        msl32.contains("epi_r_") && msl32.contains("epi_c_"),
        "missing masked global tail bounds check:\n{msl32}"
    );
    compile_msl_if_xcrun_available("simdgroup_8x8_prefill", &msl32, MslVersion::Metal3_2);

    // 2. Metal 4.0 emits Apple10 NAX mpp::tensor_ops::matmul2d.
    let m40 = MslEmitter::new(MslVersion::Metal4_0, "nax_matmul2d_prefill", ctx.direct_launch_abi());
    lower_scheduled_kernel(&m40, &kernel, &ctx).expect("Metal 4.0 NAX prefill lowers cleanly");
    let msl40 = m40.finish();

    assert_no_forbidden_metal_intrinsics(&msl40);
    assert!(
        msl40.contains("#include <metal_tensor>"),
        "missing metal_tensor header:\n{msl40}"
    );
    assert!(
        msl40.contains("#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>"),
        "missing MetalPerformancePrimitives header:\n{msl40}"
    );
    assert!(
        msl40.contains("mpp::tensor_ops::matmul2d_descriptor(8, 8, 8"),
        "missing matmul2d_descriptor:\n{msl40}"
    );
    assert!(
        msl40.contains("mpp::tensor_ops::matmul2d<"),
        "missing mpp::tensor_ops::matmul2d:\n{msl40}"
    );
    assert!(
        msl40.contains(".run("),
        "missing NAX matmul2d .run():\n{msl40}"
    );
    assert!(
        msl40.contains(".store("),
        "missing NAX cooperative tensor .store():\n{msl40}"
    );
    assert!(
        !msl40.contains("mma_epilogue_stage"),
        "Metal 4.0 NAX mma_store_global_masked must not round-trip through TG-SRAM:\n{msl40}"
    );
    assert!(
        msl40.contains("is_valid_element(") && msl40.contains("get_multidimensional_index("),
        "Metal 4.0 NAX masked store must use register-resident cooperative_tensor coordinates:\n{msl40}"
    );
}

#[test]
fn msl_mma_store_shared_to_ld_shared_f32_attention_transition() {
    let sg_mma = MmaSpec {
        m: 8,
        n: 8,
        k: 8,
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
        Some(sg_mma),
        None,
        vec![],
        false,
    )
    .expect("valid F16 8x8 MMA recipe");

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
                    tile_m: 8,
                    tile_n: 8,
                    tile_k: 8,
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
        "apple_m4",
        AdmitContract::Standard,
        vec![WorkDomainKind::Contraction, WorkDomainKind::AssociativeReduce],
        graph,
        [128, 1, 1],
        budget,
        vec![sg_mma],
    );

    let ctx = LoweringContext {
                  abi: seismic_codegen::lower::AbiLayout {
                      m_extent: Some(8),
                      n_extent: Some(8),
                      k_extent: Some(8),
                      tensor_ordinals: synthetic_tensor_ordinals(3),
                      ..seismic_codegen::lower::AbiLayout::default()
                  },
                  ..Default::default()
              };
    let emitter = MslEmitter::new(MslVersion::Metal3_2, "mma_shared_attention_transition", ctx.direct_launch_abi());
    lower_scheduled_kernel(&emitter, &kernel, &ctx)
        .expect("MMA -> shared -> PartitionedReduce lowers cleanly on Metal 3.2");
    let msl = emitter.finish();

    assert_no_forbidden_metal_intrinsics(&msl);
    assert!(
        msl.contains("simdgroup_multiply_accumulate("),
        "missing simdgroup_multiply_accumulate:\n{msl}"
    );
    assert!(
        msl.contains("simdgroup_store(") && msl.contains("reinterpret_cast<threadgroup float*>"),
        "missing mma_store_shared:\n{msl}"
    );
    assert!(
        msl.contains("threadgroup_barrier(mem_flags::mem_threadgroup);")
            || msl.contains(
                "threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);"
            ),
        "missing threadgroup barrier between MMA store and reduce load:\n{msl}"
    );
    assert!(
        msl.contains("reinterpret_cast<threadgroup const float*>"),
        "missing ld_shared_f32 in PartitionedReduce:\n{msl}"
    );
    assert!(
        msl.contains("fmax("),
        "missing generic combine_block fmax:\n{msl}"
    );
    compile_msl_if_xcrun_available("mma_shared_attention_transition", &msl, MslVersion::Metal3_2);
}

#[test]
fn msl_while_acquire_poll_loop_and_structured_if_guarded_load() {
    // 1. Host-device 64-bit acquire poll loop: while (atomic_load_acquire_u64(slot[0]) == 0) {}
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
                scope: SyncScope::Device,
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

    // 2. Structured If with guarded Load (must remain INSIDE branch, never hoisted).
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

    // 3. Explicit Fma vs separate mul + add.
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
    let budget = ResourceBudget {
        regs_per_thread: 32,
        smem_bytes: 0,
        min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
    };
    let kernel = build_scheduled_kernel(
        "apple_m4",
        AdmitContract::Standard,
        vec![WorkDomainKind::ControlLoop],
        graph,
        [64, 1, 1],
        budget,
        vec![],
    );

    let emitter = MslEmitter::new(MslVersion::Metal3_2, "poll_and_guarded_load", seismic_codegen::DirectLaunchAbi::new(16, 16));
    let mut ctx = LoweringContext::default();
    ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
    ctx.abi.tensor_ordinals.insert(TensorId(1), 1);
    ctx.abi.tensor_elem_bytes.insert(TensorId(0), 8);
    ctx.abi.tensor_elem_bytes.insert(TensorId(1), 4);
    ctx.abi.param_words.insert(ValId(2), 0);
    lower_scheduled_kernel(&emitter, &kernel, &ctx)
        .expect("poll loop + structured if lowers cleanly on Metal 3.2");
    let msl = emitter.finish();

    assert_no_forbidden_metal_intrinsics(&msl);

    // 64-bit acquire load sits inside `while (true) {` before `if (!pred_`.
    let w_pos = msl.find("while (true) {").expect("while loop present");
    let brk_pos = msl.find("{ break; }").expect("while break present");
    let cond_slice = &msl[w_pos..brk_pos];
    assert!(
        cond_slice.contains("*reinterpret_cast<const volatile coherent(device) device ulong*>(")
            && cond_slice.contains(
                "atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);"
            )
            && !cond_slice.contains("atomic_ulong"),
        "expected MSL 3.2 64-bit volatile coherent(device) ulong acquire load + seq_cst device fence inside while loop:\n{cond_slice}"
    );
    assert!(
        msl.contains("coherent(device) device uint8_t*"),
        "expected coherent(device) buffer qualification for device-scope atomic:\n{msl}"
    );

    // Guarded float load sits strictly AFTER `if (pred_` (never hoisted above!).
    let if_pos = msl[brk_pos..].find("if (pred_").expect("structured if present") + brk_pos;
    let load_pos = msl
        .find("reinterpret_cast<device const float*>")
        .expect("guarded load present");
    assert!(
        load_pos > if_pos,
        "guarded load MUST NOT be hoisted above structured if branch:\n{msl}"
    );

    assert!(msl.contains("fma(f32_"), "missing explicit fma:\n{msl}");
    compile_msl_if_xcrun_available("poll_and_guarded_load", &msl, MslVersion::Metal3_2);
}

#[test]
fn msl_fails_closed_on_cp_async_and_cvt_e2m1x2() {
    // 1. cp_async must fail closed on both Metal 3.2 and Metal 4.0.
    let sg_mma = MmaSpec {
        m: 8,
        n: 8,
        k: 8,
        a: MmaElem::F16,
        b: MmaElem::F16,
        acc: MmaElem::F32,
        block_scaled: false,
    };
    let f16_fmt = OperandFormat::from_registry_name("f16").expect("f16");
    let mma_recipe = ExecutableOperandRecipe::try_new(
        f16_fmt,
        OperandView::DirectNative(MmaElem::F16),
        None,
        DecodePlacement::SharedTile,
        Some(sg_mma),
        None,
        vec![],
        false,
    )
    .expect("valid F16 MMA recipe");
    let cp_graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                stmts: vec![StmtId(0)],
                recipes: vec![(TensorId(0), mma_recipe.clone()), (TensorId(1), mma_recipe)],
                tile_m: 8,
                tile_n: 8,
                tile_k: 8,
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
    let cp_kernel = build_scheduled_kernel(
        "apple_m4",
        AdmitContract::Standard,
        vec![WorkDomainKind::Contraction],
        cp_graph,
        [128, 1, 1],
        budget,
        vec![sg_mma],
    );

    let mut cp_ctx = LoweringContext {
                         abi: seismic_codegen::lower::AbiLayout {
                             m_extent: Some(8),
                             n_extent: Some(8),
                             k_extent: Some(8),
                             tensor_ordinals: synthetic_tensor_ordinals(3),
                             ..seismic_codegen::lower::AbiLayout::default()
                         },
                         ..Default::default()
                     };
    cp_ctx.abi.tensor_elem_bytes.insert(TensorId(2), 4);
    cp_ctx.abi.tensor_origin_aligned_16b.insert(TensorId(0));
    cp_ctx.abi.tensor_origin_aligned_16b.insert(TensorId(1));
    for ver in [MslVersion::Metal3_2, MslVersion::Metal4_0] {
        let emitter = MslEmitter::new(ver, "cp_async_must_fail", cp_ctx.direct_launch_abi());
        let err = lower_scheduled_kernel(&emitter, &cp_kernel, &cp_ctx)
            .expect_err("cp_async must fail closed on Metal");
        assert!(
            err.contains("cp_async"),
            "unexpected cp_async error on {ver:?}: {err}"
        );
    }

    // 2. cvt_e2m1x2_f16x2 (Blackwell native E2M1 unpack) must fail closed on Metal.
    let nvfp4_fmt = OperandFormat::from_registry_name("gguf_nvfp4").expect("gguf_nvfp4");
    let nvfp4_recipe = ExecutableOperandRecipe::try_new(
        nvfp4_fmt,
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
    let e2m1_graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                stmts: vec![StmtId(0)],
                recipes: vec![(TensorId(0), nvfp4_recipe)],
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
    let e2m1_kernel = build_scheduled_kernel(
        "apple_m4",
        AdmitContract::Standard,
        vec![WorkDomainKind::Contraction],
        e2m1_graph,
        [128, 1, 1],
        ResourceBudget {
            regs_per_thread: 64,
            smem_bytes: 0,
            min_ctas_per_sm: 2,
            required_subgroup_size: Some(32),
        },
        vec![],
    );

    let emitter = MslEmitter::new(MslVersion::Metal3_2, "e2m1_swar_metal", seismic_codegen::DirectLaunchAbi::new(16, 16));
    lower_scheduled_kernel(&emitter, &e2m1_kernel, &cp_ctx)
        .expect("NVFP4 E2M1 contraction lowers via branchless SWAR F16 decode on Metal");
    let e2m1_msl = emitter.finish();
    assert_no_forbidden_metal_intrinsics(&e2m1_msl);
    assert!(
        e2m1_msl.contains("0x3F000000u")
            || e2m1_msl.contains("0x00003800u")
            || e2m1_msl.contains("seismic_e2m1_f32_lut[")
            || e2m1_msl.contains("seismic_e2m1_f16_lut["),
        "expected SWAR or constant-LUT E2M1 decode in Metal MSL:\n{e2m1_msl}"
    );
    compile_msl_if_xcrun_available("e2m1_swar_metal", &e2m1_msl, MslVersion::Metal3_2);

    // Direct fail-closed checks for Blackwell-only cvt_e2m1x2_f16x2, cp_async_*, and dp4a_s32.
    let direct = MslEmitter::new(MslVersion::Metal3_2, "direct_fail_closed", seismic_codegen::DirectLaunchAbi::new(16, 16));
    let u = direct.const_u32(1);
    let s = direct.const_s32(0);
    let e2m1_err = direct
        .cvt_e2m1x2_f16x2(u, 0)
        .expect_err("direct cvt_e2m1x2_f16x2 must fail closed on Metal");
    assert!(
        e2m1_err.contains("cvt_e2m1x2_f16x2"),
        "unexpected e2m1 error: {e2m1_err}"
    );
    assert!(direct.cp_async_commit().is_err());
    assert!(direct.cp_async_wait_group(0).is_err());
    assert!(direct.dp4a_s32(u, u, s).is_err());
}

#[test]
fn msl_atomics_simd_shuffles_and_16k_uma_page_alignment() {
    let e = MslEmitter::new(MslVersion::Metal3_2, "msl_primitives_audit", seismic_codegen::DirectLaunchAbi::new(16, 16));
    let base = e.load_buf_base(0);
    let off = e.const_u32(0);
    let val_u64 = e.const_u64(42);

    e.store_release_u64(MemScope::Device, base, off, val_u64)
        .expect("store_release_u64");
    let _ = e
        .load_acquire_u64(MemScope::Device, base, off)
        .expect("load_acquire_u64");

    let val_u32 = e.const_u32(7);
    let _ = e
        .atomic_rmw_u32(AtomicRmw::MaxS32, MemScope::Workgroup, base, off, val_u32, None)
        .expect("MaxS32");
    let _ = e
        .atomic_rmw_u32(AtomicRmw::MinS32, MemScope::Device, base, off, val_u32, None)
        .expect("MinS32");
    let _ = e
        .atomic_rmw_u32(AtomicRmw::AddU32, MemScope::Device, base, off, val_u32, None)
        .expect("AddU32");
    let _ = e
        .atomic_rmw_u32(AtomicRmw::ExchU32, MemScope::Device, base, off, val_u32, None)
        .expect("ExchU32");
    let _ = e
        .atomic_rmw_u32(AtomicRmw::MaxU32, MemScope::Device, base, off, val_u32, None)
        .expect("MaxU32");
    let _ = e
        .atomic_rmw_u32(AtomicRmw::MinU32, MemScope::Device, base, off, val_u32, None)
        .expect("MinU32");
    let _ = e
        .atomic_rmw_u32(AtomicRmw::CasU32, MemScope::Device, base, off, val_u32, Some(val_u32))
        .expect("CasU32");
    let wg_base = e.load_buf_base(1);
    let wg_loaded = e
        .load_acquire_u64(MemScope::Workgroup, wg_base, off)
        .expect("workgroup load_acquire_u64");
    e.store_release_u64(MemScope::Workgroup, wg_base, off, wg_loaded)
        .expect("workgroup store_release_u64");

    // MemScope::System emits coherent(system) + Metal AIR scope 3 (matching streaming/control.h).
    let sys_base = e.load_buf_base(2);
    let sys_loaded = e
        .load_acquire_u64(MemScope::System, sys_base, off)
        .expect("system load_acquire_u64");
    e.store_release_u64(MemScope::System, sys_base, off, sys_loaded)
        .expect("system store_release_u64");
    let _ = e
        .atomic_rmw_u32(AtomicRmw::MinS32, MemScope::System, sys_base, off, val_u32, None)
        .expect("system MinS32");

    let x = e.const_f32(1.0);
    let bfly = e.shfl_bfly_f32(x, 16);
    let idx = e.shfl_idx_f32(bfly, e.const_u32(0));
    e.st_global_f32(base, off, idx);

    let msl = e.finish();
    assert_no_forbidden_metal_intrinsics(&msl);
    assert!(
        !msl.contains("atomic_ulong"),
        "MSL 3.2 rejects atomic_load/store_explicit on atomic_ulong:\n{msl}"
    );
    assert!(
        msl.contains("#pragma METAL internals : enable"),
        "missing METAL internals pragma for coherent(device)/coherent(system) + seq_cst:\n{msl}"
    );
    assert!(
        msl.contains("coherent(device) device uint8_t* buf_0"),
        "missing coherent(device) buffer qualification for device-scope atomics:\n{msl}"
    );
    assert!(
        msl.contains("coherent(system) device uint8_t* buf_2"),
        "missing coherent(system) buffer qualification for system-scope atomics:\n{msl}"
    );
    assert!(
        msl.contains("*reinterpret_cast<volatile coherent(device) device ulong*>(")
            && msl.contains(
                "atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);"
            ),
        "missing MSL 3.2 64-bit volatile coherent(device) ulong release store + seq_cst device fence:\n{msl}"
    );
    assert!(
        msl.contains("*reinterpret_cast<const volatile coherent(device) device ulong*>("),
        "missing MSL 3.2 64-bit volatile coherent(device) ulong acquire load:\n{msl}"
    );
    assert!(
        msl.contains("*reinterpret_cast<const volatile coherent(system) device ulong*>(")
            && msl.contains("*reinterpret_cast<volatile coherent(system) device ulong*>(")
            && msl.contains(
                "atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, static_cast<thread_scope>(3));"
            ),
        "missing MSL 3.2 64-bit volatile coherent(system) ulong acquire/release + AIR scope 3 seq_cst fence:\n{msl}"
    );
    assert!(
        msl.contains("*reinterpret_cast<const volatile device ulong*>(")
            && msl.contains("*reinterpret_cast<volatile device ulong*>(")
            && msl.contains(
                "atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_threadgroup);"
            ),
        "missing MSL 3.2 64-bit workgroup-scope volatile ulong acquire/release + seq_cst threadgroup fence:\n{msl}"
    );
    assert!(
        msl.contains("while (!atomic_compare_exchange_weak_explicit("),
        "missing strong-CAS retry loop for AtomicRmw::CasU32:\n{msl}"
    );
    assert!(
        msl.contains("atomic_fetch_max_explicit(reinterpret_cast<device atomic_int*>("),
        "missing signed atomic_int fetch_max:\n{msl}"
    );
    assert!(
        msl.contains("atomic_fetch_min_explicit(reinterpret_cast<device atomic_int*>("),
        "missing signed atomic_int fetch_min:\n{msl}"
    );
    assert!(
        msl.contains("simd_shuffle_xor("),
        "missing simd_shuffle_xor:\n{msl}"
    );
    assert!(
        msl.contains("simd_shuffle("),
        "missing simd_shuffle:\n{msl}"
    );
    compile_msl_if_xcrun_available("msl_primitives_audit", &msl, MslVersion::Metal3_2);

    // 16,384-byte UMA page alignment enforcement helpers.
    assert_eq!(METAL_UMA_PAGE_ALIGN_BYTES, 16_384);
    assert_eq!(align_up_uma_page(0), 0);
    assert_eq!(align_up_uma_page(1), 16_384);
    assert_eq!(align_up_uma_page(16_384), 16_384);
    assert_eq!(align_up_uma_page(16_385), 32_768);
    assert!(is_uma_page_aligned(0x10000));
    assert!(!is_uma_page_aligned(0x10004));
    assert!(check_uma_page_aligned(0x4000, 16_384).is_ok());
    assert!(check_uma_page_aligned(0x4001, 16_384).is_err());
    assert!(check_uma_page_aligned(0x4000, 4096).is_err());
    assert!(check_uma_page_aligned(0x4000, 0).is_err());
}

#[test]
fn msl_swar_4bit_decode_uses_4_accumulators_and_pipelined_uint4_loads() {
    let fmt = OperandFormat::from_registry_name("f32").expect("f32");
    let recipe = ExecutableOperandRecipe::try_new(
        fmt,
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
    .expect("SWAR F16x2 recipe");

    let graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                stmts: vec![StmtId(0)],
                recipes: vec![(TensorId(0), recipe)],
                tile_m: 1,
                tile_n: 32,
                tile_k: 4096,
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
        regs_per_thread: 48,
        smem_bytes: 0,
        min_ctas_per_sm: 2,
        required_subgroup_size: Some(32),
    };
    let kernel = build_scheduled_kernel(
        "apple9_m4",
        AdmitContract::Standard,
        vec![WorkDomainKind::Contraction],
        graph,
        [128, 1, 1],
        budget,
        vec![],
    );

    let e = MslEmitter::new(MslVersion::Metal3_2, "msl_swar_pipelined_4acc", seismic_codegen::DirectLaunchAbi::new(16, 16));
    lower_scheduled_kernel(
        &e,
        &kernel,
        &LoweringContext {
             abi: seismic_codegen::lower::AbiLayout {
                 k_extent: Some(4096),
                 tensor_ordinals: synthetic_tensor_ordinals(3),
                 ..seismic_codegen::lower::AbiLayout::default()
             },
             ..Default::default()
         },
    )
    .expect("pipelined SWAR lowers to MSL");
    let msl = e.finish();

    assert_no_forbidden_metal_intrinsics(&msl);
    // Software-pipelined 2-packet main loop emits >= 4 uint4 loads + 4 independent half2 accumulators.
    assert!(
        msl.matches("reinterpret_cast<device const uint4*>(").count() >= 4,
        "expected >= 4 pipelined uint4 loads in MSL:\n{msl}"
    );
    assert!(
        msl.matches("fma(").count() >= 8,
        "expected >= 8 packed half2 FMAs across 4 independent accumulators:\n{msl}"
    );
    assert!(
        msl.contains("simd_shuffle_xor("),
        "expected subgroup butterfly reduction in SWAR decode:\n{msl}"
    );
    compile_msl_if_xcrun_available("msl_swar_pipelined_4acc", &msl, MslVersion::Metal3_2);
}

#[test]
fn msl_nested_block_ssa_values_hoist_to_function_scope_and_compile() {
    let e = MslEmitter::new(MslVersion::Metal3_2, "msl_nested_scope_hoist", seismic_codegen::DirectLaunchAbi::new(16, 16));
    let out_base = e.load_buf_base(0);
    let cond_in = e.load_param_u32(0);
    let x_in = e.load_param_f32(1);
    let zero_u = e.const_u32(0);
    let pred = e.cmp_u32(seismic_codegen::SimtCmp::Ne, cond_in, zero_u);

    // Emit SSA values inside nested `if_else` and `for_loop_u32` blocks, then
    // reference them AFTER the nested blocks close (regression for Q4_0 linear
    // `use of undeclared identifier` under Apple Metal compiler).
    let mut escaped_f32 = None;
    e.if_else(
        pred,
        |b| {
            let l = b.log_f32(x_in);
            let c = b.cos_f32(l);
            let s = b.sin_f32(l);
            let sum = b.add_f32(c, s);
            escaped_f32 = Some(sum);
            Ok(())
        },
        |_| Ok(()),
    )
    .expect("if_else succeeds");

    let mut escaped_u32 = None;
    e.for_loop_u32(zero_u, e.const_u32(2), e.const_u32(1), None, |b, iv| {
        let neg = b.not_u32(iv);
        let mn = b.min_i32(neg, b.const_u32(5));
        let mx = b.max_i32(mn, b.const_u32((-10i32) as u32));
        escaped_u32 = Some(mx);
        Ok(())
    })
    .expect("for_loop succeeds");

    let q64 = e.div_u64(e.const_u64(100), e.const_u64(7));
    let r64 = e.rem_u64(q64, e.const_u64(5));
    let r32 = e.cvt_u64_to_u32(r64);

    e.st_global_f32(out_base, zero_u, escaped_f32.unwrap());
    e.st_global_u32(
        out_base,
        e.const_u32(4),
        e.add_u32(escaped_u32.unwrap(), r32),
    );

    let msl = e.finish();
    assert!(msl.contains("metal::log("));
    assert!(msl.contains("metal::cos("));
    assert!(msl.contains("metal::sin("));
    assert!(msl.contains("~u32_"));
    compile_msl_if_xcrun_available("msl_nested_scope_hoist", &msl, MslVersion::Metal3_2);
}

#[test]
fn msl_runtime_direct_launch_emits_exact_abi_and_compiles() {
    let abi = seismic_codegen::DirectLaunchAbi {
        buffer_count: 3,
        word_count: 4,
    };
    let e = MslEmitter::new(MslVersion::Metal3_2, "msl_runtime_abi_kernel", abi);
    assert_eq!(e.abi(), abi);

    // Load buffers out of ABI order (and leave buf_1 untouched) to verify
    // buf_0..buf_{N-1} bind directly at [[buffer(0)]]..[[buffer(N-1)]].
    let b2 = e.load_buf_base(2);
    let b0 = e.load_buf_base(0);
    let w0_u32 = e.load_param_u32(0);
    let w1_u64 = e.load_param_u64(1);
    let w3_f32 = e.load_param_f32(3);
    let tid = e.tid_x();

    let off_in = e.add_u32(w0_u32, tid);
    let x = e.ld_global_f32(b0, off_in);
    let sum = e.add_f32(x, w3_f32);
    let off_out = e.cvt_u64_to_u32(w1_u64);
    e.st_global_f32(b2, off_out, sum);

    let msl = e.finish();
    let expected_sig = concat!(
        "kernel void msl_runtime_abi_kernel(\n",
        "    device const uint8_t* buf_0 [[buffer(0)]],\n",
        "    device const uint8_t* buf_1 [[buffer(1)]],\n",
        "    device uint8_t* buf_2 [[buffer(2)]],\n",
        "    constant const ulong* seismic_words [[buffer(3)]],\n",
        "    uint tid_x [[thread_index_in_threadgroup]]\n",
        ") {\n",
    );
    assert!(
        msl.contains(expected_sig),
        "expected exact Metal DirectLaunch signature:\n{expected_sig}\ngot:\n{msl}"
    );
    for required in [
        "const uint u32_0 = (uint)seismic_words[0];",
        "const ulong u64_0 = seismic_words[1];",
        "const float f32_0 = as_type<float>((uint)seismic_words[3]);",
    ] {
        assert!(
            msl.contains(required),
            "MSL RuntimeDirectLaunch missing `{required}`:\n{msl}"
        );
    }
    for forbidden in ["param_u32_", "param_u64_", "param_f32_"] {
        assert!(
            !msl.contains(forbidden),
            "MSL RuntimeDirectLaunch must not emit standalone `{forbidden}`:\n{msl}"
        );
    }
    compile_msl_if_xcrun_available("msl_runtime_abi_kernel", &msl, MslVersion::Metal3_2);

    // word_count == 0 omits seismic_words from the kernel signature.
    let e0 = MslEmitter::new(
        MslVersion::Metal3_2,
        "msl_runtime_abi_zero_words",
        seismic_codegen::DirectLaunchAbi {
            buffer_count: 2,
            word_count: 0,
        },
     );
    let src = e0.load_buf_base(0);
    let dst = e0.load_buf_base(1);
    let zero = e0.const_u32(0);
    let v = e0.ld_global_f32(src, zero);
    e0.st_global_f32(dst, zero, v);
    let msl0 = e0.finish();
    let expected_sig0 = concat!(
        "kernel void msl_runtime_abi_zero_words(\n",
        "    device const uint8_t* buf_0 [[buffer(0)]],\n",
        "    device uint8_t* buf_1 [[buffer(1)]]\n",
        ") {\n",
    );
    assert!(
        msl0.contains(expected_sig0),
        "expected zero-word Metal DirectLaunch signature:\n{expected_sig0}\ngot:\n{msl0}"
    );
    assert!(
        !msl0.contains("seismic_words"),
        "zero-word Metal DirectLaunch must not declare seismic_words:\n{msl0}"
    );
    compile_msl_if_xcrun_available("msl_runtime_abi_zero_words", &msl0, MslVersion::Metal3_2);
}

#[test]
#[should_panic(expected = "load_buf_base(2) out of bounds")]
fn msl_runtime_direct_launch_panics_on_oob_buffer_ordinal() {
    let e = MslEmitter::new(
        MslVersion::Metal3_2,
        "msl_oob_buf",
        seismic_codegen::DirectLaunchAbi {
            buffer_count: 2,
            word_count: 4,
        },
     );
    let _ = e.load_buf_base(2);
}

#[test]
#[should_panic(expected = "load_param_u32(2) out of bounds")]
fn msl_runtime_direct_launch_panics_on_oob_word_u32() {
    let e = MslEmitter::new(
        MslVersion::Metal3_2,
        "msl_oob_u32",
        seismic_codegen::DirectLaunchAbi {
            buffer_count: 2,
            word_count: 2,
        },
     );
    let _ = e.load_param_u32(2);
}

#[test]
#[should_panic(expected = "load_param_u64(0) out of bounds")]
fn msl_runtime_direct_launch_panics_on_oob_word_u64_when_zero_words() {
    let e = MslEmitter::new(
        MslVersion::Metal3_2,
        "msl_oob_u64",
        seismic_codegen::DirectLaunchAbi {
            buffer_count: 1,
            word_count: 0,
        },
     );
    let _ = e.load_param_u64(0);
}

#[test]
#[should_panic(expected = "load_param_f32(3) out of bounds")]
fn msl_runtime_direct_launch_panics_on_oob_word_f32() {
    let e = MslEmitter::new(
        MslVersion::Metal3_2,
        "msl_oob_f32",
        seismic_codegen::DirectLaunchAbi {
            buffer_count: 1,
            word_count: 3,
        },
     );
    let _ = e.load_param_f32(3);
}

#[test]
fn msl_metal4_nax_and_metal32_simdgroup_prefill_strictly_through_lower_scheduled_kernel() {
    let make_prefill_kernel = |target: &str,
                               elem_name: &str,
                               elem: MmaElem,
                               spec: MmaSpec,
                               tile_m: u32,
                               tile_n: u32,
                               tile_k: u32,
                               block_threads: u32| {
        let fmt = OperandFormat::from_registry_name(elem_name).expect("valid operand format");
        let recipe = ExecutableOperandRecipe::try_new(
            fmt,
            OperandView::DirectNative(elem),
            None,
            DecodePlacement::SharedTile,
            Some(spec),
            None,
            vec![],
            false,
        )
        .expect("valid DirectNative MMA recipe");
        let graph = ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::Contract {
                    stmts: vec![StmtId(0)],
                    recipes: vec![(TensorId(0), recipe.clone()), (TensorId(1), recipe)],
                    tile_m,
                    tile_n,
                    tile_k,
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
        build_scheduled_kernel(
            target,
            AdmitContract::Standard,
            vec![WorkDomainKind::Contraction],
            graph,
            [block_threads, 1, 1],
            budget,
            vec![spec],
        )
    };

    let mut elem_bytes = std::collections::HashMap::new();
    elem_bytes.insert(TensorId(0), 2);
    elem_bytes.insert(TensorId(1), 2);
    elem_bytes.insert(TensorId(2), 4);
    let ctx = LoweringContext {
                  abi: seismic_codegen::lower::AbiLayout {
                      m_extent: Some(77),
                      n_extent: Some(133),
                      k_extent: Some(128),
                      tensor_ordinals: synthetic_tensor_ordinals(3),
                      tensor_elem_bytes: elem_bytes,
                      ..seismic_codegen::lower::AbiLayout::default()
                  },
                  ..Default::default()
              };

    // 1. Dense FP16 NAX prefill (64x64x32 CTA tile, 32x32x32 NAX MMA, 4 simdgroups = 128 threads)
    //    lowered strictly through `lower_scheduled_kernel`.
    let nax_f16_spec = MmaSpec {
        m: 32,
        n: 32,
        k: 32,
        a: MmaElem::F16,
        b: MmaElem::F16,
        acc: MmaElem::F32,
        block_scaled: false,
    };
    let k_nax_f16 = make_prefill_kernel(
        "apple_m5",
        "f16",
        MmaElem::F16,
        nax_f16_spec,
        64,
        64,
        32,
        128,
    );
    let e_nax = MslEmitter::new(MslVersion::Metal4_0, "nax_prefill_f16_64x64x32", ctx.direct_launch_abi());
    lower_scheduled_kernel(&e_nax, &k_nax_f16, &ctx)
        .expect("Metal 4.0 NAX FP16 prefill lowers cleanly via lower_scheduled_kernel");
    let msl_nax = e_nax.finish();
    assert_no_forbidden_metal_intrinsics(&msl_nax);
    assert!(msl_nax.contains("#include <metal_tensor>"));
    assert!(msl_nax.contains("#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>"));
    assert!(msl_nax.contains("[[max_total_threads_per_threadgroup(128)]]"));
    assert!(
        !msl_nax.contains("simd_broadcast("),
        "typed MmaOperand::SmemTile eliminates lane-0 simd_broadcast:\n{msl_nax}"
    );
    assert!(msl_nax.contains("metal::tensor<threadgroup half, nax_ta_ext_"));
    assert!(msl_nax.contains("matmul2d_descriptor(32, 32, 32, false, true, false"));
    assert!(msl_nax.contains("get_destination_cooperative_tensor<"));
    assert!(msl_nax.contains("metal::dextents<int32_t, 2>"));
    assert!(msl_nax.contains(".slice<32, 32>(0, 0)"));
    assert!(msl_nax.contains(".store("));
    assert!(msl_nax.contains("get_multidimensional_index("));
    assert!(
        !msl_nax.contains("metal::array<int32_t, 2>"),
        "NAX tensor constructors must use 2-arg extents/dextents + .slice(), never 3-arg array:\n{msl_nax}"
    );
    assert!(
        !msl_nax.contains("mma_epilogue_stage"),
        "Metal 4.0 NAX epilogue must be zero-TG-SRAM:\n{msl_nax}"
    );

    // 2. Dense BF16 NAX prefill (64x64x32 CTA tile, 32x32x32 NAX MMA, 4 simdgroups)
    //    lowered strictly through `lower_scheduled_kernel`.
    let nax_bf16_spec = MmaSpec {
        m: 32,
        n: 32,
        k: 32,
        a: MmaElem::BF16,
        b: MmaElem::BF16,
        acc: MmaElem::F32,
        block_scaled: false,
    };
    let k_nax_bf16 = make_prefill_kernel(
        "apple_m5",
        "bf16",
        MmaElem::BF16,
        nax_bf16_spec,
        64,
        64,
        32,
        128,
    );
    let e_bf16 = MslEmitter::new(MslVersion::Metal4_0, "nax_prefill_bf16_64x64x32", seismic_codegen::DirectLaunchAbi::new(16, 16));
    lower_scheduled_kernel(&e_bf16, &k_nax_bf16, &ctx)
        .expect("Metal 4.0 NAX BF16 prefill lowers cleanly via lower_scheduled_kernel");
    let msl_bf16 = e_bf16.finish();
    assert_no_forbidden_metal_intrinsics(&msl_bf16);
    assert!(msl_bf16.contains("metal::tensor<threadgroup bfloat, nax_ta_ext_"));
    assert!(msl_bf16.contains("matmul2d_descriptor(32, 32, 32, false, true, false"));

    // 3. Fail-closed hardware capability gate: Metal 3.2 rejects 32x32x32 NAX MmaSpec.
    let e_m32_bad = MslEmitter::new(MslVersion::Metal3_2, "nax_rejected_on_m32", seismic_codegen::DirectLaunchAbi::new(16, 16));
    let cap_err = lower_scheduled_kernel(&e_m32_bad, &k_nax_f16, &ctx)
        .expect_err("Metal 3.2 must reject 32x32x32 NAX MmaSpec");
    assert!(
        cap_err.contains("8x8x8"),
        "expected Metal 3.2 8x8x8 capability error, got: {cap_err}"
    );

    // 4. Metal 3.2 simdgroup_matrix multi-simdgroup prefill (32x32x8 CTA tile, 8x8x8 MMA, 4 SGs)
    //    lowered strictly through `lower_scheduled_kernel` and compiled with `xcrun metal`.
    let sg_spec = MmaSpec {
        m: 8,
        n: 8,
        k: 8,
        a: MmaElem::F16,
        b: MmaElem::F16,
        acc: MmaElem::F32,
        block_scaled: false,
    };
    let k_sg = make_prefill_kernel("apple_m4", "f16", MmaElem::F16, sg_spec, 32, 32, 8, 128);
    let e_sg = MslEmitter::new(MslVersion::Metal3_2, "sg_prefill_f16_32x32x8", seismic_codegen::DirectLaunchAbi::new(16, 16));
    lower_scheduled_kernel(&e_sg, &k_sg, &ctx)
        .expect("Metal 3.2 simdgroup prefill lowers cleanly via lower_scheduled_kernel");
    let msl_sg = e_sg.finish();
    assert_no_forbidden_metal_intrinsics(&msl_sg);
    assert!(
        !msl_sg.contains("simd_broadcast("),
        "typed MmaOperand::SmemTile eliminates lane-0 simd_broadcast:\n{msl_sg}"
    );
    assert!(msl_sg.contains("simdgroup_matrix<float, 8, 8>"));
    assert!(msl_sg.contains("simdgroup_multiply_accumulate("));
    assert!(msl_sg.contains("simdgroup_barrier(mem_flags::mem_threadgroup);"));
    assert!(msl_sg.contains("simd_id * 256u"));
    assert!(!msl_sg.contains("#include <metal_tensor>"));
    compile_msl_if_xcrun_available("sg_prefill_f16_32x32x8", &msl_sg, MslVersion::Metal3_2);

    // 5. EP3 Correct by Construction: ldmatrix_x4 & mma_pack_fragment fail closed on Metal,
    //    padded SmemTile strides are emitted verbatim (never hardcoded 8ul), and
    //    DeviceTensorTile lowers directly to zero-TG-SRAM Metal 4.0 NAX device tensors.
    for ver in [MslVersion::Metal3_2, MslVersion::Metal4_0] {
        let e = MslEmitter::new(ver, "mma_fail_closed_checks", seismic_codegen::DirectLaunchAbi::new(16, 16));
        let zero = e.const_u32(0);
        assert!(
            e.ldmatrix_x4(zero, false).is_err(),
            "ldmatrix_x4 must fail closed on {ver:?}"
        );
        assert!(
            e.mma_pack_fragment(MmaFragRole::A, MmaElem::F16, &[zero; 4])
                .is_err(),
            "mma_pack_fragment must fail closed on {ver:?}"
        );
    }

    // 5a. Metal 3.2 padded SmemTile row_stride_bytes = 24B (= 12 halfs, NOT hardcoded 8ul!).
    {
        let e = MslEmitter::new(MslVersion::Metal3_2, "sg_padded_stride", seismic_codegen::DirectLaunchAbi::new(16, 16));
        let smem_a = e.shared_alloc("a", 16, 8 * 24);
        let smem_b = e.shared_alloc("b", 16, 8 * 32);
        let acc = e.mma_zero(sg_spec).expect("mma_zero");
        let a_op = MmaOperand::SmemTile {
            offset: smem_a,
            row_stride_bytes: 24,
            transpose: false,
            elem_dtype: MmaElem::F16,
        };
        let b_op = MmaOperand::SmemTile {
            offset: smem_b,
            row_stride_bytes: 32,
            transpose: true,
            elem_dtype: MmaElem::F16,
        };
        let _ = e.mma_step(sg_spec, &a_op, &b_op, acc, None).expect("padded mma_step");
        let msl = e.finish();
        assert!(
            msl.contains(", 12ul, ulong2(0), false);"),
            "Metal 3.2 must emit explicit padded A stride 12ul (not 8ul):\n{msl}"
        );
        assert!(
            msl.contains(", 16ul, ulong2(0), true);"),
            "Metal 3.2 must emit explicit padded B stride 16ul (not 8ul):\n{msl}"
        );
        compile_msl_if_xcrun_available("sg_padded_stride", &msl, MslVersion::Metal3_2);
    }

    // 5b. Metal 4.0 NAX padded SmemTile uses dextents + .slice<32, 32>(0, 0).
    {
        let e = MslEmitter::new(MslVersion::Metal4_0, "nax_padded_smem", seismic_codegen::DirectLaunchAbi::new(16, 16));
        let smem_a = e.shared_alloc("a", 16, 32 * 80);
        let smem_b = e.shared_alloc("b", 16, 32 * 80);
        let acc = e.mma_zero(nax_f16_spec).expect("mma_zero");
        let a_op = MmaOperand::SmemTile {
            offset: smem_a,
            row_stride_bytes: 80, // 40 halfs (> 32)
            transpose: false,
            elem_dtype: MmaElem::F16,
        };
        let b_op = MmaOperand::SmemTile {
            offset: smem_b,
            row_stride_bytes: 80,
            transpose: true,
            elem_dtype: MmaElem::F16,
        };
        let _ = e
            .mma_step(nax_f16_spec, &a_op, &b_op, acc, None)
            .expect("nax padded smem");
        let msl = e.finish();
        assert!(msl.contains("metal::dextents<int32_t, 2>(int32_t(40), int32_t(32))"));
        assert!(msl.contains(".slice<32, 32>(0, 0)"));
    }

    // 5c. Metal 4.0 NAX direct DeviceTensorTile (zero TG-SRAM staging!).
    {
        let e = MslEmitter::new(MslVersion::Metal4_0, "nax_direct_device_tensor", seismic_codegen::DirectLaunchAbi::new(16, 16));
        let a_base = e.load_buf_base(0);
        let b_base = e.load_buf_base(1);
        let acc = e.mma_zero(nax_f16_spec).expect("mma_zero");
        let zero64 = e.const_u64(0);
        let dim32 = e.const_u32(32);
        let stride64 = e.const_u32(64);
        let a_op = MmaOperand::DeviceTensorTile {
            base: a_base,
            byte_offset: zero64,
            rows: dim32,
            cols: dim32,
            row_stride_elems: stride64,
            transpose: false,
            elem_dtype: MmaElem::F16,
            access_mode: seismic_schedule::AccessMode::Default,
        };
        let b_op = MmaOperand::DeviceTensorTile {
            base: b_base,
            byte_offset: zero64,
            rows: dim32,
            cols: dim32,
            row_stride_elems: stride64,
            transpose: true,
            elem_dtype: MmaElem::F16,
            access_mode: seismic_schedule::AccessMode::Streaming,
        };
        let _ = e
            .mma_step(nax_f16_spec, &a_op, &b_op, acc, None)
            .expect("nax direct device tensor");
        let msl = e.finish();
        assert!(
            !msl.contains("smem_arena"),
            "direct NAX DeviceTensorTile must use zero TG-SRAM:\n{msl}"
        );
        assert!(
            msl.contains("metal::tensor<device half, nax_ta_ext_"),
            "missing device half tensor for NAX A:\n{msl}"
        );
        assert!(
            msl.contains("metal::tensor<device half, nax_tb_ext_"),
            "missing device half tensor for NAX B:\n{msl}"
        );
        assert!(msl.contains("metal::dextents<int32_t, 2>"));
        assert!(msl.contains(".slice<32, 32>(0, 0)"));
    }
}

#[test]
fn msl_nax_direct_device_tensor_via_schedule_program_zero_tg_sram() {
    use seismic_lang::checked::{check_source, SourceFile, SourceSet};
    use seismic_lang::entry::ElementBindings;
    use seismic_lang::registry::dense;
    use seismic_loop_ir::lift_entry;
    use seismic_operand::{BackendTarget, TargetCapabilities};
    use seismic_schedule::{schedule_program, verify_artifact, StepNode};

    const SRC: &str = "\
fn matmul_nax[M, N, K](a: &tensor[M, K] T, b: &tensor[N, K] U, c: &mut tensor[M, N] V):
    parallel for row in 0..M:
        parallel for col in 0..N:
            let mut acc = f32(0.0)
            for k in 0..K:
                acc = fma(f32(a[row, k]), f32(b[col, k]), acc)
            c[row, col] = acc
";
    let module = check_source(SourceSet::new(vec![SourceFile {
        path: "matmul_nax.seismic".into(),
        text: SRC.into(),
    }]))
    .expect("check matmul_nax");
    let info = &module.entries()[0];
    let bindings = ElementBindings::new()
        .bind("T", dense(DType::F16))
        .bind("U", dense(DType::F16))
        .bind("V", dense(DType::F32));
    let entry = module.entry(info.id, &bindings).expect("instantiate");
    // m4b6tb witness: dynamic/unproven K (e.g. K=33 with mma_k=32) MUST NOT pick
    // DirectDeviceTensor because `metal::tensor::slice(..., 32)` would read 31
    // out-of-bounds columns into adjacent rows or past the allocation.
    let dyn_program = lift_entry(&entry, AdmitContract::Standard);

    let nax_spec = MmaSpec {
        m: 32,
        n: 32,
        k: 32,
        a: MmaElem::F16,
        b: MmaElem::F16,
        acc: MmaElem::F32,
        block_scaled: false,
    };
    let target = metal_target("metal4.0", vec![nax_spec]);
    let caps = TargetCapabilities {
        backend: BackendTarget::Metal {
            gpu_family: 10,
            has_simdgroup_matrix: true,
            has_nax_int8: true,
            has_bf16: true,
        },
        batch_m: 128,
    };
    let dyn_artifact =
        schedule_program(&dyn_program, &target, caps).expect("schedule_program NAX dynamic K");
    verify_artifact(&dyn_artifact).expect("verify_artifact NAX dynamic K");
    let StepNode::Kernel(dyn_kernel) = &dyn_artifact.step_graph().nodes()[0] else {
        panic!("expected StepNode::Kernel");
    };
    assert!(
        !dyn_kernel
            .tile_pipeline()
            .is_some_and(|tp| tp.is_direct_device_tensor()),
        "m4b6tb: dynamic/unproven K dense NAX must NOT pick DirectDeviceTensor (must stage with zero-fill)"
    );

    // Statically proven K=128 (multiple of eff_tile_k) picks DirectDeviceTensor with 0 TG-SRAM.
    let statics = std::collections::BTreeMap::from([("K".to_string(), 128u64)]);
    let program = seismic_loop_ir::lift::try_lift_entry_with_statics(&entry, AdmitContract::Standard, &statics)
        .expect("lift static K=128");
    let artifact = schedule_program(&program, &target, caps).expect("schedule_program NAX");
    verify_artifact(&artifact).expect("verify_artifact NAX");

    let StepNode::Kernel(kernel) = &artifact.step_graph().nodes()[0] else {
        panic!("expected StepNode::Kernel");
    };
    let tp = kernel
        .tile_pipeline()
        .expect("schedule_program must populate TilePipelineSpec for Metal 4.0 NAX");
    assert!(
        tp.is_direct_device_tensor(),
        "Metal 4.0 NAX dense prefill must pick DirectDeviceTensor"
    );
    assert_eq!(kernel.budget().smem_bytes, 0);

    let mut ctx = LoweringContext::default().with_program(&program);
    for (ord, decl) in program.tensors.iter().enumerate() {
        ctx.abi.tensor_ordinals.entry(decl.id).or_insert(ord);
    }
    ctx.abi.m_extent = Some(128);
    ctx.abi.n_extent = Some(256);
    ctx.abi.k_extent = Some(128);
    let emitter = MslEmitter::new(MslVersion::Metal4_0, "nax_direct_device_prefill", ctx.direct_launch_abi());
    lower_scheduled_kernel(&emitter, kernel, &ctx).expect("lower NAX DirectDeviceTensor");
    let msl = emitter.finish();
    assert!(
        msl.contains("metal::tensor<device half"),
        "expected metal::tensor<device half in NAX MSL:\n{msl}"
    );
    assert!(
        msl.contains("buf_2"),
        "DirectDeviceTensor NAX MSL must store directly to output buf_2:\n{msl}"
    );
    assert!(
        !msl.contains("threadgroup uint8_t"),
        "DirectDeviceTensor NAX MSL must allocate 0 B TG-SRAM:\n{msl}"
    );
    assert!(
        !msl.contains("threadgroup_barrier"),
        "DirectDeviceTensor NAX MSL must emit 0 TG barriers:\n{msl}"
    );
}

#[test]
fn msl_nax_quantized_prefill_q8_0_and_nvfp4_direct_device_a_dequant_b() {
    use seismic_lang::checked::{check_source, SourceFile, SourceSet};
    use seismic_lang::entry::ElementBindings;
    use seismic_lang::registry::dense;
    use seismic_lang::types::DType;
    use seismic_loop_ir::lift::try_lift_entry_with_statics;
    use seismic_operand::{BackendTarget, OperandFormat, TargetCapabilities};
    use seismic_schedule::{
        schedule_program, verify_artifact, FragmentOwnership, InlineDequantStage,
        OperandConversion, OperandTransport, StepNode,
    };

    const SRC: &str = "\
fn matmul_q[M, N, K](a: &tensor[M, K] T, b: &tensor[N, K] U, c: &mut tensor[M, N] V):
    parallel for row in 0..M:
        parallel for col in 0..N:
            let mut acc = f32(0.0)
            for k in 0..K:
                acc = fma(f32(a[row, k]), f32(b[col, k]), acc)
            c[row, col] = acc
";
    let module = check_source(SourceSet::new(vec![SourceFile {
        path: "matmul_q_nax.seismic".into(),
        text: SRC.into(),
    }]))
    .expect("check matmul_q_nax");
    let info = &module.entries()[0];

    let nax_f16 = MmaSpec {
        m: 32,
        n: 32,
        k: 32,
        a: MmaElem::F16,
        b: MmaElem::F16,
        acc: MmaElem::F32,
        block_scaled: false,
    };
    let nax_bf16 = MmaSpec {
        m: 32,
        n: 32,
        k: 32,
        a: MmaElem::BF16,
        b: MmaElem::BF16,
        acc: MmaElem::F32,
        block_scaled: false,
    };
    let target = metal_target("metal4.0", vec![nax_f16, nax_bf16]);
    let caps = TargetCapabilities {
        backend: BackendTarget::Metal {
            gpu_family: 10,
            has_simdgroup_matrix: true,
            has_nax_int8: true,
            has_bf16: true,
        },
        batch_m: 64,
    };

    for (repr_name, a_dtype, expected_dev_ty, expected_tg_ty) in [
        ("gguf_q8_0", DType::BF16, "metal::tensor<device bfloat", "metal::tensor<threadgroup bfloat"),
        ("gguf_nvfp4", DType::F16, "metal::tensor<device half", "metal::tensor<threadgroup half"),
    ] {
        let w_repr = OperandFormat::from_registry_name(repr_name)
            .expect("registered weight repr")
            .repr();
        let bindings = ElementBindings::new()
            .bind("T", dense(a_dtype))
            .bind("U", w_repr)
            .bind("V", dense(DType::F32));
        let entry = module.entry(info.id, &bindings).expect("instantiate");
        let statics = std::collections::BTreeMap::from([("K".to_string(), 128u64)]);
        let program = try_lift_entry_with_statics(
            &entry,
            AdmitContract::Standard,
            &statics,
        )
        .expect("lift with static K=128");

        let artifact =
            schedule_program(&program, &target, caps).expect("schedule_program NAX quantized");
        verify_artifact(&artifact).expect("verify_artifact NAX quantized");

        let StepNode::Kernel(kernel) = &artifact.step_graph().nodes()[0] else {
            panic!("expected StepNode::Kernel for {repr_name}");
        };
        let tp = kernel
            .tile_pipeline()
            .unwrap_or_else(|| panic!("expected TilePipelineSpec for NAX {repr_name} M=64"));
        assert_eq!(
            tp.a_operand_stage().transport,
            OperandTransport::DirectDevice,
            "{repr_name}: Metal 4.0 NAX must read A directly from device memory (zero SMEM for A)"
        );
        assert_eq!(
            tp.a_operand_stage().ownership,
            FragmentOwnership::DeviceTensorTile,
            "{repr_name}: Metal 4.0 NAX A must be DeviceTensorTile"
        );
        assert!(
            matches!(tp.b_dequant, InlineDequantStage::SwarToSmem { .. }),
            "{repr_name}: Metal 4.0 NAX B must use SwarToSmem (DequantToSmem), got {:?}",
            tp.b_dequant
        );
        assert!(
            matches!(
                tp.b_operand_stage().conversion,
                OperandConversion::DequantToSmem {
                    target_elem: MmaElem::F16 | MmaElem::BF16
                }
            ),
            "{repr_name}: expected DequantToSmem(F16|BF16) on B"
        );
        assert_eq!(
            tp.smem_layout.a_code_stage_bytes, 0,
            "{repr_name}: A must allocate 0 SMEM bytes"
        );
        assert!(
            tp.smem_layout.b_code_stage_bytes > 0,
            "{repr_name}: B must allocate SMEM bytes for decoded tile"
        );

        let mut ctx = LoweringContext::default().with_program(&program);
        for (ord, decl) in program.tensors.iter().enumerate() {
            ctx.abi.tensor_ordinals.entry(decl.id).or_insert(ord);
        }
        ctx.abi.m_extent = Some(64);
        ctx.abi.n_extent = Some(128);
        ctx.abi.k_extent = Some(128);
        let emitter = MslEmitter::new(MslVersion::Metal4_0, format!("nax_{repr_name}_prefill"), ctx.direct_launch_abi());
        lower_scheduled_kernel(&emitter, kernel, &ctx)
            .unwrap_or_else(|e| panic!("lower NAX {repr_name} failed: {e}"));
        let msl = emitter.finish();
        assert_no_forbidden_metal_intrinsics(&msl);
        assert!(
            msl.contains("mpp::tensor_ops::matmul2d_descriptor(32, 32, 32, false, true, false"),
            "{repr_name}: missing 32x32x32 NAX matmul2d_descriptor:\n{msl}"
        );
        assert!(
            msl.contains(expected_dev_ty),
            "{repr_name}: missing DirectDevice A tensor ({expected_dev_ty}):\n{msl}"
        );
        assert!(
            msl.contains(expected_tg_ty),
            "{repr_name}: missing DequantToSmem threadgroup B tensor ({expected_tg_ty}):\n{msl}"
        );
        assert!(
            msl.contains("threadgroup_barrier(mem_flags::mem_threadgroup)"),
            "{repr_name}: missing threadgroup_barrier after cooperative B dequant:\n{msl}"
        );
        assert!(
            msl.contains(".run(") && msl.contains(".store("),
            "{repr_name}: missing NAX matmul2d .run()/.store():\n{msl}"
        );
    }
}

/// m93dsb #2 + mezkbh #2 + mfk85w #2 witness:
/// 1. `K = 64` (multiple of `eff_tile_k`, `DeviceLocal` A) uses zero-SMEM `DirectDevice` A.
/// 2. `K = 33` (partial tail) declines `DirectDevice` A at schedule time, reserves A SMEM
///    in `SmemPipelineLayout`, and stages A into `threadgroup` SMEM.
/// 3. `K = 64` with `HostVisible` A (`StorageAccess::HostRead`) declines `DirectDevice` A
///    at schedule time, reserves A SMEM, and stages A coherently into `threadgroup` SMEM.
/// 4. `q8g32s@rows32` (used by `dense_expand` on `LFM3-1.7B-Q8_0`) with `HostVisible` BF16 A
///    compiles cleanly to Metal 4.0 NAX without error.
#[test]
fn m93dsb_2_metal_nax_direct_device_a_requires_exact_k_multiple_and_device_local() {
    use seismic_codegen::StorageCoherence;
    use seismic_lang::checked::{check_source, SourceFile, SourceSet};
    use seismic_lang::entry::ElementBindings;
    use seismic_lang::registry::dense;
    use seismic_lang::types::DType;
    use seismic_loop_ir::lift::try_lift_entry_with_statics;
    use seismic_loop_ir::StorageAccess;
    use seismic_operand::{BackendTarget, OperandFormat, TargetCapabilities};
    use seismic_schedule::{schedule_program, verify_artifact, StepNode};

    const SRC: &str = "\
fn matmul_q_tail[M, N, K](a: &tensor[M, K] T, b: &tensor[N, K] U, c: &mut tensor[M, N] V):
    parallel for row in 0..M:
        parallel for col in 0..N:
            let mut acc = f32(0.0)
            for k in 0..K:
                acc = fma(f32(a[row, k]), f32(b[col, k]), acc)
            c[row, col] = acc
";
    let module = check_source(SourceSet::new(vec![SourceFile {
        path: "matmul_q_tail.seismic".into(),
        text: SRC.into(),
    }]))
    .expect("check matmul_q_tail");
    let info = &module.entries()[0];

    let nax_bf16 = MmaSpec {
        m: 32,
        n: 32,
        k: 32,
        a: MmaElem::BF16,
        b: MmaElem::BF16,
        acc: MmaElem::F32,
        block_scaled: false,
    };
    let target = metal_target("metal4.0", vec![nax_bf16]);
    let caps = TargetCapabilities {
        backend: BackendTarget::Metal {
            gpu_family: 10,
            has_simdgroup_matrix: true,
            has_nax_int8: true,
            has_bf16: true,
        },
        batch_m: 64,
    };

    for repr_name in ["gguf_q8_0", "q8g32s@rows32"] {
        let w_repr = OperandFormat::from_registry_name(repr_name)
            .expect("registered weight repr")
            .repr();
        let bindings = ElementBindings::new()
            .bind("T", dense(DType::BF16))
            .bind("U", w_repr)
            .bind("V", dense(DType::F32));
        let entry = module.entry(info.id, &bindings).expect("instantiate");

        let run_case = |k_val: u32, a_host_visible: bool, label: &str| {
            let statics = std::collections::BTreeMap::from([("K".to_string(), u64::from(k_val))]);
            let mut program = try_lift_entry_with_statics(&entry, AdmitContract::Standard, &statics)
                .expect("lift with static K");
            if a_host_visible {
                program.tensors[0].view.access = StorageAccess::HostRead;
            }
            let artifact = schedule_program(&program, &target, caps).expect("schedule NAX");
            verify_artifact(&artifact).expect("verify NAX");
            let StepNode::Kernel(kernel) = &artifact.step_graph().nodes()[0] else {
                panic!("expected StepNode::Kernel for {repr_name}");
            };
            let tp = kernel
                .tile_pipeline()
                .expect("expected TilePipelineSpec")
                .clone();
            let mut ctx = LoweringContext::default().with_program(&program);
            for (ord, decl) in program.tensors.iter().enumerate() {
                ctx.abi.tensor_ordinals.entry(decl.id).or_insert(ord);
            }
            ctx.abi.m_extent = Some(64);
            ctx.abi.n_extent = Some(128);
            ctx.abi.k_extent = Some(k_val);
            if a_host_visible {
                ctx.abi
                    .tensor_coherence
                    .insert(program.tensors[0].id, StorageCoherence::HostVisible);
            }
            let emitter = MslEmitter::new(MslVersion::Metal4_0, label, ctx.direct_launch_abi());
            lower_scheduled_kernel(&emitter, kernel, &ctx)
                .unwrap_or_else(|e| panic!("lower {label} failed: {e}"));
            (tp, emitter.finish())
        };

        // 1. K = 64 (exact multiple of eff_tile_k), DeviceLocal A => zero-SMEM DirectDevice A.
        let (tp_64, msl_64) = run_case(64, false, "nax_k64_direct");
        assert_eq!(tp_64.smem_layout.a_code_stage_bytes, 0);
        assert!(
            msl_64.contains("metal::tensor<device bfloat"),
            "{repr_name}: K=64 DeviceLocal A must keep DirectDevice A:\n{msl_64}"
        );

        // 2. K = 33 (partial tail) => schedule budgets A SMEM; stages A into threadgroup SMEM.
        let (tp_33, msl_33) = run_case(33, false, "nax_k33_staged");
        assert!(
            tp_33.smem_layout.a_code_stage_bytes > 0,
            "{repr_name} mfk85w #2: K=33 must budget A SMEM bytes"
        );
        assert!(
            !msl_33.contains("metal::tensor<device bfloat"),
            "{repr_name} m93dsb #2: K=33 partial tail must NOT use unbounded DirectDevice A:\n{msl_33}"
        );
        assert!(
            msl_33.contains("metal::tensor<threadgroup bfloat, nax_ta_ext_"),
            "{repr_name} m93dsb #2: K=33 partial tail must stage A into threadgroup SMEM:\n{msl_33}"
        );

        // 3. K = 64 with HostVisible A => schedule budgets A SMEM; stages A coherently into SMEM.
        let (tp_hv, msl_hv) = run_case(64, true, "nax_k64_host_visible");
        assert!(
            tp_hv.smem_layout.a_code_stage_bytes > 0,
            "{repr_name} mfk85w #2: HostVisible A must budget A SMEM bytes"
        );
        assert!(
            !msl_hv.contains("metal::tensor<device bfloat"),
            "{repr_name}: HostVisible A must NOT use non-coherent DirectDevice A:\n{msl_hv}"
        );
        assert!(
            msl_hv.contains("metal::tensor<threadgroup bfloat, nax_ta_ext_"),
            "{repr_name}: HostVisible A must stage A into threadgroup SMEM:\n{msl_hv}"
        );
    }
}

/// mfk85w #2 witness:
/// 1. Unknown `K` (symbolic) and pitched `A` both reserve A SMEM bytes in
///    `SmemPipelineLayout` (never 0 B + unbudgeted allocation).
/// 2. `K = 96, eff_tile_k = 64, mma_k = 32` falls back to SMEM staging through
///    `schedule_program`, AND when a synthetic `TilePipelineSpec` forces
///    `DirectDevice` A with `K = 96, tile_k = 64, mma_k = 32`, substep 1 is
///    explicitly guarded on `k_cur < 96` (zero OOB read at col 96).
/// 3. Attempting to fall back to SMEM staging when `SmemPipelineLayout` budgeted
///    0 B for A fails closed with an error (never allocates unbudgeted SMEM).
#[test]
fn mfk85w_2_nax_dequant_unknown_k_pitched_a_k96_substep_guard_and_budget_enforcement() {
    use seismic_codegen::StorageCoherence;
    use seismic_lang::checked::{check_source, SourceFile, SourceSet};
    use seismic_lang::entry::ElementBindings;
    use seismic_lang::registry::dense;
    use seismic_lang::types::DType;
    use seismic_loop_ir::lift::try_lift_entry_with_statics;
    use seismic_loop_ir::{lift_entry, SymExpr};
    use seismic_operand::{BackendTarget, OperandFormat, TargetCapabilities};
    use seismic_schedule::{
        schedule_program, verify_artifact, AccessMode, PlanBuilder, PlanOptimality, StepNode,
        TileAsyncLoadKind,
    };

    const SRC: &str = "\
fn matmul_q_mfk85w[M, N, K](a: &tensor[M, K] T, b: &tensor[N, K] U, c: &mut tensor[M, N] V):
    parallel for row in 0..M:
        parallel for col in 0..N:
            let mut acc = f32(0.0)
            for k in 0..K:
                acc = fma(f32(a[row, k]), f32(b[col, k]), acc)
            c[row, col] = acc
";
    let module = check_source(SourceSet::new(vec![SourceFile {
        path: "matmul_q_mfk85w.seismic".into(),
        text: SRC.into(),
    }]))
    .expect("check matmul_q_mfk85w");
    let info = &module.entries()[0];
    let w_repr = OperandFormat::from_registry_name("gguf_q8_0")
        .expect("gguf_q8_0")
        .repr();
    let bindings = ElementBindings::new()
        .bind("T", dense(DType::BF16))
        .bind("U", w_repr)
        .bind("V", dense(DType::F32));
    let entry = module.entry(info.id, &bindings).expect("instantiate");

    let nax_bf16 = MmaSpec {
        m: 32,
        n: 32,
        k: 32,
        a: MmaElem::BF16,
        b: MmaElem::BF16,
        acc: MmaElem::F32,
        block_scaled: false,
    };
    let target = metal_target("metal4.0", vec![nax_bf16]);
    let caps = TargetCapabilities {
        backend: BackendTarget::Metal {
            gpu_family: 10,
            has_simdgroup_matrix: true,
            has_nax_int8: true,
            has_bf16: true,
        },
        batch_m: 64,
    };

    // 1. Unknown/symbolic K => schedule reserves A SMEM bytes and lowers cleanly.
    let prog_dyn = lift_entry(&entry, AdmitContract::Standard);
    let art_dyn = schedule_program(&prog_dyn, &target, caps).expect("schedule dynamic K");
    verify_artifact(&art_dyn).expect("verify dynamic K");
    let StepNode::Kernel(k_dyn) = &art_dyn.step_graph().nodes()[0] else {
        panic!("expected kernel");
    };
    let tp_dyn = k_dyn.tile_pipeline().expect("TilePipelineSpec");
    assert!(
        tp_dyn.smem_layout.a_code_stage_bytes > 0,
        "mfk85w #2: dynamic K must reserve A SMEM bytes"
    );
    let mut ctx_dyn = LoweringContext::default().with_program(&prog_dyn);
    for (ord, decl) in prog_dyn.tensors.iter().enumerate() {
        ctx_dyn.abi.tensor_ordinals.entry(decl.id).or_insert(ord);
    }
    ctx_dyn.abi.m_extent = Some(64);
    ctx_dyn.abi.n_extent = Some(128);
    ctx_dyn.abi.k_extent = Some(96);
    let em_dyn = MslEmitter::new(MslVersion::Metal4_0, "mfk85w_dyn_k", ctx_dyn.direct_launch_abi());
    lower_scheduled_kernel(&em_dyn, k_dyn, &ctx_dyn).expect("lower dynamic K staged A");

    // 2. Pitched A with static K = 128 => schedule reserves A SMEM bytes and lowers cleanly.
    let statics_128 = std::collections::BTreeMap::from([("K".to_string(), 128u64)]);
    let mut prog_pitched =
        try_lift_entry_with_statics(&entry, AdmitContract::Standard, &statics_128)
            .expect("lift static K=128");
    prog_pitched.tensors[0].view.strides = vec![SymExpr::Const(256), SymExpr::Const(1)];
    let art_pitched = schedule_program(&prog_pitched, &target, caps).expect("schedule pitched A");
    verify_artifact(&art_pitched).expect("verify pitched A");
    let StepNode::Kernel(k_pitched) = &art_pitched.step_graph().nodes()[0] else {
        panic!("expected kernel");
    };
    let tp_pitched = k_pitched.tile_pipeline().expect("TilePipelineSpec");
    assert!(
        tp_pitched.smem_layout.a_code_stage_bytes > 0,
        "mfk85w #2: pitched A must reserve A SMEM bytes"
    );
    let mut ctx_pitched = LoweringContext::default().with_program(&prog_pitched);
    for (ord, decl) in prog_pitched.tensors.iter().enumerate() {
        ctx_pitched.abi.tensor_ordinals.entry(decl.id).or_insert(ord);
    }
    ctx_pitched.abi.m_extent = Some(64);
    ctx_pitched.abi.n_extent = Some(128);
    ctx_pitched.abi.k_extent = Some(128);
    let em_pitched = MslEmitter::new(MslVersion::Metal4_0, "mfk85w_pitched_a", ctx_pitched.direct_launch_abi());
    lower_scheduled_kernel(&em_pitched, k_pitched, &ctx_pitched).expect("lower pitched A");

    // 3. K = 96, eff_tile_k = 64, mma_k = 32:
    //    (a) Through schedule_program: reserves A SMEM bytes (safe SMEM staging).
    let statics_96 = std::collections::BTreeMap::from([("K".to_string(), 96u64)]);
    let prog_96 = try_lift_entry_with_statics(&entry, AdmitContract::Standard, &statics_96)
        .expect("lift static K=96");
    let art_96 = schedule_program(&prog_96, &target, caps).expect("schedule K=96");
    verify_artifact(&art_96).expect("verify K=96");
    let StepNode::Kernel(k_96) = &art_96.step_graph().nodes()[0] else {
        panic!("expected kernel");
    };
    let tp_96 = k_96.tile_pipeline().expect("TilePipelineSpec");
    assert!(
        tp_96.tile_k == 32 || tp_96.smem_layout.a_code_stage_bytes > 0,
        "mfk85w #2: K=96 must either use tile_k=32 or reserve A SMEM bytes"
    );

    //    (b) Synthetic DirectDevice A with tile_k = 64, mma_k = 32, k_substeps = 2 and K = 96:
    //        substep 1 MUST be guarded by `k_cur < 96` (zero OOB read at col 96).
    let mut forced_tp = tp_96.clone();
    forced_tp.tile_k = 64;
    forced_tp.k_substeps = 2;
    forced_tp.a_load = TileAsyncLoadKind::DirectDeviceTensor {
        access_mode: AccessMode::Default,
    };
    forced_tp.smem_layout.a_code_stage_bytes = 0;
    let mut forced_graph = k_96.graph().clone();
    for gn in &mut forced_graph.nodes {
        if let seismic_schedule::ScheduledNodeKind::Contract { tile_k, .. } = &mut gn.kind {
            *tile_k = 64;
        }
    }
    let mut pb = PlanBuilder::new(&prog_96, target.clone());
    pb.push_kernel_with_pipeline(
        forced_graph,
        k_96.grid().clone(),
        k_96.block(),
        k_96.budget(),
        None,
        k_96.sync_protocol().clone(),
        None,
        k_96.coordinate_map().clone(),
        Some(forced_tp),
    )
    .expect("push synthetic DirectDevice K=96 kernel");
    let synth_art = pb
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish");
    let StepNode::Kernel(k_synth) = &synth_art.step_graph().nodes()[0] else {
        panic!("expected kernel");
    };
    let mut ctx_96 = LoweringContext::default().with_program(&prog_96);
    for (ord, decl) in prog_96.tensors.iter().enumerate() {
        ctx_96.abi.tensor_ordinals.entry(decl.id).or_insert(ord);
    }
    ctx_96.abi.m_extent = Some(64);
    ctx_96.abi.n_extent = Some(128);
    ctx_96.abi.k_extent = Some(96);
    let em_96 = MslEmitter::new(MslVersion::Metal4_0, "mfk85w_k96_substep_guard", ctx_96.direct_launch_abi());
    lower_scheduled_kernel(&em_96, k_synth, &ctx_96).expect("lower K=96 DirectDevice guarded");
    let msl_96 = em_96.finish();
    assert!(
        msl_96.contains("< 96u") || msl_96.contains("< u32_"),
        "mfk85w #2: DirectDevice A with K=96, tile_k=64, mma_k=32 must guard substep 1 on k_cur < 96:\n{msl_96}"
    );

    // 4. Unbudgeted SMEM fail-closed check: forcing HostVisible on a 0-B A-budget
    //    DirectDevice kernel MUST error rather than silently allocating unbudgeted SMEM.
    ctx_96
        .abi
        .tensor_coherence
        .insert(prog_96.tensors[0].id, StorageCoherence::HostVisible);
    let em_unbudgeted = MslEmitter::new(MslVersion::Metal4_0, "mfk85w_unbudgeted_reject", ctx_96.direct_launch_abi());
    let err = lower_scheduled_kernel(&em_unbudgeted, k_synth, &ctx_96)
        .expect_err("unbudgeted SMEM fallback must fail closed");
    assert!(
        err.contains("budgeted only 0 B"),
        "expected unbudgeted SMEM error, got: {err}"
    );
}

#[test]
fn cluster2_dense_expand_metal4_nax_m24_m32_tile_m_32_covers_all_rows() {
    use seismic_lang::checked::{check_source, SourceFile, SourceSet};
    use seismic_lang::entry::ElementBindings;
    use seismic_lang::registry::{dense, representation};
    use seismic_lang::types::DType;
    use seismic_loop_ir::lift::try_lift_entry_with_statics;
    use seismic_operand::{BackendTarget, TargetCapabilities};
    use seismic_schedule::{
        schedule_program_with_options, verify_artifact, AxisBinding, GpuAxisDim,
        ScheduleProgramOptions, ScheduledNodeKind, StepNode,
    };

    let sources = SourceSet::new(vec![SourceFile {
        path: "dense_expand_nax_msl.seismic".into(),
        text: r#"
fn linear_q[M, N, K](x: &tensor[M, K] A, w: &tensor[N, K] W, out: &mut tensor[M, N] f32):
    parallel for row in 0..M:
        parallel for col in 0..N:
            let mut acc = f32(0.0)
            for k in 0..K:
                acc = fma(f32(x[row, k]), f32(w[col, k]), acc)
            out[row, col] = acc

fn dense_expand_nax[M, H, F](
    x: &tensor[M, H] A,
    gate_weight: &tensor[F, H] GW,
    up_weight: &tensor[F, H] UW,
    out: &mut tensor[M, F] A,
) where operands(GW) == operands(UW):
    let mut gate = tensor[M, F] f32
    let mut up = tensor[M, F] f32
    linear_q(x, gate_weight, gate)
    linear_q(x, up_weight, up)
    parallel for row in 0..M:
        parallel for col in 0..F:
            let g = gate[row, col]
            let s = g / (1.0 + exp(-g))
            out[row, col] = s * up[row, col]
"#
        .to_string(),
    }]);
    let module = check_source(sources).expect("check dense_expand_nax");
    let info = module
        .entries()
        .iter()
        .find(|e| e.name == "dense_expand_nax")
        .expect("dense_expand_nax entry");
    let q8 = representation("q8g32s@rows32").expect("q8g32s@rows32");
    let bindings = ElementBindings::new()
        .bind("A", dense(DType::BF16))
        .bind("GW", q8)
        .bind("UW", q8);
    let entry = module.entry(info.id, &bindings).expect("instantiate");

    let nax_bf16 = MmaSpec {
        m: 32,
        n: 32,
        k: 32,
        a: MmaElem::BF16,
        b: MmaElem::BF16,
        acc: MmaElem::F32,
        block_scaled: false,
    };
    let target = metal_target("metal4.0", vec![nax_bf16]);

    for m in [24u64, 32u64] {
        let statics = std::collections::BTreeMap::from([
            ("M".to_string(), m),
            ("H".to_string(), 128u64),
            ("F".to_string(), 128u64),
        ]);
        let prog = try_lift_entry_with_statics(&entry, AdmitContract::Standard, &statics)
            .expect("lift dense_expand_nax");
        let caps = TargetCapabilities {
            backend: BackendTarget::Metal {
                gpu_family: 10,
                has_simdgroup_matrix: true,
                has_nax_int8: true,
                has_bf16: true,
            },
            batch_m: m as u32,
        };
        let opts = ScheduleProgramOptions::for_tests().with_row_range(9..129);
        let art = schedule_program_with_options(&prog, &target, caps, &opts)
            .expect("schedule dense_expand_nax");
        verify_artifact(&art).expect("verify dense_expand_nax");

        let mut ctx = LoweringContext::default().with_program(&prog);
        for (ord, decl) in prog.tensors.iter().enumerate() {
            ctx.abi.tensor_ordinals.entry(decl.id).or_insert(ord);
        }
        ctx.abi.m_extent = Some(m as u32);
        ctx.abi.n_extent = Some(128);
        ctx.abi.k_extent = Some(128);

        let mut saw_nax_contract = false;
        for (k_idx, node) in art.step_graph().nodes().iter().enumerate() {
            let StepNode::Kernel(k) = node else { continue };
            if let Some(tp) = k.tile_pipeline() {
                saw_nax_contract = true;
                assert_eq!(tp.tile_m, 32, "M={m}: NAX tile_m must be 32 (never 16)");
                for gn in &k.graph().nodes {
                    if let ScheduledNodeKind::Contract { tile_m, .. } = &gn.kind {
                        assert_eq!(*tile_m, 32, "M={m}: Contract.tile_m must be 32");
                    }
                }
                for (_, binding) in &k.coordinate_map().bindings {
                    if let AxisBinding::CtaTiled {
                        dim: GpuAxisDim::Y,
                        tile_size,
                        ..
                    } = *binding
                    {
                        assert_eq!(tile_size, 32, "M={m}: CoordinateMap Y tile_size must be 32");
                    }
                }
            }
            let emitter = MslEmitter::new(MslVersion::Metal4_0, &format!("dense_expand_m{m}_k{k_idx}"), ctx.direct_launch_abi());
            lower_scheduled_kernel(&emitter, k, &ctx)
                .unwrap_or_else(|e| panic!("M={m} kernel {k_idx} failed to lower: {e}"));
            let msl = emitter.finish();
            assert_no_forbidden_metal_intrinsics(&msl);
        }
        assert!(saw_nax_contract, "M={m}: expected NAX MMA contraction kernel");
    }
}

#[test]
fn dense_expand_fused_select_rmsnorm_binds_all_rows_to_tgid_x_and_emits_barriers() {
    use seismic_lang::checked::{check_source, SourceFile, SourceSet};
    use seismic_lang::entry::ElementBindings;
    use seismic_lang::registry::{dense, representation};
    use seismic_lang::types::DType;
    use seismic_loop_ir::lift::try_lift_entry_with_statics;
    use seismic_operand::{BackendTarget, TargetCapabilities};
    use seismic_schedule::{
        schedule_program_with_options, verify_artifact, AxisBinding, GpuAxisDim,
        ScheduleProgramOptions, ScheduledNodeKind, StepNode,
    };

    let sources = SourceSet::new(vec![SourceFile {
        path: "full_dense_expand_nax.seismic".into(),
        text: r#"
fn rms_norm[R, W](x: &tensor[R, W] T, weight: &tensor[W] U, y: &mut tensor[R, W] V, eps: f32):
    parallel for row in 0..R:
        let mut sum_sq = f32(0.0)
        for col in 0..W:
            let v = f32(x[row, col])
            sum_sq = sum_sq + v * v
        let inv = rsqrt(sum_sq / f32(W) + eps)
        parallel for col in 0..W:
            y[row, col] = f32(x[row, col]) * inv * f32(weight[col])

fn linear[M, N, K](x: &tensor[M, K] T, weight: &tensor[N, K] U, y: &mut tensor[M, N] V):
    parallel for row in 0..M:
        parallel for cols in 0..N:
            let mut acc = f32(0.0)
            for k in 0..K:
                acc = fma(f32(x[row, k]), f32(weight[cols, k]), acc)
            y[row, cols] = acc

fn scale_rows[M, N, S](x: &tensor[M, N] f32, scale: &tensor[S] f32, result: &mut tensor[M, N] U) where S >= 0 and S <= 1:
    let mut factor = f32(1.0)
    if S == 1:
        factor = scale[0]
    parallel for rows in 0..M:
        parallel for cols in 0..N:
            result[rows, cols] = x[rows, cols] * factor

fn activate[M, N](x: &tensor[M, N] T, result: &mut tensor[M, N] U, function: i32):
    parallel for rows in 0..M:
        parallel for cols in 0..N:
            let a = f32(x[rows, cols])
            let mut value = a / (1.0 + exp(-a))
            if function == 1:
                let u = 0.7978845608028654 * (a + 0.044715 * (a * a * a))
                value = a / (1.0 + exp(-2.0 * u))
            if function == 2:
                let r = max(a, 0.0)
                value = r * r
            result[rows, cols] = value

fn glu[M, N](gate: &tensor[M, N] A, up: &tensor[M, N] A, result: &mut tensor[M, N] A, function: i32, limit: f32):
    let mut clamped = tensor[M, N] f32
    parallel for rows in 0..M:
        parallel for cols in 0..N:
            let mut g = f32(gate[rows, cols])
            if g > limit:
                g = limit
            clamped[rows, cols] = g
    activate(clamped, result, function)
    parallel for rows in 0..M:
        parallel for cols in 0..N:
            let mut u = f32(up[rows, cols])
            if u > limit:
                u = limit
            if u < -limit:
                u = -limit
            result[rows, cols] = f32(result[rows, cols]) * u

fn dense_expand[M, O, H, F, GS, US](
    residual: &tensor[M, H] f32,
    norm: &tensor[H] NW,
    gate_weight: &tensor[F, H] GW,
    up_weight: &tensor[F, H] UW,
    out_rows: &tensor[O] i32,
    eps: f32,
    activation: i32,
    gate_scale: &tensor[GS] f32,
    up_scale: &tensor[US] f32,
) -> tensor[O, F] A where GS >= 0 and US >= 0 and GS <= 1 and US <= 1 and operands(GW) == operands(UW):
    let mut selected = tensor[O, H] f32
    parallel for row in 0..O:
        parallel for col in 0..H:
            selected[row, col] = residual[out_rows[row], col]
    let mut normalized = tensor[O, H] A
    let mut gate_sum = tensor[O, F] f32
    let mut up_sum = tensor[O, F] f32
    let mut gate = tensor[O, F] A
    let mut up = tensor[O, F] A
    let mut product = tensor[O, F] A
    rms_norm(selected, norm, normalized, eps)
    linear(normalized, gate_weight, gate_sum)
    linear(normalized, up_weight, up_sum)
    scale_rows(gate_sum, gate_scale, gate)
    scale_rows(up_sum, up_scale, up)
    glu(gate, up, product, activation, f32(inf))
    return product
"#
        .to_string(),
    }]);

    let module = check_source(sources).expect("check full_dense_expand");
    let info = module
        .entries()
        .iter()
        .find(|e| e.name == "dense_expand")
        .expect("dense_expand");
    let q8 = representation("q8g32s@rows32").expect("q8g32s@rows32");
    let bindings = ElementBindings::new()
        .bind("NW", dense(DType::F32))
        .bind("A", dense(DType::F16))
        .bind("GW", q8)
        .bind("UW", q8);
    let entry = module.entry(info.id, &bindings).expect("instantiate");
    let statics = std::collections::BTreeMap::from([
        ("H".to_string(), 2048u64),
        ("F".to_string(), 8192u64),
        ("GS".to_string(), 0u64),
        ("US".to_string(), 0u64),
    ]);
    let prog = try_lift_entry_with_statics(&entry, AdmitContract::Standard, &statics)
        .expect("lift");
    let target = metal_target(
        "metal-nax",
        vec![
            MmaSpec { m: 32, n: 32, k: 32, a: MmaElem::F16, b: MmaElem::F16, acc: MmaElem::F32, block_scaled: false },
            MmaSpec { m: 32, n: 32, k: 32, a: MmaElem::BF16, b: MmaElem::BF16, acc: MmaElem::F32, block_scaled: false },
            MmaSpec { m: 8, n: 8, k: 32, a: MmaElem::S8, b: MmaElem::S8, acc: MmaElem::S32, block_scaled: false },
            MmaSpec { m: 8, n: 8, k: 8, a: MmaElem::F16, b: MmaElem::F16, acc: MmaElem::F32, block_scaled: false },
            MmaSpec { m: 8, n: 8, k: 8, a: MmaElem::BF16, b: MmaElem::BF16, acc: MmaElem::F32, block_scaled: false },
        ],
    );
    let caps = TargetCapabilities {
        backend: BackendTarget::Metal {
            gpu_family: 10,
            has_simdgroup_matrix: true,
            has_nax_int8: true,
            has_bf16: true,
        },
        batch_m: 128,
    };
    let opts = ScheduleProgramOptions::for_tests().with_row_range(9..129);
    let art = schedule_program_with_options(&prog, &target, caps, &opts).expect("schedule");
    verify_artifact(&art).expect("verify");
    let mut ctx = LoweringContext::default().with_program(&prog);
    for (ord, decl) in prog.tensors.iter().enumerate() {
        ctx.abi.tensor_ordinals.entry(decl.id).or_insert(ord);
    }
    ctx.abi.extent_params.insert((prog.tensors[0].id, 0), 0);
    ctx.abi.extent_params.insert((prog.tensors[4].id, 0), 1);
    for idx in 0..prog.body.params.len() {
        ctx.abi.param_words.insert(seismic_loop_ir::ValId(idx as u32), 2 + idx);
    }

    let mut saw_fused_norm = false;
    let mut nax_contract_count = 0usize;
    for (i, node) in art.step_graph().nodes().iter().enumerate() {
        let StepNode::Kernel(k) = node else { continue };
        let emitter = MslEmitter::new(MslVersion::Metal4_0, &format!("full_de_k{i}"), ctx.direct_launch_abi());
        lower_scheduled_kernel(&emitter, k, &ctx).unwrap_or_else(|e| panic!("k{i} err: {e}"));
        let msl = emitter.finish();
        assert_no_forbidden_metal_intrinsics(&msl);

        if k.graph().nodes.iter().any(|n| matches!(n.kind, ScheduledNodeKind::PartitionedReduce { .. })) {
            saw_fused_norm = true;
            // Every ExactOrderedParallelOut node in the fused 1D row-cooperative
            // select+rms_norm kernel MUST bind its row axis to `tgid.x` (never `tgid.z`!).
            assert!(
                !msl.contains("tgid.z") && !msl.contains("tgid.y"),
                "fused 1D select+rms_norm kernel must NEVER index tgid.y or tgid.z (races row 0 & drops rows >= 1):\n{msl}"
            );
            assert!(
                msl.matches("tgid.x").count() >= 4,
                "expected all 4 fused select+rms_norm stages to bind row = tgid.x:\n{msl}"
            );
            assert!(
                msl.contains("threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);"),
                "fused select+rms_norm kernel must emit device+threadgroup barrier between global scratch write and read:\n{msl}"
            );
            assert!(
                msl.matches("threadgroup_barrier(mem_flags::mem_threadgroup);").count() >= 2,
                "fused select+rms_norm CTA reduction must emit threadgroup barriers around SMEM partial combine:\n{msl}"
            );
            for (_, binding) in &k.coordinate_map().bindings {
                assert!(
                    !matches!(binding, AxisBinding::CtaDirect { dim: GpuAxisDim::Y | GpuAxisDim::Z, .. }),
                    "1D row-cooperative kernel must not bind axes to degenerate Y/Z dims: {:?}",
                    k.coordinate_map().bindings
                );
            }
        }
        if let Some(tp) = k.tile_pipeline() {
            nax_contract_count += 1;
            assert_eq!(tp.tile_m, 32, "NAX tile_m must be 32");
            assert!(
                msl.matches("threadgroup_barrier(mem_flags::mem_threadgroup);").count() >= 2,
                "NAX DequantToSmem kernel must emit threadgroup barriers before and after matmul2d .run():\n{msl}"
            );
        }
    }
    assert!(saw_fused_norm, "expected fused select+rms_norm kernel in dense_expand");
    assert_eq!(nax_contract_count, 2, "expected 2 NAX MMA kernels (gate + up) in dense_expand");
}

#[test]
fn mftsy8_nax_32x32_shared_epilogue_2_subgroups_guards_fragment_ownership_and_keeps_barrier_collective()
{
    use seismic_operand::{
        derive_recipes, BackendTarget, OperandFormat, TargetCapabilities,
    };
    use seismic_loop_ir::WorkDomainId;
    use seismic_schedule::{
        AccessMode, CtaSwizzlePolicy, DispatchGrid, EpilogueFusionPolicy, ExecutionMapping,
        InlineDequantStage, ResourceBudget, ResultEdge, ScheduledGraph, ScheduledNode,
        ScheduledNodeKind, SmemPipelineLayout, TileAsyncLoadKind, TilePipelineSpec, ValueResidency,
        WarpRoleSplit,
    };

    let nax_bf16 = MmaSpec {
        m: 32,
        n: 32,
        k: 32,
        a: MmaElem::BF16,
        b: MmaElem::BF16,
        acc: MmaElem::F32,
        block_scaled: false,
    };
    let metal_caps = TargetCapabilities {
        backend: BackendTarget::Metal {
            gpu_family: 10,
            has_simdgroup_matrix: true,
            has_nax_int8: true,
            has_bf16: true,
        },
        batch_m: 32,
    };
    let bf16_recipe = derive_recipes(
        &OperandFormat::from_registry_name("bf16").unwrap(),
        metal_caps,
    )
    .into_iter()
    .find(|r| r.mma() == Some(nax_bf16))
    .expect("Metal NAX BF16 recipe");

    // Build a 32x32 NAX DirectDeviceTensor kernel with 2 subgroups (128 threads, subgroup_size=64),
    // 1 fragment (m_slices=1, n_slices=1), 4096 B SMEM shared epilogue output.
    let bf16_repr = seismic_lang::registry::dense(DType::BF16);
    let a_tid = seismic_loop_ir::TensorId(0);
    let b_tid = seismic_loop_ir::TensorId(1);
    let prog = seismic_loop_ir::LoopProgram {
        source_hash: 0,
        admit: AdmitContract::Standard,
        params: vec![],
        tensors: vec![
            seismic_loop_ir::TensorDecl {
                id: a_tid,
                role: seismic_loop_ir::TensorRole::Input,
                view: seismic_loop_ir::PhysicalView {
                    storage: seismic_loop_ir::StorageId(0),
                    generation: 0,
                    extents: vec![SymExpr::Const(64), SymExpr::Const(128)],
                    strides: vec![SymExpr::Const(128), SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    decoded_dtype: DType::BF16,
                    repr: bf16_repr,
                    access: seismic_loop_ir::StorageAccess::DeviceRead,
                    slab: None,
                },
            },
            seismic_loop_ir::TensorDecl {
                id: b_tid,
                role: seismic_loop_ir::TensorRole::Input,
                view: seismic_loop_ir::PhysicalView {
                    storage: seismic_loop_ir::StorageId(1),
                    generation: 0,
                    extents: vec![SymExpr::Const(64), SymExpr::Const(128)],
                    strides: vec![SymExpr::Const(128), SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    decoded_dtype: DType::BF16,
                    repr: bf16_repr,
                    access: seismic_loop_ir::StorageAccess::DeviceRead,
                    slab: None,
                },
            },
        ],
        body: seismic_loop_ir::Block {
            scope: seismic_loop_ir::ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![],
            yields: vec![],
            local_scratches: vec![],
        },
        result: seismic_loop_ir::RegionValue::Tuple(vec![]),
        use_edges: vec![],
        work_domains: vec![seismic_loop_ir::WorkDomainRecord {
            id: WorkDomainId(0),
            kind: seismic_loop_ir::WorkDomainKind::Contraction,
            has_observable_side_effect: false,
            status: seismic_loop_ir::WorkDomainStatus::Unassigned,
        }],
    };

    let tp = TilePipelineSpec {
        mma: nax_bf16,
        tile_m: 32,
        tile_n: 32,
        tile_k: 32,
        k_substeps: 1,
        stage_count: 1,
        register_buffered_copy: false,
        a_load: TileAsyncLoadKind::DirectDeviceTensor {
            access_mode: AccessMode::Default,
        },
        b_load: TileAsyncLoadKind::DirectDeviceTensor {
            access_mode: AccessMode::Default,
        },
        a_dequant: InlineDequantStage::None,
        b_dequant: InlineDequantStage::None,
        warp_split: WarpRoleSplit::Uniform {
            warps_m: 1,
            warps_n: 2,
        },
        cta_swizzle: CtaSwizzlePolicy::None,
        smem_layout: SmemPipelineLayout {
            total_bytes: 32 * 32 * 4,
            epilogue_stage_offset: Some(0),
            epilogue_stage_bytes: 32 * 32 * 4,
            ..SmemPipelineLayout::default()
        },
        epilogue: EpilogueFusionPolicy::SharedStageFusedConsumer,
        cpu_reg_tile: None,
        contract_map: None,
    };
    let ownership = tp.fragment_ownership();
    assert_eq!(ownership.tile_fragments(), 1);
    assert_eq!(ownership.active_subgroups(), 1);
    assert!(ownership.has_idle_subgroups());

    let graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                stmts: vec![],
                recipes: vec![(a_tid, bf16_recipe.clone()), (b_tid, bf16_recipe)],
                tile_m: 32,
                tile_n: 32,
                tile_k: 32,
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
                residency: ValueResidency::Shared {
                    smem_offset: 0,
                    layout: seismic_operand::LinearLayoutF2::smem_xor_swizzle_32x4b(),
                },
                consumers: vec![],
            }],
        }],
    };
    let target = metal_target("metal4.0", vec![nax_bf16]);
    let mut target_64 = target;
    target_64.supported_subgroup_sizes = [32, 64];
    let budget = ResourceBudget {
        smem_bytes: 32 * 32 * 4,
        regs_per_thread: 64,
        min_ctas_per_sm: 1,
        required_subgroup_size: Some(64),
    };
    let coord_map = seismic_schedule::ScheduledCoordinateMap {
        root_mode: seismic_schedule::RootExecutionMode::CooperativeTiled,
        subgroup_size: 64,
        bindings: vec![],
        grid_stride_domains: vec![],
    };
    let sync_protocol = seismic_schedule::build_kernel_sync_protocol(
        &graph,
        [128, 1, 1],
        budget,
        &target_64,
        Some(&tp),
        None,
    );
    let mut builder = seismic_schedule::PlanBuilder::new(&prog, target_64.clone());
    builder
        .push_kernel_with_pipeline(
            graph.clone(),
            DispatchGrid::Direct([SymExpr::Const(2), SymExpr::Const(2), SymExpr::Const(1)]),
            [128, 1, 1],
            budget,
            None,
            sync_protocol,
            None,
            coord_map.clone(),
            Some(tp),
        )
        .expect("push priced NAX kernel");
    let artifact = builder
        .finish(seismic_schedule::PlanOptimality::AnalyticalHeuristic { stages: 1 })
        .expect("finish priced artifact");
    let kernel = match &artifact.step_graph().nodes()[0] {
        seismic_schedule::StepNode::Kernel(k) => k,
        other => panic!("expected Kernel step node, got {other:?}"),
    };

    let mut ctx = LoweringContext::default().with_program(&prog);
    ctx.abi.tensor_ordinals = synthetic_tensor_ordinals(2);
    let em = MslEmitter::new(MslVersion::Metal4_0, "mftsy8_nax_32x32_shared_2sg", ctx.direct_launch_abi());
    lower_scheduled_kernel(&em, kernel, &ctx)
        .expect("32x32 NAX shared epilogue with 2 subgroups must lower cleanly");
    let msl = em.finish();

    // 1. Subgroup 1 (ns >= 1) MUST be guarded out of `mma_store_shared` (`.store(`),
    //    and `mma_out` must remain 4096 bytes with zero column-32 OOB store.
    assert!(
        msl.contains("threadgroup uint8_t smem_arena[4096]"),
        "expected exact 4096 B smem_arena allocation:\n{msl}"
    );
    // Find the `.store(` line and verify it is inside an `if (...)` guard (brace depth >= 2)
    // AND that `threadgroup_barrier` is strictly OUTSIDE any `if` (brace depth == 1, top-level kernel body).
    let mut brace_depth = 0i32;
    let mut store_depth = None;
    let mut barrier_depths = Vec::new();
    let mut saw_sg_guard = false;
    for line in msl.lines() {
        let trimmed = line.trim();
        if trimmed.contains("= 0x00000001u;") {
            saw_sg_guard = true;
        }
        if trimmed.contains(".store(") {
            store_depth = Some(brace_depth);
        }
        if trimmed.contains("threadgroup_barrier(") {
            barrier_depths.push(brace_depth);
        }
        for ch in trimmed.chars() {
            match ch {
                '{' => brace_depth += 1,
                '}' => brace_depth -= 1,
                _ => {}
            }
        }
    }
    assert!(
        saw_sg_guard,
        "expected explicit subgroup ownership guard (`< 0x00000001u`) for 1-fragment 2-subgroup tile:\n{msl}"
    );
    let sd = store_depth.expect("expected mma_store_shared `.store(` in MSL");
    assert!(
        sd >= 2,
        "mma_store_shared `.store(` MUST be guarded inside subgroup ownership `if` (depth {sd} < 2):\n{msl}"
    );
    assert!(
        !barrier_depths.is_empty() && barrier_depths.iter().all(|&d| d == 1),
        "threadgroup_barrier MUST remain strictly collective at top-level kernel depth 1, got {barrier_depths:?}:\n{msl}"
    );

    // 2. Removing `tile_pipeline` (unpriced MMA node) MUST fail closed at `PlanBuilder::finish()`
    //    (cannot even construct a verified `ScheduledKernel` without a priced `TilePipelineSpec`).
    let mut builder_unpriced = seismic_schedule::PlanBuilder::new(&prog, target_64);
    builder_unpriced
        .push_kernel_with_pipeline(
            graph,
            DispatchGrid::Direct([SymExpr::Const(2), SymExpr::Const(2), SymExpr::Const(1)]),
            [128, 1, 1],
            budget,
            None,
            seismic_schedule::KernelSyncProtocol::default(),
            None,
            coord_map,
            None,
        )
        .expect("push raw unpriced NAX kernel");
    let err = builder_unpriced
        .finish(seismic_schedule::PlanOptimality::AnalyticalHeuristic { stages: 1 })
        .expect_err("unpriced MMA Contract node (tile_pipeline=None) must fail closed");
    assert!(
        err.contains("priced TilePipelineSpec"),
        "expected priced TilePipelineSpec error, got: {err}"
    );
}

#[test]
fn mftsy8_plain_load_acquire_u64_gets_host_visible_and_never_emits_slot_polling() {
    use seismic_codegen::StorageCoherence;
    use seismic_lang::intrinsics::AtomicOp;
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_loop_ir::{
        Block, ControlScopeId, LoopProgram, MemoryOrdering, PhysicalView, PureBinaryOp, PureExpr,
        RegionValue, Stmt, StmtId, StorageAccess, StorageId, SyncScope, TensorDecl, TensorId,
        TensorRole, ValId, WorkDomainId,
    };
    use seismic_schedule::{
        DispatchGrid, ExecutionMapping, KernelSyncProtocol, PlanBuilder, PlanOptimality,
        ResourceBudget, ScheduledCoordinateMap, ScheduledGraph, ScheduledNode, ScheduledNodeKind,
        StepNode,
    };

    let u64_repr = seismic_lang::registry::dense(DType::U64);
    let u32_repr = seismic_lang::registry::dense(DType::U32);
    let x_tid = TensorId(0);
    let out_tid = TensorId(1);

    // Program: dense u64[1, 2] x; out[0] = (load_acquire_u64(x[0, 0]) == 7) ? 1u32 : 0u32
    let body = Block {
        scope: ControlScopeId(0),
        domain: WorkDomainId(0),
        params: vec![],
        stmts: vec![
            (
                StmtId(0),
                Stmt::Atomic {
                    scope_id: ControlScopeId(0),
                    dst_val: ValId(0),
                    op: AtomicOp::LoadAcquireU64,
                    tensor: x_tid,
                    indices: vec![
                        PureExpr::Const(ReferenceScalar::U32(0)),
                        PureExpr::Const(ReferenceScalar::U32(0)),
                    ],
                    args: vec![],
                    ordering: MemoryOrdering::Acquire,
                    scope: SyncScope::System,
                    dtype: DType::U64,
                    slot_view: None,
                },
            ),
            (
                StmtId(1),
                Stmt::Let {
                    dst: ValId(1),
                    dtype: DType::Bool,
                    expr: PureExpr::Binary {
                        op: PureBinaryOp::Eq,
                        lhs: Box::new(PureExpr::Val(ValId(0))),
                        rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(7))),
                        dtype: DType::Bool,
                    },
                },
            ),
            (
                StmtId(2),
                Stmt::Let {
                    dst: ValId(2),
                    dtype: DType::U32,
                    expr: PureExpr::Select {
                        cond: Box::new(PureExpr::Val(ValId(1))),
                        then_val: Box::new(PureExpr::Const(ReferenceScalar::U32(1))),
                        else_val: Box::new(PureExpr::Const(ReferenceScalar::U32(0))),
                        dtype: DType::U32,
                    },
                },
            ),
            (
                StmtId(3),
                Stmt::Store {
                    scope: ControlScopeId(0),
                    tensor: out_tid,
                    indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                    value: PureExpr::Val(ValId(2)),
                },
            ),
        ],
        yields: vec![],
        local_scratches: vec![],
    };

    let mut prog = LoopProgram {
        source_hash: 0,
        admit: AdmitContract::Standard,
        params: vec![],
        tensors: vec![
            TensorDecl {
                id: x_tid,
                role: TensorRole::Input,
                view: PhysicalView {
                    storage: StorageId(0),
                    generation: 0,
                    extents: vec![SymExpr::Const(1), SymExpr::Const(2)],
                    strides: vec![SymExpr::Const(2), SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    decoded_dtype: DType::U64,
                    repr: u64_repr,
                    access: StorageAccess::DeviceRead,
                    slab: None,
                },
            },
            TensorDecl {
                id: out_tid,
                role: TensorRole::Output,
                view: PhysicalView {
                    storage: StorageId(1),
                    generation: 0,
                    extents: vec![SymExpr::Const(1)],
                    strides: vec![SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    decoded_dtype: DType::U32,
                    repr: u32_repr,
                    access: StorageAccess::DeviceReadWrite,
                    slab: None,
                },
            },
        ],
        body: body.clone(),
        result: RegionValue::Tuple(vec![]),
        use_edges: vec![],
        work_domains: vec![seismic_loop_ir::WorkDomainRecord {
            id: WorkDomainId(0),
            kind: seismic_loop_ir::WorkDomainKind::StraightLine,
            has_observable_side_effect: true,
            status: seismic_loop_ir::WorkDomainStatus::Unassigned,
        }],
    };

    // 1. `finalize_coherence` must promote `x` to `HostRead` (`HostVisible`), NOT `Awaited`!
    prog.finalize_coherence([]);
    assert_eq!(
        prog.tensors[0].view.access,
        StorageAccess::HostRead,
        "plain load_acquire_u64 must promote to HostRead (HostVisible), never StorageAccess::Awaited"
    );

    // 2. `LoweringContext::with_program` must classify `x` as `HostVisible` and NOT in `awaited_tensors`.
    let mut ctx = LoweringContext::default().with_program(&prog);
    ctx.abi.tensor_ordinals = synthetic_tensor_ordinals(2);
    ctx.policy.supports_in_dispatch_host_poll = true;
    assert_eq!(
        ctx.abi.tensor_coherence.get(&x_tid).copied(),
        Some(StorageCoherence::HostVisible)
    );
    assert!(
        !ctx.abi.awaited_tensors.contains(&x_tid),
        "plain load_acquire_u64 tensor must NEVER enter awaited_tensors"
    );

    // 3. Lowering `load_acquire_u64(x[0, 0]) == 7` with `supports_in_dispatch_host_poll = true`
    //    must qualify `x` as `coherent(system)` and must NOT emit slot-polling on `x[0, 1]` (`while`).
    let target = metal_target("metal4.0", vec![]);
    let mut builder = PlanBuilder::new(&prog, target);
    builder
        .push_kernel_with_pipeline(
            ScheduledGraph {
                nodes: vec![ScheduledNode {
                    work_domains: vec![WorkDomainId(0)],
                    kind: ScheduledNodeKind::ControlOrScalar { block: body },
                    mapping: ExecutionMapping::GpuSimt {
                        cta_axes: [0, 1, 2],
                        warp_axis: 0,
                        lane_axis: 1,
                    },
                    outputs: vec![],
                }],
            },
            DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
            [1, 1, 1],
            ResourceBudget {
                regs_per_thread: 32,
                smem_bytes: 0,
                min_ctas_per_sm: 1,
                required_subgroup_size: None,
            },
            None,
            KernelSyncProtocol::default(),
            None,
            ScheduledCoordinateMap {
                root_mode: seismic_schedule::RootExecutionMode::SequentialSingleRoot,
                subgroup_size: 32,
                bindings: vec![],
                grid_stride_domains: vec![],
            },
            None,
        )
        .expect("push plain load_acquire kernel");
    let artifact = builder
        .finish(PlanOptimality::AnalyticalHeuristic { stages: 1 })
        .expect("finish plain load_acquire artifact");
    let kernel = match &artifact.step_graph().nodes()[0] {
        StepNode::Kernel(k) => k,
        other => panic!("expected Kernel step node, got {other:?}"),
    };

    let em = MslEmitter::new(MslVersion::Metal4_0, "mftsy8_plain_load_acquire", ctx.direct_launch_abi());
    lower_scheduled_kernel(&em, kernel, &ctx)
        .expect("plain load_acquire_u64 kernel must lower cleanly");
    let msl = em.finish();
    assert!(
        msl.contains("coherent(system)"),
        "plain load_acquire_u64 buffer must still receive coherent(system) visibility:\n{msl}"
    );
    assert!(
        !msl.contains("while ("),
        "plain load_acquire_u64(x[0,0]) == 7 must NEVER emit a slot-polling while loop on x[0,1]:\n{msl}"
    );
    assert!(
        !msl.contains("9223372036854775808"),
        "plain load_acquire_u64 must NEVER emit SLOT_ANSWER failure sentinel (1 << 63):\n{msl}"
    );
}
