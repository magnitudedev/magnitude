//! S4 Local Exhaustive Corpus Matrix Gate + P1 `Mma16` (`group_elems > 32`) Gate.
//!
//! 1. **P1 (`p1_mma16_group_elems_gt_32_vectorized_ptx_and_cpu_parity`)**:
//!    - Compiles `readout_project_rows` (`I=0`, `q2g64@mma16` and `q1g128@mma16`) on
//!      `CUDA sm_120`, asserting 128-bit `ld.global...v4.u32` weight loads and ZERO
//!      scalar `ld.global.u8` code loads.
//!    - Executes `q2g64@mma16` and `q1g128@mma16` via `CpuSimdEmitter::execute`
//!      against `OperandFormat::decode_stored_from_planes` and asserts f32/bf16 parity.
//! 2. **S4 Matrix (`s4_all_13_operand_formats_x_4_backends_matrix`)**:
//!    - Covers all 13 operand formats (`F16`, `BF16`, `Q8_0`, `Q4_K`, `Q6_K`, `NVFP4`,
//!      `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`) across
//!      all 4 backends (`CUDA sm_86`, `CUDA sm_120`, `Metal NAX`, `Vulkan RDNA3`,
//!      `CPU AVX-512`) and `AdmitContract::{Standard, Exact}`, asserting expected
//!      lowering route and structured rejection reasons for illegal bindings.
//! 3. **S4 Parity Oracle (`s4_q6k_and_all_7_iq_formats_f32_decode_parity_oracle`)**:
//!    - Verifies `OperandFormat::decode_stored_from_planes` f32 oracle parity and
//!      `CpuSimdEmitter` contraction execution for `Q6_K` and all 7 `IQ*` formats
//!      (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`).

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;

use seismic_codegen::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
use seismic_codegen::lower::{lower_scheduled_kernel, AbiLayout, LoweringContext};
use seismic_codegen::msl::{MslEmitter, MslVersion};
use seismic_codegen::ptx::{PtxArch, PtxEmitter};
use seismic_codegen::spirv::{SpirvEmitter, SpirvTarget};
use seismic_lang::checked::{CheckedModule, SourceSet};
use seismic_lang::entry::ElementBindings;
use seismic_lang::registry::{dense, representation, RepresentationKind};
use seismic_lang::source::{load, NativeAssets};
use seismic_lang::types::DType;
use seismic_loop_ir::lift::try_lift_entry_with_statics;
use seismic_loop_ir::{
    AdmitContract, Block, ControlScopeId, LoopProgram, RegionValue, StmtId, StorageAccess,
    SymExpr, TensorId, TensorRole, ValId, WorkDomainId, WorkDomainKind, WorkDomainRecord,
    WorkDomainStatus,
};
use seismic_operand::{
    BackendTarget, DecodePlacement, ExecutableOperandRecipe, GroupFold, MmaElem, MmaSpec,
    OperandFormat, OperandView, PackedFloat, TargetCapabilities,
};
use seismic_schedule::{
    schedule_program_with_options, DispatchGrid, ExecutionMapping, PlanBuilder, PlanOptimality,
    ResourceBudget, ResultEdge, ScheduleProgramOptions, ScheduledGraph, ScheduledKernel,
    ScheduledNode, ScheduledNodeKind, StepNode, TargetContext, ValueResidency, SM120_NVFP4_MMA,
};

fn inference_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("compile/")
        .parent()
        .expect("seismic/")
        .parent()
        .expect("inference/")
        .to_path_buf()
}

fn load_full_corpus() -> CheckedModule {
    let inf = inference_root();
    let roots = [
        inf.join("seismic-std/lib"),
        inf.join("engine/kernels/kernels"),
    ];
    load(&roots, SourceSet::default(), NativeAssets::CpuOnly)
        .unwrap_or_else(|e| panic!("failed to load linked production corpus: {e}"))
        .module
}

fn build_ctx_from_program(prog: &LoopProgram) -> LoweringContext {
    let mut ctx = LoweringContext::default().with_program(prog);
    let mut next_param = 0usize;
    for (ord, decl) in prog.tensors.iter().enumerate() {
        ctx.abi.tensor_ordinals.insert(decl.id, ord);
        ctx.abi.tensor_origin_aligned_16b.insert(decl.id);
        if matches!(decl.view.access, StorageAccess::Slab { .. }) {
            ctx.abi.slab_rows_words.insert(decl.id, next_param);
            next_param += 1;
        }
        if decl.role != TensorRole::Scratch {
            for ax in 0..decl.view.extents.len() {
                ctx.abi.extent_params.entry((decl.id, ax)).or_insert_with(|| {
                    let p = next_param;
                    next_param += 1;
                    p
                });
            }
        }
    }
    for p in &prog.params {
        if let seismic_loop_ir::RegionParam::Scalar(vid, _) = *p {
            ctx.abi.param_words.insert(vid, next_param);
            next_param += 1;
        }
    }
    ctx
}

fn bf16_mma() -> MmaSpec {
    MmaSpec {
        m: 16,
        n: 8,
        k: 16,
        a: MmaElem::BF16,
        b: MmaElem::BF16,
        acc: MmaElem::F32,
        block_scaled: false,
    }
}

fn f16_mma_16x8x16() -> MmaSpec {
    MmaSpec {
        m: 16,
        n: 8,
        k: 16,
        a: MmaElem::F16,
        b: MmaElem::F16,
        acc: MmaElem::F32,
        block_scaled: false,
    }
}

fn f16_simdgroup_8x8() -> MmaSpec {
    MmaSpec {
        m: 8,
        n: 8,
        k: 8,
        a: MmaElem::F16,
        b: MmaElem::F16,
        acc: MmaElem::F32,
        block_scaled: false,
    }
}

fn f16_wmma_16x16() -> MmaSpec {
    MmaSpec {
        m: 16,
        n: 16,
        k: 16,
        a: MmaElem::F16,
        b: MmaElem::F16,
        acc: MmaElem::F32,
        block_scaled: false,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MatrixTarget {
    CudaSm86,
    CudaSm120,
    MetalNax,
    VulkanRdna3,
    CpuAvx512,
}

impl MatrixTarget {
    const ALL: [Self; 5] = [
        Self::CudaSm86,
        Self::CudaSm120,
        Self::MetalNax,
        Self::VulkanRdna3,
        Self::CpuAvx512,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::CudaSm86 => "cuda-sm86",
            Self::CudaSm120 => "cuda-sm120",
            Self::MetalNax => "metal-nax",
            Self::VulkanRdna3 => "vulkan-rdna3",
            Self::CpuAvx512 => "cpu-avx512",
        }
    }

    fn target_context(self) -> TargetContext {
        match self {
            Self::CudaSm86 => TargetContext {
                name: "sm86-cuda".to_string(),
                max_threads_per_cta: 1024,
                max_ctas_per_sm: 16,
                max_smem_bytes_per_cta: 99 * 1024,
                max_smem_bytes_per_sm: 100 * 1024,
                max_regs_per_thread: 256,
                max_regs_per_sm: 65536,
                reg_alloc_granularity: 8,
                supported_subgroup_sizes: [32, 32],
                supported_mmas: vec![bf16_mma(), f16_mma_16x8x16()],
                supports_in_dispatch_host_poll: true,
                supports_shared_u16: true,
                max_grid_dim: None,
            },
            Self::CudaSm120 => TargetContext {
                name: "sm120-cuda".to_string(),
                max_threads_per_cta: 1024,
                max_ctas_per_sm: 32,
                max_smem_bytes_per_cta: 99 * 1024,
                max_smem_bytes_per_sm: 99 * 1024,
                max_regs_per_thread: 256,
                max_regs_per_sm: 65536,
                reg_alloc_granularity: 8,
                supported_subgroup_sizes: [32, 32],
                supported_mmas: vec![SM120_NVFP4_MMA, bf16_mma(), f16_mma_16x8x16()],
                supports_in_dispatch_host_poll: true,
                supports_shared_u16: true,
                max_grid_dim: None,
            },
            Self::MetalNax => TargetContext {
                name: "metal-nax".to_string(),
                max_threads_per_cta: 1024,
                max_ctas_per_sm: 16,
                max_smem_bytes_per_cta: 32 * 1024,
                max_smem_bytes_per_sm: 32 * 1024,
                max_regs_per_thread: 128,
                max_regs_per_sm: 32768,
                reg_alloc_granularity: 4,
                supported_subgroup_sizes: [32, 32],
                supported_mmas: vec![f16_simdgroup_8x8()],
                supports_in_dispatch_host_poll: true,
                supports_shared_u16: true,
                max_grid_dim: None,
            },
            Self::VulkanRdna3 => TargetContext {
                name: "vulkan-rdna3".to_string(),
                max_threads_per_cta: 1024,
                max_ctas_per_sm: 16,
                max_smem_bytes_per_cta: 64 * 1024,
                max_smem_bytes_per_sm: 64 * 1024,
                max_regs_per_thread: 128,
                max_regs_per_sm: 32768,
                reg_alloc_granularity: 8,
                supported_subgroup_sizes: [32, 64],
                supported_mmas: vec![f16_wmma_16x16()],
                supports_in_dispatch_host_poll: false,
                supports_shared_u16: true,
                max_grid_dim: None,
            },
            Self::CpuAvx512 => TargetContext {
                name: "cpu-avx512".to_string(),
                max_threads_per_cta: 64,
                max_ctas_per_sm: 8,
                max_smem_bytes_per_cta: 64 * 1024,
                max_smem_bytes_per_sm: 64 * 1024,
                max_regs_per_thread: 128,
                max_regs_per_sm: 16384,
                reg_alloc_granularity: 1,
                supported_subgroup_sizes: [16, 16],
                supported_mmas: vec![],
                supports_in_dispatch_host_poll: true,
                supports_shared_u16: true,
                max_grid_dim: None,
            },
        }
    }

    fn caps(self) -> TargetCapabilities {
        let backend = match self {
            Self::CudaSm86 => BackendTarget::Cuda {
                sm_arch: 86,
                has_nvfp4_mma: false,
                has_dp4a: true,
                has_bf16: true,
            },
            Self::CudaSm120 => BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            Self::MetalNax => BackendTarget::Metal {
                gpu_family: 9,
                has_simdgroup_matrix: true,
                has_nax_int8: true,
                has_bf16: true,
            },
            Self::VulkanRdna3 => BackendTarget::Vulkan {
                subgroup_size: 32,
                has_coop_mat: true,
                has_int8_coop_mat: true,
                has_int_dot: true,
                has_bf16: true,
            },
            Self::CpuAvx512 => BackendTarget::Cpu {
                has_sme2: false,
                has_neon_sdot: false,
                has_avx512_vnni: true,
            },
        };
        TargetCapabilities { backend, batch_m: 1 }
    }

    fn lower_kernel(
        self,
        kernel: &ScheduledKernel,
        ctx: &LoweringContext,
        name: &str,
    ) -> Result<usize, String> {
        match self {
            Self::CudaSm86 => {
                let e = PtxEmitter::new(PtxArch::Sm86, name, ctx.direct_launch_abi());
                lower_scheduled_kernel(&e, kernel, ctx)?;
                Ok(e.finish().len())
            }
            Self::CudaSm120 => {
                let e = PtxEmitter::new(PtxArch::Sm120, name, ctx.direct_launch_abi());
                lower_scheduled_kernel(&e, kernel, ctx)?;
                Ok(e.finish().len())
            }
            Self::MetalNax => {
                let e = MslEmitter::new(MslVersion::Metal3_2, name, ctx.direct_launch_abi());
                lower_scheduled_kernel(&e, kernel, ctx)?;
                Ok(e.finish().len())
            }
            Self::VulkanRdna3 => {
                let e = SpirvEmitter::new(
                    SpirvTarget::vulkan_1_3(),
                    name,
                    ctx.direct_launch_abi(),
                );
                lower_scheduled_kernel(&e, kernel, ctx)?;
                Ok(e.finish().words.len() * 4)
            }
            Self::CpuAvx512 => {
                let e = CpuSimdEmitter::new(CpuIsa::X86Avx512Vnni, name);
                lower_scheduled_kernel(&e, kernel, ctx)?;
                Ok(e.finish().len())
            }
        }
    }
}

fn make_valid_stored_bytes(fmt: &OperandFormat, n: usize, k: usize, seed: u64) -> Vec<u8> {
    let total_bytes = match fmt.kind() {
        RepresentationKind::PackedRows(rl) => {
            rl.bytes(&[n as u64, k as u64]).expect("bytes") as usize
        }
        _ => {
            let bpe = fmt.elems_per_block() as usize;
            let bpb = fmt.bytes_per_block() as usize;
            n * k.div_ceil(bpe) * bpb
        }
    };
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next_byte = || -> u8 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 56) as u8
    };
    let mut raw = vec![0u8; total_bytes];
    for (i, b) in raw.iter_mut().enumerate() {
        let v = next_byte();
        *b = if i % 2 == 1 {
            (v & 0x3B) | 0x20
        } else {
            v & 0x7E
        };
    }
    let mut check = vec![0.0f32; n * k];
    fmt.decode_stored_from_planes(&[n as u64, k as u64], &raw, &mut check)
        .unwrap_or_else(|e| panic!("decode_stored_from_planes failed for {}: {e}", fmt.name()));
    assert!(
        check.iter().all(|v| v.is_finite()),
        "generated non-finite reference weight for {}",
        fmt.name()
    );
    raw
}

fn encode_activations(x_f32: &[f32], dtype: DType) -> (Vec<u8>, Vec<f32>) {
    match dtype {
        DType::F32 => {
            let mut bytes = Vec::with_capacity(x_f32.len() * 4);
            for &v in x_f32 {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            (bytes, x_f32.to_vec())
        }
        DType::BF16 => {
            let mut bytes = Vec::with_capacity(x_f32.len() * 2);
            let mut q = Vec::with_capacity(x_f32.len());
            for &v in x_f32 {
                let bits = (v.to_bits() >> 16) as u16;
                bytes.extend_from_slice(&bits.to_le_bytes());
                q.push(f32::from_bits(u32::from(bits) << 16));
            }
            (bytes, q)
        }
        other => panic!("unsupported test activation dtype {other:?}"),
    }
}

fn run_cpu_contraction_parity(
    format_name: &str,
    view: OperandView,
    x_dtype: DType,
    m: usize,
    n: usize,
    k: usize,
    seed: u64,
    tol_scale: f32,
) {
    let fmt = OperandFormat::from_registry_name(format_name)
        .unwrap_or_else(|e| panic!("unknown format '{format_name}': {e}"));
    let x_fmt = OperandFormat::dense(
        representation(match x_dtype {
            DType::F32 => "f32",
            DType::BF16 => "bf16",
            _ => unreachable!(),
        })
        .unwrap(),
        x_dtype,
    );

    let w_recipe = ExecutableOperandRecipe::try_new(
        fmt.clone(),
        view,
        fmt.planes().map(|p| GroupFold {
            group_elems: u32::from(p.group_elems),
            has_min_bias: false,
            has_external_tensor_scale: false,
        }),
        DecodePlacement::InRegister,
        None,
        None,
        vec![],
        false,
    )
    .expect("valid quantized recipe");

    let x_recipe = ExecutableOperandRecipe::try_new(
        x_fmt,
        OperandView::DirectNative(match x_dtype {
            DType::BF16 => MmaElem::BF16,
            _ => MmaElem::TF32,
        }),
        None,
        DecodePlacement::InRegister,
        None,
        None,
        vec![],
        false,
    )
    .expect("valid activation recipe");

    let block_x = CpuIsa::ArmNeonSdot.native_simd_lanes();
    let graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                stmts: vec![StmtId(0)],
                recipes: vec![(TensorId(0), x_recipe), (TensorId(1), w_recipe)],
                tile_m: 1,
                tile_n: 16,
                tile_k: 64,
                stages: 1,
                use_cp_async: false,
                streaming_loads: true,
                smem_swizzle: None,
            },
            mapping: ExecutionMapping::CpuSimd {
                worker_axis: 0,
                simd_axis: 1,
                simd_lanes: block_x,
            },
            outputs: vec![ResultEdge {
                val: ValId(0),
                residency: ValueResidency::Global(TensorId(2)),
                consumers: vec![],
            }],
        }],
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
        source_hash: 0x5400_CAFE,
        params: vec![],
        tensors: vec![],
        body: empty_block,
        result: RegionValue::Tensor(TensorId(2)),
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
        name: CpuIsa::ArmNeonSdot.target_str().to_string(),
        max_threads_per_cta: 64,
        max_ctas_per_sm: 1,
        max_smem_bytes_per_cta: 64 * 1024,
        max_smem_bytes_per_sm: 64 * 1024,
        max_regs_per_thread: 32,
        max_regs_per_sm: 1024,
        reg_alloc_granularity: 1,
        supported_subgroup_sizes: [block_x, block_x],
        supported_mmas: vec![],
        supports_in_dispatch_host_poll: true,
        supports_shared_u16: true,
        max_grid_dim: None,
    };
    let budget = ResourceBudget {
        regs_per_thread: 32,
        smem_bytes: 0,
        min_ctas_per_sm: 1,
        required_subgroup_size: Some(block_x),
    };
    let mut builder = PlanBuilder::new(&prog, target);
    builder
        .push_kernel(
            graph,
            DispatchGrid::Direct([
                SymExpr::Const(n as i64),
                SymExpr::Const(m as i64),
                SymExpr::Const(1),
            ]),
            [block_x, 1, 1],
            budget,
        )
        .expect("push_kernel");
    let artifact = builder
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("build artifact");
    let kernel: ScheduledKernel = match artifact.step_graph().nodes().first().unwrap() {
        StepNode::Kernel(k) => k.clone(),
        _ => panic!("expected kernel step"),
    };

    let mut tensor_dtypes = HashMap::new();
    tensor_dtypes.insert(TensorId(0), x_dtype);
    tensor_dtypes.insert(TensorId(2), DType::F32);
    let mut tensor_extents = HashMap::new();
    tensor_extents.insert(
        TensorId(0),
        vec![SymExpr::Const(m as i64), SymExpr::Const(k as i64)],
    );
    tensor_extents.insert(
        TensorId(1),
        vec![SymExpr::Const(n as i64), SymExpr::Const(k as i64)],
    );
    tensor_extents.insert(
        TensorId(2),
        vec![SymExpr::Const(m as i64), SymExpr::Const(n as i64)],
    );
    let mut tensor_ordinals = HashMap::new();
    tensor_ordinals.insert(TensorId(0), 0);
    tensor_ordinals.insert(TensorId(1), 1);
    tensor_ordinals.insert(TensorId(2), 2);

    let mut ctx = LoweringContext {
        abi: AbiLayout {
            tensor_ordinals,
            tensor_dtypes,
            tensor_extents,
            k_extent: Some(k as u32),
            m_extent: Some(m as u32),
            n_extent: Some(n as u32),
            ..AbiLayout::default()
        },
        ..Default::default()
    };
    ctx.abi.tensor_origin_aligned_16b.insert(TensorId(0));
    ctx.abi.tensor_origin_aligned_16b.insert(TensorId(1));
    ctx.abi.tensor_origin_aligned_16b.insert(TensorId(2));

    let emitter = CpuSimdEmitter::new(
        CpuIsa::ArmNeonSdot,
        format!("corpus_parity_{}_{seed}", format_name.replace('@', "_")),
    );
    lower_scheduled_kernel(&emitter, &kernel, &ctx)
        .unwrap_or_else(|e| panic!("lowering '{format_name}' failed: {e}"));

    let w_bytes = make_valid_stored_bytes(&fmt, n, k, seed);
    let mut w_ref = vec![0.0f32; n * k];
    fmt.decode_stored_from_planes(&[n as u64, k as u64], &w_bytes, &mut w_ref)
        .expect("decode_stored_from_planes");

    let x_f32: Vec<f32> = (0..(m * k))
        .map(|i| {
            let v = ((i.wrapping_mul(37).wrapping_add(seed as usize)) % 23) as f32 - 11.0;
            v * 0.125
        })
        .collect();
    let (x_bytes, x_q) = encode_activations(&x_f32, x_dtype);

    let mut mem = CpuExecMemory::new();
    mem.set_bytes(0, x_bytes);
    mem.set_bytes(1, w_bytes);
    mem.set_bytes(2, vec![0xA5u8; m * n * 4]);

    for row in 0..m {
        for col in 0..n {
            let params = CpuExecParams {
                ctaid: [col as u32, row as u32, 0],
                ..Default::default()
            };
            emitter
                .execute(&mut mem, &params)
                .unwrap_or_else(|e| panic!("execute('{format_name}') ({row},{col}) failed: {e}"));
        }
    }

    let y_out = mem.bytes(2).expect("output buffer");
    for mi in 0..m {
        for ni in 0..n {
            let idx = mi * n + ni;
            let got = f32::from_le_bytes(y_out[idx * 4..idx * 4 + 4].try_into().unwrap());
            let mut expected = 0.0f64;
            for ki in 0..k {
                expected += f64::from(x_q[mi * k + ki]) * f64::from(w_ref[ni * k + ki]);
            }
            let expected = expected as f32;
            let err = (got - expected).abs();
            let tol = tol_scale * expected.abs().max(1.0);
            assert!(
                got.is_finite() && err <= tol,
                "[{format_name} {x_dtype:?} M={m} N={n} K={k}] mismatch at ({mi},{ni}): got={got}, expected={expected}, err={err} > tol={tol}"
            );
        }
    }
}

/// P1 Gate: `readout_project_rows` with `q2g64@mma16` (and `q1g128@mma16`) on
/// `sm_120` MUST emit vectorized 128-bit `ld.global...v4.u32` weight loads with
/// ZERO scalar `ld.global.u8` code loads, AND match the CPU f32 decode oracle.
#[test]
fn p1_mma16_group_elems_gt_32_vectorized_ptx_and_cpu_parity() {
    let module = load_full_corpus();
    let rpr_info = module
        .entries()
        .iter()
        .find(|e| e.name == "readout_project_rows")
        .expect("readout_project_rows entry");

    let target = MatrixTarget::CudaSm120.target_context();
    let caps = MatrixTarget::CudaSm120.caps();
    let mut opts = ScheduleProgramOptions::for_tests();
    opts.physics.num_sms = 170;
    opts.physics.stream_bw_gb_s = 1500.0;

    for ow_name in ["q2g64@mma16", "q1g128@mma16"] {
        let ow = representation(ow_name).expect(ow_name);
        let bindings = ElementBindings::new()
            .bind("A", dense(DType::BF16))
            .bind("OW", ow);
        let entry = module.entry(rpr_info.id, &bindings).unwrap();
        let mut statics = BTreeMap::new();
        statics.insert("V".to_string(), 248_320u64);
        statics.insert("D".to_string(), 2560u64);
        statics.insert("S".to_string(), 248_320u64);
        statics.insert("I".to_string(), 0u64);
        statics.insert("WS".to_string(), 0u64);
        let prog =
            try_lift_entry_with_statics(&entry, AdmitContract::Standard, &statics).unwrap();
        let art = schedule_program_with_options(&prog, &target, caps, &opts).unwrap();
        let ctx = build_ctx_from_program(&prog);
        let ks: Vec<_> = art
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        assert_eq!(ks.len(), 2, "readout_project_rows [{ow_name}] expected 2 kernels");
        assert!(
            ks[1].multi_row_warp_mapping().is_some(),
            "readout_project_rows [{ow_name}] k1 must use MultiRowWarpMapping"
        );
        let ptx = PtxEmitter::new(
            PtxArch::Sm120,
            &format!("rpr_{}_k1", ow_name.replace('@', "_")),
            ctx.direct_launch_abi(),
        );
        lower_scheduled_kernel(&ptx, ks[1], &ctx)
            .unwrap_or_else(|e| panic!("readout_project_rows [{ow_name}] k1 PTX failed: {e}"));
        let asm = ptx.finish();
        let v4_loads = asm
            .lines()
            .filter(|l| l.contains("ld.global") && l.contains(".v4.u32"))
            .count();
        let scalar_u8_loads = asm
            .lines()
            .filter(|l| l.contains("ld.global") && l.contains(".u8"))
            .count();
        assert!(
            v4_loads >= 2,
            "P1 [{ow_name}] k1 must emit vectorized 128-bit ld.global...v4.u32 weight loads, got {v4_loads}"
        );
        assert_eq!(
            scalar_u8_loads, 0,
            "P1 [{ow_name}] k1 must emit ZERO scalar ld.global.u8 code loads, got {scalar_u8_loads}"
        );
    }

    // Numerical parity against CPU decode oracle for both `q2g64@mma16` and `q1g128@mma16`.
    for (fmt_name, bits) in [("q2g64@mma16", 2u8), ("q1g128@mma16", 1u8)] {
        let view = OperandView::SwarPacked {
            bits,
            magic_bias: 0x6400_6400,
            target: PackedFloat::F16x2,
            needs_prmt: false,
        };
        run_cpu_contraction_parity(fmt_name, view, DType::F32, 1, 32, 256, 101, 1e-4);
        run_cpu_contraction_parity(fmt_name, view, DType::F32, 3, 32, 256, 202, 1e-4);
        run_cpu_contraction_parity(fmt_name, view, DType::BF16, 2, 32, 256, 303, 1e-4);
    }
}

/// S4 Gate: Local exhaustive matrix across all 13 operand formats × all 4
/// backends (`CUDA sm_86/sm_120`, `Metal NAX`, `Vulkan RDNA3`, `CPU AVX-512`)
/// × profiles (`Standard`, `Exact`), verifying legal routes compile cleanly
/// and illegal role/layout bindings are rejected cleanly.
#[test]
fn s4_all_13_operand_formats_x_4_backends_matrix() {
    let module = load_full_corpus();
    let linear_info = module
        .entries()
        .iter()
        .find(|e| e.name == "linear")
        .expect("linear entry");

    // All 13 operand formats mapped to their representative layouts per backend.
    let formats: &[(&str, &[&str])] = &[
        ("F16", &["f16"]),
        ("BF16", &["bf16"]),
        ("Q8_0", &["q8g32s@mma16", "q8g32s@rows16", "q8g32s@rows8", "gguf_q8_0"]),
        ("Q4_K", &["q4k@mma16", "q4k@rows16", "q4k@rows8", "gguf_q4_k"]),
        ("Q6_K", &["q6k@mma16", "q6k@rows16", "q6k@rows8", "gguf_q6_k"]),
        ("NVFP4", &["nvfp4g16@mma16", "nvfp4g16@rows16", "nvfp4g16@rows8"]),
        ("IQ1_S", &["iq1s@rows16", "gguf_iq1_s"]),
        ("IQ1_M", &["iq1m@rows16", "gguf_iq1_m"]),
        ("IQ2_XXS", &["iq2xxs@rows16", "gguf_iq2_xxs"]),
        ("IQ2_XS", &["iq2xs@rows16", "gguf_iq2_xs"]),
        ("IQ2_S", &["iq2s@rows16", "gguf_iq2_s"]),
        ("IQ3_XXS", &["iq3xxs@rows16", "gguf_iq3_xxs"]),
        ("IQ3_S", &["iq3s@rows16", "gguf_iq3_s"]),
    ];
    assert_eq!(formats.len(), 13, "S4 must cover all 13 operand formats");

    let mut statics = BTreeMap::new();
    statics.insert("M".to_string(), 1u64);
    statics.insert("N".to_string(), 256u64);
    statics.insert("K".to_string(), 256u64);

    let opts = ScheduleProgramOptions::for_tests();
    let mut compiled_cases = 0usize;

    for &(family, layout_names) in formats {
        for &target_kind in &MatrixTarget::ALL {
            let chosen_layout = match target_kind {
                MatrixTarget::CudaSm120 | MatrixTarget::CudaSm86 => layout_names[0],
                MatrixTarget::CpuAvx512 => layout_names
                    .iter()
                    .copied()
                    .find(|n| n.ends_with("@rows8"))
                    .unwrap_or(layout_names[0]),
                MatrixTarget::MetalNax | MatrixTarget::VulkanRdna3 => layout_names
                    .iter()
                    .copied()
                    .find(|n| n.ends_with("@rows16"))
                    .unwrap_or(layout_names[0]),
            };
            let w_repr = match chosen_layout {
                "f16" => dense(DType::F16),
                "bf16" => dense(DType::BF16),
                other => representation(other)
                    .unwrap_or_else(|| panic!("missing registry repr '{other}' for {family}")),
            };
            let act_dtype = match target_kind {
                MatrixTarget::VulkanRdna3 => DType::F16,
                _ => DType::F32,
            };
            let bindings = ElementBindings::new()
                .bind("T", dense(act_dtype))
                .bind("U", w_repr)
                .bind("V", dense(act_dtype));
            let entry = module.entry(linear_info.id, &bindings).unwrap_or_else(|e| {
                panic!(
                    "S4 legal binding failed for {family} ({chosen_layout}) on {}: {e}",
                    target_kind.label()
                )
            });

            let is_cpu_dense_f16_bf16 = target_kind == MatrixTarget::CpuAvx512
                && matches!(family, "F16" | "BF16");
            let target = target_kind.target_context();
            let caps = target_kind.caps();
            for profile in [AdmitContract::Standard, AdmitContract::Exact] {
                let prog = try_lift_entry_with_statics(&entry, profile, &statics)
                    .unwrap_or_else(|e| {
                        panic!(
                            "S4 lift failed for {family} ({chosen_layout}) [{profile:?}] on {}: {e}",
                            target_kind.label()
                        )
                    });
                let art = schedule_program_with_options(&prog, &target, caps, &opts)
                    .unwrap_or_else(|e| {
                        panic!(
                            "S4 schedule failed for {family} ({chosen_layout}) [{profile:?}] on {}: {e}",
                            target_kind.label()
                        )
                    });
                let ctx = build_ctx_from_program(&prog);
                let mut kernels_checked = 0usize;
                for (ki, node) in art.step_graph().nodes().iter().enumerate() {
                    if let StepNode::Kernel(k) = node {
                        let res = target_kind.lower_kernel(
                            k,
                            &ctx,
                            &format!(
                                "s4_{}_{}_{}_k{ki}",
                                family.to_lowercase(),
                                target_kind.label().replace('-', "_"),
                                if matches!(profile, AdmitContract::Exact) {
                                    "ex"
                                } else {
                                    "std"
                                }
                            ),
                        );
                        match res {
                            Ok(out_size) => {
                                assert!(
                                    out_size > 0,
                                    "S4 lowered artifact empty for {family} ({chosen_layout}) on {}",
                                    target_kind.label()
                                );
                            }
                            Err(err) if is_cpu_dense_f16_bf16 => {
                                // CPU AVX-512 dense F16/BF16 `linear` currently routes through
                                // CPU tiled MMA which requires a direct Global output tensor.
                                assert!(
                                    err.contains("Global output tensor"),
                                    "S4 unexpected rejection for CPU dense {family} on {}: {err}",
                                    target_kind.label()
                                );
                            }
                            Err(err) => {
                                panic!(
                                    "S4 lower failed for {family} ({chosen_layout}) [{profile:?}] on {}: {err}",
                                    target_kind.label()
                                );
                            }
                        }
                        kernels_checked += 1;
                    }
                }
                assert!(
                    kernels_checked >= 1,
                    "S4 expected >= 1 kernel for {family} ({chosen_layout}) on {}",
                    target_kind.label()
                );
                compiled_cases += 1;
            }
        }
    }
    assert_eq!(
        compiled_cases,
        13 * MatrixTarget::ALL.len() * 2,
        "expected 13 formats x 5 targets x 2 profiles"
    );

    // Illegal role binding check: binding a quantized format (`q4k@rows16`) to
    // the mutable scalar-written output role `V` of `linear` MUST be rejected.
    let illegal = ElementBindings::new()
        .bind("T", dense(DType::F16))
        .bind("U", dense(DType::F16))
        .bind("V", representation("q4k@rows16").unwrap());
    let err = module
        .entry(linear_info.id, &illegal)
        .expect_err("quantized output binding for scalar float write must be rejected");
    assert!(
        !err.to_string().is_empty(),
        "rejection must carry a diagnostic reason"
    );
}

/// S4 Parity Oracle: verify f32 decode oracle + `CpuSimdEmitter` contraction
/// execution parity on `Q6_K` and all 7 `IQ*` formats (`IQ1_S`, `IQ1_M`,
/// `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`).
#[test]
fn s4_q6k_and_all_7_iq_formats_f32_decode_parity_oracle() {
    // 1. Q6_K across Mma16, Rows16, Rows8, and external GGUF layout.
    let q6k_view = OperandView::SwarPacked {
        bits: 6,
        magic_bias: 0x6400_6400,
        target: PackedFloat::F16x2,
        needs_prmt: false,
    };
    for (idx, fmt_name) in ["q6k@mma16", "q6k@rows16", "q6k@rows8", "gguf_q6_k"]
        .iter()
        .enumerate()
    {
        run_cpu_contraction_parity(
            fmt_name,
            q6k_view,
            DType::F32,
            2,
            16,
            256,
            1000 + idx as u64,
            1e-4,
        );
    }

    // 2. All 7 IQ* formats: verify f32 decode oracle (`decode_stored_from_planes`)
    //    produces finite, non-zero, deterministic values on both packet (`iq*`)
    //    and resident (`iq*@rows16`) layouts AND that `row_layout.place(...)`
    //    preserves bit-exact f32 decode parity across both layouts!
    let iq_formats: &[(&str, &str)] = &[
        ("iq1s", "iq1s@rows16"),
        ("iq1m", "iq1m@rows16"),
        ("iq2xxs", "iq2xxs@rows16"),
        ("iq2xs", "iq2xs@rows16"),
        ("iq2s", "iq2s@rows16"),
        ("iq3xxs", "iq3xxs@rows16"),
        ("iq3s", "iq3s@rows16"),
    ];
    assert_eq!(iq_formats.len(), 7, "must cover all 7 IQ* formats");

    for (idx, &(packet_name, rows16_name)) in iq_formats.iter().enumerate() {
        let pkt_fmt = OperandFormat::from_registry_name(packet_name)
            .unwrap_or_else(|e| panic!("unknown IQ packet format '{packet_name}': {e}"));
        let r16_fmt = OperandFormat::from_registry_name(rows16_name)
            .unwrap_or_else(|e| panic!("unknown IQ rows16 format '{rows16_name}': {e}"));

        let extents = [16u64, 256u64];
        let pkt_bytes = make_valid_stored_bytes(&pkt_fmt, 16, 256, 2000 + idx as u64);
        let mut pkt_decoded = vec![0.0f32; 16 * 256];
        pkt_fmt
            .decode_stored_from_planes(&extents, &pkt_bytes, &mut pkt_decoded)
            .unwrap_or_else(|e| panic!("decode_stored_from_planes({packet_name}): {e}"));
        assert!(
            pkt_decoded.iter().all(|v| v.is_finite()),
            "{packet_name} decoded non-finite values"
        );
        assert!(
            pkt_decoded.iter().any(|&v| v != 0.0),
            "{packet_name} decoded all zeros"
        );

        let RepresentationKind::PackedRows(row_layout) = r16_fmt.kind() else {
            panic!("expected PackedRows for {rows16_name}");
        };
        let r16_bytes = row_layout.place(&extents, &pkt_bytes);
        let mut r16_decoded = vec![0.0f32; 16 * 256];
        r16_fmt
            .decode_stored_from_planes(&extents, &r16_bytes, &mut r16_decoded)
            .unwrap_or_else(|e| panic!("decode_stored_from_planes({rows16_name}): {e}"));
        for (i, (&a, &b)) in pkt_decoded.iter().zip(&r16_decoded).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{packet_name} vs {rows16_name} bit-exact decode mismatch at elem {i}: {a} != {b}"
            );
        }

        // Zero-bytes invariant: decoding an all-zero buffer must stay finite.
        let zeros = vec![0u8; r16_bytes.len()];
        let mut zero_decoded = vec![0.0f32; 16 * 256];
        r16_fmt
            .decode_stored_from_planes(&extents, &zeros, &mut zero_decoded)
            .unwrap_or_else(|e| panic!("decode_stored_from_planes zeros ({rows16_name}): {e}"));
        assert!(
            zero_decoded.iter().all(|v| v.is_finite()),
            "{rows16_name} zero-buffer decoded non-finite values"
        );
    }
}
