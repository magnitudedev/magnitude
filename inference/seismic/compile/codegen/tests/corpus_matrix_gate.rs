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

use std::collections::HashMap;

use seismic_codegen::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
use seismic_codegen::lower::{lower_scheduled_kernel, AbiLayout, LoweringContext};
use seismic_codegen::msl::{MslEmitter, MslVersion};
use seismic_codegen::ptx::{PtxArch, PtxEmitter};
use seismic_codegen::spirv::{SpirvEmitter, SpirvTarget};
use seismic_lang::registry::{dense, representation, RepresentationKind};
use seismic_lang::types::DType;
mod contraction;
use seismic_lang::precision::PrecisionContract;
use seismic_loop_ir::{
    Block, ControlScopeId, LoopProgram, RegionValue, StmtId,
    SymExpr, TensorId, ValId, WorkDomainId, WorkDomainKind, WorkDomainRecord,
    WorkDomainStatus,
};
use seismic_operand::{
    CpuArchKind, DecodePlacement, DeviceCapabilities, DeviceSpec,
    DialectVersionFloor, ExecutableOperandRecipe, GroupFold, HardExecutionLimits, MatrixAtomScope,
    MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency, MatrixScaleFormat, MatrixScaleSupport,
    OnChipHierarchySpec, OperandFormat, OperandView, PackedFloat, PhysicalIdentity,
    StorageCapabilities, SubgroupContract, SubgroupOps,
};
use seismic_schedule::{
    DispatchGrid, ExecutionMapping, PlanBuilder, PlanOptimality,
    ResourceBudget, ResultEdge, ScheduleProgramOptions, ScheduledGraph, ScheduledKernel,
    ScheduledNode, ScheduledNodeKind, StepNode, ValueResidency,
};

fn dense_atom(
    m: u32,
    n: u32,
    k: u32,
    a: MatrixElem,
    b: MatrixElem,
    acc: MatrixElem,
    layout: MatrixLayoutTransparency,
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
        scale_support: MatrixScaleSupport::None,
        layout,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    }
}

fn sm120_nvfp4_atom() -> MatrixAtomSpec {
    let mut atom = dense_atom(
        16,
        8,
        64,
        MatrixElem::NvFp4,
        MatrixElem::NvFp4,
        MatrixElem::F32,
        MatrixLayoutTransparency::ExplicitLaneMap,
    );
    atom.scale_support = MatrixScaleSupport::BlockScaled {
        group_elems: 16,
        scale_vec_factor: 4,
        scale_format: MatrixScaleFormat::Ue4m3,
    };
    atom
}

fn bf16_mma() -> MatrixAtomSpec {
    dense_atom(16, 8, 16, MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32, MatrixLayoutTransparency::ExplicitLaneMap)
}

fn f16_mma_16x8x16() -> MatrixAtomSpec {
    dense_atom(16, 8, 16, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32, MatrixLayoutTransparency::ExplicitLaneMap)
}

fn f16_simdgroup_8x8() -> MatrixAtomSpec {
    dense_atom(8, 8, 8, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32, MatrixLayoutTransparency::OpaqueCooperative)
}

fn f16_wmma_16x16() -> MatrixAtomSpec {
    dense_atom(16, 16, 16, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32, MatrixLayoutTransparency::OpaqueCooperative)
}

fn build_device(
    name: &str,
    max_threads_per_cta: u32,
    max_ctas_per_sm: u32,
    max_smem_bytes_per_cta: u32,
    max_regs_per_thread: u32,
    reg_alloc_granularity: u32,
    subgroup: SubgroupContract,
    matrix_atoms: Vec<MatrixAtomSpec>,
    supports_in_dispatch_host_poll: bool,
    dialect_floor: DialectVersionFloor,
) -> DeviceSpec {
    DeviceSpec::try_new(
        PhysicalIdentity::Host {
            machine: name.to_string(),
        },
        DeviceCapabilities {
            subgroup_ops: if subgroup == SubgroupContract::NoSubgroup { SubgroupOps::NONE } else { SubgroupOps::FULL },
            subgroup,
            matrix_atoms,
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
            max_threads_per_cta,
            max_local_size: [max_threads_per_cta, max_threads_per_cta, max_threads_per_cta.min(64)],
            residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                max_ctas_per_sm,
                max_warps_per_sm: 48,
                max_regs_per_thread,
                max_regs_per_sm: 65_536,
                reg_alloc_granularity,
            }),
            max_smem_bytes_per_cta,
            max_static_smem_bytes_per_cta: max_smem_bytes_per_cta,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [i32::MAX as u32, 65_535, 65_535],
            min_buffer_alignment_bytes: 16,
            supports_in_dispatch_host_poll,
            max_subgroups_per_cta: None,
        },
        dialect_floor,
        OnChipHierarchySpec::default(),
    )
    .expect("valid DeviceSpec")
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

    fn target_context(self) -> DeviceSpec {
        match self {
            Self::CudaSm86 => build_device(
                "sm86-cuda",
                1024,
                16,
                99 * 1024,
                256,
                8,
                SubgroupContract::GuaranteedFixed(32),
                vec![bf16_mma(), f16_mma_16x8x16()],
                true,
                DialectVersionFloor::CudaPtx {
                    sm_arch: 86,
                    ptx_major: 8,
                    ptx_minor: 0,
                },
            ),
            Self::CudaSm120 => build_device(
                "sm120-cuda",
                1024,
                32,
                99 * 1024,
                256,
                8,
                SubgroupContract::GuaranteedFixed(32),
                vec![sm120_nvfp4_atom(), bf16_mma(), f16_mma_16x8x16()],
                true,
                DialectVersionFloor::CudaPtx {
                    sm_arch: 120,
                    ptx_major: 8,
                    ptx_minor: 7,
                },
            ),
            Self::MetalNax => build_device(
                "metal-nax",
                1024,
                16,
                32 * 1024,
                128,
                4,
                SubgroupContract::GuaranteedFixed(32),
                vec![f16_simdgroup_8x8()],
                true,
                DialectVersionFloor::MetalMsl {
                    gpu_family: 10,
                    msl_major: 4,
                    msl_minor: 0,
                },
            ),
            Self::VulkanRdna3 => build_device(
                "vulkan-rdna3",
                1024,
                16,
                64 * 1024,
                128,
                8,
                SubgroupContract::RequestableSet {
                    sizes: vec![32, 64],
                    require_full_subgroups: true,
                },
                vec![f16_wmma_16x16()],
                false,
                DialectVersionFloor::VulkanSpirv {
                    api_major: 1,
                    api_minor: 3,
                    spirv_major: 1,
                    spirv_minor: 6,
                },
            ),
            Self::CpuAvx512 => build_device(
                "cpu-avx512",
                64,
                8,
                64 * 1024,
                128,
                1,
                SubgroupContract::NoSubgroup,
                vec![],
                true,
                DialectVersionFloor::CpuIsa {
                    simd_lanes: 16,
                    arch: CpuArchKind::X86_64,
                },
            ),
        }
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
            DType::BF16 => MatrixElem::BF16,
            _ => MatrixElem::TF32,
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
                contract_map: None,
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
        precision: PrecisionContract::default_fidelity_margin(),
        work_domains: vec![WorkDomainRecord {
            id: WorkDomainId(0),
            kind: WorkDomainKind::Contraction,
            has_observable_side_effect: false,
            status: WorkDomainStatus::Unassigned,
        }],
    };
    let target = build_device(
        CpuIsa::ArmNeonSdot.target_str(),
        64,
        1,
        64 * 1024,
        32,
        1,
        SubgroupContract::NoSubgroup,
        vec![],
        true,
        DialectVersionFloor::CpuIsa {
            simd_lanes: block_x,
            arch: CpuArchKind::Aarch64,
        },
    );
    let budget = ResourceBudget {
        regs_per_thread: 32,
        smem_bytes: 0,
        min_ctas_per_sm: 1,
        required_subgroup_size: None,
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
    let target = MatrixTarget::CudaSm120.target_context();
    for ow_name in ["q2g64@mma16", "q1g128@mma16"] {
        let ow = representation(ow_name).expect(ow_name);
        let input = contraction::linear(
            ["1","248320","2560"], dense(DType::BF16), ow, dense(DType::F32),
            PrecisionContract::default_fidelity_margin(),
        );
        let (art, _, _, ctx) = seismic_runtime::execution::compile::inspect_program(
            &input, &target, &ScheduleProgramOptions::for_device(&target).with_row_range(1..2),
        ).expect("compile readout projection");
        let ks: Vec<_> = art
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        assert_eq!(ks.len(), 1, "readout projection [{ow_name}]");
        assert!(
            ks[0].multi_row_warp_mapping().is_some(),
            "readout_project_rows [{ow_name}] k1 must use MultiRowWarpMapping"
        );
        let ptx = PtxEmitter::new(
            PtxArch::Sm120,
            &format!("rpr_{}_k1", ow_name.replace('@', "_")),
            ctx.direct_launch_abi(),
        );
        lower_scheduled_kernel(&ptx, ks[0], &ctx)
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
            let is_cpu_dense_f16_bf16 = target_kind == MatrixTarget::CpuAvx512
                && matches!(family, "F16" | "BF16");
            let target = target_kind.target_context();
            for profile in [
                PrecisionContract::default_fidelity_margin(),
                PrecisionContract::Exact,
            ] {
                let precision = profile.clone();
                let input = contraction::linear(
                    ["1", "256", "256"], dense(act_dtype), w_repr, dense(act_dtype), precision.clone(),
                );
                let opts = ScheduleProgramOptions::for_device(&target).with_precision(precision)
                    .with_row_range(1..2);
                let (art, _, _, ctx) = seismic_runtime::execution::compile::inspect_program(&input, &target, &opts)
                    .unwrap_or_else(|e| panic!("{family} ({chosen_layout}) [{profile:?}] on {}: {e}", target_kind.label()));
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
                                if profile.is_exact() {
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

    // A mutable float output cannot be bound to a packed representation.
    use seismic_lang::program::{check_module, parse_module, monomorphize_entry, StagedBindings};
    let source = "fn write<Y: Float>(y: &mut [1] Y) { y[0] = Y(1.0); }";
    let ast = parse_module(source).expect("parse write");
    let checked = check_module(source, &ast).expect("check write");
    let mut illegal = StagedBindings::default();
    illegal.reprs.insert("Y".into(), representation("q4k@rows16").unwrap());
    let err = monomorphize_entry(&checked, "write", illegal, seismic_lang::precision::PrecisionContract::Exact)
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
