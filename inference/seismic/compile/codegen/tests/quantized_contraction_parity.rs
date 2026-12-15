//! Bit-exact execution parity tests for general metadata-driven quantized
//! contraction (`lower_contract_swar` / `lower_contract_quantized`) executed
//! via `CpuSimdEmitter::execute` against `OperandFormat::decode_stored_from_planes`.
//!
//! Covers:
//! - `q4k@mma16`, `q6k@mma16`, `q5k@mma16`, `q3k@mma16`, `q2k@mma16`
//! - `q8g32s@mma16`, `mxfp8g32@mma16`, `nvfp4g16@mma16`
//! - `q4k@rows16`, `q4k@rows32`, and contiguous `gguf_q4_k` / `gguf_q4_0`
//! - Zero-weight = 0.0 and zero-input = 0.0 invariants
//! - Batched `M > 1` (`ctaid_y`) and non-tile-multiple `N` (`ctaid_x`)
//! - Narrow activation dtypes (`F32`, `F16`, `BF16`).

use std::collections::HashMap;

use seismic_codegen::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
use seismic_codegen::lower::{lower_scheduled_kernel, LoweringContext};
use seismic_lang::registry::{self, RepresentationKind};
use seismic_lang::types::DType;
use seismic_loop_ir::{
    Block, ControlScopeId, LoopProgram, RegionValue, StmtId, SymExpr, TensorId,
    ValId, WorkDomainId, WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
};
use seismic_operand::{
    CpuArchKind, DecodePlacement, DeviceCapabilities, DeviceSpec, DialectVersionFloor,
    ExecutableOperandRecipe, GroupFold, HardExecutionLimits, HostNode, MatrixAtomScope,
    MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency, MatrixScaleSupport, MemoryBackingKind,
    MemoryLevelSpec, NarrowCode, OnChipHierarchySpec, OperandFormat, OperandView, PackedFloat,
    PhysicalIdentity, StorageCapabilities, SubgroupContract, SubgroupOps,
};
use seismic_schedule::{
    DispatchGrid, ExecutionMapping, LaunchLocalSmemLayout, PlanBuilder, PlanOptimality,
    ResourceBudget, ResultEdge, ScheduledGraph, ScheduledKernel, ScheduledNode, ScheduledNodeKind,
    StepNode, ValueResidency,
};

mod contraction;
use seismic_lang::precision::PrecisionContract;

fn test_atom(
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

fn smem_slot_bytes(layout: &LaunchLocalSmemLayout, id: &str) -> u32 {
    layout
        .allocations
        .iter()
        .find(|a| a.id == id)
        .map_or(0, |a| a.byte_len)
}

fn test_device_spec(
    name: impl Into<String>,
    max_threads_per_cta: u32,
    max_ctas_per_sm: u32,
    max_smem_bytes_per_cta: u32,
    max_regs_per_thread: u32,
    reg_alloc_granularity: u32,
    subgroup_sizes: [u32; 2],
    matrix_atoms: Vec<MatrixAtomSpec>,
    supports_in_dispatch_host_poll: bool,
    supports_shared_u16: bool,
    max_grid_dim: Option<[u32; 3]>,
    dialect_floor: DialectVersionFloor,
    hierarchy: OnChipHierarchySpec,
) -> DeviceSpec {
    let subgroup = if subgroup_sizes[0] <= 1 && subgroup_sizes[1] <= 1 {
        SubgroupContract::NoSubgroup
    } else if subgroup_sizes[0] == subgroup_sizes[1] {
        SubgroupContract::GuaranteedFixed(subgroup_sizes[0])
    } else {
        SubgroupContract::RequestableSet {
            sizes: vec![subgroup_sizes[0], subgroup_sizes[1]],
            require_full_subgroups: true,
        }
    };
    DeviceSpec::try_new(
        PhysicalIdentity::Host {
            machine: name.into(),
        },
        DeviceCapabilities {
            subgroup_ops: if subgroup == SubgroupContract::NoSubgroup { SubgroupOps::NONE } else { SubgroupOps::FULL },
            subgroup,
            matrix_atoms,
            packed_dots: Vec::new(),
            storage: StorageCapabilities {
                workgroup_16bit: supports_shared_u16,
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
            max_threads_per_cta: max_threads_per_cta.max(1),
            max_local_size: [
                max_threads_per_cta.max(1),
                max_threads_per_cta.max(1),
                max_threads_per_cta.max(1).min(64),
            ],
            residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                max_ctas_per_sm: max_ctas_per_sm.max(1),
                max_warps_per_sm: 48,
                max_regs_per_thread: max_regs_per_thread.max(1),
                max_regs_per_sm: 65_536,
                reg_alloc_granularity: reg_alloc_granularity.max(1),
            }),
            max_smem_bytes_per_cta,
            max_static_smem_bytes_per_cta: max_smem_bytes_per_cta,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: max_grid_dim.unwrap_or([i32::MAX as u32, 65_535, 65_535]),
            min_buffer_alignment_bytes: 16,
            supports_in_dispatch_host_poll,
            max_subgroups_per_cta: None,
        },
        dialect_floor,
        hierarchy,
    )
    .expect("valid test DeviceSpec")
}

fn test_cpu_device(name: impl Into<String>, max_threads_per_cta: u32, sg: u32, max_regs: u32) -> DeviceSpec {
    let name_str = name.into();
    let arch = if name_str.contains("x86") || name_str.contains("avx") {
        CpuArchKind::X86_64
    } else {
        CpuArchKind::Aarch64
    };
    test_device_spec(
        name_str,
        max_threads_per_cta,
        1,
        64 * 1024,
        max_regs,
        1,
        [1, 1],
        vec![],
        true,
        true,
        None,
        DialectVersionFloor::CpuIsa { arch, simd_lanes: sg },
        OnChipHierarchySpec::default(),
    )
}

fn test_cuda_sm120_calibrated_hierarchy() -> OnChipHierarchySpec {
    OnChipHierarchySpec {
        memory_levels: vec![
            MemoryLevelSpec {
                role: seismic_operand::MemoryLevelRole::Workgroup,
                level_name: "smem".to_string(),
                backing: MemoryBackingKind::Dedicated,
                capacity_bytes: Some(98_304),
                shared_pool_id: None,
            },
            MemoryLevelSpec {
                role: seismic_operand::MemoryLevelRole::L2,
                level_name: "l2".to_string(),
                backing: MemoryBackingKind::Dedicated,
                capacity_bytes: Some(96 * 1024 * 1024),
                shared_pool_id: None,
            },
            MemoryLevelSpec {
                role: seismic_operand::MemoryLevelRole::Dram,
                level_name: "dram".to_string(),
                backing: MemoryBackingKind::Dedicated,
                capacity_bytes: Some(32 * 1024 * 1024 * 1024),
                shared_pool_id: None,
            },
        ],
        shared_pools: Vec::new(),
        host_numa_node: HostNode::Node(0),
        execution_domain_ids: (0..170).collect(),
    }
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = bits & 0x007F_FFFF;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7C00
    } else {
        sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
    }
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = i32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let f = (mant as f32) * 2.0f32.powi(-24);
        return if sign != 0 { -f } else { f };
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    let f_exp = ((exp - 15 + 127) as u32) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

fn f32_to_bf16_bits(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}

fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Deterministic PRNG producing finite, well-scaled byte patterns for stored
/// quantized tensors (avoiding NaN/Inf in F16 super-scales and E4M3/E8M0/UE4M3).
fn make_valid_stored_bytes(fmt: &OperandFormat, n: usize, k: usize, seed: u64) -> Vec<u8> {
    let total_bytes = match fmt.kind() {
        RepresentationKind::PackedRows(rl) => rl.bytes(&[n as u64, k as u64]).expect("bytes") as usize,
        _ => {
            let bpe = fmt.elems_per_block() as usize;
            let bpb = fmt.bytes_per_block() as usize;
            n * k.div_ceil(bpe) * bpb
        }
    };
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next_byte = || -> u8 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 56) as u8
    };

    // Keep bytes in a safe subset: for F16 scales we want exponents in 0x20..0x3C (small finite),
    // and for E8M0/UE4M3/E4M3 we avoid 0x7F and 0xFF (NaN).
    let mut raw = vec![0u8; total_bytes];
    for (i, b) in raw.iter_mut().enumerate() {
        let v = next_byte();
        // Restrict high byte of any 16-bit half so F16 scales are finite (exp < 31, never NaN/Inf)
        // and never 0x7F / 0xFF (NaN in E4M3/UE4M3/E8M0).
        *b = if i % 2 == 1 {
            (v & 0x3B) | 0x20
        } else {
            v & 0x7E
        };
    }

    // Verify `decode_stored_from_planes` produces all finite values.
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
        DType::F16 => {
            let mut bytes = Vec::with_capacity(x_f32.len() * 2);
            let mut quantized = Vec::with_capacity(x_f32.len());
            for &v in x_f32 {
                let h = f32_to_f16_bits(v);
                bytes.extend_from_slice(&h.to_le_bytes());
                quantized.push(f16_bits_to_f32(h));
            }
            (bytes, quantized)
        }
        DType::BF16 => {
            let mut bytes = Vec::with_capacity(x_f32.len() * 2);
            let mut quantized = Vec::with_capacity(x_f32.len());
            for &v in x_f32 {
                let h = f32_to_bf16_bits(v);
                bytes.extend_from_slice(&h.to_le_bytes());
                quantized.push(bf16_bits_to_f32(h));
            }
            (bytes, quantized)
        }
        other => panic!("unsupported test activation dtype {other:?}"),
    }
}

fn run_quantized_contraction_case(
    format_name: &str,
    view: OperandView,
    x_dtype: DType,
    m: usize,
    n: usize,
    k: usize,
    w_bytes: &[u8],
    x_f32: &[f32],
    seed_tag: &str,
) -> (ScheduledKernel, LoweringContext) {
    let fmt = OperandFormat::from_registry_name(format_name)
        .unwrap_or_else(|e| panic!("unknown format '{format_name}': {e}"));
    let x_fmt = OperandFormat::dense(
        registry::representation(match x_dtype {
            DType::F32 => "f32",
            DType::F16 => "f16",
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
            DType::F16 => MatrixElem::F16,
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
                simd_lanes: CpuIsa::ArmNeonSdot.native_simd_lanes(),
            },
            outputs: vec![ResultEdge {
                val: ValId(0),
                residency: ValueResidency::Global(TensorId(2)),
                consumers: vec![],
            }],
        }],
    };

    let block_x = CpuIsa::ArmNeonSdot.native_simd_lanes();
    let empty_block = Block {
        scope: ControlScopeId(0),
        domain: WorkDomainId(0),
        params: vec![],
        stmts: vec![],
        yields: vec![],
        local_scratches: Vec::new(),
    };
    let prog = LoopProgram {
        source_hash: 0xC900_91AD,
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
    let target = test_cpu_device(CpuIsa::ArmNeonSdot.target_str(), 64, 4, 32);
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

    let ctx = LoweringContext {
                  abi: seismic_codegen::lower::AbiLayout {
                      tensor_ordinals,
                      tensor_dtypes,
                      tensor_extents,
                      k_extent: Some(k as u32),
                      m_extent: Some(m as u32),
                      n_extent: Some(n as u32),
                      ..seismic_codegen::lower::AbiLayout::default()
                  },
                  ..Default::default()
              };

    let emitter = CpuSimdEmitter::new(
        CpuIsa::ArmNeonSdot,
        format!("contract_{format_name}_{seed_tag}"),
    );
    lower_scheduled_kernel(&emitter, &kernel, &ctx)
        .unwrap_or_else(|e| panic!("lower failed for {format_name} ({seed_tag}): {e}"));

    let (x_bytes, x_ref) = encode_activations(x_f32, x_dtype);

    let mut mem = CpuExecMemory::new();
    mem.set_bytes(0, x_bytes);
    mem.set_bytes(1, w_bytes.to_vec());
    mem.set_bytes(2, vec![0xA5u8; m * n * 4]);

    for row in 0..m {
        for col in 0..n {
            let params = CpuExecParams {
                ctaid: [col as u32, row as u32, 0],
                ..Default::default()
            };
            emitter
                .execute(&mut mem, &params)
                .unwrap_or_else(|e| panic!("execute failed for {format_name} ({row},{col}): {e}"));
        }
    }
    let out_bytes = mem.bytes(2).expect("output buffer").to_vec();

    // Reference: `OperandFormat::decode_stored_from_planes` dot product.
    let mut w_decoded = vec![0.0f32; n * k];
    fmt.decode_stored_from_planes(&[n as u64, k as u64], w_bytes, &mut w_decoded)
        .expect("reference decode_stored_from_planes");

    for row in 0..m {
        for col in 0..n {
            let mut expected = 0.0f64;
            for kk in 0..k {
                expected += f64::from(w_decoded[col * k + kk]) * f64::from(x_ref[row * k + kk]);
            }
            let expected = expected as f32;
            let idx = (row * n + col) * 4;
            let actual = f32::from_le_bytes([
                out_bytes[idx],
                out_bytes[idx + 1],
                out_bytes[idx + 2],
                out_bytes[idx + 3],
            ]);
            let diff = (actual - expected).abs();
            let tol = 1e-4 * expected.abs().max(1.0);
            assert!(
                diff <= tol,
                "{format_name} ({seed_tag}) mismatch at ({row}, {col}): actual={actual} expected={expected} diff={diff} tol={tol}"
            );
            if expected == 0.0 {
                assert_eq!(
                    actual, 0.0,
                    "{format_name} ({seed_tag}) zero-fixture at ({row}, {col}) produced nonzero {actual}"
                );
            }
        }
    }
    (kernel, ctx)
}

fn make_activations(m: usize, k: usize, seed: u64) -> Vec<f32> {
    let mut state = seed ^ 0xD1B5_4A32_D192_ED03;
    (0..m * k)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = ((state >> 40) as u32) as f32 / ((1u32 << 24) as f32);
            (u - 0.5) * 2.0
        })
        .collect()
}

#[test]
fn quantized_contraction_parity_all_mma16_and_block_formats() {
    let cases: &[(&str, OperandView, DType, usize, usize, usize)] = &[
        (
            "q4k@mma16",
            OperandView::SwarPacked {
                bits: 4,
                magic_bias: 0x6400_6400,
                target: PackedFloat::F16x2,
                needs_prmt: false,
            },
            DType::BF16,
            3,
            19,
            512,
        ),
        (
            "q6k@mma16",
            OperandView::SwarPacked {
                bits: 6,
                magic_bias: 0x5400_5400,
                target: PackedFloat::F16x2,
                needs_prmt: false,
            },
            DType::BF16,
            2,
            17,
            512,
        ),
        (
            "q5k@mma16",
            OperandView::SwarPacked {
                bits: 5,
                magic_bias: 0x6400_6400,
                target: PackedFloat::F16x2,
                needs_prmt: false,
            },
            DType::F16,
            2,
            16,
            256,
        ),
        (
            "q3k@mma16",
            OperandView::SwarPacked {
                bits: 3,
                magic_bias: 0x5400_5400,
                target: PackedFloat::F16x2,
                needs_prmt: false,
            },
            DType::F32,
            1,
            16,
            256,
        ),
        (
            "q2k@mma16",
            OperandView::SwarPacked {
                bits: 2,
                magic_bias: 0x5400_5400,
                target: PackedFloat::F16x2,
                needs_prmt: false,
            },
            DType::F32,
            1,
            16,
            256,
        ),
        (
            "q8g32s@mma16",
            OperandView::DirectNative(MatrixElem::S8),
            DType::F16,
            2,
            19,
            256,
        ),
        (
            "mxfp8g32@mma16",
            OperandView::NativeUnpack {
                from: NarrowCode::E4M3,
                to: PackedFloat::F16x2,
            },
            DType::BF16,
            2,
            17,
            256,
        ),
        (
            "nvfp4g16@mma16",
            OperandView::SwarPacked {
                bits: 4,
                magic_bias: 0x6400_6400,
                target: PackedFloat::F16x2,
                needs_prmt: false,
            },
            DType::F16,
            2,
            17,
            256,
        ),
        (
            "q4k@rows16",
            OperandView::SwarPacked {
                bits: 4,
                magic_bias: 0x6400_6400,
                target: PackedFloat::F16x2,
                needs_prmt: false,
            },
            DType::F32,
            2,
            5,
            256,
        ),
        (
            "q4k@rows32",
            OperandView::SwarPacked {
                bits: 4,
                magic_bias: 0x6400_6400,
                target: PackedFloat::F16x2,
                needs_prmt: false,
            },
            DType::BF16,
            1,
            33,
            256,
        ),
        (
            "gguf_q4_k",
            OperandView::SwarPacked {
                bits: 4,
                magic_bias: 0x6400_6400,
                target: PackedFloat::F16x2,
                needs_prmt: false,
            },
            DType::F32,
            2,
            4,
            512,
        ),
        (
            "gguf_q6_k",
            OperandView::SwarPacked {
                bits: 4,
                magic_bias: 0x6400_6400,
                target: PackedFloat::F16x2,
                needs_prmt: false,
            },
            DType::F32,
            2,
            5,
            512,
        ),
        (
            "gguf_q8_0",
            OperandView::SwarPacked {
                bits: 8,
                magic_bias: 0x6400_6400,
                target: PackedFloat::F16x2,
                needs_prmt: false,
            },
            DType::F16,
            2,
            5,
            128,
        ),
        (
            "gguf_nvfp4",
            OperandView::SwarPacked {
                bits: 4,
                magic_bias: 0x6400_6400,
                target: PackedFloat::F16x2,
                needs_prmt: false,
            },
            DType::BF16,
            2,
            5,
            256,
        ),
        (
            "gguf_q5_k",
            OperandView::SwarPacked {
                bits: 4,
                magic_bias: 0x6400_6400,
                target: PackedFloat::F16x2,
                needs_prmt: false,
            },
            DType::F32,
            1,
            3,
            256,
        ),
        (
            "gguf_q3_k",
            OperandView::SwarPacked {
                bits: 2,
                magic_bias: 0x6400_6400,
                target: PackedFloat::F16x2,
                needs_prmt: false,
            },
            DType::F32,
            1,
            3,
            256,
        ),
        (
            "gguf_q2_k",
            OperandView::SwarPacked {
                bits: 2,
                magic_bias: 0x6400_6400,
                target: PackedFloat::F16x2,
                needs_prmt: false,
            },
            DType::F32,
            1,
            3,
            256,
        ),
        (
            "gguf_q4_1",
            OperandView::SwarPacked {
                bits: 4,
                magic_bias: 0x6400_6400,
                target: PackedFloat::F16x2,
                needs_prmt: false,
            },
            DType::F16,
            2,
            4,
            128,
        ),
        (
            "gguf_q4_0",
            OperandView::SwarPacked {
                bits: 4,
                magic_bias: 0x6400_6400,
                target: PackedFloat::F16x2,
                needs_prmt: false,
            },
            DType::F16,
            2,
            4,
            128,
        ),
        (
            "q6k@rows16",
            OperandView::SwarPacked {
                bits: 4,
                magic_bias: 0x6400_6400,
                target: PackedFloat::F16x2,
                needs_prmt: false,
            },
            DType::F32,
            1,
            5,
            256,
        ),
        (
            "q8g32s@rows16",
            OperandView::SwarPacked {
                bits: 8,
                magic_bias: 0x6400_6400,
                target: PackedFloat::F16x2,
                needs_prmt: false,
            },
            DType::BF16,
            1,
            5,
            128,
        ),
        (
            "nvfp4g16@rows16",
            OperandView::SwarPacked {
                bits: 4,
                magic_bias: 0x6400_6400,
                target: PackedFloat::F16x2,
                needs_prmt: false,
            },
            DType::F16,
            1,
            5,
            128,
        ),
    ];

    for (idx, &(fmt_name, view, x_dtype, m, n, k)) in cases.iter().enumerate() {
        let fmt = OperandFormat::from_registry_name(fmt_name).unwrap();
        let w_bytes = make_valid_stored_bytes(&fmt, n, k, 1000 + idx as u64);
        let x_vals = make_activations(m, k, 2000 + idx as u64);

        // 1. Random non-trivial weights and activations.
        run_quantized_contraction_case(fmt_name, view, x_dtype, m, n, k, &w_bytes, &x_vals, "rand");

        // 2. Zero activations -> exact 0.0 output (catches missing bias subtraction).
        let x_zero = vec![0.0f32; m * k];
        run_quantized_contraction_case(
            fmt_name, view, x_dtype, m, n, k, &w_bytes, &x_zero, "zero_x",
        );

        // 3. Zero weight bytes -> exact 0.0 output (all scales = 0.0, except E8M0 where 0 = 2^-127).
        if !fmt_name.starts_with("mxfp8") {
            let w_zero = vec![0u8; w_bytes.len()];
            run_quantized_contraction_case(
                fmt_name, view, x_dtype, m, n, k, &w_zero, &x_vals, "zero_w",
            );
        }
    }
}

#[test]
fn quantized_contraction_multi_row_warp_tiled_parity() {
    // Exercise multi-row-per-warp cooperative dispatch (`CeilDiv(N, tile_n)`) with
    // non-tile-multiple `N = 13`, `tile_n = 8`, `block_x = 16` (4 subgroups of 4 lanes,
    // 2 rows per subgroup) sharing preloaded `X` registers.
    let formats = [
        ("gguf_q4_k", 13usize, 512usize, DType::F32),
        ("gguf_q6_k", 13, 512, DType::F32),
        ("gguf_q8_0", 13, 128, DType::F16),
        ("gguf_nvfp4", 13, 256, DType::BF16),
        ("q4k@rows16", 13, 512, DType::F32),
        ("q4k@mma16", 77, 512, DType::BF16),
        ("q5k@mma16", 77, 512, DType::BF16),
        ("q6k@mma16", 77, 512, DType::BF16),
        ("q8g32s@mma16", 77, 512, DType::BF16),
        ("nvfp4g16@mma16", 77, 512, DType::BF16),
    ];

    let tile_n = 4u32;
    let block_x = CpuIsa::ArmNeonSdot.native_simd_lanes(); // 1 subgroup of 4 lanes, 4 rows per subgroup
    for (idx, &(fmt_name, n, k, x_dtype)) in formats.iter().enumerate() {
        let fmt = OperandFormat::from_registry_name(fmt_name).unwrap();
        let x_fmt = OperandFormat::dense(
            registry::representation(match x_dtype {
                DType::F32 => "f32",
                DType::F16 => "f16",
                DType::BF16 => "bf16",
                _ => unreachable!(),
            })
            .unwrap(),
            x_dtype,
        );
        let w_bytes = make_valid_stored_bytes(&fmt, n, k, 5000 + idx as u64);
        let x_f32 = make_activations(1, k, 6000 + idx as u64);
        let (x_bytes, x_ref) = encode_activations(&x_f32, x_dtype);

        let w_recipe = ExecutableOperandRecipe::try_new(
            fmt.clone(),
            OperandView::SwarPacked {
                bits: 4,
                magic_bias: 0x6400_6400,
                target: PackedFloat::F16x2,
                needs_prmt: false,
            },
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
        .unwrap();
        let x_recipe = ExecutableOperandRecipe::try_new(
            x_fmt,
            OperandView::DirectNative(MatrixElem::TF32),
            None,
            DecodePlacement::InRegister,
            None,
            None,
            vec![],
            false,
        )
        .unwrap();

        let graph = ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::Contract {
                    contract_map: None,
                    stmts: vec![StmtId(0)],
                    recipes: vec![(TensorId(0), x_recipe), (TensorId(1), w_recipe)],
                    tile_m: 1,
                    tile_n,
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
            source_hash: 0xC900_92AE,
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
        let target = test_cpu_device(CpuIsa::ArmNeonSdot.target_str(), 64, 4, 32);
        let budget = ResourceBudget {
            regs_per_thread: 32,
            smem_bytes: 0,
            min_ctas_per_sm: 1,
            required_subgroup_size: None,
        };
        let mut builder = PlanBuilder::new(&prog, target);
        builder
            .push_kernel_with_multi_row_warp_mapping(
                graph,
                DispatchGrid::Direct([
                    SymExpr::CeilDiv(
                        Box::new(SymExpr::Const(n as i64)),
                        Box::new(SymExpr::Const(i64::from(tile_n))),
                    ),
                    SymExpr::Const(1),
                    SymExpr::Const(1),
                ]),
                [block_x, 1, 1],
                budget,
                Some(seismic_schedule::MultiRowWarpMapping {
                    logical_n: SymExpr::Const(n as i64),
                    tile_n,
                    rows_per_warp: tile_n / (block_x / 4),
                    subgroup_size: 4,
                    code_word_schedule: seismic_schedule::CodeWordSchedule::FullSubblockPreload,
                    access_mode: seismic_schedule::AccessMode::Streaming,
                    row_layout: seismic_schedule::WarpRowLayout::Contiguous,
                    tile_m: 1,
                    logical_m: SymExpr::Const(1),
                    segments: Vec::new(),
                }),
            )
            .unwrap();
        let artifact = builder
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 1,
            })
            .unwrap();
        let kernel = match artifact.step_graph().nodes().first().unwrap() {
            StepNode::Kernel(k) => k.clone(),
            _ => panic!("expected kernel"),
        };

        let mut tensor_dtypes = HashMap::new();
        tensor_dtypes.insert(TensorId(0), x_dtype);
        tensor_dtypes.insert(TensorId(2), DType::F32);
        let mut tensor_extents = HashMap::new();
        tensor_extents.insert(TensorId(0), vec![SymExpr::Const(1), SymExpr::Const(k as i64)]);
        tensor_extents.insert(TensorId(1), vec![SymExpr::Const(n as i64), SymExpr::Const(k as i64)]);
        tensor_extents.insert(TensorId(2), vec![SymExpr::Const(1), SymExpr::Const(n as i64)]);

        let mut tensor_ordinals = HashMap::new();
        tensor_ordinals.insert(TensorId(0), 0);
        tensor_ordinals.insert(TensorId(1), 1);
        tensor_ordinals.insert(TensorId(2), 2);

        let ctx = LoweringContext {
                      abi: seismic_codegen::lower::AbiLayout {
                          tensor_ordinals,
                          tensor_dtypes,
                          tensor_extents,
                          k_extent: Some(k as u32),
                          m_extent: Some(1),
                          n_extent: Some(n as u32),
                          ..seismic_codegen::lower::AbiLayout::default()
                      },
                      ..Default::default()
                  };
        let emitter = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, format!("tiled_{fmt_name}"));
        lower_scheduled_kernel(&emitter, &kernel, &ctx).expect("lower tiled");

        let mut mem = CpuExecMemory::new();
        mem.set_bytes(0, x_bytes);
        mem.set_bytes(1, w_bytes.clone());
        mem.set_bytes(2, vec![0xA5u8; n * 4]);
        let grid_x = n.div_ceil(tile_n as usize);
        for cta_x in 0..grid_x {
            let params = CpuExecParams {
                ctaid: [cta_x as u32, 0, 0],
                ..Default::default()
            };
            emitter.execute(&mut mem, &params).expect("execute tiled");
        }
        let out_bytes = mem.bytes(2).unwrap();
        let mut w_ref = vec![0.0f32; n * k];
        fmt.decode_stored_from_planes(&[n as u64, k as u64], &w_bytes, &mut w_ref).unwrap();
        for col in 0..n {
            let got = f32::from_le_bytes(out_bytes[col * 4..(col + 1) * 4].try_into().unwrap());
            let expected: f32 = (0..k).map(|j| w_ref[col * k + j] * x_ref[j]).sum();
            let err = (got - expected).abs();
            let tol = 1e-3 + 1e-4 * expected.abs();
            assert!(
                err <= tol,
                "tiled multi-row mismatch for {fmt_name} col={col}: got={got}, expected={expected}, err={err}"
            );
        }
    }
}

#[test]
fn quantized_contraction_vectorized_swar_isa_audit() {
    use seismic_codegen::msl::{MslEmitter, MslVersion};
    use seismic_codegen::ptx::{PtxArch, PtxEmitter};
    use seismic_codegen::spirv::{SpirvEmitter, SpirvTarget, SPIRV_MAGIC};

    for fmt_name in ["gguf_q4_k", "gguf_q6_k", "gguf_q8_0", "gguf_nvfp4", "q4k@rows16"] {
        let fmt = OperandFormat::from_registry_name(fmt_name).unwrap();
        let x_fmt = OperandFormat::dense(registry::representation("f32").unwrap(), DType::F32);
        let w_recipe = ExecutableOperandRecipe::try_new(
            fmt.clone(),
            OperandView::SwarPacked {
                bits: 4,
                magic_bias: 0x6400_6400,
                target: PackedFloat::F16x2,
                needs_prmt: false,
            },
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
        .unwrap();
        let x_recipe = ExecutableOperandRecipe::try_new(
            x_fmt,
            OperandView::DirectNative(MatrixElem::TF32),
            None,
            DecodePlacement::InRegister,
            None,
            None,
            vec![],
            false,
        )
        .unwrap();

        let graph = ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::Contract {
                    contract_map: None,
                    stmts: vec![StmtId(0)],
                    recipes: vec![(TensorId(0), x_recipe), (TensorId(1), w_recipe)],
                    tile_m: 1,
                    tile_n: 8,
                    tile_k: 64,
                    stages: 1,
                    use_cp_async: false,
                    streaming_loads: true,
                    smem_swizzle: None,
                },
                mapping: ExecutionMapping::GpuSimt {
                    cta_axes: [0, 1, 2],
                    warp_axis: 0,
                    lane_axis: 0,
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
            source_hash: 0xC900_93AF,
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
        let target = test_device_spec(
            "gpu",
            1024,
            16,
            64 * 1024,
            255,
            1,
            [32, 32],
            vec![],
            false,
            true,
            None,
            DialectVersionFloor::CudaPtx {
                sm_arch: 86,
                ptx_major: 8,
                ptx_minor: 0,
            },
            OnChipHierarchySpec::default(),
        );
        let budget = ResourceBudget {
            regs_per_thread: 64,
            smem_bytes: 0,
            min_ctas_per_sm: 1,
            required_subgroup_size: Some(32),
        };
        let mut builder = PlanBuilder::new(&prog, target);
        builder
            .push_kernel_with_multi_row_warp_mapping(
                graph,
                DispatchGrid::Direct([
                    SymExpr::CeilDiv(
                        Box::new(SymExpr::Const(4096)),
                        Box::new(SymExpr::Const(8)),
                    ),
                    SymExpr::Const(1),
                    SymExpr::Const(1),
                ]),
                [128, 1, 1],
                budget,
                Some(seismic_schedule::MultiRowWarpMapping {
                    logical_n: SymExpr::Const(4096),
                    tile_n: 8,
                    rows_per_warp: 2,
                    subgroup_size: 32,
                    code_word_schedule: seismic_schedule::CodeWordSchedule::FullSubblockPreload,
                    access_mode: seismic_schedule::AccessMode::Streaming,
                    row_layout: seismic_schedule::WarpRowLayout::Contiguous,
                    tile_m: 1,
                    logical_m: SymExpr::Const(1),
                    segments: Vec::new(),
                }),
            )
            .unwrap();
        let artifact = builder
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 1,
            })
            .unwrap();
        let kernel = match artifact.step_graph().nodes().first().unwrap() {
            StepNode::Kernel(k) => k.clone(),
            _ => panic!("expected kernel"),
        };

        let mut tensor_dtypes = HashMap::new();
        tensor_dtypes.insert(TensorId(0), DType::F32);
        tensor_dtypes.insert(TensorId(2), DType::F32);
        let mut tensor_extents = HashMap::new();
        tensor_extents.insert(TensorId(0), vec![SymExpr::Const(1), SymExpr::Const(4096)]);
        tensor_extents.insert(TensorId(1), vec![SymExpr::Const(4096), SymExpr::Const(4096)]);
        tensor_extents.insert(TensorId(2), vec![SymExpr::Const(1), SymExpr::Const(4096)]);
        let mut tensor_origin_aligned_16b = std::collections::HashSet::new();
        tensor_origin_aligned_16b.insert(TensorId(0));
        tensor_origin_aligned_16b.insert(TensorId(1));
        let mut tensor_ordinals = HashMap::new();
        tensor_ordinals.insert(TensorId(0), 0);
        tensor_ordinals.insert(TensorId(1), 1);
        tensor_ordinals.insert(TensorId(2), 2);
        let ctx = LoweringContext {
                      abi: seismic_codegen::lower::AbiLayout {
                          tensor_ordinals,
                          tensor_dtypes,
                          tensor_extents,
                          tensor_origin_aligned_16b,
                          k_extent: Some(4096),
                          m_extent: Some(1),
                          n_extent: Some(4096),
                          ..seismic_codegen::lower::AbiLayout::default()
                      },
                      ..Default::default()
                  };

        // 1. PTX SM120 audit: streaming L2::evict_first + v4.u32 + warp shuffle.
        let ptx_b = PtxEmitter::new(PtxArch::Sm120, "quant_audit", ctx.direct_launch_abi());
        lower_scheduled_kernel(&ptx_b, &kernel, &ctx).expect("lower PTX");
        let ptx = ptx_b.finish();
        assert!(
            ptx.contains("createpolicy.fractional.L2::evict_first.b64"),
            "{fmt_name}: PTX missing L2::evict_first policy"
        );
        assert!(
            ptx.contains("ld.global.v4.u32") || ptx.contains("L2::256B.v4.u32"),
            "{fmt_name}: PTX missing 128-bit v4.u32 loads"
        );
        if fmt_name == "gguf_q4_k" || fmt_name == "q4k@rows16" {
            assert!(
                ptx.contains("L2::256B.v4.u32"),
                "{fmt_name}: PTX missing streaming 128-bit weight v4.u32 loads"
            );
        }
        assert!(
            ptx.contains("shfl.sync.bfly.b32"),
            "{fmt_name}: PTX missing warp butterfly shuffle reduction"
        );
        if fmt_name != "gguf_nvfp4" {
            assert!(
                ptx.contains("lop3.b32"),
                "{fmt_name}: PTX missing SWAR lop3.b32 decode"
            );
        }

        // 2. MSL Metal 3.2 audit: uint4 vector loads + simd_shuffle_xor.
        let msl_b = MslEmitter::new(MslVersion::Metal3_2, "quant_audit", ctx.direct_launch_abi());
        lower_scheduled_kernel(&msl_b, &kernel, &ctx).expect("lower MSL");
        let msl = msl_b.finish();
        assert!(
            msl.contains("device const uint4*"),
            "{fmt_name}: MSL missing 128-bit uint4 vector loads"
        );
        assert!(
            msl.contains("simd_shuffle_xor"),
            "{fmt_name}: MSL missing simdgroup shuffle reduction"
        );

        // 3. SPIR-V Vulkan 1.3 audit: valid SPIR-V header.
        let spv_b = SpirvEmitter::new(SpirvTarget::vulkan_1_3(), "quant_audit", ctx.direct_launch_abi());
        lower_scheduled_kernel(&spv_b, &kernel, &ctx).expect("lower SPIR-V");
        let spv_mod = spv_b.finish();
        assert_eq!(spv_mod.words.first().copied(), Some(SPIRV_MAGIC));
    }
}

#[test]
fn mma16_paired_half_tile_hoisted_cpu_oracle_parity_exact_and_tail() {
    use seismic_schedule::{
        DispatchGrid, MultiRowWarpMapping, PlanBuilder, PlanOptimality, ResourceBudget,
        ScheduledGraph, ScheduledNode, ScheduledNodeKind, StepNode,
        ValueResidency, WarpRowLayout,
    };

    for (idx, &(fmt_name, x_dtype, n, k)) in [
        ("q4k@mma16", DType::F16, 16usize, 256usize),
        ("q4k@mma16", DType::F16, 11usize, 512usize),
        ("q4k@mma16", DType::F16, 21usize, 256usize),
        ("q6k@mma16", DType::F16, 16usize, 256usize),
        ("q6k@mma16", DType::F16, 11usize, 512usize),
        ("q6k@mma16", DType::F16, 21usize, 256usize),
        ("q8g32s@mma16", DType::BF16, 19usize, 256usize),
    ]
    .iter()
    .enumerate()
    {
        let fmt = OperandFormat::from_registry_name(fmt_name).expect(fmt_name);
        let x_fmt = OperandFormat::dense(
            registry::representation(match x_dtype {
                DType::F16 => "f16",
                DType::BF16 => "bf16",
                _ => "f32",
            })
            .unwrap(),
            x_dtype,
        );
        let w_bytes = make_valid_stored_bytes(&fmt, n, k, 9000 + idx as u64);
        let x_f32 = make_activations(1, k, 9500 + idx as u64);
        let (x_bytes, x_ref) = encode_activations(&x_f32, x_dtype);

        let w_recipe = ExecutableOperandRecipe::try_new(
            fmt.clone(),
            OperandView::SwarPacked {
                bits: 4,
                magic_bias: 0x6400_6400,
                target: PackedFloat::F16x2,
                needs_prmt: false,
            },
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
        .unwrap();
        let x_recipe = ExecutableOperandRecipe::try_new(
            x_fmt,
            OperandView::DirectNative(MatrixElem::TF32),
            None,
            DecodePlacement::InRegister,
            None,
            None,
            vec![],
            false,
        )
        .unwrap();

        // `CpuSimdEmitter` executes `native_simd_lanes() == 4` threads per CTA:
        // use 2 subgroups of 2 lanes × 8 rows/warp = tile_n 16 so BOTH warps run!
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
            source_hash: 0xC900_92AF,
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
        let target = test_cpu_device(CpuIsa::ArmNeonSdot.target_str(), 64, 4, 32);
        let budget = ResourceBudget {
            regs_per_thread: 32,
            smem_bytes: 0,
            min_ctas_per_sm: 1,
            required_subgroup_size: None,
        };
        let mut builder = PlanBuilder::new(&prog, target);
        builder
            .push_kernel_with_multi_row_warp_mapping(
                graph,
                DispatchGrid::Direct([
                    SymExpr::CeilDiv(
                        Box::new(SymExpr::Const(n as i64)),
                        Box::new(SymExpr::Const(16)),
                    ),
                    SymExpr::Const(1),
                    SymExpr::Const(1),
                ]),
                [block_x, 1, 1],
                budget,
                Some(MultiRowWarpMapping {
                    logical_n: SymExpr::Const(n as i64),
                    tile_n: 16,
                    rows_per_warp: 8,
                    subgroup_size: 2,
                    code_word_schedule: seismic_schedule::CodeWordSchedule::StreamingWord,
                    access_mode: seismic_schedule::AccessMode::Streaming,
                    row_layout: WarpRowLayout::PairedHalfTile { half_tile: 8 },
                    tile_m: 1,
                    logical_m: SymExpr::Const(1),
                    segments: Vec::new(),
                }),
            )
            .unwrap();
        let artifact = builder
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 1,
            })
            .unwrap();
        let kernel = match artifact.step_graph().nodes().first().unwrap() {
            StepNode::Kernel(k) => k.clone(),
            _ => panic!("expected kernel"),
        };

        let mut tensor_dtypes = HashMap::new();
        tensor_dtypes.insert(TensorId(0), x_dtype);
        tensor_dtypes.insert(TensorId(2), DType::F32);
        let mut tensor_extents = HashMap::new();
        tensor_extents.insert(TensorId(0), vec![SymExpr::Const(1), SymExpr::Const(k as i64)]);
        tensor_extents.insert(
            TensorId(1),
            vec![SymExpr::Const(n as i64), SymExpr::Const(k as i64)],
        );
        tensor_extents.insert(TensorId(2), vec![SymExpr::Const(1), SymExpr::Const(n as i64)]);
        let mut tensor_ordinals = HashMap::new();
        tensor_ordinals.insert(TensorId(0), 0);
        tensor_ordinals.insert(TensorId(1), 1);
        tensor_ordinals.insert(TensorId(2), 2);
        let mut tensor_origin_aligned_16b = std::collections::HashSet::new();
        tensor_origin_aligned_16b.insert(TensorId(0));
        tensor_origin_aligned_16b.insert(TensorId(1));
        tensor_origin_aligned_16b.insert(TensorId(1));

        let ctx = LoweringContext {
                      abi: seismic_codegen::lower::AbiLayout {
                          tensor_ordinals,
                          tensor_dtypes,
                          tensor_extents,
                          tensor_origin_aligned_16b,
                          k_extent: Some(k as u32),
                          m_extent: Some(1),
                          n_extent: Some(n as u32),
                          ..seismic_codegen::lower::AbiLayout::default()
                      },
                      ..Default::default()
                  };
        let emitter = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, format!("paired_{fmt_name}_{n}"));
        lower_scheduled_kernel(&emitter, &kernel, &ctx).expect("lower paired mma16");

        let mut mem = CpuExecMemory::new();
        mem.set_bytes(0, x_bytes);
        mem.set_bytes(1, w_bytes.clone());
        mem.set_bytes(2, vec![0xA5u8; n * 4]);
        let grid_x = n.div_ceil(16);
        for cta_x in 0..grid_x {
            let params = CpuExecParams {
                ctaid: [cta_x as u32, 0, 0],
                ..Default::default()
            };
            emitter
                .execute(&mut mem, &params)
                .expect("execute paired mma16");
        }
        let out_bytes = mem.bytes(2).unwrap();
        let mut w_ref = vec![0.0f32; n * k];
        fmt.decode_stored_from_planes(&[n as u64, k as u64], &w_bytes, &mut w_ref)
            .unwrap();
        for col in 0..n {
            let got = f32::from_le_bytes(out_bytes[col * 4..(col + 1) * 4].try_into().unwrap());
            let expected: f32 = (0..k).map(|j| w_ref[col * k + j] * x_ref[j]).sum();
            let err = (got - expected).abs();
            let tol = 1e-3 + 1e-4 * expected.abs();
            assert!(
                err <= tol,
                "paired mma16 mismatch for {fmt_name} (n={n}, k={k}) col={col}: got={got}, expected={expected}, err={err}"
            );
        }
    }
}

#[test]
fn p7_prefill_2d_mrw_cpu_oracle_parity_exact_and_non_multiple_m() {
    use seismic_schedule::{MultiRowWarpMapping, WarpRowLayout};

    let cases: &[(&str, usize, usize, u32, WarpRowLayout)] = &[
        ("q4k@mma16", 20, 256, 8, WarpRowLayout::PairedHalfTile { half_tile: 8 }),
        ("q6k@mma16", 20, 256, 4, WarpRowLayout::PairedHalfTile { half_tile: 8 }),
        ("nvfp4g16@rows16", 20, 128, 4, WarpRowLayout::Contiguous),
        ("gguf_q4_0", 20, 128, 4, WarpRowLayout::Contiguous),
    ];

    for (case_idx, &(fmt_name, n, k, tile_m, row_layout)) in cases.iter().enumerate() {
        let fmt = OperandFormat::from_registry_name(fmt_name).unwrap();
        let w_bytes = make_valid_stored_bytes(&fmt, n, k, 0x7777_u64 + case_idx as u64);
        let mut w_ref = vec![0.0f32; n * k];
        fmt.decode_stored_from_planes(&[n as u64, k as u64], &w_bytes, &mut w_ref)
            .unwrap();

        let x_dtype = DType::F16;
        let x_fmt = OperandFormat::dense(registry::representation("f16").unwrap(), x_dtype);
        let w_recipe = ExecutableOperandRecipe::try_new(
            fmt.clone(),
            OperandView::SwarPacked {
                bits: 4,
                magic_bias: 0x6400_6400,
                target: PackedFloat::F16x2,
                needs_prmt: false,
            },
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
        .unwrap();
        let x_recipe = ExecutableOperandRecipe::try_new(
            x_fmt,
            OperandView::DirectNative(MatrixElem::TF32),
            None,
            DecodePlacement::InRegister,
            None,
            None,
            vec![],
            false,
        )
        .unwrap();

        for m in [1usize, 7, 23, 32] {
            let x_f32 = make_activations(m, k, 9500 + case_idx as u64 * 100 + m as u64);
            let (x_bytes, x_ref) = encode_activations(&x_f32, x_dtype);

            let block_x = CpuIsa::ArmNeonSdot.native_simd_lanes();
            let graph = ScheduledGraph {
                nodes: vec![ScheduledNode {
                    kind: ScheduledNodeKind::Contract {
                        contract_map: None,
                        stmts: vec![StmtId(0)],
                        recipes: vec![(TensorId(0), x_recipe.clone()), (TensorId(1), w_recipe.clone())],
                        tile_m,
                        tile_n: 16,
                        tile_k: 64,
                        stages: 1,
                        use_cp_async: false,
                        streaming_loads: true,
                        smem_swizzle: None,
                    },
                    work_domains: vec![WorkDomainId(0)],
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
                source_hash: 0xC707_u64.wrapping_add(case_idx as u64),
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
            let target = test_cpu_device(CpuIsa::ArmNeonSdot.target_str(), 64, 4, 32);
            let budget = ResourceBudget {
                regs_per_thread: 32,
                smem_bytes: 0,
                min_ctas_per_sm: 1,
                required_subgroup_size: None,
            };
            let mut builder = PlanBuilder::new(&prog, target);
            builder
                .push_kernel_with_multi_row_warp_mapping(
                    graph,
                    DispatchGrid::Direct([
                        SymExpr::CeilDiv(
                            Box::new(SymExpr::Const(n as i64)),
                            Box::new(SymExpr::Const(16)),
                        ),
                        SymExpr::CeilDiv(
                            Box::new(SymExpr::Const(m as i64)),
                            Box::new(SymExpr::Const(i64::from(tile_m))),
                        ),
                        SymExpr::Const(1),
                    ]),
                    [block_x, 1, 1],
                    budget,
                    Some(MultiRowWarpMapping {
                        logical_n: SymExpr::Const(n as i64),
                        tile_n: 16,
                        rows_per_warp: 8,
                        subgroup_size: 2,
                        code_word_schedule: seismic_schedule::CodeWordSchedule::StreamingWord,
                        access_mode: seismic_schedule::AccessMode::Streaming,
                        row_layout,
                        tile_m,
                        logical_m: SymExpr::Const(m as i64),
                        segments: Vec::new(),
                    }),
                )
                .unwrap();
            let artifact = builder
                .finish(PlanOptimality::ExactWithinDomain {
                    treewidth: 1,
                    states: 1,
                })
                .unwrap();
            let kernel = match artifact.step_graph().nodes().first().unwrap() {
                StepNode::Kernel(k) => k.clone(),
                _ => panic!("expected kernel"),
            };

            let mut tensor_dtypes = HashMap::new();
            tensor_dtypes.insert(TensorId(0), x_dtype);
            tensor_dtypes.insert(TensorId(2), DType::F32);
            let mut tensor_extents = HashMap::new();
            tensor_extents.insert(TensorId(0), vec![SymExpr::Const(m as i64), SymExpr::Const(k as i64)]);
            tensor_extents.insert(TensorId(1), vec![SymExpr::Const(n as i64), SymExpr::Const(k as i64)]);
            tensor_extents.insert(TensorId(2), vec![SymExpr::Const(m as i64), SymExpr::Const(n as i64)]);
            let mut tensor_ordinals = HashMap::new();
            tensor_ordinals.insert(TensorId(0), 0);
            tensor_ordinals.insert(TensorId(1), 1);
            tensor_ordinals.insert(TensorId(2), 2);
            let mut tensor_origin_aligned_16b = std::collections::HashSet::new();
            tensor_origin_aligned_16b.insert(TensorId(0));
            tensor_origin_aligned_16b.insert(TensorId(1));

            let ctx = LoweringContext {
                          abi: seismic_codegen::lower::AbiLayout {
                              tensor_ordinals,
                              tensor_dtypes,
                              tensor_extents,
                              tensor_origin_aligned_16b,
                              k_extent: Some(k as u32),
                              m_extent: Some(m as u32),
                              n_extent: Some(n as u32),
                              ..seismic_codegen::lower::AbiLayout::default()
                          },
                          ..Default::default()
                      };
            let emitter = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, format!("p7_{fmt_name}_m{m}"));
            lower_scheduled_kernel(&emitter, &kernel, &ctx).expect("lower 2D MRW");

            let sentinel_bytes = 64usize;
            let mut mem = CpuExecMemory::new();
            mem.set_bytes(0, x_bytes);
            mem.set_bytes(1, w_bytes.clone());
            mem.set_bytes(2, vec![0xA5u8; m * n * 4 + sentinel_bytes]);
            let grid_x = n.div_ceil(16);
            let grid_y = m.div_ceil(tile_m as usize);
            for cta_y in 0..grid_y {
                for cta_x in 0..grid_x {
                    let params = CpuExecParams {
                        ctaid: [cta_x as u32, cta_y as u32, 0],
                        ..Default::default()
                    };
                    emitter
                        .execute(&mut mem, &params)
                        .expect("execute 2D MRW");
                }
            }
            let out_bytes = mem.bytes(2).unwrap();
            for row in 0..m {
                for col in 0..n {
                    let idx = row * n + col;
                    let got = f32::from_le_bytes(out_bytes[idx * 4..(idx + 1) * 4].try_into().unwrap());
                    let expected: f32 = (0..k).map(|j| w_ref[col * k + j] * x_ref[row * k + j]).sum();
                    let err = (got - expected).abs();
                    let tol = 1e-3 + 1e-4 * expected.abs();
                    assert!(
                        err <= tol,
                        "2D MRW mismatch for {fmt_name} (m={m}, n={n}, k={k}, tile_m={tile_m}) at ({row}, {col}): got={got}, expected={expected}, err={err}"
                    );
                }
            }
            // Verify zero OOB writes past `m * n * 4`!
            assert!(
                out_bytes[m * n * 4..].iter().all(|&b| b == 0xA5),
                "2D MRW wrote out of bounds past M*N for {fmt_name} (m={m}, tile_m={tile_m})"
            );
        }
    }
}

#[test]
fn p12_prefill_mma16_tensor_core_ptx_and_decode_boundary() {
    use seismic_codegen::ptx::{PtxArch, PtxEmitter};
    use seismic_lang::registry::{dense, representation};
    use seismic_loop_ir::RegionParam;
    use seismic_operand::{BackendTarget, TargetCapabilities};
    use seismic_schedule::{
        InlineDequantStage, StepNode,
    };

    let cuda_target = test_device_spec(
        "sm121-gb10",
        1024,
        32,
        99 * 1024,
        255,
        8,
        [32, 32],
        vec![
            test_atom(16, 8, 16, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32, MatrixLayoutTransparency::ExplicitLaneMap),
            test_atom(16, 8, 16, MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32, MatrixLayoutTransparency::ExplicitLaneMap),
        ],
        true,
        true,
        None,
        DialectVersionFloor::CudaPtx {
            sm_arch: 121,
            ptx_major: 8,
            ptx_minor: 8,
        },
        OnChipHierarchySpec::default(),
    );


    // 1. M = 1..15 must stay on fast MultiRowWarpMapping decode/verify path (zero MMA).
    for fmt_name in ["q4k@mma16", "q6k@mma16"] {
        let input = contraction::linear(
            ["M", "N", "K"], dense(DType::F16), representation(fmt_name).unwrap(),
            dense(DType::F32), PrecisionContract::default_fidelity_margin(),
        );
        for batch_m in [1u32, 4, 15] {
            let caps = TargetCapabilities::from_backend(
                BackendTarget::Cuda {
                    sm_arch: 120,
                    has_nvfp4_mma: true,
                    has_dp4a: true,
                    has_bf16: true,
                },
                batch_m,
            );
            let (art, _, _, _) = seismic_runtime::execution::compile::inspect_program(
                &input, &cuda_target, &seismic_schedule::ScheduleProgramOptions::for_device(&cuda_target).with_precision(input.precision.clone()).with_row_range(1..u64::from(caps.batch_m) + 1),
            ).expect("schedule decode");
            let k0 = art
                .step_graph()
                .nodes()
                .iter()
                .find_map(|n| match n {
                    StepNode::Kernel(k) => Some(k),
                    _ => None,
                })
                .expect("kernel");
            assert!(
                k0.tile_pipeline().is_none(),
                "{fmt_name} at M={batch_m} <= 15 must NOT attach MMA TilePipelineSpec"
            );
            assert!(
                k0.multi_row_warp_mapping().is_some(),
                "{fmt_name} at M={batch_m} <= 15 must stay on MultiRowWarpMapping"
            );
        }
    }

    // 2. M >= 16 upgrades to Tensor Core m16n8k16 TilePipelineSpec with 0 B SMEM.
    let dump_dir = std::env::var("P12_DUMP_DIR").ok();
    if let Some(ref dir) = dump_dir {
        std::fs::create_dir_all(dir).expect("create P12_DUMP_DIR");
    }

    let cases: &[(&str, DType, usize, usize, usize)] = &[
        ("q4k@mma16", DType::F16, 16, 64, 256),
        ("q4k@mma16", DType::F16, 23, 64, 256),
        ("q4k@mma16", DType::F16, 32, 128, 256),
        ("q4k@mma16", DType::F16, 64, 128, 256),
        ("q4k@mma16", DType::BF16, 23, 64, 256),
        ("q6k@mma16", DType::F16, 16, 64, 256),
        ("q6k@mma16", DType::F16, 23, 128, 256),
        ("q6k@mma16", DType::F16, 64, 128, 256),
        ("q6k@mma16", DType::BF16, 32, 64, 256),
        ("q5k@mma16", DType::F16, 23, 64, 256),
        ("q8g32s@mma16", DType::BF16, 23, 64, 256),
    ];

    for (ci, &(fmt_name, a_dtype, m, n, k)) in cases.iter().enumerate() {
        let input = contraction::linear(
            ["M", "N", "K"], dense(a_dtype), representation(fmt_name).unwrap(),
            dense(DType::F32), PrecisionContract::default_fidelity_margin(),
        );
        let caps = TargetCapabilities::from_backend(
            BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            m as u32,
        );
        let (art, lowered, _, _) = seismic_runtime::execution::compile::inspect_program(
            &input, &cuda_target, &seismic_schedule::ScheduleProgramOptions::for_device(&cuda_target).with_precision(input.precision.clone()).with_row_range(1..u64::from(caps.batch_m) + 1),
        ).expect("schedule prefill");
        let prog = lowered.program;
        assert!(
            art.bind_requirements().iter().any(|r| {
                r.tensor == TensorId(0)
                    && r.requirement == seismic_operand::BindRequirement::ContiguousLayout
            }),
            "{fmt_name} ({a_dtype:?}) M={m}: external rank-2 dense MMA activation must require ContiguousLayout"
        );
        let k0 = art
            .step_graph()
            .nodes()
            .iter()
            .find_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .expect("kernel");
        let tp = k0
            .tile_pipeline()
            .unwrap_or_else(|| panic!("{fmt_name} ({a_dtype:?}) M={m} must attach TilePipelineSpec"));
        let expected_tile_m = (m as u32).next_multiple_of(16).clamp(16, 64);
        assert_eq!(tp.tile_m, expected_tile_m, "{fmt_name} M={m}");
        assert_eq!(tp.tile_n, 64, "{fmt_name} M={m}");
        assert_eq!(tp.tile_k, 64, "{fmt_name} M={m}");
        assert_eq!(smem_slot_bytes(&tp.smem_layout, "b_code"), 0, "{fmt_name} must use 0 B SMEM");
        assert!(
            matches!(tp.b_dequant, InlineDequantStage::SwarToReg { .. }),
            "{fmt_name} must use SwarToReg in-register dequant, got {:?}",
            tp.b_dequant
        );
        assert_eq!(k0.block(), [128, 1, 1]);

        let mut ctx = LoweringContext::default().with_program(&prog);
        let mut p_idx = 0usize;
        for (ti, decl) in prog.tensors.iter().enumerate() {
            ctx.abi.tensor_ordinals.insert(decl.id, ti);
            ctx.abi.tensor_origin_aligned_16b.insert(decl.id);
            for a in 0..decl.view.extents.len() {
                ctx.abi.extent_params.insert((decl.id, a), p_idx);
                p_idx += 1;
            }
        }
        for p in &prog.params {
            if let RegionParam::Scalar(vid, _) = p {
                ctx.abi.param_words.insert(*vid, p_idx);
                p_idx += 1;
            }
        }
        ctx.abi.m_extent = Some(m as u32);
        ctx.abi.n_extent = Some(n as u32);
        ctx.abi.k_extent = Some(k as u32);

        let safe_fmt = fmt_name.replace('@', "_");
        let dt_str = match a_dtype {
            DType::F16 => "f16",
            DType::BF16 => "bf16",
            _ => unreachable!(),
        };
        let kname = format!("p12_{safe_fmt}_{dt_str}_m{m}_n{n}_k{k}");
        let ptx_b = PtxEmitter::new(PtxArch::Sm120, &kname, ctx.direct_launch_abi());
        lower_scheduled_kernel(&ptx_b, k0, &ctx).expect("lower PTX");
        let ptx = ptx_b.finish();

        // All unbounded quantized formats (`q4k@mma16`, `q5k@mma16`, `q6k@mma16`,
        // `q8g32s@mma16`) route to BF16 MMA (full F32 exponent range — zero F16
        // clamping or Inf*0 NaN), widening F16 activations in registers after
        // `ldmatrix.x4`.
        let expected_mma = "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32";
        let expected_cvt = "cvt.rn.bf16x2.f32";
        assert!(
            ptx.contains(expected_mma),
            "{kname}: missing {expected_mma}"
        );
        assert!(
            ptx.contains("ldmatrix.sync.aligned.x4.m8n8.shared.b16"),
            "{kname}: missing ldmatrix.x4"
        );
        assert!(
            ptx.contains(expected_cvt),
            "{kname}: missing {expected_cvt}"
        );
        assert!(
            !ptx.contains("0fC77FE000"),
            "{kname}: BF16 MMA has full F32 exponent range and must not emit F16 range clamp"
        );

        if let Some(ref dir) = dump_dir {
            let fmt = OperandFormat::from_registry_name(fmt_name).unwrap();
            let w_bytes = make_valid_stored_bytes(&fmt, n, k, 12000 + ci as u64);
            let mut w_ref = vec![0.0f32; n * k];
            fmt.decode_stored_from_planes(&[n as u64, k as u64], &w_bytes, &mut w_ref).unwrap();
            let round_rne = |v: f32, dt: DType| -> f32 {
                match dt {
                    DType::BF16 => {
                        let bits = v.to_bits();
                        let lsb = (bits >> 16) & 1;
                        let h = (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16;
                        bf16_bits_to_f32(h)
                    }
                    DType::F16 => {
                        let bits = v.to_bits();
                        let sign = (bits >> 31) & 1;
                        let exp = ((bits >> 23) & 0xFF) as i32 - 127;
                        let mant = bits & 0x7F_FFFF;
                        let h = if exp > 15 {
                            ((sign << 15) | 0x7C00) as u16
                        } else if exp < -14 {
                            f32_to_f16_bits(v)
                        } else {
                            let half_exp = ((exp + 15) as u32) << 10;
                            let lsb = (mant >> 13) & 1;
                            let rounded = mant + 0x0FFF + lsb;
                            let carry = rounded >> 23;
                            let half_mant = (rounded >> 13) & 0x3FF;
                            ((sign << 15) | (half_exp + (carry << 10)) | half_mant) as u16
                        };
                        f16_bits_to_f32(h)
                    }
                    _ => v,
                }
            };
            let w_mma_ref: Vec<f32> = w_ref.iter().map(|&v| round_rne(v, a_dtype)).collect();
            let x_f32 = make_activations(m, k, 13000 + ci as u64);
            let (x_bytes, x_ref) = encode_activations(&x_f32, a_dtype);
            let mut y_ref = vec![0.0f32; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut sum = 0.0f32;
                    for j in 0..k {
                        sum += x_ref[r * k + j] * w_mma_ref[c * k + j];
                    }
                    y_ref[r * n + c] = sum;
                }
            }
            let y_ref_bytes: Vec<u8> = y_ref.iter().flat_map(|v| v.to_le_bytes()).collect();
            let grid_x = n.div_ceil(tp.tile_n as usize);
            let grid_y = m.div_ceil(tp.tile_m as usize);
            std::fs::write(format!("{dir}/{kname}.ptx"), &ptx).unwrap();
            std::fs::write(format!("{dir}/{kname}.a.bin"), &x_bytes).unwrap();
            std::fs::write(format!("{dir}/{kname}.w.bin"), &w_bytes).unwrap();
            std::fs::write(format!("{dir}/{kname}.yref.bin"), &y_ref_bytes).unwrap();
            std::fs::write(
                format!("{dir}/{kname}.meta"),
                format!("{kname} {m} {n} {k} {grid_x} {grid_y} 128 {}\n", ptx.matches(expected_mma).count()),
            )
            .unwrap();
        }
    }
}

/// AS-71 witness:
/// 1. `OperandFormat::decoded_range_fits_f16()` rejects unbounded quantized
///    formats (`q8g32s@mma16`, `q4k@mma16`, `q6k@mma16`) and accepts bounded
///    formats (`f16`, `nvfp4g16@rows16`).
/// 2. `format_matches_mma` rejects `MmaElem::F16` on `q8g32s@mma16` and admits
///    `MmaElem::BF16`.
/// 3. Large-scale signed Q8 (`code=127, scale=32768.0, A=2^-10`) yields exact
///    `4064.0` (not `63.96875` from lossy `[-65504, 65504]` clamping) when
///    lowered via `F32` streaming fallback on a non-BF16 target, and never
///    emits the `0fC77FE000` clamp on SM120 BF16 MMA.
#[test]
fn as71_f16_mma_admission_rejects_unbounded_quant_and_preserves_large_scale_q8() {
    use seismic_lang::registry::{dense, representation};
    use seismic_operand::{BackendTarget, TargetCapabilities};
    let q8_fmt = OperandFormat::from_registry_name("q8g32s@mma16").unwrap();
    let q4k_fmt = OperandFormat::from_registry_name("q4k@mma16").unwrap();
    let q6k_fmt = OperandFormat::from_registry_name("q6k@mma16").unwrap();
    let f16_fmt = OperandFormat::from_registry_name("f16").unwrap();
    let nvfp4_fmt = OperandFormat::from_registry_name("nvfp4g16@rows16").unwrap();

    assert!(!q8_fmt.decoded_range_fits_f16());
    assert!(!q4k_fmt.decoded_range_fits_f16());
    assert!(!q6k_fmt.decoded_range_fits_f16());
    assert!(f16_fmt.decoded_range_fits_f16());
    assert!(nvfp4_fmt.decoded_range_fits_f16());

    let f16_mma = test_atom(16, 8, 16, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32, MatrixLayoutTransparency::ExplicitLaneMap);
    let bf16_mma = test_atom(16, 8, 16, MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32, MatrixLayoutTransparency::ExplicitLaneMap);
    assert!(
        !seismic_schedule::format_matches_mma(&q8_fmt, &f16_mma),
        "AS-71: q8g32s@mma16 must NOT match F16 MMA"
    );
    assert!(
        seismic_schedule::format_matches_mma(&q8_fmt, &bf16_mma),
        "AS-71: q8g32s@mma16 must match BF16 MMA"
    );

    // On a target with only F16 MMA (no BF16 MMA), q8g32s@mma16 must fall back
    // to StreamingVector (F32) instead of silently clamping in F16 MMA,
    // computing exact `127 * 32768 * 2^-10 = 4064.0`.
    let input = contraction::linear(
        ["M", "N", "K"], dense(DType::F16), representation("q8g32s").unwrap(),
        dense(DType::F32), PrecisionContract::default_fidelity_margin(),
    );
    let f16_only_target = test_device_spec(
        "f16_only_test",
        1024,
        16,
        48 * 1024,
        255,
        8,
        [16, 16],
        vec![f16_mma],
        false,
        true,
        None,
        DialectVersionFloor::CudaPtx {
            sm_arch: 75,
            ptx_major: 8,
            ptx_minor: 0,
        },
        OnChipHierarchySpec::default(),
    );
    let caps = TargetCapabilities::from_backend(
        BackendTarget::Cuda {
            sm_arch: 75,
            has_nvfp4_mma: false,
            has_dp4a: true,
            has_bf16: false,
        },
        32,
    );
    let (art, lowered, _, _) = seismic_runtime::execution::compile::inspect_program(
        &input, &f16_only_target, &seismic_schedule::ScheduleProgramOptions::for_device(&f16_only_target).with_precision(input.precision.clone()).with_row_range(1..u64::from(caps.batch_m) + 1),
    ).expect("schedule fallback");
    let prog = lowered.program;
    let k0 = art
        .step_graph()
        .nodes()
        .iter()
        .find_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .expect("kernel");
    assert!(
        k0.tile_pipeline().is_none(),
        "AS-71: F16-only target must fall back to F32 streaming (not F16 MMA) for q8g32s"
    );

    // Execute single element (code=127, scale=32768.0, A=2^-10) on CPU VM:
    // true F32 product is 4064.0 (clamped F16 would have given 63.96875).
    let q8_block_fmt = OperandFormat::from_registry_name("q8g32s").unwrap();
    let q8_planes = q8_block_fmt.planes().expect("q8g32s planes");
    let scale_off = usize::from(q8_planes.scale_offset.expect("q8g32s scale_offset"));
    let codes_off = usize::from(q8_planes.low_bits_offset);
    let mut w_bytes = vec![0u8; q8_block_fmt.bytes_per_block() as usize];
    let scale_bits = f32_to_f16_bits(32768.0).to_le_bytes();
    w_bytes[scale_off] = scale_bits[0];
    w_bytes[scale_off + 1] = scale_bits[1];
    w_bytes[codes_off] = 127u8; // code 0 = +127, codes 1..32 = 0
    let mut x_f32 = vec![0.0f32; 32];
    x_f32[0] = 2.0f32.powi(-10);
    let (x_bytes, _) = encode_activations(&x_f32, DType::F16);

    let mut ctx = LoweringContext::default().with_program(&prog);
    let mut p_words = Vec::new();
    let mut p_idx = 0usize;
    let shapes: &[&[u32]] = &[&[1, 32], &[1, 32], &[1, 1]];
    for (ti, decl) in prog.tensors.iter().enumerate() {
        ctx.abi.tensor_ordinals.insert(decl.id, ti);
        for (a, &dim) in shapes[ti].iter().enumerate() {
            ctx.abi.extent_params.insert((decl.id, a), p_idx);
            p_words.push(dim);
            p_idx += 1;
        }
    }
    ctx.abi.m_extent = Some(1);
    ctx.abi.n_extent = Some(1);
    ctx.abi.k_extent = Some(32);

    let cpu = CpuSimdEmitter::new(CpuIsa::X86Avx512Vnni, "as71_large_scale_q8");
    lower_scheduled_kernel(&cpu, k0, &ctx).expect("lower cpu");
    let mut mem = CpuExecMemory::new();
    mem.set_bytes(0, x_bytes);
    mem.set_bytes(1, w_bytes);
    mem.set_bytes(2, vec![0u8; 4]);
    let mut params = CpuExecParams::default();
    params.ctaid = [0, 0, 0];
    params.u32_params = p_words.iter().copied().enumerate().collect();
    cpu.execute_active(&mut mem, &params, k0.block()[0] as usize)
        .expect("exec cpu");
    let got = f32::from_le_bytes(mem.bytes(2).unwrap()[0..4].try_into().unwrap());
    assert!(
        (got - 4064.0).abs() < 1e-2,
        "AS-71: expected exact 4064.0 (not clamped 63.96875), got {got}"
    );
}

#[test]
fn p17_cpu_rows8_lane_per_row_native_parity() {
    use seismic_schedule::{MultiRowWarpMapping, WarpRowLayout};

    let host_isa = if cfg!(target_arch = "aarch64") {
        CpuIsa::ArmNeonSdot
    } else {
        CpuIsa::X86Avx512Vnni
    };

    let cases: &[(&str, DType, usize, usize, usize, u32)] = &[
        ("q4k@rows8", DType::F16, 1, 20, 256, 1),
        ("q4k@rows8", DType::F16, 11, 20, 256, 8),
        ("q4k@rows8", DType::F32, 11, 20, 256, 8),
        ("q6k@rows8", DType::F16, 11, 20, 256, 4),
        ("q8g32s@rows8", DType::F32, 11, 20, 128, 8),
    ];

    for (case_idx, &(fmt_name, x_dtype, m, n, k, tile_m)) in cases.iter().enumerate() {
        let fmt = OperandFormat::from_registry_name(fmt_name).unwrap();
        let w_bytes = make_valid_stored_bytes(&fmt, n, k, 0x9100_u64 + case_idx as u64);
        let mut w_ref = vec![0.0f32; n * k];
        fmt.decode_stored_from_planes(&[n as u64, k as u64], &w_bytes, &mut w_ref)
            .unwrap();

        let x_fmt = match x_dtype {
            DType::F16 => OperandFormat::dense(registry::representation("f16").unwrap(), x_dtype),
            _ => OperandFormat::dense(registry::representation("f32").unwrap(), x_dtype),
        };
        let x_f32 = make_activations(m, k, 0x9200_u64 + case_idx as u64);
        let (x_bytes, x_ref) = encode_activations(&x_f32, x_dtype);

        let w_recipe = ExecutableOperandRecipe::try_new(
            fmt.clone(),
            OperandView::ScalarDecoded(DType::F32),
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
        .unwrap();
        let x_recipe = ExecutableOperandRecipe::try_new(
            x_fmt,
            OperandView::DirectNative(MatrixElem::F32),
            None,
            DecodePlacement::InRegister,
            None,
            None,
            vec![],
            false,
        )
        .unwrap();

        for isa in [CpuIsa::ArmNeonSdot, CpuIsa::X86Avx512Vnni] {
            let sg = isa.native_simd_lanes();
            let graph = ScheduledGraph {
                nodes: vec![ScheduledNode {
                    kind: ScheduledNodeKind::Contract {
                        contract_map: None,
                        stmts: vec![StmtId(0)],
                        recipes: vec![(TensorId(0), x_recipe.clone()), (TensorId(1), w_recipe.clone())],
                        tile_m,
                        tile_n: sg,
                        tile_k: 64,
                        stages: 1,
                        use_cp_async: false,
                        streaming_loads: true,
                        smem_swizzle: None,
                    },
                    work_domains: vec![WorkDomainId(0)],
                    mapping: ExecutionMapping::CpuSimd {
                        worker_axis: 0,
                        simd_axis: 1,
                        simd_lanes: sg,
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
                source_hash: 0x1700_u64 + case_idx as u64,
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
            let target = test_cpu_device(isa.target_str(), sg, sg, 128);
            let tile_n = if isa == CpuIsa::X86Avx512Vnni { 2 * sg } else { sg };
            let grid_x = (n as u32).div_ceil(tile_n);
            let grid_y = (m as u32).div_ceil(tile_m);
            let mut pb = PlanBuilder::new(&prog, target);
            pb.push_kernel_with_multi_row_warp_mapping(
                graph,
                DispatchGrid::Direct([
                    SymExpr::Const(i64::from(grid_x)),
                    SymExpr::Const(i64::from(grid_y)),
                    SymExpr::Const(1),
                ]),
                [sg, 1, 1],
                ResourceBudget {
                    regs_per_thread: 32,
                    smem_bytes: 0,
                    min_ctas_per_sm: 1,
                    required_subgroup_size: None,
                },
                Some(MultiRowWarpMapping {
                    logical_n: SymExpr::Const(n as i64),
                    tile_n,
                    rows_per_warp: tile_n,
                    subgroup_size: sg,
                    code_word_schedule: seismic_schedule::CodeWordSchedule::FullSubblockPreload,
                    access_mode: seismic_schedule::AccessMode::Streaming,
                    row_layout: WarpRowLayout::LanePerRow,
                    tile_m,
                    logical_m: SymExpr::Const(m as i64),
                    segments: Vec::new(),
                }),
            )
            .expect("valid LanePerRow scheduled kernel");
            let artifact = pb
                .finish(PlanOptimality::ExactWithinDomain {
                    treewidth: 1,
                    states: 1,
                })
                .expect("finish");
            let kernel = match &artifact.step_graph().nodes()[0] {
                StepNode::Kernel(k) => k.clone(),
                _ => unreachable!(),
            };

            let mut ctx = LoweringContext::default();
            ctx.policy = ctx.policy.with_quant_accum_admission(
                seismic_codegen::lower::QuantAccumulationAdmission::QuantizedActI8,
            );
            ctx.abi.m_extent = Some(m as u32);
            ctx.abi.n_extent = Some(n as u32);
            ctx.abi.k_extent = Some(k as u32);
            ctx.abi.tensor_dtypes.insert(TensorId(0), x_dtype);
            ctx.abi.tensor_dtypes.insert(TensorId(2), DType::F32);
            ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
            ctx.abi.tensor_ordinals.insert(TensorId(1), 1);
            ctx.abi.tensor_ordinals.insert(TensorId(2), 2);
            ctx.abi.tensor_origin_aligned_16b.insert(TensorId(0));

            let cpu = CpuSimdEmitter::new(isa, format!("p17_lpr_{case_idx}_{}", isa.target_str()));
            lower_scheduled_kernel(&cpu, &kernel, &ctx).expect("lower LanePerRow");
            let c_src = cpu.finish_c_source();
            let kernel_body = c_src
                .split_once(&format!("void p17_lpr_{case_idx}_"))
                .map(|(_, rest)| rest)
                .unwrap_or(&c_src);
            assert!(
                !kernel_body.contains("sv_shfl_bfly_f32("),
                "LanePerRow must emit ZERO horizontal shuffle reductions on {fmt_name}/{isa:?}"
            );
            assert!(
                kernel_body.contains("sv_ld_global_u32_contig")
                    || kernel_body.contains("sv_ld_global_u32_uoff_cached(")
                    || kernel_body.contains("sv_ld_global_u32_uoff("),
                "LanePerRow must emit contiguous or hoisted-check weight loads on {fmt_name}/{isa:?}"
            );
            if fmt_name == "q8g32s@rows8" {
                if isa == seismic_codegen::cpu::CpuIsa::X86Avx512Vnni {
                    assert!(
                        kernel_body.contains("sv_dp4a_u8s8_s32_ub("),
                        "LanePerRow q8g32s on AVX-512 VNNI must hoist sign-bias and emit 1-inst sv_dp4a_u8s8_s32_ub on {fmt_name}/{isa:?}"
                    );
                } else {
                    assert!(
                        kernel_body.contains("sv_dp4a_s32_ub("),
                        "LanePerRow q8g32s must emit broadcast integer dot sv_dp4a_s32_ub on {fmt_name}/{isa:?}"
                    );
                }
            } else {
                assert!(
                    kernel_body.contains("sv_dp4a_u7s8_s32_ub("),
                    "LanePerRow 4/6-bit must emit 1-inst VNNI/sdot sv_dp4a_u7s8_s32_ub on {fmt_name}/{isa:?}"
                );
            }
            assert!(
                kernel_body.contains("sv_quantize_subblock_i8("),
                "LanePerRow must emit native SIMD sv_quantize_subblock_i8 on {fmt_name}/{isa:?}"
            );

            // Build exact per-group symmetric int8 quantized `x_hat` oracle for bit-accurate check.
            let ge = if fmt_name == "q6k@rows8" { 16 } else { 32 };
            let mut x_qhat = vec![0.0f32; m * k];
            for row in 0..m {
                for sub_start in (0..k).step_by(ge) {
                    let sub_end = (sub_start + ge).min(k);
                    let amax = x_ref[row * k + sub_start..row * k + sub_end]
                        .iter()
                        .fold(0.0f32, |a, &v| a.max(v.abs()));
                    let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                    let sc = amax * (1.0 / 127.0);
                    for kk in sub_start..sub_end {
                        let q = ((x_ref[row * k + kk] * inv).round_ties_even() as i32).clamp(-127, 127);
                        x_qhat[row * k + kk] = (q as f32) * sc;
                    }
                }
            }

            // Verify VM execution parity across all (m, n) including non-multiple tails.
            let mut mem = CpuExecMemory::new();
            mem.set_bytes(0, x_bytes.clone());
            mem.set_bytes(1, w_bytes.clone());
            mem.set_f32s(2, &vec![-999.0f32; m * n]);
            for gy in 0..grid_y {
                for gx in 0..grid_x {
                    let mut params = CpuExecParams::default();
                    params.ctaid = [gx, gy, 0];
                    cpu.execute_active(&mut mem, &params, sg as usize)
                        .expect("exec VM");
                }
            }
            for row in 0..m {
                for col in 0..n {
                    let mut ref_q = 0.0f64;
                    let mut ref_f = 0.0f64;
                    let mut x_n2 = 0.0f64;
                    let mut w_n2 = 0.0f64;
                    for kk in 0..k {
                        let xv = f64::from(x_ref[row * k + kk]);
                        let wv = f64::from(w_ref[col * k + kk]);
                        ref_q += f64::from(x_qhat[row * k + kk]) * wv;
                        ref_f += xv * wv;
                        x_n2 += xv * xv;
                        w_n2 += wv * wv;
                    }
                    let got = mem.read_f32(2, row * n + col).unwrap();
                    let err_q = (got - ref_q as f32).abs();
                    assert!(
                        err_q <= 1e-3 * ref_q.abs().max(1.0) as f32,
                        "VM Q8-oracle mismatch {fmt_name}/{isa:?} at ({row},{col}): got={got}, ref_q={ref_q}"
                    );
                    let norm_prod = (x_n2.sqrt() * w_n2.sqrt()).max(1.0) as f32;
                    let err_f = (got - ref_f as f32).abs();
                    assert!(
                        err_f <= 1e-2 * norm_prod,
                        "VM F32-norm mismatch {fmt_name}/{isa:?} at ({row},{col}): got={got}, ref_f={ref_f}, norm={norm_prod}"
                    );
                }
            }

            // Also verify native C11+SIMD compiled execution on host ISA!
            if isa == host_isa {
                let compiled = cpu.compile_native().expect("compile native LanePerRow");
                let mut out_buf = vec![-999.0f32; m * n];
                let bufs = [
                    x_bytes.as_ptr() as u64,
                    w_bytes.as_ptr() as u64,
                    out_buf.as_mut_ptr() as u64,
                ];
                unsafe {
                    compiled.call_grid(&bufs, &[], [grid_x, grid_y, 1], sg);
                }
                for row in 0..m {
                    for col in 0..n {
                        let mut ref_q = 0.0f64;
                        for kk in 0..k {
                            ref_q +=
                                f64::from(x_qhat[row * k + kk]) * f64::from(w_ref[col * k + kk]);
                        }
                        let got = out_buf[row * n + col];
                        let err_q = (got - ref_q as f32).abs();
                        assert!(
                            err_q <= 1e-3 * ref_q.abs().max(1.0) as f32,
                            "Native Q8-oracle mismatch {fmt_name}/{isa:?} at ({row},{col}): got={got}, ref_q={ref_q}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn slice4b_cpu_prefill_prequant_hoists_once_and_matches_inline_bit_exact() {
    use seismic_codegen::cpu::{CpuIsa, CpuSimdEmitter};
    use seismic_schedule::{CpuActPreQuantSpec, MultiRowWarpMapping, WarpRowLayout};

    let host_isa = if cfg!(target_arch = "aarch64") {
        CpuIsa::ArmNeonSdot
    } else {
        CpuIsa::X86Avx512Vnni
    };

    for (fmt_name, group_elems) in [("q4k@rows8", 32u32), ("q6k@rows8", 16u32)] {
        let m = 10usize;
        let n = 48usize;
        let k = 256usize;
        let fmt = OperandFormat::from_registry_name(fmt_name).expect("rows8 format");
        let w_bytes = make_valid_stored_bytes(&fmt, n, k, 0x4B00_u64 + u64::from(group_elems));
        let mut x_ref: Vec<f32> = (0..(m * k))
            .map(|i| (((i * 29 + 7) % 19) as f32 - 9.0) * 0.125)
            .collect();
        // Inject a NaN to prove bit-exact NaN masking parity between hoisted and inline paths.
        x_ref[0] = f32::NAN;
        let x_bytes: Vec<u8> = x_ref.iter().flat_map(|v| v.to_le_bytes()).collect();

        let w_recipe = ExecutableOperandRecipe::try_new(
            fmt.clone(),
            OperandView::ScalarDecoded(DType::F32),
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
        .expect("rows8 recipe");
        let x_fmt = OperandFormat::dense(registry::representation("f32").unwrap(), DType::F32);
        let x_recipe = ExecutableOperandRecipe::try_new(
            x_fmt,
            OperandView::DirectNative(MatrixElem::F32),
            None,
            DecodePlacement::InRegister,
            None,
            None,
            vec![],
            false,
        )
        .expect("f32 x recipe");

        let sg = host_isa.native_simd_lanes();
        let tile_m = 4u32;
        let tile_n = sg;
        let grid_x = (n as u32).div_ceil(tile_n);
        let grid_y = (m as u32).div_ceil(tile_m);
        let target = test_cpu_device(host_isa.target_str(), sg, sg, 128);
        let prog = LoopProgram {
            source_hash: 0x4B_0001,
            params: vec![],
            tensors: vec![],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: Vec::new(),
            },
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

        let contract_graph = ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::Contract {
                    contract_map: None,
                    stmts: vec![StmtId(0)],
                    recipes: vec![(TensorId(0), x_recipe.clone()), (TensorId(1), w_recipe.clone())],
                    tile_m,
                    tile_n,
                    tile_k: k as u32,
                    stages: 1,
                    use_cp_async: false,
                    streaming_loads: true,
                    smem_swizzle: None,
                },
                mapping: ExecutionMapping::CpuSimd {
                    worker_axis: 0,
                    simd_axis: 1,
                    simd_lanes: sg,
                },
                outputs: vec![ResultEdge {
                    val: ValId(0),
                    residency: ValueResidency::Global(TensorId(2)),
                    consumers: vec![],
                }],
            }],
        };
        let mrw = MultiRowWarpMapping {
            logical_n: SymExpr::Const(n as i64),
            tile_n,
            rows_per_warp: tile_n,
            subgroup_size: sg,
            code_word_schedule: seismic_schedule::CodeWordSchedule::FullSubblockPreload,
            access_mode: seismic_schedule::AccessMode::Streaming,
            row_layout: WarpRowLayout::LanePerRow,
            tile_m,
            logical_m: SymExpr::Const(m as i64),
            segments: Vec::new(),
        };
        let budget = ResourceBudget {
            regs_per_thread: 32,
            smem_bytes: 0,
            min_ctas_per_sm: 1,
            required_subgroup_size: None,
        };

        // 1. Baseline unhoisted inline QuantizedActI8 contraction.
        let mut pb_inline = PlanBuilder::new(&prog, target.clone());
        pb_inline
            .push_kernel_with_multi_row_warp_mapping(
                contract_graph.clone(),
                DispatchGrid::Direct([
                    SymExpr::Const(i64::from(grid_x)),
                    SymExpr::Const(i64::from(grid_y)),
                    SymExpr::Const(1),
                ]),
                [sg, 1, 1],
                budget,
                Some(mrw.clone()),
            )
            .expect("inline kernel");
        let art_inline = pb_inline
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 1,
            })
            .expect("finish inline");
        let k_inline = match &art_inline.step_graph().nodes()[0] {
            StepNode::Kernel(k) => k.clone(),
            _ => unreachable!(),
        };

        // 2. Hoisted 2-stage (PreQuantizeActI8 -> Contract) pipeline.
        let spec = CpuActPreQuantSpec {
            src_tensor: TensorId(0),
            src_storage: seismic_loop_ir::StorageId(0),
            group_elems,
            logical_m: SymExpr::Const(m as i64),
            logical_k: SymExpr::Const(k as i64),
            src_row_stride_elems: SymExpr::Const(k as i64),
            dst_scratch_tensor: TensorId(3),
            packet_bytes: group_elems + 8,
        };
        let num_subs = (k as u32) / group_elems;
        let pq_grid_x = num_subs.div_ceil(8);
        let mut pb_hoisted = PlanBuilder::new(&prog, target);
        let pq_id = pb_hoisted
            .push_kernel(
                ScheduledGraph {
                    nodes: vec![ScheduledNode {
                        work_domains: vec![],
                        kind: ScheduledNodeKind::PreQuantizeActI8 { spec: spec.clone() },
                        mapping: ExecutionMapping::CpuSimd {
                            worker_axis: 0,
                            simd_axis: 1,
                            simd_lanes: 1,
                        },
                        outputs: vec![],
                    }],
                },
                DispatchGrid::Direct([
                    SymExpr::Const(i64::from(pq_grid_x)),
                    SymExpr::Const(m as i64),
                    SymExpr::Const(1),
                ]),
                [1, 1, 1],
                ResourceBudget {
                    regs_per_thread: 16,
                    smem_bytes: 0,
                    min_ctas_per_sm: 1,
                    required_subgroup_size: None,
                },
            )
            .expect("prequant kernel");
        let c_id = pb_hoisted
            .push_kernel_with_multi_row_warp_mapping(
                contract_graph,
                DispatchGrid::Direct([
                    SymExpr::Const(i64::from(grid_x)),
                    SymExpr::Const(i64::from(grid_y)),
                    SymExpr::Const(1),
                ]),
                [sg, 1, 1],
                budget,
                Some(mrw),
            )
            .expect("hoisted contract kernel");
        pb_hoisted.set_kernel_prequant_acts(c_id, vec![spec.clone()]);
        pb_hoisted.push_edge(pq_id, c_id, seismic_schedule::StepEdgeKind::Data);
        let art_hoisted = pb_hoisted
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 1,
            })
            .expect("finish hoisted");
        let k_pq = match &art_hoisted.step_graph().nodes()[0] {
            StepNode::Kernel(k) => k.clone(),
            _ => unreachable!(),
        };
        let k_hoisted = match &art_hoisted.step_graph().nodes()[1] {
            StepNode::Kernel(k) => k.clone(),
            _ => unreachable!(),
        };

        let mut ctx = LoweringContext::default();
        ctx.policy = ctx.policy.with_quant_accum_admission(
            seismic_codegen::lower::QuantAccumulationAdmission::QuantizedActI8,
        );
        ctx.abi.m_extent = Some(m as u32);
        ctx.abi.n_extent = Some(n as u32);
        ctx.abi.k_extent = Some(k as u32);
        ctx.abi.tensor_dtypes.insert(TensorId(0), DType::F32);
        ctx.abi.tensor_dtypes.insert(TensorId(2), DType::F32);
        ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
        ctx.abi.tensor_ordinals.insert(TensorId(1), 1);
        ctx.abi.tensor_ordinals.insert(TensorId(2), 2);
        ctx.abi.tensor_ordinals.insert(TensorId(3), 3);
        ctx.abi.tensor_origin_aligned_16b.insert(TensorId(0));

        let em_inline = CpuSimdEmitter::new(host_isa, format!("slice4b_inline_{fmt_name}"));
        lower_scheduled_kernel(&em_inline, &k_inline, &ctx).expect("lower inline");

        let em_pq = CpuSimdEmitter::new(host_isa, format!("slice4b_pq_{fmt_name}"));
        lower_scheduled_kernel(&em_pq, &k_pq, &ctx).expect("lower prequant");
        let pq_src = em_pq.finish_c_source();
        let pq_body = pq_src
            .split_once("void slice4b_pq_")
            .map(|(_, r)| r)
            .unwrap_or(&pq_src);
        assert!(
            pq_body.contains("sv_quantize_subblock_i8("),
            "PreQuantizeActI8 stage must emit sv_quantize_subblock_i8"
        );

        let em_hoisted = CpuSimdEmitter::new(host_isa, format!("slice4b_hoisted_{fmt_name}"));
        lower_scheduled_kernel(&em_hoisted, &k_hoisted, &ctx).expect("lower hoisted contract");
        let hoisted_src = em_hoisted.finish_c_source();
        let hoisted_body = hoisted_src
            .split_once("void slice4b_hoisted_")
            .map(|(_, r)| r)
            .unwrap_or(&hoisted_src);
        assert!(
            !hoisted_body.contains("sv_quantize_subblock_i8("),
            "Hoisted contraction must NOT re-quantize activations inside grid_n tiles:\n{hoisted_body}"
        );

        let comp_inline = em_inline.compile_native().expect("compile inline");
        let comp_pq = em_pq.compile_native().expect("compile prequant");
        let comp_hoisted = em_hoisted.compile_native().expect("compile hoisted");

        let mut out_inline = vec![-1.0f32; m * n];
        let mut out_hoisted = vec![-2.0f32; m * n];
        let mut qx_scratch = vec![0u8; m * (num_subs as usize) * (spec.packet_bytes as usize)];

        let bufs_inline = [
            x_bytes.as_ptr() as u64,
            w_bytes.as_ptr() as u64,
            out_inline.as_mut_ptr() as u64,
        ];
        let bufs_hoisted = [
            x_bytes.as_ptr() as u64,
            w_bytes.as_ptr() as u64,
            out_hoisted.as_mut_ptr() as u64,
            qx_scratch.as_mut_ptr() as u64,
        ];
        unsafe {
            comp_inline.call_grid(&bufs_inline, &[], [grid_x, grid_y, 1], sg);
            comp_pq.call_grid(&bufs_hoisted, &[], [pq_grid_x, m as u32, 1], 1);
            comp_hoisted.call_grid(&bufs_hoisted, &[], [grid_x, grid_y, 1], sg);
        }

        for idx in 0..(m * n) {
            assert_eq!(
                out_hoisted[idx].to_bits(),
                out_inline[idx].to_bits(),
                "bit-exact parity mismatch on {fmt_name} at elem {idx}: hoisted={}, inline={}",
                out_hoisted[idx],
                out_inline[idx]
            );
        }
    }
}

/// mv5e2s #2a witness: `PreQuantizeActI8` must evaluate `src_row_stride_elems` in
/// full 64-bit (`eval_sym_expr_u64` + `mul_u64_by_u32_exact`), never narrowing a
/// `>= 2^32` source row pitch to `u32` (which would truncate `2^32` to `0` and
/// alias row 1 onto row 0).
#[test]
fn mv5e2s_2a_prequantize_act_i8_preserves_64bit_src_row_stride() {
    use seismic_codegen::cpu::{CpuIsa, CpuSimdEmitter};
    use seismic_schedule::CpuActPreQuantSpec;

    let host_isa = if cfg!(target_arch = "aarch64") {
        CpuIsa::ArmNeonSdot
    } else {
        CpuIsa::X86Avx512Vnni
    };
    let sg = host_isa.native_simd_lanes();
    let target = test_cpu_device(host_isa.target_str(), sg, sg, 128);
    let prog = LoopProgram {
        source_hash: 0x5E2A,
        params: vec![],
        tensors: vec![],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![],
            yields: vec![],
            local_scratches: Vec::new(),
        },
        result: RegionValue::Tensor(TensorId(1)),
        use_edges: vec![],
        precision: PrecisionContract::default_fidelity_margin(),
        work_domains: vec![],
    };
    let huge_stride: i64 = 1i64 << 32; // 4_294_967_296 elements (truncates to 0 in u32!)
    let spec = CpuActPreQuantSpec {
        src_tensor: TensorId(0),
        src_storage: seismic_loop_ir::StorageId(0),
        group_elems: 32,
        logical_m: SymExpr::Const(2),
        logical_k: SymExpr::Const(64),
        src_row_stride_elems: SymExpr::Const(huge_stride),
        dst_scratch_tensor: TensorId(1),
        packet_bytes: 40,
    };
    let mut pb = PlanBuilder::new(&prog, target);
    pb.push_kernel(
        ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![],
                kind: ScheduledNodeKind::PreQuantizeActI8 { spec },
                mapping: ExecutionMapping::CpuSimd {
                    worker_axis: 0,
                    simd_axis: 1,
                    simd_lanes: 1,
                },
                outputs: vec![],
            }],
        },
        DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(2), SymExpr::Const(1)]),
        [1, 1, 1],
        ResourceBudget {
            regs_per_thread: 16,
            smem_bytes: 0,
            min_ctas_per_sm: 1,
            required_subgroup_size: None,
        },
    )
    .expect("push prequant kernel");
    let art = pb
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish");
    let k_pq = match &art.step_graph().nodes()[0] {
        StepNode::Kernel(k) => k.clone(),
        _ => unreachable!(),
    };
    let mut ctx = LoweringContext::default();
    ctx.abi.tensor_dtypes.insert(TensorId(0), DType::F32);
    ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
    ctx.abi.tensor_ordinals.insert(TensorId(1), 1);

    let em = CpuSimdEmitter::new(host_isa, "mv5e2s_2a_huge_stride");
    lower_scheduled_kernel(&em, &k_pq, &ctx).expect("lower prequant with 2^32 stride");
    let c_src = em.finish_c_source();
    let body = c_src
        .split_once("void mv5e2s_2a_huge_stride")
        .map(|(_, r)| r)
        .unwrap_or(&c_src);
    assert!(
        body.contains("0x0000000100000000ULL"),
        "mv5e2s #2a: PreQuantizeActI8 must preserve 64-bit src_row_stride_elems = 2^32 (0x0000000100000000ULL):\n{body}"
    );
}

/// mv5e2s #2b witness: physical `K = 64` (so `src_row_stride_elems = 64`,
/// `spec.logical_k = 64`, `packet_row_stride_groups = 2`), reduction `K = 32`,
/// `group = 32` (`full_subs = 1`) MUST produce identical packet row stride in
/// BOTH producer (`PreQuantizeActI8`) and consumer (`Contract`) and match the
/// inline oracle bit-for-bit across all rows!
#[test]
fn mv5e2s_2b_prequantize_act_i8_physical_k64_reduction_k32_matches_oracle() {
    use seismic_codegen::cpu::{CpuIsa, CpuSimdEmitter};
    use seismic_schedule::{CpuActPreQuantSpec, MultiRowWarpMapping, WarpRowLayout};

    let host_isa = if cfg!(target_arch = "aarch64") {
        CpuIsa::ArmNeonSdot
    } else {
        CpuIsa::X86Avx512Vnni
    };

    let m = 4usize;
    let n = 16usize;
    let phys_k = 64usize;
    let red_k = 32usize;
    let group_elems = 32u32;

    let fmt = OperandFormat::from_registry_name("q8g32s@rows8").expect("q8g32s@rows8 format");
    let w_bytes = make_valid_stored_bytes(&fmt, n, red_k, 0x5E2B);
    // Distinct values across every row and both 32-element halves of physical_K=64
    // so reading row 0's second sub-block instead of row 1's first sub-block fails immediately.
    let x_ref: Vec<f32> = (0..(m * phys_k))
        .map(|i| {
            let row = i / phys_k;
            let col = i % phys_k;
            ((row as f32 + 1.0) * 1.75) + (((col * 13 + row * 7) % 17) as f32 - 8.0) * 0.25
        })
        .collect();
    let x_bytes: Vec<u8> = x_ref.iter().flat_map(|v| v.to_le_bytes()).collect();

    let w_recipe = ExecutableOperandRecipe::try_new(
        fmt.clone(),
        OperandView::ScalarDecoded(DType::F32),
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
    .expect("rows8 recipe");
    let x_fmt = OperandFormat::dense(registry::representation("f32").unwrap(), DType::F32);
    let x_recipe = ExecutableOperandRecipe::try_new(
        x_fmt,
        OperandView::DirectNative(MatrixElem::F32),
        None,
        DecodePlacement::InRegister,
        None,
        None,
        vec![],
        false,
    )
    .expect("f32 x recipe");

    let sg = host_isa.native_simd_lanes();
    let tile_m = 4u32;
    let tile_n = sg;
    let grid_x = (n as u32).div_ceil(tile_n);
    let grid_y = (m as u32).div_ceil(tile_m);
    let target = test_cpu_device(host_isa.target_str(), sg, sg, 128);
    let prog = LoopProgram {
        source_hash: 0x5E2B,
        params: vec![],
        tensors: vec![],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![],
            yields: vec![],
            local_scratches: Vec::new(),
        },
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
    let contract_graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![StmtId(0)],
                recipes: vec![(TensorId(0), x_recipe), (TensorId(1), w_recipe)],
                tile_m,
                tile_n,
                tile_k: red_k as u32,
                stages: 1,
                use_cp_async: false,
                streaming_loads: true,
                smem_swizzle: None,
            },
            mapping: ExecutionMapping::CpuSimd {
                worker_axis: 0,
                simd_axis: 1,
                simd_lanes: sg,
            },
            outputs: vec![ResultEdge {
                val: ValId(0),
                residency: ValueResidency::Global(TensorId(2)),
                consumers: vec![],
            }],
        }],
    };
    let mrw = MultiRowWarpMapping {
        logical_n: SymExpr::Const(n as i64),
        tile_n,
        rows_per_warp: tile_n,
        subgroup_size: sg,
        code_word_schedule: seismic_schedule::CodeWordSchedule::FullSubblockPreload,
        access_mode: seismic_schedule::AccessMode::Streaming,
        row_layout: WarpRowLayout::LanePerRow,
        tile_m,
        logical_m: SymExpr::Const(m as i64),
        segments: Vec::new(),
    };
    let budget = ResourceBudget {
        regs_per_thread: 64,
        smem_bytes: 0,
        min_ctas_per_sm: 1,
        required_subgroup_size: None,
    };

    // Inline oracle
    let mut pb_inline = PlanBuilder::new(&prog, target.clone());
    pb_inline
        .push_kernel_with_multi_row_warp_mapping(
            contract_graph.clone(),
            DispatchGrid::Direct([
                SymExpr::Const(i64::from(grid_x)),
                SymExpr::Const(i64::from(grid_y)),
                SymExpr::Const(1),
            ]),
            [sg, 1, 1],
            budget,
            Some(mrw.clone()),
        )
        .expect("inline kernel");
    let art_inline = pb_inline
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish inline");
    let k_inline = match &art_inline.step_graph().nodes()[0] {
        StepNode::Kernel(k) => k.clone(),
        _ => unreachable!(),
    };

    // Hoisted pipeline where physical_K = 64 (packet_row_stride_groups = 2) while reduction_K = 32 (full_subs = 1)
    let spec = CpuActPreQuantSpec {
        src_tensor: TensorId(0),
        src_storage: seismic_loop_ir::StorageId(0),
        group_elems,
        logical_m: SymExpr::Const(m as i64),
        logical_k: SymExpr::Const(phys_k as i64),
        src_row_stride_elems: SymExpr::Const(phys_k as i64),
        dst_scratch_tensor: TensorId(3),
        packet_bytes: group_elems + 8,
    };
    assert_eq!(spec.packet_row_stride_groups(), SymExpr::Const(2));

    let num_subs = (phys_k as u32) / group_elems;
    let pq_grid_x = num_subs.div_ceil(8);
    let mut pb_hoisted = PlanBuilder::new(&prog, target);
    let pq_id = pb_hoisted
        .push_kernel(
            ScheduledGraph {
                nodes: vec![ScheduledNode {
                    work_domains: vec![],
                    kind: ScheduledNodeKind::PreQuantizeActI8 { spec: spec.clone() },
                    mapping: ExecutionMapping::CpuSimd {
                        worker_axis: 0,
                        simd_axis: 1,
                        simd_lanes: 1,
                    },
                    outputs: vec![],
                }],
            },
            DispatchGrid::Direct([
                SymExpr::Const(i64::from(pq_grid_x)),
                SymExpr::Const(m as i64),
                SymExpr::Const(1),
            ]),
            [1, 1, 1],
            ResourceBudget {
                regs_per_thread: 16,
                smem_bytes: 0,
                min_ctas_per_sm: 1,
                required_subgroup_size: None,
            },
        )
        .expect("prequant kernel");
    let c_id = pb_hoisted
        .push_kernel_with_multi_row_warp_mapping(
            contract_graph,
            DispatchGrid::Direct([
                SymExpr::Const(i64::from(grid_x)),
                SymExpr::Const(i64::from(grid_y)),
                SymExpr::Const(1),
            ]),
            [sg, 1, 1],
            budget,
            Some(mrw),
        )
        .expect("hoisted contract kernel");
    pb_hoisted.set_kernel_prequant_acts(c_id, vec![spec.clone()]);
    pb_hoisted.push_edge(pq_id, c_id, seismic_schedule::StepEdgeKind::Data);
    let art_hoisted = pb_hoisted
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish hoisted");
    let k_pq = match &art_hoisted.step_graph().nodes()[0] {
        StepNode::Kernel(k) => k.clone(),
        _ => unreachable!(),
    };
    let k_hoisted = match &art_hoisted.step_graph().nodes()[1] {
        StepNode::Kernel(k) => k.clone(),
        _ => unreachable!(),
    };

    let mut ctx = LoweringContext::default();
    ctx.policy = ctx.policy.with_quant_accum_admission(
        seismic_codegen::lower::QuantAccumulationAdmission::QuantizedActI8,
    );
    ctx.abi.m_extent = Some(m as u32);
    ctx.abi.n_extent = Some(n as u32);
    ctx.abi.k_extent = Some(red_k as u32);
    ctx.abi.tensor_dtypes.insert(TensorId(0), DType::F32);
    ctx.abi.tensor_dtypes.insert(TensorId(2), DType::F32);
    ctx.abi.tensor_strides.insert(
        TensorId(0),
        vec![SymExpr::Const(phys_k as i64), SymExpr::Const(1)],
    );
    ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
    ctx.abi.tensor_ordinals.insert(TensorId(1), 1);
    ctx.abi.tensor_ordinals.insert(TensorId(2), 2);
    ctx.abi.tensor_ordinals.insert(TensorId(3), 3);

    let em_inline = CpuSimdEmitter::new(host_isa, "mv5e2s_2b_inline");
    lower_scheduled_kernel(&em_inline, &k_inline, &ctx).expect("lower inline");
    let em_pq = CpuSimdEmitter::new(host_isa, "mv5e2s_2b_pq");
    lower_scheduled_kernel(&em_pq, &k_pq, &ctx).expect("lower pq");
    let em_hoisted = CpuSimdEmitter::new(host_isa, "mv5e2s_2b_hoisted");
    lower_scheduled_kernel(&em_hoisted, &k_hoisted, &ctx).expect("lower hoisted");

    let comp_inline = em_inline.compile_native().expect("compile inline");
    let comp_pq = em_pq.compile_native().expect("compile pq");
    let comp_hoisted = em_hoisted.compile_native().expect("compile hoisted");

    let mut out_inline = vec![-1.0f32; m * n];
    let mut out_hoisted = vec![-2.0f32; m * n];
    let mut qx_scratch = vec![0u8; m * (num_subs as usize) * (spec.packet_bytes as usize)];

    let bufs_inline = [
        x_bytes.as_ptr() as u64,
        w_bytes.as_ptr() as u64,
        out_inline.as_mut_ptr() as u64,
    ];
    let bufs_hoisted = [
        x_bytes.as_ptr() as u64,
        w_bytes.as_ptr() as u64,
        out_hoisted.as_mut_ptr() as u64,
        qx_scratch.as_mut_ptr() as u64,
    ];
    unsafe {
        comp_inline.call_grid(&bufs_inline, &[], [grid_x, grid_y, 1], sg);
        comp_pq.call_grid(&bufs_hoisted, &[], [pq_grid_x, m as u32, 1], 1);
        comp_hoisted.call_grid(&bufs_hoisted, &[], [grid_x, grid_y, 1], sg);
    }

    for idx in 0..(m * n) {
        assert_eq!(
            out_hoisted[idx].to_bits(),
            out_inline[idx].to_bits(),
            "mv5e2s #2b: physical_K=64 / reduction_K=32 parity mismatch at elem {idx} (row {}, col {}): hoisted={}, inline={}",
            idx / n,
            idx % n,
            out_hoisted[idx],
            out_inline[idx]
        );
    }
}

/// mv5e2s #3 execution witness: `AxisBinding::CtaGridStrided` capping `17` logical
/// ordinals at `grid_limit = 8` CTAs executes all 17 ordinals (CTA 0 executes
/// ordinals `0, 8, 16`) and writes exact expected values for every element.
#[test]
fn mv5e2s_3_cta_grid_strided_executes_all_17_ordinals_with_8_ctas() {
    use seismic_codegen::cpu::{CpuIsa, CpuSimdEmitter};
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_loop_ir::{AxisId, PureBinaryOp, PureExpr, Stmt};
    use seismic_schedule::{
        AxisBinding, GpuAxisDim, KernelSyncProtocol, RootExecutionMode, ScheduledCoordinateMap,
    };

    let host_isa = if cfg!(target_arch = "aarch64") {
        CpuIsa::ArmNeonSdot
    } else {
        CpuIsa::X86Avx512Vnni
    };
    let sg = host_isa.native_simd_lanes();
    let target = test_cpu_device(host_isa.target_str(), sg, sg, 128);

    // out[i] = in[i] + 100.0 for i in 0..17
    let load_stmt = Stmt::Load {
        dst: ValId(0),
        scope: ControlScopeId(1),
        tensor: TensorId(0),
        indices: vec![PureExpr::Axis(AxisId(0))],
        component: None,
        dtype: DType::F32,
    };
    let add_stmt = Stmt::Let {
        dst: ValId(1),
        expr: PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs: Box::new(PureExpr::Val(ValId(0))),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::F32(100.0f32.to_bits()))),
            dtype: DType::F32,
        },
        dtype: DType::F32,
    };
    let store_stmt = Stmt::Store {
        scope: ControlScopeId(1),
        tensor: TensorId(1),
        indices: vec![PureExpr::Axis(AxisId(0))],
        value: PureExpr::Val(ValId(1)),
    };
    let loop_stmt = Stmt::For {
        axis: AxisId(0),
        domain: WorkDomainId(0),
        start: SymExpr::Const(0),
        end: SymExpr::Const(17),
        step: SymExpr::Const(1),
        parallel: true,
        carries: vec![],
        body: Block {
            scope: ControlScopeId(1),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![
                (StmtId(1), load_stmt),
                (StmtId(2), add_stmt),
                (StmtId(3), store_stmt),
            ],
            yields: vec![],
            local_scratches: vec![],
        },
    };
    let prog = LoopProgram {
        source_hash: 0x5E23,
        params: vec![],
        tensors: vec![],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(StmtId(0), loop_stmt)],
            yields: vec![],
            local_scratches: vec![],
        },
        result: RegionValue::Tensor(TensorId(1)),
        use_edges: vec![],
        precision: PrecisionContract::default_fidelity_margin(),
        work_domains: vec![WorkDomainRecord {
            id: WorkDomainId(0),
            kind: WorkDomainKind::Parallel,
            has_observable_side_effect: false,
            status: WorkDomainStatus::Unassigned,
        }],
    };

    let coord_map = ScheduledCoordinateMap {
        root_mode: RootExecutionMode::ParallelGrid,
        subgroup_size: sg,
        bindings: vec![(
            AxisId(0),
            AxisBinding::CtaGridStrided {
                dim: GpuAxisDim::X,
                extent: SymExpr::Const(17),
                grid_limit: 8,
                start: SymExpr::Const(0),
                step: SymExpr::Const(1),
            },
        )],
        grid_stride_domains: Vec::new(),
    };
    let mut pb = PlanBuilder::new(&prog, target);
    pb.push_kernel_with_coordinate_map(
        ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::ExactOrderedParallelOut {
                    stmts: vec![StmtId(0)],
                    parallel_output_axes: vec![0],
                },
                mapping: ExecutionMapping::CpuSimd {
                    worker_axis: 0,
                    simd_axis: 0,
                    simd_lanes: 1,
                },
                outputs: vec![],
            }],
        },
        DispatchGrid::Direct([SymExpr::Const(8), SymExpr::Const(1), SymExpr::Const(1)]),
        [1, 1, 1],
        ResourceBudget {
            regs_per_thread: 16,
            smem_bytes: 0,
            min_ctas_per_sm: 1,
            required_subgroup_size: None,
        },
        None,
        KernelSyncProtocol::default(),
        None,
        coord_map,
    )
    .expect("push grid-strided kernel");
    let art = pb
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish");
    let kernel = match &art.step_graph().nodes()[0] {
        StepNode::Kernel(k) => k.clone(),
        _ => unreachable!(),
    };

    let mut ctx = LoweringContext::default().with_program(&prog);
    ctx.abi.tensor_dtypes.insert(TensorId(0), DType::F32);
    ctx.abi.tensor_dtypes.insert(TensorId(1), DType::F32);
    ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
    ctx.abi.tensor_ordinals.insert(TensorId(1), 1);
    ctx.abi
        .tensor_extents
        .insert(TensorId(0), vec![SymExpr::Const(17)]);
    ctx.abi
        .tensor_extents
        .insert(TensorId(1), vec![SymExpr::Const(17)]);
    ctx.abi
        .tensor_strides
        .insert(TensorId(0), vec![SymExpr::Const(1)]);
    ctx.abi
        .tensor_strides
        .insert(TensorId(1), vec![SymExpr::Const(1)]);

    let em = CpuSimdEmitter::new(host_isa, "mv5e2s_3_grid_strided");
    lower_scheduled_kernel(&em, &kernel, &ctx).expect("lower CtaGridStrided kernel");
    let compiled = em.compile_native().expect("compile CtaGridStrided kernel");

    let input: Vec<f32> = (0..17).map(|i| (i as f32) * 3.0 + 1.0).collect();
    let mut output = vec![-999.0f32; 17];
    let bufs = [input.as_ptr() as u64, output.as_mut_ptr() as u64];
    unsafe {
        // Launch ONLY 8 CTAs; CTA 0 must execute ordinals 0, 8, 16!
        compiled.call_grid(&bufs, &[], [8, 1, 1], 1);
    }
    for i in 0..17 {
        let expected = input[i] + 100.0;
        assert_eq!(
            output[i], expected,
            "mv5e2s #3: ordinal {i} (CTA {}) mismatch: got {}, expected {}",
            i % 8,
            output[i],
            expected
        );
    }
}

/// mfk85w #1 witness (part A): `extent = u32::MAX` with `grid_limit = 8` MUST
/// emit a proven-terminating 64-bit trip-count loop (NEVER `add.u32` wraparound
/// `0xfffffff8 + 8 -> 0`) on BOTH PTX and CPU C (and MSL).
#[test]
fn mfk85w_1_grid_strided_u32_max_no_wraparound_in_ptx_and_cpu_c() {
    use seismic_codegen::cpu::{CpuIsa, CpuSimdEmitter};
    use seismic_codegen::msl::{MslEmitter, MslVersion};
    use seismic_codegen::ptx::{PtxArch, PtxEmitter};
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_loop_ir::{AxisId, PureBinaryOp, PureExpr, Stmt};
    use seismic_schedule::{
        AxisBinding, GpuAxisDim, KernelSyncProtocol, RootExecutionMode, ScheduledCoordinateMap,
    };

    let target = test_device_spec(
        "sm_120",
        1024,
        1,
        64 * 1024,
        128,
        8,
        [32, 32],
        vec![],
        true,
        true,
        None,
        DialectVersionFloor::CudaPtx {
            sm_arch: 120,
            ptx_major: 8,
            ptx_minor: 7,
        },
        OnChipHierarchySpec::default(),
    );

    let ext_max = SymExpr::Const(i64::from(u32::MAX));
    let loop_stmt = Stmt::For {
        axis: AxisId(0),
        domain: WorkDomainId(0),
        start: SymExpr::Const(0),
        end: ext_max.clone(),
        step: SymExpr::Const(1),
        parallel: true,
        carries: vec![],
        body: Block {
            scope: ControlScopeId(1),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![
                (
                    StmtId(1),
                    Stmt::Load {
                        dst: ValId(0),
                        scope: ControlScopeId(1),
                        tensor: TensorId(0),
                        indices: vec![PureExpr::Axis(AxisId(0))],
                        component: None,
                        dtype: DType::F32,
                    },
                ),
                (
                    StmtId(2),
                    Stmt::Let {
                        dst: ValId(1),
                        expr: PureExpr::Binary {
                            op: PureBinaryOp::Add,
                            lhs: Box::new(PureExpr::Val(ValId(0))),
                            rhs: Box::new(PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits()))),
                            dtype: DType::F32,
                        },
                        dtype: DType::F32,
                    },
                ),
                (
                    StmtId(3),
                    Stmt::Store {
                        scope: ControlScopeId(1),
                        tensor: TensorId(1),
                        indices: vec![PureExpr::Axis(AxisId(0))],
                        value: PureExpr::Val(ValId(1)),
                    },
                ),
            ],
            yields: vec![],
            local_scratches: vec![],
        },
    };
    let prog = LoopProgram {
        source_hash: 0xF851,
        params: vec![],
        tensors: vec![],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(StmtId(0), loop_stmt)],
            yields: vec![],
            local_scratches: vec![],
        },
        result: RegionValue::Tensor(TensorId(1)),
        use_edges: vec![],
        precision: PrecisionContract::default_fidelity_margin(),
        work_domains: vec![WorkDomainRecord {
            id: WorkDomainId(0),
            kind: WorkDomainKind::Parallel,
            has_observable_side_effect: false,
            status: WorkDomainStatus::Unassigned,
        }],
    };

    let coord_map = ScheduledCoordinateMap {
        root_mode: RootExecutionMode::ParallelGrid,
        subgroup_size: 32,
        bindings: vec![(
            AxisId(0),
            AxisBinding::CtaGridStrided {
                dim: GpuAxisDim::X,
                extent: ext_max.clone(),
                grid_limit: 8,
                start: SymExpr::Const(0),
                step: SymExpr::Const(1),
            },
        )],
        grid_stride_domains: Vec::new(),
    };
    let mut pb = PlanBuilder::new(&prog, target);
    pb.push_kernel_with_coordinate_map(
        ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::ExactOrderedParallelOut {
                    stmts: vec![StmtId(0)],
                    parallel_output_axes: vec![0],
                },
                mapping: ExecutionMapping::GpuSimt {
                    cta_axes: [0, u8::MAX, u8::MAX],
                    warp_axis: u8::MAX,
                    lane_axis: u8::MAX,
                },
                outputs: Vec::new(),
            }],
        },
        DispatchGrid::Direct([SymExpr::Const(8), SymExpr::Const(1), SymExpr::Const(1)]),
        [1, 1, 1],
        ResourceBudget {
            smem_bytes: 0,
            regs_per_thread: 32,
            min_ctas_per_sm: 1,
            required_subgroup_size: None,
        },
        None,
        KernelSyncProtocol::default(),
        None,
        coord_map,
    )
    .expect("push u32::MAX grid-strided kernel");
    let art = pb
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish");
    let StepNode::Kernel(kernel) = &art.step_graph().nodes()[0] else {
        unreachable!()
    };

    let mut ctx = LoweringContext::default().with_program(&prog);
    ctx.abi.tensor_dtypes.insert(TensorId(0), DType::F32);
    ctx.abi.tensor_dtypes.insert(TensorId(1), DType::F32);
    ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
    ctx.abi.tensor_ordinals.insert(TensorId(1), 1);
    ctx.abi.tensor_extents.insert(TensorId(0), vec![ext_max.clone()]);
    ctx.abi.tensor_extents.insert(TensorId(1), vec![ext_max]);
    ctx.abi.tensor_strides.insert(TensorId(0), vec![SymExpr::Const(1)]);
    ctx.abi.tensor_strides.insert(TensorId(1), vec![SymExpr::Const(1)]);

    // 1. PTX verification: 64-bit trip-count loop (div.u64 + setp.lt.u64), no 32-bit induction wrap.
    let ptx_em = PtxEmitter::new(PtxArch::Sm120, "mfk85w_1_u32_max", ctx.direct_launch_abi());
    lower_scheduled_kernel(&ptx_em, kernel, &ctx).expect("lower PTX u32::MAX grid-strided");
    let ptx = ptx_em.finish();
    assert!(
        ptx.contains("setp.lt.u64") && ptx.contains("div.u64"),
        "mfk85w #1: PTX grid-stride loop must compute 64-bit trip count with setp.lt.u64 + div.u64:\n{ptx}"
    );
    assert!(
        !ptx.contains("add.u32"),
        "mfk85w #1: PTX grid-stride loop must NOT use wrapping 32-bit induction add.u32:\n{ptx}"
    );

    // 2. MSL verification: 64-bit `ulong` proven-terminating while loop (no `for (uint ... += 4294967295u)`).
    let msl_em = MslEmitter::new(MslVersion::Metal3_2, "mfk85w_1_u32_max", ctx.direct_launch_abi());
    lower_scheduled_kernel(&msl_em, kernel, &ctx).expect("lower MSL u32::MAX grid-strided");
    let msl = msl_em.finish();
    assert!(
        msl.contains("while (true)") && msl.contains("ulong"),
        "mfk85w #1: MSL grid-stride loop must use 64-bit ulong trip-count while loop:\n{msl}"
    );

    // 3. CPU C verification: 64-bit trip-count loop.
    let host_isa = if cfg!(target_arch = "aarch64") {
        CpuIsa::ArmNeonSdot
    } else {
        CpuIsa::X86Avx512Vnni
    };
    let cpu_em = CpuSimdEmitter::new(host_isa, "mfk85w_1_u32_max");
    lower_scheduled_kernel(&cpu_em, kernel, &ctx).expect("lower CPU u32::MAX grid-strided");
    let c_src = cpu_em.finish_c_source();
    assert!(
        c_src.contains("0x00000000ffffffffULL") || c_src.contains("0x00000000FFFFFFFFULL"),
        "mfk85w #1: CPU C must carry u32::MAX extent in 64-bit:\n{c_src}"
    );
    assert!(
        c_src.contains("sv_cmp_u64") && c_src.contains("for (;;)"),
        "mfk85w #1: CPU C must emit 64-bit proven-terminating loop:\n{c_src}"
    );
}

/// mfk85w #1 witness (part B): symbolic `65536 * 65536` (`2^32`) extent with
/// explicit `CtaGridStrideDomain` (NO `Min(...)` in `DispatchGrid`) MUST:
/// 1. Evaluate `M * N` in 64-bit (`mul.wide.u32` / `mul.lo.u64`, NOT `mul.lo.u32` truncation).
/// 2. Unflatten `CtaLinearized` axes from 64-bit `cta_ord` (`div.u64` / `rem.u64`).
/// 3. Execute cleanly on CPU without any `Min(...)` pattern matching in `DispatchGrid`.
#[test]
fn mfk85w_1_explicit_grid_stride_domain_65536x65536_u64_and_live_cpu() {
    use seismic_codegen::cpu::{CpuIsa, CpuSimdEmitter};
    use seismic_codegen::ptx::{PtxArch, PtxEmitter};
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_loop_ir::{AxisId, PureBinaryOp, PureExpr, Stmt};
    use seismic_schedule::{
        AxisBinding, CtaGridStrideDomain, GpuAxisDim, KernelSyncProtocol, RootExecutionMode,
        ScheduledCoordinateMap,
    };

    let host_isa = if cfg!(target_arch = "aarch64") {
        CpuIsa::ArmNeonSdot
    } else {
        CpuIsa::X86Avx512Vnni
    };
    let sg = host_isa.native_simd_lanes();
    let target = test_cpu_device(host_isa.target_str(), sg, sg, 128);

    let sym_m = SymExpr::Extent {
        tensor: TensorId(0),
        axis: 0,
    };
    let sym_n = SymExpr::Extent {
        tensor: TensorId(0),
        axis: 1,
    };
    let total_mn = SymExpr::Mul(Box::new(sym_m.clone()), Box::new(sym_n.clone()));

    let inner_loop = Stmt::For {
        axis: AxisId(1),
        domain: WorkDomainId(0),
        start: SymExpr::Const(0),
        end: sym_n.clone(),
        step: SymExpr::Const(1),
        parallel: true,
        carries: vec![],
        body: Block {
            scope: ControlScopeId(2),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![
                (
                    StmtId(2),
                    Stmt::Load {
                        dst: ValId(0),
                        scope: ControlScopeId(2),
                        tensor: TensorId(0),
                        indices: vec![
                            PureExpr::Axis(AxisId(0)),
                            PureExpr::Axis(AxisId(1)),
                        ],
                        component: None,
                        dtype: DType::F32,
                    },
                ),
                (
                    StmtId(3),
                    Stmt::Let {
                        dst: ValId(1),
                        expr: PureExpr::Binary {
                            op: PureBinaryOp::Add,
                            lhs: Box::new(PureExpr::Val(ValId(0))),
                            rhs: Box::new(PureExpr::Const(ReferenceScalar::F32(7.0f32.to_bits()))),
                            dtype: DType::F32,
                        },
                        dtype: DType::F32,
                    },
                ),
                (
                    StmtId(4),
                    Stmt::Store {
                        scope: ControlScopeId(2),
                        tensor: TensorId(1),
                        indices: vec![
                            PureExpr::Axis(AxisId(0)),
                            PureExpr::Axis(AxisId(1)),
                        ],
                        value: PureExpr::Val(ValId(1)),
                    },
                ),
            ],
            yields: vec![],
            local_scratches: vec![],
        },
    };
    let outer_loop = Stmt::For {
        axis: AxisId(0),
        domain: WorkDomainId(0),
        start: SymExpr::Const(0),
        end: sym_m.clone(),
        step: SymExpr::Const(1),
        parallel: true,
        carries: vec![],
        body: Block {
            scope: ControlScopeId(1),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(StmtId(1), inner_loop)],
            yields: vec![],
            local_scratches: vec![],
        },
    };
    let prog = LoopProgram {
        source_hash: 0xF852,
        params: vec![],
        tensors: vec![],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(StmtId(0), outer_loop)],
            yields: vec![],
            local_scratches: vec![],
        },
        result: RegionValue::Tensor(TensorId(1)),
        use_edges: vec![],
        precision: PrecisionContract::default_fidelity_margin(),
        work_domains: vec![WorkDomainRecord {
            id: WorkDomainId(0),
            kind: WorkDomainKind::Parallel,
            has_observable_side_effect: false,
            status: WorkDomainStatus::Unassigned,
        }],
    };

    // Physical DispatchGrid is plain `Const(3)` — NO `Min(...)` expression anywhere!
    // Lowering MUST read the explicit `CtaGridStrideDomain` from `ScheduledCoordinateMap`.
    let cap = 3u32;
    let coord_map = ScheduledCoordinateMap {
        root_mode: RootExecutionMode::ParallelGrid,
        subgroup_size: sg,
        bindings: vec![
            (
                AxisId(0),
                AxisBinding::CtaLinearized {
                    dim: GpuAxisDim::X,
                    stride: sym_n.clone(),
                    extent: sym_m.clone(),
                    start: SymExpr::Const(0),
                    step: SymExpr::Const(1),
                    is_outermost: true,
                },
            ),
            (
                AxisId(1),
                AxisBinding::CtaLinearized {
                    dim: GpuAxisDim::X,
                    stride: SymExpr::Const(1),
                    extent: sym_n.clone(),
                    start: SymExpr::Const(0),
                    step: SymExpr::Const(1),
                    is_outermost: false,
                },
            ),
        ],
        grid_stride_domains: vec![CtaGridStrideDomain {
            dim: GpuAxisDim::X,
            logical_extent: total_mn,
            physical_cap: cap,
        }],
    };

    let mut pb = PlanBuilder::new(&prog, target);
    pb.push_kernel_with_coordinate_map(
        ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::ExactOrderedParallelOut {
                    stmts: vec![StmtId(0)],
                    parallel_output_axes: vec![0, 1],
                },
                mapping: ExecutionMapping::CpuSimd {
                    worker_axis: 0,
                    simd_axis: 0,
                    simd_lanes: 1,
                },
                outputs: Vec::new(),
            }],
        },
        DispatchGrid::Direct([
            SymExpr::Const(i64::from(cap)),
            SymExpr::Const(1),
            SymExpr::Const(1),
        ]),
        [1, 1, 1],
        ResourceBudget {
            smem_bytes: 0,
            regs_per_thread: 32,
            min_ctas_per_sm: 1,
            required_subgroup_size: None,
        },
        None,
        KernelSyncProtocol::default(),
        None,
        coord_map,
    )
    .expect("push explicit CtaGridStrideDomain kernel");
    let art = pb
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish");
    let StepNode::Kernel(kernel) = &art.step_graph().nodes()[0] else {
        unreachable!()
    };

    let mut ctx = LoweringContext::default().with_program(&prog);
    ctx.abi.tensor_dtypes.insert(TensorId(0), DType::F32);
    ctx.abi.tensor_dtypes.insert(TensorId(1), DType::F32);
    ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
    ctx.abi.tensor_ordinals.insert(TensorId(1), 1);
    ctx.abi.extent_params.insert((TensorId(0), 0), 0);
    ctx.abi.extent_params.insert((TensorId(0), 1), 1);
    ctx.abi
        .tensor_extents
        .insert(TensorId(0), vec![sym_m.clone(), sym_n.clone()]);
    ctx.abi
        .tensor_extents
        .insert(TensorId(1), vec![sym_m, sym_n.clone()]);
    ctx.abi
        .tensor_strides
        .insert(TensorId(0), vec![sym_n.clone(), SymExpr::Const(1)]);
    ctx.abi
        .tensor_strides
        .insert(TensorId(1), vec![sym_n, SymExpr::Const(1)]);

    // 1. PTX verification: symbolic M * N evaluated in 64-bit (`mul.wide.u32` or `mul.lo.u64`)
    //    so M = N = 65536 never truncates to 0, and unflattened in 64-bit (`div.u64` + `rem.u64`).
    let ptx_em = PtxEmitter::new(PtxArch::Sm120, "mfk85w_1_sym_65536x65536", ctx.direct_launch_abi());
    lower_scheduled_kernel(&ptx_em, kernel, &ctx).expect("lower PTX symbolic M*N");
    let ptx = ptx_em.finish();
    assert!(
        ptx.contains("mul.wide.u32") || ptx.contains("mul.lo.u64"),
        "mfk85w #1: symbolic M*N extent must evaluate in 64-bit (not mul.lo.u32):\n{ptx}"
    );
    assert!(
        ptx.contains("div.u64") && ptx.contains("rem.u64"),
        "mfk85w #1: CtaLinearized axes under CtaGridStrideDomain must unflatten in 64-bit:\n{ptx}"
    );

    // 2. Live CPU execution: M = 4, N = 5 (20 logical ordinals) capped at 3 CTAs,
    //    verifying every (i, j) is visited via explicit CtaGridStrideDomain.
    let cpu_em = CpuSimdEmitter::new(host_isa, "mfk85w_1_live_cpu");
    lower_scheduled_kernel(&cpu_em, kernel, &ctx).expect("lower CPU CtaGridStrideDomain");
    let compiled = cpu_em
        .compile_native()
        .expect("compile CPU CtaGridStrideDomain");

    let (m_val, n_val) = (4usize, 5usize);
    let input: Vec<f32> = (0..(m_val * n_val)).map(|i| i as f32 * 2.0).collect();
    let mut output = vec![-1.0f32; m_val * n_val];
    let bufs = [input.as_ptr() as u64, output.as_mut_ptr() as u64];
    let params = [m_val as u64, n_val as u64];
    unsafe {
        compiled.call_grid(&bufs, &params, [cap, 1, 1], 1);
    }
    for i in 0..(m_val * n_val) {
        assert_eq!(
            output[i],
            input[i] + 7.0,
            "mfk85w #1: element {i} mismatch under explicit CtaGridStrideDomain"
        );
    }
}

/// DD-78 / Lane 116: RDNA3 Vulkan F16-only (`has_bf16: false`, `supported_mmas = [F16 16x16x16 -> F32]`)
/// `Q8_0` prefill must:
/// 1. Admit `F16 16x16x16` coopmat with `BindRequirement::DecodedWeightFitsF16` attached,
/// 2. Expand to multi-warp CTA tiles (`64x64x32`, 4 warps / 128 threads, `warps_m=2, warps_n=2`),
/// 3. Carry `CtaGridStrideDomain` on X (`physical_cap = 65_535`),
/// 4. Emit `SPV_KHR_cooperative_matrix` (`OpTypeCooperativeMatrixKHR` + `OpCooperativeMatrixMulAddKHR`),
/// 5. Prove `verify_decoded_weight_fits_f16` accepts real LLM scales and rejects AS-71 `scale=32768.0`.
#[test]
fn rdna3_vulkan_f16_only_q8_0_emits_multiwarp_coopmat_wmma_and_grid_stride_x() {
    use seismic_codegen::spirv::{SpirvEmitter, SpirvTarget};

    use seismic_operand::{BackendTarget, BindRequirement, TargetCapabilities};
    use seismic_schedule::{
        GpuAxisDim, ScheduleProgramOptions, StepNode, WarpRoleSplit,
    };

    let input = contraction::linear(
        ["M", "2048", "2048"], seismic_lang::registry::dense(DType::F16),
        seismic_lang::registry::representation("gguf_q8_0").unwrap(),
        seismic_lang::registry::dense(DType::F32), PrecisionContract::default_fidelity_margin(),
    );

    let wmma_f16 = test_atom(16, 16, 16, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32, MatrixLayoutTransparency::OpaqueCooperative);
    let target = test_device_spec(
        "vulkan-rdna3-f16-only",
        1024,
        32,
        64 * 1024,
        256,
        8,
        [32, 64],
        vec![wmma_f16],
        true,
        true,
        Some([65_535, 65_535, 65_535]),
        DialectVersionFloor::VulkanSpirv {
            api_major: 1,
            api_minor: 3,
            spirv_major: 1,
            spirv_minor: 6,
        },
        OnChipHierarchySpec::default(),
    );
    let caps = TargetCapabilities::from_backend(
        BackendTarget::Vulkan {
            subgroup_size: 32,
            has_coop_mat: true,
            has_int8_coop_mat: false,
            has_int_dot: true,
            has_bf16: false,
        },
        129,
    );
    let options = ScheduleProgramOptions::for_tests().with_row_range(129..u64::MAX);
    let (artifact, lowered, _, _) = seismic_runtime::execution::compile::inspect_program(
        &input, &target, &options.clone().with_row_range(1..u64::from(caps.batch_m) + 1),
    ).expect("schedule RDNA3 Q8_0");
    let prog = lowered.program;

    // 1. BindRequirement::DecodedWeightFitsF16 attached to weight tensor.
    assert!(
        artifact
            .bind_requirements()
            .iter()
            .any(|r| r.tensor == prog.tensors[1].id
                && r.requirement == BindRequirement::DecodedWeightFitsF16),
        "RDNA3 F16-only Q8_0 WMMA must require BindRequirement::DecodedWeightFitsF16, got {:?}",
        artifact.bind_requirements()
    );

    // 2. Verify bind-time proof accepts real LLM scales and rejects AS-71 scale=32768.0.
    let q8_fmt = OperandFormat::from_registry_name("gguf_q8_0").unwrap();
    let mut safe_block = vec![0u8; q8_fmt.bytes_per_block() as usize];
    safe_block[0..2].copy_from_slice(&f32_to_f16_bits(0.25).to_le_bytes());
    q8_fmt
        .verify_decoded_weight_fits_f16(&safe_block)
        .expect("real Q8_0 scale=0.25 must pass DecodedWeightFitsF16");
    let mut unsafe_block = vec![0u8; q8_fmt.bytes_per_block() as usize];
    unsafe_block[0..2].copy_from_slice(&f32_to_f16_bits(32768.0).to_le_bytes());
    assert!(
        q8_fmt.verify_decoded_weight_fits_f16(&unsafe_block).is_err(),
        "AS-71 synthetic Q8_0 scale=32768.0 must fail DecodedWeightFitsF16"
    );

    // 3. Multi-warp CTA tile (64x64x32, 4 warps / 128 threads) + CtaGridStrideDomain on X.
    let kernel = artifact
        .step_graph()
        .nodes()
        .iter()
        .find_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .expect("expected scheduled kernel");
    let tp = kernel
        .tile_pipeline()
        .expect("RDNA3 F16-only Q8_0 must select WMMA tile_pipeline");
    assert_eq!((tp.tile_m, tp.tile_n, tp.tile_k), (64, 64, 32));
    assert!(
        kernel.block()[0] >= 128 && kernel.block()[0] % 32 == 0,
        "RDNA3 Q8_0 WMMA must launch multi-warp CTA (>= 128 threads), got {:?}",
        kernel.block()
    );
    match tp.warp_split {
        WarpRoleSplit::Uniform { warps_m, warps_n } => {
            assert_eq!(warps_m * warps_n, kernel.block()[0] / 32);
            assert!(warps_m >= 2 && warps_n >= 2);
        }
        other => panic!("expected Uniform multi-warp split, got {other:?}"),
    }
    assert!(
        kernel
            .coordinate_map()
            .grid_stride_domains
            .iter()
            .any(|d| d.dim == GpuAxisDim::X && d.physical_cap == 65_535),
        "RDNA3 WMMA open prefill must carry CtaGridStrideDomain on X"
    );

    // 4. Lower to SPIR-V and verify SPV_KHR_cooperative_matrix extension + ops are emitted.
    let mut ctx = LoweringContext::default().with_program(&prog);
    for (ti, decl) in prog.tensors.iter().enumerate() {
        ctx.abi.tensor_ordinals.insert(decl.id, ti);
    }
    ctx.abi.extent_params.insert((prog.tensors[0].id, 0), 0);
    ctx.abi.n_extent = Some(2048);
    ctx.abi.k_extent = Some(2048);
    let spv_target = SpirvTarget::vulkan_1_3_coop_mat();
    let spv = SpirvEmitter::new(spv_target, "rdna3_q8_wmma", ctx.direct_launch_abi());
    lower_scheduled_kernel(&spv, kernel, &ctx).expect("lower RDNA3 Q8_0 WMMA to SPIR-V");
    let module = spv.finish();
    // SPV_KHR_cooperative_matrix extension string encoded in OpExtension words.
    let spv_bytes: Vec<u8> = module
        .words
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    assert!(
        spv_bytes
            .windows("SPV_KHR_cooperative_matrix".len())
            .any(|w| w == b"SPV_KHR_cooperative_matrix"),
        "emitted SPIR-V must declare SPV_KHR_cooperative_matrix extension"
    );
    // OpCooperativeMatrixMulAddKHR opcode = 4459.
    assert!(
        module.words.iter().any(|&w| (w & 0xFFFF) == 4459),
        "emitted SPIR-V must contain OpCooperativeMatrixMulAddKHR (4459)"
    );
}

/// m2agx7 #1 + mfkkxu: Under `AdmitContract::Exact`, `exp(x)` must preserve
/// distinct, reference-accurate outputs for `0x42480002` (`0x638c8865`) vs
/// `0x42480003` (`0x638c8888`) instead of collapsing both via `x * LOG2_E`.
#[test]
fn exact_contract_exp_f32_distinguishes_0x42480002_and_0x42480003() {
    use seismic_codegen::ptx::{PtxEmitter, PtxTarget};
    use seismic_loop_ir::PrecisionContract;
    use seismic_operand::{BackendTarget, TargetCapabilities};
    use seismic_schedule::{StepNode};

    let input = contraction::lift(
        "exact fn exact_exp_vec(x: &[2] f32, y: &mut [2] f32) { par for i in 0..2 { y[i] = exp(x[i]); } }",
        "exact_exp_vec", Default::default(), PrecisionContract::Exact,
    );

    let target = test_device_spec(
        "exact-exp-test",
        256,
        16,
        48 * 1024,
        255,
        8,
        [32, 32],
        vec![],
        false,
        true,
        None,
        DialectVersionFloor::CudaPtx {
            sm_arch: 120,
            ptx_major: 8,
            ptx_minor: 7,
        },
        OnChipHierarchySpec::default(),
    );
    let caps = TargetCapabilities::from_backend(
        BackendTarget::Cuda {
            sm_arch: 120,
            has_nvfp4_mma: false,
            has_dp4a: true,
            has_bf16: true,
        },
        1,
    );
    let (artifact, lowered, _, _) = seismic_runtime::execution::compile::inspect_program(
        &input, &target, &seismic_schedule::ScheduleProgramOptions::for_device(&target).with_precision(input.precision.clone()).with_row_range(1..u64::from(caps.batch_m) + 1),
    ).expect("schedule exact_exp_vec");
    let prog = lowered.program;
    let kernel = artifact
        .step_graph()
        .nodes()
        .iter()
        .find_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .expect("kernel");

    let mut ctx = LoweringContext::default().with_program(&prog);
    ctx.policy.precision = PrecisionContract::Exact;
    for (ti, decl) in prog.tensors.iter().enumerate() {
        ctx.abi.tensor_ordinals.insert(decl.id, ti);
    }

    // 1. PTX Exact lowering emits Cody-Waite exp (not x * LOG2_E -> ex2.approx).
    let ptx_em = PtxEmitter::new(PtxTarget::SM120, "exact_exp_ptx", ctx.direct_launch_abi());
    lower_scheduled_kernel(&ptx_em, kernel, &ctx).expect("lower exact exp PTX");
    let ptx = ptx_em.finish();
    assert!(
        !ptx.contains("ex2.approx"),
        "Exact exp must NOT lower through ex2.approx:\n{ptx}"
    );
    assert!(
        ptx.contains("0f3F317200") && ptx.contains("0f35BFBE8E"),
        "Exact exp PTX must emit Cody-Waite split ln(2) constants:\n{ptx}"
    );

    // 2. CPU Exact lowering executes 0x42480002 and 0x42480003 to distinct, reference-accurate bits.
    let cpu = CpuSimdEmitter::new(CpuIsa::X86Avx512Vnni, "exact_exp_cpu");
    lower_scheduled_kernel(&cpu, kernel, &ctx).expect("lower exact exp CPU");
    let mut mem = CpuExecMemory::new();
    let mut x_bytes = Vec::with_capacity(8);
    x_bytes.extend_from_slice(&0x4248_0002u32.to_le_bytes());
    x_bytes.extend_from_slice(&0x4248_0003u32.to_le_bytes());
    mem.set_bytes(0, x_bytes);
    mem.set_bytes(1, vec![0u8; 8]);
    for cta_x in 0..2u32 {
        let mut params = CpuExecParams::default();
        params.ctaid = [cta_x, 0, 0];
        cpu.execute_active(&mut mem, &params, kernel.block()[0] as usize)
            .expect("exec exact exp CPU");
    }
    let out = mem.bytes(1).unwrap();
    let y0 = u32::from_le_bytes(out[0..4].try_into().unwrap());
    let y1 = u32::from_le_bytes(out[4..8].try_into().unwrap());
    assert_ne!(y0, y1, "Exact exp must distinguish 0x42480002 and 0x42480003");
    assert_eq!(y0, 0x638c_8865, "exp(0x42480002) mismatch: got {y0:#010x}");
    assert!(
        (y1 as i64 - 0x638c_8888i64).abs() <= 1,
        "exp(0x42480003) mismatch: got {y1:#010x}"
    );
}

#[test]
fn rows16_large_group_vectorized_parity_and_isa() {
    let cases: &[(&str, OperandView, DType, usize, usize, usize)] = &[
        (
            "q2g64@rows16",
            OperandView::SwarPacked {
                bits: 2,
                magic_bias: 0x6400_6400,
                target: PackedFloat::F16x2,
                needs_prmt: false,
            },
            DType::F16,
            2,
            5,
            256,
        ),
        (
            "q1g128@rows16",
            OperandView::SwarPacked {
                bits: 1,
                magic_bias: 0x6400_6400,
                target: PackedFloat::F16x2,
                needs_prmt: false,
            },
            DType::BF16,
            2,
            5,
            256,
        ),
        (
            "q2g256@rows16",
            OperandView::SwarPacked {
                bits: 2,
                magic_bias: 0x6400_6400,
                target: PackedFloat::F16x2,
                needs_prmt: false,
            },
            DType::F32,
            2,
            5,
            512,
        ),
        (
            "fp8g128@rows16",
            OperandView::SwarPacked {
                bits: 8,
                magic_bias: 0x6400_6400,
                target: PackedFloat::F16x2,
                needs_prmt: false,
            },
            DType::F16,
            2,
            5,
            256,
        ),
    ];

    for (idx, &(fmt_name, view, x_dtype, m, n, k)) in cases.iter().enumerate() {
        let fmt = OperandFormat::from_registry_name(fmt_name).unwrap();
        let w_bytes = make_valid_stored_bytes(&fmt, n, k, 9000 + idx as u64);
        let x_vals = make_activations(m, k, 9500 + idx as u64);

        // 1. Numerical parity against `OperandFormat::decode_stored_from_planes`.
        let (kernel, ctx) = run_quantized_contraction_case(
            fmt_name,
            view,
            x_dtype,
            m,
            n,
            k,
            &w_bytes,
            &x_vals,
            "large_group_vec",
        );

        // 2. Codegen check: full-subblock K must take the vectorized 32-bit/SWAR
        // path (`can_vec_packed_rows`), emitting ZERO scalar byte loads (`ld.global.u8`).
        let ptx_em = seismic_codegen::ptx::PtxEmitter::new(
            seismic_codegen::ptx::PtxTarget::SM120,
            "large_group_vec_ptx",
            ctx.direct_launch_abi(),
        );
        lower_scheduled_kernel(&ptx_em, &kernel, &ctx)
            .unwrap_or_else(|e| panic!("PTX lowering failed for {fmt_name}: {e}"));
        let ptx = ptx_em.finish();
        assert!(
            !ptx.lines()
                .any(|l| l.contains("ld.global.") && l.contains(".u8 ")),
            "{fmt_name} fell back to scalar byte loads instead of vectorized Rows16 SWAR:\n{ptx}"
        );
        assert!(
            ptx.lines().any(|l| l.contains("ld.global.")
                && (l.contains(".u32 ") || l.contains(".v2.u32 ") || l.contains(".v4.u32 "))),
            "{fmt_name} expected vectorized 32/64/128-bit weight loads in PTX:\n{ptx}"
        );
    }
}

/// Regression test for Astra `mbcn4f`:
/// Zen 4 AVX-512 VNNI (`vpdpbusd`) `Q8_0` sign-bias subtraction MUST happen in
/// exact `S32` integer arithmetic BEFORE converting to `f32`, scaling, and adding
/// to `acc_f32`.
///
/// Exact witness:
/// - Sub-block 0 (`k = 0..32`): `x = [127, 1, 0, ...]`, `w = [0, 1, 0, ...]`,
///   `scale_w = 1.0` -> incoming `acc_f32 = 1.0` exact.
/// - Sub-block 1 (`k = 32..64`): `x = [127; 32]` (`scale_x = 1.0, qx = 127`),
///   all weight codes `0`, `scale_w = 64.0`.
///   Under buggy f32 bias subtraction, `33,292,288.0 + 1.0` rounds to
///   `33,292,288.0` and subtracting `33,292,288.0` yields `0.0` instead of `1.0`.
///   With exact `S32` subtraction, `dot_s32 = 0` and `acc_f32 == 1.0` bit-for-bit.
#[test]
fn mbcn4f_vnni_s32_sign_bias_preserves_small_acc_exact() {
    use seismic_schedule::{MultiRowWarpMapping, WarpRowLayout};

    let fmt = OperandFormat::from_registry_name("q8g32s@rows8").unwrap();
    let RepresentationKind::PackedRows(rl) = fmt.kind() else {
        panic!("expected PackedRows for q8g32s@rows8");
    };
    let m = 1usize;
    let n = 8usize;
    let k = 64usize; // 2 groups of 32 elements
    let total_bytes = rl.bytes(&[n as u64, k as u64]).unwrap() as usize;
    let mut w_bytes = vec![0u8; total_bytes];

    // Populate plane bytes via `PackedRowsLayout` plane offsets:
    // - Scales plane: group 0 -> f16(1.0), group 1 -> f16(64.0) for all 8 rows.
    // - Codes plane:  group 0 -> code[1] = 1 (all others 0), group 1 -> all 0.
    let f16_1 = f32_to_f16_bits(1.0).to_le_bytes();
    let f16_64 = f32_to_f16_bits(64.0).to_le_bytes();
    let mut plane_off = 0usize;
    for plane in &rl.planes {
        let span_stride = (plane.bytes_per_group as usize) * 8;
        match &plane.content {
            seismic_lang::registry::RowPlaneContent::Groups { .. } => {
                // Scale plane: 2 bytes per row per group (8 rows interleaved by row index).
                for row in 0..8 {
                    // Group 0: scale = 1.0
                    let off0 = plane_off + row * 2;
                    w_bytes[off0] = f16_1[0];
                    w_bytes[off0 + 1] = f16_1[1];
                    // Group 1: scale = 64.0
                    let off1 = plane_off + span_stride + row * 2;
                    w_bytes[off1] = f16_64[0];
                    w_bytes[off1 + 1] = f16_64[1];
                }
            }
            seismic_lang::registry::RowPlaneContent::Codes { .. } => {
                // Code plane: 32 bytes per row per group, laid out as 8 u32 words
                // where word `c_idx` (4 bytes) is interleaved across 8 rows (32B stride).
                // Element 1 is byte 1 of word 0 (`c_idx = 0`), at `row * 4 + 1`.
                for row in 0..8 {
                    let off0 = plane_off + row * 4 + 1;
                    w_bytes[off0] = 1u8;
                }
                // Group 1 remains all 0 bytes (all signed weight codes == 0).
            }
            other => unreachable!("unexpected plane content for q8g32s@rows8: {other:?}"),
        }
        plane_off += span_stride * 2; // 2 K-groups
    }

    // Verify the packed witness decodes to the exact expected weights.
    let mut w_ref = vec![0.0f32; n * k];
    fmt.decode_stored_from_planes(&[n as u64, k as u64], &w_bytes, &mut w_ref).unwrap();
    for r in 0..n {
        for j in 0..k {
            let expected = if j == 1 { 1.0f32 } else { 0.0f32 };
            assert_eq!(
                w_ref[r * k + j],
                expected,
                "witness weight mismatch at ({r}, {j})"
            );
        }
    }

    // Build witness activations:
    // Group 0: x[0] = 127.0, x[1] = 1.0, rest 0.0 -> amax = 127.0, scale_x = 1.0, qx = [127, 1, 0..]
    // Group 1: x[32..64] = 127.0 -> amax = 127.0, scale_x = 1.0, qx = [127; 32]
    let mut x_f32 = vec![0.0f32; k];
    x_f32[0] = 127.0;
    x_f32[1] = 1.0;
    for v in &mut x_f32[32..64] {
        *v = 127.0;
    }
    let (x_bytes, _) = encode_activations(&x_f32, DType::F32);

    let x_fmt = OperandFormat::dense(registry::representation("f32").unwrap(), DType::F32);
    let w_recipe = ExecutableOperandRecipe::try_new(
        fmt.clone(),
        OperandView::ScalarDecoded(DType::F32),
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
    .unwrap();
    let x_recipe = ExecutableOperandRecipe::try_new(
        x_fmt,
        OperandView::DirectNative(MatrixElem::F32),
        None,
        DecodePlacement::InRegister,
        None,
        None,
        vec![],
        false,
    )
    .unwrap();

    let isa = CpuIsa::X86Avx512Vnni;
    let sg = isa.native_simd_lanes();
    let graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![StmtId(0)],
                recipes: vec![(TensorId(0), x_recipe), (TensorId(1), w_recipe)],
                tile_m: 1,
                tile_n: sg,
                tile_k: 64,
                stages: 1,
                use_cp_async: false,
                streaming_loads: true,
                smem_swizzle: None,
            },
            work_domains: vec![WorkDomainId(0)],
            mapping: ExecutionMapping::CpuSimd {
                worker_axis: 0,
                simd_axis: 1,
                simd_lanes: sg,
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
        source_hash: 0x4B43_4E34_u64,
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
    let target = test_device_spec(
        isa.target_str(),
        sg,
        1,
        64 * 1024,
        128,
        1,
        [1, 1],
        vec![],
        false,
        false,
        None,
        DialectVersionFloor::CpuIsa {
            simd_lanes: sg,
            arch: match isa {
                CpuIsa::X86Avx512Vnni => CpuArchKind::X86_64,
                _ => CpuArchKind::Aarch64,
            },
        },
        OnChipHierarchySpec::default(),
    );
    let mut pb = PlanBuilder::new(&prog, target);
    pb.push_kernel_with_multi_row_warp_mapping(
        graph,
        DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
        [sg, 1, 1],
        ResourceBudget {
            smem_bytes: 0,
            regs_per_thread: 32,
            min_ctas_per_sm: 1,
            required_subgroup_size: None,
        },
        Some(MultiRowWarpMapping {
            logical_n: SymExpr::Const(n as i64),
            tile_n: sg,
            rows_per_warp: sg,
            subgroup_size: sg,
            code_word_schedule: seismic_schedule::CodeWordSchedule::FullSubblockPreload,
            access_mode: seismic_schedule::AccessMode::Streaming,
            row_layout: WarpRowLayout::LanePerRow,
            tile_m: 1,
            logical_m: SymExpr::Const(m as i64),
            segments: Vec::new(),
        }),
    )
    .unwrap();
    let artifact = pb
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .unwrap();
    let kernel = match artifact.step_graph().nodes().first().unwrap() {
        StepNode::Kernel(k) => k,
        _ => panic!("expected kernel"),
    };

    let mut ctx = LoweringContext::default();
    ctx.policy.precision = PrecisionContract::default_fidelity_margin();
    ctx.policy.precision = seismic_lang::precision::PrecisionContract::default_fidelity_margin();
    ctx.policy = ctx.policy.with_quant_accum_admission(
        seismic_codegen::lower::QuantAccumulationAdmission::QuantizedActI8,
    );
    ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
    ctx.abi.tensor_ordinals.insert(TensorId(1), 1);
    ctx.abi.tensor_ordinals.insert(TensorId(2), 2);
    ctx.abi.tensor_dtypes.insert(TensorId(0), DType::F32);
    ctx.abi.tensor_dtypes.insert(TensorId(2), DType::F32);
    ctx.abi
        .tensor_extents
        .insert(TensorId(0), vec![SymExpr::Const(m as i64), SymExpr::Const(k as i64)]);
    ctx.abi
        .tensor_extents
        .insert(TensorId(1), vec![SymExpr::Const(n as i64), SymExpr::Const(k as i64)]);
    ctx.abi
        .tensor_extents
        .insert(TensorId(2), vec![SymExpr::Const(m as i64), SymExpr::Const(n as i64)]);
    ctx.abi.m_extent = Some(m as u32);
    ctx.abi.n_extent = Some(n as u32);
    ctx.abi.k_extent = Some(k as u32);

    let cpu = CpuSimdEmitter::new(isa, "mbcn4f_vnni_witness");
    lower_scheduled_kernel(&cpu, kernel, &ctx).expect("lower VNNI Q8_0 kernel");
    let c_src = cpu.finish_c_source();
    assert!(
        !c_src.contains("-128.0f"),
        "mbcn4f: Zen 4 VNNI Q8_0 must subtract 128*sum(qx) in S32, not f32 (-128.0f):\n{c_src}"
    );

    let mut mem = CpuExecMemory::new();
    mem.set_bytes(0, x_bytes);
    mem.set_bytes(1, w_bytes);
    mem.set_bytes(2, vec![0u8; m * n * 4]);
    let mut params = CpuExecParams::default();
    params.ctaid = [0, 0, 0];
    cpu.execute_active(&mut mem, &params, sg as usize)
        .expect("exec VNNI Q8_0 kernel");
    let out_bytes = mem.bytes(2).unwrap();
    for r in 0..n {
        let got = f32::from_le_bytes(out_bytes[r * 4..(r + 1) * 4].try_into().unwrap());
        assert_eq!(
            got, 1.0f32,
            "mbcn4f: row {r} suffered catastrophic cancellation (expected exact 1.0, got {got})"
        );
    }
}

#[test]
fn dd123_pass3_e2e_int8_mma_prefill_across_cuda_metal_nax_and_vulkan() {
    use seismic_codegen::lower::{
        lower_scheduled_kernel, LoweringContext, QuantAccumulationAdmission,
    };
    use seismic_codegen::msl::{MslEmitter, MslVersion};
    use seismic_codegen::ptx::{PtxArch, PtxEmitter};
    use seismic_codegen::spirv::{SpirvEmitter, SpirvTarget, SPIRV_MAGIC};
    use seismic_lang::precision::PrecisionContract;
    use seismic_lang::registry::{dense, representation};
    use seismic_operand::{BackendTarget, TargetCapabilities};
    use seismic_schedule::{
        verify_artifact, InlineDequantStage, OperandConversion,
        ScheduleProgramOptions, StepNode,
    };


    let cuda_s8 = test_atom(16, 8, 32, MatrixElem::S8, MatrixElem::S8, MatrixElem::S32, MatrixLayoutTransparency::ExplicitLaneMap);
    let cuda_bf16 = test_atom(16, 8, 16, MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32, MatrixLayoutTransparency::ExplicitLaneMap);
    let cuda_f16 = test_atom(16, 8, 16, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32, MatrixLayoutTransparency::ExplicitLaneMap);
    let cuda_target = test_device_spec(
        "sm120-rtx5090",
        1024,
        32,
        99 * 1024,
        255,
        8,
        [32, 32],
        vec![cuda_s8.clone(), cuda_bf16, cuda_f16],
        true,
        true,
        None,
        DialectVersionFloor::CudaPtx {
            sm_arch: 120,
            ptx_major: 8,
            ptx_minor: 7,
        },
        OnChipHierarchySpec::default(),
    );
    let cuda_caps = TargetCapabilities::from_backend(
        BackendTarget::Cuda {
            sm_arch: 120,
            has_nvfp4_mma: false,
            has_dp4a: true,
            has_bf16: true,
        },
        256,
    );

    let nax_s8 = test_atom(32, 32, 32, MatrixElem::S8, MatrixElem::S8, MatrixElem::S32, MatrixLayoutTransparency::OpaqueCooperative);
    let nax_bf16 = test_atom(32, 32, 32, MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32, MatrixLayoutTransparency::OpaqueCooperative);
    let metal_target = test_device_spec(
        "apple-m5-pro-nax",
        1024,
        32,
        32 * 1024,
        128,
        8,
        [32, 32],
        vec![nax_s8.clone(), nax_bf16],
        false,
        true,
        None,
        DialectVersionFloor::MetalMsl {
            gpu_family: 10,
            msl_major: 4,
            msl_minor: 0,
        },
        OnChipHierarchySpec::default(),
    );
    let metal_caps = TargetCapabilities::from_backend(
        BackendTarget::Metal {
            gpu_family: 10,
            has_simdgroup_matrix: true,
            has_bf16: true,
            has_nax_int8: true,
        },
        256,
    );

    let vk_s8_16 = test_atom(16, 16, 16, MatrixElem::S8, MatrixElem::S8, MatrixElem::S32, MatrixLayoutTransparency::OpaqueCooperative);
    let vk_s8_32 = test_atom(16, 16, 32, MatrixElem::S8, MatrixElem::S8, MatrixElem::S32, MatrixLayoutTransparency::OpaqueCooperative);
    let vk_f16 = test_atom(16, 16, 16, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32, MatrixLayoutTransparency::OpaqueCooperative);
    let vk_target = test_device_spec(
        "rdna3-vulkan",
        1024,
        32,
        64 * 1024,
        128,
        8,
        [32, 32],
        vec![vk_s8_16.clone(), vk_s8_32.clone(), vk_f16.clone()],
        false,
        true,
        None,
        DialectVersionFloor::VulkanSpirv {
            api_major: 1,
            api_minor: 3,
            spirv_major: 1,
            spirv_minor: 6,
        },
        OnChipHierarchySpec::default(),
    );
    let vk_caps = TargetCapabilities::from_backend(
        BackendTarget::Vulkan {
            subgroup_size: 32,
            has_coop_mat: true,
            has_int8_coop_mat: true,
            has_int_dot: true,
            has_bf16: false,
        },
        256,
    );

    let i8_opts = ScheduleProgramOptions::for_tests().with_admit_quantized_act_i8(true);
    let exact_opts = ScheduleProgramOptions::for_tests()
        .with_admit_quantized_act_i8(true)
        .with_precision(PrecisionContract::Exact);
    let wide_opts = ScheduleProgramOptions::for_tests().with_admit_quantized_act_i8(false);

    let spirv_val_available = std::process::Command::new("spirv-val")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());

    for (fmt_name, expected_group, expected_mult, expected_min_bias) in [
        ("q8g32s@rows16", 32u32, 1u8, false),
        ("q4k", 32u32, 1u8, true),
        ("nvfp4g16a4", 16u32, 2u8, false),
    ] {
        let input = contraction::linear(
            ["256", "256", "256"], dense(DType::F16), representation(fmt_name).unwrap(),
            dense(DType::F32), PrecisionContract::default_fidelity_margin(),
        );

        let build_ctx = |prog: &LoopProgram, quant_i8: bool| {
            let mut ctx = LoweringContext::default().with_program(&prog);
            for (ord, decl) in prog.tensors.iter().enumerate() {
                ctx.abi.tensor_ordinals.entry(decl.id).or_insert(ord);
            }
            ctx.abi.m_extent = Some(256);
            ctx.abi.n_extent = Some(256);
            ctx.abi.k_extent = Some(256);
            if quant_i8 {
                ctx.policy = ctx
                    .policy
                    .with_quant_accum_admission(QuantAccumulationAdmission::QuantizedActI8);
            }
            ctx
        };

        // --- 1. CUDA PTX (16×8×32 S8 -> S32, register-resident Fragment2x2 fold) ---
        let (cuda_art, lowered, _, _) = seismic_runtime::execution::compile::inspect_program(
            &input, &cuda_target, &i8_opts.clone().with_row_range(1..u64::from(cuda_caps.batch_m) + 1),
        )
                .expect("schedule CUDA INT8");
        let prog = lowered.program;
        verify_artifact(&cuda_art).expect("verify CUDA INT8");
        let StepNode::Kernel(cuda_k) = &cuda_art.step_graph().nodes()[0] else {
            panic!("expected CUDA kernel");
        };
        let cuda_tp = cuda_k
            .tile_pipeline()
            .expect("CUDA INT8 TilePipelineSpec");
        assert_eq!(cuda_tp.mma, cuda_s8, "CUDA {fmt_name} must select 16x8x32 S8 MMA");
        assert_eq!(
            cuda_tp.b_operand_stage().conversion,
            OperandConversion::QuantizedInt8GroupFold
        );
        assert!(
            matches!(
                cuda_tp.b_dequant,
                InlineDequantStage::QuantizedInt8GroupFold {
                    group_elems,
                    code_multiplier,
                    has_min_bias,
                    s32_fold_in_registers: true,
                    ..
                } if group_elems == expected_group
                    && code_multiplier == expected_mult
                    && has_min_bias == expected_min_bias
            ),
            "CUDA {fmt_name} unexpected b_dequant: {:?}",
            cuda_tp.b_dequant
        );
        assert_eq!(
            smem_slot_bytes(&cuda_tp.smem_layout, "s32_stage"), 0,
            "CUDA {fmt_name} must fold S32->F32 in registers with 0 s32_stage_bytes"
        );
        let cuda_ctx = build_ctx(&prog, true);
        let ptx_emitter = PtxEmitter::new(
            PtxArch::Sm120,
            &format!("dd123_cuda_{}", fmt_name.replace('@', "_")),
            cuda_ctx.direct_launch_abi(),
        );
        lower_scheduled_kernel(&ptx_emitter, cuda_k, &cuda_ctx)
            .expect("lower CUDA INT8 MMA");
        let ptx = ptx_emitter.finish();
        assert!(
            ptx.contains("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32"),
            "CUDA {fmt_name} must emit native m16n8k32 S8 MMA:\n{ptx}"
        );
        assert!(
            ptx.contains("cvt.rn.f32.s32") && ptx.contains("fma.rn.f32"),
            "CUDA {fmt_name} must fold S32->F32 in registers via mma_fold_s32_to_f32:\n{ptx}"
        );

        // --- 2. Metal 4.0 NAX (32×32×32 S8 -> S32) ---
        let (metal_art, lowered, _, _) = seismic_runtime::execution::compile::inspect_program(
            &input, &metal_target, &i8_opts.clone().with_row_range(1..u64::from(metal_caps.batch_m) + 1),
        )
                .expect("schedule Metal NAX INT8");
        let prog = lowered.program;
        verify_artifact(&metal_art).expect("verify Metal NAX INT8");
        let StepNode::Kernel(metal_k) = &metal_art.step_graph().nodes()[0] else {
            panic!("expected Metal kernel");
        };
        let metal_tp = metal_k
            .tile_pipeline()
            .expect("Metal NAX INT8 TilePipelineSpec");
        assert_eq!(metal_tp.mma, nax_s8, "Metal NAX {fmt_name} must select 32x32x32 S8 MMA");
        assert!(metal_tp.uses_quantized_int8_group_fold());
        assert!(
            matches!(
                metal_tp.b_dequant,
                InlineDequantStage::QuantizedInt8GroupFold {
                    group_elems,
                    code_multiplier,
                    has_min_bias,
                    s32_fold_in_registers: true,
                    ..
                } if group_elems == expected_group
                    && code_multiplier == expected_mult
                    && has_min_bias == expected_min_bias
            ),
            "Metal NAX {fmt_name} must enable in-register S32 fold: {:?}",
            metal_tp.b_dequant
        );
        assert_eq!(
            smem_slot_bytes(&metal_tp.smem_layout, "s32_stage"), 0,
            "Metal NAX {fmt_name} must fold S32->F32 in registers with 0 s32_stage_bytes"
        );
        let metal_ctx = build_ctx(&prog, true);
        let msl_emitter = MslEmitter::new(
            MslVersion::Metal4_0,
            &format!("dd123_msl_{}", fmt_name.replace('@', "_")),
            metal_ctx.direct_launch_abi(),
        );
        lower_scheduled_kernel(&msl_emitter, metal_k, &metal_ctx)
            .expect("lower Metal NAX INT8 MMA");
        let msl = msl_emitter.finish();
        assert!(
            msl.contains("matmul2d") && msl.contains("int8_t") && msl.contains("int32_t"),
            "Metal NAX {fmt_name} must emit matmul2d int8_t -> int32_t:\n{msl}"
        );
        assert!(
            msl.contains("get_multidimensional_index") && msl.contains("fma("),
            "Metal NAX {fmt_name} must fold S32->F32 in cooperative_tensor registers:\n{msl}"
        );
        assert!(
            !msl.contains("simdgroup_barrier"),
            "Metal NAX {fmt_name} must emit 0 s32_stage simdgroup barriers:\n{msl}"
        );

        // --- 3. Vulkan SPIR-V (16×16×16 / 16×16×32 S8 -> S32) ---
        // With F16 WMMA also advertised, opaque-layout Vulkan (`s32_fold_in_registers = false`)
        // selects F16 WMMA purely from I/O physics; test S8 SPIR-V emission on an S8-only target.
        let (vk_mixed_art, _, _, _) = seismic_runtime::execution::compile::inspect_program(
            &input, &vk_target, &i8_opts.clone().with_row_range(1..u64::from(vk_caps.batch_m) + 1),
        )
                .expect("schedule Vulkan mixed F16+S8");
        verify_artifact(&vk_mixed_art).expect("verify Vulkan mixed F16+S8");
        if let StepNode::Kernel(vk_mk) = &vk_mixed_art.step_graph().nodes()[0] {
            if let Some(vk_mtp) = vk_mk.tile_pipeline() {
                assert_eq!(
                    vk_mtp.mma, vk_f16,
                    "opaque-layout Vulkan {fmt_name} with F16 WMMA must prefer register-accumulated F16 over SMEM-staged S8 fold"
                );
            }
        }
        let vk_s8_only_target = test_device_spec(
            "rdna3-vulkan",
            1024,
            32,
            64 * 1024,
            128,
            8,
            [32, 32],
            vec![vk_s8_16.clone(), vk_s8_32.clone()],
            false,
            true,
            None,
            DialectVersionFloor::VulkanSpirv {
                api_major: 1,
                api_minor: 3,
                spirv_major: 1,
                spirv_minor: 6,
            },
            OnChipHierarchySpec::default(),
        );
        let (vk_art, lowered, _, _) = seismic_runtime::execution::compile::inspect_program(
            &input, &vk_s8_only_target, &i8_opts.clone().with_row_range(1..u64::from(vk_caps.batch_m) + 1),
        )
                .expect("schedule Vulkan INT8");
        let prog = lowered.program;
        verify_artifact(&vk_art).expect("verify Vulkan INT8");
        let StepNode::Kernel(vk_k) = &vk_art.step_graph().nodes()[0] else {
            panic!("expected Vulkan kernel");
        };
        let vk_tp = vk_k
            .tile_pipeline()
            .unwrap_or_else(|| panic!("Vulkan INT8 TilePipelineSpec missing for {fmt_name}: {:?}", vk_k.graph().nodes));
        assert_eq!(vk_tp.mma.a, MatrixElem::S8);
        assert_eq!(vk_tp.mma.b, MatrixElem::S8);
        assert_eq!(vk_tp.mma.acc, MatrixElem::S32);
        assert!(vk_tp.uses_quantized_int8_group_fold());
        let vk_ctx = build_ctx(&prog, true);
        let spv_emitter = SpirvEmitter::new(
            SpirvTarget::vulkan_1_3_coop_mat(),
            &format!("dd123_vk_{}", fmt_name.replace('@', "_")),
            vk_ctx.direct_launch_abi(),
        );
        lower_scheduled_kernel(&spv_emitter, vk_k, &vk_ctx)
            .expect("lower Vulkan INT8 coopmat");
        let spv = spv_emitter.finish();
        assert_eq!(spv.words[0], SPIRV_MAGIC, "Vulkan {fmt_name} valid SPIR-V magic");
        // OpCooperativeMatrixMulAddKHR opcode is 4459 (`word & 0xFFFF == 4459`).
        assert!(
            spv.words.iter().skip(5).any(|&w| (w & 0xFFFF) == 4459),
            "Vulkan {fmt_name} must emit OpCooperativeMatrixMulAddKHR"
        );
        if spirv_val_available {
            let tmp = std::env::temp_dir().join(format!(
                "dd123_pass3_{}_{}.spv",
                fmt_name.replace('@', "_"),
                std::process::id()
            ));
            let bytes: Vec<u8> = spv.words.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(&tmp, &bytes).expect("write spv");
            let out = std::process::Command::new("spirv-val")
                .arg("--target-env")
                .arg("vulkan1.3")
                .arg(&tmp)
                .output()
                .expect("run spirv-val");
            let _ = std::fs::remove_file(&tmp);
            assert!(
                out.status.success(),
                "spirv-val failed for {fmt_name}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }

        // --- 4. Negative checks: Exact and WideF32 (`admit_quantized_act_i8 = false`) ---
        for (label, opts) in [("wide", &wide_opts), ("exact", &exact_opts)] {
            for (t_label, target, caps) in [
                ("cuda", &cuda_target, cuda_caps.clone()),
                ("metal", &metal_target, metal_caps.clone()),
                ("vulkan", &vk_target, vk_caps.clone()),
            ] {
                let (art, _, _, _) = seismic_runtime::execution::compile::inspect_program(
                    &input, target, &(*opts).clone().with_row_range(1..u64::from(caps.batch_m) + 1),
                )
                    .expect("schedule non-i8");
                verify_artifact(&art).expect("verify non-i8");
                for node in art.step_graph().nodes() {
                    if let StepNode::Kernel(k) = node {
                        if let Some(tp) = k.tile_pipeline() {
                            assert!(
                                !tp.uses_quantized_int8_group_fold() && tp.mma.a != MatrixElem::S8,
                                "{t_label} {fmt_name} under {label} must NEVER select S8 MMA / QuantizedInt8GroupFold, got {:?}",
                                tp.mma
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn dd123_cuda_mma16_m25_tail_and_metal_nax_descriptor_audit() {
    use seismic_codegen::lower::QuantAccumulationAdmission;
    use seismic_codegen::msl::{MslEmitter, MslVersion};
    use seismic_codegen::ptx::{PtxArch, PtxEmitter};
    use seismic_lang::registry::{dense, representation};
    use seismic_lang::types::DType;
    use seismic_operand::{BackendTarget, TargetCapabilities};
    use seismic_schedule::{
        verify_artifact, InlineDequantStage,
        ScheduleProgramOptions, StepNode,
    };


    let cuda_s8 = test_atom(16, 8, 32, MatrixElem::S8, MatrixElem::S8, MatrixElem::S32, MatrixLayoutTransparency::ExplicitLaneMap);
    let cuda_f16 = test_atom(16, 8, 16, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32, MatrixLayoutTransparency::ExplicitLaneMap);
    let cuda_target = test_device_spec(
        "sm120-m25-audit",
        1024,
        16,
        98_304,
        255,
        8,
        [32, 32],
        vec![cuda_s8.clone(), cuda_f16],
        true,
        true,
        None,
        DialectVersionFloor::CudaPtx {
            sm_arch: 120,
            ptx_major: 8,
            ptx_minor: 7,
        },
        test_cuda_sm120_calibrated_hierarchy(),
    );
    let cuda_caps = TargetCapabilities::from_backend(
        BackendTarget::Cuda {
            sm_arch: 120,
            has_nvfp4_mma: true,
            has_dp4a: true,
            has_bf16: true,
        },
        25,
    );
    let i8_opts = ScheduleProgramOptions::for_device(&cuda_target).with_admit_quantized_act_i8(true);

    // 1. CUDA `q4k@mma16` and `q8g32s@mma16` at M=25 (non-multiple of tile_m=32 with zero-padded
    //    tail rows 25..32) across both F32 and BF16 global outputs.
    for fmt_name in ["q4k@mma16", "q8g32s@mma16"] {
        for out_dtype in [DType::F32, DType::BF16] {
            let input = contraction::linear(
                ["25", "256", "256"], dense(DType::BF16), representation(fmt_name).unwrap(),
                dense(DType::F32), PrecisionContract::default_fidelity_margin(),
            );
            let (art, lowered, _, _) = seismic_runtime::execution::compile::inspect_program(
                &input, &cuda_target, &i8_opts.clone().with_row_range(1..u64::from(cuda_caps.batch_m) + 1),
            )
                .unwrap_or_else(|e| panic!("schedule CUDA {fmt_name} out={out_dtype:?}: {e:?}"));
            let prog = lowered.program;
            verify_artifact(&art).expect("verify CUDA m25");
            let StepNode::Kernel(k) = &art.step_graph().nodes()[0] else {
                panic!("expected CUDA kernel");
            };
            let tp = k.tile_pipeline().unwrap_or_else(|| {
                panic!(
                    "CUDA TilePipelineSpec missing for {fmt_name} out={out_dtype:?}, nodes={:?}",
                    k.graph().nodes
                )
            });
            assert_eq!(tp.mma, cuda_s8, "{fmt_name} out={out_dtype:?} must select 16x8x32 S8");
            assert!(
                matches!(
                    tp.b_dequant,
                    InlineDequantStage::QuantizedInt8GroupFold {
                        group_elems: 32,
                        s32_fold_in_registers: true,
                        ..
                    }
                ),
                "{fmt_name} expected in-register S32 fold, got {:?}",
                tp.b_dequant
            );
            let mut ctx = LoweringContext::default().with_program(&prog);
            for (ord, decl) in prog.tensors.iter().enumerate() {
                ctx.abi.tensor_ordinals.entry(decl.id).or_insert(ord);
            }
            if out_dtype != DType::F32 {
                if let Some(y_decl) = prog.tensors.last() {
                    ctx.abi.tensor_dtypes.insert(y_decl.id, out_dtype);
                }
            }
            ctx.abi.m_extent = Some(25);
            ctx.abi.n_extent = Some(256);
            ctx.abi.k_extent = Some(256);
            ctx.policy = ctx
                .policy
                .with_quant_accum_admission(QuantAccumulationAdmission::QuantizedActI8);
            let emitter = PtxEmitter::new(
                PtxArch::Sm120,
                &format!("dd123_m25_{}_{:?}", fmt_name.replace('@', "_"), out_dtype),
                ctx.direct_launch_abi(),
            );
            lower_scheduled_kernel(&emitter, k, &ctx)
                .unwrap_or_else(|e| panic!("lower CUDA {fmt_name} out={out_dtype:?}: {e}"));
            let ptx = emitter.finish();
            assert!(
                ptx.contains("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32"),
                "CUDA {fmt_name} must emit m16n8k32 S8 MMA"
            );
            assert!(
                !ptx.lines().any(|l| {
                    let t = l.trim();
                    t.starts_with("mov.s32 %r") && !t.starts_with("mov.s32 %rs")
                }),
                "CUDA {fmt_name} out={out_dtype:?} must NEVER emit `mov.s32 %r<u32>` (clobbers live U32 regs!)"
            );
            assert!(
                ptx.contains("mov.s32 %rs"),
                "CUDA {fmt_name} out={out_dtype:?} must clear %rs S32 accumulators"
            );
            if out_dtype == DType::BF16 {
                assert!(
                    ptx.contains("cvt.rn.bf16.f32") && ptx.contains("st.global.u16"),
                    "CUDA {fmt_name} BF16 output must convert F32 -> BF16 and store u16"
                );
            }
        }
    }

    // 2. Metal 4.0 NAX (32x32x32) descriptor parity (`Astra mwvp53 #1`) + BF16 global output.
    let nax_s8 = test_atom(32, 32, 32, MatrixElem::S8, MatrixElem::S8, MatrixElem::S32, MatrixLayoutTransparency::OpaqueCooperative);
    let metal_target = test_device_spec(
        "metal-nax-audit",
        1024,
        16,
        32_768,
        128,
        4,
        [32, 32],
        vec![nax_s8],
        false,
        true,
        None,
        DialectVersionFloor::MetalMsl {
            gpu_family: 10,
            msl_major: 4,
            msl_minor: 0,
        },
        OnChipHierarchySpec::default(),
    );
    let metal_caps = TargetCapabilities::from_backend(
        BackendTarget::Metal {
            gpu_family: 10,
            has_simdgroup_matrix: true,
            has_nax_int8: true,
            has_bf16: true,
        },
        64,
    );
    for out_dtype in [DType::F32, DType::BF16] {
        let input = contraction::linear(
            ["25", "256", "256"], dense(DType::F16), representation("q8g32s@rows32").unwrap(),
            dense(DType::F32), PrecisionContract::default_fidelity_margin(),
        );
        let (art, lowered, _, _) = seismic_runtime::execution::compile::inspect_program(
            &input, &metal_target, &i8_opts.clone().with_row_range(1..u64::from(metal_caps.batch_m) + 1),
        )
            .unwrap_or_else(|e| panic!("schedule Metal NAX out={out_dtype:?}: {e:?}"));
        let prog = lowered.program;
        verify_artifact(&art).expect("verify Metal NAX");
        let StepNode::Kernel(k) = &art.step_graph().nodes()[0] else {
            panic!("expected Metal kernel");
        };
        let mut ctx = LoweringContext::default().with_program(&prog);
        for (ord, decl) in prog.tensors.iter().enumerate() {
            ctx.abi.tensor_ordinals.entry(decl.id).or_insert(ord);
        }
        if out_dtype != DType::F32 {
            if let Some(y_decl) = prog.tensors.last() {
                ctx.abi.tensor_dtypes.insert(y_decl.id, out_dtype);
            }
        }
        ctx.abi.m_extent = Some(64);
        ctx.abi.n_extent = Some(256);
        ctx.abi.k_extent = Some(256);
        ctx.policy = ctx
            .policy
            .with_quant_accum_admission(QuantAccumulationAdmission::QuantizedActI8);
        let emitter = MslEmitter::new(
            MslVersion::Metal4_0,
            &format!("dd123_nax_{:?}", out_dtype),
            ctx.direct_launch_abi(),
        );
        lower_scheduled_kernel(&emitter, k, &ctx)
            .unwrap_or_else(|e| panic!("lower Metal NAX out={out_dtype:?}: {e}"));
        let msl = emitter.finish();
        // Every NAX matmul2d_descriptor in the kernel MUST share identical `(32, 32, 32, false, true, false, ...)`
        // geometry (never mismatched `(32, 32, 16, false, false, ...)` between S32 and F32 accumulators!).
        let desc_lines: Vec<&str> = msl
            .lines()
            .filter(|l| l.contains("matmul2d_descriptor("))
            .collect();
        assert!(
            desc_lines.len() >= 2,
            "expected both S32 and F32 NAX descriptors, got {}:\n{msl}",
            desc_lines.len()
        );
        for line in &desc_lines {
            assert!(
                line.contains("matmul2d_descriptor(32, 32, 32, false, true, false"),
                "all paired S32/F32 NAX descriptors must share identical (32, 32, 32, false, true, false) geometry, got: {line}"
            );
        }
    }
}

#[test]
fn wave5a_cuda_int8_group_fold_ptx_register_pressure() {
    use seismic_codegen::lower::QuantAccumulationAdmission;
    use seismic_codegen::ptx::{PtxArch, PtxEmitter};
    use seismic_lang::registry::{dense, representation};
    use seismic_lang::types::DType;
    use seismic_operand::{BackendTarget, TargetCapabilities};
    use seismic_schedule::{
        verify_artifact, ScheduleProgramOptions, StepNode,
    };


    let cuda_s8 = test_atom(16, 8, 32, MatrixElem::S8, MatrixElem::S8, MatrixElem::S32, MatrixLayoutTransparency::ExplicitLaneMap);
    let cuda_f16 = test_atom(16, 8, 16, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32, MatrixLayoutTransparency::ExplicitLaneMap);
    let cuda_target = test_device_spec(
        "sm120-wave5a",
        1024,
        16,
        98_304,
        255,
        8,
        [32, 32],
        vec![cuda_s8, cuda_f16],
        true,
        true,
        None,
        DialectVersionFloor::CudaPtx {
            sm_arch: 120,
            ptx_major: 8,
            ptx_minor: 7,
        },
        test_cuda_sm120_calibrated_hierarchy(),
    );
    let cuda_caps = TargetCapabilities::from_backend(
        BackendTarget::Cuda {
            sm_arch: 120,
            has_nvfp4_mma: true,
            has_dp4a: true,
            has_bf16: true,
        },
        567,
    );
    let i8_opts = ScheduleProgramOptions::for_device(&cuda_target).with_admit_quantized_act_i8(true);

    for fmt_name in ["q4k@mma16", "q8g32s@mma16"] {
        let input = contraction::linear(
            ["567", "4096", "14336"], dense(DType::BF16), representation(fmt_name).unwrap(),
            dense(DType::F32), PrecisionContract::default_fidelity_margin(),
        );
        let (art, lowered, _, _) = seismic_runtime::execution::compile::inspect_program(
            &input, &cuda_target, &i8_opts.clone().with_row_range(1..u64::from(cuda_caps.batch_m) + 1),
        )
            .unwrap_or_else(|e| panic!("schedule {fmt_name}: {e:?}"));
        let prog = lowered.program;
        verify_artifact(&art).expect("verify");
        let StepNode::Kernel(k) = &art.step_graph().nodes()[0] else {
            panic!("expected kernel");
        };
        let _tp = k.tile_pipeline().expect("tile_pipeline");
        let mut ctx = LoweringContext::default().with_program(&prog);
        for (ord, decl) in prog.tensors.iter().enumerate() {
            ctx.abi.tensor_ordinals.entry(decl.id).or_insert(ord);
        }
        ctx.abi.m_extent = Some(567);
        ctx.abi.n_extent = Some(4096);
        ctx.abi.k_extent = Some(14336);
        ctx.policy = ctx
            .policy
            .with_quant_accum_admission(QuantAccumulationAdmission::QuantizedActI8);
        let emitter = PtxEmitter::new(
            PtxArch::Sm120,
            &format!("wave5a_{}", fmt_name.replace('@', "_")),
            ctx.direct_launch_abi(),
        );
        lower_scheduled_kernel(&emitter, k, &ctx).unwrap();
        let ptx = emitter.finish();
        assert!(
            ptx.contains("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32"),
            "{fmt_name} must emit m16n8k32 S8 MMA"
        );
        let parse_reg_count = |prefix: &str| -> usize {
            ptx.lines()
                .find_map(|l| {
                    let t = l.trim();
                    let rest = t.strip_prefix(prefix)?;
                    let start = rest.find('<')? + 1;
                    let end = rest.find('>')?;
                    rest[start..end].parse::<usize>().ok()
                })
                .unwrap_or(0)
        };
        let b32_regs = parse_reg_count(".reg .b32");
        let u64_regs = parse_reg_count(".reg .u64");
        let f32_regs = parse_reg_count(".reg .f32");
        let ld_globals = ptx.matches("ld.global").count();
        let line_count = ptx.lines().count();
        assert!(
            b32_regs <= 1024 && u64_regs <= 300 && f32_regs <= 200 && ld_globals <= 32 && line_count <= 2000,
            "{fmt_name} QuantizedInt8GroupFold PTX register/code explosion (causes ptxas local_bytes spills): \
             lines={line_count}, ld.global={ld_globals}, .b32={b32_regs}, .u64={u64_regs}, .f32={f32_regs}"
        );
    }
}

#[test]
fn wave6a_cuda_int8_group_fold_vectorized_single_pass_and_zero_u8_loads() {
    use seismic_codegen::lower::QuantAccumulationAdmission;
    use seismic_codegen::ptx::{PtxArch, PtxEmitter};
    use seismic_lang::registry::{dense, representation};
    use seismic_lang::types::DType;
    use seismic_operand::{BackendTarget, TargetCapabilities};
    use seismic_schedule::{
        verify_artifact, ScheduleProgramOptions, StepNode,
    };


    let cuda_s8 = test_atom(16, 8, 32, MatrixElem::S8, MatrixElem::S8, MatrixElem::S32, MatrixLayoutTransparency::ExplicitLaneMap);
    let cuda_f16 = test_atom(16, 8, 16, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32, MatrixLayoutTransparency::ExplicitLaneMap);
    let cuda_target = test_device_spec(
        "sm120-wave6a",
        1024,
        16,
        98_304,
        255,
        8,
        [32, 32],
        vec![cuda_s8, cuda_f16],
        true,
        true,
        None,
        DialectVersionFloor::CudaPtx {
            sm_arch: 120,
            ptx_major: 8,
            ptx_minor: 7,
        },
        test_cuda_sm120_calibrated_hierarchy(),
    );
    let cuda_caps = TargetCapabilities::from_backend(
        BackendTarget::Cuda {
            sm_arch: 120,
            has_nvfp4_mma: true,
            has_dp4a: true,
            has_bf16: true,
        },
        287,
    );
    let i8_opts = ScheduleProgramOptions::for_device(&cuda_target).with_admit_quantized_act_i8(true);

    for fmt_name in ["q4k@mma16", "q6k@mma16", "q8g32s@mma16"] {
        let input = contraction::linear(
            ["287", "4096", "14336"], dense(DType::BF16), representation(fmt_name).unwrap(),
            dense(DType::F32), PrecisionContract::default_fidelity_margin(),
        );
        let (art, lowered, _, _) = seismic_runtime::execution::compile::inspect_program(
            &input, &cuda_target, &i8_opts.clone().with_row_range(1..u64::from(cuda_caps.batch_m) + 1),
        )
            .unwrap_or_else(|e| panic!("schedule {fmt_name}: {e:?}"));
        let prog = lowered.program;
        verify_artifact(&art).expect("verify");
        let StepNode::Kernel(k) = &art.step_graph().nodes()[0] else {
            panic!("expected kernel");
        };
        let mut ctx = LoweringContext::default().with_program(&prog);
        for (ord, decl) in prog.tensors.iter().enumerate() {
            ctx.abi.tensor_ordinals.entry(decl.id).or_insert(ord);
            ctx.abi.tensor_origin_aligned_16b.insert(decl.id);
        }
        ctx.abi.m_extent = Some(287);
        ctx.abi.n_extent = Some(4096);
        ctx.abi.k_extent = Some(14336);
        ctx.policy = ctx
            .policy
            .with_quant_accum_admission(QuantAccumulationAdmission::QuantizedActI8);
        let emitter = PtxEmitter::new(
            PtxArch::Sm120,
            &format!("wave6a_{}", fmt_name.replace('@', "_")),
            ctx.direct_launch_abi(),
        );
        lower_scheduled_kernel(&emitter, k, &ctx).unwrap();
        let ptx = emitter.finish();
        let u8_loads = ptx.matches("ld.global.u8").count();
        let u16_loads = ptx.matches("ld.global.u16").count();
        let v2_loads = ptx.matches("v2.u32").count();
        let v4_loads = ptx.matches("v4.u32").count();
        let shfls = ptx.matches("shfl.sync.bfly.b32").count();
        let ld_globals = ptx.matches("ld.global").count();
        let lines = ptx.lines().count();
        let min_ctas = ptx
            .lines()
            .find(|l| l.starts_with(".minnctapersm "))
            .unwrap_or("<none>");
        eprintln!(
            "[wave6a {fmt_name}] lines={lines} ld.global={ld_globals} (u8={u8_loads} u16={u16_loads} v2={v2_loads} v4={v4_loads}) shfl={shfls} {min_ctas}"
        );
        if fmt_name == "q8g32s@mma16" {
            assert_eq!(
                u8_loads, 0,
                "{fmt_name} QuantizedInt8GroupFold must emit ZERO ld.global.u8"
            );
        } else {
            // Only Q4_K / Q6_K sub-block scale-header bytes may use ld.global.u8
            // (never code-element loads).
            assert!(
                u8_loads <= 8,
                "{fmt_name} QuantizedInt8GroupFold emitted too many ld.global.u8 ({u8_loads} > 8)"
            );
        }
        let min_vec_loads = if fmt_name == "q6k@mma16" { 2 } else { 6 };
        assert!(
            v2_loads + v4_loads >= min_vec_loads,
            "{fmt_name} QuantizedInt8GroupFold must emit coalesced vectorized v2/v4.u32 loads (got v2={v2_loads}, v4={v4_loads})"
        );
        assert!(
            shfls >= 4,
            "{fmt_name} QuantizedInt8GroupFold must use sub-warp shfl.sync.bfly.b32 single-pass A reduction (got {shfls})"
        );
    }
}

mod quantized_address {
    use super::*;
    use seismic_codegen::lower::{QuantAccumulationAdmission, lower_scheduled_graph};
    use seismic_codegen::ptx::{PtxArch, PtxEmitter};
    use seismic_lang::program::StagedBindings;
    use seismic_loop_ir::{Stmt, compute::to_loop_ir::lower_computation_to_loop_ir};
    use seismic_operand::{BackendTarget, TargetCapabilities, derive_recipes};
    use seismic_schedule::{MultiRowWarpMapping, WarpRowLayout};

    const ISA: CpuIsa = CpuIsa::X86Avx512Vnni;
    const SIMT: ExecutionMapping = ExecutionMapping::GpuSimt {
        cta_axes: [0, 1, 2], warp_axis: 0, lane_axis: 1,
    };
    const SIMD: ExecutionMapping = ExecutionMapping::CpuSimd {
        worker_axis: 0, simd_axis: 1, simd_lanes: 16,
    };

    fn reduction(block: &mut Block) -> Option<(StmtId, &mut Stmt)> {
        block.stmts.iter_mut().find_map(|(id, stmt)| match stmt {
            Stmt::For { parallel: false, .. } => Some((*id, stmt)),
            Stmt::For { body, .. } => reduction(body),
            _ => None,
        })
    }

    // Lift the physical tensor shapes and logical slice together. Only the leaf
    // schedule is pinned, so each check exercises a specific addressing path.
    fn slice(
        [x, w]: [&str; 2],
        [rows, width]: [u32; 2],
        [n, k]: [u32; 2],
        [tile_n, tile_k]: [u32; 2],
        mapping: ExecutionMapping,
        view: Option<OperandView>,
    ) -> (LoopProgram, ScheduledGraph) {
        let col = if rows == n { "col".into() } else { format!("{} + col", rows - n) };
        let source = format!(r#"
fn linear<A: Float, W: Numeric>(x: &[1, {width}] A, w: &[{rows}, {width}] W, y: &mut [1, {n}] f32) {{
    par for (row, col) in (0..1, 0..{n}) {{
        let acc: f32 = contract for t in 0..{k} {{ (x[row, t], w[{col}, t]) }};
        y[row, col] = acc;
    }}
}}
"#);
        let mut bindings = StagedBindings::default();
        bindings.reprs.insert("A".into(), registry::representation(x).unwrap());
        bindings.reprs.insert("W".into(), registry::representation(w).unwrap());
        let typed = contraction::lift(&source, "linear", bindings, PrecisionContract::default_fidelity_margin());
        let mut program = lower_computation_to_loop_ir(&typed).unwrap();
        let (id, Stmt::For { carries, .. }) = reduction(&mut program.body).unwrap() else { unreachable!() };
        let val = carries[0].0;
        let [a, b, out] = &program.tensors[..] else { panic!("expected x, w, y") };
        let backend = if matches!(mapping, ExecutionMapping::GpuSimt { .. }) || matches!(view, Some(OperandView::NativeUnpack { .. })) {
            BackendTarget::Cuda { sm_arch: 120, has_nvfp4_mma: true, has_dp4a: true, has_bf16: true }
        } else {
            BackendTarget::Cpu { has_sme2: false, has_neon_sdot: false, has_avx512_vnni: true }
        };
        let recipes = |name| derive_recipes(&OperandFormat::from_registry_name(name).unwrap(),
            TargetCapabilities::from_backend(backend, 1)).into_iter().filter(|r| r.mma().is_none());
        let x_recipe = recipes(x).next().expect("activation recipe");
        let w_recipe = recipes(w).find(|r| view.is_none_or(|wanted| r.view() == wanted)).unwrap_or_else(|| panic!("missing {w} {view:?}"));
        let graph = ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: program.work_domains.iter().map(|wd| wd.id).collect(),
                kind: ScheduledNodeKind::Contract {
                    contract_map: None,
                    stmts: vec![id],
                    recipes: vec![(a.id, x_recipe), (b.id, w_recipe)],
                    tile_m: 1, tile_n, tile_k,
                    stages: 1, use_cp_async: false, streaming_loads: false, smem_swizzle: None,
                },
                mapping,
                outputs: vec![ResultEdge { val, residency: ValueResidency::Global(out.id), consumers: vec![] }],
            }],
        };
        (program, graph)
    }

    fn context(program: &LoopProgram, n: u32, lanes: u32) -> LoweringContext {
        let mut ctx = LoweringContext::default().with_program(program);
        for (ord, decl) in program.tensors.iter().enumerate() {
            ctx.abi.tensor_ordinals.insert(decl.id, ord);
        }
        ctx.abi.m_extent = Some(1);
        ctx.abi.n_extent = Some(n);
        ctx.abi.block_dim_x = Some(lanes);
        ctx
    }

    fn ptx(program: &LoopProgram, graph: &ScheduledGraph) -> Result<String, String> {
        let ctx = context(program, 16, 32);
        let b = PtxEmitter::new(PtxArch::Sm120, "quantized_address", ctx.direct_launch_abi());
        lower_scheduled_graph(&b, graph, &ctx)?;
        Ok(b.finish())
    }

    #[test]
    fn quantized_address_rows8_plane_offsets_are_64_bit() {
        let (program, graph) = slice(["f32", "q8g32s@rows8"], [16, 1 << 29], [16, 128], [16, 32], SIMT, None);
        let src = ptx(&program, &graph).unwrap();
        eprintln!("{src}");
        assert!(src.contains("mul.lo.u64") && src.contains("add.u64"), "{src}");
    }

    #[test]
    fn quantized_address_packed_k_requires_zero_origin_and_unit_stride() {
        let (mut program, graph) = slice(["f32", "q8g32s@rows16"], [16, 64], [16, 64], [16, 32], SIMT, None);
        ptx(&program, &graph).unwrap();
        for (origin, stride) in [(1, 1), (0, 2), (1, 2)] {
            let (_, Stmt::For { start, step, .. }) = reduction(&mut program.body).unwrap() else { unreachable!() };
            *start = SymExpr::Const(origin);
            *step = SymExpr::Const(stride);
            let err = ptx(&program, &graph).unwrap_err();
            assert!(err.contains("requires zero-based unit-step K reduction domain"), "{err}");
        }
    }

    fn execute(cpu: &CpuSimdEmitter, x: Vec<u8>, w: Vec<u8>, n: usize, ctas: u32) -> Vec<f32> {
        let mut mem = CpuExecMemory::new();
        mem.set_bytes(0, x);
        mem.set_bytes(1, w);
        mem.set_bytes(2, vec![0; 4 * n]);
        for cx in 0..ctas {
            cpu.execute(&mut mem, &CpuExecParams { ctaid: [cx, 0, 0], ..Default::default() }).unwrap();
        }
        mem.bytes(2).unwrap().chunks_exact(4).map(|v| f32::from_le_bytes(v.try_into().unwrap())).collect()
    }

    #[test]
    fn quantized_address_short_k_uses_physical_weight_stride() {
        // Poison the skipped block in row zero. A logical rather than physical
        // row stride would make it the first block of row one.
        let mut q8 = vec![0; 136];
        q8[34..36].copy_from_slice(&f32_to_f16_bits(1.0).to_le_bytes());
        q8[36..68].fill(2);
        q8[68..70].copy_from_slice(&f32_to_f16_bits(1.0).to_le_bytes());
        q8[70..102].fill(1);
        let mut fp4 = vec![0; 144];
        fp4[36..40].fill(0x38);
        fp4[40..72].fill(0x55);
        fp4[72..76].fill(0x38);
        fp4[76..108].fill(0x22);
        for (formats, dtype, view, k, bytes, expected) in [
            (["f32", "gguf_q8_0"], DType::F32, None, 32, q8, 32.0),
            (["f16", "gguf_nvfp4"], DType::F16, Some(OperandView::NativeUnpack { from: NarrowCode::E2M1, to: PackedFloat::F16x2 }), 64, fp4, 64.0),
        ] {
            let (program, graph) = slice(formats, [2, 2*k], [2, k], [1, k], SIMD, view);
            let mut ctx = context(&program, 2, ISA.native_simd_lanes());
            ctx.abi.tensor_origin_aligned_16b.insert(program.tensors[0].id);
            let cpu = CpuSimdEmitter::new(ISA, "physical_stride");
            lower_scheduled_graph(&cpu, &graph, &ctx).unwrap();
            let fmt = OperandFormat::from_registry_name(formats[1]).unwrap();
            let mut reference = vec![0.0; k as usize];
            fmt.decode_block_reference(&bytes[bytes.len()/2..], &mut reference).unwrap();
            assert_eq!(reference.iter().sum::<f32>(), expected);
            let (x, _) = encode_activations(&vec![1.0; 2*k as usize], dtype);
            assert_eq!(execute(&cpu, x, bytes, 2, 2), [0.0, expected], "{formats:?}");
        }
    }

    #[test]
    fn quantized_address_rows8_nonzero_origin_keeps_inactive_lanes_in_bounds() {
        let (program, graph) = slice(["f32", "q6k@rows8"], [8, 256], [7, 256], [8, 256], SIMD, Some(OperandView::ScalarDecoded(DType::F32)));
        let sg = ISA.native_simd_lanes();
        let mut pb = PlanBuilder::new(&program, test_cpu_device(ISA.target_str(), sg, sg, 128));
        pb.push_kernel_with_multi_row_warp_mapping(
            graph,
            DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
            [sg, 1, 1],
            ResourceBudget { smem_bytes: 0, regs_per_thread: 32, min_ctas_per_sm: 1, required_subgroup_size: None },
            Some(MultiRowWarpMapping {
                subgroup_size: sg, tile_n: sg, rows_per_warp: sg, logical_n: SymExpr::Const(7),
                code_word_schedule: seismic_schedule::CodeWordSchedule::FullSubblockPreload,
                access_mode: seismic_schedule::AccessMode::Streaming,
                row_layout: WarpRowLayout::LanePerRow,
                tile_m: 1, logical_m: SymExpr::Const(1), segments: vec![],
            }),
        ).unwrap();
        let art = pb.finish(PlanOptimality::ExactWithinDomain { treewidth: 1, states: 1 }).unwrap();
        let StepNode::Kernel(kernel) = &art.step_graph().nodes()[0] else { unreachable!() };
        let mut ctx = context(&program, 7, sg);
        ctx.policy = ctx.policy.with_quant_accum_admission(QuantAccumulationAdmission::QuantizedActI8);
        let cpu = CpuSimdEmitter::new(ISA, "nonzero_origin");
        lower_scheduled_kernel(&cpu, kernel, &ctx).unwrap();

        // Exactly one tile. Lane seven would access physical row eight if it
        // applied the origin to an inactive lane without first masking it.
        let fmt = OperandFormat::from_registry_name("q6k@rows8").unwrap();
        let bytes = make_valid_stored_bytes(&fmt, 8, 256, 0x68);
        let mut w = vec![0.0; 8*256];
        fmt.decode_stored_from_planes(&[8, 256], &bytes, &mut w).unwrap();
        // One nonzero activation makes the quantizer scale exactly one.
        // Distinguish every physical row from its unshifted neighbor without
        // coupling this addressing test to floating reduction order.
        let col = (0..256).find(|&k| (1..8).all(|r| w[r * 256 + k] != w[(r - 1) * 256 + k]))
            .expect("fixture must distinguish all adjacent rows");
        let mut x = [0.0f32; 256];
        x[col] = 127.0;
        let (encoded, _) = encode_activations(&x, DType::F32);
        let y = execute(&cpu, encoded, bytes, 7, 1);
        for (row, actual) in y.into_iter().enumerate() {
            let expected = 127.0 * w[(row + 1) * 256 + col];
            assert_eq!(actual, expected, "row {row}, column {col}");
        }
    }
}
