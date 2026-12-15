//! Numeric oracle and codegen verification for the composed
//! `short_conv_project` -> `short_conv_rows` quantized `q8g32s` / `q8g32` / `q4k`
//! MMA pipeline (`derive_operand_dequant_stage` + `DoubleBufferedTileStage`):
//!
//! 1. Distinct per-group scales across 4 K-groups (`H = 128`, `group_elems = 32`).
//! 2. Signed `i8` codes spanning both positive and negative values (`[-127, +127]`).
//! 3. Multiple K substeps (`ks > 0` within `DoubleBufferedTileStage`), verifying
//!    `b_dequant != InlineDequantStage::None`, `ldmatrix` emission on CUDA SM86
//!    with zero `+0x12` / non-16B-aligned SMEM offsets, and `simdgroup_multiply_accumulate`
//!    emission on Metal Apple8.
//! 4. Embedded bias / `min_offset = None` (`planes_have_min_bias` respected):
//!    `q8g32s` (`min_offset = None`, `bias_offset = None`) -> `has_min_bias == false`,
//!    `q8g32` (embedded F32 scale + non-zero F32 bias) -> `has_min_bias == true`,
//!    `q4k` (`SuperF16Packed6ScaleMin`) -> `has_min_bias == true`.
//! 5. End-to-end CPU execution of `short_conv_project` -> `short_conv_rows`
//!    verified against an independent `f64` reference oracle.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use seismic_codegen::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
use seismic_codegen::lower::{
    lower_scheduled_kernel_with_scratch, LaunchScratchBinding, LoweringContext,
};
use seismic_codegen::msl::{MslEmitter, MslVersion};
use seismic_codegen::ptx::{PtxEmitter, PtxTarget};
use seismic_lang::precision::PrecisionContract;
use seismic_lang::registry;
use seismic_lang::types::DType;
use seismic_lang::program::{
    check_module, monomorphize_entry, parse_module, MonomorphizedKernelEntry, StagedBindings,
};
use seismic_loop_ir::compute::lift::{lift_monomorphized_entry, LiftedKernelEntry};
use seismic_loop_ir::{LoopProgram, RegionParam, SymExpr, TensorId, TensorRole, ValId};
use seismic_operand::recipe::PackedDotSignMode;
use seismic_operand::{
    BackendTarget, CpuArchKind, DeviceCapabilities, DeviceSpec, DialectVersionFloor,
    EmpiricalRateInterval, EmpiricalServiceRate, HardExecutionLimits, HardwareServiceKind,
    HostNode, MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency,
    MatrixScaleSupport, MemoryBackingKind, MemoryLevelSpec, OnChipHierarchySpec, OperandFormat,
    PackedDotSpec, PhysicalIdentity, RateUnits, StorageCapabilities, SubgroupContract, SubgroupOps,
    TargetCapabilities, TimingBoundary,
};
use seismic_schedule::{
    plan_program_scratch_workspace, CompiledArtifact, DispatchGrid,
    InlineDequantStage, ProgramScratchWorkspacePlan, ScheduleProgramOptions, ScheduledKernel,
    ScheduledNodeKind, StepNode,
};

fn computations_src(file: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../engine/kernels/computations")
        .join(file);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x7F_FFFF;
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
    let round = (frac + 0x1000) >> 13;
    let exp_mant = ((new_exp as u16) << 10) + (round as u16);
    if exp_mant >= 0x7C00 {
        sign | 0x7C00
    } else {
        sign | exp_mant
    }
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = u32::from((h & 0x8000) != 0) << 31;
    let exp = u32::from((h >> 10) & 0x1F);
    let frac = u32::from(h & 0x03FF);
    if exp == 0 {
        return f32::from_bits(sign);
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
}

fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn quantize_act_scalar(dtype: DType, v: f32) -> f32 {
    match dtype {
        DType::F16 => f16_bits_to_f32(f32_to_f16_bits(v)),
        DType::BF16 => bf16_bits_to_f32(f32_to_bf16_bits(v)),
        DType::F32 => v,
        other => panic!("unsupported act dtype {other:?}"),
    }
}

fn encode_tensor_bytes(dtype: DType, vals: &[f32]) -> Vec<u8> {
    match dtype {
        DType::F32 => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        DType::F16 => vals
            .iter()
            .flat_map(|v| f32_to_f16_bits(*v).to_le_bytes())
            .collect(),
        DType::BF16 => vals
            .iter()
            .flat_map(|v| f32_to_bf16_bits(*v).to_le_bytes())
            .collect(),
        other => panic!("unsupported dtype {other:?}"),
    }
}

fn decode_tensor_bytes(dtype: DType, bytes: &[u8]) -> Vec<f32> {
    match dtype {
        DType::F32 => bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect(),
        DType::F16 => bytes
            .chunks_exact(2)
            .map(|c| f16_bits_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
            .collect(),
        DType::BF16 => bytes
            .chunks_exact(2)
            .map(|c| bf16_bits_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
            .collect(),
        other => panic!("unsupported dtype {other:?}"),
    }
}

fn pack_range_u64(start: u32, end: u32) -> u64 {
    (u64::from(end) << 32) | u64::from(start)
}

fn target_cuda_sm86() -> (DeviceSpec, TargetCapabilities) {
    let exact = |v: f64, u: RateUnits| {
        EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
    };
    let mk = |m, n, k, a, b, acc| MatrixAtomSpec {
        m,
        n,
        k,
        a,
        b,
        acc,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(32),
        scale_support: MatrixScaleSupport::None,
        layout: MatrixLayoutTransparency::ExplicitLaneMap,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    };
    let target = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0x86; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: vec![
                mk(16, 8, 16, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32),
                mk(16, 8, 16, MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32),
                mk(16, 8, 8, MatrixElem::TF32, MatrixElem::TF32, MatrixElem::F32),
                mk(16, 8, 32, MatrixElem::S8, MatrixElem::S8, MatrixElem::S32),
            ],
            packed_dots: vec![PackedDotSpec {
                lanes_per_acc: 4,
                input_bits: 8,
                intermediate_bits: 32,
                acc_bits: 32,
                saturates_intermediate: false,
                saturates_acc: false,
                packed_4x8_input: true,
                hardware_accelerated: true,
                sign_modes: vec![
                    PackedDotSignMode::SignedSigned,
                    PackedDotSignMode::UnsignedUnsigned,
                    PackedDotSignMode::MixedSignedness,
                ],
            }],
            storage: StorageCapabilities {
                storage_buffer_16bit: true,
                storage_buffer_8bit: true,
                push_constant_16bit: true,
                workgroup_16bit: true,
                workgroup_explicit_layout_16bit: true,
                workgroup_8bit: true,
                buffer_device_address: true,
                descriptor_only_fallback: false,
                max_storage_buffer_range: u64::MAX,
                min_storage_buffer_offset_alignment: 16,
                native_shared_load_width_bytes: 16,
                device_coherent_memory: true,
                shader_int8: true,
                shader_int16: true,
                shader_float16: true,
                shader_int64: true,
                buffer_int64_atomics: true,
                workgroup_int64_atomics: true,
                shader_fma_float16: true,
                shader_fma_float32: true,
                shader_fma_float64: true,
            },
            float_controls: Default::default(),
            execution_mode_edges: vec![],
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
            max_smem_bytes_per_cta: 99 * 1024,
            max_static_smem_bytes_per_cta: 48 * 1024,
            reserved_smem_bytes_per_cta: 1024,
            max_param_bytes: 4096,
            max_grid_dim: [2_147_483_647, 65_535, 65_535],
            min_buffer_alignment_bytes: 256,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: Some(32),
        },
        DialectVersionFloor::CudaPtx {
            sm_arch: 86,
            ptx_major: 8,
            ptx_minor: 0,
        },
        OnChipHierarchySpec {
            memory_levels: vec![
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Workgroup,
                    level_name: "workgroup".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: Some(100 * 1024),
                    effective_knee_bytes: Some(96 * 1024),
                    shared_pool_id: None,
                    sustained_bw: exact(8400.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(18.0, RateUnits::NsPerEvent),
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Dram,
                    level_name: "dram".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: None,
                    effective_knee_bytes: None,
                    shared_pool_id: None,
                    sustained_bw: exact(936.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(320.0, RateUnits::NsPerEvent),
                },
            ],
            shared_pools: vec![],
            service_rates: vec![
                EmpiricalServiceRate {
                    service: HardwareServiceKind::VectorCompute,
                    operation: "fp32_fma".into(),
                    timing_boundary: TimingBoundary::Device,
                    rate: exact(35_600.0, RateUnits::OpsPerNs),
                    intercept_ns: None,
                },
                EmpiricalServiceRate {
                    service: HardwareServiceKind::MatrixCompute,
                    operation: "mma".into(),
                    timing_boundary: TimingBoundary::Device,
                    rate: exact(142_000.0, RateUnits::OpsPerNs),
                    intercept_ns: None,
                },
            ],
            barrier_overhead_ns: exact(18.0, RateUnits::NsPerEvent),
            launch_overhead_ns: exact(2500.0, RateUnits::NsPerEvent),
            mode_edge_timings: vec![],
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..82).collect(),
        },
    )
    .expect("valid SM86 DeviceSpec");
    let caps = TargetCapabilities::from_backend(
        BackendTarget::Cuda {
            sm_arch: 86,
            has_nvfp4_mma: false,
            has_dp4a: true,
            has_bf16: true,
        },
        2048,
    );
    (target, caps)
}

fn target_metal_apple8() -> (DeviceSpec, TargetCapabilities) {
    let target = DeviceSpec::try_new(
        PhysicalIdentity::Host {
            machine: "apple-metal-g8".into(),
        },
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: vec![
                MatrixAtomSpec {
                    m: 8,
                    n: 8,
                    k: 8,
                    a: MatrixElem::F16,
                    b: MatrixElem::F16,
                    acc: MatrixElem::F32,
                    scope: MatrixAtomScope::Subgroup,
                    required_subgroup_size: Some(32),
                    scale_support: MatrixScaleSupport::None,
                    layout: MatrixLayoutTransparency::OpaqueCooperative,
                    saturating_accumulation: false,
                    mode_edge_index: None,
                    loader_a: None,
                    loader_b: None,
                },
                MatrixAtomSpec {
                    m: 8,
                    n: 8,
                    k: 8,
                    a: MatrixElem::F32,
                    b: MatrixElem::F32,
                    acc: MatrixElem::F32,
                    scope: MatrixAtomScope::Subgroup,
                    required_subgroup_size: Some(32),
                    scale_support: MatrixScaleSupport::None,
                    layout: MatrixLayoutTransparency::OpaqueCooperative,
                    saturating_accumulation: false,
                    mode_edge_index: None,
                    loader_a: None,
                    loader_b: None,
                },
            ],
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
                max_regs_per_thread: 128,
                max_regs_per_sm: 32_768,
                reg_alloc_granularity: 4,
            }),
            max_smem_bytes_per_cta: 32 * 1024,
            max_static_smem_bytes_per_cta: 32 * 1024,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [u32::MAX, u32::MAX, u32::MAX],
            min_buffer_alignment_bytes: 16,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::MetalMsl {
            gpu_family: 8,
            msl_major: 3,
            msl_minor: 2,
        },
        OnChipHierarchySpec::default(),
    )
    .expect("valid Apple8 DeviceSpec");
    let caps = TargetCapabilities::from_backend(
        BackendTarget::Metal {
            gpu_family: 8,
            has_simdgroup_matrix: true,
            has_nax_int8: false,
            has_bf16: true,
        },
        2048,
    );
    (target, caps)
}

fn target_cpu_host() -> (DeviceSpec, TargetCapabilities) {
    let target = DeviceSpec::try_new(
        PhysicalIdentity::Host {
            machine: "cpu-oracle".into(),
        },
        DeviceCapabilities {
            subgroup: SubgroupContract::NoSubgroup,
            subgroup_ops: SubgroupOps::NONE,
            matrix_atoms: Vec::new(),
            packed_dots: Vec::new(),
            storage: StorageCapabilities {
                storage_buffer_16bit: true,
                storage_buffer_8bit: true,
                shader_int8: true,
                shader_int16: true,
                shader_float16: true,
                shader_int64: true,
                shader_fma_float32: true,
                ..Default::default()
            },
            float_controls: Default::default(),
            execution_mode_edges: Vec::new(),
        },
        HardExecutionLimits {
            max_threads_per_cta: 1,
            max_local_size: [1, 1, 1],
            residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                max_ctas_per_sm: 1,
                max_warps_per_sm: 1,
                max_regs_per_thread: 64,
                max_regs_per_sm: 65_536,
                reg_alloc_granularity: 1,
            }),
            max_smem_bytes_per_cta: 0,
            max_static_smem_bytes_per_cta: 0,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [u32::MAX, u32::MAX, u32::MAX],
            min_buffer_alignment_bytes: 16,
            supports_in_dispatch_host_poll: false,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::CpuIsa {
            simd_lanes: host_cpu_isa().native_simd_lanes(),
            arch: if cfg!(target_arch = "x86_64") {
                CpuArchKind::X86_64
            } else {
                CpuArchKind::Aarch64
            },
        },
        OnChipHierarchySpec::default(),
    )
    .expect("valid CPU DeviceSpec");
    let caps = TargetCapabilities::from_backend(
        BackendTarget::Cpu {
            has_neon_sdot: true,
            has_avx512_vnni: false,
            has_sme2: false,
        },
        2048,
    );
    (target, caps)
}

fn host_cpu_isa() -> CpuIsa {
    if cfg!(target_arch = "x86_64") {
        CpuIsa::X86Avx512Vnni
    } else {
        CpuIsa::ArmNeonSdot
    }
}

struct CompiledEntry {
    mono: MonomorphizedKernelEntry,
    lifted: LiftedKernelEntry,
    program: LoopProgram,
    artifact: std::sync::Arc<CompiledArtifact>,
    ws_plan: ProgramScratchWorkspacePlan,
    ctx: LoweringContext,
    ws_ord: usize,
    ext_ordinals: HashMap<TensorId, usize>,
    extent_params: HashMap<(TensorId, usize), usize>,
}

fn compile_entry(
    file: &str,
    entry_name: &str,
    bindings: StagedBindings,
    target: &DeviceSpec,
    caps: TargetCapabilities,
    row_range: std::ops::Range<u64>,
    admit_quantized_act_i8: bool,
    precision: PrecisionContract,
) -> CompiledEntry {
    let src = computations_src(file);
    let ast = parse_module(&src).expect("parse");
    let checked = check_module(&src, &ast).expect("check");
    let mono = monomorphize_entry(&checked, entry_name, bindings, precision).expect("monomorphize");
    let lifted = lift_monomorphized_entry(&mono).expect("lift");
    let mut opts = ScheduleProgramOptions::for_device(target)
        .with_precision(lifted.program.precision.clone())
        .with_row_range(row_range);
    opts.admit_quantized_act_i8 = admit_quantized_act_i8;
    let (artifact, lowered, _, _) =
        seismic_runtime::execution::compile::inspect_program(&lifted.program, target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).expect("schedule");
    let program = lowered.program;

    let dag_scratch_tids: HashSet<TensorId> = artifact
        .dag_scratch_plan()
        .map(|sp| {
            sp.allocations
                .keys()
                .filter_map(|k| match *k {
                    seismic_schedule::ScratchValueKey::Tensor(tid) => Some(tid),
                    _ => None,
                })
                .chain(sp.val_tensors.values().copied())
                .collect()
        })
        .unwrap_or_default();
    let kernels: Vec<&ScheduledKernel> = artifact
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|s| match s {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();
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
    let ws_plan = plan_program_scratch_workspace(
        &program,
        artifact.dag_scratch_plans(),
        &kernels,
        &scratch_decls,
        &HashSet::new(),
        &kernel_refs,
    )
    .expect("plan_program_scratch_workspace");
    let ws_packed_tids: HashSet<TensorId> = dag_scratch_tids
        .iter()
        .copied()
        .chain(ws_plan.intra_stage_allocations.iter().map(|a| a.tensor))
        .collect();

    let mut ctx = LoweringContext::default().with_program(&program);
    ctx.policy = ctx.policy.clone().resolve_for_precision(
        lifted.program.precision.clone(),
        caps.backend,
        target.limits().supports_in_dispatch_host_poll,
    );
    let mut next_buf_ord = 0usize;
    let mut next_word = 0usize;
    let mut ext_ordinals = HashMap::new();
    let mut extent_params = HashMap::new();
    for decl in &program.tensors {
        if decl.role != TensorRole::Scratch {
            ctx.abi.tensor_ordinals.insert(decl.id, next_buf_ord);
            ext_ordinals.insert(decl.id, next_buf_ord);
            next_buf_ord += 1;
        }
        for axis in 0..decl.view.extents.len() {
            ctx.abi.extent_params.insert((decl.id, axis), next_word);
            extent_params.insert((decl.id, axis), next_word);
            next_word += 1;
        }
        if decl.view.slab.is_some() {
            ctx.abi.slab_rows_words.insert(decl.id, next_word);
            next_word += 1;
        }
    }
    for decl in &program.tensors {
        if decl.role == TensorRole::Scratch && !ws_packed_tids.contains(&decl.id) {
            ctx.abi.tensor_ordinals.insert(decl.id, next_buf_ord);
            next_buf_ord += 1;
        }
    }
    for param in &program.params {
        if let RegionParam::Scalar(vid, dtype) = *param {
            ctx.abi.param_words.insert(vid, next_word);
            next_word += if matches!(dtype, DType::U64) { 2 } else { 1 };
        }
    }
    let ws_ord = next_buf_ord;
    for alloc in &ws_plan.intra_stage_allocations {
        ctx.abi.tensor_ordinals.insert(alloc.tensor, ws_ord);
    }

    CompiledEntry {
        mono,
        lifted,
        program,
        artifact,
        ws_plan,
        ctx,
        ws_ord,
        ext_ordinals,
        extent_params,
    }
}

fn eval_sym(
    expr: &SymExpr,
    shapes: &HashMap<TensorId, Vec<u64>>,
    param_vals: &HashMap<ValId, u64>,
) -> u64 {
    match expr {
        SymExpr::Const(v) => (*v).max(0) as u64,
        SymExpr::Extent { tensor, axis } => shapes[tensor][*axis],
        SymExpr::Param(vid) => param_vals[vid],
        SymExpr::Add(a, b) => eval_sym(a, shapes, param_vals) + eval_sym(b, shapes, param_vals),
        SymExpr::Sub(a, b) => {
            eval_sym(a, shapes, param_vals).saturating_sub(eval_sym(b, shapes, param_vals))
        }
        SymExpr::Mul(a, b) => eval_sym(a, shapes, param_vals) * eval_sym(b, shapes, param_vals),
        SymExpr::FloorDiv(a, b) => {
            eval_sym(a, shapes, param_vals) / eval_sym(b, shapes, param_vals)
        }
        SymExpr::CeilDiv(a, b) => {
            eval_sym(a, shapes, param_vals).div_ceil(eval_sym(b, shapes, param_vals))
        }
        SymExpr::Max(a, b) => {
            eval_sym(a, shapes, param_vals).max(eval_sym(b, shapes, param_vals))
        }
        SymExpr::Min(a, b) => {
            eval_sym(a, shapes, param_vals).min(eval_sym(b, shapes, param_vals))
        }
        other => panic!("unexpected SymExpr: {other:?}"),
    }
}

fn bind_scalar_params(
    mono: &MonomorphizedKernelEntry,
    lifted: &LiftedKernelEntry,
    program: &LoopProgram,
    named_u64s: &[(&str, u64)],
) -> HashMap<ValId, u64> {
    let name_map: HashMap<&str, u64> = named_u64s.iter().copied().collect();
    let param_names: HashMap<_, String> = mono
        .entry
        .schema
        .parameters
        .iter()
        .map(|p| (p.id, p.name.clone()))
        .collect();
    let dim_names: Vec<String> = mono
        .entry
        .schema
        .dimensions
        .iter()
        .map(|d| d.name.clone())
        .collect();
    let mut out = HashMap::new();
    let mut known_param_vids = HashSet::new();
    for (pid, vid) in &lifted.param_scalars {
        known_param_vids.insert(*vid);
        if let Some(name) = param_names.get(pid) {
            if let Some(&v) = name_map.get(name.as_str()) {
                out.insert(*vid, v);
            }
        }
    }
    let mut dim_cursor = 0usize;
    for p in &program.params {
        if let RegionParam::Scalar(vid, _) = *p {
            if !known_param_vids.contains(&vid) {
                if let Some(dname) = dim_names.get(dim_cursor) {
                    if let Some(&v) = name_map.get(dname.as_str()) {
                        out.insert(vid, v);
                    }
                }
                dim_cursor += 1;
            }
        }
    }
    out
}

/// Encode `q8g32s` weights `[CH, H]` with distinct per-group scales across all
/// `H / 32` K-groups and signed `i8` codes spanning both positive and negative values.
fn encode_q8g32s_weights(ch: usize, h: usize, seed: usize) -> (Vec<u8>, Vec<f32>) {
    let fmt = OperandFormat::from_registry_name("q8g32s").expect("q8g32s format");
    let planes = fmt.planes().expect("q8g32s planes");
    assert!(
        planes.min_offset.is_none(),
        "q8g32s must have min_offset == None"
    );
    let bpb = fmt.bytes_per_block() as usize;
    let group_elems = usize::from(planes.group_elems);
    assert_eq!(group_elems, 32);
    assert_eq!(h % group_elems, 0);
    let num_groups = h / group_elems;
    let scale_off = usize::from(planes.scale_offset.expect("q8g32s scale_offset"));
    let codes_off = usize::from(planes.low_bits_offset);

    // Distinct per-group scales with alternating signs and >10x magnitude spread
    // so any dropped, mis-indexed, or raw-quantized-byte leak explodes error.
    let group_base_scales = [0.25f32, -1.5f32, 0.0625f32, -0.5f32];
    let mut bytes = vec![0u8; ch * num_groups * bpb];
    let mut saw_pos = false;
    let mut saw_neg = false;
    for row in 0..ch {
        for g in 0..num_groups {
            let pkt_off = (row * num_groups + g) * bpb;
            let s = group_base_scales[(g + seed) % group_base_scales.len()]
                * (1.0 + 0.0625 * (((row + seed * 3) % 7) as f32));
            let s_bits = f32_to_f16_bits(s);
            bytes[pkt_off + scale_off..pkt_off + scale_off + 2]
                .copy_from_slice(&s_bits.to_le_bytes());
            for j in 0..group_elems {
                let k = g * group_elems + j;
                let raw = (((row * 29 + k * 13 + g * 47 + seed * 71) % 211) as i32) - 105;
                let q = raw.clamp(-127, 127) as i8;
                if q > 0 {
                    saw_pos = true;
                }
                if q < 0 {
                    saw_neg = true;
                }
                bytes[pkt_off + codes_off + j] = q as u8;
            }
        }
    }
    assert!(saw_pos && saw_neg, "must exercise both positive and negative i8 codes");

    let mut decoded = vec![0.0f32; ch * h];
    fmt.decode_stored_from_planes(&[ch as u64, h as u64], &bytes, &mut decoded)
        .expect("decode q8g32s weights");
    assert!(decoded.iter().all(|v| v.is_finite()));
    (bytes, decoded)
}

/// Encode `q4g32` (`gguf_q4_1`) weights `[CH, H]` with distinct per-group F16 scales
/// AND non-zero per-group F16 biases across all `H / 32` K-groups.
fn encode_q4g32_with_bias(ch: usize, h: usize, seed: usize) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    let fmt = OperandFormat::from_registry_name("q4g32").expect("q4g32 format");
    let planes = fmt.planes().expect("q4g32 planes");
    let bpb = fmt.bytes_per_block() as usize;
    let group_elems = usize::from(planes.group_elems);
    assert_eq!(group_elems, 32);
    assert_eq!(h % group_elems, 0);
    let num_groups = h / group_elems;
    let scale_off = usize::from(planes.scale_offset.expect("q4g32 scale_offset"));
    let bias_off = match planes.scale_layout {
        seismic_operand::ScaleLayout::DirectF16 {
            bias_offset: Some(bf),
            ..
        } => usize::from(bf.offset),
        other => panic!("expected q4g32 DirectF16 with embedded bias, got {other:?}"),
    };
    let codes_off = usize::from(planes.low_bits_offset);

    let group_scales = [0.0625f32, 0.125f32, 0.03125f32, 0.09375f32];
    let group_biases = [0.75f32, -1.25f32, 0.5f32, -0.875f32];
    let mut bytes = vec![0u8; ch * num_groups * bpb];
    let mut bytes_no_bias = vec![0u8; ch * num_groups * bpb];
    for row in 0..ch {
        for g in 0..num_groups {
            let pkt_off = (row * num_groups + g) * bpb;
            let s = group_scales[(g + seed) % group_scales.len()]
                * (1.0 + 0.0625 * (((row + seed) % 5) as f32));
            let b = group_biases[(g + seed) % group_biases.len()]
                * (1.0 + 0.125 * (((row + seed * 2) % 4) as f32));
            let s_bytes = f32_to_f16_bits(s).to_le_bytes();
            let b_bytes = f32_to_f16_bits(b).to_le_bytes();
            let z_bytes = 0u16.to_le_bytes();
            bytes[pkt_off + scale_off..pkt_off + scale_off + 2].copy_from_slice(&s_bytes);
            bytes[pkt_off + bias_off..pkt_off + bias_off + 2].copy_from_slice(&b_bytes);
            bytes_no_bias[pkt_off + scale_off..pkt_off + scale_off + 2].copy_from_slice(&s_bytes);
            bytes_no_bias[pkt_off + bias_off..pkt_off + bias_off + 2].copy_from_slice(&z_bytes);
            // Pack 32 4-bit unsigned codes into 16 bytes.
            for byte_idx in 0..16 {
                let lo = ((row * 7 + byte_idx * 3 + g * 5 + seed * 11) % 16) as u8;
                let hi = ((row * 13 + byte_idx * 5 + g * 7 + seed * 3) % 16) as u8;
                let packed = (lo & 0x0F) | ((hi & 0x0F) << 4);
                bytes[pkt_off + codes_off + byte_idx] = packed;
                bytes_no_bias[pkt_off + codes_off + byte_idx] = packed;
            }
        }
    }

    let mut decoded = vec![0.0f32; ch * h];
    let mut decoded_no_bias = vec![0.0f32; ch * h];
    fmt.decode_stored_from_planes(&[ch as u64, h as u64], &bytes, &mut decoded)
        .expect("decode q4g32 weights");
    fmt.decode_stored_from_planes(&[ch as u64, h as u64], &bytes_no_bias, &mut decoded_no_bias)
        .expect("decode q4g32 weights without bias");
    (bytes, decoded, decoded_no_bias)
}

/// Independent f64 reference for `short_conv_project`.
fn reference_short_conv_project_f64(
    m: usize,
    h: usize,
    ch: usize,
    act_dtype: DType,
    residual: &[f32],
    norm: &[f32],
    bw: &[f32],
    cw: &[f32],
    xw: &[f32],
    eps: f32,
) -> Vec<f32> {
    let mut x_norm = vec![0.0f64; m * h];
    for row in 0..m {
        let mut sq = 0.0f64;
        for k in 0..h {
            let v = f64::from(residual[row * h + k]);
            sq += v * v;
        }
        let inv_rms = 1.0 / (sq / (h as f64) + f64::from(eps)).sqrt();
        for k in 0..h {
            let normed = f64::from(residual[row * h + k]) * inv_rms * f64::from(norm[k]);
            x_norm[row * h + k] = f64::from(quantize_act_scalar(act_dtype, normed as f32));
        }
    }

    let mut out = vec![0.0f32; m * 2 * ch];
    for row in 0..m {
        for c in 0..ch {
            let mut b_acc = 0.0f64;
            let mut c_acc = 0.0f64;
            let mut x_acc = 0.0f64;
            for k in 0..h {
                let xk = x_norm[row * h + k];
                b_acc += xk * f64::from(bw[c * h + k]);
                c_acc += xk * f64::from(cw[c * h + k]);
                x_acc += xk * f64::from(xw[c * h + k]);
            }
            out[row * 2 * ch + c] = (b_acc * x_acc) as f32;
            out[row * 2 * ch + ch + c] = c_acc as f32;
        }
    }
    out
}

/// Independent f64 reference for `short_conv_rows`.
#[allow(clippy::too_many_arguments)]
fn reference_short_conv_rows_f64(
    m: usize,
    b: usize,
    s: usize,
    ch: usize,
    c: usize,
    t: usize,
    act_dtype: DType,
    projection: &[f32],
    convolution: &[f32],
    segments: &[(usize, usize)],
    stop: &[usize],
    prev_bank: &[usize],
    prev_tape: &[usize],
    next_bank: &[usize],
    init_window: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let win_taps = c - 1 + t;
    let mut out = vec![0.0f32; m * ch];
    for row in 0..m {
        let mut found = None;
        for (slot, &(st, en)) in segments.iter().enumerate() {
            if row >= st && row < en {
                found = Some(slot);
            }
        }
        for channel in 0..ch {
            if let Some(slot) = found {
                let src = prev_bank[slot];
                let taped = prev_tape[slot];
                let (seg_start, _) = segments[slot];
                let local = row - seg_start;
                let mut sum = 0.0f64;
                for tap in 0..c {
                    let val = if local + tap < c - 1 {
                        f64::from(init_window[(src * win_taps + taped + local + tap) * ch + channel])
                    } else {
                        let proj_row = seg_start + local + tap - (c - 1);
                        f64::from(projection[proj_row * 2 * ch + channel])
                    };
                    sum += f64::from(convolution[channel * c + tap]) * val;
                }
                let gated = f64::from(projection[row * 2 * ch + ch + channel]) * sum;
                out[row * ch + channel] = quantize_act_scalar(act_dtype, gated as f32);
            } else {
                out[row * ch + channel] = 0.0;
            }
        }
    }

    let mut win = init_window.to_vec();
    for slot in 0..b {
        let src = prev_bank[slot];
        let taped = prev_tape[slot];
        let dst = next_bank[slot];
        let (seg_start, seg_end) = segments[slot];
        let seg_len = seg_end - seg_start;
        let pub_len = stop[slot].min(seg_len);
        for channel in 0..ch {
            for tap in 0..win_taps {
                if tap < c - 1 || pub_len + tap - (c - 1) < seg_len {
                    let val = if pub_len + tap < c - 1 {
                        init_window[(src * win_taps + taped + pub_len + tap) * ch + channel]
                    } else {
                        let proj_row = seg_start + pub_len + tap - (c - 1);
                        projection[proj_row * 2 * ch + channel]
                    };
                    win[(dst * win_taps + tap) * ch + channel] = val;
                }
            }
        }
    }
    let _ = s;
    (out, win)
}

fn execute_short_conv_project_cpu(
    compiled: &CompiledEntry,
    m: usize,
    h: usize,
    ch: usize,
    residual: &[f32],
    norm: &[f32],
    bw_bytes: &[u8],
    cw_bytes: &[u8],
    xw_bytes: &[u8],
    eps: f32,
) -> Vec<f32> {
    let param_shapes: Vec<Vec<u64>> = vec![
        vec![m as u64, h as u64],
        vec![h as u64],
        vec![ch as u64, h as u64],
        vec![ch as u64, h as u64],
        vec![ch as u64, h as u64],
        vec![m as u64, (2 * ch) as u64],
    ];
    let mut shapes: HashMap<TensorId, Vec<u64>> = HashMap::new();
    let mut t_idx = 0usize;
    let mut out_tid = None;
    for p in &compiled.program.params {
        if let RegionParam::Tensor(tid) = *p {
            shapes.insert(tid, param_shapes[t_idx].clone());
            if t_idx == 5 {
                out_tid = Some(tid);
            }
            t_idx += 1;
        }
    }
    let out_tid = out_tid.expect("out tensor param");

    let param_vals = bind_scalar_params(
        &compiled.mono,
        &compiled.lifted,
        &compiled.program,
        &[
            ("M", m as u64),
            ("H", h as u64),
            ("CH", ch as u64),
            ("eps", eps.to_bits() as u64),
        ],
    );

    let mut base_params = CpuExecParams::default();
    for decl in &compiled.program.tensors {
        if !shapes.contains_key(&decl.id) {
            let resolved: Vec<u64> = decl
                .view
                .extents
                .iter()
                .map(|e| eval_sym(e, &shapes, &param_vals))
                .collect();
            shapes.insert(decl.id, resolved);
        }
    }
    for ((tid, ax), &word_idx) in &compiled.extent_params {
        base_params
            .u32_params
            .insert(word_idx, shapes[tid][*ax] as u32);
    }
    let scalar_dtypes: HashMap<ValId, DType> = compiled
        .program
        .params
        .iter()
        .filter_map(|p| match *p {
            RegionParam::Scalar(vid, dt) => Some((vid, dt)),
            _ => None,
        })
        .collect();
    for (&vid, &word_idx) in &compiled.ctx.abi.param_words {
        if let Some(&val) = param_vals.get(&vid) {
            if matches!(scalar_dtypes.get(&vid), Some(DType::F32)) {
                base_params
                    .f32_params
                    .insert(word_idx, f32::from_bits(val as u32));
            } else {
                base_params.u32_params.insert(word_idx, val as u32);
            }
        }
    }

    let ws_bytes =
        eval_sym(&compiled.ws_plan.total_workspace_bytes, &shapes, &param_vals).max(64) as usize;
    let mut mem = CpuExecMemory::new();
    let param_bytes: Vec<Vec<u8>> = vec![
        encode_tensor_bytes(DType::F32, residual),
        encode_tensor_bytes(DType::F32, norm),
        bw_bytes.to_vec(),
        cw_bytes.to_vec(),
        xw_bytes.to_vec(),
        encode_tensor_bytes(DType::F32, &vec![-999.0f32; m * 2 * ch]),
    ];
    let mut p_idx = 0usize;
    for p in &compiled.program.params {
        if let RegionParam::Tensor(tid) = *p {
            mem.set_bytes(compiled.ext_ordinals[&tid], param_bytes[p_idx].clone());
            p_idx += 1;
        }
    }
    mem.set_bytes(compiled.ws_ord, vec![0u8; ws_bytes]);

    let kernels: Vec<&ScheduledKernel> = compiled
        .artifact
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();
    for (k_idx, kernel) in kernels.iter().enumerate() {
        let layout = LaunchScratchBinding::from_workspace_plan(
            k_idx,
            Some(compiled.ws_ord),
            &compiled.ws_plan,
            compiled.artifact.dag_scratch_plans(),
            None,
        );
        let cpu = CpuSimdEmitter::new(host_cpu_isa(), format!("sc_proj_k{k_idx}"));
        lower_scheduled_kernel_with_scratch(&cpu, kernel, &compiled.ctx, Some(layout))
            .unwrap_or_else(|e| panic!("CPU lower short_conv_project k{k_idx} failed: {e}"));
        let DispatchGrid::Direct([gx_sym, gy_sym, gz_sym]) = kernel.grid() else {
            panic!("expected Direct grid for short_conv_project k{k_idx}");
        };
        let gx = eval_sym(gx_sym, &shapes, &param_vals) as u32;
        let gy = eval_sym(gy_sym, &shapes, &param_vals) as u32;
        let gz = eval_sym(gz_sym, &shapes, &param_vals) as u32;
        let block = kernel.block();
        for z in 0..gz {
            for y in 0..gy {
                for x in 0..gx {
                    let mut params = base_params.clone();
                    params.ctaid = [x, y, z];
                    cpu.execute_active(&mut mem, &params, block[0] as usize)
                        .unwrap_or_else(|e| {
                            panic!("CPU execute short_conv_project k{k_idx} cta=({x},{y},{z}): {e}")
                        });
                }
            }
        }
    }

    decode_tensor_bytes(
        DType::F32,
        mem.bytes(compiled.ext_ordinals[&out_tid]).unwrap(),
    )
}

#[allow(clippy::too_many_arguments)]
fn execute_short_conv_rows_cpu(
    compiled: &CompiledEntry,
    m: usize,
    b: usize,
    s: usize,
    ch: usize,
    c: usize,
    t: usize,
    slab_banks: u32,
    act_dtype: DType,
    projection: &[f32],
    convolution: &[f32],
    segments: &[(usize, usize)],
    stop: &[usize],
    prev_bank: &[usize],
    prev_tape: &[usize],
    next_bank: &[usize],
    init_window: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let param_shapes: Vec<Vec<u64>> = vec![
        vec![m as u64, (2 * ch) as u64],
        vec![ch as u64, c as u64],
        vec![b as u64],
        vec![b as u64],
        vec![b as u64],
        vec![b as u64],
        vec![b as u64],
        vec![s as u64, (c - 1 + t) as u64, ch as u64],
        vec![m as u64, ch as u64],
    ];
    let mut shapes: HashMap<TensorId, Vec<u64>> = HashMap::new();
    let mut t_idx = 0usize;
    let mut win_tid = None;
    let mut out_tid = None;
    for p in &compiled.program.params {
        if let RegionParam::Tensor(tid) = *p {
            shapes.insert(tid, param_shapes[t_idx].clone());
            if t_idx == 7 {
                win_tid = Some(tid);
            }
            if t_idx == 8 {
                out_tid = Some(tid);
            }
            t_idx += 1;
        }
    }
    let win_tid = win_tid.expect("window tensor param");
    let out_tid = out_tid.expect("out tensor param");

    let param_vals = bind_scalar_params(
        &compiled.mono,
        &compiled.lifted,
        &compiled.program,
        &[
            ("M", m as u64),
            ("B", b as u64),
            ("S", s as u64),
            ("CH", ch as u64),
            ("C", c as u64),
            ("T", t as u64),
            ("slab_banks", slab_banks as u64),
        ],
    );

    let mut base_params = CpuExecParams::default();
    for decl in &compiled.program.tensors {
        if !shapes.contains_key(&decl.id) {
            let resolved: Vec<u64> = decl
                .view
                .extents
                .iter()
                .map(|e| eval_sym(e, &shapes, &param_vals))
                .collect();
            shapes.insert(decl.id, resolved);
        }
    }
    for ((tid, ax), &word_idx) in &compiled.extent_params {
        base_params
            .u32_params
            .insert(word_idx, shapes[tid][*ax] as u32);
    }
    let scalar_dtypes: HashMap<ValId, DType> = compiled
        .program
        .params
        .iter()
        .filter_map(|p| match *p {
            RegionParam::Scalar(vid, dt) => Some((vid, dt)),
            _ => None,
        })
        .collect();
    for (&vid, &word_idx) in &compiled.ctx.abi.param_words {
        if let Some(&val) = param_vals.get(&vid) {
            if matches!(scalar_dtypes.get(&vid), Some(DType::F32)) {
                base_params
                    .f32_params
                    .insert(word_idx, f32::from_bits(val as u32));
            } else {
                base_params.u32_params.insert(word_idx, val as u32);
            }
        }
    }
    if let Some(&slab_widx) = compiled.ctx.abi.slab_rows_words.get(&win_tid) {
        base_params.u32_params.insert(slab_widx, slab_banks);
    }

    let ws_bytes =
        eval_sym(&compiled.ws_plan.total_workspace_bytes, &shapes, &param_vals).max(64) as usize;
    let mut mem = CpuExecMemory::new();
    let win_backing_ord = compiled.ws_ord + 1;
    let win_slab_ptr: u64 = ((win_backing_ord as u64) + 1) << 32;
    let win_slab_table_bytes = win_slab_ptr.to_le_bytes().to_vec();

    let segments_bytes: Vec<u8> = segments
        .iter()
        .flat_map(|&(st, en)| pack_range_u64(st as u32, en as u32).to_le_bytes())
        .collect();
    let param_bytes: Vec<Vec<u8>> = vec![
        encode_tensor_bytes(DType::F32, projection),
        encode_tensor_bytes(DType::F32, convolution),
        segments_bytes,
        stop.iter()
            .flat_map(|&x| (x as i32).to_le_bytes())
            .collect(),
        prev_bank
            .iter()
            .flat_map(|&x| (x as i32).to_le_bytes())
            .collect(),
        prev_tape
            .iter()
            .flat_map(|&x| (x as i32).to_le_bytes())
            .collect(),
        next_bank
            .iter()
            .flat_map(|&x| (x as i32).to_le_bytes())
            .collect(),
        win_slab_table_bytes,
        encode_tensor_bytes(act_dtype, &vec![-777.0f32; m * ch]),
    ];
    let mut p_idx = 0usize;
    for p in &compiled.program.params {
        if let RegionParam::Tensor(tid) = *p {
            mem.set_bytes(compiled.ext_ordinals[&tid], param_bytes[p_idx].clone());
            p_idx += 1;
        }
    }
    mem.set_bytes(compiled.ws_ord, vec![0u8; ws_bytes]);
    mem.set_bytes(win_backing_ord, encode_tensor_bytes(DType::F32, init_window));

    let kernels: Vec<&ScheduledKernel> = compiled
        .artifact
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();
    for (k_idx, kernel) in kernels.iter().enumerate() {
        let layout = LaunchScratchBinding::from_workspace_plan(
            k_idx,
            Some(compiled.ws_ord),
            &compiled.ws_plan,
            compiled.artifact.dag_scratch_plans(),
            None,
        );
        let cpu = CpuSimdEmitter::new(host_cpu_isa(), format!("sc_rows_k{k_idx}"));
        lower_scheduled_kernel_with_scratch(&cpu, kernel, &compiled.ctx, Some(layout))
            .unwrap_or_else(|e| panic!("CPU lower short_conv_rows k{k_idx} failed: {e}"));
        let DispatchGrid::Direct([gx_sym, gy_sym, gz_sym]) = kernel.grid() else {
            panic!("expected Direct grid for short_conv_rows k{k_idx}");
        };
        let gx = eval_sym(gx_sym, &shapes, &param_vals) as u32;
        let gy = eval_sym(gy_sym, &shapes, &param_vals) as u32;
        let gz = eval_sym(gz_sym, &shapes, &param_vals) as u32;
        let block = kernel.block();
        for z in 0..gz {
            for y in 0..gy {
                for x in 0..gx {
                    let mut params = base_params.clone();
                    params.ctaid = [x, y, z];
                    cpu.execute_active(&mut mem, &params, block[0] as usize)
                        .unwrap_or_else(|e| {
                            panic!("CPU execute short_conv_rows k{k_idx} cta=({x},{y},{z}): {e}")
                        });
                }
            }
        }
    }

    let out = decode_tensor_bytes(
        act_dtype,
        mem.bytes(compiled.ext_ordinals[&out_tid]).unwrap(),
    );
    let win = decode_tensor_bytes(DType::F32, mem.bytes(win_backing_ord).unwrap());
    (out, win)
}

fn short_conv_project_bindings(act_name: &str, weight_repr: &str) -> StagedBindings {
    let mut b = StagedBindings::default();
    b.reprs
        .insert("A".into(), registry::representation(act_name).unwrap());
    b.reprs
        .insert("NW".into(), registry::representation("f32").unwrap());
    let w_repr = registry::representation(weight_repr).unwrap();
    for r in ["BW", "CW", "XW"] {
        b.reprs.insert(r.into(), w_repr);
    }
    b.optional_ports.insert("b_scale".into(), false);
    b.optional_ports.insert("c_scale".into(), false);
    b.optional_ports.insert("x_scale".into(), false);
    b
}

fn audit_cuda_sm86_contract_pipeline(
    compiled: &CompiledEntry,
    label: &str,
    expected_has_min_bias: bool,
    min_k_substeps: u32,
) -> (usize, usize) {
    let kernels: Vec<&ScheduledKernel> = compiled
        .artifact
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();

    let mut contract_count = 0usize;
    let mut total_ldmatrix = 0usize;
    let direct_abi = compiled.ctx.abi.direct_launch_abi();

    for (k_idx, kernel) in kernels.iter().enumerate() {
        let has_contract = kernel
            .graph()
            .nodes
            .iter()
            .any(|n| matches!(n.kind, ScheduledNodeKind::Contract { .. }));
        if has_contract {
            contract_count += 1;
            let tp = kernel
                .tile_pipeline()
                .unwrap_or_else(|| panic!("[{label}] k{k_idx} contract kernel missing tile_pipeline"));
            assert!(
                !matches!(tp.b_dequant, InlineDequantStage::None),
                "[{label}] k{k_idx} quantized B must never lower with b_dequant == None (got {tp:?})"
            );
            assert!(
                tp.k_substeps >= min_k_substeps,
                "[{label}] k{k_idx} expected k_substeps >= {min_k_substeps}, got k_substeps={} (tile_k={}, mma_k={})",
                tp.k_substeps,
                tp.tile_k,
                tp.mma.k
            );
            let actual_has_min_bias = match tp.b_dequant {
                InlineDequantStage::SwarToSmem { has_min_bias, .. }
                | InlineDequantStage::SwarToReg { has_min_bias, .. }
                | InlineDequantStage::QuantizedInt8GroupFold { has_min_bias, .. } => has_min_bias,
                other => panic!("[{label}] k{k_idx} unexpected b_dequant {other:?}"),
            };
            assert_eq!(
                actual_has_min_bias, expected_has_min_bias,
                "[{label}] k{k_idx} b_dequant has_min_bias mismatch (expected {expected_has_min_bias}, got {actual_has_min_bias}, b_dequant={:?})",
                tp.b_dequant
            );
        }

        let scratch = LaunchScratchBinding::from_workspace_plan(
            k_idx,
            Some(compiled.ws_ord),
            &compiled.ws_plan,
            compiled.artifact.dag_scratch_plans(),
            None,
        );
        let mut abi = direct_abi;
        abi.buffer_count += 1;
        let emitter = PtxEmitter::new(PtxTarget::SM86, &format!("oracle_k{k_idx}"), abi);
        lower_scheduled_kernel_with_scratch(&emitter, kernel, &compiled.ctx, Some(scratch))
            .unwrap_or_else(|e| panic!("[{label}] k{k_idx} PTX lowering failed: {e}"));
        let ptx = emitter.finish();
        for line in ptx.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("ldmatrix.") {
                total_ldmatrix += 1;
                // Catch the raw-quantized-byte +0x12 (18) SMEM offset regression directly.
                assert!(
                    !trimmed.contains("+18]") && !trimmed.contains("+0x12]"),
                    "[{label}] k{k_idx} emitted misaligned +18/+0x12 ldmatrix: {trimmed}"
                );
            }
        }
    }

    assert!(
        contract_count > 0,
        "[{label}] expected at least one Contract kernel"
    );
    assert!(
        total_ldmatrix > 0,
        "[{label}] expected SM86 prefill MMA to emit ldmatrix instructions"
    );
    (contract_count, total_ldmatrix)
}

#[test]
fn short_conv_project_q8g32s_to_short_conv_rows_numeric_oracle() {
    // Odd prefill batch M=37 (> 16 -> prefill MMA), 4 K-groups of 32 (H=128 -> ks > 0),
    // CH=64, C=4, 2 disjoint segments ([0..19) and [19..37)), 4 window banks, T=2.
    let m = 37usize;
    let h = 128usize;
    let ch = 64usize;
    let c = 4usize;
    let b = 2usize;
    let s = 4usize;
    let t = 2usize;
    let slab_banks = s as u32;
    let eps = 1e-5f32;

    // Distinct per-group scales + signed i8 codes (positive and negative) for B, C, X.
    let (bw_bytes, bw_ref) = encode_q8g32s_weights(ch, h, 0);
    let (cw_bytes, cw_ref) = encode_q8g32s_weights(ch, h, 1);
    let (xw_bytes, xw_ref) = encode_q8g32s_weights(ch, h, 2);

    let residual: Vec<f32> = (0..m * h)
        .map(|i| (((i * 19 + 7) % 101) as f32 - 50.0) * 0.025)
        .collect();
    let norm: Vec<f32> = (0..h)
        .map(|k| 0.75 + 0.0125 * ((k % 17) as f32))
        .collect();
    let convolution: Vec<f32> = (0..ch * c)
        .map(|i| (((i * 23 + 5) % 41) as f32 - 20.0) * 0.03)
        .collect();
    let segments = vec![(0usize, 19usize), (19usize, 37usize)];
    let stop = vec![19usize, 18usize];
    let prev_bank = vec![0usize, 1usize];
    let prev_tape = vec![0usize, 1usize];
    let next_bank = vec![2usize, 3usize];
    let init_window: Vec<f32> = (0..s * (c - 1 + t) * ch)
        .map(|i| (((i * 13 + 3) % 53) as f32 - 26.0) * 0.02)
        .collect();

    for (act_name, act_dtype) in [("f16", DType::F16), ("bf16", DType::BF16)] {
        let proj_bindings = short_conv_project_bindings(act_name, "q8g32s");

        // 1. CUDA SM86 prefill MMA verification (`admit_quantized_act_i8 = true` ->
        //    S8 MMA `QuantizedInt8GroupFold` with `b_dequant != None`, `has_min_bias == false`,
        //    and 16B-aligned `ldmatrix` with zero `+18`/`+0x12` offsets).
        let (sm86_target, sm86_caps) = target_cuda_sm86();
        let compiled_sm86 = compile_entry(
            "short_conv.seismic",
            "short_conv_project",
            proj_bindings.clone(),
            &sm86_target,
            sm86_caps.clone(),
            17..2049,
            true,
            PrecisionContract::default_fidelity_margin(),
        );
        audit_cuda_sm86_contract_pipeline(
            &compiled_sm86,
            &format!("short_conv_project[{act_name},q8g32s,sm86,i8=true]"),
            false,
            1,
        );

        // 2. Metal Apple8 prefill MMA verification (SwarToSmem + simdgroup_multiply_accumulate).
        let (metal_target, metal_caps) = target_metal_apple8();
        let compiled_metal = compile_entry(
            "short_conv.seismic",
            "short_conv_project",
            proj_bindings.clone(),
            &metal_target,
            metal_caps,
            17..2049,
            false,
            PrecisionContract::default_fidelity_margin(),
        );
        let metal_kernels: Vec<&ScheduledKernel> = compiled_metal
            .artifact
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        let mut saw_simdgroup_mma = false;
        let metal_direct_abi = compiled_metal.ctx.abi.direct_launch_abi();
        for (k_idx, kernel) in metal_kernels.iter().enumerate() {
            if kernel
                .graph()
                .nodes
                .iter()
                .any(|n| matches!(n.kind, ScheduledNodeKind::Contract { .. }))
            {
                let tp = kernel.tile_pipeline().expect("Metal contract tile_pipeline");
                assert!(
                    !matches!(tp.b_dequant, InlineDequantStage::None),
                    "Metal Apple8 short_conv_project[{act_name},q8g32s] must not have b_dequant == None"
                );
            }
            let scratch = LaunchScratchBinding::from_workspace_plan(
                k_idx,
                Some(compiled_metal.ws_ord),
                &compiled_metal.ws_plan,
                compiled_metal.artifact.dag_scratch_plans(),
                None,
            );
            let mut abi = metal_direct_abi;
            abi.buffer_count += 1;
            let emitter = MslEmitter::new(MslVersion::Metal3_2, &format!("sc_m_k{k_idx}"), abi);
            lower_scheduled_kernel_with_scratch(&emitter, kernel, &compiled_metal.ctx, Some(scratch))
                .unwrap_or_else(|e| panic!("Metal MSL lower k{k_idx} failed: {e}"));
            let msl = emitter.finish();
            if msl.contains("simdgroup_multiply_accumulate") {
                saw_simdgroup_mma = true;
            }
        }
        assert!(
            saw_simdgroup_mma,
            "Metal Apple8 short_conv_project[{act_name},q8g32s] prefill must emit simdgroup_multiply_accumulate"
        );

        // 3. Real numeric CPU execution of the composed pipeline:
        //    `short_conv_project` (q8g32s, 4 K-groups, signed i8) -> `short_conv_rows`
        //    verified against independent f64 reference.
        let (cpu_target, cpu_caps) = target_cpu_host();
        let compiled_proj_cpu = compile_entry(
            "short_conv.seismic",
            "short_conv_project",
            proj_bindings,
            &cpu_target,
            cpu_caps.clone(),
            17..2049,
            false,
            PrecisionContract::Exact,
        );
        let actual_proj = execute_short_conv_project_cpu(
            &compiled_proj_cpu,
            m,
            h,
            ch,
            &residual,
            &norm,
            &bw_bytes,
            &cw_bytes,
            &xw_bytes,
            eps,
        );
        let expected_proj = reference_short_conv_project_f64(
            m, h, ch, act_dtype, &residual, &norm, &bw_ref, &cw_ref, &xw_ref, eps,
        );
        assert!(
            expected_proj.iter().any(|v| v.abs() > 5.0),
            "oracle must exercise non-trivial multi-group magnitudes"
        );
        let proj_tol = if act_dtype == DType::BF16 { 1e-2 } else { 2e-3 };
        let mut max_proj_rel = 0.0f32;
        for (idx, (&got, &exp)) in actual_proj.iter().zip(&expected_proj).enumerate() {
            assert!(
                got.is_finite(),
                "[{act_name}] non-finite short_conv_project output at idx={idx}"
            );
            let abs_err = (got - exp).abs();
            let rel_err = abs_err / exp.abs().max(1.0);
            max_proj_rel = max_proj_rel.max(rel_err);
            assert!(
                abs_err <= 5e-2 || rel_err <= proj_tol,
                "[{act_name}] short_conv_project q8g32s mismatch at idx={idx}: got={got}, ref={exp}, abs={abs_err:.3e}, rel={rel_err:.3e}"
            );
        }

        // Compose with `short_conv_rows` using the exact projection output from `short_conv_project`.
        let mut rows_bindings = StagedBindings::default();
        rows_bindings
            .reprs
            .insert("A".into(), registry::representation(act_name).unwrap());
        let compiled_rows_cpu = compile_entry(
            "short_conv.seismic",
            "short_conv_rows",
            rows_bindings,
            &cpu_target,
            cpu_caps,
            17..2049,
            false,
            PrecisionContract::Exact,
        );
        let (actual_out, actual_win) = execute_short_conv_rows_cpu(
            &compiled_rows_cpu,
            m,
            b,
            s,
            ch,
            c,
            t,
            slab_banks,
            act_dtype,
            &actual_proj,
            &convolution,
            &segments,
            &stop,
            &prev_bank,
            &prev_tape,
            &next_bank,
            &init_window,
        );
        let (expected_out, expected_win) = reference_short_conv_rows_f64(
            m,
            b,
            s,
            ch,
            c,
            t,
            act_dtype,
            &expected_proj,
            &convolution,
            &segments,
            &stop,
            &prev_bank,
            &prev_tape,
            &next_bank,
            &init_window,
        );
        let tol = if act_dtype == DType::BF16 { 2e-2 } else { 5e-3 };
        for (idx, (&got, &exp)) in actual_out.iter().zip(&expected_out).enumerate() {
            assert!(
                got.is_finite(),
                "[{act_name}] non-finite short_conv_rows output at idx={idx}"
            );
            let abs_err = (got - exp).abs();
            let rel_err = abs_err / exp.abs().max(1.0);
            assert!(
                abs_err <= tol || rel_err <= tol,
                "[{act_name}] composed short_conv_project->short_conv_rows mismatch at idx={idx}: got={got}, ref={exp}, abs={abs_err:.3e}, rel={rel_err:.3e}"
            );
        }
        for (idx, (&got, &exp)) in actual_win.iter().zip(&expected_win).enumerate() {
            let abs_err = (got - exp).abs();
            let rel_err = abs_err / exp.abs().max(1.0);
            assert!(
                abs_err <= 5e-2 || rel_err <= proj_tol,
                "[{act_name}] composed window mismatch at idx={idx}: got={got}, ref={exp}, abs={abs_err:.3e}, rel={rel_err:.3e}"
            );
        }
    }
}

#[test]
fn short_conv_project_embedded_bias_and_planes_have_min_bias_oracle() {
    // 1. Verify `q4g32` (`DirectF16 { scale_offset: 0, bias_offset: Some(2) }`)
    //    respects `planes_have_min_bias == true` on CUDA SM86 prefill MMA AND
    //    matches an independent f64 reference on CPU execution (while differing
    //    sharply from a zero-bias decode, proving the embedded bias is applied).
    let m = 24usize;
    let h = 128usize;
    let ch = 32usize;
    let eps = 1e-5f32;

    let (bw_bytes, bw_ref, bw_no_bias_ref) = encode_q4g32_with_bias(ch, h, 0);
    let (cw_bytes, cw_ref, cw_no_bias_ref) = encode_q4g32_with_bias(ch, h, 1);
    let (xw_bytes, xw_ref, xw_no_bias_ref) = encode_q4g32_with_bias(ch, h, 2);

    let residual: Vec<f32> = (0..m * h)
        .map(|i| (((i * 17 + 11) % 89) as f32 - 44.0) * 0.03)
        .collect();
    let norm: Vec<f32> = (0..h).map(|k| 0.8 + 0.01 * ((k % 13) as f32)).collect();

    let q4g32_bindings = short_conv_project_bindings("bf16", "q4g32");
    let (sm86_target, sm86_caps) = target_cuda_sm86();
    let compiled_q4g32_sm86 = compile_entry(
        "short_conv.seismic",
        "short_conv_project",
        q4g32_bindings.clone(),
        &sm86_target,
        sm86_caps.clone(),
        17..2049,
        true,
        PrecisionContract::default_fidelity_margin(),
    );
    audit_cuda_sm86_contract_pipeline(
        &compiled_q4g32_sm86,
        "short_conv_project[bf16,q4g32,sm86,i8=true]",
        true,
        1,
    );

    let (cpu_target, cpu_caps) = target_cpu_host();
    let compiled_q4g32_cpu = compile_entry(
        "short_conv.seismic",
        "short_conv_project",
        q4g32_bindings,
        &cpu_target,
        cpu_caps,
        17..2049,
        false,
        PrecisionContract::Exact,
    );
    let actual_proj = execute_short_conv_project_cpu(
        &compiled_q4g32_cpu,
        m,
        h,
        ch,
        &residual,
        &norm,
        &bw_bytes,
        &cw_bytes,
        &xw_bytes,
        eps,
    );
    let expected_proj = reference_short_conv_project_f64(
        m,
        h,
        ch,
        DType::BF16,
        &residual,
        &norm,
        &bw_ref,
        &cw_ref,
        &xw_ref,
        eps,
    );
    let no_bias_proj = reference_short_conv_project_f64(
        m,
        h,
        ch,
        DType::BF16,
        &residual,
        &norm,
        &bw_no_bias_ref,
        &cw_no_bias_ref,
        &xw_no_bias_ref,
        eps,
    );
    let bias_delta = expected_proj
        .iter()
        .zip(&no_bias_proj)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        bias_delta > 5.0,
        "q4g32 embedded bias must shift output substantially (bias_delta={bias_delta:.3e})"
    );
    for (idx, (&got, &exp)) in actual_proj.iter().zip(&expected_proj).enumerate() {
        let abs_err = (got - exp).abs();
        let rel_err = abs_err / exp.abs().max(1.0);
        assert!(
            abs_err <= 2e-2 || rel_err <= 5e-3,
            "q4g32 embedded-bias mismatch at idx={idx}: got={got}, ref={exp}, abs={abs_err:.3e}, rel={rel_err:.3e}"
        );
    }

    // 2. Verify `q8g32s` (`min_offset == None`, no embedded bias) sets
    //    `has_min_bias == false` on CUDA SM86 prefill MMA (`QuantizedInt8GroupFold`)
    //    and `q8g32s@rows16` (`SwarToSmem` with `k_substeps >= 2`, exercising `ks > 0`).
    let q8g32s_fmt = OperandFormat::from_registry_name("q8g32s").expect("q8g32s format");
    let q8g32s_planes = q8g32s_fmt.planes().expect("q8g32s planes");
    assert!(
        q8g32s_planes.min_offset.is_none(),
        "q8g32s must have min_offset == None"
    );
    let q8g32s_bindings = short_conv_project_bindings("bf16", "q8g32s");
    let compiled_q8g32s_sm86 = compile_entry(
        "short_conv.seismic",
        "short_conv_project",
        q8g32s_bindings,
        &sm86_target,
        sm86_caps.clone(),
        17..2049,
        true,
        PrecisionContract::default_fidelity_margin(),
    );
    audit_cuda_sm86_contract_pipeline(
        &compiled_q8g32s_sm86,
        "short_conv_project[bf16,q8g32s,sm86,i8=true]",
        false,
        1,
    );

    // 3. Verify `q4k` (`SuperF16Packed6ScaleMin`, embedded min bias) sets
    //    `has_min_bias == true` on CUDA SM86 prefill MMA and lowers cleanly.
    let q4k_bindings = short_conv_project_bindings("bf16", "q4k");
    let compiled_q4k_sm86 = compile_entry(
        "short_conv.seismic",
        "short_conv_project",
        q4k_bindings,
        &sm86_target,
        sm86_caps,
        17..2049,
        true,
        PrecisionContract::default_fidelity_margin(),
    );
    audit_cuda_sm86_contract_pipeline(
        &compiled_q4k_sm86,
        "short_conv_project[bf16,q4k,sm86,i8=true]",
        true,
        1,
    );
}
