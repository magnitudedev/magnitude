//! Host-portable ABI/floor tests + live Apple Metal & Vulkan 1.3 execution tests.
//!
//! Provenance invariant: zero `CARGO_MANIFEST_DIR` or source-tree filesystem reads.

#[path = "support/metal_vulkan.rs"]
mod support;

use std::collections::HashMap;

use seismic_codegen::lower::{lower_scheduled_kernel, LoweringContext};
use seismic_codegen::msl::{
    align_up_uma_page, check_uma_page_aligned, is_uma_page_aligned, MslEmitter, MslVersion,
    METAL_UMA_PAGE_ALIGN_BYTES,
};
use seismic_codegen::spirv::{SpirvEmitter, SpirvTarget, SPIRV_MAGIC, SPIRV_VERSION_1_6};
#[cfg(all(target_os = "macos", feature = "live-metal"))]
use support::{MetalBindArgs, MetalDirectRunner, MetalGraphDispatch, UmaPageAlignedBuffer};
#[cfg(feature = "live-vulkan")]
use support::vulkan_runner::VulkanGraphDispatch;
use seismic_codegen::DirectLaunchAbi;
#[cfg(feature = "live-vulkan")]
use support::{VulkanBuffer, VulkanDirectRunner};
use support::{
    apple_silicon_floor_spec, build_execution_report, pack_direct_launch_arg_words,
    verify_f32_parity, vulkan_floor_spec, BindArgs, CompileTiming, GuardedF32Buffer, LaunchPlan,
    PtxasStats, TrafficTotals, F32_SENTINEL_BITS,
};
mod linear;
use seismic_lang::precision::PrecisionContract;
use seismic_lang::registry::{self, dense};
use seismic_lang::types::DType;
use seismic_loop_ir::{RegionParam, SymExpr, TensorId};
#[cfg(any(all(target_os = "macos", feature = "live-metal"), feature = "live-vulkan"))]
use seismic_loop_ir::{
    Block, ControlScopeId, LoopProgram, RegionValue, StmtId, ValId, WorkDomainId, WorkDomainKind,
    WorkDomainRecord, WorkDomainStatus,
};
#[cfg(any(all(target_os = "macos", feature = "live-metal"), feature = "live-vulkan"))]
use seismic_operand::OperandFormat;
use seismic_operand::{
    BindRequirement, DeviceCapabilities, DeviceSpec, DialectVersionFloor,
    EmpiricalRateInterval, EmpiricalServiceRate, HardExecutionLimits, HardwareServiceKind,
    HostNode, MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency,
    MatrixScaleSupport, MemoryBackingKind, MemoryLevelSpec, OnChipHierarchySpec, PhysicalIdentity,
    RateUnits, StorageCapabilities, SubgroupContract, SubgroupOps,
    TimingBoundary,
};
#[cfg(any(all(target_os = "macos", feature = "live-metal"), feature = "live-vulkan"))]
use seismic_schedule::{
    DispatchGrid, ExecutionGap, ExecutionMapping, PlanBuilder, PlanOptimality, ResourceBudget,
    ResultEdge, ScheduledGraph, ScheduledNode, ScheduledNodeKind, ValueResidency,
};
use seismic_schedule::{
    BoundTensorView, CompiledArtifact, InvocationId, ScheduledKernel, StepNode,
    TensorTraffic,
};

// ============================================================================
// End-to-End Quantized Decode Pipeline (`LoopProgram` -> `inspect_program` ->
// `lower_scheduled_kernel`) — Zero Raw `SimtBuilder` Bypasses
// ============================================================================

/// Real quantized weight formats exercised through host-portable `inspect_program ->
/// lower_scheduled_kernel` ABI verification on both Metal and Vulkan.
const QUANTIZED_DECODE_ABI_FORMATS: [&str; 5] = [
    "gguf_q4_k",
    "gguf_q8_0",
    "gguf_nvfp4",
    "q4k@rows16",
    "nvfp4g16@rows16",
];

/// Real quantized weight formats exercised on live Metal & Vulkan GPUs.
#[cfg(any(all(target_os = "macos", feature = "live-metal"), feature = "live-vulkan"))]
const LIVE_QUANTIZED_DECODE_FORMATS: [&str; 5] = [
    "gguf_q4_k",
    "gguf_q8_0",
    "gguf_nvfp4",
    "q4k@rows16",
    "nvfp4g16@rows16",
];

/// IEEE-754 half-precision (`f16`) encoder for deterministic host test data.
#[cfg(any(all(target_os = "macos", feature = "live-metal"), feature = "live-vulkan"))]
fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 0 {
        return sign;
    }
    if exp == 0xFF {
        return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        return sign;
    }
    sign | ((new_exp as u16) << 10) | ((frac >> 13) as u16)
}

/// Exact IEEE-754 `f16` -> `f32` decoder for the independent reference oracle.
#[cfg(any(all(target_os = "macos", feature = "live-metal"), feature = "live-vulkan"))]
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = (bits >> 10) & 0x1F;
    let frac = u32::from(bits & 0x03FF);
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut f = frac;
        let mut e = -14i32;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03FF;
        let f32_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f32_exp | (f << 13));
    }
    if exp == 0x1F {
        return f32::from_bits(sign | 0x7F80_0000 | (frac << 13));
    }
    let f32_exp = ((i32::from(exp) - 15 + 127) as u32) << 23;
    f32::from_bits(sign | f32_exp | (frac << 13))
}

#[cfg(any(all(target_os = "macos", feature = "live-metal"), feature = "live-vulkan"))]
fn dense_prefill_context(m: usize, n: usize, k: usize, dtype: DType) -> LoweringContext {
    let [a, b, c] = [TensorId(0), TensorId(1), TensorId(2)];
    LoweringContext {
        abi: seismic_codegen::lower::AbiLayout {
            tensor_ordinals: HashMap::from([(a, 0), (b, 1), (c, 2)]),
            tensor_elem_bytes: HashMap::from([(a, 2), (b, 2), (c, 4)]),
            tensor_dtypes: HashMap::from([(a, dtype), (b, dtype), (c, DType::F32)]),
            m_extent: Some(m as u32),
            n_extent: Some(n as u32),
            k_extent: Some(k as u32),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn build_target_context(name: &str, max_threads: u32) -> DeviceSpec {
    build_target_device_spec(name, max_threads, vec![])
}

fn build_target_device_spec(
    name: &str,
    max_threads: u32,
    matrix_atoms: Vec<MatrixAtomSpec>,
) -> DeviceSpec {
    let exact = |v: f64, u: RateUnits| {
        EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
    };
    let vulkan = name.contains("vulkan") || name.contains("vk");
    let dialect_floor = if vulkan {
        DialectVersionFloor::VulkanSpirv {
            api_major: 1,
            api_minor: 3,
            spirv_major: 1,
            spirv_minor: 6,
        }
    } else if name.contains("metal4") {
        DialectVersionFloor::MetalMsl {
            gpu_family: 10,
            msl_major: 4,
            msl_minor: 0,
        }
    } else {
        DialectVersionFloor::MetalMsl {
            gpu_family: 9,
            msl_major: 3,
            msl_minor: 2,
        }
    };
    DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0xA9; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms,
            packed_dots: vec![],
            storage: StorageCapabilities {
                // The Vulkan baseline uses 64-bit direct-launch addresses,
                // integer unpacking and F16 activations.
                shader_int64: vulkan,
                shader_int16: vulkan,
                shader_int8: vulkan,
                shader_float16: vulkan,
                workgroup_16bit: true,
                ..StorageCapabilities::default()
            },
            float_controls: Default::default(),
            execution_mode_edges: vec![],
        },
        HardExecutionLimits {
            max_threads_per_cta: max_threads,
            max_local_size: [max_threads, max_threads, 64.min(max_threads)],
            residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                max_ctas_per_sm: 16,
                max_warps_per_sm: 32,
                max_regs_per_thread: 128,
                max_regs_per_sm: 32_768,
                reg_alloc_granularity: 8,
            }),
            max_smem_bytes_per_cta: 32 * 1024,
            max_static_smem_bytes_per_cta: 32 * 1024,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [65535, 65535, 65535],
            min_buffer_alignment_bytes: 256,
            supports_in_dispatch_host_poll: false,
            max_subgroups_per_cta: None,
        },
        dialect_floor,
        OnChipHierarchySpec {
            memory_levels: vec![
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Workgroup,
                    level_name: "workgroup".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: Some(64 * 1024),
                    effective_knee_bytes: Some(32 * 1024),
                    shared_pool_id: None,
                    sustained_bw: exact(3200.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(22.0, RateUnits::NsPerEvent),
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Dram,
                    level_name: "dram".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: None,
                    effective_knee_bytes: None,
                    shared_pool_id: None,
                    sustained_bw: exact(240.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(140.0, RateUnits::NsPerEvent),
                },
            ],
            shared_pools: vec![],
            service_rates: vec![
                EmpiricalServiceRate {
                    service: HardwareServiceKind::VectorCompute,
                    operation: "fp32_fma".into(),
                    timing_boundary: TimingBoundary::Device,
                    rate: exact(10_000.0, RateUnits::OpsPerNs),
                    intercept_ns: None,
                },
                EmpiricalServiceRate {
                    service: HardwareServiceKind::MatrixCompute,
                    operation: "mma".into(),
                    timing_boundary: TimingBoundary::Device,
                    rate: exact(20_000.0, RateUnits::OpsPerNs),
                    intercept_ns: None,
                },
            ],
            barrier_overhead_ns: exact(22.0, RateUnits::NsPerEvent),
            launch_overhead_ns: exact(3500.0, RateUnits::NsPerEvent),
            mode_edge_timings: vec![],
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..20).collect(),
        },
    )
    .expect("valid Metal/Vulkan DeviceSpec")
}

struct ScheduledQuantizedLinear {
    context: LoweringContext,
    weight_layout: seismic_operand::PhysicalAddressPlan,
    artifact: std::sync::Arc<CompiledArtifact>,
    kernel: ScheduledKernel,
    x_tid: TensorId,
    w_tid: TensorId,
    y_tid: TensorId,
}

fn schedule_quantized_linear(
    weight_fmt_name: &str,
    x_dtype: DType,
    target: &DeviceSpec,
    shape: [usize; 3],
) -> ScheduledQuantizedLinear {
    let w_repr = registry::representation(weight_fmt_name)
        .unwrap_or_else(|| panic!("unknown quantized representation `{weight_fmt_name}`"));
    let (artifact, program, mut context) = linear::inspect(
        dense(x_dtype), w_repr, PrecisionContract::default_fidelity_margin(), target, shape,
    );
    let kernels: Vec<&ScheduledKernel> = artifact
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();
    assert_eq!(
        kernels.len(),
        1,
        "quantized_linear({weight_fmt_name}) must schedule as a single kernel, got {}",
        kernels.len()
    );
    let param_tids: Vec<TensorId> = program
        .params
        .iter()
        .filter_map(|p| match *p {
            RegionParam::Tensor(tid) => Some(tid),
            RegionParam::Scalar(..) => None,
        })
        .collect();
    let [x_tid, w_tid, y_tid] = [param_tids[0], param_tids[1], param_tids[2]];
    let kernel = kernels[0].clone();
    // These direct-launch experiments compile for one static shape. Only
    // constant dimensions may be specialized out of the inspected word ABI.
    for &(tensor, axis) in context.abi.extent_params.keys() {
        assert!(matches!(context.abi.tensor_extents[&tensor][axis], SymExpr::Const(_)));
    }
    context.abi.extent_params.clear();
    let weight_layout = seismic_operand::PhysicalAddressPlan::from_format(
        &context.abi.tensor_formats[&w_tid],
    ).expect("fixture weight layout");
    ScheduledQuantizedLinear {
        context,
        weight_layout,
        artifact,
        kernel,
        x_tid,
        w_tid,
        y_tid,
    }
}

impl ScheduledQuantizedLinear {
    fn lowering_context(&self) -> LoweringContext {
        // Match the W, X, Y binding order of the decode runners. Keep the
        // physical layout and precision from inspection for both emitters.
        let mut ctx = self.context.clone();
        ctx.abi.tensor_ordinals.insert(self.w_tid, 0);
        ctx.abi.tensor_ordinals.insert(self.x_tid, 1);
        ctx.abi.tensor_ordinals.insert(self.y_tid, 2);
        ctx
    }

    fn bound_views(
        &self,
        m: usize,
        n: usize,
        k: usize,
        uma_page_aligned: bool,
        nvfp4_bit7_clear: bool,
    ) -> Vec<BoundTensorView> {
        // These fixtures upload tightly packed rows without pitch or slicing.
        let mut x_proofs = vec![BindRequirement::ContiguousLayout];
        let mut w_proofs = vec![BindRequirement::ContiguousLayout];
        let mut y_proofs = vec![BindRequirement::ContiguousLayout];
        // The selected alternative can require aligned loads on any plane.
        // Prove the actual row pitches of the F16, packed and F32 uploads.
        let weight_stride = self.weight_layout.geometry().eval_row_stride_bytes(k as u64)
            .expect("fixture weight row stride");
        for req in self.artifact.bind_requirements() {
            if let BindRequirement::AlignedStride { plane_index, align_bytes } = req.requirement {
                let align = u64::from(align_bytes);
                assert!(align > 0 && usize::from(plane_index) < self.weight_layout.plane_count());
                assert_eq!(weight_stride % align, 0);
                if plane_index == 0 {
                    assert_eq!(2 * k as u64 % align, 0);
                    assert_eq!(4 * n as u64 % align, 0);
                }
                let proofs = if req.tensor == self.x_tid {
                    &mut x_proofs
                } else if req.tensor == self.w_tid {
                    &mut w_proofs
                } else {
                    assert_eq!(req.tensor, self.y_tid);
                    &mut y_proofs
                };
                proofs.push(req.requirement.clone());
            }
        }
        if uma_page_aligned {
            x_proofs.push(BindRequirement::AlignedPageBytes(16_384));
            w_proofs.push(BindRequirement::AlignedPageBytes(16_384));
            y_proofs.push(BindRequirement::AlignedPageBytes(16_384));
        }
        if nvfp4_bit7_clear {
            w_proofs.push(BindRequirement::NvFp4ScaleBit7Clear);
        }
        vec![
            BoundTensorView {
                tensor: self.x_tid,
                live_extents: vec![m as u64, k as u64],
                generation: 1,
                verified_proofs: x_proofs,
            },
            BoundTensorView {
                tensor: self.w_tid,
                live_extents: vec![n as u64, k as u64],
                generation: 1,
                verified_proofs: w_proofs,
            },
            BoundTensorView {
                tensor: self.y_tid,
                live_extents: vec![m as u64, n as u64],
                generation: 1,
                verified_proofs: y_proofs,
            },
        ]
    }
}

#[cfg(any(all(target_os = "macos", feature = "live-metal"), feature = "live-vulkan"))]
#[derive(Clone, Copy, Debug)]
struct ColdProjectionSpec {
    name: &'static str,
    k: usize,
    n: usize,
}

/// 5-projection cold-weight decode layer (255.85M weights -> 143.9 MB at Q4K/NVFP4,
/// 271.8 MB at Q8_0), exceeding both Apple M4 Pro/Max SLC and AMD V710 64 MiB Infinity Cache.
#[cfg(any(all(target_os = "macos", feature = "live-metal"), feature = "live-vulkan"))]
const COLD_DECODE_PROJECTIONS: [ColdProjectionSpec; 5] = [
    ColdProjectionSpec {
        name: "cold_qkv_proj",
        k: 4096,
        n: 6144,
    },
    ColdProjectionSpec {
        name: "cold_o_proj",
        k: 4096,
        n: 4096,
    },
    ColdProjectionSpec {
        name: "cold_gate_proj",
        k: 4096,
        n: 17408,
    },
    ColdProjectionSpec {
        name: "cold_up_proj",
        k: 4096,
        n: 17408,
    },
    ColdProjectionSpec {
        name: "cold_down_proj",
        k: 17408,
        n: 4096,
    },
];

/// Deterministic dyadic FP16 activations `[1, K]` and their exact F32 reference values.
#[cfg(any(all(target_os = "macos", feature = "live-metal"), feature = "live-vulkan"))]
fn build_f16_activations(k: usize) -> (Vec<u16>, Vec<f32>) {
    const VALS: [f32; 5] = [-0.125, -0.0625, 0.0, 0.0625, 0.125];
    let mut x_f16 = Vec::with_capacity(k);
    let mut x_f32 = Vec::with_capacity(k);
    for idx in 0..k {
        let h = f32_to_f16_bits(VALS[(idx * 7 + 3) % VALS.len()]);
        x_f16.push(h);
        x_f32.push(f16_bits_to_f32(h));
    }
    (x_f16, x_f32)
}

/// Build deterministic quantized weight bytes for any real format
/// (`gguf_q4_k`, `gguf_q8_0`, `gguf_nvfp4`, `q4k@rows16`, `nvfp4g16@rows16`)
/// and its independent host F32 reference oracle via `OperandFormat::decode_stored_from_planes`.
///
/// Uses a 16-row pool so 144-272 MB cold-weight fixtures assemble in milliseconds while
/// guaranteeing finite scales (zero NaN/Inf) and `NvFp4ScaleBit7Clear` (every byte < 0x80).
#[cfg(any(all(target_os = "macos", feature = "live-metal"), feature = "live-vulkan"))]
fn build_quantized_decode_fixture(
    fmt_name: &str,
    n: usize,
    k: usize,
    x_f32: &[f32],
    seed: u64,
) -> (Vec<u8>, Vec<f32>) {
    const POOL_ROWS: usize = 16;
    assert_eq!(x_f32.len(), k);

    let canonical_name = match fmt_name {
        "q4k@rows16" => "gguf_q4_k",
        "nvfp4g16@rows16" => "gguf_nvfp4",
        other => other,
    };
    let canonical_fmt = OperandFormat::from_registry_name(canonical_name)
        .unwrap_or_else(|e| panic!("unknown canonical format `{canonical_name}`: {e}"));
    let bpe = canonical_fmt.elems_per_block() as usize;
    let bpb = canonical_fmt.bytes_per_block() as usize;
    assert_eq!(
        k % bpe,
        0,
        "K={k} must be a multiple of elems_per_block={bpe} for `{canonical_name}`"
    );
    let row_bytes = (k / bpe) * bpb;

    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15u64;
    let mut next_byte = || -> u8 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 56) as u8
    };
    let mut pool_bytes = vec![0u8; POOL_ROWS * row_bytes];
    for (i, byte) in pool_bytes.iter_mut().enumerate() {
        let v = next_byte();
        // Safe finite subset: bit 7 always clear (satisfies NvFp4ScaleBit7Clear),
        // F16 high bytes in 0x20..0x3B (small finite scales, zero NaN/Inf).
        *byte = if i % 2 == 1 {
            (v & 0x3B) | 0x20
        } else {
            v & 0x7E
        };
    }

    let mut pool_decoded = vec![0.0f32; POOL_ROWS * k];
    canonical_fmt
        .decode_stored_from_planes(&[POOL_ROWS as u64, k as u64], &pool_bytes, &mut pool_decoded)
        .unwrap_or_else(|e| panic!("decode_stored_from_planes `{canonical_name}`: {e}"));
    assert!(
        pool_decoded.iter().all(|v| v.is_finite()),
        "non-finite decoded weight in `{canonical_name}`"
    );

    let mut pool_dots = [0.0f32; POOL_ROWS];
    for pr in 0..POOL_ROWS {
        let mut acc = 0.0f64;
        let row_w = &pool_decoded[pr * k..(pr + 1) * k];
        for kk in 0..k {
            acc += f64::from(row_w[kk]) * f64::from(x_f32[kk]);
        }
        pool_dots[pr] = acc as f32;
    }

    let mut canonical_w = vec![0u8; n * row_bytes];
    let mut ref_y = vec![0.0f32; n];
    for row in 0..n {
        let pr = (row * 7 + (seed as usize) * 3) % POOL_ROWS;
        canonical_w[row * row_bytes..(row + 1) * row_bytes]
            .copy_from_slice(&pool_bytes[pr * row_bytes..(pr + 1) * row_bytes]);
        ref_y[row] = pool_dots[pr];
    }

    let w_bytes = match fmt_name {
        "q4k@rows16" | "nvfp4g16@rows16" => {
            let src_repr = registry::representation(canonical_name)
                .unwrap_or_else(|| panic!("unknown source repr `{canonical_name}`"));
            let dst_repr = registry::representation(fmt_name)
                .unwrap_or_else(|| panic!("unknown dest repr `{fmt_name}`"));
            let conv = registry::representation_conversion(src_repr, dst_repr)
                .unwrap_or_else(|| panic!("missing conversion `{canonical_name}` -> `{fmt_name}`"));
            seismic_lang::interp::repack(conv.id, &[n, k], &canonical_w)
                .unwrap_or_else(|| panic!("repack `{canonical_name}` -> `{fmt_name}`"))
        }
        _ => canonical_w,
    };

    (w_bytes, ref_y)
}

// ============================================================================
// Host-Portable Tests (Run on Every Platform Without a Live GPU)
// ============================================================================

#[test]
fn host_msl_and_spirv_quantized_decode_lowering_and_abi() {
    let m = 1usize;
    let n = 2048usize;
    let k = 4096usize;
    let metal_target = build_target_context("metal3.2", 1024);
    let vk_target = build_target_context("vulkan1.3", 1024);

    assert_eq!(METAL_UMA_PAGE_ALIGN_BYTES, 16_384);
    assert_eq!(align_up_uma_page(1), 16_384);
    assert_eq!(align_up_uma_page(16_384), 16_384);
    assert_eq!(align_up_uma_page(16_385), 32_768);
    assert!(is_uma_page_aligned(32_768));
    assert!(check_uma_page_aligned(0x10000, 16_384).is_ok());
    assert!(check_uma_page_aligned(0x10004, 16_384).is_err());

    for fmt_name in QUANTIZED_DECODE_ABI_FORMATS {
        let entry_name = format!(
            "sched_{}_decode",
            fmt_name.replace('@', "_")
        );
        let is_nvfp4 = fmt_name.contains("nvfp4");

        // 1. Metal 3.2: LoopProgram -> inspect_program -> lower_scheduled_kernel(&MslEmitter)
        let sched_m = schedule_quantized_linear(fmt_name, DType::F16, &metal_target, [m, n, k]);
        let bound_m = sched_m
            .artifact
            .bind(InvocationId(1), sched_m.bound_views(m, n, k, true, is_nvfp4))
            .unwrap_or_else(|e| panic!("bind Metal `{fmt_name}`: {e}"));
        let plan_m = LaunchPlan::from_scheduled_kernel(&sched_m.kernel, &bound_m, &HashMap::new(), None)
            .unwrap_or_else(|e| panic!("Metal LaunchPlan `{fmt_name}`: {e}"));
        assert!(plan_m.grid[0] > 0 && plan_m.block[0] >= 32);

        let ctx_m = sched_m.lowering_context();
        let msl_emitter = MslEmitter::new(MslVersion::Metal3_2, &entry_name, ctx_m.direct_launch_abi());
        lower_scheduled_kernel(&msl_emitter, &sched_m.kernel, &ctx_m)
            .unwrap_or_else(|e| panic!("MSL lower_scheduled_kernel `{fmt_name}`: {e}"));
        let msl = msl_emitter.finish();
        assert!(
            !msl.contains("air.") && !msl.contains("__metal_simdgroup_async_copy_2d"),
            "emitted MSL for `{fmt_name}` must never contain undocumented air.* intrinsics"
        );
        assert_eq!(msl_emitter.abi(), DirectLaunchAbi::new(3, 0));
        assert!(
            msl.contains(&format!("kernel void {entry_name}("))
                && msl.contains("buf_0 [[buffer(0)]]")
                && msl.contains("buf_1 [[buffer(1)]]")
                && msl.contains("buf_2 [[buffer(2)]]"),
            "unexpected MSL DirectLaunchAbi header for `{fmt_name}`:\n{msl}"
        );

        // 2. Vulkan 1.3: LoopProgram -> inspect_program -> lower_scheduled_kernel(&SpirvEmitter)
        let sched_v = schedule_quantized_linear(fmt_name, DType::F16, &vk_target, [m, n, k]);
        let bound_v = sched_v
            .artifact
            .bind(InvocationId(2), sched_v.bound_views(m, n, k, false, is_nvfp4))
            .unwrap_or_else(|e| panic!("bind Vulkan `{fmt_name}`: {e}"));
        let plan_v = LaunchPlan::from_scheduled_kernel(&sched_v.kernel, &bound_v, &HashMap::new(), None)
            .unwrap_or_else(|e| panic!("Vulkan LaunchPlan `{fmt_name}`: {e}"));
        assert!(plan_v.grid[0] > 0 && plan_v.block[0] >= 32);

        let ctx_v = sched_v.lowering_context();
        let spv_emitter =
            SpirvEmitter::new(SpirvTarget::vulkan_1_3(), &entry_name, ctx_v.direct_launch_abi());
        lower_scheduled_kernel(&spv_emitter, &sched_v.kernel, &ctx_v)
            .unwrap_or_else(|e| panic!("SPIR-V lower_scheduled_kernel `{fmt_name}`: {e}"));
        let module = spv_emitter.finish();

        assert_eq!(module.words[0], SPIRV_MAGIC);
        assert_eq!(module.words[1], SPIRV_VERSION_1_6);
        assert_eq!(module.entry_point, entry_name);
        assert_eq!(module.local_size, plan_v.block);
        assert_eq!(module.subgroup_mode.required_width(), Some(32));
        assert_eq!(module.push_constant_bytes, 16);
        assert_eq!(module.abi, DirectLaunchAbi::new(3, 0));

        let bind = unsafe {
            BindArgs::new()
                .with_raw_buffer(0, 0x0000_7000_0000_1000)
                .with_raw_buffer(1, 0x0000_7000_0000_2000)
                .with_raw_buffer(2, 0x0000_7000_0000_3000)
        };
        let words = pack_direct_launch_arg_words(&bind, module.abi, &module.entry_point)
            .unwrap_or_else(|e| panic!("pack Vulkan DirectLaunchAbi args `{fmt_name}`: {e}"));
        assert_eq!(
            words,
            vec![
                0x0000_7000_0000_1000,
                0x0000_7000_0000_2000,
                0x0000_7000_0000_3000,
                0,
            ]
        );
    }
}

#[test]
fn host_metal_and_vulkan_floor_ledger_accounting() {
    let n = 2048usize;
    let k = 4096usize;
    let w_bytes = (n * (k / 256) * 144) as u64;
    let x_bytes = (k * 2) as u64;
    let y_bytes = (n * 4) as u64;
    let traffic = TrafficTotals::from_per_tensor(vec![
        TensorTraffic {
            tensor: TensorId(0),
            read_bytes: x_bytes,
            write_bytes: 0,
        },
        TensorTraffic {
            tensor: TensorId(1),
            read_bytes: w_bytes,
            write_bytes: 0,
        },
        TensorTraffic {
            tensor: TensorId(2),
            read_bytes: 0,
            write_bytes: y_bytes,
        },
    ]);
    let flops = (2 * n * k) as u64;

    // Metal M4 floor ledger via real `inspect_program`.
    let sched_m = schedule_quantized_linear(
        "gguf_q4_k",
        DType::F16,
        &build_target_context("metal3.2", 1024),
        [1, n, k],
    );
    let bound_m = sched_m
        .artifact
        .bind(InvocationId(1), sched_m.bound_views(1, n, k, true, false))
        .expect("bind Metal");
    let m4_spec = apple_silicon_floor_spec("Apple M4 Max");
    assert!(m4_spec.peak_hbm_gb_s.is_none());

    let compile = CompileTiming {
        ptx_emit_ns: 250_000.0,
        ptxas_ns: 12_000_000.0,
        module_load_ns: 1_500_000.0,
    };
    let observed_gpu_ns = 10_000.0; // 10 us
    let report = build_execution_report(
        &bound_m,
        m4_spec,
        traffic.clone(),
        flops,
        observed_gpu_ns,
        PtxasStats::default(),
        compile,
        0,
        0,
    );
    assert_eq!(report.receipt.observed_wall_ns(), Some(observed_gpu_ns));
    assert!(report.ledger.achieved_gb_s > 400.0);
    assert!(report.compile.total_compile_ns() > 13_000_000.0);

    // Vulkan V710 floor ledger via real `inspect_program`.
    let sched_v = schedule_quantized_linear(
        "gguf_q4_k",
        DType::F16,
        &build_target_context("vulkan1.3", 1024),
        [1, n, k],
    );
    let bound_v = sched_v
        .artifact
        .bind(InvocationId(2), sched_v.bound_views(1, n, k, false, false))
        .expect("bind Vulkan");
    let v710_spec = vulkan_floor_spec("AMD Radeon Pro V710");
    assert!(v710_spec.peak_hbm_gb_s.is_none());
    let vk_report = build_execution_report(
        &bound_v,
        v710_spec,
        traffic,
        flops,
        12_000.0,
        PtxasStats::default(),
        compile,
        0,
        0,
    );
    assert_eq!(vk_report.receipt.observed_wall_ns(), Some(12_000.0));
    assert!(vk_report.ledger.achieved_gb_s > 300.0);

    // Verify guarded sentinel helper independently.
    let guarded = GuardedF32Buffer::new(4, 16);
    assert_eq!(guarded.data[0].to_bits(), F32_SENTINEL_BITS);
    assert_eq!(guarded.data[guarded.data.len() - 1].to_bits(), F32_SENTINEL_BITS);
    let payload = guarded.verify_and_payload(&guarded.data).expect("valid sentinels");
    verify_f32_parity(payload, &[0.0; 4], 0.0, 0.0).expect("zero parity");
}

#[test]
fn host_msl_and_spirv_scheduled_kernel_lowering() {
    let inspect = |target: &DeviceSpec| {
        linear::inspect(
            dense(DType::F32), dense(DType::F32), PrecisionContract::default_fidelity_margin(), target, [1, 64, 128],
        )
    };
    let (metal_art, _, metal_ctx) = inspect(&build_target_context("metal3.2", 1024));
    let (vk_art, _, vk_ctx) = inspect(&build_target_context("vulkan1.3", 1024));
    let ctx = metal_ctx;
    for (idx, step) in metal_art.step_graph().nodes().iter().enumerate() {
        if let StepNode::Kernel(kernel) = step {
            let name = format!("linear_sched_metal_{idx}");
            let msl_emitter = MslEmitter::new(MslVersion::Metal3_2, &name, ctx.direct_launch_abi());
            lower_scheduled_kernel(&msl_emitter, kernel, &ctx).expect("MSL scheduled lowering");
            let msl = msl_emitter.finish();
            assert!(msl.contains(&format!("kernel void {name}(")));
        }
    }
    let ctx = vk_ctx;
    for (idx, step) in vk_art.step_graph().nodes().iter().enumerate() {
        if let StepNode::Kernel(kernel) = step {
            let name = format!("linear_sched_vk_{idx}");
            let spv_emitter =
                SpirvEmitter::new(SpirvTarget::vulkan_1_3(), &name, ctx.direct_launch_abi());
            lower_scheduled_kernel(&spv_emitter, kernel, &ctx).expect("SPIR-V scheduled lowering");
            let spv = spv_emitter.finish();
            assert_eq!(spv.words[0], SPIRV_MAGIC);
            assert_eq!(spv.entry_point, name);
        }
    }
}

// ============================================================================
// Live Apple Metal GPU Tests (macOS + `--features live-metal`)
// ============================================================================

#[cfg(all(target_os = "macos", feature = "live-metal"))]
#[test]
fn live_metal_quantized_decode_parity_and_floor() {
    use std::time::Instant;

    let runner = MetalDirectRunner::open().expect("open live Apple Metal device");
    let info = runner.device_info();
    assert!(info.has_unified_memory, "Apple Silicon must report UMA");

    let floor_spec = runner
        .probe_live_hardware_floor()
        .expect("probe live Metal DRAM bandwidth ceiling");
    let dram_gb_s = floor_spec.peak_hbm_gb_s.expect("measured DRAM GB/s");

    let m = 1usize;
    let n = 2048usize;
    let k = 4096usize;
    let (x_f16, x_f32) = build_f16_activations(k);
    let x_buf = runner.upload_uma_slice(&x_f16).expect("upload X_f16 UMA");
    assert!(is_uma_page_aligned(x_buf.addr()));

    let metal_target = build_target_context("metal3.2", 1024);

    for (fmt_idx, &fmt_name) in LIVE_QUANTIZED_DECODE_FORMATS.iter().enumerate() {
        let is_nvfp4 = fmt_name.contains("nvfp4");
        let (w_bytes, expected) =
            build_quantized_decode_fixture(fmt_name, n, k, &x_f32, 100 + fmt_idx as u64);
        let w_buf = runner
            .upload_uma_slice(&w_bytes)
            .unwrap_or_else(|e| panic!("upload `{fmt_name}` W UMA: {e}"));
        let guarded = GuardedF32Buffer::new(n, 64);
        let y_buf = runner
            .upload_uma_slice(&guarded.data)
            .expect("upload guarded Y UMA");
        assert!(is_uma_page_aligned(w_buf.addr()));
        assert!(is_uma_page_aligned(y_buf.addr()));

        // End-to-end compilation: LoopProgram -> inspect_program -> lower_scheduled_kernel.
        let t_emit = Instant::now();
        let sched = schedule_quantized_linear(fmt_name, DType::F16, &metal_target, [m, n, k]);
        let bound = sched
            .artifact
            .bind(
                InvocationId(100 + fmt_idx as u64),
                sched.bound_views(m, n, k, true, is_nvfp4),
            )
            .unwrap_or_else(|e| panic!("bind Metal `{fmt_name}`: {e}"));
        let plan = LaunchPlan::from_scheduled_kernel(&sched.kernel, &bound, &HashMap::new(), None)
            .unwrap_or_else(|e| panic!("LaunchPlan `{fmt_name}`: {e}"));
        let ctx = sched.lowering_context();
        let entry_name = format!("metal_e2e_{}", fmt_name.replace('@', "_"));
        let abi = ctx.direct_launch_abi();
        let emitter = MslEmitter::new(MslVersion::Metal3_2, &entry_name, abi);
        lower_scheduled_kernel(&emitter, &sched.kernel, &ctx)
            .unwrap_or_else(|e| panic!("lower_scheduled_kernel Metal `{fmt_name}`: {e}"));
        let msl = emitter.finish();
        let emit_ns = t_emit.elapsed().as_secs_f64() * 1e9;

        let (loaded, compile_timing) = runner
            .compile_msl(&entry_name, &msl, abi, emit_ns, MslVersion::Metal3_2)
            .unwrap_or_else(|e| panic!("compile_msl `{fmt_name}`: {e}\n--- msl ---\n{msl}"));

        let args = MetalBindArgs::new()
            .with_buffer(0, &w_buf)
            .with_buffer(1, &x_buf)
            .with_buffer_offset(2, &y_buf, guarded.payload_byte_offset() as usize);

        let gpu_ns = runner
            .dispatch_timed(&loaded, &plan, &args, 5, 50)
            .unwrap_or_else(|e| panic!("dispatch Metal `{fmt_name}`: {e}"));
        assert!(gpu_ns > 0.0, "GPUStartTime/GPUEndTime must be positive");

        let downloaded: Vec<f32> = y_buf
            .read_vec(guarded.total_elems())
            .expect("read guarded UMA output");
        let payload = guarded
            .verify_and_payload(&downloaded)
            .unwrap_or_else(|e| panic!("Metal `{fmt_name}` sentinels corrupted: {e}"));
        let max_abs_err = verify_f32_parity(payload, &expected, 2e-2, 1e-3)
            .unwrap_or_else(|e| panic!("Metal `{fmt_name}` parity mismatch: {e}"));

        // Verify a 2-dispatch dependent Metal graph with barrier on the first format.
        if fmt_idx == 0 {
            let ops = [
                MetalGraphDispatch {
                    kernel: &loaded,
                    plan: &plan,
                    args: &args,
                    barrier_before: false,
                },
                MetalGraphDispatch {
                    kernel: &loaded,
                    plan: &plan,
                    args: &args,
                    barrier_before: true,
                },
            ];
            let graph_gpu_ns = runner
                .dispatch_graph_timed(&ops, 2, 10)
                .expect("dispatch 2-op concurrent Metal graph with barrier");
            assert!(graph_gpu_ns > 0.0);
        }

        let traffic = TrafficTotals::from_per_tensor(vec![
            TensorTraffic {
                tensor: sched.x_tid,
                read_bytes: (k * 2) as u64,
                write_bytes: 0,
            },
            TensorTraffic {
                tensor: sched.w_tid,
                read_bytes: w_bytes.len() as u64,
                write_bytes: 0,
            },
            TensorTraffic {
                tensor: sched.y_tid,
                read_bytes: 0,
                write_bytes: (n * 4) as u64,
            },
        ]);
        let flops = (2 * n * k) as u64;
        let report = build_execution_report(
            &bound,
            floor_spec.clone(),
            traffic,
            flops,
            gpu_ns,
            PtxasStats::default(),
            compile_timing,
            0,
            0,
        );
        let pct_floor = 100.0 * report.ledger.achieved_gb_s / dram_gb_s;
        assert_eq!(report.receipt.observed_wall_ns(), Some(gpu_ns));
        println!(
            "[LIVE METAL E2E] device={} | fmt={fmt_name:<15} | shape=({n}x{k}) | grid={:?} block={:?} | gpu={:.2} us | bw={:.2} GB/s ({:.1}% of {:.1} GB/s floor) | gap={:?} | max_err={max_abs_err:.2e} | sentinels=OK | compile={:.2} ms",
            info.name,
            plan.grid,
            plan.block,
            gpu_ns / 1e3,
            report.ledger.achieved_gb_s,
            pct_floor,
            dram_gb_s,
            report.ledger.gap,
            report.compile.total_compile_ns() / 1e6,
        );
    }
}

#[cfg(all(target_os = "macos", feature = "live-metal"))]
#[test]
fn live_metal_five_projection_cold_decode_floor() {
    use std::time::Instant;

    let runner = MetalDirectRunner::open().expect("open live Apple Metal device");
    let info = runner.device_info();
    assert!(info.has_unified_memory, "Apple Silicon must report UMA");

    // 1. Live 256 MiB DRAM bandwidth probe + FP16 FMA compute probe + null-dispatch launch floor.
    let floor_spec = runner
        .probe_live_hardware_floor()
        .expect("probe live Metal DRAM bandwidth, compute ceiling, and launch floor");
    let dram_gb_s = floor_spec.peak_hbm_gb_s.expect("measured DRAM GB/s");
    let compute_tflops = floor_spec
        .peak_compute_tflops
        .expect("measured FP16 compute TFLOP/s");
    let launch_floor_ns = floor_spec.launch_floor_ns.expect("measured launch floor ns");

    // 2. Shared F16 activations for K=4096 and K=17408.
    let (x_4096_f16, x_4096_f32) = build_f16_activations(4096);
    let (x_17408_f16, x_17408_f32) = build_f16_activations(17408);
    let x_4096_buf = runner
        .upload_uma_slice(&x_4096_f16)
        .expect("upload x_4096 UMA");
    let x_17408_buf = runner
        .upload_uma_slice(&x_17408_f16)
        .expect("upload x_17408 UMA");
    assert!(is_uma_page_aligned(x_4096_buf.addr()));
    assert!(is_uma_page_aligned(x_17408_buf.addr()));

    let metal_target = build_target_context("metal3.2", 1024);

    // 3. Measure honest end-to-end `inspect_program -> lower_scheduled_kernel` across
    //    all 5 cold-weight projections (>= 143.9 MB weights, exceeding Apple SLC) for
    //    every real quantized format.
    for (fmt_idx, &fmt_name) in LIVE_QUANTIZED_DECODE_FORMATS.iter().enumerate() {
        let is_nvfp4 = fmt_name.contains("nvfp4");

        struct PreparedMetalProj {
            schedule: ScheduledQuantizedLinear,
            spec: ColdProjectionSpec,
            loaded: support::MetalLoadedKernel,
            plan: LaunchPlan,
            w_buf: UmaPageAlignedBuffer,
            y_buf: UmaPageAlignedBuffer,
            guarded_y: GuardedF32Buffer,
            ref_y: Vec<f32>,
            weight_bytes: usize,
        }

        let mut prepared = Vec::with_capacity(COLD_DECODE_PROJECTIONS.len());
        let mut total_compile = CompileTiming::default();

        for (pidx, &proj) in COLD_DECODE_PROJECTIONS.iter().enumerate() {
            let x_f32 = if proj.k == 4096 {
                x_4096_f32.as_slice()
            } else {
                x_17408_f32.as_slice()
            };
            let (w_bytes, ref_y) = build_quantized_decode_fixture(
                fmt_name,
                proj.n,
                proj.k,
                x_f32,
                (fmt_idx as u64 + 1) * 100 + pidx as u64,
            );
            let weight_bytes = w_bytes.len();
            let w_buf = runner
                .upload_uma_slice(&w_bytes)
                .unwrap_or_else(|e| panic!("upload `{fmt_name}/{}` W UMA: {e}", proj.name));
            let guarded_y = GuardedF32Buffer::new(proj.n, 64);
            let y_buf = runner
                .upload_uma_slice(&guarded_y.data)
                .unwrap_or_else(|e| panic!("upload `{fmt_name}/{}` Y UMA: {e}", proj.name));
            assert!(is_uma_page_aligned(w_buf.addr()));
            assert!(is_uma_page_aligned(y_buf.addr()));

            let sched = schedule_quantized_linear(fmt_name, DType::F16, &metal_target, [1, proj.n, proj.k]);
            let bound = sched
                .artifact
                .bind(
                    InvocationId(1000 + (fmt_idx * 10 + pidx) as u64),
                    sched.bound_views(1, proj.n, proj.k, true, is_nvfp4),
                )
                .unwrap_or_else(|e| panic!("bind `{fmt_name}/{}`: {e}", proj.name));
            let plan = LaunchPlan::from_scheduled_kernel(&sched.kernel, &bound, &HashMap::new(), None)
                .unwrap_or_else(|e| panic!("LaunchPlan `{fmt_name}/{}`: {e}", proj.name));

            let t_emit = Instant::now();
            let ctx = sched.lowering_context();
            let entry_name = format!(
                "metal_cold_{}_{}",
                fmt_name.replace('@', "_"),
                proj.name
            );
            let abi = ctx.direct_launch_abi();
            let emitter = MslEmitter::new(MslVersion::Metal3_2, &entry_name, abi);
            lower_scheduled_kernel(&emitter, &sched.kernel, &ctx)
                .unwrap_or_else(|e| panic!("lower `{fmt_name}/{}`: {e}", proj.name));
            let msl = emitter.finish();
            let emit_ns = t_emit.elapsed().as_secs_f64() * 1e9;
            let (loaded, compile) = runner
                .compile_msl(&entry_name, &msl, abi, emit_ns, MslVersion::Metal3_2)
                .unwrap_or_else(|e| panic!("compile_msl `{fmt_name}/{}`: {e}", proj.name));
            total_compile.ptx_emit_ns += compile.ptx_emit_ns;
            total_compile.ptxas_ns += compile.ptxas_ns;
            total_compile.module_load_ns += compile.module_load_ns;

            prepared.push(PreparedMetalProj {
                schedule: sched,
                spec: proj,
                loaded,
                plan,
                w_buf,
                y_buf,
                guarded_y,
                ref_y,
                weight_bytes,
            });
        }

        let bind_args: Vec<MetalBindArgs<'_>> = prepared
            .iter()
            .map(|p| {
                let x_buf = if p.spec.k == 4096 {
                    &x_4096_buf
                } else {
                    &x_17408_buf
                };
                MetalBindArgs::new()
                    .with_buffer(0, &p.w_buf)
                    .with_buffer(1, x_buf)
                    .with_buffer_offset(2, &p.y_buf, p.guarded_y.payload_byte_offset() as usize)
            })
            .collect();
        let ops: Vec<MetalGraphDispatch<'_>> = prepared
            .iter()
            .zip(bind_args.iter())
            .enumerate()
            .map(|(idx, (p, args))| MetalGraphDispatch {
                kernel: &p.loaded,
                plan: &p.plan,
                args,
                barrier_before: idx > 0,
            })
            .collect();

        let gpu_ns = runner
            .dispatch_graph_timed(&ops, 3, 15)
            .unwrap_or_else(|e| panic!("dispatch 5-proj cold Metal `{fmt_name}`: {e}"));
        assert!(gpu_ns > 0.0 && gpu_ns.is_finite());

        let mut worst_err: f32 = 0.0;
        let mut total_weight_bytes: u64 = 0;
        let mut total_act_bytes: u64 = 0;
        let mut total_out_bytes: u64 = 0;
        let mut total_flops: u64 = 0;

        for p in &prepared {
            let downloaded: Vec<f32> = p
                .y_buf
                .read_vec(p.guarded_y.total_elems())
                .unwrap_or_else(|e| panic!("read `{fmt_name}/{}` Y UMA: {e}", p.spec.name));
            let payload = p
                .guarded_y
                .verify_and_payload(&downloaded)
                .unwrap_or_else(|e| panic!("`{fmt_name}/{}` sentinels corrupted: {e}", p.spec.name));
            let err = verify_f32_parity(payload, &p.ref_y, 2e-2, 1e-3)
                .unwrap_or_else(|e| panic!("`{fmt_name}/{}` parity mismatch: {e}", p.spec.name));
            worst_err = worst_err.max(err);
            total_weight_bytes += p.weight_bytes as u64;
            total_act_bytes += (p.spec.k * 2) as u64;
            total_out_bytes += (p.spec.n * 4) as u64;
            total_flops += (2 * p.spec.n * p.spec.k) as u64;
        }
        assert!(
            total_weight_bytes >= 122_000_000,
            "cold-weight layer for `{fmt_name}` must exceed 122 MB, got {total_weight_bytes}"
        );

        let representative = prepared.first().expect("at least one projection");
        let sched = &representative.schedule;
        let traffic = TrafficTotals::from_per_tensor(vec![
            TensorTraffic {
                tensor: sched.x_tid,
                read_bytes: total_act_bytes,
                write_bytes: 0,
            },
            TensorTraffic {
                tensor: sched.w_tid,
                read_bytes: total_weight_bytes,
                write_bytes: 0,
            },
            TensorTraffic {
                tensor: sched.y_tid,
                read_bytes: 0,
                write_bytes: total_out_bytes,
            },
        ]);
        let bound_rep = sched
            .artifact
            .bind(
                InvocationId(2000 + fmt_idx as u64),
                sched.bound_views(1, representative.spec.n, representative.spec.k, true, is_nvfp4),
            )
            .expect("bind report");
        let report = build_execution_report(
            &bound_rep,
            floor_spec.clone(),
            traffic,
            total_flops,
            gpu_ns,
            PtxasStats::default(),
            total_compile,
            0,
            0,
        );

        assert_eq!(report.receipt.observed_wall_ns(), Some(gpu_ns));
        assert!(
            report.ledger.unknown_axes.is_empty(),
            "all active axes must be measured by live hardware probe, got unknown={:?}",
            report.ledger.unknown_axes
        );
        assert!(
            matches!(report.ledger.gap, ExecutionGap::Ratio(r) if r > 0.0 && r.is_finite()),
            "expected finite ExecutionGap::Ratio from live DRAM+compute+launch probe, got {:?}",
            report.ledger.gap
        );
        let pct_floor = 100.0 * report.ledger.achieved_gb_s / dram_gb_s;
        println!(
            "[LIVE METAL COLD 5-PROJ E2E] device={} | fmt={fmt_name:<15} | weights={:.2} MB | total={:.2} MB | gpu={:.2} us | achieved={:.2} GB/s ({:.1}% of {:.2} GB/s floor) | compute_ceiling={:.2} TF | launch_floor={:.2} us | gap={:?} | max_err={worst_err:.2e} | sentinels=OK | compile={:.2} ms",
            info.name,
            (total_weight_bytes as f64) / 1e6,
            (report.ledger.traffic.total_bytes() as f64) / 1e6,
            gpu_ns / 1e3,
            report.ledger.achieved_gb_s,
            pct_floor,
            dram_gb_s,
            compute_tflops,
            launch_floor_ns / 1e3,
            report.ledger.gap,
            report.compile.total_compile_ns() / 1e6,
        );
    }
}

/// Encode `f32` to IEEE-754 `bf16` bits (round-to-nearest-even).
#[cfg(all(target_os = "macos", feature = "live-metal"))]
fn f32_to_bf16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// Decode `bf16` bits to exact `f32`.
#[cfg(all(target_os = "macos", feature = "live-metal"))]
fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Build deterministic dense FP16/BF16 matrices `A[M, K]`, `B[N, K]` (row-major)
/// and exact host F32 reference `C[M, N] = A * B^T` using a 16-row pool so
/// large prefill shapes (`1024x4096x4096`) verify every single output element in <5 ms.
#[cfg(all(target_os = "macos", feature = "live-metal"))]
fn build_dense_prefill_fixture(
    m: usize,
    n: usize,
    k: usize,
    is_bf16: bool,
) -> (Vec<u16>, Vec<u16>, Vec<f32>) {
    const POOL: usize = 16;
    const VALS: [f32; 5] = [-0.25, -0.125, 0.0, 0.125, 0.25];

    let mut a_pool = vec![vec![0u16; k]; POOL];
    let mut b_pool = vec![vec![0u16; k]; POOL];
    let mut state = if is_bf16 {
        0xB16F_1234_5678_9ABCu64
    } else {
        0xF160_1234_5678_9ABCu64
    };
    let mut next_val = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let v = VALS[((state >> 32) as usize) % VALS.len()];
        if is_bf16 {
            f32_to_bf16_bits(v)
        } else {
            f32_to_f16_bits(v)
        }
    };
    for r in 0..POOL {
        for c in 0..k {
            a_pool[r][c] = next_val();
            b_pool[r][c] = next_val();
        }
    }

    let mut pool_dots = vec![0.0f32; POOL * POOL];
    for pa in 0..POOL {
        for pb in 0..POOL {
            let mut acc = 0.0f32;
            for kk in 0..k {
                let av = if is_bf16 {
                    bf16_bits_to_f32(a_pool[pa][kk])
                } else {
                    f16_bits_to_f32(a_pool[pa][kk])
                };
                let bv = if is_bf16 {
                    bf16_bits_to_f32(b_pool[pb][kk])
                } else {
                    f16_bits_to_f32(b_pool[pb][kk])
                };
                acc += av * bv;
            }
            pool_dots[pa * POOL + pb] = acc;
        }
    }

    let mut a = vec![0u16; m * k];
    for r in 0..m {
        let pa = (r * 7 + 3) % POOL;
        a[r * k..(r + 1) * k].copy_from_slice(&a_pool[pa]);
    }
    let mut b = vec![0u16; n * k];
    for c in 0..n {
        let pb = (c * 11 + 5) % POOL;
        b[c * k..(c + 1) * k].copy_from_slice(&b_pool[pb]);
    }
    let mut ref_c = vec![0.0f32; m * n];
    for r in 0..m {
        let pa = (r * 7 + 3) % POOL;
        let row_dst = &mut ref_c[r * n..(r + 1) * n];
        for c in 0..n {
            let pb = (c * 11 + 5) % POOL;
            row_dst[c] = pool_dots[pa * POOL + pb];
        }
    }
    (a, b, ref_c)
}

/// Build a production `ScheduledKernel` for `ScheduledNodeKind::Contract`
/// targeting either Metal 4.0 NAX (`mpp::tensor_ops::matmul2d`) or Metal 3.2
/// `simdgroup_matrix<float, 8, 8>`, lowered strictly through
/// `lower_scheduled_kernel(&MslEmitter::new(...), &kernel, &ctx)`.
#[cfg(all(target_os = "macos", feature = "live-metal"))]
#[allow(clippy::too_many_arguments)]
fn build_metal_prefill_contract_plan(
    m: usize,
    n: usize,
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    mma_spec: MatrixAtomSpec,
    block_threads: u32,
    elem_name: &str,
    elem: MatrixElem,
) -> (seismic_schedule::ScheduledKernel, [u32; 3]) {
    use seismic_operand::{DecodePlacement, ExecutableOperandRecipe, OperandFormat, OperandView};

    let fmt = OperandFormat::from_registry_name(elem_name).expect("valid operand format");
    let recipe = ExecutableOperandRecipe::try_new(
        fmt,
        OperandView::DirectNative(elem),
        None,
        DecodePlacement::SharedTile,
        Some(mma_spec.clone()),
        None,
        vec![],
        false,
    )
    .expect("valid DirectNative MMA recipe");

    let graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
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
            mapping: ExecutionMapping::GpuSimt {
                cta_axes: [0, 1, 2],
                warp_axis: 0,
                lane_axis: 1,
            },
            outputs: vec![ResultEdge {
                val: ValId(0),
                residency: ValueResidency::Global(TensorId(2)),
                consumers: vec![],
            }],
        }],
    };

    let loop_prog = LoopProgram {
        source_hash: 0xA991_E400,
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
    let target_ctx = build_target_device_spec("metal3.2", 1024, vec![mma_spec]);
    let grid = [
        n.div_ceil(tile_n as usize) as u32,
        m.div_ceil(tile_m as usize) as u32,
        1,
    ];
    let budget = ResourceBudget {
        regs_per_thread: 64,
        smem_bytes: 16 * 1024,
        min_ctas_per_sm: 2,
        required_subgroup_size: Some(32),
    };
    let mut pb = PlanBuilder::new(&loop_prog, target_ctx);
    pb.push_kernel(
        graph,
        DispatchGrid::Direct([
            SymExpr::Const(grid[0] as i64),
            SymExpr::Const(grid[1] as i64),
            SymExpr::Const(1),
        ]),
        [block_threads, 1, 1],
        budget,
    )
    .expect("push Metal prefill contract kernel");
    let artifact = pb
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("build Metal prefill contract plan");
    let StepNode::Kernel(kernel) = &artifact.step_graph().nodes()[0] else {
        panic!("expected StepNode::Kernel");
    };
    (kernel.clone(), grid)
}

#[cfg(all(target_os = "macos", feature = "live-metal"))]
#[test]
fn live_metal4_nax_prefill_floor_and_parity() {
    use std::time::Instant;

    let runner = MetalDirectRunner::open().expect("open live Apple Metal device");
    let info = runner.device_info();
    assert!(info.has_unified_memory, "Apple Silicon must report UMA");

    let sg_spec = MatrixAtomSpec {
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
    };
    let nax_f16_spec = MatrixAtomSpec {
        m: 32,
        n: 32,
        k: 32,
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
    };
    let nax_bf16_spec = MatrixAtomSpec {
        a: MatrixElem::BF16,
        b: MatrixElem::BF16,
        ..nax_f16_spec.clone()
    };

    let lower_and_compile = |version: MslVersion,
                             name: &str,
                             m: usize,
                             n: usize,
                             k: usize,
                             tile_m: u32,
                             tile_n: u32,
                             tile_k: u32,
                             spec: MatrixAtomSpec,
                             block_threads: u32,
                             elem_name: &str,
                             elem: MatrixElem| {
        let x_dtype = match elem {
            MatrixElem::BF16 => DType::BF16,
            _ => DType::F16,
        };
        let (kernel, grid, block, ctx) = if version == MslVersion::Metal4_0 {
            let target_ctx = build_target_device_spec("metal4.0", 1024, vec![spec]);
            let sched = schedule_quantized_linear(elem_name, x_dtype, &target_ctx, [m, n, k]);
            seismic_schedule::verify_artifact(&sched.artifact)
                .unwrap_or_else(|e| panic!("verify_artifact `{name}` failed: {e}"));
            let tp = sched
                .kernel
                .tile_pipeline()
                .expect("Metal 4.0 NAX inspect_program must populate TilePipelineSpec");
            assert!(
                tp.is_direct_device_tensor(),
                "Metal 4.0 NAX dense prefill must select DirectDeviceTensor, got {tp:?}"
            );
            assert_eq!(
                sched.kernel.budget().smem_bytes,
                0,
                "Metal 4.0 NAX DirectDeviceTensor prefill must allocate 0 B TG-SRAM"
            );
            let grid = [
                n.div_ceil(tp.tile_n as usize) as u32,
                m.div_ceil(tp.tile_m as usize) as u32,
                1,
            ];
            let ctx = sched.context;
            (sched.kernel.clone(), grid, sched.kernel.block(), ctx)
        } else {
            let (kernel, grid) = build_metal_prefill_contract_plan(
                m,
                n,
                tile_m,
                tile_n,
                tile_k,
                spec,
                block_threads,
                elem_name,
                elem,
            );
            let ctx = dense_prefill_context(m, n, k, x_dtype);
            (kernel, grid, [block_threads, 1, 1], ctx)
        };
        let t_emit = Instant::now();
        let abi = ctx.direct_launch_abi();
        let emitter = MslEmitter::new(version, name, abi);
        lower_scheduled_kernel(&emitter, &kernel, &ctx)
            .unwrap_or_else(|e| panic!("lower_scheduled_kernel `{name}` ({version:?}): {e}"));
        let msl = emitter.finish();
        if version == MslVersion::Metal4_0 {
            assert!(
                msl.contains("metal::tensor<device"),
                "Metal 4.0 NAX DirectDeviceTensor MSL must use metal::tensor<device:\n{msl}"
            );
            assert!(
                !msl.contains("threadgroup uint8_t"),
                "Metal 4.0 NAX DirectDeviceTensor MSL must allocate 0 B TG-SRAM:\n{msl}"
            );
        }
        let emit_ns = t_emit.elapsed().as_secs_f64() * 1e9;
        let (loaded, compile) = runner
            .compile_msl(name, &msl, abi, emit_ns, version)
            .unwrap_or_else(|e| panic!("compile_msl `{name}` ({version:?}): {e}\n--- msl ---\n{msl}"));
        let plan = LaunchPlan::direct(grid, block, 0, None).expect("Metal launch plan");
        (loaded, plan, compile)
    };

    // 1. Odd-tail numerical parity & sentinel check (M=77, N=133, K=128) strictly through
    //    `lower_scheduled_kernel` on Metal 3.2 `simdgroup_matrix` (M1-M5) and Metal 4.0 NAX (M5+).
    {
        let (m, n, k) = (77usize, 133usize, 128usize);
        let (a_h, b_h, ref_c) = build_dense_prefill_fixture(m, n, k, false);
        let a_buf = runner.upload_uma_slice(&a_h).expect("upload odd A");
        let b_buf = runner.upload_uma_slice(&b_h).expect("upload odd B");
        let guarded = GuardedF32Buffer::new(m * n, 64);

        let (loaded_sg_odd, plan_sg_odd, compile_sg_odd) = lower_and_compile(
            MslVersion::Metal3_2,
            "lowered_sg_odd_tail",
            m,
            n,
            k,
            32,
            32,
            8,
            sg_spec.clone(),
            128,
            "f16",
            MatrixElem::F16,
        );
        let c_sg_buf = runner.upload_uma_slice(&guarded.data).expect("upload odd C sg");
        let args_sg = MetalBindArgs::new()
            .with_buffer(0, &a_buf)
            .with_buffer(1, &b_buf)
            .with_buffer_offset(2, &c_sg_buf, guarded.payload_byte_offset() as usize);
        let _ = runner
            .dispatch_timed(&loaded_sg_odd, &plan_sg_odd, &args_sg, 1, 1)
            .expect("dispatch odd-tail lowered Metal 3.2 simdgroup");
        let sg_out: Vec<f32> = c_sg_buf.read_vec(guarded.total_elems()).expect("read odd C sg");
        let sg_payload = guarded
            .verify_and_payload(&sg_out)
            .expect("odd-tail lowered Metal 3.2 simdgroup sentinels intact");
        let sg_err = verify_f32_parity(sg_payload, &ref_c, 1e-4, 1e-4)
            .expect("odd-tail lowered Metal 3.2 simdgroup parity");

        if !info.metal4_nax {
            println!(
                "[LIVE METAL4 NAX SKIP] device={} does not report Metal 4.0 NAX (metal4_nax=false); verified lowered Metal 3.2 simdgroup odd-tail ({m}x{n}x{k}) max_err={sg_err:.2e} compile={:.2} ms",
                info.name,
                compile_sg_odd.total_compile_ns() / 1e6,
            );
            return;
        }

        assert_eq!(info.preferred_msl_version(), MslVersion::Metal4_0);

        let (loaded_nax_odd, plan_nax_odd, compile_nax_odd) = lower_and_compile(
            MslVersion::Metal4_0,
            "lowered_nax_odd_tail",
            m,
            n,
            k,
            64,
            64,
            64,
            nax_f16_spec.clone(),
            128,
            "f16",
            MatrixElem::F16,
        );
        let c_nax_buf = runner
            .upload_uma_slice(&guarded.data)
            .expect("upload odd C nax");
        let args_nax = MetalBindArgs::new()
            .with_buffer(0, &a_buf)
            .with_buffer(1, &b_buf)
            .with_buffer_offset(2, &c_nax_buf, guarded.payload_byte_offset() as usize);
        let _ = runner
            .dispatch_timed(&loaded_nax_odd, &plan_nax_odd, &args_nax, 1, 1)
            .expect("dispatch odd-tail lowered Metal 4.0 NAX");
        let nax_out: Vec<f32> = c_nax_buf
            .read_vec(guarded.total_elems())
            .expect("read odd C nax");
        let nax_payload = guarded
            .verify_and_payload(&nax_out)
            .expect("odd-tail lowered Metal 4.0 NAX sentinels intact");
        let nax_err = verify_f32_parity(nax_payload, &ref_c, 1e-4, 1e-4)
            .expect("odd-tail lowered Metal 4.0 NAX parity");
        println!(
            "[LIVE METAL4 LOWERED NAX ODD-TAIL] device={} | shape=({m}x{n}x{k}) | sg_m32_err={sg_err:.2e} ({:.2}ms) | nax_m40_err={nax_err:.2e} ({:.2}ms) | sentinels=OK",
            info.name,
            compile_sg_odd.total_compile_ns() / 1e6,
            compile_nax_odd.total_compile_ns() / 1e6,
        );
    }

    // 2. Production `lower_scheduled_kernel` prefill shapes:
    //    Metal 4.0 NAX (FP16 & BF16) vs Metal 3.2 `simdgroup_matrix` (FP16).
    let shapes: &[(usize, usize, usize)] = &[
        (128, 2048, 2048),
        (256, 4096, 4096),
        (1024, 4096, 4096),
    ];

    for &(m, n, k) in shapes {
        let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
        let guarded = GuardedF32Buffer::new(m * n, 64);

        // Dense FP16: Metal 3.2 simdgroup_matrix vs Metal 4.0 NAX (both strictly via lower_scheduled_kernel).
        let (a_h, b_h, ref_f16) = build_dense_prefill_fixture(m, n, k, false);
        let a_buf = runner.upload_uma_slice(&a_h).expect("upload A f16");
        let b_buf = runner.upload_uma_slice(&b_h).expect("upload B f16");

        let (loaded_sg, plan_sg, compile_sg) = lower_and_compile(
            MslVersion::Metal3_2,
            &format!("lowered_sg_f16_{m}x{n}x{k}"),
            m,
            n,
            k,
            32,
            32,
            8,
            sg_spec.clone(),
            128,
            "f16",
            MatrixElem::F16,
        );
        let (loaded_nax_f16, plan_nax_f16, compile_nax_f16) = lower_and_compile(
            MslVersion::Metal4_0,
            &format!("lowered_nax_f16_{m}x{n}x{k}"),
            m,
            n,
            k,
            64,
            64,
            32,
            nax_f16_spec.clone(),
            128,
            "f16",
            MatrixElem::F16,
        );

        let run_dense = |loaded: &support::MetalLoadedKernel,
                         plan: &LaunchPlan,
                         a_b: &UmaPageAlignedBuffer,
                         b_b: &UmaPageAlignedBuffer,
                         expected: &[f32],
                         label: &str|
         -> (f64, f32) {
            let c_buf = runner
                .upload_uma_slice(&guarded.data)
                .expect("upload guarded C");
            let args = MetalBindArgs::new()
                .with_buffer(0, a_b)
                .with_buffer(1, b_b)
                .with_buffer_offset(2, &c_buf, guarded.payload_byte_offset() as usize);
            let gpu_ns = runner
                .dispatch_timed(loaded, plan, &args, 3, 10)
                .unwrap_or_else(|e| panic!("dispatch {label} ({m}x{n}x{k}): {e}"));
            let out: Vec<f32> = c_buf.read_vec(guarded.total_elems()).expect("read C");
            let payload = guarded
                .verify_and_payload(&out)
                .unwrap_or_else(|e| panic!("{label} sentinels corrupted: {e}"));
            let err = verify_f32_parity(payload, expected, 1e-3, 1e-3)
                .unwrap_or_else(|e| panic!("{label} ({m}x{n}x{k}) parity mismatch: {e}"));
            (gpu_ns, err)
        };

        let (sg_ns, sg_err) = run_dense(
            &loaded_sg,
            &plan_sg,
            &a_buf,
            &b_buf,
            &ref_f16,
            "lowered_sg_m32_f16",
        );
        let (nax_ns, nax_err) = run_dense(
            &loaded_nax_f16,
            &plan_nax_f16,
            &a_buf,
            &b_buf,
            &ref_f16,
            "lowered_nax_m40_f16",
        );

        // Dense BF16 NAX strictly via lower_scheduled_kernel.
        let (a_bf, b_bf, ref_bf) = build_dense_prefill_fixture(m, n, k, true);
        let a_bf_buf = runner.upload_uma_slice(&a_bf).expect("upload A bf16");
        let b_bf_buf = runner.upload_uma_slice(&b_bf).expect("upload B bf16");
        let (loaded_nax_bf16, plan_nax_bf16, compile_nax_bf16) = lower_and_compile(
            MslVersion::Metal4_0,
            &format!("lowered_nax_bf16_{m}x{n}x{k}"),
            m,
            n,
            k,
            64,
            64,
            32,
            nax_bf16_spec.clone(),
            128,
            "bf16",
            MatrixElem::BF16,
        );
        let (bf_ns, bf_err) = run_dense(
            &loaded_nax_bf16,
            &plan_nax_bf16,
            &a_bf_buf,
            &b_bf_buf,
            &ref_bf,
            "lowered_nax_m40_bf16",
        );

        let sg_tf = flops / (sg_ns * 1e3);
        let nax_tf = flops / (nax_ns * 1e3);
        let bf_tf = flops / (bf_ns * 1e3);
        let speedup = nax_tf / sg_tf;

        println!(
            "[LIVE METAL4 LOWERED NAX PREFILL] device={} | shape=({m}x{n}x{k}) | sg_m32={sg_tf:.2} TF (err={sg_err:.2e}, compile={:.1}ms) | nax_f16={nax_tf:.2} TF (err={nax_err:.2e}, compile={:.1}ms) | nax_bf16={bf_tf:.2} TF (err={bf_err:.2e}, compile={:.1}ms) | speedup={speedup:.2}x",
            info.name,
            compile_sg.total_compile_ns() / 1e6,
            compile_nax_f16.total_compile_ns() / 1e6,
            compile_nax_bf16.total_compile_ns() / 1e6,
        );
    }
}

// ============================================================================
// Live Vulkan 1.3 GPU Tests (`--features live-vulkan`)
// ============================================================================

#[cfg(feature = "live-vulkan")]
#[test]
fn live_vulkan_quantized_decode_parity_and_floor() {
    use std::time::Instant;

    let runner = VulkanDirectRunner::open().expect("open live Vulkan 1.3 device");
    let info = runner.device_info();
    let floor_spec = runner
        .probe_live_hardware_floor()
        .expect("probe live Vulkan DRAM bandwidth ceiling");
    let dram_gb_s = floor_spec.peak_hbm_gb_s.expect("measured DRAM GB/s");

    let m = 1usize;
    let n = 2048usize;
    let k = 4096usize;
    let (x_f16, x_f32) = build_f16_activations(k);
    let x_buf = runner.upload_slice(&x_f16).expect("upload X_f16 BDA");

    let vk_target = build_target_context("vulkan1.3", 1024);

    for (fmt_idx, &fmt_name) in LIVE_QUANTIZED_DECODE_FORMATS.iter().enumerate() {
        let is_nvfp4 = fmt_name.contains("nvfp4");
        let (w_bytes, expected) =
            build_quantized_decode_fixture(fmt_name, n, k, &x_f32, 200 + fmt_idx as u64);
        let w_buf = runner
            .upload_slice(&w_bytes)
            .unwrap_or_else(|e| panic!("upload `{fmt_name}` W BDA: {e}"));
        let guarded = GuardedF32Buffer::new(n, 64);
        let y_buf = runner
            .upload_slice(&guarded.data)
            .expect("upload guarded Y BDA");

        // End-to-end compilation: LoopProgram -> inspect_program -> lower_scheduled_kernel.
        let t_emit = Instant::now();
        let sched = schedule_quantized_linear(fmt_name, DType::F16, &vk_target, [m, n, k]);
        let bound = sched
            .artifact
            .bind(
                InvocationId(200 + fmt_idx as u64),
                sched.bound_views(m, n, k, false, is_nvfp4),
            )
            .unwrap_or_else(|e| panic!("bind Vulkan `{fmt_name}`: {e}"));
        let plan = LaunchPlan::from_scheduled_kernel(&sched.kernel, &bound, &HashMap::new(), None)
            .unwrap_or_else(|e| panic!("LaunchPlan `{fmt_name}`: {e}"));
        let ctx = sched.lowering_context();
        let entry_name = format!("vk_e2e_{}", fmt_name.replace('@', "_"));
        let emitter = SpirvEmitter::new(
            SpirvTarget::vulkan_1_3(),
            &entry_name,
            ctx.direct_launch_abi(),
        );
        lower_scheduled_kernel(&emitter, &sched.kernel, &ctx)
            .unwrap_or_else(|e| panic!("lower_scheduled_kernel Vulkan `{fmt_name}`: {e}"));
        let module = emitter.finish();
        let emit_ns = t_emit.elapsed().as_secs_f64() * 1e9;

        let (loaded, compile_timing) = runner
            .load_spirv(module, emit_ns)
            .unwrap_or_else(|e| panic!("load SPIR-V `{fmt_name}`: {e}"));

        let bind = BindArgs::new()
            .with_buffer(0, &w_buf)
            .with_buffer(1, &x_buf)
            .with_buffer_offset(2, &y_buf, guarded.payload_byte_offset());
        let pc_bytes = runner
            .pack_direct_launch_args(&bind, &loaded.module)
            .unwrap_or_else(|e| panic!("pack Vulkan push constants `{fmt_name}`: {e}"));

        let warm_cmd = runner
            .record_dispatch(&loaded, plan.grid, &pc_bytes, 5)
            .expect("record Vulkan warmup cmd");
        let _ = warm_cmd.submit_timed().expect("submit Vulkan warmup");

        let timed_cmd = runner
            .record_dispatch(&loaded, plan.grid, &pc_bytes, 50)
            .expect("record Vulkan timed cmd");
        let gpu_ns = timed_cmd.submit_timed().expect("submit Vulkan timed");
        assert!(gpu_ns > 0.0, "Vulkan GPU timestamp delta must be positive");

        let downloaded: Vec<f32> = y_buf
            .read_vec(guarded.total_elems())
            .expect("read guarded Vulkan output");
        let payload = guarded
            .verify_and_payload(&downloaded)
            .unwrap_or_else(|e| panic!("Vulkan `{fmt_name}` sentinels corrupted: {e}"));
        let max_abs_err = verify_f32_parity(payload, &expected, 2e-2, 1e-3)
            .unwrap_or_else(|e| panic!("Vulkan `{fmt_name}` parity mismatch: {e}"));

        let traffic = TrafficTotals::from_per_tensor(vec![
            TensorTraffic {
                tensor: sched.x_tid,
                read_bytes: (k * 2) as u64,
                write_bytes: 0,
            },
            TensorTraffic {
                tensor: sched.w_tid,
                read_bytes: w_bytes.len() as u64,
                write_bytes: 0,
            },
            TensorTraffic {
                tensor: sched.y_tid,
                read_bytes: 0,
                write_bytes: (n * 4) as u64,
            },
        ]);
        let flops = (2 * n * k) as u64;
        let report = build_execution_report(
            &bound,
            floor_spec.clone(),
            traffic,
            flops,
            gpu_ns,
            PtxasStats::default(),
            compile_timing,
            0,
            0,
        );
        let pct_floor = 100.0 * report.ledger.achieved_gb_s / dram_gb_s;
        assert_eq!(report.receipt.observed_wall_ns(), Some(gpu_ns));
        println!(
            "[LIVE VULKAN E2E] device={} | robustness_disabled={} | fmt={fmt_name:<15} | shape=({n}x{k}) | grid={:?} block={:?} | gpu={:.2} us | bw={:.2} GB/s ({:.1}% of {:.1} GB/s floor) | gap={:?} | max_err={max_abs_err:.2e} | sentinels=OK | compile={:.2} ms",
            info.name,
            info.pipeline_robustness_disabled,
            plan.grid,
            plan.block,
            gpu_ns / 1e3,
            report.ledger.achieved_gb_s,
            pct_floor,
            dram_gb_s,
            report.ledger.gap,
            report.compile.total_compile_ns() / 1e6,
        );
    }
}

#[cfg(feature = "live-vulkan")]
#[test]
fn live_vulkan_five_projection_cold_decode_floor() {
    use std::time::Instant;

    let runner = VulkanDirectRunner::open().expect("open live Vulkan 1.3 device");
    let info = runner.device_info();

    // 1. Live 256 MiB DRAM bandwidth probe + null-dispatch launch floor (zero SKU tables).
    let floor_spec = runner
        .probe_live_hardware_floor()
        .expect("probe live Vulkan DRAM bandwidth and launch floor");
    let dram_gb_s = floor_spec.peak_hbm_gb_s.expect("measured DRAM GB/s");
    let launch_floor_ns = floor_spec.launch_floor_ns.expect("measured launch floor ns");

    // 2. Shared F16 activations for K=4096 and K=17408.
    let (x_4096_f16, x_4096_f32) = build_f16_activations(4096);
    let (x_17408_f16, x_17408_f32) = build_f16_activations(17408);
    let x_4096_buf = runner.upload_slice(&x_4096_f16).expect("upload x_4096 BDA");
    let x_17408_buf = runner
        .upload_slice(&x_17408_f16)
        .expect("upload x_17408 BDA");

    let vk_target = build_target_context("vulkan1.3", 1024);

    // 3. Measure honest end-to-end `inspect_program -> lower_scheduled_kernel` across
    //    all 5 cold-weight projections (>= 143.9 MB weights, exceeding AMD V710 64 MiB
    //    Infinity Cache) for every real quantized format.
    for (fmt_idx, &fmt_name) in LIVE_QUANTIZED_DECODE_FORMATS.iter().enumerate() {
        let is_nvfp4 = fmt_name.contains("nvfp4");

        struct PreparedVulkanProj {
            schedule: ScheduledQuantizedLinear,
            spec: ColdProjectionSpec,
            loaded: support::VulkanLoadedKernel,
            grid: [u32; 3],
            _w_buf: VulkanBuffer,
            y_buf: VulkanBuffer,
            guarded_y: GuardedF32Buffer,
            ref_y: Vec<f32>,
            pc_bytes: support::VulkanPushConstants,
            weight_bytes: usize,
        }

        let mut prepared = Vec::with_capacity(COLD_DECODE_PROJECTIONS.len());
        let mut total_compile = CompileTiming::default();

        for (pidx, &proj) in COLD_DECODE_PROJECTIONS.iter().enumerate() {
            let (x_f32, x_buf) = if proj.k == 4096 {
                (x_4096_f32.as_slice(), &x_4096_buf)
            } else {
                (x_17408_f32.as_slice(), &x_17408_buf)
            };
            let (w_bytes, ref_y) = build_quantized_decode_fixture(
                fmt_name,
                proj.n,
                proj.k,
                x_f32,
                (fmt_idx as u64 + 1) * 200 + pidx as u64,
            );
            let weight_bytes = w_bytes.len();
            let w_buf = runner
                .upload_slice(&w_bytes)
                .unwrap_or_else(|e| panic!("upload `{fmt_name}/{}` W BDA: {e}", proj.name));
            let guarded_y = GuardedF32Buffer::new(proj.n, 64);
            let y_buf = runner
                .upload_slice(&guarded_y.data)
                .unwrap_or_else(|e| panic!("upload `{fmt_name}/{}` Y BDA: {e}", proj.name));

            let sched = schedule_quantized_linear(fmt_name, DType::F16, &vk_target, [1, proj.n, proj.k]);
            let bound = sched
                .artifact
                .bind(
                    InvocationId(3000 + (fmt_idx * 10 + pidx) as u64),
                    sched.bound_views(1, proj.n, proj.k, false, is_nvfp4),
                )
                .unwrap_or_else(|e| panic!("bind `{fmt_name}/{}`: {e}", proj.name));
            let plan = LaunchPlan::from_scheduled_kernel(&sched.kernel, &bound, &HashMap::new(), None)
                .unwrap_or_else(|e| panic!("LaunchPlan `{fmt_name}/{}`: {e}", proj.name));

            let t_emit = Instant::now();
            let ctx = sched.lowering_context();
            let entry_name = format!(
                "vk_cold_{}_{}",
                fmt_name.replace('@', "_"),
                proj.name
            );
            let emitter = SpirvEmitter::new(
                SpirvTarget::vulkan_1_3(),
                &entry_name,
                ctx.direct_launch_abi(),
            );
            lower_scheduled_kernel(&emitter, &sched.kernel, &ctx)
                .unwrap_or_else(|e| panic!("lower `{fmt_name}/{}`: {e}", proj.name));
            let module = emitter.finish();
            let emit_ns = t_emit.elapsed().as_secs_f64() * 1e9;
            let (loaded, compile) = runner
                .load_spirv(module, emit_ns)
                .unwrap_or_else(|e| panic!("load_spirv `{fmt_name}/{}`: {e}", proj.name));
            total_compile.ptx_emit_ns += compile.ptx_emit_ns;
            total_compile.ptxas_ns += compile.ptxas_ns;
            total_compile.module_load_ns += compile.module_load_ns;

            let bind = BindArgs::new()
                .with_buffer(0, &w_buf)
                .with_buffer(1, x_buf)
                .with_buffer_offset(2, &y_buf, guarded_y.payload_byte_offset());
            let pc_bytes = runner
                .pack_direct_launch_args(&bind, &loaded.module)
                .unwrap_or_else(|e| panic!("pack `{fmt_name}/{}` PC: {e}", proj.name));

            prepared.push(PreparedVulkanProj {
                schedule: sched,
                spec: proj,
                loaded,
                grid: plan.grid,
                _w_buf: w_buf,
                y_buf,
                guarded_y,
                ref_y,
                pc_bytes,
                weight_bytes,
            });
        }

        let ops: Vec<VulkanGraphDispatch<'_>> = prepared
            .iter()
            .enumerate()
            .map(|(idx, p)| VulkanGraphDispatch {
                kernel: &p.loaded,
                grid: p.grid,
                push_constants: &p.pc_bytes,
                barrier_before: idx > 0,
            })
            .collect();

        // Pre-record and execute all 5 cold projections in ONE Vulkan command buffer.
        let warm_cmd = runner
            .record_graph_dispatches(&ops, 3)
            .expect("record 5-projection Vulkan warmup cmd");
        let _ = warm_cmd
            .submit_timed()
            .expect("submit 5-projection Vulkan warmup");

        let timed_cmd = runner
            .record_graph_dispatches(&ops, 15)
            .expect("record 5-projection Vulkan timed cmd");
        let gpu_ns = timed_cmd
            .submit_timed()
            .expect("submit 5-projection Vulkan timed");
        assert!(gpu_ns > 0.0 && gpu_ns.is_finite());

        let mut worst_err: f32 = 0.0;
        let mut total_weight_bytes: u64 = 0;
        let mut total_act_bytes: u64 = 0;
        let mut total_out_bytes: u64 = 0;
        let mut total_flops: u64 = 0;

        for p in &prepared {
            let downloaded: Vec<f32> = p
                .y_buf
                .read_vec(p.guarded_y.total_elems())
                .unwrap_or_else(|e| panic!("read `{fmt_name}/{}` Y BDA: {e}", p.spec.name));
            let payload = p
                .guarded_y
                .verify_and_payload(&downloaded)
                .unwrap_or_else(|e| panic!("`{fmt_name}/{}` sentinels corrupted: {e}", p.spec.name));
            let err = verify_f32_parity(payload, &p.ref_y, 2e-2, 1e-3)
                .unwrap_or_else(|e| panic!("`{fmt_name}/{}` parity mismatch: {e}", p.spec.name));
            worst_err = worst_err.max(err);
            total_weight_bytes += p.weight_bytes as u64;
            total_act_bytes += (p.spec.k * 2) as u64;
            total_out_bytes += (p.spec.n * 4) as u64;
            total_flops += (2 * p.spec.n * p.spec.k) as u64;
        }
        assert!(
            total_weight_bytes >= 122_000_000,
            "cold-weight layer for `{fmt_name}` must exceed 122 MB, got {total_weight_bytes}"
        );

        let representative = prepared.first().expect("at least one projection");
        let sched = &representative.schedule;
        let traffic = TrafficTotals::from_per_tensor(vec![
            TensorTraffic {
                tensor: sched.x_tid,
                read_bytes: total_act_bytes,
                write_bytes: 0,
            },
            TensorTraffic {
                tensor: sched.w_tid,
                read_bytes: total_weight_bytes,
                write_bytes: 0,
            },
            TensorTraffic {
                tensor: sched.y_tid,
                read_bytes: 0,
                write_bytes: total_out_bytes,
            },
        ]);
        let bound_rep = sched
            .artifact
            .bind(
                InvocationId(4000 + fmt_idx as u64),
                sched.bound_views(1, representative.spec.n, representative.spec.k, false, is_nvfp4),
            )
            .expect("bind report");
        let report = build_execution_report(
            &bound_rep,
            floor_spec.clone(),
            traffic,
            total_flops,
            gpu_ns,
            PtxasStats::default(),
            total_compile,
            0,
            0,
        );

        assert_eq!(report.receipt.observed_wall_ns(), Some(gpu_ns));
        assert!(
            matches!(report.ledger.gap, ExecutionGap::Ratio(r) if r > 0.0 && r.is_finite()),
            "expected finite ExecutionGap::Ratio from live DRAM probe, got {:?}",
            report.ledger.gap
        );
        let pct_floor = 100.0 * report.ledger.achieved_gb_s / dram_gb_s;
        println!(
            "[LIVE VULKAN COLD 5-PROJ E2E] device={} | robustness_disabled={} | fmt={fmt_name:<15} | weights={:.2} MB | total={:.2} MB | gpu={:.2} us | achieved={:.2} GB/s ({:.1}% of {:.2} GB/s floor) | launch_floor={:.2} us | gap={:?} | max_err={worst_err:.2e} | sentinels=OK | compile={:.2} ms",
            info.name,
            info.pipeline_robustness_disabled,
            (total_weight_bytes as f64) / 1e6,
            (report.ledger.traffic.total_bytes() as f64) / 1e6,
            gpu_ns / 1e3,
            report.ledger.achieved_gb_s,
            pct_floor,
            dram_gb_s,
            launch_floor_ns / 1e3,
            report.ledger.gap,
            report.compile.total_compile_ns() / 1e6,
        );
    }
}

// ============================================================================
// Live Vulkan 1.3 VK_KHR_cooperative_matrix Prefill GEMM via lower_scheduled_kernel
// ============================================================================

/// Build a production `ScheduledKernel` for `ScheduledNodeKind::Contract`
/// targeting `VK_KHR_cooperative_matrix` (`16×16×16` FP16×FP16->FP32 WMMA)
/// or scalar `DirectNative` FMA (`mma: None`), lowered strictly through
/// `lower_scheduled_kernel(&SpirvEmitter, &kernel, &ctx)`.
#[cfg(feature = "live-vulkan")]
fn build_vulkan_prefill_contract_plan(
    m: usize,
    n: usize,
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    block_threads: u32,
    use_coop_mat: bool,
) -> (seismic_schedule::ScheduledKernel, [u32; 3]) {
    use seismic_operand::{
        DecodePlacement, ExecutableOperandRecipe, OperandFormat, OperandView,
    };

    let fmt = OperandFormat::from_registry_name("f16").expect("f16 format");
    let coop_mma = MatrixAtomSpec {
        m: 16,
        n: 16,
        k: 16,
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
    };
    let recipe = ExecutableOperandRecipe::try_new(
        fmt,
        OperandView::DirectNative(MatrixElem::F16),
        None,
        if use_coop_mat {
            DecodePlacement::SharedTile
        } else {
            DecodePlacement::InRegister
        },
        use_coop_mat.then_some(coop_mma.clone()),
        None,
        vec![],
        false,
    )
    .expect("f16 DirectNative recipe");

    let graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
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
            mapping: ExecutionMapping::GpuSimt {
                cta_axes: [0, 1, 2],
                warp_axis: 0,
                lane_axis: 1,
            },
            outputs: vec![ResultEdge {
                val: ValId(0),
                residency: ValueResidency::Global(TensorId(2)),
                consumers: vec![],
            }],
        }],
    };

    let loop_prog = LoopProgram {
        source_hash: 0x51C0_CAFE,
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
    let target_ctx = build_target_device_spec(
        "vulkan1.3",
        1024,
        use_coop_mat.then_some(coop_mma).into_iter().collect(),
    );
    let grid = if use_coop_mat {
        [
            n.div_ceil(tile_n as usize) as u32,
            m.div_ceil(tile_m as usize) as u32,
            1,
        ]
    } else {
        // DirectNative FMA (`mma: None`) maps 1 CTA per `(n, m)` output element.
        [n as u32, m as u32, 1]
    };
    let budget = ResourceBudget {
        regs_per_thread: 64,
        smem_bytes: if use_coop_mat { 16 * 1024 } else { 0 },
        min_ctas_per_sm: 2,
        required_subgroup_size: Some(32),
    };
    let mut pb = PlanBuilder::new(&loop_prog, target_ctx);
    pb.push_kernel(
        graph,
        DispatchGrid::Direct([
            SymExpr::Const(grid[0] as i64),
            SymExpr::Const(grid[1] as i64),
            SymExpr::Const(1),
        ]),
        [block_threads, 1, 1],
        budget,
    )
    .expect("push prefill contract kernel");
    let artifact = pb
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("build prefill contract plan");
    let StepNode::Kernel(kernel) = &artifact.step_graph().nodes()[0] else {
        panic!("expected StepNode::Kernel");
    };
    (kernel.clone(), grid)
}

#[cfg(feature = "live-vulkan")]
#[test]
fn live_vulkan_spirv_coop_mat_prefill_parity_and_floor() {
    use std::time::Instant;

    let runner = VulkanDirectRunner::open().expect("open live Vulkan 1.3 device");
    let info = runner.device_info();
    assert!(
        info.cooperative_matrix,
        "live Vulkan device `{}` must support VK_KHR_cooperative_matrix",
        info.name
    );

    // ------------------------------------------------------------------------
    // Part 1: Odd-tail multi-subgroup parity via `lower_scheduled_kernel`
    //         (77x83x64 exercises both direct `OpCooperativeMatrixStoreKHR`
    //         and per-subgroup `subgroup_barrier` tail staging).
    // ------------------------------------------------------------------------
    {
        let m = 77usize;
        let n = 83usize;
        let k = 64usize;

        let mut a_f16 = vec![0u16; m * k];
        let mut b_f16 = vec![0u16; n * k];
        for r in 0..m {
            for c in 0..k {
                let v = (((r * 7 + c * 3) % 17) as f32 - 8.0) * 0.125;
                a_f16[r * k + c] = f32_to_f16_bits(v);
            }
        }
        for r in 0..n {
            for c in 0..k {
                let v = (((r * 5 + c * 11) % 19) as f32 - 9.0) * 0.125;
                b_f16[r * k + c] = f32_to_f16_bits(v);
            }
        }
        let mut expected = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f32;
                for kk in 0..k {
                    acc += f16_bits_to_f32(a_f16[r * k + kk]) * f16_bits_to_f32(b_f16[c * k + kk]);
                }
                expected[r * n + c] = acc;
            }
        }

        let (kernel, grid) = build_vulkan_prefill_contract_plan(m, n, 64, 64, 32, 128, true);
        let ctx = dense_prefill_context(m, n, k, DType::F16);

        let emitter = SpirvEmitter::new(
            SpirvTarget::vulkan_1_3_coop_mat(),
            "lowered_coopmat_odd_tail",
            ctx.direct_launch_abi(),
        );
        lower_scheduled_kernel(&emitter, &kernel, &ctx)
            .expect("lower odd-tail ScheduledKernel to SPIR-V CoopMat");
        let module = emitter.finish();
        let (loaded, _) = runner
            .load_spirv(module, 0.0)
            .expect("load lowered odd-tail SPIR-V CoopMat pipeline on RADV");

        let a_buf = runner.upload_slice(&a_f16).expect("upload A");
        let b_buf = runner.upload_slice(&b_f16).expect("upload B");
        let guarded = GuardedF32Buffer::new(m * n, 64);
        let c_buf = runner.upload_slice(&guarded.data).expect("upload guarded C");
        let bind = BindArgs::new()
            .with_buffer(0, &a_buf)
            .with_buffer(1, &b_buf)
            .with_buffer_offset(2, &c_buf, guarded.payload_byte_offset());
        let pc_bytes = runner
            .pack_direct_launch_args(&bind, &loaded.module)
            .expect("pack odd-tail push constants");

        let cmd = runner
            .record_dispatch(&loaded, grid, &pc_bytes, 1)
            .expect("record odd-tail dispatch");
        let _ = cmd.submit_timed().expect("run odd-tail coopmat");

        let downloaded: Vec<f32> = c_buf
            .read_vec(guarded.total_elems())
            .expect("read odd-tail C");
        let payload = guarded
            .verify_and_payload(&downloaded)
            .expect("odd-tail sentinels intact (zero OOB writes)");
        let max_err = verify_f32_parity(payload, &expected, 1e-3, 1e-3)
            .expect("lower_scheduled_kernel odd-tail CoopMat parity");
        println!(
            "[LIVE VULKAN COOPMAT ODD-TAIL] device={} | shape=({m}x{n}x{k}) | max_err={max_err:.2e} | sentinels=OK",
            info.name
        );
    }

    // ------------------------------------------------------------------------
    // Part 2: Production `lower_scheduled_kernel` Prefill Shapes
    //         (WMMA `VK_KHR_cooperative_matrix` vs Scalar `DirectNative` FMA)
    // ------------------------------------------------------------------------
    let shapes: &[(usize, usize, usize, u32, u32, u32, bool)] = &[
        (128, 2048, 2048, 64, 64, 128, true),
        (128, 4096, 4096, 64, 128, 128, true),
        (1024, 4096, 4096, 128, 128, 256, false),
    ];

    for &(m, n, k, tile_m, tile_n, block_threads, full_cpu_ref) in shapes {
        // Exact-dyadic FP16 inputs so FP16->FP32 WMMA accumulation is bit-exact / ~0 ULP.
        let mut a_f16 = vec![0u16; m * k];
        let mut b_f16 = vec![0u16; n * k];
        for r in 0..m {
            for c in 0..k {
                let v = (((r * 13 + c * 7) % 15) as f32 - 7.0) * 0.0625;
                a_f16[r * k + c] = f32_to_f16_bits(v);
            }
        }
        for r in 0..n {
            for c in 0..k {
                let v = (((r * 11 + c * 5) % 15) as f32 - 7.0) * 0.0625;
                b_f16[r * k + c] = f32_to_f16_bits(v);
            }
        }

        let ctx = dense_prefill_context(m, n, k, DType::F16);

        // 1. Lower WMMA CoopMat kernel strictly via `lower_scheduled_kernel`.
        let (wmma_kernel, wmma_grid) =
            build_vulkan_prefill_contract_plan(m, n, tile_m, tile_n, 32, block_threads, true);
        let t_wmma_emit = Instant::now();
        let wmma_emitter = SpirvEmitter::new(
            SpirvTarget::vulkan_1_3_coop_mat(),
            "lowered_coopmat_prefill",
            ctx.direct_launch_abi(),
        );
        lower_scheduled_kernel(&wmma_emitter, &wmma_kernel, &ctx)
            .expect("lower WMMA prefill ScheduledKernel");
        let wmma_module = wmma_emitter.finish();
        let wmma_emit_ns = t_wmma_emit.elapsed().as_secs_f64() * 1e9;
        let (wmma_loaded, wmma_compile) = runner
            .load_spirv(wmma_module, wmma_emit_ns)
            .expect("load lowered WMMA prefill pipeline on RADV");

        // 2. Lower non-WMMA scalar baseline via `lower_scheduled_kernel` (`mma: None`).
        let (scalar_kernel, scalar_grid) =
            build_vulkan_prefill_contract_plan(m, n, 1, 1, 16, 64, false);
        let scalar_emitter = SpirvEmitter::new(
            SpirvTarget::vulkan_1_3(),
            "lowered_scalar_prefill_baseline",
            ctx.direct_launch_abi(),
        );
        lower_scheduled_kernel(&scalar_emitter, &scalar_kernel, &ctx)
            .expect("lower scalar prefill ScheduledKernel");
        let scalar_module = scalar_emitter.finish();
        let (scalar_loaded, _) = runner
            .load_spirv(scalar_module, 0.0)
            .expect("load lowered scalar prefill pipeline on RADV");

        let a_buf = runner.upload_slice(&a_f16).expect("upload A");
        let b_buf = runner.upload_slice(&b_f16).expect("upload B");
        let guarded_wmma = GuardedF32Buffer::new(m * n, 64);
        let c_wmma_buf = runner
            .upload_slice(&guarded_wmma.data)
            .expect("upload guarded C wmma");
        let guarded_scalar = GuardedF32Buffer::new(m * n, 64);
        let c_scalar_buf = runner
            .upload_slice(&guarded_scalar.data)
            .expect("upload guarded C scalar");

        let bind_wmma = BindArgs::new()
            .with_buffer(0, &a_buf)
            .with_buffer(1, &b_buf)
            .with_buffer_offset(2, &c_wmma_buf, guarded_wmma.payload_byte_offset());
        let pc_wmma = runner
            .pack_direct_launch_args(&bind_wmma, &wmma_loaded.module)
            .expect("pack wmma PC");

        let bind_scalar = BindArgs::new()
            .with_buffer(0, &a_buf)
            .with_buffer(1, &b_buf)
            .with_buffer_offset(2, &c_scalar_buf, guarded_scalar.payload_byte_offset());
        let pc_scalar = runner
            .pack_direct_launch_args(&bind_scalar, &scalar_loaded.module)
            .expect("pack scalar PC");

        // Warmup + timed WMMA
        let _ = runner
            .record_dispatch(&wmma_loaded, wmma_grid, &pc_wmma, 5)
            .expect("record wmma warmup")
            .submit_timed()
            .expect("submit wmma warmup");
        let wmma_ns = runner
            .record_dispatch(&wmma_loaded, wmma_grid, &pc_wmma, 30)
            .expect("record wmma timed")
            .submit_timed()
            .expect("submit wmma timed");

        // Warmup + timed Scalar baseline (1 timed iter for 1024x4096 so scalar stays fast)
        let scalar_iters = if m >= 1024 { 1 } else { 3 };
        let _ = runner
            .record_dispatch(&scalar_loaded, scalar_grid, &pc_scalar, 1)
            .expect("record scalar warmup")
            .submit_timed()
            .expect("submit scalar warmup");
        let scalar_ns = runner
            .record_dispatch(&scalar_loaded, scalar_grid, &pc_scalar, scalar_iters)
            .expect("record scalar timed")
            .submit_timed()
            .expect("submit scalar timed");

        // Verify sentinels + numerical parity vs both scalar GPU baseline & CPU F32 reference
        let wmma_dl: Vec<f32> = c_wmma_buf
            .read_vec(guarded_wmma.total_elems())
            .expect("read wmma C");
        let wmma_out = guarded_wmma
            .verify_and_payload(&wmma_dl)
            .expect("wmma sentinels intact");

        let scalar_dl: Vec<f32> = c_scalar_buf
            .read_vec(guarded_scalar.total_elems())
            .expect("read scalar C");
        let scalar_out = guarded_scalar
            .verify_and_payload(&scalar_dl)
            .expect("scalar sentinels intact");
        let max_err_vs_scalar = verify_f32_parity(wmma_out, scalar_out, 1e-2, 1e-3)
            .expect("WMMA vs scalar lowered GPU parity");

        let check_rows = if full_cpu_ref { m } else { 8 };
        let mut max_err_vs_cpu = 0.0f32;
        for r in 0..check_rows {
            for c in 0..n {
                let mut acc = 0.0f32;
                for kk in 0..k {
                    acc += f16_bits_to_f32(a_f16[r * k + kk]) * f16_bits_to_f32(b_f16[c * k + kk]);
                }
                let diff = (wmma_out[r * n + c] - acc).abs();
                max_err_vs_cpu = max_err_vs_cpu.max(diff);
            }
        }
        assert!(
            max_err_vs_cpu <= 1e-2,
            "lower_scheduled_kernel WMMA vs CPU F32 reference error too high for ({m}x{n}x{k}): {max_err_vs_cpu}"
        );

        let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
        let wmma_tflops = flops / (wmma_ns * 1e3);
        let scalar_tflops = flops / (scalar_ns * 1e3);
        let speedup = scalar_ns / wmma_ns;
        println!(
            "[LIVE VULKAN LOWERED WMMA PREFILL] device={} | shape=({m}x{n}x{k}) tile=({tile_m}x{tile_n}x32, thr={block_threads}) | wmma={:.2} us ({:.2} TFLOP/s) | scalar={:.2} us ({:.2} TFLOP/s) | speedup={:.2}x | max_err_cpu={max_err_vs_cpu:.2e} | max_err_gpu={max_err_vs_scalar:.2e} | compile={:.2} ms",
            info.name,
            wmma_ns / 1e3,
            wmma_tflops,
            scalar_ns / 1e3,
            scalar_tflops,
            speedup,
            wmma_compile.total_compile_ns() / 1e6,
        );
    }
}
