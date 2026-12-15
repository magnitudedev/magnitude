
#[path = "support/cuda.rs"]
mod support;
use std::collections::HashMap;
#[cfg(feature = "live-cuda")]
use std::time::Instant;

use seismic_codegen::lower::{lower_scheduled_kernel, AbiLayout, LoweringContext};
use seismic_codegen::ptx::{PtxArch, PtxEmitter, PtxModule};
#[cfg(feature = "live-cuda")]
use seismic_codegen::SimtBuilder;
#[cfg(feature = "live-cuda")]
use support::{CudaDirectRunner, L2PersistPolicy, LoadedKernel};
use support::{
    build_execution_report, BindArgs, CarveoutPolicy, CompileTiming,
    GuardedF32Buffer, HardwareFloorSpec, LaunchPlan, PtxParam, PtxasStats, TrafficTotals,
};
#[cfg(feature = "live-cuda")]
use support::verify_f32_parity;
use seismic_loop_ir::{
    Block, ControlScopeId, LoopProgram, PrecisionContract, RegionValue, StmtId, SymExpr, TensorId,
    ValId, WorkDomainId, WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
};
use seismic_operand::{
    derive_recipes, BackendTarget, DType, DecodePlacement, DeviceCapabilities, DeviceSpec,
    DialectVersionFloor, EmpiricalRateInterval, EmpiricalServiceRate, ExecutableOperandRecipe,
    GroupFold, HardExecutionLimits, HardwareServiceKind, HostNode, MemoryBackingKind,
    MemoryLevelSpec, NarrowCode, OnChipHierarchySpec, OperandFormat, OperandView, PackedFloat,
    PhysicalIdentity, RateUnits, StorageCapabilities, SubgroupContract, SubgroupOps,
    TargetCapabilities, TimingBoundary,
};
use seismic_schedule::{
    CompiledArtifact, DispatchGrid, ExecutionGap, ExecutionMapping, InvocationId, PlanBuilder,
    PlanOptimality, ResourceBudget, ResultEdge, ScheduledGraph, ScheduledKernel, ScheduledNode,
    ScheduledNodeKind, StepNode, TensorTraffic, ValueResidency,
};

// ============================================================================
// Production Qwen4 Layer Geometry & Shared Helpers
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct ProjectionSpec {
    name: &'static str,
    k: usize,
    n: usize,
}

/// Full 5-projection Qwen4 decode layer (hidden=4096, qkv=6144, intermediate=14336).
const QWEN4_LAYER_PROJECTIONS: [ProjectionSpec; 5] = [
    ProjectionSpec {
        name: "qwen4_qkv_proj",
        k: 4096,
        n: 6144,
    },
    ProjectionSpec {
        name: "qwen4_o_proj",
        k: 4096,
        n: 4096,
    },
    ProjectionSpec {
        name: "qwen4_gate_proj",
        k: 4096,
        n: 14336,
    },
    ProjectionSpec {
        name: "qwen4_up_proj",
        k: 4096,
        n: 14336,
    },
    ProjectionSpec {
        name: "qwen4_down_proj",
        k: 14336,
        n: 4096,
    },
];

#[cfg(feature = "live-cuda")]
const QWEN4_NUM_LAYERS: f64 = 36.0;
const RESIDENT_NVFP4_FORMAT: &str = "nvfp4g16a4";

fn sm120_target() -> DeviceSpec {
    let exact = |v: f64, u: RateUnits| {
        EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
    };
    DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0xC0; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: vec![],
            packed_dots: vec![],
            storage: StorageCapabilities {
                workgroup_16bit: true,
                ..StorageCapabilities::default()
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
            max_smem_bytes_per_cta: 96 * 1024,
            max_static_smem_bytes_per_cta: 96 * 1024,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [i32::MAX as u32, 65535, 65535],
            min_buffer_alignment_bytes: 256,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::CudaPtx {
            sm_arch: 120,
            ptx_major: 8,
            ptx_minor: 7,
        },
        OnChipHierarchySpec {
            memory_levels: vec![
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Workgroup,
                    level_name: "workgroup".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: Some(128 * 1024),
                    effective_knee_bytes: Some(96 * 1024),
                    shared_pool_id: None,
                    sustained_bw: exact(12000.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(15.0, RateUnits::NsPerEvent),
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::L2,
                    level_name: "l2".into(),
                    backing: MemoryBackingKind::CacheBacked,
                    capacity_bytes: Some(96 * 1024 * 1024),
                    effective_knee_bytes: Some(96 * 1024 * 1024),
                    shared_pool_id: None,
                    sustained_bw: exact(5400.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(120.0, RateUnits::NsPerEvent),
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Dram,
                    level_name: "dram".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: None,
                    effective_knee_bytes: None,
                    shared_pool_id: None,
                    sustained_bw: exact(1792.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(280.0, RateUnits::NsPerEvent),
                },
            ],
            shared_pools: vec![],
            service_rates: vec![
                EmpiricalServiceRate {
                    service: HardwareServiceKind::VectorCompute,
                    operation: "fp32_fma".into(),
                    timing_boundary: TimingBoundary::Device,
                    rate: exact(104_800.0, RateUnits::OpsPerNs),
                    intercept_ns: None,
                },
                EmpiricalServiceRate {
                    service: HardwareServiceKind::MatrixCompute,
                    operation: "mma".into(),
                    timing_boundary: TimingBoundary::Device,
                    rate: exact(419_000.0, RateUnits::OpsPerNs),
                    intercept_ns: None,
                },
            ],
            barrier_overhead_ns: exact(15.0, RateUnits::NsPerEvent),
            launch_overhead_ns: exact(1800.0, RateUnits::NsPerEvent),
            mode_edge_timings: vec![],
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..170).collect(),
        },
    )
    .expect("valid SM120 DeviceSpec")
}

fn build_contract_program() -> LoopProgram {
    LoopProgram {
        source_hash: 0x0409_6001,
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
    }
}

/// Derive an SM120 register-only `NativeUnpack { E2M1 -> F16x2 }` decode recipe
/// for `format_name` directly from `seismic_operand`.
fn build_nvfp4_decode_recipe(format_name: &str) -> (OperandFormat, ExecutableOperandRecipe) {
    let fmt = OperandFormat::from_registry_name(format_name)
        .unwrap_or_else(|e| panic!("failed to resolve `{format_name}`: {e}"));
    let sm120_caps = TargetCapabilities::from_backend(
        BackendTarget::Cuda {
            sm_arch: 120,
            has_nvfp4_mma: true,
            has_dp4a: true,
            has_bf16: true,
        },
        1,
    );
    let mut recipe = derive_recipes(&fmt, sm120_caps)
        .into_iter()
        .find(|r| {
            matches!(
                r.view(),
                OperandView::NativeUnpack {
                    from: NarrowCode::E2M1,
                    to: PackedFloat::F16x2,
                }
            )
        })
        .unwrap_or_else(|| panic!("no SM120 NativeUnpack(E2M1->F16x2) recipe for `{format_name}`"));
    if recipe.fold().is_none() {
        recipe = ExecutableOperandRecipe::try_new(
            fmt.clone(),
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
        .expect("NVFP4 decode recipe with UE4M3 group fold");
    }
    (fmt, recipe)
}

/// Build a zero-SMEM, 1-warp-per-output-row (`block = [32, 1, 1]`, `grid = [N, 1, 1]`)
/// `CompiledArtifact` for `M=1` NVFP4 decode GEMV.
fn build_nvfp4_gemv_artifact(
    prog: &LoopProgram,
    recipe: ExecutableOperandRecipe,
    n_rows: usize,
    k_elems: usize,
) -> CompiledArtifact {
    let mut builder = PlanBuilder::new(prog, sm120_target());
    builder
        .push_kernel(
            ScheduledGraph {
                nodes: vec![ScheduledNode {
                    work_domains: vec![WorkDomainId(0)],
                    kind: ScheduledNodeKind::Contract {
                        contract_map: None,
                        stmts: vec![StmtId(0)],
                        recipes: operands::projection(seismic_operand::DType::F16, recipe),
                        tile_m: 1,
                        tile_n: 1,
                        tile_k: k_elems as u32,
                        stages: 1,
                        use_cp_async: false,
                        streaming_loads: true,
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
            },
            DispatchGrid::Direct([
                SymExpr::Const(n_rows as i64),
                SymExpr::Const(1),
                SymExpr::Const(1),
            ]),
            [32, 1, 1],
            ResourceBudget {
                regs_per_thread: 64,
                smem_bytes: 0,
                min_ctas_per_sm: 2,
                required_subgroup_size: Some(32),
            },
        )
        .expect("push NVFP4 GEMV kernel");
    builder
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish NVFP4 GEMV artifact")
}

fn first_kernel(artifact: &CompiledArtifact) -> &ScheduledKernel {
    match &artifact.step_graph().nodes()[0] {
        StepNode::Kernel(k) => k,
        _ => panic!("expected StepNode::Kernel at node 0"),
    }
}

fn lower_nvfp4_gemv_ptx(kernel: &ScheduledKernel, k_elems: usize, entry_name: &str) -> PtxModule {
    // Both live callers bind resident W and F16 X at CUDA allocation origins,
    // followed by the guarded F32 output. The recipe describes W's packing.
    let [w, x, y] = [TensorId(0), TensorId(1), TensorId(2)];
    let ctx = LoweringContext {
        abi: AbiLayout {
            tensor_ordinals: HashMap::from([(w, 0), (x, 1), (y, 2)]),
            tensor_dtypes: HashMap::from([(x, DType::F16), (y, DType::F32)]),
            tensor_origin_aligned_16b: [w, x].into(),
            m_extent: Some(1),
            k_extent: Some(k_elems as u32),
            ..Default::default()
        },
        ..Default::default()
    };
    let emitter = PtxEmitter::new(PtxArch::Sm120, entry_name, ctx.direct_launch_abi());
    lower_scheduled_kernel(&emitter, kernel, &ctx)
        .unwrap_or_else(|e| panic!("failed to lower `{entry_name}` PTX: {e}"));
    emitter.finish_module()
}

fn nvfp4_weight_bytes(fmt: &OperandFormat, n_rows: usize, k_elems: usize) -> usize {
    let epb = fmt.elems_per_block() as usize;
    let bpb = fmt.bytes_per_block() as usize;
    assert_eq!(k_elems % epb, 0, "K={k_elems} must be a multiple of block elems {epb}");
    n_rows * (k_elems / epb) * bpb
}

/// Build a deterministic resident `nvfp4g16a4` block (`[words: 32 Sequential][scales: 4 UE4M3]`)
/// with bit 7 of every UE4M3 scale guaranteed clear.
fn make_resident_nvfp4_block(block_id: usize) -> [u8; 36] {
    // Valid UE4M3 scales in [0.5, 2.0] with bit 7 strictly clear:
    // 0x30=0.5, 0x32=0.625, 0x34=0.75, 0x36=0.875, 0x38=1.0, 0x3A=1.25, 0x3C=1.5, 0x40=2.0.
    const SCALE_PALETTE: [u8; 8] = [0x30, 0x32, 0x34, 0x36, 0x38, 0x3A, 0x3C, 0x40];
    let mut blk = [0u8; 36];
    for byte_i in 0..32usize {
        let lo = ((block_id * 7 + byte_i * 3 + 1) % 16) as u8;
        let hi = ((block_id * 11 + byte_i * 5 + 2) % 16) as u8;
        blk[byte_i] = (hi << 4) | (lo & 0x0F);
    }
    for g in 0..4usize {
        blk[32 + g] = SCALE_PALETTE[(block_id * 3 + g) % SCALE_PALETTE.len()];
    }
    blk
}

/// Generate a full `[n_rows, k_elems]` resident `nvfp4g16a4` weight matrix and its
/// exact CPU reference output `y[r] = sum_k W[r, k] * x[k]`, decoding weights
/// exclusively through `OperandFormat::decode_block_from_planes` (single canonical
/// authority, zero local E2M1/UE4M3 decoders).
#[cfg(feature = "live-cuda")]
fn build_nvfp4_fixture(
    fmt: &OperandFormat,
    n_rows: usize,
    k_elems: usize,
    x_f32: &[f32],
    seed: usize,
) -> (Vec<u8>, Vec<f32>) {
    const POOL_SIZE: usize = 256;
    assert_eq!(x_f32.len(), k_elems);
    assert_eq!(fmt.elems_per_block(), 64);
    assert_eq!(fmt.bytes_per_block(), 36);

    let mut pool_bytes = [[0u8; 36]; POOL_SIZE];
    let mut pool_decoded = [[0.0f32; 64]; POOL_SIZE];
    for p in 0..POOL_SIZE {
        pool_bytes[p] = make_resident_nvfp4_block(seed * 257 + p);
        fmt.decode_block_from_planes(&pool_bytes[p], &mut pool_decoded[p])
            .expect("canonical decode_block_from_planes");
    }

    // Spot-check that `decode_block_from_planes` matches `decode_block_reference`
    // (delegating to `magnitude_ggml::reference::dequantize_block`) bit-for-bit.
    let mut ggml_ref = [0.0f32; 64];
    fmt.decode_block_reference(&pool_bytes[0], &mut ggml_ref)
        .expect("canonical decode_block_reference");
    assert_eq!(
        pool_decoded[0], ggml_ref,
        "decode_block_from_planes drifted from decode_block_reference"
    );

    let blocks_per_row = k_elems / 64;
    let row_stride_bytes = blocks_per_row * 36;
    let mut w_bytes = vec![0u8; n_rows * row_stride_bytes];
    let mut ref_y = vec![0.0f32; n_rows];

    // Precompute per-(pool_entry, block_col) dot products so assembling all 14336 rows
    // takes milliseconds while still giving every row a unique weight sequence.
    let mut pool_dots = vec![0.0f32; POOL_SIZE * blocks_per_row];
    for blk in 0..blocks_per_row {
        let x_slice = &x_f32[blk * 64..(blk + 1) * 64];
        for p in 0..POOL_SIZE {
            let mut dot = 0.0f32;
            let w_slice = &pool_decoded[p];
            for i in 0..64 {
                dot += w_slice[i] * x_slice[i];
            }
            pool_dots[blk * POOL_SIZE + p] = dot;
        }
    }

    for r in 0..n_rows {
        let row_dst = &mut w_bytes[r * row_stride_bytes..(r + 1) * row_stride_bytes];
        let mut sum = 0.0f32;
        for blk in 0..blocks_per_row {
            let p = (r * 17 + blk * 31 + seed * 13) % POOL_SIZE;
            row_dst[blk * 36..(blk + 1) * 36].copy_from_slice(&pool_bytes[p]);
            sum += pool_dots[blk * POOL_SIZE + p];
        }
        ref_y[r] = sum;
    }

    (w_bytes, ref_y)
}

/// Exact IEEE-754 half-precision (`f16`) encoder for deterministic activation vectors.
#[cfg(feature = "live-cuda")]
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

/// Probe the live GPU's physical streaming DRAM read bandwidth (or honor explicit
/// `SEISMIC_PEAK_HBM_GB_S`) and actual null-kernel CUDA Graph launch latency to
/// build a zero-SKU-table [`HardwareFloorSpec`].
#[cfg(feature = "live-cuda")]
fn probe_live_hardware_floor(runner: &CudaDirectRunner) -> HardwareFloorSpec {
    // 1. Measure actual empty/null-kernel CUDA Graph launch latency on the device
    //    (zero hardcoded launch-floor constants).
    let null_ptx = PtxEmitter::new(
        PtxArch::Sm120,
        "null_launch_probe",
        seismic_codegen::DirectLaunchAbi::new(0, 0),
    )
    .finish_module();
    let (null_loaded, _) = runner
        .load_ptx(&null_ptx, 0.0, None, CarveoutPolicy::MaxL1, false)
        .expect("compile null launch latency probe");
    let null_plan = LaunchPlan::direct([1, 1, 1], [1, 1, 1], 0, None)
        .expect("null probe launch plan");
    let null_args = BindArgs::new();
    let null_graph = runner
        .capture_step_graph(&[(&null_loaded, &null_plan, &null_args)])
        .expect("capture null-kernel CUDA Graph");
    let measured_launch_floor_ns = runner
        .replay_graph_timed(&null_graph, 20, 200)
        .expect("measure null-kernel CUDA Graph launch latency");
    assert!(
        measured_launch_floor_ns > 0.0 && measured_launch_floor_ns.is_finite(),
        "measured null-kernel launch latency must be positive and finite, got {measured_launch_floor_ns}"
    );

    if let Ok(raw) = std::env::var("SEISMIC_PEAK_HBM_GB_S") {
        if let Ok(bw) = raw.trim().parse::<f64>() {
            if bw > 0.0 && bw.is_finite() {
                return HardwareFloorSpec {
                    device_name: "explicit-env-hbm-spec".to_string(),
                    peak_hbm_gb_s: Some(bw),
                    peak_compute_tflops: None,
                    io_floor_ns: None,
                    launch_floor_ns: Some(measured_launch_floor_ns),
                };
            }
        }
    }

    // 2. Measure live streaming DRAM read ceiling on a 256 MiB non-zero buffer (exceeding
    //    RTX 5090's 96 MB L2 cache) using 128-bit streaming `v4.u32` loads where EVERY thread
    //    reduces into shared memory and EVERY CTA writes its reduced sum to `sink[ctaid_x]`
    //    (verified non-zero on host so ptxas cannot DCE any of the 256 MiB reads).
    let probe_bytes: usize = 256 * 1024 * 1024;
    let threads_per_block: u32 = 256;
    let vecs_per_thread: u32 = 16; // 16 * 16 B = 256 B per thread
    let total_vecs = (probe_bytes / 16) as u32;
    let grid_x = total_vecs / (threads_per_block * vecs_per_thread);
    assert_eq!(
        (grid_x * threads_per_block * vecs_per_thread) as usize * 16,
        probe_bytes
    );

    let emitter = PtxEmitter::new(
        PtxArch::Sm120,
        "dram_stream_read_probe",
        seismic_codegen::DirectLaunchAbi::new(2, 0),
    );
    {
        let src = emitter.load_buf_base(0);
        let sink = emitter.load_buf_base(1);
        let cta_x = emitter.ctaid_x();
        let tid_x = emitter.tid_x();
        let tid = emitter.add_u32(
            emitter.mul_u32(cta_x, emitter.const_u32(threads_per_block)),
            tid_x,
        );
        let stride_bytes = emitter.const_u32(grid_x * threads_per_block * 16);
        let init_off = emitter.mul_u32(tid, emitter.const_u32(16));
        let acc = emitter.alloc_u32(emitter.const_u32(0));
        let limit = emitter.const_u32(probe_bytes as u32);
        emitter
            .for_loop_u32(init_off, limit, stride_bytes, Some(4), |b, off| {
                let window = seismic_codegen::Window16B::verified(
                    src, off, "aligned DRAM probe base and 16-byte lane stride",
                );
                let v = b.ld_global_v4_u32(window, true);
                let s01 = b.add_u32(v[0], v[1]);
                let s23 = b.add_u32(v[2], v[3]);
                b.assign_u32(acc, b.add_u32(acc, b.add_u32(s01, s23)));
                Ok(())
            })
            .expect("emit DRAM probe loop");

        // Intra-CTA shared-memory reduction so every thread's loads contribute to
        // `sink[ctaid_x]` (preventing ptxas DCE of any thread or CTA).
        let smem = emitter.shared_alloc("probe_cta_reduce", 4, threads_per_block * 4);
        let my_smem_off = emitter.add_u32(smem, emitter.shl_u32(tid_x, emitter.const_u32(2)));
        emitter.st_shared_u32(my_smem_off, acc);
        emitter.barrier();

        let is_tid0 = emitter.cmp_u32(seismic_codegen::SimtCmp::Eq, tid_x, emitter.const_u32(0));
        emitter
            .if_else(
                is_tid0,
                |b| {
                    let cta_sum = b.alloc_u32(b.const_u32(0));
                    b.for_loop_u32(
                        b.const_u32(0),
                        b.const_u32(threads_per_block),
                        b.const_u32(1),
                        None,
                        |b, lane| {
                            let l_off = b.add_u32(smem, b.shl_u32(lane, b.const_u32(2)));
                            let part = b.ld_shared_u32(l_off);
                            b.assign_u32(cta_sum, b.add_u32(cta_sum, part));
                            Ok(())
                        },
                    )?;
                    let sink_off = b.shl_u32(cta_x, b.const_u32(2));
                    b.st_global_u32(sink, sink_off, cta_sum);
                    Ok(())
                },
                |_| Ok(()),
            )
            .expect("emit DRAM probe per-CTA sink store");
    }
    let ptx = emitter.finish_module();
    let (loaded, _) = runner
        .load_ptx(&ptx, 0.0, None, CarveoutPolicy::Default, true)
        .expect("compile DRAM bandwidth probe");
    let src_init = vec![1u32; probe_bytes / 4];
    let d_src = runner.upload_slice(&src_init).expect("upload probe src");
    let d_sink = runner
        .alloc_device_bytes((grid_x as usize) * 4)
        .expect("alloc probe per-CTA sink");
    let plan = LaunchPlan::direct([grid_x, 1, 1], [threads_per_block, 1, 1], threads_per_block * 4, None)
        .expect("probe launch plan");
    let args = BindArgs::new()
        .with_buffer(0, &d_src)
        .with_buffer(1, &d_sink);
    let probe_ns = runner
        .launch_timed(&loaded, &plan, &args, 5, 25)
        .expect("timed DRAM bandwidth probe");

    let sink_host: Vec<u32> = runner
        .download_vec(&d_sink, grid_x as usize)
        .expect("download DRAM probe per-CTA sink");
    let expected_cta_sum = threads_per_block * vecs_per_thread * 4;
    assert!(
        sink_host.iter().all(|&v| v == expected_cta_sum && v != 0),
        "DRAM bandwidth probe sink mismatch (expected every CTA to reduce to {expected_cta_sum})"
    );
    let measured_gb_s = (probe_bytes as f64) / probe_ns;

    HardwareFloorSpec {
        device_name: "measured-live-cuda".to_string(),
        peak_hbm_gb_s: Some(measured_gb_s),
        peak_compute_tflops: None,
        io_floor_ns: None,
        launch_floor_ns: Some(measured_launch_floor_ns),
    }
}

// ============================================================================
// Non-Ignored Host Test (macOS + Linux, no GPU required)
// ============================================================================

#[test]
fn qwen4_layer_plan_and_ptx_emission_host_check() {
    let prog = build_contract_program();

    // 1. Verify canonical `nvfp4g16a4` block decoding matches `magnitude_ggml::reference`
    //    bit-for-bit, and that both `nvfp4g16a4` and `nvfp4g16a4@mma16` resolve & lower cleanly.
    let (fmt, _) = build_nvfp4_decode_recipe(RESIDENT_NVFP4_FORMAT);
    assert_eq!(fmt.elems_per_block(), 64);
    assert_eq!(fmt.bytes_per_block(), 36);
    for blk_id in 0..8usize {
        let blk = make_resident_nvfp4_block(blk_id);
        let mut from_planes = [0.0f32; 64];
        let mut from_ref = [0.0f32; 64];
        fmt.decode_block_from_planes(&blk, &mut from_planes)
            .expect("decode_block_from_planes");
        fmt.decode_block_reference(&blk, &mut from_ref)
            .expect("decode_block_reference");
        assert_eq!(
            from_planes, from_ref,
            "nvfp4g16a4 block {blk_id} plane decode must match ggml reference bit-for-bit"
        );
    }

    // Verify `nvfp4g16a4@mma16` also lowers cleanly to SM120 PTX with the exact floor ISA.
    let (_, mma16_recipe) = build_nvfp4_decode_recipe("nvfp4g16a4@mma16");
    let mma16_artifact = build_nvfp4_gemv_artifact(&prog, mma16_recipe, 4096, 4096);
    let mma16_ptx = lower_nvfp4_gemv_ptx(first_kernel(&mma16_artifact), 4096, "qwen4_mma16_check").ptx;
    assert!(mma16_ptx.contains(".target sm_120a"));
    assert!(mma16_ptx.contains("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B."));
    assert!(mma16_ptx.contains("cvt.rn.f16x2.e2m1x2"));
    assert!(mma16_ptx.contains("fma.rn.f16x2"));
    assert!(!mma16_ptx.contains(".shared"));
    assert!(!mma16_ptx.contains("cp.async"));

    // 2. Verify all 5 production Qwen4 decode projections: plan, carveout, ABI, and PTX ISA.
    let mut total_weight_bytes: u64 = 0;
    let mut total_act_bytes: u64 = 0;
    let mut total_out_bytes: u64 = 0;
    let mut total_flops: u64 = 0;

    for (idx, proj) in QWEN4_LAYER_PROJECTIONS.iter().enumerate() {
        let (_, recipe) = build_nvfp4_decode_recipe(RESIDENT_NVFP4_FORMAT);
        let artifact = build_nvfp4_gemv_artifact(&prog, recipe, proj.n, proj.k);
        let bound = artifact
            .bind(InvocationId(100 + idx as u64), vec![])
            .expect("bind Qwen4 projection");
        let kernel = first_kernel(&artifact);
        let plan = LaunchPlan::from_scheduled_kernel(kernel, &bound, &HashMap::new(), None)
            .expect("derive LaunchPlan");

        assert_eq!(plan.grid, [proj.n as u32, 1, 1], "{}", proj.name);
        assert_eq!(plan.block, [32, 1, 1], "{}", proj.name);
        assert_eq!(plan.carveout, CarveoutPolicy::MaxL1, "{}", proj.name);
        assert_eq!(plan.carveout.cuda_carveout_value(), 0, "{}", proj.name);

        let module = lower_nvfp4_gemv_ptx(kernel, proj.k, proj.name);
        let sig = &module.signature;
        let ptx = &module.ptx;
        assert_eq!(sig.entry_name, proj.name);
        assert_eq!(
            sig.params,
            vec![
                PtxParam::Buf(0),
                PtxParam::Buf(1),
                PtxParam::Buf(2),
                PtxParam::RuntimeWords { bytes: 8 },
                PtxParam::RuntimeScalarResults,
            ],
            "{} ABI params",
            proj.name
        );

        // Bind check: all 3 buffer ordinals + DirectLaunchAbi words/results resolve cleanly.
        let mut resolved = unsafe {
            BindArgs::new()
                .with_raw_buffer(0, 0x1000)
                .with_raw_buffer(1, 0x2000)
                .with_raw_buffer(2, 0x3000)
        }
        .resolve(sig)
        .expect("resolve 3 buffer args");
        assert_eq!(resolved.as_param_ptrs().len(), 5);

        // Floor ISA invariants: SM120a, streaming L2::evict_first loads, 128-bit v4.u32
        // activation loads, native E2M1 unpack, F16x2 FMA, 4 F32 accumulators, 0 SMEM,
        // 0 cp.async, 0 add.u64 inside K-loop.
        assert!(ptx.contains(".target sm_120a"), "{} missing sm_120a", proj.name);
        assert!(ptx.contains(".maxntid 32, 1, 1"), "{} missing .maxntid", proj.name);
        assert!(ptx.contains(".minnctapersm 2"), "{} missing .minnctapersm", proj.name);
        assert!(
            ptx.contains("createpolicy.fractional.L2::evict_first.b64"),
            "{} missing L2::evict_first policy",
            proj.name
        );
        assert!(
            ptx.contains("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B."),
            "{} missing streaming L2::256B weight load",
            proj.name
        );
        assert!(
            ptx.contains("cvt.rn.f16x2.e2m1x2"),
            "{} missing native E2M1 unpack",
            proj.name
        );
        assert!(
            ptx.contains("fma.rn.f16x2"),
            "{} missing packed F16x2 FMA",
            proj.name
        );
        assert!(!ptx.contains(".shared"), "{} must emit 0 SMEM", proj.name);
        assert!(!ptx.contains("cp.async"), "{} must emit 0 cp.async", proj.name);

        let loop_start = ptx.find("L_for_head_0:").expect("K-loop header");
        let loop_end = ptx.find("L_for_exit_1:").expect("K-loop exit");
        let k_loop = &ptx[loop_start..loop_end];
        assert!(
            !k_loop.contains("add.u64"),
            "{} K-loop must have 0 64-bit pointer increments",
            proj.name
        );
        assert_eq!(
            k_loop.matches("ld.global.v4.u32").count(),
            4,
            "{} K-loop must issue 4x 128-bit v4.u32 activation loads",
            proj.name
        );
        assert_eq!(
            k_loop.matches("fma.rn.f32").count(),
            4,
            "{} K-loop must maintain 4 independent F32 accumulators",
            proj.name
        );

        total_weight_bytes += nvfp4_weight_bytes(&fmt, proj.n, proj.k) as u64;
        total_act_bytes += (proj.k * 2) as u64;
        total_out_bytes += (proj.n * 4) as u64;
        total_flops += (2 * proj.n * proj.k) as u64;
    }

    // Exact resident `nvfp4g16a4` weight footprint for 1 Qwen4 layer:
    // (6144*4096 + 4096*4096 + 3*14336*4096) / 64 * 36 = 122,683,392 bytes (~122.68 MB).
    assert_eq!(total_weight_bytes, 122_683_392);

    // 3. Verify FloorLedger accounting with an explicit struct-literal HardwareFloorSpec
    //    (zero SKU-name tables) and strict compile-time separation.
    let mut pb = PlanBuilder::new(&prog, sm120_target());
    pb.mark_domain_eliminated(WorkDomainId(0), "host floor ledger check".into())
        .expect("eliminate");
    let ledger_artifact = pb
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish");
    let bound = ledger_artifact.bind(InvocationId(900), vec![]).expect("bind");

    let traffic = TrafficTotals::from_per_tensor(vec![
        TensorTraffic {
            tensor: TensorId(0),
            read_bytes: total_weight_bytes,
            write_bytes: 0,
        },
        TensorTraffic {
            tensor: TensorId(1),
            read_bytes: total_act_bytes,
            write_bytes: 0,
        },
        TensorTraffic {
            tensor: TensorId(2),
            read_bytes: 0,
            write_bytes: total_out_bytes,
        },
    ]);
    let explicit_spec = HardwareFloorSpec {
        device_name: "explicit-1000gbs-spec".to_string(),
        peak_hbm_gb_s: Some(1000.0),
        peak_compute_tflops: Some(500.0),
        io_floor_ns: None,
        launch_floor_ns: Some(1_500.0),
    };
    let expected_floor_ns = (traffic.total_bytes() as f64) / 1000.0;
    let simulated_gpu_ns = expected_floor_ns * 1.25;
    let compile = CompileTiming {
        ptx_emit_ns: 500_000.0,
        ptxas_ns: 80_000_000.0,
        module_load_ns: 2_000_000.0,
    };
    let report = build_execution_report(
        &bound,
        explicit_spec,
        traffic,
        total_flops,
        simulated_gpu_ns,
        PtxasStats {
            registers_per_thread: Some(48),
            static_smem_bytes: Some(0),
            spill_store_bytes: 0,
            spill_load_bytes: 0,
        },
        compile,
        0,
        0,
    );
    assert_eq!(report.receipt.observed_wall_ns(), Some(simulated_gpu_ns));
    assert!((report.ledger.unpadded_bytes_floor_ns - expected_floor_ns).abs() < 1e-6);
    match report.ledger.gap {
        ExecutionGap::Ratio(r) => assert!(
            (r - 1.25).abs() < 1e-12,
            "expected ExecutionGap::Ratio(~1.25), got {r}"
        ),
        other => panic!("expected ExecutionGap::Ratio(~1.25), got {other:?}"),
    }
    assert_eq!(report.ledger.ptxas.total_spill_bytes(), 0);

    // Guarded sentinel buffer sanity check on production N=4096 output size.
    let guarded = GuardedF32Buffer::new(4096, 64);
    assert_eq!(guarded.total_elems(), 4096 + 128);
    assert_eq!(guarded.payload_byte_offset(), 256);
}

// ============================================================================
// Live-Silicon Blackwell Floor & Parity Benchmarks (`--features live-cuda`)
// ============================================================================

/// Live GPU Test 1:
/// Production Qwen4 `M=1, N=4096, K=4096` resident `nvfp4g16a4` decode GEMV
/// compiled directly through `lower_scheduled_kernel` + `PtxEmitter(Sm120)` ->
/// `ptxas -O3` -> `CudaDirectRunner` with `CarveoutPolicy::MaxL1` and L2
/// persisting window on activations.
#[cfg(feature = "live-cuda")]
#[test]
fn live_cuda_qwen4_nvfp4_gemv_floor_4096x4096() {
    let runner = CudaDirectRunner::open(0).expect("open CUDA device 0");
    let dev = runner.device_info();
    assert!(
        dev.sm_major >= 12,
        "live_cuda_qwen4_nvfp4_gemv_floor_4096x4096 requires SM120+ (Blackwell), got SM{}{}",
        dev.sm_major,
        dev.sm_minor
    );

    let floor_spec = probe_live_hardware_floor(&runner);
    let (n_rows, k_elems) = (4096usize, 4096usize);
    let prog = build_contract_program();
    let (fmt, recipe) = build_nvfp4_decode_recipe(RESIDENT_NVFP4_FORMAT);
    let artifact = build_nvfp4_gemv_artifact(&prog, recipe, n_rows, k_elems);
    let bound = artifact.bind(InvocationId(1), vec![]).expect("bind 4096x4096");
    let kernel = first_kernel(&artifact);

    let t_emit = Instant::now();
    let ptx = lower_nvfp4_gemv_ptx(kernel, k_elems, "qwen4_nvfp4_gemv_4096x4096");
    let ptx_emit_ns = t_emit.elapsed().as_secs_f64() * 1e9;

    // Exact-in-f16 activation vector and canonical `decode_block_from_planes` reference.
    let x_f32: Vec<f32> = (0..k_elems)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.125)
        .collect();
    let x_f16: Vec<u16> = x_f32.iter().map(|&v| f32_to_f16_bits(v)).collect();
    let (w_bytes, ref_y) = build_nvfp4_fixture(&fmt, n_rows, k_elems, &x_f32, 1);

    let d_w = runner.upload_slice(&w_bytes).expect("upload 4096x4096 W");
    let d_x = runner.upload_slice(&x_f16).expect("upload 4096 X");
    let guarded_y = GuardedF32Buffer::new(n_rows, 64);
    let d_y = runner.upload_slice(&guarded_y.data).expect("upload guarded Y");

    let l2 = L2PersistPolicy::new(
        d_x.device_ptr(),
        x_f16.len() * 2,
        1.0,
        (x_f16.len() * 2).max(4096),
    )
    .expect("L2 persist policy on activations");
    let plan = LaunchPlan::from_scheduled_kernel(kernel, &bound, &HashMap::new(), Some(l2))
        .expect("derive LaunchPlan");
    assert_eq!(plan.carveout, CarveoutPolicy::MaxL1);

    let (loaded, compile_timing) = runner
        .load_ptx(&ptx, ptx_emit_ns, None, plan.carveout, true)
        .expect("compile & load SM120 Qwen4 4096x4096 NVFP4 PTX");
    assert_eq!(
        loaded.stats.total_spill_bytes(),
        0,
        "4096x4096 NVFP4 GEMV must have 0 register spills"
    );

    let bind_args = BindArgs::new()
        .with_buffer(0, &d_w)
        .with_buffer(1, &d_x)
        .with_buffer_offset(2, &d_y, guarded_y.payload_byte_offset());

    let gpu_ns = runner
        .launch_timed(&loaded, &plan, &bind_args, 20, 200)
        .expect("timed 4096x4096 NVFP4 GEMV");

    let downloaded_y: Vec<f32> = runner
        .download_vec(&d_y, guarded_y.total_elems())
        .expect("download Y");
    let payload_y = guarded_y
        .verify_and_payload(&downloaded_y)
        .expect("4096x4096 output sentinels intact");
    let max_err = verify_f32_parity(payload_y, &ref_y, 5e-2, 2e-2)
        .expect("4096x4096 NVFP4 numerical parity");

    let traffic = TrafficTotals::from_per_tensor(vec![
        TensorTraffic {
            tensor: TensorId(0),
            read_bytes: w_bytes.len() as u64,
            write_bytes: 0,
        },
        TensorTraffic {
            tensor: TensorId(1),
            read_bytes: (x_f16.len() * 2) as u64,
            write_bytes: 0,
        },
        TensorTraffic {
            tensor: TensorId(2),
            read_bytes: 0,
            write_bytes: (n_rows * 4) as u64,
        },
    ]);
    let report = build_execution_report(
        &bound,
        floor_spec.clone(),
        traffic,
        (2 * n_rows * k_elems) as u64,
        gpu_ns,
        loaded.stats,
        compile_timing,
        0,
        0,
    );

    eprintln!(
        "[live_cuda_qwen4_nvfp4_gemv_4096x4096] device={} fmt={} N={n_rows} K={k_elems} bytes={:.2}MB gpu={:.2} us achieved={:.2} GB/s ceiling={:.2} GB/s gap={:?} max_err={max_err:.2e} regs={:?} spills={}B carveout={:?} compile_ptxas={:.2} ms",
        dev.name,
        RESIDENT_NVFP4_FORMAT,
        (report.ledger.traffic.total_bytes() as f64) / 1e6,
        gpu_ns / 1e3,
        report.ledger.achieved_gb_s,
        floor_spec.peak_hbm_gb_s.unwrap_or(0.0),
        report.ledger.gap,
        report.ledger.ptxas.registers_per_thread,
        report.ledger.ptxas.total_spill_bytes(),
        loaded.carveout,
        report.compile.ptxas_ns / 1e6,
    );
    assert_eq!(report.receipt.observed_wall_ns(), Some(gpu_ns));
    assert_eq!(report.ledger.ptxas.total_spill_bytes(), 0);
}

/// Live GPU Test 2:
/// 5-projection NVFP4 decode GEMV microbenchmark (QKV 4096->6144, O 4096->4096,
/// Gate 4096->14336, Up 4096->14336, Down 14336->4096; ~122.7 MB resident
/// `nvfp4g16a4` weights — projections only, excluding attention, norms, RoPE,
/// activations, and inter-projection dataflow) scheduled as a single 5-kernel
/// `CompiledArtifact`, captured into a `CapturedStepGraph`, replayed via
/// `replay_graph_timed`, and retired directly via the scheduled 5-kernel artifact.
#[cfg(feature = "live-cuda")]
#[test]
fn live_cuda_qwen4_five_projection_nvfp4_microbenchmark_cuda_graph() {
    let runner = CudaDirectRunner::open(0).expect("open CUDA device 0");
    let dev = runner.device_info();
    assert!(
        dev.sm_major >= 12,
        "live_cuda_qwen4_five_projection_nvfp4_microbenchmark_cuda_graph requires SM120+ (Blackwell), got SM{}{}",
        dev.sm_major,
        dev.sm_minor
    );

    let floor_spec = probe_live_hardware_floor(&runner);
    let (fmt, _) = build_nvfp4_decode_recipe(RESIDENT_NVFP4_FORMAT);

    // Build ONE real 5-kernel `LoopProgram` + `CompiledArtifact` covering all 5
    // NVFP4 projections so the exact scheduled 5-kernel artifact is executed and retired.
    let five_proj_prog = LoopProgram {
        source_hash: 0x0409_6005,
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
        work_domains: (0..QWEN4_LAYER_PROJECTIONS.len())
            .map(|i| WorkDomainRecord {
                id: WorkDomainId(i as u32),
                kind: WorkDomainKind::Contraction,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            })
            .collect(),
    };
    let mut pb = PlanBuilder::new(&five_proj_prog, sm120_target());
    for (idx, &proj) in QWEN4_LAYER_PROJECTIONS.iter().enumerate() {
        let (_, recipe) = build_nvfp4_decode_recipe(RESIDENT_NVFP4_FORMAT);
        pb.push_kernel(
            ScheduledGraph {
                nodes: vec![ScheduledNode {
                    work_domains: vec![WorkDomainId(idx as u32)],
                    kind: ScheduledNodeKind::Contract {
                        contract_map: None,
                        stmts: vec![StmtId(idx as u32)],
                        recipes: operands::projection(seismic_operand::DType::F16, recipe),
                        tile_m: 1,
                        tile_n: 1,
                        tile_k: proj.k as u32,
                        stages: 1,
                        use_cp_async: false,
                        streaming_loads: true,
                        smem_swizzle: None,
                    },
                    mapping: ExecutionMapping::GpuSimt {
                        cta_axes: [0, 1, 2],
                        warp_axis: 0,
                        lane_axis: 1,
                    },
                    outputs: vec![ResultEdge {
                        val: ValId(idx as u32),
                        residency: ValueResidency::Global(TensorId(2)),
                        consumers: vec![],
                    }],
                }],
            },
            DispatchGrid::Direct([
                SymExpr::Const(proj.n as i64),
                SymExpr::Const(1),
                SymExpr::Const(1),
            ]),
            [32, 1, 1],
            ResourceBudget {
                regs_per_thread: 64,
                smem_bytes: 0,
                min_ctas_per_sm: 2,
                required_subgroup_size: Some(32),
            },
        )
        .unwrap_or_else(|e| panic!("push `{}` kernel: {e}", proj.name));
    }
    let five_proj_artifact = pb
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish 5-projection NVFP4 microbenchmark artifact");
    let bound = five_proj_artifact
        .bind(InvocationId(2), vec![])
        .expect("bind 5-projection NVFP4 microbenchmark artifact");

    // Shared activation vectors for K=4096 (QKV/O/Gate/Up) and K=14336 (Down).
    let x_4096_f32: Vec<f32> = (0..4096usize)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.125)
        .collect();
    let x_14336_f32: Vec<f32> = (0..14336usize)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.125)
        .collect();
    let x_4096_f16: Vec<u16> = x_4096_f32.iter().map(|&v| f32_to_f16_bits(v)).collect();
    let x_14336_f16: Vec<u16> = x_14336_f32.iter().map(|&v| f32_to_f16_bits(v)).collect();

    let d_x_4096 = runner.upload_slice(&x_4096_f16).expect("upload x_4096");
    let d_x_14336 = runner.upload_slice(&x_14336_f16).expect("upload x_14336");

    struct PreparedProjection {
        spec: ProjectionSpec,
        loaded: LoadedKernel,
        plan: LaunchPlan,
        args: BindArgs,
        _d_w: support::driver::DeviceBuffer,
        d_y: support::driver::DeviceBuffer,
        guarded_y: GuardedF32Buffer,
        ref_y: Vec<f32>,
        weight_bytes: usize,
    }

    let mut prepared = Vec::with_capacity(QWEN4_LAYER_PROJECTIONS.len());
    let mut total_compile = CompileTiming::default();
    let mut max_regs: u32 = 0;

    for (idx, (&proj, step_node)) in QWEN4_LAYER_PROJECTIONS
        .iter()
        .zip(five_proj_artifact.step_graph().nodes().iter())
        .enumerate()
    {
        let kernel = match step_node {
            StepNode::Kernel(k) => k,
            other => panic!("expected StepNode::Kernel at {idx}, got {other:?}"),
        };

        let t_emit = Instant::now();
        let ptx = lower_nvfp4_gemv_ptx(kernel, proj.k, proj.name);
        let ptx_emit_ns = t_emit.elapsed().as_secs_f64() * 1e9;

        let plan = LaunchPlan::from_scheduled_kernel(kernel, &bound, &HashMap::new(), None)
            .expect("derive LaunchPlan");
        assert_eq!(plan.carveout, CarveoutPolicy::MaxL1);

        let (loaded, c) = runner
            .load_ptx(&ptx, ptx_emit_ns, None, plan.carveout, true)
            .unwrap_or_else(|e| panic!("failed to load `{}`: {e}", proj.name));
        assert_eq!(
            loaded.stats.total_spill_bytes(),
            0,
            "{} must have 0 register spills",
            proj.name
        );
        max_regs = max_regs.max(loaded.stats.registers_per_thread.unwrap_or(0));
        total_compile.ptx_emit_ns += c.ptx_emit_ns;
        total_compile.ptxas_ns += c.ptxas_ns;
        total_compile.module_load_ns += c.module_load_ns;

        let (x_f32, x_buf) = if proj.k == 4096 {
            (x_4096_f32.as_slice(), &d_x_4096)
        } else {
            (x_14336_f32.as_slice(), &d_x_14336)
        };
        let (w_bytes, ref_y) = build_nvfp4_fixture(&fmt, proj.n, proj.k, x_f32, idx + 10);
        let weight_bytes = w_bytes.len();
        let d_w = runner
            .upload_slice(&w_bytes)
            .unwrap_or_else(|e| panic!("upload `{}` W: {e}", proj.name));
        let guarded_y = GuardedF32Buffer::new(proj.n, 64);
        let d_y = runner
            .upload_slice(&guarded_y.data)
            .unwrap_or_else(|e| panic!("upload `{}` Y: {e}", proj.name));

        let args = BindArgs::new()
            .with_buffer(0, &d_w)
            .with_buffer(1, x_buf)
            .with_buffer_offset(2, &d_y, guarded_y.payload_byte_offset());

        prepared.push(PreparedProjection {
            spec: proj,
            loaded,
            plan,
            args,
            _d_w: d_w,
            d_y,
            guarded_y,
            ref_y,
            weight_bytes,
        });
    }

    // Capture all 5 projections into a single CUDA Graph and replay.
    let launches: Vec<(&LoadedKernel, &LaunchPlan, &BindArgs)> = prepared
        .iter()
        .map(|p| (&p.loaded, &p.plan, &p.args))
        .collect();
    let captured = runner
        .capture_step_graph(&launches)
        .expect("capture 5-projection NVFP4 microbenchmark CUDA Graph");
    assert_eq!(captured.kernel_count, 5);

    let microbench_gpu_ns = runner
        .replay_graph_timed(&captured, 10, 50)
        .expect("replay 5-projection NVFP4 microbenchmark CUDA Graph");

    // Verify all 5 outputs (sentinels + numerical parity against canonical decoder).
    let mut worst_err: f32 = 0.0;
    let mut total_weight_bytes: u64 = 0;
    let mut total_act_bytes: u64 = 0;
    let mut total_out_bytes: u64 = 0;
    let mut total_flops: u64 = 0;

    for p in &prepared {
        let downloaded: Vec<f32> = runner
            .download_vec(&p.d_y, p.guarded_y.total_elems())
            .unwrap_or_else(|e| panic!("download `{}` Y: {e}", p.spec.name));
        let payload = p
            .guarded_y
            .verify_and_payload(&downloaded)
            .unwrap_or_else(|e| panic!("`{}` sentinels corrupted: {e}", p.spec.name));
        let err = verify_f32_parity(payload, &p.ref_y, 5e-2, 2e-2)
            .unwrap_or_else(|e| panic!("`{}` parity mismatch: {e}", p.spec.name));
        worst_err = worst_err.max(err);
        total_weight_bytes += p.weight_bytes as u64;
        total_act_bytes += (p.spec.k * 2) as u64;
        total_out_bytes += (p.spec.n * 4) as u64;
        total_flops += (2 * p.spec.n * p.spec.k) as u64;
    }

    let traffic = TrafficTotals::from_per_tensor(vec![
        TensorTraffic {
            tensor: TensorId(0),
            read_bytes: total_weight_bytes,
            write_bytes: 0,
        },
        TensorTraffic {
            tensor: TensorId(1),
            read_bytes: total_act_bytes,
            write_bytes: 0,
        },
        TensorTraffic {
            tensor: TensorId(2),
            read_bytes: 0,
            write_bytes: total_out_bytes,
        },
    ]);
    let report = build_execution_report(
        &bound,
        floor_spec.clone(),
        traffic,
        total_flops,
        microbench_gpu_ns,
        PtxasStats {
            registers_per_thread: Some(max_regs),
            static_smem_bytes: Some(0),
            spill_store_bytes: 0,
            spill_load_bytes: 0,
        },
        total_compile,
        0,
        0,
    );

    let proj_only_36x_tok_s = 1e9 / (microbench_gpu_ns * QWEN4_NUM_LAYERS);
    eprintln!(
        "[live_cuda_qwen4_five_projection_nvfp4_microbenchmark] device={} fmt={} kernels={} weights={:.2}MB total={:.2}MB gpu={:.2} us achieved={:.2} GB/s ceiling={:.2} GB/s launch_floor={:.2} us gap={:?} proj_only_36x_rate={:.2} (5-projection GEMV microbenchmark only, excludes attention/norms/dataflow) max_err={worst_err:.2e} max_regs={max_regs} spills=0B compile_ptxas={:.2} ms",
        dev.name,
        RESIDENT_NVFP4_FORMAT,
        captured.kernel_count,
        (total_weight_bytes as f64) / 1e6,
        (report.ledger.traffic.total_bytes() as f64) / 1e6,
        microbench_gpu_ns / 1e3,
        report.ledger.achieved_gb_s,
        floor_spec.peak_hbm_gb_s.unwrap_or(0.0),
        floor_spec.launch_floor_ns.unwrap_or(0.0) / 1e3,
        report.ledger.gap,
        proj_only_36x_tok_s,
        report.compile.ptxas_ns / 1e6,
    );
    assert_eq!(report.receipt.observed_wall_ns(), Some(microbench_gpu_ns));
    assert_eq!(report.ledger.ptxas.total_spill_bytes(), 0);
}

#[path = "../../codegen/tests/contraction/operands.rs"]
mod operands;
