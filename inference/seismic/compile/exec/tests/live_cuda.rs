#![allow(
    clippy::disallowed_methods,
    reason = "integration tests spawn a host thread to test real post-issue delayed protocol publication"
)]

#[path = "support/cuda.rs"]
mod support;

use std::collections::HashMap;
#[cfg(feature = "live-cuda")]
use std::sync::atomic::Ordering;
#[cfg(feature = "live-cuda")]
use std::sync::Arc;
#[cfg(feature = "live-cuda")]
use std::time::{Duration, Instant};

use seismic_codegen::lower::{lower_scheduled_kernel, LoweringContext};
use seismic_codegen::ptx::{PtxArch, PtxEmitter};
use seismic_codegen::SimtBuilder;
use support::driver::{
    CUtensorMapDataType, CUtensorMapL2promotion, CUtensorMapSwizzle,
    CuStreamAttrValue,
};
#[cfg(feature = "live-cuda")]
use support::{CudaDirectRunner, CudaEvent, LoadedKernel};
use support::{
    build_execution_report, parse_ptxas_stats, verify_f32_parity, BindArgs,
    CarveoutPolicy, CompileTiming, ExecError, GuardedF32Buffer, HardwareFloorSpec, L2PersistPolicy,
    LaunchPlan, PtxParam, PtxasStats, TrafficTotals,
};
mod linear;
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::registry::dense;
use seismic_lang::types::DType;
#[cfg(feature = "live-cuda")]
use seismic_lang::intrinsics::AtomicOp;
#[cfg(feature = "live-cuda")]
use seismic_loop_ir::{
    MemoryOrdering, PhysicalView, PureBinaryOp, PureExpr, RegionParam, StorageAccess, StorageId,
    SyncScope, TensorDecl, TensorRole,
};
use seismic_loop_ir::{
    eval_program, Block, ControlScopeId, InterpArg, InterpTensor, PrecisionContract,
    LoopProgram, RegionValue, Stmt, StmtId, SymExpr, TensorId, ValId, WorkDomainId, WorkDomainKind,
    WorkDomainRecord, WorkDomainStatus,
};
use seismic_operand::{
    derive_recipes, repack_gguf_nvfp4, BackendTarget, DeviceCapabilities, DeviceSpec,
    DialectVersionFloor, EmpiricalRateInterval, EmpiricalServiceRate, GroupFold,
    HardExecutionLimits, HardwareServiceKind, HostNode, MatrixElem, MemoryBackingKind,
    MemoryLevelSpec, OnChipHierarchySpec, PhysicalIdentity, RateUnits, StorageCapabilities,
    SubgroupContract, SubgroupOps, TargetCapabilities, TimingBoundary,
    GGUF_NVFP4_BLOCK_BYTES, GGUF_NVFP4_BLOCK_ELEMS,
};
use seismic_operand::{
    DecodePlacement, ExecutableOperandRecipe, NarrowCode, OperandFormat, OperandView, PackedFloat,
};
#[cfg(feature = "live-cuda")]
use seismic_schedule::{ProtocolNode, SlotRingLayout};
use seismic_schedule::{
    BoundTensorView, DispatchGrid, ExecutionGap, ExecutionMapping, InvocationId, PlanBuilder,
    PlanOptimality, ResourceBudget, ResultEdge, ScheduledGraph, ScheduledNode,
    ScheduledNodeKind, StepNode, TensorTraffic, ValueResidency,
};

// ============================================================================
// Helpers
// ============================================================================

fn sm120_nvfp4_atom() -> seismic_operand::MatrixAtomSpec {
    seismic_operand::MatrixAtomSpec {
        m: 16,
        n: 8,
        k: 64,
        a: MatrixElem::NvFp4,
        b: MatrixElem::NvFp4,
        acc: MatrixElem::F32,
        scope: seismic_operand::MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(32),
        scale_support: seismic_operand::MatrixScaleSupport::BlockScaled {
            group_elems: 16,
            scale_vec_factor: 4,
            scale_format: seismic_operand::MatrixScaleFormat::Ue4m3,
        },
        layout: seismic_operand::MatrixLayoutTransparency::ExplicitLaneMap,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    }
}

fn sm120_target_with_nvfp4() -> DeviceSpec {
    let (id, mut caps, limits, floor, hier) = sm120_target().into_parts();
    caps.matrix_atoms.push(sm120_nvfp4_atom());
    DeviceSpec::try_new(id, caps, limits, floor, hier).expect("valid SM120 NVFP4 DeviceSpec")
}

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

// The synthetic contraction plans bind two CUDA allocation origins and
// one guarded F32 output. The scheduled recipes specify the packed inputs.
fn nvfp4_context(m: usize, n: usize, k: usize) -> LoweringContext {
    let [lhs, rhs, out] = [TensorId(0), TensorId(1), TensorId(2)];
    LoweringContext {
        abi: seismic_codegen::lower::AbiLayout {
            tensor_ordinals: HashMap::from([(lhs, 0), (rhs, 1), (out, 2)]),
            tensor_dtypes: HashMap::from([(out, DType::F32)]),
            tensor_origin_aligned_16b: [lhs, rhs].into(),
            m_extent: Some(m as u32),
            n_extent: Some(n as u32),
            k_extent: Some(k as u32),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn nvfp4_decode_context(n: usize, k: usize) -> LoweringContext {
    // Decode has only a weight recipe. X is a separate dense F16 vector.
    let mut ctx = nvfp4_context(1, n, k);
    ctx.abi.tensor_dtypes.insert(TensorId(1), DType::F16);
    ctx
}

fn build_dummy_program() -> LoopProgram {
    LoopProgram {
        source_hash: 0x5090_120A,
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

/// Exact IEEE-754 half-precision (`f16`) encoder for deterministic host test data.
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

/// Independent reference for the source's ordered f32 contraction.
fn eval_linear_oracle(m: usize, n: usize, k: usize, a: &[f32], w: &[f32]) -> Vec<f32> {
    assert_eq!(a.len(), m * k);
    assert_eq!(w.len(), n * k);
    let mut output = Vec::with_capacity(m * n);
    for row in a.chunks_exact(k) {
        for weight in w.chunks_exact(k) {
            output.push(row.iter().zip(weight).fold(0.0f32, |sum, (&x, &y)| x.mul_add(y, sum)));
        }
    }
    output
}

// ============================================================================
// Non-Ignored Host-Portable Unit & Pipeline Tests (macOS + Linux, no GPU)
// ============================================================================

#[test]
fn ptx_signature_parsing_matches_emitter_order_and_fails_closed() {
    let emitter = PtxEmitter::new(
        PtxArch::Sm120,
        "test_abi_kernel",
        seismic_codegen::DirectLaunchAbi::new(3, 4),
    );
    let b0 = emitter.load_buf_base(2);
    let _p_u32 = emitter.load_param_u32(0);
    let b1 = emitter.load_buf_base(0);
    let _p_f32 = emitter.load_param_f32(1);
    let _p_u64 = emitter.load_param_u64(3);
    let z = emitter.const_u32(0);
    let v = emitter.ld_global_f32(b0, z);
    emitter.st_global_f32(b1, z, v);
    let module = emitter.finish_module();

    let sig = &module.signature;
    assert_eq!(sig.entry_name, "test_abi_kernel");
    assert_eq!(
        sig.params,
        vec![
            PtxParam::Buf(0),
            PtxParam::Buf(1),
            PtxParam::Buf(2),
            PtxParam::RuntimeWords { bytes: 32 },
            PtxParam::RuntimeScalarResults,
        ]
    );

    // Complete binding succeeds in exact DirectLaunchAbi order.
    let args = unsafe {
        BindArgs::new()
            .with_raw_buffer(0, 0x1000)
            .with_raw_buffer(1, 0x1800)
            .with_raw_buffer(2, 0x2000)
    }
    .with_u32(0, 42)
    .with_f32(1, 1.5)
    .with_u64(3, 0xDEAD_BEEF_CAFE_BABE);
    let mut resolved = args.resolve(sig).expect("resolve bound args");
    assert_eq!(resolved.len(), 5);
    assert_eq!(resolved.as_param_ptrs().len(), 5);

    // Missing buffer ordinal fails closed.
    let incomplete = unsafe {
        BindArgs::new()
            .with_raw_buffer(0, 0x1000)
            .with_raw_buffer(1, 0x1800)
    }
    .with_u32(0, 42);
    let err = incomplete.resolve(sig).unwrap_err();
    assert!(
        matches!(err, ExecError::Abi(ref m) if m.contains("buf_2")),
        "expected missing buf_2 error, got {err:?}"
    );
}

#[test]
fn launch_plan_carveout_and_l2_policy_derivation() {
    // CUstreamAttrValue ABI must be exactly 64 bytes (CUDA Driver API 11.0+).
    assert_eq!(std::mem::size_of::<CuStreamAttrValue>(), 64);

    let prog = build_dummy_program();
    let nvfp4_fmt = OperandFormat::from_registry_name("gguf_nvfp4").expect("gguf_nvfp4");
    let decode_recipe = ExecutableOperandRecipe::try_new(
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
    .expect("decode recipe");

    let mut builder = PlanBuilder::new(&prog, sm120_target());
    builder
        .push_kernel(
            ScheduledGraph {
                nodes: vec![ScheduledNode {
                    work_domains: vec![WorkDomainId(0)],
                    kind: ScheduledNodeKind::Contract {
                        contract_map: None,
                        stmts: vec![StmtId(0)],
                        recipes: operands::projection(seismic_operand::DType::F16, decode_recipe.clone()),
                        tile_m: 1,
                        tile_n: 64,
                        tile_k: 64,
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
                    outputs: vec![],
                }],
            },
            DispatchGrid::Direct([
                SymExpr::Extent {
                    tensor: TensorId(0),
                    axis: 0,
                },
                SymExpr::Const(1),
                SymExpr::Const(1),
            ]),
            [32, 1, 1],
            ResourceBudget {
                regs_per_thread: 48,
                smem_bytes: 0, // zero-SMEM decode -> must select CarveoutPolicy::MaxL1
                min_ctas_per_sm: 2,
                required_subgroup_size: Some(32),
            },
        )
        .expect("push zero-SMEM kernel");
    let artifact = builder
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish artifact");

    let bound = artifact
        .bind(
            InvocationId(7),
            vec![BoundTensorView {
                tensor: TensorId(0),
                live_extents: vec![128, 256],
                generation: 1,
                verified_proofs: vec![],
            }],
        )
        .expect("bind variant");

    let kernel = match &artifact.step_graph().nodes()[0] {
        StepNode::Kernel(k) => k,
        _ => panic!("expected kernel"),
    };
    let l2 = L2PersistPolicy::new(0x7000_0000, 64 * 1024, 1.0, 8 * 1024 * 1024)
        .expect("valid L2 persist policy");
    let plan = LaunchPlan::from_scheduled_kernel(kernel, &bound, &HashMap::new(), Some(l2))
        .expect("derive LaunchPlan");

    assert_eq!(plan.grid, [128, 1, 1]);
    assert_eq!(plan.block, [32, 1, 1]);
    assert_eq!(plan.carveout, CarveoutPolicy::MaxL1);
    assert_eq!(plan.carveout.cuda_carveout_value(), 0);
    assert_eq!(plan.l2_persist, Some(l2));

    // Non-zero SMEM selects Default carveout (-1).
    assert_eq!(CarveoutPolicy::from_smem_bytes(16384), CarveoutPolicy::Default);
    assert_eq!(CarveoutPolicy::Default.cuda_carveout_value(), -1);
}

#[test]
fn floor_ledger_and_retirement_receipt_keep_compile_timing_separate() {
    let prog = build_dummy_program();
    let mut builder = PlanBuilder::new(&prog, sm120_target());
    builder
        .mark_domain_eliminated(WorkDomainId(0), "mock timing test".into())
        .expect("eliminate");
    let artifact = builder
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish");
    let bound = artifact.bind(InvocationId(99), vec![]).expect("bind");

    let traffic = TrafficTotals::from_per_tensor(vec![
        TensorTraffic {
            tensor: TensorId(0),
            read_bytes: 1_792_000, // 1.792 MB -> 1000 ns at 1792 GB/s
            write_bytes: 0,
        },
        TensorTraffic {
            tensor: TensorId(2),
            read_bytes: 0,
            write_bytes: 0,
        },
    ]);
    let compile = CompileTiming {
        ptx_emit_ns: 250_000.0,
        ptxas_ns: 45_000_000.0,
        module_load_ns: 1_200_000.0,
    };
    let gpu_ns = 3_000.0; // 3.0 us pure GPU execution time

    let measured_spec = HardwareFloorSpec::measured("measured-test-device", 1792.0, 209.5, 1_500.0);
    let report = build_execution_report(
        &bound,
        measured_spec.clone(),
        traffic.clone(),
        0,
        gpu_ns,
        PtxasStats {
            registers_per_thread: Some(36),
            static_smem_bytes: Some(0),
            spill_store_bytes: 0,
            spill_load_bytes: 0,
        },
        compile,
        0,
        0,
    );

    // Compile time MUST NOT pollute RetirementReceipt::observed_wall_ns().
    assert_eq!(report.receipt.observed_wall_ns(), Some(gpu_ns));
    assert_eq!(report.receipt.invocation(), InvocationId(99));
    assert!((report.ledger.unpadded_bytes_floor_ns - 1_000.0).abs() < 1e-6);
    assert!((report.ledger.strengthened_lower_bound_ns - 1_500.0).abs() < 1e-6);
    // Gap = 3000 / 1500 = 2.0x against strengthened launch floor.
    assert_eq!(report.ledger.gap, ExecutionGap::Ratio(2.0));
    assert!(report.compile.total_compile_ns() > 46_000_000.0);

    // Unmeasured hardware profile honestly reports ExecutionGap::Unknown (zero SKU guessing).
    let unmeasured_report = build_execution_report(
        &bound,
        HardwareFloorSpec::unmeasured("unmeasured-device"),
        traffic.clone(),
        0,
        gpu_ns,
        PtxasStats::default(),
        compile,
        0,
        0,
    );
    assert_eq!(unmeasured_report.ledger.gap, ExecutionGap::Unknown);
    assert_eq!(unmeasured_report.execution_gap(), ExecutionGap::Unknown);
    assert_eq!(unmeasured_report.ledger.strengthened_lower_bound_ns, 0.0);

    // Partially unmeasured spec (positive bytes with unmeasured bandwidth, even with
    // measured compute + launch floor) must ALSO report ExecutionGap::Unknown consistently.
    let partial_spec = HardwareFloorSpec {
        device_name: "partial-device".into(),
        peak_hbm_gb_s: None,
        peak_compute_tflops: Some(100.0),
        io_floor_ns: None,
        launch_floor_ns: Some(1_500.0),
    };
    let partial_report = build_execution_report(
        &bound,
        partial_spec,
        traffic,
        0,
        gpu_ns,
        PtxasStats::default(),
        compile,
        0,
        0,
    );
    assert_eq!(partial_report.ledger.gap, ExecutionGap::Unknown);
    assert_eq!(partial_report.execution_gap(), ExecutionGap::Unknown);
    assert_eq!(partial_report.ledger.strengthened_lower_bound_ns, 0.0);

    // Zero-work step reports ZeroWorkOverheadNs instead of hiding overhead as 1.0.
    let zero_report = build_execution_report(
        &bound,
        measured_spec,
        TrafficTotals::default(),
        0,
        1_200.0,
        PtxasStats::default(),
        CompileTiming::default(),
        0,
        0,
    );
    assert_eq!(
        zero_report.ledger.gap,
        ExecutionGap::ZeroWorkOverheadNs(1_200.0)
    );
}

#[test]
fn ptxas_stats_parser_extracts_regs_smem_and_spills() {
    let clean = "\
ptxas info    : 0 bytes gmem\n\
ptxas info    : Compiling entry function 'nvfp4_decode_gemv' for 'sm_120a'\n\
ptxas info    : Function properties for nvfp4_decode_gemv\n\
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n\
ptxas info    : Used 38 registers, used 0 barriers, 0 bytes smem\n";
    let s = parse_ptxas_stats(clean);
    assert_eq!(s.registers_per_thread, Some(38));
    assert_eq!(s.static_smem_bytes, Some(0));
    assert_eq!(s.spill_store_bytes, 0);
    assert_eq!(s.spill_load_bytes, 0);
    assert_eq!(s.total_spill_bytes(), 0);

    let spilled = "\
    16 bytes stack frame, 12 bytes spill stores, 8 bytes spill loads\n\
ptxas info    : Used 64 registers, used 1 barriers, 4096 bytes smem\n";
    let s2 = parse_ptxas_stats(spilled);
    assert_eq!(s2.registers_per_thread, Some(64));
    assert_eq!(s2.static_smem_bytes, Some(4096));
    assert_eq!(s2.spill_store_bytes, 12);
    assert_eq!(s2.spill_load_bytes, 8);
    assert_eq!(s2.total_spill_bytes(), 20);
}

#[test]
fn guarded_sentinel_buffer_and_parity_catch_oob_and_mismatch() {
    let guarded = GuardedF32Buffer::new(4, 8);
    assert_eq!(guarded.total_elems(), 20);
    assert_eq!(guarded.payload_byte_offset(), 32);

    let mut good = guarded.data.clone();
    good[8..12].copy_from_slice(&[1.0, 2.0, 3.0, 4.0]);
    let payload = guarded.verify_and_payload(&good).expect("sentinels intact");
    assert_eq!(payload, &[1.0, 2.0, 3.0, 4.0]);
    let max_err = verify_f32_parity(payload, &[1.0, 2.0001, 3.0, 4.0], 1e-3, 1e-3)
        .expect("within tolerance");
    assert!(max_err < 2e-4);

    // Trailing OOB write must be caught.
    let mut oob = good.clone();
    oob[12] = 0.0;
    assert!(matches!(
        guarded.verify_and_payload(&oob),
        Err(ExecError::SentinelCorrupted(_))
    ));

    // Parity mismatch must be caught.
    assert!(matches!(
        verify_f32_parity(payload, &[1.0, 9.0, 3.0, 4.0], 1e-3, 1e-3),
        Err(ExecError::ParityMismatch(_))
    ));
}

#[test]
fn linked_project_rows_seismic_compile_and_interp_host_check() {
    let (m, n, k) = (2usize, 67usize, 64usize);
    let (artifact, prog, ctx) = linear::inspect(
        dense(DType::F32),
        dense(DType::F32),
        seismic_lang::precision::PrecisionContract::Exact,
        &sm120_target(),
        [m, n, k],
    );
    let src: Vec<f32> = (0..m * k)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.125)
        .collect();
    let weight: Vec<f32> = (0..n * k)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.1)
        .collect();
    let ref_y = eval_linear_oracle(m, n, k, &src, &weight);
    assert_eq!(ref_y.len(), m * n);

    // Also exercise seismic-loop-ir's direct interpreter on the SAME lifted `linear` entry
    // and verify bit-exact parity against the independent ordered f32 oracle.
    let mut y_init = vec![0.0f32; m * n];
    let loop_outcome = eval_program(
        &prog,
        &[
            InterpArg::Tensor(InterpTensor::from_f32(vec![m, k], &src)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![n, k], &weight)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![m, n], &y_init)),
        ],
    );
    let y_loop = &loop_outcome.tensors[2];
    for row in 0..m {
        for col in 0..n {
            let v = match y_loop.read(&[row as i64, col as i64]) {
                ReferenceScalar::F32(bits) => f32::from_bits(bits),
                other => panic!("expected f32 from linear y[{row},{col}], got {other:?}"),
            };
            y_init[row * n + col] = v;
        }
    }
    verify_f32_parity(&y_init, &ref_y, 0.0, 0.0)
        .expect("seismic-loop-ir interpreter must match ordered f32 oracle bit-for-bit");

    // Inspect the selected physical kernel using the compiler-owned launch ABI.
    let [StepNode::Kernel(kernel)] = artifact.step_graph().nodes() else {
        panic!("expected one exact projection kernel");
    };
    let emitter = PtxEmitter::new(PtxArch::Sm120, "project_rows_exact", ctx.direct_launch_abi());
    lower_scheduled_kernel(&emitter, kernel, &ctx).expect("lower project_rows PTX");
    let module = emitter.finish_module();
    let sig = &module.signature;
    assert_eq!(sig.entry_name, "project_rows_exact");
    assert!(
        module.ptx.contains(".visible .entry project_rows_exact"),
        "PTX missing entry header"
    );
}

// ============================================================================
// Live-Silicon CUDA Integration Tests (`#[ignore]` — run on sparky / rtx5090)
// ============================================================================

/// Gate 1 Exit Test 1:
/// Compiles a real linked `.seismic` projection (`project_rows`) through all 4
/// compiler layers, executes the emitted PTX on live CUDA silicon over non-trivial
/// geometry (`M = 4`, `N = 131` multi-CTA + non-aligned tail, `K = 128` = 2+ K
/// packets) with leading/trailing sentinel guards, verifies every output element
/// against an ordered f32 reference, separates compile
/// timing from GPU `cuEventRecord` timing, and prints the `FloorLedger` report.
#[cfg(feature = "live-cuda")]
#[test]
fn live_cuda_linked_projection_floor_and_parity() {
    let runner = CudaDirectRunner::open(0).expect("open CUDA device 0");
    let dev = runner.device_info();
    let arch = if dev.sm_major >= 12 {
        PtxArch::Sm120
    } else {
        PtxArch::Sm86
    };

    // Compile the same source as the host test with a longer, non-aligned tail.
    let (m, n, k) = (4usize, 131usize, 128usize);
    let (artifact, _, ctx) = linear::inspect(
        dense(DType::F32),
        dense(DType::F32),
        seismic_lang::precision::PrecisionContract::Exact,
        &sm120_target(),
        [m, n, k],
    );
    let a_host: Vec<f32> = (0..m * k)
        .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.125)
        .collect();
    let w_host: Vec<f32> = (0..n * k)
        .map(|i| (((i * 11 + 5) % 17) as f32 - 8.0) * 0.0625)
        .collect();
    // Evaluate the contraction in source order.
    let ref_y = eval_linear_oracle(m, n, k, &a_host, &w_host);
    assert_eq!(ref_y.len(), m * n);

    let bound = artifact
        .bind(
            InvocationId(1),
            vec![
                BoundTensorView {
                    tensor: TensorId(0),
                    live_extents: vec![m as u64, k as u64],
                    generation: 1,
                    verified_proofs: vec![seismic_operand::BindRequirement::ContiguousLayout],
                },
                BoundTensorView {
                    tensor: TensorId(1),
                    live_extents: vec![n as u64, k as u64],
                    generation: 1,
                    verified_proofs: vec![seismic_operand::BindRequirement::ContiguousLayout],
                },
                BoundTensorView {
                    tensor: TensorId(2),
                    live_extents: vec![m as u64, n as u64],
                    generation: 1,
                    verified_proofs: vec![seismic_operand::BindRequirement::ContiguousLayout],
                },
            ],
        )
        .expect("bind projection variant");

    // 3. Upload inputs + guarded output buffer with leading/trailing sentinels.
    let d_a = runner.upload_slice(&a_host).expect("upload A");
    let d_w = runner.upload_slice(&w_host).expect("upload W");
    let guarded_y = GuardedF32Buffer::new(m * n, 32);
    let d_y = runner.upload_slice(&guarded_y.data).expect("upload guarded Y");

    // 4. Lower EVERY ScheduledKernel in `artifact.step_graph()` DIRECTLY via `lower_scheduled_kernel`,
    // compile with `ptxas`, capture into a CUDA Graph, and execute timed on live silicon!
    let mut loaded_kernels = Vec::new();
    let mut plans = Vec::new();
    let mut args_list = Vec::new();
    let mut compile_timing = CompileTiming::default();
    let mut last_stats = PtxasStats::default();
    for (stage_idx, step_node) in artifact.step_graph().nodes().iter().enumerate() {
        let StepNode::Kernel(kernel_node) = step_node else {
            continue;
        };
        let t_emit = Instant::now();
        let emitter = PtxEmitter::new(
            arch,
            format!("linked_linear_stage_{stage_idx}"),
            ctx.direct_launch_abi(),
        );
        lower_scheduled_kernel(&emitter, kernel_node, &ctx)
            .expect("lower linked linear stage ScheduledKernel directly to PTX");
        let ptx = emitter.finish_module();
        let ptx_emit_ns = t_emit.elapsed().as_secs_f64() * 1e9;

        let plan = LaunchPlan::from_scheduled_kernel(kernel_node, &bound, &HashMap::new(), None)
            .expect("launch plan");
        assert_eq!(plan.carveout, CarveoutPolicy::MaxL1);
        let (loaded, c) = runner
            .load_ptx(&ptx, ptx_emit_ns, None, plan.carveout, true)
            .expect("load compiled linear stage PTX");
        compile_timing.ptx_emit_ns += c.ptx_emit_ns;
        compile_timing.ptxas_ns += c.ptxas_ns;
        compile_timing.module_load_ns += c.module_load_ns;
        last_stats = loaded.stats;

        let ordinals = &ctx.abi.tensor_ordinals;
        let mut bind_args = BindArgs::new()
            .with_buffer(ordinals[&TensorId(0)], &d_a)
            .with_buffer(ordinals[&TensorId(1)], &d_w)
            .with_buffer_offset(ordinals[&TensorId(2)], &d_y, guarded_y.payload_byte_offset());
        for view in bound.views() {
            for (axis, &extent) in view.live_extents.iter().enumerate() {
                let word = ctx.abi.extent_params[&(view.tensor, axis)];
                bind_args = bind_args.with_u64(word, extent);
            }
        }
        loaded_kernels.push(loaded);
        plans.push(plan);
        args_list.push(bind_args);
    }
    let steps: Vec<(&_, &LaunchPlan, &BindArgs)> = loaded_kernels
        .iter()
        .zip(plans.iter())
        .zip(args_list.iter())
        .map(|((k, p), a)| (k, p, a))
        .collect();
    let captured = runner
        .capture_step_graph(&steps)
        .expect("capture linked linear StepGraph into CUDA Graph");
    let gpu_ns = runner
        .replay_graph_timed(&captured, 5, 50)
        .expect("timed GPU replay of compiled linked linear");
    let loaded_stats = last_stats;

    // 5. Download output, verify sentinels (zero OOB writes) and exact numerical parity.
    let downloaded_y: Vec<f32> = runner
        .download_vec(&d_y, guarded_y.total_elems())
        .expect("download Y");
    let payload_y = guarded_y
        .verify_and_payload(&downloaded_y)
        .expect("output sentinels intact");
    // Under AdmitContract::Exact, output must match the LoopIR reference bit-for-bit.
    let max_err =
        verify_f32_parity(payload_y, &ref_y, 0.0, 0.0).expect("exact bit-for-bit parity vs ordered f32");
    assert_eq!(
        payload_y.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        ref_y.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "AdmitContract::Exact linked projection must match the ordered f32 reference bit-for-bit"
    );

    let traffic = TrafficTotals::from_per_tensor(vec![
        TensorTraffic {
            tensor: TensorId(0),
            read_bytes: (m * k * 4) as u64,
            write_bytes: 0,
        },
        TensorTraffic {
            tensor: TensorId(1),
            read_bytes: (n * k * 4) as u64,
            write_bytes: 0,
        },
        TensorTraffic {
            tensor: TensorId(2),
            read_bytes: 0,
            write_bytes: (m * n * 4) as u64,
        },
    ]);
    let flops = (2 * m * n * k) as u64;
    let report = build_execution_report(
        &bound,
        runner.floor_spec(),
        traffic,
        flops,
        gpu_ns,
        loaded_stats,
        compile_timing,
        0,
        0,
    );

    eprintln!(
        "[live_cuda_linked_projection] device={} M={m} N={n} K={k} gpu={:.2} us ({:.2} GB/s) gap={:?} max_err={max_err:.2e} regs={:?} spills={}B compile_ptxas={:.2} ms",
        dev.name,
        gpu_ns / 1e3,
        report.ledger.achieved_gb_s,
        report.ledger.gap,
        report.ledger.ptxas.registers_per_thread,
        report.ledger.ptxas.total_spill_bytes(),
        report.compile.ptxas_ns / 1e6,
    );
    assert_eq!(report.receipt.observed_wall_ns(), Some(gpu_ns));
    assert_eq!(report.ledger.ptxas.total_spill_bytes(), 0);
}

/// Gate 1 Exit Test 2:
/// Compiles a real SM120 NVFP4 decode GEMV (`NativeUnpack { E2M1 -> F16x2 }`,
/// `smem_bytes == 0` -> `MAX_L1` carveout, `streaming_loads = true`) through
/// `seismic-operand` -> `seismic-schedule` -> `seismic-codegen::ptx::PtxEmitter`
/// -> `ptxas -arch=sm_120a` -> `CudaDirectRunner`, verifies parity + sentinels,
/// and prints real GPU-timed `us`, achieved `GB/s`, and `FloorLedger` `ExecutionGap`.
#[cfg(feature = "live-cuda")]
#[test]
fn live_cuda_nvfp4_decode_floor_and_parity() {
    let runner = CudaDirectRunner::open(0).expect("open CUDA device 0");
    let dev = runner.device_info();
    assert!(
        dev.sm_major >= 12,
        "live_cuda_nvfp4_decode_floor_and_parity requires SM120+ (Blackwell), got SM{}{}",
        dev.sm_major,
        dev.sm_minor
    );

    let nvfp4_fmt = OperandFormat::from_registry_name("gguf_nvfp4").expect("gguf_nvfp4");
    let sm120_caps = TargetCapabilities {
        backend: BackendTarget::Cuda {
            sm_arch: 120,
            has_nvfp4_mma: true,
            has_dp4a: true,
            has_bf16: true,
        },
        batch_m: 1,
        ..Default::default()
    };
    let mut decode_recipe = derive_recipes(&nvfp4_fmt, sm120_caps)
        .into_iter()
        .find(|r| {
            matches!(
                r.view(),
                OperandView::NativeUnpack {
                    from: NarrowCode::E2M1,
                    to: PackedFloat::F16x2
                }
            )
        })
        .expect("derive SM120 NativeUnpack(E2M1 -> F16x2)");
    // Ensure group fold scale is exercised.
    if decode_recipe.fold().is_none() {
        decode_recipe = ExecutableOperandRecipe::try_new(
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
        .expect("decode recipe with scale");
    }

    // Multi-CTA decode geometry: N = 64 output rows, K = 128 (2 full 64-elem gguf_nvfp4 blocks =
    // 4 packets = 8 distinct per-group UE4M3 scales per row).
    let (n_rows, k_elems) = (64usize, 128usize);
    let k_bytes_per_row = k_elems / 2;

    let prog = build_dummy_program();
    let mut builder = PlanBuilder::new(&prog, sm120_target());
    builder
        .push_kernel(
            ScheduledGraph {
                nodes: vec![ScheduledNode {
                    work_domains: vec![WorkDomainId(0)],
                    kind: ScheduledNodeKind::Contract {
                        contract_map: None,
                        stmts: vec![StmtId(0)],
                        recipes: operands::projection(seismic_operand::DType::F16, decode_recipe.clone()),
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
        .expect("push NVFP4 decode kernel");
    let artifact = builder
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish NVFP4 artifact");
    let bound = artifact.bind(InvocationId(2), vec![]).expect("bind NVFP4");
    let kernel = match &artifact.step_graph().nodes()[0] {
        StepNode::Kernel(k) => k,
        _ => panic!("expected kernel"),
    };

    // Lower via real 4th layer `lower_scheduled_kernel` -> `PtxEmitter(Sm120)`.
    let t_emit = Instant::now();
    let ctx = nvfp4_decode_context(n_rows, k_elems);
    let emitter = PtxEmitter::new(PtxArch::Sm120, "nvfp4_decode_live", ctx.direct_launch_abi());
    lower_scheduled_kernel(&emitter, kernel, &ctx).expect("lower NVFP4 decode PTX");
    let ptx = emitter.finish_module();
    let ptx_emit_ns = t_emit.elapsed().as_secs_f64() * 1e9;

    // Prepare real `gguf_nvfp4` 36-byte blocks (4x UE4M3 per-group scales at bytes 0..4,
    // 32 bytes of 64 split-half E2M1 nibbles at bytes 4..36), F16 activations, and
    // CANONICAL GGML reference via `OperandFormat::decode_block_reference` (single authority!).
    let blocks_per_row = k_elems / 64;
    let row_stride_bytes = blocks_per_row * 36;
    let mut w_bytes = vec![0u8; n_rows * row_stride_bytes];
    // Distinct valid UE4M3 scales across K groups (exponents 6..9, mantissas 0..7, bit 7 clear).
    let scale_palette: [u8; 8] = [0x30, 0x34, 0x38, 0x3C, 0x40, 0x42, 0x44, 0x32];
    for r in 0..n_rows {
        for blk in 0..blocks_per_row {
            let base = r * row_stride_bytes + blk * 36;
            for g in 0..4 {
                w_bytes[base + g] = scale_palette[(r + blk * 3 + g) % scale_palette.len()];
            }
            for byte_i in 0..32 {
                let idx = r * k_bytes_per_row + blk * 32 + byte_i;
                let lo = ((idx * 3 + 1) % 16) as u8;
                let hi = ((idx * 5 + 2) % 16) as u8;
                w_bytes[base + 4 + byte_i] = (hi << 4) | (lo & 0xF);
            }
        }
    }
    let x_f32: Vec<f32> = (0..k_elems)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.25)
        .collect();
    let x_f16: Vec<u16> = x_f32.iter().map(|&v| f32_to_f16_bits(v)).collect();

    // Canonical GGML split-half reference (zero competing local nibble decoder!).
    let mut ref_y = vec![0.0f32; n_rows];
    let mut decoded_blk = [0.0f32; 64];
    for r in 0..n_rows {
        let mut row_sum = 0.0f32;
        for blk in 0..blocks_per_row {
            let base = r * row_stride_bytes + blk * 36;
            nvfp4_fmt
                .decode_block_reference(&w_bytes[base..base + 36], &mut decoded_blk)
                .expect("canonical GGML NVFP4 reference decode");
            for i in 0..64 {
                row_sum += decoded_blk[i] * x_f32[blk * 64 + i];
            }
        }
        ref_y[r] = row_sum;
    }

    let d_w = runner.upload_slice(&w_bytes).expect("upload W");
    let d_x = runner.upload_slice(&x_f16).expect("upload X");
    let guarded_y = GuardedF32Buffer::new(n_rows, 32);
    let d_y = runner.upload_slice(&guarded_y.data).expect("upload Y");

    let l2 = L2PersistPolicy::new(
        d_x.device_ptr(),
        x_f16.len() * 2,
        1.0,
        (x_f16.len() * 2).max(4096),
    )
    .expect("L2 persist policy");
    let plan = LaunchPlan::from_scheduled_kernel(kernel, &bound, &HashMap::new(), Some(l2))
        .expect("launch plan");
    assert_eq!(plan.carveout, CarveoutPolicy::MaxL1);

    let (loaded, compile_timing) = runner
        .load_ptx(&ptx, ptx_emit_ns, None, plan.carveout, true)
        .expect("compile & load SM120 NVFP4 PTX");
    let bind_args = BindArgs::new()
        .with_buffer(0, &d_w)
        .with_buffer(1, &d_x)
        .with_buffer_offset(2, &d_y, guarded_y.payload_byte_offset());

    let gpu_ns = runner
        .launch_timed(&loaded, &plan, &bind_args, 10, 100)
        .expect("timed NVFP4 decode launch");

    let downloaded_y: Vec<f32> = runner
        .download_vec(&d_y, guarded_y.total_elems())
        .expect("download Y");
    let payload_y = guarded_y
        .verify_and_payload(&downloaded_y)
        .expect("NVFP4 sentinels intact");
    let max_err = verify_f32_parity(payload_y, &ref_y, 1e-2, 1e-2).expect("NVFP4 parity");

    // Asymmetric one-hot split-half check (Astra mka2ca):
    // First code byte = 0x20 (lo=0 -> 0.0 at elem 0; hi=2 -> +1.0 at elem 8),
    // group 0 scale = 1.0 (UE4M3 0x38), x[8] = 1.0, all others 0.0.
    // Canonical GGML split-half returns +1.0; adjacent-nibble order would return 0.0!
    {
        let mut onehot_w = vec![0u8; n_rows * row_stride_bytes];
        onehot_w[0] = 0x38; // group 0 scale = 1.0
        onehot_w[4] = 0x20; // byte 0: lo=0 (elem 0), hi=2 (+1.0 at elem 8)
        let mut onehot_x = vec![0u16; k_elems];
        onehot_x[8] = f32_to_f16_bits(1.0);
        let mut onehot_ref = [0.0f32; 64];
        nvfp4_fmt
            .decode_block_reference(&onehot_w[0..36], &mut onehot_ref)
            .expect("GGML one-hot reference");
        assert_eq!(onehot_ref[8], 1.0, "GGML reference must place 0x20 hi nibble at elem 8");
        let d_oh_w = runner.upload_slice(&onehot_w).expect("upload onehot W");
        let d_oh_x = runner.upload_slice(&onehot_x).expect("upload onehot X");
        let oh_y = GuardedF32Buffer::new(n_rows, 32);
        let d_oh_y = runner.upload_slice(&oh_y.data).expect("upload onehot Y");
        let oh_args = BindArgs::new()
            .with_buffer(0, &d_oh_w)
            .with_buffer(1, &d_oh_x)
            .with_buffer_offset(2, &d_oh_y, oh_y.payload_byte_offset());
        runner
            .launch_timed(&loaded, &plan, &oh_args, 0, 1)
            .expect("launch asymmetric one-hot NVFP4");
        let oh_out: Vec<f32> = runner
            .download_vec(&d_oh_y, oh_y.total_elems())
            .expect("download onehot Y");
        let oh_payload = oh_y.verify_and_payload(&oh_out).expect("onehot sentinels");
        assert!(
            (oh_payload[0] - 1.0).abs() < 1e-4,
            "asymmetric split-half one-hot failed: gpu={}, expected=1.0",
            oh_payload[0]
        );
    }

    // Multi-warp CTA cross-warp reduction check (block = 128 = 4 warps, K = 2048):
    // One-hot at k = 1024 (block 16, elem 0 -> processed by warp 1, tid = 32!).
    // A warp-0-only reduction silently drops warps 1..3 and returns 0.0; complete
    // cross-warp reduction MUST return exact +1.0!
    {
        let k_multi = 2048usize;
        let blocks_multi = k_multi / 64;
        let row_bytes_multi = blocks_multi * 36;
        let mut multi_builder = PlanBuilder::new(&prog, sm120_target());
        multi_builder
            .push_kernel(
                ScheduledGraph {
                    nodes: vec![ScheduledNode {
                        work_domains: vec![WorkDomainId(0)],
                        kind: ScheduledNodeKind::Contract {
                            contract_map: None,
                            stmts: vec![StmtId(0)],
                            recipes: operands::projection(seismic_operand::DType::F16, decode_recipe),
                            tile_m: 1,
                            tile_n: 1,
                            tile_k: k_multi as u32,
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
                DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
                [128, 1, 1],
                ResourceBudget {
                    regs_per_thread: 64,
                    smem_bytes: 16,
                    min_ctas_per_sm: 2,
                    required_subgroup_size: Some(32),
                },
            )
            .expect("push block=128 NVFP4 decode kernel");
        let multi_artifact = multi_builder
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 1,
            })
            .expect("finish block=128 NVFP4 artifact");
        let multi_bound = multi_artifact
            .bind(InvocationId(202), vec![])
            .expect("bind block=128 NVFP4");
        let multi_kernel = match &multi_artifact.step_graph().nodes()[0] {
            StepNode::Kernel(k) => k,
            _ => panic!("expected kernel"),
        };
        let multi_ctx = nvfp4_decode_context(1, k_multi);
        let multi_emitter = PtxEmitter::new(PtxArch::Sm120, "nvfp4_decode_block128_live", multi_ctx.direct_launch_abi());
        lower_scheduled_kernel(&multi_emitter, multi_kernel, &multi_ctx)
            .expect("lower block=128 NVFP4 decode PTX");
        let multi_ptx = multi_emitter.finish_module();
        let multi_plan =
            LaunchPlan::from_scheduled_kernel(multi_kernel, &multi_bound, &HashMap::new(), None)
                .expect("block=128 launch plan");
        let (multi_loaded, _) = runner
            .load_ptx(&multi_ptx, 0.0, None, multi_plan.carveout, true)
            .expect("compile & load block=128 NVFP4 PTX");

        let mut mw = vec![0u8; row_bytes_multi];
        let blk16 = 16 * 36;
        mw[blk16] = 0x38; // group 0 scale = 1.0 (elems 1024..1040)
        mw[blk16 + 4] = 0x02; // byte 0 lo nibble = 2 (+1.0 at elem 1024)
        let mut mx = vec![0u16; k_multi];
        mx[1024] = f32_to_f16_bits(1.0);

        let d_mw = runner.upload_slice(&mw).expect("upload multi W");
        let d_mx = runner.upload_slice(&mx).expect("upload multi X");
        let my_guard = GuardedF32Buffer::new(1, 32);
        let d_my = runner.upload_slice(&my_guard.data).expect("upload multi Y");
        let multi_args = BindArgs::new()
            .with_buffer(0, &d_mw)
            .with_buffer(1, &d_mx)
            .with_buffer_offset(2, &d_my, my_guard.payload_byte_offset());
        runner
            .launch_timed(&multi_loaded, &multi_plan, &multi_args, 0, 1)
            .expect("launch block=128 K=2048 one-hot k=1024");
        let m_out: Vec<f32> = runner
            .download_vec(&d_my, my_guard.total_elems())
            .expect("download multi Y");
        let m_payload = my_guard.verify_and_payload(&m_out).expect("multi sentinels");
        assert!(
            (m_payload[0] - 1.0).abs() < 1e-4,
            "block=128 K=2048 one-hot at k=1024 (warp 1) dropped: gpu={}, expected=1.0",
            m_payload[0]
        );
    }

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
        runner.floor_spec(),
        traffic,
        (2 * n_rows * k_elems) as u64,
        gpu_ns,
        loaded.stats,
        compile_timing,
        0,
        0,
    );

    eprintln!(
        "[live_cuda_nvfp4_decode] device={} N={n_rows} K={k_elems} gpu={:.2} us ({:.2} GB/s) gap={:?} max_err={max_err:.2e} regs={:?} spills={}B carveout={:?}",
        dev.name,
        gpu_ns / 1e3,
        report.ledger.achieved_gb_s,
        report.ledger.gap,
        report.ledger.ptxas.registers_per_thread,
        report.ledger.ptxas.total_spill_bytes(),
        loaded.carveout,
    );
    assert_eq!(report.ledger.ptxas.total_spill_bytes(), 0);
}

/// Gate 1 Exit Test 3:
/// Captures a multi-kernel `StepGraph` (2 chained kernels) into a CUDA Graph
/// (`cuStreamBeginCapture_v2` / `cuGraphInstantiateWithFlags`), replays via
/// `cuGraphLaunch` with GPU-side `cuEventRecord` timing, verifies output parity
/// + sentinels, and prints the replay latency (`~1.5 us` floor) and `ExecutionGap`.
#[cfg(feature = "live-cuda")]
#[test]
fn live_cuda_cuda_graph_step_replay() {
    let runner = CudaDirectRunner::open(0).expect("open CUDA device 0");
    let dev = runner.device_info();
    let arch = if dev.sm_major >= 12 {
        PtxArch::Sm120
    } else {
        PtxArch::Sm86
    };

    let n = 256usize;
    let x_host: Vec<f32> = (0..n).map(|i| (i as f32) * 0.5 - 32.0).collect();
    let expected: Vec<f32> = x_host.iter().map(|&v| v * 2.0 + 3.0).collect();

    // Kernel 1: mid[i] = x[i] * 2.0
    let k1 = PtxEmitter::new(
        arch,
        "step_graph_mul2",
        seismic_codegen::DirectLaunchAbi::new(2, 0),
    );
    {
        let src = k1.load_buf_base(0);
        let dst = k1.load_buf_base(1);
        let idx = k1.add_u32(k1.mul_u32(k1.ctaid_x(), k1.const_u32(64)), k1.tid_x());
        let off = k1.mul_u32(idx, k1.const_u32(4));
        let v = k1.ld_global_f32(src, off);
        k1.st_global_f32(dst, off, k1.mul_f32(v, k1.const_f32(2.0)));
    }
    let ptx1 = k1.finish_module();

    // Kernel 2: out[i] = mid[i] + 3.0
    let k2 = PtxEmitter::new(
        arch,
        "step_graph_add3",
        seismic_codegen::DirectLaunchAbi::new(2, 0),
    );
    {
        let src = k2.load_buf_base(0);
        let dst = k2.load_buf_base(1);
        let idx = k2.add_u32(k2.mul_u32(k2.ctaid_x(), k2.const_u32(64)), k2.tid_x());
        let off = k2.mul_u32(idx, k2.const_u32(4));
        let v = k2.ld_global_f32(src, off);
        k2.st_global_f32(dst, off, k2.add_f32(v, k2.const_f32(3.0)));
    }
    let ptx2 = k2.finish_module();

    let (loaded1, c1) = runner
        .load_ptx(&ptx1, 0.0, None, CarveoutPolicy::MaxL1, true)
        .expect("load k1");
    let (loaded2, c2) = runner
        .load_ptx(&ptx2, 0.0, None, CarveoutPolicy::MaxL1, true)
        .expect("load k2");

    let d_x = runner.upload_slice(&x_host).expect("upload x");
    let d_mid = runner.alloc_device_bytes(n * 4).expect("alloc mid");
    let guarded_out = GuardedF32Buffer::new(n, 16);
    let d_out = runner.upload_slice(&guarded_out.data).expect("upload out");

    let plan = LaunchPlan::direct([(n / 64) as u32, 1, 1], [64, 1, 1], 0, None).expect("plan");
    let args1 = BindArgs::new()
        .with_buffer(0, &d_x)
        .with_buffer(1, &d_mid);
    let args2 = BindArgs::new()
        .with_buffer(0, &d_mid)
        .with_buffer_offset(1, &d_out, guarded_out.payload_byte_offset());

    let captured = runner
        .capture_step_graph(&[(&loaded1, &plan, &args1), (&loaded2, &plan, &args2)])
        .expect("capture 2-kernel CUDA Graph");
    assert_eq!(captured.kernel_count, 2);

    let replay_ns = runner
        .replay_graph_timed(&captured, 10, 200)
        .expect("replay CUDA Graph");

    let downloaded: Vec<f32> = runner
        .download_vec(&d_out, guarded_out.total_elems())
        .expect("download out");
    let payload = guarded_out
        .verify_and_payload(&downloaded)
        .expect("graph replay sentinels intact");
    verify_f32_parity(payload, &expected, 1e-5, 1e-5).expect("graph replay parity");

    let prog = build_dummy_program();
    let mut builder = PlanBuilder::new(&prog, sm120_target());
    builder
        .mark_domain_eliminated(WorkDomainId(0), "graph replay harness".into())
        .expect("eliminate");
    let artifact = builder
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish");
    let bound = artifact.bind(InvocationId(3), vec![]).expect("bind");
    let traffic = TrafficTotals::from_per_tensor(vec![
        TensorTraffic {
            tensor: TensorId(0),
            read_bytes: (n * 4) as u64,
            write_bytes: 0,
        },
        TensorTraffic {
            tensor: TensorId(2),
            read_bytes: 0,
            write_bytes: (n * 4) as u64,
        },
    ]);
    let report = build_execution_report(
        &bound,
        runner.floor_spec(),
        traffic,
        (2 * n) as u64,
        replay_ns,
        loaded1.stats,
        CompileTiming {
            ptx_emit_ns: c1.ptx_emit_ns + c2.ptx_emit_ns,
            ptxas_ns: c1.ptxas_ns + c2.ptxas_ns,
            module_load_ns: c1.module_load_ns + c2.module_load_ns,
        },
        0,
        0,
    );
    eprintln!(
        "[live_cuda_graph_step_replay] device={} kernels={} replay={:.2} us ({:.2} GB/s) gap={:?}",
        dev.name,
        captured.kernel_count,
        replay_ns / 1e3,
        report.ledger.achieved_gb_s,
        report.ledger.gap,
    );
}

/// Gate 1 Exit Test 4:
/// Schedules a `ScheduledKernel` with `in_dispatch_wait` (`routed.seismic`
/// `slot_answered` / `slot_succeeded` dual-word acquire-wait policy), lowers
/// directly via `lower_scheduled_kernel`, and executes on live GPU across all
/// 4 protocol generations on the exact same zero-copy host-mapped slot tensor:
/// 1. Generation 1 delayed success (`SLOT_ANSWER = q1` -> `OUTCOME_SUCCEEDED`, `released_leases += 1`)
/// 2. Generation 2 delayed request withdrawal (`SLOT_REQUEST = q2 + 100` -> `OUTCOME_WITHDRAWN`, `cancelled_waits += 1`)
/// 3. Generation 3 delayed failure (`SLOT_ANSWER = q3 | (1 << 63)` -> `OUTCOME_FAILED`, `cancelled_waits += 1`)
/// 4. Generation 4 delayed success on the exact same slot (`OUTCOME_SUCCEEDED`, `released_leases += 1`)
#[cfg(feature = "live-cuda")]
#[test]
fn live_cuda_protocol_delayed_publish_and_slot_reuse() {
    const OUTCOME_SUCCEEDED: u64 = 1;
    const OUTCOME_WITHDRAWN: u64 = 2;
    const OUTCOME_FAILED: u64 = 3;

    let runner = CudaDirectRunner::open(0).expect("open CUDA device 0");
    let dev = runner.device_info();
    let arch = if dev.sm_major >= 12 {
        PtxArch::Sm120
    } else {
        PtxArch::Sm86
    };

    // Build a ScheduledKernel using `in_dispatch_wait` (`ProtocolNode`), lowered
    // directly by `lower_scheduled_kernel` to emit the real `routed.seismic`
    // `slot_answered` dual-word acquire poll (`SLOT_REQUEST` @ 0, `SLOT_ANSWER` @ 8)
    // and `slot_succeeded` branch (`on_success` vs `on_failure`).
    let slot_tid = TensorId(0);
    let outcome_tid = TensorId(1);
    let expected_val = ValId(0);
    let obs_req_val = ValId(10);

    let empty_body = Block {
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
                dst_val: ValId(11),
                op: AtomicOp::StoreReleaseU64,
                tensor: outcome_tid,
                indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                args: vec![PureExpr::Const(ReferenceScalar::U64(OUTCOME_SUCCEEDED))],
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
        stmts: vec![
            (
                StmtId(20),
                Stmt::Atomic {
                    scope_id: ControlScopeId(2),
                    dst_val: obs_req_val,
                    op: AtomicOp::LoadAcquireU64,
                    tensor: slot_tid,
                    indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                    args: vec![],
                    ordering: MemoryOrdering::Acquire,
                    scope: SyncScope::System,
                    dtype: DType::U64,
                    slot_view: None,
                },
            ),
            (
                StmtId(21),
                Stmt::If {
                    cond: PureExpr::Binary {
                        op: PureBinaryOp::Ne,
                        lhs: Box::new(PureExpr::Val(obs_req_val)),
                        rhs: Box::new(PureExpr::Val(expected_val)),
                        dtype: DType::Bool,
                    },
                    then_block: Block {
                        scope: ControlScopeId(3),
                        domain: WorkDomainId(0),
                        params: vec![],
                        stmts: vec![(
                            StmtId(22),
                            Stmt::Atomic {
                                scope_id: ControlScopeId(3),
                                dst_val: ValId(12),
                                op: AtomicOp::StoreReleaseU64,
                                tensor: outcome_tid,
                                indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                                args: vec![PureExpr::Const(ReferenceScalar::U64(
                                    OUTCOME_WITHDRAWN,
                                ))],
                                ordering: MemoryOrdering::Release,
                                scope: SyncScope::System,
                                dtype: DType::U64,
                                slot_view: None,
                            },
                        )],
                        yields: vec![],
                        local_scratches: Vec::new(),
                    },
                    else_block: Block {
                        scope: ControlScopeId(4),
                        domain: WorkDomainId(0),
                        params: vec![],
                        stmts: vec![(
                            StmtId(23),
                            Stmt::Atomic {
                                scope_id: ControlScopeId(4),
                                dst_val: ValId(13),
                                op: AtomicOp::StoreReleaseU64,
                                tensor: outcome_tid,
                                indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                                args: vec![PureExpr::Const(ReferenceScalar::U64(OUTCOME_FAILED))],
                                ordering: MemoryOrdering::Release,
                                scope: SyncScope::System,
                                dtype: DType::U64,
                                slot_view: None,
                            },
                        )],
                        yields: vec![],
                        local_scratches: Vec::new(),
                    },
                    joins: vec![],
                },
            ),
        ],
        yields: vec![],
                        local_scratches: Vec::new(),
    };

    let prot_prog = LoopProgram {
        source_hash: 0x5052_4F54_0002,
        params: vec![
            RegionParam::Tensor(slot_tid),
            RegionParam::Tensor(outcome_tid),
            RegionParam::Scalar(expected_val, DType::U64),
        ],
        tensors: vec![
            TensorDecl {
                id: slot_tid,
                view: PhysicalView {
                    storage: StorageId(0),
                    repr: dense(DType::U64),
                    decoded_dtype: DType::U64,
                    extents: vec![SymExpr::Const(2)],
                    strides: vec![SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    access: StorageAccess::Awaited,
                    generation: 0,
                    slab: None,
                },
                role: TensorRole::Input,
            },
            TensorDecl {
                id: outcome_tid,
                view: PhysicalView {
                    storage: StorageId(1),
                    repr: dense(DType::U64),
                    decoded_dtype: DType::U64,
                    extents: vec![SymExpr::Const(1)],
                    strides: vec![SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    access: StorageAccess::Awaited,
                    generation: 0,
                    slab: None,
                },
                role: TensorRole::Output,
            },
        ],
        body: empty_body.clone(),
        result: RegionValue::Tuple(vec![]),
        use_edges: vec![],
        work_domains: vec![WorkDomainRecord {
            id: WorkDomainId(0),
            kind: WorkDomainKind::StraightLine,
            has_observable_side_effect: true,
            status: WorkDomainStatus::Unassigned,
        }],
        precision: PrecisionContract::Exact,
    };

    let mut builder = PlanBuilder::new(&prot_prog, sm120_target());
    builder
        .push_kernel_with_in_dispatch_wait(
            ScheduledGraph {
                nodes: vec![ScheduledNode {
                    work_domains: vec![WorkDomainId(0)],
                    kind: ScheduledNodeKind::ControlOrScalar { block: empty_body },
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
                required_subgroup_size: Some(32),
            },
            ProtocolNode {
                slot_tensor: slot_tid,
                stamp_expr: PureExpr::Val(expected_val),
                generation: 1,
                slot_layout: SlotRingLayout::default(),
                failure_tensor: Some(outcome_tid),
                cancel_supported: true,
                slot_reusable_while_issued: true,
                on_success: on_success.clone(),
                on_failure: on_failure.clone(),
            },
        )
        .expect("push protocol in_dispatch_wait kernel");
    let artifact = builder
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish protocol artifact");
    let bound = artifact.bind(InvocationId(4), vec![]).expect("bind protocol");
    let kernel_node = match &artifact.step_graph().nodes()[0] {
        StepNode::Kernel(k) => k,
        _ => panic!("expected protocol kernel"),
    };

    let t_emit = Instant::now();
    let ctx = LoweringContext::default().with_program(&prot_prog);
    let emitter = PtxEmitter::new(arch, "protocol_in_dispatch_wait", ctx.direct_launch_abi());
    lower_scheduled_kernel(&emitter, kernel_node, &ctx)
        .expect("lower protocol ScheduledKernel with in_dispatch_wait to PTX");
    let ptx = emitter.finish_module();
    let ptx_emit_ns = t_emit.elapsed().as_secs_f64() * 1e9;

    let (loaded, compile_timing) = runner
        .load_ptx(&ptx, ptx_emit_ns, None, CarveoutPolicy::MaxL1, false)
        .expect("load compiled protocol poll PTX");

    // Host-mapped slot buffer: word 0 = SLOT_REQUEST, word 1 = SLOT_ANSWER.
    let slot = Arc::new(runner.alloc_host_mapped_u64(2).expect("alloc host-mapped slot"));
    let outcome_buf = runner
        .alloc_host_mapped_u64(1)
        .expect("alloc host-mapped outcome");
    let plan = LaunchPlan::from_scheduled_kernel(kernel_node, &bound, &HashMap::new(), None)
        .expect("protocol launch plan");
    let ev_start = CudaEvent::new(runner.context()).expect("create protocol start event");
    let ev_stop = CudaEvent::new(runner.context()).expect("create protocol stop event");

    #[derive(Clone, Copy)]
    enum HostAction {
        PublishAnswer(u64),
        WithdrawRequest(u64),
    }

    let run_generation = |q: u64, action: HostAction| -> (u64, f64, f64) {
        // Initialize slot: SLOT_REQUEST = q, SLOT_ANSWER = 0, outcome = 0.
        slot.as_atomics()[0].store(q, Ordering::Release);
        slot.as_atomics()[1].store(0, Ordering::Release);
        outcome_buf.as_atomics()[0].store(0, Ordering::Release);

        let mut args = BindArgs::new()
            .with_buffer(0, &slot)
            .with_buffer(1, &outcome_buf);
        for &word_idx in ctx.abi.param_words.values() {
            args = args.with_u64(word_idx, q);
        }

        let t_host = Instant::now();
        ev_start
            .record(runner.stream())
            .expect("record protocol start event");
        runner
            .launch_async(&loaded, &plan, &args)
            .expect("launch protocol in_dispatch_wait kernel");
        ev_stop
            .record(runner.stream())
            .expect("record protocol stop event");

        // Post-issue delayed host action on a separate host thread.
        let slot_pub = Arc::clone(&slot);
        let pub_thread = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(2));
            match action {
                HostAction::PublishAnswer(ans) => {
                    slot_pub.as_atomics()[1].store(ans, Ordering::Release);
                }
                HostAction::WithdrawRequest(new_req) => {
                    slot_pub.as_atomics()[0].store(new_req, Ordering::Release);
                }
            }
        });

        ev_stop
            .synchronize()
            .expect("GPU in_dispatch_wait kernel must wake after host action");
        let host_wall_ns = t_host.elapsed().as_secs_f64() * 1e9;
        let gpu_event_ns = ev_stop
            .elapsed_ns_since(&ev_start)
            .expect("read protocol GPU event elapsed time");
        pub_thread.join().expect("publisher thread join");

        let gpu_outcome = outcome_buf.as_atomics()[0].load(Ordering::Acquire);
        (gpu_outcome, gpu_event_ns, host_wall_ns)
    };

    let mut released_leases = 0u32;
    let mut cancelled_waits = 0u32;
    let mut total_gpu_ns = 0.0f64;
    let mut total_host_wall_ns = 0.0f64;

    let generations: &[(u64, HostAction, u64, &str)] = &[
        // 1. Generation 1: delayed success
        (
            0x1111_0001u64,
            HostAction::PublishAnswer(0x1111_0001u64),
            OUTCOME_SUCCEEDED,
            "gen1 delayed success",
        ),
        // 2. Generation 2: delayed request withdrawal (SLOT_REQUEST changed, SLOT_ANSWER untouched)
        (
            0x1111_0002u64,
            HostAction::WithdrawRequest(0x1111_0002u64 + 100),
            OUTCOME_WITHDRAWN,
            "gen2 delayed request withdrawal",
        ),
        // 3. Generation 3: delayed failure (SLOT_ANSWER = q3 | (1 << 63))
        (
            0x1111_0003u64,
            HostAction::PublishAnswer(0x1111_0003u64 | (1u64 << 63)),
            OUTCOME_FAILED,
            "gen3 delayed failure",
        ),
        // 4. Generation 4: delayed success on the exact same reused slot
        (
            0x2222_0004u64,
            HostAction::PublishAnswer(0x2222_0004u64),
            OUTCOME_SUCCEEDED,
            "gen4 delayed success slot reuse",
        ),
    ];

    for &(q, action, expected_outcome, label) in generations {
        let (gpu_outcome, gpu_ns, host_ns) = run_generation(q, action);
        assert_eq!(
            gpu_outcome, expected_outcome,
            "{label}: GPU outcome mismatch (got {gpu_outcome}, expected {expected_outcome})"
        );
        assert!(
            gpu_ns > 0.0,
            "{label}: cuEventElapsedTime must measure positive GPU poll duration"
        );
        total_gpu_ns += gpu_ns;
        total_host_wall_ns += host_ns;
        // Derive receipt counters strictly from GPU-observed outcome words.
        match gpu_outcome {
            OUTCOME_SUCCEEDED => released_leases += 1,
            OUTCOME_WITHDRAWN | OUTCOME_FAILED => cancelled_waits += 1,
            other => panic!("{label}: unexpected GPU outcome word {other}"),
        }
    }

    let report = build_execution_report(
        &bound,
        runner.floor_spec(),
        TrafficTotals::default(),
        0,
        total_gpu_ns,
        loaded.stats,
        compile_timing,
        cancelled_waits,
        released_leases,
    );
    assert_eq!(report.receipt.observed_wall_ns(), Some(total_gpu_ns));
    assert_eq!(report.receipt.cancelled_waits(), 2);
    assert_eq!(report.receipt.released_leases(), 2);
    eprintln!(
        "[live_cuda_protocol_delayed_publish] device={} gen1(ok)+gen2(withdraw)+gen3(fail)+gen4(reuse) PASS (gpu_event={:.2} ms, host_wall={:.2} ms, cancelled_waits={}, released_leases={})",
        dev.name,
        total_gpu_ns / 1e6,
        total_host_wall_ns / 1e6,
        report.receipt.cancelled_waits(),
        report.receipt.released_leases(),
    );

    // 5. Indexed 2-slot ring check (`flight_slots = 2`, `q = 1`):
    //    slot 0 is withdrawn (`req = 999, ans = 0`), slot 1 is succeeded (`req = 1, ans = 1`).
    //    `ProtocolNode::slot_layout` is the single authority (zero `LoweringContext` override!).
    let mut builder_2slot = PlanBuilder::new(&prot_prog, sm120_target());
    builder_2slot
        .push_kernel_with_in_dispatch_wait(
            ScheduledGraph {
                nodes: vec![ScheduledNode {
                    work_domains: vec![WorkDomainId(0)],
                    kind: ScheduledNodeKind::ControlOrScalar {
                        block: Block {
                            scope: ControlScopeId(0),
                            domain: WorkDomainId(0),
                            params: vec![],
                            stmts: vec![],
                            yields: vec![],
                            local_scratches: Vec::new(),
                        },
                    },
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
                required_subgroup_size: Some(32),
            },
            ProtocolNode {
                slot_tensor: slot_tid,
                stamp_expr: PureExpr::Val(expected_val),
                generation: 1,
                slot_layout: SlotRingLayout {
                    flight_slots: 2,
                    slot_stride_bytes: 16,
                    req_offset_bytes: 0,
                    ans_offset_bytes: 8,
                },
                failure_tensor: Some(outcome_tid),
                cancel_supported: true,
                slot_reusable_while_issued: true,
                on_success,
                on_failure,
            },
        )
        .expect("push 2-slot protocol in_dispatch_wait kernel");
    let artifact_2slot = builder_2slot
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish 2-slot protocol artifact");
    let kernel_node_2slot = match &artifact_2slot.step_graph().nodes()[0] {
        StepNode::Kernel(k) => k,
        _ => panic!("expected 2-slot protocol kernel"),
    };
    let ctx_2slot = LoweringContext::default().with_program(&prot_prog);
    let emitter_2slot = PtxEmitter::new(
        arch,
        "protocol_in_dispatch_wait_2slots",
        ctx_2slot.direct_launch_abi(),
    );
    lower_scheduled_kernel(&emitter_2slot, kernel_node_2slot, &ctx_2slot)
        .expect("lower 2-slot protocol ScheduledKernel with in_dispatch_wait to PTX");
    let ptx_2slot = emitter_2slot.finish_module();
    let (loaded_2slot, _) = runner
        .load_ptx(&ptx_2slot, 0.0, None, CarveoutPolicy::MaxL1, false)
        .expect("load compiled 2-slot protocol poll PTX");

    let slot_ring = Arc::new(
        runner
            .alloc_host_mapped_u64(4)
            .expect("alloc host-mapped 2-slot ring"),
    );
    let q_slot1: u64 = 1;
    // Slot 0 (offset 0..16): withdrawn (req != q_slot1, ans = 0)
    slot_ring.as_atomics()[0].store(999, Ordering::Release);
    slot_ring.as_atomics()[1].store(0, Ordering::Release);
    // Slot 1 (offset 16..32): issued for q = 1, answer pending
    slot_ring.as_atomics()[2].store(q_slot1, Ordering::Release);
    slot_ring.as_atomics()[3].store(0, Ordering::Release);
    outcome_buf.as_atomics()[0].store(0, Ordering::Release);

    let mut args_2slot = BindArgs::new()
        .with_buffer(0, &slot_ring)
        .with_buffer(1, &outcome_buf);
    for &word_idx in ctx_2slot.abi.param_words.values() {
        args_2slot = args_2slot.with_u64(word_idx, q_slot1);
    }
    runner
        .launch_async(&loaded_2slot, &plan, &args_2slot)
        .expect("launch 2-slot protocol in_dispatch_wait kernel");
    let ring_pub = Arc::clone(&slot_ring);
    let pub_slot1 = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(2));
        ring_pub.as_atomics()[3].store(q_slot1, Ordering::Release);
    });
    runner
        .synchronize()
        .expect("2-slot GPU in_dispatch_wait kernel must wake on slot 1 answer");
    pub_slot1.join().expect("slot 1 publisher join");
    let outcome_2slot = outcome_buf.as_atomics()[0].load(Ordering::Acquire);
    assert_eq!(
        outcome_2slot, OUTCOME_SUCCEEDED,
        "2-slot in_dispatch_wait (flight_slots=2, q=1, slot 0 withdrawn, slot 1 succeeded) must select slot 1 and execute on_success (got {outcome_2slot})"
    );
}

/// Live Blackwell Silicon Closure Witness for Mixed F16×NVFP4 Prefill:
/// Compiles the actual `lower_scheduled_kernel`-emitted mixed F16×NVFP4 prefill kernel
/// (`M = 16, N = 9, K = 128`, 2 CTAs in N so CTA 1 handles tail row `8` ONLY) and executes
/// on live SM120 silicon against:
/// - Row 0 of A = constant tiny `6.0 * 2^-12` (verifies `g = 2^-20`, never vanishes to 0!)
/// - Row 1 of A = large `5376.0` (verifies `g = 2.0`, never saturates at 2688!)
/// - Asymmetric rows `2..15` across both `K = 0..64` and `K = 64..128`
/// - Canonical `gguf_nvfp4` weights (`9 * 2 * 36 = 648` bytes EXACT, zero padding!)
/// - `GuardedF32Buffer` with `0xDEADBEEF` sentinels around the `16 * 9 = 144`-element output.
#[cfg(feature = "live-cuda")]
#[test]
fn live_cuda_nvfp4_prefill_asymmetric_m16_n9_k128() {
    let runner = CudaDirectRunner::open(0).expect("open CUDA device 0");
    let dev = runner.device_info();
    if dev.sm_major < 12 {
        eprintln!(
            "[live_cuda_nvfp4_prefill_asymmetric_m16_n9_k128] skipped on sm_{}{} (requires sm_120 Blackwell)",
            dev.sm_major, dev.sm_minor
        );
        return;
    }

    const M: usize = 16;
    const N: usize = 9;
    const K: usize = 128;
    const K_BLOCKS: usize = K / 64;

    let f16_fmt = OperandFormat::from_registry_name("f16").expect("f16 format");
    let nvfp4_fmt = OperandFormat::from_registry_name("gguf_nvfp4").expect("gguf_nvfp4 format");
    let f16_recipe = ExecutableOperandRecipe::try_new(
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
    let nvfp4_recipe = ExecutableOperandRecipe::try_new(
        nvfp4_fmt.clone(),
        OperandView::DirectNative(MatrixElem::NvFp4),
        None,
        DecodePlacement::InRegister,
        Some(sm120_nvfp4_atom()),
        None,
        vec![],
        false,
    )
    .expect("valid NVFP4 B recipe");

    let prog = build_dummy_program();
    let target = sm120_target_with_nvfp4();

    let mut builder = PlanBuilder::new(&prog, target);
    builder
        .push_kernel(
            ScheduledGraph {
                nodes: vec![ScheduledNode {
                    work_domains: vec![WorkDomainId(0)],
                    kind: ScheduledNodeKind::Contract {
                        contract_map: None,
                        stmts: vec![StmtId(0)],
                        recipes: vec![(TensorId(0), f16_recipe), (TensorId(1), nvfp4_recipe)],
                        tile_m: 16,
                        tile_n: 8,
                        tile_k: 64,
                        stages: 2,
                        use_cp_async: true,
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
            },
            DispatchGrid::Direct([
                SymExpr::Const((N as i64 + 7) / 8), // 2 CTAs in N (CTA 0: 0..8, CTA 1: tail row 8)
                SymExpr::Const(1),
                SymExpr::Const(1),
            ]),
            [128, 1, 1],
            ResourceBudget {
                regs_per_thread: 64,
                smem_bytes: 16 * 1024,
                min_ctas_per_sm: 1,
                required_subgroup_size: Some(32),
            },
        )
        .expect("push mixed F16xNVFP4 prefill kernel");
    let artifact = builder
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish prefill artifact");
    let bound = artifact
        .bind(
            InvocationId(128),
            vec![seismic_schedule::BoundTensorView {
                tensor: TensorId(1),
                live_extents: vec![N as u64, K as u64],
                generation: 1,
                verified_proofs: vec![seismic_operand::BindRequirement::NvFp4ScaleBit7Clear],
            }],
        )
        .expect("bind prefill");
    let kernel = match &artifact.step_graph().nodes()[0] {
        StepNode::Kernel(k) => k,
        _ => panic!("expected prefill kernel"),
    };

    let t_emit = Instant::now();
    let ctx = nvfp4_context(M, N, K);
    let emitter = PtxEmitter::new(PtxArch::Sm120, "nvfp4_prefill_asymmetric_m16_n9_k128", ctx.direct_launch_abi());
    lower_scheduled_kernel(&emitter, kernel, &ctx)
        .expect("lower mixed F16xNVFP4 prefill ScheduledKernel to SM120 PTX");
    let ptx = emitter.finish_module();
    let ptx_emit_ns = t_emit.elapsed().as_secs_f64() * 1e9;

    let (loaded, _compile_timing) = runner
        .load_ptx(&ptx, ptx_emit_ns, None, CarveoutPolicy::Default, false)
        .expect("load compiled SM120 mixed F16xNVFP4 prefill PTX");

    // Helper: decode F16 bits back to exact F32 (so host reference uses the exact F16 values).
    fn f16_bits_to_f32(bits: u16) -> f32 {
        let sign = u32::from(bits & 0x8000) << 16;
        let exp = (bits >> 10) & 0x1F;
        let frac = bits & 0x03FF;
        if exp == 0 {
            if frac == 0 {
                return f32::from_bits(sign);
            }
            let val = f32::from(frac) * 2.0f32.powi(-24);
            return if sign != 0 { -val } else { val };
        }
        if exp == 0x1F {
            return f32::from_bits(sign | 0x7F80_0000 | (u32::from(frac) << 13));
        }
        let f32_exp = u32::from(exp) + (127 - 15);
        f32::from_bits(sign | (f32_exp << 23) | (u32::from(frac) << 13))
    }

    // Build A (16 x 128 F16):
    // - Row 0: constant tiny `6.0 * 2^-12` (g = 2^-20, s = 256 -> exact `6.0 * 2^-12`)
    // - Row 1: constant large `5376.0` (g = 2.0, s = 448 -> exact `5376.0`)
    // - Rows 2..15: asymmetric values across both K=0..64 and K=64..128
    // - Row 15: `[qNaN (0x7E00), 1.0, 1.0, ..., 1.0]` -> NaN must dominate unsigned
    //   magnitude-bit row-max (`operand_rows.seismic:31-38`), making `g = NaN` and
    //   ALL `N = 9` outputs of row 15 `NaN`!
    let mut a_f16 = vec![0u16; M * K];
    let mut a_f32 = vec![0.0f32; M * K];
    let tiny_val = 6.0f32 * 2.0f32.powi(-12);
    for k in 0..K {
        let b0 = f32_to_f16_bits(tiny_val);
        a_f16[k] = b0;
        a_f32[k] = f16_bits_to_f32(b0);

        let b1 = f32_to_f16_bits(5376.0);
        a_f16[K + k] = b1;
        a_f32[K + k] = f16_bits_to_f32(b1);
    }
    for m in 2..(M - 1) {
        for k in 0..K {
            let grp = k / 16;
            let sign = if ((m + k + grp) % 3) == 0 { -1.0f32 } else { 1.0f32 };
            let mag = match (m + grp) % 6 {
                0 => 0.5,
                1 => 1.5,
                2 => 3.0,
                3 => 6.0,
                4 => 12.0,
                _ => 24.0,
            } * if k >= 64 { 2.0 } else { 1.0 };
            let v = sign * mag * (((k % 4) + 1) as f32 * 0.25);
            let bits = f32_to_f16_bits(v);
            a_f16[m * K + k] = bits;
            a_f32[m * K + k] = f16_bits_to_f32(bits);
        }
    }
    // Row 15: lone qNaN at k=0 paired with finite 1.0s everywhere else.
    let f16_qnan: u16 = 0x7E00;
    let f16_one: u16 = f32_to_f16_bits(1.0);
    a_f16[(M - 1) * K] = f16_qnan;
    a_f32[(M - 1) * K] = f16_bits_to_f32(f16_qnan);
    for k in 1..K {
        a_f16[(M - 1) * K + k] = f16_one;
        a_f32[(M - 1) * K + k] = f16_bits_to_f32(f16_one);
    }

    // Build canonical `gguf_nvfp4` weights for N = 9 rows x 2 K-blocks = 648 bytes EXACT!
    // Bytes [0..4): 4 distinct UE4M3 scale bytes; Bytes [4..36): 32 split-half E2M1 bytes.
    let mut b_bytes = vec![0u8; N * K_BLOCKS * 36];
    assert_eq!(b_bytes.len(), 648);
    let scale_pool: [u8; 16] = [
        0x30, 0x34, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C, 0x50, 0x54, 0x58, 0x5C, 0x60, 0x32, 0x3A,
        0x42,
    ];
    for n in 0..N {
        for kb in 0..K_BLOCKS {
            let off = (n * K_BLOCKS + kb) * 36;
            for g in 0..4usize {
                b_bytes[off + g] = scale_pool[(n * 5 + kb * 3 + g) % scale_pool.len()];
            }
            for j in 0..32usize {
                let lo_nib = (((n + kb * 3 + j) % 15) + 1) as u8 & 0x0F;
                let hi_nib = (((n * 2 + kb * 5 + j + 7) % 15) + 1) as u8 & 0x0F;
                b_bytes[off + 4 + j] = lo_nib | (hi_nib << 4);
            }
        }
    }

    // Canonical reference:
    // 1. Decode B via `OperandFormat::decode_block_reference`.
    let mut b_dec = vec![0.0f32; N * K];
    for n in 0..N {
        for kb in 0..K_BLOCKS {
            let off = (n * K_BLOCKS + kb) * 36;
            nvfp4_fmt
                .decode_block_reference(&b_bytes[off..off + 36], &mut b_dec[n * K + kb * 64..n * K + (kb + 1) * 64])
                .expect("decode canonical gguf_nvfp4 block");
        }
    }
    // 2. Quantize A rows using exact `operand_rows.seismic:35-46` (`nvfp4_row`) semantics.
    fn ref_ue4m3(v: f32) -> f32 {
        let exponent = ((v.to_bits() >> 23) & 255).max(121);
        let quantum = f32::from_bits((exponent - 3) << 23);
        ((v / quantum).round_ties_even() * quantum).min(448.0)
    }
    fn ref_e2m1(v: f32) -> f32 {
        let a = v.abs();
        let m = if a <= 0.25 {
            0.0
        } else if a < 0.75 {
            0.5
        } else if a <= 1.25 {
            1.0
        } else if a < 1.75 {
            1.5
        } else if a <= 2.5 {
            2.0
        } else if a < 3.5 {
            3.0
        } else if a <= 5.0 {
            4.0
        } else {
            6.0
        };
        if v < 0.0 { -m } else { m }
    }
    fn ref_nvfp4_global(amax_bits: u32) -> f32 {
        if amax_bits == 0 {
            return 1.0;
        }
        if amax_bits >= 0x7F80_0000 {
            return f32::NAN;
        }
        let amax = f32::from_bits(amax_bits);
        let bits = (amax / 2688.0).to_bits();
        let exp = (bits >> 23) + u32::from((bits & 0x007F_FFFF) != 0);
        f32::from_bits(exp.clamp(1, 254) << 23)
    }
    let mut a_quant = vec![0.0f32; M * K];
    for m in 0..M {
        let row = &a_f32[m * K..(m + 1) * K];
        // Unsigned magnitude-bit max matching `operand_rows.seismic:31-38` so NaN > +Inf > finite.
        let amax_bits = row
            .iter()
            .fold(0u32, |acc, &x| acc.max(x.to_bits() & 0x7FFF_FFFF));
        let g = ref_nvfp4_global(amax_bits);
        if g.is_nan() {
            for k in 0..K {
                a_quant[m * K + k] = f32::NAN;
            }
            continue;
        }
        for grp in 0..(K / 16) {
            let slice = &row[grp * 16..(grp + 1) * 16];
            let block_amax_bits = slice
                .iter()
                .fold(0u32, |acc, &x| acc.max(x.to_bits() & 0x7FFF_FFFF));
            let block_amax = f32::from_bits(block_amax_bits);
            let d = g * ref_ue4m3(block_amax / (6.0 * g));
            for i in 0..16 {
                a_quant[m * K + grp * 16 + i] = if d == 0.0 {
                    0.0
                } else {
                    ref_e2m1(slice[i] / d) * d
                };
            }
        }
    }
    // Verify row 0 tiny, row 1 large, and row 15 NaN in reference!
    assert_eq!(a_quant[0], tiny_val, "reference row 0 must recover exact 6*2^-12");
    assert_eq!(a_quant[K], 5376.0, "reference row 1 must recover exact 5376.0");
    assert!(
        a_quant[(M - 1) * K..M * K].iter().all(|v| v.is_nan()),
        "reference row 15 with lone qNaN must propagate NaN to all K elements"
    );

    let mut ref_c = vec![0.0f32; M * N];
    for m in 0..M {
        for n in 0..N {
            let mut sum = 0.0f64;
            for k in 0..K {
                sum += f64::from(a_quant[m * K + k]) * f64::from(b_dec[n * K + k]);
            }
            ref_c[m * N + n] = sum as f32;
        }
    }

    // Upload A (exact 4096 B), B (exact 648 B), and guarded C (144 elems + 16-elem sentinels each side).
    let d_a = runner.upload_slice(&a_f16).expect("upload A F16");
    let d_b = runner.upload_slice(&b_bytes).expect("upload B 648B gguf_nvfp4");
    let guarded_c = GuardedF32Buffer::new(M * N, 16);
    let d_c = runner
        .upload_slice(&guarded_c.data)
        .expect("upload guarded C");

    let plan = LaunchPlan::from_scheduled_kernel(kernel, &bound, &HashMap::new(), None)
        .expect("prefill launch plan");
    assert_eq!(plan.grid, [2, 1, 1]);
    assert_eq!(plan.block, [128, 1, 1]);

    let args = BindArgs::new()
        .with_buffer(0, &d_a)
        .with_buffer(1, &d_b)
        .with_buffer_offset(2, &d_c, guarded_c.payload_byte_offset());

    runner
        .launch_async(&loaded, &plan, &args)
        .expect("launch mixed F16xNVFP4 prefill kernel");
    runner
        .synchronize()
        .expect("synchronize mixed F16xNVFP4 prefill kernel");

    let raw_c = runner
        .download_vec::<f32>(&d_c, guarded_c.total_elems())
        .expect("download guarded C");
    let payload = guarded_c
        .verify_and_payload(&raw_c)
        .expect("output 0xDEADBEEF sentinels must remain intact");
    assert_eq!(payload.len(), M * N);

    // Row 0 (tiny 6*2^-12) must be non-zero (proving g = 2^-20 prevented underflow to 0).
    assert!(
        payload[0..N].iter().any(|&v| v.abs() > 0.0),
        "row 0 (tiny 6*2^-12) must produce non-zero outputs, got {:?}",
        &payload[0..N]
    );
    // Rows 0..15 (including row 0 tiny, row 1 large 5376, and tail column N = 8 in CTA 1)
    // must match reference within tolerance.
    let finite_elems = (M - 1) * N;
    let max_err = verify_f32_parity(&payload[..finite_elems], &ref_c[..finite_elems], 1e-4, 1e-3)
        .unwrap_or_else(|e| panic!("SM120 mixed F16xNVFP4 M=16 N=9 K=128 rows 0..15 parity failed: {e}\ngot[0..18]={:?}\nref[0..18]={:?}", &payload[0..18], &ref_c[0..18]));
    // Row 15 (`[qNaN, 1.0, ..., 1.0]`): ALL `N = 9` outputs (including tail N = 8) MUST be NaN!
    for n in 0..N {
        assert!(
            payload[(M - 1) * N + n].is_nan(),
            "row 15 col {n} must propagate NaN from lone qNaN activation, got {:?}",
            &payload[(M - 1) * N..M * N]
        );
    }
    eprintln!(
        "[live_cuda_nvfp4_prefill_asymmetric_m16_n9_k128] device={} PASS ({finite_elems}/{finite_elems} finite elems matched + {N}/{N} NaN row elems propagated, max_abs_err={max_err:.3e}, regs={:?}, smem={:?})",
        dev.name, loaded.stats.registers_per_thread, loaded.stats.static_smem_bytes,
    );
}

// ============================================================================
// Resident 16B-Aligned Split-Plane NVFP4 Decode Floor (`@rows16` & `@mma16`)
// ============================================================================

// Sequential rows use one or more rows per warp. The MMA16 layout distributes
// a fragment across an entire warp and performs its own tile mapping.
fn resident_row_mapping(
    geometry: &seismic_operand::ResidentRowGeometry,
    n: usize,
    tile_n: u32,
    block_x: u32,
) -> Option<seismic_schedule::MultiRowWarpMapping> {
    (geometry.code_order == seismic_operand::ResidentCodeOrder::RowMajorSequential)
        .then(|| seismic_schedule::MultiRowWarpMapping {
            logical_n: SymExpr::Const(n as i64),
            tile_n,
            rows_per_warp: tile_n / (block_x / 32),
            subgroup_size: 32,
            code_word_schedule: seismic_schedule::CodeWordSchedule::FullSubblockPreload,
            access_mode: seismic_schedule::AccessMode::Streaming,
            row_layout: seismic_schedule::WarpRowLayout::Contiguous,
            tile_m: 1,
            logical_m: SymExpr::Const(1),
            segments: Vec::new(),
        })
}

#[test]
fn resident_16b_split_plane_ptx_emission_host_check() {
    let prog = build_dummy_program();
    for &(fmt_name, tile_n, block_x, expect_zero_smem) in &[
        ("nvfp4g16a4@rows16", 8u32, 128u32, true),
        ("nvfp4g16a4@rows16", 4u32, 128u32, true),
        ("nvfp4g16a4@mma16", 16u32, 32u32, true),
        ("nvfp4g16a4@mma16", 64u32, 128u32, true),
        ("nvfp4g16a4@mma16", 16u32, 128u32, false),
    ] {
        let fmt = OperandFormat::from_registry_name(fmt_name).expect("resolve resident format");
        assert!(
            fmt.supports_16b_code_loads(),
            "{fmt_name} must prove 16B code loads"
        );
        let geometry = fmt.resident_row_geometry(4096).expect("resident geometry");
        let recipe = ExecutableOperandRecipe::try_new(
            fmt,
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
        .expect("resident decode recipe");

        let mut pb = PlanBuilder::new(&prog, sm120_target());
        pb.push_kernel_with_multi_row_warp_mapping(
            ScheduledGraph {
                nodes: vec![ScheduledNode {
                    work_domains: vec![WorkDomainId(0)],
                    kind: ScheduledNodeKind::Contract {
                        contract_map: None,
                        stmts: vec![StmtId(0)],
                        recipes: operands::projection(seismic_operand::DType::F16, recipe),
                        tile_m: 1,
                        tile_n,
                        tile_k: 4096,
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
                SymExpr::Const(i64::from(4096u32.div_ceil(tile_n))),
                SymExpr::Const(1),
                SymExpr::Const(1),
            ]),
            [block_x, 1, 1],
            ResourceBudget {
                regs_per_thread: 48,
                smem_bytes: if expect_zero_smem { 0 } else { 256 },
                min_ctas_per_sm: 2,
                required_subgroup_size: Some(32),
            },
            resident_row_mapping(&geometry, 4096, tile_n, block_x),
        )
        .expect("push resident kernel");
        let artifact = pb
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 1,
            })
            .expect("finish resident artifact");
        let kernel = match &artifact.step_graph().nodes()[0] {
            StepNode::Kernel(k) => k,
            _ => panic!("expected kernel"),
        };

        let ctx = nvfp4_decode_context(4096, 4096);
        let emitter = PtxEmitter::new(PtxArch::Sm120, "resident_16b_check", ctx.direct_launch_abi());
        lower_scheduled_kernel(&emitter, kernel, &ctx)
            .unwrap_or_else(|e| panic!("lower {fmt_name} (tile_n={tile_n}, block={block_x}): {e}"));
        let ptx = emitter.finish();

        assert!(ptx.contains(".target sm_120a"));
        assert!(
            ptx.contains("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32"),
            "{fmt_name} (tile_n={tile_n}, block={block_x}) must emit 128-bit streaming v4.u32 code loads"
        );
        assert!(ptx.contains("cvt.rn.f16x2.e2m1x2"));
        assert!(ptx.contains("fma.rn.f16x2"));
        assert!(!ptx.contains("cp.async"));
        if expect_zero_smem {
            assert!(
                !ptx.contains(".shared"),
                "{fmt_name} (tile_n={tile_n}, block={block_x}) must emit 0 SMEM"
            );
        }
        let loop_start = ptx.find("L_for_head_0:").expect("K-loop head");
        let loop_end = ptx.find("L_for_exit_1:").expect("K-loop exit");
        let k_loop = &ptx[loop_start..loop_end];
        assert!(
            !k_loop.contains("add.u64"),
            "{fmt_name} K-loop must have zero 64-bit pointer increments"
        );
    }
}

/// Live 256 MiB GDDR7 streaming read ceiling + null-kernel CUDA Graph launch floor probe
/// (zero hardcoded SKU tables; every CTA reduces into SMEM and writes non-zero sink).
#[cfg(feature = "live-cuda")]
fn probe_live_gddr7_floor(runner: &CudaDirectRunner) -> HardwareFloorSpec {
    let null_ptx = PtxEmitter::new(
        PtxArch::Sm120,
        "null_launch_probe_live",
        seismic_codegen::DirectLaunchAbi::new(0, 0),
    )
    .finish_module();
    let (null_loaded, _) = runner
        .load_ptx(&null_ptx, 0.0, None, CarveoutPolicy::MaxL1, false)
        .expect("compile null launch probe");
    let null_plan = LaunchPlan::direct([1, 1, 1], [1, 1, 1], 0, None).expect("null plan");
    let null_args = BindArgs::new();
    let null_graph = runner
        .capture_step_graph(&[(&null_loaded, &null_plan, &null_args)])
        .expect("capture null graph");
    let launch_floor_ns = runner
        .replay_graph_timed(&null_graph, 20, 200)
        .expect("time null graph");

    let probe_bytes: usize = 256 * 1024 * 1024;
    let threads_per_block: u32 = 256;
    let vecs_per_thread: u32 = 16;
    let grid_x = ((probe_bytes / 16) as u32) / (threads_per_block * vecs_per_thread);

    let emitter = PtxEmitter::new(
        PtxArch::Sm120,
        "gddr7_256mb_read_probe",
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
                let v = b.ld_global_v4_u32(
                    seismic_codegen::Window16B::verified(src, off, "dram_probe_16b"),
                    true,
                );
                let s01 = b.add_u32(v[0], v[1]);
                let s23 = b.add_u32(v[2], v[3]);
                b.assign_u32(acc, b.add_u32(acc, b.add_u32(s01, s23)));
                Ok(())
            })
            .expect("emit DRAM probe loop");

        let smem = emitter.shared_alloc("probe_cta_reduce", 4, threads_per_block * 4);
        let my_off = emitter.add_u32(smem, emitter.shl_u32(tid_x, emitter.const_u32(2)));
        emitter.st_shared_u32(my_off, acc);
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
                            b.assign_u32(cta_sum, b.add_u32(cta_sum, b.ld_shared_u32(l_off)));
                            Ok(())
                        },
                    )?;
                    b.st_global_u32(sink, b.shl_u32(cta_x, b.const_u32(2)), cta_sum);
                    Ok(())
                },
                |_| Ok(()),
            )
            .expect("emit DRAM probe sink store");
    }
    let ptx = emitter.finish_module();
    let (loaded, _) = runner
        .load_ptx(&ptx, 0.0, None, CarveoutPolicy::Default, true)
        .expect("compile DRAM probe");
    let src_init = vec![1u32; probe_bytes / 4];
    let d_src = runner.upload_slice(&src_init).expect("upload 256MiB probe");
    let d_sink = runner
        .alloc_device_bytes((grid_x as usize) * 4)
        .expect("alloc probe sink");
    let plan = LaunchPlan::direct(
        [grid_x, 1, 1],
        [threads_per_block, 1, 1],
        threads_per_block * 4,
        None,
    )
    .expect("probe plan");
    let args = BindArgs::new()
        .with_buffer(0, &d_src)
        .with_buffer(1, &d_sink);
    let probe_ns = runner
        .launch_timed(&loaded, &plan, &args, 5, 25)
        .expect("time 256MiB DRAM probe");
    let sink_host: Vec<u32> = runner
        .download_vec(&d_sink, grid_x as usize)
        .expect("download probe sink");
    let expected = threads_per_block * vecs_per_thread * 4;
    assert!(
        sink_host.iter().all(|&v| v == expected),
        "256MiB probe sink mismatch"
    );
    HardwareFloorSpec {
        device_name: runner.device_info().name.clone(),
        peak_hbm_gb_s: Some((probe_bytes as f64) / probe_ns),
        peak_compute_tflops: None,
        io_floor_ns: None,
        launch_floor_ns: Some(launch_floor_ns),
    }
}

/// Live 5-Projection Cold-Weight Decode Microbenchmark (`122+ MB`) on 16B-Aligned
/// Resident NVFP4 (`nvfp4g16a4@rows16` & `nvfp4g16a4@mma16`):
/// - Builds canonical `gguf_nvfp4` weights + host oracle (`decode_block_reference`),
/// - Repacks into 16B-aligned split-plane resident layout via `seismic_operand::repack_gguf_nvfp4`,
/// - Lowers via generic `ResidentRowGeometry`-driven 128-bit `ld.global.v4.u32` streaming codegen,
/// - Executes all 5 cold projections (`122.7+ MB`) in a single CUDA Graph,
/// - Verifies parity against the host `gguf_nvfp4` oracle + `0xDEADBEEF` sentinels + `0 B` spills,
/// - Reports `FloorLedger` `ExecutionGap` against the live 256 MiB GDDR7 ceiling probe.
#[cfg(feature = "live-cuda")]
#[test]
fn live_cuda_five_projection_cold_decode_resident_16b_floor() {
    let runner = CudaDirectRunner::open(0).expect("open CUDA device 0");
    let dev = runner.device_info();
    assert!(
        dev.sm_major >= 12,
        "live_cuda_five_projection_cold_decode_resident_16b_floor requires SM120+, got SM{}{}",
        dev.sm_major,
        dev.sm_minor
    );

    let floor_spec = probe_live_gddr7_floor(&runner);
    let ceiling_gb_s = floor_spec.peak_hbm_gb_s.unwrap_or(0.0);

    #[derive(Clone, Copy)]
    struct Proj {
        name: &'static str,
        k: usize,
        n: usize,
    }
    const PROJS: [Proj; 5] = [
        Proj { name: "qkv_proj", k: 4096, n: 6144 },
        Proj { name: "o_proj", k: 4096, n: 4096 },
        Proj { name: "gate_proj", k: 4096, n: 14336 },
        Proj { name: "up_proj", k: 4096, n: 14336 },
        Proj { name: "down_proj", k: 14336, n: 4096 },
    ];

    let gguf_fmt = OperandFormat::from_registry_name("gguf_nvfp4").expect("gguf_nvfp4");
    let sm120_caps = TargetCapabilities {
        backend: BackendTarget::Cuda {
            sm_arch: 120,
            has_nvfp4_mma: true,
            has_dp4a: true,
            has_bf16: true,
        },
        batch_m: 1,
        ..Default::default()
    };

    // Exact-in-F16 activations (multiples of 0.125 in [-0.375, +0.375]) so every 16-elem
    // group dot product in F16x2 has zero intermediate rounding error!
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

    // Build canonical `gguf_nvfp4` weights + host oracle via `decode_block_reference` ONCE.
    const POOL_SIZE: usize = 256;
    const SCALE_PALETTE: [u8; 8] = [0x30, 0x32, 0x34, 0x36, 0x38, 0x3A, 0x3C, 0x40];
    let mut gguf_fixtures: Vec<(Vec<u8>, Vec<f32>)> = Vec::with_capacity(PROJS.len());
    for (pidx, proj) in PROJS.iter().enumerate() {
        let x_f32 = if proj.k == 4096 {
            &x_4096_f32
        } else {
            &x_14336_f32
        };
        let mut pool_bytes = [[0u8; GGUF_NVFP4_BLOCK_BYTES]; POOL_SIZE];
        let mut pool_decoded = [[0.0f32; GGUF_NVFP4_BLOCK_ELEMS]; POOL_SIZE];
        for p in 0..POOL_SIZE {
            let blk_id = (pidx + 1) * 257 + p;
            for g in 0..4usize {
                pool_bytes[p][g] = SCALE_PALETTE[(blk_id * 3 + g) % SCALE_PALETTE.len()];
            }
            for byte_i in 0..32usize {
                let lo = ((blk_id * 7 + byte_i * 3 + 1) % 16) as u8;
                let hi = ((blk_id * 11 + byte_i * 5 + 2) % 16) as u8;
                pool_bytes[p][4 + byte_i] = (hi << 4) | (lo & 0x0F);
            }
            gguf_fmt
                .decode_block_reference(&pool_bytes[p], &mut pool_decoded[p])
                .expect("canonical gguf_nvfp4 decode_block_reference");
        }
        let blocks_per_row = proj.k / GGUF_NVFP4_BLOCK_ELEMS;
        let mut pool_dots = vec![0.0f32; POOL_SIZE * blocks_per_row];
        for blk in 0..blocks_per_row {
            let x_slice = &x_f32[blk * 64..(blk + 1) * 64];
            for p in 0..POOL_SIZE {
                let mut dot = 0.0f32;
                for i in 0..64 {
                    dot += pool_decoded[p][i] * x_slice[i];
                }
                pool_dots[blk * POOL_SIZE + p] = dot;
            }
        }
        let row_stride = blocks_per_row * GGUF_NVFP4_BLOCK_BYTES;
        let mut w_gguf = vec![0u8; proj.n * row_stride];
        let mut ref_y = vec![0.0f32; proj.n];
        for r in 0..proj.n {
            let dst = &mut w_gguf[r * row_stride..(r + 1) * row_stride];
            let mut sum = 0.0f32;
            for blk in 0..blocks_per_row {
                let p = (r * 17 + blk * 31 + pidx * 13) % POOL_SIZE;
                dst[blk * GGUF_NVFP4_BLOCK_BYTES..(blk + 1) * GGUF_NVFP4_BLOCK_BYTES]
                    .copy_from_slice(&pool_bytes[p]);
                sum += pool_dots[blk * POOL_SIZE + p];
            }
            ref_y[r] = sum;
        }
        gguf_fixtures.push((w_gguf, ref_y));
    }

    // Helper to run the full 5-projection CUDA Graph for a given resident format + schedule.
    let run_config = |label: &str, fmt_name: &str, tile_n: u32, block_x: u32| -> (f64, ExecutionGap, f32, u32) {
        let res_fmt = OperandFormat::from_registry_name(fmt_name).expect("resolve resident format");
        assert!(res_fmt.supports_16b_code_loads());
        let mut recipe = derive_recipes(&res_fmt, sm120_caps.clone())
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
            .expect("derive SM120 NativeUnpack(E2M1->F16x2)");
        if recipe.fold().is_none() {
            recipe = ExecutableOperandRecipe::try_new(
                res_fmt.clone(),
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
            .expect("resident recipe with fold");
        }

        let prog = LoopProgram {
            source_hash: 0x5090_16B0,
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
            work_domains: (0..PROJS.len())
                .map(|i| WorkDomainRecord {
                    id: WorkDomainId(i as u32),
                    kind: WorkDomainKind::Contraction,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                })
                .collect(),
        };

        let mut pb = PlanBuilder::new(&prog, sm120_target());
        for (idx, proj) in PROJS.iter().enumerate() {
            let grid_x = (proj.n as u32).div_ceil(tile_n);
            let geom = res_fmt
                .resident_row_geometry(proj.k as u64)
                .expect("resident_row_geometry");
            let smem_bytes = if geom.tile_rows > 1 && tile_n <= geom.tile_rows as u32 && block_x > 32 {
                (block_x / 32) * (geom.tile_rows as u32) * 4
            } else {
                0
            };
            pb.push_kernel_with_multi_row_warp_mapping(
                ScheduledGraph {
                    nodes: vec![ScheduledNode {
                        work_domains: vec![WorkDomainId(idx as u32)],
                        kind: ScheduledNodeKind::Contract {
                            contract_map: None,
                            stmts: vec![StmtId(idx as u32)],
                            recipes: operands::projection(seismic_operand::DType::F16, recipe.clone()),
                            tile_m: 1,
                            tile_n,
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
                    SymExpr::Const(grid_x as i64),
                    SymExpr::Const(1),
                    SymExpr::Const(1),
                ]),
                [block_x, 1, 1],
                ResourceBudget {
                    regs_per_thread: 48,
                    smem_bytes,
                    min_ctas_per_sm: 2,
                    required_subgroup_size: Some(32),
                },
                resident_row_mapping(&geom, proj.n, tile_n, block_x),
            )
            .expect("push projection kernel");
        }
        let artifact = pb
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 1,
            })
            .expect("finish 5-proj artifact");
        let bound = artifact.bind(InvocationId(16), vec![]).expect("bind 5-proj");

        struct Prep {
            name: &'static str,
            n: usize,
            k: usize,
            loaded: LoadedKernel,
            plan: LaunchPlan,
            args: BindArgs,
            _d_w: support::driver::DeviceBuffer,
            d_y: support::driver::DeviceBuffer,
            guarded_y: GuardedF32Buffer,
            weight_bytes: usize,
        }
        let mut preps = Vec::with_capacity(PROJS.len());
        let mut compile = CompileTiming::default();
        let mut max_regs: u32 = 0;

        for (idx, (proj, step_node)) in PROJS
            .iter()
            .zip(artifact.step_graph().nodes().iter())
            .enumerate()
        {
            let kernel = match step_node {
                StepNode::Kernel(k) => k,
                _ => panic!("expected kernel"),
            };
            let t_emit = Instant::now();
            let ctx = nvfp4_decode_context(proj.n, proj.k);
            let emitter = PtxEmitter::new(PtxArch::Sm120, format!("{label}_{}", proj.name), ctx.direct_launch_abi());
            lower_scheduled_kernel(&emitter, kernel, &ctx).expect("lower resident 16B PTX");
            let ptx = emitter.finish_module();
            let ptx_emit_ns = t_emit.elapsed().as_secs_f64() * 1e9;
            assert!(
                ptx.ptx
                    .contains("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32"),
                "{label}/{} must emit 128-bit streaming v4.u32 loads",
                proj.name
            );

            let plan = LaunchPlan::from_scheduled_kernel(kernel, &bound, &HashMap::new(), None)
                .expect("launch plan");
            let (loaded, c) = runner
                .load_ptx(&ptx, ptx_emit_ns, None, plan.carveout, true)
                .expect("compile & load resident 16B PTX");
            assert_eq!(loaded.stats.total_spill_bytes(), 0, "must have 0 B spills");
            max_regs = max_regs.max(loaded.stats.registers_per_thread.unwrap_or(0));
            compile.ptx_emit_ns += c.ptx_emit_ns;
            compile.ptxas_ns += c.ptxas_ns;
            compile.module_load_ns += c.module_load_ns;

            // Repack canonical gguf_nvfp4 -> 16B-aligned resident layout via single-owner repacker.
            let (repacked, layout) = repack_gguf_nvfp4(
                &res_fmt,
                &[proj.n as u64, proj.k as u64],
                &gguf_fixtures[idx].0,
            )
            .expect("repack_gguf_nvfp4");
            assert!(
                layout.supports_v4_u32_code_loads(),
                "{fmt_name} must prove v4.u32 code loads"
            );

            let weight_bytes = repacked.len();
            let d_w = runner.upload_slice(&repacked).expect("upload repacked W");
            let guarded_y = GuardedF32Buffer::new(proj.n, 64);
            let d_y = runner
                .upload_slice(&guarded_y.data)
                .expect("upload guarded Y");
            let x_buf = if proj.k == 4096 {
                &d_x_4096
            } else {
                &d_x_14336
            };
            let args = BindArgs::new()
                .with_buffer(0, &d_w)
                .with_buffer(1, x_buf)
                .with_buffer_offset(2, &d_y, guarded_y.payload_byte_offset());
            preps.push(Prep {
                name: proj.name,
                n: proj.n,
                k: proj.k,
                loaded,
                plan,
                args,
                _d_w: d_w,
                d_y,
                guarded_y,
                weight_bytes,
            });
        }

        let launches: Vec<(&LoadedKernel, &LaunchPlan, &BindArgs)> = preps
            .iter()
            .map(|p| (&p.loaded, &p.plan, &p.args))
            .collect();
        let captured = runner
            .capture_step_graph(&launches)
            .expect("capture 5-proj resident CUDA Graph");
        assert_eq!(captured.kernel_count, 5);
        let gpu_ns = runner
            .replay_graph_timed(&captured, 10, 50)
            .expect("replay 5-proj resident CUDA Graph");

        let mut worst_err: f32 = 0.0;
        let mut total_w: u64 = 0;
        let mut total_x: u64 = 0;
        let mut total_y: u64 = 0;
        let mut total_flops: u64 = 0;
        for (idx, p) in preps.iter().enumerate() {
            let dl: Vec<f32> = runner
                .download_vec(&p.d_y, p.guarded_y.total_elems())
                .expect("download Y");
            let payload = p
                .guarded_y
                .verify_and_payload(&dl)
                .unwrap_or_else(|e| panic!("{label}/{} sentinels corrupted: {e}", p.name));
            let err = verify_f32_parity(payload, &gguf_fixtures[idx].1, 1e-3, 1e-3)
                .unwrap_or_else(|e| panic!("{label}/{} parity failed: {e}", p.name));
            worst_err = worst_err.max(err);
            total_w += p.weight_bytes as u64;
            total_x += (p.k * 2) as u64;
            total_y += (p.n * 4) as u64;
            total_flops += (2 * p.n * p.k) as u64;
        }
        assert!(total_w >= 122_000_000, "cold weights must be >= 122 MB");

        let traffic = TrafficTotals::from_per_tensor(vec![
            TensorTraffic { tensor: TensorId(0), read_bytes: total_w, write_bytes: 0 },
            TensorTraffic { tensor: TensorId(1), read_bytes: total_x, write_bytes: 0 },
            TensorTraffic { tensor: TensorId(2), read_bytes: 0, write_bytes: total_y },
        ]);
        let report = build_execution_report(
            &bound,
            floor_spec.clone(),
            traffic,
            total_flops,
            gpu_ns,
            PtxasStats {
                registers_per_thread: Some(max_regs),
                static_smem_bytes: Some(0),
                spill_store_bytes: 0,
                spill_load_bytes: 0,
            },
            compile,
            0,
            0,
        );
        eprintln!(
            "[live_cuda_five_projection_cold_decode_resident_16b_floor] cfg={label} fmt={fmt_name} tile_n={tile_n} block={block_x} device={} weights={:.2}MB gpu={:.2} us achieved={:.2} GB/s ceiling={:.2} GB/s gap={:?} max_err={worst_err:.2e} max_regs={max_regs} spills=0B",
            dev.name,
            (total_w as f64) / 1e6,
            gpu_ns / 1e3,
            report.ledger.achieved_gb_s,
            ceiling_gb_s,
            report.ledger.gap,
        );
        (report.ledger.achieved_gb_s, report.ledger.gap, worst_err, max_regs)
    };

    // Evaluate both 16B-aligned split-plane resident layouts (`@rows16` & `@mma16`).
    let (gb_rows16_r1, gap_rows16_r1, _, _) = run_config("rows16_w4_r1", "nvfp4g16a4@rows16", 4, 128);
    let (gb_rows16_r2, gap_rows16_r2, _, _) = run_config("rows16_w4_r2", "nvfp4g16a4@rows16", 8, 128);
    let (gb_mma16_w4, gap_mma16_w4, _, _) = run_config("mma16_w4_t1", "nvfp4g16a4@mma16", 16, 128);
    let (gb_mma16_t4, gap_mma16_t4, _, _) = run_config("mma16_w4_t4", "nvfp4g16a4@mma16", 64, 128);

    let best_gb_s = gb_rows16_r1
        .max(gb_rows16_r2)
        .max(gb_mma16_w4)
        .max(gb_mma16_t4);
    eprintln!(
        "[live_cuda_five_projection_cold_decode_resident_16b_floor] SUMMARY device={} ceiling={ceiling_gb_s:.2} GB/s best={best_gb_s:.2} GB/s (rows16_r1={gap_rows16_r1:?}, rows16_r2={gap_rows16_r2:?}, mma16_w4={gap_mma16_w4:?}, mma16_t4={gap_mma16_t4:?})",
        dev.name
    );
}

/// Live Blackwell SM120 4-Warp Multi-N Prefill Floor Witness:
/// 1. Asymmetric multi-warp tail correctness (`M = 16, N = 45, K = 128`, `tile_m = 16, tile_n = 32,
///    tile_k = 64`, 4 warps/CTA = 128 threads, 2 CTAs in N):
///    - CTA 0: all 4 warps active on disjoint N-slices `[0..8), [8..16), [16..24), [24..32)`.
///    - CTA 1: warp 0 owns `[32..40)`, warp 1 owns masked tail `[40..45)`, warps 2 & 3 masked out.
///    - Verifies tiny row (`6*2^-12`), large row (`5376.0`), NaN row propagation, and `0xDEADBEEF`
///      output sentinels across all 45 columns!
/// 2. Live Blackwell throughput benchmark (`M = 512, N = 4096, K = 4096`, `tile_m = 16, tile_n = 32,
///    tile_k = 64`, 4 warps/CTA = 4x non-redundant `m16n8k64` MMAs per CTA), reporting `ptxas`
///    regs/spills, static SMEM, GPU time, achieved TFLOP/s, and output parity spot-check.
#[cfg(feature = "live-cuda")]
#[test]
fn live_cuda_nvfp4_prefill_multiwarp_floor() {
    let runner = CudaDirectRunner::open(0).expect("open CUDA device 0");
    let dev = runner.device_info();
    if dev.sm_major < 12 {
        eprintln!(
            "[live_cuda_nvfp4_prefill_multiwarp_floor] skipped on sm_{}{} (requires sm_120 Blackwell)",
            dev.sm_major, dev.sm_minor
        );
        return;
    }

    fn f16_bits_to_f32(bits: u16) -> f32 {
        let sign = u32::from(bits & 0x8000) << 16;
        let exp = (bits >> 10) & 0x1F;
        let frac = bits & 0x03FF;
        if exp == 0 {
            if frac == 0 {
                return f32::from_bits(sign);
            }
            let val = f32::from(frac) * 2.0f32.powi(-24);
            return if sign != 0 { -val } else { val };
        }
        if exp == 0x1F {
            return f32::from_bits(sign | 0x7F80_0000 | (u32::from(frac) << 13));
        }
        let f32_exp = u32::from(exp) + (127 - 15);
        f32::from_bits(sign | (f32_exp << 23) | (u32::from(frac) << 13))
    }
    fn ref_ue4m3(v: f32) -> f32 {
        let exponent = ((v.to_bits() >> 23) & 255).max(121);
        let quantum = f32::from_bits((exponent - 3) << 23);
        ((v / quantum).round_ties_even() * quantum).min(448.0)
    }
    fn ref_e2m1(v: f32) -> f32 {
        let a = v.abs();
        let m = if a <= 0.25 {
            0.0
        } else if a < 0.75 {
            0.5
        } else if a <= 1.25 {
            1.0
        } else if a < 1.75 {
            1.5
        } else if a <= 2.5 {
            2.0
        } else if a < 3.5 {
            3.0
        } else if a <= 5.0 {
            4.0
        } else {
            6.0
        };
        if v < 0.0 { -m } else { m }
    }
    fn ref_nvfp4_global(amax_bits: u32) -> f32 {
        if amax_bits == 0 {
            return 1.0;
        }
        if amax_bits >= 0x7F80_0000 {
            return f32::NAN;
        }
        let amax = f32::from_bits(amax_bits);
        let bits = (amax / 2688.0).to_bits();
        let exp = (bits >> 23) + u32::from((bits & 0x007F_FFFF) != 0);
        f32::from_bits(exp.clamp(1, 254) << 23)
    }
    fn quantize_a_row(row: &[f32]) -> Vec<f32> {
        let k = row.len();
        let amax_bits = row
            .iter()
            .fold(0u32, |acc, &x| acc.max(x.to_bits() & 0x7FFF_FFFF));
        let g = ref_nvfp4_global(amax_bits);
        if g.is_nan() {
            return vec![f32::NAN; k];
        }
        let mut out = vec![0.0f32; k];
        for grp in 0..(k / 16) {
            let slice = &row[grp * 16..(grp + 1) * 16];
            let block_amax_bits = slice
                .iter()
                .fold(0u32, |acc, &x| acc.max(x.to_bits() & 0x7FFF_FFFF));
            let block_amax = f32::from_bits(block_amax_bits);
            let d = g * ref_ue4m3(block_amax / (6.0 * g));
            for i in 0..16 {
                out[grp * 16 + i] = if d == 0.0 {
                    0.0
                } else {
                    ref_e2m1(slice[i] / d) * d
                };
            }
        }
        out
    }

    let build_and_load = |name: &str, m: usize, n: usize, k: usize, tile_n: u32, inv_id: u64| {
        let f16_fmt = OperandFormat::from_registry_name("f16").expect("f16 format");
        let nvfp4_fmt = OperandFormat::from_registry_name("gguf_nvfp4").expect("gguf_nvfp4 format");
        let f16_recipe = ExecutableOperandRecipe::try_new(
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
        let nvfp4_recipe = ExecutableOperandRecipe::try_new(
            nvfp4_fmt,
            OperandView::DirectNative(MatrixElem::NvFp4),
            None,
            DecodePlacement::InRegister,
            Some(sm120_nvfp4_atom()),
            None,
            vec![],
            false,
        )
        .expect("valid NVFP4 B recipe");

        let prog = build_dummy_program();
        let target = sm120_target_with_nvfp4();

        let grid_x = (n as i64 + tile_n as i64 - 1) / tile_n as i64;
        let grid_y = (m as i64 + 15) / 16;
        let mut builder = PlanBuilder::new(&prog, target);
        builder
            .push_kernel(
                ScheduledGraph {
                    nodes: vec![ScheduledNode {
                        work_domains: vec![WorkDomainId(0)],
                        kind: ScheduledNodeKind::Contract {
                            contract_map: None,
                            stmts: vec![StmtId(0)],
                            recipes: vec![(TensorId(0), f16_recipe), (TensorId(1), nvfp4_recipe)],
                            tile_m: 16,
                            tile_n,
                            tile_k: 64,
                            stages: 2,
                            use_cp_async: true,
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
                },
                DispatchGrid::Direct([
                    SymExpr::Const(grid_x),
                    SymExpr::Const(grid_y),
                    SymExpr::Const(1),
                ]),
                [128, 1, 1],
                ResourceBudget {
                    regs_per_thread: 64,
                    smem_bytes: 16 * 1024,
                    min_ctas_per_sm: 2,
                    required_subgroup_size: Some(32),
                },
            )
            .expect("push multi-warp prefill kernel");
        let artifact = builder
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 1,
            })
            .expect("finish multi-warp prefill artifact");
        let bound = artifact
            .bind(
                InvocationId(inv_id),
                vec![seismic_schedule::BoundTensorView {
                    tensor: TensorId(1),
                    live_extents: vec![n as u64, k as u64],
                    generation: 1,
                    verified_proofs: vec![seismic_operand::BindRequirement::NvFp4ScaleBit7Clear],
                }],
            )
            .expect("bind multi-warp prefill");
        let kernel = match &artifact.step_graph().nodes()[0] {
            StepNode::Kernel(k) => k,
            _ => panic!("expected prefill kernel"),
        };
        let t_emit = Instant::now();
        let ctx = nvfp4_context(m, n, k);
        let emitter = PtxEmitter::new(PtxArch::Sm120, name, ctx.direct_launch_abi());
        lower_scheduled_kernel(&emitter, kernel, &ctx)
            .expect("lower multi-warp prefill ScheduledKernel");
        let ptx = emitter.finish_module();
        let ptx_emit_ns = t_emit.elapsed().as_secs_f64() * 1e9;
        let (loaded, _compile) = runner
            .load_ptx(&ptx, ptx_emit_ns, None, CarveoutPolicy::Default, false)
            .expect("load multi-warp prefill PTX");
        let plan = LaunchPlan::from_scheduled_kernel(kernel, &bound, &HashMap::new(), None)
            .expect("multi-warp prefill launch plan");
        (loaded, plan)
    };

    // ------------------------------------------------------------------------
    // Part 1: Asymmetric 4-warp tail correctness (`M = 16, N = 45, K = 128`, tile_n = 32)
    // ------------------------------------------------------------------------
    {
        const M: usize = 16;
        const N: usize = 45;
        const K: usize = 128;
        const K_BLOCKS: usize = K / 64;
        let (loaded, plan) = build_and_load("nvfp4_prefill_4warp_m16_n45_k128", M, N, K, 32, 401);
        assert_eq!(plan.grid, [2, 1, 1]);
        assert_eq!(plan.block, [128, 1, 1]);
        assert_eq!(loaded.stats.spill_store_bytes, 0, "0B spill stores required");
        assert_eq!(loaded.stats.spill_load_bytes, 0, "0B spill loads required");

        let nvfp4_fmt = OperandFormat::from_registry_name("gguf_nvfp4").expect("gguf_nvfp4 format");
        let mut a_f16 = vec![0u16; M * K];
        let mut a_f32 = vec![0.0f32; M * K];
        let tiny_val = 6.0f32 * 2.0f32.powi(-12);
        for k in 0..K {
            let b0 = f32_to_f16_bits(tiny_val);
            a_f16[k] = b0;
            a_f32[k] = f16_bits_to_f32(b0);
            let b1 = f32_to_f16_bits(5376.0);
            a_f16[K + k] = b1;
            a_f32[K + k] = f16_bits_to_f32(b1);
        }
        for m in 2..(M - 1) {
            for k in 0..K {
                let grp = k / 16;
                let sign = if ((m + k + grp) % 3) == 0 { -1.0f32 } else { 1.0f32 };
                let mag = match (m + grp) % 6 {
                    0 => 0.5,
                    1 => 1.5,
                    2 => 3.0,
                    3 => 6.0,
                    4 => 12.0,
                    _ => 24.0,
                } * if k >= 64 { 2.0 } else { 1.0 };
                let v = sign * mag * (((k % 4) + 1) as f32 * 0.25);
                let bits = f32_to_f16_bits(v);
                a_f16[m * K + k] = bits;
                a_f32[m * K + k] = f16_bits_to_f32(bits);
            }
        }
        a_f16[(M - 1) * K] = 0x7E00;
        a_f32[(M - 1) * K] = f16_bits_to_f32(0x7E00);
        let f16_one = f32_to_f16_bits(1.0);
        for k in 1..K {
            a_f16[(M - 1) * K + k] = f16_one;
            a_f32[(M - 1) * K + k] = f16_bits_to_f32(f16_one);
        }

        let mut b_bytes = vec![0u8; N * K_BLOCKS * 36];
        let scale_pool: [u8; 16] = [
            0x30, 0x34, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C, 0x50, 0x54, 0x58, 0x5C, 0x60, 0x32,
            0x3A, 0x42,
        ];
        for n in 0..N {
            for kb in 0..K_BLOCKS {
                let off = (n * K_BLOCKS + kb) * 36;
                for g in 0..4usize {
                    b_bytes[off + g] = scale_pool[(n * 5 + kb * 3 + g) % scale_pool.len()];
                }
                for j in 0..32usize {
                    let lo_nib = (((n + kb * 3 + j) % 15) + 1) as u8 & 0x0F;
                    let hi_nib = (((n * 2 + kb * 5 + j + 7) % 15) + 1) as u8 & 0x0F;
                    b_bytes[off + 4 + j] = lo_nib | (hi_nib << 4);
                }
            }
        }

        let mut b_dec = vec![0.0f32; N * K];
        for n in 0..N {
            for kb in 0..K_BLOCKS {
                let off = (n * K_BLOCKS + kb) * 36;
                nvfp4_fmt
                    .decode_block_reference(
                        &b_bytes[off..off + 36],
                        &mut b_dec[n * K + kb * 64..n * K + (kb + 1) * 64],
                    )
                    .expect("decode gguf_nvfp4");
            }
        }
        let mut a_quant = vec![0.0f32; M * K];
        for m in 0..M {
            let q = quantize_a_row(&a_f32[m * K..(m + 1) * K]);
            a_quant[m * K..(m + 1) * K].copy_from_slice(&q);
        }
        let mut ref_c = vec![0.0f32; M * N];
        for m in 0..M {
            for n in 0..N {
                let mut sum = 0.0f64;
                for k in 0..K {
                    sum += f64::from(a_quant[m * K + k]) * f64::from(b_dec[n * K + k]);
                }
                ref_c[m * N + n] = sum as f32;
            }
        }

        let d_a = runner.upload_slice(&a_f16).expect("upload A");
        let d_b = runner.upload_slice(&b_bytes).expect("upload B");
        let guarded_c = GuardedF32Buffer::new(M * N, 16);
        let d_c = runner.upload_slice(&guarded_c.data).expect("upload C");
        let args = BindArgs::new()
            .with_buffer(0, &d_a)
            .with_buffer(1, &d_b)
            .with_buffer_offset(2, &d_c, guarded_c.payload_byte_offset());

        runner.launch_async(&loaded, &plan, &args).expect("launch 4-warp tail");
        runner.synchronize().expect("sync 4-warp tail");
        let raw_c = runner.download_vec::<f32>(&d_c, guarded_c.total_elems()).expect("dl C");
        let payload = guarded_c
            .verify_and_payload(&raw_c)
            .expect("4-warp tail sentinels intact");

        let finite_elems = (M - 1) * N;
        let max_err = verify_f32_parity(&payload[..finite_elems], &ref_c[..finite_elems], 1e-4, 1e-3)
            .unwrap_or_else(|e| panic!("4-warp M=16 N=45 K=128 parity failed: {e}"));
        for n in 0..N {
            assert!(
                payload[(M - 1) * N + n].is_nan(),
                "row 15 col {n} must propagate NaN across all 4 warps"
            );
        }
        eprintln!(
            "[live_cuda_nvfp4_prefill_multiwarp_floor] TAIL PASS M={M} N={N} K={K} tile_n=32 ({finite_elems}/{finite_elems} finite + {N}/{N} NaN, max_abs_err={max_err:.3e}, regs={:?}, smem={:?}, spills={}B/{}B)",
            loaded.stats.registers_per_thread,
            loaded.stats.static_smem_bytes,
            loaded.stats.spill_store_bytes,
            loaded.stats.spill_load_bytes,
        );
    }

    // ------------------------------------------------------------------------
    // Part 2: Live Blackwell throughput floor (`M = 512, N = 4096, K = 4096`, tile_n = 32)
    // ------------------------------------------------------------------------
    {
        const M: usize = 512;
        const N: usize = 4096;
        const K: usize = 4096;
        const K_BLOCKS: usize = K / 64;
        let (loaded, plan) = build_and_load("nvfp4_prefill_4warp_m512_n4096_k4096", M, N, K, 32, 402);
        assert_eq!(plan.grid, [(N / 32) as u32, (M / 16) as u32, 1]);
        assert_eq!(plan.block, [128, 1, 1]);
        assert_eq!(loaded.stats.spill_store_bytes, 0, "0B spill stores required");
        assert_eq!(loaded.stats.spill_load_bytes, 0, "0B spill loads required");

        // Deterministic F16 activations and canonical gguf_nvfp4 weights.
        let mut a_f16 = vec![0u16; M * K];
        let f16_vals: [u16; 8] = [
            f32_to_f16_bits(0.5),
            f32_to_f16_bits(-1.0),
            f32_to_f16_bits(1.5),
            f32_to_f16_bits(-2.0),
            f32_to_f16_bits(0.25),
            f32_to_f16_bits(-0.75),
            f32_to_f16_bits(1.25),
            f32_to_f16_bits(-0.5),
        ];
        for m in 0..M {
            for k in 0..K {
                a_f16[m * K + k] = f16_vals[(m * 7 + k * 3) & 7];
            }
        }
        let mut b_bytes = vec![0u8; N * K_BLOCKS * 36];
        let scale_pool: [u8; 8] = [0x38, 0x3C, 0x40, 0x44, 0x3A, 0x3E, 0x42, 0x46];
        for n in 0..N {
            for kb in 0..K_BLOCKS {
                let off = (n * K_BLOCKS + kb) * 36;
                for g in 0..4usize {
                    b_bytes[off + g] = scale_pool[(n + kb + g) & 7];
                }
                for j in 0..32usize {
                    let lo = (((n + kb + j) % 15) + 1) as u8 & 0x0F;
                    let hi = (((n * 3 + kb + j + 5) % 15) + 1) as u8 & 0x0F;
                    b_bytes[off + 4 + j] = lo | (hi << 4);
                }
            }
        }

        let d_a = runner.upload_slice(&a_f16).expect("upload A");
        let d_b = runner.upload_slice(&b_bytes).expect("upload B");
        let d_c = runner.upload_slice(&vec![0.0f32; M * N]).expect("upload C");
        let args = BindArgs::new()
            .with_buffer(0, &d_a)
            .with_buffer(1, &d_b)
            .with_buffer(2, &d_c);

        let launches = vec![(&loaded, &plan, &args)];
        let captured = runner
            .capture_step_graph(&launches)
            .expect("capture prefill CUDA Graph");
        let gpu_ns = runner
            .replay_graph_timed(&captured, 5, 25)
            .expect("replay prefill CUDA Graph");

        // Spot-check parity on 4 rows spanning CTAs and 32 cols spanning all 4 warps.
        let out_c = runner.download_vec::<f32>(&d_c, M * N).expect("download C");
        let nvfp4_fmt = OperandFormat::from_registry_name("gguf_nvfp4").expect("gguf_nvfp4 format");
        let mut worst_err = 0.0f32;
        for &m in &[0usize, 15, 256, M - 1] {
            let a_row_f32: Vec<f32> = a_f16[m * K..(m + 1) * K]
                .iter()
                .map(|&bits| f16_bits_to_f32(bits))
                .collect();
            let a_q = quantize_a_row(&a_row_f32);
            for &n in &[0usize, 7, 8, 15, 16, 23, 24, 31, 1024, N - 1] {
                let mut b_dec = vec![0.0f32; K];
                for kb in 0..K_BLOCKS {
                    let off = (n * K_BLOCKS + kb) * 36;
                    nvfp4_fmt
                        .decode_block_reference(&b_bytes[off..off + 36], &mut b_dec[kb * 64..(kb + 1) * 64])
                        .expect("decode gguf_nvfp4");
                }
                let mut ref_sum = 0.0f64;
                for k in 0..K {
                    ref_sum += f64::from(a_q[k]) * f64::from(b_dec[k]);
                }
                let got = out_c[m * N + n];
                let expected = ref_sum as f32;
                let abs_err = (got - expected).abs();
                let tol = 1e-3 + 1e-3 * expected.abs();
                assert!(
                    abs_err <= tol,
                    "spot-check mismatch at (m={m}, n={n}): got={got}, ref={expected}, abs_err={abs_err}"
                );
                worst_err = worst_err.max(abs_err);
            }
        }

        let flops = 2.0 * (M as f64) * (N as f64) * (K as f64);
        let tflops = flops / (gpu_ns * 1e-9) / 1e12;
        eprintln!(
            "[live_cuda_nvfp4_prefill_multiwarp_floor] BENCH device={} M={M} N={N} K={K} tile=16x32x64 block=128(4w) gpu={:.3} ms achieved={:.2} TFLOP/s regs={:?} smem={:?} spills={}B/{}B spot_max_err={worst_err:.3e}",
            dev.name,
            gpu_ns / 1e6,
            tflops,
            loaded.stats.registers_per_thread,
            loaded.stats.static_smem_bytes,
            loaded.stats.spill_store_bytes,
            loaded.stats.spill_load_bytes,
        );
    }
}

#[cfg(feature = "live-cuda")]
#[test]
fn live_cuda_nvfp4_prefill_2d_tiled_floor() {
    let runner = CudaDirectRunner::open(0).expect("open CUDA device 0");
    let dev = runner.device_info();
    if dev.sm_major < 12 {
        eprintln!(
            "[live_cuda_nvfp4_prefill_2d_tiled_floor] skipped on sm_{}{} (requires sm_120 Blackwell)",
            dev.sm_major, dev.sm_minor
        );
        return;
    }

    let build_and_load = |name: &str,
                          a_fmt_name: &str,
                          b_fmt_name: &str,
                          m: usize,
                          n: usize,
                          k: usize,
                          tile_m: u32,
                          tile_n: u32,
                          tile_k: u32,
                          stages: u8,
                          block_x: u32,
                          min_ctas_per_sm: u32,
                          inv_id: u64| {
        let a_fmt = OperandFormat::from_registry_name(a_fmt_name).expect("A format");
        let b_fmt = OperandFormat::from_registry_name(b_fmt_name).expect("B format");
        let a_is_f16 = a_fmt_name == "f16";
        let a_mma = if a_fmt_name.contains("@mma16") || a_fmt_name == "gguf_nvfp4" {
            Some(sm120_nvfp4_atom())
        } else {
            None
        };
        let a_recipe = ExecutableOperandRecipe::try_new(
            a_fmt,
            OperandView::DirectNative(if a_is_f16 {
                MatrixElem::F16
            } else {
                MatrixElem::NvFp4
            }),
            None,
            DecodePlacement::SharedTile,
            a_mma,
            None,
            vec![],
            false,
        )
        .expect("valid A recipe");
        let b_recipe = ExecutableOperandRecipe::try_new(
            b_fmt,
            OperandView::DirectNative(MatrixElem::NvFp4),
            None,
            DecodePlacement::InRegister,
            Some(sm120_nvfp4_atom()),
            None,
            vec![],
            false,
        )
        .expect("valid B recipe");

        let prog = build_dummy_program();
        let target = sm120_target_with_nvfp4();

        let grid_x = (n as i64 + tile_n as i64 - 1) / tile_n as i64;
        let grid_y = (m as i64 + tile_m as i64 - 1) / tile_m as i64;
        let mut builder = PlanBuilder::new(&prog, target);
        builder
            .push_kernel(
                ScheduledGraph {
                    nodes: vec![ScheduledNode {
                        work_domains: vec![WorkDomainId(0)],
                        kind: ScheduledNodeKind::Contract {
                            contract_map: None,
                            stmts: vec![StmtId(0)],
                            recipes: vec![(TensorId(0), a_recipe), (TensorId(1), b_recipe)],
                            tile_m,
                            tile_n,
                            tile_k,
                            stages,
                            use_cp_async: true,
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
                },
                DispatchGrid::Direct([
                    SymExpr::Const(grid_x),
                    SymExpr::Const(grid_y),
                    SymExpr::Const(1),
                ]),
                [block_x, 1, 1],
                ResourceBudget {
                    regs_per_thread: if min_ctas_per_sm == 1 { 168 } else { 96 },
                    smem_bytes: if min_ctas_per_sm == 1 {
                        96 * 1024
                    } else {
                        44 * 1024
                    },
                    min_ctas_per_sm,
                    required_subgroup_size: Some(32),
                },
            )
            .expect("push 2D tiled prefill kernel");
        let artifact = builder
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 1,
            })
            .expect("finish 2D tiled prefill artifact");
        let mut views = vec![seismic_schedule::BoundTensorView {
            tensor: TensorId(1),
            live_extents: vec![n as u64, k as u64],
            generation: 1,
            verified_proofs: vec![seismic_operand::BindRequirement::NvFp4ScaleBit7Clear],
        }];
        if !a_is_f16 {
            views.push(seismic_schedule::BoundTensorView {
                tensor: TensorId(0),
                live_extents: vec![m as u64, k as u64],
                generation: 1,
                verified_proofs: vec![seismic_operand::BindRequirement::NvFp4ScaleBit7Clear],
            });
        }
        let bound = artifact
            .bind(InvocationId(inv_id), views)
            .expect("bind 2D tiled prefill");
        let kernel = match &artifact.step_graph().nodes()[0] {
            StepNode::Kernel(k) => k,
            _ => panic!("expected prefill kernel"),
        };
        let t_emit = Instant::now();
        let ctx = nvfp4_context(m, n, k);
        let emitter = PtxEmitter::new(PtxArch::Sm120, name, ctx.direct_launch_abi());
        lower_scheduled_kernel(&emitter, kernel, &ctx)
            .expect("lower 2D tiled prefill ScheduledKernel");
        let ptx = emitter.finish_module();
        let ptx_emit_ns = t_emit.elapsed().as_secs_f64() * 1e9;
        let (loaded, _compile) = runner
            .load_ptx(&ptx, ptx_emit_ns, None, CarveoutPolicy::Default, false)
            .expect("load 2D tiled prefill PTX");
        let plan = LaunchPlan::from_scheduled_kernel(kernel, &bound, &HashMap::new(), None)
            .expect("2D tiled prefill launch plan");
        (loaded, plan)
    };

    let make_gguf_nvfp4 = |rows: usize, k: usize, seed: usize| -> Vec<u8> {
        let k_blocks = k / GGUF_NVFP4_BLOCK_ELEMS;
        let mut bytes = vec![0u8; rows * k_blocks * GGUF_NVFP4_BLOCK_BYTES];
        let scale_pool: [u8; 16] = [
            0x30, 0x34, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C, 0x32, 0x36, 0x3A, 0x3E, 0x42, 0x46,
            0x4A, 0x4E,
        ];
        for r in 0..rows {
            for kb in 0..k_blocks {
                let off = (r * k_blocks + kb) * GGUF_NVFP4_BLOCK_BYTES;
                for g in 0..4usize {
                    bytes[off + g] = scale_pool[(r * 5 + kb * 3 + g + seed) % scale_pool.len()];
                }
                for j in 0..32usize {
                    let lo = (((r + kb * 3 + j + seed) % 15) + 1) as u8 & 0x0F;
                    let hi = (((r * 3 + kb * 5 + j + 7 + seed) % 15) + 1) as u8 & 0x0F;
                    bytes[off + 4 + j] = lo | (hi << 4);
                }
            }
        }
        bytes
    };

    let gguf_fmt = OperandFormat::from_registry_name("gguf_nvfp4").expect("gguf_nvfp4");

    // ------------------------------------------------------------------------
    // Part 1: Asymmetric 2D-tiled tail correctness (`M = 77, N = 85, K = 256`,
    // `tile = 64x64x256`, `block = 128`) on `@rows16 x @rows16`, `@rows16 x @mma16`,
    // and `@mma16 x @mma16`.
    // ------------------------------------------------------------------------
    {
        const M: usize = 77;
        const N: usize = 85;
        const K: usize = 256;
        const K_BLOCKS: usize = K / 64;
        let a_gguf = make_gguf_nvfp4(M, K, 1);
        let b_gguf = make_gguf_nvfp4(N, K, 17);

        let mut a_dec = vec![0.0f32; M * K];
        for m in 0..M {
            for kb in 0..K_BLOCKS {
                let off = (m * K_BLOCKS + kb) * 36;
                gguf_fmt
                    .decode_block_reference(
                        &a_gguf[off..off + 36],
                        &mut a_dec[m * K + kb * 64..m * K + (kb + 1) * 64],
                    )
                    .expect("decode A");
            }
        }
        let mut b_dec = vec![0.0f32; N * K];
        for n in 0..N {
            for kb in 0..K_BLOCKS {
                let off = (n * K_BLOCKS + kb) * 36;
                gguf_fmt
                    .decode_block_reference(
                        &b_gguf[off..off + 36],
                        &mut b_dec[n * K + kb * 64..n * K + (kb + 1) * 64],
                    )
                    .expect("decode B");
            }
        }
        let mut ref_c = vec![0.0f32; M * N];
        for m in 0..M {
            for n in 0..N {
                let mut sum = 0.0f64;
                for k in 0..K {
                    sum += f64::from(a_dec[m * K + k]) * f64::from(b_dec[n * K + k]);
                }
                ref_c[m * N + n] = sum as f32;
            }
        }

        for (idx, (a_name, b_name)) in [
            ("nvfp4g16a4@rows16", "nvfp4g16a4@mma16"),
            ("nvfp4g16a4@mma16", "nvfp4g16a4@mma16"),
        ]
        .iter()
        .enumerate()
        {
            let a_fmt = OperandFormat::from_registry_name(a_name).expect("A fmt");
            let b_fmt = OperandFormat::from_registry_name(b_name).expect("B fmt");
            let (a_res, _) =
                repack_gguf_nvfp4(&a_fmt, &[M as u64, K as u64], &a_gguf).expect("repack A");
            let (b_res, _) =
                repack_gguf_nvfp4(&b_fmt, &[N as u64, K as u64], &b_gguf).expect("repack B");

            let (loaded, plan) = build_and_load(
                &format!("nvfp4_prefill_2d_tail_{idx}"),
                a_name,
                b_name,
                M,
                N,
                K,
                64,
                64,
                256,
                2,
                128,
                2,
                500 + idx as u64,
            );
            assert_eq!(loaded.stats.spill_store_bytes, 0, "0B spill stores required");
            assert_eq!(loaded.stats.spill_load_bytes, 0, "0B spill loads required");

            let d_a = runner.upload_slice(&a_res).expect("upload A");
            let d_b = runner.upload_slice(&b_res).expect("upload B");
            let guarded_c = GuardedF32Buffer::new(M * N, 16);
            let d_c = runner.upload_slice(&guarded_c.data).expect("upload C");
            let args = BindArgs::new()
                .with_buffer(0, &d_a)
                .with_buffer(1, &d_b)
                .with_buffer_offset(2, &d_c, guarded_c.payload_byte_offset());

            runner
                .launch_async(&loaded, &plan, &args)
                .expect("launch 2D tail");
            runner.synchronize().expect("sync 2D tail");
            let raw_c = runner
                .download_vec::<f32>(&d_c, guarded_c.total_elems())
                .expect("dl C");
            let payload = guarded_c
                .verify_and_payload(&raw_c)
                .expect("2D tail sentinels intact");
            let max_err = verify_f32_parity(payload, &ref_c, 1e-4, 1e-3)
                .unwrap_or_else(|e| panic!("2D tail {a_name} x {b_name} parity failed: {e}"));
            eprintln!(
                "[live_cuda_nvfp4_prefill_2d_tiled_floor] TAIL PASS {a_name} x {b_name} M={M} N={N} K={K} tile=64x64x256 stages=2 max_abs_err={max_err:.3e} regs={:?} smem={:?}B(s)+{}B(d) spills={}B/{}B",
                loaded.stats.registers_per_thread,
                loaded.stats.static_smem_bytes,
                loaded.signature.dynamic_smem_bytes,
                loaded.stats.spill_store_bytes,
                loaded.stats.spill_load_bytes,
            );
        }

        // Also verify 4-stage `cp.async` pipeline + async sub-superblock scales
        // + >48 KiB dynamic SMEM on asymmetric tail (`M=77, N=85, K=512`, `tile=128x128x128`, `stages=4`).
        {
            const M4: usize = 77;
            const N4: usize = 85;
            const K4: usize = 512;
            const K4_BLOCKS: usize = K4 / 64;
            let a4_gguf = make_gguf_nvfp4(M4, K4, 5);
            let b4_gguf = make_gguf_nvfp4(N4, K4, 23);
            let mut a4_dec = vec![0.0f32; M4 * K4];
            for m in 0..M4 {
                for kb in 0..K4_BLOCKS {
                    let off = (m * K4_BLOCKS + kb) * 36;
                    gguf_fmt
                        .decode_block_reference(
                            &a4_gguf[off..off + 36],
                            &mut a4_dec[m * K4 + kb * 64..m * K4 + (kb + 1) * 64],
                        )
                        .expect("decode A4");
                }
            }
            let mut b4_dec = vec![0.0f32; N4 * K4];
            for n in 0..N4 {
                for kb in 0..K4_BLOCKS {
                    let off = (n * K4_BLOCKS + kb) * 36;
                    gguf_fmt
                        .decode_block_reference(
                            &b4_gguf[off..off + 36],
                            &mut b4_dec[n * K4 + kb * 64..n * K4 + (kb + 1) * 64],
                        )
                        .expect("decode B4");
                }
            }
            let mut ref_c4 = vec![0.0f32; M4 * N4];
            for m in 0..M4 {
                for n in 0..N4 {
                    let mut sum = 0.0f64;
                    for k in 0..K4 {
                        sum += f64::from(a4_dec[m * K4 + k]) * f64::from(b4_dec[n * K4 + k]);
                    }
                    ref_c4[m * N4 + n] = sum as f32;
                }
            }
            let mma16_fmt = OperandFormat::from_registry_name("nvfp4g16a4@mma16").expect("mma16");
            let (a4_res, _) =
                repack_gguf_nvfp4(&mma16_fmt, &[M4 as u64, K4 as u64], &a4_gguf).expect("repack A4");
            let (b4_res, _) =
                repack_gguf_nvfp4(&mma16_fmt, &[N4 as u64, K4 as u64], &b4_gguf).expect("repack B4");
            let (loaded, plan) = build_and_load(
                "nvfp4_prefill_4stage_tail",
                "nvfp4g16a4@mma16",
                "nvfp4g16a4@mma16",
                M4,
                N4,
                K4,
                128,
                128,
                128,
                4,
                256,
                1,
                510,
            );
            assert!(
                loaded.signature.dynamic_smem_bytes > 49_152,
                "4-stage 128x128x128 must use >48 KiB dynamic SMEM, got {}",
                loaded.signature.dynamic_smem_bytes
            );
            assert_eq!(loaded.stats.spill_store_bytes, 0, "0B spill stores required");
            assert_eq!(loaded.stats.spill_load_bytes, 0, "0B spill loads required");
            let d_a4 = runner.upload_slice(&a4_res).expect("upload A4");
            let d_b4 = runner.upload_slice(&b4_res).expect("upload B4");
            let guarded_c4 = GuardedF32Buffer::new(M4 * N4, 16);
            let d_c4 = runner.upload_slice(&guarded_c4.data).expect("upload C4");
            let args4 = BindArgs::new()
                .with_buffer(0, &d_a4)
                .with_buffer(1, &d_b4)
                .with_buffer_offset(2, &d_c4, guarded_c4.payload_byte_offset());
            runner.launch_async(&loaded, &plan, &args4).expect("launch 4-stage tail");
            runner.synchronize().expect("sync 4-stage tail");
            let raw_c4 = runner
                .download_vec::<f32>(&d_c4, guarded_c4.total_elems())
                .expect("dl C4");
            let payload4 = guarded_c4
                .verify_and_payload(&raw_c4)
                .expect("4-stage tail sentinels intact");
            let max_err4 = verify_f32_parity(payload4, &ref_c4, 1e-4, 1e-3)
                .unwrap_or_else(|e| panic!("4-stage tail parity failed: {e}"));
            eprintln!(
                "[live_cuda_nvfp4_prefill_2d_tiled_floor] TAIL PASS 4-stage mma16 x mma16 M={M4} N={N4} K={K4} tile=128x128x128 stages=4 max_abs_err={max_err4:.3e} regs={:?} smem={:?}B(s)+{}B(d) spills={}B/{}B",
                loaded.stats.registers_per_thread,
                loaded.stats.static_smem_bytes,
                loaded.signature.dynamic_smem_bytes,
                loaded.stats.spill_store_bytes,
                loaded.stats.spill_load_bytes,
            );
        }
    }

    // ------------------------------------------------------------------------
    // Part 2: Live Blackwell RTX 5090 TFLOP/s floor benchmarks
    // (`M = 1024, 2048, 4096`, `N = 4096, K = 4096`)
    // ------------------------------------------------------------------------
    struct BenchCfg {
        label: &'static str,
        a_fmt: &'static str,
        b_fmt: &'static str,
        m: usize,
        n: usize,
        k: usize,
        tile_m: u32,
        tile_n: u32,
        tile_k: u32,
        stages: u8,
        block_x: u32,
        min_ctas_per_sm: u32,
    }
    let configs = [
        BenchCfg {
            label: "m1024_128x128x128_2s_8w",
            a_fmt: "nvfp4g16a4@mma16",
            b_fmt: "nvfp4g16a4@mma16",
            m: 1024,
            n: 4096,
            k: 4096,
            tile_m: 128,
            tile_n: 128,
            tile_k: 128,
            stages: 2,
            block_x: 256,
            min_ctas_per_sm: 2,
        },
        BenchCfg {
            label: "m1024_128x128x128_4s_8w",
            a_fmt: "nvfp4g16a4@mma16",
            b_fmt: "nvfp4g16a4@mma16",
            m: 1024,
            n: 4096,
            k: 4096,
            tile_m: 128,
            tile_n: 128,
            tile_k: 128,
            stages: 4,
            block_x: 256,
            min_ctas_per_sm: 1,
        },
        BenchCfg {
            label: "m1024_128x64x128_5s_8w",
            a_fmt: "nvfp4g16a4@mma16",
            b_fmt: "nvfp4g16a4@mma16",
            m: 1024,
            n: 4096,
            k: 4096,
            tile_m: 128,
            tile_n: 64,
            tile_k: 128,
            stages: 5,
            block_x: 256,
            min_ctas_per_sm: 1,
        },
        BenchCfg {
            label: "m1024_128x128x256_2s_8w",
            a_fmt: "nvfp4g16a4@mma16",
            b_fmt: "nvfp4g16a4@mma16",
            m: 1024,
            n: 4096,
            k: 4096,
            tile_m: 128,
            tile_n: 128,
            tile_k: 256,
            stages: 2,
            block_x: 256,
            min_ctas_per_sm: 1,
        },
        BenchCfg {
            label: "m2048_128x128x128_2s_8w",
            a_fmt: "nvfp4g16a4@mma16",
            b_fmt: "nvfp4g16a4@mma16",
            m: 2048,
            n: 4096,
            k: 4096,
            tile_m: 128,
            tile_n: 128,
            tile_k: 128,
            stages: 2,
            block_x: 256,
            min_ctas_per_sm: 2,
        },
        BenchCfg {
            label: "m2048_128x128x128_4s_8w",
            a_fmt: "nvfp4g16a4@mma16",
            b_fmt: "nvfp4g16a4@mma16",
            m: 2048,
            n: 4096,
            k: 4096,
            tile_m: 128,
            tile_n: 128,
            tile_k: 128,
            stages: 4,
            block_x: 256,
            min_ctas_per_sm: 1,
        },
        BenchCfg {
            label: "m4096_128x128x128_2s_8w",
            a_fmt: "nvfp4g16a4@mma16",
            b_fmt: "nvfp4g16a4@mma16",
            m: 4096,
            n: 4096,
            k: 4096,
            tile_m: 128,
            tile_n: 128,
            tile_k: 128,
            stages: 2,
            block_x: 256,
            min_ctas_per_sm: 2,
        },
        BenchCfg {
            label: "m4096_128x128x128_4s_8w",
            a_fmt: "nvfp4g16a4@mma16",
            b_fmt: "nvfp4g16a4@mma16",
            m: 4096,
            n: 4096,
            k: 4096,
            tile_m: 128,
            tile_n: 128,
            tile_k: 128,
            stages: 4,
            block_x: 256,
            min_ctas_per_sm: 1,
        },
        BenchCfg {
            label: "m4096_128x64x128_3s_8w",
            a_fmt: "nvfp4g16a4@mma16",
            b_fmt: "nvfp4g16a4@mma16",
            m: 4096,
            n: 4096,
            k: 4096,
            tile_m: 128,
            tile_n: 64,
            tile_k: 128,
            stages: 3,
            block_x: 256,
            min_ctas_per_sm: 2,
        },
        BenchCfg {
            label: "m4096_128x128x256_2s_8w",
            a_fmt: "nvfp4g16a4@mma16",
            b_fmt: "nvfp4g16a4@mma16",
            m: 4096,
            n: 4096,
            k: 4096,
            tile_m: 128,
            tile_n: 128,
            tile_k: 256,
            stages: 2,
            block_x: 256,
            min_ctas_per_sm: 1,
        },
        BenchCfg {
            label: "m4096_k8192_128x128x128_2s_8w",
            a_fmt: "nvfp4g16a4@mma16",
            b_fmt: "nvfp4g16a4@mma16",
            m: 4096,
            n: 4096,
            k: 8192,
            tile_m: 128,
            tile_n: 128,
            tile_k: 128,
            stages: 2,
            block_x: 256,
            min_ctas_per_sm: 2,
        },
        BenchCfg {
            label: "m4096_k8192_128x128x128_4s_8w",
            a_fmt: "nvfp4g16a4@mma16",
            b_fmt: "nvfp4g16a4@mma16",
            m: 4096,
            n: 4096,
            k: 8192,
            tile_m: 128,
            tile_n: 128,
            tile_k: 128,
            stages: 4,
            block_x: 256,
            min_ctas_per_sm: 1,
        },
        BenchCfg {
            label: "m4096_k8192_128x128x256_2s_8w",
            a_fmt: "nvfp4g16a4@mma16",
            b_fmt: "nvfp4g16a4@mma16",
            m: 4096,
            n: 4096,
            k: 8192,
            tile_m: 128,
            tile_n: 128,
            tile_k: 256,
            stages: 2,
            block_x: 256,
            min_ctas_per_sm: 1,
        },
    ];

    // Prepare shared GGUF source buffers for K=4096 and K=8192.
    let a_gguf_4096 = make_gguf_nvfp4(4096, 4096, 3);
    let b_gguf_4096 = make_gguf_nvfp4(4096, 4096, 11);
    let a_gguf_8192 = make_gguf_nvfp4(4096, 8192, 7);
    let b_gguf_8192 = make_gguf_nvfp4(4096, 8192, 19);
    let mma16_fmt = OperandFormat::from_registry_name("nvfp4g16a4@mma16").expect("mma16");
    let (a_mma16_4096, _) =
        repack_gguf_nvfp4(&mma16_fmt, &[4096, 4096], &a_gguf_4096).expect("repack A mma16 4096");
    let (b_mma16_4096, _) =
        repack_gguf_nvfp4(&mma16_fmt, &[4096, 4096], &b_gguf_4096).expect("repack B mma16 4096");
    let (a_mma16_8192, _) =
        repack_gguf_nvfp4(&mma16_fmt, &[4096, 8192], &a_gguf_8192).expect("repack A mma16 8192");
    let (b_mma16_8192, _) =
        repack_gguf_nvfp4(&mma16_fmt, &[4096, 8192], &b_gguf_8192).expect("repack B mma16 8192");
    let d_a_mma16_4096 = runner.upload_slice(&a_mma16_4096).expect("upload A mma16 4096");
    let d_b_mma16_4096 = runner.upload_slice(&b_mma16_4096).expect("upload B mma16 4096");
    let d_a_mma16_8192 = runner.upload_slice(&a_mma16_8192).expect("upload A mma16 8192");
    let d_b_mma16_8192 = runner.upload_slice(&b_mma16_8192).expect("upload B mma16 8192");
    let d_c = runner
        .upload_slice(&vec![0.0f32; 4096 * 4096])
        .expect("upload C");

    for (idx, cfg) in configs.iter().enumerate() {
        let (loaded, plan) = build_and_load(
            cfg.label,
            cfg.a_fmt,
            cfg.b_fmt,
            cfg.m,
            cfg.n,
            cfg.k,
            cfg.tile_m,
            cfg.tile_n,
            cfg.tile_k,
            cfg.stages,
            cfg.block_x,
            cfg.min_ctas_per_sm,
            600 + idx as u64,
        );
        assert_eq!(
            loaded.stats.spill_store_bytes, 0,
            "{}: 0B spill stores required",
            cfg.label
        );
        assert_eq!(
            loaded.stats.spill_load_bytes, 0,
            "{}: 0B spill loads required",
            cfg.label
        );

        let (d_a_buf, d_b_buf, a_gguf_ref, b_gguf_ref) = if cfg.k == 8192 {
            (
                &d_a_mma16_8192,
                &d_b_mma16_8192,
                &a_gguf_8192,
                &b_gguf_8192,
            )
        } else {
            (
                &d_a_mma16_4096,
                &d_b_mma16_4096,
                &a_gguf_4096,
                &b_gguf_4096,
            )
        };
        let args = BindArgs::new()
            .with_buffer(0, d_a_buf)
            .with_buffer(1, d_b_buf)
            .with_buffer(2, &d_c);

        let launches = vec![(&loaded, &plan, &args)];
        let captured = runner
            .capture_step_graph(&launches)
            .expect("capture 2D prefill CUDA Graph");
        let gpu_ns = runner
            .replay_graph_timed(&captured, 10, 40)
            .expect("replay 2D prefill CUDA Graph");

        let out_c = runner
            .download_vec::<f32>(&d_c, cfg.m * cfg.n)
            .expect("download C");
        let k_blocks = cfg.k / 64;
        let mut worst_err = 0.0f32;
        for &m in &[0usize, 15, 63, 64, cfg.m / 2, cfg.m - 1] {
            let mut a_row = vec![0.0f32; cfg.k];
            for kb in 0..k_blocks {
                let off = (m * k_blocks + kb) * 36;
                gguf_fmt
                    .decode_block_reference(
                        &a_gguf_ref[off..off + 36],
                        &mut a_row[kb * 64..(kb + 1) * 64],
                    )
                    .expect("decode A");
            }
            for &n in &[0usize, 7, 8, 31, 32, 63, 64, 2048, cfg.n - 1] {
                let mut b_row = vec![0.0f32; cfg.k];
                for kb in 0..k_blocks {
                    let off = (n * k_blocks + kb) * 36;
                    gguf_fmt
                        .decode_block_reference(
                            &b_gguf_ref[off..off + 36],
                            &mut b_row[kb * 64..(kb + 1) * 64],
                        )
                        .expect("decode B");
                }
                let mut ref_sum = 0.0f64;
                for k in 0..cfg.k {
                    ref_sum += f64::from(a_row[k]) * f64::from(b_row[k]);
                }
                let got = out_c[m * cfg.n + n];
                let expected = ref_sum as f32;
                let abs_err = (got - expected).abs();
                let tol = 1e-3 + 1e-3 * expected.abs();
                assert!(
                    abs_err <= tol,
                    "{}: spot-check mismatch at (m={m}, n={n}): got={got}, ref={expected}, abs_err={abs_err}",
                    cfg.label
                );
                worst_err = worst_err.max(abs_err);
            }
        }

        let flops = 2.0 * (cfg.m as f64) * (cfg.n as f64) * (cfg.k as f64);
        let tflops = flops / (gpu_ns * 1e-9) / 1e12;
        let pct_peak = 100.0 * tflops / 1676.0;
        eprintln!(
            "[live_cuda_nvfp4_prefill_2d_tiled_floor] BENCH {} device={} M={} N={} K={} tile={}x{}x{} stages={} block={} gpu={:.3} ms achieved={:.2} TFLOP/s ({:.1}% of 1676 TF) regs={:?} smem={:?}B(s)+{}B(d) spills={}B/{}B spot_max_err={worst_err:.3e}",
            cfg.label,
            dev.name,
            cfg.m,
            cfg.n,
            cfg.k,
            cfg.tile_m,
            cfg.tile_n,
            cfg.tile_k,
            cfg.stages,
            cfg.block_x,
            gpu_ns / 1e6,
            tflops,
            pct_peak,
            loaded.stats.registers_per_thread,
            loaded.stats.static_smem_bytes,
            loaded.signature.dynamic_smem_bytes,
            loaded.stats.spill_store_bytes,
            loaded.stats.spill_load_bytes,
        );
    }
}

/// Live RTX 5090 (`sm_120a`) 3-WG Cooperative Warp-Specialized 1-CTA TMA NVFP4
/// Prefill Floor test + asymmetric parity verification:
/// - 1 Producer WG (`setmaxnreg.dec 40`) issuing `cp.async.bulk.tensor.2d` loads
///   into a 4-stage 128B-aligned SMEM ring synchronized via `mbarrier` full/empty.
/// - 2 Consumer WGs (`setmaxnreg.inc 232`, 8 warps) executing overlapped
///   `m16n8k64` MMAs with conflict-free `LDS.128` paired B loads.
#[cfg(feature = "live-cuda")]
#[test]
fn live_cuda_nvfp4_prefill_tma_warp_spec_floor() {
    let runner = CudaDirectRunner::open(0).expect("open CUDA device 0");
    let dev = runner.device_info();
    if dev.sm_major < 12 {
        eprintln!(
            "[live_cuda_nvfp4_prefill_tma_warp_spec_floor] skipped on sm_{}{} (requires sm_120 Blackwell)",
            dev.sm_major, dev.sm_minor
        );
        return;
    }

    let gguf_fmt = OperandFormat::from_registry_name("gguf_nvfp4").expect("gguf_nvfp4");
    let mma16_fmt = OperandFormat::from_registry_name("nvfp4g16a4@mma16").expect("mma16");

    let make_gguf_nvfp4 = |rows: usize, k: usize, seed: usize| -> Vec<u8> {
        let k_blocks = k / 64;
        let mut buf = vec![0u8; rows * k_blocks * 36];
        for r in 0..rows {
            for kb in 0..k_blocks {
                let off = (r * k_blocks + kb) * 36;
                for b in 0..32 {
                    let lo = ((r * 7 + kb * 3 + b * 5 + seed) & 0xF) as u8;
                    let hi = ((r * 11 + kb * 13 + b * 3 + seed + 1) & 0xF) as u8;
                    buf[off + b] = lo | (hi << 4);
                }
                for sb in 0..4 {
                    buf[off + 32 + sb] = 0x38 + (((r + kb + sb + seed) % 5) as u8);
                }
            }
        }
        buf
    };

    let encode_mma16_tma_descs = |buf: &support::DeviceBuffer,
                                  rows: usize,
                                  k: usize,
                                  tile_rows: u32,
                                  tile_k: u32|
     -> (support::BoundTensorMap, support::BoundTensorMap) {
        let geom = mma16_fmt
            .resident_row_geometry(k as u64)
            .expect("resident_row_geometry");
        let global_tiles16 = (rows as u64).div_ceil(16);
        let cta_tiles16 = tile_rows / 16;
        let k_substeps = tile_k / 64;
        let code_tile_bytes = k_substeps * 512;
        let (code_dtype, code_global_dim0, code_box_dim0) = if code_tile_bytes <= 1024 {
            (
                CUtensorMapDataType::Uint32,
                geom.row_groups * 128,
                code_tile_bytes / 4,
            )
        } else {
            (
                CUtensorMapDataType::Uint64,
                geom.row_groups * 64,
                code_tile_bytes / 8,
            )
        };
        let code_desc = runner
            .encode_tensor_map_2d(
                code_dtype,
                buf,
                geom.code_plane_offset_in_tile,
                [code_global_dim0, global_tiles16],
                geom.tile_stride_bytes,
                [code_box_dim0, cta_tiles16],
                CUtensorMapSwizzle::None,
                CUtensorMapL2promotion::L2_128B,
            )
            .expect("encode code TMA descriptor");
        let scale_desc = runner
            .encode_tensor_map_2d(
                CUtensorMapDataType::Uint32,
                buf,
                geom.scale_plane_offset_in_tile,
                [geom.row_groups * 16, global_tiles16],
                geom.tile_stride_bytes,
                [64, cta_tiles16],
                CUtensorMapSwizzle::None,
                CUtensorMapL2promotion::L2_128B,
            )
            .expect("encode scale TMA descriptor");
        (code_desc, scale_desc)
    };

    let build_and_load = |label: &str,
                          m: usize,
                          n: usize,
                          k: usize,
                          tile_m: u32,
                          tile_n: u32,
                          tile_k: u32,
                          stages: u8,
                          block_x: u32,
                          persistent_sms: Option<u32>,
                          inv_id: u64|
     -> (LoadedKernel, LaunchPlan) {
        let a_recipe = ExecutableOperandRecipe::try_new(
            mma16_fmt.clone(),
            OperandView::DirectNative(MatrixElem::NvFp4),
            None,
            DecodePlacement::SharedTile,
            Some(sm120_nvfp4_atom()),
            None,
            vec![],
            false,
        )
        .expect("valid A recipe");
        let b_recipe = ExecutableOperandRecipe::try_new(
            mma16_fmt.clone(),
            OperandView::DirectNative(MatrixElem::NvFp4),
            None,
            DecodePlacement::InRegister,
            Some(sm120_nvfp4_atom()),
            None,
            vec![],
            false,
        )
        .expect("valid B recipe");

        let prog = build_dummy_program();
        let target = sm120_target_with_nvfp4();

        let grid_n = (n as i64 + tile_n as i64 - 1) / tile_n as i64;
        let grid_m = (m as i64 + tile_m as i64 - 1) / tile_m as i64;
        let (launch_grid_x, launch_grid_y) = if let Some(sms) = persistent_sms {
            let total = (grid_m * grid_n).max(1);
            ((sms as i64).min(total), 1i64)
        } else {
            (grid_n, grid_m)
        };
        let mut builder = PlanBuilder::new(&prog, target);
        builder
            .push_kernel(
                ScheduledGraph {
                    nodes: vec![ScheduledNode {
                        work_domains: vec![WorkDomainId(0)],
                        kind: ScheduledNodeKind::Contract {
                            contract_map: None,
                            stmts: vec![StmtId(0)],
                            recipes: vec![(TensorId(0), a_recipe), (TensorId(1), b_recipe)],
                            tile_m,
                            tile_n,
                            tile_k,
                            stages,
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
                },
                DispatchGrid::Direct([
                    SymExpr::Const(launch_grid_x),
                    SymExpr::Const(launch_grid_y),
                    SymExpr::Const(1),
                ]),
                [block_x, 1, 1],
                ResourceBudget {
                    regs_per_thread: 168,
                    smem_bytes: 96 * 1024,
                    min_ctas_per_sm: 1,
                    required_subgroup_size: Some(32),
                },
            )
            .expect("push TMA warp-spec kernel");
        let artifact = builder
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 1,
            })
            .expect("finish TMA warp-spec artifact");
        let views = vec![
            BoundTensorView {
                tensor: TensorId(0),
                live_extents: vec![m as u64, k as u64],
                generation: 1,
                verified_proofs: vec![seismic_operand::BindRequirement::NvFp4ScaleBit7Clear],
            },
            BoundTensorView {
                tensor: TensorId(1),
                live_extents: vec![n as u64, k as u64],
                generation: 1,
                verified_proofs: vec![seismic_operand::BindRequirement::NvFp4ScaleBit7Clear],
            },
        ];
        let bound = artifact
            .bind(InvocationId(inv_id), views)
            .expect("bind TMA warp-spec");
        let kernel = match &artifact.step_graph().nodes()[0] {
            StepNode::Kernel(k) => k,
            _ => panic!("expected prefill kernel"),
        };
        let t_emit = Instant::now();
        let mut ctx = nvfp4_context(m, n, k);
        ctx.policy.use_tma_warp_spec = true;
        ctx.policy.persistent_sm_count = persistent_sms;
        let emitter = PtxEmitter::new(PtxArch::Sm120, format!("nvfp4_tma_ws_{label}"), ctx.direct_launch_abi());
        lower_scheduled_kernel(&emitter, kernel, &ctx).expect("lower TMA warp-spec kernel");
        let ptx = emitter.finish_module();
        let ptx_emit_ns = t_emit.elapsed().as_secs_f64() * 1e9;
        let (loaded, _timing) = runner
            .load_ptx(&ptx, ptx_emit_ns, None, CarveoutPolicy::Default, true)
            .unwrap_or_else(|e| panic!("ptxas/load failed for {label}: {e}\nPTX:\n{}", ptx.ptx));
        let plan = LaunchPlan::from_scheduled_kernel(kernel, &bound, &HashMap::new(), None)
            .expect("derive TMA warp-spec launch plan");
        (loaded, plan)
    };

    // 1. Asymmetric parity checks (OOB TMA zero-fill + masked epilogue + ring wrap).
    for (p_idx, &(label, m, n, k, tile_m, tile_n, tile_k, stages)) in [
        ("asym_m16_n9_k256", 16usize, 9usize, 256usize, 128u32, 128u32, 128u32, 4u8),
        ("asym_m144_n137_k512", 144usize, 137usize, 512usize, 128u32, 128u32, 128u32, 4u8),
    ]
    .iter()
    .enumerate()
    {
        let a_gguf = make_gguf_nvfp4(m, k, 5 + p_idx);
        let b_gguf = make_gguf_nvfp4(n, k, 17 + p_idx);
        let (a_mma16, _) = repack_gguf_nvfp4(&mma16_fmt, &[m as u64, k as u64], &a_gguf).expect("repack A");
        let (b_mma16, _) = repack_gguf_nvfp4(&mma16_fmt, &[n as u64, k as u64], &b_gguf).expect("repack B");
        let d_a = runner.upload_slice(&a_mma16).expect("upload A");
        let d_b = runner.upload_slice(&b_mma16).expect("upload B");
        let d_c = runner.upload_slice(&vec![0.0f32; m * n]).expect("upload C");
        let (tma_ac, tma_as) = encode_mma16_tma_descs(&d_a, m, k, tile_m, tile_k);
        let (tma_bc, tma_bs) = encode_mma16_tma_descs(&d_b, n, k, tile_n, tile_k);
        let (loaded, plan) = build_and_load(
            label,
            m,
            n,
            k,
            tile_m,
            tile_n,
            tile_k,
            stages,
            384,
            None,
            700 + p_idx as u64,
        );
        let args = BindArgs::new()
            .with_tma_desc(0, tma_ac)
            .with_tma_desc(1, tma_as)
            .with_tma_desc(2, tma_bc)
            .with_tma_desc(3, tma_bs)
            .with_buffer(2, &d_c);
        runner.launch_async(&loaded, &plan, &args).expect("launch parity");
        runner.synchronize().expect("sync parity");
        let out_c = runner.download_vec::<f32>(&d_c, m * n).expect("download C");

        let k_blocks = k / 64;
        let mut a_f32 = vec![0.0f32; m * k];
        let mut b_f32 = vec![0.0f32; n * k];
        for r in 0..m {
            for kb in 0..k_blocks {
                let off = (r * k_blocks + kb) * 36;
                gguf_fmt
                    .decode_block_reference(
                        &a_gguf[off..off + 36],
                        &mut a_f32[r * k + kb * 64..r * k + (kb + 1) * 64],
                    )
                    .expect("decode A");
            }
        }
        for r in 0..n {
            for kb in 0..k_blocks {
                let off = (r * k_blocks + kb) * 36;
                gguf_fmt
                    .decode_block_reference(
                        &b_gguf[off..off + 36],
                        &mut b_f32[r * k + kb * 64..r * k + (kb + 1) * 64],
                    )
                    .expect("decode B");
            }
        }
        let mut max_err = 0.0f32;
        for r in 0..m {
            for c in 0..n {
                let mut ref_sum = 0.0f64;
                for kk in 0..k {
                    ref_sum += f64::from(a_f32[r * k + kk]) * f64::from(b_f32[c * k + kk]);
                }
                let got = out_c[r * n + c];
                let expected = ref_sum as f32;
                let abs_err = (got - expected).abs();
                let tol = 1e-3 + 1e-3 * expected.abs();
                assert!(
                    abs_err <= tol,
                    "{label}: mismatch at (m={r}, n={c}): got={got}, ref={expected}, abs_err={abs_err}"
                );
                max_err = max_err.max(abs_err);
            }
        }
        eprintln!(
            "[live_cuda_nvfp4_prefill_tma_warp_spec_floor] PARITY {label} PASS ({} elems, max_abs_err={max_err:.3e}, regs={:?}, smem={:?}B(s)+{}B(d), spills={}B/{}B)",
            m * n,
            loaded.stats.registers_per_thread,
            loaded.stats.static_smem_bytes,
            loaded.signature.dynamic_smem_bytes,
            loaded.stats.spill_store_bytes,
            loaded.stats.spill_load_bytes,
        );
    }

    // 2. Live RTX 5090 4096x4096x{4096, 8192} TMA Warp-Spec Floor Benchmark.
    struct BenchCfg {
        label: &'static str,
        m: usize,
        n: usize,
        k: usize,
        tile_m: u32,
        tile_n: u32,
        tile_k: u32,
        stages: u8,
        block_x: u32,
        persistent_sms: Option<u32>,
    }
    let configs = [
        BenchCfg {
            label: "m4096_128x128x128_4s_3wg_pers",
            m: 4096,
            n: 4096,
            k: 4096,
            tile_m: 128,
            tile_n: 128,
            tile_k: 128,
            stages: 4,
            block_x: 384,
            persistent_sms: Some(170),
        },
        BenchCfg {
            label: "m4096_k8192_128x128x128_4s_3wg_pers",
            m: 4096,
            n: 4096,
            k: 8192,
            tile_m: 128,
            tile_n: 128,
            tile_k: 128,
            stages: 4,
            block_x: 384,
            persistent_sms: Some(170),
        },
        BenchCfg {
            label: "m4096_128x128x256_2s_3wg_pers",
            m: 4096,
            n: 4096,
            k: 4096,
            tile_m: 128,
            tile_n: 128,
            tile_k: 256,
            stages: 2,
            block_x: 384,
            persistent_sms: Some(170),
        },
        BenchCfg {
            label: "m4096_k8192_128x128x256_2s_3wg_pers",
            m: 4096,
            n: 4096,
            k: 8192,
            tile_m: 128,
            tile_n: 128,
            tile_k: 256,
            stages: 2,
            block_x: 384,
            persistent_sms: Some(170),
        },
        BenchCfg {
            label: "m5440_k8192_128x128x256_2s_3wg_pers_wavealigned",
            m: 5440,
            n: 4096,
            k: 8192,
            tile_m: 128,
            tile_n: 128,
            tile_k: 256,
            stages: 2,
            block_x: 384,
            persistent_sms: Some(170),
        },
    ];

    let a_gguf_4096 = make_gguf_nvfp4(4096, 4096, 3);
    let b_gguf_4096 = make_gguf_nvfp4(4096, 4096, 11);
    let a_gguf_8192 = make_gguf_nvfp4(5440, 8192, 7);
    let b_gguf_8192 = make_gguf_nvfp4(4096, 8192, 19);
    let (a_mma16_4096, _) =
        repack_gguf_nvfp4(&mma16_fmt, &[4096, 4096], &a_gguf_4096).expect("repack A 4096");
    let (b_mma16_4096, _) =
        repack_gguf_nvfp4(&mma16_fmt, &[4096, 4096], &b_gguf_4096).expect("repack B 4096");
    let (a_mma16_8192, _) =
        repack_gguf_nvfp4(&mma16_fmt, &[5440, 8192], &a_gguf_8192).expect("repack A 8192");
    let (b_mma16_8192, _) =
        repack_gguf_nvfp4(&mma16_fmt, &[4096, 8192], &b_gguf_8192).expect("repack B 8192");
    let d_a_4096 = runner.upload_slice(&a_mma16_4096).expect("upload A 4096");
    let d_b_4096 = runner.upload_slice(&b_mma16_4096).expect("upload B 4096");
    let d_a_8192 = runner.upload_slice(&a_mma16_8192).expect("upload A 8192");
    let d_b_8192 = runner.upload_slice(&b_mma16_8192).expect("upload B 8192");
    let d_c = runner
        .upload_slice(&vec![0.0f32; 5440 * 4096])
        .expect("upload C");

    for (idx, cfg) in configs.iter().enumerate() {
        let (loaded, plan) = build_and_load(
            cfg.label,
            cfg.m,
            cfg.n,
            cfg.k,
            cfg.tile_m,
            cfg.tile_n,
            cfg.tile_k,
            cfg.stages,
            cfg.block_x,
            cfg.persistent_sms,
            720 + idx as u64,
        );
        assert_eq!(loaded.stats.spill_store_bytes, 0, "{}: 0B spill stores", cfg.label);
        assert_eq!(loaded.stats.spill_load_bytes, 0, "{}: 0B spill loads", cfg.label);

        let (d_a_buf, d_b_buf, a_gguf_ref, b_gguf_ref) = if cfg.k == 8192 {
            (&d_a_8192, &d_b_8192, &a_gguf_8192, &b_gguf_8192)
        } else {
            (&d_a_4096, &d_b_4096, &a_gguf_4096, &b_gguf_4096)
        };
        let (tma_ac, tma_as) = encode_mma16_tma_descs(d_a_buf, cfg.m, cfg.k, cfg.tile_m, cfg.tile_k);
        let (tma_bc, tma_bs) = encode_mma16_tma_descs(d_b_buf, cfg.n, cfg.k, cfg.tile_n, cfg.tile_k);
        let args = BindArgs::new()
            .with_tma_desc(0, tma_ac)
            .with_tma_desc(1, tma_as)
            .with_tma_desc(2, tma_bc)
            .with_tma_desc(3, tma_bs)
            .with_buffer(2, &d_c);

        let launches = vec![(&loaded, &plan, &args)];
        let captured = runner
            .capture_step_graph(&launches)
            .expect("capture TMA warp-spec CUDA Graph");
        let gpu_ns = runner
            .replay_graph_timed(&captured, 10, 40)
            .expect("replay TMA warp-spec CUDA Graph");

        let out_c = runner
            .download_vec::<f32>(&d_c, cfg.m * cfg.n)
            .expect("download C");
        let k_blocks = cfg.k / 64;
        let mut worst_err = 0.0f32;
        for &m in &[0usize, 15, 63, 64, cfg.m / 2, cfg.m - 1] {
            let mut a_row = vec![0.0f32; cfg.k];
            for kb in 0..k_blocks {
                let off = (m * k_blocks + kb) * 36;
                gguf_fmt
                    .decode_block_reference(
                        &a_gguf_ref[off..off + 36],
                        &mut a_row[kb * 64..(kb + 1) * 64],
                    )
                    .expect("decode A");
            }
            for &n in &[0usize, 7, 8, 31, 32, 63, 64, 2048, cfg.n - 1] {
                let mut b_row = vec![0.0f32; cfg.k];
                for kb in 0..k_blocks {
                    let off = (n * k_blocks + kb) * 36;
                    gguf_fmt
                        .decode_block_reference(
                            &b_gguf_ref[off..off + 36],
                            &mut b_row[kb * 64..(kb + 1) * 64],
                        )
                        .expect("decode B");
                }
                let mut ref_sum = 0.0f64;
                for k in 0..cfg.k {
                    ref_sum += f64::from(a_row[k]) * f64::from(b_row[k]);
                }
                let got = out_c[m * cfg.n + n];
                let expected = ref_sum as f32;
                let abs_err = (got - expected).abs();
                let tol = 1e-3 + 1e-3 * expected.abs();
                assert!(
                    abs_err <= tol,
                    "{}: spot-check mismatch at (m={m}, n={n}): got={got}, ref={expected}, abs_err={abs_err}",
                    cfg.label
                );
                worst_err = worst_err.max(abs_err);
            }
        }

        let flops = 2.0 * (cfg.m as f64) * (cfg.n as f64) * (cfg.k as f64);
        let tflops = flops / (gpu_ns * 1e-9) / 1e12;
        let pct_peak = 100.0 * tflops / 1676.0;
        eprintln!(
            "[live_cuda_nvfp4_prefill_tma_warp_spec_floor] BENCH {} device={} M={} N={} K={} tile={}x{}x{} stages={} block={} gpu={:.3} ms achieved={:.2} TFLOP/s ({:.1}% of 1676 TF) regs={:?} smem={:?}B(s)+{}B(d) spills={}B/{}B spot_max_err={worst_err:.3e}",
            cfg.label,
            dev.name,
            cfg.m,
            cfg.n,
            cfg.k,
            cfg.tile_m,
            cfg.tile_n,
            cfg.tile_k,
            cfg.stages,
            cfg.block_x,
            gpu_ns / 1e6,
            tflops,
            pct_peak,
            loaded.stats.registers_per_thread,
            loaded.stats.static_smem_bytes,
            loaded.signature.dynamic_smem_bytes,
            loaded.stats.spill_store_bytes,
            loaded.stats.spill_load_bytes,
        );
    }
}

/// Live-silicon CUDA regression test for the exact Qwen4-35B-A3B `rtx3090`
/// `CUDA_ERROR_ILLEGAL_ADDRESS (700)` reproducer in `ngram.seismic::ngram_rows`
/// (`M = 1`, `map: Some(...)`, `boundary: Some(...)`).
///
/// 1. Compiles the real production `computations/ngram.seismic::ngram_rows` kernel
///    through the compiler using a validated `DeviceSpec` (`PtxTarget::from_device_spec`,
///    `ScheduleProgramOptions::for_device`, zero `for_tests()` and zero hand-built `MatrixAtomSpec`).
/// 2. Executes direct synchronized launches across all 4 `M = 1` control-flow cases
///    (`stored = 0`, `valid -> 0 -> valid`, `boundary`, `no-cut`) with explicitly
///    `0xDEAD_BEEF`-poisoned output buffers and checks bit-for-bit exact output parity
///    against an independent pure-Rust oracle.
/// 3. Captures the multi-kernel `StepGraph` into a CUDA Graph (`capture_step_graph`)
///    and verifies **single first-replay** (`replay_graph_timed(0, 1)`) with
///    `0xDEAD_BEEF`-poisoned output buffers and mutated in-place device inputs
///    switching between mapped (`no-cut`), `boundary`, `stored = 0`, and
///    `valid -> 0 -> valid` cases.
/// 4. Rebinds to fresh device allocations with verified distinct device pointers,
///    retires/drops the old `CapturedStepGraph` and old device buffers before replay,
///    and verifies single first-replay (`0, 1`) oracle parity on the rebound buffers.
#[cfg(feature = "live-cuda")]
#[test]
fn qwen4_ngram_rows_m1_mapped_and_boundary_direct_and_captured_replay() {
    use std::collections::HashSet;

    use seismic_codegen::lower::{lower_scheduled_kernel_with_scratch, LaunchScratchBinding};
    use seismic_codegen::ptx::PtxTarget;
    use seismic_lang::precision::PrecisionContract;
    use seismic_lang::program::ast::StagedParamAst;
    use seismic_lang::program::{check_module, monomorphize_entry, parse_module, StagedBindings};
    use seismic_loop_ir::compute::lift::lift_monomorphized_entry;
    use seismic_loop_ir::compute::verify::verify_computation;
    use seismic_operand::recipe::{StorageCapabilities, SubgroupContract, SubgroupOps};
    use seismic_operand::{
        DeviceCapabilities, DeviceSpec, DialectVersionFloor, EmpiricalRateInterval,
        EmpiricalServiceRate, HardExecutionLimits, HardwareServiceKind, HostNode,
        MemoryBackingKind, MemoryLevelSpec, OnChipHierarchySpec, PhysicalIdentity, RateUnits,
        TimingBoundary,
    };
    use seismic_schedule::ScheduleProgramOptions;

    #[allow(clippy::too_many_arguments)]
    fn ngram_rows_rust_oracle(
        m: usize,
        c: usize,
        p: usize,
        t: usize,
        tokens: &[Option<u32>],
        multipliers: &[u64],
        sizes: &[u64],
        offsets: &[u64],
        map: Option<&[u32]>,
        boundary: Option<u32>,
        segments: &[(u32, u32)],
        stop: &[u32],
        previous_bank: &[u32],
        previous_tape: &[u32],
        following_bank: &[u32],
        window_in: &[u32],
        fill: u32,
    ) -> (Vec<i32>, Vec<u32>) {
        let heads = c * p;
        let width = c + t;
        let mut rows = vec![-1i32; m * heads];
        let mut window = window_in.to_vec();

        for slot in 0..segments.len() {
            let (lo, hi) = (segments[slot].0 as usize, segments[slot].1 as usize);
            let src = previous_bank[slot] as usize;
            let taped = previous_tape[slot] as usize;
            let dst = following_bank[slot] as usize;
            let stop_slot = stop[slot] as usize;
            let publish_row = lo + stop_slot;

            for row in lo..hi {
                let local = row - lo;
                let hashed: u64 = match tokens[row] {
                    Some(tok) => match map {
                        Some(m_tbl) => u64::from(m_tbl[tok as usize]),
                        None => u64::from(tok),
                    },
                    None => u64::from(fill),
                };
                let mut mixed = hashed.wrapping_mul(multipliers[0]);
                let mut cut = false;
                for d_idx in 0..c {
                    let distance = d_idx + 1;
                    let stored: u32 = if local >= distance {
                        match tokens[row - distance] {
                            Some(tok) => tok + 1,
                            None => 0,
                        }
                    } else {
                        window_in[src * width + taped + c + local - distance]
                    };
                    if stored == 0 {
                        cut = true;
                    }
                    if let Some(b) = boundary {
                        if stored == b + 1 {
                            cut = true;
                        }
                    }
                    let pred_val: u64 = if !cut {
                        let prev = stored - 1;
                        match map {
                            Some(m_tbl) => u64::from(m_tbl[prev as usize]),
                            None => u64::from(prev),
                        }
                    } else {
                        u64::from(fill)
                    };
                    mixed ^= pred_val.wrapping_mul(multipliers[distance]);
                    for p_idx in 0..p {
                        let head = d_idx * p + p_idx;
                        let idx = offsets[head] + (mixed % sizes[head]);
                        rows[row * heads + head] =
                            if tokens[row].is_some() { idx as i32 } else { -1 };
                    }
                }
            }

            if lo < hi {
                for tap in 0..width {
                    if tap < c || publish_row + tap - c < hi {
                        window[dst * width + tap] = if stop_slot + tap < c {
                            window_in[src * width + taped + stop_slot + tap]
                        } else {
                            match tokens[publish_row + tap - c] {
                                Some(tok) => tok + 1,
                                None => 0,
                            }
                        };
                    }
                }
            }
        }

        (rows, window)
    }

    fn eval_sym_i64(
        expr: &SymExpr,
        extents: &HashMap<(TensorId, usize), i64>,
        param_vals: &HashMap<ValId, i64>,
    ) -> i64 {
        match expr {
            SymExpr::Const(c) => *c,
            SymExpr::Param(vid) => *param_vals.get(vid).unwrap_or(&1),
            SymExpr::Extent { tensor, axis } => *extents.get(&(*tensor, *axis)).unwrap_or(&1),
            SymExpr::Add(a, b) => {
                eval_sym_i64(a, extents, param_vals) + eval_sym_i64(b, extents, param_vals)
            }
            SymExpr::Sub(a, b) => {
                eval_sym_i64(a, extents, param_vals) - eval_sym_i64(b, extents, param_vals)
            }
            SymExpr::Mul(a, b) => {
                eval_sym_i64(a, extents, param_vals) * eval_sym_i64(b, extents, param_vals)
            }
            SymExpr::FloorDiv(a, b) => {
                let bv = eval_sym_i64(b, extents, param_vals).max(1);
                eval_sym_i64(a, extents, param_vals) / bv
            }
            SymExpr::CeilDiv(a, b) => {
                let bv = eval_sym_i64(b, extents, param_vals).max(1);
                (eval_sym_i64(a, extents, param_vals) + bv - 1) / bv
            }
            SymExpr::Max(a, b) => {
                eval_sym_i64(a, extents, param_vals).max(eval_sym_i64(b, extents, param_vals))
            }
            SymExpr::Min(a, b) => {
                eval_sym_i64(a, extents, param_vals).min(eval_sym_i64(b, extents, param_vals))
            }
            _ => 1,
        }
    }

    fn to_le_bytes_i32(xs: &[i32]) -> Vec<u8> {
        xs.iter().flat_map(|x| x.to_le_bytes()).collect()
    }
    fn to_le_bytes_u32(xs: &[u32]) -> Vec<u8> {
        xs.iter().flat_map(|x| x.to_le_bytes()).collect()
    }
    fn exact_interval(value: f64, units: RateUnits) -> EmpiricalRateInterval {
        EmpiricalRateInterval::try_known(value, value, value, units, 16)
            .expect("EmpiricalRateInterval must be valid")
    }

    let runner = CudaDirectRunner::open(0).expect("open CUDA device 0");
    let dev = runner.device_info();
    let sm_arch = (dev.sm_major * 10 + dev.sm_minor) as u16;
    let ptx_minor = if sm_arch >= 120 { 7 } else { 0 };

    // Build a single validated `DeviceSpec` for the live CUDA device and derive
    // `PtxTarget` and `ScheduleProgramOptions::for_device` directly from it
    // (zero `for_tests()`, zero hand-built `MatrixAtomSpec`).
    let device_spec = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([sm_arch as u8; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: Vec::new(),
            packed_dots: Vec::new(),
            storage: StorageCapabilities::default(),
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
            max_static_smem_bytes_per_cta: 48 * 1024,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [2_147_483_647, 65_535, 65_535],
            min_buffer_alignment_bytes: 256,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::CudaPtx {
            sm_arch,
            ptx_major: 8,
            ptx_minor,
        },
        OnChipHierarchySpec {
            memory_levels: vec![
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Workgroup,
                    level_name: "workgroup".to_string(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: Some(100 * 1024),
                    effective_knee_bytes: Some(96 * 1024),
                    shared_pool_id: None,
                    sustained_bw: exact_interval(8400.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact_interval(18.0, RateUnits::NsPerEvent),
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::L2,
                    level_name: "l2".to_string(),
                    backing: MemoryBackingKind::CacheBacked,
                    capacity_bytes: Some(dev.max_persisting_l2_bytes.max(6 * 1024 * 1024) as u64),
                    effective_knee_bytes: Some(
                        dev.max_persisting_l2_bytes.max(6 * 1024 * 1024) as u64
                    ),
                    shared_pool_id: None,
                    sustained_bw: exact_interval(2800.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact_interval(144.0, RateUnits::NsPerEvent),
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Dram,
                    level_name: "dram".to_string(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: None,
                    effective_knee_bytes: None,
                    shared_pool_id: None,
                    sustained_bw: exact_interval(936.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact_interval(320.0, RateUnits::NsPerEvent),
                },
            ],
            shared_pools: Vec::new(),
            service_rates: vec![EmpiricalServiceRate {
                service: HardwareServiceKind::VectorCompute,
                operation: "fp32_fma".to_string(),
                timing_boundary: TimingBoundary::Device,
                rate: exact_interval(35_600.0, RateUnits::OpsPerNs),
                intercept_ns: None,
            }],
            barrier_overhead_ns: exact_interval(18.0, RateUnits::NsPerEvent),
            launch_overhead_ns: exact_interval(2_500.0, RateUnits::NsPerEvent),
            mode_edge_timings: Vec::new(),
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..82).collect(),
        },
    )
    .expect("live CUDA DeviceSpec must be valid");
    let ptx_target =
        PtxTarget::from_device_spec(&device_spec).expect("derive PtxTarget from DeviceSpec");

    // 1. Compile real production `computations/ngram.seismic::ngram_rows` with `map=true`,
    //    `boundary=true` for decode `M = 1`.
    let src = include_str!("../../../../engine/kernels/computations/ngram.seismic");
    let ast = parse_module(&src).expect("parse ngram.seismic");
    let checked = check_module(&src, &ast).expect("check ngram.seismic");

    let mut bindings = StagedBindings::default();
    bindings.optional_ports.insert("map".to_string(), true);
    bindings.optional_ports.insert("boundary".to_string(), true);
    let mono = monomorphize_entry(
        &checked,
        "ngram_rows",
        bindings,
        PrecisionContract::default_fidelity_margin(),
    )
    .expect("monomorphize ngram_rows");

    let param_names: HashMap<seismic_lang::ids::ParameterId, String> = mono
        .entry
        .schema
        .parameters
        .iter()
        .map(|p| (p.id, p.name.clone()))
        .collect();
    let dim_names: Vec<String> = checked
        .entry("ngram_rows")
        .expect("ngram_rows entry")
        .decl()
        .staged_params
        .iter()
        .filter_map(|sp| match sp {
            StagedParamAst::Dim { name, .. } => Some(name.clone()),
            _ => None,
        })
        .collect();

    let lifted = lift_monomorphized_entry(&mono).expect("lift ngram_rows");
    verify_computation(&lifted.program).expect("verify ngram_rows");

    let caps = TargetCapabilities::from_backend(
        BackendTarget::Cuda {
            sm_arch,
            has_nvfp4_mma: sm_arch >= 120,
            has_dp4a: true,
            has_bf16: sm_arch >= 80,
        },
        1,
    );
    let opts = ScheduleProgramOptions::for_device(&device_spec)
        .with_precision(lifted.program.precision.clone());
    let (artifact, lowered_ir, _, _) =
        seismic_runtime::execution::compile::inspect_program(&lifted.program, &device_spec, &opts)
            .expect("schedule ngram_rows for CUDA");
    let program = &lowered_ir.program;

    // Build production LoweringContext ABI layout matching `qwen4_cuda700_audit.rs`.
    let mut ctx = LoweringContext::default().with_program(program);
    ctx.policy = ctx.policy.clone().resolve_for_precision(
        lifted.program.precision.clone(),
        caps.backend,
        device_spec.limits().supports_in_dispatch_host_poll,
    );
    let mut next_buf_ord = 0usize;
    let mut next_word = 0usize;
    for decl in &program.tensors {
        if decl.role != TensorRole::Scratch {
            ctx.abi.tensor_ordinals.insert(decl.id, next_buf_ord);
            next_buf_ord += 1;
        }
        for axis in 0..decl.view.extents.len() {
            ctx.abi.extent_params.insert((decl.id, axis), next_word);
            next_word += 1;
        }
        if decl.view.slab.is_some() {
            ctx.abi.slab_rows_words.insert(decl.id, next_word);
            next_word += 1;
        }
    }
    for decl in &program.tensors {
        if decl.role == TensorRole::Scratch {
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
    let direct_abi = ctx.abi.direct_launch_abi();

    // Concrete M=1 decode geometry & shared tables.
    let m = 1usize;
    let b = 1usize;
    let n = 2usize;
    let c = 3usize;
    let p = 2usize;
    let t = 2usize;
    let v = 32usize;
    let heads = c * p;
    let width = c + t;
    let fill: u32 = 777;
    let boundary_tok: u32 = 5; // stored == 6 triggers boundary cut
    const POISON_U32: u32 = 0xDEAD_BEEF;
    const POISON_I32: i32 = POISON_U32 as i32;
    let multipliers: Vec<u64> = vec![
        0x9e37_79b9_7f4a_7c15,
        0xbf58_476d_1ce4_e5b9,
        0x94d0_49bb_1331_11eb,
        0x2545_f491_4f6c_dd1d,
    ];
    let sizes: Vec<u64> = vec![997, 1009, 1013, 1019, 1021, 1031];
    let offsets: Vec<u64> = vec![10, 2000, 4000, 6000, 8000, 10000];
    let map: Vec<u32> = (0..v as u32).map(|i| 100 + i * 37).collect();
    let segments: Vec<(u32, u32)> = vec![(0, 1)];
    let segments_u64: Vec<u64> = segments
        .iter()
        .map(|&(lo, hi)| (u64::from(hi) << 32) | u64::from(lo))
        .collect();
    let stop: Vec<u32> = vec![1];
    let previous_bank: Vec<u32> = vec![0];
    let previous_tape: Vec<u32> = vec![0];
    let following_bank: Vec<u32> = vec![1];

    // Map symbolic scalar parameters and concrete tensor extents.
    let named_ints: HashMap<&str, i64> = HashMap::from([
        ("M", m as i64),
        ("B", b as i64),
        ("N", n as i64),
        ("C", c as i64),
        ("P", p as i64),
        ("T", t as i64),
        ("V", v as i64),
        ("boundary", i64::from(boundary_tok)),
        ("fill", i64::from(fill)),
        ("slab_banks", n as i64),
    ]);
    let mut val_id_to_i64: HashMap<ValId, i64> = HashMap::new();
    let mut known_param_vids: HashSet<ValId> = HashSet::new();
    for (pid, vid) in &lifted.param_scalars {
        known_param_vids.insert(*vid);
        if let Some(name) = param_names.get(pid) {
            if let Some(&iv) = named_ints.get(name.as_str()) {
                val_id_to_i64.insert(*vid, iv);
            }
        }
    }
    let mut dim_cursor = 0usize;
    for param in &program.params {
        if let RegionParam::Scalar(vid, _) = *param {
            if !known_param_vids.contains(&vid) {
                if let Some(dname) = dim_names.get(dim_cursor) {
                    if let Some(&iv) = named_ints.get(dname.as_str()) {
                        val_id_to_i64.insert(vid, iv);
                    }
                }
                dim_cursor += 1;
            }
        }
    }

    let mut tid_to_name: HashMap<TensorId, String> = HashMap::new();
    let mut name_to_ord: HashMap<String, usize> = HashMap::new();
    for (pid, tid) in &lifted.param_tensors {
        if let Some(name) = param_names.get(pid) {
            tid_to_name.insert(*tid, name.clone());
            if let Some(&ord) = ctx.abi.tensor_ordinals.get(tid) {
                name_to_ord.insert(name.clone(), ord);
            }
        }
    }

    let tensor_shapes: HashMap<&str, Vec<usize>> = HashMap::from([
        ("tokens", vec![m]),
        ("multipliers", vec![c + 1]),
        ("sizes", vec![heads]),
        ("offsets", vec![heads]),
        ("map", vec![v]),
        ("segments", vec![b]),
        ("stop", vec![b]),
        ("previous_bank", vec![b]),
        ("previous_tape", vec![b]),
        ("following_bank", vec![b]),
        ("window", vec![n, width]),
        ("rows", vec![m, heads]),
    ]);
    let mut concrete_extents: HashMap<(TensorId, usize), i64> = HashMap::new();
    for (&tid, name) in &tid_to_name {
        if let Some(shape) = tensor_shapes.get(name.as_str()) {
            let decl = program
                .tensors
                .iter()
                .find(|d| d.id == tid)
                .expect("param tensor decl");
            for (ax, &dim) in shape.iter().enumerate() {
                concrete_extents.insert((tid, ax), dim as i64);
                if let Some(SymExpr::Param(vid)) = decl.view.extents.get(ax) {
                    val_id_to_i64.entry(*vid).or_insert(dim as i64);
                }
            }
        }
    }
    for decl in &program.tensors {
        for (ax, ext) in decl.view.extents.iter().enumerate() {
            let val = concrete_extents
                .get(&(decl.id, ax))
                .copied()
                .unwrap_or_else(|| eval_sym_i64(ext, &concrete_extents, &val_id_to_i64))
                .max(0);
            concrete_extents.entry((decl.id, ax)).or_insert(val);
        }
    }

    // Lower and load every kernel in the compiled StepGraph onto live CUDA silicon.
    let scheduled_kernels: Vec<_> = artifact
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|s| match s {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();
    assert!(
        !scheduled_kernels.is_empty(),
        "ngram_rows must emit at least one scheduled kernel"
    );

    let mut loaded_kernels: Vec<(LoadedKernel, LaunchPlan, bool)> =
        Vec::with_capacity(scheduled_kernels.len());
    for (idx, kernel) in scheduled_kernels.iter().enumerate() {
        let scratch_layout = artifact.dag_scratch_plan().map(|sp| {
            LaunchScratchBinding::from_dag_plan(
                idx,
                Some(direct_abi.buffer_count),
                sp,
                None,
                None,
            )
        });
        let needs_dag_scratch = scratch_layout.is_some();
        let mut abi = direct_abi;
        if needs_dag_scratch {
            abi.buffer_count += 1;
        }
        let sym = format!("qwen4_ngram_rows_m1_k{idx}");
        let t_emit = Instant::now();
        let emitter = PtxEmitter::new(ptx_target, &sym, abi);
        lower_scheduled_kernel_with_scratch(&emitter, kernel, &ctx, scratch_layout)
            .unwrap_or_else(|e| panic!("lower {sym}: {e}"));
        let ptx_mod = emitter.finish_module();
        let ptx_emit_ns = t_emit.elapsed().as_secs_f64() * 1e9;
        let carveout = CarveoutPolicy::from_smem_bytes(kernel.budget().smem_bytes);
        let (loaded, _timing) = runner
            .load_ptx(&ptx_mod, ptx_emit_ns, None, carveout, false)
            .unwrap_or_else(|e| panic!("ptxas/load failed for {sym}: {e}\nPTX:\n{}", ptx_mod.ptx));

        let grid = match kernel.grid() {
            DispatchGrid::Direct([gx, gy, gz]) => [
                eval_sym_i64(gx, &concrete_extents, &val_id_to_i64).max(1) as u32,
                eval_sym_i64(gy, &concrete_extents, &val_id_to_i64).max(1) as u32,
                eval_sym_i64(gz, &concrete_extents, &val_id_to_i64).max(1) as u32,
            ],
            other => panic!("unexpected non-direct dispatch grid in ngram_rows: {other:?}"),
        };
        let mut plan = LaunchPlan::direct(grid, kernel.block(), kernel.budget().smem_bytes, None)
            .expect("build LaunchPlan");
        plan.dynamic_smem_bytes = loaded.signature.dynamic_smem_bytes;
        loaded_kernels.push((loaded, plan, needs_dag_scratch));
    }

    // Upload static tables and initial mutable device buffers.
    let d_multipliers = runner.upload_slice(&multipliers).expect("upload multipliers");
    let d_sizes = runner.upload_slice(&sizes).expect("upload sizes");
    let d_offsets = runner.upload_slice(&offsets).expect("upload offsets");
    let d_map = runner.upload_slice(&map).expect("upload map");
    let d_segments = runner.upload_slice(&segments_u64).expect("upload segments");
    let d_stop = runner.upload_slice(&stop).expect("upload stop");
    let d_previous_bank = runner
        .upload_slice(&previous_bank)
        .expect("upload previous_bank");
    let d_previous_tape = runner
        .upload_slice(&previous_tape)
        .expect("upload previous_tape");
    let d_following_bank = runner
        .upload_slice(&following_bank)
        .expect("upload following_bank");
    let d_dag_scratch = runner
        .alloc_device_bytes(64 * 1024)
        .expect("alloc dag scratch");

    // Allocate backing buffers for any non-parameter tensors (e.g., compiler scratch tensors).
    let mut extra_bufs: Vec<(usize, support::DeviceBuffer)> = Vec::new();
    for decl in &program.tensors {
        let ord = *ctx.abi.tensor_ordinals.get(&decl.id).expect("tensor ordinal");
        if !name_to_ord.values().any(|&o| o == ord) {
            let elems: usize = (0..decl.view.extents.len())
                .map(|ax| concrete_extents.get(&(decl.id, ax)).copied().unwrap_or(1).max(1) as usize)
                .product();
            let buf = runner
                .alloc_device_bytes((elems * 8).max(256))
                .expect("alloc extra tensor buffer");
            extra_bufs.push((ord, buf));
        }
    }

    let build_bind_args_for = |needs_dag_scratch: bool,
                               tok_buf: &support::DeviceBuffer,
                               win_table_buf: &support::DeviceBuffer,
                               rows_buf: &support::DeviceBuffer|
     -> BindArgs {
        let mut args = BindArgs::new();
        let bind_named = |a: BindArgs, name: &str, buf: &support::DeviceBuffer| -> BindArgs {
            if let Some(&ord) = name_to_ord.get(name) {
                a.with_buffer(ord, buf)
            } else {
                a
            }
        };
        args = bind_named(args, "tokens", tok_buf);
        args = bind_named(args, "multipliers", &d_multipliers);
        args = bind_named(args, "sizes", &d_sizes);
        args = bind_named(args, "offsets", &d_offsets);
        args = bind_named(args, "map", &d_map);
        args = bind_named(args, "segments", &d_segments);
        args = bind_named(args, "stop", &d_stop);
        args = bind_named(args, "previous_bank", &d_previous_bank);
        args = bind_named(args, "previous_tape", &d_previous_tape);
        args = bind_named(args, "following_bank", &d_following_bank);
        args = bind_named(args, "window", win_table_buf);
        args = bind_named(args, "rows", rows_buf);
        for (ord, buf) in &extra_bufs {
            args = args.with_buffer(*ord, buf);
        }
        if needs_dag_scratch {
            args = args.with_buffer(direct_abi.buffer_count, &d_dag_scratch);
        }
        for (&(tid, ax), &w) in &ctx.abi.extent_params {
            let val = concrete_extents.get(&(tid, ax)).copied().unwrap_or(1).max(0) as u32;
            args = args.with_u32(w, val);
        }
        for (&tid, &w) in &ctx.abi.slab_rows_words {
            let slab_rows =
                concrete_extents.get(&(tid, 0)).copied().unwrap_or(n as i64).max(1) as u32;
            args = args.with_u32(w, slab_rows);
        }
        for (&vid, &w) in &ctx.abi.param_words {
            let val = val_id_to_i64.get(&vid).copied().unwrap_or(0) as u32;
            args = args.with_u32(w, val);
        }
        args
    };

    struct Case {
        name: &'static str,
        tokens: Vec<Option<u32>>,
        /// Bank 0 (src) holds the case input; bank 1 (dst) is explicitly poisoned with
        /// `POISON_U32` (`0xDEAD_BEEF`) before every run so untouched tape slots remain
        /// poisoned and written slots must be overwritten on the FIRST replay.
        window_in: Vec<u32>,
    }

    let cases = [
        // Exact Qwen4-35B-A3B rtx3090 CUDA Error 700 reproducer: warm-up decode token 0
        // with zero-initialized src window (`stored == 0` -> must NOT underflow `0u32 - 1u32`
        // into `map[0xFFFF_FFFF]`).
        Case {
            name: "case1_stored_zero_warmup_decode",
            tokens: vec![Some(12)],
            window_in: vec![
                0, 0, 0, 0, 0, // bank 0 (src)
                POISON_U32, POISON_U32, POISON_U32, POISON_U32, POISON_U32, // bank 1 (dst poisoned)
            ],
        },
        // `valid -> 0 -> valid` via window: proves `cut = true` carries across `d_idx`.
        Case {
            name: "case2_valid_zero_valid_window",
            tokens: vec![Some(14)],
            window_in: vec![
                21, 0, 11, 0, 0, // bank 0 (src): [dist=3 -> tok 20, dist=2 -> 0, dist=1 -> tok 10]
                POISON_U32, POISON_U32, POISON_U32, POISON_U32, POISON_U32, // bank 1 (dst poisoned)
            ],
        },
        // Boundary hit via window (`stored == boundary + 1 == 6`) + carry to dist=3.
        Case {
            name: "case3_boundary_hit_and_carry_window",
            tokens: vec![Some(17)],
            window_in: vec![
                25, 6, 11, 0, 0, // bank 0 (src): [dist=3 -> tok 24, dist=2 -> boundary 5, dist=1 -> tok 10]
                POISON_U32, POISON_U32, POISON_U32, POISON_U32, POISON_U32, // bank 1 (dst poisoned)
            ],
        },
        // Mapped no-cut case: all valid non-boundary predecessors; proves `mixed` carries
        // and `map[prev]` is indexed across every `d_idx`.
        Case {
            name: "case4_no_cut_mapped_window",
            tokens: vec![Some(13)],
            window_in: vec![
                16, 8, 4, 0, 0, // bank 0 (src): [dist=3 -> tok 15, dist=2 -> tok 7, dist=1 -> tok 3]
                POISON_U32, POISON_U32, POISON_U32, POISON_U32, POISON_U32, // bank 1 (dst poisoned)
            ],
        },
    ];

    let stage_case_into = |case: &Case,
                           tok_buf: &support::DeviceBuffer,
                           win_data_buf: &support::DeviceBuffer,
                           rows_buf: &support::DeviceBuffer| {
        let tokens_i32: Vec<i32> = case
            .tokens
            .iter()
            .map(|opt| opt.map_or(-1i32, |tok| tok as i32))
            .collect();
        let rows_poison = vec![POISON_I32; m * heads];
        tok_buf
            .copy_from_host(&to_le_bytes_i32(&tokens_i32))
            .expect("stage tokens");
        win_data_buf
            .copy_from_host(&to_le_bytes_u32(&case.window_in))
            .expect("stage poisoned window_in");
        rows_buf
            .copy_from_host(&to_le_bytes_i32(&rows_poison))
            .expect("stage 0xDEAD_BEEF rows poison");
    };

    let expected_for = |case: &Case| -> (Vec<i32>, Vec<u32>) {
        ngram_rows_rust_oracle(
            m,
            c,
            p,
            t,
            &case.tokens,
            &multipliers,
            &sizes,
            &offsets,
            Some(&map),
            Some(boundary_tok),
            &segments,
            &stop,
            &previous_bank,
            &previous_tape,
            &following_bank,
            &case.window_in,
            fill,
        )
    };

    // Initial allocation set A.
    let d_tokens = runner.upload_slice(&[0i32; 1]).expect("upload tokens");
    // `window` is `@ Slab(slab_banks)`: bind a 1-entry device pointer table pointing to `d_window_data`.
    let d_window_data = runner
        .upload_slice(&vec![0u32; n * width])
        .expect("upload window backing slab");
    let d_window_table = runner
        .upload_slice(&[d_window_data.device_ptr()])
        .expect("upload window slab pointer table");
    let d_rows = runner
        .upload_slice(&vec![POISON_I32; m * heads])
        .expect("upload rows");

    let kernel_args: Vec<BindArgs> = loaded_kernels
        .iter()
        .map(|(_, _, needs_dag_scratch)| {
            build_bind_args_for(*needs_dag_scratch, &d_tokens, &d_window_table, &d_rows)
        })
        .collect();

    // 2. Direct synchronized execution across all 4 M=1 cases with poisoned outputs.
    for case in &cases {
        stage_case_into(case, &d_tokens, &d_window_data, &d_rows);
        for ((loaded, plan, _), args) in loaded_kernels.iter().zip(kernel_args.iter()) {
            runner
                .launch_async(loaded, plan, args)
                .unwrap_or_else(|e| panic!("[direct {}] launch_async failed: {e}", case.name));
        }
        runner.synchronize().unwrap_or_else(|e| {
            panic!("[direct {}] synchronize failed (CUDA 700?): {e}", case.name)
        });

        let actual_rows = runner
            .download_vec::<i32>(&d_rows, m * heads)
            .expect("download rows");
        let actual_window = runner
            .download_vec::<u32>(&d_window_data, n * width)
            .expect("download window");
        let (expected_rows, expected_window) = expected_for(case);
        assert_eq!(
            actual_rows, expected_rows,
            "[direct {}] rows mismatch against independent Rust oracle",
            case.name
        );
        assert_eq!(
            actual_window, expected_window,
            "[direct {}] window mismatch against independent Rust oracle",
            case.name
        );
    }

    // 3. Capture into a CUDA Graph and verify SINGLE FIRST-REPLAY (`warmup=0, iters=1`)
    //    with explicitly poisoned output buffers and mutated in-place inputs.
    let launches: Vec<(&LoadedKernel, &LaunchPlan, &BindArgs)> = loaded_kernels
        .iter()
        .zip(kernel_args.iter())
        .map(|((loaded, plan, _), args)| (loaded, plan, args))
        .collect();
    let captured = runner
        .capture_step_graph(&launches)
        .expect("capture ngram_rows CUDA Graph");

    let replay_order = [&cases[3], &cases[2], &cases[0], &cases[1]];
    let mut mapped_rows_replay: Option<Vec<i32>> = None;
    let mut boundary_rows_replay: Option<Vec<i32>> = None;

    for case in replay_order {
        stage_case_into(case, &d_tokens, &d_window_data, &d_rows);
        // Strictly (warmup=0, iters=1) so we verify the FIRST replay directly on poisoned outputs.
        let gpu_ns = runner
            .replay_graph_timed(&captured, 0, 1)
            .unwrap_or_else(|e| panic!("[graph replay {}] replay_graph_timed failed: {e}", case.name));

        let actual_rows = runner
            .download_vec::<i32>(&d_rows, m * heads)
            .expect("download replayed rows");
        let actual_window = runner
            .download_vec::<u32>(&d_window_data, n * width)
            .expect("download replayed window");
        let (expected_rows, expected_window) = expected_for(case);
        assert_eq!(
            actual_rows, expected_rows,
            "[graph replay {}] first-replay rows mismatch against independent Rust oracle",
            case.name
        );
        assert_eq!(
            actual_window, expected_window,
            "[graph replay {}] first-replay window mismatch against independent Rust oracle",
            case.name
        );
        if case.name == "case4_no_cut_mapped_window" {
            mapped_rows_replay = Some(actual_rows);
        } else if case.name == "case3_boundary_hit_and_carry_window" {
            boundary_rows_replay = Some(actual_rows);
        }
        eprintln!(
            "[qwen4_ngram_rows_m1_mapped_and_boundary_direct_and_captured_replay] device={} phase=fixed_ptr case={} kernels={} first_replay_ns={:.1}",
            dev.name,
            case.name,
            loaded_kernels.len(),
            gpu_ns,
        );
    }

    assert_ne!(
        mapped_rows_replay.as_ref().expect("mapped replay"),
        boundary_rows_replay.as_ref().expect("boundary replay"),
        "CUDA Graph first-replay must reflect changed inputs between mapped and boundary cases"
    );

    // 4. Changed allocation / pointer rebind + explicit retirement/cleanup of old buffers.
    //    Allocate fresh device buffers while the old buffers are still live so CUDA guarantees
    //    distinct device addresses, capture a rebound graph, explicitly drop/free the old graph
    //    and old device allocations, and verify single first-replay (`0, 1`) oracle parity.
    let d_tokens_rebound = runner
        .upload_slice(&[0i32; 1])
        .expect("upload rebound tokens");
    let d_window_data_rebound = runner
        .upload_slice(&vec![0u32; n * width])
        .expect("upload rebound window backing slab");
    let d_window_table_rebound = runner
        .upload_slice(&[d_window_data_rebound.device_ptr()])
        .expect("upload rebound window slab pointer table");
    let d_rows_rebound = runner
        .upload_slice(&vec![POISON_I32; m * heads])
        .expect("upload rebound rows");

    assert_ne!(
        d_tokens_rebound.device_ptr(),
        d_tokens.device_ptr(),
        "rebound tokens must have a distinct device pointer"
    );
    assert_ne!(
        d_window_data_rebound.device_ptr(),
        d_window_data.device_ptr(),
        "rebound window backing slab must have a distinct device pointer"
    );
    assert_ne!(
        d_window_table_rebound.device_ptr(),
        d_window_table.device_ptr(),
        "rebound window pointer table must have a distinct device pointer"
    );
    assert_ne!(
        d_rows_rebound.device_ptr(),
        d_rows.device_ptr(),
        "rebound rows must have a distinct device pointer"
    );

    let kernel_args_rebound: Vec<BindArgs> = loaded_kernels
        .iter()
        .map(|(_, _, needs_dag_scratch)| {
            build_bind_args_for(
                *needs_dag_scratch,
                &d_tokens_rebound,
                &d_window_table_rebound,
                &d_rows_rebound,
            )
        })
        .collect();
    let launches_rebound: Vec<(&LoadedKernel, &LaunchPlan, &BindArgs)> = loaded_kernels
        .iter()
        .zip(kernel_args_rebound.iter())
        .map(|((loaded, plan, _), args)| (loaded, plan, args))
        .collect();
    let captured_rebound = runner
        .capture_step_graph(&launches_rebound)
        .expect("capture rebound ngram_rows CUDA Graph");

    // Retire old captured graph, old BindArgs retentions, and old device allocations BEFORE
    // replaying the rebound graph so any stale pointer reference faults immediately.
    drop(captured);
    drop(launches);
    drop(kernel_args);
    drop(d_tokens);
    drop(d_window_table);
    drop(d_window_data);
    drop(d_rows);

    for case in [&cases[2], &cases[0], &cases[3]] {
        stage_case_into(case, &d_tokens_rebound, &d_window_data_rebound, &d_rows_rebound);
        let gpu_ns = runner
            .replay_graph_timed(&captured_rebound, 0, 1)
            .unwrap_or_else(|e| {
                panic!("[rebound graph replay {}] replay_graph_timed failed: {e}", case.name)
            });

        let actual_rows = runner
            .download_vec::<i32>(&d_rows_rebound, m * heads)
            .expect("download rebound replayed rows");
        let actual_window = runner
            .download_vec::<u32>(&d_window_data_rebound, n * width)
            .expect("download rebound replayed window");
        let (expected_rows, expected_window) = expected_for(case);
        assert_eq!(
            actual_rows, expected_rows,
            "[rebound graph replay {}] first-replay rows mismatch against independent Rust oracle",
            case.name
        );
        assert_eq!(
            actual_window, expected_window,
            "[rebound graph replay {}] first-replay window mismatch against independent Rust oracle",
            case.name
        );
        eprintln!(
            "[qwen4_ngram_rows_m1_mapped_and_boundary_direct_and_captured_replay] device={} phase=rebound_ptr case={} kernels={} first_replay_ns={:.1}",
            dev.name,
            case.name,
            loaded_kernels.len(),
            gpu_ns,
        );
    }
}

#[path = "../../codegen/tests/contraction/operands.rs"]
mod operands;
