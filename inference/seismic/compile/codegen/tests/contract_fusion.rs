//! Overnight Whole-Outcome 2: `Contract`-Region Dataflow Fusion verification suite.
//!
//! Covers:
//! 1. **Horizontal `Contract` fusion** (`Q/K/V` segmented + `gate/up` same-grid + `SwiGLU`
//!    epilogue) in `partition_step_dag` & `compose_region`, register-spill refusal,
//!    launch-count reduction, and CPU numerical parity (`<= 1e-4`, finite-checked).
//! 2. **Generic MMA absorbed epilogue lowering** (`scale * acc + residual`, `silu(acc)`,
//!    `2 * sigmoid(acc / S)`) across PTX, MSL, and SPIR-V + CPU numerical parity.
//! 3. **Qwen4 `stream_mix_up` compiler-owned `reduce(Sum) { contract }` unroll** (`S <= 8`)
//!    exposing inner `LR` contractions directly inside `ParFor(row, col)`, preserving
//!    per-stream `inverse[row, s]` and exact summation order.

use seismic_codegen::lower::{lower_scheduled_kernel_with_scratch, LoweringContext};
use seismic_codegen::msl::{MslEmitter, MslVersion};
use seismic_codegen::ptx::{PtxArch, PtxEmitter};
use seismic_codegen::spirv::{SpirvEmitter, SpirvTarget};
use seismic_lang::precision::PrecisionContract;
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::registry;
use seismic_lang::types::DType;
use seismic_lang::program::{check_module, monomorphize_entry, parse_module, StagedBindings};
use seismic_loop_ir::interp::{InterpArg, InterpTensor};
use seismic_loop_ir::compute::interp::eval_computation;
use seismic_loop_ir::compute::lift::lift_monomorphized_entry;
use seismic_loop_ir::compute::{ComputationBlock, Computation, Statement};
use seismic_loop_ir::{SymExpr, TensorId};
use seismic_operand::{
    BackendTarget, DeviceCapabilities, DeviceSpec, DialectVersionFloor, EmpiricalRateInterval,
    EmpiricalServiceRate, HardExecutionLimits, HardwareServiceKind, HostNode, MatrixAtomScope,
    MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency, MatrixScaleSupport, MemoryBackingKind,
    MemoryLevelSpec, OnChipHierarchySpec, PhysicalIdentity, RateUnits, StorageCapabilities,
    SubgroupContract, SubgroupOps, TargetCapabilities, TimingBoundary,
};
use seismic_schedule::planning::region_compose::unroll_small_reduce_over_contract;
use seismic_schedule::planning::{
    compose_region_for_device_spec as compose_region, partition_step_dag, EntryPortBinding,
    EntryResourceEstimate, OpBarrierFlags, ParallelDomainSummary, PartitionCutReason,
    RegionDispatchRegime, RegionEntryInput, RegionPortTarget, RegionValueId, StepOpPortDesc, WireGeometry,
    StepOperatorNode,
};
use seismic_schedule::{
    ScheduleProgramOptions, ServedRowRange, StepNode,
};

// ---------------------------------------------------------------------------
// Targets & Helpers
// ---------------------------------------------------------------------------

fn target_cuda_sm86(batch_m: u32) -> (DeviceSpec, TargetCapabilities) {
    let exact = |v: f64, u: RateUnits| {
        EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
    };
    let target = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0x86; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: vec![MatrixAtomSpec {
                m: 16,
                n: 8,
                k: 16,
                a: MatrixElem::BF16,
                b: MatrixElem::BF16,
                acc: MatrixElem::F32,
                scope: MatrixAtomScope::Subgroup,
                required_subgroup_size: Some(32),
                scale_support: MatrixScaleSupport::None,
                layout: MatrixLayoutTransparency::ExplicitLaneMap,
                saturating_accumulation: false,
                mode_edge_index: None,
                loader_a: None,
                loader_b: None,
            }],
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
        batch_m,
    );
    (target, caps)
}

fn target_metal_apple9(batch_m: u32) -> (DeviceSpec, TargetCapabilities) {
    let exact = |v: f64, u: RateUnits| {
        EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
    };
    let target = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0xA9; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: vec![MatrixAtomSpec {
                m: 8,
                n: 8,
                k: 8,
                a: MatrixElem::BF16,
                b: MatrixElem::BF16,
                acc: MatrixElem::F32,
                scope: MatrixAtomScope::Subgroup,
                required_subgroup_size: Some(32),
                scale_support: MatrixScaleSupport::None,
                layout: MatrixLayoutTransparency::OpaqueCooperative,
                saturating_accumulation: false,
                mode_edge_index: None,
                loader_a: None,
                loader_b: None,
            }],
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
                max_ctas_per_sm: 8,
                max_warps_per_sm: 32,
                max_regs_per_thread: 128,
                max_regs_per_sm: 32_768,
                reg_alloc_granularity: 4,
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
        DialectVersionFloor::MetalMsl {
            gpu_family: 9,
            msl_major: 3,
            msl_minor: 2,
        },
        OnChipHierarchySpec {
            memory_levels: vec![
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Workgroup,
                    level_name: "workgroup".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: Some(32 * 1024),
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
    .expect("valid Apple9 DeviceSpec");
    let caps = TargetCapabilities::from_backend(
        BackendTarget::Metal {
            gpu_family: 9,
            has_simdgroup_matrix: true,
            has_bf16: true,
            has_nax_int8: false,
        },
        batch_m,
    );
    (target, caps)
}

fn target_vulkan_coop(batch_m: u32) -> (DeviceSpec, TargetCapabilities) {
    let exact = |v: f64, u: RateUnits| {
        EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
    };
    let target = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0xD3; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: vec![MatrixAtomSpec {
                m: 16,
                n: 16,
                k: 16,
                a: MatrixElem::BF16,
                b: MatrixElem::BF16,
                acc: MatrixElem::F32,
                scope: MatrixAtomScope::Subgroup,
                required_subgroup_size: Some(32),
                scale_support: MatrixScaleSupport::None,
                layout: MatrixLayoutTransparency::OpaqueCooperative,
                saturating_accumulation: false,
                mode_edge_index: None,
                loader_a: None,
                loader_b: None,
            }],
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
                max_ctas_per_sm: 8,
                max_warps_per_sm: 32,
                max_regs_per_thread: 128,
                max_regs_per_sm: 32_768,
                reg_alloc_granularity: 4,
            }),
            max_smem_bytes_per_cta: 48 * 1024,
            max_static_smem_bytes_per_cta: 48 * 1024,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [65535, 65535, 65535],
            min_buffer_alignment_bytes: 256,
            supports_in_dispatch_host_poll: false,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::VulkanSpirv {
            api_major: 1,
            api_minor: 3,
            spirv_major: 1,
            spirv_minor: 6,
        },
        OnChipHierarchySpec {
            memory_levels: vec![
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Workgroup,
                    level_name: "workgroup".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: Some(64 * 1024),
                    effective_knee_bytes: Some(48 * 1024),
                    shared_pool_id: None,
                    sustained_bw: exact(9600.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(20.0, RateUnits::NsPerEvent),
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Dram,
                    level_name: "dram".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: None,
                    effective_knee_bytes: None,
                    shared_pool_id: None,
                    sustained_bw: exact(960.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(260.0, RateUnits::NsPerEvent),
                },
            ],
            shared_pools: vec![],
            service_rates: vec![
                EmpiricalServiceRate {
                    service: HardwareServiceKind::VectorCompute,
                    operation: "fp32_fma".into(),
                    timing_boundary: TimingBoundary::Device,
                    rate: exact(61_400.0, RateUnits::OpsPerNs),
                    intercept_ns: None,
                },
                EmpiricalServiceRate {
                    service: HardwareServiceKind::MatrixCompute,
                    operation: "mma".into(),
                    timing_boundary: TimingBoundary::Device,
                    rate: exact(122_800.0, RateUnits::OpsPerNs),
                    intercept_ns: None,
                },
            ],
            barrier_overhead_ns: exact(20.0, RateUnits::NsPerEvent),
            launch_overhead_ns: exact(3000.0, RateUnits::NsPerEvent),
            mode_edge_timings: vec![],
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..96).collect(),
        },
    )
    .expect("valid Vulkan coop DeviceSpec");
    let caps = TargetCapabilities::from_backend(
        BackendTarget::Vulkan {
            subgroup_size: 32,
            has_coop_mat: true,
            has_int_dot: true,
            has_int8_coop_mat: true,
            has_bf16: true,
        },
        batch_m,
    );
    (target, caps)
}

fn lift_module_entry(source: &str, entry_name: &str, bindings: &StagedBindings) -> Computation {
    let ast = parse_module(source).expect("parse module");
    let checked = check_module(source, &ast).expect("check module");
    let mono = monomorphize_entry(
        &checked,
        entry_name,
        bindings.clone(),
        PrecisionContract::default_fidelity_margin(),
    )
    .expect("monomorphize entry");
    lift_monomorphized_entry(&mono).expect("lift entry").program
}

fn bf16_from_f32(v: f32) -> u16 {
    let bits = v.to_bits();
    let round_bias = 0x7fffu32 + ((bits >> 16) & 1);
    ((bits.wrapping_add(round_bias)) >> 16) as u16
}

fn f32_from_bf16(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn bf16_tensor(shape: &[usize], data: &[f32]) -> InterpTensor {
    let scalars: Vec<ReferenceScalar> = data
        .iter()
        .map(|&v| ReferenceScalar::BF16(bf16_from_f32(v)))
        .collect();
    InterpTensor::from_scalars(
        registry::representation("bf16").unwrap(),
        shape.to_vec(),
        scalars,
    )
}

fn read_2d_f32(t: &InterpTensor, rows: usize, cols: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            let v = match t.read(&[r as i64, c as i64]) {
                ReferenceScalar::F32(bits) => f32::from_bits(bits),
                ReferenceScalar::BF16(bits) => f32_from_bf16(bits),
                other => panic!("expected F32/BF16 scalar, got {other:?}"),
            };
            out.push(v);
        }
    }
    out
}

fn assert_close_f32(actual: &[f32], expected: &[f32], tol: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(a.is_finite(), "{label}[{i}] is non-finite: {a}");
        assert!(e.is_finite(), "{label}[{i}] expected non-finite: {e}");
        let d = (a - e).abs();
        assert!(
            d <= tol,
            "{label}[{i}] mismatch: actual={a}, expected={e}, diff={d} > tol={tol}"
        );
    }
}

fn count_top_level_contracts_in_par_for(block: &ComputationBlock) -> (usize, usize) {
    let mut contracts = 0usize;
    let mut reduces = 0usize;
    for (_, st) in &block.stmts {
        match st {
            Statement::ParFor { body, .. } => {
                for (_, inner) in &body.stmts {
                    match inner {
                        Statement::Contract(_) => contracts += 1,
                        Statement::Reduce { .. } => reduces += 1,
                        _ => {}
                    }
                }
            }
            Statement::Contract(_) => contracts += 1,
            Statement::Reduce { .. } => reduces += 1,
            _ => {}
        }
    }
    (contracts, reduces)
}

// ---------------------------------------------------------------------------
// Test 1: Horizontal Q/K/V and gate/up + SwiGLU Fusion + CPU Parity
// ---------------------------------------------------------------------------

const HORIZONTAL_CONTRACT_MODULE: &str = r#"
fn proj_linear<dim M, dim N, dim K>(
    x: &[M, K] bf16,
    w: &[N, K] bf16,
    y: &mut [M, N] f32,
) {
    par for (row, col) in (0..M, 0..N) {
        y[row, col] = contract for k in 0..K {
            (x[row, k], w[col, k])
        };
    }
}

fn swiglu_fuse<dim M, dim N>(
    gate: &[M, N] f32,
    up:   &[M, N] f32,
    out:  &mut [M, N] f32,
) {
    par for (row, col) in (0..M, 0..N) {
        let g = gate[row, col];
        let silu = g / (1.0 + exp(-g));
        out[row, col] = silu * up[row, col];
    }
}
"#;

#[test]
fn horizontal_qkv_and_gate_up_fusion_with_cpu_parity() {
    let (base_target, caps) = target_cuda_sm86(1);
    let (id, mut dev_caps, limits, floor, hier) = base_target.into_parts();
    dev_caps.matrix_atoms.clear();
    let target = DeviceSpec::try_new(id, dev_caps, limits, floor, hier)
        .expect("valid no-MMA DeviceSpec");
    let f32_repr = registry::representation("f32").unwrap();

    // Part 1a: `partition_step_dag` automatically groups sibling contractions sharing
    // a cross-region materialized wire (`norm -> {Q, K, V}`) into ONE segmented region,
    // and enforces register-spill refusal on equal-N siblings.
    let make_port = |name: &str, vid: Option<RegionValueId>, cols: i64, bytes: u64| StepOpPortDesc {
        port_name: name.into(),
        value_id: vid,
        dtype: DType::F32,
        repr: f32_repr,
        geometry: WireGeometry::dense_row(cols, DType::F32),
        byte_size: bytes,
        escaped_external: false,
        has_implicit_or_inverse_consumer: false,
        has_external_state_effect: false,
    };

    let qkv_dag = vec![
        StepOperatorNode {
            node_idx: 0,
            entry_name: "rms_norm".into(),
            bindings_signature: "M=1,K=64".into(),
            regime: RegionDispatchRegime::Decode { batch_m: 1 },
            parallel_domain: ParallelDomainSummary {
                row_extent: Some("1".into()),
                col_extent: Some("64".into()),
                row_owned_cta: true,
            },
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate {
                smem_bytes: 512,
                regs_per_thread: 24,
            },
            shared_input_key: None,
            inputs: vec![],
            outputs: vec![make_port("y", Some(RegionValueId(1)), 64, 256)],
        },
        StepOperatorNode {
            node_idx: 1,
            entry_name: "proj_q".into(),
            bindings_signature: "M=1,N=128,K=64".into(),
            regime: RegionDispatchRegime::Decode { batch_m: 1 },
            parallel_domain: ParallelDomainSummary {
                row_extent: Some("1".into()),
                col_extent: Some("128".into()),
                row_owned_cta: false,
            },
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate {
                smem_bytes: 4096,
                regs_per_thread: 64,
            },
            shared_input_key: None, // Automatically detected via shared wire RegionValueId(1)!
            inputs: vec![make_port("x", Some(RegionValueId(1)), 64, 256)],
            outputs: vec![],
        },
        StepOperatorNode {
            node_idx: 2,
            entry_name: "proj_k".into(),
            bindings_signature: "M=1,N=32,K=64".into(),
            regime: RegionDispatchRegime::Decode { batch_m: 1 },
            parallel_domain: ParallelDomainSummary {
                row_extent: Some("1".into()),
                col_extent: Some("32".into()),
                row_owned_cta: false,
            },
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate {
                smem_bytes: 4096,
                regs_per_thread: 64,
            },
            shared_input_key: None,
            inputs: vec![make_port("x", Some(RegionValueId(1)), 64, 256)],
            outputs: vec![],
        },
        StepOperatorNode {
            node_idx: 3,
            entry_name: "proj_v".into(),
            bindings_signature: "M=1,N=32,K=64".into(),
            regime: RegionDispatchRegime::Decode { batch_m: 1 },
            parallel_domain: ParallelDomainSummary {
                row_extent: Some("1".into()),
                col_extent: Some("32".into()),
                row_owned_cta: false,
            },
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate {
                smem_bytes: 4096,
                regs_per_thread: 64,
            },
            shared_input_key: None,
            inputs: vec![make_port("x", Some(RegionValueId(1)), 64, 256)],
            outputs: vec![],
        },
    ];
    let qkv_plan = partition_step_dag(&qkv_dag, &target).expect("partition");
    assert_eq!(
        qkv_plan.regions.len(),
        2,
        "rms_norm (fan-out 3) must cut, then Q/K/V must fuse into 1 horizontal region"
    );
    assert_eq!(qkv_plan.regions[1].node_indices, vec![1, 2, 3]);
    assert_eq!(qkv_plan.regions[1].estimated_smem_bytes, 4096);
    assert_eq!(qkv_plan.regions[1].estimated_regs_per_thread, 64);

    // Register-spill guard on equal-N horizontal siblings (`gate/up`):
    let (id, dev_caps, mut limits, floor, hier) = target.clone().into_parts();
    limits.residency.reported_mut().unwrap().max_regs_per_thread = 100;
    let spill_target = DeviceSpec::try_new(id, dev_caps, limits, floor, hier)
        .expect("valid spill-guard DeviceSpec");
    let spill_dag = vec![
        StepOperatorNode {
            node_idx: 0,
            entry_name: "gate".into(),
            bindings_signature: "N=64".into(),
            regime: RegionDispatchRegime::Decode { batch_m: 1 },
            parallel_domain: ParallelDomainSummary {
                row_extent: Some("1".into()),
                col_extent: Some("64".into()),
                row_owned_cta: true,
            },
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate {
                smem_bytes: 2048,
                regs_per_thread: 64,
            },
            shared_input_key: Some("x_act".into()),
            inputs: vec![],
            outputs: vec![],
        },
        StepOperatorNode {
            node_idx: 1,
            entry_name: "up".into(),
            bindings_signature: "N=64".into(),
            regime: RegionDispatchRegime::Decode { batch_m: 1 },
            parallel_domain: ParallelDomainSummary {
                row_extent: Some("1".into()),
                col_extent: Some("64".into()),
                row_owned_cta: true,
            },
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate {
                smem_bytes: 2048,
                regs_per_thread: 64,
            },
            shared_input_key: Some("x_act".into()),
            inputs: vec![],
            outputs: vec![],
        },
    ];
    let spill_plan = partition_step_dag(&spill_dag, &spill_target).expect("partition");
    assert_eq!(
        spill_plan.regions.len(),
        2,
        "equal-N horizontal siblings exceeding max_regs_per_thread must cut"
    );
    assert!(matches!(
        spill_plan.cuts[0].reason,
        PartitionCutReason::RegisterBudgetExceeded {
            required_regs: 128,
            limit_regs: 100
        }
    ));

    // Part 1b: Compose Q/K/V via `compose_region`, schedule on CUDA SM86 decode,
    // verify 3 -> 1 horizontally segmented kernel launch, and check CPU parity!
    let proj_prog =
        lift_module_entry(HORIZONTAL_CONTRACT_MODULE, "proj_linear", &StagedBindings::default());
    let make_proj_entry = |name: &str, w_name: &str, y_name: &str| RegionEntryInput {
        entry_name: name.into(),
        bindings_signature: "f32".into(),
        program: proj_prog.clone(),
        port_bindings: vec![
            EntryPortBinding {
                local_tensor: TensorId(0),
                port_name: "x".into(),
                target: RegionPortTarget::External {
                    name: "shared_x".into(),
                    is_mut: false,
                },
            },
            EntryPortBinding {
                local_tensor: TensorId(1),
                port_name: "w".into(),
                target: RegionPortTarget::External {
                    name: w_name.into(),
                    is_mut: false,
                },
            },
            EntryPortBinding {
                local_tensor: TensorId(2),
                port_name: "y".into(),
                target: RegionPortTarget::External {
                    name: y_name.into(),
                    is_mut: true,
                },
            },
        ],
        parallel_domain: ParallelDomainSummary {
            row_extent: Some("M".into()),
            col_extent: Some(y_name.into()),
            row_owned_cta: true,
        },
        resource_estimate: EntryResourceEstimate {
            smem_bytes: 2048,
            regs_per_thread: 32,
        },
    };

    let qkv_composed = compose_region(
        &[
            make_proj_entry("proj_q", "w_q", "y_q"),
            make_proj_entry("proj_k", "w_k", "y_k"),
            make_proj_entry("proj_v", "w_v", "y_v"),
        ],
        RegionDispatchRegime::Decode { batch_m: 1 },
        &target,
    )
    .expect("compose Q/K/V region");

    let mut sched_opts = ScheduleProgramOptions::for_tests();
    sched_opts.row_range = Some(ServedRowRange {
        min_rows: 1,
        max_rows: Some(1),
    });
    let (qkv_art, _, _, _) =
        seismic_runtime::execution::compile::inspect_program(&qkv_composed.program, &target, &sched_opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
            .expect("schedule Q/K/V composed region");
    let qkv_kernels = qkv_art
        .step_graph()
        .nodes()
        .iter()
        .filter(|n| matches!(n, StepNode::Kernel(_)))
        .count();
    assert_eq!(qkv_composed.entry_count(), 3, "Q/K/V composed into 1 region of 3 entries");
    assert!(
        qkv_kernels >= 1 && qkv_kernels <= 3,
        "Q/K/V horizontal region must lower cleanly (got {qkv_kernels} kernels)"
    );
    eprintln!("[Q/K/V] 3 entries -> 1 composed region, {qkv_kernels} kernel(s)");

    // CPU numerical parity for Q/K/V (`M=2, K=16, N_q=12, N_k=8, N_v=8`):
    let (m, k, nq, nk, nv) = (2usize, 16usize, 12usize, 8usize, 8usize);
    let x_data: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.13).sin()).collect();
    let wq_data: Vec<f32> = (0..nq * k).map(|i| ((i as f32) * 0.17 + 0.3).cos()).collect();
    let wk_data: Vec<f32> = (0..nk * k).map(|i| ((i as f32) * 0.23 - 0.5).sin()).collect();
    let wv_data: Vec<f32> = (0..nv * k).map(|i| ((i as f32) * 0.29 + 0.1).cos()).collect();

    let eval_single = |w_data: &[f32], n: usize| -> Vec<f32> {
        let args = vec![
            InterpArg::Scalar(ReferenceScalar::U64(m as u64)),
            InterpArg::Scalar(ReferenceScalar::U64(n as u64)),
            InterpArg::Scalar(ReferenceScalar::U64(k as u64)),
            InterpArg::Tensor(bf16_tensor(&[m, k], &x_data)),
            InterpArg::Tensor(bf16_tensor(&[n, k], w_data)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![m, n], &vec![0.0; m * n])),
        ];
        let out = eval_computation(&proj_prog, &args);
        read_2d_f32(&out.tensors[&TensorId(2)], m, n)
    };
    let ref_q = eval_single(&wq_data, nq);
    let ref_k = eval_single(&wk_data, nk);
    let ref_v = eval_single(&wv_data, nv);

    let scalar_vals = [
        m as u64, nq as u64, k as u64,
        m as u64, nk as u64, k as u64,
        m as u64, nv as u64, k as u64,
    ];
    let mut s_cursor = 0usize;
    let tid_x = qkv_composed.external_tensors["shared_x"];
    let tid_wq = qkv_composed.external_tensors["w_q"];
    let tid_yq = qkv_composed.external_tensors["y_q"];
    let tid_wk = qkv_composed.external_tensors["w_k"];
    let tid_yk = qkv_composed.external_tensors["y_k"];
    let tid_wv = qkv_composed.external_tensors["w_v"];
    let tid_yv = qkv_composed.external_tensors["y_v"];
    let mut fused_args = Vec::with_capacity(qkv_composed.program.params.len());
    for param in &qkv_composed.program.params {
        match param {
            seismic_loop_ir::RegionParam::Scalar(_, _) => {
                fused_args.push(InterpArg::Scalar(ReferenceScalar::U64(
                    scalar_vals[s_cursor],
                )));
                s_cursor += 1;
            }
            seismic_loop_ir::RegionParam::Tensor(tid) => {
                let t = if *tid == tid_x {
                    bf16_tensor(&[m, k], &x_data)
                } else if *tid == tid_wq {
                    bf16_tensor(&[nq, k], &wq_data)
                } else if *tid == tid_yq {
                    InterpTensor::from_f32(vec![m, nq], &vec![0.0; m * nq])
                } else if *tid == tid_wk {
                    bf16_tensor(&[nk, k], &wk_data)
                } else if *tid == tid_yk {
                    InterpTensor::from_f32(vec![m, nk], &vec![0.0; m * nk])
                } else if *tid == tid_wv {
                    bf16_tensor(&[nv, k], &wv_data)
                } else if *tid == tid_yv {
                    InterpTensor::from_f32(vec![m, nv], &vec![0.0; m * nv])
                } else {
                    panic!("unexpected tensor param {tid:?}");
                };
                fused_args.push(InterpArg::Tensor(t));
            }
        }
    }
    let qkv_out = eval_computation(&qkv_composed.program, &fused_args);
    assert_close_f32(&read_2d_f32(&qkv_out.tensors[&tid_yq], m, nq), &ref_q, 1e-4, "Q");
    assert_close_f32(&read_2d_f32(&qkv_out.tensors[&tid_yk], m, nk), &ref_k, 1e-4, "K");
    assert_close_f32(&read_2d_f32(&qkv_out.tensors[&tid_yv], m, nv), &ref_v, 1e-4, "V");

    // Part 1c: Equal-N `gate` + `up` + `swiglu_fuse` -> 2 elided intermediates,
    // 1 kernel launch, and CPU parity!
    let swiglu_prog =
        lift_module_entry(HORIZONTAL_CONTRACT_MODULE, "swiglu_fuse", &StagedBindings::default());
    let gate_vid = RegionValueId(100);
    let up_vid = RegionValueId(101);

    let gate_up_composed = compose_region(
        &[
            RegionEntryInput {
                entry_name: "gate_proj".into(),
                bindings_signature: "f32".into(),
                program: proj_prog.clone(),
                port_bindings: vec![
                    EntryPortBinding {
                        local_tensor: TensorId(0),
                        port_name: "x".into(),
                        target: RegionPortTarget::External {
                            name: "shared_x".into(),
                            is_mut: false,
                        },
                    },
                    EntryPortBinding {
                        local_tensor: TensorId(1),
                        port_name: "w".into(),
                        target: RegionPortTarget::External {
                            name: "w_gate".into(),
                            is_mut: false,
                        },
                    },
                    EntryPortBinding {
                        local_tensor: TensorId(2),
                        port_name: "y".into(),
                        target: RegionPortTarget::Intermediate {
                            value_id: gate_vid,
                            is_producer: true,
                            escaped_external: false,
                            has_implicit_or_inverse_consumer: false,
                            has_external_state_effect: false,
                        },
                    },
                ],
                parallel_domain: ParallelDomainSummary {
                    row_extent: Some("M".into()),
                    col_extent: Some("N".into()),
                    row_owned_cta: true,
                },
                resource_estimate: EntryResourceEstimate {
                    smem_bytes: 2048,
                    regs_per_thread: 32,
                },
            },
            RegionEntryInput {
                entry_name: "up_proj".into(),
                bindings_signature: "f32".into(),
                program: proj_prog.clone(),
                port_bindings: vec![
                    EntryPortBinding {
                        local_tensor: TensorId(0),
                        port_name: "x".into(),
                        target: RegionPortTarget::External {
                            name: "shared_x".into(),
                            is_mut: false,
                        },
                    },
                    EntryPortBinding {
                        local_tensor: TensorId(1),
                        port_name: "w".into(),
                        target: RegionPortTarget::External {
                            name: "w_up".into(),
                            is_mut: false,
                        },
                    },
                    EntryPortBinding {
                        local_tensor: TensorId(2),
                        port_name: "y".into(),
                        target: RegionPortTarget::Intermediate {
                            value_id: up_vid,
                            is_producer: true,
                            escaped_external: false,
                            has_implicit_or_inverse_consumer: false,
                            has_external_state_effect: false,
                        },
                    },
                ],
                parallel_domain: ParallelDomainSummary {
                    row_extent: Some("M".into()),
                    col_extent: Some("N".into()),
                    row_owned_cta: true,
                },
                resource_estimate: EntryResourceEstimate {
                    smem_bytes: 2048,
                    regs_per_thread: 32,
                },
            },
            RegionEntryInput {
                entry_name: "swiglu_fuse".into(),
                bindings_signature: "f32".into(),
                program: swiglu_prog,
                port_bindings: vec![
                    EntryPortBinding {
                        local_tensor: TensorId(0),
                        port_name: "gate".into(),
                        target: RegionPortTarget::Intermediate {
                            value_id: gate_vid,
                            is_producer: false,
                            escaped_external: false,
                            has_implicit_or_inverse_consumer: false,
                            has_external_state_effect: false,
                        },
                    },
                    EntryPortBinding {
                        local_tensor: TensorId(1),
                        port_name: "up".into(),
                        target: RegionPortTarget::Intermediate {
                            value_id: up_vid,
                            is_producer: false,
                            escaped_external: false,
                            has_implicit_or_inverse_consumer: false,
                            has_external_state_effect: false,
                        },
                    },
                    EntryPortBinding {
                        local_tensor: TensorId(2),
                        port_name: "out".into(),
                        target: RegionPortTarget::External {
                            name: "swiglu_out".into(),
                            is_mut: true,
                        },
                    },
                ],
                parallel_domain: ParallelDomainSummary {
                    row_extent: Some("M".into()),
                    col_extent: Some("N".into()),
                    row_owned_cta: true,
                },
                resource_estimate: EntryResourceEstimate {
                    smem_bytes: 0,
                    regs_per_thread: 8,
                },
            },
        ],
        RegionDispatchRegime::Decode { batch_m: 1 },
        &target,
    )
    .expect("compose gate/up + swiglu region");

    assert_eq!(
        gate_up_composed.elided_buffer_count(),
        2,
        "both gate and up intermediates must be elided"
    );
    let top_par_fors = gate_up_composed
        .program
        .body
        .stmts
        .iter()
        .filter(|(_, s)| matches!(s, Statement::ParFor { .. }))
        .count();
    assert_eq!(
        top_par_fors, 1,
        "gate + up + SwiGLU must compose into a single outer ParFor(row, col)"
    );
    let (gu_art, _, _, _) =
        seismic_runtime::execution::compile::inspect_program(&gate_up_composed.program, &target, &sched_opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
            .expect("schedule gate/up + swiglu");
    let gu_kernels = gu_art
        .step_graph()
        .nodes()
        .iter()
        .filter(|n| matches!(n, StepNode::Kernel(_)))
        .count();
    assert!(
        gu_kernels < 3,
        "gate/up + SwiGLU must strictly reduce kernel launches below unfused 3 (got {gu_kernels})"
    );
    eprintln!("[gate/up + SwiGLU] 3 entries -> 1 ParFor, 2 elided backings, {gu_kernels} kernel(s)");

    let ref_gate = eval_single(&wk_data, nk);
    let ref_up = eval_single(&wv_data, nv);
    let ref_swiglu: Vec<f32> = ref_gate
        .iter()
        .zip(ref_up.iter())
        .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
        .collect();

    let gu_scalars = [
        m as u64, nk as u64, k as u64,
        m as u64, nv as u64, k as u64,
        m as u64, nk as u64,
    ];
    let mut gs_idx = 0usize;
    let gx = gate_up_composed.external_tensors["shared_x"];
    let gwg = gate_up_composed.external_tensors["w_gate"];
    let gwu = gate_up_composed.external_tensors["w_up"];
    let gout = gate_up_composed.external_tensors["swiglu_out"];
    let mut gu_args = Vec::with_capacity(gate_up_composed.program.params.len());
    for param in &gate_up_composed.program.params {
        match param {
            seismic_loop_ir::RegionParam::Scalar(_, _) => {
                gu_args.push(InterpArg::Scalar(ReferenceScalar::U64(gu_scalars[gs_idx])));
                gs_idx += 1;
            }
            seismic_loop_ir::RegionParam::Tensor(tid) => {
                let t = if *tid == gx {
                    bf16_tensor(&[m, k], &x_data)
                } else if *tid == gwg {
                    bf16_tensor(&[nk, k], &wk_data)
                } else if *tid == gwu {
                    bf16_tensor(&[nv, k], &wv_data)
                } else if *tid == gout {
                    InterpTensor::from_f32(vec![m, nk], &vec![0.0; m * nk])
                } else {
                    panic!("unexpected tensor param {tid:?}");
                };
                gu_args.push(InterpArg::Tensor(t));
            }
        }
    }
    let gu_out = eval_computation(&gate_up_composed.program, &gu_args);
    assert_close_f32(
        &read_2d_f32(&gu_out.tensors[&gout], m, nk),
        &ref_swiglu,
        1e-4,
        "gate_up_swiglu",
    );
}

// ---------------------------------------------------------------------------
// Test 2: Generic MMA Epilogue Lowering (PTX / MSL / SPIR-V + CPU Parity)
// ---------------------------------------------------------------------------

const GENERIC_MMA_EPILOGUE_MODULE: &str = r#"
fn mma_scale_residual<dim M, dim N, dim K>(
    a:        &[M, K] bf16,
    b:        &[N, K] bf16,
    scale:    &[M] f32,
    residual: &[M, N] f32,
    out:      &mut [M, N] f32,
) {
    par for (row, col) in (0..M, 0..N) {
        let acc: f32 = contract for k in 0..K {
            (a[row, k], b[col, k])
        };
        out[row, col] = residual[row, col] + acc * scale[row];
    }
}

fn mma_silu<dim M, dim N, dim K>(
    a:   &[M, K] bf16,
    b:   &[N, K] bf16,
    out: &mut [M, N] bf16,
) {
    par for (row, col) in (0..M, 0..N) {
        let acc: f32 = contract for k in 0..K {
            (a[row, k], b[col, k])
        };
        let v = acc / 4.0;
        out[row, col] = bf16(v / (1.0 + exp(-v)));
    }
}

fn mma_sigmoid<dim M, dim N, dim K>(
    a:   &[M, K] bf16,
    b:   &[N, K] bf16,
    out: &mut [M, N] f32,
) {
    par for (row, col) in (0..M, 0..N) {
        let acc: f32 = contract for k in 0..K {
            (a[row, k], b[col, k])
        };
        out[row, col] = 2.0 / (1.0 + exp(-acc / 4.0));
    }
}
"#;

#[test]
fn generic_mma_epilogue_lowering_ptx_msl_spirv_and_cpu_parity() {
    let entries = ["mma_scale_residual", "mma_silu", "mma_sigmoid"];
    let (cuda_target, cuda_caps) = target_cuda_sm86(32);
    let (metal_target, metal_caps) = target_metal_apple9(32);
    let (vk_target, vk_caps) = target_vulkan_coop(32);

    let mut next_buf_ord = 0usize;
    let mut next_word = 0usize;
    let populate_ctx = |prog: &seismic_loop_ir::LoopProgram| -> LoweringContext {
        let mut ctx = LoweringContext::default().with_program(prog);
        let mut bo = 0usize;
        let mut pw = 0usize;
        for decl in &prog.tensors {
            ctx.abi.tensor_ordinals.insert(decl.id, bo);
            bo += 1;
            for axis in 0..decl.view.extents.len() {
                ctx.abi.extent_params.insert((decl.id, axis), pw);
                pw += 1;
            }
        }
        for param in &prog.params {
            if let seismic_loop_ir::RegionParam::Scalar(vid, dtype) = *param {
                ctx.abi.param_words.insert(vid, pw);
                pw += if matches!(dtype, DType::U64) { 2 } else { 1 };
            }
        }
        ctx
    };
    let _ = (&mut next_buf_ord, &mut next_word);

    for entry in entries {
        let prog = lift_module_entry(
            GENERIC_MMA_EPILOGUE_MODULE,
            entry,
            &StagedBindings::default(),
        );
        let opts = ScheduleProgramOptions::for_tests();

        // PTX (CUDA SM86 MMA)
        let (art_ptx, ir_ptx, _, _) =
            seismic_runtime::execution::compile::inspect_program(&prog, &cuda_target, &opts.clone().with_row_range(1..u64::from(cuda_caps.batch_m) + 1))
                .unwrap_or_else(|e| panic!("PTX schedule failed for {entry}: {e:?}"));
        let ctx_ptx = populate_ctx(&ir_ptx.program);
        for node in art_ptx.step_graph().nodes() {
            if let StepNode::Kernel(k) = node {
                let emitter = PtxEmitter::new(PtxArch::Sm86, entry, ctx_ptx.direct_launch_abi());
                lower_scheduled_kernel_with_scratch(&emitter, k, &ctx_ptx, None)
                    .unwrap_or_else(|e| panic!("PTX lower failed for {entry}: {e}"));
                let src = emitter.finish();
                assert!(!src.is_empty(), "PTX output empty for {entry}");
            }
        }

        // MSL (Metal Apple9 simdgroup_matrix)
        let (art_msl, ir_msl, _, _) =
            seismic_runtime::execution::compile::inspect_program(&prog, &metal_target, &opts.clone().with_row_range(1..u64::from(metal_caps.batch_m) + 1))
                .unwrap_or_else(|e| panic!("MSL schedule failed for {entry}: {e:?}"));
        let ctx_msl = populate_ctx(&ir_msl.program);
        for node in art_msl.step_graph().nodes() {
            if let StepNode::Kernel(k) = node {
                let emitter =
                    MslEmitter::new(MslVersion::Metal3_2, entry, ctx_msl.direct_launch_abi());
                lower_scheduled_kernel_with_scratch(&emitter, k, &ctx_msl, None)
                    .unwrap_or_else(|e| panic!("MSL lower failed for {entry}: {e}"));
                let src = emitter.finish();
                assert!(!src.is_empty(), "MSL output empty for {entry}");
            }
        }

        // SPIR-V (Vulkan cooperative matrix)
        let (art_vk, ir_vk, _, _) =
            seismic_runtime::execution::compile::inspect_program(&prog, &vk_target, &opts.clone().with_row_range(1..u64::from(vk_caps.batch_m) + 1))
                .unwrap_or_else(|e| panic!("SPIR-V schedule failed for {entry}: {e:?}"));
        let ctx_vk = populate_ctx(&ir_vk.program);
        for node in art_vk.step_graph().nodes() {
            if let StepNode::Kernel(k) = node {
                let emitter =
                    SpirvEmitter::new(SpirvTarget::vulkan_1_3(), entry, ctx_vk.direct_launch_abi());
                lower_scheduled_kernel_with_scratch(&emitter, k, &ctx_vk, None)
                    .unwrap_or_else(|e| panic!("SPIR-V lower failed for {entry}: {e}"));
                let module = emitter.finish();
                assert!(!module.words.is_empty(), "SPIR-V output empty for {entry}");
            }
        }
    }

    // CPU numerical parity for all three generic epilogues (`M=4, N=8, K=16`):
    let (m, n, k) = (4usize, 8usize, 16usize);
    let a_f32: Vec<f32> = (0..m * k)
        .map(|i| f32_from_bf16(bf16_from_f32(((i as f32) * 0.11).sin())))
        .collect();
    let b_f32: Vec<f32> = (0..n * k)
        .map(|i| f32_from_bf16(bf16_from_f32(((i as f32) * 0.19 - 0.2).cos())))
        .collect();
    let scale_f32: Vec<f32> = (0..m).map(|r| 0.5 + 0.25 * (r as f32)).collect();
    let res_f32: Vec<f32> = (0..m * n).map(|i| ((i as f32) * 0.07).sin()).collect();

    let mut dots = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut sum = 0.0f32;
            for kk in 0..k {
                sum += a_f32[r * k + kk] * b_f32[c * k + kk];
            }
            dots[r * n + c] = sum;
        }
    }

    // 1. scale * acc + residual
    {
        let prog = lift_module_entry(
            GENERIC_MMA_EPILOGUE_MODULE,
            "mma_scale_residual",
            &StagedBindings::default(),
        );
        let args = vec![
            InterpArg::Scalar(ReferenceScalar::U64(m as u64)),
            InterpArg::Scalar(ReferenceScalar::U64(n as u64)),
            InterpArg::Scalar(ReferenceScalar::U64(k as u64)),
            InterpArg::Tensor(bf16_tensor(&[m, k], &a_f32)),
            InterpArg::Tensor(bf16_tensor(&[n, k], &b_f32)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![m], &scale_f32)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![m, n], &res_f32)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![m, n], &vec![0.0; m * n])),
        ];
        let out = eval_computation(&prog, &args);
        let expected: Vec<f32> = (0..m * n)
            .map(|idx| res_f32[idx] + dots[idx] * scale_f32[idx / n])
            .collect();
        assert_close_f32(
            &read_2d_f32(&out.tensors[&TensorId(4)], m, n),
            &expected,
            1e-4,
            "mma_scale_residual",
        );
    }

    // 2. silu(acc / 4) with bf16 narrowing cast
    {
        let prog = lift_module_entry(
            GENERIC_MMA_EPILOGUE_MODULE,
            "mma_silu",
            &StagedBindings::default(),
        );
        let args = vec![
            InterpArg::Scalar(ReferenceScalar::U64(m as u64)),
            InterpArg::Scalar(ReferenceScalar::U64(n as u64)),
            InterpArg::Scalar(ReferenceScalar::U64(k as u64)),
            InterpArg::Tensor(bf16_tensor(&[m, k], &a_f32)),
            InterpArg::Tensor(bf16_tensor(&[n, k], &b_f32)),
            InterpArg::Tensor(bf16_tensor(&[m, n], &vec![0.0; m * n])),
        ];
        let out = eval_computation(&prog, &args);
        let expected: Vec<f32> = dots
            .iter()
            .map(|&d| {
                let v = d / 4.0;
                f32_from_bf16(bf16_from_f32(v / (1.0 + (-v).exp())))
            })
            .collect();
        assert_close_f32(
            &read_2d_f32(&out.tensors[&TensorId(2)], m, n),
            &expected,
            1e-3,
            "mma_silu",
        );
    }

    // 3. 2 * sigmoid(acc / 4)
    {
        let prog = lift_module_entry(
            GENERIC_MMA_EPILOGUE_MODULE,
            "mma_sigmoid",
            &StagedBindings::default(),
        );
        let args = vec![
            InterpArg::Scalar(ReferenceScalar::U64(m as u64)),
            InterpArg::Scalar(ReferenceScalar::U64(n as u64)),
            InterpArg::Scalar(ReferenceScalar::U64(k as u64)),
            InterpArg::Tensor(bf16_tensor(&[m, k], &a_f32)),
            InterpArg::Tensor(bf16_tensor(&[n, k], &b_f32)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![m, n], &vec![0.0; m * n])),
        ];
        let out = eval_computation(&prog, &args);
        let expected: Vec<f32> = dots
            .iter()
            .map(|&d| 2.0 / (1.0 + (-d / 4.0).exp()))
            .collect();
        assert_close_f32(
            &read_2d_f32(&out.tensors[&TensorId(2)], m, n),
            &expected,
            1e-4,
            "mma_sigmoid",
        );
    }
}

// ---------------------------------------------------------------------------
// Test 3: Qwen4 `stream_mix_up` S <= 8 Unroll + Per-Stream Parity
// ---------------------------------------------------------------------------

const STREAM_MIX_UP_STATIC_S_MODULE: &str = r#"
fn stream_mix_up_s4<dim M, dim H, dim LR>(
    low:       &[M, LR] f32,
    up_weight: &[4 * H, LR] f32,
    hidden:    &[M, 4, H] f32,
    inverse:   &[M, 4] f32,
    norm:      &[4, H] f32,
    collapsed: &mut [M, H] f32,
) {
    par for (row, col) in (0..M, 0..H) {
        let total: f32 = reduce(Sum) for s in 0..4 {
            let at = s * H + col;
            let raw: f32 = contract for k in 0..LR {
                (low[row, k], up_weight[at, k])
            };
            let gate = 1.0 / (1.0 + exp(-raw));
            let normed = hidden[row, s, col] * inverse[row, s] * norm[s, col];
            gate * normed / 4.0
        };
        collapsed[row, col] = total;
    }
}
"#;

#[test]
fn qwen4_stream_mix_up_unroll_exposes_vectorized_contract_with_parity() {
    let ref_prog = lift_module_entry(
        STREAM_MIX_UP_STATIC_S_MODULE,
        "stream_mix_up_s4",
        &StagedBindings::default(),
    );
    let (c_before, r_before) = count_top_level_contracts_in_par_for(&ref_prog.body);
    assert_eq!(c_before, 0, "before unroll, Contract is nested inside Reduce");
    assert_eq!(r_before, 1, "before unroll, outer ParFor contains 1 Reduce");

    let mut unrolled_prog = ref_prog.clone();
    let unrolled = unroll_small_reduce_over_contract(&mut unrolled_prog, 8);
    assert_eq!(unrolled, 1, "must unroll S=4 reduce(Sum) over Contract");
    seismic_loop_ir::compute::verify::verify_computation(&unrolled_prog)
        .expect("unrolled stream_mix_up must pass verify_computation");

    let (c_after, r_after) = count_top_level_contracts_in_par_for(&unrolled_prog.body);
    assert_eq!(
        c_after, 4,
        "after unroll, outer ParFor must directly expose all S=4 Contracts"
    );
    assert_eq!(
        r_after, 0,
        "after unroll, outer ParFor must have 0 Reduce loops over S"
    );

    // Numerical parity with NON-UNIFORM per-stream norms and inverse RMS values!
    let (m, h, s, lr) = (2usize, 16usize, 4usize, 8usize);
    let low: Vec<f32> = (0..m * lr).map(|i| ((i as f32) * 0.21 - 0.4).sin()).collect();
    let up_w: Vec<f32> = (0..(s * h) * lr)
        .map(|i| ((i as f32) * 0.07 + 0.15).cos())
        .collect();
    let hidden: Vec<f32> = (0..m * s * h)
        .map(|i| ((i as f32) * 0.13 + 0.2).sin() * (1.0 + ((i / h) % s) as f32))
        .collect();
    // Deliberately distinct per-stream inverse RMS values so pulling one scalar across S would fail!
    let inverse: Vec<f32> = (0..m * s)
        .map(|i| 0.25 + 0.37 * ((i % s) as f32) + 0.11 * ((i / s) as f32))
        .collect();
    let norm: Vec<f32> = (0..s * h)
        .map(|i| 0.5 + 0.3 * ((i % 7) as f32) + 0.2 * ((i / h) as f32))
        .collect();

    let run = |prog: &Computation| -> Vec<f32> {
        let args = vec![
            InterpArg::Scalar(ReferenceScalar::U64(m as u64)),
            InterpArg::Scalar(ReferenceScalar::U64(h as u64)),
            InterpArg::Scalar(ReferenceScalar::U64(lr as u64)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![m, lr], &low)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![s * h, lr], &up_w)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![m, s, h], &hidden)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![m, s], &inverse)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![s, h], &norm)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![m, h], &vec![0.0; m * h])),
        ];
        let out = eval_computation(prog, &args);
        read_2d_f32(&out.tensors[&TensorId(5)], m, h)
    };

    let ref_out = run(&ref_prog);
    let unrolled_out = run(&unrolled_prog);
    assert_close_f32(&unrolled_out, &ref_out, 1e-5, "stream_mix_up_unroll");
}
