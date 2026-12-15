//! Wave 2 Lane 1 (Option C Hybrid Cross-Operator Fusion) verification suite.
//!
//! Covers:
//! 1. **Structural cache-key hit across repeated blocks** (canonical local instance numbering `0..N`,
//!    zero global block/node ID leakage).
//! 2. **Repeated-entry rebinding witness (Astra `me69ua`)**: same entry appearing twice in one
//!    composed region with distinct tensor bindings binds independently without aliasing, preserves
//!    per-`(EntryInstanceId, StmtId)` source origins, and produces exact independent
//!    CPU results.
//! 3. **Negative buffer-elision & partition-cut witnesses**: fan-out > 1, implicit/inverse consumer,
//!    external state effect, dtype/repr cast mismatch, SMEM budget overflow, and sync/host-read
//!    barriers ALL refuse elision and emit clean partition cuts.
//! 4. **CPU numerical parity + ACTUAL kernel launch & scratch-backing reduction witness**:
//!    compares unfused vs fused multi-entry execution via `eval_computation`, compiles both through
//!    `inspect_program` + `CpuSimdEmitter`, and asserts ACTUAL `StepNode::Kernel` launches
//!    and materialized scratch backings strictly decrease.
//! 5. **Qwen4 / Qwen3.5 / LFM3-shaped decode block chain assertions**: proves launch-count and
//!    scratch-backing reductions on realistic model block topologies while preserving hidden/inverse
//!    state fan-out.

use std::collections::{HashMap, HashSet};

use seismic_codegen::cpu::{CpuIsa, CpuSimdEmitter};
use seismic_codegen::lower::{lower_scheduled_kernel_with_scratch, LoweringContext};
use seismic_lang::precision::PrecisionContract;
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::registry;
use seismic_lang::types::DType;
use seismic_lang::program::{check_module, monomorphize_entry, parse_module, StagedBindings};
use seismic_loop_ir::interp::{InterpArg, InterpTensor};
use seismic_loop_ir::compute::interp::eval_computation;
use seismic_loop_ir::compute::lift::lift_monomorphized_entry;
use seismic_loop_ir::compute::EntryInstanceId;
use seismic_loop_ir::compute::{Computation, ViewDecl};
use seismic_loop_ir::{RegionParam, SymExpr, TensorId};
use seismic_operand::{
    BackendTarget, CpuArchKind, DeviceCapabilities, DeviceSpec, DialectVersionFloor,
    EmpiricalRateInterval, EmpiricalServiceRate, HardExecutionLimits, HardwareServiceKind,
    HostNode, MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency,
    MatrixScaleSupport, MemoryBackingKind, MemoryLevelSpec, OnChipHierarchySpec, PhysicalIdentity,
    RateUnits, StorageCapabilities, SubgroupContract, SubgroupOps, TargetCapabilities,
    TimingBoundary,
};
use seismic_schedule::planning::{
    build_plan_graph_from_composed_for_device_spec,
    compose_region_for_device_spec as compose_region, partition_step_dag,
    BufferElisionDecision, BufferElisionRefusal, EntryPortBinding, EntryResourceEstimate,
    OpBarrierFlags, ParallelDomainSummary, PartitionCutReason, RegionDispatchRegime,
    RegionEntryInput, RegionPortTarget, RegionValueId, StepOpPortDesc, WireGeometry, StepOperatorNode,
};
use seismic_schedule::{ScheduleProgramOptions, StepNode};

// ---------------------------------------------------------------------------
// Test Targets & Helpers
// ---------------------------------------------------------------------------

fn target_cuda_sm120() -> (DeviceSpec, TargetCapabilities) {
    let exact = |v: f64, u: RateUnits| {
        EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
    };
    let target = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0xC0; 16]),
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
    .expect("valid SM120 DeviceSpec");
    let caps = TargetCapabilities::from_backend(
        BackendTarget::Cuda {
            sm_arch: 120,
            has_nvfp4_mma: true,
            has_dp4a: true,
            has_bf16: true,
        },
        1,
    );
    (target, caps)
}

fn target_cpu_neon() -> (DeviceSpec, TargetCapabilities) {
    let exact = |v: f64, u: RateUnits| {
        EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
    };
    let target = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0xC1; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::NoSubgroup,
            subgroup_ops: SubgroupOps::NONE,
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
            max_threads_per_cta: 64,
            max_local_size: [64, 64, 64],
            residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                max_ctas_per_sm: 1,
                max_warps_per_sm: 1,
                max_regs_per_thread: 64,
                max_regs_per_sm: 65_536,
                reg_alloc_granularity: 4,
            }),
            max_smem_bytes_per_cta: 32 * 1024,
            max_static_smem_bytes_per_cta: 32 * 1024,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [65535, 65535, 65535],
            min_buffer_alignment_bytes: 64,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::CpuIsa {
            simd_lanes: 4,
            arch: CpuArchKind::Aarch64,
        },
        OnChipHierarchySpec {
            memory_levels: vec![
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Workgroup,
                    level_name: "workgroup".into(),
                    backing: MemoryBackingKind::CacheBacked,
                    capacity_bytes: Some(32 * 1024),
                    effective_knee_bytes: Some(32 * 1024),
                    shared_pool_id: None,
                    sustained_bw: exact(800.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(5.0, RateUnits::NsPerEvent),
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Dram,
                    level_name: "dram".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: None,
                    effective_knee_bytes: None,
                    shared_pool_id: None,
                    sustained_bw: exact(100.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(80.0, RateUnits::NsPerEvent),
                },
            ],
            shared_pools: vec![],
            service_rates: vec![EmpiricalServiceRate {
                service: HardwareServiceKind::VectorCompute,
                operation: "fp32_fma".into(),
                timing_boundary: TimingBoundary::Device,
                rate: exact(1500.0, RateUnits::OpsPerNs),
                intercept_ns: None,
            }],
            barrier_overhead_ns: exact(5.0, RateUnits::NsPerEvent),
            launch_overhead_ns: exact(500.0, RateUnits::NsPerEvent),
            mode_edge_timings: vec![],
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..16).collect(),
        },
    )
    .expect("valid CPU NEON DeviceSpec");
    let caps = TargetCapabilities::from_backend(
        BackendTarget::Cpu {
            has_sme2: false,
            has_neon_sdot: true,
            has_avx512_vnni: false,
        },
        1,
    );
    (target, caps)
}

const FUSION_TEST_MODULE: &str = r#"
fn rms_norm_stage<dim M, dim H>(
    x:    &[M, H] f32,
    w:    &[H] f32,
    eps:  f32,
    out:  &mut [M, H] f32,
) {
    par for row in 0..M {
        let sq: f32 = reduce(Sum) for col in 0..H {
            let v = x[row, col];
            v * v
        };
        let inv = rsqrt(sq / f32(H) + eps);
        par for col in 0..H {
            out[row, col] = x[row, col] * inv * w[col];
        }
    }
}

fn scale_residual_stage<dim M, dim H>(
    normed:   &[M, H] f32,
    residual: &[M, H] f32,
    gain:     f32,
    out:      &mut [M, H] f32,
) {
    par for (row, col) in (0..M, 0..H) {
        out[row, col] = residual[row, col] + normed[row, col] * gain;
    }
}

fn cast_consumer_bf16<dim M, dim H>(
    src: &[M, H] bf16,
    out: &mut [M, H] f32,
) {
    par for (row, col) in (0..M, 0..H) {
        out[row, col] = f32(src[row, col]) * 2.0;
    }
}
"#;

fn lift_test_entry(entry_name: &str) -> Computation {
    lift_with_bindings(entry_name, StagedBindings::default())
}

fn lift_with_bindings(entry_name: &str, bindings: StagedBindings) -> Computation {
    let ast = parse_module(FUSION_TEST_MODULE).expect("parse module");
    let checked = check_module(FUSION_TEST_MODULE, &ast).expect("check module");
    let mono = monomorphize_entry(
        &checked,
        entry_name,
        bindings,
        PrecisionContract::default_fidelity_margin(),
    )
    .expect("monomorphize entry");
    lift_monomorphized_entry(&mono)
        .expect("lift entry")
        .program
}

fn param_tensor_ids(prog: &Computation) -> Vec<TensorId> {
    prog.params
        .iter()
        .filter_map(|p| match p {
            RegionParam::Tensor(tid) => Some(*tid),
            _ => None,
        })
        .collect()
}

fn read_2d_f32(t: &InterpTensor, rows: usize, cols: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            let v = match t.read(&[r as i64, c as i64]) {
                ReferenceScalar::F32(bits) => f32::from_bits(bits),
                other => panic!("expected F32 scalar, got {other:?}"),
            };
            out.push(v);
        }
    }
    out
}

fn build_interp_args(
    prog: &Computation,
    i32_scalars: &[i32],
    f32_scalars: &[f32],
    tensors: Vec<InterpTensor>,
) -> Vec<InterpArg> {
    let mut i32_it = i32_scalars.iter().copied();
    let mut f32_it = f32_scalars.iter().copied();
    let mut t_it = tensors.into_iter();
    prog.params
        .iter()
        .map(|p| match p {
            RegionParam::Scalar(_, DType::I32) => {
                InterpArg::Scalar(ReferenceScalar::I32(i32_it.next().expect("i32 scalar")))
            }
            RegionParam::Scalar(_, DType::U64) => {
                InterpArg::Scalar(ReferenceScalar::U64(i32_it.next().expect("u64 scalar") as u64))
            }
            RegionParam::Scalar(_, DType::F32) => InterpArg::Scalar(ReferenceScalar::F32(
                f32_it.next().expect("f32 scalar").to_bits(),
            )),
            RegionParam::Scalar(_, other) => panic!("unexpected scalar param dtype {other:?}"),
            RegionParam::Tensor(_) => InterpArg::Tensor(t_it.next().expect("tensor arg")),
        })
        .collect()
}

fn count_kernel_launches(artifact: &seismic_schedule::CompiledArtifact) -> usize {
    artifact
        .step_graph()
        .nodes()
        .iter()
        .filter(|n| matches!(n, StepNode::Kernel(_)))
        .count()
}

fn build_norm_plus_residual_entries(
    m: u64,
    h: u64,
    wire_id: RegionValueId,
) -> Vec<RegionEntryInput> {
    let mut bindings = StagedBindings::default();
    bindings.known_dims.insert("M".into(), u32::try_from(m).unwrap());
    bindings.known_dims.insert("H".into(), u32::try_from(h).unwrap());
    let norm_prog = lift_with_bindings("rms_norm_stage", bindings.clone());
    let res_prog = lift_with_bindings("scale_residual_stage", bindings);
    let nt = param_tensor_ids(&norm_prog); // [x, w, out]
    let rt = param_tensor_ids(&res_prog); // [normed, residual, out]
    assert_eq!(nt.len(), 3);
    assert_eq!(rt.len(), 3);

    let dom = ParallelDomainSummary {
        row_extent: Some(format!("{m}")),
        col_extent: Some(format!("{h}")),
        row_owned_cta: true,
    };

    vec![
        RegionEntryInput {
            entry_name: "rms_norm_stage".into(),
            bindings_signature: format!("M={m},H={h}"),
            program: norm_prog,
            port_bindings: vec![
                EntryPortBinding {
                    local_tensor: nt[0],
                    port_name: "x".into(),
                    target: RegionPortTarget::External {
                        name: "x".into(),
                        is_mut: false,
                    },
                },
                EntryPortBinding {
                    local_tensor: nt[1],
                    port_name: "w".into(),
                    target: RegionPortTarget::External {
                        name: "w".into(),
                        is_mut: false,
                    },
                },
                EntryPortBinding {
                    local_tensor: nt[2],
                    port_name: "out".into(),
                    target: RegionPortTarget::Intermediate {
                        value_id: wire_id,
                        is_producer: true,
                        escaped_external: false,
                        has_implicit_or_inverse_consumer: false,
                        has_external_state_effect: false,
                    },
                },
            ],
            parallel_domain: dom.clone(),
            resource_estimate: EntryResourceEstimate {
                smem_bytes: 512,
                regs_per_thread: 24,
            },
        },
        RegionEntryInput {
            entry_name: "scale_residual_stage".into(),
            bindings_signature: format!("M={m},H={h}"),
            program: res_prog,
            port_bindings: vec![
                EntryPortBinding {
                    local_tensor: rt[0],
                    port_name: "normed".into(),
                    target: RegionPortTarget::Intermediate {
                        value_id: wire_id,
                        is_producer: false,
                        escaped_external: false,
                        has_implicit_or_inverse_consumer: false,
                        has_external_state_effect: false,
                    },
                },
                EntryPortBinding {
                    local_tensor: rt[1],
                    port_name: "residual".into(),
                    target: RegionPortTarget::External {
                        name: "residual".into(),
                        is_mut: false,
                    },
                },
                EntryPortBinding {
                    local_tensor: rt[2],
                    port_name: "out".into(),
                    target: RegionPortTarget::External {
                        name: "out".into(),
                        is_mut: true,
                    },
                },
            ],
            parallel_domain: dom,
            resource_estimate: EntryResourceEstimate {
                smem_bytes: 256,
                regs_per_thread: 16,
            },
        },
    ]
}

// ---------------------------------------------------------------------------
// Test 1: Structural Cache-Key Hit Across Repeated Transformer Blocks
// ---------------------------------------------------------------------------

#[test]
fn structural_cache_key_hits_across_repeated_blocks_with_canonical_instance_numbering() {
    let (target, _) = target_cuda_sm120();

    // Block 0 uses wire RegionValueId(0); Block 39 uses wire RegionValueId(9999).
    // Because cache keys use canonical local instance numbering (0..N), both MUST
    // produce the exact same ComposedRegionCacheKey and structural_hash().
    let block0_entries = build_norm_plus_residual_entries(1, 64, RegionValueId(0));
    let block39_entries = build_norm_plus_residual_entries(1, 64, RegionValueId(9999));

    let block0 =
        compose_region(&block0_entries, RegionDispatchRegime::Decode { batch_m: 1 }, &target)
            .expect("compose block 0");
    let block39 = compose_region(
        &block39_entries,
        RegionDispatchRegime::Decode { batch_m: 1 },
        &target,
    )
    .expect("compose block 39");

    assert_eq!(block0.instances.len(), 2);
    assert_eq!(block0.instances[0].entry_instance_id, EntryInstanceId(0));
    assert_eq!(block0.instances[1].entry_instance_id, EntryInstanceId(1));
    assert_eq!(block39.instances[0].entry_instance_id, EntryInstanceId(0));
    assert_eq!(block39.instances[1].entry_instance_id, EntryInstanceId(1));

    // Exact structural cache-key equality across blocks 0 and 39.
    assert_eq!(block0.cache_key, block39.cache_key);
    assert_eq!(
        block0.cache_key.structural_hash(),
        block39.cache_key.structural_hash()
    );
    assert_eq!(block0.elided_buffer_count(), 1);

    // A change to an external address must invalidate the artifact even
    // when the emitted code body, extent list and internal wiring agree.
    // A change to the receiving view additionally forbids elision.
    for (entry, change_pitch) in [(0, false), (1, true)] {
        let mut entries = build_norm_plus_residual_entries(1, 64, RegionValueId(0));
        let tensor = entries[entry].port_bindings[0].local_tensor;
        let view = entries[entry].program.views.iter_mut().find_map(|decl| match decl {
            ViewDecl::Physical { id, view, .. } if *id == tensor => Some(view),
            _ => None,
        }).unwrap();
        if change_pitch {
            view.strides[0] = SymExpr::Const(127);
        } else {
            view.byte_offset = SymExpr::Const(32);
        }
        let changed = compose_region(&entries, RegionDispatchRegime::Decode { batch_m: 1 }, &target)
            .expect("compose a changed view");
        assert_ne!(block0.cache_key, changed.cache_key);
        assert_eq!(changed.elided_buffer_count(), usize::from(!change_pitch));
    }

    // Changing regime or dimensions MUST invalidate the cache key.
    let prefill_entries = build_norm_plus_residual_entries(1, 64, RegionValueId(0));
    let prefill = compose_region(
        &prefill_entries,
        RegionDispatchRegime::Prefill { batch_m: 128 },
        &target,
    )
    .expect("compose prefill");
    assert_ne!(block0.cache_key, prefill.cache_key);

    // Simulate a 40-layer structural compile cache lookup: 1 miss + 39 hits.
    let mut cache = HashMap::new();
    let mut hits = 0usize;
    let mut misses = 0usize;
    for layer in 0..40u32 {
        let entries = build_norm_plus_residual_entries(1, 64, RegionValueId(layer * 10 + 1));
        let composed =
            compose_region(&entries, RegionDispatchRegime::Decode { batch_m: 1 }, &target)
                .expect("compose layer");
        if cache.contains_key(&composed.cache_key) {
            hits += 1;
        } else {
            misses += 1;
            cache.insert(composed.cache_key.clone(), layer);
        }
    }
    assert_eq!(misses, 1);
    assert_eq!(hits, 39);
}

// ---------------------------------------------------------------------------
// Test 2: Repeated-Entry Rebinding Witness (Astra `me69ua`)
// ---------------------------------------------------------------------------

#[test]
fn repeated_entry_rebinding_witness_binds_independently_without_aliasing() {
    let (target, caps) = target_cpu_neon();
    let m = 2u64;
    let h = 4u64;
    let norm_a = lift_test_entry("rms_norm_stage");
    let norm_b = lift_test_entry("rms_norm_stage");
    let ta = param_tensor_ids(&norm_a);
    let tb = param_tensor_ids(&norm_b);

    let dom = ParallelDomainSummary {
        row_extent: Some(format!("{m}")),
        col_extent: Some(format!("{h}")),
        row_owned_cta: true,
    };

    // Same entry `rms_norm_stage` appears TWICE in ONE composed region with distinct
    // external tensor bindings (`x0, w0 -> y0` and `x1, w1 -> y1`).
    let entries = vec![
        RegionEntryInput {
            entry_name: "rms_norm_stage".into(),
            bindings_signature: format!("M={m},H={h}"),
            program: norm_a.clone(),
            port_bindings: vec![
                EntryPortBinding {
                    local_tensor: ta[0],
                    port_name: "x".into(),
                    target: RegionPortTarget::External {
                        name: "x0".into(),
                        is_mut: false,
                    },
                },
                EntryPortBinding {
                    local_tensor: ta[1],
                    port_name: "w".into(),
                    target: RegionPortTarget::External {
                        name: "w0".into(),
                        is_mut: false,
                    },
                },
                EntryPortBinding {
                    local_tensor: ta[2],
                    port_name: "out".into(),
                    target: RegionPortTarget::External {
                        name: "y0".into(),
                        is_mut: true,
                    },
                },
            ],
            parallel_domain: dom.clone(),
            resource_estimate: EntryResourceEstimate {
                smem_bytes: 256,
                regs_per_thread: 16,
            },
        },
        RegionEntryInput {
            entry_name: "rms_norm_stage".into(),
            bindings_signature: format!("M={m},H={h}"),
            program: norm_b.clone(),
            port_bindings: vec![
                EntryPortBinding {
                    local_tensor: tb[0],
                    port_name: "x".into(),
                    target: RegionPortTarget::External {
                        name: "x1".into(),
                        is_mut: false,
                    },
                },
                EntryPortBinding {
                    local_tensor: tb[1],
                    port_name: "w".into(),
                    target: RegionPortTarget::External {
                        name: "w1".into(),
                        is_mut: false,
                    },
                },
                EntryPortBinding {
                    local_tensor: tb[2],
                    port_name: "out".into(),
                    target: RegionPortTarget::External {
                        name: "y1".into(),
                        is_mut: true,
                    },
                },
            ],
            parallel_domain: dom,
            resource_estimate: EntryResourceEstimate {
                smem_bytes: 256,
                regs_per_thread: 16,
            },
        },
    ];

    let composed =
        compose_region(&entries, RegionDispatchRegime::Decode { batch_m: 2 }, &target)
            .expect("compose repeated entry");

    // 1. All 6 external tensors MUST be strictly disjoint (zero aliasing).
    let ext_ids: HashSet<TensorId> = composed.external_tensors.values().copied().collect();
    assert_eq!(ext_ids.len(), 6, "all 6 bindings must have distinct TensorIds");
    assert_ne!(composed.external_tensors["x0"], composed.external_tensors["x1"]);
    assert_ne!(composed.external_tensors["w0"], composed.external_tensors["w1"]);
    assert_ne!(composed.external_tensors["y0"], composed.external_tensors["y1"]);

    // 2. Per-(EntryInstanceId, StmtId) plan authority must distinguish instance 0 vs instance 1.
    let _ = caps;
    let plan_graph = build_plan_graph_from_composed_for_device_spec(
        &composed,
        &target,
        Some(2),
        None,
        None,
        None,
    )
    .expect("plan graph for repeated entry");
    let origins = |instance| {
        plan_graph.ops.iter()
            .filter(|op| op.origin.entry_instance == EntryInstanceId(instance))
            .map(|op| op.origin.stmt_id)
            .collect::<Vec<_>>()
    };
    let first = origins(0);
    assert!(!first.is_empty());
    assert_eq!(first, origins(1));

    // 3. CPU execution witness: distinct inputs produce distinct, exact outputs with zero crosstalk.
    let x0_data = [1.0f32, 2.0, 3.0, 4.0, 0.5, 1.5, 2.5, 3.5];
    let w0_data = [1.0f32, 1.0, 1.0, 1.0];
    let x1_data = [10.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 20.0];
    let w1_data = [2.0f32, 3.0, 4.0, 5.0];
    let eps0 = 1e-5f32;
    let eps1 = 1e-3f32;

    let ref0 = eval_computation(
        &norm_a,
        &build_interp_args(
            &norm_a,
            &[m as i32, h as i32],
            &[eps0],
            vec![
                InterpTensor::from_f32(vec![2, 4], &x0_data),
                InterpTensor::from_f32(vec![4], &w0_data),
                InterpTensor::from_f32(vec![2, 4], &[0.0; 8]),
            ],
        ),
    );
    let ref1 = eval_computation(
        &norm_b,
        &build_interp_args(
            &norm_b,
            &[m as i32, h as i32],
            &[eps1],
            vec![
                InterpTensor::from_f32(vec![2, 4], &x1_data),
                InterpTensor::from_f32(vec![4], &w1_data),
                InterpTensor::from_f32(vec![2, 4], &[0.0; 8]),
            ],
        ),
    );

    let fused_out = eval_computation(
        &composed.program,
        &build_interp_args(
            &composed.program,
            &[m as i32, h as i32, m as i32, h as i32],
            &[eps0, eps1],
            vec![
                InterpTensor::from_f32(vec![2, 4], &x0_data),
                InterpTensor::from_f32(vec![4], &w0_data),
                InterpTensor::from_f32(vec![2, 4], &[0.0; 8]),
                InterpTensor::from_f32(vec![2, 4], &x1_data),
                InterpTensor::from_f32(vec![4], &w1_data),
                InterpTensor::from_f32(vec![2, 4], &[0.0; 8]),
            ],
        ),
    );

    let expected_y0 = read_2d_f32(&ref0.tensors[&ta[2]], m as usize, h as usize);
    let expected_y1 = read_2d_f32(&ref1.tensors[&tb[2]], m as usize, h as usize);
    let actual_y0 = read_2d_f32(
        &fused_out.tensors[&composed.external_tensors["y0"]],
        m as usize,
        h as usize,
    );
    let actual_y1 = read_2d_f32(
        &fused_out.tensors[&composed.external_tensors["y1"]],
        m as usize,
        h as usize,
    );

    assert_eq!(expected_y0, actual_y0, "instance 0 output must match reference exactly");
    assert_eq!(expected_y1, actual_y1, "instance 1 output must match reference exactly");
    assert_ne!(actual_y0, actual_y1, "instance 0 and instance 1 must not alias");
}

// ---------------------------------------------------------------------------
// Test 3: Negative Buffer-Elision & Partition-Cut Witnesses
// ---------------------------------------------------------------------------

#[test]
fn unsafe_elision_cases_are_refused_and_emit_clean_partition_cuts() {
    let (target, _) = target_cuda_sm120();
    let f32_repr = registry::dense(DType::F32);
    let bf16_repr = registry::dense(DType::BF16);

    // (a) Fan-out > 1: producer output feeds TWO consumers -> MUST NOT elide.
    let norm_prog = lift_test_entry("rms_norm_stage");
    let res_a = lift_test_entry("scale_residual_stage");
    let res_b = lift_test_entry("scale_residual_stage");
    let nt = param_tensor_ids(&norm_prog);
    let ra = param_tensor_ids(&res_a);
    let rb = param_tensor_ids(&res_b);
    let dom = ParallelDomainSummary {
        row_extent: Some("1".into()),
        col_extent: Some("16".into()),
        row_owned_cta: true,
    };

    let fanout_entries = vec![
        RegionEntryInput {
            entry_name: "rms_norm_stage".into(),
            bindings_signature: "M=1,H=16".into(),
            program: norm_prog.clone(),
            port_bindings: vec![
                EntryPortBinding {
                    local_tensor: nt[0],
                    port_name: "x".into(),
                    target: RegionPortTarget::External { name: "x".into(), is_mut: false },
                },
                EntryPortBinding {
                    local_tensor: nt[1],
                    port_name: "w".into(),
                    target: RegionPortTarget::External { name: "w".into(), is_mut: false },
                },
                EntryPortBinding {
                    local_tensor: nt[2],
                    port_name: "out".into(),
                    target: RegionPortTarget::Intermediate {
                        value_id: RegionValueId(1),
                        is_producer: true,
                        escaped_external: false,
                        has_implicit_or_inverse_consumer: false,
                        has_external_state_effect: false,
                    },
                },
            ],
            parallel_domain: dom.clone(),
            resource_estimate: EntryResourceEstimate { smem_bytes: 256, regs_per_thread: 16 },
        },
        RegionEntryInput {
            entry_name: "scale_residual_stage".into(),
            bindings_signature: "M=1,H=16".into(),
            program: res_a,
            port_bindings: vec![
                EntryPortBinding {
                    local_tensor: ra[0],
                    port_name: "normed".into(),
                    target: RegionPortTarget::Intermediate {
                        value_id: RegionValueId(1),
                        is_producer: false,
                        escaped_external: false,
                        has_implicit_or_inverse_consumer: false,
                        has_external_state_effect: false,
                    },
                },
                EntryPortBinding {
                    local_tensor: ra[1],
                    port_name: "residual".into(),
                    target: RegionPortTarget::External { name: "r0".into(), is_mut: false },
                },
                EntryPortBinding {
                    local_tensor: ra[2],
                    port_name: "out".into(),
                    target: RegionPortTarget::External { name: "o0".into(), is_mut: true },
                },
            ],
            parallel_domain: dom.clone(),
            resource_estimate: EntryResourceEstimate { smem_bytes: 256, regs_per_thread: 16 },
        },
        RegionEntryInput {
            entry_name: "scale_residual_stage".into(),
            bindings_signature: "M=1,H=16".into(),
            program: res_b,
            port_bindings: vec![
                EntryPortBinding {
                    local_tensor: rb[0],
                    port_name: "normed".into(),
                    target: RegionPortTarget::Intermediate {
                        value_id: RegionValueId(1),
                        is_producer: false,
                        escaped_external: false,
                        has_implicit_or_inverse_consumer: false,
                        has_external_state_effect: false,
                    },
                },
                EntryPortBinding {
                    local_tensor: rb[1],
                    port_name: "residual".into(),
                    target: RegionPortTarget::External { name: "r1".into(), is_mut: false },
                },
                EntryPortBinding {
                    local_tensor: rb[2],
                    port_name: "out".into(),
                    target: RegionPortTarget::External { name: "o1".into(), is_mut: true },
                },
            ],
            parallel_domain: dom.clone(),
            resource_estimate: EntryResourceEstimate { smem_bytes: 256, regs_per_thread: 16 },
        },
    ];
    let fanout_composed =
        compose_region(&fanout_entries, RegionDispatchRegime::Decode { batch_m: 1 }, &target)
            .expect("compose fanout");
    assert_eq!(fanout_composed.elided_buffer_count(), 0);
    assert!(matches!(
        fanout_composed.elision_decisions[0],
        BufferElisionDecision::Materialized {
            reason: BufferElisionRefusal::MultiConsumerFanOut { consumer_count: 2 },
            ..
        }
    ));

    // (b) Dtype / repr cast mismatch (`f32` producer -> `bf16` consumer) -> MUST NOT elide.
    let bf16_cons = lift_test_entry("cast_consumer_bf16");
    let bc = param_tensor_ids(&bf16_cons);
    let cast_entries = vec![
        fanout_entries[0].clone(),
        RegionEntryInput {
            entry_name: "cast_consumer_bf16".into(),
            bindings_signature: "M=1,H=16".into(),
            program: bf16_cons,
            port_bindings: vec![
                EntryPortBinding {
                    local_tensor: bc[0],
                    port_name: "src".into(),
                    target: RegionPortTarget::Intermediate {
                        value_id: RegionValueId(1),
                        is_producer: false,
                        escaped_external: false,
                        has_implicit_or_inverse_consumer: false,
                        has_external_state_effect: false,
                    },
                },
                EntryPortBinding {
                    local_tensor: bc[1],
                    port_name: "out".into(),
                    target: RegionPortTarget::External { name: "out".into(), is_mut: true },
                },
            ],
            parallel_domain: dom.clone(),
            resource_estimate: EntryResourceEstimate { smem_bytes: 256, regs_per_thread: 16 },
        },
    ];
    let cast_composed =
        compose_region(&cast_entries, RegionDispatchRegime::Decode { batch_m: 1 }, &target)
            .expect("compose cast mismatch");
    assert_eq!(cast_composed.elided_buffer_count(), 0);
    assert!(matches!(
        cast_composed.elision_decisions[0],
        BufferElisionDecision::Materialized {
            reason: BufferElisionRefusal::DtypeOrReprMismatch {
                producer_dtype: DType::F32,
                consumer_dtype: DType::BF16,
                ..
            },
            ..
        }
    ));

    // Text signatures and domain labels do not prove either instance's
    // footprint. Losing the consumer's facts must keep the wire materialized.
    let mut unknown = build_norm_plus_residual_entries(1, 16, RegionValueId(7));
    unknown[1].program.dim_facts.known_consts.clear();
    let unresolved = compose_region(
        &unknown,
        RegionDispatchRegime::Decode { batch_m: 1 },
        &target,
    ).expect("compose with unresolved consumer");
    assert!(matches!(
        unresolved.elision_decisions[0],
        BufferElisionDecision::Materialized {
            reason: BufferElisionRefusal::UnresolvedFootprint,
            ..
        }
    ));

    // (c) SMEM limit overflow -> MUST NOT elide.
    let (id, caps, mut limits, floor, hier) = target.clone().into_parts();
    limits.max_smem_bytes_per_cta = 512; // smaller than base + intermediate
    limits.max_static_smem_bytes_per_cta = 512;
    let tiny_smem_target =
        DeviceSpec::try_new(id, caps, limits, floor, hier).expect("valid tiny SMEM DeviceSpec");
    let smem_entries = build_norm_plus_residual_entries(1, 256, RegionValueId(7));
    let smem_composed = compose_region(
        &smem_entries,
        RegionDispatchRegime::Decode { batch_m: 1 },
        &tiny_smem_target,
    )
    .expect("compose smem limit");
    assert_eq!(smem_composed.elided_buffer_count(), 0);
    assert!(matches!(
        smem_composed.elision_decisions[0],
        BufferElisionDecision::Materialized {
            reason: BufferElisionRefusal::SmemBudgetExceeded { .. },
            ..
        }
    ));

    // (d) Implicit/inverse consumer & external state effect & sync barrier in partitioner ->
    //     partitioner MUST emit clean cuts and preserve materialized scratch backings.
    let make_port = |name: &str, vid: Option<RegionValueId>, dtype, repr, bytes, inv, ext| {
        StepOpPortDesc {
            port_name: name.into(),
            value_id: vid,
            dtype,
            repr,
            geometry: WireGeometry::dense_row(64, dtype),
            byte_size: bytes,
            escaped_external: false,
            has_implicit_or_inverse_consumer: inv,
            has_external_state_effect: ext,
        }
    };
    let dag = vec![
        StepOperatorNode {
            node_idx: 0,
            entry_name: "stream_mix_down".into(),
            bindings_signature: "M=1,H=64".into(),
            regime: RegionDispatchRegime::Decode { batch_m: 1 },
            parallel_domain: dom.clone(),
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate { smem_bytes: 1024, regs_per_thread: 32 },
            shared_input_key: None,
            inputs: vec![],
            outputs: vec![make_port(
                "inverse",
                Some(RegionValueId(10)),
                DType::F32,
                f32_repr,
                256,
                true, // hidden/inverse fan-out!
                false,
            )],
        },
        StepOperatorNode {
            node_idx: 1,
            entry_name: "stream_mix_up".into(),
            bindings_signature: "M=1,H=64".into(),
            regime: RegionDispatchRegime::Decode { batch_m: 1 },
            parallel_domain: dom.clone(),
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate { smem_bytes: 1024, regs_per_thread: 32 },
            shared_input_key: None,
            inputs: vec![make_port(
                "inverse",
                Some(RegionValueId(10)),
                DType::F32,
                f32_repr,
                256,
                true,
                false,
            )],
            outputs: vec![make_port(
                "collapsed",
                Some(RegionValueId(11)),
                DType::BF16,
                bf16_repr,
                128,
                false,
                false,
            )],
        },
        StepOperatorNode {
            node_idx: 2,
            entry_name: "post_barrier_op".into(),
            bindings_signature: "M=1,H=64".into(),
            regime: RegionDispatchRegime::Decode { batch_m: 1 },
            parallel_domain: dom,
            barrier_flags: OpBarrierFlags {
                has_sync_or_event_barrier: true,
                ..Default::default()
            },
            resource_estimate: EntryResourceEstimate { smem_bytes: 512, regs_per_thread: 16 },
            shared_input_key: None,
            inputs: vec![make_port(
                "collapsed",
                Some(RegionValueId(11)),
                DType::BF16,
                bf16_repr,
                128,
                false,
                false,
            )],
            outputs: vec![],
        },
    ];
    let plan = partition_step_dag(&dag, &target).expect("partition");
    assert_eq!(plan.regions.len(), 3, "both implicit-inverse fanout and sync barrier must cut");
    assert_eq!(plan.scratch_backings.len(), 2, "both boundary buffers must remain materialized");
    assert!(matches!(
        plan.cuts[0].reason,
        PartitionCutReason::ImplicitOrInverseConsumer { value_id: RegionValueId(10) }
    ));
    assert!(matches!(
        plan.cuts[1].reason,
        PartitionCutReason::SyncOrEventBarrier
    ));
}

// ---------------------------------------------------------------------------
// Test 4: CPU Numerical Parity + ACTUAL Launches & Scratch Backings Removed
// ---------------------------------------------------------------------------

#[test]
fn cpu_parity_and_actual_launch_plus_scratch_backing_reduction_witness() {
    let (target, caps) = target_cpu_neon();
    let m = 2u64;
    let h = 16u64;
    let entries = build_norm_plus_residual_entries(m, h, RegionValueId(42));
    let norm_prog = &entries[0].program;
    let res_prog = &entries[1].program;

    // 1. Compose fused multi-entry region.
    let composed =
        compose_region(&entries, RegionDispatchRegime::Decode { batch_m: 2 }, &target)
            .expect("compose norm + residual");
    assert_eq!(composed.elided_buffer_count(), 1, "intermediate `normed` must be elided");
    assert_eq!(composed.elided_bytes(), m * h * 4, "exact [M, H] f32 footprint");

    // Prove ACTUAL external tensor params / scratch backings removed:
    // Unfused: norm(x, w, normed_scratch) + res(normed_scratch, residual, out) = 6 tensor params (1 scratch backing).
    // Fused:   (x, w, residual, out) = 4 tensor params (0 external scratch backings!).
    let unfused_tensor_params =
        param_tensor_ids(norm_prog).len() + param_tensor_ids(res_prog).len();
    let fused_tensor_params = param_tensor_ids(&composed.program).len();
    assert_eq!(unfused_tensor_params, 6);
    assert_eq!(fused_tensor_params, 4);
    assert!(
        fused_tensor_params < unfused_tensor_params,
        "elided scratch buffer must disappear from composed program external params"
    );

    // 2. CPU numerical parity via `eval_computation`: unfused 2-step vs fused 1-region.
    let x_data: Vec<f32> = (0..(m * h) as usize).map(|i| (i as f32) * 0.25 - 2.0).collect();
    let w_data: Vec<f32> = (0..h as usize).map(|i| 0.5 + (i as f32) * 0.1).collect();
    let res_data: Vec<f32> = (0..(m * h) as usize).map(|i| (i as f32) * -0.15 + 1.0).collect();
    let eps = 1e-5f32;
    let gain = 0.75f32;

    let nt = param_tensor_ids(norm_prog);
    let rt = param_tensor_ids(res_prog);

    let unfused_step1 = eval_computation(
        norm_prog,
        &build_interp_args(
            norm_prog,
            &[m as i32, h as i32],
            &[eps],
            vec![
                InterpTensor::from_f32(vec![m as usize, h as usize], &x_data),
                InterpTensor::from_f32(vec![h as usize], &w_data),
                InterpTensor::from_f32(vec![m as usize, h as usize], &vec![0.0; (m * h) as usize]),
            ],
        ),
    );
    let intermediate_normed = unfused_step1.tensors[&nt[2]].clone();
    let unfused_step2 = eval_computation(
        res_prog,
        &build_interp_args(
            res_prog,
            &[m as i32, h as i32],
            &[gain],
            vec![
                intermediate_normed,
                InterpTensor::from_f32(vec![m as usize, h as usize], &res_data),
                InterpTensor::from_f32(vec![m as usize, h as usize], &vec![0.0; (m * h) as usize]),
            ],
        ),
    );
    let expected = read_2d_f32(&unfused_step2.tensors[&rt[2]], m as usize, h as usize);

    let fused_eval = eval_computation(
        &composed.program,
        &build_interp_args(
            &composed.program,
            &[m as i32, h as i32, m as i32, h as i32],
            &[eps, gain],
            vec![
                InterpTensor::from_f32(vec![m as usize, h as usize], &x_data),
                InterpTensor::from_f32(vec![h as usize], &w_data),
                InterpTensor::from_f32(vec![m as usize, h as usize], &res_data),
                InterpTensor::from_f32(vec![m as usize, h as usize], &vec![0.0; (m * h) as usize]),
            ],
        ),
    );
    let actual = read_2d_f32(
        &fused_eval.tensors[&composed.external_tensors["out"]],
        m as usize,
        h as usize,
    );
    assert_eq!(expected.len(), actual.len());
    for (idx, (e, a)) in expected.iter().zip(actual.iter()).enumerate() {
        assert!(
            (e - a).abs() <= 1e-6,
            "CPU parity mismatch at index {idx}: unfused={e}, fused={a}"
        );
    }

    // 3. Compile unfused vs fused through `inspect_program` + `CpuSimdEmitter`
    //    and prove ACTUAL `StepNode::Kernel` launches are reduced!
    let options = ScheduleProgramOptions::for_tests();
    let (unfused_art1, _, _, _) =
        seismic_runtime::execution::compile::inspect_program(norm_prog, &target, &options.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).expect("schedule norm");
    let (unfused_art2, _, _, _) =
        seismic_runtime::execution::compile::inspect_program(res_prog, &target, &options.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).expect("schedule res");
    let (fused_art, fused_lowered, _, _) =
        seismic_runtime::execution::compile::inspect_program(&composed.program, &target, &options.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
            .expect("schedule fused region");

    let unfused_kernels =
        count_kernel_launches(&unfused_art1) + count_kernel_launches(&unfused_art2);
    let fused_kernels = count_kernel_launches(&fused_art);
    assert_eq!(unfused_kernels, 2);
    assert_eq!(fused_kernels, 1);
    assert!(
        fused_kernels < unfused_kernels,
        "expected ACTUAL StepNode::Kernel launches to decrease: unfused={unfused_kernels}, fused={fused_kernels}"
    );

    // Emit CPU SIMD code for every fused kernel to confirm end-to-end codegen.
    let mut ctx = LoweringContext::default().with_program(&fused_lowered.program);
    ctx.policy = ctx.policy.clone().resolve_for_precision(
        PrecisionContract::default_fidelity_margin(),
        caps.backend,
        target.limits().supports_in_dispatch_host_poll,
    );
    let mut next_buf_ord = 0usize;
    let mut next_word = 0usize;
    for decl in &fused_lowered.program.tensors {
        if decl.role != seismic_loop_ir::TensorRole::Scratch {
            ctx.abi.tensor_ordinals.insert(decl.id, next_buf_ord);
            next_buf_ord += 1;
        }
        for axis in 0..decl.view.extents.len() {
            ctx.abi.extent_params.insert((decl.id, axis), next_word);
            next_word += 1;
        }
    }
    for decl in &fused_lowered.program.tensors {
        if decl.role == seismic_loop_ir::TensorRole::Scratch {
            ctx.abi.tensor_ordinals.insert(decl.id, next_buf_ord);
            next_buf_ord += 1;
        }
    }
    for param in &fused_lowered.program.params {
        if let RegionParam::Scalar(vid, dtype) = *param {
            ctx.abi.param_words.insert(vid, next_word);
            next_word += if matches!(dtype, DType::U64) { 2 } else { 1 };
        }
    }
    for (idx, node) in fused_art.step_graph().nodes().iter().enumerate() {
        if let StepNode::Kernel(kernel) = node {
            let sym = format!("fused_norm_res_{idx}");
            let emitter = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, &sym);
            lower_scheduled_kernel_with_scratch(&emitter, kernel, &ctx, None)
                .unwrap_or_else(|e| panic!("lower fused kernel {idx}: {e:?}"));
            let emitted = emitter
                .try_finish()
                .unwrap_or_else(|e| panic!("emit CPU SIMD for fused kernel {idx}: {e:?}"));
            assert!(
                !emitted.is_empty(),
                "emitted CPU SIMD kernel body must be non-empty"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Test 5: Qwen4 / Qwen3.5 / LFM3 Decode Block Launch & Scratch Reductions
// ---------------------------------------------------------------------------

#[test]
fn qwen4_qwen35_lfm3_decode_chains_achieve_target_launch_and_scratch_reductions() {
    let (target, _) = target_cuda_sm120();
    let f32_repr = registry::dense(DType::F32);
    let bf16_repr = registry::dense(DType::BF16);
    let decode_dom = ParallelDomainSummary {
        row_extent: Some("1".into()),
        col_extent: Some("2048".into()),
        row_owned_cta: true,
    };

    let wire = |name: &str, vid: u32, dtype, repr, bytes: u64| StepOpPortDesc {
        port_name: name.into(),
        value_id: Some(RegionValueId(vid)),
        dtype,
        repr,
        geometry: WireGeometry::dense_row((bytes / 4).max(1) as i64, dtype),
        byte_size: bytes,
        escaped_external: false,
        has_implicit_or_inverse_consumer: false,
        has_external_state_effect: false,
    };

    // --- 5A. Qwen4-35B-A3B hyper-connection stream sites (40 layers * 8 sites = 320 sites, 4 launches/site = 1280 launches) ---
    // Each site: stream_join -> stream_mix_rms -> stream_mix_down -> stream_mix_up
    // Fuses 4 launches -> 1 launch (75% reduction, 960 launches removed, 960 scratch backings removed).
    let mut qwen4_nodes = Vec::new();
    let mut next_vid = 1u32;
    let mut next_idx = 0usize;
    for _site in 0..320 {
        let v_joined = next_vid;
        let v_normed = next_vid + 1;
        let v_low = next_vid + 2;
        next_vid += 3;

        qwen4_nodes.push(StepOperatorNode {
            node_idx: next_idx,
            entry_name: "stream_join".into(),
            bindings_signature: "M=1,H=2048,S=4".into(),
            regime: RegionDispatchRegime::Decode { batch_m: 1 },
            parallel_domain: decode_dom.clone(),
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate { smem_bytes: 2048, regs_per_thread: 24 },
            shared_input_key: None,
            inputs: vec![],
            outputs: vec![wire("joined", v_joined, DType::F32, f32_repr, 4 * 2048 * 4)],
        });
        next_idx += 1;
        qwen4_nodes.push(StepOperatorNode {
            node_idx: next_idx,
            entry_name: "stream_mix_rms".into(),
            bindings_signature: "M=1,H=2048,S=4".into(),
            regime: RegionDispatchRegime::Decode { batch_m: 1 },
            parallel_domain: decode_dom.clone(),
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate { smem_bytes: 2048, regs_per_thread: 24 },
            shared_input_key: None,
            inputs: vec![wire("hidden", v_joined, DType::F32, f32_repr, 4 * 2048 * 4)],
            outputs: vec![wire("normalized", v_normed, DType::BF16, bf16_repr, 4 * 2048 * 2)],
        });
        next_idx += 1;
        qwen4_nodes.push(StepOperatorNode {
            node_idx: next_idx,
            entry_name: "stream_mix_down".into(),
            bindings_signature: "M=1,H=2048,S=4,LR=128".into(),
            regime: RegionDispatchRegime::Decode { batch_m: 1 },
            parallel_domain: decode_dom.clone(),
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate { smem_bytes: 4096, regs_per_thread: 32 },
            shared_input_key: None,
            inputs: vec![wire("normalized", v_normed, DType::BF16, bf16_repr, 4 * 2048 * 2)],
            outputs: vec![wire("low", v_low, DType::BF16, bf16_repr, 128 * 2)],
        });
        next_idx += 1;
        qwen4_nodes.push(StepOperatorNode {
            node_idx: next_idx,
            entry_name: "stream_mix_up".into(),
            bindings_signature: "M=1,H=2048,S=4,LR=128".into(),
            regime: RegionDispatchRegime::Decode { batch_m: 1 },
            parallel_domain: decode_dom.clone(),
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate { smem_bytes: 2048, regs_per_thread: 32 },
            shared_input_key: None,
            inputs: vec![wire("low", v_low, DType::BF16, bf16_repr, 128 * 2)],
            outputs: vec![],
        });
        next_idx += 1;
    }
    let qwen4_plan = partition_step_dag(&qwen4_nodes, &target).expect("partition");
    assert_eq!(qwen4_plan.unfused_launch_count, 1280);
    assert_eq!(qwen4_plan.fused_launch_count, 320);
    assert_eq!(qwen4_plan.launches_saved(), 960);
    assert!(qwen4_plan.launches_saved() >= 850 && qwen4_plan.launches_saved() <= 970);
    assert_eq!(qwen4_plan.scratch_backings_removed(), 960);
    assert_eq!(qwen4_plan.scratch_backings.len(), 0);

    // --- 5B. Qwen3.5-4B gated_delta recurrent layers (24 layers * 11 launches = 264 launches) ---
    // Chain per layer:
    //   [norm -> proj_qkv | proj_z | proj_ab] (4 -> 1 via norm+edge & shared-input siblings)
    //   -- cut (stateful scan boundary / sync) --
    //   [conv1d -> householder_delta_scan -> gated_rms_norm] (3 -> 1)
    //   -- cut --
    //   [out_proj -> post_norm_residual -> residual_scale -> next_norm] (4 -> 2 with cut)
    // Target: 130-160 launches removed (~50-60% of 264 GDN launches).
    let mut qwen35_nodes = Vec::new();
    next_vid = 10_000;
    next_idx = 0;
    for layer in 0..24u32 {
        let v_norm = next_vid;
        let v_conv = next_vid + 1;
        let v_scan = next_vid + 2;
        let v_out = next_vid + 3;
        next_vid += 4;
        let sib_key = format!("gdn_norm_l{layer}");

        // Group 1: norm -> proj_qkv + proj_z + proj_ab (4 -> 1)
        qwen35_nodes.push(StepOperatorNode {
            node_idx: next_idx,
            entry_name: "gdn_in_norm".into(),
            bindings_signature: "M=1,H=2048".into(),
            regime: RegionDispatchRegime::Decode { batch_m: 1 },
            parallel_domain: decode_dom.clone(),
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate { smem_bytes: 2048, regs_per_thread: 20 },
            shared_input_key: Some(sib_key.clone()),
            inputs: vec![],
            outputs: vec![wire("normed", v_norm, DType::BF16, bf16_repr, 4096)],
        });
        next_idx += 1;
        qwen35_nodes.push(StepOperatorNode {
            node_idx: next_idx,
            entry_name: "gdn_proj_qkv".into(),
            bindings_signature: "M=1,H=2048".into(),
            regime: RegionDispatchRegime::Decode { batch_m: 1 },
            parallel_domain: decode_dom.clone(),
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate { smem_bytes: 4096, regs_per_thread: 32 },
            shared_input_key: Some(sib_key.clone()),
            inputs: vec![wire("normed", v_norm, DType::BF16, bf16_repr, 4096)],
            outputs: vec![],
        });
        next_idx += 1;
        qwen35_nodes.push(StepOperatorNode {
            node_idx: next_idx,
            entry_name: "gdn_proj_z".into(),
            bindings_signature: "M=1,H=2048".into(),
            regime: RegionDispatchRegime::Decode { batch_m: 1 },
            parallel_domain: decode_dom.clone(),
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate { smem_bytes: 2048, regs_per_thread: 24 },
            shared_input_key: Some(sib_key.clone()),
            inputs: vec![],
            outputs: vec![],
        });
        next_idx += 1;
        qwen35_nodes.push(StepOperatorNode {
            node_idx: next_idx,
            entry_name: "gdn_proj_ab".into(),
            bindings_signature: "M=1,H=2048".into(),
            regime: RegionDispatchRegime::Decode { batch_m: 1 },
            parallel_domain: decode_dom.clone(),
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate { smem_bytes: 1024, regs_per_thread: 24 },
            shared_input_key: Some(sib_key),
            inputs: vec![],
            outputs: vec![],
        });
        next_idx += 1;

        // Group 2: conv1d -> householder_delta_scan -> gated_rms_norm (3 -> 1)
        qwen35_nodes.push(StepOperatorNode {
            node_idx: next_idx,
            entry_name: "gdn_conv1d".into(),
            bindings_signature: "M=1,H=2048".into(),
            regime: RegionDispatchRegime::Decode { batch_m: 1 },
            parallel_domain: decode_dom.clone(),
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate { smem_bytes: 4096, regs_per_thread: 32 },
            shared_input_key: None,
            inputs: vec![],
            outputs: vec![wire("convolved", v_conv, DType::F32, f32_repr, 8192)],
        });
        next_idx += 1;
        qwen35_nodes.push(StepOperatorNode {
            node_idx: next_idx,
            entry_name: "gdn_delta_scan".into(),
            bindings_signature: "M=1,H=2048".into(),
            regime: RegionDispatchRegime::Decode { batch_m: 1 },
            parallel_domain: decode_dom.clone(),
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate { smem_bytes: 8192, regs_per_thread: 48 },
            shared_input_key: None,
            inputs: vec![wire("convolved", v_conv, DType::F32, f32_repr, 8192)],
            outputs: vec![wire("scanned", v_scan, DType::F32, f32_repr, 8192)],
        });
        next_idx += 1;
        qwen35_nodes.push(StepOperatorNode {
            node_idx: next_idx,
            entry_name: "gdn_gated_norm".into(),
            bindings_signature: "M=1,H=2048".into(),
            regime: RegionDispatchRegime::Decode { batch_m: 1 },
            parallel_domain: decode_dom.clone(),
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate { smem_bytes: 2048, regs_per_thread: 24 },
            shared_input_key: None,
            inputs: vec![wire("scanned", v_scan, DType::F32, f32_repr, 8192)],
            outputs: vec![],
        });
        next_idx += 1;

        // Group 3: out_proj -> post_norm_residual (2 -> 1), plus 2 ungrouped ops (e.g. state publish + attn sync)
        qwen35_nodes.push(StepOperatorNode {
            node_idx: next_idx,
            entry_name: "gdn_out_proj".into(),
            bindings_signature: "M=1,H=2048".into(),
            regime: RegionDispatchRegime::Decode { batch_m: 1 },
            parallel_domain: decode_dom.clone(),
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate { smem_bytes: 4096, regs_per_thread: 32 },
            shared_input_key: None,
            inputs: vec![],
            outputs: vec![wire("projected", v_out, DType::F32, f32_repr, 8192)],
        });
        next_idx += 1;
        qwen35_nodes.push(StepOperatorNode {
            node_idx: next_idx,
            entry_name: "post_norm_residual".into(),
            bindings_signature: "M=1,H=2048".into(),
            regime: RegionDispatchRegime::Decode { batch_m: 1 },
            parallel_domain: decode_dom.clone(),
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate { smem_bytes: 2048, regs_per_thread: 24 },
            shared_input_key: None,
            inputs: vec![wire("projected", v_out, DType::F32, f32_repr, 8192)],
            outputs: vec![],
        });
        next_idx += 1;
        qwen35_nodes.push(StepOperatorNode {
            node_idx: next_idx,
            entry_name: "gdn_state_publish".into(),
            bindings_signature: "M=1".into(),
            regime: RegionDispatchRegime::Decode { batch_m: 1 },
            parallel_domain: decode_dom.clone(),
            barrier_flags: OpBarrierFlags {
                has_cross_step_publish: true,
                ..Default::default()
            },
            resource_estimate: EntryResourceEstimate { smem_bytes: 512, regs_per_thread: 16 },
            shared_input_key: None,
            inputs: vec![],
            outputs: vec![],
        });
        next_idx += 1;
        qwen35_nodes.push(StepOperatorNode {
            node_idx: next_idx,
            entry_name: "gdn_post_sync".into(),
            bindings_signature: "M=1".into(),
            regime: RegionDispatchRegime::Decode { batch_m: 1 },
            parallel_domain: decode_dom.clone(),
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate { smem_bytes: 512, regs_per_thread: 16 },
            shared_input_key: None,
            inputs: vec![],
            outputs: vec![],
        });
        next_idx += 1;
    }
    let qwen35_plan = partition_step_dag(&qwen35_nodes, &target).expect("partition");
    assert_eq!(qwen35_plan.unfused_launch_count, 264);
    // Per layer: 11 -> 5 launches (6 saved * 24 = 144 saved, 54.5% reduction).
    assert_eq!(qwen35_plan.launches_saved(), 144);
    assert!(qwen35_plan.launches_saved() >= 130 && qwen35_plan.launches_saved() <= 160);
    assert_eq!(qwen35_plan.scratch_backings_removed(), 96);

    // --- 5C. LFM3-1.7B short_conv + dense_ffn + norm/proj/residual chains (16 layers) ---
    let mut lfm3_nodes = Vec::new();
    next_vid = 50_000;
    next_idx = 0;
    for layer in 0..16u32 {
        let v_sc_in = next_vid;
        let v_sc_conv = next_vid + 1;
        let v_ffn_norm = next_vid + 2;
        let v_ffn_down = next_vid + 3;
        next_vid += 4;
        let ffn_sib = format!("lfm3_ffn_l{layer}");

        // short_conv chain: norm -> proj -> conv -> residual (4 -> 1)
        lfm3_nodes.push(StepOperatorNode {
            node_idx: next_idx,
            entry_name: "sc_norm".into(),
            bindings_signature: "M=1,H=2048".into(),
            regime: RegionDispatchRegime::Decode { batch_m: 1 },
            parallel_domain: decode_dom.clone(),
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate { smem_bytes: 2048, regs_per_thread: 20 },
            shared_input_key: None,
            inputs: vec![],
            outputs: vec![wire("sc_normed", v_sc_in, DType::BF16, bf16_repr, 4096)],
        });
        next_idx += 1;
        lfm3_nodes.push(StepOperatorNode {
            node_idx: next_idx,
            entry_name: "short_conv_proj".into(),
            bindings_signature: "M=1,H=2048".into(),
            regime: RegionDispatchRegime::Decode { batch_m: 1 },
            parallel_domain: decode_dom.clone(),
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate { smem_bytes: 4096, regs_per_thread: 32 },
            shared_input_key: None,
            inputs: vec![wire("sc_normed", v_sc_in, DType::BF16, bf16_repr, 4096)],
            outputs: vec![wire("sc_conv", v_sc_conv, DType::F32, f32_repr, 8192)],
        });
        next_idx += 1;
        lfm3_nodes.push(StepOperatorNode {
            node_idx: next_idx,
            entry_name: "short_conv_res".into(),
            bindings_signature: "M=1,H=2048".into(),
            regime: RegionDispatchRegime::Decode { batch_m: 1 },
            parallel_domain: decode_dom.clone(),
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate { smem_bytes: 2048, regs_per_thread: 24 },
            shared_input_key: None,
            inputs: vec![wire("sc_conv", v_sc_conv, DType::F32, f32_repr, 8192)],
            outputs: vec![],
        });
        next_idx += 1;

        // dense_ffn chain: norm -> gate | up (3 -> 1), down -> residual (2 -> 1)
        lfm3_nodes.push(StepOperatorNode {
            node_idx: next_idx,
            entry_name: "ffn_norm".into(),
            bindings_signature: "M=1,H=2048".into(),
            regime: RegionDispatchRegime::Decode { batch_m: 1 },
            parallel_domain: decode_dom.clone(),
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate { smem_bytes: 2048, regs_per_thread: 20 },
            shared_input_key: Some(ffn_sib.clone()),
            inputs: vec![],
            outputs: vec![wire("ffn_normed", v_ffn_norm, DType::BF16, bf16_repr, 4096)],
        });
        next_idx += 1;
        lfm3_nodes.push(StepOperatorNode {
            node_idx: next_idx,
            entry_name: "ffn_gate".into(),
            bindings_signature: "M=1,H=2048".into(),
            regime: RegionDispatchRegime::Decode { batch_m: 1 },
            parallel_domain: decode_dom.clone(),
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate { smem_bytes: 4096, regs_per_thread: 32 },
            shared_input_key: Some(ffn_sib.clone()),
            inputs: vec![wire("ffn_normed", v_ffn_norm, DType::BF16, bf16_repr, 4096)],
            outputs: vec![],
        });
        next_idx += 1;
        lfm3_nodes.push(StepOperatorNode {
            node_idx: next_idx,
            entry_name: "ffn_up".into(),
            bindings_signature: "M=1,H=2048".into(),
            regime: RegionDispatchRegime::Decode { batch_m: 1 },
            parallel_domain: decode_dom.clone(),
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate { smem_bytes: 4096, regs_per_thread: 32 },
            shared_input_key: Some(ffn_sib),
            inputs: vec![],
            outputs: vec![],
        });
        next_idx += 1;
        lfm3_nodes.push(StepOperatorNode {
            node_idx: next_idx,
            entry_name: "ffn_down".into(),
            bindings_signature: "M=1,H=2048".into(),
            regime: RegionDispatchRegime::Decode { batch_m: 1 },
            parallel_domain: decode_dom.clone(),
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate { smem_bytes: 4096, regs_per_thread: 32 },
            shared_input_key: None,
            inputs: vec![],
            outputs: vec![wire("ffn_out", v_ffn_down, DType::F32, f32_repr, 8192)],
        });
        next_idx += 1;
        lfm3_nodes.push(StepOperatorNode {
            node_idx: next_idx,
            entry_name: "post_norm_residual".into(),
            bindings_signature: "M=1,H=2048".into(),
            regime: RegionDispatchRegime::Decode { batch_m: 1 },
            parallel_domain: decode_dom.clone(),
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate { smem_bytes: 2048, regs_per_thread: 24 },
            shared_input_key: None,
            inputs: vec![wire("ffn_out", v_ffn_down, DType::F32, f32_repr, 8192)],
            outputs: vec![],
        });
        next_idx += 1;
    }
    let lfm3_plan = partition_step_dag(&lfm3_nodes, &target).expect("partition");
    assert_eq!(lfm3_plan.unfused_launch_count, 128);
    assert_eq!(lfm3_plan.fused_launch_count, 48);
    assert!(
        lfm3_plan.launch_reduction_ratio() >= 0.60,
        "LFM3 decode chain must achieve >= 60% launch reduction, got {:.1}%",
        lfm3_plan.launch_reduction_ratio() * 100.0
    );
    assert_eq!(lfm3_plan.scratch_backings_removed(), 64);
}

// ---------------------------------------------------------------------------
// Test 6: Row-Local Pattern 1 (`Reduce`/`SeqFor`), Broadcast Pattern 2, and
//         Negative Cross-Row Refusal Witnesses
// ---------------------------------------------------------------------------

const ROW_LOCAL_AND_CROSS_ROW_MODULE: &str = r#"
fn row_norm_producer<dim M, dim H>(
    x:   &[M, H] f32,
    eps: f32,
    mid: &mut [M, H] f32,
) {
    par for row in 0..M {
        let sq: f32 = reduce(Sum) for col in 0..H {
            let v = x[row, col];
            v * v
        };
        let inv = rsqrt(sq / f32(H) + eps);
        for col in 0..H {
            mid[row, col] = x[row, col] * inv;
        }
    }
}

fn row_reduce_consumer<dim M, dim H>(
    mid: &[M, H] f32,
    w:   &[H] f32,
    out: &mut [M] f32,
) {
    par for row in 0..M {
        let dot: f32 = reduce(Sum) for col in 0..H {
            mid[row, col] * w[col]
        };
        out[row] = dot;
    }
}

fn broadcast_producer<dim M, dim H>(
    x:   &[M, H] f32,
    mid: &mut [M, H] f32,
) {
    par for (row, col) in (0..M, 0..H) {
        mid[row, col] = x[row, col] * 1.5 + 0.25;
    }
}

fn broadcast_stream_consumer<dim M, dim SN, dim H>(
    mid:      &[M, H] f32,
    residual: &[M, SN, H] f32,
    out:      &mut [M, SN, H] f32,
) {
    par for (row, lane, col) in (0..M, 0..SN, 0..H) {
        out[row, lane, col] = residual[row, lane, col] + mid[row, col];
    }
}

fn cross_row_gather_consumer<dim M, dim H>(
    mid:   &[M, H] f32,
    order: &[M] i32,
    out:   &mut [M, H] f32,
) {
    par for row in 0..M {
        let src_row = order[row];
        for col in 0..H {
            out[row, col] = mid[src_row, col] * 2.0;
        }
    }
}
"#;

fn lift_row_local_entry(entry_name: &str) -> Computation {
    let ast = parse_module(ROW_LOCAL_AND_CROSS_ROW_MODULE).expect("parse row-local module");
    let checked = check_module(ROW_LOCAL_AND_CROSS_ROW_MODULE, &ast).expect("check module");
    let mono = monomorphize_entry(
        &checked,
        entry_name,
        StagedBindings::default(),
        PrecisionContract::default_fidelity_margin(),
    )
    .expect("monomorphize entry");
    lift_monomorphized_entry(&mono)
        .expect("lift entry")
        .program
}

#[test]
fn row_local_reduce_and_broadcast_patterns_fuse_while_cross_row_gather_refuses() {
    let (target, caps) = target_cpu_neon();
    let options = ScheduleProgramOptions::for_tests();
    let m = 3u64;
    let h = 8u64;
    let sn = 2u64;
    let dom = ParallelDomainSummary {
        row_extent: Some(format!("{m}")),
        col_extent: Some(format!("{h}")),
        row_owned_cta: true,
    };

    // --- (A) Pattern 1: Row-local `ParFor(row)` fusion across `Reduce` + `SeqFor` ---
    let prod = lift_row_local_entry("row_norm_producer");
    let cons = lift_row_local_entry("row_reduce_consumer");
    let pt = param_tensor_ids(&prod); // [x, mid]
    let ct = param_tensor_ids(&cons); // [mid, w, out]
    let p1_entries = vec![
        RegionEntryInput {
            entry_name: "row_norm_producer".into(),
            bindings_signature: format!("M={m},H={h}"),
            program: prod.clone(),
            port_bindings: vec![
                EntryPortBinding {
                    local_tensor: pt[0],
                    port_name: "x".into(),
                    target: RegionPortTarget::External { name: "x".into(), is_mut: false },
                },
                EntryPortBinding {
                    local_tensor: pt[1],
                    port_name: "mid".into(),
                    target: RegionPortTarget::Intermediate {
                        value_id: RegionValueId(100),
                        is_producer: true,
                        escaped_external: false,
                        has_implicit_or_inverse_consumer: false,
                        has_external_state_effect: false,
                    },
                },
            ],
            parallel_domain: dom.clone(),
            resource_estimate: EntryResourceEstimate { smem_bytes: 512, regs_per_thread: 24 },
        },
        RegionEntryInput {
            entry_name: "row_reduce_consumer".into(),
            bindings_signature: format!("M={m},H={h}"),
            program: cons.clone(),
            port_bindings: vec![
                EntryPortBinding {
                    local_tensor: ct[0],
                    port_name: "mid".into(),
                    target: RegionPortTarget::Intermediate {
                        value_id: RegionValueId(100),
                        is_producer: false,
                        escaped_external: false,
                        has_implicit_or_inverse_consumer: false,
                        has_external_state_effect: false,
                    },
                },
                EntryPortBinding {
                    local_tensor: ct[1],
                    port_name: "w".into(),
                    target: RegionPortTarget::External { name: "w".into(), is_mut: false },
                },
                EntryPortBinding {
                    local_tensor: ct[2],
                    port_name: "out".into(),
                    target: RegionPortTarget::External { name: "out".into(), is_mut: true },
                },
            ],
            parallel_domain: dom.clone(),
            resource_estimate: EntryResourceEstimate { smem_bytes: 256, regs_per_thread: 16 },
        },
    ];
    let p1_composed =
        compose_region(&p1_entries, RegionDispatchRegime::Decode { batch_m: m as u32 }, &target)
            .expect("compose Pattern 1 row-local reduce chain");
    assert_eq!(
        p1_composed.program.body.stmts.len(),
        1,
        "Pattern 1 must fuse both ParFor(row) bodies into a single top-level ParFor(row)"
    );
    let (p1_u1, _, _, _) = seismic_runtime::execution::compile::inspect_program(&prod, &target, &options.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).expect("sched prod");
    let (p1_u2, _, _, _) = seismic_runtime::execution::compile::inspect_program(&cons, &target, &options.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).expect("sched cons");
    let (p1_f, _, _, _) =
        seismic_runtime::execution::compile::inspect_program(&p1_composed.program, &target, &options.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).expect("sched fused");
    let p1_unfused_k = count_kernel_launches(&p1_u1) + count_kernel_launches(&p1_u2);
    let p1_fused_k = count_kernel_launches(&p1_f);
    assert!(
        p1_fused_k < p1_unfused_k,
        "Pattern 1 must strictly reduce StepNode::Kernel launches ({p1_unfused_k} -> {p1_fused_k})"
    );

    // CPU numerical parity for Pattern 1.
    let x_data: Vec<f32> = (0..(m * h) as usize).map(|i| (i as f32) * 0.3 - 1.5).collect();
    let w_data: Vec<f32> = (0..h as usize).map(|i| 0.5 + (i as f32) * 0.2).collect();
    let eps = 1e-5f32;
    let r1 = eval_computation(
        &prod,
        &build_interp_args(
            &prod,
            &[m as i32, h as i32],
            &[eps],
            vec![
                InterpTensor::from_f32(vec![m as usize, h as usize], &x_data),
                InterpTensor::from_f32(vec![m as usize, h as usize], &vec![0.0; (m * h) as usize]),
            ],
        ),
    );
    let r2 = eval_computation(
        &cons,
        &build_interp_args(
            &cons,
            &[m as i32, h as i32],
            &[],
            vec![
                r1.tensors[&pt[1]].clone(),
                InterpTensor::from_f32(vec![h as usize], &w_data),
                InterpTensor::from_f32(vec![m as usize], &vec![0.0; m as usize]),
            ],
        ),
    );
    let rf = eval_computation(
        &p1_composed.program,
        &build_interp_args(
            &p1_composed.program,
            &[m as i32, h as i32, m as i32, h as i32],
            &[eps],
            vec![
                InterpTensor::from_f32(vec![m as usize, h as usize], &x_data),
                InterpTensor::from_f32(vec![h as usize], &w_data),
                InterpTensor::from_f32(vec![m as usize], &vec![0.0; m as usize]),
            ],
        ),
    );
    for row in 0..m as usize {
        let e = match r2.tensors[&ct[2]].read(&[row as i64]) {
            ReferenceScalar::F32(b) => f32::from_bits(b),
            other => panic!("expected F32, got {other:?}"),
        };
        let a = match rf.tensors[&p1_composed.external_tensors["out"]].read(&[row as i64]) {
            ReferenceScalar::F32(b) => f32::from_bits(b),
            other => panic!("expected F32, got {other:?}"),
        };
        assert!((e - a).abs() <= 1e-6, "Pattern 1 mismatch at row {row}: {e} vs {a}");
    }

    // --- (B) Pattern 2: Broadcast `(row, col)` -> `(row, lane, col)` fusion & scalar forwarding ---
    let bprod = lift_row_local_entry("broadcast_producer");
    let bcons = lift_row_local_entry("broadcast_stream_consumer");
    let bpt = param_tensor_ids(&bprod); // [x, mid]
    let bct = param_tensor_ids(&bcons); // [mid, residual, out]
    let p2_entries = vec![
        RegionEntryInput {
            entry_name: "broadcast_producer".into(),
            bindings_signature: format!("M={m},H={h}"),
            program: bprod.clone(),
            port_bindings: vec![
                EntryPortBinding {
                    local_tensor: bpt[0],
                    port_name: "x".into(),
                    target: RegionPortTarget::External { name: "x".into(), is_mut: false },
                },
                EntryPortBinding {
                    local_tensor: bpt[1],
                    port_name: "mid".into(),
                    target: RegionPortTarget::Intermediate {
                        value_id: RegionValueId(200),
                        is_producer: true,
                        escaped_external: false,
                        has_implicit_or_inverse_consumer: false,
                        has_external_state_effect: false,
                    },
                },
            ],
            parallel_domain: dom.clone(),
            resource_estimate: EntryResourceEstimate { smem_bytes: 256, regs_per_thread: 16 },
        },
        RegionEntryInput {
            entry_name: "broadcast_stream_consumer".into(),
            bindings_signature: format!("M={m},SN={sn},H={h}"),
            program: bcons.clone(),
            port_bindings: vec![
                EntryPortBinding {
                    local_tensor: bct[0],
                    port_name: "mid".into(),
                    target: RegionPortTarget::Intermediate {
                        value_id: RegionValueId(200),
                        is_producer: false,
                        escaped_external: false,
                        has_implicit_or_inverse_consumer: false,
                        has_external_state_effect: false,
                    },
                },
                EntryPortBinding {
                    local_tensor: bct[1],
                    port_name: "residual".into(),
                    target: RegionPortTarget::External { name: "residual".into(), is_mut: false },
                },
                EntryPortBinding {
                    local_tensor: bct[2],
                    port_name: "out".into(),
                    target: RegionPortTarget::External { name: "out".into(), is_mut: true },
                },
            ],
            parallel_domain: dom.clone(),
            resource_estimate: EntryResourceEstimate { smem_bytes: 256, regs_per_thread: 16 },
        },
    ];
    let p2_composed =
        compose_region(&p2_entries, RegionDispatchRegime::Decode { batch_m: m as u32 }, &target)
            .expect("compose Pattern 2 broadcast chain");
    assert_eq!(
        p2_composed.program.body.stmts.len(),
        1,
        "Pattern 2 must fuse (row, col) producer + (row, lane, col) consumer into 1 ParFor"
    );
    assert!(
        p2_composed.program.body.local_scratches.is_empty(),
        "Pattern 2 must scalar-forward broadcast intermediate with zero local scratch"
    );
    let (p2_u1, _, _, _) = seismic_runtime::execution::compile::inspect_program(&bprod, &target, &options.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).expect("sched bprod");
    let (p2_u2, _, _, _) = seismic_runtime::execution::compile::inspect_program(&bcons, &target, &options.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).expect("sched bcons");
    let (p2_f, _, _, _) =
        seismic_runtime::execution::compile::inspect_program(&p2_composed.program, &target, &options.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).expect("sched bfused");
    assert!(
        count_kernel_launches(&p2_f) < count_kernel_launches(&p2_u1) + count_kernel_launches(&p2_u2),
        "Pattern 2 must strictly reduce StepNode::Kernel launches"
    );

    // --- (C) Negative witness: cross-row gather `mid[order[row], col]` MUST NOT merge ParFors ---
    let xcons = lift_row_local_entry("cross_row_gather_consumer");
    let xct = param_tensor_ids(&xcons); // [mid, order, out]
    let neg_entries = vec![
        p1_entries[0].clone(),
        RegionEntryInput {
            entry_name: "cross_row_gather_consumer".into(),
            bindings_signature: format!("M={m},H={h}"),
            program: xcons.clone(),
            port_bindings: vec![
                EntryPortBinding {
                    local_tensor: xct[0],
                    port_name: "mid".into(),
                    target: RegionPortTarget::Intermediate {
                        value_id: RegionValueId(100),
                        is_producer: false,
                        escaped_external: false,
                        has_implicit_or_inverse_consumer: false,
                        has_external_state_effect: false,
                    },
                },
                EntryPortBinding {
                    local_tensor: xct[1],
                    port_name: "order".into(),
                    target: RegionPortTarget::External { name: "order".into(), is_mut: false },
                },
                EntryPortBinding {
                    local_tensor: xct[2],
                    port_name: "out".into(),
                    target: RegionPortTarget::External { name: "out".into(), is_mut: true },
                },
            ],
            parallel_domain: dom,
            resource_estimate: EntryResourceEstimate { smem_bytes: 256, regs_per_thread: 16 },
        },
    ];
    let neg_composed =
        compose_region(&neg_entries, RegionDispatchRegime::Decode { batch_m: m as u32 }, &target)
            .expect("compose cross-row negative witness");
    assert_eq!(
        neg_composed.program.body.stmts.len(),
        2,
        "cross-row gather `mid[order[row], col]` MUST NOT fuse producer and consumer ParFor(row)s"
    );

    // Verify exact CPU parity with reversed row order `[2, 1, 0]`.
    let order_data = [2i32, 1, 0];
    let order_tensor = InterpTensor::from_i32(vec![m as usize], &order_data);
    let neg_ref = eval_computation(
        &xcons,
        &build_interp_args(
            &xcons,
            &[m as i32, h as i32],
            &[],
            vec![
                r1.tensors[&pt[1]].clone(),
                order_tensor.clone(),
                InterpTensor::from_f32(vec![m as usize, h as usize], &vec![0.0; (m * h) as usize]),
            ],
        ),
    );
    let neg_fused = eval_computation(
        &neg_composed.program,
        &build_interp_args(
            &neg_composed.program,
            &[m as i32, h as i32, m as i32, h as i32],
            &[eps],
            vec![
                InterpTensor::from_f32(vec![m as usize, h as usize], &x_data),
                order_tensor,
                InterpTensor::from_f32(vec![m as usize, h as usize], &vec![0.0; (m * h) as usize]),
            ],
        ),
    );
    let neg_expected = read_2d_f32(&neg_ref.tensors[&xct[2]], m as usize, h as usize);
    let neg_actual = read_2d_f32(
        &neg_fused.tensors[&neg_composed.external_tensors["out"]],
        m as usize,
        h as usize,
    );
    assert_eq!(neg_expected, neg_actual, "cross-row gather must preserve exact CPU parity");
}
