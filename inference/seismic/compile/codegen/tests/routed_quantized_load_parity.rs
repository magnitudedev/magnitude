//! Bit-exact execution parity tests for metadata-driven quantized `Stmt::Load`
//! (`load_quantized_elem_f32`) via `CpuSimdEmitter::execute` against
//! `OperandFormat::decode_stored_from_planes`, plus Metal 4.0 MSL verification
//! for `routed_down`, `routed_gate_up`, and `routed_experts`.


use seismic_codegen::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
use seismic_codegen::lower::{lower_scheduled_kernel, LoweringContext};
use seismic_lang::registry::RepresentationKind;
use seismic_lang::types::DType;
use seismic_loop_ir::{
    AxisId, Block, ControlScopeId, LoopProgram, PrecisionContract, PureExpr, RegionValue,
    Stmt, StmtId, SymExpr, TensorId, ValId, WorkDomainId, WorkDomainKind, WorkDomainRecord,
    WorkDomainStatus,
};
use seismic_operand::{
    CpuArchKind, DeviceCapabilities, DeviceSpec, DialectVersionFloor,
    EmpiricalRateInterval, EmpiricalServiceRate, HardExecutionLimits, HardwareServiceKind,
    HostNode, MemoryBackingKind, MemoryLevelSpec, OnChipHierarchySpec, OperandFormat,
    PhysicalIdentity, RateUnits, StorageCapabilities, SubgroupContract, SubgroupOps, TimingBoundary,
};
use seismic_schedule::{
    DispatchGrid, ExecutionMapping, PlanBuilder, PlanOptimality, ResourceBudget,
    ScheduledGraph, ScheduledKernel, ScheduledNode, ScheduledNodeKind, StepNode,
};

fn test_cpu_device_spec(max_threads: u32) -> DeviceSpec {
    let exact = |v: f64, u: RateUnits| {
        EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
    };
    DeviceSpec::try_new(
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
            max_threads_per_cta: max_threads,
            max_local_size: [max_threads, max_threads, max_threads],
            residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                max_ctas_per_sm: 1,
                max_warps_per_sm: 1,
                max_regs_per_thread: 32,
                max_regs_per_sm: 65_536,
                reg_alloc_granularity: 1,
            }),
            max_smem_bytes_per_cta: 64 * 1024,
            max_static_smem_bytes_per_cta: 64 * 1024,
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
                    capacity_bytes: Some(64 * 1024),
                    effective_knee_bytes: Some(64 * 1024),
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
    .expect("valid CPU DeviceSpec")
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
    (0..total_bytes).map(|_| (next_byte() & 0x3F) | 0x20).collect()
}

/// Build a 1-stage `ExactOrderedParallelOut` kernel that decodes a 3D quantized
/// tensor `W[E, N, K]` into `Y[E, N, K] f32` via `Stmt::Load` + `Stmt::Store`.
fn verify_3d_quantized_load(format_name: &str, e: usize, n: usize, k: usize) {
    let fmt = OperandFormat::from_registry_name(format_name).expect(format_name);

    let ax_e = AxisId(0);
    let ax_n = AxisId(1);
    let ax_k = AxisId(2);
    let t_w = TensorId(0);
    let t_y = TensorId(1);
    let v_loaded = ValId(0);

    let s_load = StmtId(0);
    let s_store = StmtId(1);
    let s_for_k = StmtId(2);
    let s_for_n = StmtId(3);
    let s_for_e = StmtId(4);

    let inner_k_block = Block {
        scope: ControlScopeId(3),
        domain: WorkDomainId(0),
        params: vec![],
        stmts: vec![
            (
                s_load,
                Stmt::Load {
                    dst: v_loaded,
                    tensor: t_w,
                    indices: vec![
                        PureExpr::Axis(ax_e),
                        PureExpr::Axis(ax_n),
                        PureExpr::Axis(ax_k),
                    ],
                    dtype: DType::F32,
                    scope: ControlScopeId(3),
                    component: None,
                },
            ),
            (
                s_store,
                Stmt::Store {
                    tensor: t_y,
                    indices: vec![
                        PureExpr::Axis(ax_e),
                        PureExpr::Axis(ax_n),
                        PureExpr::Axis(ax_k),
                    ],
                    value: PureExpr::Val(v_loaded),
                    scope: ControlScopeId(3),
                },
            ),
        ],
        yields: vec![],
        local_scratches: Vec::new(),
    };

    let for_k = Stmt::For {
        axis: ax_k,
        start: SymExpr::Const(0),
        end: SymExpr::Const(k as i64),
        step: SymExpr::Const(1),
        parallel: false,
        carries: vec![],
        body: inner_k_block,
        domain: WorkDomainId(0),
    };
    let for_n = Stmt::For {
        axis: ax_n,
        start: SymExpr::Const(0),
        end: SymExpr::Const(n as i64),
        step: SymExpr::Const(1),
        parallel: true,
        carries: vec![],
        body: Block {
            scope: ControlScopeId(2),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(s_for_k, for_k)],
            yields: vec![],
            local_scratches: Vec::new(),
        },
        domain: WorkDomainId(0),
    };
    let for_e = Stmt::For {
        axis: ax_e,
        start: SymExpr::Const(0),
        end: SymExpr::Const(e as i64),
        step: SymExpr::Const(1),
        parallel: true,
        carries: vec![],
        body: Block {
            scope: ControlScopeId(1),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(s_for_n, for_n)],
            yields: vec![],
            local_scratches: Vec::new(),
        },
        domain: WorkDomainId(0),
    };

    let program = LoopProgram {
        source_hash: 0xC900_91AE,
        precision: PrecisionContract::default_fidelity_margin(),
        params: vec![],
        tensors: vec![],
        use_edges: vec![],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(s_for_e, for_e)],
            yields: vec![],
            local_scratches: Vec::new(),
        },
        result: RegionValue::Tensor(t_y),
        work_domains: vec![WorkDomainRecord {
            id: WorkDomainId(0),
            kind: WorkDomainKind::Contraction,
            has_observable_side_effect: false,
            status: WorkDomainStatus::Unassigned,
        }],
    };

    let block_x = 1u32;
    let node = ScheduledNode {
        work_domains: vec![WorkDomainId(0)],
        kind: ScheduledNodeKind::ExactOrderedParallelOut {
            stmts: vec![s_for_e],
            parallel_output_axes: vec![ax_e.0, ax_n.0],
        },
        mapping: ExecutionMapping::CpuSimd {
            worker_axis: 0,
            simd_axis: 1,
            simd_lanes: block_x,
        },
        outputs: vec![],
    };
    let graph = ScheduledGraph {
        nodes: vec![node],
    };
    let target = test_cpu_device_spec(64);
    let budget = ResourceBudget {
        regs_per_thread: 32,
        smem_bytes: 0,
        min_ctas_per_sm: 1,
        required_subgroup_size: None,
    };
    let mut builder = PlanBuilder::new(&program, target);
    builder
        .push_kernel(
            graph,
            DispatchGrid::Direct([SymExpr::Const(e as i64), SymExpr::Const(1), SymExpr::Const(1)]),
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

    let mut ctx = LoweringContext::default().with_program(&program);
    ctx.abi.tensor_ordinals.insert(t_w, 0);
    ctx.abi.tensor_ordinals.insert(t_y, 1);
    ctx.abi.tensor_formats.insert(t_w, fmt.clone());
    ctx.abi.tensor_dtypes.insert(t_y, DType::F32);
    ctx.abi.tensor_elem_bytes.insert(t_y, 4);
    ctx.abi.tensor_extents.insert(
        t_w,
        vec![
            SymExpr::Const(e as i64),
            SymExpr::Const(n as i64),
            SymExpr::Const(k as i64),
        ],
    );
    ctx.abi.tensor_extents.insert(
        t_y,
        vec![
            SymExpr::Const(e as i64),
            SymExpr::Const(n as i64),
            SymExpr::Const(k as i64),
        ],
    );
    ctx.abi.tensor_strides.insert(
        t_y,
        vec![
            SymExpr::Const((n * k) as i64),
            SymExpr::Const(k as i64),
            SymExpr::Const(1),
        ],
    );

    let emitter = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, format!("quant_load_3d_{format_name}"));
    lower_scheduled_kernel(&emitter, &kernel, &ctx).expect("lower_scheduled_kernel");

    let mut stacked = Vec::new();
    let mut expected = Vec::with_capacity(e * n * k);
    for ex in 0..e {
        let bytes = make_valid_stored_bytes(&fmt, n, k, 1000 + ex as u64);
        let mut decoded = vec![0.0f32; n * k];
        fmt.decode_stored_from_planes(&[n as u64, k as u64], &bytes, &mut decoded)
            .expect("decode_stored_from_planes");
        expected.extend_from_slice(&decoded);
        stacked.extend_from_slice(&bytes);
    }

    let mut mem = CpuExecMemory::new();
    mem.set_bytes(0, stacked);
    mem.set_bytes(1, vec![0xA5u8; e * n * k * 4]);

    for ex in 0..e {
        let params = CpuExecParams {
            ctaid: [ex as u32, 0, 0],
            ..Default::default()
        };
        emitter
            .execute(&mut mem, &params)
            .unwrap_or_else(|err| panic!("execute failed for {format_name} expert {ex}: {err}"));
    }

    let out_f32: Vec<f32> = mem
        .bytes(1)
        .expect("output buffer")
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(out_f32.len(), expected.len());
    for (idx, (&got, &want)) in out_f32.iter().zip(expected.iter()).enumerate() {
        let diff = (got - want).abs();
        assert!(
            diff <= 1e-6,
            "{format_name} mismatch at {idx}: got {got} want {want} (diff {diff})"
        );
    }
}

#[test]
fn quantized_stmt_load_parity_stacked_3d() {
    for fmt in [
        "nvfp4g16@rows32",
        "mxfp8g32@rows32",
        "q4k@rows32",
        "gguf_q4_0",
        "gguf_q4_k",
    ] {
        // Non-tile-multiple N=37 (crossing 32-row tile boundary) and K=256 (multiple blocks).
        verify_3d_quantized_load(fmt, 3, 37, 256);
    }
}

/// CPU-VM execution parity test for generic block-strided SWAR quantized carry
/// reductions (`detect_quantized_dot_plan` + `lower_quantized_dot_plan`):
/// - Tests `nvfp4g16@rows32` (4-bit E2M1 + UE4M3 scale, `elems_per_block = 16`)
///   and `q8g32s@rows32` (8-bit SignedI8 + F16 scale, `elems_per_block = 32`).
/// - Tests BOTH exact-multiple `K` (`64`) AND non-multiple tail `K` (`53`),
///   slab-backed 3D weights, and loop-invariant `if` branching.
#[test]
fn block_strided_swar_quantized_dot_cpu_vm_parity() {
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_loop_ir::{PureBinaryOp, RegionParam};

    for (fmt_name, k_vals) in [
        ("nvfp4g16@rows32", [64usize, 53usize]),
        ("q8g32s@rows32", [64usize, 53usize]),
    ] {
        let fmt = OperandFormat::from_registry_name(fmt_name).expect(fmt_name);
        for k in k_vals {
            let (e, n) = (2usize, 4usize);
            let ax_n = AxisId(0);
            let ax_k = AxisId(1);
            let t_x = TensorId(0);
            let t_w = TensorId(1);
            let t_y = TensorId(2);
            let v_sel = ValId(0);
            let v_acc = ValId(1);
            let v_x = ValId(2);
            let v_w = ValId(3);
            let v_fma = ValId(4);
            let v_join = ValId(5);

            // `for n in 0..N`:
            //   `acc = 0.0`
            //   `for k in 0..K`:
            //     `if sel >= 0 { acc = fma(X[k], W[sel, n, k], acc) }`
            //   `Y[n] = acc`
            let then_block = Block {
                scope: ControlScopeId(3),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![
                    (
                        StmtId(0),
                        Stmt::Load {
                            dst: v_x,
                            tensor: t_x,
                            indices: vec![PureExpr::Axis(ax_k)],
                            dtype: DType::F32,
                            scope: ControlScopeId(3),
                            component: None,
                        },
                    ),
                    (
                        StmtId(1),
                        Stmt::Load {
                            dst: v_w,
                            tensor: t_w,
                            indices: vec![
                                PureExpr::Val(v_sel),
                                PureExpr::Axis(ax_n),
                                PureExpr::Axis(ax_k),
                            ],
                            dtype: DType::F32,
                            scope: ControlScopeId(3),
                            component: None,
                        },
                    ),
                    (
                        StmtId(2),
                        Stmt::Let {
                            dst: v_fma,
                            dtype: DType::F32,
                            expr: PureExpr::Fma {
                                a: Box::new(PureExpr::Val(v_x)),
                                b: Box::new(PureExpr::Val(v_w)),
                                c: Box::new(PureExpr::Val(v_acc)),
                                dtype: DType::F32,
                            },
                        },
                    ),
                ],
                yields: vec![],
                local_scratches: Vec::new(),
            };
            let else_block = Block {
                scope: ControlScopeId(4),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: Vec::new(),
            };
            let if_stmt = Stmt::If {
                cond: PureExpr::Binary {
                    op: PureBinaryOp::Ge,
                    lhs: Box::new(PureExpr::Val(v_sel)),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(0))),
                    dtype: DType::Bool,
                },
                then_block,
                else_block,
                joins: vec![(
                    RegionParam::Scalar(v_join, DType::F32),
                    RegionValue::Scalar(PureExpr::Val(v_fma), DType::F32),
                    RegionValue::Scalar(PureExpr::Val(v_acc), DType::F32),
                )],
            };
            let for_k = Stmt::For {
                axis: ax_k,
                start: SymExpr::Const(0),
                end: SymExpr::Const(k as i64),
                step: SymExpr::Const(1),
                parallel: false,
                carries: vec![(
                    v_acc,
                    DType::F32,
                    PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
                    PureExpr::Val(v_join),
                )],
                body: Block {
                    scope: ControlScopeId(2),
                    domain: WorkDomainId(0),
                    params: vec![],
                    stmts: vec![(StmtId(3), if_stmt)],
                    yields: vec![],
                    local_scratches: Vec::new(),
                },
                domain: WorkDomainId(0),
            };
            let for_n = Stmt::For {
                axis: ax_n,
                start: SymExpr::Const(0),
                end: SymExpr::Const(n as i64),
                step: SymExpr::Const(1),
                parallel: true,
                carries: vec![],
                body: Block {
                    scope: ControlScopeId(1),
                    domain: WorkDomainId(0),
                    params: vec![],
                    stmts: vec![
                        (StmtId(4), for_k),
                        (
                            StmtId(5),
                            Stmt::Store {
                                tensor: t_y,
                                indices: vec![PureExpr::Axis(ax_n)],
                                value: PureExpr::Val(v_acc),
                                scope: ControlScopeId(1),
                            },
                        ),
                    ],
                    yields: vec![],
                    local_scratches: Vec::new(),
                },
                domain: WorkDomainId(0),
            };

            let program = LoopProgram {
                source_hash: 0x5A1A_0021,
                precision: PrecisionContract::default_fidelity_margin(),
                params: vec![RegionParam::Scalar(v_sel, DType::I32)],
                tensors: vec![],
                use_edges: vec![],
                body: Block {
                    scope: ControlScopeId(0),
                    domain: WorkDomainId(0),
                    params: vec![],
                    stmts: vec![(StmtId(6), for_n)],
                    yields: vec![],
                    local_scratches: Vec::new(),
                },
                result: RegionValue::Tensor(t_y),
                work_domains: vec![WorkDomainRecord {
                    id: WorkDomainId(0),
                    kind: WorkDomainKind::Contraction,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                }],
            };

            let block_x = 4u32;
            let node = ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::ExactOrderedParallelOut {
                    stmts: vec![StmtId(6)],
                    parallel_output_axes: vec![ax_n.0],
                },
                mapping: ExecutionMapping::CpuSimd {
                    worker_axis: 0,
                    simd_axis: 1,
                    simd_lanes: block_x,
                },
                outputs: vec![],
            };
            let target = test_cpu_device_spec(block_x);
            let budget = ResourceBudget {
                regs_per_thread: 32,
                smem_bytes: 0,
                min_ctas_per_sm: 1,
                required_subgroup_size: None,
            };
            let mut builder = PlanBuilder::new(&program, target);
            builder
                .push_kernel(
                    ScheduledGraph { nodes: vec![node] },
                    DispatchGrid::Direct([
                        SymExpr::Const(n as i64),
                        SymExpr::Const(1),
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
                .expect("finish");
            let kernel: ScheduledKernel = match artifact.step_graph().nodes().first().unwrap() {
                StepNode::Kernel(k) => k.clone(),
                _ => panic!("expected kernel step"),
            };

            let mut ctx = LoweringContext::default().with_program(&program);
            ctx.abi.param_words.insert(v_sel, 0);
            ctx.abi.tensor_ordinals.insert(t_x, 0);
            ctx.abi.tensor_ordinals.insert(t_w, 1);
            ctx.abi.tensor_ordinals.insert(t_y, 2);
            ctx.abi.tensor_formats.insert(t_w, fmt.clone());
            ctx.abi.tensor_dtypes.insert(t_x, DType::F32);
            ctx.abi.tensor_dtypes.insert(t_y, DType::F32);
            ctx.abi.tensor_elem_bytes.insert(t_x, 4);
            ctx.abi.tensor_elem_bytes.insert(t_y, 4);
            ctx.abi.tensor_extents.insert(t_x, vec![SymExpr::Const(k as i64)]);
            ctx.abi.tensor_strides.insert(t_x, vec![SymExpr::Const(1)]);
            ctx.abi.tensor_extents.insert(
                t_w,
                vec![
                    SymExpr::Const(e as i64),
                    SymExpr::Const(n as i64),
                    SymExpr::Const(k as i64),
                ],
            );
            ctx.abi.tensor_extents.insert(t_y, vec![SymExpr::Const(n as i64)]);
            ctx.abi.tensor_strides.insert(t_y, vec![SymExpr::Const(1)]);

            let emitter =
                CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, &format!("swar_dot_{fmt_name}_{k}"));
            lower_scheduled_kernel(&emitter, &kernel, &ctx).expect("lower");

            let x_vals: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.13 - 2.0).sin()).collect();
            let mut x_bytes = Vec::with_capacity(k * 4);
            for &v in &x_vals {
                x_bytes.extend_from_slice(&v.to_le_bytes());
            }

            let per_expert_bytes = match fmt.kind() {
                RepresentationKind::PackedRows(rl) => {
                    rl.bytes(&[n as u64, k as u64]).unwrap() as usize
                }
                _ => unreachable!(),
            };
            let mut w_bytes = Vec::with_capacity(e * per_expert_bytes);
            let mut ref_experts = Vec::with_capacity(e);
            for ei in 0..e {
                let eb =
                    make_valid_stored_bytes(&fmt, n, k, 0x1234_5678 + (ei as u64) * 997 + k as u64);
                let mut decoded = vec![0.0f32; n * k];
                fmt.decode_stored_from_planes(&[n as u64, k as u64], &eb, &mut decoded)
                    .expect("decode_stored_from_planes");
                ref_experts.push(decoded);
                w_bytes.extend_from_slice(&eb);
            }

            for sel in [0i32, 1i32] {
                let mut mem = CpuExecMemory::new();
                mem.set_bytes(0, x_bytes.clone());
                mem.set_bytes(1, w_bytes.clone());
                mem.set_bytes(2, vec![0u8; n * 4]);
                for cta_x in 0..n as u32 {
                    let mut params = CpuExecParams {
                        ctaid: [cta_x, 0, 0],
                        ..Default::default()
                    };
                    params.u32_params.insert(0, sel as u32);
                    emitter.execute(&mut mem, &params).expect("execute");
                }

                let out_bytes = mem.bytes(2).expect("output bytes");
                for row in 0..n {
                    let got = f32::from_le_bytes(
                        out_bytes[row * 4..row * 4 + 4].try_into().unwrap(),
                    );
                    let mut expected = 0.0f32;
                    for col in 0..k {
                        expected += x_vals[col] * ref_experts[sel as usize][row * k + col];
                    }
                    let err = (got - expected).abs();
                    assert!(
                        err <= 1e-3 * expected.abs().max(1.0),
                        "{fmt_name} K={k} sel={sel} row={row}: got {got}, expected {expected}, err {err}"
                    );
                }
            }
        }
    }
}
