mod common;

use std::collections::HashMap;

use seismic_lang::intrinsics::AtomicOp;
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::types::DType;
use seismic_loop_ir::{
    AxisId, Block, ControlScopeId, LoopProgram, MemoryOrdering, PhysicalView, PrecisionContract,
    PureBinaryOp, PureExpr, RegionValue, Stmt, StmtId, StorageAccess, StorageId, SymExpr,
    SyncScope, TensorDecl, TensorId, TensorRole, ValId, WorkDomainId, WorkDomainKind,
    WorkDomainRecord, WorkDomainStatus,
};
use seismic_operand::{
    BindRequirement, DecodePlacement, DeviceSpec, ExecutableOperandRecipe, MatrixAtomSpec,
    MatrixElem, OperandFormat, OperandView,
};
use seismic_operand::recipe::{
    MatrixAtomScope, MatrixLayoutTransparency, MatrixScaleFormat, MatrixScaleSupport,
};
use seismic_schedule::{
    compute_tensor_traffic, estimate_kernel_resources, plan_protocol_step, simulate_step_graph,
    BoundTensorView, DispatchGrid, ExecutionGap, ExecutionMapping, InvocationId,
    LinearRecurrenceFactorization, PageProtocolNode, PlanBuilder, PlanOptimality,
    PlannedProtocolStep, ProtocolEvent, ProtocolNode, ProtocolPlacement, ProtocolPublisher,
    ResourceBudget, ResultEdge, ScheduledGraph, ScheduledNode, ScheduledNodeKind, SimMemory,
    SlotRingLayout, StepEdge, StepEdgeKind, StepNode, TensorTraffic, ValueResidency,
};

const SM120_NVFP4_MMA: MatrixAtomSpec = MatrixAtomSpec {
    m: 16,
    n: 8,
    k: 64,
    a: MatrixElem::NvFp4,
    b: MatrixElem::NvFp4,
    acc: MatrixElem::F32,
    scope: MatrixAtomScope::Subgroup,
    required_subgroup_size: Some(32),
    scale_support: MatrixScaleSupport::BlockScaled {
        group_elems: 16,
        scale_vec_factor: 4,
        scale_format: MatrixScaleFormat::Ue4m3,
    },
    layout: MatrixLayoutTransparency::ExplicitLaneMap,
    saturating_accumulation: false,
    mode_edge_index: None,
    loader_a: None,
    loader_b: None,
};

fn cuda_target(mmas: Vec<MatrixAtomSpec>) -> DeviceSpec {
    let (id, mut caps, mut limits, dialect, hierarchy) = common::sm120_device_spec().into_parts();
    caps.matrix_atoms = mmas;
    limits.max_smem_bytes_per_cta = 99 * 1024;
    limits.max_static_smem_bytes_per_cta = 99 * 1024;
    limits.residency.reported_mut().unwrap().max_regs_per_thread = 256;
    limits.residency.reported_mut().unwrap().max_ctas_per_sm = 16;
    DeviceSpec::try_new(id, caps, limits, dialect, hierarchy).expect("valid cuda DeviceSpec")
}

fn vulkan_target(mmas: Vec<MatrixAtomSpec>) -> DeviceSpec {
    let (id, mut caps, mut limits, dialect, hierarchy) = common::rdna3_device_spec().into_parts();
    caps.matrix_atoms = mmas;
    limits.residency.reported_mut().unwrap().max_regs_per_thread = 128;
    limits.supports_in_dispatch_host_poll = false;
    DeviceSpec::try_new(id, caps, limits, dialect, hierarchy).expect("valid vulkan DeviceSpec")
}

fn empty_block(domain: WorkDomainId) -> Block {
    Block {
        scope: ControlScopeId(0),
        domain,
        params: vec![],
        stmts: vec![],
        yields: vec![],
        local_scratches: Vec::new(),
    }
}

fn gpu_mapping() -> ExecutionMapping {
    ExecutionMapping::GpuSimt {
        cta_axes: [0, 1, 2],
        warp_axis: 0,
        lane_axis: 1,
    }
}

fn f32_lit(v: f32) -> PureExpr {
    PureExpr::Const(ReferenceScalar::F32(v.to_bits()))
}

fn u64_lit(v: u64) -> PureExpr {
    PureExpr::Const(ReferenceScalar::U64(v))
}

fn u32_lit(v: u32) -> PureExpr {
    PureExpr::Const(ReferenceScalar::U32(v))
}

// ============================================================================
// 1. Transactional push_kernel rejection (0 leaked domain coverage)
// ============================================================================

#[test]
fn transactional_push_kernel_rejection_leaks_zero_domain_coverage() {
    let prog = LoopProgram {
        source_hash: 0xABCD,
        params: vec![],
        tensors: vec![],
        body: empty_block(WorkDomainId(0)),
        result: RegionValue::Tensor(TensorId(0)),
        use_edges: vec![],
        precision: PrecisionContract::default_fidelity_margin(),
        work_domains: vec![
            WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(1),
                kind: WorkDomainKind::Contraction,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
        ],
    };

    let nvfp4_mma = SM120_NVFP4_MMA;
    let mut builder = PlanBuilder::new(&prog, cuda_target(vec![nvfp4_mma.clone()]));
    let budget = ResourceBudget {
        regs_per_thread: 32,
        smem_bytes: 0,
        min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
    };

    // Node 1 is valid (StraightLine in ControlOrScalar); Node 2 is INVALID
    // (Standard hot Contraction hidden in ControlOrScalar).
    let mixed_graph = ScheduledGraph {
        nodes: vec![
            ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::ControlOrScalar {
                    block: empty_block(WorkDomainId(0)),
                },
                mapping: gpu_mapping(),
                outputs: vec![],
            },
            ScheduledNode {
                work_domains: vec![WorkDomainId(1)],
                kind: ScheduledNodeKind::ControlOrScalar {
                    block: empty_block(WorkDomainId(1)),
                },
                mapping: gpu_mapping(),
                outputs: vec![],
            },
        ],
    };
    assert!(builder
        .push_kernel(
            mixed_graph,
            DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
            [64, 1, 1],
            budget,
        )
        .is_err());

    // Now validly realize ONLY WorkDomainId(1).
    let fmt = OperandFormat::from_registry_name("gguf_nvfp4").unwrap();
    let recipe = ExecutableOperandRecipe::try_new(
        fmt,
        OperandView::DirectNative(MatrixElem::NvFp4),
        None,
        DecodePlacement::InRegister,
        Some(nvfp4_mma.clone()),
        None,
        vec![],
        false,
    )
    .unwrap();
    builder
        .push_kernel(
            ScheduledGraph {
                nodes: vec![ScheduledNode {
                    work_domains: vec![WorkDomainId(1)],
                    kind: ScheduledNodeKind::Contract {
                        contract_map: None,
                        stmts: vec![StmtId(0)],
                        recipes: vec![(TensorId(0), recipe.clone()), (TensorId(1), recipe)],
                        tile_m: 16,
                        tile_n: 8,
                        tile_k: 64,
                        stages: 1,
                        use_cp_async: false,
                        streaming_loads: true,
                        smem_swizzle: None,
                    },
                    mapping: gpu_mapping(),
                    outputs: vec![],
                }],
            },
            DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
            [64, 1, 1],
            budget,
        )
        .expect("valid contract for domain 1");

    // finish() MUST fail because WorkDomainId(0) was NOT leaked by the rejected push_kernel!
    let err = builder
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect_err("domain 0 must still be unassigned after rejected push_kernel");
    assert!(
        err.contains("WorkDomainId(0)"),
        "expected unaccounted WorkDomainId(0), got: {err}"
    );
}

// ============================================================================
// 2. Per-tensor BoundTensorView, M=1 vs M=512 rebind, ZeroWorkOverheadNs
// ============================================================================

#[test]
fn per_tensor_bind_rebind_m1_vs_m512_and_zero_work_overhead() {
    let nvfp4_repr = seismic_lang::registry::representation("gguf_nvfp4").unwrap();
    let f32_repr = seismic_lang::registry::representation("f32").unwrap();

    let prog = LoopProgram {
        source_hash: 0x5120,
        params: vec![],
        tensors: vec![
            TensorDecl {
                id: TensorId(0), // Activation [M, 4096] in gguf_nvfp4
                view: PhysicalView {
                    storage: StorageId(0),
                    repr: nvfp4_repr,
                    decoded_dtype: DType::F32,
                    extents: vec![SymExpr::Param(ValId(0)), SymExpr::Const(4096)],
                    strides: vec![SymExpr::Const(4096), SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 1,
                    access: StorageAccess::DeviceRead,
                    slab: None,
                },
                role: TensorRole::Input,
            },
            TensorDecl {
                id: TensorId(1), // Weight [1024, 4096] in gguf_nvfp4
                view: PhysicalView {
                    storage: StorageId(1),
                    repr: nvfp4_repr,
                    decoded_dtype: DType::F32,
                    extents: vec![SymExpr::Const(1024), SymExpr::Const(4096)],
                    strides: vec![SymExpr::Const(4096), SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 1,
                    access: StorageAccess::DeviceRead,
                    slab: None,
                },
                role: TensorRole::Input,
            },
            TensorDecl {
                id: TensorId(2), // Output [M, 1024] in f32
                view: PhysicalView {
                    storage: StorageId(2),
                    repr: f32_repr,
                    decoded_dtype: DType::F32,
                    extents: vec![SymExpr::Param(ValId(0)), SymExpr::Const(1024)],
                    strides: vec![SymExpr::Const(1024), SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 1,
                    access: StorageAccess::DeviceReadWrite,
                    slab: None,
                },
                role: TensorRole::Output,
            },
        ],
        body: empty_block(WorkDomainId(0)),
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

    let nvfp4_mma = SM120_NVFP4_MMA;
    let fmt = OperandFormat::from_registry_name("gguf_nvfp4").unwrap();
    let recipe = ExecutableOperandRecipe::try_new(
        fmt,
        OperandView::DirectNative(MatrixElem::NvFp4),
        None,
        DecodePlacement::InRegister,
        Some(nvfp4_mma.clone()),
        None,
        vec![],
        false,
    )
    .unwrap();

    let target = cuda_target(vec![nvfp4_mma]);
    let graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![StmtId(0)],
                recipes: vec![(TensorId(0), recipe.clone()), (TensorId(1), recipe)],
                tile_m: 16,
                tile_n: 8,
                tile_k: 64,
                stages: 2,
                use_cp_async: true,
                streaming_loads: false,
                smem_swizzle: None,
            },
            mapping: gpu_mapping(),
            outputs: vec![],
        }],
    };
    let budget = estimate_kernel_resources(&graph, [128, 1, 1], 2, Some(32), &target)
        .expect("analytical resource check passes");

    let tp = seismic_schedule::derive_tile_pipeline_spec(&graph, [128, 1, 1], &target, 16)
        .expect("NVFP4 MMA graph must derive a priced TilePipelineSpec");
    let sync = seismic_schedule::build_kernel_sync_protocol(
        &graph,
        [128, 1, 1],
        budget,
        &target,
        Some(&tp),
        None,
    );
    let grid = DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]);
    let coord_map = seismic_schedule::LogicalParticipantMap::from_scheduled_graph(
        &graph,
        grid.clone(),
        [128, 1, 1],
        32,
        None,
    )
    .to_coordinate_map();
    let mut builder = PlanBuilder::new(&prog, target);
    builder
        .push_kernel_with_pipeline(
            graph,
            grid,
            [128, 1, 1],
            budget,
            None,
            sync,
            None,
            coord_map,
            Some(tp),
        )
        .unwrap();
    let artifact = builder
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 4,
        })
        .unwrap();

    // A verified + B dirty MUST fail.
    assert!(artifact
        .bind(
            InvocationId(1),
            vec![
                BoundTensorView {
                    tensor: TensorId(0),
                    live_extents: vec![1, 4096],
                    generation: 1,
                    verified_proofs: vec![
                        BindRequirement::NvFp4ScaleBit7Clear,
                        BindRequirement::ContiguousLayout,
                    ],
                },
                BoundTensorView {
                    tensor: TensorId(1),
                    live_extents: vec![1024, 4096],
                    generation: 1,
                    verified_proofs: vec![],
                },
            ],
        )
        .is_err());

    // Rebind SAME CompiledArtifact at M=1 vs M=512 -> distinct InvocationIds & RetirementReceipts!
    let views_m1 = vec![
        BoundTensorView {
            tensor: TensorId(0),
            live_extents: vec![1, 4096],
            generation: 10,
            verified_proofs: vec![
                BindRequirement::NvFp4ScaleBit7Clear,
                BindRequirement::ContiguousLayout,
            ],
        },
        BoundTensorView {
            tensor: TensorId(1),
            live_extents: vec![1024, 4096],
            generation: 10,
            verified_proofs: vec![
                BindRequirement::NvFp4ScaleBit7Clear,
                BindRequirement::ContiguousLayout,
            ],
        },
        BoundTensorView {
            tensor: TensorId(2),
            live_extents: vec![1, 1024],
            generation: 10,
            verified_proofs: vec![],
        },
    ];
    let views_m512 = vec![
        BoundTensorView {
            tensor: TensorId(0),
            live_extents: vec![512, 4096],
            generation: 11,
            verified_proofs: vec![
                BindRequirement::NvFp4ScaleBit7Clear,
                BindRequirement::ContiguousLayout,
            ],
        },
        BoundTensorView {
            tensor: TensorId(1),
            live_extents: vec![1024, 4096],
            generation: 11,
            verified_proofs: vec![
                BindRequirement::NvFp4ScaleBit7Clear,
                BindRequirement::ContiguousLayout,
            ],
        },
        BoundTensorView {
            tensor: TensorId(2),
            live_extents: vec![512, 1024],
            generation: 11,
            verified_proofs: vec![],
        },
    ];

    let bound_m1 = artifact.bind(InvocationId(101), views_m1.clone()).unwrap();
    let bound_m512 = artifact.bind(InvocationId(202), views_m512.clone()).unwrap();
    assert_ne!(bound_m1.invocation(), bound_m512.invocation());

    let traffic_m1 = compute_tensor_traffic(&prog, &views_m1, &[]).unwrap();
    let traffic_m512 = compute_tensor_traffic(&prog, &views_m512, &[]).unwrap();
    // Activation TensorId(0): 4096/64 * 36 = 2304 B at M=1; 512 * 2304 B at M=512.
    assert_eq!(traffic_m1[0].read_bytes, 2304);
    assert_eq!(traffic_m512[0].read_bytes, 512 * 2304);
    // Weight TensorId(1): identical at M=1 and M=512 (1024 * 2304 B).
    assert_eq!(traffic_m1[1].read_bytes, 1024 * 2304);
    assert_eq!(traffic_m512[1].read_bytes, 1024 * 2304);
    // Output TensorId(2): 1024 * 4 = 4096 B at M=1; 512 * 4096 B at M=512.
    assert_eq!(traffic_m1[2].write_bytes, 4096);
    assert_eq!(traffic_m512[2].write_bytes, 512 * 4096);

    let receipt_m1 = bound_m1.retire(Some(1500.0), 1000.0, 1200.0, traffic_m1, 0, 0);
    let receipt_m512 = bound_m512.retire(Some(4500.0), 3000.0, 4000.0, traffic_m512, 0, 0);
    assert_ne!(receipt_m1.invocation(), receipt_m512.invocation());
    assert_ne!(receipt_m1, receipt_m512);
    // ExecutionGap uses max(unpadded_max_ns, strengthened_lower_bound_ns).
    assert_eq!(receipt_m1.execution_gap(), ExecutionGap::Ratio(1500.0 / 1200.0));
    assert_eq!(receipt_m512.execution_gap(), ExecutionGap::Ratio(4500.0 / 4000.0));

    // Zero-work step reports ZeroWorkOverheadNs (never 1.0!).
    let zero_receipt = bound_m1.retire(Some(37.5), 0.0, 0.0, vec![], 0, 0);
    assert_eq!(
        zero_receipt.execution_gap(),
        ExecutionGap::ZeroWorkOverheadNs(37.5)
    );
}

// ============================================================================
// 3. Partitioned attention (max, mass, weighted V) merge with empty partition
// ============================================================================

#[test]
fn routed_wait_in_dispatch_vs_split_at_publication_success_cancel_and_slot_reuse() {
    let slot_tensor = TensorId(10);
    let failure_tensor = TensorId(11);
    let status_tensor = TensorId(12);

    // on_success writes 1.0 to status_tensor[0]; on_failure writes -1.0.
    let on_success = Block {
        scope: ControlScopeId(1),
        domain: WorkDomainId(0),
        params: vec![],
        stmts: vec![(
            StmtId(1),
            Stmt::Store {
                scope: ControlScopeId(1),
                tensor: status_tensor,
                indices: vec![u32_lit(0)],
                value: f32_lit(1.0),
            },
        )],
        yields: vec![],
        local_scratches: Vec::new(),
    };
    let on_failure = Block {
        scope: ControlScopeId(2),
        domain: WorkDomainId(0),
        params: vec![],
        stmts: vec![(
            StmtId(2),
            Stmt::Store {
                scope: ControlScopeId(2),
                tensor: status_tensor,
                indices: vec![u32_lit(0)],
                value: f32_lit(-1.0),
            },
        )],
        yields: vec![],
        local_scratches: Vec::new(),
    };

    let make_proto = |generation: u64, cancel_supported: bool, reusable: bool| ProtocolNode {
        slot_tensor,
        stamp_expr: u64_lit(generation),
        generation,
        slot_layout: SlotRingLayout::default(),
        failure_tensor: Some(failure_tensor),
        cancel_supported,
        slot_reusable_while_issued: reusable,
        on_success: on_success.clone(),
        on_failure: on_failure.clone(),
    };

    let prog = LoopProgram {
        source_hash: 0x7007,
        params: vec![],
        tensors: vec![],
        body: empty_block(WorkDomainId(0)),
        result: RegionValue::Tensor(status_tensor),
        use_edges: vec![],
        precision: PrecisionContract::default_fidelity_margin(),
        work_domains: vec![
            WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: true,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(1),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
        ],
    };

    let publish_graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::ControlOrScalar {
                block: empty_block(WorkDomainId(0)),
            },
            mapping: gpu_mapping(),
            outputs: vec![],
        }],
    };
    let consume_graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(1)],
            kind: ScheduledNodeKind::ControlOrScalar {
                block: empty_block(WorkDomainId(1)),
            },
            mapping: gpu_mapping(),
            outputs: vec![],
        }],
    };
    let grid = DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]);

    // Plan on CUDA (InDispatch) vs Vulkan (SplitAtPublication).
    for (target, expected_placement) in [
        (cuda_target(vec![]), ProtocolPlacement::InDispatch),
        (vulkan_target(vec![]), ProtocolPlacement::SplitAtPublication),
    ] {
        let planned = plan_protocol_step(
            &prog,
            target,
            ProtocolPublisher::Kernel {
                graph: publish_graph.clone(),
                grid: grid.clone(),
                block: [64, 1, 1],
                min_ctas_per_sm: 1,
                required_subgroup_size: Some(32),
            },
            make_proto(7, true, true),
            consume_graph.clone(),
            grid.clone(),
            [64, 1, 1],
            1,
            Some(32),
            PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 2,
            },
        )
        .expect("plan_protocol_step succeeds");

        assert_eq!(planned.placement, expected_placement);
        let has_split_edge = planned
            .artifact
            .step_graph()
            .edges()
            .iter()
            .any(|e| e.kind == StepEdgeKind::SplitAtPublication);
        assert_eq!(
            has_split_edge,
            expected_placement == ProtocolPlacement::SplitAtPublication
        );

        // (a) Success path
        let bound = planned.artifact.bind(InvocationId(1), vec![]).unwrap();
        let mut mem = SimMemory::default();
        mem.insert_f32(status_tensor, vec![1], vec![0.0]);
        mem.insert_u64(slot_tensor, vec![1], vec![0]);
        mem.insert_u64(failure_tensor, vec![1], vec![0]);
        let mut events = HashMap::new();
        events.insert(planned.wait_node, ProtocolEvent::Success { generation: 7 });
        let (trace, receipt) =
            simulate_step_graph(&bound, &mut mem, &events, vec![], Some(50.0), 40.0, 40.0)
                .unwrap();
        assert_eq!(trace.protocol_succeeded, 1);
        assert_eq!(trace.protocol_cancelled, 0);
        assert_eq!(receipt.cancelled_waits(), 0);
        assert_eq!(receipt.released_leases(), 1);
        assert_eq!(mem.f32_tensors[&status_tensor][0], 1.0);

        // (b) Cancellation path
        let bound_cancel = planned.artifact.bind(InvocationId(2), vec![]).unwrap();
        mem.f32_tensors.get_mut(&status_tensor).unwrap()[0] = 0.0;
        let mut cancel_events = HashMap::new();
        cancel_events.insert(planned.wait_node, ProtocolEvent::Cancelled);
        let (trace_c, receipt_c) = simulate_step_graph(
            &bound_cancel,
            &mut mem,
            &cancel_events,
            vec![],
            Some(20.0),
            0.0,
            0.0,
        )
        .unwrap();
        assert_eq!(trace_c.protocol_cancelled, 1);
        assert_eq!(receipt_c.cancelled_waits(), 1);
        assert_eq!(receipt_c.released_leases(), 1);
        assert_eq!(mem.f32_tensors[&status_tensor][0], -1.0);

        // (c) Stale generation mismatch must be rejected
        let bound_stale = planned.artifact.bind(InvocationId(3), vec![]).unwrap();
        let mut stale_events = HashMap::new();
        stale_events.insert(planned.wait_node, ProtocolEvent::Success { generation: 6 });
        assert!(simulate_step_graph(
            &bound_stale,
            &mut mem,
            &stale_events,
            vec![],
            Some(50.0),
            40.0,
            40.0,
        )
        .is_err());
    }

    // (d) In-flight slot reuse: HostPublish(gen=1) + HostPublish(gen=2) before either HostWait!
    let single_domain_prog = LoopProgram {
        source_hash: 0x7008,
        params: vec![],
        tensors: vec![],
        body: empty_block(WorkDomainId(0)),
        result: RegionValue::Tensor(status_tensor),
        use_edges: vec![],
        precision: PrecisionContract::default_fidelity_margin(),
        work_domains: vec![WorkDomainRecord {
            id: WorkDomainId(0),
            kind: WorkDomainKind::StraightLine,
            has_observable_side_effect: false,
            status: WorkDomainStatus::Unassigned,
        }],
    };
    let budget = ResourceBudget {
        regs_per_thread: 32,
        smem_bytes: 0,
        min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
    };

    for reusable in [true, false] {
        let mut b = PlanBuilder::new(&single_domain_prog, vulkan_target(vec![]));
        let p1 = b.push_host_publish(make_proto(1, true, reusable));
        let p2 = b.push_host_publish(make_proto(2, true, reusable));
        let w1 = b.push_host_wait(make_proto(1, true, reusable));
        let w2 = b.push_host_wait(make_proto(2, true, reusable));
        let k = b
            .push_kernel(
                ScheduledGraph {
                    nodes: vec![ScheduledNode {
                        work_domains: vec![WorkDomainId(0)],
                        kind: ScheduledNodeKind::ControlOrScalar {
                            block: empty_block(WorkDomainId(0)),
                        },
                        mapping: gpu_mapping(),
                        outputs: vec![],
                    }],
                },
                grid.clone(),
                [64, 1, 1],
                budget,
            )
            .unwrap();
        // Force p1 -> p2 BEFORE w1 -> w2 -> k so both generations are in-flight simultaneously!
        b.push_edge(p1, p2, StepEdgeKind::Data);
        b.push_edge(p2, w1, StepEdgeKind::SplitAtPublication);
        b.push_edge(w1, w2, StepEdgeKind::Data);
        b.push_edge(w2, k, StepEdgeKind::Data);

        let art = b
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 2,
            })
            .unwrap();
        let bound = art.bind(InvocationId(99), vec![]).unwrap();
        let mut mem = SimMemory::default();
        mem.insert_f32(status_tensor, vec![1], vec![0.0]);
        mem.insert_u64(slot_tensor, vec![1], vec![0]);
        mem.insert_u64(failure_tensor, vec![1], vec![0]);
        let mut events = HashMap::new();
        events.insert(w1, ProtocolEvent::Success { generation: 1 });
        events.insert(w2, ProtocolEvent::Success { generation: 2 });

        let res = simulate_step_graph(&bound, &mut mem, &events, vec![], Some(10.0), 10.0, 10.0);
        if reusable {
            let (trace, receipt) = res.expect("in-flight slot reuse allowed");
            assert_eq!(trace.slot_reuses_while_issued, 1);
            assert_eq!(trace.protocol_succeeded, 2);
            assert_eq!(receipt.released_leases(), 2);
        } else {
            assert!(
                res.is_err(),
                "reusing occupied slot must fail when slot_reusable_while_issued == false"
            );
        }
    }

    // (e) Deadlock cycle rejection (HostWait -> HostPublish with PublishToWait back-edge)
    let mut cycle_b = PlanBuilder::new(&single_domain_prog, vulkan_target(vec![]));
    let p = cycle_b.push_host_publish(make_proto(1, true, true));
    let w = cycle_b.push_host_wait(make_proto(1, true, true));
    let _k = cycle_b
        .push_kernel(
            ScheduledGraph {
                nodes: vec![ScheduledNode {
                    work_domains: vec![WorkDomainId(0)],
                    kind: ScheduledNodeKind::ControlOrScalar {
                        block: empty_block(WorkDomainId(0)),
                    },
                    mapping: gpu_mapping(),
                    outputs: vec![],
                }],
            },
            grid,
            [64, 1, 1],
            budget,
        )
        .unwrap();
    cycle_b.push_edge(w, p, StepEdgeKind::Data);
    assert!(cycle_b
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .is_err());
}

// ============================================================================
// 5. Constructive factorization rejections & zero-decay-safe WY verification
// ============================================================================

#[test]
fn resource_estimator_per_tensor_rmw_traffic_and_bounded_treewidth_dp() {
    // (a) Analytical resource estimator checks
    let target = vulkan_target(vec![]);
    // Diagonal WY allocates 0 B SMEM (register-only recurrence).
    let diag_wy_graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::ChunkedWy {
                recurrence: StmtId(0),
                chunk_size: 64,
                factorization: LinearRecurrenceFactorization::Diagonal {
                    alpha: f32_lit(0.9),
                    b: f32_lit(0.0),
                },
            },
            mapping: gpu_mapping(),
            outputs: vec![],
        }],
    };
    let diag_budget = estimate_kernel_resources(&diag_wy_graph, [128, 1, 1], 2, Some(32), &target)
        .expect("valid Diagonal WY resource budget");
    assert_eq!(diag_budget.smem_bytes, 0);

    // DiagonalPlusRank1 WY allocates 5 * C * block_threads * 4 bytes (20 * 16 * 64 = 20,480 B).
    let wy_graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::ChunkedWy {
                recurrence: StmtId(0),
                chunk_size: 16,
                factorization: LinearRecurrenceFactorization::DiagonalPlusRank1 {
                    alpha: f32_lit(0.9),
                    u: f32_lit(0.5),
                    w: f32_lit(0.25),
                    v: f32_lit(0.0),
                },
            },
            mapping: gpu_mapping(),
            outputs: vec![],
        }],
    };
    // Valid on Vulkan (Wave32, 20,480 B SMEM, 2 CTAs/SM -> 40,960 B <= 64 KB).
    let ok_budget = estimate_kernel_resources(&wy_graph, [64, 1, 1], 2, Some(32), &target)
        .expect("valid resource budget");
    assert_eq!(ok_budget.smem_bytes, 5 * 16 * 64 * 4);
    assert_eq!(
        ok_budget.aligned_regs_per_thread(&target) % target.limits().residency.reported().unwrap().reg_alloc_granularity,
        0
    );

    // Unsupported subgroup size (16) rejected.
    assert!(estimate_kernel_resources(&wy_graph, [64, 1, 1], 1, Some(16), &target).is_err());
    // Exceeding SMEM * min_ctas_per_sm (20,480 B * 5 = 102,400 B > 64 KB) rejected.
    assert!(estimate_kernel_resources(&wy_graph, [64, 1, 1], 5, Some(32), &target).is_err());
    // Exceeding max_threads_per_cta (2048 > 1024) rejected.
    assert!(estimate_kernel_resources(&wy_graph, [2048, 1, 1], 1, Some(32), &target).is_err());

    // (b) Per-tensor TensorTraffic with MXFP8 (33B/32) + Atomic RMW counting BOTH read & write
    let mxfp8_repr = seismic_lang::registry::representation("gguf_mxfp8")
        .or_else(|| seismic_lang::registry::representation("mxfp8"))
        .unwrap_or_else(|| seismic_lang::registry::representation("gguf_nvfp4").unwrap());
    let f32_repr = seismic_lang::registry::representation("f32").unwrap();
    let rmw_body = Block {
        scope: ControlScopeId(0),
        domain: WorkDomainId(0),
        params: vec![],
        stmts: vec![
            (
                StmtId(0),
                Stmt::Load {
                    scope: ControlScopeId(0),
                    dst: ValId(0),
                    tensor: TensorId(0),
                    indices: vec![u32_lit(0)],
                    dtype: DType::F32,
                    component: None,
                },
            ),
            (
                StmtId(1),
                Stmt::Atomic {
                    scope_id: ControlScopeId(0),
                    dst_val: ValId(1),
                    op: AtomicOp::Add,
                    tensor: TensorId(1),
                    indices: vec![u32_lit(0)],
                    args: vec![PureExpr::Val(ValId(0))],
                    ordering: MemoryOrdering::Relaxed,
                    scope: SyncScope::Device,
                    dtype: DType::F32,
                    slot_view: None,
                },
            ),
        ],
        yields: vec![],
        local_scratches: Vec::new(),
    };
    let prog = LoopProgram {
        source_hash: 0x9999,
        params: vec![],
        tensors: vec![
            TensorDecl {
                id: TensorId(0),
                view: PhysicalView {
                    storage: StorageId(0),
                    repr: mxfp8_repr,
                    decoded_dtype: DType::F32,
                    extents: vec![SymExpr::Const(64)],
                    strides: vec![SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 1,
                    access: StorageAccess::DeviceRead,
                    slab: None,
                },
                role: TensorRole::Input,
            },
            TensorDecl {
                id: TensorId(1),
                view: PhysicalView {
                    storage: StorageId(1),
                    repr: f32_repr,
                    decoded_dtype: DType::F32,
                    extents: vec![SymExpr::Const(100)],
                    strides: vec![SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 1,
                    access: StorageAccess::DeviceReadWrite,
                    slab: None,
                },
                role: TensorRole::InOut,
            },
        ],
        body: rmw_body,
        result: RegionValue::Tensor(TensorId(1)),
        use_edges: vec![],
        precision: PrecisionContract::default_fidelity_margin(),
        work_domains: vec![],
    };
    let traffic = compute_tensor_traffic(&prog, &[], &[]).unwrap();
    assert_eq!(traffic.len(), 2);
    // Tensor 0 is read-only; Tensor 1 is AtomicOp::Add RMW -> BOTH read_bytes == 400 AND write_bytes == 400!
    assert!(traffic[0].read_bytes > 0);
    assert_eq!(traffic[0].write_bytes, 0);
    assert_eq!(traffic[1].read_bytes, 400);
    assert_eq!(traffic[1].write_bytes, 400);
    assert_ne!(traffic[0].read_bytes, traffic[1].read_bytes);

}

// ============================================================================
// 7. Fail-closed protocol wait + real numerical simulator execution for every
//    ScheduledNodeKind (Contract, ExactOrderedParallelOut, PartitionedReduce,
//    ChunkedWy) — ZERO fabricated Success, ZERO no-op execution!
// ============================================================================

#[test]
fn simulator_fails_closed_on_missing_protocol_event_and_executes_all_nodes_numerically() {
    let budget = ResourceBudget {
        regs_per_thread: 64,
        smem_bytes: 16 * 1024,
        min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
    };
    let grid = DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]);

    // (a) Missing protocol event for HostWait MUST fail closed (never fabricate Success)!
    {
        let slot_tensor = TensorId(50);
        let prog = LoopProgram {
            source_hash: 0xA001,
            params: vec![],
            tensors: vec![],
            body: empty_block(WorkDomainId(0)),
            result: RegionValue::Tensor(slot_tensor),
            use_edges: vec![],
            precision: PrecisionContract::default_fidelity_margin(),
            work_domains: vec![WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            }],
        };
        let proto = ProtocolNode {
            slot_tensor,
            stamp_expr: u64_lit(1),
            generation: 1,
            slot_layout: SlotRingLayout::default(),
            failure_tensor: None,
            cancel_supported: true,
            slot_reusable_while_issued: false,
            on_success: empty_block(WorkDomainId(0)),
            on_failure: empty_block(WorkDomainId(0)),
        };
        let mut b = PlanBuilder::new(&prog, vulkan_target(vec![]));
        let p = b.push_host_publish(proto.clone());
        let w = b.push_host_wait(proto);
        let k = b
            .push_kernel(
                ScheduledGraph {
                    nodes: vec![ScheduledNode {
                        work_domains: vec![WorkDomainId(0)],
                        kind: ScheduledNodeKind::ControlOrScalar {
                            block: empty_block(WorkDomainId(0)),
                        },
                        mapping: gpu_mapping(),
                        outputs: vec![],
                    }],
                },
                grid.clone(),
                [64, 1, 1],
                budget,
            )
            .unwrap();
        b.push_edge(p, w, StepEdgeKind::SplitAtPublication);
        b.push_edge(w, k, StepEdgeKind::Data);
        let art = b
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 1,
            })
            .unwrap();
        let bound = art.bind(InvocationId(1), vec![]).unwrap();
        let mut mem = SimMemory::default();
        mem.insert_u64(slot_tensor, vec![1], vec![0]);
        // Empty wait_events map: MUST fail closed!
        let err = simulate_step_graph(
            &bound,
            &mut mem,
            &HashMap::new(),
            vec![],
            Some(10.0),
            10.0,
            10.0,
        )
        .expect_err("missing protocol event must fail closed");
        assert!(
            err.contains("protocol wait timed out / no event"),
            "unexpected error: {err}"
        );
    }

    // (b) Contract node: fails closed when unbound, and computes exact A @ B^T over
    //     non-identical multi-row f32 + stored multi-row nvfp4g16a4@mma16 matrices!
    {
        let nvfp4_mma = SM120_NVFP4_MMA;
        let f32_fmt = OperandFormat::from_registry_name("f32").unwrap();
        let f32_recipe = ExecutableOperandRecipe::try_new(
            f32_fmt,
            OperandView::DirectNative(MatrixElem::F32),
            None,
            DecodePlacement::InRegister,
            None,
            None,
            vec![],
            false,
        )
        .unwrap();
        let nvfp4_rows_fmt = OperandFormat::from_registry_name("nvfp4g16a4@mma16").unwrap();
        let nvfp4_recipe = ExecutableOperandRecipe::try_new(
            nvfp4_rows_fmt.clone(),
            OperandView::DirectNative(MatrixElem::NvFp4),
            None,
            DecodePlacement::SharedTile,
            Some(nvfp4_mma.clone()),
            None,
            vec![],
            false,
        )
        .unwrap();

        let prog = LoopProgram {
            source_hash: 0xC001,
            params: vec![],
            tensors: vec![],
            body: empty_block(WorkDomainId(0)),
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
        let target = cuda_target(vec![nvfp4_mma]);
        let contract_graph = ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::Contract {
                    contract_map: None,
                    stmts: vec![StmtId(0)],
                    recipes: vec![
                        (TensorId(0), f32_recipe),
                        (TensorId(1), nvfp4_recipe),
                    ],
                    tile_m: 16,
                    tile_n: 8,
                    tile_k: 64,
                    stages: 2,
                    use_cp_async: true,
                    streaming_loads: false,
                    smem_swizzle: None,
                },
                mapping: gpu_mapping(),
                outputs: vec![ResultEdge {
                    val: ValId(0),
                    residency: ValueResidency::Global(TensorId(2)),
                    consumers: vec![],
                }],
            }],
        };
        let contract_tp =
            seismic_schedule::derive_tile_pipeline_spec(&contract_graph, [128, 1, 1], &target, 16)
                .expect("NVFP4 MMA graph must derive a priced TilePipelineSpec");
        let contract_sync = seismic_schedule::build_kernel_sync_protocol(
            &contract_graph,
            [128, 1, 1],
            budget,
            &target,
            Some(&contract_tp),
            None,
        );
        let coord_map = seismic_schedule::LogicalParticipantMap::from_scheduled_graph(
            &contract_graph,
            grid.clone(),
            [128, 1, 1],
            32,
            None,
        )
        .to_coordinate_map();
        let mut b = PlanBuilder::new(&prog, target);
        b.push_kernel_with_pipeline(
            contract_graph,
            grid.clone(),
            [128, 1, 1],
            budget,
            None,
            contract_sync,
            None,
            coord_map,
            Some(contract_tp),
        )
        .unwrap();
        let art = b
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 1,
            })
            .unwrap();
        let bound = art
            .bind(
                InvocationId(10),
                vec![BoundTensorView {
                    tensor: TensorId(1),
                    live_extents: vec![4, 64],
                    generation: 1,
                    verified_proofs: vec![BindRequirement::NvFp4ScaleBit7Clear],
                }],
            )
            .unwrap();

        // Unbound SimMemory MUST fail closed (never a no-op)!
        let mut empty_mem = SimMemory::default();
        assert!(simulate_step_graph(
            &bound,
            &mut empty_mem,
            &HashMap::new(),
            vec![],
            Some(10.0),
            10.0,
            10.0,
        )
        .is_err());

        // Bind non-identical A [3, 64] (f32) and stored multi-row B [4, 64] (nvfp4g16a4@mma16).
        let (m, n, k) = (3usize, 4usize, 64usize);
        let a_data: Vec<f32> = (0..m * k)
            .map(|idx| ((idx % 17) as f32 - 8.0) * 0.125 + (idx / k) as f32 * 0.5)
            .collect();
        let mut b_packets = vec![0u8; n * 36];
        for row in 0..n {
            let pblk = &mut b_packets[row * 36..(row + 1) * 36];
            for i in 0..32 {
                let lo = ((row * 3 + i) % 16) as u8;
                let hi = ((row * 5 + i + 7) % 16) as u8;
                pblk[i] = lo | (hi << 4);
            }
            // UE4M3 scales with bit 7 clear (0x38 = 1.0, 0x40 = 2.0, 0x30 = 0.5, 0x3C = 1.5).
            pblk[32] = 0x38;
            pblk[33] = 0x40;
            pblk[34] = 0x30;
            pblk[35] = 0x3C;
        }
        let seismic_lang::registry::RepresentationKind::PackedRows(row_layout) =
            nvfp4_rows_fmt.kind()
        else {
            panic!("nvfp4g16a4@mma16 must be PackedRows");
        };
        let b_stored = row_layout.place(&[n as u64, k as u64], &b_packets);
        let mut b_ref = vec![0.0f32; n * k];
        for row in 0..n {
            nvfp4_rows_fmt
                .decode_block_reference(&b_packets[row * 36..(row + 1) * 36], &mut b_ref[row * k..(row + 1) * k])
                .unwrap();
        }

        let mut mem = SimMemory::default();
        mem.insert_f32(TensorId(0), vec![m as u64, k as u64], a_data.clone());
        mem.insert_bytes(TensorId(1), vec![n as u64, k as u64], b_stored);
        mem.insert_f32(TensorId(2), vec![m as u64, n as u64], vec![0.0; m * n]);

        simulate_step_graph(
            &bound,
            &mut mem,
            &HashMap::new(),
            vec![],
            Some(10.0),
            10.0,
            10.0,
        )
        .expect("Contract simulation succeeds with bound operands");

        let actual = &mem.f32_tensors[&TensorId(2)];
        for row in 0..m {
            for col in 0..n {
                let mut expected = 0.0f32;
                for kk in 0..k {
                    expected += a_data[row * k + kk] * b_ref[col * k + kk];
                }
                assert_eq!(
                    actual[row * n + col].to_bits(),
                    expected.to_bits(),
                    "Contract output[{row},{col}] mismatch"
                );
            }
        }
    }

    // (c) ExactOrderedParallelOut: fails closed when unbound, and executes the real source
    //     For-loop program matching strictly ordered left-to-right f32 dot products bit-for-bit!
    {
        let (m, n, k) = (3usize, 2usize, 11usize);
        let ax_row = AxisId(0);
        let ax_col = AxisId(1);
        let ax_k = AxisId(2);
        let acc_val = ValId(10);
        let a_val = ValId(11);
        let b_val = ValId(12);
        let prod_val = ValId(13);
        let next_acc = ValId(14);

        let k_loop = Stmt::For {
            domain: WorkDomainId(0),
            axis: ax_k,
            start: SymExpr::Const(0),
            end: SymExpr::Const(k as i64),
            step: SymExpr::Const(1),
            parallel: false,
            carries: vec![(
                acc_val,
                DType::F32,
                f32_lit(0.0),
                PureExpr::Val(next_acc),
            )],
            body: Block {
                scope: ControlScopeId(3),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![
                    (
                        StmtId(10),
                        Stmt::Load {
                            scope: ControlScopeId(3),
                            dst: a_val,
                            tensor: TensorId(0),
                            indices: vec![PureExpr::Axis(ax_row), PureExpr::Axis(ax_k)],
                            dtype: DType::F32,
                            component: None,
                        },
                    ),
                    (
                        StmtId(11),
                        Stmt::Load {
                            scope: ControlScopeId(3),
                            dst: b_val,
                            tensor: TensorId(1),
                            indices: vec![PureExpr::Axis(ax_col), PureExpr::Axis(ax_k)],
                            dtype: DType::F32,
                            component: None,
                        },
                    ),
                    (
                        StmtId(12),
                        Stmt::Let {
                            dst: prod_val,
                            dtype: DType::F32,
                            expr: PureExpr::Binary {
                                op: PureBinaryOp::Mul,
                                lhs: Box::new(PureExpr::Val(a_val)),
                                rhs: Box::new(PureExpr::Val(b_val)),
                                dtype: DType::F32,
                            },
                        },
                    ),
                    (
                        StmtId(13),
                        Stmt::Let {
                            dst: next_acc,
                            dtype: DType::F32,
                            expr: PureExpr::Binary {
                                op: PureBinaryOp::Add,
                                lhs: Box::new(PureExpr::Val(acc_val)),
                                rhs: Box::new(PureExpr::Val(prod_val)),
                                dtype: DType::F32,
                            },
                        },
                    ),
                ],
                yields: vec![],
                local_scratches: Vec::new(),
            },
        };
        let col_loop = Stmt::For {
            domain: WorkDomainId(0),
            axis: ax_col,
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
                    (StmtId(2), k_loop),
                    (
                        StmtId(3),
                        Stmt::Store {
                            scope: ControlScopeId(1),
                            tensor: TensorId(2),
                            indices: vec![PureExpr::Axis(ax_row), PureExpr::Axis(ax_col)],
                            value: PureExpr::Val(acc_val),
                        },
                    ),
                ],
                yields: vec![],
                local_scratches: Vec::new(),
            },
        };
        let row_loop = Stmt::For {
            domain: WorkDomainId(0),
            axis: ax_row,
            start: SymExpr::Const(0),
            end: SymExpr::Const(m as i64),
            step: SymExpr::Const(1),
            parallel: true,
            carries: vec![],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![(StmtId(1), col_loop)],
                yields: vec![],
                local_scratches: Vec::new(),
            },
        };

        let prog = LoopProgram {
            source_hash: 0xE001,
            params: vec![],
            tensors: vec![],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![(StmtId(0), row_loop)],
                yields: vec![],
                local_scratches: Vec::new(),
            },
            result: RegionValue::Tensor(TensorId(2)),
            use_edges: vec![],
            precision: PrecisionContract::Exact,
            work_domains: vec![WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::Parallel,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            }],
        };
        let mut b = PlanBuilder::new(&prog, cuda_target(vec![]));
        b.push_kernel(
            ScheduledGraph {
                nodes: vec![ScheduledNode {
                    work_domains: vec![WorkDomainId(0)],
                    kind: ScheduledNodeKind::ExactOrderedParallelOut {
                        stmts: vec![StmtId(0)],
                        parallel_output_axes: vec![0, 1],
                    },
                    mapping: gpu_mapping(),
                    outputs: vec![ResultEdge {
                        val: ValId(0),
                        residency: ValueResidency::Global(TensorId(2)),
                        consumers: vec![],
                    }],
                }],
            },
            grid.clone(),
            [64, 1, 1],
            budget,
        )
        .unwrap();
        let art = b
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 1,
            })
            .unwrap();
        let bound = art.bind(InvocationId(20), vec![]).unwrap();

        let mut empty_mem = SimMemory::default();
        assert!(simulate_step_graph(
            &bound,
            &mut empty_mem,
            &HashMap::new(),
            vec![],
            Some(10.0),
            10.0,
            10.0,
        )
        .is_err());

        let lhs: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.37).sin() + (i / k) as f32)
            .collect();
        let rhs: Vec<f32> = (0..n * k)
            .map(|i| ((i as f32) * 0.71).cos() - (i / k) as f32 * 0.5)
            .collect();
        let mut mem = SimMemory::default();
        mem.insert_f32(TensorId(0), vec![m as u64, k as u64], lhs.clone());
        mem.insert_f32(TensorId(1), vec![n as u64, k as u64], rhs.clone());
        mem.insert_f32(TensorId(2), vec![m as u64, n as u64], vec![0.0; m * n]);
        simulate_step_graph(
            &bound,
            &mut mem,
            &HashMap::new(),
            vec![],
            Some(10.0),
            10.0,
            10.0,
        )
        .expect("ExactOrderedParallelOut simulation succeeds");

        let actual = &mem.f32_tensors[&TensorId(2)];
        for row in 0..m {
            for col in 0..n {
                let mut expected = 0.0f32;
                for kk in 0..k {
                    expected += lhs[row * k + kk] * rhs[col * k + kk];
                }
                assert_eq!(actual[row * n + col].to_bits(), expected.to_bits());
            }
        }
    }

}

// ============================================================================
// 8. General Post-QKV ScheduledGraph Fusion Rules + split_k > 1 Anti-Fusion Cut
// ============================================================================


// ============================================================================
// 9. Physics-and-Format-Driven Contraction Planning (Zero SKU Tables)
// ============================================================================


// ============================================================================
// 10. Unified Split-Phase RequestPages / AwaitPages in StepGraph
//     (n-2 sparse KV lookahead + streamed MoE expert prefetch + deadlock check)
// ============================================================================

#[test]
fn request_pages_await_pages_lookahead_slot_reuse_and_deadlock_rejection() {
    let slot_tensor = TensorId(40);
    let status_tensor = TensorId(41);
    let on_success = Block {
        scope: ControlScopeId(1),
        domain: WorkDomainId(0),
        params: vec![],
        stmts: vec![(
            StmtId(1),
            Stmt::Store {
                scope: ControlScopeId(1),
                tensor: status_tensor,
                indices: vec![u32_lit(0)],
                value: f32_lit(1.0),
            },
        )],
        yields: vec![],
        local_scratches: Vec::new(),
    };
    let make_page = |generation: u64, lookahead_depth: u32, reusable: bool| {
        PageProtocolNode::new(
            ProtocolNode {
                slot_tensor,
                stamp_expr: u64_lit(generation),
                generation,
                slot_layout: SlotRingLayout::default(),
                failure_tensor: None,
                cancel_supported: true,
                slot_reusable_while_issued: reusable,
                on_success: on_success.clone(),
                on_failure: empty_block(WorkDomainId(0)),
            },
            lookahead_depth,
        )
    };

    let prog = LoopProgram {
        source_hash: 0x9A6E,
        params: vec![],
        tensors: vec![],
        body: empty_block(WorkDomainId(0)),
        result: RegionValue::Tensor(status_tensor),
        use_edges: vec![],
        precision: PrecisionContract::default_fidelity_margin(),
        work_domains: vec![
            WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(1),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
        ],
    };
    let grid = DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]);
    let budget = ResourceBudget {
        regs_per_thread: 32,
        smem_bytes: 0,
        min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
    };
    let make_k = |wd: u32| ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(wd)],
            kind: ScheduledNodeKind::ControlOrScalar {
                block: empty_block(WorkDomainId(wd)),
            },
            mapping: gpu_mapping(),
            outputs: vec![],
        }],
    };

    // (a) n-2 lookahead sparse KV prefetch: Req(gen=0, depth=2) & Req(gen=1, depth=2)
    //     both issued before Await(0) -> Kernel(0) -> Await(1) -> Kernel(1)!
    let mut b = PlanBuilder::new(&prog, cuda_target(vec![]));
    let r0 = b.push_request_pages(make_page(0, 2, true));
    let r1 = b.push_request_pages(make_page(1, 2, true));
    let a0 = b.push_await_pages(make_page(0, 2, true));
    let k0 = b.push_kernel(make_k(0), grid.clone(), [64, 1, 1], budget).unwrap();
    let a1 = b.push_await_pages(make_page(1, 2, true));
    let k1 = b.push_kernel(make_k(1), grid.clone(), [64, 1, 1], budget).unwrap();
    b.push_edge(r0, r1, StepEdgeKind::Data);
    b.push_edge(r1, a0, StepEdgeKind::Data);
    b.push_edge(a0, k0, StepEdgeKind::Data);
    b.push_edge(k0, a1, StepEdgeKind::Data);
    b.push_edge(a1, k1, StepEdgeKind::Data);

    let art = b
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 2,
        })
        .expect("n-2 lookahead RequestPages/AwaitPages DAG must be acyclic");
    let edges = art.step_graph().edges();
    assert!(edges.contains(&StepEdge {
        from: r0,
        to: a0,
        kind: StepEdgeKind::RequestToAwait,
    }));
    assert!(edges.contains(&StepEdge {
        from: r1,
        to: a1,
        kind: StepEdgeKind::RequestToAwait,
    }));
    // Generation-scoped: NO false cross-generation edges!
    assert!(!edges.contains(&StepEdge {
        from: r1,
        to: a0,
        kind: StepEdgeKind::RequestToAwait,
    }));

    let bound = art.bind(InvocationId(77), vec![]).unwrap();
    let mut mem = SimMemory::default();
    mem.insert_u64(slot_tensor, vec![1], vec![0]);
    mem.insert_f32(status_tensor, vec![1], vec![0.0]);
    let mut events = HashMap::new();
    events.insert(a0, ProtocolEvent::Success { generation: 0 });
    events.insert(a1, ProtocolEvent::Success { generation: 1 });
    let (trace, receipt) =
        simulate_step_graph(&bound, &mut mem, &events, vec![], Some(25.0), 20.0, 20.0)
            .expect("lookahead RequestPages/AwaitPages simulation succeeds");
    assert_eq!(trace.protocol_succeeded, 2);
    assert_eq!(trace.slot_reuses_while_issued, 1);
    assert_eq!(receipt.released_leases(), 2);

    // (b) Same mechanism for sequential streamed MoE expert prefetch (cross-generation slot reuse, reusable=false):
    let mut moe_b = PlanBuilder::new(&prog, vulkan_target(vec![]));
    let mr1 = moe_b.push_request_pages(make_page(10, 1, false));
    let ma1 = moe_b.push_await_pages(make_page(10, 1, false));
    let mk1 = moe_b
        .push_kernel(make_k(0), grid.clone(), [64, 1, 1], budget)
        .unwrap();
    let mr2 = moe_b.push_request_pages(make_page(11, 1, false));
    let ma2 = moe_b.push_await_pages(make_page(11, 1, false));
    let mk2 = moe_b
        .push_kernel(make_k(1), grid.clone(), [64, 1, 1], budget)
        .unwrap();
    moe_b.push_edge(mr1, ma1, StepEdgeKind::SplitAtPublication);
    moe_b.push_edge(ma1, mk1, StepEdgeKind::Data);
    moe_b.push_edge(mk1, mr2, StepEdgeKind::Data);
    moe_b.push_edge(mr2, ma2, StepEdgeKind::SplitAtPublication);
    moe_b.push_edge(ma2, mk2, StepEdgeKind::Data);
    let moe_art = moe_b
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 2,
        })
        .expect("sequential MoE expert slot reuse across generations must succeed");
    let moe_bound = moe_art.bind(InvocationId(78), vec![]).unwrap();
    let mut moe_events = HashMap::new();
    moe_events.insert(ma1, ProtocolEvent::Success { generation: 10 });
    moe_events.insert(ma2, ProtocolEvent::Success { generation: 11 });
    let (moe_trace, _) =
        simulate_step_graph(&moe_bound, &mut mem, &moe_events, vec![], Some(20.0), 15.0, 15.0)
            .expect("sequential MoE prefetch simulation succeeds");
    assert_eq!(moe_trace.protocol_succeeded, 2);
    assert_eq!(moe_trace.slot_reuses_while_issued, 0);

    // (c) Deadlock rejection: same-generation AwaitPages -> RequestPages creates a cycle!
    let mut dead_b = PlanBuilder::new(&prog, vulkan_target(vec![]));
    let dr = dead_b.push_request_pages(make_page(5, 2, true));
    let da = dead_b.push_await_pages(make_page(5, 2, true));
    dead_b.push_kernel(make_k(0), grid.clone(), [64, 1, 1], budget).unwrap();
    dead_b.push_kernel(make_k(1), grid.clone(), [64, 1, 1], budget).unwrap();
    dead_b.push_edge(da, dr, StepEdgeKind::Data);
    assert!(
        dead_b
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 1,
            })
            .is_err(),
        "await-before-request deadlock cycle MUST be rejected"
    );

    // (d) Orphan AwaitPages without matching RequestPages MUST fail closed!
    let mut orphan_b = PlanBuilder::new(&prog, cuda_target(vec![]));
    let _oa = orphan_b.push_await_pages(make_page(99, 2, true));
    orphan_b.push_kernel(make_k(0), grid.clone(), [64, 1, 1], budget).unwrap();
    orphan_b.push_kernel(make_k(1), grid, [64, 1, 1], budget).unwrap();
    assert!(
        orphan_b
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 1,
            })
            .is_err(),
        "orphan AwaitPages without matching RequestPages MUST be rejected"
    );
}

// ============================================================================
// 11. Astra Gate 1 Exit: Exact Fma vs Mul+Add, Factorization-Driven ChunkedWy,
//     and Fail-Closed Unresolved Programs
// ============================================================================

#[test]
fn exact_simulator_distinguishes_fma_vs_mul_add_wy_traverses_factorization_and_unresolved_fails() {
    let grid = DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]);
    let budget = ResourceBudget {
        regs_per_thread: 32,
        smem_bytes: 0,
        min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
    };

    // (a) Exact simulator distinguishes Fma (a.mul_add(b, c)) vs Mul+Add ((a * b) + c) bit-for-bit!
    // Choose a = 1 + 3*2^-23, b = 1 + 3*2^-23, c = -1.0 where FMA != Mul+Add in IEEE-754 f32.
    let a = f32::from_bits(0x3f80_0003);
    let b = f32::from_bits(0x3f80_0003);
    let c = -1.0f32;
    let ref_fma = a.mul_add(b, c);
    let ref_mul_add = (a * b) + c;
    assert_ne!(
        ref_fma.to_bits(),
        ref_mul_add.to_bits(),
        "test inputs must distinguish FMA from separate Mul+Add"
    );

    let run_exact_expr = |use_fma: bool| -> f32 {
        let mut stmts = vec![
            (
                StmtId(1),
                Stmt::Load {
                    scope: ControlScopeId(0),
                    dst: ValId(1),
                    tensor: TensorId(0),
                    indices: vec![u32_lit(0)],
                    dtype: DType::F32,
                    component: None,
                },
            ),
            (
                StmtId(2),
                Stmt::Load {
                    scope: ControlScopeId(0),
                    dst: ValId(2),
                    tensor: TensorId(1),
                    indices: vec![u32_lit(0)],
                    dtype: DType::F32,
                    component: None,
                },
            ),
            (
                StmtId(3),
                Stmt::Load {
                    scope: ControlScopeId(0),
                    dst: ValId(3),
                    tensor: TensorId(2),
                    indices: vec![u32_lit(0)],
                    dtype: DType::F32,
                    component: None,
                },
            ),
        ];
        if use_fma {
            stmts.push((
                StmtId(4),
                Stmt::Let {
                    dst: ValId(4),
                    dtype: DType::F32,
                    expr: PureExpr::Fma {
                        a: Box::new(PureExpr::Val(ValId(1))),
                        b: Box::new(PureExpr::Val(ValId(2))),
                        c: Box::new(PureExpr::Val(ValId(3))),
                        dtype: DType::F32,
                    },
                },
            ));
        } else {
            stmts.push((
                StmtId(4),
                Stmt::Let {
                    dst: ValId(5),
                    dtype: DType::F32,
                    expr: PureExpr::Binary {
                        op: PureBinaryOp::Mul,
                        lhs: Box::new(PureExpr::Val(ValId(1))),
                        rhs: Box::new(PureExpr::Val(ValId(2))),
                        dtype: DType::F32,
                    },
                },
            ));
            stmts.push((
                StmtId(5),
                Stmt::Let {
                    dst: ValId(4),
                    dtype: DType::F32,
                    expr: PureExpr::Binary {
                        op: PureBinaryOp::Add,
                        lhs: Box::new(PureExpr::Val(ValId(5))),
                        rhs: Box::new(PureExpr::Val(ValId(3))),
                        dtype: DType::F32,
                    },
                },
            ));
        }
        stmts.push((
            StmtId(6),
            Stmt::Store {
                scope: ControlScopeId(0),
                tensor: TensorId(3),
                indices: vec![u32_lit(0)],
                value: PureExpr::Val(ValId(4)),
            },
        ));
        let stmt_ids: Vec<StmtId> = stmts.iter().map(|(id, _)| *id).collect();
        let prog = LoopProgram {
            source_hash: if use_fma { 0xF11A } else { 0x11AD },
            params: vec![],
            tensors: vec![],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts,
                yields: vec![],
                local_scratches: Vec::new(),
            },
            result: RegionValue::Tensor(TensorId(3)),
            use_edges: vec![],
            precision: PrecisionContract::Exact,
            work_domains: vec![WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::Parallel,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            }],
        };
        let mut pb = PlanBuilder::new(&prog, cuda_target(vec![]));
        pb.push_kernel(
            ScheduledGraph {
                nodes: vec![ScheduledNode {
                    work_domains: vec![WorkDomainId(0)],
                    kind: ScheduledNodeKind::ExactOrderedParallelOut {
                        stmts: stmt_ids,
                        parallel_output_axes: vec![0],
                    },
                    mapping: gpu_mapping(),
                    outputs: vec![ResultEdge {
                        val: ValId(4),
                        residency: ValueResidency::Global(TensorId(3)),
                        consumers: vec![],
                    }],
                }],
            },
            grid.clone(),
            [32, 1, 1],
            budget,
        )
        .unwrap();
        let art = pb
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 1,
            })
            .unwrap();
        let bound = art.bind(InvocationId(1), vec![]).unwrap();
        let mut mem = SimMemory::default();
        mem.insert_f32(TensorId(0), vec![1], vec![a]);
        mem.insert_f32(TensorId(1), vec![1], vec![b]);
        mem.insert_f32(TensorId(2), vec![1], vec![c]);
        mem.insert_f32(TensorId(3), vec![1], vec![0.0]);
        simulate_step_graph(&bound, &mut mem, &HashMap::new(), vec![], Some(5.0), 5.0, 5.0)
            .expect("Exact simulation succeeds");
        mem.f32_tensors[&TensorId(3)][0]
    };

    let sim_fma = run_exact_expr(true);
    let sim_mul_add = run_exact_expr(false);
    assert_eq!(sim_fma.to_bits(), ref_fma.to_bits());
    assert_eq!(sim_mul_add.to_bits(), ref_mul_add.to_bits());
    assert_ne!(sim_fma.to_bits(), sim_mul_add.to_bits());

    // (c) Unresolved StmtId in ExactOrderedParallelOut MUST fail closed (Err)!
    let unresolved_prog = LoopProgram {
        source_hash: 0xDEAD,
        params: vec![],
        tensors: vec![],
        body: empty_block(WorkDomainId(0)),
        result: RegionValue::Tensor(TensorId(3)),
        use_edges: vec![],
        precision: PrecisionContract::Exact,
        work_domains: vec![WorkDomainRecord {
            id: WorkDomainId(0),
            kind: WorkDomainKind::Parallel,
            has_observable_side_effect: false,
            status: WorkDomainStatus::Unassigned,
        }],
    };
    let mut ub = PlanBuilder::new(&unresolved_prog, cuda_target(vec![]));
    ub.push_kernel(
        ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::ExactOrderedParallelOut {
                    stmts: vec![StmtId(42)],
                    parallel_output_axes: vec![0],
                },
                mapping: gpu_mapping(),
                outputs: vec![ResultEdge {
                    val: ValId(0),
                    residency: ValueResidency::Global(TensorId(3)),
                    consumers: vec![],
                }],
            }],
        },
        grid,
        [32, 1, 1],
        budget,
    )
    .unwrap();
    let uart = ub
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .unwrap();
    let ubound = uart.bind(InvocationId(3), vec![]).unwrap();
    let mut umem = SimMemory::default();
    let err = simulate_step_graph(&ubound, &mut umem, &HashMap::new(), vec![], Some(5.0), 5.0, 5.0)
        .expect_err("unresolved StmtId in ExactOrderedParallelOut must fail closed");
    assert!(
        err.contains("unresolved StmtId"),
        "expected unresolved StmtId error, got: {err}"
    );
}

#[test]
fn in_dispatch_omits_separate_host_wait_and_receipt_gap_distinguishes_unmeasured_positive_work() {
    let slot_tensor = TensorId(0);
    let status_tensor = TensorId(1);
    let prog = LoopProgram {
        source_hash: 0x9901,
        params: vec![],
        tensors: vec![],
        body: empty_block(WorkDomainId(0)),
        result: RegionValue::Tensor(status_tensor),
        use_edges: vec![],
        precision: PrecisionContract::default_fidelity_margin(),
        work_domains: vec![
            WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::Parallel,
                has_observable_side_effect: true,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(1),
                kind: WorkDomainKind::Parallel,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
        ],
    };
    let publish_graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::ControlOrScalar {
                block: empty_block(WorkDomainId(0)),
            },
            mapping: gpu_mapping(),
            outputs: vec![],
        }],
    };
    let consume_graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(1)],
            kind: ScheduledNodeKind::ControlOrScalar {
                block: empty_block(WorkDomainId(1)),
            },
            mapping: gpu_mapping(),
            outputs: vec![],
        }],
    };
    let wait_proto = ProtocolNode {
        slot_tensor,
        stamp_expr: PureExpr::Const(ReferenceScalar::U64(9)),
        generation: 9,
        slot_layout: SlotRingLayout::default(),
        failure_tensor: None,
        cancel_supported: true,
        slot_reusable_while_issued: true,
        on_success: empty_block(WorkDomainId(1)),
        on_failure: empty_block(WorkDomainId(1)),
    };
    let grid = DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]);

    // 1. InDispatch (CUDA): NO separate StepNode::HostWait before consumer kernel!
    let in_dispatch = plan_protocol_step(
        &prog,
        cuda_target(vec![]),
        ProtocolPublisher::Kernel {
            graph: publish_graph.clone(),
            grid: grid.clone(),
            block: [64, 1, 1],
            min_ctas_per_sm: 1,
            required_subgroup_size: Some(32),
        },
        wait_proto.clone(),
        consume_graph.clone(),
        grid.clone(),
        [64, 1, 1],
        1,
        Some(32),
        PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 2,
        },
    )
    .expect("InDispatch plan_protocol_step succeeds");

    assert_eq!(in_dispatch.placement, ProtocolPlacement::InDispatch);
    let in_nodes = in_dispatch.artifact.step_graph().nodes();
    assert_eq!(
        in_nodes.len(),
        2,
        "InDispatch must emit only [publish_kernel, consume_kernel] without a separate HostWait"
    );
    assert!(
        !in_nodes.iter().any(|n| matches!(n, StepNode::HostWait(_))),
        "InDispatch must NOT emit a separate StepNode::HostWait before the consumer kernel"
    );
    assert_eq!(in_dispatch.wait_node, in_dispatch.consume_node);
    match &in_nodes[in_dispatch.consume_node.0] {
        StepNode::Kernel(k) => assert!(
            k.in_dispatch_wait().is_some(),
            "InDispatch consumer kernel must carry its in-dispatch wait protocol"
        ),
        other => panic!("expected consumer StepNode::Kernel, got {other:?}"),
    }

    // 2. SplitAtPublication (Vulkan): separate StepNode::HostWait before consumer kernel!
    let split = plan_protocol_step(
        &prog,
        vulkan_target(vec![]),
        ProtocolPublisher::Kernel {
            graph: publish_graph,
            grid: grid.clone(),
            block: [64, 1, 1],
            min_ctas_per_sm: 1,
            required_subgroup_size: Some(32),
        },
        wait_proto,
        consume_graph,
        grid,
        [64, 1, 1],
        1,
        Some(32),
        PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 2,
        },
    )
    .expect("SplitAtPublication plan_protocol_step succeeds");

    assert_eq!(split.placement, ProtocolPlacement::SplitAtPublication);
    let split_nodes = split.artifact.step_graph().nodes();
    assert_eq!(
        split_nodes.len(),
        3,
        "SplitAtPublication must emit [publish_kernel, HostWait, consume_kernel]"
    );
    assert_ne!(split.wait_node, split.consume_node);
    assert!(
        matches!(split_nodes[split.wait_node.0], StepNode::HostWait(_)),
        "SplitAtPublication must place a separate StepNode::HostWait before consumer"
    );

    // 3. RetirementReceipt::execution_gap(): unmeasured positive work -> Unknown,
    //    genuinely zero traffic -> ZeroWorkOverheadNs.
    let bound = in_dispatch.artifact.bind(InvocationId(77), vec![]).unwrap();
    let unmeasured_positive = bound.retire(
        Some(42.0),
        0.0,
        0.0,
        vec![TensorTraffic {
            tensor: TensorId(0),
            read_bytes: 1024,
            write_bytes: 0,
        }],
        0,
        0,
    );
    assert_eq!(
        unmeasured_positive.execution_gap(),
        ExecutionGap::Unknown,
        "unmeasured positive work (total_bytes > 0 with zero floor bounds) must return Unknown"
    );

    let zero_empty = bound.retire(Some(42.0), 0.0, 0.0, vec![], 0, 0);
    assert_eq!(
        zero_empty.execution_gap(),
        ExecutionGap::ZeroWorkOverheadNs(42.0),
        "genuinely zero traffic (empty) must return ZeroWorkOverheadNs"
    );

    let zero_explicit = bound.retire(
        Some(19.5),
        0.0,
        0.0,
        vec![TensorTraffic {
            tensor: TensorId(0),
            read_bytes: 0,
            write_bytes: 0,
        }],
        0,
        0,
    );
    assert_eq!(
        zero_explicit.execution_gap(),
        ExecutionGap::ZeroWorkOverheadNs(19.5),
        "genuinely zero traffic (0 read + 0 write bytes) must return ZeroWorkOverheadNs"
    );

    // 4. Compute-only positive work (total_bytes == 0 && flops > 0) with unmeasured
    //    floor bounds must return ExecutionGap::Unknown (never ZeroWorkOverheadNs).
    let compute_only_unmeasured = bound.retire_with_work(
        Some(42.0),
        0.0,
        0.0,
        vec![],
        1024,
        0,
        0,
    );
    assert_eq!(compute_only_unmeasured.flops(), 1024);
    assert_eq!(
        compute_only_unmeasured.execution_gap(),
        ExecutionGap::Unknown,
        "compute-only unmeasured positive work (total_bytes == 0 && flops > 0) must return Unknown"
    );

    let zero_work_with_api = bound.retire_with_work(Some(17.0), 0.0, 0.0, vec![], 0, 0, 0);
    assert_eq!(
        zero_work_with_api.execution_gap(),
        ExecutionGap::ZeroWorkOverheadNs(17.0),
        "zero bytes and zero flops must still return ZeroWorkOverheadNs"
    );
}

#[test]
fn push_kernel_rejects_invalid_reduction_block_sizes() {
    let prog = LoopProgram {
        source_hash: 0x9902,
        params: vec![],
        tensors: vec![],
        body: empty_block(WorkDomainId(0)),
        result: RegionValue::Tensor(TensorId(0)),
        use_edges: vec![],
        precision: PrecisionContract::default_fidelity_margin(),
        work_domains: vec![WorkDomainRecord {
            id: WorkDomainId(0),
            kind: WorkDomainKind::Contraction,
            has_observable_side_effect: false,
            status: WorkDomainStatus::Unassigned,
        }],
    };
    let grid = DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]);
    let budget = ResourceBudget {
        regs_per_thread: 32,
        smem_bytes: 0,
        min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
    };
    let contract_graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![],
                recipes: vec![],
                tile_m: 16,
                tile_n: 16,
                tile_k: 16,
                stages: 1,
                use_cp_async: false,
                streaming_loads: false,
                smem_swizzle: None,
            },
            mapping: gpu_mapping(),
            outputs: vec![],
        }],
    };

    // block[0] = 48 (> subgroup_size 32, not a multiple of 32) MUST be rejected.
    let mut pb = PlanBuilder::new(&prog, cuda_target(vec![]));
    let err_48 = pb
        .push_kernel(contract_graph.clone(), grid.clone(), [48, 1, 1], budget)
        .expect_err("block[0]=48 on Contract with subgroup_size=32 must be rejected");
    assert!(
        err_48.contains("multiple of subgroup_size"),
        "unexpected error for block=48: {err_48}"
    );

    // block[0] = 24 (< subgroup_size 32, not a power of 2) MUST be rejected.
    let err_24 = pb
        .push_kernel(contract_graph.clone(), grid.clone(), [24, 1, 1], budget)
        .expect_err("block[0]=24 on Contract with subgroup_size=32 must be rejected");
    assert!(
        err_24.contains("power of two"),
        "unexpected error for block=24: {err_24}"
    );

    // Transactional: neither rejected push leaked domain coverage.
    pb.push_kernel(contract_graph, grid, [64, 1, 1], budget)
        .expect("valid block[0]=64 (multiple of 32) must succeed after rejected attempts");
    pb.finish(PlanOptimality::ExactWithinDomain {
        treewidth: 1,
        states: 1,
    })
    .expect("finish succeeds after valid Contract push");
}

#[test]
fn in_dispatch_wait_skips_consumer_body_on_cancel_and_indexes_multi_slot_ring() {

    let slot_tensor = TensorId(0);
    let out_tensor = TensorId(1);
    let prog = LoopProgram {
        source_hash: 0x80a1,
        params: vec![],
        tensors: vec![],
        body: empty_block(WorkDomainId(0)),
        result: RegionValue::Tensor(out_tensor),
        work_domains: vec![WorkDomainRecord {
            id: WorkDomainId(0),
            kind: WorkDomainKind::ControlLoop,
            status: WorkDomainStatus::Unassigned,
            has_observable_side_effect: true,
        }],
        use_edges: vec![],
        precision: PrecisionContract::default_fidelity_margin(),
    };

    let make_store_block = |val: f32, stmt_id: u32| Block {
        domain: WorkDomainId(0),
        scope: ControlScopeId(0),
        params: vec![],
        stmts: vec![(
            StmtId(stmt_id),
            Stmt::Store {
                scope: ControlScopeId(0),
                tensor: out_tensor,
                indices: vec![u32_lit(0)],
                value: f32_lit(val),
            },
        )],
        yields: vec![],
        local_scratches: Vec::new(),
    };

    // Consumer kernel body stores 1.0; on_failure stores 2.0.
    let consume_graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::ControlOrScalar {
                block: make_store_block(1.0, 1),
            },
            mapping: gpu_mapping(),
            outputs: vec![],
        }],
    };
    let grid = DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]);
    let budget = ResourceBudget {
        regs_per_thread: 32,
        smem_bytes: 0,
        min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
    };

    let make_proto = |q: u64, slot_layout: SlotRingLayout| ProtocolNode {
        slot_tensor,
        stamp_expr: PureExpr::Const(ReferenceScalar::U64(q)),
        generation: q,
        slot_layout,
        failure_tensor: None,
        cancel_supported: true,
        slot_reusable_while_issued: true,
        on_success: empty_block(WorkDomainId(0)),
        on_failure: make_store_block(2.0, 2),
    };

    // (a) When InDispatch wait fails or cancels, consumer body (which stores 1.0)
    //     MUST be skipped and on_failure (which stores 2.0) runs instead!
    let mut pb_cancel = PlanBuilder::new(&prog, cuda_target(vec![]));
    let k_cancel = pb_cancel
        .push_kernel_with_in_dispatch_wait(
            consume_graph.clone(),
            grid.clone(),
            [64, 1, 1],
            budget,
            make_proto(1, SlotRingLayout::default()),
        )
        .expect("push_kernel_with_in_dispatch_wait succeeds");
    let art_cancel = pb_cancel
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish succeeds");

    for (label, event) in [
        ("Cancelled", ProtocolEvent::Cancelled),
        (
            "Failure",
            ProtocolEvent::Failure {
                code: 1 | (1u64 << 63),
            },
        ),
    ] {
        let bound = art_cancel.bind(InvocationId(1), vec![]).unwrap();
        let mut mem = SimMemory::default();
        mem.insert_f32(out_tensor, vec![1], vec![0.0]);
        let mut events = HashMap::new();
        events.insert(k_cancel, event);
        let (trace, receipt) =
            simulate_step_graph(&bound, &mut mem, &events, vec![], Some(5.0), 5.0, 5.0).unwrap();
        assert_eq!(
            mem.f32_tensors[&out_tensor][0], 2.0,
            "{label}: InDispatch wait must skip consumer body (1.0) and keep on_failure (2.0)"
        );
        if matches!(event, ProtocolEvent::Cancelled) {
            assert_eq!(trace.protocol_cancelled, 1);
            assert_eq!(receipt.cancelled_waits(), 1);
        } else {
            assert_eq!(trace.protocol_failed, 1);
        }
    }

    // (b) Multi-slot ring (`flight_slots = 2`, `q = 1`):
    //     Slot 0 is withdrawn (`req = 999 != 1, ans = 0`),
    //     Slot 1 succeeded (`req = 1, ans = 1`).
    //     Simulator must select slot `1 = q % 2` and execute the consumer body (output == 1.0)!
    let ring_layout = SlotRingLayout {
        flight_slots: 2,
        slot_stride_bytes: 16,
        req_offset_bytes: 0,
        ans_offset_bytes: 8,
    };
    let mut pb_ring = PlanBuilder::new(&prog, cuda_target(vec![]));
    let _k_ring = pb_ring
        .push_kernel_with_in_dispatch_wait(
            consume_graph.clone(),
            grid.clone(),
            [64, 1, 1],
            budget,
            make_proto(1, ring_layout),
        )
        .expect("push_kernel_with_in_dispatch_wait succeeds with 2-slot layout");
    let art_ring = pb_ring
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish succeeds");

    let bound_ring = art_ring.bind(InvocationId(2), vec![]).unwrap();
    let mut mem_ring = SimMemory::default();
    mem_ring.insert_u64(slot_tensor, vec![4], vec![999, 0, 1, 1]);
    mem_ring.insert_f32(out_tensor, vec![1], vec![0.0]);
    let (trace_ring, _) = simulate_step_graph(
        &bound_ring,
        &mut mem_ring,
        &HashMap::new(),
        vec![],
        Some(5.0),
        5.0,
        5.0,
    )
    .expect("slot 1 = q % 2 succeeded in 2-slot ring");
    assert_eq!(trace_ring.protocol_succeeded, 1);
    assert_eq!(trace_ring.protocol_cancelled, 0);
    assert_eq!(
        mem_ring.f32_tensors[&out_tensor][0], 1.0,
        "slot 1 = q % 2 succeeded so consumer body must execute and store 1.0"
    );

    // And with `q = 0` on the same 2-slot buffer (slot 0 withdrawn: req = 999 != 0),
    // simulator selects slot `0 = 0 % 2`, observes Cancelled, and skips consumer body!
    let mut pb_slot0 = PlanBuilder::new(&prog, cuda_target(vec![]));
    let _k_slot0 = pb_slot0
        .push_kernel_with_in_dispatch_wait(
            consume_graph,
            grid,
            [64, 1, 1],
            budget,
            make_proto(0, ring_layout),
        )
        .expect("push_kernel_with_in_dispatch_wait succeeds for q=0");
    let art_slot0 = pb_slot0
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish succeeds");
    let bound_slot0 = art_slot0.bind(InvocationId(3), vec![]).unwrap();
    let mut mem_slot0 = SimMemory::default();
    mem_slot0.insert_u64(slot_tensor, vec![4], vec![999, 0, 1, 1]);
    mem_slot0.insert_f32(out_tensor, vec![1], vec![0.0]);
    let (trace_slot0, receipt_slot0) = simulate_step_graph(
        &bound_slot0,
        &mut mem_slot0,
        &HashMap::new(),
        vec![],
        Some(5.0),
        5.0,
        5.0,
    )
    .expect("slot 0 = 0 % 2 withdrawn -> Cancelled");
    assert_eq!(trace_slot0.protocol_cancelled, 1);
    assert_eq!(receipt_slot0.cancelled_waits(), 1);
    assert_eq!(
        mem_slot0.f32_tensors[&out_tensor][0], 2.0,
        "slot 0 withdrawn must skip consumer body (1.0) and store on_failure (2.0)"
    );
}

#[test]
fn split_at_publication_host_wait_failure_or_cancel_skips_downstream_consumer() {
    // Astra mhvydc #2: for `SplitAtPublication`, when `StepNode::HostWait`
    // fails or cancels, the downstream consumer kernel MUST be skipped (matching
    // `InDispatch` cancellation semantics), while on `Success` it executes normally.
    let slot_tensor = TensorId(60);
    let out_tensor = TensorId(61);

    let make_store_block = |val: f32, stmt_id: u32, domain: WorkDomainId| Block {
        scope: ControlScopeId(stmt_id),
        domain,
        params: vec![],
        stmts: vec![(
            StmtId(stmt_id),
            Stmt::Store {
                scope: ControlScopeId(stmt_id),
                tensor: out_tensor,
                indices: vec![u32_lit(0)],
                value: f32_lit(val),
            },
        )],
        yields: vec![],
        local_scratches: Vec::new(),
    };

    let prog = LoopProgram {
        source_hash: 0x5917,
        params: vec![],
        tensors: vec![],
        body: empty_block(WorkDomainId(0)),
        result: RegionValue::Tensor(out_tensor),
        use_edges: vec![],
        precision: PrecisionContract::default_fidelity_margin(),
        work_domains: vec![
            WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: true,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(1),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: true,
                status: WorkDomainStatus::Unassigned,
            },
        ],
    };

    let publish_graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::ControlOrScalar {
                block: empty_block(WorkDomainId(0)),
            },
            mapping: gpu_mapping(),
            outputs: vec![],
        }],
    };
    // Consumer body stores 1.0 into out_tensor[0]; on_failure stores 2.0.
    let consume_graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(1)],
            kind: ScheduledNodeKind::ControlOrScalar {
                block: make_store_block(1.0, 1, WorkDomainId(1)),
            },
            mapping: gpu_mapping(),
            outputs: vec![],
        }],
    };
    let proto = ProtocolNode {
        slot_tensor,
        stamp_expr: u64_lit(7),
        generation: 7,
        slot_layout: SlotRingLayout::default(),
        failure_tensor: None,
        cancel_supported: true,
        slot_reusable_while_issued: true,
        on_success: empty_block(WorkDomainId(0)),
        on_failure: make_store_block(2.0, 2, WorkDomainId(0)),
    };
    let grid = DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]);

    let planned = plan_protocol_step(
        &prog,
        vulkan_target(vec![]),
        ProtocolPublisher::Kernel {
            graph: publish_graph,
            grid: grid.clone(),
            block: [64, 1, 1],
            min_ctas_per_sm: 1,
            required_subgroup_size: Some(32),
        },
        proto,
        consume_graph,
        grid,
        [64, 1, 1],
        1,
        Some(32),
        PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 2,
        },
    )
    .expect("plan_protocol_step succeeds for SplitAtPublication");

    assert_eq!(planned.placement, ProtocolPlacement::SplitAtPublication);

    // (a) Cancelled and Failure MUST skip the downstream consumer kernel (keeping 2.0 from on_failure).
    for (label, event) in [
        ("Cancelled", ProtocolEvent::Cancelled),
        (
            "Failure",
            ProtocolEvent::Failure {
                code: 7 | (1u64 << 63),
            },
        ),
    ] {
        let bound = planned.artifact.bind(InvocationId(1), vec![]).unwrap();
        let mut mem = SimMemory::default();
        mem.insert_f32(out_tensor, vec![1], vec![0.0]);
        mem.insert_u64(slot_tensor, vec![1], vec![0]);
        let mut events = HashMap::new();
        events.insert(planned.wait_node, event);
        let (trace, receipt) =
            simulate_step_graph(&bound, &mut mem, &events, vec![], Some(5.0), 5.0, 5.0).unwrap();
        assert_eq!(
            mem.f32_tensors[&out_tensor][0], 2.0,
            "{label}: SplitAtPublication HostWait must skip downstream consumer kernel (1.0) and keep on_failure (2.0)"
        );
        if matches!(event, ProtocolEvent::Cancelled) {
            assert_eq!(trace.protocol_cancelled, 1);
            assert_eq!(receipt.cancelled_waits(), 1);
        } else {
            assert_eq!(trace.protocol_failed, 1);
        }
    }

    // (b) Success MUST execute the downstream consumer kernel (storing 1.0).
    {
        let bound = planned.artifact.bind(InvocationId(2), vec![]).unwrap();
        let mut mem = SimMemory::default();
        mem.insert_f32(out_tensor, vec![1], vec![0.0]);
        mem.insert_u64(slot_tensor, vec![1], vec![0]);
        let mut events = HashMap::new();
        events.insert(planned.wait_node, ProtocolEvent::Success { generation: 7 });
        let (trace, _) =
            simulate_step_graph(&bound, &mut mem, &events, vec![], Some(5.0), 5.0, 5.0).unwrap();
        assert_eq!(trace.protocol_succeeded, 1);
        assert_eq!(
            mem.f32_tensors[&out_tensor][0], 1.0,
            "Success: SplitAtPublication HostWait must execute downstream consumer kernel (1.0)"
        );
    }
}

#[test]
fn plan_protocol_step_two_slot_ring_matches_across_in_dispatch_and_split_at_publication() {
    // Single-owner `ProtocolNode::slot_layout` parity: plan BOTH `InDispatch` (CUDA)
    // and `SplitAtPublication` (Vulkan) through `plan_protocol_step` on the exact
    // same 2-slot `ProtocolNode` (`flight_slots = 2`, `q = 1`, slot 0 withdrawn,
    // slot 1 answered) and prove both placements execute identically!
    let slot_tensor = TensorId(70);
    let out_tensor = TensorId(71);

    let make_store_block = |val: f32, stmt_id: u32, domain: WorkDomainId| Block {
        scope: ControlScopeId(stmt_id),
        domain,
        params: vec![],
        stmts: vec![(
            StmtId(stmt_id),
            Stmt::Store {
                scope: ControlScopeId(stmt_id),
                tensor: out_tensor,
                indices: vec![u32_lit(0)],
                value: f32_lit(val),
            },
        )],
        yields: vec![],
        local_scratches: Vec::new(),
    };

    let prog = LoopProgram {
        source_hash: 0x2510,
        params: vec![],
        tensors: vec![],
        body: empty_block(WorkDomainId(0)),
        result: RegionValue::Tensor(out_tensor),
        use_edges: vec![],
        precision: PrecisionContract::default_fidelity_margin(),
        work_domains: vec![
            WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: true,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(1),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: true,
                status: WorkDomainStatus::Unassigned,
            },
        ],
    };

    let publish_graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::ControlOrScalar {
                block: empty_block(WorkDomainId(0)),
            },
            mapping: gpu_mapping(),
            outputs: vec![],
        }],
    };
    let consume_graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(1)],
            kind: ScheduledNodeKind::ControlOrScalar {
                block: make_store_block(1.0, 1, WorkDomainId(1)),
            },
            mapping: gpu_mapping(),
            outputs: vec![],
        }],
    };
    let two_slot_layout = SlotRingLayout {
        flight_slots: 2,
        slot_stride_bytes: 16,
        req_offset_bytes: 0,
        ans_offset_bytes: 8,
    };
    let proto_q1 = ProtocolNode {
        slot_tensor,
        stamp_expr: u64_lit(1),
        generation: 1,
        slot_layout: two_slot_layout,
        failure_tensor: None,
        cancel_supported: true,
        slot_reusable_while_issued: true,
        on_success: empty_block(WorkDomainId(0)),
        on_failure: make_store_block(2.0, 2, WorkDomainId(0)),
    };
    let grid = DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]);

    let cuda_plan = plan_protocol_step(
        &prog,
        cuda_target(vec![]),
        ProtocolPublisher::Kernel {
            graph: publish_graph.clone(),
            grid: grid.clone(),
            block: [64, 1, 1],
            min_ctas_per_sm: 1,
            required_subgroup_size: Some(32),
        },
        proto_q1.clone(),
        consume_graph.clone(),
        grid.clone(),
        [64, 1, 1],
        1,
        Some(32),
        PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 2,
        },
    )
    .expect("CUDA InDispatch plan succeeds");
    assert_eq!(cuda_plan.placement, ProtocolPlacement::InDispatch);

    let vulkan_plan = plan_protocol_step(
        &prog,
        vulkan_target(vec![]),
        ProtocolPublisher::Kernel {
            graph: publish_graph,
            grid: grid.clone(),
            block: [64, 1, 1],
            min_ctas_per_sm: 1,
            required_subgroup_size: Some(32),
        },
        proto_q1,
        consume_graph,
        grid,
        [64, 1, 1],
        1,
        Some(32),
        PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 2,
        },
    )
    .expect("Vulkan SplitAtPublication plan succeeds");
    assert_eq!(vulkan_plan.placement, ProtocolPlacement::SplitAtPublication);

    // Slot 0 withdrawn (`req = 999, ans = 0`), slot 1 answered (`req = 1, ans = 1`).
    // Both placements read `proto.slot_layout` (slot 1 = 1 % 2) and produce identical results!
    let run_on_two_slot_ring = |plan: &PlannedProtocolStep, label: &str| {
        let bound = plan.artifact.bind(InvocationId(10), vec![]).unwrap();
        let mut mem = SimMemory::default();
        mem.insert_u64(slot_tensor, vec![4], vec![999, 0, 1, 1]);
        mem.insert_f32(out_tensor, vec![1], vec![0.0]);
        let (trace, receipt) = simulate_step_graph(
            &bound,
            &mut mem,
            &HashMap::new(),
            vec![],
            Some(5.0),
            5.0,
            5.0,
        )
        .unwrap_or_else(|e| panic!("{label}: simulate_step_graph failed: {e}"));
        (
            mem.f32_tensors[&out_tensor][0],
            trace.protocol_succeeded,
            trace.protocol_cancelled,
            receipt.cancelled_waits(),
        )
    };

    let cuda_res = run_on_two_slot_ring(&cuda_plan, "CUDA InDispatch");
    let vulkan_res = run_on_two_slot_ring(&vulkan_plan, "Vulkan SplitAtPublication");
    assert_eq!(cuda_res, (1.0, 1, 0, 0), "CUDA InDispatch must succeed on slot 1");
    assert_eq!(
        vulkan_res, cuda_res,
        "Vulkan SplitAtPublication HostWait must match CUDA InDispatch identically on 2-slot ProtocolNode"
    );
}

#[test]
fn runtime_stamp_expr_and_failure_tensor_parity_in_dispatch_vs_split_at_publication() {
    // Astra m37uta Hold 1 counterexample:
    // - `ProtocolNode` carries `generation = 1` AND runtime `stamp_expr = Val(q)` with `FLIGHT = 2`.
    // - Runtime binds `q = 2`: `slot0 = (req=2, ans=2)`, `slot1 = (req=999, ans=0)` (withdrawn).
    //   BOTH `InDispatch` (CUDA) and `SplitAtPublication` (Vulkan) MUST resolve `stamp_expr = 2`
    //   -> `slot0` and succeed!
    // - Failure with empty `on_failure` and `failure_tensor = Some(fail_tensor)`:
    //   `slot0 = (req=2, ans=2 | (1 << 63))`, `slot1 = withdrawn`.
    //   BOTH `InDispatch` and `SplitAtPublication` MUST write `2 | (1 << 63)` to `failure_tensor[0]`
    //   and skip the downstream consumer!
    use seismic_schedule::SimValue;

    let slot_tensor = TensorId(0);
    let out_tensor = TensorId(1);
    let fail_tensor = TensorId(2);
    let stamp_val = ValId(77);

    let empty_block = |domain: WorkDomainId| Block {
        scope: ControlScopeId(0),
        domain,
        params: vec![],
        stmts: vec![],
        yields: vec![],
        local_scratches: Vec::new(),
    };
    let make_store_block = |val: f32, stmt_id: u32, domain: WorkDomainId| Block {
        scope: ControlScopeId(stmt_id),
        domain,
        params: vec![],
        stmts: vec![(
            StmtId(stmt_id),
            Stmt::Store {
                scope: ControlScopeId(stmt_id),
                tensor: out_tensor,
                indices: vec![u32_lit(0)],
                value: f32_lit(val),
            },
        )],
        yields: vec![],
        local_scratches: Vec::new(),
    };
    let prog = LoopProgram {
        source_hash: 0x2511,
        params: vec![],
        tensors: vec![],
        body: empty_block(WorkDomainId(0)),
        result: RegionValue::Tensor(out_tensor),
        use_edges: vec![],
        precision: PrecisionContract::default_fidelity_margin(),
        work_domains: vec![
            WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: true,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(1),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: true,
                status: WorkDomainStatus::Unassigned,
            },
        ],
    };

    let publish_graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::ControlOrScalar {
                block: empty_block(WorkDomainId(0)),
            },
            mapping: gpu_mapping(),
            outputs: vec![],
        }],
    };
    let consume_graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(1)],
            kind: ScheduledNodeKind::ControlOrScalar {
                block: make_store_block(1.0, 10, WorkDomainId(1)),
            },
            mapping: gpu_mapping(),
            outputs: vec![ResultEdge {
                val: ValId(0),
                residency: ValueResidency::Global(out_tensor),
                consumers: vec![],
            }],
        }],
    };

    let two_slot_layout = SlotRingLayout {
        flight_slots: 2,
        slot_stride_bytes: 16,
        req_offset_bytes: 0,
        ans_offset_bytes: 8,
    };
    let proto = ProtocolNode {
        slot_tensor,
        stamp_expr: PureExpr::Val(stamp_val),
        generation: 1,
        slot_layout: two_slot_layout,
        failure_tensor: Some(fail_tensor),
        cancel_supported: true,
        slot_reusable_while_issued: true,
        on_success: empty_block(WorkDomainId(0)),
        on_failure: empty_block(WorkDomainId(0)),
    };
    let grid = DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]);

    let cuda_plan = plan_protocol_step(
        &prog,
        cuda_target(vec![]),
        ProtocolPublisher::Kernel {
            graph: publish_graph.clone(),
            grid: grid.clone(),
            block: [32, 1, 1],
            min_ctas_per_sm: 1,
            required_subgroup_size: Some(32),
        },
        proto.clone(),
        consume_graph.clone(),
        grid.clone(),
        [32, 1, 1],
        1,
        Some(32),
        PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 2,
        },
    )
    .expect("CUDA InDispatch plan succeeds");
    assert_eq!(cuda_plan.placement, ProtocolPlacement::InDispatch);

    let vulkan_plan = plan_protocol_step(
        &prog,
        vulkan_target(vec![]),
        ProtocolPublisher::Kernel {
            graph: publish_graph,
            grid: grid.clone(),
            block: [32, 1, 1],
            min_ctas_per_sm: 1,
            required_subgroup_size: Some(32),
        },
        proto,
        consume_graph,
        grid,
        [32, 1, 1],
        1,
        Some(32),
        PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 2,
        },
    )
    .expect("Vulkan SplitAtPublication plan succeeds");
    assert_eq!(vulkan_plan.placement, ProtocolPlacement::SplitAtPublication);

    let run_case = |plan: &PlannedProtocolStep, slots: Vec<u64>, label: &str| {
        let bound = plan.artifact.bind(InvocationId(20), vec![]).unwrap();
        let mut mem = SimMemory::default();
        mem.bind_scalar(stamp_val, SimValue::U64(2));
        mem.insert_u64(slot_tensor, vec![4], slots);
        mem.insert_f32(out_tensor, vec![1], vec![0.0]);
        mem.insert_u64(fail_tensor, vec![1], vec![0]);
        let (trace, _receipt) = simulate_step_graph(
            &bound,
            &mut mem,
            &HashMap::new(),
            vec![],
            Some(5.0),
            5.0,
            5.0,
        )
        .unwrap_or_else(|e| panic!("{label}: simulate_step_graph failed: {e}"));
        (
            mem.f32_tensors[&out_tensor][0],
            mem.u64_tensors[&fail_tensor][0],
            trace.protocol_succeeded,
            trace.protocol_failed,
            trace.protocol_cancelled,
        )
    };

    // Case A: q=2 -> slot0=(2,2), slot1=(999,0) withdrawn -> BOTH succeed on slot0!
    let cuda_ok = run_case(&cuda_plan, vec![2, 2, 999, 0], "CUDA InDispatch success");
    let vulkan_ok = run_case(
        &vulkan_plan,
        vec![2, 2, 999, 0],
        "Vulkan SplitAtPublication success",
    );
    assert_eq!(cuda_ok, (1.0, 0, 1, 0, 0));
    assert_eq!(vulkan_ok, cuda_ok);

    // Case B: q=2 -> slot0=(2, 2 | (1<<63)), slot1=(999,0) withdrawn, empty on_failure ->
    // BOTH write failure_tensor[0] = 2 | (1<<63) and skip consumer (out == 0.0)!
    let fail_code = 2u64 | (1u64 << 63);
    let cuda_fail = run_case(
        &cuda_plan,
        vec![2, fail_code, 999, 0],
        "CUDA InDispatch failure",
    );
    let vulkan_fail = run_case(
        &vulkan_plan,
        vec![2, fail_code, 999, 0],
        "Vulkan SplitAtPublication failure",
    );
    assert_eq!(cuda_fail, (0.0, fail_code, 0, 1, 0));
    assert_eq!(vulkan_fail, cuda_fail);
}
