use std::collections::HashMap;

use seismic_lang::intrinsics::AtomicOp;
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::types::DType;
use seismic_loop_ir::{
    AdmitContract, AxisId, Block, ControlScopeId, LoopProgram, MemoryOrdering, PhysicalView,
    PureBinaryOp, PureExpr, RegionValue, Stmt, StmtId, StorageAccess, StorageId, SymExpr,
    SyncScope, TensorDecl, TensorId, TensorRole, ValId, WorkDomainId, WorkDomainKind,
    WorkDomainRecord, WorkDomainStatus,
};
use seismic_operand::{
    BindRequirement, DecodePlacement, ExecutableOperandRecipe, MmaElem, MmaSpec, OperandFormat,
    OperandView,
};
use seismic_schedule::{
    check_contraction_budget, check_fusion_admission, compute_attention_partition_state,
    compute_tensor_traffic, estimate_kernel_resources, eval_partial_merge, eval_serial_recurrence,
    eval_wy_chunk, factorize_linear_recurrence, online_softmax_merge, partition_and_fuse_stages,
    plan_contraction, plan_protocol_step, serial_softmax_attention, simulate_step_graph,
    solve_bounded_treewidth_dp, split_k_sum_merge, AffineIntraTilePerm, BoundTensorView,
    ContractionRoofline, ContractionStrategy, DispatchGrid, DpEdge, DpOp, ExecutionGap,
    ExecutionMapping, FusionRejectReason, FusionRule, FusionStage, InvocationId,
    LinearRecurrenceFactorization, NodeSimBinding, PageProtocolNode, PlanBuilder, PlanOptimality,
    PlannedProtocolStep, ProtocolEvent, ProtocolNode, ProtocolPlacement, ProtocolPublisher,
    ResourceBudget, ResultEdge, ScatterDisjointness, ScheduledGraph, ScheduledNode,
    ScheduledNodeKind, SimMemory, SlotRingLayout, StageAccess, StepEdge, StepEdgeKind, StepNode, TargetContext, TensorTraffic, TileSlice, ValueResidency,
    WyStep, SM120_NVFP4_MMA,
};

fn cuda_target(mmas: Vec<MmaSpec>) -> TargetContext {
    TargetContext {
        name: "sm120-cuda".to_string(),
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 16,
        max_smem_bytes_per_cta: 99 * 1024,
        max_smem_bytes_per_sm: 99 * 1024,
        max_regs_per_thread: 256,
        max_regs_per_sm: 65536,
        reg_alloc_granularity: 8,
        supported_subgroup_sizes: [32, 32],
        supported_mmas: mmas,
        supports_in_dispatch_host_poll: true,
        supports_shared_u16: true,
        max_grid_dim: None,
    }
}

fn vulkan_target(mmas: Vec<MmaSpec>) -> TargetContext {
    TargetContext {
        name: "rdna4-vulkan".to_string(),
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 16,
        max_smem_bytes_per_cta: 64 * 1024,
        max_smem_bytes_per_sm: 64 * 1024,
        max_regs_per_thread: 128,
        max_regs_per_sm: 32768,
        reg_alloc_granularity: 8,
        supported_subgroup_sizes: [32, 64],
        supported_mmas: mmas,
        supports_in_dispatch_host_poll: false,
        supports_shared_u16: true,
        max_grid_dim: None,
    }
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
        admit: AdmitContract::Standard,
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

    let nvfp4_mma = MmaSpec {
        m: 16,
        n: 8,
        k: 64,
        a: MmaElem::NvFp4,
        b: MmaElem::NvFp4,
        acc: MmaElem::F32,
        block_scaled: true,
    };
    let mut builder = PlanBuilder::new(&prog, cuda_target(vec![nvfp4_mma]));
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
        OperandView::DirectNative(MmaElem::NvFp4),
        None,
        DecodePlacement::InRegister,
        Some(nvfp4_mma),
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
        admit: AdmitContract::Standard,
        work_domains: vec![WorkDomainRecord {
            id: WorkDomainId(0),
            kind: WorkDomainKind::Contraction,
            has_observable_side_effect: false,
            status: WorkDomainStatus::Unassigned,
        }],
    };

    let nvfp4_mma = MmaSpec {
        m: 16,
        n: 8,
        k: 64,
        a: MmaElem::NvFp4,
        b: MmaElem::NvFp4,
        acc: MmaElem::F32,
        block_scaled: true,
    };
    let fmt = OperandFormat::from_registry_name("gguf_nvfp4").unwrap();
    let recipe = ExecutableOperandRecipe::try_new(
        fmt,
        OperandView::DirectNative(MmaElem::NvFp4),
        None,
        DecodePlacement::InRegister,
        Some(nvfp4_mma),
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

    let mut builder = PlanBuilder::new(&prog, target);
    builder
        .push_kernel(
            graph,
            DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
            [128, 1, 1],
            budget,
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
                    verified_proofs: vec![BindRequirement::NvFp4ScaleBit7Clear],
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
            verified_proofs: vec![BindRequirement::NvFp4ScaleBit7Clear],
        },
        BoundTensorView {
            tensor: TensorId(1),
            live_extents: vec![1024, 4096],
            generation: 10,
            verified_proofs: vec![BindRequirement::NvFp4ScaleBit7Clear],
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
            verified_proofs: vec![BindRequirement::NvFp4ScaleBit7Clear],
        },
        BoundTensorView {
            tensor: TensorId(1),
            live_extents: vec![1024, 4096],
            generation: 11,
            verified_proofs: vec![BindRequirement::NvFp4ScaleBit7Clear],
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
fn partitioned_attention_merge_with_empty_partitions_matches_serial_softmax() {
    let lanes = 4;
    let spec = online_softmax_merge(SymExpr::Const(4), ValueResidency::Register, lanes);

    // 1. Empty + Empty must yield exact identity (-inf, 0.0, 0.0...) with ZERO NaNs!
    let empty = compute_attention_partition_state(&[], &[], lanes);
    let merged_empty = eval_partial_merge(&spec, &[empty.clone(), empty.clone()]).unwrap();
    assert_eq!(merged_empty[0], f32::NEG_INFINITY);
    assert_eq!(merged_empty[1], 0.0);
    for &v in &merged_empty[2..] {
        assert!(!v.is_nan() && v == 0.0);
    }

    // 2. Partitioned attention with empty partitions interspersed:
    //    P0 = empty, P1 = 3 tokens, P2 = empty, P3 = 4 tokens.
    let scores_p1 = vec![1.2f32, -0.5, 2.7];
    let vals_p1 = vec![
        vec![0.5, -1.0, 2.0, 0.25],
        vec![1.5, 0.5, -0.5, 1.0],
        vec![-0.25, 3.0, 1.25, -2.0],
    ];
    let scores_p3 = vec![3.1f32, 0.0, -2.2, 2.9];
    let vals_p3 = vec![
        vec![2.0, 1.0, -1.5, 0.75],
        vec![-1.0, 0.25, 0.5, 3.0],
        vec![0.1, -0.2, 0.3, -0.4],
        vec![1.25, -2.5, 0.0, 1.5],
    ];

    let state_p0 = compute_attention_partition_state(&[], &[], lanes);
    let state_p1 = compute_attention_partition_state(&scores_p1, &vals_p1, lanes);
    let state_p2 = compute_attention_partition_state(&[], &[], lanes);
    let state_p3 = compute_attention_partition_state(&scores_p3, &vals_p3, lanes);

    let merged = eval_partial_merge(&spec, &[state_p0, state_p1, state_p2, state_p3]).unwrap();
    assert!(merged.iter().all(|v| !v.is_nan()));
    let merged_out: Vec<f32> = merged[2..].iter().map(|&wv| wv / merged[1]).collect();

    // Compare against exact serial softmax over all tokens concatenated.
    let mut all_scores = scores_p1;
    all_scores.extend(scores_p3);
    let mut all_vals = vals_p1;
    all_vals.extend(vals_p3);
    let serial_out = serial_softmax_attention(&all_scores, &all_vals, lanes);

    for (a, b) in merged_out.iter().zip(serial_out.iter()) {
        assert!(
            (a - b).abs() < 1e-6,
            "partitioned attention mismatch: {a} vs {b}"
        );
    }

    // 3. Split-K partial sum merge with empty & non-empty partitions.
    let split_k = split_k_sum_merge(SymExpr::Const(3), ValueResidency::Register, DType::F32);
    let sum_merged = eval_partial_merge(&split_k, &[vec![0.0], vec![12.5], vec![-3.25]]).unwrap();
    assert!((sum_merged[0] - 9.25).abs() < 1e-6);
}

// ============================================================================
// 4. Routed host-device wait: InDispatch vs SplitAtPublication
//    (success, cancellation, in-flight slot reuse, deadlock cycle rejection)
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
        admit: AdmitContract::Standard,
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
        admit: AdmitContract::Standard,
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
fn factorize_rejects_side_effects_multi_outer_product_and_nonlinear_and_verifies_zero_decay_wy() {
    let s = ValId(0);
    let alpha = ValId(1);
    let u1 = ValId(2);
    let w1 = ValId(3);
    let v1 = ValId(4);
    let u2 = ValId(5);
    let w2 = ValId(6);

    let mul = |a: PureExpr, b: PureExpr| PureExpr::Binary {
        op: PureBinaryOp::Mul,
        lhs: Box::new(a),
        rhs: Box::new(b),
        dtype: DType::F32,
    };
    let add = |a: PureExpr, b: PureExpr| PureExpr::Binary {
        op: PureBinaryOp::Add,
        lhs: Box::new(a),
        rhs: Box::new(b),
        dtype: DType::F32,
    };
    let sub = |a: PureExpr, b: PureExpr| PureExpr::Binary {
        op: PureBinaryOp::Sub,
        lhs: Box::new(a),
        rhs: Box::new(b),
        dtype: DType::F32,
    };

    // Valid rank-1 recurrence: S_next = alpha * S + u1 * (v1 - alpha * (w1 * S))
    let valid_rank1_body = Block {
        scope: ControlScopeId(0),
        domain: WorkDomainId(0),
        params: vec![],
        stmts: vec![
            (
                StmtId(0),
                Stmt::Let {
                    dst: ValId(10),
                    dtype: DType::F32,
                    expr: mul(PureExpr::Val(w1), PureExpr::Val(s)),
                },
            ),
            (
                StmtId(1),
                Stmt::Let {
                    dst: ValId(11),
                    dtype: DType::F32,
                    expr: sub(
                        PureExpr::Val(v1),
                        mul(PureExpr::Val(alpha), PureExpr::Val(ValId(10))),
                    ),
                },
            ),
            (
                StmtId(2),
                Stmt::Let {
                    dst: ValId(12),
                    dtype: DType::F32,
                    expr: add(
                        mul(PureExpr::Val(alpha), PureExpr::Val(s)),
                        mul(PureExpr::Val(u1), PureExpr::Val(ValId(11))),
                    ),
                },
            ),
        ],
        yields: vec![RegionValue::Scalar(PureExpr::Val(ValId(12)), DType::F32)],
        local_scratches: Vec::new(),
    };

    // (a) Side effect / checkpoint boundary MUST be rejected immediately!
    assert_eq!(factorize_linear_recurrence(&valid_rank1_body, s, true), None);

    // (b) Valid rank-1 with has_side_effect == false succeeds with exact (alpha, u, w, v).
    let fact = factorize_linear_recurrence(&valid_rank1_body, s, false)
        .expect("valid rank-1 recurrence must factorize");
    assert_eq!(
        fact,
        LinearRecurrenceFactorization::DiagonalPlusRank1 {
            alpha: PureExpr::Val(alpha),
            u: PureExpr::Val(u1),
            w: PureExpr::Val(w1),
            v: PureExpr::Val(v1),
        }
    );

    // (c) Sum of TWO independent outer products `alpha*S - alpha*u1*(w1*S) - alpha*u2*(w2*S)` MUST be rejected!
    let rank2_body = Block {
        scope: ControlScopeId(0),
        domain: WorkDomainId(0),
        params: vec![],
        stmts: vec![
            (
                StmtId(0),
                Stmt::Let {
                    dst: ValId(20),
                    dtype: DType::F32,
                    expr: mul(
                        mul(PureExpr::Val(alpha), PureExpr::Val(u1)),
                        mul(PureExpr::Val(w1), PureExpr::Val(s)),
                    ),
                },
            ),
            (
                StmtId(1),
                Stmt::Let {
                    dst: ValId(21),
                    dtype: DType::F32,
                    expr: mul(
                        mul(PureExpr::Val(alpha), PureExpr::Val(u2)),
                        mul(PureExpr::Val(w2), PureExpr::Val(s)),
                    ),
                },
            ),
        ],
        yields: vec![RegionValue::Scalar(
            sub(
                sub(mul(PureExpr::Val(alpha), PureExpr::Val(s)), PureExpr::Val(ValId(20))),
                PureExpr::Val(ValId(21)),
            ),
            DType::F32,
        )],
        local_scratches: Vec::new(),
    };
    assert_eq!(
        factorize_linear_recurrence(&rank2_body, s, false),
        None,
        "sum of two independent outer products must be rejected"
    );

    // (d) Nonlinear `S * S` MUST be rejected!
    let sq_body = Block {
        scope: ControlScopeId(0),
        domain: WorkDomainId(0),
        params: vec![],
        stmts: vec![],
        yields: vec![RegionValue::Scalar(
            mul(PureExpr::Val(s), PureExpr::Val(s)),
            DType::F32,
        )],
        local_scratches: Vec::new(),
    };
    assert_eq!(factorize_linear_recurrence(&sq_body, s, false), None);

    // (e) Nonlinear `p * q` where `p = w1 * S`, `q = w2 * S` MUST be rejected!
    let pq_body = Block {
        scope: ControlScopeId(0),
        domain: WorkDomainId(0),
        params: vec![],
        stmts: vec![
            (
                StmtId(0),
                Stmt::Let {
                    dst: ValId(30),
                    dtype: DType::F32,
                    expr: mul(PureExpr::Val(w1), PureExpr::Val(s)),
                },
            ),
            (
                StmtId(1),
                Stmt::Let {
                    dst: ValId(31),
                    dtype: DType::F32,
                    expr: mul(PureExpr::Val(w2), PureExpr::Val(s)),
                },
            ),
        ],
        yields: vec![RegionValue::Scalar(
            mul(PureExpr::Val(ValId(30)), PureExpr::Val(ValId(31))),
            DType::F32,
        )],
        local_scratches: Vec::new(),
    };
    assert_eq!(factorize_linear_recurrence(&pq_body, s, false), None);

    // (f) Zero-decay-safe WY block transfer matches exact serial recurrence
    //     with alpha_t = 0.0 in the middle of the chunk (and zero NaNs)!
    let s0 = vec![
        vec![0.5, -1.2, 0.3],
        vec![2.1, 0.4, -0.7],
        vec![-0.3, 1.5, 0.9],
        vec![1.0, -0.8, 1.2],
    ];
    let steps = vec![
        WyStep {
            alpha: 0.9,
            u: vec![0.3, -0.2, 0.5, 0.1],
            w: vec![0.4, 0.1, -0.3, 0.2],
            v: vec![1.0, -0.5, 0.25],
        },
        WyStep {
            alpha: 0.0, // HARD ZERO DECAY (would cause 0/0 = NaN in naive WY!)
            u: vec![-0.4, 0.6, 0.2, -0.1],
            w: vec![0.2, -0.5, 0.3, 0.4],
            v: vec![-0.75, 1.2, 0.8],
        },
        WyStep {
            alpha: 0.85,
            u: vec![0.2, 0.3, -0.4, 0.5],
            w: vec![-0.1, 0.4, 0.2, -0.3],
            v: vec![0.6, 0.1, -1.1],
        },
        WyStep {
            alpha: 0.0, // Second zero-decay reset
            u: vec![0.5, -0.1, 0.3, 0.2],
            w: vec![0.1, 0.2, 0.3, 0.4],
            v: vec![0.4, -0.2, 0.9],
        },
        WyStep {
            alpha: 0.95,
            u: vec![-0.2, 0.4, 0.1, -0.3],
            w: vec![0.3, -0.2, 0.5, 0.1],
            v: vec![1.5, -0.3, 0.7],
        },
    ];

    let serial = eval_serial_recurrence(&s0, &steps).unwrap();
    let wy = eval_wy_chunk(&s0, &steps).unwrap();
    for (r_s, r_w) in serial.iter().zip(wy.iter()) {
        for (a, b) in r_s.iter().zip(r_w.iter()) {
            assert!(!b.is_nan(), "WY produced NaN on zero-decay step!");
            assert!((a - b).abs() < 1e-12, "WY mismatch: {a} vs {b}");
        }
    }
}

// ============================================================================
// 6. Resource checks, per-tensor TensorTraffic (incl. atomic RMW), & DP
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
                stmts: vec![StmtId(0)],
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
                stmts: vec![StmtId(0)],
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
    assert_eq!(ok_budget.regs_per_thread % target.reg_alloc_granularity, 0);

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
        admit: AdmitContract::Standard,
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

    // (c) Bounded-treewidth DP: ExactWithinDomain on width-2 diamond vs CrossCutUnresolved on K5
    let diamond_ops = vec![
        DpOp { id: 0, candidate_costs: vec![10.0, 2.0] },
        DpOp { id: 1, candidate_costs: vec![1.0, 8.0] },
        DpOp { id: 2, candidate_costs: vec![1.0, 8.0] },
        DpOp { id: 3, candidate_costs: vec![2.0, 10.0] },
    ];
    let fuse_matrix = vec![vec![0.0, 5.0], vec![5.0, 0.0]];
    let diamond_edges = vec![
        DpEdge { from: 0, to: 1, transition_costs: fuse_matrix.clone() },
        DpEdge { from: 0, to: 2, transition_costs: fuse_matrix.clone() },
        DpEdge { from: 1, to: 3, transition_costs: fuse_matrix.clone() },
        DpEdge { from: 2, to: 3, transition_costs: fuse_matrix.clone() },
    ];
    let exact = solve_bounded_treewidth_dp(&diamond_ops, &diamond_edges, 2).unwrap();
    assert!(matches!(
        exact.optimality,
        PlanOptimality::ExactWithinDomain { treewidth, .. } if treewidth <= 2
    ));
    // Brute-force check over all 2^4 = 16 assignments:
    let mut brute_best = f64::INFINITY;
    for mask in 0..16usize {
        let a = [mask & 1, (mask >> 1) & 1, (mask >> 2) & 1, (mask >> 3) & 1];
        let mut c = 0.0;
        for i in 0..4 {
            c += diamond_ops[i].candidate_costs[a[i]];
        }
        for e in &diamond_edges {
            c += e.transition_costs[a[e.from]][a[e.to]];
        }
        brute_best = brute_best.min(c);
    }
    assert!((exact.total_cost - brute_best).abs() < 1e-9);

    // Complete graph K5 has treewidth 4 > max_treewidth(2) -> must honestly report CrossCutUnresolved!
    let k5_ops: Vec<DpOp> = (0..5)
        .map(|id| DpOp {
            id,
            candidate_costs: vec![1.0, 2.0],
        })
        .collect();
    let mut k5_edges = Vec::new();
    for i in 0..5 {
        for j in (i + 1)..5 {
            k5_edges.push(DpEdge {
                from: i,
                to: j,
                transition_costs: fuse_matrix.clone(),
            });
        }
    }
    let cut_res = solve_bounded_treewidth_dp(&k5_ops, &k5_edges, 2).unwrap();
    assert!(matches!(
        cut_res.optimality,
        PlanOptimality::CrossCutUnresolved { cuts } if cuts >= 1
    ));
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
            admit: AdmitContract::Standard,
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
        let nvfp4_mma = MmaSpec {
            m: 16,
            n: 8,
            k: 64,
            a: MmaElem::NvFp4,
            b: MmaElem::NvFp4,
            acc: MmaElem::F32,
            block_scaled: true,
        };
        let f32_fmt = OperandFormat::from_registry_name("f32").unwrap();
        let f32_recipe = ExecutableOperandRecipe::try_new(
            f32_fmt,
            OperandView::DirectNative(MmaElem::F32),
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
            OperandView::DirectNative(MmaElem::NvFp4),
            None,
            DecodePlacement::SharedTile,
            Some(nvfp4_mma),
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
            admit: AdmitContract::Standard,
            work_domains: vec![WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::Contraction,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            }],
        };
        let mut b = PlanBuilder::new(&prog, cuda_target(vec![nvfp4_mma]));
        b.push_kernel(
            ScheduledGraph {
                nodes: vec![ScheduledNode {
                    work_domains: vec![WorkDomainId(0)],
                    kind: ScheduledNodeKind::Contract {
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
            },
            grid.clone(),
            [128, 1, 1],
            budget,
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
            admit: AdmitContract::Exact,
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

    // (d) PartitionedReduce: fails closed when unbound, and executes real nonempty + empty
    //     online_softmax_merge matching serial_softmax_attention!
    {
        let lanes = 4usize;
        let merge_spec = online_softmax_merge(SymExpr::Const(3), ValueResidency::Register, lanes);
        let prog = LoopProgram {
            source_hash: 0xD001,
            params: vec![],
            tensors: vec![],
            body: empty_block(WorkDomainId(0)),
            result: RegionValue::Tensor(TensorId(5)),
            use_edges: vec![],
            admit: AdmitContract::Standard,
            work_domains: vec![WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::AssociativeReduce,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            }],
        };
        let mut b = PlanBuilder::new(&prog, cuda_target(vec![]));
        b.push_kernel(
            ScheduledGraph {
                nodes: vec![ScheduledNode {
                    work_domains: vec![WorkDomainId(0)],
                    kind: ScheduledNodeKind::PartitionedReduce {
                        stmts: vec![StmtId(0)],
                        merge: merge_spec,
                    },
                    mapping: gpu_mapping(),
                    outputs: vec![ResultEdge {
                        val: ValId(0),
                        residency: ValueResidency::Global(TensorId(5)),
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
        let bound = art.bind(InvocationId(30), vec![]).unwrap();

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

        let scores_a = vec![0.8f32, 2.1];
        let vals_a = vec![vec![1.0, -0.5, 0.25, 2.0], vec![-1.5, 0.75, 1.25, 0.5]];
        let scores_b = vec![-0.4f32, 1.9, 2.4];
        let vals_b = vec![
            vec![0.2, 0.4, 0.6, 0.8],
            vec![1.5, -1.0, 0.5, -0.25],
            vec![-0.5, 2.0, -1.5, 1.0],
        ];
        let p_empty = compute_attention_partition_state(&[], &[], lanes);
        let p_a = compute_attention_partition_state(&scores_a, &vals_a, lanes);
        let p_b = compute_attention_partition_state(&scores_b, &vals_b, lanes);

        let mut mem = SimMemory::default();
        mem.insert_f32(TensorId(5), vec![(2 + lanes) as u64], vec![0.0; 2 + lanes]);
        mem.bind_node(
            WorkDomainId(0),
            NodeSimBinding::PartitionedReduce {
                partitions: vec![p_empty, p_a, p_b],
                output_tensor: None,
            },
        );
        simulate_step_graph(
            &bound,
            &mut mem,
            &HashMap::new(),
            vec![],
            Some(10.0),
            10.0,
            10.0,
        )
        .expect("PartitionedReduce simulation succeeds");

        let merged = &mem.f32_tensors[&TensorId(5)];
        let actual_out: Vec<f32> = merged[2..].iter().map(|&wv| wv / merged[1]).collect();
        let mut all_scores = scores_a;
        all_scores.extend(scores_b);
        let mut all_vals = vals_a;
        all_vals.extend(vals_b);
        let serial_out = serial_softmax_attention(&all_scores, &all_vals, lanes);
        for (a, e) in actual_out.iter().zip(serial_out.iter()) {
            assert!((a - e).abs() < 1e-6, "PartitionedReduce mismatch: {a} vs {e}");
        }
    }

    // (e) ChunkedWy: fails closed when unbound, and executes real multi-chunk eval_wy_chunk
    //     (including zero-decay alpha_t = 0.0) matching eval_serial_recurrence!
    {
        let prog = LoopProgram {
            source_hash: 0xF001,
            params: vec![],
            tensors: vec![],
            body: empty_block(WorkDomainId(0)),
            result: RegionValue::Tensor(TensorId(6)),
            use_edges: vec![],
            admit: AdmitContract::Standard,
            work_domains: vec![WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::SequentialCarry,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            }],
        };
        let mut b = PlanBuilder::new(&prog, cuda_target(vec![]));
        b.push_kernel(
            ScheduledGraph {
                nodes: vec![ScheduledNode {
                    work_domains: vec![WorkDomainId(0)],
                    kind: ScheduledNodeKind::ChunkedWy {
                        stmts: vec![StmtId(0)],
                        chunk_size: 2,
                        factorization: LinearRecurrenceFactorization::DiagonalPlusRank1 {
                            alpha: PureExpr::Val(ValId(1)),
                            u: PureExpr::Val(ValId(2)),
                            w: PureExpr::Val(ValId(3)),
                            v: PureExpr::Val(ValId(4)),
                        },
                    },
                    mapping: gpu_mapping(),
                    outputs: vec![ResultEdge {
                        val: ValId(0),
                        residency: ValueResidency::Global(TensorId(6)),
                        consumers: vec![],
                    }],
                }],
            },
            grid,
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
        let bound = art.bind(InvocationId(40), vec![]).unwrap();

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

        let s0 = vec![
            vec![0.5, -1.2, 0.3],
            vec![2.1, 0.4, -0.7],
            vec![-0.3, 1.5, 0.9],
        ];
        let steps = vec![
            WyStep {
                alpha: 0.9,
                u: vec![0.3, -0.2, 0.5],
                w: vec![0.4, 0.1, -0.3],
                v: vec![1.0, -0.5, 0.25],
            },
            WyStep {
                alpha: 0.0,
                u: vec![-0.4, 0.6, 0.2],
                w: vec![0.2, -0.5, 0.3],
                v: vec![-0.75, 1.2, 0.8],
            },
            WyStep {
                alpha: 0.85,
                u: vec![0.2, 0.3, -0.4],
                w: vec![-0.1, 0.4, 0.2],
                v: vec![0.6, 0.1, -1.1],
            },
        ];
        let expected = eval_serial_recurrence(&s0, &steps).unwrap();
        let expected_flat: Vec<f32> = expected
            .iter()
            .flat_map(|row| row.iter().map(|&v| v as f32))
            .collect();

        let mut mem = SimMemory::default();
        mem.insert_f32(TensorId(6), vec![3, 3], vec![0.0; 9]);
        mem.bind_node(
            WorkDomainId(0),
            NodeSimBinding::ChunkedWy {
                initial_state: s0,
                steps,
                alpha_val: Some(ValId(1)),
                u_val: Some(ValId(2)),
                w_val: Some(ValId(3)),
                v_val: Some(ValId(4)),
                output_tensor: None,
            },
        );
        simulate_step_graph(
            &bound,
            &mut mem,
            &HashMap::new(),
            vec![],
            Some(10.0),
            10.0,
            10.0,
        )
        .expect("ChunkedWy simulation succeeds");

        let actual = &mem.f32_tensors[&TensorId(6)];
        for (a, e) in actual.iter().zip(expected_flat.iter()) {
            assert!(!a.is_nan(), "ChunkedWy produced NaN");
            assert!((a - e).abs() < 1e-6, "ChunkedWy mismatch: {a} vs {e}");
        }
    }
}

// ============================================================================
// 8. General Post-QKV ScheduledGraph Fusion Rules + split_k > 1 Anti-Fusion Cut
// ============================================================================

#[test]
fn general_post_qkv_fusion_collapses_when_split_k_1_and_cuts_when_split_k_gt_1() {
    let make_stage_node = |wd: u32, out_tensor: u32| ScheduledNode {
        work_domains: vec![WorkDomainId(wd)],
        kind: ScheduledNodeKind::ControlOrScalar {
            block: empty_block(WorkDomainId(wd)),
        },
        mapping: gpu_mapping(),
        outputs: vec![ResultEdge {
            val: ValId(wd),
            residency: ValueResidency::Global(TensorId(out_tensor)),
            consumers: vec![],
        }],
    };

    // Purely structural QKV-Proj -> QK-Norm -> RoPE -> KV-Quant (K & V disjoint slices)
    // -> Paged-KV-Scatter graph (ZERO op names!).
    // Tile width = 384 (Q=[0..128), K=[128..256), V=[256..384), head_dim=128).
    let stages_split_k_1 = vec![
        // Stage 0: Contraction root (split_k = 1, tile width 384)
        FusionStage {
            node: make_stage_node(0, 100),
            output_tile_extent: 384,
            split_k: 1,
            access: StageAccess::Root,
        },
        // Stage 1: Tile-contained reduction over Q/K slice [0..256) with reduction_extent = 128
        FusionStage {
            node: make_stage_node(1, 101),
            output_tile_extent: 256,
            split_k: 1,
            access: StageAccess::TileContainedReduction {
                producer: 0,
                reduction_extent: 128,
                slice: Some(TileSlice::new(0, 256)),
            },
        },
        // Stage 2: Intra-tile XOR pair permutation (mask=1, lane_group=128) on [0..256)
        FusionStage {
            node: make_stage_node(2, 102),
            output_tile_extent: 256,
            split_k: 1,
            access: StageAccess::IntraTilePermutation {
                producer: 1,
                permutation: AffineIntraTilePerm::XorShuffle {
                    mask: 1,
                    lane_group: 128,
                },
                slice: Some(TileSlice::new(0, 256)),
            },
        },
        // Stage 3: Disjoint slice [128..256) (K quant) on shared tile buffer 0
        FusionStage {
            node: make_stage_node(3, 103),
            output_tile_extent: 128,
            split_k: 1,
            access: StageAccess::DisjointSlice {
                buffer_id: 0,
                slice: TileSlice::new(128, 128),
                producer: Some(2),
            },
        },
        // Stage 4: Disjoint slice [256..384) (V quant) on shared tile buffer 0
        FusionStage {
            node: make_stage_node(4, 104),
            output_tile_extent: 128,
            split_k: 1,
            access: StageAccess::DisjointSlice {
                buffer_id: 0,
                slice: TileSlice::new(256, 128),
                producer: Some(0),
            },
        },
        // Stage 5: Disjoint tail scatter write consuming K (3) and V (4)
        FusionStage {
            node: make_stage_node(5, 105),
            output_tile_extent: 256,
            split_k: 1,
            access: StageAccess::DisjointScatter {
                producers: vec![3, 4],
                disjointness: ScatterDisjointness::ProvenDisjoint {
                    injective_axes: vec![0, 1],
                },
            },
        },
    ];

    let fused_plan =
        partition_and_fuse_stages(&stages_split_k_1).expect("split_k=1 fusion succeeds");
    assert_eq!(
        fused_plan.launches.len(),
        1,
        "split_k == 1 must collapse entire post-QKV chain into a single fused ScheduledGraph launch"
    );
    assert!(fused_plan.cuts.is_empty(), "expected 0 cuts for split_k == 1");

    let launch = &fused_plan.launches[0];
    assert_eq!(launch.graph.nodes.len(), 6);
    assert_eq!(launch.stage_indices, vec![0, 1, 2, 3, 4, 5]);
    // All 4 general fusion rules must have been exercised.
    let rules: Vec<FusionRule> = launch.applied_rules.iter().map(|&(_, _, r)| r).collect();
    assert!(rules.contains(&FusionRule::TileContainedReduction));
    assert!(rules.contains(&FusionRule::IntraTilePermutation));
    assert!(rules.contains(&FusionRule::DisjointSliceMerge));
    assert!(rules.contains(&FusionRule::DisjointScatterWrite));
    // Internal producer outputs promoted to Register residency (Zero Unnecessary Intermediaries).
    for prod_idx in 0..5 {
        assert_eq!(
            launch.graph.nodes[prod_idx].outputs[0].residency,
            ValueResidency::Register,
            "internal producer {prod_idx} must stay in registers when fused"
        );
    }
    // Tail scatter output remains Global.
    assert_eq!(
        launch.graph.nodes[5].outputs[0].residency,
        ValueResidency::Global(TensorId(105))
    );

    // Now test the EXACT same graph with split_k = 4 + PartialMerge:
    // MUST split cleanly at the split_k > 1 merge boundary into 2 launches!
    let stages_split_k_4 = vec![
        // Stage 0: Partial contraction (split_k = 4)
        FusionStage {
            node: make_stage_node(0, 200),
            output_tile_extent: 384,
            split_k: 4,
            access: StageAccess::Root,
        },
        // Stage 1: Partial merge completing the split_k = 4 reduction
        FusionStage {
            node: ScheduledNode {
                work_domains: vec![WorkDomainId(1)],
                kind: ScheduledNodeKind::PartitionedReduce {
                    stmts: vec![StmtId(1)],
                    merge: split_k_sum_merge(
                        SymExpr::Const(4),
                        ValueResidency::Global(TensorId(200)),
                        DType::F32,
                    ),
                },
                mapping: gpu_mapping(),
                outputs: vec![ResultEdge {
                    val: ValId(1),
                    residency: ValueResidency::Global(TensorId(201)),
                    consumers: vec![],
                }],
            },
            output_tile_extent: 384,
            split_k: 1,
            access: StageAccess::PartialMerge { producer: 0 },
        },
        // Stage 2: Tile-contained reduction on merged output
        FusionStage {
            node: make_stage_node(2, 202),
            output_tile_extent: 256,
            split_k: 1,
            access: StageAccess::TileContainedReduction {
                producer: 1,
                reduction_extent: 128,
                slice: Some(TileSlice::new(0, 256)),
            },
        },
        // Stage 3: Intra-tile XOR permutation
        FusionStage {
            node: make_stage_node(3, 203),
            output_tile_extent: 256,
            split_k: 1,
            access: StageAccess::IntraTilePermutation {
                producer: 2,
                permutation: AffineIntraTilePerm::XorShuffle {
                    mask: 1,
                    lane_group: 128,
                },
                slice: Some(TileSlice::new(0, 256)),
            },
        },
        // Stage 4: Disjoint K slice [128..256)
        FusionStage {
            node: make_stage_node(4, 204),
            output_tile_extent: 128,
            split_k: 1,
            access: StageAccess::DisjointSlice {
                buffer_id: 0,
                slice: TileSlice::new(128, 128),
                producer: Some(3),
            },
        },
        // Stage 5: Disjoint V slice [256..384)
        FusionStage {
            node: make_stage_node(5, 205),
            output_tile_extent: 128,
            split_k: 1,
            access: StageAccess::DisjointSlice {
                buffer_id: 0,
                slice: TileSlice::new(256, 128),
                producer: Some(1),
            },
        },
        // Stage 6: Disjoint scatter write
        FusionStage {
            node: make_stage_node(6, 206),
            output_tile_extent: 256,
            split_k: 1,
            access: StageAccess::DisjointScatter {
                producers: vec![4, 5],
                disjointness: ScatterDisjointness::ProvenDisjoint {
                    injective_axes: vec![0, 1],
                },
            },
        },
    ];

    let cut_plan = partition_and_fuse_stages(&stages_split_k_4).expect("split_k=4 plan succeeds");
    assert_eq!(
        cut_plan.launches.len(),
        2,
        "split_k > 1 must cut before merge and fuse post-merge stages in Launch 1"
    );
    assert_eq!(cut_plan.launches[0].stage_indices, vec![0]);
    assert_eq!(cut_plan.launches[1].stage_indices, vec![1, 2, 3, 4, 5, 6]);
    assert_eq!(cut_plan.cuts.len(), 1);
    assert_eq!(
        cut_plan.cuts[0].reason,
        FusionRejectReason::SplitKReductionBoundary {
            producer: 0,
            split_k: 4,
        }
    );
    // Stage 0 output MUST stay Global across the launch cut!
    assert_eq!(
        cut_plan.launches[0].graph.nodes[0].outputs[0].residency,
        ValueResidency::Global(TensorId(200))
    );

    // Negative admission checks for every structural rule:
    let prod_ok = &stages_split_k_1[0];
    let bad_reduce = FusionStage {
        node: make_stage_node(10, 300),
        output_tile_extent: 512,
        split_k: 1,
        access: StageAccess::TileContainedReduction {
            producer: 0,
            reduction_extent: 512, // exceeds producer tile_extent 384
            slice: None,
        },
    };
    assert!(matches!(
        check_fusion_admission(0, prod_ok, &bad_reduce, &[]),
        Err(FusionRejectReason::ReductionExceedsTile { .. })
    ));

    let bad_perm = FusionStage {
        node: make_stage_node(11, 301),
        output_tile_extent: 128,
        split_k: 1,
        access: StageAccess::IntraTilePermutation {
            producer: 0,
            permutation: AffineIntraTilePerm::AffineMod {
                stride: 2, // gcd(2, 128) = 2 != 1 -> not bijective!
                offset: 0,
                modulus: 128,
            },
            slice: None,
        },
    };
    assert!(matches!(
        check_fusion_admission(0, prod_ok, &bad_perm, &[]),
        Err(FusionRejectReason::InvalidIntraTilePermutation { .. })
    ));

    let overlap_slice = FusionStage {
        node: make_stage_node(12, 302),
        output_tile_extent: 128,
        split_k: 1,
        access: StageAccess::DisjointSlice {
            buffer_id: 0,
            slice: TileSlice::new(200, 128), // overlaps [128..256)
            producer: Some(0),
        },
    };
    assert!(matches!(
        check_fusion_admission(0, prod_ok, &overlap_slice, &[(0, TileSlice::new(128, 128))]),
        Err(FusionRejectReason::OverlappingTileSlices { .. })
    ));

    let alias_scatter = FusionStage {
        node: make_stage_node(13, 303),
        output_tile_extent: 128,
        split_k: 1,
        access: StageAccess::DisjointScatter {
            producers: vec![0],
            disjointness: ScatterDisjointness::MayAlias,
        },
    };
    assert_eq!(
        check_fusion_admission(0, prod_ok, &alias_scatter, &[]),
        Err(FusionRejectReason::AliasingScatterWrite)
    );
}

// ============================================================================
// 9. Physics-and-Format-Driven Contraction Planning (Zero SKU Tables)
// ============================================================================

#[test]
fn physics_and_format_driven_contraction_crossover_across_hardware_profiles() {
    let mk_physics = |vec_fp32_tflops: f64, stream_bw_gb_s: f64| seismic_schedule::TargetPhysics {
        num_sms: 64,
        l2_bytes: 64 * 1024 * 1024,
        stream_bw_gb_s,
        vec_fp32_tflops,
        tc_tflops: vec_fp32_tflops * 8.0,
        tc_fma_ops_per_clk: 512.0,
        sfu_ops_per_clk: 16.0,
        clock_ghz: 2.0,
        launch_overhead_us: 3.0,
        has_pdl: false,
        dynamic_caching_union_tax: false,
        has_opaque_cooperative_tensor: false,
        active_operand_bytes: 2,
        mem_latency_ns: 300.0,
        l2_bw_gb_s: stream_bw_gb_s * 3.0,
        max_warps_per_sm: 48,
        max_load_vector_bytes: 16,
    };

    let nvfp4 = OperandFormat::from_registry_name("gguf_nvfp4").expect("gguf_nvfp4");
    let q4_k = OperandFormat::from_registry_name("gguf_q4_k").expect("gguf_q4_k");

    // (a) High-bandwidth Blackwell-class physics (85 TFLOP/s vec, 1792 GB/s) + NVFP4 (9/16 B/elem):
    //     M_cross = ceil((85000 / 1792) * (9/16) / 2) = 14.
    let sm120 = cuda_target(vec![SM120_NVFP4_MMA]);
    let sm120_phys = mk_physics(85.0, 1792.0);
    let sm120_roof = ContractionRoofline::from_physics(&sm120_phys, &nvfp4);
    assert_eq!(sm120_roof.m_crossover(), 14);
    assert!(plan_contraction(0, &nvfp4, sm120_roof, true, &sm120).is_err());

    for m in 1..=14 {
        let plan = plan_contraction(m, &nvfp4, sm120_roof, true, &sm120).unwrap();
        assert_eq!(
            plan.strategy,
            ContractionStrategy::StreamingVector {
                streaming_x: true,
                row_tile: m,
            },
            "M={m} <= M_cross=14 must select register-only StreamingVector"
        );
        assert_eq!(plan.m_crossover, 14);
        assert_eq!(plan.preferred_subgroup_size, Some(32));
        // Zero SMEM budget passes; non-zero SMEM budget is rejected for register-only StreamingVector.
        let ok_budget = ResourceBudget {
            regs_per_thread: 64,
            smem_bytes: 0,
            min_ctas_per_sm: 2,
            required_subgroup_size: Some(32),
        };
        assert!(check_contraction_budget(&plan, ok_budget, 128, &sm120).is_ok());
        let bad_smem = ResourceBudget {
            smem_bytes: 4096,
            ..ok_budget
        };
        assert!(check_contraction_budget(&plan, bad_smem, 128, &sm120).is_err());
    }
    for m in [16u32, 32, 64] {
        let plan = plan_contraction(m, &nvfp4, sm120_roof, true, &sm120).unwrap();
        assert_eq!(
            plan.strategy,
            ContractionStrategy::MatrixUnit {
                mma: SM120_NVFP4_MMA,
                tile_m: 16,
                tile_n: 8,
                tile_k: 64,
                stage_in_smem: true,
            },
            "M={m} > M_cross=14 must select mma.sync.aligned.m16n8k64"
        );
    }

    // (b) Tight-VGPR Vulkan-class target (max_regs_per_thread = 96, 28 TFLOP/s, 960 GB/s) + Q4_K:
    //     M_cross = ceil((28000 / 960) * (144/256) / 2) = 9.
    let wmma_f16 = MmaSpec {
        m: 16,
        n: 16,
        k: 16,
        a: MmaElem::F16,
        b: MmaElem::F16,
        acc: MmaElem::F32,
        block_scaled: false,
    };
    let mut tight_vgpr = vulkan_target(vec![wmma_f16]);
    tight_vgpr.max_regs_per_thread = 96;
    let rdna3_phys = mk_physics(28.0, 960.0);
    let rdna3_roof = ContractionRoofline::from_physics(&rdna3_phys, &q4_k);
    assert_eq!(rdna3_roof.m_crossover(), 9);
    for m in 1..=9 {
        let plan = plan_contraction(m, &q4_k, rdna3_roof, true, &tight_vgpr).unwrap();
        assert_eq!(
            plan.strategy,
            ContractionStrategy::StreamingVector {
                streaming_x: true,
                row_tile: m,
            }
        );
        assert_eq!(plan.max_regs_per_thread, 96);
    }
    let plan_m16 = plan_contraction(16, &q4_k, rdna3_roof, true, &tight_vgpr).unwrap();
    assert_eq!(
        plan_m16.strategy,
        ContractionStrategy::MatrixUnit {
            mma: wmma_f16,
            tile_m: 16,
            tile_n: 64,
            tile_k: 32,
            stage_in_smem: true,
        }
    );
    let budget_96 = ResourceBudget {
        regs_per_thread: 96,
        smem_bytes: 4096,
        min_ctas_per_sm: 2,
        required_subgroup_size: Some(32),
    };
    assert!(check_contraction_budget(&plan_m16, budget_96, 64, &tight_vgpr).is_ok());
    let budget_104 = ResourceBudget {
        regs_per_thread: 104,
        ..budget_96
    };
    assert!(
        check_contraction_budget(&plan_m16, budget_104, 64, &tight_vgpr).is_err(),
        "Target with max_regs_per_thread=96 must reject kernels requiring 104 VGPRs"
    );

    // (c) Higher-bandwidth-relative target (10 TFLOP/s, 640 GB/s) + Q4_K:
    //     M_cross = ceil((10000 / 640) * (144/256) / 2) = 5.
    let rdna4 = vulkan_target(vec![wmma_f16]);
    let rdna4_phys = mk_physics(10.0, 640.0);
    let rdna4_roof = ContractionRoofline::from_physics(&rdna4_phys, &q4_k);
    assert_eq!(rdna4_roof.m_crossover(), 5);
    for m in 1..=5 {
        let plan = plan_contraction(m, &q4_k, rdna4_roof, true, &rdna4).unwrap();
        assert!(matches!(
            plan.strategy,
            ContractionStrategy::StreamingVector { .. }
        ));
    }
    for m in [6u32, 8, 16] {
        let plan = plan_contraction(m, &q4_k, rdna4_roof, true, &rdna4).unwrap();
        assert_eq!(
            plan.strategy,
            ContractionStrategy::MatrixUnit {
                mma: wmma_f16,
                tile_m: 16,
                tile_n: 16,
                tile_k: 16,
                stage_in_smem: true,
            }
        );
    }
}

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
        admit: AdmitContract::Standard,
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
            admit: AdmitContract::Exact,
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

    // (b) ChunkedWy simulation genuinely traverses the scheduled factorization:
    //     Diagonal vs DiagonalPlusRank1 on identical step data produce distinct outputs,
    //     and changing a PureExpr inside Diagonal changes the result!
    let s0 = vec![vec![1.0, 2.0], vec![-1.0, 0.5]];
    let steps = vec![
        WyStep {
            alpha: 0.5,
            u: vec![0.6, -0.4],
            w: vec![0.3, 0.7],
            v: vec![1.0, 2.0],
        },
        WyStep {
            alpha: 0.25,
            u: vec![-0.2, 0.8],
            w: vec![0.5, -0.5],
            v: vec![-1.0, 0.5],
        },
    ];
    let run_wy = |fact: LinearRecurrenceFactorization| -> Result<Vec<f32>, String> {
        let prog = LoopProgram {
            source_hash: 0x1111,
            params: vec![],
            tensors: vec![],
            body: empty_block(WorkDomainId(0)),
            result: RegionValue::Tensor(TensorId(9)),
            use_edges: vec![],
            admit: AdmitContract::Standard,
            work_domains: vec![WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::SequentialCarry,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            }],
        };
        let mut pb = PlanBuilder::new(&prog, cuda_target(vec![]));
        pb.push_kernel(
            ScheduledGraph {
                nodes: vec![ScheduledNode {
                    work_domains: vec![WorkDomainId(0)],
                    kind: ScheduledNodeKind::ChunkedWy {
                        stmts: vec![StmtId(0)],
                        chunk_size: 2,
                        factorization: fact,
                    },
                    mapping: gpu_mapping(),
                    outputs: vec![ResultEdge {
                        val: ValId(0),
                        residency: ValueResidency::Global(TensorId(9)),
                        consumers: vec![],
                    }],
                }],
            },
            grid.clone(),
            [32, 1, 1],
            budget,
        )?;
        let art = pb.finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })?;
        let bound = art.bind(InvocationId(2), vec![])?;
        let mut mem = SimMemory::default();
        mem.insert_f32(TensorId(9), vec![2, 2], vec![0.0; 4]);
        mem.bind_node(
            WorkDomainId(0),
            NodeSimBinding::ChunkedWy {
                initial_state: s0.clone(),
                steps: steps.clone(),
                alpha_val: Some(ValId(1)),
                u_val: Some(ValId(2)),
                w_val: Some(ValId(3)),
                v_val: Some(ValId(4)),
                output_tensor: None,
            },
        );
        simulate_step_graph(&bound, &mut mem, &HashMap::new(), vec![], Some(5.0), 5.0, 5.0)?;
        Ok(mem.f32_tensors[&TensorId(9)].clone())
    };

    let out_diag = run_wy(LinearRecurrenceFactorization::Diagonal {
        alpha: PureExpr::Val(ValId(1)),
        b: PureExpr::Val(ValId(4)),
    })
    .expect("Diagonal factorization executes");
    let out_diag_scaled = run_wy(LinearRecurrenceFactorization::Diagonal {
        alpha: PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs: Box::new(PureExpr::Val(ValId(1))),
            rhs: Box::new(f32_lit(2.0)),
            dtype: DType::F32,
        },
        b: PureExpr::Val(ValId(4)),
    })
    .expect("Scaled Diagonal factorization executes");
    let out_rank1 = run_wy(LinearRecurrenceFactorization::DiagonalPlusRank1 {
        alpha: PureExpr::Val(ValId(1)),
        u: PureExpr::Val(ValId(2)),
        w: PureExpr::Val(ValId(3)),
        v: PureExpr::Val(ValId(4)),
    })
    .expect("DiagonalPlusRank1 factorization executes");

    assert_ne!(out_diag, out_rank1, "Diagonal vs DiagonalPlusRank1 must take different paths");
    assert_ne!(
        out_diag, out_diag_scaled,
        "modifying alpha expression in scheduled factorization must change simulated output"
    );
    // Unbound ValId inside factorization MUST fail closed!
    assert!(
        run_wy(LinearRecurrenceFactorization::Diagonal {
            alpha: PureExpr::Val(ValId(999)),
            b: PureExpr::Val(ValId(4)),
        })
        .is_err(),
        "unbound ValId in scheduled WY factorization must fail closed"
    );

    // (c) Unresolved StmtId in ExactOrderedParallelOut MUST fail closed (Err)!
    let unresolved_prog = LoopProgram {
        source_hash: 0xDEAD,
        params: vec![],
        tensors: vec![],
        body: empty_block(WorkDomainId(0)),
        result: RegionValue::Tensor(TensorId(3)),
        use_edges: vec![],
        admit: AdmitContract::Exact,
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
        admit: AdmitContract::Standard,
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
        admit: AdmitContract::Standard,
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
        admit: AdmitContract::Standard,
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
        admit: AdmitContract::Standard,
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
        admit: AdmitContract::Standard,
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
        admit: AdmitContract::Standard,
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
