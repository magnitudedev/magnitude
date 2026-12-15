//! Integration tests for `seismic_schedule::verify` — `< 1 ms`, zero-SMT-bloat
//! compile-time structural verification across all four deadlock/race pillars:
//! 1. PDL (`StepEdgeKind::PdlOverlap`) strict DAG, serial-equivalence, wave-gating, and `MemoryEffect` hazard ordering
//! 2. Warp-specialization `setmaxnreg` conservation & acyclic `dec -> inc` ordering
//! 3. `mbarrier` multi-stage async ring pipeline conservation DFA
//! 4. Barrier-interval SMEM/Global race & uniformity structural checking

mod common;

use std::time::Instant;

use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::types::DType;
use seismic_loop_ir::{
    PrecisionContract, AxisId, Block, ControlScopeId, LoopProgram, PureBinaryOp, PureExpr, RegionValue,
    Stmt, StmtId, SymExpr, TensorId, ValId, WorkDomainId, WorkDomainKind, WorkDomainRecord,
    WorkDomainStatus,
};
use seismic_operand::LinearLayoutF2;
use seismic_schedule::{
    expr_uniformity, verify_artifact, verify_barrier_intervals, verify_mbarrier_pipeline,
    verify_scheduled_graph, verify_warp_specialization, AccessKind, AccessOwner,
    BarrierIntervalPlan, BarrierKind, BufferRef, ByteInterval, DispatchGrid, ExecutionMapping,
    IntervalOp, KernelSyncProtocol, MbarrierOp, MbarrierPipelineSpec, MemoryAccess, MemoryEffect,
    MemorySpace, PdlKernelContract, PdlRole, PipelineRole, PlanBuilder, PlanOptimality,
    ProtocolNode, ResourceBudget, ResultEdge, ScheduledGraph, ScheduledNode, ScheduledNodeKind,
    SlotRingLayout, StepEdgeKind, StepNodeId, Uniformity, ValueResidency,
    VerifyError, WarpGroupAction, WarpGroupRegSpec, WarpRole, WarpSpecializationSpec,
};

fn sm120_target() -> seismic_operand::DeviceSpec {
    let base = common::sm120_device_spec();
    let mut limits = base.limits().clone();
    limits.max_smem_bytes_per_cta = 99 * 1024;
    limits.max_static_smem_bytes_per_cta = 99 * 1024;
    limits.residency.reported_mut().unwrap().max_regs_per_thread = 256;
    limits.residency.reported_mut().unwrap().max_ctas_per_sm = 16;
    seismic_operand::DeviceSpec::try_new(
        base.device_id().clone(),
        base.capabilities().clone(),
        limits,
        base.dialect_floor().clone(),
        base.hierarchy().clone(),
    )
    .expect("valid sm120 device")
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
        warp_axis: 3,
        lane_axis: 4,
    }
}

fn two_domain_program() -> LoopProgram {
    LoopProgram {
        source_hash: 0xDF01,
        params: vec![],
        tensors: vec![],
        body: empty_block(WorkDomainId(0)),
        result: RegionValue::Tensor(TensorId(2)),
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
    }
}

fn single_domain_program() -> LoopProgram {
    LoopProgram {
        source_hash: 0xDF02,
        params: vec![],
        tensors: vec![],
        body: empty_block(WorkDomainId(0)),
        result: RegionValue::Tensor(TensorId(0)),
        use_edges: vec![],
        precision: PrecisionContract::default_fidelity_margin(),
        work_domains: vec![WorkDomainRecord {
            id: WorkDomainId(0),
            kind: WorkDomainKind::StraightLine,
            has_observable_side_effect: false,
            status: WorkDomainStatus::Unassigned,
        }],
    }
}

fn scalar_graph(wd: WorkDomainId, block: Block) -> ScheduledGraph {
    ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![wd],
            kind: ScheduledNodeKind::ControlOrScalar { block },
            mapping: gpu_mapping(),
            outputs: vec![],
        }],
    }
}

fn default_budget() -> ResourceBudget {
    ResourceBudget {
        regs_per_thread: 64,
        smem_bytes: 32 * 1024,
        min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
    }
}

fn unit_grid() -> DispatchGrid {
    DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)])
}

fn valid_warp_spec() -> WarpSpecializationSpec {
    // 1 producer WG (4 warps = 128 threads, dec 128 -> 40) +
    // 2 consumer WGs (2 * 128 = 256 threads, inc 128 -> 232):
    // Initial: 384 * 128 = 49,152 <= 65,536
    // Target:  128 * 40 + 256 * 232 = 5,120 + 59,392 = 64,512 <= 65,536
    WarpSpecializationSpec {
        subgroup_size: 32,
        warp_groups: vec![
            WarpGroupRegSpec {
                id: 0,
                role: WarpRole::Producer,
                warps: 4,
                initial_regs_per_thread: 128,
                target_regs_per_thread: 40,
                actions: vec![
                    WarpGroupAction::SetMaxNRegDec { regs: 40 },
                    WarpGroupAction::Work,
                    WarpGroupAction::BarrierSync { barrier_id: 1 },
                ],
            },
            WarpGroupRegSpec {
                id: 1,
                role: WarpRole::Consumer,
                warps: 4,
                initial_regs_per_thread: 128,
                target_regs_per_thread: 232,
                actions: vec![
                    WarpGroupAction::SetMaxNRegInc { regs: 232 },
                    WarpGroupAction::Work,
                    WarpGroupAction::BarrierSync { barrier_id: 1 },
                ],
            },
            WarpGroupRegSpec {
                id: 2,
                role: WarpRole::Consumer,
                warps: 4,
                initial_regs_per_thread: 128,
                target_regs_per_thread: 232,
                actions: vec![
                    WarpGroupAction::SetMaxNRegInc { regs: 232 },
                    WarpGroupAction::Work,
                    WarpGroupAction::BarrierSync { barrier_id: 1 },
                ],
            },
        ],
    }
}

fn valid_mbarrier_pipeline_3stage() -> MbarrierPipelineSpec {
    // 3-stage TMA ring executing 4 iterations (wraps stage 2 -> 0 and flips phase!).
    let mut ops = vec![
        MbarrierOp::Init {
            stage: None,
            arrive_count: 1,
            uniformity: Uniformity::CtaUniform,
        },
        MbarrierOp::ProxyFenceAsync,
    ];
    let mut p_stage = 0u8;
    let mut p_phase = 1u8;
    let mut c_stage = 0u8;
    let mut c_phase = 0u8;
    for _iter in 0..4 {
        ops.push(MbarrierOp::ProducerWaitEmpty {
            stage: p_stage,
            phase: p_phase,
        });
        ops.push(MbarrierOp::ExpectTx {
            stage: p_stage,
            expect_bytes: 16_384,
        });
        ops.push(MbarrierOp::TmaLoad {
            stage: p_stage,
            payload_bytes: 8_192,
        });
        ops.push(MbarrierOp::TmaLoad {
            stage: p_stage,
            payload_bytes: 8_192,
        });
        ops.push(MbarrierOp::ConsumerWaitFull {
            stage: c_stage,
            phase: c_phase,
        });
        ops.push(MbarrierOp::ConsumerReadSmem { stage: c_stage });
        ops.push(MbarrierOp::ConsumerArriveEmpty { stage: c_stage });

        let next_p_stage = (p_stage + 1) % 3;
        let next_p_phase = p_phase ^ u8::from(next_p_stage == 0);
        ops.push(MbarrierOp::AdvanceStage {
            role: PipelineRole::Producer,
            next_stage: next_p_stage,
            next_phase: next_p_phase,
        });
        p_stage = next_p_stage;
        p_phase = next_p_phase;

        let next_c_stage = (c_stage + 1) % 3;
        let next_c_phase = c_phase ^ u8::from(next_c_stage == 0);
        ops.push(MbarrierOp::AdvanceStage {
            role: PipelineRole::Consumer,
            next_stage: next_c_stage,
            next_phase: next_c_phase,
        });
        c_stage = next_c_stage;
        c_phase = next_c_phase;
    }
    ops.push(MbarrierOp::Invalidate { stage: None });

    MbarrierPipelineSpec {
        id: 0,
        num_stages: 3,
        expected_arrive_count: 1,
        initial_consumer_full_phase: 0,
        initial_producer_empty_phase: 1,
        ops,
    }
}

fn valid_barrier_plan() -> BarrierIntervalPlan {
    BarrierIntervalPlan {
        ops: vec![
            IntervalOp::EnterRegion {
                predicate_uniformity: Uniformity::CtaUniform,
            },
            // Stage 0 write vs Stage 1 read in same interval: disjoint pipeline stages -> legal!
            IntervalOp::Access(MemoryAccess {
                node_idx: 0,
                space: MemorySpace::shared(0),
                kind: AccessKind::Write,
                byte_range: ByteInterval::new(0, 4096),
                stage: Some(0),
                owner: AccessOwner::WarpGroup(0),
            }),
            IntervalOp::Access(MemoryAccess {
                node_idx: 1,
                space: MemorySpace::shared(0),
                kind: AccessKind::Read,
                byte_range: ByteInterval::new(0, 4096),
                stage: Some(1),
                owner: AccessOwner::WarpGroup(1),
            }),
            // CTA barrier cleanly separates stage 0 write from stage 0 read.
            IntervalOp::Barrier {
                id: 0,
                kind: BarrierKind::CtaSync,
            },
            IntervalOp::Access(MemoryAccess {
                node_idx: 1,
                space: MemorySpace::shared(0),
                kind: AccessKind::Read,
                byte_range: ByteInterval::new(0, 4096),
                stage: Some(0),
                owner: AccessOwner::WarpGroup(1),
            }),
            // Warp-group named barrier under WarpGroupUniform predicate with exact 128 threads.
            IntervalOp::EnterRegion {
                predicate_uniformity: Uniformity::WarpGroupUniform,
            },
            IntervalOp::Barrier {
                id: 1,
                kind: BarrierKind::WarpGroupNamed {
                    participant_warps: 4,
                    expected_threads: 128,
                },
            },
            IntervalOp::ExitRegion,
            // Subgroup collective under SubgroupUniform predicate.
            IntervalOp::EnterRegion {
                predicate_uniformity: Uniformity::SubgroupUniform,
            },
            IntervalOp::Barrier {
                id: 2,
                kind: BarrierKind::SubgroupCollective,
            },
            IntervalOp::ExitRegion,
            IntervalOp::ExitRegion,
        ],
    }
}

// ============================================================================
// Full End-to-End Valid Plan Passes in < 1 ms
// ============================================================================

#[test]
fn valid_full_sm120_pdl_warp_spec_mbarrier_and_barrier_plan_passes_under_1ms() {
    let prog = two_domain_program();
    let mut builder = PlanBuilder::new(&prog, sm120_target());

    let primary_sync = KernelSyncProtocol {
        pdl: Some(PdlKernelContract {
            role: PdlRole::Primary,
            producer_waves: Some(1),
            launch_post_dominated_by_exit: true,
            wait_dominates_primary_reads: true,
            effects: vec![
                MemoryEffect::Read(BufferRef::Global(TensorId(0))),
                MemoryEffect::Write(BufferRef::Global(TensorId(1))),
                MemoryEffect::PdlLaunchDependents {
                    has_device_barrier: true,
                },
            ],
        }),
        warp_spec: Some(valid_warp_spec()),
        mbarrier_pipelines: vec![valid_mbarrier_pipeline_3stage()],
        barrier_plan: Some(valid_barrier_plan()),
    };

    let secondary_sync = KernelSyncProtocol {
        pdl: Some(PdlKernelContract {
            role: PdlRole::Secondary,
            producer_waves: None,
            launch_post_dominated_by_exit: true,
            wait_dominates_primary_reads: true,
            effects: vec![
                MemoryEffect::PdlWait {
                    has_device_barrier: true,
                },
                MemoryEffect::Read(BufferRef::Global(TensorId(1))),
                MemoryEffect::Write(BufferRef::Global(TensorId(2))),
            ],
        }),
        warp_spec: None,
        mbarrier_pipelines: vec![],
        barrier_plan: None,
    };

    let k0 = builder
        .push_kernel_with_sync_protocol(
            scalar_graph(WorkDomainId(0), empty_block(WorkDomainId(0))),
            unit_grid(),
            [384, 1, 1],
            default_budget(),
            None,
            primary_sync,
        )
        .expect("primary kernel");
    let k1 = builder
        .push_kernel_with_sync_protocol(
            scalar_graph(WorkDomainId(1), empty_block(WorkDomainId(1))),
            unit_grid(),
            [128, 1, 1],
            default_budget(),
            None,
            secondary_sync,
        )
        .expect("secondary kernel");
    builder.push_edge(k0, k1, StepEdgeKind::PdlOverlap);

    let artifact = builder
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 2,
        })
        .expect("valid full SM120 artifact finishes cleanly");

    let start = Instant::now();
    let summary = verify_artifact(&artifact).expect("verify_artifact passes");
    let elapsed = start.elapsed();

    assert!(
        elapsed.as_micros() < 1_000,
        "verify_artifact must complete in < 1 ms, took {:?}",
        elapsed
    );
    assert_eq!(summary.step_nodes_checked, 2);
    assert_eq!(summary.pdl_edges_checked, 1);
    assert_eq!(summary.kernels_checked, 2);
    assert_eq!(summary.warp_groups_checked, 3);
    assert_eq!(summary.mbarrier_pipelines_checked, 1);
    assert!(summary.barrier_intervals_checked >= 2);
}

// ============================================================================
// Pillar 1: PDL Strict DAG, Serial-Equivalence, Wave-Gating & Hazard Ordering
// ============================================================================

#[test]
fn pdl_rejects_primary_waiting_on_its_own_secondary_cycle() {
    let prog = two_domain_program();
    let mut builder = PlanBuilder::new(&prog, sm120_target());
    let k0 = builder
        .push_kernel(
            scalar_graph(WorkDomainId(0), empty_block(WorkDomainId(0))),
            unit_grid(),
            [128, 1, 1],
            default_budget(),
        )
        .unwrap();
    let k1 = builder
        .push_kernel(
            scalar_graph(WorkDomainId(1), empty_block(WorkDomainId(1))),
            unit_grid(),
            [128, 1, 1],
            default_budget(),
        )
        .unwrap();
    builder.push_edge(k0, k1, StepEdgeKind::PdlOverlap);
    // Primary k0 waits on its own secondary k1 -> circular grid deadlock!
    builder.push_edge(k1, k0, StepEdgeKind::Data);

    let err = builder
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 2,
        })
        .expect_err("primary waiting on its own secondary must fail");
    assert!(
        err.contains("primary kernel") && err.contains("waits on its own secondary"),
        "unexpected diagnostic: {err}"
    );
}

#[test]
fn pdl_rejects_self_loop_and_non_kernel_endpoint() {
    // 1. Self-loop
    let prog = single_domain_program();
    let mut b1 = PlanBuilder::new(&prog, sm120_target());
    let k0 = b1
        .push_kernel(
            scalar_graph(WorkDomainId(0), empty_block(WorkDomainId(0))),
            unit_grid(),
            [128, 1, 1],
            default_budget(),
        )
        .unwrap();
    b1.push_edge(k0, k0, StepEdgeKind::PdlOverlap);
    let err = b1
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect_err("PDL self-loop must fail");
    assert!(err.contains("self-loop"), "unexpected diagnostic: {err}");

    // 2. Non-kernel endpoint (HostWait)
    let mut b2 = PlanBuilder::new(&prog, sm120_target());
    let k0 = b2
        .push_kernel(
            scalar_graph(WorkDomainId(0), empty_block(WorkDomainId(0))),
            unit_grid(),
            [128, 1, 1],
            default_budget(),
        )
        .unwrap();
    let hw = b2.push_host_wait(ProtocolNode {
        slot_tensor: TensorId(9),
        stamp_expr: PureExpr::Const(ReferenceScalar::U64(1)),
        generation: 1,
        slot_layout: SlotRingLayout::default(),
        failure_tensor: None,
        cancel_supported: true,
        slot_reusable_while_issued: true,
        on_success: empty_block(WorkDomainId(0)),
        on_failure: empty_block(WorkDomainId(0)),
    });
    b2.push_edge(k0, hw, StepEdgeKind::PdlOverlap);
    let err = b2
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect_err("PDL to HostWait must fail");
    assert!(
        err.contains("requires kernel endpoints"),
        "unexpected diagnostic: {err}"
    );
}

#[test]
fn pdl_rejects_multi_wave_launch_and_serial_equivalence_and_hazard_reordering() {
    let prog = two_domain_program();

    // (a) producer_waves == 2 (multi-wave launch_dependents forbidden)
    {
        let mut b = PlanBuilder::new(&prog, sm120_target());
        let k0 = b
            .push_kernel_with_sync_protocol(
                scalar_graph(WorkDomainId(0), empty_block(WorkDomainId(0))),
                unit_grid(),
                [128, 1, 1],
                default_budget(),
                None,
                KernelSyncProtocol {
                    pdl: Some(PdlKernelContract {
                        role: PdlRole::Primary,
                        producer_waves: Some(2),
                        launch_post_dominated_by_exit: true,
                        wait_dominates_primary_reads: true,
                        effects: vec![],
                    }),
                    ..Default::default()
                },
            )
            .unwrap();
        let k1 = b
            .push_kernel(
                scalar_graph(WorkDomainId(1), empty_block(WorkDomainId(1))),
                unit_grid(),
                [128, 1, 1],
                default_budget(),
            )
            .unwrap();
        b.push_edge(k0, k1, StepEdgeKind::PdlOverlap);
        let err = b
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 2,
            })
            .expect_err("multi-wave PDL must fail");
        assert!(
            err.contains("producer_waves=2"),
            "unexpected diagnostic: {err}"
        );
    }

    // (b) Serial-equivalence violation: primary reads TensorId(5) written by secondary (via Block IR!)
    {
        let mut b = PlanBuilder::new(&prog, sm120_target());
        let primary_blk = Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(
                StmtId(0),
                Stmt::Load {
                    scope: ControlScopeId(0),
                    dst: ValId(0),
                    tensor: TensorId(5),
                    indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                    dtype: DType::F32,
                    component: None,
                },
            )],
            yields: vec![],
            local_scratches: Vec::new(),
        };
        let secondary_blk = Block {
            scope: ControlScopeId(1),
            domain: WorkDomainId(1),
            params: vec![],
            stmts: vec![(
                StmtId(1),
                Stmt::Store {
                    scope: ControlScopeId(1),
                    tensor: TensorId(5),
                    indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                    value: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
                },
            )],
            yields: vec![],
            local_scratches: Vec::new(),
        };
        let k0 = b
            .push_kernel(
                scalar_graph(WorkDomainId(0), primary_blk),
                unit_grid(),
                [128, 1, 1],
                default_budget(),
            )
            .unwrap();
        let k1 = b
            .push_kernel(
                scalar_graph(WorkDomainId(1), secondary_blk),
                unit_grid(),
                [128, 1, 1],
                default_budget(),
            )
            .unwrap();
        b.push_edge(k0, k1, StepEdgeKind::PdlOverlap);
        let err = b
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 2,
            })
            .expect_err("primary reading secondary-written tensor must fail");
        assert!(
            err.contains("serial-equivalence violation"),
            "unexpected diagnostic: {err}"
        );
    }

    // (c) Store sunk past PdlLaunchDependents
    {
        let mut b = PlanBuilder::new(&prog, sm120_target());
        let k0 = b
            .push_kernel_with_sync_protocol(
                scalar_graph(WorkDomainId(0), empty_block(WorkDomainId(0))),
                unit_grid(),
                [128, 1, 1],
                default_budget(),
                None,
                KernelSyncProtocol {
                    pdl: Some(PdlKernelContract {
                        role: PdlRole::Primary,
                        producer_waves: Some(1),
                        launch_post_dominated_by_exit: true,
                        wait_dominates_primary_reads: true,
                        effects: vec![
                            MemoryEffect::PdlLaunchDependents {
                                has_device_barrier: true,
                            },
                            MemoryEffect::Write(BufferRef::Global(TensorId(1))),
                        ],
                    }),
                    ..Default::default()
                },
            )
            .unwrap();
        let k1 = b
            .push_kernel_with_sync_protocol(
                scalar_graph(WorkDomainId(1), empty_block(WorkDomainId(1))),
                unit_grid(),
                [128, 1, 1],
                default_budget(),
                None,
                KernelSyncProtocol {
                    pdl: Some(PdlKernelContract {
                        role: PdlRole::Secondary,
                        producer_waves: None,
                        launch_post_dominated_by_exit: true,
                        wait_dominates_primary_reads: true,
                        effects: vec![
                            MemoryEffect::PdlWait {
                                has_device_barrier: true,
                            },
                            MemoryEffect::Read(BufferRef::Global(TensorId(1))),
                        ],
                    }),
                    ..Default::default()
                },
            )
            .unwrap();
        b.push_edge(k0, k1, StepEdgeKind::PdlOverlap);
        let err = b
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 2,
            })
            .expect_err("store sunk past launch_dependents must fail");
        assert!(
            err.contains("after griddepcontrol.launch_dependents"),
            "unexpected diagnostic: {err}"
        );
    }

    // (d) Load hoisted above PdlWait
    {
        let mut b = PlanBuilder::new(&prog, sm120_target());
        let k0 = b
            .push_kernel_with_sync_protocol(
                scalar_graph(WorkDomainId(0), empty_block(WorkDomainId(0))),
                unit_grid(),
                [128, 1, 1],
                default_budget(),
                None,
                KernelSyncProtocol {
                    pdl: Some(PdlKernelContract {
                        role: PdlRole::Primary,
                        producer_waves: Some(1),
                        launch_post_dominated_by_exit: true,
                        wait_dominates_primary_reads: true,
                        effects: vec![
                            MemoryEffect::Write(BufferRef::Global(TensorId(1))),
                            MemoryEffect::PdlLaunchDependents {
                                has_device_barrier: true,
                            },
                        ],
                    }),
                    ..Default::default()
                },
            )
            .unwrap();
        let k1 = b
            .push_kernel_with_sync_protocol(
                scalar_graph(WorkDomainId(1), empty_block(WorkDomainId(1))),
                unit_grid(),
                [128, 1, 1],
                default_budget(),
                None,
                KernelSyncProtocol {
                    pdl: Some(PdlKernelContract {
                        role: PdlRole::Secondary,
                        producer_waves: None,
                        launch_post_dominated_by_exit: true,
                        wait_dominates_primary_reads: true,
                        effects: vec![
                            MemoryEffect::Read(BufferRef::Global(TensorId(1))),
                            MemoryEffect::PdlWait {
                                has_device_barrier: true,
                            },
                        ],
                    }),
                    ..Default::default()
                },
            )
            .unwrap();
        b.push_edge(k0, k1, StepEdgeKind::PdlOverlap);
        let err = b
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 2,
            })
            .expect_err("load hoisted above griddepcontrol.wait must fail");
        assert!(
            err.contains("before griddepcontrol.wait"),
            "unexpected diagnostic: {err}"
        );
    }

    // (e) Missing DeviceBarrier clobber on PdlWait
    {
        let mut b = PlanBuilder::new(&prog, sm120_target());
        let k0 = b
            .push_kernel(
                scalar_graph(WorkDomainId(0), empty_block(WorkDomainId(0))),
                unit_grid(),
                [128, 1, 1],
                default_budget(),
            )
            .unwrap();
        let k1 = b
            .push_kernel_with_sync_protocol(
                scalar_graph(WorkDomainId(1), empty_block(WorkDomainId(1))),
                unit_grid(),
                [128, 1, 1],
                default_budget(),
                None,
                KernelSyncProtocol {
                    pdl: Some(PdlKernelContract {
                        role: PdlRole::Secondary,
                        producer_waves: None,
                        launch_post_dominated_by_exit: true,
                        wait_dominates_primary_reads: true,
                        effects: vec![MemoryEffect::PdlWait {
                            has_device_barrier: false,
                        }],
                    }),
                    ..Default::default()
                },
            )
            .unwrap();
        b.push_edge(k0, k1, StepEdgeKind::PdlOverlap);
        let err = b
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 2,
            })
            .expect_err("missing DeviceBarrier clobber must fail");
        assert!(
            err.contains("MemoryEffect::DeviceBarrier"),
            "unexpected diagnostic: {err}"
        );
    }
}

// ============================================================================
// Pillar 2: Warp-Specialization setmaxnreg Conservation & Acyclic dec -> inc
// ============================================================================

#[test]
fn setmaxnreg_rejects_pool_overflow_range_alignment_and_barrier_deadlock() {
    let target = sm120_target();
    let kid = StepNodeId(0);

    // Valid baseline passes
    assert_eq!(
        verify_warp_specialization(kid, &valid_warp_spec(), 1, &target).unwrap(),
        3
    );

    // (a) Register-file conservation overflow: 128*48 + 256*240 = 67,584 > 65,536
    let mut overflow = valid_warp_spec();
    overflow.warp_groups[0].target_regs_per_thread = 48;
    overflow.warp_groups[0].actions[0] = WarpGroupAction::SetMaxNRegDec { regs: 48 };
    overflow.warp_groups[1].target_regs_per_thread = 240;
    overflow.warp_groups[1].actions[0] = WarpGroupAction::SetMaxNRegInc { regs: 240 };
    overflow.warp_groups[2].target_regs_per_thread = 240;
    overflow.warp_groups[2].actions[0] = WarpGroupAction::SetMaxNRegInc { regs: 240 };
    assert!(matches!(
        verify_warp_specialization(kid, &overflow, 1, &target),
        Err(VerifyError::SetMaxNRegPoolOverflow {
            required_regs: 67_584,
            sm_regs: 65_536,
            ..
        })
    ));

    // (b) Out of range: R_w = 16 < 24
    let mut under_min = valid_warp_spec();
    under_min.warp_groups[0].target_regs_per_thread = 16;
    under_min.warp_groups[0].actions[0] = WarpGroupAction::SetMaxNRegDec { regs: 16 };
    assert!(matches!(
        verify_warp_specialization(kid, &under_min, 1, &target),
        Err(VerifyError::SetMaxNRegOutOfRange {
            regs: 16,
            min: 24,
            max: 256,
            ..
        })
    ));

    // (c) Unaligned: R_w = 44 (not divisible by 8)
    let mut unaligned = valid_warp_spec();
    unaligned.warp_groups[0].target_regs_per_thread = 44;
    unaligned.warp_groups[0].actions[0] = WarpGroupAction::SetMaxNRegDec { regs: 44 };
    assert!(matches!(
        verify_warp_specialization(kid, &unaligned, 1, &target),
        Err(VerifyError::SetMaxNRegUnaligned {
            regs: 44,
            alignment: 8,
            ..
        })
    ));

    // (d) Barrier before setmaxnreg.dec (producer waits on barrier before freeing registers)
    let mut bar_before_dec = valid_warp_spec();
    bar_before_dec.warp_groups[0].actions = vec![
        WarpGroupAction::BarrierSync { barrier_id: 7 },
        WarpGroupAction::SetMaxNRegDec { regs: 40 },
    ];
    assert!(matches!(
        verify_warp_specialization(kid, &bar_before_dec, 1, &target),
        Err(VerifyError::SetMaxNRegBarrierBetweenDecAndInc {
            wg_id: 0,
            barrier_id: 7,
            ..
        })
    ));

    // (e) Barrier between setmaxnreg.dec and setmaxnreg.inc
    let mut bar_between = valid_warp_spec();
    bar_between.warp_groups[1].actions = vec![
        WarpGroupAction::BarrierSync { barrier_id: 9 },
        WarpGroupAction::SetMaxNRegInc { regs: 232 },
    ];
    assert!(matches!(
        verify_warp_specialization(kid, &bar_between, 1, &target),
        Err(VerifyError::SetMaxNRegBarrierBetweenDecAndInc {
            wg_id: 1,
            barrier_id: 9,
            ..
        })
    ));
}

// ============================================================================
// Pillar 3: mbarrier Multi-Stage Pipeline Conservation DFA
// ============================================================================

#[test]
fn mbarrier_rejects_expect_tx_mismatch_phase_parity_hang_init_dominance_and_proxy_fence() {
    let kid = StepNodeId(0);

    // Valid 3-stage pipeline with phase wrap passes
    assert!(verify_mbarrier_pipeline(kid, &valid_mbarrier_pipeline_3stage(), 384).is_ok());

    // (a) expect_tx mismatch: declared 16384 B, TMA only delivers 8192 B
    let mut bad_tx = valid_mbarrier_pipeline_3stage();
    bad_tx.ops.retain(|op| {
        !matches!(
            op,
            MbarrierOp::TmaLoad {
                stage: 0,
                payload_bytes: 8_192
            }
        )
    });
    assert!(matches!(
        verify_mbarrier_pipeline(kid, &bad_tx, 384),
        Err(VerifyError::MbarrierExpectTxMismatch {
            stage: 0,
            expected_bytes: 16_384,
            actual_bytes: 0,
            ..
        })
    ));

    // (b) Ring-parity violation: consumer fails to flip phase when wrapping stage 2 -> 0
    let mut bad_parity = valid_mbarrier_pipeline_3stage();
    for op in &mut bad_parity.ops {
        if let MbarrierOp::AdvanceStage {
            role: PipelineRole::Consumer,
            next_stage: 0,
            next_phase,
        } = op
        {
            *next_phase = 0; // should have flipped to 1!
        }
    }
    assert!(matches!(
        verify_mbarrier_pipeline(kid, &bad_parity, 384),
        Err(VerifyError::MbarrierPhaseParityViolation {
            role: PipelineRole::Consumer,
            expected_stage: 0,
            expected_phase: 1,
            observed_stage: 0,
            observed_phase: 0,
            ..
        })
    ));

    // (c) Wait before Init (init dominance violation)
    let wait_before_init = MbarrierPipelineSpec {
        id: 1,
        num_stages: 2,
        expected_arrive_count: 1,
        initial_consumer_full_phase: 0,
        initial_producer_empty_phase: 1,
        ops: vec![MbarrierOp::ConsumerWaitFull { stage: 0, phase: 0 }],
    };
    assert!(matches!(
        verify_mbarrier_pipeline(kid, &wait_before_init, 128),
        Err(VerifyError::MbarrierWaitBeforeInit { stage: 0, .. })
    ));

    // (d) Non-uniform mbarrier.init (LaneDivergent)
    let divergent_init = MbarrierPipelineSpec {
        id: 2,
        num_stages: 2,
        expected_arrive_count: 1,
        initial_consumer_full_phase: 0,
        initial_producer_empty_phase: 1,
        ops: vec![MbarrierOp::Init {
            stage: None,
            arrive_count: 1,
            uniformity: Uniformity::LaneDivergent,
        }],
    };
    assert!(matches!(
        verify_mbarrier_pipeline(kid, &divergent_init, 128),
        Err(VerifyError::MbarrierNonUniformInit {
            observed: Uniformity::LaneDivergent,
            required: Uniformity::CtaUniform,
            ..
        })
    ));

    // (e) Missing fence.proxy.async.shared::cta before TMA load
    let no_fence = MbarrierPipelineSpec {
        id: 3,
        num_stages: 2,
        expected_arrive_count: 1,
        initial_consumer_full_phase: 0,
        initial_producer_empty_phase: 1,
        ops: vec![
            MbarrierOp::Init {
                stage: None,
                arrive_count: 1,
                uniformity: Uniformity::CtaUniform,
            },
            MbarrierOp::ExpectTx {
                stage: 0,
                expect_bytes: 4096,
            },
            MbarrierOp::TmaLoad {
                stage: 0,
                payload_bytes: 4096,
            },
        ],
    };
    assert!(matches!(
        verify_mbarrier_pipeline(kid, &no_fence, 128),
        Err(VerifyError::MbarrierMissingProxyFence { stage: 0, .. })
    ));

    // (f) Consumer SMEM read before try_wait.parity
    let read_before_wait = MbarrierPipelineSpec {
        id: 4,
        num_stages: 2,
        expected_arrive_count: 1,
        initial_consumer_full_phase: 0,
        initial_producer_empty_phase: 1,
        ops: vec![
            MbarrierOp::Init {
                stage: None,
                arrive_count: 1,
                uniformity: Uniformity::CtaUniform,
            },
            MbarrierOp::ConsumerReadSmem { stage: 0 },
        ],
    };
    assert!(matches!(
        verify_mbarrier_pipeline(kid, &read_before_wait, 128),
        Err(VerifyError::MbarrierReadBeforeWait { stage: 0, .. })
    ));
}

// ============================================================================
// Pillar 4: Barrier-Interval SMEM/Global Race & Uniformity Structural Check
// ============================================================================

#[test]
fn barrier_intervals_reject_divergent_barriers_smem_global_races_and_spin_waits() {
    let kid = StepNodeId(0);

    // Valid plan passes
    assert!(verify_barrier_intervals(kid, &valid_barrier_plan(), 32, 384).is_ok());

    // (a) Rule B1: CTA barrier reached under LaneDivergent predicate
    let div_cta = BarrierIntervalPlan {
        ops: vec![
            IntervalOp::EnterRegion {
                predicate_uniformity: Uniformity::LaneDivergent,
            },
            IntervalOp::Barrier {
                id: 10,
                kind: BarrierKind::CtaSync,
            },
            IntervalOp::ExitRegion,
        ],
    };
    assert!(matches!(
        verify_barrier_intervals(kid, &div_cta, 32, 128),
        Err(VerifyError::DivergentBarrier {
            barrier_id: 10,
            observed: Uniformity::LaneDivergent,
            required: Uniformity::CtaUniform,
            ..
        })
    ));

    // (b) Rule B2: Subgroup collective under LaneDivergent predicate
    let div_sg = BarrierIntervalPlan {
        ops: vec![
            IntervalOp::EnterRegion {
                predicate_uniformity: Uniformity::LaneDivergent,
            },
            IntervalOp::Barrier {
                id: 11,
                kind: BarrierKind::SubgroupCollective,
            },
            IntervalOp::ExitRegion,
        ],
    };
    assert!(matches!(
        verify_barrier_intervals(kid, &div_sg, 32, 128),
        Err(VerifyError::DivergentBarrier {
            barrier_id: 11,
            observed: Uniformity::LaneDivergent,
            required: Uniformity::SubgroupUniform,
            ..
        })
    ));

    // (c) Rule B3: Named warp-group barrier participant count mismatch (4*32=128 != 96)
    let bad_wg_cnt = BarrierIntervalPlan {
        ops: vec![IntervalOp::Barrier {
            id: 12,
            kind: BarrierKind::WarpGroupNamed {
                participant_warps: 4,
                expected_threads: 96,
            },
        }],
    };
    assert!(matches!(
        verify_barrier_intervals(kid, &bad_wg_cnt, 32, 256),
        Err(VerifyError::BarrierParticipantCountMismatch {
            barrier_id: 12,
            expected_threads: 96,
            computed_threads: 128,
            ..
        })
    ));

    // (d) Unsynchronized SMEM Write/Read race on overlapping bytes in same barrier interval
    let smem_race = BarrierIntervalPlan {
        ops: vec![
            IntervalOp::Access(MemoryAccess {
                node_idx: 0,
                space: MemorySpace::shared(0),
                kind: AccessKind::Write,
                byte_range: ByteInterval::new(1024, 512),
                stage: Some(0),
                owner: AccessOwner::WarpGroup(0),
            }),
            IntervalOp::Access(MemoryAccess {
                node_idx: 1,
                space: MemorySpace::shared(0),
                kind: AccessKind::Read,
                byte_range: ByteInterval::new(1280, 512),
                stage: Some(0),
                owner: AccessOwner::WarpGroup(1),
            }),
        ],
    };
    assert!(matches!(
        verify_barrier_intervals(kid, &smem_race, 32, 256),
        Err(VerifyError::BarrierIntervalRace {
            interval_idx: 0,
            space: MemorySpace::Shared(0),
            overlap_offset: 1280,
            overlap_len: 256,
            ..
        })
    ));

    // (e) Unsynchronized Global Write/Write race on same tensor in same interval
    let global_race = BarrierIntervalPlan {
        ops: vec![
            IntervalOp::Access(MemoryAccess {
                node_idx: 0,
                space: MemorySpace::global(TensorId(4)),
                kind: AccessKind::Write,
                byte_range: ByteInterval::new(0, 64),
                stage: None,
                owner: AccessOwner::CtaShared,
            }),
            IntervalOp::Access(MemoryAccess {
                node_idx: 1,
                space: MemorySpace::global(TensorId(4)),
                kind: AccessKind::Write,
                byte_range: ByteInterval::new(32, 64),
                stage: None,
                owner: AccessOwner::CtaShared,
            }),
        ],
    };
    assert!(matches!(
        verify_barrier_intervals(kid, &global_race, 32, 128),
        Err(VerifyError::BarrierIntervalRace {
            space: MemorySpace::Global(4),
            overlap_offset: 32,
            overlap_len: 32,
            ..
        })
    ));

    // (f) Rule A1: Forbidden inter-CTA spin-wait
    let spin = BarrierIntervalPlan {
        ops: vec![IntervalOp::AtomicSpinWait {
            tensor: TensorId(8),
        }],
    };
    assert!(matches!(
        verify_barrier_intervals(kid, &spin, 32, 128),
        Err(VerifyError::InterCtaSpinWaitForbidden {
            tensor: TensorId(8),
            ..
        })
    ));
}

#[test]
fn scheduled_graph_rejects_overlapping_independent_smem_outputs_and_cycles() {
    let layout = LinearLayoutF2::identity(4); // 16 * 4 = 64 bytes

    // Two independent nodes writing overlapping SMEM offsets [0..64) and [32..96) -> race!
    let racy_graph = ScheduledGraph {
        nodes: vec![
            ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::ControlOrScalar {
                    block: empty_block(WorkDomainId(0)),
                },
                mapping: gpu_mapping(),
                outputs: vec![ResultEdge {
                    val: ValId(0),
                    residency: ValueResidency::Shared {
                        smem_offset: 0,
                        layout: layout.clone(),
                    },
                    consumers: vec![],
                }],
            },
            ScheduledNode {
                work_domains: vec![WorkDomainId(1)],
                kind: ScheduledNodeKind::ControlOrScalar {
                    block: empty_block(WorkDomainId(1)),
                },
                mapping: gpu_mapping(),
                outputs: vec![ResultEdge {
                    val: ValId(1),
                    residency: ValueResidency::Shared {
                        smem_offset: 32,
                        layout: layout.clone(),
                    },
                    consumers: vec![],
                }],
            },
        ],
    };
    assert!(matches!(
        verify_scheduled_graph(StepNodeId(0), &racy_graph),
        Err(VerifyError::BarrierIntervalRace {
            space: MemorySpace::Shared(0),
            overlap_offset: 32,
            overlap_len: 32,
            ..
        })
    ));

    // ResultEdge cycle inside ScheduledGraph -> rejected!
    let cyclic_graph = ScheduledGraph {
        nodes: vec![
            ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::ControlOrScalar {
                    block: empty_block(WorkDomainId(0)),
                },
                mapping: gpu_mapping(),
                outputs: vec![ResultEdge {
                    val: ValId(0),
                    residency: ValueResidency::Register,
                    consumers: vec![1],
                }],
            },
            ScheduledNode {
                work_domains: vec![WorkDomainId(1)],
                kind: ScheduledNodeKind::ControlOrScalar {
                    block: empty_block(WorkDomainId(1)),
                },
                mapping: gpu_mapping(),
                outputs: vec![ResultEdge {
                    val: ValId(1),
                    residency: ValueResidency::Register,
                    consumers: vec![0],
                }],
            },
        ],
    };
    assert!(matches!(
        verify_scheduled_graph(StepNodeId(0), &cyclic_graph),
        Err(VerifyError::ScheduledGraphCycle { .. })
    ));

    // PureExpr uniformity lattice over resolved ExecutionMapping axis bindings
    let mapping = gpu_mapping(); // cta=[0,1,2], warp=3, lane=4
    let parallel_axes = [AxisId(0), AxisId(1), AxisId(2), AxisId(3), AxisId(4)];
    let axis_u = seismic_schedule::verify::resolve_axis_uniformities(&parallel_axes, mapping);
    let val_u = std::collections::HashMap::new();
    assert_eq!(
        expr_uniformity(&PureExpr::Axis(AxisId(0)), &axis_u, &val_u),
        Uniformity::CtaUniform
    );
    assert_eq!(
        expr_uniformity(&PureExpr::Axis(AxisId(3)), &axis_u, &val_u),
        Uniformity::SubgroupUniform
    );
    assert_eq!(
        expr_uniformity(&PureExpr::Axis(AxisId(4)), &axis_u, &val_u),
        Uniformity::LaneDivergent
    );
    let mixed = PureExpr::Binary {
        op: PureBinaryOp::Add,
        lhs: Box::new(PureExpr::Axis(AxisId(0))),
        rhs: Box::new(PureExpr::Axis(AxisId(4))),
        dtype: DType::U32,
    };
    assert_eq!(
        expr_uniformity(&mixed, &axis_u, &val_u),
        Uniformity::LaneDivergent
    );
}

#[test]
fn non_vacuous_tile_pipeline_sync_protocol_fails_closed_when_stripped_or_mutated() {
    use seismic_operand::recipe::{
        MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency, MatrixScaleFormat,
        MatrixScaleSupport,
    };
    use seismic_schedule::{
        build_kernel_sync_protocol, CtaSwizzlePolicy, EpilogueFusionPolicy, InlineDequantStage,
        LaunchLocalSmemLayout, StepNode, TileAsyncLoadKind, TilePipelineSpec, WarpRoleSplit,
    };

    let target = sm120_target();
    let prog = single_domain_program();
    let graph = scalar_graph(WorkDomainId(0), empty_block(WorkDomainId(0)));
    let grid = DispatchGrid::Direct([SymExpr::Const(16), SymExpr::Const(16), SymExpr::Const(1)]);
    let block = [384u32, 1, 1];
    let budget = ResourceBudget {
        regs_per_thread: 168,
        smem_bytes: 64 * 1024,
        min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
    };
    let nvfp4_mma = MatrixAtomSpec {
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
    let tma_pipeline = TilePipelineSpec {
        mma: nvfp4_mma,
        tile_m: 128,
        tile_n: 128,
        tile_k: 128,
        k_substeps: 2,
        stage_count: 3,
        register_buffered_copy: false,
        a_load: TileAsyncLoadKind::TmaBulk2D {
            code_tma_desc_ordinal: 0,
            scale_tma_desc_ordinal: Some(2),
            stage_tx_bytes: 10_240,
            box_elem_bytes: 4,
            scale_packets_per_sb: Some(2),
        },
        b_load: TileAsyncLoadKind::TmaBulk2D {
            code_tma_desc_ordinal: 1,
            scale_tma_desc_ordinal: Some(3),
            stage_tx_bytes: 10_240,
            box_elem_bytes: 4,
            scale_packets_per_sb: Some(2),
        },
        a_dequant: InlineDequantStage::BlockScaledNative {
            packets_per_sb: 2,
            scale_tile_bytes: 128,
        },
        b_dequant: InlineDequantStage::BlockScaledNative {
            packets_per_sb: 2,
            scale_tile_bytes: 128,
        },
        warp_split: WarpRoleSplit::ProducerConsumer {
            producer_warps: 4,
            consumer_warps: 8,
            warps_m: 2,
            warps_n: 4,
            producer_regs: 40,
            consumer_regs: 232,
        },
        cta_swizzle: CtaSwizzlePolicy::SerpentineM {
            group_m: 8,
            persistent_sm_count: None,
        },
        smem_layout: LaunchLocalSmemLayout {
            total_smem_bytes: 64 * 1024,
            ..Default::default()
        },
        a_swizzle: None,
        b_swizzle: None,
        epilogue: EpilogueFusionPolicy::RowScaledStoreMasked,
        cpu_reg_tile: None,
    };

    // 1. Complete protocol built by `build_kernel_sync_protocol` passes all 4 pillars non-vacuously.
    let sync = build_kernel_sync_protocol(&graph, block, budget, &target, Some(&tma_pipeline), None);
    let coord = seismic_schedule::LogicalParticipantMap::from_scheduled_graph(
        &graph,
        grid.clone(),
        block,
        32,
        None,
    )
    .to_coordinate_map();
    let mut pb = PlanBuilder::new(&prog, target.clone());
    pb.push_kernel_with_pipeline(
        graph.clone(),
        grid.clone(),
        block,
        budget,
        None,
        sync.clone(),
        None,
        coord.clone(),
        Some(tma_pipeline.clone()),
    )
    .expect("push valid TMA pipeline kernel");
    let art = pb
        .finish(PlanOptimality::AnalyticalHeuristic { stages: 1 })
        .expect("finish valid TMA artifact");
    let summary = verify_artifact(&art).expect("valid TMA sync protocol must verify");
    assert!(summary.mbarrier_pipelines_checked >= 1);
    assert!(summary.warp_groups_checked >= 2);
    assert!(summary.barrier_intervals_checked >= 1);

    // Helper to build a StepGraph with a mutated sync protocol and run verify_step_graph.
    // Note: PlanBuilder::finish() also runs verify_artifact() unconditionally, so we
    // verify BOTH PlanBuilder::finish() rejection AND direct verify_step_graph() error typing.
    let verify_mutated = |mutated_sync: KernelSyncProtocol| -> Result<_, VerifyError> {
        let mut pb2 = PlanBuilder::new(&prog, target.clone());
        pb2.push_kernel_with_pipeline(
            graph.clone(),
            grid.clone(),
            block,
            budget,
            None,
            mutated_sync.clone(),
            None,
            coord.clone(),
            Some(tma_pipeline.clone()),
        )
        .expect("push mutated kernel");
        assert!(
            pb2.finish(PlanOptimality::AnalyticalHeuristic { stages: 1 })
                .is_err(),
            "PlanBuilder::finish() must reject mutated/stripped KernelSyncProtocol fail-closed"
        );
        let StepNode::Kernel(valid_k) = &art.step_graph().nodes()[0] else {
            panic!("expected kernel");
        };
        let mutated_k = valid_k.with_sync_protocol(mutated_sync);
        let sg = seismic_schedule::StepGraph::from_parts(vec![StepNode::Kernel(mutated_k)], vec![]);
        seismic_schedule::verify_step_graph(&sg, &target)
    };

    // 2. Stripping mbarrier_pipelines fails closed with MissingMbarrierProtocol.
    let mut no_mbar = sync.clone();
    no_mbar.mbarrier_pipelines.clear();
    assert!(matches!(
        verify_mutated(no_mbar),
        Err(VerifyError::MissingMbarrierProtocol { .. })
    ));

    // 3. Stripping warp_spec fails closed with MissingWarpSpecProtocol.
    let mut no_ws = sync.clone();
    no_ws.warp_spec = None;
    assert!(matches!(
        verify_mutated(no_ws),
        Err(VerifyError::MissingWarpSpecProtocol { .. })
    ));

    // 4. Stripping barrier_plan on SMEM > 0 fails closed with MissingBarrierIntervalPlan.
    let mut no_bar = sync.clone();
    no_bar.barrier_plan = None;
    assert!(matches!(
        verify_mutated(no_bar),
        Err(VerifyError::MissingBarrierIntervalPlan { .. })
    ));

    // 5. Mutating consumer_regs to 248 overflows SM register file (128*40 + 256*248 = 68,608 > 65,536).
    let mut bad_regs = sync.clone();
    if let Some(ref mut ws) = bad_regs.warp_spec {
        ws.warp_groups[1].target_regs_per_thread = 248;
        ws.warp_groups[1].actions[0] = WarpGroupAction::SetMaxNRegInc { regs: 248 };
    }
    assert!(verify_mutated(bad_regs).is_err());

    // 6. Mutating expect_bytes by +16 B fails closed with MbarrierExpectTxMismatch.
    let mut bad_tx = sync;
    for op in &mut bad_tx.mbarrier_pipelines[0].ops {
        if let MbarrierOp::ExpectTx { expect_bytes, .. } = op {
            *expect_bytes += 16;
            break;
        }
    }
    assert!(matches!(
        verify_mutated(bad_tx),
        Err(VerifyError::MbarrierExpectTxMismatch { .. })
    ));

    let StepNode::Kernel(k) = &art.step_graph().nodes()[0] else {
        panic!("expected kernel");
    };
    assert!(k.tile_pipeline().is_some());
}
