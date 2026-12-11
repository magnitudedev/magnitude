use std::collections::HashMap;

use seismic_lang::types::DType;
use seismic_loop_ir::{
    AdmitContract, AxisId, Block, ControlScopeId, LoopProgram, PhysicalView, PureExpr,
    RegionValue, Stmt, StmtId, StorageAccess, StorageId, SymExpr, TensorDecl, TensorId, TensorRole,
    ValId, WorkDomainId, WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
};
use seismic_schedule::{
    compute_launch_live_boundaries, derive_program_val_footprints, partition_and_fuse_dag,
    partition_and_fuse_stages, plan_dag_scratch, score_fusion, verify_partition_and_scratch_plan,
    AffineIntraTilePerm, DagStage, DependencyEdgeKind, ExecutionMapping, FusionCostModel,
    FusionRejectReason, FusionRule, FusionScoreInput, FusionStage, GlobalSlot, OutputResidency,
    ResultEdge, ScatterDisjointness, ScheduledNode, ScheduledNodeKind, ScratchTier,
    ScratchValueKey, SharedSlot, StageAccess, StageDag, StagePattern, TargetContext, ValFootprint,
    ValueReplicationScope, ValueResidency, GLOBAL_WORKSPACE_ALIGN, SHARED_SCRATCH_ALIGN,
};

fn gpu_mapping() -> ExecutionMapping {
    ExecutionMapping::GpuSimt {
        cta_axes: [0, 1, 2],
        warp_axis: 3,
        lane_axis: 4,
    }
}

fn cpu_mapping() -> ExecutionMapping {
    ExecutionMapping::CpuSimd {
        worker_axis: 0,
        simd_axis: 1,
        simd_lanes: 8,
    }
}

fn sm120_target() -> TargetContext {
    TargetContext {
        name: "sm120-test".to_string(),
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 16,
        max_smem_bytes_per_cta: 49_152,
        max_smem_bytes_per_sm: 101_376,
        max_regs_per_thread: 255,
        max_regs_per_sm: 65_536,
        reg_alloc_granularity: 8,
        supported_subgroup_sizes: [32, 32],
        supported_mmas: Vec::new(),
        supports_in_dispatch_host_poll: true,
        supports_shared_u16: true,
        max_grid_dim: None,
    }
}

fn default_cost_model() -> FusionCostModel {
    FusionCostModel {
        launch_overhead_us: 2.0,
        dram_bw_gb_s: 256.0,
        dynamic_caching_union_tax: false,
    }
}

fn make_tensor_decl(id: u32, role: TensorRole, extents: Vec<i64>, dtype: DType) -> TensorDecl {
    TensorDecl {
        id: TensorId(id),
        view: PhysicalView {
            storage: StorageId(id),
            repr: seismic_lang::registry::representation("f32").unwrap(),
            decoded_dtype: dtype,
            extents: extents.into_iter().map(SymExpr::Const).collect(),
            strides: Vec::new(),
            byte_offset: SymExpr::Const(0),
            generation: 0,
            access: match role {
                TensorRole::Input => StorageAccess::DeviceRead,
                _ => StorageAccess::DeviceReadWrite,
            },
            slab: None,
        },
        role,
    }
}

fn empty_block(scope: u32, domain: u32, stmts: Vec<(StmtId, Stmt)>) -> Block {
    Block {
        scope: ControlScopeId(scope),
        domain: WorkDomainId(domain),
        params: Vec::new(),
        stmts,
        yields: Vec::new(),
        local_scratches: Vec::new(),
    }
}

fn make_contract_node(wd: u32, stmts: Vec<StmtId>, out_val: u32, out_tid: u32) -> ScheduledNode {
    ScheduledNode {
        work_domains: vec![WorkDomainId(wd)],
        kind: ScheduledNodeKind::Contract {
            stmts,
            recipes: Vec::new(),
            tile_m: 16,
            tile_n: 64,
            tile_k: 64,
            stages: 2,
            use_cp_async: false,
            streaming_loads: false,
            smem_swizzle: None,
        },
        mapping: gpu_mapping(),
        outputs: vec![ResultEdge {
            val: ValId(out_val),
            residency: ValueResidency::Global(TensorId(out_tid)),
            consumers: Vec::new(),
        }],
    }
}

fn make_parallel_node(wd: u32, stmts: Vec<StmtId>, out_val: u32, out_tid: u32) -> ScheduledNode {
    ScheduledNode {
        work_domains: vec![WorkDomainId(wd)],
        kind: ScheduledNodeKind::ExactOrderedParallelOut {
            stmts,
            parallel_output_axes: vec![0],
        },
        mapping: gpu_mapping(),
        outputs: vec![ResultEdge {
            val: ValId(out_val),
            residency: ValueResidency::Global(TensorId(out_tid)),
            consumers: Vec::new(),
        }],
    }
}

/// Test 1: Full `dense_expand`-shaped 6-stage DAG:
/// `RMSNorm` prologue (0) -> horizontal `gate` (1) + `up` (2) siblings ->
/// `scale_gate` (3) + `scale_up` (4) -> `glu` epilogue (5).
///
/// Proves:
/// - 6 launches fuse into **1 launch** via `HorizontalSiblingMerge` + `PrologueInline` + epilogue.
/// - `plan_dag_scratch` promotes `normalized` to `Shared` and
///   `gate_sum`/`up_sum`/`gate`/`up` to `Registers` -> **0 global scratch bytes**!
/// - `verify_partition_and_scratch_plan` confirms all structural invariants.
#[test]
fn dense_expand_dag_fuses_6_launches_to_1_with_zero_global_scratch() {
    let target = sm120_target();
    let model = default_cost_model();

    // Tensors:
    // 0: residual (Input)
    // 1: gate_weight (Input)
    // 2: up_weight (Input)
    // 3: normalized (Scratch, 1 x 256 f32 = 1024 B -> Shared for cross-warp prologue -> contraction)
    // 4: gate_sum (Scratch, 1 x 8 f32 = 32 B -> Register)
    // 5: up_sum (Scratch, 1 x 8 f32 = 32 B -> Register)
    // 6: gate (Scratch, 1 x 8 f32 = 32 B -> Register)
    // 7: up (Scratch, 1 x 8 f32 = 32 B -> Register)
    // 8: product (Output)
    let t_residual = TensorId(0);
    let t_gate_w = TensorId(1);
    let t_up_w = TensorId(2);
    let t_norm = TensorId(3);
    let t_gate_sum = TensorId(4);
    let t_up_sum = TensorId(5);
    let t_gate = TensorId(6);
    let t_up = TensorId(7);
    let t_product = TensorId(8);

    let idx_lane = vec![PureExpr::Axis(AxisId(0))];
    let idx_k = vec![PureExpr::Axis(AxisId(1))];

    let program_stmts = vec![
        // Stage 0: RMSNorm writes normalized[axis0]
        (
            StmtId(0),
            Stmt::Store {
                scope: ControlScopeId(0),
                tensor: t_norm,
                indices: idx_lane.clone(),
                value: PureExpr::Val(ValId(10)),
            },
        ),
        // Stage 1: gate_proj reads normalized[axis1] (cross-warp), writes gate_sum[axis0]
        (
            StmtId(1),
            Stmt::Load {
                scope: ControlScopeId(0),
                dst: ValId(11),
                tensor: t_norm,
                indices: idx_k.clone(),
                dtype: DType::F32,
                component: None,
            },
        ),
        (
            StmtId(2),
            Stmt::Store {
                scope: ControlScopeId(0),
                tensor: t_gate_sum,
                indices: idx_lane.clone(),
                value: PureExpr::Val(ValId(11)),
            },
        ),
        // Stage 2: up_proj reads normalized[axis1] (cross-warp), writes up_sum[axis0]
        (
            StmtId(3),
            Stmt::Load {
                scope: ControlScopeId(0),
                dst: ValId(12),
                tensor: t_norm,
                indices: idx_k,
                dtype: DType::F32,
                component: None,
            },
        ),
        (
            StmtId(4),
            Stmt::Store {
                scope: ControlScopeId(0),
                tensor: t_up_sum,
                indices: idx_lane.clone(),
                value: PureExpr::Val(ValId(12)),
            },
        ),
        // Stage 3: scale_gate reads gate_sum[axis0], writes gate[axis0] (same-lane!)
        (
            StmtId(5),
            Stmt::Load {
                scope: ControlScopeId(0),
                dst: ValId(13),
                tensor: t_gate_sum,
                indices: idx_lane.clone(),
                dtype: DType::F32,
                component: None,
            },
        ),
        (
            StmtId(6),
            Stmt::Store {
                scope: ControlScopeId(0),
                tensor: t_gate,
                indices: idx_lane.clone(),
                value: PureExpr::Val(ValId(13)),
            },
        ),
        // Stage 4: scale_up reads up_sum[axis0], writes up[axis0] (same-lane!)
        (
            StmtId(7),
            Stmt::Load {
                scope: ControlScopeId(0),
                dst: ValId(14),
                tensor: t_up_sum,
                indices: idx_lane.clone(),
                dtype: DType::F32,
                component: None,
            },
        ),
        (
            StmtId(8),
            Stmt::Store {
                scope: ControlScopeId(0),
                tensor: t_up,
                indices: idx_lane.clone(),
                value: PureExpr::Val(ValId(14)),
            },
        ),
        // Stage 5: glu reads gate[axis0] & up[axis0], writes product[axis0]
        (
            StmtId(9),
            Stmt::Load {
                scope: ControlScopeId(0),
                dst: ValId(15),
                tensor: t_gate,
                indices: idx_lane.clone(),
                dtype: DType::F32,
                component: None,
            },
        ),
        (
            StmtId(10),
            Stmt::Load {
                scope: ControlScopeId(0),
                dst: ValId(16),
                tensor: t_up,
                indices: idx_lane.clone(),
                dtype: DType::F32,
                component: None,
            },
        ),
        (
            StmtId(11),
            Stmt::Store {
                scope: ControlScopeId(0),
                tensor: t_product,
                indices: idx_lane,
                value: PureExpr::Val(ValId(15)),
            },
        ),
    ];

    let program = LoopProgram {
        source_hash: 0xDEAD_BEEF,
        params: Vec::new(),
        tensors: vec![
            make_tensor_decl(0, TensorRole::Input, vec![1, 256], DType::F32),
            make_tensor_decl(1, TensorRole::Input, vec![256, 256], DType::F32),
            make_tensor_decl(2, TensorRole::Input, vec![256, 256], DType::F32),
            make_tensor_decl(3, TensorRole::Scratch, vec![1, 256], DType::F32),
            make_tensor_decl(4, TensorRole::Scratch, vec![1, 8], DType::F32),
            make_tensor_decl(5, TensorRole::Scratch, vec![1, 8], DType::F32),
            make_tensor_decl(6, TensorRole::Scratch, vec![1, 8], DType::F32),
            make_tensor_decl(7, TensorRole::Scratch, vec![1, 8], DType::F32),
            make_tensor_decl(8, TensorRole::Output, vec![1, 8], DType::F32),
        ],
        body: empty_block(0, 0, program_stmts),
        result: RegionValue::Tensor(t_product),
        use_edges: Vec::new(),
        admit: AdmitContract::Standard,
        work_domains: (0..6)
            .map(|id| WorkDomainRecord {
                id: WorkDomainId(id),
                kind: WorkDomainKind::Parallel,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            })
            .collect(),
    };

    let bytes_map: HashMap<TensorId, u64> = HashMap::from([
        (t_norm, 1024),
        (t_gate_sum, 32),
        (t_up_sum, 32),
        (t_gate, 32),
        (t_up, 32),
    ]);

    // 0: RMSNorm prologue
    let mut s0 = DagStage::from_fusion_stage(
        FusionStage {
            node: make_parallel_node(0, vec![StmtId(0)], 10, t_norm.0),
            output_tile_extent: 256,
            split_k: 1,
            access: StageAccess::Root,
        },
        StagePattern::TileLocalReduce,
    );
    s0.reads_tensors = vec![t_residual];
    s0.writes_tensors = vec![t_norm];
    s0.tensor_bytes = bytes_map.clone();

    // 1: gate_proj Contraction
    let mut s1 = DagStage::from_fusion_stage(
        FusionStage {
            node: make_contract_node(1, vec![StmtId(1), StmtId(2)], 11, t_gate_sum.0),
            output_tile_extent: 64,
            split_k: 1,
            access: StageAccess::PrologueInline {
                producer: 0,
                slice: None,
            },
        },
        StagePattern::Contraction,
    );
    s1.reads_tensors = vec![t_norm, t_gate_w];
    s1.writes_tensors = vec![t_gate_sum];
    s1.tensor_bytes = bytes_map.clone();

    // 2: up_proj Contraction (horizontal sibling sharing `normalized`!)
    let mut s2 = DagStage::from_fusion_stage(
        FusionStage {
            node: make_contract_node(2, vec![StmtId(3), StmtId(4)], 12, t_up_sum.0),
            output_tile_extent: 64,
            split_k: 1,
            access: StageAccess::PrologueInline {
                producer: 0,
                slice: None,
            },
        },
        StagePattern::Contraction,
    );
    s2.reads_tensors = vec![t_norm, t_up_w];
    s2.writes_tensors = vec![t_up_sum];
    s2.tensor_bytes = bytes_map.clone();

    // 3: scale_gate Pointwise
    let mut s3 = DagStage::from_fusion_stage(
        FusionStage {
            node: make_parallel_node(3, vec![StmtId(5), StmtId(6)], 13, t_gate.0),
            output_tile_extent: 64,
            split_k: 1,
            access: StageAccess::DisjointScatter {
                producers: vec![1],
                disjointness: ScatterDisjointness::ProvenDisjoint {
                    injective_axes: vec![0],
                },
            },
        },
        StagePattern::Pointwise,
    );
    s3.reads_tensors = vec![t_gate_sum];
    s3.writes_tensors = vec![t_gate];
    s3.tensor_bytes = bytes_map.clone();

    // 4: scale_up Pointwise
    let mut s4 = DagStage::from_fusion_stage(
        FusionStage {
            node: make_parallel_node(4, vec![StmtId(7), StmtId(8)], 14, t_up.0),
            output_tile_extent: 64,
            split_k: 1,
            access: StageAccess::DisjointScatter {
                producers: vec![2],
                disjointness: ScatterDisjointness::ProvenDisjoint {
                    injective_axes: vec![0],
                },
            },
        },
        StagePattern::Pointwise,
    );
    s4.reads_tensors = vec![t_up_sum];
    s4.writes_tensors = vec![t_up];
    s4.tensor_bytes = bytes_map.clone();

    // 5: glu Pointwise join
    let mut s5 = DagStage::from_fusion_stage(
        FusionStage {
            node: make_parallel_node(5, vec![StmtId(9), StmtId(10), StmtId(11)], 15, t_product.0),
            output_tile_extent: 64,
            split_k: 1,
            access: StageAccess::DisjointScatter {
                producers: vec![3, 4],
                disjointness: ScatterDisjointness::ProvenDisjoint {
                    injective_axes: vec![0],
                },
            },
        },
        StagePattern::Pointwise,
    );
    s5.reads_tensors = vec![t_gate, t_up];
    s5.writes_tensors = vec![t_product];
    s5.tensor_bytes = bytes_map;

    let dag = StageDag::from_stages(vec![s0, s1, s2, s3, s4, s5]).expect("valid dense_expand DAG");
    let plan = partition_and_fuse_dag(&dag, &target, &model).expect("priority DAG fusion");

    // 6 launches -> 1 launch!
    assert_eq!(
        plan.launches.len(),
        1,
        "expected 6-stage dense_expand DAG to fuse into 1 launch, got {}",
        plan.launches.len()
    );
    assert_eq!(plan.launches[0].stage_indices, vec![0, 1, 2, 3, 4, 5]);
    assert!(plan.cuts.is_empty(), "expected zero fusion cuts");

    let rules = &plan.launches[0].applied_rules;
    assert!(
        rules
            .iter()
            .any(|&(_, _, r)| r == FusionRule::HorizontalSiblingMerge),
        "expected HorizontalSiblingMerge for gate+up siblings, got {rules:?}"
    );
    assert!(
        rules.iter().any(|&(_, _, r)| r == FusionRule::PrologueInline),
        "expected PrologueInline for RMSNorm prologue, got {rules:?}"
    );

    // DAG scratch promotion pass: 0 global scratch bytes!
    let footprints = derive_program_val_footprints(&program, &dag);
    let scratch_plan =
        plan_dag_scratch(&dag, &plan, &footprints, &[0], &target).expect("dag scratch plan");
    verify_partition_and_scratch_plan(&dag, &plan, &scratch_plan, &target)
        .expect("verified dense_expand scratch plan");
    assert_eq!(
        scratch_plan.total_global_workspace_bytes, 0,
        "expected 0 global workspace bytes for fused dense_expand"
    );
    let norm_alloc = scratch_plan
        .allocation_for_tensor(t_norm)
        .expect("normalized allocation");
    assert_eq!(norm_alloc.tier, ScratchTier::Shared);
    assert_eq!(
        norm_alloc.shared_slot,
        Some(SharedSlot {
            byte_offset: 0,
            byte_len: 1024,
            aligned_bytes: 1024,
        }),
        "normalized should promote to CTA Shared, got {norm_alloc:?}"
    );
    assert!(norm_alloc.external_slot.is_none());
    for tid in [t_gate_sum, t_up_sum, t_gate, t_up] {
        let alloc = scratch_plan
            .allocation_for_tensor(tid)
            .unwrap_or_else(|| panic!("missing allocation for {tid:?}"));
        assert_eq!(
            alloc.tier,
            ScratchTier::Registers,
            "scratch {tid:?} should promote to Registers, got {alloc:?}"
        );
        assert!(alloc.shared_slot.is_none());
        assert!(alloc.external_slot.is_none());
    }
}

/// Test 2: Fan-out diamond (Astra Boundary #2):
/// Producer `P` (stage 0) feeds BOTH fused consumer `C1` (stage 1) AND unfused
/// sibling `C2` (stage 2, cut due to `AliasingScatterWrite`).
///
/// Proves BOTH register forwarding to `C1` AND `Global(tid)` publication for `C2`
/// are preserved — NEVER silently dropping publication!
#[test]
fn fan_out_diamond_preserves_register_forwarding_and_global_publication() {
    let t_shared = TensorId(10);
    let t_out1 = TensorId(11);
    let t_out2 = TensorId(12);

    let stages = vec![
        // Stage 0: Producer writing t_shared
        FusionStage {
            node: make_parallel_node(0, vec![StmtId(0)], 100, t_shared.0),
            output_tile_extent: 64,
            split_k: 1,
            access: StageAccess::Root,
        },
        // Stage 1: Fused consumer C1
        FusionStage {
            node: make_parallel_node(1, vec![StmtId(1)], 101, t_out1.0),
            output_tile_extent: 64,
            split_k: 1,
            access: StageAccess::DisjointScatter {
                producers: vec![0],
                disjointness: ScatterDisjointness::ProvenDisjoint {
                    injective_axes: vec![0],
                },
            },
        },
        // Stage 2: Unfused sibling C2 (rejected due to AliasingScatterWrite!)
        FusionStage {
            node: make_parallel_node(2, vec![StmtId(2)], 102, t_out2.0),
            output_tile_extent: 64,
            split_k: 1,
            access: StageAccess::DisjointScatter {
                producers: vec![0],
                disjointness: ScatterDisjointness::MayAlias,
            },
        },
    ];

    let plan = partition_and_fuse_stages(&stages).expect("fan-out partitioning");
    assert_eq!(plan.launches.len(), 2, "C1 fuses with P; C2 stays in launch 1");
    assert_eq!(plan.launches[0].stage_indices, vec![0, 1]);
    assert_eq!(plan.launches[1].stage_indices, vec![2]);
    assert_eq!(plan.cuts.len(), 1);
    assert_eq!(plan.cuts[0].reason, FusionRejectReason::AliasingScatterWrite);

    // Verify Astra Boundary #2 fix on producer P (node 0 in launch 0):
    let p_res = plan.launches[0]
        .output_residency(0, ValId(100))
        .expect("producer output residency recorded");
    assert_eq!(
        p_res.residency,
        OutputResidency::FanOut {
            register_forwarded: true,
            also_publish: ValueResidency::Global(t_shared),
        }
    );
    assert_eq!(p_res.fused_consumers, vec![1]);
    assert_eq!(p_res.external_consumers, vec![2]);

    // ScheduledNode::outputs MUST retain BOTH Register forwarding AND Global(t_shared)!
    let p_outputs = &plan.launches[0].graph.nodes[0].outputs;
    assert!(
        p_outputs
            .iter()
            .any(|e| e.residency == ValueResidency::Register && e.consumers.contains(&1)),
        "expected Register edge forwarded to local consumer 1, got {p_outputs:?}"
    );
    assert!(
        p_outputs
            .iter()
            .any(|e| e.residency == ValueResidency::Global(t_shared)),
        "expected Global(t_shared) publication preserved for unfused sibling C2, got {p_outputs:?}"
    );

    // Also verify `plan_dag_scratch` keeps the FanOut tensor in Global (with local forwarding)!
    let mut dag_stages: Vec<DagStage> = stages
        .iter()
        .cloned()
        .map(|st| DagStage::from_fusion_stage(st, StagePattern::Pointwise))
        .collect();
    dag_stages[0].writes_tensors = vec![t_shared];
    dag_stages[1].reads_tensors = vec![t_shared];
    dag_stages[1].writes_tensors = vec![t_out1];
    dag_stages[2].reads_tensors = vec![t_shared];
    dag_stages[2].writes_tensors = vec![t_out2];
    let dag = StageDag::from_stages(dag_stages).expect("valid fan-out DAG");
    let mut plan_with_bounds = plan;
    plan_with_bounds.group_boundaries =
        compute_launch_live_boundaries(&dag, &plan_with_bounds.launches);

    let program = LoopProgram {
        source_hash: 0xFACE,
        params: Vec::new(),
        tensors: vec![
            make_tensor_decl(10, TensorRole::Scratch, vec![64], DType::F32),
            make_tensor_decl(11, TensorRole::Output, vec![64], DType::F32),
            make_tensor_decl(12, TensorRole::Output, vec![64], DType::F32),
        ],
        body: empty_block(0, 0, Vec::new()),
        result: RegionValue::Tensor(t_out1),
        use_edges: Vec::new(),
        admit: AdmitContract::Standard,
        work_domains: Vec::new(),
    };
    let footprints = derive_program_val_footprints(&program, &dag);
    let target = sm120_target();
    let scratch_plan = plan_dag_scratch(
        &dag,
        &plan_with_bounds,
        &footprints,
        &vec![0; plan_with_bounds.launches.len()],
        &target,
    )
    .expect("dag scratch plan");
    verify_partition_and_scratch_plan(&dag, &plan_with_bounds, &scratch_plan, &target)
        .expect("verified fan-out scratch plan");
    let shared_alloc = scratch_plan
        .allocation_for_tensor(t_shared)
        .expect("t_shared allocation");
    assert_eq!(shared_alloc.tier, ScratchTier::Global);
    assert!(
        matches!(
            shared_alloc.external_slot,
            Some(GlobalSlot {
                byte_len: SymExpr::Const(256),
                ..
            })
        ),
        "FanOut scratch tensor must remain in Global workspace, got {shared_alloc:?}"
    );
    assert!(
        shared_alloc.local_forwarding.is_some(),
        "FanOut scratch tensor must preserve local forwarding to fused consumer C1"
    );
}

/// Test 3: Cycle-prevention check via `StageDag` O(1) reachability bitset.
///
/// In `A (0) -> B (1) -> C (2)` where `B` is unfused (e.g. `GridBoundary` /
/// `CpuSimd` incompatible mapping) and `A` and `C` share an input tensor `X`:
/// merging `A` and `C` would create a cycle `{A, C} -> B -> {A, C}`!
/// Proves `StageDag::would_fusion_create_cycle(0, 2) == true` and
/// `partition_and_fuse_dag` forbids fusing `A` and `C`.
#[test]
fn stage_dag_reachability_bitset_prevents_cycle_across_unfused_middle_stage() {
    let target = sm120_target();
    let model = default_cost_model();

    let t_x = TensorId(0);
    let t_ab = TensorId(1);
    let t_bc = TensorId(2);
    let t_out = TensorId(3);

    // A (GPU Pointwise): reads X, writes t_ab
    let mut a = DagStage::from_fusion_stage(
        FusionStage {
            node: make_parallel_node(0, vec![StmtId(0)], 1, t_ab.0),
            output_tile_extent: 64,
            split_k: 1,
            access: StageAccess::Root,
        },
        StagePattern::Pointwise,
    );
    a.reads_tensors = vec![t_x];
    a.writes_tensors = vec![t_ab];
    a.tensor_bytes.insert(t_x, 4096);

    // B (CPU GridBoundary): reads t_ab, writes t_bc (cannot fuse with GPU A or C!)
    let mut b_node = make_parallel_node(1, vec![StmtId(1)], 2, t_bc.0);
    b_node.mapping = cpu_mapping();
    let mut b = DagStage::from_fusion_stage(
        FusionStage {
            node: b_node,
            output_tile_extent: 64,
            split_k: 1,
            access: StageAccess::Root,
        },
        StagePattern::GridBoundary,
    );
    b.reads_tensors = vec![t_ab];
    b.writes_tensors = vec![t_bc];

    // C (GPU Pointwise): reads t_bc AND shared input X, writes t_out
    let mut c = DagStage::from_fusion_stage(
        FusionStage {
            node: make_parallel_node(2, vec![StmtId(2)], 3, t_out.0),
            output_tile_extent: 64,
            split_k: 1,
            access: StageAccess::Root,
        },
        StagePattern::Pointwise,
    );
    c.reads_tensors = vec![t_bc, t_x];
    c.writes_tensors = vec![t_out];
    c.tensor_bytes.insert(t_x, 4096);

    let dag = StageDag::from_stages(vec![a, b, c]).expect("valid A -> B -> C DAG");

    // O(1) reachability bitset queries
    assert!(dag.can_reach(0, 1));
    assert!(dag.can_reach(1, 2));
    assert!(dag.can_reach(0, 2));
    assert!(!dag.can_reach(2, 0));
    assert!(
        dag.would_fusion_create_cycle(0, 2),
        "fusing A and C around unfused B MUST be flagged as a cycle"
    );
    assert!(!dag.would_fusion_create_cycle(0, 1));
    assert!(!dag.would_fusion_create_cycle(1, 2));

    let plan = partition_and_fuse_dag(&dag, &target, &model).expect("cycle-free partition");
    assert_eq!(
        plan.launches.len(),
        3,
        "A, B, C must stay in 3 separate launches (no A+C cycle!)"
    );
    assert_eq!(plan.launches[0].stage_indices, vec![0]);
    assert_eq!(plan.launches[1].stage_indices, vec![1]);
    assert_eq!(plan.launches[2].stage_indices, vec![2]);
}

/// Test 4: `StageDag` retains ALL RAW, WAR, WAW, Alias, and ObservableEffect edges
/// (not just a single latest producer!).
#[test]
fn stage_dag_retains_all_raw_war_waw_alias_and_observable_effect_edges() {
    let t0 = TensorId(0);
    let t1 = TensorId(1);
    let t_alias = TensorId(2);
    let shared_storage = StorageId(99);

    let mut s0 = DagStage::from_fusion_stage(
        FusionStage {
            node: make_parallel_node(0, vec![], 0, t0.0),
            output_tile_extent: 32,
            split_k: 1,
            access: StageAccess::Root,
        },
        StagePattern::Pointwise,
    );
    s0.writes_tensors = vec![t0];
    s0.reads_tensors = vec![t1];
    s0.storage_aliases = vec![(t0, shared_storage)];
    s0.has_observable_effect = true;

    let mut s1 = DagStage::from_fusion_stage(
        FusionStage {
            node: make_parallel_node(1, vec![], 1, t1.0),
            output_tile_extent: 32,
            split_k: 1,
            access: StageAccess::Root,
        },
        StagePattern::Pointwise,
    );
    s1.writes_tensors = vec![t0, t1]; // WAW on t0, WAR on t1!
    s1.reads_tensors = vec![t_alias]; // Alias with t0 via shared_storage!
    s1.storage_aliases = vec![(t_alias, shared_storage)];
    s1.has_observable_effect = true;

    let mut s2 = DagStage::from_fusion_stage(
        FusionStage {
            node: make_parallel_node(2, vec![], 2, 3),
            output_tile_extent: 32,
            split_k: 1,
            access: StageAccess::Root,
        },
        StagePattern::Pointwise,
    );
    // Reads t0 written by BOTH s0 and s1 -> BOTH RAW edges (0->2 and 1->2) retained!
    s2.reads_tensors = vec![t0];

    let dag = StageDag::from_stages(vec![s0, s1, s2]).expect("valid DAG");
    assert_eq!(dag.raw_producers(2), vec![0, 1], "must retain ALL producers");
    assert!(
        !dag.edges_of_kind(DependencyEdgeKind::War).is_empty(),
        "expected WAR edge"
    );
    assert!(
        !dag.edges_of_kind(DependencyEdgeKind::Waw).is_empty(),
        "expected WAW edge"
    );
    assert!(
        !dag.edges_of_kind(DependencyEdgeKind::Alias).is_empty(),
        "expected Alias edge"
    );
    assert!(
        !dag.edges_of_kind(DependencyEdgeKind::ObservableEffect)
            .is_empty(),
        "expected ObservableEffect edge"
    );
}

/// Test 5: Resource budget & `split_k > 1` gating + `score_fusion` cost model.
#[test]
fn resource_budget_split_k_and_score_fusion_gate_unprofitable_or_illegal_merges() {
    let target = sm120_target();
    let model = default_cost_model();

    // 5A: Score model turns negative for high-fanout large-M prologue recomputation.
    let decode_prologue = score_fusion(
        &FusionScoreInput {
            rule: FusionRule::PrologueInline,
            eliminated_scratch_bytes: 8_192,
            shared_input_bytes: 0,
            batch_m: 1,
            consumer_cta_fanout: 1,
            occupancy_penalty_us: 0.0,
        },
        &model,
    );
    assert!(decode_prologue.is_profitable());

    let large_m_prologue = score_fusion(
        &FusionScoreInput {
            rule: FusionRule::PrologueInline,
            eliminated_scratch_bytes: 1_048_576, // 1 MB
            shared_input_bytes: 0,
            batch_m: 128,
            consumer_cta_fanout: 32,
            occupancy_penalty_us: 0.0,
        },
        &model,
    );
    assert!(
        !large_m_prologue.is_profitable(),
        "large-M high-fanout prologue should be rejected by score_fusion: {large_m_prologue:?}"
    );

    // 5B: Horizontal merge rejected when combined registers exceed `max_regs_per_thread`.
    let t_in = TensorId(0);
    let mut heavy_a = DagStage::from_fusion_stage(
        FusionStage {
            node: make_contract_node(0, vec![], 0, 1),
            output_tile_extent: 64,
            split_k: 1,
            access: StageAccess::Root,
        },
        StagePattern::Contraction,
    );
    heavy_a.reads_tensors = vec![t_in];
    heavy_a.writes_tensors = vec![TensorId(1)];
    heavy_a.budget.regs_per_thread = 160;

    let mut heavy_b = DagStage::from_fusion_stage(
        FusionStage {
            node: make_contract_node(1, vec![], 1, 2),
            output_tile_extent: 64,
            split_k: 1,
            access: StageAccess::Root,
        },
        StagePattern::Contraction,
    );
    heavy_b.reads_tensors = vec![t_in];
    heavy_b.writes_tensors = vec![TensorId(2)];
    heavy_b.budget.regs_per_thread = 160; // 160 + 160 = 320 > 255!

    let dag_heavy = StageDag::from_stages(vec![heavy_a, heavy_b]).expect("valid heavy DAG");
    let plan_heavy =
        partition_and_fuse_dag(&dag_heavy, &target, &model).expect("budget-gated partition");
    assert_eq!(
        plan_heavy.launches.len(),
        2,
        "horizontal merge exceeding max_regs_per_thread must be rejected"
    );

    // 5C: `split_k > 1` forbids fusing downstream epilogue.
    let mut sk_prod = DagStage::from_fusion_stage(
        FusionStage {
            node: make_contract_node(0, vec![], 0, 1),
            output_tile_extent: 64,
            split_k: 4,
            access: StageAccess::Root,
        },
        StagePattern::Contraction,
    );
    sk_prod.writes_tensors = vec![TensorId(1)];

    let mut sk_cons = DagStage::from_fusion_stage(
        FusionStage {
            node: make_parallel_node(1, vec![], 1, 2),
            output_tile_extent: 64,
            split_k: 1,
            access: StageAccess::DisjointScatter {
                producers: vec![0],
                disjointness: ScatterDisjointness::ProvenDisjoint {
                    injective_axes: vec![0],
                },
            },
        },
        StagePattern::Pointwise,
    );
    sk_cons.reads_tensors = vec![TensorId(1)];
    sk_cons.writes_tensors = vec![TensorId(2)];

    let dag_sk = StageDag::from_stages(vec![sk_prod, sk_cons]).expect("valid split_k DAG");
    let plan_sk = partition_and_fuse_dag(&dag_sk, &target, &model).expect("split_k partition");
    assert_eq!(plan_sk.launches.len(), 2);
    assert_eq!(
        plan_sk.cuts[0].reason,
        FusionRejectReason::SplitKReductionBoundary {
            producer: 0,
            split_k: 4,
        }
    );
}

/// Test 6: SMEM linear-scan interval coloring (`StorageRewrite`) + `WarpShfl` + SMEM spill.
///
/// Proves two non-overlapping CTA scratch buffers (`S1` live in steps `[0, 1]`,
/// `S2` live in steps `[2, 3]`) reuse the EXACT same SMEM `[0..N)` bytes!
#[test]
fn smem_interval_coloring_reuses_same_bytes_for_non_overlapping_lifetimes() {
    let target = sm120_target();

    let t_s1 = TensorId(0); // 1024 B, live in steps [0, 1]
    let t_s2 = TensorId(1); // 1024 B, live in steps [2, 3] (strictly disjoint from S1!)
    let t_s3 = TensorId(2); // 512 B, live in steps [1, 2] (overlaps BOTH S1 and S2!)
    let t_shfl = TensorId(3); // 128 B, IntraTilePermutation -> WarpShfl (0 SMEM, 0 DRAM!)

    let idx_w = vec![PureExpr::Axis(AxisId(0))];
    let idx_r = vec![PureExpr::Axis(AxisId(1))]; // Different axis -> cross-warp CTA Shared!

    let stmts = vec![
        // Step 0: write S1, write shfl
        (
            StmtId(0),
            Stmt::Store {
                scope: ControlScopeId(0),
                tensor: t_s1,
                indices: idx_w.clone(),
                value: PureExpr::Val(ValId(0)),
            },
        ),
        (
            StmtId(10),
            Stmt::Store {
                scope: ControlScopeId(0),
                tensor: t_shfl,
                indices: idx_w.clone(),
                value: PureExpr::Val(ValId(10)),
            },
        ),
        // Step 1: read S1 (last use of S1!), read shfl, write S3
        (
            StmtId(1),
            Stmt::Load {
                scope: ControlScopeId(0),
                dst: ValId(1),
                tensor: t_s1,
                indices: idx_r.clone(),
                dtype: DType::F32,
                component: None,
            },
        ),
        (
            StmtId(11),
            Stmt::Load {
                scope: ControlScopeId(0),
                dst: ValId(11),
                tensor: t_shfl,
                indices: idx_w.clone(),
                dtype: DType::F32,
                component: None,
            },
        ),
        (
            StmtId(2),
            Stmt::Store {
                scope: ControlScopeId(0),
                tensor: t_s3,
                indices: idx_w.clone(),
                value: PureExpr::Val(ValId(1)),
            },
        ),
        // Step 2: read S3 (last use of S3!), write S2 (strictly after S1 died!)
        (
            StmtId(3),
            Stmt::Load {
                scope: ControlScopeId(0),
                dst: ValId(2),
                tensor: t_s3,
                indices: idx_r.clone(),
                dtype: DType::F32,
                component: None,
            },
        ),
        (
            StmtId(4),
            Stmt::Store {
                scope: ControlScopeId(0),
                tensor: t_s2,
                indices: idx_w,
                value: PureExpr::Val(ValId(2)),
            },
        ),
        // Step 3: read S2
        (
            StmtId(5),
            Stmt::Load {
                scope: ControlScopeId(0),
                dst: ValId(3),
                tensor: t_s2,
                indices: idx_r,
                dtype: DType::F32,
                component: None,
            },
        ),
    ];

    let program = LoopProgram {
        source_hash: 0x1234,
        params: Vec::new(),
        tensors: vec![
            make_tensor_decl(0, TensorRole::Scratch, vec![256], DType::F32), // 1024 B
            make_tensor_decl(1, TensorRole::Scratch, vec![256], DType::F32), // 1024 B
            make_tensor_decl(2, TensorRole::Scratch, vec![128], DType::F32), // 512 B
            make_tensor_decl(3, TensorRole::Scratch, vec![32], DType::F32),  // 128 B
        ],
        body: empty_block(0, 0, stmts),
        result: RegionValue::Tensor(t_s2),
        use_edges: Vec::new(),
        admit: AdmitContract::Standard,
        work_domains: Vec::new(),
    };

    // Single fused launch with 4 sequential steps [0, 1, 2, 3].
    let stages = vec![
        FusionStage {
            node: make_parallel_node(0, vec![StmtId(0), StmtId(10)], 0, 99),
            output_tile_extent: 64,
            split_k: 1,
            access: StageAccess::Root,
        },
        FusionStage {
            node: make_parallel_node(1, vec![StmtId(1), StmtId(11), StmtId(2)], 1, 99),
            output_tile_extent: 64,
            split_k: 1,
            access: StageAccess::IntraTilePermutation {
                producer: 0,
                permutation: AffineIntraTilePerm::XorShuffle {
                    mask: 1,
                    lane_group: 32,
                },
                slice: None,
            },
        },
        FusionStage {
            node: make_parallel_node(2, vec![StmtId(3), StmtId(4)], 2, 99),
            output_tile_extent: 64,
            split_k: 1,
            access: StageAccess::DisjointScatter {
                producers: vec![1],
                disjointness: ScatterDisjointness::ProvenDisjoint {
                    injective_axes: vec![0],
                },
            },
        },
        FusionStage {
            node: make_parallel_node(3, vec![StmtId(5)], 3, 99),
            output_tile_extent: 64,
            split_k: 1,
            access: StageAccess::DisjointScatter {
                producers: vec![2],
                disjointness: ScatterDisjointness::ProvenDisjoint {
                    injective_axes: vec![0],
                },
            },
        },
    ];

    let mut dag_stages: Vec<DagStage> = stages
        .iter()
        .cloned()
        .map(|mut st| {
            st.node.outputs.clear();
            DagStage::from_fusion_stage(st, StagePattern::TileLocalReduce)
        })
        .collect();
    // Add a trailing Pointwise stage consuming `t_shfl` from stage 3 so `t_shfl`
    // exercises lane-local Register residency alongside CTA-shared S1/S2/S3.
    let mut s4_stage = FusionStage {
        node: make_parallel_node(4, vec![StmtId(11)], 4, 99),
        output_tile_extent: 64,
        split_k: 1,
        access: StageAccess::DisjointScatter {
            producers: vec![3],
            disjointness: ScatterDisjointness::ProvenDisjoint {
                injective_axes: vec![0],
            },
        },
    };
    s4_stage.node.outputs.clear();
    let mut all_stages = stages;
    all_stages.push(s4_stage.clone());
    dag_stages.push(DagStage::from_fusion_stage(s4_stage, StagePattern::Pointwise));

    dag_stages[0].writes_tensors = vec![t_s1];
    dag_stages[1].reads_tensors = vec![t_s1];
    dag_stages[1].writes_tensors = vec![t_s3];
    dag_stages[2].reads_tensors = vec![t_s3];
    dag_stages[2].writes_tensors = vec![t_s2];
    dag_stages[3].reads_tensors = vec![t_s2];
    dag_stages[3].writes_tensors = vec![t_shfl];
    dag_stages[4].reads_tensors = vec![t_shfl];
    // Mark `t_s1`, `t_s2`, `t_s3` as CTA-scoped shared intermediates (cross-lane)
    // and `t_shfl` as lane-scoped register intermediate.
    let dag = StageDag::from_stages(dag_stages).expect("valid 5-stage DAG");
    let mut plan = partition_and_fuse_stages(&all_stages).expect("5-step fused launch");
    assert_eq!(plan.launches.len(), 1);
    plan.group_boundaries = compute_launch_live_boundaries(&dag, &plan.launches);

    let mut footprints = derive_program_val_footprints(&program, &dag);
    for (tid, bytes) in [(t_s1, 1024u64), (t_s2, 1024u64), (t_s3, 512u64)] {
        footprints.insert(
            ScratchValueKey::Tensor(tid),
            ValFootprint::from_static_bytes(bytes, ValueReplicationScope::Cta),
        );
    }
    footprints.insert(
        ScratchValueKey::Tensor(t_shfl),
        ValFootprint::from_static_bytes(4, ValueReplicationScope::Lane),
    );
    // Alternating TileLocalReduce -> Contraction -> TileLocalReduce -> Contraction -> Pointwise
    // places S1 [0..1], S3 [1..2], S2 [2..3] in CTA Shared (so S2 reuses S1's offset 0)
    // while keeping t_shfl [3..4] in lane-local Registers.
    let mut dag_shared = dag;
    dag_shared.stages[0].pattern = StagePattern::TileLocalReduce;
    dag_shared.stages[1].pattern = StagePattern::Contraction;
    dag_shared.stages[2].pattern = StagePattern::TileLocalReduce;
    dag_shared.stages[2].stage.access = StageAccess::TileContainedReduction {
        producer: 1,
        reduction_extent: 64,
        slice: None,
    };
    dag_shared.stages[3].pattern = StagePattern::Contraction;
    dag_shared.stages[4].pattern = StagePattern::Pointwise;

    let scratch_plan =
        plan_dag_scratch(&dag_shared, &plan, &footprints, &[0], &target).expect("dag scratch plan");
    verify_partition_and_scratch_plan(&dag_shared, &plan, &scratch_plan, &target)
        .expect("verified interval-colored scratch plan");

    // S1 [0, 1] and S2 [2, 3] are strictly non-overlapping -> BOTH placed at offset 0!
    // S3 [1, 2] overlaps both -> placed at offset 1024!
    let s1_alloc = scratch_plan
        .allocation_for_tensor(t_s1)
        .expect("t_s1 allocation");
    assert_eq!(s1_alloc.tier, ScratchTier::Shared);
    assert_eq!(
        s1_alloc.shared_slot,
        Some(SharedSlot {
            byte_offset: 0,
            byte_len: 1024,
            aligned_bytes: 1024,
        })
    );
    let s2_alloc = scratch_plan
        .allocation_for_tensor(t_s2)
        .expect("t_s2 allocation");
    assert_eq!(s2_alloc.tier, ScratchTier::Shared);
    assert_eq!(
        s2_alloc.shared_slot,
        Some(SharedSlot {
            byte_offset: 0,
            byte_len: 1024,
            aligned_bytes: 1024,
        }),
        "non-overlapping S2 must reuse S1's [0..1024) SMEM bytes!"
    );
    let s3_alloc = scratch_plan
        .allocation_for_tensor(t_s3)
        .expect("t_s3 allocation");
    assert_eq!(s3_alloc.tier, ScratchTier::Shared);
    assert_eq!(
        s3_alloc.shared_slot,
        Some(SharedSlot {
            byte_offset: 1024,
            byte_len: 512,
            aligned_bytes: 512,
        })
    );
    // Peak SMEM = 1024 + 512 = 1536 (NOT 1024 + 1024 + 512 = 2560)!
    assert_eq!(scratch_plan.launch_smem_bytes[0], 1536);
    assert_eq!(scratch_plan.launch_smem_bytes[0] % SHARED_SCRATCH_ALIGN, 0);

    // t_shfl is lane-scoped -> Registers (0 SMEM, 0 DRAM)!
    let shfl_alloc = scratch_plan
        .allocation_for_tensor(t_shfl)
        .expect("t_shfl allocation");
    assert_eq!(shfl_alloc.tier, ScratchTier::Registers);
    assert!(shfl_alloc.shared_slot.is_none());
    assert!(shfl_alloc.external_slot.is_none());
    assert_eq!(scratch_plan.total_global_workspace_bytes, 0);
}

/// Test 7: Happens-before global workspace offset reuse (`plan_dag_scratch`).
///
/// Proves:
/// - Independent concurrent DAG branches `A` (`0 -> 1`, scratch `buf_a`) and
///   `B` (`2 -> 3`, scratch `buf_b`) receive **distinct non-overlapping** global
///   workspace offsets (preventing concurrent GPU data races!).
/// - Sequential dependent branches `A -> B` (`0 -> 1 -> 2 -> 3`, where
///   `dag.can_reach(1, 2) == true`) cleanly **reuse** the same global offset `0`!
/// - Partial-join fork (`0 -> 1`, `0 -> 2`, `2 -> 3` without `1 -> 3`) keeps
///   `buf_a` and `buf_b` disjoint because last-use launch `1` does NOT
///   happen-before launch `3`.
/// - `LoopProgram::scratch_owner_scopes()` tracks lexical ownership for both scratch buffers.
#[test]
fn happens_before_global_scratch_separates_concurrent_branches_and_reuses_sequential() {
    let target = sm120_target();
    let model = default_cost_model();

    let t_buf_a = TensorId(0); // 1024 B scratch (cross-launch in branch A)
    let t_buf_b = TensorId(1); // 1024 B scratch (cross-launch in branch B)
    let t_out_a = TensorId(2);
    let t_out_b = TensorId(3);

    let idx = vec![PureExpr::Axis(AxisId(0))];
    let stmts = vec![
        // Stage 0 (Branch A prod): writes buf_a
        (
            StmtId(0),
            Stmt::Store {
                scope: ControlScopeId(0),
                tensor: t_buf_a,
                indices: idx.clone(),
                value: PureExpr::Val(ValId(0)),
            },
        ),
        // Stage 1 (Branch A cons): reads buf_a, writes out_a
        (
            StmtId(1),
            Stmt::Load {
                scope: ControlScopeId(0),
                dst: ValId(1),
                tensor: t_buf_a,
                indices: idx.clone(),
                dtype: DType::F32,
                component: None,
            },
        ),
        (
            StmtId(2),
            Stmt::Store {
                scope: ControlScopeId(0),
                tensor: t_out_a,
                indices: idx.clone(),
                value: PureExpr::Val(ValId(1)),
            },
        ),
        // Stage 2 (Branch B prod): writes buf_b
        (
            StmtId(3),
            Stmt::Store {
                scope: ControlScopeId(0),
                tensor: t_buf_b,
                indices: idx.clone(),
                value: PureExpr::Val(ValId(2)),
            },
        ),
        // Stage 3 (Branch B cons): reads buf_b, writes out_b
        (
            StmtId(4),
            Stmt::Load {
                scope: ControlScopeId(0),
                dst: ValId(3),
                tensor: t_buf_b,
                indices: idx.clone(),
                dtype: DType::F32,
                component: None,
            },
        ),
        (
            StmtId(5),
            Stmt::Store {
                scope: ControlScopeId(0),
                tensor: t_out_b,
                indices: idx,
                value: PureExpr::Val(ValId(3)),
            },
        ),
    ];

    let program = LoopProgram {
        source_hash: 0xBEEF,
        params: Vec::new(),
        tensors: vec![
            make_tensor_decl(0, TensorRole::Scratch, vec![256], DType::F32), // 1024 B
            make_tensor_decl(1, TensorRole::Scratch, vec![256], DType::F32), // 1024 B
            make_tensor_decl(2, TensorRole::Output, vec![256], DType::F32),
            make_tensor_decl(3, TensorRole::Output, vec![256], DType::F32),
        ],
        body: empty_block(0, 0, stmts),
        result: RegionValue::Tensor(t_out_b),
        use_edges: Vec::new(),
        admit: AdmitContract::Standard,
        work_domains: Vec::new(),
    };
    let expected_owners = program.scratch_owner_scopes();

    // Helper to build a 4-stage DAG where each stage is a GridBoundary (4 separate launches)
    // so buf_a spans launches [0, 1] and buf_b spans launches [2, 3].
    let build_stages = |chain_a_to_b: bool| {
        let mut s0 = DagStage::from_fusion_stage(
            FusionStage {
                node: make_parallel_node(0, vec![StmtId(0)], 0, t_buf_a.0),
                output_tile_extent: 64,
                split_k: 1,
                access: StageAccess::Root,
            },
            StagePattern::GridBoundary,
        );
        s0.writes_tensors = vec![t_buf_a];

        let mut s1 = DagStage::from_fusion_stage(
            FusionStage {
                node: make_parallel_node(1, vec![StmtId(1), StmtId(2)], 1, t_out_a.0),
                output_tile_extent: 64,
                split_k: 1,
                access: StageAccess::Root,
            },
            StagePattern::GridBoundary,
        );
        s1.reads_tensors = vec![t_buf_a];
        s1.writes_tensors = vec![t_out_a];

        let mut s2 = DagStage::from_fusion_stage(
            FusionStage {
                node: make_parallel_node(2, vec![StmtId(3)], 2, t_buf_b.0),
                output_tile_extent: 64,
                split_k: 1,
                access: StageAccess::Root,
            },
            StagePattern::GridBoundary,
        );
        if chain_a_to_b {
            s2.reads_tensors = vec![t_out_a]; // Creates RAW edge 1 -> 2 (A -> B)!
        }
        s2.writes_tensors = vec![t_buf_b];

        let mut s3 = DagStage::from_fusion_stage(
            FusionStage {
                node: make_parallel_node(3, vec![StmtId(4), StmtId(5)], 3, t_out_b.0),
                output_tile_extent: 64,
                split_k: 1,
                access: StageAccess::Root,
            },
            StagePattern::GridBoundary,
        );
        s3.reads_tensors = vec![t_buf_b];
        s3.writes_tensors = vec![t_out_b];

        StageDag::from_stages(vec![s0, s1, s2, s3]).expect("valid 4-stage DAG")
    };

    // --- 7A: Independent concurrent branches A and B -> DISTINCT offsets! ---
    let dag_concurrent = build_stages(false);
    assert!(dag_concurrent.can_reach(0, 1));
    assert!(dag_concurrent.can_reach(2, 3));
    assert!(!dag_concurrent.can_reach(1, 2));
    assert!(!dag_concurrent.can_reach(3, 0));

    let plan_concurrent =
        partition_and_fuse_dag(&dag_concurrent, &target, &model).expect("concurrent partition");
    assert_eq!(plan_concurrent.launches.len(), 4);

    let fp_concurrent = derive_program_val_footprints(&program, &dag_concurrent);
    let scratch_concurrent = plan_dag_scratch(
        &dag_concurrent,
        &plan_concurrent,
        &fp_concurrent,
        &vec![0; plan_concurrent.launches.len()],
        &target,
    )
    .expect("concurrent dag scratch plan");
    verify_partition_and_scratch_plan(&dag_concurrent, &plan_concurrent, &scratch_concurrent, &target)
        .expect("verified concurrent scratch plan");

    let (off_a, len_a) = match scratch_concurrent
        .allocation_for_tensor(t_buf_a)
        .and_then(|a| a.external_slot.as_ref())
    {
        Some(GlobalSlot {
            byte_offset: SymExpr::Const(off),
            byte_len: SymExpr::Const(len),
            ..
        }) => (*off as u64, *len as u64),
        other => panic!("expected static GlobalSlot for buf_a, got {other:?}"),
    };
    let (off_b, len_b) = match scratch_concurrent
        .allocation_for_tensor(t_buf_b)
        .and_then(|a| a.external_slot.as_ref())
    {
        Some(GlobalSlot {
            byte_offset: SymExpr::Const(off),
            byte_len: SymExpr::Const(len),
            ..
        }) => (*off as u64, *len as u64),
        other => panic!("expected static GlobalSlot for buf_b, got {other:?}"),
    };
    assert_eq!(len_a, 1024);
    assert_eq!(len_b, 1024);
    assert_eq!(off_a % GLOBAL_WORKSPACE_ALIGN, 0);
    assert_eq!(off_b % GLOBAL_WORKSPACE_ALIGN, 0);
    assert!(
        off_a + len_a <= off_b || off_b + len_b <= off_a,
        "concurrent branches MUST receive non-overlapping global offsets, got A=[{off_a}..{}) B=[{off_b}..{})",
        off_a + len_a,
        off_b + len_b
    );
    assert_eq!(scratch_concurrent.total_global_workspace_bytes, 2048);
    assert!(expected_owners.contains_key(&t_buf_a));
    assert!(expected_owners.contains_key(&t_buf_b));

    // --- 7B: Sequential dependent branches A -> B -> REUSE offset 0! ---
    let dag_sequential = build_stages(true);
    assert!(dag_sequential.can_reach(0, 2));
    assert!(dag_sequential.can_reach(1, 2));
    assert!(dag_sequential.can_reach(1, 3));

    let plan_sequential =
        partition_and_fuse_dag(&dag_sequential, &target, &model).expect("sequential partition");
    assert_eq!(plan_sequential.launches.len(), 4);

    let fp_sequential = derive_program_val_footprints(&program, &dag_sequential);
    let scratch_sequential = plan_dag_scratch(
        &dag_sequential,
        &plan_sequential,
        &fp_sequential,
        &vec![0; plan_sequential.launches.len()],
        &target,
    )
    .expect("sequential dag scratch plan");
    verify_partition_and_scratch_plan(&dag_sequential, &plan_sequential, &scratch_sequential, &target)
        .expect("verified sequential scratch plan");

    let seq_a = scratch_sequential
        .allocation_for_tensor(t_buf_a)
        .and_then(|a| a.external_slot.as_ref())
        .expect("buf_a GlobalSlot");
    let seq_b = scratch_sequential
        .allocation_for_tensor(t_buf_b)
        .and_then(|a| a.external_slot.as_ref())
        .expect("buf_b GlobalSlot");
    assert_eq!(seq_a.byte_offset, SymExpr::Const(0));
    assert_eq!(seq_a.byte_len, SymExpr::Const(1024));
    assert_eq!(
        seq_b.byte_offset,
        SymExpr::Const(0),
        "sequential dependent branch B (A -> B) must cleanly reuse offset 0!"
    );
    assert_eq!(seq_b.byte_len, SymExpr::Const(1024));
    // 1024 B (buf_a & buf_b reused at offset 0) + 256 B (t_out_a linking launch 1 -> 2).
    assert_eq!(scratch_sequential.total_global_workspace_bytes, 1280);

    // --- 7C: Partial-join fork (`0 -> 1`, `0 -> 2`, `2 -> 3`, NO `1 -> 3`) -> DISTINCT offsets! ---
    // buf_a is read by BOTH concurrent launches 1 and 2; launch 3 writes buf_b depending
    // only on launch 2. Because launch 1 may still be reading buf_a while launch 3 writes
    // buf_b, buf_b MUST NOT reuse buf_a's offset!
    let mut f0 = DagStage::from_fusion_stage(
        FusionStage {
            node: make_parallel_node(0, vec![StmtId(0)], 0, t_buf_a.0),
            output_tile_extent: 64,
            split_k: 1,
            access: StageAccess::Root,
        },
        StagePattern::GridBoundary,
    );
    f0.writes_tensors = vec![t_buf_a];

    let mut f1 = DagStage::from_fusion_stage(
        FusionStage {
            node: make_parallel_node(1, vec![StmtId(1)], 1, t_out_a.0),
            output_tile_extent: 64,
            split_k: 1,
            access: StageAccess::Root,
        },
        StagePattern::GridBoundary,
    );
    f1.reads_tensors = vec![t_buf_a];

    let mut f2 = DagStage::from_fusion_stage(
        FusionStage {
            node: make_parallel_node(2, vec![StmtId(1), StmtId(2)], 2, t_out_a.0),
            output_tile_extent: 64,
            split_k: 1,
            access: StageAccess::Root,
        },
        StagePattern::GridBoundary,
    );
    f2.reads_tensors = vec![t_buf_a];
    f2.writes_tensors = vec![t_out_a];

    let mut f3 = DagStage::from_fusion_stage(
        FusionStage {
            node: make_parallel_node(3, vec![StmtId(3), StmtId(4), StmtId(5)], 3, t_buf_b.0),
            output_tile_extent: 64,
            split_k: 1,
            access: StageAccess::Root,
        },
        StagePattern::GridBoundary,
    );
    f3.reads_tensors = vec![t_out_a]; // 2 -> 3 only (NOT 1 -> 3!)
    f3.writes_tensors = vec![t_buf_b, t_out_b];

    let dag_fork = StageDag::from_stages(vec![f0, f1, f2, f3]).expect("valid fork DAG");
    assert!(dag_fork.can_reach(2, 3));
    assert!(!dag_fork.can_reach(1, 3));

    let plan_fork = partition_and_fuse_dag(&dag_fork, &target, &model).expect("fork partition");
    assert_eq!(plan_fork.launches.len(), 4);

    // Force buf_b to GlobalWorkspace by making it cross-launch or large; here buf_b is in
    // launch 3 only, so let's add a 5th stage reading buf_b so buf_b is cross-launch too.
    let mut f4 = DagStage::from_fusion_stage(
        FusionStage {
            node: make_parallel_node(4, vec![StmtId(4), StmtId(5)], 4, t_out_b.0),
            output_tile_extent: 64,
            split_k: 1,
            access: StageAccess::Root,
        },
        StagePattern::GridBoundary,
    );
    f4.reads_tensors = vec![t_buf_b];
    f4.writes_tensors = vec![t_out_b];

    let mut f3_prod = DagStage::from_fusion_stage(
        FusionStage {
            node: make_parallel_node(3, vec![StmtId(3)], 3, t_buf_b.0),
            output_tile_extent: 64,
            split_k: 1,
            access: StageAccess::Root,
        },
        StagePattern::GridBoundary,
    );
    f3_prod.reads_tensors = vec![t_out_a]; // 2 -> 3 only (NOT 1 -> 3!)
    f3_prod.writes_tensors = vec![t_buf_b];

    let dag_fork5 = StageDag::from_stages(vec![
        dag_fork.stages[0].clone(),
        dag_fork.stages[1].clone(),
        dag_fork.stages[2].clone(),
        f3_prod,
        f4,
    ])
    .expect("valid 5-stage fork DAG");
    let plan_fork5 =
        partition_and_fuse_dag(&dag_fork5, &target, &model).expect("5-stage fork partition");
    assert_eq!(plan_fork5.launches.len(), 5);

    let fp_fork = derive_program_val_footprints(&program, &dag_fork5);
    let scratch_fork = plan_dag_scratch(
        &dag_fork5,
        &plan_fork5,
        &fp_fork,
        &vec![0; plan_fork5.launches.len()],
        &target,
    )
    .expect("fork dag scratch plan");
    verify_partition_and_scratch_plan(&dag_fork5, &plan_fork5, &scratch_fork, &target)
        .expect("verified fork scratch plan");
    let off_fork_a = scratch_fork
        .allocation_for_tensor(t_buf_a)
        .and_then(|a| a.external_slot.as_ref())
        .expect("expected GlobalSlot for buf_a in fork")
        .byte_offset
        .clone();
    let off_fork_b = scratch_fork
        .allocation_for_tensor(t_buf_b)
        .and_then(|a| a.external_slot.as_ref())
        .expect("expected GlobalSlot for buf_b in fork")
        .byte_offset
        .clone();
    assert_ne!(
        off_fork_a, off_fork_b,
        "partial-join fork must NOT reuse buf_a's offset while sibling launch 1 still reads buf_a!"
    );
    // 1024 B (buf_a) + 1024 B (buf_b, disjoint) + 256 B (t_out_a linking launch 2 -> 3).
    assert_eq!(scratch_fork.total_global_workspace_bytes, 2304);
}

/// Test 8: Per-result (`ValId`) fan-out residency on a 2-result producer stage.
///
/// Producer stage 0 produces TWO distinct outputs `(X = ValId(200) / t_x, Y = ValId(201) / t_y)`:
/// - Fused consumer stage 1 reads ONLY `X`.
/// - External unfused consumer stage 2 reads ONLY `Y`.
///
/// Proves:
/// - `X` is promoted to `OutputResidency::RegisterOnly` (`ValueResidency::Register`)
///   with `fused_consumers == [1]` and `external_consumers == []` — NOT unnecessarily
///   published to Global!
/// - `Y` stays `OutputResidency::GlobalOnly(t_y)` (`ValueResidency::Global(t_y)`)
///   with `fused_consumers == []` and `external_consumers == [2]` — published to Global,
///   NOT falsely dropped or forwarded in registers!
#[test]
fn two_result_producer_resolves_register_and_global_residency_independently_per_val() {
    let target = sm120_target();
    let model = default_cost_model();

    let t_x = TensorId(20);
    let t_y = TensorId(21);
    let t_out_fused = TensorId(22);
    let t_out_ext = TensorId(23);

    let val_x = ValId(200);
    let val_y = ValId(201);

    // Stage 0: 2-result producer writing (val_x -> Global(t_x), val_y -> Global(t_y))
    let mut prod_node = make_parallel_node(0, vec![StmtId(0), StmtId(1)], val_x.0, t_x.0);
    prod_node.outputs.push(ResultEdge {
        val: val_y,
        residency: ValueResidency::Global(t_y),
        consumers: Vec::new(),
    });
    let mut s0 = DagStage::from_fusion_stage(
        FusionStage {
            node: prod_node,
            output_tile_extent: 64,
            split_k: 1,
            access: StageAccess::Root,
        },
        StagePattern::Pointwise,
    );
    s0.writes_tensors = vec![t_x, t_y];
    s0.writes_vals = vec![val_x, val_y];
    s0.tensor_bytes.insert(t_x, 256);
    s0.tensor_bytes.insert(t_y, 256);

    // Stage 1: Fused consumer reading ONLY X (val_x / t_x)
    let mut s1 = DagStage::from_fusion_stage(
        FusionStage {
            node: make_parallel_node(1, vec![StmtId(2)], 202, t_out_fused.0),
            output_tile_extent: 64,
            split_k: 1,
            access: StageAccess::DisjointScatter {
                producers: vec![0],
                disjointness: ScatterDisjointness::ProvenDisjoint {
                    injective_axes: vec![0],
                },
            },
        },
        StagePattern::Pointwise,
    );
    s1.reads_tensors = vec![t_x];
    s1.reads_vals = vec![val_x];
    s1.writes_tensors = vec![t_out_fused];
    s1.tensor_bytes.insert(t_x, 256);

    // Stage 2: External unfused consumer (GridBoundary / CPU) reading ONLY Y (val_y / t_y)
    let mut ext_node = make_parallel_node(2, vec![StmtId(3)], 203, t_out_ext.0);
    ext_node.mapping = cpu_mapping();
    let mut s2 = DagStage::from_fusion_stage(
        FusionStage {
            node: ext_node,
            output_tile_extent: 64,
            split_k: 1,
            access: StageAccess::Root,
        },
        StagePattern::GridBoundary,
    );
    s2.reads_tensors = vec![t_y];
    s2.reads_vals = vec![val_y];
    s2.writes_tensors = vec![t_out_ext];
    s2.tensor_bytes.insert(t_y, 256);

    let dag = StageDag::from_stages(vec![s0, s1, s2]).expect("valid 2-result producer DAG");
    let plan = partition_and_fuse_dag(&dag, &target, &model).expect("2-result fusion");

    assert_eq!(plan.launches.len(), 2, "stage 1 fuses with stage 0; stage 2 stays external");
    assert_eq!(plan.launches[0].stage_indices, vec![0, 1]);
    assert_eq!(plan.launches[1].stage_indices, vec![2]);

    // Result X (val_x): ONLY fused consumer 1 -> RegisterOnly (NOT published to Global!)
    let res_x = plan.launches[0]
        .output_residency(0, val_x)
        .expect("residency recorded for val_x");
    assert_eq!(res_x.residency, OutputResidency::RegisterOnly);
    assert_eq!(res_x.fused_consumers, vec![1]);
    assert!(res_x.external_consumers.is_empty());

    // Result Y (val_y): ONLY external consumer 2 -> GlobalOnly(t_y) (published, NOT dropped!)
    let res_y = plan.launches[0]
        .output_residency(0, val_y)
        .expect("residency recorded for val_y");
    assert_eq!(res_y.residency, OutputResidency::GlobalOnly(t_y));
    assert!(res_y.fused_consumers.is_empty());
    assert_eq!(res_y.external_consumers, vec![2]);

    // Check ScheduledNode::outputs directly on stage 0 (local node 0 in launch 0):
    let p_outputs = &plan.launches[0].graph.nodes[0].outputs;
    assert_eq!(p_outputs.len(), 2);
    assert!(
        p_outputs.iter().any(|e| {
            e.val == val_x && e.residency == ValueResidency::Register && e.consumers == vec![1]
        }),
        "expected val_x forwarded in Register to local consumer 1, got {p_outputs:?}"
    );
    assert!(
        !p_outputs
            .iter()
            .any(|e| e.val == val_x && matches!(e.residency, ValueResidency::Global(_))),
        "val_x must NOT be unnecessarily published to Global, got {p_outputs:?}"
    );
    assert!(
        p_outputs.iter().any(|e| {
            e.val == val_y && e.residency == ValueResidency::Global(t_y) && e.consumers.is_empty()
        }),
        "expected val_y published to Global(t_y) for external consumer 2, got {p_outputs:?}"
    );
}
