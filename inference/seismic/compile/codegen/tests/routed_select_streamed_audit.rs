
use seismic_codegen::lower::{lower_scheduled_kernel, LoweringContext};
use seismic_lang::registry::dense;
use seismic_lang::types::DType;
use seismic_loop_ir::PrecisionContract;
use seismic_operand::{
    BackendTarget, DeviceCapabilities, DeviceSpec, DialectVersionFloor, EmpiricalRateInterval,
    EmpiricalServiceRate, HardExecutionLimits, HardwareServiceKind, HostNode, MatrixAtomScope,
    MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency, MatrixScaleSupport, MemoryBackingKind,
    MemoryLevelSpec, OnChipHierarchySpec, PhysicalIdentity, RateUnits, StorageCapabilities,
    SubgroupContract, SubgroupOps, TargetCapabilities, TimingBoundary,
};
use seismic_schedule::{ScheduledNodeKind, StepNode};

fn apple_metal_target() -> (DeviceSpec, TargetCapabilities) {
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
            supports_in_dispatch_host_poll: true,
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
                    sustained_bw: exact(273.0, RateUnits::BytesPerNs),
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
    .expect("valid Apple Metal DeviceSpec");
    let caps = TargetCapabilities::from_backend(
        BackendTarget::Metal {
            gpu_family: 9,
            has_simdgroup_matrix: true,
            has_nax_int8: false,
            has_bf16: true,
        },
        1,
    );
    (target, caps)
}

#[test]
fn cross_launch_ssa_external_slot_spills_and_executes_bit_exact() {
    use std::collections::HashMap;

    use seismic_codegen::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    use seismic_codegen::ptx::{PtxArch, PtxEmitter};
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_loop_ir::{
        Block, ControlScopeId, LoopProgram, PhysicalView, PureBinaryOp, PureExpr, RegionValue,
        Stmt, StmtId, StorageAccess, StorageId, SymExpr, TensorDecl, TensorId, TensorRole, ValId,
        WorkDomainId, WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
    };
    use seismic_schedule::{
        DispatchGrid, ExecutionMapping, GlobalSlot, PlanBuilder, PlanOptimality, ResourceBudget,
        ScheduledGraph, ScheduledNode, ScratchValueKey, ValueReplicationScope,
    };

    let t_in = TensorId(0);
    let t_out = TensorId(1);
    let v_loaded = ValId(0);
    let v_derived = ValId(1);
    let v_flag = ValId(2);

    // Producer launch: Load v_loaded = t_in[0]; Let v_derived = v_loaded + 17; Let v_flag = v_derived > 40
    let producer_block = Block {
        scope: ControlScopeId(0),
        domain: WorkDomainId(0),
        params: vec![],
        stmts: vec![
            (
                StmtId(0),
                Stmt::Load {
                    dst: v_loaded,
                    tensor: t_in,
                    indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                    dtype: DType::U32,
                    component: None,
                    scope: ControlScopeId(0),
                },
            ),
            (
                StmtId(1),
                Stmt::Let {
                    dst: v_derived,
                    dtype: DType::U32,
                    expr: PureExpr::Binary {
                        op: PureBinaryOp::Add,
                        lhs: Box::new(PureExpr::Val(v_loaded)),
                        rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(17))),
                        dtype: DType::U32,
                    },
                },
            ),
            (
                StmtId(2),
                Stmt::Let {
                    dst: v_flag,
                    dtype: DType::Bool,
                    expr: PureExpr::Binary {
                        op: PureBinaryOp::Gt,
                        lhs: Box::new(PureExpr::Val(v_derived)),
                        rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(40))),
                        dtype: DType::Bool,
                    },
                },
            ),
        ],
        yields: vec![],
        local_scratches: Vec::new(),
    };

    // Consumer launch: t_out[0] = v_loaded + v_derived; if v_flag { t_out[1] = 1 } else { t_out[1] = 0 }
    let consumer_block = Block {
        scope: ControlScopeId(1),
        domain: WorkDomainId(1),
        params: vec![],
        stmts: vec![
            (
                StmtId(3),
                Stmt::Store {
                    tensor: t_out,
                    indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                    value: PureExpr::Binary {
                        op: PureBinaryOp::Add,
                        lhs: Box::new(PureExpr::Val(v_loaded)),
                        rhs: Box::new(PureExpr::Val(v_derived)),
                        dtype: DType::U32,
                    },
                    scope: ControlScopeId(1),
                },
            ),
            (
                StmtId(4),
                Stmt::If {
                    cond: PureExpr::Val(v_flag),
                    then_block: Block {
                        scope: ControlScopeId(2),
                        domain: WorkDomainId(1),
                        params: vec![],
                        stmts: vec![(
                            StmtId(5),
                            Stmt::Store {
                                tensor: t_out,
                                indices: vec![PureExpr::Const(ReferenceScalar::U32(1))],
                                value: PureExpr::Const(ReferenceScalar::U32(1)),
                                scope: ControlScopeId(2),
                            },
                        )],
                        yields: vec![],
                        local_scratches: Vec::new(),
                    },
                    else_block: Block {
                        scope: ControlScopeId(3),
                        domain: WorkDomainId(1),
                        params: vec![],
                        stmts: vec![(
                            StmtId(6),
                            Stmt::Store {
                                tensor: t_out,
                                indices: vec![PureExpr::Const(ReferenceScalar::U32(1))],
                                value: PureExpr::Const(ReferenceScalar::U32(0)),
                                scope: ControlScopeId(3),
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

    let prog = LoopProgram {
        source_hash: 0x55a0_55a1,
        precision: PrecisionContract::default_fidelity_margin(),
        params: vec![],
        tensors: vec![
            TensorDecl {
                id: t_in,
                role: TensorRole::Input,
                view: PhysicalView {
                    storage: StorageId(0),
                    repr: dense(DType::U32),
                    decoded_dtype: DType::U32,
                    extents: vec![SymExpr::Const(1)],
                    strides: vec![SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 0,
                    access: StorageAccess::DeviceReadWrite,
                    slab: None,
                },
            },
            TensorDecl {
                id: t_out,
                role: TensorRole::Output,
                view: PhysicalView {
                    storage: StorageId(1),
                    repr: dense(DType::U32),
                    decoded_dtype: DType::U32,
                    extents: vec![SymExpr::Const(2)],
                    strides: vec![SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 0,
                    access: StorageAccess::DeviceReadWrite,
                    slab: None,
                },
            },
        ],
        body: producer_block.clone(),
        result: RegionValue::Tensor(t_out),
        use_edges: vec![],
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
                has_observable_side_effect: true,
                status: WorkDomainStatus::Unassigned,
            },
        ],
    };

    let (target, _) = apple_metal_target();
    let budget = ResourceBudget {
        regs_per_thread: 16,
        smem_bytes: 0,
        min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
    };
    let mut builder = PlanBuilder::new(&prog, target);
    for block in [producer_block, consumer_block] {
        let dom = block.domain;
        builder
            .push_kernel(
                ScheduledGraph {
                    nodes: vec![ScheduledNode {
                        work_domains: vec![dom],
                        kind: ScheduledNodeKind::ControlOrScalar { block },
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
                budget.clone(),
            )
            .unwrap();
    }
    let artifact = builder
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .unwrap();
    let kernels: Vec<_> = artifact
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(kernels.len(), 2);
    let producer_kernel = &kernels[0];
    let consumer_kernel = &kernels[1];

    use seismic_schedule::{
        DagScratchPlan, ScratchTier, ValFootprint, ValScratchAllocation,
    };
    let allocations: HashMap<ScratchValueKey, ValScratchAllocation> = [
        (
            ScratchValueKey::Ssa(v_loaded),
            ValScratchAllocation {
                key: ScratchValueKey::Ssa(v_loaded),
                tier: ScratchTier::Global,
                producer_stage: 0,
                producer_launch: 0,
                footprint: ValFootprint::Static {
                    elem_bytes: 4,
                    elem_count: 1,
                    scope: ValueReplicationScope::Invocation,
                },
                local_forwarding: None,
                shared_slot: None,
                external_slot: Some(GlobalSlot::static_slot(0, 4, 4)),
                byte_offset: 0,
                byte_len: 4,
                aligned_bytes: 4,
            },
        ),
        (
            ScratchValueKey::Ssa(v_derived),
            ValScratchAllocation {
                key: ScratchValueKey::Ssa(v_derived),
                tier: ScratchTier::Global,
                producer_stage: 0,
                producer_launch: 0,
                footprint: ValFootprint::Static {
                    elem_bytes: 4,
                    elem_count: 1,
                    scope: ValueReplicationScope::Invocation,
                },
                local_forwarding: None,
                shared_slot: None,
                external_slot: Some(GlobalSlot::static_slot(4, 4, 4)),
                byte_offset: 4,
                byte_len: 4,
                aligned_bytes: 4,
            },
        ),
        (
            ScratchValueKey::Ssa(v_flag),
            ValScratchAllocation {
                key: ScratchValueKey::Ssa(v_flag),
                tier: ScratchTier::Global,
                producer_stage: 0,
                producer_launch: 0,
                footprint: ValFootprint::Static {
                    elem_bytes: 1,
                    elem_count: 1,
                    scope: ValueReplicationScope::Invocation,
                },
                local_forwarding: None,
                shared_slot: None,
                external_slot: Some(GlobalSlot::static_slot(8, 1, 1)),
                byte_offset: 8,
                byte_len: 1,
                aligned_bytes: 1,
            },
        ),
    ]
    .into_iter()
    .collect();
    let dag_plan = DagScratchPlan {
        allocations,
        val_tensors: HashMap::new(),
        group_boundaries: Vec::new(),
        launch_staging_smem_bytes: vec![0, 0],
        launch_smem_bytes: vec![0, 0],
        total_global_workspace_bytes: 16,
        total_workspace_bytes: SymExpr::Const(16),
        launch_local_layouts: Vec::new(),
        launch_fences: Vec::new(),
    };

    let make_ctx = |launch_idx: usize| {
        let mut ctx = LoweringContext::default().with_dag_scratch_plan(
            launch_idx,
            Some(2),
            dag_plan.clone(),
        );
        ctx.abi.tensor_ordinals.insert(t_in, 0);
        ctx.abi.tensor_ordinals.insert(t_out, 1);
        ctx.abi.tensor_dtypes.insert(t_in, DType::U32);
        ctx.abi.tensor_dtypes.insert(t_out, DType::U32);
        ctx.abi.tensor_strides.insert(t_in, vec![SymExpr::Const(1)]);
        ctx.abi.tensor_strides.insert(t_out, vec![SymExpr::Const(1)]);
        ctx.index = seismic_codegen::lower::ProgramIndex::builder()
            .val_dtype(v_loaded, DType::U32)
            .val_dtype(v_derived, DType::U32)
            .val_dtype(v_flag, DType::Bool)
            .build();
        ctx
    };

    let producer_ctx = make_ctx(0);
    let consumer_ctx = make_ctx(1);

    // 1. Verify PTX emits st.global in producer and ld.global in consumer (with matching u8 width for Bool).
    let ptx_prod = PtxEmitter::new(PtxArch::Sm120, "spill_prod", producer_ctx.direct_launch_abi());
    lower_scheduled_kernel(&ptx_prod, producer_kernel, &producer_ctx).unwrap();
    let prod_src = ptx_prod.finish();
    assert!(
        prod_src.contains("st.global.u32"),
        "producer launch must spill U32 SSA vals via st.global.u32:\n{prod_src}"
    );
    assert!(
        prod_src.contains("st.global.u8"),
        "producer launch must spill Bool SSA val via st.global.u8:\n{prod_src}"
    );

    let ptx_cons = PtxEmitter::new(PtxArch::Sm120, "spill_cons", consumer_ctx.direct_launch_abi());
    lower_scheduled_kernel(&ptx_cons, consumer_kernel, &consumer_ctx).unwrap();
    let cons_src = ptx_cons.finish();
    assert!(
        cons_src.contains("ld.global.u32"),
        "consumer launch must reload U32 SSA vals via ld.global.u32:\n{cons_src}"
    );
    assert!(
        cons_src.contains("ld.global.u8"),
        "consumer launch must reload Bool SSA val via ld.global.u8:\n{cons_src}"
    );

    // 2. Verify bit-exact execution across producer -> workspace -> consumer on CPU interpreter.
    for (input_val, expected_sum, expected_flag) in [(25u32, 67u32, 1u32), (10u32, 37u32, 0u32)] {
        let cpu_prod = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "spill_prod");
        lower_scheduled_kernel(&cpu_prod, producer_kernel, &producer_ctx).unwrap();
        let cpu_cons = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "spill_cons");
        lower_scheduled_kernel(&cpu_cons, consumer_kernel, &consumer_ctx).unwrap();

        let mut mem = CpuExecMemory::new();
        mem.set_bytes(0, input_val.to_le_bytes().to_vec());
        mem.set_bytes(1, vec![0u8; 8]);
        mem.set_bytes(2, vec![0u8; 16]); // workspace starts zeroed

        let params = CpuExecParams::default();
        cpu_prod.execute(&mut mem, &params).unwrap();
        cpu_cons.execute(&mut mem, &params).unwrap();

        let out = mem.bytes(1).unwrap();
        let got_sum = u32::from_le_bytes(out[0..4].try_into().unwrap());
        let got_flag = u32::from_le_bytes(out[4..8].try_into().unwrap());
        assert_eq!(got_sum, expected_sum, "input={input_val}: cross-launch sum mismatch");
        assert_eq!(got_flag, expected_flag, "input={input_val}: cross-launch bool flag mismatch");
    }
}
