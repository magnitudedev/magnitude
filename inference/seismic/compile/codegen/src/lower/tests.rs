#[allow(unused_imports)]
use std::collections::{HashMap, HashSet};

use super::*;
use crate::ptx::{PtxArch, PtxEmitter};
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::registry::representation;
use seismic_loop_ir::{ControlScopeId, PureBinaryOp, PureMathOp, RegionValue};
#[allow(unused_imports)]
use seismic_operand::{
    CodeSemantics, DecodePlacement, ExecutableOperandRecipe, MatrixAtomSpec, MatrixElem, NarrowCode,
    OperandFormat, OperandView, PackedFloat, PhysicalAddressPlan, ScaleLayout,
};
#[allow(unused_imports)]
use seismic_schedule::{
    DagScratchPlan, GlobalSlot, MultiRowWarpMapping, ResourceBudget, ResultEdge, ScratchTier,
    ScratchValueKey, SharedSlot, ValueReplicationScope,
};

#[test]
fn grid_stride_barriers_guard_only_reused_shared_storage() {
    use seismic_schedule::{CtaGridStrideDomain, ScheduledCoordinateMap};
    let map = ScheduledCoordinateMap {
        root_mode: RootExecutionMode::ParallelGrid,
        subgroup_size: 32,
        bindings: vec![],
        grid_stride_domains: vec![
            CtaGridStrideDomain {
                dim: GpuAxisDim::X, logical_extent: SymExpr::Const(17), physical_cap: 8,
            },
            CtaGridStrideDomain {
                dim: GpuAxisDim::Y, logical_extent: SymExpr::Const(13), physical_cap: 5,
            },
        ],
    };
    let groups = map.grid_stride_groups().unwrap();
    let ctx = LoweringContext::default();
    let ptx = PtxEmitter::new(PtxArch::Sm86, "strided_reuse", ctx.direct_launch_abi());
    let env = LowerEnv::with_block_dim_x(&ctx, Some(128));
    let slot = env
        .alloc_dedicated_cta_smem_slot(&ptx, "strided_reuse_test", "tile", 4, 512)
        .expect("planned tile");
    emit_cta_grid_strided_loops(&ptx, &groups, Some(ptx.const_pred(true)), &env, &|b| {
        let offset = b.add_u32(slot, b.mul_u32(b.tid_x(), b.const_u32(4)));
        b.st_shared_u32(offset, b.ctaid_y());
        Ok(())
    }).unwrap();
    let text = ptx.finish();
    // Both zero-trip tests guard one reuse site before the next body. No
    // unconditional barrier follows either the inner or the outer loop.
    assert_eq!(text.matches("setp.eq.u64").count(), 2, "{text}");
    assert_eq!(text.matches("bar.sync").count(), 1, "{text}");
    assert!(text.find("bar.sync").unwrap() < text.find("st.shared").unwrap(), "{text}");
}

#[test]
fn batched_nvfp4g16_rows32_load_uses_64bit_matrix_stride_not_flatten_outer() {
    let fmt = OperandFormat::from_registry_name("nvfp4g16@rows32").unwrap();
    let plan = PhysicalAddressPlan::from_format(&fmt).unwrap();
    let expected_matrix_stride = plan.geometry().eval_matrix_stride_bytes(1, 32).unwrap();
    assert_eq!(
        expected_matrix_stride,
        32 * plan.geometry().eval_row_stride_bytes(32).unwrap()
    );

    let mut ctx = LoweringContext::default();
    let tid = TensorId(0);
    ctx.abi.tensor_ordinals.insert(tid, 0);
    ctx.abi.tensor_formats.insert(tid, fmt.clone());
    ctx.abi.tensor_extents.insert(
        tid,
        vec![SymExpr::Const(2), SymExpr::Const(1), SymExpr::Const(32)],
    );

    let b = PtxEmitter::new(PtxArch::Sm120, "batched_nvfp4_load", ctx.direct_launch_abi());
    let env = LowerEnv::new(&ctx);
    // Load [batch=1, row=0, col=0] from [B=2, N=1, K=32] nvfp4g16@rows32.
    let indices = vec![
        PureExpr::Const(ReferenceScalar::U32(1)),
        PureExpr::Const(ReferenceScalar::U32(0)),
        PureExpr::Const(ReferenceScalar::U32(0)),
    ];
    load_quantized_elem_f32(&b, tid, &indices, &fmt, &env).unwrap();
    let ptx = b.finish();
    // Verify the PTX references the full padded matrix stride (batch 1 offset, formatted
    // as 0x{:08X} by PtxEmitter), not the old `flatten_outer` row 1.
    let stride_hex = format!("0x{expected_matrix_stride:08X}");
    assert!(
        ptx.contains(&stride_hex),
        "expected PTX to use full padded matrix_stride_bytes={expected_matrix_stride} ({stride_hex}), got:\n{ptx}"
    );
}

#[test]
fn affirmative_dispatch_fails_closed_on_unsupported_and_dense_mismatches() {
    let b = PtxEmitter::new(
        PtxArch::Sm120,
        "fail_closed_check",
        crate::DirectLaunchAbi::new(16, 16),
    );
    let mut ctx = LoweringContext::default();
    let bad_tid = TensorId(0);
    ctx.abi.tensor_unsupported_reprs
        .insert(bad_tid, "unsupported test repr".to_string());
    let quant_tid = TensorId(1);
    ctx.abi.tensor_formats.insert(
        quant_tid,
        OperandFormat::from_registry_name("nvfp4g16@rows32").unwrap(),
    );
    let env = LowerEnv::new(&ctx);

    // Stmt::Load on unsupported non-dense repr must fail closed.
    let load_stmt = Stmt::Load {
        scope: ControlScopeId(0),
        dst: ValId(0),
        tensor: bad_tid,
        indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
        dtype: DType::F32,
        component: None,
    };
    assert!(lower_stmt(&b, &load_stmt, &env).is_err());

    // Stmt::Store on quantized tensor must fail closed.
    let store_stmt = Stmt::Store {
        scope: ControlScopeId(0),
        tensor: quant_tid,
        indices: vec![
            PureExpr::Const(ReferenceScalar::U32(0)),
            PureExpr::Const(ReferenceScalar::U32(0)),
        ],
        value: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
    };
    assert!(lower_stmt(&b, &store_stmt, &env).is_err());

    // lower_repack_identity on dense f32 must fail closed.
    let f32_repr = representation("f32").unwrap();
    let mut rctx = LoweringContext::default();
    rctx.abi.tensor_extents
        .insert(TensorId(0), vec![SymExpr::Const(4), SymExpr::Const(32)]);
    let renv = LowerEnv::new(&rctx);
    assert!(lower_repack_identity(
        &b,
        f32_repr,
        TensorId(0),
        TensorId(1),
        &[],
        None,
        &[],
        Some(&PureExpr::Const(ReferenceScalar::U32(0))),
        &PureExpr::Const(ReferenceScalar::U32(0)),
        &renv,
    )
    .is_err());
}

#[test]
fn tile_stage_copy_mode_requires_proven_16b_base_alignment() {
    let b = PtxEmitter::new(PtxArch::Sm120, "tile_stage_align_check", crate::DirectLaunchAbi::new(16, 16));
    let t_aligned = TensorId(0);
    let t_unaligned = TensorId(1);
    let t_sym_unaligned = TensorId(2);
    let t_sym_aligned = TensorId(3);
    let t_unproven_origin = TensorId(4);

    let mut ctx = LoweringContext::default();
    ctx.abi.tensor_origin_aligned_16b.insert(t_aligned);
    ctx.abi.tensor_origin_aligned_16b.insert(t_unaligned);
    ctx.abi.tensor_origin_aligned_16b.insert(t_sym_unaligned);
    ctx.abi.tensor_origin_aligned_16b.insert(t_sym_aligned);
    // `t_unproven_origin` intentionally omits `tensor_origin_aligned_16b` even
    // though its compiler-relative byte offset is 0 (e.g. externally rebased +4B view).
    ctx.abi.tensor_byte_offsets.insert(t_aligned, SymExpr::Const(0));
    ctx.abi.tensor_byte_offsets
        .insert(t_unaligned, SymExpr::Const(4));
    ctx.abi.tensor_byte_offsets
        .insert(t_sym_unaligned, SymExpr::Param(ValId(0)));
    ctx.abi.tensor_byte_offsets.insert(
        t_sym_aligned,
        SymExpr::Mul(
            Box::new(SymExpr::Param(ValId(0))),
            Box::new(SymExpr::Const(16)),
        ),
    );
    ctx.abi.tensor_byte_offsets
        .insert(t_unproven_origin, SymExpr::Const(0));

    let env: LowerEnv<'_, PtxEmitter> = LowerEnv::new(&ctx);

    assert!(tensor_base_aligned_16b(&env, t_aligned));
    assert!(!tensor_base_aligned_16b(&env, t_unaligned));
    assert!(!tensor_base_aligned_16b(&env, t_sym_unaligned));
    assert!(tensor_base_aligned_16b(&env, t_sym_aligned));
    assert!(
        !tensor_base_aligned_16b(&env, t_unproven_origin),
        "unproven binding origin must default to unaligned even with zero compiler-relative offset"
    );

    let base = b.load_buf_base(0);
    let cta_row = b.const_u32(0);

    // Aligned base (+0 bytes) with 16-byte-divisible tile/stride selects Vector16.
    let aligned_stage = PrefillOperandStage::new(
        &b,
        "aligned_a",
        base,
        tensor_base_aligned_16b(&env, t_aligned),
        cta_row,
        32,
        16,
        16,
        16,
        32,
        1,
        false,
        2,
        false,
        256,
        1,
        2,
        None,
        None,
    )
    .expect("aligned stage");
    match aligned_stage.kind {
        PrefillOperandKind::Interleaved { copy_mode, .. } => {
            assert_eq!(copy_mode, TileStageCopyMode::Vector16);
        }
        _ => panic!("expected Interleaved stage"),
    }

    // Unaligned base (+4 bytes) must use guarded halfword loads even though
    // sub_row_bytes (32) and row_stride_bytes (64) are divisible by 16.
    let unaligned_stage = PrefillOperandStage::new(
        &b,
        "unaligned_a",
        base,
        tensor_base_aligned_16b(&env, t_unaligned),
        cta_row,
        32,
        16,
        16,
        16,
        32,
        1,
        false,
        2,
        false,
        256,
        1,
        2,
        None,
        None,
    )
    .expect("unaligned stage");
    match unaligned_stage.kind {
        PrefillOperandKind::Interleaved { copy_mode, .. } => {
            assert_eq!(copy_mode, TileStageCopyMode::HalfwordQuad);
        }
        _ => panic!("expected Interleaved stage"),
    }

    // Even with use_cp_async=true, unaligned base (+4 bytes) must use guarded halfword loads.
    let unaligned_cp_async_stage = PrefillOperandStage::new(
        &b,
        "unaligned_cp",
        base,
        tensor_base_aligned_16b(&env, t_unaligned),
        cta_row,
        32,
        16,
        16,
        16,
        32,
        1,
        false,
        2,
        true,
        256,
        1,
        2,
        None,
        None,
    )
    .expect("unaligned cp.async stage");
    match unaligned_cp_async_stage.kind {
        PrefillOperandKind::Interleaved { copy_mode, .. } => {
            assert_eq!(copy_mode, TileStageCopyMode::HalfwordQuad);
        }
        _ => panic!("expected Interleaved stage"),
    }
}

#[test]
fn launch_scratch_layout_fails_closed_on_conflicting_tensor_vals_and_missing_cta_priv() {
    use seismic_schedule::{GroupLiveBoundary, ValFootprint, ValScratchAllocation};

    let tid = TensorId(7);
    let mut allocations = HashMap::new();
    allocations.insert(
        ScratchValueKey::Ssa(ValId(1)),
        ValScratchAllocation {
            key: ScratchValueKey::Ssa(ValId(1)),
            producer_stage: 0,
            producer_launch: 0,
            tier: ScratchTier::Global,
            byte_offset: 0,
            byte_len: 16,
            aligned_bytes: 256,
            local_forwarding: None,
            shared_slot: None,
            external_slot: Some(GlobalSlot::static_slot(0, 16, 256)),
            footprint: ValFootprint::Static {
                elem_bytes: 4,
                elem_count: 4,
                scope: ValueReplicationScope::Cta,
            },
        },
    );
    allocations.insert(
        ScratchValueKey::Ssa(ValId(2)),
        ValScratchAllocation {
            key: ScratchValueKey::Ssa(ValId(2)),
            producer_stage: 1,
            producer_launch: 0,
            tier: ScratchTier::Global,
            byte_offset: 256,
            byte_len: 16,
            aligned_bytes: 256,
            local_forwarding: None,
            shared_slot: None,
            external_slot: Some(GlobalSlot::static_slot(256, 16, 256)),
            footprint: ValFootprint::Static {
                elem_bytes: 4,
                elem_count: 4,
                scope: ValueReplicationScope::Cta,
            },
        },
    );
    let mut val_tensors = HashMap::new();
    val_tensors.insert(ValId(1), tid);
    val_tensors.insert(ValId(2), tid);

    let plan = DagScratchPlan {
        allocations,
        val_tensors,
        group_boundaries: vec![GroupLiveBoundary {
            launch_idx: 0,
            stage_indices: vec![0, 1],
            live_ins: vec![],
            live_outs: vec![
                ScratchValueKey::Ssa(ValId(1)),
                ScratchValueKey::Ssa(ValId(2)),
            ],
            internal_vals: vec![],
        }],
        launch_staging_smem_bytes: vec![0],
        launch_smem_bytes: vec![0],
        launch_local_layouts: Vec::new(),
        launch_fences: Vec::new(),
        total_global_workspace_bytes: 512,
        total_workspace_bytes: SymExpr::Const(512),
    };

    // Two distinct active ValIds mapping to the same TensorId with different
    // GlobalSlots in launch 0 MUST fail closed.
    let conflict = LaunchScratchBinding::from_dag_plan(0, Some(0), &plan, None, None).validate();
    assert!(
        conflict.is_err(),
        "conflicting placements for the same TensorId in one launch must fail closed"
    );

    // Missing cta_privatization for a Cta-scoped GlobalSlot MUST fail closed in dag_global_slot_base.
    let mut single_plan = plan;
    single_plan.allocations.remove(&ScratchValueKey::Ssa(ValId(2)));
    single_plan.val_tensors.remove(&ValId(2));
    LaunchScratchBinding::from_dag_plan(0, Some(0), &single_plan, None, None)
        .validate()
        .expect("single val layout validates");
    let b = PtxEmitter::new(PtxArch::Sm120, "cta_priv_fail_closed", crate::DirectLaunchAbi::new(16, 16));
    let ctx = LoweringContext::default().with_dag_scratch_plan(0, Some(0), single_plan);
    let env = LowerEnv::new(&ctx);
    let err = env.dag_global_slot_base(
        &b,
        &GlobalSlot::static_slot(0, 16, 256),
        ValueReplicationScope::Cta,
    );
    assert!(
        err.is_err(),
        "dag_global_slot_base must fail closed when cta_privatization is missing for Cta scope"
    );
}

#[test]
fn cast_f32_to_u64_is_exact_above_u32_max() {
    use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};

    let cases: &[(f32, u64)] = &[
        (0.0, 0),
        (-0.0, 0),
        (-3.0, 0),
        (0.999, 0),
        (1.0, 1),
        (1.5, 1),
        (4_294_967_296.0, 4_294_967_296),
        (1.8446743e19, 1.8446743e19_f32 as u64),
        (f32::INFINITY, u64::MAX),
        (f32::NEG_INFINITY, 0),
        (f32::NAN, 0),
    ];

    for &(input, expected) in cases {
        let emitter = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "cast_f32_to_u64");
        let mut ctx = LoweringContext::default();
        ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
        ctx.abi.tensor_dtypes.insert(TensorId(0), DType::U64);
        ctx.abi.tensor_elem_bytes.insert(TensorId(0), 8);
        ctx.abi.tensor_extents.insert(TensorId(0), vec![SymExpr::Const(1)]);
        ctx.abi.tensor_strides.insert(TensorId(0), vec![SymExpr::Const(1)]);
        let env = LowerEnv::new(&ctx);

        let cast_expr = PureExpr::Cast {
            arg: Box::new(PureExpr::Const(ReferenceScalar::F32(input.to_bits()))),
            from: DType::F32,
            to: DType::U64,
        };
        let let_stmt = Stmt::Let {
            dst: ValId(0),
            expr: cast_expr,
            dtype: DType::U64,
        };
        let store_stmt = Stmt::Store {
            tensor: TensorId(0),
            indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
            value: PureExpr::Val(ValId(0)),
            scope: ControlScopeId(0),
        };
        lower_stmt(&emitter, &let_stmt, &env).expect("lower F32->U64 cast");
        lower_stmt(&emitter, &store_stmt, &env).expect("lower U64 store");

        let mut mem = CpuExecMemory::new();
        mem.set_bytes(0, vec![0u8; 8]);
        emitter
            .execute(&mut mem, &CpuExecParams::default())
            .expect("execute F32->U64 cast");
        let bytes = mem.bytes(0).expect("output buffer");
        let got = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        assert_eq!(
            got, expected,
            "F32->U64 cast mismatch for {input:?} (bits=0x{:08x}): got {got}, want {expected}",
            input.to_bits()
        );
    }
}

#[test]
fn dag_global_slot_base_evaluates_64bit_arena_and_stride_without_u32_wrap() {
    use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};

    let emitter = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "dag_slot_base_u64");
    let m_param = ValId(0);
    let arena_expr = SymExpr::Mul(
        Box::new(SymExpr::Param(m_param)),
        Box::new(SymExpr::Const(256)),
    );
    let stride_expr = SymExpr::Mul(
        Box::new(SymExpr::Param(m_param)),
        Box::new(SymExpr::Const(256)),
    );

    let ws_spec = seismic_schedule::LaunchWorkspaceLayoutSpec {
        plan_index: 0,
        local_launch_idx: 0,
        global_arena_base: arena_expr,
        cta_privatization: Some((
            [SymExpr::Const(4), SymExpr::Const(1), SymExpr::Const(1)],
            stride_expr,
        )),
        slot_byte_offsets: HashMap::new(),
    };
    let ws_plan = seismic_schedule::ProgramScratchWorkspacePlan {
        promoted_tensors: HashSet::new(),
        dag_global_tensors: HashSet::new(),
        intra_stage_allocations: Vec::new(),
        intra_stage_shared_allocations: Vec::new(),
        launch_specs: vec![ws_spec],
        workspace_allocated: true,
        total_workspace_bytes: SymExpr::Const(0),
    };
    let mut ctx = LoweringContext::default().with_workspace_plan(0, Some(1), ws_plan, Vec::new());
    ctx.abi.param_words.insert(m_param, 0);
    ctx.index = std::mem::take(&mut ctx.index).into_builder().val_dtype(m_param, DType::U32).build();
    let env = LowerEnv::new(&ctx);

    let inv_base = env
        .dag_global_slot_base(
            &emitter,
            &GlobalSlot::static_slot(0, 16, 256),
            ValueReplicationScope::Invocation,
        )
        .expect("invocation-scoped 64-bit arena base");
    let cta_base = env
        .dag_global_slot_base(
            &emitter,
            &GlobalSlot::static_slot(0, 16, 256),
            ValueReplicationScope::Cta,
        )
        .expect("cta-scoped 64-bit arena + stride base");

    let out_base = emitter.load_buf_base(0);
    let ws_origin_reg = emitter.load_buf_base(1);
    emitter
        .store_release_u64(MemScope::Device, out_base, emitter.const_u32(0), inv_base)
        .expect("store inv_base");
    emitter
        .store_release_u64(MemScope::Device, out_base, emitter.const_u32(8), cta_base)
        .expect("store cta_base");
    emitter
        .store_release_u64(
            MemScope::Device,
            out_base,
            emitter.const_u32(16),
            ws_origin_reg,
        )
        .expect("store ws_origin");

    let mut mem = CpuExecMemory::new();
    mem.set_bytes(0, vec![0u8; 24]);
    mem.set_bytes(1, vec![0u8; 16]);
    let params = CpuExecParams {
        ctaid: [2, 0, 0],
        u32_params: HashMap::from([(0, 1u32 << 24)]), // M = 2^24 => M * 256 = 0x1_0000_0000 (4 GiB)
        ..Default::default()
    };
    emitter
        .execute(&mut mem, &params)
        .expect("execute dag_global_slot_base_u64");

    let out = mem.bytes(0).expect("output buffer");
    let got_inv = u64::from_le_bytes(out[0..8].try_into().unwrap());
    let got_cta = u64::from_le_bytes(out[8..16].try_into().unwrap());
    let ws_origin = u64::from_le_bytes(out[16..24].try_into().unwrap());
    assert_eq!(
        got_inv.wrapping_sub(ws_origin),
        0x1_0000_0000,
        "M=2^24 * 256 global_arena_base must equal 4 GiB (0x1_0000_0000), not wrap to 0"
    );
    assert_eq!(
        got_cta.wrapping_sub(ws_origin),
        0x3_0000_0000,
        "arena (4 GiB) + cta_id(2) * stride(4 GiB) must equal 12 GiB (0x3_0000_0000)"
    );
}

/// Objective 1 regression test: multi-row-per-warp epilogue with logical
/// `N = 65` (`row = 1`) MUST compute flat store index `1 * 65 + col` (65,
/// NOT fallback 64!), MUST emit the `col < 65` tail guard so OOB columns
/// `65..71` never write, and MUST fail closed if `logical_n` is unavailable.
#[test]
fn multi_row_warp_epilogue_uses_logical_n_65_stride_and_emits_tail_guard() {
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_lang::types::DType;
    use seismic_loop_ir::{
        PrecisionContract, Block, ControlScopeId, LoopProgram, PhysicalView, PureExpr, RegionValue,
        Stmt, StmtId, StorageAccess, StorageId, TensorDecl, TensorRole, WorkDomainId,
        WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
    };
    use seismic_schedule::{
        ExecutionMapping, PlanBuilder, PlanOptimality, ResourceBudget, ResultEdge,
        ScheduledGraph, ScheduledNode, ScheduledNodeKind, StepNode, };

    use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};

    let n_logical = 65u32;
    let tile_n = 8u32;
    let rows_per_warp = 4u32;
    let subgroup = 4u32;
    let block_x = 8u32; // 2 warps * 4 lanes/warp

    let out_tid = TensorId(0);
    let out_val = ValId(10);
    let stmt_id = StmtId(1);
    let stmt = Stmt::Let {
        dst: out_val,
        dtype: DType::F32,
        expr: PureExpr::Const(ReferenceScalar::F32(7.5f32.to_bits())),
    };

    let prog = LoopProgram {
        source_hash: 0x6500_0065,
        precision: PrecisionContract::default_fidelity_margin(),
        params: vec![],
        tensors: vec![TensorDecl {
            id: out_tid,
            role: TensorRole::Output,
            view: PhysicalView {
                storage: StorageId(0),
                repr: seismic_lang::registry::representation("f32").unwrap(),
                decoded_dtype: DType::F32,
                extents: vec![SymExpr::Const(2), SymExpr::Const(i64::from(n_logical))],
                strides: vec![SymExpr::Const(i64::from(n_logical)), SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access: StorageAccess::DeviceReadWrite,
                slab: None,
            },
        }],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(stmt_id, stmt.clone())],
            yields: vec![],
            local_scratches: Vec::new(),
        },
        result: RegionValue::Tensor(out_tid),
        use_edges: vec![],
        work_domains: vec![WorkDomainRecord {
            id: WorkDomainId(0),
            kind: WorkDomainKind::Parallel,
            has_observable_side_effect: false,
            status: WorkDomainStatus::Unassigned,
        }],
    };

    let node = ScheduledNode {
        work_domains: vec![WorkDomainId(0)],
        kind: ScheduledNodeKind::ExactOrderedParallelOut {
            stmts: vec![stmt_id],
            parallel_output_axes: vec![0, 1],
        },
        mapping: ExecutionMapping::GpuSimt {
            cta_axes: [0, 1, 2],
            warp_axis: 0,
            lane_axis: 1,
        },
        outputs: vec![ResultEdge {
            val: out_val,
            residency: ValueResidency::Global(out_tid),
            consumers: vec![],
        }],
    };

    let target = super::test_device::TestDeviceBuilder::vulkan_rdna3().with_num_sms(16).with_max_threads(64).with_max_ctas_per_sm(1).with_smem(16 * 1024, 16 * 1024).with_subgroup_range(subgroup, subgroup).with_host_poll(false).build();
    let budget = ResourceBudget {
        regs_per_thread: 16,
        smem_bytes: 0,
        min_ctas_per_sm: 1,
        required_subgroup_size: Some(subgroup),
    };

    let mut builder = PlanBuilder::new(&prog, target.clone());
    builder
        .push_kernel_with_multi_row_warp_mapping(
            ScheduledGraph {
                nodes: vec![node.clone()],
            },
            DispatchGrid::Direct([
                SymExpr::CeilDiv(
                    Box::new(SymExpr::Const(i64::from(n_logical))),
                    Box::new(SymExpr::Const(i64::from(tile_n))),
                ),
                SymExpr::Const(2),
                SymExpr::Const(1),
            ]),
            [block_x, 1, 1],
            budget,
            Some(MultiRowWarpMapping {
                logical_n: SymExpr::Const(i64::from(n_logical)),
                tile_n,
                rows_per_warp,
                subgroup_size: subgroup,
                code_word_schedule: seismic_schedule::CodeWordSchedule::FullSubblockPreload,
                access_mode: seismic_schedule::AccessMode::Default,
                row_layout: seismic_schedule::WarpRowLayout::Contiguous,
                tile_m: 1,
                logical_m: SymExpr::Const(1),
                segments: Vec::new(),
            }),
        )
        .expect("push_kernel_with_multi_row_warp_mapping");
    let artifact = builder
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish");
    let kernel = match artifact.step_graph().nodes().first().unwrap() {
        StepNode::Kernel(k) => k.clone(),
        _ => panic!("expected kernel"),
    };

    // Intentionally leave `n_extent: None` and `axis_bounds: empty` to prove
    // lowering uses `mapping.logical_n = 65` (NOT fallback `64`) and ALWAYS
    // emits the `col < 65` tail guard.
    let mut ctx = LoweringContext::default();
    ctx.abi.tensor_ordinals.insert(out_tid, 0);
    ctx.abi.tensor_dtypes.insert(out_tid, DType::F32);
    ctx.index = std::mem::take(&mut ctx.index).into_builder().source_stmt(stmt_id, stmt.clone()).build();

    let emitter = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "multi_row_n65");
    let env = LowerEnv::with_block_dim_x(&ctx, Some(block_x));
    {
        let mut s = env.state.borrow_mut();
        s.contract_consumer_grid = true;
        s.multi_row_warp_mapping = kernel.multi_row_warp_mapping().cloned();
    }
    lower_exact_ordered_parallel_out(&emitter, &node, &[stmt_id], &[0, 1], &[], &env)
        .expect("lower multi-row epilogue for N=65");

    // Allocate sentinel buffer of 140 f32s (row 0 = [0..65), row 1 = [65..130), sentinel = [130..140)).
    let sentinel = -999.0f32;
    let mut buf_bytes = Vec::with_capacity(140 * 4);
    for _ in 0..140 {
        buf_bytes.extend_from_slice(&sentinel.to_le_bytes());
    }
    let mut mem = CpuExecMemory::new();
    mem.set_bytes(0, buf_bytes);

    // Execute CTA x=0 at row=1 (covers cols 0..7) and CTA x=8 at row=1 (covers col 64 + OOB 65..71).
    for cta_x in [0u32, 8u32] {
        for warp in 0..2u32 {
            let params = CpuExecParams {
                ctaid: [cta_x, 1, 0],
                tid_base: warp * subgroup,
                ..Default::default()
            };
            emitter
                .execute(&mut mem, &params)
                .expect("execute multi-row epilogue");
        }
    }

    let out_bytes = mem.bytes(0).expect("output buffer");
    let read_f32 = |idx: usize| -> f32 {
        f32::from_le_bytes(out_bytes[idx * 4..idx * 4 + 4].try_into().unwrap())
    };

    // Row 1, col 0 MUST land at flat index 65 (NOT 64!).
    assert_eq!(
        read_f32(64),
        sentinel,
        "flat index 64 belongs to row 0 and must NOT be overwritten by row 1 col 0"
    );
    for c in 0..8usize {
        assert_eq!(
            read_f32(65 + c),
            7.5,
            "row 1 col {c} must write flat index {}",
            65 + c
        );
    }
    // Row 1, col 64 (last valid column) MUST land at flat index 129.
    assert_eq!(read_f32(65 + 64), 7.5, "row 1 col 64 must write flat index 129");
    // Tail guard: OOB columns 65..71 MUST NOT write indices 130..136!
    for oob in 130..138usize {
        assert_eq!(
            read_f32(oob),
            sentinel,
            "tail guard must prevent OOB write at flat index {oob}"
        );
    }

    // Fail-closed: if `logical_n` is out of scope and `n_extent` is None,
    // lowering MUST return Err (never silently fall back to stride 64).
    let fail_emitter = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "multi_row_fail");
    let fail_env = LowerEnv::with_block_dim_x(&ctx, Some(block_x));
    {
        let mut s = fail_env.state.borrow_mut();
        s.contract_consumer_grid = true;
        s.multi_row_warp_mapping = Some(MultiRowWarpMapping {
            logical_n: SymExpr::Param(ValId(999)),
            tile_n,
            rows_per_warp,
            subgroup_size: subgroup,
            code_word_schedule: seismic_schedule::CodeWordSchedule::FullSubblockPreload,
            access_mode: seismic_schedule::AccessMode::Default,
            row_layout: seismic_schedule::WarpRowLayout::Contiguous,
            tile_m: 1,
            logical_m: SymExpr::Const(1),
            segments: Vec::new(),
        });
    }
    let err = lower_exact_ordered_parallel_out(&fail_emitter, &node, &[stmt_id], &[0, 1], &[], &fail_env)
        .expect_err("unavailable logical_n must fail closed");
    assert!(
        err.contains("cannot evaluate logical_n"),
        "unexpected error: {err}"
    );
}

/// Objective 3 regression test: native `ld_shared_u16` and `st_shared_u16`
/// compile and pass on ALL 4 backends (PTX, MSL, SPIR-V, CPU), including
/// live round-trip execution at both even (0) and odd (2) half-word offsets.
#[test]
fn shared_u16_compiles_and_passes_on_all_four_backends() {
    use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    use crate::msl::{MslEmitter, MslVersion};
    use crate::ptx::{PtxArch, PtxEmitter};
    use crate::spirv::{SpirvEmitter, SpirvTarget};

    fn emit_shared_u16_roundtrip<B: SimtBuilder>(b: &B) -> Result<(), String> {
        let ctx = LoweringContext::default();
        let env = LowerEnv::new(&ctx);
        let smem = env.alloc_dedicated_cta_smem_slot(b, "shared_u16_test", "u16_buf", 4, 16)?;
        let off0 = smem;
        let off2 = b.add_u32(smem, b.const_u32(2));
        let base = b.load_buf_base(0);
        let v0 = b.ld_global_u16(base, b.const_u32(0));
        let v1 = b.ld_global_u16(base, b.const_u32(2));
        b.st_shared_u16(off0, v0)?;
        b.st_shared_u16(off2, v1)?;
        b.barrier();
        let r0 = b.ld_shared_u16(off0)?;
        let r1 = b.ld_shared_u16(off2)?;
        // Swap halves on write-back to verify independent 16-bit addressing.
        b.st_global_u16(base, b.const_u32(4), r1);
        b.st_global_u16(base, b.const_u32(6), r0);
        Ok(())
    }

    // 1. PTX
    let ptx = PtxEmitter::new(PtxArch::Sm120, "shared_u16_ptx", crate::DirectLaunchAbi::new(16, 16));
    emit_shared_u16_roundtrip(&ptx).expect("PTX shared u16");
    let ptx_src = ptx.finish();
    assert!(ptx_src.contains("st.shared.u16"), "PTX must emit st.shared.u16");
    assert!(ptx_src.contains("ld.shared.u16"), "PTX must emit ld.shared.u16");

    // 2. MSL
    let msl = MslEmitter::new(MslVersion::Metal3_2, "shared_u16_msl", crate::DirectLaunchAbi::new(16, 16));
    emit_shared_u16_roundtrip(&msl).expect("MSL shared u16");
    let msl_src = msl.finish();
    assert!(
        msl_src.contains("threadgroup ushort*"),
        "MSL must emit threadgroup ushort* store"
    );
    assert!(
        msl_src.contains("threadgroup const ushort*"),
        "MSL must emit threadgroup const ushort* load"
    );

    // 3. SPIR-V
    let spv = SpirvEmitter::new(SpirvTarget::vulkan_1_3(), "shared_u16_spv", crate::DirectLaunchAbi::new(16, 16));
    spv.set_kernel_meta(KernelMeta {
        block_threads: 64,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: None,
        max_smem_bytes: 0,
        pdl_policy: crate::PdlPolicy::default(),
    });
    emit_shared_u16_roundtrip(&spv).expect("SPIR-V shared u16");
    let spv_words = spv.finish().words;
    assert_eq!(spv_words[0], 0x0723_0203, "valid SPIR-V magic");
    // Verify SPIR-V stream uses native 16-bit Workgroup OpStore (ZERO OpAtomicAnd / OpAtomicOr)
    // with WorkgroupMemoryExplicitLayout16BitAccessKHR (4430).
    let mut idx = 5usize;
    let mut has_atomic_and = false;
    let mut has_atomic_or = false;
    let mut has_explicit_layout_16bit_cap = false;
    let mut has_op_store = false;
    while idx < spv_words.len() {
        let word = spv_words[idx];
        let wc = (word >> 16) as usize;
        let op = (word & 0xFFFF) as u16;
        assert!(wc > 0, "non-zero SPIR-V instruction word count");
        match op {
            17 if wc >= 2 && spv_words[idx + 1] == 4430 => {
                has_explicit_layout_16bit_cap = true;
            }
            62 => {
                has_op_store = true;
            }
            240 => {
                has_atomic_and = true;
            }
            241 => {
                has_atomic_or = true;
            }
            _ => {}
        }
        idx += wc;
    }
    assert!(
        !has_atomic_and && !has_atomic_or,
        "SPIR-V st_shared_u16 on Vulkan 1.3 must emit ZERO OpAtomicAnd / OpAtomicOr"
    );
    assert!(
        has_explicit_layout_16bit_cap && has_op_store,
        "SPIR-V st_shared_u16 on Vulkan 1.3 must use native WorkgroupMemoryExplicitLayout16BitAccessKHR + OpStore"
    );

    // 4. CPU (ASM + C11 + live simulator round-trip)
    let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "shared_u16_cpu");
    emit_shared_u16_roundtrip(&cpu).expect("CPU shared u16");
    let c_src = cpu.finish_c_source();
    assert!(c_src.contains("uint16_t"), "CPU C emitter must emit uint16_t shared ops");

    let mut mem = CpuExecMemory::new();
    let mut buf = [0u8; 8];
    buf[0..2].copy_from_slice(&0x1234u16.to_le_bytes());
    buf[2..4].copy_from_slice(&0xABCDu16.to_le_bytes());
    mem.set_bytes(0, buf.to_vec());
    cpu.execute(&mut mem, &CpuExecParams::default())
        .expect("CPU shared u16 execution");
    let out = mem.bytes(0).expect("buffer 0");
    assert_eq!(u16::from_le_bytes([out[4], out[5]]), 0xABCD);
    assert_eq!(u16::from_le_bytes([out[6], out[7]]), 0x1234);
}

#[test]
fn sym_expr_min_zero_one_evaluates_to_zero_on_device_u32_and_u64() {
    use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    use crate::ptx::{PtxArch, PtxEmitter};

    let ctx = LoweringContext::default();
    let sym_const = SymExpr::Min(Box::new(SymExpr::Const(0)), Box::new(SymExpr::Const(1)));
    let sym_dyn = SymExpr::Min(
        Box::new(SymExpr::Param(ValId(0))),
        Box::new(SymExpr::Param(ValId(1))),
    );

    // 1. PTX emits real min.u32 (never unsigned-negated -max(-a, -b)).
    let ptx = PtxEmitter::new(
        PtxArch::Sm120,
        "sym_min_ptx",
        crate::DirectLaunchAbi::new(0, 2),
    );
    let ptx_env = LowerEnv::new(&ctx);
    ptx_env.insert_val(ValId(0), TypedVal::U32(ptx.load_param_u32(0)));
    ptx_env.insert_val(ValId(1), TypedVal::U32(ptx.load_param_u32(1)));
    let _ = eval_sym_expr_u32(&ptx, &sym_dyn, &ptx_env).expect("PTX u32 min");
    let _ = eval_sym_expr_u64(&ptx, &sym_dyn, &ptx_env).expect("PTX u64 min");
    let ptx_src = ptx.finish();
    assert!(ptx_src.contains("min.u32"), "PTX must emit real min.u32");

    // 2. Live CPU SIMD device execution for both u32 and u64 (const & dynamic).
    let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "sym_min_cpu");
    let cpu_env = LowerEnv::new(&ctx);
    cpu_env.insert_val(ValId(0), TypedVal::U32(cpu.load_param_u32(0)));
    cpu_env.insert_val(ValId(1), TypedVal::U32(cpu.load_param_u32(1)));

    let base = cpu.load_buf_base(0);
    let c_u32 = eval_sym_expr_u32(&cpu, &sym_const, &cpu_env).expect("const u32 min");
    let d_u32 = eval_sym_expr_u32(&cpu, &sym_dyn, &cpu_env).expect("dyn u32 min");
    let c_u64 = eval_sym_expr_u64(&cpu, &sym_const, &cpu_env).expect("const u64 min");
    let d_u64 = eval_sym_expr_u64(&cpu, &sym_dyn, &cpu_env).expect("dyn u64 min");
    cpu.st_global_u32(base, cpu.const_u32(0), c_u32);
    cpu.st_global_u32(base, cpu.const_u32(4), d_u32);
    cpu.st_global_u32(base, cpu.const_u32(8), cpu.cvt_u64_to_u32(c_u64));
    cpu.st_global_u32(base, cpu.const_u32(12), cpu.cvt_u64_to_u32(d_u64));

    let mut mem = CpuExecMemory::new();
    mem.set_bytes(0, vec![0xFFu8; 16]);
    let mut params = CpuExecParams::default();
    params.u32_params.insert(0, 0);
    params.u32_params.insert(1, 1);
    cpu.execute(&mut mem, &params).expect("CPU sym_min execution");
    let out = mem.bytes(0).expect("buffer 0");
    assert_eq!(u32::from_le_bytes(out[0..4].try_into().unwrap()), 0, "const u32 min(0, 1)");
    assert_eq!(u32::from_le_bytes(out[4..8].try_into().unwrap()), 0, "dyn u32 min(0, 1)");
    assert_eq!(u32::from_le_bytes(out[8..12].try_into().unwrap()), 0, "const u64 min(0, 1)");
    assert_eq!(u32::from_le_bytes(out[12..16].try_into().unwrap()), 0, "dyn u64 min(0, 1)");
}

#[test]
fn eval_cta_linear_id_u64_does_not_wrap_on_large_3d_grid() {
    use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};

    let emitter = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "cta_linear_id_u64");
    let grid = [
        SymExpr::Const(131_072),
        SymExpr::Const(32_769),
        SymExpr::Const(1),
    ];
    let ws_spec = seismic_schedule::LaunchWorkspaceLayoutSpec {
        plan_index: 0,
        local_launch_idx: 0,
        global_arena_base: SymExpr::Const(0),
        cta_privatization: Some((grid.clone(), SymExpr::Const(256))),
        slot_byte_offsets: HashMap::new(),
    };
    let ws_plan = seismic_schedule::ProgramScratchWorkspacePlan {
        promoted_tensors: HashSet::new(),
        dag_global_tensors: HashSet::new(),
        intra_stage_allocations: Vec::new(),
        intra_stage_shared_allocations: Vec::new(),
        launch_specs: vec![ws_spec],
        workspace_allocated: true,
        total_workspace_bytes: SymExpr::Const(0),
    };
    let ctx = LoweringContext::default().with_workspace_plan(0, Some(1), ws_plan, Vec::new());
    let env = LowerEnv::new(&ctx);

    let linear_id = eval_cta_linear_id_u64(&emitter, &grid, &env)
        .expect("eval_cta_linear_id_u64");
    let cta_base = env
        .dag_global_slot_base(
            &emitter,
            &GlobalSlot::static_slot(0, 16, 256),
            ValueReplicationScope::Cta,
        )
        .expect("dag_global_slot_base on large 3D grid");

    let out_base = emitter.load_buf_base(0);
    let ws_origin_reg = emitter.load_buf_base(1);
    emitter
        .store_release_u64(MemScope::Device, out_base, emitter.const_u32(0), linear_id)
        .expect("store linear_id");
    emitter
        .store_release_u64(MemScope::Device, out_base, emitter.const_u32(8), cta_base)
        .expect("store cta_base");
    emitter
        .store_release_u64(
            MemScope::Device,
            out_base,
            emitter.const_u32(16),
            ws_origin_reg,
        )
        .expect("store ws_origin");

    let mut mem = CpuExecMemory::new();
    mem.set_bytes(0, vec![0u8; 24]);
    mem.set_bytes(1, vec![0u8; 16]);
    let params = CpuExecParams {
        ctaid: [0, 32_768, 0],
        ..Default::default()
    };
    emitter
        .execute(&mut mem, &params)
        .expect("execute cta_linear_id_u64");

    let out = mem.bytes(0).expect("output buffer");
    let got_id = u64::from_le_bytes(out[0..8].try_into().unwrap());
    let got_cta = u64::from_le_bytes(out[8..16].try_into().unwrap());
    let ws_origin = u64::from_le_bytes(out[16..24].try_into().unwrap());
    assert_eq!(
        got_id, 4_294_967_296,
        "CTA (0, 32768, 0) on [131072, 32769, 1] must flatten to 4_294_967_296, not wrap to 0"
    );
    assert_eq!(
        got_cta.wrapping_sub(ws_origin),
        4_294_967_296u64 * 256,
        "CTA (0, 32768, 0) must not alias CTA 0 in global scratch"
    );
}

#[test]
fn buf_base_fails_closed_when_dag_global_slot_base_errors() {
    use seismic_schedule::{ValFootprint, ValScratchAllocation};

    let mut plan = DagScratchPlan {
        allocations: HashMap::new(),
        val_tensors: HashMap::from([(ValId(1), TensorId(7))]),
        group_boundaries: Vec::new(),
        launch_staging_smem_bytes: vec![0],
        launch_smem_bytes: vec![0],
        launch_local_layouts: Vec::new(),
        launch_fences: Vec::new(),
        total_global_workspace_bytes: 256,
        total_workspace_bytes: SymExpr::Const(256),
    };
    plan.allocations.insert(
        ScratchValueKey::Ssa(ValId(1)),
        ValScratchAllocation {
            key: ScratchValueKey::Ssa(ValId(1)),
            tier: ScratchTier::Global,
            producer_stage: 0,
            producer_launch: 0,
            footprint: ValFootprint::from_static_bytes(16, ValueReplicationScope::Cta),
            local_forwarding: None,
            shared_slot: None,
            external_slot: Some(GlobalSlot::static_slot(0, 16, 256)),
            byte_offset: 0,
            byte_len: 16,
            aligned_bytes: 256,
        },
    );
    LaunchScratchBinding::from_dag_plan(0, Some(0), &plan, None, None)
        .validate()
        .expect("layout validates");
    let b = PtxEmitter::new(PtxArch::Sm120, "buf_base_fail_closed", crate::DirectLaunchAbi::new(16, 16));
    let ctx = LoweringContext::default().with_dag_scratch_plan(0, Some(0), plan);
    let env = LowerEnv::new(&ctx);
    let err = env.buf_base(&b, TensorId(7));
    assert!(
        err.is_err(),
        "buf_base must propagate dag_global_slot_base errors fail-closed instead of falling back to raw base"
    );
}

#[test]
fn f16_quantized_contraction_uses_wide_f32_accum_by_default_and_avoids_fp16_overflow() {
    use seismic_operand::{DecodePlacement, GroupFold};
    use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};

    // q = 15, x = 8192.0 (F16), scale = 1/16 -> true F32 dot is 15 * 8192 * (1/16) = 7680.0.
    // Narrow FP16 sub-group accumulation computes `15 * 8192 = 122880 -> +inf` before rescale!
    assert!(!QuantAccumulationAdmission::WideF32.admits_f16x2(32, CodeSemantics::Unsigned));
    assert!(
        !(QuantAccumulationAdmission::ProvenF16x2 { max_abs_x: 8192.0 })
            .admits_f16x2(32, CodeSemantics::Unsigned),
        "max_abs_x=8192 overflows FP16 for 32-elem unsigned 4-bit group"
    );
    assert!(
        (QuantAccumulationAdmission::ProvenF16x2 { max_abs_x: 16.0 })
            .admits_f16x2(32, CodeSemantics::Unsigned),
        "bounded max_abs_x=16 fits safely within FP16 (16 * 15 * 16 = 3840 <= 65504)"
    );

    let w_fmt = OperandFormat::from_registry_name("gguf_q4_k").expect("gguf_q4_k format");
    let x_fmt = OperandFormat::dense(
        seismic_lang::registry::representation("f16").unwrap(),
        DType::F16,
    );
    let w_recipe = ExecutableOperandRecipe::try_new(
        w_fmt.clone(),
        OperandView::ScalarDecoded(DType::F32),
        w_fmt.planes().map(|p| GroupFold {
            group_elems: u32::from(p.group_elems),
            has_min_bias: false,
            has_external_tensor_scale: false,
        }),
        DecodePlacement::InRegister,
        None,
        None,
        vec![],
        false,
    )
    .expect("valid q4_k recipe");
    let x_recipe = ExecutableOperandRecipe::try_new(
        x_fmt.clone(),
        OperandView::DirectNative(MatrixElem::F16),
        None,
        DecodePlacement::InRegister,
        None,
        None,
        vec![],
        false,
    )
    .expect("valid f16 recipe");

    let g = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![StmtId(0)],
                recipes: vec![(TensorId(1), x_recipe), (TensorId(0), w_recipe)],
                tile_m: 1,
                tile_n: 1,
                tile_k: 256,
                stages: 1,
                use_cp_async: false,
                streaming_loads: false,
                smem_swizzle: None,
            },
            mapping: ExecutionMapping::CpuSimd {
                worker_axis: 0,
                simd_axis: 1,
                simd_lanes: CpuIsa::ArmNeonSdot.native_simd_lanes(),
            },
            outputs: vec![seismic_schedule::ResultEdge {
                val: ValId(0),
                residency: ValueResidency::Global(TensorId(2)),
                consumers: vec![],
            }],
        }],
    };

    let mut ctx = LoweringContext::default();
    ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
    ctx.abi.tensor_ordinals.insert(TensorId(1), 1);
    ctx.abi.tensor_ordinals.insert(TensorId(2), 2);
    ctx.abi.tensor_dtypes.insert(TensorId(1), DType::F16);
    ctx.abi.tensor_dtypes.insert(TensorId(2), DType::F32);
    ctx.abi.tensor_formats.insert(TensorId(0), w_fmt);
    ctx.abi.tensor_formats.insert(TensorId(1), x_fmt);
    ctx.abi.tensor_origin_aligned_16b.insert(TensorId(1));
    ctx.abi.k_extent = Some(256);
    ctx.abi.m_extent = Some(1);
    ctx.abi.n_extent = Some(1);
    ctx.abi.block_dim_x = Some(1);

    // A singleton cannot identify both operands, even if the absent
    // tensor happens to have a consecutive ABI ordinal.
    let mut incomplete = g.clone();
    let ScheduledNodeKind::Contract { recipes, .. } = &mut incomplete.nodes[0].kind else {
        unreachable!()
    };
    recipes.remove(0);
    let invalid = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "missing_activation");
    let err = lower_scheduled_graph(&invalid, &incomplete, &ctx).unwrap_err();
    assert!(err.contains("exactly two operand recipes"), "{err}");

    let emitter = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "q4k_wide_f32_accum_no_overflow");
    lower_scheduled_graph(&emitter, &g, &ctx).expect("lower q4_k F16 contraction");

    // Build 1 Q4_K block (144 bytes, 256 elements):
    //   d = 1/16 (FP16 0x2C00), dmin = 0.0 (FP16 0x0000),
    //   scales[0] = 1 (so sub-block 0 has scale = d * 1 = 1/16, min = 0),
    //   qs[0] = 0x0F (element 0 has low nibble q = 15, all other nibbles = 0).
    let mut w_bytes = vec![0u8; 144];
    let d_f16: u16 = 0x2C00; // 2^-4 = 1/16 = 0.0625
    w_bytes[0..2].copy_from_slice(&d_f16.to_le_bytes());
    w_bytes[4] = 1; // sc0 = 1
    w_bytes[16] = 0x0F; // q[0] = 15

    // Build 256 F16 activations: x[0] = 8192.0 (FP16 0x7000), rest 0.0.
    let mut x_bytes = vec![0u8; 256 * 2];
    let x0_f16: u16 = 0x7000; // 8192.0 in IEEE-754 binary16
    x_bytes[0..2].copy_from_slice(&x0_f16.to_le_bytes());

    let mut mem = CpuExecMemory::new();
    mem.set_bytes(0, w_bytes);
    mem.set_bytes(1, x_bytes);
    mem.set_bytes(2, vec![0u8; 4]);
    let params = CpuExecParams::default();
    emitter
        .execute(&mut mem, &params)
        .expect("execute q4_k contraction");

    let out_bytes = mem.bytes(2).expect("output buffer");
    let got = f32::from_le_bytes(out_bytes[0..4].try_into().unwrap());
    assert!(
        got.is_finite() && (got - 7680.0).abs() < 1e-3,
        "q=15, x=8192, scale=1/16 must compute 7680.0 (not +inf) under default wide F32 accumulation, got {got}"
    );
}

#[test]
fn resolve_dense_row_source_respects_proven_16b_alignment_for_rebased_f16_view() {
    let mut ctx = LoweringContext::default();
    let t_aligned = TensorId(0);
    let t_rebased_2b = TensorId(1);
    let t_unproven = TensorId(2);
    ctx.abi.tensor_ordinals.insert(t_aligned, 0);
    ctx.abi.tensor_ordinals.insert(t_rebased_2b, 1);
    ctx.abi.tensor_ordinals.insert(t_unproven, 2);
    ctx.abi.tensor_origin_aligned_16b.insert(t_aligned);
    ctx.abi.tensor_origin_aligned_16b.insert(t_rebased_2b);
    ctx.abi.tensor_byte_offsets
        .insert(t_rebased_2b, SymExpr::Const(2));

    let b = PtxEmitter::new(PtxArch::Sm120, "dense_row_align_test", ctx.direct_launch_abi());
    let env = LowerEnv::new(&ctx);

    let (_, ok_aligned) =
        resolve_dense_row_source(&b, t_aligned, SimtVal64::Const(0), &env).unwrap();
    let (_, ok_rebased) =
        resolve_dense_row_source(&b, t_rebased_2b, SimtVal64::Const(0), &env).unwrap();
    let (_, ok_unproven) =
        resolve_dense_row_source(&b, t_unproven, SimtVal64::Const(0), &env).unwrap();

    assert!(ok_aligned, "16B-aligned global base must report aligned_16b=true");
    assert!(
        !ok_rebased,
        "+2B rebased F16 view must report aligned_16b=false so narrower loads are used"
    );
    assert!(
        !ok_unproven,
        "unproven global origin must report aligned_16b=false"
    );
}

#[test]
fn resident_rows16_e2m1_uses_symbolic_logical_n_tail_guard_and_live_k_bound() {
    use seismic_operand::{DecodePlacement, GroupFold};

    let w_fmt = OperandFormat::from_registry_name("nvfp4g16@rows16")
        .expect("nvfp4g16@rows16 format");
    let x_fmt = OperandFormat::dense(
        seismic_lang::registry::representation("f16").unwrap(),
        DType::F16,
    );
    let w_recipe = ExecutableOperandRecipe::try_new(
        w_fmt.clone(),
        OperandView::NativeUnpack {
            from: NarrowCode::E2M1,
            to: PackedFloat::F16x2,
        },
        w_fmt.planes().map(|p| GroupFold {
            group_elems: u32::from(p.group_elems),
            has_min_bias: false,
            has_external_tensor_scale: false,
        }),
        DecodePlacement::InRegister,
        None,
        None,
        vec![],
        false,
    )
    .expect("valid rows16 NativeUnpack recipe");
    let x_recipe = ExecutableOperandRecipe::try_new(
        x_fmt.clone(),
        OperandView::DirectNative(MatrixElem::F16),
        None,
        DecodePlacement::InRegister,
        None,
        None,
        vec![],
        false,
    )
    .expect("valid f16 recipe");

    let node = ScheduledNode {
        work_domains: vec![WorkDomainId(0)],
        kind: ScheduledNodeKind::Contract {
            contract_map: None,
            stmts: vec![StmtId(0)],
            recipes: vec![(TensorId(1), x_recipe), (TensorId(0), w_recipe)],
            tile_m: 1,
            tile_n: 32,
            tile_k: 64,
            stages: 1,
            use_cp_async: false,
            streaming_loads: true,
            smem_swizzle: None,
        },
        mapping: ExecutionMapping::CpuSimd {
            worker_axis: 0,
            simd_axis: 1,
            simd_lanes: 4,
        },
        outputs: vec![seismic_schedule::ResultEdge {
            val: ValId(0),
            residency: ValueResidency::Global(TensorId(2)),
            consumers: vec![],
        }],
    };

    // Symbolic N (Param ValId(10), word 0) and symbolic K (Param ValId(11), word 1)
    // with ctx.abi.n_extent = None and ctx.abi.k_extent = None!
    let mut ctx = LoweringContext::default();
    ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
    ctx.abi.tensor_ordinals.insert(TensorId(1), 1);
    ctx.abi.tensor_ordinals.insert(TensorId(2), 2);
    ctx.abi.tensor_dtypes.insert(TensorId(1), DType::F16);
    ctx.abi.tensor_dtypes.insert(TensorId(2), DType::F32);
    ctx.abi.tensor_formats.insert(TensorId(0), w_fmt);
    ctx.abi.tensor_formats.insert(TensorId(1), x_fmt);
    ctx.abi.param_words.insert(ValId(10), 0);
    ctx.abi.param_words.insert(ValId(11), 1);
    ctx.abi.tensor_extents.insert(
        TensorId(0),
        vec![SymExpr::Param(ValId(10)), SymExpr::Param(ValId(11))],
    );
    ctx.abi.m_extent = Some(1);
    ctx.abi.n_extent = None;
    ctx.abi.k_extent = None;
    ctx.abi.block_dim_x = Some(128);

    let mapping = MultiRowWarpMapping {
        logical_n: SymExpr::Param(ValId(10)),
        tile_n: 32,
        rows_per_warp: 8,
        subgroup_size: 32,
        code_word_schedule: seismic_schedule::CodeWordSchedule::FullSubblockPreload,
        access_mode: seismic_schedule::AccessMode::Streaming,
        row_layout: seismic_schedule::WarpRowLayout::Contiguous,
        tile_m: 1,
        logical_m: SymExpr::Const(1),
        segments: Vec::new(),
    };

    let emitter = PtxEmitter::new(PtxArch::Sm120, "rows16_symbolic_n_and_k", ctx.direct_launch_abi());
    let env = LowerEnv::with_block_dim_x(&ctx, Some(128));
    env.state.borrow_mut().multi_row_warp_mapping = Some(mapping);
    lower_scheduled_node(&emitter, &node, &env).expect("rows16 lowers with symbolic N and K");
    let ptx = emitter.finish();
    assert!(
        ptx.contains("ld.param.u32") && ptx.contains("setp.lt.u32"),
        "rows16 must load symbolic logical_n & K params and emit tail guard predicate:\n{ptx}"
    );
}

#[test]
fn p0_fail_closed_abi_rejects_missing_val_tensor_ordinal_and_elem_bytes() {
    let ctx = LoweringContext::default();
    assert!(
        ctx.tensor_ordinal(TensorId(7)).is_err(),
        "missing TensorId in tensor_ordinals must fail closed (never default to tensor.0)"
    );
    assert!(
        ctx.elem_bytes(TensorId(7)).is_err(),
        "missing TensorId in tensor_elem_bytes/tensor_dtypes must fail closed (never default to 4)"
    );

    let b = PtxEmitter::new(PtxArch::Sm120, "fail_closed_val", ctx.direct_launch_abi());
    let env = LowerEnv::new(&ctx);
    assert!(
        env.resolve_val(&b, ValId(42)).is_err(),
        "missing ValId in param_words must fail closed (never synthesize a param word)"
    );
    assert!(
        eval_sym_expr_u32(
            &b,
            &SymExpr::Extent {
                tensor: TensorId(0),
                axis: 1,
            },
            &env,
        )
        .is_err(),
        "missing extent in extent_params/tensor_extents must fail closed"
    );
}

#[test]
fn p0_e8m0_exact_decodes_zero_and_nan_without_bare_shift_bug() {
    use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};

    let emitter = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "e8m0_exact_check");
    let out_base = emitter.load_buf_base(0);
    for (idx, raw_byte) in [0x00u32, 0x7Fu32, 0x80u32, 0xFFu32].into_iter().enumerate() {
        let val = decode_resident_scale_byte(
            &emitter,
            emitter.const_u32(raw_byte),
            ScaleLayout::DirectE8m0 { offset: 0 },
        )
        .expect("DirectE8m0 decodes via decode_e8m0_to_f32_exact");
        emitter.st_global_f32(out_base, emitter.const_u32((idx as u32) * 4), val);
    }

    let mut mem = CpuExecMemory::new();
    mem.set_bytes(0, vec![0u8; 16]);
    emitter
        .execute(&mut mem, &CpuExecParams::default())
        .expect("execute e8m0 check");
    let out = mem.bytes(0).unwrap();
    let f = |i: usize| f32::from_le_bytes(out[i * 4..(i + 1) * 4].try_into().unwrap());
    assert_eq!(
        f(0).to_bits(),
        0x0040_0000,
        "E8M0 0x00 must decode to 2^-127 (0x0040_0000), not 0.0"
    );
    assert_eq!(f(1), 1.0, "E8M0 0x7F must decode to 1.0");
    assert_eq!(f(2), 2.0, "E8M0 0x80 must decode to 2.0");
    assert!(f(3).is_nan(), "E8M0 0xFF must decode to NaN, not +inf");
}

#[test]
fn p1_tma_warp_spec_without_tile_pipeline_fails_closed() {
    let nvfp4_mma = super::test_device::sm120_nvfp4_atom();
    let fmt = OperandFormat::from_registry_name("nvfp4g16a4@mma16").expect("mma16 format");
    let a_resident = fmt.resident_row_geometry(128).ok();
    let b_resident = fmt.resident_row_geometry(128).ok();
    let stage = DoubleBufferedTileStage {
        spec: nvfp4_mma,
        a_tensor: TensorId(0),
        b_tensor: TensorId(1),
        tile_m: 128,
        tile_n: 128,
        tile_k: 128,
        stages: 4,
        use_cp_async: false,
        a_needs_e2m1_quant: false,
        a_planes: fmt.planes().cloned(),
        a_bytes_per_block: fmt.bytes_per_block(),
        a_elems_per_block: fmt.elems_per_block(),
        a_resident,
        b_planes: fmt.planes().cloned(),
        b_bytes_per_block: fmt.bytes_per_block(),
        b_elems_per_block: fmt.elems_per_block(),
        b_resident,
    };
    let node = ScheduledNode {
        work_domains: vec![WorkDomainId(0)],
        kind: ScheduledNodeKind::Contract {
            contract_map: None,
            stmts: vec![StmtId(0)],
            recipes: vec![],
            tile_m: 128,
            tile_n: 128,
            tile_k: 128,
            stages: 4,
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
    };
    let mut ctx = LoweringContext {
                      policy: crate::lower::LoweringPolicy {
                          use_tma_warp_spec: true,
                          ..crate::lower::LoweringPolicy::default()
                      },
                      abi: crate::lower::AbiLayout {
                          m_extent: Some(128),
                          n_extent: Some(128),
                          k_extent: Some(128),
                          ..crate::lower::AbiLayout::default()
                      },
                      ..Default::default()
                  };
    ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
    ctx.abi.tensor_ordinals.insert(TensorId(1), 1);
    ctx.abi.tensor_ordinals.insert(TensorId(2), 2);
    ctx.abi.tensor_elem_bytes.insert(TensorId(2), 4);

    let sm120 = PtxEmitter::new(PtxArch::Sm120, "tma_missing_pipeline", ctx.direct_launch_abi());
    let env = LowerEnv::with_block_dim_x(&ctx, Some(384));
    assert!(env.tile_pipeline().is_none());
    let err = lower_contract_tiled_pipeline(&sm120, &node, &stage, &env)
        .expect_err("use_tma_warp_spec without kernel.tile_pipeline must fail closed");
    assert!(
        err.contains("tile_pipeline"),
        "expected tile_pipeline error, got: {err}"
    );
}

#[test]
fn subgroup_geom_handles_wave32_and_wave64_uniformly() {
    let sg32 = SubgroupGeom::new(32);
    assert_eq!(sg32.size(), 32);
    assert_eq!(sg32.subgroups_per_cta(128).unwrap(), 4);
    assert_eq!(sg32.subgroups_per_cta(16).unwrap(), 1);
    assert!(sg32.subgroups_per_cta(48).is_err());

    let sg64 = SubgroupGeom::new(64);
    assert_eq!(sg64.size(), 64);
    assert_eq!(sg64.subgroups_per_cta(256).unwrap(), 4);
    assert_eq!(sg64.subgroups_per_cta(64).unwrap(), 1);
    assert!(sg64.subgroups_per_cta(96).is_err());
}

#[test]
fn dag_global_slot_base_per_axis_fails_closed_when_unbound_and_honors_start_step_outer_axes() {
    use seismic_schedule::{GlobalSlot, ParallelAxisOrdinal, ScratchPrivatizationMode};

    let emitter = PtxEmitter::new(PtxArch::Sm120, "per_axis_privatization_soundness", crate::DirectLaunchAbi::new(16, 16));
    let outer_axis = AxisId(10);
    let inner_axis = AxisId(11);
    let outer = ParallelAxisOrdinal::from_loop(
        outer_axis,
        SymExpr::Const(2),
        SymExpr::Const(10),
        SymExpr::Const(2),
    )
    .expect("valid outer ordinal"); // extent = 4, ord = (outer - 2) / 2
    let inner = ParallelAxisOrdinal::from_loop(
        inner_axis,
        SymExpr::Const(1),
        SymExpr::Const(7),
        SymExpr::Const(2),
    )
    .expect("valid inner ordinal"); // extent = 3, ord = (inner - 1) / 2
    let priv_mode = ScratchPrivatizationMode::from_parallel_axes(&[outer, inner]);
    let slot = GlobalSlot::symbolic_slot(
        SymExpr::Const(512),
        SymExpr::Const(256),
        SymExpr::Const(256),
        priv_mode,
    );

    let mut ctx = LoweringContext::default();
    ctx.abi.workspace_buffer_ordinal = Some(1);
    let env = LowerEnv::new(&ctx);

    // 1. Neither axis bound -> MUST fail closed (never alias slice 0).
    let err_none = env
        .dag_global_slot_base(&emitter, &slot, ValueReplicationScope::Invocation)
        .expect_err("unbound PerAxis privatization must fail closed");
    assert!(
        err_none.contains("requires bound axis"),
        "unexpected error: {err_none}"
    );

    // 2. Only inner axis bound (outer axis still unbound) -> MUST fail closed.
    env.insert_axis(inner_axis, emitter.const_u32(3));
    let err_outer = env
        .dag_global_slot_base(&emitter, &slot, ValueReplicationScope::Invocation)
        .expect_err("unbound outer PerAxis axis must fail closed");
    assert!(
        err_outer.contains("AxisId(10)"),
        "expected missing outer axis in error, got: {err_outer}"
    );

    // 3. Both outer=6 (ord=(6-2)/2=2) and inner=5 (ord=(5-1)/2=2) bound:
    //    linear = 2 * 3 + 2 = 8, delta = 8 * 256 = 2048, total offset = 512 + 2048 = 2560.
    //    Verify it lowers cleanly and uses start/step/outer arithmetic rather than raw coord*256.
    env.insert_axis(outer_axis, emitter.const_u32(6));
    env.insert_axis(inner_axis, emitter.const_u32(5));
    let base = env
        .dag_global_slot_base(&emitter, &slot, ValueReplicationScope::Invocation)
        .expect("bound multi-axis PerAxis slot must lower cleanly");
    let out = emitter.load_buf_base(0);
    emitter
        .store_release_u64(MemScope::Device, out, emitter.const_u32(0), base)
        .expect("store base");
    let ptx = emitter.finish();
    assert!(
        ptx.contains("add.u64"),
        "expected 64-bit base addition in lowered PTX"
    );
}

#[test]
fn scratch_slice_bytes_fails_closed_on_unbounded_or_contracting_dynamic_extents() {
    use seismic_lang::registry::dense;
    use seismic_loop_ir::{
        Block, ControlScopeId, LoopProgram, PhysicalView, PureBinaryOp, PureExpr, RegionValue,
        Stmt, StmtId, StorageAccess, StorageId, TensorDecl, TensorRole, WorkDomainId,
    };

    let f32_repr = dense(DType::F32);
    let src_tid = TensorId(0);
    let scratch_tid = TensorId(1);
    let dyn_ext = SymExpr::Sub(
        Box::new(SymExpr::Param(ValId(10))),
        Box::new(SymExpr::Param(ValId(11))),
    ); // non-entry-param dynamic extent (e.g. loop-local hi - lo)

    let make_view = |id: u32, ext: SymExpr| PhysicalView {
        storage: StorageId(id),
        repr: f32_repr,
        decoded_dtype: DType::F32,
        extents: vec![ext],
        strides: vec![SymExpr::Const(1)],
        byte_offset: SymExpr::Const(0),
        generation: 0,
        access: StorageAccess::DeviceReadWrite,
        slab: None,
    };

    let make_program = |load_index: PureExpr| LoopProgram {
        source_hash: 0,
        params: vec![],
        tensors: vec![
            TensorDecl {
                id: src_tid,
                role: TensorRole::Input,
                view: make_view(0, SymExpr::Const(64)),
            },
            TensorDecl {
                id: scratch_tid,
                role: TensorRole::Scratch,
                view: make_view(1, dyn_ext.clone()),
            },
        ],
        work_domains: vec![],
        use_edges: vec![],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(
                StmtId(0),
                Stmt::For {
                    domain: WorkDomainId(1),
                    axis: AxisId(0),
                    start: SymExpr::Const(0),
                    end: dyn_ext.clone(),
                    step: SymExpr::Const(1),
                    parallel: false,
                    carries: vec![],
                    body: Block {
                        scope: ControlScopeId(1),
                        domain: WorkDomainId(1),
                        params: vec![],
                        stmts: vec![(
                            StmtId(1),
                            Stmt::Load {
                                dst: ValId(1),
                                tensor: src_tid,
                                indices: vec![load_index],
                                dtype: DType::F32,
                                scope: ControlScopeId(1),
                                component: None,
                            },
                        )],
                        yields: vec![],
                        local_scratches: Vec::new(),
                    },
                },
            )],
            yields: vec![],
                        local_scratches: Vec::new(),
        },
        result: RegionValue::Tuple(vec![]),
        precision: seismic_loop_ir::PrecisionContract::default_fidelity_margin(),
    };

    // 1. Direct linear `Axis(0)` bounds dynamic extent to `src[0].extent`.
    let linear_prog = make_program(PureExpr::Axis(AxisId(0)));
    let bounded = scratch_slice_bytes(&linear_prog, &linear_prog.tensors[1])
        .expect("direct linear Axis(0) load must bound dynamic extent");
    assert!(
        !matches!(bounded, SymExpr::Const(16)),
        "must use source tensor extent, not 16-byte fallback: {bounded:?}"
    );

    // 2. Contracting `i >> 2` (i / 4) MUST fail closed (never trust shift/div as upper bound).
    let div_prog = make_program(PureExpr::Binary {
        op: PureBinaryOp::Shr,
        lhs: Box::new(PureExpr::Axis(AxisId(0))),
        rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(2))),
        dtype: DType::U32,
    });
    let err_div = scratch_slice_bytes(&div_prog, &div_prog.tensors[1])
        .expect_err("contracting i >> 2 load index must fail closed");
    assert!(
        err_div.contains("unbounded dynamic scratch extent"),
        "unexpected error: {err_div}"
    );

    // 3. Modulo `i & 7` (i % 8) MUST fail closed.
    let rem_prog = make_program(PureExpr::Binary {
        op: PureBinaryOp::BitAnd,
        lhs: Box::new(PureExpr::Axis(AxisId(0))),
        rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(7))),
        dtype: DType::U32,
    });
    let err_rem = scratch_slice_bytes(&rem_prog, &rem_prog.tensors[1])
        .expect_err("modulo i & 7 load index must fail closed");
    assert!(
        err_rem.contains("unbounded dynamic scratch extent"),
        "unexpected error: {err_rem}"
    );
}

#[test]
fn detect_carry_reduction_recognizes_fma_dot_max_and_conditional_i32_sum() {
    let ordered = RootExecutionMode::CooperativeTiled
        .with_reduction_order(seismic_schedule::ReductionOrder::ExactSerial)
        .reduction_order();
    let fma_body = Block {
        scope: ControlScopeId(1),
        domain: WorkDomainId(1),
        params: vec![],
        stmts: vec![
            (
                StmtId(0),
                Stmt::Load {
                    scope: ControlScopeId(1),
                    dst: ValId(1),
                    tensor: TensorId(0),
                    indices: vec![PureExpr::Axis(AxisId(0))],
                    dtype: DType::F32,
                    component: None,
                },
            ),
            (
                StmtId(1),
                Stmt::Let {
                    dst: ValId(2),
                    dtype: DType::F32,
                    expr: PureExpr::Fma {
                        a: Box::new(PureExpr::Val(ValId(1))),
                        b: Box::new(PureExpr::Val(ValId(1))),
                        c: Box::new(PureExpr::Val(ValId(0))),
                        dtype: DType::F32,
                    },
                },
            ),
        ],
        yields: vec![],
        local_scratches: Vec::new(),
    };
    assert_eq!(
        detect_carry_reduction(
            &fma_body,
            ValId(0),
            DType::F32,
            &PureExpr::Val(ValId(2)),
            seismic_schedule::ReductionOrder::AssociativeTree,
        ),
        Some(CtaReduceOp::F32Add),
    );
    assert_eq!(
        detect_carry_reduction(
            &fma_body,
            ValId(0),
            DType::F32,
            &PureExpr::Val(ValId(2)),
            ordered,
        ),
        None,
        "ExactSerial must forbid F32 FMA carry re-association"
    );

    let cond_i32_body = Block {
        scope: ControlScopeId(1),
        domain: WorkDomainId(1),
        params: vec![],
        stmts: vec![
            (
                StmtId(0),
                Stmt::Load {
                    scope: ControlScopeId(1),
                    dst: ValId(1),
                    tensor: TensorId(0),
                    indices: vec![PureExpr::Axis(AxisId(0))],
                    dtype: DType::U32,
                    component: None,
                },
            ),
            (
                StmtId(1),
                Stmt::If {
                    cond: PureExpr::Binary {
                        op: PureBinaryOp::Gt,
                        lhs: Box::new(PureExpr::Val(ValId(1))),
                        rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(5))),
                        dtype: DType::Bool,
                    },
                    then_block: Block {
                        scope: ControlScopeId(2),
                        domain: WorkDomainId(1),
                        params: vec![],
                        stmts: vec![(
                            StmtId(2),
                            Stmt::Let {
                                dst: ValId(2),
                                dtype: DType::I32,
                                expr: PureExpr::Binary {
                                    op: PureBinaryOp::Add,
                                    lhs: Box::new(PureExpr::Val(ValId(0))),
                                    rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(1))),
                                    dtype: DType::I32,
                                },
                            },
                        )],
                        yields: vec![],
                        local_scratches: Vec::new(),
                    },
                    else_block: Block {
                        scope: ControlScopeId(3),
                        domain: WorkDomainId(1),
                        params: vec![],
                        stmts: vec![],
                        yields: vec![],
                        local_scratches: Vec::new(),
                    },
                    joins: vec![(
                        RegionParam::Scalar(ValId(3), DType::I32),
                        RegionValue::Scalar(PureExpr::Val(ValId(2)), DType::I32),
                        RegionValue::Scalar(PureExpr::Val(ValId(0)), DType::I32),
                    )],
                },
            ),
        ],
        yields: vec![],
                        local_scratches: Vec::new(),
    };
    assert_eq!(
        detect_carry_reduction(
            &cond_i32_body,
            ValId(0),
            DType::I32,
            &PureExpr::Val(ValId(3)),
            seismic_schedule::ReductionOrder::AssociativeTree,
        ),
        Some(CtaReduceOp::I32Add),
    );
    assert_eq!(
        detect_carry_reduction(
            &cond_i32_body,
            ValId(0),
            DType::I32,
            &PureExpr::Val(ValId(3)),
            ordered,
        ),
        Some(CtaReduceOp::I32Add),
        "ExactSerial still permits exact bitwise-associative I32Add reductions"
    );

    let max_body = Block {
        scope: ControlScopeId(1),
        domain: WorkDomainId(1),
        params: vec![],
        stmts: vec![(
            StmtId(0),
            Stmt::Load {
                scope: ControlScopeId(1),
                dst: ValId(1),
                tensor: TensorId(0),
                indices: vec![PureExpr::Axis(AxisId(0))],
                dtype: DType::F32,
                component: None,
            },
        )],
        yields: vec![],
        local_scratches: Vec::new(),
    };
    let max_next = PureExpr::Math {
        op: PureMathOp::Max,
        args: vec![PureExpr::Val(ValId(0)), PureExpr::Val(ValId(1))],
        dtype: DType::F32,
    };
    assert_eq!(
        detect_carry_reduction(
            &max_body,
            ValId(0),
            DType::F32,
            &max_next,
            seismic_schedule::ReductionOrder::AssociativeTree,
        ),
        Some(CtaReduceOp::F32Max),
    );
    assert_eq!(
        detect_carry_reduction(
            &max_body,
            ValId(0),
            DType::F32,
            &max_next,
            ordered,
        ),
        None,
        "ExactSerial must forbid F32Max carry re-association"
    );
}

#[test]
fn lower_numerics_sqrt_div_bf16_euclid_shr_tanh_casts_and_u64() {
    use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};

    let ctx = LoweringContext::default();
    let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "lower_numerics_exec");
    let env = LowerEnv::new(&ctx);
    let base = cpu.load_buf_base(0);

    // 1. sqrt(0.0) == 0.0 (NC-1)
    let sqrt_zero = eval_pure_expr_f32(
        &cpu,
        &PureExpr::Math {
            op: PureMathOp::Sqrt,
            args: vec![PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits()))],
            dtype: DType::F32,
        },
        &env,
    )
    .expect("sqrt(0.0)");
    cpu.st_global_f32(base, cpu.const_u32(0), sqrt_zero);

    // 2. 1.0 / 1e-20 == 1e20 and 1e25 / 1e20 == 1e5 (NC-2)
    lower_stmt(
        &cpu,
        &Stmt::DivRem {
            dst: ValId(10),
            is_rem: false,
            lhs: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
            rhs: PureExpr::Const(ReferenceScalar::F32(1e-20f32.to_bits())),
            dtype: DType::F32,
        },
        &env,
    )
    .expect("div 1.0 / 1e-20");
    let div_small = eval_pure_expr_f32(&cpu, &PureExpr::Val(ValId(10)), &env).unwrap();
    cpu.st_global_f32(base, cpu.const_u32(4), div_small);

    lower_stmt(
        &cpu,
        &Stmt::DivRem {
            dst: ValId(11),
            is_rem: false,
            lhs: PureExpr::Const(ReferenceScalar::F32(1e25f32.to_bits())),
            rhs: PureExpr::Const(ReferenceScalar::F32(1e20f32.to_bits())),
            dtype: DType::F32,
        },
        &env,
    )
    .expect("div 1e25 / 1e20");
    let div_large = eval_pure_expr_f32(&cpu, &PureExpr::Val(ValId(11)), &env).unwrap();
    cpu.st_global_f32(base, cpu.const_u32(8), div_large);

    // 3. BF16(1.0) -> 1.0 (NC-3: BF16 0x3F80 must NOT be decoded as F16)
    let bf16_one = eval_pure_expr_f32(
        &cpu,
        &PureExpr::Const(ReferenceScalar::BF16(0x3F80)),
        &env,
    )
    .expect("bf16(1.0) -> f32");
    cpu.st_global_f32(base, cpu.const_u32(12), bf16_one);

    // 4. Euclidean i32 div/rem: (-1) % 4 == 3, (-1) / 4 == -1, (-1) % -4 == 3, (-1) / -4 == 1 (NC-4)
    lower_stmt(
        &cpu,
        &Stmt::DivRem {
            dst: ValId(20),
            is_rem: true,
            lhs: PureExpr::Const(ReferenceScalar::I32(-1)),
            rhs: PureExpr::Const(ReferenceScalar::I32(4)),
            dtype: DType::I32,
        },
        &env,
    )
    .expect("(-1) % 4");
    lower_stmt(
        &cpu,
        &Stmt::DivRem {
            dst: ValId(21),
            is_rem: false,
            lhs: PureExpr::Const(ReferenceScalar::I32(-1)),
            rhs: PureExpr::Const(ReferenceScalar::I32(4)),
            dtype: DType::I32,
        },
        &env,
    )
    .expect("(-1) / 4");
    lower_stmt(
        &cpu,
        &Stmt::DivRem {
            dst: ValId(22),
            is_rem: false,
            lhs: PureExpr::Const(ReferenceScalar::I32(-1)),
            rhs: PureExpr::Const(ReferenceScalar::I32(-4)),
            dtype: DType::I32,
        },
        &env,
    )
    .expect("(-1) / -4");
    cpu.st_global_u32(base, cpu.const_u32(16), eval_pure_expr_u32(&cpu, &PureExpr::Val(ValId(20)), &env).unwrap());
    cpu.st_global_u32(base, cpu.const_u32(20), eval_pure_expr_u32(&cpu, &PureExpr::Val(ValId(21)), &env).unwrap());
    cpu.st_global_u32(base, cpu.const_u32(24), eval_pure_expr_u32(&cpu, &PureExpr::Val(ValId(22)), &env).unwrap());

    // 5. Arithmetic right shift: (-2i32) >> 1 == -1 (NC-4)
    let shr_neg = eval_pure_expr_u32(
        &cpu,
        &PureExpr::Binary {
            op: PureBinaryOp::Shr,
            lhs: Box::new(PureExpr::Const(ReferenceScalar::I32(-2))),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(1))),
            dtype: DType::I32,
        },
        &env,
    )
    .expect("(-2i32) >> 1");
    cpu.st_global_u32(base, cpu.const_u32(28), shr_neg);

    // 6. Tanh(50.0) == 1.0 and Tanh(-50.0) == -1.0 (NC-16)
    let tanh_pos = eval_pure_expr_f32(
        &cpu,
        &PureExpr::Math {
            op: PureMathOp::Tanh,
            args: vec![PureExpr::Const(ReferenceScalar::F32(50.0f32.to_bits()))],
            dtype: DType::F32,
        },
        &env,
    )
    .expect("tanh(50.0)");
    let tanh_neg = eval_pure_expr_f32(
        &cpu,
        &PureExpr::Math {
            op: PureMathOp::Tanh,
            args: vec![PureExpr::Const(ReferenceScalar::F32((-50.0f32).to_bits()))],
            dtype: DType::F32,
        },
        &env,
    )
    .expect("tanh(-50.0)");
    cpu.st_global_f32(base, cpu.const_u32(32), tanh_pos);
    cpu.st_global_f32(base, cpu.const_u32(36), tanh_neg);

    // 7. Clamped f32 -> i32 / u32 (RT-10): NaN -> 0, 1e20 -> MAX, -1e20 -> MIN
    let nan_i32 = eval_pure_expr_u32(
        &cpu,
        &PureExpr::Cast {
            arg: Box::new(PureExpr::Const(ReferenceScalar::F32(f32::NAN.to_bits()))),
            from: DType::F32,
            to: DType::I32,
        },
        &env,
    )
    .expect("NaN -> i32");
    let big_i32 = eval_pure_expr_u32(
        &cpu,
        &PureExpr::Cast {
            arg: Box::new(PureExpr::Const(ReferenceScalar::F32(1e20f32.to_bits()))),
            from: DType::F32,
            to: DType::I32,
        },
        &env,
    )
    .expect("1e20 -> i32");
    let neg_i32 = eval_pure_expr_u32(
        &cpu,
        &PureExpr::Cast {
            arg: Box::new(PureExpr::Const(ReferenceScalar::F32((-1e20f32).to_bits()))),
            from: DType::F32,
            to: DType::I32,
        },
        &env,
    )
    .expect("-1e20 -> i32");
    let big_u32 = eval_pure_expr_u32(
        &cpu,
        &PureExpr::Cast {
            arg: Box::new(PureExpr::Const(ReferenceScalar::F32(1e20f32.to_bits()))),
            from: DType::F32,
            to: DType::U32,
        },
        &env,
    )
    .expect("1e20 -> u32");
    cpu.st_global_u32(base, cpu.const_u32(40), nan_i32);
    cpu.st_global_u32(base, cpu.const_u32(44), big_i32);
    cpu.st_global_u32(base, cpu.const_u32(48), neg_i32);
    cpu.st_global_u32(base, cpu.const_u32(52), big_u32);

    // 8. I32(-1) -> U64 sign extension == u64::MAX, and U64(1 << 40) -> F32 == 2^40 (NC-9)
    let sext_u64 = eval_pure_expr_u64(
        &cpu,
        &PureExpr::Cast {
            arg: Box::new(PureExpr::Const(ReferenceScalar::I32(-1))),
            from: DType::I32,
            to: DType::U64,
        },
        &env,
    )
    .expect("i32(-1) -> u64");
    store_global_typed(&cpu, base, cpu.const_u32(56), TypedVal::U64(sext_u64), Some(DType::U64))
        .expect("typed U64 store");
    let u64_f32 = eval_pure_expr_f32(
        &cpu,
        &PureExpr::Cast {
            arg: Box::new(PureExpr::Const(ReferenceScalar::U64(1u64 << 40))),
            from: DType::U64,
            to: DType::F32,
        },
        &env,
    )
    .expect("u64(1<<40) -> f32");
    cpu.st_global_f32(base, cpu.const_u32(64), u64_f32);

    // 9. Exact S32 comparison for |x| > 2^24 (NC-12): 16_777_217 > 16_777_216
    env.insert_val(ValId(30), TypedVal::S32(cpu.const_s32(16_777_217)));
    env.insert_val(ValId(31), TypedVal::S32(cpu.const_s32(16_777_216)));
    let s32_gt = eval_pure_expr_pred(
        &cpu,
        &PureExpr::Binary {
            op: PureBinaryOp::Gt,
            lhs: Box::new(PureExpr::Val(ValId(30))),
            rhs: Box::new(PureExpr::Val(ValId(31))),
            dtype: DType::Bool,
        },
        &env,
    )
    .expect("s32 exact > above 2^24");
    cpu.st_global_u32(base, cpu.const_u32(68), pred_to_u32(&cpu, s32_gt));

    let mut mem = CpuExecMemory::new();
    mem.set_bytes(0, vec![0u8; 72]);
    cpu.execute(&mut mem, &CpuExecParams::default())
        .expect("CPU lower_numerics execution");
    let out = mem.bytes(0).expect("buffer 0");
    let rd_f32 = |off: usize| f32::from_le_bytes(out[off..off + 4].try_into().unwrap());
    let rd_u32 = |off: usize| u32::from_le_bytes(out[off..off + 4].try_into().unwrap());
    let rd_i32 = |off: usize| i32::from_le_bytes(out[off..off + 4].try_into().unwrap());
    let rd_u64 = |off: usize| u64::from_le_bytes(out[off..off + 8].try_into().unwrap());

    assert_eq!(rd_f32(0), 0.0, "sqrt(0.0) must be 0.0, not NaN");
    assert_eq!(rd_f32(4), 1.0f32 / 1e-20f32, "1.0 / 1e-20");
    assert_eq!(rd_f32(8), 1e25f32 / 1e20f32, "1e25 / 1e20");
    assert_eq!(rd_f32(12), 1.0, "BF16(1.0) must decode to 1.0");
    assert_eq!(rd_i32(16), 3, "(-1i32) % 4 == 3 (Euclidean)");
    assert_eq!(rd_i32(20), -1, "(-1i32) / 4 == -1 (Euclidean)");
    assert_eq!(rd_i32(24), 1, "(-1i32) / -4 == 1 (Euclidean)");
    assert_eq!(rd_i32(28), -1, "(-2i32) >> 1 == -1 (arithmetic shift)");
    assert_eq!(rd_f32(32), 1.0, "tanh(50.0) == 1.0");
    assert_eq!(rd_f32(36), -1.0, "tanh(-50.0) == -1.0");
    assert_eq!(rd_i32(40), 0, "NaN -> i32 must be 0");
    assert_eq!(rd_i32(44), i32::MAX, "1e20 -> i32 must saturate to i32::MAX");
    assert_eq!(rd_i32(48), i32::MIN, "-1e20 -> i32 must saturate to i32::MIN");
    assert_eq!(rd_u32(52), u32::MAX, "1e20 -> u32 must saturate to u32::MAX");
    assert_eq!(rd_u64(56), u64::MAX, "i32(-1) -> u64 must sign-extend");
    assert_eq!(rd_f32(64), (1u64 << 40) as f32, "u64(1<<40) -> f32 must preserve upper bits");
    assert_eq!(rd_u32(68), 1, "S32(16_777_217) > S32(16_777_216) must be exact");
}

#[test]
fn ptx_rt1_shfl_mask_and_nc7_cp_async_zero_fill() {
    // 1. RT-1: full-warp CTA (`block_threads = 128`) doing 4-lane subgroup reduce
    //    MUST emit `0xffffffff`, NEVER `0x0000000f`.
    let ptx_full = PtxEmitter::new(PtxArch::Sm120, "rt1_full_warp", crate::DirectLaunchAbi::new(16, 16));
    ptx_full.set_kernel_meta(KernelMeta {
        block_threads: 128,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
        max_smem_bytes: 0,
        pdl_policy: PdlPolicy::disabled(),
    });
    let sg = SubgroupGeom::from_builder(&ptx_full);
    let _ = sg.reduce_xor(&ptx_full, ptx_full.const_f32(1.0), 4);
    let src_full = ptx_full.finish();
    assert!(
        src_full.contains("shfl.sync.bfly.b32") && src_full.contains("0xffffffff"),
        "full-warp CTA must use 0xffffffff member mask:\n{src_full}"
    );
    assert!(
        !src_full.contains("0x0000000f"),
        "sub-warp group_lanes must NEVER narrow member_mask to 0x0000000f:\n{src_full}"
    );

    // 2. Sub-warp CTA (`block_threads = 16`) uses `0x0000ffff`.
    let ptx_sub = PtxEmitter::new(PtxArch::Sm120, "rt1_sub_warp", crate::DirectLaunchAbi::new(16, 16));
    ptx_sub.set_kernel_meta(KernelMeta {
        block_threads: 16,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
        max_smem_bytes: 0,
        pdl_policy: PdlPolicy::disabled(),
    });
    let sg_sub = SubgroupGeom::from_builder(&ptx_sub);
    let _ = sg_sub.reduce_xor(&ptx_sub, ptx_sub.const_f32(1.0), 4);
    let src_sub = ptx_sub.finish();
    assert!(
        src_sub.contains("0x0000ffff"),
        "16-thread CTA must use 0x0000ffff active warp mask:\n{src_sub}"
    );

    // 3. NC-7: `cp_async_g2s_16b` emits `selp.u32` + 4-operand `cp.async.cg.shared.global`
    //    for hardware zero-fill on predicated-off lanes.
    let ptx_cp = PtxEmitter::new(PtxArch::Sm120, "nc7_cp_async", crate::DirectLaunchAbi::new(16, 16));
    let ctx_cp = LoweringContext::default();
    let env_cp = LowerEnv::new(&ctx_cp);
    let smem = env_cp
        .alloc_dedicated_cta_smem_slot(&ptx_cp, "nc7_cp_async_test", "tile", 16, 64)
        .expect("planned tile");
    let base = ptx_cp.load_buf_base(0);
    let pred = ptx_cp.cmp_u32(SimtCmp::Lt, ptx_cp.tid_x(), ptx_cp.const_u32(8));
    ptx_cp
        .cp_async_g2s_16b(
            smem,
            crate::Window16B::verified(base, ptx_cp.const_u32(0), "nc7_cp_async_test"),
            pred,
        )
        .expect("cp_async_g2s_16b");
    let src_cp = ptx_cp.finish();
    assert!(
        src_cp.contains("selp.u32") && src_cp.contains("cp.async.cg.shared.global [") && src_cp.contains(", 16, %r"),
        "cp_async_g2s_16b must use 4-operand src-size zero-fill:\n{src_cp}"
    );
}

#[test]
fn partitioned_reduce_indexes_multi_state_partitions_and_maps_all_outputs() {
    use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    use seismic_operand::LinearLayoutF2;
    use seismic_schedule::{ExecutionMapping, PartialMergeSpec, ResultEdge};

    // 2 partitions, each holding a 2-element state `(sum_a, sum_b)` in SMEM:
    // partition 0 = (1.0, 10.0), partition 1 = (2.0, 20.0) -> expected outputs (3.0, 30.0).
    let combine_block = Block {
        scope: ControlScopeId(1),
        domain: WorkDomainId(1),
        params: vec![
            RegionParam::Scalar(ValId(0), DType::F32),
            RegionParam::Scalar(ValId(1), DType::F32),
            RegionParam::Scalar(ValId(2), DType::F32),
            RegionParam::Scalar(ValId(3), DType::F32),
        ],
        stmts: vec![],
        yields: vec![
            RegionValue::Scalar(
                PureExpr::Binary {
                    op: PureBinaryOp::Add,
                    lhs: Box::new(PureExpr::Val(ValId(0))),
                    rhs: Box::new(PureExpr::Val(ValId(2))),
                    dtype: DType::F32,
                },
                DType::F32,
            ),
            RegionValue::Scalar(
                PureExpr::Binary {
                    op: PureBinaryOp::Add,
                    lhs: Box::new(PureExpr::Val(ValId(1))),
                    rhs: Box::new(PureExpr::Val(ValId(3))),
                    dtype: DType::F32,
                },
                DType::F32,
            ),
        ],
        local_scratches: Vec::new(),
    };
    let merge = PartialMergeSpec {
        partitions: SymExpr::Const(2),
        partial_residency: ValueResidency::Shared {
            smem_offset: 0,
            layout: LinearLayoutF2::identity(4),
        },
        partial_state_vals: vec![ValId(0), ValId(1)],
        empty_identity: vec![
            PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
            PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
        ],
        combine_block,
    };
    let node = ScheduledNode {
        work_domains: vec![],
        kind: ScheduledNodeKind::PartitionedReduce {
            stmts: vec![],
            merge: merge.clone(),
        },
        mapping: ExecutionMapping::CpuSimd {
            worker_axis: 0,
            simd_axis: 0,
            simd_lanes: 4,
        },
        outputs: vec![
            ResultEdge {
                val: ValId(100),
                residency: ValueResidency::Global(TensorId(0)),
                consumers: vec![],
            },
            ResultEdge {
                val: ValId(101),
                residency: ValueResidency::Global(TensorId(1)),
                consumers: vec![],
            },
        ],
    };

    let mut ctx = LoweringContext::default();
    ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
    ctx.abi.tensor_ordinals.insert(TensorId(1), 1);

    let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "partitioned_reduce_multi_state");
    let env = LowerEnv::new(&ctx);
    // Pre-populate SMEM slot 0 via PlannedSmemArena with [1.0, 10.0, 2.0, 20.0].
    let smem = env
        .alloc_planned_shared_slot(&cpu, "partitioned_reduce_test", "partial_reduce", 0, 16, 16)
        .expect("planned partial_reduce slot");
    cpu.st_shared_f32(smem, cpu.const_f32(1.0));
    cpu.st_shared_f32(cpu.add_u32(smem, cpu.const_u32(4)), cpu.const_f32(10.0));
    cpu.st_shared_f32(cpu.add_u32(smem, cpu.const_u32(8)), cpu.const_f32(2.0));
    cpu.st_shared_f32(cpu.add_u32(smem, cpu.const_u32(12)), cpu.const_f32(20.0));

    lower_partitioned_reduce(&cpu, &node, &[], &merge, &env).expect("lower_partitioned_reduce");

    let mut mem = CpuExecMemory::new();
    mem.set_bytes(0, vec![0u8; 16]);
    mem.set_bytes(1, vec![0u8; 16]);
    cpu.execute(&mut mem, &CpuExecParams::default())
        .expect("CPU partitioned_reduce execution");
    let out0 = f32::from_le_bytes(mem.bytes(0).unwrap()[0..4].try_into().unwrap());
    let out1 = f32::from_le_bytes(mem.bytes(1).unwrap()[0..4].try_into().unwrap());
    assert_eq!(out0, 3.0, "output 0 must merge state_cells[0] across partitions");
    assert_eq!(out1, 30.0, "output 1 must merge state_cells[1] across partitions");
}

#[test]
fn native_divrem_pow2_shift_mask_no_div_or_loop() {
    use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    use crate::ptx::{PtxArch, PtxEmitter};
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_loop_ir::{ControlScopeId, PureExpr, Stmt, SymExpr, TensorId, ValId};

    let build_ctx = |dtype: DType| {
        let mut ctx = LoweringContext::default();
        ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
        ctx.abi.tensor_dtypes.insert(TensorId(0), dtype);
        ctx.abi.tensor_elem_bytes.insert(TensorId(0), 4);
        ctx.abi.tensor_extents.insert(TensorId(0), vec![SymExpr::Const(2)]);
        ctx.abi.tensor_strides.insert(TensorId(0), vec![SymExpr::Const(1)]);
        ctx.abi.param_words.insert(ValId(0), 0);
        ctx.index = std::mem::take(&mut ctx.index).into_builder().val_dtype(ValId(0), dtype).build();
        ctx
    };

    // 1. Direct constant power-of-two `x / 32` and `x % 32` for both U32 and I32.
    for dtype in [DType::U32, DType::I32] {
        let rhs_const = match dtype {
            DType::U32 => PureExpr::Const(ReferenceScalar::U32(32)),
            DType::I32 => PureExpr::Const(ReferenceScalar::I32(32)),
            _ => unreachable!(),
        };
        let stmts = vec![
            Stmt::DivRem {
                dst: ValId(1),
                is_rem: false,
                lhs: PureExpr::Val(ValId(0)),
                rhs: rhs_const.clone(),
                dtype,
            },
            Stmt::DivRem {
                dst: ValId(2),
                is_rem: true,
                lhs: PureExpr::Val(ValId(0)),
                rhs: rhs_const,
                dtype,
            },
            Stmt::Store {
                tensor: TensorId(0),
                indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                value: PureExpr::Val(ValId(1)),
                scope: ControlScopeId(0),
            },
            Stmt::Store {
                tensor: TensorId(0),
                indices: vec![PureExpr::Const(ReferenceScalar::U32(1))],
                value: PureExpr::Val(ValId(2)),
                scope: ControlScopeId(0),
            },
        ];

        // PTX must emit ZERO loops and ZERO div/rem instructions.
        let ctx = build_ctx(dtype);
        let ptx = PtxEmitter::new(PtxArch::Sm120, "divrem_pow2", ctx.direct_launch_abi());
        let env = LowerEnv::new(&ctx);
        for s in &stmts {
            lower_stmt(&ptx, s, &env).unwrap();
        }
        let src = ptx.finish();
        assert!(
            !src.contains("div.u32") && !src.contains("rem.u32") && !src.contains("bra "),
            "pow2 {dtype:?} div/rem must emit zero div/rem/branch instructions:\n{src}"
        );
        match dtype {
            DType::U32 => assert!(src.contains("shr.u32") && src.contains("and.b32"), "{src}"),
            DType::I32 => assert!(src.contains("shr.s32") && src.contains("and.b32"), "{src}"),
            _ => unreachable!(),
        }

        // Exact oracle verification on CpuSimdEmitter.
        let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "divrem_pow2_cpu");
        let env = LowerEnv::new(&ctx);
        for s in &stmts {
            lower_stmt(&cpu, s, &env).unwrap();
        }
        let test_inputs: &[u32] = &[
            0,
            1,
            31,
            32,
            33,
            1023,
            (-1i32) as u32,
            (-4i32) as u32,
            (-5i32) as u32,
            (-31i32) as u32,
            (-32i32) as u32,
            (-33i32) as u32,
            i32::MIN as u32,
            i32::MAX as u32,
            u32::MAX,
        ];
        for &x in test_inputs {
            let mut mem = CpuExecMemory::new();
            mem.set_bytes(0, vec![0u8; 8]);
            let mut params = CpuExecParams::default();
            params.u32_params.insert(0, x);
            cpu.execute(&mut mem, &params).unwrap();
            let out = mem.bytes(0).unwrap();
            let got_q = u32::from_le_bytes(out[0..4].try_into().unwrap());
            let got_r = u32::from_le_bytes(out[4..8].try_into().unwrap());
            let (want_q, want_r) = match dtype {
                DType::U32 => (x / 32, x % 32),
                DType::I32 => {
                    let xi = x as i32;
                    (xi.div_euclid(32) as u32, xi.rem_euclid(32) as u32)
                }
                _ => unreachable!(),
            };
            assert_eq!(
                (got_q, got_r),
                (want_q, want_r),
                "pow2 {dtype:?} mismatch for x=0x{x:08x} ({}i32)",
                x as i32
            );
        }
    }

    // 2. Constant-folded divisor via SSA Val (`let c = 32 / 8; x / c; x % c`).
    let mut ctx = build_ctx(DType::I32);
    let def_c = Stmt::DivRem {
        dst: ValId(10),
        is_rem: false,
        lhs: PureExpr::Const(ReferenceScalar::I32(32)),
        rhs: PureExpr::Const(ReferenceScalar::I32(8)),
        dtype: DType::I32,
    };
    ctx.index = std::mem::take(&mut ctx.index).into_builder().val_def(ValId(10), def_c.clone()).build();
    let stmts = vec![
        def_c,
        Stmt::DivRem {
            dst: ValId(11),
            is_rem: false,
            lhs: PureExpr::Val(ValId(0)),
            rhs: PureExpr::Val(ValId(10)),
            dtype: DType::I32,
        },
        Stmt::DivRem {
            dst: ValId(12),
            is_rem: true,
            lhs: PureExpr::Val(ValId(0)),
            rhs: PureExpr::Val(ValId(10)),
            dtype: DType::I32,
        },
    ];
    let ptx = PtxEmitter::new(PtxArch::Sm120, "divrem_folded_pow2", ctx.direct_launch_abi());
    let env = LowerEnv::new(&ctx);
    for s in &stmts {
        lower_stmt(&ptx, s, &env).unwrap();
    }
    let src = ptx.finish();
    assert!(
        !src.contains("div.u32") && !src.contains("rem.u32") && !src.contains("bra "),
        "constant-folded 32/8=4 must lower to pure shift/mask:\n{src}"
    );
}

#[test]
fn native_divrem_runtime_divisor_no_software_loop() {
    use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    use crate::msl::{MslEmitter, MslVersion};
    use crate::ptx::{PtxArch, PtxEmitter};
    use crate::spirv::{SpirvEmitter, SpirvTarget};
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_loop_ir::{ControlScopeId, PureExpr, Stmt, SymExpr, TensorId, ValId};

    let build_ctx = |dtype: DType| {
        let mut ctx = LoweringContext::default();
        ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
        ctx.abi.tensor_dtypes.insert(TensorId(0), dtype);
        ctx.abi.tensor_elem_bytes.insert(TensorId(0), 4);
        ctx.abi.tensor_extents.insert(TensorId(0), vec![SymExpr::Const(2)]);
        ctx.abi.tensor_strides.insert(TensorId(0), vec![SymExpr::Const(1)]);
        ctx.abi.param_words.insert(ValId(0), 0);
        ctx.abi.param_words.insert(ValId(1), 1);
        ctx.index = std::mem::take(&mut ctx.index).into_builder().val_dtype(ValId(0), dtype).build();
        ctx.index = std::mem::take(&mut ctx.index).into_builder().val_dtype(ValId(1), dtype).build();
        ctx
    };

    for dtype in [DType::U32, DType::I32] {
        let stmts = vec![
            Stmt::DivRem {
                dst: ValId(2),
                is_rem: false,
                lhs: PureExpr::Val(ValId(0)),
                rhs: PureExpr::Val(ValId(1)),
                dtype,
            },
            Stmt::DivRem {
                dst: ValId(3),
                is_rem: true,
                lhs: PureExpr::Val(ValId(0)),
                rhs: PureExpr::Val(ValId(1)),
                dtype,
            },
            Stmt::Store {
                tensor: TensorId(0),
                indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                value: PureExpr::Val(ValId(2)),
                scope: ControlScopeId(0),
            },
            Stmt::Store {
                tensor: TensorId(0),
                indices: vec![PureExpr::Const(ReferenceScalar::U32(1))],
                value: PureExpr::Val(ValId(3)),
                scope: ControlScopeId(0),
            },
        ];

        let ctx = build_ctx(dtype);

        // PTX: ZERO software division loops (`bra`), native `div.u32` + `rem.u32`.
        let ptx = PtxEmitter::new(PtxArch::Sm120, "divrem_runtime", ctx.direct_launch_abi());
        let env = LowerEnv::new(&ctx);
        for s in &stmts {
            lower_stmt(&ptx, s, &env).unwrap();
        }
        let ptx_src = ptx.finish();
        assert!(
            !ptx_src.contains("bra "),
            "runtime {dtype:?} div/rem must emit ZERO branches/loops:\n{ptx_src}"
        );
        assert!(
            ptx_src.contains("div.u32") && ptx_src.contains("rem.u32"),
            "runtime {dtype:?} div/rem must emit native div.u32 and rem.u32:\n{ptx_src}"
        );

        // MSL & SPIR-V: lower cleanly without error.
        let msl = MslEmitter::new(MslVersion::Metal3_2, "divrem_runtime_msl", ctx.direct_launch_abi());
        let env = LowerEnv::new(&ctx);
        for s in &stmts {
            lower_stmt(&msl, s, &env).unwrap();
        }
        let msl_src = msl.finish();
        assert!(msl_src.contains("!= 0u ?"), "MSL div/rem must guard b == 0:\n{msl_src}");

        let spv = SpirvEmitter::new(SpirvTarget::vulkan_1_3(), "divrem_runtime_spv", ctx.direct_launch_abi());
        spv.set_kernel_meta(KernelMeta {
            block_threads: 32,
            min_ctas_per_sm: 1,
            required_min_ctas_per_sm: 1,
            required_subgroup_size: None,
            max_smem_bytes: 0,
            pdl_policy: PdlPolicy::disabled(),
            });
        let env = LowerEnv::new(&ctx);
        for s in &stmts {
            lower_stmt(&spv, s, &env).unwrap();
        }
        assert!(!spv.finish().words.is_empty());

        // CPU oracle verification across edge cases.
        let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "divrem_runtime_cpu");
        let env = LowerEnv::new(&ctx);
        for s in &stmts {
            lower_stmt(&cpu, s, &env).unwrap();
        }

        match dtype {
            DType::U32 => {
                let cases: &[(u32, u32, u32, u32)] = &[
                    (0, 0, 0, 0),
                    (123, 0, 0, 0),
                    (0, 7, 0, 0),
                    (100, 7, 14, 2),
                    (u32::MAX, 3, u32::MAX / 3, u32::MAX % 3),
                    (u32::MAX, u32::MAX, 1, 0),
                    (u32::MAX, 1, u32::MAX, 0),
                ];
                for &(a, b_val, want_q, want_r) in cases {
                    let mut mem = CpuExecMemory::new();
                    mem.set_bytes(0, vec![0u8; 8]);
                    let mut params = CpuExecParams::default();
                    params.u32_params.insert(0, a);
                    params.u32_params.insert(1, b_val);
                    cpu.execute(&mut mem, &params).unwrap();
                    let out = mem.bytes(0).unwrap();
                    let got_q = u32::from_le_bytes(out[0..4].try_into().unwrap());
                    let got_r = u32::from_le_bytes(out[4..8].try_into().unwrap());
                    assert_eq!((got_q, got_r), (want_q, want_r), "U32 {a} /% {b_val}");
                }
            }
            DType::I32 => {
                let cases: &[(i32, i32, i32, i32)] = &[
                    (0, 0, 0, 0),
                    (-1, 0, 0, 0),
                    (17, 0, 0, 0),
                    (-1, 3, -1, 2),
                    (-7, -3, 3, 2),
                    (7, -3, -2, 1),
                    (7, 3, 2, 1),
                    (-6, 3, -2, 0),
                    (-6, -3, 2, 0),
                    (i32::MIN, -1, i32::MIN, 0),
                    (i32::MIN, 1, i32::MIN, 0),
                    (i32::MIN, 3, i32::MIN.div_euclid(3), i32::MIN.rem_euclid(3)),
                    (-1, i32::MIN, 1, i32::MAX),
                    (i32::MIN, i32::MIN, 1, 0),
                ];
                for &(a, b_val, want_q, want_r) in cases {
                    let mut mem = CpuExecMemory::new();
                    mem.set_bytes(0, vec![0u8; 8]);
                    let mut params = CpuExecParams::default();
                    params.u32_params.insert(0, a as u32);
                    params.u32_params.insert(1, b_val as u32);
                    cpu.execute(&mut mem, &params).unwrap();
                    let out = mem.bytes(0).unwrap();
                    let got_q = i32::from_le_bytes(out[0..4].try_into().unwrap());
                    let got_r = i32::from_le_bytes(out[4..8].try_into().unwrap());
                    assert_eq!((got_q, got_r), (want_q, want_r), "I32 {a} /% {b_val}");
                }
            }
            _ => unreachable!(),
        }
    }
}

#[test]
fn as34_ceildiv_u32_and_u64_overflow_free_near_max() {
    use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    use crate::lower::env::LowerEnv;
    use crate::lower::expr::{eval_sym_expr_u32, eval_sym_expr_u64};
    use seismic_loop_ir::{SymExpr, ValId};

    let mut ctx = LoweringContext::default();
    ctx.abi.param_words.insert(ValId(0), 0);
    ctx.abi.param_words.insert(ValId(1), 1);

    // 1. u32 power-of-two & general CeilDiv near u32::MAX.
    for (expr, cases) in [
        (
            SymExpr::CeilDiv(Box::new(SymExpr::Param(ValId(0))), Box::new(SymExpr::Const(16))),
            vec![
                (0u32, 16u32, 0u32),
                (1, 16, 1),
                (16, 16, 1),
                (17, 16, 2),
                (u32::MAX, 16, u32::MAX.div_ceil(16)),
                (u32::MAX - 15, 16, (u32::MAX - 15).div_ceil(16)),
            ],
        ),
        (
            SymExpr::CeilDiv(
                Box::new(SymExpr::Param(ValId(0))),
                Box::new(SymExpr::Param(ValId(1))),
            ),
            vec![
                (0, 3, 0),
                (1, 3, 1),
                (u32::MAX, 1, u32::MAX),
                (u32::MAX, 3, u32::MAX.div_ceil(3)),
                (u32::MAX, 7, u32::MAX.div_ceil(7)),
                (u32::MAX, u32::MAX, 1),
                (u32::MAX, u32::MAX - 1, 2),
            ],
        ),
    ] {
        let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "ceildiv_u32_vm");
        let env = LowerEnv::new(&ctx);
        let res = eval_sym_expr_u32(&cpu, &expr, &env).expect("eval u32 CeilDiv");
        let base = cpu.load_buf_base(0);
        cpu.st_global_u32(base, cpu.const_u32(0), res);
        for (n, d, want) in cases {
            let mut mem = CpuExecMemory::new();
            mem.set_bytes(0, vec![0u8; 4]);
            let mut params = CpuExecParams::default();
            params.u32_params.insert(0, n);
            params.u32_params.insert(1, d);
            cpu.execute(&mut mem, &params).unwrap();
            let got = u32::from_le_bytes(mem.bytes(0).unwrap()[0..4].try_into().unwrap());
            assert_eq!(got, want, "u32 ceildiv({n}, {d})");
        }
    }

    // 2. u64 CeilDiv: verify overflow-free `(x - 1) / y + 1` (guarded by `x != 0`)
    //    via both CPU VM execution and PTX instruction inspection.
    let mut ctx64 = LoweringContext::default();
    ctx64.abi.param_words.insert(ValId(0), 0);
    ctx64.abi.param_words.insert(ValId(1), 1);
    let expr64 = SymExpr::CeilDiv(
        Box::new(SymExpr::Param(ValId(0))),
        Box::new(SymExpr::Param(ValId(1))),
    );
    let cpu64 = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "ceildiv_u64_vm");
    let env64 = LowerEnv::new(&ctx64);
    let res64 = eval_sym_expr_u64(&cpu64, &expr64, &env64).expect("eval u64 CeilDiv");
    let base64 = cpu64.load_buf_base(0);
    let lo = cpu64.cvt_u64_to_u32(res64);
    let hi = cpu64.cvt_u64_to_u32(cpu64.div_u64(res64, cpu64.const_u64(1u64 << 32)));
    cpu64.st_global_u32(base64, cpu64.const_u32(0), lo);
    cpu64.st_global_u32(base64, cpu64.const_u32(4), hi);
    for (n, d) in [
        (0u32, 7u32),
        (1, 7),
        (u32::MAX, 1),
        (u32::MAX, 2),
        (u32::MAX, 16),
        (u32::MAX, u32::MAX),
        (u32::MAX, u32::MAX - 1),
    ] {
        let mut mem = CpuExecMemory::new();
        mem.set_bytes(0, vec![0u8; 8]);
        let mut params = CpuExecParams::default();
        params.u32_params.insert(0, n);
        params.u32_params.insert(1, d);
        cpu64.execute(&mut mem, &params).unwrap();
        let got = u64::from_le_bytes(mem.bytes(0).unwrap()[0..8].try_into().unwrap());
        assert_eq!(got, u64::from(n).div_ceil(u64::from(d)), "u64 ceildiv({n}, {d})");
    }
    let ptx64 = PtxEmitter::new(PtxArch::Sm120, "ceildiv_u64_ptx", ctx64.direct_launch_abi());
    let env_ptx64 = LowerEnv::new(&ctx64);
    let _ = eval_sym_expr_u64(&ptx64, &expr64, &env_ptx64).expect("ptx u64 CeilDiv");
    let ptx64_src = ptx64.finish();
    assert!(
        ptx64_src.contains("setp.ne.u64") && ptx64_src.contains("div.u64"),
        "u64 CeilDiv must emit overflow-free `x != 0 ? (x - 1) / y + 1 : 0`, got:\n{ptx64_src}"
    );
}

/// AS-38 witness: MRW register forwarding between same-domain `PairedHalfTile`
/// epilogues must preserve exact `TypedVal::I32` values (including distinct nonzero
/// signed values in BOTH halves of a `PairedHalfTile` AND a partial final tile),
/// achieving bit-exact CPU oracle parity.
#[test]
fn as38_mrw_register_forwarding_preserves_i32_paired_half_tile_and_partial_tile() {
    use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_loop_ir::{ControlScopeId, PureBinaryOp, WorkDomainId};
    use seismic_schedule::{
        AccessMode, CodeWordSchedule, ExecutionMapping, MultiRowWarpMapping, ScratchTier,
        ScratchValueKey, ValueReplicationScope, WarpRowLayout,
    };

    let t_tmp = TensorId(0);
    let t_out = TensorId(1);
    let row_ax = AxisId(0);
    let col_ax = AxisId(1);
    let scope0 = ControlScopeId(0);

    // Epilogue 1: tmp[row, col] = (row as i32) * 100 + (col as i32) * 7 - 50
    // Produces distinct nonzero signed i32 values in BOTH halves of every
    // `PairedHalfTile { half_tile: 8 }` warp (e.g. col=0 -> -50, col=8 -> +6).
    let row_i32 = PureExpr::Cast {
        arg: Box::new(PureExpr::Axis(row_ax)),
        from: DType::U32,
        to: DType::I32,
    };
    let col_i32 = PureExpr::Cast {
        arg: Box::new(PureExpr::Axis(col_ax)),
        from: DType::U32,
        to: DType::I32,
    };
    let tmp_val_expr = PureExpr::Binary {
        op: PureBinaryOp::Sub,
        dtype: DType::I32,
        lhs: Box::new(PureExpr::Binary {
            op: PureBinaryOp::Add,
            dtype: DType::I32,
            lhs: Box::new(PureExpr::Binary {
                op: PureBinaryOp::Mul,
                dtype: DType::I32,
                lhs: Box::new(row_i32),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(100))),
            }),
            rhs: Box::new(PureExpr::Binary {
                op: PureBinaryOp::Mul,
                dtype: DType::I32,
                lhs: Box::new(col_i32),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(7))),
            }),
        }),
        rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(50))),
    };
    let s1_store = StmtId(1);
    let stmt1 = Stmt::Store {
        scope: scope0,
        tensor: t_tmp,
        indices: vec![PureExpr::Axis(row_ax), PureExpr::Axis(col_ax)],
        value: tmp_val_expr,
    };

    // Epilogue 2: v = tmp[row, col]; out[row, col] = v * 3 + 11
    let s2_load = StmtId(2);
    let s2_store = StmtId(3);
    let v_loaded = ValId(10);
    let stmt2_load = Stmt::Load {
        scope: scope0,
        dst: v_loaded,
        tensor: t_tmp,
        indices: vec![PureExpr::Axis(row_ax), PureExpr::Axis(col_ax)],
        dtype: DType::I32,
        component: None,
    };
    let stmt2_store = Stmt::Store {
        scope: scope0,
        tensor: t_out,
        indices: vec![PureExpr::Axis(row_ax), PureExpr::Axis(col_ax)],
        value: PureExpr::Binary {
            op: PureBinaryOp::Add,
            dtype: DType::I32,
            lhs: Box::new(PureExpr::Binary {
                op: PureBinaryOp::Mul,
                dtype: DType::I32,
                lhs: Box::new(PureExpr::Val(v_loaded)),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(3))),
            }),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(11))),
        },
    };

    // Test BOTH a full 16-column tile (`N = 16`) AND a partial final tile (`N = 19`).
    for &(m_dim, n_dim) in &[(2u32, 16u32), (2u32, 19u32)] {
        let tile_n = 16u32;
        let rows_per_warp = 4u32;
        let subgroup_size = 32u32;
        let num_warps = tile_n / rows_per_warp;
        let block_x = num_warps * subgroup_size; // 128 threads = 4 warps
        let grid_x = n_dim.div_ceil(tile_n);

        let mapping = MultiRowWarpMapping {
            tile_n,
            rows_per_warp,
            subgroup_size,
            logical_n: SymExpr::Const(i64::from(n_dim)),
            logical_m: SymExpr::Const(i64::from(m_dim)),
            tile_m: 1,
            code_word_schedule: CodeWordSchedule::FullSubblockPreload,
            access_mode: AccessMode::Default,
            row_layout: WarpRowLayout::PairedHalfTile { half_tile: 8 },
            segments: Vec::new(),
        };

        let n1 = ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            mapping: ExecutionMapping::GpuSimt {
                cta_axes: [0, 1, 2],
                warp_axis: 0,
                lane_axis: 1,
            },
            kind: ScheduledNodeKind::ExactOrderedParallelOut {
                stmts: vec![s1_store],
                parallel_output_axes: vec![0, 1],
            },
            outputs: vec![],
        };
        let n2 = ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            mapping: ExecutionMapping::GpuSimt {
                cta_axes: [0, 1, 2],
                warp_axis: 0,
                lane_axis: 1,
            },
            kind: ScheduledNodeKind::ExactOrderedParallelOut {
                stmts: vec![s2_load, s2_store],
                parallel_output_axes: vec![0, 1],
            },
            outputs: vec![],
        };

        let mut ctx = LoweringContext::default();
        ctx.index = std::mem::take(&mut ctx.index).into_builder().source_stmt(s1_store, stmt1.clone()).build();
        ctx.index = std::mem::take(&mut ctx.index).into_builder().source_stmt(s2_load, stmt2_load.clone()).build();
        ctx.index = std::mem::take(&mut ctx.index).into_builder().source_stmt(s2_store, stmt2_store.clone()).build();
        ctx.abi.tensor_dtypes.insert(t_tmp, DType::I32);
        ctx.abi.tensor_dtypes.insert(t_out, DType::I32);
        ctx.abi.tensor_elem_bytes.insert(t_tmp, 4);
        ctx.abi.tensor_elem_bytes.insert(t_out, 4);
        ctx.abi.tensor_ordinals.insert(t_out, 0);
        ctx.abi.tensor_strides.insert(
            t_out,
            vec![SymExpr::Const(i64::from(n_dim)), SymExpr::Const(1)],
        );
        ctx.abi.tensor_strides.insert(
            t_tmp,
            vec![SymExpr::Const(i64::from(n_dim)), SymExpr::Const(1)],
        );
        ctx.index = std::mem::take(&mut ctx.index)
            .into_builder()
            .axis_bound(row_ax, (SymExpr::Const(0), SymExpr::Const(i64::from(m_dim))))
            .axis_bound(col_ax, (SymExpr::Const(0), SymExpr::Const(i64::from(n_dim))))
            .build();
        ctx.abi.n_extent = Some(n_dim);
        ctx.abi.block_dim_x = Some(block_x);

        let key = ScratchValueKey::Tensor(t_tmp);
        let mut allocations = HashMap::new();
        allocations.insert(
            key,
            super::test_device::make_val_alloc(
                key,
                0,
                Some(ScratchTier::Registers),
                None,
                None,
                ValueReplicationScope::Cta,
            ),
        );
        let dag_plan = super::test_device::make_dag_plan(allocations, HashMap::new(), vec![0]);
        ctx = ctx.with_dag_scratch_plan(0, None, dag_plan);

        let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, format!("as38_i32_mrw_{m_dim}x{n_dim}"));
        let env = LowerEnv::with_block_dim_x(&ctx, Some(block_x));
        {
            let mut s = env.state.borrow_mut();
            s.contract_consumer_grid = true;
            s.multi_row_warp_mapping = Some(mapping);
        }
        lower_scheduled_node(&cpu, &n1, &env).expect("lower epilogue 1");
        lower_scheduled_node(&cpu, &n2, &env).expect("lower epilogue 2");

        // Allocate output buffer with a sentinel guard past `m_dim * n_dim` to verify
        // partial-tile OOB lanes never write out of bounds.
        let total_elems = (m_dim * n_dim) as usize;
        let sentinel: i32 = 0x5A5A_1234;
        let mut out_init = Vec::with_capacity((total_elems + 8) * 4);
        for _ in 0..(total_elems + 8) {
            out_init.extend_from_slice(&sentinel.to_le_bytes());
        }
        let mut mem = CpuExecMemory::new();
        mem.set_bytes(0, out_init);
        for cy in 0..m_dim {
            for cx in 0..grid_x {
                for warp in 0..num_warps {
                    let params = CpuExecParams {
                        ctaid: [cx, cy, 0],
                        tid_base: warp * subgroup_size,
                        ..Default::default()
                    };
                    cpu.execute(&mut mem, &params).expect("exec warp");
                }
            }
        }

        let out_bytes = mem.bytes(0).unwrap();
        let got: Vec<i32> = out_bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for r in 0..m_dim {
            for c in 0..n_dim {
                let idx = (r * n_dim + c) as usize;
                let tmp = (r as i32) * 100 + (c as i32) * 7 - 50;
                let want = tmp * 3 + 11;
                assert_eq!(
                    got[idx], want,
                    "AS-38 bit-exact i32 MRW forwarding mismatch at M={m_dim} N={n_dim} ({r}, {c})"
                );
            }
        }
        for pad in 0..8 {
            assert_eq!(
                got[total_elems + pad], sentinel,
                "AS-38 partial-tile OOB sentinel clobbered at M={m_dim} N={n_dim} pad={pad}"
            );
        }
    }
}

#[test]
fn scalar_decoded_dense_bf16_contract_uses_2d_cta_coords_and_bf16_loads() {
    use crate::spirv::{SpirvEmitter, SpirvTarget};
    use crate::{KernelMeta, PdlPolicy};
    use seismic_operand::{DecodePlacement, ExecutableOperandRecipe, OperandFormat, OperandView};
    use seismic_schedule::{
        ExecutionMapping, ResultEdge, ScheduledGraph, ScheduledNode, ScheduledNodeKind,
        ValueResidency,
    };

    let bf16_fmt = OperandFormat::dense(
        seismic_lang::registry::representation("bf16").expect("bf16 rep"),
        DType::BF16,
    );
    let bf16_recipe = ExecutableOperandRecipe::try_new(
        bf16_fmt,
        OperandView::ScalarDecoded(DType::BF16),
        None,
        DecodePlacement::InRegister,
        None,
        None,
        vec![],
        false,
    )
    .expect("valid ScalarDecoded(BF16) dense recipe");

    let graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![StmtId(0)],
                recipes: vec![
                    (TensorId(0), bf16_recipe.clone()),
                    (TensorId(1), bf16_recipe),
                ],
                tile_m: 1,
                tile_n: 1,
                tile_k: 128,
                stages: 1,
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
    };

    let mut ctx = LoweringContext::default();
    ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
    ctx.abi.tensor_ordinals.insert(TensorId(1), 1);
    ctx.abi.tensor_ordinals.insert(TensorId(2), 2);
    ctx.abi.tensor_dtypes.insert(TensorId(0), DType::BF16);
    ctx.abi.tensor_dtypes.insert(TensorId(1), DType::BF16);
    ctx.abi.tensor_dtypes.insert(TensorId(2), DType::F32);
    ctx.abi.tensor_extents
        .insert(TensorId(0), vec![SymExpr::Const(4), SymExpr::Const(128)]);
    ctx.abi.tensor_extents
        .insert(TensorId(1), vec![SymExpr::Const(256), SymExpr::Const(128)]);
    ctx.abi.tensor_extents
        .insert(TensorId(2), vec![SymExpr::Const(4), SymExpr::Const(256)]);
    ctx.abi.block_dim_x = Some(32);

    let meta = KernelMeta {
        block_threads: 32,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
        max_smem_bytes: 0,
        pdl_policy: PdlPolicy::disabled(),
    };

    let ptx_emitter = PtxEmitter::new(PtxArch::Sm86, "bf16_scalar_decoded_gemv", ctx.direct_launch_abi());
    ptx_emitter.set_kernel_meta(meta);
    lower_scheduled_graph(&ptx_emitter, &graph, &ctx)
        .expect("ScalarDecoded dense BF16 contract must lower cleanly to PTX");
    let ptx = ptx_emitter.finish();
    assert!(
        ptx.contains("%ctaid.x") && ptx.contains("%ctaid.y"),
        "ScalarDecoded dense BF16 contract must index both ctaid.x (N) and ctaid.y (M):\n{ptx}"
    );
    assert!(
        ptx.contains("ld.global.u16"),
        "ScalarDecoded dense BF16 contract must load u16 BF16 elements (not f32):\n{ptx}"
    );
    assert!(
        !ptx.contains("ld.global.f32"),
        "ScalarDecoded dense BF16 contract must not misread BF16 operands as f32:\n{ptx}"
    );
    assert!(
        ptx.contains("shfl.sync.bfly"),
        "ScalarDecoded dense BF16 contract must perform CTA subgroup reduction:\n{ptx}"
    );

    let spv_emitter = SpirvEmitter::new(SpirvTarget::vulkan_1_3(), "bf16_scalar_decoded_gemv", ctx.direct_launch_abi());
    spv_emitter.set_kernel_meta(meta);
    lower_scheduled_graph(&spv_emitter, &graph, &ctx)
        .expect("ScalarDecoded dense BF16 contract must lower cleanly to SPIR-V");
    let spv = spv_emitter.finish();
    assert!(
        !spv.words.is_empty(),
        "SPIR-V module for ScalarDecoded dense BF16 contract must be non-empty"
    );
}

#[test]
fn as54_branch_const_fold_rem_euclid_and_narrowing_cast_and_slab_cache_invalidation() {
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_loop_ir::{PureBinaryOp, PureExpr, Stmt, ValId};

    let mut ctx = LoweringContext::default();
    let rem_val = ValId(1);
    ctx.index = std::mem::take(&mut ctx.index).into_builder().val_def(
        rem_val,
        Stmt::DivRem {
            dst: rem_val,
            is_rem: true,
            lhs: PureExpr::Const(ReferenceScalar::I32(-3)),
            rhs: PureExpr::Const(ReferenceScalar::I32(2)),
            dtype: DType::I32,
        },
    ).build();
    let env = LowerEnv::<PtxEmitter>::new(&ctx);

    // 1. AS-54b Witness 1: `(-3 rem 2) == 1` must fold to `Some(true)` (Euclidean rem).
    let rem_eq_1 = PureExpr::Binary {
        op: PureBinaryOp::Eq,
        lhs: Box::new(PureExpr::Val(rem_val)),
        rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(1))),
        dtype: DType::Bool,
    };
    assert_eq!(
        expr::try_eval_const_bool(&rem_eq_1, &env, 16),
        Some(true),
        "AS-54: (-3 rem 2) == 1 must evaluate to true under Euclidean remainder"
    );

    // 2. AS-54b Witness 2: `u32(1u64 << 32) == 0` must fold to `Some(true)` (narrowing cast).
    let shl_1_32 = PureExpr::Binary {
        op: PureBinaryOp::Shl,
        lhs: Box::new(PureExpr::Const(ReferenceScalar::U64(1))),
        rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(32))),
        dtype: DType::U64,
    };
    let narrow_cast = PureExpr::Cast {
        arg: Box::new(shl_1_32),
        from: DType::U64,
        to: DType::U32,
    };
    let cast_eq_0 = PureExpr::Binary {
        op: PureBinaryOp::Eq,
        lhs: Box::new(narrow_cast),
        rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(0))),
        dtype: DType::Bool,
    };
    assert_eq!(
        expr::try_eval_const_bool(&cast_eq_0, &env, 16),
        Some(true),
        "AS-54: u32(1u64 << 32) == 0 must evaluate to true"
    );

    // 3. AS-54c Witness: rebinding an axis must invalidate `slab_row_cache` entries
    //    keyed by that axis (and any Val derived from it).
    let emitter = PtxEmitter::new(PtxArch::Sm86, "as54_slab_cache", crate::DirectLaunchAbi::new(16, 16));
    let ax = AxisId(7);
    let other_ax = AxisId(8);
    let derived_val = ValId(9);
    let tid = TensorId(0);
    let base_a = emitter.const_u64(0x1000);
    let row_a = emitter.const_u32(1);
    {
        let mut st = env.state.borrow_mut();
        st.slab_row_cache
            .insert((tid, SlabRowKey::Axis(ax)), (base_a, row_a));
        st.slab_row_cache
            .insert((tid, SlabRowKey::Axis(other_ax)), (base_a, row_a));
        st.slab_row_cache
            .insert((tid, SlabRowKey::Val(derived_val)), (base_a, row_a));
    }
    env.insert_axis(ax, emitter.const_u32(2));
    {
        let st = env.state.borrow();
        assert!(
            !st.slab_row_cache.contains_key(&(tid, SlabRowKey::Axis(ax))),
            "AS-54: rebinding axis must evict Axis(ax) from slab_row_cache"
        );
        assert!(
            !st.slab_row_cache
                .contains_key(&(tid, SlabRowKey::Val(derived_val))),
            "AS-54: rebinding axis must evict Val entries from slab_row_cache"
        );
        assert!(
            st.slab_row_cache
                .contains_key(&(tid, SlabRowKey::Axis(other_ax))),
            "unrelated Axis(other_ax) may stay cached"
        );
    }
}

/// AS-66 witness: `AxisBinding::CtaLinearized` on an axis with non-zero `start`
/// (`5..7`) must emit `5` and `6` (not `0` and `1`) and pass the `5..7` guard.
#[test]
fn as66_cta_linearized_nonzero_start_emits_shifted_coords() {
    use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_loop_ir::{
        AxisId, ControlScopeId, PureBinaryOp, PureExpr, Stmt, StmtId, SymExpr, TensorId, ValId,
    };
    use seismic_schedule::{
        AxisBinding, ExecutionMapping, GpuAxisDim, ScheduledNode, ScheduledNodeKind,
    };

    let ax = AxisId(0);
    let out_tid = TensorId(0);
    let mut ctx = LoweringContext::default();
    ctx.abi.tensor_ordinals.insert(out_tid, 0);
    ctx.abi.tensor_dtypes.insert(out_tid, DType::U32);
    ctx.abi.tensor_elem_bytes.insert(out_tid, 4);
    ctx.abi.tensor_extents.insert(out_tid, vec![SymExpr::Const(2)]);
    ctx.abi.tensor_strides.insert(out_tid, vec![SymExpr::Const(1)]);
    ctx.index = std::mem::take(&mut ctx.index)
        .into_builder()
        .axis_bound(ax, (SymExpr::Const(5), SymExpr::Const(7)))
        .build();

    let let_sid = StmtId(0);
    let store_sid = StmtId(1);
    ctx.index = std::mem::take(&mut ctx.index).into_builder().source_stmt(
        let_sid,
        Stmt::Let {
            dst: ValId(0),
            dtype: DType::U32,
            expr: PureExpr::Binary {
                op: PureBinaryOp::Sub,
                lhs: Box::new(PureExpr::Axis(ax)),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(5))),
                dtype: DType::U32,
            },
        },
    ).build();
    ctx.index = std::mem::take(&mut ctx.index).into_builder().source_stmt(
        store_sid,
        Stmt::Store {
            scope: ControlScopeId(0),
            tensor: out_tid,
            indices: vec![PureExpr::Val(ValId(0))],
            value: PureExpr::Axis(ax),
        },
    ).build();

    let node = ScheduledNode {
        kind: ScheduledNodeKind::ExactOrderedParallelOut {
            stmts: vec![let_sid, store_sid],
            parallel_output_axes: vec![ax.0],
        },
        work_domains: Vec::new(),
        mapping: ExecutionMapping::GpuSimt {
            cta_axes: [0, 1, 2],
            warp_axis: 0,
            lane_axis: 1,
        },
        outputs: Vec::new(),
    };
    let coord_bindings = vec![(
        ax,
        AxisBinding::CtaLinearized {
            dim: GpuAxisDim::X,
            stride: SymExpr::Const(1),
            extent: SymExpr::Const(2),
            start: SymExpr::Const(5),
            step: SymExpr::Const(1),
            is_outermost: true,
        },
    )];

    let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "as66_linearized_start");
    let env = LowerEnv::new(&ctx);
    lower_exact_ordered_parallel_out(
        &cpu,
        &node,
        &[let_sid, store_sid],
        &[ax.0],
        &coord_bindings,
        &env,
    )
    .expect("lower as66_linearized_start");
    let mut mem = CpuExecMemory::new();
    mem.set_bytes(0, vec![0u8; 8]);
    for cta_x in 0..2u32 {
        let mut params = CpuExecParams::default();
        params.ctaid = [cta_x, 0, 0];
        cpu.execute(&mut mem, &params)
            .expect("execute as66_linearized_start");
    }
    let out = mem.bytes(0).unwrap();
    let got0 = u32::from_le_bytes(out[0..4].try_into().unwrap());
    let got1 = u32::from_le_bytes(out[4..8].try_into().unwrap());
    assert_eq!(
        (got0, got1),
        (5, 6),
        "AS-66: linearized axis 5..7 must emit 5 and 6 (not 0 and 1)"
    );
}

/// AS-66r witness: `AxisBinding::CtaLinearized` carrying `(start=5, step=2, extent=2)`
/// for `5..9 step 2` must emit `5` and `7` (NOT `5` and `6`).
#[test]
fn as66r_cta_linearized_strided_loop_emits_5_and_7() {
    use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_loop_ir::{
        AxisId, ControlScopeId, PureBinaryOp, PureExpr, Stmt, StmtId, SymExpr, TensorId, ValId,
    };
    use seismic_schedule::{
        AxisBinding, ExecutionMapping, GpuAxisDim, ScheduledNode, ScheduledNodeKind,
    };

    let ax = AxisId(0);
    let out_tid = TensorId(0);
    let mut ctx = LoweringContext::default();
    ctx.abi.tensor_ordinals.insert(out_tid, 0);
    ctx.abi.tensor_dtypes.insert(out_tid, DType::U32);
    ctx.abi.tensor_elem_bytes.insert(out_tid, 4);
    ctx.abi.tensor_extents.insert(out_tid, vec![SymExpr::Const(2)]);
    ctx.abi.tensor_strides.insert(out_tid, vec![SymExpr::Const(1)]);
    ctx.index = std::mem::take(&mut ctx.index)
        .into_builder()
        .axis_bound(ax, (SymExpr::Const(5), SymExpr::Const(9)))
        .build();

    let sub_sid = StmtId(0);
    let div_sid = StmtId(1);
    let store_sid = StmtId(2);
    ctx.index = std::mem::take(&mut ctx.index).into_builder().source_stmt(
        sub_sid,
        Stmt::Let {
            dst: ValId(0),
            dtype: DType::U32,
            expr: PureExpr::Binary {
                op: PureBinaryOp::Sub,
                lhs: Box::new(PureExpr::Axis(ax)),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(5))),
                dtype: DType::U32,
            },
        },
    ).build();
    ctx.index = std::mem::take(&mut ctx.index).into_builder().source_stmt(
        div_sid,
        Stmt::DivRem {
            dst: ValId(1),
            is_rem: false,
            lhs: PureExpr::Val(ValId(0)),
            rhs: PureExpr::Const(ReferenceScalar::U32(2)),
            dtype: DType::U32,
        },
    ).build();
    ctx.index = std::mem::take(&mut ctx.index).into_builder().source_stmt(
        store_sid,
        Stmt::Store {
            scope: ControlScopeId(0),
            tensor: out_tid,
            indices: vec![PureExpr::Val(ValId(1))],
            value: PureExpr::Axis(ax),
        },
    ).build();

    let node = ScheduledNode {
        kind: ScheduledNodeKind::ExactOrderedParallelOut {
            stmts: vec![sub_sid, div_sid, store_sid],
            parallel_output_axes: vec![ax.0],
        },
        work_domains: Vec::new(),
        mapping: ExecutionMapping::GpuSimt {
            cta_axes: [0, 1, 2],
            warp_axis: 0,
            lane_axis: 1,
        },
        outputs: Vec::new(),
    };
    let coord_bindings = vec![(
        ax,
        AxisBinding::CtaLinearized {
            dim: GpuAxisDim::X,
            stride: SymExpr::Const(1),
            extent: SymExpr::Const(2),
            start: SymExpr::Const(5),
            step: SymExpr::Const(2),
            is_outermost: true,
        },
    )];

    let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "as66r_linearized_strided");
    let env = LowerEnv::new(&ctx);
    lower_exact_ordered_parallel_out(
        &cpu,
        &node,
        &[sub_sid, div_sid, store_sid],
        &[ax.0],
        &coord_bindings,
        &env,
    )
    .expect("lower as66r_linearized_strided");
    let mut mem = CpuExecMemory::new();
    mem.set_bytes(0, vec![0u8; 8]);
    for cta_x in 0..2u32 {
        let mut params = CpuExecParams::default();
        params.ctaid = [cta_x, 0, 0];
        cpu.execute(&mut mem, &params)
            .expect("execute as66r_linearized_strided");
    }
    let out = mem.bytes(0).unwrap();
    let got0 = u32::from_le_bytes(out[0..4].try_into().unwrap());
    let got1 = u32::from_le_bytes(out[4..8].try_into().unwrap());
    assert_eq!(
        (got0, got1),
        (5, 7),
        "AS-66r: linearized strided axis 5..9 step 2 must emit 5 and 7 (not 5 and 6)"
    );
}

/// me68uy witness (2): native identity repack on batched row-sliced packed tensor
/// `x[2, 4, 64] -> dst[2, 1, 64]` copying `x[:, 1:2, :]` must compute independent
/// physical batch strides for `src` (272 B) and `dst` (68 B).
#[test]
fn me68uy_packed_identity_repack_independent_src_dst_batch_strides() {
    use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    use seismic_lang::registry::representation;
    use seismic_loop_ir::{
        PrecisionContract, AxisId, Block, ControlScopeId, LoopProgram, PhysicalView, PureExpr,
        RegionParam, RegionValue, RepackOp, Stmt, StmtId, StorageAccess, StorageId, SymExpr,
        TensorDecl, TensorId, TensorRole, WorkDomainId, WorkDomainKind, WorkDomainRecord,
        WorkDomainStatus,
    };
    use seismic_schedule::{
        ExecutionMapping, ScheduledGraph, ScheduledNode, ScheduledNodeKind,
    };

    let repr = representation("nvfp4g16").expect("nvfp4g16 representation");
    let src_tid = TensorId(0);
    let dst_tid = TensorId(1);
    // nvfp4g16: 64 elements = 4 groups of 16, each packet = 9 bytes -> 1 row = 36 bytes?
    // Wait: compute exact row stride from PhysicalAddressPlan so test is layout-exact.
    let info = seismic_lang::registry::representation_info(repr);
    let plan = seismic_operand::PhysicalAddressPlan::from_representation_kind(&info.kind)
        .expect("plan")
        .simplify_for_const_k(64);
    let view = plan
        .bind(seismic_operand::BoundViewOrigin::Contiguous { byte_offset: 0 })
        .expect("view");
    let row_bytes = match view
        .row_stride_bytes(seismic_operand::AddrExpr64::Const(64))
        .simplify()
    {
        seismic_operand::AddrExpr64::Const(v) => v as usize,
        other => panic!("expected const row_stride_bytes, got {other:?}"),
    };
    let src_batch_bytes = match view
        .batch_stride_bytes(
            seismic_operand::AddrExpr64::Const(4),
            seismic_operand::AddrExpr64::Const(64),
        )
        .simplify()
    {
        seismic_operand::AddrExpr64::Const(v) => v as usize,
        other => panic!("expected const src batch_stride_bytes, got {other:?}"),
    };
    let dst_batch_bytes = match view
        .batch_stride_bytes(
            seismic_operand::AddrExpr64::Const(1),
            seismic_operand::AddrExpr64::Const(64),
        )
        .simplify()
    {
        seismic_operand::AddrExpr64::Const(v) => v as usize,
        other => panic!("expected const dst batch_stride_bytes, got {other:?}"),
    };
    assert_ne!(
        src_batch_bytes, dst_batch_bytes,
        "test requires distinct src ({src_batch_bytes}) and dst ({dst_batch_bytes}) physical batch strides"
    );

    // Loop: for b in 0..2, for k_unit in 0..4: Repack(Identity) src[b, 0, k_unit] (+ row_bytes) -> dst[b, 0, k_unit]
    let b_ax = AxisId(0);
    let k_ax = AxisId(1);
    let repack_stmt = Stmt::Repack {
        scope: ControlScopeId(2),
        src: src_tid,
        dst: dst_tid,
        op: RepackOp::Identity(repr),
        src_batch_indices: vec![PureExpr::Axis(b_ax)],
        src_byte_offset: Some(PureExpr::Const(
            seismic_lang::reference_math::ReferenceScalar::U64(row_bytes as u64),
        )),
        dst_batch_indices: vec![PureExpr::Axis(b_ax)],
        row_unit: Some(PureExpr::Const(
            seismic_lang::reference_math::ReferenceScalar::U32(0),
        )),
        k_unit: PureExpr::Axis(k_ax),
    };
    let k_units = match &info.kind {
        seismic_lang::registry::RepresentationKind::Packed(pl) => row_bytes / (pl.packet_size as usize),
        seismic_lang::registry::RepresentationKind::External(el) => row_bytes / (el.packet_size as usize),
        seismic_lang::registry::RepresentationKind::PackedRows(_) => row_bytes / 16,
        _ => panic!("unexpected repr kind"),
    };
    let inner_for = Stmt::For {
        domain: WorkDomainId(2),
        axis: k_ax,
        start: SymExpr::Const(0),
        end: SymExpr::Const(k_units as i64),
        step: SymExpr::Const(1),
        parallel: true,
        carries: vec![],
        body: Block {
            scope: ControlScopeId(2),
            domain: WorkDomainId(2),
            params: vec![],
            stmts: vec![(StmtId(2), repack_stmt)],
            yields: vec![],
            local_scratches: Vec::new(),
        },
    };
    let outer_for = Stmt::For {
        domain: WorkDomainId(1),
        axis: b_ax,
        start: SymExpr::Const(0),
        end: SymExpr::Const(2),
        step: SymExpr::Const(1),
        parallel: true,
        carries: vec![],
        body: Block {
            scope: ControlScopeId(1),
            domain: WorkDomainId(1),
            params: vec![],
            stmts: vec![(StmtId(1), inner_for)],
            yields: vec![],
            local_scratches: Vec::new(),
        },
    };
    let prog = LoopProgram {
        source_hash: 0x68_02,
        precision: PrecisionContract::default_fidelity_margin(),
        params: vec![RegionParam::Tensor(src_tid), RegionParam::Tensor(dst_tid)],
        tensors: vec![
            TensorDecl {
                id: src_tid,
                role: TensorRole::Input,
                view: PhysicalView {
                    storage: StorageId(0),
                    repr,
                    decoded_dtype: DType::F32,
                    extents: vec![SymExpr::Const(2), SymExpr::Const(4), SymExpr::Const(64)],
                    strides: vec![SymExpr::Const(256), SymExpr::Const(64), SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 0,
                    access: StorageAccess::DeviceRead,
                    slab: None,
                },
            },
            TensorDecl {
                id: dst_tid,
                role: TensorRole::Output,
                view: PhysicalView {
                    storage: StorageId(1),
                    repr,
                    decoded_dtype: DType::F32,
                    extents: vec![SymExpr::Const(2), SymExpr::Const(1), SymExpr::Const(64)],
                    strides: vec![SymExpr::Const(64), SymExpr::Const(64), SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 0,
                    access: StorageAccess::DeviceReadWrite,
                    slab: None,
                },
            },
        ],
        work_domains: vec![
            WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(1),
                kind: WorkDomainKind::Parallel,
                has_observable_side_effect: true,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(2),
                kind: WorkDomainKind::Parallel,
                has_observable_side_effect: true,
                status: WorkDomainStatus::Unassigned,
            },
        ],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(StmtId(0), outer_for)],
            yields: vec![],
            local_scratches: Vec::new(),
        },
        result: RegionValue::Tuple(vec![]),
        use_edges: vec![],
    };

    let graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(1), WorkDomainId(2)],
            kind: ScheduledNodeKind::ExactOrderedParallelOut {
                stmts: vec![StmtId(0)],
                parallel_output_axes: vec![0],
            },
            mapping: ExecutionMapping::GpuSimt {
                cta_axes: [0, 1, 2],
                warp_axis: 0,
                lane_axis: 1,
            },
            outputs: vec![],
        }],
    };
    let mut ctx = LoweringContext::default().with_program(&prog);
    ctx.abi.tensor_ordinals.insert(src_tid, 0);
    ctx.abi.tensor_ordinals.insert(dst_tid, 1);
    ctx.abi.block_dim_x = Some(1);

    let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "batched_slice_repack");
    lower_scheduled_graph(&cpu, &graph, &ctx)
        .expect("batched slice identity repack must lower cleanly");

    let src_bytes: Vec<u8> = (0..(2 * src_batch_bytes))
        .map(|i| ((i * 37 + 11) % 251) as u8)
        .collect();
    let mut mem = CpuExecMemory::new();
    mem.set_bytes(0, src_bytes.clone());
    mem.set_bytes(1, vec![0u8; 2 * dst_batch_bytes]);

    for b in 0..2u32 {
        let mut params = CpuExecParams::default();
        params.ctaid = [b, 0, 0];
        cpu.execute(&mut mem, &params).unwrap();
    }

    let got = mem.bytes(1).unwrap();
    assert_eq!(
        &got[0..dst_batch_bytes],
        &src_bytes[row_bytes..row_bytes + dst_batch_bytes],
        "batch 0 must copy src[0, 1, :] into dst[0, 0, :]"
    );
    assert_eq!(
        &got[dst_batch_bytes..2 * dst_batch_bytes],
        &src_bytes[src_batch_bytes + row_bytes..src_batch_bytes + row_bytes + dst_batch_bytes],
        "batch 1 must copy src[1, 1, :] into dst[1, 0, :] using independent dst batch stride"
    );
}

/// AS-66r witness: promoted 2D lowering must bind `ax0` before resolving `ax1`'s
/// dependent `start` (`i = 0..2, j = i..i+65536`), and `eval_cta_linearized_coord`
/// / `eval_cta_direct_coord` must fail closed on out-of-scope starts instead of
/// silently dropping them.
#[test]
fn as66r_dependent_promoted_loop_start_binds_outer_axis_and_fails_closed() {
    use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    use seismic_loop_ir::{
        PrecisionContract, AxisId, Block, ControlScopeId, LoopProgram, PhysicalView, PureExpr,
        RegionParam, RegionValue, Stmt, StmtId, StorageAccess, StorageId, SymExpr, TensorDecl,
        TensorId, TensorRole, WorkDomainId, WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
    };
    use seismic_schedule::{
        AxisBinding, DispatchGrid, ExecutionMapping, GpuAxisDim, PlanBuilder, PlanOptimality,
        ResourceBudget, RootExecutionMode, ScheduledCoordinateMap, ScheduledGraph, ScheduledNode,
        ScheduledNodeKind, StepNode, };

    let u32_repr = seismic_lang::registry::dense(DType::U32);
    let out_tid = TensorId(0);
    let ax_i = AxisId(0);
    let ax_j = AxisId(1);

    // Body writes `out[i] = j` (we'll run a single CTA with i=1, ordinal_j=65535 -> j=65536).
    let store = Stmt::Store {
        scope: ControlScopeId(2),
        tensor: out_tid,
        indices: vec![PureExpr::Axis(ax_i)],
        value: PureExpr::Axis(ax_j),
    };
    let inner_for = Stmt::For {
        domain: WorkDomainId(2),
        axis: ax_j,
        start: SymExpr::Axis(ax_i),
        end: SymExpr::Add(Box::new(SymExpr::Axis(ax_i)), Box::new(SymExpr::Const(65536))),
        step: SymExpr::Const(1),
        parallel: true,
        carries: vec![],
        body: Block {
            scope: ControlScopeId(2),
            domain: WorkDomainId(2),
            params: vec![],
            stmts: vec![(StmtId(2), store)],
            yields: vec![],
            local_scratches: Vec::new(),
        },
    };
    let outer_for = Stmt::For {
        domain: WorkDomainId(1),
        axis: ax_i,
        start: SymExpr::Const(0),
        end: SymExpr::Const(2),
        step: SymExpr::Const(1),
        parallel: true,
        carries: vec![],
        body: Block {
            scope: ControlScopeId(1),
            domain: WorkDomainId(1),
            params: vec![],
            stmts: vec![(StmtId(1), inner_for)],
            yields: vec![],
            local_scratches: Vec::new(),
        },
    };
    let prog = LoopProgram {
        source_hash: 0x66_01,
        precision: PrecisionContract::default_fidelity_margin(),
        params: vec![RegionParam::Tensor(out_tid)],
        tensors: vec![TensorDecl {
            id: out_tid,
            role: TensorRole::Output,
            view: PhysicalView {
                storage: StorageId(0),
                repr: u32_repr,
                decoded_dtype: DType::U32,
                extents: vec![SymExpr::Const(2)],
                strides: vec![SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access: StorageAccess::DeviceReadWrite,
                slab: None,
            },
        }],
        work_domains: vec![
            WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(1),
                kind: WorkDomainKind::Parallel,
                has_observable_side_effect: true,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(2),
                kind: WorkDomainKind::Parallel,
                has_observable_side_effect: true,
                status: WorkDomainStatus::Unassigned,
            },
        ],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(StmtId(0), outer_for)],
            yields: vec![],
            local_scratches: Vec::new(),
        },
        result: RegionValue::Tuple(vec![]),
        use_edges: vec![],
    };

    let make_kernel = |j_start: SymExpr| {
        let graph = ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0), WorkDomainId(1), WorkDomainId(2)],
                kind: ScheduledNodeKind::ExactOrderedParallelOut {
                    stmts: vec![StmtId(2)],
                    parallel_output_axes: vec![0, 1],
                },
                mapping: ExecutionMapping::GpuSimt {
                    cta_axes: [0, 1, 2],
                    warp_axis: 0,
                    lane_axis: 1,
                },
                outputs: vec![],
            }],
        };
        let target = super::test_device::TestDeviceBuilder::vulkan_rdna3().with_num_sms(16).with_max_threads(32).with_max_ctas_per_sm(1).with_smem(32 * 1024, 32 * 1024).with_subgroup_range(32, 32).with_host_poll(false).build();
        let mut pb = PlanBuilder::new(&prog, target);
        pb.push_kernel_with_coordinate_map(
            graph,
            DispatchGrid::Direct([SymExpr::Const(131072), SymExpr::Const(1), SymExpr::Const(1)]),
            [32, 1, 1],
            ResourceBudget {
                smem_bytes: 0,
                regs_per_thread: 16,
                min_ctas_per_sm: 1,
                required_subgroup_size: Some(32),
            },
            None,
            seismic_schedule::KernelSyncProtocol::default(),
            None,
            ScheduledCoordinateMap {
                root_mode: RootExecutionMode::ParallelGrid,
                subgroup_size: 32,
                bindings: vec![
                    (
                        ax_i,
                        AxisBinding::CtaLinearized {
                            dim: GpuAxisDim::X,
                            stride: SymExpr::Const(65536),
                            extent: SymExpr::Const(2),
                            start: SymExpr::Const(0),
                            step: SymExpr::Const(1),
                            is_outermost: true,
                        },
                    ),
                    (
                        ax_j,
                        AxisBinding::CtaLinearized {
                            dim: GpuAxisDim::X,
                            stride: SymExpr::Const(1),
                            extent: SymExpr::Const(65536),
                            start: j_start,
                            step: SymExpr::Const(1),
                            is_outermost: false,
                        },
                    ),
                    (
                        AxisId(2),
                        AxisBinding::ThreadStrided {
                            extent: SymExpr::Const(32),
                            block_x: 32,
                        },
                    ),
                ],
                grid_stride_domains: Vec::new(),
            },
        )
        .unwrap();
        let art = pb
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 1,
            })
            .unwrap();
        match art.step_graph().nodes()[0].clone() {
            StepNode::Kernel(k) => k,
            _ => unreachable!(),
        }
    };

    let mut ctx = LoweringContext::default().with_program(&prog);
    ctx.abi.tensor_ordinals.insert(out_tid, 0);
    ctx.abi.block_dim_x = Some(32);

    // 1. Dependent start `j = i..i+65536` must resolve `ax_i` first so CTA `1*65536 + 65535` computes `j = 65536`.
    let k_ok = make_kernel(SymExpr::Axis(ax_i));
    let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "as66r_dep_start_ok");
    lower_scheduled_kernel(&cpu, &k_ok, &ctx)
        .expect("AS-66r: dependent promoted start `j = i..i+65536` must lower cleanly");
    let mut mem = CpuExecMemory::new();
    mem.set_bytes(0, vec![0u8; 8]);
    let mut params = CpuExecParams::default();
    params.ctaid = [65536 + 65535, 0, 0];
    cpu.execute(&mut mem, &params).unwrap();
    let got_i1 = u32::from_le_bytes(mem.bytes(0).unwrap()[4..8].try_into().unwrap());
    assert_eq!(
        got_i1, 65536,
        "AS-66r: for i=1 and ordinal_j=65535, j must equal i + 65535 = 65536 (not 65535)"
    );

    // 2. Out-of-scope start `SymExpr::Axis(AxisId(99))` must fail closed instead of silently dropping start.
    let k_bad = make_kernel(SymExpr::Axis(AxisId(99)));
    let ptx_bad = PtxEmitter::new(PtxArch::Sm86, "as66r_dep_start_bad", ctx.direct_launch_abi());
    let err = lower_scheduled_kernel(&ptx_bad, &k_bad, &ctx)
        .expect_err("AS-66r: out-of-scope CtaLinearized start must fail closed");
    assert!(
        err.contains("out-of-scope"),
        "expected out-of-scope error, got: {err}"
    );
}

/// `mvrnb3 #1`: `Contract` with non-zero `k` start and/or non-unit `k` step must index
/// both operands by `source_k = k_start + ordinal * k_step`, never zero-based `ordinal`.
/// Dot over `k = 1..3` with `A = [1, 2, 4]`, `W = [1, 1, 1]` must be `6.0`, not `3.0`.
#[test]
fn mvrnb3_1_contract_nonzero_k_start_and_step_computes_exact_dot() {
    use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_operand::{derive_recipes, BackendTarget, TargetCapabilities};
    use seismic_loop_ir::{
        PrecisionContract, AxisId, Block, ControlScopeId, LoopProgram, PhysicalView, PureBinaryOp,
        PureExpr, RegionValue, Stmt, StmtId, StorageAccess, StorageId, TensorDecl, TensorId,
        TensorRole, ValId, WorkDomainId, WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
    };

    let run_dot = |k_start: i64, k_end: i64, k_step: i64, a_vals: &[f32], w_vals: &[f32]| -> f32 {
        let a_tid = TensorId(0);
        let w_tid = TensorId(1);
        let c_tid = TensorId(2);
        let len = a_vals.len() as i64;
        let k_loop = Stmt::For {
            domain: WorkDomainId(1),
            axis: AxisId(2),
            start: SymExpr::Const(k_start),
            end: SymExpr::Const(k_end),
            step: SymExpr::Const(k_step),
            parallel: false,
            carries: vec![(
                ValId(0),
                DType::F32,
                PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
                PureExpr::Val(ValId(3)),
            )],
            body: Block {
                scope: ControlScopeId(1),
                domain: WorkDomainId(1),
                params: vec![],
                stmts: vec![
                    (
                        StmtId(2),
                        Stmt::Load {
                            scope: ControlScopeId(1),
                            dst: ValId(1),
                            tensor: a_tid,
                            indices: vec![PureExpr::Axis(AxisId(0)), PureExpr::Axis(AxisId(2))],
                            dtype: DType::F32,
                            component: None,
                        },
                    ),
                    (
                        StmtId(3),
                        Stmt::Load {
                            scope: ControlScopeId(1),
                            dst: ValId(2),
                            tensor: w_tid,
                            indices: vec![PureExpr::Axis(AxisId(1)), PureExpr::Axis(AxisId(2))],
                            dtype: DType::F32,
                            component: None,
                        },
                    ),
                    (
                        StmtId(4),
                        Stmt::Let {
                            dst: ValId(3),
                            dtype: DType::F32,
                            expr: PureExpr::Binary {
                                op: PureBinaryOp::Add,
                                dtype: DType::F32,
                                lhs: Box::new(PureExpr::Val(ValId(0))),
                                rhs: Box::new(PureExpr::Binary {
                                    op: PureBinaryOp::Mul,
                                    dtype: DType::F32,
                                    lhs: Box::new(PureExpr::Val(ValId(1))),
                                    rhs: Box::new(PureExpr::Val(ValId(2))),
                                }),
                            },
                        },
                    ),
                ],
                yields: vec![],
                local_scratches: Vec::new(),
            },
        };
        let prog = LoopProgram {
            source_hash: 0x00B3_0001,
            precision: PrecisionContract::default_fidelity_margin(),
            params: vec![],
            tensors: vec![
                TensorDecl {
                    id: a_tid,
                    role: TensorRole::Input,
                    view: PhysicalView {
                        storage: StorageId(0),
                        repr: seismic_lang::registry::dense(DType::F32),
                        decoded_dtype: DType::F32,
                        extents: vec![SymExpr::Const(1), SymExpr::Const(len)],
                        strides: vec![SymExpr::Const(len), SymExpr::Const(1)],
                        byte_offset: SymExpr::Const(0),
                        generation: 0,
                        access: StorageAccess::DeviceRead,
                        slab: None,
                    },
                },
                TensorDecl {
                    id: w_tid,
                    role: TensorRole::Input,
                    view: PhysicalView {
                        storage: StorageId(1),
                        repr: seismic_lang::registry::dense(DType::F32),
                        decoded_dtype: DType::F32,
                        extents: vec![SymExpr::Const(1), SymExpr::Const(len)],
                        strides: vec![SymExpr::Const(len), SymExpr::Const(1)],
                        byte_offset: SymExpr::Const(0),
                        generation: 0,
                        access: StorageAccess::DeviceRead,
                        slab: None,
                    },
                },
                TensorDecl {
                    id: c_tid,
                    role: TensorRole::Output,
                    view: PhysicalView {
                        storage: StorageId(2),
                        repr: seismic_lang::registry::dense(DType::F32),
                        decoded_dtype: DType::F32,
                        extents: vec![SymExpr::Const(1), SymExpr::Const(1)],
                        strides: vec![SymExpr::Const(1), SymExpr::Const(1)],
                        byte_offset: SymExpr::Const(0),
                        generation: 0,
                        access: StorageAccess::DeviceReadWrite,
                        slab: None,
                    },
                },
            ],
            work_domains: vec![
                WorkDomainRecord {
                    id: WorkDomainId(0),
                    kind: WorkDomainKind::StraightLine,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(1),
                    kind: WorkDomainKind::SequentialCarry,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
            ],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![
                    (StmtId(1), k_loop),
                    (
                        StmtId(5),
                        Stmt::Store {
                            scope: ControlScopeId(0),
                            tensor: c_tid,
                            indices: vec![PureExpr::Axis(AxisId(0)), PureExpr::Axis(AxisId(1))],
                            value: PureExpr::Val(ValId(0)),
                        },
                    ),
                ],
                yields: vec![],
                local_scratches: Vec::new(),
            },
            result: RegionValue::Tuple(vec![]),
            use_edges: vec![],
        };

        let f32_fmt = OperandFormat::from_registry_name("f32").unwrap();
        let f32_recipe = derive_recipes(
            &f32_fmt,
            TargetCapabilities::from_backend(
                BackendTarget::Cpu {
                    has_sme2: false,
                    has_avx512_vnni: false,
                    has_neon_sdot: true,
                },
                1,
            ),
        )
        .into_iter()
        .find(|r| r.mma().is_none())
        .unwrap();
        let node = ScheduledNode {
            work_domains: vec![WorkDomainId(1)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![StmtId(1)],
                recipes: vec![(a_tid, f32_recipe.clone()), (w_tid, f32_recipe)],
                tile_m: 1,
                tile_n: 1,
                tile_k: 1,
                stages: 1,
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
                residency: ValueResidency::Global(c_tid),
                consumers: vec![],
            }],
        };
        let graph = ScheduledGraph { nodes: vec![node] };
        let mut ctx = LoweringContext::default().with_program(&prog);
        ctx.abi.tensor_ordinals.insert(a_tid, 0);
        ctx.abi.tensor_ordinals.insert(w_tid, 1);
        ctx.abi.tensor_ordinals.insert(c_tid, 2);
        ctx.abi.block_dim_x = Some(1);

        let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "mvrnb3_1_dot");
        lower_scheduled_graph(&cpu, &graph, &ctx).expect("lower contract with non-zero k");
        let mut mem = CpuExecMemory::new();
        mem.set_bytes(
            0,
            a_vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        );
        mem.set_bytes(
            1,
            w_vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        );
        mem.set_bytes(2, vec![0u8; 4]);
        cpu.execute(&mut mem, &CpuExecParams::default()).unwrap();
        f32::from_le_bytes(mem.bytes(2).unwrap()[0..4].try_into().unwrap())
    };

    let got_start1 = run_dot(1, 3, 1, &[1.0, 2.0, 4.0], &[1.0, 1.0, 1.0]);
    assert_eq!(
        got_start1, 6.0,
        "mvrnb3 #1: dot over k=1..3 of [1,2,4]·[1,1,1] must be 6.0 (not 3.0)"
    );
    let got_step2 = run_dot(
        1,
        5,
        2,
        &[1.0, 2.0, 4.0, 8.0, 16.0],
        &[1.0, 1.0, 1.0, 1.0, 1.0],
    );
    assert_eq!(
        got_step2, 10.0,
        "mvrnb3 #1: dot over k=1..5 step 2 of [1,2,4,8,16]·[1,1,1,1,1] must be 10.0"
    );
}

/// `m4ssqt #1`:
/// 1. Two contractions writing different slices of the same output tensor `C` must bind
///    their own `Store` via `edge.val` (never stealing the other contraction's destination).
/// 2. 64-bit output batch offsets (`>= 2^32` elements) must never be narrowed to `u32`.
#[test]
fn m4ssqt_1_contract_store_edge_binding_and_64bit_batch_offset() {
    use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_operand::{derive_recipes, BackendTarget, TargetCapabilities};
    use seismic_loop_ir::{
        PrecisionContract, AxisId, Block, ControlScopeId, LoopProgram, PhysicalView, PureBinaryOp,
        PureExpr, RegionValue, Stmt, StmtId, StorageAccess, StorageId, TensorDecl, TensorId,
        TensorRole, ValId, WorkDomainId, WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
    };

    let a_tid = TensorId(0);
    let w_tid = TensorId(1);
    let c_tid = TensorId(2);
    let make_k_loop = |sid: u32, carry_val: u32, load_a: u32, load_w: u32, add_val: u32, a_row: u32| {
        Stmt::For {
            domain: WorkDomainId(sid),
            axis: AxisId(sid),
            start: SymExpr::Const(0),
            end: SymExpr::Const(2),
            step: SymExpr::Const(1),
            parallel: false,
            carries: vec![(
                ValId(carry_val),
                DType::F32,
                PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
                PureExpr::Val(ValId(add_val)),
            )],
            body: Block {
                scope: ControlScopeId(sid),
                domain: WorkDomainId(sid),
                params: vec![],
                stmts: vec![
                    (
                        StmtId(sid * 10 + 1),
                        Stmt::Load {
                            scope: ControlScopeId(sid),
                            dst: ValId(load_a),
                            tensor: a_tid,
                            indices: vec![
                                PureExpr::Const(ReferenceScalar::U32(a_row)),
                                PureExpr::Axis(AxisId(sid)),
                            ],
                            dtype: DType::F32,
                            component: None,
                        },
                    ),
                    (
                        StmtId(sid * 10 + 2),
                        Stmt::Load {
                            scope: ControlScopeId(sid),
                            dst: ValId(load_w),
                            tensor: w_tid,
                            indices: vec![
                                PureExpr::Const(ReferenceScalar::U32(0)),
                                PureExpr::Axis(AxisId(sid)),
                            ],
                            dtype: DType::F32,
                            component: None,
                        },
                    ),
                    (
                        StmtId(sid * 10 + 3),
                        Stmt::Let {
                            dst: ValId(add_val),
                            dtype: DType::F32,
                            expr: PureExpr::Binary {
                                op: PureBinaryOp::Add,
                                dtype: DType::F32,
                                lhs: Box::new(PureExpr::Val(ValId(carry_val))),
                                rhs: Box::new(PureExpr::Binary {
                                    op: PureBinaryOp::Mul,
                                    dtype: DType::F32,
                                    lhs: Box::new(PureExpr::Val(ValId(load_a))),
                                    rhs: Box::new(PureExpr::Val(ValId(load_w))),
                                }),
                            },
                        },
                    ),
                ],
                yields: vec![],
                local_scratches: Vec::new(),
            },
        }
    };
    let prog = LoopProgram {
        source_hash: 0x4550_0001,
        precision: PrecisionContract::default_fidelity_margin(),
        params: vec![],
        tensors: vec![
            TensorDecl {
                id: a_tid,
                role: TensorRole::Input,
                view: PhysicalView {
                    storage: StorageId(0),
                    repr: seismic_lang::registry::dense(DType::F32),
                    decoded_dtype: DType::F32,
                    extents: vec![SymExpr::Const(2), SymExpr::Const(2)],
                    strides: vec![SymExpr::Const(2), SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 0,
                    access: StorageAccess::DeviceRead,
                    slab: None,
                },
            },
            TensorDecl {
                id: w_tid,
                role: TensorRole::Input,
                view: PhysicalView {
                    storage: StorageId(1),
                    repr: seismic_lang::registry::dense(DType::F32),
                    decoded_dtype: DType::F32,
                    extents: vec![SymExpr::Const(1), SymExpr::Const(2)],
                    strides: vec![SymExpr::Const(2), SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 0,
                    access: StorageAccess::DeviceRead,
                    slab: None,
                },
            },
            TensorDecl {
                id: c_tid,
                role: TensorRole::Output,
                view: PhysicalView {
                    storage: StorageId(2),
                    repr: seismic_lang::registry::dense(DType::F32),
                    decoded_dtype: DType::F32,
                    extents: vec![SymExpr::Const(2), SymExpr::Const(1), SymExpr::Const(1)],
                    strides: vec![SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 0,
                    access: StorageAccess::DeviceReadWrite,
                    slab: None,
                },
            },
        ],
        work_domains: vec![
            WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(1),
                kind: WorkDomainKind::SequentialCarry,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(2),
                kind: WorkDomainKind::SequentialCarry,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
        ],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![
                (StmtId(1), make_k_loop(1, 0, 1, 2, 3, 0)),
                (
                    StmtId(2),
                    Stmt::Store {
                        scope: ControlScopeId(0),
                        tensor: c_tid,
                        indices: vec![
                            PureExpr::Const(ReferenceScalar::U32(0)),
                            PureExpr::Const(ReferenceScalar::U32(0)),
                            PureExpr::Const(ReferenceScalar::U32(0)),
                        ],
                        value: PureExpr::Val(ValId(0)),
                    },
                ),
                (StmtId(3), make_k_loop(2, 10, 11, 12, 13, 1)),
                (
                    StmtId(4),
                    Stmt::Store {
                        scope: ControlScopeId(0),
                        tensor: c_tid,
                        indices: vec![
                            PureExpr::Const(ReferenceScalar::U32(1)),
                            PureExpr::Const(ReferenceScalar::U32(0)),
                            PureExpr::Const(ReferenceScalar::U32(0)),
                        ],
                        value: PureExpr::Val(ValId(10)),
                    },
                ),
            ],
            yields: vec![],
            local_scratches: Vec::new(),
        },
        result: RegionValue::Tuple(vec![]),
        use_edges: vec![],
    };

    let f32_fmt = OperandFormat::from_registry_name("f32").unwrap();
    let f32_recipe = derive_recipes(
        &f32_fmt,
        TargetCapabilities::from_backend(
            BackendTarget::Cpu {
                has_sme2: false,
                has_avx512_vnni: false,
                has_neon_sdot: true,
            },
            1,
        ),
    )
    .into_iter()
    .find(|r| r.mma().is_none())
    .unwrap();
    let node2 = ScheduledNode {
        work_domains: vec![WorkDomainId(2)],
        kind: ScheduledNodeKind::Contract {
            contract_map: None,
            stmts: vec![StmtId(3)],
            recipes: vec![(a_tid, f32_recipe.clone()), (w_tid, f32_recipe.clone())],
            tile_m: 1,
            tile_n: 1,
            tile_k: 1,
            stages: 1,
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
            val: ValId(10),
            residency: ValueResidency::Global(c_tid),
            consumers: vec![],
        }],
    };
    let mut ctx = LoweringContext::default().with_program(&prog);
    ctx.abi.tensor_ordinals.insert(a_tid, 0);
    ctx.abi.tensor_ordinals.insert(w_tid, 1);
    ctx.abi.tensor_ordinals.insert(c_tid, 2);
    ctx.abi.block_dim_x = Some(1);

    let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "m4ssqt_1_slice2");
    lower_scheduled_graph(&cpu, &ScheduledGraph { nodes: vec![node2.clone()] }, &ctx).unwrap();
    let mut mem = CpuExecMemory::new();
    mem.set_bytes(
        0,
        [1.0f32, 2.0, 10.0, 20.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
    );
    mem.set_bytes(
        1,
        [1.0f32, 1.0].iter().flat_map(|v| v.to_le_bytes()).collect(),
    );
    mem.set_bytes(2, vec![0u8; 8]);
    cpu.execute(&mut mem, &CpuExecParams::default()).unwrap();
    let c0 = f32::from_le_bytes(mem.bytes(2).unwrap()[0..4].try_into().unwrap());
    let c1 = f32::from_le_bytes(mem.bytes(2).unwrap()[4..8].try_into().unwrap());
    assert_eq!(c0, 0.0, "m4ssqt #1: contraction #2 must NOT overwrite C[0]");
    assert_eq!(c1, 3.0, "m4ssqt #1: contraction #2 must write C[1]");

    // Part B: 64-bit output batch offset (`stride = 1 << 32`) must never narrow to `u32`.
    let mut ctx64 = ctx.clone();
    ctx64.abi.tensor_strides.insert(
        c_tid,
        vec![
            SymExpr::Const(1i64 << 32),
            SymExpr::Const(1),
            SymExpr::Const(1),
        ],
    );
    let ptx = PtxEmitter::new(PtxArch::Sm120, "m4ssqt_1_u64_batch", ctx64.direct_launch_abi());
    lower_scheduled_graph(&ptx, &ScheduledGraph { nodes: vec![node2] }, &ctx64).unwrap();
    let ptx_src = ptx.finish();
    assert!(
        !ptx_src.contains("cvt.u32.u64"),
        "m4ssqt #1: 64-bit output batch offset must never truncate via cvt.u32.u64:\n{ptx_src}"
    );
}

/// mk5fjk #5 witness: `topo_order_coord_bindings` must order a row axis before a
/// column axis whose `start` / `extent` depends on that row axis, while preserving
/// original slot order for independent bindings.
#[test]
fn mk5fjk_5_topo_order_coord_bindings_dependent_col_origin_after_row() {
    let col_ax = AxisId(10);
    let row_ax = AxisId(20);
    let bindings = vec![
        (
            col_ax,
            AxisBinding::CtaLinearized {
                dim: GpuAxisDim::X,
                stride: SymExpr::Const(1),
                extent: SymExpr::Const(16),
                start: SymExpr::Axis(row_ax),
                step: SymExpr::Const(1),
                is_outermost: false,
            },
        ),
        (
            row_ax,
            AxisBinding::CtaDirect {
                dim: GpuAxisDim::Y,
                extent: SymExpr::Const(8),
            },
        ),
    ];
    assert_eq!(
        topo_order_coord_bindings(&bindings),
        vec![1, 0],
        "mk5fjk #5: row_ax (slot 1) must be bound before col_ax (slot 0) whose start depends on row_ax"
    );

    let independent = vec![
        (
            col_ax,
            AxisBinding::CtaDirect {
                dim: GpuAxisDim::X,
                extent: SymExpr::Const(16),
            },
        ),
        (
            row_ax,
            AxisBinding::CtaDirect {
                dim: GpuAxisDim::Y,
                extent: SymExpr::Const(8),
            },
        ),
    ];
    assert_eq!(
        topo_order_coord_bindings(&independent),
        vec![0, 1],
        "independent bindings must keep their original slot order"
    );
}

/// m5ecmw #4 witness: `lower_repack_identity` on `PackedRows` (`q8g32s@rows16`)
/// must fail closed when `src` and `dst` have different `K` extents (plane offsets
/// depend on `K`), while succeeding when `K` extents match.
#[test]
fn m5ecmw_4_packed_rows_identity_copy_mismatched_k_fails_closed() {
    let b = PtxEmitter::new(PtxArch::Sm120, "m5ecmw_4_repack", crate::DirectLaunchAbi::new(16, 16));
    let repr = seismic_lang::registry::representation("q8g32s@rows16").expect("q8g32s@rows16");

    let mut ctx_mismatch = LoweringContext::default();
    ctx_mismatch.abi.tensor_ordinals.insert(TensorId(0), 0);
    ctx_mismatch.abi.tensor_ordinals.insert(TensorId(1), 1);
    ctx_mismatch
        .abi.tensor_extents
        .insert(TensorId(0), vec![SymExpr::Const(16), SymExpr::Const(64)]);
    ctx_mismatch
        .abi.tensor_extents
        .insert(TensorId(1), vec![SymExpr::Const(16), SymExpr::Const(32)]);
    let env_mismatch = LowerEnv::new(&ctx_mismatch);
    let err = lower_repack_identity(
        &b,
        repr,
        TensorId(0),
        TensorId(1),
        &[],
        None,
        &[],
        Some(&PureExpr::Const(ReferenceScalar::U32(0))),
        &PureExpr::Const(ReferenceScalar::U32(0)),
        &env_mismatch,
    )
    .expect_err("m5ecmw #4: PackedRows identity copy with mismatched K (64 vs 32) must fail closed");
    assert!(
        err.contains("matching K extents"),
        "unexpected error message: {err}"
    );

    let mut ctx_match = LoweringContext::default();
    ctx_match.abi.tensor_ordinals.insert(TensorId(0), 0);
    ctx_match.abi.tensor_ordinals.insert(TensorId(1), 1);
    ctx_match
        .abi.tensor_extents
        .insert(TensorId(0), vec![SymExpr::Const(16), SymExpr::Const(64)]);
    ctx_match
        .abi.tensor_extents
        .insert(TensorId(1), vec![SymExpr::Const(16), SymExpr::Const(64)]);
    let env_match = LowerEnv::new(&ctx_match);
    lower_repack_identity(
        &b,
        repr,
        TensorId(0),
        TensorId(1),
        &[],
        None,
        &[],
        Some(&PureExpr::Const(ReferenceScalar::U32(0))),
        &PureExpr::Const(ReferenceScalar::U32(0)),
        &env_match,
    )
    .expect("m5ecmw #4: PackedRows identity copy with matching K=64 must succeed");
}

/// m33b6x #2 witness: lazy CTA-coop barrier elision must resolve physical `StorageId`
/// aliasing so distinct `TensorId`s (`A` and `B`) sharing one `StorageId` preserve the
/// required barrier on `Y[i] = A[(i+32)%64]; B[i] = 0`.
#[test]
fn m33b6x_2_cta_coop_barrier_elision_preserves_aliased_storage_war() {
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_lang::registry::dense;
    use seismic_loop_ir::{
        PrecisionContract, Block, ControlScopeId, LoopProgram, PhysicalView, PureBinaryOp, PureExpr,
        RegionValue, Stmt, StmtId, StorageAccess, StorageId, TensorDecl, TensorRole, WorkDomainId,
        WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
    };

    let a_tid = TensorId(0);
    let b_tid = TensorId(1);
    let y_tid = TensorId(2);
    let ax1 = AxisId(1);
    let ax2 = AxisId(2);

    let loop1 = (
        StmtId(1),
        Stmt::For {
            domain: WorkDomainId(1),
            axis: ax1,
            start: SymExpr::Const(0),
            end: SymExpr::Const(64),
            step: SymExpr::Const(1),
            parallel: true,
            carries: vec![],
            body: Block {
                scope: ControlScopeId(1),
                domain: WorkDomainId(1),
                params: vec![],
                stmts: vec![
                    (
                        StmtId(2),
                        Stmt::Load {
                            dst: ValId(0),
                            tensor: a_tid,
                            indices: vec![PureExpr::Binary {
                                op: PureBinaryOp::BitAnd,
                                lhs: Box::new(PureExpr::Binary {
                                    op: PureBinaryOp::Add,
                                    lhs: Box::new(PureExpr::Axis(ax1)),
                                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(32))),
                                    dtype: DType::U32,
                                }),
                                rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(63))),
                                dtype: DType::U32,
                            }],
                            dtype: DType::F32,
                            component: None,
                            scope: ControlScopeId(1),
                        },
                    ),
                    (
                        StmtId(3),
                        Stmt::Store {
                            tensor: y_tid,
                            indices: vec![PureExpr::Axis(ax1)],
                            value: PureExpr::Val(ValId(0)),
                            scope: ControlScopeId(1),
                        },
                    ),
                ],
                yields: vec![],
                local_scratches: Vec::new(),
            },
        },
    );
    let loop2 = (
        StmtId(4),
        Stmt::For {
            domain: WorkDomainId(2),
            axis: ax2,
            start: SymExpr::Const(0),
            end: SymExpr::Const(64),
            step: SymExpr::Const(1),
            parallel: true,
            carries: vec![],
            body: Block {
                scope: ControlScopeId(2),
                domain: WorkDomainId(2),
                params: vec![],
                stmts: vec![(
                    StmtId(5),
                    Stmt::Store {
                        tensor: b_tid,
                        indices: vec![PureExpr::Axis(ax2)],
                        value: PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
                        scope: ControlScopeId(2),
                    },
                )],
                yields: vec![],
                local_scratches: Vec::new(),
            },
        },
    );
    let body = Block {
        scope: ControlScopeId(0),
        domain: WorkDomainId(0),
        params: vec![],
        stmts: vec![loop1, loop2],
        yields: vec![],
        local_scratches: Vec::new(),
    };
    let mk_wd = |id: u32| WorkDomainRecord {
        id: WorkDomainId(id),
        kind: WorkDomainKind::Parallel,
        has_observable_side_effect: false,
        status: WorkDomainStatus::Unassigned,
    };
    // A and B are distinct TensorIds backed by the SAME physical StorageId(0).
    let prog = LoopProgram {
        source_hash: 0,
        precision: PrecisionContract::default_fidelity_margin(),
        params: vec![],
        tensors: vec![
            TensorDecl {
                id: a_tid,
                role: TensorRole::InOut,
                view: PhysicalView {
                    storage: StorageId(0),
                    repr: dense(DType::F32),
                    decoded_dtype: DType::F32,
                    extents: vec![SymExpr::Const(64)],
                    strides: vec![SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 0,
                    access: StorageAccess::DeviceReadWrite,
                    slab: None,
                },
            },
            TensorDecl {
                id: b_tid,
                role: TensorRole::InOut,
                view: PhysicalView {
                    storage: StorageId(0),
                    repr: dense(DType::F32),
                    decoded_dtype: DType::F32,
                    extents: vec![SymExpr::Const(64)],
                    strides: vec![SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 0,
                    access: StorageAccess::DeviceReadWrite,
                    slab: None,
                },
            },
            TensorDecl {
                id: y_tid,
                role: TensorRole::Output,
                view: PhysicalView {
                    storage: StorageId(1),
                    repr: dense(DType::F32),
                    decoded_dtype: DType::F32,
                    extents: vec![SymExpr::Const(64)],
                    strides: vec![SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 0,
                    access: StorageAccess::DeviceReadWrite,
                    slab: None,
                },
            },
        ],
        work_domains: vec![mk_wd(0), mk_wd(1), mk_wd(2)],
        body: body.clone(),
        result: RegionValue::Tuple(vec![]),
        use_edges: vec![],
    };

    let mut ctx = LoweringContext::default().with_program(&prog);
    ctx.abi.tensor_ordinals.insert(a_tid, 0);
    ctx.abi.tensor_ordinals.insert(b_tid, 0);
    ctx.abi.tensor_ordinals.insert(y_tid, 1);
    ctx.abi.block_dim_x = Some(64);
    let ptx = PtxEmitter::new(PtxArch::Sm120, "m33b6x_2_alias", ctx.direct_launch_abi());
    let env = LowerEnv::new(&ctx);
    env.state.borrow_mut().cta_coop_mode = true;
    lower_block(&ptx, &body, &env).expect("lower aliased coop pair");
    let out = ptx.finish();
    assert!(
        out.matches("bar.sync").count() >= 2,
        "m33b6x #2: aliased StorageId(0) WAR across A and B must emit bar.sync between loops (got <2):\n{out}"
    );
}

/// mbm8dm #1 witness: `LoweringContext::with_program` must authoritatively
/// clear and overwrite `tensor_storages` (and `awaited_tensors`) from
/// `program.tensors`, so caller-supplied stale entries can never diverge from
/// `LoopProgram` under identical compile-cache keys.
#[test]
fn mbm8dm_1_with_program_overwrites_tensor_storages() {
    use seismic_loop_ir::{
        PrecisionContract, Block, ControlScopeId, LoopProgram, PhysicalView, RegionParam, RegionValue,
        StorageAccess, StorageId, SymExpr, TensorDecl, TensorId, TensorRole, WorkDomainId,
    };

    let t0 = TensorId(0);
    let t1 = TensorId(1);
    let t_stale = TensorId(99);
    let prog = LoopProgram {
        source_hash: 0x8D_01,
        precision: PrecisionContract::default_fidelity_margin(),
        params: vec![RegionParam::Tensor(t0), RegionParam::Tensor(t1)],
        tensors: vec![
            TensorDecl {
                id: t0,
                role: TensorRole::Input,
                view: PhysicalView {
                    storage: StorageId(10),
                    repr: seismic_lang::registry::dense(DType::F32),
                    decoded_dtype: DType::F32,
                    extents: vec![SymExpr::Const(4)],
                    strides: vec![SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 0,
                    access: StorageAccess::DeviceRead,
                    slab: None,
                },
            },
            TensorDecl {
                id: t1,
                role: TensorRole::Output,
                view: PhysicalView {
                    storage: StorageId(10),
                    repr: seismic_lang::registry::dense(DType::F32),
                    decoded_dtype: DType::F32,
                    extents: vec![SymExpr::Const(4)],
                    strides: vec![SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 0,
                    access: StorageAccess::Awaited,
                    slab: None,
                },
            },
        ],
        work_domains: vec![],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![],
            yields: vec![],
            local_scratches: Vec::new(),
        },
        result: RegionValue::Tuple(vec![]),
        use_edges: vec![],
    };

    let mut ctx = LoweringContext::default();
    ctx.index = std::mem::take(&mut ctx.index).into_builder().tensor_storage(t0, StorageId(777)).build();
    ctx.index = std::mem::take(&mut ctx.index).into_builder().tensor_storage(t_stale, StorageId(888)).build();
    ctx.abi.awaited_tensors.insert(t_stale);

    let ctx = ctx.with_program(&prog);
    assert_eq!(ctx.index.tensor_storages().len(), 2);
    assert_eq!(ctx.index.tensor_storages().get(&t0), Some(&StorageId(10)));
    assert_eq!(ctx.index.tensor_storages().get(&t1), Some(&StorageId(10)));
    assert!(!ctx.index.tensor_storages().contains_key(&t_stale));
    assert!(ctx.abi.awaited_tensors.contains(&t1));
    assert!(!ctx.abi.awaited_tensors.contains(&t_stale));
}

/// mbm8dm #2 witness: `compute_shared_byte_offset_from` must address CTA
/// shared-memory promoted buffers using the compact row-major layout of their
/// logical slice extents (matching `static_shared_slice_bytes`), never
/// inheriting sparse global view strides (e.g. `[8]` with stride `2` must place
/// element `7` at byte `28`, inside the 32-byte allocation, not byte `56`).
#[test]
fn mbm8dm_2_shared_byte_offset_uses_compact_row_major_ignoring_sparse_global_strides() {
    use super::addr::compute_shared_byte_offset_from;
    use super::env::LowerEnv;
    use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_loop_ir::{PureExpr, SymExpr, TensorId};

    let t1d = TensorId(0);
    let t2d = TensorId(1);

    let mut ctx = LoweringContext::default();
    ctx.abi.tensor_dtypes.insert(t1d, DType::F32);
    ctx.abi.tensor_elem_bytes.insert(t1d, 4);
    ctx.abi.tensor_extents.insert(t1d, vec![SymExpr::Const(8)]);
    // Sparse global stride 2: global element 7 would be at byte 56 (OOB for 32 B SMEM).
    ctx.abi.tensor_strides.insert(t1d, vec![SymExpr::Const(2)]);

    ctx.abi.tensor_dtypes.insert(t2d, DType::F32);
    ctx.abi.tensor_elem_bytes.insert(t2d, 4);
    ctx.abi.tensor_extents
        .insert(t2d, vec![SymExpr::Const(4), SymExpr::Const(8)]);
    // Padded global strides [16, 2]: global (3, 7) would be at byte 248 (OOB for 128 B SMEM).
    ctx.abi.tensor_strides
        .insert(t2d, vec![SymExpr::Const(16), SymExpr::Const(2)]);

    let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "mbm8dm_2_shared_offset");
    let env = LowerEnv::new(&ctx);
    let off_1d = compute_shared_byte_offset_from(
        &cpu,
        t1d,
        &[PureExpr::Const(ReferenceScalar::U32(7))],
        0,
        &env,
    )
    .expect("1D shared offset");
    let off_2d = compute_shared_byte_offset_from(
        &cpu,
        t2d,
        &[
            PureExpr::Const(ReferenceScalar::U32(3)),
            PureExpr::Const(ReferenceScalar::U32(7)),
        ],
        0,
        &env,
    )
    .expect("2D shared offset");
    let base = cpu.load_buf_base(0);
    cpu.st_global_u32(base, cpu.const_u32(0), off_1d);
    cpu.st_global_u32(base, cpu.const_u32(4), off_2d);

    let mut mem = CpuExecMemory::new();
    mem.set_bytes(0, vec![0u8; 8]);
    cpu.execute(&mut mem, &CpuExecParams::default()).unwrap();
    let got_1d = u32::from_le_bytes(mem.bytes(0).unwrap()[0..4].try_into().unwrap());
    let got_2d = u32::from_le_bytes(mem.bytes(0).unwrap()[4..8].try_into().unwrap());
    assert_eq!(
        got_1d, 28,
        "mbm8dm #2: [8] with global stride 2 must address element 7 at compact byte 28 (<= 32 B SMEM), not 56"
    );
    assert_eq!(
        got_2d, 124,
        "mbm8dm #2: [4, 8] with global strides [16, 2] must address (3, 7) at compact byte 124 (<= 32 B SMEM), not 248"
    );
}

/// mjwtus #1 witness: when an output edge has BOTH a `launch_scratch` scalar SSA
/// slot (reloaded at offset 0 by `resolve_val`) AND `ValueResidency::Global(ext)`,
/// `emit_scalar_outputs` must publish to BOTH using each destination's own layout:
/// offset 0 in the scalar SSA slot (never clobbering neighboring scratch canaries)
/// AND `out_idx` in the external buffer.
#[test]
fn mjwtus_1_emit_scalar_outputs_dual_publication_preserves_neighbor_canary() {
    use super::addr::SimtVal64;
    use super::env::{LaunchScratchBinding, LowerEnv, LoweringContext};
    use super::expr::emit_scalar_outputs;
    use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    use seismic_loop_ir::{SymExpr, TensorId, ValId};
    use seismic_schedule::{
        ExecutionMapping, GlobalSlot, ResultEdge, ScheduledNode, ScheduledNodeKind,
        ScratchPrivatizationMode, ScratchValueKey, ValueReplicationScope, ValueResidency,
    };

    let ext_tid = TensorId(0);
    let arena_ord = 1usize;
    let vid = ValId(7);

    let mut ctx = LoweringContext::default();
    ctx.abi.tensor_ordinals.insert(ext_tid, 0);
    ctx.abi.tensor_dtypes.insert(ext_tid, DType::F32);
    ctx.index = std::mem::take(&mut ctx.index).into_builder().val_dtype(vid, DType::F32).build();

    let mut allocations = std::collections::HashMap::new();
    allocations.insert(
        ScratchValueKey::Ssa(vid),
        super::test_device::make_val_alloc(
            ScratchValueKey::Ssa(vid),
            0,
            None,
            None,
            Some(GlobalSlot {
                byte_offset: SymExpr::Const(0),
                byte_len: SymExpr::Const(4),
                slice_bytes: SymExpr::Const(4),
                replica_count: SymExpr::Const(1),
                total_bytes: SymExpr::Const(4),
                privatization: ScratchPrivatizationMode::None,
            }),
            ValueReplicationScope::Invocation,
        ),
    );
    let dag_plan = super::test_device::make_dag_plan(allocations, std::collections::HashMap::new(), vec![0]);
    let layout = LaunchScratchBinding::from_dag_plan(0, Some(arena_ord), &dag_plan, None, None);

    let node = ScheduledNode {
        kind: ScheduledNodeKind::ControlOrScalar {
            block: seismic_loop_ir::Block {
                scope: seismic_loop_ir::ControlScopeId(0),
                domain: seismic_loop_ir::WorkDomainId(0),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: Vec::new(),
            },
        },
        work_domains: vec![],
        mapping: ExecutionMapping::CpuSimd {
            worker_axis: 0,
            simd_axis: 1,
            simd_lanes: 4,
        },
        outputs: vec![ResultEdge {
            val: vid,
            residency: ValueResidency::Global(ext_tid),
            consumers: vec![],
        }],
    };

    let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "mjwtus_1_dual_pub");
    let env = LowerEnv::with_block_dim_x_and_scratch(&ctx, Some(1), Some(layout));
    // Emit at two nonzero output coordinates (idx = 2 and idx = 5).
    emit_scalar_outputs(&cpu, &node, cpu.const_f32(11.5), SimtVal64::Const(2), &env)
        .expect("emit idx=2");
    emit_scalar_outputs(&cpu, &node, cpu.const_f32(23.25), SimtVal64::Const(5), &env)
        .expect("emit idx=5");

    let canary_bits: u32 = 0xDEAD_BEEF;
    let mut arena = vec![0u8; 32];
    for word_i in 1..8 {
        arena[word_i * 4..(word_i + 1) * 4].copy_from_slice(&canary_bits.to_le_bytes());
    }
    let mut mem = CpuExecMemory::new();
    mem.set_bytes(0, vec![0u8; 8 * 4]); // external buffer (8 f32s)
    mem.set_bytes(arena_ord, arena);
    cpu.execute(&mut mem, &CpuExecParams::default())
        .expect("execute mjwtus_1");

    let ext_bytes = mem.bytes(0).unwrap();
    let ext_2 = f32::from_le_bytes(ext_bytes[2 * 4..3 * 4].try_into().unwrap());
    let ext_5 = f32::from_le_bytes(ext_bytes[5 * 4..6 * 4].try_into().unwrap());
    assert_eq!(ext_2, 11.5, "mjwtus #1: external buffer must receive out_idx=2");
    assert_eq!(ext_5, 23.25, "mjwtus #1: external buffer must receive out_idx=5");

    let arena_bytes = mem.bytes(arena_ord).unwrap();
    let ssa_slot_0 = f32::from_le_bytes(arena_bytes[0..4].try_into().unwrap());
    assert_eq!(
        ssa_slot_0, 23.25,
        "mjwtus #1: scalar SSA slot at offset 0 must be populated for resolve_val"
    );
    for word_i in 1..8 {
        let got = u32::from_le_bytes(arena_bytes[word_i * 4..(word_i + 1) * 4].try_into().unwrap());
        assert_eq!(
            got, canary_bits,
            "mjwtus #1: scalar SSA write must NEVER clobber neighboring scratch canary at word {word_i}"
        );
    }
}

/// mjwtus #3 + #4 witness:
/// 1. Under `AdmitContract::Exact` OR default `QuantAccumulationAdmission::WideF32`,
///    CPU `Rows8` `LanePerRow` must evaluate with original F32 activations (NO int8
///    activation quantization), so `[127.0, 0.25, 0..] · [0, 1, 0..] == 0.25`.
/// 2. Under `AdmitContract::Standard` + `QuantAccumulationAdmission::QuantizedActI8`,
///    CPU `Rows8` `dp4a` emits `sv_quantize_subblock_i8` with 64-bit rebased pointers
///    (`mul_wide_u32` / `add_base_u64` — zero 32-bit `sub_off` / `x_byte_off` wrap).
#[test]
fn mjwtus_3_and_4_cpu_rows8_dp4a_precision_admission_and_64bit_rebase() {
    use super::env::{LoweringContext, QuantAccumulationAdmission};
    use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    use seismic_loop_ir::{
        PrecisionContract, Block, ControlScopeId, LoopProgram, RegionValue, SymExpr, TensorId, ValId,
        WorkDomainId, WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
    };
    use seismic_operand::{derive_recipes, BackendTarget, OperandFormat, TargetCapabilities};
    use seismic_schedule::{
        DispatchGrid, ExecutionMapping, MultiRowWarpMapping, PlanBuilder, PlanOptimality,
        ResourceBudget, ResultEdge, ScheduledGraph, ScheduledNode, ScheduledNodeKind, StepNode,
        ValueResidency, WarpRowLayout,
    };

    let fmt = OperandFormat::from_registry_name("q8g32s@rows8").expect("q8g32s@rows8");
    let x_fmt = OperandFormat::from_registry_name("f32").expect("f32");
    let sg = 16u32;
    let target = super::test_device::TestDeviceBuilder::cpu_avx512(16)
        .with_max_threads(sg)
        .with_smem(64 * 1024, 64 * 1024)
        .build();
    let caps = TargetCapabilities::from_backend(
        BackendTarget::Cpu {
            has_sme2: false,
            has_neon_sdot: false,
            has_avx512_vnni: true,
        },
        1,
    );
    let x_recipe = derive_recipes(&x_fmt, caps.clone())[0].clone();
    let w_recipe = derive_recipes(&fmt, caps.clone())[0].clone();

    let graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![],
                recipes: vec![(TensorId(0), x_recipe), (TensorId(1), w_recipe)],
                tile_m: 1,
                tile_n: 8,
                tile_k: 32,
                stages: 1,
                use_cp_async: false,
                streaming_loads: false,
                smem_swizzle: None,
            },
            work_domains: vec![WorkDomainId(0)],
            mapping: ExecutionMapping::CpuSimd {
                worker_axis: 0,
                simd_axis: 1,
                simd_lanes: sg,
            },
            outputs: vec![ResultEdge {
                val: ValId(0),
                residency: ValueResidency::Global(TensorId(2)),
                consumers: vec![],
            }],
        }],
    };
    let prog = LoopProgram {
        source_hash: 0x77_04,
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
    };

    let mut pb = PlanBuilder::new(&prog, target);
    pb.push_kernel_with_multi_row_warp_mapping(
        graph,
        DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
        [sg, 1, 1],
        ResourceBudget {
            smem_bytes: 0,
            regs_per_thread: 32,
            min_ctas_per_sm: 1,
            required_subgroup_size: None,
        },
        Some(MultiRowWarpMapping {
            subgroup_size: sg,
            tile_n: sg,
            rows_per_warp: sg,
            logical_n: SymExpr::Const(8),
            code_word_schedule: seismic_schedule::CodeWordSchedule::FullSubblockPreload,
            access_mode: seismic_schedule::AccessMode::Streaming,
            row_layout: WarpRowLayout::LanePerRow,
            tile_m: 1,
            logical_m: SymExpr::Const(1),
            segments: Vec::new(),
        }),
    )
    .expect("valid LanePerRow kernel");
    let art = pb
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish");
    let kernel = match &art.step_graph().nodes()[0] {
        StepNode::Kernel(k) => k.clone(),
        _ => unreachable!(),
    };

    // Build X = [127.0, 0.25, 0, ..., 0] (32 f32s)
    let mut x_f32 = vec![0.0f32; 32];
    x_f32[0] = 127.0;
    x_f32[1] = 0.25;
    let mut x_bytes = Vec::with_capacity(32 * 4);
    for &v in &x_f32 {
        x_bytes.extend_from_slice(&v.to_le_bytes());
    }

    // Build W (8 rows x 32 cols) in `q8g32s@rows8`:
    // Row 0 has q = [0, 1, 0, ..., 0] with scale = 1.0f16; other rows zero.
    let mut w_f32_row0 = vec![0u8; 8 * 32 + 8 * 2];
    w_f32_row0[1] = 1u8;
    w_f32_row0[256] = 0x00;
    w_f32_row0[257] = 0x3C; // 1.0f16

    let run_case = |precision: PrecisionContract, admission: QuantAccumulationAdmission| -> (f32, String) {
        let mut ctx = LoweringContext::default();
        ctx.policy = ctx.policy.with_quant_accum_admission(admission);
        ctx.policy.precision = precision;
        ctx.abi.m_extent = Some(1);
        ctx.abi.n_extent = Some(8);
        ctx.abi.k_extent = Some(32);
        ctx.abi.tensor_dtypes.insert(TensorId(0), DType::F32);
        ctx.abi.tensor_dtypes.insert(TensorId(2), DType::F32);
        ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
        ctx.abi.tensor_ordinals.insert(TensorId(1), 1);
        ctx.abi.tensor_ordinals.insert(TensorId(2), 2);
        ctx.abi.tensor_extents
            .insert(TensorId(1), vec![SymExpr::Const(8), SymExpr::Const(32)]);

        let cpu = CpuSimdEmitter::new(CpuIsa::X86Avx512Vnni, "mjwtus_4_case");
        lower_scheduled_kernel(&cpu, &kernel, &ctx).expect("lower");
        let c_src = cpu.finish_c_source();

        let mut mem = CpuExecMemory::new();
        mem.set_bytes(0, x_bytes.clone());
        mem.set_bytes(1, w_f32_row0.clone());
        mem.set_bytes(2, vec![0u8; 8 * 4]);
        cpu.execute(&mut mem, &CpuExecParams::default())
            .expect("execute");
        let out0 = f32::from_le_bytes(mem.bytes(2).unwrap()[0..4].try_into().unwrap());
        (out0, c_src)
    };

    // 1. WideF32 under Standard: must NOT quantize activations -> exact 0.25!
    let (y_wide, c_wide) = run_case(
        PrecisionContract::default_fidelity_margin(),
        QuantAccumulationAdmission::WideF32,
    );
    assert!(
        (y_wide - 0.25).abs() < 1e-6,
        "mjwtus #4: WideF32 must preserve [127, 0.25]·[0, 1] == 0.25, got {y_wide}"
    );
    assert!(
        !c_wide.contains("sv_quantize_subblock_i8(u64_"),
        "mjwtus #4: WideF32 must not emit QuantizeSubblockI8"
    );

    // 2. Exact even if QuantizedActI8 requested: must NOT quantize activations -> exact 0.25!
    let (y_exact, c_exact) =
        run_case(PrecisionContract::Exact, QuantAccumulationAdmission::QuantizedActI8);
    assert!(
        (y_exact - 0.25).abs() < 1e-6,
        "mjwtus #4: Exact must preserve [127, 0.25]·[0, 1] == 0.25, got {y_exact}"
    );
    assert!(
        !c_exact.contains("sv_quantize_subblock_i8(u64_"),
        "mjwtus #4: Exact must not emit QuantizeSubblockI8"
    );

    // 3. Standard + QuantizedActI8: opts in to dp4a path AND rebases in 64-bit (`mul_wide` / `add_base_u64`).
    let (y_q8, c_q8) = run_case(
        PrecisionContract::default_fidelity_margin(),
        QuantAccumulationAdmission::QuantizedActI8,
    );
    assert_eq!(
        y_q8, 0.0,
        "mjwtus #4: explicit QuantizedActI8 opts in to int8 activation quantization (0.25 rounds to 0)"
    );
    let body = c_q8
        .split_once("void mjwtus_4_case__cta(")
        .map(|(_, r)| r)
        .unwrap_or(&c_q8);
    assert!(
        body.contains("sv_quantize_subblock_i8("),
        "mjwtus #3/#4: QuantizedActI8 must emit sv_quantize_subblock_i8"
    );
    assert!(
        body.contains("sv_mul_u64(") || body.contains("uint64_t)u32_"),
        "mjwtus #3: Rows8 dp4a must rebase subblock weight & activation offsets in 64-bit:\n{body}"
    );
}

/// m8dhdn #1 witness:
/// 1. Byte-MSB-zero dataflow must run to a true fixed point so a loop-carried
///    register that becomes `0x8080_8080` after iteration 0 never falsely emits
///    unsigned-byte `sv_dp4a_u7s8_s32`.
/// 2. Scalar dot & VNNI bias shift use defined `uint32_t` modular arithmetic.
#[test]
fn mjwtus_5_m8dhdn_1_vnni_msb0_fixed_point_and_defined_modular_dp4a() {
    use crate::cpu::{CpuIsa, CpuSimdEmitter};

    let b = CpuSimdEmitter::new(CpuIsa::X86Avx512Vnni, "m8dhdn_1_fp");
    let r0 = b.const_u32(0x0101_0101); // initially MSB == 0
    let r1 = b.const_u32(0x0101_0101);
    let r2 = b.const_u32(0x0101_0101);
    let acc_f = b.const_f32(0.0);
    let neg_word = b.const_u32(0x8080_8080);
    // 3-step loop-carried chain: needs >2 passes to propagate poison from r2 -> r0 -> r1!
    b.for_loop_u32(b.const_u32(0), b.const_u32(4), b.const_u32(1), None, |b, _| {
        let dot = b.dp4a_s32(r1, b.const_u32(0x0101_0101), b.const_s32(0))?;
        b.assign_f32(acc_f, b.add_f32(acc_f, b.cvt_s32_to_f32(dot)));
        b.assign_u32(r1, r0);
        b.assign_u32(r0, r2);
        b.assign_u32(r2, neg_word);
        Ok(())
    })
    .expect("for loop");
    let out = b.load_buf_base(0);
    b.st_global_f32(out, b.const_u32(0), acc_f);

    let c_src = b.finish_c_source();
    let body = c_src
        .split_once("void m8dhdn_1_fp__cta(")
        .map(|(_, r)| r)
        .unwrap_or(&c_src);
    assert!(
        !body.contains("sv_dp4a_u7s8_s32"),
        "m8dhdn #1: loop-carried 0x80808080 must poison msb0 at fixed point, not emit sv_dp4a_u7s8_s32:\n{body}"
    );
    assert!(
        c_src.contains("(int32_t)((uint32_t)b_sum << 7u)"),
        "m8dhdn #1: sv_dp4a_s32_ub must use unsigned left shift to avoid C UB"
    );
    assert!(
        c_src.contains("uint32_t sum = (uint32_t)acc;"),
        "m8dhdn #1: sv_dp4a_s32_scalar must use unsigned modular accumulation"
    );
}

/// m8dhdn #2 witness: `QuantizeSubblockI8` must handle tiny finite subnormal
/// `amax` (e.g. `2^-125` where `127.0f / amax` overflows to `+Inf`) identically
/// in CPU VM (`interp.rs`) and native C (`c_emit.rs`), producing clamped `127`.
#[test]
fn mjwtus_6_m8dhdn_2_quantize_subblock_i8_tiny_subnormal_parity() {
    use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};

    #[cfg(target_arch = "aarch64")]
    let isa = CpuIsa::ArmNeonSdot;
    #[cfg(not(target_arch = "aarch64"))]
    let isa = CpuIsa::X86Avx512Vnni;

    let b = CpuSimdEmitter::new(isa, "m8dhdn_2_tiny_amax");
    let x_base = b.load_buf_base(0);
    let out_q = b.load_buf_base(1);
    let (q4, _sc, _sum) = b
        .quantize_subblock_i8(x_base, b.const_u32(0), DType::F32, 16, true)
        .expect("cpu quantize_subblock_i8");
    for (i, w) in q4.iter().enumerate() {
        b.st_global_u32(out_q, b.const_u32((i * 4) as u32), *w);
    }

    let tiny = f32::from_bits(0x0100_0000); // 2^-125: 127.0 / tiny overflows F32!
    assert!(tiny > 0.0 && (127.0f32 / tiny).is_infinite());
    let mut x_vals = [0.0f32; 16];
    x_vals[0] = tiny;
    x_vals[1] = -tiny;
    x_vals[2] = tiny * 0.5;
    let mut x_bytes = Vec::with_capacity(16 * 4);
    for v in x_vals {
        x_bytes.extend_from_slice(&v.to_le_bytes());
    }

    // 1. CPU VM execution
    let mut vm_mem = CpuExecMemory::new();
    vm_mem.set_bytes(0, x_bytes.clone());
    vm_mem.set_bytes(1, vec![0u8; 16]);
    b.execute(&mut vm_mem, &CpuExecParams::default())
        .expect("vm execute");
    let vm_out = vm_mem.bytes(1).unwrap().to_vec();
    assert_eq!(vm_out[0] as i8, 127, "VM must quantize +tiny to +127");
    assert_eq!(vm_out[1] as i8, -127, "VM must quantize -tiny to -127");
    assert_eq!(vm_out[2] as i8, 64, "VM must quantize +0.5*tiny to 64 (ties-to-even)");

    // 2. Native C execution parity
    let compiled = b.compile_native().expect("compile native m8dhdn_2");
    let mut nat_mem = CpuExecMemory::new();
    nat_mem.set_bytes(0, x_bytes);
    nat_mem.set_bytes(1, vec![0u8; 16]);
    compiled
        .execute_memory(&mut nat_mem, &CpuExecParams::default())
        .expect("native execute");
    assert_eq!(
        nat_mem.bytes(1).unwrap(),
        vm_out.as_slice(),
        "m8dhdn #2: native C and CPU VM QuantizeSubblockI8 must match bit-for-bit on tiny subnormal amax"
    );
}

/// m8dhdn #3 witness: AVX-512 `sv_exp2_f32` must preserve `NaN` (never clamp
/// `NaN` to `128.0f -> +Inf`), and `set_exact_math(true)` must emit `sv_exp2_f32_exact`.
#[test]
fn mjwtus_7_m8dhdn_3_avx512_exp2_nan_preservation_and_exact_admission() {
    use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};

    #[cfg(target_arch = "aarch64")]
    let isa = CpuIsa::ArmNeonSdot;
    #[cfg(not(target_arch = "aarch64"))]
    let isa = CpuIsa::X86Avx512Vnni;

    // 1. Standard mode: AVX-512 helper preserves NaN via `_CMP_UNORD_Q` + `_mm512_mask_mov_ps`.
    let b_std = CpuSimdEmitter::new(isa, "m8dhdn_3_std");
    let in_b = b_std.load_buf_base(0);
    let out_b = b_std.load_buf_base(1);
    let x = b_std.ld_global_f32(in_b, b_std.const_u32(0));
    b_std.st_global_f32(out_b, b_std.const_u32(0), b_std.exp2_f32(x));
    let c_std = b_std.finish_c_source();
    assert!(
        c_std.contains("_mm512_cmp_ps_mask(va, va, _CMP_UNORD_Q)")
            && c_std.contains("_mm512_mask_mov_ps(r, (__mmask16)(km & nan_m), va)"),
        "m8dhdn #3: AVX-512 sv_exp2_f32 must preserve NaN"
    );
    let compiled_std = b_std.compile_native().expect("compile std exp2");
    let mut mem = CpuExecMemory::new();
    mem.set_bytes(0, f32::NAN.to_le_bytes().to_vec());
    mem.set_bytes(1, vec![0u8; 4]);
    compiled_std
        .execute_memory(&mut mem, &CpuExecParams::default())
        .expect("exec std exp2");
    let got_nan = f32::from_le_bytes(mem.bytes(1).unwrap()[0..4].try_into().unwrap());
    assert!(got_nan.is_nan(), "m8dhdn #3: exp2(NaN) must return NaN, got {got_nan}");

    // 2. Exact mode: emits `sv_exp2_f32_exact` calling `exp2f`.
    let b_exact = CpuSimdEmitter::new(CpuIsa::X86Avx512Vnni, "m8dhdn_3_exact");
    b_exact.set_exact_math(true);
    let in_e = b_exact.load_buf_base(0);
    let out_e = b_exact.load_buf_base(1);
    let xe = b_exact.ld_global_f32(in_e, b_exact.const_u32(0));
    b_exact.st_global_f32(out_e, b_exact.const_u32(0), b_exact.exp2_f32(xe));
    let c_exact = b_exact.finish_c_source();
    let exact_body = c_exact
        .split_once("void m8dhdn_3_exact__cta(")
        .map(|(_, r)| r)
        .unwrap_or(&c_exact);
    assert!(
        exact_body.contains("sv_exp2_f32_exact("),
        "m8dhdn #3: Exact admission must emit sv_exp2_f32_exact:\n{exact_body}"
    );
}

/// m9nrtr #1 witness: CTA-coop carry reductions must prove pairwise cross-iteration
/// disjointness across all store sites targeting the same/aliased StorageId (and
/// conservatively reject unknown storages), while admitting single-site or identical-index
/// stores to a distinct StorageId.
#[test]
fn m9nrtr_1_cta_coop_reduction_cross_site_and_aliased_storage_disjointness() {
    use super::cta_coop::detect_multi_carry_reduction;
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_loop_ir::{
        AxisId, Block, ControlScopeId, PureBinaryOp, PureExpr, Stmt, StmtId, StorageId, SymExpr,
        TensorId, ValId, WorkDomainId,
    };
    use seismic_schedule::ReductionOrder;

    let loop_ax = AxisId(0);
    let acc_carry = ValId(1);
    let loaded = ValId(2);
    let next_acc = ValId(3);
    let carries = vec![(
        acc_carry,
        DType::F32,
        PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
        PureExpr::Val(next_acc),
    )];

    let make_body = |extra_stores: Vec<Stmt>| Block {
        scope: ControlScopeId(1),
        domain: WorkDomainId(1),
        params: vec![],
        stmts: {
            let mut stmts = vec![
                (
                    StmtId(1),
                    Stmt::Load {
                        scope: ControlScopeId(1),
                        dst: loaded,
                        tensor: TensorId(0),
                        indices: vec![PureExpr::Axis(loop_ax)],
                        dtype: DType::F32,
                        component: None,
                    },
                ),
                (
                    StmtId(2),
                    Stmt::Let {
                        dst: next_acc,
                        dtype: DType::F32,
                        expr: PureExpr::Binary {
                            op: PureBinaryOp::Add,
                            lhs: Box::new(PureExpr::Val(acc_carry)),
                            rhs: Box::new(PureExpr::Val(loaded)),
                            dtype: DType::F32,
                        },
                    },
                ),
            ];
            for (k, s) in extra_stores.into_iter().enumerate() {
                stmts.push((StmtId(10 + k as u32), s));
            }
            stmts
        },
        yields: vec![],
        local_scratches: Vec::new(),
    };

    let mut distinct_storages = HashMap::new();
    distinct_storages.insert(TensorId(0), StorageId(0));
    distinct_storages.insert(TensorId(1), StorageId(1));
    distinct_storages.insert(TensorId(2), StorageId(2));

    // 1. Cross-site WAW hazard: `dst[i, 0] = 1` then `dst[1, i] = 2` writes `dst[1, 0]`
    // in opposite order when parallelized across CTA lanes -> MUST be rejected!
    let cross_site_body = make_body(vec![
        Stmt::Store {
            scope: ControlScopeId(1),
            tensor: TensorId(1),
            indices: vec![
                PureExpr::Axis(loop_ax),
                PureExpr::Const(ReferenceScalar::U32(0)),
            ],
            value: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
        },
        Stmt::Store {
            scope: ControlScopeId(1),
            tensor: TensorId(1),
            indices: vec![
                PureExpr::Const(ReferenceScalar::U32(1)),
                PureExpr::Axis(loop_ax),
            ],
            value: PureExpr::Const(ReferenceScalar::F32(2.0f32.to_bits())),
        },
    ]);
    let mut distinct_ctx = LoweringContext::default();
    distinct_ctx.index = ProgramIndex::builder()
        .tensor_storages(distinct_storages.clone())
        .build();
    assert!(
        detect_multi_carry_reduction(
            loop_ax,
            &SymExpr::Const(1),
            &cross_site_body,
            &carries,
            ReductionOrder::AssociativeTree,
            &distinct_ctx,
        )
        .is_none(),
        "m9nrtr #1: cross-site stores `dst[i, 0]` and `dst[1, i]` must be rejected"
    );

    // 2. Aliased tensors sharing StorageId(1): `dst_a[i] = 1` and `dst_b[i] = 2` -> rejected!
    let mut aliased_ctx = LoweringContext::default();
    aliased_ctx.index = std::mem::take(&mut aliased_ctx.index).into_builder().tensor_storage(TensorId(0), StorageId(0)).build();
    aliased_ctx.index = std::mem::take(&mut aliased_ctx.index).into_builder().tensor_storage(TensorId(1), StorageId(1)).build();
    aliased_ctx.index = std::mem::take(&mut aliased_ctx.index).into_builder().tensor_storage(TensorId(2), StorageId(1)).build();
    let aliased_store_body = make_body(vec![
        Stmt::Store {
            scope: ControlScopeId(1),
            tensor: TensorId(1),
            indices: vec![PureExpr::Axis(loop_ax)],
            value: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
        },
        Stmt::Store {
            scope: ControlScopeId(1),
            tensor: TensorId(2),
            indices: vec![PureExpr::Axis(loop_ax)],
            value: PureExpr::Const(ReferenceScalar::F32(2.0f32.to_bits())),
        },
    ]);
    assert!(
        detect_multi_carry_reduction(
            loop_ax,
            &SymExpr::Const(1),
            &aliased_store_body,
            &carries,
            ReductionOrder::AssociativeTree,
            &aliased_ctx,
        )
        .is_none(),
        "m9nrtr #1: stores to aliased tensors sharing StorageId must be rejected"
    );

    // 3. Unknown storage (empty map) falls back conservatively to aliased -> rejected!
    let single_store_body = make_body(vec![Stmt::Store {
        scope: ControlScopeId(1),
        tensor: TensorId(1),
        indices: vec![PureExpr::Axis(loop_ax)],
        value: PureExpr::Val(loaded),
    }]);
    assert!(
        detect_multi_carry_reduction(
            loop_ax,
            &SymExpr::Const(1),
            &single_store_body,
            &carries,
            ReductionOrder::AssociativeTree,
            &LoweringContext::default(),
        )
        .is_none(),
        "m9nrtr #1: unknown StorageId must fall back conservatively to aliased"
    );

    // 4. Distinct storages with a single store or identical-index stores -> admitted!
    let identical_site_body = make_body(vec![
        Stmt::Store {
            scope: ControlScopeId(1),
            tensor: TensorId(1),
            indices: vec![
                PureExpr::Axis(loop_ax),
                PureExpr::Const(ReferenceScalar::U32(0)),
            ],
            value: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
        },
        Stmt::Store {
            scope: ControlScopeId(1),
            tensor: TensorId(1),
            indices: vec![
                PureExpr::Axis(loop_ax),
                PureExpr::Const(ReferenceScalar::U32(0)),
            ],
            value: PureExpr::Val(loaded),
        },
    ]);
    assert!(
        detect_multi_carry_reduction(
            loop_ax,
            &SymExpr::Const(1),
            &identical_site_body,
            &carries,
            ReductionOrder::AssociativeTree,
            &distinct_ctx,
        )
        .is_some(),
        "m9nrtr #1: identical-index disjoint stores on distinct StorageId must remain admitted"
    );
}

/// m9nrtr #2 witness: `LoadAcquireU64` lane-0 broadcast through CTA barriers must
/// ONLY fire when address indices are CTA-uniform, control flow is CTA-uniform, and
/// full CTA participates; lane-divergent indices or lane-divergent `Stmt::If` guards
/// must retain per-lane `load_acquire_u64` with zero broadcast barriers.
#[test]
fn m9nrtr_2_load_acquire_u64_broadcast_guards_uniformity() {
    use super::env::{LowerEnv, LoweringContext};
    use super::expr::lower_stmt;
    use crate::msl::{MslEmitter, MslVersion};
    use seismic_lang::intrinsics::AtomicOp;
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_loop_ir::{
        AxisId, Block, ControlScopeId, MemoryOrdering, PureBinaryOp, PureExpr, Stmt, StmtId,
        SyncScope, TensorId, ValId, WorkDomainId,
    };

    let make_ctx = || {
        let mut ctx = LoweringContext::default();
        ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
        ctx.abi.tensor_dtypes.insert(TensorId(0), DType::U64);
        ctx.abi.tensor_extents
            .insert(TensorId(0), vec![seismic_loop_ir::SymExpr::Const(64)]);
        ctx.abi.block_dim_x = Some(64);
        ctx
    };

    let lower_case = |stmt: &Stmt, bind_nu_axis: bool| -> String {
        let ctx = make_ctx();
        let emitter = MslEmitter::new(MslVersion::Metal3_2, "m9nrtr_2", ctx.direct_launch_abi());
        let env = LowerEnv::new(&ctx);
        env.ensure_cta_reduce_smem_base(&emitter, 2);
        env.set_cta_coop_mode(true);
        if bind_nu_axis {
            env.insert_axis(AxisId(7), emitter.tid_x());
            env.set_axis_non_uniform(AxisId(7), true);
        }
        lower_stmt(&emitter, stmt, &env).expect("lower m9nrtr_2");
        emitter.finish()
    };

    // 1. Uniform address + uniform control -> emits lane-0 SMEM broadcast with barriers.
    let uniform_stmt = Stmt::Atomic {
        scope_id: ControlScopeId(1),
        dst_val: ValId(1),
        op: AtomicOp::LoadAcquireU64,
        tensor: TensorId(0),
        indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
        args: vec![],
        ordering: MemoryOrdering::Acquire,
        scope: SyncScope::Device,
        dtype: DType::U64,
        slot_view: None,
    };
    let msl_uniform = lower_case(&uniform_stmt, false);
    assert!(
        msl_uniform.contains("threadgroup_barrier("),
        "m9nrtr #2: CTA-uniform LoadAcquireU64 must keep lane-0 broadcast:\n{msl_uniform}"
    );

    // 2. Lane-divergent index (`map[tid_axis]`) -> NO broadcast barriers!
    let divergent_idx_stmt = Stmt::Atomic {
        scope_id: ControlScopeId(1),
        dst_val: ValId(2),
        op: AtomicOp::LoadAcquireU64,
        tensor: TensorId(0),
        indices: vec![PureExpr::Axis(AxisId(7))],
        args: vec![],
        ordering: MemoryOrdering::Acquire,
        scope: SyncScope::Device,
        dtype: DType::U64,
        slot_view: None,
    };
    let msl_div_idx = lower_case(&divergent_idx_stmt, true);
    assert!(
        !msl_div_idx.contains("threadgroup_barrier("),
        "m9nrtr #2: lane-divergent index LoadAcquireU64 must NOT emit CTA broadcast barriers:\n{msl_div_idx}"
    );

    // 3. Uniform index inside lane-divergent `Stmt::If` (`if tid_axis == 0`) -> NO broadcast barriers!
    let divergent_if_stmt = Stmt::If {
        cond: PureExpr::Binary {
            op: PureBinaryOp::Eq,
            lhs: Box::new(PureExpr::Axis(AxisId(7))),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(0))),
            dtype: DType::Bool,
        },
        then_block: Block {
            scope: ControlScopeId(2),
            domain: WorkDomainId(2),
            params: vec![],
            stmts: vec![(StmtId(1), uniform_stmt)],
            yields: vec![],
            local_scratches: Vec::new(),
        },
        else_block: Block {
            scope: ControlScopeId(3),
            domain: WorkDomainId(3),
            params: vec![],
            stmts: vec![],
            yields: vec![],
            local_scratches: Vec::new(),
        },
        joins: vec![],
    };
    let msl_div_if = lower_case(&divergent_if_stmt, true);
    assert!(
        !msl_div_if.contains("threadgroup_barrier("),
        "m9nrtr #2: LoadAcquireU64 inside lane-divergent Stmt::If must NOT emit CTA broadcast barriers:\n{msl_div_if}"
    );
}

#[test]
fn mvpwnk_2_cta_v4_scan_rejects_lossy_cast_and_uses_64bit_addr() {
    use super::cta_coop::try_lower_cta_coop_carry_for;
    use super::env::{LowerEnv, LoweringContext};
    use crate::ptx::{PtxArch, PtxEmitter};
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_lang::types::DType;
    use seismic_loop_ir::{
        AxisId, Block, ControlScopeId, PureBinaryOp, PureExpr, Stmt, StmtId, StorageId, SymExpr,
        TensorId, ValId, WorkDomainId,
    };

    let build_ptx = |index_expr: PureExpr| -> String {
        let loop_ax = AxisId(0);
        let acc = ValId(0);
        let loaded = ValId(1);
        let next = ValId(2);
        let body = Block {
            scope: ControlScopeId(1),
            domain: WorkDomainId(1),
            params: vec![],
            stmts: vec![
                (
                    StmtId(1),
                    Stmt::Load {
                        scope: ControlScopeId(1),
                        dst: loaded,
                        tensor: TensorId(0),
                        indices: vec![index_expr],
                        dtype: DType::F32,
                        component: None,
                    },
                ),
                (
                    StmtId(2),
                    Stmt::Let {
                        dst: next,
                        dtype: DType::F32,
                        expr: PureExpr::Binary {
                            op: PureBinaryOp::Add,
                            lhs: Box::new(PureExpr::Val(acc)),
                            rhs: Box::new(PureExpr::Val(loaded)),
                            dtype: DType::F32,
                        },
                    },
                ),
            ],
            yields: vec![],
            local_scratches: Vec::new(),
        };
        let carries = vec![(
            acc,
            DType::F32,
            PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
            PureExpr::Val(next),
        )];
        let mut ctx = LoweringContext::default();
        ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
        ctx.abi.tensor_dtypes.insert(TensorId(0), DType::F32);
        ctx.abi.tensor_elem_bytes.insert(TensorId(0), 4);
        ctx.abi.tensor_extents
            .insert(TensorId(0), vec![SymExpr::Const(4096)]);
        ctx.index = std::mem::take(&mut ctx.index).into_builder().tensor_storage(TensorId(0), StorageId(0)).build();
        ctx.abi.block_dim_x = Some(64);
        let ptx = PtxEmitter::new(PtxArch::Sm120, "mvpwnk_2_scan", ctx.direct_launch_abi());
        let env = LowerEnv::new(&ctx);
        env.set_cta_coop_mode(true);
        let _ = env.ensure_cta_reduce_smem_base(&ptx, 64);
        let lowered = try_lower_cta_coop_carry_for(
            &ptx,
            loop_ax,
            &SymExpr::Const(0),
            ptx.const_u32(0),
            ptx.const_u32(4096),
            &SymExpr::Const(4096),
            &SymExpr::Const(1),
            &carries,
            &body,
            &env,
        )
        .expect("lower cta coop reduction");
        assert!(lowered, "expected CTA-coop reduction to lower");
        ptx.finish()
    };

    // 1. Lossy cast `u32(f32(i))` must NOT be vectorized to `ld.global.v4.u32`.
    let lossy_idx = PureExpr::Cast {
        arg: Box::new(PureExpr::Cast {
            arg: Box::new(PureExpr::Axis(AxisId(0))),
            from: DType::U32,
            to: DType::F32,
        }),
        from: DType::F32,
        to: DType::U32,
    };
    let ptx_lossy = build_ptx(lossy_idx);
    assert!(
        !ptx_lossy.contains("ld.global.v4.u32"),
        "mvpwnk #2: lossy u32(f32(i)) index must NOT use v4.u32 vector scan:\n{ptx_lossy}"
    );

    // 2. Direct bare `Axis(0)` index uses `ld.global.v4.u32` with 64-bit byte address (`mul.wide.u32`).
    let ptx_direct = build_ptx(PureExpr::Axis(AxisId(0)));
    assert!(
        ptx_direct.contains("ld.global.v4.u32"),
        "mvpwnk #2: direct axis scan should emit ld.global.v4.u32:\n{ptx_direct}"
    );
    assert!(
        ptx_direct.contains("mul.wide.u32"),
        "mvpwnk #2: v4.u32 vector scan must compute vec_idx * 16 in 64-bit (mul.wide.u32), not 32-bit shl:\n{ptx_direct}"
    );
}

#[test]
fn mvpwnk_3_swar_dot_carry_def_provenance() {
    use super::coop_primitives::CtaReduceOp;
    use super::cta_coop::CtaCarryReduction;
    use super::decode::detect_quantized_dot_plan;
    use super::env::{LowerEnv, LoweringContext};
    use crate::cpu::CpuSimdEmitter;
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_lang::types::DType;
    use seismic_loop_ir::{
        AxisId, Block, ControlScopeId, PureExpr, RegionParam, RegionValue, Stmt, StmtId, SymExpr,
        TensorId, ValId, WorkDomainId,
    };
    use seismic_operand::OperandFormat;

    let q4_fmt = OperandFormat::from_registry_name("gguf_q8_0").expect("gguf_q8_0 format");
    let mut ctx = LoweringContext::default();
    ctx.abi.tensor_dtypes.insert(TensorId(0), DType::F32);
    ctx.abi.tensor_extents
        .insert(TensorId(0), vec![SymExpr::Const(64)]);
    ctx.abi.tensor_formats.insert(TensorId(1), q4_fmt.clone());
    ctx.abi.tensor_extents
        .insert(TensorId(1), vec![SymExpr::Const(64)]);
    ctx.abi.tensor_formats.insert(TensorId(2), q4_fmt);
    ctx.abi.tensor_extents
        .insert(TensorId(2), vec![SymExpr::Const(64)]);
    let env: LowerEnv<'_, CpuSimdEmitter> = LowerEnv::new(&ctx);

    let ax = AxisId(0);
    let acc = ValId(0);
    let vx = ValId(1);
    let vw1 = ValId(2);
    let vw2 = ValId(3);
    let va = ValId(4);
    let vb = ValId(5);
    let vj = ValId(6);
    let plan = vec![CtaCarryReduction::Scalar {
        carry_idx: 0,
        op: CtaReduceOp::F32Add,
    }];

    // 1. Diamond `If`: `a = fma(x, w1, acc); b = fma(x, w2, acc); j = if true { a } else { b }`
    //    MUST be rejected (conflicting pre-If carry defs).
    let diamond_body = Block {
        scope: ControlScopeId(1),
        domain: WorkDomainId(1),
        params: vec![],
        stmts: vec![
            (
                StmtId(1),
                Stmt::Load {
                    scope: ControlScopeId(1),
                    dst: vx,
                    tensor: TensorId(0),
                    indices: vec![PureExpr::Axis(ax)],
                    dtype: DType::F32,
                    component: None,
                },
            ),
            (
                StmtId(2),
                Stmt::Load {
                    scope: ControlScopeId(1),
                    dst: vw1,
                    tensor: TensorId(1),
                    indices: vec![PureExpr::Axis(ax)],
                    dtype: DType::F32,
                    component: None,
                },
            ),
            (
                StmtId(3),
                Stmt::Load {
                    scope: ControlScopeId(1),
                    dst: vw2,
                    tensor: TensorId(2),
                    indices: vec![PureExpr::Axis(ax)],
                    dtype: DType::F32,
                    component: None,
                },
            ),
            (
                StmtId(4),
                Stmt::Let {
                    dst: va,
                    dtype: DType::F32,
                    expr: PureExpr::Fma {
                        a: Box::new(PureExpr::Val(vx)),
                        b: Box::new(PureExpr::Val(vw1)),
                        c: Box::new(PureExpr::Val(acc)),
                        dtype: DType::F32,
                    },
                },
            ),
            (
                StmtId(5),
                Stmt::Let {
                    dst: vb,
                    dtype: DType::F32,
                    expr: PureExpr::Fma {
                        a: Box::new(PureExpr::Val(vx)),
                        b: Box::new(PureExpr::Val(vw2)),
                        c: Box::new(PureExpr::Val(acc)),
                        dtype: DType::F32,
                    },
                },
            ),
            (
                StmtId(6),
                Stmt::If {
                    cond: PureExpr::Const(ReferenceScalar::Bool(true)),
                    then_block: Block {
                        scope: ControlScopeId(2),
                        domain: WorkDomainId(1),
                        params: vec![],
                        stmts: vec![],
                        yields: vec![],
                        local_scratches: Vec::new(),
                    },
                    else_block: Block {
                        scope: ControlScopeId(3),
                        domain: WorkDomainId(1),
                        params: vec![],
                        stmts: vec![],
                        yields: vec![],
                        local_scratches: Vec::new(),
                    },
                    joins: vec![(
                        RegionParam::Scalar(vj, DType::F32),
                        RegionValue::Scalar(PureExpr::Val(va), DType::F32),
                        RegionValue::Scalar(PureExpr::Val(vb), DType::F32),
                    )],
                },
            ),
        ],
        yields: vec![],
        local_scratches: Vec::new(),
    };
    let carries_diamond = vec![(
        acc,
        DType::F32,
        PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
        PureExpr::Val(vj),
    )];
    assert!(
        detect_quantized_dot_plan(
            ax,
            &SymExpr::Const(0),
            &SymExpr::Const(1),
            &diamond_body,
            &carries_diamond,
            &plan,
            &env,
        )
        .is_none(),
        "mvpwnk #3: diamond If joining two distinct pre-If fma defs must be rejected"
    );

    // 2. Dead fma `va` followed by live `vb` yielded as carry: plan must contain ONLY `vb` (TensorId(2)).
    let dead_fma_body = Block {
        scope: ControlScopeId(1),
        domain: WorkDomainId(1),
        params: vec![],
        stmts: diamond_body.stmts[..5].to_vec(),
        yields: vec![],
        local_scratches: Vec::new(),
    };
    let carries_dead = vec![(
        acc,
        DType::F32,
        PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
        PureExpr::Val(vb),
    )];
    let qplan = detect_quantized_dot_plan(
        ax,
        &SymExpr::Const(0),
        &SymExpr::Const(1),
        &dead_fma_body,
        &carries_dead,
        &plan,
        &env,
    )
    .expect("dead fma should still plan live carry chain");
    assert_eq!(
        qplan.weight_tensors(),
        vec![TensorId(2)],
        "mvpwnk #3: dead fma (TensorId(1)) must NOT be accumulated"
    );
}

#[test]
fn mvpwnk_4_swar_dot_dense_act_stride_and_alignment() {
    use super::coop_primitives::CtaReduceOp;
    use super::cta_coop::{try_lower_cta_coop_carry_for, CtaCarryReduction};
    use super::decode::detect_quantized_dot_plan;
    use super::env::{LowerEnv, LoweringContext};
    use crate::cpu::CpuSimdEmitter;
    use crate::ptx::{PtxArch, PtxEmitter};
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_lang::types::DType;
    use seismic_loop_ir::{
        AxisId, Block, ControlScopeId, PureExpr, Stmt, StmtId, StorageId, SymExpr, TensorId, ValId,
        WorkDomainId,
    };
    use seismic_operand::OperandFormat;

    let q4_fmt = OperandFormat::from_registry_name("gguf_q8_0").expect("gguf_q8_0 format");
    let ax = AxisId(0);
    let row_ax = AxisId(1);
    let acc = ValId(0);
    let vx = ValId(1);
    let vw = ValId(2);
    let vnext = ValId(3);
    let body = Block {
        scope: ControlScopeId(1),
        domain: WorkDomainId(1),
        params: vec![],
        stmts: vec![
            (
                StmtId(1),
                Stmt::Load {
                    scope: ControlScopeId(1),
                    dst: vx,
                    tensor: TensorId(0),
                    indices: vec![PureExpr::Axis(row_ax), PureExpr::Axis(ax)],
                    dtype: DType::F32,
                    component: None,
                },
            ),
            (
                StmtId(2),
                Stmt::Load {
                    scope: ControlScopeId(1),
                    dst: vw,
                    tensor: TensorId(1),
                    indices: vec![PureExpr::Axis(ax)],
                    dtype: DType::F32,
                    component: None,
                },
            ),
            (
                StmtId(3),
                Stmt::Let {
                    dst: vnext,
                    dtype: DType::F32,
                    expr: PureExpr::Fma {
                        a: Box::new(PureExpr::Val(vx)),
                        b: Box::new(PureExpr::Val(vw)),
                        c: Box::new(PureExpr::Val(acc)),
                        dtype: DType::F32,
                    },
                },
            ),
        ],
        yields: vec![],
        local_scratches: Vec::new(),
    };
    let carries = vec![(
        acc,
        DType::F32,
        PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
        PureExpr::Val(vnext),
    )];
    let plan = vec![CtaCarryReduction::Scalar {
        carry_idx: 0,
        op: CtaReduceOp::F32Add,
    }];

    // 1. Non-unit innermost stride (stride = 2) MUST be rejected by detect_quantized_dot_plan.
    let mut ctx_strided = LoweringContext::default();
    ctx_strided.abi.tensor_dtypes.insert(TensorId(0), DType::F32);
    ctx_strided
        .abi.tensor_extents
        .insert(TensorId(0), vec![SymExpr::Const(4), SymExpr::Const(64)]);
    ctx_strided
        .abi.tensor_strides
        .insert(TensorId(0), vec![SymExpr::Const(128), SymExpr::Const(2)]);
    ctx_strided.abi.tensor_formats.insert(TensorId(1), q4_fmt.clone());
    ctx_strided
        .abi.tensor_extents
        .insert(TensorId(1), vec![SymExpr::Const(64)]);
    let env_strided: LowerEnv<'_, CpuSimdEmitter> = LowerEnv::new(&ctx_strided);
    assert!(
        detect_quantized_dot_plan(
            ax,
            &SymExpr::Const(0),
            &SymExpr::Const(1),
            &body,
            &carries,
            &plan,
            &env_strided,
        )
        .is_none(),
        "mvpwnk #4: non-unit innermost stride dense activation must be rejected"
    );

    // 2. Unproven origin alignment OR non-16B-multiple row stride [65, 1] must NOT emit ld.global.v4.u32.
    let lower_ptx = |origin_aligned: bool, row_stride: i64| -> String {
        let mut ctx = LoweringContext::default();
        ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
        ctx.abi.tensor_ordinals.insert(TensorId(1), 1);
        ctx.abi.tensor_dtypes.insert(TensorId(0), DType::F32);
        ctx.abi.tensor_elem_bytes.insert(TensorId(0), 4);
        ctx.abi.tensor_extents
            .insert(TensorId(0), vec![SymExpr::Const(4), SymExpr::Const(64)]);
        ctx.abi.tensor_strides
            .insert(TensorId(0), vec![SymExpr::Const(row_stride), SymExpr::Const(1)]);
        ctx.index = std::mem::take(&mut ctx.index).into_builder().tensor_storage(TensorId(0), StorageId(0)).build();
        if origin_aligned {
            ctx.abi.tensor_origin_aligned_16b.insert(TensorId(0));
        }
        ctx.abi.tensor_formats.insert(TensorId(1), q4_fmt.clone());
        ctx.abi.tensor_extents
            .insert(TensorId(1), vec![SymExpr::Const(64)]);
        ctx.index = std::mem::take(&mut ctx.index).into_builder().tensor_storage(TensorId(1), StorageId(1)).build();
        ctx.abi.block_dim_x = Some(32);
        let ptx = PtxEmitter::new(PtxArch::Sm120, "mvpwnk_4_align", ctx.direct_launch_abi());
        let env = LowerEnv::new(&ctx);
        env.set_cta_coop_mode(true);
        env.insert_axis(row_ax, ptx.ctaid_x());
        let _ = env.ensure_cta_reduce_smem_base(&ptx, 64);
        try_lower_cta_coop_carry_for(
            &ptx,
            ax,
            &SymExpr::Const(0),
            ptx.const_u32(0),
            ptx.const_u32(64),
            &SymExpr::Const(64),
            &SymExpr::Const(1),
            &carries,
            &body,
            &env,
        )
        .expect("lower swar dot");
        ptx.finish()
    };

    let ptx_unproven_origin = lower_ptx(false, 64);
    assert!(
        !ptx_unproven_origin.contains(".v4.u32"),
        "mvpwnk #4: unproven origin alignment must NOT emit v4.u32 load:\n{ptx_unproven_origin}"
    );
    let ptx_unaligned_stride = lower_ptx(true, 65);
    assert!(
        !ptx_unaligned_stride.contains(".v4.u32"),
        "mvpwnk #4: row stride 65*4=260B (not % 16) must NOT emit v4.u32 load:\n{ptx_unaligned_stride}"
    );
    let ptx_aligned = lower_ptx(true, 64);
    assert!(
        ptx_aligned.contains("ld.global.") && ptx_aligned.contains(".v4.u32"),
        "mvpwnk #4: proven 16B origin + 16B row stride should emit vectorized v4.u32 global load:\n{ptx_aligned}"
    );
}

#[test]
fn mvpwnk_7_load_acquire_u64_backedge_non_uniform_carry() {
    use super::env::{LowerEnv, LoweringContext};
    use super::expr::lower_stmt;
    use crate::msl::{MslEmitter, MslVersion};
    use seismic_lang::intrinsics::AtomicOp;
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_lang::types::DType;
    use seismic_loop_ir::{
        AxisId, Block, ControlScopeId, MemoryOrdering, PureExpr, Stmt, StmtId, SymExpr, SyncScope,
        TensorId, ValId, WorkDomainId,
    };

    let mut ctx = LoweringContext::default();
    ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
    ctx.abi.tensor_dtypes.insert(TensorId(0), DType::U64);
    ctx.abi.tensor_elem_bytes.insert(TensorId(0), 8);
    ctx.abi.tensor_extents
        .insert(TensorId(0), vec![SymExpr::Const(64)]);
    ctx.abi.tensor_ordinals.insert(TensorId(1), 1);
    ctx.abi.tensor_dtypes.insert(TensorId(1), DType::U32);
    ctx.abi.tensor_elem_bytes.insert(TensorId(1), 4);
    ctx.abi.tensor_extents
        .insert(TensorId(1), vec![SymExpr::Const(64)]);
    ctx.abi.block_dim_x = Some(64);

    let carry = ValId(0);
    let obs = ValId(1);
    let next_idx = ValId(2);
    // `carry` starts uniform (`0`), is read by `LoadAcquireU64` BEFORE the atomic,
    // and is updated on the backedge by `AtomicOp::Add` (lane-divergent on iter >= 1!).
    let for_stmt = Stmt::For {
        domain: WorkDomainId(1),
        axis: AxisId(0),
        start: SymExpr::Const(0),
        end: SymExpr::Const(2),
        step: SymExpr::Const(1),
        parallel: false,
        carries: vec![(
            carry,
            DType::U32,
            PureExpr::Const(ReferenceScalar::U32(0)),
            PureExpr::Val(next_idx),
        )],
        body: Block {
            scope: ControlScopeId(1),
            domain: WorkDomainId(1),
            params: vec![],
            stmts: vec![
                (
                    StmtId(1),
                    Stmt::Atomic {
                        scope_id: ControlScopeId(1),
                        dst_val: obs,
                        tensor: TensorId(0),
                        indices: vec![PureExpr::Val(carry)],
                        op: AtomicOp::LoadAcquireU64,
                        args: vec![],
                        ordering: MemoryOrdering::Acquire,
                        scope: SyncScope::Device,
                        dtype: DType::U64,
                        slot_view: None,
                    },
                ),
                (
                    StmtId(2),
                    Stmt::Atomic {
                        scope_id: ControlScopeId(1),
                        dst_val: next_idx,
                        tensor: TensorId(1),
                        indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                        op: AtomicOp::Add,
                        args: vec![PureExpr::Const(ReferenceScalar::U32(1))],
                        ordering: MemoryOrdering::Relaxed,
                        scope: SyncScope::Device,
                        dtype: DType::U32,
                        slot_view: None,
                    },
                ),
            ],
            yields: vec![],
            local_scratches: Vec::new(),
        },
    };

    let msl = MslEmitter::new(MslVersion::Metal3_2, "mvpwnk_7_backedge_nu", crate::DirectLaunchAbi::new(16, 16));
    let env = LowerEnv::new(&ctx);
    env.ensure_cta_reduce_smem_base(&msl, 2);
    env.set_cta_coop_mode(true);
    lower_stmt(&msl, &for_stmt, &env).expect("lower mvpwnk_7");
    let src = msl.finish();
    assert!(
        !src.contains("threadgroup_barrier"),
        "mvpwnk #7: LoadAcquireU64 indexed by backedge-divergent carry must NOT emit CTA broadcast barriers:\n{src}"
    );
}

#[test]
fn mvpwnk_8_explicit_wide_f32_preserved_on_lowering_context() {
    use super::env::{LoweringContext, LoweringPolicy, QuantAccumulationAdmission};
    use seismic_loop_ir::PrecisionContract;
    use seismic_operand::BackendTarget;

    let cpu_backend = BackendTarget::Cpu {
        has_sme2: false,
        has_neon_sdot: true,
        has_avx512_vnni: false,
    };

    let default_ctx = LoweringContext::default();
    assert_eq!(
        default_ctx.effective_quant_accum_admission(),
        QuantAccumulationAdmission::WideF32
    );
    let resolved_default = default_ctx.policy.resolve_for_precision(
        PrecisionContract::default_fidelity_margin(),
        cpu_backend,
        false,
    );
    assert_eq!(
        resolved_default.quant_accum_admission,
        QuantAccumulationAdmission::WideF32
    );
    let strict = LoweringPolicy::default()
        .with_quant_accum_admission(QuantAccumulationAdmission::QuantizedActI8)
        .resolve_for_precision(
            seismic_lang::precision::PrecisionContract::relative_rms(1e-4).unwrap(),
            cpu_backend,
            false,
        );
    assert_eq!(strict.quant_accum_admission, QuantAccumulationAdmission::WideF32);

    let explicit_wide = LoweringContext {
        policy: LoweringPolicy::default()
            .with_quant_accum_admission(QuantAccumulationAdmission::WideF32),
        ..LoweringContext::default()
    };
    assert_eq!(
        explicit_wide.effective_quant_accum_admission(),
        QuantAccumulationAdmission::WideF32
    );
    let resolved_explicit = explicit_wide.policy.resolve_for_precision(
        PrecisionContract::default_fidelity_margin(),
        cpu_backend,
        false,
    );
    assert_eq!(
        resolved_explicit.quant_accum_admission,
        QuantAccumulationAdmission::WideF32,
        "mvpwnk #8: explicit WideF32 must never be silently overridden on CPU Standard"
    );
}

#[test]
fn mvpwnk_9_single_site_cta_coop_store_self_injectivity() {
    use super::cta_coop::detect_multi_carry_reduction;
    use super::env::LoweringContext;
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_lang::types::DType;
    use seismic_loop_ir::{
        AxisId, Block, ControlScopeId, PureBinaryOp, PureExpr, Stmt, StmtId, StorageId, SymExpr,
        TensorId, ValId, WorkDomainId,
    };
    use seismic_schedule::ReductionOrder;

    let loop_ax = AxisId(0);
    let acc = ValId(0);
    let loaded = ValId(1);
    let next = ValId(2);
    let carries = vec![(
        acc,
        DType::F32,
        PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
        PureExpr::Val(next),
    )];

    let make_body = |store_indices: Vec<PureExpr>| Block {
        scope: ControlScopeId(1),
        domain: WorkDomainId(1),
        params: vec![],
        stmts: vec![
            (
                StmtId(1),
                Stmt::Load {
                    scope: ControlScopeId(1),
                    dst: loaded,
                    tensor: TensorId(0),
                    indices: vec![PureExpr::Axis(loop_ax)],
                    dtype: DType::F32,
                    component: None,
                },
            ),
            (
                StmtId(2),
                Stmt::Let {
                    dst: next,
                    dtype: DType::F32,
                    expr: PureExpr::Binary {
                        op: PureBinaryOp::Add,
                        lhs: Box::new(PureExpr::Val(acc)),
                        rhs: Box::new(PureExpr::Val(loaded)),
                        dtype: DType::F32,
                    },
                },
            ),
            (
                StmtId(3),
                Stmt::Store {
                    scope: ControlScopeId(1),
                    tensor: TensorId(1),
                    indices: store_indices,
                    value: PureExpr::Val(loaded),
                },
            ),
        ],
        yields: vec![],
        local_scratches: Vec::new(),
    };

    let mut ctx = LoweringContext::default();
    ctx.index = std::mem::take(&mut ctx.index).into_builder().tensor_storage(TensorId(0), StorageId(0)).build();
    ctx.index = std::mem::take(&mut ctx.index).into_builder().tensor_storage(TensorId(1), StorageId(1)).build();

    // 1. `dst[i, 1 - i]` mentions `loop_axis` in two dimensions -> MUST be rejected!
    let anti_diag = make_body(vec![
        PureExpr::Axis(loop_ax),
        PureExpr::Binary {
            op: PureBinaryOp::Sub,
            lhs: Box::new(PureExpr::Const(ReferenceScalar::U32(1))),
            rhs: Box::new(PureExpr::Axis(loop_ax)),
            dtype: DType::U32,
        },
    ]);
    assert!(
        detect_multi_carry_reduction(
            loop_ax,
            &SymExpr::Const(1),
            &anti_diag,
            &carries,
            ReductionOrder::AssociativeTree,
            &ctx,
        )
        .is_none(),
        "mvpwnk #9: single-site store `dst[i, 1 - i]` must be rejected"
    );

    // 2. `dst[i]` with zero stride -> MUST be rejected!
    let mut zero_stride_ctx = ctx.clone();
    zero_stride_ctx
        .abi.tensor_strides
        .insert(TensorId(1), vec![SymExpr::Const(0)]);
    let simple_1d = make_body(vec![PureExpr::Axis(loop_ax)]);
    assert!(
        detect_multi_carry_reduction(
            loop_ax,
            &SymExpr::Const(1),
            &simple_1d,
            &carries,
            ReductionOrder::AssociativeTree,
            &zero_stride_ctx,
        )
        .is_none(),
        "mvpwnk #9: single-site store `dst[i]` with zero stride must be rejected"
    );

    // 3. `dst[i]` with positive stride [1] and distinct storage -> ADMITTED!
    let mut pos_stride_ctx = ctx.clone();
    pos_stride_ctx
        .abi.tensor_strides
        .insert(TensorId(1), vec![SymExpr::Const(1)]);
    assert!(
        detect_multi_carry_reduction(
            loop_ax,
            &SymExpr::Const(1),
            &simple_1d,
            &carries,
            ReductionOrder::AssociativeTree,
            &pos_stride_ctx,
        )
        .is_some(),
        "mvpwnk #9: single-site store `dst[i]` with positive stride must be admitted"
    );
}

/// Witness test for Astra `m6tzyt` Finding #1:
/// Dense MRW contraction (`lower_contract_direct_native_fma` with `MultiRowWarpMapping`)
/// MUST route outputs through wide `u64` physical destination mapping:
/// (a) sliced `C[m, n + 1]` leaves sentinel at `C[0]` untouched,
/// (b) stride-2 `C` leaves odd sentinel slots untouched,
/// (c) 3D grouped `C[g, m, n]` writes group 1 without touching group 0,
/// and MSL/PTX codegen preserves wide `u64` addressing without narrowing ordinals to `u32`.
#[test]
fn m6tzyt_finding1_dense_mrw_physical_destination_map_and_wide_u64() {
    use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    use crate::msl::{MslEmitter, MslVersion};
    use crate::ptx::{PtxArch, PtxEmitter};
    use seismic_loop_ir::{ControlScopeId, Stmt, StmtId};

    let a_tid = TensorId(0);
    let b_tid = TensorId(1);
    let c_tid = TensorId(2);
    let ax_m = AxisId(0);
    let ax_n = AxisId(1);
    let k_len: u32 = 8;
    let n_len: u32 = 2;

    let make_contract_node = |store_indices: Vec<PureExpr>| -> (ScheduledNode, HashMap<StmtId, Stmt>) {
        let store_id = StmtId(1);
        let store_stmt = Stmt::Store {
            scope: ControlScopeId(0),
            tensor: c_tid,
            indices: store_indices,
            value: PureExpr::Val(ValId(0)),
        };
        let mut stmts = HashMap::new();
        stmts.insert(store_id, store_stmt);
        let node = ScheduledNode {
            work_domains: vec![],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![store_id],
                recipes: vec![],
                tile_m: 1,
                tile_n: n_len,
                tile_k: k_len,
                stages: 1,
                use_cp_async: false,
                streaming_loads: false,
                smem_swizzle: None,
            },
            mapping: ExecutionMapping::CpuSimd {
                worker_axis: 0,
                simd_axis: 1,
                simd_lanes: 4,
            },
            outputs: vec![ResultEdge {
                val: ValId(0),
                residency: ValueResidency::Global(c_tid),
                consumers: vec![],
            }],
        };
        (node, stmts)
    };

    let make_base_ctx = |stmts: HashMap<StmtId, Stmt>,
                         c_extents: Vec<SymExpr>,
                         c_strides: Vec<SymExpr>,
                         block_x: u32|
     -> LoweringContext {
        let mut ctx = LoweringContext::default();
        ctx.abi.block_dim_x = Some(block_x);
        ctx.abi.tensor_ordinals.insert(a_tid, 0);
        ctx.abi.tensor_ordinals.insert(b_tid, 1);
        ctx.abi.tensor_ordinals.insert(c_tid, 2);
        ctx.abi.tensor_origin_aligned_16b.insert(a_tid);
        ctx.abi.tensor_origin_aligned_16b.insert(b_tid);
        ctx.abi.tensor_dtypes.insert(a_tid, DType::F32);
        ctx.abi.tensor_dtypes.insert(b_tid, DType::F32);
        ctx.abi.tensor_dtypes.insert(c_tid, DType::F32);
        ctx.abi.tensor_extents
            .insert(a_tid, vec![SymExpr::Const(1), SymExpr::Const(i64::from(k_len))]);
        ctx.abi.tensor_extents.insert(
            b_tid,
            vec![
                SymExpr::Const(i64::from(n_len)),
                SymExpr::Const(i64::from(k_len)),
            ],
        );
        ctx.abi.tensor_extents.insert(c_tid, c_extents);
        ctx.abi.tensor_strides
            .insert(a_tid, vec![SymExpr::Const(i64::from(k_len)), SymExpr::Const(1)]);
        ctx.abi.tensor_strides
            .insert(b_tid, vec![SymExpr::Const(i64::from(k_len)), SymExpr::Const(1)]);
        ctx.abi.tensor_strides.insert(c_tid, c_strides);
        ctx.index = std::mem::take(&mut ctx.index).into_builder().val_dtype(ValId(0), DType::F32).build();
        ctx.abi.k_extent = Some(k_len);
        ctx.abi.n_extent = Some(n_len);
        ctx.index = std::mem::take(&mut ctx.index)
            .into_builder()
            .source_stmts(stmts)
            .build();
        ctx
    };

    let make_mrw = |subgroup: u32| MultiRowWarpMapping {
        logical_n: SymExpr::Const(i64::from(n_len)),
        tile_n: n_len,
        rows_per_warp: n_len,
        subgroup_size: subgroup,
        code_word_schedule: seismic_schedule::CodeWordSchedule::FullSubblockPreload,
        access_mode: seismic_schedule::AccessMode::Default,
        row_layout: seismic_schedule::WarpRowLayout::Contiguous,
        tile_m: 1,
        logical_m: SymExpr::Const(1),
        segments: Vec::new(),
    };

    // Input data: A = [1, 1, ..., 1] (len 8), B row 0 = [2, 2, ...] -> dot = 16.0,
    // B row 1 = [3, 3, ...] -> dot = 24.0.
    let mut a_bytes = Vec::new();
    for _ in 0..k_len {
        a_bytes.extend_from_slice(&1.0f32.to_le_bytes());
    }
    let mut b_bytes = Vec::new();
    for _ in 0..k_len {
        b_bytes.extend_from_slice(&2.0f32.to_le_bytes());
    }
    for _ in 0..k_len {
        b_bytes.extend_from_slice(&3.0f32.to_le_bytes());
    }
    let sentinel = -999.0f32;
    let make_sentinel_buf = |len: usize| -> Vec<u8> {
        let mut v = Vec::with_capacity(len * 4);
        for _ in 0..len {
            v.extend_from_slice(&sentinel.to_le_bytes());
        }
        v
    };
    let read_f32 = |bytes: &[u8], idx: usize| -> f32 {
        f32::from_le_bytes(bytes[idx * 4..idx * 4 + 4].try_into().unwrap())
    };

    // (a) Sliced C[m, n + 1]
    {
        let (node, stmts) = make_contract_node(vec![
            PureExpr::Axis(ax_m),
            PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs: Box::new(PureExpr::Axis(ax_n)),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(1))),
                dtype: DType::U32,
            },
        ]);
        let ctx = make_base_ctx(
            stmts,
            vec![SymExpr::Const(1), SymExpr::Const(3)],
            vec![SymExpr::Const(3), SymExpr::Const(1)],
            4,
        );
        let emitter = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "m6tzyt_mrw_sliced");
        let env = LowerEnv::with_block_dim_x(&ctx, Some(4));
        env.state.borrow_mut().multi_row_warp_mapping = Some(make_mrw(4));
        super::contract::lower_contract_direct_native_fma(
            &emitter, &node, a_tid, b_tid, DType::F32, DType::F32, false, &env,
        )
        .expect("lower dense MRW sliced C[m, n + 1]");

        let mut mem = CpuExecMemory::new();
        mem.set_bytes(0, a_bytes.clone());
        mem.set_bytes(1, b_bytes.clone());
        mem.set_bytes(2, make_sentinel_buf(4));
        emitter
            .execute(&mut mem, &CpuExecParams::default())
            .expect("execute dense MRW sliced");
        let out = mem.bytes(2).unwrap();
        assert_eq!(read_f32(out, 0), sentinel, "C[0] sentinel must not be overwritten");
        assert_eq!(read_f32(out, 1), 16.0, "C[0, 0+1] must receive col 0 dot product");
        assert_eq!(read_f32(out, 2), 24.0, "C[0, 1+1] must receive col 1 dot product");
        assert_eq!(read_f32(out, 3), sentinel, "C[3] sentinel must not be overwritten");
    }

    // (b) Stride-2 C
    {
        let (node, stmts) = make_contract_node(vec![PureExpr::Axis(ax_m), PureExpr::Axis(ax_n)]);
        let ctx = make_base_ctx(
            stmts,
            vec![SymExpr::Const(1), SymExpr::Const(2)],
            vec![SymExpr::Const(4), SymExpr::Const(2)],
            4,
        );
        let emitter = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "m6tzyt_mrw_stride2");
        let env = LowerEnv::with_block_dim_x(&ctx, Some(4));
        env.state.borrow_mut().multi_row_warp_mapping = Some(make_mrw(4));
        super::contract::lower_contract_direct_native_fma(
            &emitter, &node, a_tid, b_tid, DType::F32, DType::F32, false, &env,
        )
        .expect("lower dense MRW stride-2 C");

        let mut mem = CpuExecMemory::new();
        mem.set_bytes(0, a_bytes.clone());
        mem.set_bytes(1, b_bytes.clone());
        mem.set_bytes(2, make_sentinel_buf(4));
        emitter
            .execute(&mut mem, &CpuExecParams::default())
            .expect("execute dense MRW stride-2");
        let out = mem.bytes(2).unwrap();
        assert_eq!(read_f32(out, 0), 16.0, "C[0] must receive col 0 dot product");
        assert_eq!(read_f32(out, 1), sentinel, "C[1] odd sentinel must not be overwritten");
        assert_eq!(read_f32(out, 2), 24.0, "C[2] must receive col 1 dot product");
        assert_eq!(read_f32(out, 3), sentinel, "C[3] odd sentinel must not be overwritten");
    }

    // (c) 3D grouped C[g, m, n] with g = 1 (must NOT overwrite group 0) + wide u64 MSL/PTX check
    {
        let (node, stmts) = make_contract_node(vec![
            PureExpr::Const(ReferenceScalar::U32(1)),
            PureExpr::Axis(ax_m),
            PureExpr::Axis(ax_n),
        ]);
        let ctx = make_base_ctx(
            stmts.clone(),
            vec![SymExpr::Const(2), SymExpr::Const(1), SymExpr::Const(2)],
            vec![SymExpr::Const(4), SymExpr::Const(2), SymExpr::Const(1)],
            4,
        );
        let emitter = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "m6tzyt_mrw_3d_group");
        let env = LowerEnv::with_block_dim_x(&ctx, Some(4));
        env.state.borrow_mut().multi_row_warp_mapping = Some(make_mrw(4));
        super::contract::lower_contract_direct_native_fma(
            &emitter, &node, a_tid, b_tid, DType::F32, DType::F32, false, &env,
        )
        .expect("lower dense MRW 3D grouped C[g, m, n]");

        let mut mem = CpuExecMemory::new();
        mem.set_bytes(0, a_bytes);
        mem.set_bytes(1, b_bytes);
        mem.set_bytes(2, make_sentinel_buf(8));
        emitter
            .execute(&mut mem, &CpuExecParams::default())
            .expect("execute dense MRW 3D grouped");
        let out = mem.bytes(2).unwrap();
        for i in 0..4 {
            assert_eq!(
                read_f32(out, i),
                sentinel,
                "group 0 slot {i} must not be overwritten when writing group 1"
            );
        }
        assert_eq!(read_f32(out, 4), 16.0, "C[1, 0, 0] must receive col 0 dot product");
        assert_eq!(read_f32(out, 5), 24.0, "C[1, 0, 1] must receive col 1 dot product");
        assert_eq!(read_f32(out, 6), sentinel);
        assert_eq!(read_f32(out, 7), sentinel);

        // Verify wide u64 addressing on MSL and PTX when batch stride > 2^32 elements.
        let wide_stride = 1i64 << 33;
        let ctx_wide = make_base_ctx(
            stmts,
            vec![SymExpr::Const(2), SymExpr::Const(1), SymExpr::Const(2)],
            vec![SymExpr::Const(wide_stride), SymExpr::Const(2), SymExpr::Const(1)],
            32,
        );
        let msl = MslEmitter::new(MslVersion::Metal3_2, "m6tzyt_mrw_wide_msl", ctx_wide.direct_launch_abi());
        let env_msl = LowerEnv::with_block_dim_x(&ctx_wide, Some(32));
        env_msl.state.borrow_mut().multi_row_warp_mapping = Some(make_mrw(32));
        super::contract::lower_contract_direct_native_fma(
            &msl, &node, a_tid, b_tid, DType::F32, DType::F32, false, &env_msl,
        )
        .expect("MSL lower dense MRW wide u64");
        let msl_src = msl.finish();
        assert!(
            msl_src.contains("0x0000000200000000ul"),
            "MSL must preserve 64-bit group stride (2^33) without truncating to u32:\n{msl_src}"
        );
        assert!(
            msl_src.contains("ulong("),
            "MSL must widen output ordinal arithmetic to ulong:\n{msl_src}"
        );

        let ptx = PtxEmitter::new(PtxArch::Sm120, "m6tzyt_mrw_wide_ptx", ctx_wide.direct_launch_abi());
        let env_ptx = LowerEnv::with_block_dim_x(&ctx_wide, Some(32));
        env_ptx.state.borrow_mut().multi_row_warp_mapping = Some(make_mrw(32));
        super::contract::lower_contract_direct_native_fma(
            &ptx, &node, a_tid, b_tid, DType::F32, DType::F32, false, &env_ptx,
        )
        .expect("PTX lower dense MRW wide u64");
        let ptx_src = ptx.finish();
        assert!(
            ptx_src.contains("0x0000000200000000"),
            "PTX must preserve 64-bit group stride (2^33) without truncating to u32:\n{ptx_src}"
        );
        assert!(
            ptx_src.contains("mul.wide.u32") && ptx_src.contains("add.u64"),
            "PTX must use wide u64 output addressing:\n{ptx_src}"
        );
    }
}

/// Witness test for Astra `m6tzyt` Finding #2:
/// Dense MRW vector K loop (`contract.rs`) MUST use bounded per-lane trip-count
/// induction (`for trip in 0..lane_trips` step 1) instead of `k += subgroup * 4`,
/// so `K = 0xffff_fffc` with `subgroup = 32` cannot wrap `u32` into an infinite loop.
#[test]
fn m6tzyt_finding2_dense_vec4_k_loop_bounded_trip_count_no_wraparound() {
    use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    use crate::msl::{MslEmitter, MslVersion};
    use crate::ptx::{PtxArch, PtxEmitter};
    use seismic_loop_ir::{ControlScopeId, Stmt, StmtId};

    let a_tid = TensorId(0);
    let b_tid = TensorId(1);
    let c_tid = TensorId(2);
    let k_param = ValId(10);

    let store_id = StmtId(1);
    let mut stmts = HashMap::new();
    stmts.insert(
        store_id,
        Stmt::Store {
            scope: ControlScopeId(0),
            tensor: c_tid,
            indices: vec![PureExpr::Axis(AxisId(0)), PureExpr::Axis(AxisId(1))],
            value: PureExpr::Val(ValId(0)),
        },
    );
    let node = ScheduledNode {
        work_domains: vec![],
        kind: ScheduledNodeKind::Contract {
            contract_map: None,
            stmts: vec![store_id],
            recipes: vec![],
            tile_m: 1,
            tile_n: 2,
            tile_k: 16,
            stages: 1,
            use_cp_async: false,
            streaming_loads: false,
            smem_swizzle: None,
        },
        mapping: ExecutionMapping::CpuSimd {
            worker_axis: 0,
            simd_axis: 1,
            simd_lanes: 32,
        },
        outputs: vec![ResultEdge {
            val: ValId(0),
            residency: ValueResidency::Global(c_tid),
            consumers: vec![],
        }],
    };

    let mut ctx = LoweringContext::default();
    ctx.abi.block_dim_x = Some(32);
    ctx.abi.tensor_ordinals.insert(a_tid, 0);
    ctx.abi.tensor_ordinals.insert(b_tid, 1);
    ctx.abi.tensor_ordinals.insert(c_tid, 2);
    ctx.abi.tensor_origin_aligned_16b.insert(a_tid);
    ctx.abi.tensor_origin_aligned_16b.insert(b_tid);
    ctx.abi.tensor_dtypes.insert(a_tid, DType::F32);
    ctx.abi.tensor_dtypes.insert(b_tid, DType::F32);
    ctx.abi.tensor_dtypes.insert(c_tid, DType::F32);
    ctx.abi.tensor_extents
        .insert(a_tid, vec![SymExpr::Const(1), SymExpr::Param(k_param)]);
    ctx.abi.tensor_extents
        .insert(b_tid, vec![SymExpr::Const(2), SymExpr::Param(k_param)]);
    ctx.abi.tensor_extents
        .insert(c_tid, vec![SymExpr::Const(1), SymExpr::Const(2)]);
    ctx.abi.tensor_strides
        .insert(a_tid, vec![SymExpr::Param(k_param), SymExpr::Const(1)]);
    ctx.abi.tensor_strides
        .insert(b_tid, vec![SymExpr::Param(k_param), SymExpr::Const(1)]);
    ctx.abi.tensor_strides
        .insert(c_tid, vec![SymExpr::Const(2), SymExpr::Const(1)]);
    ctx.abi.param_words.insert(k_param, 0);
    ctx.index = std::mem::take(&mut ctx.index).into_builder().val_dtype(ValId(0), DType::F32).build();
    ctx.abi.n_extent = Some(2);
    ctx.index = std::mem::take(&mut ctx.index)
        .into_builder()
        .source_stmts(stmts)
        .build();

    let mapping32 = MultiRowWarpMapping {
        logical_n: SymExpr::Const(2),
        tile_n: 2,
        rows_per_warp: 2,
        subgroup_size: 32,
        code_word_schedule: seismic_schedule::CodeWordSchedule::FullSubblockPreload,
        access_mode: seismic_schedule::AccessMode::Default,
        row_layout: seismic_schedule::WarpRowLayout::Contiguous,
        tile_m: 1,
        logical_m: SymExpr::Const(1),
        segments: Vec::new(),
    };

    // 1. MSL: verify EVERY `for (uint ...)` loop uses unit-step trip count (never `+= 128`).
    let msl = MslEmitter::new(MslVersion::Metal3_2, "m6tzyt_vec4_k_msl", ctx.direct_launch_abi());
    let env_msl = LowerEnv::with_block_dim_x(&ctx, Some(32));
    env_msl.state.borrow_mut().multi_row_warp_mapping = Some(mapping32.clone());
    super::contract::lower_contract_direct_native_fma(
        &msl, &node, a_tid, b_tid, DType::F32, DType::F32, false, &env_msl,
    )
    .expect("MSL lower dense MRW vec4 K loop");
    let msl_src = msl.finish();
    assert!(
        !msl_src.contains("0x00000080u;"),
        "dense vec4 K loop must NOT emit step = 128 (0x80u, would wrap u32 at K = 0xffff_fffc):\n{msl_src}"
    );
    let for_lines: Vec<&str> = msl_src
        .lines()
        .filter(|l| l.trim_start().starts_with("for (uint "))
        .collect();
    assert!(
        !for_lines.is_empty(),
        "expected bounded trip-count for-loops in MSL:\n{msl_src}"
    );
    // Find which SSA names hold constant 0u and 1u in the MSL output.
    let zero_vars: Vec<&str> = msl_src
        .lines()
        .filter_map(|l| {
            let t = l.trim();
            t.strip_prefix("const uint ")?.strip_suffix(" = 0x00000000u;")
        })
        .collect();
    let one_vars: Vec<&str> = msl_src
        .lines()
        .filter_map(|l| {
            let t = l.trim();
            t.strip_prefix("const uint ")?.strip_suffix(" = 0x00000001u;")
        })
        .collect();
    for line in &for_lines {
        assert!(
            zero_vars.iter().any(|z| line.contains(&format!("= {z};")))
                && one_vars.iter().any(|o| line.contains(&format!("+= {o})"))),
            "every dense K loop must be a 0..trips unit-step loop, got: {line}\nfull MSL:\n{msl_src}"
        );
    }

    // 2. PTX: verify it lowers cleanly without a `128`-step wrapping induction.
    let ptx = PtxEmitter::new(PtxArch::Sm120, "m6tzyt_vec4_k_ptx", crate::DirectLaunchAbi::new(16, 16));
    let env_ptx = LowerEnv::with_block_dim_x(&ctx, Some(32));
    env_ptx.state.borrow_mut().multi_row_warp_mapping = Some(mapping32);
    super::contract::lower_contract_direct_native_fma(
        &ptx, &node, a_tid, b_tid, DType::F32, DType::F32, false, &env_ptx,
    )
    .expect("PTX lower dense MRW vec4 K loop");
    let ptx_src = ptx.finish();
    assert!(
        !ptx_src.contains("mov.u32 \t%r") || !ptx_src.contains(", 128;"),
        "PTX dense vec4 K loop must NOT use step = 128:\n{ptx_src}"
    );

    // 3. CPU live execution: verify vec4 loop + scalar tail produce exact dot products
    //    at K = 36 (multiple vec4 trips on subgroup=4) and K = 39 (vec4 + 3-element scalar tail).
    let mut ctx_cpu = ctx.clone();
    ctx_cpu.abi.block_dim_x = Some(4);
    let mapping4 = MultiRowWarpMapping {
        logical_n: SymExpr::Const(2),
        tile_n: 2,
        rows_per_warp: 2,
        subgroup_size: 4,
        code_word_schedule: seismic_schedule::CodeWordSchedule::FullSubblockPreload,
        access_mode: seismic_schedule::AccessMode::Default,
        row_layout: seismic_schedule::WarpRowLayout::Contiguous,
        tile_m: 1,
        logical_m: SymExpr::Const(1),
        segments: Vec::new(),
    };
    let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "m6tzyt_vec4_k_cpu");
    let env_cpu = LowerEnv::with_block_dim_x(&ctx_cpu, Some(4));
    env_cpu.state.borrow_mut().multi_row_warp_mapping = Some(mapping4);
    super::contract::lower_contract_direct_native_fma(
        &cpu, &node, a_tid, b_tid, DType::F32, DType::F32, false, &env_cpu,
    )
    .expect("CPU lower dense MRW vec4 K loop");

    for k_val in [36u32, 39u32] {
        let mut a_bytes = Vec::new();
        let mut b_bytes = Vec::new();
        for i in 0..k_val {
            a_bytes.extend_from_slice(&((i + 1) as f32).to_le_bytes());
        }
        for _ in 0..k_val {
            b_bytes.extend_from_slice(&1.0f32.to_le_bytes());
        }
        for _ in 0..k_val {
            b_bytes.extend_from_slice(&2.0f32.to_le_bytes());
        }
        let mut mem = CpuExecMemory::new();
        mem.set_bytes(0, a_bytes);
        mem.set_bytes(1, b_bytes);
        mem.set_bytes(2, vec![0u8; 8]);
        let params = CpuExecParams {
            u32_params: HashMap::from([(0, k_val)]),
            ..Default::default()
        };
        cpu.execute(&mut mem, &params).expect("execute CPU vec4 K");
        let out = mem.bytes(2).unwrap();
        let c0 = f32::from_le_bytes(out[0..4].try_into().unwrap());
        let c1 = f32::from_le_bytes(out[4..8].try_into().unwrap());
        let expected = (k_val * (k_val + 1) / 2) as f32;
        assert_eq!(c0, expected, "K={k_val} col 0 mismatch");
        assert_eq!(c1, expected * 2.0, "K={k_val} col 1 mismatch");
    }
}

/// Astra `m6tzyt` #3 witness: pre-scanning a launch for per-storage system coherence
/// MUST include `in_dispatch_wait`'s `on_success` and `on_failure` executable arms so
/// payload stores are system coherent before publication. Only polled storage
/// and the release flag need volatile accesses. Unrelated weights stay cached.
#[test]
fn m6tzyt_3_in_dispatch_wait_arms_promote_payload_and_flag_while_keeping_device_local_cached() {
    use crate::msl::{MslEmitter, MslVersion};
    use seismic_lang::intrinsics::AtomicOp;
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_lang::types::DType;
    use seismic_loop_ir::{
        PrecisionContract, Block, ControlScopeId, LoopProgram, MemoryOrdering, PureExpr, RegionValue,
        Stmt, StmtId, SymExpr, SyncScope, TensorId, ValId, WorkDomainId, WorkDomainKind,
        WorkDomainRecord, WorkDomainStatus,
    };
    use seismic_schedule::{
        DispatchGrid, ExecutionMapping, PlanBuilder, PlanOptimality, ProtocolNode, ResourceBudget,
        ScheduledGraph, ScheduledNode, ScheduledNodeKind, SlotRingLayout, StepNode, };

    let make_block = |scope: u32, domain: u32, stmts: Vec<(StmtId, Stmt)>| Block {
        scope: ControlScopeId(scope),
        domain: WorkDomainId(domain),
        params: vec![],
        stmts,
        yields: vec![],
        local_scratches: Vec::new(),
    };

    // buf 0: slot_tensor (in_dispatch_wait)
    // buf 1: on_success payload buffer (stored BEFORE release flag!)
    // buf 2: on_success / on_failure separate release flag buffer
    // buf 3: on_failure payload buffer (stored BEFORE failure release flag!)
    // buf 4: unrelated DeviceLocal weight buffer read in the main kernel body
    let on_success = make_block(
        1,
        0,
        vec![
            (
                StmtId(10),
                Stmt::Store {
                    scope: ControlScopeId(1),
                    tensor: TensorId(1),
                    indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                    value: PureExpr::Const(ReferenceScalar::U32(42)),
                },
            ),
            (
                StmtId(11),
                Stmt::Atomic {
                    scope_id: ControlScopeId(1),
                    dst_val: ValId(10),
                    tensor: TensorId(2),
                    indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                    op: AtomicOp::StoreReleaseU64,
                    args: vec![PureExpr::Const(ReferenceScalar::U64(1))],
                    ordering: MemoryOrdering::Release,
                    scope: SyncScope::System,
                    dtype: DType::U64,
                    slot_view: None,
                },
            ),
        ],
    );
    let on_failure = make_block(
        2,
        0,
        vec![
            (
                StmtId(12),
                Stmt::Store {
                    scope: ControlScopeId(2),
                    tensor: TensorId(3),
                    indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                    value: PureExpr::Const(ReferenceScalar::U32(99)),
                },
            ),
            (
                StmtId(13),
                Stmt::Atomic {
                    scope_id: ControlScopeId(2),
                    dst_val: ValId(11),
                    tensor: TensorId(2),
                    indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                    op: AtomicOp::StoreReleaseU64,
                    args: vec![PureExpr::Const(ReferenceScalar::U64(2))],
                    ordering: MemoryOrdering::Release,
                    scope: SyncScope::System,
                    dtype: DType::U64,
                    slot_view: None,
                },
            ),
        ],
    );

    let main_body = make_block(
        0,
        0,
        vec![(
            StmtId(1),
            Stmt::Load {
                scope: ControlScopeId(0),
                dst: ValId(1),
                tensor: TensorId(4),
                indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                component: None,
                dtype: DType::U32,
            },
        )],
    );

    let prog = LoopProgram {
        source_hash: 0x0A17_0003,
        params: vec![],
        tensors: vec![],
        body: main_body.clone(),
        result: RegionValue::Tuple(vec![]),
        use_edges: vec![],
        precision: PrecisionContract::default_fidelity_margin(),
        work_domains: vec![WorkDomainRecord {
            id: WorkDomainId(0),
            kind: WorkDomainKind::StraightLine,
            has_observable_side_effect: true,
            status: WorkDomainStatus::Unassigned,
        }],
    };
    let target = super::test_device::TestDeviceBuilder::metal_apple(9).with_max_threads(1024).with_max_ctas_per_sm(16).with_smem(32 * 1024, 32 * 1024).with_subgroup_range(32, 32).build();
    let mut pb = PlanBuilder::new(&prog, target);
    let graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::ControlOrScalar { block: main_body },
            mapping: ExecutionMapping::GpuSimt {
                cta_axes: [0, 1, 2],
                warp_axis: 0,
                lane_axis: 1,
            },
            outputs: vec![],
        }],
    };
    let budget = ResourceBudget {
        smem_bytes: 0,
        regs_per_thread: 16,
        min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
    };
    pb.push_kernel_with_in_dispatch_wait(
        graph,
        DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
        [32, 1, 1],
        budget,
        ProtocolNode {
            slot_tensor: TensorId(0),
            stamp_expr: PureExpr::Const(ReferenceScalar::U64(7)),
            generation: 1,
            slot_layout: SlotRingLayout::default(),
            failure_tensor: None,
            cancel_supported: false,
            slot_reusable_while_issued: true,
            on_success,
            on_failure,
        },
    )
    .expect("push_kernel_with_in_dispatch_wait");
    let art = pb
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish");
    let kernel = match &art.step_graph().nodes()[0] {
        StepNode::Kernel(k) => k,
        other => panic!("expected Kernel, got {other:?}"),
    };

    let mut ctx = LoweringContext::default();
    for i in 0..5usize {
        ctx.abi.tensor_ordinals.insert(TensorId(i as u32), i);
        ctx.abi.tensor_elem_bytes.insert(
            TensorId(i as u32),
            if i == 0 || i == 2 { 8 } else { 4 },
        );
    }
    // Follow the pointer derived from each ABI buffer. Declaration style
    // and SSA numbering are independent of the memory contract.
    fn pointer(arm: &str, buffer: u32) -> &str {
        let binding = format!(" = buf_{buffer} + ");
        arm.lines().find_map(|line| {
            line.split_once(&binding).and_then(|(lhs, _)| lhs.split_whitespace().last())
        }).unwrap_or_else(|| panic!("no pointer for buf_{buffer}:\n{arm}"))
    }

    for waited_payload in [false, true] {
        if waited_payload {
            ctx.abi.awaited_tensors.insert(TensorId(1));
        }
        let emitter = MslEmitter::new(
            MslVersion::Metal3_2, "m6tzyt_3_protocol_arms", ctx.direct_launch_abi(),
        );
        lower_scheduled_kernel(&emitter, kernel, &ctx).expect("lower MSL");
        let msl = emitter.try_finish().expect("try_finish");
        for ord in [0usize, 1, 2, 3] {
            assert!(msl.contains(&format!("coherent(system) device uint8_t* buf_{ord} [[buffer(")), "{msl}");
        }
        assert!(msl.contains("*reinterpret_cast<const volatile coherent(system) device ulong*>(buf_0)"), "{msl}");
        let (success, failure) = msl.rsplit_once("} else {").expect("protocol arms");
        for (arm, buffer) in [(success, 1), (failure, 3)] {
            let payload = pointer(arm, buffer);
            let flag = pointer(arm, 2);
            let qualifier = if waited_payload && buffer == 1 { "volatile " } else { "" };
            let store = format!("*reinterpret_cast<{qualifier}coherent(system) device uint*>({payload}) = ");
            let release = format!("*reinterpret_cast<volatile coherent(system) device ulong*>({flag}) = ");
            let after_store = arm.split_once(&store).unwrap_or_else(|| panic!("missing {store}:\n{arm}")).1;
            let before_flag = after_store.split_once(&release).unwrap_or_else(|| panic!("missing {release}:\n{arm}")).0;
            assert!(before_flag.contains(
                "atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, static_cast<thread_scope>(3))"
            ), "payload publication lacks system fence:\n{arm}");
        }
        assert!(msl.contains("device const uint8_t* buf_4 [[buffer("), "{msl}");
        let weight = pointer(success, 4);
        assert!(success.contains(&format!("*reinterpret_cast<device const uint*>({weight})")), "{msl}");
    }
}

// ===========================================================================
// Astra `mezkbh` Audit Structural Soundness Witness Tests (#1 - #6)
// ===========================================================================

/// `mezkbh` #1 witness: `ContractOutputDest::resolve` must carry physical
/// `row_stride` / `col_stride` as 64-bit values without narrowing to `u32`, so
/// `C[2, 4]` with `row_stride = 2^32` elements computes distinct `u64`
/// addresses for row 0 vs row 1 on CPU, MSL, and PTX.
#[test]
fn mezkbh_1_contract_output_dest_preserves_u64_row_stride_above_2_32() {
    use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    use crate::lower::contract::{ContractOperandOffsets, ContractOutputDest};
    use crate::msl::{MslEmitter, MslVersion};
    use crate::ptx::{PtxArch, PtxEmitter};
    use seismic_loop_ir::{SymExpr, TensorId, ValId, WorkDomainId};
    use seismic_schedule::{
        ExecutionMapping, ResultEdge, ScheduledNode, ScheduledNodeKind, ValueResidency,
    };

    let c_tid = TensorId(2);
    let huge_stride: i64 = 1i64 << 32;

    let mut ctx = LoweringContext::default();
    ctx.abi.tensor_ordinals.insert(c_tid, 0);
    ctx.abi.tensor_elem_bytes.insert(c_tid, 4);
    ctx.abi
        .tensor_extents
        .insert(c_tid, vec![SymExpr::Const(2), SymExpr::Const(4)]);
    ctx.abi
        .tensor_strides
        .insert(c_tid, vec![SymExpr::Const(huge_stride), SymExpr::Const(1)]);

    let node = ScheduledNode {
        work_domains: vec![WorkDomainId(0)],
        kind: ScheduledNodeKind::ExactOrderedParallelOut {
            stmts: vec![],
            parallel_output_axes: vec![],
        },
        mapping: ExecutionMapping::GpuSimt {
            cta_axes: [0, 1, 2],
            warp_axis: 0,
            lane_axis: 1,
        },
        outputs: vec![ResultEdge {
            val: ValId(0),
            residency: ValueResidency::Global(c_tid),
            consumers: vec![],
        }],
    };

    // 1. CPU VM: verify exact 64-bit element indices for (0, 3) and (1, 3).
    let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "mezkbh_1_cpu");
    let env_cpu = LowerEnv::new(&ctx);
    let offsets_cpu = ContractOperandOffsets {
        is_batched_rank3: false,
        x_row_axis: 0,
        x_batch_elem_off: None,
        x_batch_stride_const: None,
        x_row_base: None,
        x_col_base: None,
        w_batch_elem_off: None,
        w_batched_rank3_group: None,
        w_row_base: None,
        w_row_base_const: Some(0),
        w_col_base: None,
        out_batch_elem_off: None,
        out_row_base: None,
        out_col_base: None,
    };
    let dest_cpu = ContractOutputDest::resolve(&cpu, &node, None, &offsets_cpu, &env_cpu)
        .expect("resolve ContractOutputDest on CPU");
    let idx_r0 = dest_cpu
        .elem_index_u64(&cpu, cpu.const_u32(0), cpu.const_u32(3))
        .into_u64(&cpu);
    let idx_r1 = dest_cpu
        .elem_index_u64(&cpu, cpu.const_u32(1), cpu.const_u32(3))
        .into_u64(&cpu);
    let out_base = cpu.load_buf_base(0);
    cpu.store_release_u64(crate::MemScope::Device, out_base, cpu.const_u32(0), idx_r0)
        .unwrap();
    cpu.store_release_u64(crate::MemScope::Device, out_base, cpu.const_u32(8), idx_r1)
        .unwrap();

    let mut mem = CpuExecMemory::new();
    mem.set_u64s(0, &[0u64, 0u64]);
    let params = CpuExecParams::default();
    cpu.execute(&mut mem, &params).expect("exec CPU VM");
    let got_r0 = mem.read_u64(0, 0).unwrap();
    let got_r1 = mem.read_u64(0, 1).unwrap();
    assert_eq!(got_r0, 3u64, "row 0 col 3 must be 3");
    assert_eq!(
        got_r1,
        (1u64 << 32) + 3,
        "mezkbh #1: row 1 col 3 must be 2^32 + 3, not aliased onto row 0"
    );
    assert_ne!(got_r0, got_r1);

    // 2. MSL & PTX: verify 64-bit stride constant (2^32) is preserved, never narrowed to 0u32.
    let msl_e = MslEmitter::new(MslVersion::Metal3_2, "mezkbh_1_msl", crate::DirectLaunchAbi::new(16, 16));
    let env_msl = LowerEnv::new(&ctx);
    let offsets_msl = ContractOperandOffsets {
        is_batched_rank3: false,
        x_row_axis: 0,
        x_batch_elem_off: None,
        x_batch_stride_const: None,
        x_row_base: None,
        x_col_base: None,
        w_batch_elem_off: None,
        w_batched_rank3_group: None,
        w_row_base: None,
        w_row_base_const: Some(0),
        w_col_base: None,
        out_batch_elem_off: None,
        out_row_base: None,
        out_col_base: None,
    };
    let dest_msl = ContractOutputDest::resolve(&msl_e, &node, None, &offsets_msl, &env_msl)
        .expect("resolve ContractOutputDest on MSL");
    let msl_r1 = dest_msl
        .elem_index_u64(&msl_e, msl_e.const_u32(1), msl_e.const_u32(3))
        .into_u64(&msl_e);
    let msl_out = msl_e.load_buf_base(0);
    msl_e
        .store_release_u64(crate::MemScope::Device, msl_out, msl_e.const_u32(0), msl_r1)
        .unwrap();
    let msl_src = msl_e.try_finish().expect("finish MSL");
    assert!(
        msl_src.contains("0x0000000100000000ul") || msl_src.contains("4294967296ul"),
        "mezkbh #1: MSL must preserve 64-bit row_stride 2^32:\n{msl_src}"
    );

    let ptx_e = PtxEmitter::new(PtxArch::Sm120, "mezkbh_1_ptx", crate::DirectLaunchAbi::new(16, 16));
    let env_ptx = LowerEnv::new(&ctx);
    let offsets_ptx = ContractOperandOffsets {
        is_batched_rank3: false,
        x_row_axis: 0,
        x_batch_elem_off: None,
        x_batch_stride_const: None,
        x_row_base: None,
        x_col_base: None,
        w_batch_elem_off: None,
        w_batched_rank3_group: None,
        w_row_base: None,
        w_row_base_const: Some(0),
        w_col_base: None,
        out_batch_elem_off: None,
        out_row_base: None,
        out_col_base: None,
    };
    let dest_ptx = ContractOutputDest::resolve(&ptx_e, &node, None, &offsets_ptx, &env_ptx)
        .expect("resolve ContractOutputDest on PTX");
    let ptx_r1 = dest_ptx
        .elem_index_u64(&ptx_e, ptx_e.const_u32(1), ptx_e.const_u32(3))
        .into_u64(&ptx_e);
    let ptx_out = ptx_e.load_buf_base(0);
    ptx_e
        .store_release_u64(crate::MemScope::Device, ptx_out, ptx_e.const_u32(0), ptx_r1)
        .unwrap();
    let ptx_src = ptx_e.finish();
    assert!(
        ptx_src.contains("0x0000000100000000") || ptx_src.contains("4294967296"),
        "mezkbh #1: PTX must preserve 64-bit row_stride 2^32:\n{ptx_src}"
    );
}

/// `mezkbh` #2 witness:
/// 1. Two `TensorId`s sharing one `StorageId` where alias A has a system-scope
///    acquire/release and alias B performs a load -> alias B inherits coherence
///    on both PTX (no `.nc`) and MSL (`coherent(system)`).
/// 2. PTX hinted `v2` and scalar `u32` loads suppress `.nc` on `HostVisible`/`Awaited`.
/// 3. Metal direct `DeviceTensorTile` MMA reads fail closed on `HostVisible`/`Awaited`.
#[test]
fn mezkbh_2_storage_alias_coherence_suppresses_ptx_nc_and_qualifies_msl() {
    use crate::msl::{MslEmitter, MslVersion};
    use crate::ptx::{PtxArch, PtxEmitter};
    use crate::{MmaOperand, StorageCoherence};
    use seismic_lang::intrinsics::AtomicOp;
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_lang::types::DType;
    use seismic_loop_ir::{
        PrecisionContract, Block, ControlScopeId, LoopProgram, MemoryOrdering, PureExpr, Stmt, StmtId,
        StorageId, SymExpr, SyncScope, TensorId, ValId, WorkDomainId, WorkDomainKind,
        WorkDomainRecord, WorkDomainStatus,
    };
    use seismic_operand::MatrixElem;
    use seismic_schedule::{
        AccessMode, DispatchGrid, ExecutionMapping, PlanBuilder, PlanOptimality, ResourceBudget,
        ScheduledGraph, ScheduledNode, ScheduledNodeKind, StepNode, };

    // Part A: PTX hinted v2 & scalar u32 loads must suppress `.nc` on HostVisible/Awaited.
    let ptx_direct = PtxEmitter::new(PtxArch::Sm120, "mezkbh_2_ptx_nc", crate::DirectLaunchAbi::new(16, 16));
    ptx_direct.set_buffer_coherence(0, StorageCoherence::Awaited);
    ptx_direct.set_buffer_coherence(1, StorageCoherence::HostVisible);
    ptx_direct.set_buffer_coherence(2, StorageCoherence::DeviceLocal);
    let b0 = ptx_direct.load_buf_base(0);
    let b1 = ptx_direct.load_buf_base(1);
    let b2 = ptx_direct.load_buf_base(2);
    let z = ptx_direct.const_u32(0);
    let _ = ptx_direct.ld_global_v2_u32_with_mode(b0, z, AccessMode::Streaming);
    let _ = ptx_direct.ld_global_u32_with_mode(b0, z, AccessMode::RetainHint);
    let _ = ptx_direct.ld_global_v2_u32_with_mode(b1, z, AccessMode::RetainHint);
    let _ = ptx_direct.ld_global_u32_with_mode(b1, z, AccessMode::Streaming);
    let _ = ptx_direct.ld_global_v2_u32_with_mode(b2, z, AccessMode::Streaming);
    let _ = ptx_direct.ld_global_u32_with_mode(b2, z, AccessMode::RetainHint);
    let ptx_str = ptx_direct.finish();
    assert_eq!(
        ptx_str.matches("ld.global.nc.").count(),
        2,
        "mezkbh #2: only DeviceLocal (buf_2) v2+scalar loads may emit ld.global.nc:\n{ptx_str}"
    );
    assert!(
        ptx_str.contains("ld.global.v2.u32 ") && ptx_str.contains("ld.global.u32 "),
        "mezkbh #2: Awaited/HostVisible hinted loads must fall back to coherent ld.global:\n{ptx_str}"
    );

    // Part B: Metal direct DeviceTensorTile MMA read on HostVisible/Awaited must fail closed.
    let msl_mma = MslEmitter::new(MslVersion::Metal4_0, "mezkbh_2_msl_mma", crate::DirectLaunchAbi::new(16, 16));
    msl_mma.set_buffer_coherence(0, StorageCoherence::HostVisible);
    let mma_base = msl_mma.load_buf_base(0);
    let spec = super::test_device::dense_atom(
        16,
        16,
        16,
        MatrixElem::F16,
        MatrixElem::F16,
        MatrixElem::F32,
    );
    let acc = msl_mma.mma_zero(&spec).expect("mma_zero");
    let op_dev = MmaOperand::DeviceTensorTile {
        base: mma_base,
        byte_offset: msl_mma.const_u64(0),
        rows: msl_mma.const_u32(16),
        cols: msl_mma.const_u32(16),
        row_stride_elems: msl_mma.const_u32(16),
        transpose: false,
        elem_dtype: MatrixElem::F16,
        access_mode: AccessMode::Default,
    };
    let ctx_mma = LoweringContext::default();
    let env_mma = LowerEnv::new(&ctx_mma);
    let smem = env_mma
        .alloc_dedicated_cta_smem_slot(&msl_mma, "mma_test", "b_tile", 16, 16 * 16 * 2)
        .expect("planned b_tile");
    let op_smem = MmaOperand::SmemTile {
        offset: smem,
        row_stride_bytes: 32,
        transpose: false,
        elem_dtype: MatrixElem::F16,
    };
    let err = msl_mma
        .mma_step(&spec, &op_dev, &op_smem, acc, None)
        .expect_err("mezkbh #2: Metal DeviceTensorTile on HostVisible must fail closed");
    assert!(
        err.contains("HostVisible") || err.contains("non-coherent"),
        "unexpected error: {err}"
    );

    // Part C: Two TensorIds (0 and 1) sharing StorageId(0) at distinct ABI ordinals (0 and 1).
    // Alias A (TensorId(0)) has a system-scope acquire; alias B (TensorId(1)) loads from the same storage.
    let body = Block {
        scope: ControlScopeId(0),
        domain: WorkDomainId(0),
        params: vec![],
        stmts: vec![
            (
                StmtId(1),
                Stmt::Atomic {
                    scope_id: ControlScopeId(0),
                    dst_val: ValId(0),
                    tensor: TensorId(0),
                    indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                    op: AtomicOp::LoadAcquireU64,
                    args: vec![],
                    ordering: MemoryOrdering::Acquire,
                    scope: SyncScope::System,
                    dtype: DType::U64,
                    slot_view: None,
                },
            ),
            (
                StmtId(2),
                Stmt::Load {
                    scope: ControlScopeId(0),
                    dst: ValId(1),
                    tensor: TensorId(1),
                    indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                    component: None,
                    dtype: DType::U32,
                },
            ),
            (
                StmtId(3),
                Stmt::Store {
                    scope: ControlScopeId(0),
                    tensor: TensorId(2),
                    indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                    value: PureExpr::Val(ValId(1)),
                },
            ),
        ],
        yields: vec![],
        local_scratches: vec![],
    };
    let program = LoopProgram {
        source_hash: 0x0E2B_0002,
        params: vec![],
        tensors: vec![],
        body: body.clone(),
        result: seismic_loop_ir::RegionValue::Tuple(vec![]),
        use_edges: vec![],
        precision: PrecisionContract::default_fidelity_margin(),
        work_domains: vec![WorkDomainRecord {
            id: WorkDomainId(0),
            kind: WorkDomainKind::StraightLine,
            has_observable_side_effect: true,
            status: WorkDomainStatus::Unassigned,
        }],
    };
    let target = super::test_device::TestDeviceBuilder::metal_apple(9).with_max_threads(1024).with_max_ctas_per_sm(16).with_smem(32 * 1024, 32 * 1024).with_subgroup_range(32, 32).build();
    let mut pb = PlanBuilder::new(&program, target);
    let graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::ControlOrScalar { block: body },
            mapping: ExecutionMapping::GpuSimt {
                cta_axes: [0, 1, 2],
                warp_axis: 0,
                lane_axis: 1,
            },
            outputs: vec![],
        }],
    };
    let budget = ResourceBudget {
        smem_bytes: 0,
        regs_per_thread: 16,
        min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
    };
    pb.push_kernel(
        graph,
        DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
        [32, 1, 1],
        budget,
    )
    .expect("push_kernel");
    let art = pb
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish");
    let StepNode::Kernel(kernel) = &art.step_graph().nodes()[0] else {
        panic!("expected kernel step");
    };

    let mut ctx = LoweringContext::default().with_program(&program);
    ctx.index = std::mem::take(&mut ctx.index)
        .into_builder()
        .tensor_storage(TensorId(0), StorageId(0))
        .tensor_storage(TensorId(1), StorageId(0))
        .tensor_storage(TensorId(2), StorageId(1))
        .build();
    ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
    ctx.abi.tensor_ordinals.insert(TensorId(1), 1);
    ctx.abi.tensor_ordinals.insert(TensorId(2), 2);
    ctx.abi.tensor_elem_bytes.insert(TensorId(0), 8);
    ctx.abi.tensor_elem_bytes.insert(TensorId(1), 4);
    ctx.abi.tensor_elem_bytes.insert(TensorId(2), 4);

    let msl_alias = MslEmitter::new(MslVersion::Metal3_2, "mezkbh_2_alias_msl", ctx.direct_launch_abi());
    lower_scheduled_kernel(&msl_alias, kernel, &ctx).expect("lower MSL alias");
    let msl_alias_src = msl_alias.try_finish().expect("finish MSL alias");
    assert!(
        msl_alias_src.contains("coherent(system) device uint8_t* buf_1 [[buffer("),
        "mezkbh #2: alias B (buf_1) sharing StorageId(0) with system-atomic alias A must inherit coherent(system):\n{msl_alias_src}"
    );
    assert!(
        msl_alias_src.contains("const volatile coherent(system) device uint*"),
        "mezkbh #2: alias B load must use volatile coherent(system):\n{msl_alias_src}"
    );
}

/// `mezkbh` #3 witness: CTA-uniform `LoadAcquireU64` with `SyncScope::System`
/// or `SyncScope::Device` must emit a `SharedAndDevice` barrier matching the
/// acquire's memory scope (NOT a shared-only barrier!).
#[test]
fn mezkbh_3_cta_uniform_acquire_broadcast_emits_device_domain_barrier() {
    use crate::msl::{MslEmitter, MslVersion};
    use crate::ptx::{PtxArch, PtxEmitter};
    use seismic_lang::intrinsics::AtomicOp;
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_lang::types::DType;
    use seismic_loop_ir::{
        Block, ControlScopeId, MemoryOrdering, PureExpr, Stmt, StmtId, SyncScope, TensorId, ValId,
        WorkDomainId,
    };

    for (scope, expected_ptx_membar) in [
        (SyncScope::Device, "membar.gl;"),
        (SyncScope::System, "membar.sys;"),
    ] {
        let mut ctx = LoweringContext::default();
        ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
        ctx.abi.tensor_elem_bytes.insert(TensorId(0), 8);
        ctx.abi.block_dim_x = Some(64);

        let block = Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(
                StmtId(1),
                Stmt::Atomic {
                    scope_id: ControlScopeId(0),
                    dst_val: ValId(0),
                    tensor: TensorId(0),
                    indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                    op: AtomicOp::LoadAcquireU64,
                    args: vec![],
                    ordering: MemoryOrdering::Acquire,
                    scope,
                    dtype: DType::U64,
                    slot_view: None,
                },
            )],
            yields: vec![],
            local_scratches: vec![],
        };

        let ptx_e = PtxEmitter::new(PtxArch::Sm120, "mezkbh_3_ptx", ctx.direct_launch_abi());
        let env_ptx = LowerEnv::with_block_dim_x(&ctx, Some(64));
        env_ptx.set_cta_coop_mode(true);
        let _ = env_ptx.ensure_cta_reduce_smem_base(&ptx_e, 2);
        lower_block(&ptx_e, &block, &env_ptx).expect("lower PTX acquire broadcast");
        let ptx_src = ptx_e.finish();
        assert!(
            ptx_src.contains(expected_ptx_membar),
            "mezkbh #3 ({scope:?}): CTA-uniform acquire broadcast must emit {expected_ptx_membar}:\n{ptx_src}"
        );

        let msl_e = MslEmitter::new(MslVersion::Metal3_2, "mezkbh_3_msl", ctx.direct_launch_abi());
        let env_msl = LowerEnv::with_block_dim_x(&ctx, Some(64));
        env_msl.set_cta_coop_mode(true);
        let _ = env_msl.ensure_cta_reduce_smem_base(&msl_e, 2);
        lower_block(&msl_e, &block, &env_msl).expect("lower MSL acquire broadcast");
        let msl_src = msl_e.try_finish().expect("finish MSL");
        assert!(
            msl_src.contains("threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);"),
            "mezkbh #3 ({scope:?}): MSL CTA-uniform acquire broadcast must emit SharedAndDevice barrier:\n{msl_src}"
        );
        if scope == SyncScope::System {
            assert!(
                msl_src.contains("static_cast<thread_scope>(3)"),
                "mezkbh #3 (System): MSL CTA-uniform acquire broadcast must carry system scope fence:\n{msl_src}"
            );
        }
    }
}

/// `mezkbh` #4 witness:
/// 1. `spirv-val --target-env vulkan1.3` validates all admitted `barrier_explicit`
///    combinations and `SpirvEmitter` panics on unrepresentable `Subgroup+Workgroup`
///    narrowing and `MemScope::System` (`CrossDevice`).
/// 2. CPU `c_emit` preserves `MemScope`/`MemDomain` and emits `__atomic_thread_fence`
///    for `MemDomain::SharedAndDevice` / `MemDomain::Device`.
#[test]
fn mezkbh_4_barrier_explicit_spirv_val_and_cpu_device_fence() {
    use crate::cpu::{CpuIsa, CpuSimdEmitter};
    use crate::spirv::{SpirvEmitter, SpirvTarget};
    use crate::{ExecScope, MemDomain, MemOrder, MemScope};

    // 1. All admitted Vulkan 1.3 SPIR-V barrier combinations validate cleanly.
    let spv = SpirvEmitter::new(SpirvTarget::vulkan_1_3(), "mezkbh_4_spv_valid", crate::DirectLaunchAbi::new(16, 16));
    spv.set_kernel_meta(crate::KernelMeta {
        block_threads: 64,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
        max_smem_bytes: 0,
        pdl_policy: crate::PdlPolicy::disabled(),
    });
    spv.barrier_explicit(ExecScope::Workgroup, MemScope::Workgroup, MemOrder::AcqRel, MemDomain::Shared);
    spv.barrier_explicit(ExecScope::Workgroup, MemScope::Workgroup, MemOrder::AcqRel, MemDomain::SharedAndDevice);
    spv.barrier_explicit(ExecScope::Workgroup, MemScope::Device, MemOrder::AcqRel, MemDomain::Device);
    spv.barrier_explicit(ExecScope::Workgroup, MemScope::Device, MemOrder::AcqRel, MemDomain::SharedAndDevice);
    spv.barrier_explicit(ExecScope::Subgroup, MemScope::Subgroup, MemOrder::AcqRel, MemDomain::Shared);
    spv.barrier_explicit(ExecScope::Subgroup, MemScope::Subgroup, MemOrder::AcqRel, MemDomain::SharedAndDevice);
    let module = spv.finish();
    if let Ok(mut child) = std::process::Command::new("spirv-val")
        .arg("--target-env")
        .arg("vulkan1.3")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
    {
        use std::io::Write as _;
        let mut bytes = Vec::with_capacity(module.words.len() * 4);
        for w in &module.words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        child.stdin.take().unwrap().write_all(&bytes).unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(
            output.status.success(),
            "mezkbh #4: spirv-val --target-env vulkan1.3 failed:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    // 2. Unrepresentable Subgroup + Workgroup narrowing must panic!
    let narrow_res = std::panic::catch_unwind(|| {
        let bad = SpirvEmitter::new(SpirvTarget::vulkan_1_3(), "mezkbh_4_narrow", crate::DirectLaunchAbi::new(16, 16));
        bad.barrier_explicit(
            ExecScope::Subgroup,
            MemScope::Workgroup,
            MemOrder::AcqRel,
            MemDomain::Shared,
        );
    });
    assert!(
        narrow_res.is_err(),
        "mezkbh #4: SPIR-V must panic rather than silently narrow Subgroup+Workgroup"
    );

    // 3. Unrepresentable MemScope::System (CrossDevice) must panic!
    let sys_res = std::panic::catch_unwind(|| {
        let bad = SpirvEmitter::new(SpirvTarget::vulkan_1_3(), "mezkbh_4_sys", crate::DirectLaunchAbi::new(16, 16));
        bad.barrier_explicit(
            ExecScope::Workgroup,
            MemScope::System,
            MemOrder::AcqRel,
            MemDomain::SharedAndDevice,
        );
    });
    assert!(
        sys_res.is_err(),
        "mezkbh #4: SPIR-V must panic on unrepresentable MemScope::System (CrossDevice)"
    );

    // 4. CPU c_emit emits `__atomic_thread_fence(__ATOMIC_ACQ_REL)` for SharedAndDevice.
    let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "mezkbh_4_cpu_fence");
    cpu.barrier_explicit(
        ExecScope::Workgroup,
        MemScope::Workgroup,
        MemOrder::AcqRel,
        MemDomain::Shared,
    );
    cpu.barrier_explicit(
        ExecScope::Workgroup,
        MemScope::Device,
        MemOrder::AcqRel,
        MemDomain::SharedAndDevice,
    );
    let c_src = cpu.finish_c_source();
    assert!(
        c_src.contains("atomic_signal_fence(memory_order_acq_rel);"),
        "mezkbh #4: CPU Shared-only barrier should emit compiler signal fence:\n{c_src}"
    );
    assert!(
        c_src.contains("__atomic_thread_fence(__ATOMIC_ACQ_REL);"),
        "mezkbh #4: CPU SharedAndDevice barrier must emit __atomic_thread_fence(__ATOMIC_ACQ_REL):\n{c_src}"
    );
}

/// `mezkbh` #5 witness: indexing Program A (guarded `StmtId(1)`) then Program B
/// (unconditional `StmtId(1)`) on the same `LoweringContext` must replace
/// `ProgramIndex` completely so Program B's `StmtId(1)` has empty guards.
#[test]
fn mezkbh_5_program_index_build_clears_stale_guards_across_programs() {
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_lang::types::DType;
    use seismic_loop_ir::{
        PrecisionContract, Block, ControlScopeId, LoopProgram, PureExpr, Stmt, StmtId, ValId,
        WorkDomainId,
    };

    let guarded_stmt = (
        StmtId(1),
        Stmt::Let {
            dst: ValId(0),
            expr: PureExpr::Const(ReferenceScalar::U32(1)),
            dtype: DType::U32,
        },
    );
    let prog_a = LoopProgram {
        source_hash: 0x0E2B_0005,
        params: vec![],
        tensors: vec![],
        result: seismic_loop_ir::RegionValue::Tuple(vec![]),
        use_edges: vec![],
        precision: PrecisionContract::default_fidelity_margin(),
        work_domains: vec![],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(
                StmtId(0),
                Stmt::If {
                    cond: PureExpr::Const(ReferenceScalar::Bool(true)),
                    then_block: Block {
                        scope: ControlScopeId(1),
                        domain: WorkDomainId(0),
                        params: vec![],
                        stmts: vec![guarded_stmt.clone()],
                        yields: vec![],
                        local_scratches: vec![],
                    },
                    else_block: Block {
                        scope: ControlScopeId(2),
                        domain: WorkDomainId(0),
                        params: vec![],
                        stmts: vec![],
                        yields: vec![],
                        local_scratches: vec![],
                    },
                    joins: vec![],
                },
            )],
            yields: vec![],
            local_scratches: vec![],
        },
    };
    let prog_b = LoopProgram {
        source_hash: 0x0E2B_0006,
        params: vec![],
        tensors: vec![],
        result: seismic_loop_ir::RegionValue::Tuple(vec![]),
        use_edges: vec![],
        precision: PrecisionContract::default_fidelity_margin(),
        work_domains: vec![],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![guarded_stmt],
            yields: vec![],
            local_scratches: vec![],
        },
    };

    let ctx_a = LoweringContext::default().with_program(&prog_a);
    assert!(
        ctx_a
            .index
            .stmt_if_guards()
            .get(&StmtId(1))
            .is_some_and(|g| g.len() == 1),
        "Program A StmtId(1) must be guarded"
    );

    let ctx_b = ctx_a.with_program(&prog_b);
    assert!(
        ctx_b
            .index
            .stmt_if_guards()
            .get(&StmtId(1))
            .map_or(true, Vec::is_empty),
        "mezkbh #5: Program B's unconditional StmtId(1) must not inherit Program A's guard"
    );
}

/// `mezkbh` #6 witness: under `AdmitContract::Exact`, `PureMathOp::Exp(902/32768)`
/// produces exact `0x3f839288` and `PureMathOp::Exp2(15/8192)` produces exact
/// `0x3f80299d`, matching `seismic_lang::reference_math` bit-for-bit on both
/// CPU VM and compiled native C11.
#[test]
fn mezkbh_6_exact_exp_and_exp2_match_reference_math_bit_for_bit() {
    use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    use seismic_lang::intrinsics::MathOp;
    use seismic_lang::reference_math::{evaluate, scalar_recipe, ReferenceScalar, ScalarOp};
    use seismic_lang::types::DType;
    use seismic_loop_ir::{
        PrecisionContract, Block, ControlScopeId, PureExpr, PureMathOp, Stmt, StmtId, TensorId,
        WorkDomainId,
    };

    let x_exp: f32 = 902.0 / 32768.0;
    let x_exp2: f32 = 15.0 / 8192.0;

    let ref_exp_bits = match evaluate(
        &scalar_recipe(ScalarOp::Math(MathOp::Exp), &[DType::F32]),
        &[ReferenceScalar::F32(x_exp.to_bits())],
    )
    .unwrap()
    {
        ReferenceScalar::F32(b) => b,
        other => panic!("unexpected ref exp: {other:?}"),
    };
    let ref_exp2_bits = match evaluate(
        &scalar_recipe(ScalarOp::Math(MathOp::Exp2), &[DType::F32]),
        &[ReferenceScalar::F32(x_exp2.to_bits())],
    )
    .unwrap()
    {
        ReferenceScalar::F32(b) => b,
        other => panic!("unexpected ref exp2: {other:?}"),
    };
    assert_eq!(ref_exp_bits, 0x3f83_9288, "reference_math exp(902/32768) oracle");
    assert_eq!(ref_exp2_bits, 0x3f80_299d, "reference_math exp2(15/8192) oracle");

    let mut ctx = LoweringContext::default();
    ctx.policy.precision = PrecisionContract::Exact;
    ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
    ctx.abi.tensor_elem_bytes.insert(TensorId(0), 4);

    let block = Block {
        scope: ControlScopeId(0),
        domain: WorkDomainId(0),
        params: vec![],
        stmts: vec![
            (
                StmtId(1),
                Stmt::Store {
                    scope: ControlScopeId(0),
                    tensor: TensorId(0),
                    indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                    value: PureExpr::Math {
                        op: PureMathOp::Exp,
                        args: vec![PureExpr::Const(ReferenceScalar::F32(x_exp.to_bits()))],
                        dtype: DType::F32,
                    },
                },
            ),
            (
                StmtId(2),
                Stmt::Store {
                    scope: ControlScopeId(0),
                    tensor: TensorId(0),
                    indices: vec![PureExpr::Const(ReferenceScalar::U32(1))],
                    value: PureExpr::Math {
                        op: PureMathOp::Exp2,
                        args: vec![PureExpr::Const(ReferenceScalar::F32(x_exp2.to_bits()))],
                        dtype: DType::F32,
                    },
                },
            ),
        ],
        yields: vec![],
        local_scratches: vec![],
    };

    let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "mezkbh_6_exact_math");
    cpu.set_exact_math(true);
    let env = LowerEnv::new(&ctx);
    lower_block(&cpu, &block, &env).expect("lower Exact exp/exp2");

    // 1. CPU VM execution must match reference_math bit-for-bit.
    let mut mem_vm = CpuExecMemory::new();
    mem_vm.set_f32s(0, &[0.0, 0.0]);
    let params = CpuExecParams::default();
    cpu.execute(&mut mem_vm, &params).expect("exec CPU VM");
    assert_eq!(
        mem_vm.read_f32(0, 0).unwrap().to_bits(),
        ref_exp_bits,
        "mezkbh #6: CPU VM Exact Exp(902/32768) must equal 0x{:08x}",
        ref_exp_bits
    );
    assert_eq!(
        mem_vm.read_f32(0, 1).unwrap().to_bits(),
        ref_exp2_bits,
        "mezkbh #6: CPU VM Exact Exp2(15/8192) must equal 0x{:08x}",
        ref_exp2_bits
    );

    // 2. Native C11 execution must match reference_math bit-for-bit.
    let compiled = cpu.compile_native().expect("compile native C11");
    let mut mem_c = CpuExecMemory::new();
    mem_c.set_f32s(0, &[0.0, 0.0]);
    compiled
        .execute_memory(&mut mem_c, &params)
        .expect("exec native C11");
    assert_eq!(
        mem_c.read_f32(0, 0).unwrap().to_bits(),
        ref_exp_bits,
        "mezkbh #6: Native C11 Exact Exp(902/32768) must equal 0x{:08x}",
        ref_exp_bits
    );
    assert_eq!(
        mem_c.read_f32(0, 1).unwrap().to_bits(),
        ref_exp2_bits,
        "mezkbh #6: Native C11 Exact Exp2(15/8192) must equal 0x{:08x}",
        ref_exp2_bits
    );
}

/// m93dsb #1 witness: `quantize_f32_slice_to_i8_packed` (shared by `contract_quantized.rs`
/// and `emit_exact_signed_i8_scale2_pipeline`) must use canonical IEEE-754 ties-to-even
/// rounding (`0.5 -> 0`, `1.5 -> 2`, `-0.5 -> 0`, `-1.5 -> -2`) and NaN masking (`NaN -> 0`
/// without poisoning `scale_x`).
#[test]
fn m93dsb_1_quantize_f32_slice_to_i8_packed_ties_to_even_and_nan_safe() {
    use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    use crate::lower::contract_quantized::quantize_f32_slice_to_i8_packed;
    use crate::SimtBuilder;

    let emitter = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "test_quant_i8_ties_to_even");
    let in_base = emitter.load_buf_base(0);
    let out_q_base = emitter.load_buf_base(1);
    let out_scale_base = emitter.load_buf_base(2);

    let mut vals = Vec::with_capacity(16);
    for i in 0..16u32 {
        vals.push(emitter.ld_global_f32(in_base, emitter.const_u32(i * 4)));
    }
    let (q4_words, scale_x) = quantize_f32_slice_to_i8_packed(&emitter, &vals);
    for (w, word) in q4_words.into_iter().enumerate() {
        emitter.st_global_u32(out_q_base, emitter.const_u32((w as u32) * 4), word);
    }
    emitter.st_global_f32(out_scale_base, emitter.const_u32(0), scale_x);

    let mut input = [0.0f32; 16];
    input[0] = 127.0;
    input[1] = 0.5; // ties-to-even => 0 (NOT 1!)
    input[2] = f32::NAN; // masked to 0, must NOT poison scale_x
    input[3] = 1.5; // ties-to-even => 2
    input[4] = -0.5; // ties-to-even => 0
    input[5] = -1.5; // ties-to-even => -2
    input[6] = 2.5; // ties-to-even => 2
    input[7] = 3.5; // ties-to-even => 4

    let mut mem = CpuExecMemory::new();
    mem.set_f32s(0, &input);
    mem.set_u32s(1, &[0u32; 4]);
    mem.set_f32s(2, &[0.0f32]);

    emitter
        .execute(&mut mem, &CpuExecParams::default())
        .expect("exec quantize_f32_slice_to_i8_packed");

    let got_scale = mem.read_f32(2, 0).expect("read scale");
    assert_eq!(got_scale, 1.0, "NaN must be masked so amax=127.0 => scale_x=1.0");

    let w0 = mem.read_u32(1, 0).expect("read w0");
    let w1 = mem.read_u32(1, 1).expect("read w1");
    let q0 = (w0 & 0xFF) as u8 as i8;
    let q1 = ((w0 >> 8) & 0xFF) as u8 as i8;
    let q2 = ((w0 >> 16) & 0xFF) as u8 as i8;
    let q3 = ((w0 >> 24) & 0xFF) as u8 as i8;
    let q4 = (w1 & 0xFF) as u8 as i8;
    let q5 = ((w1 >> 8) & 0xFF) as u8 as i8;
    let q6 = ((w1 >> 16) & 0xFF) as u8 as i8;
    let q7 = ((w1 >> 24) & 0xFF) as u8 as i8;
    assert_eq!(
        [q0, q1, q2, q3, q4, q5, q6, q7],
        [127, 0, 0, 2, 0, -2, 2, 4],
        "m93dsb #1: must match canonical ties-to-even + NaN-safe QuantizeSubblockI8"
    );
}

#[test]
fn mgxxdf_mu6xww_slot_layout_proof_k_interleave_and_split_reduce_u64() {
    use seismic_lang::intrinsics::AtomicOp;
    use seismic_loop_ir::{MemoryOrdering, SyncScope};
    use seismic_schedule::PartialMergeSpec;
    // 1. Subview of 4 words from an 8-word buffer (`x[0..4]`): `SlotViewBound::Contiguous`
    //    must prevent watchdog writes to neighboring words 4..7!
    {
        let mut ctx = LoweringContext::default();
        ctx.policy.supports_in_dispatch_host_poll = true;
        ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
        ctx.abi.tensor_elem_bytes.insert(TensorId(0), 4);
        ctx.abi.tensor_dtypes.insert(TensorId(0), DType::I32);
        ctx.abi
            .tensor_extents
            .insert(TensorId(0), vec![SymExpr::Const(8)]);
        ctx.abi
            .tensor_strides
            .insert(TensorId(0), vec![SymExpr::Const(1)]);
        ctx.abi.awaited_tensors.insert(TensorId(0));

        let subview_block = Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(
                StmtId(1),
                Stmt::Atomic {
                    scope_id: ControlScopeId(0),
                    dst_val: ValId(0),
                    op: AtomicOp::AwaitSlot,
                    tensor: TensorId(0),
                    indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                    args: vec![PureExpr::Const(ReferenceScalar::U64(7))],
                    ordering: MemoryOrdering::AcqRel,
                    scope: SyncScope::System,
                    dtype: DType::Bool,
                    slot_view: Some(seismic_loop_ir::SlotViewBound::Contiguous {
                        last_extent: SymExpr::Const(4),
                        last_index: PureExpr::Const(ReferenceScalar::I32(0)),
                        proven_divisors: vec![],
                        phys_proven_min_extent: Some(8),
                        view_proven_min_extent: Some(4),
                        ring_slot: None,
                    }),
                },
            )],
            yields: vec![],
            local_scratches: vec![],
        };
        let ptx = PtxEmitter::new(PtxArch::Sm120, "subview_4_of_8", ctx.direct_launch_abi());
        let env = LowerEnv::new(&ctx);
        lower_block(&ptx, &subview_block, &env).expect("4-word subview has >= 16B record");
        let src = ptx.finish();
        assert!(
            !src.contains("ld.acquire.sys.global.u32") && !src.contains("st.release.sys.global.u64"),
            "mgxxdf #1: 4-word subview of 8-word buffer must NOT emit watchdog writes to words 4..7:\n{src}"
        );

        // 2. `await_slot(x[6], q)` on `[8] i32` has only 8B remaining (< 16B) -> MUST fail closed!
        let short_block = Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(
                StmtId(2),
                Stmt::Atomic {
                    scope_id: ControlScopeId(0),
                    dst_val: ValId(1),
                    op: AtomicOp::AwaitSlot,
                    tensor: TensorId(0),
                    indices: vec![PureExpr::Const(ReferenceScalar::I32(6))],
                    args: vec![PureExpr::Const(ReferenceScalar::U64(7))],
                    ordering: MemoryOrdering::AcqRel,
                    scope: SyncScope::System,
                    dtype: DType::Bool,
                    slot_view: None,
                },
            )],
            yields: vec![],
            local_scratches: vec![],
        };
        let ptx2 = PtxEmitter::new(PtxArch::Sm120, "short_x6", ctx.direct_launch_abi());
        let env2 = LowerEnv::new(&ctx);
        let err = lower_block(&ptx2, &short_block, &env2)
            .expect_err("mgxxdf #1: await_slot(x[6], q) on [8] i32 must be rejected (< 16B)");
        assert!(err.contains("16-byte record"), "unexpected error: {err}");

        // 3. `await_slot(x[1], q)` on `[8] i32` is misaligned (4B offset) -> MUST fail closed!
        let misalign_block = Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(
                StmtId(3),
                Stmt::Atomic {
                    scope_id: ControlScopeId(0),
                    dst_val: ValId(2),
                    op: AtomicOp::AwaitSlot,
                    tensor: TensorId(0),
                    indices: vec![PureExpr::Const(ReferenceScalar::I32(1))],
                    args: vec![PureExpr::Const(ReferenceScalar::U64(7))],
                    ordering: MemoryOrdering::AcqRel,
                    scope: SyncScope::System,
                    dtype: DType::Bool,
                    slot_view: None,
                },
            )],
            yields: vec![],
            local_scratches: vec![],
        };
        let ptx3 = PtxEmitter::new(PtxArch::Sm120, "misalign_x1", ctx.direct_launch_abi());
        let env3 = LowerEnv::new(&ctx);
        let err3 = lower_block(&ptx3, &misalign_block, &env3)
            .expect_err("mgxxdf #1: misaligned await_slot(x[1], q) must be rejected");
        assert!(err3.contains("8-byte aligned"), "unexpected error: {err3}");
    }

    // 4. `ProtocolNode` on `[FLIGHT=2, 4] i32` with strides `[8, 1]` (`slot_stride = 32B`
    //    but last-row extent is only 4 words = 16B!) -> MUST NOT emit watchdog!
    {
        let mut ctx = LoweringContext::default();
        ctx.policy.supports_in_dispatch_host_poll = true;
        ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
        ctx.abi.tensor_elem_bytes.insert(TensorId(0), 4);
        ctx.abi.tensor_dtypes.insert(TensorId(0), DType::I32);
        ctx.abi
            .tensor_extents
            .insert(TensorId(0), vec![SymExpr::Const(2), SymExpr::Const(4)]);
        ctx.abi
            .tensor_strides
            .insert(TensorId(0), vec![SymExpr::Const(8), SymExpr::Const(1)]);
        ctx.abi.awaited_tensors.insert(TensorId(0));

        let empty_blk = Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![],
            yields: vec![],
            local_scratches: vec![],
        };
        let proto = ProtocolNode {
            slot_tensor: TensorId(0),
            stamp_expr: PureExpr::Const(ReferenceScalar::U64(1)),
            generation: 1,
            slot_layout: seismic_schedule::SlotRingLayout {
                flight_slots: 2,
                slot_stride_bytes: 32,
                req_offset_bytes: 0,
                ans_offset_bytes: 8,
            },
            failure_tensor: None,
            cancel_supported: true,
            slot_reusable_while_issued: true,
            on_success: empty_blk.clone(),
            on_failure: empty_blk,
        };
        let ptx = PtxEmitter::new(PtxArch::Sm120, "proto_strided_4", ctx.direct_launch_abi());
        let env = LowerEnv::new(&ctx);
        let solved = seismic_schedule::scratch::solve_launch_local_layout(
            &[seismic_schedule::scratch::wait_status_request(false)], 4, &|_| None,
        ).unwrap();
        env.set_kernel_local_layout(solved.layout, solved.derived_fences);
        // A valid generation cannot rescue an invalid executable stamp.
        for stamp in [
            ReferenceScalar::I32(-1),
            ReferenceScalar::F32(1.0f32.to_bits()),
            ReferenceScalar::Bool(true),
            ReferenceScalar::U64(1u64 << 63),
        ] {
            let invalid = ProtocolNode { stamp_expr: PureExpr::Const(stamp), ..proto.clone() };
            let error = lower_in_dispatch_wait(&ptx, &invalid, &env, |_| Ok(())).unwrap_err();
            assert!(error.contains("invalid protocol stamp"), "{error}");
        }
        for ans_offset_bytes in [0, u32::MAX - 7] {
            let layout = seismic_schedule::SlotRingLayout { ans_offset_bytes, ..proto.slot_layout };
            assert!(layout.validate().is_err());
        }
        lower_in_dispatch_wait(&ptx, &proto, &env, |_| Ok(()))
            .expect("ProtocolNode lowering must succeed");
        let src = ptx.finish();
        assert!(
            !src.contains("ld.acquire.sys.global.u32") && !src.contains("st.release.sys.global.u64"),
            "mu6xww #1: ProtocolNode on [FLIGHT, 4] i32 with [8, 1] strides must NOT emit watchdog:\n{src}"
        );
    }

    // 5. `K`-interleave rejects `for k in 0..col+1` (end depends on `col_ax`).
    {
        let col_ax = AxisId(1);
        let k_ax = AxisId(2);
        let carry_vid = ValId(0);
        let for_stmt = Stmt::For {
            domain: WorkDomainId(1),
            axis: k_ax,
            start: SymExpr::Const(0),
            end: SymExpr::Add(
                Box::new(SymExpr::Axis(col_ax)),
                Box::new(SymExpr::Const(1)),
            ),
            step: SymExpr::Const(1),
            parallel: false,
            carries: vec![(
                carry_vid,
                DType::F32,
                PureExpr::Const(ReferenceScalar::F32(0.0_f32.to_bits())),
                PureExpr::Binary {
                    op: PureBinaryOp::Add,
                    lhs: Box::new(PureExpr::Val(carry_vid)),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::F32(1.0_f32.to_bits()))),
                    dtype: DType::F32,
                },
            )],
            body: Block {
                scope: ControlScopeId(1),
                domain: WorkDomainId(1),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: vec![],
            },
        };
        let ctx = LoweringContext::default();
        let pairs = vec![(StmtId(0), &for_stmt)];
        let plan = try_extract_warp_tiled_k_interleave_plan(
            &pairs,
            AxisId(99),
            col_ax,
            seismic_schedule::ReductionOrder::AssociativeTree,
            &ctx,
        );
        assert!(
            plan.is_none(),
            "mgxxdf #3: K-interleave must reject loop whose end `col + 1` depends on col_ax"
        );
    }

    // 6. `SplitReduce` with `K = u32::MAX` computes chunk/bounds in wide `u64` (never wraps to 0).
    {
        let k_ax = AxisId(0);
        let carry_vid = ValId(0);
        let load_vid = ValId(1);
        let for_stmt = Stmt::For {
            domain: WorkDomainId(0),
            axis: k_ax,
            start: SymExpr::Const(0),
            end: SymExpr::Const(i64::from(u32::MAX)),
            step: SymExpr::Const(1),
            parallel: false,
            carries: vec![(
                carry_vid,
                DType::F32,
                PureExpr::Const(ReferenceScalar::F32(0.0_f32.to_bits())),
                PureExpr::Binary {
                    op: PureBinaryOp::Add,
                    lhs: Box::new(PureExpr::Val(carry_vid)),
                    rhs: Box::new(PureExpr::Val(load_vid)),
                    dtype: DType::F32,
                },
            )],
            body: Block {
                scope: ControlScopeId(1),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![(
                    StmtId(1),
                    Stmt::Load {
                        scope: ControlScopeId(1),
                        dst: load_vid,
                        tensor: TensorId(0),
                        indices: vec![PureExpr::Axis(k_ax)],
                        dtype: DType::F32,
                        component: None,
                    },
                )],
                yields: vec![],
                local_scratches: vec![],
            },
        };
        let mut ctx = LoweringContext::default();
        ctx.index = ProgramIndex::builder()
            .source_stmt(StmtId(0), for_stmt)
            .build();
        ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
        ctx.abi.tensor_ordinals.insert(TensorId(1), 1);
        ctx.abi.tensor_elem_bytes.insert(TensorId(0), 4);
        ctx.abi.tensor_elem_bytes.insert(TensorId(1), 4);
        ctx.abi.tensor_dtypes.insert(TensorId(0), DType::F32);
        ctx.abi.tensor_dtypes.insert(TensorId(1), DType::F32);
        ctx.abi
            .tensor_strides
            .insert(TensorId(0), vec![SymExpr::Const(1)]);
        ctx.abi
            .tensor_strides
            .insert(TensorId(1), vec![SymExpr::Const(1)]);

        let node = ScheduledNode {
            kind: ScheduledNodeKind::PartitionedReduce {
                stmts: vec![StmtId(0)],
                merge: PartialMergeSpec {
                    partitions: SymExpr::Const(64),
                    partial_state_vals: vec![ValId(0)],
                    empty_identity: vec![PureExpr::Const(ReferenceScalar::F32(0.0_f32.to_bits()))],
                    combine_block: Block {
                        scope: ControlScopeId(0),
                        domain: WorkDomainId(0),
                        params: vec![],
                        stmts: vec![],
                        yields: vec![],
                        local_scratches: vec![],
                    },
                    partial_residency: ValueResidency::Register,
                },
            },
            work_domains: vec![WorkDomainId(0)],
            mapping: ExecutionMapping::GpuSimt {
                cta_axes: [0, 1, 2],
                warp_axis: 0,
                lane_axis: 0,
            },
            outputs: vec![],
        };
        let split_spec = seismic_schedule::SplitReduceSpec {
            role: seismic_schedule::SplitReduceRole::Partial,
            partitions: SymExpr::Const(64),
            outer_extent: SymExpr::Const(1),
            outer_axis: None,
            partial_tensor: TensorId(1),
            state_len: 1,
        };
        let ptx = PtxEmitter::new(PtxArch::Sm120, "split_reduce_u32_max", ctx.direct_launch_abi());
        let env = LowerEnv::with_block_dim_x(&ctx, Some(64));
        env.state.borrow_mut().root_execution_mode = RootExecutionMode::ParallelGrid;
        lower_split_partitioned_reduce(&ptx, &node, &[StmtId(0)], &split_spec, &env)
            .expect("SplitReduce with K=u32::MAX must lower cleanly");
        let src = ptx.finish();
        assert!(
            src.contains("div.u64"),
            "mgxxdf #2: SplitReduce chunk ceil-div must run in wide u64 (div.u64) so K=u32::MAX never wraps:\n{src}"
        );
    }
}

#[test]
fn mcsgv5_3_await_slot_symbolic_extent_and_immutable_watchdog() {
    use seismic_lang::intrinsics::AtomicOp;
    use seismic_loop_ir::{MemoryOrdering, StorageAccess, SyncScope, TensorRole};
    // 1. Symbolic extent `[W] i32` where `W` is not statically proven >= offset + 4
    //    MUST fail closed in `prove_slot_layout`.
    {
        let mut ctx = LoweringContext::default();
        ctx.policy.supports_in_dispatch_host_poll = true;
        ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
        ctx.abi.tensor_elem_bytes.insert(TensorId(0), 4);
        ctx.abi.tensor_dtypes.insert(TensorId(0), DType::I32);
        ctx.abi
            .tensor_extents
            .insert(TensorId(0), vec![SymExpr::Param(ValId(50))]);
        ctx.abi
            .tensor_strides
            .insert(TensorId(0), vec![SymExpr::Const(1)]);
        ctx.abi.param_words.insert(ValId(50), 0);
        ctx.index = ProgramIndex::builder()
            .tensor_access(TensorId(0), StorageAccess::Awaited)
            .tensor_role(TensorId(0), TensorRole::InOut)
            .build();

        let sym_block = Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(
                StmtId(1),
                Stmt::Atomic {
                    scope_id: ControlScopeId(0),
                    dst_val: ValId(0),
                    op: AtomicOp::AwaitSlot,
                    tensor: TensorId(0),
                    indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                    args: vec![PureExpr::Const(ReferenceScalar::U64(7))],
                    ordering: MemoryOrdering::AcqRel,
                    scope: SyncScope::System,
                    dtype: DType::Bool,
                    slot_view: None,
                },
            )],
            yields: vec![],
            local_scratches: vec![],
        };
        let ptx = PtxEmitter::new(PtxArch::Sm120, "sym_extent_slot", ctx.direct_launch_abi());
        let env = LowerEnv::new(&ctx);
        let err = lower_block(&ptx, &sym_block, &env)
            .expect_err("mcsgv5 (3): symbolic extent [W] i32 must be rejected");
        assert!(
            err.contains("symbolic extent"),
            "unexpected error for symbolic extent: {err}"
        );
    }

    // 2. Immutable `&await` (`TensorRole::Input` + `StorageAccess::Awaited`) on `[8] i32`
    //    MUST NOT emit watchdog writes, whereas mutable `&await mut` (`TensorRole::InOut`)
    //    on `[8] i32` MAY emit watchdog writes.
    for (role, expect_watchdog) in [(TensorRole::Input, false), (TensorRole::InOut, true)] {
        let mut ctx = LoweringContext::default();
        ctx.policy.supports_in_dispatch_host_poll = true;
        ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
        ctx.abi.tensor_elem_bytes.insert(TensorId(0), 4);
        ctx.abi.tensor_dtypes.insert(TensorId(0), DType::I32);
        ctx.abi
            .tensor_extents
            .insert(TensorId(0), vec![SymExpr::Const(8)]);
        ctx.abi
            .tensor_strides
            .insert(TensorId(0), vec![SymExpr::Const(1)]);
        ctx.abi.awaited_tensors.insert(TensorId(0));
        ctx.index = ProgramIndex::builder()
            .tensor_access(TensorId(0), StorageAccess::Awaited)
            .tensor_role(TensorId(0), role)
            .build();

        let blk = Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(
                StmtId(1),
                Stmt::Atomic {
                    scope_id: ControlScopeId(0),
                    dst_val: ValId(0),
                    op: AtomicOp::AwaitSlot,
                    tensor: TensorId(0),
                    indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                    args: vec![PureExpr::Const(ReferenceScalar::U64(7))],
                    ordering: MemoryOrdering::AcqRel,
                    scope: SyncScope::System,
                    dtype: DType::Bool,
                    slot_view: None,
                },
            )],
            yields: vec![],
            local_scratches: vec![],
        };
        let ptx = PtxEmitter::new(PtxArch::Sm120, "await_mutability", ctx.direct_launch_abi());
        let env = LowerEnv::new(&ctx);
        lower_block(&ptx, &blk, &env).expect("8-word awaited slot lowers");
        let src = ptx.finish();
        let has_watchdog_write = src.contains("st.release.sys.global.u64");
        assert_eq!(
            has_watchdog_write, expect_watchdog,
            "mcsgv5 (3): role={role:?} watchdog write expectation mismatch:\n{src}"
        );
    }
}

#[test]
fn mcsgv5_4_split_reduce_nonzero_start_step_distinguishes_ordinal_and_coord() {
    use seismic_schedule::PartialMergeSpec;

    let row_ax = AxisId(10);
    let k_ax = AxisId(11);
    let carry_vid = ValId(0);
    let load_vid = ValId(1);

    // Outer loop: `for row in 5..7` (start=5, end=7, step=1 -> 2 rows: 5 and 6).
    let inner_for = Stmt::For {
        domain: WorkDomainId(1),
        axis: k_ax,
        start: SymExpr::Const(0),
        end: SymExpr::Const(64),
        step: SymExpr::Const(1),
        parallel: false,
        carries: vec![(
            carry_vid,
            DType::F32,
            PureExpr::Const(ReferenceScalar::F32(0.0_f32.to_bits())),
            PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs: Box::new(PureExpr::Val(carry_vid)),
                rhs: Box::new(PureExpr::Val(load_vid)),
                dtype: DType::F32,
            },
        )],
        body: Block {
            scope: ControlScopeId(1),
            domain: WorkDomainId(1),
            params: vec![],
            stmts: vec![(
                StmtId(2),
                Stmt::Load {
                    scope: ControlScopeId(1),
                    dst: load_vid,
                    tensor: TensorId(0),
                    indices: vec![PureExpr::Axis(row_ax), PureExpr::Axis(k_ax)],
                    dtype: DType::F32,
                    component: None,
                },
            )],
            yields: vec![],
            local_scratches: vec![],
        },
    };
    let outer_for = Stmt::For {
        domain: WorkDomainId(0),
        axis: row_ax,
        start: SymExpr::Const(5),
        end: SymExpr::Const(7),
        step: SymExpr::Const(1),
        parallel: true,
        carries: vec![],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(StmtId(1), inner_for.clone())],
            yields: vec![],
            local_scratches: vec![],
        },
    };

    let mut ctx = LoweringContext::default();
    ctx.index = ProgramIndex::builder()
        .source_stmt(StmtId(0), outer_for)
        .source_stmt(StmtId(1), inner_for)
        .axis_bound(row_ax, (SymExpr::Const(5), SymExpr::Const(7)))
        .build();
    ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
    ctx.abi.tensor_ordinals.insert(TensorId(1), 1);
    ctx.abi.tensor_elem_bytes.insert(TensorId(0), 4);
    ctx.abi.tensor_elem_bytes.insert(TensorId(1), 4);
    ctx.abi.tensor_dtypes.insert(TensorId(0), DType::F32);
    ctx.abi.tensor_dtypes.insert(TensorId(1), DType::F32);
    ctx.abi
        .tensor_extents
        .insert(TensorId(0), vec![SymExpr::Const(8), SymExpr::Const(64)]);
    ctx.abi
        .tensor_strides
        .insert(TensorId(0), vec![SymExpr::Const(64), SymExpr::Const(1)]);
    ctx.abi
        .tensor_extents
        .insert(TensorId(1), vec![SymExpr::Const(8)]);
    ctx.abi
        .tensor_strides
        .insert(TensorId(1), vec![SymExpr::Const(1)]);

    let node = ScheduledNode {
        kind: ScheduledNodeKind::PartitionedReduce {
            stmts: vec![StmtId(1)],
            merge: PartialMergeSpec {
                partitions: SymExpr::Const(2),
                partial_state_vals: vec![carry_vid],
                empty_identity: vec![PureExpr::Const(ReferenceScalar::F32(0.0_f32.to_bits()))],
                combine_block: Block {
                    scope: ControlScopeId(0),
                    domain: WorkDomainId(0),
                    params: vec![],
                    stmts: vec![],
                    yields: vec![],
                    local_scratches: vec![],
                },
                partial_residency: ValueResidency::Register,
            },
        },
        work_domains: vec![WorkDomainId(1)],
        mapping: ExecutionMapping::GpuSimt {
            cta_axes: [0, 1, 2],
            warp_axis: 0,
            lane_axis: 0,
        },
        outputs: vec![],
    };

    // Execute Stage 1 (Partial) on CPU VM for ctaid_y = 0 (row 5) and ctaid_y = 1 (row 6).
    let partial_spec = seismic_schedule::SplitReduceSpec {
        role: seismic_schedule::SplitReduceRole::Partial,
        partitions: SymExpr::Const(2),
        outer_extent: SymExpr::Const(2),
        outer_axis: Some(row_ax),
        partial_tensor: TensorId(1),
        state_len: 1,
    };
    let cpu = crate::cpu::CpuSimdEmitter::new(crate::cpu::CpuIsa::ArmNeonSdot, "split_partial_5_7");
    let env = LowerEnv::with_block_dim_x(&ctx, Some(4));
    env.state.borrow_mut().root_execution_mode = RootExecutionMode::ParallelGrid;
    lower_split_partitioned_reduce(&cpu, &node, &[StmtId(1)], &partial_spec, &env)
        .expect("SplitReduce Partial with start=5..7 lowers");

    // Input matrix [8, 64]: row r has constant value `(r + 1) as f32`.
    // Row 5 -> 6.0 per element (32 elems/part -> 192.0 per partition).
    // Row 6 -> 7.0 per element (32 elems/part -> 224.0 per partition).
    let mut x_bytes = Vec::with_capacity(8 * 64 * 4);
    for r in 0..8 {
        for _ in 0..64 {
            x_bytes.extend_from_slice(&((r + 1) as f32).to_le_bytes());
        }
    }
    let mut mem = crate::cpu::CpuExecMemory::new();
    mem.set_bytes(0, x_bytes);
    mem.set_bytes(1, vec![0u8; 4 * 4]); // 2 rows * 2 partitions * 4B

    for cta_y in 0..2u32 {
        for part in 0..2u32 {
            let mut params = crate::cpu::CpuExecParams::default();
            params.ctaid = [part, cta_y, 0];
            cpu.execute_active(&mut mem, &params, 4).expect("exec partial");
        }
    }
    let partials: Vec<f32> = mem
        .bytes(1)
        .unwrap()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(
        partials,
        vec![192.0, 192.0, 224.0, 224.0],
        "mcsgv5 (4): SplitReduce Partial for row in 5..7 must reduce rows 5 (192) and 6 (224) into packed ordinals 0 and 1, got {partials:?}"
    );
}

#[test]
fn wave10b_mr8qk3_1_slot_view_independent_bounds_and_abi_stride_parity() {
    use seismic_lang::intrinsics::AtomicOp;
    use seismic_loop_ir::{MemoryOrdering, StorageAccess, SyncScope, TensorRole};

    // (a) Counterexample 1: physical [64] i32, logical view [0..W-1] (unknown W,
    //     so view_proven_min_extent = None). Must NEVER substitute physical 64 for
    //     unknown logical minimum (W=2 -> 1-word view cannot hold 4-word record!).
    {
        let mut ctx = LoweringContext::default();
        ctx.policy.supports_in_dispatch_host_poll = true;
        ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
        ctx.abi.tensor_elem_bytes.insert(TensorId(0), 4);
        ctx.abi.tensor_dtypes.insert(TensorId(0), DType::I32);
        ctx.abi
            .tensor_extents
            .insert(TensorId(0), vec![SymExpr::Const(64)]);
        ctx.abi
            .tensor_strides
            .insert(TensorId(0), vec![SymExpr::Const(1)]);
        ctx.abi.param_words.insert(ValId(50), 0);
        ctx.abi.awaited_tensors.insert(TensorId(0));
        ctx.index = ProgramIndex::builder()
            .tensor_access(TensorId(0), StorageAccess::Awaited)
            .tensor_role(TensorId(0), TensorRole::InOut)
            .build();

        let sym_w_minus_1 = SymExpr::Sub(
            Box::new(SymExpr::Param(ValId(50))),
            Box::new(SymExpr::Const(1)),
        );
        let blk = Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(
                StmtId(1),
                Stmt::Atomic {
                    scope_id: ControlScopeId(0),
                    dst_val: ValId(0),
                    op: AtomicOp::AwaitSlot,
                    tensor: TensorId(0),
                    indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                    args: vec![PureExpr::Const(ReferenceScalar::U64(7))],
                    ordering: MemoryOrdering::AcqRel,
                    scope: SyncScope::System,
                    dtype: DType::Bool,
                    slot_view: Some(seismic_loop_ir::SlotViewBound::Contiguous {
                        last_extent: sym_w_minus_1,
                        last_index: PureExpr::Const(ReferenceScalar::I32(0)),
                        proven_divisors: vec![],
                        phys_proven_min_extent: Some(64),
                        view_proven_min_extent: None,
                        ring_slot: None,
                    }),
                },
            )],
            yields: vec![],
            local_scratches: vec![],
        };
        let ptx = PtxEmitter::new(PtxArch::Sm120, "mr8qk3_1a_unknown_view", ctx.direct_launch_abi());
        let env = LowerEnv::new(&ctx);
        let err = lower_block(&ptx, &blk, &env).expect_err(
            "mr8qk3 #1a: unknown logical view [0..W-1] on [64] physical must fail closed",
        );
        assert!(
            err.contains("logical view"),
            "expected logical view rejection, got: {err}"
        );
    }

    // (b) Counterexample 2: physical [64] i32 at physical index 8, logical subview
    //     [8..12] (extent 4) at local index 0. Must succeed (physical rem = 56 >= 4,
    //     logical rem = 4 >= 4; must NOT subtract physical index 8 from logical min 4!).
    {
        let mut ctx = LoweringContext::default();
        ctx.policy.supports_in_dispatch_host_poll = true;
        ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
        ctx.abi.tensor_elem_bytes.insert(TensorId(0), 4);
        ctx.abi.tensor_dtypes.insert(TensorId(0), DType::I32);
        ctx.abi
            .tensor_extents
            .insert(TensorId(0), vec![SymExpr::Const(64)]);
        ctx.abi
            .tensor_strides
            .insert(TensorId(0), vec![SymExpr::Const(1)]);
        ctx.abi.awaited_tensors.insert(TensorId(0));
        ctx.index = ProgramIndex::builder()
            .tensor_access(TensorId(0), StorageAccess::Awaited)
            .tensor_role(TensorId(0), TensorRole::InOut)
            .build();

        let blk = Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(
                StmtId(1),
                Stmt::Atomic {
                    scope_id: ControlScopeId(0),
                    dst_val: ValId(0),
                    op: AtomicOp::AwaitSlot,
                    tensor: TensorId(0),
                    indices: vec![PureExpr::Const(ReferenceScalar::I32(8))],
                    args: vec![PureExpr::Const(ReferenceScalar::U64(7))],
                    ordering: MemoryOrdering::AcqRel,
                    scope: SyncScope::System,
                    dtype: DType::Bool,
                    slot_view: Some(seismic_loop_ir::SlotViewBound::Contiguous {
                        last_extent: SymExpr::Const(4),
                        last_index: PureExpr::Const(ReferenceScalar::I32(0)),
                        proven_divisors: vec![],
                        phys_proven_min_extent: Some(64),
                        view_proven_min_extent: Some(4),
                        ring_slot: None,
                    }),
                },
            )],
            yields: vec![],
            local_scratches: vec![],
        };
        let ptx = PtxEmitter::new(PtxArch::Sm120, "mr8qk3_1a_offset_view", ctx.direct_launch_abi());
        let env = LowerEnv::new(&ctx);
        lower_block(&ptx, &blk, &env)
            .expect("mr8qk3 #1a: physical [64]@8 + logical [8..12]@0 must succeed");
    }

    // (c) Counterexample 3: runtime ABI stride `Param(77)` (odd-pitch capable) MUST be
    //     rejected even if `proven_divisors` proved nominal `FW = Param(50)` is even!
    {
        let mut ctx = LoweringContext::default();
        ctx.policy.supports_in_dispatch_host_poll = true;
        ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
        ctx.abi.tensor_elem_bytes.insert(TensorId(0), 4);
        ctx.abi.tensor_dtypes.insert(TensorId(0), DType::I32);
        ctx.abi.tensor_extents.insert(
            TensorId(0),
            vec![SymExpr::Const(4), SymExpr::Param(ValId(50))],
        );
        ctx.abi.tensor_strides.insert(
            TensorId(0),
            vec![SymExpr::Param(ValId(77)), SymExpr::Const(1)],
        );
        ctx.abi.param_words.insert(ValId(50), 0);
        ctx.abi.param_words.insert(ValId(77), 1);
        ctx.abi.awaited_tensors.insert(TensorId(0));
        ctx.index = ProgramIndex::builder()
            .tensor_access(TensorId(0), StorageAccess::Awaited)
            .tensor_role(TensorId(0), TensorRole::InOut)
            .build();

        let blk = Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(
                StmtId(1),
                Stmt::Atomic {
                    scope_id: ControlScopeId(0),
                    dst_val: ValId(0),
                    op: AtomicOp::AwaitSlot,
                    tensor: TensorId(0),
                    indices: vec![
                        PureExpr::Const(ReferenceScalar::I32(1)),
                        PureExpr::Const(ReferenceScalar::I32(0)),
                    ],
                    args: vec![PureExpr::Const(ReferenceScalar::U64(7))],
                    ordering: MemoryOrdering::AcqRel,
                    scope: SyncScope::System,
                    dtype: DType::Bool,
                    slot_view: Some(seismic_loop_ir::SlotViewBound::Contiguous {
                        last_extent: SymExpr::Param(ValId(50)),
                        last_index: PureExpr::Const(ReferenceScalar::I32(0)),
                        proven_divisors: vec![(SymExpr::Param(ValId(50)), 2)],
                        phys_proven_min_extent: Some(16),
                        view_proven_min_extent: Some(16),
                        ring_slot: None,
                    }),
                },
            )],
            yields: vec![],
            local_scratches: vec![],
        };
        let ptx = PtxEmitter::new(PtxArch::Sm120, "mr8qk3_1b_odd_pitch", ctx.direct_launch_abi());
        let env = LowerEnv::new(&ctx);
        let err = lower_block(&ptx, &blk, &env).expect_err(
            "mr8qk3 #1b: unproven runtime ABI stride Param(77) must be rejected",
        );
        assert!(
            err.contains("8-byte aligned"),
            "expected 8-byte alignment rejection, got: {err}"
        );
    }
}

#[test]
fn wave10b_mr8qk3_2_iq_f32_decode_oracle_and_msl_table_lookup() {
    // 1. Floating-point decode oracle across ALL 7 IQ formats:
    //    Verify both `factor_exponent = -3` (IQ2_XXS, IQ2_S, IQ1_M) and
    //    `signed_bias_exponent = Some(-3)` (`±1/8` on IQ1_S) against exact
    //    canonical f32 values from `repr.rs`.
    let f16_one: [u8; 2] = 0x3C00u16.to_le_bytes();
    let f32_one: [u8; 4] = 1.0f32.to_le_bytes();

    // Helper: run `load_quantized_elem_f32` via `CpuSimdEmitter` on a 1-row, 1-block
    // buffer and return the decoded f32 at `(row=0, col=col)`.
    let eval_cpu_decode = |fmt: &OperandFormat, buf: Vec<u8>, col: u32| -> f32 {
        let mut ctx = LoweringContext::default();
        let tid = TensorId(0);
        let out_tid = TensorId(1);
        ctx.abi.tensor_ordinals.insert(tid, 0);
        ctx.abi.tensor_ordinals.insert(out_tid, 1);
        ctx.abi.tensor_formats.insert(tid, fmt.clone());
        ctx.abi.tensor_extents.insert(
            tid,
            vec![SymExpr::Const(1), SymExpr::Const(i64::from(fmt.elems_per_block()))],
        );
        ctx.abi.tensor_extents.insert(out_tid, vec![SymExpr::Const(1)]);
        ctx.abi.tensor_strides.insert(out_tid, vec![SymExpr::Const(1)]);
        ctx.abi.tensor_elem_bytes.insert(out_tid, 4);
        ctx.abi.tensor_dtypes.insert(out_tid, DType::F32);

        let b = crate::cpu::CpuSimdEmitter::new(crate::cpu::CpuIsa::ArmNeonSdot, "iq_oracle");
        let env = LowerEnv::new(&ctx);
        let indices = vec![
            PureExpr::Const(ReferenceScalar::U32(0)),
            PureExpr::Const(ReferenceScalar::U32(col)),
        ];
        let val = load_quantized_elem_f32(&b, tid, &indices, fmt, &env)
            .unwrap_or_else(|e| panic!("decode failed for {}: {e}", fmt.name()));
        let out_base = b.load_buf_base(1);
        b.st_global_f32(out_base, b.const_u32(0), val);

        let mut mem = crate::cpu::CpuExecMemory::new();
        mem.set_bytes(0, buf);
        mem.set_bytes(1, vec![0u8; 4]);
        let params = crate::cpu::CpuExecParams::default();
        b.execute_active(&mut mem, &params, 1).expect("cpu exec");
        f32::from_le_bytes(mem.bytes(1).unwrap()[0..4].try_into().unwrap())
    };

    // Check every IQ packed format's `factor_exponent` and decoded f32 value for
    // `d = 1.0`, `raw_coeff = 0`, `grid_idx = 0`, `lane = 0`:
    // - `iq2xxs`: factor_exp = -3, grid[0][0] = 1 -> 1.0 * 1 * 2^-3 * 1 = 0.125 (NOT 1.0!)
    // - `iq2s`:   factor_exp = -3, grid[0][0] = 1 -> 1.0 * 1 * 2^-3 * 1 = 0.125 (NOT 1.0!)
    // - `iq1m`:   factor_exp = -3, grid[0][0] = -1, delta=0 -> code = 8*(-1)+1 = -7 -> 0.125 * -7 = -0.875 (NOT -7.0!)
    // - `iq1s`:   factor_exp = 0, signed_bias = ±1/8:
    //             grid[0][0] = -1, sign=0 -> 1.0 * (-1) + 0.125 = -0.875
    //             grid[0][0] = -1, sign=1 -> 1.0 * (-1) - 0.125 = -1.125
    // - `iq2xs`:  factor_exp = 0, f32 d = 1.0, grid[0][0] = 1 -> 1.0
    // - `iq3xxs`: factor_exp = 0, f32 d = 1.0, grid[0][0] = 1 -> 1.0
    // - `iq3s`:   factor_exp = 0, f16 d = 1.0, grid[0][0] = 1 -> 1.0
    for (name, expected_factor_exp, expected_signed_bias) in [
        ("iq2xxs", -3i8, None),
        ("iq2s", -3, None),
        ("iq1m", -3, None),
        ("iq1s", 0, Some(-3i8)),
        ("iq2xs", 0, None),
        ("iq3xxs", 0, None),
        ("iq3s", 0, None),
    ] {
        let fmt = OperandFormat::from_registry_name(name).expect(name);
        let planes = fmt.planes().expect("planes");
        let ScaleLayout::HierarchicalPacked {
            scale_factor_offset,
            factor_is_f32,
            factor_exponent,
            coeff_offset,
            signed_bias_exponent,
            ..
        } = planes.scale_layout
        else {
            panic!("{name}: expected HierarchicalPacked");
        };
        assert_eq!(
            factor_exponent, expected_factor_exp,
            "{name}: factor_exponent mismatch"
        );
        assert_eq!(
            signed_bias_exponent, expected_signed_bias,
            "{name}: signed_bias_exponent mismatch"
        );

        let mut buf = vec![0u8; fmt.bytes_per_block() as usize];
        let sf_off = scale_factor_offset as usize;
        if factor_is_f32 {
            buf[sf_off..sf_off + 4].copy_from_slice(&f32_one);
        } else {
            buf[sf_off..sf_off + 2].copy_from_slice(&f16_one);
        }

        let got = eval_cpu_decode(&fmt, buf.clone(), 0);
        let axes = seismic_lang::registry::coding_axes(representation(name).unwrap())
            .expect("coding_axes");
        let seismic_lang::registry::ValueCodes::Grid(grid) = axes.coding.codes() else {
            panic!("{name}: expected Grid codes");
        };
        let g0 = grid.code(0, 0) as f32;
        let scale_oracle = 2.0f32.powi(i32::from(expected_factor_exp));
        let bias_oracle = expected_signed_bias
            .map(|be| 2.0f32.powi(i32::from(expected_factor_exp) + i32::from(be)))
            .unwrap_or(0.0);
        let expected = g0 * scale_oracle + bias_oracle;
        assert!(
            (got - expected).abs() < 1e-6,
            "{name} (sign=0): decoded {got}, expected {expected} (g0={g0}, scale={scale_oracle}, bias={bias_oracle})"
        );
        if name == "iq2xxs" {
            assert!(
                (got - 1.0).abs() < 1e-6,
                "iq2xxs (d=1, raw_coeff=0, grid_idx=0) must decode to canonical 1.0, NOT 8.0, got {got}"
            );
        }

        // For `iq1s`, also verify sign bit = 1 flips the bias from `+1/8` to `-1/8`!
        if name == "iq1s" {
            let mut buf_neg = buf;
            // `iq1s` coeff plane has 4-bit `SignedLocalOdd { scale_bits: 3 }`: bit 3 = sign!
            buf_neg[coeff_offset as usize] = 0x08;
            let got_neg = eval_cpu_decode(&fmt, buf_neg, 0);
            let expected_neg = g0 * scale_oracle - bias_oracle;
            assert!(
                (got_neg - expected_neg).abs() < 1e-6,
                "iq1s (sign=1): decoded {got_neg}, expected {expected_neg} (g0={g0})"
            );
            assert!(
                ((got - got_neg) - 0.25).abs() < 1e-6,
                "iq1s sign=0 vs sign=1 must differ by exact 2 * 1/8 = 0.25, got {got} vs {got_neg}"
            );
        }
    }

    // 2. MSL table lookup syntax test (`msl.rs:2287`):
    //    Emit MSL for an IQ grid format (`iq2s`) and verify table lookups reference
    //    `u32_<N>` (never invalid bare `u<N>`).
    {
        let fmt = OperandFormat::from_registry_name("iq2s").expect("iq2s");
        let mut ctx = LoweringContext::default();
        let tid = TensorId(0);
        ctx.abi.tensor_ordinals.insert(tid, 0);
        ctx.abi.tensor_formats.insert(tid, fmt.clone());
        ctx.abi
            .tensor_extents
            .insert(tid, vec![SymExpr::Const(1), SymExpr::Const(256)]);

        let msl = crate::msl::MslEmitter::new(
            crate::msl::MslVersion::Metal3_2,
            "iq2s_msl_table_check",
            ctx.direct_launch_abi(),
        );
        let env = LowerEnv::new(&ctx);
        let indices = vec![
            PureExpr::Const(ReferenceScalar::U32(0)),
            PureExpr::Const(ReferenceScalar::U32(0)),
        ];
        let _val = load_quantized_elem_f32(&msl, tid, &indices, &fmt, &env)
            .expect("iq2s lowers to MSL");
        let src = msl.finish();
        assert!(
            src.contains("seismic_grid_1024x8_18[u32_"),
            "msl.rs:2287: expected valid `[u32_<N>]` table lookup in MSL:\n{src}"
        );
        // Verify no table lookup uses bare `[u<digits>]` without `32_`.
        for segment in src.split("[u").skip(1) {
            assert!(
                segment.starts_with("32_"),
                "msl.rs:2287: found invalid `[u{}` table lookup in MSL",
                &segment[..segment.len().min(12)]
            );
        }
    }
}

#[test]
fn wave11b_await_slot_soundness_and_concrete_block_bounds() {
    use seismic_lang::intrinsics::AtomicOp;
    use seismic_loop_ir::{MemoryOrdering, StorageAccess, SyncScope, TensorRole};

    // 1. Negative (Astra mg7sxe #2): `idx = 10` on symbolic `W` with `W >= 10` and `10 | W`.
    //    For `W = 10`, `W - idx = 0 < 4` (out of bounds), so MUST fail closed!
    {
        let mut ctx = LoweringContext::default();
        ctx.policy.supports_in_dispatch_host_poll = true;
        ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
        ctx.abi.tensor_elem_bytes.insert(TensorId(0), 4);
        ctx.abi.tensor_dtypes.insert(TensorId(0), DType::I32);
        let sym_w = SymExpr::Param(ValId(50));
        ctx.abi.tensor_extents.insert(TensorId(0), vec![sym_w.clone()]);
        ctx.abi
            .tensor_strides
            .insert(TensorId(0), vec![SymExpr::Const(1)]);
        ctx.abi.param_words.insert(ValId(50), 0);
        ctx.abi.awaited_tensors.insert(TensorId(0));
        ctx.index = ProgramIndex::builder()
            .tensor_access(TensorId(0), StorageAccess::Awaited)
            .tensor_role(TensorId(0), TensorRole::InOut)
            .build();

        let blk = Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(
                StmtId(1),
                Stmt::Atomic {
                    scope_id: ControlScopeId(0),
                    dst_val: ValId(0),
                    op: AtomicOp::AwaitSlot,
                    tensor: TensorId(0),
                    indices: vec![PureExpr::Const(ReferenceScalar::I32(10))],
                    args: vec![PureExpr::Const(ReferenceScalar::U64(7))],
                    ordering: MemoryOrdering::AcqRel,
                    scope: SyncScope::System,
                    dtype: DType::Bool,
                    slot_view: Some(seismic_loop_ir::SlotViewBound::Contiguous {
                        last_extent: sym_w.clone(),
                        last_index: PureExpr::Const(ReferenceScalar::I32(10)),
                        proven_divisors: vec![(sym_w, 10)],
                        phys_proven_min_extent: Some(10),
                        view_proven_min_extent: Some(10),
                        ring_slot: None,
                    }),
                },
            )],
            yields: vec![],
            local_scratches: vec![],
        };
        let ptx = PtxEmitter::new(PtxArch::Sm120, "mg7sxe_2_idx10_on_w10", ctx.direct_launch_abi());
        let env = LowerEnv::new(&ctx);
        assert!(
            lower_block(&ptx, &blk, &env).is_err(),
            "mg7sxe #2: idx = 10 on W = 10 must be rejected"
        );
    }

    // 2. Negative (Astra mg7sxe #2): unbounded `10 * x` in `i32` wraps (`10 * 858993460 == 8 mod 2^32`).
    //    Must be rejected on BOTH symbolic `10 * LANES` and concrete `650`!
    for (label, ext_expr) in [
        (
            "symbolic_10_lanes",
            SymExpr::Mul(Box::new(SymExpr::Const(10)), Box::new(SymExpr::Param(ValId(50)))),
        ),
        ("concrete_650", SymExpr::Const(650)),
    ] {
        let mut ctx = LoweringContext::default();
        ctx.policy.supports_in_dispatch_host_poll = true;
        ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
        ctx.abi.tensor_elem_bytes.insert(TensorId(0), 4);
        ctx.abi.tensor_dtypes.insert(TensorId(0), DType::I32);
        ctx.abi.tensor_extents.insert(TensorId(0), vec![ext_expr.clone()]);
        ctx.abi
            .tensor_strides
            .insert(TensorId(0), vec![SymExpr::Const(1)]);
        ctx.abi.param_words.insert(ValId(50), 0);
        ctx.abi.param_words.insert(ValId(51), 1);
        ctx.abi.awaited_tensors.insert(TensorId(0));

        let idx_mul = PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs: Box::new(PureExpr::Val(ValId(51))),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(10))),
            dtype: DType::I32,
        };
        ctx.index = ProgramIndex::builder()
            .tensor_access(TensorId(0), StorageAccess::Awaited)
            .tensor_role(TensorId(0), TensorRole::InOut)
            .val_def(
                ValId(17),
                Stmt::Let {
                    dst: ValId(17),
                    dtype: DType::I32,
                    expr: idx_mul,
                },
            )
            .build();

        let blk = Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(
                StmtId(1),
                Stmt::Atomic {
                    scope_id: ControlScopeId(0),
                    dst_val: ValId(0),
                    op: AtomicOp::AwaitSlot,
                    tensor: TensorId(0),
                    indices: vec![PureExpr::Val(ValId(17))],
                    args: vec![PureExpr::Const(ReferenceScalar::U64(7))],
                    ordering: MemoryOrdering::AcqRel,
                    scope: SyncScope::System,
                    dtype: DType::Bool,
                    slot_view: Some(seismic_loop_ir::SlotViewBound::Contiguous {
                        last_extent: ext_expr.clone(),
                        last_index: PureExpr::Val(ValId(17)),
                        proven_divisors: vec![(ext_expr, 10)],
                        phys_proven_min_extent: Some(20),
                        view_proven_min_extent: Some(20),
                        ring_slot: None,
                    }),
                },
            )],
            yields: vec![],
            local_scratches: vec![],
        };
        let ptx = PtxEmitter::new(
            PtxArch::Sm120,
            &format!("mg7sxe_2_wrap_{label}"),
            ctx.direct_launch_abi(),
        );
        let env = LowerEnv::new(&ctx);
        assert!(
            lower_block(&ptx, &blk, &env).is_err(),
            "mg7sxe #2 ({label}): unbounded i32 `10 * x` (wrap counterexample) must be rejected"
        );
    }

    // 3. Negative (Astra m4nppp #1): `[2, 10] i32` with runtime `stride_params` on axis 0
    //    (e.g. bound with odd runtime stride `[11, 1]`) without bind-time contiguity enforcement
    //    must be rejected rather than trusting nominal `tensor_strides = [10, 1]`.
    {
        let mut ctx = LoweringContext::default();
        ctx.policy.supports_in_dispatch_host_poll = true;
        ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
        ctx.abi.tensor_elem_bytes.insert(TensorId(0), 4);
        ctx.abi.tensor_dtypes.insert(TensorId(0), DType::I32);
        ctx.abi.tensor_extents.insert(
            TensorId(0),
            vec![SymExpr::Const(2), SymExpr::Const(10)],
        );
        ctx.abi.tensor_strides.insert(
            TensorId(0),
            vec![SymExpr::Const(10), SymExpr::Const(1)],
        );
        ctx.abi.stride_params.insert((TensorId(0), 0), 0);
        ctx.index = ProgramIndex::builder()
            .tensor_access(TensorId(0), StorageAccess::Awaited)
            .tensor_role(TensorId(0), TensorRole::InOut)
            .build();

        let blk = Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(
                StmtId(1),
                Stmt::Atomic {
                    scope_id: ControlScopeId(0),
                    dst_val: ValId(0),
                    op: AtomicOp::AwaitSlot,
                    tensor: TensorId(0),
                    indices: vec![
                        PureExpr::Const(ReferenceScalar::I32(1)),
                        PureExpr::Const(ReferenceScalar::I32(0)),
                    ],
                    args: vec![PureExpr::Const(ReferenceScalar::U64(7))],
                    ordering: MemoryOrdering::AcqRel,
                    scope: SyncScope::System,
                    dtype: DType::Bool,
                    slot_view: None,
                },
            )],
            yields: vec![],
            local_scratches: vec![],
        };
        let ptx = PtxEmitter::new(
            PtxArch::Sm120,
            "m4nppp_1_runtime_odd_stride",
            ctx.direct_launch_abi(),
        );
        let env = LowerEnv::new(&ctx);
        let err = lower_block(&ptx, &blk, &env)
            .expect_err("m4nppp #1: runtime stride_params [11, 1] on [2, 10] must be rejected");
        assert!(
            err.contains("8-byte aligned"),
            "expected 8-byte alignment rejection, got: {err}"
        );
    }

    // 4. Positive: bounded `i32(u32(x) % u32(LANES)) * 10` on BOTH concrete `650` (`LANES = 65`)
    //    and symbolic `10 * LANES` (`LANES >= 2`) MUST succeed!
    for (label, ext_expr, rhs_expr) in [
        (
            "concrete_650",
            SymExpr::Const(650),
            PureExpr::Const(ReferenceScalar::U32(65)),
        ),
        (
            "symbolic_10_lanes",
            SymExpr::Mul(Box::new(SymExpr::Const(10)), Box::new(SymExpr::Param(ValId(50)))),
            PureExpr::Val(ValId(50)),
        ),
    ] {
        let mut ctx = LoweringContext::default();
        ctx.policy.supports_in_dispatch_host_poll = true;
        ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
        ctx.abi.tensor_elem_bytes.insert(TensorId(0), 4);
        ctx.abi.tensor_dtypes.insert(TensorId(0), DType::I32);
        ctx.abi.tensor_extents.insert(TensorId(0), vec![ext_expr.clone()]);
        ctx.abi
            .tensor_strides
            .insert(TensorId(0), vec![SymExpr::Const(1)]);
        ctx.abi.param_words.insert(ValId(50), 0);
        ctx.abi.param_words.insert(ValId(51), 1);
        ctx.abi.awaited_tensors.insert(TensorId(0));

        let rem_stmt = Stmt::DivRem {
            dst: ValId(16),
            is_rem: true,
            lhs: PureExpr::Cast {
                arg: Box::new(PureExpr::Val(ValId(51))),
                from: DType::I32,
                to: DType::U32,
            },
            rhs: rhs_expr,
            dtype: DType::U32,
        };
        let mul_stmt = Stmt::Let {
            dst: ValId(17),
            dtype: DType::I32,
            expr: PureExpr::Binary {
                op: PureBinaryOp::Mul,
                lhs: Box::new(PureExpr::Cast {
                    arg: Box::new(PureExpr::Val(ValId(16))),
                    from: DType::U32,
                    to: DType::I32,
                }),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(10))),
                dtype: DType::I32,
            },
        };
        ctx.index = ProgramIndex::builder()
            .tensor_access(TensorId(0), StorageAccess::Awaited)
            .tensor_role(TensorId(0), TensorRole::InOut)
            .val_def(ValId(16), rem_stmt.clone())
            .val_def(ValId(17), mul_stmt.clone())
            .build();

        let blk = Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![
                (StmtId(1), rem_stmt),
                (StmtId(2), mul_stmt),
                (
                    StmtId(3),
                    Stmt::Atomic {
                        scope_id: ControlScopeId(0),
                        dst_val: ValId(0),
                        op: AtomicOp::AwaitSlot,
                        tensor: TensorId(0),
                        indices: vec![PureExpr::Val(ValId(17))],
                        args: vec![PureExpr::Const(ReferenceScalar::U64(7))],
                        ordering: MemoryOrdering::AcqRel,
                        scope: SyncScope::System,
                        dtype: DType::Bool,
                        slot_view: Some(seismic_loop_ir::SlotViewBound::Contiguous {
                            last_extent: ext_expr.clone(),
                            last_index: PureExpr::Val(ValId(17)),
                            proven_divisors: vec![(ext_expr, 10)],
                            phys_proven_min_extent: Some(20),
                            view_proven_min_extent: Some(20),
                            ring_slot: None,
                        }),
                    },
                ),
            ],
            yields: vec![],
            local_scratches: vec![],
        };
        let ptx = PtxEmitter::new(
            PtxArch::Sm120,
            &format!("wave11b_bounded_{label}"),
            ctx.direct_launch_abi(),
        );
        let env = LowerEnv::new(&ctx);
        lower_block(&ptx, &blk, &env)
            .unwrap_or_else(|e| panic!("wave11b ({label}): bounded block-multiple must succeed: {e}"));
    }
}

#[test]
fn wave11b_m4nppp_2_iq1s_repack_host_and_generated_decode_and_iq2xxs_scale_factor() {
    use seismic_lang::registry::{representation, representation_conversion, ValueCodes};

    // 1. Construct one canonical `gguf_iq1_s` block (50 bytes = 2B f16 d + 32B qs + 16B qh):
    //    - `d = 1.0f16` (0x3C00)
    //    - `qs[0] = 0x05`, `qh[0]` low 3 bits = `0b010` -> 11-bit grid index = 0x205 (517)
    //    - `qh[0..2]` carried coeff for group 0 (entries 0..4, bits 15,14,13,12 of qh[0] u16?
    //      In GGUF IQ1_S: `qh` is 16 bytes = 8 u16s (one u16 per 32-value sub-block):
    //      bits 0..11 = 4×3 high bits of entries 0..3; bits 12..14 = 3-bit scale; bit 15 = sign!
    //      Set coeff = 9 (`0b1001`: scale_bits = 1 -> 2*1+1 = 3, sign = 1 -> bias = -3/8)!
    //      So `qh[0]` (u16) = `(9 << 12) | 0b010 = 0x9002`!
    let mut gguf_iq1s = vec![0u8; 50];
    gguf_iq1s[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0f16
    gguf_iq1s[2] = 0x05; // qs[0]
    gguf_iq1s[34..36].copy_from_slice(&0x9002u16.to_le_bytes()); // qh[0]: hi=2, coeff=9 (scale=3, sign=1)

    // 2. Repack `gguf_iq1_s -> iq1s@mma16` AND `gguf_iq1_s -> iq1s` via generated codegen on CPU.
    let src_repr = representation("gguf_iq1_s").expect("gguf_iq1_s");
    let mma16_repr = representation("iq1s@mma16").expect("iq1s@mma16");
    let pkt_repr = representation("iq1s").expect("iq1s");

    let run_repack_cpu = |dst_name: &str, dst_repr: seismic_lang::ids::RepresentationId| -> Vec<u8> {
        let conv = representation_conversion(src_repr, dst_repr).expect("conversion");
        let dst_len =
            seismic_lang::interp::TensorData::encoded_byte_len(dst_repr, &[1, 256]).unwrap();
        let mut ctx = LoweringContext::default();
        let src_tid = TensorId(0);
        let dst_tid = TensorId(1);
        ctx.abi.tensor_ordinals.insert(src_tid, 0);
        ctx.abi.tensor_ordinals.insert(dst_tid, 1);
        ctx.abi.tensor_formats.insert(
            src_tid,
            OperandFormat::from_registry_name("gguf_iq1_s").unwrap(),
        );
        ctx.abi.tensor_formats.insert(
            dst_tid,
            OperandFormat::from_registry_name(dst_name).unwrap(),
        );
        ctx.abi
            .tensor_extents
            .insert(src_tid, vec![SymExpr::Const(1), SymExpr::Const(256)]);
        ctx.abi
            .tensor_extents
            .insert(dst_tid, vec![SymExpr::Const(1), SymExpr::Const(256)]);

        let cpu = crate::cpu::CpuSimdEmitter::new(crate::cpu::CpuIsa::ArmNeonSdot, "iq1s_repack");
        let env = LowerEnv::new(&ctx);
        super::repack::lower_repack_stmt(
            &cpu,
            seismic_loop_ir::RepackOp::Convert(conv.id),
            src_tid,
            dst_tid,
            &[],
            Some(&PureExpr::Const(ReferenceScalar::U64(0))),
            &[],
            Some(&PureExpr::Const(ReferenceScalar::I32(0))),
            &PureExpr::Const(ReferenceScalar::I32(0)),
            &env,
        )
        .expect("lower_repack_stmt iq1s");
        let mut mem = crate::cpu::CpuExecMemory::new();
        mem.set_bytes(0, gguf_iq1s.clone());
        mem.set_bytes(1, vec![0u8; dst_len]);
        cpu.execute(&mut mem, &crate::cpu::CpuExecParams::default())
            .expect("execute iq1s repack");
        mem.bytes(1).unwrap().to_vec()
    };

    let mma16_bytes = run_repack_cpu("iq1s@mma16", mma16_repr);
    let pkt_bytes = run_repack_cpu("iq1s", pkt_repr);

    let eval_cpu_elem = |fmt: &OperandFormat,
                         buf: &[u8],
                         col: u32,
                         comp: Option<seismic_loop_ir::QuantizedComponent>|
     -> f32 {
        let mut ctx = LoweringContext::default();
        let tid = TensorId(0);
        let out_tid = TensorId(1);
        ctx.abi.tensor_ordinals.insert(tid, 0);
        ctx.abi.tensor_ordinals.insert(out_tid, 1);
        ctx.abi.tensor_formats.insert(tid, fmt.clone());
        ctx.abi
            .tensor_extents
            .insert(tid, vec![SymExpr::Const(1), SymExpr::Const(256)]);
        ctx.abi.tensor_extents.insert(out_tid, vec![SymExpr::Const(1)]);
        ctx.abi.tensor_strides.insert(out_tid, vec![SymExpr::Const(1)]);
        ctx.abi.tensor_elem_bytes.insert(out_tid, 4);
        ctx.abi.tensor_dtypes.insert(out_tid, DType::F32);

        let b = crate::cpu::CpuSimdEmitter::new(crate::cpu::CpuIsa::ArmNeonSdot, "iq_e2e");
        let env = LowerEnv::new(&ctx);
        let indices = vec![
            PureExpr::Const(ReferenceScalar::U32(0)),
            PureExpr::Const(ReferenceScalar::U32(col)),
        ];
        let TypedVal::F32(val) =
            load_quantized_elem(&b, tid, &indices, fmt, DType::F32, comp, &env)
                .expect("load_quantized_elem")
        else {
            panic!("expected F32");
        };
        let out_base = b.load_buf_base(1);
        b.st_global_f32(out_base, b.const_u32(0), val);
        let mut mem = crate::cpu::CpuExecMemory::new();
        mem.set_bytes(0, buf.to_vec());
        mem.set_bytes(1, vec![0u8; 4]);
        b.execute_active(&mut mem, &crate::cpu::CpuExecParams::default(), 1)
            .expect("cpu exec");
        f32::from_le_bytes(mem.bytes(1).unwrap()[0..4].try_into().unwrap())
    };

    // 3. Compare exact oracle (`scale = 3.0, bias = -3/8 = -0.375`), host plane decode,
    //    generated packet decode, AND generated `@mma16` decode across all 8 lanes of entry 0!
    let fmt_mma16 = OperandFormat::from_registry_name("iq1s@mma16").expect("iq1s@mma16");
    let fmt_pkt = OperandFormat::from_registry_name("iq1s").expect("iq1s");
    let mut host_decoded = vec![0.0f32; 256];
    fmt_pkt
        .decode_block_from_planes(&pkt_bytes, &mut host_decoded)
        .expect("host decode_block_from_planes iq1s");

    let axes = seismic_lang::registry::coding_axes(pkt_repr).expect("coding_axes");
    let ValueCodes::Grid(grid) = axes.coding.codes() else {
        panic!("expected Grid codes for iq1s");
    };
    for lane in 0..8u32 {
        let g = grid.code(0x205, lane) as f32;
        let expected = 3.0 * g - 0.375;
        let got_mma16 = eval_cpu_elem(&fmt_mma16, &mma16_bytes, lane, None);
        let got_pkt = eval_cpu_elem(&fmt_pkt, &pkt_bytes, lane, None);
        let got_host = host_decoded[lane as usize];
        assert!(
            (got_mma16 - expected).abs() < 1e-6,
            "m4nppp #2: iq1s@mma16 lane {lane} decoded {got_mma16}, expected {expected} (g={g})"
        );
        assert!(
            (got_pkt - expected).abs() < 1e-6,
            "m4nppp #2: iq1s packet lane {lane} decoded {got_pkt}, expected {expected}"
        );
        assert!(
            (got_host - expected).abs() < 1e-6,
            "m4nppp #2: host decode_block_from_planes lane {lane} decoded {got_host}, expected {expected}"
        );
    }

    // 4. Verify `iq2xxs` `.scale_factor` returns raw stored `d = 1.0` (NOT `1/8 = 0.125`),
    //    and host `decode_block_from_planes` matches generated decode on `iq2xxs`!
    let fmt_iq2xxs = OperandFormat::from_registry_name("iq2xxs").expect("iq2xxs");
    let planes_2xxs = fmt_iq2xxs.planes().expect("iq2xxs planes");
    let ScaleLayout::HierarchicalPacked {
        scale_factor_offset,
        ..
    } = planes_2xxs.scale_layout
    else {
        panic!("expected HierarchicalPacked for iq2xxs");
    };
    let mut iq2xxs_buf = vec![0u8; fmt_iq2xxs.bytes_per_block() as usize];
    iq2xxs_buf[scale_factor_offset as usize..scale_factor_offset as usize + 2]
        .copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0f16

    let sf = eval_cpu_elem(
        &fmt_iq2xxs,
        &iq2xxs_buf,
        0,
        Some(seismic_loop_ir::QuantizedComponent::ScaleFactor),
    );
    assert!(
        (sf - 1.0).abs() < 1e-6,
        "m4nppp #2: iq2xxs .scale_factor must return raw stored factor 1.0, got {sf}"
    );
    let mut host_2xxs = vec![0.0f32; 256];
    fmt_iq2xxs
        .decode_block_from_planes(&iq2xxs_buf, &mut host_2xxs)
        .expect("host decode_block_from_planes iq2xxs");
    let gen_2xxs = eval_cpu_elem(&fmt_iq2xxs, &iq2xxs_buf, 0, None);
    assert!(
        (host_2xxs[0] - gen_2xxs).abs() < 1e-6,
        "m4nppp #2: iq2xxs host decode ({}) must match generated decode ({})",
        host_2xxs[0],
        gen_2xxs
    );
}

#[test]
fn prequantize_act_i8_gpu_simt_fallback_lowers_cuda_metal_vulkan() {
    use crate::msl::{MslEmitter, MslVersion};
    use crate::spirv::{SpirvEmitter, SpirvTarget};
    use seismic_loop_ir::{
        PrecisionContract, Block, ControlScopeId, LoopProgram, RegionValue, StorageId, SymExpr,
        TensorId, WorkDomainId,
    };
    use seismic_schedule::{
        CpuActPreQuantSpec, DispatchGrid, ExecutionMapping, PlanBuilder, PlanOptimality,
        ResourceBudget, ScheduledGraph, ScheduledNode, ScheduledNodeKind, StepNode, };

    let src_tid = TensorId(0);
    let dst_tid = TensorId(1);
    let prog = LoopProgram {
        source_hash: 0x1234,
        precision: PrecisionContract::default_fidelity_margin(),
        params: Vec::new(),
        tensors: Vec::new(),
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: Vec::new(),
            stmts: Vec::new(),
            yields: Vec::new(),
            local_scratches: Vec::new(),
        },
        result: RegionValue::Tuple(Vec::new()),
        use_edges: Vec::new(),
        work_domains: Vec::new(),
    };
    let spec = CpuActPreQuantSpec {
        src_tensor: src_tid,
        src_storage: StorageId(0),
        group_elems: 32,
        logical_m: SymExpr::Const(64),
        logical_k: SymExpr::Const(256),
        src_row_stride_elems: SymExpr::Const(256),
        dst_scratch_tensor: dst_tid,
        packet_bytes: CpuActPreQuantSpec::packet_bytes_for_group(32),
    };
    let graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: Vec::new(),
            kind: ScheduledNodeKind::PreQuantizeActI8 { spec },
            mapping: ExecutionMapping::CpuSimd {
                worker_axis: 0,
                simd_axis: 1,
                simd_lanes: 1,
            },
            outputs: Vec::new(),
        }],
    };
    let grid = DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(64), SymExpr::Const(1)]);
    let block = [8, 1, 1];
    let target = super::test_device::TestDeviceBuilder::cuda_sm120().with_max_threads(1024).with_max_ctas_per_sm(16).with_smem(48 * 1024, 96 * 1024).with_subgroup_range(32, 32).with_host_poll(false).build();
    let mut pb = PlanBuilder::new(&prog, target);
    pb.push_kernel(
        graph,
        grid,
        block,
        ResourceBudget {
            regs_per_thread: 32,
            smem_bytes: 0,
            min_ctas_per_sm: 1,
            required_subgroup_size: None,
        },
    )
    .expect("push PreQuantizeActI8 kernel");
    let art = pb
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish plan");
    let kernel = art
        .step_graph()
        .nodes()
        .iter()
        .find_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .expect("scheduled kernel");

    let mut ctx = LoweringContext::default();
    ctx.abi.tensor_ordinals.insert(src_tid, 0);
    ctx.abi.tensor_ordinals.insert(dst_tid, 1);
    ctx.abi.tensor_dtypes.insert(src_tid, DType::F16);
    ctx.abi.tensor_dtypes.insert(dst_tid, DType::U32);

    // CUDA PTX
    let ptx = PtxEmitter::new(PtxArch::Sm120, "prequant_gpu_test", ctx.direct_launch_abi());
    lower_scheduled_kernel(&ptx, kernel, &ctx).expect("lower PreQuantizeActI8 on CUDA PTX");
    let ptx_src = ptx.finish();
    assert!(ptx_src.contains(".entry prequant_gpu_test"), "CUDA PTX missing entry");

    // Metal MSL
    let msl = MslEmitter::new(MslVersion::Metal3_2, "prequant_gpu_test", ctx.direct_launch_abi());
    lower_scheduled_kernel(&msl, kernel, &ctx).expect("lower PreQuantizeActI8 on Metal MSL");
    let msl_src = msl.finish();
    assert!(msl_src.contains("kernel void prequant_gpu_test"), "Metal MSL missing entry");

    // Vulkan SPIR-V
    let spv = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3(),
        "prequant_gpu_test",
        ctx.direct_launch_abi(),
    );
    lower_scheduled_kernel(&spv, kernel, &ctx).expect("lower PreQuantizeActI8 on Vulkan SPIR-V");
    let spv_mod = spv.finish();
    assert!(!spv_mod.words.is_empty(), "Vulkan SPIR-V empty");
}

fn checked_sites() -> seismic_loop_ir::CheckLayout {
    seismic_loop_ir::CheckLayout::new([7,17].into_iter().map(|code| (code, vec![(0,Some(4))])))
}

fn emit_checked_lanes<B: SimtBuilder>(b: &B) {
    let mut ctx = LoweringContext::default();
    ctx.abi.check_status_ordinal = Some(1);
    ctx.index.checks = checked_sites();
    let env = LowerEnv::new(&ctx);
    let lane = b.tid_x();
    env.insert_axis(seismic_loop_ir::AxisId(0), b.sub_u32(b.const_u32(3), lane));
    let out = b.load_buf_base(0);
    let off = b.mul_u32(lane, b.const_u32(4));
    let zero = b.const_u32(0);
    let one = b.const_u32(1);
    b.st_global_u32(out, off, b.const_u32(11));
    b.for_loop_u32(zero, b.const_u32(2), one, None, |b, i| {
        let reached = b.cmp_u32(SimtCmp::Eq, i, zero);
        b.if_else(
            reached,
            |b| {
                let ok = b.cmp_u32(SimtCmp::Ne, lane, zero);
                env.insert_val(ValId(0), TypedVal::Pred(ok));
                lower_stmt(b, &Stmt::Check { cond: PureExpr::Val(ValId(0)), code: 17 }, &env)
            },
            |_| Ok(()),
        )?;
        // A failed lane must stay retired on rejoining the branch and
        // across the backedge. A speculative read here would be invalid.
        let failed = b.cmp_u32(SimtCmp::Eq, lane, zero);
        let at = b.selp_u32(b.const_u32(4096), off, failed);
        let value = b.ld_global_u32(out, at, false);
        b.st_global_u32(out, off, b.add_u32(value, one));
        Ok(())
    }).unwrap();
    let ok = b.cmp_u32(SimtCmp::Ne, lane, b.const_u32(2));
    env.insert_val(ValId(1), TypedVal::Pred(ok));
    lower_stmt(b, &Stmt::Check { cond: PureExpr::Val(ValId(1)), code: 7 }, &env).unwrap();
    b.st_global_u32(out, off, b.const_u32(19));
}

#[test]
fn checked_lane_exit_preserves_prefix_and_independent_peers() {
    use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "checked_lanes");
    emit_checked_lanes(&cpu);
    let mut mem = CpuExecMemory::new();
    mem.set_u32s(0, &[0; 4]);
    let failure = |mem: &CpuExecMemory| checked_sites().first(
        &[mem.read_u32(1, 0).unwrap(), mem.read_u32(1, 1).unwrap()], &[]);
    mem.set_u32s(1, &[0,0]);
    cpu.execute_active(&mut mem, &CpuExecParams::default(), 1).unwrap();
    assert_eq!(mem.read_u32(0, 0).unwrap(), 11);
    assert_eq!(failure(&mem), Some((17,vec![3])));
    mem.set_u32s(1, &[0,0]);
    cpu.execute(&mut mem, &CpuExecParams::default()).unwrap();
    assert_eq!(failure(&mem), Some((7,vec![1])));
    for (i, expected) in [11, 19, 13, 19].into_iter().enumerate() {
        assert_eq!(mem.read_u32(0, i).unwrap(), expected);
    }
    let c = cpu.finish_c_source();
    assert!(c.contains("active &= live;"));
    assert!(c.contains("live &= ~active | pred_"));
}

#[test]
fn checked_lane_exit_reports_wide_logical_coordinates() {
    use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "wide_checks");
    let mut ctx = LoweringContext::default();
    ctx.abi.check_status_ordinal = Some(0);
    ctx.index.checks = seismic_loop_ir::CheckLayout::new(
        [(17, vec![(0, None), (1, None)])].into_iter());
    let env = LowerEnv::new(&ctx);
    let lane = cpu.tid_x();
    env.insert_axis(seismic_loop_ir::AxisId(0), cpu.sub_u32(cpu.const_u32(3), lane));
    env.insert_axis(seismic_loop_ir::AxisId(1), cpu.add_u32(cpu.const_u32(u32::MAX - 4), lane));
    env.insert_val(ValId(0), TypedVal::Pred(cpu.cmp_u32(SimtCmp::Ne, lane, lane)));
    lower_stmt(&cpu, &Stmt::Check { cond: PureExpr::Val(ValId(0)), code: 17 }, &env).unwrap();
    let mut mem = CpuExecMemory::new();
    mem.set_u32s(0, &[0; 13]);
    cpu.execute(&mut mem, &CpuExecParams::default()).unwrap();
    let words: Vec<_> = (0..13).map(|i| mem.read_u32(0,i).unwrap()).collect();
    assert_eq!(words[0], 4);
    assert_eq!(ctx.index.checks().first(&words[..1], &words[1..]), Some((17,vec![0,u32::MAX - 1])));
}

#[test]
fn checked_lane_exit_emits_status_and_forbids_collectives() {
    use crate::msl::{MslEmitter, MslVersion};
    use crate::spirv::{SpirvEmitter, SpirvTarget};
    let abi = crate::DirectLaunchAbi::new(2, 0);
    let ptx = PtxEmitter::new(PtxArch::Sm86, "checked_lanes", abi);
    emit_checked_lanes(&ptx);
    let src = ptx.finish();
    assert!(src.contains(".max.u32"));
    assert!(src.lines().any(|line| line.contains("@!") && line.contains("ret;")));

    let msl = MslEmitter::new(MslVersion::Metal3_1, "checked_lanes", abi);
    emit_checked_lanes(&msl);
    let src = msl.finish();
    assert!(src.contains("atomic_fetch_max_explicit"));
    assert!(src.contains(") return;"));

    let spv = SpirvEmitter::new(SpirvTarget::vulkan_1_3(), "checked_lanes", abi);
    spv.set_kernel_meta(KernelMeta {
        block_threads: 32,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: None,
        max_smem_bytes: 0,
        pdl_policy: PdlPolicy::disabled(),
    });
    emit_checked_lanes(&spv);
    let words = spv.finish().words;
    let mut idx = 5;
    let mut returns = 0;
    while idx < words.len() {
        let word = words[idx];
        assert!(word >> 16 > 0);
        returns += usize::from(word & 0xffff == 253); // OpReturn
        idx += (word >> 16) as usize;
    }
    assert_eq!(returns, 3);

    for before in [true, false] {
        let b = PtxEmitter::new(PtxArch::Sm86, "checked_barrier", abi);
        if before { b.barrier(); }
        emit_checked_lanes(&b);
        if !before { b.barrier(); }
        assert!(b.try_finish_module().unwrap_err().contains("checked lane exit"));
    }
}
