//! Physical fixture constructors for low-level code generation and protocol tests.
//! Fixtures accept hand-authored hardware work and cannot lower a source program.

use seismic_loop_ir::SymExpr;
use seismic_operand::{
    DevicePhysics, DeviceSpec, DialectVersionFloor, ExecutableOperandRecipe, MatrixAtomSpec,
    MatrixElem, PhysicalService, ResidentCodeOrder, ResidentScaleOrder,
};

use crate::planning::providers::contract_map::{
    SMEM_ALIGN_TMA_MBAR_EMPTY, SMEM_ALIGN_TMA_MBAR_FULL, SMEM_ALIGN_TMA_TILE,
    SMEM_SLOT_PIPELINE_A_CODE, SMEM_SLOT_PIPELINE_A_SCALE, SMEM_SLOT_PIPELINE_B_CODE,
    SMEM_SLOT_PIPELINE_B_SCALE, SMEM_SLOT_PIPELINE_EPILOGUE_STAGE, SMEM_SLOT_PIPELINE_MBAR_EMPTY,
    SMEM_SLOT_PIPELINE_MBAR_FULL, SMEM_SLOT_PIPELINE_S32_STAGE, SMEM_SLOT_PIPELINE_SG_STAGE,
};
use crate::scratch::{
    LaunchLocalSmemLayout, LocalTempAllocation, LocalTempRequest, ParticipantKind,
    ValueReplicationScope, solve_launch_local_layout,
};
use crate::{
    AccessKind, AccessMode, AccessOwner, BarrierIntervalPlan, BarrierKind, ByteInterval,
    CtaSwizzlePolicy, EpilogueFusionPolicy, InlineDequantStage, IntervalOp, KernelSyncProtocol,
    MbarrierOp, MbarrierPipelineSpec, MemoryAccess, MemorySpace, PdlKernelContract,
    PipelineOverlapQuery, PipelineRole, PipelineStageMode, ResourceBudget, ScheduledGraph,
    ScheduledNodeKind, TileAsyncLoadKind, TilePipelineSpec, Uniformity, ValueResidency,
    WarpGroupAction, WarpGroupRegSpec, WarpRole, WarpRoleSplit, WarpSpecializationSpec,
    bank_conflict_padded_stride, derive_pipeline_overlap_plan,
};

use crate::operand_stage::*;
use crate::physics::device_avail_smem_per_cta as device_avail_smem_bytes_per_cta;
use crate::planner::{S32FoldStrategy, s32_fold_strategy};

/// Synthetic static on-chip topology for contraction fixture tests.
/// Empirical service rates belong strictly on [`DevicePhysics`] via [`contraction_physics`].
pub fn contraction_hierarchy(
    sms: u32, shared_pool: bool, _vector: f64, _matrix: f64, _dram: f64, _l2: f64,
) -> seismic_operand::OnChipHierarchySpec {
    use seismic_operand::{
        MemoryBackingKind, MemoryLevelRole::*, MemoryLevelSpec, OnChipHierarchySpec, SharedPoolSpec,
    };
    let level = |role, name: &str, backing, capacity_bytes, shared_pool_id| MemoryLevelSpec {
        role,
        level_name: name.into(),
        backing,
        capacity_bytes,
        shared_pool_id,
    };
    let mut hierarchy = OnChipHierarchySpec {
        execution_domain_ids: (0..sms).collect(),
        memory_levels: vec![
            level(Workgroup, "smem", MemoryBackingKind::Dedicated, Some(100 * 1024), None),
            level(L2, "l2", MemoryBackingKind::CacheBacked, Some(6 * 1024 * 1024), None),
            level(Dram, "dram", MemoryBackingKind::Dedicated, None, None),
        ],
        ..OnChipHierarchySpec::default()
    };
    if shared_pool {
        hierarchy.memory_levels[0] = level(
            Workgroup, "smem", MemoryBackingKind::SharedCapacity, Some(32 * 1024), Some(0),
        );
        hierarchy.memory_levels[1].capacity_bytes = Some(16 * 1024 * 1024);
        hierarchy.shared_pools.push(SharedPoolSpec {
            id: 0, total_bytes: 32_768 * 4, register_union_tax: 1.0,
        });
    }
    hierarchy
}

/// Calibrated test-fixture [`DevicePhysics`] matching [`contraction_hierarchy`]'s rates.
pub fn contraction_physics(
    spec: &DeviceSpec,
    vector: f64,
    matrix: f64,
    dram: f64,
    l2: f64,
) -> DevicePhysics {
    let smem_bw = if spec.hierarchy().shared_pools.is_empty() { 8400.0 } else { 3600.0 };
    DevicePhysics::test_fixture(spec, |service| {
        Ok(match service {
            PhysicalService::DramRead => dram,
            PhysicalService::L2Read => l2,
            PhysicalService::LoadStore => smem_bw,
            PhysicalService::WorkgroupMemory => smem_bw,
            PhysicalService::WorkgroupBarrier => 18.0,
            PhysicalService::SubgroupBarrier => 10.0,
            PhysicalService::Launch => 2500.0,
            PhysicalService::VectorF32 => 1000.0 * vector,
            PhysicalService::Matrix(_) => 1000.0 * matrix,
            PhysicalService::GpuGroup
            | PhysicalService::GpuFmaStep
            | PhysicalService::GpuFmaWave => 1e6,
            _ => 1000.0 * vector.max(1.0),
        })
    })
    .expect("valid contraction fixture DevicePhysics")
}

/// Synthetic single-service endpoint for testing the resolved replay price.
pub fn without_l2(mut hierarchy: seismic_operand::OnChipHierarchySpec) -> seismic_operand::OnChipHierarchySpec {
    use seismic_operand::MemoryLevelRole;
    hierarchy.memory_levels.retain(|level| level.role != MemoryLevelRole::L2);
    hierarchy.memory_levels.iter_mut().find(|level| level.role == MemoryLevelRole::Dram)
        .expect("contraction fixture has a DRAM endpoint").role = MemoryLevelRole::UnifiedL2Dram;
    hierarchy
}

pub(super) fn device_max_regs_per_sm(device: &DeviceSpec) -> u32 {
    crate::physics::device_max_regs_per_sm_for_spec(device)
        .explicit()
        .expect("explicit register geometry")
}

pub(super) fn device_l2_bytes(device: &DeviceSpec) -> u64 {
    crate::physics::device_l2_bytes_for_spec(device)
}

fn align_up_u32(val: u32, align: u32) -> u32 {
    if align <= 1 {
        return val;
    }
    let rem = val % align;
    if rem == 0 {
        val
    } else {
        val.saturating_add(align - rem)
    }
}

fn matrix_elem_bytes_u32(elem: MatrixElem) -> u32 {
    MatrixAtomSpec::elem_min_bytes(elem)
}

fn smem_slot<'a>(layout: &'a LaunchLocalSmemLayout, id: &str) -> Option<&'a LocalTempAllocation> {
    layout.allocations.iter().find(|a| a.id == id)
}

fn make_smem_temp_req(
    id: &str,
    byte_len: u32,
    align_bytes: u32,
    live_interval: (u32, u32),
) -> LocalTempRequest {
    LocalTempRequest {
        id: id.to_string(),
        owner_origin: "tile_pipeline".to_string(),
        scope: ValueReplicationScope::Cta,
        elem_bytes: 1,
        extents: vec![SymExpr::Const(i64::from(byte_len))],
        align_bytes: align_bytes.max(1),
        live_interval,
        participant: ParticipantKind::CrossLaneCollective,
        phase_deps: Vec::new(),
    }
}

/// Solve a CTA-local pipeline SMEM layout strictly through [`solve_launch_local_layout`].
fn solve_pipeline_smem_layout(
    slots: &[(&str, u32, u32)],
    smem_cap_bytes: u32,
    min_total_bytes: u32,
) -> Result<LaunchLocalSmemLayout, String> {
    let active_count = slots.iter().filter(|&&(_, len, _)| len > 0).count() as u32;
    let mut requests = Vec::with_capacity(active_count as usize + usize::from(min_total_bytes > 0));
    let mut phase = 0u32;
    for &(id, byte_len, align_bytes) in slots {
        if byte_len > 0 {
            // Monotonic `start = phase` with shared `end = active_count` keeps all
            // slots mutually concurrent while preserving declaration-order placement.
            requests.push(make_smem_temp_req(
                id,
                byte_len,
                align_bytes,
                (phase, active_count),
            ));
            phase += 1;
        }
    }
    if min_total_bytes > 0 {
        let disjoint_phase = active_count + 1;
        requests.push(make_smem_temp_req(
            "s32_epilogue_min",
            min_total_bytes,
            16,
            (disjoint_phase, disjoint_phase),
        ));
    }
    let solved = solve_launch_local_layout(&requests, smem_cap_bytes, &|_| None)?;
    Ok(solved.layout)
}

/// Exact register residency (`c_reg`) for a [`TilePipelineSpec`] on `target`.
/// Returns `None` if per-thread or per-SM register limits are violated.
fn tile_pipeline_register_ctas_per_sm(
    spec: &TilePipelineSpec,
    subgroup_size: u32,
    target: &DeviceSpec,
) -> Option<u32> {
    let sg = subgroup_size.max(1);
    let a_elem_bytes = matrix_elem_bytes_u32(spec.mma.a);
    let b_elem_bytes = matrix_elem_bytes_u32(spec.mma.b);
    let max_regs_per_thread = target.limits().residency.reported().unwrap().max_regs_per_thread;
    let max_regs_per_sm = device_max_regs_per_sm(target);
    if spec.cpu_reg_tile.is_some() {
        // CPU tiled SIMD holds one `(mma.m, mma.n)` microkernel register tile
        // live at a time while looping over `(tile_m, tile_n)` in cache.
        let ok = crate::planner::mma_tile_fits_regs(
            spec.mma.m,
            spec.mma.n,
            1,
            1,
            &spec.mma,
            sg,
            a_elem_bytes,
            b_elem_bytes,
            1,
            0,
            1,
            target,
        );
        return ok.then_some(1);
    }
    match spec.warp_split {
        WarpRoleSplit::Uniform { warps_m, warps_n } => {
            let regs_per_frag = spec
                .mma
                .m
                .max(1)
                .saturating_mul(spec.mma.n.max(1))
                .div_ceil(sg);
            let (acc_copies, extra_operand_regs) = match spec.b_dequant {
                InlineDequantStage::QuantizedInt8GroupFold {
                    group_elems,
                    has_min_bias,
                    s32_fold_in_registers,
                    ..
                } => {
                    let n_passes = spec
                        .tile_n
                        .div_ceil(warps_n.max(1).saturating_mul(spec.mma.n.max(1)));
                    let a_frag_regs = spec
                        .mma
                        .m
                        .max(1)
                        .saturating_mul(spec.mma.k.max(1))
                        .saturating_mul(a_elem_bytes)
                        .div_ceil(sg.saturating_mul(4));
                    let b_frag_regs = spec
                        .mma
                        .n
                        .max(1)
                        .saturating_mul(spec.mma.k.max(1))
                        .saturating_mul(b_elem_bytes)
                        .div_ceil(sg.saturating_mul(4));
                    let ab_frag_regs =
                        a_frag_regs.saturating_add(b_frag_regs.saturating_mul(n_passes));
                    let _ = group_elems;
                    let staging_live: u32 = if has_min_bias { 20 } else { 16 };
                    let extra = regs_per_frag.max(staging_live.saturating_sub(ab_frag_regs));
                    (u32::from(s32_fold_in_registers), extra)
                }
                _ => (1, 0),
            };
            let regs = crate::planner::mma_tile_regs_per_thread(
                spec.tile_m,
                spec.tile_n,
                warps_m,
                warps_n,
                &spec.mma,
                sg,
                a_elem_bytes,
                b_elem_bytes,
                acc_copies,
                extra_operand_regs,
                target,
            );
            if regs > max_regs_per_thread {
                return None;
            }
            let cta_threads = warps_m
                .max(1)
                .saturating_mul(warps_n.max(1))
                .saturating_mul(sg);
            let c_reg = max_regs_per_sm / regs.saturating_mul(cta_threads).max(1);
            (c_reg >= 1).then_some(c_reg)
        }
        WarpRoleSplit::ProducerConsumer {
            producer_warps,
            warps_m,
            warps_n,
            producer_regs,
            consumer_regs,
            ..
        } => {
            let producer_total_regs = producer_warps
                .saturating_mul(sg)
                .saturating_mul(producer_regs);
            let max_consumer_regs = max_regs_per_thread.min(consumer_regs);
            let regs = crate::planner::mma_tile_regs_per_thread(
                spec.tile_m,
                spec.tile_n,
                warps_m,
                warps_n,
                &spec.mma,
                sg,
                a_elem_bytes,
                b_elem_bytes,
                1,
                0,
                target,
            );
            if regs > max_consumer_regs {
                return None;
            }
            let consumer_threads = warps_m
                .max(1)
                .saturating_mul(warps_n.max(1))
                .saturating_mul(sg);
            let total_cta_regs =
                producer_total_regs.saturating_add(regs.saturating_mul(consumer_threads));
            let c_reg = max_regs_per_sm / total_cta_regs.max(1);
            (c_reg >= 1).then_some(c_reg)
        }
    }
}

fn validate_tile_pipeline_register_fit(
    spec: TilePipelineSpec,
    subgroup_size: u32,
    target: &DeviceSpec,
) -> Option<TilePipelineSpec> {
    tile_pipeline_register_ctas_per_sm(&spec, subgroup_size, target).map(|_| spec)
}

/// Construct the pipeline for the hand-specified MMA tile in an ISA test using
/// a default test-fixture [`DevicePhysics`] derived from `target`.
/// The graph contains no runtime alignment, pitch or divisibility proofs.
pub fn derive_tile_pipeline_spec(
    graph: &ScheduledGraph,
    block: [u32; 3],
    target: &DeviceSpec,
    batch_m: u32,
) -> Option<TilePipelineSpec> {
    let physics = contraction_physics(target, 35.6, 142.0, 936.0, 2800.0);
    derive_tile_pipeline_spec_with_physics(graph, block, &physics, batch_m)
}

/// Construct the pipeline for a hand-specified MMA tile against explicit [`DevicePhysics`].
pub fn derive_tile_pipeline_spec_with_physics(
    graph: &ScheduledGraph,
    block: [u32; 3],
    physics: &DevicePhysics,
    _batch_m: u32,
) -> Option<TilePipelineSpec> {
    let target = physics.spec().as_ref();
    let contract_node = graph.nodes.iter().find(|n| {
        matches!(
            &n.kind,
            ScheduledNodeKind::Contract { recipes, .. }
                if recipes.iter().any(|(_, r)| r.mma().is_some())
        )
    })?;
    let ScheduledNodeKind::Contract {
        recipes,
        tile_m,
        tile_n,
        tile_k,
        stages,
        use_cp_async,
        streaming_loads,
        smem_swizzle: _,
        ..
    } = &contract_node.kind
    else {
        return None;
    };

    let mma = recipes.iter().find_map(|(_, r)| r.mma())?.clone();
    // GPU `lower_contract_tiled_pipeline` only lowers Subgroup / Warpgroup / Cta
    // matrix atoms; CPU thread-local AMX/SME (`MatrixAtomScope::Thread`) uses the
    // CPU contraction path instead of GPU SIMT tiled MMA pipelines.
    if !crate::matrix_atom_supported_by_tiled_mma(&mma, target.dialect_floor()) {
        return None;
    }
    let mma_m = mma.m.max(1);
    let mma_n = mma.n.max(1);
    let mma_k = mma.k.max(1);
    // Single authority: never silently clamp `tile_{m,n,k}` above the Contract node's
    // chosen tiles (which DispatchGrid and CoordinateMap already committed to).
    if *tile_m < mma_m || *tile_n < mma_n || *tile_k < mma_k || !tile_k.is_multiple_of(mma_k) {
        return None;
    }
    let eff_tile_m = *tile_m;
    let eff_tile_n = *tile_n;
    let eff_tile_k = *tile_k;
    let k_substeps = (eff_tile_k / mma_k).max(1);
    let block_threads = block[0]
        .saturating_mul(block[1])
        .saturating_mul(block[2])
        .max(1);
    let subgroup_size = target.capabilities().subgroup.fixed_width_or_scalar();
    let total_warps = (block_threads / subgroup_size).max(1);

    let a_recipe = recipes.first().map(|(_, r)| r);
    let b_recipe = recipes.get(1).or_else(|| recipes.first()).map(|(_, r)| r);

    let a_dequant = match a_recipe {
        Some(r) => derive_operand_dequant_stage(
            r,
            seismic_operand::recipe::MatrixOperandRole::LhsA,
            &mma,
            eff_tile_k,
            target,
        )?,
        None => InlineDequantStage::None,
    };
    let b_dequant = match b_recipe {
        Some(r) => derive_operand_dequant_stage(
            r,
            seismic_operand::recipe::MatrixOperandRole::RhsB,
            &mma,
            eff_tile_k,
            target,
        )?,
        None => InlineDequantStage::None,
    };

    let m_slices = eff_tile_m.div_ceil(mma.m.max(1));
    let n_slices = eff_tile_n.div_ceil(mma.n.max(1));
    let b_inreg_mma16 = matches!(b_dequant, InlineDequantStage::SwarToReg { .. });
    let choose_warp_grid = |warps: u32| -> (u32, u32) {
        let mut best_wm = 1u32;
        let mut best_wn = warps.max(1);
        let mut best_score = (u32::MAX, u32::MAX, u32::MAX);
        for wm in 1..=warps {
            if warps % wm != 0 {
                continue;
            }
            let wn = warps / wm;
            if b_inreg_mma16 && n_slices >= 2 && n_slices % 2 == 0 {
                let n_pairs_total = n_slices / 2;
                if wn > n_pairs_total || n_pairs_total % wn != 0 {
                    continue;
                }
            }
            let mp = m_slices.div_ceil(wm);
            let np = n_slices.div_ceil(wn);
            let wasted = wm.saturating_sub(m_slices) + wn.saturating_sub(n_slices);
            let score = (wasted, mp.saturating_mul(np), mp.saturating_add(np));
            if score < best_score {
                best_score = score;
                best_wm = wm;
                best_wn = wn;
            }
        }
        (best_wm, best_wn)
    };

    let max_smem_per_cta = device_avail_smem_bytes_per_cta(target);
    let max_regs_per_thread = target.limits().residency.reported().unwrap().max_regs_per_thread;
    let max_regs_per_sm = device_max_regs_per_sm(target);

    let has_shared_output = contract_node
        .outputs
        .iter()
        .any(|o| matches!(o.residency, ValueResidency::Shared { .. }));
    let fused_epilogue_bytes = if has_shared_output {
        align_up_u32(eff_tile_m.saturating_mul(eff_tile_n).saturating_mul(4), 16)
    } else {
        0
    };
    let epilogue = if has_shared_output {
        EpilogueFusionPolicy::SharedStageFusedConsumer
    } else if mma.is_block_scaled() {
        EpilogueFusionPolicy::RowScaledStoreMasked
    } else {
        EpilogueFusionPolicy::DirectStoreMasked
    };

    // 2. SM120+ TMA 1-CTA warp-specialized block-scaled NVFP4 pipeline.
    if let DialectVersionFloor::CudaPtx { sm_arch, .. } = target.dialect_floor() {
        let a_resident =
            a_recipe.and_then(|r| r.format().resident_row_geometry(u64::from(eff_tile_k)).ok());
        let b_resident =
            b_recipe.and_then(|r| r.format().resident_row_geometry(u64::from(eff_tile_k)).ok());
        let both_resident_mma16 = matches!(
            (a_resident, b_resident),
            (
                Some(g_a),
                Some(g_b)
            ) if matches!(g_a.code_order, ResidentCodeOrder::Mma16Fp4BFragment)
                && matches!(g_b.code_order, ResidentCodeOrder::Mma16Fp4BFragment)
                && matches!(g_a.scale_order, ResidentScaleOrder::Mma16TileFactors { .. })
                && matches!(g_b.scale_order, ResidentScaleOrder::Mma16TileFactors { .. })
        );
        if sm_arch >= 120
            && mma.is_block_scaled()
            && both_resident_mma16
            && block_threads >= 256
            && block_threads % 128 == 0
            && *stages >= 2
        {
            let packets_per_sb = match a_resident.map(|g| g.scale_order) {
                Some(ResidentScaleOrder::Mma16TileFactors { packets_per_sb }) => packets_per_sb,
                _ => 2,
            };
            let code_substep_bytes = a_resident
                .and_then(|g| {
                    u32::try_from(g.tile_rows)
                        .ok()
                        .map(|rows| rows.saturating_mul(g.code_bytes_per_block))
                })
                .unwrap_or(16 * 32);
            let code_tile_bytes = k_substeps.saturating_mul(code_substep_bytes);
            let box_elem_bytes: u8 = if code_tile_bytes <= 1024 { 4 } else { 8 };
            let scale_tile_bytes = 16u32.saturating_mul(packets_per_sb).saturating_mul(4);
            let a_row_groups = eff_tile_m / 16;
            let b_row_groups = eff_tile_n / 16;
            let a_code_stage_bytes =
                align_up_u32(a_row_groups.saturating_mul(code_tile_bytes), 128);
            let b_code_stage_bytes =
                align_up_u32(b_row_groups.saturating_mul(code_tile_bytes), 128);
            let a_scale_stage_bytes =
                align_up_u32(a_row_groups.saturating_mul(scale_tile_bytes), 128);
            let b_scale_stage_bytes =
                align_up_u32(b_row_groups.saturating_mul(scale_tile_bytes), 128);
            let tma_stage_data_bytes = a_code_stage_bytes
                .saturating_add(b_code_stage_bytes)
                .saturating_add(a_scale_stage_bytes)
                .saturating_add(b_scale_stage_bytes);
            let tma_fixed_bytes = align_up_u32(fused_epilogue_bytes, 128).saturating_add(128);
            let overlap = derive_pipeline_overlap_plan(
                PipelineOverlapQuery {
                    tile_m: eff_tile_m,
                    tile_n: eff_tile_n,
                    tile_k: eff_tile_k,
                    tile_global_bytes: tma_stage_data_bytes,
                    stage_smem_bytes: tma_stage_data_bytes.saturating_add(16),
                    fixed_smem_bytes: tma_fixed_bytes,
                    ctas_per_sm_target: 1,
                    mode: PipelineStageMode::HardwareAsync {
                        warp_specialized: true,
                    },
                },
                physics,
            ).ok()?;
            let tma_stage_count = overlap.stage_count.max((*stages).max(2));
            let s = u32::from(tma_stage_count);

            let producer_warps = 4u32;
            let consumer_warps = total_warps.saturating_sub(producer_warps).max(1);
            let align = target.limits().residency.reported().unwrap().reg_alloc_granularity.max(8);
            let max_thread_regs = (max_regs_per_thread / align) * align;
            let producer_threads = producer_warps.saturating_mul(subgroup_size).max(1);
            let consumer_threads = consumer_warps.saturating_mul(subgroup_size).max(1);
            let producer_regs =
                align_up_u32(32u32.saturating_add(align), align).min(max_thread_regs);
            let rem_sm_regs =
                max_regs_per_sm.saturating_sub(producer_threads.saturating_mul(producer_regs));
            let consumer_regs =
                ((rem_sm_regs / consumer_threads).min(max_thread_regs) / align) * align;

            if consumer_regs >= producer_regs.saturating_add(align.saturating_mul(2)) {
                if let Ok(smem_layout) = solve_pipeline_smem_layout(
                    &[
                        (
                            SMEM_SLOT_PIPELINE_A_CODE,
                            a_code_stage_bytes.saturating_mul(s),
                            SMEM_ALIGN_TMA_TILE,
                        ),
                        (
                            SMEM_SLOT_PIPELINE_B_CODE,
                            b_code_stage_bytes.saturating_mul(s),
                            SMEM_ALIGN_TMA_TILE,
                        ),
                        (
                            SMEM_SLOT_PIPELINE_A_SCALE,
                            a_scale_stage_bytes.saturating_mul(s),
                            SMEM_ALIGN_TMA_TILE,
                        ),
                        (
                            SMEM_SLOT_PIPELINE_B_SCALE,
                            b_scale_stage_bytes.saturating_mul(s),
                            SMEM_ALIGN_TMA_TILE,
                        ),
                        (
                            SMEM_SLOT_PIPELINE_MBAR_FULL,
                            s.saturating_mul(8),
                            SMEM_ALIGN_TMA_MBAR_FULL,
                        ),
                        (
                            SMEM_SLOT_PIPELINE_MBAR_EMPTY,
                            s.saturating_mul(8),
                            SMEM_ALIGN_TMA_MBAR_EMPTY,
                        ),
                        (
                            SMEM_SLOT_PIPELINE_EPILOGUE_STAGE,
                            fused_epilogue_bytes,
                            SMEM_ALIGN_TMA_TILE,
                        ),
                    ],
                    max_smem_per_cta,
                    0,
                ) {
                    let (warps_m, warps_n) = choose_warp_grid(consumer_warps);
                    let a_stage_tx = a_code_stage_bytes.saturating_add(a_scale_stage_bytes);
                    let b_stage_tx = b_code_stage_bytes.saturating_add(b_scale_stage_bytes);
                    let stage_bytes_total = u64::from(a_stage_tx.saturating_add(b_stage_tx)).max(1);
                    let group_m = {
                        let ratio = (device_l2_bytes(target) / stage_bytes_total).max(1);
                        (ratio as f64).sqrt().floor().max(1.0) as u32
                    };

                    return validate_tile_pipeline_register_fit(
                        TilePipelineSpec {
                            mma,
                            tile_m: eff_tile_m,
                            tile_n: eff_tile_n,
                            tile_k: eff_tile_k,
                            k_substeps,
                            stage_count: tma_stage_count,
                            register_buffered_copy: overlap.register_buffered_copy,
                            a_load: TileAsyncLoadKind::TmaBulk2D {
                                code_tma_desc_ordinal: 0,
                                scale_tma_desc_ordinal: Some(2),
                                stage_tx_bytes: a_stage_tx,
                                box_elem_bytes,
                                scale_packets_per_sb: Some(packets_per_sb),
                            },
                            b_load: TileAsyncLoadKind::TmaBulk2D {
                                code_tma_desc_ordinal: 1,
                                scale_tma_desc_ordinal: Some(3),
                                stage_tx_bytes: b_stage_tx,
                                box_elem_bytes,
                                scale_packets_per_sb: Some(packets_per_sb),
                            },
                            a_dequant,
                            b_dequant,
                            warp_split: WarpRoleSplit::ProducerConsumer {
                                producer_warps,
                                consumer_warps,
                                warps_m,
                                warps_n,
                                producer_regs,
                                consumer_regs,
                            },
                            cta_swizzle: if epilogue
                                == EpilogueFusionPolicy::SharedStageFusedConsumer
                            {
                                CtaSwizzlePolicy::None
                            } else {
                                CtaSwizzlePolicy::SerpentineM {
                                    group_m,
                                    persistent_sm_count: None,
                                }
                            },
                            smem_layout,
                            a_swizzle: None,
                            b_swizzle: None,
                            epilogue,
                            cpu_reg_tile: None,
                        },
                        subgroup_size,
                        target,
                    );
                }
            }
        }
    }

    // 4. Uniform GPU SMEM-staged pipeline (SM80/86/89 cp.async, Metal 3.2, Vulkan coopmat).
    let (warps_m, warps_n) = choose_warp_grid(total_warps);
    let b_quant_i8 = match b_dequant {
        InlineDequantStage::QuantizedInt8GroupFold {
            group_elems,
            code_multiplier,
            has_min_bias,
            s32_fold_in_registers,
            padded_row_stride_bytes,
        } => Some((
            group_elems,
            code_multiplier,
            has_min_bias,
            s32_fold_in_registers,
            padded_row_stride_bytes,
        )),
        _ => None,
    };
    let b_exact_i8 = b_quant_i8.is_some();
    let b_swar_smem = matches!(b_dequant, InlineDequantStage::SwarToSmem { .. });
    let a_needs_e2m1_quant = a_recipe.is_some_and(|r|
        r.view() == seismic_operand::OperandView::QuantizeActivationNvFp4);
    let a_elem_bytes = if a_needs_e2m1_quant {
        2
    } else {
        matrix_elem_bytes_u32(mma.a)
    };
    let b_elem_bytes = matrix_elem_bytes_u32(mma.b);
    let a_smem_rows = m_slices.saturating_mul(mma_m);
    let b_smem_rows = n_slices.saturating_mul(mma_n);
    let split_k_substeps_in_smem =
        !b_swar_smem && !b_exact_i8 && !mma.is_block_scaled() && k_substeps > 1;
    let a_needs_fp_cast = !a_needs_e2m1_quant
        && !b_swar_smem
        && !b_exact_i8
        && a_recipe.is_some_and(|r| dense_operand_needs_fp_cast(r.format(), &mma, mma.a));
    let b_needs_fp_cast = !b_inreg_mma16
        && !b_swar_smem
        && !b_exact_i8
        && b_recipe.is_some_and(|r| dense_operand_needs_fp_cast(r.format(), &mma, mma.b));
    let operand_smem_for = |recipe: Option<&ExecutableOperandRecipe>,
                            tile_rows: u32,
                            smem_rows: u32,
                            elem_bytes: u32,
                            split_k: bool,
                            use_cp_async_op: bool,
                            base_aligned_16b: bool,
                            use_resident: bool,
                            min_interleaved: u32|
     -> Option<(u32, u32)> {
        let (elems_per_block, bytes_per_block, resident) = if use_resident {
            if let Some(fmt) = recipe.map(|r| r.format()) {
                (
                    fmt.elems_per_block().max(1),
                    fmt.bytes_per_block().max(1),
                    None,
                )
            } else {
                (1, elem_bytes, None)
            }
        } else {
            (1, elem_bytes, None)
        };
        let layout = compute_operand_stage_smem_layout(PhysicalOperandSmemQuery {
            tile_rows,
            smem_rows,
            eff_tile_k,
            k_substeps,
            split_k_substeps_in_smem: split_k,
            use_cp_async: use_cp_async_op,
            base_aligned_16b,
            min_interleaved_bytes: min_interleaved,
            elems_per_block,
            bytes_per_block,
            resident,
        })
        .ok()?;
        Some((layout.row_stride_bytes, layout.total_stage_bytes()))
    };
    let (a_row_bytes, a_stage_bytes) = if a_needs_e2m1_quant {
        operand_smem_for(
            None,
            eff_tile_m,
            a_smem_rows,
            2,
            split_k_substeps_in_smem,
            *use_cp_async,
            true,
            false,
            2048,
        )?
    } else if mma.is_block_scaled() {
        operand_smem_for(
            a_recipe,
            eff_tile_m,
            a_smem_rows,
            a_elem_bytes,
            split_k_substeps_in_smem,
            *use_cp_async,
            true,
            true,
            256,
        )?
    } else if b_swar_smem || b_exact_i8 {
        let row_b = bank_conflict_padded_stride(eff_tile_k.saturating_mul(a_elem_bytes));
        (row_b, align_up_u32(a_smem_rows.saturating_mul(row_b), 16))
    } else if a_needs_fp_cast {
        // Dense A converted element-wise into `mma.a` during SMEM staging (e.g.
        // `Dense(BF16) -> MatrixElem::F32` on Metal Apple8 `8x8x8 F32` MMA):
        // SMEM holds `mma.a` elements in flat padded rows (`smem_k_substeps = 1`).
        operand_smem_for(
            None,
            eff_tile_m,
            a_smem_rows,
            a_elem_bytes,
            false,
            false,
            true,
            false,
            256,
        )?
    } else {
        let dense_a_elem_bytes = a_recipe
            .filter(|r| {
                matches!(
                    r.format().kind(),
                    seismic_lang::registry::RepresentationKind::Dense(_)
                )
            })
            .map(|r| r.format().bytes_per_block().max(1))
            .unwrap_or(a_elem_bytes);
        operand_smem_for(
            None,
            eff_tile_m,
            a_smem_rows,
            dense_a_elem_bytes,
            split_k_substeps_in_smem,
            *use_cp_async,
            true,
            false,
            256,
        )?
    };
    let make_uniform_stage = |b_dequant_cand: InlineDequantStage| -> Option<TilePipelineSpec> {
        let b_quant_i8 = match b_dequant_cand {
            InlineDequantStage::QuantizedInt8GroupFold {
                group_elems,
                code_multiplier,
                has_min_bias,
                s32_fold_in_registers,
                padded_row_stride_bytes,
            } => Some((
                group_elems,
                code_multiplier,
                has_min_bias,
                s32_fold_in_registers,
                padded_row_stride_bytes,
            )),
            _ => None,
        };
        let b_exact_i8 = b_quant_i8.is_some();
        let b_swar_smem = matches!(b_dequant_cand, InlineDequantStage::SwarToSmem { .. });
        let (b_row_bytes, b_stage_bytes) = if b_inreg_mma16 {
            (0, 0)
        } else if mma.is_block_scaled() && !b_swar_smem && !b_exact_i8 {
            operand_smem_for(
                b_recipe,
                eff_tile_n,
                b_smem_rows,
                b_elem_bytes,
                split_k_substeps_in_smem,
                *use_cp_async,
                true,
                true,
                256,
            )?
        } else if b_swar_smem || b_exact_i8 {
            let row_b = match b_dequant_cand {
                InlineDequantStage::SwarToSmem {
                    padded_row_stride_bytes,
                    ..
                }
                | InlineDequantStage::QuantizedInt8GroupFold {
                    padded_row_stride_bytes,
                    ..
                } => padded_row_stride_bytes,
                _ => bank_conflict_padded_stride(eff_tile_k.saturating_mul(b_elem_bytes)),
            };
            (row_b, align_up_u32(b_smem_rows.saturating_mul(row_b), 16))
        } else {
            operand_smem_for(
                None,
                eff_tile_n,
                b_smem_rows,
                b_elem_bytes,
                split_k_substeps_in_smem && !b_needs_fp_cast,
                *use_cp_async && !b_needs_fp_cast,
                true,
                false,
                256,
            )?
        };
        let (a_scale_stage_bytes, b_scale_stage_bytes) =
            if let Some((_, _, has_min_bias, _, _)) = b_quant_i8 {
                let per_row: u32 = if has_min_bias { 8 } else { 4 };
                (
                    align_up_u32(eff_tile_m.saturating_mul(per_row), 16),
                    align_up_u32(eff_tile_n.saturating_mul(per_row), 16),
                )
            } else if a_needs_e2m1_quant {
                (align_up_u32(eff_tile_m.saturating_mul(4), 16), 0)
            } else {
                (0, 0)
            };
        let s32_fold_in_registers = b_quant_i8.is_some_and(|(_, _, _, in_regs, _)| in_regs);
        let active_s32_warps = warps_m
            .min(m_slices)
            .saturating_mul(warps_n.min(n_slices))
            .max(1);
        let per_warp_s32_bytes = mma.m.saturating_mul(mma.n).saturating_mul(4);
        let s32_stage_bytes = if b_exact_i8 && !s32_fold_in_registers {
            align_up_u32(active_s32_warps.saturating_mul(per_warp_s32_bytes), 16)
        } else {
            0
        };
        let epilogue_stage_bytes = if (b_exact_i8 && !s32_fold_in_registers) || has_shared_output {
            align_up_u32(eff_tile_m.saturating_mul(eff_tile_n).saturating_mul(4), 16)
        } else {
            0
        };
        // Planned per-subgroup MMA staging slot (`SMEM_SLOT_PIPELINE_SG_STAGE`),
        // owned by `crate::mma_subgroup_stage_smem_bytes` and shared verbatim
        // with composed `planning::providers::contract_map` (preserving absorbed and
        // shared output exemptions).
        let sg_stage_bytes = crate::mma_subgroup_stage_smem_bytes(
            target,
            &mma,
            total_warps,
            &b_dequant_cand,
            has_shared_output,
            false,
        );
        let (per_stage_smem_bytes, fixed_smem_bytes) = if b_exact_i8 {
            (
                a_stage_bytes
                    .saturating_add(b_stage_bytes)
                    .saturating_add(a_scale_stage_bytes)
                    .saturating_add(b_scale_stage_bytes),
                s32_stage_bytes
                    .saturating_add(epilogue_stage_bytes)
                    .saturating_add(sg_stage_bytes),
            )
        } else {
            (
                a_stage_bytes.saturating_add(b_stage_bytes),
                a_scale_stage_bytes
                    .saturating_add(b_scale_stage_bytes)
                    .saturating_add(s32_stage_bytes)
                    .saturating_add(epilogue_stage_bytes)
                    .saturating_add(sg_stage_bytes),
            )
        };
        let stage_mode = if *use_cp_async && !b_exact_i8 && !b_swar_smem {
            PipelineStageMode::HardwareAsync {
                warp_specialized: false,
            }
        } else {
            let a_chunks = eff_tile_m.saturating_mul(
                eff_tile_k
                    .saturating_mul(a_elem_bytes)
                    .div_ceil(16)
                    .max(1)
                    .next_power_of_two(),
            );
            let b_chunks = if b_inreg_mma16 {
                0
            } else {
                eff_tile_n.saturating_mul(
                    eff_tile_k
                        .saturating_mul(b_elem_bytes)
                        .div_ceil(16)
                        .max(1)
                        .next_power_of_two(),
                )
            };
            let est_prefetch_regs = a_chunks
                .div_ceil(block_threads)
                .saturating_add(b_chunks.div_ceil(block_threads))
                .saturating_mul(4);
            let reg_budget_ok = est_prefetch_regs <= max_regs_per_thread / 4
                && est_prefetch_regs.saturating_mul(block_threads) <= max_regs_per_sm;
            PipelineStageMode::SyncSmem {
                register_buffer_eligible: !b_exact_i8
                    && !b_swar_smem
                    && !*use_cp_async
                    && reg_budget_ok,
            }
        };
        let overlap = derive_pipeline_overlap_plan(
            PipelineOverlapQuery {
                tile_m: eff_tile_m,
                tile_n: eff_tile_n,
                tile_k: eff_tile_k,
                tile_global_bytes: per_stage_smem_bytes,
                stage_smem_bytes: per_stage_smem_bytes,
                fixed_smem_bytes,
                ctas_per_sm_target: 1,
                mode: stage_mode,
            },
            physics,
        ).ok()?;
        let stage_count = overlap.stage_count;
        if stage_count == 0 || (!b_exact_i8 && !b_swar_smem && stage_count < 2) {
            return None;
        }
        let a_scale_total = if b_exact_i8 {
            a_scale_stage_bytes.saturating_mul(u32::from(stage_count))
        } else {
            a_scale_stage_bytes
        };
        let b_scale_total = if b_exact_i8 {
            b_scale_stage_bytes.saturating_mul(u32::from(stage_count))
        } else {
            b_scale_stage_bytes
        };
        let min_total_bytes = if b_exact_i8 && s32_fold_in_registers {
            align_up_u32(per_warp_s32_bytes, 16)
        } else {
            0
        };
        let smem_layout = solve_pipeline_smem_layout(
            &[
                (
                    SMEM_SLOT_PIPELINE_A_CODE,
                    a_stage_bytes.saturating_mul(u32::from(stage_count)),
                    16,
                ),
                (
                    SMEM_SLOT_PIPELINE_B_CODE,
                    b_stage_bytes.saturating_mul(u32::from(stage_count)),
                    16,
                ),
                (SMEM_SLOT_PIPELINE_A_SCALE, a_scale_total, 16),
                (SMEM_SLOT_PIPELINE_B_SCALE, b_scale_total, 16),
                (SMEM_SLOT_PIPELINE_S32_STAGE, s32_stage_bytes, 16),
                (SMEM_SLOT_PIPELINE_EPILOGUE_STAGE, epilogue_stage_bytes, 16),
                (SMEM_SLOT_PIPELINE_SG_STAGE, sg_stage_bytes, 16),
            ],
            max_smem_per_cta,
            min_total_bytes,
        )
        .ok()?;

        let access_mode = AccessMode::from_streaming(*streaming_loads);
        let a_load = if *use_cp_async && !b_exact_i8 && !b_swar_smem && !a_needs_fp_cast {
            TileAsyncLoadKind::CpAsync16 {
                stage_bytes: a_stage_bytes,
                scale_stage_bytes: 0,
                scale_async: false,
            }
        } else {
            TileAsyncLoadKind::Vector16Copy {
                stage_bytes: a_stage_bytes,
                padded_row_stride_bytes: a_row_bytes,
                access_mode,
            }
        };
        let b_load = if b_inreg_mma16 {
            TileAsyncLoadKind::DirectDeviceTensor { access_mode }
        } else if *use_cp_async && !b_exact_i8 && !b_swar_smem && !b_needs_fp_cast {
            TileAsyncLoadKind::CpAsync16 {
                stage_bytes: b_stage_bytes,
                scale_stage_bytes: 0,
                scale_async: false,
            }
        } else {
            TileAsyncLoadKind::Vector16Copy {
                stage_bytes: b_stage_bytes,
                padded_row_stride_bytes: b_row_bytes,
                access_mode,
            }
        };

        validate_tile_pipeline_register_fit(
            TilePipelineSpec {
                mma: mma.clone(),
                tile_m: eff_tile_m,
                tile_n: eff_tile_n,
                tile_k: eff_tile_k,
                k_substeps,
                stage_count,
                register_buffered_copy: overlap.register_buffered_copy,
                a_load,
                b_load,
                a_dequant,
                b_dequant: b_dequant_cand,
                warp_split: WarpRoleSplit::Uniform { warps_m, warps_n },
                cta_swizzle: CtaSwizzlePolicy::None,
                smem_layout,
                a_swizzle: None,
                b_swizzle: None,
                epilogue,
                cpu_reg_tile: None,
            },
            subgroup_size,
            target,
        )
    };

    let preferred_fold_strategy = s32_fold_strategy(&mma, target);
    if let InlineDequantStage::QuantizedInt8GroupFold {
        group_elems,
        code_multiplier,
        has_min_bias,
        padded_row_stride_bytes,
        ..
    } = b_dequant
    {
        let make_stage = |in_regs: bool| InlineDequantStage::QuantizedInt8GroupFold {
            group_elems,
            code_multiplier,
            has_min_bias,
            s32_fold_in_registers: in_regs,
            padded_row_stride_bytes,
        };
        return make_uniform_stage(make_stage(
            preferred_fold_strategy != S32FoldStrategy::CtaSmemStaged,
        ));
    }
    make_uniform_stage(b_dequant)
}

/// Single deterministic builder for [`KernelSyncProtocol`] across all scheduled
/// kernels, making `verify_step_graph` Pillars 1, 2, 3, and 4b non-vacuous in
/// production.
pub fn build_kernel_sync_protocol(
    graph: &ScheduledGraph,
    block: [u32; 3],
    budget: ResourceBudget,
    target: &DeviceSpec,
    tile_pipeline: Option<&TilePipelineSpec>,
    pdl_contract: Option<PdlKernelContract>,
) -> KernelSyncProtocol {
    let block_threads = block[0]
        .saturating_mul(block[1])
        .saturating_mul(block[2])
        .max(1);
    let subgroup_size = budget
        .required_subgroup_size
        .unwrap_or_else(|| target.capabilities().subgroup.fixed_width_or_scalar());

    // Pillar 2: Warp-specialization setmaxnreg register conservation & ordering.
    let warp_spec = tile_pipeline.and_then(|tp| match tp.warp_split {
        WarpRoleSplit::ProducerConsumer {
            producer_warps,
            consumer_warps,
            producer_regs,
            consumer_regs,
            ..
        } => {
            let align = target.limits().residency.reported().unwrap().reg_alloc_granularity.max(8);
            let total_threads = producer_warps
                .saturating_add(consumer_warps)
                .saturating_mul(subgroup_size)
                .max(1);
            let ctas = budget.min_ctas_per_sm.max(1);
            let max_init = (device_max_regs_per_sm(target) / total_threads.saturating_mul(ctas))
                .min(target.limits().residency.reported().unwrap().max_regs_per_thread);
            let initial_regs = ((max_init / align) * align)
                .min(consumer_regs.saturating_sub(align))
                .max(producer_regs.saturating_add(align));
            Some(WarpSpecializationSpec {
                subgroup_size,
                warp_groups: vec![
                    WarpGroupRegSpec {
                        id: 0,
                        role: WarpRole::Producer,
                        warps: producer_warps,
                        initial_regs_per_thread: initial_regs,
                        target_regs_per_thread: producer_regs,
                        actions: vec![
                            WarpGroupAction::SetMaxNRegDec {
                                regs: producer_regs,
                            },
                            WarpGroupAction::Work,
                        ],
                    },
                    WarpGroupRegSpec {
                        id: 1,
                        role: WarpRole::Consumer,
                        warps: consumer_warps,
                        initial_regs_per_thread: initial_regs,
                        target_regs_per_thread: consumer_regs,
                        actions: vec![
                            WarpGroupAction::SetMaxNRegInc {
                                regs: consumer_regs,
                            },
                            WarpGroupAction::Work,
                        ],
                    },
                ],
            })
        }
        WarpRoleSplit::Uniform { .. } => None,
    });

    // Pillar 3: mbarrier multi-stage TMA pipeline DFA.
    let mut mbarrier_pipelines = Vec::new();
    if let Some(tp) = tile_pipeline {
        if tp.uses_tma() {
            let num_stages = tp.stage_count.max(2);
            let a_tx = match tp.a_load {
                TileAsyncLoadKind::TmaBulk2D { stage_tx_bytes, .. } => stage_tx_bytes,
                _ => 0,
            };
            let b_tx = match tp.b_load {
                TileAsyncLoadKind::TmaBulk2D { stage_tx_bytes, .. } => stage_tx_bytes,
                _ => 0,
            };
            let total_tx = a_tx.saturating_add(b_tx);
            let mut ops = Vec::with_capacity(2 + usize::from(num_stages) * 9 + 1);
            ops.push(MbarrierOp::Init {
                stage: None,
                arrive_count: 1,
                uniformity: Uniformity::CtaUniform,
            });
            ops.push(MbarrierOp::ProxyFenceAsync);
            let mut prod_phase: u8 = 1;
            let mut cons_phase: u8 = 0;
            for s in 0..num_stages {
                ops.push(MbarrierOp::ProducerWaitEmpty {
                    stage: s,
                    phase: prod_phase,
                });
                ops.push(MbarrierOp::ExpectTx {
                    stage: s,
                    expect_bytes: total_tx,
                });
                if a_tx > 0 {
                    ops.push(MbarrierOp::TmaLoad {
                        stage: s,
                        payload_bytes: a_tx,
                    });
                }
                if b_tx > 0 {
                    ops.push(MbarrierOp::TmaLoad {
                        stage: s,
                        payload_bytes: b_tx,
                    });
                }
                ops.push(MbarrierOp::ConsumerWaitFull {
                    stage: s,
                    phase: cons_phase,
                });
                ops.push(MbarrierOp::ConsumerReadSmem { stage: s });
                ops.push(MbarrierOp::ConsumerArriveEmpty { stage: s });
                let next_s = (s + 1) % num_stages;
                if next_s == 0 {
                    prod_phase ^= 1;
                    cons_phase ^= 1;
                }
                ops.push(MbarrierOp::AdvanceStage {
                    role: PipelineRole::Producer,
                    next_stage: next_s,
                    next_phase: prod_phase,
                });
                ops.push(MbarrierOp::AdvanceStage {
                    role: PipelineRole::Consumer,
                    next_stage: next_s,
                    next_phase: cons_phase,
                });
            }
            ops.push(MbarrierOp::Invalidate { stage: None });
            mbarrier_pipelines.push(MbarrierPipelineSpec {
                id: 0,
                num_stages,
                expected_arrive_count: 1,
                initial_consumer_full_phase: 0,
                initial_producer_empty_phase: 1,
                ops,
            });
        }
    }

    // Pillar 4b: Barrier-interval MAP race & uniformity plan derived from the
    // actual `ScheduledGraph` nodes and `TilePipelineSpec` SMEM layout (never
    // fabricating a synthetic 4-op plan while ignoring `graph`).
    let barrier_plan = if budget.smem_bytes > 0 && block_threads > 1 {
        let write_owner = if warp_spec.is_some() {
            AccessOwner::WarpGroup(0)
        } else {
            AccessOwner::ThreadDisjoint
        };
        let read_owner = if warp_spec.is_some() {
            AccessOwner::WarpGroup(1)
        } else {
            AccessOwner::CtaShared
        };
        let mut ops: Vec<IntervalOp> = Vec::new();
        let mut next_barrier_id: u32 = 0;

        // 1. Emit intervals from explicit `ValueResidency::Shared` edges in `graph`.
        for (node_idx, node) in graph.nodes.iter().enumerate() {
            for edge in &node.outputs {
                if let crate::ValueResidency::Shared {
                    smem_offset,
                    layout,
                } = &edge.residency
                {
                    let span = 1u64
                        .checked_shl(layout.out_bits() as u32)
                        .unwrap_or(u64::MAX)
                        .saturating_mul(4)
                        .min(u64::from(budget.smem_bytes).saturating_sub(u64::from(*smem_offset)))
                        .max(4);
                    let range = ByteInterval::new(u64::from(*smem_offset), span);
                    ops.push(IntervalOp::Access(MemoryAccess {
                        node_idx,
                        space: MemorySpace::shared(0),
                        kind: AccessKind::Write,
                        byte_range: range,
                        stage: None,
                        owner: AccessOwner::ThreadDisjoint,
                    }));
                    if !edge.consumers.is_empty() {
                        ops.push(IntervalOp::Barrier {
                            id: next_barrier_id,
                            kind: BarrierKind::CtaSync,
                        });
                        next_barrier_id = next_barrier_id.saturating_add(1);
                        for &consumer_idx in &edge.consumers {
                            ops.push(IntervalOp::Access(MemoryAccess {
                                node_idx: consumer_idx,
                                space: MemorySpace::shared(0),
                                kind: AccessKind::Read,
                                byte_range: range,
                                stage: None,
                                owner: AccessOwner::CtaShared,
                            }));
                        }
                        ops.push(IntervalOp::Barrier {
                            id: next_barrier_id,
                            kind: BarrierKind::CtaSync,
                        });
                        next_barrier_id = next_barrier_id.saturating_add(1);
                    }
                }
            }
        }

        // 2. Emit intervals for `Contract` nodes backed by `TilePipelineSpec::smem_layout`.
        if let Some(tp) = tile_pipeline {
            let contract_node_idx = graph
                .nodes
                .iter()
                .position(|n| matches!(n.kind, ScheduledNodeKind::Contract { .. }));
            if let Some(c_idx) = contract_node_idx {
                let sl = &tp.smem_layout;
                let stages = tp.stage_count.max(1);
                let stages_u32 = u32::from(stages);
                let a_slot = smem_slot(sl, SMEM_SLOT_PIPELINE_A_CODE);
                let b_slot = smem_slot(sl, SMEM_SLOT_PIPELINE_B_CODE);
                let s32_slot = smem_slot(sl, SMEM_SLOT_PIPELINE_S32_STAGE);
                let epi_slot = smem_slot(sl, SMEM_SLOT_PIPELINE_EPILOGUE_STAGE);
                let a_code_stage_bytes = a_slot.map_or(0, |a| a.byte_len / stages_u32);
                let b_code_stage_bytes = b_slot.map_or(0, |b| b.byte_len / stages_u32);
                let a_code_offset = a_slot.map_or(0, |a| a.byte_offset);
                let b_code_offset = b_slot.map_or(0, |b| b.byte_offset);
                let has_explicit_regions = a_code_stage_bytes > 0
                    || b_code_stage_bytes > 0
                    || s32_slot.is_some_and(|s| s.byte_len > 0)
                    || epi_slot.is_some_and(|e| e.byte_len > 0);
                if has_explicit_regions {
                    for s in 0..stages {
                        let s_u64 = u64::from(s);
                        let mut wrote_stage = false;
                        if a_code_stage_bytes > 0 {
                            let off = u64::from(a_code_offset).saturating_add(
                                s_u64.saturating_mul(u64::from(a_code_stage_bytes)),
                            );
                            ops.push(IntervalOp::Access(MemoryAccess {
                                node_idx: c_idx,
                                space: MemorySpace::shared(0),
                                kind: AccessKind::Write,
                                byte_range: ByteInterval::new(off, u64::from(a_code_stage_bytes)),
                                stage: Some(s),
                                owner: write_owner,
                            }));
                            wrote_stage = true;
                        }
                        if b_code_stage_bytes > 0 {
                            let off = u64::from(b_code_offset).saturating_add(
                                s_u64.saturating_mul(u64::from(b_code_stage_bytes)),
                            );
                            ops.push(IntervalOp::Access(MemoryAccess {
                                node_idx: c_idx,
                                space: MemorySpace::shared(0),
                                kind: AccessKind::Write,
                                byte_range: ByteInterval::new(off, u64::from(b_code_stage_bytes)),
                                stage: Some(s),
                                owner: write_owner,
                            }));
                            wrote_stage = true;
                        }
                        if wrote_stage {
                            ops.push(IntervalOp::Barrier {
                                id: next_barrier_id,
                                kind: BarrierKind::CtaSync,
                            });
                            next_barrier_id = next_barrier_id.saturating_add(1);
                            if a_code_stage_bytes > 0 {
                                let off = u64::from(a_code_offset).saturating_add(
                                    s_u64.saturating_mul(u64::from(a_code_stage_bytes)),
                                );
                                ops.push(IntervalOp::Access(MemoryAccess {
                                    node_idx: c_idx,
                                    space: MemorySpace::shared(0),
                                    kind: AccessKind::Read,
                                    byte_range: ByteInterval::new(
                                        off,
                                        u64::from(a_code_stage_bytes),
                                    ),
                                    stage: Some(s),
                                    owner: read_owner,
                                }));
                            }
                            if b_code_stage_bytes > 0 {
                                let off = u64::from(b_code_offset).saturating_add(
                                    s_u64.saturating_mul(u64::from(b_code_stage_bytes)),
                                );
                                ops.push(IntervalOp::Access(MemoryAccess {
                                    node_idx: c_idx,
                                    space: MemorySpace::shared(0),
                                    kind: AccessKind::Read,
                                    byte_range: ByteInterval::new(
                                        off,
                                        u64::from(b_code_stage_bytes),
                                    ),
                                    stage: Some(s),
                                    owner: read_owner,
                                }));
                            }
                            ops.push(IntervalOp::Barrier {
                                id: next_barrier_id,
                                kind: BarrierKind::CtaSync,
                            });
                            next_barrier_id = next_barrier_id.saturating_add(1);
                        }
                    }
                    if let Some(s32) = s32_slot {
                        if s32.byte_len > 0 {
                            let range = ByteInterval::new(
                                u64::from(s32.byte_offset),
                                u64::from(s32.byte_len),
                            );
                            ops.push(IntervalOp::Access(MemoryAccess {
                                node_idx: c_idx,
                                space: MemorySpace::shared(0),
                                kind: AccessKind::Write,
                                byte_range: range,
                                stage: None,
                                owner: AccessOwner::ThreadDisjoint,
                            }));
                            ops.push(IntervalOp::Barrier {
                                id: next_barrier_id,
                                kind: BarrierKind::CtaSync,
                            });
                            next_barrier_id = next_barrier_id.saturating_add(1);
                            ops.push(IntervalOp::Access(MemoryAccess {
                                node_idx: c_idx,
                                space: MemorySpace::shared(0),
                                kind: AccessKind::Read,
                                byte_range: range,
                                stage: None,
                                owner: AccessOwner::CtaShared,
                            }));
                            ops.push(IntervalOp::Barrier {
                                id: next_barrier_id,
                                kind: BarrierKind::CtaSync,
                            });
                            next_barrier_id = next_barrier_id.saturating_add(1);
                        }
                    }
                    if let Some(epi) = epi_slot {
                        if epi.byte_len > 0 {
                            let range = ByteInterval::new(
                                u64::from(epi.byte_offset),
                                u64::from(epi.byte_len),
                            );
                            ops.push(IntervalOp::Access(MemoryAccess {
                                node_idx: c_idx,
                                space: MemorySpace::shared(0),
                                kind: AccessKind::Write,
                                byte_range: range,
                                stage: None,
                                owner: AccessOwner::ThreadDisjoint,
                            }));
                            ops.push(IntervalOp::Barrier {
                                id: next_barrier_id,
                                kind: BarrierKind::CtaSync,
                            });
                            next_barrier_id = next_barrier_id.saturating_add(1);
                            ops.push(IntervalOp::Access(MemoryAccess {
                                node_idx: c_idx,
                                space: MemorySpace::shared(0),
                                kind: AccessKind::Read,
                                byte_range: range,
                                stage: None,
                                owner: AccessOwner::CtaShared,
                            }));
                            ops.push(IntervalOp::Barrier {
                                id: next_barrier_id,
                                kind: BarrierKind::CtaSync,
                            });
                            next_barrier_id = next_barrier_id.saturating_add(1);
                        }
                    }
                } else if sl.total_smem_bytes > 0 {
                    let range = ByteInterval::new(0, u64::from(sl.total_smem_bytes));
                    ops.push(IntervalOp::Access(MemoryAccess {
                        node_idx: c_idx,
                        space: MemorySpace::shared(0),
                        kind: AccessKind::Write,
                        byte_range: range,
                        stage: Some(0),
                        owner: write_owner,
                    }));
                    ops.push(IntervalOp::Barrier {
                        id: next_barrier_id,
                        kind: BarrierKind::CtaSync,
                    });
                    next_barrier_id = next_barrier_id.saturating_add(1);
                    ops.push(IntervalOp::Access(MemoryAccess {
                        node_idx: c_idx,
                        space: MemorySpace::shared(0),
                        kind: AccessKind::Read,
                        byte_range: range,
                        stage: Some(0),
                        owner: read_owner,
                    }));
                    ops.push(IntervalOp::Barrier {
                        id: next_barrier_id,
                        kind: BarrierKind::CtaSync,
                    });
                    next_barrier_id = next_barrier_id.saturating_add(1);
                }
            } else if tp.smem_layout.total_smem_bytes > 0 && !graph.nodes.is_empty() {
                let range = ByteInterval::new(0, u64::from(tp.smem_layout.total_smem_bytes));
                ops.push(IntervalOp::Access(MemoryAccess {
                    node_idx: 0,
                    space: MemorySpace::shared(0),
                    kind: AccessKind::Write,
                    byte_range: range,
                    stage: Some(0),
                    owner: write_owner,
                }));
                ops.push(IntervalOp::Barrier {
                    id: next_barrier_id,
                    kind: BarrierKind::CtaSync,
                });
                next_barrier_id = next_barrier_id.saturating_add(1);
                ops.push(IntervalOp::Access(MemoryAccess {
                    node_idx: 0,
                    space: MemorySpace::shared(0),
                    kind: AccessKind::Read,
                    byte_range: range,
                    stage: Some(0),
                    owner: read_owner,
                }));
                ops.push(IntervalOp::Barrier {
                    id: next_barrier_id,
                    kind: BarrierKind::CtaSync,
                });
                next_barrier_id = next_barrier_id.saturating_add(1);
            }
        }

        // 3. Cooperative reduction / shared-scratch nodes in `graph` without a
        // `TilePipelineSpec` (e.g. `PartitionedReduce` or CTA-coop reductions).
        if ops.is_empty() {
            if let Some(coop_idx) = graph.nodes.iter().position(|n| {
                matches!(
                    n.kind,
                    ScheduledNodeKind::PartitionedReduce { .. }
                        | ScheduledNodeKind::ExactOrderedParallelOut { .. }
                ) || matches!(
                    &n.kind,
                    ScheduledNodeKind::ControlOrScalar { block } if !block.local_scratches.is_empty()
                )
            }) {
                let range = ByteInterval::new(0, u64::from(budget.smem_bytes));
                ops.push(IntervalOp::Access(MemoryAccess {
                    node_idx: coop_idx,
                    space: MemorySpace::shared(0),
                    kind: AccessKind::Write,
                    byte_range: range,
                    stage: None,
                    owner: AccessOwner::ThreadDisjoint,
                }));
                ops.push(IntervalOp::Barrier {
                    id: next_barrier_id,
                    kind: BarrierKind::CtaSync,
                });
                next_barrier_id = next_barrier_id.saturating_add(1);
                ops.push(IntervalOp::Access(MemoryAccess {
                    node_idx: coop_idx,
                    space: MemorySpace::shared(0),
                    kind: AccessKind::Read,
                    byte_range: range,
                    stage: None,
                    owner: AccessOwner::CtaShared,
                }));
                ops.push(IntervalOp::Barrier {
                    id: next_barrier_id,
                    kind: BarrierKind::CtaSync,
                });
            }
        }

        if ops.is_empty() {
            None
        } else {
            Some(BarrierIntervalPlan { ops })
        }
    } else {
        None
    };

    KernelSyncProtocol {
        pdl: pdl_contract,
        warp_spec,
        mbarrier_pipelines,
        barrier_plan,
    }
}
