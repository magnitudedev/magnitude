//! Single-owner tiled contraction pipeline specification (`derive_tile_pipeline_spec`)
//! and per-kernel synchronization protocol (`build_kernel_sync_protocol`).

use seismic_lang::types::DType;
use seismic_operand::{
    BackendTarget, DecodePlacement, ExecutableOperandRecipe, MmaElem, MmaSpec, OperandView,
    ResidentCodeOrder, ResidentRowGeometry, ResidentScaleOrder, TargetCapabilities,
};

use crate::{
    bank_conflict_padded_stride, derive_pipeline_overlap_plan, AccessKind, AccessMode, AccessOwner, BarrierIntervalPlan,
    BarrierKind, ByteInterval, CtaSwizzlePolicy, EpilogueFusionPolicy, InlineDequantStage,
    IntervalOp, KernelSyncProtocol, MbarrierOp, MbarrierPipelineSpec, MemoryAccess, MemorySpace,
    MmaContractMap, PdlKernelContract, PipelineOverlapQuery, PipelineRole, PipelineStageMode,
    ResourceBudget,
    ScheduledGraph, ScheduledNodeKind, SmemPipelineLayout, TargetContext, TargetPhysics,
    TileAsyncLoadKind, TilePipelineSpec, Uniformity, ValueResidency, WarpGroupAction,
    WarpGroupRegSpec, WarpRole, WarpRoleSplit, WarpSpecializationSpec,
};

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

fn mma_elem_bytes_u32(elem: MmaElem) -> u32 {
    match elem {
        MmaElem::F16 | MmaElem::BF16 => 2,
        MmaElem::F32 | MmaElem::TF32 | MmaElem::S32 => 4,
        MmaElem::S8 | MmaElem::MxFp8 | MmaElem::NvFp4 | MmaElem::MxFp4 => 1,
    }
}

fn planes_have_min_bias(p: &seismic_operand::BlockPlaneLayout) -> bool {
    p.min_offset.is_some()
        || matches!(
            p.scale_layout,
            seismic_operand::ScaleLayout::DirectF16 {
                bias_offset: Some(_),
                ..
            } | seismic_operand::ScaleLayout::DirectBf16 {
                bias_offset: Some(_),
                ..
            } | seismic_operand::ScaleLayout::DirectF32 {
                bias_offset: Some(_),
                ..
            } | seismic_operand::ScaleLayout::SuperF16Packed4ScaleMin { .. }
                | seismic_operand::ScaleLayout::SuperF16Packed6ScaleMin { .. }
        )
}

use crate::planner::supports_s32_fold_in_registers;

fn derive_operand_dequant_stage(
    recipe: &ExecutableOperandRecipe,
    mma: MmaSpec,
    tile_k: u32,
    backend: BackendTarget,
) -> InlineDequantStage {
    match recipe.view() {
        OperandView::DirectNative(elem) => {
            if mma.block_scaled {
                if let Ok(g) = recipe.format().resident_row_geometry(u64::from(tile_k.max(64))) {
                    if let ResidentScaleOrder::Mma16TileFactors { packets_per_sb } = g.scale_order {
                        let scale_tile_bytes =
                            16u32.saturating_mul(packets_per_sb).saturating_mul(4);
                        return InlineDequantStage::BlockScaledNative {
                            packets_per_sb,
                            scale_tile_bytes,
                        };
                    }
                }
            }
            // DD 123 Gap D: quantized formats (`Q8_0` / `q8g32s@rows16`) with
            // `DirectNative(MmaElem::S8)` still carry per-group scales and must
            // lower through `QuantizedInt8GroupFold` (never raw `Identity`).
            if elem == MmaElem::S8
                && !matches!(
                    recipe.format().kind(),
                    seismic_lang::registry::RepresentationKind::Dense(_)
                )
            {
                let planes = recipe.format().planes();
                let group_elems = planes
                    .map(|p| u32::from(p.group_elems))
                    .unwrap_or_else(|| recipe.format().elems_per_block())
                    .max(1);
                assert!(
                    u64::from(group_elems).saturating_mul(128 * 128) < i32::MAX as u64,
                    "QuantizedInt8GroupFold group_elems={group_elems} violates S32 non-saturation bound"
                );
                let code_multiplier = planes
                    .and_then(|p| p.exact_signed_i8_multiplier())
                    .unwrap_or(1);
                let has_min_bias = planes.is_some_and(planes_have_min_bias);
                let s32_fold_in_registers = supports_s32_fold_in_registers(mma, backend);
                let padded_row_stride_bytes = bank_conflict_padded_stride(tile_k);
                return InlineDequantStage::QuantizedInt8GroupFold {
                    group_elems,
                    code_multiplier,
                    has_min_bias,
                    s32_fold_in_registers,
                    padded_row_stride_bytes,
                };
            }
            InlineDequantStage::None
        }
        OperandView::SwarPacked { .. } | OperandView::NativeUnpack { .. } => {
            let group_elems = recipe.format().elems_per_block().max(1);
            let has_min_bias = recipe
                .format()
                .planes()
                .is_some_and(|p| p.min_offset.is_some());
            let target_elem = mma.b;
            match recipe.placement() {
                DecodePlacement::SharedTile | DecodePlacement::ProducerWarp => {
                    let elem_bytes = mma_elem_bytes_u32(target_elem);
                    let padded_row_stride_bytes =
                        align_up_u32(tile_k.saturating_mul(elem_bytes).saturating_add(16), 16);
                    InlineDequantStage::SwarToSmem {
                        target_mma_elem: target_elem,
                        group_elems,
                        has_min_bias,
                        padded_row_stride_bytes,
                    }
                }
                DecodePlacement::InRegister => InlineDequantStage::SwarToReg {
                    target_mma_elem: target_elem,
                    group_elems,
                    has_min_bias,
                },
            }
        }
        OperandView::ExactSignedI8 { code_multiplier } => {
            let planes = recipe.format().planes();
            let group_elems = planes
                .map(|p| u32::from(p.group_elems))
                .unwrap_or_else(|| recipe.format().elems_per_block())
                .max(1);
            assert!(
                u64::from(group_elems).saturating_mul(128 * 128) < i32::MAX as u64,
                "QuantizedInt8GroupFold group_elems={group_elems} violates S32 non-saturation bound"
            );
            let has_min_bias = planes.is_some_and(planes_have_min_bias);
            let s32_fold_in_registers = supports_s32_fold_in_registers(mma, backend);
            let padded_row_stride_bytes = bank_conflict_padded_stride(tile_k);
            InlineDequantStage::QuantizedInt8GroupFold {
                group_elems,
                code_multiplier,
                has_min_bias,
                s32_fold_in_registers,
                padded_row_stride_bytes,
            }
        }
        OperandView::ScalarDecoded(DType::F16 | DType::BF16)
            if matches!(
                recipe.placement(),
                DecodePlacement::SharedTile | DecodePlacement::ProducerWarp
            ) && recipe.mma().is_some() =>
        {
            let group_elems = recipe.format().elems_per_block().max(1);
            let has_min_bias = recipe
                .format()
                .planes()
                .is_some_and(|p| p.min_offset.is_some());
            let target_elem = mma.b;
            let elem_bytes = mma_elem_bytes_u32(target_elem);
            let padded_row_stride_bytes =
                align_up_u32(tile_k.saturating_mul(elem_bytes).saturating_add(16), 16);
            InlineDequantStage::SwarToSmem {
                target_mma_elem: target_elem,
                group_elems,
                has_min_bias,
                padded_row_stride_bytes,
            }
        }
        OperandView::ScalarDecoded(_) | OperandView::PackedLanes { .. } => InlineDequantStage::None,
    }
}

/// Physical SMEM staging layout variant selected by [`compute_operand_stage_smem_layout`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhysicalOperandSmemKind {
    /// Generic row-major interleaved operand tile (dense or quantized blocks).
    Interleaved,
    /// Resident row-major sequential code + contiguous scale planes (`Rows16` / `Rows32`).
    ResidentRows16,
    /// Resident `Mma16` FP4 fragment code + tiled scale factor superblocks.
    ResidentMma16,
}

/// Inputs for single-owner physical SMEM stage sizing shared verbatim between
/// `seismic-schedule` (`derive_tile_pipeline_spec_with_hints`) and
/// `seismic-codegen` (`PrefillOperandStage::new`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhysicalOperandSmemQuery {
    pub tile_rows: u32,
    pub smem_rows: u32,
    pub eff_tile_k: u32,
    pub k_substeps: u32,
    pub split_k_substeps_in_smem: bool,
    pub use_cp_async: bool,
    pub base_aligned_16b: bool,
    pub min_interleaved_bytes: u32,
    pub elems_per_block: u32,
    pub bytes_per_block: u32,
    pub resident: Option<ResidentRowGeometry>,
}

/// Exact single-owner physical SMEM stage layout computed by
/// [`compute_operand_stage_smem_layout`] and consumed identically by scheduler
/// pricing and codegen allocation (`Astra md6q9t #5`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhysicalOperandSmemLayout {
    pub kind: PhysicalOperandSmemKind,
    /// Primary (code/dense) stage bytes per pipeline stage (16B-aligned).
    pub code_stage_bytes: u32,
    /// Secondary (resident scale) stage bytes per pipeline stage (`0` for interleaved).
    pub scale_stage_bytes: u32,
    /// Effective padded row stride in bytes (`smem_sub_row_bytes * smem_k_substeps`
    /// for interleaved; `code_tile_bytes` for resident).
    pub row_stride_bytes: u32,
    /// Per-substep padded row stride in bytes (interleaved only).
    pub smem_sub_row_bytes: u32,
    /// Number of K substeps split in SMEM (`1` when not split).
    pub smem_k_substeps: u32,
    /// Code bytes per K-tile (`k_tile_bytes` for interleaved; `code_tile_bytes` for resident).
    pub code_tile_bytes: u32,
    /// Scale bytes per K-tile (`0` for interleaved).
    pub scale_tile_bytes: u32,
    /// For `ResidentMma16`: whether scale staging uses full-superblock `cp.async`.
    pub scale_use_cp_async: bool,
}

impl PhysicalOperandSmemLayout {
    /// Total SMEM bytes required per pipeline stage (`code_stage_bytes + scale_stage_bytes`).
    #[inline]
    pub const fn total_stage_bytes(&self) -> u32 {
        self.code_stage_bytes.saturating_add(self.scale_stage_bytes)
    }
}

/// Single-owner physical SMEM stage-sizing authority shared verbatim by
/// `seismic-schedule` and `seismic-codegen` (`PrefillOperandStage::new`).
///
/// Guarantees byte-for-byte parity on:
/// - Interleaved per-operand minimum (`min_interleaved_bytes`, e.g. `256 B` for
///   dense/interleaved `PrefillOperandStage` and `2048 B` for online E2M1 A quant),
/// - `ResidentRows16` code (`min 256 B`) + scale (`min 64 B`) staging,
/// - `ResidentMma16` `scale_use_cp_async` decision including `base_aligned_16b`.
pub fn compute_operand_stage_smem_layout(
    q: PhysicalOperandSmemQuery,
) -> Result<PhysicalOperandSmemLayout, String> {
    let k_substeps = q.k_substeps.max(1);
    if let Some(geom) = q.resident {
        match (geom.code_order, geom.scale_order) {
            (
                ResidentCodeOrder::RowMajorSequential,
                ResidentScaleOrder::RowMajorContiguous,
            ) => {
                let code_tile_bytes = k_substeps.saturating_mul(geom.code_bytes_per_block);
                let scale_tile_bytes = k_substeps.saturating_mul(geom.scale_bytes_per_block);
                let code_stage_bytes =
                    align_up_u32(q.smem_rows.saturating_mul(code_tile_bytes).max(256), 16);
                let scale_stage_bytes =
                    align_up_u32(q.smem_rows.saturating_mul(scale_tile_bytes).max(64), 16);
                return Ok(PhysicalOperandSmemLayout {
                    kind: PhysicalOperandSmemKind::ResidentRows16,
                    code_stage_bytes,
                    scale_stage_bytes,
                    row_stride_bytes: code_tile_bytes,
                    smem_sub_row_bytes: code_tile_bytes,
                    smem_k_substeps: 1,
                    code_tile_bytes,
                    scale_tile_bytes,
                    scale_use_cp_async: false,
                });
            }
            (
                ResidentCodeOrder::Mma16Fp4BFragment,
                ResidentScaleOrder::Mma16TileFactors { packets_per_sb },
            ) if q.tile_rows.is_multiple_of(16) => {
                let row_groups = u32::try_from(geom.row_groups)
                    .map_err(|_| "resident row_groups exceeds u32".to_string())?;
                let tile_rows_u32 = u32::try_from(geom.tile_rows)
                    .map_err(|_| "resident tile_rows exceeds u32".to_string())?;
                let cta_tiles16 = q.tile_rows / 16;
                let code_substep_bytes = tile_rows_u32.saturating_mul(geom.code_bytes_per_block);
                let code_tile_bytes = k_substeps.saturating_mul(code_substep_bytes);
                let sb_scale_bytes = 16u32.saturating_mul(packets_per_sb).saturating_mul(4);
                let scale_use_cp_async = q.use_cp_async
                    && q.base_aligned_16b
                    && row_groups.is_multiple_of(packets_per_sb)
                    && k_substeps <= packets_per_sb
                    && packets_per_sb.is_multiple_of(k_substeps)
                    && sb_scale_bytes.is_multiple_of(16)
                    && geom.tile_stride_bytes.is_multiple_of(16)
                    && geom.scale_plane_offset_in_tile.is_multiple_of(16);
                let scale_tile_bytes = if scale_use_cp_async {
                    sb_scale_bytes
                } else {
                    16u32.saturating_mul(k_substeps).saturating_mul(4)
                };
                let code_stage_bytes = align_up_u32(
                    cta_tiles16
                        .saturating_mul(code_tile_bytes)
                        .max(code_substep_bytes),
                    16,
                );
                let scale_stage_bytes =
                    align_up_u32(cta_tiles16.saturating_mul(scale_tile_bytes).max(64), 16);
                return Ok(PhysicalOperandSmemLayout {
                    kind: PhysicalOperandSmemKind::ResidentMma16,
                    code_stage_bytes,
                    scale_stage_bytes,
                    row_stride_bytes: code_tile_bytes,
                    smem_sub_row_bytes: code_tile_bytes,
                    smem_k_substeps: 1,
                    code_tile_bytes,
                    scale_tile_bytes,
                    scale_use_cp_async,
                });
            }
            _ => {}
        }
    }

    let elems_per_block = q.elems_per_block.max(1);
    let bytes_per_block = q.bytes_per_block.max(1);
    let k_tile_bytes_u64 = u64::from(q.eff_tile_k)
        .div_ceil(u64::from(elems_per_block))
        .saturating_mul(u64::from(bytes_per_block));
    let k_tile_bytes = u32::try_from(k_tile_bytes_u64).map_err(|_| {
        format!("physical operand k_tile_bytes ({k_tile_bytes_u64}) exceeds u32")
    })?;
    // Only split K substeps in SMEM when each substep's byte width is a whole
    // multiple of the 4-byte scalar copy width (`emit_tile_stage_copy_padded`
    // invariant); quantized blocks whose byte width is `2 mod 4` per substep
    // (e.g. `q6k@mma16` 212 B / 2 = 106 B, `q8g32s@mma16` 36 B / 2 = 18 B)
    // keep `smem_k_substeps = 1` so schedule and codegen stay 100% consistent.
    let smem_k_substeps = if q.split_k_substeps_in_smem
        && k_substeps > 1
        && k_tile_bytes.is_multiple_of(k_substeps.saturating_mul(4))
    {
        k_substeps
    } else {
        1
    };
    let sub_row_bytes = k_tile_bytes / smem_k_substeps;
    let smem_sub_row_bytes = bank_conflict_padded_stride(sub_row_bytes);
    let row_stride_bytes = smem_sub_row_bytes.saturating_mul(smem_k_substeps);
    let code_stage_bytes = align_up_u32(
        q.smem_rows
            .saturating_mul(row_stride_bytes)
            .max(q.min_interleaved_bytes),
        16,
    );
    Ok(PhysicalOperandSmemLayout {
        kind: PhysicalOperandSmemKind::Interleaved,
        code_stage_bytes,
        scale_stage_bytes: 0,
        row_stride_bytes,
        smem_sub_row_bytes,
        smem_k_substeps,
        code_tile_bytes: k_tile_bytes,
        scale_tile_bytes: 0,
        scale_use_cp_async: false,
    })
}

/// Single-owner SMEM placement builder shared by `TilePipelineSpec` derivation,
/// CTA SMEM reconciliation (`driver/mod.rs`), and lowering verification (S3.3,
/// Astra `mn79u8`).
///
/// Allocates aligned regions monotonically from `base_offset` (0 when scratch
/// and pipeline lifetimes are proved disjoint, or `align_up(scratch, 16)` when
/// concurrent) so double buffers, barriers, s32 staging, and epilogue staging
/// never drift between schedule reconciliation and codegen.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SmemPlacementBuilder {
    base_offset: u32,
    cursor: u32,
}

impl SmemPlacementBuilder {
    /// Start a new SMEM placement starting after `reserved_concurrent_bytes`
    /// (aligned up to 16 B).
    pub fn new(reserved_concurrent_bytes: u32) -> Self {
        let base = align_up_u32(reserved_concurrent_bytes, 16);
        Self {
            base_offset: base,
            cursor: base,
        }
    }

    /// Allocate `bytes` aligned to `align` (power of two >= 1), returning
    /// `Some(offset)` when `bytes > 0` or `None` when `bytes == 0`.
    pub fn alloc(&mut self, bytes: u32, align: u32) -> Option<u32> {
        if bytes == 0 {
            return None;
        }
        let off = align_up_u32(self.cursor, align.max(1));
        self.cursor = off.saturating_add(bytes);
        Some(off)
    }

    /// Align the current cursor up to `align`.
    pub fn align_to(&mut self, align: u32) {
        self.cursor = align_up_u32(self.cursor, align.max(1));
    }

    /// Ensure total bytes placed so far is at least `min_bytes`.
    pub fn ensure_min_total(&mut self, min_bytes: u32) {
        self.cursor = self.cursor.max(min_bytes);
    }

    /// Base offset where pipeline allocations began.
    pub const fn base_offset(&self) -> u32 {
        self.base_offset
    }

    /// Total CTA SMEM bytes reserved (including `base_offset`).
    pub const fn total_bytes(&self) -> u32 {
        self.cursor
    }

    /// Pipeline-only SMEM bytes placed above `base_offset`.
    pub const fn pipeline_bytes(&self) -> u32 {
        self.cursor.saturating_sub(self.base_offset)
    }
}

/// Result of single-owner CTA SMEM placement reconciling CTA scratch SMEM and
/// MMA `TilePipelineSpec` SMEM (S3.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CtaSmemPlacement {
    /// Total CTA SMEM bytes required (`max(scratch, pipeline)` iff lifetimes
    /// are strictly proved disjoint, otherwise `align_up(scratch, 16) + pipeline`).
    pub total_bytes: u32,
    /// Byte offset where pipeline SMEM begins (`0` when disjoint or
    /// `scratch == 0`, `align_up(scratch, 16)` when concurrent).
    pub pipeline_base_offset: u32,
    /// True iff scratch SMEM and pipeline SMEM lifetimes were proved disjoint.
    pub lifetimes_proved_disjoint: bool,
}

/// Prove whether CTA scratch SMEM and MMA `TilePipelineSpec` SMEM lifetimes in
/// `graph` are strictly disjoint.
///
/// Lifetimes are proved disjoint ONLY when:
/// 1. `scratch_smem_bytes == 0` or `pipeline_smem_bytes == 0`, OR
/// 2. `graph` has `> 1` nodes, the MMA `Contract` node has NO
///    `ValueResidency::Shared` inputs or outputs, its epilogue is NOT
///    `SharedStageFusedConsumer`, and NO `ValueResidency::Shared` edge spans
///    across any MMA `Contract` node's topological index.
///
/// Otherwise, lifetimes are concurrent (or unproven) and MUST be summed.
pub fn prove_scratch_and_pipeline_smem_disjoint(
    graph: &ScheduledGraph,
    scratch_smem_bytes: u32,
    tile_pipeline: Option<&TilePipelineSpec>,
) -> bool {
    let pipeline_bytes = tile_pipeline.map_or(0, |tp| tp.smem_layout.total_bytes);
    if scratch_smem_bytes == 0 || pipeline_bytes == 0 {
        return true;
    }
    if tile_pipeline.is_some_and(|tp| tp.epilogue == EpilogueFusionPolicy::SharedStageFusedConsumer)
    {
        return false;
    }
    if graph.nodes.len() <= 1 {
        // Single-node contraction kernel carrying non-zero scratch SMEM:
        // the scratch belongs to the contraction kernel itself -> concurrent!
        return false;
    }
    let contract_indices: Vec<usize> = graph
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(idx, n)| match &n.kind {
            ScheduledNodeKind::Contract { recipes, .. }
                if recipes.iter().any(|(_, r)| r.mma().is_some()) =>
            {
                Some(idx)
            }
            _ => None,
        })
        .collect();
    if contract_indices.is_empty() {
        return true;
    }
    // Any Shared output directly on a Contract node overlaps the pipeline.
    for &c_idx in &contract_indices {
        let node = &graph.nodes[c_idx];
        if node
            .outputs
            .iter()
            .any(|e| matches!(e.residency, ValueResidency::Shared { .. }))
        {
            return false;
        }
    }
    // Check every Shared edge in `graph`:
    // - If a Contract node is a consumer of a Shared edge, it overlaps the pipeline.
    // - If a Shared edge is produced before a Contract node and consumed after
    //   that Contract node (or has no recorded consumers, meaning live to exit),
    //   it spans across the contraction -> NOT disjoint!
    let mut saw_shared_edge = false;
    for (producer_idx, node) in graph.nodes.iter().enumerate() {
        for out in &node.outputs {
            if matches!(out.residency, ValueResidency::Shared { .. }) {
                saw_shared_edge = true;
                if out.consumers.is_empty() {
                    if contract_indices.iter().any(|&c_idx| producer_idx <= c_idx) {
                        return false;
                    }
                }
                for &consumer_idx in &out.consumers {
                    if contract_indices.contains(&consumer_idx) {
                        return false;
                    }
                    if contract_indices
                        .iter()
                        .any(|&c_idx| producer_idx < c_idx && c_idx < consumer_idx)
                    {
                        return false;
                    }
                }
            }
        }
    }
    // Require that non-contract nodes actually own the scratch via Shared
    // edges (if no Shared edges exist at all in the graph, the scratch_smem_bytes
    // came from an untracked source such as coop reduction or local scratch
    // whose lifetime cannot be proved disjoint from the contraction!).
    saw_shared_edge
}

/// Single-owner CTA SMEM reconciliation combining scratch SMEM and
/// `TilePipelineSpec` SMEM (S3.3).
pub fn reconcile_cta_smem_placement(
    graph: &ScheduledGraph,
    scratch_smem_bytes: u32,
    tile_pipeline: Option<&TilePipelineSpec>,
    max_smem_bytes_per_cta: u32,
) -> Result<CtaSmemPlacement, String> {
    let pipeline_bytes = tile_pipeline.map_or(0, |tp| tp.smem_layout.total_bytes);
    let disjoint = prove_scratch_and_pipeline_smem_disjoint(graph, scratch_smem_bytes, tile_pipeline);
    let (total_bytes, pipeline_base_offset) = if disjoint {
        (scratch_smem_bytes.max(pipeline_bytes), 0)
    } else {
        let base = align_up_u32(scratch_smem_bytes, 16);
        (base.saturating_add(pipeline_bytes), base)
    };
    if total_bytes > max_smem_bytes_per_cta {
        return Err(format!(
            "CTA SMEM placement requires {total_bytes} B (scratch={scratch_smem_bytes} B, pipeline={pipeline_bytes} B, disjoint={disjoint}), exceeding max_smem_bytes_per_cta={max_smem_bytes_per_cta} B"
        ));
    }
    Ok(CtaSmemPlacement {
        total_bytes,
        pipeline_base_offset,
        lifetimes_proved_disjoint: disjoint,
    })
}

/// Operand/budget hints passed from `push_scheduled_kernel` into
/// [`derive_tile_pipeline_spec_with_hints`] so `DirectDeviceTensor` admission,
/// `SmemPipelineLayout`, `MmaContractMap`, and subgroup counts share a single authority.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PipelineOperandHints {
    pub static_k: Option<u32>,
    pub a_is_pitched: bool,
    pub a_is_system_coherent: bool,
    pub a_base_unaligned_16b: bool,
    pub b_is_pitched: bool,
    pub b_is_system_coherent: bool,
    pub b_base_unaligned_16b: bool,
    pub required_subgroup_size: Option<u32>,
    /// Concurrent CTA scratch SMEM bytes that CANNOT overlap the pipeline SMEM
    /// (0 when scratch lifetimes are proved disjoint from the contraction).
    pub concurrent_scratch_smem_bytes: u32,
    /// Single-owner logical `(M, N, K)` iteration map and per-operand physical
    /// view metadata committed onto `TilePipelineSpec` (S3.2).
    pub contract_map: Option<MmaContractMap>,
    /// `true` iff the `Contract` node carries an absorbed pointwise tile epilogue
    /// `Stmt::Store` (`scale_rows`, `bias_add`, `post_norm_residual`, `silu_mul`)
    /// requiring a CTA SMEM epilogue staging tile.
    pub has_absorbed_epilogue: bool,
}

fn find_for_stmt_by_id<'a>(
    block: &'a seismic_loop_ir::Block,
    target: seismic_loop_ir::StmtId,
) -> Option<&'a seismic_loop_ir::Stmt> {
    for (sid, stmt) in &block.stmts {
        if *sid == target {
            return Some(stmt);
        }
        match stmt {
            seismic_loop_ir::Stmt::For { body, .. } => {
                if let Some(found) = find_for_stmt_by_id(body, target) {
                    return Some(found);
                }
            }
            seismic_loop_ir::Stmt::While {
                cond_block, body, ..
            } => {
                if let Some(found) = find_for_stmt_by_id(cond_block, target)
                    .or_else(|| find_for_stmt_by_id(body, target))
                {
                    return Some(found);
                }
            }
            seismic_loop_ir::Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if let Some(found) = find_for_stmt_by_id(then_block, target)
                    .or_else(|| find_for_stmt_by_id(else_block, target))
                {
                    return Some(found);
                }
            }
            _ => {}
        }
    }
    None
}

/// Derive the single-owner [`MmaContractMap`] from `(program, graph)` (S3.2).
pub(crate) fn derive_mma_contract_map(
    program: &seismic_loop_ir::LoopProgram,
    graph: &ScheduledGraph,
) -> Option<MmaContractMap> {
    let contract_node = graph.nodes.iter().find(|n| {
        matches!(
            &n.kind,
            ScheduledNodeKind::Contract { recipes, .. }
                if recipes.iter().any(|(_, r)| r.mma().is_some())
        )
    })?;
    let ScheduledNodeKind::Contract { stmts, recipes, .. } = &contract_node.kind else {
        return None;
    };
    let a_tensor = recipes.first().map(|(tid, _)| *tid)?;
    let b_tensor = recipes.get(1).map(|(tid, _)| *tid)?;

    let mut k_start = seismic_loop_ir::SymExpr::Const(0);
    let mut k_step = seismic_loop_ir::SymExpr::Const(1);
    let mut source_k_end: Option<seismic_loop_ir::SymExpr> = None;
    for sid in stmts {
        if let Some(seismic_loop_ir::Stmt::For {
            start,
            end,
            step,
            carries,
            ..
        }) = find_for_stmt_by_id(&program.body, *sid)
        {
            if !carries.is_empty() && source_k_end.is_none() {
                k_start = start.simplify();
                k_step = step.simplify();
                source_k_end = Some(end.simplify());
            }
        }
    }

    let tensor_exts = |t: seismic_loop_ir::TensorId| -> Option<&[seismic_loop_ir::SymExpr]> {
        program
            .tensors
            .iter()
            .find(|d| d.id == t)
            .map(|d| d.view.extents.as_slice())
    };
    let row_ext = |t: seismic_loop_ir::TensorId| -> Option<seismic_loop_ir::SymExpr> {
        let e = tensor_exts(t)?;
        (e.len() >= 2).then(|| e[e.len() - 2].simplify())
    };
    let col_ext = |t: seismic_loop_ir::TensorId| -> Option<seismic_loop_ir::SymExpr> {
        let e = tensor_exts(t)?;
        (e.len() >= 2).then(|| e[e.len() - 1].simplify())
    };

    let a_exts = tensor_exts(a_tensor);
    let b_exts = tensor_exts(b_tensor);
    let a_is_reshaped_rank3 =
        a_exts.is_some_and(|e| e.len() == 3) && b_exts.is_some_and(|e| e.len() == 2);

    let out_tensors: Vec<seismic_loop_ir::TensorId> = contract_node
        .outputs
        .iter()
        .filter_map(|edge| match edge.residency {
            ValueResidency::Global(t) => Some(t),
            _ => None,
        })
        .collect();

    let mut c_m: Option<seismic_loop_ir::SymExpr> = None;
    let mut c_n: Option<seismic_loop_ir::SymExpr> = None;
    for &out_t in &out_tensors {
        if let Some(ext) = row_ext(out_t) {
            if let Some(ref prev) = c_m {
                if *prev != ext {
                    return None;
                }
            } else {
                c_m = Some(ext);
            }
        }
        if let Some(ext) = col_ext(out_t) {
            if let Some(ref prev) = c_n {
                if *prev != ext {
                    return None;
                }
            } else {
                c_n = Some(ext);
            }
        }
    }

    let a_physical_m = if a_is_reshaped_rank3 {
        a_exts.and_then(|e| e.first().map(|s| s.simplify()))
    } else {
        row_ext(a_tensor)
    };
    let a_physical_k = if a_is_reshaped_rank3 {
        None
    } else {
        col_ext(a_tensor)
    };
    let b_physical_n_axis = b_exts.and_then(|e| (e.len() >= 2).then_some(e.len() - 2));
    let b_physical_n = row_ext(b_tensor);
    let b_physical_k = col_ext(b_tensor);

    let logical_m = c_m.or_else(|| a_physical_m.clone())?;
    let logical_n = c_n.or_else(|| b_physical_n.clone())?;
    let logical_k = a_physical_k
        .clone()
        .or_else(|| b_physical_k.clone())
        .or(source_k_end)?;

    Some(MmaContractMap {
        logical_m,
        logical_n,
        logical_k,
        k_start,
        k_step,
        a_tensor,
        a_physical_m,
        a_physical_k,
        a_is_reshaped_rank3,
        b_tensor,
        b_physical_n,
        b_physical_n_axis,
        b_physical_k,
    })
}

impl PipelineOperandHints {
    /// Single-owner derivation of [`PipelineOperandHints`] from `(program, graph, required_subgroup_size)`.
    pub(crate) fn from_graph(
        program: &seismic_loop_ir::LoopProgram,
        graph: &ScheduledGraph,
        required_subgroup_size: Option<u32>,
    ) -> Self {
        let contract_ab = graph.nodes.iter().find_map(|n| match &n.kind {
            ScheduledNodeKind::Contract { recipes, .. }
                if recipes.iter().any(|(_, r)| r.mma().is_some()) =>
            {
                let a = recipes.first().map(|(tid, _)| *tid);
                let b = recipes.get(1).map(|(tid, _)| *tid);
                Some((a, b))
            }
            _ => None,
        });
        let (a_tid, b_tid) = contract_ab.unwrap_or((None, None));
        let a_decl = a_tid.and_then(|tid| program.tensors.iter().find(|t| t.id == tid));
        let b_decl = b_tid.and_then(|tid| program.tensors.iter().find(|t| t.id == tid));
        let static_k = a_decl.and_then(|d| {
            d.view.extents.last().and_then(|e| match e.simplify() {
                seismic_loop_ir::SymExpr::Const(v) if v > 0 => u32::try_from(v).ok(),
                _ => None,
            })
        });
        let is_tensor_pitched = |decl: Option<&seismic_loop_ir::TensorDecl>| -> bool {
            match decl {
                None => true,
                Some(d) => {
                    let exts = &d.view.extents;
                    let strides = &d.view.strides;
                    if strides.is_empty() {
                        false
                    } else if strides.len() == 2 && exts.len() == 2 {
                        !(strides[1].simplify() == seismic_loop_ir::SymExpr::Const(1)
                            && strides[0].simplify() == exts[1].simplify())
                    } else if strides.len() == 3 && exts.len() == 3 {
                        let s0 = strides[0].simplify();
                        let prod_a = seismic_loop_ir::SymExpr::Mul(
                            Box::new(exts[1].clone()),
                            Box::new(exts[2].clone()),
                        )
                        .simplify();
                        let prod_b = seismic_loop_ir::SymExpr::Mul(
                            Box::new(exts[2].clone()),
                            Box::new(exts[1].clone()),
                        )
                        .simplify();
                        !(strides[2].simplify() == seismic_loop_ir::SymExpr::Const(1)
                            && strides[1].simplify() == exts[2].simplify()
                            && (s0 == prod_a || s0 == prod_b))
                    } else {
                        true
                    }
                }
            }
        };
        let coherent_storages: std::collections::HashSet<seismic_loop_ir::StorageId> = program
            .tensors
            .iter()
            .filter(|d| {
                d.view.slab.is_some()
                    || matches!(
                        d.view.access,
                        seismic_loop_ir::StorageAccess::HostRead
                            | seismic_loop_ir::StorageAccess::HostWrite
                            | seismic_loop_ir::StorageAccess::Awaited
                            | seismic_loop_ir::StorageAccess::Slab { .. }
                    )
            })
            .map(|d| d.view.storage)
            .collect();
        let is_tensor_coherent = |decl: Option<&seismic_loop_ir::TensorDecl>| -> bool {
            decl.is_some_and(|d| coherent_storages.contains(&d.view.storage))
        };
        let is_tensor_base_unaligned_16b = |decl: Option<&seismic_loop_ir::TensorDecl>| -> bool {
            fn sym_div_16(expr: &seismic_loop_ir::SymExpr) -> bool {
                match expr.simplify() {
                    seismic_loop_ir::SymExpr::Const(v) => v % 16 == 0,
                    seismic_loop_ir::SymExpr::Add(a, b) | seismic_loop_ir::SymExpr::Sub(a, b) => {
                        sym_div_16(&a) && sym_div_16(&b)
                    }
                    seismic_loop_ir::SymExpr::Mul(a, b) => sym_div_16(&a) || sym_div_16(&b),
                    _ => false,
                }
            }
            decl.is_some_and(|d| !sym_div_16(&d.view.byte_offset))
        };
        let has_absorbed_epilogue = graph.nodes.iter().any(|n| match &n.kind {
            ScheduledNodeKind::Contract { stmts, recipes, .. }
                if recipes.iter().any(|(_, r)| r.mma().is_some()) && stmts.len() > 1 =>
            {
                stmts.iter().any(|&sid| {
                    matches!(
                        find_for_stmt_by_id(&program.body, sid),
                        Some(seismic_loop_ir::Stmt::Store { value, .. })
                            if !matches!(value, seismic_loop_ir::PureExpr::Val(_))
                    )
                })
            }
            _ => false,
        });
        Self {
            static_k,
            a_is_pitched: is_tensor_pitched(a_decl),
            a_is_system_coherent: is_tensor_coherent(a_decl),
            a_base_unaligned_16b: is_tensor_base_unaligned_16b(a_decl),
            b_is_pitched: is_tensor_pitched(b_decl),
            b_is_system_coherent: is_tensor_coherent(b_decl),
            b_base_unaligned_16b: is_tensor_base_unaligned_16b(b_decl),
            required_subgroup_size,
            concurrent_scratch_smem_bytes: 0,
            contract_map: derive_mma_contract_map(program, graph),
            has_absorbed_epilogue,
        }
    }
}

/// Exact register residency (`c_reg`) for a [`TilePipelineSpec`] on `target`.
/// Returns `None` if per-thread or per-SM register limits are violated.
fn tile_pipeline_register_ctas_per_sm(
    spec: &TilePipelineSpec,
    subgroup_size: u32,
    target: &TargetContext,
) -> Option<u32> {
    let sg = subgroup_size.max(1);
    let a_elem_bytes = mma_elem_bytes_u32(spec.mma.a);
    let b_elem_bytes = mma_elem_bytes_u32(spec.mma.b);
    if spec.cpu_reg_tile.is_some() {
        // CPU tiled SIMD holds one `(mma.m, mma.n)` microkernel register tile
        // live at a time while looping over `(tile_m, tile_n)` in cache.
        let ok = crate::planner::mma_tile_fits_regs(
            spec.mma.m,
            spec.mma.n,
            1,
            1,
            spec.mma,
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
                    // Exact disjoint-phase K-loop live register budget:
                    // - Phase 1 (staging): `group_elems` F32 activation window +
                    // - Phase 1 (2-pass streaming A quantization + SMEM write): O(1)
                    //   bounded loop state (`16` regs, or `20` with `has_min_bias`
                    //   row_sum), matching `emit_quantized_int8_group_fold_pipeline`.
                    // - Phase 2 (MMA+fold): 1 per-warp S32 fragment (`regs_per_frag`)
                    //   + A/B MMA fragments (added by `mma_tile_regs_per_thread`).
                    // Both phases overlap with `reg_f32_accs` (`acc_copies = 1`) when
                    // `s32_fold_in_registers == true`, or `0` when F32 accs live in SMEM.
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
                spec.mma,
                sg,
                a_elem_bytes,
                b_elem_bytes,
                acc_copies,
                extra_operand_regs,
                target,
            );
            if regs > target.max_regs_per_thread {
                return None;
            }
            let cta_threads = warps_m.max(1).saturating_mul(warps_n.max(1)).saturating_mul(sg);
            let c_reg = target.max_regs_per_sm / regs.saturating_mul(cta_threads).max(1);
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
            let max_consumer_regs = target.max_regs_per_thread.min(consumer_regs);
            let regs = crate::planner::mma_tile_regs_per_thread(
                spec.tile_m,
                spec.tile_n,
                warps_m,
                warps_n,
                spec.mma,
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
            let consumer_threads = warps_m.max(1).saturating_mul(warps_n.max(1)).saturating_mul(sg);
            let total_cta_regs = producer_total_regs
                .saturating_add(regs.saturating_mul(consumer_threads));
            let c_reg = target.max_regs_per_sm / total_cta_regs.max(1);
            (c_reg >= 1).then_some(c_reg)
        }
    }
}

/// Single-owner register-feasibility gate for every [`TilePipelineSpec`]
/// produced by [`derive_tile_pipeline_spec_with_hints`] (`mwwpbu #3`).
///
/// Delegates directly to [`tile_pipeline_register_ctas_per_sm`] so per-thread
/// register limits, multi-pass N operand footprints, and SM occupancy limits
/// share one exact formula across all pipeline paths (NAX direct, NAX SWAR-B,
/// TMA ProducerConsumer, CPU SIMD, and Uniform SMEM-staged).
fn validate_tile_pipeline_register_fit(
    spec: TilePipelineSpec,
    subgroup_size: u32,
    target: &TargetContext,
) -> Option<TilePipelineSpec> {
    tile_pipeline_register_ctas_per_sm(&spec, subgroup_size, target).map(|_| spec)
}

/// Unified pure-physics ranking key for a feasible `(block_threads, TilePipelineSpec)`
/// candidate across all backends (`CUDA`, `Metal`, `Vulkan`, `CPU`).
///
/// Higher keys are strictly better:
/// 1. Lowest physical I/O bytes per useful multiply (honestly pricing `DirectDeviceTensor`
///    1× read vs SMEM 2× write+read, `QuantizedInt8GroupFold` scale traffic, and
///    `s32_fold_in_registers = false` 16 B/elem SMEM accumulator round-trip).
/// 2. Higher async transport tier (`TmaBulk2D` / `DirectDeviceTensor` > `CpAsync16` > `Vector16Copy`).
/// 3. Deeper pipeline overlap (`stage_count`).
/// 4. Higher active MMA warp occupancy per SM (`c_active * active_mma_warps`).
/// 5. Fewest idle/wasted warps in the CTA (`w_cta - active_mma_warps`).
/// 6. Higher concurrent CTAs/SM (`c_active`) for inter-CTA latency hiding.
/// Derive the dense `DType` of a tensor declaration, or `None` for non-dense tensors.
pub(crate) fn dense_tensor_dtype(
    decl: &seismic_loop_ir::TensorDecl,
) -> Option<seismic_lang::types::DType> {
    match seismic_lang::registry::representation_info(decl.view.repr).kind {
        seismic_lang::registry::RepresentationKind::Dense(dt) => Some(dt),
        _ => None,
    }
}

/// Derive the source A operand element byte width for the first MMA `Contract`
/// node in `graph` (`2` for `F16`/`BF16`, `4` for `F32`).
pub(crate) fn contract_a_src_elem_bytes(
    program: &seismic_loop_ir::LoopProgram,
    graph: &ScheduledGraph,
) -> Option<u32> {
    let a_tid = graph.nodes.iter().find_map(|n| match &n.kind {
        ScheduledNodeKind::Contract { recipes, .. }
            if recipes.iter().any(|(_, r)| r.mma().is_some()) =>
        {
            recipes.first().map(|(tid, _)| *tid)
        }
        _ => None,
    })?;
    let a_decl = program.tensors.iter().find(|t| t.id == a_tid)?;
    dense_tensor_dtype(a_decl).and_then(crate::planner::dense_dtype_elem_bytes)
}

pub(crate) use crate::planner::uses_single_pass_subwarp_a_quant;

#[allow(clippy::too_many_arguments)]
pub(crate) fn score_tile_pipeline_candidate(
    spec: &TilePipelineSpec,
    block_threads: u32,
    subgroup_size: u32,
    a_src_elem_bytes: Option<u32>,
    prequant_a_hoisted: bool,
    target: &TargetContext,
    physics: &TargetPhysics,
) -> Option<(std::cmp::Reverse<u64>, u8, u8, u32, std::cmp::Reverse<u32>, u32)> {
    let sg = subgroup_size.max(1);
    let c_reg = tile_pipeline_register_ctas_per_sm(spec, sg, target)?;
    let s8_fold = match spec.b_dequant {
        InlineDequantStage::QuantizedInt8GroupFold {
            group_elems,
            has_min_bias,
            s32_fold_in_registers,
            ..
        } => Some(crate::planner::S8FoldTrafficParams {
            useful_k: group_elems.min(spec.tile_k).max(1),
            single_pass_subwarp_a: uses_single_pass_subwarp_a_quant(
                group_elems,
                sg,
                block_threads,
            ),
            has_min_bias,
            s32_fold_in_registers,
            prequant_a_hoisted,
        }),
        _ => None,
    };
    let io_per_mul_x1024 = crate::planner::mma_tile_io_per_mul_x1024(
        crate::planner::MmaTileTrafficParams {
            tile_m: spec.tile_m,
            tile_n: spec.tile_n,
            tile_k: spec.tile_k,
            a_smem_bytes: mma_elem_bytes_u32(spec.mma.a),
            b_smem_bytes: mma_elem_bytes_u32(spec.mma.b),
            a_src_elem_bytes,
            b_src_elem_bytes: None,
            a_direct_load: matches!(spec.a_load, TileAsyncLoadKind::DirectDeviceTensor { .. }),
            b_direct_load: matches!(spec.b_load, TileAsyncLoadKind::DirectDeviceTensor { .. }),
            b_is_dense: matches!(spec.b_dequant, InlineDequantStage::None),
            s8_fold,
        },
    );

    let load_tier = |load: &TileAsyncLoadKind| -> u8 {
        match load {
            TileAsyncLoadKind::TmaBulk2D { .. }
            | TileAsyncLoadKind::DirectDeviceTensor { .. } => 2,
            TileAsyncLoadKind::CpAsync16 { .. } => 1,
            TileAsyncLoadKind::Vector16Copy { .. } => 0,
        }
    };
    let async_tier = load_tier(&spec.a_load).max(load_tier(&spec.b_load));

    let w_cta = (block_threads / sg).max(1);
    let c_smem = if spec.smem_layout.total_bytes > 0 {
        target.max_smem_bytes_per_sm / spec.smem_layout.total_bytes
    } else {
        target.max_ctas_per_sm
    };
    let c_warp = physics.max_warps_per_sm.max(1) / w_cta;
    let c_active = target
        .max_ctas_per_sm
        .min(c_reg)
        .min(c_smem)
        .min(c_warp)
        .max(1);

    let m_slices = spec.tile_m.div_ceil(spec.mma.m.max(1));
    let n_slices = spec.tile_n.div_ceil(spec.mma.n.max(1));
    let active_mma_warps = match spec.warp_split {
        WarpRoleSplit::Uniform { warps_m, warps_n } => warps_m
            .min(m_slices)
            .saturating_mul(warps_n.min(n_slices))
            .max(1),
        WarpRoleSplit::ProducerConsumer {
            producer_warps,
            warps_m,
            warps_n,
            ..
        } => producer_warps.saturating_add(
            warps_m
                .min(m_slices)
                .saturating_mul(warps_n.min(n_slices))
                .max(1),
        ),
    };
    let wasted_warps = w_cta.saturating_sub(active_mma_warps);
    let active_mma_warps_per_sm = c_active.saturating_mul(active_mma_warps);

    Some((
        std::cmp::Reverse(io_per_mul_x1024),
        async_tier,
        spec.stage_count,
        active_mma_warps_per_sm,
        std::cmp::Reverse(wasted_warps),
        c_active,
    ))
}

/// Derive the single-owner [`TilePipelineSpec`] for a [`ScheduledGraph`] containing
/// a hardware-realized [`ScheduledNodeKind::Contract`] node with an MMA specification.
///
/// Strictly derived from `ExecutableOperandRecipe` + `TargetContext` +
/// `TargetCapabilities` + `TargetPhysics` (zero SKU string matching).
pub fn derive_tile_pipeline_spec(
    graph: &ScheduledGraph,
    block: [u32; 3],
    target: &TargetContext,
    caps: TargetCapabilities,
    physics: &TargetPhysics,
) -> Option<TilePipelineSpec> {
    derive_tile_pipeline_spec_with_hints(
        graph,
        block,
        target,
        caps,
        physics,
        PipelineOperandHints::default(),
    )
}

/// Internal entry point for [`derive_tile_pipeline_spec`] that receives
/// [`PipelineOperandHints`] (static `K`, `A`/`B` pitch & coherence, and
/// `budget.required_subgroup_size`).
pub(crate) fn derive_tile_pipeline_spec_with_hints(
    graph: &ScheduledGraph,
    block: [u32; 3],
    target: &TargetContext,
    caps: TargetCapabilities,
    physics: &TargetPhysics,
    hints: PipelineOperandHints,
) -> Option<TilePipelineSpec> {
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
        smem_swizzle,
        ..
    } = &contract_node.kind
    else {
        return None;
    };

    let mma = recipes.iter().find_map(|(_, r)| r.mma())?;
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
    let subgroup_size = hints
        .required_subgroup_size
        .unwrap_or(target.supported_subgroup_sizes[0])
        .max(1);
    let total_warps = (block_threads / subgroup_size).max(1);

    let a_recipe = recipes.first().map(|(_, r)| r);
    let b_recipe = recipes.get(1).or_else(|| recipes.first()).map(|(_, r)| r);

    let a_dequant = a_recipe
        .map(|r| derive_operand_dequant_stage(r, mma, eff_tile_k, caps.backend))
        .unwrap_or(InlineDequantStage::None);
    let b_dequant = b_recipe
        .map(|r| derive_operand_dequant_stage(r, mma, eff_tile_k, caps.backend))
        .unwrap_or(InlineDequantStage::None);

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
            // Minimize wasted warps first, then per-warp accumulator count `mp * np`
            // (so warp partitioning never inflates per-thread register pressure above
            // the planner's budget), then total A+B fragment passes `mp + np`.
            let score = (wasted, mp.saturating_mul(np), mp.saturating_add(np));
            if score < best_score {
                best_score = score;
                best_wm = wm;
                best_wn = wn;
            }
        }
        (best_wm, best_wn)
    };

    let contract_map = hints.contract_map;
    let effective_smem_budget = target
        .max_smem_bytes_per_cta
        .saturating_sub(align_up_u32(hints.concurrent_scratch_smem_bytes, 16));
    let mut target_for_pipeline = target.clone();
    target_for_pipeline.max_smem_bytes_per_cta = effective_smem_budget;
    let target = &target_for_pipeline;

    let has_shared_output = contract_node
        .outputs
        .iter()
        .any(|o| matches!(o.residency, ValueResidency::Shared { .. }));
    let has_absorbed_epilogue = hints.has_absorbed_epilogue;
    let fused_epilogue_bytes = if has_shared_output || has_absorbed_epilogue {
        align_up_u32(eff_tile_m.saturating_mul(eff_tile_n).saturating_mul(4), 16)
    } else {
        0
    };
    let epilogue = if has_shared_output {
        EpilogueFusionPolicy::SharedStageFusedConsumer
    } else if mma.block_scaled || has_absorbed_epilogue {
        EpilogueFusionPolicy::RowScaledStoreMasked
    } else {
        EpilogueFusionPolicy::DirectStoreMasked
    };

    // 1. Metal 4.0 NAX direct device tensor fast path:
    //    - Dense F16/BF16: A = DirectDevice, B = DirectDevice (zero operand TG-SRAM;
    //      epilogue_stage_bytes still accounted when `has_shared_output`).
    //    - Quantized prefill: A = DirectDevice (ONLY when K is statically proven a
    //      multiple of `eff_tile_k`, A is statically unpitched, and A is DeviceLocal),
    //      B = DequantToSmem (SwarToSmem)! Otherwise fall through to Section 4 so
    //      `SmemPipelineLayout` reserves A's staging tile upfront (single owner).
    if let BackendTarget::Metal {
        gpu_family,
        has_nax_int8,
        ..
    } = caps.backend
    {
        let is_nax = (gpu_family >= 10 || has_nax_int8) && mma.m >= 32;
        // Both dense A+B and quantized-B DirectDevice NAX paths require a
        // full-fragment static K alignment proof (`K % eff_tile_k == 0`) so
        // `DeviceTensorTile` never reads past column K into adjacent rows or
        // beyond the allocation (`m4b6tb` / `mfk85w #2`).
        let k_proven_eff_tile_k = hints.static_k.is_some_and(|k| k.is_multiple_of(eff_tile_k));
        let a_can_direct =
            !hints.a_is_system_coherent && !hints.a_is_pitched && k_proven_eff_tile_k;
        let b_can_direct =
            !hints.b_is_system_coherent && !hints.b_is_pitched && k_proven_eff_tile_k;
        let a_can_dense_direct = a_can_direct;
        let a_can_dequant_direct = a_can_direct;
        let dense_matches_mma = |recipe: Option<&ExecutableOperandRecipe>, elem: MmaElem| {
            recipe.is_none_or(|r| match (r.format().kind(), elem) {
                (
                    seismic_lang::registry::RepresentationKind::Dense(
                        seismic_lang::types::DType::F16,
                    ),
                    MmaElem::F16,
                )
                | (
                    seismic_lang::registry::RepresentationKind::Dense(
                        seismic_lang::types::DType::BF16,
                    ),
                    MmaElem::BF16,
                )
                | (
                    seismic_lang::registry::RepresentationKind::Dense(
                        seismic_lang::types::DType::F32,
                    ),
                    MmaElem::F32,
                ) => true,
                _ => false,
            })
        };
        let a_matches_mma_dtype = dense_matches_mma(a_recipe, mma.a);
        let b_matches_mma_dtype = dense_matches_mma(b_recipe, mma.b);
        if is_nax
            && a_can_dense_direct
            && b_can_direct
            && a_matches_mma_dtype
            && b_matches_mma_dtype
            && a_dequant == InlineDequantStage::None
            && b_dequant == InlineDequantStage::None
            && fused_epilogue_bytes <= target.max_smem_bytes_per_cta
        {
            let (warps_m, warps_n) = choose_warp_grid(total_warps);
            let overlap = derive_pipeline_overlap_plan(
                PipelineOverlapQuery {
                    tile_m: eff_tile_m,
                    tile_n: eff_tile_n,
                    tile_k: eff_tile_k,
                    tile_global_bytes: 0,
                    stage_smem_bytes: 0,
                    fixed_smem_bytes: fused_epilogue_bytes,
                    ctas_per_sm_target: 1,
                    mode: PipelineStageMode::DirectDevice,
                },
                target,
                physics,
            );
            return validate_tile_pipeline_register_fit(
                TilePipelineSpec {
                    mma,
                    tile_m: eff_tile_m,
                    tile_n: eff_tile_n,
                    tile_k: eff_tile_k,
                    k_substeps,
                    stage_count: overlap.stage_count.max(1),
                    register_buffered_copy: overlap.register_buffered_copy,
                    a_load: TileAsyncLoadKind::DirectDeviceTensor {
                        access_mode: AccessMode::Default,
                    },
                    b_load: TileAsyncLoadKind::DirectDeviceTensor {
                        access_mode: AccessMode::Default,
                    },
                    a_dequant,
                    b_dequant,
                    warp_split: WarpRoleSplit::Uniform { warps_m, warps_n },
                    cta_swizzle: CtaSwizzlePolicy::None,
                    smem_layout: SmemPipelineLayout {
                        total_bytes: fused_epilogue_bytes,
                        epilogue_stage_offset: (fused_epilogue_bytes > 0).then_some(0),
                        epilogue_stage_bytes: fused_epilogue_bytes,
                        ..SmemPipelineLayout::default()
                    },
                    epilogue,
                    cpu_reg_tile: None,
                    contract_map: contract_map.clone(),
                },
                subgroup_size,
                target,
            );
        }
        if is_nax
            && a_can_dequant_direct
            && a_matches_mma_dtype
            && a_dequant == InlineDequantStage::None
        {
            if let InlineDequantStage::SwarToSmem {
                padded_row_stride_bytes,
                ..
            } = b_dequant
            {
                let b_stage_bytes = align_up_u32(
                    eff_tile_n.saturating_mul(padded_row_stride_bytes),
                    16,
                );
                // Derive the single-authority B stage count via Little's Law:
                // double-buffer B (2 stages -> 1 barrier / K-tile) when 2 B stages
                // PLUS any fused epilogue fit within `max_smem_bytes_per_cta`,
                // otherwise commit 1 B stage + epilogue.
                let overlap = derive_pipeline_overlap_plan(
                    PipelineOverlapQuery {
                        tile_m: eff_tile_m,
                        tile_n: eff_tile_n,
                        tile_k: eff_tile_k,
                        tile_global_bytes: b_stage_bytes,
                        stage_smem_bytes: b_stage_bytes,
                        fixed_smem_bytes: fused_epilogue_bytes,
                        ctas_per_sm_target: 1,
                        mode: PipelineStageMode::SyncSmem {
                            register_buffer_eligible: false,
                        },
                    },
                    target,
                    physics,
                );
                let stage_count = overlap.stage_count;
                let mut smem = SmemPlacementBuilder::new(0);
                let b_code_offset = smem
                    .alloc(b_stage_bytes.saturating_mul(u32::from(stage_count)), 16)
                    .unwrap_or(0);
                let epilogue_stage_offset = smem.alloc(fused_epilogue_bytes, 16);
                let total_bytes = smem.total_bytes();
                if stage_count > 0 && total_bytes <= target.max_smem_bytes_per_cta {
                    let (warps_m, warps_n) = choose_warp_grid(total_warps);
                    return validate_tile_pipeline_register_fit(
                        TilePipelineSpec {
                            mma,
                            tile_m: eff_tile_m,
                            tile_n: eff_tile_n,
                            tile_k: eff_tile_k,
                            k_substeps,
                            stage_count,
                            register_buffered_copy: overlap.register_buffered_copy,
                            a_load: TileAsyncLoadKind::DirectDeviceTensor {
                                access_mode: AccessMode::Default,
                            },
                            b_load: TileAsyncLoadKind::Vector16Copy {
                                stage_bytes: b_stage_bytes,
                                padded_row_stride_bytes,
                                access_mode: AccessMode::from_streaming(*streaming_loads),
                            },
                            a_dequant,
                            b_dequant,
                            warp_split: WarpRoleSplit::Uniform { warps_m, warps_n },
                            cta_swizzle: CtaSwizzlePolicy::None,
                            smem_layout: SmemPipelineLayout {
                                total_bytes,
                                a_code_offset: 0,
                                a_code_stage_bytes: 0,
                                a_scale_offset: None,
                                a_scale_stage_bytes: 0,
                                b_code_offset,
                                b_code_stage_bytes: b_stage_bytes,
                                b_scale_offset: None,
                                b_scale_stage_bytes: 0,
                                mbar_full_offset: None,
                                mbar_empty_offset: None,
                                s32_stage_offset: None,
                                s32_stage_bytes: 0,
                                epilogue_stage_offset,
                                epilogue_stage_bytes: fused_epilogue_bytes,
                                a_swizzle: None,
                                b_swizzle: smem_swizzle.clone(),
                            },
                            epilogue,
                            cpu_reg_tile: None,
                            contract_map: contract_map.clone(),
                        },
                        subgroup_size,
                        target,
                    );
                }
            }
        }
    }

    // 2. SM120+ TMA 1-CTA warp-specialized block-scaled NVFP4 pipeline.
    if let BackendTarget::Cuda { sm_arch, .. } = caps.backend {
        let a_resident = a_recipe
            .and_then(|r| r.format().resident_row_geometry(u64::from(eff_tile_k)).ok());
        let b_resident = b_recipe
            .and_then(|r| r.format().resident_row_geometry(u64::from(eff_tile_k)).ok());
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
            && mma.block_scaled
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
            let a_code_stage_bytes = align_up_u32(a_row_groups.saturating_mul(code_tile_bytes), 128);
            let b_code_stage_bytes = align_up_u32(b_row_groups.saturating_mul(code_tile_bytes), 128);
            let a_scale_stage_bytes = align_up_u32(a_row_groups.saturating_mul(scale_tile_bytes), 128);
            let b_scale_stage_bytes = align_up_u32(b_row_groups.saturating_mul(scale_tile_bytes), 128);
            let tma_stage_data_bytes = a_code_stage_bytes
                .saturating_add(b_code_stage_bytes)
                .saturating_add(a_scale_stage_bytes)
                .saturating_add(b_scale_stage_bytes);
            // 16B per stage for full/empty mbarriers plus 128B alignment headroom.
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
                target,
                physics,
            );
            let tma_stage_count = overlap.stage_count.max((*stages).max(2));
            let s = u32::from(tma_stage_count);
            let mut smem = SmemPlacementBuilder::new(0);
            let a_code_offset = smem
                .alloc(a_code_stage_bytes.saturating_mul(s), 128)
                .unwrap_or(0);
            let b_code_offset = smem
                .alloc(b_code_stage_bytes.saturating_mul(s), 128)
                .unwrap_or(smem.total_bytes());
            let a_scale_offset = smem
                .alloc(a_scale_stage_bytes.saturating_mul(s), 128)
                .unwrap_or(smem.total_bytes());
            let b_scale_offset = smem
                .alloc(b_scale_stage_bytes.saturating_mul(s), 128)
                .unwrap_or(smem.total_bytes());
            let mbar_full_offset = smem
                .alloc(s.saturating_mul(8), 16)
                .unwrap_or(smem.total_bytes());
            let mbar_empty_offset = smem
                .alloc(s.saturating_mul(8), 8)
                .unwrap_or(smem.total_bytes());
            smem.align_to(128);
            let epilogue_stage_offset = smem.alloc(fused_epilogue_bytes, 128);
            smem.align_to(128);
            let total_bytes = smem.total_bytes();

            let producer_warps = 4u32;
            let consumer_warps = total_warps.saturating_sub(producer_warps).max(1);
            let align = target.reg_alloc_granularity.max(8);
            let max_thread_regs = (target.max_regs_per_thread / align) * align;
            let producer_threads = producer_warps.saturating_mul(subgroup_size).max(1);
            let consumer_threads = consumer_warps.saturating_mul(subgroup_size).max(1);
            let producer_regs = align_up_u32(32u32.saturating_add(align), align).min(max_thread_regs);
            let rem_sm_regs = target
                .max_regs_per_sm
                .saturating_sub(producer_threads.saturating_mul(producer_regs));
            let consumer_regs =
                ((rem_sm_regs / consumer_threads).min(max_thread_regs) / align) * align;

            if total_bytes <= target.max_smem_bytes_per_cta
                && consumer_regs >= producer_regs.saturating_add(align.saturating_mul(2))
            {
                let (warps_m, warps_n) = choose_warp_grid(consumer_warps);
                let a_stage_tx = a_code_stage_bytes.saturating_add(a_scale_stage_bytes);
                let b_stage_tx = b_code_stage_bytes.saturating_add(b_scale_stage_bytes);
                let stage_bytes_total = u64::from(a_stage_tx.saturating_add(b_stage_tx)).max(1);
                let group_m = {
                    let ratio = (physics.l2_bytes / stage_bytes_total).max(1);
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
                        cta_swizzle: if epilogue == EpilogueFusionPolicy::SharedStageFusedConsumer {
                            CtaSwizzlePolicy::None
                        } else {
                            CtaSwizzlePolicy::SerpentineM {
                                group_m,
                                persistent_sm_count: None,
                            }
                        },
                        smem_layout: SmemPipelineLayout {
                            total_bytes,
                            a_code_offset,
                            a_code_stage_bytes,
                            a_scale_offset: Some(a_scale_offset),
                            a_scale_stage_bytes,
                            b_code_offset,
                            b_code_stage_bytes,
                            b_scale_offset: Some(b_scale_offset),
                            b_scale_stage_bytes,
                            mbar_full_offset: Some(mbar_full_offset),
                            mbar_empty_offset: Some(mbar_empty_offset),
                            s32_stage_offset: None,
                            s32_stage_bytes: 0,
                            epilogue_stage_offset,
                            epilogue_stage_bytes: fused_epilogue_bytes,
                            a_swizzle: smem_swizzle.clone(),
                            b_swizzle: smem_swizzle.clone(),
                        },
                        epilogue,
                        cpu_reg_tile: None,
                        contract_map: contract_map.clone(),
                    },
                    subgroup_size,
                    target,
                );
            }
        }
    }

    // 3. CPU tiled SIMD pipeline.
    if let BackendTarget::Cpu { .. } = caps.backend {
        let load = if *streaming_loads || *tile_m <= mma.m {
            TileAsyncLoadKind::DirectDeviceTensor {
                access_mode: AccessMode::Default,
            }
        } else {
            let elem_bytes = mma_elem_bytes_u32(mma.a);
            let padded_stride = align_up_u32(eff_tile_k.saturating_mul(elem_bytes), 64);
            TileAsyncLoadKind::Vector16Copy {
                stage_bytes: eff_tile_m.saturating_mul(padded_stride),
                padded_row_stride_bytes: padded_stride,
                access_mode: AccessMode::Default,
            }
        };
        let overlap = derive_pipeline_overlap_plan(
            PipelineOverlapQuery {
                tile_m: eff_tile_m,
                tile_n: eff_tile_n,
                tile_k: eff_tile_k,
                tile_global_bytes: 0,
                stage_smem_bytes: 0,
                fixed_smem_bytes: 0,
                ctas_per_sm_target: 1,
                mode: PipelineStageMode::Cpu,
            },
            target,
            physics,
        );
        return validate_tile_pipeline_register_fit(
            TilePipelineSpec {
                mma,
                tile_m: eff_tile_m,
                tile_n: eff_tile_n,
                tile_k: eff_tile_k,
                k_substeps,
                stage_count: overlap.stage_count,
                register_buffered_copy: overlap.register_buffered_copy,
                a_load: load.clone(),
                b_load: load,
                a_dequant,
                b_dequant,
                warp_split: WarpRoleSplit::Uniform {
                    warps_m: 1,
                    warps_n: 1,
                },
                cta_swizzle: CtaSwizzlePolicy::None,
                smem_layout: SmemPipelineLayout::default(),
                epilogue,
                cpu_reg_tile: Some((mma.m, (mma.n / subgroup_size).max(1))),
                contract_map: contract_map.clone(),
            },
            subgroup_size,
            target,
        );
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
    // Online F16 -> NVFP4 activation quantization stages dense F16 A tiles
    // (`eff_tile_k * 2` bytes/row, padded via `bank_conflict_padded_stride`,
    // min 2048B/stage) plus a fixed `eff_tile_m * 4` byte `row_g` scale buffer,
    // matching `DoubleBufferedTileStage::emit` in `contract_pipeline.rs`.
    let a_needs_e2m1_quant = mma.block_scaled
        && mma.a == MmaElem::NvFp4
        && a_recipe.is_some_and(|r| {
            r.format()
                .planes()
                .is_none_or(|p| p.code_semantics != seismic_operand::CodeSemantics::FloatE2M1)
        });
    let a_elem_bytes = if a_needs_e2m1_quant {
        2
    } else {
        mma_elem_bytes_u32(mma.a)
    };
    let b_elem_bytes = mma_elem_bytes_u32(mma.b);
    let a_smem_rows = m_slices.saturating_mul(mma_m);
    let b_smem_rows = n_slices.saturating_mul(mma_n);
    let split_k_substeps_in_smem = !b_swar_smem && !b_exact_i8 && !mma.block_scaled && k_substeps > 1;
    let a_base_aligned_16b = !hints.a_base_unaligned_16b;
    let b_base_aligned_16b = !hints.b_base_unaligned_16b;
    let operand_smem_for = |recipe: Option<&ExecutableOperandRecipe>,
                            tile_rows: u32,
                            smem_rows: u32,
                            elem_bytes: u32,
                            base_aligned_16b: bool,
                            use_resident: bool,
                            min_interleaved: u32|
     -> Option<(u32, u32)> {
        let (elems_per_block, bytes_per_block, resident) = if use_resident {
            if let Some(fmt) = recipe.map(|r| r.format()) {
                let res = hints
                    .static_k
                    .and_then(|k| fmt.resident_row_geometry(u64::from(k)).ok());
                (fmt.elems_per_block().max(1), fmt.bytes_per_block().max(1), res)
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
            split_k_substeps_in_smem,
            use_cp_async: *use_cp_async,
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
        operand_smem_for(None, eff_tile_m, a_smem_rows, 2, a_base_aligned_16b, false, 2048)?
    } else if mma.block_scaled {
        operand_smem_for(
            a_recipe,
            eff_tile_m,
            a_smem_rows,
            a_elem_bytes,
            a_base_aligned_16b,
            true,
            256,
        )?
    } else if b_swar_smem || b_exact_i8 {
        let row_b = bank_conflict_padded_stride(eff_tile_k.saturating_mul(a_elem_bytes));
        (row_b, align_up_u32(a_smem_rows.saturating_mul(row_b), 16))
    } else {
        // Dense uniform staged operands go through `PrefillOperandStage::new`, which
        // enforces the `256 B` per-operand minimum (`Astra md6q9t #5`).
        operand_smem_for(
            None,
            eff_tile_m,
            a_smem_rows,
            a_elem_bytes,
            a_base_aligned_16b,
            false,
            256,
        )?
    };
    let price_uniform_stage = |b_dequant_cand: InlineDequantStage| -> Option<TilePipelineSpec> {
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
        } else if mma.block_scaled && !b_swar_smem && !b_exact_i8 {
            operand_smem_for(
                b_recipe,
                eff_tile_n,
                b_smem_rows,
                b_elem_bytes,
                b_base_aligned_16b,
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
                b_base_aligned_16b,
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
                // `row_g`: per-row power-of-two global scale (`eff_tile_m * 4` bytes, 16B-aligned).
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
        let (per_stage_smem_bytes, fixed_smem_bytes) = if b_exact_i8 {
            // For `QuantizedInt8GroupFold`, per-group scale/sum/bias tiles belong to each
            // pipeline stage so `stage_count == 2` double-buffering keeps stages disjoint.
            (
                a_stage_bytes
                    .saturating_add(b_stage_bytes)
                    .saturating_add(a_scale_stage_bytes)
                    .saturating_add(b_scale_stage_bytes),
                s32_stage_bytes.saturating_add(epilogue_stage_bytes),
            )
        } else {
            (
                a_stage_bytes.saturating_add(b_stage_bytes),
                a_scale_stage_bytes
                    .saturating_add(b_scale_stage_bytes)
                    .saturating_add(s32_stage_bytes)
                    .saturating_add(epilogue_stage_bytes),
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
            let reg_budget_ok = est_prefetch_regs <= target.max_regs_per_thread / 4
                && est_prefetch_regs.saturating_mul(block_threads) <= target.max_regs_per_sm;
            PipelineStageMode::SyncSmem {
                register_buffer_eligible: !b_exact_i8 && !b_swar_smem && !*use_cp_async && reg_budget_ok,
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
            target,
            physics,
        );
        let stage_count = overlap.stage_count;
        if stage_count == 0 || (!b_exact_i8 && !b_swar_smem && stage_count < 2) {
            return None;
        }
        let mut smem = SmemPlacementBuilder::new(0);
        let a_code_offset = smem
            .alloc(a_stage_bytes.saturating_mul(u32::from(stage_count)), 16)
            .unwrap_or(0);
        let b_code_offset = smem
            .alloc(b_stage_bytes.saturating_mul(u32::from(stage_count)), 16)
            .unwrap_or(smem.total_bytes());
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
        let a_scale_offset = smem.alloc(a_scale_total, 16);
        let b_scale_offset = smem.alloc(b_scale_total, 16);
        let s32_stage_offset = smem.alloc(s32_stage_bytes, 16);
        let epilogue_stage_offset = smem.alloc(epilogue_stage_bytes, 16);
        // Ensure `smem_arena` can always stage at least one warp fragment for
        // `F16`/`BF16` global epilogue conversion when `s32_fold_in_registers == true`.
        if b_exact_i8 && s32_fold_in_registers {
            smem.ensure_min_total(align_up_u32(per_warp_s32_bytes, 16));
        }
        let total_bytes = smem.total_bytes();
        if total_bytes > target.max_smem_bytes_per_cta {
            return None;
        }

        let access_mode = AccessMode::from_streaming(*streaming_loads);
        let a_load = if *use_cp_async && !b_exact_i8 && !b_swar_smem {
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
        } else if *use_cp_async && !b_exact_i8 && !b_swar_smem {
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
                mma,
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
                smem_layout: SmemPipelineLayout {
                    total_bytes,
                    a_code_offset,
                    a_code_stage_bytes: a_stage_bytes,
                    a_scale_offset,
                    a_scale_stage_bytes,
                    b_code_offset,
                    b_code_stage_bytes: b_stage_bytes,
                    b_scale_offset,
                    b_scale_stage_bytes,
                    mbar_full_offset: None,
                    mbar_empty_offset: None,
                    s32_stage_offset,
                    s32_stage_bytes,
                    epilogue_stage_offset,
                    epilogue_stage_bytes,
                    a_swizzle: smem_swizzle.clone(),
                    b_swizzle: smem_swizzle.clone(),
                },
                epilogue,
                cpu_reg_tile: None,
                contract_map: contract_map.clone(),
            },
            subgroup_size,
            target,
        )
    };

    if let Some(spec) = price_uniform_stage(b_dequant) {
        return Some(spec);
    }
    // Physical register-file vs SMEM trade-off: if holding both F32 and S32
    // accumulators in registers exceeds `max_regs_per_sm` (e.g. wide-CTA fused
    // `short_conv_project` on 32 KiB Metal NAX), offload F32 accumulators to SMEM
    // (`s32_fold_in_registers = false`) and re-price cleanly within SMEM + reg budgets.
    if let InlineDequantStage::QuantizedInt8GroupFold {
        group_elems,
        code_multiplier,
        has_min_bias,
        s32_fold_in_registers: true,
        padded_row_stride_bytes,
    } = b_dequant
    {
        return price_uniform_stage(InlineDequantStage::QuantizedInt8GroupFold {
            group_elems,
            code_multiplier,
            has_min_bias,
            s32_fold_in_registers: false,
            padded_row_stride_bytes,
        });
    }
    None
}

/// Single deterministic builder for [`KernelSyncProtocol`] across all scheduled
/// kernels, making `verify_step_graph` Pillars 1, 2, 3, and 4b non-vacuous in
/// production.
pub fn build_kernel_sync_protocol(
    graph: &ScheduledGraph,
    block: [u32; 3],
    budget: ResourceBudget,
    target: &TargetContext,
    tile_pipeline: Option<&TilePipelineSpec>,
    pdl_contract: Option<PdlKernelContract>,
) -> KernelSyncProtocol {
    let block_threads = block[0]
        .saturating_mul(block[1])
        .saturating_mul(block[2])
        .max(1);
    let subgroup_size = budget
        .required_subgroup_size
        .unwrap_or(target.supported_subgroup_sizes[0])
        .max(1);

    // Pillar 2: Warp-specialization setmaxnreg register conservation & ordering.
    let warp_spec = tile_pipeline.and_then(|tp| match tp.warp_split {
        WarpRoleSplit::ProducerConsumer {
            producer_warps,
            consumer_warps,
            producer_regs,
            consumer_regs,
            ..
        } => {
            let align = target.reg_alloc_granularity.max(8);
            let total_threads = producer_warps
                .saturating_add(consumer_warps)
                .saturating_mul(subgroup_size)
                .max(1);
            let ctas = budget.min_ctas_per_sm.max(1);
            let max_init = (target.max_regs_per_sm / total_threads.saturating_mul(ctas))
                .min(target.max_regs_per_thread);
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
                let has_explicit_regions = sl.a_code_stage_bytes > 0
                    || sl.b_code_stage_bytes > 0
                    || sl.s32_stage_bytes > 0
                    || sl.epilogue_stage_bytes > 0;
                if has_explicit_regions {
                    for s in 0..stages {
                        let s_u64 = u64::from(s);
                        let mut wrote_stage = false;
                        if sl.a_code_stage_bytes > 0 {
                            let off = u64::from(sl.a_code_offset)
                                .saturating_add(s_u64.saturating_mul(u64::from(sl.a_code_stage_bytes)));
                            ops.push(IntervalOp::Access(MemoryAccess {
                                node_idx: c_idx,
                                space: MemorySpace::shared(0),
                                kind: AccessKind::Write,
                                byte_range: ByteInterval::new(off, u64::from(sl.a_code_stage_bytes)),
                                stage: Some(s),
                                owner: write_owner,
                            }));
                            wrote_stage = true;
                        }
                        if sl.b_code_stage_bytes > 0 {
                            let off = u64::from(sl.b_code_offset)
                                .saturating_add(s_u64.saturating_mul(u64::from(sl.b_code_stage_bytes)));
                            ops.push(IntervalOp::Access(MemoryAccess {
                                node_idx: c_idx,
                                space: MemorySpace::shared(0),
                                kind: AccessKind::Write,
                                byte_range: ByteInterval::new(off, u64::from(sl.b_code_stage_bytes)),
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
                            if sl.a_code_stage_bytes > 0 {
                                let off = u64::from(sl.a_code_offset)
                                    .saturating_add(s_u64.saturating_mul(u64::from(sl.a_code_stage_bytes)));
                                ops.push(IntervalOp::Access(MemoryAccess {
                                    node_idx: c_idx,
                                    space: MemorySpace::shared(0),
                                    kind: AccessKind::Read,
                                    byte_range: ByteInterval::new(off, u64::from(sl.a_code_stage_bytes)),
                                    stage: Some(s),
                                    owner: read_owner,
                                }));
                            }
                            if sl.b_code_stage_bytes > 0 {
                                let off = u64::from(sl.b_code_offset)
                                    .saturating_add(s_u64.saturating_mul(u64::from(sl.b_code_stage_bytes)));
                                ops.push(IntervalOp::Access(MemoryAccess {
                                    node_idx: c_idx,
                                    space: MemorySpace::shared(0),
                                    kind: AccessKind::Read,
                                    byte_range: ByteInterval::new(off, u64::from(sl.b_code_stage_bytes)),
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
                    if let (Some(off), len) = (sl.s32_stage_offset, sl.s32_stage_bytes) {
                        if len > 0 {
                            let range = ByteInterval::new(u64::from(off), u64::from(len));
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
                    if let (Some(off), len) = (sl.epilogue_stage_offset, sl.epilogue_stage_bytes) {
                        if len > 0 {
                            let range = ByteInterval::new(u64::from(off), u64::from(len));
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
                } else if sl.total_bytes > 0 {
                    // Pipeline layout carries an aggregate staging region only.
                    let range = ByteInterval::new(0, u64::from(sl.total_bytes));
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
            } else if tp.smem_layout.total_bytes > 0 && !graph.nodes.is_empty() {
                let range = ByteInterval::new(0, u64::from(tp.smem_layout.total_bytes));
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ExecutionMapping, ScheduledNode};
    use seismic_loop_ir::{TensorId, WorkDomainId};
    use seismic_operand::{DecodePlacement, OperandFormat};

    fn sm120_ctx(max_regs_per_sm: u32) -> TargetContext {
        TargetContext {
            name: "sm120".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 101_376,
            max_smem_bytes_per_sm: 101_376,
            max_regs_per_thread: 255,
            max_regs_per_sm,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: None,
        }
    }

    #[test]
    fn tma_register_budget_and_cpu_reg_tile_derived_from_target() {
        let nvfp4_mma = MmaSpec {
            m: 16,
            n: 8,
            k: 64,
            a: MmaElem::NvFp4,
            b: MmaElem::NvFp4,
            acc: MmaElem::F32,
            block_scaled: true,
        };
        let fmt = OperandFormat::from_registry_name("nvfp4g16a4@mma16").expect("nvfp4g16a4@mma16");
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
        .expect("recipe");
        let graph = ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::Contract {
                    stmts: vec![],
                    recipes: vec![(TensorId(0), recipe.clone()), (TensorId(1), recipe)],
                    tile_m: 128,
                    tile_n: 128,
                    tile_k: 128,
                    stages: 4,
                    use_cp_async: true,
                    streaming_loads: false,
                    smem_swizzle: None,
                },
                mapping: ExecutionMapping::GpuSimt {
                    cta_axes: [0, 1, 2],
                    warp_axis: 0,
                    lane_axis: 1,
                },
                outputs: vec![],
            }],
        };

        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 128,
        };
        let spec = derive_tile_pipeline_spec(
            &graph,
            [384, 1, 1],
            &sm120_ctx(65_536),
            caps,
            &TargetPhysics::reference_for_tests(),
        )
            .expect("SM120 TMA spec");
        assert_eq!(
            spec.warp_split,
            WarpRoleSplit::ProducerConsumer {
                producer_warps: 4,
                consumer_warps: 8,
                warps_m: 2,
                warps_n: 4,
                producer_regs: 40,
                consumer_regs: 232,
            }
        );

        // Smaller SM register file must scale consumer_regs down via conservation.
        let small = derive_tile_pipeline_spec(
            &graph,
            [384, 1, 1],
            &sm120_ctx(32_768),
            caps,
            &TargetPhysics::reference_for_tests(),
        )
            .expect("scaled SM120 TMA spec");
        match small.warp_split {
            WarpRoleSplit::ProducerConsumer {
                producer_regs,
                consumer_regs,
                ..
            } => {
                assert_eq!(producer_regs, 40);
                assert_eq!(consumer_regs, 104);
                assert!(128 * producer_regs + 256 * consumer_regs <= 32_768);
            }
            other => panic!("expected ProducerConsumer, got {other:?}"),
        }

        // CPU reg tile N-vectors scale by `target.supported_subgroup_sizes[0]`.
        let cpu_mma = MmaSpec {
            m: 4,
            n: 16,
            k: 16,
            a: MmaElem::F32,
            b: MmaElem::F32,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let f32_fmt = OperandFormat::from_registry_name("f32").expect("f32");
        let f32_recipe = ExecutableOperandRecipe::try_new(
            f32_fmt,
            OperandView::DirectNative(MmaElem::F32),
            None,
            DecodePlacement::InRegister,
            Some(cpu_mma),
            None,
            vec![],
            false,
        )
        .expect("f32 recipe");
        let cpu_graph = ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::Contract {
                    stmts: vec![],
                    recipes: vec![(TensorId(0), f32_recipe.clone()), (TensorId(1), f32_recipe)],
                    tile_m: 32,
                    tile_n: 32,
                    tile_k: 64,
                    stages: 1,
                    use_cp_async: false,
                    streaming_loads: false,
                    smem_swizzle: None,
                },
                mapping: ExecutionMapping::CpuSimd {
                    worker_axis: 0,
                    simd_axis: 1,
                    simd_lanes: 8,
                },
                outputs: vec![],
            }],
        };
        let cpu_caps = TargetCapabilities {
            backend: BackendTarget::Cpu {
                has_sme2: false,
                has_neon_sdot: true,
                has_avx512_vnni: false,
            },
            batch_m: 32,
        };
        for (sg, expected_n_vecs) in [(4u32, 4u32), (8, 2), (16, 1)] {
            let mut cpu_ctx = sm120_ctx(65_536);
            cpu_ctx.supported_subgroup_sizes = [sg, sg];
            let cpu_spec =
                derive_tile_pipeline_spec(&cpu_graph, [1, 1, 1], &cpu_ctx, cpu_caps, &TargetPhysics::reference_for_tests())
                    .expect("CPU pipeline spec");
            assert_eq!(cpu_spec.cpu_reg_tile, Some((4, expected_n_vecs)));
            assert!(
                matches!(cpu_spec.a_load, TileAsyncLoadKind::Vector16Copy { .. }),
                "multi-MMA tile_m=32 > mma.m=4 must select Vector16Copy"
            );
        }

        // CPU load kind is driven by scheduled tile geometry / streaming_loads, never `caps.batch_m`.
        let mut cpu_ctx = sm120_ctx(65_536);
        cpu_ctx.supported_subgroup_sizes = [8, 8];
        let small_batch_caps = TargetCapabilities {
            batch_m: 1,
            ..cpu_caps
        };
        let multi_tile_small_batch =
            derive_tile_pipeline_spec(&cpu_graph, [1, 1, 1], &cpu_ctx, small_batch_caps, &TargetPhysics::reference_for_tests())
                .expect("CPU multi-tile with batch_m=1");
        assert!(
            matches!(multi_tile_small_batch.a_load, TileAsyncLoadKind::Vector16Copy { .. }),
            "tile_m=32 > mma.m=4 must still select Vector16Copy even when batch_m=1"
        );

        let mut single_tile_graph = cpu_graph.clone();
        if let ScheduledNodeKind::Contract { tile_m, .. } = &mut single_tile_graph.nodes[0].kind {
            *tile_m = 4;
        }
        let single_tile_large_batch =
            derive_tile_pipeline_spec(&single_tile_graph, [1, 1, 1], &cpu_ctx, cpu_caps, &TargetPhysics::reference_for_tests())
                .expect("CPU single-tile with batch_m=32");
        assert!(
            matches!(single_tile_large_batch.a_load, TileAsyncLoadKind::DirectDeviceTensor { .. }),
            "tile_m=4 <= mma.m=4 must select DirectDeviceTensor even when batch_m=32"
        );
    }

    #[test]
    fn m93dsb_4_pipeline_accounts_s32_and_f32_smem_without_clamping() {
        use seismic_operand::{
            BackendTarget, DecodePlacement, ExecutableOperandRecipe, MmaElem, MmaSpec,
            OperandFormat, OperandView, TargetCapabilities,
        };
        use crate::{ExecutionMapping, ScheduledNode};
        use seismic_loop_ir::{TensorId, WorkDomainId};

        let coop_s8 = MmaSpec {
            m: 16,
            n: 16,
            k: 16,
            a: MmaElem::S8,
            b: MmaElem::S8,
            acc: MmaElem::S32,
            block_scaled: false,
        };
        let a_fmt = OperandFormat::from_registry_name("f16").expect("f16");
        let b_fmt = OperandFormat::from_registry_name("gguf_nvfp4").expect("gguf_nvfp4");
        let a_recipe = ExecutableOperandRecipe::try_new(
            a_fmt,
            OperandView::DirectNative(MmaElem::F16),
            None,
            DecodePlacement::InRegister,
            None,
            None,
            vec![],
            false,
        )
        .expect("a recipe");
        let b_recipe = ExecutableOperandRecipe::try_new(
            b_fmt,
            OperandView::ExactSignedI8 { code_multiplier: 2 },
            None,
            DecodePlacement::SharedTile,
            Some(coop_s8),
            None,
            vec![],
            false,
        )
        .expect("b recipe");

        let graph = ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::Contract {
                    stmts: vec![],
                    recipes: vec![(TensorId(0), a_recipe), (TensorId(1), b_recipe)],
                    tile_m: 64,
                    tile_n: 64,
                    tile_k: 16,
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
                outputs: vec![],
            }],
        };
        let vk_caps = TargetCapabilities {
            backend: BackendTarget::Vulkan {
                subgroup_size: 32,
                has_coop_mat: true,
                has_int8_coop_mat: true,
                has_int_dot: true,
                has_bf16: true,
            },
            batch_m: 64,
        };
        let mut vk_ctx = sm120_ctx(65_536);
        vk_ctx.supported_mmas = vec![coop_s8];
        // 4 subgroups (128 threads / 32)
        let spec = derive_tile_pipeline_spec(&graph, [128, 1, 1], &vk_ctx, vk_caps, &TargetPhysics::reference_for_tests())
            .expect("ExactSignedI8Scale2 fits in 64 KiB");
        let l = &spec.smem_layout;
        // Expected sizes:
        // a_code = 64 * 16 = 1024
        // b_code = 64 * 16 = 1024
        // a_scale = 64 * 4 = 256
        // b_scale = 64 * 4 = 256
        // s32_stage = 4 warps * 16 * 16 * 4 = 4096
        // epilogue_stage (CTA F32 acc) = 64 * 64 * 4 = 16384
        assert_eq!(spec.stage_count, 2);
        assert_eq!(l.a_code_stage_bytes, 1024);
        assert_eq!(l.b_code_stage_bytes, 1024);
        assert_eq!(l.a_scale_stage_bytes, 256);
        assert_eq!(l.b_scale_stage_bytes, 256);
        assert_eq!(l.s32_stage_bytes, 4096);
        assert_eq!(l.epilogue_stage_bytes, 16384);
        assert!(l.s32_stage_offset.is_some());
        assert!(l.epilogue_stage_offset.is_some());
        let one_stage_total = 1024 + 1024 + 256 + 256 + 4096 + 16384;
        assert_eq!(l.total_bytes, 2 * (1024 + 1024 + 256 + 256) + 4096 + 16384);

        // When 2 stages exceed SMEM cap but 1 stage fits, step down cleanly to 1 stage.
        let mut mid_ctx = vk_ctx.clone();
        mid_ctx.max_smem_bytes_per_cta = l.total_bytes - 16;
        let spec_1 = derive_tile_pipeline_spec(
            &graph,
            [128, 1, 1],
            &mid_ctx,
            vk_caps,
            &TargetPhysics::reference_for_tests(),
        )
        .expect("1-stage ExactSignedI8Scale2 still fits");
        assert_eq!(spec_1.stage_count, 1);
        assert_eq!(spec_1.smem_layout.total_bytes, one_stage_total);

        // Must reject (NOT clamp) when target SMEM capacity is smaller than 1-stage unclamped total.
        let mut tight_ctx = vk_ctx.clone();
        tight_ctx.max_smem_bytes_per_cta = one_stage_total - 16;
        assert!(
            derive_tile_pipeline_spec(&graph, [128, 1, 1], &tight_ctx, vk_caps, &TargetPhysics::reference_for_tests()).is_none(),
            "m93dsb #4: derive_tile_pipeline_spec must reject candidate exceeding max_smem_bytes_per_cta without clamping"
        );
    }

    #[test]
    fn m93dsb_5_sm120_nvfp4_declines_bf16_and_f32_dense_a_at_recipe_selection() {
        use seismic_loop_ir::AdmitContract;
        use seismic_operand::{derive_recipes, BackendTarget, OperandFormat, TargetCapabilities};
        use crate::driver::extract::pick_best_recipe;
        use crate::{ContractionPlan, ContractionStrategy, SM120_NVFP4_MMA};

        let target = sm120_ctx(65_536);
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 64,
        };
        let plan = ContractionPlan {
            strategy: ContractionStrategy::MatrixUnit {
                mma: SM120_NVFP4_MMA,
                tile_m: 64,
                tile_n: 64,
                tile_k: 64,
                stage_in_smem: true,
            },
            m_crossover: 15,
            max_regs_per_thread: 255,
            required_smem_bytes: 0,
            preferred_subgroup_size: Some(32),
        };

        let f16_cands = derive_recipes(&OperandFormat::from_registry_name("f16").unwrap(), caps);
        let bf16_cands = derive_recipes(&OperandFormat::from_registry_name("bf16").unwrap(), caps);
        let f32_cands = derive_recipes(&OperandFormat::from_registry_name("f32").unwrap(), caps);

        assert!(
            pick_best_recipe(&f16_cands, &target, &plan, true, AdmitContract::Standard, false)
                .is_some(),
            "SM120 NVFP4 must admit dense F16 A"
        );
        assert!(
            pick_best_recipe(&bf16_cands, &target, &plan, true, AdmitContract::Standard, false)
                .is_none(),
            "m93dsb #5: SM120 NVFP4 must decline dense BF16 A at recipe selection"
        );
        assert!(
            pick_best_recipe(&f32_cands, &target, &plan, true, AdmitContract::Standard, false)
                .is_none(),
            "m93dsb #5: SM120 NVFP4 must decline dense F32 A at recipe selection"
        );
    }

    #[test]
    fn mfk85w_2_metal_nax_dequant_direct_device_a_requires_static_eff_tile_k_unpitched_and_device_local() {
        use seismic_operand::{derive_recipes, BackendTarget, OperandFormat, TargetCapabilities};

        let nax_bf16 = MmaSpec {
            m: 32,
            n: 32,
            k: 32,
            a: MmaElem::BF16,
            b: MmaElem::BF16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let metal_caps = TargetCapabilities {
            backend: BackendTarget::Metal {
                gpu_family: 10,
                has_simdgroup_matrix: true,
                has_nax_int8: true,
                has_bf16: true,
            },
            batch_m: 64,
        };
        let mut metal_ctx = sm120_ctx(32_768);
        metal_ctx.supported_mmas = vec![nax_bf16];

        let a_recipe = derive_recipes(&OperandFormat::from_registry_name("bf16").unwrap(), metal_caps)
            .into_iter()
            .find(|r| r.mma() == Some(nax_bf16))
            .expect("Metal NAX BF16 A recipe");
        let b_recipe = derive_recipes(&OperandFormat::from_registry_name("gguf_q8_0").unwrap(), metal_caps)
            .into_iter()
            .find(|r| r.mma() == Some(nax_bf16))
            .expect("Metal NAX Q8_0 B recipe");

        // tile_k = 64 (= 2 * mma.k = 2 * 32) so K = 96 is a multiple of mma.k (32)
        // but NOT a multiple of eff_tile_k (64).
        let graph = ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::Contract {
                    stmts: vec![],
                    recipes: vec![(TensorId(0), a_recipe), (TensorId(1), b_recipe)],
                    tile_m: 64,
                    tile_n: 64,
                    tile_k: 64,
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
                outputs: vec![],
            }],
        };

        // 1. Unknown K (static_k = None): MUST decline DirectDevice A and reserve A staging bytes.
        let spec_unknown_k = derive_tile_pipeline_spec_with_hints(
            &graph,
            [128, 1, 1],
            &metal_ctx,
            metal_caps,
            &TargetPhysics::reference_for_tests(),
            PipelineOperandHints::default(),
        )
        .expect("unknown K must fall back to SMEM-staged A");
        assert!(
            !matches!(spec_unknown_k.a_load, TileAsyncLoadKind::DirectDeviceTensor { .. }),
            "mfk85w #2: unknown K must NOT admit DirectDevice A"
        );
        assert!(
            spec_unknown_k.smem_layout.a_code_stage_bytes >= 64 * 64 * 2,
            "mfk85w #2: unknown K must reserve A staging bytes in SmemPipelineLayout, got {}",
            spec_unknown_k.smem_layout.a_code_stage_bytes
        );

        // 2. K = 96 (multiple of mma_k = 32, NOT eff_tile_k = 64): MUST decline DirectDevice A
        //    and reserve A staging bytes (never OOB on substep 1 at col 96).
        let spec_k96 = derive_tile_pipeline_spec_with_hints(
            &graph,
            [128, 1, 1],
            &metal_ctx,
            metal_caps,
            &TargetPhysics::reference_for_tests(),
            PipelineOperandHints {
                static_k: Some(96),
                ..PipelineOperandHints::default()
            },
        )
        .expect("K=96 must fall back to SMEM-staged A");
        assert!(
            !matches!(spec_k96.a_load, TileAsyncLoadKind::DirectDeviceTensor { .. }),
            "mfk85w #2: K=96 with eff_tile_k=64 must NOT admit unguarded DirectDevice A"
        );
        assert!(
            spec_k96.smem_layout.a_code_stage_bytes >= 64 * 64 * 2,
            "mfk85w #2: K=96 must reserve A staging bytes in SmemPipelineLayout, got {}",
            spec_k96.smem_layout.a_code_stage_bytes
        );

        // 3. Pitched A with K = 128: MUST decline DirectDevice A and reserve A staging bytes.
        let spec_pitched = derive_tile_pipeline_spec_with_hints(
            &graph,
            [128, 1, 1],
            &metal_ctx,
            metal_caps,
            &TargetPhysics::reference_for_tests(),
            PipelineOperandHints {
                static_k: Some(128),
                a_is_pitched: true,
                ..PipelineOperandHints::default()
            },
        )
        .expect("pitched A must fall back to SMEM-staged A");
        assert!(
            !matches!(spec_pitched.a_load, TileAsyncLoadKind::DirectDeviceTensor { .. }),
            "mfk85w #2: pitched A must NOT admit DirectDevice A"
        );
        assert!(
            spec_pitched.smem_layout.a_code_stage_bytes >= 64 * 64 * 2,
            "mfk85w #2: pitched A must reserve A staging bytes, got {}",
            spec_pitched.smem_layout.a_code_stage_bytes
        );

        // 4. HostVisible/system-coherent A with K = 128: MUST decline DirectDevice A and reserve A bytes.
        let spec_coherent = derive_tile_pipeline_spec_with_hints(
            &graph,
            [128, 1, 1],
            &metal_ctx,
            metal_caps,
            &TargetPhysics::reference_for_tests(),
            PipelineOperandHints {
                static_k: Some(128),
                a_is_system_coherent: true,
                ..PipelineOperandHints::default()
            },
        )
        .expect("system-coherent A must fall back to SMEM-staged A");
        assert!(
            !matches!(spec_coherent.a_load, TileAsyncLoadKind::DirectDeviceTensor { .. }),
            "mfk85w #2: system-coherent A must NOT admit DirectDevice A"
        );
        assert!(
            spec_coherent.smem_layout.a_code_stage_bytes >= 64 * 64 * 2,
            "mfk85w #2: system-coherent A must reserve A staging bytes"
        );

        // 5. Statically proven K = 128 (% eff_tile_k == 0), unpitched, DeviceLocal A:
        //    admits zero-SMEM DirectDevice A!
        let spec_direct = derive_tile_pipeline_spec_with_hints(
            &graph,
            [128, 1, 1],
            &metal_ctx,
            metal_caps,
            &TargetPhysics::reference_for_tests(),
            PipelineOperandHints {
                static_k: Some(128),
                ..PipelineOperandHints::default()
            },
        )
        .expect("K=128 unpitched DeviceLocal A must succeed");
        assert!(
            matches!(spec_direct.a_load, TileAsyncLoadKind::DirectDeviceTensor { .. }),
            "K=128 (% eff_tile_k == 0) unpitched DeviceLocal A must admit DirectDevice A"
        );
        assert_eq!(
            spec_direct.smem_layout.a_code_stage_bytes, 0,
            "DirectDevice A must budget 0 SMEM bytes for A"
        );
    }

    #[test]
    fn cluster2_3_tile_authority_smem_epilogue_b_coherence_subgroup_and_swizzle() {
        use seismic_operand::{derive_recipes, BackendTarget, OperandFormat, TargetCapabilities};
        use crate::ResultEdge;

        let nax_bf16 = MmaSpec {
            m: 32,
            n: 32,
            k: 32,
            a: MmaElem::BF16,
            b: MmaElem::BF16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let metal_caps = TargetCapabilities {
            backend: BackendTarget::Metal {
                gpu_family: 10,
                has_simdgroup_matrix: true,
                has_nax_int8: true,
                has_bf16: true,
            },
            batch_m: 32,
        };
        let mut metal_ctx = sm120_ctx(32_768);
        metal_ctx.max_smem_bytes_per_cta = 32_768;
        metal_ctx.supported_subgroup_sizes = [32, 64];
        metal_ctx.supported_mmas = vec![nax_bf16];

        let bf16_recipe = derive_recipes(&OperandFormat::from_registry_name("bf16").unwrap(), metal_caps)
            .into_iter()
            .find(|r| r.mma() == Some(nax_bf16))
            .expect("Metal NAX BF16 recipe");

        // 1. Sub-MMA tile_m=16 < mma.m=32 MUST be rejected (no silent clamping!).
        let sub_mma_graph = ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::Contract {
                    stmts: vec![],
                    recipes: vec![(TensorId(0), bf16_recipe.clone()), (TensorId(1), bf16_recipe.clone())],
                    tile_m: 16,
                    tile_n: 32,
                    tile_k: 32,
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
                outputs: vec![],
            }],
        };
        assert!(
            derive_tile_pipeline_spec(&sub_mma_graph, [128, 1, 1], &metal_ctx, metal_caps, &TargetPhysics::reference_for_tests())
                .is_none(),
            "tile_m=16 < mma.m=32 must be rejected, never silently clamped to 32"
        );

        // 2. DirectDeviceTensor with has_shared_output == true MUST account epilogue_stage_bytes = tile_m * tile_n * 4.
        let shared_graph = ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::Contract {
                    stmts: vec![],
                    recipes: vec![(TensorId(0), bf16_recipe.clone()), (TensorId(1), bf16_recipe.clone())],
                    tile_m: 32,
                    tile_n: 32,
                    tile_k: 32,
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
                    val: seismic_loop_ir::ValId(0),
                    residency: ValueResidency::Shared {
                        smem_offset: 0,
                        layout: seismic_operand::LinearLayoutF2::smem_xor_swizzle_32x4b(),
                    },
                    consumers: vec![],
                }],
            }],
        };
        let direct_shared = derive_tile_pipeline_spec_with_hints(
            &shared_graph,
            [128, 1, 1],
            &metal_ctx,
            metal_caps,
            &TargetPhysics::reference_for_tests(),
            PipelineOperandHints {
                static_k: Some(128),
                required_subgroup_size: Some(64),
                ..PipelineOperandHints::default()
            },
        )
        .expect("DirectDeviceTensor with shared output fits");
        assert!(direct_shared.is_direct_device_tensor());
        assert_eq!(direct_shared.smem_layout.epilogue_stage_bytes, 32 * 32 * 4);
        assert_eq!(direct_shared.smem_layout.total_bytes, 32 * 32 * 4);
        // Subgroup size = 64 -> 128 / 64 = 2 warps (not 128 / 32 = 4).
        match direct_shared.warp_split {
            WarpRoleSplit::Uniform { warps_m, warps_n } => {
                assert_eq!(warps_m * warps_n, 2, "must use required_subgroup_size=64 -> 2 warps");
            }
            other => panic!("expected Uniform warp split, got {other:?}"),
        }
        let ownership = direct_shared.fragment_ownership();
        assert_eq!(ownership.m_slices, 1);
        assert_eq!(ownership.n_slices, 1);
        assert_eq!(ownership.tile_fragments(), 1);
        assert_eq!(ownership.active_subgroups(), 1);
        assert!(ownership.has_idle_subgroups());
        assert!(ownership.pass_needs_n_guard(0));

        // 3. B pitched or B system-coherent MUST decline DirectDeviceTensor and fall back to SMEM staging.
        let b_coherent = derive_tile_pipeline_spec_with_hints(
            &shared_graph,
            [128, 1, 1],
            &metal_ctx,
            metal_caps,
            &TargetPhysics::reference_for_tests(),
            PipelineOperandHints {
                static_k: Some(128),
                b_is_system_coherent: true,
                ..PipelineOperandHints::default()
            },
        )
        .expect("coherent B falls back to SMEM staging");
        assert!(
            !b_coherent.is_direct_device_tensor(),
            "system-coherent B must decline DirectDeviceTensor"
        );
        assert_eq!(b_coherent.smem_layout.epilogue_stage_bytes, 32 * 32 * 4);

        let b_pitched = derive_tile_pipeline_spec_with_hints(
            &shared_graph,
            [128, 1, 1],
            &metal_ctx,
            metal_caps,
            &TargetPhysics::reference_for_tests(),
            PipelineOperandHints {
                static_k: Some(128),
                b_is_pitched: true,
                ..PipelineOperandHints::default()
            },
        )
        .expect("pitched B falls back to SMEM staging");
        assert!(
            !b_pitched.is_direct_device_tensor(),
            "pitched B must decline DirectDeviceTensor"
        );

        // 4. Over-budget epilogue_stage_bytes MUST decline (never attach over-budget TilePipelineSpec).
        let mut tiny_ctx = metal_ctx.clone();
        tiny_ctx.max_smem_bytes_per_cta = 32 * 32 * 4 - 16;
        assert!(
            derive_tile_pipeline_spec_with_hints(
                &shared_graph,
                [128, 1, 1],
                &tiny_ctx,
                metal_caps,
                &TargetPhysics::reference_for_tests(),
                PipelineOperandHints {
                    static_k: Some(128),
                    ..PipelineOperandHints::default()
                },
            )
            .is_none(),
            "over-budget epilogue_stage_bytes must reject TilePipelineSpec"
        );

        // 5. SerpentineM + SharedStageFusedConsumer MUST be forbidden by TilePipelineSpec::validate.
        let mut bad_swizzle = direct_shared.clone();
        bad_swizzle.cta_swizzle = CtaSwizzlePolicy::SerpentineM {
            group_m: 4,
            persistent_sm_count: None,
        };
        assert!(
            bad_swizzle.validate(128, &metal_ctx).is_err(),
            "TilePipelineSpec::validate must forbid SerpentineM with SharedStageFusedConsumer"
        );
    }

    #[test]
    fn cluster2_dense_expand_q8g32s_rows32_nax_m24_m32_agrees_on_tile_m_32() {
        use seismic_lang::checked::{check_source, SourceFile};
        use seismic_lang::entry::ElementBindings;
        use seismic_lang::registry::{dense, representation};
        use seismic_loop_ir::{lift_entry, AdmitContract};
        use seismic_operand::{BackendTarget, TargetCapabilities};
        use crate::{
            schedule_program_with_options, verify_artifact, AxisBinding, ScheduleProgramOptions,
            StepNode,
        };

        let mut sources = seismic_std::sources();
        sources.push(SourceFile {
            path: "dense_expand_nax_tile_authority.seismic".into(),
            text: r#"
fn dense_expand_nax[M, H, F](
    x: &tensor[M, H] A,
    gate_weight: &tensor[F, H] GW,
    up_weight: &tensor[F, H] UW,
    out: &mut tensor[M, F] A,
) where operands(GW) == operands(UW):
    let mut gate = tensor[M, F] f32
    let mut up = tensor[M, F] f32
    linear(x, gate_weight, gate)
    linear(x, up_weight, up)
    parallel for row in 0..M:
        parallel for col in 0..F:
            let g = gate[row, col]
            let s = g / (1.0 + exp(-g))
            out[row, col] = s * up[row, col]
"#
            .to_string(),
        });

        let module = check_source(sources).expect("check dense_expand_nax");
        let info = module
            .entries()
            .iter()
            .find(|e| e.name == "dense_expand_nax")
            .expect("dense_expand_nax entry");
        let q8 = representation("q8g32s@rows32").expect("q8g32s@rows32");
        let bindings = ElementBindings::new()
            .bind("A", dense(DType::BF16))
            .bind("GW", q8)
            .bind("UW", q8);
        let entry = module.entry(info.id, &bindings).expect("instantiate");
        let prog = lift_entry(&entry, AdmitContract::Standard);

        let nax_bf16 = MmaSpec {
            m: 32,
            n: 32,
            k: 32,
            a: MmaElem::BF16,
            b: MmaElem::BF16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let target = TargetContext {
            name: "apple-m5-nax".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 32_768,
            max_smem_bytes_per_sm: 32_768,
            max_regs_per_thread: 128,
            max_regs_per_sm: 32_768,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![nax_bf16],
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: None,
        };

        for m in [24u32, 32u32] {
            let caps = TargetCapabilities {
                backend: BackendTarget::Metal {
                    gpu_family: 10,
                    has_simdgroup_matrix: true,
                    has_nax_int8: true,
                    has_bf16: true,
                },
                batch_m: m,
            };
            let opts = ScheduleProgramOptions::for_tests().with_row_range(9..129);
            let artifact =
                schedule_program_with_options(&prog, &target, caps, &opts).expect("schedule");
            verify_artifact(&artifact).expect("verify_artifact");

            let mut saw_mma = false;
            for node in artifact.step_graph().nodes() {
                let StepNode::Kernel(k) = node else { continue };
                if let Some(tp) = k.tile_pipeline() {
                    saw_mma = true;
                    assert_eq!(tp.mma.m, 32);
                    assert_eq!(tp.tile_m, 32, "M={m}: NAX TilePipelineSpec.tile_m must be 32");
                    for gn in &k.graph().nodes {
                        if let ScheduledNodeKind::Contract {
                            tile_m,
                            tile_n,
                            tile_k,
                            ..
                        } = &gn.kind
                        {
                            assert_eq!(*tile_m, tp.tile_m, "M={m}: Contract.tile_m must equal tp.tile_m");
                            assert_eq!(*tile_n, tp.tile_n, "M={m}: Contract.tile_n must equal tp.tile_n");
                            assert_eq!(*tile_k, tp.tile_k, "M={m}: Contract.tile_k must equal tp.tile_k");
                        }
                    }
                    // Verify CoordinateMap CtaTiled Y tile_size also agrees with tile_m == 32.
                    for (_, binding) in &k.coordinate_map().bindings {
                        if let AxisBinding::CtaTiled {
                            dim: crate::GpuAxisDim::Y,
                            tile_size,
                            ..
                        } = *binding
                        {
                            assert_eq!(
                                tile_size, 32,
                                "M={m}: CoordinateMap Y CtaTiled tile_size must be 32 (covering rows 0..{m})"
                            );
                        }
                    }
                }
            }
            assert!(saw_mma, "M={m}: expected NAX MMA TilePipelineSpec on dense_expand");
        }
    }

    #[test]
    fn cuda_sm121_open_ended_long_prefill_m567_stays_on_tensor_core_mma() {
        use seismic_lang::checked::{check_source, SourceFile};
        use seismic_lang::entry::ElementBindings;
        use seismic_lang::registry::{dense, representation};
        use seismic_loop_ir::lift::try_lift_entry_with_statics;
        use seismic_loop_ir::{AdmitContract, SymExpr};
        use seismic_operand::{BackendTarget, TargetCapabilities};
        use crate::{
            schedule_program_with_options, verify_artifact, AxisBinding, DispatchGrid, GpuAxisDim,
            ScheduleProgramOptions, StepNode,
        };

        let mut sources = seismic_std::sources();
        sources.push(SourceFile {
            path: "llama3_8b_sm121_long_prefill.seismic".into(),
            text: r#"
fn dense_expand_sm121[M, H, F](
    x: &tensor[M, H] A,
    gate_w: &tensor[F, H] W,
    up_w: &tensor[F, H] W,
    out: &mut tensor[M, F] A,
):
    let mut gate = tensor[M, F] f32
    let mut up = tensor[M, F] f32
    linear(x, gate_w, gate)
    linear(x, up_w, up)
    parallel for row in 0..M:
        parallel for col in 0..F:
            let g = gate[row, col]
            out[row, col] = (g / (1.0 + exp(-g))) * up[row, col]

fn dense_output_sm121[M, F, H](
    x: &tensor[M, F] A,
    down_w: &tensor[H, F] W,
    out: &mut tensor[M, H] f32,
):
    linear(x, down_w, out)

fn attention_project_sm121[M, H, Q](
    x: &tensor[M, H] A,
    q_w: &tensor[Q, H] W,
    out: &mut tensor[M, Q] f32,
):
    linear(x, q_w, out)
"#
            .to_string(),
        });

        let module = check_source(sources).expect("check llama3_8b_sm121_long_prefill");
        let q4k = representation("q4k@mma16").expect("q4k@mma16");
        let mma_f16 = MmaSpec {
            m: 16,
            n: 8,
            k: 16,
            a: MmaElem::F16,
            b: MmaElem::F16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let mma_bf16 = MmaSpec {
            m: 16,
            n: 8,
            k: 16,
            a: MmaElem::BF16,
            b: MmaElem::BF16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let target = TargetContext {
            name: "cuda-sm121-gb10".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 49_152,
            max_smem_bytes_per_sm: 101_376,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65_536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![
                mma_f16,
                mma_bf16,
                MmaSpec {
                    m: 16,
                    n: 8,
                    k: 8,
                    a: MmaElem::TF32,
                    b: MmaElem::TF32,
                    acc: MmaElem::F32,
                    block_scaled: false,
                },
                MmaSpec {
                    m: 16,
                    n: 8,
                    k: 32,
                    a: MmaElem::S8,
                    b: MmaElem::S8,
                    acc: MmaElem::S32,
                    block_scaled: false,
                },
                crate::SM120_NVFP4_MMA,
            ],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: Some([2_147_483_647, 65_535, 65_535]),
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 121,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 567,
        };

        let cases: &[(&str, &[(&str, u64)], usize)] = &[
            ("dense_expand_sm121", &[("H", 4096), ("F", 14336)], 2),
            ("dense_output_sm121", &[("F", 14336), ("H", 4096)], 1),
            ("attention_project_sm121", &[("H", 4096), ("Q", 4096)], 1),
        ];

        for &(entry_name, static_pairs, expected_mma_kernels) in cases {
            let info = module
                .entries()
                .iter()
                .find(|e| e.name == entry_name)
                .unwrap_or_else(|| panic!("missing entry {entry_name}"));
            let bindings = ElementBindings::new()
                .bind("A", dense(DType::F16))
                .bind("W", q4k);
            let entry = module.entry(info.id, &bindings).expect("instantiate");
            let statics: std::collections::BTreeMap<String, u64> = static_pairs
                .iter()
                .map(|&(k, v)| (k.to_string(), v))
                .collect();
            let prog = try_lift_entry_with_statics(&entry, AdmitContract::Standard, &statics)
                .expect("lift");

            // Open-ended long-prefill bucket `129..` (M=567): MUST keep Tensor Core MMA
            // by linearizing `(tile_n, tile_m)` onto `grid.x` with `grid.y = 1, grid.z = 1`
            // instead of demoting off Tensor Core MMA onto scalar MRW!
            let opts = ScheduleProgramOptions::for_tests().with_row_range(129..u64::MAX);
            let art = schedule_program_with_options(&prog, &target, caps, &opts)
                .unwrap_or_else(|e| panic!("{entry_name} M=567 schedule failed: {e}"));
            verify_artifact(&art).unwrap_or_else(|e| panic!("{entry_name} verify failed: {e}"));

            let mut mma_kernels = 0usize;
            for node in art.step_graph().nodes() {
                let StepNode::Kernel(k) = node else { continue };
                if let Some(tp) = k.tile_pipeline() {
                    mma_kernels += 1;
                    assert_eq!(tp.mma, mma_bf16, "{entry_name}: expected m16n8k16 BF16 Tensor Core MMA");
                    assert!(
                        tp.smem_layout.total_bytes <= target.max_smem_bytes_per_cta,
                        "{entry_name}: SMEM {} exceeds cap {}",
                        tp.smem_layout.total_bytes,
                        target.max_smem_bytes_per_cta
                    );
                    if let DispatchGrid::Direct([_gx, gy, gz]) = k.grid() {
                        assert_eq!(*gy, SymExpr::Const(1), "{entry_name}: unbounded M must linearize onto grid.x with grid.y=1");
                        assert_eq!(*gz, SymExpr::Const(1), "{entry_name}: grid.z must be 1");
                    } else {
                        panic!("{entry_name}: expected Direct grid");
                    }
                    assert!(
                        k.coordinate_map().bindings.iter().any(|(_, b)| matches!(
                            b,
                            AxisBinding::CtaLinearized {
                                dim: GpuAxisDim::X,
                                ..
                            }
                        )),
                        "{entry_name}: expected CtaLinearized(X) coordinate binding for unbounded M MMA"
                    );
                }
            }
            assert_eq!(
                mma_kernels, expected_mma_kernels,
                "{entry_name} (row_range=129.., M=567) must keep all {expected_mma_kernels} Tensor Core MMA kernels"
            );
        }
    }

    #[test]
    fn nax_swar_smem_b_stage_budget_honors_epilogue_single_authority() {
        let mma_f16 = MmaSpec {
            m: 32,
            n: 32,
            k: 16,
            a: MmaElem::F16,
            b: MmaElem::F16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Metal {
                gpu_family: 10,
                has_simdgroup_matrix: true,
                has_nax_int8: true,
                has_bf16: true,
            },
            batch_m: 64,
        };
        let a_fmt = OperandFormat::from_registry_name("f16").expect("f16");
        let b_fmt = OperandFormat::from_registry_name("gguf_q4_0").expect("gguf_q4_0");
        let a_recipe = ExecutableOperandRecipe::try_new(
            a_fmt,
            OperandView::DirectNative(MmaElem::F16),
            None,
            DecodePlacement::InRegister,
            Some(mma_f16),
            None,
            vec![],
            false,
        )
        .expect("a recipe");
        let b_recipe = ExecutableOperandRecipe::try_new(
            b_fmt,
            OperandView::SwarPacked {
                bits: 4,
                magic_bias: 0x6400_6400,
                target: seismic_operand::PackedFloat::F16x2,
                needs_prmt: false,
            },
            None,
            DecodePlacement::SharedTile,
            Some(mma_f16),
            None,
            vec![],
            false,
        )
        .expect("b recipe");

        let graph = ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::Contract {
                    stmts: vec![],
                    recipes: vec![(TensorId(0), a_recipe), (TensorId(1), b_recipe)],
                    tile_m: 64,
                    tile_n: 64,
                    tile_k: 32,
                    stages: 2,
                    use_cp_async: false,
                    streaming_loads: false,
                    smem_swizzle: None,
                },
                mapping: ExecutionMapping::GpuSimt {
                    cta_axes: [0, 1, 2],
                    warp_axis: 0,
                    lane_axis: 1,
                },
                outputs: vec![crate::ResultEdge {
                    val: seismic_loop_ir::ValId(0),
                    residency: ValueResidency::Shared {
                        smem_offset: 0,
                        layout: seismic_operand::LinearLayoutF2::smem_xor_swizzle_32x4b(),
                    },
                    consumers: vec![],
                }],
            }],
        };

        let hints = PipelineOperandHints {
            static_k: Some(128),
            ..PipelineOperandHints::default()
        };

        // 1. Plenty of SMEM: commits 2 B stages + fused epilogue cleanly.
        let mut target = sm120_ctx(64 * 1024);
        target.supported_mmas = vec![mma_f16];
        let test_physics = TargetPhysics::reference_for_tests();
        let spec2 = derive_tile_pipeline_spec_with_hints(
            &graph,
            [256, 1, 1],
            &target,
            caps,
            &test_physics,
            hints.clone(),
        )
                .expect("NAX SwarToSmem with 64 KiB cap");
        assert!(matches!(
            spec2.a_load,
            TileAsyncLoadKind::DirectDeviceTensor { .. }
        ));
        assert_eq!(spec2.stage_count, 2);
        let b_stage = spec2.smem_layout.b_code_stage_bytes;
        let epi = spec2.smem_layout.epilogue_stage_bytes;
        assert!(b_stage > 0 && epi > 0);
        assert_eq!(spec2.smem_layout.epilogue_stage_offset, Some(b_stage * 2));
        assert_eq!(spec2.smem_layout.total_bytes, b_stage * 2 + epi);

        // 2. Tight SMEM (`b_stage + epi <= cap < 2 * b_stage + epi`): MUST commit
        //    1 B stage + epilogue, NEVER 2 B stages.
        target.max_smem_bytes_per_cta = b_stage + epi;
        let spec1 = derive_tile_pipeline_spec_with_hints(
            &graph,
            [256, 1, 1],
            &target,
            caps,
            &test_physics,
            hints,
        )
                .expect("NAX SwarToSmem with tight 1-stage+epilogue cap");
        assert!(matches!(
            spec1.a_load,
            TileAsyncLoadKind::DirectDeviceTensor { .. }
        ));
        assert_eq!(spec1.stage_count, 1);
        assert_eq!(spec1.smem_layout.epilogue_stage_offset, Some(b_stage));
        assert_eq!(spec1.smem_layout.total_bytes, b_stage + epi);
        assert!(spec1.smem_layout.total_bytes <= target.max_smem_bytes_per_cta);
    }

    #[test]
    fn md6q9t_5_single_owner_physical_smem_parity_dense_8x8x8_and_resident_mma16() {
        use seismic_operand::{
            BackendTarget, DecodePlacement, ExecutableOperandRecipe, MmaElem, MmaSpec,
            OperandFormat, OperandView, TargetCapabilities,
        };
        use crate::{ExecutionMapping, ScheduledNode};
        use seismic_loop_ir::{TensorId, WorkDomainId};

        // 1. Dense uniform staged 8×8×8 F16 at depth 2:
        //    8 rows × 16 B = 128 B raw, clamped to 256 B per operand by
        //    `compute_operand_stage_smem_layout(min_interleaved_bytes = 256)`.
        //    At stage_count = 2: 2 × (256 + 256) = 1024 B (matching `PrefillOperandStage::new`).
        let mma_8x8x8 = MmaSpec {
            m: 8,
            n: 8,
            k: 8,
            a: MmaElem::F16,
            b: MmaElem::F16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let f16_fmt = OperandFormat::from_registry_name("f16").expect("f16");
        let f16_recipe = ExecutableOperandRecipe::try_new(
            f16_fmt,
            OperandView::DirectNative(MmaElem::F16),
            None,
            DecodePlacement::SharedTile,
            Some(mma_8x8x8),
            None,
            vec![],
            false,
        )
        .expect("f16 recipe");
        let graph_8x8x8 = ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::Contract {
                    stmts: vec![],
                    recipes: vec![(TensorId(0), f16_recipe.clone()), (TensorId(1), f16_recipe)],
                    tile_m: 8,
                    tile_n: 8,
                    tile_k: 8,
                    stages: 2,
                    use_cp_async: false,
                    streaming_loads: false,
                    smem_swizzle: None,
                },
                mapping: ExecutionMapping::GpuSimt {
                    cta_axes: [0, 1, 2],
                    warp_axis: 0,
                    lane_axis: 1,
                },
                outputs: vec![],
            }],
        };
        let mut target = sm120_ctx(32 * 1024);
        target.supported_mmas = vec![mma_8x8x8];
        let metal_caps = TargetCapabilities {
            backend: BackendTarget::Metal {
                gpu_family: 9,
                has_simdgroup_matrix: true,
                has_bf16: true,
                has_nax_int8: false,
            },
            batch_m: 32,
        };
        let spec_8x8x8 = derive_tile_pipeline_spec_with_hints(
            &graph_8x8x8,
            [32, 1, 1],
            &target,
            metal_caps,
            &TargetPhysics::reference_for_tests(),
            PipelineOperandHints::default(),
        )
        .expect("8x8x8 F16 depth-2 pipeline");
        let direct_a = compute_operand_stage_smem_layout(PhysicalOperandSmemQuery {
            tile_rows: 8,
            smem_rows: 8,
            eff_tile_k: 8,
            k_substeps: 1,
            split_k_substeps_in_smem: false,
            use_cp_async: false,
            base_aligned_16b: true,
            min_interleaved_bytes: 256,
            elems_per_block: 1,
            bytes_per_block: 2,
            resident: None,
        })
        .expect("direct A layout");
        assert_eq!(direct_a.total_stage_bytes(), 256);
        assert_eq!(spec_8x8x8.stage_count, 2);
        assert_eq!(spec_8x8x8.smem_layout.a_code_stage_bytes, 256);
        assert_eq!(spec_8x8x8.smem_layout.b_code_stage_bytes, 256);
        assert_eq!(
            spec_8x8x8.smem_layout.total_bytes,
            2 * (direct_a.total_stage_bytes() + direct_a.total_stage_bytes()),
            "md6q9t #5: dense 8x8x8 F16 depth 2 must price 1024 B matching PrefillOperandStage::new"
        );
        assert_eq!(spec_8x8x8.smem_layout.total_bytes, 1024);

        // 2. ResidentMma16 base_aligned_16b parity:
        //    When `base_aligned_16b` flips true -> false, `scale_use_cp_async` flips off
        //    and `scale_stage_bytes` shrinks identically in `compute_operand_stage_smem_layout`
        //    and `derive_tile_pipeline_spec_with_hints`.
        let nvfp4_mma16 = OperandFormat::from_registry_name("nvfp4g16a4@mma16")
            .expect("nvfp4g16a4@mma16");
        let geom = nvfp4_mma16
            .resident_row_geometry(256)
            .expect("resident_row_geometry");
        let aligned_layout = compute_operand_stage_smem_layout(PhysicalOperandSmemQuery {
            tile_rows: 32,
            smem_rows: 32,
            eff_tile_k: 64,
            k_substeps: 1,
            split_k_substeps_in_smem: false,
            use_cp_async: true,
            base_aligned_16b: true,
            min_interleaved_bytes: 256,
            elems_per_block: nvfp4_mma16.elems_per_block(),
            bytes_per_block: nvfp4_mma16.bytes_per_block(),
            resident: Some(geom),
        })
        .expect("aligned ResidentMma16");
        let unaligned_layout = compute_operand_stage_smem_layout(PhysicalOperandSmemQuery {
            tile_rows: 32,
            smem_rows: 32,
            eff_tile_k: 64,
            k_substeps: 1,
            split_k_substeps_in_smem: false,
            use_cp_async: true,
            base_aligned_16b: false,
            min_interleaved_bytes: 256,
            elems_per_block: nvfp4_mma16.elems_per_block(),
            bytes_per_block: nvfp4_mma16.bytes_per_block(),
            resident: Some(geom),
        })
        .expect("unaligned ResidentMma16");
        assert_eq!(aligned_layout.kind, PhysicalOperandSmemKind::ResidentMma16);
        assert_eq!(unaligned_layout.kind, PhysicalOperandSmemKind::ResidentMma16);
        assert!(
            aligned_layout.scale_use_cp_async && !unaligned_layout.scale_use_cp_async,
            "md6q9t #5: ResidentMma16 scale_use_cp_async must honor base_aligned_16b"
        );
        assert!(
            aligned_layout.scale_stage_bytes > unaligned_layout.scale_stage_bytes,
            "md6q9t #5: aligned ResidentMma16 stages full superblock scales ({} > {})",
            aligned_layout.scale_stage_bytes,
            unaligned_layout.scale_stage_bytes
        );

        let nvfp4_mma = MmaSpec {
            m: 16,
            n: 8,
            k: 64,
            a: MmaElem::NvFp4,
            b: MmaElem::NvFp4,
            acc: MmaElem::F32,
            block_scaled: true,
        };
        let b_recipe = ExecutableOperandRecipe::try_new(
            nvfp4_mma16,
            OperandView::DirectNative(MmaElem::NvFp4),
            None,
            DecodePlacement::SharedTile,
            Some(nvfp4_mma),
            None,
            vec![],
            false,
        )
        .expect("nvfp4 mma16 recipe");
        let a_recipe = ExecutableOperandRecipe::try_new(
            OperandFormat::from_registry_name("f16").expect("f16"),
            OperandView::DirectNative(MmaElem::F16),
            None,
            DecodePlacement::InRegister,
            None,
            None,
            vec![],
            false,
        )
        .expect("f16 a recipe");
        let graph_mma16 = ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::Contract {
                    stmts: vec![],
                    recipes: vec![(TensorId(0), a_recipe), (TensorId(1), b_recipe)],
                    tile_m: 16,
                    tile_n: 32,
                    tile_k: 64,
                    stages: 2,
                    use_cp_async: true,
                    streaming_loads: false,
                    smem_swizzle: None,
                },
                mapping: ExecutionMapping::GpuSimt {
                    cta_axes: [0, 1, 2],
                    warp_axis: 0,
                    lane_axis: 1,
                },
                outputs: vec![],
            }],
        };
        let mut sm89_target = sm120_ctx(64 * 1024);
        sm89_target.supported_mmas = vec![nvfp4_mma];
        let cuda_caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 89,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 64,
        };
        let spec_aligned = derive_tile_pipeline_spec_with_hints(
            &graph_mma16,
            [128, 1, 1],
            &sm89_target,
            cuda_caps,
            &TargetPhysics::reference_for_tests(),
            PipelineOperandHints {
                static_k: Some(256),
                b_base_unaligned_16b: false,
                ..PipelineOperandHints::default()
            },
        )
        .expect("aligned ResidentMma16 pipeline");
        let spec_unaligned = derive_tile_pipeline_spec_with_hints(
            &graph_mma16,
            [128, 1, 1],
            &sm89_target,
            cuda_caps,
            &TargetPhysics::reference_for_tests(),
            PipelineOperandHints {
                static_k: Some(256),
                b_base_unaligned_16b: true,
                ..PipelineOperandHints::default()
            },
        )
        .expect("unaligned ResidentMma16 pipeline");
        assert_eq!(
            spec_aligned.smem_layout.b_code_stage_bytes,
            aligned_layout.total_stage_bytes(),
            "md6q9t #5: aligned ResidentMma16 pipeline B stage bytes must match single-owner layout"
        );
        assert_eq!(
            spec_unaligned.smem_layout.b_code_stage_bytes,
            unaligned_layout.total_stage_bytes(),
            "md6q9t #5: unaligned ResidentMma16 pipeline B stage bytes must match single-owner layout"
        );
    }

    #[test]
    fn non_4b_aligned_substep_bytes_disable_smem_k_substep_split() {
        // q6k@mma16 (row_tile_bytes = 212, k_substeps = 2 -> 106 % 4 != 0) and
        // q8g32s@mma16 (row_tile_bytes = 36, k_substeps = 2 -> 18 % 4 != 0) on
        // CUDA sm_120/sm_121 must keep `smem_k_substeps = 1` so codegen's
        // `emit_tile_stage_copy_padded` 4-byte copy_width invariant holds.
        for (name, eff_tile_k, elems_per_block, bytes_per_block) in [
            ("q6k@mma16", 32u32, 256u32, 212u32),
            ("q8g32s@mma16", 32u32, 32u32, 36u32),
        ] {
            let layout = compute_operand_stage_smem_layout(PhysicalOperandSmemQuery {
                tile_rows: 64,
                smem_rows: 64,
                eff_tile_k,
                k_substeps: 2,
                split_k_substeps_in_smem: true,
                use_cp_async: true,
                base_aligned_16b: true,
                min_interleaved_bytes: 256,
                elems_per_block,
                bytes_per_block,
                resident: None,
            })
            .unwrap_or_else(|e| panic!("{name} layout must succeed: {e}"));
            assert_eq!(
                layout.smem_k_substeps, 1,
                "{name}: row_tile_bytes={bytes_per_block} / 2 is not 4B-aligned, so smem_k_substeps must be 1"
            );
            assert_eq!(layout.code_tile_bytes, bytes_per_block);
        }

        // Dense F16 (row_tile_bytes = 64, k_substeps = 2 -> 32 % 4 == 0) still splits.
        let dense = compute_operand_stage_smem_layout(PhysicalOperandSmemQuery {
            tile_rows: 64,
            smem_rows: 64,
            eff_tile_k: 32,
            k_substeps: 2,
            split_k_substeps_in_smem: true,
            use_cp_async: true,
            base_aligned_16b: true,
            min_interleaved_bytes: 256,
            elems_per_block: 1,
            bytes_per_block: 2,
            resident: None,
        })
        .expect("dense F16 layout");
        assert_eq!(dense.smem_k_substeps, 2);
    }

    #[test]
    fn sm121_q4k_q6k_mma16_register_budget_fits_without_spill() {
        use crate::{schedule_program_with_options, AdmitContract, ScheduleProgramOptions, StepNode};
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;
        use seismic_lang::registry::{dense, representation};
        use seismic_loop_ir::lift::try_lift_entry_with_statics;

        let sources = SourceSet::new(vec![SourceFile {
            path: "sm121_q4k_reg_budget.seismic".to_string(),
            text: r#"
fn dense_output_reg_test[M, F, H](
    x: &tensor[M, F] A,
    w: &tensor[H, F] W,
    out: &mut tensor[M, H] f32,
):
    parallel for row in 0..M:
        parallel for col in 0..H:
            let mut acc = f32(0.0)
            for k in 0..F:
                acc = acc + f32(x[row, k]) * f32(w[col, k])
            out[row, col] = acc

fn attention_project_reg_test[M, H, Q](
    x: &tensor[M, H] A,
    wq: &tensor[Q, H] W,
    out: &mut tensor[M, Q] f32,
):
    parallel for row in 0..M:
        parallel for col in 0..Q:
            let mut acc = f32(0.0)
            for k in 0..H:
                acc = acc + f32(x[row, k]) * f32(wq[col, k])
            out[row, col] = acc
"#
            .to_string(),
        }]);
        let module = check_source(sources).expect("check sm121_q4k_reg_budget");
        let target = TargetContext {
            name: "cuda-sm121-gb10-99k".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 32,
            max_smem_bytes_per_cta: 99 * 1024,
            max_smem_bytes_per_sm: 100 * 1024,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65_536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![
                MmaSpec {
                    m: 16,
                    n: 8,
                    k: 16,
                    a: MmaElem::F16,
                    b: MmaElem::F16,
                    acc: MmaElem::F32,
                    block_scaled: false,
                },
                MmaSpec {
                    m: 16,
                    n: 8,
                    k: 16,
                    a: MmaElem::BF16,
                    b: MmaElem::BF16,
                    acc: MmaElem::F32,
                    block_scaled: false,
                },
            ],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: Some([2_147_483_647, 65_535, 65_535]),
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 121,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 567,
        };
        let opts = ScheduleProgramOptions::for_tests().with_row_range(129..u64::MAX);

        for (entry_name, fmt_name, statics) in [
            ("dense_output_reg_test", "q4k@mma16", &[("F", 14336u64), ("H", 4096u64)][..]),
            ("dense_output_reg_test", "q6k@mma16", &[("F", 14336u64), ("H", 4096u64)][..]),
            ("attention_project_reg_test", "q4k@mma16", &[("H", 4096u64), ("Q", 4096u64)][..]),
        ] {
            let info = module
                .entries()
                .iter()
                .find(|e| e.name == entry_name)
                .unwrap_or_else(|| panic!("missing {entry_name}"));
            let w_repr = representation(fmt_name).expect(fmt_name);
            let bindings = ElementBindings::new()
                .bind("A", dense(DType::F16))
                .bind("W", w_repr);
            let entry = module.entry(info.id, &bindings).expect("instantiate");
            let static_map: std::collections::BTreeMap<String, u64> = statics
                .iter()
                .map(|&(k, v)| (k.to_string(), v))
                .collect();
            let prog = try_lift_entry_with_statics(&entry, AdmitContract::Standard, &static_map)
                .expect("lift");
            let art = schedule_program_with_options(&prog, &target, caps, &opts)
                .unwrap_or_else(|e| panic!("{entry_name}/{fmt_name} schedule failed: {e}"));
            let mut found = false;
            for node in art.step_graph().nodes() {
                let StepNode::Kernel(k) = node else { continue };
                let Some(tp) = k.tile_pipeline() else { continue };
                found = true;
                assert_eq!(tp.tile_k, 64, "{entry_name}/{fmt_name}: physical Mma16 tile_k must be 64");
                assert_eq!(tp.tile_n, 64, "{entry_name}/{fmt_name}: tile_n must be 64");
                let (wm, wn) = match tp.warp_split {
                    WarpRoleSplit::Uniform { warps_m, warps_n } => (warps_m, warps_n),
                    WarpRoleSplit::ProducerConsumer { warps_m, warps_n, .. } => (warps_m, warps_n),
                };
                let m_passes = tp.tile_m.div_ceil(wm * tp.mma.m);
                let n_passes = tp.tile_n.div_ceil(wn * tp.mma.n);
                let regs_per_frag = (tp.mma.m * tp.mma.n).div_ceil(32);
                let est_regs = m_passes * n_passes * regs_per_frag + 4 + 2 * n_passes + 48;
                assert!(
                    est_regs <= target.max_regs_per_thread,
                    "{entry_name}/{fmt_name}: tile=({},{},{}) warps=({},{}) est_regs={} exceeds max_regs_per_thread={}",
                    tp.tile_m,
                    tp.tile_n,
                    tp.tile_k,
                    wm,
                    wn,
                    est_regs,
                    target.max_regs_per_thread
                );
                let block_threads = k.block()[0] * k.block()[1] * k.block()[2];
                let min_ctas = k.budget().min_ctas_per_sm.max(1);
                let sm_reg_cap = target.max_regs_per_sm / (block_threads * min_ctas);
                assert!(
                    est_regs <= sm_reg_cap,
                    "{entry_name}/{fmt_name}: est_regs={} exceeds SM launch-bound cap {} (block={}, min_ctas={})",
                    est_regs,
                    sm_reg_cap,
                    block_threads,
                    min_ctas
                );
            }
            assert!(found, "{entry_name}/{fmt_name} must attach MMA TilePipelineSpec");
        }
    }

    #[test]
    fn vulkan_rdna3_q8g32s_s8_mma_admits_quantized_int8_group_fold() {
        use crate::{schedule_program_with_options, AdmitContract, ScheduleProgramOptions, StepNode};
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;
        use seismic_lang::registry::{dense, representation};
        use seismic_loop_ir::lift::try_lift_entry_with_statics;

        let sources = SourceSet::new(vec![SourceFile {
            path: "rdna3_q8_s8_mma.seismic".to_string(),
            text: r#"
fn q8_linear_rdna3[M, N, K](
    x: &tensor[M, K] A,
    w: &tensor[N, K] W,
    out: &mut tensor[M, N] f32,
):
    parallel for row in 0..M:
        parallel for col in 0..N:
            let mut acc = f32(0.0)
            for k in 0..K:
                acc = acc + f32(x[row, k]) * f32(w[col, k])
            out[row, col] = acc
"#
            .to_string(),
        }]);
        let module = check_source(sources).expect("check rdna3_q8_s8_mma");
        let info = module
            .entries()
            .iter()
            .find(|e| e.name == "q8_linear_rdna3")
            .expect("entry");
        let q8 = representation("q8g32s@rows16").expect("q8g32s@rows16");
        let bindings = ElementBindings::new()
            .bind("A", dense(DType::F16))
            .bind("W", q8);
        let entry = module.entry(info.id, &bindings).expect("instantiate");
        let statics: std::collections::BTreeMap<String, u64> =
            [("N".to_string(), 2048), ("K".to_string(), 2048)]
                .into_iter()
                .collect();
        let prog =
            try_lift_entry_with_statics(&entry, AdmitContract::Standard, &statics).expect("lift");

        let mma_f16 = MmaSpec {
            m: 16,
            n: 16,
            k: 16,
            a: MmaElem::F16,
            b: MmaElem::F16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let mma_s8 = MmaSpec {
            m: 16,
            n: 16,
            k: 16,
            a: MmaElem::S8,
            b: MmaElem::S8,
            acc: MmaElem::S32,
            block_scaled: false,
        };
        let target = TargetContext {
            name: "vulkan-rdna3-v710".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 65_536,
            max_smem_bytes_per_sm: 65_536,
            max_regs_per_thread: 256,
            max_regs_per_sm: 65_536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 64],
            supported_mmas: vec![mma_f16, mma_s8],
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: Some([65_535, 65_535, 65_535]),
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Vulkan {
                subgroup_size: 32,
                has_coop_mat: true,
                has_int8_coop_mat: true,
                has_int_dot: true,
                has_bf16: true,
            },
            batch_m: 388,
        };
        let opts = ScheduleProgramOptions::for_tests().with_admit_quantized_act_i8(true);
        // 1. With both F16 WMMA and opaque-layout S8 CoopMat (`s32_fold_in_registers = false`),
        //    RDNA3 selects register-accumulated F16 WMMA (16 B/elem vs 25 B/elem + 2 barriers/group).
        let art_both = schedule_program_with_options(&prog, &target, caps, &opts)
            .expect("schedule RDNA3 Q8 with F16+S8");
        let tp_both = art_both
            .step_graph()
            .nodes()
            .iter()
            .find_map(|n| match n {
                StepNode::Kernel(k) => k.tile_pipeline(),
                _ => None,
            })
            .expect("RDNA3 Q8 must attach TilePipelineSpec");
        assert_eq!(
            tp_both.mma, mma_f16,
            "opaque-layout Vulkan RDNA3 must prefer register-accumulated F16 WMMA over SMEM-staged S8 fold"
        );

        // 2. When only S8 CoopMat is advertised, the S8 group-fold pipeline still prices cleanly.
        let mut s8_only_target = target.clone();
        s8_only_target.supported_mmas = vec![mma_s8];
        let art = schedule_program_with_options(&prog, &s8_only_target, caps, &opts)
            .expect("schedule RDNA3 Q8 S8-only MMA");
        let tp = art
            .step_graph()
            .nodes()
            .iter()
            .find_map(|n| match n {
                StepNode::Kernel(k) => k.tile_pipeline(),
                _ => None,
            })
            .expect("RDNA3 Q8 S8-only must attach TilePipelineSpec");
        assert_eq!(tp.mma, mma_s8, "must select 16x16x16 S8->S32 MMA when only S8 is available");
        assert_eq!(tp.tile_k, 32, "Q8_0 group_elems=32 requires tile_k=32");
        assert_eq!(tp.k_substeps, 2, "tile_k=32 / mma.k=16 requires 2 k_substeps");
        assert!(
            matches!(
                tp.b_dequant,
                InlineDequantStage::QuantizedInt8GroupFold {
                    group_elems: 32,
                    code_multiplier: 1,
                    has_min_bias: false,
                    s32_fold_in_registers: false,
                    ..
                }
            ),
            "expected QuantizedInt8GroupFold(group_elems=32, s32_fold_in_registers=false), got {:?}",
            tp.b_dequant
        );
    }

    #[test]
    fn short_conv_project_m41_q8g32s_rows32_metal_nax_32kib_fits() {
        use seismic_lang::checked::{check_source, SourceFile};
        use seismic_lang::entry::ElementBindings;
        use seismic_lang::registry::{dense, representation};
        use seismic_loop_ir::{lift_entry, AdmitContract};
        use seismic_operand::{BackendTarget, TargetCapabilities};
        use crate::{schedule_program_with_options, verify_artifact, ScheduleProgramOptions, StepNode};

        let mut sources = seismic_std::sources();
        sources.push(SourceFile {
            path: "short_conv_project_nax.seismic".into(),
            text: r#"
fn short_conv_project[M, H, CH](
    residual: &tensor[M, H] f32,
    norm: &tensor[H] NW,
    b_weight: &tensor[CH, H] BW,
    c_weight: &tensor[CH, H] CW,
    x_weight: &tensor[CH, H] XW,
    eps: f32) -> tensor[M, 2 * CH] f32 where operands(BW) == operands(CW) and operands(BW) == operands(XW):
    let mut normalized = tensor[M, H] A
    let mut b_sum = tensor[M, CH] f32
    let mut c_sum = tensor[M, CH] f32
    let mut x_sum = tensor[M, CH] f32
    let mut result = tensor[M, 2 * CH] f32
    rms_norm(residual, norm, normalized, eps)
    linear(normalized, b_weight, b_sum)
    linear(normalized, c_weight, c_sum)
    linear(normalized, x_weight, x_sum)
    parallel for row in 0..M:
        parallel for channel in 0..CH:
            result[row, channel] = b_sum[row, channel] * x_sum[row, channel]
            result[row, CH + channel] = c_sum[row, channel]
    return result
"#
            .to_string(),
        });

        let module = check_source(sources).expect("check short_conv_project");
        let info = module
            .entries()
            .iter()
            .find(|e| e.name == "short_conv_project")
            .expect("short_conv_project entry");
        let q8 = representation("q8g32s@rows32").expect("q8g32s@rows32");
        let bindings = ElementBindings::new()
            .bind("A", dense(DType::F16))
            .bind("NW", dense(DType::F32))
            .bind("BW", q8)
            .bind("CW", q8)
            .bind("XW", q8);
        let entry = module.entry(info.id, &bindings).expect("instantiate");
        let prog = lift_entry(&entry, AdmitContract::Standard);

        let nax_s8 = MmaSpec {
            m: 32,
            n: 32,
            k: 32,
            a: MmaElem::S8,
            b: MmaElem::S8,
            acc: MmaElem::S32,
            block_scaled: false,
        };
        let nax_f16 = MmaSpec {
            m: 32,
            n: 32,
            k: 32,
            a: MmaElem::F16,
            b: MmaElem::F16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let nax_bf16 = MmaSpec {
            m: 32,
            n: 32,
            k: 32,
            a: MmaElem::BF16,
            b: MmaElem::BF16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let target = TargetContext {
            name: "apple-m5-pro-nax".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 32_768,
            max_smem_bytes_per_sm: 32_768,
            max_regs_per_thread: 128,
            max_regs_per_sm: 32_768,
            reg_alloc_granularity: 4,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![nax_f16, nax_bf16, nax_s8],
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: Some([u32::MAX, u32::MAX, u32::MAX]),
        };

        for (admit_i8, batch_m) in [
            (true, 41u32),
            (true, 64u32),
            (true, 128u32),
            (true, 512u32),
            (false, 41u32),
            (false, 64u32),
            (false, 128u32),
        ] {
            let caps = TargetCapabilities {
                backend: BackendTarget::Metal {
                    gpu_family: 10,
                    has_simdgroup_matrix: true,
                    has_nax_int8: true,
                    has_bf16: true,
                },
                batch_m,
            };
            let opts = ScheduleProgramOptions::for_tests()
                .with_row_range(41..u64::MAX)
                .with_admit_quantized_act_i8(admit_i8);
            let art = schedule_program_with_options(&prog, &target, caps, &opts)
                .unwrap_or_else(|e| {
                    panic!(
                        "short_conv_project (admit_i8={admit_i8}, batch_m={batch_m}) failed: {e:?}"
                    )
                });
            verify_artifact(&art).expect("verify_artifact");
            let mut saw_mma = false;
            for node in art.step_graph().nodes() {
                let StepNode::Kernel(k) = node else { continue };
                if let Some(tp) = k.tile_pipeline() {
                    saw_mma = true;
                    assert!(
                        tp.smem_layout.total_bytes <= target.max_smem_bytes_per_cta,
                        "admit_i8={admit_i8} batch_m={batch_m}: smem {} > 32768",
                        tp.smem_layout.total_bytes
                    );
                }
            }
            assert!(
                saw_mma,
                "admit_i8={admit_i8} batch_m={batch_m}: expected NAX MMA TilePipelineSpec"
            );
        }
    }

    #[test]
    fn m2z3r8_2_s8_accounting_separates_source_a_bytes_and_single_vs_two_pass() {
        // Verify single-pass subwarp quantization predicate matches `contract_pipeline.rs:6181`.
        assert!(uses_single_pass_subwarp_a_quant(32, 32, 128)); // threads_per_row = 8 <= 32
        assert!(uses_single_pass_subwarp_a_quant(16, 32, 128)); // threads_per_row = 4 <= 32
        assert!(!uses_single_pass_subwarp_a_quant(256, 32, 128)); // threads_per_row = 64 > sg 32 -> 2-pass

        let target = TargetContext {
            name: "sm120-m2z3r8-2".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 98_304,
            max_smem_bytes_per_sm: 98_304,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65_536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let physics = TargetPhysics::reference_for_tests();
        let make_s8_spec = |group_elems: u32| TilePipelineSpec {
            mma: MmaSpec {
                m: 16,
                n: 8,
                k: 32,
                a: MmaElem::S8,
                b: MmaElem::S8,
                acc: MmaElem::S32,
                block_scaled: false,
            },
            tile_m: 16,
            tile_n: 32,
            tile_k: 32,
            k_substeps: 1,
            stage_count: 2,
            register_buffered_copy: false,
            a_load: TileAsyncLoadKind::Vector16Copy {
                stage_bytes: 512,
                padded_row_stride_bytes: 32,
                access_mode: AccessMode::Default,
            },
            b_load: TileAsyncLoadKind::Vector16Copy {
                stage_bytes: 1024,
                padded_row_stride_bytes: 32,
                access_mode: AccessMode::Default,
            },
            a_dequant: InlineDequantStage::None,
            b_dequant: InlineDequantStage::QuantizedInt8GroupFold {
                group_elems,
                code_multiplier: 1,
                has_min_bias: false,
                padded_row_stride_bytes: 32,
                s32_fold_in_registers: true,
            },
            warp_split: WarpRoleSplit::Uniform {
                warps_m: 1,
                warps_n: 4,
            },
            cta_swizzle: CtaSwizzlePolicy::None,
            smem_layout: SmemPipelineLayout {
                total_bytes: 3456,
                a_code_offset: 0,
                a_code_stage_bytes: 512,
                a_scale_offset: Some(1024),
                a_scale_stage_bytes: 64,
                b_code_offset: 1152,
                b_code_stage_bytes: 1024,
                b_scale_offset: Some(3200),
                b_scale_stage_bytes: 128,
                mbar_full_offset: None,
                mbar_empty_offset: None,
                s32_stage_offset: None,
                s32_stage_bytes: 0,
                epilogue_stage_offset: None,
                epilogue_stage_bytes: 0,
                a_swizzle: None,
                b_swizzle: None,
            },
            epilogue: EpilogueFusionPolicy::DirectStoreMasked,
            cpu_reg_tile: None,
            contract_map: None,
        };

        let spec_g32 = make_s8_spec(32);
        let s_bf16 =
            score_tile_pipeline_candidate(&spec_g32, 128, 32, Some(2), false, &target, &physics)
                .expect("g32 bf16 score");
        let s_f32 =
            score_tile_pipeline_candidate(&spec_g32, 128, 32, Some(4), false, &target, &physics)
                .expect("g32 f32 score");
        // F32 source A (4 B) must have strictly higher I/O cost than BF16 source A (2 B).
        assert!(
            s_bf16.0 > s_f32.0,
            "m2z3r8 #2: BF16 source A (2 B) must rank better (lower I/O) than F32 source A (4 B): bf16={:?} f32={:?}",
            s_bf16.0,
            s_f32.0
        );

        // 2-pass fallback (group_elems=256 > 4*sg) must cost strictly more I/O than 1-pass (group_elems=32).
        let spec_g256 = make_s8_spec(256);
        let s_2pass =
            score_tile_pipeline_candidate(&spec_g256, 128, 32, Some(2), false, &target, &physics)
                .expect("g256 bf16 score");
        assert!(
            s_bf16.0 > s_2pass.0,
            "m2z3r8 #2: 1-pass subwarp quantization must rank better (lower I/O) than 2-pass fallback: 1pass={:?} 2pass={:?}",
            s_bf16.0,
            s_2pass.0
        );
    }

    #[test]
    fn mksg48_pipeline_scorer_prices_staged_dense_f16_ab_symmetrically() {
        let target = TargetContext {
            name: "sm120-mksg48".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 98_304,
            max_smem_bytes_per_sm: 98_304,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65_536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let physics = TargetPhysics::reference_for_tests();
        let make_dense_f16_spec = |tile_m: u32, tile_n: u32, direct: bool| -> TilePipelineSpec {
            let load = if direct {
                TileAsyncLoadKind::DirectDeviceTensor {
                    access_mode: AccessMode::Default,
                }
            } else {
                TileAsyncLoadKind::CpAsync16 {
                    stage_bytes: 2048,
                    scale_stage_bytes: 0,
                    scale_async: false,
                }
            };
            TilePipelineSpec {
                mma: MmaSpec {
                    m: 16,
                    n: 8,
                    k: 16,
                    a: MmaElem::F16,
                    b: MmaElem::F16,
                    acc: MmaElem::F32,
                    block_scaled: false,
                },
                tile_m,
                tile_n,
                tile_k: 32,
                k_substeps: 2,
                stage_count: 2,
                register_buffered_copy: false,
                a_load: load.clone(),
                b_load: load,
                a_dequant: InlineDequantStage::None,
                b_dequant: InlineDequantStage::None,
                warp_split: WarpRoleSplit::Uniform {
                    warps_m: 2,
                    warps_n: 2,
                },
                cta_swizzle: CtaSwizzlePolicy::None,
                smem_layout: SmemPipelineLayout {
                    total_bytes: 8192,
                    a_code_offset: 0,
                    a_code_stage_bytes: 2048,
                    a_scale_offset: None,
                    a_scale_stage_bytes: 0,
                    b_code_offset: 4096,
                    b_code_stage_bytes: 2048,
                    b_scale_offset: None,
                    b_scale_stage_bytes: 0,
                    mbar_full_offset: None,
                    mbar_empty_offset: None,
                    s32_stage_offset: None,
                    s32_stage_bytes: 0,
                    epilogue_stage_offset: None,
                    epilogue_stage_bytes: 0,
                    a_swizzle: None,
                    b_swizzle: None,
                },
                epilogue: EpilogueFusionPolicy::DirectStoreMasked,
                cpu_reg_tile: None,
                contract_map: None,
            }
        };

        let s_16x64 = score_tile_pipeline_candidate(
            &make_dense_f16_spec(16, 64, false),
            128,
            32,
            Some(2),
            false,
            &target,
            &physics,
        )
        .expect("staged 16x64 score");
        let s_64x16 = score_tile_pipeline_candidate(
            &make_dense_f16_spec(64, 16, false),
            128,
            32,
            Some(2),
            false,
            &target,
            &physics,
        )
        .expect("staged 64x16 score");
        assert_eq!(
            s_16x64.0,
            std::cmp::Reverse(480),
            "staged dense F16 A & B must each bill 6 B/elem (480 / 1024 B/mul)"
        );
        assert_eq!(
            s_16x64.0, s_64x16.0,
            "mksg48: staged dense F16 A & B must have symmetric traffic under (tile_m, tile_n) swap"
        );

        let d_16x64 = score_tile_pipeline_candidate(
            &make_dense_f16_spec(16, 64, true),
            128,
            32,
            Some(2),
            false,
            &target,
            &physics,
        )
        .expect("direct 16x64 score");
        let d_64x16 = score_tile_pipeline_candidate(
            &make_dense_f16_spec(64, 16, true),
            128,
            32,
            Some(2),
            false,
            &target,
            &physics,
        )
        .expect("direct 64x16 score");
        assert_eq!(
            d_16x64.0,
            std::cmp::Reverse(160),
            "direct-loaded dense F16 A & B must each bill 2 B/elem (160 / 1024 B/mul)"
        );
        assert_eq!(
            d_16x64.0, d_64x16.0,
            "mksg48: direct-loaded dense F16 A & B must have symmetric traffic"
        );
    }

    #[test]
    fn s3_smem_placement_only_uses_max_when_lifetimes_proved_disjoint() {
        use crate::{ExecutionMapping, ResultEdge, ScheduledNode};
        use seismic_loop_ir::{TensorId, ValId, WorkDomainId};

        let mma = MmaSpec {
            m: 16,
            n: 8,
            k: 16,
            a: MmaElem::F16,
            b: MmaElem::F16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let f16_fmt = seismic_operand::OperandFormat::from_registry_name("f16").expect("f16");
        let recipe = ExecutableOperandRecipe::try_new(
            f16_fmt,
            OperandView::DirectNative(MmaElem::F16),
            None,
            DecodePlacement::SharedTile,
            Some(mma),
            None,
            vec![],
            false,
        )
        .expect("f16 recipe");
        let make_tp = |pipeline_bytes: u32, epilogue: EpilogueFusionPolicy| TilePipelineSpec {
            mma,
            tile_m: 32,
            tile_n: 32,
            tile_k: 32,
            k_substeps: 2,
            stage_count: 2,
            register_buffered_copy: false,
            a_load: TileAsyncLoadKind::DirectDeviceTensor {
                access_mode: AccessMode::Default,
            },
            b_load: TileAsyncLoadKind::DirectDeviceTensor {
                access_mode: AccessMode::Default,
            },
            a_dequant: InlineDequantStage::None,
            b_dequant: InlineDequantStage::None,
            warp_split: WarpRoleSplit::Uniform {
                warps_m: 1,
                warps_n: 2,
            },
            cta_swizzle: CtaSwizzlePolicy::None,
            smem_layout: SmemPipelineLayout {
                total_bytes: pipeline_bytes,
                ..SmemPipelineLayout::default()
            },
            epilogue,
            cpu_reg_tile: None,
            contract_map: None,
        };

        let contract_node = ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                stmts: vec![],
                recipes: vec![(TensorId(0), recipe.clone()), (TensorId(1), recipe)],
                tile_m: 32,
                tile_n: 32,
                tile_k: 32,
                stages: 2,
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
                residency: ValueResidency::Global(TensorId(2)),
                consumers: vec![],
            }],
        };

        // 1. Single-node contraction with non-zero scratch: lifetimes NOT disjoint -> MUST SUM.
        let single_graph = ScheduledGraph {
            nodes: vec![contract_node.clone()],
        };
        let tp = make_tp(8192, EpilogueFusionPolicy::DirectStoreMasked);
        let placed = reconcile_cta_smem_placement(&single_graph, 4096, Some(&tp), 16384)
            .expect("sum fits in 16 KiB");
        assert!(!placed.lifetimes_proved_disjoint);
        assert_eq!(placed.total_bytes, 4096 + 8192);
        assert_eq!(placed.pipeline_base_offset, 4096);
        assert!(
            reconcile_cta_smem_placement(&single_graph, 4096, Some(&tp), 8192).is_err(),
            "concurrent scratch + pipeline exceeding max_smem_bytes_per_cta must fail closed"
        );

        // 2. Multi-node graph with Shared edge strictly AFTER contraction (node 1 -> node 2):
        //    proves disjoint -> max(4096, 8192) = 8192.
        let empty_block = seismic_loop_ir::Block {
            scope: seismic_loop_ir::ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![],
            yields: vec![],
            local_scratches: vec![],
        };
        let make_post_prod = |consumer: usize| ScheduledNode {
            work_domains: vec![WorkDomainId(1)],
            kind: ScheduledNodeKind::ControlOrScalar {
                block: empty_block.clone(),
            },
            mapping: ExecutionMapping::GpuSimt {
                cta_axes: [0, 1, 2],
                warp_axis: 0,
                lane_axis: 1,
            },
            outputs: vec![ResultEdge {
                val: ValId(20),
                residency: ValueResidency::Shared {
                    smem_offset: 0,
                    layout: seismic_operand::LinearLayoutF2::smem_xor_swizzle_32x4b(),
                },
                consumers: vec![consumer],
            }],
        };
        let post_cons = ScheduledNode {
            work_domains: vec![WorkDomainId(2)],
            kind: ScheduledNodeKind::ControlOrScalar {
                block: empty_block.clone(),
            },
            mapping: ExecutionMapping::GpuSimt {
                cta_axes: [0, 1, 2],
                warp_axis: 0,
                lane_axis: 1,
            },
            outputs: vec![],
        };
        let disjoint_graph = ScheduledGraph {
            nodes: vec![contract_node.clone(), make_post_prod(2), post_cons.clone()],
        };
        let placed_disjoint = reconcile_cta_smem_placement(&disjoint_graph, 4096, Some(&tp), 8192)
            .expect("disjoint scratch + pipeline may overlap via max");
        assert!(placed_disjoint.lifetimes_proved_disjoint);
        assert_eq!(placed_disjoint.total_bytes, 8192);
        assert_eq!(placed_disjoint.pipeline_base_offset, 0);

        // 3. Shared edge spanning ACROSS the contraction (node 0 -> node 2 across contract node 1):
        //    NOT disjoint -> MUST SUM!
        let spanning_graph = ScheduledGraph {
            nodes: vec![make_post_prod(2), contract_node, post_cons],
        };
        let placed_span = reconcile_cta_smem_placement(&spanning_graph, 4096, Some(&tp), 16384)
            .expect("spanning sum fits in 16 KiB");
        assert!(!placed_span.lifetimes_proved_disjoint);
        assert_eq!(placed_span.total_bytes, 4096 + 8192);
    }
}

