//! Physical operand staging shared by contraction construction and native lowering.

use crate::{InlineDequantStage, bank_conflict_padded_stride};
use seismic_lang::types::DType;
use seismic_operand::{
    DecodePlacement, DeviceSpec, ExecutableOperandRecipe, MatrixAtomSpec, MatrixElem, OperandView,
    ResidentCodeOrder, ResidentRowGeometry, ResidentScaleOrder,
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

fn matrix_elem_bytes_u32(elem: MatrixElem) -> u32 {
    MatrixAtomSpec::elem_min_bytes(elem)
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

use crate::planner::{S32FoldStrategy, s32_fold_strategy};

pub(crate) fn derive_operand_dequant_stage(
    recipe: &ExecutableOperandRecipe,
    role: seismic_operand::recipe::MatrixOperandRole,
    mma: &MatrixAtomSpec,
    tile_k: u32,
    target: &DeviceSpec,
) -> Option<InlineDequantStage> {
    let target_elem = match role {
        seismic_operand::recipe::MatrixOperandRole::LhsA => mma.a,
        seismic_operand::recipe::MatrixOperandRole::RhsB => mma.b,
    };
    let is_dense = matches!(
        recipe.format().kind(),
        seismic_lang::registry::RepresentationKind::Dense(_)
    );
    let is_inreg_mma16_fmt = matches!(
        recipe.format().kind(),
        seismic_lang::registry::RepresentationKind::PackedRows(rl)
            if rl.layout == seismic_lang::registry::Layout::Mma16 && !rl.fp4_mma
    );
    match recipe.view() {
        OperandView::DirectNative(elem) => {
            if mma.is_block_scaled() {
                if let Ok(g) = recipe
                    .format()
                    .resident_row_geometry(u64::from(tile_k.max(64)))
                {
                    if let ResidentScaleOrder::Mma16TileFactors { packets_per_sb } = g.scale_order {
                        let scale_tile_bytes =
                            16u32.saturating_mul(packets_per_sb).saturating_mul(4);
                        return Some(InlineDequantStage::BlockScaledNative {
                            packets_per_sb,
                            scale_tile_bytes,
                        });
                    }
                }
            }
            // DD 123 Gap D: quantized formats (`Q8_0` / `q8g32s@rows16`) with
            // `DirectNative(MatrixElem::S8)` still carry per-group scales and must
            // lower through `QuantizedInt8GroupFold` (never raw `Identity`).
            if elem == MatrixElem::S8 && !is_dense {
                let planes = recipe.format().planes();
                let group_elems = planes
                    .map(|p| u32::from(p.group_elems))
                    .unwrap_or_else(|| recipe.format().elems_per_block())
                    .max(1);
                let code_multiplier = planes
                    .and_then(|p| p.exact_signed_i8_multiplier())
                    .unwrap_or(1);
                let has_min_bias = planes.is_some_and(planes_have_min_bias);
                let s32_fold_in_registers = matches!(
                    s32_fold_strategy(mma, target),
                    S32FoldStrategy::NativeRegister | S32FoldStrategy::SubgroupSmemStaged
                );
                let padded_row_stride_bytes = bank_conflict_padded_stride(tile_k);
                return InlineDequantStage::try_quantized_int8_group_fold(
                    group_elems,
                    code_multiplier,
                    has_min_bias,
                    s32_fold_in_registers,
                    padded_row_stride_bytes,
                );
            }
            Some(InlineDequantStage::None)
        }
        OperandView::SwarPacked { .. } | OperandView::NativeUnpack { .. } => {
            let group_elems = recipe.format().elems_per_block().max(1);
            let has_min_bias = recipe
                .format()
                .planes()
                .is_some_and(|p| p.min_offset.is_some());
            Some(match recipe.placement() {
                DecodePlacement::InRegister if is_inreg_mma16_fmt => {
                    InlineDequantStage::SwarToReg {
                        target_mma_elem: target_elem,
                        group_elems,
                        has_min_bias,
                    }
                }
                DecodePlacement::SharedTile
                | DecodePlacement::ProducerWarp
                | DecodePlacement::InRegister => {
                    let elem_bytes = matrix_elem_bytes_u32(target_elem);
                    let padded_row_stride_bytes =
                        bank_conflict_padded_stride(tile_k.saturating_mul(elem_bytes));
                    InlineDequantStage::SwarToSmem {
                        target_mma_elem: target_elem,
                        group_elems,
                        has_min_bias,
                        padded_row_stride_bytes,
                    }
                }
            })
        }
        // The selected B group supplies the scale geometry. There is no
        // pre-existing packed activation to decode.
        OperandView::QuantizeActivationI8 | OperandView::QuantizeActivationNvFp4 => Some(InlineDequantStage::None),
        OperandView::ExactSignedI8 { code_multiplier } => {
            let planes = recipe.format().planes();
            let group_elems = planes
                .map(|p| u32::from(p.group_elems))
                .unwrap_or_else(|| recipe.format().elems_per_block())
                .max(1);
            let has_min_bias = planes.is_some_and(planes_have_min_bias);
            let s32_fold_in_registers = matches!(
                s32_fold_strategy(mma, target),
                S32FoldStrategy::NativeRegister | S32FoldStrategy::SubgroupSmemStaged
            );
            let padded_row_stride_bytes = bank_conflict_padded_stride(tile_k);
            InlineDequantStage::try_quantized_int8_group_fold(
                group_elems,
                code_multiplier,
                has_min_bias,
                s32_fold_in_registers,
                padded_row_stride_bytes,
            )
        }
        // Dense conversion uses the selected MMA operand's floating-point
        // cast during the copy. Shared placement does not imply code planes.
        OperandView::ScalarDecoded(DType::F16 | DType::BF16 | DType::F32)
            if recipe.mma().is_some() && !is_dense =>
        {
            let group_elems = recipe.format().elems_per_block().max(1);
            let has_min_bias = recipe
                .format()
                .planes()
                .is_some_and(|p| p.min_offset.is_some());
            let elem_bytes = matrix_elem_bytes_u32(target_elem);
            let padded_row_stride_bytes =
                bank_conflict_padded_stride(tile_k.saturating_mul(elem_bytes));
            Some(InlineDequantStage::SwarToSmem {
                target_mma_elem: target_elem,
                group_elems,
                has_min_bias,
                padded_row_stride_bytes,
            })
        }
        OperandView::ScalarDecoded(_) | OperandView::PackedLanes { .. } => {
            Some(InlineDequantStage::None)
        }
    }
}

/// Returns `true` when a dense tensor's storage `DType` can be staged verbatim
/// into SMEM for `target_elem` without element-wise float conversion.
#[inline]
pub const fn dense_dtype_matches_matrix_elem(dt: DType, target_elem: MatrixElem) -> bool {
    matches!(
        (dt, target_elem),
        (DType::F16, MatrixElem::F16)
            | (DType::BF16, MatrixElem::BF16)
            | (DType::F32, MatrixElem::F32 | MatrixElem::TF32)
    )
}

/// Returns `true` when a dense operand format must be converted element-wise
/// into `target_elem` during SMEM staging (e.g. `Dense(BF16) -> MatrixElem::F32`
/// on Metal Apple8 `8x8x8 F32` MMA, or `Dense(F32) -> MatrixElem::BF16`).
#[inline]
pub fn dense_operand_needs_fp_cast(
    format: &seismic_operand::OperandFormat,
    mma: &MatrixAtomSpec,
    target_elem: MatrixElem,
) -> bool {
    if mma.is_block_scaled() {
        return false;
    }
    if !matches!(
        target_elem,
        MatrixElem::F32 | MatrixElem::F16 | MatrixElem::BF16
    ) {
        return false;
    }
    match format.kind() {
        seismic_lang::registry::RepresentationKind::Dense(dt)
            if matches!(dt, DType::F16 | DType::BF16 | DType::F32) =>
        {
            !dense_dtype_matches_matrix_elem(*dt, target_elem)
        }
        _ => false,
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
            (ResidentCodeOrder::RowMajorSequential, ResidentScaleOrder::RowMajorContiguous) => {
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
    let k_tile_bytes = u32::try_from(k_tile_bytes_u64)
        .map_err(|_| format!("physical operand k_tile_bytes ({k_tile_bytes_u64}) exceeds u32"))?;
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
