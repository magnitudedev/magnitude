#[allow(unused_imports)]
use std::cell::RefCell;
#[allow(unused_imports)]
use std::collections::{HashMap, HashSet};
#[allow(unused_imports)]
use std::fmt;

#[allow(unused_imports)]
use seismic_lang::intrinsics::AtomicOp;
#[allow(unused_imports)]
use seismic_lang::reference_math::ReferenceScalar;
#[allow(unused_imports)]
use seismic_lang::registry::{
    decode_recipe, representation_info, DecodeComponent, FloatCodeFormat, Layout, PackedRowLayout,
    QuantizedComponent, RepresentationKind, RowPlaneContent, ROWS32_CHUNK, ROWS32_TILE_ROWS,
};
#[allow(unused_imports)]
use seismic_lang::syntax::ast::UnaryOp;
#[allow(unused_imports)]
use seismic_lang::types::DType;
#[allow(unused_imports)]
use seismic_loop_ir::{
    AxisId, Block, LoopProgram, PureBinaryOp, PureExpr, PureMathOp, RegionParam, RegionValue, Stmt,
    StmtId, SymExpr, SyncScope, TensorDecl, TensorId, TensorRole, ValId, WorkDomainId,
};
#[allow(unused_imports)]
use seismic_operand::{
    AddrExpr64, AddrParam, BlockPlaneLayout, BoundPhysicalView, BoundViewOrigin, CodeSemantics,
    CoeffSemantics, ExecutableOperandRecipe, MatrixAtomSpec, MatrixElem, NarrowCode, NibbleOrder,
    OperandFormat, OperandView, PackedFloat, PhysicalAddressPlan, ResidentCodeOrder,
    ResidentRowGeometry, ResidentScaleOrder, ScaleLayout,
};
#[allow(unused_imports)]
use seismic_schedule::{
    AxisBinding, CtaSwizzlePolicy, DagScratchPlan, DispatchGrid, ExecutionMapping, GlobalSlot,
    GpuAxisDim, LinearRecurrenceFactorization, MultiRowWarpMapping, PartialMergeSpec, ProtocolNode,
    RootExecutionMode, ScheduledGraph, ScheduledKernel, ScheduledNode, ScheduledNodeKind,
    ScratchPrivatizationMode, ScratchTier, ScratchValueKey, SharedSlot, TileAsyncLoadKind,
    TilePipelineSpec, ValueReplicationScope, ValueResidency, WarpRoleSplit,
};

#[allow(unused_imports)]
use crate::{
    AtomicRmw, KernelMeta, MemScope, MmaFragRole, MmaOperand, MmaScaleOperand, PdlPolicy,
    SimtBuilder, SimtCmp,
};

#[allow(unused_imports)]
use super::*;

/// Decode a single unsigned UE4M3 (bias=7, 4-bit exp, 3-bit mant) byte in `raw`
/// to IEEE-754 `F32` matching `2.0 * magnitude_ggml::reference::ue4m3_to_f32_half`
/// bit-for-bit for all 256 byte values `0x00..=0xff`:
/// - ONLY byte `0x7f` maps to `0.0`.
/// - Byte `0xff` decodes with `exp=15, mant=7` -> `480.0`.
pub fn decode_ue4m3_to_f32<B: SimtBuilder>(b: &B, raw: B::U32) -> B::F32 {
    let byte = b.and_u32(raw, b.const_u32(0xFF));
    let mag = b.and_u32(byte, b.const_u32(0x7F));
    let is_normal = b.cmp_u32(SimtCmp::Ge, mag, b.const_u32(8));

    // Normal: ((exp + 120) << 23) | (mant << 20) == (120 << 23) + (mag << 20).
    let norm_bits = b.add_u32(
        b.const_u32(120u32 << 23),
        b.shl_u32(mag, b.const_u32(20)),
    );
    let norm_f = b.bitcast_u32_to_f32(norm_bits);

    // Subnormal / zero (mag < 8, so mag == mant): mant * 2^-9 via 2^14 magic (ULP = 2^-9).
    let sub_f = b.add_f32(
        b.bitcast_u32_to_f32(b.or_u32(mag, b.const_u32(0x4680_0000))),
        b.const_f32(-16384.0),
    );
    let val = b.selp_f32(norm_f, sub_f, is_normal);

    // Canonical GGML NVFP4 UE4M3: ONLY byte `0x7f` is NaN -> 0.0 (`0xff` -> 480.0).
    let is_nan = b.cmp_u32(SimtCmp::Eq, byte, b.const_u32(0x7F));
    b.selp_f32(b.const_f32(0.0), val, is_nan)
}

/// Load a per-group scale directly from `row_base` using `BlockPlaneLayout`
/// (zero magic side-channel tensor ordinals).
pub(super) fn load_plane_group_scale<B: SimtBuilder>(
    b: &B,
    row_base: B::U64,
    scale_byte_off: B::U32,
    planes: &BlockPlaneLayout,
) -> Result<B::F32, String> {
    match planes.scale_layout {
        ScaleLayout::DirectUe4m3 { .. } => {
            let raw = b.ld_global_u8(row_base, scale_byte_off);
            Ok(decode_ue4m3_to_f32(b, raw))
        }
        ScaleLayout::DirectE8m0 { .. } => {
            let raw = b.ld_global_u8(row_base, scale_byte_off);
            Ok(decode_e8m0_to_f32_exact(b, raw))
        }
        ScaleLayout::DirectF16 { .. } => {
            let raw = b.ld_global_u16(row_base, scale_byte_off);
            Ok(b.cvt_f16_to_f32(raw))
        }
        ScaleLayout::DirectBf16 { .. } => {
            let raw = b.ld_global_u16(row_base, scale_byte_off);
            Ok(b.cvt_bf16_to_f32(raw))
        }
        ScaleLayout::DirectF32 { .. } => Ok(b.ld_global_f32(row_base, scale_byte_off)),
        other => Err(format!(
            "load_plane_group_scale called with non-direct scale layout {other:?}"
        )),
    }
}

/// Decode a packed 8-bit scale byte from `raw` according to `scale_layout`.
pub(super) fn decode_resident_scale_byte<B: SimtBuilder>(
    b: &B,
    raw: B::U32,
    scale_layout: ScaleLayout,
) -> Result<B::F32, String> {
    match scale_layout {
        ScaleLayout::DirectUe4m3 { .. } => Ok(decode_ue4m3_to_f32(b, raw)),
        ScaleLayout::DirectE8m0 { .. } => Ok(decode_e8m0_to_f32_exact(b, raw)),
        other => Err(format!(
            "unsupported 8-bit resident scale layout {other:?} for NativeUnpack E2M1 decode"
        )),
    }
}

///
/// Uses native Blackwell `cvt.rn.f16x2.e2m1x2` when supported by the target emitter, and falls
/// back to exact branchless SWAR IEEE-754 F16 construction on targets without native E2M1 unpack
/// (Metal, Vulkan, pre-SM120 CUDA, CPU).
pub(super) fn decode_e2m1x2_f16x2<B: SimtBuilder>(
    b: &B,
    packed_u32: B::U32,
    pair_idx: u8,
) -> Result<B::F16x2, String> {
    if pair_idx >= 4 {
        return Err(format!("decode_e2m1x2_f16x2 pair_idx {pair_idx} out of range 0..4"));
    }
    if let Ok(native) = b.cvt_e2m1x2_f16x2(packed_u32, pair_idx) {
        return Ok(native);
    }
    if let Some(lut) = b.decode_e2m1x2_f16x2_lut(packed_u32, pair_idx) {
        return Ok(lut);
    }
    let decode_nibble = |nibble: B::U32| -> B::U32 {
        let sign = b.shl_u32(b.and_u32(nibble, b.const_u32(0x8)), b.const_u32(12));
        let mag = b.and_u32(nibble, b.const_u32(0x7));
        let is_zero = b.cmp_u32(SimtCmp::Eq, mag, b.const_u32(0));
        let is_one = b.cmp_u32(SimtCmp::Eq, mag, b.const_u32(1));
        let normal = b.add_u32(b.const_u32(0x3800), b.shl_u32(mag, b.const_u32(9)));
        let nz_bits = b.selp_u32(b.const_u32(0x3800), normal, is_one);
        let mag_bits = b.selp_u32(b.const_u32(0), nz_bits, is_zero);
        b.or_u32(sign, mag_bits)
    };
    let shift = u32::from(pair_idx) * 8;
    let byte_shifted = if shift == 0 {
        packed_u32
    } else {
        b.shr_u32(packed_u32, b.const_u32(shift))
    };
    let lo = decode_nibble(b.and_u32(byte_shifted, b.const_u32(0xF)));
    let hi = decode_nibble(b.and_u32(b.shr_u32(byte_shifted, b.const_u32(4)), b.const_u32(0xF)));
    let packed_f16 = b.or_u32(lo, b.shl_u32(hi, b.const_u32(16)));
    Ok(b.bitcast_u32_to_f16x2(packed_f16))
}

#[allow(clippy::too_many_arguments)]
/// Bit-exact OCP MX E8M0 scale byte -> `F32` matching `magnitude_ggml::reference::e8m0_to_f32`
/// (`0x00 -> 2^-127`, `0xFF -> NaN`, otherwise `2^(e - 127)`).
pub(super) fn decode_e8m0_to_f32_exact<B: SimtBuilder>(b: &B, raw: B::U32) -> B::F32 {
    let e = b.and_u32(raw, b.const_u32(0xFF));
    let is_zero = b.cmp_u32(SimtCmp::Eq, e, b.const_u32(0));
    let is_nan = b.cmp_u32(SimtCmp::Eq, e, b.const_u32(0xFF));
    let norm_bits = b.shl_u32(e, b.const_u32(23));
    let bits = b.selp_u32(b.const_u32(0x0040_0000), norm_bits, is_zero);
    let bits = b.selp_u32(b.const_u32(0x7FC0_0000), bits, is_nan);
    b.bitcast_u32_to_f32(bits)
}

/// Bit-exact OCP F8 E4M3 code byte -> `F32` matching `magnitude_ggml::reference::e4m3_to_f32`.
pub(super) fn decode_e4m3_to_f32<B: SimtBuilder>(b: &B, raw: B::U32) -> B::F32 {
    let byte = b.and_u32(raw, b.const_u32(0xFF));
    let sign = b.shl_u32(b.and_u32(byte, b.const_u32(0x80)), b.const_u32(24));
    let mag = b.and_u32(byte, b.const_u32(0x7F));
    let is_normal = b.cmp_u32(SimtCmp::Ge, mag, b.const_u32(8));
    let norm_bits = b.add_u32(
        b.const_u32(120u32 << 23),
        b.shl_u32(mag, b.const_u32(20)),
    );
    let norm_f = b.bitcast_u32_to_f32(norm_bits);
    let sub_f = b.add_f32(
        b.bitcast_u32_to_f32(b.or_u32(mag, b.const_u32(0x4680_0000))),
        b.const_f32(-16384.0),
    );
    let abs_f = b.selp_f32(norm_f, sub_f, is_normal);
    let is_nan = b.cmp_u32(SimtCmp::Eq, mag, b.const_u32(0x7F));
    let abs_bits = b.selp_u32(
        b.const_u32(0x7FC0_0000),
        b.bitcast_f32_to_u32(abs_f),
        is_nan,
    );
    b.bitcast_u32_to_f32(b.or_u32(abs_bits, sign))
}

/// Bit-exact branchless 4-bit E2M1 nibble -> `F32` (`±{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}`).
pub(super) fn decode_e2m1_to_f32<B: SimtBuilder>(b: &B, raw: B::U32) -> B::F32 {
    if let Some(lut) = b.decode_e2m1_f32(raw) {
        return lut;
    }
    let nib = b.and_u32(raw, b.const_u32(0x0F));
    let sign = b.shl_u32(b.and_u32(nib, b.const_u32(8)), b.const_u32(28));
    let mag = b.and_u32(nib, b.const_u32(7));
    let is_zero = b.cmp_u32(SimtCmp::Eq, mag, b.const_u32(0));
    let is_one = b.cmp_u32(SimtCmp::Eq, mag, b.const_u32(1));
    let normal = b.add_u32(b.const_u32(0x3F00_0000), b.shl_u32(mag, b.const_u32(22)));
    let nz_bits = b.selp_u32(b.const_u32(0x3F00_0000), normal, is_one);
    let mag_bits = b.selp_u32(b.const_u32(0), nz_bits, is_zero);
    b.bitcast_u32_to_f32(b.or_u32(sign, mag_bits))
}

/// SWAR F32 magic-number integer-to-float constant (`2^23` = `0x4B00_0000`).
pub(super) const SWAR_F32_MAGIC_U32: u32 = 0x4B00_0000;
pub(super) const SWAR_F32_MAGIC_F32: f32 = 8_388_608.0;

/// Decode a two's-complement signed 8-bit integer in the low byte of `raw` to `F32`
/// via branchless SWAR XOR-bias + IEEE-754 magic-number conversion (zero `cvt.s32.f32`).
pub(super) fn decode_signed_i8_to_f32<B: SimtBuilder>(b: &B, raw: B::U32) -> B::F32 {
    let biased = b.xor_u32(raw, b.const_u32(0x80));
    let bits = b.lop3_u32(
        biased,
        b.const_u32(0xFF),
        b.const_u32(SWAR_F32_MAGIC_U32),
        0xEA,
    );
    b.add_f32(
        b.bitcast_u32_to_f32(bits),
        b.const_f32(-(SWAR_F32_MAGIC_F32 + 128.0)),
    )
}

/// Branchless lookup of an `i8` codebook table into a two's-complement `i32`
/// bit pattern held in `B::U32`.
fn lookup_i8_codebook_i32<B: SimtBuilder>(b: &B, table: &[i8], raw: B::U32) -> B::U32 {
    let mask = b.const_u32((table.len().saturating_sub(1)) as u32);
    let idx_u = b.and_u32(raw, mask);
    let mut val = b.const_u32(i32::from(table[0]) as u32);
    for (i, &entry) in table.iter().enumerate().skip(1) {
        let eq = b.cmp_u32(SimtCmp::Eq, idx_u, b.const_u32(i as u32));
        val = b.selp_u32(b.const_u32(i32::from(entry) as u32), val, eq);
    }
    val
}

/// Sign-extend an 8-bit two's-complement integer in the low byte of `raw` to
/// a 32-bit signed `I32` bit pattern (`B::U32`) using 3 branchless ops.
fn sign_extend_i8_to_i32<B: SimtBuilder>(b: &B, raw: B::U32) -> B::U32 {
    let byte = b.and_u32(raw, b.const_u32(0xFF));
    let biased = b.xor_u32(byte, b.const_u32(0x80));
    b.sub_u32(biased, b.const_u32(0x80))
}

/// Decode a vector-quantized grid entry (`entry`, `grid.entry_bits()` bits) at
/// `lane` (`0..8`) into its signed two's-complement `i32` code (held in `B::U32`),
/// matching `seismic_lang::reference_math::grid_code_recipe` bit-for-bit via a
/// deduplicated module-scope read-only `u32` table (`SimtBuilder::ld_const_u32_table`).
fn decode_grid_entry_lane_i32<B: SimtBuilder>(
    b: &B,
    grid: &'static seismic_lang::registry::GridCodes,
    entry: B::U32,
    lane: B::U32,
) -> Result<B::U32, String> {
    use seismic_lang::registry::GridSigns;
    let grid_lanes = grid.lanes();
    let lane_shift = grid_lanes.trailing_zeros();
    let index_bits = grid.index_bits();
    let shift = if grid.indices() == 1 {
        b.const_u32(0)
    } else {
        b.mul_u32(
            b.shr_u32(lane, b.const_u32(lane_shift)),
            b.const_u32(index_bits),
        )
    };
    let index = b.and_u32(
        b.shr_u32(entry, shift),
        b.const_u32((1u32 << index_bits) - 1),
    );
    let sub = b.and_u32(lane, b.const_u32(grid_lanes - 1));
    let points = grid.points();
    let words_per_point = if grid_lanes > 4 { 2usize } else { 1usize };
    let mut table_words = Vec::with_capacity(points.len() * words_per_point);
    for i in 0..points.len() {
        let p = points.point(i);
        table_words.push(p as u32);
        if words_per_point == 2 {
            table_words.push((p >> 32) as u32);
        }
    }
    let table_name = format!(
        "seismic_grid_{}x{}_{}",
        points.len(),
        grid_lanes,
        grid.entry_bits()
    );
    let tbl_idx = if words_per_point == 2 {
        b.or_u32(b.shl_u32(index, b.const_u32(1)), b.shr_u32(sub, b.const_u32(2)))
    } else {
        index
    };
    let point_word = b.ld_const_u32_table(&table_name, &table_words, tbl_idx)?;
    let byte_shift = b.shl_u32(b.and_u32(sub, b.const_u32(3)), b.const_u32(3));
    let magnitude = b.and_u32(b.shr_u32(point_word, byte_shift), b.const_u32(0xFF));

    let code = match grid.signs {
        GridSigns::None => b.sub_u32(b.xor_u32(magnitude, b.const_u32(0x80)), b.const_u32(0x80)),
        GridSigns::ParityPlus7 | GridSigns::Explicit8 => {
            let sign_bits = grid.signs.bits();
            let mut signs = b.and_u32(
                b.shr_u32(entry, b.const_u32(grid.sign_bit())),
                b.const_u32((1u32 << sign_bits) - 1),
            );
            if grid.signs == GridSigns::ParityPlus7 {
                let p4 = b.xor_u32(signs, b.shr_u32(signs, b.const_u32(4)));
                let p2 = b.xor_u32(p4, b.shr_u32(p4, b.const_u32(2)));
                let p1 = b.xor_u32(p2, b.shr_u32(p2, b.const_u32(1)));
                let parity = b.shl_u32(b.and_u32(p1, b.const_u32(1)), b.const_u32(sign_bits));
                signs = b.or_u32(signs, parity);
            }
            let neg_bit = b.and_u32(b.shr_u32(signs, lane), b.const_u32(1));
            let is_neg = b.cmp_u32(SimtCmp::Eq, neg_bit, b.const_u32(1));
            b.selp_u32(b.sub_u32(b.const_u32(0), magnitude), magnitude, is_neg)
        }
    };

    let code = match grid.delta {
        Some(exponent) => {
            let delta_bit = b.and_u32(
                b.shr_u32(entry, b.const_u32(grid.delta_bit())),
                b.const_u32(1),
            );
            let is_minus = b.cmp_u32(SimtCmp::Eq, delta_bit, b.const_u32(1));
            let scaled = b.shl_u32(code, b.const_u32(exponent));
            b.selp_u32(
                b.sub_u32(scaled, b.const_u32(1)),
                b.add_u32(scaled, b.const_u32(1)),
                is_minus,
            )
        }
        None => code,
    };
    Ok(code)
}

/// Convert a small signed two's-complement `i32` (`[-32768, 32767]`, held in `B::U32`)
/// to exact `F32`.
pub(super) fn small_signed_i32_to_f32<B: SimtBuilder>(b: &B, code: B::U32) -> B::F32 {
    let biased = b.add_u32(code, b.const_u32(0x8000));
    b.add_f32(u32_to_f32(b, biased), b.const_f32(-32768.0))
}

/// Decode a raw code into `F32`, handling both `CodeSemantics::Grid` (where `raw` is
/// already a signed two's-complement `i32` returned by `decode_grid_entry_lane_i32`)
/// and all scalar/table/float code semantics.
pub(super) fn decode_raw_or_grid_code_f32<B: SimtBuilder>(
    b: &B,
    semantics: CodeSemantics,
    raw: B::U32,
) -> Result<B::F32, String> {
    match semantics {
        CodeSemantics::Grid { .. } => Ok(small_signed_i32_to_f32(b, raw)),
        other => decode_code_f32(b, other, raw),
    }
}

/// Classification of a vector-quantized `PackedRows` layout whose code plane holds
/// 8-lane grid entries (`RowPlaneContent::Records` for `@mma16` or
/// `RowPlaneContent::Grids` + optional `GridHigh` for `@rows8`/`@rows16`/`@rows32`).
#[derive(Clone, Copy)]
pub(super) enum PackedRowsGridKind {
    Records {
        plane_bytes_per_group: u32,
        entries_bytes_per_row: u32,
        grid: &'static seismic_lang::registry::GridCodes,
        has_carried: bool,
        rec_group: u32,
        entry_bits: u32,
    },
    Grids {
        plane_idx: usize,
        bits: u32,
        grid: &'static seismic_lang::registry::GridCodes,
        has_carried: bool,
    },
}

impl PackedRowsGridKind {
    pub(super) fn detect(row_layout: &PackedRowLayout) -> Option<Self> {
        if let Some(rp) = row_layout.planes.first() {
            if let RowPlaneContent::Records {
                grid,
                carried,
                group: rec_group,
                entry_bits,
                ..
            } = rp.content
            {
                return Some(Self::Records {
                    plane_bytes_per_group: rp.bytes_per_group,
                    entries_bytes_per_row: row_layout.packet.planes[0].bytes_per_group,
                    grid,
                    has_carried: carried.is_some(),
                    rec_group,
                    entry_bits,
                });
            }
        }
        row_layout.planes.iter().enumerate().find_map(|(idx, p)| match p.content {
            RowPlaneContent::Grids {
                bits,
                grid,
                carried,
            } => Some(Self::Grids {
                plane_idx: idx,
                bits,
                grid,
                has_carried: carried.is_some(),
            }),
            _ => None,
        })
    }
}

enum PackedRowsGridState<B: SimtBuilder> {
    Records {
        entries_stride: u64,
        entries_bytes_per_row: u32,
        factor_width: u32,
        factors_stride: u64,
        g: B::U32,
        r_hi: B::U32,
        tile_base_off64: SimtVal64<B>,
        row_groups_u32: B::U32,
        e_base: B::U64,
        e_off: B::U32,
        g_mul_64: B::U32,
        grid: &'static seismic_lang::registry::GridCodes,
        has_carried: bool,
        rec_group: u32,
        entry_bits: u32,
    },
    Grids {
        plane_idx: usize,
        bits: u32,
        grid: &'static seismic_lang::registry::GridCodes,
        has_carried: bool,
        blk_col_start: B::U32,
    },
}

/// Single-owner decoder for one `(row, blk)` block of a `PackedRows` grid format
/// (`iq1s`, `iq1m`, `iq2xxs`, `iq2xs`, `iq2s`, `iq3xxs`, `iq3s` across `@rows8`,
/// `@rows16`, `@rows32`, and `@mma16`). Shared by scalar loads (`decode.rs`),
/// cooperative tile staging (`operand_stream.rs`), and quantized contractions
/// (`contract_quantized.rs`).
pub(super) struct PackedRowsGridBlock<'a, B: SimtBuilder> {
    format_name: &'a str,
    row_layout: &'a PackedRowLayout,
    view: &'a BoundPhysicalView,
    base: B::U64,
    batch_expr: AddrExpr64,
    batch_val: SimtVal64<B>,
    k_val64: SimtVal64<B>,
    n_val64: SimtVal64<B>,
    row_val: SimtVal64<B>,
    blk: B::U32,
    state: PackedRowsGridState<B>,
}

impl<'a, B: SimtBuilder> PackedRowsGridBlock<'a, B> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        b: &B,
        format: &'a OperandFormat,
        row_layout: &'a PackedRowLayout,
        view: &'a BoundPhysicalView,
        base: B::U64,
        batch_expr: AddrExpr64,
        batch_val: SimtVal64<B>,
        k_val64: SimtVal64<B>,
        n_val64: SimtVal64<B>,
        row_val: SimtVal64<B>,
        blk: B::U32,
    ) -> Result<Option<Self>, String> {
        let Some(kind) = PackedRowsGridKind::detect(row_layout) else {
            return Ok(None);
        };
        let state = match kind {
            PackedRowsGridKind::Records {
                plane_bytes_per_group,
                entries_bytes_per_row,
                grid,
                has_carried,
                rec_group,
                entry_bits,
            } => {
                let entries_stride = row_layout.record_entry_bytes();
                let factor_width = plane_bytes_per_group - entries_bytes_per_row;
                let factors_stride = 16u64 * u64::from(factor_width);
                let row_u32 = row_val.low_u32(b);
                let r = b.and_u32(row_u32, b.const_u32(15));
                let g = b.and_u32(r, b.const_u32(7));
                let r_hi = b.shr_u32(r, b.const_u32(3));
                let addr_env = SimtAddrEnv::new()
                    .with_k(k_val64)
                    .with_n(n_val64)
                    .with_batch(batch_val)
                    .with_row(row_val)
                    .with_k_group(SimtVal64::U32(blk));
                let entries_base_addr = view.resolve_tile_and_lane(
                    batch_expr.clone(),
                    AddrExpr64::param(AddrParam::Row),
                    AddrExpr64::param(AddrParam::KGroup),
                    0,
                )?;
                let entries_base_off64 =
                    eval_addr_expr64(b, &entries_base_addr.byte_offset, &addr_env)?;
                let tile_base_addr = view.resolve_tile_and_lane(
                    batch_expr.clone(),
                    AddrExpr64::param(AddrParam::Row),
                    AddrExpr64::Const(0),
                    0,
                )?;
                let tile_base_off64 =
                    eval_addr_expr64(b, &tile_base_addr.byte_offset, &addr_env)?;
                let row_groups_u32 = eval_addr_expr64(
                    b,
                    &view.plan().row_groups(AddrExpr64::param(AddrParam::K)),
                    &addr_env,
                )?
                .low_u32(b);
                let (e_base, e_off) = rebase_global_u64(b, base, entries_base_off64);
                let g_mul_64 = b.shl_u32(g, b.const_u32(6));
                PackedRowsGridState::Records {
                    entries_stride,
                    entries_bytes_per_row,
                    factor_width,
                    factors_stride,
                    g,
                    r_hi,
                    tile_base_off64,
                    row_groups_u32,
                    e_base,
                    e_off,
                    g_mul_64,
                    grid,
                    has_carried,
                    rec_group,
                    entry_bits,
                }
            }
            PackedRowsGridKind::Grids {
                plane_idx,
                bits,
                grid,
                has_carried,
            } => {
                let elems_per_block = format.elems_per_block();
                let blk_col_start = b.mul_u32(blk, b.const_u32(elems_per_block));
                PackedRowsGridState::Grids {
                    plane_idx,
                    bits,
                    grid,
                    has_carried,
                    blk_col_start,
                }
            }
        };
        Ok(Some(Self {
            format_name: format.name(),
            row_layout,
            view,
            base,
            batch_expr,
            batch_val,
            k_val64,
            n_val64,
            row_val,
            blk,
            state,
        }))
    }

    pub(super) fn load_entry(&self, b: &B, entry_in_pkt: B::U32) -> Result<B::U32, String> {
        match &self.state {
            PackedRowsGridState::Records {
                r_hi,
                e_base,
                e_off,
                g_mul_64,
                g,
                rec_group,
                entry_bits,
                ..
            } => {
                let block = b.shr_u32(entry_in_pkt, b.const_u32(3));
                let wb = b.and_u32(entry_in_pkt, b.const_u32(7));
                let half_512 = b.shl_u32(b.shr_u32(block, b.const_u32(1)), b.const_u32(9));
                let word_off = b.shl_u32(
                    b.add_u32(
                        b.shl_u32(b.and_u32(block, b.const_u32(1)), b.const_u32(1)),
                        *r_hi,
                    ),
                    b.const_u32(2),
                );
                match (*rec_group, *entry_bits) {
                    (32, 16) => {
                        let lane_off = b.shl_u32(b.and_u32(wb, b.const_u32(3)), b.const_u32(4));
                        let hi_off = b.shl_u32(b.shr_u32(wb, b.const_u32(2)), b.const_u32(1));
                        let byte_off = b.add_u32(
                            *e_off,
                            b.add_u32(
                                b.add_u32(half_512, b.add_u32(*g_mul_64, lane_off)),
                                b.add_u32(word_off, hi_off),
                            ),
                        );
                        let b0 = b.ld_global_u8(*e_base, byte_off);
                        let b1 = b.ld_global_u8(*e_base, b.add_u32(byte_off, b.const_u32(1)));
                        Ok(b.or_u32(b0, b.shl_u32(b1, b.const_u32(8))))
                    }
                    (16, 16) => {
                        let lane_sub = b.add_u32(
                            b.shl_u32(b.and_u32(wb, b.const_u32(1)), b.const_u32(1)),
                            b.shr_u32(wb, b.const_u32(2)),
                        );
                        let lane_off = b.shl_u32(lane_sub, b.const_u32(4));
                        let hi_off = b.shl_u32(
                            b.shr_u32(b.and_u32(wb, b.const_u32(3)), b.const_u32(1)),
                            b.const_u32(1),
                        );
                        let byte_off = b.add_u32(
                            *e_off,
                            b.add_u32(
                                b.add_u32(half_512, b.add_u32(*g_mul_64, lane_off)),
                                b.add_u32(word_off, hi_off),
                            ),
                        );
                        let b0 = b.ld_global_u8(*e_base, byte_off);
                        let b1 = b.ld_global_u8(*e_base, b.add_u32(byte_off, b.const_u32(1)));
                        Ok(b.or_u32(b0, b.shl_u32(b1, b.const_u32(8))))
                    }
                    (16, 12) => {
                        let parity = b.and_u32(wb, b.const_u32(1));
                        let low_lane_sub = b.add_u32(
                            b.shl_u32(parity, b.const_u32(1)),
                            b.shr_u32(block, b.const_u32(1)),
                        );
                        let low_off = b.add_u32(
                            *e_off,
                            b.add_u32(
                                b.add_u32(*g_mul_64, b.shl_u32(low_lane_sub, b.const_u32(4))),
                                b.add_u32(word_off, b.shr_u32(wb, b.const_u32(1))),
                            ),
                        );
                        let lo8 = b.ld_global_u8(*e_base, low_off);
                        let hi_off = b.add_u32(
                            *e_off,
                            b.add_u32(
                                b.const_u32(512),
                                b.add_u32(
                                    b.add_u32(
                                        b.shl_u32(*g, b.const_u32(5)),
                                        b.shl_u32(block, b.const_u32(3)),
                                    ),
                                    b.add_u32(
                                        b.shl_u32(parity, b.const_u32(2)),
                                        b.add_u32(
                                            b.shl_u32(*r_hi, b.const_u32(1)),
                                            b.shr_u32(wb, b.const_u32(2)),
                                        ),
                                    ),
                                ),
                            ),
                        );
                        let hi_byte = b.ld_global_u8(*e_base, hi_off);
                        let nib_shift = b.shl_u32(
                            b.shr_u32(b.and_u32(wb, b.const_u32(3)), b.const_u32(1)),
                            b.const_u32(2),
                        );
                        let hi4 = b.and_u32(b.shr_u32(hi_byte, nib_shift), b.const_u32(0x0F));
                        Ok(b.or_u32(lo8, b.shl_u32(hi4, b.const_u32(8))))
                    }
                    _ => Err(format!(
                        "unsupported RowPlaneContent::Records geometry ({rec_group}, {entry_bits})"
                    )),
                }
            }
            PackedRowsGridState::Grids {
                plane_idx,
                bits: grids_bits,
                blk_col_start,
                ..
            } => {
                let entry_col_start = b.add_u32(
                    *blk_col_start,
                    b.shl_u32(entry_in_pkt, b.const_u32(3)),
                );
                let entry_env = SimtAddrEnv::new()
                    .with_k(self.k_val64)
                    .with_n(self.n_val64)
                    .with_batch(self.batch_val)
                    .with_row(self.row_val)
                    .with_k_group(SimtVal64::U32(self.blk))
                    .with_col_k(SimtVal64::U32(entry_col_start));
                let (g_addr, _g_bit_shift) = self.view.resolve_code_element(
                    self.batch_expr.clone(),
                    AddrExpr64::param(AddrParam::Row),
                    AddrExpr64::param(AddrParam::ColK),
                    *plane_idx,
                )?;
                let g_off64 = eval_addr_expr64(b, &g_addr.byte_offset, &entry_env)?;
                let (g_base, g_off) = rebase_global_u64(b, self.base, g_off64);
                let mut raw_entry = b.ld_global_u8(g_base, g_off);
                for bi in 1..*grids_bits {
                    let byte = b.ld_global_u8(g_base, b.add_u32(g_off, b.const_u32(bi)));
                    raw_entry = b.or_u32(raw_entry, b.shl_u32(byte, b.const_u32(bi * 8)));
                }
                for (hp_idx, p) in self.row_layout.planes.iter().enumerate() {
                    if let RowPlaneContent::GridHigh { shift, bits } = p.content {
                        let (h_addr, h_bit_shift_expr) = self.view.resolve_code_element(
                            self.batch_expr.clone(),
                            AddrExpr64::param(AddrParam::Row),
                            AddrExpr64::param(AddrParam::ColK),
                            hp_idx,
                        )?;
                        let h_off64 = eval_addr_expr64(b, &h_addr.byte_offset, &entry_env)?;
                        let h_bit_shift =
                            eval_addr_expr64(b, &h_bit_shift_expr, &entry_env)?.low_u32(b);
                        let (h_base, h_off) = rebase_global_u64(b, self.base, h_off64);
                        let word = if bits <= 8 && (8 % bits == 0) {
                            b.ld_global_u8(h_base, h_off)
                        } else {
                            let b0 = b.ld_global_u8(h_base, h_off);
                            let b1 = b.ld_global_u8(h_base, b.add_u32(h_off, b.const_u32(1)));
                            b.or_u32(b0, b.shl_u32(b1, b.const_u32(8)))
                        };
                        let mask = if bits == 32 {
                            u32::MAX
                        } else {
                            (1u32 << bits) - 1
                        };
                        let hi_val = b.and_u32(b.shr_u32(word, h_bit_shift), b.const_u32(mask));
                        raw_entry = if shift == 0 {
                            b.or_u32(raw_entry, hi_val)
                        } else {
                            b.or_u32(raw_entry, b.shl_u32(hi_val, b.const_u32(shift)))
                        };
                    }
                }
                Ok(raw_entry)
            }
        }
    }

    fn factor_addr(&self, b: &B, pkt_off: u16) -> Result<(B::U64, B::U32), String> {
        match &self.state {
            PackedRowsGridState::Records {
                entries_stride,
                entries_bytes_per_row,
                factor_width,
                factors_stride,
                g,
                r_hi,
                tile_base_off64,
                row_groups_u32,
                ..
            } => {
                let (_, in_share) = resolve_packed_rows_packet_offset(self.row_layout, pkt_off)?;
                let in_factors = in_share
                    .checked_sub(*entries_bytes_per_row)
                    .ok_or_else(|| {
                        format!(
                            "Records scale offset {pkt_off} resolved inside entries ({in_share} < {entries_bytes_per_row})"
                        )
                    })?;
                let all_entries = mul_simt64(
                    b,
                    SimtVal64::U32(*row_groups_u32),
                    SimtVal64::Const(*entries_stride),
                )?;
                let pkt_fac = mul_simt64(
                    b,
                    SimtVal64::U32(self.blk),
                    SimtVal64::Const(*factors_stride),
                )?;
                let row_place = b.add_u32(b.shl_u32(*g, b.const_u32(1)), *r_hi);
                let row_fac = b.add_u32(
                    b.mul_u32(row_place, b.const_u32(*factor_width)),
                    b.const_u32(in_factors),
                );
                let off64 = add_simt64(
                    b,
                    add_simt64(b, *tile_base_off64, all_entries)?,
                    add_simt64(b, pkt_fac, SimtVal64::U32(row_fac))?,
                )?;
                Ok(rebase_global_u64(b, self.base, off64))
            }
            PackedRowsGridState::Grids { .. } => {
                let addr_env = SimtAddrEnv::new()
                    .with_k(self.k_val64)
                    .with_n(self.n_val64)
                    .with_batch(self.batch_val)
                    .with_row(self.row_val)
                    .with_k_group(SimtVal64::U32(self.blk));
                let (rp_idx, in_share) =
                    resolve_packed_rows_packet_offset(self.row_layout, pkt_off)?;
                let addr = self.view.resolve_tile_and_lane(
                    self.batch_expr.clone(),
                    AddrExpr64::param(AddrParam::Row),
                    AddrExpr64::param(AddrParam::KGroup),
                    rp_idx,
                )?;
                let off_expr = addr
                    .byte_offset
                    .add(AddrExpr64::Const(u64::from(in_share)))
                    .simplify();
                let off64 = eval_addr_expr64(b, &off_expr, &addr_env)?;
                Ok(rebase_global_u64(b, self.base, off64))
            }
        }
    }

    pub(super) fn decode_scale_parts(
        &self,
        b: &B,
        planes: &BlockPlaneLayout,
        sub: B::U32,
    ) -> Result<DecodedScaleParts<B>, String> {
        let (grid, has_carried) = match &self.state {
            PackedRowsGridState::Records {
                grid, has_carried, ..
            }
            | PackedRowsGridState::Grids {
                grid, has_carried, ..
            } => (*grid, *has_carried),
        };
        if has_carried {
            let ScaleLayout::HierarchicalPacked {
                scale_factor_offset,
                bias_factor_offset,
                factor_is_f32,
                factor_exponent,
                coeff_bits,
                coeff_fields,
                coeff_semantics,
                subtract_bias,
                signed_bias_exponent,
                ..
            } = planes.scale_layout
            else {
                return Err(format!(
                    "carried grid format '{}' expects HierarchicalPacked scale layout, got {:?}",
                    self.format_name, planes.scale_layout
                ));
            };
            if bias_factor_offset.is_some() || coeff_fields > 1 || subtract_bias {
                return Err(format!(
                    "carried grid format '{}' does not support bias/multi-field carried scales",
                    self.format_name
                ));
            }
            let (sf_base, sf_off) = self.factor_addr(b, scale_factor_offset)?;
            let d = if factor_is_f32 {
                b.ld_global_f32(sf_base, sf_off)
            } else {
                b.cvt_f16_to_f32(b.ld_global_u16(sf_base, sf_off))
            };
            let carried_bit = grid.carried_bit();
            let entries_per_sub = u32::from(planes.group_elems) / 8;
            let mut sc_raw = b.const_u32(0);
            for j in 0..u32::from(coeff_bits) {
                let entry_j = b.add_u32(
                    b.mul_u32(sub, b.const_u32(entries_per_sub)),
                    b.const_u32(j),
                );
                let raw_entry_j = self.load_entry(b, entry_j)?;
                let bit_j = b.and_u32(
                    b.shr_u32(raw_entry_j, b.const_u32(carried_bit)),
                    b.const_u32(1),
                );
                sc_raw = if j == 0 {
                    bit_j
                } else {
                    b.or_u32(sc_raw, b.shl_u32(bit_j, b.const_u32(j)))
                };
            }
            let sc_code = decode_coeff_i32(b, coeff_semantics, sc_raw);
            let sc_f = decode_coeff_f32(b, coeff_semantics, sc_raw);
            let scale = apply_pow2_f32(b, b.mul_f32(d, sc_f), i32::from(factor_exponent));
            let (bias, bias_factor, bias_code) = if let Some(be) = signed_bias_exponent {
                let (signed_bias, signed_code) = decode_signed_local_bias(
                    b,
                    d,
                    sc_code,
                    sc_f,
                    sc_raw,
                    coeff_semantics,
                    factor_exponent,
                    be,
                );
                (Some(signed_bias), Some(d), Some(signed_code))
            } else {
                (None, None, None)
            };
            Ok(DecodedScaleParts {
                scale,
                bias,
                // Raw stored factor `d`, matching `lang/repr.rs:1605` (Astra `m4nppp` #2).
                scale_factor: d,
                bias_factor,
                scale_code: Some(sc_code),
                bias_code,
            })
        } else {
            decode_scale_parts(b, planes.scale_layout, sub, |pkt_off| {
                self.factor_addr(b, pkt_off)
            })
        }
    }

    pub(super) fn decode_lane_i32(
        &self,
        b: &B,
        raw_entry: B::U32,
        lane: B::U32,
    ) -> Result<B::U32, String> {
        let grid = match &self.state {
            PackedRowsGridState::Records { grid, .. }
            | PackedRowsGridState::Grids { grid, .. } => *grid,
        };
        decode_grid_entry_lane_i32(b, grid, raw_entry, lane)
    }

    pub(super) fn decode_lane_f32(
        &self,
        b: &B,
        raw_entry: B::U32,
        lane: B::U32,
    ) -> Result<B::F32, String> {
        let code = self.decode_lane_i32(b, raw_entry, lane)?;
        Ok(small_signed_i32_to_f32(b, code))
    }
}

/// Decode a raw code according to [`CodeSemantics`] into the registry's exact
/// signed `I32` integer code (`QuantizedComponent::Code`), held as `B::U32`.
pub(super) fn decode_code_i32<B: SimtBuilder>(
    b: &B,
    semantics: CodeSemantics,
    raw: B::U32,
) -> Result<B::U32, String> {
    match semantics {
        CodeSemantics::Unsigned => Ok(raw),
        CodeSemantics::Offset(bias) => Ok(b.sub_u32(raw, b.const_u32(i32::from(bias) as u32))),
        CodeSemantics::SignedI8 => Ok(sign_extend_i8_to_i32(b, raw)),
        CodeSemantics::Odd(k) => Ok(b.add_u32(
            b.shl_u32(raw, b.const_u32(1)),
            b.const_u32((1 - 2 * i32::from(k)) as u32),
        )),
        CodeSemantics::Table(table) => Ok(lookup_i8_codebook_i32(b, table, raw)),
        CodeSemantics::FloatE2M1 => {
            let (codebook, _) = FloatCodeFormat::E2M1
                .codebook()
                .expect("E2M1 defines an integer codebook in seismic-lang");
            Ok(lookup_i8_codebook_i32(b, codebook.values, raw))
        }
        CodeSemantics::FloatE4M3 => Err(
            "CodeSemantics::FloatE4M3 has no integer code (`QuantizedComponent::Code`)"
                .to_owned(),
        ),
        CodeSemantics::Grid { entry_bits, .. } => Err(format!(
            "CodeSemantics::Grid {{ entry_bits: {entry_bits} }} is not supported by generic quantized component load"
        )),
    }
}

/// Decode a local sub-block scale/min coefficient according to [`CoeffSemantics`]
/// into its signed `I32` integer code (`B::U32`).
fn decode_coeff_i32<B: SimtBuilder>(
    b: &B,
    semantics: CoeffSemantics,
    raw: B::U32,
) -> B::U32 {
    match semantics {
        CoeffSemantics::Unsigned => raw,
        CoeffSemantics::Offset(bias) => b.sub_u32(raw, b.const_u32(i32::from(bias) as u32)),
        CoeffSemantics::SignedI8 => sign_extend_i8_to_i32(b, raw),
        CoeffSemantics::Odd(k) => b.add_u32(
            b.shl_u32(raw, b.const_u32(1)),
            b.const_u32((1 - 2 * i32::from(k)) as u32),
        ),
        CoeffSemantics::SignedLocalOdd {
            scale_bits,
            odd_offset,
        } => {
            let mask = (1u32 << u32::from(scale_bits)) - 1;
            let masked = b.and_u32(raw, b.const_u32(mask));
            b.add_u32(
                b.shl_u32(masked, b.const_u32(1)),
                b.const_u32((1 - 2 * i32::from(odd_offset)) as u32),
            )
        }
    }
}

/// Decode a combined integer/float code according to `CodeSemantics` into `F32`.
pub(super) fn decode_code_f32<B: SimtBuilder>(
    b: &B,
    semantics: CodeSemantics,
    raw: B::U32,
) -> Result<B::F32, String> {
    match semantics {
        CodeSemantics::Unsigned => Ok(u32_to_f32(b, raw)),
        CodeSemantics::Offset(bias) => {
            Ok(b.add_f32(u32_to_f32(b, raw), b.const_f32(-(i32::from(bias) as f32))))
        }
        CodeSemantics::SignedI8 => Ok(decode_signed_i8_to_f32(b, raw)),
        CodeSemantics::Odd(k) => Ok(b.fma_f32(
            b.const_f32(2.0),
            u32_to_f32(b, raw),
            b.const_f32((1 - 2 * i32::from(k)) as f32),
        )),
        CodeSemantics::Table(table) => {
            let mask = b.const_u32((table.len().saturating_sub(1)) as u32);
            let idx_u = b.and_u32(raw, mask);
            let mut val = b.const_f32(f32::from(table[0]));
            for (i, &entry) in table.iter().enumerate().skip(1) {
                let eq = b.cmp_u32(SimtCmp::Eq, idx_u, b.const_u32(i as u32));
                val = b.selp_f32(b.const_f32(f32::from(entry)), val, eq);
            }
            Ok(val)
        }
        CodeSemantics::FloatE2M1 => Ok(decode_e2m1_to_f32(b, raw)),
        CodeSemantics::FloatE4M3 => Ok(decode_e4m3_to_f32(b, raw)),
        CodeSemantics::Grid { entry_bits, .. } => Err(format!(
            "CodeSemantics::Grid {{ entry_bits: {entry_bits} }} is not supported by generic quantized contraction"
        )),
    }
}

/// Decode a local sub-block scale/min coefficient according to `CoeffSemantics` into `F32`.
pub(super) fn decode_coeff_f32<B: SimtBuilder>(
    b: &B,
    semantics: CoeffSemantics,
    raw: B::U32,
) -> B::F32 {
    match semantics {
        CoeffSemantics::Unsigned => u32_to_f32(b, raw),
        CoeffSemantics::Offset(bias) => {
            b.add_f32(u32_to_f32(b, raw), b.const_f32(-(i32::from(bias) as f32)))
        }
        CoeffSemantics::SignedI8 => decode_signed_i8_to_f32(b, raw),
        CoeffSemantics::Odd(k) => b.fma_f32(
            b.const_f32(2.0),
            u32_to_f32(b, raw),
            b.const_f32((1 - 2 * i32::from(k)) as f32),
        ),
        CoeffSemantics::SignedLocalOdd {
            scale_bits,
            odd_offset,
        } => {
            let mask = (1u32 << u32::from(scale_bits)) - 1;
            let masked = b.and_u32(raw, b.const_u32(mask));
            b.fma_f32(
                b.const_f32(2.0),
                u32_to_f32(b, masked),
                b.const_f32((1 - 2 * i32::from(odd_offset)) as f32),
            )
        }
    }
}

/// Extract an arbitrary `bit_width` (`1..=8`) field at sequential index `elem` from
/// `[base + base_off]`, guarding any cross-byte read so the last element never reads OOB.
pub(super) fn extract_sequential_bits_runtime<B: SimtBuilder>(
    b: &B,
    base: B::U64,
    base_off: B::U32,
    bit_width: u8,
    elem: B::U32,
) -> Result<B::U32, String> {
    let w = u32::from(bit_width);
    if w == 0 || w > 8 {
        return Err(format!("unsupported bit_width {bit_width} in sequential bit extraction"));
    }
    let mask = if w == 8 { 0xFFu32 } else { (1u32 << w) - 1 };
    if w == 8 {
        return Ok(b.ld_global_u8(base, b.add_u32(base_off, elem)));
    }
    if 8 % w == 0 {
        let w_shift = w.trailing_zeros();
        let byte_idx = b.shr_u32(elem, b.const_u32(3 - w_shift));
        let shift = b.and_u32(b.shl_u32(elem, b.const_u32(w_shift)), b.const_u32(7));
        let byte = b.ld_global_u8(base, b.add_u32(base_off, byte_idx));
        return Ok(b.and_u32(b.shr_u32(byte, shift), b.const_u32(mask)));
    }
    // Non-power-of-two width (e.g. 6-bit packed K-quant coefficients): may straddle two bytes.
    let bit_pos = b.mul_u32(elem, b.const_u32(w));
    let byte_idx = b.shr_u32(bit_pos, b.const_u32(3));
    let shift = b.and_u32(bit_pos, b.const_u32(7));
    let addr0 = b.add_u32(base_off, byte_idx);
    let b0 = b.ld_global_u8(base, addr0);
    let word = b.alloc_u32(b0);
    let crosses = b.cmp_u32(SimtCmp::Gt, b.add_u32(shift, b.const_u32(w)), b.const_u32(8));
    b.if_else(
        crosses,
        |b| {
            let b1 = b.ld_global_u8(base, b.add_u32(addr0, b.const_u32(1)));
            b.assign_u32(word, b.or_u32(b0, b.shl_u32(b1, b.const_u32(8))));
            Ok(())
        },
        |_| Ok(()),
    )?;
    Ok(b.and_u32(b.shr_u32(word, shift), b.const_u32(mask)))
}

/// Extract `bit_width` bits for element `elem` inside a contiguous block at `blk_base + blk_off`
/// according to `NibbleOrder`.
pub(super) fn extract_block_plane_bits<B: SimtBuilder>(
    b: &B,
    blk_base: B::U64,
    plane_off: B::U32,
    bit_width: u8,
    order: NibbleOrder,
    elem: B::U32,
) -> Result<B::U32, String> {
    let w = u32::from(bit_width);
    if w == 0 || w > 8 {
        return Err(format!("unsupported block plane bit_width {bit_width}"));
    }
    let mask = if w == 8 { 0xFFu32 } else { (1u32 << w) - 1 };
    match order {
        NibbleOrder::Sequential => {
            extract_sequential_bits_runtime(b, blk_base, plane_off, bit_width, elem)
        }
        NibbleOrder::SplitHalves { half_elems } => {
            let slice_elems = u32::from(half_elems);
            let lanes_per_byte = 8 / w;
            let chunk_elems = lanes_per_byte * slice_elems;
            if !slice_elems.is_power_of_two() || !chunk_elems.is_power_of_two() {
                return Err(format!(
                    "SplitHalves requires power-of-two half_elems ({half_elems}) and lanes_per_byte ({lanes_per_byte})"
                ));
            }
            let chunk_shift = chunk_elems.trailing_zeros();
            let half_shift = slice_elems.trailing_zeros();
            let w_shift = w.trailing_zeros();
            let chunk = b.shr_u32(elem, b.const_u32(chunk_shift));
            let in_chunk = b.and_u32(elem, b.const_u32(chunk_elems - 1));
            let slice = b.shr_u32(in_chunk, b.const_u32(half_shift));
            let lane = b.and_u32(in_chunk, b.const_u32(slice_elems - 1));
            let byte_off = b.add_u32(
                plane_off,
                b.add_u32(b.shl_u32(chunk, b.const_u32(half_shift)), lane),
            );
            let byte = b.ld_global_u8(blk_base, byte_off);
            let shift = b.shl_u32(slice, b.const_u32(w_shift));
            Ok(b.and_u32(b.shr_u32(byte, shift), b.const_u32(mask)))
        }
        NibbleOrder::Interleaved128 => {
            let word = b.shr_u32(elem, b.const_u32(3));
            let slot = b.and_u32(elem, b.const_u32(7));
            let nib = b.or_u32(
                b.shl_u32(b.and_u32(slot, b.const_u32(3)), b.const_u32(1)),
                b.shr_u32(slot, b.const_u32(2)),
            );
            let byte_off = b.add_u32(
                plane_off,
                b.add_u32(
                    b.shl_u32(word, b.const_u32(2)),
                    b.shr_u32(nib, b.const_u32(1)),
                ),
            );
            let byte = b.ld_global_u8(blk_base, byte_off);
            let shift = b.shl_u32(b.and_u32(nib, b.const_u32(1)), b.const_u32(2));
            Ok(b.and_u32(b.shr_u32(byte, shift), b.const_u32(0x0F)))
        }
    }
}

/// Decode `(scale, optional_bias)` for sub-block `sub` using any [`ScaleLayout`],
/// parameterized by `addr_for_pkt_off` so the exact same decoder drives both
/// contiguous packet/block formats (`External`/`Packed`) and split-plane `PackedRows`.
/// Decoded scale, bias, superblock factor, and integer coefficient parts for a
/// single sub-block, serving both full element decode and [`QuantizedComponent`]
/// reads from a single owner.
pub(super) struct DecodedScaleParts<B: SimtBuilder> {
    pub scale: B::F32,
    pub bias: Option<B::F32>,
    pub scale_factor: B::F32,
    pub bias_factor: Option<B::F32>,
    pub scale_code: Option<B::U32>,
    pub bias_code: Option<B::U32>,
}

pub(super) fn decode_scale_and_bias<B: SimtBuilder, F>(
    b: &B,
    layout: ScaleLayout,
    sub: B::U32,
    addr_for_pkt_off: F,
) -> Result<(B::F32, Option<B::F32>), String>
where
    F: FnMut(u16) -> Result<(B::U64, B::U32), String>,
{
    let parts = decode_scale_parts(b, layout, sub, addr_for_pkt_off)?;
    Ok((parts.scale, parts.bias))
}

pub(super) fn decode_scale_parts<B: SimtBuilder, F>(
    b: &B,
    layout: ScaleLayout,
    sub: B::U32,
    mut addr_for_pkt_off: F,
) -> Result<DecodedScaleParts<B>, String>
where
    F: FnMut(u16) -> Result<(B::U64, B::U32), String>,
{
    match layout {
        ScaleLayout::DirectF16 {
            scale_offset,
            bias_offset,
        } => {
            let (s_base, s_off) = addr_for_pkt_off(scale_offset)?;
            let scale = b.cvt_f16_to_f32(b.ld_global_u16(
                s_base,
                b.add_u32(s_off, b.shl_u32(sub, b.const_u32(1))),
            ));
            let bias = match bias_offset {
                Some(bf) => {
                    let (b_base, b_off) = addr_for_pkt_off(bf.offset)?;
                    let m = b.cvt_f16_to_f32(b.ld_global_u16(
                        b_base,
                        b.add_u32(b_off, b.shl_u32(sub, b.const_u32(1))),
                    ));
                    Some(match bf.sign {
                        seismic_operand::BiasSign::Add => m,
                        seismic_operand::BiasSign::Sub => b.mul_f32(m, b.const_f32(-1.0)),
                    })
                }
                None => None,
            };
            Ok(DecodedScaleParts {
                scale,
                bias,
                scale_factor: scale,
                bias_factor: bias,
                scale_code: None,
                bias_code: None,
            })
        }
        ScaleLayout::DirectBf16 {
            scale_offset,
            bias_offset,
        } => {
            let (s_base, s_off) = addr_for_pkt_off(scale_offset)?;
            let scale = b.cvt_bf16_to_f32(b.ld_global_u16(
                s_base,
                b.add_u32(s_off, b.shl_u32(sub, b.const_u32(1))),
            ));
            let bias = match bias_offset {
                Some(bf) => {
                    let (b_base, b_off) = addr_for_pkt_off(bf.offset)?;
                    let m = b.cvt_bf16_to_f32(b.ld_global_u16(
                        b_base,
                        b.add_u32(b_off, b.shl_u32(sub, b.const_u32(1))),
                    ));
                    Some(match bf.sign {
                        seismic_operand::BiasSign::Add => m,
                        seismic_operand::BiasSign::Sub => b.mul_f32(m, b.const_f32(-1.0)),
                    })
                }
                None => None,
            };
            Ok(DecodedScaleParts {
                scale,
                bias,
                scale_factor: scale,
                bias_factor: bias,
                scale_code: None,
                bias_code: None,
            })
        }
        ScaleLayout::DirectF32 {
            scale_offset,
            bias_offset,
        } => {
            let (s_base, s_off) = addr_for_pkt_off(scale_offset)?;
            let scale = b.ld_global_f32(s_base, b.add_u32(s_off, b.shl_u32(sub, b.const_u32(2))));
            let bias = match bias_offset {
                Some(bf) => {
                    let (b_base, b_off) = addr_for_pkt_off(bf.offset)?;
                    let m =
                        b.ld_global_f32(b_base, b.add_u32(b_off, b.shl_u32(sub, b.const_u32(2))));
                    Some(match bf.sign {
                        seismic_operand::BiasSign::Add => m,
                        seismic_operand::BiasSign::Sub => b.mul_f32(m, b.const_f32(-1.0)),
                    })
                }
                None => None,
            };
            Ok(DecodedScaleParts {
                scale,
                bias,
                scale_factor: scale,
                bias_factor: bias,
                scale_code: None,
                bias_code: None,
            })
        }
        ScaleLayout::DirectUe4m3 { offset } => {
            let (s_base, s_off) = addr_for_pkt_off(offset)?;
            let raw = b.ld_global_u8(s_base, b.add_u32(s_off, sub));
            let scale = decode_ue4m3_to_f32(b, raw);
            Ok(DecodedScaleParts {
                scale,
                bias: None,
                scale_factor: scale,
                bias_factor: None,
                scale_code: None,
                bias_code: None,
            })
        }
        ScaleLayout::DirectE8m0 { offset } => {
            let (s_base, s_off) = addr_for_pkt_off(offset)?;
            let raw = b.ld_global_u8(s_base, b.add_u32(s_off, sub));
            let scale = decode_e8m0_to_f32_exact(b, raw);
            Ok(DecodedScaleParts {
                scale,
                bias: None,
                scale_factor: scale,
                bias_factor: None,
                scale_code: None,
                bias_code: None,
            })
        }
        ScaleLayout::SuperF16Packed4ScaleMin {
            d_offset,
            dmin_offset,
            scales_offset,
        } => {
            let (d_base, d_off) = addr_for_pkt_off(d_offset)?;
            let (dm_base, dm_off) = addr_for_pkt_off(dmin_offset)?;
            let (sc_base, sc_off) = addr_for_pkt_off(scales_offset)?;
            let d = b.cvt_f16_to_f32(b.ld_global_u16(d_base, d_off));
            let dmin = b.cvt_f16_to_f32(b.ld_global_u16(dm_base, dm_off));
            let sc_byte = b.ld_global_u8(sc_base, b.add_u32(sc_off, sub));
            let sc_code = b.and_u32(sc_byte, b.const_u32(0x0F));
            let mn_code = b.shr_u32(sc_byte, b.const_u32(4));
            let scale = b.mul_f32(d, u32_to_f32(b, sc_code));
            let bias = b.mul_f32(b.mul_f32(dmin, u32_to_f32(b, mn_code)), b.const_f32(-1.0));
            Ok(DecodedScaleParts {
                scale,
                bias: Some(bias),
                scale_factor: d,
                bias_factor: Some(dmin),
                scale_code: Some(sc_code),
                bias_code: Some(mn_code),
            })
        }
        ScaleLayout::SuperF16Packed6ScaleMin {
            d_offset,
            dmin_offset,
            scales_offset,
        } => {
            let (d_base, d_off) = addr_for_pkt_off(d_offset)?;
            let (dm_base, dm_off) = addr_for_pkt_off(dmin_offset)?;
            let (sc_base, sc_off) = addr_for_pkt_off(scales_offset)?;
            let d = b.cvt_f16_to_f32(b.ld_global_u16(d_base, d_off));
            let dmin = b.cvt_f16_to_f32(b.ld_global_u16(dm_base, dm_off));
            // Branchless decode over the 12-byte packed scale array (`idx = sub & 3` in `0..4`):
            // eliminates 50/50 warp/simdgroup divergence inside inner K loops.
            let idx = b.and_u32(sub, b.const_u32(3));
            let b0 = b.ld_global_u8(sc_base, b.add_u32(sc_off, idx));
            let b1 = b.ld_global_u8(sc_base, b.add_u32(sc_off, b.add_u32(idx, b.const_u32(4))));
            let b2 = b.ld_global_u8(sc_base, b.add_u32(sc_off, b.add_u32(idx, b.const_u32(8))));
            let c63 = b.const_u32(63);
            let c4 = b.const_u32(4);
            let c6 = b.const_u32(6);
            let s_lo = b.and_u32(b0, c63);
            let m_lo = b.and_u32(b1, c63);
            let s_hi = b.or_u32(
                b.and_u32(b2, b.const_u32(0x0F)),
                b.shl_u32(b.shr_u32(b0, c6), c4),
            );
            let m_hi = b.or_u32(b.shr_u32(b2, c4), b.shl_u32(b.shr_u32(b1, c6), c4));
            let is_lo4 = b.cmp_u32(SimtCmp::Lt, sub, c4);
            let sc_val = b.selp_u32(s_lo, s_hi, is_lo4);
            let mn_val = b.selp_u32(m_lo, m_hi, is_lo4);
            let scale = b.mul_f32(d, u32_to_f32(b, sc_val));
            let bias = b.mul_f32(b.mul_f32(dmin, u32_to_f32(b, mn_val)), b.const_f32(-1.0));
            Ok(DecodedScaleParts {
                scale,
                bias: Some(bias),
                scale_factor: d,
                bias_factor: Some(dmin),
                scale_code: Some(sc_val),
                bias_code: Some(mn_val),
            })
        }
        ScaleLayout::SuperF16Packed6Offset32 {
            d_offset,
            scales_offset,
        } => {
            let (d_base, d_off) = addr_for_pkt_off(d_offset)?;
            let (sc_base, sc_off) = addr_for_pkt_off(scales_offset)?;
            let d = b.cvt_f16_to_f32(b.ld_global_u16(d_base, d_off));
            // Branchless decode over the 12-byte packed 6-bit scale array:
            // eliminates 50/50 warp/subgroup divergence and Function-storage
            // `OpVariable` churn inside inner K loops (`sub < 8` -> low nibble
            // of `scales[sub]`, `sub >= 8` -> high nibble of `scales[sub - 8]`).
            let lo_byte = b.ld_global_u8(
                sc_base,
                b.add_u32(sc_off, b.and_u32(sub, b.const_u32(7))),
            );
            let lo_shift = b.shl_u32(b.shr_u32(sub, b.const_u32(3)), b.const_u32(2));
            let lo = b.and_u32(b.shr_u32(lo_byte, lo_shift), b.const_u32(0x0F));
            let hi_byte = b.ld_global_u8(
                sc_base,
                b.add_u32(
                    sc_off,
                    b.add_u32(b.const_u32(8), b.and_u32(sub, b.const_u32(3))),
                ),
            );
            let hi_shift = b.shl_u32(b.shr_u32(sub, b.const_u32(2)), b.const_u32(1));
            let hi = b.and_u32(b.shr_u32(hi_byte, hi_shift), b.const_u32(3));
            let raw6 = b.or_u32(lo, b.shl_u32(hi, b.const_u32(4)));
            let sc_code = b.sub_u32(raw6, b.const_u32(32));
            let scale = b.mul_f32(d, b.add_f32(u32_to_f32(b, raw6), b.const_f32(-32.0)));
            Ok(DecodedScaleParts {
                scale,
                bias: None,
                scale_factor: d,
                bias_factor: None,
                scale_code: Some(sc_code),
                bias_code: None,
            })
        }
        ScaleLayout::SuperF16SignedI8 {
            d_offset,
            scales_offset,
        } => {
            let (d_base, d_off) = addr_for_pkt_off(d_offset)?;
            let (sc_base, sc_off) = addr_for_pkt_off(scales_offset)?;
            let d = b.cvt_f16_to_f32(b.ld_global_u16(d_base, d_off));
            let sc_raw = b.ld_global_u8(sc_base, b.add_u32(sc_off, sub));
            let sc_code = sign_extend_i8_to_i32(b, sc_raw);
            let sc_f = decode_signed_i8_to_f32(b, sc_raw);
            Ok(DecodedScaleParts {
                scale: b.mul_f32(d, sc_f),
                bias: None,
                scale_factor: d,
                bias_factor: None,
                scale_code: Some(sc_code),
                bias_code: None,
            })
        }
        ScaleLayout::HierarchicalPacked {
            scale_factor_offset,
            bias_factor_offset,
            factor_is_f32,
            factor_exponent,
            coeff_offset,
            coeff_bits,
            coeff_fields,
            coeff_semantics,
            subtract_bias,
            signed_bias_exponent,
        } => {
            let (sf_base, sf_off) = addr_for_pkt_off(scale_factor_offset)?;
            let d = if factor_is_f32 {
                b.ld_global_f32(sf_base, sf_off)
            } else {
                b.cvt_f16_to_f32(b.ld_global_u16(sf_base, sf_off))
            };
            let (c_base, c_off) = addr_for_pkt_off(coeff_offset)?;
            let fields = u32::from(coeff_fields.max(1));
            let sc_idx = if fields == 1 {
                sub
            } else {
                b.mul_u32(sub, b.const_u32(fields))
            };
            let sc_raw = extract_sequential_bits_runtime(b, c_base, c_off, coeff_bits, sc_idx)?;
            let sc_code = decode_coeff_i32(b, coeff_semantics, sc_raw);
            let sc_f = decode_coeff_f32(b, coeff_semantics, sc_raw);
            let scale = apply_pow2_f32(b, b.mul_f32(d, sc_f), i32::from(factor_exponent));
            let (bias, bias_factor, bias_code) = if let Some(be) = signed_bias_exponent {
                let (signed_bias, signed_code) = decode_signed_local_bias(
                    b,
                    d,
                    sc_code,
                    sc_f,
                    sc_raw,
                    coeff_semantics,
                    factor_exponent,
                    be,
                );
                (Some(signed_bias), Some(d), Some(signed_code))
            } else {
                match bias_factor_offset {
                    Some(bo) => {
                        let (bf_base, bf_off) = addr_for_pkt_off(bo)?;
                        let dmin = if factor_is_f32 {
                            b.ld_global_f32(bf_base, bf_off)
                        } else {
                            b.cvt_f16_to_f32(b.ld_global_u16(bf_base, bf_off))
                        };
                        let mn_idx = b.add_u32(sc_idx, b.const_u32(1));
                        let mn_raw =
                            extract_sequential_bits_runtime(b, c_base, c_off, coeff_bits, mn_idx)?;
                        let mn_code = decode_coeff_i32(b, coeff_semantics, mn_raw);
                        let val = apply_pow2_f32(
                            b,
                            b.mul_f32(dmin, decode_coeff_f32(b, coeff_semantics, mn_raw)),
                            i32::from(factor_exponent),
                        );
                        let signed_val = if subtract_bias {
                            b.mul_f32(val, b.const_f32(-1.0))
                        } else {
                            val
                        };
                        (Some(signed_val), Some(dmin), Some(mn_code))
                    }
                    None => (None, None, None),
                }
            };
            Ok(DecodedScaleParts {
                scale,
                bias,
                // `.scale_factor` / `.bias_factor` expose the raw stored factor `d`
                // before `2^factor_exponent` scaling, matching `lang/repr.rs:1605`
                // (Astra `m4nppp` #2).
                scale_factor: d,
                bias_factor,
                scale_code: Some(sc_code),
                bias_code,
            })
        }
    }
}

/// Apply exact power-of-two factor scaling `val * 2^exponent` when `exponent != 0`.
pub(super) fn apply_pow2_f32<B: SimtBuilder>(b: &B, val: B::F32, exponent: i32) -> B::F32 {
    if exponent == 0 {
        val
    } else {
        b.mul_f32(val, b.const_f32(2.0f32.powi(exponent)))
    }
}

/// Compute the signed-local bias `(f32_bias, u32_signed_code)` for `SignedLocalOdd`
/// (`IQ1_S`: `d * (sign ? -(2s+1) : +(2s+1)) * 2^(factor_exponent + signed_bias_exponent)`).
#[allow(clippy::too_many_arguments)]
fn decode_signed_local_bias<B: SimtBuilder>(
    b: &B,
    d: B::F32,
    sc_code: B::U32,
    sc_f: B::F32,
    sc_raw: B::U32,
    coeff_semantics: CoeffSemantics,
    factor_exponent: i8,
    signed_bias_exponent: i8,
) -> (B::F32, B::U32) {
    let (signed_code, signed_f) = match coeff_semantics {
        CoeffSemantics::SignedLocalOdd { scale_bits, .. } => {
            let sign_bit = b.and_u32(
                b.shr_u32(sc_raw, b.const_u32(u32::from(scale_bits))),
                b.const_u32(1),
            );
            let is_neg = b.cmp_u32(SimtCmp::Ne, sign_bit, b.const_u32(0));
            let neg_code = b.sub_u32(b.const_u32(0), sc_code);
            let neg_f = b.mul_f32(sc_f, b.const_f32(-1.0));
            (
                b.selp_u32(neg_code, sc_code, is_neg),
                b.selp_f32(neg_f, sc_f, is_neg),
            )
        }
        _ => (sc_code, sc_f),
    };
    let total_exp = i32::from(factor_exponent) + i32::from(signed_bias_exponent);
    let bias = apply_pow2_f32(b, b.mul_f32(d, signed_f), total_exp);
    (bias, signed_code)
}

/// Compile-time check whether a [`ScaleLayout`] produces a non-`None` bias term.
pub(super) const fn scale_layout_has_bias(layout: ScaleLayout) -> bool {
    match layout {
        ScaleLayout::DirectF16 { bias_offset, .. }
        | ScaleLayout::DirectBf16 { bias_offset, .. }
        | ScaleLayout::DirectF32 { bias_offset, .. } => bias_offset.is_some(),
        ScaleLayout::DirectUe4m3 { .. }
        | ScaleLayout::DirectE8m0 { .. }
        | ScaleLayout::SuperF16Packed6Offset32 { .. }
        | ScaleLayout::SuperF16SignedI8 { .. } => false,
        ScaleLayout::SuperF16Packed4ScaleMin { .. }
        | ScaleLayout::SuperF16Packed6ScaleMin { .. } => true,
        ScaleLayout::HierarchicalPacked {
            bias_factor_offset,
            signed_bias_exponent,
            ..
        } => bias_factor_offset.is_some() || signed_bias_exponent.is_some(),
    }
}

/// Compile-time greatest common divisor for alignment proofs.
pub(super) const fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Load `num_words` consecutive 32-bit little-endian words (`4 * num_words` bytes)
/// starting at `base + byte_off` with hardware-safe alignment and streaming cache hints.
///
/// - `proven_align >= 16`: 128-bit `ld_global_v4_u32(..., streaming)` + 32-bit tail.
/// - `proven_align >= 4`: 32-bit `ld_global_u32(..., streaming)`.
/// - `proven_align == 2` with `addr_align_low`:
///   - When `can_read_before_2` (e.g. `Q8_0`, `Q4_0`, `Q6_K` `qh`, `Q3_K` `qs`): **100%
///     branchless** aligned-down streaming `ld_global_u32` + 2B tail + `selp_u32`
///     (zero warp/simdgroup divergence, zero OOB reads).
///   - When `can_read_after_2` (e.g. `Q6_K` `ql`, `Q3_K` `hmask`): **100% branchless**
///     2B head + aligned-up streaming `ld_global_u32` + `selp_u32`.
///   - Otherwise: guarded `if_else` fallback.
/// - `proven_align == 1`: byte-packed fallback.
#[allow(clippy::too_many_arguments)]
pub(super) fn load_contiguous_u32_words<B: SimtBuilder>(
    b: &B,
    base: B::U64,
    byte_off: B::U32,
    addr_align_low: Option<B::U32>,
    num_words: usize,
    proven_align: u32,
    can_read_before_2: bool,
    can_read_after_2: bool,
    streaming: bool,
) -> Result<Vec<B::U32>, String> {
    if num_words == 0 {
        return Ok(Vec::new());
    }
    let mode = if streaming {
        seismic_schedule::AccessMode::Streaming
    } else {
        seismic_schedule::AccessMode::RetainHint
    };
    if proven_align >= 16 && proven_align % 16 == 0 {
        let mut words = Vec::with_capacity(num_words);
        let mut i = 0usize;
        while i + 4 <= num_words {
            let off = if i == 0 {
                byte_off
            } else {
                b.add_u32(byte_off, b.const_u32((i * 4) as u32))
            };
            let win = crate::Window16B::from_proven_alignment(base, off, proven_align, 16)
                .expect("proven_align >= 16 && proven_align % 16 == 0 and i + 4 <= num_words");
            let v = b.ld_global_v4_u32_with_mode(win, mode);
            words.extend_from_slice(&v);
            i += 4;
        }
        while i + 2 <= num_words {
            let off = if i == 0 {
                byte_off
            } else {
                b.add_u32(byte_off, b.const_u32((i * 4) as u32))
            };
            let v = b.ld_global_v2_u32_with_mode(base, off, mode);
            words.extend_from_slice(&v);
            i += 2;
        }
        while i < num_words {
            let off = if i == 0 {
                byte_off
            } else {
                b.add_u32(byte_off, b.const_u32((i * 4) as u32))
            };
            words.push(b.ld_global_u32_with_mode(base, off, mode));
            i += 1;
        }
        return Ok(words);
    }
    if proven_align >= 8 && proven_align % 8 == 0 {
        let mut words = Vec::with_capacity(num_words);
        let mut i = 0usize;
        while i + 2 <= num_words {
            let off = if i == 0 {
                byte_off
            } else {
                b.add_u32(byte_off, b.const_u32((i * 4) as u32))
            };
            let v = b.ld_global_v2_u32(base, off, streaming);
            words.extend_from_slice(&v);
            i += 2;
        }
        while i < num_words {
            let off = if i == 0 {
                byte_off
            } else {
                b.add_u32(byte_off, b.const_u32((i * 4) as u32))
            };
            words.push(b.ld_global_u32(base, off, streaming));
            i += 1;
        }
        return Ok(words);
    }
    if proven_align >= 4 && proven_align % 4 == 0 {
        let mut words = Vec::with_capacity(num_words);
        for i in 0..num_words {
            let off = if i == 0 {
                byte_off
            } else {
                b.add_u32(byte_off, b.const_u32((i * 4) as u32))
            };
            words.push(b.ld_global_u32(base, off, streaming));
        }
        return Ok(words);
    }
    if proven_align >= 2 && proven_align % 2 == 0 {
        let c16 = b.const_u32(16);
        if let Some(align_low) = addr_align_low {
            let zero_u = b.const_u32(0);
            let mis = b.and_u32(align_low, b.const_u32(2));
            let is_mis = b.cmp_u32(SimtCmp::Ne, mis, zero_u);

            if can_read_before_2 {
                // Branchless align-down: `off_down = byte_off - mis` is always 4-byte aligned
                // and in-bounds (`byte_off >= 2`), plus 2B tail at `byte_off + 4*N - 2`.
                let off_down = b.sub_u32(byte_off, mis);
                let mut raw_u = Vec::with_capacity(num_words);
                for i in 0..num_words {
                    let off = if i == 0 {
                        off_down
                    } else {
                        b.add_u32(off_down, b.const_u32((i * 4) as u32))
                    };
                    raw_u.push(b.ld_global_u32(base, off, streaming));
                }
                let tail_base = (num_words * 4 - 2) as u32;
                let h_tail = b.ld_global_u16_zext(base, b.add_u32(byte_off, b.const_u32(tail_base)));
                let mut words = Vec::with_capacity(num_words);
                for i in 0..num_words {
                    let next_u = if i + 1 < num_words { raw_u[i + 1] } else { h_tail };
                    let shifted = b.or_u32(b.shr_u32(raw_u[i], c16), b.shl_u32(next_u, c16));
                    words.push(b.selp_u32(shifted, raw_u[i], is_mis));
                }
                return Ok(words);
            }

            if can_read_after_2 {
                // Branchless align-up: 2B head at `byte_off`, plus `off_up = byte_off + mis`
                // which is always 4-byte aligned and in-bounds (`byte_off + 4*N + 2 <= blk_end`).
                let h_head = b.ld_global_u16_zext(base, byte_off);
                let off_up = b.add_u32(byte_off, mis);
                let mut raw_u = Vec::with_capacity(num_words);
                for i in 0..num_words {
                    let off = if i == 0 {
                        off_up
                    } else {
                        b.add_u32(off_up, b.const_u32((i * 4) as u32))
                    };
                    raw_u.push(b.ld_global_u32(base, off, streaming));
                }
                let mut words = Vec::with_capacity(num_words);
                for i in 0..num_words {
                    let prev_hi = if i == 0 {
                        h_head
                    } else {
                        b.shr_u32(raw_u[i - 1], c16)
                    };
                    let shifted = b.or_u32(prev_hi, b.shl_u32(raw_u[i], c16));
                    words.push(b.selp_u32(shifted, raw_u[i], is_mis));
                }
                return Ok(words);
            }

            let words: Vec<B::U32> = (0..num_words).map(|_| b.alloc_u32(zero_u)).collect();
            let is_4b = b.cmp_u32(SimtCmp::Eq, mis, zero_u);
            b.if_else(
                is_4b,
                |b| {
                    for (i, &dst) in words.iter().enumerate() {
                        let off = if i == 0 {
                            byte_off
                        } else {
                            b.add_u32(byte_off, b.const_u32((i * 4) as u32))
                        };
                        b.assign_u32(dst, b.ld_global_u32(base, off, streaming));
                    }
                    Ok(())
                },
                |b| {
                    let h0 = b.ld_global_u16_zext(base, byte_off);
                    let mut mids = Vec::with_capacity(num_words.saturating_sub(1));
                    for i in 0..num_words.saturating_sub(1) {
                        let off = b.add_u32(byte_off, b.const_u32((2 + i * 4) as u32));
                        mids.push(b.ld_global_u32(base, off, streaming));
                    }
                    let tail_base = (num_words * 4 - 2) as u32;
                    let h1 = b.ld_global_u16_zext(base, b.add_u32(byte_off, b.const_u32(tail_base)));
                    if num_words == 1 {
                        b.assign_u32(words[0], b.or_u32(h0, b.shl_u32(h1, c16)));
                    } else {
                        b.assign_u32(words[0], b.or_u32(h0, b.shl_u32(mids[0], c16)));
                        for i in 1..num_words - 1 {
                            b.assign_u32(
                                words[i],
                                b.or_u32(b.shr_u32(mids[i - 1], c16), b.shl_u32(mids[i], c16)),
                            );
                        }
                        b.assign_u32(
                            words[num_words - 1],
                            b.or_u32(b.shr_u32(mids[num_words - 2], c16), b.shl_u32(h1, c16)),
                        );
                    }
                    Ok(())
                },
            )?;
            return Ok(words);
        }
        let mut words = Vec::with_capacity(num_words);
        for i in 0..num_words {
            let base_i = (i * 4) as u32;
            let off0 = if base_i == 0 {
                byte_off
            } else {
                b.add_u32(byte_off, b.const_u32(base_i))
            };
            let lo16 = b.ld_global_u16_zext(base, off0);
            let hi16 = b.ld_global_u16_zext(base, b.add_u32(byte_off, b.const_u32(base_i + 2)));
            words.push(b.or_u32(lo16, b.shl_u32(hi16, c16)));
        }
        return Ok(words);
    }
    let c8 = b.const_u32(8);
    let c16 = b.const_u32(16);
    let c24 = b.const_u32(24);
    let mut words = Vec::with_capacity(num_words);
    for i in 0..num_words {
        let base_i = (i * 4) as u32;
        let b0 = b.ld_global_u8(
            base,
            if base_i == 0 {
                byte_off
            } else {
                b.add_u32(byte_off, b.const_u32(base_i))
            },
        );
        let b1 = b.ld_global_u8(base, b.add_u32(byte_off, b.const_u32(base_i + 1)));
        let b2 = b.ld_global_u8(base, b.add_u32(byte_off, b.const_u32(base_i + 2)));
        let b3 = b.ld_global_u8(base, b.add_u32(byte_off, b.const_u32(base_i + 3)));
        let w = b.or_u32(
            b.or_u32(b0, b.shl_u32(b1, c8)),
            b.or_u32(b.shl_u32(b2, c16), b.shl_u32(b3, c24)),
        );
        words.push(w);
    }
    Ok(words)
}

/// Advance a [`DenseRowSource`] by `k_base` elements once per K-block/sub-block so
/// subsequent element loads at constant offsets avoid repeated 64-bit `mul_wide_u32` +
/// `add_base_u64` address arithmetic.
pub(super) fn advance_dense_row_source<B: SimtBuilder>(
    b: &B,
    x_row_src: DenseRowSource<B>,
    k_base: B::U32,
    x_dtype: DType,
) -> DenseRowSource<B> {
    let elem_bytes = x_dtype.bytes() as u32;
    match x_row_src {
        DenseRowSource::Global(base) => {
            let byte_off_64 = b.mul_wide_u32(k_base, b.const_u32(elem_bytes));
            DenseRowSource::Global(b.add_base_u64(base, byte_off_64))
        }
        DenseRowSource::Shared(smem_base) => {
            let byte_off = if elem_bytes.is_power_of_two() {
                let sh = elem_bytes.trailing_zeros();
                if sh == 0 {
                    k_base
                } else {
                    b.shl_u32(k_base, b.const_u32(sh))
                }
            } else {
                b.mul_u32(k_base, b.const_u32(elem_bytes))
            };
            DenseRowSource::Shared(b.add_u32(smem_base, byte_off))
        }
    }
}

/// Load 2 consecutive dense elements at constant `elem_offset` from an already-advanced
/// [`DenseRowSource`] (zero per-load 64-bit address math).
pub(super) fn load_dense_2_f32_offset<B: SimtBuilder>(
    b: &B,
    x_kb_src: DenseRowSource<B>,
    elem_offset: u32,
    x_dtype: DType,
    x_aligned_even: bool,
) -> Result<[B::F32; 2], String> {
    if x_aligned_even && elem_offset % 2 == 0 {
        match x_dtype {
            DType::F32 => {
                let v = match x_kb_src {
                    DenseRowSource::Global(ptr) => {
                        b.ld_global_v2_u32(ptr, b.const_u32(elem_offset * 4), false)
                    }
                    DenseRowSource::Shared(smem_base) => {
                        let s0 = if elem_offset == 0 {
                            smem_base
                        } else {
                            b.add_u32(smem_base, b.const_u32(elem_offset * 4))
                        };
                        [
                            b.ld_shared_u32(s0),
                            b.ld_shared_u32(b.add_u32(s0, b.const_u32(4))),
                        ]
                    }
                };
                return Ok([
                    b.bitcast_u32_to_f32(v[0]),
                    b.bitcast_u32_to_f32(v[1]),
                ]);
            }
            DType::F16 => {
                let w = match x_kb_src {
                    DenseRowSource::Global(ptr) => {
                        b.ld_global_u32(ptr, b.const_u32(elem_offset * 2), false)
                    }
                    DenseRowSource::Shared(smem_base) => {
                        let off = if elem_offset == 0 {
                            smem_base
                        } else {
                            b.add_u32(smem_base, b.const_u32(elem_offset * 2))
                        };
                        b.ld_shared_u32(off)
                    }
                };
                return Ok(b.unpack_f16x2_to_f32(w));
            }
            DType::BF16 => {
                let w = match x_kb_src {
                    DenseRowSource::Global(ptr) => {
                        b.ld_global_u32(ptr, b.const_u32(elem_offset * 2), false)
                    }
                    DenseRowSource::Shared(smem_base) => {
                        let off = if elem_offset == 0 {
                            smem_base
                        } else {
                            b.add_u32(smem_base, b.const_u32(elem_offset * 2))
                        };
                        b.ld_shared_u32(off)
                    }
                };
                let c16 = b.const_u32(16);
                let mask_hi = b.const_u32(0xFFFF_0000);
                return Ok([
                    b.bitcast_u32_to_f32(b.shl_u32(w, c16)),
                    b.bitcast_u32_to_f32(b.and_u32(w, mask_hi)),
                ]);
            }
            DType::I32 | DType::U32 | DType::Bool | DType::U64 => {}
        }
    }
    let k0 = b.const_u32(elem_offset);
    Ok([
        load_dense_elem_f32(b, x_kb_src, k0, x_dtype, false)?,
        load_dense_elem_f32(b, x_kb_src, b.const_u32(elem_offset + 1), x_dtype, false)?,
    ])
}

/// Widen `k_base * elem_bytes` in 64-bit before adding to `base`, so large rows
/// (e.g. `K = 2^30 + 64` F32) never wrap `k_base << log2(elem_bytes)` in 32 bits.
fn global_dense_elem_addr<B: SimtBuilder>(
    b: &B,
    base: B::U64,
    k_base: B::U32,
    elem_offset: u32,
    elem_bytes: u32,
) -> (B::U64, B::U32) {
    let byte_off_64 = b.mul_wide_u32(k_base, b.const_u32(elem_bytes));
    let ptr = b.add_base_u64(base, byte_off_64);
    (ptr, b.const_u32(elem_offset * elem_bytes))
}

/// Vectorized 128-bit (`v4.u32` for F32) / 64-bit (`2x u32` for F16/BF16) dense activation
/// loader for 4 consecutive elements starting at `k_base + elem_offset`, keeping peak live
/// registers minimal (4 FP32 regs instead of 32–64).
pub(super) fn load_dense_4_f32<B: SimtBuilder>(
    b: &B,
    x_row_src: DenseRowSource<B>,
    k_base: B::U32,
    elem_offset: u32,
    x_dtype: DType,
    x_aligned_16b: bool,
) -> Result<[B::F32; 4], String> {
    if x_aligned_16b {
        match x_dtype {
            DType::F32 => {
                let v = match x_row_src {
                    DenseRowSource::Global(base) => {
                        let (ptr, off) = global_dense_elem_addr(b, base, k_base, elem_offset, 4);
                        b.ld_global_v4_u32_with_mode(
                            crate::Window16B::verified(ptr, off, "x_aligned_16b_f32x4"),
                            seismic_schedule::AccessMode::RetainHint,
                        )
                    }
                    DenseRowSource::Shared(smem_base) => {
                        let byte_base = b.shl_u32(k_base, b.const_u32(2));
                        let off = if elem_offset == 0 {
                            byte_base
                        } else {
                            b.add_u32(byte_base, b.const_u32(elem_offset * 4))
                        };
                        b.ld_shared_u32x4(b.add_u32(smem_base, off))
                    }
                };
                return Ok([
                    b.bitcast_u32_to_f32(v[0]),
                    b.bitcast_u32_to_f32(v[1]),
                    b.bitcast_u32_to_f32(v[2]),
                    b.bitcast_u32_to_f32(v[3]),
                ]);
            }
            DType::F16 => {
                let (w0, w1) = match x_row_src {
                    DenseRowSource::Global(base) => {
                        let (ptr, off) = global_dense_elem_addr(b, base, k_base, elem_offset, 2);
                        let v = b.ld_global_v2_u32_with_mode(
                            ptr,
                            off,
                            seismic_schedule::AccessMode::RetainHint,
                        );
                        (v[0], v[1])
                    }
                    DenseRowSource::Shared(smem_base) => {
                        let byte_base = b.shl_u32(k_base, b.const_u32(1));
                        let off0 = if elem_offset == 0 {
                            byte_base
                        } else {
                            b.add_u32(byte_base, b.const_u32(elem_offset * 2))
                        };
                        let off1 = b.add_u32(off0, b.const_u32(4));
                        (
                            b.ld_shared_u32(b.add_u32(smem_base, off0)),
                            b.ld_shared_u32(b.add_u32(smem_base, off1)),
                        )
                    }
                };
                let [x0, x1] = b.unpack_f16x2_to_f32(w0);
                let [x2, x3] = b.unpack_f16x2_to_f32(w1);
                return Ok([x0, x1, x2, x3]);
            }
            DType::BF16 => {
                let (w0, w1) = match x_row_src {
                    DenseRowSource::Global(base) => {
                        let (ptr, off) = global_dense_elem_addr(b, base, k_base, elem_offset, 2);
                        let v = b.ld_global_v2_u32_with_mode(
                            ptr,
                            off,
                            seismic_schedule::AccessMode::RetainHint,
                        );
                        (v[0], v[1])
                    }
                    DenseRowSource::Shared(smem_base) => {
                        let byte_base = b.shl_u32(k_base, b.const_u32(1));
                        let off0 = if elem_offset == 0 {
                            byte_base
                        } else {
                            b.add_u32(byte_base, b.const_u32(elem_offset * 2))
                        };
                        let off1 = b.add_u32(off0, b.const_u32(4));
                        (
                            b.ld_shared_u32(b.add_u32(smem_base, off0)),
                            b.ld_shared_u32(b.add_u32(smem_base, off1)),
                        )
                    }
                };
                let c16 = b.const_u32(16);
                let mask_hi = b.const_u32(0xFFFF_0000);
                return Ok([
                    b.bitcast_u32_to_f32(b.shl_u32(w0, c16)),
                    b.bitcast_u32_to_f32(b.and_u32(w0, mask_hi)),
                    b.bitcast_u32_to_f32(b.shl_u32(w1, c16)),
                    b.bitcast_u32_to_f32(b.and_u32(w1, mask_hi)),
                ]);
            }
            DType::I32 | DType::U32 | DType::Bool | DType::U64 => {}
        }
    }
    let k0 = if elem_offset == 0 {
        k_base
    } else {
        b.add_u32(k_base, b.const_u32(elem_offset))
    };
    Ok([
        load_dense_elem_f32(b, x_row_src, k0, x_dtype, false)?,
        load_dense_elem_f32(b, x_row_src, b.add_u32(k0, b.const_u32(1)), x_dtype, false)?,
        load_dense_elem_f32(b, x_row_src, b.add_u32(k0, b.const_u32(2)), x_dtype, false)?,
        load_dense_elem_f32(b, x_row_src, b.add_u32(k0, b.const_u32(3)), x_dtype, false)?,
    ])
}

/// Branchless register-SWAR code decoder (`raw_shifted` has the code bits in its LSBs;
/// `mask` masks out upper bits; `pre_xor_sign` is true when `SignedI8` words were already
/// XORed with `0x8080_8080` across all 4 bytes at once).
pub(super) fn decode_swar_code_f32<B: SimtBuilder>(
    b: &B,
    semantics: CodeSemantics,
    raw_shifted: B::U32,
    mask: u32,
    pre_xor_sign: bool,
) -> Result<B::F32, String> {
    let magic_u = b.const_u32(SWAR_F32_MAGIC_U32);
    match semantics {
        CodeSemantics::Unsigned if mask <= 0xFF => {
            let bits = b.lop3_u32(raw_shifted, b.const_u32(mask), magic_u, 0xEA);
            Ok(b.add_f32(b.bitcast_u32_to_f32(bits), b.const_f32(-SWAR_F32_MAGIC_F32)))
        }
        CodeSemantics::Offset(bias) if mask <= 0xFF && bias.abs() <= 256 => {
            let bits = b.lop3_u32(raw_shifted, b.const_u32(mask), magic_u, 0xEA);
            Ok(b.add_f32(
                b.bitcast_u32_to_f32(bits),
                b.const_f32(-(SWAR_F32_MAGIC_F32 + f32::from(bias))),
            ))
        }
        CodeSemantics::SignedI8 => {
            let biased = if pre_xor_sign {
                raw_shifted
            } else {
                b.xor_u32(raw_shifted, b.const_u32(0x80))
            };
            let bits = b.lop3_u32(biased, b.const_u32(0xFF), magic_u, 0xEA);
            Ok(b.add_f32(
                b.bitcast_u32_to_f32(bits),
                b.const_f32(-(SWAR_F32_MAGIC_F32 + 128.0)),
            ))
        }
        CodeSemantics::Odd(k) if mask <= 0xFF => {
            let bits = b.lop3_u32(raw_shifted, b.const_u32(mask), magic_u, 0xEA);
            let q_u = b.add_f32(b.bitcast_u32_to_f32(bits), b.const_f32(-SWAR_F32_MAGIC_F32));
            Ok(b.fma_f32(
                b.const_f32(2.0),
                q_u,
                b.const_f32((1 - 2 * i32::from(k)) as f32),
            ))
        }
        CodeSemantics::FloatE2M1 => Ok(decode_e2m1_to_f32(b, raw_shifted)),
        _ => decode_code_f32(b, semantics, b.and_u32(raw_shifted, b.const_u32(mask))),
    }
}

/// Streaming 2-accumulator FMA state for a single sub-block (4 FP32 regs max).
/// Per-row 2-way dot-product accumulator (`dot0, dot1` only — 2 f32 regs/row).
pub(super) struct SubblockDot<B: SimtBuilder> {
    dot0: B::F32,
    dot1: Option<B::F32>,
}

impl<B: SimtBuilder> SubblockDot<B> {
    pub(super) fn new(b: &B) -> Self {
        Self::new_with_width(b, false)
    }

    pub(super) fn new_with_width(b: &B, single_acc: bool) -> Self {
        let z = b.const_f32(0.0);
        Self {
            dot0: z,
            dot1: (!single_acc).then_some(z),
        }
    }

    #[inline]
    pub(super) fn fma4(&mut self, b: &B, q: [B::F32; 4], x: [B::F32; 4]) {
        if let Some(d1) = self.dot1 {
            self.dot0 = b.fma_f32(q[0], x[0], self.dot0);
            let d1 = b.fma_f32(q[1], x[1], d1);
            self.dot0 = b.fma_f32(q[2], x[2], self.dot0);
            self.dot1 = Some(b.fma_f32(q[3], x[3], d1));
        } else {
            self.dot0 = b.fma_f32(q[0], x[0], self.dot0);
            self.dot0 = b.fma_f32(q[1], x[1], self.dot0);
            self.dot0 = b.fma_f32(q[2], x[2], self.dot0);
            self.dot0 = b.fma_f32(q[3], x[3], self.dot0);
        }
    }

    #[inline]
    pub(super) fn sum(&self, b: &B) -> B::F32 {
        match self.dot1 {
            Some(d1) => b.add_f32(self.dot0, d1),
            None => self.dot0,
        }
    }

    pub(super) fn fold_into(
        &self,
        b: &B,
        scale: B::F32,
        bias: Option<B::F32>,
        shared_x_sum: Option<B::F32>,
        acc: B::F32,
    ) {
        let sub_dot = self.sum(b);
        let next = b.fma_f32(scale, sub_dot, acc);
        if let (Some(bias_f), Some(xs)) = (bias, shared_x_sum) {
            b.assign_f32(acc, b.fma_f32(bias_f, xs, next));
        } else {
            b.assign_f32(acc, next);
        }
    }
}

/// Shared sub-block activation sum (`xsum0`, optional `xsum1`), accumulated ONCE
/// across all `num_cols` rows in multi-row-per-warp decode instead of once per row.
pub(super) struct SubblockXSum<B: SimtBuilder> {
    xsum0: B::F32,
    xsum1: Option<B::F32>,
    active: bool,
}

impl<B: SimtBuilder> SubblockXSum<B> {
    pub(super) fn new(b: &B, active: bool) -> Self {
        Self::new_with_width(b, active, false)
    }

    pub(super) fn new_with_width(b: &B, active: bool, single_acc: bool) -> Self {
        let z = b.const_f32(0.0);
        Self {
            xsum0: z,
            xsum1: (!single_acc).then_some(z),
            active,
        }
    }

    #[inline]
    pub(super) fn add4(&mut self, b: &B, x: [B::F32; 4]) {
        if self.active {
            if let Some(xs1) = self.xsum1 {
                self.xsum0 = b.add_f32(self.xsum0, x[0]);
                let xs1 = b.add_f32(xs1, x[1]);
                self.xsum0 = b.add_f32(self.xsum0, x[2]);
                self.xsum1 = Some(b.add_f32(xs1, x[3]));
            } else {
                let s01 = b.add_f32(x[0], x[1]);
                let s23 = b.add_f32(x[2], x[3]);
                self.xsum0 = b.add_f32(self.xsum0, b.add_f32(s01, s23));
            }
        }
    }

    pub(super) fn finish(&self, b: &B) -> Option<B::F32> {
        self.active.then(|| match self.xsum1 {
            Some(xs1) => b.add_f32(self.xsum0, xs1),
            None => self.xsum0,
        })
    }
}

/// SWAR-decode 4 consecutive sequential-packed codes from `word` starting at bit `base_bit`
/// (with `bit_width` in `{1, 2, 4, 8}`).
pub(super) fn decode_4_seq_from_word<B: SimtBuilder>(
    b: &B,
    word: B::U32,
    base_bit: u32,
    bit_width: u8,
    semantics: CodeSemantics,
    pre_xor_sign: bool,
) -> Result<[B::F32; 4], String> {
    let w_bits = u32::from(bit_width);
    let mask = if w_bits == 8 { 0xFFu32 } else { (1u32 << w_bits) - 1 };
    let mut out = [b.const_f32(0.0); 4];
    for i in 0..4usize {
        let shift = base_bit + (i as u32) * w_bits;
        let shifted = if shift == 0 {
            word
        } else {
            b.shr_u32(word, b.const_u32(shift))
        };
        out[i] = decode_swar_code_f32(b, semantics, shifted, mask, pre_xor_sign)?;
    }
    Ok(out)
}

/// SWAR-decode 4 elements packed one-per-byte (`shift_in_byte + i * 8`, `i = 0..4`)
/// inside a 32-bit `Layout::Rows8` code word.
pub(super) fn decode_4_byte_lanes_from_word<B: SimtBuilder>(
    b: &B,
    word: B::U32,
    shift_in_byte: u32,
    bit_width: u8,
    semantics: CodeSemantics,
    pre_xor_sign: bool,
) -> Result<[B::F32; 4], String> {
    let w_bits = u32::from(bit_width);
    let mask = if w_bits == 8 { 0xFFu32 } else { (1u32 << w_bits) - 1 };
    let mut out = [b.const_f32(0.0); 4];
    for i in 0..4usize {
        let shift = shift_in_byte + (i as u32) * 8;
        let shifted = if shift == 0 {
            word
        } else {
            b.shr_u32(word, b.const_u32(shift))
        };
        out[i] = decode_swar_code_f32(b, semantics, shifted, mask, pre_xor_sign)?;
    }
    Ok(out)
}

/// Resolve `(row_plane_idx, prefix_bits, within_bits, width_bits)` for a packet byte
/// offset inside a `Layout::Rows8` `Groups` plane (matching `PackedRowLayout::record_bit`).
fn rows8_group_member_info(
    row_layout: &PackedRowLayout,
    pkt_off: u16,
) -> Result<(usize, u64, u64, u64), String> {
    let (rp_idx, share_byte) = resolve_packed_rows_packet_offset(row_layout, pkt_off)?;
    let RowPlaneContent::Groups { planes, .. } = &row_layout.planes[rp_idx].content else {
        return Err(format!(
            "Rows8 scale offset {pkt_off} resolved to non-Groups plane {}",
            row_layout.planes[rp_idx].name
        ));
    };
    let share_bit = u64::from(share_byte) * 8;
    let mut prefix = 0u64;
    for &m in planes {
        let mp = &row_layout.packet.planes[m as usize];
        let bits = u64::from(mp.bytes_per_group) * 8;
        if share_bit < prefix + bits {
            let width = u64::from(mp.fields * mp.entry_bits);
            return Ok((rp_idx, prefix, share_bit - prefix, width));
        }
        prefix += bits;
    }
    Err(format!(
        "Rows8 share bit {share_bit} out of range for plane {}",
        row_layout.planes[rp_idx].name
    ))
}

/// Extract `bit_width` bits (`1..=16`) at an arbitrary runtime bit offset `bit_off`
/// from a `Layout::Rows8` group span `(span_base, span_off)`.
fn extract_rows8_bits_runtime<B: SimtBuilder>(
    b: &B,
    span_base: B::U64,
    span_off: B::U32,
    bit_off: B::U32,
    bit_width: u8,
) -> Result<B::U32, String> {
    if bit_width == 0 || bit_width > 16 {
        return Err(format!("unsupported Rows8 coeff bit_width {bit_width}"));
    }
    let byte_off = b.add_u32(span_off, b.shr_u32(bit_off, b.const_u32(3)));
    let bit_shift = b.and_u32(bit_off, b.const_u32(7));
    let raw = if bit_width <= 8 {
        let b0 = b.ld_global_u8(span_base, byte_off);
        let b1 = b.ld_global_u8(span_base, b.add_u32(byte_off, b.const_u32(1)));
        b.or_u32(b0, b.shl_u32(b1, b.const_u32(8)))
    } else {
        let b0 = b.ld_global_u8(span_base, byte_off);
        let b1 = b.ld_global_u8(span_base, b.add_u32(byte_off, b.const_u32(1)));
        let b2 = b.ld_global_u8(span_base, b.add_u32(byte_off, b.const_u32(2)));
        b.or_u32(
            b.or_u32(b0, b.shl_u32(b1, b.const_u32(8))),
            b.shl_u32(b2, b.const_u32(16)),
        )
    };
    let shifted = b.shr_u32(raw, bit_shift);
    let mask = (1u32 << u32::from(bit_width)) - 1;
    Ok(b.and_u32(shifted, b.const_u32(mask)))
}

/// Preload the per-super-block scalar factor(s) `(d, signed_dmin)` for a `Layout::Rows8`
/// scale layout once per super-block `blk`, avoiding redundant `num_sub`× loads inside the
/// inner sub-block loop (`8×` on Q4_K, `16×` on Q6_K).
pub(super) fn preload_rows8_super_factors<B: SimtBuilder, F>(
    b: &B,
    row_layout: &PackedRowLayout,
    layout: ScaleLayout,
    r_in_tile: B::U32,
    mut span_addr_for_plane: F,
) -> Result<Option<(B::F32, Option<B::F32>)>, String>
where
    F: FnMut(usize) -> Result<(B::U64, B::U32), String>,
{
    let scalar_addr = |b: &B,
                       pkt_off: u16,
                       span_fn: &mut F|
     -> Result<(B::U64, B::U32), String> {
        let (rp_idx, prefix_bits, within_bits, width) = rows8_group_member_info(row_layout, pkt_off)?;
        if width % 8 != 0 || within_bits % 8 != 0 {
            return Err(format!(
                "Rows8 scalar factor at pkt_off={pkt_off} is not byte-aligned (width={width}, within={within_bits})"
            ));
        }
        let (s_base, s_off) = span_fn(rp_idx)?;
        let width_b = (width / 8) as u32;
        let rec = (within_bits / width) as u32;
        let in_rec_b = ((within_bits % width) / 8) as u32;
        let base_off = (prefix_bits as u32) + rec * 8 * width_b + in_rec_b;
        let row_off = b.add_u32(
            b.add_u32(s_off, b.const_u32(base_off)),
            b.mul_u32(r_in_tile, b.const_u32(width_b)),
        );
        Ok((s_base, row_off))
    };

    match layout {
        ScaleLayout::SuperF16SignedI8 { d_offset, .. } => {
            let (d_base, d_off) = scalar_addr(b, d_offset, &mut span_addr_for_plane)?;
            let d = b.cvt_f16_to_f32(b.ld_global_u16(d_base, d_off));
            Ok(Some((d, None)))
        }
        ScaleLayout::HierarchicalPacked {
            scale_factor_offset,
            bias_factor_offset,
            factor_is_f32,
            factor_exponent,
            subtract_bias,
            ..
        } => {
            let (sf_base, sf_off) = scalar_addr(b, scale_factor_offset, &mut span_addr_for_plane)?;
            let d = apply_pow2_f32(
                b,
                if factor_is_f32 {
                    b.ld_global_f32(sf_base, sf_off)
                } else {
                    b.cvt_f16_to_f32(b.ld_global_u16(sf_base, sf_off))
                },
                i32::from(factor_exponent),
            );
            let signed_dmin = match bias_factor_offset {
                Some(bo) => {
                    let (bf_base, bf_off) = scalar_addr(b, bo, &mut span_addr_for_plane)?;
                    let dmin = apply_pow2_f32(
                        b,
                        if factor_is_f32 {
                            b.ld_global_f32(bf_base, bf_off)
                        } else {
                            b.cvt_f16_to_f32(b.ld_global_u16(bf_base, bf_off))
                        },
                        i32::from(factor_exponent),
                    );
                    Some(if subtract_bias {
                        b.mul_f32(dmin, b.const_f32(-1.0))
                    } else {
                        dmin
                    })
                }
                None => None,
            };
            Ok(Some((d, signed_dmin)))
        }
        _ => Ok(None),
    }
}

/// How `decode_rows8_scale_and_bias` handles super-block `(d, signed_dmin)` factors.
#[derive(Clone, Copy)]
pub(super) enum Rows8SuperFactors<B: SimtBuilder> {
    /// Load `d` / `dmin` inside this sub-block call.
    Load,
    /// Multiply sub-block coefficients by preloaded `(d, signed_dmin)` here.
    Apply(B::F32, Option<B::F32>),
    /// Caller hoisted `(d, signed_dmin)` outside the sub-block loop; return raw
    /// sub-block coefficients `(sc_f, mn_f)` without multiplying by `d`/`dmin`.
    Deferred,
}

/// Exact `Layout::Rows8` scale and bias decoder honoring `PackedRowLayout::record_bit`
/// 8-row record interleaving across every `ScaleLayout` variant.
pub(super) fn decode_rows8_scale_and_bias<B: SimtBuilder, F>(
    b: &B,
    row_layout: &PackedRowLayout,
    layout: ScaleLayout,
    r_in_tile: B::U32,
    sub: B::U32,
    super_factors: Rows8SuperFactors<B>,
    mut span_addr_for_plane: F,
) -> Result<(B::F32, Option<B::F32>), String>
where
    F: FnMut(usize) -> Result<(B::U64, B::U32), String>,
{
    let scalar_addr = |b: &B,
                       pkt_off: u16,
                       span_fn: &mut F|
     -> Result<(B::U64, B::U32), String> {
        let (rp_idx, prefix_bits, within_bits, width) = rows8_group_member_info(row_layout, pkt_off)?;
        if width % 8 != 0 || within_bits % 8 != 0 {
            return Err(format!(
                "Rows8 scalar factor at pkt_off={pkt_off} is not byte-aligned (width={width}, within={within_bits})"
            ));
        }
        let (s_base, s_off) = span_fn(rp_idx)?;
        let width_b = (width / 8) as u32;
        let rec = (within_bits / width) as u32;
        let in_rec_b = ((within_bits % width) / 8) as u32;
        // `prefix_bits` bits per row * 8 rows == `prefix_bits` bytes in the 8-row span.
        let base_off = (prefix_bits as u32) + rec * 8 * width_b + in_rec_b;
        let row_off = b.add_u32(
            b.add_u32(s_off, b.const_u32(base_off)),
            b.mul_u32(r_in_tile, b.const_u32(width_b)),
        );
        Ok((s_base, row_off))
    };

    let sub_addr = |b: &B,
                    pkt_off: u16,
                    span_fn: &mut F|
     -> Result<(B::U64, B::U32), String> {
        let (rp_idx, prefix_bits, within_bits, width) = rows8_group_member_info(row_layout, pkt_off)?;
        if width % 8 != 0 || within_bits != 0 {
            return Err(format!(
                "Rows8 sub-block scale at pkt_off={pkt_off} is not byte-aligned (width={width}, within={within_bits})"
            ));
        }
        let (s_base, s_off) = span_fn(rp_idx)?;
        let width_b = (width / 8) as u32;
        let slot = b.add_u32(b.shl_u32(sub, b.const_u32(3)), r_in_tile);
        let off = b.add_u32(
            b.add_u32(s_off, b.const_u32(prefix_bits as u32)),
            b.mul_u32(slot, b.const_u32(width_b)),
        );
        Ok((s_base, off))
    };

    match layout {
        ScaleLayout::DirectF16 {
            scale_offset,
            bias_offset,
        } => {
            let (s_base, s_off) = sub_addr(b, scale_offset, &mut span_addr_for_plane)?;
            let scale = b.cvt_f16_to_f32(b.ld_global_u16(s_base, s_off));
            let bias = match bias_offset {
                Some(bf) => {
                    let (b_base, b_off) = sub_addr(b, bf.offset, &mut span_addr_for_plane)?;
                    let m = b.cvt_f16_to_f32(b.ld_global_u16(b_base, b_off));
                    Some(match bf.sign {
                        seismic_operand::BiasSign::Add => m,
                        seismic_operand::BiasSign::Sub => b.mul_f32(m, b.const_f32(-1.0)),
                    })
                }
                None => None,
            };
            Ok((scale, bias))
        }
        ScaleLayout::DirectBf16 {
            scale_offset,
            bias_offset,
        } => {
            let (s_base, s_off) = sub_addr(b, scale_offset, &mut span_addr_for_plane)?;
            let scale = b.cvt_bf16_to_f32(b.ld_global_u16(s_base, s_off));
            let bias = match bias_offset {
                Some(bf) => {
                    let (b_base, b_off) = sub_addr(b, bf.offset, &mut span_addr_for_plane)?;
                    let m = b.cvt_bf16_to_f32(b.ld_global_u16(b_base, b_off));
                    Some(match bf.sign {
                        seismic_operand::BiasSign::Add => m,
                        seismic_operand::BiasSign::Sub => b.mul_f32(m, b.const_f32(-1.0)),
                    })
                }
                None => None,
            };
            Ok((scale, bias))
        }
        ScaleLayout::DirectF32 {
            scale_offset,
            bias_offset,
        } => {
            let (s_base, s_off) = sub_addr(b, scale_offset, &mut span_addr_for_plane)?;
            let scale = b.ld_global_f32(s_base, s_off);
            let bias = match bias_offset {
                Some(bf) => {
                    let (b_base, b_off) = sub_addr(b, bf.offset, &mut span_addr_for_plane)?;
                    let m = b.ld_global_f32(b_base, b_off);
                    Some(match bf.sign {
                        seismic_operand::BiasSign::Add => m,
                        seismic_operand::BiasSign::Sub => b.mul_f32(m, b.const_f32(-1.0)),
                    })
                }
                None => None,
            };
            Ok((scale, bias))
        }
        ScaleLayout::DirectUe4m3 { offset } => {
            let (s_base, s_off) = sub_addr(b, offset, &mut span_addr_for_plane)?;
            let raw = b.ld_global_u8(s_base, s_off);
            Ok((decode_ue4m3_to_f32(b, raw), None))
        }
        ScaleLayout::DirectE8m0 { offset } => {
            let (s_base, s_off) = sub_addr(b, offset, &mut span_addr_for_plane)?;
            let raw = b.ld_global_u8(s_base, s_off);
            Ok((decode_e8m0_to_f32_exact(b, raw), None))
        }
        ScaleLayout::SuperF16SignedI8 {
            d_offset,
            scales_offset,
        } => {
            let (sc_base, sc_off) = sub_addr(b, scales_offset, &mut span_addr_for_plane)?;
            let sc_raw = b.ld_global_u8(sc_base, sc_off);
            let sc_f = decode_signed_i8_to_f32(b, sc_raw);
            let scale = match super_factors {
                Rows8SuperFactors::Deferred => sc_f,
                Rows8SuperFactors::Apply(d, _) => b.mul_f32(d, sc_f),
                Rows8SuperFactors::Load => {
                    let (d_base, d_off) = scalar_addr(b, d_offset, &mut span_addr_for_plane)?;
                    let d = b.cvt_f16_to_f32(b.ld_global_u16(d_base, d_off));
                    b.mul_f32(d, sc_f)
                }
            };
            Ok((scale, None))
        }
        ScaleLayout::HierarchicalPacked {
            scale_factor_offset,
            bias_factor_offset,
            factor_is_f32,
            factor_exponent,
            coeff_offset,
            coeff_bits,
            coeff_fields: _,
            coeff_semantics,
            subtract_bias,
            signed_bias_exponent,
        } => {
            let d_opt = match super_factors {
                Rows8SuperFactors::Deferred => None,
                Rows8SuperFactors::Apply(d, _) => Some(d),
                Rows8SuperFactors::Load => {
                    let (sf_base, sf_off) =
                        scalar_addr(b, scale_factor_offset, &mut span_addr_for_plane)?;
                    let d = apply_pow2_f32(
                        b,
                        if factor_is_f32 {
                            b.ld_global_f32(sf_base, sf_off)
                        } else {
                            b.cvt_f16_to_f32(b.ld_global_u16(sf_base, sf_off))
                        },
                        i32::from(factor_exponent),
                    );
                    Some(d)
                }
            };
            let (rp_c, prefix_c_bits, _within_c, width_c) =
                rows8_group_member_info(row_layout, coeff_offset)?;
            let (c_base, c_off) = span_addr_for_plane(rp_c)?;
            let slot = b.add_u32(b.shl_u32(sub, b.const_u32(3)), r_in_tile);
            // Byte-aligned 8-bit single-field coefficient (e.g. Q6_K signed i8 sub-scales):
            // compute `byte_off` directly without a `(* 8) >> 3` round-trip so `LaneAffine`
            // preserves `HalfLinear8 { stride: 1 }` and emits 1 contiguous vector load instead
            // of 2 scalar-gathered byte loads.
            let (sc_raw, mn_raw_opt, rec_bit_off_opt) = if bias_factor_offset.is_none()
                && width_c == 8
                && coeff_bits == 8
            {
                let byte_off = b.add_u32(
                    b.add_u32(c_off, b.const_u32(prefix_c_bits as u32)),
                    slot,
                );
                (b.ld_global_u8(c_base, byte_off), None, None)
            } else {
                let rec_bit_off = b.add_u32(
                    b.const_u32((prefix_c_bits * 8) as u32),
                    b.mul_u32(slot, b.const_u32(width_c as u32)),
                );
                // When both `sc` and `mn` fit inside a single 2-byte window
                // (`width_c % 4 == 0` => `bit_shift` is 0 or 4, and `4 + 2 * coeff_bits <= 16`,
                // covering Q4_K 6+6=12 bits and Q2_K 4+4=8 bits), read the 2 bytes ONCE!
                let combined_pair_u16 = bias_factor_offset.is_some()
                    && width_c % 4 == 0
                    && u32::from(coeff_bits) * 2 <= 12;
                if combined_pair_u16 {
                    let byte_off = b.add_u32(c_off, b.shr_u32(rec_bit_off, b.const_u32(3)));
                    let bit_shift = b.and_u32(rec_bit_off, b.const_u32(7));
                    let raw16 = b.ld_global_u16_zext(c_base, byte_off);
                    let shifted = b.shr_u32(raw16, bit_shift);
                    let mask = (1u32 << u32::from(coeff_bits)) - 1;
                    let mask_u = b.const_u32(mask);
                    let sc = b.and_u32(shifted, mask_u);
                    let mn =
                        b.and_u32(b.shr_u32(shifted, b.const_u32(u32::from(coeff_bits))), mask_u);
                    (sc, Some(mn), Some(rec_bit_off))
                } else {
                    let sc = extract_rows8_bits_runtime(b, c_base, c_off, rec_bit_off, coeff_bits)?;
                    (sc, None, Some(rec_bit_off))
                }
            };
            let sc_f = decode_coeff_f32(b, coeff_semantics, sc_raw);
            let scale = match d_opt {
                Some(d) => b.mul_f32(d, sc_f),
                None => sc_f,
            };
            let bias = if let Some(be) = signed_bias_exponent {
                let sc_code = decode_coeff_i32(b, coeff_semantics, sc_raw);
                let factor = d_opt.unwrap_or_else(|| b.const_f32(1.0));
                // Note: `d_opt` already has `2^factor_exponent` applied when loaded/applied.
                let (signed_bias, _) = decode_signed_local_bias(
                    b,
                    factor,
                    sc_code,
                    sc_f,
                    sc_raw,
                    coeff_semantics,
                    0,
                    be,
                );
                Some(signed_bias)
            } else {
                match bias_factor_offset {
                    Some(bo) => {
                        let mn_raw = match mn_raw_opt {
                            Some(v) => v,
                            None => {
                                let rec_bit_off = rec_bit_off_opt
                                    .expect("rec_bit_off always computed when bias_factor_offset is Some");
                                let mn_bit_off =
                                    b.add_u32(rec_bit_off, b.const_u32(u32::from(coeff_bits)));
                                extract_rows8_bits_runtime(b, c_base, c_off, mn_bit_off, coeff_bits)?
                            }
                        };
                        let mn_f = decode_coeff_f32(b, coeff_semantics, mn_raw);
                        match super_factors {
                            Rows8SuperFactors::Deferred => Some(mn_f),
                            Rows8SuperFactors::Apply(_, Some(signed_dmin)) => {
                                Some(b.mul_f32(signed_dmin, mn_f))
                            }
                            Rows8SuperFactors::Load | Rows8SuperFactors::Apply(_, None) => {
                                let (bf_base, bf_off) =
                                    scalar_addr(b, bo, &mut span_addr_for_plane)?;
                                let dmin = apply_pow2_f32(
                                    b,
                                    if factor_is_f32 {
                                        b.ld_global_f32(bf_base, bf_off)
                                    } else {
                                        b.cvt_f16_to_f32(b.ld_global_u16(bf_base, bf_off))
                                    },
                                    i32::from(factor_exponent),
                                );
                                let val = b.mul_f32(dmin, mn_f);
                                Some(if subtract_bias {
                                    b.mul_f32(val, b.const_f32(-1.0))
                                } else {
                                    val
                                })
                            }
                        }
                    }
                    None => None,
                }
            };
            Ok((scale, bias))
        }
        other => Err(format!(
            "unsupported ScaleLayout {other:?} in Layout::Rows8 contraction"
        )),
    }
}

/// SWAR-decode 4 elements from a single `SplitHalves` 32-bit word (`lo_raw`, 1 element per byte
/// at constant shift `lo_bit_shift`), optionally combining a high-bits word (`hi_raw`).
#[allow(clippy::too_many_arguments)]
pub(super) fn decode_4_split_halves_word<B: SimtBuilder>(
    b: &B,
    lo_raw: B::U32,
    lo_bit_shift: Option<B::U32>,
    lo_bits: u8,
    hi_word: Option<(B::U32, B::U32, u8)>,
    semantics: CodeSemantics,
) -> Result<[B::F32; 4], String> {
    let lo_w = u32::from(lo_bits);
    let lo_mask = if lo_w == 8 { 0xFFu32 } else { (1u32 << lo_w) - 1 };
    let lw = match lo_bit_shift {
        Some(s) => b.shr_u32(lo_raw, s),
        None => lo_raw,
    };
    let shifts = [0u32, 8, 16, 24];
    let mut out = [b.const_f32(0.0); 4];
    if let Some((hw_raw, hi_bit_shift, hi_bits)) = hi_word {
        let hi_w = u32::from(hi_bits);
        let hi_mask = b.const_u32((1u32 << hi_w) - 1);
        let lo_mask_u = b.const_u32(lo_mask);
        let lo_w_u = b.const_u32(lo_w);
        let total_mask = (1u32 << (lo_w + hi_w)) - 1;
        let hw = b.shr_u32(hw_raw, hi_bit_shift);
        for (i, &sh) in shifts.iter().enumerate() {
            let l_lane = if sh == 0 { lw } else { b.shr_u32(lw, b.const_u32(sh)) };
            let h_lane = if sh == 0 { hw } else { b.shr_u32(hw, b.const_u32(sh)) };
            let combined = b.or_u32(
                b.and_u32(l_lane, lo_mask_u),
                b.shl_u32(b.and_u32(h_lane, hi_mask), lo_w_u),
            );
            out[i] = decode_swar_code_f32(b, semantics, combined, total_mask, false)?;
        }
    } else {
        for (i, &sh) in shifts.iter().enumerate() {
            let lane = if sh == 0 { lw } else { b.shr_u32(lw, b.const_u32(sh)) };
            out[i] = decode_swar_code_f32(b, semantics, lane, lo_mask, false)?;
        }
    }
    Ok(out)
}

/// General, metadata-driven quantized contraction lowering driven solely by
/// [`OperandFormat`], [`BlockPlaneLayout`], and [`PackedRowLayout`] (zero
/// format-name hardcoding).
///
/// Supports:
/// - Both split-plane resident `PackedRows` layouts (`@mma16`, `@rows16`,
///   `@rows32`, `@rows8`) and contiguous packet/block layouts (`External` / `Packed`).
/// - Every `ScaleLayout` (`DirectF16`, `DirectBf16`, `DirectF32`, `DirectE8m0`,
///   `DirectUe4m3`, `SuperF16*`, `HierarchicalPacked`) and `CodeSemantics`.
#[cfg(test)]
pub(super) fn load_quantized_elem_f32<B: SimtBuilder>(
    b: &B,
    tensor: TensorId,
    indices: &[PureExpr],
    format: &OperandFormat,
    env: &LowerEnv<'_, B>,
) -> Result<B::F32, String> {
    match load_quantized_elem(b, tensor, indices, format, DType::F32, None, env)? {
        TypedVal::F32(v) => Ok(v),
        other => Err(format!(
            "load_quantized_elem_f32 expected F32, got {other:?}"
        )),
    }
}

/// Metadata-driven quantized element / component load via [`BoundPhysicalView`]
/// supporting decoded floating-point (`F32`/`F16`/`BF16`) elements and all
/// registry [`QuantizedComponent`] reads across `PackedRows`, `External`, and
/// `Packed` representations.
pub(super) fn load_quantized_elem<B: SimtBuilder>(
    b: &B,
    tensor: TensorId,
    indices: &[PureExpr],
    format: &OperandFormat,
    dtype: DType,
    component: Option<QuantizedComponent>,
    env: &LowerEnv<'_, B>,
) -> Result<TypedVal<B>, String> {
    if let Some(role) = component {
        let info = representation_info(format.repr());
        let recipe = decode_recipe(format.repr(), info.decoded).ok_or_else(|| {
            format!(
                "quantized component {role:?} load from {tensor:?} ('{}') has no decode recipe",
                format.name()
            )
        })?;
        let target = recipe.component(role).ok_or_else(|| {
            format!(
                "format '{}' does not support QuantizedComponent::{role:?}",
                format.name()
            )
        })?;
        if let DecodeComponent::Constant(scalar) = target {
            return match (scalar, dtype) {
                (ReferenceScalar::I32(v), DType::I32) => Ok(TypedVal::I32(b.const_u32(v as u32))),
                (ReferenceScalar::I32(v), DType::U32) => Ok(TypedVal::U32(b.const_u32(v as u32))),
                (ReferenceScalar::F32(bits), DType::F32) => {
                    Ok(TypedVal::F32(b.const_f32(f32::from_bits(bits))))
                }
                (ReferenceScalar::F32(bits), DType::F16) => Ok(TypedVal::F16(
                    b.cvt_f32_to_f16(b.const_f32(f32::from_bits(bits))),
                )),
                (ReferenceScalar::F32(bits), DType::BF16) => Ok(TypedVal::BF16(
                    b.cvt_f32_to_bf16(b.const_f32(f32::from_bits(bits))),
                )),
                _ => Err(format!(
                    "constant QuantizedComponent::{role:?} ({scalar:?}) incompatible with target dtype {dtype:?}"
                )),
            };
        }
    }

    let need_code = matches!(
        component,
        None | Some(QuantizedComponent::Code | QuantizedComponent::CodeValue)
    );
    let need_scale = match component {
        None => !matches!(dtype, DType::I32 | DType::U32),
        Some(
            QuantizedComponent::Scale
            | QuantizedComponent::Bias
            | QuantizedComponent::ScaleFactor
            | QuantizedComponent::BiasFactor
            | QuantizedComponent::ScaleCode
            | QuantizedComponent::BiasCode,
        ) => true,
        Some(_) => false,
    };

    if !matches!(
        dtype,
        DType::I32 | DType::U32 | DType::F32 | DType::F16 | DType::BF16
    ) {
        return Err(format!(
            "quantized Stmt::Load from {tensor:?} ('{}') into unsupported dtype {dtype:?}",
            format.name()
        ));
    }
    if indices.is_empty() {
        return Err(format!(
            "quantized Stmt::Load from {tensor:?} ('{}') has empty index list",
            format.name()
        ));
    }
    let planes = format.planes().ok_or_else(|| {
        format!(
            "quantized Stmt::Load from {tensor:?} ('{}') requires BlockPlaneLayout",
            format.name()
        )
    })?;

    let elems_per_block = format.elems_per_block();
    let group_elems = u32::from(planes.group_elems);
    if !elems_per_block.is_power_of_two()
        || !group_elems.is_power_of_two()
        || group_elems == 0
        || elems_per_block < group_elems
    {
        return Err(format!(
            "format '{}' has unsupported block/group geometry ({elems_per_block}/{group_elems})",
            format.name()
        ));
    }
    let num_sub = elems_per_block / group_elems;
    let elems_shift = elems_per_block.trailing_zeros();
    let group_shift = group_elems.trailing_zeros();

    let last_axis = indices.len() - 1;
    let col_idx = eval_pure_expr_u32(b, &indices[last_axis], env)?;
    let (base, batch_val, row_val, n_val64, k_val64, view) =
        resolve_quantized_tensor_base(b, tensor, &indices[..last_axis], last_axis, format, env)?;

    let zero_u = b.const_u32(0);
    let blk = b.shr_u32(col_idx, b.const_u32(elems_shift));
    let sub = if num_sub == 1 {
        zero_u
    } else {
        b.and_u32(
            b.shr_u32(col_idx, b.const_u32(group_shift)),
            b.const_u32(num_sub - 1),
        )
    };
    let elem_in_blk = b.and_u32(col_idx, b.const_u32(elems_per_block - 1));

    let batch_expr = if batch_val.is_const_zero() {
        AddrExpr64::Const(0)
    } else {
        AddrExpr64::param(AddrParam::Batch)
    };
    let addr_env = SimtAddrEnv::new()
        .with_k(k_val64)
        .with_n(n_val64)
        .with_batch(batch_val)
        .with_row(row_val)
        .with_k_group(SimtVal64::U32(blk))
        .with_col_k(SimtVal64::U32(col_idx));

    let (scale_parts, raw_code) = match format.kind() {
        RepresentationKind::PackedRows(row_layout) => {
            if let Some(grid_blk) = PackedRowsGridBlock::new(
                b,
                format,
                row_layout,
                &view,
                base,
                batch_expr.clone(),
                batch_val,
                k_val64,
                n_val64,
                row_val,
                blk,
            )? {
                let scale_parts = if !need_scale {
                    None
                } else {
                    Some(grid_blk.decode_scale_parts(b, planes, sub)?)
                };
                let raw_code = if !need_code {
                    None
                } else {
                    let entry_in_pkt = b.shr_u32(elem_in_blk, b.const_u32(3));
                    let lane = b.and_u32(elem_in_blk, b.const_u32(7));
                    let raw_entry = grid_blk.load_entry(b, entry_in_pkt)?;
                    Some(grid_blk.decode_lane_i32(b, raw_entry, lane)?)
                };
                (scale_parts, raw_code)
            } else {
                let plane_scale_addr = |pkt_off: u16| -> Result<(B::U64, B::U32), String> {
                    let (rp_idx, in_share) =
                        resolve_packed_rows_packet_offset(row_layout, pkt_off)?;
                    let addr = view.resolve_tile_and_lane(
                        batch_expr.clone(),
                        AddrExpr64::param(AddrParam::Row),
                        AddrExpr64::param(AddrParam::KGroup),
                        rp_idx,
                    )?;
                    let off_expr = addr
                        .byte_offset
                        .add(AddrExpr64::Const(u64::from(in_share)))
                        .simplify();
                    let off64 = eval_addr_expr64(b, &off_expr, &addr_env)?;
                    Ok(rebase_global_u64(b, base, off64))
                };
                let scale_parts = if !need_scale {
                    None
                } else {
                    Some(decode_scale_parts(
                        b,
                        planes.scale_layout,
                        sub,
                        plane_scale_addr,
                    )?)
                };
                let raw_code = if !need_code {
                    None
                } else {
                    let mut acc: Option<B::U32> = None;
                    for (cp_idx, p) in row_layout.planes.iter().enumerate() {
                        if let RowPlaneContent::Codes { shift, bits } = p.content {
                            let (addr, bit_shift_expr) = view.resolve_code_element(
                                batch_expr.clone(),
                                AddrExpr64::param(AddrParam::Row),
                                AddrExpr64::param(AddrParam::ColK),
                                cp_idx,
                            )?;
                            let off64 = eval_addr_expr64(b, &addr.byte_offset, &addr_env)?;
                            let bit_shift =
                                eval_addr_expr64(b, &bit_shift_expr, &addr_env)?.low_u32(b);
                            let (c_base, c_off) = rebase_global_u64(b, base, off64);
                            let byte = b.ld_global_u8(c_base, c_off);
                            let mask = if bits == 8 { 0xFFu32 } else { (1u32 << bits) - 1 };
                            let piece = b.and_u32(b.shr_u32(byte, bit_shift), b.const_u32(mask));
                            let shifted = if shift == 0 {
                                piece
                            } else {
                                b.shl_u32(piece, b.const_u32(shift))
                            };
                            acc = Some(match acc {
                                None => shifted,
                                Some(prev) => b.or_u32(prev, shifted),
                            });
                        }
                    }
                    Some(acc.ok_or_else(|| {
                        format!(
                            "PackedRows format '{}' has no Codes row planes",
                            format.name()
                        )
                    })?)
                };
                (scale_parts, raw_code)
            }
        }
        RepresentationKind::External(_) | RepresentationKind::Packed(_) => {
            let blk_addr = view.resolve_tile_and_lane(
                batch_expr,
                AddrExpr64::param(AddrParam::Row),
                AddrExpr64::param(AddrParam::KGroup),
                0,
            )?;
            let blk_off64 = eval_addr_expr64(b, &blk_addr.byte_offset, &addr_env)?;
            let blk_base = b.add_base_u64(base, blk_off64.into_u64(b));

            let scale_parts = if !need_scale {
                None
            } else {
                Some(decode_scale_parts(b, planes.scale_layout, sub, |pkt_off| {
                    Ok((blk_base, b.const_u32(u32::from(pkt_off))))
                })?)
            };

            let raw_code = if !need_code {
                None
            } else if matches!(planes.code_semantics, CodeSemantics::Grid { .. }) {
                let RepresentationKind::Packed(pkt) = format.kind() else {
                    return Err(format!(
                        "External Grid format '{}' requires recipe-based decode (not raw block plane extraction)",
                        format.name()
                    ));
                };
                let code_plane = pkt.planes.first().ok_or_else(|| {
                    format!("Grid format '{}' has no code plane", format.name())
                })?;
                let seismic_lang::registry::PlaneEncoding::Grid(grid) = code_plane.encoding else {
                    return Err(format!(
                        "Grid format '{}' plane 0 is not PlaneEncoding::Grid",
                        format.name()
                    ));
                };
                let entry_in_pkt = b.shr_u32(elem_in_blk, b.const_u32(3));
                let lane = b.and_u32(elem_in_blk, b.const_u32(7));
                let entry_bits = code_plane.entry_bits;
                let bit_pos = b.mul_u32(entry_in_pkt, b.const_u32(entry_bits));
                let byte_off = b.add_u32(
                    b.const_u32(code_plane.offset),
                    b.shr_u32(bit_pos, b.const_u32(3)),
                );
                let bit_shift = b.and_u32(bit_pos, b.const_u32(7));
                let bytes_needed = if entry_bits % 8 == 0 {
                    entry_bits / 8
                } else {
                    (entry_bits + 7) / 8 + 1
                };
                let mut raw_word = b.ld_global_u8(blk_base, byte_off);
                for bi in 1..bytes_needed.min(4) {
                    let byte = b.ld_global_u8(blk_base, b.add_u32(byte_off, b.const_u32(bi)));
                    raw_word = b.or_u32(raw_word, b.shl_u32(byte, b.const_u32(bi * 8)));
                }
                let shifted = if entry_bits % 8 == 0 {
                    raw_word
                } else {
                    b.shr_u32(raw_word, bit_shift)
                };
                let raw_entry = if entry_bits >= 32 {
                    shifted
                } else {
                    b.and_u32(shifted, b.const_u32((1u32 << entry_bits) - 1))
                };
                Some(decode_grid_entry_lane_i32(b, grid, raw_entry, lane)?)
            } else {
                let low_plane_off = b.const_u32(u32::from(planes.low_bits_offset));
                let lo = extract_block_plane_bits(
                    b,
                    blk_base,
                    low_plane_off,
                    planes.low_bits_width,
                    planes.nibble_order,
                    elem_in_blk,
                )?;
                let combined =
                    if let Some(ho) = planes.high_bits_offset.filter(|_| planes.high_bits_width > 0)
                    {
                        let high_plane_off = b.const_u32(u32::from(ho));
                        let hi = extract_block_plane_bits(
                            b,
                            blk_base,
                            high_plane_off,
                            planes.high_bits_width,
                            planes.high_bits_order,
                            elem_in_blk,
                        )?;
                        b.or_u32(
                            lo,
                            b.shl_u32(hi, b.const_u32(u32::from(planes.low_bits_width))),
                        )
                    } else {
                        lo
                    };
                Some(combined)
            };
            (scale_parts, raw_code)
        }
        RepresentationKind::Dense(dt) => {
            return Err(format!(
                "load_quantized_elem called on dense format '{}' ({dt:?})",
                format.name()
            ));
        }
    };

    let finish_f32 = |val: B::F32| -> Result<TypedVal<B>, String> {
        match dtype {
            DType::F32 => Ok(TypedVal::F32(val)),
            DType::F16 => Ok(TypedVal::F16(b.cvt_f32_to_f16(val))),
            DType::BF16 => Ok(TypedVal::BF16(b.cvt_f32_to_bf16(val))),
            other => Err(format!(
                "quantized float load into unsupported dtype {other:?}"
            )),
        }
    };
    let finish_i32 = |val: B::U32| -> Result<TypedVal<B>, String> {
        match dtype {
            DType::I32 => Ok(TypedVal::I32(val)),
            DType::U32 => Ok(TypedVal::U32(val)),
            other => Err(format!(
                "quantized integer component load into unsupported dtype {other:?}"
            )),
        }
    };

    match component {
        Some(QuantizedComponent::Code) => {
            let raw = raw_code.expect("raw_code loaded for QuantizedComponent::Code");
            let code = match planes.code_semantics {
                CodeSemantics::Grid { .. } => raw,
                other => decode_code_i32(b, other, raw)?,
            };
            finish_i32(code)
        }
        Some(QuantizedComponent::CodeValue) => {
            let raw = raw_code.expect("raw_code loaded for QuantizedComponent::CodeValue");
            let q = match planes.code_semantics {
                CodeSemantics::Grid { .. } => small_signed_i32_to_f32(b, raw),
                other => decode_code_f32(b, other, raw)?,
            };
            finish_f32(q)
        }
        Some(QuantizedComponent::Scale) => {
            let parts = scale_parts.expect("scale_parts loaded for QuantizedComponent::Scale");
            finish_f32(parts.scale)
        }
        Some(QuantizedComponent::Bias) => {
            let parts = scale_parts.expect("scale_parts loaded for QuantizedComponent::Bias");
            finish_f32(parts.bias.unwrap_or_else(|| b.const_f32(0.0)))
        }
        Some(QuantizedComponent::ScaleFactor) => {
            let parts = scale_parts.expect("scale_parts loaded for QuantizedComponent::ScaleFactor");
            finish_f32(parts.scale_factor)
        }
        Some(QuantizedComponent::BiasFactor) => {
            let parts = scale_parts.expect("scale_parts loaded for QuantizedComponent::BiasFactor");
            finish_f32(parts.bias_factor.unwrap_or_else(|| b.const_f32(0.0)))
        }
        Some(QuantizedComponent::ScaleCode) => {
            let parts = scale_parts.expect("scale_parts loaded for QuantizedComponent::ScaleCode");
            finish_i32(parts.scale_code.unwrap_or_else(|| b.const_u32(1)))
        }
        Some(QuantizedComponent::BiasCode) => {
            let parts = scale_parts.expect("scale_parts loaded for QuantizedComponent::BiasCode");
            finish_i32(
                parts
                    .bias_code
                    .unwrap_or_else(|| b.const_u32(u32::from(parts.bias.is_some()))),
            )
        }
        Some(
            QuantizedComponent::CodeMin
            | QuantizedComponent::CodeMax
            | QuantizedComponent::GroupSize
            | QuantizedComponent::BiasPresent
            | QuantizedComponent::CoefficientCodeMax,
        ) => unreachable!("constant QuantizedComponent variants return early above"),
        None => match dtype {
            DType::I32 | DType::U32 => {
                let raw = raw_code.expect("raw_code loaded for integer quantized load");
                finish_i32(raw)
            }
            DType::F32 | DType::F16 | DType::BF16 => {
                let parts = scale_parts.expect("scale_parts decoded for floating-point load");
                let raw = raw_code.expect("raw_code loaded for floating-point load");
                let q = match planes.code_semantics {
                    CodeSemantics::Grid { .. } => small_signed_i32_to_f32(b, raw),
                    other => decode_code_f32(b, other, raw)?,
                };
                let val = match parts.bias {
                    Some(bias_f) => b.fma_f32(parts.scale, q, bias_f),
                    None => b.mul_f32(parts.scale, q),
                };
                finish_f32(val)
            }
            DType::Bool | DType::U64 => unreachable!("unsupported quantized decode dtype {dtype:?}"),
        },
    }
}

/// Quantize a single scaled `F32` value (in `[-6.0, +6.0]`) to a 4-bit E2M1 nibble
/// (`bit 3 = sign`, `bits 2..0 = magnitude code 0..7` representing
/// `0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0`) using canonical E2M1 round-to-nearest-even
/// midpoints `[0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]`.
pub fn quantize_f32_to_e2m1_nibble<B: SimtBuilder>(b: &B, scaled: B::F32) -> B::U32 {
    // Alternating Gt / Ge implements IEEE-754 round-to-nearest-even (RNE):
    // ties at 0.25 -> 0 (even), 0.75 -> 2 (even), 1.25 -> 2 (even),
    // 1.75 -> 4 (even), 2.5 -> 4 (even), 3.5 -> 6 (even), 5.0 -> 6 (even).
    const THRESHOLDS: [(f32, SimtCmp); 7] = [
        (0.25, SimtCmp::Gt),
        (0.75, SimtCmp::Ge),
        (1.25, SimtCmp::Gt),
        (1.75, SimtCmp::Ge),
        (2.50, SimtCmp::Gt),
        (3.50, SimtCmp::Ge),
        (5.00, SimtCmp::Gt),
    ];

    let bits = b.bitcast_f32_to_u32(scaled);
    let sign = b.shr_u32(b.and_u32(bits, b.const_u32(0x8000_0000)), b.const_u32(28));
    let abs_bits = b.and_u32(bits, b.const_u32(0x7FFF_FFFF));

    let zero_u = b.const_u32(0);
    let one_u = b.const_u32(1);
    let mut mag = zero_u;
    for &(mid, cmp) in &THRESHOLDS {
        let passed = b.cmp_u32(cmp, abs_bits, b.const_u32(mid.to_bits()));
        let inc = b.selp_u32(one_u, zero_u, passed);
        mag = b.add_u32(mag, inc);
    }
    b.or_u32(sign, mag)
}

/// Round a non-negative `F32` scale to the nearest representable finite UE4M3
/// code in `[0x00, 0x7e]` using IEEE-754 round-to-nearest-even (RNE) across both
/// subnormal (`0x00..=0x07`, spacing `2^-9`) and normal (`0x08..=0x7e`, `2^-6..=448.0`)
/// ranges.
pub fn round_f32_to_nearest_ue4m3<B: SimtBuilder>(b: &B, raw_scale: B::F32) -> B::U32 {
    let clamped = b.max_f32(b.const_f32(0.0), raw_scale);
    let bits = b.bitcast_f32_to_u32(clamped);

    let c1 = b.const_u32(1);
    let c3 = b.const_u32(3);
    let c7 = b.const_u32(7);
    let c20 = b.const_u32(20);
    let c23 = b.const_u32(23);
    let c120 = b.const_u32(120);
    let c0x7e = b.const_u32(0x7E);
    let half_ulp_m1 = b.const_u32(0x0007_FFFF);
    let min_normal_bits = b.const_u32(0x3C80_0000); // 2^-6 = 1/64 = 8/512
    let max_ue4m3_bits = b.const_u32(448.0f32.to_bits());

    // Subnormal path (`x < 2^-6`): shift into `[2^-6, 2^-5)` so all subnormals
    // share F32 exponent 121 and spacing `1/512` aligns with bit 20, then apply RNE.
    let sub_shifted = b.add_f32(clamped, b.const_f32(1.0 / 64.0));
    let sub_bits = b.bitcast_f32_to_u32(sub_shifted);
    let sub_lsb = b.and_u32(b.shr_u32(sub_bits, c20), c1);
    let sub_rounded = b.add_u32(sub_bits, b.add_u32(half_ulp_m1, sub_lsb));
    let sub_code = b.shr_u32(b.sub_u32(sub_rounded, min_normal_bits), c20);

    // Normal path (`2^-6 <= x < 448.0`): RNE into bit 20 (carries cleanly across mant -> exp).
    let norm_lsb = b.and_u32(b.shr_u32(bits, c20), c1);
    let norm_rounded = b.add_u32(bits, b.add_u32(half_ulp_m1, norm_lsb));
    let norm_exp = b.sub_u32(b.shr_u32(norm_rounded, c23), c120);
    let norm_mant = b.and_u32(b.shr_u32(norm_rounded, c20), c7);
    let norm_code = b.or_u32(b.shl_u32(norm_exp, c3), norm_mant);

    let is_sub = b.cmp_u32(SimtCmp::Lt, bits, min_normal_bits);
    let code = b.selp_u32(sub_code, norm_code, is_sub);

    // Clamp to finite UE4M3 ceiling `0x7e` (`448.0`, never `0x7f` NaN).
    let is_overflow = b.cmp_u32(SimtCmp::Ge, bits, max_ue4m3_bits);
    let clamped_hi = b.selp_u32(c0x7e, code, is_overflow);
    let gt_max = b.cmp_u32(SimtCmp::Gt, clamped_hi, c0x7e);
    b.selp_u32(c0x7e, clamped_hi, gt_max)
}

/// Compute the NVFP4 per-row power-of-two global scale `g` matching
/// `operand_rows.seismic:35-46` (`nvfp4_global(amax)`):
/// - `row_amax == 0.0` -> `g = 1.0`
/// - `row_amax` NaN or +Inf -> `NaN`
/// - Any positive finite `row_amax` (tiny `6 * 2^-12` through huge `5376.0+`) ->
///   least power of two `g = 2^k >= row_amax / 2688.0` within normal F32 binades,
///   so `row_amax / (6.0 * g)` sits in `(224.0, 448.0]` (full UE4M3 precision,
///   never saturating and never underflowing tiny rows to 0).
pub fn compute_nvfp4_row_global_scale<B: SimtBuilder>(b: &B, row_amax: B::F32) -> B::F32 {
    let bits = b.and_u32(b.bitcast_f32_to_u32(row_amax), b.const_u32(0x7FFF_FFFF));
    let zero_u = b.const_u32(0);
    let one_u = b.const_u32(1);
    let is_zero = b.cmp_u32(SimtCmp::Eq, bits, zero_u);
    let is_nonfinite = b.cmp_u32(SimtCmp::Ge, bits, b.const_u32(0x7F80_0000));
    // 2688.0f32 = 1.3125 * 2^11 = 0x4528_0000 (exp = 138 = 127 + 11, mant = 0x0028_0000).
    // For any positive normal F32 `amax = (1 + m/2^23) * 2^(e - 127)`:
    //   ceil_pow2(amax / 2688.0) = 2^(e - 138 + (m > 0x0028_0000 ? 1 : 0))
    //   -> biased F32 exponent = clamp(e - 11 + bump, 1, 254).
    let exp_raw = b.shr_u32(bits, b.const_u32(23));
    let mant = b.and_u32(bits, b.const_u32(0x007F_FFFF));
    let needs_bump = b.cmp_u32(SimtCmp::Gt, mant, b.const_u32(0x0028_0000));
    let bump = b.selp_u32(one_u, zero_u, needs_bump);
    let exp_plus_bump = b.add_u32(exp_raw, bump);
    let too_small = b.cmp_u32(SimtCmp::Le, exp_plus_bump, b.const_u32(11));
    let safe_exp = b.selp_u32(b.const_u32(12), exp_plus_bump, too_small);
    let g_exp_unclamped = b.sub_u32(safe_exp, b.const_u32(11));
    let too_large = b.cmp_u32(SimtCmp::Gt, g_exp_unclamped, b.const_u32(254));
    let g_exp = b.selp_u32(b.const_u32(254), g_exp_unclamped, too_large);
    let g_pow2 = b.bitcast_u32_to_f32(b.shl_u32(g_exp, b.const_u32(23)));
    let finite_g = b.selp_f32(b.const_f32(1.0), g_pow2, is_zero);
    let nan_f32 = b.bitcast_u32_to_f32(b.const_u32(0x7FC0_0000));
    b.selp_f32(nan_f32, finite_g, is_nonfinite)
}

/// Quantize 4 packed `F16x2` fragment words (`8` F16 values) into 1 fully packed
/// 32-bit E2M1 word (`8` distinct 4-bit nibbles across all 4 bytes:
/// `byte0 | (byte1 << 8) | (byte2 << 16) | (byte3 << 24)`) plus its nearest
/// representable UE4M3 scale byte in `[0x00, 0x7e]`, using per-row global scale
/// `row_global_scale` (`g >= 1.0`).
///
/// Rounds `group_absmax / (6.0 * g)` to the nearest representable UE4M3 scale
/// BEFORE dividing each element by `g * decode_ue4m3_to_f32(scale_ue4m3)`.
pub fn quantize_f16x8_to_e2m1_word_with_global_scale<B: SimtBuilder>(
    b: &B,
    f16x2_words: &[B::U32; 4],
    row_global_scale: B::F32,
) -> (B::U32, B::U32) {
    let c0x7fff_ffff = b.const_u32(0x7FFF_FFFF);
    let mask_lo16 = b.const_u32(0xFFFF);
    let hi16_mask = b.const_u32(0xFFFF_0000);
    let zero_u = b.const_u32(0);

    // 1. Unpack all 8 F16 values -> F32 and track local absmax over unsigned
    //    magnitude bits (`bits & 0x7FFF_FFFF`), then reduce across the paired lane
    //    (butterfly delta = 1) so all 16 elements of each NVFP4 group share one
    //    group-of-16 absmax (matching `operand_rows.seismic:31-46`, preserving NaN).
    let mut vals = Vec::with_capacity(8);
    let mut absmax_bits = zero_u;
    for &w in f16x2_words {
        let lo_h2 = b.bitcast_u32_to_f16x2(b.and_u32(w, mask_lo16));
        let hi_h2 = b.bitcast_u32_to_f16x2(b.and_u32(w, hi16_mask));
        let f_lo = b.f16x2_sum_to_f32(lo_h2);
        let f_hi = b.f16x2_sum_to_f32(hi_h2);
        let a_lo_bits = b.and_u32(b.bitcast_f32_to_u32(f_lo), c0x7fff_ffff);
        let a_hi_bits = b.and_u32(b.bitcast_f32_to_u32(f_hi), c0x7fff_ffff);
        absmax_bits = b.max_u32(absmax_bits, b.max_u32(a_lo_bits, a_hi_bits));
        vals.push(f_lo);
        vals.push(f_hi);
    }
    let peer_absmax_bits =
        b.bitcast_f32_to_u32(b.shfl_bfly_f32(b.bitcast_u32_to_f32(absmax_bits), 1));
    let group_absmax = b.bitcast_u32_to_f32(b.max_u32(absmax_bits, peer_absmax_bits));

    // 2. Round `group_absmax / (6.0 * g)` to nearest UE4M3 code in `[0x00, 0x7e]`.
    //    `row_global_scale` is an exact power of two `2^k` (exponent `e << 23`), so
    //    `inv_g = (254 - e) << 23` is exact to 0 ULPs across the full F32 dynamic range.
    //    Normalizing `v * inv_g` first keeps `rounded_scale` in `[2^-9, 448.0]`, so
    //    `rounded_scale * rounded_scale` never underflows even when `g = 2^-100`.
    let inv_g = b.bitcast_u32_to_f32(b.sub_u32(
        b.const_u32(0x7F00_0000),
        b.bitcast_f32_to_u32(row_global_scale),
    ));
    let raw_scale = b.mul_f32(b.mul_f32(group_absmax, inv_g), b.const_f32(1.0 / 6.0));
    let ue4m3_byte = round_f32_to_nearest_ue4m3(b, raw_scale);
    let rounded_scale = decode_ue4m3_to_f32(b, ue4m3_byte);
    let is_zero_scale = b.cmp_u32(SimtCmp::Eq, ue4m3_byte, zero_u);
    let safe_rounded = b.selp_f32(b.const_f32(1.0), rounded_scale, is_zero_scale);
    let inv_rounded_scale = b.selp_f32(
        b.const_f32(0.0),
        b.rsqrt_f32(b.mul_f32(safe_rounded, safe_rounded)),
        is_zero_scale,
    );

    // 3. Quantize all 8 F32 values by `(v * inv_g) * inv_rounded_scale` into 8 distinct
    //    4-bit E2M1 nibbles packed across all 4 bytes of the 32-bit E2M1 word.
    let mut e2m1_word = zero_u;
    for (i, &v) in vals.iter().enumerate() {
        let scaled = b.mul_f32(b.mul_f32(v, inv_g), inv_rounded_scale);
        let nibble = quantize_f32_to_e2m1_nibble(b, scaled);
        let shifted = if i == 0 {
            nibble
        } else {
            b.shl_u32(nibble, b.const_u32((i * 4) as u32))
        };
        e2m1_word = b.or_u32(e2m1_word, shifted);
    }

    (e2m1_word, ue4m3_byte)
}

/// Convenience wrapper for unit row-global scale (`g = 1.0`).
pub fn quantize_f16x8_to_e2m1_word_with_scale<B: SimtBuilder>(
    b: &B,
    f16x2_words: &[B::U32; 4],
) -> (B::U32, B::U32) {
    quantize_f16x8_to_e2m1_word_with_global_scale(b, f16x2_words, b.const_f32(1.0))
}

/// Quantize 4 groups of 4 packed `F16x2` fragment words (`32` F16 values per lane:
/// groups 0 & 2 from `row0 = lane >> 2` with `g_row0`, groups 1 & 3 from
/// `row1 = (lane >> 2) + 8` with `g_row1`) into 4 fully packed 8-nibble E2M1
/// `u32` words plus the Blackwell `scale_vec::4X` (`{0, 0}`) 4-byte packed UE4M3
/// block scale word (`t == 0` holds all 4 K-group scales of `row0`; `t == 1` holds
/// all 4 K-group scales of `row1`) for
/// `mma.sync.aligned.m16n8k64.kind::mxf4nvf4.block_scale.scale_vec::4X`.
pub(super) fn quantize_f16_frags_to_e2m1_with_global_scale<B: SimtBuilder>(
    b: &B,
    a_frag_groups: &[[B::U32; 4]; 4],
    g_row0: B::F32,
    g_row1: B::F32,
    lane_t: B::U32,
) -> ([B::U32; 4], B::U32) {
    let zero_u = b.const_u32(0);
    let mut e2m1_words = [zero_u; 4];
    let mut scale_bytes = [zero_u; 4];
    for (g, group) in a_frag_groups.iter().enumerate() {
        let row_g = if (g & 1) == 0 { g_row0 } else { g_row1 };
        let (word, scale_byte) = quantize_f16x8_to_e2m1_word_with_global_scale(b, group, row_g);
        e2m1_words[g] = word;
        scale_bytes[g] = scale_byte;
    }
    let shfl_u32_xor2 = |v: B::U32| -> B::U32 {
        b.bitcast_f32_to_u32(b.shfl_bfly_f32(b.bitcast_u32_to_f32(v), 2))
    };
    let sfa_row0 = b.or_u32(
        b.or_u32(
            scale_bytes[0],
            b.shl_u32(shfl_u32_xor2(scale_bytes[0]), b.const_u32(8)),
        ),
        b.or_u32(
            b.shl_u32(scale_bytes[2], b.const_u32(16)),
            b.shl_u32(shfl_u32_xor2(scale_bytes[2]), b.const_u32(24)),
        ),
    );
    let sfa_row1 = b.or_u32(
        b.or_u32(
            scale_bytes[1],
            b.shl_u32(shfl_u32_xor2(scale_bytes[1]), b.const_u32(8)),
        ),
        b.or_u32(
            b.shl_u32(scale_bytes[3], b.const_u32(16)),
            b.shl_u32(shfl_u32_xor2(scale_bytes[3]), b.const_u32(24)),
        ),
    );
    let is_t1 = b.cmp_u32(SimtCmp::Eq, lane_t, b.const_u32(1));
    let sfa = b.selp_u32(sfa_row1, sfa_row0, is_t1);
    (e2m1_words, sfa)
}

/// Pack the 4 low nibbles of a 32-bit word (`b0&0xf, b1&0xf, b2&0xf, b3&0xf`)
/// into the low 16 bits (`n0 | (n1<<4) | (n2<<8) | (n3<<12)`).
pub(super) fn pack_4_low_nibbles_u16<B: SimtBuilder>(b: &B, w: B::U32) -> B::U32 {
    let x = b.and_u32(w, b.const_u32(0x0F0F_0F0F));
    let y = b.and_u32(
        b.or_u32(x, b.shr_u32(x, b.const_u32(4))),
        b.const_u32(0x00FF_00FF),
    );
    b.and_u32(
        b.or_u32(y, b.shr_u32(y, b.const_u32(8))),
        b.const_u32(0x0000_FFFF),
    )
}

/// Load a pair of sequential 8-nibble E2M1 MMA fragment words (`k = 8*t..8*t+7`
/// and `k = 32+8*t..32+8*t+7`) for one row of a staged NVFP4 block in SMEM,
/// respecting `BlockPlaneLayout` (`low_bits_offset` and `SplitHalves` vs `Sequential`).
pub(super) fn load_nvfp4_row_pair_from_smem<B: SimtBuilder>(
    b: &B,
    row_smem: B::U32,
    code_offset: u32,
    split_halves_8: bool,
    lane_t: B::U32,
) -> [B::U32; 2] {
    if split_halves_8 {
        let half_sel = b.and_u32(lane_t, b.const_u32(1));
        let nibble_shift = b.shl_u32(half_sel, b.const_u32(2));
        let grp_pair = b.shr_u32(lane_t, b.const_u32(1));
        let grp0_off = b.add_u32(
            row_smem,
            b.add_u32(
                b.const_u32(code_offset),
                b.shl_u32(grp_pair, b.const_u32(3)),
            ),
        );
        let grp2_off = b.add_u32(grp0_off, b.const_u32(16));
        let load_half = |off: B::U32| -> B::U32 {
            let w_lo = b.shr_u32(b.ld_shared_u32(off), nibble_shift);
            let w_hi = b.shr_u32(b.ld_shared_u32(b.add_u32(off, b.const_u32(4))), nibble_shift);
            let lo16 = pack_4_low_nibbles_u16(b, w_lo);
            let hi16 = pack_4_low_nibbles_u16(b, w_hi);
            b.or_u32(lo16, b.shl_u32(hi16, b.const_u32(16)))
        };
        [load_half(grp0_off), load_half(grp2_off)]
    } else {
        let t4 = b.shl_u32(lane_t, b.const_u32(2));
        let off0 = b.add_u32(row_smem, b.add_u32(b.const_u32(code_offset), t4));
        let off1 = b.add_u32(off0, b.const_u32(16));
        [b.ld_shared_u32(off0), b.ld_shared_u32(off1)]
    }
}

/// Single-owner resolution of `(base_ptr, batch, row, N, K, BoundPhysicalView)` for
/// a quantized tensor indexed by `prefix_indices` (all axes before `last_axis`),
/// handling slab-backed tables, record-port tables, and contiguous buffers uniformly.
#[allow(clippy::type_complexity)]
fn resolve_quantized_tensor_base<B: SimtBuilder>(
    b: &B,
    tensor: TensorId,
    prefix_indices: &[PureExpr],
    last_axis: usize,
    format: &OperandFormat,
    env: &LowerEnv<'_, B>,
) -> Result<
    (
        B::U64,
        SimtVal64<B>,
        SimtVal64<B>,
        SimtVal64<B>,
        SimtVal64<B>,
        BoundPhysicalView,
    ),
    String,
> {
    let resolve_axis_extent = |axis: usize| -> Result<SimtVal64<B>, String> {
        if let Some(e) = env
            .ctx
            .abi.tensor_extents
            .get(&tensor)
            .and_then(|exts| exts.get(axis))
            .filter(|e| sym_expr_in_scope(e, env))
        {
            if let SymExpr::Const(v) = e {
                let u = u64::try_from(*v)
                    .map_err(|_| format!("negative extent {v} for {tensor:?} axis {axis}"))?;
                Ok(SimtVal64::Const(u))
            } else {
                Ok(SimtVal64::U32(eval_sym_expr_u32(b, e, env)?))
            }
        } else if let Some(&w) = env.ctx.abi.extent_params.get(&(tensor, axis)) {
            Ok(SimtVal64::U32(b.load_param_u32(w)))
        } else {
            Err(format!(
                "quantized Stmt::Load from {tensor:?} ('{}') missing extent for axis {axis}",
                format.name()
            ))
        }
    };

    // Flatten leading batch axes `start_axis..end_axis` in 64-bit, strictly keeping
    // the inner matrix row axis (`last_axis - 1`) separate so batched tiled formats
    // (e.g. `nvfp4g16@rows32 [B=2, N=1, K=32]`) advance by full per-matrix padded
    // footprint via `BoundPhysicalView` and never alias tile padding rows.
    let flatten_batch_axes = |start_axis: usize,
                              end_axis: usize,
                              init_batch: Option<SimtVal64<B>>|
     -> Result<SimtVal64<B>, String> {
        let mut acc = init_batch;
        for (offset, idx_expr) in prefix_indices[start_axis..end_axis].iter().enumerate() {
            let axis = start_axis + offset;
            let idx_val = SimtVal64::U32(eval_pure_expr_u32(b, idx_expr, env)?);
            acc = Some(match acc {
                None => idx_val,
                Some(prev) => {
                    let ext = resolve_axis_extent(axis)?;
                    let scaled = mul_simt64(b, prev, ext)?;
                    add_simt64(b, scaled, idx_val)?
                }
            });
        }
        Ok(acc.unwrap_or(SimtVal64::Const(0)))
    };

    let (base, batch_val, row_val, n_val64) = if last_axis == 0 {
        (
            env.buf_base(b, tensor)?,
            SimtVal64::Const(0),
            SimtVal64::Const(0),
            SimtVal64::Const(1),
        )
    } else if env.ctx.abi.slab_tensors.contains(&tensor) || env.ctx.abi.slab_rows_words.contains_key(&tensor)
    {
        let Some(&slab_rows_word) = env.ctx.abi.slab_rows_words.get(&tensor) else {
            return Err(format!(
                "slab-backed quantized tensor {tensor:?} missing slab_rows ABI word"
            ));
        };
        let table_base = env.buf_base(b, tensor)?;
        let outer0 = eval_pure_expr_u32(b, &prefix_indices[0], env)?;
        let slab_rows = b.load_param_u32(slab_rows_word);
        let slab_idx = b.div_u32(outer0, slab_rows);
        let local0 = b.sub_u32(outer0, b.mul_u32(slab_idx, slab_rows));
        let slab_base = load_table_entry_u64(b, table_base, slab_idx);
        if last_axis == 1 {
            (
                slab_base,
                SimtVal64::Const(0),
                SimtVal64::U32(local0),
                SimtVal64::U32(slab_rows),
            )
        } else {
            let row_axis = last_axis - 1;
            let batch_val = flatten_batch_axes(1, row_axis, Some(SimtVal64::U32(local0)))?;
            let row_val = SimtVal64::U32(eval_pure_expr_u32(b, &prefix_indices[row_axis], env)?);
            let n_val = resolve_axis_extent(row_axis)?;
            (slab_base, batch_val, row_val, n_val)
        }
    } else if env.ctx.abi.record_port_tensors.contains(&tensor) {
        let table_base = env.buf_base(b, tensor)?;
        let rec_idx = eval_pure_expr_u32(b, &prefix_indices[0], env)?;
        let rec_addr = load_table_entry_u64(b, table_base, rec_idx);
        b.mark_ptr_system_coherent(rec_addr);
        if last_axis == 1 {
            (
                rec_addr,
                SimtVal64::Const(0),
                SimtVal64::Const(0),
                SimtVal64::Const(1),
            )
        } else {
            let row_axis = last_axis - 1;
            let batch_val = flatten_batch_axes(1, row_axis, None)?;
            let row_val = SimtVal64::U32(eval_pure_expr_u32(b, &prefix_indices[row_axis], env)?);
            let n_val = resolve_axis_extent(row_axis)?;
            (rec_addr, batch_val, row_val, n_val)
        }
    } else {
        let base = env.buf_base(b, tensor)?;
        if last_axis == 1 {
            let row_val = SimtVal64::U32(eval_pure_expr_u32(b, &prefix_indices[0], env)?);
            let n_val = resolve_axis_extent(0)?;
            (base, SimtVal64::Const(0), row_val, n_val)
        } else {
            let row_axis = last_axis - 1;
            let batch_val = flatten_batch_axes(0, row_axis, None)?;
            let row_val = SimtVal64::U32(eval_pure_expr_u32(b, &prefix_indices[row_axis], env)?);
            let n_val = resolve_axis_extent(row_axis)?;
            (base, batch_val, row_val, n_val)
        }
    };

    let k_val64 = resolve_axis_extent(last_axis)?;
    let plan = PhysicalAddressPlan::from_format(format)?;
    let plan = match k_val64 {
        SimtVal64::Const(k) => plan.simplify_for_const_k(k),
        _ => plan,
    };
    let view = plan.bind(BoundViewOrigin::Contiguous { byte_offset: 0 })?;
    Ok((base, batch_val, row_val, n_val64, k_val64, view))
}

// =============================================================================
// Generic Block-Strided SWAR Quantized Carry-Reduction Lowering
// =============================================================================

#[derive(Clone, Debug)]
struct DenseLoadSpec {
    tensor: TensorId,
    prefix_indices: Vec<PureExpr>,
    storage_dtype: DType,
}

#[derive(Clone, Debug)]
enum BlockSwarLayout {
    PackedRows {
        layout: Layout,
        code_plane_idx: usize,
        code_bits: u8,
    },
    ContiguousBlock {
        bytes_per_block: u32,
        low_bits_offset: u32,
        code_bits: u8,
    },
}

#[derive(Clone, Debug)]
struct QuantLoadSpec {
    tensor: TensorId,
    prefix_indices: Vec<PureExpr>,
    format: OperandFormat,
    swar_layout: BlockSwarLayout,
}

#[derive(Clone, Debug)]
struct QuantizedDotTerm {
    carry_idx: usize,
    act: DenseLoadSpec,
    weight: QuantLoadSpec,
}

#[derive(Clone, Debug)]
enum QuantizedDotTree {
    Leaf {
        pre_lets: Vec<(ValId, DType, PureExpr)>,
        terms: Vec<QuantizedDotTerm>,
    },
    If {
        pre_lets: Vec<(ValId, DType, PureExpr)>,
        cond: PureExpr,
        then_branch: Option<Box<QuantizedDotTree>>,
        else_branch: Option<Box<QuantizedDotTree>>,
    },
    Seq(Vec<QuantizedDotTree>),
}

/// Verified group-strided SWAR quantized dot-product plan for a cooperative
/// `F32Add` carry-reduction loop over `0..K` (`step = 1`).
#[derive(Clone, Debug)]
pub(super) struct QuantizedDotPlan {
    pub(super) group_elems: u32,
    tree: QuantizedDotTree,
}

#[cfg(test)]
impl QuantizedDotPlan {
    pub(super) fn weight_tensors(&self) -> Vec<TensorId> {
        fn collect(node: &QuantizedDotTree, out: &mut Vec<TensorId>) {
            match node {
                QuantizedDotTree::Leaf { terms, .. } => {
                    for t in terms {
                        out.push(t.weight.tensor);
                    }
                }
                QuantizedDotTree::If {
                    then_branch,
                    else_branch,
                    ..
                } => {
                    if let Some(b) = then_branch {
                        collect(b, out);
                    }
                    if let Some(b) = else_branch {
                        collect(b, out);
                    }
                }
                QuantizedDotTree::Seq(items) => {
                    for it in items {
                        collect(it, out);
                    }
                }
            }
        }
        let mut out = Vec::new();
        collect(&self.tree, &mut out);
        out
    }
}

fn scale_layout_packet_offsets(layout: ScaleLayout) -> Vec<u16> {
    let mut out = Vec::new();
    match layout {
        ScaleLayout::DirectF16 {
            scale_offset,
            bias_offset,
            ..
        }
        | ScaleLayout::DirectBf16 {
            scale_offset,
            bias_offset,
            ..
        }
        | ScaleLayout::DirectF32 {
            scale_offset,
            bias_offset,
            ..
        } => {
            out.push(scale_offset);
            if let Some(bf) = bias_offset {
                out.push(bf.offset);
            }
        }
        ScaleLayout::DirectUe4m3 { offset } | ScaleLayout::DirectE8m0 { offset } => {
            out.push(offset);
        }
        ScaleLayout::SuperF16Packed4ScaleMin {
            d_offset,
            dmin_offset,
            scales_offset,
        }
        | ScaleLayout::SuperF16Packed6ScaleMin {
            d_offset,
            dmin_offset,
            scales_offset,
        } => {
            out.push(d_offset);
            out.push(dmin_offset);
            out.push(scales_offset);
        }
        ScaleLayout::SuperF16Packed6Offset32 {
            d_offset,
            scales_offset,
        }
        | ScaleLayout::SuperF16SignedI8 {
            d_offset,
            scales_offset,
        } => {
            out.push(d_offset);
            out.push(scales_offset);
        }
        ScaleLayout::HierarchicalPacked {
            scale_factor_offset,
            bias_factor_offset,
            coeff_offset,
            ..
        } => {
            out.push(scale_factor_offset);
            if let Some(bo) = bias_factor_offset {
                out.push(bo);
            }
            out.push(coeff_offset);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

fn classify_block_swar_format(format: &OperandFormat) -> Option<BlockSwarLayout> {
    let planes = format.planes()?;
    let elems_per_block = format.elems_per_block();
    let group_elems = u32::from(planes.group_elems);
    if elems_per_block < 8
        || !elems_per_block.is_power_of_two()
        || group_elems < 4
        || !group_elems.is_power_of_two()
        || !elems_per_block.is_multiple_of(group_elems)
        || planes.high_bits_width != 0
        || matches!(planes.code_semantics, CodeSemantics::Grid { .. })
    {
        return None;
    }

    match format.kind() {
        RepresentationKind::PackedRows(row_layout) => {
            if !matches!(row_layout.layout, Layout::Rows16 | Layout::Rows32) {
                return None;
            }
            if row_layout.layout == Layout::Rows32 {
                let chunk = ROWS32_CHUNK as u32;
                if group_elems > chunk || !chunk.is_multiple_of(group_elems) {
                    return None;
                }
            }
            let mut code_plane: Option<(usize, u8)> = None;
            for (idx, p) in row_layout.planes.iter().enumerate() {
                if let RowPlaneContent::Codes { shift, bits } = p.content {
                    if shift != 0 || !(bits == 4 || bits == 8) || code_plane.is_some() {
                        return None;
                    }
                    code_plane = Some((idx, bits as u8));
                }
            }
            let (code_plane_idx, code_bits) = code_plane?;
            // Every scale packet offset must resolve to a `RowPlaneContent::Groups` plane
            // so `k_group * bytes_per_group` is an exact linear stride from `k_group = 0`.
            for pkt_off in scale_layout_packet_offsets(planes.scale_layout) {
                let (rp_idx, _) = resolve_packed_rows_packet_offset(row_layout, pkt_off).ok()?;
                if !matches!(row_layout.planes[rp_idx].content, RowPlaneContent::Groups { .. }) {
                    return None;
                }
            }
            Some(BlockSwarLayout::PackedRows {
                layout: row_layout.layout,
                code_plane_idx,
                code_bits,
            })
        }
        RepresentationKind::External(ext) if ext.planes.is_none() => {
            let code_bits = planes.low_bits_width;
            if !(code_bits == 4 || code_bits == 8)
                || planes.nibble_order != NibbleOrder::Sequential
            {
                return None;
            }
            Some(BlockSwarLayout::ContiguousBlock {
                bytes_per_block: format.bytes_per_block(),
                low_bits_offset: u32::from(planes.low_bits_offset),
                code_bits,
            })
        }
        RepresentationKind::Packed(_) => {
            let code_bits = planes.low_bits_width;
            if !(code_bits == 4 || code_bits == 8)
                || planes.nibble_order != NibbleOrder::Sequential
            {
                return None;
            }
            Some(BlockSwarLayout::ContiguousBlock {
                bytes_per_block: format.bytes_per_block(),
                low_bits_offset: u32::from(planes.low_bits_offset),
                code_bits,
            })
        }
        RepresentationKind::Dense(_) | RepresentationKind::External(_) => None,
    }
}

fn dot_expr_depends_on_loop(
    expr: &PureExpr,
    axis: AxisId,
    loop_local_vals: &HashSet<ValId>,
) -> bool {
    match expr {
        PureExpr::Axis(a) => *a == axis,
        PureExpr::Val(v) => loop_local_vals.contains(v),
        PureExpr::Const(_) | PureExpr::Extent { .. } => false,
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => dot_expr_depends_on_loop(arg, axis, loop_local_vals),
        PureExpr::Math { args, .. } => args
            .iter()
            .any(|a| dot_expr_depends_on_loop(a, axis, loop_local_vals)),
        PureExpr::Binary { lhs, rhs, .. } => {
            dot_expr_depends_on_loop(lhs, axis, loop_local_vals)
                || dot_expr_depends_on_loop(rhs, axis, loop_local_vals)
        }
        PureExpr::Fma { a, b, c, .. } => {
            dot_expr_depends_on_loop(a, axis, loop_local_vals)
                || dot_expr_depends_on_loop(b, axis, loop_local_vals)
                || dot_expr_depends_on_loop(c, axis, loop_local_vals)
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            dot_expr_depends_on_loop(cond, axis, loop_local_vals)
                || dot_expr_depends_on_loop(then_val, axis, loop_local_vals)
                || dot_expr_depends_on_loop(else_val, axis, loop_local_vals)
        }
    }
}

fn resolve_dense_expr<'a>(
    expr: &PureExpr,
    dense_loads: &'a HashMap<ValId, DenseLoadSpec>,
) -> Option<&'a DenseLoadSpec> {
    match expr {
        PureExpr::Val(v) => dense_loads.get(v),
        PureExpr::Cast {
            arg,
            to: DType::F32,
            ..
        } => resolve_dense_expr(arg, dense_loads),
        _ => None,
    }
}

fn resolve_quant_expr<'a>(
    expr: &PureExpr,
    quant_loads: &'a HashMap<ValId, QuantLoadSpec>,
) -> Option<&'a QuantLoadSpec> {
    match expr {
        PureExpr::Val(v) => quant_loads.get(v),
        PureExpr::Cast {
            arg,
            to: DType::F32,
            ..
        } => resolve_quant_expr(arg, quant_loads),
        _ => None,
    }
}

fn match_dot_pair(
    a: &PureExpr,
    b: &PureExpr,
    dense_loads: &HashMap<ValId, DenseLoadSpec>,
    quant_loads: &HashMap<ValId, QuantLoadSpec>,
) -> Option<(DenseLoadSpec, QuantLoadSpec)> {
    if let (Some(d), Some(q)) = (
        resolve_dense_expr(a, dense_loads),
        resolve_quant_expr(b, quant_loads),
    ) {
        return Some((d.clone(), q.clone()));
    }
    if let (Some(d), Some(q)) = (
        resolve_dense_expr(b, dense_loads),
        resolve_quant_expr(a, quant_loads),
    ) {
        return Some((d.clone(), q.clone()));
    }
    None
}

fn match_carry_dot_update(
    expr: &PureExpr,
    carry_vals: &HashMap<ValId, usize>,
    dense_loads: &HashMap<ValId, DenseLoadSpec>,
    quant_loads: &HashMap<ValId, QuantLoadSpec>,
    mul_terms: &HashMap<ValId, (DenseLoadSpec, QuantLoadSpec)>,
) -> Option<(ValId, QuantizedDotTerm)> {
    match expr {
        PureExpr::Fma {
            a,
            b,
            c,
            dtype: DType::F32,
        } => {
            let PureExpr::Val(cv) = c.as_ref() else {
                return None;
            };
            let &carry_idx = carry_vals.get(cv)?;
            let (act, weight) = match_dot_pair(a, b, dense_loads, quant_loads)?;
            Some((
                *cv,
                QuantizedDotTerm {
                    carry_idx,
                    act,
                    weight,
                },
            ))
        }
        PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs,
            rhs,
            dtype: DType::F32,
        } => {
            let check_side =
                |c_side: &PureExpr, prod_side: &PureExpr| -> Option<(ValId, QuantizedDotTerm)> {
                    let PureExpr::Val(cv) = c_side else {
                        return None;
                    };
                    let &carry_idx = carry_vals.get(cv)?;
                    let (act, weight) = match prod_side {
                        PureExpr::Val(pv) => mul_terms.get(pv)?.clone(),
                        PureExpr::Binary {
                            op: PureBinaryOp::Mul,
                            lhs: ma,
                            rhs: mb,
                            dtype: DType::F32,
                        } => match_dot_pair(ma, mb, dense_loads, quant_loads)?,
                        _ => return None,
                    };
                    Some((
                        *cv,
                        QuantizedDotTerm {
                            carry_idx,
                            act,
                            weight,
                        },
                    ))
                };
            check_side(lhs, rhs).or_else(|| check_side(rhs, lhs))
        }
        _ => None,
    }
}

enum AnalyzedDotStmt {
    Step {
        dst: ValId,
        carry_idx: usize,
        base_val: ValId,
        term: QuantizedDotTerm,
    },
    Alias {
        dst: ValId,
        carry_idx: usize,
        base_val: ValId,
    },
    If {
        cond: PureExpr,
        then_block: AnalyzedDotBlock,
        else_block: AnalyzedDotBlock,
        joins: Vec<(ValId, usize, ValId, ValId)>,
    },
}

struct AnalyzedDotBlock {
    pre_lets: Vec<(ValId, DType, PureExpr)>,
    stmts: Vec<AnalyzedDotStmt>,
}

fn dense_load_innermost_stride_is_unit<B: SimtBuilder>(
    tensor: TensorId,
    last_dim: usize,
    env: &LowerEnv<'_, B>,
) -> bool {
    if env.ctx.abi.stride_params.contains_key(&(tensor, last_dim)) {
        return false;
    }
    if env
        .ctx
        .abi.tensor_strides
        .get(&tensor)
        .and_then(|s| s.get(last_dim))
        .is_some_and(|st| *st != SymExpr::Const(1))
    {
        return false;
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn analyze_quantized_dot_block<B: SimtBuilder>(
    axis: AxisId,
    block: &Block,
    carry_vals: &mut HashMap<ValId, usize>,
    dense_loads: &mut HashMap<ValId, DenseLoadSpec>,
    quant_loads: &mut HashMap<ValId, QuantLoadSpec>,
    mul_terms: &mut HashMap<ValId, (DenseLoadSpec, QuantLoadSpec)>,
    loop_local_vals: &mut HashSet<ValId>,
    env: &LowerEnv<'_, B>,
) -> Option<AnalyzedDotBlock> {
    let mut pre_lets: Vec<(ValId, DType, PureExpr)> = Vec::new();
    let mut stmts: Vec<AnalyzedDotStmt> = Vec::new();

    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::Load {
                dst,
                tensor,
                indices,
                dtype,
                component,
                ..
            } => {
                if component.is_some()
                    || indices.is_empty()
                    || indices.last() != Some(&PureExpr::Axis(axis))
                    || env.ctx.abi.tensor_unsupported_reprs.contains_key(tensor)
                {
                    return None;
                }
                let last_dim = indices.len() - 1;
                let prefix = &indices[..last_dim];
                if prefix
                    .iter()
                    .any(|ix| dot_expr_depends_on_loop(ix, axis, loop_local_vals))
                {
                    return None;
                }
                if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
                    return None;
                }
                if let Some(format) = env.ctx.abi.tensor_formats.get(tensor) {
                    match format.kind() {
                        RepresentationKind::Dense(dt) => {
                            if !matches!(dt, DType::F32 | DType::F16 | DType::BF16)
                                || !dense_load_innermost_stride_is_unit(*tensor, last_dim, env)
                            {
                                return None;
                            }
                            if let Some(layout) =
                                env.launch_scratch.filter(|_| !env.is_external_tensor(*tensor))
                            {
                                if let Some(alloc) = layout.placement_for_tensor(*tensor) {
                                    if layout.effective_launch_idx() == alloc.producer_launch
                                        && alloc.local_forwarding == Some(ScratchTier::Registers)
                                    {
                                        return None;
                                    }
                                }
                            }
                            dense_loads.insert(
                                *dst,
                                DenseLoadSpec {
                                    tensor: *tensor,
                                    prefix_indices: prefix.to_vec(),
                                    storage_dtype: *dt,
                                },
                            );
                        }
                        RepresentationKind::PackedRows(_)
                        | RepresentationKind::External(_)
                        | RepresentationKind::Packed(_) => {
                            let swar_layout = classify_block_swar_format(format)?;
                            quant_loads.insert(
                                *dst,
                                QuantLoadSpec {
                                    tensor: *tensor,
                                    prefix_indices: prefix.to_vec(),
                                    format: format.clone(),
                                    swar_layout,
                                },
                            );
                        }
                    }
                } else {
                    if !dense_load_innermost_stride_is_unit(*tensor, last_dim, env) {
                        return None;
                    }
                    if let Some(layout) =
                        env.launch_scratch.filter(|_| !env.is_external_tensor(*tensor))
                    {
                        if let Some(alloc) = layout.placement_for_tensor(*tensor) {
                            if layout.effective_launch_idx() == alloc.producer_launch
                                && alloc.local_forwarding == Some(ScratchTier::Registers)
                            {
                                return None;
                            }
                        }
                    }
                    let storage_dtype = env.ctx.abi.tensor_dtypes.get(tensor).copied().unwrap_or(*dtype);
                    if !matches!(storage_dtype, DType::F32 | DType::F16 | DType::BF16) {
                        return None;
                    }
                    dense_loads.insert(
                        *dst,
                        DenseLoadSpec {
                            tensor: *tensor,
                            prefix_indices: prefix.to_vec(),
                            storage_dtype,
                        },
                    );
                }
                loop_local_vals.insert(*dst);
            }
            Stmt::Let { dst, dtype, expr } => {
                if let Some((base_val, term)) =
                    match_carry_dot_update(expr, carry_vals, dense_loads, quant_loads, mul_terms)
                {
                    let carry_idx = term.carry_idx;
                    stmts.push(AnalyzedDotStmt::Step {
                        dst: *dst,
                        carry_idx,
                        base_val,
                        term,
                    });
                    carry_vals.insert(*dst, carry_idx);
                    loop_local_vals.insert(*dst);
                } else if let PureExpr::Val(src) = expr {
                    if let Some(&carry_idx) = carry_vals.get(src) {
                        stmts.push(AnalyzedDotStmt::Alias {
                            dst: *dst,
                            carry_idx,
                            base_val: *src,
                        });
                        carry_vals.insert(*dst, carry_idx);
                        loop_local_vals.insert(*dst);
                    } else if let Some(d) = resolve_dense_expr(expr, dense_loads).cloned() {
                        dense_loads.insert(*dst, d);
                        loop_local_vals.insert(*dst);
                    } else if let Some(q) = resolve_quant_expr(expr, quant_loads).cloned() {
                        quant_loads.insert(*dst, q);
                        loop_local_vals.insert(*dst);
                    } else if !dot_expr_depends_on_loop(expr, axis, loop_local_vals) {
                        pre_lets.push((*dst, *dtype, expr.clone()));
                    } else {
                        return None;
                    }
                } else if let Some(d) = resolve_dense_expr(expr, dense_loads).cloned() {
                    dense_loads.insert(*dst, d);
                    loop_local_vals.insert(*dst);
                } else if let Some(q) = resolve_quant_expr(expr, quant_loads).cloned() {
                    quant_loads.insert(*dst, q);
                    loop_local_vals.insert(*dst);
                } else if let PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs,
                    rhs,
                    dtype: DType::F32,
                } = expr
                {
                    let pair = match_dot_pair(lhs, rhs, dense_loads, quant_loads)?;
                    mul_terms.insert(*dst, pair);
                    loop_local_vals.insert(*dst);
                } else if !dot_expr_depends_on_loop(expr, axis, loop_local_vals) {
                    pre_lets.push((*dst, *dtype, expr.clone()));
                } else {
                    return None;
                }
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
                joins,
            } => {
                if dot_expr_depends_on_loop(cond, axis, loop_local_vals) {
                    return None;
                }
                let mut then_carries = carry_vals.clone();
                let mut then_dense = dense_loads.clone();
                let mut then_quant = quant_loads.clone();
                let mut then_muls = mul_terms.clone();
                let mut then_local = loop_local_vals.clone();
                let then_analyzed = analyze_quantized_dot_block(
                    axis,
                    then_block,
                    &mut then_carries,
                    &mut then_dense,
                    &mut then_quant,
                    &mut then_muls,
                    &mut then_local,
                    env,
                )?;

                let mut else_carries = carry_vals.clone();
                let mut else_dense = dense_loads.clone();
                let mut else_quant = quant_loads.clone();
                let mut else_muls = mul_terms.clone();
                let mut else_local = loop_local_vals.clone();
                let else_analyzed = analyze_quantized_dot_block(
                    axis,
                    else_block,
                    &mut else_carries,
                    &mut else_dense,
                    &mut else_quant,
                    &mut else_muls,
                    &mut else_local,
                    env,
                )?;

                let mut parsed_joins = Vec::with_capacity(joins.len());
                for (param, then_yld, else_yld) in joins {
                    let (
                        RegionParam::Scalar(jvid, DType::F32),
                        RegionValue::Scalar(PureExpr::Val(tv), DType::F32),
                        RegionValue::Scalar(PureExpr::Val(ev), DType::F32),
                    ) = (param, then_yld, else_yld)
                    else {
                        return None;
                    };
                    let &tc = then_carries.get(tv)?;
                    let &ec = else_carries.get(ev)?;
                    if tc != ec {
                        return None;
                    }
                    carry_vals.insert(*jvid, tc);
                    loop_local_vals.insert(*jvid);
                    parsed_joins.push((*jvid, tc, *tv, *ev));
                }

                stmts.push(AnalyzedDotStmt::If {
                    cond: cond.clone(),
                    then_block: then_analyzed,
                    else_block: else_analyzed,
                    joins: parsed_joins,
                });
            }
            Stmt::Check { .. } => {}
            Stmt::DivRem { .. }
            | Stmt::Store { .. }
            | Stmt::Repack { .. }
            | Stmt::Atomic { .. }
            | Stmt::For { .. }
            | Stmt::While { .. }
            | Stmt::Return { .. } => return None,
        }
    }

    Some(AnalyzedDotBlock { pre_lets, stmts })
}

fn prepend_pre_lets(tree: &mut QuantizedDotTree, mut extra: Vec<(ValId, DType, PureExpr)>) {
    if extra.is_empty() {
        return;
    }
    match tree {
        QuantizedDotTree::Leaf { pre_lets, .. } | QuantizedDotTree::If { pre_lets, .. } => {
            extra.append(pre_lets);
            *pre_lets = extra;
        }
        QuantizedDotTree::Seq(items) => {
            if let Some(first) = items.first_mut() {
                prepend_pre_lets(first, extra);
            }
        }
    }
}

/// Walk strictly backward from `required` carry values through `analyzed`,
/// emitting only the FMA terms and `If` branches that actually contribute to
/// the yielded carry values, and verifying that both branches of every `If`
/// start from identical pre-`If` carry definitions.
fn extract_quantized_dot_tree(
    analyzed: &AnalyzedDotBlock,
    required: &mut [ValId],
) -> Option<Option<QuantizedDotTree>> {
    let mut rev_seq: Vec<QuantizedDotTree> = Vec::new();
    let mut rev_leaf_terms: Vec<QuantizedDotTerm> = Vec::new();

    for stmt in analyzed.stmts.iter().rev() {
        match stmt {
            AnalyzedDotStmt::Step {
                dst,
                carry_idx,
                base_val,
                term,
            } => {
                if required[*carry_idx] == *dst {
                    rev_leaf_terms.push(term.clone());
                    required[*carry_idx] = *base_val;
                }
            }
            AnalyzedDotStmt::Alias {
                dst,
                carry_idx,
                base_val,
            } => {
                if required[*carry_idx] == *dst {
                    required[*carry_idx] = *base_val;
                }
            }
            AnalyzedDotStmt::If {
                cond,
                then_block,
                else_block,
                joins,
            } => {
                let any_required = joins
                    .iter()
                    .any(|(jvid, carry_idx, _, _)| required[*carry_idx] == *jvid);
                if !any_required {
                    continue;
                }
                if !rev_leaf_terms.is_empty() {
                    rev_leaf_terms.reverse();
                    rev_seq.push(QuantizedDotTree::Leaf {
                        pre_lets: Vec::new(),
                        terms: std::mem::take(&mut rev_leaf_terms),
                    });
                }
                let mut then_req = required.to_vec();
                let mut else_req = required.to_vec();
                for &(jvid, carry_idx, tv, ev) in joins {
                    if required[carry_idx] == jvid {
                        then_req[carry_idx] = tv;
                        else_req[carry_idx] = ev;
                    }
                }
                let then_tree = extract_quantized_dot_tree(then_block, &mut then_req)?;
                let else_tree = extract_quantized_dot_tree(else_block, &mut else_req)?;
                // Both branches must trace back to the exact same pre-`If` carry
                // reaching definitions; reject diamond carries like
                // `a = fma(w1, acc); b = fma(w2, acc); if cond { a } else { b }`.
                if then_req != else_req {
                    return None;
                }
                required.copy_from_slice(&then_req);
                if then_tree.is_some() || else_tree.is_some() {
                    rev_seq.push(QuantizedDotTree::If {
                        pre_lets: Vec::new(),
                        cond: cond.clone(),
                        then_branch: then_tree.map(Box::new),
                        else_branch: else_tree.map(Box::new),
                    });
                }
            }
        }
    }

    if !rev_leaf_terms.is_empty() {
        rev_leaf_terms.reverse();
        rev_seq.push(QuantizedDotTree::Leaf {
            pre_lets: Vec::new(),
            terms: rev_leaf_terms,
        });
    }
    rev_seq.reverse();

    let mut tree = match rev_seq.len() {
        0 => return Some(None),
        1 => rev_seq.pop().unwrap(),
        _ => QuantizedDotTree::Seq(rev_seq),
    };
    prepend_pre_lets(&mut tree, analyzed.pre_lets.clone());
    Some(Some(tree))
}

fn collect_uniform_group_size(tree: &QuantizedDotTree, out: &mut Option<u32>) -> bool {
    match tree {
        QuantizedDotTree::Leaf { terms, .. } => {
            for t in terms {
                let ge = u32::from(t.weight.format.planes().expect("verified planes").group_elems);
                match *out {
                    None => *out = Some(ge),
                    Some(prev) if prev != ge => return false,
                    Some(_) => {}
                }
            }
            true
        }
        QuantizedDotTree::If {
            then_branch,
            else_branch,
            ..
        } => {
            let ok_t = then_branch
                .as_deref()
                .is_none_or(|b| collect_uniform_group_size(b, out));
            let ok_e = else_branch
                .as_deref()
                .is_none_or(|b| collect_uniform_group_size(b, out));
            ok_t && ok_e
        }
        QuantizedDotTree::Seq(items) => items
            .iter()
            .all(|it| collect_uniform_group_size(it, out)),
    }
}

/// Detect whether a cooperative `F32Add` carry-reduction loop over `0..K` (`step = 1`)
/// is a pure block-quantized dot-product reduction (possibly guarded by loop-invariant
/// `if` branches) eligible for block-strided vectorized SWAR lowering.
pub(super) fn detect_quantized_dot_plan<B: SimtBuilder>(
    axis: AxisId,
    start: &SymExpr,
    step: &SymExpr,
    body: &Block,
    carries: &[(ValId, DType, PureExpr, PureExpr)],
    plan: &[CtaCarryReduction],
    env: &LowerEnv<'_, B>,
) -> Option<QuantizedDotPlan> {
    if !matches!(start, SymExpr::Const(0)) || !matches!(step, SymExpr::Const(1)) {
        return None;
    }
    if carries.is_empty() || carries.len() != plan.len() {
        return None;
    }
    if !plan.iter().all(|item| {
        matches!(
            item,
            CtaCarryReduction::Scalar {
                op: CtaReduceOp::F32Add,
                ..
            }
        )
    }) {
        return None;
    }

    let mut carry_vals: HashMap<ValId, usize> = HashMap::with_capacity(carries.len());
    let mut loop_local_vals: HashSet<ValId> = HashSet::with_capacity(carries.len() * 4);
    for (idx, (vid, dtype, _, _)) in carries.iter().enumerate() {
        if *dtype != DType::F32 {
            return None;
        }
        carry_vals.insert(*vid, idx);
        loop_local_vals.insert(*vid);
    }

    let mut dense_loads = HashMap::new();
    let mut quant_loads = HashMap::new();
    let mut mul_terms = HashMap::new();
    let analyzed_body = analyze_quantized_dot_block(
        axis,
        body,
        &mut carry_vals,
        &mut dense_loads,
        &mut quant_loads,
        &mut mul_terms,
        &mut loop_local_vals,
        env,
    )?;

    // Also allow the carry update expression to sit directly in `next_expr` (e.g.
    // `next = fma(a, w, carry)` without an intermediate `Let`).
    let mut required: Vec<ValId> = Vec::with_capacity(carries.len());
    let mut trailing_terms = Vec::new();
    for (idx, (_, _, _, next_expr)) in carries.iter().enumerate() {
        if let PureExpr::Val(v) = next_expr {
            if carry_vals.get(v) != Some(&idx) {
                return None;
            }
            required.push(*v);
        } else if let Some((base_val, term)) =
            match_carry_dot_update(next_expr, &carry_vals, &dense_loads, &quant_loads, &mul_terms)
        {
            if term.carry_idx != idx {
                return None;
            }
            trailing_terms.push(term);
            required.push(base_val);
        } else {
            return None;
        }
    }

    let mut tree = extract_quantized_dot_tree(&analyzed_body, &mut required)?;
    // Every carry's yielded value must trace strictly back to its own entry carry ValId.
    if required
        .iter()
        .enumerate()
        .any(|(idx, &v)| v != carries[idx].0)
    {
        return None;
    }

    if !trailing_terms.is_empty() {
        let trailing = QuantizedDotTree::Leaf {
            pre_lets: if tree.is_none() {
                analyzed_body.pre_lets.clone()
            } else {
                Vec::new()
            },
            terms: trailing_terms,
        };
        tree = Some(match tree {
            None => trailing,
            Some(QuantizedDotTree::Seq(mut items)) => {
                items.push(trailing);
                QuantizedDotTree::Seq(items)
            }
            Some(prev) => QuantizedDotTree::Seq(vec![prev, trailing]),
        });
    }

    let tree = tree?;
    let mut ge = None;
    if !collect_uniform_group_size(&tree, &mut ge) {
        return None;
    }
    Some(QuantizedDotPlan {
        group_elems: ge?,
        tree,
    })
}

fn dense_act_row_is_16b_aligned<B: SimtBuilder>(
    act: &DenseLoadSpec,
    env: &LowerEnv<'_, B>,
) -> bool {
    let elem_bytes: i64 = match act.storage_dtype {
        DType::F32 => 4,
        DType::F16 | DType::BF16 => 2,
        DType::I32 | DType::U32 | DType::Bool | DType::U64 => return false,
    };
    let align_elems = 16 / elem_bytes; // 4 for F32, 8 for F16/BF16

    // 1. Check origin / base 16-byte alignment (Shared scratch vs Global).
    let mut skip_prefix_dims = 0usize;
    let mut in_shared = false;
    if let Some((_smem_base, prefix_dims)) = env.shared_override_for_tensor(act.tensor) {
        skip_prefix_dims = prefix_dims;
        in_shared = true;
    } else if let Some(layout) = env
        .launch_scratch
        .filter(|_| !env.is_external_tensor(act.tensor))
    {
        if let Some(shared) = layout.intra_stage_shared_slot_for_tensor(act.tensor) {
            if layout.scratch_smem_bytes() % 16 != 0 || shared.shared_slot.byte_offset % 16 != 0 {
                return false;
            }
            skip_prefix_dims = shared.cta_direct_prefix_dims;
            in_shared = true;
        } else if let Some(alloc) = layout.placement_for_tensor(act.tensor) {
            if layout.effective_launch_idx() == alloc.producer_launch
                && alloc.local_forwarding == Some(ScratchTier::Shared)
            {
                let Some(slot) = alloc.shared_slot else {
                    return false;
                };
                if layout.scratch_smem_bytes() % 16 != 0 || slot.byte_offset % 16 != 0 {
                    return false;
                }
                in_shared = true;
            }
        }
    }
    if !in_shared && !super::contract_pipeline::tensor_base_aligned_16b(env, act.tensor) {
        return false;
    }

    // 2. Every non-zero prefix dimension must advance by a multiple of 16 bytes.
    let strides = env.ctx.abi.tensor_strides.get(&act.tensor);
    let extents = env.ctx.abi.tensor_extents.get(&act.tensor);
    for d in skip_prefix_dims..act.prefix_indices.len() {
        if matches!(act.prefix_indices[d], PureExpr::Const(c) if c.bits() == 0) {
            continue;
        }
        if env.ctx.abi.stride_params.contains_key(&(act.tensor, d)) {
            return false;
        }
        let dim_aligned = if let Some(st) = strides.and_then(|s| s.get(d)) {
            super::contract_pipeline::sym_expr_divisible_by(st, align_elems)
        } else if let Some(exts) = extents {
            if exts.len() <= d + 1 {
                false
            } else {
                let mut const_prod: i64 = 1;
                let mut any_div = false;
                for ext in &exts[d + 1..] {
                    if super::contract_pipeline::sym_expr_divisible_by(ext, align_elems) {
                        any_div = true;
                        break;
                    }
                    if let SymExpr::Const(c) = ext {
                        if *c > 0 {
                            const_prod = const_prod.saturating_mul(*c);
                        }
                    }
                }
                any_div || (const_prod > 0 && const_prod % align_elems == 0)
            }
        } else {
            false
        };
        if !dim_aligned {
            return false;
        }
    }
    true
}

fn resolve_dense_act_row_source<B: SimtBuilder>(
    b: &B,
    act: &DenseLoadSpec,
    env: &LowerEnv<'_, B>,
) -> Result<DenseRowSource<B>, String> {
    let mut zero_indices = act.prefix_indices.clone();
    zero_indices.push(PureExpr::Const(ReferenceScalar::U32(0)));

    if let Some((smem_base, prefix_dims)) = env.shared_override_for_tensor(act.tensor) {
        let elem_byte_off = compute_shared_byte_offset_from(
            b,
            act.tensor,
            &zero_indices[prefix_dims..],
            prefix_dims,
            env,
        )?;
        let smem_addr = b.add_u32(smem_base, elem_byte_off);
        return Ok(DenseRowSource::Shared(smem_addr));
    }
    if let Some(layout) = env
        .launch_scratch
        .filter(|_| !env.is_external_tensor(act.tensor))
    {
        if let Some(shared) = layout.intra_stage_shared_slot_for_tensor(act.tensor) {
            let elem_byte_off = compute_shared_byte_offset_from(
                b,
                act.tensor,
                &zero_indices[shared.cta_direct_prefix_dims..],
                shared.cta_direct_prefix_dims,
                env,
            )?;
            let smem_addr = env.dag_shared_slot_addr(
                b,
                layout.scratch_smem_bytes(),
                shared.shared_slot.byte_offset,
                elem_byte_off,
            );
            return Ok(DenseRowSource::Shared(smem_addr));
        }
        if let Some(alloc) = layout.placement_for_tensor(act.tensor) {
            if layout.effective_launch_idx() == alloc.producer_launch
                && alloc.local_forwarding == Some(ScratchTier::Shared)
            {
                if let Some(slot) = alloc.shared_slot {
                    let elem_byte_off =
                        compute_shared_byte_offset_from(b, act.tensor, &zero_indices, 0, env)?;
                    let smem_addr = env.dag_shared_slot_addr(
                        b,
                        layout.scratch_smem_bytes(),
                        slot.byte_offset,
                        elem_byte_off,
                    );
                    return Ok(DenseRowSource::Shared(smem_addr));
                }
            }
        }
    }

    let (base, byte_off) = resolve_tensor_access(b, act.tensor, &zero_indices, env)?;
    let row_ptr = b.add_base_u64(base, b.cvt_u32_to_u64(byte_off));
    Ok(DenseRowSource::Global(row_ptr))
}

enum HoistedWeightRow<B: SimtBuilder> {
    PackedRows {
        layout: Layout,
        code_bits: u8,
        code_row_base: B::U64,
        scale_plane_bases: HashMap<u16, (B::U64, u32)>,
    },
    ContiguousBlock {
        bytes_per_block: u32,
        low_bits_offset: u32,
        code_bits: u8,
        row_base: B::U64,
    },
}

fn hoist_quantized_weight_row<B: SimtBuilder>(
    b: &B,
    weight: &QuantLoadSpec,
    env: &LowerEnv<'_, B>,
) -> Result<HoistedWeightRow<B>, String> {
    let last_axis = weight.prefix_indices.len();
    let (base, batch_val, row_val, n_val64, k_val64, view) = resolve_quantized_tensor_base(
        b,
        weight.tensor,
        &weight.prefix_indices,
        last_axis,
        &weight.format,
        env,
    )?;
    let batch_expr = if batch_val.is_const_zero() {
        AddrExpr64::Const(0)
    } else {
        AddrExpr64::param(AddrParam::Batch)
    };
    let addr_env0 = SimtAddrEnv::new()
        .with_k(k_val64)
        .with_n(n_val64)
        .with_batch(batch_val)
        .with_row(row_val);
    let planes = weight
        .format
        .planes()
        .ok_or_else(|| format!("format '{}' missing BlockPlaneLayout", weight.format.name()))?;

    match &weight.swar_layout {
        BlockSwarLayout::PackedRows {
            layout,
            code_plane_idx,
            code_bits,
        } => {
            let RepresentationKind::PackedRows(row_layout) = weight.format.kind() else {
                unreachable!("PackedRows swar_layout requires PackedRows representation");
            };
            let (code_addr0, _) = view.resolve_code_element(
                batch_expr.clone(),
                AddrExpr64::param(AddrParam::Row),
                AddrExpr64::Const(0),
                *code_plane_idx,
            )?;
            let code_off0 = eval_addr_expr64(b, &code_addr0.byte_offset, &addr_env0)?;
            let code_row_base = b.add_base_u64(base, code_off0.into_u64(b));

            let mut scale_plane_bases = HashMap::new();
            for pkt_off in scale_layout_packet_offsets(planes.scale_layout) {
                let (rp_idx, in_share) = resolve_packed_rows_packet_offset(row_layout, pkt_off)?;
                let s_addr0 = view.resolve_tile_and_lane(
                    batch_expr.clone(),
                    AddrExpr64::param(AddrParam::Row),
                    AddrExpr64::Const(0),
                    rp_idx,
                )?;
                let off_expr = s_addr0
                    .byte_offset
                    .add(AddrExpr64::Const(u64::from(in_share)))
                    .simplify();
                let s_off0 = eval_addr_expr64(b, &off_expr, &addr_env0)?;
                let s_base = b.add_base_u64(base, s_off0.into_u64(b));
                let group_bytes = u32::from(row_layout.planes[rp_idx].bytes_per_group);
                scale_plane_bases.insert(pkt_off, (s_base, group_bytes));
            }
            Ok(HoistedWeightRow::PackedRows {
                layout: *layout,
                code_bits: *code_bits,
                code_row_base,
                scale_plane_bases,
            })
        }
        BlockSwarLayout::ContiguousBlock {
            bytes_per_block,
            low_bits_offset,
            code_bits,
        } => {
            let blk_addr0 = view.resolve_tile_and_lane(
                batch_expr,
                AddrExpr64::param(AddrParam::Row),
                AddrExpr64::Const(0),
                0,
            )?;
            let off0 = eval_addr_expr64(b, &blk_addr0.byte_offset, &addr_env0)?;
            let row_base = b.add_base_u64(base, off0.into_u64(b));
            Ok(HoistedWeightRow::ContiguousBlock {
                bytes_per_block: *bytes_per_block,
                low_bits_offset: *low_bits_offset,
                code_bits: *code_bits,
                row_base,
            })
        }
    }
}

fn eval_pre_lets<B: SimtBuilder>(
    b: &B,
    pre_lets: &[(ValId, DType, PureExpr)],
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    for (vid, dtype, expr) in pre_lets {
        let v = eval_pure_expr_typed(b, expr, *dtype, env)?;
        env.insert_val(*vid, v);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn lower_quantized_dot_leaf<B: SimtBuilder>(
    b: &B,
    pre_lets: &[(ValId, DType, PureExpr)],
    terms: &[QuantizedDotTerm],
    group_elems: u32,
    num_groups: B::U32,
    lane: B::U32,
    stride: u32,
    local_cells: &[TypedVal<B>],
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    eval_pre_lets(b, pre_lets, env)?;

    let mut hoisted_acts: Vec<(DenseRowSource<B>, DType, bool)> = Vec::with_capacity(terms.len());
    let mut hoisted_weights: Vec<HoistedWeightRow<B>> = Vec::with_capacity(terms.len());
    for term in terms {
        let act_src = resolve_dense_act_row_source(b, &term.act, env)?;
        let act_aligned = dense_act_row_is_16b_aligned(&term.act, env);
        hoisted_acts.push((act_src, term.act.storage_dtype, act_aligned));
        hoisted_weights.push(hoist_quantized_weight_row(b, &term.weight, env)?);
    }

    let group_shift = group_elems.trailing_zeros();
    let zero_u = b.const_u32(0);
    let one_u = b.const_u32(1);

    let loop_unroll = if terms.len() == 1
        && matches!(
            hoisted_weights.first(),
            Some(HoistedWeightRow::ContiguousBlock { code_bits: 8, .. })
        ) {
        Some(2)
    } else {
        Some(1)
    };

    strided_for_loop_u32(
        b,
        zero_u,
        num_groups,
        &SymExpr::Const(1),
        one_u,
        lane,
        stride,
        loop_unroll,
        |b, grp| {
            let k_base = b.shl_u32(grp, b.const_u32(group_shift));

            for (t_idx, term) in terms.iter().enumerate() {
                let TypedVal::F32(acc_cell) = local_cells[term.carry_idx] else {
                    return Err("quantized dot carry cell must be F32".to_string());
                };
                let (act_src, act_dtype, act_aligned) = hoisted_acts[t_idx];
                let planes = term.weight.format.planes().expect("verified BlockPlaneLayout");
                let elems_per_block = term.weight.format.elems_per_block();
                let num_sub = elems_per_block / group_elems;
                let (blk, sub_u) = if num_sub == 1 {
                    (grp, zero_u)
                } else {
                    (
                        b.shr_u32(grp, b.const_u32(num_sub.trailing_zeros())),
                        b.and_u32(grp, b.const_u32(num_sub - 1)),
                    )
                };

                match &hoisted_weights[t_idx] {
                    HoistedWeightRow::PackedRows {
                        layout,
                        code_bits,
                        code_row_base,
                        scale_plane_bases,
                    } => {
                        let sub_code_bytes = (group_elems * u32::from(*code_bits)) / 8;
                        let grp_code_off = match layout {
                            Layout::Rows16 => {
                                if sub_code_bytes.is_power_of_two() {
                                    b.shl_u32(grp, b.const_u32(sub_code_bytes.trailing_zeros()))
                                } else {
                                    b.mul_u32(grp, b.const_u32(sub_code_bytes))
                                }
                            }
                            Layout::Rows32 => {
                                let chunk_elems = ROWS32_CHUNK as u32;
                                let chunk_bytes = (chunk_elems * u32::from(*code_bits)) / 8;
                                let chunk_tile_stride = chunk_bytes * ROWS32_TILE_ROWS as u32;
                                let groups_per_chunk = chunk_elems / group_elems;
                                if groups_per_chunk == 1 {
                                    b.shl_u32(grp, b.const_u32(chunk_tile_stride.trailing_zeros()))
                                } else {
                                    let chunk_idx = b.shr_u32(
                                        grp,
                                        b.const_u32(groups_per_chunk.trailing_zeros()),
                                    );
                                    let in_chunk_grp =
                                        b.and_u32(grp, b.const_u32(groups_per_chunk - 1));
                                    b.add_u32(
                                        b.shl_u32(
                                            chunk_idx,
                                            b.const_u32(chunk_tile_stride.trailing_zeros()),
                                        ),
                                        b.shl_u32(
                                            in_chunk_grp,
                                            b.const_u32(sub_code_bytes.trailing_zeros()),
                                        ),
                                    )
                                }
                            }
                            _ => unreachable!("verified Rows16 | Rows32"),
                        };
                        let align_bytes = proven_tensor_load_align(
                            env,
                            term.weight.tensor,
                            sub_code_bytes.min(16),
                        );

                        let scale_parts =
                            decode_scale_parts(b, planes.scale_layout, sub_u, |pkt_off| {
                                let &(s_base, group_bytes) = scale_plane_bases
                                    .get(&pkt_off)
                                    .expect("pre-resolved scale packet offset");
                                let off = if group_bytes == 1 {
                                    blk
                                } else if group_bytes.is_power_of_two() {
                                    b.shl_u32(blk, b.const_u32(group_bytes.trailing_zeros()))
                                } else {
                                    b.mul_u32(blk, b.const_u32(group_bytes))
                                };
                                Ok((s_base, off))
                            })?;

                        let num_words = (sub_code_bytes / 4) as usize;
                        let words = load_code_words_u32(
                            b,
                            *code_row_base,
                            grp_code_off,
                            num_words,
                            align_bytes,
                        );
                        accumulate_swar_subblock_dot(
                            b,
                            &words,
                            *code_bits,
                            planes.code_semantics,
                            group_elems,
                            act_src,
                            k_base,
                            0,
                            act_dtype,
                            act_aligned,
                            scale_parts.scale,
                            scale_parts.bias,
                            acc_cell,
                        )?;
                    }
                    HoistedWeightRow::ContiguousBlock {
                        bytes_per_block,
                        low_bits_offset,
                        code_bits,
                        row_base,
                    } => {
                        let blk_byte_off64 = b.mul_wide_u32(blk, b.const_u32(*bytes_per_block));
                        let blk_base = b.add_base_u64(*row_base, blk_byte_off64);
                        let sub_code_bytes = (group_elems * u32::from(*code_bits)) / 8;
                        let rel_align = if bytes_per_block % 16 == 0
                            && low_bits_offset % 16 == 0
                            && sub_code_bytes % 16 == 0
                        {
                            16
                        } else if bytes_per_block % 8 == 0
                            && low_bits_offset % 8 == 0
                            && sub_code_bytes % 8 == 0
                        {
                            8
                        } else if bytes_per_block % 4 == 0 && low_bits_offset % 4 == 0 {
                            4
                        } else if bytes_per_block % 2 == 0
                            && low_bits_offset % 2 == 0
                            && sub_code_bytes % 2 == 0
                        {
                            2
                        } else {
                            1
                        };
                        let align_bytes =
                            proven_tensor_load_align(env, term.weight.tensor, rel_align);

                        let scale_parts =
                            decode_scale_parts(b, planes.scale_layout, sub_u, |pkt_off| {
                                Ok((blk_base, b.const_u32(u32::from(pkt_off))))
                            })?;
                        let sub_code_off = if num_sub == 1 {
                            b.const_u32(*low_bits_offset)
                        } else {
                            b.add_u32(
                                b.const_u32(*low_bits_offset),
                                b.mul_u32(sub_u, b.const_u32(sub_code_bytes)),
                            )
                        };
                        let num_words = (sub_code_bytes / 4) as usize;
                        let words = if align_bytes == 2 {
                            let align_low = b.add_u32(b.cvt_u64_to_u32(blk_base), sub_code_off);
                            let can_before = *low_bits_offset >= 2;
                            let can_after =
                                *low_bits_offset + num_sub * sub_code_bytes + 2 <= *bytes_per_block;
                            load_contiguous_u32_words(
                                b,
                                blk_base,
                                sub_code_off,
                                Some(align_low),
                                num_words,
                                2,
                                can_before,
                                can_after,
                                true,
                            )?
                        } else {
                            load_code_words_u32(
                                b,
                                blk_base,
                                sub_code_off,
                                num_words,
                                align_bytes,
                            )
                        };
                        accumulate_swar_subblock_dot(
                            b,
                            &words,
                            *code_bits,
                            planes.code_semantics,
                            group_elems,
                            act_src,
                            k_base,
                            0,
                            act_dtype,
                            act_aligned,
                            scale_parts.scale,
                            scale_parts.bias,
                            acc_cell,
                        )?;
                    }
                }
            }
            Ok(())
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn accumulate_swar_subblock_dot<B: SimtBuilder>(
    b: &B,
    words: &[B::U32],
    code_bits: u8,
    code_semantics: CodeSemantics,
    group_elems: u32,
    act_src: DenseRowSource<B>,
    k_base: B::U32,
    sub_k_off: u32,
    act_dtype: DType,
    act_aligned: bool,
    scale: B::F32,
    bias: Option<B::F32>,
    acc_cell: B::F32,
) -> Result<(), String> {
    let mut dot = SubblockDot::new(b);
    let mut x_sum = bias.map(|_| b.const_f32(0.0));
    let pre_xor_sign = code_bits == 8 && code_semantics == CodeSemantics::SignedI8;
    let mask = if code_bits == 4 { 0x0Fu32 } else { 0xFFu32 };

    let mut q4_idx = 0u32;
    for &raw_word in words {
        let w = if pre_xor_sign {
            b.xor_u32(raw_word, b.const_u32(0x8080_8080))
        } else {
            raw_word
        };
        let quads_per_word = if code_bits == 4 { 2u32 } else { 1u32 };
        for sub_q in 0..quads_per_word {
            let elem_off = sub_k_off + q4_idx * 4;
            if elem_off >= sub_k_off + group_elems {
                break;
            }
            let x4 = load_dense_4_f32(b, act_src, k_base, elem_off, act_dtype, act_aligned)?;
            if let Some(xs) = x_sum {
                let s01 = b.add_f32(x4[0], x4[1]);
                let s23 = b.add_f32(x4[2], x4[3]);
                x_sum = Some(b.add_f32(xs, b.add_f32(s01, s23)));
            }
            let base_shift = sub_q * 16;
            let bit_step = u32::from(code_bits);
            let mut q4 = [b.const_f32(0.0); 4];
            for j in 0..4u32 {
                let shift = base_shift + j * bit_step;
                let shifted = if shift == 0 {
                    w
                } else {
                    b.shr_u32(w, b.const_u32(shift))
                };
                q4[j as usize] =
                    decode_swar_code_f32(b, code_semantics, shifted, mask, pre_xor_sign)?;
            }
            dot.fma4(b, q4, x4);
            q4_idx += 1;
        }
    }

    dot.fold_into(b, scale, bias, x_sum, acc_cell);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn lower_quantized_dot_node<B: SimtBuilder>(
    b: &B,
    node: &QuantizedDotTree,
    elems_per_block: u32,
    num_blocks: B::U32,
    lane: B::U32,
    stride: u32,
    local_cells: &[TypedVal<B>],
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    match node {
        QuantizedDotTree::Leaf { pre_lets, terms } => lower_quantized_dot_leaf(
            b,
            pre_lets,
            terms,
            elems_per_block,
            num_blocks,
            lane,
            stride,
            local_cells,
            env,
        ),
        QuantizedDotTree::If {
            pre_lets,
            cond,
            then_branch,
            else_branch,
        } => {
            eval_pre_lets(b, pre_lets, env)?;
            let pred = eval_pure_expr_pred(b, cond, env)?;
            b.if_else(
                pred,
                |b| {
                    if let Some(tb) = then_branch {
                        lower_quantized_dot_node(
                            b,
                            tb,
                            elems_per_block,
                            num_blocks,
                            lane,
                            stride,
                            local_cells,
                            env,
                        )
                    } else {
                        Ok(())
                    }
                },
                |b| {
                    if let Some(eb) = else_branch {
                        lower_quantized_dot_node(
                            b,
                            eb,
                            elems_per_block,
                            num_blocks,
                            lane,
                            stride,
                            local_cells,
                            env,
                        )
                    } else {
                        Ok(())
                    }
                },
            )
        }
        QuantizedDotTree::Seq(items) => {
            for item in items {
                lower_quantized_dot_node(
                    b,
                    item,
                    elems_per_block,
                    num_blocks,
                    lane,
                    stride,
                    local_cells,
                    env,
                )?;
            }
            Ok(())
        }
    }
}

/// Lower a verified [`QuantizedDotPlan`] over `num_groups = limit_u / group_elems`
/// scale groups, guarding hoisted base resolution with `num_groups > 0`.
pub(super) fn lower_quantized_dot_plan<B: SimtBuilder>(
    b: &B,
    qplan: &QuantizedDotPlan,
    num_groups: B::U32,
    lane: B::U32,
    stride: u32,
    local_cells: &[TypedVal<B>],
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let has_groups = b.cmp_u32(SimtCmp::Gt, num_groups, b.const_u32(0));
    b.if_else(
        has_groups,
        |b| {
            lower_quantized_dot_node(
                b,
                &qplan.tree,
                qplan.group_elems,
                num_groups,
                lane,
                stride,
                local_cells,
                env,
            )
        },
        |_| Ok(()),
    )
}

