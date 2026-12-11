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
    representation_info, Layout, PackedRowLayout, RepresentationKind, RowPlaneContent,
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
    CoeffSemantics, ExecutableOperandRecipe, MmaElem, MmaSpec, NarrowCode, NibbleOrder,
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

// ---------------------------------------------------------------------------
// Metadata-driven Stmt::Repack lowering (zero format-name hardcoding)
// ---------------------------------------------------------------------------

/// Provable power-of-two byte alignment (capped at 16) of an optional dynamic
/// `src_byte_offset`. Any non-constant expression conservatively returns 1
/// (byte-aligned), preventing misaligned `u16`/`u32` global loads.
fn src_byte_offset_alignment(offset: Option<&PureExpr>) -> u32 {
    match offset {
        None => 16,
        Some(PureExpr::Const(ReferenceScalar::I32(v))) if *v >= 0 => {
            let u = *v as u64;
            if u == 0 {
                16
            } else {
                1u32 << u.trailing_zeros().min(4)
            }
        }
        Some(PureExpr::Const(ReferenceScalar::U32(v))) => {
            let u = u64::from(*v);
            if u == 0 {
                16
            } else {
                1u32 << u.trailing_zeros().min(4)
            }
        }
        Some(PureExpr::Const(ReferenceScalar::U64(v))) => {
            if *v == 0 {
                16
            } else {
                1u32 << v.trailing_zeros().min(4)
            }
        }
        Some(_) => 1,
    }
}

/// Cached reader for one external source packet (contiguous or `GridPlanes`),
/// resolving all 64-bit code and scale offsets through [`BoundPhysicalView`].
pub(super) struct SourcePacketReader<B: SimtBuilder> {
    codes_base: B::U64,
    scale_base: Option<B::U64>,
    scale_bytes: u32,
    src_aligned_2b: bool,
    byte_cache: HashMap<u32, B::U32>,
}

impl<B: SimtBuilder> SourcePacketReader<B> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        b: &B,
        src_matrix_base: B::U64,
        src_view: &BoundPhysicalView,
        layout: &seismic_lang::registry::ExternalPacketLayout,
        n_val64: SimtVal64<B>,
        k_val64: SimtVal64<B>,
        row: B::U32,
        packet: B::U32,
        src_byte_offset_align: u32,
    ) -> Result<Self, String> {
        let addr_env = SimtAddrEnv::new()
            .with_n(n_val64)
            .with_k(k_val64)
            .with_row(SimtVal64::U32(row))
            .with_k_group(SimtVal64::U32(packet));
        let codes_addr = src_view.resolve_tile_and_lane(
            AddrExpr64::Const(0),
            AddrExpr64::param(AddrParam::Row),
            AddrExpr64::param(AddrParam::KGroup),
            0,
        )?;
        let codes_off64 = eval_addr_expr64(b, &codes_addr.byte_offset, &addr_env)?;
        let codes_base = b.add_base_u64(src_matrix_base, codes_off64.into_u64(b));

        let (scale_base, scale_bytes) = if let Some(planes) = layout.planes {
            let scale_addr = src_view.resolve_tile_and_lane(
                AddrExpr64::Const(0),
                AddrExpr64::param(AddrParam::Row),
                AddrExpr64::param(AddrParam::KGroup),
                1,
            )?;
            let scale_off64 = eval_addr_expr64(b, &scale_addr.byte_offset, &addr_env)?;
            let base = b.add_base_u64(src_matrix_base, scale_off64.into_u64(b));
            (Some(base), planes.scale_bytes)
        } else {
            (None, 0)
        };

        let src_aligned_2b = src_byte_offset_align >= 2 && layout.packet_alignment >= 2;
        Ok(Self {
            codes_base,
            scale_base,
            scale_bytes,
            src_aligned_2b,
            byte_cache: HashMap::new(),
        })
    }

    fn is_u16_aligned(&self, byte_idx: u32) -> bool {
        if !self.src_aligned_2b {
            return false;
        }
        if self.scale_base.is_some() && byte_idx >= self.scale_bytes {
            (byte_idx - self.scale_bytes) % 2 == 0
        } else {
            byte_idx % 2 == 0
        }
    }

    fn read_byte(&mut self, b: &B, byte_idx: u32) -> B::U32 {
        if let Some(&cached) = self.byte_cache.get(&byte_idx) {
            return cached;
        }
        let val = if let Some(scale_base) = self.scale_base {
            if byte_idx < self.scale_bytes {
                b.ld_global_u8(scale_base, b.const_u32(byte_idx))
            } else {
                b.ld_global_u8(self.codes_base, b.const_u32(byte_idx - self.scale_bytes))
            }
        } else {
            b.ld_global_u8(self.codes_base, b.const_u32(byte_idx))
        };
        self.byte_cache.insert(byte_idx, val);
        val
    }

    fn read_u16_aligned(&self, b: &B, byte_idx: u32) -> B::U16 {
        if let Some(scale_base) = self.scale_base {
            if byte_idx < self.scale_bytes {
                b.ld_global_u16(scale_base, b.const_u32(byte_idx))
            } else {
                b.ld_global_u16(self.codes_base, b.const_u32(byte_idx - self.scale_bytes))
            }
        } else {
            b.ld_global_u16(self.codes_base, b.const_u32(byte_idx))
        }
    }

    fn read_bits(&mut self, b: &B, bit: u32, width: u8) -> B::U32 {
        let mut acc: Option<B::U32> = None;
        let mut done = 0u32;
        let total = u32::from(width);
        while done < total {
            let cur_bit = bit + done;
            let byte_idx = cur_bit / 8;
            let bit_in_byte = cur_bit % 8;
            let take = (8 - bit_in_byte).min(total - done);
            let raw = self.read_byte(b, byte_idx);
            let shifted = if bit_in_byte == 0 {
                raw
            } else {
                b.shr_u32(raw, b.const_u32(bit_in_byte))
            };
            let masked = if take == 8 && bit_in_byte == 0 {
                shifted
            } else {
                b.and_u32(shifted, b.const_u32((1u32 << take) - 1))
            };
            let placed = if done == 0 {
                masked
            } else {
                b.shl_u32(masked, b.const_u32(done))
            };
            acc = Some(match acc {
                None => placed,
                Some(prev) => b.or_u32(prev, placed),
            });
            done += take;
        }
        acc.unwrap_or_else(|| b.const_u32(0))
    }
}

pub(super) enum RepackSimtVal<B: SimtBuilder> {
    U32(B::U32),
    F32(B::F32),
}

pub(super) fn eval_repack_expr<B: SimtBuilder>(
    b: &B,
    expr: &seismic_lang::registry::RepackExpr,
    reader: &mut SourcePacketReader<B>,
) -> Result<RepackSimtVal<B>, String> {
    use seismic_lang::external_tables::RepackTable;
    use seismic_lang::registry::RepackExpr;

    match expr {
        RepackExpr::SourceBits { bit, width } => {
            Ok(RepackSimtVal::U32(reader.read_bits(b, *bit, *width)))
        }
        RepackExpr::F16ToF32(inner) => {
            if let RepackExpr::SourceBits { bit, width: 16 } = inner.as_ref() {
                if bit % 8 == 0 && reader.is_u16_aligned(bit / 8) {
                    let h = reader.read_u16_aligned(b, bit / 8);
                    return Ok(RepackSimtVal::F32(b.cvt_f16_to_f32(h)));
                }
            }
            let RepackSimtVal::U32(bits) = eval_repack_expr(b, inner, reader)? else {
                return Err("RepackExpr::F16ToF32 operand must be integer".into());
            };
            let masked = b.and_u32(bits, b.const_u32(0xFFFF));
            let f16x2 = b.bitcast_u32_to_f16x2(masked);
            Ok(RepackSimtVal::F32(b.f16x2_sum_to_f32(f16x2)))
        }
        RepackExpr::ScaleF32 { value, exponent } => {
            let RepackSimtVal::F32(v) = eval_repack_expr(b, value, reader)? else {
                return Err("RepackExpr::ScaleF32 operand must be f32".into());
            };
            let factor = b.const_f32(2f32.powi(i32::from(*exponent)));
            Ok(RepackSimtVal::F32(b.mul_f32(v, factor)))
        }
        RepackExpr::Lookup { index, table } => {
            let RepackSimtVal::U32(idx) = eval_repack_expr(b, index, reader)? else {
                return Err("RepackExpr::Lookup index must be integer".into());
            };
            let out = match table {
                RepackTable::E2m1PositiveZero => {
                    let is_neg_zero = b.cmp_u32(SimtCmp::Eq, idx, b.const_u32(8));
                    b.selp_u32(b.const_u32(0), idx, is_neg_zero)
                }
                RepackTable::Digit(_) => {
                    let place = (table.index() - 1) as u32;
                    let pow3 = 3u32.pow(place);
                    let scaled = if pow3 == 1 {
                        idx
                    } else {
                        b.mul_u32(idx, b.const_u32(pow3))
                    };
                    let frac = b.and_u32(scaled, b.const_u32(255));
                    b.shr_u32(b.mul_u32(frac, b.const_u32(3)), b.const_u32(8))
                }
            };
            Ok(RepackSimtVal::U32(out))
        }
    }
}

/// Evaluate all destination packet-form planes for one source packet into per-plane byte vectors.
pub(super) fn eval_packet_form_planes<B: SimtBuilder>(
    b: &B,
    conversion: &seismic_lang::registry::RepresentationConversion,
    reader: &mut SourcePacketReader<B>,
) -> Result<Vec<Vec<B::U32>>, String> {
    use seismic_lang::registry::PlaneRepackRecipe;

    let dst_packet = conversion.destination_layout.packet();
    let mut plane_bytes_all = Vec::with_capacity(conversion.recipe.planes.len());

    for (plane_info, recipe) in dst_packet.planes.iter().zip(&conversion.recipe.planes) {
        let num_bytes = plane_info.bytes_per_group as usize;
        let bytes = match recipe {
            PlaneRepackRecipe::BitRoutes(routes) => {
                let mut out = Vec::with_capacity(num_bytes);
                for chunk in routes.chunks(8) {
                    // Fast path: full aligned byte copy (`direct_bits`).
                    if chunk.len() == 8
                        && chunk[0].is_some_and(|s0| {
                            s0 % 8 == 0
                                && chunk
                                    .iter()
                                    .enumerate()
                                    .all(|(i, sb)| *sb == Some(s0 + i as u32))
                        })
                    {
                        let s0 = chunk[0].unwrap();
                        out.push(reader.read_byte(b, s0 / 8));
                        continue;
                    }
                    let mut acc: Option<B::U32> = None;
                    for (dst_bit, src_bit_opt) in chunk.iter().enumerate() {
                        if let Some(src_bit) = src_bit_opt {
                            let sb = reader.read_byte(b, src_bit / 8);
                            let bit = if src_bit % 8 == 0 {
                                b.and_u32(sb, b.const_u32(1))
                            } else {
                                b.and_u32(b.shr_u32(sb, b.const_u32(src_bit % 8)), b.const_u32(1))
                            };
                            let placed = if dst_bit == 0 {
                                bit
                            } else {
                                b.shl_u32(bit, b.const_u32(dst_bit as u32))
                            };
                            acc = Some(match acc {
                                None => placed,
                                Some(prev) => b.or_u32(prev, placed),
                            });
                        }
                    }
                    out.push(acc.unwrap_or_else(|| b.const_u32(0)));
                }
                out
            }
            PlaneRepackRecipe::PackedEntries(exprs) => {
                let bits = plane_info.entry_bits;
                let mask = u32::MAX >> (32 - bits);
                let mut entries = Vec::with_capacity(exprs.len());
                for expr in exprs {
                    let RepackSimtVal::U32(val) = eval_repack_expr(b, expr, reader)? else {
                        return Err("PackedEntries expression must be integer".into());
                    };
                    entries.push(b.and_u32(val, b.const_u32(mask)));
                }
                let mut out = Vec::with_capacity(num_bytes);
                for byte in 0..plane_info.bytes_per_group {
                    let low = byte * 8;
                    let high = low + 8;
                    let mut acc: Option<B::U32> = None;
                    for (entry_idx, &entry_val) in entries.iter().enumerate() {
                        let first = entry_idx as u32 * bits;
                        if first + bits <= low || first >= high {
                            continue;
                        }
                        let term = if first >= low {
                            if first == low {
                                entry_val
                            } else {
                                b.shl_u32(entry_val, b.const_u32(first - low))
                            }
                        } else {
                            b.shr_u32(entry_val, b.const_u32(low - first))
                        };
                        acc = Some(match acc {
                            None => term,
                            Some(prev) => b.or_u32(prev, term),
                        });
                    }
                    let byte_val = acc
                        .map(|v| b.and_u32(v, b.const_u32(0xFF)))
                        .unwrap_or_else(|| b.const_u32(0));
                    out.push(byte_val);
                }
                out
            }
            PlaneRepackRecipe::DenseValues(exprs) => {
                let mut out = Vec::with_capacity(num_bytes);
                for expr in exprs {
                    let val = eval_repack_expr(b, expr, reader)?;
                    match plane_info.storage_dtype {
                        DType::F32 => {
                            let f = match val {
                                RepackSimtVal::F32(f) => f,
                                RepackSimtVal::U32(u) => b.bitcast_u32_to_f32(u),
                            };
                            let bits = b.bitcast_f32_to_u32(f);
                            for shift in [0u32, 8, 16, 24] {
                                let part = if shift == 0 {
                                    b.and_u32(bits, b.const_u32(0xFF))
                                } else {
                                    b.and_u32(b.shr_u32(bits, b.const_u32(shift)), b.const_u32(0xFF))
                                };
                                out.push(part);
                            }
                        }
                        DType::F16 | DType::BF16 => {
                            let f = match val {
                                RepackSimtVal::F32(f) => f,
                                RepackSimtVal::U32(u) => b.bitcast_u32_to_f32(u),
                            };
                            let bits = if plane_info.storage_dtype == DType::BF16 {
                                // Delegate F32 -> BF16 conversion to backend `cvt_f32_to_bf16`
                                // so NaN quietening and RNE rounding match all other paths.
                                let bf = b.cvt_f32_to_bf16(f);
                                b.shr_u32(b.bitcast_f32_to_u32(b.cvt_bf16_to_f32(bf)), b.const_u32(16))
                            } else {
                                f32_to_f16_bits_u32(b, f)
                            };
                            out.push(b.and_u32(bits, b.const_u32(0xFF)));
                            out.push(b.and_u32(b.shr_u32(bits, b.const_u32(8)), b.const_u32(0xFF)));
                        }
                        DType::I32 | DType::U32 => {
                            let RepackSimtVal::U32(u) = val else {
                                return Err("DenseValues integer plane requires integer expr".into());
                            };
                            for shift in [0u32, 8, 16, 24] {
                                let part = if shift == 0 {
                                    b.and_u32(u, b.const_u32(0xFF))
                                } else {
                                    b.and_u32(b.shr_u32(u, b.const_u32(shift)), b.const_u32(0xFF))
                                };
                                out.push(part);
                            }
                        }
                        DType::Bool => {
                            let RepackSimtVal::U32(u) = val else {
                                return Err("DenseValues bool plane requires integer expr".into());
                            };
                            let nz = b.cmp_u32(SimtCmp::Ne, u, b.const_u32(0));
                            out.push(b.selp_u32(b.const_u32(1), b.const_u32(0), nz));
                        }
                        DType::U64 => {
                            return Err("DenseValues U64 plane not supported in repack".into());
                        }
                    }
                }
                out
            }
        };
        plane_bytes_all.push(bytes);
    }

    Ok(plane_bytes_all)
}

/// Exact IEEE-754 round-to-nearest-even `f32 -> binary16` bits in `U32`.
pub(super) fn f32_to_f16_bits_u32<B: SimtBuilder>(b: &B, f: B::F32) -> B::U32 {
    let bits = b.bitcast_f32_to_u32(f);
    let sign = b.shr_u32(b.and_u32(bits, b.const_u32(0x8000_0000)), b.const_u32(16));
    let abs = b.and_u32(bits, b.const_u32(0x7FFF_FFFF));
    let exp = b.shr_u32(abs, b.const_u32(23));
    let mant = b.and_u32(abs, b.const_u32(0x007F_FFFF));

    // Normal range: exp in 113..=142 (unbiased -14..=15)
    let is_inf_nan = b.cmp_u32(SimtCmp::Ge, exp, b.const_u32(143));
    let is_subnormal = b.cmp_u32(SimtCmp::Lt, exp, b.const_u32(113));

    // Normal: round mantissa to 10 bits (RTNE)
    let norm_exp = b.sub_u32(exp, b.const_u32(112));
    let round_bit = b.and_u32(b.shr_u32(mant, b.const_u32(13)), b.const_u32(1));
    let rounded = b.add_u32(
        b.add_u32(b.shl_u32(norm_exp, b.const_u32(10)), b.shr_u32(mant, b.const_u32(13))),
        b.shr_u32(b.add_u32(b.and_u32(mant, b.const_u32(0x1FFF)), b.add_u32(b.const_u32(0x0FFF), round_bit)), b.const_u32(13)),
    );

    // Subnormal / underflow: shift (0x0080_0000 | mant) right by (126 - exp)
    let is_too_small = b.cmp_u32(SimtCmp::Lt, exp, b.const_u32(102));
    let sub_shift = b.sub_u32(b.const_u32(126), b.max_u32(exp, b.const_u32(102)));
    let sig = b.or_u32(mant, b.const_u32(0x0080_0000));
    let sub_val = b.selp_u32(b.const_u32(0), b.shr_u32(sig, sub_shift), is_too_small);

    // Inf / NaN
    let is_nan = b.cmp_u32(SimtCmp::Gt, abs, b.const_u32(0x7F80_0000));
    let inf_nan = b.selp_u32(b.const_u32(0x7E00), b.const_u32(0x7C00), is_nan);

    let mag = b.selp_u32(inf_nan, b.selp_u32(sub_val, rounded, is_subnormal), is_inf_nan);
    b.or_u32(sign, mag)
}

/// Extract the `bytes_per_group` byte slice for one `RowPlaneInfo` from evaluated packet-form planes.
pub(super) fn extract_row_plane_packet_bytes<B: SimtBuilder>(
    b: &B,
    row_layout: &seismic_lang::registry::PackedRowLayout,
    plane_idx: usize,
    packet_planes: &[Vec<B::U32>],
) -> Result<Vec<B::U32>, String> {
    use seismic_lang::registry::RowPlaneContent;

    let row_plane = &row_layout.planes[plane_idx];
    let group = row_layout.packet.group;
    let words_info = &row_layout.packet.planes[0];

    match &row_plane.content {
        RowPlaneContent::Codes { shift, bits } => {
            if *shift == 0 && *bits == words_info.entry_bits {
                return Ok(packet_planes[0].clone());
            }
            let entry_bits = words_info.entry_bits;
            let num_bytes = row_plane.bytes_per_group as usize;
            let mask = (1u32 << *bits) - 1;
            let mut out = vec![None::<B::U32>; num_bytes];
            for col in 0..group {
                let src_bit = col * entry_bits + *shift;
                let src_byte_idx = (src_bit / 8) as usize;
                let src_bit_off = src_bit % 8;
                let lo = if src_bit_off == 0 {
                    packet_planes[0][src_byte_idx]
                } else {
                    b.shr_u32(packet_planes[0][src_byte_idx], b.const_u32(src_bit_off))
                };
                let raw = if src_bit_off + *bits > 8 {
                    let hi = b.shl_u32(
                        packet_planes[0][src_byte_idx + 1],
                        b.const_u32(8 - src_bit_off),
                    );
                    b.or_u32(lo, hi)
                } else {
                    lo
                };
                let val = if *bits == 8 && src_bit_off == 0 {
                    raw
                } else {
                    b.and_u32(raw, b.const_u32(mask))
                };
                let dst_bit = col * *bits;
                let dst_byte = (dst_bit / 8) as usize;
                let dst_bit_off = dst_bit % 8;
                let placed_lo = if dst_bit_off == 0 {
                    val
                } else {
                    b.shl_u32(val, b.const_u32(dst_bit_off))
                };
                let placed_lo = if dst_bit_off + *bits > 8 {
                    b.and_u32(placed_lo, b.const_u32(0xFF))
                } else {
                    placed_lo
                };
                out[dst_byte] = Some(match out[dst_byte] {
                    None => placed_lo,
                    Some(prev) => b.or_u32(prev, placed_lo),
                });
                if dst_bit_off + *bits > 8 {
                    let placed_hi = b.shr_u32(val, b.const_u32(8 - dst_bit_off));
                    out[dst_byte + 1] = Some(match out[dst_byte + 1] {
                        None => placed_hi,
                        Some(prev) => b.or_u32(prev, placed_hi),
                    });
                }
            }
            Ok(out
                .into_iter()
                .map(|v| v.unwrap_or_else(|| b.const_u32(0)))
                .collect())
        }
        RowPlaneContent::Groups { planes, .. } => {
            let mut out = Vec::with_capacity(row_plane.bytes_per_group as usize);
            for &p in planes {
                out.extend_from_slice(&packet_planes[p as usize]);
            }
            Ok(out)
        }
        RowPlaneContent::TileFactors { scales, supers } => {
            let mut out = Vec::with_capacity(row_plane.bytes_per_group as usize);
            for &p in scales.iter().chain(supers.iter()) {
                out.extend_from_slice(&packet_planes[p as usize]);
            }
            Ok(out)
        }
        RowPlaneContent::Grids {
            bits,
            grid,
            carried,
        } => {
            let entry_bits = words_info.entry_bits;
            let entries_per_packet = group / 8;
            let bytes_per_entry = (*bits * 8) / 8;
            let mut out = vec![None::<B::U32>; row_plane.bytes_per_group as usize];
            for e in 0..entries_per_packet {
                for bi in 0..(bytes_per_entry * 8) {
                    let bit_val = match carried {
                        Some(carried_plane) if bi == grid.carried_bit() => {
                            let c_plane = &row_layout.packet.planes[*carried_plane as usize];
                            let entries_per_field = c_plane.group / 8;
                            let field = e / entries_per_field;
                            let j = e % entries_per_field;
                            let c_bit = field * c_plane.entry_bits + j;
                            let cb = packet_planes[*carried_plane as usize][(c_bit / 8) as usize];
                            b.and_u32(
                                b.shr_u32(cb, b.const_u32(c_bit % 8)),
                                b.const_u32(1),
                            )
                        }
                        _ => {
                            let src_bit = e * entry_bits + bi;
                            let src_byte = packet_planes[0][(src_bit / 8) as usize];
                            b.and_u32(
                                b.shr_u32(src_byte, b.const_u32(src_bit % 8)),
                                b.const_u32(1),
                            )
                        }
                    };
                    let dst_bit = e * bytes_per_entry * 8 + bi;
                    let dst_byte = (dst_bit / 8) as usize;
                    let placed = if dst_bit % 8 == 0 {
                        bit_val
                    } else {
                        b.shl_u32(bit_val, b.const_u32(dst_bit % 8))
                    };
                    out[dst_byte] = Some(match out[dst_byte] {
                        None => placed,
                        Some(prev) => b.or_u32(prev, placed),
                    });
                }
            }
            Ok(out
                .into_iter()
                .map(|v| v.unwrap_or_else(|| b.const_u32(0)))
                .collect())
        }
        RowPlaneContent::GridHigh { shift, bits } => {
            let entry_bits = words_info.entry_bits;
            let entries_per_packet = group / 8;
            // Carried coefficient bits (e.g. IQ1_S bit 11) live in the carried
            // packet plane, not in `packet_planes[0]` (Astra `m4nppp` #2).
            let carried_info = row_layout.planes.iter().find_map(|p| match p.content {
                RowPlaneContent::Grids {
                    grid,
                    carried: Some(cp),
                    ..
                } => Some((grid, cp)),
                _ => None,
            });
            let mut out = vec![None::<B::U32>; row_plane.bytes_per_group as usize];
            for e in 0..entries_per_packet {
                for bi in 0..*bits {
                    let entry_bit = *shift + bi;
                    let extracted = match carried_info {
                        Some((grid, carried_plane)) if entry_bit == grid.carried_bit() => {
                            let c_plane = &row_layout.packet.planes[carried_plane as usize];
                            let entries_per_field = c_plane.group / 8;
                            let field = e / entries_per_field;
                            let j = e % entries_per_field;
                            let c_bit = field * c_plane.entry_bits + j;
                            let cb = packet_planes[carried_plane as usize][(c_bit / 8) as usize];
                            b.and_u32(
                                b.shr_u32(cb, b.const_u32(c_bit % 8)),
                                b.const_u32(1),
                            )
                        }
                        _ => {
                            let src_bit = e * entry_bits + entry_bit;
                            let src_byte = packet_planes[0][(src_bit / 8) as usize];
                            b.and_u32(
                                b.shr_u32(src_byte, b.const_u32(src_bit % 8)),
                                b.const_u32(1),
                            )
                        }
                    };
                    let dst_bit = e * *bits + bi;
                    let dst_byte = (dst_bit / 8) as usize;
                    let placed = if dst_bit % 8 == 0 {
                        extracted
                    } else {
                        b.shl_u32(extracted, b.const_u32(dst_bit % 8))
                    };
                    out[dst_byte] = Some(match out[dst_byte] {
                        None => placed,
                        Some(prev) => b.or_u32(prev, placed),
                    });
                }
            }
            Ok(out
                .into_iter()
                .map(|v| v.unwrap_or_else(|| b.const_u32(0)))
                .collect())
        }
        RowPlaneContent::Records {
            grid,
            carried,
            entry_bits,
            factors,
            ..
        } => {
            let entries_per_packet = group / 8;
            let mut out = packet_planes[0].clone();
            if let Some(carried_plane) = carried {
                let c_plane = &row_layout.packet.planes[*carried_plane as usize];
                let entries_per_field = c_plane.group / 8;
                let carried_bit = grid.carried_bit();
                for e in 0..entries_per_packet {
                    let field = e / entries_per_field;
                    let j = e % entries_per_field;
                    let c_bit = field * c_plane.entry_bits + j;
                    let cb = packet_planes[*carried_plane as usize][(c_bit / 8) as usize];
                    let bit_val = b.and_u32(
                        b.shr_u32(cb, b.const_u32(c_bit % 8)),
                        b.const_u32(1),
                    );
                    let dst_bit = e * *entry_bits + carried_bit;
                    let dst_byte = (dst_bit / 8) as usize;
                    let dst_off = dst_bit % 8;
                    let clear_mask = (!(1u32 << dst_off)) & 0xFF;
                    let cleared = b.and_u32(out[dst_byte], b.const_u32(clear_mask));
                    let placed = if dst_off == 0 {
                        bit_val
                    } else {
                        b.shl_u32(bit_val, b.const_u32(dst_off))
                    };
                    out[dst_byte] = b.or_u32(cleared, placed);
                }
            }
            for &p in factors {
                out.extend_from_slice(&packet_planes[p as usize]);
            }
            Ok(out)
        }
    }
}

/// Store a contiguous slice of bytes to `base + start_off` (64-bit safe),
/// coalescing into `st_global_u32` when `aligned_u32` is true and `bytes.len()`
/// is a multiple of 4.
pub(super) fn store_byte_slice<B: SimtBuilder>(
    b: &B,
    base: B::U64,
    start_off: SimtVal64<B>,
    bytes: &[B::U32],
    aligned_u32: bool,
) {
    let (base, start_off) = rebase_global_u64(b, base, start_off);
    if aligned_u32 && bytes.len() % 4 == 0 {
        for (wi, chunk) in bytes.chunks_exact(4).enumerate() {
            let b0 = chunk[0];
            let b1 = b.shl_u32(chunk[1], b.const_u32(8));
            let b2 = b.shl_u32(chunk[2], b.const_u32(16));
            let b3 = b.shl_u32(chunk[3], b.const_u32(24));
            let word = b.or_u32(b.or_u32(b0, b1), b.or_u32(b2, b3));
            let off = if wi == 0 {
                start_off
            } else {
                b.add_u32(start_off, b.const_u32((wi * 4) as u32))
            };
            b.st_global_u32(base, off, word);
        }
    } else {
        for (i, &val) in bytes.iter().enumerate() {
            let off = if i == 0 {
                start_off
            } else {
                b.add_u32(start_off, b.const_u32(i as u32))
            };
            b.st_global_u8(base, off, val);
        }
    }
}

pub(super) fn store_zero_slice<B: SimtBuilder>(
    b: &B,
    base: B::U64,
    start_off: SimtVal64<B>,
    len: usize,
    aligned_u32: bool,
) {
    let (base, start_off) = rebase_global_u64(b, base, start_off);
    let zero = b.const_u32(0);
    if aligned_u32 && len % 4 == 0 {
        for wi in 0..(len / 4) {
            let off = if wi == 0 {
                start_off
            } else {
                b.add_u32(start_off, b.const_u32((wi * 4) as u32))
            };
            b.st_global_u32(base, off, zero);
        }
    } else {
        for i in 0..len {
            let off = if i == 0 {
                start_off
            } else {
                b.add_u32(start_off, b.const_u32(i as u32))
            };
            b.st_global_u8(base, off, zero);
        }
    }
}

pub(super) fn eval_sym_expr_simt64<B: SimtBuilder>(
    b: &B,
    expr: &SymExpr,
    env: &LowerEnv<'_, B>,
) -> Result<SimtVal64<B>, String> {
    if let SymExpr::Const(v) = expr {
        let u = u64::try_from(*v).map_err(|_| format!("negative symbolic extent {v}"))?;
        Ok(SimtVal64::Const(u))
    } else {
        Ok(SimtVal64::U32(eval_sym_expr_u32(b, expr, env)?))
    }
}

pub(super) fn eval_repack_batch_linear<B: SimtBuilder>(
    b: &B,
    indices: &[PureExpr],
    exts: &[SymExpr],
    env: &LowerEnv<'_, B>,
) -> Result<SimtVal64<B>, String> {
    if indices.is_empty() {
        Ok(SimtVal64::Const(0))
    } else {
        let mut acc = SimtVal64::U32(eval_pure_expr_u32(b, &indices[0], env)?);
        for (i, idx_expr) in indices.iter().enumerate().skip(1) {
            let ext_i = eval_sym_expr_simt64(b, &exts[i], env)?;
            let idx_i = SimtVal64::U32(eval_pure_expr_u32(b, idx_expr, env)?);
            acc = add_simt64(b, mul_simt64(b, acc, ext_i)?, idx_i)?;
        }
        Ok(acc)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_repack_matrix_base<B: SimtBuilder>(
    b: &B,
    tid: TensorId,
    base: B::U64,
    batch_indices: &[PureExpr],
    batch_linear: SimtVal64<B>,
    batch_stride_bytes: SimtVal64<B>,
    byte_offset: Option<&PureExpr>,
    env: &LowerEnv<'_, B>,
) -> Result<B::U64, String> {
    let matrix_base = if env.ctx.abi.record_port_tensors.contains(&tid) && !batch_indices.is_empty() {
        let ptr = load_table_entry_u64(b, base, batch_linear.low_u32(b));
        b.mark_ptr_system_coherent(ptr);
        ptr
    } else if batch_indices.is_empty() {
        base
    } else {
        let delta = mul_simt64(b, batch_linear, batch_stride_bytes)?;
        b.add_base_u64(base, delta.into_u64(b))
    };
    if let Some(off_expr) = byte_offset {
        let off_u64 = eval_pure_expr_u64(b, off_expr, env)?;
        Ok(b.add_base_u64(matrix_base, off_u64))
    } else {
        Ok(matrix_base)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn lower_repack_identity<B: SimtBuilder>(
    b: &B,
    repr: seismic_lang::ids::RepresentationId,
    src: TensorId,
    dst: TensorId,
    src_batch_indices: &[PureExpr],
    src_byte_offset: Option<&PureExpr>,
    dst_batch_indices: &[PureExpr],
    row_unit_expr: Option<&PureExpr>,
    k_unit_expr: &PureExpr,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let info = representation_info(repr);
    let src_extents = env
        .ctx
        .abi.tensor_extents
        .get(&src)
        .or_else(|| env.ctx.abi.tensor_extents.get(&dst))
        .ok_or_else(|| format!("Stmt::Repack(Identity) missing tensor extents for {src:?}/{dst:?}"))?;
    let dst_extents = env.ctx.abi.tensor_extents.get(&dst).unwrap_or(src_extents);
    let src_rank = src_extents.len();
    let dst_rank = dst_extents.len();
    if src_rank == 0 || dst_rank == 0 {
        return Err("Stmt::Repack(Identity) requires rank >= 1".into());
    }

    let src_k_val64 = eval_sym_expr_simt64(b, &src_extents[src_rank - 1], env)?;
    let src_n_val64 = if src_rank >= 2 {
        eval_sym_expr_simt64(b, &src_extents[src_rank - 2], env)?
    } else {
        SimtVal64::Const(1)
    };
    let dst_k_val64 = eval_sym_expr_simt64(b, &dst_extents[dst_rank - 1], env)?;
    let dst_n_val64 = if dst_rank >= 2 {
        eval_sym_expr_simt64(b, &dst_extents[dst_rank - 2], env)?
    } else {
        SimtVal64::Const(1)
    };
    let src_batch_linear = eval_repack_batch_linear(b, src_batch_indices, src_extents, env)?;
    let dst_batch_linear = eval_repack_batch_linear(b, dst_batch_indices, dst_extents, env)?;
    let row_unit = match row_unit_expr {
        Some(expr) => SimtVal64::U32(eval_pure_expr_u32(b, expr, env)?),
        None => SimtVal64::Const(0),
    };
    let k_unit = SimtVal64::U32(eval_pure_expr_u32(b, k_unit_expr, env)?);

    let src_base = env.buf_base(b, src)?;
    let dst_base = env.buf_base(b, dst)?;

    let base_plan = PhysicalAddressPlan::from_representation_kind(&info.kind)?;
    let src_plan = match src_k_val64 {
        SimtVal64::Const(k) => base_plan.clone().simplify_for_const_k(k),
        _ => base_plan.clone(),
    };
    let dst_plan = match dst_k_val64 {
        SimtVal64::Const(k) => base_plan.simplify_for_const_k(k),
        _ => base_plan,
    };
    let src_view = src_plan.bind(BoundViewOrigin::Contiguous { byte_offset: 0 })?;
    let dst_view = dst_plan.bind(BoundViewOrigin::Contiguous { byte_offset: 0 })?;
    let src_dim_env = SimtAddrEnv::new()
        .with_k(src_k_val64)
        .with_n(src_n_val64)
        .with_row(row_unit)
        .with_k_group(k_unit);
    let dst_dim_env = SimtAddrEnv::new()
        .with_k(dst_k_val64)
        .with_n(dst_n_val64)
        .with_row(row_unit)
        .with_k_group(k_unit);

    let src_batch_stride_expr = if row_unit_expr.is_none() {
        src_view.row_stride_bytes(AddrExpr64::param(AddrParam::K))
    } else {
        src_view.batch_stride_bytes(
            AddrExpr64::param(AddrParam::N),
            AddrExpr64::param(AddrParam::K),
        )
    };
    let dst_batch_stride_expr = if row_unit_expr.is_none() {
        dst_view.row_stride_bytes(AddrExpr64::param(AddrParam::K))
    } else {
        dst_view.batch_stride_bytes(
            AddrExpr64::param(AddrParam::N),
            AddrExpr64::param(AddrParam::K),
        )
    };
    let src_batch_stride_bytes = eval_addr_expr64(b, &src_batch_stride_expr, &src_dim_env)?;
    let dst_batch_stride_bytes = eval_addr_expr64(b, &dst_batch_stride_expr, &dst_dim_env)?;
    let src_matrix_base = resolve_repack_matrix_base(
        b,
        src,
        src_base,
        src_batch_indices,
        src_batch_linear,
        src_batch_stride_bytes,
        src_byte_offset,
        env,
    )?;
    let dst_matrix_base = resolve_repack_matrix_base(
        b,
        dst,
        dst_base,
        dst_batch_indices,
        dst_batch_linear,
        dst_batch_stride_bytes,
        None,
        env,
    )?;

    let src_align = src_byte_offset_alignment(src_byte_offset);
    match &info.kind {
        RepresentationKind::PackedRows(_) => {
            if src_extents[src_rank - 1].simplify() != dst_extents[dst_rank - 1].simplify() {
                return Err(format!(
                    "Stmt::Repack(Identity) on PackedRows '{}' requires matching K extents (src {:?} != dst {:?}); plane offsets depend on K",
                    info.name,
                    src_extents[src_rank - 1],
                    dst_extents[dst_rank - 1],
                ));
            }
            let src_row_stride_expr = src_view.row_stride_bytes(AddrExpr64::param(AddrParam::K));
            let src_row_byte_off_expr = AddrExpr64::param(AddrParam::Row)
                .mul(src_row_stride_expr)
                .add(AddrExpr64::param(AddrParam::KGroup).mul_const(16))
                .simplify();
            let dst_row_stride_expr = dst_view.row_stride_bytes(AddrExpr64::param(AddrParam::K));
            let dst_row_byte_off_expr = AddrExpr64::param(AddrParam::Row)
                .mul(dst_row_stride_expr)
                .add(AddrExpr64::param(AddrParam::KGroup).mul_const(16))
                .simplify();
            let src_unit_off64 = eval_addr_expr64(b, &src_row_byte_off_expr, &src_dim_env)?;
            let dst_unit_off64 = eval_addr_expr64(b, &dst_row_byte_off_expr, &dst_dim_env)?;
            let (s_base, s_off) = rebase_global_u64(b, src_matrix_base, src_unit_off64);
            let (d_base, d_off) = rebase_global_u64(b, dst_matrix_base, dst_unit_off64);
            copy_packet_bytes(b, s_base, s_off, d_base, d_off, 16, src_align);
            Ok(())
        }
        RepresentationKind::Packed(packet_layout) => {
            let src_pkt_addr = src_view.resolve_tile_and_lane(
                AddrExpr64::Const(0),
                AddrExpr64::param(AddrParam::Row),
                AddrExpr64::param(AddrParam::KGroup),
                0,
            )?;
            let dst_pkt_addr = dst_view.resolve_tile_and_lane(
                AddrExpr64::Const(0),
                AddrExpr64::param(AddrParam::Row),
                AddrExpr64::param(AddrParam::KGroup),
                0,
            )?;
            let src_pkt_off64 = eval_addr_expr64(b, &src_pkt_addr.byte_offset, &src_dim_env)?;
            let dst_pkt_off64 = eval_addr_expr64(b, &dst_pkt_addr.byte_offset, &dst_dim_env)?;
            let (s_base, s_off) = rebase_global_u64(b, src_matrix_base, src_pkt_off64);
            let (d_base, d_off) = rebase_global_u64(b, dst_matrix_base, dst_pkt_off64);
            copy_packet_bytes(
                b,
                s_base,
                s_off,
                d_base,
                d_off,
                packet_layout.packet_size,
                packet_layout.packet_alignment.min(src_align),
            );
            Ok(())
        }
        RepresentationKind::External(ext_layout) if ext_layout.planes.is_none() => {
            let src_pkt_addr = src_view.resolve_tile_and_lane(
                AddrExpr64::Const(0),
                AddrExpr64::param(AddrParam::Row),
                AddrExpr64::param(AddrParam::KGroup),
                0,
            )?;
            let dst_pkt_addr = dst_view.resolve_tile_and_lane(
                AddrExpr64::Const(0),
                AddrExpr64::param(AddrParam::Row),
                AddrExpr64::param(AddrParam::KGroup),
                0,
            )?;
            let src_pkt_off64 = eval_addr_expr64(b, &src_pkt_addr.byte_offset, &src_dim_env)?;
            let dst_pkt_off64 = eval_addr_expr64(b, &dst_pkt_addr.byte_offset, &dst_dim_env)?;
            let (s_base, s_off) = rebase_global_u64(b, src_matrix_base, src_pkt_off64);
            let (d_base, d_off) = rebase_global_u64(b, dst_matrix_base, dst_pkt_off64);
            copy_packet_bytes(
                b,
                s_base,
                s_off,
                d_base,
                d_off,
                ext_layout.packet_size,
                ext_layout.packet_alignment.min(src_align),
            );
            Ok(())
        }
        RepresentationKind::External(_) => Err(format!(
            "Stmt::Repack(Identity) does not support two-plane External GridPlanes representation '{}'",
            info.name
        )),
        RepresentationKind::Dense(dt) => Err(format!(
            "Stmt::Repack(Identity) does not accept dense representation '{}' ({dt:?})",
            info.name
        )),
    }
}

pub(super) fn copy_packet_bytes<B: SimtBuilder>(
    b: &B,
    s_base: B::U64,
    s_off: B::U32,
    d_base: B::U64,
    d_off: B::U32,
    packet_size: u32,
    packet_alignment: u32,
) {
    if packet_alignment >= 4 && packet_size % 4 == 0 {
        for wi in 0..(packet_size / 4) {
            let so = if wi == 0 {
                s_off
            } else {
                b.add_u32(s_off, b.const_u32(wi * 4))
            };
            let doff = if wi == 0 {
                d_off
            } else {
                b.add_u32(d_off, b.const_u32(wi * 4))
            };
            let word = b.ld_global_u32(s_base, so, false);
            b.st_global_u32(d_base, doff, word);
        }
    } else {
        for bi in 0..packet_size {
            let so = if bi == 0 {
                s_off
            } else {
                b.add_u32(s_off, b.const_u32(bi))
            };
            let doff = if bi == 0 {
                d_off
            } else {
                b.add_u32(d_off, b.const_u32(bi))
            };
            let byte = b.ld_global_u8(s_base, so);
            b.st_global_u8(d_base, doff, byte);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn lower_repack_stmt<B: SimtBuilder>(
    b: &B,
    op: seismic_loop_ir::RepackOp,
    src: TensorId,
    dst: TensorId,
    src_batch_indices: &[PureExpr],
    src_byte_offset: Option<&PureExpr>,
    dst_batch_indices: &[PureExpr],
    row_unit_expr: Option<&PureExpr>,
    k_unit_expr: &PureExpr,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let conversion_id = match op {
        seismic_loop_ir::RepackOp::Identity(repr) => {
            return lower_repack_identity(
                b,
                repr,
                src,
                dst,
                src_batch_indices,
                src_byte_offset,
                dst_batch_indices,
                row_unit_expr,
                k_unit_expr,
                env,
            );
        }
        seismic_loop_ir::RepackOp::Convert(id) => id,
    };
    use seismic_lang::registry::ConversionLayout;

    let info = seismic_lang::registry::representation_conversion_info(conversion_id);
    let geom = seismic_loop_ir::repack_unit_geometry(conversion_id);

    let src_extents = env
        .ctx
        .abi.tensor_extents
        .get(&src)
        .or_else(|| env.ctx.abi.tensor_extents.get(&dst))
        .ok_or_else(|| format!("Stmt::Repack missing tensor extents for {src:?}/{dst:?}"))?;
    let dst_extents = env.ctx.abi.tensor_extents.get(&dst).unwrap_or(src_extents);
    let src_rank = src_extents.len();
    if src_rank == 0 {
        return Err("Stmt::Repack requires rank >= 1".into());
    }

    let k_val64 = eval_sym_expr_simt64(b, &src_extents[src_rank - 1], env)?;
    let n_val64 = if src_rank >= 2 {
        eval_sym_expr_simt64(b, &src_extents[src_rank - 2], env)?
    } else {
        SimtVal64::Const(1)
    };
    let n_rows = n_val64.low_u32(b);
    let nk_env = SimtAddrEnv::new().with_n(n_val64).with_k(k_val64);

    let src_plan = PhysicalAddressPlan::from_representation_kind(&RepresentationKind::External(
        info.source_layout.clone(),
    ))?;
    let src_plan = match k_val64 {
        SimtVal64::Const(k) => src_plan.simplify_for_const_k(k),
        _ => src_plan,
    };
    let src_view = src_plan.bind(BoundViewOrigin::Contiguous { byte_offset: 0 })?;
    let packets_per_row = eval_addr_expr64(
        b,
        &src_view.plan().row_groups(AddrExpr64::param(AddrParam::K)),
        &nk_env,
    )?
    .low_u32(b);

    let src_batch_linear = eval_repack_batch_linear(b, src_batch_indices, src_extents, env)?;
    let dst_batch_linear = eval_repack_batch_linear(b, dst_batch_indices, dst_extents, env)?;

    // Source matrix base address (strictly 64-bit, honoring `records (...)` record ports).
    let src_base = env.buf_base(b, src)?;
    let src_matrix_bytes = eval_addr_expr64(
        b,
        &src_view.batch_stride_bytes(
            AddrExpr64::param(AddrParam::N),
            AddrExpr64::param(AddrParam::K),
        ),
        &nk_env,
    )?;
    let src_matrix_base = resolve_repack_matrix_base(
        b,
        src,
        src_base,
        src_batch_indices,
        src_batch_linear,
        src_matrix_bytes,
        src_byte_offset,
        env,
    )?;

    let src_align = src_byte_offset_alignment(src_byte_offset);
    let row_unit = match row_unit_expr {
        Some(expr) => eval_pure_expr_u32(b, expr, env)?,
        None => b.const_u32(0),
    };
    let k_unit = eval_pure_expr_u32(b, k_unit_expr, env)?;

    match info.destination_layout {
        ConversionLayout::Packet(packet_layout) => {
            let dst_plan =
                PhysicalAddressPlan::from_representation_kind(&RepresentationKind::Packed(
                    packet_layout.clone(),
                ))?;
            let dst_plan = match k_val64 {
                SimtVal64::Const(k) => dst_plan.simplify_for_const_k(k),
                _ => dst_plan,
            };
            let dst_view = dst_plan.bind(BoundViewOrigin::Contiguous { byte_offset: 0 })?;
            let dst_base = env.buf_base(b, dst)?;
            let dst_matrix_bytes = eval_addr_expr64(
                b,
                &dst_view.batch_stride_bytes(
                    AddrExpr64::param(AddrParam::N),
                    AddrExpr64::param(AddrParam::K),
                ),
                &nk_env,
            )?;
            let dst_matrix_base = resolve_repack_matrix_base(
                b,
                dst,
                dst_base,
                dst_batch_indices,
                dst_batch_linear,
                dst_matrix_bytes,
                None,
                env,
            )?;
            let mut reader = SourcePacketReader::new(
                b,
                src_matrix_base,
                &src_view,
                info.source_layout,
                n_val64,
                k_val64,
                row_unit,
                k_unit,
                src_align,
            )?;
            let planes = eval_packet_form_planes(b, info, &mut reader)?;
            let dst_pkt_addr = dst_view.resolve_tile_and_lane(
                AddrExpr64::Const(0),
                AddrExpr64::param(AddrParam::Row),
                AddrExpr64::param(AddrParam::KGroup),
                0,
            )?;
            let dst_pkt_off64 = eval_addr_expr64(
                b,
                &dst_pkt_addr.byte_offset,
                &SimtAddrEnv::new()
                    .with_k(k_val64)
                    .with_row(SimtVal64::U32(row_unit))
                    .with_k_group(SimtVal64::U32(k_unit)),
            )?;
            let dst_pkt_base = b.add_base_u64(dst_matrix_base, dst_pkt_off64.into_u64(b));
            for (plane_info, plane_bytes) in packet_layout.planes.iter().zip(&planes) {
                store_byte_slice(
                    b,
                    dst_pkt_base,
                    SimtVal64::Const(u64::from(plane_info.offset)),
                    plane_bytes,
                    plane_info.offset % 4 == 0,
                );
            }
            Ok(())
        }
        ConversionLayout::Rows(row_layout) => {
            let dst_plan = PhysicalAddressPlan::from_representation_kind(
                &RepresentationKind::PackedRows(row_layout.clone()),
            )?;
            let dst_plan = match k_val64 {
                SimtVal64::Const(k) => dst_plan.simplify_for_const_k(k),
                _ => dst_plan,
            };
            let dst_view = dst_plan.bind(BoundViewOrigin::Contiguous { byte_offset: 0 })?;
            let tile_rows = dst_view.plan().tile_rows();
            let num_planes = row_layout.planes.len();
            let row_groups = eval_addr_expr64(
                b,
                &dst_view.plan().row_groups(AddrExpr64::param(AddrParam::K)),
                &nk_env,
            )?
            .low_u32(b);
            let stride64 = eval_addr_expr64(
                b,
                &dst_view.row_stride_bytes(AddrExpr64::param(AddrParam::K)),
                &nk_env,
            )?;
            let tile_stride64 = eval_addr_expr64(
                b,
                &dst_view
                    .plan()
                    .tile_stride_bytes(AddrExpr64::param(AddrParam::K)),
                &nk_env,
            )?;
            let mut offsets64 = Vec::with_capacity(num_planes);
            let mut bytes_per_row64 = Vec::with_capacity(num_planes);
            for p_idx in 0..num_planes {
                offsets64.push(eval_addr_expr64(
                    b,
                    &dst_view
                        .plan()
                        .plane_byte_offset(AddrExpr64::param(AddrParam::K), p_idx)?,
                    &nk_env,
                )?);
                bytes_per_row64.push(eval_addr_expr64(
                    b,
                    &dst_view
                        .plan()
                        .plane_byte_len(AddrExpr64::param(AddrParam::K), p_idx)?,
                    &nk_env,
                )?);
            }

            // Destination matrix base address (strictly 64-bit, honoring `records (...)` record ports).
            let dst_base = env.buf_base(b, dst)?;
            let dst_matrix_bytes = eval_addr_expr64(
                b,
                &dst_view.batch_stride_bytes(
                    AddrExpr64::param(AddrParam::N),
                    AddrExpr64::param(AddrParam::K),
                ),
                &nk_env,
            )?;
            let dst_matrix_base = resolve_repack_matrix_base(
                b,
                dst,
                dst_base,
                dst_batch_indices,
                dst_batch_linear,
                dst_matrix_bytes,
                None,
                env,
            )?;

            match row_layout.layout {
                Layout::Rows16 | Layout::Rows32 => {
                    let stored_row = row_unit;
                    let row_env = SimtAddrEnv::new().with_row(SimtVal64::U32(stored_row));
                    let tile_idx = eval_addr_expr64(
                        b,
                        &AddrExpr64::param(AddrParam::Row).div_const(tile_rows),
                        &row_env,
                    )?;
                    let r_in_tile = eval_addr_expr64(
                        b,
                        &AddrExpr64::param(AddrParam::Row).rem_const(tile_rows),
                        &row_env,
                    )?
                    .low_u32(b);
                    let tile_base = b.add_base_u64(
                        dst_matrix_base,
                        mul_simt64(b, tile_idx, tile_stride64)?.into_u64(b),
                    );

                    // Zero inter-plane and trailing alignment padding bytes once per row (k_unit == 0).
                    let is_first_k = b.cmp_u32(SimtCmp::Eq, k_unit, b.const_u32(0));
                    b.if_else(
                        is_first_k,
                        |b| {
                            for p_idx in 0..num_planes {
                                let plane_end =
                                    add_simt64(b, offsets64[p_idx], bytes_per_row64[p_idx])?;
                                let next_off = if p_idx + 1 < num_planes {
                                    offsets64[p_idx + 1]
                                } else {
                                    stride64
                                };
                                let pad_per_row = b.cvt_u64_to_u32(sub_u64_exact(
                                    b,
                                    next_off.into_u64(b),
                                    plane_end.into_u64(b),
                                ));
                                let has_pad = b.cmp_u32(SimtCmp::Ne, pad_per_row, b.const_u32(0));
                                b.if_else(
                                    has_pad,
                                    |b| {
                                        let pad_base64 = add_simt64(
                                            b,
                                            mul_simt64(b, plane_end, SimtVal64::Const(tile_rows))?,
                                            mul_simt64(
                                                b,
                                                SimtVal64::U32(r_in_tile),
                                                SimtVal64::U32(pad_per_row),
                                            )?,
                                        )?;
                                        let (p_base, p_off) =
                                            rebase_global_u64(b, tile_base, pad_base64);
                                        b.for_loop_u32(
                                            b.const_u32(0),
                                            pad_per_row,
                                            b.const_u32(1),
                                            None,
                                            |b, j| {
                                                b.st_global_u8(
                                                    p_base,
                                                    b.add_u32(p_off, j),
                                                    b.const_u32(0),
                                                );
                                                Ok(())
                                            },
                                        )
                                    },
                                    |_| Ok(()),
                                )?;
                            }
                            Ok(())
                        },
                        |_| Ok(()),
                    )?;

                    for pkt_local in 0..geom.k_unit_packets as u32 {
                        let packet = if geom.k_unit_packets == 1 {
                            k_unit
                        } else {
                            b.add_u32(
                                b.mul_u32(k_unit, b.const_u32(geom.k_unit_packets as u32)),
                                b.const_u32(pkt_local),
                            )
                        };
                        let emit_pkt = |b: &B| -> Result<(), String> {
                            let row_ok = b.cmp_u32(SimtCmp::Lt, stored_row, n_rows);
                            let pkt_ok = b.cmp_u32(SimtCmp::Lt, packet, packets_per_row);
                            let in_bounds = b.and_pred(row_ok, pkt_ok);
                            b.if_else(
                                in_bounds,
                                |b| {
                                    let mut reader = SourcePacketReader::new(
                                        b,
                                        src_matrix_base,
                                        &src_view,
                                        info.source_layout,
                                        n_val64,
                                        k_val64,
                                        stored_row,
                                        packet,
                                        src_align,
                                    )?;
                                    let packet_planes =
                                        eval_packet_form_planes(b, info, &mut reader)?;
                                    for (p_idx, row_plane) in row_layout.planes.iter().enumerate() {
                                        let plane_data = extract_row_plane_packet_bytes(
                                            b,
                                            row_layout,
                                            p_idx,
                                            &packet_planes,
                                        )?;
                                        store_rows16_or_rows32_plane(
                                            b,
                                            row_layout,
                                            &dst_view,
                                            p_idx,
                                            row_plane,
                                            tile_base,
                                            k_val64,
                                            r_in_tile,
                                            packet,
                                            Some(&plane_data),
                                        )?;
                                    }
                                    Ok(())
                                },
                                |b| {
                                    for (p_idx, row_plane) in row_layout.planes.iter().enumerate() {
                                        store_rows16_or_rows32_plane(
                                            b,
                                            row_layout,
                                            &dst_view,
                                            p_idx,
                                            row_plane,
                                            tile_base,
                                            k_val64,
                                            r_in_tile,
                                            packet,
                                            None,
                                        )?;
                                    }
                                    Ok(())
                                },
                            )
                        };
                        if geom.k_unit_packets > 1 {
                            let in_rg = b.cmp_u32(SimtCmp::Lt, packet, row_groups);
                            b.if_else(in_rg, emit_pkt, |_| Ok(()))?;
                        } else {
                            emit_pkt(b)?;
                        }
                    }
                    Ok(())
                }
                Layout::Mma16 => {
                    let tile_idx = row_unit;
                    let tile_base = b.add_base_u64(
                        dst_matrix_base,
                        mul_simt64(b, SimtVal64::U32(tile_idx), tile_stride64)?.into_u64(b),
                    );

                    // Zero alignment padding tails once per tile (k_unit == 0).
                    let is_first_k = b.cmp_u32(SimtCmp::Eq, k_unit, b.const_u32(0));
                    b.if_else(
                        is_first_k,
                        |b| {
                            for p_idx in 0..num_planes {
                                let plane_end =
                                    add_simt64(b, offsets64[p_idx], bytes_per_row64[p_idx])?;
                                let next_off = if p_idx + 1 < num_planes {
                                    offsets64[p_idx + 1]
                                } else {
                                    stride64
                                };
                                let pad_per_row = b.cvt_u64_to_u32(sub_u64_exact(
                                    b,
                                    next_off.into_u64(b),
                                    plane_end.into_u64(b),
                                ));
                                let pad_bytes =
                                    b.mul_u32(pad_per_row, b.const_u32(tile_rows as u32));
                                let has_pad = b.cmp_u32(SimtCmp::Ne, pad_bytes, b.const_u32(0));
                                b.if_else(
                                    has_pad,
                                    |b| {
                                        let pad_base64 =
                                            mul_simt64(b, plane_end, SimtVal64::Const(tile_rows))?;
                                        let (p_base, p_off) =
                                            rebase_global_u64(b, tile_base, pad_base64);
                                        b.for_loop_u32(
                                            b.const_u32(0),
                                            pad_bytes,
                                            b.const_u32(1),
                                            None,
                                            |b, j| {
                                                b.st_global_u8(
                                                    p_base,
                                                    b.add_u32(p_off, j),
                                                    b.const_u32(0),
                                                );
                                                Ok(())
                                            },
                                        )
                                    },
                                    |_| Ok(()),
                                )?;
                            }
                            Ok(())
                        },
                        |_| Ok(()),
                    )?;

                    // Convert each `k_unit` across the 16-row tile.
                    // Process row pairs `(g, g + 8)` together so standard `mma16` code planes
                    // (which interleave row `g` and row `g + 8` into the same lane's step word)
                    // assemble each lane's bytes in registers with zero RMW.
                    for pkt_local in 0..geom.k_unit_packets as u32 {
                        let packet = if geom.k_unit_packets == 1 {
                            k_unit
                        } else {
                            b.add_u32(
                                b.mul_u32(k_unit, b.const_u32(geom.k_unit_packets as u32)),
                                b.const_u32(pkt_local),
                            )
                        };
                        let pkt_ok = b.cmp_u32(SimtCmp::Lt, packet, packets_per_row);
                        let row_base = b.mul_u32(tile_idx, b.const_u32(tile_rows as u32));
                        b.for_loop_u32(
                            b.const_u32(0),
                            b.const_u32(8),
                            b.const_u32(1),
                            None,
                            |b, g| {
                                let g_hi = b.add_u32(g, b.const_u32(8));
                                let row_lo = b.add_u32(row_base, g);
                                let row_hi = b.add_u32(row_base, g_hi);
                                let lo_ok =
                                    b.and_pred(b.cmp_u32(SimtCmp::Lt, row_lo, n_rows), pkt_ok);
                                let hi_ok =
                                    b.and_pred(b.cmp_u32(SimtCmp::Lt, row_hi, n_rows), pkt_ok);
                                let g_env = SimtAddrEnv::new()
                                    .with_k(k_val64)
                                    .with_k_group(SimtVal64::U32(packet))
                                    .with_row(SimtVal64::U32(g));

                                // Allocate mutable byte slots for each row plane for `r = g` and `r = g + 8`,
                                // initialized to 0 and populated only when in-bounds (zero OOB reads).
                                let lo_planes: Vec<Vec<B::U32>> = row_layout
                                    .planes
                                    .iter()
                                    .map(|rp| {
                                        (0..rp.bytes_per_group)
                                            .map(|_| b.alloc_u32(b.const_u32(0)))
                                            .collect()
                                    })
                                    .collect();
                                let hi_planes: Vec<Vec<B::U32>> = row_layout
                                    .planes
                                    .iter()
                                    .map(|rp| {
                                        (0..rp.bytes_per_group)
                                            .map(|_| b.alloc_u32(b.const_u32(0)))
                                            .collect()
                                    })
                                    .collect();

                                b.if_else(
                                    lo_ok,
                                    |b| {
                                        let mut reader = SourcePacketReader::new(
                                            b,
                                            src_matrix_base,
                                            &src_view,
                                            info.source_layout,
                                            n_val64,
                                            k_val64,
                                            row_lo,
                                            packet,
                                            src_align,
                                        )?;
                                        let packet_planes =
                                            eval_packet_form_planes(b, info, &mut reader)?;
                                        for p_idx in 0..num_planes {
                                            let data = extract_row_plane_packet_bytes(
                                                b,
                                                row_layout,
                                                p_idx,
                                                &packet_planes,
                                            )?;
                                            for (slot, val) in lo_planes[p_idx].iter().zip(data) {
                                                b.assign_u32(*slot, val);
                                            }
                                        }
                                        Ok(())
                                    },
                                    |_| Ok(()),
                                )?;
                                b.if_else(
                                    hi_ok,
                                    |b| {
                                        let mut reader = SourcePacketReader::new(
                                            b,
                                            src_matrix_base,
                                            &src_view,
                                            info.source_layout,
                                            n_val64,
                                            k_val64,
                                            row_hi,
                                            packet,
                                            src_align,
                                        )?;
                                        let packet_planes =
                                            eval_packet_form_planes(b, info, &mut reader)?;
                                        for p_idx in 0..num_planes {
                                            let data = extract_row_plane_packet_bytes(
                                                b,
                                                row_layout,
                                                p_idx,
                                                &packet_planes,
                                            )?;
                                            for (slot, val) in hi_planes[p_idx].iter().zip(data) {
                                                b.assign_u32(*slot, val);
                                            }
                                        }
                                        Ok(())
                                    },
                                    |_| Ok(()),
                                )?;

                                for (p_idx, row_plane) in row_layout.planes.iter().enumerate() {
                                    match &row_plane.content {
                                        RowPlaneContent::Codes { bits, .. }
                                            if row_layout.fp4_mma && *bits == 4 =>
                                        {
                                            store_mma16_fp4_codes(
                                                b,
                                                row_layout,
                                                &dst_view,
                                                p_idx,
                                                tile_base,
                                                0,
                                                &g_env,
                                                Some(&lo_planes[p_idx]),
                                            )?;
                                            store_mma16_fp4_codes(
                                                b,
                                                row_layout,
                                                &dst_view,
                                                p_idx,
                                                tile_base,
                                                1,
                                                &g_env,
                                                Some(&hi_planes[p_idx]),
                                            )?;
                                        }
                                        RowPlaneContent::Codes { bits, .. } => {
                                            store_mma16_standard_codes(
                                                b,
                                                row_layout,
                                                &dst_view,
                                                p_idx,
                                                *bits,
                                                tile_base,
                                                &g_env,
                                                &lo_planes[p_idx],
                                                &hi_planes[p_idx],
                                            )?;
                                        }
                                        RowPlaneContent::Records {
                                            group: record_group,
                                            entry_bits,
                                            ..
                                        } => {
                                            store_mma16_records(
                                                b,
                                                row_layout,
                                                row_plane,
                                                *record_group,
                                                *entry_bits,
                                                tile_base,
                                                packet,
                                                row_groups,
                                                g,
                                                &lo_planes[p_idx],
                                                &hi_planes[p_idx],
                                            )?;
                                        }
                                        RowPlaneContent::Grids { bits, .. }
                                        | RowPlaneContent::GridHigh { bits, .. } => {
                                            let is_grids = matches!(
                                                row_plane.content,
                                                RowPlaneContent::Grids { .. }
                                            );
                                            let kb_row_bytes = if is_grids {
                                                (*bits as usize) * 8
                                            } else {
                                                *bits as usize
                                            };
                                            let kblocks_per_pkt =
                                                (row_layout.packet.group / 64) as usize;
                                            let plane_tile_off = mul_simt64(
                                                b,
                                                offsets64[p_idx],
                                                SimtVal64::Const(tile_rows),
                                            )?;
                                            for (r_val, data) in
                                                [(g, &lo_planes[p_idx]), (g_hi, &hi_planes[p_idx])]
                                            {
                                                for kb_local in 0..kblocks_per_pkt {
                                                    let kb = if kblocks_per_pkt == 1 {
                                                        SimtVal64::U32(packet)
                                                    } else {
                                                        add_simt64(
                                                            b,
                                                            mul_simt64(
                                                                b,
                                                                SimtVal64::U32(packet),
                                                                SimtVal64::Const(
                                                                    kblocks_per_pkt as u64,
                                                                ),
                                                            )?,
                                                            SimtVal64::Const(kb_local as u64),
                                                        )?
                                                    };
                                                    let slot = add_simt64(
                                                        b,
                                                        mul_simt64(
                                                            b,
                                                            kb,
                                                            SimtVal64::Const(tile_rows),
                                                        )?,
                                                        SimtVal64::U32(r_val),
                                                    )?;
                                                    let off64 = add_simt64(
                                                        b,
                                                        plane_tile_off,
                                                        mul_simt64(
                                                            b,
                                                            slot,
                                                            SimtVal64::Const(kb_row_bytes as u64),
                                                        )?,
                                                    )?;
                                                    let slice = &data[kb_local * kb_row_bytes
                                                        ..(kb_local + 1) * kb_row_bytes];
                                                    store_byte_slice(
                                                        b,
                                                        tile_base,
                                                        off64,
                                                        slice,
                                                        kb_row_bytes % 4 == 0,
                                                    );
                                                }
                                            }
                                        }
                                        RowPlaneContent::Groups { .. }
                                        | RowPlaneContent::TileFactors { .. } => {
                                            for (r_val, data) in
                                                [(g, &lo_planes[p_idx]), (g_hi, &hi_planes[p_idx])]
                                            {
                                                let r_env = SimtAddrEnv::new()
                                                    .with_k(k_val64)
                                                    .with_k_group(SimtVal64::U32(packet))
                                                    .with_row(SimtVal64::U32(r_val));
                                                let dst_addr = dst_view.resolve_tile_and_lane(
                                                    AddrExpr64::Const(0),
                                                    AddrExpr64::param(AddrParam::Row),
                                                    AddrExpr64::param(AddrParam::KGroup),
                                                    p_idx,
                                                )?;
                                                let off64 = eval_addr_expr64(
                                                    b,
                                                    &dst_addr.byte_offset,
                                                    &r_env,
                                                )?;
                                                store_byte_slice(
                                                    b,
                                                    tile_base,
                                                    off64,
                                                    data,
                                                    row_plane.bytes_per_group % 4 == 0,
                                                );
                                            }
                                        }
                                    }
                                }
                                Ok(())
                            },
                        )?;
                    }
                    Ok(())
                }
                Layout::Rows8 => {
                    let tile_idx = row_unit;
                    let tile_base = b.add_base_u64(
                        dst_matrix_base,
                        mul_simt64(b, SimtVal64::U32(tile_idx), tile_stride64)?.into_u64(b),
                    );

                    // Zero alignment padding tails once per tile (k_unit == 0).
                    let is_first_k = b.cmp_u32(SimtCmp::Eq, k_unit, b.const_u32(0));
                    b.if_else(
                        is_first_k,
                        |b| {
                            for p_idx in 0..num_planes {
                                let plane_end =
                                    add_simt64(b, offsets64[p_idx], bytes_per_row64[p_idx])?;
                                let next_off = if p_idx + 1 < num_planes {
                                    offsets64[p_idx + 1]
                                } else {
                                    stride64
                                };
                                let pad_per_row = b.cvt_u64_to_u32(sub_u64_exact(
                                    b,
                                    next_off.into_u64(b),
                                    plane_end.into_u64(b),
                                ));
                                let pad_bytes =
                                    b.mul_u32(pad_per_row, b.const_u32(tile_rows as u32));
                                let has_pad = b.cmp_u32(SimtCmp::Ne, pad_bytes, b.const_u32(0));
                                b.if_else(
                                    has_pad,
                                    |b| {
                                        let pad_base64 =
                                            mul_simt64(b, plane_end, SimtVal64::Const(tile_rows))?;
                                        let (p_base, p_off) =
                                            rebase_global_u64(b, tile_base, pad_base64);
                                        b.for_loop_u32(
                                            b.const_u32(0),
                                            pad_bytes,
                                            b.const_u32(1),
                                            None,
                                            |b, j| {
                                                b.st_global_u8(
                                                    p_base,
                                                    b.add_u32(p_off, j),
                                                    b.const_u32(0),
                                                );
                                                Ok(())
                                            },
                                        )
                                    },
                                    |_| Ok(()),
                                )?;
                            }
                            Ok(())
                        },
                        |_| Ok(()),
                    )?;

                    let row_base = b.mul_u32(tile_idx, b.const_u32(tile_rows as u32));
                    for pkt_local in 0..geom.k_unit_packets as u32 {
                        let packet = if geom.k_unit_packets == 1 {
                            k_unit
                        } else {
                            b.add_u32(
                                b.mul_u32(k_unit, b.const_u32(geom.k_unit_packets as u32)),
                                b.const_u32(pkt_local),
                            )
                        };
                        let emit_rows8_pkt = |b: &B| -> Result<(), String> {
                            let pkt_ok = b.cmp_u32(SimtCmp::Lt, packet, packets_per_row);
                            // Precompute each plane's 8-row span offset for this packet.
                            let mut span_offs = Vec::with_capacity(num_planes);
                            for p_idx in 0..num_planes {
                                let row_plane = &row_layout.planes[p_idx];
                                let group_bytes = u64::from(row_plane.bytes_per_group);
                                let plane_off_tile =
                                    mul_simt64(b, offsets64[p_idx], SimtVal64::Const(tile_rows))?;
                                let pkt_span_off = mul_simt64(
                                    b,
                                    SimtVal64::U32(packet),
                                    SimtVal64::Const(group_bytes * tile_rows),
                                )?;
                                let span_off = add_simt64(b, plane_off_tile, pkt_span_off)?;
                                // Zero spans of sub-byte Groups planes before per-row bit ORing.
                                if let RowPlaneContent::Groups { planes, .. } = &row_plane.content {
                                    let needs_zero = planes.iter().any(|&m| {
                                        let mp = &row_layout.packet.planes[m as usize];
                                        let width = u64::from(mp.fields * mp.entry_bits);
                                        let records =
                                            u64::from(row_layout.packet.group / mp.group);
                                        let tail =
                                            u64::from(mp.bytes_per_group) * 8 - records * width;
                                        width % 8 != 0 || tail % 8 != 0
                                    });
                                    if needs_zero {
                                        let span_bytes = (group_bytes * tile_rows) as usize;
                                        store_zero_slice(
                                            b,
                                            tile_base,
                                            span_off,
                                            span_bytes,
                                            span_bytes % 4 == 0,
                                        );
                                    }
                                }
                                span_offs.push(span_off);
                            }

                            b.for_loop_u32(
                                b.const_u32(0),
                                b.const_u32(8),
                                b.const_u32(1),
                                None,
                                |b, r| {
                                    let row = b.add_u32(row_base, r);
                                    let row_ok =
                                        b.and_pred(b.cmp_u32(SimtCmp::Lt, row, n_rows), pkt_ok);
                                    let row_planes: Vec<Vec<B::U32>> = row_layout
                                        .planes
                                        .iter()
                                        .map(|rp| {
                                            (0..rp.bytes_per_group)
                                                .map(|_| b.alloc_u32(b.const_u32(0)))
                                                .collect()
                                        })
                                        .collect();
                                    b.if_else(
                                        row_ok,
                                        |b| {
                                            let mut reader = SourcePacketReader::new(
                                                b,
                                                src_matrix_base,
                                                &src_view,
                                                info.source_layout,
                                                n_val64,
                                                k_val64,
                                                row,
                                                packet,
                                                src_align,
                                            )?;
                                            let packet_planes =
                                                eval_packet_form_planes(b, info, &mut reader)?;
                                            for p_idx in 0..num_planes {
                                                let data = extract_row_plane_packet_bytes(
                                                    b,
                                                    row_layout,
                                                    p_idx,
                                                    &packet_planes,
                                                )?;
                                                for (slot, val) in
                                                    row_planes[p_idx].iter().zip(data)
                                                {
                                                    b.assign_u32(*slot, val);
                                                }
                                            }
                                            Ok(())
                                        },
                                        |_| Ok(()),
                                    )?;

                                    for p_idx in 0..num_planes {
                                        let row_plane = &row_layout.planes[p_idx];
                                        let span_off = span_offs[p_idx];
                                        match &row_plane.content {
                                            RowPlaneContent::Codes { bits, .. } => {
                                                store_rows8_codes(
                                                    b,
                                                    row_layout,
                                                    tile_base,
                                                    span_off,
                                                    *bits,
                                                    r,
                                                    &row_planes[p_idx],
                                                )?;
                                            }
                                            RowPlaneContent::Grids { .. }
                                            | RowPlaneContent::GridHigh { .. } => {
                                                let gb = u64::from(row_plane.bytes_per_group);
                                                let share_off = add_simt64(
                                                    b,
                                                    span_off,
                                                    mul_simt64(
                                                        b,
                                                        SimtVal64::U32(r),
                                                        SimtVal64::Const(gb),
                                                    )?,
                                                )?;
                                                store_byte_slice(
                                                    b,
                                                    tile_base,
                                                    share_off,
                                                    &row_planes[p_idx],
                                                    row_plane.bytes_per_group % 4 == 0,
                                                );
                                            }
                                            RowPlaneContent::Groups { planes, .. } => {
                                                store_rows8_groups(
                                                    b,
                                                    row_layout,
                                                    planes,
                                                    tile_base,
                                                    span_off,
                                                    r,
                                                    &row_planes[p_idx],
                                                )?;
                                            }
                                            _ => {
                                                return Err(format!(
                                                    "unsupported Rows8 row plane {:?} in Stmt::Repack",
                                                    row_plane.name
                                                ));
                                            }
                                        }
                                    }
                                    Ok(())
                                },
                            )
                        };
                        if geom.k_unit_packets > 1 {
                            let in_rg = b.cmp_u32(SimtCmp::Lt, packet, row_groups);
                            b.if_else(in_rg, emit_rows8_pkt, |_| Ok(()))?;
                        } else {
                            emit_rows8_pkt(b)?;
                        }
                    }
                    Ok(())
                }
                Layout::Packet => unreachable!("PackedRowLayout is never Layout::Packet"),
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn store_rows16_or_rows32_plane<B: SimtBuilder>(
    b: &B,
    row_layout: &PackedRowLayout,
    dst_view: &BoundPhysicalView,
    p_idx: usize,
    row_plane: &seismic_lang::registry::RowPlaneInfo,
    tile_base: B::U64,
    k_val64: SimtVal64<B>,
    r_in_tile: B::U32,
    packet: B::U32,
    plane_data: Option<&[B::U32]>,
) -> Result<(), String> {
    let group = u64::from(row_layout.packet.group);
    let group_bytes = row_plane.bytes_per_group;
    let pkt_env = SimtAddrEnv::new()
        .with_k(k_val64)
        .with_row(SimtVal64::U32(r_in_tile))
        .with_k_group(SimtVal64::U32(packet));

    match row_layout.layout {
        Layout::Rows16 => {
            let dst_addr = dst_view.resolve_tile_and_lane(
                AddrExpr64::Const(0),
                AddrExpr64::Const(0),
                AddrExpr64::param(AddrParam::KGroup),
                p_idx,
            )?;
            let dst_off64 = eval_addr_expr64(b, &dst_addr.byte_offset, &pkt_env)?;
            let aligned = group_bytes % 4 == 0;
            if let Some(data) = plane_data {
                store_byte_slice(b, tile_base, dst_off64, data, aligned);
            } else {
                store_zero_slice(b, tile_base, dst_off64, group_bytes as usize, aligned);
            }
            Ok(())
        }
        Layout::Rows32 => match &row_plane.content {
            RowPlaneContent::Codes { bits, .. } | RowPlaneContent::Grids { bits, .. } => {
                let chunk_cols = 32u64;
                let chunk_bytes = (chunk_cols * u64::from(*bits)) / 8;
                if group % chunk_cols != 0 {
                    return Err(format!(
                        "Rows32 code plane expects group ({group}) divisible by 32"
                    ));
                }
                let sub_chunks = group / chunk_cols;
                let aligned = chunk_bytes % 4 == 0;
                for sc in 0..sub_chunks {
                    let col_k_expr = AddrExpr64::param(AddrParam::KGroup)
                        .mul_const(group)
                        .add(AddrExpr64::Const(sc * chunk_cols));
                    let (dst_addr, _) = dst_view.resolve_code_element(
                        AddrExpr64::Const(0),
                        AddrExpr64::param(AddrParam::Row),
                        col_k_expr,
                        p_idx,
                    )?;
                    let dst_off64 = eval_addr_expr64(b, &dst_addr.byte_offset, &pkt_env)?;
                    let start = (sc * chunk_bytes) as usize;
                    let end = start + chunk_bytes as usize;
                    if let Some(data) = plane_data {
                        store_byte_slice(b, tile_base, dst_off64, &data[start..end], aligned);
                    } else {
                        store_zero_slice(b, tile_base, dst_off64, chunk_bytes as usize, aligned);
                    }
                }
                Ok(())
            }
            RowPlaneContent::GridHigh { bits, .. } => {
                let unit = 8u64;
                let chunk_units = 32u64 / unit;
                let chunk_bytes = (chunk_units * u64::from(*bits)) / 8;
                let sub_chunks = (group / unit) / chunk_units;
                let aligned = chunk_bytes % 4 == 0;
                for sc in 0..sub_chunks {
                    let col_k_expr = AddrExpr64::param(AddrParam::KGroup)
                        .mul_const(group)
                        .add(AddrExpr64::Const(sc * 32));
                    let (dst_addr, _) = dst_view.resolve_code_element(
                        AddrExpr64::Const(0),
                        AddrExpr64::param(AddrParam::Row),
                        col_k_expr,
                        p_idx,
                    )?;
                    let dst_off64 = eval_addr_expr64(b, &dst_addr.byte_offset, &pkt_env)?;
                    let start = (sc * chunk_bytes) as usize;
                    let end = start + chunk_bytes as usize;
                    if let Some(data) = plane_data {
                        store_byte_slice(b, tile_base, dst_off64, &data[start..end], aligned);
                    } else {
                        store_zero_slice(b, tile_base, dst_off64, chunk_bytes as usize, aligned);
                    }
                }
                Ok(())
            }
            RowPlaneContent::Groups { .. } => {
                let dst_addr = dst_view.resolve_tile_and_lane(
                    AddrExpr64::Const(0),
                    AddrExpr64::param(AddrParam::Row),
                    AddrExpr64::param(AddrParam::KGroup),
                    p_idx,
                )?;
                let dst_off64 = eval_addr_expr64(b, &dst_addr.byte_offset, &pkt_env)?;
                let aligned = group_bytes % 4 == 0;
                if let Some(data) = plane_data {
                    store_byte_slice(b, tile_base, dst_off64, data, aligned);
                } else {
                    store_zero_slice(b, tile_base, dst_off64, group_bytes as usize, aligned);
                }
                Ok(())
            }
            _ => Err(format!(
                "unsupported Rows32 row plane {:?} in Stmt::Repack",
                row_plane.name
            )),
        },
        _ => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
fn store_rows8_codes<B: SimtBuilder>(
    b: &B,
    row_layout: &PackedRowLayout,
    tile_base: B::U64,
    span_off: SimtVal64<B>,
    bits: u32,
    r: B::U32,
    data: &[B::U32],
) -> Result<(), String> {
    if bits == 0 || 8 % bits != 0 {
        return Err(format!("Rows8 code plane expects bits dividing 8 (got {bits})"));
    }
    let group = u64::from(row_layout.packet.group);
    let chunk = 32u64 / u64::from(bits);
    if group % chunk != 0 {
        return Err(format!(
            "Rows8 code plane expects group ({group}) divisible by chunk ({chunk})"
        ));
    }
    let num_chunks = group / chunk;
    let slots_per_byte = (chunk / 4) as u32;
    let code_mask = (1u32 << bits) - 1;
    let row_off64 = add_simt64(b, span_off, mul_simt64(b, SimtVal64::U32(r), SimtVal64::Const(4))?)?;
    let (row_base, row_off) = rebase_global_u64(b, tile_base, row_off64);

    for c in 0..num_chunks {
        let mut word: Option<B::U32> = None;
        for lane in 0..4u32 {
            for s in 0..slots_per_byte {
                let within = c * chunk + u64::from(s) * 4 + u64::from(lane);
                let src_bit = within * u64::from(bits);
                let src_byte = (src_bit / 8) as usize;
                let src_shift = (src_bit % 8) as u32;
                let mut code = data[src_byte];
                if src_shift != 0 {
                    code = b.shr_u32(code, b.const_u32(src_shift));
                }
                if bits < 8 {
                    code = b.and_u32(code, b.const_u32(code_mask));
                }
                let dst_bit = lane * 8 + s * bits;
                let placed = if dst_bit == 0 {
                    code
                } else {
                    b.shl_u32(code, b.const_u32(dst_bit))
                };
                word = Some(match word {
                    Some(prev) => b.or_u32(prev, placed),
                    None => placed,
                });
            }
        }
        let w = word.unwrap_or_else(|| b.const_u32(0));
        let off = if c == 0 {
            row_off
        } else {
            b.add_u32(row_off, b.const_u32((c * 32) as u32))
        };
        b.st_global_u32(row_base, off, w);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn or_bits_to_rows8_span<B: SimtBuilder>(
    b: &B,
    span_base: B::U64,
    span_off: B::U32,
    dst_bit_base: B::U32,
    data: &[B::U32],
    src_bit_start: u64,
    n_bits: u64,
) -> Result<(), String> {
    let mut done = 0u64;
    while done < n_bits {
        let chunk_bits = (n_bits - done).min(24);
        let mut val: Option<B::U32> = None;
        let mut taken = 0u64;
        while taken < chunk_bits {
            let cur_src = src_bit_start + done + taken;
            let src_byte = (cur_src / 8) as usize;
            let src_shift = (cur_src % 8) as u32;
            let avail = (8 - src_shift as u64).min(chunk_bits - taken);
            let mask = (1u32 << (avail as u32)) - 1;
            let mut bits_v = data[src_byte];
            if src_shift != 0 {
                bits_v = b.shr_u32(bits_v, b.const_u32(src_shift));
            }
            if avail < 8 {
                bits_v = b.and_u32(bits_v, b.const_u32(mask));
            }
            let placed = if taken == 0 {
                bits_v
            } else {
                b.shl_u32(bits_v, b.const_u32(taken as u32))
            };
            val = Some(match val {
                Some(prev) => b.or_u32(prev, placed),
                None => placed,
            });
            taken += avail;
        }
        let v = val.unwrap_or_else(|| b.const_u32(0));
        let cur_dst_bit = if done == 0 {
            dst_bit_base
        } else {
            b.add_u32(dst_bit_base, b.const_u32(done as u32))
        };
        let dst_byte = b.add_u32(span_off, b.shr_u32(cur_dst_bit, b.const_u32(3)));
        let dst_shift = b.and_u32(cur_dst_bit, b.const_u32(7));
        let max_touched = (chunk_bits + 7).div_ceil(8);
        for k in 0..max_touched {
            let part = if k == 0 {
                b.and_u32(b.shl_u32(v, dst_shift), b.const_u32(0xFF))
            } else {
                let rshift = b.sub_u32(b.const_u32((k * 8) as u32), dst_shift);
                b.and_u32(b.shr_u32(v, rshift), b.const_u32(0xFF))
            };
            let off = if k == 0 {
                dst_byte
            } else {
                b.add_u32(dst_byte, b.const_u32(k as u32))
            };
            if k + 1 < max_touched {
                let cur = b.ld_global_u8(span_base, off);
                b.st_global_u8(span_base, off, b.or_u32(cur, part));
            } else {
                let nz = b.cmp_u32(SimtCmp::Ne, part, b.const_u32(0));
                b.if_else(
                    nz,
                    |b| {
                        let cur = b.ld_global_u8(span_base, off);
                        b.st_global_u8(span_base, off, b.or_u32(cur, part));
                        Ok(())
                    },
                    |_| Ok(()),
                )?;
            }
        }
        done += chunk_bits;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn store_rows8_groups<B: SimtBuilder>(
    b: &B,
    row_layout: &PackedRowLayout,
    planes: &[u32],
    tile_base: B::U64,
    span_off: SimtVal64<B>,
    r: B::U32,
    data: &[B::U32],
) -> Result<(), String> {
    let (span_base, span_off_u32) = rebase_global_u64(b, tile_base, span_off);
    let mut prefix_bits = 0u64;
    for &member in planes {
        let mp = &row_layout.packet.planes[member as usize];
        let bits = u64::from(mp.bytes_per_group) * 8;
        let width = u64::from(mp.fields * mp.entry_bits);
        let records = u64::from(row_layout.packet.group / mp.group);
        let tail = bits - records * width;
        let prefix_bytes = (prefix_bits / 8) as usize;
        if width % 8 == 0 && tail % 8 == 0 {
            let width_b = (width / 8) as usize;
            let tail_b = (tail / 8) as usize;
            for rec in 0..records {
                let dst_off = b.add_u32(
                    span_off_u32,
                    b.add_u32(
                        b.const_u32((prefix_bytes * 8) as u32),
                        b.mul_u32(
                            b.add_u32(b.const_u32((rec * 8) as u32), r),
                            b.const_u32(width_b as u32),
                        ),
                    ),
                );
                let start = prefix_bytes + (rec as usize) * width_b;
                store_byte_slice(
                    b,
                    span_base,
                    SimtVal64::U32(dst_off),
                    &data[start..start + width_b],
                    width_b % 4 == 0,
                );
            }
            if tail_b > 0 {
                let dst_off = b.add_u32(
                    span_off_u32,
                    b.add_u32(
                        b.const_u32((prefix_bytes * 8 + (records as usize) * width_b * 8) as u32),
                        b.mul_u32(r, b.const_u32(tail_b as u32)),
                    ),
                );
                let start = prefix_bytes + (records as usize) * width_b;
                store_byte_slice(
                    b,
                    span_base,
                    SimtVal64::U32(dst_off),
                    &data[start..start + tail_b],
                    tail_b % 4 == 0,
                );
            }
        } else {
            for rec in 0..records {
                let dst_bit = b.add_u32(
                    b.const_u32((prefix_bits * 8) as u32),
                    b.mul_u32(
                        b.add_u32(b.const_u32((rec * 8) as u32), r),
                        b.const_u32(width as u32),
                    ),
                );
                or_bits_to_rows8_span(
                    b,
                    span_base,
                    span_off_u32,
                    dst_bit,
                    data,
                    prefix_bits + rec * width,
                    width,
                )?;
            }
            if tail > 0 {
                let dst_bit = b.add_u32(
                    b.const_u32((prefix_bits * 8 + records * width * 8) as u32),
                    b.mul_u32(r, b.const_u32(tail as u32)),
                );
                or_bits_to_rows8_span(
                    b,
                    span_base,
                    span_off_u32,
                    dst_bit,
                    data,
                    prefix_bits + records * width,
                    tail,
                )?;
            }
        }
        prefix_bits += bits;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn store_mma16_fp4_codes<B: SimtBuilder>(
    b: &B,
    row_layout: &PackedRowLayout,
    dst_view: &BoundPhysicalView,
    p_idx: usize,
    tile_base: B::U64,
    r_hi: u64,
    g_env: &SimtAddrEnv<B>,
    plane_data: Option<&[B::U32]>,
) -> Result<(), String> {
    // `fp4_mma`: 64-col k-blocks (`group == 64`), 4-bit codes.
    // For row `r = g + 8 * r_hi` (`g = AddrParam::Row in 0..8`), each 8-column slice
    // `s in 0..8` (bytes `4*s..4*s+4` of `plane_data`) maps to `lane = 4*g + (s%4)`,
    // `word = 2*(s/4) + r_hi` within the canonical `@mma16` code-lane address from
    // `BoundPhysicalView::resolve_mma16_code_lane`.
    let group = u64::from(row_layout.packet.group);
    let kblocks_per_pkt = group / 64;
    for kb_local in 0..kblocks_per_pkt {
        let kb_expr = if kblocks_per_pkt == 1 {
            AddrExpr64::param(AddrParam::KGroup)
        } else {
            AddrExpr64::param(AddrParam::KGroup)
                .mul_const(kblocks_per_pkt)
                .add(AddrExpr64::Const(kb_local))
        };
        for s in 0..8u64 {
            let lane_expr = AddrExpr64::param(AddrParam::Row)
                .mul_const(4)
                .add(AddrExpr64::Const(s % 4));
            let word = 2 * (s / 4) + r_hi;
            let lane_addr = dst_view.resolve_mma16_code_lane(
                AddrExpr64::Const(0),
                AddrExpr64::Const(0),
                kb_expr.clone(),
                lane_expr,
                p_idx,
            )?;
            let dst_off_expr = lane_addr
                .byte_offset
                .add(AddrExpr64::Const(word * 4))
                .simplify();
            let dst_off64 = eval_addr_expr64(b, &dst_off_expr, g_env)?;
            let byte_start = (kb_local * 32 + s * 4) as usize;
            if let Some(data) = plane_data {
                store_byte_slice(
                    b,
                    tile_base,
                    dst_off64,
                    &data[byte_start..byte_start + 4],
                    true,
                );
            } else {
                store_zero_slice(b, tile_base, dst_off64, 4, true);
            }
        }
    }
    Ok(())
}

/// Store one storage group (`packet`) of rows `g` and `g + 8` of a
/// `RowPlaneContent::Records` (`Layout::Mma16`) plane in GEMV lane order
/// (matching `PackedRowLayout::record_entry` / `record16_entry` / `record16_low`
/// / `record16_high` and `record_factor` in `seismic_lang::registry`).
#[allow(clippy::too_many_arguments)]
pub(super) fn store_mma16_records<B: SimtBuilder>(
    b: &B,
    row_layout: &PackedRowLayout,
    row_plane: &seismic_lang::registry::RowPlaneInfo,
    record_group: u32,
    entry_bits: u32,
    tile_base: B::U64,
    packet: B::U32,
    row_groups: B::U32,
    g: B::U32,
    lo_data: &[B::U32],
    hi_data: &[B::U32],
) -> Result<(), String> {
    let entries_stride = row_layout.record_entry_bytes();
    let entries_bytes_per_row = row_layout.packet.planes[0].bytes_per_group as usize;
    let factor_width = (row_plane.bytes_per_group as usize)
        .checked_sub(entries_bytes_per_row)
        .ok_or_else(|| "Records plane bytes_per_group smaller than entries plane".to_string())?;
    let factors_stride = 16u64 * (factor_width as u64);

    let entries_base64 = mul_simt64(
        b,
        SimtVal64::U32(packet),
        SimtVal64::Const(entries_stride),
    )?;
    let (ent_base, ent_off) = rebase_global_u64(b, tile_base, entries_base64);
    let g_mul_64 = b.shl_u32(g, b.const_u32(6));

    let pack_u32 = |b0: B::U32, b1: B::U32, b2: B::U32, b3: B::U32| -> B::U32 {
        let w01 = b.or_u32(b0, b.shl_u32(b1, b.const_u32(8)));
        let w23 = b.or_u32(
            b.shl_u32(b2, b.const_u32(16)),
            b.shl_u32(b3, b.const_u32(24)),
        );
        b.or_u32(w01, w23)
    };

    match (record_group, entry_bits) {
        (32, 16) => {
            // `record_entry(r, block, entry)`:
            // (block / 2) * 512 + (4 * (r % 8) + entry % 4) * 16
            //   + ((block % 2) * 2 + r / 8) * 4 + (entry / 4) * 2
            for block in 0..4u32 {
                for r_hi in 0..2u32 {
                    let data = if r_hi == 0 { lo_data } else { hi_data };
                    for t in 0..4u32 {
                        let e_lo = (block * 8 + t) as usize;
                        let e_hi = (block * 8 + 4 + t) as usize;
                        let word = pack_u32(
                            data[2 * e_lo],
                            data[2 * e_lo + 1],
                            data[2 * e_hi],
                            data[2 * e_hi + 1],
                        );
                        let const_off =
                            (block / 2) * 512 + t * 16 + ((block % 2) * 2 + r_hi) * 4;
                        let off = b.add_u32(
                            ent_off,
                            b.add_u32(g_mul_64, b.const_u32(const_off)),
                        );
                        b.st_global_u32(ent_base, off, word);
                    }
                }
            }
        }
        (16, 16) => {
            // `record16_entry(r, block, entry)`:
            // (block / 2) * 512 + (4 * (r % 8) + (entry % 2) * 2 + entry / 4) * 16
            //   + ((block % 2) * 2 + r / 8) * 4 + ((entry % 4) / 2) * 2
            for block in 0..4u32 {
                for r_hi in 0..2u32 {
                    let data = if r_hi == 0 { lo_data } else { hi_data };
                    for lane_sub in 0..4u32 {
                        let parity = lane_sub / 2;
                        let half = lane_sub % 2;
                        let e_lo = (block * 8 + half * 4 + parity) as usize;
                        let e_hi = (block * 8 + half * 4 + 2 + parity) as usize;
                        let word = pack_u32(
                            data[2 * e_lo],
                            data[2 * e_lo + 1],
                            data[2 * e_hi],
                            data[2 * e_hi + 1],
                        );
                        let const_off =
                            (block / 2) * 512 + lane_sub * 16 + ((block % 2) * 2 + r_hi) * 4;
                        let off = b.add_u32(
                            ent_off,
                            b.add_u32(g_mul_64, b.const_u32(const_off)),
                        );
                        b.st_global_u32(ent_base, off, word);
                    }
                }
            }
        }
        (16, 12) => {
            // Extract `(lo8, hi4)` of 12-bit entry `e` from packed 48-byte `data`.
            let read_entry12 = |data: &[B::U32], e: usize| -> (B::U32, B::U32) {
                let k = e / 2;
                if e % 2 == 0 {
                    let lo8 = data[3 * k];
                    let hi4 = b.and_u32(data[3 * k + 1], b.const_u32(0x0F));
                    (lo8, hi4)
                } else {
                    let lo_nib = b.shr_u32(data[3 * k + 1], b.const_u32(4));
                    let hi_nib =
                        b.shl_u32(b.and_u32(data[3 * k + 2], b.const_u32(0x0F)), b.const_u32(4));
                    let lo8 = b.or_u32(lo_nib, hi_nib);
                    let hi4 = b.shr_u32(data[3 * k + 2], b.const_u32(4));
                    (lo8, hi4)
                }
            };
            let g_mul_32 = b.shl_u32(g, b.const_u32(5));
            for block in 0..4u32 {
                for parity in 0..2u32 {
                    // Low 8 bits (`record16_low`): 4 entries per aligned 32-bit word per row half.
                    let mut hi_bytes = [b.const_u32(0); 4];
                    for r_hi in 0..2u32 {
                        let data = if r_hi == 0 { lo_data } else { hi_data };
                        let (l0, h0) = read_entry12(data, (block * 8 + parity) as usize);
                        let (l1, h1) = read_entry12(data, (block * 8 + parity + 2) as usize);
                        let (l2, h2) = read_entry12(data, (block * 8 + parity + 4) as usize);
                        let (l3, h3) = read_entry12(data, (block * 8 + parity + 6) as usize);
                        let low_word = pack_u32(l0, l1, l2, l3);
                        let low_const =
                            (parity * 2 + block / 2) * 16 + ((block % 2) * 2 + r_hi) * 4;
                        let low_off = b.add_u32(
                            ent_off,
                            b.add_u32(g_mul_64, b.const_u32(low_const)),
                        );
                        b.st_global_u32(ent_base, low_off, low_word);

                        // High 4 bits (`record16_high`): two nibbles per byte, 2 bytes per row half.
                        hi_bytes[(r_hi * 2) as usize] =
                            b.or_u32(h0, b.shl_u32(h1, b.const_u32(4)));
                        hi_bytes[(r_hi * 2 + 1) as usize] =
                            b.or_u32(h2, b.shl_u32(h3, b.const_u32(4)));
                    }
                    let hi_word =
                        pack_u32(hi_bytes[0], hi_bytes[1], hi_bytes[2], hi_bytes[3]);
                    let hi_const = 512 + block * 8 + parity * 4;
                    let hi_off = b.add_u32(
                        ent_off,
                        b.add_u32(g_mul_32, b.const_u32(hi_const)),
                    );
                    b.st_global_u32(ent_base, hi_off, hi_word);
                }
            }
        }
        _ => {
            return Err(format!(
                "unsupported RowPlaneContent::Records geometry (group={record_group}, entry_bits={entry_bits})"
            ));
        }
    }

    if factor_width > 0 {
        let all_entries_bytes = mul_simt64(
            b,
            SimtVal64::U32(row_groups),
            SimtVal64::Const(entries_stride),
        )?;
        let pkt_factors_off = mul_simt64(
            b,
            SimtVal64::U32(packet),
            SimtVal64::Const(factors_stride),
        )?;
        // `record_factor(g) = 2 * g`, `record_factor(g + 8) = 2 * g + 1` (adjacent).
        let g_factors_off = mul_simt64(
            b,
            SimtVal64::U32(g),
            SimtVal64::Const(2u64 * (factor_width as u64)),
        )?;
        let factors_off64 = add_simt64(
            b,
            add_simt64(b, all_entries_bytes, pkt_factors_off)?,
            g_factors_off,
        )?;
        let mut combined_factors = Vec::with_capacity(2 * factor_width);
        combined_factors.extend_from_slice(&lo_data[entries_bytes_per_row..]);
        combined_factors.extend_from_slice(&hi_data[entries_bytes_per_row..]);
        store_byte_slice(
            b,
            tile_base,
            factors_off64,
            &combined_factors,
            (2 * factor_width) % 4 == 0,
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn store_mma16_standard_codes<B: SimtBuilder>(
    b: &B,
    row_layout: &PackedRowLayout,
    dst_view: &BoundPhysicalView,
    p_idx: usize,
    bits: u32,
    tile_base: B::U64,
    g_env: &SimtAddrEnv<B>,
    lo_data: &[B::U32],
    hi_data: &[B::U32],
) -> Result<(), String> {
    let group = row_layout.packet.group;
    let (kblocks_per_pkt, pkts_per_kb, steps_per_pkt) = if group >= 64 && group % 64 == 0 {
        (group / 64, 1u32, 4u32)
    } else if group < 64 && 64 % group == 0 && group % 16 == 0 {
        (1u32, 64 / group, group / 16)
    } else {
        return Err(format!(
            "standard Mma16 code plane expects group ({group}) divisible by 64 or a divisor of 64 divisible by 16"
        ));
    };
    let mask = (1u32 << bits) - 1;
    let read_code = |data: &[B::U32], col: u32| -> B::U32 {
        let bit_pos = col * bits;
        let byte_idx = (bit_pos / 8) as usize;
        let bit_off = bit_pos % 8;
        let lo = if bit_off == 0 {
            data[byte_idx]
        } else {
            b.shr_u32(data[byte_idx], b.const_u32(bit_off))
        };
        let combined = if bit_off + bits > 8 {
            let hi = b.shl_u32(data[byte_idx + 1], b.const_u32(8 - bit_off));
            b.or_u32(lo, hi)
        } else {
            lo
        };
        b.and_u32(combined, b.const_u32(mask))
    };

    let (kb_sub_expr, step_base_expr) = if pkts_per_kb > 1 {
        let kb = AddrExpr64::param(AddrParam::KGroup).div_const(u64::from(pkts_per_kb));
        let sb = AddrExpr64::param(AddrParam::KGroup)
            .rem_const(u64::from(pkts_per_kb))
            .mul_const(u64::from(steps_per_pkt));
        (Some(kb), Some(sb))
    } else {
        (None, None)
    };

    for kb_local in 0..kblocks_per_pkt {
        let kb_expr = if let Some(kb) = &kb_sub_expr {
            kb.clone()
        } else if kblocks_per_pkt == 1 {
            AddrExpr64::param(AddrParam::KGroup)
        } else {
            AddrExpr64::param(AddrParam::KGroup)
                .mul_const(u64::from(kblocks_per_pkt))
                .add(AddrExpr64::Const(u64::from(kb_local)))
        };
        for t in 0..4u32 {
            let lane_expr = AddrExpr64::param(AddrParam::Row)
                .mul_const(4)
                .add(AddrExpr64::Const(u64::from(t)));
            let lane_addr = dst_view.resolve_mma16_code_lane(
                AddrExpr64::Const(0),
                AddrExpr64::Const(0),
                kb_expr.clone(),
                lane_expr,
                p_idx,
            )?;
            let step_base_off_expr = match &step_base_expr {
                Some(sb) => lane_addr
                    .byte_offset
                    .clone()
                    .add(sb.clone().mul_const(u64::from(bits)))
                    .simplify(),
                None => lane_addr.byte_offset.clone().simplify(),
            };
            let lane_off64 = eval_addr_expr64(b, &step_base_off_expr, g_env)?;
            let (lane_base, lane_off) = rebase_global_u64(b, tile_base, lane_off64);
            for step_local in 0..steps_per_pkt {
                // Assemble the `bits` bytes (8 * bits <= 64 bits) of this (lane, step):
                // slot = (k/8)*2 + (r/8) + 4*(k%2) for k in {2t, 2t+1, 2t+8, 2t+9}, r in {g, g+8}.
                let mut word_lo_acc: Option<B::U32> = None;
                let mut word_hi_acc: Option<B::U32> = None;
                for half_k in 0..2u32 {
                    for pair_k in 0..2u32 {
                        let col = kb_local * 64 + step_local * 16 + half_k * 8 + 2 * t + pair_k;
                        for r_hi in 0..2u32 {
                            let slot = half_k * 2 + r_hi + 4 * pair_k;
                            let code = if r_hi == 0 {
                                read_code(lo_data, col)
                            } else {
                                read_code(hi_data, col)
                            };
                            let shift = slot * bits;
                            if shift < 32 {
                                let placed = if shift == 0 {
                                    code
                                } else {
                                    b.shl_u32(code, b.const_u32(shift))
                                };
                                word_lo_acc = Some(match word_lo_acc {
                                    None => placed,
                                    Some(prev) => b.or_u32(prev, placed),
                                });
                            }
                            if shift + bits > 32 {
                                let placed_hi = if shift >= 32 {
                                    if shift == 32 {
                                        code
                                    } else {
                                        b.shl_u32(code, b.const_u32(shift - 32))
                                    }
                                } else {
                                    b.shr_u32(code, b.const_u32(32 - shift))
                                };
                                word_hi_acc = Some(match word_hi_acc {
                                    None => placed_hi,
                                    Some(prev) => b.or_u32(prev, placed_hi),
                                });
                            }
                        }
                    }
                }
                let word_lo = word_lo_acc.unwrap_or_else(|| b.const_u32(0));
                let word_hi = word_hi_acc.unwrap_or_else(|| b.const_u32(0));
                let s_base = lane_base;
                let s_off = if step_local == 0 {
                    lane_off
                } else {
                    b.add_u32(lane_off, b.const_u32(step_local * bits))
                };
                if bits == 4 {
                    b.st_global_u32(s_base, s_off, word_lo);
                } else if bits == 8 {
                    b.st_global_u32(s_base, s_off, word_lo);
                    b.st_global_u32(s_base, b.add_u32(s_off, b.const_u32(4)), word_hi);
                } else {
                    for bi in 0..bits {
                        let src_word = if bi < 4 { word_lo } else { word_hi };
                        let byte_shift = (bi % 4) * 8;
                        let byte_val = if byte_shift == 0 {
                            b.and_u32(src_word, b.const_u32(0xFF))
                        } else {
                            b.and_u32(b.shr_u32(src_word, b.const_u32(byte_shift)), b.const_u32(0xFF))
                        };
                        let off = if bi == 0 {
                            s_off
                        } else {
                            b.add_u32(s_off, b.const_u32(bi))
                        };
                        b.st_global_u8(s_base, off, byte_val);
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod as60_tests {
    use super::*;
    use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    use crate::ptx::{PtxArch, PtxEmitter};

    #[test]
    fn as60_repack_codegen_64bit_lead_and_byte_safe_unaligned_reads() {
        let src_repr = seismic_lang::registry::representation("gguf_q8_0").expect("gguf_q8_0");
        let dst_repr =
            seismic_lang::registry::representation("q8g32s@rows16").expect("q8g32s@rows16");
        let conv = seismic_lang::registry::representation_conversion(src_repr, dst_repr)
            .expect("gguf_q8_0 -> q8g32s@rows16 conversion");

        let src_tid = TensorId(0);
        let dst_tid = TensorId(1);
        let lead_param = ValId(0);

        let mut ctx = LoweringContext::default();
        ctx.abi.tensor_ordinals.insert(src_tid, 0);
        ctx.abi.tensor_ordinals.insert(dst_tid, 1);
        ctx.abi.tensor_extents
            .insert(src_tid, vec![SymExpr::Const(1), SymExpr::Const(32)]);
        ctx.abi.tensor_extents
            .insert(dst_tid, vec![SymExpr::Const(1), SymExpr::Const(32)]);
        ctx.abi.param_words.insert(lead_param, 0);
        ctx.index = std::mem::take(&mut ctx.index).into_builder().val_dtype(lead_param, DType::U64).build();

        // 1. PTX verification with `lead = 1` (unaligned) and dynamic `u64` lead:
        //    - Must NOT emit `ld.global.u16` (must use byte-safe `ld.global.u8`).
        //    - Dynamic `u64` lead must load 64-bit param (`ld.param.u64`) without u32 truncation.
        for (label, off_expr) in [
            ("const_lead_1", PureExpr::Const(ReferenceScalar::U64(1))),
            ("dyn_u64_lead", PureExpr::Val(lead_param)),
        ] {
            let ptx = PtxEmitter::new(
                PtxArch::Sm120,
                &format!("as60_{label}"),
                ctx.direct_launch_abi(),
            );
            let env = LowerEnv::new(&ctx);
            lower_repack_stmt(
                &ptx,
                seismic_loop_ir::RepackOp::Convert(conv.id),
                src_tid,
                dst_tid,
                &[],
                Some(&off_expr),
                &[],
                Some(&PureExpr::Const(ReferenceScalar::I32(0))),
                &PureExpr::Const(ReferenceScalar::I32(0)),
                &env,
            )
            .expect("lower_repack_stmt PTX");
            let ptx_src = ptx.finish();
            assert!(
                !ptx_src.contains("ld.global.u16"),
                "AS-60 ({label}): unaligned lead must NOT emit ld.global.u16:\n{ptx_src}"
            );
            assert!(
                ptx_src.contains("ld.global.u8"),
                "AS-60 ({label}): unaligned lead must emit byte-safe ld.global.u8:\n{ptx_src}"
            );
            if label == "dyn_u64_lead" {
                assert!(
                    ptx_src.contains("ld.param.u64"),
                    "AS-60: dynamic u64 src_byte_offset must be evaluated in 64-bit:\n{ptx_src}"
                );
            }
        }

        // 2. CPU execution bit-exact parity for `lead = 0`, `lead = 1`, `lead = 16`:
        let mut q8_bytes = Vec::with_capacity(34);
        q8_bytes.extend_from_slice(&0x3c00u16.to_le_bytes()); // f16 1.0
        for i in 1i8..=32 {
            q8_bytes.push(i as u8);
        }
        let dst_bytes_len =
            seismic_lang::interp::TensorData::encoded_byte_len(dst_repr, &[1, 32]).unwrap();

        let run_cpu = |lead: usize| -> Vec<u8> {
            let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, &format!("as60_cpu_lead_{lead}"));
            let env = LowerEnv::new(&ctx);
            lower_repack_stmt(
                &cpu,
                seismic_loop_ir::RepackOp::Convert(conv.id),
                src_tid,
                dst_tid,
                &[],
                Some(&PureExpr::Const(ReferenceScalar::U64(lead as u64))),
                &[],
                Some(&PureExpr::Const(ReferenceScalar::I32(0))),
                &PureExpr::Const(ReferenceScalar::I32(0)),
                &env,
            )
            .expect("lower_repack_stmt CPU");
            let mut mem = CpuExecMemory::new();
            let mut padded = vec![0x5Au8; lead];
            padded.extend_from_slice(&q8_bytes);
            mem.set_bytes(0, padded);
            mem.set_bytes(1, vec![0u8; dst_bytes_len]);
            cpu.execute(&mut mem, &CpuExecParams::default())
                .expect("execute CPU repack");
            mem.bytes(1).unwrap().to_vec()
        };

        let out0 = run_cpu(0);
        let out1 = run_cpu(1);
        let out16 = run_cpu(16);
        assert_eq!(out1, out0, "AS-60: CPU codegen repack lead=1 must match lead=0 bit-for-bit");
        assert_eq!(out16, out0, "AS-60: CPU codegen repack lead=16 must match lead=0 bit-for-bit");
    }
}

