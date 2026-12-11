//! Operand-owned quantized row/tile reader (`QuantizedRowReader<B>`).
//!
//! Single-owner lowering bridge between `seismic-operand`'s checked 64-bit
//! [`BoundPhysicalView`] / [`BlockPlaneLayout`] and tiled contraction pipelines
//! (`DequantToSmem` / `SwarToSmem`, `ExactSignedI8Scale2`, and cooperative row
//! readers). Never guesses pitches, invents addressing, or selects numeric policy.

use seismic_lang::registry::{Layout, RepresentationKind, RowPlaneContent};
use seismic_operand::{
    AddrExpr64, AddrParam, BlockPlaneLayout, BoundPhysicalView, BoundViewOrigin, CodeSemantics,
    MmaElem, NibbleOrder, OperandFormat,
};

use crate::{SimtBuilder, SimtCmp};

use super::*;

/// Branchless exact mapping of a 4-bit E2M1 nibble to two's-complement signed `i8`
/// representing `E2M1(nibble) * 2 ∈ {0, ±1, ±2, ±3, ±4, ±6, ±8, ±12}` in the low
/// byte of `B::U32` (zero floating-point operations, zero quantization error).
pub(super) fn decode_e2m1_nibble_to_exact_i8_x2<B: SimtBuilder>(b: &B, raw: B::U32) -> B::U32 {
    let nib = b.and_u32(raw, b.const_u32(0x0F));
    let mag = b.and_u32(nib, b.const_u32(0x07));
    let is_5 = b.cmp_u32(SimtCmp::Eq, mag, b.const_u32(5));
    let is_6 = b.cmp_u32(SimtCmp::Eq, mag, b.const_u32(6));
    let is_7 = b.cmp_u32(SimtCmp::Eq, mag, b.const_u32(7));
    let v = b.selp_u32(b.const_u32(6), mag, is_5);
    let v = b.selp_u32(b.const_u32(8), v, is_6);
    let v = b.selp_u32(b.const_u32(12), v, is_7);

    let sign_bit = b.and_u32(nib, b.const_u32(0x08));
    let is_neg = b.cmp_u32(SimtCmp::Ne, sign_bit, b.const_u32(0));
    let neg_v = b.sub_u32(b.const_u32(0), v);
    b.and_u32(b.selp_u32(neg_v, v, is_neg), b.const_u32(0xFF))
}

/// Convert a two's-complement signed integer in `[-4_194_304, +4_194_303]`
/// (stored in `B::U32`, e.g. a 16-element `i8 × i8` dot product in `[-24_384, 24_384]`)
/// to exact IEEE-754 `B::F32` via branchless SWAR magic-number bias.
pub(super) fn decode_signed_i23_u32_to_f32<B: SimtBuilder>(b: &B, raw_u32: B::U32) -> B::F32 {
    let biased = b.add_u32(raw_u32, b.const_u32(0x0040_0000));
    let bits = b.or_u32(
        b.and_u32(biased, b.const_u32(0x007F_FFFF)),
        b.const_u32(SWAR_F32_MAGIC_U32),
    );
    b.add_f32(
        b.bitcast_u32_to_f32(bits),
        b.const_f32(-(SWAR_F32_MAGIC_F32 + 4_194_304.0)),
    )
}

/// Load `num_words` contiguous 32-bit code words starting at `(base, byte_off)`,
/// using native `v4.u32` / `v2.u32` / `u32` vector loads whenever alignment is proven,
/// or assembling from `ld_global_u8` when `align_bytes < 4` (e.g. 34-byte `gguf_q8_0`).
pub(super) fn load_code_words_u32<B: SimtBuilder>(
    b: &B,
    base: B::U64,
    byte_off: B::U32,
    num_words: usize,
    align_bytes: u32,
) -> Vec<B::U32> {
    let mut words = Vec::with_capacity(num_words);
    let mut w = 0usize;
    while w < num_words {
        let cur_off = if w == 0 {
            byte_off
        } else {
            b.add_u32(byte_off, b.const_u32((w * 4) as u32))
        };
        if align_bytes >= 16 && w + 4 <= num_words && (w * 4) % 16 == 0 {
            let win = crate::Window16B::from_proven_alignment(base, cur_off, align_bytes, 16)
                .expect("align_bytes >= 16 and w + 4 <= num_words");
            let v = b.ld_global_v4_u32(win, true);
            words.extend_from_slice(&v);
            w += 4;
        } else if align_bytes >= 8 && w + 2 <= num_words && (w * 4) % 8 == 0 {
            let v = b.ld_global_v2_u32(base, cur_off, true);
            words.extend_from_slice(&v);
            w += 2;
        } else if align_bytes >= 4 {
            words.push(b.ld_global_u32(base, cur_off, true));
            w += 1;
        } else {
            let b0 = b.ld_global_u8(base, cur_off);
            let b1 = b.ld_global_u8(base, b.add_u32(cur_off, b.const_u32(1)));
            let b2 = b.ld_global_u8(base, b.add_u32(cur_off, b.const_u32(2)));
            let b3 = b.ld_global_u8(base, b.add_u32(cur_off, b.const_u32(3)));
            let lo16 = b.or_u32(b0, b.shl_u32(b1, b.const_u32(8)));
            let hi16 = b.or_u32(
                b.shl_u32(b2, b.const_u32(16)),
                b.shl_u32(b3, b.const_u32(24)),
            );
            words.push(b.or_u32(lo16, hi16));
            w += 1;
        }
    }
    words
}

/// Operand-owned quantized matrix row/tile reader backed directly by
/// [`BoundPhysicalView`] and [`OperandFormat`].
pub(super) struct QuantizedRowReader<'a, 'e, B: SimtBuilder> {
    tensor: TensorId,
    format: &'a OperandFormat,
    base: B::U64,
    n_val64: SimtVal64<B>,
    k_val64: SimtVal64<B>,
    view: BoundPhysicalView,
    env: &'a LowerEnv<'e, B>,
}

impl<'a, 'e, B: SimtBuilder> QuantizedRowReader<'a, 'e, B> {
    pub(super) fn new(
        b: &B,
        tensor: TensorId,
        format: &'a OperandFormat,
        n_ext: ResolvedExtent<B>,
        k_ext: ResolvedExtent<B>,
        env: &'a LowerEnv<'e, B>,
    ) -> Result<Self, String> {
        // View-ownership guard: `QuantizedRowReader` binds `BoundViewOrigin::Contiguous { byte_offset: 0 }`
        // and `batch = 0`, so reject grouped/batched (rank > 2) or pitched views up front.
        if let Some(extents) = env.ctx.abi.tensor_extents.get(&tensor) {
            if extents.len() > 2 {
                return Err(format!(
                    "QuantizedRowReader requires rank-2 unbatched tensor for {tensor:?}, got rank {}",
                    extents.len()
                ));
            }
        }
        // Note: `compile_bridge` populates `abi.stride_params` for every external
        // tensor parameter (including packed quantized weights whose physical
        // layout is fixed by `format.physical_address_plan()` and enforced as
        // contiguous at bind time). Validate static `tensor_strides` if present.
        if let Some(strides) = env.ctx.abi.tensor_strides.get(&tensor) {
            let extents = env.ctx.abi.tensor_extents.get(&tensor);
            let is_contiguous_rank2 = strides.len() == 2
                && strides[1].simplify() == SymExpr::Const(1)
                && extents.is_none_or(|e| {
                    e.len() == 2 && strides[0].simplify() == e[1].simplify()
                });
            if !is_contiguous_rank2 {
                return Err(format!(
                    "QuantizedRowReader requires contiguous unpitched rank-2 strides for {tensor:?}, got {strides:?}"
                ));
            }
        }
        let base = env.buf_base(b, tensor)?;
        let plan = format.physical_address_plan()?;
        let view = BoundPhysicalView::new(
            plan,
            BoundViewOrigin::Contiguous { byte_offset: 0 },
        )?;
        let n_val64 = match n_ext.static_val {
            Some(v) => SimtVal64::Const(u64::from(v)),
            None => SimtVal64::U32(n_ext.runtime),
        };
        let k_val64 = match k_ext.static_val {
            Some(v) => SimtVal64::Const(u64::from(v)),
            None => SimtVal64::U32(k_ext.runtime),
        };
        Ok(Self {
            tensor,
            format,
            base,
            n_val64,
            k_val64,
            view,
            env,
        })
    }

    /// Decode an even-aligned pair of adjacent elements `(row, col0)` and `(row, col0 + 1)`
    /// to `F32`, hoisting block & sub-group scale decode once per pair.
    pub(super) fn decode_pair_f32(
        &self,
        b: &B,
        row: B::U32,
        col0: B::U32,
    ) -> Result<(B::F32, B::F32), String> {
        let planes = self.format.planes().ok_or_else(|| {
            format!(
                "QuantizedRowReader requires BlockPlaneLayout for '{}'",
                self.format.name()
            )
        })?;
        let elems_per_block = self.format.elems_per_block();
        let group_elems = u32::from(planes.group_elems);
        if !elems_per_block.is_power_of_two()
            || !group_elems.is_power_of_two()
            || group_elems < 2
            || elems_per_block < group_elems
        {
            return Err(format!(
                "QuantizedRowReader unsupported block/group geometry ({elems_per_block}/{group_elems}) for '{}'",
                self.format.name()
            ));
        }

        let num_sub = elems_per_block / group_elems;
        let elems_shift = elems_per_block.trailing_zeros();
        let group_shift = group_elems.trailing_zeros();
        let zero_u = b.const_u32(0);
        let one_u = b.const_u32(1);
        let col1 = b.add_u32(col0, one_u);

        let blk = b.shr_u32(col0, b.const_u32(elems_shift));
        let sub = if num_sub == 1 {
            zero_u
        } else {
            b.and_u32(
                b.shr_u32(col0, b.const_u32(group_shift)),
                b.const_u32(num_sub - 1),
            )
        };
        let elem0_in_blk = b.and_u32(col0, b.const_u32(elems_per_block - 1));
        let elem1_in_blk = b.add_u32(elem0_in_blk, one_u);

        let addr_env0 = SimtAddrEnv::new()
            .with_k(self.k_val64)
            .with_n(self.n_val64)
            .with_batch(SimtVal64::Const(0))
            .with_row(SimtVal64::U32(row))
            .with_k_group(SimtVal64::U32(blk))
            .with_col_k(SimtVal64::U32(col0));

        let (scale_parts, raw0, raw1) = match self.format.kind() {
            RepresentationKind::PackedRows(row_layout) => {
                if let Some(grid_blk) = PackedRowsGridBlock::new(
                    b,
                    &self.format,
                    row_layout,
                    &self.view,
                    self.base,
                    AddrExpr64::Const(0),
                    SimtVal64::Const(0),
                    self.k_val64,
                    self.n_val64,
                    SimtVal64::U32(row),
                    blk,
                )? {
                    let scale_parts = grid_blk.decode_scale_parts(b, planes, sub)?;
                    let entry0 = b.shr_u32(elem0_in_blk, b.const_u32(3));
                    let lane0 = b.and_u32(elem0_in_blk, b.const_u32(7));
                    let raw_entry0 = grid_blk.load_entry(b, entry0)?;
                    let r0 = grid_blk.decode_lane_i32(b, raw_entry0, lane0)?;
                    let entry1 = b.shr_u32(elem1_in_blk, b.const_u32(3));
                    let lane1 = b.and_u32(elem1_in_blk, b.const_u32(7));
                    let raw_entry1 = grid_blk.load_entry(b, entry1)?;
                    let r1 = grid_blk.decode_lane_i32(b, raw_entry1, lane1)?;
                    (scale_parts, r0, r1)
                } else {
                    let scale_parts = decode_scale_parts(b, planes.scale_layout, sub, |pkt_off| {
                        let (rp_idx, in_share) =
                            resolve_packed_rows_packet_offset(row_layout, pkt_off)?;
                        let addr = self.view.resolve_tile_and_lane(
                            AddrExpr64::Const(0),
                            AddrExpr64::param(AddrParam::Row),
                            AddrExpr64::param(AddrParam::KGroup),
                            rp_idx,
                        )?;
                        let off_expr = addr
                            .byte_offset
                            .add(AddrExpr64::Const(u64::from(in_share)))
                            .simplify();
                        let off64 = eval_addr_expr64(b, &off_expr, &addr_env0)?;
                        Ok(rebase_global_u64(b, self.base, off64))
                    })?;

                    let addr_env1 = SimtAddrEnv::new()
                        .with_k(self.k_val64)
                        .with_n(self.n_val64)
                        .with_batch(SimtVal64::Const(0))
                        .with_row(SimtVal64::U32(row))
                        .with_k_group(SimtVal64::U32(blk))
                        .with_col_k(SimtVal64::U32(col1));

                    let extract_packed_code = |addr_env: &SimtAddrEnv<B>| -> Result<B::U32, String> {
                        let mut acc: Option<B::U32> = None;
                        for (cp_idx, p) in row_layout.planes.iter().enumerate() {
                            if let RowPlaneContent::Codes { shift, bits } = p.content {
                                let (addr, bit_shift_expr) = self.view.resolve_code_element(
                                    AddrExpr64::Const(0),
                                    AddrExpr64::param(AddrParam::Row),
                                    AddrExpr64::param(AddrParam::ColK),
                                    cp_idx,
                                )?;
                                let off64 = eval_addr_expr64(b, &addr.byte_offset, addr_env)?;
                                let bit_shift =
                                    eval_addr_expr64(b, &bit_shift_expr, addr_env)?.low_u32(b);
                                let (c_base, c_off) = rebase_global_u64(b, self.base, off64);
                                let byte = b.ld_global_u8(c_base, c_off);
                                let mask = if bits == 8 { 0xFFu32 } else { (1u32 << bits) - 1 };
                                let piece =
                                    b.and_u32(b.shr_u32(byte, bit_shift), b.const_u32(mask));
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
                        acc.ok_or_else(|| {
                            format!(
                                "PackedRows format '{}' has no Codes row planes",
                                self.format.name()
                            )
                        })
                    };
                    let r0 = extract_packed_code(&addr_env0)?;
                    let r1 = extract_packed_code(&addr_env1)?;
                    (scale_parts, r0, r1)
                }
            }
            RepresentationKind::External(_) | RepresentationKind::Packed(_) => {
                let blk_addr = self.view.resolve_tile_and_lane(
                    AddrExpr64::Const(0),
                    AddrExpr64::param(AddrParam::Row),
                    AddrExpr64::param(AddrParam::KGroup),
                    0,
                )?;
                let blk_off64 = eval_addr_expr64(b, &blk_addr.byte_offset, &addr_env0)?;
                let blk_base = b.add_base_u64(self.base, blk_off64.into_u64(b));

                let scale_parts = decode_scale_parts(b, planes.scale_layout, sub, |pkt_off| {
                    Ok((blk_base, b.const_u32(u32::from(pkt_off))))
                })?;

                let extract_ext_code = |elem_in_blk: B::U32| -> Result<B::U32, String> {
                    let low_plane_off = b.const_u32(u32::from(planes.low_bits_offset));
                    let lo = extract_block_plane_bits(
                        b,
                        blk_base,
                        low_plane_off,
                        planes.low_bits_width,
                        planes.nibble_order,
                        elem_in_blk,
                    )?;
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
                        Ok(b.or_u32(
                            lo,
                            b.shl_u32(hi, b.const_u32(u32::from(planes.low_bits_width))),
                        ))
                    } else {
                        Ok(lo)
                    }
                };
                let r0 = extract_ext_code(elem0_in_blk)?;
                let r1 = extract_ext_code(elem1_in_blk)?;
                (scale_parts, r0, r1)
            }
            RepresentationKind::Dense(dt) => {
                return Err(format!(
                    "QuantizedRowReader cannot decode dense format '{}' ({dt:?})",
                    self.format.name()
                ));
            }
        };

        let code0 = decode_raw_or_grid_code_f32(b, planes.code_semantics, raw0)?;
        let code1 = decode_raw_or_grid_code_f32(b, planes.code_semantics, raw1)?;
        let v0 = match scale_parts.bias {
            Some(bias) => b.fma_f32(scale_parts.scale, code0, bias),
            None => b.mul_f32(scale_parts.scale, code0),
        };
        let v1 = match scale_parts.bias {
            Some(bias) => b.fma_f32(scale_parts.scale, code1, bias),
            None => b.mul_f32(scale_parts.scale, code1),
        };
        Ok((v0, v1))
    }

    /// Vectorized code-chunk loader: loads `chunk_elems` contiguous-in-K raw codes
    /// starting at `(global_r, chunk_k0)` (within a single sub-block `blk`) using
    /// hoisted 64-bit base addresses and `v4.u32` / `v2.u32` / `u32` coalesced loads
    /// whenever the physical layout permits, falling back to element-wise extraction
    /// only for irregular layouts.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn load_chunk_raw_codes(
        &self,
        b: &B,
        planes: &BlockPlaneLayout,
        global_r: B::U32,
        blk: B::U32,
        chunk_k0: B::U32,
        chunk_elems: u32,
        blk_base_opt: Option<B::U64>,
    ) -> Result<Vec<B::U32>, String> {
        let gcd_u32 = |mut a: u32, mut c: u32| -> u32 {
            while c != 0 {
                let t = a % c;
                a = c;
                c = t;
            }
            a
        };
        let n = chunk_elems as usize;
        let zero_u = b.const_u32(0);

        match self.format.kind() {
            RepresentationKind::PackedRows(row_layout) => {
                if let Some(grid_blk) = PackedRowsGridBlock::new(
                    b,
                    &self.format,
                    row_layout,
                    &self.view,
                    self.base,
                    AddrExpr64::Const(0),
                    SimtVal64::Const(0),
                    self.k_val64,
                    self.n_val64,
                    SimtVal64::U32(global_r),
                    blk,
                )? {
                    let elems_per_block = self.format.elems_per_block();
                    let elem0_in_blk = b.and_u32(chunk_k0, b.const_u32(elems_per_block - 1));
                    let mut vals = Vec::with_capacity(n);
                    if chunk_elems % 8 == 0 {
                        let base_entry = b.shr_u32(elem0_in_blk, b.const_u32(3));
                        for g in 0..(chunk_elems / 8) {
                            let entry_in_pkt = if g == 0 {
                                base_entry
                            } else {
                                b.add_u32(base_entry, b.const_u32(g))
                            };
                            let raw_entry = grid_blk.load_entry(b, entry_in_pkt)?;
                            for lane in 0..8u32 {
                                vals.push(grid_blk.decode_lane_i32(
                                    b,
                                    raw_entry,
                                    b.const_u32(lane),
                                )?);
                            }
                        }
                    } else {
                        for e in 0..chunk_elems {
                            let elem_e = if e == 0 {
                                elem0_in_blk
                            } else {
                                b.add_u32(elem0_in_blk, b.const_u32(e))
                            };
                            let entry_in_pkt = b.shr_u32(elem_e, b.const_u32(3));
                            let lane = b.and_u32(elem_e, b.const_u32(7));
                            let raw_entry = grid_blk.load_entry(b, entry_in_pkt)?;
                            vals.push(grid_blk.decode_lane_i32(b, raw_entry, lane)?);
                        }
                    }
                    return Ok(vals);
                }
                let mut acc: Option<Vec<B::U32>> = None;
                for (cp_idx, p) in row_layout.planes.iter().enumerate() {
                    let RowPlaneContent::Codes { shift, bits } = p.content else {
                        continue;
                    };
                    let mask = if bits == 8 { 0xFFu32 } else { (1u32 << bits) - 1 };
                    let mask_u = b.const_u32(mask);

                    let plane_vals: Vec<B::U32> = if row_layout.layout == Layout::Rows16
                        && matches!(bits, 2 | 4 | 8)
                        && (chunk_elems * bits) % 32 == 0
                    {
                        let chunk_bytes = (chunk_elems * bits) / 8;
                        let mut rel_align = gcd_u32(chunk_bytes, p.bytes_per_group);
                        for prev in &row_layout.planes[..cp_idx] {
                            rel_align = gcd_u32(rel_align, prev.bytes_per_group);
                        }
                        let align = proven_tensor_load_align(self.env, self.tensor, rel_align);
                        let addr_env = SimtAddrEnv::new()
                            .with_k(self.k_val64)
                            .with_n(self.n_val64)
                            .with_batch(SimtVal64::Const(0))
                            .with_row(SimtVal64::U32(global_r))
                            .with_k_group(SimtVal64::U32(blk))
                            .with_col_k(SimtVal64::U32(chunk_k0));
                        let (addr, _bit_shift) = self.view.resolve_code_element(
                            AddrExpr64::Const(0),
                            AddrExpr64::param(AddrParam::Row),
                            AddrExpr64::param(AddrParam::ColK),
                            cp_idx,
                        )?;
                        let off64 = eval_addr_expr64(b, &addr.byte_offset, &addr_env)?;
                        let (c_base, c_off) = rebase_global_u64(b, self.base, off64);
                        let words =
                            load_code_words_u32(b, c_base, c_off, (chunk_bytes / 4) as usize, align);
                        let elems_per_word = 32 / bits;
                        let mut vals = Vec::with_capacity(n);
                        for w in words {
                            for e in 0..elems_per_word {
                                let v = if e == 0 {
                                    b.and_u32(w, mask_u)
                                } else {
                                    b.and_u32(b.shr_u32(w, b.const_u32(e * bits)), mask_u)
                                };
                                vals.push(v);
                            }
                        }
                        vals
                    } else if row_layout.layout == Layout::Mma16
                        && !row_layout.fp4_mma
                        && matches!(chunk_elems, 8 | 16 | 32)
                        && matches!(bits, 2 | 4 | 8)
                    {
                        // In `Layout::Mma16`, `row_lo = global_r & !8` has `r_hi == 0` so
                        // `resolve_code_element(row_lo, step_k0)` lands at `frag_byte(kg=0, step=step0)`.
                        let num_steps = if chunk_elems == 8 { 1 } else { chunk_elems / 16 }; // 1 or 2
                        let load_bytes = num_steps * bits; // 2, 4, 8, or 16
                        let mut rel_align = gcd_u32(load_bytes, p.bytes_per_group);
                        for prev in &row_layout.planes[..cp_idx] {
                            rel_align = gcd_u32(rel_align, prev.bytes_per_group);
                        }
                        let align = proven_tensor_load_align(self.env, self.tensor, rel_align);
                        let align_u16 = if load_bytes == 2
                            && rel_align >= 2
                            && super::contract_pipeline::tensor_base_aligned_16b_proven(
                                self.env,
                                self.tensor,
                            ) {
                            self.env.record_used_origin_aligned_16b(self.tensor);
                            2u32
                        } else {
                            align
                        };
                        let load_u16 = |b: &B, base: B::U64, off: B::U32| -> B::U32 {
                            if align_u16 >= 2 {
                                b.ld_global_u16_zext(base, off)
                            } else {
                                let b0 = b.ld_global_u8(base, off);
                                let b1 = b.ld_global_u8(base, b.add_u32(off, b.const_u32(1)));
                                b.or_u32(b0, b.shl_u32(b1, b.const_u32(8)))
                            }
                        };

                        let row_lo = b.and_u32(global_r, b.const_u32(!8u32));
                        let r_hi = b.and_u32(b.shr_u32(global_r, b.const_u32(3)), b.const_u32(1));
                        let r_hi_shift = b.shl_u32(r_hi, b.const_u32(bits.trailing_zeros()));
                        let step_k0 = if chunk_elems == 8 {
                            b.and_u32(chunk_k0, b.const_u32(!15u32))
                        } else {
                            chunk_k0
                        };
                        let addr_env = SimtAddrEnv::new()
                            .with_k(self.k_val64)
                            .with_n(self.n_val64)
                            .with_batch(SimtVal64::Const(0))
                            .with_row(SimtVal64::U32(row_lo))
                            .with_k_group(SimtVal64::U32(blk))
                            .with_col_k(SimtVal64::U32(step_k0));
                        let (addr, _bit_shift) = self.view.resolve_code_element(
                            AddrExpr64::Const(0),
                            AddrExpr64::param(AddrParam::Row),
                            AddrExpr64::param(AddrParam::ColK),
                            cp_idx,
                        )?;
                        let off64 = eval_addr_expr64(b, &addr.byte_offset, &addr_env)?;
                        let (c_base, c_off0) = rebase_global_u64(b, self.base, off64);
                        let lane_stride = 4 * bits;
                        let mut vals = vec![zero_u; n];

                        if chunk_elems == 8 {
                            let k_half =
                                b.and_u32(b.shr_u32(chunk_k0, b.const_u32(3)), b.const_u32(1));
                            let shift_base = b.add_u32(
                                r_hi_shift,
                                b.shl_u32(k_half, b.const_u32(bits.trailing_zeros() + 1)),
                            );
                            for kg in 0..4u32 {
                                let off = if kg == 0 {
                                    c_off0
                                } else {
                                    b.add_u32(c_off0, b.const_u32(kg * lane_stride))
                                };
                                match bits {
                                    4 => {
                                        let w = load_code_words_u32(b, c_base, off, 1, align)[0];
                                        let ws = b.shr_u32(w, shift_base);
                                        vals[(2 * kg) as usize] = b.and_u32(ws, mask_u);
                                        vals[(2 * kg + 1) as usize] =
                                            b.and_u32(b.shr_u32(ws, b.const_u32(16)), mask_u);
                                    }
                                    8 => {
                                        let v = load_code_words_u32(b, c_base, off, 2, align);
                                        vals[(2 * kg) as usize] =
                                            b.and_u32(b.shr_u32(v[0], shift_base), mask_u);
                                        vals[(2 * kg + 1) as usize] =
                                            b.and_u32(b.shr_u32(v[1], shift_base), mask_u);
                                    }
                                    2 => {
                                        let ws = b.shr_u32(load_u16(b, c_base, off), shift_base);
                                        vals[(2 * kg) as usize] = b.and_u32(ws, mask_u);
                                        vals[(2 * kg + 1) as usize] =
                                            b.and_u32(b.shr_u32(ws, b.const_u32(8)), mask_u);
                                    }
                                    _ => unreachable!(),
                                }
                            }
                        } else {
                            let c_4 = b.const_u32(4);
                            let c_8 = b.const_u32(8);
                            let c_12 = b.const_u32(12);
                            let c_16 = b.const_u32(16);
                            let c_24 = b.const_u32(24);
                            for kg in 0..4u32 {
                                let off = if kg == 0 {
                                    c_off0
                                } else {
                                    b.add_u32(c_off0, b.const_u32(kg * lane_stride))
                                };
                                match (bits, num_steps) {
                                    (4, 2) => {
                                        let v = load_code_words_u32(b, c_base, off, 2, align);
                                        for s in 0..2usize {
                                            let ws = b.shr_u32(v[s], r_hi_shift);
                                            let base_i = s * 16 + (2 * kg) as usize;
                                            vals[base_i] = b.and_u32(ws, mask_u);
                                            vals[base_i + 1] =
                                                b.and_u32(b.shr_u32(ws, c_16), mask_u);
                                            vals[base_i + 8] =
                                                b.and_u32(b.shr_u32(ws, c_8), mask_u);
                                            vals[base_i + 9] =
                                                b.and_u32(b.shr_u32(ws, c_24), mask_u);
                                        }
                                    }
                                    (4, 1) => {
                                        let w = load_code_words_u32(b, c_base, off, 1, align)[0];
                                        let ws = b.shr_u32(w, r_hi_shift);
                                        let base_i = (2 * kg) as usize;
                                        vals[base_i] = b.and_u32(ws, mask_u);
                                        vals[base_i + 1] =
                                            b.and_u32(b.shr_u32(ws, c_16), mask_u);
                                        vals[base_i + 8] =
                                            b.and_u32(b.shr_u32(ws, c_8), mask_u);
                                        vals[base_i + 9] =
                                            b.and_u32(b.shr_u32(ws, c_24), mask_u);
                                    }
                                    (8, 2) => {
                                        let v = load_code_words_u32(b, c_base, off, 4, align);
                                        for s in 0..2usize {
                                            let w_lo = b.shr_u32(v[s * 2], r_hi_shift);
                                            let w_hi = b.shr_u32(v[s * 2 + 1], r_hi_shift);
                                            let base_i = s * 16 + (2 * kg) as usize;
                                            vals[base_i] = b.and_u32(w_lo, mask_u);
                                            vals[base_i + 1] = b.and_u32(w_hi, mask_u);
                                            vals[base_i + 8] =
                                                b.and_u32(b.shr_u32(w_lo, c_16), mask_u);
                                            vals[base_i + 9] =
                                                b.and_u32(b.shr_u32(w_hi, c_16), mask_u);
                                        }
                                    }
                                    (8, 1) => {
                                        let v = load_code_words_u32(b, c_base, off, 2, align);
                                        let w_lo = b.shr_u32(v[0], r_hi_shift);
                                        let w_hi = b.shr_u32(v[1], r_hi_shift);
                                        let base_i = (2 * kg) as usize;
                                        vals[base_i] = b.and_u32(w_lo, mask_u);
                                        vals[base_i + 1] = b.and_u32(w_hi, mask_u);
                                        vals[base_i + 8] =
                                            b.and_u32(b.shr_u32(w_lo, c_16), mask_u);
                                        vals[base_i + 9] =
                                            b.and_u32(b.shr_u32(w_hi, c_16), mask_u);
                                    }
                                    (2, 2) => {
                                        let w32 = load_code_words_u32(b, c_base, off, 1, align)[0];
                                        for s in 0..2usize {
                                            let w_s = if s == 0 {
                                                w32
                                            } else {
                                                b.shr_u32(w32, c_16)
                                            };
                                            let ws = b.shr_u32(w_s, r_hi_shift);
                                            let base_i = s * 16 + (2 * kg) as usize;
                                            vals[base_i] = b.and_u32(ws, mask_u);
                                            vals[base_i + 1] =
                                                b.and_u32(b.shr_u32(ws, c_8), mask_u);
                                            vals[base_i + 8] =
                                                b.and_u32(b.shr_u32(ws, c_4), mask_u);
                                            vals[base_i + 9] =
                                                b.and_u32(b.shr_u32(ws, c_12), mask_u);
                                        }
                                    }
                                    (2, 1) => {
                                        let ws = b.shr_u32(load_u16(b, c_base, off), r_hi_shift);
                                        let base_i = (2 * kg) as usize;
                                        vals[base_i] = b.and_u32(ws, mask_u);
                                        vals[base_i + 1] =
                                            b.and_u32(b.shr_u32(ws, c_8), mask_u);
                                        vals[base_i + 8] =
                                            b.and_u32(b.shr_u32(ws, c_4), mask_u);
                                        vals[base_i + 9] =
                                            b.and_u32(b.shr_u32(ws, c_12), mask_u);
                                    }
                                    _ => unreachable!(),
                                }
                            }
                        }
                        vals
                    } else if row_layout.layout == Layout::Mma16
                        && row_layout.fp4_mma
                        && bits == 4
                        && chunk_elems <= 32
                        && chunk_elems % 8 == 0
                    {
                        let mut rel_align = gcd_u32(4, p.bytes_per_group);
                        for prev in &row_layout.planes[..cp_idx] {
                            rel_align = gcd_u32(rel_align, prev.bytes_per_group);
                        }
                        let align = proven_tensor_load_align(self.env, self.tensor, rel_align);
                        let addr_env = SimtAddrEnv::new()
                            .with_k(self.k_val64)
                            .with_n(self.n_val64)
                            .with_batch(SimtVal64::Const(0))
                            .with_row(SimtVal64::U32(global_r))
                            .with_k_group(SimtVal64::U32(blk))
                            .with_col_k(SimtVal64::U32(chunk_k0));
                        let (addr, _bit_shift) = self.view.resolve_code_element(
                            AddrExpr64::Const(0),
                            AddrExpr64::param(AddrParam::Row),
                            AddrExpr64::param(AddrParam::ColK),
                            cp_idx,
                        )?;
                        let off64 = eval_addr_expr64(b, &addr.byte_offset, &addr_env)?;
                        let (c_base, c_off0) = rebase_global_u64(b, self.base, off64);
                        let mut vals = Vec::with_capacity(n);
                        for g in 0..(chunk_elems / 8) {
                            let off = if g == 0 {
                                c_off0
                            } else {
                                b.add_u32(c_off0, b.const_u32(g * 16))
                            };
                            let w = load_code_words_u32(b, c_base, off, 1, align)[0];
                            for nib in 0..8u32 {
                                let v = if nib == 0 {
                                    b.and_u32(w, mask_u)
                                } else {
                                    b.and_u32(b.shr_u32(w, b.const_u32(nib * 4)), mask_u)
                                };
                                vals.push(v);
                            }
                        }
                        vals
                    } else {
                        let (addr, bit_shift_expr) = self.view.resolve_code_element(
                            AddrExpr64::Const(0),
                            AddrExpr64::param(AddrParam::Row),
                            AddrExpr64::param(AddrParam::ColK),
                            cp_idx,
                        )?;
                        let mut vals = Vec::with_capacity(n);
                        for e in 0..chunk_elems {
                            let g_k = if e == 0 {
                                chunk_k0
                            } else {
                                b.add_u32(chunk_k0, b.const_u32(e))
                            };
                            let e_env = SimtAddrEnv::new()
                                .with_k(self.k_val64)
                                .with_n(self.n_val64)
                                .with_batch(SimtVal64::Const(0))
                                .with_row(SimtVal64::U32(global_r))
                                .with_k_group(SimtVal64::U32(blk))
                                .with_col_k(SimtVal64::U32(g_k));
                            let off64 = eval_addr_expr64(b, &addr.byte_offset, &e_env)?;
                            let bit_shift =
                                eval_addr_expr64(b, &bit_shift_expr, &e_env)?.low_u32(b);
                            let (c_base, c_off) = rebase_global_u64(b, self.base, off64);
                            let byte = b.ld_global_u8(c_base, c_off);
                            vals.push(b.and_u32(b.shr_u32(byte, bit_shift), mask_u));
                        }
                        vals
                    };

                    let shifted_vals: Vec<B::U32> = if shift == 0 {
                        plane_vals
                    } else {
                        let sh_u = b.const_u32(shift);
                        plane_vals
                            .into_iter()
                            .map(|v| b.shl_u32(v, sh_u))
                            .collect()
                    };
                    acc = Some(match acc {
                        None => shifted_vals,
                        Some(prev) => prev
                            .into_iter()
                            .zip(shifted_vals)
                            .map(|(a, c)| b.or_u32(a, c))
                            .collect(),
                    });
                }
                acc.ok_or_else(|| {
                    format!(
                        "PackedRows format '{}' has no Codes row planes",
                        self.format.name()
                    )
                })
            }
            RepresentationKind::External(_) | RepresentationKind::Packed(_) => {
                let blk_base = blk_base_opt.ok_or_else(|| {
                    format!(
                        "QuantizedRowReader missing blk_base for '{}'",
                        self.format.name()
                    )
                })?;
                let elems_per_block = self.format.elems_per_block();
                let elem_base_in_blk = b.and_u32(chunk_k0, b.const_u32(elems_per_block - 1));
                let blk_bytes = self.format.bytes_per_block();

                let load_ext_plane = |plane_off_const: u16,
                                      bit_width: u8,
                                      order: NibbleOrder|
                 -> Result<Vec<B::U32>, String> {
                    let w_bits = u32::from(bit_width);
                    let mask = if w_bits == 8 { 0xFFu32 } else { (1u32 << w_bits) - 1 };
                    let mask_u = b.const_u32(mask);
                    match order {
                        NibbleOrder::Sequential
                            if matches!(bit_width, 2 | 4 | 8)
                                && (chunk_elems * w_bits) % 32 == 0 =>
                        {
                            let chunk_bytes = (chunk_elems * w_bits) / 8;
                            let rel_align = gcd_u32(
                                gcd_u32(blk_bytes, u32::from(plane_off_const)),
                                chunk_bytes,
                            );
                            let align = proven_tensor_load_align(self.env, self.tensor, rel_align);
                            let elem_bytes_shift = 3 - w_bits.trailing_zeros();
                            let elem_byte_off = if elem_bytes_shift == 0 {
                                elem_base_in_blk
                            } else {
                                b.shr_u32(elem_base_in_blk, b.const_u32(elem_bytes_shift))
                            };
                            let start_off = if plane_off_const == 0 {
                                elem_byte_off
                            } else {
                                b.add_u32(b.const_u32(u32::from(plane_off_const)), elem_byte_off)
                            };
                            let words = load_code_words_u32(
                                b,
                                blk_base,
                                start_off,
                                (chunk_bytes / 4) as usize,
                                align,
                            );
                            let elems_per_word = 32 / w_bits;
                            let mut vals = Vec::with_capacity(n);
                            for w in words {
                                for e in 0..elems_per_word {
                                    let v = if e == 0 {
                                        b.and_u32(w, mask_u)
                                    } else {
                                        b.and_u32(b.shr_u32(w, b.const_u32(e * w_bits)), mask_u)
                                    };
                                    vals.push(v);
                                }
                            }
                            Ok(vals)
                        }
                        NibbleOrder::SplitHalves { half_elems }
                            if matches!(bit_width, 1 | 2 | 4)
                                && u32::from(half_elems) >= chunk_elems
                                && chunk_elems % 4 == 0 =>
                        {
                            let slice_elems = u32::from(half_elems);
                            let lanes_per_byte = 8u32 / w_bits;
                            let pair_elems = lanes_per_byte * slice_elems;
                            let chunk_idx =
                                b.shr_u32(elem_base_in_blk, b.const_u32(pair_elems.trailing_zeros()));
                            let in_pair = b.and_u32(elem_base_in_blk, b.const_u32(pair_elems - 1));
                            let slice =
                                b.shr_u32(in_pair, b.const_u32(slice_elems.trailing_zeros()));
                            let lane = b.and_u32(in_pair, b.const_u32(slice_elems - 1));
                            let byte_off = b.add_u32(
                                b.const_u32(u32::from(plane_off_const)),
                                b.add_u32(
                                    b.shl_u32(chunk_idx, b.const_u32(slice_elems.trailing_zeros())),
                                    lane,
                                ),
                            );
                            let rel_align = gcd_u32(
                                gcd_u32(blk_bytes, u32::from(plane_off_const)),
                                chunk_elems,
                            );
                            let align = proven_tensor_load_align(self.env, self.tensor, rel_align);
                            let words = load_code_words_u32(
                                b,
                                blk_base,
                                byte_off,
                                (chunk_elems / 4) as usize,
                                align,
                            );
                            let shift = if w_bits == 1 {
                                slice
                            } else {
                                b.shl_u32(slice, b.const_u32(w_bits.trailing_zeros()))
                            };
                            let mut vals = Vec::with_capacity(n);
                            for w in words {
                                let ws = b.shr_u32(w, shift);
                                for byte_i in 0..4u32 {
                                    let v = if byte_i == 0 {
                                        b.and_u32(ws, mask_u)
                                    } else {
                                        b.and_u32(b.shr_u32(ws, b.const_u32(byte_i * 8)), mask_u)
                                    };
                                    vals.push(v);
                                }
                            }
                            Ok(vals)
                        }
                        _ => {
                            let plane_off = b.const_u32(u32::from(plane_off_const));
                            let mut vals = Vec::with_capacity(n);
                            for e in 0..chunk_elems {
                                let elem_idx = if e == 0 {
                                    elem_base_in_blk
                                } else {
                                    b.add_u32(elem_base_in_blk, b.const_u32(e))
                                };
                                vals.push(extract_block_plane_bits(
                                    b, blk_base, plane_off, bit_width, order, elem_idx,
                                )?);
                            }
                            Ok(vals)
                        }
                    }
                };

                let lo = load_ext_plane(
                    planes.low_bits_offset,
                    planes.low_bits_width,
                    planes.nibble_order,
                )?;
                if let Some(ho) = planes.high_bits_offset.filter(|_| planes.high_bits_width > 0) {
                    let hi = load_ext_plane(ho, planes.high_bits_width, planes.high_bits_order)?;
                    let sh = b.const_u32(u32::from(planes.low_bits_width));
                    Ok(lo
                        .into_iter()
                        .zip(hi)
                        .map(|(l, h)| b.or_u32(l, b.shl_u32(h, sh)))
                        .collect())
                } else {
                    Ok(lo)
                }
            }
            RepresentationKind::Dense(dt) => Err(format!(
                "QuantizedRowReader cannot decode dense format '{}' ({dt:?})",
                self.format.name()
            )),
        }
    }

    /// Cooperatively decode quantized weight tile `B[tile_n_origin..+eff_tile_n, k_origin..+eff_tile_k]`
    /// into shared memory (`smem_base`) as packed `F16` or `BF16` `u32` words (`st_shared_u32`),
    /// zero-padding any out-of-bounds `(row >= global_n || col >= global_k)` entries.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_tile_to_smem_fp(
        &self,
        b: &B,
        smem_base: B::U32,
        tile_n_origin: B::U32,
        k_origin: B::U32,
        eff_tile_n: u32,
        eff_tile_k: u32,
        global_n: B::U32,
        global_k: B::U32,
        target_elem: MmaElem,
        padded_row_stride_bytes: u32,
        block_threads: u32,
        tid: B::U32,
    ) -> Result<(), String> {
        if !matches!(target_elem, MmaElem::F16 | MmaElem::BF16) {
            return Err(format!(
                "QuantizedRowReader::decode_tile_to_smem_fp requires F16 or BF16 target, got {target_elem:?}"
            ));
        }
        if eff_tile_k % 2 != 0 {
            return Err(format!(
                "QuantizedRowReader::decode_tile_to_smem_fp requires even tile_k, got {eff_tile_k}"
            ));
        }

        let planes = self.format.planes().ok_or_else(|| {
            format!(
                "QuantizedRowReader requires BlockPlaneLayout for '{}'",
                self.format.name()
            )
        })?;
        let elems_per_block = self.format.elems_per_block();
        let group_elems = u32::from(planes.group_elems);
        let zero_u = b.const_u32(0);
        let zero_f = b.const_f32(0.0);
        let stride_u = b.const_u32(padded_row_stride_bytes);

        // Vectorized sub-block path: decode each `(row, work_elems)` chunk with 1x scale decode
        // and coalesced `u32`/`v2.u32`/`v4.u32` code loads instead of 2-elem scalar `ld_global_u8`.
        let max_chunk = eff_tile_k.min(group_elems);
        if elems_per_block.is_power_of_two()
            && group_elems.is_power_of_two()
            && elems_per_block >= group_elems
            && eff_tile_k.is_power_of_two()
            && max_chunk >= 8
            && eff_tile_k % max_chunk == 0
        {
            let mut work_elems = max_chunk;
            while work_elems > 8 && eff_tile_n * (eff_tile_k / work_elems) < block_threads {
                work_elems /= 2;
            }
            let chunks_per_row = eff_tile_k / work_elems;
            let total_chunks = eff_tile_n * chunks_per_row;
            let num_sub = elems_per_block / group_elems;
            let elems_shift = elems_per_block.trailing_zeros();
            let group_shift = group_elems.trailing_zeros();
            let exact_k = matches!(self.k_val64, SimtVal64::Const(k) if k % u64::from(eff_tile_k) == 0);
            let cpr_u = b.const_u32(chunks_per_row);

            let mut chunk_idx_base = 0u32;
            while chunk_idx_base < total_chunks {
                let c_idx = if chunk_idx_base == 0 {
                    tid
                } else {
                    b.add_u32(tid, b.const_u32(chunk_idx_base))
                };
                let emit_chunk = |b: &B| -> Result<(), String> {
                    let (local_r, local_c) = if chunks_per_row == 1 {
                        (c_idx, zero_u)
                    } else if chunks_per_row.is_power_of_two() {
                        (
                            b.shr_u32(c_idx, b.const_u32(chunks_per_row.trailing_zeros())),
                            b.and_u32(c_idx, b.const_u32(chunks_per_row - 1)),
                        )
                    } else {
                        (
                            b.cvt_u64_to_u32(b.div_u64(
                                b.cvt_u32_to_u64(c_idx),
                                b.const_u64(u64::from(chunks_per_row)),
                            )),
                            b.rem_u32(c_idx, cpr_u),
                        )
                    };
                    let global_r = b.add_u32(tile_n_origin, local_r);
                    let local_k0 = if chunks_per_row == 1 {
                        zero_u
                    } else {
                        b.shl_u32(local_c, b.const_u32(work_elems.trailing_zeros()))
                    };
                    let global_k0 = if chunks_per_row == 1 {
                        k_origin
                    } else {
                        b.add_u32(k_origin, local_k0)
                    };
                    let smem_chunk_base = b.add_u32(
                        smem_base,
                        if chunks_per_row == 1 {
                            b.mul_u32(local_r, stride_u)
                        } else {
                            b.add_u32(
                                b.mul_u32(local_r, stride_u),
                                b.shl_u32(local_k0, b.const_u32(1)),
                            )
                        },
                    );

                    let in_r = b.cmp_u32(SimtCmp::Lt, global_r, global_n);
                    let in_any = if exact_k {
                        in_r
                    } else {
                        b.and_pred(in_r, b.cmp_u32(SimtCmp::Lt, global_k0, global_k))
                    };

                    b.if_else(
                        in_any,
                        |b| {
                            let blk = b.shr_u32(global_k0, b.const_u32(elems_shift));
                            let sub = if num_sub == 1 {
                                zero_u
                            } else {
                                b.and_u32(
                                    b.shr_u32(global_k0, b.const_u32(group_shift)),
                                    b.const_u32(num_sub - 1),
                                )
                            };
                            let addr_env = SimtAddrEnv::new()
                                .with_k(self.k_val64)
                                .with_n(self.n_val64)
                                .with_batch(SimtVal64::Const(0))
                                .with_row(SimtVal64::U32(global_r))
                                .with_k_group(SimtVal64::U32(blk))
                                .with_col_k(SimtVal64::U32(global_k0));

                            let (scale_parts, blk_base_opt) = match self.format.kind() {
                                RepresentationKind::PackedRows(row_layout) => {
                                    let sp = if let Some(grid_blk) = PackedRowsGridBlock::new(
                                        b,
                                        &self.format,
                                        row_layout,
                                        &self.view,
                                        self.base,
                                        AddrExpr64::Const(0),
                                        SimtVal64::Const(0),
                                        self.k_val64,
                                        self.n_val64,
                                        SimtVal64::U32(global_r),
                                        blk,
                                    )? {
                                        grid_blk.decode_scale_parts(b, planes, sub)?
                                    } else {
                                        decode_scale_parts(b, planes.scale_layout, sub, |pkt_off| {
                                            let (rp_idx, in_share) =
                                                resolve_packed_rows_packet_offset(
                                                    row_layout, pkt_off,
                                                )?;
                                            let addr = self.view.resolve_tile_and_lane(
                                                AddrExpr64::Const(0),
                                                AddrExpr64::param(AddrParam::Row),
                                                AddrExpr64::param(AddrParam::KGroup),
                                                rp_idx,
                                            )?;
                                            let off_expr = addr
                                                .byte_offset
                                                .add(AddrExpr64::Const(u64::from(in_share)))
                                                .simplify();
                                            let off64 =
                                                eval_addr_expr64(b, &off_expr, &addr_env)?;
                                            Ok(rebase_global_u64(b, self.base, off64))
                                        })?
                                    };
                                    (sp, None)
                                }
                                RepresentationKind::External(_) | RepresentationKind::Packed(_) => {
                                    let blk_addr = self.view.resolve_tile_and_lane(
                                        AddrExpr64::Const(0),
                                        AddrExpr64::param(AddrParam::Row),
                                        AddrExpr64::param(AddrParam::KGroup),
                                        0,
                                    )?;
                                    let blk_off64 =
                                        eval_addr_expr64(b, &blk_addr.byte_offset, &addr_env)?;
                                    let blk_base =
                                        b.add_base_u64(self.base, blk_off64.into_u64(b));
                                    let sp =
                                        decode_scale_parts(b, planes.scale_layout, sub, |pkt_off| {
                                            Ok((blk_base, b.const_u32(u32::from(pkt_off))))
                                        })?;
                                    (sp, Some(blk_base))
                                }
                                RepresentationKind::Dense(dt) => {
                                    return Err(format!(
                                        "QuantizedRowReader cannot decode dense format '{}' ({dt:?})",
                                        self.format.name()
                                    ));
                                }
                            };

                            let raw_codes = self.load_chunk_raw_codes(
                                b,
                                planes,
                                global_r,
                                blk,
                                global_k0,
                                work_elems,
                                blk_base_opt,
                            )?;

                            for p in 0..(work_elems / 2) {
                                let e0 = p * 2;
                                let e1 = e0 + 1;
                                let c0 = decode_raw_or_grid_code_f32(
                                    b,
                                    planes.code_semantics,
                                    raw_codes[e0 as usize],
                                )?;
                                let c1 = decode_raw_or_grid_code_f32(
                                    b,
                                    planes.code_semantics,
                                    raw_codes[e1 as usize],
                                )?;
                                let mut v0 = match scale_parts.bias {
                                    Some(bias) => b.fma_f32(scale_parts.scale, c0, bias),
                                    None => b.mul_f32(scale_parts.scale, c0),
                                };
                                let mut v1 = match scale_parts.bias {
                                    Some(bias) => b.fma_f32(scale_parts.scale, c1, bias),
                                    None => b.mul_f32(scale_parts.scale, c1),
                                };
                                if !exact_k {
                                    if e0 > 0 {
                                        let in_k0 = b.cmp_u32(
                                            SimtCmp::Lt,
                                            b.add_u32(global_k0, b.const_u32(e0)),
                                            global_k,
                                        );
                                        v0 = b.selp_f32(v0, zero_f, in_k0);
                                    }
                                    let in_k1 = b.cmp_u32(
                                        SimtCmp::Lt,
                                        b.add_u32(global_k0, b.const_u32(e1)),
                                        global_k,
                                    );
                                    v1 = b.selp_f32(v1, zero_f, in_k1);
                                }
                                let packed = match target_elem {
                                    MmaElem::F16 => b.pack_f32x2_to_f16x2_u32(v0, v1)?,
                                    MmaElem::BF16 => b.pack_f32x2_to_bf16x2_u32(v0, v1)?,
                                    _ => unreachable!(),
                                };
                                let smem_off = if p == 0 {
                                    smem_chunk_base
                                } else {
                                    b.add_u32(smem_chunk_base, b.const_u32(p * 4))
                                };
                                b.st_shared_u32(smem_off, packed);
                            }
                            Ok(())
                        },
                        |b| {
                            for p in 0..(work_elems / 2) {
                                let smem_off = if p == 0 {
                                    smem_chunk_base
                                } else {
                                    b.add_u32(smem_chunk_base, b.const_u32(p * 4))
                                };
                                b.st_shared_u32(smem_off, zero_u);
                            }
                            Ok(())
                        },
                    )?;
                    Ok(())
                };

                if chunk_idx_base + block_threads > total_chunks {
                    let active = b.cmp_u32(SimtCmp::Lt, c_idx, b.const_u32(total_chunks));
                    b.if_else(active, emit_chunk, |_| Ok(()))?;
                } else {
                    emit_chunk(b)?;
                }
                chunk_idx_base += block_threads;
            }
            return Ok(());
        }

        let pairs_per_row = eff_tile_k / 2;
        let total_pairs = eff_tile_n * pairs_per_row;
        let one_u = b.const_u32(1);
        let ppr_u = b.const_u32(pairs_per_row);

        let mut pair_idx_base = 0u32;
        while pair_idx_base < total_pairs {
            let p_idx = if pair_idx_base == 0 {
                tid
            } else {
                b.add_u32(tid, b.const_u32(pair_idx_base))
            };
            let emit_pair = |b: &B| -> Result<(), String> {
                let (local_r, local_p) = if pairs_per_row.is_power_of_two() {
                    (
                        b.shr_u32(p_idx, b.const_u32(pairs_per_row.trailing_zeros())),
                        b.and_u32(p_idx, b.const_u32(pairs_per_row - 1)),
                    )
                } else {
                    (
                        b.cvt_u64_to_u32(b.div_u64(
                            b.cvt_u32_to_u64(p_idx),
                            b.const_u64(u64::from(pairs_per_row)),
                        )),
                        b.rem_u32(p_idx, ppr_u),
                    )
                };
                let global_r = b.add_u32(tile_n_origin, local_r);
                let local_k0 = b.shl_u32(local_p, one_u);
                let global_k0 = b.add_u32(k_origin, local_k0);
                let global_k1 = b.add_u32(global_k0, one_u);

                let in_r = b.cmp_u32(SimtCmp::Lt, global_r, global_n);
                let in_k0 = b.cmp_u32(SimtCmp::Lt, global_k0, global_k);
                let in_k1 = b.cmp_u32(SimtCmp::Lt, global_k1, global_k);
                let in_any = b.and_pred(in_r, in_k0);

                let packed_cell = b.alloc_u32(zero_u);
                b.if_else(
                    in_any,
                    |b| {
                        let (v0, v1_raw) = self.decode_pair_f32(b, global_r, global_k0)?;
                        let v1 = b.selp_f32(v1_raw, zero_f, in_k1);
                        let packed = match target_elem {
                            MmaElem::F16 => b.pack_f32x2_to_f16x2_u32(v0, v1)?,
                            MmaElem::BF16 => b.pack_f32x2_to_bf16x2_u32(v0, v1)?,
                            _ => unreachable!(),
                        };
                        b.assign_u32(packed_cell, packed);
                        Ok(())
                    },
                    |_| Ok(()),
                )?;

                let smem_off = b.add_u32(
                    smem_base,
                    b.add_u32(
                        b.mul_u32(local_r, stride_u),
                        b.shl_u32(local_p, b.const_u32(2)),
                    ),
                );
                b.st_shared_u32(smem_off, packed_cell);
                Ok(())
            };

            if pair_idx_base + block_threads > total_pairs {
                let active = b.cmp_u32(SimtCmp::Lt, p_idx, b.const_u32(total_pairs));
                b.if_else(active, emit_pair, |_| Ok(()))?;
            } else {
                emit_pair(b)?;
            }
            pair_idx_base += block_threads;
        }
        Ok(())
    }

    /// Cooperatively decode an NVFP4 (`CodeSemantics::FloatE2M1` + `DirectUe4m3`,
    /// `group_elems == 16`) weight tile `[eff_tile_n, 16]` into:
    /// - `smem_b_base`: exact signed `i8` codes `E2M1(nib) × 2 ∈ [-12, 12]` packed 4 per `u32`
    /// - `smem_b_scale_base`: `0.5 * decode_ue4m3_to_f32(scale_byte)` (`f32`) per row `r < eff_tile_n`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_nvfp4_tile_to_smem_exact_i8(
        &self,
        b: &B,
        smem_b_base: B::U32,
        smem_b_scale_base: B::U32,
        tile_n_origin: B::U32,
        k_origin: B::U32,
        eff_tile_n: u32,
        eff_tile_k: u32,
        global_n: B::U32,
        global_k: B::U32,
        padded_row_stride_bytes: u32,
        block_threads: u32,
        tid: B::U32,
    ) -> Result<(), String> {
        let planes = self.format.planes().ok_or_else(|| {
            format!(
                "ExactSignedI8Scale2 requires BlockPlaneLayout for '{}'",
                self.format.name()
            )
        })?;
        if planes.code_semantics != CodeSemantics::FloatE2M1 || planes.group_elems != 16 {
            return Err(format!(
                "ExactSignedI8Scale2 requires FloatE2M1 with group_elems=16, got '{}' ({:?}, group={})",
                self.format.name(),
                planes.code_semantics,
                planes.group_elems
            ));
        }
        if eff_tile_k != 16 {
            return Err(format!(
                "ExactSignedI8Scale2 requires tile_k == 16 (matching NVFP4 group_elems), got {eff_tile_k}"
            ));
        }

        let elems_per_block = self.format.elems_per_block();
        let num_sub = elems_per_block / 16;
        let elems_shift = elems_per_block.trailing_zeros();
        let zero_u = b.const_u32(0);
        let zero_f = b.const_f32(0.0);
        let half_f = b.const_f32(0.5);
        let stride_u = b.const_u32(padded_row_stride_bytes);
        let blk = b.shr_u32(k_origin, b.const_u32(elems_shift));
        let sub = if num_sub == 1 {
            zero_u
        } else {
            b.and_u32(
                b.shr_u32(k_origin, b.const_u32(4)),
                b.const_u32(num_sub - 1),
            )
        };

        // Each thread handles one or more rows `r < eff_tile_n`: 4 words (16 x i8) + 1 scale.
        let mut r_base = 0u32;
        while r_base < eff_tile_n {
            let local_r = if r_base == 0 {
                tid
            } else {
                b.add_u32(tid, b.const_u32(r_base))
            };
            let emit_row = |b: &B| -> Result<(), String> {
                let global_r = b.add_u32(tile_n_origin, local_r);
                let in_r = b.cmp_u32(SimtCmp::Lt, global_r, global_n);
                let in_k = b.cmp_u32(SimtCmp::Lt, k_origin, global_k);
                let row_active = b.and_pred(in_r, in_k);
                let scale_cell = b.alloc_f32(zero_f);
                let w_cells = [
                    b.alloc_u32(zero_u),
                    b.alloc_u32(zero_u),
                    b.alloc_u32(zero_u),
                    b.alloc_u32(zero_u),
                ];

                b.if_else(
                    row_active,
                    |b| {
                        let addr_env = SimtAddrEnv::new()
                            .with_k(self.k_val64)
                            .with_n(self.n_val64)
                            .with_batch(SimtVal64::Const(0))
                            .with_row(SimtVal64::U32(global_r))
                            .with_k_group(SimtVal64::U32(blk))
                            .with_col_k(SimtVal64::U32(k_origin));

                        let (scale_f, blk_base_opt) = match self.format.kind() {
                            RepresentationKind::PackedRows(row_layout) => {
                                let parts =
                                    decode_scale_parts(b, planes.scale_layout, sub, |pkt_off| {
                                        let (rp_idx, in_share) =
                                            resolve_packed_rows_packet_offset(row_layout, pkt_off)?;
                                        let addr = self.view.resolve_tile_and_lane(
                                            AddrExpr64::Const(0),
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
                                    })?;
                                (parts.scale, None)
                            }
                            RepresentationKind::External(_) | RepresentationKind::Packed(_) => {
                                let blk_addr = self.view.resolve_tile_and_lane(
                                    AddrExpr64::Const(0),
                                    AddrExpr64::param(AddrParam::Row),
                                    AddrExpr64::param(AddrParam::KGroup),
                                    0,
                                )?;
                                let blk_off64 =
                                    eval_addr_expr64(b, &blk_addr.byte_offset, &addr_env)?;
                                let blk_base = b.add_base_u64(self.base, blk_off64.into_u64(b));
                                let parts =
                                    decode_scale_parts(b, planes.scale_layout, sub, |pkt_off| {
                                        Ok((blk_base, b.const_u32(u32::from(pkt_off))))
                                    })?;
                                (parts.scale, Some(blk_base))
                            }
                            RepresentationKind::Dense(_) => unreachable!(),
                        };
                        b.assign_f32(scale_cell, b.mul_f32(half_f, scale_f));

                        // Vectorized 16-nibble load -> 16 exact i8 (`E2M1 × 2`), packed into 4 u32 words.
                        let raw_nibs = self.load_chunk_raw_codes(
                            b,
                            planes,
                            global_r,
                            blk,
                            k_origin,
                            16,
                            blk_base_opt,
                        )?;
                        let exact_k16 =
                            matches!(self.k_val64, SimtVal64::Const(k) if k % 16 == 0);

                        for w in 0..4u32 {
                            let mut packed = zero_u;
                            for lane_i in 0..4u32 {
                                let k_delta = w * 4 + lane_i;
                                let nib = raw_nibs[k_delta as usize];
                                let decoded = decode_e2m1_nibble_to_exact_i8_x2(b, nib);
                                let i8_byte = if exact_k16 || k_delta == 0 {
                                    decoded
                                } else {
                                    let g_k = b.add_u32(k_origin, b.const_u32(k_delta));
                                    let in_elem_k = b.cmp_u32(SimtCmp::Lt, g_k, global_k);
                                    b.selp_u32(decoded, zero_u, in_elem_k)
                                };
                                let shifted = if lane_i == 0 {
                                    i8_byte
                                } else {
                                    b.shl_u32(i8_byte, b.const_u32(lane_i * 8))
                                };
                                packed = if lane_i == 0 {
                                    shifted
                                } else {
                                    b.or_u32(packed, shifted)
                                };
                            }
                            b.assign_u32(w_cells[w as usize], packed);
                        }
                        Ok(())
                    },
                    |_| Ok(()),
                )?;

                let row_smem = b.add_u32(smem_b_base, b.mul_u32(local_r, stride_u));
                for (w, &cell) in w_cells.iter().enumerate() {
                    let off = if w == 0 {
                        row_smem
                    } else {
                        b.add_u32(row_smem, b.const_u32((w as u32) * 4))
                    };
                    b.st_shared_u32(off, cell);
                }
                let scale_off = b.add_u32(smem_b_scale_base, b.shl_u32(local_r, b.const_u32(2)));
                b.st_shared_f32(scale_off, scale_cell);
                Ok(())
            };

            if r_base + block_threads > eff_tile_n {
                let active = b.cmp_u32(SimtCmp::Lt, local_r, b.const_u32(eff_tile_n));
                b.if_else(active, emit_row, |_| Ok(()))?;
            } else {
                emit_row(b)?;
            }
            r_base += block_threads;
        }
        Ok(())
    }
}
