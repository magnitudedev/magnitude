//! Operand-owned quantized row/tile reader (`QuantizedRowReader<B>`).
//!
//! Single-owner lowering bridge between `seismic-operand`'s checked 64-bit
//! [`BoundPhysicalView`] / [`BlockPlaneLayout`] and tiled contraction pipelines
//! (`DequantToSmem` / `SwarToSmem`, `ExactSignedI8Scale2`, and cooperative row
//! readers). Never guesses pitches, invents addressing, or selects numeric policy.

use seismic_lang::registry::{Layout, RepresentationKind, RowPlaneContent};
use seismic_operand::{
    AddrExpr64, AddrParam, BlockPlaneLayout, BoundPhysicalView, BoundViewOrigin, CodeSemantics,
    MatrixElem, NibbleOrder, OperandFormat,
};

use crate::{SimtBuilder, SimtCmp};

use super::*;

fn gcd_u32(mut a: u32, mut c: u32) -> u32 {
    while c != 0 {
        let t = a % c;
        a = c;
        c = t;
    }
    a
}

/// Packed `F16x2` SWAR code-pair decode parameters for exact conversion of
/// `<= 8`-bit raw codes (`SignedI8`, `Unsigned`, or `Offset(0..=255)`) into
/// exact IEEE-754 `half2` integers via `xor/or magic` + `fma_f16x2(1.0h2, neg_bias_h2)`.
///
/// Used both by [`NativeF16x2Dequant`] (direct `F16x2` scale multiply for
/// `MatrixElem::F16` + `DirectF16`) and by `MatrixElem::BF16` (unpacking the
/// exact integer `q_h2` to `F32` before the `F32` scale multiply and
/// `pack_f32x2_to_bf16x2_u32`, guaranteeing zero double-rounding).
#[derive(Clone, Copy)]
struct F16x2CodePairSwar {
    use_xor_magic: bool,
    magic_u32: u32,
    neg_bias_h2_u32: u32,
}

impl F16x2CodePairSwar {
    fn detect(planes: &BlockPlaneLayout) -> Option<Self> {
        let total_code_bits = u32::from(planes.low_bits_width)
            + if planes.high_bits_offset.is_some() {
                u32::from(planes.high_bits_width)
            } else {
                0
            };
        if total_code_bits > 8 {
            return None;
        }
        match planes.code_semantics {
            CodeSemantics::SignedI8 => Some(Self {
                use_xor_magic: true,
                magic_u32: 0x6480_6480,
                neg_bias_h2_u32: 0xE480_E480, // -1152.0h in both lanes
            }),
            CodeSemantics::Unsigned => Some(Self {
                use_xor_magic: false,
                magic_u32: 0x6400_6400,
                neg_bias_h2_u32: 0xE400_E400, // -1024.0h in both lanes
            }),
            CodeSemantics::Offset(bias) if (0..=255).contains(&bias) => {
                // `-(1024 + bias)` is exact in IEEE-754 F16 for all `bias in 0..=255`.
                let nb = 0xE400u32 | (bias as u32);
                Some(Self {
                    use_xor_magic: false,
                    magic_u32: 0x6400_6400,
                    neg_bias_h2_u32: nb | (nb << 16),
                })
            }
            _ => None,
        }
    }
}

/// Native `F16x2` SWAR decode parameters for bit-exact `f16(q) * f16(scale)`
/// with zero `f32` conversions (`SignedI8`, `Unsigned`, or `Offset(0..=255)`
/// with `<= 8`-bit codes and `ScaleLayout::DirectF16 { bias_offset: None }`).
#[derive(Clone, Copy)]
struct NativeF16x2Dequant {
    scale_offset: u16,
    code_swar: F16x2CodePairSwar,
}

impl NativeF16x2Dequant {
    fn detect(planes: &BlockPlaneLayout, target_elem: MatrixElem) -> Option<Self> {
        if target_elem != MatrixElem::F16 {
            return None;
        }
        let seismic_operand::ScaleLayout::DirectF16 {
            scale_offset,
            bias_offset: None,
        } = planes.scale_layout
        else {
            return None;
        };
        let code_swar = F16x2CodePairSwar::detect(planes)?;
        Some(Self {
            scale_offset,
            code_swar,
        })
    }
}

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
/// `ld_global_u16_zext` when `align_bytes >= 2` (e.g. 34-byte `gguf_q8_0` / `q8g32s`),
/// or assembling from `ld_global_u8` when `align_bytes < 2`.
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
        if align_bytes >= 16 && align_bytes % 16 == 0 && w + 4 <= num_words && (w * 4) % 16 == 0 {
            let win = crate::Window16B::from_proven_alignment(base, cur_off, align_bytes, 16)
                .expect("align_bytes >= 16 && align_bytes % 16 == 0 and w + 4 <= num_words");
            let v = b.ld_global_v4_u32(win, true);
            words.extend_from_slice(&v);
            w += 4;
        } else if align_bytes >= 8 && align_bytes % 8 == 0 && w + 2 <= num_words && (w * 4) % 8 == 0
        {
            let v = b.ld_global_v2_u32(base, cur_off, true);
            words.extend_from_slice(&v);
            w += 2;
        } else if align_bytes >= 4 && align_bytes % 4 == 0 {
            words.push(b.ld_global_u32(base, cur_off, true));
            w += 1;
        } else if align_bytes >= 2 && align_bytes % 2 == 0 {
            let lo16 = b.ld_global_u16_zext(base, cur_off);
            let hi16 = b.ld_global_u16_zext(base, b.add_u32(cur_off, b.const_u32(2)));
            words.push(b.or_u32(lo16, b.shl_u32(hi16, b.const_u32(16))));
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

/// Load `num_words` contiguous 32-bit code words from a 2-byte aligned offset
/// `(tensor_base + blk_off64 + start_off)` inside a block whose `start_off >= 2`
/// (e.g. `gguf_q8_0` with 34-byte stride and 2-byte `f16` scale header), using
/// branchless align-down 4-byte `ld_global_u32` loads plus one strictly in-bounds
/// `ld_global_u16_zext` tail load when `tensor_base` is proven `>= 4`-byte aligned.
///
/// Every load stays strictly inside `[tensor_base + blk_off64, tensor_base + blk_off64 + start_off + 4*num_words)`.
pub(super) fn load_code_words_u32_align2_branchless<B: SimtBuilder>(
    b: &B,
    tensor_base: B::U64,
    blk_off64: SimtVal64<B>,
    start_off: B::U32,
    num_words: usize,
) -> Result<Vec<B::U32>, String> {
    if num_words == 0 {
        return Ok(Vec::new());
    }
    let zero_u = b.const_u32(0);
    let total_off64 = add_simt64(b, blk_off64, SimtVal64::U32(start_off))?;
    let total_off_u64 = total_off64.into_u64(b);
    let rem2 = b.and_u32(b.cvt_u64_to_u32(total_off_u64), b.const_u32(2));
    let is_misaligned = b.cmp_u32(SimtCmp::Ne, rem2, zero_u);
    let aligned_off64 = b.sub_u64(total_off_u64, b.cvt_u32_to_u64(rem2));
    let aligned_base = b.add_base_u64(tensor_base, aligned_off64);

    let mut raw = Vec::with_capacity(num_words);
    for w in 0..num_words {
        raw.push(b.ld_global_u32(aligned_base, b.const_u32((w * 4) as u32), true));
    }
    let tail_off = b.selp_u32(b.const_u32((num_words * 4) as u32), zero_u, is_misaligned);
    let tail16 = b.ld_global_u16_zext(aligned_base, tail_off);

    let mut words = Vec::with_capacity(num_words);
    for w in 0..num_words {
        let lo = raw[w];
        let hi = if w + 1 < num_words {
            raw[w + 1]
        } else {
            tail16
        };
        let shifted = b.prmt_u32(lo, hi, 0x5432);
        words.push(b.selp_u32(shifted, lo, is_misaligned));
    }
    Ok(words)
}

pub(super) fn physical_axis_extent<B: SimtBuilder>(
    b: &B,
    tensor: TensorId,
    axis: usize,
    env: &LowerEnv<'_, B>,
) -> Result<SimtVal64<B>, String> {
    let rows = match env.ctx.abi.tensor_extents.get(&tensor)
        .and_then(|shape| shape.get(axis))
        .filter(|e| sym_expr_in_scope(e, env))
        .map(SymExpr::simplify)
    {
        Some(SymExpr::Const(n)) if n >= 0 => SimtVal64::Const(n as u64),
        Some(n) => SimtVal64::U32(eval_sym_expr_u32(b, &n, env)?),
        None => {
            let word = env.ctx.abi.extent_params.get(&(tensor, axis))
                .ok_or_else(|| format!("missing physical extent on axis {axis} for {tensor:?}"))?;
            SimtVal64::U32(b.load_param_u32(*word))
        }
    };
    Ok(rows)
}

/// A packed tensor is a stack of matrices. Tiling and padding apply to
/// the penultimate dimension, including when it holds groups rather than N.
pub(super) enum PackedWeightRows<B: SimtBuilder> {
    Single,
    GroupMatrix { group: SimtVal64<B>, rows: SimtVal64<B> },
    GroupRow { group: SimtVal64<B>, rows: SimtVal64<B> },
}

impl<B: SimtBuilder> PackedWeightRows<B> {
    pub(super) fn new(
        b: &B,
        tensor: TensorId,
        batch: Option<&seismic_schedule::BatchedRank3ContractLayout>,
        group: Option<SimtVal64<B>>,
        env: &LowerEnv<'_, B>,
    ) -> Result<Self, String> {
        let Some(batch) = batch else {
            return Ok(Self::Single);
        };
        if batch.b_group_axis == 0 && group.is_none() {
            return Ok(Self::Single);
        }
        let group = group.unwrap_or(SimtVal64::Const(0));
        let rows = physical_axis_extent(b, tensor, 1, env)?;
        match batch.b_group_axis {
            0 => Ok(Self::GroupMatrix { group, rows }),
            1 => Ok(Self::GroupRow { group, rows }),
            axis => Err(format!("invalid packed group axis {axis} for {tensor:?}")),
        }
    }

    pub(super) fn matrix_rows(&self) -> Option<SimtVal64<B>> {
        match *self {
            Self::Single => None,
            Self::GroupMatrix { rows, .. } | Self::GroupRow { rows, .. } => Some(rows),
        }
    }

    pub(super) fn coordinates(&self, column: B::U32) -> (SimtVal64<B>, SimtVal64<B>) {
        match *self {
            Self::Single => (SimtVal64::Const(0), SimtVal64::U32(column)),
            Self::GroupMatrix { group, .. } => (group, SimtVal64::U32(column)),
            Self::GroupRow { group, .. } => (SimtVal64::U32(column), group),
        }
    }
}

/// Operand-owned quantized matrix row/tile reader backed directly by
/// [`BoundPhysicalView`] and [`OperandFormat`].
pub(super) struct QuantizedRowReader<'a, 'e, B: SimtBuilder> {
    tensor: TensorId,
    contract_map: Option<&'a seismic_schedule::ContractionMap>,
    format: &'a OperandFormat,
    base: B::U64,
    n_val64: SimtVal64<B>,
    k_val64: SimtVal64<B>,
    rows: PackedWeightRows<B>,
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
        contract_map: Option<&'a seismic_schedule::ContractionMap>,
        env: &'a LowerEnv<'e, B>,
    ) -> Result<Self, String> {
        // Reject pitched views before binding a contiguous packed address plan.
        let extents = env.ctx.abi.tensor_extents.get(&tensor);
        let batch = contract_map.and_then(|m| m.batched_rank3.as_ref());
        let is_batched_rank3 = batch.is_some();
        if let Some(extents) = extents {
            let expected_rank = if is_batched_rank3 { 3 } else { 2 };
            if extents.len() != expected_rank {
                return Err(format!(
                    "QuantizedRowReader requires rank-{expected_rank} tensor for {tensor:?}, got rank {}",
                    extents.len()
                ));
            }
        }
        // Note: `compile_bridge` populates `abi.stride_params` for every external
        // tensor parameter (including packed quantized weights whose physical
        // layout is fixed by `format.physical_address_plan()` and enforced as
        // contiguous at bind time). Validate static `tensor_strides` if present.
        if let Some(strides) = env.ctx.abi.tensor_strides.get(&tensor) {
            let is_contiguous = if is_batched_rank3 {
                strides.len() == 3
                    && strides[2].simplify() == SymExpr::Const(1)
                    && extents.is_none_or(|e| {
                        e.len() == 3
                            && strides[1].simplify() == e[2].simplify()
                            && (strides[0].simplify()
                                == SymExpr::Mul(Box::new(e[1].clone()), Box::new(e[2].clone()))
                                    .simplify()
                                || strides[0].simplify()
                                    == SymExpr::Mul(Box::new(e[2].clone()), Box::new(e[1].clone()))
                                        .simplify())
                    })
            } else {
                strides.len() == 2
                    && strides[1].simplify() == SymExpr::Const(1)
                    && extents.is_none_or(|e| {
                        e.len() == 2 && strides[0].simplify() == e[1].simplify()
                    })
            };
            if !is_contiguous {
                return Err(format!(
                    "QuantizedRowReader requires contiguous unpitched strides for {tensor:?}, got {strides:?}"
                ));
            }
        }
        let group = match batch {
            Some(layout) => super::contract::weight_group(b, tensor, layout, env)?,
            None => None,
        };
        let rows = PackedWeightRows::new(b, tensor, batch, group, env)?;
        let base = env.buf_base(b, tensor)?;
        let plan = format.physical_address_plan()?;
        let view = BoundPhysicalView::new(
            plan,
            BoundViewOrigin::Contiguous { byte_offset: 0 },
        )?;
        let n_val64 = rows.matrix_rows().unwrap_or_else(|| {
            n_ext.static_val.map_or(SimtVal64::U32(n_ext.runtime), |n| SimtVal64::Const(u64::from(n)))
        });
        let k_val64 = match k_ext.static_val {
            Some(v) => SimtVal64::Const(u64::from(v)),
            None => SimtVal64::U32(k_ext.runtime),
        };
        Ok(Self {
            tensor,
            contract_map,
            format,
            base,
            n_val64,
            k_val64,
            rows,
            view,
            env,
        })
    }

    pub(super) fn address_env(&self, column: B::U32) -> SimtAddrEnv<B> {
        let (matrix, row) = self.rows.coordinates(column);
        SimtAddrEnv::new()
            .with_k(self.k_val64)
            .with_n(self.n_val64)
            .with_batch(matrix)
            .with_row(row)
    }

    /// Resolve a `PackedRows` code element `(byte_offset, bit_shift)` with this reader's
    /// physical matrix and row bindings, shared with the scale decoder.
    fn resolve_code_element_batched(
        &self,
        cp_idx: usize,
    ) -> Result<(seismic_operand::BoundAddress, AddrExpr64), String> {
        self.view.resolve_code_element(
            AddrExpr64::param(AddrParam::Batch),
            AddrExpr64::param(AddrParam::Row),
            AddrExpr64::param(AddrParam::ColK),
            cp_idx,
        )
    }

    /// Decode coefficients at the physical column, independently of
    /// the logical activation window and its packet boundaries.
    pub(super) fn packed_parts(
        &self,
        b: &B,
        planes: &BlockPlaneLayout,
        row: B::U32,
        col: B::U32,
    ) -> Result<DecodedScaleParts<B>, String> {
        let RepresentationKind::PackedRows(row_layout) = self.format.kind() else {
            return Err("expected packed-row coefficients".into());
        };
        let storage = self.format.elems_per_block();
        let group = u32::from(planes.group_elems);
        let blk = b.shr_u32(col, b.const_u32(storage.trailing_zeros()));
        let sub = b.and_u32(
            b.shr_u32(col, b.const_u32(group.trailing_zeros())),
            b.const_u32(storage / group - 1),
        );
        if let Some(grid) = PackedRowsGridBlock::new(
            b, self.format, row_layout, &self.view, self.base,
            AddrExpr64::param(AddrParam::Batch), self.rows.coordinates(row).0,
            self.k_val64, self.n_val64, self.rows.coordinates(row).1, blk,
        )? {
            return grid.decode_scale_parts(b, planes, sub);
        }
        let addr_env = self.address_env(row)
            .with_k_group(SimtVal64::U32(blk))
            .with_col_k(SimtVal64::U32(col));
        self.plain_packed_parts(b, planes, row_layout, sub, &addr_env)
    }

    fn plain_packed_parts(
        &self,
        b: &B,
        planes: &BlockPlaneLayout,
        row_layout: &seismic_lang::registry::PackedRowLayout,
        sub: B::U32,
        addr_env: &SimtAddrEnv<B>,
    ) -> Result<DecodedScaleParts<B>, String> {
        decode_scale_parts(b, planes.scale_layout, sub, |pkt_off| {
            let (rp_idx, in_share) =
                resolve_packed_rows_packet_offset(row_layout, pkt_off)?;
            let addr = self.view.resolve_tile_and_lane(
                AddrExpr64::param(AddrParam::Batch),
                AddrExpr64::param(AddrParam::Row),
                AddrExpr64::param(AddrParam::KGroup),
                rp_idx,
            )?;
            let off_expr = addr
                .byte_offset
                .add(AddrExpr64::Const(u64::from(in_share)))
                .simplify();
            let off64 = eval_addr_expr64(b, &off_expr, addr_env)?;
            Ok(rebase_global_u64(b, self.base, off64))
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

        let addr_env0 = self.address_env(row)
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
                    AddrExpr64::param(AddrParam::Batch),
                    self.rows.coordinates(row).0,
                    self.k_val64,
                    self.n_val64,
                    self.rows.coordinates(row).1,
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
                    let scale_parts =
                        self.plain_packed_parts(b, planes, row_layout, sub, &addr_env0)?;

                    let addr_env1 = self.address_env(row)
                        .with_k_group(SimtVal64::U32(blk))
                        .with_col_k(SimtVal64::U32(col1));

                    let extract_packed_code = |addr_env: &SimtAddrEnv<B>| -> Result<B::U32, String> {
                        let mut acc: Option<B::U32> = None;
                        for (cp_idx, p) in row_layout.planes.iter().enumerate() {
                            if let RowPlaneContent::Codes { shift, bits } = p.content {
                                let (addr, bit_shift_expr) =
                                    self.resolve_code_element_batched(cp_idx)?;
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
                    AddrExpr64::param(AddrParam::Batch),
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
                    AddrExpr64::param(AddrParam::Batch),
                    self.rows.coordinates(global_r).0,
                    self.k_val64,
                    self.n_val64,
                    self.rows.coordinates(global_r).1,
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
                        let addr_env = self.address_env(global_r)
                            .with_k_group(SimtVal64::U32(blk))
                            .with_col_k(SimtVal64::U32(chunk_k0));
                        let (addr, _bit_shift) = self.resolve_code_element_batched(cp_idx)?;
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

                        let physical_row = self.rows.coordinates(global_r).1.low_u32(b);
                        let row_lo = b.and_u32(physical_row, b.const_u32(!8u32));
                        let r_hi = b.and_u32(b.shr_u32(physical_row, b.const_u32(3)), b.const_u32(1));
                        let r_hi_shift = b.shl_u32(r_hi, b.const_u32(bits.trailing_zeros()));
                        let step_k0 = if chunk_elems == 8 {
                            b.and_u32(chunk_k0, b.const_u32(!15u32))
                        } else {
                            chunk_k0
                        };
                        let addr_env = self.address_env(global_r)
                            .with_row(SimtVal64::U32(row_lo))
                            .with_k_group(SimtVal64::U32(blk))
                            .with_col_k(SimtVal64::U32(step_k0));
                        let (addr, _bit_shift) = self.resolve_code_element_batched(cp_idx)?;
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
                        let addr_env = self.address_env(global_r)
                            .with_k_group(SimtVal64::U32(blk))
                            .with_col_k(SimtVal64::U32(chunk_k0));
                        let (addr, _bit_shift) = self.resolve_code_element_batched(cp_idx)?;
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
                        let (addr, bit_shift_expr) = self.resolve_code_element_batched(cp_idx)?;
                        let mut vals = Vec::with_capacity(n);
                        for e in 0..chunk_elems {
                            let g_k = if e == 0 {
                                chunk_k0
                            } else {
                                b.add_u32(chunk_k0, b.const_u32(e))
                            };
                            let e_env = self.address_env(global_r)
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

    /// Load `chunk_elems / 2` packed 16-bit-lane raw code pairs `[c0, 0, c1, 0]`
    /// for formats with `<= 8`-bit codes, avoiding scalar byte unpack + repack on
    /// 8-bit sequential (`gguf_q8_0`, `q8g32s`) and `Rows16` 8-bit (`q8g32s@rows16`)
    /// layouts.
    #[allow(clippy::too_many_arguments)]
    fn load_chunk_raw_pairs(
        &self,
        b: &B,
        planes: &BlockPlaneLayout,
        global_r: B::U32,
        blk: B::U32,
        chunk_k0: B::U32,
        chunk_elems: u32,
        blk_base_opt: Option<B::U64>,
        blk_off64_opt: Option<SimtVal64<B>>,
    ) -> Result<Vec<B::U32>, String> {
        let zero_u = b.const_u32(0);
        let num_pairs = (chunk_elems / 2) as usize;

        match self.format.kind() {
            RepresentationKind::External(_) | RepresentationKind::Packed(_)
                if planes.low_bits_width == 8
                    && planes
                        .high_bits_offset
                        .filter(|_| planes.high_bits_width > 0)
                        .is_none()
                    && planes.nibble_order == NibbleOrder::Sequential
                    && chunk_elems % 2 == 0 =>
            {
                let blk_base = blk_base_opt.ok_or_else(|| {
                    format!(
                        "QuantizedRowReader missing blk_base for '{}'",
                        self.format.name()
                    )
                })?;
                let elems_per_block = self.format.elems_per_block();
                let elem_base_in_blk = b.and_u32(chunk_k0, b.const_u32(elems_per_block - 1));
                let blk_bytes = self.format.bytes_per_block();
                let plane_off_const = planes.low_bits_offset;
                let rel_align = gcd_u32(
                    gcd_u32(blk_bytes, u32::from(plane_off_const)),
                    chunk_elems,
                );
                let align = proven_tensor_load_align(self.env, self.tensor, rel_align);
                let start_off = if plane_off_const == 0 {
                    elem_base_in_blk
                } else {
                    b.add_u32(b.const_u32(u32::from(plane_off_const)), elem_base_in_blk)
                };
                if align >= 4 && chunk_elems % 4 == 0 {
                    let words = load_code_words_u32(
                        b,
                        blk_base,
                        start_off,
                        (chunk_elems / 4) as usize,
                        align,
                    );
                    let mut pairs = Vec::with_capacity(num_pairs);
                    for w in words {
                        pairs.push(b.prmt_u32(w, zero_u, 0x4140));
                        pairs.push(b.prmt_u32(w, zero_u, 0x4342));
                    }
                    return Ok(pairs);
                } else if align >= 2 && align % 2 == 0 {
                    if let Some(blk_off64) = blk_off64_opt.filter(|_| {
                        chunk_elems % 4 == 0
                            && plane_off_const >= 2
                            && tensor_base_align_proven(self.env, self.tensor) >= 4
                    }) {
                        // Branchless align-down `ld.global.u32` (8 coalesced 32-bit loads +
                        // 1 strictly in-bounds `u16` tail load per 32-elem Q8_0 block instead
                        // of 16 scalar `u16` loads).
                        let words = load_code_words_u32_align2_branchless(
                            b,
                            self.base,
                            blk_off64,
                            start_off,
                            (chunk_elems / 4) as usize,
                        )?;
                        let mut pairs = Vec::with_capacity(num_pairs);
                        for w in words {
                            pairs.push(b.prmt_u32(w, zero_u, 0x4140));
                            pairs.push(b.prmt_u32(w, zero_u, 0x4342));
                        }
                        return Ok(pairs);
                    }
                    // 2-byte aligned fallback (e.g. `plane_off < 2` or 2B-aligned tensor origin).
                    let mut pairs = Vec::with_capacity(num_pairs);
                    for p in 0..(chunk_elems / 2) {
                        let cur_off = if p == 0 {
                            start_off
                        } else {
                            b.add_u32(start_off, b.const_u32(p * 2))
                        };
                        let u16_pair = b.ld_global_u16_zext(blk_base, cur_off);
                        pairs.push(b.prmt_u32(u16_pair, zero_u, 0x4140));
                    }
                    return Ok(pairs);
                }
            }
            RepresentationKind::External(_) | RepresentationKind::Packed(_)
                if planes.low_bits_width == 4
                    && planes
                        .high_bits_offset
                        .filter(|_| planes.high_bits_width > 0)
                        .is_none()
                    && matches!(
                        planes.nibble_order,
                        NibbleOrder::SplitHalves { half_elems }
                            if chunk_elems == 2 * u32::from(half_elems)
                                && u32::from(half_elems).is_power_of_two()
                                && u32::from(half_elems) >= 2
                    ) =>
            {
                // Full split-halves 4-bit chunk (e.g. `gguf_q4_0` with `half_elems = 16`,
                // `chunk_elems = 32`, `blk_bytes = 18`): each `u16` load holds two adjacent
                // bytes whose low nibbles are `[e_{2p}, e_{2p+1}]` and high nibbles are
                // `[e_{half+2p}, e_{half+2p+1}]`, extracted via a single `prmt(0x4140)` + mask.
                let NibbleOrder::SplitHalves { half_elems } = planes.nibble_order else {
                    unreachable!()
                };
                let half_u = u32::from(half_elems);
                let blk_base = blk_base_opt.ok_or_else(|| {
                    format!(
                        "QuantizedRowReader missing blk_base for '{}'",
                        self.format.name()
                    )
                })?;
                let elems_per_block = self.format.elems_per_block();
                let blk_bytes = self.format.bytes_per_block();
                let plane_off_const = planes.low_bits_offset;
                let rel_align = gcd_u32(gcd_u32(blk_bytes, u32::from(plane_off_const)), half_u);
                let align = proven_tensor_load_align(self.env, self.tensor, rel_align);
                let start_off = if elems_per_block == chunk_elems {
                    b.const_u32(u32::from(plane_off_const))
                } else {
                    let elem_base_in_blk = b.and_u32(chunk_k0, b.const_u32(elems_per_block - 1));
                    let chunk_idx =
                        b.shr_u32(elem_base_in_blk, b.const_u32(chunk_elems.trailing_zeros()));
                    let byte_delta = b.shl_u32(chunk_idx, b.const_u32(half_u.trailing_zeros()));
                    if plane_off_const == 0 {
                        byte_delta
                    } else {
                        b.add_u32(b.const_u32(u32::from(plane_off_const)), byte_delta)
                    }
                };
                let nib_mask = b.const_u32(0x000F_000F);
                let c4 = b.const_u32(4);
                if align >= 4 && half_u % 4 == 0 {
                    let words = load_code_words_u32(
                        b,
                        blk_base,
                        start_off,
                        (half_u / 4) as usize,
                        align,
                    );
                    let mut lo_pairs = Vec::with_capacity(num_pairs / 2);
                    let mut hi_pairs = Vec::with_capacity(num_pairs / 2);
                    for w in words {
                        for sel in [0x4140u32, 0x4342u32] {
                            let expanded = b.prmt_u32(w, zero_u, sel);
                            lo_pairs.push(b.and_u32(expanded, nib_mask));
                            hi_pairs.push(b.and_u32(b.shr_u32(expanded, c4), nib_mask));
                        }
                    }
                    lo_pairs.extend(hi_pairs);
                    return Ok(lo_pairs);
                } else if align >= 2 && align % 2 == 0 {
                    let mut lo_pairs = Vec::with_capacity(num_pairs / 2);
                    let mut hi_pairs = Vec::with_capacity(num_pairs / 2);
                    for p in 0..(half_u / 2) {
                        let cur_off = if p == 0 {
                            start_off
                        } else {
                            b.add_u32(start_off, b.const_u32(p * 2))
                        };
                        let u16_pair = b.ld_global_u16_zext(blk_base, cur_off);
                        let expanded = b.prmt_u32(u16_pair, zero_u, 0x4140);
                        lo_pairs.push(b.and_u32(expanded, nib_mask));
                        hi_pairs.push(b.and_u32(b.shr_u32(expanded, c4), nib_mask));
                    }
                    lo_pairs.extend(hi_pairs);
                    return Ok(lo_pairs);
                }
            }
            RepresentationKind::PackedRows(row_layout)
                if row_layout.layout == Layout::Rows16
                    && chunk_elems % 4 == 0
                    && PackedRowsGridKind::detect(row_layout).is_none() =>
            {
                let mut code_planes = row_layout.planes.iter().enumerate().filter_map(|(i, p)| {
                    if let RowPlaneContent::Codes { shift, bits } = p.content {
                        Some((i, p, shift, bits))
                    } else {
                        None
                    }
                });
                if let (Some((cp_idx, p, 0, 8)), None) = (code_planes.next(), code_planes.next()) {
                    let mut rel_align = gcd_u32(chunk_elems, p.bytes_per_group);
                    for prev in &row_layout.planes[..cp_idx] {
                        rel_align = gcd_u32(rel_align, prev.bytes_per_group);
                    }
                    let align = proven_tensor_load_align(self.env, self.tensor, rel_align);
                    if align >= 4 {
                        let addr_env = self.address_env(global_r)
                            .with_k_group(SimtVal64::U32(blk))
                            .with_col_k(SimtVal64::U32(chunk_k0));
                        let (addr, _bit_shift) = self.resolve_code_element_batched(cp_idx)?;
                        let off64 = eval_addr_expr64(b, &addr.byte_offset, &addr_env)?;
                        let (c_base, c_off) = rebase_global_u64(b, self.base, off64);
                        let words = load_code_words_u32(
                            b,
                            c_base,
                            c_off,
                            (chunk_elems / 4) as usize,
                            align,
                        );
                        let mut pairs = Vec::with_capacity(num_pairs);
                        for w in words {
                            pairs.push(b.prmt_u32(w, zero_u, 0x4140));
                            pairs.push(b.prmt_u32(w, zero_u, 0x4342));
                        }
                        return Ok(pairs);
                    }
                }
            }
            _ => {}
        }

        let raw_codes = self.load_chunk_raw_codes(
            b,
            planes,
            global_r,
            blk,
            chunk_k0,
            chunk_elems,
            blk_base_opt,
        )?;
        let c16 = b.const_u32(16);
        let mut pairs = Vec::with_capacity(num_pairs);
        for p in 0..num_pairs {
            pairs.push(b.or_u32(raw_codes[2 * p], b.shl_u32(raw_codes[2 * p + 1], c16)));
        }
        Ok(pairs)
    }

    /// Prove that the logical K-loop bound is an exact multiple of `tile_k` (with
    /// zero-based unit-step K-tiling so every tile `[k_origin..k_origin+tile_k)` is
    /// either fully in-bounds or never launched).
    ///
    /// Strictly derives from the logical K-loop bound — never from physical
    /// `tensor_extents[B].last()` unless `contract_map.logical_k` is proven
    /// identical to that extent.
    fn logical_k_divisible_by(&self, tile_k: u32) -> bool {
        if tile_k <= 1 {
            return true;
        }
        if let Some(cm) = self.contract_map {
            if cm.k_start.simplify() != SymExpr::Const(0)
                || cm.k_step.simplify() != SymExpr::Const(1)
            {
                return false;
            }
            if let Some(k) = self.env.ctx.abi.k_extent {
                return k % tile_k == 0;
            }
            let resolved_logical_k = match cm.logical_k.simplify() {
                SymExpr::Extent { tensor, axis } => self
                    .env
                    .ctx
                    .abi
                    .tensor_extents
                    .get(&tensor)
                    .and_then(|exts| exts.get(axis))
                    .map(|s| s.simplify())
                    .unwrap_or(SymExpr::Extent { tensor, axis }),
                other => other,
            };
            super::contract_pipeline::sym_expr_divisible_by(
                &resolved_logical_k,
                i64::from(tile_k),
            )
        } else {
            matches!(self.k_val64, SimtVal64::Const(k) if k % u64::from(tile_k) == 0)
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
        target_elem: MatrixElem,
        padded_row_stride_bytes: u32,
        block_threads: u32,
        tid: B::U32,
    ) -> Result<(), String> {
        if !matches!(target_elem, MatrixElem::F16 | MatrixElem::BF16 | MatrixElem::F32) {
            return Err(format!(
                "QuantizedRowReader::decode_tile_to_smem_fp requires F16, BF16, or F32 target, got {target_elem:?}"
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
            let exact_k = self.logical_k_divisible_by(eff_tile_k);
            let cpr_u = b.const_u32(chunks_per_row);

            // Native `F16x2` SWAR fast path: decode `SignedI8` / `Unsigned` / `Offset(0..=255)`
            // with `DirectF16` (no bias) directly into `F16x2` SMEM words via `fma_f16x2`,
            // eliminating all `f32` conversions and `pack_f32x2_to_f16x2_u32` calls.
            // Bit-exact with `f16(f32(q) * f32(scale))` because `|q| <= 255` (<=8 sig bits)
            // and `f16` scale (<=11 sig bits) produce an exact <=19-bit product (<24-bit f32).
            let native_f16x2 = if b.supports_native_f16x2() {
                NativeF16x2Dequant::detect(planes, target_elem).map(|cfg| {
                    let c_magic = b.const_u32(cfg.code_swar.magic_u32);
                    let c_one_h2 = b.bitcast_u32_to_f16x2(b.const_u32(0x3C00_3C00));
                    let c_neg_bias_h2 = b.bitcast_u32_to_f16x2(b.const_u32(cfg.code_swar.neg_bias_h2_u32));
                    let c_neg_zero_h2 = b.bitcast_u32_to_f16x2(b.const_u32(0x8000_8000));
                    let c_lo16_mask = b.const_u32(0x0000_FFFF);
                    let c16 = b.const_u32(16);
                    (
                        cfg,
                        c_magic,
                        c_one_h2,
                        c_neg_bias_h2,
                        c_neg_zero_h2,
                        c_lo16_mask,
                        c16,
                    )
                })
            } else {
                None
            };

            // Packed `F16x2` code-pair SWAR -> `F32` scale multiply -> `BF16x2` pack:
            // reuses coalesced `load_chunk_raw_pairs` + `prmt_u32` + `fma_f16x2` to decode
            // exact `<= 8`-bit integer codes to `half2`, then unpacks to `f32` for the
            // scale multiply so BF16 (7-bit mantissa) has zero double-rounding.
            let bf16_pair_swar = if target_elem == MatrixElem::BF16 && b.supports_native_f16x2() {
                F16x2CodePairSwar::detect(planes).map(|cfg| {
                    let c_magic = b.const_u32(cfg.magic_u32);
                    let c_one_h2 = b.bitcast_u32_to_f16x2(b.const_u32(0x3C00_3C00));
                    let c_neg_bias_h2 = b.bitcast_u32_to_f16x2(b.const_u32(cfg.neg_bias_h2_u32));
                    let c_lo16_mask = b.const_u32(0x0000_FFFF);
                    (cfg, c_magic, c_one_h2, c_neg_bias_h2, c_lo16_mask)
                })
            } else {
                None
            };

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
                    let elem_shift: u32 = if target_elem == MatrixElem::F32 { 2 } else { 1 };
                    let smem_chunk_base = b.add_u32(
                        smem_base,
                        if chunks_per_row == 1 {
                            b.mul_u32(local_r, stride_u)
                        } else {
                            b.add_u32(
                                b.mul_u32(local_r, stride_u),
                                b.shl_u32(local_k0, b.const_u32(elem_shift)),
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
                            let addr_env = self.address_env(global_r)
                                .with_k_group(SimtVal64::U32(blk))
                                .with_col_k(SimtVal64::U32(global_k0));

                            if let Some((
                                f16_cfg,
                                c_magic,
                                c_one_h2,
                                c_neg_bias_h2,
                                c_neg_zero_h2,
                                c_lo16_mask,
                                c16,
                            )) = native_f16x2
                            {
                                let ((s_base, s_off), blk_base_opt, blk_off64_opt) = match self.format.kind() {
                                    RepresentationKind::PackedRows(row_layout) => {
                                        let (rp_idx, in_share) =
                                            resolve_packed_rows_packet_offset(
                                                row_layout,
                                                f16_cfg.scale_offset,
                                            )?;
                                        let addr = self.view.resolve_tile_and_lane(
                                            AddrExpr64::param(AddrParam::Batch),
                                            AddrExpr64::param(AddrParam::Row),
                                            AddrExpr64::param(AddrParam::KGroup),
                                            rp_idx,
                                        )?;
                                        let off_expr = addr
                                            .byte_offset
                                            .add(AddrExpr64::Const(u64::from(in_share)))
                                            .simplify();
                                        let off64 = eval_addr_expr64(b, &off_expr, &addr_env)?;
                                        (rebase_global_u64(b, self.base, off64), None, None)
                                    }
                                    RepresentationKind::External(_)
                                    | RepresentationKind::Packed(_) => {
                                        let blk_addr = self.view.resolve_tile_and_lane(
                                            AddrExpr64::param(AddrParam::Batch),
                                            AddrExpr64::param(AddrParam::Row),
                                            AddrExpr64::param(AddrParam::KGroup),
                                            0,
                                        )?;
                                        let blk_off64 = eval_addr_expr64(
                                            b,
                                            &blk_addr.byte_offset,
                                            &addr_env,
                                        )?;
                                        let blk_base =
                                            b.add_base_u64(self.base, blk_off64.into_u64(b));
                                        (
                                            (blk_base, b.const_u32(u32::from(f16_cfg.scale_offset))),
                                            Some(blk_base),
                                            Some(blk_off64),
                                        )
                                    }
                                    RepresentationKind::Dense(dt) => {
                                        return Err(format!(
                                            "QuantizedRowReader cannot decode dense format '{}' ({dt:?})",
                                            self.format.name()
                                        ));
                                    }
                                };
                                let s_off_sub = if num_sub == 1 {
                                    s_off
                                } else {
                                    b.add_u32(s_off, b.shl_u32(sub, b.const_u32(1)))
                                };
                                let s16 = b.ld_global_u16_zext(s_base, s_off_sub);
                                let scale_h2 = b.bitcast_u32_to_f16x2(b.or_u32(
                                    s16,
                                    b.shl_u32(s16, c16),
                                ));

                                let raw_pairs = self.load_chunk_raw_pairs(
                                    b,
                                    planes,
                                    global_r,
                                    blk,
                                    global_k0,
                                    work_elems,
                                    blk_base_opt,
                                    blk_off64_opt,
                                )?;

                                let emit_decode_pairs_f16x2 =
                                    |b: &B, check_tail_k: bool| -> Result<(), String> {
                                        for p in 0..(work_elems / 2) {
                                            let e0 = p * 2;
                                            let e1 = e0 + 1;
                                            let pair = raw_pairs[p as usize];
                                            let biased = if f16_cfg.code_swar.use_xor_magic {
                                                b.xor_u32(pair, c_magic)
                                            } else {
                                                b.or_u32(pair, c_magic)
                                            };
                                            let q_h2 = b.fma_f16x2(
                                                b.bitcast_u32_to_f16x2(biased),
                                                c_one_h2,
                                                c_neg_bias_h2,
                                            );
                                            let v_h2 = b.fma_f16x2(q_h2, scale_h2, c_neg_zero_h2);
                                            let mut packed = b
                                                .bitcast_f16x2_to_u32(v_h2)
                                                .expect("probed bitcast_f16x2_to_u32 supported");
                                            if check_tail_k {
                                                let in_k1 = b.cmp_u32(
                                                    SimtCmp::Lt,
                                                    b.add_u32(global_k0, b.const_u32(e1)),
                                                    global_k,
                                                );
                                                packed = b.selp_u32(
                                                    packed,
                                                    b.and_u32(packed, c_lo16_mask),
                                                    in_k1,
                                                );
                                                if e0 > 0 {
                                                    let in_k0 = b.cmp_u32(
                                                        SimtCmp::Lt,
                                                        b.add_u32(global_k0, b.const_u32(e0)),
                                                        global_k,
                                                    );
                                                    packed = b.selp_u32(packed, zero_u, in_k0);
                                                }
                                            }
                                            let smem_off = if p == 0 {
                                                smem_chunk_base
                                            } else {
                                                b.add_u32(smem_chunk_base, b.const_u32(p * 4))
                                            };
                                            b.st_shared_u32(smem_off, packed);
                                        }
                                        Ok(())
                                    };
                                if exact_k {
                                    emit_decode_pairs_f16x2(b, false)?;
                                } else {
                                    let chunk_full_k = b.cmp_u32(
                                        SimtCmp::Ge,
                                        b.sub_u32(global_k, global_k0),
                                        b.const_u32(work_elems),
                                    );
                                    b.if_else(
                                        chunk_full_k,
                                        |b| emit_decode_pairs_f16x2(b, false),
                                        |b| emit_decode_pairs_f16x2(b, true),
                                    )?;
                                }
                                return Ok(());
                            }

                            let (scale_parts, blk_base_opt, blk_off64_opt) = match self.format.kind() {
                                RepresentationKind::PackedRows(row_layout) => {
                                    let sp = if let Some(grid_blk) = PackedRowsGridBlock::new(
                                        b,
                                        &self.format,
                                        row_layout,
                                        &self.view,
                                        self.base,
                                        AddrExpr64::param(AddrParam::Batch),
                                        self.rows.coordinates(global_r).0,
                                        self.k_val64,
                                        self.n_val64,
                                        self.rows.coordinates(global_r).1,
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
                                                AddrExpr64::param(AddrParam::Batch),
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
                                    (sp, None, None)
                                }
                                RepresentationKind::External(_) | RepresentationKind::Packed(_) => {
                                    let blk_addr = self.view.resolve_tile_and_lane(
                                        AddrExpr64::param(AddrParam::Batch),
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
                                    (sp, Some(blk_base), Some(blk_off64))
                                }
                                RepresentationKind::Dense(dt) => {
                                    return Err(format!(
                                        "QuantizedRowReader cannot decode dense format '{}' ({dt:?})",
                                        self.format.name()
                                    ));
                                }
                            };

                            if let Some((
                                swar_cfg,
                                c_magic,
                                c_one_h2,
                                c_neg_bias_h2,
                                c_lo16_mask,
                            )) = bf16_pair_swar
                            {
                                let raw_pairs = self.load_chunk_raw_pairs(
                                    b,
                                    planes,
                                    global_r,
                                    blk,
                                    global_k0,
                                    work_elems,
                                    blk_base_opt,
                                    blk_off64_opt,
                                )?;

                                let emit_decode_pairs_bf16 =
                                    |b: &B, check_tail_k: bool| -> Result<(), String> {
                                        for p in 0..(work_elems / 2) {
                                            let e0 = p * 2;
                                            let e1 = e0 + 1;
                                            let pair = raw_pairs[p as usize];
                                            let biased = if swar_cfg.use_xor_magic {
                                                b.xor_u32(pair, c_magic)
                                            } else {
                                                b.or_u32(pair, c_magic)
                                            };
                                            let q_h2 = b.fma_f16x2(
                                                b.bitcast_u32_to_f16x2(biased),
                                                c_one_h2,
                                                c_neg_bias_h2,
                                            );
                                            let q_u32 = b
                                                .bitcast_f16x2_to_u32(q_h2)
                                                .expect("probed bitcast_f16x2_to_u32 supported");
                                            let [c0, c1] = b.unpack_f16x2_to_f32(q_u32);
                                            let v0 = match scale_parts.bias {
                                                Some(bias) => b.fma_f32(scale_parts.scale, c0, bias),
                                                None => b.mul_f32(scale_parts.scale, c0),
                                            };
                                            let v1 = match scale_parts.bias {
                                                Some(bias) => b.fma_f32(scale_parts.scale, c1, bias),
                                                None => b.mul_f32(scale_parts.scale, c1),
                                            };
                                            let mut packed = b.pack_f32x2_to_bf16x2_u32(v0, v1)?;
                                            if check_tail_k {
                                                let in_k1 = b.cmp_u32(
                                                    SimtCmp::Lt,
                                                    b.add_u32(global_k0, b.const_u32(e1)),
                                                    global_k,
                                                );
                                                packed = b.selp_u32(
                                                    packed,
                                                    b.and_u32(packed, c_lo16_mask),
                                                    in_k1,
                                                );
                                                if e0 > 0 {
                                                    let in_k0 = b.cmp_u32(
                                                        SimtCmp::Lt,
                                                        b.add_u32(global_k0, b.const_u32(e0)),
                                                        global_k,
                                                    );
                                                    packed = b.selp_u32(packed, zero_u, in_k0);
                                                }
                                            }
                                            let smem_off = if p == 0 {
                                                smem_chunk_base
                                            } else {
                                                b.add_u32(smem_chunk_base, b.const_u32(p * 4))
                                            };
                                            b.st_shared_u32(smem_off, packed);
                                        }
                                        Ok(())
                                    };
                                if exact_k {
                                    emit_decode_pairs_bf16(b, false)?;
                                } else {
                                    let chunk_full_k = b.cmp_u32(
                                        SimtCmp::Ge,
                                        b.sub_u32(global_k, global_k0),
                                        b.const_u32(work_elems),
                                    );
                                    b.if_else(
                                        chunk_full_k,
                                        |b| emit_decode_pairs_bf16(b, false),
                                        |b| emit_decode_pairs_bf16(b, true),
                                    )?;
                                }
                                return Ok(());
                            }

                            let raw_codes = self.load_chunk_raw_codes(
                                b,
                                planes,
                                global_r,
                                blk,
                                global_k0,
                                work_elems,
                                blk_base_opt,
                            )?;

                            let zero_f = b.const_f32(0.0);
                            let emit_decode_pairs = |b: &B, check_tail_k: bool| -> Result<(), String> {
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
                                    if check_tail_k {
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
                                    if target_elem == MatrixElem::F32 {
                                        let off0 = if e0 == 0 {
                                            smem_chunk_base
                                        } else {
                                            b.add_u32(smem_chunk_base, b.const_u32(e0 * 4))
                                        };
                                        let off1 = b.add_u32(smem_chunk_base, b.const_u32(e1 * 4));
                                        b.st_shared_f32(off0, v0);
                                        b.st_shared_f32(off1, v1);
                                    } else {
                                        let packed = match target_elem {
                                            MatrixElem::F16 => b.pack_f32x2_to_f16x2_u32(v0, v1)?,
                                            MatrixElem::BF16 => b.pack_f32x2_to_bf16x2_u32(v0, v1)?,
                                            MatrixElem::TF32
                                            | MatrixElem::F32
                                            | MatrixElem::F8E4M3
                                            | MatrixElem::F8E5M2
                                            | MatrixElem::S8
                                            | MatrixElem::U8
                                            | MatrixElem::S32
                                            | MatrixElem::U32
                                            | MatrixElem::NvFp4
                                            | MatrixElem::MxFp4
                                            | MatrixElem::MxFp8 => {
                                                unreachable!("unexpected target_elem {target_elem:?}")
                                            }
                                        };
                                        let smem_off = if p == 0 {
                                            smem_chunk_base
                                        } else {
                                            b.add_u32(smem_chunk_base, b.const_u32(p * 4))
                                        };
                                        b.st_shared_u32(smem_off, packed);
                                    }
                                }
                                Ok(())
                            };
                            if exact_k {
                                emit_decode_pairs(b, false)?;
                            } else {
                                // Per-chunk/lane fast path (`global_k - global_k0 >= work_elems`):
                                // uniform on every full K-tile and per-chunk on the final partial
                                // tile, eliding per-element `k < K` comparisons and `selp`s.
                                let chunk_full_k = b.cmp_u32(
                                    SimtCmp::Ge,
                                    b.sub_u32(global_k, global_k0),
                                    b.const_u32(work_elems),
                                );
                                b.if_else(
                                    chunk_full_k,
                                    |b| emit_decode_pairs(b, false),
                                    |b| emit_decode_pairs(b, true),
                                )?;
                            }
                            Ok(())
                        },
                        |b| {
                            let zero_words = if target_elem == MatrixElem::F32 {
                                work_elems
                            } else {
                                work_elems / 2
                            };
                            for p in 0..zero_words {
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

        let zero_f = b.const_f32(0.0);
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

                if target_elem == MatrixElem::F32 {
                    let v0_cell = b.alloc_f32(zero_f);
                    let v1_cell = b.alloc_f32(zero_f);
                    b.if_else(
                        in_any,
                        |b| {
                            let (v0, v1_raw) = self.decode_pair_f32(b, global_r, global_k0)?;
                            let v1 = b.selp_f32(v1_raw, zero_f, in_k1);
                            b.assign_f32(v0_cell, v0);
                            b.assign_f32(v1_cell, v1);
                            Ok(())
                        },
                        |_| Ok(()),
                    )?;
                    let smem_off0 = b.add_u32(
                        smem_base,
                        b.add_u32(
                            b.mul_u32(local_r, stride_u),
                            b.shl_u32(local_k0, b.const_u32(2)),
                        ),
                    );
                    let smem_off1 = b.add_u32(smem_off0, b.const_u32(4));
                    b.st_shared_f32(smem_off0, v0_cell);
                    b.st_shared_f32(smem_off1, v1_cell);
                } else {
                    let packed_cell = b.alloc_u32(zero_u);
                    b.if_else(
                        in_any,
                        |b| {
                            let (v0, v1_raw) = self.decode_pair_f32(b, global_r, global_k0)?;
                            let v1 = b.selp_f32(v1_raw, zero_f, in_k1);
                            let packed = match target_elem {
                                MatrixElem::F16 => b.pack_f32x2_to_f16x2_u32(v0, v1)?,
                                MatrixElem::BF16 => b.pack_f32x2_to_bf16x2_u32(v0, v1)?,
                                MatrixElem::TF32
                                | MatrixElem::F32
                                | MatrixElem::F8E4M3
                                | MatrixElem::F8E5M2
                                | MatrixElem::S8
                                | MatrixElem::U8
                                | MatrixElem::S32
                                | MatrixElem::U32
                                | MatrixElem::NvFp4
                                | MatrixElem::MxFp4
                                | MatrixElem::MxFp8 => {
                                    unreachable!("unexpected target_elem {target_elem:?}")
                                }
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
                }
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
                        let addr_env = self.address_env(global_r)
                            .with_k_group(SimtVal64::U32(blk))
                            .with_col_k(SimtVal64::U32(k_origin));

                        let (scale_f, blk_base_opt) = match self.format.kind() {
                            RepresentationKind::PackedRows(row_layout) => {
                                let parts =
                                    decode_scale_parts(b, planes.scale_layout, sub, |pkt_off| {
                                        let (rp_idx, in_share) =
                                            resolve_packed_rows_packet_offset(row_layout, pkt_off)?;
                                        let addr = self.view.resolve_tile_and_lane(
                                            AddrExpr64::param(AddrParam::Batch),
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
                                    AddrExpr64::param(AddrParam::Batch),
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
                        let exact_k16 = self.logical_k_divisible_by(16);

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    use crate::lower::LoweringContext;
    use seismic_loop_ir::{SymExpr, TensorId, ValId};
    use seismic_schedule::{BatchedRank3ContractLayout, ContractionMap};

    fn batched_weight_map(b_tensor: TensorId, k: u32, b_group_expr: Option<PureExpr>) -> ContractionMap {
        ContractionMap {
            logical_m: SymExpr::Const(1),
            logical_n: SymExpr::Const(16),
            logical_k: SymExpr::Const(i64::from(k)),
            k_start: SymExpr::Const(0),
            k_step: SymExpr::Const(1),
            a_tensor: TensorId(1),
            a_physical_m: None,
            a_physical_k: None,
            origins: None,
            a_is_reshaped_rank3: false,
            b_tensor,
            b_physical_n: Some(SymExpr::Const(16)),
            b_physical_n_axis: Some(1),
            b_physical_k: Some(SymExpr::Const(i64::from(k))),
            output_body: None,
            batched_rank3: Some(BatchedRank3ContractLayout {
                batch_axis: seismic_loop_ir::AxisId(1),
                a_group_axis: 1,
                b_group_axis: 0,
                c_group_axis: 1,
                b_group_expr,
                cta_guards: Vec::new(),
            }),
        }
    }

    #[test]
    fn decode_tile_to_smem_fp_masks_poisoned_physical_tail_when_logical_k_not_divisible() {
        // Regression falsifier (Astra mu5fqm #1):
        // tile_k = 32, physical B extent/pitch = 64 (divisible by 32), logical K = 33
        // (not divisible by 32), with nonzero poisoned tail in [33..64).
        // `exact_k` must derive strictly from the logical K-loop bound, NOT physical
        // `tensor_extents[B].last()`, so tile 1 (`k_origin = 32`) decodes k=32 and
        // zero-masks every poisoned tail element in [33..64).
        let b_format = OperandFormat::from_registry_name("q8_0").expect("q8_0 operand format");
        let a_tensor = TensorId(0);
        let b_tensor = TensorId(1);
        let out_tensor = TensorId(2);

        // Build 1 row of Q8_0 with physical K = 64 (2 blocks * 34 bytes = 68 bytes).
        // Block 0 (k=0..32): all zeros.
        // Block 1 (k=32..64): f16 scale = 1.0 (0x3C00), code[0] (k=32) = 7,
        // codes[1..32] (k=33..64) = 99 (poisoned nonzero tail).
        let mut b_bytes = vec![0u8; 68];
        b_bytes[34] = 0x00;
        b_bytes[35] = 0x3C; // 1.0 in f16 little-endian
        b_bytes[36] = 7u8;
        for slot in &mut b_bytes[37..68] {
            *slot = 99u8;
        }

        let run_case = |logical_k: SymExpr, expected_exact_k: bool| -> Vec<f32> {
            let mut ctx = LoweringContext::default();
            ctx.abi.tensor_ordinals.insert(b_tensor, 0);
            ctx.abi.tensor_ordinals.insert(out_tensor, 1);
            ctx.abi
                .tensor_extents
                .insert(b_tensor, vec![SymExpr::Const(1), SymExpr::Const(64)]);
            ctx.abi
                .tensor_strides
                .insert(b_tensor, vec![SymExpr::Const(64), SymExpr::Const(1)]);

            let contract_map = ContractionMap {
                logical_m: SymExpr::Const(1),
                logical_n: SymExpr::Const(1),
                logical_k,
                k_start: SymExpr::Const(0),
                k_step: SymExpr::Const(1),
                a_tensor,
                a_physical_m: None,
                a_physical_k: None,
                origins: None,
                a_is_reshaped_rank3: false,
                b_tensor,
                b_physical_n: None,
                b_physical_n_axis: None,
                b_physical_k: Some(SymExpr::Const(64)),
                output_body: None,
                batched_rank3: None,
            };
            let env = LowerEnv::<CpuSimdEmitter>::new(&ctx);
            let b = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "decode_tile_k_tail_falsifier");
            let smem_base = env
                .alloc_dedicated_cta_smem_slot(&b, "operand_stream_test", "smem_tile", 16, 128)
                .expect("planned smem_tile");
            let n_ext = ResolvedExtent {
                runtime: b.const_u32(1),
                static_val: Some(1),
            };
            let k_ext = ResolvedExtent {
                runtime: b.const_u32(33),
                static_val: Some(33),
            };
            let reader = QuantizedRowReader::new(
                &b, b_tensor, &b_format, n_ext, k_ext, Some(&contract_map), &env,
            )
            .expect("QuantizedRowReader::new");
            assert_eq!(
                reader.logical_k_divisible_by(32),
                expected_exact_k,
                "logical_k_divisible_by(32) mismatch"
            );

            let tid = b.tid_x();
            reader
                .decode_tile_to_smem_fp(
                    &b,
                    smem_base,
                    b.const_u32(0),  // tile_n_origin
                    b.const_u32(32), // k_origin (final partial tile [32..64))
                    1,               // eff_tile_n
                    32,              // eff_tile_k
                    b.const_u32(1),  // global_n
                    b.const_u32(33), // global_k
                    MatrixElem::F32,
                    128, // padded_row_stride_bytes (32 * 4)
                    1,   // block_threads (tid=0 visits all 4 chunks of 8 elems)
                    tid,
                )
                .expect("decode_tile_to_smem_fp");

            // Copy decoded SMEM [0..32] f32s to global output buffer 1.
            let out_base = env.buf_base(&b, out_tensor).expect("out buf_base");
            for k in 0..32u32 {
                let off = b.const_u32(k * 4);
                let v = b.ld_shared_f32(off);
                b.st_global_f32(out_base, off, v);
            }

            let mut mem = CpuExecMemory::new();
            mem.set_bytes(0, b_bytes.clone());
            mem.set_bytes(1, vec![0xFFu8; 32 * 4]); // NaN sentinel
            let params = CpuExecParams::default();
            b.execute_active(&mut mem, &params, 1)
                .expect("execute decode_tile_to_smem_fp");
            (0..32)
                .map(|k| mem.read_f32(1, k).expect("read_f32"))
                .collect()
        };

        // 1. Static logical_k = 33 with physical B extent = 64: must NOT assume exact_k.
        let out_const = run_case(SymExpr::Const(33), false);
        assert_eq!(out_const[0], 7.0, "k=32 must decode to 7.0");
        for (i, &v) in out_const.iter().enumerate().skip(1) {
            assert_eq!(
                v.to_bits(),
                0.0f32.to_bits(),
                "poisoned tail k={} leaked into SMEM: got {v}",
                32 + i
            );
        }

        // 2. Dynamic logical_k = Param(K) (runtime 33) with physical B extent = 64: must NOT assume exact_k.
        let out_param = run_case(SymExpr::Param(ValId(99)), false);
        assert_eq!(out_param[0], 7.0, "k=32 must decode to 7.0");
        for (i, &v) in out_param.iter().enumerate().skip(1) {
            assert_eq!(
                v.to_bits(),
                0.0f32.to_bits(),
                "dynamic K poisoned tail k={} leaked into SMEM: got {v}",
                32 + i
            );
        }

        // 3. Proven-identical logical_k = Extent(B, 1) where tensor_extents[B][1] == 64: exact_k IS sound.
        let _ = run_case(
            SymExpr::Extent {
                tensor: b_tensor,
                axis: 1,
            },
            true,
        );
    }

    fn f16_bits_to_f32(bits: u16) -> f32 {
        let sign = u32::from(bits >> 15) << 31;
        let exp = u32::from((bits >> 10) & 0x1F);
        let frac = u32::from(bits & 0x03FF);
        let f32_bits = match exp {
            0 => {
                if frac == 0 {
                    sign
                } else {
                    // Subnormal f16 -> exact f32
                    let val = (frac as f32) * 2.0f32.powi(-24);
                    if sign != 0 {
                        (-val).to_bits()
                    } else {
                        val.to_bits()
                    }
                }
            }
            0x1F => sign | 0x7F80_0000 | (frac << 13),
            _ => sign | ((exp + 112) << 23) | (frac << 13),
        };
        f32::from_bits(f32_bits)
    }

    fn f32_to_f16_bits_rne(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let frac = bits & 0x007F_FFFF;
        if exp == 0xFF {
            return if frac == 0 {
                sign | 0x7C00
            } else {
                sign | 0x7E00 | ((frac >> 13) as u16)
            };
        }
        let unbiased = exp - 127;
        if unbiased > 15 {
            return sign | 0x7C00; // overflow -> inf
        }
        if unbiased < -25 {
            return sign; // underflow -> signed zero
        }
        if unbiased < -14 {
            // Subnormal f16
            let sig = 0x0080_0000u32 | frac;
            let shift = (-14 - unbiased) as u32 + 13;
            let mant = sig >> shift;
            let rem_mask = (1u32 << shift) - 1;
            let rem = sig & rem_mask;
            let half = 1u32 << (shift - 1);
            let rounded = if rem > half || (rem == half && (mant & 1) != 0) {
                mant + 1
            } else {
                mant
            };
            return sign | (rounded as u16);
        }
        let f16_exp = (unbiased + 15) as u32;
        let mant = frac >> 13;
        let rem = frac & 0x1FFF;
        let rounded = if rem > 0x1000 || (rem == 0x1000 && (mant & 1) != 0) {
            mant + 1
        } else {
            mant
        };
        if rounded == 0x0400 {
            let next_exp = f16_exp + 1;
            if next_exp >= 31 {
                sign | 0x7C00
            } else {
                sign | ((next_exp << 10) as u16)
            }
        } else {
            sign | ((f16_exp << 10) as u16) | (rounded as u16)
        }
    }

    fn fma_f16_rne(a: u16, b: u16, c: u16) -> u16 {
        let af = f64::from(f16_bits_to_f32(a));
        let bf = f64::from(f16_bits_to_f32(b));
        let cf = f64::from(f16_bits_to_f32(c));
        // `f64` has 53-bit significand (> 11+11+11), so `af.mul_add(bf, cf)` is exact
        // before single IEEE-754 RNE rounding to f16 (matching hardware `fma.rn.f16`).
        let exact = af.mul_add(bf, cf);
        f32_to_f16_bits_rne(exact as f32)
    }

    #[test]
    fn native_f16x2_swar_q8_0_and_q4_0_bit_exact() {
        // Exhaustively verify all 256 `i8` codes (`Q8_0` / `SignedI8`) and all 16 `Q4_0`
        // (`Offset(8)`) codes across representative & edge-case `f16` scales:
        // ±0.0, subnormals, normals, max finite (65504.0), negative scales, ±inf, NaN.
        let mut scales: Vec<u16> = vec![
            0x0000, // +0.0
            0x8000, // -0.0
            0x0001, // smallest +subnormal
            0x8001, // smallest -subnormal
            0x03FF, // largest +subnormal
            0x0400, // smallest +normal
            0x3C00, // +1.0
            0xBC00, // -1.0
            0x3555, // ~0.33325
            0x2E66, // ~0.1
            0x7BFF, // max finite +65504.0
            0xFBFF, // min finite -65504.0
            0x7C00, // +inf
            0xFC00, // -inf
            0x7E00, // qNaN
        ];
        // Also sweep a dense stride across all 65536 f16 bit patterns.
        for s in (0u16..=u16::MAX).step_by(257) {
            scales.push(s);
        }

        // Explicit denorm & signed-zero witnesses:
        // 1. Smallest positive f16 subnormal scale (0x0001 = 2^-24) * 127 -> 0x007F (exact subnormal, no FTZ).
        let q127 = fma_f16_rne(127u16 ^ 0x6480, 0x3C00, 0xE480);
        assert_eq!(fma_f16_rne(q127, 0x0001, 0x8000), 0x007F);
        // 2. Smallest negative f16 subnormal scale (0x8001) * 127 -> 0x807F.
        assert_eq!(fma_f16_rne(q127, 0x8001, 0x8000), 0x807F);
        // 3. Negative scale * 0 -> -0.0h (0x8000), proving `-0.0h` addend preserves IEEE-754 sign of zero.
        let q0 = fma_f16_rne(0u16 ^ 0x6480, 0x3C00, 0xE480);
        assert_eq!(q0, 0x0000);
        assert_eq!(fma_f16_rne(q0, 0xBC00, 0x8000), 0x8000);
        assert_eq!(fma_f16_rne(q0, 0x3C00, 0x8000), 0x0000);

        // 1. SignedI8 (Q8_0): `biased = raw ^ 0x6480`, `q = fma(biased, 1.0h, -1152.0h)`, `v = fma(q, s, -0.0h)`
        for &s_bits in &scales {
            let s_f32 = f16_bits_to_f32(s_bits);
            for raw in 0u16..=255u16 {
                let q_i8 = (raw as u8) as i8;
                let ref_bits = f32_to_f16_bits_rne(f32::from(q_i8) * s_f32);
                let biased = raw ^ 0x6480;
                let q_h = fma_f16_rne(biased, 0x3C00, 0xE480);
                let got_bits = fma_f16_rne(q_h, s_bits, 0x8000);
                let ref_is_nan = (ref_bits & 0x7FFF) > 0x7C00;
                let got_is_nan = (got_bits & 0x7FFF) > 0x7C00;
                if ref_is_nan {
                    assert!(got_is_nan, "expected NaN for q={q_i8}, scale=0x{s_bits:04X}");
                } else {
                    assert_eq!(
                        got_bits, ref_bits,
                        "SignedI8 mismatch for q={q_i8}, scale=0x{s_bits:04X}: got 0x{got_bits:04X}, ref 0x{ref_bits:04X}"
                    );
                }
            }
        }

        // 2. Offset(8) (Q4_0): `biased = raw | 0x6400`, `q = fma(biased, 1.0h, -1032.0h)`, `v = fma(q, s, -0.0h)`
        for &s_bits in &scales {
            let s_f32 = f16_bits_to_f32(s_bits);
            for raw in 0u16..16u16 {
                let q_i16 = (raw as i16) - 8;
                let ref_bits = f32_to_f16_bits_rne(f32::from(q_i16) * s_f32);
                let biased = raw | 0x6400;
                let q_h = fma_f16_rne(biased, 0x3C00, 0xE408);
                let got_bits = fma_f16_rne(q_h, s_bits, 0x8000);
                let ref_is_nan = (ref_bits & 0x7FFF) > 0x7C00;
                let got_is_nan = (got_bits & 0x7FFF) > 0x7C00;
                if ref_is_nan {
                    assert!(got_is_nan, "expected NaN for q={q_i16}, scale=0x{s_bits:04X}");
                } else {
                    assert_eq!(
                        got_bits, ref_bits,
                        "Offset(8) mismatch for q={q_i16}, scale=0x{s_bits:04X}: got 0x{got_bits:04X}, ref 0x{ref_bits:04X}"
                    );
                }
            }
        }
    }

    #[test]
    fn native_f16x2_detect_guards_non_f16_scales_and_targets() {
        let q8_0 = OperandFormat::from_registry_name("q8_0").expect("q8_0");
        let q8g32s = OperandFormat::from_registry_name("q8g32s").expect("q8g32s");
        let q8g32 = OperandFormat::from_registry_name("q8g32").expect("q8g32");
        let q4_0 = OperandFormat::from_registry_name("q4_0").expect("q4_0");
        let q4_1 = OperandFormat::from_registry_name("q4_1").expect("q4_1");

        // DirectF16 (no bias) + F16 target => enabled.
        assert!(NativeF16x2Dequant::detect(q8_0.planes().unwrap(), MatrixElem::F16).is_some());
        assert!(NativeF16x2Dequant::detect(q8g32s.planes().unwrap(), MatrixElem::F16).is_some());
        assert!(NativeF16x2Dequant::detect(q4_0.planes().unwrap(), MatrixElem::F16).is_some());

        // DirectF32 scale (q8g32) MUST NOT narrow scale to F16!
        assert!(NativeF16x2Dequant::detect(q8g32.planes().unwrap(), MatrixElem::F16).is_none());

        // DirectF16 with bias (q4_1) stays on F32 path.
        assert!(NativeF16x2Dequant::detect(q4_1.planes().unwrap(), MatrixElem::F16).is_none());

        // Non-F16 targets stay on their native paths.
        assert!(NativeF16x2Dequant::detect(q8_0.planes().unwrap(), MatrixElem::F32).is_none());
        assert!(NativeF16x2Dequant::detect(q8_0.planes().unwrap(), MatrixElem::BF16).is_none());
    }

    #[test]
    fn decode_tile_to_smem_fp_q8_0_native_f16x2_msl_ptx_spirv_and_tail_k() {
        use crate::msl::{MslEmitter, MslVersion};
        use crate::ptx::{PtxArch, PtxEmitter};
        use crate::spirv::{SpirvEmitter, SpirvTarget};
        use crate::DirectLaunchAbi;

        let b_tensor = TensorId(0);
        let q8_0 = OperandFormat::from_registry_name("q8_0").expect("q8_0");
        let q8g32 = OperandFormat::from_registry_name("q8g32").expect("q8g32");

        fn emit_decode<B: SimtBuilder>(
            b: &B,
            b_tensor: TensorId,
            fmt: &OperandFormat,
            k_val: u32,
        ) {
            let mut ctx = LoweringContext::default();
            ctx.abi.tensor_ordinals.insert(b_tensor, 0);
            ctx.abi.tensor_origin_aligned_16b.insert(b_tensor);
            ctx.abi.tensor_extents.insert(
                b_tensor,
                vec![SymExpr::Const(16), SymExpr::Const(i64::from(k_val))],
            );
            ctx.abi.tensor_strides.insert(
                b_tensor,
                vec![SymExpr::Const(i64::from(k_val)), SymExpr::Const(1)],
            );
            let env = LowerEnv::new(&ctx);
            let smem_base = env
                .alloc_dedicated_cta_smem_slot(b, "operand_stream_test", "smem_b", 16, 16 * 32 * 2)
                .expect("planned smem_b");
            let n_ext = ResolvedExtent {
                runtime: b.const_u32(16),
                static_val: Some(16),
            };
            let k_ext = ResolvedExtent {
                runtime: b.const_u32(k_val),
                static_val: Some(k_val),
            };
            let reader =
                QuantizedRowReader::new(b, b_tensor, fmt, n_ext, k_ext, None, &env)
                    .expect("QuantizedRowReader::new");
            let tid = b.tid_x();
            reader
                .decode_tile_to_smem_fp(
                    b,
                    smem_base,
                    b.const_u32(0),
                    b.const_u32(0),
                    16,
                    32,
                    b.const_u32(16),
                    b.const_u32(k_val),
                    MatrixElem::F16,
                    64,
                    16,
                    tid,
                )
                .expect("decode_tile_to_smem_fp");
        }

        // 1. MSL (exact K=64): zero f32 ops, zero half(f32_...), native half2 fma.
        let msl = MslEmitter::new(
            MslVersion::Metal3_1,
            "q8_0_f16x2_msl",
            DirectLaunchAbi::new(1, 0),
        );
        emit_decode(&msl, b_tensor, &q8_0, 64);
        let msl_src = msl.finish();
        let msl_fma_h2 = msl_src.matches("fma(h2_").count();
        let msl_f32_cvt = msl_src.matches("half(f32_").count();
        let msl_f32_ops = msl_src.matches("float f32_").count();
        eprintln!(
            "[W10B MSL q8_0 16x32] fma(h2_)={msl_fma_h2}, half(f32_)={msl_f32_cvt}, float f32_={msl_f32_ops}"
        );
        assert_eq!(msl_fma_h2, 32, "expected 32 half2 FMAs (2 per pair * 16 pairs)");
        assert_eq!(msl_f32_cvt, 0, "expected zero f32->f16 pack conversions in MSL");
        assert_eq!(msl_f32_ops, 0, "expected zero f32 ops in MSL Q8_0 decode");
        assert!(msl_src.contains("0x64806480u"), "expected XOR magic constant in MSL");

        // 2. PTX (exact K=64): native fma.rn.f16x2 + prmt.b32 + xor.b32, zero f32 ops/cvts.
        let ptx = PtxEmitter::new(
            PtxArch::Sm120,
            "q8_0_f16x2_ptx",
            DirectLaunchAbi::new(1, 0),
        );
        emit_decode(&ptx, b_tensor, &q8_0, 64);
        let ptx_src = ptx.finish();
        let ptx_fma_h2 = ptx_src.matches("fma.rn.f16x2").count();
        let ptx_prmt = ptx_src.matches("prmt.b32").count();
        let ptx_cvt_f16x2_f32 = ptx_src.matches("cvt.rn.f16x2.f32").count();
        let ptx_cvt_f32_f16 = ptx_src.matches("cvt.f32.f16").count();
        let ptx_mul_f32 = ptx_src.matches("mul.rn.f32").count();
        let ptx_add_f32 = ptx_src.matches("add.rn.f32").count();
        let ptx_ld_u16 = ptx_src.matches("ld.global.u16").count();
        let ptx_ld_u32 = ptx_src
            .lines()
            .filter(|l| l.contains("ld.global.") && l.contains(".u32 "))
            .count();
        eprintln!(
            "[W10B PTX q8_0 16x32] fma.rn.f16x2={ptx_fma_h2}, prmt.b32={ptx_prmt}, ld.global.*.u32={ptx_ld_u32}, ld.global.u16={ptx_ld_u16}, cvt.f16x2.f32={ptx_cvt_f16x2_f32}, cvt.f32.f16={ptx_cvt_f32_f16}, mul.f32={ptx_mul_f32}, add.f32={ptx_add_f32}"
        );
        assert_eq!(ptx_fma_h2, 32, "expected 32 fma.rn.f16x2 in PTX");
        assert_eq!(
            ptx_prmt, 24,
            "expected 24 prmt.b32 in PTX (8 align-down word merges + 16 pair expands)"
        );
        assert_eq!(
            ptx_ld_u32, 8,
            "expected 8 coalesced align-down u32 loads per 32-elem q8_0 block"
        );
        assert_eq!(
            ptx_ld_u16, 2,
            "expected 1 scale u16 load + 1 in-bounds tail u16 load (down from 17)"
        );
        assert_eq!(ptx_cvt_f16x2_f32, 0, "expected zero cvt.rn.f16x2.f32 in PTX");
        assert_eq!(ptx_cvt_f32_f16, 0, "expected zero cvt.f32.f16 in PTX");
        assert_eq!(ptx_mul_f32, 0, "expected zero mul.rn.f32 in PTX");
        assert_eq!(ptx_add_f32, 0, "expected zero add.rn.f32 in PTX");

        // 3. PTX tail-K (K=33, not divisible by 32): zero f32 ops, clean u32 masking.
        let ptx_tail = PtxEmitter::new(
            PtxArch::Sm120,
            "q8_0_f16x2_ptx_tail",
            DirectLaunchAbi::new(1, 0),
        );
        emit_decode(&ptx_tail, b_tensor, &q8_0, 33);
        let ptx_tail_src = ptx_tail.finish();
        assert_eq!(ptx_tail_src.matches("cvt.rn.f16x2.f32").count(), 0);
        assert_eq!(ptx_tail_src.matches("mul.rn.f32").count(), 0);
        assert!(ptx_tail_src.contains("selp.u32"));

        // 4a. SPIR-V with FLOAT16 + exact_math (DenormPreserve/RTE/SZINP 16): admits native F16x2.
        let spv_exact = SpirvEmitter::new(
            SpirvTarget::vulkan_1_2(),
            "q8_0_f16x2_spv_exact",
            DirectLaunchAbi::new(1, 0),
        );
        spv_exact.set_kernel_meta(crate::KernelMeta {
            block_threads: 16,
            min_ctas_per_sm: 1,
            required_min_ctas_per_sm: 0,
            required_subgroup_size: None,
            max_smem_bytes: 0,
            pdl_policy: crate::PdlPolicy::disabled(),
        });
        spv_exact.set_exact_math(true);
        assert!(
            spv_exact.supports_native_f16x2(),
            "Vulkan 1.2 baseline with exact_math must admit native F16x2"
        );
        emit_decode(&spv_exact, b_tensor, &q8_0, 64);
        let spv_exact_mod = spv_exact.finish();
        assert!(!spv_exact_mod.words.is_empty());
        assert_eq!(spv_exact_mod.words[0], 0x0723_0203, "valid SPIR-V magic number");

        // 4b. SPIR-V without exact_math (no DenormPreserve 16) or without FLOAT16 cap:
        // must reject native F16x2 purely via capability check with ZERO speculative half2 ops.
        let spv_no_exact = SpirvEmitter::new(
            SpirvTarget::vulkan_1_2(),
            "q8_0_f16x2_spv_no_exact",
            DirectLaunchAbi::new(1, 0),
        );
        assert!(
            !spv_no_exact.supports_native_f16x2(),
            "SPIR-V without exact_math (no DenormPreserve 16) must not admit native F16x2"
        );
        let no_f16_target = SpirvTarget::vulkan_1_2().with_caps(crate::spirv::SpirvCapFlags::BDA);
        let spv_no_f16 = SpirvEmitter::new(
            no_f16_target,
            "q8_0_f16x2_spv_no_f16",
            DirectLaunchAbi::new(1, 0),
        );
        spv_no_f16.set_exact_math(true);
        assert!(
            !spv_no_f16.supports_native_f16x2(),
            "SPIR-V without FLOAT16 cap must not admit native F16x2"
        );

        // 5. DirectF32 scale (q8g32): must stay on F32 scale path (no F16 scale narrowing).
        let ptx_f32scale = PtxEmitter::new(
            PtxArch::Sm120,
            "q8g32_f32scale_ptx",
            DirectLaunchAbi::new(1, 0),
        );
        emit_decode(&ptx_f32scale, b_tensor, &q8g32, 64);
        let ptx_f32scale_src = ptx_f32scale.finish();
        assert_eq!(ptx_f32scale_src.matches("fma.rn.f16x2").count(), 0);
        assert!(ptx_f32scale_src.matches("cvt.rn.f16x2.f32").count() > 0);
    }

    #[test]
    fn decode_tile_to_smem_fp_rows16_batched_reads_correct_bank() {
        use crate::ptx::{PtxArch, PtxEmitter};
        use crate::DirectLaunchAbi;

        // Distinct codes and scales expose a misplaced matrix coordinate
        // even when only one of the two address calculations is wrong.
        let fmt = OperandFormat::from_registry_name("q8g32s@rows16").expect("q8g32s@rows16");
        let planes = fmt.planes().expect("q8g32s@rows16 planes");
        let RepresentationKind::PackedRows(row_layout) = fmt.kind() else {
            panic!("expected PackedRows for q8g32s@rows16");
        };
        let plan = fmt.physical_address_plan().expect("plan");
        let view = BoundPhysicalView::new(plan, BoundViewOrigin::Contiguous { byte_offset: 0 })
            .expect("view");

        let seismic_operand::ScaleLayout::DirectF16 { scale_offset, .. } = planes.scale_layout
        else {
            panic!("expected DirectF16 scale for q8g32s@rows16");
        };
        let (scale_rp_idx, scale_in_share) =
            resolve_packed_rows_packet_offset(row_layout, scale_offset).expect("scale plane");
        let code_cp_idx = row_layout
            .planes
            .iter()
            .position(|p| matches!(p.content, RowPlaneContent::Codes { shift: 0, bits: 8 }))
            .expect("codes plane");

        // Each axis order has its own physical row count and matrix stride.
        let b_tensor = TensorId(0);
        let out_tensor = TensorId(1);
        for (group_axis, rows, group) in [(0, 16u64, 1u32), (0, 16, 0), (1, 16, 13), (1, 1, 0)] {
            let bank_bytes = row_layout.bytes(&[rows, 32]).unwrap() as usize;
            let eval_const = |expr: &AddrExpr64, batch: u64, row: u64, col_k: u64| -> usize {
                let env = seismic_operand::AddrEnv {
                    k: Some(32),
                    n: Some(rows),
                    batch: Some(batch),
                    row: Some(row),
                    k_group: Some(0),
                    col_k: Some(col_k),
                    lane: None,
                };
                expr.eval_u64(&env).expect("eval addr") as usize
            };

            let mut buf = vec![0u8; 2 * bank_bytes];

            let bank_codes: [i8; 2] = [7, -7];
            for (bank, &code_val) in bank_codes.iter().enumerate() {
                for r in 0..rows {
                    let s_addr = view
                        .resolve_tile_and_lane(
                            AddrExpr64::param(AddrParam::Batch),
                            AddrExpr64::param(AddrParam::Row),
                            AddrExpr64::param(AddrParam::KGroup),
                            scale_rp_idx,
                        )
                        .expect("scale addr");
                    let s_off = eval_const(&s_addr.byte_offset, bank as u64, r, 0)
                        + (scale_in_share as usize);
                    buf[s_off] = 0x00;
                    buf[s_off + 1] = if bank == 0 { 0x3C } else { 0x40 }; // f16 1 or 2

                    for k in 0..32u64 {
                        let (c_addr, _) = view
                            .resolve_code_element(
                                AddrExpr64::param(AddrParam::Batch),
                                AddrExpr64::param(AddrParam::Row),
                                AddrExpr64::param(AddrParam::ColK),
                                code_cp_idx,
                            )
                            .expect("code addr");
                        let c_off = eval_const(&c_addr.byte_offset, bank as u64, r, k);
                        buf[c_off] = code_val as u8;
                    }
                }
            }

            let rows = rows as i64;
            let n = if group_axis == 0 { 16u32 } else { 2 };
            let mut ctx = LoweringContext::default();
            ctx.abi.tensor_ordinals.insert(b_tensor, 0);
            ctx.abi.tensor_ordinals.insert(out_tensor, 1);
            ctx.abi.tensor_extents.insert(
                b_tensor,
                vec![SymExpr::Const(2), SymExpr::Const(rows), SymExpr::Const(32)],
            );
            ctx.abi.tensor_strides.insert(
                b_tensor,
                vec![
                    SymExpr::Const(rows * 32),
                    SymExpr::Const(32),
                    SymExpr::Const(1),
                ],
            );
            let env = LowerEnv::<CpuSimdEmitter>::new(&ctx);
            let b = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "rows16_batched_witness");
            let smem_base = env
                .alloc_dedicated_cta_smem_slot(&b, "operand_stream_test", "smem_b", 16, 16 * 32 * 4)
                .expect("planned smem_b");
            let n_ext = ResolvedExtent {
                runtime: b.const_u32(n),
                static_val: Some(n),
            };
            let k_ext = ResolvedExtent {
                runtime: b.const_u32(32),
                static_val: Some(32),
            };
            let batch_expr = PureExpr::Const(seismic_lang::reference_math::ReferenceScalar::U32(group));
            let mut map = batched_weight_map(b_tensor, 32, Some(batch_expr));
            map.batched_rank3.as_mut().unwrap().b_group_axis = group_axis;
            map.b_physical_n_axis = Some(1 - group_axis);
            map.logical_n = SymExpr::Const(i64::from(n));
            map.b_physical_n = Some(map.logical_n.clone());
            let reader = QuantizedRowReader::new(
                &b,
                b_tensor,
                &fmt,
                n_ext,
                k_ext,
                Some(&map),
                &env,
            )
            .expect("QuantizedRowReader::new");
            let tid = b.tid_x();
            reader
                .decode_tile_to_smem_fp(
                    &b,
                    smem_base,
                    b.const_u32(0),
                    b.const_u32(0),
                    16,
                    32,
                    b.const_u32(n),
                    b.const_u32(32),
                    MatrixElem::F32,
                    32 * 4,
                    1,
                    tid,
                )
                .expect("decode_tile_to_smem_fp");
            let out_base = env.buf_base(&b, out_tensor).expect("out_base");
            for idx in 0..(16 * 32u32) {
                let off = b.const_u32(idx * 4);
                let v = b.ld_shared_f32(off);
                b.st_global_f32(out_base, off, v);
            }

            let mut mem = CpuExecMemory::new();
            mem.set_bytes(0, buf);
            mem.set_bytes(1, vec![0xFFu8; 16 * 32 * 4]);
            b.execute_active(&mut mem, &CpuExecParams::default(), 1)
                .expect("execute rows16 batched");
            for idx in 0..(16 * 32) {
                let column = idx / 32;
                let bank = if group_axis == 0 { group as usize } else { column };
                let expected = if column < n as usize {
                    f32::from(bank_codes[bank]) * (bank + 1) as f32
                } else {
                    0.0
                };
                let got = mem.read_f32(1, idx).expect("read_f32");
                assert_eq!(
                    got, expected,
                    "group axis {group_axis} rows {rows} group {group} bank {bank} elem {idx}: got {got}, expected {expected}"
                );
            }
        }

        // Also verify `load_chunk_raw_pairs` (F16x2 native path) on PTX emits batch stride
        // (`ctaid.z`) for BOTH scales and codes when `batch_axis = Some(0)`.
        let mut ctx = LoweringContext::default();
        ctx.abi.tensor_ordinals.insert(b_tensor, 0);
        ctx.abi.tensor_origin_aligned_16b.insert(b_tensor);
        ctx.abi.tensor_extents.insert(
            b_tensor,
            vec![SymExpr::Const(2), SymExpr::Const(16), SymExpr::Const(32)],
        );
        ctx.abi.tensor_strides.insert(
            b_tensor,
            vec![
                SymExpr::Const(16 * 32),
                SymExpr::Const(32),
                SymExpr::Const(1),
            ],
        );
        let env = LowerEnv::<PtxEmitter>::new(&ctx);
        let ptx = PtxEmitter::new(
            PtxArch::Sm120,
            "rows16_batched_f16x2_ptx",
            DirectLaunchAbi::new(1, 0),
        );
        let smem_base = env
            .alloc_dedicated_cta_smem_slot(&ptx, "operand_stream_test", "smem_b", 16, 16 * 32 * 2)
            .expect("planned smem_b");
        let n_ext = ResolvedExtent {
            runtime: ptx.const_u32(16),
            static_val: Some(16),
        };
        let k_ext = ResolvedExtent {
            runtime: ptx.const_u32(32),
            static_val: Some(32),
        };
        let map = batched_weight_map(b_tensor, 32, None);
        let reader = QuantizedRowReader::new(
            &ptx,
            b_tensor,
            &fmt,
            n_ext,
            k_ext,
            Some(&map),
            &env,
        )
        .expect("QuantizedRowReader::new PTX");
        let tid = ptx.tid_x();
        reader
            .decode_tile_to_smem_fp(
                &ptx,
                smem_base,
                ptx.const_u32(0),
                ptx.const_u32(0),
                16,
                32,
                ptx.const_u32(16),
                ptx.const_u32(32),
                MatrixElem::F16,
                64,
                16,
                tid,
            )
            .expect("decode_tile_to_smem_fp PTX");
        let ptx_src = ptx.finish();
        assert_eq!(ptx_src.matches("fma.rn.f16x2").count(), 32);
        assert_eq!(ptx_src.matches("cvt.rn.f16x2.f32").count(), 0);
        // Both scale address and code address must multiply by `bank_bytes` (batch stride in hex).
        let bank_bytes = row_layout.bytes(&[16, 32]).unwrap();
        let bank_stride_hex = format!("0x{bank_bytes:08X}");
        assert!(
            ptx_src.matches(&bank_stride_hex).count() >= 2,
            "expected batch stride {bank_stride_hex} ({bank_bytes}) in both scale and code address calculations:\n{ptx_src}"
        );
        assert_eq!(ptx_src.matches("prmt.b32").count(), 16);
    }

    fn f32_to_bf16_bits_rne(v: f32) -> u16 {
        let bits = v.to_bits();
        let exp = (bits >> 23) & 0xFF;
        let frac = bits & 0x007F_FFFF;
        if exp == 0xFF {
            if frac == 0 {
                return (bits >> 16) as u16; // ±inf
            }
            // qNaN preserving quiet bit
            return ((bits >> 16) as u16) | 0x0040;
        }
        // IEEE-754 round-to-nearest-even from f32 to bf16:
        // add 0x7FFF + lsb(bf16), then shift right by 16.
        let lsb = (bits >> 16) & 1;
        let rounded = bits.wrapping_add(0x7FFF + lsb);
        (rounded >> 16) as u16
    }

    #[test]
    fn f16x2_swar_bf16_q8_0_and_q4_0_bit_exact() {
        // Explicit Astra mu59jt witness (both q8_0 and q4_0):
        // q = 3, f16 scale = 0x3C03 (1.0029296875) -> exact f32 product = 3.0087890625
        // -> single final RNE rounding to BF16 = 3.015625 (0x4041).
        // Rounding scale to BF16 first OR multiplying in F16 gives 3.0 (0x4040) — WRONG!
        {
            let s_f32 = f16_bits_to_f32(0x3C03);
            let q8_h = fma_f16_rne(3u16 ^ 0x6480, 0x3C00, 0xE480);
            let q8_bf16 = f32_to_bf16_bits_rne(f16_bits_to_f32(q8_h) * s_f32);
            assert_eq!(
                q8_bf16, 0x4041,
                "q8_0 witness (q=3, scale=0x3C03) must round to 0x4041 (3.015625), got 0x{q8_bf16:04X}"
            );
            let q4_raw = (3 + 8) as u16; // Offset(8): raw=11 -> q=3
            let q4_h = fma_f16_rne(q4_raw | 0x6400, 0x3C00, 0xE408);
            let q4_bf16 = f32_to_bf16_bits_rne(f16_bits_to_f32(q4_h) * s_f32);
            assert_eq!(
                q4_bf16, 0x4041,
                "q4_0 witness (q=3, scale=0x3C03) must round to 0x4041 (3.015625), got 0x{q4_bf16:04X}"
            );
        }

        // Explicit subnormal & signed-zero witnesses:
        {
            let q127_h = fma_f16_rne(127u16 ^ 0x6480, 0x3C00, 0xE480);
            assert_eq!(
                f32_to_bf16_bits_rne(f16_bits_to_f32(q127_h) * f16_bits_to_f32(0x0001)),
                f32_to_bf16_bits_rne(127.0f32 * f16_bits_to_f32(0x0001))
            );
            assert_eq!(
                f32_to_bf16_bits_rne(f16_bits_to_f32(q127_h) * f16_bits_to_f32(0x8001)),
                f32_to_bf16_bits_rne(127.0f32 * f16_bits_to_f32(0x8001))
            );
            let q0_h = fma_f16_rne(0u16 ^ 0x6480, 0x3C00, 0xE480);
            assert_eq!(
                f32_to_bf16_bits_rne(f16_bits_to_f32(q0_h) * f16_bits_to_f32(0xBC00)),
                0x8000 // -0.0bf16
            );
            assert_eq!(
                f32_to_bf16_bits_rne(f16_bits_to_f32(q0_h) * f16_bits_to_f32(0x3C00)),
                0x0000 // +0.0bf16
            );
        }

        let mut scales_f32: Vec<f32> = [
            0x0000u16, // +0.0
            0x8000,    // -0.0
            0x0001,    // smallest +subnormal f16
            0x8001,    // smallest -subnormal f16
            0x03FF,    // largest +subnormal f16
            0x0400,    // smallest +normal f16
            0x3C00,    // +1.0
            0xBC00,    // -1.0
            0x3C03,    // Astra mu59jt witness scale
            0x3555,    // ~0.33325
            0x2E66,    // ~0.1
            0x7BFF,    // max finite +65504.0 (127 * 65504 overflows f16, finite in bf16!)
            0xFBFF,    // min finite -65504.0
            0x7C00,    // +inf
            0xFC00,    // -inf
            0x7E00,    // qNaN
        ]
        .into_iter()
        .map(f16_bits_to_f32)
        .collect();
        for s in (0u16..=u16::MAX).step_by(257) {
            scales_f32.push(f16_bits_to_f32(s));
        }
        // Also cover DirectF32 scales (huge, tiny subnormal, negative).
        scales_f32.extend_from_slice(&[1e30f32, -1e30f32, 1e-40f32, -1e-40f32, -0.33333334f32]);

        // 1. All 256 SignedI8 codes (q8_0 / q8g32s / q8g32):
        for &s_f32 in &scales_f32 {
            for raw in 0u16..=255u16 {
                let q_i8 = (raw as u8) as i8;
                let ref_bits = f32_to_bf16_bits_rne(f32::from(q_i8) * s_f32);
                let q_h = fma_f16_rne(raw ^ 0x6480, 0x3C00, 0xE480);
                let got_bits = f32_to_bf16_bits_rne(f16_bits_to_f32(q_h) * s_f32);
                let ref_is_nan = (ref_bits & 0x7FFF) > 0x7F80;
                let got_is_nan = (got_bits & 0x7FFF) > 0x7F80;
                if ref_is_nan {
                    assert!(got_is_nan, "expected NaN for q={q_i8}, scale={s_f32:e}");
                } else {
                    assert_eq!(
                        got_bits, ref_bits,
                        "BF16 SignedI8 mismatch for q={q_i8}, scale={s_f32:e}: got 0x{got_bits:04X}, ref 0x{ref_bits:04X}"
                    );
                }
            }
        }

        // 2. All 16 Offset(8) codes (q4_0):
        for &s_f32 in &scales_f32 {
            for raw in 0u16..16u16 {
                let q_i16 = (raw as i16) - 8;
                let ref_bits = f32_to_bf16_bits_rne(f32::from(q_i16) * s_f32);
                let q_h = fma_f16_rne(raw | 0x6400, 0x3C00, 0xE408);
                let got_bits = f32_to_bf16_bits_rne(f16_bits_to_f32(q_h) * s_f32);
                let ref_is_nan = (ref_bits & 0x7FFF) > 0x7F80;
                let got_is_nan = (got_bits & 0x7FFF) > 0x7F80;
                if ref_is_nan {
                    assert!(got_is_nan, "expected NaN for q={q_i16}, scale={s_f32:e}");
                } else {
                    assert_eq!(
                        got_bits, ref_bits,
                        "BF16 Offset(8) mismatch for q={q_i16}, scale={s_f32:e}: got 0x{got_bits:04X}, ref 0x{ref_bits:04X}"
                    );
                }
            }
        }
    }

    #[test]
    fn decode_tile_to_smem_fp_bf16_swar_msl_ptx_spirv_tail_k_and_rows16_batched() {
        use crate::msl::{MslEmitter, MslVersion};
        use crate::ptx::{PtxArch, PtxEmitter};
        use crate::spirv::{SpirvEmitter, SpirvTarget};
        use crate::DirectLaunchAbi;

        let b_tensor = TensorId(0);
        let q8_0 = OperandFormat::from_registry_name("q8_0").expect("q8_0");
        let q8_rows16 = OperandFormat::from_registry_name("q8g32s@rows16").expect("q8g32s@rows16");
        let q4_0 = OperandFormat::from_registry_name("q4_0").expect("q4_0");

        fn emit_bf16<B: SimtBuilder>(
            b: &B,
            b_tensor: TensorId,
            fmt: &OperandFormat,
            k_val: u32,
            batch_g: Option<u32>,
        ) {
            let mut ctx = LoweringContext::default();
            ctx.abi.tensor_ordinals.insert(b_tensor, 0);
            ctx.abi.tensor_origin_aligned_16b.insert(b_tensor);
            if let Some(g) = batch_g {
                ctx.abi.tensor_extents.insert(
                    b_tensor,
                    vec![
                        SymExpr::Const(i64::from(g)),
                        SymExpr::Const(16),
                        SymExpr::Const(i64::from(k_val)),
                    ],
                );
                ctx.abi.tensor_strides.insert(
                    b_tensor,
                    vec![
                        SymExpr::Const(16 * i64::from(k_val)),
                        SymExpr::Const(i64::from(k_val)),
                        SymExpr::Const(1),
                    ],
                );
            } else {
                ctx.abi.tensor_extents.insert(
                    b_tensor,
                    vec![SymExpr::Const(16), SymExpr::Const(i64::from(k_val))],
                );
                ctx.abi.tensor_strides.insert(
                    b_tensor,
                    vec![SymExpr::Const(i64::from(k_val)), SymExpr::Const(1)],
                );
            }
            let env = LowerEnv::new(&ctx);
            let smem_base = env
                .alloc_dedicated_cta_smem_slot(b, "operand_stream_test", "smem_b", 16, 16 * 32 * 2)
                .expect("planned smem_b");
            let n_ext = ResolvedExtent {
                runtime: b.const_u32(16),
                static_val: Some(16),
            };
            let k_ext = ResolvedExtent {
                runtime: b.const_u32(k_val),
                static_val: Some(k_val),
            };
            let map = batch_g.map(|_| batched_weight_map(b_tensor, k_val, None));
            let reader = QuantizedRowReader::new(
                b,
                b_tensor,
                fmt,
                n_ext,
                k_ext,
                map.as_ref(),
                &env,
            )
            .expect("QuantizedRowReader::new");
            let tid = b.tid_x();
            reader
                .decode_tile_to_smem_fp(
                    b,
                    smem_base,
                    b.const_u32(0),
                    b.const_u32(0),
                    16,
                    32,
                    b.const_u32(16),
                    b.const_u32(k_val),
                    MatrixElem::BF16,
                    64,
                    16,
                    tid,
                )
                .expect("decode_tile_to_smem_fp BF16");
        }

        let count_ptx_insns = |src: &str| -> usize {
            src.lines()
                .map(str::trim)
                .filter(|l| l.ends_with(';') && !l.starts_with('.') && !l.starts_with("//"))
                .count()
        };
        let count_msl_stmts = |src: &str| -> usize {
            src.lines()
                .map(str::trim)
                .filter(|l| {
                    l.ends_with(';')
                        && (l.starts_with("const ")
                            || l.starts_with("uint ")
                            || l.starts_with("float ")
                            || l.starts_with("half2 ")
                            || l.starts_with("ulong ")
                            || l.starts_with("bool ")
                            || l.starts_with("*(threadgroup "))
                })
                .count()
        };

        // 1. MSL & PTX exact-K codegen + instruction counts for q8_0, q8g32s@rows16, q4_0.
        for (name, fmt, k_val, exp_ld_u16, exp_prmt) in [
            ("q8_0", &q8_0, 64u32, 2usize, 24usize),
            ("q8g32s@rows16", &q8_rows16, 32u32, 1usize, 16usize),
            ("q4_0", &q4_0, 64u32, 9usize, 8usize),
        ] {
            let msl = MslEmitter::new(
                MslVersion::Metal3_1,
                "bf16_swar_msl",
                DirectLaunchAbi::new(1, 0),
            );
            emit_bf16(&msl, b_tensor, fmt, k_val, None);
            let msl_src = msl.finish();

            let ptx = PtxEmitter::new(
                PtxArch::Sm120,
                "bf16_swar_ptx",
                DirectLaunchAbi::new(1, 0),
            );
            emit_bf16(&ptx, b_tensor, fmt, k_val, None);
            let ptx_src = ptx.finish();

            eprintln!(
                "[W12F BF16 {name}] MSL stmts={} (fma_h2={}, bfloat2={}) | PTX insns={} (ld_u8={}, ld_u16={}, ld_v4={}, prmt={}, fma_h2={}, mul_f32={}, add_f32={}, lop3={}, shr={}, and={}, shl={}, or={}, cvt_bf16x2={})",
                count_msl_stmts(&msl_src),
                msl_src.matches("fma(h2_").count(),
                msl_src.matches("bfloat2(").count(),
                count_ptx_insns(&ptx_src),
                ptx_src.matches("ld.global.u8").count(),
                ptx_src.matches("ld.global.u16").count(),
                ptx_src.matches("ld.global.nc.v4.u32").count()
                    + ptx_src.matches("ld.global.v4.u32").count(),
                ptx_src.matches("prmt.b32").count(),
                ptx_src.matches("fma.rn.f16x2").count(),
                ptx_src.matches("mul.rn.f32").count(),
                ptx_src.matches("add.rn.f32").count(),
                ptx_src.matches("lop3.b32").count(),
                ptx_src.matches("shr.u32").count(),
                ptx_src.matches("and.b32").count(),
                ptx_src.matches("shl.b32").count(),
                ptx_src.matches("or.b32").count(),
                ptx_src.matches("cvt.rn.bf16x2.f32").count(),
            );

            assert_eq!(msl_src.matches("fma(h2_").count(), 16, "{name} MSL fma(h2_)");
            assert_eq!(msl_src.matches("bfloat2(").count(), 16, "{name} MSL bfloat2(");
            assert!(
                !msl_src.contains("0x4B000000"),
                "{name} MSL must not emit F32 SWAR magic"
            );

            assert_eq!(ptx_src.matches("ld.global.u8").count(), 0, "{name} PTX ld.global.u8");
            assert_eq!(
                ptx_src.matches("ld.global.u16").count(),
                exp_ld_u16,
                "{name} PTX ld.global.u16"
            );
            assert_eq!(ptx_src.matches("prmt.b32").count(), exp_prmt, "{name} PTX prmt.b32");
            assert_eq!(ptx_src.matches("fma.rn.f16x2").count(), 16, "{name} PTX fma.rn.f16x2");
            assert_eq!(ptx_src.matches("mul.rn.f32").count(), 32, "{name} PTX mul.rn.f32");
            assert_eq!(ptx_src.matches("add.rn.f32").count(), 0, "{name} PTX add.rn.f32");
            assert_eq!(ptx_src.matches("lop3.b32").count(), 0, "{name} PTX lop3.b32");
            assert_eq!(
                ptx_src.matches("cvt.rn.bf16x2.f32").count(),
                16,
                "{name} PTX cvt.rn.bf16x2.f32"
            );
        }

        // 2. Tail-K masking (K=33, not divisible by 32) on PTX & MSL:
        let ptx_tail = PtxEmitter::new(
            PtxArch::Sm120,
            "q8_0_bf16_ptx_tail",
            DirectLaunchAbi::new(1, 0),
        );
        emit_bf16(&ptx_tail, b_tensor, &q8_0, 33, None);
        let ptx_tail_src = ptx_tail.finish();
        assert_eq!(ptx_tail_src.matches("add.rn.f32").count(), 0);
        assert_eq!(ptx_tail_src.matches("lop3.b32").count(), 0);
        assert!(ptx_tail_src.contains("fma.rn.f16x2"));
        assert!(ptx_tail_src.contains("cvt.rn.bf16x2.f32"));
        assert!(ptx_tail_src.contains("selp.u32"));

        let msl_tail = MslEmitter::new(
            MslVersion::Metal3_1,
            "q8_0_bf16_msl_tail",
            DirectLaunchAbi::new(1, 0),
        );
        emit_bf16(&msl_tail, b_tensor, &q8_0, 33, None);
        let msl_tail_src = msl_tail.finish();
        assert!(msl_tail_src.contains("fma(h2_"));
        assert!(msl_tail_src.contains("bfloat2("));
        assert!(msl_tail_src.contains("0x0000FFFFu") || msl_tail_src.contains("0xFFFFu") || msl_tail_src.contains("65535u"));

        // 3. Two-bank `q8g32s@rows16` batched indirect read (`[G=2, N=16, K=32]`) on PTX & MSL:
        let plan = q8_rows16.physical_address_plan().expect("plan");
        let view = BoundPhysicalView::new(plan, BoundViewOrigin::Contiguous { byte_offset: 0 })
            .expect("view");
        let s_addr_probe = view
            .resolve_tile_and_lane(
                AddrExpr64::param(AddrParam::Batch),
                AddrExpr64::param(AddrParam::Row),
                AddrExpr64::param(AddrParam::KGroup),
                0,
            )
            .expect("probe");
        let eval_bank = |batch: u64| -> usize {
            let env = seismic_operand::AddrEnv {
                k: Some(32),
                n: Some(16),
                batch: Some(batch),
                row: Some(0),
                k_group: Some(0),
                col_k: Some(0),
                lane: None,
            };
            s_addr_probe.byte_offset.eval_u64(&env).expect("eval") as usize
        };
        let bank_bytes = eval_bank(1) - eval_bank(0);

        let ptx_batched = PtxEmitter::new(
            PtxArch::Sm120,
            "rows16_batched_bf16_ptx",
            DirectLaunchAbi::new(1, 0),
        );
        emit_bf16(&ptx_batched, b_tensor, &q8_rows16, 32, Some(2));
        let ptx_batched_src = ptx_batched.finish();
        let bank_stride_hex = format!("0x{bank_bytes:08X}");
        assert!(
            ptx_batched_src.matches(&bank_stride_hex).count() >= 2,
            "expected batch stride {bank_stride_hex} ({bank_bytes}) in both scale and code address calculations:\n{ptx_batched_src}"
        );
        assert_eq!(ptx_batched_src.matches("fma.rn.f16x2").count(), 16);
        assert_eq!(ptx_batched_src.matches("prmt.b32").count(), 16);
        assert_eq!(ptx_batched_src.matches("cvt.rn.bf16x2.f32").count(), 16);

        let msl_batched = MslEmitter::new(
            MslVersion::Metal3_1,
            "rows16_batched_bf16_msl",
            DirectLaunchAbi::new(1, 0),
        );
        emit_bf16(&msl_batched, b_tensor, &q8_rows16, 32, Some(2));
        let msl_batched_src = msl_batched.finish();
        assert_eq!(msl_batched_src.matches("fma(h2_").count(), 16);
        assert_eq!(msl_batched_src.matches("bfloat2(").count(), 16);
        assert!(msl_batched_src.contains("tgid.z"), "expected tgid.z batch index in MSL");
        let bank_stride_u64_msl = format!("0x{bank_bytes:016X}ul");
        let bank_stride_u32_msl = format!("0x{bank_bytes:08X}u");
        let msl_stride_hits = msl_batched_src.matches(&bank_stride_u64_msl).count()
            + msl_batched_src.matches(&bank_stride_u32_msl).count();
        assert!(
            msl_stride_hits >= 2,
            "expected batch stride ({bank_stride_u64_msl} / {bank_stride_u32_msl}) in both scale and code MSL addresses"
        );

        // 4. SPIR-V (exact_math + FLOAT16 -> F16x2 pair SWAR; non-exact -> generic fallback):
        let spv_exact = SpirvEmitter::new(
            SpirvTarget::vulkan_1_2(),
            "rows16_batched_bf16_spv_exact",
            DirectLaunchAbi::new(1, 0),
        );
        spv_exact.set_kernel_meta(crate::KernelMeta {
            block_threads: 16,
            min_ctas_per_sm: 1,
            required_min_ctas_per_sm: 0,
            required_subgroup_size: None,
            max_smem_bytes: 0,
            pdl_policy: crate::PdlPolicy::disabled(),
        });
        spv_exact.set_exact_math(true);
        assert!(spv_exact.supports_native_f16x2());
        emit_bf16(&spv_exact, b_tensor, &q8_rows16, 32, Some(2));
        let spv_exact_mod = spv_exact.finish();
        assert!(!spv_exact_mod.words.is_empty());
        assert_eq!(spv_exact_mod.words[0], 0x0723_0203);

        let spv_fallback = SpirvEmitter::new(
            SpirvTarget::vulkan_1_2(),
            "q8_0_bf16_spv_fallback",
            DirectLaunchAbi::new(1, 0),
        );
        spv_fallback.set_kernel_meta(crate::KernelMeta {
            block_threads: 16,
            min_ctas_per_sm: 1,
            required_min_ctas_per_sm: 0,
            required_subgroup_size: None,
            max_smem_bytes: 0,
            pdl_policy: crate::PdlPolicy::disabled(),
        });
        assert!(!spv_fallback.supports_native_f16x2());
        emit_bf16(&spv_fallback, b_tensor, &q8_0, 64, None);
        let spv_fallback_mod = spv_fallback.finish();
        assert!(!spv_fallback_mod.words.is_empty());
        assert_eq!(spv_fallback_mod.words[0], 0x0723_0203);
    }
}
