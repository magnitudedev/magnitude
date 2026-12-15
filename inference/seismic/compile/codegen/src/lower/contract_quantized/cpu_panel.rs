//! Lane-per-output CPU projection. C is the compact activation window,
//! K the complete physical weight pitch. The selected map has already
//! proved the K origin is in bounds and aligned to an activation block.

use super::*;
use seismic_lang::cpu::{CPU_Q8_GROUP, CPU_Q8_VALUES};
use seismic_lang::registry::{
    MinimumSign,
    profile::{Bias, LocalScale},
};

const PACKET: u32 = CPU_Q8_GROUP as u32;
const BLOCK: u32 = CPU_Q8_VALUES as u32;

fn dot<B: SimtBuilder>(
    b: &B,
    semantics: CodeSemantics,
    codes: &[B::U32],
    words: &[B::U32],
    need_sum: bool,
) -> Result<(B::U32, B::U32), String> {
    // VNNI takes unsigned weights. Bias every signed byte by 128,
    // subtract 128 * sum(x) before any conversion to floating point.
    let biased = b.prefers_u8s8_dp4a();
    let mut dot = b.const_s32(0);
    let mut sum = b.const_s32(0);
    for (quad, &x) in codes.chunks_exact(4).zip(words) {
        let mut w = b.const_u32(0);
        for (i, &raw) in quad.iter().enumerate() {
            let q = match semantics {
                CodeSemantics::Grid { .. } => raw,
                _ => decode_code_i32(b, semantics, raw)?,
            };
            let byte = b.and_u32(q, b.const_u32(255));
            w = b.or_u32(w, b.shl_u32(byte, b.const_u32(8 * i as u32)));
        }
        if biased {
            dot = b.dp4a_u8s8_s32(b.xor_u32(w, b.const_u32(0x80808080)), x, dot)?;
            sum = b.dp4a_u8s8_s32(b.const_u32(0x01010101), x, sum)?;
        } else {
            dot = b.dp4a_s32(w, x, dot)?;
            if need_sum {
                sum = b.dp4a_s32(b.const_u32(0x01010101), x, sum)?;
            }
        }
    }
    let sum = b.bitcast_s32_to_u32(sum);
    let dot = b.bitcast_s32_to_u32(dot);
    Ok((
        if biased {
            b.sub_u32(dot, b.shl_u32(sum, b.const_u32(7)))
        } else {
            dot
        },
        sum,
    ))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit<B: SimtBuilder>(
    b: &B,
    reader: &QuantizedRowReader<'_, '_, B>,
    format: &OperandFormat,
    planes: &BlockPlaneLayout,
    rows: &[DenseRowSource<B>],
    x_dtype: DType,
    columns: &[B::U32],
    accs: &[B::F32],
    first: B::U32,
    count: u32,
    q8: bool,
) -> Result<(), String> {
    let zero = b.const_u32(0);
    let one = b.const_u32(1);
    let fp_zero = b.const_f32(0.0);
    if !q8 {
        // Preserve the original reduction order and decoding points; BF16/F16
        // activations widen in-register through `load_dense_elem_f32`.
        let pair = |b: &B, k: B::U32, both: bool| -> Result<(), String> {
            for (j, &n) in columns.iter().enumerate() {
                let (a, c) = reader.decode_pair_f32(b, n, b.add_u32(first, k))?;
                for (i, &row) in rows.iter().enumerate() {
                    let dst = accs[i * columns.len() + j];
                    let x = load_dense_elem_f32(b, row, k, x_dtype, false)?;
                    b.assign_f32(dst, b.fma_f32(x, a, dst));
                    if both {
                        let x = load_dense_elem_f32(b, row, b.add_u32(k, one), x_dtype, false)?;
                        b.assign_f32(dst, b.fma_f32(x, c, dst));
                    }
                }
            }
            Ok(())
        };
        b.for_loop_u32(
            zero,
            b.const_u32(count & !1),
            b.const_u32(2),
            None,
            |b, k| pair(b, k, true),
        )?;
        if count % 2 != 0 {
            pair(b, b.const_u32(count - 1), false)?;
        }
        return Ok(());
    }
    let profile = seismic_lang::registry::decode_axes(format.repr())
        .ok_or("CPU Q8 requires registered weight decode axes")?
        .profile();
    let group = u32::from(planes.group_elems);
    if !profile.codes.fits_i8()
        || group < 16
        || group != profile.local.group
        || profile.upper.is_some_and(|upper| upper.group != BLOCK)
        || !b.supports_cpu_q8_dot()
    {
        return Err(format!(
            "unsupported CPU Q8 packet geometry for {}",
            format.name()
        ));
    }
    if let LocalScale::Code(domain) = profile.local.scale {
        let magnitude = domain
            .least
            .unsigned_abs()
            .max(domain.greatest.unsigned_abs());
        if u64::from(magnitude) * u64::from(PACKET) * 128 * 127 > i32::MAX as u64 {
            return Err("CPU Q8 local integer packet exceeds i32".into());
        }
    }
    let unit = group.min(PACKET);
    let storage = format.elems_per_block();
    let biased = !matches!(profile.local.bias, Bias::None);
    let block = |b: &B, start: B::U32, live: u32| -> Result<(), String> {
        let values: Vec<_> = accs.iter().map(|_| b.alloc_f32(fp_zero)).collect();
        let minimums: Vec<_> = if biased && profile.upper.is_some() {
            accs.iter().map(|_| b.alloc_f32(fp_zero)).collect()
        } else {
            Vec::new()
        };
        let packet = |b: &B, k: B::U32, len: u32| -> Result<(), String> {
            // Each activation packet is formed once for all columns and
            // SIMD lanes, even when two weight groups share one scale.
            let mut xs = Vec::with_capacity(rows.len());
            for &row in rows {
                if x_dtype == DType::F32 {
                    let DenseRowSource::Global(base) = row else {
                        return Err("CPU Q8 requires global contiguous activations".into());
                    };
                    let addr = b.add_base_u64(base, b.mul_wide_u32(k, b.const_u32(4)));
                    xs.push(b.quantize_cpu_q8(addr, len)?);
                } else {
                    // Widen BF16/F16 activation elements in-register and
                    // symmetrically quantize the `len`-element packet into
                    // 8 packed signed-i8 `u32` words + F32 scale `d`, with
                    // NaN sanitization and `pre_scale = 2^64` subnormal guard
                    // matching `contract_pipeline.rs`'s `QuantizeActivationI8`.
                    let abs_mask = b.const_u32(0x7FFF_FFFF);
                    let inf_bits = b.const_u32(0x7F80_0000);
                    let tiny_thresh_bits = b.const_u32(1e-30_f32.to_bits());
                    let prescale_hi = b.const_f32(18_446_744_073_709_551_616.0);
                    let one_f = b.const_f32(1.0);
                    let rint_magic = b.const_f32(12_582_912.0);
                    let neg_rint_magic = b.const_f32(-12_582_912.0);
                    let neg_one = b.const_f32(-1.0);
                    let neg_127 = b.const_f32(-127.0);
                    let mut vals = Vec::with_capacity(len as usize);
                    let mut amax_bits = zero;
                    for idx in 0..len {
                        let v = load_dense_elem_f32(
                            b,
                            row,
                            b.add_u32(k, b.const_u32(idx)),
                            x_dtype,
                            false,
                        )?;
                        let ax_bits = b.and_u32(b.bitcast_f32_to_u32(v), abs_mask);
                        let is_nan = b.cmp_u32(SimtCmp::Gt, ax_bits, inf_bits);
                        let safe_ax_bits = b.selp_u32(zero, ax_bits, is_nan);
                        let clean_v = b.selp_f32(fp_zero, v, is_nan);
                        amax_bits = b.max_u32(amax_bits, safe_ax_bits);
                        vals.push(clean_v);
                    }
                    let amax = b.bitcast_u32_to_f32(amax_bits);
                    let has_nz = b.cmp_u32(SimtCmp::Gt, amax_bits, zero);
                    let is_tiny = b.cmp_u32(SimtCmp::Lt, amax_bits, tiny_thresh_bits);
                    let pre_scale = b.selp_f32(prescale_hi, one_f, is_tiny);
                    let eff_amax = b.mul_f32(amax, pre_scale);
                    let safe_amax = b.selp_f32(eff_amax, one_f, has_nz);
                    let inv_d = b.selp_f32(b.div_f32(b.const_f32(127.0), safe_amax), fp_zero, has_nz);
                    let d = b.mul_f32(amax, b.const_f32(1.0 / 127.0));
                    let mask_ff = b.const_u32(0xFF);
                    let mut words = [zero; 8];
                    for (quad, word_slot) in words.iter_mut().enumerate() {
                        let mut word = zero;
                        for lane_b in 0..4usize {
                            let elem_i = quad * 4 + lane_b;
                            let byte = if elem_i < vals.len() {
                                let scaled = b.mul_f32(b.mul_f32(vals[elem_i], pre_scale), inv_d);
                                // Symmetric clamp to `[-127.0, 127.0]` and round-to-nearest-even.
                                let hi_clamped =
                                    b.mul_f32(b.max_f32(b.mul_f32(scaled, neg_one), neg_127), neg_one);
                                let clamped = b.max_f32(hi_clamped, neg_127);
                                let rounded = b.add_f32(b.add_f32(clamped, rint_magic), neg_rint_magic);
                                let q_s32 = b.cvt_f32_to_s32_rz(rounded);
                                b.and_u32(b.bitcast_s32_to_u32(q_s32), mask_ff)
                            } else {
                                zero
                            };
                            if lane_b == 0 {
                                word = byte;
                            } else {
                                word =
                                    b.or_u32(word, b.shl_u32(byte, b.const_u32(8 * lane_b as u32)));
                            }
                        }
                        *word_slot = word;
                    }
                    xs.push((words, d));
                }
            }
            for (j, &n) in columns.iter().enumerate() {
                let mut scaled = vec![zero; rows.len()];
                let mut mins = vec![zero; rows.len()];
                for offset in (0..len).step_by(unit as usize) {
                    // A partial final storage group is physically padded.
                    // Its unused lanes have zero activation codes.
                    let col = b.add_u32(first, b.add_u32(k, b.const_u32(offset)));
                    let blk = b.shr_u32(col, b.const_u32(storage.trailing_zeros()));
                    let parts = reader.packed_parts(b, planes, n, col)?;
                    let raw = reader.load_chunk_raw_codes(b, planes, n, blk, col, unit, None)?;
                    if raw.len() != unit as usize {
                        return Err("CPU Q8 decoded an incomplete weight group".into());
                    }
                    for (i, (words, d)) in xs.iter().enumerate() {
                        let begin = offset as usize / 4;
                        let (v, sum) =
                            dot(b, planes.code_semantics, &raw, &words[begin..], biased)?;
                        if profile.upper.is_some() {
                            let scale = parts.scale_code.ok_or("missing local Q8 scale code")?;
                            scaled[i] = b.add_u32(scaled[i], b.mul_u32(scale, v));
                            if biased {
                                let bias = parts.bias_code.ok_or("missing local Q8 bias code")?;
                                mins[i] = b.add_u32(mins[i], b.mul_u32(bias, sum));
                            }
                        } else {
                            let scale = apply_pow2_f32(b, parts.scale, profile.code_exponent);
                            let mut term = b.mul_f32(scale, i32_bits_to_f32(b, v));
                            if let Some(bias) = parts.bias {
                                term = b.fma_f32(bias, i32_bits_to_f32(b, sum), term);
                            }
                            let dst = values[i * columns.len() + j];
                            b.assign_f32(dst, b.fma_f32(*d, term, dst));
                        }
                    }
                }
                if profile.upper.is_some() {
                    for (i, (_, d)) in xs.iter().enumerate() {
                        let slot = i * columns.len() + j;
                        let dst = values[slot];
                        b.assign_f32(dst, b.fma_f32(*d, i32_bits_to_f32(b, scaled[i]), dst));
                        if biased {
                            let dst = minimums[slot];
                            b.assign_f32(dst, b.fma_f32(*d, i32_bits_to_f32(b, mins[i]), dst));
                        }
                    }
                }
            }
            Ok(())
        };
        let full = live / PACKET * PACKET;
        if full != 0 {
            b.for_loop_u32(
                zero,
                b.const_u32(full),
                b.const_u32(PACKET),
                None,
                |b, off| packet(b, b.add_u32(start, off), PACKET),
            )?;
        }
        if full < live {
            packet(b, b.add_u32(start, b.const_u32(full)), live - full)?;
        }
        for (j, &n) in columns.iter().enumerate() {
            let factors = if let Some(upper) = profile.upper {
                let parts = reader.packed_parts(b, planes, n, b.add_u32(first, start))?;
                let d = apply_pow2_f32(
                    b,
                    parts.scale_factor,
                    upper.exponent + profile.code_exponent,
                );
                let bias = if biased {
                    let exp = match profile.local.bias {
                        Bias::Signed { exponent } => exponent,
                        _ => 0,
                    };
                    Some(apply_pow2_f32(
                        b,
                        parts.bias_factor.ok_or("missing Q8 bias factor")?,
                        upper.exponent + exp,
                    ))
                } else {
                    None
                };
                Some((d, bias))
            } else {
                None
            };
            for i in 0..rows.len() {
                let slot = i * columns.len() + j;
                let mut value = values[slot];
                if let Some((d, bias)) = factors {
                    value = b.mul_f32(d, value);
                    if let Some(factor) = bias {
                        let delta = b.mul_f32(factor, minimums[slot]);
                        value = if matches!(
                            profile.local.bias,
                            Bias::Minimum {
                                sign: MinimumSign::Subtract,
                                ..
                            }
                        ) {
                            b.add_f32(value, b.mul_f32(delta, b.const_f32(-1.0)))
                        } else {
                            b.add_f32(value, delta)
                        };
                    }
                }
                b.assign_f32(accs[slot], b.add_f32(accs[slot], value));
            }
        }
        Ok(())
    };
    let full = count / BLOCK * BLOCK;
    if full != 0 {
        b.for_loop_u32(zero, b.const_u32(full), b.const_u32(BLOCK), None, |b, k| {
            block(b, k, BLOCK)
        })?;
    }
    if full < count {
        block(b, b.const_u32(full), count - full)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};

    #[test]
    fn cpu_panel_uses_physical_pitch_and_distinct_activation_grid() {
        // One full Q8 block, a full packet and one tail value. Separate
        // packets have different scales. The half-way input distinguishes
        // Q8 from both the exact contract and ties-to-even transforms.
        const K: u32 = 768;
        const C: u32 = 289;
        for (name, isa) in [
            ("q8g32s@rows16", CpuIsa::X86Avx512Vnni),
            ("q4g32s@mma16", CpuIsa::ArmNeonSdot),
            ("q2g64@mma16", CpuIsa::X86Avx512Vnni),
            ("q2k@mma16", CpuIsa::X86Avx512Vnni),
            ("q4k@mma16", CpuIsa::ArmNeonSdot),
            ("q5k@mma16", CpuIsa::X86Avx512Vnni),
            ("iq2xxs@mma16", CpuIsa::ArmNeonSdot),
            ("iq1m@mma16", CpuIsa::X86Avx512Vnni),
        ] {
            let format = OperandFormat::from_registry_name(name).unwrap();
            let RepresentationKind::PackedRows(layout) = format.kind() else {
                unreachable!()
            };
            let n = isa.native_simd_lanes();
            let shape = [u64::from(n), u64::from(K)];
            let mut weights = vec![0u8; layout.bytes(&shape).unwrap() as usize];
            // Exact power-of-two factors and nonconstant code bytes.
            for (i, pair) in weights.chunks_exact_mut(2).enumerate() {
                // Negative bytes on signed VNNI force the unsigned-dot
                // correction. In the factor plane these still represent
                // exact powers of two.
                let sign = if name == "q8g32s@rows16" && i % 2 == 0 {
                    0x80
                } else {
                    0
                };
                pair.copy_from_slice(&[0, sign | [0x38, 0x3c, 0x40][i % 3]]);
            }
            let mut reference = vec![0.0; (n * K) as usize];
            format
                .decode_stored_from_planes(&shape, &weights, &mut reference)
                .unwrap();
            let tensor = TensorId(1);
            let mut ctx = LoweringContext::default();
            ctx.abi.tensor_ordinals.insert(tensor, 1);
            ctx.abi.tensor_extents.insert(
                tensor,
                vec![SymExpr::Const(n.into()), SymExpr::Const(K.into())],
            );
            let env = LowerEnv::<CpuSimdEmitter>::new(&ctx);
            let b = CpuSimdEmitter::new(isa, "cpu_panel_window");
            let reader = QuantizedRowReader::new(
                &b,
                tensor,
                &format,
                n.into_resolved(&b),
                K.into_resolved(&b),
                None,
                &env,
            )
            .unwrap();
            let row = DenseRowSource::Global(b.load_buf_base(0));
            let lane = b.tid_x();
            let origin = b.mul_u32(b.load_param_u32(0), b.const_u32(BLOCK));
            for q8 in [false, true] {
                let acc = b.alloc_f32(b.const_f32(0.0));
                emit(
                    &b,
                    &reader,
                    &format,
                    format.planes().unwrap(),
                    &[row],
                    DType::F32,
                    &[lane],
                    &[acc],
                    origin,
                    C,
                    q8,
                )
                .unwrap_or_else(|e| panic!("{name}: {e}"));
                b.st_global_f32(
                    b.load_buf_base(if q8 { 3 } else { 2 }),
                    b.mul_u32(lane, b.const_u32(4)),
                    acc,
                );
            }
            for first in [0, BLOCK] {
                let mut memory = CpuExecMemory::new();
                let mut x = vec![0.0_f32; C as usize];
                x[1] = 127.0;
                x[3] = 0.5;
                x[17] = -2.5;
                x[35] = -254.0;
                x[257] = 127.0;
                x[288] = 254.0;
                memory.set_f32s(0, &x);
                memory.set_bytes(1, weights.clone());
                for out in [2, 3] {
                    memory.set_bytes(out, vec![0; n as usize * 4]);
                }
                let mut args = CpuExecParams::default();
                args.u32_params.insert(0, first / BLOCK);
                b.execute(&mut memory, &args)
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
                for out in [2, 3] {
                    if out == 3 {
                        x[3] = 1.0;
                        x[17] = -3.0;
                    }
                    for j in 0..n as usize {
                        let offset = j * K as usize + first as usize;
                        let expected = x
                            .iter()
                            .enumerate()
                            .fold(0.0_f32, |a, (i, v)| v.mul_add(reference[offset + i], a));
                        assert_eq!(
                            memory.read_f32(out, j).unwrap(),
                            expected,
                            "{name} output {out} first {first} lane {j}"
                        );
                    }
                }
            }
        }
    }
}
