//! Astra #3 `K`-split row-parallel numerical contract for `O_proj` and
//! `down_proj`.
//!
//! When `P > 1` and a linear projection `Y = X @ W^T + bias + residual` is
//! split along the reduction axis `K` across `P` ranks:
//! 1. **Whole-row activation scales (dynamic int8 activations):** If dynamic
//!    per-row int8 activation quantization is used, the whole-row maximum
//!    `max_abs[m] = max_{p=0..P-1} max_{k in K_p} |X[m, k]|` is reduced
//!    globally across all ranks **before** slicing/quantizing, so every rank
//!    quantizes its shard with the identical whole-row scale `s[m] = max_abs[m] / 127.0`.
//!    Computing independent per-shard scales is forbidden because unequal shard
//!    maxima introduce systematic quantization bias.
//! 2. **Partial matmul without residual/bias/post-norm:** Each rank `p`
//!    computes strictly its local partial `Y_p = X_p @ W_p^T` (`[M, D]`) in
//!    FP32 accumulation, adding **neither** `residual`, **nor** `bias`, **nor**
//!    any post-norm / nonlinearity.
//! 3. **Deterministic FP32 rank-order `AllReduce(SUM)`:** Partials `Y_0..Y_{P-1}`
//!    are summed in deterministic rank order `0..P-1` in FP32 via
//!    `CollectiveGroup` (or host FP32 reference for CPU/unit verification).
//! 4. **Strictly-once post-summation epilogue:** Residual add, bias add, and
//!    optional post-norm / nonlinearity execute **strictly once** on the
//!    globally summed `[M, D]` tensor.
//!
//! When `P == 1`: zero extra buffers, zero AllReduce nodes, zero scale
//! reductions — the existing fused single-device residual-add path runs
//! untouched.

use seismic_collectives::{reference_allreduce_sum, CollectiveDType};

/// Post-summation epilogue applied strictly once after `AllReduce(SUM)`.
#[derive(Clone, Debug, Default)]
pub struct PostAllReduceEpilogue<'a> {
    /// Optional residual tensor `[M * D]` added once after summation.
    pub residual: Option<&'a [f32]>,
    /// Optional bias vector `[D]` broadcast across `M` rows, added once after
    /// summation.
    pub bias: Option<&'a [f32]>,
    /// Optional RMSNorm weight `[D]` and epsilon `(weight, eps)` applied once
    /// after summation (and before adding `residual` if post-norm).
    pub post_rms_norm: Option<(&'a [f32], f32)>,
}

/// Dynamic per-row int8 activation quantization mode for K-split inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActivationQuantMode {
    /// Full-precision / BF16 / F16 activations (no per-row int8 scale).
    Dense,
    /// Dynamic symmetric per-row int8 quantization: requires global whole-row
    /// `max_abs` reduction across all `P` ranks before quantizing each shard.
    DynamicInt8WholeRow,
}

/// Compute global whole-row activation scales `s[m] = max_p(local_max_abs[p][m]) / 127.0`
/// across all `P` ranks before K-slicing/quantizing.
///
/// For `P == 1`, returns the single rank's scale directly with zero cross-rank
/// reduction.
pub fn global_row_int8_scales(local_max_abs: &[Vec<f32>], rows: usize) -> Result<Vec<f32>, String> {
    if local_max_abs.is_empty() {
        return Err("global_row_int8_scales requires at least one rank".into());
    }
    let mut global_max = vec![0.0f32; rows];
    for (rank, per_rank) in local_max_abs.iter().enumerate() {
        if per_rank.len() != rows {
            return Err(format!(
                "rank {rank} local_max_abs len {} != rows {rows}",
                per_rank.len()
            ));
        }
        for (dst, &val) in global_max.iter_mut().zip(per_rank) {
            *dst = dst.max(val.abs());
        }
    }
    Ok(global_max
        .into_iter()
        .map(|m| if m == 0.0 { 1.0 } else { m / 127.0 })
        .collect())
}

/// Quantize-dequantize one rank's activation shard `[M, K_p]` using the
/// globally reduced whole-row `scales[0..M]`.
pub fn quantize_shard_with_global_scales(
    x_shard: &[f32],
    rows: usize,
    k_shard: usize,
    global_scales: &[f32],
) -> Result<Vec<f32>, String> {
    if x_shard.len() != rows * k_shard {
        return Err(format!(
            "x_shard len {} != rows({rows}) * k_shard({k_shard})",
            x_shard.len()
        ));
    }
    if global_scales.len() != rows {
        return Err(format!(
            "global_scales len {} != rows({rows})",
            global_scales.len()
        ));
    }
    let mut out = Vec::with_capacity(x_shard.len());
    for m in 0..rows {
        let s = global_scales[m];
        let inv_s = 1.0 / s;
        for k in 0..k_shard {
            let q = (x_shard[m * k_shard + k] * inv_s)
                .round()
                .clamp(-127.0, 127.0);
            out.push(q * s);
        }
    }
    Ok(out)
}

/// Execute one rank's K-split local partial matmul `Y_p = X_p @ W_p^T`
/// (`[M, D]`) in FP32, strictly WITHOUT adding residual, bias, or post-norm.
///
/// - `x_shard`: `[M, K_p]` row-major
/// - `w_shard`: `[D, K_p]` row-major
pub fn local_partial_matmul_f32(
    x_shard: &[f32],
    w_shard: &[f32],
    rows: usize,
    d: usize,
    k_shard: usize,
) -> Result<Vec<f32>, String> {
    if x_shard.len() != rows * k_shard {
        return Err(format!(
            "x_shard len {} != rows({rows}) * k_shard({k_shard})",
            x_shard.len()
        ));
    }
    if w_shard.len() != d * k_shard {
        return Err(format!(
            "w_shard len {} != d({d}) * k_shard({k_shard})",
            w_shard.len()
        ));
    }
    let mut y = vec![0.0f32; rows * d];
    for m in 0..rows {
        let x_row = &x_shard[m * k_shard..(m + 1) * k_shard];
        for o in 0..d {
            let w_row = &w_shard[o * k_shard..(o + 1) * k_shard];
            let mut acc = 0.0f32;
            for k in 0..k_shard {
                acc += x_row[k] * w_row[k];
            }
            y[m * d + o] = acc;
        }
    }
    Ok(y)
}

/// Apply the post-AllReduce epilogue (optional bias, optional post-RMSNorm,
/// optional residual add) **strictly once** to the globally reduced `[M, D]`
/// tensor in place.
pub fn apply_epilogue_once(
    summed: &mut [f32],
    rows: usize,
    d: usize,
    epilogue: &PostAllReduceEpilogue<'_>,
) -> Result<(), String> {
    if summed.len() != rows * d {
        return Err(format!(
            "summed len {} != rows({rows}) * d({d})",
            summed.len()
        ));
    }
    if let Some(bias) = epilogue.bias {
        if bias.len() != d {
            return Err(format!("bias len {} != d({d})", bias.len()));
        }
        for m in 0..rows {
            let row = &mut summed[m * d..(m + 1) * d];
            for (y, &b) in row.iter_mut().zip(bias) {
                *y += b;
            }
        }
    }
    if let Some((norm_weight, eps)) = epilogue.post_rms_norm {
        if norm_weight.len() != d {
            return Err(format!("post_rms_norm len {} != d({d})", norm_weight.len()));
        }
        for m in 0..rows {
            let row = &mut summed[m * d..(m + 1) * d];
            let mean_sq: f32 = row.iter().map(|&v| v * v).sum::<f32>() / (d as f32);
            let inv_rms = 1.0 / (mean_sq + eps).sqrt();
            for (y, &w) in row.iter_mut().zip(norm_weight) {
                *y = *y * inv_rms * w;
            }
        }
    }
    if let Some(residual) = epilogue.residual {
        if residual.len() != rows * d {
            return Err(format!(
                "residual len {} != rows({rows}) * d({d})",
                residual.len()
            ));
        }
        for (y, &r) in summed.iter_mut().zip(residual) {
            *y += r;
        }
    }
    Ok(())
}

/// Execute the complete Astra #3 K-split row-parallel projection across `P >= 1`
/// ranks using deterministic FP32 rank-order `0..P-1` `AllReduce(SUM)`.
///
/// - When `P == 1`: skips cross-rank scale reduction and skips `AllReduce(SUM)`
///   completely (zero extra buffers/collectives).
/// - When `P > 1`:
///   1. If `quant == DynamicInt8WholeRow`, reduces whole-row `max_abs` globally
///      before quantizing each rank's shard.
///   2. Each rank computes its local partial `Y_p = X_p @ W_p^T` without
///      residual/bias/post-norm.
///   3. Sums `Y_0..Y_{P-1}` in deterministic FP32 rank order `0..P-1`.
///   4. Applies `epilogue` (bias, post-norm, residual) strictly once.
#[allow(clippy::too_many_arguments)]
pub fn execute_ksplit_row_parallel(
    x_shards: &[&[f32]],
    w_shards: &[&[f32]],
    k_shards: &[usize],
    rows: usize,
    d: usize,
    quant: ActivationQuantMode,
    dtype: CollectiveDType,
    epilogue: &PostAllReduceEpilogue<'_>,
) -> Result<Vec<f32>, String> {
    let p = x_shards.len();
    if p == 0 || w_shards.len() != p || k_shards.len() != p {
        return Err("mismatched rank shard slices".into());
    }

    // Step 1: Optional whole-row dynamic int8 activation quantization using
    // globally reduced max_abs across all ranks.
    let quantized_shards: Option<Vec<Vec<f32>>> = match quant {
        ActivationQuantMode::Dense => None,
        ActivationQuantMode::DynamicInt8WholeRow => {
            let local_max: Vec<Vec<f32>> = (0..p)
                .map(|r| {
                    let ks = k_shards[r];
                    (0..rows)
                        .map(|m| {
                            x_shards[r][m * ks..(m + 1) * ks]
                                .iter()
                                .fold(0.0f32, |acc, &v| acc.max(v.abs()))
                        })
                        .collect()
                })
                .collect();
            let global_scales = global_row_int8_scales(&local_max, rows)?;
            let mut out = Vec::with_capacity(p);
            for r in 0..p {
                out.push(quantize_shard_with_global_scales(
                    x_shards[r],
                    rows,
                    k_shards[r],
                    &global_scales,
                )?);
            }
            Some(out)
        }
    };

    // P == 1 fast path: zero AllReduce, zero extra staging buffers.
    if p == 1 {
        let x0 = quantized_shards
            .as_ref()
            .map_or(x_shards[0], |q| q[0].as_slice());
        let mut y = local_partial_matmul_f32(x0, w_shards[0], rows, d, k_shards[0])?;
        apply_epilogue_once(&mut y, rows, d, epilogue)?;
        return Ok(y);
    }

    // Step 2: Each rank computes its local partial Y_p without residual/bias/norm.
    let mut partials = Vec::with_capacity(p);
    for r in 0..p {
        let xr = quantized_shards
            .as_ref()
            .map_or(x_shards[r], |q| q[r].as_slice());
        partials.push(local_partial_matmul_f32(
            xr,
            w_shards[r],
            rows,
            d,
            k_shards[r],
        )?);
    }

    // Step 3: Deterministic FP32 rank-order 0..P-1 AllReduce(SUM).
    let encoded_partials: Vec<Vec<u8>> = partials
        .iter()
        .map(|buf| encode_f32_to_collective_bytes(buf, dtype))
        .collect();
    let byte_refs: Vec<&[u8]> = encoded_partials.iter().map(Vec::as_slice).collect();
    let reduced_bytes = reference_allreduce_sum(dtype, &byte_refs);
    let mut summed = decode_collective_bytes_to_f32(&reduced_bytes, dtype);

    // Step 4: Apply residual, bias, and post-norm strictly once.
    apply_epilogue_once(&mut summed, rows, d, epilogue)?;
    Ok(summed)
}

fn encode_f32_to_collective_bytes(values: &[f32], dtype: CollectiveDType) -> Vec<u8> {
    match dtype {
        CollectiveDType::F32 => {
            let mut out = Vec::with_capacity(values.len() * 4);
            for &v in values {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }
        CollectiveDType::Bf16 => {
            let mut out = Vec::with_capacity(values.len() * 2);
            for &v in values {
                out.extend_from_slice(&seismic_collectives::f32_to_bf16_bits_rn(v).to_le_bytes());
            }
            out
        }
        CollectiveDType::F16 => {
            let mut out = Vec::with_capacity(values.len() * 2);
            for &v in values {
                out.extend_from_slice(&seismic_collectives::f32_to_f16_bits_rn(v).to_le_bytes());
            }
            out
        }
    }
}

fn decode_collective_bytes_to_f32(bytes: &[u8], dtype: CollectiveDType) -> Vec<f32> {
    match dtype {
        CollectiveDType::F32 => bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        CollectiveDType::Bf16 => bytes
            .chunks_exact(2)
            .map(|c| seismic_collectives::bf16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        CollectiveDType::F16 => bytes
            .chunks_exact(2)
            .map(|c| seismic_collectives::f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
    }
}
