//! Narrow coarse vocabulary projection (`ImportTransform::Shortlist`) for
//! draft-head shortlist readout.
//!
//! A draft head that projects through the target's full-precision vocabulary
//! table (`q5k`, `q6k`, `q8_0`, `bf16`, etc.) runs sequential `M = 1` draft
//! passes whose DRAM cost is dominated by reading the entire vocabulary table
//! per pass. A `Shortlist` weight stores a narrow 2-bit (`gguf_q2_0` /
//! `q2g64`, 2.25 bits/value) coarse copy of the target's vocabulary table:
//! each draft pass scans the coarse copy to select the top [`SHORTLIST_K`]
//! candidate tokens (`draft_top_k` -> `shortlist_token_rows`), then evaluates
//! the **exact** target vocabulary rows for those candidates via gathered
//! `readout_project_rows` (`I = 1`) and `place_logits_rows`.
//!
//! Because draft tokens are strictly proposals verified by the exact target
//! model (`readout_head_rows`), shortlist drafting has zero effect on the
//! target output distribution while preserving near-exact draft proposals and
//! exact proposal confidence on the shortlist.

use magnitude_ggml::tables::{
    IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KVALUES_IQ4NL, KVALUES_MXFP4,
};
use seismic::{DType, Element, memory::TransientBuffer};

/// Number of top coarse candidates refined against the exact target LM head.
pub(crate) const SHORTLIST_K: u64 = 64;

/// Minimum vocabulary size for which a shortlist projection is offered.
/// Small synthetic test vocabularies keep direct full projection.
pub(crate) const MIN_VOCABULARY: u64 = 4096;

/// Values per `gguf_q2_0` (`q2g64`) block.
pub(crate) const GROUP: u64 = 64;

/// Bytes per `gguf_q2_0` (`q2g64`) block: 2-byte f16 scale + 16 bytes of 2-bit codes.
const Q2_0_BLOCK_BYTES: usize = 18;

/// Values per `gguf_q4_0` (`q4g32s`) block.
pub(crate) const Q4_0_GROUP: u64 = 32;

/// Bytes per `gguf_q4_0` (`q4g32s`) block: 2-byte f16 scale + 16 bytes of 4-bit codes.
const Q4_0_BLOCK_BYTES: usize = 18;

/// Values per `gguf_q8_0` (`q8g32s`) block.
pub(crate) const Q8_0_GROUP: u64 = 32;

/// Bytes per `gguf_q8_0` (`q8g32s`) block: 2-byte f16 scale + 32 bytes of 8-bit signed codes.
const Q8_0_BLOCK_BYTES: usize = 34;

/// The GGUF upload element of a shortlist projection (`gguf_q2_0`, repacked
/// into `q2g64@rows16` / `q2g64@mma16` / `q2g64` by the standard importer).
pub(crate) fn upload_element() -> Element {
    Element::named("gguf_q2_0").expect("gguf_q2_0 is registered")
}

/// The GGUF upload element of a narrowed draft-head weight (`gguf_q4_0`,
/// repacked into `q4g32s@rows32` / `q4g32s@mma16` / `q4g32s@rows16` by the
/// standard importer).
pub(crate) fn q4_0_upload_element() -> Element {
    Element::named("gguf_q4_0").expect("gguf_q4_0 is registered")
}

/// The GGUF upload element of a narrowed dense draft weight (`gguf_q8_0`,
/// repacked into `q8g32s@rows32` / `q8g32s@mma16` / `q8g32s@rows16` by the
/// standard importer).
pub(crate) fn q8_0_upload_element() -> Element {
    Element::named("gguf_q8_0").expect("gguf_q8_0 is registered")
}

/// Whether a 2D `[rows, columns]` or 3D `[experts, rows, columns]` dense
/// floating-point tensor stored as `source` admits `gguf_q8_0` draft
/// requantization.
pub(crate) fn admits_draft_q8_0(source: Element, shape: &[u64]) -> bool {
    if !(shape.len() == 2 || shape.len() == 3) || shape.contains(&0) {
        return false;
    }
    let columns = *shape.last().expect("2D/3D shape");
    if !columns.is_multiple_of(Q8_0_GROUP) {
        return false;
    }
    source.dtype().is_some()
}

/// Whether a dense draft projection stored as `source` with `shape` benefits
/// from `gguf_q8_0` import requantization (dense floating-point source,
/// 32-aligned columns, and strictly larger than `gguf_q8_0` storage).
pub(crate) fn benefits_from_draft_q8_0(source: Element, shape: &[u64]) -> bool {
    if !admits_draft_q8_0(source, shape) {
        return false;
    }
    let Ok(source_bytes) = source.canonical_byte_len(shape) else {
        return false;
    };
    let Ok(q8_bytes) = q8_0_upload_element().canonical_byte_len(shape) else {
        return false;
    };
    source_bytes > q8_bytes
}

/// Whether a 2D `[rows, columns]` or 3D `[experts, rows, columns]` tensor
/// stored as `source` admits `gguf_q4_0` draft requantization.
pub(crate) fn admits_draft_q4_0(source: Element, shape: &[u64]) -> bool {
    if !(shape.len() == 2 || shape.len() == 3) || shape.contains(&0) || source.is_planar() {
        return false;
    }
    let columns = *shape.last().expect("2D/3D shape");
    if !columns.is_multiple_of(Q4_0_GROUP) {
        return false;
    }
    source.dtype().is_some() || crate::planning::value_packets(source).is_some()
}

/// Whether a draft-head weight stored as `source` with `shape` benefits from
/// `gguf_q4_0` import requantization (strictly wider than `gguf_q4_0` by at
/// least 1.5x, e.g. `q8_0`, `f16`, `bf16`, `f32`).
pub(crate) fn benefits_from_draft_q4_0(source: Element, shape: &[u64]) -> bool {
    if !admits_draft_q4_0(source, shape) {
        return false;
    }
    let Ok(source_bytes) = source.canonical_byte_len(shape) else {
        return false;
    };
    let Ok(q4_bytes) = q4_0_upload_element().canonical_byte_len(shape) else {
        return false;
    };
    source_bytes.saturating_mul(2) >= q4_bytes.saturating_mul(3)
}

/// Whether a `[rows, columns]` matrix stored as `source` admits shortlist
/// quantization (independent of vocabulary-size / bandwidth-gain thresholds).
pub(crate) fn admits_matrix(source: Element, shape: &[u64]) -> bool {
    let [rows, columns] = shape else {
        return false;
    };
    if *rows == 0 || *columns == 0 || !columns.is_multiple_of(GROUP) || source.is_planar() {
        return false;
    }
    source.dtype().is_some() || crate::planning::value_packets(source).is_some()
}

/// Whether a target output projection stored as `source` with `shape` should
/// be accompanied by a narrow shortlist projection for a draft head:
/// - vocabulary is large enough (`V >= MIN_VOCABULARY`, `D % 64 == 0`),
/// - `source` is decodable on the host,
/// - `source` is strictly wider than `gguf_q2_0` by at least 1.5x (e.g.,
///   `q4k`, `q5k`, `q6k`, `q8_0`, `f16`, `bf16`, `f32`).
pub(crate) fn benefits_from_shortlist(source: Element, shape: &[u64]) -> bool {
    if !admits_matrix(source, shape) {
        return false;
    }
    let [vocabulary, _] = shape else {
        return false;
    };
    if *vocabulary < MIN_VOCABULARY {
        return false;
    }
    let Ok(source_bytes) = source.canonical_byte_len(shape) else {
        return false;
    };
    let Ok(coarse_bytes) = upload_element().canonical_byte_len(shape) else {
        return false;
    };
    source_bytes.saturating_mul(2) >= coarse_bytes.saturating_mul(3)
}

/// Quantize a `[rows, columns]` matrix stored as `source` into `gguf_q2_0`
/// bytes, parallelized across rows with bounded per-thread scratch.
pub(crate) fn quantize(
    source: Element,
    shape: &[u64],
    bytes: &[u8],
) -> Result<TransientBuffer, String> {
    if !admits_matrix(source, shape) {
        return Err(format!(
            "shortlist quantization does not admit {} of shape {shape:?}",
            source.name()
        ));
    }
    quantize_rows(source, shape, bytes, GROUP as usize, Q2_0_BLOCK_BYTES, quantize_row_q2_0)
}

/// As [`quantize`], writing directly into caller-owned `out`.
pub(crate) fn quantize_into(
    source: Element,
    shape: &[u64],
    bytes: &[u8],
    out: &mut [u8],
) -> Result<(), String> {
    if !admits_matrix(source, shape) {
        return Err(format!(
            "shortlist quantization does not admit {} of shape {shape:?}",
            source.name()
        ));
    }
    quantize_rows_into(source, shape, bytes, GROUP as usize, Q2_0_BLOCK_BYTES, quantize_row_q2_0, out)
}

/// Quantize a 2D `[rows, columns]` or 3D `[experts, rows, columns]` tensor
/// stored as `source` into `gguf_q4_0` bytes, parallelized across rows.
pub(crate) fn quantize_q4_0(
    source: Element,
    shape: &[u64],
    bytes: &[u8],
) -> Result<TransientBuffer, String> {
    if !admits_draft_q4_0(source, shape) {
        return Err(format!(
            "draft q4_0 quantization does not admit {} of shape {shape:?}",
            source.name()
        ));
    }
    quantize_rows(source, shape, bytes, Q4_0_GROUP as usize, Q4_0_BLOCK_BYTES, quantize_row_q4_0)
}

/// As [`quantize_q4_0`], writing directly into caller-owned `out`.
pub(crate) fn quantize_q4_0_into(
    source: Element,
    shape: &[u64],
    bytes: &[u8],
    out: &mut [u8],
) -> Result<(), String> {
    if !admits_draft_q4_0(source, shape) {
        return Err(format!(
            "draft q4_0 quantization does not admit {} of shape {shape:?}",
            source.name()
        ));
    }
    quantize_rows_into(source, shape, bytes, Q4_0_GROUP as usize, Q4_0_BLOCK_BYTES, quantize_row_q4_0, out)
}

/// Quantize a 2D `[rows, columns]` or 3D `[experts, rows, columns]` dense
/// floating-point tensor stored as `source` into `gguf_q8_0` bytes,
/// parallelized across rows.
pub(crate) fn quantize_q8_0(
    source: Element,
    shape: &[u64],
    bytes: &[u8],
) -> Result<TransientBuffer, String> {
    if !admits_draft_q8_0(source, shape) {
        return Err(format!(
            "draft q8_0 quantization does not admit {} of shape {shape:?}",
            source.name()
        ));
    }
    quantize_rows(source, shape, bytes, Q8_0_GROUP as usize, Q8_0_BLOCK_BYTES, quantize_row_q8_0)
}

/// As [`quantize_q8_0`], writing directly into caller-owned `out`.
pub(crate) fn quantize_q8_0_into(
    source: Element,
    shape: &[u64],
    bytes: &[u8],
    out: &mut [u8],
) -> Result<(), String> {
    if !admits_draft_q8_0(source, shape) {
        return Err(format!(
            "draft q8_0 quantization does not admit {} of shape {shape:?}",
            source.name()
        ));
    }
    quantize_rows_into(source, shape, bytes, Q8_0_GROUP as usize, Q8_0_BLOCK_BYTES, quantize_row_q8_0, out)
}

fn quantize_rows(
    source: Element,
    shape: &[u64],
    bytes: &[u8],
    group: usize,
    block_bytes: usize,
    encode_row: fn(&[f32], &mut [u8]),
) -> Result<TransientBuffer, String> {
    let columns = usize::try_from(*shape.last().expect("2D/3D shape"))
        .map_err(|_| "quantize columns exceed usize")?;
    let fast = FastDecoder::of(source, columns);
    quantize_rows_with(source, shape, bytes, group, block_bytes, encode_row, fast)
}

fn quantize_rows_into(
    source: Element,
    shape: &[u64],
    bytes: &[u8],
    group: usize,
    block_bytes: usize,
    encode_row: fn(&[f32], &mut [u8]),
    out: &mut [u8],
) -> Result<(), String> {
    let columns = usize::try_from(*shape.last().expect("2D/3D shape"))
        .map_err(|_| "quantize columns exceed usize")?;
    let fast = FastDecoder::of(source, columns);
    quantize_rows_with_into(source, shape, bytes, group, block_bytes, encode_row, fast, out)
}

fn quantize_rows_with(
    source: Element,
    shape: &[u64],
    bytes: &[u8],
    group: usize,
    block_bytes: usize,
    encode_row: fn(&[f32], &mut [u8]),
    fast: Option<FastDecoder>,
) -> Result<TransientBuffer, String> {
    let columns = usize::try_from(*shape.last().expect("2D/3D shape"))
        .map_err(|_| "quantize columns exceed usize")?;
    let rows_u64 = shape[..shape.len() - 1]
        .iter()
        .try_fold(1u64, |acc, &dim| acc.checked_mul(dim))
        .ok_or("quantize rows overflow u64")?;
    let rows = usize::try_from(rows_u64).map_err(|_| "quantize rows exceed usize")?;
    let dst_row_bytes = (columns / group) * block_bytes;
    let out_bytes = rows
        .checked_mul(dst_row_bytes)
        .ok_or("quantize output byte length overflows usize")?;
    let mut out = TransientBuffer::zeroed(out_bytes)
        .map_err(|error| format!("quantize output buffer of {out_bytes} bytes: {error}"))?;
    quantize_rows_with_into(source, shape, bytes, group, block_bytes, encode_row, fast, &mut out)?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn quantize_rows_with_into(
    source: Element,
    shape: &[u64],
    bytes: &[u8],
    group: usize,
    block_bytes: usize,
    encode_row: fn(&[f32], &mut [u8]),
    fast: Option<FastDecoder>,
    out: &mut [u8],
) -> Result<(), String> {
    let columns = usize::try_from(*shape.last().expect("2D/3D shape"))
        .map_err(|_| "quantize columns exceed usize")?;
    let rows_u64 = shape[..shape.len() - 1]
        .iter()
        .try_fold(1u64, |acc, &dim| acc.checked_mul(dim))
        .ok_or("quantize rows overflow u64")?;
    let rows = usize::try_from(rows_u64).map_err(|_| "quantize rows exceed usize")?;
    let expected_src = usize::try_from(
        source
            .canonical_byte_len(shape)
            .map_err(|error| error.to_string())?,
    )
    .map_err(|_| "quantize source byte length exceeds usize")?;
    if bytes.len() != expected_src {
        return Err(format!(
            "quantize source byte length {} differs from expected {expected_src}",
            bytes.len()
        ));
    }
    if expected_src % rows != 0 {
        return Err(format!(
            "quantize source {} does not have uniform row byte length ({expected_src} / {rows})",
            source.name()
        ));
    }
    let src_row_bytes = expected_src / rows;
    let dst_row_bytes = (columns / group) * block_bytes;
    let expected_dst = rows
        .checked_mul(dst_row_bytes)
        .ok_or("quantize output byte length overflows usize")?;
    if out.len() != expected_dst {
        return Err(format!(
            "quantize output byte length {} differs from expected {expected_dst}",
            out.len()
        ));
    }

    let threads = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .min(rows.max(1));
    let rows_per_thread = rows.div_ceil(threads);
    // Keep each fallback decode batch under 512 KiB of source bytes (below
    // `repack`'s 1 MiB multi-thread threshold so worker threads never nest
    // thread pools) and under 2 MiB of decoded F32 scratch per worker.
    const FALLBACK_SRC_BYTES: usize = 512 * 1024;
    const FALLBACK_SCRATCH_BYTES: usize = 2 * 1024 * 1024;
    const FALLBACK_MAX_BATCH_ROWS: usize = 256;
    let fallback_batch_rows = (FALLBACK_SRC_BYTES / src_row_bytes.max(1))
        .min(FALLBACK_SCRATCH_BYTES / (columns * std::mem::size_of::<f32>()).max(1))
        .clamp(1, FALLBACK_MAX_BATCH_ROWS);

    std::thread::scope(|scope| -> Result<(), String> {
        let mut handles = Vec::with_capacity(threads);
        for (chunk_idx, dst_chunk) in out
            .chunks_mut(rows_per_thread * dst_row_bytes)
            .enumerate()
        {
            let start_row = chunk_idx * rows_per_thread;
            let chunk_rows = dst_chunk.len() / dst_row_bytes;
            let src_chunk = &bytes[start_row * src_row_bytes..(start_row + chunk_rows) * src_row_bytes];
            handles.push(
                seismic::threads::spawn_scoped(scope, "draft-quantize", move || -> Result<(), String> {
                    if let Some(decoder) = fast {
                        let mut row_f32 = vec![0.0f32; columns];
                        for r in 0..chunk_rows {
                            let src_row = &src_chunk[r * src_row_bytes..(r + 1) * src_row_bytes];
                            let dst_row = &mut dst_chunk[r * dst_row_bytes..(r + 1) * dst_row_bytes];
                            decoder.decode_row(src_row, &mut row_f32);
                            encode_row(&row_f32, dst_row);
                        }
                    } else {
                        let mut r = 0;
                        while r < chunk_rows {
                            let batch = (chunk_rows - r).min(fallback_batch_rows);
                            let batch_shape = [batch as u64, columns as u64];
                            let src_batch =
                                &src_chunk[r * src_row_bytes..(r + batch) * src_row_bytes];
                            let values = source
                                .decode_f32_host(&batch_shape, src_batch)
                                .ok_or_else(|| {
                                    format!("{} does not decode on the host", source.name())
                                })?;
                            for (i, row_vals) in values.chunks_exact(columns).enumerate() {
                                let dst_row = &mut dst_chunk
                                    [(r + i) * dst_row_bytes..(r + i + 1) * dst_row_bytes];
                                encode_row(row_vals, dst_row);
                            }
                            r += batch;
                        }
                    }
                    Ok(())
                })
                .map_err(|error| format!("draft quantization worker spawn failed: {error}"))?,
            );
        }
        for handle in handles {
            handle
                .join()
                .map_err(|_| "draft quantization worker panicked".to_string())??;
        }
        Ok(())
    })?;

    Ok(())
}

/// Quantize one row of F32 values (multiple of 32) into `gguf_q8_0` blocks.
fn quantize_row_q8_0(row: &[f32], out: &mut [u8]) {
    for (block_vals, block_out) in row
        .chunks_exact(Q8_0_GROUP as usize)
        .zip(out.chunks_exact_mut(Q8_0_BLOCK_BYTES))
    {
        let vals: &[f32; 32] = block_vals.try_into().expect("32 values");
        let dst: &mut [u8; 34] = block_out.try_into().expect("34 bytes");
        quantize_block_q8_0(vals, dst);
    }
}

/// Quantize 32 F32 values into one `gguf_q8_0` block (`d (f16) | qs[32]`,
/// value `p` = `q * d` with signed 8-bit `q in [-127, 127]`).
fn quantize_block_q8_0(values: &[f32; 32], out: &mut [u8; 34]) {
    let mut amax = 0.0f32;
    for &v in values {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    if amax == 0.0 || !amax.is_finite() {
        *out = [0u8; 34];
        return;
    }
    let d = amax / 127.0;
    let d_bits = seismic::f16_bits(d);
    let d_f16 = seismic::exact_f64(DType::F16, u32::from(d_bits)) as f32;
    let inv = if d_f16 != 0.0 { 1.0 / d_f16 } else { 0.0 };
    out[0..2].copy_from_slice(&d_bits.to_le_bytes());
    for (dst, &v) in out[2..34].iter_mut().zip(values.iter()) {
        *dst = (v * inv).round().clamp(-127.0, 127.0) as i8 as u8;
    }
}

/// Quantize one row of F32 values (multiple of 32) into `gguf_q4_0` blocks.
fn quantize_row_q4_0(row: &[f32], out: &mut [u8]) {
    for (block_vals, block_out) in row
        .chunks_exact(Q4_0_GROUP as usize)
        .zip(out.chunks_exact_mut(Q4_0_BLOCK_BYTES))
    {
        let vals: &[f32; 32] = block_vals.try_into().expect("32 values");
        let dst: &mut [u8; 18] = block_out.try_into().expect("18 bytes");
        quantize_block_q4_0(vals, dst);
    }
}

/// Quantize 32 F32 values into one `gguf_q4_0` block (`d (f16) | qs[16]`,
/// value `p` = `(q - 8) * d`, low nibble = `p < 16`, high nibble = `p >= 16`).
fn quantize_block_q4_0(values: &[f32; 32], out: &mut [u8; 18]) {
    let mut amax = 0.0f32;
    let mut signed_max = 0.0f32;
    for &v in values {
        let a = v.abs();
        if a > amax {
            amax = a;
            signed_max = v;
        }
    }
    if amax == 0.0 || !amax.is_finite() {
        *out = [0u8; 18];
        return;
    }
    let d = signed_max / -8.0;
    let d_bits = seismic::f16_bits(d);
    let d_f16 = seismic::exact_f64(DType::F16, u32::from(d_bits)) as f32;
    let inv = if d_f16 != 0.0 { 1.0 / d_f16 } else { 0.0 };
    out[0..2].copy_from_slice(&d_bits.to_le_bytes());
    for j in 0..16 {
        let lo = (values[j] * inv + 8.5).floor().clamp(0.0, 15.0) as u8;
        let hi = (values[j + 16] * inv + 8.5).floor().clamp(0.0, 15.0) as u8;
        out[2 + j] = lo | (hi << 4);
    }
}

/// Quantize one row of F32 values (multiple of 64) into `gguf_q2_0` blocks.
fn quantize_row_q2_0(row: &[f32], out: &mut [u8]) {
    for (block_vals, block_out) in row
        .chunks_exact(GROUP as usize)
        .zip(out.chunks_exact_mut(Q2_0_BLOCK_BYTES))
    {
        let vals: &[f32; 64] = block_vals.try_into().expect("64 values");
        let dst: &mut [u8; 18] = block_out.try_into().expect("18 bytes");
        quantize_block_q2_0(vals, dst);
    }
}

/// Quantize 64 F32 values into one `gguf_q2_0` block (`d (f16) | qs[16]`,
/// value `p` = `(q - 1) * d` with `q in {0, 1, 2, 3}`).
///
/// Because `{-d, 0, +d, +2d}` is asymmetric, both signs of `d` are tried with
/// one closed-form least-squares scale refinement step and exact f16 scale
/// rounding; the lower-MSE sign wins.
fn quantize_block_q2_0(values: &[f32; 64], out: &mut [u8; 18]) {
    let mut sum_sq = 0.0f32;
    for &v in values {
        sum_sq += v * v;
    }
    if sum_sq == 0.0 || !sum_sq.is_finite() {
        *out = [0u8; 18];
        return;
    }
    let rms = (sum_sq / 64.0).sqrt();
    let mut best_err = f32::INFINITY;
    let mut best_d_bits = 0u16;
    let mut best_q = [1u8; 64];

    for sign in [1.0f32, -1.0f32] {
        let d0 = sign * 0.9 * rms;
        let inv0 = 1.0 / d0;
        let mut dot = 0.0f32;
        let mut denom = 0.0f32;
        for &v in values {
            let q = (v * inv0 + 1.0).round().clamp(0.0, 3.0);
            let c = q - 1.0;
            dot += v * c;
            denom += c * c;
        }
        let d_raw = if denom > 0.0 { dot / denom } else { d0 };
        let d_bits = seismic::f16_bits(d_raw);
        let d = seismic::exact_f64(DType::F16, u32::from(d_bits)) as f32;
        if d == 0.0 {
            continue;
        }
        let inv = 1.0 / d;
        let mut err = 0.0f32;
        let mut q_arr = [1u8; 64];
        for (i, &v) in values.iter().enumerate() {
            let q = (v * inv + 1.0).round().clamp(0.0, 3.0) as u8;
            q_arr[i] = q;
            let diff = v - (f32::from(q) - 1.0) * d;
            err += diff * diff;
        }
        if err < best_err {
            best_err = err;
            best_d_bits = d_bits;
            best_q = q_arr;
        }
    }

    out[0..2].copy_from_slice(&best_d_bits.to_le_bytes());
    out[2..18].fill(0);
    for (p, &q) in best_q.iter().enumerate() {
        out[2 + p / 4] |= q << (2 * (p % 4));
    }
}

#[derive(Clone, Copy)]
enum FastDecoder {
    F32,
    F16,
    BF16,
    GgufQ4_0,
    GgufQ4_1,
    GgufQ5_0,
    GgufQ5_1,
    GgufQ8_0,
    GgufQ2K,
    GgufQ3K,
    GgufQ4K,
    GgufQ5K,
    GgufQ6K,
    GgufIq4Nl,
    GgufIq4Xs,
    GgufMxfp4,
    GgufNvfp4,
    GgufIq3S,
    GgufIq3Xxs,
    GgufIq2S,
    GgufIq2Xs,
    GgufIq2Xxs,
}

impl FastDecoder {
    fn of(source: Element, columns: usize) -> Option<Self> {
        let decoder = match source.name() {
            "f32" => Self::F32,
            "f16" => Self::F16,
            "bf16" => Self::BF16,
            "gguf_q4_0" => Self::GgufQ4_0,
            "gguf_q4_1" => Self::GgufQ4_1,
            "gguf_q5_0" => Self::GgufQ5_0,
            "gguf_q5_1" => Self::GgufQ5_1,
            "gguf_q8_0" => Self::GgufQ8_0,
            "gguf_q2_k" => Self::GgufQ2K,
            "gguf_q3_k" => Self::GgufQ3K,
            "gguf_q4_k" => Self::GgufQ4K,
            "gguf_q5_k" => Self::GgufQ5K,
            "gguf_q6_k" => Self::GgufQ6K,
            "gguf_iq4_nl" => Self::GgufIq4Nl,
            "gguf_iq4_xs" => Self::GgufIq4Xs,
            "gguf_mxfp4" => Self::GgufMxfp4,
            "gguf_nvfp4" => Self::GgufNvfp4,
            "gguf_iq3_s" => Self::GgufIq3S,
            "gguf_iq3_xxs" => Self::GgufIq3Xxs,
            "gguf_iq2_s" => Self::GgufIq2S,
            "gguf_iq2_xs" => Self::GgufIq2Xs,
            "gguf_iq2_xxs" => Self::GgufIq2Xxs,
            _ => return None,
        };
        columns.is_multiple_of(decoder.block_values()).then_some(decoder)
    }

    const fn block_values(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::GgufQ4_0
            | Self::GgufQ4_1
            | Self::GgufQ5_0
            | Self::GgufQ5_1
            | Self::GgufQ8_0
            | Self::GgufIq4Nl
            | Self::GgufMxfp4 => 32,
            Self::GgufNvfp4 => 64,
            Self::GgufQ2K
            | Self::GgufQ3K
            | Self::GgufQ4K
            | Self::GgufQ5K
            | Self::GgufQ6K
            | Self::GgufIq4Xs
            | Self::GgufIq3S
            | Self::GgufIq3Xxs
            | Self::GgufIq2S
            | Self::GgufIq2Xs
            | Self::GgufIq2Xxs => 256,
        }
    }

    fn decode_row(self, src: &[u8], out: &mut [f32]) {
        match self {
            Self::F32 => {
                for (dst, chunk) in out.iter_mut().zip(src.chunks_exact(4)) {
                    *dst = f32::from_le_bytes(chunk.try_into().expect("4 bytes"));
                }
            }
            Self::F16 => {
                for (dst, chunk) in out.iter_mut().zip(src.chunks_exact(2)) {
                    let bits = u16::from_le_bytes(chunk.try_into().expect("2 bytes"));
                    *dst = seismic::exact_f64(DType::F16, u32::from(bits)) as f32;
                }
            }
            Self::BF16 => {
                for (dst, chunk) in out.iter_mut().zip(src.chunks_exact(2)) {
                    let bits = u16::from_le_bytes(chunk.try_into().expect("2 bytes"));
                    *dst = f32::from_bits(u32::from(bits) << 16);
                }
            }
            Self::GgufQ4_0 => {
                for (dst_block, block) in out.chunks_exact_mut(32).zip(src.chunks_exact(18)) {
                    let d = f16_le(&block[0..2]);
                    let qs = &block[2..18];
                    for j in 0..16 {
                        dst_block[j] = d * f32::from((qs[j] & 0x0f) as i8 - 8);
                        dst_block[j + 16] = d * f32::from((qs[j] >> 4) as i8 - 8);
                    }
                }
            }
            Self::GgufQ4_1 => {
                for (dst_block, block) in out.chunks_exact_mut(32).zip(src.chunks_exact(20)) {
                    let d = f16_le(&block[0..2]);
                    let m = f16_le(&block[2..4]);
                    let qs = &block[4..20];
                    for j in 0..16 {
                        dst_block[j] = d * f32::from(qs[j] & 0x0f) + m;
                        dst_block[j + 16] = d * f32::from(qs[j] >> 4) + m;
                    }
                }
            }
            Self::GgufQ5_0 => {
                for (dst_block, block) in out.chunks_exact_mut(32).zip(src.chunks_exact(22)) {
                    let d = f16_le(&block[0..2]);
                    let qh = u32::from_le_bytes(block[2..6].try_into().expect("4 bytes"));
                    let qs = &block[6..22];
                    for j in 0..16 {
                        let q0 = (u32::from(qs[j] & 0x0f) | (((qh >> j) & 1) << 4)) as i32 - 16;
                        let q1 =
                            (u32::from(qs[j] >> 4) | (((qh >> (j + 16)) & 1) << 4)) as i32 - 16;
                        dst_block[j] = d * (q0 as f32);
                        dst_block[j + 16] = d * (q1 as f32);
                    }
                }
            }
            Self::GgufQ5_1 => {
                for (dst_block, block) in out.chunks_exact_mut(32).zip(src.chunks_exact(24)) {
                    let d = f16_le(&block[0..2]);
                    let m = f16_le(&block[2..4]);
                    let qh = u32::from_le_bytes(block[4..8].try_into().expect("4 bytes"));
                    let qs = &block[8..24];
                    for j in 0..16 {
                        let q0 = u32::from(qs[j] & 0x0f) | (((qh >> j) & 1) << 4);
                        let q1 = u32::from(qs[j] >> 4) | (((qh >> (j + 16)) & 1) << 4);
                        dst_block[j] = d * (q0 as f32) + m;
                        dst_block[j + 16] = d * (q1 as f32) + m;
                    }
                }
            }
            Self::GgufQ8_0 => {
                for (dst_block, block) in out.chunks_exact_mut(32).zip(src.chunks_exact(34)) {
                    let d = f16_le(&block[0..2]);
                    for (dst, &q) in dst_block.iter_mut().zip(&block[2..34]) {
                        *dst = d * f32::from(q as i8);
                    }
                }
            }
            Self::GgufQ2K => {
                for (dst_block, block) in out.chunks_exact_mut(256).zip(src.chunks_exact(84)) {
                    let scales = &block[0..16];
                    let qs = &block[16..80];
                    let d = f16_le(&block[80..82]);
                    let dmin = f16_le(&block[82..84]);
                    for (j, &scale_byte) in scales.iter().enumerate() {
                        let dl = d * f32::from(scale_byte & 0x0f);
                        let ml = dmin * f32::from(scale_byte >> 4);
                        for l in 0..16 {
                            let p = j * 16 + l;
                            let q = (qs[(p / 128) * 32 + (p % 32)] >> (((p % 128) / 32) * 2)) & 3;
                            dst_block[p] = dl * f32::from(q) - ml;
                        }
                    }
                }
            }
            Self::GgufQ3K => {
                for (dst_block, block) in out.chunks_exact_mut(256).zip(src.chunks_exact(110)) {
                    let hmask = &block[0..32];
                    let qs = &block[32..96];
                    let scales = &block[96..108];
                    let d = f16_le(&block[108..110]);
                    for j in 0..16 {
                        let sc = ((scales[j % 8] >> (4 * (j / 8))) & 0x0f)
                            | (((scales[8 + j % 4] >> (2 * (j / 4))) & 0x03) << 4);
                        let dl = d * f32::from(sc as i8 - 32);
                        for l in 0..16 {
                            let p = j * 16 + l;
                            let low =
                                (qs[(p / 128) * 32 + (p % 32)] >> (((p % 128) / 32) * 2)) & 3;
                            let high = (hmask[p % 32] >> (p / 32)) & 1;
                            let q = (low + (high << 2)) as i8 - 4;
                            dst_block[p] = dl * f32::from(q);
                        }
                    }
                }
            }
            Self::GgufQ4K => {
                for (dst_block, block) in out.chunks_exact_mut(256).zip(src.chunks_exact(144)) {
                    let d = f16_le(&block[0..2]);
                    let dmin = f16_le(&block[2..4]);
                    let scales = &block[4..16];
                    let qs = &block[16..144];
                    for chunk in 0..4 {
                        let (sc1, m1) = get_scale_min_k4(2 * chunk, scales);
                        let (sc2, m2) = get_scale_min_k4(2 * chunk + 1, scales);
                        let (d1, min1) = (d * f32::from(sc1), dmin * f32::from(m1));
                        let (d2, min2) = (d * f32::from(sc2), dmin * f32::from(m2));
                        let q = &qs[chunk * 32..chunk * 32 + 32];
                        let base = chunk * 64;
                        for l in 0..32 {
                            dst_block[base + l] = d1 * f32::from(q[l] & 0x0f) - min1;
                            dst_block[base + 32 + l] = d2 * f32::from(q[l] >> 4) - min2;
                        }
                    }
                }
            }
            Self::GgufQ5K => {
                for (dst_block, block) in out.chunks_exact_mut(256).zip(src.chunks_exact(176)) {
                    let d = f16_le(&block[0..2]);
                    let dmin = f16_le(&block[2..4]);
                    let scales = &block[4..16];
                    let qh = &block[16..48];
                    let qs = &block[48..176];
                    for chunk in 0..4 {
                        let (sc1, m1) = get_scale_min_k4(2 * chunk, scales);
                        let (sc2, m2) = get_scale_min_k4(2 * chunk + 1, scales);
                        let (d1, min1) = (d * f32::from(sc1), dmin * f32::from(m1));
                        let (d2, min2) = (d * f32::from(sc2), dmin * f32::from(m2));
                        let q = &qs[chunk * 32..chunk * 32 + 32];
                        let u1 = 1u8 << (2 * chunk);
                        let u2 = 1u8 << (2 * chunk + 1);
                        let base = chunk * 64;
                        for l in 0..32 {
                            let h1 = if (qh[l] & u1) != 0 { 16u8 } else { 0u8 };
                            let h2 = if (qh[l] & u2) != 0 { 16u8 } else { 0u8 };
                            dst_block[base + l] = d1 * f32::from((q[l] & 0x0f) + h1) - min1;
                            dst_block[base + 32 + l] = d2 * f32::from((q[l] >> 4) + h2) - min2;
                        }
                    }
                }
            }
            Self::GgufQ6K => {
                for (dst_block, block) in out.chunks_exact_mut(256).zip(src.chunks_exact(210)) {
                    let ql = &block[0..128];
                    let qh = &block[128..192];
                    let sc = &block[192..208];
                    let d = f16_le(&block[208..210]);
                    for half in 0..2 {
                        let ql_h = &ql[half * 64..half * 64 + 64];
                        let qh_h = &qh[half * 32..half * 32 + 32];
                        let sc_h = &sc[half * 8..half * 8 + 8];
                        let base = half * 128;
                        for l in 0..32 {
                            let is = l / 16;
                            let q1 = ((ql_h[l] & 0x0f) | ((qh_h[l] & 0x03) << 4)) as i8 - 32;
                            let q2 = ((ql_h[l + 32] & 0x0f) | (((qh_h[l] >> 2) & 0x03) << 4)) as i8
                                - 32;
                            let q3 = ((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 0x03) << 4)) as i8 - 32;
                            let q4 =
                                ((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 0x03) << 4)) as i8 - 32;
                            dst_block[base + l] = d * f32::from(sc_h[is] as i8) * f32::from(q1);
                            dst_block[base + l + 32] =
                                d * f32::from(sc_h[is + 2] as i8) * f32::from(q2);
                            dst_block[base + l + 64] =
                                d * f32::from(sc_h[is + 4] as i8) * f32::from(q3);
                            dst_block[base + l + 96] =
                                d * f32::from(sc_h[is + 6] as i8) * f32::from(q4);
                        }
                    }
                }
            }
            Self::GgufIq4Nl => {
                for (dst_block, block) in out.chunks_exact_mut(32).zip(src.chunks_exact(18)) {
                    let d = f16_le(&block[0..2]);
                    let qs = &block[2..18];
                    for j in 0..16 {
                        dst_block[j] = d * f32::from(KVALUES_IQ4NL[usize::from(qs[j] & 0x0f)]);
                        dst_block[j + 16] = d * f32::from(KVALUES_IQ4NL[usize::from(qs[j] >> 4)]);
                    }
                }
            }
            Self::GgufIq4Xs => {
                for (dst_block, block) in out.chunks_exact_mut(256).zip(src.chunks_exact(136)) {
                    let d = f16_le(&block[0..2]);
                    let scales_h = u16::from_le_bytes([block[2], block[3]]);
                    let scales_l = &block[4..8];
                    let qs = &block[8..136];
                    for ib in 0..8 {
                        let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f)
                            | ((((scales_h >> (2 * ib)) & 0x03) as u8) << 4);
                        let dl = d * f32::from(ls as i8 - 32);
                        let q = &qs[ib * 16..ib * 16 + 16];
                        let base = ib * 32;
                        for j in 0..16 {
                            dst_block[base + j] =
                                dl * f32::from(KVALUES_IQ4NL[usize::from(q[j] & 0x0f)]);
                            dst_block[base + 16 + j] =
                                dl * f32::from(KVALUES_IQ4NL[usize::from(q[j] >> 4)]);
                        }
                    }
                }
            }
            Self::GgufMxfp4 => {
                for (dst_block, block) in out.chunks_exact_mut(32).zip(src.chunks_exact(17)) {
                    let scale = e8m0_to_f32(block[0]);
                    let qs = &block[1..17];
                    for j in 0..16 {
                        dst_block[j] =
                            scale * (f32::from(KVALUES_MXFP4[usize::from(qs[j] & 0x0f)]) * 0.5);
                        dst_block[j + 16] =
                            scale * (f32::from(KVALUES_MXFP4[usize::from(qs[j] >> 4)]) * 0.5);
                    }
                }
            }
            Self::GgufNvfp4 => {
                for (dst_block, block) in out.chunks_exact_mut(64).zip(src.chunks_exact(36)) {
                    let scales = &block[0..4];
                    let qs = &block[4..36];
                    for s in 0..4 {
                        let scale = ue4m3_to_f32(scales[s]);
                        let q = &qs[8 * s..8 * s + 8];
                        let base = 16 * s;
                        for w in 0..8 {
                            dst_block[base + w] =
                                scale * (f32::from(KVALUES_MXFP4[usize::from(q[w] & 0x0f)]) * 0.5);
                            dst_block[base + 8 + w] =
                                scale * (f32::from(KVALUES_MXFP4[usize::from(q[w] >> 4)]) * 0.5);
                        }
                    }
                }
            }
            Self::GgufIq3S => {
                for (dst_block, block) in out.chunks_exact_mut(256).zip(src.chunks_exact(110)) {
                    let d = f16_le(&block[0..2]);
                    let qs = &block[2..66];
                    let qh = &block[66..74];
                    let signs = &block[74..106];
                    let scales = &block[106..110];
                    for ib in 0..8 {
                        let sc = (scales[ib / 2] >> (4 * (ib % 2))) & 0x0f;
                        let dl = d * f32::from(1 + 2 * sc);
                        for l in 0..4 {
                            let e = 4 * ib + l;
                            let i0 = usize::from(qs[8 * ib + 2 * l])
                                | (usize::from((qh[ib] >> (2 * l)) & 1) << 8);
                            let i1 = usize::from(qs[8 * ib + 2 * l + 1])
                                | (usize::from((qh[ib] >> (2 * l + 1)) & 1) << 8);
                            let g0 = IQ3S_GRID[i0];
                            let g1 = IQ3S_GRID[i1];
                            let s = signs[e];
                            let base = 32 * ib + 8 * l;
                            for k in 0..4 {
                                let v0 = ((g0 >> (8 * k)) & 0xff) as i32;
                                let v1 = ((g1 >> (8 * k)) & 0xff) as i32;
                                dst_block[base + k] =
                                    dl * (if (s >> k) & 1 != 0 { -v0 } else { v0 } as f32);
                                dst_block[base + 4 + k] =
                                    dl * (if (s >> (k + 4)) & 1 != 0 { -v1 } else { v1 } as f32);
                            }
                        }
                    }
                }
            }
            Self::GgufIq3Xxs => {
                for (dst_block, block) in out.chunks_exact_mut(256).zip(src.chunks_exact(98)) {
                    let d = f16_le(&block[0..2]) * 0.25;
                    let qs = &block[2..66];
                    let aux_bytes = &block[66..98];
                    for ib in 0..8 {
                        let aux = u32::from_le_bytes(
                            aux_bytes[4 * ib..4 * ib + 4].try_into().expect("4 bytes"),
                        );
                        let dl = d * ((1 + 2 * (aux >> 28)) as f32);
                        for l in 0..4 {
                            let g0 = IQ3XXS_GRID[usize::from(qs[8 * ib + 2 * l])];
                            let g1 = IQ3XXS_GRID[usize::from(qs[8 * ib + 2 * l + 1])];
                            let s = parity_plus_7((aux >> (7 * l)) & 0x7f);
                            let base = 32 * ib + 8 * l;
                            for k in 0..4 {
                                let v0 = ((g0 >> (8 * k)) & 0xff) as i32;
                                let v1 = ((g1 >> (8 * k)) & 0xff) as i32;
                                dst_block[base + k] =
                                    dl * (if (s >> k) & 1 != 0 { -v0 } else { v0 } as f32);
                                dst_block[base + 4 + k] =
                                    dl * (if (s >> (k + 4)) & 1 != 0 { -v1 } else { v1 } as f32);
                            }
                        }
                    }
                }
            }
            Self::GgufIq2S => {
                for (dst_block, block) in out.chunks_exact_mut(256).zip(src.chunks_exact(82)) {
                    let d = f16_le(&block[0..2]) * 0.125;
                    let qs = &block[2..34];
                    let signs = &block[34..66];
                    let qh = &block[66..74];
                    let scales = &block[74..82];
                    for (ib, &scale_byte) in scales.iter().enumerate() {
                        let dl0 = d * f32::from(1 + 2 * (scale_byte & 0x0f));
                        let dl1 = d * f32::from(1 + 2 * (scale_byte >> 4));
                        for l in 0..4 {
                            let e = 4 * ib + l;
                            let dl = if l < 2 { dl0 } else { dl1 };
                            let idx = usize::from(qs[e])
                                | (usize::from((qh[ib] >> (2 * l)) & 0x03) << 8);
                            let grid = IQ2S_GRID[idx];
                            let s = signs[e];
                            let base = 32 * ib + 8 * l;
                            for k in 0..8 {
                                let v = ((grid >> (8 * k)) & 0xff) as i32;
                                dst_block[base + k] =
                                    dl * (if (s >> k) & 1 != 0 { -v } else { v } as f32);
                            }
                        }
                    }
                }
            }
            Self::GgufIq2Xs => {
                for (dst_block, block) in out.chunks_exact_mut(256).zip(src.chunks_exact(74)) {
                    let d = f16_le(&block[0..2]) * 0.125;
                    let qs = &block[2..66];
                    let scales = &block[66..74];
                    for (ib, &scale_byte) in scales.iter().enumerate() {
                        let dl0 = d * f32::from(1 + 2 * (scale_byte & 0x0f));
                        let dl1 = d * f32::from(1 + 2 * (scale_byte >> 4));
                        for l in 0..4 {
                            let e = 4 * ib + l;
                            let dl = if l < 2 { dl0 } else { dl1 };
                            let w = u16::from_le_bytes([qs[2 * e], qs[2 * e + 1]]);
                            let grid = IQ2XS_GRID[usize::from(w & 0x01ff)];
                            let s = parity_plus_7(u32::from(w >> 9));
                            let base = 32 * ib + 8 * l;
                            for k in 0..8 {
                                let v = ((grid >> (8 * k)) & 0xff) as i32;
                                dst_block[base + k] =
                                    dl * (if (s >> k) & 1 != 0 { -v } else { v } as f32);
                            }
                        }
                    }
                }
            }
            Self::GgufIq2Xxs => {
                for (dst_block, block) in out.chunks_exact_mut(256).zip(src.chunks_exact(66)) {
                    let d = f16_le(&block[0..2]) * 0.125;
                    let qs = &block[2..66];
                    for ib in 0..8 {
                        let aux1 = u32::from_le_bytes(
                            qs[8 * ib + 4..8 * ib + 8].try_into().expect("4 bytes"),
                        );
                        let dl = d * ((1 + 2 * (aux1 >> 28)) as f32);
                        for l in 0..4 {
                            let grid = IQ2XXS_GRID[usize::from(qs[8 * ib + l])];
                            let s = parity_plus_7((aux1 >> (7 * l)) & 0x7f);
                            let base = 32 * ib + 8 * l;
                            for k in 0..8 {
                                let v = ((grid >> (8 * k)) & 0xff) as i32;
                                dst_block[base + k] =
                                    dl * (if (s >> k) & 1 != 0 { -v } else { v } as f32);
                            }
                        }
                    }
                }
            }
        }
    }
}

#[inline]
fn f16_le(bytes: &[u8]) -> f32 {
    let bits = u16::from_le_bytes([bytes[0], bytes[1]]);
    seismic::exact_f64(DType::F16, u32::from(bits)) as f32
}

#[inline]
fn e8m0_to_f32(raw: u8) -> f32 {
    match raw {
        0 => f32::from_bits(0x0040_0000),
        0xff => f32::NAN,
        exponent => f32::from_bits(u32::from(exponent) << 23),
    }
}

#[inline]
fn ue4m3_to_f32(raw: u8) -> f32 {
    let raw = raw & 0x7f;
    let exponent = (raw >> 3) & 0x0f;
    let mantissa = raw & 0x07;
    if exponent == 0 {
        (f32::from(mantissa) * 0.125) * (1.0 / 64.0)
    } else if exponent == 0x0f && mantissa == 0x07 {
        f32::NAN
    } else {
        (1.0 + f32::from(mantissa) * 0.125) * f32::from_bits((u32::from(exponent) + 120) << 23)
    }
}

#[inline]
fn parity_plus_7(s7: u32) -> u8 {
    let parity = (s7.count_ones() & 1) << 7;
    (s7 | parity) as u8
}

#[inline]
fn get_scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        (
            (scales[j + 4] & 0x0f) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn next_u32(state: &mut u32) -> u32 {
        *state ^= *state << 13;
        *state ^= *state >> 17;
        *state ^= *state << 5;
        *state
    }

    fn random_bytes(len: usize, seed: u32) -> Vec<u8> {
        let mut state = seed | 1;
        (0..len).map(|_| (next_u32(&mut state) >> 24) as u8).collect()
    }

    /// Every fast-path GGUF decoder matches the registry's reference
    /// `import_transforms::dequantize` on random blocks to <1e-6.
    #[test]
    fn fast_decoders_match_reference_dequantize() {
        let cases: &[(&str, usize, usize, usize, &[usize])] = &[
            ("gguf_q4_0", 18, 32, 256, &[0]),
            ("gguf_q4_1", 20, 32, 256, &[0, 2]),
            ("gguf_q5_0", 22, 32, 256, &[0]),
            ("gguf_q5_1", 24, 32, 256, &[0, 2]),
            ("gguf_q8_0", 34, 32, 256, &[0]),
            ("gguf_q2_k", 84, 256, 512, &[80, 82]),
            ("gguf_q3_k", 110, 256, 512, &[108]),
            ("gguf_q4_k", 144, 256, 512, &[0, 2]),
            ("gguf_q5_k", 176, 256, 512, &[0, 2]),
            ("gguf_q6_k", 210, 256, 512, &[208]),
            ("gguf_iq4_nl", 18, 32, 256, &[0]),
            ("gguf_iq4_xs", 136, 256, 512, &[0]),
            ("gguf_mxfp4", 17, 32, 256, &[]),
            ("gguf_nvfp4", 36, 64, 256, &[]),
            ("gguf_iq3_s", 110, 256, 512, &[0]),
            ("gguf_iq3_xxs", 98, 256, 512, &[0]),
            ("gguf_iq2_s", 82, 256, 512, &[0]),
            ("gguf_iq2_xs", 74, 256, 512, &[0]),
            ("gguf_iq2_xxs", 66, 256, 512, &[0]),
        ];
        for &(name, block_bytes, group_vals, cols, f16_offsets) in cases {
            let source = Element::named(name).unwrap();
            let blocks = cols / group_vals;
            let mut bytes = random_bytes(blocks * block_bytes, 0x1234_5678);
            // Set finite, reasonable scales at each block's scale offsets.
            let scale_bits = seismic::f16_bits(0.03125).to_le_bytes();
            for b in 0..blocks {
                for &off in f16_offsets {
                    bytes[b * block_bytes + off..b * block_bytes + off + 2]
                        .copy_from_slice(&scale_bits);
                }
                if name == "gguf_mxfp4" {
                    // Finite E8M0 exponents (avoid 0xff = NaN; include 0 = 2^-127).
                    bytes[b * block_bytes] = if b == 0 { 0 } else { 120 + (b as u8) };
                } else if name == "gguf_nvfp4" {
                    // Finite UE4M3 scales (avoid 0x7f/0xff = NaN; include subnormal 0x03).
                    for s in 0..4 {
                        bytes[b * block_bytes + s] =
                            if b == 0 && s == 0 { 0x03 } else { 0x20 + ((b * 4 + s) as u8 & 0x3f) };
                    }
                }
            }
            let ref_bytes =
                crate::import_transforms::dequantize(source, &[1, cols as u64], &bytes).unwrap();
            let ref_vals: Vec<f32> = ref_bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let mut fast_vals = vec![0.0f32; cols];
            FastDecoder::of(source, cols)
                .unwrap_or_else(|| panic!("expected FastDecoder for {name}"))
                .decode_row(&bytes, &mut fast_vals);
            for (i, (&a, &b)) in fast_vals.iter().zip(&ref_vals).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-6,
                    "{name} col {i}: fast={a} ref={b} diff={}",
                    (a - b).abs()
                );
            }
        }
    }

    /// Batched fallback produces identical `gguf_q2_0` bytes to `FastDecoder`,
    /// handles unspecialized and non-block-aligned formats cleanly, and planar
    /// sources are rejected by construction.
    #[test]
    fn batched_fallback_matches_fast_decoder_and_rejects_planar() {
        let iq4_xs = Element::named("gguf_iq4_xs").unwrap();
        let (rows, cols) = (320usize, 256usize);
        let shape = [rows as u64, cols as u64];
        let mut bytes = random_bytes(rows * 136, 0x9e37_79b9);
        let scale_bits = seismic::f16_bits(0.03125).to_le_bytes();
        for r in 0..rows {
            bytes[r * 136..r * 136 + 2].copy_from_slice(&scale_bits);
        }
        let fast_out = quantize_rows_with(
            iq4_xs,
            &shape,
            &bytes,
            GROUP as usize,
            Q2_0_BLOCK_BYTES,
            quantize_row_q2_0,
            FastDecoder::of(iq4_xs, cols),
        )
        .unwrap();
        let fallback_out = quantize_rows_with(
            iq4_xs,
            &shape,
            &bytes,
            GROUP as usize,
            Q2_0_BLOCK_BYTES,
            quantize_row_q2_0,
            None,
        )
        .unwrap();
        assert_eq!(fast_out, fallback_out, "batched fallback must match FastDecoder");

        // Partial-block width (128 is a multiple of 64 but not 256) falls back cleanly.
        assert!(FastDecoder::of(iq4_xs, 128).is_none());
        let mut partial_bytes = random_bytes(4 * 136, 0x1357_9bdf);
        for r in 0..4 {
            partial_bytes[r * 136..r * 136 + 2].copy_from_slice(&scale_bits);
        }
        let partial_q2 = quantize(iq4_xs, &[4, 128], &partial_bytes).unwrap();
        assert_eq!(partial_q2.len(), 4 * (128 / 64) * Q2_0_BLOCK_BYTES);

        // Unspecialized GGUF format (gguf_q2_0) runs through batched fallback cleanly.
        let q2_0 = Element::named("gguf_q2_0").unwrap();
        assert!(FastDecoder::of(q2_0, 256).is_none());
        let mut q2_src = random_bytes(16 * 4 * 18, 0x2468_ace0);
        for b in 0..64 {
            q2_src[b * 18..b * 18 + 2].copy_from_slice(&scale_bits);
        }
        let q2_out = quantize(q2_0, &[16, 256], &q2_src).unwrap();
        assert_eq!(q2_out.len(), 16 * 4 * Q2_0_BLOCK_BYTES);

        // Planar sources have non-contiguous scale grids and are rejected by admission.
        let planar = Element::named("gguf_f8_e4m3_f32_128x128").unwrap();
        assert!(!admits_matrix(planar, &[128, 128]));
        assert!(!admits_draft_q4_0(planar, &[128, 128]));
    }

    /// Regression test for BUG-038: shortlist quantization of `gguf_iq4_xs`
    /// (`Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf` `output.weight` shape `[248320, 5120]`)
    /// completes in seconds, never stalling on per-row host decoding.
    #[test]
    fn quantize_iq4_xs_vocab_scale_is_fast() {
        let iq4_xs = Element::named("gguf_iq4_xs").unwrap();
        let cols = 5120usize;
        // Full 248,320-row Qwen3.8-27B vocabulary in release; 8,192 rows in
        // unoptimized debug builds so debug `cargo test` finishes in <2s while
        // still proving >100x speedup over the broken fallback path.
        let rows = if cfg!(debug_assertions) { 8_192 } else { 248_320 };
        let row_bytes = (cols / 256) * 136;
        let mut src = vec![0x5au8; rows * row_bytes];
        let scale_bits = seismic::f16_bits(0.03125).to_le_bytes();
        for block in src.chunks_exact_mut(136) {
            block[0..2].copy_from_slice(&scale_bits);
        }
        let start = std::time::Instant::now();
        let out = quantize(iq4_xs, &[rows as u64, cols as u64], &src).unwrap();
        let elapsed = start.elapsed();
        eprintln!(
            "gguf_iq4_xs shortlist quantize [{rows}, {cols}] completed in {:.3}s",
            elapsed.as_secs_f64()
        );
        assert_eq!(out.len(), rows * (cols / 64) * Q2_0_BLOCK_BYTES);
        assert!(
            elapsed.as_secs_f64() < 15.0,
            "gguf_iq4_xs quantize [{rows}, {cols}] took {:.2}s (expected <15s)",
            elapsed.as_secs_f64()
        );
    }

    /// End-to-end verification on a real GGUF file's `output.weight` (set
    /// `MAGNITUDE_TEST_GGUF` and run with `--ignored --nocapture`).
    #[test]
    #[ignore = "requires MAGNITUDE_TEST_GGUF path"]
    fn quantize_real_gguf_output_weight() {
        let path = std::env::var("MAGNITUDE_TEST_GGUF")
            .expect("MAGNITUDE_TEST_GGUF must point to a local GGUF file");
        let artifact = magnitude_artifacts::gguf::GgufArtifact::open(std::path::Path::new(&path))
            .expect("open GGUF artifact");
        let tensor = artifact
            .tensor("output.weight")
            .or_else(|_| artifact.tensor("token_embd.weight"))
            .expect("output.weight or token_embd.weight present");
        let shape = tensor.shape.clone();
        assert_eq!(shape.len(), 2, "expected 2D vocabulary projection, got {shape:?}");
        let source = crate::planning::source_element(tensor.encoding, shape[1])
            .expect("GGUF encoding has registered source element");
        let t_read = std::time::Instant::now();
        let bytes = tensor.read().expect("read output.weight bytes");
        let read_s = t_read.elapsed().as_secs_f64();

        let t_quant = std::time::Instant::now();
        let q2_bytes = quantize(source, &shape, &bytes).expect("shortlist quantize");
        let quant_s = t_quant.elapsed().as_secs_f64();
        let rows = shape[0] as usize;
        let cols = shape[1] as usize;
        assert_eq!(q2_bytes.len(), rows * (cols / 64) * Q2_0_BLOCK_BYTES);

        // Verify cosine similarity on sampled rows against reference dequantize.
        let src_row_bytes = bytes.len() / rows;
        let q2_row_bytes = q2_bytes.len() / rows;
        let mut min_cos = 1.0f32;
        for row in [0usize, rows / 4, rows / 2, (3 * rows) / 4, rows - 1] {
            let ref_f32: Vec<f32> = crate::import_transforms::dequantize(
                source,
                &[1, cols as u64],
                &bytes[row * src_row_bytes..(row + 1) * src_row_bytes],
            )
            .expect("reference dequantize")
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
            let q2_f32: Vec<f32> = crate::import_transforms::dequantize(
                upload_element(),
                &[1, cols as u64],
                &q2_bytes[row * q2_row_bytes..(row + 1) * q2_row_bytes],
            )
            .expect("q2_0 dequantize")
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
            let dot: f32 = ref_f32.iter().zip(&q2_f32).map(|(x, y)| x * y).sum();
            let na = ref_f32.iter().map(|x| x * x).sum::<f32>().sqrt();
            let nb = q2_f32.iter().map(|x| x * x).sum::<f32>().sqrt();
            let cos = dot / (na * nb);
            min_cos = min_cos.min(cos);
            assert!(cos > 0.85, "sampled row {row} cosine too low: {cos}");
        }
        eprintln!(
            "real GGUF {} {:?} ({}): read={read_s:.3}s quantize={quant_s:.3}s min_sample_cos={min_cos:.4}",
            source.name(),
            shape,
            path
        );
        assert!(
            quant_s < 15.0,
            "real GGUF shortlist quantize took {quant_s:.2}s (expected <15s)"
        );
    }

    /// `quantize` produces valid `gguf_q2_0` blocks with high cosine similarity
    /// to the original F32 rows.
    #[test]
    fn quantize_q2_0_preserves_direction() {
        let (rows, cols) = (8usize, 256usize);
        let mut state = 0xdead_beefu32;
        let orig: Vec<f32> = (0..rows * cols)
            .map(|_| {
                let u = (next_u32(&mut state) as f32) / (u32::MAX as f32);
                (u - 0.5) * 2.0
            })
            .collect();
        let src_bytes: Vec<u8> = orig.iter().flat_map(|v| v.to_le_bytes()).collect();
        let q2_bytes = quantize(Element::f32(), &[rows as u64, cols as u64], &src_bytes).unwrap();
        let decoded_bytes =
            crate::import_transforms::dequantize(upload_element(), &[rows as u64, cols as u64], &q2_bytes)
                .unwrap();
        let decoded: Vec<f32> = decoded_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for r in 0..rows {
            let a = &orig[r * cols..(r + 1) * cols];
            let b = &decoded[r * cols..(r + 1) * cols];
            let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
            let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
            let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
            let cos = dot / (na * nb);
            assert!(cos > 0.90, "row {r} cosine similarity too low: {cos}");
        }
    }

    /// `quantize_q4_0` produces valid `gguf_q4_0` blocks on 3D routed expert
    /// stacks with >0.995 cosine similarity to the original F32 rows.
    #[test]
    fn quantize_q4_0_preserves_direction_on_3d_routed_stack() {
        let (experts, rows, cols) = (4usize, 6usize, 128usize);
        let shape = [experts as u64, rows as u64, cols as u64];
        let mut state = 0xfeed_faceu32;
        let orig: Vec<f32> = (0..experts * rows * cols)
            .map(|_| {
                let u = (next_u32(&mut state) as f32) / (u32::MAX as f32);
                (u - 0.5) * 2.0
            })
            .collect();
        let src_bytes: Vec<u8> = orig.iter().flat_map(|v| v.to_le_bytes()).collect();
        let q4_bytes = quantize_q4_0(Element::f32(), &shape, &src_bytes).unwrap();
        let decoded_bytes =
            crate::import_transforms::dequantize(q4_0_upload_element(), &shape, &q4_bytes)
                .unwrap();
        let decoded: Vec<f32> = decoded_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for r in 0..experts * rows {
            let a = &orig[r * cols..(r + 1) * cols];
            let b = &decoded[r * cols..(r + 1) * cols];
            let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
            let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
            let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
            let cos = dot / (na * nb);
            assert!(cos > 0.995, "row {r} q4_0 cosine similarity too low: {cos}");
        }
    }

    /// `quantize_q8_0` produces valid `gguf_q8_0` blocks on 2D dense weights
    /// with >0.9999 cosine similarity and bounded elementwise error against F32.
    #[test]
    fn quantize_q8_0_round_trip_accuracy() {
        let (rows, cols) = (8usize, 128usize);
        let shape = [rows as u64, cols as u64];
        let mut state = 0xcafe_babeu32;
        let orig: Vec<f32> = (0..rows * cols)
            .map(|_| {
                let u = (next_u32(&mut state) as f32) / (u32::MAX as f32);
                (u - 0.5) * 2.0
            })
            .collect();
        let src_bytes: Vec<u8> = orig.iter().flat_map(|v| v.to_le_bytes()).collect();
        let q8_bytes = quantize_q8_0(Element::f32(), &shape, &src_bytes).unwrap();
        assert_eq!(q8_bytes.len(), rows * (cols / 32) * Q8_0_BLOCK_BYTES);
        let decoded_bytes =
            crate::import_transforms::dequantize(q8_0_upload_element(), &shape, &q8_bytes)
                .unwrap();
        let decoded: Vec<f32> = decoded_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for r in 0..rows {
            let a = &orig[r * cols..(r + 1) * cols];
            let b = &decoded[r * cols..(r + 1) * cols];
            let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
            let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
            let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
            let cos = dot / (na * nb);
            assert!(cos > 0.9999, "row {r} q8_0 cosine similarity too low: {cos}");
            let max_err = a
                .iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 0.01, "row {r} q8_0 max error too high: {max_err}");
        }
        assert!(benefits_from_draft_q8_0(Element::bf16(), &shape));
        assert!(benefits_from_draft_q8_0(Element::f16(), &shape));
        assert!(benefits_from_draft_q8_0(Element::f32(), &shape));
        assert!(!benefits_from_draft_q8_0(q8_0_upload_element(), &shape));
        assert!(!benefits_from_draft_q8_0(Element::bf16(), &[8, 30]));
    }
}
