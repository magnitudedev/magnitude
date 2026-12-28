//! Fast host decoding of canonical dense, packed-row, or external GGUF tensors
//! into `f32` values or little-endian `f32` bytes.
//!
//! External GGUF representations (both packed-block and planar-grid forms) are
//! converted in L1/L2-resident row batches through their registered `rows16`
//! [`crate::repack::RowConversion`] and immediately decoded via the tier's
//! compiled SIMD [`crate::Weights::decode_row`] component, parallelized across
//! `seismic_threads`. Dense floating-point and packed-row tensors decode
//! directly through the same SIMD row-decode components.

use crate::isa::Tier;
use crate::repack::{self, RowConversion};
use crate::{WeightOperand, Weights};
use seismic_lang::ids::RepresentationId;
use seismic_lang::registry::{self, Layout, OperandRecipe, RepresentationKind};
use seismic_lang::types::DType;

/// Target L1/L2-resident packed scratch size per worker thread when streaming
/// `RowConversion::piece` -> `Weights::decode_row`.
const BATCH_SCRATCH_BYTES: usize = 32 * 1024;

/// Maximum rows per packed scratch batch (bounds scratch allocation for very
/// narrow rows while keeping amortization high).
const MAX_BATCH_ROWS: usize = 64;

/// Row width used to split wide 1D non-planar external tensors (e.g. flattened
/// matrices) into cache-friendly parallelizable chunks.
const FLAT_CHUNK_COLS: usize = 4096;

/// Dense chunk length (elements) used when decoding into a byte buffer so each
/// worker keeps a small L1-hot `f32` scratch buffer.
const DENSE_BYTE_CHUNK_ELEMS: usize = 4096;

/// Output destination for decoded `f32` elements.
enum Output<'a> {
    F32(&'a mut [f32]),
    LeBytes(&'a mut [u8]),
}

impl<'a> Output<'a> {
    fn split_at_elems(self, elems: usize) -> (Self, Self) {
        match self {
            Self::F32(slice) => {
                let (head, tail) = slice.split_at_mut(elems);
                (Self::F32(head), Self::F32(tail))
            }
            Self::LeBytes(slice) => {
                let (head, tail) = slice.split_at_mut(elems * 4);
                (Self::LeBytes(head), Self::LeBytes(tail))
            }
        }
    }

    fn take_elems(&mut self, elems: usize) -> Self {
        let current = match self {
            Self::F32(slice) => Self::F32(std::mem::take(slice)),
            Self::LeBytes(slice) => Self::LeBytes(std::mem::take(slice)),
        };
        let (head, tail) = current.split_at_elems(elems);
        *self = tail;
        head
    }

    /// Decode `weights` rows `row_range` into the start of `self`, using
    /// `row_scratch` when writing into a byte buffer.
    fn write_weights_rows(
        &mut self,
        weights: &Weights<'_>,
        row_range: std::ops::Range<usize>,
        row_scratch: &mut Vec<f32>,
    ) {
        let k = weights.k();
        match self {
            Self::F32(dst) => {
                for (local, row) in row_range.enumerate() {
                    weights.decode_row(row, &mut dst[local * k..(local + 1) * k]);
                }
            }
            Self::LeBytes(dst) => {
                if row_scratch.len() < k {
                    row_scratch.resize(k, 0.0);
                }
                let scratch = &mut row_scratch[..k];
                for (local, row) in row_range.enumerate() {
                    weights.decode_row(row, scratch);
                    write_f32_le(scratch, &mut dst[local * k * 4..(local + 1) * k * 4]);
                }
            }
        }
    }
}

#[inline]
fn write_f32_le(src: &[f32], dst: &mut [u8]) {
    debug_assert_eq!(dst.len(), src.len() * 4);
    #[cfg(target_endian = "little")]
    // SAFETY: `f32` is 4 bytes with no padding, and `src` and `dst` are disjoint.
    unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr().cast::<u8>(), dst.as_mut_ptr(), dst.len());
    }
    #[cfg(target_endian = "big")]
    for (value, chunk) in src.iter().zip(dst.chunks_exact_mut(4)) {
        chunk.copy_from_slice(&value.to_le_bytes());
    }
}

/// Fast SIMD host decode of canonical `source` bytes of `extents` into
/// row-major `f32` values.
///
/// Supports dense floating-point (`f32`, `f16`, `bf16`), packed-row layouts
/// (`rows16`, `rows8`, `rows32`, `mma16`), and every external GGUF source
/// (including planar gridded FP8 formats). Returns `None` if `source` has no
/// native host decode path, `extents` overflows, or `bytes.len()` does not
/// match the canonical byte length.
pub fn decode_f32(source: RepresentationId, extents: &[u64], bytes: &[u8]) -> Option<Vec<f32>> {
    let count = validated_element_count(source, extents, bytes)?;
    if count == 0 {
        return Some(Vec::new());
    }
    let mut out = vec![0.0f32; count];
    decode_into(source, extents, bytes, Output::F32(&mut out))?;
    Some(out)
}

/// Fast SIMD host decode of canonical `source` bytes of `extents` into
/// row-major little-endian `f32` bytes (`count * 4` bytes).
///
/// Same representation and validation rules as [`decode_f32`].
pub fn decode_f32_bytes(
    source: RepresentationId,
    extents: &[u64],
    bytes: &[u8],
) -> Option<Vec<u8>> {
    let count = validated_element_count(source, extents, bytes)?;
    if count == 0 {
        return Some(Vec::new());
    }
    let byte_len = count.checked_mul(4)?;
    let mut out = vec![0u8; byte_len];
    decode_f32_bytes_into(source, extents, bytes, &mut out)?;
    Some(out)
}

/// Fast SIMD host decode of canonical `source` bytes of `extents` directly
/// into caller-owned `out` (`count * 4` little-endian `f32` bytes), avoiding
/// intermediate heap allocations.
pub fn decode_f32_bytes_into(
    source: RepresentationId,
    extents: &[u64],
    bytes: &[u8],
    out: &mut [u8],
) -> Option<()> {
    let count = validated_element_count(source, extents, bytes)?;
    let byte_len = count.checked_mul(4)?;
    if out.len() != byte_len {
        return None;
    }
    if count == 0 {
        return Some(());
    }
    if matches!(
        registry::representation_info(source).kind,
        RepresentationKind::Dense(DType::F32)
    ) {
        out.copy_from_slice(bytes);
        return Some(());
    }
    decode_into(source, extents, bytes, Output::LeBytes(out))
}

fn validated_element_count(
    source: RepresentationId,
    extents: &[u64],
    bytes: &[u8],
) -> Option<usize> {
    let expected = registry::canonical_bytes(source, extents)?;
    if bytes.len() as u64 != expected {
        return None;
    }
    let count = extents
        .iter()
        .try_fold(1u64, |acc, &dim| acc.checked_mul(dim))?;
    usize::try_from(count).ok()
}

fn decode_into(
    source: RepresentationId,
    extents: &[u64],
    bytes: &[u8],
    out: Output<'_>,
) -> Option<()> {
    let tier = Tier::detected()?;
    let info = registry::representation_info(source);
    match &info.kind {
        RepresentationKind::Dense(dtype) => {
            if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
                return None;
            }
            let operand = WeightOperand::of(tier, source)?;
            decode_dense(operand, dtype.bytes() as usize, bytes, out);
            Some(())
        }
        RepresentationKind::PackedRows(row_layout) => {
            let operand = WeightOperand::of(tier, source)?;
            decode_packed_rows(operand, row_layout, extents, bytes, out)
        }
        RepresentationKind::External(layout) => {
            let dest = registry::conversion_destination(
                source,
                Layout::Rows16,
                OperandRecipe::Rounded,
            )?;
            let row_conv = repack::conversion(source, dest)?;
            let operand = WeightOperand::of(tier, dest)?;
            decode_external(layout, row_conv, operand, extents, bytes, out)
        }
        RepresentationKind::Packed(_) => None,
    }
}

fn decode_dense(operand: WeightOperand, elem_bytes: usize, bytes: &[u8], mut out: Output<'_>) {
    let count = bytes.len() / elem_bytes;
    let threads = repack::threads(bytes.len()).min(count.div_ceil(DENSE_BYTE_CHUNK_ELEMS).max(1));
    if threads <= 1 {
        decode_dense_chunk(operand, elem_bytes, bytes, &mut out);
        return;
    }
    let elems_per_worker = count.div_ceil(threads);
    let mut work = Vec::with_capacity(threads);
    let mut offset = 0usize;
    while offset < count {
        let len = (count - offset).min(elems_per_worker);
        let src = &bytes[offset * elem_bytes..(offset + len) * elem_bytes];
        let dst = out.take_elems(len);
        work.push((src, dst));
        offset += len;
    }
    std::thread::scope(|scope| {
        for (src, mut dst) in work {
            seismic_threads::spawn_scoped(scope, "decode-dense", move || {
                decode_dense_chunk(operand, elem_bytes, src, &mut dst);
            })
            .expect("invariant violated: the host starts a thread");
        }
    });
}

fn decode_dense_chunk(
    operand: WeightOperand,
    elem_bytes: usize,
    bytes: &[u8],
    out: &mut Output<'_>,
) {
    let count = bytes.len() / elem_bytes;
    match out {
        Output::F32(dst) => {
            // SAFETY: `bytes` holds `count` dense values of `operand`.
            let weights =
                unsafe { Weights::from_raw(bytes.as_ptr(), 1, count, bytes.len(), operand) };
            weights.decode_row(0, dst);
        }
        Output::LeBytes(dst) => {
            let mut scratch = vec![0.0f32; count.min(DENSE_BYTE_CHUNK_ELEMS)];
            let mut offset = 0usize;
            while offset < count {
                let len = (count - offset).min(DENSE_BYTE_CHUNK_ELEMS);
                let src = &bytes[offset * elem_bytes..(offset + len) * elem_bytes];
                // SAFETY: `src` holds `len` dense values of `operand`.
                let weights =
                    unsafe { Weights::from_raw(src.as_ptr(), 1, len, src.len(), operand) };
                weights.decode_row(0, &mut scratch[..len]);
                write_f32_le(&scratch[..len], &mut dst[offset * 4..(offset + len) * 4]);
                offset += len;
            }
        }
    }
}

fn decode_packed_rows(
    operand: WeightOperand,
    row_layout: &registry::PackedRowLayout,
    extents: &[u64],
    bytes: &[u8],
    mut out: Output<'_>,
) -> Option<()> {
    let (&k_u64, leading) = extents.split_last()?;
    let k = usize::try_from(k_u64).ok()?;
    let (matrix_rows, matrix_count) = match leading.split_last() {
        Some((&rows, rest)) => {
            let count = rest.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d))?;
            (usize::try_from(rows).ok()?, usize::try_from(count).ok()?)
        }
        None => (1usize, 1usize),
    };
    let row_stride = usize::try_from(row_layout.row_stride_bytes(k_u64)?).ok()?;
    let tile = usize::try_from(row_layout.tile_rows()).ok()?;
    let padded_rows = matrix_rows.checked_next_multiple_of(tile)?;
    let matrix_bytes = padded_rows.checked_mul(row_stride)?;
    let total_rows = matrix_count.checked_mul(matrix_rows)?;
    let threads = repack::threads(bytes.len()).min(total_rows).max(1);

    if threads <= 1 {
        let mut scratch = Vec::new();
        for m in 0..matrix_count {
            let record = &bytes[m * matrix_bytes..(m + 1) * matrix_bytes];
            let mut dst = out.take_elems(matrix_rows * k);
            // SAFETY: `record` holds one canonical matrix of `matrix_rows` rows of `k` values.
            let weights = unsafe { Weights::from_raw(record.as_ptr(), matrix_rows, k, 0, operand) };
            dst.write_weights_rows(&weights, 0..matrix_rows, &mut scratch);
        }
        return Some(());
    }

    let units_per_matrix = if matrix_count >= threads {
        1
    } else {
        threads.div_ceil(matrix_count)
    };
    let rows_per_unit = matrix_rows.div_ceil(units_per_matrix);
    let mut units = Vec::with_capacity(matrix_count * units_per_matrix);
    for m in 0..matrix_count {
        let record = &bytes[m * matrix_bytes..(m + 1) * matrix_bytes];
        let mut r = 0;
        while r < matrix_rows {
            let end = (r + rows_per_unit).min(matrix_rows);
            let dst = out.take_elems((end - r) * k);
            units.push((record, r..end, dst));
            r = end;
        }
    }
    let per_worker = units.len().div_ceil(threads);
    std::thread::scope(|scope| {
        for chunk in units.chunks_mut(per_worker) {
            seismic_threads::spawn_scoped(scope, "decode-packed", move || {
                let mut scratch = Vec::new();
                for (record, range, dst) in chunk {
                    // SAFETY: `record` holds one canonical matrix of `matrix_rows` rows of `k` values.
                    let weights =
                        unsafe { Weights::from_raw(record.as_ptr(), matrix_rows, k, 0, operand) };
                    dst.write_weights_rows(&weights, range.clone(), &mut scratch);
                }
            })
            .expect("invariant violated: the host starts a thread");
        }
    });
    Some(())
}

fn decode_external(
    layout: &registry::ExternalPacketLayout,
    row_conv: &'static RowConversion,
    operand: WeightOperand,
    extents: &[u64],
    bytes: &[u8],
    mut out: Output<'_>,
) -> Option<()> {
    let matrices = layout.matrices(extents)?;
    if matrices.tensor_bytes() != bytes.len() as u64 {
        return None;
    }
    let group = usize::try_from(layout.logical_group).ok()?;
    let packet_bytes = usize::try_from(layout.packet_size).ok()?;
    let matrix_count = usize::try_from(matrices.count).ok()?;
    let matrix_rows = usize::try_from(matrices.rows).ok()?;
    let k = usize::try_from(matrices.columns).ok()?;
    let matrix_src_bytes = usize::try_from(matrices.bytes).ok()?;

    // A wide 1D non-planar external tensor (e.g. after `ImportTransform::Flatten`)
    // consists of independent sequential packets. Partition it into fixed-width
    // rows so it gets bounded L1 scratch and multi-threaded decoding.
    if layout.planes.is_none()
        && matrix_count == 1
        && matrix_rows == 1
        && k > FLAT_CHUNK_COLS
        && k.is_multiple_of(group)
    {
        let chunk_cols = (FLAT_CHUNK_COLS / group).max(1) * group;
        let full_rows = k / chunk_cols;
        let rem_cols = k % chunk_cols;
        let full_src_bytes = full_rows * (chunk_cols / group) * packet_bytes;
        let full_out = out.take_elems(full_rows * chunk_cols);
        decode_external_matrices(
            row_conv,
            operand,
            1,
            full_rows,
            chunk_cols,
            full_src_bytes,
            &bytes[..full_src_bytes],
            full_out,
        )?;
        if rem_cols > 0 {
            decode_external_matrices(
                row_conv,
                operand,
                1,
                1,
                rem_cols,
                bytes.len() - full_src_bytes,
                &bytes[full_src_bytes..],
                out,
            )?;
        }
        return Some(());
    }

    decode_external_matrices(
        row_conv,
        operand,
        matrix_count,
        matrix_rows,
        k,
        matrix_src_bytes,
        bytes,
        out,
    )
}

#[allow(clippy::too_many_arguments)]
fn decode_external_matrices(
    row_conv: &'static RowConversion,
    operand: WeightOperand,
    matrix_count: usize,
    matrix_rows: usize,
    k: usize,
    matrix_src_bytes: usize,
    bytes: &[u8],
    mut out: Output<'_>,
) -> Option<()> {
    debug_assert_eq!(row_conv.tile(), 1, "rows16 has tile height 1");
    let row_stride = row_conv.stored_row_bytes(k)?;
    let batch_rows = (BATCH_SCRATCH_BYTES / row_stride.max(1)).clamp(1, MAX_BATCH_ROWS);
    let total_rows = matrix_count.checked_mul(matrix_rows)?;
    let threads = repack::threads(bytes.len()).min(total_rows).max(1);

    let decode_unit = |record: &[u8],
                       range: std::ops::Range<usize>,
                       dst: &mut Output<'_>,
                       repack_buf: &mut Vec<u8>,
                       row_scratch: &mut Vec<f32>| {
        let needed = range.len().min(batch_rows) * row_stride;
        if repack_buf.len() < needed {
            repack_buf.resize(needed, 0);
        }
        let mut r = range.start;
        while r < range.end {
            let end = (r + batch_rows).min(range.end);
            let len = end - r;
            let packed = &mut repack_buf[..len * row_stride];
            row_conv
                .piece(k, matrix_rows, r..end, record, packed)
                .expect("validated external matrix row piece");
            // SAFETY: `packed` holds `len` canonical `rows16` rows of `k` values.
            let weights = unsafe { Weights::from_raw(packed.as_ptr(), len, k, 0, operand) };
            let mut batch_dst = dst.take_elems(len * k);
            batch_dst.write_weights_rows(&weights, 0..len, row_scratch);
            r = end;
        }
    };

    if threads <= 1 {
        let mut repack_buf = Vec::new();
        let mut row_scratch = Vec::new();
        for m in 0..matrix_count {
            let record = &bytes[m * matrix_src_bytes..(m + 1) * matrix_src_bytes];
            let mut dst = out.take_elems(matrix_rows * k);
            decode_unit(record, 0..matrix_rows, &mut dst, &mut repack_buf, &mut row_scratch);
        }
        return Some(());
    }

    let units_per_matrix = if matrix_count >= threads {
        1
    } else {
        threads.div_ceil(matrix_count)
    };
    let rows_per_unit = matrix_rows.div_ceil(units_per_matrix);
    let mut units = Vec::with_capacity(matrix_count * units_per_matrix);
    for m in 0..matrix_count {
        let record = &bytes[m * matrix_src_bytes..(m + 1) * matrix_src_bytes];
        let mut r = 0;
        while r < matrix_rows {
            let end = (r + rows_per_unit).min(matrix_rows);
            let dst = out.take_elems((end - r) * k);
            units.push((record, r..end, dst));
            r = end;
        }
    }
    let per_worker = units.len().div_ceil(threads);
    std::thread::scope(|scope| {
        for chunk in units.chunks_mut(per_worker) {
            seismic_threads::spawn_scoped(scope, "decode-external", move || {
                let mut repack_buf = Vec::new();
                let mut row_scratch = Vec::new();
                for (record, range, dst) in chunk {
                    decode_unit(record, range.clone(), dst, &mut repack_buf, &mut row_scratch);
                }
            })
            .expect("invariant violated: the host starts a thread");
        }
    });
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random_bytes(seed: u64, len: usize) -> Vec<u8> {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 24) as u8
            })
            .collect()
    }

    fn reference_f32(repr: RepresentationId, extents: &[u64], bytes: &[u8]) -> Vec<f32> {
        let shape: Vec<usize> = extents.iter().map(|&d| d as usize).collect();
        match &registry::representation_info(repr).kind {
            RepresentationKind::External(_) => {
                let dest = registry::conversion_destination(
                    repr,
                    Layout::Rows16,
                    OperandRecipe::Rounded,
                )
                .unwrap();
                let conv = registry::representation_conversion(repr, dest).unwrap();
                let packed = crate::repack::convert(conv, extents, bytes).unwrap();
                seismic_lang::interp::decode_values(dest, &shape, &packed)
                    .unwrap()
                    .into_iter()
                    .map(|v| v as f32)
                    .collect()
            }
            _ => seismic_lang::interp::decode_values(repr, &shape, bytes)
                .unwrap()
                .into_iter()
                .map(|v| v as f32)
                .collect(),
        }
    }

    fn assert_f32_eq(actual: &[f32], expected: &[f32], label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            if e.is_nan() {
                assert!(a.is_nan(), "{label}[{i}]: expected NaN, got {a}");
            } else {
                assert_eq!(
                    a.to_bits(),
                    e.to_bits(),
                    "{label}[{i}]: actual={a} ({:#010x}) expected={e} ({:#010x})",
                    a.to_bits(),
                    e.to_bits()
                );
            }
        }
    }

    /// Every registered external GGUF source (including planar FP8 grids)
    /// decodes bit-for-bit identically to the registry's reference interpreter
    /// across both `decode_f32` and `decode_f32_bytes`.
    #[test]
    fn every_external_source_matches_reference_decode() {
        let mut tested = 0usize;
        for info in registry::representations() {
            let RepresentationKind::External(layout) = &info.kind else {
                continue;
            };
            let dest = registry::conversion_destination(
                info.id,
                Layout::Rows16,
                OperandRecipe::Rounded,
            )
            .unwrap_or_else(|| panic!("{} has no rows16 rounded conversion", info.name));
            let conv = registry::representation_conversion(info.id, dest).unwrap();
            let group = u64::from(layout.logical_group);
            let shapes: Vec<Vec<u64>> = match layout.planes {
                Some(_) if info.name.contains("128x128") => {
                    vec![vec![128, 256], vec![2, 128, 128]]
                }
                Some(_) if info.name.contains("32x32") => {
                    vec![vec![32, 64], vec![2, 32, 64]]
                }
                Some(_) => vec![vec![5, group * 2], vec![2, 4, group * 2]],
                None => vec![
                    vec![group],
                    vec![3, group * 2],
                    vec![2, 5, group],
                ],
            };
            for (idx, extents) in shapes.iter().enumerate() {
                let len = registry::canonical_bytes(info.id, extents).unwrap() as usize;
                let mut bytes = random_bytes(100 + tested as u64 * 17 + idx as u64, len);
                conv.finite_source(extents, &mut bytes);

                let expected = reference_f32(info.id, extents, &bytes);
                let got_f32 = decode_f32(info.id, extents, &bytes)
                    .unwrap_or_else(|| panic!("decode_f32 failed for {} {extents:?}", info.name));
                assert_f32_eq(&got_f32, &expected, &format!("{} {extents:?}", info.name));

                let got_bytes = decode_f32_bytes(info.id, extents, &bytes)
                    .unwrap_or_else(|| panic!("decode_f32_bytes failed for {} {extents:?}", info.name));
                let from_bytes: Vec<f32> = got_bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                assert_f32_eq(&from_bytes, &expected, &format!("{} bytes {extents:?}", info.name));
            }
            tested += 1;
        }
        assert!(tested >= 25, "expected at least 25 GGUF sources, tested {tested}");
    }

    /// Wide 1D flattened non-planar tensors (exceeding `FLAT_CHUNK_COLS`, with
    /// and without a tail chunk) match the reference decode bit-for-bit.
    #[test]
    fn wide_1d_flattened_external_source_matches_reference() {
        for (name, len) in [("gguf_q8_0", 4096 + 96), ("gguf_q4_k", 4096 * 2 + 256)] {
            let source = registry::representation(name).unwrap();
            let dest = registry::conversion_destination(
                source,
                Layout::Rows16,
                OperandRecipe::Rounded,
            )
            .unwrap();
            let conv = registry::representation_conversion(source, dest).unwrap();
            let extents = [len as u64];
            let byte_len = registry::canonical_bytes(source, &extents).unwrap() as usize;
            let mut bytes = random_bytes(77 + len as u64, byte_len);
            conv.finite_source(&extents, &mut bytes);

            let expected = reference_f32(source, &extents, &bytes);
            let got = decode_f32(source, &extents, &bytes).unwrap();
            assert_f32_eq(&got, &expected, name);
        }
    }

    /// Dense float (`f32`, `f16`, `bf16`) and packed-row (`rows16`, `rows8`,
    /// `rows32`, `mma16`) representations decode bit-for-bit identically to the
    /// reference interpreter, including partial packets, empty tensors, and
    /// wrong-length rejection.
    #[test]
    fn dense_and_packed_rows_match_reference_and_validate_lengths() {
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let repr = registry::dense(dtype);
            for extents in [&[][..], &[1][..], &[45][..], &[3, 37][..], &[0, 32][..]] {
                let len = registry::canonical_bytes(repr, extents).unwrap() as usize;
                let mut bytes = random_bytes(31 + len as u64, len);
                // Keep values finite and well-formed across dense formats.
                if dtype == DType::F32 {
                    for chunk in bytes.chunks_exact_mut(4) {
                        let v = (chunk[0] as f32 - 128.0) / 32.0;
                        chunk.copy_from_slice(&v.to_le_bytes());
                    }
                } else if dtype == DType::F16 {
                    for chunk in bytes.chunks_exact_mut(2) {
                        chunk[1] &= 0x7b; // avoid Inf/NaN
                    }
                } else {
                    for chunk in bytes.chunks_exact_mut(2) {
                        chunk[1] &= 0x7e; // avoid Inf/NaN
                    }
                }
                let expected = reference_f32(repr, extents, &bytes);
                let got = decode_f32(repr, extents, &bytes).unwrap();
                assert_f32_eq(&got, &expected, &format!("{dtype:?} {extents:?}"));
                let got_bytes = decode_f32_bytes(repr, extents, &bytes).unwrap();
                let from_bytes: Vec<f32> = got_bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                assert_f32_eq(&from_bytes, &expected, &format!("{dtype:?} bytes {extents:?}"));
                if !bytes.is_empty() {
                    assert!(decode_f32(repr, extents, &bytes[..bytes.len() - 1]).is_none());
                    assert!(decode_f32_bytes(repr, extents, &bytes[..bytes.len() - 1]).is_none());
                }
            }
        }

        let q8 = registry::representation("gguf_q8_0").unwrap();
        for layout in [Layout::Rows16, Layout::Rows8, Layout::Rows32, Layout::Mma16] {
            let dest = registry::conversion_destination(q8, layout, OperandRecipe::Rounded).unwrap();
            let conv = registry::representation_conversion(q8, dest).unwrap();
            let extents = [2u64, 19, 256];
            let src_len = registry::canonical_bytes(q8, &extents).unwrap() as usize;
            let mut src = random_bytes(55, src_len);
            conv.finite_source(&extents, &mut src);
            let packed = crate::repack::convert(conv, &extents, &src).unwrap();
            let expected = reference_f32(dest, &extents, &packed);
            let got = decode_f32(dest, &extents, &packed).unwrap();
            assert_f32_eq(&got, &expected, &format!("q8@{layout:?}"));
        }
    }
}
