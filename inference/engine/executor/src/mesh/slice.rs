//! Axis slicing for resident weights (`AxisSlice`) and exact GGUF byte/grid
//! extraction without requantization.
//!
//! - `Full`: unsharded (`P == 1` or replicated weights).
//! - `Rows { start, len }`: contiguous N-axis rows aligned to `lcm(32, tile[0])`.
//! - `Cols { start, len }`: contiguous K-axis blocks aligned to per-format
//!   `k_align` (universal `256`, `64` for Q4_0/Q4_1/Q8_0/IQ4_NL/MXFP4/NVFP4/Q2_0/FP8-Grid32,
//!   `128` for Q5_0/Q5_1/Q1_0/FP8-Grid128), lockstep-slicing FP8 `StoredGrid`
//!   columns, replicating `NVFP4` second-level scale, and recomputing per-shard
//!   `packing_bound`. Progressive `Q8_0` output planes (`WeightKind::OutputPlane`)
//!   are N-sliced only and never K-sliced.
//! - `MultiRows(Vec<(u64, u64)>)`: disjoint N-axis row ranges concatenated in
//!   order for fused `StateSpace` (`z|x|B|C|dt`) and `GatedDelta` (`q|k|v`)
//!   projections.

use crate::residency::Stored;
use magnitude_artifacts::gguf::Encoding;
use magnitude_family_contracts::WeightKind;
use seismic::Grid;

/// Universal zero-requantization K-axis alignment across all 26 GGML quant
/// formats and all 4 backends (`LCM` of `{1, 32, 64, 128, 256}`).
pub const UNIVERSAL_K_ALIGN: u64 = 256;

/// Base N-axis alignment in rows (matches 32-token grammar bitmask words and
/// tiled GEMM row blocks).
pub const BASE_N_ALIGN: u64 = 32;

/// Physical slice of a weight tensor held on one rank.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum AxisSlice {
    /// Complete unsharded tensor (`P == 1` or replicated weight).
    #[default]
    Full,
    /// Contiguous N-axis (output row) slice `[start, start + len)`.
    Rows { start: u64, len: u64 },
    /// Contiguous K-axis (reduction column) slice `[start, start + len)`.
    Cols { start: u64, len: u64 },
    /// Disjoint N-axis row slices `(start, len)` concatenated in order.
    MultiRows(Vec<(u64, u64)>),
    /// Contiguous leading-axis (axis 0) slice `[start, start + len)` for 3D
    /// expert stacks `[E, N, K]` (or 1D per-expert scales `[E]`) under Expert
    /// Ownership (E-split). Zero K/N alignment constraints.
    Leading { start: u64, len: u64 },
}

impl AxisSlice {
    /// True iff this is the unsharded [`AxisSlice::Full`] slice.
    pub fn is_full(&self) -> bool {
        matches!(self, Self::Full)
    }

    /// Logical shape produced by applying this slice to a 1D `[N]` (for `Rows`),
    /// 2D `[N, K]`, or batched `[B..., N, K]` tensor shape.
    pub fn sliced_shape(&self, full_shape: &[u64]) -> Result<Vec<u64>, String> {
        if self.is_full() {
            return Ok(full_shape.to_vec());
        }
        if full_shape.is_empty() {
            return Err(format!("cannot apply {self:?} to scalar tensor"));
        }
        if full_shape.len() == 1 {
            return match self {
                Self::Full => Ok(full_shape.to_vec()),
                Self::Rows { start, len } | Self::Leading { start, len } => {
                    let end = start
                        .checked_add(*len)
                        .ok_or_else(|| "1D row slice range overflow".to_owned())?;
                    if *len == 0 || end > full_shape[0] {
                        return Err(format!(
                            "1D row slice [{start}..{end}) out of bounds for N={}",
                            full_shape[0]
                        ));
                    }
                    Ok(vec![*len])
                }
                _ => Err(format!(
                    "cannot apply {self:?} to 1D tensor of shape {full_shape:?}"
                )),
            };
        }
        let n_axis = full_shape.len() - 2;
        let k_axis = full_shape.len() - 1;
        let n = full_shape[n_axis];
        let k = full_shape[k_axis];
        let mut out = full_shape.to_vec();
        match self {
            Self::Full => {}
            Self::Rows { start, len } => {
                let end = start
                    .checked_add(*len)
                    .ok_or_else(|| "row slice range overflow".to_owned())?;
                if *len == 0 || end > n {
                    return Err(format!(
                        "row slice [{start}..{end}) out of bounds for N={n}"
                    ));
                }
                out[n_axis] = *len;
            }
            Self::Cols { start, len } => {
                let end = start
                    .checked_add(*len)
                    .ok_or_else(|| "column slice range overflow".to_owned())?;
                if *len == 0 || end > k {
                    return Err(format!(
                        "column slice [{start}..{end}) out of bounds for K={k}"
                    ));
                }
                out[k_axis] = *len;
            }
            Self::MultiRows(ranges) => {
                if ranges.is_empty() {
                    return Err("MultiRows slice must contain at least one range".into());
                }
                let mut total = 0u64;
                for &(start, len) in ranges {
                    let end = start
                        .checked_add(len)
                        .ok_or_else(|| "MultiRows slice range overflow".to_owned())?;
                    if len == 0 || end > n {
                        return Err(format!(
                            "MultiRows subrange [{start}..{end}) out of bounds for N={n}"
                        ));
                    }
                    total = total
                        .checked_add(len)
                        .ok_or_else(|| "MultiRows total length overflow".to_owned())?;
                }
                out[n_axis] = total;
            }
            Self::Leading { start, len } => {
                if full_shape.len() < 3 {
                    return Err(format!(
                        "Leading slice requires >=3D tensor (or 1D), got {full_shape:?}"
                    ));
                }
                let end = start
                    .checked_add(*len)
                    .ok_or_else(|| "Leading slice range overflow".to_owned())?;
                if *len == 0 || end > full_shape[0] {
                    return Err(format!(
                        "Leading slice [{start}..{end}) out of bounds for axis0={}",
                        full_shape[0]
                    ));
                }
                out[0] = *len;
            }
        }
        Ok(out)
    }
}

/// Greatest common divisor.
pub const fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Least common multiple.
pub const fn lcm(a: u64, b: u64) -> u64 {
    if a == 0 || b == 0 {
        return 0;
    }
    (a / gcd(a, b)) * b
}

/// Minimum N-axis alignment in rows for a weight with optional block-scale `grid`:
/// `LCM(32, tile[0])`.
pub fn n_align_for(grid: Option<Grid>) -> u64 {
    let tile_n = grid.map_or(1, |g| g.tile[0].max(1));
    lcm(BASE_N_ALIGN, tile_n)
}

/// Minimum zero-requantization K-axis alignment in elements for `encoding` and
/// optional FP8 `grid`, accounting for CUDA `Layout::Mma16` `group_multiple * group`.
pub fn k_align_for(encoding: Encoding, grid: Option<Grid>) -> u64 {
    let base = match encoding {
        Encoding::F32 | Encoding::F16 | Encoding::BF16 => 32,
        Encoding::Q4_0
        | Encoding::Q4_1
        | Encoding::Q8_0
        | Encoding::Q8_1
        | Encoding::Iq4Nl
        | Encoding::Mxfp4
        | Encoding::Nvfp4
        | Encoding::Q2_0 => 64,
        Encoding::Q5_0 | Encoding::Q5_1 | Encoding::Q1_0 => 128,
        Encoding::F8E4M3 => match grid {
            Some(g) if g.tile[1] >= 128 => 128,
            _ => 64,
        },
        Encoding::Q2K
        | Encoding::Q3K
        | Encoding::Q4K
        | Encoding::Q5K
        | Encoding::Q6K
        | Encoding::Q8K
        | Encoding::Tq1_0
        | Encoding::Tq2_0
        | Encoding::Iq1S
        | Encoding::Iq1M
        | Encoding::Iq2Xxs
        | Encoding::Iq2Xs
        | Encoding::Iq2S
        | Encoding::Iq3Xxs
        | Encoding::Iq3S
        | Encoding::Iq4Xs => 256,
        Encoding::I8 | Encoding::I16 | Encoding::I32 | Encoding::I64 | Encoding::F64 => 32,
    };
    let tile_k = grid.map_or(1, |g| g.tile[1].max(1));
    lcm(base, tile_k)
}

/// Validate `slice` against `kind`, `encoding`, `grid`, and `full_shape`.
///
/// Enforces:
/// - Progressive `Q8_0` output planes (`WeightKind::OutputPlane(_)`) are never K-sliced.
/// - `Rows` and `MultiRows` align to `LCM(32, tile[0])` (or `tile[0]` when `len == full_n`).
/// - `Cols` aligns to `k_align_for(encoding, grid)`.
pub fn validate_slice(
    kind: WeightKind,
    encoding: Encoding,
    grid: Option<Grid>,
    full_shape: &[u64],
    slice: &AxisSlice,
) -> Result<Vec<u64>, String> {
    if slice.is_full() {
        return Ok(full_shape.to_vec());
    }
    if matches!(kind, WeightKind::OutputPlane(_)) && matches!(slice, AxisSlice::Cols { .. }) {
        return Err(
            "progressive Q8_0 output planes must never be K-sliced (use vocab N-slicing)".into(),
        );
    }
    let sliced = slice.sliced_shape(full_shape)?;
    // Non-GEMM per-head, per-expert, and conv row-sliced weights are indexed
    // directly by head/expert/channel count (never tiled into 32-row GEMM blocks).
    let unaligned_row_kind = matches!(
        kind,
        WeightKind::QueryNorm
            | WeightKind::KeyNorm
            | WeightKind::AttentionGate
            | WeightKind::AttentionSinks
            | WeightKind::RelativeQuery
            | WeightKind::RelativeQueryNorm
            | WeightKind::KeyShortConv
            | WeightKind::ValueShortConv
            | WeightKind::KeyShortConvDynamic
            | WeightKind::ValueShortConvDynamic
            | WeightKind::AttentionOutputGrouped
            | WeightKind::ExpertOutputNorm
            | WeightKind::RecurrentAlpha
            | WeightKind::RecurrentBeta
            | WeightKind::RecurrentConvolution
            | WeightKind::RecurrentDecay
            | WeightKind::RecurrentTimeBias
    );
    let n_align = if unaligned_row_kind || full_shape.len() == 1 {
        grid.map_or(1, |g| g.tile[0].max(1))
    } else {
        n_align_for(grid)
    };
    let k_align = k_align_for(encoding, grid);
    let full_n = if full_shape.len() == 1 {
        full_shape[0]
    } else {
        full_shape[full_shape.len() - 2]
    };
    match slice {
        AxisSlice::Full => {}
        AxisSlice::Rows { start, len } => {
            if !start.is_multiple_of(n_align) {
                return Err(format!(
                    "row slice start {start} is not aligned to {n_align}"
                ));
            }
            if !len.is_multiple_of(n_align) && start + len != full_n {
                return Err(format!(
                    "row slice len {len} is not aligned to {n_align} (and does not end at N={full_n})"
                ));
            }
        }
        AxisSlice::Cols { start, len } => {
            if !start.is_multiple_of(k_align) || !len.is_multiple_of(k_align) {
                return Err(format!(
                    "column slice [{start}..{}) is not aligned to k_align={k_align} for {encoding:?}",
                    start + len
                ));
            }
        }
        AxisSlice::MultiRows(ranges) => {
            let tile_n = grid.map_or(1, |g| g.tile[0].max(1));
            for &(start, len) in ranges {
                if !start.is_multiple_of(tile_n) || !len.is_multiple_of(tile_n) {
                    return Err(format!(
                        "MultiRows subrange [{start}..{}) is not aligned to grid tile[0]={tile_n}",
                        start + len
                    ));
                }
            }
        }
        AxisSlice::Leading { .. } => {}
    }
    Ok(sliced)
}

/// Elements per block and bytes per block for `encoding` along K.
pub fn block_geometry(encoding: Encoding) -> Result<(u64, u64), String> {
    let block_elems = encoding.block_elements();
    let block_bytes = encoding.block_bytes();
    if block_elems == 0 || block_bytes == 0 {
        return Err(format!("encoding {encoding:?} has invalid block geometry"));
    }
    Ok((block_elems, block_bytes))
}

/// Slice raw GGUF/dense tensor bytes along `slice` without requantization.
///
/// Works for 2D `[N, K]` and batched `[B..., N, K]` row-major tensors where
/// each row of `K` elements consists of `K / block_elems` contiguous blocks of
/// `block_bytes` bytes.
pub fn slice_raw_bytes(
    full_bytes: &[u8],
    full_shape: &[u64],
    encoding: Encoding,
    slice: &AxisSlice,
) -> Result<Vec<u8>, String> {
    if slice.is_full() {
        return Ok(full_bytes.to_vec());
    }
    if full_shape.len() == 1 {
        let (block_elems, block_bytes) = block_geometry(encoding)?;
        if block_elems != 1 {
            return Err(format!(
                "cannot slice 1D quantized tensor of shape {full_shape:?} ({encoding:?})"
            ));
        }
        let elem_bytes = usize::try_from(block_bytes).map_err(|_| "elem_bytes overflow")?;
        let n = usize::try_from(full_shape[0]).map_err(|_| "1D N overflow")?;
        let expected = n.checked_mul(elem_bytes).ok_or("1D byte size overflow")?;
        if full_bytes.len() != expected {
            return Err(format!(
                "1D raw byte length {} does not match shape {full_shape:?} ({expected} bytes)",
                full_bytes.len()
            ));
        }
        return match slice {
            AxisSlice::Rows { start, len } | AxisSlice::Leading { start, len } => {
                let s = usize::try_from(*start).map_err(|_| "start overflow")?;
                let l = usize::try_from(*len).map_err(|_| "len overflow")?;
                let end = s.checked_add(l).ok_or("1D slice overflow")?;
                if end > n {
                    return Err(format!("1D slice [{s}..{end}) exceeds N={n}"));
                }
                Ok(full_bytes[s * elem_bytes..end * elem_bytes].to_vec())
            }
            _ => Err(format!("cannot apply {slice:?} to 1D tensor of shape {full_shape:?}")),
        };
    }
    if full_shape.len() < 2 {
        return Err(format!("cannot slice 1D tensor of shape {full_shape:?}"));
    }
    let (block_elems, block_bytes) = block_geometry(encoding)?;
    let n_axis = full_shape.len() - 2;
    let k_axis = full_shape.len() - 1;
    let batches: u64 = full_shape[..n_axis].iter().copied().product::<u64>().max(1);
    let n = full_shape[n_axis];
    let k = full_shape[k_axis];
    if !k.is_multiple_of(block_elems) {
        return Err(format!(
            "K={k} is not a multiple of block_elements={block_elems} for {encoding:?}"
        ));
    }
    let row_bytes = usize::try_from((k / block_elems) * block_bytes)
        .map_err(|_| "row byte size overflows usize".to_owned())?;
    let matrix_bytes = usize::try_from(n)
        .ok()
        .and_then(|rows| rows.checked_mul(row_bytes))
        .ok_or_else(|| "matrix byte size overflows usize".to_owned())?;
    let expected_total = usize::try_from(batches)
        .ok()
        .and_then(|b| b.checked_mul(matrix_bytes))
        .ok_or_else(|| "tensor byte size overflows usize".to_owned())?;
    if full_bytes.len() != expected_total {
        return Err(format!(
            "raw byte length {} does not match shape {full_shape:?} ({expected_total} bytes for {encoding:?})",
            full_bytes.len()
        ));
    }

    match slice {
        AxisSlice::Full => Ok(full_bytes.to_vec()),
        AxisSlice::Rows { start, len } => {
            let start_row = usize::try_from(*start).map_err(|_| "start overflows usize")?;
            let row_len = usize::try_from(*len).map_err(|_| "len overflows usize")?;
            let end_row = start_row
                .checked_add(row_len)
                .ok_or("row slice overflow")?;
            if end_row > usize::try_from(n).unwrap_or(usize::MAX) {
                return Err(format!("row slice [{start_row}..{end_row}) exceeds N={n}"));
            }
            let slice_bytes = row_len * row_bytes;
            let mut out = Vec::with_capacity(usize::try_from(batches).unwrap_or(1) * slice_bytes);
            for b in 0..usize::try_from(batches).unwrap_or(1) {
                let base = b * matrix_bytes + start_row * row_bytes;
                out.extend_from_slice(&full_bytes[base..base + slice_bytes]);
            }
            Ok(out)
        }
        AxisSlice::Cols { start, len } => {
            if !start.is_multiple_of(block_elems) || !len.is_multiple_of(block_elems) {
                return Err(format!(
                    "column slice [{start}..{}) not aligned to block_elements={block_elems}",
                    start + len
                ));
            }
            if start + len > k {
                return Err(format!(
                    "column slice [{start}..{}) exceeds K={k}",
                    start + len
                ));
            }
            let col_byte_start = usize::try_from((start / block_elems) * block_bytes)
                .map_err(|_| "col_byte_start overflows usize")?;
            let col_byte_len = usize::try_from((len / block_elems) * block_bytes)
                .map_err(|_| "col_byte_len overflows usize")?;
            let total_rows = usize::try_from(batches * n).map_err(|_| "rows overflow usize")?;
            let mut out = Vec::with_capacity(total_rows * col_byte_len);
            for r in 0..total_rows {
                let row_base = r * row_bytes + col_byte_start;
                out.extend_from_slice(&full_bytes[row_base..row_base + col_byte_len]);
            }
            Ok(out)
        }
        AxisSlice::MultiRows(ranges) => {
            let total_rows_per_batch: u64 = ranges.iter().map(|&(_, l)| l).sum();
            let out_batch_bytes = usize::try_from(total_rows_per_batch)
                .ok()
                .and_then(|r| r.checked_mul(row_bytes))
                .ok_or("MultiRows byte size overflows usize")?;
            let b_count = usize::try_from(batches).map_err(|_| "batches overflow usize")?;
            let mut out = Vec::with_capacity(b_count * out_batch_bytes);
            for b in 0..b_count {
                let mat_base = b * matrix_bytes;
                for &(start, len) in ranges {
                    let s = usize::try_from(start).map_err(|_| "start overflows usize")?;
                    let l = usize::try_from(len).map_err(|_| "len overflows usize")?;
                    let end = s.checked_add(l).ok_or("MultiRows overflow")?;
                    if end > usize::try_from(n).unwrap_or(usize::MAX) {
                        return Err(format!("MultiRows [{s}..{end}) exceeds N={n}"));
                    }
                    let base = mat_base + s * row_bytes;
                    out.extend_from_slice(&full_bytes[base..base + l * row_bytes]);
                }
            }
            Ok(out)
        }
        AxisSlice::Leading { start, len } => {
            if full_shape.len() < 3 {
                return Err(format!(
                    "Leading raw slice requires >=3D tensor, got {full_shape:?}"
                ));
            }
            let axis0 = full_shape[0];
            let end = start
                .checked_add(*len)
                .ok_or("Leading slice overflow")?;
            if *len == 0 || end > axis0 {
                return Err(format!(
                    "Leading slice [{start}..{end}) exceeds axis0={axis0}"
                ));
            }
            let inner_batches: u64 = full_shape[1..n_axis].iter().copied().product::<u64>().max(1);
            let unit_bytes = usize::try_from(inner_batches)
                .ok()
                .and_then(|b| b.checked_mul(matrix_bytes))
                .ok_or("Leading unit byte size overflow")?;
            let byte_start = usize::try_from(*start)
                .ok()
                .and_then(|s| s.checked_mul(unit_bytes))
                .ok_or("Leading byte_start overflow")?;
            let byte_len = usize::try_from(*len)
                .ok()
                .and_then(|l| l.checked_mul(unit_bytes))
                .ok_or("Leading byte_len overflow")?;
            Ok(full_bytes[byte_start..byte_start + byte_len].to_vec())
        }
    }
}

/// Lockstep-slice a companion FP8 block-scale grid (`StoredGrid`) matching
/// `slice` on a tensor of `full_shape`.
pub fn slice_grid_bytes(
    full_grid_bytes: &[u8],
    full_shape: &[u64],
    grid: Grid,
    slice: &AxisSlice,
) -> Result<Vec<u8>, String> {
    if slice.is_full() {
        return Ok(full_grid_bytes.to_vec());
    }
    if full_shape.len() < 2 {
        return Err("cannot slice grid of 1D tensor".into());
    }
    let tile_n = grid.tile[0];
    let tile_k = grid.tile[1];
    let n_axis = full_shape.len() - 2;
    let k_axis = full_shape.len() - 1;
    let batches: u64 = full_shape[..n_axis].iter().copied().product::<u64>().max(1);
    let n = full_shape[n_axis];
    let k = full_shape[k_axis];
    if !n.is_multiple_of(tile_n) || !k.is_multiple_of(tile_k) {
        return Err(format!(
            "shape {full_shape:?} not aligned to scale grid tile [{tile_n}, {tile_k}]"
        ));
    }
    let grid_n = n / tile_n;
    let grid_k = k / tile_k;
    let scale_bytes = grid.scale.bytes();
    let grid_row_bytes = usize::try_from(grid_k * scale_bytes)
        .map_err(|_| "grid row bytes overflow usize")?;
    let grid_mat_bytes = usize::try_from(grid_n)
        .ok()
        .and_then(|r| r.checked_mul(grid_row_bytes))
        .ok_or("grid matrix bytes overflow usize")?;
    let b_count = usize::try_from(batches).map_err(|_| "batches overflow usize")?;
    if full_grid_bytes.len() != b_count * grid_mat_bytes {
        return Err(format!(
            "grid byte length {} does not match expected {}",
            full_grid_bytes.len(),
            b_count * grid_mat_bytes
        ));
    }

    match slice {
        AxisSlice::Full => Ok(full_grid_bytes.to_vec()),
        AxisSlice::Rows { start, len } => {
            let end = start.checked_add(*len).ok_or("row grid slice overflow")?;
            if end > n {
                return Err(format!("row grid slice [{start}..{end}) exceeds N={n}"));
            }
            if !start.is_multiple_of(tile_n) || !len.is_multiple_of(tile_n) {
                return Err(format!(
                    "row slice [{start}..{end}) not aligned to grid tile[0]={tile_n}"
                ));
            }
            let gs = usize::try_from(start / tile_n).map_err(|_| "grid start overflow")?;
            let gl = usize::try_from(len / tile_n).map_err(|_| "grid len overflow")?;
            let slice_bytes = gl * grid_row_bytes;
            let mut out = Vec::with_capacity(b_count * slice_bytes);
            for b in 0..b_count {
                let base = b * grid_mat_bytes + gs * grid_row_bytes;
                out.extend_from_slice(&full_grid_bytes[base..base + slice_bytes]);
            }
            Ok(out)
        }
        AxisSlice::Cols { start, len } => {
            let end = start.checked_add(*len).ok_or("column grid slice overflow")?;
            if end > k {
                return Err(format!("column grid slice [{start}..{end}) exceeds K={k}"));
            }
            if !start.is_multiple_of(tile_k) || !len.is_multiple_of(tile_k) {
                return Err(format!(
                    "column slice [{start}..{end}) not aligned to grid tile[1]={tile_k}"
                ));
            }
            let cs = usize::try_from((start / tile_k) * scale_bytes)
                .map_err(|_| "grid col start overflow")?;
            let cl = usize::try_from((len / tile_k) * scale_bytes)
                .map_err(|_| "grid col len overflow")?;
            let total_grid_rows =
                usize::try_from(batches * grid_n).map_err(|_| "grid rows overflow")?;
            let mut out = Vec::with_capacity(total_grid_rows * cl);
            for r in 0..total_grid_rows {
                let base = r * grid_row_bytes + cs;
                out.extend_from_slice(&full_grid_bytes[base..base + cl]);
            }
            Ok(out)
        }
        AxisSlice::MultiRows(ranges) => {
            let mut out = Vec::new();
            for b in 0..b_count {
                let mat_base = b * grid_mat_bytes;
                for &(start, len) in ranges {
                    let end = start.checked_add(len).ok_or("MultiRows grid slice overflow")?;
                    if end > n {
                        return Err(format!("MultiRows grid slice [{start}..{end}) exceeds N={n}"));
                    }
                    if !start.is_multiple_of(tile_n) || !len.is_multiple_of(tile_n) {
                        return Err(format!(
                            "MultiRows [{start}..{end}) not aligned to grid tile[0]={tile_n}"
                        ));
                    }
                    let gs = usize::try_from(start / tile_n).map_err(|_| "grid start overflow")?;
                    let gl = usize::try_from(len / tile_n).map_err(|_| "grid len overflow")?;
                    let base = mat_base + gs * grid_row_bytes;
                    out.extend_from_slice(&full_grid_bytes[base..base + gl * grid_row_bytes]);
                }
            }
            Ok(out)
        }
        AxisSlice::Leading { start, len } => {
            if full_shape.len() < 3 {
                return Err(format!(
                    "Leading grid slice requires >=3D tensor, got {full_shape:?}"
                ));
            }
            let axis0 = full_shape[0];
            let end = start
                .checked_add(*len)
                .ok_or("Leading grid slice overflow")?;
            if *len == 0 || end > axis0 {
                return Err(format!(
                    "Leading grid slice [{start}..{end}) exceeds axis0={axis0}"
                ));
            }
            let inner_batches: u64 = full_shape[1..n_axis].iter().copied().product::<u64>().max(1);
            let unit_bytes = usize::try_from(inner_batches)
                .ok()
                .and_then(|b| b.checked_mul(grid_mat_bytes))
                .ok_or("Leading grid unit bytes overflow")?;
            let byte_start = usize::try_from(*start)
                .ok()
                .and_then(|s| s.checked_mul(unit_bytes))
                .ok_or("Leading grid byte_start overflow")?;
            let byte_len = usize::try_from(*len)
                .ok()
                .and_then(|l| l.checked_mul(unit_bytes))
                .ok_or("Leading grid byte_len overflow")?;
            Ok(full_grid_bytes[byte_start..byte_start + byte_len].to_vec())
        }
    }
}

/// Interleave separate contiguous `codes` and companion `grid` buffers into
/// `seismic::GgufScales::Grid` per-matrix planar upload order:
/// `[mat_0_codes, mat_0_grid, mat_1_codes, mat_1_grid, ...]`.
fn interleave_planar_matrices(
    codes: &[u8],
    grid: &[u8],
    shape: &[u64],
) -> Result<Vec<u8>, String> {
    if shape.len() < 2 {
        return Err(format!(
            "planar grid interleave requires >=2D shape, got {shape:?}"
        ));
    }
    let batches_u64: u64 = shape[..shape.len() - 2].iter().copied().product::<u64>().max(1);
    let batches = usize::try_from(batches_u64).map_err(|_| "planar batches overflow usize")?;
    if !codes.len().is_multiple_of(batches) || !grid.len().is_multiple_of(batches) {
        return Err(format!(
            "planar codes ({}) or grid ({}) byte length not divisible by {batches} matrices",
            codes.len(),
            grid.len()
        ));
    }
    let mat_codes = codes.len() / batches;
    let mat_grid = grid.len() / batches;
    let mut out = Vec::with_capacity(
        codes
            .len()
            .checked_add(grid.len())
            .ok_or("planar output byte length overflow")?,
    );
    for (c, g) in codes.chunks_exact(mat_codes).zip(grid.chunks_exact(mat_grid)) {
        out.extend_from_slice(c);
        out.extend_from_slice(g);
    }
    Ok(out)
}

/// Slice an already per-matrix planar (`seismic::GgufScales::Grid`) upload
/// buffer `[mat_0_codes, mat_0_grid, mat_1_codes, mat_1_grid, ...]` of
/// `full_shape` along `slice`, preserving per-matrix planar upload order.
pub fn slice_planar_upload_bytes(
    full_planar: &[u8],
    full_shape: &[u64],
    encoding: Encoding,
    grid: Grid,
    slice: &AxisSlice,
) -> Result<Vec<u8>, String> {
    if full_shape.len() < 2 {
        return Err(format!(
            "cannot slice planar grid tensor of shape {full_shape:?}"
        ));
    }
    let (block_elems, block_bytes) = block_geometry(encoding)?;
    let n_axis = full_shape.len() - 2;
    let k_axis = full_shape.len() - 1;
    let batches: u64 = full_shape[..n_axis].iter().copied().product::<u64>().max(1);
    let b_count = usize::try_from(batches).map_err(|_| "planar batches overflow usize")?;
    let n = full_shape[n_axis];
    let k = full_shape[k_axis];
    if !k.is_multiple_of(block_elems) {
        return Err(format!(
            "K={k} is not a multiple of block_elements={block_elems} for {encoding:?}"
        ));
    }
    let tile_n = grid.tile[0];
    let tile_k = grid.tile[1];
    if !n.is_multiple_of(tile_n) || !k.is_multiple_of(tile_k) {
        return Err(format!(
            "shape {full_shape:?} not aligned to scale grid tile [{tile_n}, {tile_k}]"
        ));
    }
    let mat_codes_bytes = usize::try_from(n)
        .ok()
        .and_then(|rows| rows.checked_mul(usize::try_from((k / block_elems) * block_bytes).ok()?))
        .ok_or("planar matrix codes bytes overflow usize")?;
    let mat_grid_bytes = usize::try_from(n / tile_n)
        .ok()
        .and_then(|gr| gr.checked_mul(usize::try_from((k / tile_k) * grid.scale.bytes()).ok()?))
        .ok_or("planar matrix grid bytes overflow usize")?;
    let mat_total_bytes = mat_codes_bytes
        .checked_add(mat_grid_bytes)
        .ok_or("planar matrix total bytes overflow usize")?;
    let expected_total = b_count
        .checked_mul(mat_total_bytes)
        .ok_or("planar tensor total bytes overflow usize")?;
    if full_planar.len() != expected_total {
        return Err(format!(
            "planar upload byte length {} does not match shape {full_shape:?} ({expected_total} bytes for {encoding:?} + {grid:?})",
            full_planar.len()
        ));
    }

    match slice {
        AxisSlice::Full => Ok(full_planar.to_vec()),
        AxisSlice::Leading { start, len } => {
            if full_shape.len() < 3 {
                return Err(format!(
                    "Leading planar slice requires >=3D tensor, got {full_shape:?}"
                ));
            }
            let axis0 = full_shape[0];
            let end = start
                .checked_add(*len)
                .ok_or("Leading planar slice overflow")?;
            if *len == 0 || end > axis0 {
                return Err(format!(
                    "Leading planar slice [{start}..{end}) exceeds axis0={axis0}"
                ));
            }
            let inner_batches: u64 = full_shape[1..n_axis].iter().copied().product::<u64>().max(1);
            let unit_bytes = usize::try_from(inner_batches)
                .ok()
                .and_then(|b| b.checked_mul(mat_total_bytes))
                .ok_or("Leading planar unit bytes overflow")?;
            let byte_start = usize::try_from(*start)
                .ok()
                .and_then(|s| s.checked_mul(unit_bytes))
                .ok_or("Leading planar byte_start overflow")?;
            let byte_len = usize::try_from(*len)
                .ok()
                .and_then(|l| l.checked_mul(unit_bytes))
                .ok_or("Leading planar byte_len overflow")?;
            Ok(full_planar[byte_start..byte_start + byte_len].to_vec())
        }
        AxisSlice::Rows { .. } | AxisSlice::Cols { .. } | AxisSlice::MultiRows(_) => {
            let mut out = Vec::new();
            for b in 0..b_count {
                let mat = &full_planar[b * mat_total_bytes..(b + 1) * mat_total_bytes];
                let (mat_codes, mat_grid) = mat.split_at(mat_codes_bytes);
                let sc = slice_raw_bytes(mat_codes, &[n, k], encoding, slice)?;
                let sg = slice_grid_bytes(mat_grid, &[n, k], grid, slice)?;
                if b == 0 {
                    out.reserve(b_count.saturating_mul(sc.len() + sg.len()));
                }
                out.extend_from_slice(&sc);
                out.extend_from_slice(&sg);
            }
            Ok(out)
        }
    }
}

/// A [`seismic_io::Reader`] paired at construction time with the exact
/// [`magnitude_artifacts::FileSource`] it was opened from.
///
/// Because [`Self::open`] is the only constructor and opens the reader directly
/// from `source` while retaining its [`std::sync::Arc`], and because the inner
/// reader can only be accessed via [`Self::reader_for`] after verifying pointer
/// identity against the requested `FileSource`, returning or using reader B for
/// file A is unrepresentable by construction.
pub struct BoundSourceReader {
    source: std::sync::Arc<magnitude_artifacts::FileSource>,
    reader: seismic_io::Reader,
}

impl BoundSourceReader {
    pub fn open(
        source: std::sync::Arc<magnitude_artifacts::FileSource>,
        policy: seismic_io::CachePolicy,
    ) -> Result<Self, seismic_io::Error> {
        let open_file: &seismic_io::OpenFile = (*source).as_ref();
        let reader = seismic_io::Reader::of(open_file, policy)?;
        Ok(Self { source, reader })
    }

    pub fn source(&self) -> &magnitude_artifacts::FileSource {
        &self.source
    }

    /// Returns the underlying reader ONLY when `source` is the exact
    /// [`magnitude_artifacts::FileSource`] this reader was opened from.
    pub(crate) fn reader_for(
        &self,
        source: &magnitude_artifacts::FileSource,
    ) -> Option<&seismic_io::Reader> {
        std::ptr::eq(std::sync::Arc::as_ptr(&self.source), source).then_some(&self.reader)
    }
}

/// Source-keyed provider of alternate [`BoundSourceReader`] instances (for
/// example, `CachePolicy::Cached` readers on warm shards).
///
/// Returning a [`BoundSourceReader`] (whose inner reader is only accessible
/// after verifying identity against the queried `FileSource`) makes it
/// impossible to bounds-check one file and read another, and lets multi-shard
/// tensors (such as a quantized weight whose companion scale grid or appended
/// part lives on a different shard) resolve each shard's own reader.
pub trait SourceReaders {
    fn bound_reader_for(
        &self,
        source: &magnitude_artifacts::FileSource,
    ) -> Option<&BoundSourceReader>;
}

/// Resolve an alternate [`seismic_io::Reader`] from `readers` guaranteed by
/// construction to have been opened from `source`.
pub(crate) fn resolve_reader_for<'a>(
    readers: &'a dyn SourceReaders,
    source: &magnitude_artifacts::FileSource,
) -> Option<&'a seismic_io::Reader> {
    readers
        .bound_reader_for(source)
        .and_then(|bound| bound.reader_for(source))
}

/// [`SourceReaders`] supplying no alternate readers; every read uses its
/// [`magnitude_artifacts::FileSource`]'s own default reader.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoSourceReaders;

impl SourceReaders for NoSourceReaders {
    fn bound_reader_for(
        &self,
        _source: &magnitude_artifacts::FileSource,
    ) -> Option<&BoundSourceReader> {
        None
    }
}

impl<T: SourceReaders + ?Sized> SourceReaders for &T {
    fn bound_reader_for(
        &self,
        source: &magnitude_artifacts::FileSource,
    ) -> Option<&BoundSourceReader> {
        (**self).bound_reader_for(source)
    }
}

impl<T: SourceReaders + ?Sized> SourceReaders for Option<&T> {
    fn bound_reader_for(
        &self,
        source: &magnitude_artifacts::FileSource,
    ) -> Option<&BoundSourceReader> {
        self.and_then(|readers| readers.bound_reader_for(source))
    }
}

/// Map from [`magnitude_artifacts::FileSource`] to an alternate
/// [`BoundSourceReader`] opened directly from that source's
/// [`seismic_io::OpenFile`].
///
/// Entries can only be registered via [`Self::open`], which opens a
/// [`BoundSourceReader`] from the supplied source itself and keeps its
/// [`std::sync::Arc`] alive, making a reader-vs-source mismatch unrepresentable
/// by construction.
#[derive(Default)]
pub struct SourceReaderMap {
    entries: std::collections::HashMap<*const magnitude_artifacts::FileSource, BoundSourceReader>,
}

impl SourceReaderMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn open(
        &mut self,
        source: std::sync::Arc<magnitude_artifacts::FileSource>,
        policy: seismic_io::CachePolicy,
    ) -> Result<&BoundSourceReader, seismic_io::Error> {
        let key = std::sync::Arc::as_ptr(&source);
        let bound = BoundSourceReader::open(source, policy)?;
        self.entries.insert(key, bound);
        Ok(&self.entries[&key])
    }
}

impl SourceReaders for SourceReaderMap {
    fn bound_reader_for(
        &self,
        source: &magnitude_artifacts::FileSource,
    ) -> Option<&BoundSourceReader> {
        self.entries
            .get(&(source as *const magnitude_artifacts::FileSource))
    }
}

pub(crate) fn read_file_range(
    source: &magnitude_artifacts::FileSource,
    offset: u64,
    len: usize,
    readers: &dyn SourceReaders,
) -> Result<Vec<u8>, String> {
    match resolve_reader_for(readers, source) {
        Some(reader) => {
            if offset
                .checked_add(len as u64)
                .is_none_or(|end| end > source.size())
            {
                return Err("read outside artifact".into());
            }
            let mut data = Vec::new();
            data.try_reserve_exact(len)
                .map_err(|_| "cannot allocate artifact read".to_owned())?;
            data.resize(len, 0);
            reader
                .read_at([(offset, &mut data[..])], seismic_io::Want::undated(0.))
                .map_err(|e| e.to_string())?;
            Ok(data)
        }
        None => source.read(offset, len).map_err(|e| e.to_string()),
    }
}

/// Extract the sliced upload bytes (codes, interleaved per matrix with its
/// sliced scale grid when present, matching `seismic::GgufScales::Grid`) from
/// a [`Stored`] tensor for `slice`.
pub fn slice_stored_upload_bytes(
    stored: &Stored,
    slice: &AxisSlice,
) -> Result<Vec<u8>, String> {
    slice_stored_upload_bytes_with_readers(stored, slice, &NoSourceReaders)
}

/// [`slice_stored_upload_bytes`], resolving an optional alternate reader from
/// `readers` for each [`magnitude_artifacts::FileSource`] touched (primary
/// tensor bytes and, when present, its companion scale grid — including when
/// the grid lives on a different shard).
pub fn slice_stored_upload_bytes_with_readers(
    stored: &Stored,
    slice: &AxisSlice,
    readers: &dyn SourceReaders,
) -> Result<Vec<u8>, String> {
    let shape = stored.shape();
    match stored {
        Stored::Dense { tensor, parts, companion } => {
            if !parts.is_empty() || companion.is_some() {
                return Err("cannot axis-slice a stored tensor with appended parts or companion directly".into());
            }
            let encoding = match tensor.dtype {
                seismic::DType::F32 => Encoding::F32,
                seismic::DType::F16 => Encoding::F16,
                seismic::DType::BF16 => Encoding::BF16,
                other => return Err(format!("unsupported dense dtype {other:?} for axis slice")),
            };
            let len = usize::try_from(tensor.nbytes)
                .map_err(|_| "tensor exceeds host address range".to_owned())?;
            let raw = read_file_range(&tensor.source, tensor.offset, len, readers)?;
            slice_raw_bytes(&raw, shape, encoding, slice)
        }
        Stored::GgmlBlocks {
            source,
            offset,
            nbytes,
            encoding,
            grid,
            parts,
            ..
        } => {
            if !parts.is_empty() {
                return Err("cannot axis-slice a stored tensor with appended parts directly".into());
            }
            let len = usize::try_from(*nbytes).map_err(|_| "tensor exceeds host address range")?;
            let raw = read_file_range(source, *offset, len, readers)?;
            let sliced_codes = slice_raw_bytes(&raw, shape, *encoding, slice)?;
            if let Some(stored_grid) = grid {
                let grid_len = usize::try_from(stored_grid.nbytes)
                    .map_err(|_| "scale grid exceeds host address range".to_owned())?;
                let raw_grid = read_file_range(
                    &stored_grid.source,
                    stored_grid.offset,
                    grid_len,
                    readers,
                )?;
                let sliced_grid = slice_grid_bytes(&raw_grid, shape, stored_grid.grid, slice)?;
                let sliced_shape = slice.sliced_shape(shape)?;
                interleave_planar_matrices(&sliced_codes, &sliced_grid, &sliced_shape)
            } else {
                Ok(sliced_codes)
            }
        }
    }
}
