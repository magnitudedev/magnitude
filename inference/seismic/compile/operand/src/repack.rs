//! Single-owner 16-byte-aligned resident NVFP4 layout descriptor and repacker.
//!
//! Bridges canonical GGUF NVFP4 (`gguf_nvfp4`, 36-byte blocks: `[0..4)` UE4M3 scales,
//! `[4..36)` `SplitHalves { half_elems: 8 }` E2M1 nibbles) and 16-byte-aligned
//! resident split-plane formats (`nvfp4g16a4@mma16`, `nvfp4g16a4f@mma16`,
//! `nvfp4g16@mma16`, `nvfp4g16a4@rows16`, `nvfp4g16a4f@rows16`, `nvfp4g16@rows16`).
//!
//! All geometry derives directly from `seismic_lang::registry::PackedRowLayout`
//! (single source of truth) so `seismic-codegen` can emit 128-bit `ld.global.v4.u32`
//! streaming loads with zero format hardcoding.

use crate::format::{
    e2m1_to_f32, ue4m3_to_f32, BlockPlaneLayout, CodeSemantics, NibbleOrder, OperandFormat,
    ScaleLayout,
};
use crate::AlignmentInterval;
use seismic_lang::registry::{
    Layout, PackedRowLayout, RepresentationKind, RowPlaneContent, MMA_KBLOCK, MMA_STEP,
    MMA_TILE_ROWS,
};

/// Canonical GGUF NVFP4 block geometry: 64 E2M1 elements in 36 bytes
/// (`[0..4)` UE4M3 scales, `[4..36)` `SplitHalves { half_elems: 8 }` nibbles).
pub const GGUF_NVFP4_BLOCK_ELEMS: usize = 64;
pub const GGUF_NVFP4_BLOCK_BYTES: usize = 36;

/// Physical ordering of the 16-byte-aligned code plane in a resident `PackedRows` tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResidentCodeOrder {
    /// `rows16`: sequential 4-bit nibbles per row (`row * row_stride + code_offset + c / 2`).
    RowMajorSequential,
    /// `mma16` with `fp4_mma == true` (`nvfp4g16a4@mma16`, `nvfp4g16a4f@mma16`):
    /// 16-row tile in native SM120 `m16n8k64` B-fragment order
    /// (`[k_block][lane = 4*(r%8) + (c%32)/8][word = 2*(c/32) + r/8][nib = c%8]`),
    /// where each `(k_block, lane)` is a 16-byte-aligned `v4.u32` word.
    Mma16Fp4BFragment,
    /// `mma16` with `fp4_mma == false` (`nvfp4g16@mma16`):
    /// 16-row tile in W4A16 `m16n8k16` A-fragment order (`[k_block][lane][step][slot]`),
    /// where each `(k_block, lane)` is a 16-byte-aligned `v4.u32` word.
    Mma16W4A16Fragment,
}

/// Physical ordering of the contiguous/tiled scale plane in a resident `PackedRows` tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResidentScaleOrder {
    /// `rows16`: contiguous per row (`row * row_stride + scale_offset + k_block * 4 + sub`).
    RowMajorContiguous,
    /// `mma16` `TileFactors`: per 16-row tile, grouped by 256-column superblocks
    /// (`[sb][record_factor(r)][within_sb][sub]`, where `record_factor(r) = 2*(r%8) + r/8`).
    Mma16TileFactors { packets_per_sb: u32 },
}

/// Shape-independent (K-only) split-plane geometry for a resident `PackedRows` format.
///
/// Derived solely from `PackedRowLayout::geometry(k_elems)` so `seismic-codegen` can
/// emit 128-bit `ld.global.v4.u32` code loads and contiguous scale loads without
/// knowing `N` at compile time and without hardcoding format constants.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ResidentRowGeometry {
    pub tile_rows: u64,
    pub row_groups: u64,
    pub elems_per_block: u32,
    pub group_elems: u16,
    pub row_stride_bytes: u64,
    pub tile_stride_bytes: u64,
    pub code_plane_offset_in_row: u64,
    pub code_plane_offset_in_tile: u64,
    pub code_bytes_per_block: u32,
    pub code_bytes_per_row: u64,
    pub code_bytes_per_tile: u64,
    pub code_order: ResidentCodeOrder,
    pub code_semantics: CodeSemantics,
    pub scale_plane_offset_in_row: u64,
    pub scale_plane_offset_in_tile: u64,
    pub scale_bytes_per_block: u32,
    pub scale_bytes_per_row: u64,
    pub scale_bytes_per_tile: u64,
    pub scale_order: ResidentScaleOrder,
    pub scale_layout: ScaleLayout,
}

impl ResidentRowGeometry {
    /// Derive split-plane row/tile geometry from a resident NVFP4 `PackedRowLayout`.
    pub fn from_packed_rows(
        row_layout: &PackedRowLayout,
        planes: &BlockPlaneLayout,
        k_elems: u64,
    ) -> Result<Self, String> {
        if row_layout.planes.len() != 2 {
            return Err(format!(
                "resident split-plane geometry expects 2 planes (codes + scales), found {}",
                row_layout.planes.len()
            ));
        }
        let code_plane = &row_layout.planes[0];
        let scale_plane = &row_layout.planes[1];

        let code_order = match (&row_layout.layout, &code_plane.content) {
            (Layout::Rows16, RowPlaneContent::Codes { shift: 0, bits: 4 }) => {
                ResidentCodeOrder::RowMajorSequential
            }
            (Layout::Mma16, RowPlaneContent::Codes { shift: 0, bits: 4 }) if row_layout.fp4_mma => {
                ResidentCodeOrder::Mma16Fp4BFragment
            }
            (Layout::Mma16, RowPlaneContent::Codes { shift: 0, bits: 4 }) => {
                ResidentCodeOrder::Mma16W4A16Fragment
            }
            (layout, content) => {
                return Err(format!(
                    "unsupported resident code plane ({layout:?}, {content:?})"
                ));
            }
        };

        let scale_order = match (&row_layout.layout, &scale_plane.content) {
            (Layout::Rows16, RowPlaneContent::Groups { .. }) => {
                ResidentScaleOrder::RowMajorContiguous
            }
            (Layout::Mma16, RowPlaneContent::TileFactors { .. }) => {
                let packets_per_sb = 256 / row_layout.packet.group;
                ResidentScaleOrder::Mma16TileFactors { packets_per_sb }
            }
            (layout, content) => {
                return Err(format!(
                    "unsupported resident scale plane ({layout:?}, {content:?})"
                ));
            }
        };

        let geom = row_layout
            .geometry(k_elems)
            .ok_or_else(|| format!("row geometry overflow for k_elems={k_elems}"))?;
        let row_groups = row_layout
            .row_groups(k_elems)
            .ok_or_else(|| format!("row_groups overflow for k_elems={k_elems}"))?;
        let tile_rows = row_layout.tile_rows();
        let tile_stride_bytes = geom
            .stride
            .checked_mul(tile_rows)
            .ok_or_else(|| "tile_stride_bytes overflow".to_string())?;
        let code_plane_offset_in_row = geom.offsets[0];
        let scale_plane_offset_in_row = geom.offsets[1];
        let code_plane_offset_in_tile = code_plane_offset_in_row
            .checked_mul(tile_rows)
            .ok_or_else(|| "code_plane_offset_in_tile overflow".to_string())?;
        let scale_plane_offset_in_tile = scale_plane_offset_in_row
            .checked_mul(tile_rows)
            .ok_or_else(|| "scale_plane_offset_in_tile overflow".to_string())?;
        let code_bytes_per_row = geom.bytes_per_row[0];
        let scale_bytes_per_row = geom.bytes_per_row[1];
        let code_bytes_per_tile = code_bytes_per_row
            .checked_mul(tile_rows)
            .ok_or_else(|| "code_bytes_per_tile overflow".to_string())?;
        let scale_bytes_per_tile = scale_bytes_per_row
            .checked_mul(tile_rows)
            .ok_or_else(|| "scale_bytes_per_tile overflow".to_string())?;

        // Scale plane offsets are relative to the scale plane base (offset 0).
        let scale_layout = match planes.scale_layout {
            ScaleLayout::DirectUe4m3 { .. } => ScaleLayout::DirectUe4m3 { offset: 0 },
            ScaleLayout::DirectE8m0 { .. } => ScaleLayout::DirectE8m0 { offset: 0 },
            other => other,
        };

        Ok(Self {
            tile_rows,
            row_groups,
            elems_per_block: row_layout.packet.group,
            group_elems: planes.group_elems,
            row_stride_bytes: geom.stride,
            tile_stride_bytes,
            code_plane_offset_in_row,
            code_plane_offset_in_tile,
            code_bytes_per_block: code_plane.bytes_per_group,
            code_bytes_per_row,
            code_bytes_per_tile,
            code_order,
            code_semantics: planes.code_semantics,
            scale_plane_offset_in_row,
            scale_plane_offset_in_tile,
            scale_bytes_per_block: scale_plane.bytes_per_group,
            scale_bytes_per_row,
            scale_bytes_per_tile,
            scale_order,
            scale_layout,
        })
    }

    /// True iff the code plane satisfies 16-byte alignment invariants required for
    /// 128-bit `ld.global.v4.u32` streaming loads (`low_bits_offset % 16 == 0`,
    /// `code_bytes_per_block % 16 == 0`, and `tile_stride_bytes % 16 == 0`).
    pub const fn code_plane_is_16b_aligned(&self) -> bool {
        self.code_plane_offset_in_tile % 16 == 0
            && self.tile_stride_bytes % 16 == 0
            && self.code_bytes_per_block % 16 == 0
            && self.code_bytes_per_row % 16 == 0
    }

    /// Code-plane `BlockPlaneLayout` descriptor (relative to the code plane base),
    /// with `low_bits_offset == 0` (`% 16 == 0`) so `codegen` can derive 128-bit
    /// `v4.u32` load legality directly from the descriptor with zero hardcoding.
    pub const fn code_plane_descriptor(&self) -> BlockPlaneLayout {
        BlockPlaneLayout {
            low_bits_offset: 0,
            low_bits_width: 4,
            high_bits_offset: None,
            high_bits_width: 0,
            high_bits_order: NibbleOrder::Sequential,
            scale_offset: None,
            scale_bits: 8,
            min_offset: None,
            min_bits: 0,
            nibble_order: NibbleOrder::Sequential,
            group_elems: self.group_elems,
            code_semantics: self.code_semantics,
            scale_layout: self.scale_layout,
        }
    }

    /// Byte offset inside a tile of lane `lane`'s 16-byte (`v4.u32`) code packet
    /// for k-block `k_block` in `mma16` layouts (`lane < 32`, `k_block < row_groups`).
    pub const fn code_lane_byte_in_tile(&self, k_block: u64, lane: u64) -> Option<u64> {
        match self.code_order {
            ResidentCodeOrder::Mma16Fp4BFragment | ResidentCodeOrder::Mma16W4A16Fragment => {
                if k_block >= self.row_groups || lane >= 32 {
                    return None;
                }
                let Some(idx) = k_block.checked_mul(32) else {
                    return None;
                };
                let Some(slot) = idx.checked_add(lane) else {
                    return None;
                };
                let Some(rel) = slot.checked_mul(16) else {
                    return None;
                };
                self.code_plane_offset_in_tile.checked_add(rel)
            }
            ResidentCodeOrder::RowMajorSequential => None,
        }
    }

    /// Byte offset inside a tile of the UE4M3 scale byte for `(row_in_tile, k_block, sub_group)`.
    pub const fn scale_byte_in_tile(
        &self,
        row_in_tile: u64,
        k_block: u64,
        sub_group: u64,
    ) -> Option<u64> {
        let group_bytes = self.scale_bytes_per_block as u64;
        if row_in_tile >= self.tile_rows
            || k_block >= self.row_groups
            || sub_group >= group_bytes
        {
            return None;
        }
        match self.scale_order {
            ResidentScaleOrder::RowMajorContiguous => {
                let Some(row_off) = row_in_tile.checked_mul(self.scale_bytes_per_row) else {
                    return None;
                };
                let Some(kb_off) = k_block.checked_mul(group_bytes) else {
                    return None;
                };
                let Some(off) = self.scale_plane_offset_in_tile.checked_add(row_off) else {
                    return None;
                };
                let Some(off) = off.checked_add(kb_off) else {
                    return None;
                };
                off.checked_add(sub_group)
            }
            ResidentScaleOrder::Mma16TileFactors { packets_per_sb } => {
                let ppsb = packets_per_sb as u64;
                let sb = k_block / ppsb;
                let within_sb = k_block % ppsb;
                let rem = self.row_groups - sb * ppsb;
                let sb_packets = if ppsb < rem { ppsb } else { rem };
                let Some(sb_row_bytes) = sb_packets.checked_mul(group_bytes) else {
                    return None;
                };
                let factor_row = PackedRowLayout::record_factor(row_in_tile);
                let Some(sb_group_bytes) = ppsb.checked_mul(group_bytes) else {
                    return None;
                };
                let Some(sb_stride) = sb_group_bytes.checked_mul(MMA_TILE_ROWS) else {
                    return None;
                };
                let Some(sb_off) = sb.checked_mul(sb_stride) else {
                    return None;
                };
                let Some(row_off) = factor_row.checked_mul(sb_row_bytes) else {
                    return None;
                };
                let Some(within_off) = within_sb.checked_mul(group_bytes) else {
                    return None;
                };
                let Some(r0) = sb_off.checked_add(row_off) else {
                    return None;
                };
                let Some(r1) = r0.checked_add(within_off) else {
                    return None;
                };
                let Some(rel) = r1.checked_add(sub_group) else {
                    return None;
                };
                self.scale_plane_offset_in_tile.checked_add(rel)
            }
        }
    }
}

/// Complete tensor-level resident split-plane layout descriptor for a `PackedRows` tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ResidentPlaneLayout {
    row: ResidentRowGeometry,
    rows: u64,
    cols: u64,
    batch_rows: u64,
    stored_rows: u64,
    total_bytes: u64,
}

impl ResidentPlaneLayout {
    /// Derive the complete resident layout for `format` at `extents` (`[..., N, K]`).
    pub fn from_format(format: &OperandFormat, extents: &[u64]) -> Result<Self, String> {
        let RepresentationKind::PackedRows(row_layout) = format.kind() else {
            return Err(format!(
                "format '{}' is not a PackedRows resident layout",
                format.name()
            ));
        };
        let planes = format.planes().ok_or_else(|| {
            format!(
                "format '{}' has no BlockPlaneLayout descriptor",
                format.name()
            )
        })?;
        let (&cols, leading) = extents
            .split_last()
            .ok_or_else(|| format!("format '{}': extents must be non-empty", format.name()))?;
        let rows = leading
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| format!("format '{}': row count overflow", format.name()))?;
        let batch_rows = leading.last().copied().unwrap_or(1);

        let total_bytes = row_layout.bytes(extents).ok_or_else(|| {
            format!(
                "format '{}': invalid extents {extents:?} for PackedRowLayout",
                format.name()
            )
        })?;
        let row = ResidentRowGeometry::from_packed_rows(row_layout, planes, cols)?;
        let stored_rows = if row.tile_rows > 1 {
            let batches = if batch_rows == 0 {
                0
            } else {
                rows / batch_rows
            };
            let padded_batch = batch_rows
                .checked_next_multiple_of(row.tile_rows)
                .ok_or_else(|| "stored_rows overflow".to_string())?;
            batches
                .checked_mul(padded_batch)
                .ok_or_else(|| "stored_rows overflow".to_string())?
        } else {
            rows
        };

        Ok(Self {
            row,
            rows,
            cols,
            batch_rows,
            stored_rows,
            total_bytes,
        })
    }

    pub const fn row(&self) -> &ResidentRowGeometry {
        &self.row
    }
    pub const fn rows(&self) -> u64 {
        self.rows
    }
    pub const fn cols(&self) -> u64 {
        self.cols
    }
    pub const fn stored_rows(&self) -> u64 {
        self.stored_rows
    }
    pub const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }
    pub const fn tile_count(&self) -> u64 {
        if self.row.tile_rows == 0 {
            0
        } else {
            self.stored_rows / self.row.tile_rows
        }
    }

    /// Map a logical row `0..rows` to its physical stored row `0..stored_rows`
    /// (matching `PackedRowLayout::stored_row` for arbitrary rank `[..., N, K]`).
    pub const fn stored_row(&self, logical_row: u64) -> Option<u64> {
        if logical_row >= self.rows {
            return None;
        }
        if self.row.tile_rows <= 1 {
            return Some(logical_row);
        }
        let tile = self.row.tile_rows;
        let batch = logical_row / self.batch_rows;
        let within = logical_row % self.batch_rows;
        let padded_batch = self.batch_rows.div_ceil(tile) * tile;
        Some(batch * padded_batch + within)
    }

    /// Base byte offset of tile `tile_idx` (`0..tile_count()`).
    pub const fn tile_base_byte(&self, tile_idx: u64) -> Option<u64> {
        if tile_idx >= self.tile_count() {
            return None;
        }
        tile_idx.checked_mul(self.row.tile_stride_bytes)
    }

    /// `u64`-checked [`AlignmentInterval`] covering the code plane of tile `tile_idx`.
    /// For every non-empty resident NVFP4 layout, `max_safe_load_bytes()` is `Some(16)`.
    pub const fn code_plane_interval(&self, tile_idx: u64) -> Option<AlignmentInterval> {
        let Some(tile_base) = self.tile_base_byte(tile_idx) else {
            return None;
        };
        let Some(min_byte) = tile_base.checked_add(self.row.code_plane_offset_in_tile) else {
            return None;
        };
        let Some(max_byte_exclusive) = min_byte.checked_add(self.row.code_bytes_per_tile) else {
            return None;
        };
        Some(AlignmentInterval {
            base_align: 16,
            stride_gcd: 16,
            min_byte,
            max_byte_exclusive: Some(max_byte_exclusive),
            alloc_bytes: Some(self.total_bytes),
        })
    }

    /// `u64`-checked [`AlignmentInterval`] covering the scale plane of tile `tile_idx`.
    pub const fn scale_plane_interval(&self, tile_idx: u64) -> Option<AlignmentInterval> {
        let Some(tile_base) = self.tile_base_byte(tile_idx) else {
            return None;
        };
        let Some(min_byte) = tile_base.checked_add(self.row.scale_plane_offset_in_tile) else {
            return None;
        };
        let Some(max_byte_exclusive) = min_byte.checked_add(self.row.scale_bytes_per_tile) else {
            return None;
        };
        Some(AlignmentInterval {
            base_align: 16,
            stride_gcd: self.row.scale_bytes_per_block as u64,
            min_byte,
            max_byte_exclusive: Some(max_byte_exclusive),
            alloc_bytes: Some(self.total_bytes),
        })
    }

    /// True iff the code plane is proven safe for 128-bit `ld.global.v4.u32` streaming
    /// loads across every tile (including the final tile against the allocation end).
    pub fn supports_v4_u32_code_loads(&self) -> bool {
        if !self.row.code_plane_is_16b_aligned() || self.tile_count() == 0 {
            return false;
        }
        let first_ok = self
            .code_plane_interval(0)
            .and_then(|iv| iv.max_safe_load_bytes())
            == Some(16);
        let last_ok = self
            .code_plane_interval(self.tile_count() - 1)
            .and_then(|iv| iv.max_safe_load_bytes())
            == Some(16);
        first_ok && last_ok
    }

    /// Exact 16-byte-aligned byte offset of `(tile_idx, k_block, lane)`'s `v4.u32`
    /// code packet in `mma16` layouts.
    pub const fn code_lane_byte_offset(
        &self,
        tile_idx: u64,
        k_block: u64,
        lane: u64,
    ) -> Option<u64> {
        let Some(tile_base) = self.tile_base_byte(tile_idx) else {
            return None;
        };
        let Some(in_tile) = self.row.code_lane_byte_in_tile(k_block, lane) else {
            return None;
        };
        tile_base.checked_add(in_tile)
    }

    /// Exact byte offset of the UE4M3 scale byte for `(logical_row, k_block, sub_group)`.
    pub const fn scale_byte_offset(
        &self,
        logical_row: u64,
        k_block: u64,
        sub_group: u64,
    ) -> Option<u64> {
        let Some(srow) = self.stored_row(logical_row) else {
            return None;
        };
        let tile_idx = srow / self.row.tile_rows;
        let r_in_tile = srow % self.row.tile_rows;
        let Some(tile_base) = self.tile_base_byte(tile_idx) else {
            return None;
        };
        let Some(in_tile) = self.row.scale_byte_in_tile(r_in_tile, k_block, sub_group) else {
            return None;
        };
        tile_base.checked_add(in_tile)
    }
}

/// Canonicalize an E2M1 4-bit nibble by mapping `-0.0` (`0x8`) -> `+0.0` (`0x0`),
/// matching `seismic-lang::registry`'s `gguf_nvfp4` -> `nvfp4g16*` conversion
/// (`RepackTable::E2m1PositiveZero`).
#[inline]
fn canonicalize_e2m1_nibble(nib: u8) -> u8 {
    let n = nib & 0x0F;
    if n == 0x08 { 0x00 } else { n }
}

/// Unzip 32 bytes of GGUF NVFP4 `SplitHalves { half_elems: 8 }` E2M1 nibbles
/// into 32 bytes of `Sequential` E2M1 nibbles, canonicalizing `-0.0` (`0x8`) -> `+0.0` (`0x0`).
#[inline]
fn unzip_gguf_nvfp4_codes(gguf_codes: &[u8], dst_codes: &mut [u8]) {
    for grp in 0..4usize {
        let src = &gguf_codes[grp * 8..grp * 8 + 8];
        let dst = &mut dst_codes[grp * 8..grp * 8 + 8];
        for k in 0..4usize {
            let b0 = src[2 * k];
            let b1 = src[2 * k + 1];
            // First 8 elements of group (low nibbles of src[0..8]):
            dst[k] = canonicalize_e2m1_nibble(b0) | (canonicalize_e2m1_nibble(b1) << 4);
            // Second 8 elements of group (high nibbles of src[0..8]):
            dst[4 + k] =
                canonicalize_e2m1_nibble(b0 >> 4) | (canonicalize_e2m1_nibble(b1 >> 4) << 4);
        }
    }
}

/// Convert one canonical GGUF NVFP4 36-byte block (`[0..4)` UE4M3 scales,
/// `[4..36)` `SplitHalves { half_elems: 8 }` E2M1 nibbles) into one resident
/// `nvfp4g16a4` 36-byte packet (`[0..32)` `Sequential` E2M1 nibbles, `[32..36)` UE4M3 scales).
#[inline]
pub fn repack_gguf_nvfp4_block_to_packet(
    gguf_block: &[u8; GGUF_NVFP4_BLOCK_BYTES],
    resident_packet: &mut [u8; GGUF_NVFP4_BLOCK_BYTES],
) {
    unzip_gguf_nvfp4_codes(&gguf_block[4..36], &mut resident_packet[0..32]);
    resident_packet[32..36].copy_from_slice(&gguf_block[0..4]);
}

/// Exact inverse of [`repack_gguf_nvfp4_block_to_packet`]: convert one resident
/// `nvfp4g16a4` 36-byte packet (`[0..32)` `Sequential` nibbles, `[32..36)` UE4M3 scales)
/// into one canonical GGUF NVFP4 36-byte block (`[0..4)` UE4M3 scales, `[4..36)` `SplitHalves(8)`).
#[inline]
pub fn repack_packet_to_gguf_nvfp4_block(
    resident_packet: &[u8; GGUF_NVFP4_BLOCK_BYTES],
    gguf_block: &mut [u8; GGUF_NVFP4_BLOCK_BYTES],
) {
    gguf_block[0..4].copy_from_slice(&resident_packet[32..36]);
    for grp in 0..4usize {
        let src = &resident_packet[grp * 8..grp * 8 + 8];
        let dst = &mut gguf_block[4 + grp * 8..4 + grp * 8 + 8];
        for k in 0..4usize {
            let lo_pair = src[k];
            let hi_pair = src[4 + k];
            dst[2 * k] = (lo_pair & 0x0F) | ((hi_pair & 0x0F) << 4);
            dst[2 * k + 1] = (lo_pair >> 4) | (hi_pair & 0xF0);
        }
    }
}

/// Repack canonical GGUF NVFP4 tensor bytes (`[rows, row_groups, 36]`) directly into
/// a caller-owned buffer in `dst_format`'s 16-byte-aligned resident split-plane layout
/// (zero intermediate allocations).
///
/// Strictly slices `gguf_src` and `dst` to their exact required byte lengths so no read
/// or write can ever cross past buffer boundaries (verified with `PROT_NONE` guard pages).
pub fn repack_gguf_nvfp4_into(
    dst_format: &OperandFormat,
    extents: &[u64],
    gguf_src: &[u8],
    dst: &mut [u8],
) -> Result<ResidentPlaneLayout, String> {
    let layout = ResidentPlaneLayout::from_format(dst_format, extents)?;
    if layout.row.code_semantics != CodeSemantics::FloatE2M1
        || layout.row.elems_per_block != GGUF_NVFP4_BLOCK_ELEMS as u32
        || layout.row.code_bytes_per_block != 32
        || layout.row.scale_bytes_per_block != 4
    {
        return Err(format!(
            "format '{}' is not a resident NVFP4 split-plane layout",
            dst_format.name()
        ));
    }

    let need_src = usize::try_from(
        layout
            .rows
            .checked_mul(layout.row.row_groups)
            .and_then(|n| n.checked_mul(GGUF_NVFP4_BLOCK_BYTES as u64))
            .ok_or_else(|| "gguf_nvfp4 source byte size overflow".to_string())?,
    )
    .map_err(|_| "gguf_nvfp4 source byte size exceeds usize".to_string())?;
    let need_dst = usize::try_from(layout.total_bytes)
        .map_err(|_| "resident destination byte size exceeds usize".to_string())?;

    if gguf_src.len() < need_src {
        return Err(format!(
            "short gguf_nvfp4 source for '{}': need {need_src} bytes, got {}",
            dst_format.name(),
            gguf_src.len()
        ));
    }
    if dst.len() < need_dst {
        return Err(format!(
            "short resident destination for '{}': need {need_dst} bytes, got {}",
            dst_format.name(),
            dst.len()
        ));
    }

    let src = &gguf_src[..need_src];
    let out = &mut dst[..need_dst];
    // Zero destination so padding rows (N % 16 != 0) and alignment gaps are deterministic 0x00.
    out.fill(0);

    if need_dst == 0 || need_src == 0 {
        return Ok(layout);
    }

    let row_groups = layout.row.row_groups as usize;
    let tile_rows = layout.row.tile_rows as usize;
    let tile_stride = layout.row.tile_stride_bytes as usize;
    let code_off_in_tile = layout.row.code_plane_offset_in_tile as usize;

    for logical_row in 0..layout.rows {
        let srow = layout
            .stored_row(logical_row)
            .expect("logical_row < layout.rows");
        let tile_idx = (srow as usize) / tile_rows;
        let r = (srow as usize) % tile_rows;
        let tile_base = tile_idx * tile_stride;
        let code_tile_base = tile_base + code_off_in_tile;
        let row_src_base = (logical_row as usize) * row_groups * GGUF_NVFP4_BLOCK_BYTES;

        for kb in 0..row_groups {
            let gblk = &src[row_src_base + kb * GGUF_NVFP4_BLOCK_BYTES
                ..row_src_base + (kb + 1) * GGUF_NVFP4_BLOCK_BYTES];

            // 1. Write 4 UE4M3 scale bytes into the scale plane.
            let scale_off = layout
                .scale_byte_offset(logical_row, kb as u64, 0)
                .expect("scale_byte_offset in bounds") as usize;
            out[scale_off..scale_off + 4].copy_from_slice(&gblk[0..4]);

            // 2. Write 32B (64 E2M1 nibbles) into the 16-byte-aligned code plane.
            match layout.row.code_order {
                ResidentCodeOrder::RowMajorSequential => {
                    let dst_off =
                        code_tile_base + r * (layout.row.code_bytes_per_row as usize) + kb * 32;
                    unzip_gguf_nvfp4_codes(&gblk[4..36], &mut out[dst_off..dst_off + 32]);
                }
                ResidentCodeOrder::Mma16Fp4BFragment => {
                    // Direct SM120 m16n8k64 B-fragment placement:
                    // lane = 4*(r%8) + (c%32)/8, word = 2*(c/32) + r/8, nib = c%8.
                    // Each GGUF group `grp` holds two 8-nibble halves (`t = (grp%2)*2` and `+1`)
                    // that map straight to two 4-byte words with zero bit-looping.
                    let g_row = r % 8;
                    let h_row = r / 8;
                    for grp in 0..4usize {
                        let s = &gblk[4 + grp * 8..4 + grp * 8 + 8];
                        let half = grp / 2;
                        let t_lo = (grp % 2) * 2;
                        let t_hi = t_lo + 1;
                        let word = 2 * half + h_row;

                        let lane_lo = 4 * g_row + t_lo;
                        let lane_hi = 4 * g_row + t_hi;
                        let dst_lo = code_tile_base + (kb * 32 + lane_lo) * 16 + word * 4;
                        let dst_hi = code_tile_base + (kb * 32 + lane_hi) * 16 + word * 4;

                        for k in 0..4usize {
                            let b0 = s[2 * k];
                            let b1 = s[2 * k + 1];
                            out[dst_lo + k] = canonicalize_e2m1_nibble(b0)
                                | (canonicalize_e2m1_nibble(b1) << 4);
                            out[dst_hi + k] = canonicalize_e2m1_nibble(b0 >> 4)
                                | (canonicalize_e2m1_nibble(b1 >> 4) << 4);
                        }
                    }
                }
                ResidentCodeOrder::Mma16W4A16Fragment => {
                    // W4A16 m16n8k16 A-fragment placement:
                    // step = c/16, k = c%16, lane = 4*(r%8) + (k%8)/2, slot = (k/8)*2 + r/8 + 4*(k%2).
                    let g_row = r % 8;
                    let h_row = r / 8;
                    for grp in 0..4usize {
                        let s = &gblk[4 + grp * 8..4 + grp * 8 + 8];
                        let step = grp; // group size 16 == MMA_STEP
                        for j in 0..8usize {
                            let byte = s[j];
                            let nibs = [
                                (j, canonicalize_e2m1_nibble(byte)),
                                (8 + j, canonicalize_e2m1_nibble(byte >> 4)),
                            ];
                            for (k_in_step, nib) in nibs {
                                let lane = 4 * g_row + (k_in_step % 8) / 2;
                                let slot = (k_in_step / 8) * 2 + h_row + 4 * (k_in_step % 2);
                                let byte_off = code_tile_base
                                    + (kb * 32 + lane) * 16
                                    + step * 4
                                    + (slot / 2);
                                out[byte_off] |= nib << ((slot % 2) * 4);
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(layout)
}

/// Allocating wrapper around [`repack_gguf_nvfp4_into`].
pub fn repack_gguf_nvfp4(
    dst_format: &OperandFormat,
    extents: &[u64],
    gguf_src: &[u8],
) -> Result<(Vec<u8>, ResidentPlaneLayout), String> {
    let layout = ResidentPlaneLayout::from_format(dst_format, extents)?;
    let need_dst = usize::try_from(layout.total_bytes)
        .map_err(|_| "resident destination byte size exceeds usize".to_string())?;
    let mut dst = vec![0u8; need_dst];
    let verified = repack_gguf_nvfp4_into(dst_format, extents, gguf_src, &mut dst)?;
    Ok((dst, verified))
}

/// Direct plane-driven decoder for resident NVFP4 split-plane tensors (`rows16` and `mma16`).
///
/// Reads directly from the 16-byte-aligned code plane and scale plane without allocating
/// any intermediate packet buffer, strictly sliced to `layout.total_bytes`.
pub fn decode_resident_nvfp4(
    layout: &ResidentPlaneLayout,
    stored_bytes: &[u8],
    out: &mut [f32],
) -> Result<(), String> {
    if layout.row.code_semantics != CodeSemantics::FloatE2M1
        || !matches!(layout.row.scale_layout, ScaleLayout::DirectUe4m3 { .. })
        || layout.row.elems_per_block != GGUF_NVFP4_BLOCK_ELEMS as u32
    {
        return Err("decode_resident_nvfp4 requires a FloatE2M1+DirectUe4m3 64-elem resident layout".to_string());
    }
    let need_bytes = usize::try_from(layout.total_bytes)
        .map_err(|_| "resident byte count exceeds usize".to_string())?;
    let total_elems = usize::try_from(
        layout
            .rows
            .checked_mul(layout.cols)
            .ok_or_else(|| "resident element count overflow".to_string())?,
    )
    .map_err(|_| "resident element count exceeds usize".to_string())?;

    if stored_bytes.len() < need_bytes {
        return Err(format!(
            "short resident buffer: need {need_bytes} bytes, got {}",
            stored_bytes.len()
        ));
    }
    if out.len() < total_elems {
        return Err(format!(
            "short f32 output buffer: need {total_elems} elems, got {}",
            out.len()
        ));
    }
    if total_elems == 0 {
        return Ok(());
    }

    let bytes = &stored_bytes[..need_bytes];
    let cols = layout.cols as usize;
    let row_groups = layout.row.row_groups as usize;
    let tile_rows = layout.row.tile_rows as usize;
    let tile_stride = layout.row.tile_stride_bytes as usize;
    let code_off_in_tile = layout.row.code_plane_offset_in_tile as usize;

    for logical_row in 0..layout.rows {
        let srow = layout
            .stored_row(logical_row)
            .expect("logical_row < layout.rows");
        let tile_idx = (srow as usize) / tile_rows;
        let r = (srow as usize) % tile_rows;
        let code_tile_base = tile_idx * tile_stride + code_off_in_tile;
        let out_row_base = (logical_row as usize) * cols;

        for kb in 0..row_groups {
            let scale_off = layout
                .scale_byte_offset(logical_row, kb as u64, 0)
                .expect("scale_byte_offset in bounds") as usize;
            let scales = [
                ue4m3_to_f32(bytes[scale_off]),
                ue4m3_to_f32(bytes[scale_off + 1]),
                ue4m3_to_f32(bytes[scale_off + 2]),
                ue4m3_to_f32(bytes[scale_off + 3]),
            ];
            let col_start = kb * (MMA_KBLOCK as usize);
            let count = (cols - col_start).min(MMA_KBLOCK as usize);

            match layout.row.code_order {
                ResidentCodeOrder::RowMajorSequential => {
                    let base =
                        code_tile_base + r * (layout.row.code_bytes_per_row as usize) + kb * 32;
                    for c in 0..count {
                        let nib = (bytes[base + (c >> 1)] >> ((c & 1) * 4)) & 0x0F;
                        let q = e2m1_to_f32(nib);
                        out[out_row_base + col_start + c] = scales[c >> 4] * q;
                    }
                }
                ResidentCodeOrder::Mma16Fp4BFragment => {
                    let g_row = r % 8;
                    let h_row = r / 8;
                    for c in 0..count {
                        let lane = 4 * g_row + (c % 32) / 8;
                        let word = 2 * (c / 32) + h_row;
                        let nib_idx = c % 8;
                        let byte_off = code_tile_base
                            + (kb * 32 + lane) * 16
                            + word * 4
                            + (nib_idx / 2);
                        let nib = (bytes[byte_off] >> ((nib_idx & 1) * 4)) & 0x0F;
                        let q = e2m1_to_f32(nib);
                        out[out_row_base + col_start + c] = scales[c >> 4] * q;
                    }
                }
                ResidentCodeOrder::Mma16W4A16Fragment => {
                    let g_row = r % 8;
                    let h_row = r / 8;
                    let step_elems = MMA_STEP as usize;
                    for c in 0..count {
                        let step = c / step_elems;
                        let k_in_step = c % step_elems;
                        let lane = 4 * g_row + (k_in_step % 8) / 2;
                        let slot = (k_in_step / 8) * 2 + h_row + 4 * (k_in_step % 2);
                        let byte_off =
                            code_tile_base + (kb * 32 + lane) * 16 + step * 4 + (slot / 2);
                        let nib = (bytes[byte_off] >> ((slot & 1) * 4)) & 0x0F;
                        let q = e2m1_to_f32(nib);
                        out[out_row_base + col_start + c] = scales[c >> 4] * q;
                    }
                }
            }
        }
    }

    Ok(())
}

/// Verify `BindRequirement::NvFp4ScaleBit7Clear` on a resident NVFP4 split-plane buffer.
///
/// Fails closed with the first violating `(row, k_block, sub_group, byte)` if any logical
/// UE4M3 scale byte has bit 7 set (`0x80..=0xFF`), which is illegal for PTX `scale_vec::4X`.
pub fn verify_resident_nvfp4_scales_bit7_clear(
    layout: &ResidentPlaneLayout,
    stored_bytes: &[u8],
) -> Result<(), String> {
    let need_bytes = usize::try_from(layout.total_bytes)
        .map_err(|_| "resident byte count exceeds usize".to_string())?;
    if stored_bytes.len() < need_bytes {
        return Err(format!(
            "short resident buffer: need {need_bytes} bytes, got {}",
            stored_bytes.len()
        ));
    }
    check_resident_scales(layout, |offset| Ok(stored_bytes[offset as usize]))
}

fn check_resident_scales(
    layout: &ResidentPlaneLayout,
    mut read: impl FnMut(u64) -> Result<u8, String>,
) -> Result<(), String> {
    for row in 0..layout.rows {
        for kb in 0..layout.row.row_groups {
            for sub in 0..u64::from(layout.row.scale_bytes_per_block) {
                let byte = read(layout.scale_byte_offset(row, kb, sub).expect("logical UE4M3 scale"))?;
                if byte & 0x80 != 0 {
                    return Err(format!(
                        "NVFP4 UE4M3 scale bit 7 set at row={row}, k_block={kb}, sub={sub}: {byte:#04x}"
                    ));
                }
            }
        }
    }
    Ok(())
}

impl OperandFormat {
    /// Inspect only scale addresses for the actual stored representation.
    /// The reader can cache bounded windows of the allocation independently
    /// of row padding, scale swizzles and packet offsets.
    pub fn verify_nvfp4_scales(
        &self,
        extents: &[u64],
        byte_len: u64,
        mut read: impl FnMut(u64) -> Result<u8, String>,
    ) -> Result<(), String> {
        self.block_scale_mma_requirements(crate::recipe::MatrixElem::NvFp4)
            .ok_or_else(|| format!("{} is not native NVFP4", self.name()))?;
        if matches!(self.kind(), RepresentationKind::PackedRows(_)) {
            let layout = ResidentPlaneLayout::from_format(self, extents)?;
            if layout.total_bytes() != byte_len {
                return Err("resident NVFP4 view length mismatch".into());
            }
            return check_resident_scales(&layout, read);
        }

        let planes = self.planes().expect("native NVFP4 planes");
        let crate::format::ScaleLayout::DirectUe4m3 { offset } = planes.scale_layout else {
            unreachable!("native NVFP4 has UE4M3 scales")
        };
        let block = u64::from(self.bytes_per_block());
        let k = u64::from(self.elems_per_block());
        let groups = k / u64::from(planes.group_elems);
        let (&width, rows) = extents.split_last().ok_or("missing NVFP4 width")?;
        let count = rows.iter().try_fold(width.div_ceil(k), |n, &r| n.checked_mul(r))
            .ok_or("NVFP4 block count overflow")?;
        if count.checked_mul(block) != Some(byte_len) || u64::from(offset) + groups > block {
            return Err("external NVFP4 view length mismatch".into());
        }
        for packet in 0..count {
            for sub in 0..groups {
                let byte = read(packet * block + u64::from(offset) + sub)?;
                if byte & 0x80 != 0 {
                    return Err(format!(
                        "NVFP4 UE4M3 scale bit 7 set at packet={packet}, sub={sub}: {byte:#04x}"
                    ));
                }
            }
        }
        Ok(())
    }
}
