//! Weight elements a CPU weight operand can be bound to, their row
//! geometry, and the bodies of their components.
//!
//! A weight row of `k` logical values is read in packets of 32 consecutive
//! values. Dense rows (`f32`, `bf16`, `f16`) hold the values contiguously; a
//! partial final packet decodes its missing values as zero. Packed rows are
//! the registry's row layouts (the CPU's `rows16` and `rows8`, and the
//! devices' `rows32` and `mma16`, read where they lie, [`Placement`]) with
//! the registry's geometry ([`RowGeometry::of`]), decoded by the components
//! the registry's
//! decode axes name (`registry::decode_axes`, instantiated by build.rs): a
//! code component ([`Planes`], [`Grid`]) gives a packet's exact integer
//! values, and a coefficient component ([`Direct`], [`Hier`]) the scale (and
//! bias) of each of its coefficient groups. A value is `scale * value + bias`
//! (fused) or `scale * value`, rounded once to `f32` as the registry's
//! decode recipe rounds it.
//!
//! The dot bodies accumulate `w[i] * x[i]` (fused) into lane `i % LANES` in
//! index order and combine the lanes in the fixed tree of `reduce`, so a
//! result depends only on the values, never on the tier or the row block.
//! The quantized dot bodies sum exact integer products and combine them in
//! `f32` in the fixed order of their coefficient component, so they too
//! depend only on the values: the instructions forming the integer sums are
//! free to differ by tier.

use crate::element::{bf16_to_f32, f16_to_f32, Dense};
use crate::isa::Isa;
use crate::quant::{Q8Block, Q8Tile, Q8_BLOCK};
use crate::reduce::{combine, LANES};
use magnitude_ggml::tables;
use seismic_lang::registry::{
    self, GridSigns, Layout, LocalBias, MinimumSign, RepresentationInfo, RepresentationKind,
    RowPlaneContent, RowPlaneRole,
};
use std::marker::PhantomData;

mod tile;

/// Values of one packet.
pub const PACKET: usize = 32;

/// How a row layout places its tile's rows (`registry::Layout`), as the
/// components address them (`PackedRowLayout::code_bit`, `share_byte`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placement {
    /// Dense rows and `rows16`: each row's planes within the row, a
    /// storage group's share of a plane its bytes together.
    Rows,
    /// `rows8`: a tile's plane a span per storage group, a code plane's in
    /// panel order, a group plane's record by record, a grid plane's its
    /// rows' shares in turn (`registry::Layout::Rows8`).
    Rows8,
    /// `rows32`: a tile's planes one after another, a group plane its rows'
    /// shares row by row, a code plane each packet's 32 columns of its rows
    /// together (`[packet][row][packet bytes]`).
    Rows32,
    /// `mma16`: tile-contiguous planes (`tile_base + offset * 16`), with code
    /// planes laid out by GEMV lanes (`[k-block][lane 4g + t][4 steps]`) or
    /// grid rows (`[k-block][row]`), and one `TileFactors` plane packing
    /// `scales` (`scales_bytes`) followed by `supers` in
    /// `[sb][record_factor(r)][scales || supers]` order.
    Mma16 { scales_bytes: usize },
    /// `mma16` of a grid representation packed as superblock records: its one
    /// `records` plane, a tile's bytes whole (`PackedRowLayout::record_byte`),
    /// each storage group's `entries` bytes of its rows' grid entries in GEMV
    /// lane order, then every group's factors (`scales_bytes` of local scales,
    /// when not carried, followed by the super factor).
    Records {
        entries: usize,
        scales_bytes: usize,
        group: u32,
        entry_bits: u32,
    },
}

impl Placement {
    /// Rows of one tile.
    pub const fn tile(self) -> usize {
        match self {
            Self::Rows => 1,
            Self::Rows8 => 8,
            Self::Rows32 => 32,
            Self::Mma16 { .. } | Self::Records { .. } => 16,
        }
    }

    /// Rows of the dot block a projection takes at a time
    /// (`components::ROW_BLOCKS`): an `mma16` tile, whose rows `g` and
    /// `g + 8` share their code bytes (read once for both); eight rows of
    /// every other layout, whose rows share none (a rows8 tile's eight are
    /// its dot block too).
    pub const fn row_block(self) -> usize {
        match self {
            Self::Mma16 { .. } | Self::Records { .. } => 16,
            Self::Rows | Self::Rows8 | Self::Rows32 => 8,
        }
    }
}

/// The stack alignment every frame has (the x86-64 and AArch64 ABIs').
const STACK_ALIGNMENT: usize = 16;

/// A packet buffer the vector bodies store and reload whole, starting on a
/// `VECTOR`-byte boundary (their tier's widest vector, `Tier::vector_bytes`):
/// wherever a caller's frame puts it, no vector access straddles a cache
/// line, which stalls store-to-load forwarding. Its `LENGTH` values
/// (`VECTOR`'s room, a parameter of its own because stable array lengths
/// take no expression of one) keep only the ABI's stack alignment, with
/// room to start at the next vector boundary, so no frame is realigned
/// (which would cost the body its frame-pointer register).
#[derive(Clone, Copy)]
#[repr(C, align(16))]
pub struct PacketBuffer<const VECTOR: usize, const LENGTH: usize>([f32; LENGTH]);

impl<const VECTOR: usize, const LENGTH: usize> PacketBuffer<VECTOR, LENGTH> {
    const ZERO: Self = {
        assert!(
            std::mem::align_of::<Self>() == STACK_ALIGNMENT
                && LENGTH == PACKET + (VECTOR - STACK_ALIGNMENT) / 4,
            "a packet buffer holds a packet from its first vector boundary"
        );
        Self([0.0; LENGTH])
    };

    /// The packet, from the first vector boundary of the storage.
    #[inline(always)]
    fn packet(&mut self) -> &mut [f32; PACKET] {
        let skip = if VECTOR == STACK_ALIGNMENT {
            0
        } else {
            self.0.as_ptr().align_offset(VECTOR)
        };
        (&mut self.0[skip..skip + PACKET])
            .try_into()
            .expect("a packet")
    }
}

/// A tier as the bodies take it: its token type (`isa::Isa`), whose
/// quantized-dot mode and packet buffer they compile for.
pub trait Vectors: Isa {
    /// The tier's packet buffer.
    type Buffer: Copy;
    const ZERO: Self::Buffer;
    /// The packet of `buffer`.
    fn packet(buffer: &mut Self::Buffer) -> &mut [f32; PACKET];
}

/// `Vectors` for every tier token of this architecture, one per tier of
/// `seismic_cpu_tiers::tiers!`.
macro_rules! vectors {
    ($($token:ident $name:ident $arch:tt [$($feature:tt),*];)*) => {$(
        #[cfg(target_arch = $arch)]
        impl Vectors for crate::isa::$token {
            type Buffer = PacketBuffer<
                { <crate::isa::$token as Isa>::TIER.vector_bytes() },
                { PACKET + (<crate::isa::$token as Isa>::TIER.vector_bytes() - STACK_ALIGNMENT) / 4 },
            >;
            const ZERO: Self::Buffer = PacketBuffer::ZERO;

            #[inline(always)]
            fn packet(buffer: &mut Self::Buffer) -> &mut [f32; PACKET] {
                buffer.packet()
            }
        }
    )*};
}

seismic_cpu_tiers::tiers!(vectors);

/// Byte geometry of the rows of one weight operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowGeometry {
    /// Bytes between the starts of adjacent rows.
    pub stride: usize,
    /// Per plane role (`RowPlaneRole::ALL` order), its offset within a row
    /// and its bytes per storage group; zero for a role the element lacks.
    pub offsets: [usize; 4],
    pub groups: [usize; 4],
    /// Per plane role, its payload bytes of one row (`bytes_per_row`).
    pub row_bytes: [usize; 4],
    /// Packets (of 32 values) of one storage group.
    pub group_packets: usize,
    /// Storage groups of every row before the operand's first value (a
    /// window of its columns, `Weights::columns`).
    pub first_group: usize,
    pub placement: Placement,
    /// Whether the code plane holds grid entries (`RowPlaneContent::Grids`).
    pub grids: bool,
    /// Whether `mma16` code planes use native SM120 `m16n8k64` B-fragment order
    /// (`PackedRowLayout::fp4_mma`).
    pub fp4_mma: bool,
    /// Row addressing of the bound tensor. Zero base is used for unbound geometry.
    pub base: usize,
    pub matrix_rows: usize,
    /// Per code role of an `mma16` layout, the bytes of one unit of a tile's
    /// contiguous code plane (`Mma16Plane`).
    pub mma16_units: [usize; 2],
}

impl RowGeometry {
    /// The geometry of rows of `k` values of weight element `element` (dense,
    /// or packed in any row layout);
    /// `dense_stride` is the bound tensor's row stride in bytes, which only
    /// dense rows use. Packed rows follow the registry's row layout
    /// (`PackedRowLayout::geometry`), computed without allocating.
    pub fn of(element: &RepresentationInfo, k: usize, dense_stride: usize) -> Self {
        let mut geometry = Self {
            stride: dense_stride,
            offsets: [0; 4],
            groups: [0; 4],
            row_bytes: [0; 4],
            group_packets: 1,
            first_group: 0,
            placement: Placement::Rows,
            grids: false,
            fp4_mma: false,
            base: 0,
            matrix_rows: 0,
            mma16_units: [0; 2],
        };
        match &element.kind {
            RepresentationKind::Dense(_) => {}
            RepresentationKind::PackedRows(rows) => {
                let k = k as u64;
                geometry.stride = rows.row_stride_bytes(k).expect("a weight row's stride") as usize;
                for (plane, row_plane) in rows.planes.iter().enumerate() {
                    let role = row_plane.role() as usize;
                    geometry.offsets[role] =
                        rows.plane_row_offset(plane, k)
                            .expect("a weight plane's offset") as usize;
                    geometry.groups[role] = row_plane.bytes_per_group as usize;
                    geometry.row_bytes[role] = rows
                        .plane_bytes_per_row(plane, k)
                        .expect("a weight plane's bytes") as usize;
                    if matches!(
                        row_plane.content,
                        RowPlaneContent::Grids { .. }
                            | RowPlaneContent::Trellis { .. }
                            | RowPlaneContent::TrellisResidual { .. }
                    ) {
                        geometry.grids = true;
                    }
                }
                geometry.group_packets = rows.group() as usize / PACKET;
                geometry.fp4_mma = rows.fp4_mma;
                let records = rows.planes.iter().find_map(|plane| match &plane.content {
                    RowPlaneContent::Records {
                        carried,
                        group,
                        entry_bits,
                        factors,
                        ..
                    } => {
                        let scales_bytes = if carried.is_none() && factors.len() >= 2 {
                            rows.packet.planes[factors[0] as usize].bytes_per_group as usize
                        } else {
                            0
                        };
                        Some((scales_bytes, *group, *entry_bits))
                    }
                    _ => None,
                });
                let tile_factors_scales = rows.planes.iter().find_map(|plane| match &plane.content {
                    RowPlaneContent::TileFactors { scales, .. } => Some(
                        scales
                            .iter()
                            .map(|p| rows.packet.planes[*p as usize].bytes_per_group as usize)
                            .sum(),
                    ),
                    _ => None,
                });
                geometry.placement = match element.layout {
                    Layout::Rows16 => Placement::Rows,
                    Layout::Rows8 => Placement::Rows8,
                    Layout::Rows32 => Placement::Rows32,
                    Layout::Mma16 => match records {
                        Some((scales_bytes, group, entry_bits)) => Placement::Records {
                            entries: rows.record_entry_bytes() as usize,
                            scales_bytes,
                            group,
                            entry_bits,
                        },
                        None => Placement::Mma16 {
                            scales_bytes: tile_factors_scales.unwrap_or(0),
                        },
                    },
                    Layout::Packet => unreachable!("a row layout is never `packet`"),
                };
            }
            RepresentationKind::Packed(_) | RepresentationKind::External(_) => {
                panic!("`{}` is no CPU weight element", element.name)
            }
        }
        if matches!(geometry.placement, Placement::Mma16 { .. }) {
            for role in RowPlaneRole::CODES {
                let role = role as usize;
                // A lane holds a packet's bytes of one k-block (four steps
                // of 16 columns, two rows); a grid row's k-block is two
                // packets.
                let packet = geometry.packet_bytes(role);
                geometry.mma16_units[role] = if geometry.grids { 2 * packet } else { packet };
            }
        }
        geometry
    }

    pub(crate) fn with_base(mut self, base: *const u8, matrix_rows: usize) -> Self {
        self.base = base as usize;
        self.matrix_rows = matrix_rows;
        self
    }

    /// Bytes of one packet's codes of one row in code plane `role`.
    #[inline(always)]
    fn packet_bytes(&self, role: usize) -> usize {
        self.groups[role] / self.group_packets
    }

    /// The tile base and the row within the tile of the row at `row`
    /// (every matrix's rows padded to whole tiles).
    #[inline(always)]
    fn tile_row(&self, row: *const u8) -> (*const u8, usize) {
        let tile = self.placement.tile();
        let index = (row as usize - self.base) / self.stride;
        let n = self.matrix_rows;
        let stored = index / n * n.div_ceil(tile) * tile + index % n;
        (
            (self.base + stored / tile * self.stride * tile) as *const u8,
            stored % tile,
        )
    }

    /// `R` consecutive rows from `first`, each resolved as [`Self::row`]
    /// resolves it, with one division for all: a row's place in its tile
    /// advances by one, past each matrix's padding to the next.
    #[inline(always)]
    pub(crate) fn rows<const R: usize>(&self, first: *const u8) -> [Row; R] {
        if self.placement == Placement::Rows {
            return std::array::from_fn(|r| self.row_in(first.wrapping_add(r * self.stride), (first.wrapping_add(r * self.stride), 0)));
        }
        let tile = self.placement.tile();
        let n = self.matrix_rows;
        let index = (first as usize - self.base) / self.stride;
        let (mut matrix, mut within) = (index / n, index % n);
        let padded = n.div_ceil(tile) * tile;
        std::array::from_fn(|r| {
            // Tiles are powers of two: a mask, no division a row.
            let stored = matrix * padded + within;
            let lane = stored & (tile - 1);
            let place = ((self.base + (stored - lane) * self.stride) as *const u8, lane);
            let row = self.row_in(first.wrapping_add(r * self.stride), place);
            within += 1;
            if within == n {
                (matrix, within) = (matrix + 1, 0);
            }
            row
        })
    }

    /// The row at `row`, resolved once for the component call that reads
    /// it.
    #[inline(always)]
    pub(crate) fn row(&self, row: *const u8) -> Row {
        let place = match self.placement {
            Placement::Rows => (row, 0),
            _ => self.tile_row(row),
        };
        self.row_in(row, place)
    }

    /// The row at `row`, its tile's first byte and its place in it `(tile,
    /// r)`.
    #[inline(always)]
    fn row_in(&self, row: *const u8, (tile, r): (*const u8, usize)) -> Row {
        let mut planes = [row; 4];
        let mut steps = self.groups;
        let mut packet_steps = [0; 2];
        for role in RowPlaneRole::CODES {
            packet_steps[role as usize] = self.packet_bytes(role as usize);
        }
        for plane in 0..4 {
            let (offset, bytes) = (self.offsets[plane], self.groups[plane]);
            let code = plane < 2;
            planes[plane] = match self.placement {
                Placement::Rows => row.wrapping_add(offset),
                // A panel unit holds row `r`'s codes 4 bytes in, 32 bytes a
                // unit; a grid span its rows' shares in turn; a group span
                // its records' rows in turn, read through `At::field`.
                Placement::Rows8 => {
                    steps[plane] = bytes * 8;
                    let within = match (code, self.grids) {
                        (true, false) => {
                            packet_steps[plane] = self.packet_bytes(plane) * 8;
                            4 * r
                        }
                        (true, true) => r * bytes,
                        (false, _) => 0,
                    };
                    tile.wrapping_add(offset * 8 + within)
                }
                Placement::Rows32 if code => {
                    let packet = self.packet_bytes(plane);
                    steps[plane] = bytes * 32;
                    packet_steps[plane] = packet * 32;
                    tile.wrapping_add(offset * 32 + r * packet)
                }
                Placement::Rows32 => tile.wrapping_add(offset * 32 + r * self.row_bytes[plane]),
                Placement::Mma16 { .. } if code => std::ptr::null(),
                Placement::Mma16 { scales_bytes } => {
                    let factors_offset = self.offsets[RowPlaneRole::Supers as usize];
                    let group_bytes = self.groups[RowPlaneRole::Supers as usize];
                    if self.group_packets == 8 {
                        let place = registry::PackedRowLayout::record_factor(r as u64) as usize;
                        steps[plane] = registry::MMA_TILE_ROWS as usize * group_bytes;
                        match RowPlaneRole::ALL[plane] {
                            RowPlaneRole::Scales if scales_bytes > 0 => tile.wrapping_add(
                                factors_offset * registry::MMA_TILE_ROWS as usize + place * group_bytes,
                            ),
                            RowPlaneRole::Supers => tile.wrapping_add(
                                factors_offset * registry::MMA_TILE_ROWS as usize
                                    + place * group_bytes
                                    + scales_bytes,
                            ),
                            _ => std::ptr::null(),
                        }
                    } else {
                        // Direct formats with storage_group < 256: Row::group resolves each
                        // storage group's tile-superblock slot; steps[Supers] is the
                        // intra-superblock step used by Block::at.
                        steps[plane] = group_bytes;
                        std::ptr::null()
                    }
                }
                // The one plane's storage groups: their entries (at
                // `record_entry` / `record16_*` of each), and, past every
                // stored group's entries, their factors, the row's at
                // `record_factor`.
                Placement::Records {
                    entries,
                    scales_bytes,
                    ..
                } => {
                    let record = self.groups[RowPlaneRole::Codes as usize];
                    let factors = registry::MMA_TILE_ROWS as usize * record - entries;
                    let stored = self.row_bytes[RowPlaneRole::Codes as usize] / record;
                    let width = factors / registry::MMA_TILE_ROWS as usize;
                    let place = registry::PackedRowLayout::record_factor(r as u64) as usize;
                    match RowPlaneRole::ALL[plane] {
                        RowPlaneRole::Codes => {
                            steps[plane] = entries;
                            tile
                        }
                        RowPlaneRole::Scales if scales_bytes > 0 => {
                            steps[plane] = factors;
                            tile.wrapping_add(stored * entries + place * width)
                        }
                        RowPlaneRole::Supers => {
                            steps[plane] = factors;
                            tile.wrapping_add(stored * entries + place * width + scales_bytes)
                        }
                        RowPlaneRole::High | RowPlaneRole::Scales => std::ptr::null(),
                    }
                }
            };
            if !planes[plane].is_null() {
                planes[plane] = planes[plane].wrapping_add(self.first_group * steps[plane]);
            }
        }
        Row {
            start: row,
            planes,
            steps,
            packet_steps,
            tile: (self.placement == Placement::Rows8).then_some((tile as usize, r)),
            panel: self.placement == Placement::Rows8 && !self.grids,
            mma16: matches!(self.placement, Placement::Mma16 { .. }).then(|| Mma16Row::of(self, tile, r)),
            record: match self.placement {
                Placement::Records {
                    group, entry_bits, ..
                } => Some((r, group, entry_bits)),
                _ => None,
            },
        }
    }
}

/// A row's code planes and (when `storage_group < 256`) `TileFactors` plane of
/// an `mma16` tile: every plane is contiguous across the tile's 16 rows
/// (`tile_base + offset * 16`).
#[derive(Clone, Copy, Debug)]
struct Mma16Row {
    /// The row within its tile.
    row: usize,
    /// The view's first storage group and first packet of a row, and the
    /// packets of a storage group.
    first_group: usize,
    first_packet: usize,
    group_packets: usize,
    planes: [Mma16Plane; 2],
    /// For `Direct` `TileFactors` with `group_packets < 8` (`storage_group < 256`):
    /// `(factors_plane_start, group_bytes, row_groups)`.
    tile_factors: Option<(*const u8, usize, usize)>,
    /// Whether the code planes use native SM120 `m16n8k64` B-fragment order.
    fp4_mma: bool,
}

/// One contiguous code plane of an `mma16` tile (`Mma16Row`).
#[derive(Clone, Copy, Debug)]
struct Mma16Plane {
    /// The plane's first byte in the tile (`tile_base + offset * 16`).
    start: *const u8,
    /// Bytes of one unit of the tile's contiguous plane: a lane's bytes of one
    /// k-block (codes), or a row's (grids).
    unit: usize,
    /// Whether it holds grid entries or their further bits (`[k-block][row]`,
    /// a grid high plane placed as its grids plane), else codes by lanes.
    grid: bool,
}

impl Mma16Row {
    fn of(geometry: &RowGeometry, tile: *const u8, row: usize) -> Self {
        let plane = |role: usize| Mma16Plane {
            start: tile.wrapping_add(geometry.offsets[role] * registry::MMA_TILE_ROWS as usize),
            unit: geometry.mma16_units[role],
            grid: geometry.grids,
        };
        let tile_factors = (geometry.group_packets < 8).then(|| {
            let supers = RowPlaneRole::Supers as usize;
            let group_bytes = geometry.groups[supers];
            let row_groups = geometry.row_bytes[supers] / group_bytes;
            (
                tile.wrapping_add(geometry.offsets[supers] * registry::MMA_TILE_ROWS as usize),
                group_bytes,
                row_groups,
            )
        });
        Self {
            row,
            first_group: geometry.first_group,
            first_packet: geometry.first_group * geometry.group_packets,
            group_packets: geometry.group_packets,
            planes: [plane(0), plane(1)],
            tile_factors,
            fp4_mma: geometry.fp4_mma,
        }
    }
}

impl Mma16Plane {
    /// The first byte of unit `unit` of the tile's contiguous plane.
    #[inline(always)]
    fn unit(&self, unit: usize) -> *const u8 {
        self.start.wrapping_add(unit * self.unit)
    }

    /// The first bytes of lane quads `4g .. 4g + 4` of the k-block whose lane 0
    /// is unit `first` of the tile's contiguous plane. The x86 tile path's alone.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn quads(&self, first: usize) -> [*const u8; 8] {
        std::array::from_fn(|g| self.unit(first + 4 * g))
    }
}

/// One row of a weight operand, resolved once per component call: where
/// each plane's storage groups lie.
#[derive(Clone, Copy, Debug)]
pub struct Row {
    /// The row's first byte: a dense row's values.
    start: *const u8,
    /// Per plane role (`RowPlaneRole` order), the first byte of storage
    /// group 0 and the bytes from one storage group to the next, a group's
    /// share of a plane at its first byte (but an `mma16` code plane's,
    /// `mma16`).
    planes: [*const u8; 4],
    steps: [usize; 4],
    /// Per code role, the bytes from one packet's codes to the next within
    /// a storage group's share.
    packet_steps: [usize; 2],
    /// The rows8 tile base and lane.
    tile: Option<(usize, usize)>,
    /// Whether the code planes are rows8 panels (`CodeBytes::Panel`).
    panel: bool,
    /// An `mma16` row's code planes.
    mma16: Option<Mma16Row>,
    /// A `records` row's `(row_in_tile, coeff_group, entry_bits)`.
    record: Option<(usize, u32, u32)>,
}

impl Row {
    /// Whether the first `live` of eight rows are lanes `0..live` of one
    /// rows8 tile of panels, in order: the tile's spans then hold their
    /// codes and coefficients (its other lanes whatever they hold).
    #[inline(always)]
    fn panel_tile(rows: &[Row; 8], live: usize) -> bool {
        rows[0].panel
            && rows[0].tile.is_some_and(|(base, lane)| {
                lane == 0 && (1..live).all(|r| rows[r].tile == Some((base, r)))
            })
    }

    /// The row `bytes` on, in a layout whose rows (and an `mma16` tile's
    /// code planes) lie at a constant pitch: the same place in a tile
    /// `bytes` further. The x86 tile path's alone.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn shifted(&self, bytes: usize) -> Row {
        let mut row = *self;
        row.start = self.start.wrapping_add(bytes);
        for role in [RowPlaneRole::Scales, RowPlaneRole::Supers] {
            let role = role as usize;
            row.planes[role] = self.planes[role].wrapping_add(bytes);
        }
        if let Some(mma16) = row.mma16.as_mut() {
            for plane in &mut mma16.planes {
                plane.start = plane.start.wrapping_add(bytes);
            }
            if let Some((base, _, _)) = mma16.tile_factors.as_mut() {
                *base = base.wrapping_add(bytes);
            }
        }
        row
    }

    /// Whether every four lanes `4g .. 4g + 4` of a k-block of this `mma16`
    /// row's code planes lie together: always true for contiguous code planes.
    /// The x86 tile path's alone.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn lanes_whole(&self) -> bool {
        self.mma16.as_ref().is_some_and(|mma16| !mma16.planes[0].grid && !mma16.fp4_mma)
    }

    /// Whether sixteen rows are rows 0..16 of one `mma16` tile whose code
    /// plane holds lanes, in order: rows `g` and `g + 8` then share their
    /// code bytes (`Codes::neon_partners`).
    #[inline(always)]
    fn partners<const R: usize>(rows: &[Row; R]) -> bool {
        let tile = |row: &Row| {
            row.mma16
                .as_ref()
                .filter(|mma16| !mma16.planes[0].grid && !mma16.fp4_mma)
                .map(|mma16| (mma16.planes[0].start, mma16.row))
        };
        R == 16
            && tile(&rows[0]).is_some_and(|(start, row)| {
                row == 0 && (1..R).all(|r| tile(&rows[r]) == Some((start, r)))
            })
    }

    /// The first byte of storage group `index` of every plane.
    #[inline(always)]
    fn group(&self, index: usize) -> [*const u8; 4] {
        let mut planes = self.planes;
        for plane in 0..4 {
            planes[plane] = planes[plane].wrapping_add(index * self.steps[plane]);
        }
        if let Some(mma16) = &self.mma16 {
            if let Some((base, group_bytes, row_groups)) = mma16.tile_factors {
                let g = mma16.first_group + index;
                let packets_per_sb = 8 / mma16.group_packets;
                let sb = g / packets_per_sb;
                let within_sb = g % packets_per_sb;
                let sb_packets = packets_per_sb.min(row_groups - sb * packets_per_sb);
                let place = registry::PackedRowLayout::record_factor(mma16.row as u64) as usize;
                planes[RowPlaneRole::Supers as usize] = base.wrapping_add(
                    sb * packets_per_sb * group_bytes * registry::MMA_TILE_ROWS as usize
                        + place * sb_packets * group_bytes
                        + within_sb * group_bytes,
                );
            }
        }
        planes
    }
}

/// One weight element's component bodies.
pub trait Format: Copy + Send + Sync + 'static {
    /// Whether this weight format is an Elastic Trellis representation
    /// (`el4p1..4`, `el6`, `el8`).
    const IS_TRELLIS: bool = false;

    /// The 32 values of packet `p` of `row`, on tier `V`.
    ///
    /// # Safety
    /// `row` is a row of at least `32 * p + 1` values.
    unsafe fn decode<V: Vectors>(row: &Row, p: usize, k: usize, out: &mut [f32; PACKET]);

    /// Fast full-row decode for formats that carry state across packets within
    /// a superblock (Elastic Trellis). Returns `false` if the format uses the
    /// default per-packet `decode` loop.
    ///
    /// # Safety
    /// `row` addresses a row of `k` values; `out.len() == k`.
    #[inline(always)]
    unsafe fn decode_row_fast<V: Vectors>(_row: &Row, _k: usize, _out: &mut [f32]) -> bool {
        false
    }

    /// Decodes `cols` (`<= 16`) rows from `first` directly into an AMX-INT8 B-panel
    /// (`b_panel`: `[k_tiles * 16][16]` dwords = `[step][col 0..16][4 i8 codes]`)
    /// and per-256-value-group `f32` scales (`b_scales`: `[ceil(k/256)][16]`).
    ///
    /// # Safety
    /// `first` addresses `cols` rows of `Self` with `geometry` and `k` values.
    #[inline(always)]
    unsafe fn decode_b_panel_i8_256<V: Vectors>(
        first: *const u8,
        geometry: &RowGeometry,
        cols: usize,
        k: usize,
        b_panel: &mut [[u32; 16]],
        b_scales: &mut [[f32; 16]],
    ) {
        unsafe { decode_b_panel_i8_256_fallback::<Self, V>(first, geometry, cols, k, b_panel, b_scales) }
    }

    /// `lanes` plus the products of whole packet `p` of `row` and `x`, value
    /// `i` fused into lane `i % LANES` in index order ([`accumulate`]):
    /// its decode into `packet`, then the products; an element whose values
    /// widen in the tier's vectors feeds them to the products directly.
    ///
    /// # Safety
    /// `row` is a row of at least `32 (p + 1)` values.
    #[inline(always)]
    unsafe fn dot_packet<V: Vectors>(
        row: &Row,
        p: usize,
        k: usize,
        lanes: &mut [f32; LANES],
        x: &[f32; PACKET],
        packet: &mut [f32; PACKET],
    ) {
        unsafe { Self::decode::<V>(row, p, k, packet) };
        unsafe { accumulate::<V>(lanes, packet, x) };
    }

    /// Values `256 b .. 256 b + 256` (below `k`) of each of the `R` rows
    /// `rows` dotted with each of the `M` quantized activation blocks `x`: per row and activation block, the
    /// same exact integer sums and the same `f32` combine for every `R` and
    /// `M`.
    ///
    /// # Safety
    /// Each row is a row of `k` values, and `256 b < k`.
    unsafe fn dot_q8<const R: usize, const M: usize, V: Vectors>(
        rows: &[Row; R],
        b: usize,
        k: usize,
        x: [&Q8Block; M],
    ) -> [[f32; M]; R];

    /// [`dot_q8_rows`] of `out.len()` rows from `first` against one
    /// activation row, every 16 a tile,
    /// written into `out` where the format has a whole-tile form for them on
    /// tier `V` (`mma16` tiles of nibble-lane codes, `rows16` rows of
    /// unsigned byte values): the same sums bit for
    /// bit. False, with `out` untouched, where it has none.
    ///
    /// # Safety
    /// As [`dot_q8_rows`], for `out.len()` rows.
    #[inline(always)]
    unsafe fn dot_q8_tiles<V: Vectors>(first: *const u8, geometry: &RowGeometry, x: &[Q8Block], k: usize, out: &mut [f32]) -> bool {
        let _ = (first, geometry, x, k, out);
        false
    }

    /// The quantized dot of `row` (of `k` values) and `x`, from
    /// [`Coefficients::reference`] block by block: the tests' reference.
    ///
    /// # Safety
    /// `row` is a row of the format of `k` values.
    #[cfg(test)]
    unsafe fn reference_q8(row: &Row, k: usize, x: &[Q8Block]) -> f32 {
        let _ = (row, k, x);
        unreachable!("only packed integer codes have a quantized reference")
    }

    /// Whether the format has the tile form ([`Format::tile_q8`]): packed
    /// integer codes.
    const TILED: bool = false;

    /// `out[a n + r] = (row first + r) · activation a` for `n` rows from
    /// `first` against the `m` activation rows of `x` (`quant::tiles(m,
    /// blocks)` tiles): each weight block decoded once for every activation
    /// row, each output the sums [`dot_q8_rows`] gives the row alone, bit
    /// for bit (`tile`).
    ///
    /// # Safety
    /// `first` addresses `n` rows with `geometry` and `k` values; the format
    /// is [`Format::TILED`].
    unsafe fn tile_q8<V: Vectors, const R: usize>(first: *const u8, geometry: &RowGeometry, n: usize, x: &[Q8Tile<R>], m: usize, k: usize, out: &mut [f32]) {
        let _ = (first, geometry, n, x, m, k, out);
        unreachable!("only packed integer codes take the tile form")
    }
}

/// Packets `0..count` of a block (`count` at most 8) as a loop bounded by
/// the constant 8, which the compiler unrolls.
#[inline(always)]
fn packets_of(count: usize) -> impl Iterator<Item = usize> {
    (0..Q8_BLOCK / PACKET).take_while(move |local| *local < count)
}

/// Packets of super block `b` of a row of `k` values.
#[inline(always)]
fn block_packets(b: usize, k: usize) -> std::ops::Range<usize> {
    8 * b..(8 * b + 8).min(k.div_ceil(PACKET))
}

/// Dense rows of element `E`.
#[derive(Clone, Copy, Debug)]
pub struct DenseRows<E: Dense>(E);

impl<E: Dense> Format for DenseRows<E> {
    #[inline(always)]
    unsafe fn decode<V: Vectors>(row: &Row, p: usize, k: usize, out: &mut [f32; PACKET]) {
        let first = p * PACKET;
        // A whole packet widens in the tier's vectors; a row's tail and a
        // tier without them widen value by value.
        if k - first >= PACKET {
            let values = unsafe { row.start.cast::<E::Storage>().add(first) };
            #[cfg(target_arch = "x86_64")]
            if V::QUANTIZED_DOTS >= 1 {
                for chunk in 0..PACKET / 8 {
                    unsafe {
                        let widened = E::widen_x86(values.add(8 * chunk));
                        std::arch::x86_64::_mm256_storeu_ps(
                            out.as_mut_ptr().add(8 * chunk),
                            widened,
                        );
                    }
                }
                return;
            }
            #[cfg(target_arch = "aarch64")]
            {
                for chunk in 0..PACKET / 8 {
                    unsafe {
                        let [low, high] = E::widen_neon(values.add(8 * chunk));
                        let out = out.as_mut_ptr().add(8 * chunk);
                        std::arch::aarch64::vst1q_f32(out, low);
                        std::arch::aarch64::vst1q_f32(out.add(4), high);
                    }
                }
                return;
            }
        }
        let valid = (k - first).min(PACKET);
        let values =
            unsafe { std::slice::from_raw_parts(row.start.cast::<E::Storage>().add(first), valid) };
        for (target, value) in out.iter_mut().zip(values) {
            *target = E::widen(*value);
        }
        for target in &mut out[valid..] {
            *target = 0.0;
        }
    }

    /// The packet's values widen in the tier's vectors straight into the
    /// products, eight values a multiply-add as [`accumulate`] adds them,
    /// never stored; only a tier without them decodes into `packet`.
    #[inline(always)]
    #[cfg_attr(target_arch = "aarch64", allow(unused_variables))]
    unsafe fn dot_packet<V: Vectors>(
        row: &Row,
        p: usize,
        k: usize,
        lanes: &mut [f32; LANES],
        x: &[f32; PACKET],
        packet: &mut [f32; PACKET],
    ) {
        const { assert!(LANES == 8 && PACKET % LANES == 0, "a lane vector of eight") };
        let values = unsafe { row.start.cast::<E::Storage>().add(p * PACKET) };
        #[cfg(target_arch = "x86_64")]
        if V::QUANTIZED_DOTS >= 1 {
            use std::arch::x86_64::*;
            unsafe {
                let mut sum = _mm256_loadu_ps(lanes.as_ptr());
                for chunk in 0..PACKET / LANES {
                    let at = LANES * chunk;
                    sum = _mm256_fmadd_ps(
                        E::widen_x86(values.add(at)),
                        _mm256_loadu_ps(x.as_ptr().add(at)),
                        sum,
                    );
                }
                _mm256_storeu_ps(lanes.as_mut_ptr(), sum);
            }
            return;
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let (mut low, mut high) = (vld1q_f32(lanes.as_ptr()), vld1q_f32(lanes.as_ptr().add(4)));
            for chunk in 0..PACKET / LANES {
                let at = LANES * chunk;
                let [first, second] = E::widen_neon(values.add(at));
                low = vfmaq_f32(low, first, vld1q_f32(x.as_ptr().add(at)));
                high = vfmaq_f32(high, second, vld1q_f32(x.as_ptr().add(at + 4)));
            }
            vst1q_f32(lanes.as_mut_ptr(), low);
            vst1q_f32(lanes.as_mut_ptr().add(4), high);
            return;
        }
        #[allow(unreachable_code)]
        {
            unsafe { Self::decode::<V>(row, p, k, packet) };
            unsafe { accumulate::<V>(lanes, packet, x) };
        }
    }

    #[inline(always)]
    unsafe fn dot_q8<const R: usize, const M: usize, V: Vectors>(
        rows: &[Row; R],
        b: usize,
        k: usize,
        x: [&Q8Block; M],
    ) -> [[f32; M]; R] {
        let first = b * Q8_BLOCK;
        let valid = (k - first).min(Q8_BLOCK);
        let mut out = [[0.0f32; M]; R];
        if valid == Q8_BLOCK {
            // A whole block: each packet widens once for every activation
            // block and accumulates in the tier's vectors, value `i` into lane
            // `i % LANES` in index order as below, scaled by the packet's `d`.
            for (row, out) in rows.iter().zip(&mut out) {
                for local in 0..Q8_BLOCK / PACKET {
                    let mut values = V::ZERO;
                    let values = V::packet(&mut values);
                    unsafe { Self::decode::<V>(row, b * (Q8_BLOCK / PACKET) + local, k, values) };
                    for (out, x) in out.iter_mut().zip(x.iter()) {
                        let mut lanes = [0.0f32; LANES];
                        let mut codes = V::ZERO;
                        let codes = V::packet(&mut codes);
                        for (code, x) in codes.iter_mut().zip(&x.codes[PACKET * local..]) {
                            *code = f32::from(*x);
                        }
                        unsafe { accumulate::<V>(&mut lanes, values, codes) };
                        *out = x.d[local].mul_add(combine(lanes), *out);
                    }
                }
            }
            return out;
        }
        for (row, out) in rows.iter().zip(&mut out) {
            let values = unsafe {
                std::slice::from_raw_parts(row.start.cast::<E::Storage>().add(first), valid)
            };
            for (out, x) in out.iter_mut().zip(x.iter()) {
                let mut sum = 0.0f32;
                for (local, chunk) in values.chunks(PACKET).enumerate() {
                    let mut lanes = [0.0f32; LANES];
                    for (i, (value, code)) in chunk.iter().zip(&x.codes[PACKET * local..]).enumerate() {
                        lanes[i % LANES] = E::widen(*value).mul_add(f32::from(*code), lanes[i % LANES]);
                    }
                    sum = x.d[local].mul_add(combine(lanes), sum);
                }
                *out = sum;
            }
        }
        out
    }
}

/// Where a packet lies: the first byte of its storage group in each plane
/// (`RowPlaneRole` order), resolved once per row and storage group, the
/// group and the packet within it, and its row (whose code planes say where
/// its codes lie, [`At::code`]).
#[derive(Clone, Copy, Debug)]
pub struct At<'a> {
    planes: [*const u8; 4],
    group: usize,
    pub packet: usize,
    row: &'a Row,
}

/// Where one packet's codes of one row lie in a code plane.
#[derive(Clone, Copy, Debug)]
enum CodeBytes {
    /// Together from this byte, in the packet's order (`rows16`'s): every
    /// layout's but a rows8 or an `mma16` codes plane's.
    Packet(*const u8),
    /// A rows8 panel's units from this byte: the row's 4 bytes of each, 32
    /// bytes apart, slot `s` of byte `j` of a unit of `32 / bits` columns
    /// its code of column `4 s + j` (`registry::Layout::Rows8`).
    Panel(*const u8),
    /// An `mma16` codes plane's lanes ([`Lanes`]).
    Lanes(Lanes),
}

/// One packet's codes of one row of an `mma16` codes plane: in each of the
/// four lanes `t` of its row pair (`g`, `g + 8`), the k-block's four steps
/// of 16 columns, a quarter of the lane each, the packet's two (its half
/// `half` of the k-block) steps `2 half + s`, each step a word holding slot
/// `j` of its eight slots at bits `bits * j`, slot `2 b + upper` this row's
/// code of column `16 s + [2t, 2t + 8, 2t + 1, 2t + 9][b]` of step `s`.
#[derive(Clone, Copy, Debug)]
struct Lanes {
    /// Lanes 0 and 1, and lanes 2 and 3, each pair's bytes together.
    pairs: [*const u8; 2],
    /// Bytes of one lane of a k-block (from one lane to the next).
    unit: usize,
    half: usize,
    /// Whether the row is its pair's second (`g + 8`).
    upper: bool,
    /// Whether the `mma16` code plane uses native SM120 `m16n8k64` order.
    fp4_mma: bool,
}

impl Lanes {
    /// The packet's steps of lane `t`.
    #[inline(always)]
    fn lane(self, t: usize) -> *const u8 {
        self.pairs[t / 2].wrapping_add(t % 2 * self.unit + self.half * self.unit / 2)
    }
}

impl<'a> At<'a> {
    /// Packet 0 of storage group `index` of `row`.
    #[inline(always)]
    fn group(row: &'a Row, index: usize) -> Self {
        Self {
            planes: row.group(index),
            group: index,
            packet: 0,
            row,
        }
    }

    /// Where this packet's codes of code plane `role` lie.
    #[inline(always)]
    fn code(self, role: RowPlaneRole) -> CodeBytes {
        let role = role as usize;
        let Some(mma16) = &self.row.mma16 else {
            let bytes = self.planes[role].wrapping_add(self.packet * self.row.packet_steps[role]);
            return if self.row.panel { CodeBytes::Panel(bytes) } else { CodeBytes::Packet(bytes) };
        };
        let plane = &mma16.planes[role];
        if plane.grid {
            // A grid row's k-block: its two packets one after the other.
            let (block, half) = self.block(mma16);
            let first = plane.unit(16 * block + mma16.row);
            return CodeBytes::Packet(first.wrapping_add(half * plane.unit / 2));
        }
        CodeBytes::Lanes(self.lanes_and_high()[role])
    }

    /// Software-prefetch the codes cache line(s) for this packet on x86_64.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    pub(super) fn prefetch_codes(self) {
        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        unsafe {
            match self.code(RowPlaneRole::Codes) {
                CodeBytes::Packet(ptr) | CodeBytes::Panel(ptr) => _mm_prefetch::<_MM_HINT_T0>(ptr.cast()),
                CodeBytes::Lanes(lanes) => {
                    _mm_prefetch::<_MM_HINT_T0>(lanes.pairs[0].cast());
                    _mm_prefetch::<_MM_HINT_T0>(lanes.pairs[1].cast());
                }
            }
        }
    }

    /// The first byte of grid entry `e` (of four) of this packet, entries of
    /// `bytes` bytes: one after another in a grids plane, a `records`
    /// tile's at `record_entry`.
    #[inline(always)]
    fn entry(self, e: usize, bytes: usize) -> *const u8 {
        let Some((row, group, _)) = self.row.record else {
            return packet_bytes(self, RowPlaneRole::Codes).wrapping_add(bytes * e);
        };
        // The packet's half of its k-block holds the k-block's entries
        // 4 half..4 half + 4.
        let (block, half) = (self.packet / 2, self.packet % 2);
        let within = if group == 32 {
            registry::PackedRowLayout::record_entry(row as u64, block as u64, (4 * half + e) as u64)
        } else {
            registry::PackedRowLayout::record16_entry(row as u64, block as u64, (4 * half + e) as u64)
        };
        self.planes[RowPlaneRole::Codes as usize].wrapping_add(within as usize)
    }

    /// The `mma16` k-block holding this packet, and the packet's half of it.
    #[inline(always)]
    fn block(self, mma16: &Mma16Row) -> (usize, usize) {
        let packet = mma16.first_packet + self.group * mma16.group_packets + self.packet;
        (packet / 2, packet % 2)
    }

    /// Whether the codes lie in `mma16` lanes (`CodeBytes::Lanes`): the
    /// row's layout is `mma16` and its code plane holds codes, not grids.
    #[inline(always)]
    fn in_lanes(self) -> bool {
        self.row.mma16.as_ref().is_some_and(|mma16| !mma16.planes[0].grid)
    }

    /// Where this packet's codes lie in an `mma16` codes plane and its high
    /// plane, which place their lanes alike (as many a row): one placement
    /// for both.
    #[inline(always)]
    fn lanes_and_high(self) -> [Lanes; 2] {
        let mma16 = self.row.mma16.as_ref().expect("an mma16 row's lanes");
        let (block, half) = self.block(mma16);
        // A lane holds four steps, the packet's two its half; a k-block's
        // lanes 4g..4g + 4 are the pair's (two lanes of a pair never lie
        // apart, a row's payload being whole lane pairs).
        let first = 32 * block + 4 * (mma16.row % 8);
        let [low, high] = &mma16.planes;
        let lanes = |plane: &Mma16Plane| Lanes {
            pairs: [plane.unit(first), plane.unit(first + 2)],
            unit: plane.unit,
            half,
            upper: mma16.row >= 8,
            fp4_mma: mma16.fp4_mma,
        };
        [lanes(low), lanes(high)]
    }

    /// Packet `p` of `row`, of `STORAGE`-value storage groups.
    #[inline(always)]
    fn of<const STORAGE: usize>(row: &'a Row, p: usize) -> Self {
        let packets = STORAGE / PACKET;
        Self::group(row, p / packets).packet(p % packets)
    }

    /// Packet `packet` of the same storage group.
    #[inline(always)]
    fn packet(self, packet: usize) -> Self {
        Self { packet, ..self }
    }

    /// The storage group's first byte in plane `role`.
    #[inline(always)]
    fn plane(self, role: RowPlaneRole) -> *const u8 {
        self.planes[role as usize]
    }

    /// The byte holding the first bit of this row's record `record` of the
    /// group plane `role`, records of `bits` bits one after another
    /// counting across its listed planes (`registry::PackedRowLayout::
    /// record_bit`), and that bit's place in it: a rows8 span holds each
    /// record of its eight rows in turn.
    #[inline(always)]
    fn field(self, role: RowPlaneRole, record: usize, bits: usize) -> (*const u8, usize) {
        let bit = match self.row.tile {
            Some((_, r)) => (8 * record + r) * bits,
            None => record * bits,
        };
        (self.plane(role).wrapping_add(bit / 8), bit % 8)
    }

    /// Coefficient group of `GROUP` values (within the storage group) of
    /// this packet's half `half`.
    #[inline(always)]
    fn local<const GROUP: usize>(self, half: usize) -> usize {
        (PACKET * self.packet + 16 * half) / GROUP
    }
}

/// The packets of activation block `b` of a row of `STORAGE`-value storage
/// groups (a divisor of the block): its first storage group and the bytes
/// from one group to the next in each plane.
#[derive(Clone, Copy, Debug)]
pub struct Block<'a> {
    first: At<'a>,
    steps: [usize; 4],
}

impl<'a> Block<'a> {
    #[inline(always)]
    fn of<const STORAGE: usize>(row: &'a Row, b: usize) -> Self {
        const {
            assert!(
                Q8_BLOCK % STORAGE == 0 && STORAGE % PACKET == 0,
                "storage groups divide a block"
            )
        };
        Self {
            first: At::group(row, b * (Q8_BLOCK / STORAGE)),
            steps: row.steps,
        }
    }

    /// Packet `local` of the block.
    #[inline(always)]
    fn at<const STORAGE: usize>(&self, local: usize) -> At<'a> {
        let packets = STORAGE / PACKET;
        let group = local / packets;
        let mut at = self.first.packet(local % packets);
        for plane in 0..4 {
            at.planes[plane] = at.planes[plane].wrapping_add(group * self.steps[plane]);
        }
        at.group += group;
        at
    }
}

/// The interpretations of codes (`registry::CodeInterpretation`): a raw
/// `bits`-bit code's exact integer value. Which interpretations a code plane
/// reads are those with [`ByteValues`].
pub mod codes {
    /// The code itself.
    #[derive(Clone, Copy, Debug)]
    pub struct Unsigned;
    /// Two's complement.
    #[derive(Clone, Copy, Debug)]
    pub struct Twos;
    /// The code minus `C`.
    #[derive(Clone, Copy, Debug)]
    pub struct Offset<const C: i32>;
    /// The odd value `2 (c - K) + 1`.
    #[derive(Clone, Copy, Debug)]
    pub struct Odd<const K: i32>;
    /// Value `c` of codebook `ID` (its position in `tables::CODEBOOKS`).
    #[derive(Clone, Copy, Debug)]
    pub struct Table<const ID: usize>;
}
use codes::{Odd, Offset, Table, Twos, Unsigned};

/// A raw code's exact integer value.
pub trait Interpretation: Copy + Send + Sync + 'static {
    fn value<const BITS: u32>(raw: u32) -> i32;

    /// [`Interpretation::value`] of each i32 lane of `raw`.
    ///
    /// # Safety
    /// The caller's tier has 256-bit integer vectors.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn values8<const BITS: u32>(raw: std::arch::x86_64::__m256i) -> std::arch::x86_64::__m256i {
        use std::arch::x86_64::*;
        let mut lanes = [0u32; 8];
        unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), raw) };
        let values = lanes.map(|lane| Self::value::<BITS>(lane));
        unsafe { _mm256_loadu_si256(values.as_ptr().cast()) }
    }
}

impl Interpretation for Unsigned {
    #[inline(always)]
    fn value<const BITS: u32>(raw: u32) -> i32 {
        raw as i32
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn values8<const BITS: u32>(raw: std::arch::x86_64::__m256i) -> std::arch::x86_64::__m256i {
        raw
    }
}

impl Interpretation for Twos {
    #[inline(always)]
    fn value<const BITS: u32>(raw: u32) -> i32 {
        ((raw << (32 - BITS)) as i32) >> (32 - BITS)
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn values8<const BITS: u32>(raw: std::arch::x86_64::__m256i) -> std::arch::x86_64::__m256i {
        use std::arch::x86_64::*;
        let shift = _mm_cvtsi32_si128(32 - BITS as i32);
        unsafe { _mm256_sra_epi32(_mm256_sll_epi32(raw, shift), shift) }
    }
}

impl<const C: i32> Interpretation for Offset<C> {
    #[inline(always)]
    fn value<const BITS: u32>(raw: u32) -> i32 {
        raw as i32 - C
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn values8<const BITS: u32>(raw: std::arch::x86_64::__m256i) -> std::arch::x86_64::__m256i {
        use std::arch::x86_64::*;
        unsafe { _mm256_sub_epi32(raw, _mm256_set1_epi32(C)) }
    }
}

impl<const K: i32> Interpretation for Odd<K> {
    #[inline(always)]
    fn value<const BITS: u32>(raw: u32) -> i32 {
        2 * (raw as i32 - K) + 1
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn values8<const BITS: u32>(raw: std::arch::x86_64::__m256i) -> std::arch::x86_64::__m256i {
        use std::arch::x86_64::*;
        unsafe {
            let shifted = if K == 0 { raw } else { _mm256_sub_epi32(raw, _mm256_set1_epi32(K)) };
            _mm256_add_epi32(_mm256_add_epi32(shifted, shifted), _mm256_set1_epi32(1))
        }
    }
}

impl<const ID: usize> Table<ID> {
    const VALUES: [i8; 16] = {
        let values = tables::CODEBOOKS[ID].values;
        assert!(values.len() == 16, "a 4-bit codebook");
        let mut out = [0i8; 16];
        let mut i = 0;
        while i < 16 {
            out[i] = values[i];
            i += 1;
        }
        out
    };
}

impl<const ID: usize> Interpretation for Table<ID> {
    #[inline(always)]
    fn value<const BITS: u32>(raw: u32) -> i32 {
        i32::from(Self::VALUES[raw as usize])
    }
}

/// Raw codes' values as bytes, a value domain as data: every reader of
/// [`Planes`] codes, whatever its shape (`Codes`' methods, a rows8 tile's
/// spans), applies one of these, so an interpretation is stated once.
/// No closures apply them: a closure would not take its caller's target
/// features.
#[derive(Clone, Copy, Debug)]
pub enum CodeValues {
    /// `table[raw]`, of raw codes of at most four bits (a byte shuffle's
    /// indices).
    Table([i8; 16]),
    /// `raw + offset`, or `2 raw + offset` where `double`, as bytes: adds,
    /// no lookup.
    Affine { double: bool, offset: i8 },
}

impl CodeValues {
    /// These values less `least`, as bytes: the x86 dots' shifted operands
    /// (unsigned bytes, `packed_x86::shift`).
    #[cfg(target_arch = "x86_64")]
    pub const fn less(self, least: i32) -> Self {
        match self {
            Self::Table(mut table) => {
                let mut raw = 0;
                while raw < 16 {
                    table[raw] = (table[raw] as i32 - least) as u8 as i8;
                    raw += 1;
                }
                Self::Table(table)
            }
            Self::Affine { double, offset } => Self::Affine { double, offset: (offset as i32 - least) as u8 as i8 },
        }
    }

    /// The value of raw code `raw`.
    #[inline(always)]
    pub fn value(self, raw: u8) -> i8 {
        match self {
            Self::Table(table) => table[usize::from(raw)],
            Self::Affine { double, offset } => {
                let raw = raw as i8;
                if double { raw.wrapping_add(raw) } else { raw }.wrapping_add(offset)
            }
        }
    }

    /// The values of 16 raw codes.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    pub unsafe fn neon(self, raw: std::arch::aarch64::int8x16_t) -> std::arch::aarch64::int8x16_t {
        use std::arch::aarch64::*;
        unsafe {
            match self {
                Self::Table(table) => vqtbl1q_s8(vld1q_s8(table.as_ptr()), vreinterpretq_u8_s8(raw)),
                Self::Affine { double, offset } => {
                    let raw = if double { vaddq_s8(raw, raw) } else { raw };
                    if offset == 0 { raw } else { vaddq_s8(raw, vdupq_n_s8(offset)) }
                }
            }
        }
    }

    /// The values of 32 raw codes.
    ///
    /// # Safety
    /// The caller's tier has 256-bit integer vectors.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    pub unsafe fn x86(self, raw: std::arch::x86_64::__m256i) -> std::arch::x86_64::__m256i {
        use std::arch::x86_64::*;
        unsafe {
            match self {
                Self::Table(table) => {
                    _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(table.as_ptr().cast())), raw)
                }
                Self::Affine { double, offset } => {
                    let raw = if double { _mm256_add_epi8(raw, raw) } else { raw };
                    if offset == 0 { raw } else { _mm256_add_epi8(raw, _mm256_set1_epi8(offset)) }
                }
            }
        }
    }

    /// The values of 64 raw codes.
    ///
    /// # Safety
    /// The caller's tier has AVX-512 (BW).
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    pub unsafe fn x86_wide(self, raw: std::arch::x86_64::__m512i) -> std::arch::x86_64::__m512i {
        use std::arch::x86_64::*;
        unsafe {
            match self {
                Self::Table(table) => {
                    _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_loadu_si128(table.as_ptr().cast())), raw)
                }
                Self::Affine { double, offset } => {
                    let raw = if double { _mm512_add_epi8(raw, raw) } else { raw };
                    if offset == 0 { raw } else { _mm512_add_epi8(raw, _mm512_set1_epi8(offset)) }
                }
            }
        }
    }
}

/// An interpretation's values ([`CodeValues`]) of the raw codes a
/// `LOW`-bit low plane joined with a `HIGH`-bit high plane holds: the
/// interpretations [`Planes`] codes read.
pub trait ByteValues<const LOW: u32, const HIGH: u32>: Interpretation {
    const VALUES: CodeValues;
}

impl<const LOW: u32, const HIGH: u32> ByteValues<LOW, HIGH> for Unsigned {
    const VALUES: CodeValues = CodeValues::Affine { double: false, offset: 0 };
}

/// Whole bytes are their own two's complement values; narrower codes have
/// none here.
impl<const LOW: u32, const HIGH: u32> ByteValues<LOW, HIGH> for Twos {
    const VALUES: CodeValues = {
        assert!(LOW + HIGH == 8, "two's complement codes of whole bytes");
        CodeValues::Affine { double: false, offset: 0 }
    };
}

impl<const LOW: u32, const HIGH: u32, const C: i32> ByteValues<LOW, HIGH> for Offset<C> {
    const VALUES: CodeValues = {
        assert!(-C >= i8::MIN as i32 && -C <= i8::MAX as i32, "an offset of a byte");
        CodeValues::Affine { double: false, offset: -C as i8 }
    };
}

/// `2 (c - K) + 1` is the doubled code plus `1 - 2 K`.
impl<const LOW: u32, const HIGH: u32, const K: i32> ByteValues<LOW, HIGH> for Odd<K> {
    const VALUES: CodeValues = CodeValues::Affine { double: true, offset: (1 - 2 * K) as i8 };
}

impl<const LOW: u32, const HIGH: u32, const ID: usize> ByteValues<LOW, HIGH> for Table<ID> {
    const VALUES: CodeValues = {
        assert!(LOW + HIGH <= 4, "codebook codes of at most four bits");
        CodeValues::Table(Table::<ID>::VALUES)
    };
}

/// How a code component's codes lie in rows8 panels
/// (`registry::Layout::Rows8`): the bits of its low and high planes, and
/// the joined raw codes' values.
#[derive(Clone, Copy, Debug)]
pub struct PanelCodes {
    pub low: u32,
    pub high: u32,
    pub values: CodeValues,
}

/// How an `mma16` tile's 2-bit or 4-bit lane codes map raw codes to values
/// for the x86 whole-tile dot (`dot_nibble_lanes_tile16`).
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, Debug)]
pub enum NibbleLanes {
    /// Joined raw code `r` (`low` in `{2, 4}`, `high <= 2`) is `r + offset`.
    Affine { low: u32, high: u32, offset: i32 },
    /// 4-bit raw code `r` (`low == 4`, `high == 0`) is `table[r]`, with every
    /// entry satisfying `|table[r]| <= 127` (`iq4xs`, `iq4g32s`).
    Table([i8; 16]),
}

/// A packet's 32 exact integer values: a code component.
pub trait Codes: Copy + Send + Sync + 'static {
    /// The least and the greatest value: the registry's code domain
    /// (`DecodeAxes::codes`), a component's const parameters: the x86 dots'
    /// shift.
    #[cfg(target_arch = "x86_64")]
    const LEAST: i32;
    #[cfg(target_arch = "x86_64")]
    const GREATEST: i32;

    /// How the codes lie in rows8 panels; None for grid codes, whose
    /// entries are none.
    const PANEL: Option<PanelCodes> = None;

    /// Where an `mma16` tile's codes are 2-bit or 4-bit lanes (either affine
    /// `r + offset` with a high plane of at most 2 bits, or a 4-bit codebook
    /// `table[r]` with `|v| <= 127`), which a 16-row tile's quantized dot
    /// reads with no unpermuting (`dot_nibble_lanes_tile16`). None for any
    /// other codes.
    #[cfg(target_arch = "x86_64")]
    const NIBBLE_LANES: Option<NibbleLanes> = None;

    /// The values of packet `at`, in element order.
    ///
    /// # Safety
    /// `at` is a packet of a row.
    unsafe fn values(at: At) -> [i8; PACKET];

    /// The values in registers, values `0..16` then `16..32`.
    ///
    /// # Safety
    /// As [`Codes::values`].
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn neon(at: At) -> [std::arch::aarch64::int8x16_t; 2] {
        use std::arch::aarch64::*;
        let values = unsafe { Self::values(at) };
        unsafe { [vld1q_s8(values.as_ptr()), vld1q_s8(values.as_ptr().add(16))] }
    }

    /// [`Codes::neon`] of packet `at` and the next, `at` the first of a
    /// k-block's two (an even packet of its storage group, which holds whole
    /// k-blocks): one read where a layout keeps a k-block's together
    /// (`mma16`).
    ///
    /// # Safety
    /// As [`Codes::values`], of both packets.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn neon_pair(at: At) -> [[std::arch::aarch64::int8x16_t; 2]; 2] {
        unsafe { [Self::neon(at), Self::neon(at.packet(at.packet + 1))] }
    }

    /// [`Codes::neon_pair`] of the same packet of rows `g` and `g + 8` of
    /// an `mma16` tile (`Row::partners`): one read of their shared bytes
    /// where the codes lie in its lanes.
    ///
    /// # Safety
    /// As [`Codes::neon_pair`], of both rows.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn neon_partners(g: At, partner: At) -> [[[std::arch::aarch64::int8x16_t; 2]; 2]; 2] {
        unsafe { [Self::neon_pair(g), Self::neon_pair(partner)] }
    }

    /// The values in one register.
    ///
    /// # Safety
    /// As [`Codes::values`]; the caller's tier has 256-bit integer vectors.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn x86(at: At) -> std::arch::x86_64::__m256i {
        let values = unsafe { Self::values(at) };
        unsafe { packed_x86::load(values.as_ptr()) }
    }

    /// [`Codes::x86`] of packet `at` and the next, as [`Codes::neon_pair`].
    ///
    /// # Safety
    /// As [`Codes::x86`], of both packets.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn x86_pair(at: At) -> [std::arch::x86_64::__m256i; 2] {
        unsafe { [Self::x86(at), Self::x86(at.packet(at.packet + 1))] }
    }

    /// [`Codes::x86_pair`] of rows `g` and `g + 8`, as
    /// [`Codes::neon_partners`].
    ///
    /// # Safety
    /// As [`Codes::x86_pair`], of both rows.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn x86_partners(g: At, partner: At) -> [[std::arch::x86_64::__m256i; 2]; 2] {
        unsafe { [Self::x86_pair(g), Self::x86_pair(partner)] }
    }

    /// The values minus [`Codes::LEAST`] in one register, as unsigned bytes.
    ///
    /// # Safety
    /// As [`Codes::x86`].
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn x86_shifted(at: At) -> std::arch::x86_64::__m256i {
        use std::arch::x86_64::*;
        unsafe { _mm256_sub_epi8(Self::x86(at), _mm256_set1_epi8(Self::LEAST as i8)) }
    }

    /// [`Codes::x86_pair`] of packet `at` and the next of
    /// [`Codes::MAGNITUDES`] codes, each as its values' magnitudes and their
    /// signs: `[|v|, s]`, `s` a lane all ones where `v` is negative, else 1,
    /// so that `|v| sign(a, s) = v a` exactly. The form the x86 row dots take
    /// them in; other codes have none.
    ///
    /// # Safety
    /// As [`Codes::x86_pair`].
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn x86_signed_pair(at: At) -> [[std::arch::x86_64::__m256i; 2]; 2] {
        let _ = at;
        unreachable!("only magnitude codes (`Codes::MAGNITUDES`) take the signed form")
    }

    /// Whether the codes are magnitudes (at most 128) under lane signs that
    /// [`Codes::x86_signed_pair`] gives apart at no cost: the x86 row dots
    /// then take the magnitudes as unsigned bytes against the activations
    /// signed by the codes, with no shift (`packed_x86::row_shift`).
    #[cfg(target_arch = "x86_64")]
    const MAGNITUDES: bool = false;

    /// Where `x86_records_kblock` dots 8 pre-unpacked grid entries (one
    /// 64-column k-block = 2 packets) directly into 4 half-packet `i32` step
    /// sums `[p0_lo, p0_hi, p1_lo, p1_hi]` of `(values - offset) * activations`,
    /// holds `Some(offset)` (0 for signed-magnitude grids like `iq2xxs`/`iq2xs`/
    /// `iq2s`/`iq3xxs`/`iq3s`, `LEAST` for delta-trit grids like `iq1m`);
    /// `None` for other codes.
    #[cfg(target_arch = "x86_64")]
    const RECORDS_GRID_OFFSET: Option<i32> = None;

    /// `(BYTES, HIGH)` of a `Grid` code's per-entry storage in `Placement::Mma16`
    /// (`grids == true`), where each row of a k-block stores 8 contiguous
    /// `BYTES`-byte low entries and `HIGH` bytes of high bits (`0`, `2`, `4`).
    #[cfg(target_arch = "x86_64")]
    const GRID_ENTRY_LAYOUT: Option<(usize, u32)> = None;

    /// Dot 8 pre-unpacked grid entries (`entries[0..4]` = packet `2*kb`,
    /// `entries[4..8]` = packet `2*kb + 1`) against 64 activation bytes at
    /// `act_ptr`, returning 4 `i32` step sums `[p0_lo, p0_hi, p1_lo, p1_hi]`.
    ///
    /// # Safety
    /// Only called when `RECORDS_GRID_OFFSET.is_some()`; `act_ptr` addresses
    /// 64 readable bytes; the caller's tier has `V`'s features.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn x86_records_kblock<V: Vectors>(_entries: [u32; 8], _act_ptr: *const i8) -> std::arch::x86_64::__m128i {
        unreachable!("only RECORDS_GRID_OFFSET codes implement x86_records_kblock")
    }

    /// AVX-512BW + AVX-512VNNI specialization of [`Self::x86_records_kblock`]
    /// taking pre-loaded `act512` and `neg_act512` (hoisted outside the 16-row
    /// tile loop) and 8 packed `u32` entries in `entries_vec`.
    ///
    /// # Safety
    /// Only called when `RECORDS_GRID_OFFSET.is_some()` and `V::AVX512_VNNI`.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn x86_records_kblock_avx512<V: Vectors>(
        _entries_vec: std::arch::x86_64::__m256i,
        _act512: std::arch::x86_64::__m512i,
        _neg_act512: std::arch::x86_64::__m512i,
    ) -> std::arch::x86_64::__m128i {
        unreachable!("only RECORDS_GRID_OFFSET codes implement x86_records_kblock_avx512")
    }

    /// Whether this code type is an Elastic Trellis representation
    /// (`el4p1..4`, `el6`, `el8`).
    const IS_TRELLIS: bool = false;

    /// Zero-LUT symmetric mid-riser residual bits per weight (`0` for all
    /// non-residual formats, `4` for legacy `el6_legacy`/`el8_legacy`, `5..=8`
    /// for Dual-Bank `el5..el8`).
    const TRELLIS_RESIDUAL_BITS: usize = 0;

    /// Relative scale multiplier applied to `Ue4m3(S_lo_rel)` for residual /
    /// Bank-1 Elastic Trellis formats (`0.0625` for legacy, `1 / (64 << q)`
    /// for Dual-Bank `q = 1..=4`).
    const TRELLIS_REL_SCALE_FACTOR: f32 = 0.0f32;

    /// Decode one 32-value packet's zero-LUT residual codes `q_lo` in
    /// `{-15, -13, ..., +13, +15}` (`el6` and `el8`) from `RowPlaneRole::High`.
    #[inline(always)]
    unsafe fn trellis_residual_values(_at: At) -> [i8; PACKET] {
        unreachable!("only residual Trellis codes implement trellis_residual_values")
    }

    /// Exact integer dot products of one 256-value superblock's residual codes
    /// `q_lo` against `x[0..M]`, returning per-packet sums as `f32`.
    #[inline(always)]
    unsafe fn trellis_residual_block_dots<const STORAGE: usize, const M: usize, V: Vectors>(
        _block: &Block,
        _packets: usize,
        _x: [&Q8Block; M],
    ) -> [[f32; 8]; M] {
        unreachable!("only residual Trellis codes implement trellis_residual_block_dots")
    }

    /// Vectorized full-row F32 decode for Elastic Trellis (`el4p1..4`, `el6`,
    /// `el8`), carrying 10-bit trellis state in registers across all 8 packets
    /// of each 256-value superblock and fusing residual decoding in SIMD.
    #[inline(always)]
    unsafe fn trellis_decode_row<const STORAGE: usize, V: Vectors>(
        _row: &Row,
        _k: usize,
        _out: &mut [f32],
    ) {
        unreachable!("only Trellis codes implement trellis_decode_row")
    }

    /// Vectorized single-packet F32 decode for residual/Dual-Bank Trellis,
    /// computing `s_hi * fma(rel_mult, lo, hi)` bit-identically to the registry.
    #[inline(always)]
    unsafe fn trellis_decode_packet_residual<V: Vectors>(
        _at: At,
        _s_hi: f32,
        _rel_mult: f32,
        _out: &mut [f32; PACKET],
    ) {
        unreachable!("only residual Trellis codes implement trellis_decode_packet_residual")
    }

    /// NEON (`sdot` / `smmla`) multi-row superblock dot products of `R` rows
    /// against `M` activation rows `x`, returning per-row per-activation F32
    /// block sums bit-identical to `Direct::reference`.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn aarch64_trellis_dot_q8_rows<const STORAGE: usize, const R: usize, const M: usize, V: Vectors>(
        _rows: &[Row; R],
        _b: usize,
        _packets: usize,
        _x: [&Q8Block; M],
    ) -> [[f32; M]; R] {
        unreachable!("only Trellis codes implement aarch64_trellis_dot_q8_rows")
    }

    /// NEON (`smmla` / `sdot`) zero-panel tiled Trellis GEMM (`tile_q8`),
    /// decoding each superblock once across all `m` activation rows and fusing
    /// base + residual in registers.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn aarch64_trellis_tile_q8<const STORAGE: usize, V: Vectors, const R: usize>(
        _first: *const u8,
        _geometry: &RowGeometry,
        _n: usize,
        _x: &[Q8Tile<R>],
        _m: usize,
        _k: usize,
        _out: &mut [f32],
    ) {
        unreachable!("only Trellis codes implement aarch64_trellis_tile_q8")
    }

    /// x86_64 (AVX-512 VNNI / AVX-VNNI / AVX2) multi-row superblock dot
    /// products of `R` rows against `M` activation rows `x`, zero `vpgatherdd`,
    /// bit-identical to `Direct::reference`.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn x86_trellis_dot_q8_rows<const STORAGE: usize, const R: usize, const M: usize, V: Vectors>(
        _rows: &[Row; R],
        _b: usize,
        _packets: usize,
        _x: [&Q8Block; M],
    ) -> [[f32; M]; R] {
        unreachable!("only Trellis codes implement x86_trellis_dot_q8_rows")
    }

    /// Full-matrix `M = 1` fast path for Elastic Trellis formats (`Direct::dot_q8_tiles`).
    /// Hoists linear row cursors, `UE4M3_F32` lookup, and register-resident 4-packet /
    /// 4-pair SIMD reductions outside the `b = 0..blocks` loop.
    #[inline(always)]
    unsafe fn trellis_dot_q8_tiles<V: Vectors>(
        _first: *const u8,
        _geometry: &RowGeometry,
        _x: &[Q8Block],
        _k: usize,
        _out: &mut [f32],
    ) -> bool {
        false
    }

    /// x86_64 AVX-512 VNNI zero-panel tiled Trellis GEMM (`tile_q8`),
    /// gathering activation vectors once across 4 weight rows and fusing base
    /// + residual in 512-bit `vpdpbusd` with zero `Panel` or `Steps::Sign`.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn x86_trellis_tile_q8_avx512<const STORAGE: usize, V: Vectors, const R: usize>(
        _first: *const u8,
        _geometry: &RowGeometry,
        _n: usize,
        _x: &[Q8Tile<R>],
        _m: usize,
        _k: usize,
        _out: &mut [f32],
    ) {
        unreachable!("only Trellis codes implement x86_trellis_tile_q8_avx512")
    }
}

/// Codes in a `LOW`-bit low plane and a `HIGH`-bit high plane
/// (`registry::code_planes`), read through interpretation `I`, whose values
/// are the registry's code domain `LEAST..=GREATEST` (`DecodeAxes::codes`):
/// code `i` of a packet is bits `LOW i ..` of the low plane (the low nibble
/// of byte `i / 2` first for 4-bit codes; byte `i` of an 8-bit plane) joined
/// with bits `HIGH i ..` of the high plane shifted to bit `LOW`.
#[derive(Clone, Copy, Debug)]
pub struct Planes<const LOW: u32, const HIGH: u32, I, const LEAST: i32, const GREATEST: i32>(
    PhantomData<I>,
);

/// Lane `t` and slot pair `b` holding column `k` of a 16-column step of an
/// `mma16` codes plane (`Lanes`).
const fn lane_slot(k: usize) -> (usize, usize) {
    ((k % 8) / 2, k / 8 + 2 * (k % 2))
}

/// The packet's raw `bits`-bit codes (`bits` dividing 8) of an `mma16`
/// codes plane, in element order.
#[inline(always)]
unsafe fn lane_codes(lanes: Lanes, bits: usize) -> [u8; PACKET] {
    let mut codes = [0u8; PACKET];
    if lanes.fp4_mma {
        debug_assert_eq!(bits, 4);
        for t in 0..4 {
            let ptr = unsafe { lanes.lane(t).add(lanes.upper as usize * 4) };
            for j in 0..4 {
                let byte = unsafe { *ptr.add(j) };
                codes[8 * t + 2 * j] = byte & 0x0F;
                codes[8 * t + 2 * j + 1] = byte >> 4;
            }
        }
        return codes;
    }
    let mask = ((1u16 << bits) - 1) as u8;
    for (c, code) in codes.iter_mut().enumerate() {
        let (step, (t, b)) = (c / 16, lane_slot(c % 16));
        let bit = bits * (2 * b + lanes.upper as usize);
        let byte = unsafe { *lanes.lane(t).add(bits * step + bit / 8) };
        *code = (byte >> (bit % 8)) & mask;
    }
    codes
}

/// The bytes a code plane `at` lies in keeps together (`At::code`).
#[inline(always)]
fn packet_bytes(at: At, role: RowPlaneRole) -> *const u8 {
    match at.code(role) {
        CodeBytes::Packet(bytes) => bytes,
        CodeBytes::Lanes(_) | CodeBytes::Panel(_) => {
            unreachable!("a code plane keeps its packet together or none does")
        }
    }
}

/// The packet's raw `bits`-bit codes of a rows8 panel from `units`
/// (`CodeBytes::Panel`), in element order.
#[inline(always)]
unsafe fn panel_codes(units: *const u8, bits: usize) -> [u8; PACKET] {
    let (chunk, mask) = (32 / bits, ((1u16 << bits) - 1) as u8);
    // A loop, not `array::from_fn`: that compiles out of line.
    let mut codes = [0u8; PACKET];
    for (c, code) in codes.iter_mut().enumerate() {
        let byte = unsafe { *units.add(c / chunk * 32 + c % 4) };
        *code = (byte >> (c % chunk / 4 * bits)) & mask;
    }
    codes
}

impl<const LOW: u32, const HIGH: u32, I, const LEAST: i32, const GREATEST: i32>
    Planes<LOW, HIGH, I, LEAST, GREATEST>
{
    /// The code domain, whose values fit a signed byte.
    #[cfg(target_arch = "x86_64")]
    const DOMAIN: (i32, i32) = {
        assert!(
            i8::MIN as i32 <= LEAST && LEAST <= GREATEST && GREATEST <= i8::MAX as i32,
            "values fit a signed byte"
        );
        (LEAST, GREATEST)
    };

    /// The packet's raw codes.
    #[inline(always)]
    unsafe fn raw(at: At) -> [u8; PACKET] {
        const {
            assert!(
                matches!(LOW, 1 | 2 | 4) && HIGH <= 2 || LOW == 8 && HIGH == 0,
                "a 1-, 2- or 4-bit low plane and a high plane of at most 2 bits, or an 8-bit plane alone"
            )
        };
        let mut codes = [0u8; PACKET];
        if at.in_lanes() {
            let [low, high] = at.lanes_and_high();
            codes = unsafe { lane_codes(low, LOW as usize) };
            if HIGH > 0 {
                let high = unsafe { lane_codes(high, HIGH as usize) };
                for (code, high) in codes.iter_mut().zip(high) {
                    *code |= high << LOW;
                }
            }
            return codes;
        }
        if let CodeBytes::Panel(low) = at.code(RowPlaneRole::Codes) {
            codes = unsafe { panel_codes(low, LOW as usize) };
            if let (true, CodeBytes::Panel(high)) = (HIGH > 0, at.code(RowPlaneRole::High)) {
                for (code, high) in codes.iter_mut().zip(unsafe { panel_codes(high, HIGH as usize) }) {
                    *code |= high << LOW;
                }
            }
            return codes;
        }
        let mut bytes = [0u8; PACKET];
        unsafe {
            std::ptr::copy_nonoverlapping(
                packet_bytes(at, RowPlaneRole::Codes),
                bytes.as_mut_ptr(),
                4 * LOW as usize,
            )
        };
        // Code `(8 / LOW) i + j` is bits `LOW j ..` of byte `i`.
        if LOW == 8 {
            codes = bytes;
        } else if LOW == 4 {
            for (i, byte) in bytes[..16].iter().enumerate() {
                codes[2 * i] = byte & 15;
                codes[2 * i + 1] = byte >> 4;
            }
        } else if LOW == 2 {
            for (i, byte) in bytes[..8].iter().enumerate() {
                for j in 0..4 {
                    codes[4 * i + j] = (byte >> (2 * j)) & 3;
                }
            }
        } else {
            for (i, byte) in bytes[..4].iter().enumerate() {
                for j in 0..8 {
                    codes[8 * i + j] = (byte >> j) & 1;
                }
            }
        }
        if HIGH > 0 {
            let high_bytes = packet_bytes(at, RowPlaneRole::High);
            let high: u64 = match HIGH {
                1 => u64::from(unsafe { read::<u32>(high_bytes) }),
                _ => unsafe { read(high_bytes) },
            };
            let mask = (1u64 << HIGH) - 1;
            for (i, code) in codes.iter_mut().enumerate() {
                *code |= (((high >> (HIGH as usize * i)) & mask) as u8) << LOW;
            }
        }
        codes
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn raw_neon(at: At) -> [std::arch::aarch64::int8x16_t; 2] {
        const {
            assert!(
                HIGH <= 1 || LOW == 4,
                "a 2-bit high plane joins a nibble low plane"
            )
        };
        if at.in_lanes() {
            let [low, high] = at.lanes_and_high();
            if low.fp4_mma {
                let raw = unsafe { lane_codes(low, LOW as usize) };
                return unsafe {
                    use std::arch::aarch64::*;
                    [vld1q_s8(raw.as_ptr().cast()), vld1q_s8(raw.as_ptr().add(16).cast())]
                };
            }
            let codes = unsafe { packed_neon::lane_codes::<LOW>(low) };
            return match HIGH {
                0 => codes,
                _ => unsafe { packed_neon::with_high::<LOW>(codes, high, HIGH) },
            };
        }
        if let CodeBytes::Panel(low) = at.code(RowPlaneRole::Codes) {
            let codes = unsafe { packed_neon::panel::<LOW>(low) };
            let CodeBytes::Panel(high) = at.code(RowPlaneRole::High) else { return codes };
            return match HIGH {
                0 => codes,
                _ => {
                    let high = unsafe { packed_neon::panel::<HIGH>(high) };
                    [0, 1].map(|half| unsafe {
                        use std::arch::aarch64::*;
                        vorrq_s8(codes[half], vshlq_s8(high[half], vdupq_n_s8(LOW as i8)))
                    })
                }
            };
        }
        let low = packet_bytes(at, RowPlaneRole::Codes);
        let high = || packet_bytes(at, RowPlaneRole::High);
        match HIGH {
            0 => unsafe { packed_neon::codes::<LOW>(low, 0) },
            1 => unsafe { packed_neon::codes::<LOW>(low, read(high())) },
            _ => unsafe { packed_neon::nibbles2(low, high()) },
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn raw_x86(at: At) -> std::arch::x86_64::__m256i {
        const {
            assert!(
                HIGH <= 1 || LOW == 4,
                "a 2-bit high plane joins a nibble low plane"
            )
        };
        if at.in_lanes() {
            let [low, high] = at.lanes_and_high();
            if low.fp4_mma {
                let raw = unsafe { lane_codes(low, LOW as usize) };
                return unsafe { std::arch::x86_64::_mm256_loadu_si256(raw.as_ptr().cast()) };
            }
            let codes = unsafe { packed_x86::lane_codes::<LOW>(low) };
            return match HIGH {
                0 => codes,
                _ => unsafe { packed_x86::with_high::<LOW>(codes, high, HIGH) },
            };
        }
        if let CodeBytes::Panel(low) = at.code(RowPlaneRole::Codes) {
            let codes = unsafe { packed_x86::panel::<LOW>(low) };
            return match (HIGH, at.code(RowPlaneRole::High)) {
                (1 | 2, CodeBytes::Panel(high)) => unsafe {
                    use std::arch::x86_64::*;
                    let high = packed_x86::panel::<HIGH>(high);
                    _mm256_or_si256(codes, _mm256_sll_epi16(high, _mm_cvtsi32_si128(LOW as i32)))
                },
                _ => codes,
            };
        }
        let low = packet_bytes(at, RowPlaneRole::Codes);
        let high = || packet_bytes(at, RowPlaneRole::High);
        match HIGH {
            0 => unsafe { packed_x86::codes::<LOW>(low) },
            1 => unsafe { packed_x86::codes1::<LOW>(low, read(high())) },
            _ => unsafe { packed_x86::nibbles2(low, high()) },
        }
    }

    /// [`Self::raw_neon`] of packet `at` and the next (`Codes::neon_pair`):
    /// an `mma16` k-block's nibble lanes read once (lanes of narrower codes
    /// are read packet by packet, [`packed_neon::lane_codes`]).
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn raw_neon_pair(at: At) -> [[std::arch::aarch64::int8x16_t; 2]; 2] {
        if !at.in_lanes() || LOW != 4 || at.row.mma16.is_some_and(|m| m.fp4_mma) {
            return unsafe { [Self::raw_neon(at), Self::raw_neon(at.packet(at.packet + 1))] };
        }
        let [low, high] = at.lanes_and_high();
        let codes = unsafe { packed_neon::block_nibbles(low) };
        match HIGH {
            0 => codes,
            _ => unsafe {
                [
                    packed_neon::with_high::<LOW>(codes[0], Lanes { half: 0, ..high }, HIGH),
                    packed_neon::with_high::<LOW>(codes[1], Lanes { half: 1, ..high }, HIGH),
                ]
            },
        }
    }

    /// [`Self::raw_x86`] of packet `at` and the next, as
    /// [`Self::raw_neon_pair`].
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn raw_x86_pair(at: At) -> [std::arch::x86_64::__m256i; 2] {
        if !at.in_lanes() || (LOW != 4 && LOW != 2) || at.row.mma16.is_some_and(|m| m.fp4_mma) {
            return unsafe { [Self::raw_x86(at), Self::raw_x86(at.packet(at.packet + 1))] };
        }
        let [low, high] = at.lanes_and_high();
        let codes = if LOW == 4 {
            unsafe { packed_x86::block_nibbles(low) }
        } else {
            unsafe { packed_x86::block_two_bits(low) }
        };
        match HIGH {
            0 => codes,
            _ => unsafe {
                [
                    packed_x86::with_high::<LOW>(codes[0], Lanes { half: 0, ..high }, HIGH),
                    packed_x86::with_high::<LOW>(codes[1], Lanes { half: 1, ..high }, HIGH),
                ]
            },
        }
    }

    /// [`Self::raw_neon_pair`] of rows `g` and `g + 8` (`Codes::neon_partners`):
    /// their shared nibble lanes read once.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn raw_neon_partners(g: At, partner: At) -> [[[std::arch::aarch64::int8x16_t; 2]; 2]; 2] {
        if !g.in_lanes() || LOW != 4 || g.row.mma16.is_some_and(|m| m.fp4_mma) {
            return unsafe { [Self::raw_neon_pair(g), Self::raw_neon_pair(partner)] };
        }
        let [low, high] = g.lanes_and_high();
        let codes = unsafe { packed_neon::block_partners(low) };
        match HIGH {
            0 => codes,
            _ => {
                let [_, partner_high] = partner.lanes_and_high();
                unsafe {
                    [
                        [
                            packed_neon::with_high::<LOW>(codes[0][0], Lanes { half: 0, ..high }, HIGH),
                            packed_neon::with_high::<LOW>(codes[0][1], Lanes { half: 1, ..high }, HIGH),
                        ],
                        [
                            packed_neon::with_high::<LOW>(codes[1][0], Lanes { half: 0, ..partner_high }, HIGH),
                            packed_neon::with_high::<LOW>(codes[1][1], Lanes { half: 1, ..partner_high }, HIGH),
                        ],
                    ]
                }
            }
        }
    }

    /// [`Self::raw_x86_pair`] of rows `g` and `g + 8`, as
    /// [`Self::raw_neon_partners`].
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn raw_x86_partners(g: At, partner: At) -> [[std::arch::x86_64::__m256i; 2]; 2] {
        if !g.in_lanes() || (LOW != 4 && LOW != 2) || g.row.mma16.is_some_and(|m| m.fp4_mma) {
            return unsafe { [Self::raw_x86_pair(g), Self::raw_x86_pair(partner)] };
        }
        let [low, high] = g.lanes_and_high();
        let codes = if LOW == 4 {
            unsafe { packed_x86::block_partners(low) }
        } else {
            unsafe { packed_x86::block_two_bits_partners(low) }
        };
        match HIGH {
            0 => codes,
            _ => {
                let [_, partner_high] = partner.lanes_and_high();
                unsafe {
                    [
                        [
                            packed_x86::with_high::<LOW>(codes[0][0], Lanes { half: 0, ..high }, HIGH),
                            packed_x86::with_high::<LOW>(codes[0][1], Lanes { half: 1, ..high }, HIGH),
                        ],
                        [
                            packed_x86::with_high::<LOW>(codes[1][0], Lanes { half: 0, ..partner_high }, HIGH),
                            packed_x86::with_high::<LOW>(codes[1][1], Lanes { half: 1, ..partner_high }, HIGH),
                        ],
                    ]
                }
            }
        }
    }
}

/// Every shape of the codes is the raw codes read in that shape, then their
/// values (`ByteValues`) applied.
impl<const LOW: u32, const HIGH: u32, I: ByteValues<LOW, HIGH>, const LEAST: i32, const GREATEST: i32> Codes
    for Planes<LOW, HIGH, I, LEAST, GREATEST>
{
    #[cfg(target_arch = "x86_64")]
    const LEAST: i32 = Self::DOMAIN.0;
    #[cfg(target_arch = "x86_64")]
    const GREATEST: i32 = Self::DOMAIN.1;
    const PANEL: Option<PanelCodes> = Some(PanelCodes { low: LOW, high: HIGH, values: I::VALUES });
    #[cfg(target_arch = "x86_64")]
    const NIBBLE_LANES: Option<NibbleLanes> = match I::VALUES {
        CodeValues::Affine { double: false, offset } if (LOW == 4 || LOW == 2) && HIGH <= 2 => {
            Some(NibbleLanes::Affine { low: LOW, high: HIGH, offset: offset as i32 })
        }
        CodeValues::Table(table) if LOW == 4 && HIGH == 0 && -Self::DOMAIN.0 <= 127 && Self::DOMAIN.1 <= 127 => {
            Some(NibbleLanes::Table(table))
        }
        _ => None,
    };

    #[inline(always)]
    unsafe fn values(at: At) -> [i8; PACKET] {
        let raw = unsafe { Self::raw(at) };
        let mut values = [0i8; PACKET];
        for i in 0..PACKET {
            values[i] = I::VALUES.value(raw[i]);
        }
        values
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn neon(at: At) -> [std::arch::aarch64::int8x16_t; 2] {
        let mut codes = unsafe { Self::raw_neon(at) };
        for half in &mut codes {
            *half = unsafe { I::VALUES.neon(*half) };
        }
        codes
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn neon_pair(at: At) -> [[std::arch::aarch64::int8x16_t; 2]; 2] {
        let mut codes = unsafe { Self::raw_neon_pair(at) };
        for half in codes.as_flattened_mut() {
            *half = unsafe { I::VALUES.neon(*half) };
        }
        codes
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn neon_partners(g: At, partner: At) -> [[[std::arch::aarch64::int8x16_t; 2]; 2]; 2] {
        let mut codes = unsafe { Self::raw_neon_partners(g, partner) };
        for half in codes.as_flattened_mut().as_flattened_mut() {
            *half = unsafe { I::VALUES.neon(*half) };
        }
        codes
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn x86(at: At) -> std::arch::x86_64::__m256i {
        unsafe { I::VALUES.x86(Self::raw_x86(at)) }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn x86_pair(at: At) -> [std::arch::x86_64::__m256i; 2] {
        let mut codes = unsafe { Self::raw_x86_pair(at) };
        for packet in &mut codes {
            *packet = unsafe { I::VALUES.x86(*packet) };
        }
        codes
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn x86_partners(g: At, partner: At) -> [[std::arch::x86_64::__m256i; 2]; 2] {
        let mut codes = unsafe { Self::raw_x86_partners(g, partner) };
        for packet in codes.as_flattened_mut() {
            *packet = unsafe { I::VALUES.x86(*packet) };
        }
        codes
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn x86_shifted(at: At) -> std::arch::x86_64::__m256i {
        unsafe { const { I::VALUES.less(Self::LEAST) }.x86(Self::raw_x86(at)) }
    }
}

/// Grid codes (`registry::GridCodes`): entries of grid `GRID` (its position
/// in `tables::GRIDS`), one per eight values, their `BYTES` whole bytes in
/// the codes plane and their `HIGH` further bits in the high plane
/// ([`grid_entries`]). An entry holds `8 / lanes`
/// `INDEX_BITS`-bit point indices, first lowest, then the sign bits of
/// `registry::GridSigns::ALL[SIGNS]`, then delta `D`'s bit. The value at
/// lane `j` of an entry is byte `j % lanes` of its point `j / lanes`,
/// negated by lane sign `j` (a two's complement value where the entry has no
/// signs), then delta `D`'s; the values are the registry's code domain
/// `LEAST..=GREATEST` (`DecodeAxes::codes`).
///
/// A packet's four entries decode to their points and their lane signs and
/// deltas as bytes ([`Grid::parts`]), which the scalar body applies entry by
/// entry and the vector bodies to the whole packet at once, bit for bit
/// alike.
/// 4 KiB signed Elastic trellis LUT (`[-8, +8]` per byte, derived once from
/// `tables::ELASTIC_OFF8_GRID` by subtracting 8 from each unsigned byte).
#[cfg(target_arch = "aarch64")]
#[cfg_attr(target_os = "macos", allow(dead_code))]
pub(crate) static ELASTIC_S8_GRID: [u32; 1024] = {
    let mut out = [0u32; 1024];
    let mut i = 0usize;
    while i < 1024 {
        let b = tables::ELASTIC_OFF8_GRID[i].to_le_bytes();
        out[i] = u32::from_le_bytes([
            b[0].wrapping_sub(8),
            b[1].wrapping_sub(8),
            b[2].wrapping_sub(8),
            b[3].wrapping_sub(8),
        ]);
        i += 1;
    }
    out
};

/// 64 KiB pre-sign-swapped 14-bit Elastic trellis LUT for 128 KiB L1D Apple
/// Silicon cores (`raw = (sgn << 10) | idx`, where byte `j` already holds
/// `±(ELASTIC_OFF8_GRID[idx][j] - 8)` in `[-8, +8]`). Benchmarked +12–27%
/// faster than the 4 KiB LUT across M=1..32 and decode on M4 Max.
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
pub(crate) static ELASTIC_S8_14B: [u32; 16384] = {
    let mut out = [0u32; 16384];
    let mut sgn = 0usize;
    while sgn < 16 {
        let mut idx = 0usize;
        while idx < 1024 {
            let b = tables::ELASTIC_OFF8_GRID[idx].to_le_bytes();
            let mut lanes = [0u8; 4];
            let mut j = 0usize;
            while j < 4 {
                let v = (b[j] as i8) - 8;
                let sv = if ((sgn >> j) & 1) != 0 { -v } else { v };
                lanes[j] = sv as u8;
                j += 1;
            }
            out[(sgn << 10) | idx] = u32::from_le_bytes(lanes);
            idx += 1;
        }
        sgn += 1;
    }
    out
};

/// Single-owner UE4M3 byte -> `f32` decode (used both to populate `UE4M3_F32`
/// and by `scales::Ue4m3::read`). Bit 7 is ignored so callers can index
/// directly by raw byte without masking.
const fn ue4m3_to_f32(byte: u8) -> f32 {
    let raw = byte & 0x7f;
    let exp = (raw >> 3) as u32;
    let man = (raw & 7) as u32;
    if raw == 0x7f {
        f32::from_bits(0x7fc0_0000)
    } else if exp == 0 {
        // mantissa * 2^-9.
        man as f32 * f32::from_bits(0x3b00_0000)
    } else {
        f32::from_bits(((exp + 120) << 23) | (man << 20))
    }
}

/// 1 KiB precomputed `Ue4m3` scale lookup table (`ue4m3_to_f32`).
static UE4M3_F32: [f32; 256] = {
    let mut out = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        out[i] = ue4m3_to_f32(i as u8);
        i += 1;
    }
    out
};

/// Hoisted per-row pointer cursor for linear (`row.mma16.is_none()`) Elastic
/// Trellis rows. Eliminates per-superblock `At::group`, `mma16` checks, `udiv`,
/// and `tile` branches from the `b = 0..blocks` hot loop.
#[derive(Clone, Copy)]
struct TrellisRowCursor {
    c: *const u8,
    h: *const u8,
    sc: *const u8,
    sc1: *const u8,
    su: *const u8,
    rel_delta: usize,
    steps: [usize; 4],
}

impl TrellisRowCursor {
    #[inline(always)]
    fn from_row<const PLANES: usize, const RES_BITS: usize>(row: &Row) -> Self {
        let init0_bytes = (10 * PLANES).div_ceil(8);
        let bank1_planes = RES_BITS.saturating_sub(4);
        let init1_bytes = if bank1_planes > 0 {
            (10 * bank1_planes).div_ceil(8)
        } else {
            0
        };
        let (init0_off, init1_off, s_off, rel_delta) = match row.tile {
            Some((_, r)) => (r * init0_bytes, 8 * init0_bytes + r * init1_bytes, r, 8usize),
            None => (0usize, init0_bytes, 0usize, 1usize),
        };
        Self {
            c: row.planes[0],
            h: row.planes[1],
            sc: row.planes[2].wrapping_add(init0_off),
            sc1: row.planes[2].wrapping_add(init1_off),
            su: row.planes[3].wrapping_add(s_off),
            rel_delta,
            steps: row.steps,
        }
    }

    #[inline(always)]
    unsafe fn next_block<const PLANES: usize, const RES_BITS: usize>(
        &mut self,
    ) -> (*const u8, *const u8, [u32; 4], [u32; 4], f32, f32) {
        let init0_bytes = (10 * PLANES).div_ceil(8);
        let bank1_planes = RES_BITS.saturating_sub(4);
        let init1_bytes = if bank1_planes > 0 {
            (10 * bank1_planes).div_ceil(8)
        } else {
            0
        };
        let rel_mult = if RES_BITS > 4 {
            1.0f32 / ((64usize << (RES_BITS - 4)) as f32)
        } else if RES_BITS > 0 {
            0.0625f32
        } else {
            0.0f32
        };
        unsafe {
            let c_ptr = self.c;
            let h_ptr = self.h;
            let mut init0_bits = 0u64;
            for byte in 0..init0_bytes {
                init0_bits |= u64::from(*self.sc.add(byte)) << (8 * byte);
            }
            let mut carry0 = [0u32; 4];
            for k in 0..PLANES {
                carry0[k] = ((init0_bits >> (10 * k)) & 0x3ff) as u32;
            }
            let mut carry1 = [0u32; 4];
            if bank1_planes > 0 {
                let mut init1_bits = 0u64;
                for byte in 0..init1_bytes {
                    init1_bits |= u64::from(*self.sc1.add(byte)) << (8 * byte);
                }
                for k in 0..bank1_planes {
                    carry1[k] = ((init1_bits >> (10 * k)) & 0x3ff) as u32;
                }
            }
            let scale = *UE4M3_F32.get_unchecked(usize::from(*self.su));
            let scale_lo = if RES_BITS > 0 {
                scale * (*UE4M3_F32.get_unchecked(usize::from(*self.su.add(self.rel_delta))) * rel_mult)
            } else {
                0.0f32
            };
            self.c = self.c.wrapping_add(self.steps[0]);
            if RES_BITS > 0 {
                self.h = self.h.wrapping_add(self.steps[1]);
            }
            self.sc = self.sc.wrapping_add(self.steps[2]);
            if bank1_planes > 0 {
                self.sc1 = self.sc1.wrapping_add(self.steps[2]);
            }
            self.su = self.su.wrapping_add(self.steps[3]);
            (c_ptr, h_ptr, carry0, carry1, scale, scale_lo)
        }
    }
}

/// 4-way parallel AVX-512 horizontal reduction for four `__m512i` dot-product
/// vectors `(d0, d1, d2, d3)`, where each vector's low 8 `i32` lanes sum to
/// packet `p0` and high 8 `i32` lanes sum to packet `p1`.
/// Returns `(lo_sums, hi_sums)` where `lo_sums[i] = sum(d_i[0..8])` and
/// `hi_sums[i] = sum(d_i[8..16])` in 7 vector ops with ZERO scalar extracts.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn avx512_reduce4_pairs(
    d0: std::arch::x86_64::__m512i,
    d1: std::arch::x86_64::__m512i,
    d2: std::arch::x86_64::__m512i,
    d3: std::arch::x86_64::__m512i,
) -> (std::arch::x86_64::__m128i, std::arch::x86_64::__m128i) {
    use std::arch::x86_64::*;
    unsafe {
        let a01 = _mm512_add_epi32(_mm512_unpacklo_epi32(d0, d1), _mm512_unpackhi_epi32(d0, d1));
        let a23 = _mm512_add_epi32(_mm512_unpacklo_epi32(d2, d3), _mm512_unpackhi_epi32(d2, d3));
        let b = _mm512_add_epi32(_mm512_unpacklo_epi64(a01, a23), _mm512_unpackhi_epi64(a01, a23));
        let lo = _mm_add_epi32(_mm512_castsi512_si128(b), _mm512_extracti32x4_epi32::<1>(b));
        let hi = _mm_add_epi32(_mm512_extracti32x4_epi32::<2>(b), _mm512_extracti32x4_epi32::<3>(b));
        (lo, hi)
    }
}

/// Elastic Matryoshka SignSwap trellis codes (`PLANES` in `1..=4`, pre-hashed
/// 4 KiB offset-8 table `GRID` in `tables::GRIDS`). Uses scalar L1D `u32`
/// loads (zero `vpgatherdd`), hoisted linear row cursors, 1 KiB `UE4M3_F32`
/// lookup, single-shift sign extraction / `kmovq` on AVX-512, 4 KiB L1-pinned
/// `ELASTIC_S8_GRID` on NEON, and register-resident `sdot`/`smmla`/`vpdpbusd`
/// inner loops across `M=1..512`.
#[derive(Clone, Copy, Debug)]
pub struct Trellis<
    const PLANES: usize,
    const RES_BITS: usize,
    const GRID: usize,
    const LEAST: i32,
    const GREATEST: i32,
>;

impl<
        const PLANES: usize,
        const RES_BITS: usize,
        const GRID: usize,
        const LEAST: i32,
        const GREATEST: i32,
    > Trellis<PLANES, RES_BITS, GRID, LEAST, GREATEST>
{
    const IS_DUAL_BANK: bool = RES_BITS > 4;
    const BANK1_PLANES: usize = RES_BITS.saturating_sub(4);
    const INIT0_BYTES: usize = (10 * PLANES).div_ceil(8);
    const INIT1_BYTES: usize = if Self::BANK1_PLANES > 0 {
        (10 * Self::BANK1_PLANES).div_ceil(8)
    } else {
        0
    };
    const HIGH_PKT_BYTES: usize = if Self::IS_DUAL_BANK {
        4 * Self::BANK1_PLANES
    } else {
        4 * RES_BITS
    };
    #[cfg(target_arch = "x86_64")]
    const OFFSET: u8 = (8 * ((1usize << PLANES) - 1)) as u8;
    #[cfg(target_arch = "x86_64")]
    const OFFSET_LO: u8 = if Self::IS_DUAL_BANK {
        (8 * ((1usize << Self::BANK1_PLANES) - 1)) as u8
    } else if RES_BITS == 4 {
        15
    } else if RES_BITS == 2 {
        3
    } else {
        0
    };
    const REL_SCALE_FACTOR: f32 = if Self::IS_DUAL_BANK {
        1.0f32 / ((64usize << Self::BANK1_PLANES) as f32)
    } else if RES_BITS > 0 {
        0.0625f32
    } else {
        0.0f32
    };
    const POINTS: &'static [u32] = match tables::GRIDS[GRID].points {
        tables::GridPoints::Lanes4(points) => {
            assert!(points.len() >= 1024, "Elastic trellis LUT must cover 10-bit states");
            let mut i = 0;
            while i < 1024 {
                assert!(
                    points[i] == tables::ELASTIC_OFF8_GRID[i],
                    "Elastic trellis grid must match ELASTIC_OFF8_GRID"
                );
                i += 1;
            }
            points
        }
        tables::GridPoints::Lanes8(_) => panic!("Elastic trellis table is 4-lane"),
    };

    #[inline(always)]
    fn init_ptr(at: At, is_bank1: bool) -> *const u8 {
        if !is_bank1 {
            at.field(RowPlaneRole::Scales, 0, Self::INIT0_BYTES * 8).0
        } else {
            let base = at.plane(RowPlaneRole::Scales);
            match at.row.tile {
                Some((_, r)) => base.wrapping_add(8 * Self::INIT0_BYTES + r * Self::INIT1_BYTES),
                None => base.wrapping_add(Self::INIT0_BYTES),
            }
        }
    }

    #[inline(always)]
    unsafe fn load_init_carry(ptr: *const u8, planes: usize, init_bytes: usize) -> [u32; 4] {
        let mut init_bits = 0u64;
        for b in 0..init_bytes {
            init_bits |= u64::from(unsafe { *ptr.add(b) }) << (8 * b);
        }
        let mut carry = [0u32; 4];
        for k in 0..planes {
            carry[k] = ((init_bits >> (10 * k)) & 0x3ff) as u32;
        }
        carry
    }

    /// Load a superblock's initial 10-bit trellis state per plane for Bank 0
    /// (and Bank 1 when `IS_DUAL_BANK`), plus `(scale, scale_lo)`.
    #[inline(always)]
    unsafe fn load_superblock_meta(at0: At) -> ([u32; 4], [u32; 4], f32, f32) {
        let carry0 = unsafe { Self::load_init_carry(Self::init_ptr(at0, false), PLANES, Self::INIT0_BYTES) };
        let carry1 = if Self::IS_DUAL_BANK {
            unsafe { Self::load_init_carry(Self::init_ptr(at0, true), Self::BANK1_PLANES, Self::INIT1_BYTES) }
        } else {
            [0u32; 4]
        };
        let s_ptr = at0.field(RowPlaneRole::Supers, 0, 8).0;
        let scale = unsafe { *UE4M3_F32.get_unchecked(usize::from(*s_ptr)) };
        let scale_lo = if RES_BITS > 0 {
            let r_ptr = at0.field(RowPlaneRole::Supers, 1, 8).0;
            scale * (unsafe { *UE4M3_F32.get_unchecked(usize::from(*r_ptr)) } * Self::REL_SCALE_FACTOR)
        } else {
            0.0f32
        };
        (carry0, carry1, scale, scale_lo)
    }

    #[inline(always)]
    unsafe fn load_bank_packet<const P: usize>(at: At, role: RowPlaneRole, is_bank1: bool) -> ([u32; 4], [u32; 4]) {
        let pkt = packet_bytes(at, role);
        let mut words = [0u32; 4];
        for k in 0..P {
            words[k] = unsafe { pkt.add(4 * k).cast::<u32>().read_unaligned() }.to_le();
        }
        let carry = if at.packet == 0 {
            let init_bytes = (10 * P).div_ceil(8);
            unsafe { Self::load_init_carry(Self::init_ptr(at, is_bank1), P, init_bytes) }
        } else {
            let prev = packet_bytes(at.packet(at.packet - 1), role);
            let mut c = [0u32; 4];
            for k in 0..P {
                c[k] = unsafe { prev.add(4 * k).cast::<u32>().read_unaligned() }.to_le() & 0x3ff;
            }
            c
        };
        (words, carry)
    }

    /// Scalar unsigned offset-8 SWAR decode for any `P` (`1..=4`) trellis planes.
    #[inline(always)]
    unsafe fn decode_bank_scalar<const P: usize>(words: &[u32; 4], carry: &[u32; 4]) -> [i8; PACKET] {
        let base = Self::POINTS.as_ptr();
        let offset = (8 * ((1usize << P) - 1)) as u8;
        let mut uacc = [0u64; 4];
        for k in 0..P {
            let stream = (u64::from(carry[k]) << 32) | u64::from(words[k]);
            let rev = ((stream >> 10) as u32).swap_bytes();
            let signs = ((rev >> 4) & 0x0f0f_0f0f) | ((rev & 0x0f0f_0f0f) << 4);
            let pts = unsafe {
                [
                    u64::from(*base.add(((stream >> 28) & 0x3ff) as usize))
                        | (u64::from(*base.add(((stream >> 24) & 0x3ff) as usize)) << 32),
                    u64::from(*base.add(((words[k] >> 20) & 0x3ff) as usize))
                        | (u64::from(*base.add(((words[k] >> 16) & 0x3ff) as usize)) << 32),
                    u64::from(*base.add(((words[k] >> 12) & 0x3ff) as usize))
                        | (u64::from(*base.add(((words[k] >> 8) & 0x3ff) as usize)) << 32),
                    u64::from(*base.add(((words[k] >> 4) & 0x3ff) as usize))
                        | (u64::from(*base.add((words[k] & 0x3ff) as usize)) << 32),
                ]
            };
            for pair in 0..4 {
                let b = pts[pair];
                let s = u64::from((signs >> (8 * pair)) & 0xff);
                let spread = s.wrapping_mul(0x0101_0101_0101_0101) & 0x8040_2010_0804_0201;
                let m = ((spread.wrapping_add(0x7f7f_7f7f_7f7f_7f7f) >> 7) & 0x0101_0101_0101_0101) * 0xff;
                let pk = (b & !m) | (0x1010_1010_1010_1010u64.wrapping_sub(b) & m);
                uacc[pair] = if k == 0 { pk } else { (uacc[pair] << 1).wrapping_add(pk) };
            }
        }
        let mut out = [0i8; PACKET];
        for pair in 0..4 {
            let bytes = uacc[pair].to_le_bytes();
            for lane in 0..8 {
                out[8 * pair + lane] = bytes[lane].wrapping_sub(offset) as i8;
            }
        }
        out
    }

    /// Decode one 32-value packet of `P` trellis planes into two NEON
    /// `int8x16_t` vectors (`[-offset, +offset]`), updating `carry` in place.
    /// Shared primitive for Bank 0 (`P = PLANES`) and Bank 1 (`P = BANK1_PLANES`).
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn neon_decode_packet_n<const P: usize>(
        pkt: *const u8,
        carry: &mut [u32; 4],
    ) -> [std::arch::aarch64::int8x16_t; 2] {
        use std::arch::aarch64::*;
        unsafe {
            #[cfg(target_os = "macos")]
            {
                let base = ELASTIC_S8_14B.as_ptr();
                let mut acc0 = vdupq_n_s8(0);
                let mut acc1 = vdupq_n_s8(0);
                for k in 0..P {
                    let w = pkt.add(4 * k).cast::<u32>().read_unaligned().to_le();
                    let stream = (u64::from(carry[k]) << 32) | u64::from(w);
                    carry[k] = w & 0x3ff;
                    let p0 = u64::from(*base.add(((stream >> 28) & 0x3fff) as usize))
                        | (u64::from(*base.add(((stream >> 24) & 0x3fff) as usize)) << 32);
                    let p1 = u64::from(*base.add(((stream >> 20) & 0x3fff) as usize))
                        | (u64::from(*base.add(((stream >> 16) & 0x3fff) as usize)) << 32);
                    let p2 = u64::from(*base.add(((w >> 12) & 0x3fff) as usize))
                        | (u64::from(*base.add(((w >> 8) & 0x3fff) as usize)) << 32);
                    let p3 = u64::from(*base.add(((w >> 4) & 0x3fff) as usize))
                        | (u64::from(*base.add((w & 0x3fff) as usize)) << 32);
                    let pk0 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(p0), vcreate_u64(p1)));
                    let pk1 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(p2), vcreate_u64(p3)));
                    if k == 0 {
                        acc0 = pk0;
                        acc1 = pk1;
                    } else {
                        acc0 = vaddq_s8(vaddq_s8(acc0, acc0), pk0);
                        acc1 = vaddq_s8(vaddq_s8(acc1, acc1), pk1);
                    }
                }
                [acc0, acc1]
            }
            #[cfg(not(target_os = "macos"))]
            {
                let base = ELASTIC_S8_GRID.as_ptr();
                const IDX0: [u8; 16] = [3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2];
                const IDX1: [u8; 16] = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0];
                const BITS: [u8; 16] = [
                    0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08,
                    0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08,
                ];
                let idx0 = vld1q_u8(IDX0.as_ptr());
                let idx1 = vld1q_u8(IDX1.as_ptr());
                let bits = vld1q_u8(BITS.as_ptr());
                let mut acc0 = vdupq_n_s8(0);
                let mut acc1 = vdupq_n_s8(0);
                for k in 0..P {
                    let w = pkt.add(4 * k).cast::<u32>().read_unaligned().to_le();
                    let stream = (u64::from(carry[k]) << 32) | u64::from(w);
                    carry[k] = w & 0x3ff;
                    let p0 = u64::from(*base.add(((stream >> 28) & 0x3ff) as usize))
                        | (u64::from(*base.add(((stream >> 24) & 0x3ff) as usize)) << 32);
                    let p1 = u64::from(*base.add(((w >> 20) & 0x3ff) as usize))
                        | (u64::from(*base.add(((w >> 16) & 0x3ff) as usize)) << 32);
                    let p2 = u64::from(*base.add(((w >> 12) & 0x3ff) as usize))
                        | (u64::from(*base.add(((w >> 8) & 0x3ff) as usize)) << 32);
                    let p3 = u64::from(*base.add(((w >> 4) & 0x3ff) as usize))
                        | (u64::from(*base.add((w & 0x3ff) as usize)) << 32);
                    let b0 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(p0), vcreate_u64(p1)));
                    let b1 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(p2), vcreate_u64(p3)));
                    let sw = vreinterpretq_u8_u32(vdupq_n_u32((stream >> 10) as u32));
                    let m0 = vtstq_u8(vqtbl1q_u8(sw, idx0), bits);
                    let m1 = vtstq_u8(vqtbl1q_u8(sw, idx1), bits);
                    let pk0 = vbslq_s8(m0, vnegq_s8(b0), b0);
                    let pk1 = vbslq_s8(m1, vnegq_s8(b1), b1);
                    if k == 0 {
                        acc0 = pk0;
                        acc1 = pk1;
                    } else {
                        acc0 = vaddq_s8(vaddq_s8(acc0, acc0), pk0);
                        acc1 = vaddq_s8(vaddq_s8(acc1, acc1), pk1);
                    }
                }
                [acc0, acc1]
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn neon_decode_packet(
        pkt: *const u8,
        carry: &mut [u32; 4],
    ) -> [std::arch::aarch64::int8x16_t; 2] {
        unsafe { Self::neon_decode_packet_n::<PLANES>(pkt, carry) }
    }

    /// Decode and `sdot` one packet against `act_ptr` (32 bytes) on NEON,
    /// returning `(hi_dot_4s, lo_dot_4s)` completely in registers.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn neon_sdot_pkt(
        c_ptr: *const u8,
        h_ptr: *const u8,
        act_ptr: *const i8,
        carry0: &mut [u32; 4],
        carry1: &mut [u32; 4],
    ) -> (std::arch::aarch64::int32x4_t, std::arch::aarch64::int32x4_t) {
        use std::arch::aarch64::*;
        unsafe {
            let zero = vdupq_n_s32(0);
            let [w0, w1] = Self::neon_decode_packet(c_ptr, carry0);
            let a0 = vld1q_s8(act_ptr);
            let a1 = vld1q_s8(act_ptr.add(16));
            let dh = packed_neon::sdot(packed_neon::sdot(zero, w0, a0), w1, a1);
            let dl = if RES_BITS > 0 {
                let [q0, q1] = Self::neon_decode_residual(h_ptr, carry1);
                packed_neon::sdot(packed_neon::sdot(zero, q0, a0), q1, a1)
            } else {
                zero
            };
            (dh, dl)
        }
    }

    /// Decode and `sdot` 4 contiguous packets starting at `(c_ptr, h_ptr, act_ptr)`
    /// on NEON with ZERO stack arrays (`dh0..dh3` stay in registers), returning
    /// `(exact_hi_4s, exact_lo_4s)` reduced via `vpaddq_s32`.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn neon_sdot_4pkts(
        c_ptr: *const u8,
        h_ptr: *const u8,
        act_ptr: *const i8,
        carry0: &mut [u32; 4],
        carry1: &mut [u32; 4],
    ) -> (std::arch::aarch64::int32x4_t, std::arch::aarch64::int32x4_t) {
        use std::arch::aarch64::*;
        let c_step = 4 * PLANES;
        let h_step = Self::HIGH_PKT_BYTES;
        unsafe {
            let (dh0, dl0) = Self::neon_sdot_pkt(c_ptr, h_ptr, act_ptr, carry0, carry1);
            let (dh1, dl1) = Self::neon_sdot_pkt(c_ptr.add(c_step), h_ptr.add(h_step), act_ptr.add(PACKET), carry0, carry1);
            let (dh2, dl2) = Self::neon_sdot_pkt(c_ptr.add(2 * c_step), h_ptr.add(2 * h_step), act_ptr.add(2 * PACKET), carry0, carry1);
            let (dh3, dl3) = Self::neon_sdot_pkt(c_ptr.add(3 * c_step), h_ptr.add(3 * h_step), act_ptr.add(3 * PACKET), carry0, carry1);
            let hi = vpaddq_s32(vpaddq_s32(dh0, dh1), vpaddq_s32(dh2, dh3));
            let lo = if RES_BITS > 0 {
                vpaddq_s32(vpaddq_s32(dl0, dl1), vpaddq_s32(dl2, dl3))
            } else {
                vdupq_n_s32(0)
            };
            (hi, lo)
        }
    }

    /// Decode one 32-value packet's refinement bank (Dual-Bank `TrellisBank(q)`
    /// or legacy zero-LUT odd residual) on NEON.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn neon_decode_residual(
        rptr: *const u8,
        carry1: &mut [u32; 4],
    ) -> [std::arch::aarch64::int8x16_t; 2] {
        use std::arch::aarch64::*;
        unsafe {
            if Self::IS_DUAL_BANK {
                match Self::BANK1_PLANES {
                    1 => Self::neon_decode_packet_n::<1>(rptr, carry1),
                    2 => Self::neon_decode_packet_n::<2>(rptr, carry1),
                    3 => Self::neon_decode_packet_n::<3>(rptr, carry1),
                    4 => Self::neon_decode_packet_n::<4>(rptr, carry1),
                    _ => unreachable!(),
                }
            } else if RES_BITS == 4 {
                let raw = vld1q_u8(rptr);
                let lo = vandq_u8(raw, vdupq_n_u8(0x0f));
                let hi = vshrq_n_u8::<4>(raw);
                let u0 = vzip1q_u8(lo, hi);
                let u1 = vzip2q_u8(lo, hi);
                let roff = vdupq_n_s8(15);
                [
                    vsubq_s8(vreinterpretq_s8_u8(vshlq_n_u8::<1>(u0)), roff),
                    vsubq_s8(vreinterpretq_s8_u8(vshlq_n_u8::<1>(u1)), roff),
                ]
            } else if RES_BITS == 2 {
                let raw = vld1_u8(rptr);
                let m3 = vdup_n_u8(0x03);
                let c0 = vand_u8(raw, m3);
                let c1 = vand_u8(vshr_n_u8::<2>(raw), m3);
                let c2 = vand_u8(vshr_n_u8::<4>(raw), m3);
                let c3 = vshr_n_u8::<6>(raw);
                let p01 = vcombine_u8(vzip1_u8(c0, c1), vzip2_u8(c0, c1));
                let p23 = vcombine_u8(vzip1_u8(c2, c3), vzip2_u8(c2, c3));
                let u0 = vreinterpretq_u8_u16(vzip1q_u16(
                    vreinterpretq_u16_u8(p01),
                    vreinterpretq_u16_u8(p23),
                ));
                let u1 = vreinterpretq_u8_u16(vzip2q_u16(
                    vreinterpretq_u16_u8(p01),
                    vreinterpretq_u16_u8(p23),
                ));
                let roff = vdupq_n_s8(3);
                [
                    vsubq_s8(vreinterpretq_s8_u8(vshlq_n_u8::<1>(u0)), roff),
                    vsubq_s8(vreinterpretq_s8_u8(vshlq_n_u8::<1>(u1)), roff),
                ]
            } else {
                [vdupq_n_s8(0), vdupq_n_s8(0)]
            }
        }
    }

    /// Decode one 32-value packet's `P` trellis planes into unsigned offset
    /// bytes `[0 .. 2*offset]` in a 256-bit AVX2 vector, updating `carry`.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn avx2_decode_packet_u8_n<const P: usize>(
        pkt: *const u8,
        carry: &mut [u32; 4],
    ) -> std::arch::x86_64::__m256i {
        use std::arch::x86_64::*;
        unsafe {
            let base = Self::POINTS.as_ptr();
            let sixteen = _mm256_set1_epi8(16);
            let mut acc = _mm256_setzero_si256();
            for k in 0..P {
                let w = pkt.add(4 * k).cast::<u32>().read_unaligned().to_le();
                let stream = (u64::from(carry[k]) << 32) | u64::from(w);
                carry[k] = w & 0x3ff;
                let p0 = u64::from(*base.add(((stream >> 28) & 0x3ff) as usize))
                    | (u64::from(*base.add(((stream >> 24) & 0x3ff) as usize)) << 32);
                let p1 = u64::from(*base.add(((w >> 20) & 0x3ff) as usize))
                    | (u64::from(*base.add(((w >> 16) & 0x3ff) as usize)) << 32);
                let p2 = u64::from(*base.add(((w >> 12) & 0x3ff) as usize))
                    | (u64::from(*base.add(((w >> 8) & 0x3ff) as usize)) << 32);
                let p3 = u64::from(*base.add(((w >> 4) & 0x3ff) as usize))
                    | (u64::from(*base.add((w & 0x3ff) as usize)) << 32);
                let b = _mm256_set_epi64x(p3 as i64, p2 as i64, p1 as i64, p0 as i64);
                let rev = ((stream >> 10) as u32).swap_bytes();
                let signs = ((rev >> 4) & 0x0f0f_0f0f) | ((rev & 0x0f0f_0f0f) << 4);
                let m = packed_x86::lane_masks(signs);
                let pk = _mm256_blendv_epi8(b, _mm256_sub_epi8(sixteen, b), m);
                acc = if k == 0 {
                    pk
                } else {
                    _mm256_add_epi8(_mm256_add_epi8(acc, acc), pk)
                };
            }
            acc
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn avx2_decode_packet_u8(
        pkt: *const u8,
        carry: &mut [u32; 4],
    ) -> std::arch::x86_64::__m256i {
        unsafe { Self::avx2_decode_packet_u8_n::<PLANES>(pkt, carry) }
    }

    /// Decode two packets (`p0`, and `p1` if `has_p1`) of `P` trellis planes
    /// into 64 unsigned offset bytes `[0 .. 2*offset]` in a 512-bit ZMM register.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn avx512_decode_pair_u8_n<const P: usize>(
        pkt0: *const u8,
        pkt1: *const u8,
        has_p1: bool,
        carry: &mut [u32; 4],
    ) -> std::arch::x86_64::__m512i {
        use std::arch::x86_64::*;
        unsafe {
            let base = Self::POINTS.as_ptr();
            let sixteen = _mm512_set1_epi8(16);
            let mut acc = _mm512_setzero_si512();
            for k in 0..P {
                let w0 = pkt0.add(4 * k).cast::<u32>().read_unaligned().to_le();
                let w1 = if has_p1 {
                    pkt1.add(4 * k).cast::<u32>().read_unaligned().to_le()
                } else {
                    0u32
                };
                let s0 = (u64::from(carry[k]) << 32) | u64::from(w0);
                let c1 = w0 & 0x3ff;
                let s1 = (u64::from(c1) << 32) | u64::from(w1);
                carry[k] = w1 & 0x3ff;

                let p0 = u64::from(*base.add(((s0 >> 28) & 0x3ff) as usize))
                    | (u64::from(*base.add(((s0 >> 24) & 0x3ff) as usize)) << 32);
                let p1 = u64::from(*base.add(((w0 >> 20) & 0x3ff) as usize))
                    | (u64::from(*base.add(((w0 >> 16) & 0x3ff) as usize)) << 32);
                let p2 = u64::from(*base.add(((w0 >> 12) & 0x3ff) as usize))
                    | (u64::from(*base.add(((w0 >> 8) & 0x3ff) as usize)) << 32);
                let p3 = u64::from(*base.add(((w0 >> 4) & 0x3ff) as usize))
                    | (u64::from(*base.add((w0 & 0x3ff) as usize)) << 32);

                let (p4, p5, p6, p7) = if has_p1 {
                    (
                        u64::from(*base.add(((s1 >> 28) & 0x3ff) as usize))
                            | (u64::from(*base.add(((s1 >> 24) & 0x3ff) as usize)) << 32),
                        u64::from(*base.add(((w1 >> 20) & 0x3ff) as usize))
                            | (u64::from(*base.add(((w1 >> 16) & 0x3ff) as usize)) << 32),
                        u64::from(*base.add(((w1 >> 12) & 0x3ff) as usize))
                            | (u64::from(*base.add(((w1 >> 8) & 0x3ff) as usize)) << 32),
                        u64::from(*base.add(((w1 >> 4) & 0x3ff) as usize))
                            | (u64::from(*base.add((w1 & 0x3ff) as usize)) << 32),
                    )
                } else {
                    (0u64, 0u64, 0u64, 0u64)
                };

                let b = _mm512_set_epi64(
                    p7 as i64, p6 as i64, p5 as i64, p4 as i64,
                    p3 as i64, p2 as i64, p1 as i64, p0 as i64,
                );
                let s01 = ((s0 >> 10) & 0xffff_ffff) | (((s1 >> 10) & 0xffff_ffff) << 32);
                let rev = s01.swap_bytes().rotate_right(32);
                let sign_k64: __mmask64 =
                    ((rev >> 4) & 0x0f0f_0f0f_0f0f_0f0f) | ((rev & 0x0f0f_0f0f_0f0f_0f0f) << 4);
                let pk = _mm512_mask_sub_epi8(b, sign_k64, sixteen, b);
                acc = if k == 0 {
                    pk
                } else {
                    _mm512_add_epi8(_mm512_add_epi8(acc, acc), pk)
                };
            }
            acc
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn avx512_decode_pair_u8(
        pkt0: *const u8,
        pkt1: *const u8,
        has_p1: bool,
        carry: &mut [u32; 4],
    ) -> std::arch::x86_64::__m512i {
        unsafe { Self::avx512_decode_pair_u8_n::<PLANES>(pkt0, pkt1, has_p1, carry) }
    }

    /// Decode 64 refinement unsigned offset bytes (Dual-Bank `TrellisBank(q)` or
    /// legacy `2*c`) from `(r0, r1)` into a 512-bit ZMM register for `vpdpbusd`.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn avx512_decode_residual_pair_u8(
        r0: *const u8,
        r1: *const u8,
        has_p1: bool,
        carry1: &mut [u32; 4],
    ) -> std::arch::x86_64::__m512i {
        use std::arch::x86_64::*;
        unsafe {
            if Self::IS_DUAL_BANK {
                match Self::BANK1_PLANES {
                    1 => Self::avx512_decode_pair_u8_n::<1>(r0, r1, has_p1, carry1),
                    2 => Self::avx512_decode_pair_u8_n::<2>(r0, r1, has_p1, carry1),
                    3 => Self::avx512_decode_pair_u8_n::<3>(r0, r1, has_p1, carry1),
                    4 => Self::avx512_decode_pair_u8_n::<4>(r0, r1, has_p1, carry1),
                    _ => unreachable!(),
                }
            } else if RES_BITS == 4 {
                let v0 = _mm_loadu_si128(r0.cast());
                let v1 = if has_p1 { _mm_loadu_si128(r1.cast()) } else { _mm_setzero_si128() };
                let raw256 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(v0), v1);
                let m0f = _mm256_set1_epi8(0x0f);
                let lo256 = _mm256_and_si256(raw256, m0f);
                let hi256 = _mm256_and_si256(_mm256_srli_epi16::<4>(raw256), m0f);
                let u_lo = _mm256_unpacklo_epi8(lo256, hi256);
                let u_hi = _mm256_unpackhi_epi8(lo256, hi256);
                let p0_256 = _mm256_permute2x128_si256::<0x20>(u_lo, u_hi);
                let p1_256 = _mm256_permute2x128_si256::<0x31>(u_lo, u_hi);
                let nib512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(p0_256), p1_256);
                _mm512_add_epi8(nib512, nib512)
            } else if RES_BITS == 2 {
                let w0 = r0.cast::<u64>().read_unaligned() as i64;
                let w1 = if has_p1 { r1.cast::<u64>().read_unaligned() as i64 } else { 0i64 };
                let raw128 = _mm_set_epi64x(w1, w0);
                let m03 = _mm_set1_epi8(0x03);
                let c0 = _mm_and_si128(raw128, m03);
                let c1 = _mm_and_si128(_mm_srli_epi16::<2>(raw128), m03);
                let c2 = _mm_and_si128(_mm_srli_epi16::<4>(raw128), m03);
                let c3 = _mm_and_si128(_mm_srli_epi16::<6>(raw128), m03);
                let p01_lo = _mm_unpacklo_epi8(c0, c1);
                let p01_hi = _mm_unpackhi_epi8(c0, c1);
                let p23_lo = _mm_unpacklo_epi8(c2, c3);
                let p23_hi = _mm_unpackhi_epi8(c2, c3);
                let q0 = _mm_unpacklo_epi16(p01_lo, p23_lo);
                let q1 = _mm_unpackhi_epi16(p01_lo, p23_lo);
                let q2 = _mm_unpacklo_epi16(p01_hi, p23_hi);
                let q3 = _mm_unpackhi_epi16(p01_hi, p23_hi);
                let lo256 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(q0), q1);
                let hi256 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(q2), q3);
                let v512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo256), hi256);
                _mm512_add_epi8(v512, v512)
            } else {
                _mm512_setzero_si512()
            }
        }
    }

    /// Decode 32 refinement unsigned offset bytes (Dual-Bank `TrellisBank(q)` or
    /// legacy `2*c`) into a 256-bit AVX2 vector.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn avx2_decode_residual_u8(
        ptr: *const u8,
        carry1: &mut [u32; 4],
    ) -> std::arch::x86_64::__m256i {
        use std::arch::x86_64::*;
        unsafe {
            if Self::IS_DUAL_BANK {
                match Self::BANK1_PLANES {
                    1 => Self::avx2_decode_packet_u8_n::<1>(ptr, carry1),
                    2 => Self::avx2_decode_packet_u8_n::<2>(ptr, carry1),
                    3 => Self::avx2_decode_packet_u8_n::<3>(ptr, carry1),
                    4 => Self::avx2_decode_packet_u8_n::<4>(ptr, carry1),
                    _ => unreachable!(),
                }
            } else if RES_BITS == 4 {
                let raw = _mm_loadu_si128(ptr.cast());
                let m0f = _mm_set1_epi8(0x0f);
                let lo = _mm_and_si128(raw, m0f);
                let hi = _mm_and_si128(_mm_srli_epi16::<4>(raw), m0f);
                let u0 = _mm_unpacklo_epi8(lo, hi);
                let u1 = _mm_unpackhi_epi8(lo, hi);
                let nib = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(u0), u1);
                _mm256_add_epi8(nib, nib)
            } else if RES_BITS == 2 {
                let w0 = ptr.cast::<u64>().read_unaligned() as i64;
                let raw = _mm_cvtsi64_si128(w0);
                let m03 = _mm_set1_epi8(0x03);
                let c0 = _mm_and_si128(raw, m03);
                let c1 = _mm_and_si128(_mm_srli_epi16::<2>(raw), m03);
                let c2 = _mm_and_si128(_mm_srli_epi16::<4>(raw), m03);
                let c3 = _mm_and_si128(_mm_srli_epi16::<6>(raw), m03);
                let p01 = _mm_unpacklo_epi8(c0, c1);
                let p23 = _mm_unpacklo_epi8(c2, c3);
                let u0 = _mm_unpacklo_epi16(p01, p23);
                let u1 = _mm_unpackhi_epi16(p01, p23);
                let v = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(u0), u1);
                _mm256_add_epi8(v, v)
            } else {
                _mm256_setzero_si256()
            }
        }
    }

    /// Vertical 16-weight-row AVX-512 packet decode of `P` trellis planes into
    /// `out` (`8 x __m512i`), shared by Bank 0 (`PLANES`) and Bank 1 (`BANK1_PLANES`).
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn avx512_decode_16rows_packet_n<const P: usize>(
        c_ptrs: &[*const u8; 16],
        carry: &mut [[u32; 16]; 4],
        out: &mut [std::arch::x86_64::__m512i; 8],
    ) {
        use std::arch::x86_64::*;
        #[repr(C, align(64))]
        struct AlignedBuf([[u64; 8]; 8]);
        unsafe {
            let base = Self::POINTS.as_ptr();
            let sixteen = _mm512_set1_epi8(16);
            let shuf_b0 = _mm512_broadcast_i32x4(_mm_setr_epi8(
                0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12,
            ));
            let bit_mask = _mm512_set1_epi32(0x0804_0201);
            let mut buf = AlignedBuf([[0u64; 8]; 8]);
            let mut sm_arr = [0u64; 8];
            for k in 0..P {
                for pair in 0..8usize {
                    let r0 = 2 * pair;
                    let r1 = r0 + 1;
                    let w0 = c_ptrs[r0].add(4 * k).cast::<u32>().read_unaligned().to_le();
                    let w1 = c_ptrs[r1].add(4 * k).cast::<u32>().read_unaligned().to_le();
                    let s0 = (u64::from(carry[k][r0]) << 32) | u64::from(w0);
                    let s1 = (u64::from(carry[k][r1]) << 32) | u64::from(w1);
                    carry[k][r0] = w0 & 0x3ff;
                    carry[k][r1] = w1 & 0x3ff;
                    sm_arr[pair] = ((s0 >> 10) & 0xffff_ffff) | (((s1 >> 10) & 0xffff_ffff) << 32);
                    buf.0[0][pair] = u64::from(*base.add(((s0 >> 28) & 0x3ff) as usize))
                        | (u64::from(*base.add(((s1 >> 28) & 0x3ff) as usize)) << 32);
                    buf.0[1][pair] = u64::from(*base.add(((s0 >> 24) & 0x3ff) as usize))
                        | (u64::from(*base.add(((s1 >> 24) & 0x3ff) as usize)) << 32);
                    buf.0[2][pair] = u64::from(*base.add(((w0 >> 20) & 0x3ff) as usize))
                        | (u64::from(*base.add(((w1 >> 20) & 0x3ff) as usize)) << 32);
                    buf.0[3][pair] = u64::from(*base.add(((w0 >> 16) & 0x3ff) as usize))
                        | (u64::from(*base.add(((w1 >> 16) & 0x3ff) as usize)) << 32);
                    buf.0[4][pair] = u64::from(*base.add(((w0 >> 12) & 0x3ff) as usize))
                        | (u64::from(*base.add(((w1 >> 12) & 0x3ff) as usize)) << 32);
                    buf.0[5][pair] = u64::from(*base.add(((w0 >> 8) & 0x3ff) as usize))
                        | (u64::from(*base.add(((w1 >> 8) & 0x3ff) as usize)) << 32);
                    buf.0[6][pair] = u64::from(*base.add(((w0 >> 4) & 0x3ff) as usize))
                        | (u64::from(*base.add(((w1 >> 4) & 0x3ff) as usize)) << 32);
                    buf.0[7][pair] = u64::from(*base.add((w0 & 0x3ff) as usize))
                        | (u64::from(*base.add((w1 & 0x3ff) as usize)) << 32);
                }
                let sm_v = _mm512_loadu_si512(sm_arr.as_ptr().cast());
                for s in 0..8usize {
                    let b = _mm512_load_si512(buf.0[s].as_ptr().cast());
                    let sgn_s = match s {
                        0 => _mm512_srli_epi32::<28>(sm_v),
                        1 => _mm512_srli_epi32::<24>(sm_v),
                        2 => _mm512_srli_epi32::<20>(sm_v),
                        3 => _mm512_srli_epi32::<16>(sm_v),
                        4 => _mm512_srli_epi32::<12>(sm_v),
                        5 => _mm512_srli_epi32::<8>(sm_v),
                        6 => _mm512_srli_epi32::<4>(sm_v),
                        _ => sm_v,
                    };
                    let mask64 = _mm512_test_epi8_mask(_mm512_shuffle_epi8(sgn_s, shuf_b0), bit_mask);
                    let pk = _mm512_mask_sub_epi8(b, mask64, sixteen, b);
                    out[s] = if k == 0 {
                        pk
                    } else {
                        _mm512_add_epi8(_mm512_add_epi8(out[s], out[s]), pk)
                    };
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn avx512_decode_16rows_packet(
        c_ptrs: &[*const u8; 16],
        carry: &mut [[u32; 16]; 4],
        out: &mut [std::arch::x86_64::__m512i; 8],
    ) {
        unsafe { Self::avx512_decode_16rows_packet_n::<PLANES>(c_ptrs, carry, out) }
    }

    /// Vertical 16-weight-row AVX-512 refinement decode into `out` (`8 x __m512i`).
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn avx512_decode_16rows_residual_packet(
        h_ptrs: &[*const u8; 16],
        carry1: &mut [[u32; 16]; 4],
        out: &mut [std::arch::x86_64::__m512i; 8],
    ) {
        unsafe {
            if Self::IS_DUAL_BANK {
                match Self::BANK1_PLANES {
                    1 => Self::avx512_decode_16rows_packet_n::<1>(h_ptrs, carry1, out),
                    2 => Self::avx512_decode_16rows_packet_n::<2>(h_ptrs, carry1, out),
                    3 => Self::avx512_decode_16rows_packet_n::<3>(h_ptrs, carry1, out),
                    4 => Self::avx512_decode_16rows_packet_n::<4>(h_ptrs, carry1, out),
                    _ => unreachable!(),
                }
            } else {
                for s in 0..8usize {
                    out[s] = Self::avx512_decode_16rows_residual_step(h_ptrs, s);
                }
            }
        }
    }

    /// Vertical 16-weight-row AVX-512 legacy residual unpack for 4-column step `s` (`0..8`).
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn avx512_decode_16rows_residual_step(
        h_ptrs: &[*const u8; 16],
        s: usize,
    ) -> std::arch::x86_64::__m512i {
        use std::arch::x86_64::*;
        unsafe {
            if RES_BITS == 4 {
                let mut raw_arr = [0u64; 8];
                let off = 2 * s;
                for pair in 0..8usize {
                    let r0 = 2 * pair;
                    let a = u64::from(h_ptrs[r0].add(off).cast::<u16>().read_unaligned().to_le());
                    let b = u64::from(h_ptrs[r0 + 1].add(off).cast::<u16>().read_unaligned().to_le());
                    raw_arr[pair] = a | (b << 32);
                }
                let raw = _mm512_loadu_si512(raw_arr.as_ptr().cast());
                let shuf = _mm512_broadcast_i32x4(_mm_setr_epi8(
                    0, -1, 1, -1, 4, -1, 5, -1, 8, -1, 9, -1, 12, -1, 13, -1,
                ));
                let t0 = _mm512_shuffle_epi8(raw, shuf);
                let lo = _mm512_and_si512(t0, _mm512_set1_epi32(0x0f0f_0f0f));
                let hi = _mm512_slli_epi32::<4>(_mm512_and_si512(t0, _mm512_set1_epi32(0xf0f0_f0f0u32 as i32)));
                let nib = _mm512_or_si512(lo, hi);
                _mm512_add_epi8(nib, nib)
            } else if RES_BITS == 2 {
                let mut raw_arr = [0u64; 8];
                for pair in 0..8usize {
                    let r0 = 2 * pair;
                    raw_arr[pair] = u64::from(*h_ptrs[r0].add(s)) | (u64::from(*h_ptrs[r0 + 1].add(s)) << 32);
                }
                let raw = _mm512_loadu_si512(raw_arr.as_ptr().cast());
                let t0 = _mm512_or_si512(raw, _mm512_slli_epi32::<6>(raw));
                let t1 = _mm512_or_si512(_mm512_slli_epi32::<12>(raw), _mm512_slli_epi32::<18>(raw));
                let codes = _mm512_and_si512(_mm512_or_si512(t0, t1), _mm512_set1_epi32(0x0303_0303));
                _mm512_add_epi8(codes, codes)
            } else {
                _mm512_setzero_si512()
            }
        }
    }

    /// Resolve packet `local`'s `Codes` and `High` pointers for row `row` in
    /// superblock `at0` without per-packet placement branches when linear.
    #[inline(always)]
    unsafe fn packet_ptrs(
        at0: At,
        codes_base: *const u8,
        codes_stride: usize,
        high_base: *const u8,
        high_stride: usize,
        linear: bool,
        contiguous: bool,
        local: usize,
    ) -> (*const u8, *const u8) {
        if contiguous {
            (
                codes_base.wrapping_add(local * 4 * PLANES),
                if RES_BITS > 0 { high_base.wrapping_add(local * Self::HIGH_PKT_BYTES) } else { std::ptr::null() },
            )
        } else if linear {
            (
                codes_base.wrapping_add(local * codes_stride),
                if RES_BITS > 0 { high_base.wrapping_add(local * high_stride) } else { std::ptr::null() },
            )
        } else {
            let at = at0.packet(local);
            (
                packet_bytes(at, RowPlaneRole::Codes),
                if RES_BITS > 0 { packet_bytes(at, RowPlaneRole::High) } else { std::ptr::null() },
            )
        }
    }
}

impl<
        const PLANES: usize,
        const RES_BITS: usize,
        const GRID: usize,
        const LEAST: i32,
        const GREATEST: i32,
    > Codes for Trellis<PLANES, RES_BITS, GRID, LEAST, GREATEST>
{
    const IS_TRELLIS: bool = true;
    const TRELLIS_RESIDUAL_BITS: usize = RES_BITS;
    const TRELLIS_REL_SCALE_FACTOR: f32 = Self::REL_SCALE_FACTOR;
    #[cfg(target_arch = "x86_64")]
    const LEAST: i32 = LEAST;
    #[cfg(target_arch = "x86_64")]
    const GREATEST: i32 = GREATEST;

    #[inline(always)]
    unsafe fn trellis_residual_values(at: At) -> [i8; PACKET] {
        if Self::IS_DUAL_BANK {
            return match Self::BANK1_PLANES {
                1 => {
                    let (w, c) = unsafe { Self::load_bank_packet::<1>(at, RowPlaneRole::High, true) };
                    unsafe { Self::decode_bank_scalar::<1>(&w, &c) }
                }
                2 => {
                    let (w, c) = unsafe { Self::load_bank_packet::<2>(at, RowPlaneRole::High, true) };
                    unsafe { Self::decode_bank_scalar::<2>(&w, &c) }
                }
                3 => {
                    let (w, c) = unsafe { Self::load_bank_packet::<3>(at, RowPlaneRole::High, true) };
                    unsafe { Self::decode_bank_scalar::<3>(&w, &c) }
                }
                4 => {
                    let (w, c) = unsafe { Self::load_bank_packet::<4>(at, RowPlaneRole::High, true) };
                    unsafe { Self::decode_bank_scalar::<4>(&w, &c) }
                }
                _ => unreachable!(),
            };
        }
        let mut out = [0i8; PACKET];
        let ptr = packet_bytes(at, RowPlaneRole::High);
        if RES_BITS == 2 {
            for b in 0..8usize {
                let byte = unsafe { *ptr.add(b) };
                for j in 0..4usize {
                    let c = ((byte >> (2 * j)) & 0x3) as i8;
                    out[4 * b + j] = (c << 1) - 3;
                }
            }
        } else if RES_BITS == 4 {
            for b in 0..16usize {
                let byte = unsafe { *ptr.add(b) };
                let c0 = (byte & 0xf) as i8;
                let c1 = (byte >> 4) as i8;
                out[2 * b] = (c0 << 1) - 15;
                out[2 * b + 1] = (c1 << 1) - 15;
            }
        }
        out
    }

    #[inline(always)]
    unsafe fn trellis_residual_block_dots<const STORAGE: usize, const M: usize, V: Vectors>(
        block: &Block,
        packets: usize,
        x: [&Q8Block; M],
    ) -> [[f32; 8]; M] {
        let mut exact = [[0.0f32; 8]; M];
        let mut carry1 = if Self::IS_DUAL_BANK && packets > 0 {
            let at0 = block.at::<STORAGE>(0);
            unsafe { Self::load_init_carry(Self::init_ptr(at0, true), Self::BANK1_PLANES, Self::INIT1_BYTES) }
        } else {
            [0u32; 4]
        };
        for local in packets_of(packets) {
            let at = block.at::<STORAGE>(local);
            #[cfg(target_arch = "aarch64")]
            if V::QUANTIZED_DOTS >= 1 {
                unsafe {
                    use std::arch::aarch64::*;
                    let [q0, q1] = Self::neon_decode_residual(packet_bytes(at, RowPlaneRole::High), &mut carry1);
                    for m in 0..M {
                        let a_ptr = x[m].codes.as_ptr().add(PACKET * local);
                        let a0 = vld1q_s8(a_ptr);
                        let a1 = vld1q_s8(a_ptr.add(16));
                        let acc = packed_neon::sdot(packed_neon::sdot(vdupq_n_s32(0), q0, a0), q1, a1);
                        exact[m][local] = vaddvq_s32(acc) as f32;
                    }
                }
            } else {
                let q = unsafe { Self::trellis_residual_values(at) };
                for m in 0..M {
                    let act = &x[m].codes[PACKET * local..PACKET * (local + 1)];
                    let mut sum = 0i32;
                    for i in 0..PACKET {
                        sum += i32::from(q[i]) * i32::from(act[i]);
                    }
                    exact[m][local] = sum as f32;
                }
            }
            #[cfg(target_arch = "x86_64")]
            if V::QUANTIZED_DOTS >= 1 {
                unsafe {
                    use std::arch::x86_64::*;
                    let q2_256 = Self::avx2_decode_residual_u8(packet_bytes(at, RowPlaneRole::High), &mut carry1);
                    let offset_lo = i32::from(Self::OFFSET_LO);
                    let use_unsigned_lo =
                        V::QUANTIZED_DOTS == 2 || !Self::IS_DUAL_BANK || Self::BANK1_PLANES <= 3;
                    let ones = _mm256_set1_epi16(1);
                    let off_lo_v = _mm256_set1_epi8(Self::OFFSET_LO as i8);
                    for m in 0..M {
                        let act = _mm256_loadu_si256(x[m].codes.as_ptr().add(PACKET * local).cast());
                        let exact_lo = if use_unsigned_lo {
                            let prod32 = if V::QUANTIZED_DOTS == 2 {
                                packed_x86::dpbusd::<V>(_mm256_setzero_si256(), q2_256, act)
                            } else {
                                _mm256_madd_epi16(_mm256_maddubs_epi16(q2_256, act), ones)
                            };
                            let act_sum = i32::from(x[m].sums[2 * local]) + i32::from(x[m].sums[2 * local + 1]);
                            packed_x86::sum(prod32) - offset_lo * act_sum
                        } else {
                            let lo_s8 = _mm256_sub_epi8(q2_256, off_lo_v);
                            let prod32 = _mm256_madd_epi16(
                                _mm256_maddubs_epi16(_mm256_abs_epi8(lo_s8), _mm256_sign_epi8(act, lo_s8)),
                                ones,
                            );
                            packed_x86::sum(prod32)
                        };
                        exact[m][local] = exact_lo as f32;
                    }
                }
            } else {
                let q = unsafe { Self::trellis_residual_values(at) };
                for m in 0..M {
                    let act = &x[m].codes[PACKET * local..PACKET * (local + 1)];
                    let mut sum = 0i32;
                    for i in 0..PACKET {
                        sum += i32::from(q[i]) * i32::from(act[i]);
                    }
                    exact[m][local] = sum as f32;
                }
            }
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            {
                let _ = &mut carry1;
                let q = unsafe { Self::trellis_residual_values(at) };
                for m in 0..M {
                    let act = &x[m].codes[PACKET * local..PACKET * (local + 1)];
                    let mut sum = 0i32;
                    for i in 0..PACKET {
                        sum += i32::from(q[i]) * i32::from(act[i]);
                    }
                    exact[m][local] = sum as f32;
                }
            }
        }
        exact
    }

    #[inline(always)]
    unsafe fn trellis_decode_packet_residual<V: Vectors>(
        at: At,
        s_hi: f32,
        rel_mult: f32,
        out: &mut [f32; PACKET],
    ) {
        let mut carry1 = if Self::IS_DUAL_BANK {
            match Self::BANK1_PLANES {
                1 => unsafe { Self::load_bank_packet::<1>(at, RowPlaneRole::High, true).1 },
                2 => unsafe { Self::load_bank_packet::<2>(at, RowPlaneRole::High, true).1 },
                3 => unsafe { Self::load_bank_packet::<3>(at, RowPlaneRole::High, true).1 },
                4 => unsafe { Self::load_bank_packet::<4>(at, RowPlaneRole::High, true).1 },
                _ => unreachable!(),
            }
        } else {
            [0u32; 4]
        };
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let hi = Self::neon(at);
            let lo = Self::neon_decode_residual(packet_bytes(at, RowPlaneRole::High), &mut carry1);
            let vshi = vdupq_n_f32(s_hi);
            let vrel = vdupq_n_f32(rel_mult);
            for half in 0..2 {
                let hi_lo = vmovl_s8(vget_low_s8(hi[half]));
                let hi_hi = vmovl_s8(vget_high_s8(hi[half]));
                let lo_lo = vmovl_s8(vget_low_s8(lo[half]));
                let lo_hi = vmovl_s8(vget_high_s8(lo[half]));
                let hs = [
                    vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_lo))),
                    vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi_lo))),
                    vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_hi))),
                    vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi_hi))),
                ];
                let ls = [
                    vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_lo))),
                    vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo_lo))),
                    vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_hi))),
                    vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo_hi))),
                ];
                let dst = out.as_mut_ptr().add(16 * half);
                for q in 0..4 {
                    vst1q_f32(dst.add(4 * q), vmulq_f32(vshi, vfmaq_f32(hs[q], vrel, ls[q])));
                }
            }
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if V::TIER.vector_bytes() == 64 {
            use std::arch::x86_64::*;
            unsafe {
                let hi = Self::x86(at);
                let lo_u8 = Self::avx2_decode_residual_u8(packet_bytes(at, RowPlaneRole::High), &mut carry1);
                let roff = _mm256_set1_epi8(Self::OFFSET_LO as i8);
                let lo = _mm256_sub_epi8(lo_u8, roff);
                let vshi = _mm512_set1_ps(s_hi);
                let vrel = _mm512_set1_ps(rel_mult);
                let h0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(hi)));
                let h1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256::<1>(hi)));
                let l0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(lo)));
                let l1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256::<1>(lo)));
                _mm512_storeu_ps(out.as_mut_ptr(), _mm512_mul_ps(vshi, _mm512_fmadd_ps(vrel, l0, h0)));
                _mm512_storeu_ps(out.as_mut_ptr().add(16), _mm512_mul_ps(vshi, _mm512_fmadd_ps(vrel, l1, h1)));
            }
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if V::QUANTIZED_DOTS >= 1 {
            use std::arch::x86_64::*;
            unsafe {
                let hi = Self::x86(at);
                let lo_u8 = Self::avx2_decode_residual_u8(packet_bytes(at, RowPlaneRole::High), &mut carry1);
                let roff = _mm256_set1_epi8(Self::OFFSET_LO as i8);
                let lo = _mm256_sub_epi8(lo_u8, roff);
                let vshi = _mm256_set1_ps(s_hi);
                let vrel = _mm256_set1_ps(rel_mult);
                let hi_lo = _mm256_castsi256_si128(hi);
                let hi_hi = _mm256_extracti128_si256::<1>(hi);
                let lo_lo = _mm256_castsi256_si128(lo);
                let lo_hi = _mm256_extracti128_si256::<1>(lo);
                let dst = out.as_mut_ptr();
                let h0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_lo));
                let l0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_lo));
                _mm256_storeu_ps(dst, _mm256_mul_ps(vshi, _mm256_fmadd_ps(vrel, l0, h0)));
                let h1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi_lo)));
                let l1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo_lo)));
                _mm256_storeu_ps(dst.add(8), _mm256_mul_ps(vshi, _mm256_fmadd_ps(vrel, l1, h1)));
                let h2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_hi));
                let l2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_hi));
                _mm256_storeu_ps(dst.add(16), _mm256_mul_ps(vshi, _mm256_fmadd_ps(vrel, l2, h2)));
                let h3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi_hi)));
                let l3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo_hi)));
                _mm256_storeu_ps(dst.add(24), _mm256_mul_ps(vshi, _mm256_fmadd_ps(vrel, l3, h3)));
            }
            return;
        }
        #[allow(unreachable_code)]
        {
            let _ = &mut carry1;
            let hi = unsafe { Self::values(at) };
            let lo = unsafe { Self::trellis_residual_values(at) };
            for i in 0..PACKET {
                out[i] = rel_mult.mul_add(f32::from(lo[i]), f32::from(hi[i])) * s_hi;
            }
        }
    }

    #[inline(always)]
    unsafe fn trellis_decode_row<const STORAGE: usize, V: Vectors>(
        row: &Row,
        k: usize,
        out: &mut [f32],
    ) {
        let blocks = k.div_ceil(Q8_BLOCK);
        let linear = row.mma16.is_none();
        let contiguous = linear && row.packet_steps[0] == 4 * PLANES;
        let codes_stride = row.packet_steps[0];
        let high_stride = row.packet_steps[1];

        for b in 0..blocks {
            let packets = block_packets(b, k).len();
            let at0 = At::group(row, b);
            let mut carry = unsafe {
                Self::load_init_carry(Self::init_ptr(at0, false), PLANES, Self::INIT0_BYTES)
            };
            let mut carry1 = if Self::IS_DUAL_BANK {
                unsafe {
                    Self::load_init_carry(
                        Self::init_ptr(at0, true),
                        Self::BANK1_PLANES,
                        Self::INIT1_BYTES,
                    )
                }
            } else {
                [0u32; 4]
            };
            let s_hi = unsafe {
                *UE4M3_F32.get_unchecked(usize::from(*at0.field(RowPlaneRole::Supers, 0, 8).0))
            };
            let rel_mult = if RES_BITS > 0 {
                let r_ptr = at0.field(RowPlaneRole::Supers, 1, 8).0;
                unsafe { *UE4M3_F32.get_unchecked(usize::from(*r_ptr)) * Self::REL_SCALE_FACTOR }
            } else {
                0.0f32
            };
            let codes_base = at0.planes[0];
            let high_base = at0.planes[1];

            #[cfg(target_arch = "aarch64")]
            {
                use std::arch::aarch64::*;
                unsafe {
                    let vshi = vdupq_n_f32(s_hi);
                    let vrel = vdupq_n_f32(rel_mult);
                    let mut tmp = [0.0f32; PACKET];
                    for local in 0..packets {
                        let (pkt, rptr) = Self::packet_ptrs(
                            at0, codes_base, codes_stride, high_base, high_stride, linear, contiguous, local,
                        );
                        let hi = Self::neon_decode_packet(pkt, &mut carry);
                        let col = b * Q8_BLOCK + local * PACKET;
                        let rem = (k - col).min(PACKET);
                        let dst = if rem == PACKET {
                            out.as_mut_ptr().add(col)
                        } else {
                            tmp.as_mut_ptr()
                        };
                        if RES_BITS > 0 {
                            let lo = Self::neon_decode_residual(rptr, &mut carry1);
                            for half in 0..2 {
                                let hi_lo = vmovl_s8(vget_low_s8(hi[half]));
                                let hi_hi = vmovl_s8(vget_high_s8(hi[half]));
                                let lo_lo = vmovl_s8(vget_low_s8(lo[half]));
                                let lo_hi = vmovl_s8(vget_high_s8(lo[half]));
                                let hs = [
                                    vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_lo))),
                                    vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi_lo))),
                                    vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_hi))),
                                    vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi_hi))),
                                ];
                                let ls = [
                                    vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_lo))),
                                    vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo_lo))),
                                    vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_hi))),
                                    vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo_hi))),
                                ];
                                let d = dst.add(16 * half);
                                for q in 0..4 {
                                    vst1q_f32(d.add(4 * q), vmulq_f32(vshi, vfmaq_f32(hs[q], vrel, ls[q])));
                                }
                            }
                        } else {
                            for half in 0..2 {
                                packed_neon::scaled_store(hi[half], s_hi, dst.add(16 * half));
                            }
                        }
                        if rem < PACKET {
                            out[col..col + rem].copy_from_slice(&tmp[..rem]);
                        }
                    }
                }
                continue;
            }

            #[cfg(target_arch = "x86_64")]
            if V::TIER.vector_bytes() == 64 {
                use std::arch::x86_64::*;
                unsafe {
                    let vshi = _mm512_set1_ps(s_hi);
                    let vrel = _mm512_set1_ps(rel_mult);
                    let off_v = _mm512_set1_epi8(Self::OFFSET as i8);
                    let roff_v = _mm512_set1_epi8(Self::OFFSET_LO as i8);
                    let mut tmp = [0.0f32; 2 * PACKET];
                    let pairs = packets.div_ceil(2);
                    for pair in 0..pairs {
                        let p0 = 2 * pair;
                        let p1 = p0 + 1;
                        let has_p1 = p1 < packets;
                        let (pkt0, r0) = Self::packet_ptrs(
                            at0, codes_base, codes_stride, high_base, high_stride, linear, contiguous, p0,
                        );
                        let (pkt1, r1) = if has_p1 {
                            Self::packet_ptrs(
                                at0, codes_base, codes_stride, high_base, high_stride, linear, contiguous, p1,
                            )
                        } else {
                            (std::ptr::null(), std::ptr::null())
                        };
                        let hi_s8 = _mm512_sub_epi8(
                            Self::avx512_decode_pair_u8(pkt0, pkt1, has_p1, &mut carry),
                            off_v,
                        );
                        let lo_s8 = if RES_BITS > 0 {
                            _mm512_sub_epi8(
                                Self::avx512_decode_residual_pair_u8(r0, r1, has_p1, &mut carry1),
                                roff_v,
                            )
                        } else {
                            _mm512_setzero_si512()
                        };
                        let col = b * Q8_BLOCK + p0 * PACKET;
                        let want = if has_p1 { (k - col).min(2 * PACKET) } else { (k - col).min(PACKET) };
                        let full_pair = has_p1 && want == 2 * PACKET;
                        let dst = if full_pair { out.as_mut_ptr().add(col) } else { tmp.as_mut_ptr() };

                        let h0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(hi_s8)));
                        let h1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32::<1>(hi_s8)));
                        if RES_BITS > 0 {
                            let l0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(lo_s8)));
                            let l1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32::<1>(lo_s8)));
                            _mm512_storeu_ps(dst, _mm512_mul_ps(vshi, _mm512_fmadd_ps(vrel, l0, h0)));
                            _mm512_storeu_ps(dst.add(16), _mm512_mul_ps(vshi, _mm512_fmadd_ps(vrel, l1, h1)));
                            if has_p1 {
                                let h2 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32::<2>(hi_s8)));
                                let h3 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32::<3>(hi_s8)));
                                let l2 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32::<2>(lo_s8)));
                                let l3 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32::<3>(lo_s8)));
                                _mm512_storeu_ps(dst.add(32), _mm512_mul_ps(vshi, _mm512_fmadd_ps(vrel, l2, h2)));
                                _mm512_storeu_ps(dst.add(48), _mm512_mul_ps(vshi, _mm512_fmadd_ps(vrel, l3, h3)));
                            }
                        } else {
                            _mm512_storeu_ps(dst, _mm512_mul_ps(vshi, h0));
                            _mm512_storeu_ps(dst.add(16), _mm512_mul_ps(vshi, h1));
                            if has_p1 {
                                let h2 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32::<2>(hi_s8)));
                                let h3 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32::<3>(hi_s8)));
                                _mm512_storeu_ps(dst.add(32), _mm512_mul_ps(vshi, h2));
                                _mm512_storeu_ps(dst.add(48), _mm512_mul_ps(vshi, h3));
                            }
                        }
                        if !full_pair {
                            out[col..col + want].copy_from_slice(&tmp[..want]);
                        }
                    }
                }
                continue;
            }

            #[cfg(target_arch = "x86_64")]
            if V::QUANTIZED_DOTS >= 1 {
                use std::arch::x86_64::*;
                unsafe {
                    let vshi = _mm256_set1_ps(s_hi);
                    let vrel = _mm256_set1_ps(rel_mult);
                    let off_v = _mm256_set1_epi8(Self::OFFSET as i8);
                    let roff_v = _mm256_set1_epi8(Self::OFFSET_LO as i8);
                    let mut tmp = [0.0f32; PACKET];
                    for local in 0..packets {
                        let (pkt, rptr) = Self::packet_ptrs(
                            at0, codes_base, codes_stride, high_base, high_stride, linear, contiguous, local,
                        );
                        let hi = _mm256_sub_epi8(Self::avx2_decode_packet_u8(pkt, &mut carry), off_v);
                        let lo = if RES_BITS > 0 {
                            _mm256_sub_epi8(Self::avx2_decode_residual_u8(rptr, &mut carry1), roff_v)
                        } else {
                            _mm256_setzero_si256()
                        };
                        let col = b * Q8_BLOCK + local * PACKET;
                        let rem = (k - col).min(PACKET);
                        let dst = if rem == PACKET { out.as_mut_ptr().add(col) } else { tmp.as_mut_ptr() };
                        let hi_lo = _mm256_castsi256_si128(hi);
                        let hi_hi = _mm256_extracti128_si256::<1>(hi);
                        let lo_lo = _mm256_castsi256_si128(lo);
                        let lo_hi = _mm256_extracti128_si256::<1>(lo);
                        let hs = [
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_lo)),
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi_lo))),
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_hi)),
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi_hi))),
                        ];
                        if RES_BITS > 0 {
                            let ls = [
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_lo)),
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo_lo))),
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_hi)),
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo_hi))),
                            ];
                            for q in 0..4 {
                                _mm256_storeu_ps(dst.add(8 * q), _mm256_mul_ps(vshi, _mm256_fmadd_ps(vrel, ls[q], hs[q])));
                            }
                        } else {
                            for q in 0..4 {
                                _mm256_storeu_ps(dst.add(8 * q), _mm256_mul_ps(vshi, hs[q]));
                            }
                        }
                        if rem < PACKET {
                            out[col..col + rem].copy_from_slice(&tmp[..rem]);
                        }
                    }
                }
                continue;
            }

            #[allow(unreachable_code)]
            {
                let _ = (&mut carry, &mut carry1);
                let mut tmp = [0.0f32; PACKET];
                for local in 0..packets {
                    let at = at0.packet(local);
                    let hi = unsafe { Self::values(at) };
                    let lo = if RES_BITS > 0 { unsafe { Self::trellis_residual_values(at) } } else { [0i8; PACKET] };
                    let col = b * Q8_BLOCK + local * PACKET;
                    let rem = (k - col).min(PACKET);
                    for i in 0..rem {
                        tmp[i] = if RES_BITS > 0 {
                            rel_mult.mul_add(f32::from(lo[i]), f32::from(hi[i])) * s_hi
                        } else {
                            s_hi * f32::from(hi[i])
                        };
                    }
                    out[col..col + rem].copy_from_slice(&tmp[..rem]);
                }
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn aarch64_trellis_dot_q8_rows<const STORAGE: usize, const R: usize, const M: usize, V: Vectors>(
        rows: &[Row; R],
        b: usize,
        packets: usize,
        x: [&Q8Block; M],
    ) -> [[f32; M]; R] {
        use std::arch::aarch64::*;
        let mut out = [[0.0f32; M]; R];
        if packets == 0 {
            return out;
        }
        let linear = rows[0].mma16.is_none();
        let contiguous = linear && rows[0].packet_steps[0] == 4 * PLANES;
        let codes_stride = rows[0].packet_steps[0];
        let high_stride = rows[0].packet_steps[1];

        unsafe {
            let zero = vdupq_n_s32(0);

            // Fast path 1: `M == 1` full superblock (`packets == 8`, contiguous `rows8`/`rows16`).
            // Processes 1 row's 8 packets at a time with ZERO stack `dh[p]` array and ZERO GPR spills!
            if M == 1 && packets == 8 && contiguous {
                let x0 = x[0];
                let act_base = x0.codes.as_ptr();
                let d_arr = x0.d;

                for r in 0..R {
                    let at0 = At::group(&rows[r], b);
                    let (mut carry, mut carry1, scale, scale_lo) = Self::load_superblock_meta(at0);
                    let c_base = at0.planes[0];
                    let h_base = at0.planes[1];
                    let vscale = vdupq_n_f32(scale);
                    let vscale_lo = vdupq_n_f32(scale_lo);
                    let mut sum = 0.0f32;

                    let (exact_hi0, exact_lo0) =
                        Self::neon_sdot_4pkts(c_base, h_base, act_base, &mut carry, &mut carry1);
                    let mut t0 = vmulq_f32(vscale, vcvtq_f32_s32(exact_hi0));
                    if RES_BITS > 0 {
                        t0 = vfmaq_f32(t0, vscale_lo, vcvtq_f32_s32(exact_lo0));
                    }
                    sum = d_arr[0].mul_add(vgetq_lane_f32::<0>(t0), sum);
                    sum = d_arr[1].mul_add(vgetq_lane_f32::<1>(t0), sum);
                    sum = d_arr[2].mul_add(vgetq_lane_f32::<2>(t0), sum);
                    sum = d_arr[3].mul_add(vgetq_lane_f32::<3>(t0), sum);

                    let (exact_hi1, exact_lo1) = Self::neon_sdot_4pkts(
                        c_base.add(4 * 4 * PLANES),
                        h_base.add(4 * Self::HIGH_PKT_BYTES),
                        act_base.add(4 * PACKET),
                        &mut carry,
                        &mut carry1,
                    );
                    let mut t1 = vmulq_f32(vscale, vcvtq_f32_s32(exact_hi1));
                    if RES_BITS > 0 {
                        t1 = vfmaq_f32(t1, vscale_lo, vcvtq_f32_s32(exact_lo1));
                    }
                    sum = d_arr[4].mul_add(vgetq_lane_f32::<0>(t1), sum);
                    sum = d_arr[5].mul_add(vgetq_lane_f32::<1>(t1), sum);
                    sum = d_arr[6].mul_add(vgetq_lane_f32::<2>(t1), sum);
                    sum = d_arr[7].mul_add(vgetq_lane_f32::<3>(t1), sum);

                    out[r][0] = sum;
                }
                return out;
            }

            // Fast path 2: 2 weight rows x 4 activation rows via i8mm `smmla`.
            // Single compact `for local in 0..packets` loop (no 8x unroll bloat ->
            // zero stack spills even for `el8`!).
            if V::I8MM && M == 4 {
                let mut r_base = 0usize;
                while r_base + 2 <= R {
                    let at0 = At::group(&rows[r_base], b);
                    let at1 = At::group(&rows[r_base + 1], b);
                    let (mut c0, mut c0_1, s0, sl0) = Self::load_superblock_meta(at0);
                    let (mut c1, mut c1_1, s1, sl1) = Self::load_superblock_meta(at1);
                    let vs0 = vdupq_n_f32(s0);
                    let vs1 = vdupq_n_f32(s1);
                    let vsl0 = vdupq_n_f32(sl0);
                    let vsl1 = vdupq_n_f32(sl1);
                    let mut sum0 = vdupq_n_f32(0.0);
                    let mut sum1 = vdupq_n_f32(0.0);
                    let (mut p0, mut rp0) = (at0.planes[0], at0.planes[1]);
                    let (mut p1, mut rp1) = (at1.planes[0], at1.planes[1]);
                    for local in 0..packets {
                        let (cp0, hr0, cp1, hr1) = if linear {
                            (p0, rp0, p1, rp1)
                        } else {
                            let (a0, b0) = Self::packet_ptrs(at0, at0.planes[0], codes_stride, at0.planes[1], high_stride, false, false, local);
                            let (a1, b1) = Self::packet_ptrs(at1, at1.planes[0], codes_stride, at1.planes[1], high_stride, false, false, local);
                            (a0, b0, a1, b1)
                        };
                        let [w0_lo, w0_hi] = Self::neon_decode_packet(cp0, &mut c0);
                        let [w1_lo, w1_hi] = Self::neon_decode_packet(cp1, &mut c1);
                        let wp = [
                            vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(w0_lo), vreinterpretq_s64_s8(w1_lo))),
                            vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(w0_lo), vreinterpretq_s64_s8(w1_lo))),
                            vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(w0_hi), vreinterpretq_s64_s8(w1_hi))),
                            vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(w0_hi), vreinterpretq_s64_s8(w1_hi))),
                        ];
                        let rp = if RES_BITS > 0 {
                            let [q0_lo, q0_hi] = Self::neon_decode_residual(hr0, &mut c0_1);
                            let [q1_lo, q1_hi] = Self::neon_decode_residual(hr1, &mut c1_1);
                            [
                                vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(q0_lo), vreinterpretq_s64_s8(q1_lo))),
                                vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(q0_lo), vreinterpretq_s64_s8(q1_lo))),
                                vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(q0_hi), vreinterpretq_s64_s8(q1_hi))),
                                vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(q0_hi), vreinterpretq_s64_s8(q1_hi))),
                            ]
                        } else {
                            [vdupq_n_s8(0); 4]
                        };
                        let mut acc_hi0 = zero;
                        let mut acc_hi1 = zero;
                        let mut acc_lo0 = zero;
                        let mut acc_lo1 = zero;
                        let off_col = PACKET * local;
                        for step in 0..4usize {
                            let c_off = off_col + 8 * step;
                            let a01 = vcombine_s8(
                                vld1_s8(x[0].codes.as_ptr().add(c_off)),
                                vld1_s8(x[1].codes.as_ptr().add(c_off)),
                            );
                            let a23 = vcombine_s8(
                                vld1_s8(x[2].codes.as_ptr().add(c_off)),
                                vld1_s8(x[3].codes.as_ptr().add(c_off)),
                            );
                            acc_hi0 = packed_neon::smmla(acc_hi0, wp[step], a01);
                            acc_hi1 = packed_neon::smmla(acc_hi1, wp[step], a23);
                            if RES_BITS > 0 {
                                acc_lo0 = packed_neon::smmla(acc_lo0, rp[step], a01);
                                acc_lo1 = packed_neon::smmla(acc_lo1, rp[step], a23);
                            }
                        }
                        let hi_r0 = vcombine_s32(vget_low_s32(acc_hi0), vget_low_s32(acc_hi1));
                        let hi_r1 = vcombine_s32(vget_high_s32(acc_hi0), vget_high_s32(acc_hi1));
                        let mut t0 = vmulq_f32(vs0, vcvtq_f32_s32(hi_r0));
                        let mut t1 = vmulq_f32(vs1, vcvtq_f32_s32(hi_r1));
                        if RES_BITS > 0 {
                            let lo_r0 = vcombine_s32(vget_low_s32(acc_lo0), vget_low_s32(acc_lo1));
                            let lo_r1 = vcombine_s32(vget_high_s32(acc_lo0), vget_high_s32(acc_lo1));
                            t0 = vfmaq_f32(t0, vsl0, vcvtq_f32_s32(lo_r0));
                            t1 = vfmaq_f32(t1, vsl1, vcvtq_f32_s32(lo_r1));
                        }
                        let d_arr = [
                            *x[0].d.get_unchecked(local),
                            *x[1].d.get_unchecked(local),
                            *x[2].d.get_unchecked(local),
                            *x[3].d.get_unchecked(local),
                        ];
                        let dv = vld1q_f32(d_arr.as_ptr());
                        sum0 = vfmaq_f32(sum0, dv, t0);
                        sum1 = vfmaq_f32(sum1, dv, t1);
                        if linear {
                            p0 = p0.wrapping_add(codes_stride);
                            p1 = p1.wrapping_add(codes_stride);
                            if RES_BITS > 0 {
                                rp0 = rp0.wrapping_add(high_stride);
                                rp1 = rp1.wrapping_add(high_stride);
                            }
                        }
                    }
                    vst1q_f32(out[r_base].as_mut_ptr(), sum0);
                    vst1q_f32(out[r_base + 1].as_mut_ptr(), sum1);
                    r_base += 2;
                }
                if r_base < R {
                    let at0 = At::group(&rows[r_base], b);
                    let (mut c0, mut c0_1, s0, sl0) = Self::load_superblock_meta(at0);
                    let vs0 = vdupq_n_f32(s0);
                    let vsl0 = vdupq_n_f32(sl0);
                    let mut sum0 = vdupq_n_f32(0.0);
                    for local in 0..packets {
                        let (p0, r0) = Self::packet_ptrs(
                            at0, at0.planes[0], codes_stride, at0.planes[1], high_stride, linear, contiguous, local,
                        );
                        let [w0, w1] = Self::neon_decode_packet(p0, &mut c0);
                        let [q0, q1] = if RES_BITS > 0 { Self::neon_decode_residual(r0, &mut c0_1) } else { [vdupq_n_s8(0); 2] };
                        let mut dh = [zero; 4];
                        let mut dl = [zero; 4];
                        for m in 0..4 {
                            let ap = x[m].codes.as_ptr().add(PACKET * local);
                            let a0 = vld1q_s8(ap);
                            let a1 = vld1q_s8(ap.add(16));
                            dh[m] = packed_neon::sdot(packed_neon::sdot(zero, w0, a0), w1, a1);
                            if RES_BITS > 0 {
                                dl[m] = packed_neon::sdot(packed_neon::sdot(zero, q0, a0), q1, a1);
                            }
                        }
                        let exact_hi = vpaddq_s32(vpaddq_s32(dh[0], dh[1]), vpaddq_s32(dh[2], dh[3]));
                        let mut t = vmulq_f32(vs0, vcvtq_f32_s32(exact_hi));
                        if RES_BITS > 0 {
                            let exact_lo = vpaddq_s32(vpaddq_s32(dl[0], dl[1]), vpaddq_s32(dl[2], dl[3]));
                            t = vfmaq_f32(t, vsl0, vcvtq_f32_s32(exact_lo));
                        }
                        let d_arr = [
                            *x[0].d.get_unchecked(local),
                            *x[1].d.get_unchecked(local),
                            *x[2].d.get_unchecked(local),
                            *x[3].d.get_unchecked(local),
                        ];
                        sum0 = vfmaq_f32(sum0, vld1q_f32(d_arr.as_ptr()), t);
                    }
                    vst1q_f32(out[r_base].as_mut_ptr(), sum0);
                }
                return out;
            }

            // General NEON SDOT path (`M = 2`, non-contiguous `M = 1`, partial block, or non-i8mm `M = 4`):
            // processes 1 row at a time with zero GPR spills.
            for r in 0..R {
                let at0 = At::group(&rows[r], b);
                let (mut carry, mut carry1, scale, scale_lo) = Self::load_superblock_meta(at0);
                let mut sums = [0.0f32; M];
                for local in 0..packets {
                    let (pkt, rptr) = Self::packet_ptrs(
                        at0, at0.planes[0], codes_stride, at0.planes[1], high_stride, linear, contiguous, local,
                    );
                    let [w0, w1] = Self::neon_decode_packet(pkt, &mut carry);
                    let [q0, q1] = if RES_BITS > 0 { Self::neon_decode_residual(rptr, &mut carry1) } else { [vdupq_n_s8(0); 2] };
                    for m in 0..M {
                        let ap = x[m].codes.as_ptr().add(PACKET * local);
                        let a0 = vld1q_s8(ap);
                        let a1 = vld1q_s8(ap.add(16));
                        let hi = vaddvq_s32(packed_neon::sdot(packed_neon::sdot(zero, w0, a0), w1, a1)) as f32;
                        let mut term = scale * hi;
                        if RES_BITS > 0 {
                            let lo = vaddvq_s32(packed_neon::sdot(packed_neon::sdot(zero, q0, a0), q1, a1)) as f32;
                            term = scale_lo.mul_add(lo, term);
                        }
                        sums[m] = (*x[m].d.get_unchecked(local)).mul_add(term, sums[m]);
                    }
                }
                out[r] = sums;
            }
        }
        out
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn aarch64_trellis_tile_q8<const STORAGE: usize, V: Vectors, const R: usize>(
        first: *const u8,
        geometry: &RowGeometry,
        n: usize,
        x: &[Q8Tile<R>],
        m: usize,
        k: usize,
        out: &mut [f32],
    ) {
        use std::arch::aarch64::*;
        let blocks = crate::quant::blocks(k);
        let strips = m.div_ceil(R);
        assert!(x.len() == strips * blocks && out.len() == m * n);
        if n == 0 || m == 0 || blocks == 0 {
            out.fill(0.0);
            return;
        }
        let row_probe = geometry.row(first);
        let linear = row_probe.mma16.is_none();
        let contiguous = linear && row_probe.packet_steps[0] == 4 * PLANES;
        let codes_stride = row_probe.packet_steps[0];
        let high_stride = row_probe.packet_steps[1];

        unsafe {
            let zero = vdupq_n_s32(0);

            // Fast path A: `strips == 1` (`m <= R`, e.g. DFlash2 `M = 2..8` verify!).
            // Uses hoisted `TrellisRowCursor` when linear (zero `At::group`, zero `udiv`,
            // zero `Ue4m3::read`), compact single packet loop (zero unroll spills!),
            // bit-exact per-block accumulation (`total += blk`).
            if strips == 1 {
                if const { R >= 2 && R.is_multiple_of(2) } && V::I8MM && m >= 2 {
                    let pairs_m = m.div_ceil(2);
                    let mut r0 = 0usize;
                    while r0 < n {
                        let has_r1 = r0 + 1 < n;
                        let row0 = geometry.row(first.wrapping_add(r0 * geometry.stride));
                        let row1 = if has_r1 {
                            geometry.row(first.wrapping_add((r0 + 1) * geometry.stride))
                        } else {
                            row0
                        };
                        let mut cur0 = TrellisRowCursor::from_row::<PLANES, RES_BITS>(&row0);
                        let mut cur1 = TrellisRowCursor::from_row::<PLANES, RES_BITS>(&row1);
                        let mut total0 = [vdupq_n_f32(0.0); 2];
                        let mut total1 = [vdupq_n_f32(0.0); 2];
                        for b in 0..blocks {
                            let packets = block_packets(b, k).len();
                            let xb = &x[b];
                            let (mut p0, mut rp0, mut c0, mut c0_1, s0, sl0, at0_opt) = if linear {
                                let (cp, hp, c, c1, s, sl) = cur0.next_block::<PLANES, RES_BITS>();
                                (cp, hp, c, c1, s, sl, None)
                            } else {
                                let at = At::group(&row0, b);
                                let (c, c1, s, sl) = Self::load_superblock_meta(at);
                                (at.planes[0], at.planes[1], c, c1, s, sl, Some(at))
                            };
                            let (mut p1, mut rp1, mut c1, mut c1_1, s1, sl1, at1_opt) = if linear {
                                let (cp, hp, c, c1b, s, sl) = cur1.next_block::<PLANES, RES_BITS>();
                                (cp, hp, c, c1b, s, sl, None)
                            } else {
                                let at = At::group(&row1, b);
                                let (c, c1b, s, sl) = Self::load_superblock_meta(at);
                                (at.planes[0], at.planes[1], c, c1b, s, sl, Some(at))
                            };
                            let vs0 = vdupq_n_f32(s0);
                            let vs1 = vdupq_n_f32(s1);
                            let vsl0 = vdupq_n_f32(sl0);
                            let vsl1 = vdupq_n_f32(sl1);
                            let mut blk0 = [vdupq_n_f32(0.0); 2];
                            let mut blk1 = [vdupq_n_f32(0.0); 2];

                            for local in 0..packets {
                                let (cp0, hr0, cp1, hr1) = if linear {
                                    (p0, rp0, p1, rp1)
                                } else {
                                    let a0 = at0_opt.unwrap_unchecked();
                                    let a1 = at1_opt.unwrap_unchecked();
                                    let (x0, y0) = Self::packet_ptrs(a0, a0.planes[0], codes_stride, a0.planes[1], high_stride, false, false, local);
                                    let (x1, y1) = Self::packet_ptrs(a1, a1.planes[0], codes_stride, a1.planes[1], high_stride, false, false, local);
                                    (x0, y0, x1, y1)
                                };
                                let [w0_lo, w0_hi] = Self::neon_decode_packet(cp0, &mut c0);
                                let [w1_lo, w1_hi] = Self::neon_decode_packet(cp1, &mut c1);
                                let wp = [
                                    vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(w0_lo), vreinterpretq_s64_s8(w1_lo))),
                                    vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(w0_lo), vreinterpretq_s64_s8(w1_lo))),
                                    vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(w0_hi), vreinterpretq_s64_s8(w1_hi))),
                                    vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(w0_hi), vreinterpretq_s64_s8(w1_hi))),
                                ];
                                let rp = if RES_BITS > 0 {
                                    let [q0_lo, q0_hi] = Self::neon_decode_residual(hr0, &mut c0_1);
                                    let [q1_lo, q1_hi] = Self::neon_decode_residual(hr1, &mut c1_1);
                                    [
                                        vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(q0_lo), vreinterpretq_s64_s8(q1_lo))),
                                        vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(q0_lo), vreinterpretq_s64_s8(q1_lo))),
                                        vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(q0_hi), vreinterpretq_s64_s8(q1_hi))),
                                        vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(q0_hi), vreinterpretq_s64_s8(q1_hi))),
                                    ]
                                } else {
                                    [vdupq_n_s8(0); 4]
                                };
                                let mut acc_hi = [zero; 4];
                                let mut acc_lo = [zero; 4];
                                for s in 0..4usize {
                                    let step = 4 * local + s;
                                    let step_ptr = xb.codes.get_unchecked(step).as_ptr();
                                    for q in 0..pairs_m {
                                        let act = vld1q_s8(step_ptr.add(2 * q).cast());
                                        acc_hi[q] = packed_neon::smmla(acc_hi[q], wp[s], act);
                                        if RES_BITS > 0 {
                                            acc_lo[q] = packed_neon::smmla(acc_lo[q], rp[s], act);
                                        }
                                    }
                                }
                                let hi0_lo = vcombine_s32(vget_low_s32(acc_hi[0]), vget_low_s32(acc_hi[1]));
                                let hi1_lo = vcombine_s32(vget_high_s32(acc_hi[0]), vget_high_s32(acc_hi[1]));
                                let mut t0_lo = vmulq_f32(vs0, vcvtq_f32_s32(hi0_lo));
                                let mut t1_lo = vmulq_f32(vs1, vcvtq_f32_s32(hi1_lo));
                                if RES_BITS > 0 {
                                    let lo0_lo = vcombine_s32(vget_low_s32(acc_lo[0]), vget_low_s32(acc_lo[1]));
                                    let lo1_lo = vcombine_s32(vget_high_s32(acc_lo[0]), vget_high_s32(acc_lo[1]));
                                    t0_lo = vfmaq_f32(t0_lo, vsl0, vcvtq_f32_s32(lo0_lo));
                                    t1_lo = vfmaq_f32(t1_lo, vsl1, vcvtq_f32_s32(lo1_lo));
                                }
                                let d_lo_arr = [
                                    *xb.d.get_unchecked(0).get_unchecked(local),
                                    if 1 < R { *xb.d.get_unchecked(1).get_unchecked(local) } else { 0.0 },
                                    if 2 < R { *xb.d.get_unchecked(2).get_unchecked(local) } else { 0.0 },
                                    if 3 < R { *xb.d.get_unchecked(3).get_unchecked(local) } else { 0.0 },
                                ];
                                let d_lo = vld1q_f32(d_lo_arr.as_ptr());
                                blk0[0] = vfmaq_f32(blk0[0], d_lo, t0_lo);
                                blk1[0] = vfmaq_f32(blk1[0], d_lo, t1_lo);

                                if pairs_m > 2 {
                                    let hi0_hi = vcombine_s32(vget_low_s32(acc_hi[2]), vget_low_s32(acc_hi[3]));
                                    let hi1_hi = vcombine_s32(vget_high_s32(acc_hi[2]), vget_high_s32(acc_hi[3]));
                                    let mut t0_hi = vmulq_f32(vs0, vcvtq_f32_s32(hi0_hi));
                                    let mut t1_hi = vmulq_f32(vs1, vcvtq_f32_s32(hi1_hi));
                                    if RES_BITS > 0 {
                                        let lo0_hi = vcombine_s32(vget_low_s32(acc_lo[2]), vget_low_s32(acc_lo[3]));
                                        let lo1_hi = vcombine_s32(vget_high_s32(acc_lo[2]), vget_high_s32(acc_lo[3]));
                                        t0_hi = vfmaq_f32(t0_hi, vsl0, vcvtq_f32_s32(lo0_hi));
                                        t1_hi = vfmaq_f32(t1_hi, vsl1, vcvtq_f32_s32(lo1_hi));
                                    }
                                    let d_hi_arr = [
                                        if 4 < R { *xb.d.get_unchecked(4).get_unchecked(local) } else { 0.0 },
                                        if 5 < R { *xb.d.get_unchecked(5).get_unchecked(local) } else { 0.0 },
                                        if 6 < R { *xb.d.get_unchecked(6).get_unchecked(local) } else { 0.0 },
                                        if 7 < R { *xb.d.get_unchecked(7).get_unchecked(local) } else { 0.0 },
                                    ];
                                    let d_hi = vld1q_f32(d_hi_arr.as_ptr());
                                    blk0[1] = vfmaq_f32(blk0[1], d_hi, t0_hi);
                                    blk1[1] = vfmaq_f32(blk1[1], d_hi, t1_hi);
                                }
                                if linear {
                                    p0 = p0.wrapping_add(codes_stride);
                                    p1 = p1.wrapping_add(codes_stride);
                                    if RES_BITS > 0 {
                                        rp0 = rp0.wrapping_add(high_stride);
                                        rp1 = rp1.wrapping_add(high_stride);
                                    }
                                }
                            }
                            total0[0] = vaddq_f32(total0[0], blk0[0]);
                            total0[1] = vaddq_f32(total0[1], blk0[1]);
                            total1[0] = vaddq_f32(total1[0], blk1[0]);
                            total1[1] = vaddq_f32(total1[1], blk1[1]);
                        }
                        let mut s0_out = [0.0f32; 8];
                        let mut s1_out = [0.0f32; 8];
                        vst1q_f32(s0_out.as_mut_ptr(), total0[0]);
                        vst1q_f32(s0_out.as_mut_ptr().add(4), total0[1]);
                        if has_r1 {
                            vst1q_f32(s1_out.as_mut_ptr(), total1[0]);
                            vst1q_f32(s1_out.as_mut_ptr().add(4), total1[1]);
                        }
                        for a in 0..m {
                            out[a * n + r0] = s0_out[a];
                            if has_r1 {
                                out[a * n + r0 + 1] = s1_out[a];
                            }
                        }
                        r0 += 2;
                    }
                    return;
                }

                // `strips == 1` with `m == 1` or non-`i8mm` (`NeonDot`):
                // bit-exact block-by-block accumulation, zero GPR spills!
                for r in 0..n {
                    let row = geometry.row(first.wrapping_add(r * geometry.stride));
                    let mut total = [0.0f32; 8];
                    for b in 0..blocks {
                        let packets = block_packets(b, k).len();
                        let xb = &x[b];
                        let at = At::group(&row, b);
                        let (mut carry, mut carry1, scale, scale_lo) = Self::load_superblock_meta(at);
                        let mut blk = [0.0f32; 8];
                        for local in 0..packets {
                            let (pkt, rptr) = Self::packet_ptrs(
                                at, at.planes[0], codes_stride, at.planes[1], high_stride, linear, contiguous, local,
                            );
                            let [w0, w1] = Self::neon_decode_packet(pkt, &mut carry);
                            let [q0, q1] = if RES_BITS > 0 { Self::neon_decode_residual(rptr, &mut carry1) } else { [vdupq_n_s8(0); 2] };
                            for a in 0..m {
                                let a0 = vcombine_s8(
                                    vld1_s8(xb.codes.get_unchecked(4 * local).get_unchecked(a).as_ptr()),
                                    vld1_s8(xb.codes.get_unchecked(4 * local + 1).get_unchecked(a).as_ptr()),
                                );
                                let a1 = vcombine_s8(
                                    vld1_s8(xb.codes.get_unchecked(4 * local + 2).get_unchecked(a).as_ptr()),
                                    vld1_s8(xb.codes.get_unchecked(4 * local + 3).get_unchecked(a).as_ptr()),
                                );
                                let hi = vaddvq_s32(packed_neon::sdot(packed_neon::sdot(zero, w0, a0), w1, a1)) as f32;
                                let mut term = scale * hi;
                                if RES_BITS > 0 {
                                    let lo = vaddvq_s32(packed_neon::sdot(packed_neon::sdot(zero, q0, a0), q1, a1)) as f32;
                                    term = scale_lo.mul_add(lo, term);
                                }
                                blk[a] = (*xb.d.get_unchecked(a).get_unchecked(local)).mul_add(term, blk[a]);
                            }
                        }
                        for a in 0..m {
                            total[a] += blk[a];
                        }
                    }
                    for a in 0..m {
                        out[a * n + r] = total[a];
                    }
                }
                return;
            }

            // Fast path B: `strips > 1` (`m > R`, prefill `M = 9..512`!).
            // 8-row (4 row-pair) `smmla` blocking: decodes 8 weight rows' superblock ONCE
            // into a 2 KiB L1-hot `wp_blk` (+ 2 KiB `rp_blk`), then streams ALL `strips`
            // with 4 `smmla`s per activation load (8 for `el6`/`el8`) and 4x fewer `out`
            // cache-line writes!
            out.fill(0.0);
            if const { R >= 2 && R.is_multiple_of(2) } && V::I8MM {
                let mut wp_blk = [[[vdupq_n_s8(0); 4]; 4]; 8];
                let mut rp_blk = [[[vdupq_n_s8(0); 4]; 4]; 8];
                let mut group = 0usize;
                while group < n {
                    let live = (n - group).min(8);
                    let mut rows8 = [geometry.row(first.wrapping_add(group * geometry.stride)); 8];
                    for r in 1..live {
                        rows8[r] = geometry.row(first.wrapping_add((group + r) * geometry.stride));
                    }
                    for b in 0..blocks {
                        let packets = block_packets(b, k).len();
                        let mut s_arr = [0.0f32; 8];
                        let mut sl_arr = [0.0f32; 8];
                        for rp_idx in 0..4usize {
                            let r0 = 2 * rp_idx;
                            let r1 = r0 + 1;
                            if r0 >= live {
                                break;
                            }
                            let at0 = At::group(&rows8[r0], b);
                            let at1 = At::group(&rows8[r1.min(live - 1)], b);
                            let (mut c0, mut c0_1, s0, sl0) = Self::load_superblock_meta(at0);
                            let (mut c1, mut c1_1, s1, sl1) = Self::load_superblock_meta(at1);
                            s_arr[r0] = s0;
                            s_arr[r1] = s1;
                            sl_arr[r0] = sl0;
                            sl_arr[r1] = sl1;
                            for local in 0..packets {
                                let (p0, rp0) = Self::packet_ptrs(
                                    at0, at0.planes[0], codes_stride, at0.planes[1], high_stride, linear, contiguous, local,
                                );
                                let (p1, rp1) = Self::packet_ptrs(
                                    at1, at1.planes[0], codes_stride, at1.planes[1], high_stride, linear, contiguous, local,
                                );
                                let [w0_lo, w0_hi] = Self::neon_decode_packet(p0, &mut c0);
                                let [w1_lo, w1_hi] = Self::neon_decode_packet(p1, &mut c1);
                                wp_blk[local][rp_idx] = [
                                    vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(w0_lo), vreinterpretq_s64_s8(w1_lo))),
                                    vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(w0_lo), vreinterpretq_s64_s8(w1_lo))),
                                    vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(w0_hi), vreinterpretq_s64_s8(w1_hi))),
                                    vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(w0_hi), vreinterpretq_s64_s8(w1_hi))),
                                ];
                                if RES_BITS > 0 {
                                    let [q0_lo, q0_hi] = Self::neon_decode_residual(rp0, &mut c0_1);
                                    let [q1_lo, q1_hi] = Self::neon_decode_residual(rp1, &mut c1_1);
                                    rp_blk[local][rp_idx] = [
                                        vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(q0_lo), vreinterpretq_s64_s8(q1_lo))),
                                        vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(q0_lo), vreinterpretq_s64_s8(q1_lo))),
                                        vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(q0_hi), vreinterpretq_s64_s8(q1_hi))),
                                        vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(q0_hi), vreinterpretq_s64_s8(q1_hi))),
                                    ];
                                }
                            }
                        }
                        let vs_lo = vld1q_f32(s_arr.as_ptr());
                        let vs_hi = vld1q_f32(s_arr.as_ptr().add(4));
                        let vsl_lo = vld1q_f32(sl_arr.as_ptr());
                        let vsl_hi = vld1q_f32(sl_arr.as_ptr().add(4));

                        for strip_idx in 0..strips {
                            let width = (m - R * strip_idx).min(R);
                            let pairs_m = width.div_ceil(2);
                            let xb = &x[strip_idx * blocks + b];
                            let row_off = R * strip_idx;

                            for q in 0..pairs_m {
                                let a0 = 2 * q;
                                let a1 = a0 + 1;
                                let mut sum_a0_lo = vdupq_n_f32(0.0);
                                let mut sum_a0_hi = vdupq_n_f32(0.0);
                                let mut sum_a1_lo = vdupq_n_f32(0.0);
                                let mut sum_a1_hi = vdupq_n_f32(0.0);

                                for local in 0..packets {
                                    let wp = &wp_blk[local];
                                    let rp = &rp_blk[local];
                                    let mut ah0 = zero;
                                    let mut ah1 = zero;
                                    let mut ah2 = zero;
                                    let mut ah3 = zero;
                                    let mut al0 = zero;
                                    let mut al1 = zero;
                                    let mut al2 = zero;
                                    let mut al3 = zero;
                                    for s in 0..4usize {
                                        let act = vld1q_s8(xb.codes.get_unchecked(4 * local + s).as_ptr().add(a0).cast());
                                        ah0 = packed_neon::smmla(ah0, wp[0][s], act);
                                        ah1 = packed_neon::smmla(ah1, wp[1][s], act);
                                        ah2 = packed_neon::smmla(ah2, wp[2][s], act);
                                        ah3 = packed_neon::smmla(ah3, wp[3][s], act);
                                        if RES_BITS > 0 {
                                            al0 = packed_neon::smmla(al0, rp[0][s], act);
                                            al1 = packed_neon::smmla(al1, rp[1][s], act);
                                            al2 = packed_neon::smmla(al2, rp[2][s], act);
                                            al3 = packed_neon::smmla(al3, rp[3][s], act);
                                        }
                                    }
                                    // `ah_p` holds `[r_{2p}·a0, r_{2p}·a1, r_{2p+1}·a0, r_{2p+1}·a1]`:
                                    // `vuzp1q_s32` collects `a0` across 4 rows, `vuzp2q_s32` collects `a1`!
                                    let hi_a0_lo = vuzp1q_s32(ah0, ah1);
                                    let hi_a1_lo = vuzp2q_s32(ah0, ah1);
                                    let hi_a0_hi = vuzp1q_s32(ah2, ah3);
                                    let hi_a1_hi = vuzp2q_s32(ah2, ah3);
                                    let mut t_a0_lo = vmulq_f32(vs_lo, vcvtq_f32_s32(hi_a0_lo));
                                    let mut t_a0_hi = vmulq_f32(vs_hi, vcvtq_f32_s32(hi_a0_hi));
                                    let mut t_a1_lo = vmulq_f32(vs_lo, vcvtq_f32_s32(hi_a1_lo));
                                    let mut t_a1_hi = vmulq_f32(vs_hi, vcvtq_f32_s32(hi_a1_hi));
                                    if RES_BITS > 0 {
                                        let lo_a0_lo = vuzp1q_s32(al0, al1);
                                        let lo_a1_lo = vuzp2q_s32(al0, al1);
                                        let lo_a0_hi = vuzp1q_s32(al2, al3);
                                        let lo_a1_hi = vuzp2q_s32(al2, al3);
                                        t_a0_lo = vfmaq_f32(t_a0_lo, vsl_lo, vcvtq_f32_s32(lo_a0_lo));
                                        t_a0_hi = vfmaq_f32(t_a0_hi, vsl_hi, vcvtq_f32_s32(lo_a0_hi));
                                        t_a1_lo = vfmaq_f32(t_a1_lo, vsl_lo, vcvtq_f32_s32(lo_a1_lo));
                                        t_a1_hi = vfmaq_f32(t_a1_hi, vsl_hi, vcvtq_f32_s32(lo_a1_hi));
                                    }
                                    let d0 = vdupq_n_f32(*xb.d.get_unchecked(a0).get_unchecked(local));
                                    sum_a0_lo = vfmaq_f32(sum_a0_lo, d0, t_a0_lo);
                                    sum_a0_hi = vfmaq_f32(sum_a0_hi, d0, t_a0_hi);
                                    if a1 < width {
                                        let d1 = vdupq_n_f32(*xb.d.get_unchecked(a1).get_unchecked(local));
                                        sum_a1_lo = vfmaq_f32(sum_a1_lo, d1, t_a1_lo);
                                        sum_a1_hi = vfmaq_f32(sum_a1_hi, d1, t_a1_hi);
                                    }
                                }

                                if live == 8 {
                                    let p0 = out.as_mut_ptr().add((row_off + a0) * n + group);
                                    vst1q_f32(p0, vaddq_f32(vld1q_f32(p0), sum_a0_lo));
                                    vst1q_f32(p0.add(4), vaddq_f32(vld1q_f32(p0.add(4)), sum_a0_hi));
                                    if a1 < width {
                                        let p1 = out.as_mut_ptr().add((row_off + a1) * n + group);
                                        vst1q_f32(p1, vaddq_f32(vld1q_f32(p1), sum_a1_lo));
                                        vst1q_f32(p1.add(4), vaddq_f32(vld1q_f32(p1.add(4)), sum_a1_hi));
                                    }
                                } else {
                                    let mut tmp0 = [0.0f32; 8];
                                    vst1q_f32(tmp0.as_mut_ptr(), sum_a0_lo);
                                    vst1q_f32(tmp0.as_mut_ptr().add(4), sum_a0_hi);
                                    for r in 0..live {
                                        out[(row_off + a0) * n + group + r] += tmp0[r];
                                    }
                                    if a1 < width {
                                        let mut tmp1 = [0.0f32; 8];
                                        vst1q_f32(tmp1.as_mut_ptr(), sum_a1_lo);
                                        vst1q_f32(tmp1.as_mut_ptr().add(4), sum_a1_hi);
                                        for r in 0..live {
                                            out[(row_off + a1) * n + group + r] += tmp1[r];
                                        }
                                    }
                                }
                            }
                        }
                    }
                    group += 8;
                }
                return;
            }

            // Non-i8mm `strips > 1` (`NeonDot` or `R == 1`): decode 4 rows' superblock
            // once into L1-hot `w_blk` (+ `r_blk`), then stream all strips via `sdot`.
            let mut w_blk = [[[vdupq_n_s8(0); 2]; 4]; 8];
            let mut r_blk = [[[vdupq_n_s8(0); 2]; 4]; 8];
            let mut r_base = 0usize;
            while r_base < n {
                let live = (n - r_base).min(4);
                let mut rows4 = [geometry.row(first.wrapping_add(r_base * geometry.stride)); 4];
                for r in 1..live {
                    rows4[r] = geometry.row(first.wrapping_add((r_base + r) * geometry.stride));
                }
                for b in 0..blocks {
                    let packets = block_packets(b, k).len();
                    let mut s_arr = [0.0f32; 4];
                    let mut sl_arr = [0.0f32; 4];
                    for r in 0..live {
                        let at = At::group(&rows4[r], b);
                        let (mut carry, mut carry1, s, sl) = Self::load_superblock_meta(at);
                        s_arr[r] = s;
                        sl_arr[r] = sl;
                        for local in 0..packets {
                            let (pkt, rptr) = Self::packet_ptrs(
                                at, at.planes[0], codes_stride, at.planes[1], high_stride, linear, contiguous, local,
                            );
                            w_blk[local][r] = Self::neon_decode_packet(pkt, &mut carry);
                            if RES_BITS > 0 {
                                r_blk[local][r] = Self::neon_decode_residual(rptr, &mut carry1);
                            }
                        }
                    }
                    let scales_v = vld1q_f32(s_arr.as_ptr());
                    let scales_lo_v = vld1q_f32(sl_arr.as_ptr());
                    for strip_idx in 0..strips {
                        let width = (m - R * strip_idx).min(R);
                        let xb = &x[strip_idx * blocks + b];
                        let row_off = R * strip_idx;
                        for a in 0..width {
                            let mut sum_v = vdupq_n_f32(0.0);
                            for local in 0..packets {
                                let a0 = vcombine_s8(
                                    vld1_s8(xb.codes.get_unchecked(4 * local).get_unchecked(a).as_ptr()),
                                    vld1_s8(xb.codes.get_unchecked(4 * local + 1).get_unchecked(a).as_ptr()),
                                );
                                let a1 = vcombine_s8(
                                    vld1_s8(xb.codes.get_unchecked(4 * local + 2).get_unchecked(a).as_ptr()),
                                    vld1_s8(xb.codes.get_unchecked(4 * local + 3).get_unchecked(a).as_ptr()),
                                );
                                let mut dh = [zero; 4];
                                let mut dl = [zero; 4];
                                for r in 0..live {
                                    dh[r] = packed_neon::sdot(
                                        packed_neon::sdot(zero, w_blk[local][r][0], a0),
                                        w_blk[local][r][1],
                                        a1,
                                    );
                                    if RES_BITS > 0 {
                                        dl[r] = packed_neon::sdot(
                                            packed_neon::sdot(zero, r_blk[local][r][0], a0),
                                            r_blk[local][r][1],
                                            a1,
                                        );
                                    }
                                }
                                let exact_hi = vpaddq_s32(vpaddq_s32(dh[0], dh[1]), vpaddq_s32(dh[2], dh[3]));
                                let mut term = vmulq_f32(scales_v, vcvtq_f32_s32(exact_hi));
                                if RES_BITS > 0 {
                                    let exact_lo = vpaddq_s32(vpaddq_s32(dl[0], dl[1]), vpaddq_s32(dl[2], dl[3]));
                                    term = vfmaq_f32(term, scales_lo_v, vcvtq_f32_s32(exact_lo));
                                }
                                sum_v = vfmaq_f32(sum_v, vdupq_n_f32(*xb.d.get_unchecked(a).get_unchecked(local)), term);
                            }
                            let mut lanes = [0.0f32; 4];
                            vst1q_f32(lanes.as_mut_ptr(), sum_v);
                            for r in 0..live {
                                out[(row_off + a) * n + r_base + r] += lanes[r];
                            }
                        }
                    }
                }
                r_base += 4;
            }
        }
    }

    #[inline(always)]
    unsafe fn trellis_dot_q8_tiles<V: Vectors>(
        first: *const u8,
        geometry: &RowGeometry,
        x: &[Q8Block],
        k: usize,
        out: &mut [f32],
    ) -> bool {
        if out.is_empty() || k == 0 || k % Q8_BLOCK != 0 {
            return false;
        }
        let row_probe = geometry.row(first);
        if row_probe.mma16.is_some() || row_probe.packet_steps[0] != 4 * PLANES {
            return false;
        }
        let blocks = x.len();
        #[cfg(target_arch = "aarch64")]
        if V::QUANTIZED_DOTS >= 1 {
            use std::arch::aarch64::*;
            unsafe {
                for r in 0..out.len() {
                    let row = geometry.row(first.wrapping_add(r * geometry.stride));
                    let mut cur = TrellisRowCursor::from_row::<PLANES, RES_BITS>(&row);
                    let mut total = 0.0f32;
                    for b in 0..blocks {
                        let xb = x.get_unchecked(b);
                        let act_base = xb.codes.as_ptr();
                        let d_arr = xb.d;
                        let (c_base, h_base, mut carry, mut carry1, scale, scale_lo) =
                            cur.next_block::<PLANES, RES_BITS>();
                        let vscale = vdupq_n_f32(scale);
                        let vscale_lo = vdupq_n_f32(scale_lo);
                        let mut blk = 0.0f32;

                        let (hi0, lo0) =
                            Self::neon_sdot_4pkts(c_base, h_base, act_base, &mut carry, &mut carry1);
                        let mut t0 = vmulq_f32(vscale, vcvtq_f32_s32(hi0));
                        if RES_BITS > 0 {
                            t0 = vfmaq_f32(t0, vscale_lo, vcvtq_f32_s32(lo0));
                        }
                        blk = d_arr[0].mul_add(vgetq_lane_f32::<0>(t0), blk);
                        blk = d_arr[1].mul_add(vgetq_lane_f32::<1>(t0), blk);
                        blk = d_arr[2].mul_add(vgetq_lane_f32::<2>(t0), blk);
                        blk = d_arr[3].mul_add(vgetq_lane_f32::<3>(t0), blk);

                        let (hi1, lo1) = Self::neon_sdot_4pkts(
                            c_base.add(4 * 4 * PLANES),
                            h_base.add(4 * Self::HIGH_PKT_BYTES),
                            act_base.add(4 * PACKET),
                            &mut carry,
                            &mut carry1,
                        );
                        let mut t1 = vmulq_f32(vscale, vcvtq_f32_s32(hi1));
                        if RES_BITS > 0 {
                            t1 = vfmaq_f32(t1, vscale_lo, vcvtq_f32_s32(lo1));
                        }
                        blk = d_arr[4].mul_add(vgetq_lane_f32::<0>(t1), blk);
                        blk = d_arr[5].mul_add(vgetq_lane_f32::<1>(t1), blk);
                        blk = d_arr[6].mul_add(vgetq_lane_f32::<2>(t1), blk);
                        blk = d_arr[7].mul_add(vgetq_lane_f32::<3>(t1), blk);
                        total += blk;
                    }
                    *out.get_unchecked_mut(r) = total;
                }
            }
            return true;
        }
        #[cfg(target_arch = "x86_64")]
        if V::AVX512_VNNI {
            use std::arch::x86_64::*;
            let c_step = 4 * PLANES;
            let h_step = Self::HIGH_PKT_BYTES;
            let offset_v = unsafe { _mm_set1_epi32(i32::from(Self::OFFSET)) };
            let offset_lo_v = unsafe { _mm_set1_epi32(i32::from(Self::OFFSET_LO)) };
            unsafe {
                let zero512 = _mm512_setzero_si512();
                let ones16 = _mm256_set1_epi16(1);
                for r in 0..out.len() {
                    let row = geometry.row(first.wrapping_add(r * geometry.stride));
                    let mut cur = TrellisRowCursor::from_row::<PLANES, RES_BITS>(&row);
                    let mut total = 0.0f32;
                    for b in 0..blocks {
                        let xb = x.get_unchecked(b);
                        let act_base = xb.codes.as_ptr();
                        let d_arr = xb.d;
                        let (c_base, h_base, mut carry, mut carry1, scale, scale_lo) =
                            cur.next_block::<PLANES, RES_BITS>();
                        let s256 = _mm256_madd_epi16(
                            _mm256_loadu_si256(xb.sums.as_ptr().cast()),
                            ones16,
                        );
                        let s_lo = _mm256_castsi256_si128(s256);
                        let s_hi = _mm256_extracti128_si256::<1>(s256);
                        let act_even = _mm_castps_si128(_mm_shuffle_ps::<0b10_00_10_00>(
                            _mm_castsi128_ps(s_lo),
                            _mm_castsi128_ps(s_hi),
                        ));
                        let act_odd = _mm_castps_si128(_mm_shuffle_ps::<0b11_01_11_01>(
                            _mm_castsi128_ps(s_lo),
                            _mm_castsi128_ps(s_hi),
                        ));

                        let a0 = _mm512_loadu_si512(act_base.cast());
                        let a1 = _mm512_loadu_si512(act_base.add(64).cast());
                        let a2 = _mm512_loadu_si512(act_base.add(128).cast());
                        let a3 = _mm512_loadu_si512(act_base.add(192).cast());

                        let w0 = Self::avx512_decode_pair_u8(c_base, c_base.add(c_step), true, &mut carry);
                        let d0 = _mm512_dpbusd_epi32(zero512, w0, a0);
                        let w1 = Self::avx512_decode_pair_u8(c_base.add(2 * c_step), c_base.add(3 * c_step), true, &mut carry);
                        let d1 = _mm512_dpbusd_epi32(zero512, w1, a1);
                        let w2 = Self::avx512_decode_pair_u8(c_base.add(4 * c_step), c_base.add(5 * c_step), true, &mut carry);
                        let d2 = _mm512_dpbusd_epi32(zero512, w2, a2);
                        let w3 = Self::avx512_decode_pair_u8(c_base.add(6 * c_step), c_base.add(7 * c_step), true, &mut carry);
                        let d3 = _mm512_dpbusd_epi32(zero512, w3, a3);

                        let (hi_even, hi_odd) = avx512_reduce4_pairs(d0, d1, d2, d3);
                        let vscale = _mm_set1_ps(scale);
                        let mut te = _mm_mul_ps(vscale, _mm_cvtepi32_ps(_mm_sub_epi32(hi_even, _mm_mullo_epi32(offset_v, act_even))));
                        let mut to = _mm_mul_ps(vscale, _mm_cvtepi32_ps(_mm_sub_epi32(hi_odd, _mm_mullo_epi32(offset_v, act_odd))));

                        if RES_BITS > 0 {
                            let r0 = Self::avx512_decode_residual_pair_u8(h_base, h_base.add(h_step), true, &mut carry1);
                            let l0 = _mm512_dpbusd_epi32(zero512, r0, a0);
                            let r1 = Self::avx512_decode_residual_pair_u8(h_base.add(2 * h_step), h_base.add(3 * h_step), true, &mut carry1);
                            let l1 = _mm512_dpbusd_epi32(zero512, r1, a1);
                            let r2 = Self::avx512_decode_residual_pair_u8(h_base.add(4 * h_step), h_base.add(5 * h_step), true, &mut carry1);
                            let l2 = _mm512_dpbusd_epi32(zero512, r2, a2);
                            let r3 = Self::avx512_decode_residual_pair_u8(h_base.add(6 * h_step), h_base.add(7 * h_step), true, &mut carry1);
                            let l3 = _mm512_dpbusd_epi32(zero512, r3, a3);
                            let (lo_even, lo_odd) = avx512_reduce4_pairs(l0, l1, l2, l3);
                            let vscale_lo = _mm_set1_ps(scale_lo);
                            te = _mm_fmadd_ps(vscale_lo, _mm_cvtepi32_ps(_mm_sub_epi32(lo_even, _mm_mullo_epi32(offset_lo_v, act_even))), te);
                            to = _mm_fmadd_ps(vscale_lo, _mm_cvtepi32_ps(_mm_sub_epi32(lo_odd, _mm_mullo_epi32(offset_lo_v, act_odd))), to);
                        }

                        let mut t = [0.0f32; 8];
                        _mm_storeu_ps(t.as_mut_ptr(), _mm_unpacklo_ps(te, to));
                        _mm_storeu_ps(t.as_mut_ptr().add(4), _mm_unpackhi_ps(te, to));
                        let mut blk = 0.0f32;
                        for p in 0..8usize {
                            blk = d_arr[p].mul_add(t[p], blk);
                        }
                        total += blk;
                    }
                    *out.get_unchecked_mut(r) = total;
                }
            }
            return true;
        }
        let _ = (first, geometry, x, k, out, blocks);
        false
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn x86_trellis_dot_q8_rows<const STORAGE: usize, const R: usize, const M: usize, V: Vectors>(
        rows: &[Row; R],
        b: usize,
        packets: usize,
        x: [&Q8Block; M],
    ) -> [[f32; M]; R] {
        use std::arch::x86_64::*;
        let mut out = [[0.0f32; M]; R];
        if packets == 0 {
            return out;
        }
        let linear = rows[0].mma16.is_none();
        let contiguous = linear && rows[0].packet_steps[0] == 4 * PLANES;
        let codes_stride = rows[0].packet_steps[0];
        let high_stride = rows[0].packet_steps[1];
        let offset_i32 = i32::from(Self::OFFSET);
        let offset_lo_i32 = i32::from(Self::OFFSET_LO);

        unsafe {
            if V::AVX512_VNNI {
                let pairs = packets.div_ceil(2);
                let zero512 = _mm512_setzero_si512();
                if M == 4 {
                    let offset_v = _mm_set1_epi32(offset_i32);
                    let offset_lo_v = _mm_set1_epi32(offset_lo_i32);
                    for r in 0..R {
                        let at = At::group(&rows[r], b);
                        let (mut carry, mut carry1, scale, scale_lo) = Self::load_superblock_meta(at);
                        let vscale = _mm_set1_ps(scale);
                        let vscale_lo = _mm_set1_ps(scale_lo);
                        let mut sum_v = _mm_setzero_ps();
                        let (mut cp, mut hp) = (at.planes[0], at.planes[1]);
                        for pair in 0..pairs {
                            let p0 = 2 * pair;
                            let p1 = p0 + 1;
                            let has_p1 = p1 < packets;
                            let (pkt0, r0, pkt1, r1) = if linear {
                                let (a0, b0) = (cp, hp);
                                let (a1, b1) = if has_p1 {
                                    (a0.wrapping_add(codes_stride), b0.wrapping_add(high_stride))
                                } else {
                                    (std::ptr::null(), std::ptr::null())
                                };
                                cp = a0.wrapping_add(2 * codes_stride);
                                if RES_BITS > 0 {
                                    hp = b0.wrapping_add(2 * high_stride);
                                }
                                (a0, b0, a1, b1)
                            } else {
                                let (a0, b0) = Self::packet_ptrs(at, at.planes[0], codes_stride, at.planes[1], high_stride, false, false, p0);
                                let (a1, b1) = if has_p1 {
                                    Self::packet_ptrs(at, at.planes[0], codes_stride, at.planes[1], high_stride, false, false, p1)
                                } else {
                                    (std::ptr::null(), std::ptr::null())
                                };
                                (a0, b0, a1, b1)
                            };
                            let w_hi = Self::avx512_decode_pair_u8(pkt0, pkt1, has_p1, &mut carry);
                            let w_lo = if RES_BITS > 0 {
                                Self::avx512_decode_residual_pair_u8(r0, r1, has_p1, &mut carry1)
                            } else {
                                zero512
                            };
                            macro_rules! load_act {
                                ($m:expr) => {{
                                    let ap = x[$m].codes.as_ptr().add(PACKET * p0);
                                    if has_p1 {
                                        _mm512_loadu_si512(ap.cast())
                                    } else {
                                        _mm512_zextsi256_si512(_mm256_loadu_si256(ap.cast()))
                                    }
                                }};
                            }
                            let a0 = load_act!(0);
                            let a1 = load_act!(1);
                            let a2 = load_act!(2);
                            let a3 = load_act!(3);
                            let s0_arr = [
                                i32::from(*x[0].sums.get_unchecked(2 * p0)) + i32::from(*x[0].sums.get_unchecked(2 * p0 + 1)),
                                i32::from(*x[1].sums.get_unchecked(2 * p0)) + i32::from(*x[1].sums.get_unchecked(2 * p0 + 1)),
                                i32::from(*x[2].sums.get_unchecked(2 * p0)) + i32::from(*x[2].sums.get_unchecked(2 * p0 + 1)),
                                i32::from(*x[3].sums.get_unchecked(2 * p0)) + i32::from(*x[3].sums.get_unchecked(2 * p0 + 1)),
                            ];
                            let s0_v = _mm_loadu_si128(s0_arr.as_ptr().cast());
                            let d0_arr = [
                                *x[0].d.get_unchecked(p0),
                                *x[1].d.get_unchecked(p0),
                                *x[2].d.get_unchecked(p0),
                                *x[3].d.get_unchecked(p0),
                            ];
                            let (p0_hi, p1_hi) = avx512_reduce4_pairs(
                                _mm512_dpbusd_epi32(zero512, w_hi, a0),
                                _mm512_dpbusd_epi32(zero512, w_hi, a1),
                                _mm512_dpbusd_epi32(zero512, w_hi, a2),
                                _mm512_dpbusd_epi32(zero512, w_hi, a3),
                            );
                            let mut t0 = _mm_mul_ps(vscale, _mm_cvtepi32_ps(_mm_sub_epi32(p0_hi, _mm_mullo_epi32(offset_v, s0_v))));
                            if has_p1 {
                                let s1_arr = [
                                    i32::from(*x[0].sums.get_unchecked(2 * p1)) + i32::from(*x[0].sums.get_unchecked(2 * p1 + 1)),
                                    i32::from(*x[1].sums.get_unchecked(2 * p1)) + i32::from(*x[1].sums.get_unchecked(2 * p1 + 1)),
                                    i32::from(*x[2].sums.get_unchecked(2 * p1)) + i32::from(*x[2].sums.get_unchecked(2 * p1 + 1)),
                                    i32::from(*x[3].sums.get_unchecked(2 * p1)) + i32::from(*x[3].sums.get_unchecked(2 * p1 + 1)),
                                ];
                                let s1_v = _mm_loadu_si128(s1_arr.as_ptr().cast());
                                let d1_arr = [
                                    *x[0].d.get_unchecked(p1),
                                    *x[1].d.get_unchecked(p1),
                                    *x[2].d.get_unchecked(p1),
                                    *x[3].d.get_unchecked(p1),
                                ];
                                let mut t1 = _mm_mul_ps(vscale, _mm_cvtepi32_ps(_mm_sub_epi32(p1_hi, _mm_mullo_epi32(offset_v, s1_v))));
                                if RES_BITS > 0 {
                                    let (p0_lo, p1_lo) = avx512_reduce4_pairs(
                                        _mm512_dpbusd_epi32(zero512, w_lo, a0),
                                        _mm512_dpbusd_epi32(zero512, w_lo, a1),
                                        _mm512_dpbusd_epi32(zero512, w_lo, a2),
                                        _mm512_dpbusd_epi32(zero512, w_lo, a3),
                                    );
                                    t0 = _mm_fmadd_ps(vscale_lo, _mm_cvtepi32_ps(_mm_sub_epi32(p0_lo, _mm_mullo_epi32(offset_lo_v, s0_v))), t0);
                                    t1 = _mm_fmadd_ps(vscale_lo, _mm_cvtepi32_ps(_mm_sub_epi32(p1_lo, _mm_mullo_epi32(offset_lo_v, s1_v))), t1);
                                }
                                sum_v = _mm_fmadd_ps(_mm_loadu_ps(d0_arr.as_ptr()), t0, sum_v);
                                sum_v = _mm_fmadd_ps(_mm_loadu_ps(d1_arr.as_ptr()), t1, sum_v);
                            } else {
                                if RES_BITS > 0 {
                                    let (p0_lo, _) = avx512_reduce4_pairs(
                                        _mm512_dpbusd_epi32(zero512, w_lo, a0),
                                        _mm512_dpbusd_epi32(zero512, w_lo, a1),
                                        _mm512_dpbusd_epi32(zero512, w_lo, a2),
                                        _mm512_dpbusd_epi32(zero512, w_lo, a3),
                                    );
                                    t0 = _mm_fmadd_ps(vscale_lo, _mm_cvtepi32_ps(_mm_sub_epi32(p0_lo, _mm_mullo_epi32(offset_lo_v, s0_v))), t0);
                                }
                                sum_v = _mm_fmadd_ps(_mm_loadu_ps(d0_arr.as_ptr()), t0, sum_v);
                            }
                        }
                        let mut tmp = [0.0f32; 4];
                        _mm_storeu_ps(tmp.as_mut_ptr(), sum_v);
                        for m in 0..M {
                            out[r][m] = tmp[m];
                        }
                    }
                    return out;
                }
                // Zero-GPR-spill AVX-512 VNNI (`M != 4` or tail `packets`):
                for r in 0..R {
                    let at = At::group(&rows[r], b);
                    let (mut carry, mut carry1, scale, scale_lo) = Self::load_superblock_meta(at);
                    let mut sums = [0.0f32; M];
                    macro_rules! avx512_pair {
                        ($pkt0:expr, $r0:expr, $pkt1:expr, $r1:expr, $p0:expr, $p1:expr, $has_p1:expr) => {{
                            let w_hi = Self::avx512_decode_pair_u8($pkt0, $pkt1, $has_p1, &mut carry);
                            let w_lo = if RES_BITS > 0 {
                                Self::avx512_decode_residual_pair_u8($r0, $r1, $has_p1, &mut carry1)
                            } else {
                                _mm512_setzero_si512()
                            };
                            for m in 0..M {
                                let ap = x[m].codes.as_ptr().add(PACKET * $p0);
                                let act = if $has_p1 {
                                    _mm512_loadu_si512(ap.cast())
                                } else {
                                    _mm512_zextsi256_si512(_mm256_loadu_si256(ap.cast()))
                                };
                                let act_s0 = i32::from(*x[m].sums.get_unchecked(2 * $p0))
                                    + i32::from(*x[m].sums.get_unchecked(2 * $p0 + 1));
                                let dots = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w_hi, act);
                                let t1 = _mm512_add_epi32(dots, _mm512_shuffle_epi32::<0b01_00_11_10>(dots));
                                let t2 = _mm512_add_epi32(t1, _mm512_shuffle_epi32::<0b10_11_00_01>(t1));
                                let sum0 = _mm_cvtsi128_si32(_mm512_castsi512_si128(t2))
                                    + _mm_cvtsi128_si32(_mm512_extracti32x4_epi32::<1>(t2));
                                let mut term0 = scale * (sum0 - offset_i32 * act_s0) as f32;
                                if RES_BITS > 0 {
                                    let ldots = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w_lo, act);
                                    let l1 = _mm512_add_epi32(ldots, _mm512_shuffle_epi32::<0b01_00_11_10>(ldots));
                                    let l2 = _mm512_add_epi32(l1, _mm512_shuffle_epi32::<0b10_11_00_01>(l1));
                                    let lo0 = _mm_cvtsi128_si32(_mm512_castsi512_si128(l2))
                                        + _mm_cvtsi128_si32(_mm512_extracti32x4_epi32::<1>(l2));
                                    term0 = scale_lo.mul_add((lo0 - offset_lo_i32 * act_s0) as f32, term0);
                                    sums[m] = (*x[m].d.get_unchecked($p0)).mul_add(term0, sums[m]);
                                    if $has_p1 {
                                        let act_s1 = i32::from(*x[m].sums.get_unchecked(2 * $p1))
                                            + i32::from(*x[m].sums.get_unchecked(2 * $p1 + 1));
                                        let sum1 = _mm_cvtsi128_si32(_mm512_extracti32x4_epi32::<2>(t2))
                                            + _mm_cvtsi128_si32(_mm512_extracti32x4_epi32::<3>(t2));
                                        let lo1 = _mm_cvtsi128_si32(_mm512_extracti32x4_epi32::<2>(l2))
                                            + _mm_cvtsi128_si32(_mm512_extracti32x4_epi32::<3>(l2));
                                        let term1 = scale_lo.mul_add(
                                            (lo1 - offset_lo_i32 * act_s1) as f32,
                                            scale * (sum1 - offset_i32 * act_s1) as f32,
                                        );
                                        sums[m] = (*x[m].d.get_unchecked($p1)).mul_add(term1, sums[m]);
                                    }
                                } else {
                                    sums[m] = (*x[m].d.get_unchecked($p0)).mul_add(term0, sums[m]);
                                    if $has_p1 {
                                        let act_s1 = i32::from(*x[m].sums.get_unchecked(2 * $p1))
                                            + i32::from(*x[m].sums.get_unchecked(2 * $p1 + 1));
                                        let sum1 = _mm_cvtsi128_si32(_mm512_extracti32x4_epi32::<2>(t2))
                                            + _mm_cvtsi128_si32(_mm512_extracti32x4_epi32::<3>(t2));
                                        let term1 = scale * (sum1 - offset_i32 * act_s1) as f32;
                                        sums[m] = (*x[m].d.get_unchecked($p1)).mul_add(term1, sums[m]);
                                    }
                                }
                            }
                        }};
                    }
                    if contiguous && packets == 8 {
                        let (cb, hb) = (at.planes[0], at.planes[1]);
                        for pair in 0..4usize {
                            let p0 = 2 * pair;
                            let p1 = p0 + 1;
                            avx512_pair!(
                                cb.add(p0 * 4 * PLANES),
                                hb.add(p0 * Self::HIGH_PKT_BYTES),
                                cb.add(p1 * 4 * PLANES),
                                hb.add(p1 * Self::HIGH_PKT_BYTES),
                                p0,
                                p1,
                                true
                            );
                        }
                    } else {
                        for pair in 0..pairs {
                            let p0 = 2 * pair;
                            let p1 = p0 + 1;
                            let has_p1 = p1 < packets;
                            let (pkt0, r0) = Self::packet_ptrs(
                                at, at.planes[0], codes_stride, at.planes[1], high_stride, linear, contiguous, p0,
                            );
                            let (pkt1, r1) = if has_p1 {
                                Self::packet_ptrs(
                                    at, at.planes[0], codes_stride, at.planes[1], high_stride, linear, contiguous, p1,
                                )
                            } else {
                                (std::ptr::null(), std::ptr::null())
                            };
                            avx512_pair!(pkt0, r0, pkt1, r1, p0, p1, has_p1);
                        }
                    }
                    out[r] = sums;
                }
                return out;
            }

            // AVX2 / AVX-VNNI / AVX-512 (non-VNNI) fast path: 1 row at a time
            // (zero GPR spills), carry-in-register, zero `vpgatherdd`, fused residual.
            let ones = _mm256_set1_epi16(1);
            let off_v = _mm256_set1_epi8(Self::OFFSET as i8);
            let off_lo_v = _mm256_set1_epi8(Self::OFFSET_LO as i8);
            let use_unsigned = V::QUANTIZED_DOTS == 2 || PLANES <= 3;
            let use_unsigned_lo =
                V::QUANTIZED_DOTS == 2 || !Self::IS_DUAL_BANK || Self::BANK1_PLANES <= 3;

            for r in 0..R {
                let at = At::group(&rows[r], b);
                let (mut carry, mut carry1, scale, scale_lo) = Self::load_superblock_meta(at);
                let mut sums = [0.0f32; M];
                for local in 0..packets {
                    let (pkt, rptr) = Self::packet_ptrs(
                        at, at.planes[0], codes_stride, at.planes[1], high_stride, linear, contiguous, local,
                    );
                    let w_u8 = Self::avx2_decode_packet_u8(pkt, &mut carry);
                    let w_lo = if RES_BITS > 0 {
                        Self::avx2_decode_residual_u8(rptr, &mut carry1)
                    } else {
                        _mm256_setzero_si256()
                    };
                    for m in 0..M {
                        let act = _mm256_loadu_si256(x[m].codes.as_ptr().add(PACKET * local).cast());
                        let act_s = i32::from(*x[m].sums.get_unchecked(2 * local))
                            + i32::from(*x[m].sums.get_unchecked(2 * local + 1));
                        let exact_hi = if use_unsigned {
                            let prod = if V::QUANTIZED_DOTS == 2 {
                                packed_x86::dpbusd::<V>(_mm256_setzero_si256(), w_u8, act)
                            } else {
                                _mm256_madd_epi16(_mm256_maddubs_epi16(w_u8, act), ones)
                            };
                            packed_x86::sum(prod) - offset_i32 * act_s
                        } else {
                            let w_s8 = _mm256_sub_epi8(w_u8, off_v);
                            let prod = _mm256_madd_epi16(
                                _mm256_maddubs_epi16(_mm256_abs_epi8(w_s8), _mm256_sign_epi8(act, w_s8)),
                                ones,
                            );
                            packed_x86::sum(prod)
                        };
                        let mut term = scale * exact_hi as f32;
                        if RES_BITS > 0 {
                            let exact_lo = if use_unsigned_lo {
                                let lprod = if V::QUANTIZED_DOTS == 2 {
                                    packed_x86::dpbusd::<V>(_mm256_setzero_si256(), w_lo, act)
                                } else {
                                    _mm256_madd_epi16(_mm256_maddubs_epi16(w_lo, act), ones)
                                };
                                packed_x86::sum(lprod) - offset_lo_i32 * act_s
                            } else {
                                let lo_s8 = _mm256_sub_epi8(w_lo, off_lo_v);
                                let lprod = _mm256_madd_epi16(
                                    _mm256_maddubs_epi16(_mm256_abs_epi8(lo_s8), _mm256_sign_epi8(act, lo_s8)),
                                    ones,
                                );
                                packed_x86::sum(lprod)
                            };
                            term = scale_lo.mul_add(exact_lo as f32, term);
                        }
                        sums[m] = (*x[m].d.get_unchecked(local)).mul_add(term, sums[m]);
                    }
                }
                out[r] = sums;
            }
        }
        out
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn x86_trellis_tile_q8_avx512<const STORAGE: usize, V: Vectors, const R: usize>(
        first: *const u8,
        geometry: &RowGeometry,
        n: usize,
        x: &[Q8Tile<R>],
        m: usize,
        k: usize,
        out: &mut [f32],
    ) {
        use std::arch::x86_64::*;
        let blocks = crate::quant::blocks(k);
        let strips = m.div_ceil(R);
        assert!(x.len() == strips * blocks && out.len() == m * n);
        if n == 0 || m == 0 || blocks == 0 {
            out.fill(0.0);
            return;
        }
        let row_probe = geometry.row(first);
        let linear = row_probe.mma16.is_none();
        let codes_stride = row_probe.packet_steps[0];
        let high_stride = row_probe.packet_steps[1];
        let offset_i32 = i32::from(Self::OFFSET);
        let offset_lo_i32 = i32::from(Self::OFFSET_LO);

        unsafe {
            let zero512 = _mm512_setzero_si512();

            // Fast path A: `strips == 1` (`m <= R`, e.g. DFlash2 `M = 1..8` verify!).
            // Vertical 16-weight-row AVX-512 VNNI outer-product with ZERO `vpgatherdd`
            // (2-row `u64` scalar L1D loads at 3 loads/cyc) + `vpbroadcastd` + `vpdpbusd`
            // — ZERO `gather_act512`, ZERO horizontal reductions, ZERO STLF stalls!
            if strips == 1 {
                let mut r_base = 0usize;
                while r_base < n {
                    let live = (n - r_base).min(16);
                    let mut rows16 = [geometry.row(first.wrapping_add(r_base * geometry.stride)); 16];
                    for r in 1..live {
                        rows16[r] = geometry.row(first.wrapping_add((r_base + r) * geometry.stride));
                    }
                    let mut cursors = [TrellisRowCursor::from_row::<PLANES, RES_BITS>(&rows16[0]); 16];
                    for r in 1..live {
                        cursors[r] = TrellisRowCursor::from_row::<PLANES, RES_BITS>(&rows16[r]);
                    }
                    let mut total_v = [_mm512_setzero_ps(); 8];
                    for b in 0..blocks {
                        let packets = block_packets(b, k).len();
                        let xb = &x[b];
                        let mut c_ptrs = [std::ptr::null::<u8>(); 16];
                        let mut h_ptrs = [std::ptr::null::<u8>(); 16];
                        let mut ats = [At::group(&rows16[0], b); 16];
                        let mut carry_arr = [[0u32; 16]; 4];
                        let mut carry1_arr = [[0u32; 16]; 4];
                        let mut s_arr = [0.0f32; 16];
                        let mut sl_arr = [0.0f32; 16];
                        for r in 0..16 {
                            let idx = r.min(live - 1);
                            if linear {
                                let (cp, hp, c, c1, s, sl) = if r < live {
                                    cursors[r].next_block::<PLANES, RES_BITS>()
                                } else {
                                    (c_ptrs[0], h_ptrs[0], [0u32; 4], [0u32; 4], 0.0, 0.0)
                                };
                                c_ptrs[r] = cp;
                                h_ptrs[r] = hp;
                                for k in 0..PLANES {
                                    carry_arr[k][r] = c[k];
                                }
                                for k in 0..Self::BANK1_PLANES {
                                    carry1_arr[k][r] = c1[k];
                                }
                                s_arr[r] = s;
                                sl_arr[r] = sl;
                            } else {
                                ats[r] = At::group(&rows16[idx], b);
                                let (c, c1, s, sl) = Self::load_superblock_meta(ats[r]);
                                for k in 0..PLANES {
                                    carry_arr[k][r] = c[k];
                                }
                                for k in 0..Self::BANK1_PLANES {
                                    carry1_arr[k][r] = c1[k];
                                }
                                s_arr[r] = s;
                                sl_arr[r] = sl;
                            }
                        }
                        let vscales = _mm512_loadu_ps(s_arr.as_ptr());
                        let vscales_lo = _mm512_loadu_ps(sl_arr.as_ptr());
                        let mut blk_v = [_mm512_setzero_ps(); 8];

                        for local in 0..packets {
                            if !linear {
                                for r in 0..16 {
                                    let (cp, hp) = Self::packet_ptrs(
                                        ats[r], ats[r].planes[0], codes_stride, ats[r].planes[1], high_stride, false, false, local,
                                    );
                                    c_ptrs[r] = cp;
                                    h_ptrs[r] = hp;
                                }
                            }
                            let mut w_col = [zero512; 8];
                            Self::avx512_decode_16rows_packet(&c_ptrs, &mut carry_arr, &mut w_col);
                            let mut r_col_pkt = [zero512; 8];
                            if RES_BITS > 0 {
                                Self::avx512_decode_16rows_residual_packet(
                                    &h_ptrs,
                                    &mut carry1_arr,
                                    &mut r_col_pkt,
                                );
                            }
                            let mut acc_hi = [zero512; 8];
                            let mut acc_lo = [zero512; 8];
                            for s in 0..8usize {
                                let r_col = r_col_pkt[s];
                                let tile_step = 4 * local + (s >> 1);
                                let byte_off = 4 * (s & 1);
                                for a in 0..m {
                                    let act_dw = xb
                                        .codes
                                        .get_unchecked(tile_step)
                                        .get_unchecked(a)
                                        .as_ptr()
                                        .add(byte_off)
                                        .cast::<i32>()
                                        .read_unaligned();
                                    let act_bc = _mm512_set1_epi32(act_dw);
                                    acc_hi[a] = _mm512_dpbusd_epi32(acc_hi[a], w_col[s], act_bc);
                                    if RES_BITS > 0 {
                                        acc_lo[a] = _mm512_dpbusd_epi32(acc_lo[a], r_col, act_bc);
                                    }
                                }
                            }
                            for a in 0..m {
                                let act_s = i32::from(*xb.sums.get_unchecked(a).get_unchecked(2 * local))
                                    + i32::from(*xb.sums.get_unchecked(a).get_unchecked(2 * local + 1));
                                let exact_hi = _mm512_sub_epi32(acc_hi[a], _mm512_set1_epi32(offset_i32 * act_s));
                                let mut term = _mm512_mul_ps(vscales, _mm512_cvtepi32_ps(exact_hi));
                                if RES_BITS > 0 {
                                    let exact_lo = _mm512_sub_epi32(acc_lo[a], _mm512_set1_epi32(offset_lo_i32 * act_s));
                                    term = _mm512_fmadd_ps(vscales_lo, _mm512_cvtepi32_ps(exact_lo), term);
                                }
                                blk_v[a] = _mm512_fmadd_ps(
                                    _mm512_set1_ps(*xb.d.get_unchecked(a).get_unchecked(local)),
                                    term,
                                    blk_v[a],
                                );
                            }
                            if linear {
                                for r in 0..16 {
                                    c_ptrs[r] = c_ptrs[r].wrapping_add(codes_stride);
                                    if RES_BITS > 0 {
                                        h_ptrs[r] = h_ptrs[r].wrapping_add(high_stride);
                                    }
                                }
                            }
                        }
                        for a in 0..m {
                            total_v[a] = _mm512_add_ps(total_v[a], blk_v[a]);
                        }
                    }
                    if live == 16 {
                        for a in 0..m {
                            _mm512_storeu_ps(out.as_mut_ptr().add(a * n + r_base), total_v[a]);
                        }
                    } else {
                        for a in 0..m {
                            let mut lanes = [0.0f32; 16];
                            _mm512_storeu_ps(lanes.as_mut_ptr(), total_v[a]);
                            for r in 0..live {
                                out[a * n + r_base + r] = lanes[r];
                            }
                        }
                    }
                    r_base += 16;
                }
                return;
            }

            // Fast path B: `strips > 1` (`m > R`, e.g. `M = 32` prefill!):
            // Decodes 16 weight rows' superblock ONCE with ZERO `vpgatherdd` into
            // 4 KiB L1D-hot `w_col_blk[8][8]` (+ 4 KiB `r_col_blk`), then streams
            // ALL `strips` via pure `vpbroadcastd` + `vpdpbusd` (64 MACs/inst)!
            out.fill(0.0);
            let mut w_col_blk = [[zero512; 8]; 8];
            let mut r_col_blk = [[zero512; 8]; 8];
            let mut r_base = 0usize;
            while r_base < n {
                let live = (n - r_base).min(16);
                let mut rows16 = [geometry.row(first.wrapping_add(r_base * geometry.stride)); 16];
                for r in 1..live {
                    rows16[r] = geometry.row(first.wrapping_add((r_base + r) * geometry.stride));
                }
                let mut cursors = [TrellisRowCursor::from_row::<PLANES, RES_BITS>(&rows16[0]); 16];
                for r in 1..live {
                    cursors[r] = TrellisRowCursor::from_row::<PLANES, RES_BITS>(&rows16[r]);
                }
                for b in 0..blocks {
                    let packets = block_packets(b, k).len();
                    let mut c_ptrs = [std::ptr::null::<u8>(); 16];
                    let mut h_ptrs = [std::ptr::null::<u8>(); 16];
                    let mut ats = [At::group(&rows16[0], b); 16];
                    let mut carry_arr = [[0u32; 16]; 4];
                    let mut carry1_arr = [[0u32; 16]; 4];
                    let mut s_arr = [0.0f32; 16];
                    let mut sl_arr = [0.0f32; 16];
                    for r in 0..16 {
                        let idx = r.min(live - 1);
                        if linear {
                            let (cp, hp, c, c1, s, sl) = if r < live {
                                cursors[r].next_block::<PLANES, RES_BITS>()
                            } else {
                                (c_ptrs[0], h_ptrs[0], [0u32; 4], [0u32; 4], 0.0, 0.0)
                            };
                            c_ptrs[r] = cp;
                            h_ptrs[r] = hp;
                            for k in 0..PLANES {
                                carry_arr[k][r] = c[k];
                            }
                            for k in 0..Self::BANK1_PLANES {
                                carry1_arr[k][r] = c1[k];
                            }
                            s_arr[r] = s;
                            sl_arr[r] = sl;
                        } else {
                            ats[r] = At::group(&rows16[idx], b);
                            let (c, c1, s, sl) = Self::load_superblock_meta(ats[r]);
                            for k in 0..PLANES {
                                carry_arr[k][r] = c[k];
                            }
                            for k in 0..Self::BANK1_PLANES {
                                carry1_arr[k][r] = c1[k];
                            }
                            s_arr[r] = s;
                            sl_arr[r] = sl;
                        }
                    }
                    let vscales = _mm512_loadu_ps(s_arr.as_ptr());
                    let vscales_lo = _mm512_loadu_ps(sl_arr.as_ptr());

                    for local in 0..packets {
                        if !linear {
                            for r in 0..16 {
                                let (cp, hp) = Self::packet_ptrs(
                                    ats[r], ats[r].planes[0], codes_stride, ats[r].planes[1], high_stride, false, false, local,
                                );
                                c_ptrs[r] = cp;
                                h_ptrs[r] = hp;
                            }
                        }
                        Self::avx512_decode_16rows_packet(&c_ptrs, &mut carry_arr, &mut w_col_blk[local]);
                        if RES_BITS > 0 {
                            Self::avx512_decode_16rows_residual_packet(
                                &h_ptrs,
                                &mut carry1_arr,
                                &mut r_col_blk[local],
                            );
                        }
                        if linear {
                            for r in 0..16 {
                                c_ptrs[r] = c_ptrs[r].wrapping_add(codes_stride);
                                if RES_BITS > 0 {
                                    h_ptrs[r] = h_ptrs[r].wrapping_add(high_stride);
                                }
                            }
                        }
                    }

                    for strip_idx in 0..strips {
                        let width = (m - R * strip_idx).min(R);
                        let xb = &x[strip_idx * blocks + b];
                        let row_off = R * strip_idx;
                        let mut blk_v = [_mm512_setzero_ps(); 8];
                        for local in 0..packets {
                            let mut acc_hi = [zero512; 8];
                            let mut acc_lo = [zero512; 8];
                            for s in 0..8usize {
                                let w_col = w_col_blk[local][s];
                                let r_col = r_col_blk[local][s];
                                let tile_step = 4 * local + (s >> 1);
                                let byte_off = 4 * (s & 1);
                                for a in 0..width {
                                    let act_dw = xb
                                        .codes
                                        .get_unchecked(tile_step)
                                        .get_unchecked(a)
                                        .as_ptr()
                                        .add(byte_off)
                                        .cast::<i32>()
                                        .read_unaligned();
                                    let act_bc = _mm512_set1_epi32(act_dw);
                                    acc_hi[a] = _mm512_dpbusd_epi32(acc_hi[a], w_col, act_bc);
                                    if RES_BITS > 0 {
                                        acc_lo[a] = _mm512_dpbusd_epi32(acc_lo[a], r_col, act_bc);
                                    }
                                }
                            }
                            for a in 0..width {
                                let act_s = i32::from(*xb.sums.get_unchecked(a).get_unchecked(2 * local))
                                    + i32::from(*xb.sums.get_unchecked(a).get_unchecked(2 * local + 1));
                                let exact_hi = _mm512_sub_epi32(acc_hi[a], _mm512_set1_epi32(offset_i32 * act_s));
                                let mut term = _mm512_mul_ps(vscales, _mm512_cvtepi32_ps(exact_hi));
                                if RES_BITS > 0 {
                                    let exact_lo = _mm512_sub_epi32(acc_lo[a], _mm512_set1_epi32(offset_lo_i32 * act_s));
                                    term = _mm512_fmadd_ps(vscales_lo, _mm512_cvtepi32_ps(exact_lo), term);
                                }
                                blk_v[a] = _mm512_fmadd_ps(
                                    _mm512_set1_ps(*xb.d.get_unchecked(a).get_unchecked(local)),
                                    term,
                                    blk_v[a],
                                );
                            }
                        }
                        if live == 16 {
                            for a in 0..width {
                                let dst = out.as_mut_ptr().add((row_off + a) * n + r_base);
                                _mm512_storeu_ps(dst, _mm512_add_ps(_mm512_loadu_ps(dst), blk_v[a]));
                            }
                        } else {
                            for a in 0..width {
                                let mut lanes = [0.0f32; 16];
                                _mm512_storeu_ps(lanes.as_mut_ptr(), blk_v[a]);
                                for r in 0..live {
                                    out[(row_off + a) * n + r_base + r] += lanes[r];
                                }
                            }
                        }
                    }
                }
                r_base += 16;
            }
        }
    }

    #[inline(always)]
    unsafe fn values(at: At) -> [i8; PACKET] {
        let (words, carry) = unsafe { Self::load_bank_packet::<PLANES>(at, RowPlaneRole::Codes, false) };
        unsafe { Self::decode_bank_scalar::<PLANES>(&words, &carry) }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn neon(at: At) -> [std::arch::aarch64::int8x16_t; 2] {
        let (_, mut carry) = unsafe { Self::load_bank_packet::<PLANES>(at, RowPlaneRole::Codes, false) };
        unsafe { Self::neon_decode_packet(packet_bytes(at, RowPlaneRole::Codes), &mut carry) }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn x86(at: At) -> std::arch::x86_64::__m256i {
        use std::arch::x86_64::*;
        let (_, mut carry) = unsafe { Self::load_bank_packet::<PLANES>(at, RowPlaneRole::Codes, false) };
        unsafe {
            let acc = Self::avx2_decode_packet_u8(packet_bytes(at, RowPlaneRole::Codes), &mut carry);
            _mm256_sub_epi8(acc, _mm256_set1_epi8(Self::OFFSET as i8))
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Grid<
    const GRID: usize,
    const INDEX_BITS: u32,
    const BYTES: usize,
    const HIGH: u32,
    const SIGNS: usize,
    D,
    const LEAST: i32,
    const GREATEST: i32,
>(PhantomData<D>);

/// A grid entry's delta (`registry::GridCodes::delta`): its bits and the
/// values it makes of the signed values of an entry.
pub trait GridDelta: Copy + Send + Sync + 'static {
    const BITS: u32;
    const EXPONENT: u32;

    /// The values of an entry of signed values `values` and delta bits
    /// `delta`.
    fn apply(values: [i8; 8], delta: u32) -> [i8; 8];

    /// [`GridDelta::apply`] of a packet's signed values, entry `e`'s delta
    /// bit in bit 0 of byte `e` of `deltas`.
    ///
    /// # Safety
    /// The caller's tier has 256-bit integer vectors.
    #[cfg(target_arch = "x86_64")]
    unsafe fn x86(values: std::arch::x86_64::__m256i, deltas: u32) -> std::arch::x86_64::__m256i;

    /// [`GridDelta::x86`]'s NEON form: values `0..16` then `16..32`.
    #[cfg(target_arch = "aarch64")]
    unsafe fn neon(values: [std::arch::aarch64::int8x16_t; 2], deltas: u32) -> [std::arch::aarch64::int8x16_t; 2];
}

/// No delta: the signed values themselves.
#[derive(Clone, Copy, Debug)]
pub struct NoDelta;

impl GridDelta for NoDelta {
    const BITS: u32 = 0;
    const EXPONENT: u32 = 0;

    #[inline(always)]
    fn apply(values: [i8; 8], _: u32) -> [i8; 8] {
        values
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn x86(values: std::arch::x86_64::__m256i, _: u32) -> std::arch::x86_64::__m256i {
        values
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn neon(values: [std::arch::aarch64::int8x16_t; 2], _: u32) -> [std::arch::aarch64::int8x16_t; 2] {
        values
    }
}

/// A delta bit: values `2^EXPONENT v + 1`, or `2^EXPONENT v - 1` where the
/// bit is set.
#[derive(Clone, Copy, Debug)]
pub struct Delta<const EXPONENT: u32>;

impl<const EXPONENT: u32> GridDelta for Delta<EXPONENT> {
    const BITS: u32 = 1;
    const EXPONENT: u32 = EXPONENT;

    #[inline(always)]
    fn apply(values: [i8; 8], delta: u32) -> [i8; 8] {
        let offset = 1 - 2 * (delta & 1) as i8;
        values.map(|value| (value << EXPONENT) + offset)
    }

    // `2^EXPONENT v` has its low bit clear, so `+ 1` is `| 1`; a set delta
    // bit's lanes (all ones, -1) add -2 more.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn x86(values: std::arch::x86_64::__m256i, deltas: u32) -> std::arch::x86_64::__m256i {
        use std::arch::x86_64::*;
        unsafe {
            let mut values = values;
            for _ in 0..EXPONENT {
                values = _mm256_add_epi8(values, values);
            }
            let set = packed_x86::lane_masks(deltas.wrapping_mul(0xff));
            _mm256_add_epi8(_mm256_or_si256(values, _mm256_set1_epi8(1)), _mm256_add_epi8(set, set))
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn neon(values: [std::arch::aarch64::int8x16_t; 2], deltas: u32) -> [std::arch::aarch64::int8x16_t; 2] {
        use std::arch::aarch64::*;
        unsafe {
            let set = packed_neon::lane_masks(deltas.wrapping_mul(0xff));
            let mut values = values;
            for (values, set) in values.iter_mut().zip(set) {
                let shifted = vshlq_s8(*values, vdupq_n_s8(EXPONENT as i8));
                *values = vaddq_s8(vorrq_s8(shifted, vdupq_n_s8(1)), vaddq_s8(set, set));
            }
            values
        }
    }
}

impl<
        const GRID: usize,
        const INDEX_BITS: u32,
        const BYTES: usize,
        const HIGH: u32,
        const SIGNS: usize,
        D: GridDelta,
        const LEAST: i32,
        const GREATEST: i32,
    > Grid<GRID, INDEX_BITS, BYTES, HIGH, SIGNS, D, LEAST, GREATEST>
{
    const POINTS: tables::GridPoints = tables::GRIDS[GRID].points;
    const SIGNED: GridSigns = GridSigns::ALL[SIGNS];
    /// Sign bits an entry holds.
    const SIGN_BITS: u32 = Self::SIGNED.bits();
    const SIGN_MASK: u32 = (1 << Self::SIGN_BITS) - 1;
    /// The code domain: signed values below 128 in magnitude
    /// (`grid_values`).
    #[cfg(target_arch = "x86_64")]
    const DOMAIN: (i32, i32) = {
        assert!(
            -LEAST <= i8::MAX as i32 && GREATEST <= i8::MAX as i32,
            "grid magnitudes fit a signed byte"
        );
        (LEAST, GREATEST)
    };

    /// The four entries of the packet of `at` decoded: each entry's point
    /// (lane `j` its byte `j`), and in byte `e` of a word entry `e`'s lane
    /// signs (`GridSigns::lanes4`) and its delta bit.
    #[inline(always)]
    unsafe fn parts(at: At) -> ([u64; 4], u32, u32) {
        const {
            let len = match Self::POINTS {
                tables::GridPoints::Lanes8(table) => table.len(),
                tables::GridPoints::Lanes4(table) => table.len(),
            };
            assert!(len >= (1usize << INDEX_BITS), "grid table covers all index bits");
        }
        let mask = (1u32 << INDEX_BITS) - 1;
        let entries = unsafe { grid_entries::<BYTES, HIGH>(at) };
        let (mut points, mut signs, mut deltas) = ([0u64; 4], 0u32, 0u32);
        match Self::POINTS {
            tables::GridPoints::Lanes8(table) => {
                let base = table.as_ptr();
                for (e, entry) in entries.into_iter().enumerate() {
                    // SAFETY: `(entry & mask) < (1 << INDEX_BITS) <= table.len()` (asserted above).
                    points[e] = unsafe { *base.add((entry & mask) as usize) };
                    let rest = entry >> INDEX_BITS;
                    signs |= (rest & Self::SIGN_MASK) << (8 * e);
                    if D::BITS > 0 {
                        deltas |= ((rest >> Self::SIGN_BITS) & 1) << (8 * e);
                    }
                }
            }
            tables::GridPoints::Lanes4(table) => {
                let base = table.as_ptr();
                for (e, entry) in entries.into_iter().enumerate() {
                    // SAFETY: both masked indices are `< (1 << INDEX_BITS) <= table.len()` (asserted above).
                    let lo = unsafe { *base.add((entry & mask) as usize) };
                    let hi = unsafe { *base.add(((entry >> INDEX_BITS) & mask) as usize) };
                    points[e] = u64::from(lo) | (u64::from(hi) << 32);
                    let rest = entry >> (2 * INDEX_BITS);
                    signs |= (rest & Self::SIGN_MASK) << (8 * e);
                    if D::BITS > 0 {
                        deltas |= ((rest >> Self::SIGN_BITS) & 1) << (8 * e);
                    }
                }
            }
        }
        (points, Self::SIGNED.lanes4(signs), deltas)
    }
}

/// The four entries of the packet of `at`: entry `e`'s `BYTES` whole bytes
/// in its grids or records plane (`At::entry`), then from bit `8 BYTES` its
/// `HIGH` further bits, which lie in its grid high plane
/// (`RowPlaneContent::GridHigh`, placed as its grids plane is) as the
/// packet's whole bytes, entry `e`'s at their bit `HIGH e`.
#[inline(always)]
unsafe fn grid_entries<const BYTES: usize, const HIGH: u32>(at: At) -> [u32; 4] {
    const {
        assert!(
            BYTES >= 1 && BYTES <= 3 && HIGH <= 8 && HIGH.is_multiple_of(2),
            "an entry's whole bytes fit a word with its further bits, a packet's further bits whole bytes"
        )
    };
    if let Some((row, _, 12)) = at.row.record {
        let (block, half) = (at.packet / 2, at.packet % 2);
        let base = at.planes[RowPlaneRole::Codes as usize];
        return std::array::from_fn(|e| {
            let entry = (4 * half + e) as u64;
            let lo = u32::from(unsafe {
                *base.wrapping_add(
                    registry::PackedRowLayout::record16_low(row as u64, block as u64, entry)
                        as usize,
                )
            });
            let hi_byte = u32::from(unsafe {
                *base.wrapping_add(
                    registry::PackedRowLayout::record16_high(row as u64, block as u64, entry)
                        as usize,
                )
            });
            let hi = (hi_byte >> (4 * ((entry % 4) / 2))) & 0xf;
            lo | (hi << 8)
        });
    }
    let mut entries = if at.row.record.is_none() {
        let ptr = at.entry(0, BYTES);
        match BYTES {
            1 => {
                let w = unsafe { ptr.cast::<u32>().read_unaligned() }.to_le();
                [w & 0xff, (w >> 8) & 0xff, (w >> 16) & 0xff, w >> 24]
            }
            2 => {
                let w = unsafe { ptr.cast::<u64>().read_unaligned() }.to_le();
                [
                    (w & 0xffff) as u32,
                    ((w >> 16) & 0xffff) as u32,
                    ((w >> 32) & 0xffff) as u32,
                    (w >> 48) as u32,
                ]
            }
            _ => {
                let lo = unsafe { ptr.cast::<u64>().read_unaligned() }.to_le();
                let hi = unsafe { ptr.add(8).cast::<u32>().read_unaligned() }.to_le();
                [
                    (lo & 0xff_ffff) as u32,
                    ((lo >> 24) & 0xff_ffff) as u32,
                    ((lo >> 48) as u32) | ((hi & 0xff) << 16),
                    hi >> 8,
                ]
            }
        }
    } else {
        std::array::from_fn(|e| {
            let p = at.entry(e, BYTES);
            match BYTES {
                1 => u32::from(unsafe { *p }),
                2 => u32::from(unsafe { p.cast::<u16>().read_unaligned() }.to_le()),
                _ => u32::from(unsafe { p.cast::<u16>().read_unaligned() }.to_le()) | (u32::from(unsafe { *p.add(2) }) << 16),
            }
        })
    };
    if HIGH > 0 {
        let hp = packet_bytes(at, RowPlaneRole::High);
        let high = match HIGH {
            2 => u32::from(unsafe { *hp }),
            4 => u32::from(unsafe { hp.cast::<u16>().read_unaligned() }.to_le()),
            6 => u32::from(unsafe { hp.cast::<u16>().read_unaligned() }.to_le()) | (u32::from(unsafe { *hp.add(2) }) << 16),
            _ => unsafe { hp.cast::<u32>().read_unaligned() }.to_le(),
        };
        let high_mask = (1u32 << HIGH) - 1;
        for (e, entry) in entries.iter_mut().enumerate() {
            *entry |= ((high >> (HIGH as usize * e)) & high_mask) << (8 * BYTES);
        }
    }
    entries
}

/// The eight values one grid entry gives: `point`'s bytes (byte `j` lane
/// `j`'s), negated where the lane signs `lanes` are set. Bit `j` of the
/// signs becomes byte `j` of a mask; a magnitude is below 128, so `(m ^
/// 0xff) + 1 = -m` bytewise without carries.
#[inline(always)]
fn grid_values(point: u64, lanes: u32) -> [i8; 8] {
    const ONES: u64 = 0x0101_0101_0101_0101;
    let signs = u64::from(lanes);
    let spread = signs.wrapping_mul(ONES) & 0x8040_2010_0804_0201;
    let negative = (spread.wrapping_add(0x7f7f_7f7f_7f7f_7f7f) >> 7) & ONES;
    ((point ^ (negative * 0xff)).wrapping_add(negative))
        .to_le_bytes()
        .map(|byte| byte as i8)
}

impl<
        const GRID: usize,
        const INDEX_BITS: u32,
        const BYTES: usize,
        const HIGH: u32,
        const SIGNS: usize,
        D: GridDelta,
        const LEAST: i32,
        const GREATEST: i32,
    > Codes for Grid<GRID, INDEX_BITS, BYTES, HIGH, SIGNS, D, LEAST, GREATEST>
{
    #[cfg(target_arch = "x86_64")]
    const LEAST: i32 = Self::DOMAIN.0;
    #[cfg(target_arch = "x86_64")]
    const GREATEST: i32 = Self::DOMAIN.1;

    #[inline(always)]
    unsafe fn values(at: At) -> [i8; PACKET] {
        let (points, signs, deltas) = unsafe { Self::parts(at) };
        let mut values = [0i8; PACKET];
        for (e, point) in points.into_iter().enumerate() {
            values[8 * e..8 * e + 8]
                .copy_from_slice(&D::apply(grid_values(point, (signs >> (8 * e)) & 0xff), deltas >> (8 * e)));
        }
        values
    }

    // The points' bytes, the negative lanes' bytes negated as
    // `grid_values` negates them (`(m ^ -1) - (-1) = -m`), then the deltas.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn neon(at: At) -> [std::arch::aarch64::int8x16_t; 2] {
        use std::arch::aarch64::*;
        unsafe {
            let (points, signs, deltas) = Self::parts(at);
            let mut values = [
                vcombine_s8(vcreate_s8(points[0]), vcreate_s8(points[1])),
                vcombine_s8(vcreate_s8(points[2]), vcreate_s8(points[3])),
            ];
            if Self::SIGN_BITS > 0 {
                let negative = packed_neon::lane_masks(signs);
                for (values, negative) in values.iter_mut().zip(negative) {
                    *values = vsubq_s8(veorq_s8(*values, negative), negative);
                }
            }
            D::neon(values, deltas)
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn x86(at: At) -> std::arch::x86_64::__m256i {
        use std::arch::x86_64::*;
        unsafe {
            let (points, negative, deltas) = Self::x86_parts(at);
            let values = if Self::SIGN_BITS > 0 {
                _mm256_sub_epi8(_mm256_xor_si256(points, negative), negative)
            } else {
                points
            };
            D::x86(values, deltas)
        }
    }

    // A signed grid's points are its magnitudes, its lane signs their signs.
    #[cfg(target_arch = "x86_64")]
    const MAGNITUDES: bool = Self::SIGN_BITS > 0 && D::BITS == 0;

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn x86_signed_pair(at: At) -> [[std::arch::x86_64::__m256i; 2]; 2] {
        use std::arch::x86_64::*;
        assert!(Self::MAGNITUDES, "only a signed grid's points are magnitudes");
        let mut pair = [[unsafe { _mm256_setzero_si256() }; 2]; 2];
        for (packet, pair) in pair.iter_mut().enumerate() {
            let (magnitudes, negative, _) = unsafe { Self::x86_parts(at.packet(at.packet + packet)) };
            *pair = [magnitudes, unsafe { _mm256_or_si256(negative, _mm256_set1_epi8(1)) }];
        }
        pair
    }

    #[cfg(target_arch = "x86_64")]
    const RECORDS_GRID_OFFSET: Option<i32> = match Self::POINTS {
        tables::GridPoints::Lanes8(_) | tables::GridPoints::Lanes4(_) if Self::SIGN_BITS > 0 && D::BITS == 0 => Some(0),
        tables::GridPoints::Lanes8(_)
            if Self::SIGN_BITS == 0
                && D::BITS == 1
                && (GREATEST - LEAST) <= 127 =>
        {
            Some(Self::DOMAIN.0)
        }
        _ => None,
    };

    #[cfg(target_arch = "x86_64")]
    const GRID_ENTRY_LAYOUT: Option<(usize, u32)> = Some((BYTES, HIGH));

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn x86_records_kblock_avx512<V: Vectors>(
        entries_vec: std::arch::x86_64::__m256i,
        act512: std::arch::x86_64::__m512i,
        neg_act512: std::arch::x86_64::__m512i,
    ) -> std::arch::x86_64::__m128i {
        use std::arch::x86_64::*;
        const EXPAND_MASK8: [u64; 256] = {
            let mut tbl = [0u64; 256];
            let mut i = 0usize;
            while i < 256 {
                let mut m = 0u64;
                let mut b = 0usize;
                while b < 8 {
                    if (i & (1 << b)) != 0 {
                        m |= 0xffu64 << (8 * b);
                    }
                    b += 1;
                }
                tbl[i] = m;
                i += 1;
            }
            tbl
        };
        let mask = ((1u32 << INDEX_BITS) - 1) as i32;
        let sign_shift = match Self::POINTS {
            tables::GridPoints::Lanes8(_) => INDEX_BITS,
            tables::GridPoints::Lanes4(_) => 2 * INDEX_BITS,
        };
        unsafe {
            let v512 = match Self::POINTS {
                tables::GridPoints::Lanes8(table) => {
                    let idx = _mm256_and_si256(entries_vec, _mm256_set1_epi32(mask));
                    _mm512_i32gather_epi64::<8>(idx, table.as_ptr().cast())
                }
                tables::GridPoints::Lanes4(table) => {
                    let mask_v = _mm256_set1_epi32(mask);
                    let lo_idx = _mm256_and_si256(entries_vec, mask_v);
                    let hi_idx = _mm256_and_si256(_mm256_srl_epi32(entries_vec, _mm_cvtsi32_si128(INDEX_BITS as i32)), mask_v);
                    let perm_idx = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
                    let idx16 = _mm512_permutex2var_epi32(_mm512_castsi256_si512(lo_idx), perm_idx, _mm512_castsi256_si512(hi_idx));
                    _mm512_i32gather_epi32::<4>(idx16, table.as_ptr().cast())
                }
            };
            let dots512 = if Self::SIGN_BITS > 0 {
                let shifted = _mm256_srl_epi32(entries_vec, _mm_cvtsi32_si128(sign_shift as i32));
                let s_masked = _mm256_and_si256(shifted, _mm256_set1_epi32(Self::SIGN_MASK as i32));
                // Pack the low byte of each of the 8 u32 lanes into a u64.
                let shuf = _mm256_setr_epi8(
                    0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                    0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                );
                let packed = _mm256_shuffle_epi8(s_masked, shuf);
                let lo32 = _mm_cvtsi128_si32(_mm256_castsi256_si128(packed)) as u32;
                let hi32 = _mm_cvtsi128_si32(_mm256_extracti128_si256::<1>(packed)) as u32;
                let signs64 = u64::from(lo32) | (u64::from(hi32) << 32);
                let mask64 = match Self::SIGNED {
                    GridSigns::ParityPlus7 => {
                        let p = signs64 ^ (signs64 >> 4);
                        let p = p ^ (p >> 2);
                        let p = p ^ (p >> 1);
                        signs64 | ((p & 0x0101_0101_0101_0101) << 7)
                    }
                    GridSigns::Explicit8 => signs64,
                    GridSigns::None => 0,
                };
                let signed_act512 = _mm512_mask_mov_epi8(act512, mask64, neg_act512);
                _mm512_dpbusd_epi32(_mm512_setzero_si512(), v512, signed_act512)
            } else {
                let d_mask8 = _mm256_test_epi32_mask(entries_vec, _mm256_set1_epi32(1i32 << INDEX_BITS));
                let delta_mask64 = *EXPAND_MASK8.get_unchecked(d_mask8 as usize);
                let mut scaled = v512;
                for _ in 0..D::EXPONENT {
                    scaled = _mm512_add_epi8(scaled, scaled);
                }
                let shifted = _mm512_add_epi8(scaled, _mm512_set1_epi8((1 - LEAST) as i8));
                let w_u8 = _mm512_mask_sub_epi8(shifted, delta_mask64, shifted, _mm512_set1_epi8(2));
                _mm512_dpbusd_epi32(_mm512_setzero_si512(), w_u8, act512)
            };
            // Zero-vphaddd 512-bit horizontal reduction of each 4-lane 128-bit chunk.
            let t1 = _mm512_add_epi32(dots512, _mm512_shuffle_epi32::<0b01_00_11_10>(dots512));
            let t2 = _mm512_add_epi32(t1, _mm512_shuffle_epi32::<0b10_11_00_01>(t1));
            let perm = _mm512_permutexvar_epi32(
                _mm512_setr_epi32(0, 4, 8, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
                t2,
            );
            _mm512_castsi512_si128(perm)
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn x86_records_kblock<V: Vectors>(entries: [u32; 8], act_ptr: *const i8) -> std::arch::x86_64::__m128i {
        use std::arch::x86_64::*;
        unsafe {
            if V::AVX512_VNNI {
                let entries_vec = _mm256_loadu_si256(entries.as_ptr().cast());
                let act512 = _mm512_loadu_si512(act_ptr.cast());
                let neg_act512 = _mm512_sub_epi8(_mm512_setzero_si512(), act512);
                return Self::x86_records_kblock_avx512::<V>(entries_vec, act512, neg_act512);
            }
        }
        let mask = (1u32 << INDEX_BITS) - 1;
        let sign_shift = match Self::POINTS {
            tables::GridPoints::Lanes8(_) => INDEX_BITS,
            tables::GridPoints::Lanes4(_) => 2 * INDEX_BITS,
        };
        unsafe {
            let v_vecs = match Self::POINTS {
                tables::GridPoints::Lanes8(table) => {
                    let base = table.as_ptr();
                    let mut pts = [0u64; 8];
                    for e in 0..8 {
                        // SAFETY: `(entries[e] & mask) < (1 << INDEX_BITS) <= table.len()`.
                        pts[e] = *base.add((entries[e] & mask) as usize);
                    }
                    [
                        _mm256_loadu_si256(pts.as_ptr().cast()),
                        _mm256_loadu_si256(pts.as_ptr().add(4).cast()),
                    ]
                }
                tables::GridPoints::Lanes4(table) => {
                    let base = table.as_ptr();
                    let mut pts = [0u32; 16];
                    for e in 0..8 {
                        // SAFETY: both masked indices are `< (1 << INDEX_BITS) <= table.len()`.
                        pts[2 * e] = *base.add((entries[e] & mask) as usize);
                        pts[2 * e + 1] = *base.add(((entries[e] >> INDEX_BITS) & mask) as usize);
                    }
                    [
                        _mm256_loadu_si256(pts.as_ptr().cast()),
                        _mm256_loadu_si256(pts.as_ptr().add(8).cast()),
                    ]
                }
            };
            let mut dots = [_mm256_setzero_si256(); 2];
            for p in 0..2 {
                let v256 = v_vecs[p];
                let act256 = packed_x86::load(act_ptr.add(32 * p));
                dots[p] = if Self::SIGN_BITS > 0 {
                    let mut signs = 0u32;
                    for e in 0..4 {
                        signs |= ((entries[4 * p + e] >> sign_shift) & Self::SIGN_MASK) << (8 * e);
                    }
                    let neg = packed_x86::lane_masks(Self::SIGNED.lanes4(signs));
                    let signed_act = _mm256_sign_epi8(act256, _mm256_or_si256(neg, _mm256_set1_epi8(1)));
                    packed_x86::dot::<V>(_mm256_setzero_si256(), v256, signed_act)
                } else {
                    let mut deltas = 0u32;
                    for e in 0..4 {
                        deltas |= ((entries[4 * p + e] >> INDEX_BITS) & 1) << (8 * e);
                    }
                    let w_i8 = D::x86(v256, deltas);
                    let w_u8 = packed_x86::operands(w_i8, LEAST);
                    packed_x86::dot::<V>(_mm256_setzero_si256(), w_u8, act256)
                };
            }
            let h1 = _mm256_hadd_epi32(dots[0], dots[1]);
            let h2 = _mm256_hadd_epi32(h1, h1);
            _mm_unpacklo_epi32(_mm256_castsi256_si128(h2), _mm256_extracti128_si256::<1>(h2))
        }
    }
}

impl<
        const GRID: usize,
        const INDEX_BITS: u32,
        const BYTES: usize,
        const HIGH: u32,
        const SIGNS: usize,
        D: GridDelta,
        const LEAST: i32,
        const GREATEST: i32,
    > Grid<GRID, INDEX_BITS, BYTES, HIGH, SIGNS, D, LEAST, GREATEST>
{
    /// The packet's points (each entry's in its eight lanes), its negative
    /// lanes (all ones where the lane sign is set; none without signs) and
    /// its deltas (`Grid::parts`).
    ///
    /// # Safety
    /// As [`Codes::x86`].
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn x86_parts(at: At) -> (std::arch::x86_64::__m256i, std::arch::x86_64::__m256i, u32) {
        use std::arch::x86_64::*;
        unsafe {
            let (points, signs, deltas) = Self::parts(at);
            let points = _mm256_set_epi64x(points[3] as i64, points[2] as i64, points[1] as i64, points[0] as i64);
            let negative = if Self::SIGN_BITS > 0 { packed_x86::lane_masks(signs) } else { _mm256_setzero_si256() };
            (points, negative, deltas)
        }
    }
}

/// The encodings of a stored scale, bias or factor
/// (`registry::ScaleEncoding`), each read as its exact value.
pub mod scales {
    #[derive(Clone, Copy, Debug)]
    pub struct F16;
    #[derive(Clone, Copy, Debug)]
    pub struct Bf16;
    #[derive(Clone, Copy, Debug)]
    pub struct F32;
    /// OCP E8M0: `2^(e - 127)`; 0xff is NaN.
    #[derive(Clone, Copy, Debug)]
    pub struct E8m0;
    /// NVIDIA unsigned E4M3 (the sign bit ignored); 0x7f is NaN.
    #[derive(Clone, Copy, Debug)]
    pub struct Ue4m3;
}

/// A stored scale's encoding.
pub trait Scale: Copy + Send + Sync + 'static {
    const BYTES: usize;
    /// The exponent of the least bit a finite value of the encoding can
    /// have: its least subnormal's.
    const LEAST: i32;

    /// The scale stored at `at`.
    ///
    /// # Safety
    /// `at` addresses `BYTES` bytes.
    unsafe fn read(at: *const u8) -> f32;

    /// The eight scales at `first`, `stride` bytes apart, one a lane, each
    /// exactly as [`Scale::read`] reads it.
    ///
    /// # Safety
    /// Each addresses `BYTES` bytes; the caller's tier has 256-bit vectors
    /// and FMA.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn read8(first: *const u8, stride: usize) -> std::arch::x86_64::__m256 {
        let scales = unsafe { read8_each::<Self>(first, stride) };
        unsafe { std::arch::x86_64::_mm256_loadu_ps(scales.as_ptr()) }
    }

    /// [`Scale::read8`]'s NEON form: lanes 0..4 and 4..8.
    ///
    /// # Safety
    /// Each addresses `BYTES` bytes.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn read8_neon(
        first: *const u8,
        stride: usize,
    ) -> [std::arch::aarch64::float32x4_t; 2] {
        use std::arch::aarch64::*;
        let scales = unsafe { read8_each::<Self>(first, stride) };
        unsafe { [vld1q_f32(scales.as_ptr()), vld1q_f32(scales.as_ptr().add(4))] }
    }
}

/// The eight scales of [`Scale::read8`], each read alone.
///
/// # Safety
/// As [`Scale::read8_neon`].
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
unsafe fn read8_each<S: Scale>(first: *const u8, stride: usize) -> [f32; 8] {
    let mut scales = [0.0f32; 8];
    for (r, scale) in scales.iter_mut().enumerate() {
        *scale = unsafe { S::read(first.add(r * stride)) };
    }
    scales
}

impl scales::F16 {
    /// The eight stored words at `first`, `stride` bytes apart.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[inline(always)]
    unsafe fn words8(first: *const u8, stride: usize) -> [u16; 8] {
        let mut words = [0u16; 8];
        for (r, word) in words.iter_mut().enumerate() {
            *word = unsafe { read(first.add(r * stride)) };
        }
        words
    }
}

/// Eight scales widen as one vector (`Dense::widen_*`), straight from the
/// plane where they are adjacent.
impl Scale for scales::F16 {
    const BYTES: usize = 2;
    const LEAST: i32 = -24;
    #[inline(always)]
    unsafe fn read(at: *const u8) -> f32 {
        f16_to_f32(unsafe { read(at) })
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn read8(first: *const u8, stride: usize) -> std::arch::x86_64::__m256 {
        type Widen = crate::element::F16;
        if stride == Self::BYTES {
            return unsafe { Widen::widen_x86(first.cast()) };
        }
        let words = unsafe { Self::words8(first, stride) };
        unsafe { Widen::widen_x86(words.as_ptr()) }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn read8_neon(
        first: *const u8,
        stride: usize,
    ) -> [std::arch::aarch64::float32x4_t; 2] {
        type Widen = crate::element::F16;
        if stride == Self::BYTES {
            return unsafe { Widen::widen_neon(first.cast()) };
        }
        let words = unsafe { Self::words8(first, stride) };
        unsafe { Widen::widen_neon(words.as_ptr()) }
    }
}

impl Scale for scales::Bf16 {
    const BYTES: usize = 2;
    const LEAST: i32 = -133;
    #[inline(always)]
    unsafe fn read(at: *const u8) -> f32 {
        bf16_to_f32(unsafe { read(at) })
    }
}

impl Scale for scales::F32 {
    const BYTES: usize = 4;
    const LEAST: i32 = -149;
    #[inline(always)]
    unsafe fn read(at: *const u8) -> f32 {
        f32::from_bits(unsafe { read(at) })
    }
}

impl Scale for scales::E8m0 {
    const BYTES: usize = 1;
    const LEAST: i32 = -127;
    #[inline(always)]
    unsafe fn read(at: *const u8) -> f32 {
        match unsafe { *at } {
            0 => f32::from_bits(0x0040_0000),
            0xff => f32::NAN,
            exponent => f32::from_bits(u32::from(exponent) << 23),
        }
    }
}

impl Scale for scales::Ue4m3 {
    const BYTES: usize = 1;
    const LEAST: i32 = -9;
    #[inline(always)]
    unsafe fn read(at: *const u8) -> f32 {
        unsafe { *UE4M3_F32.get_unchecked(usize::from(*at)) }
    }
}

/// `2^exponent`, exactly.
const fn power2(exponent: i32) -> f32 {
    assert!(-126 <= exponent && exponent <= 127, "a normal power of two");
    f32::from_bits(((127 + exponent) as u32) << 23)
}

/// `2^exponent` to fold into every value of scale encoding `S`, which it
/// scales exactly: none of their bits falls below `f32`'s least, `2^-149`.
/// A folded scale times a code is then one rounding of the scale times the
/// code's value, as the registry decodes it; a fold that could round fails
/// to compile.
const fn fold<S: Scale>(exponent: i32) -> f32 {
    assert!(
        exponent <= 0 && S::LEAST + exponent >= -149,
        "a power of two folds into a scale only where it scales every value exactly"
    );
    power2(exponent)
}

/// A packet's coefficients: a coefficient component.
pub trait Coefficients: Copy + Send + Sync + 'static {
    /// Whether a value is `scale * value + bias` (fused) rather than
    /// `scale * value`.
    const BIASED: bool;

    /// Whether the bias term from [`tile::Side::minimums`] is subtracted.
    const SUBTRACT_BIAS: bool = false;

    /// The (scale, bias) of values `0..16` and `16..32` of packet `at` of
    /// rows of `STORAGE`-value storage groups.
    ///
    /// # Safety
    /// `at` is a packet of a row.
    unsafe fn decode<const STORAGE: usize>(at: At) -> [(f32, f32); 2];

    /// [`Format::dot_q8`] of rows whose codes are `C`, over the first
    /// `packets` packets of block `b`.
    ///
    /// # Safety
    /// As [`Format::dot_q8`], with `packets` the block's packets below `k`.
    unsafe fn dot_q8<C: Codes, const STORAGE: usize, const R: usize, const M: usize, V: Vectors>(
        rows: &[Row; R],
        b: usize,
        packets: usize,
        x: [&Q8Block; M],
    ) -> [[f32; M]; R];

    /// Values of the units the tile kernel sums apart (`tile`): a
    /// coefficient group, at most a packet.
    const UNIT: usize;

    /// Whether each unit's coefficient is an integer (a scale code), so the
    /// units' sums are widened by `Side::widen` and added in `tile::Scaled`.
    const INTEGER_UNITS: bool;

    /// The largest magnitude of a unit's integer and of a minimum code.
    const MAGNITUDE: i32;

    /// The tile kernel's accumulator of a block against `W` activation
    /// rows, which takes each unit's exact integers as the core forms them:
    /// `tile::Scaled` with integer unit coefficients, else `tile::Sums`.
    type Units<const W: usize>: tile::Integers<W>;

    /// The coefficients of block `b` (its first `packets` packets) of the
    /// eight `rows` as the tile kernel's combine takes them: with `panel`
    /// (lanes of one rows8 tile, `Row::panel_tile`) each record's eight
    /// read as vectors from its span, else row by row.
    ///
    /// # Safety
    /// Each row is a row of the format, and block `b` lies in it.
    unsafe fn tile_side<const STORAGE: usize, V: Vectors>(rows: &[Row; 8], b: usize, packets: usize, panel: bool, side: &mut tile::Side);

    /// Each of the `W` activation rows' products with the eight rows, from
    /// the block's accumulator `units`: the single-row dot's `f32`
    /// arithmetic, in its order, every row a lane.
    fn tile_combine<V: Vectors, const W: usize, const R: usize>(side: &tile::Side, units: &Self::Units<W>, x: &Q8Tile<R>) -> [[f32; 8]; W];

    /// [`Format::dot_q8_tiles`] of rows whose codes are `C`.
    ///
    /// # Safety
    /// As [`Format::dot_q8_tiles`].
    #[inline(always)]
    unsafe fn dot_q8_tiles<C: Codes, V: Vectors>(first: *const u8, geometry: &RowGeometry, x: &[Q8Block], k: usize, out: &mut [f32]) -> bool {
        let _ = (first, geometry, x, k, out);
        false
    }

    /// The quantized dot's contract for block `b` (its first `packets`
    /// packets) of `row` and `x`, written plainly from the row's values and
    /// coefficients as the decode reads them: the tests' reference.
    #[cfg(test)]
    unsafe fn reference<C: Codes, const STORAGE: usize>(row: &Row, b: usize, packets: usize, x: &Q8Block) -> f32;
}

/// The activation code sum of values `16 h .. 16 h + 16` of packet `local`
/// of `x`'s block, or with `whole` of the whole packet.
#[inline(always)]
fn activation_sum(x: &Q8Block, local: usize, half: usize, whole: bool) -> i32 {
    if whole {
        i32::from(x.sums[2 * local]) + i32::from(x.sums[2 * local + 1])
    } else {
        i32::from(x.sums[2 * local + half])
    }
}

/// A k-block's 64 activation codes at `x` in the byte order of an `mma16`
/// lane pair's code bytes (`Hier::dot_tile16`): register `p` holds lanes
/// `2p` and `2p + 1`, byte `16t + 4s + j` column `16s + [2t, 2t + 8, 2t +
/// 1, 2t + 9][j]`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn permuted_activations(x: *const i8) -> [std::arch::x86_64::__m256i; 2] {
    use std::arch::x86_64::*;
    // The byte of step `s` of lane `t` taking column `c` of the step, or
    // none (0x80).
    const fn masks() -> [[[i8; 32]; 4]; 2] {
        let mut masks = [[[-128i8; 32]; 4]; 2];
        let mut pair = 0;
        while pair < 2 {
            let mut s = 0;
            while s < 4 {
                let mut half = 0;
                while half < 2 {
                    let t = 2 * pair + half;
                    let columns = [2 * t, 2 * t + 8, 2 * t + 1, 2 * t + 9];
                    let mut j = 0;
                    while j < 4 {
                        masks[pair][s][16 * half + 4 * s + j] = columns[j] as i8;
                        j += 1;
                    }
                    half += 1;
                }
                s += 1;
            }
            pair += 1;
        }
        masks
    }
    const MASKS: [[[i8; 32]; 4]; 2] = masks();
    // Loops, not closures: a closure would not take the caller's target
    // features, and its intrinsics would not inline.
    let mut out = [unsafe { _mm256_setzero_si256() }; 2];
    for s in 0..4 {
        unsafe {
            let step = _mm256_broadcastsi128_si256(_mm_loadu_si128(x.add(16 * s).cast()));
            for pair in 0..2 {
                out[pair] = _mm256_or_si256(out[pair], _mm256_shuffle_epi8(step, _mm256_loadu_si256(MASKS[pair][s].as_ptr().cast())));
            }
        }
    }
    out
}

/// Computes the exact integer step sums `steps[r][block]` (four 16-column
/// steps per 64-column k-block, in column order) and the per-weight offset for
/// the 16 rows of one `mma16` nibble-lane tile (`Codes::NIBBLE_LANES`) over
/// `packets` packets of block `b`, using pre-permuted `activations`.
///
/// Shared single-owner kernel for both `Hier::dot_tile16` (`q4k`, `q5k`,
/// `q3k`, `q2k`, `iq4xs`) and `Direct::dot_q8_tiles` (`iq4g32s`, `q4g32`,
/// `q4g64`, `q2g64`).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn dot_nibble_lanes_tile16<C: Codes, V: Vectors>(
    row: &Row,
    stride: usize,
    b: usize,
    packets: usize,
    activations: &[[std::arch::x86_64::__m256i; 2]],
) -> ([[std::arch::x86_64::__m128i; 4]; 16], i32) {
    use std::arch::x86_64::*;
    let lanes_kind = C::NIBBLE_LANES.expect("nibble lanes");
    let high = match lanes_kind {
        NibbleLanes::Affine { high, .. } => high,
        NibbleLanes::Table(_) => 0,
    };
    let blocks = packets / 2;
    let mma16 = row.mma16.as_ref().expect("an mma16 tile");
    let first = (mma16.first_packet + b * (Q8_BLOCK / PACKET)) / 2;
    let [low_plane, high_plane] = &mma16.planes;
    // Each k-block's lanes `4g .. 4g + 4` of each code plane: together
    // (`Row::lanes_whole`), wherever the k-block's lanes lie.
    let mut low = [[std::ptr::null(); 8]; 4];
    let mut highs = [[std::ptr::null(); 8]; 4];
    for block in 0..blocks {
        let lanes = 32 * (first + block);
        for (plane, quads) in [(low_plane, &mut low[block]), (high_plane, &mut highs[block])]
            .into_iter()
            .take(1 + (high > 0) as usize)
        {
            *quads = plane.quads(lanes);
            // Lines read ahead, so a cold matrix streams instead of
            // stalling a call at a time: this tile's next storage
            // group's same lanes, which this call reads next, and the
            // next tile's, which the next tile reads (a prefetch past
            // the matrix is a hint, never a fault).
            let next = plane.quads(lanes + 128);
            for g in 0..8 {
                for at in [next[g], quads[g].wrapping_add(16 * stride)] {
                    unsafe { _mm_prefetch::<_MM_HINT_T0>(at.cast()) };
                }
            }
        }
    }
    let mut steps = [[unsafe { _mm_setzero_si128() }; 4]; 16];
    let offset = match lanes_kind {
        NibbleLanes::Affine { low: low_bits, high, offset } => {
            for block in 0..blocks {
                let activations = activations[block];
                for pairs in 0..4 {
                    unsafe {
                        let nibble = _mm256_set1_epi8(0x0f);
                        let mut products = [[_mm256_setzero_si256(); 2]; 2];
                        for half in 0..2 {
                            for (pair, products) in products.iter_mut().enumerate() {
                                let g = 2 * pairs + pair;
                                // Lanes `4g + 2 half` and the next.
                                let (mut first, mut second) = if low_bits == 4 {
                                    let bytes = _mm256_loadu_si256(low[block][g].add(2 * half * low_plane.unit).cast());
                                    (_mm256_and_si256(bytes, nibble), _mm256_and_si256(_mm256_srli_epi16::<4>(bytes), nibble))
                                } else {
                                    let packed = _mm_loadu_si128(low[block][g].add(2 * half * low_plane.unit).cast());
                                    let lo_nib = _mm_and_si128(packed, _mm_set1_epi8(0x0f));
                                    let hi_nib = _mm_and_si128(_mm_srli_epi16::<4>(packed), _mm_set1_epi8(0x0f));
                                    let unpacked = _mm256_set_m128i(_mm_unpackhi_epi8(lo_nib, hi_nib), _mm_unpacklo_epi8(lo_nib, hi_nib));
                                    let two = _mm256_set1_epi8(0x03);
                                    (_mm256_and_si256(unpacked, two), _mm256_and_si256(_mm256_srli_epi16::<2>(unpacked), two))
                                };
                                if high > 0 {
                                    let [first_high, second_high] = high_bits(highs[block][g].add(2 * half * high_plane.unit), low_bits, high);
                                    first = _mm256_or_si256(first, first_high);
                                    second = _mm256_or_si256(second, second_high);
                                }
                                // Codes below 64 times activations of at most
                                // 127: two products a pair and two pairs fit 16
                                // bits.
                                products[0] = _mm256_add_epi16(products[0], _mm256_maddubs_epi16(first, activations[half]));
                                products[1] = _mm256_add_epi16(products[1], _mm256_maddubs_epi16(second, activations[half]));
                            }
                        }
                        let ones = _mm256_set1_epi16(1);
                        for (pair, products) in products.iter().enumerate() {
                            for upper in 0..2 {
                                // Lanes `[s0..s4 | s0..s4]` of lanes t and
                                // t + 1: their halves added, the k-block's four
                                // steps.
                                let lanes = _mm256_madd_epi16(products[upper], ones);
                                steps[2 * pairs + pair + 8 * upper][block] =
                                    _mm_add_epi32(_mm256_castsi256_si128(lanes), _mm256_extracti128_si256::<1>(lanes));
                            }
                        }
                    }
                }
            }
            offset
        }
        NibbleLanes::Table(table) => {
            if V::QUANTIZED_DOTS == 2 {
                // VNNI (`vpdpbusd`): shift codebook entries into unsigned bytes
                // `table[r] - C::LEAST` (`<= 255`) so every 32 weights need only
                // one `pshufb` + one `vpdpbusd` with exact i32 accumulation.
                let least = C::LEAST;
                let mut shifted = [0i8; 16];
                for i in 0..16 {
                    shifted[i] = (i32::from(table[i]) - least) as u8 as i8;
                }
                let lut = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(shifted.as_ptr().cast())) };
                let nibble = unsafe { _mm256_set1_epi8(0x0f) };
                for block in 0..blocks {
                    let activations = activations[block];
                    for pairs in 0..4 {
                        unsafe {
                            let mut acc = [[_mm256_setzero_si256(); 2]; 2];
                            for half in 0..2 {
                                let act = activations[half];
                                for (pair, acc) in acc.iter_mut().enumerate() {
                                    let g = 2 * pairs + pair;
                                    let bytes = _mm256_loadu_si256(low[block][g].add(2 * half * low_plane.unit).cast());
                                    let first = _mm256_shuffle_epi8(lut, _mm256_and_si256(bytes, nibble));
                                    let second = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16::<4>(bytes), nibble));
                                    acc[0] = packed_x86::dpbusd::<V>(acc[0], first, act);
                                    acc[1] = packed_x86::dpbusd::<V>(acc[1], second, act);
                                }
                            }
                            for (pair, acc) in acc.iter().enumerate() {
                                for upper in 0..2 {
                                    steps[2 * pairs + pair + 8 * upper][block] = _mm_add_epi32(
                                        _mm256_castsi256_si128(acc[upper]),
                                        _mm256_extracti128_si256::<1>(acc[upper]),
                                    );
                                }
                            }
                        }
                    }
                }
                least
            } else {
                // AVX2 (`pmaddubsw`): split codebook into unsigned magnitudes
                // `|table[r]| <= 127` and signs `±1` so each pair sum fits i16
                // without saturation (`2 * 127 * 127 = 32258 <= 32767`), then
                // widen immediately to i32. No offset correction needed (`0`).
                let mut mag = [0i8; 16];
                let mut sgn = [0i8; 16];
                for i in 0..16 {
                    mag[i] = table[i].unsigned_abs() as i8;
                    sgn[i] = if table[i] < 0 { -1 } else { 1 };
                }
                let mag_lut = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(mag.as_ptr().cast())) };
                let sgn_lut = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(sgn.as_ptr().cast())) };
                let nibble = unsafe { _mm256_set1_epi8(0x0f) };
                let ones = unsafe { _mm256_set1_epi16(1) };
                for block in 0..blocks {
                    let activations = activations[block];
                    for pairs in 0..4 {
                        unsafe {
                            let mut acc = [[_mm256_setzero_si256(); 2]; 2];
                            for half in 0..2 {
                                let act = activations[half];
                                for (pair, acc) in acc.iter_mut().enumerate() {
                                    let g = 2 * pairs + pair;
                                    let bytes = _mm256_loadu_si256(low[block][g].add(2 * half * low_plane.unit).cast());
                                    let r0 = _mm256_and_si256(bytes, nibble);
                                    let r1 = _mm256_and_si256(_mm256_srli_epi16::<4>(bytes), nibble);
                                    let p0 = _mm256_maddubs_epi16(
                                        _mm256_shuffle_epi8(mag_lut, r0),
                                        _mm256_sign_epi8(act, _mm256_shuffle_epi8(sgn_lut, r0)),
                                    );
                                    let p1 = _mm256_maddubs_epi16(
                                        _mm256_shuffle_epi8(mag_lut, r1),
                                        _mm256_sign_epi8(act, _mm256_shuffle_epi8(sgn_lut, r1)),
                                    );
                                    acc[0] = _mm256_add_epi32(acc[0], _mm256_madd_epi16(p0, ones));
                                    acc[1] = _mm256_add_epi32(acc[1], _mm256_madd_epi16(p1, ones));
                                }
                            }
                            for (pair, acc) in acc.iter().enumerate() {
                                for upper in 0..2 {
                                    steps[2 * pairs + pair + 8 * upper][block] = _mm_add_epi32(
                                        _mm256_castsi256_si128(acc[upper]),
                                        _mm256_extracti128_si256::<1>(acc[upper]),
                                    );
                                }
                            }
                        }
                    }
                }
                0
            }
        }
    };
    (steps, offset)
}

/// The high bits of an `mma16` lane pair's codes at `bytes` (`high` bits a
/// code: a lane's step of `high` bytes, slot `q` at bit `high q`), shifted
/// to bit 4, in the byte order of its low nibbles (`permuted_activations`'):
/// row `g`'s (slot `2j` of byte `j`'s step), then row `g + 8`'s (slot
/// `2j + 1`).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn high_bits(bytes: *const u8, low: u32, high: u32) -> [std::arch::x86_64::__m256i; 2] {
    use std::arch::x86_64::*;
    unsafe {
        match high {
            1 => {
                // Lane t's step s is byte 4t + s; slot q is bit q.
                const SPREAD: [i8; 32] = {
                    let mut spread = [0i8; 32];
                    let mut i = 0;
                    while i < 32 {
                        spread[i] = (4 * (i / 16) + (i % 16) / 4) as i8;
                        i += 1;
                    }
                    spread
                };
                let lanes = _mm256_set1_epi64x(std::ptr::read_unaligned(bytes.cast::<i64>()));
                let spread = _mm256_shuffle_epi8(lanes, _mm256_loadu_si256(SPREAD.as_ptr().cast()));
                // Byte j of a step: bits 2j (row g) and 2j + 1 (row g + 8).
                let bit = _mm256_set1_epi8(1i8 << low);
                let mut rows = [_mm256_setzero_si256(); 2];
                for (upper, first) in [1i32, 2].into_iter().enumerate() {
                    let bits = _mm256_set1_epi32(first | first << 10 | first << 20 | first << 30);
                    let set = _mm256_cmpeq_epi8(_mm256_and_si256(spread, bits), bits);
                    rows[upper] = _mm256_and_si256(set, bit);
                }
                rows
            }
            2 => {
                // Lane t's step s is bytes 8t + 2s, +1; slot q is bits 2q,
                // byte q / 4 of the step: byte j's slots 2j, 2j + 1 lie in
                // the step's byte j / 2, at bits 4 (j % 2) and 4 (j % 2) + 2.
                const SPREAD: [i8; 32] = {
                    let mut spread = [0i8; 32];
                    let mut i = 0;
                    while i < 32 {
                        let (t, s, j) = (i / 16, (i % 16) / 4, i % 4);
                        spread[i] = (8 * t + 2 * s + j / 2) as i8;
                        i += 1;
                    }
                    spread
                };
                const ODD: [i8; 32] = {
                    let mut odd = [0i8; 32];
                    let mut i = 0;
                    while i < 32 {
                        odd[i] = if i % 2 == 1 { -1 } else { 0 };
                        i += 1;
                    }
                    odd
                };
                let lanes = _mm256_broadcastsi128_si256(_mm_loadu_si128(bytes.cast()));
                let spread = _mm256_shuffle_epi8(lanes, _mm256_loadu_si256(SPREAD.as_ptr().cast()));
                // Odd bytes j take the step byte's upper nibble.
                let nibbles = _mm256_blendv_epi8(spread, _mm256_srli_epi16::<4>(spread), _mm256_loadu_si256(ODD.as_ptr().cast()));
                let two = _mm256_set1_epi8(0x03);
                let first = _mm256_and_si256(nibbles, two);
                let second = _mm256_and_si256(_mm256_srli_epi16::<2>(nibbles), two);
                if low == 4 {
                    [_mm256_slli_epi16::<4>(first), _mm256_slli_epi16::<4>(second)]
                } else {
                    [_mm256_slli_epi16::<2>(first), _mm256_slli_epi16::<2>(second)]
                }
            }
            _ => unreachable!("a high plane of at most 2 bits"),
        }
    }
}

/// Coefficient groups of a packet under `GROUP`-value groups: 1 or 2.
const fn groups_per_packet(group: usize) -> usize {
    assert!(
        group == 16 || group % PACKET == 0,
        "coefficient groups of 16 or whole packets"
    );
    if group == 16 {
        2
    } else {
        1
    }
}

/// The exact integer dots of the first `packets` packets of `block` with
/// each activation block of `x`: `[m][h][local]`, per `GROUP`-value
/// coefficient group of a packet (the whole packet in `h = 0` when a group
/// covers it), as `f32`: a dot of 32 products of at most 128 x 255 is below
/// 2^24 in magnitude, so its `f32` is exact, and it converts in the vectors
/// that reduce it.
#[inline(always)]
unsafe fn packet_dots<
    C: Codes,
    const STORAGE: usize,
    const M: usize,
    const GROUP: usize,
    V: Vectors,
>(
    block: &Block,
    packets: usize,
    x: [&Q8Block; M],
) -> [[[f32; 8]; 2]; M] {
    let halves = const { groups_per_packet(GROUP) };
    let mut exact = [[[0.0f32; 8]; 2]; M];
    #[cfg(target_arch = "aarch64")]
    if V::QUANTIZED_DOTS >= 1 {
        use std::arch::aarch64::*;
        // A packet's products are four lanes; pairwise adds reduce four
        // packets' into one vector of their sums, which stays a vector (no
        // lane-by-lane reduction into general registers).
        let zero = unsafe { vdupq_n_s32(0) };
        let mut unpaired = [[zero; 2]; M];
        let mut pairs = [[[zero; 4]; 2]; M];
        for local in packets_of(packets) {
            let weights = unsafe { C::neon(block.at::<STORAGE>(local)) };
            for m in 0..M {
                let activations = x[m].codes[PACKET * local..].as_ptr();
                let (first, second) =
                    unsafe { (vld1q_s8(activations), vld1q_s8(activations.add(16))) };
                let products = unsafe {
                    if halves == 2 {
                        [
                            packed_neon::sdot(zero, weights[0], first),
                            packed_neon::sdot(zero, weights[1], second),
                        ]
                    } else {
                        let products = packed_neon::sdot(
                            packed_neon::sdot(zero, weights[0], first),
                            weights[1],
                            second,
                        );
                        [products, zero]
                    }
                };
                for h in 0..halves {
                    if local % 2 == 0 {
                        unpaired[m][h] = products[h];
                    } else {
                        pairs[m][h][local / 2] = unsafe { vpaddq_s32(unpaired[m][h], products[h]) };
                    }
                }
            }
        }
        for m in 0..M {
            for h in 0..halves {
                if packets % 2 == 1 {
                    pairs[m][h][packets / 2] = unsafe { vpaddq_s32(unpaired[m][h], zero) };
                }
                let pairs = pairs[m][h];
                unsafe {
                    let quads = [vpaddq_s32(pairs[0], pairs[1]), vpaddq_s32(pairs[2], pairs[3])];
                    vst1q_f32(exact[m][h].as_mut_ptr(), vcvtq_f32_s32(quads[0]));
                    vst1q_f32(exact[m][h].as_mut_ptr().add(4), vcvtq_f32_s32(quads[1]));
                }
            }
        }
        return exact;
    }
    #[cfg(target_arch = "x86_64")]
    if V::QUANTIZED_DOTS >= 1 {
        unsafe {
            use std::arch::x86_64::*;
            let shift = const { packed_x86::shift::<C>(packed_x86::Products::of::<V>()) };
            let least = const {
                match packed_x86::shift::<C>(packed_x86::Products::of::<V>()) {
                    Some(least) => least,
                    None => 0,
                }
            };
            // Per activation block, a block's eight packets reduce together:
            // the sums of their low and high halves (values 0..16, 16..32).
            for m in 0..M {
                let mut products = [_mm256_setzero_si256(); 8];
                for local in packets_of(packets) {
                    let weights = C::x86(block.at::<STORAGE>(local));
                    products[local] = packed_x86::product::<V>(weights, x[m], local, shift);
                }
                let (mut first, mut second) = packed_x86::halves8(products);
                if least != 0 {
                    // The shift's correction, `least Σ a`, a packet a lane:
                    // its halves' block sums times `least` (and 0), paired.
                    let sums = _mm256_loadu_si256(x[m].sums.as_ptr().cast());
                    let (low, high) = (least & 0xffff, least << 16);
                    first = _mm256_add_epi32(first, _mm256_madd_epi16(sums, _mm256_set1_epi32(low)));
                    second = _mm256_add_epi32(second, _mm256_madd_epi16(sums, _mm256_set1_epi32(high)));
                }
                if halves == 1 {
                    let whole = _mm256_add_epi32(first, second);
                    _mm256_storeu_ps(exact[m][0].as_mut_ptr(), _mm256_cvtepi32_ps(whole));
                } else {
                    _mm256_storeu_ps(exact[m][0].as_mut_ptr(), _mm256_cvtepi32_ps(first));
                    _mm256_storeu_ps(exact[m][1].as_mut_ptr(), _mm256_cvtepi32_ps(second));
                }
            }
        }
        return exact;
    }
    #[allow(unreachable_code)]
    {
        for local in packets_of(packets) {
            let values = unsafe { C::values(block.at::<STORAGE>(local)) };
            let dots = scalar_dots::<M, GROUP, V>(&values, x, local);
            for m in 0..M {
                for h in 0..halves {
                    exact[m][h][local] = dots[m][h] as f32;
                }
            }
        }
        exact
    }
}

/// The exact integer dots of one packet's `values` with packet `local` of
/// each activation block of `x`, per `GROUP`-value coefficient group (the
/// whole packet in `[0]` when a group covers it), by [`dot_i8_i8`].
#[inline(always)]
fn scalar_dots<const M: usize, const GROUP: usize, V: Vectors>(
    values: &[i8; PACKET],
    x: [&Q8Block; M],
    local: usize,
) -> [[i32; 2]; M] {
    let halves = const { groups_per_packet(GROUP) };
    let mut exact = [[0i32; 2]; M];
    for (exact, x) in exact.iter_mut().zip(x.iter()) {
        let activations: &[i8; PACKET] = x.codes[PACKET * local..PACKET * (local + 1)]
            .try_into()
            .expect("a packet of codes");
        for (h, exact) in exact.iter_mut().enumerate().take(halves) {
            *exact = if halves == 1 {
                dot_i8_i8::<V>(values, activations)
            } else {
                // Each sixteen-value group alone: the other half is zero.
                let mut half = [0i8; PACKET];
                half[16 * h..16 * h + 16].copy_from_slice(&values[16 * h..16 * h + 16]);
                dot_i8_i8::<V>(&half, activations)
            };
        }
    }
    exact
}

/// Direct coefficients (`CodingAxes::Direct`): per `GROUP` values a
/// stored scale of encoding `S` (and with `BIAS` a bias), the scales of a
/// storage group then its biases in the supers plane; values are scaled by
/// `2^CODE_EXPONENT`, folded into each scale exactly. A quantized dot sums
/// each group's exact integer products and accumulates `scale * products`
/// (and `bias * activation sum`), fused, in group order.
#[derive(Clone, Copy, Debug)]
pub struct Direct<S, const GROUP: usize, const BIAS: bool, const CODE_EXPONENT: i32>(
    PhantomData<S>,
);

impl<S: Scale, const GROUP: usize, const BIAS: bool, const CODE_EXPONENT: i32>
    Direct<S, GROUP, BIAS, CODE_EXPONENT>
{
    /// [`Coefficients::dot_q8`] of rows against four activation blocks on
    /// x86: per packet the four blocks' exact sums of a group in one vector,
    /// a block a lane, and each lane's combine a fused multiply-add in group
    /// order, as a block's own.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn dot_q8_four<
        C: Codes,
        const STORAGE: usize,
        const R: usize,
        const M: usize,
        V: Vectors,
    >(
        rows: &[Row; R],
        b: usize,
        packets: usize,
        x: [&Q8Block; M],
    ) -> [[f32; M]; R] {
        use std::arch::x86_64::*;
        let halves = const { groups_per_packet(GROUP) };
        let shift = const { packed_x86::shift::<C>(packed_x86::Products::of::<V>()) };
        let least = const {
            match packed_x86::shift::<C>(packed_x86::Products::of::<V>()) {
                Some(least) => least,
                None => 0,
            }
        };
        let mut out = [[0.0f32; M]; R];
        for (out, row) in out.iter_mut().zip(rows) {
            let block = Block::of::<STORAGE>(row, b);
            let mut sums = unsafe { _mm_setzero_ps() };
            for local in packets_of(packets) {
                let at = block.at::<STORAGE>(local);
                let weights = unsafe { C::x86(at) };
                let mut products = [unsafe { _mm256_setzero_si256() }; 4];
                for (products, x) in products.iter_mut().zip(x.iter()) {
                    *products = unsafe { packed_x86::product::<V>(weights, x, local, shift) };
                }
                // Low and high halves of the four blocks' sums.
                let halves4 = unsafe { packed_x86::halves4(products) };
                let (low, high) = unsafe {
                    (
                        _mm256_castsi256_si128(halves4),
                        _mm256_extracti128_si256::<1>(halves4),
                    )
                };
                let exact = if halves == 1 {
                    [unsafe { _mm_add_epi32(low, high) }, low]
                } else {
                    [low, high]
                };
                let coefficients = unsafe { Self::decode::<STORAGE>(at) };
                let d = unsafe { _mm_setr_ps(x[0].d[local], x[1].d[local], x[2].d[local], x[3].d[local]) };
                for h in 0..halves {
                    let (exact, (scale, bias)) = (exact[h], coefficients[h]);
                    let mut codes = [0i32; 4];
                    for m in 0..4 {
                        codes[m] = activation_sum(x[m], local, h, halves == 1);
                    }
                    let codes = unsafe { _mm_loadu_si128(codes.as_ptr().cast()) };
                    let exact = if least != 0 { unsafe { _mm_add_epi32(exact, _mm_mullo_epi32(_mm_set1_epi32(least), codes)) } } else { exact };
                    let mut term = unsafe { _mm_mul_ps(_mm_set1_ps(scale), _mm_cvtepi32_ps(exact)) };
                    if BIAS {
                        term = unsafe {
                            _mm_fmadd_ps(_mm_set1_ps(bias), _mm_cvtepi32_ps(codes), term)
                        };
                    }
                    sums = unsafe { _mm_fmadd_ps(d, term, sums) };
                }
            }
            let mut lanes = [0.0f32; 4];
            unsafe { _mm_storeu_ps(lanes.as_mut_ptr(), sums) };
            for (out, lane) in out.iter_mut().zip(lanes) {
                *out = lane;
            }
        }
        out
    }

    /// [`Self::dot_q8_four`]'s NEON form: per packet the four blocks' exact
    /// sums of a group in one vector, a block a lane, and each lane's
    /// combine a fused multiply-add in group order, as a block's own.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn dot_q8_four_neon<
        C: Codes,
        const STORAGE: usize,
        const R: usize,
        const M: usize,
        V: Vectors,
    >(
        rows: &[Row; R],
        b: usize,
        packets: usize,
        x: [&Q8Block; M],
    ) -> [[f32; M]; R] {
        use std::arch::aarch64::*;
        let halves = const { groups_per_packet(GROUP) };
        let zero = unsafe { vdupq_n_s32(0) };
        let mut out = [[0.0f32; M]; R];
        for (out, row) in out.iter_mut().zip(rows) {
            let block = Block::of::<STORAGE>(row, b);
            let mut sums = unsafe { vdupq_n_f32(0.0) };
            for local in packets_of(packets) {
                let at = block.at::<STORAGE>(local);
                let weights = unsafe { C::neon(at) };
                let mut products = [[zero; 4]; 2];
                for m in 0..4 {
                    let activations = x[m].codes[PACKET * local..].as_ptr();
                    unsafe {
                        let (first, second) =
                            (vld1q_s8(activations), vld1q_s8(activations.add(16)));
                        if halves == 1 {
                            products[0][m] = packed_neon::sdot(
                                packed_neon::sdot(zero, weights[0], first),
                                weights[1],
                                second,
                            );
                        } else {
                            products[0][m] = packed_neon::sdot(zero, weights[0], first);
                            products[1][m] = packed_neon::sdot(zero, weights[1], second);
                        }
                    }
                }
                let coefficients = unsafe { Self::decode::<STORAGE>(at) };
                let d = [x[0].d[local], x[1].d[local], x[2].d[local], x[3].d[local]];
                let d = unsafe { vld1q_f32(d.as_ptr()) };
                for (h, products) in products.iter().enumerate().take(halves) {
                    let exact = unsafe {
                        vcvtq_f32_s32(vpaddq_s32(
                            vpaddq_s32(products[0], products[1]),
                            vpaddq_s32(products[2], products[3]),
                        ))
                    };
                    let (scale, bias) = coefficients[h];
                    let mut term = unsafe { vmulq_n_f32(exact, scale) };
                    if BIAS {
                        let mut codes = [0.0f32; 4];
                        for m in 0..4 {
                            codes[m] = activation_sum(x[m], local, h, halves == 1) as f32;
                        }
                        term = unsafe { vfmaq_n_f32(term, vld1q_f32(codes.as_ptr()), bias) };
                    }
                    sums = unsafe { vfmaq_f32(sums, d, term) };
                }
            }
            let mut lanes = [0.0f32; 4];
            unsafe { vst1q_f32(lanes.as_mut_ptr(), sums) };
            for (out, lane) in out.iter_mut().zip(lanes) {
                *out = lane;
            }
        }
        out
    }

    /// The (scale, bias) of coefficient group `local` of the storage group
    /// of `at`: supers records `local`, and the bias's past every scale.
    #[inline(always)]
    unsafe fn group<const STORAGE: usize>(at: At, local: usize) -> (f32, f32) {
        let field = |record| at.field(RowPlaneRole::Supers, record, 8 * S::BYTES).0;
        let scale = unsafe { S::read(field(local)) };
        let scale = if CODE_EXPONENT == 0 { scale } else { scale * const { fold::<S>(CODE_EXPONENT) } };
        let bias = if BIAS {
            unsafe { S::read(field(STORAGE / GROUP + local)) }
        } else {
            0.0
        };
        (scale, bias)
    }
}

impl<S: Scale, const GROUP: usize, const BIAS: bool, const CODE_EXPONENT: i32> Coefficients
    for Direct<S, GROUP, BIAS, CODE_EXPONENT>
{
    const BIASED: bool = BIAS;
    const UNIT: usize = if GROUP < PACKET { GROUP } else { PACKET };
    const INTEGER_UNITS: bool = false;
    const MAGNITUDE: i32 = 1;
    type Units<const W: usize> = tile::Sums<W>;

    #[inline(always)]
    unsafe fn tile_side<const STORAGE: usize, V: Vectors>(rows: &[Row; 8], b: usize, packets: usize, panel: bool, side: &mut tile::Side) {
        if panel {
            // Each record's eight rows together in its span (`At::field`).
            let block = Block::of::<STORAGE>(&rows[0], b);
            for local in packets_of(packets) {
                let at = block.at::<STORAGE>(local);
                for h in 0..PACKET / Self::UNIT {
                    let (u, record) = (local * PACKET / Self::UNIT + h, at.local::<GROUP>(h));
                    let field = |record| at.field(RowPlaneRole::Supers, record, 8 * S::BYTES).0;
                    let scales = unsafe { tile::read8::<S, V>(field(record)) };
                    // A loop, not an array `map`: it would compile out of line.
                    for (side, scale) in side.scales[u].iter_mut().zip(scales) {
                        *side = if CODE_EXPONENT == 0 { scale } else { scale * const { fold::<S>(CODE_EXPONENT) } };
                    }
                    if BIAS {
                        side.biases[u] = unsafe { tile::read8::<S, V>(field(STORAGE / GROUP + record)) };
                    }
                }
            }
            return;
        }
        for (r, row) in rows.iter().enumerate() {
            let block = Block::of::<STORAGE>(row, b);
            for local in packets_of(packets) {
                let coefficients = unsafe { Self::decode::<STORAGE>(block.at::<STORAGE>(local)) };
                for (h, (scale, bias)) in coefficients.into_iter().enumerate().take(PACKET / Self::UNIT) {
                    let u = local * PACKET / Self::UNIT + h;
                    (side.scales[u][r], side.biases[u][r]) = (scale, bias);
                }
            }
        }
    }

    #[inline(always)]
    fn tile_combine<V: Vectors, const W: usize, const R: usize>(_: &tile::Side, units: &tile::Sums<W>, _: &Q8Tile<R>) -> [[f32; 8]; W] {
        // Each row's fused sum in group order, as `Coefficients::dot_q8`,
        // already scaled per packet (`tile::Sums`).
        units.values
    }

    #[cfg(test)]
    unsafe fn reference<C: Codes, const STORAGE: usize>(row: &Row, b: usize, packets: usize, x: &Q8Block) -> f32 {
        // Per unit in group order: `fma(d[local], scale * Σ v a + bias * Σ a, sum)`.
        let (block, mut sum) = (Block::of::<STORAGE>(row, b), 0.0f32);
        let rel_scale = if C::TRELLIS_RESIDUAL_BITS > 0 {
            let s_ptr = block.at::<STORAGE>(0).field(RowPlaneRole::Supers, 1, 8).0;
            unsafe { scales::Ue4m3::read(s_ptr) * C::TRELLIS_REL_SCALE_FACTOR }
        } else {
            0.0f32
        };
        for local in packets_of(packets) {
            let at = block.at::<STORAGE>(local);
            let (coefficients, values) = unsafe { (Self::decode::<STORAGE>(at), C::values(at)) };
            let res_values = if C::TRELLIS_RESIDUAL_BITS > 0 {
                unsafe { C::trellis_residual_values(at) }
            } else {
                [0i8; PACKET]
            };
            let d = x.d[local];
            for (h, (scale, bias)) in coefficients.into_iter().enumerate().take(PACKET / Self::UNIT) {
                let unit = h * Self::UNIT..(h + 1) * Self::UNIT;
                let codes = |i: usize| i32::from(x.codes[PACKET * local + i]);
                let exact: i32 = unit.clone().map(|i| i32::from(values[i]) * codes(i)).sum();
                let mut term = scale * exact as f32;
                if C::TRELLIS_RESIDUAL_BITS > 0 {
                    let exact_lo: i32 = unit.clone().map(|i| i32::from(res_values[i]) * codes(i)).sum();
                    term = (scale * rel_scale).mul_add(exact_lo as f32, term);
                }
                let term = if BIAS {
                    bias.mul_add(unit.map(codes).sum::<i32>() as f32, term)
                } else {
                    term
                };
                sum = d.mul_add(term, sum);
            }
        }
        sum
    }

    #[inline(always)]
    unsafe fn decode<const STORAGE: usize>(at: At) -> [(f32, f32); 2] {
        let first = unsafe { Self::group::<STORAGE>(at, at.local::<GROUP>(0)) };
        if GROUP == 16 {
            [first, unsafe {
                Self::group::<STORAGE>(at, at.local::<GROUP>(1))
            }]
        } else {
            [first, first]
        }
    }

    #[inline(always)]
    unsafe fn dot_q8_tiles<C: Codes, V: Vectors>(first: *const u8, geometry: &RowGeometry, x: &[Q8Block], k: usize, out: &mut [f32]) -> bool {
        if C::IS_TRELLIS && V::QUANTIZED_DOTS >= 1 && GROUP == 256 && !BIAS {
            if unsafe { C::trellis_dot_q8_tiles::<V>(first, geometry, x, k, out) } {
                return true;
            }
        }
        #[cfg(target_arch = "x86_64")]
        if V::QUANTIZED_DOTS >= 1
            && !BIAS
            && (GROUP == 32 || GROUP == 64)
            && k % 64 == 0
            && out.len() % 16 == 0
            && C::NIBBLE_LANES.is_some()
            && matches!(geometry.placement, Placement::Mma16 { .. })
            && geometry.matrix_rows % 16 == 0
        {
            let row = geometry.row(first);
            let packets_per_sb = 8 / geometry.group_packets;
            if row.lanes_whole()
                && row.mma16.as_ref().is_some_and(|mma16| {
                    mma16.row == 0
                        && mma16.tile_factors.is_some()
                        && mma16.first_group % packets_per_sb == 0
                })
            {
                use std::arch::x86_64::*;
                const CHUNK: usize = 8;
                out.fill(0.0);
                for (chunk, blocks) in x.chunks(CHUNK).enumerate() {
                    let mut activations = [[unsafe { _mm256_setzero_si256() }; 2]; 4 * CHUNK];
                    for (index, block) in blocks.iter().enumerate() {
                        for kblock in 0..4 {
                            activations[4 * index + kblock] =
                                unsafe { permuted_activations(block.codes.as_ptr().add(64 * kblock)) };
                        }
                    }
                    for (tile, out) in out.chunks_exact_mut(16).enumerate() {
                        let first_row = row.shifted(16 * tile * geometry.stride);
                        let mma16 = first_row.mma16.as_ref().expect("an mma16 tile");
                        let (base, group_bytes, row_groups) = mma16.tile_factors.expect("direct tile factors");
                        for (index, block) in blocks.iter().enumerate() {
                            let b = CHUNK * chunk + index;
                            let packets = block_packets(b, k).len();
                            let kblocks = packets / 2;
                            let (steps, offset) = unsafe {
                                dot_nibble_lanes_tile16::<C, V>(&first_row, geometry.stride, b, packets, &activations[4 * index..])
                            };
                            let sb = mma16.first_group / packets_per_sb + b;
                            let sb_packets = packets_per_sb.min(row_groups - sb * packets_per_sb);
                            let sb_base = base.wrapping_add(sb * packets_per_sb * group_bytes * 16);
                            let scale_fold = if CODE_EXPONENT == 0 { 1.0f32 } else { const { fold::<S>(CODE_EXPONENT) } };
                            for r in 0..16 {
                                let place = registry::PackedRowLayout::record_factor(r as u64) as usize;
                                let row_scales = sb_base.wrapping_add(place * sb_packets * group_bytes);
                                let mut sum = 0.0f32;
                                for kb in 0..kblocks {
                                    let mut st = [0i32; 4];
                                    unsafe { _mm_storeu_si128(st.as_mut_ptr().cast(), steps[r][kb]) };
                                    let p0 = 2 * kb;
                                    let p1 = 2 * kb + 1;
                                    let mut raw0 = st[0] + st[1];
                                    let mut raw1 = st[2] + st[3];
                                    if offset != 0 {
                                        let sum0 = i32::from(block.sums[2 * p0]) + i32::from(block.sums[2 * p0 + 1]);
                                        let sum1 = i32::from(block.sums[2 * p1]) + i32::from(block.sums[2 * p1 + 1]);
                                        raw0 += offset * sum0;
                                        raw1 += offset * sum1;
                                    }
                                    let (s0, s1) = if GROUP == 32 {
                                        let s0 = unsafe { S::read(row_scales.wrapping_add(p0 * group_bytes)) };
                                        let s1 = unsafe { S::read(row_scales.wrapping_add(p1 * group_bytes)) };
                                        (s0, s1)
                                    } else {
                                        let s = unsafe { S::read(row_scales.wrapping_add(kb * group_bytes)) };
                                        (s, s)
                                    };
                                    let (s0, s1) = if CODE_EXPONENT == 0 {
                                        (s0, s1)
                                    } else {
                                        (s0 * scale_fold, s1 * scale_fold)
                                    };
                                    sum = block.d[p0].mul_add(s0 * raw0 as f32, sum);
                                    sum = block.d[p1].mul_add(s1 * raw1 as f32, sum);
                                }
                                out[r] += sum;
                            }
                        }
                    }
                }
                return true;
            }
        }
        let _ = (first, geometry, x, k, out);
        false
    }

    #[inline(always)]
    unsafe fn dot_q8<C: Codes, const STORAGE: usize, const R: usize, const M: usize, V: Vectors>(
        rows: &[Row; R],
        b: usize,
        packets: usize,
        x: [&Q8Block; M],
    ) -> [[f32; M]; R] {
        let halves = const { groups_per_packet(GROUP) };
        #[cfg(target_arch = "x86_64")]
        if C::IS_TRELLIS && V::QUANTIZED_DOTS >= 1 && GROUP == 256 && !BIAS {
            return unsafe { C::x86_trellis_dot_q8_rows::<STORAGE, R, M, V>(rows, b, packets, x) };
        }
        #[cfg(target_arch = "aarch64")]
        if C::IS_TRELLIS && V::QUANTIZED_DOTS >= 1 && GROUP == 256 && !BIAS {
            return unsafe { C::aarch64_trellis_dot_q8_rows::<STORAGE, R, M, V>(rows, b, packets, x) };
        }
        #[cfg(target_arch = "x86_64")]
        if M == 4 && V::QUANTIZED_DOTS >= 1 && C::TRELLIS_RESIDUAL_BITS == 0 {
            return unsafe { Self::dot_q8_four::<C, STORAGE, R, M, V>(rows, b, packets, x) };
        }
        #[cfg(target_arch = "aarch64")]
        if M == 4 && V::QUANTIZED_DOTS >= 1 && C::TRELLIS_RESIDUAL_BITS == 0 {
            return unsafe { Self::dot_q8_four_neon::<C, STORAGE, R, M, V>(rows, b, packets, x) };
        }
        let mut out = [[0.0f32; M]; R];
        for (out, row) in out.iter_mut().zip(rows) {
            let block = Block::of::<STORAGE>(row, b);
            let exact = unsafe { packet_dots::<C, STORAGE, M, GROUP, V>(&block, packets, x) };
            let exact_lo = if C::TRELLIS_RESIDUAL_BITS > 0 {
                unsafe { C::trellis_residual_block_dots::<STORAGE, M, V>(&block, packets, x) }
            } else {
                [[0.0f32; 8]; M]
            };
            let rel_scale = if C::TRELLIS_RESIDUAL_BITS > 0 {
                let s_ptr = block.at::<STORAGE>(0).field(RowPlaneRole::Supers, 1, 8).0;
                unsafe { scales::Ue4m3::read(s_ptr) * C::TRELLIS_REL_SCALE_FACTOR }
            } else {
                0.0f32
            };
            let mut sums = [0.0f32; M];
            for local in packets_of(packets) {
                let coefficients = unsafe { Self::decode::<STORAGE>(block.at::<STORAGE>(local)) };
                for m in 0..M {
                    let d = x[m].d[local];
                    for h in 0..halves {
                        let (scale, bias) = coefficients[h];
                        let mut term = scale * exact[m][h][local];
                        if C::TRELLIS_RESIDUAL_BITS > 0 {
                            term = (scale * rel_scale).mul_add(exact_lo[m][local], term);
                        }
                        let term = if BIAS {
                            let codes = activation_sum(x[m], local, h, halves == 1);
                            bias.mul_add(codes as f32, term)
                        } else {
                            term
                        };
                        sums[m] = d.mul_add(term, sums[m]);
                    }
                }
            }
            for (out, sum) in out.iter_mut().zip(sums) {
                *out = sum;
            }
        }
        out
    }
}

/// The local codes of hierarchical coefficients: per coefficient group a
/// scale code (and with a bias its bias code).
pub trait Locals: Copy + Send + Sync + 'static {
    /// The groups' bias term, if any.
    const BIAS: Option<LocalBias>;

    /// The largest magnitude of a scale or bias code.
    const MAGNITUDE: i32;

    /// Whether [`Locals::x86_groups`] decodes the codes as vectors.
    const X86_GROUPS: bool = false;

    /// The (scale, bias) codes' values of every `GROUP`-value coefficient
    /// group of the storage group of `at`, as vectors of i32 lanes in group
    /// order (groups `0..8` in `[0]`, `8..16` in `[1]`): `[scales,
    /// biases]`, the bias codes 0 without a bias. None without a vector
    /// form ([`Locals::X86_GROUPS`]).
    ///
    /// # Safety
    /// `scales` is the storage group's scales field (`At::plane` of
    /// `RowPlaneRole::Scales`); the caller's tier has 256-bit integer
    /// vectors.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn x86_groups<const GROUP: usize>(scales: *const u8) -> Option<[[std::arch::x86_64::__m256i; 2]; 2]> {
        let _ = scales;
        None
    }

    /// Writes the (scale, bias) codes of records `record ..` of a rows8 span
    /// (`at` a storage group of a tile's lane 0) directly into `widen` and
    /// `minimums`, a record of its eight rows a vector, the next eight a second
    /// with groups of 16 values. Returns `false` without a vector form on tier `V`.
    ///
    /// # Safety
    /// `at` is a storage group of lane 0 of a rows8 tile, and `widen`/`minimums`
    /// have length at least `(Q8_BLOCK / GROUP / 8).max(1)`.
    #[inline(always)]
    unsafe fn groups8<const GROUP: usize, V: Vectors>(
        at: At,
        record: usize,
        widen: &mut [[i32; 8]],
        minimums: &mut [[i32; 8]],
    ) -> bool {
        let _ = (at, record, widen, minimums);
        false
    }

    /// The (scale, bias) codes' values of `GROUP`-value coefficient group
    /// `local` of the storage group of `at`; the bias code is 0 without a
    /// bias.
    ///
    /// # Safety
    /// `at` is a packet of a row.
    unsafe fn read<const GROUP: usize>(at: At, local: usize) -> (i32, i32);

    /// The codes of every packet of the 256-value storage group of `at`,
    /// per packet and half (a group's codes in both halves of a packet it
    /// covers): what a quantized dot reads once per row and block.
    ///
    /// # Safety
    /// As [`Locals::read`].
    #[inline(always)]
    unsafe fn block<const GROUP: usize>(at: At) -> [[(i32, i32); 2]; 8] {
        let mut codes = [[(0, 0); 2]; 8];
        for (packet, codes) in codes.iter_mut().enumerate() {
            for (half, codes) in codes.iter_mut().enumerate() {
                *codes = unsafe { Self::read::<GROUP>(at, at.packet(packet).local::<GROUP>(half)) };
            }
        }
        codes
    }

    /// Whether [`Self::carried_packet`] decodes `GROUP == 32` carried scales
    /// directly from already-unpacked grid entries.
    const CARRIED_GROUP32: bool = false;

    /// For carried local codes (`Carried`), decode a `GROUP == 32` packet's
    /// `(scale, bias)` directly from its 4 already-unpacked grid entries
    /// without re-reading memory; `None` for plane-stored scales.
    #[inline(always)]
    fn carried_packet<const GROUP: usize>(_entries: [u32; 4]) -> Option<(i32, i32)> {
        None
    }
}

/// Local codes in the scales plane: per coefficient group a `BITS`-bit
/// scale code (then, with bias `B`'s minimum, a minimum code) read through
/// `L`, group `j`'s at bit `j BITS (1 + minimum)` of its storage group's
/// bytes.
#[derive(Clone, Copy, Debug)]
pub struct Scales<L, const BITS: u32, B>(PhantomData<(L, B)>);

/// The bias of local codes in the scales plane (`registry::LocalBias`):
/// none, or a minimum code.
pub trait PlaneBias: Copy + Send + Sync + 'static {
    const BIAS: Option<LocalBias>;
}

/// A minimum code (`LocalBias::Minimum`), its term subtracted when
/// `SUBTRACT`, else added.
#[derive(Clone, Copy, Debug)]
pub struct Minimum<const SUBTRACT: bool>;

impl<const SUBTRACT: bool> PlaneBias for Minimum<SUBTRACT> {
    const BIAS: Option<LocalBias> = Some(LocalBias::Minimum(if SUBTRACT {
        MinimumSign::Subtract
    } else {
        MinimumSign::Add
    }));
}

impl<L: Interpretation, const BITS: u32, B: PlaneBias> Scales<L, BITS, B> {
    /// Whether the groups have a minimum code.
    const MINIMUM: bool = B::BIAS.is_some();

    /// Bits of one group's codes; every group's lie within two bytes.
    const WIDTH: usize = {
        let width = BITS as usize * (1 + Self::MINIMUM as usize);
        // Every record of a row, or of a rows8 span's eight rows.
        let mut group = 0;
        while group < 128 {
            assert!(
                (group * width) % 8 + width <= 16,
                "a group's codes lie within two bytes"
            );
            group += 1;
        }
        width
    };

    /// The (scale, minimum) codes' values of the field at bit `bit % 8` of
    /// the low bits of `bytes`.
    #[inline(always)]
    fn codes(bytes: u32, bit: usize) -> (i32, i32) {
        Self::split(bytes >> (bit % 8))
    }

    /// The (scale, minimum) codes' values of the field in the low bits of
    /// `field`.
    #[inline(always)]
    fn split(field: u32) -> (i32, i32) {
        let mask = (1u32 << BITS) - 1;
        let minimum = if Self::MINIMUM {
            L::value::<BITS>((field >> BITS) & mask)
        } else {
            0
        };
        (L::value::<BITS>(field & mask), minimum)
    }
}

impl<L: Interpretation, const BITS: u32, B: PlaneBias> Locals for Scales<L, BITS, B> {
    const BIAS: Option<LocalBias> = B::BIAS;
    // A `BITS`-bit field's value: unsigned, two's complement, or less an
    // offset within the field's range.
    const MAGNITUDE: i32 = 1 << BITS;
    // Each group's field within three bytes from its first.
    const X86_GROUPS: bool = Self::WIDTH <= 17;

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn x86_groups<const GROUP: usize>(scales: *const u8) -> Option<[[std::arch::x86_64::__m256i; 2]; 2]> {
        use std::arch::x86_64::*;
        let groups = Q8_BLOCK / GROUP;
        let bytes = const {
            let bytes = (Q8_BLOCK / GROUP * Self::WIDTH).div_ceil(8);
            assert!(bytes <= 16, "a storage group's fields fit 16 bytes");
            bytes
        };
        if !Self::X86_GROUPS || bytes > 16 {
            return None;
        }
        // Load `bytes <= 16` directly into an XMM register without a stack
        // bounce, avoiding a 15-cycle store-to-load forwarding stall per call.
        let raw_fields = unsafe {
            match bytes {
                16 => _mm_loadu_si128(scales.cast()),
                12 => _mm_insert_epi32::<2>(
                    _mm_loadl_epi64(scales.cast()),
                    scales.add(8).cast::<i32>().read_unaligned(),
                ),
                8 => _mm_loadl_epi64(scales.cast()),
                4 => _mm_cvtsi32_si128(scales.cast::<i32>().read_unaligned()),
                _ => {
                    let mut buf = [0u8; 16];
                    std::ptr::copy_nonoverlapping(scales, buf.as_mut_ptr(), bytes);
                    _mm_loadu_si128(buf.as_ptr().cast())
                }
            }
        };
        // Lane `i` of vector `v` takes group `8v + i`'s field: its first
        // byte and the next two as the lane's low bytes, shifted down by its
        // first bit's place in its first byte.
        let (select, shifts) = const {
            let groups = Q8_BLOCK / GROUP;
            let mut select = [[-128i8; 32]; 2];
            let mut shifts = [[0i32; 8]; 2];
            let mut group = 0;
            while group < groups && group < 16 {
                let (vector, lane) = (group / 8, group % 8);
                let bit = group * Self::WIDTH;
                let mut byte = 0;
                while byte < 3 {
                    let at = bit / 8 + byte;
                    if at < 16 {
                        select[vector][4 * lane + byte] = at as i8;
                    }
                    byte += 1;
                }
                shifts[vector][lane] = (bit % 8) as i32;
                group += 1;
            }
            (select, shifts)
        };
        let mask = unsafe { _mm256_set1_epi32((1 << BITS) - 1) };
        let mut out = [[unsafe { _mm256_setzero_si256() }; 2]; 2];
        unsafe {
            let fields = _mm256_broadcastsi128_si256(raw_fields);
            for vector in 0..groups.div_ceil(8) {
                let field = _mm256_srlv_epi32(
                    _mm256_shuffle_epi8(fields, _mm256_loadu_si256(select[vector].as_ptr().cast())),
                    _mm256_loadu_si256(shifts[vector].as_ptr().cast()),
                );
                out[0][vector] = L::values8::<BITS>(_mm256_and_si256(field, mask));
                if Self::MINIMUM {
                    out[1][vector] = L::values8::<BITS>(_mm256_and_si256(_mm256_srl_epi32(field, _mm_cvtsi32_si128(BITS as i32)), mask));
                }
            }
        }
        Some(out)
    }

    #[inline(always)]
    unsafe fn groups8<const GROUP: usize, V: Vectors>(
        at: At,
        record: usize,
        widen: &mut [[i32; 8]],
        minimums: &mut [[i32; 8]],
    ) -> bool {
        // A record's eight rows' fields one after another: a storage group's
        // fields as a row of rows16 holds them.
        let (fields, _) = at.field(RowPlaneRole::Scales, record, Self::WIDTH);
        #[cfg(target_arch = "x86_64")]
        if V::QUANTIZED_DOTS >= 1 {
            let Some(vectors) = (unsafe { Self::x86_groups::<GROUP>(fields) }) else {
                return false;
            };
            let count = (Q8_BLOCK / GROUP).div_ceil(8);
            for v in 0..count {
                unsafe { std::arch::x86_64::_mm256_storeu_si256(widen[v].as_mut_ptr().cast(), vectors[0][v]) };
                if Self::MINIMUM {
                    unsafe { std::arch::x86_64::_mm256_storeu_si256(minimums[v].as_mut_ptr().cast(), vectors[1][v]) };
                }
            }
            return true;
        }
        #[cfg(target_arch = "aarch64")]
        if V::QUANTIZED_DOTS >= 1 && Self::X86_GROUPS && (Q8_BLOCK / GROUP * Self::WIDTH).div_ceil(8) <= 16 {
            use std::arch::aarch64::*;
            let lanes = Q8_BLOCK / GROUP;
            let bytes_len = const {
                let bytes = (Q8_BLOCK / GROUP * Self::WIDTH).div_ceil(8);
                assert!(bytes <= 16, "a storage group's fields fit 16 bytes");
                bytes
            };
            let mut bytes = [0u8; 16];
            unsafe { std::ptr::copy_nonoverlapping(fields, bytes.as_mut_ptr(), bytes_len) };
            // Lane `i` (field `i`) takes its first byte and the next two,
            // shifted down by its first bit's place: `x86_groups`'s order.
            let (select, shifts) = const {
                let lanes = Q8_BLOCK / GROUP;
                let (mut select, mut shifts) = ([[255u8; 16]; 4], [[0i32; 4]; 4]);
                let mut field = 0;
                while field < lanes {
                    let bit = field * Self::WIDTH;
                    let mut byte = 0;
                    while byte < 3 && bit / 8 + byte < 16 {
                        select[field / 4][4 * (field % 4) + byte] = (bit / 8 + byte) as u8;
                        byte += 1;
                    }
                    shifts[field / 4][field % 4] = -((bit % 8) as i32);
                    field += 1;
                }
                (select, shifts)
            };
            let mut raw = [0u32; 16];
            unsafe {
                let bytes = vld1q_u8(bytes.as_ptr());
                for quarter in 0..lanes / 4 {
                    let words = vreinterpretq_u32_u8(vqtbl1q_u8(bytes, vld1q_u8(select[quarter].as_ptr())));
                    vst1q_u32(raw[4 * quarter..].as_mut_ptr(), vshlq_u32(words, vld1q_s32(shifts[quarter].as_ptr())));
                }
            }
            for (field, raw) in raw.into_iter().enumerate().take(lanes) {
                (widen[field / 8][field % 8], minimums[field / 8][field % 8]) = Self::split(raw);
            }
            return true;
        }
        let _ = (fields, widen, minimums);
        false
    }

    #[inline(always)]
    unsafe fn block<const GROUP: usize>(at: At) -> [[(i32, i32); 2]; 8] {
        if at.row.tile.is_some() {
            // A rows8 row's fields lie apart, each read alone.
            let mut fields = [[(0, 0); 2]; 8];
            for (packet, fields) in fields.iter_mut().enumerate() {
                for (half, field) in fields.iter_mut().enumerate() {
                    *field = unsafe { Self::read::<GROUP>(at, at.packet(packet).local::<GROUP>(half)) };
                }
            }
            return fields;
        }
        // The storage group's fields as one word, read once, and each
        // coefficient group's codes from it once.
        let bytes = const {
            let bytes = (Q8_BLOCK / GROUP * Self::WIDTH).div_ceil(8);
            assert!(bytes <= 16, "a storage group's fields fit 16 bytes");
            bytes
        };
        let mut fields = [0u8; 16];
        unsafe {
            std::ptr::copy_nonoverlapping(
                at.plane(RowPlaneRole::Scales),
                fields.as_mut_ptr(),
                bytes,
            )
        };
        let fields = u128::from_le_bytes(fields);
        let mut groups = [(0, 0); 16];
        for (group, codes) in groups.iter_mut().enumerate().take(Q8_BLOCK / GROUP) {
            *codes = Self::split((fields >> (group * Self::WIDTH)) as u32);
        }
        let mut codes = [[(0, 0); 2]; 8];
        for (packet, codes) in codes.iter_mut().enumerate() {
            for (half, codes) in codes.iter_mut().enumerate() {
                *codes = groups[at.packet(packet).local::<GROUP>(half)];
            }
        }
        codes
    }

    #[inline(always)]
    unsafe fn read<const GROUP: usize>(at: At, local: usize) -> (i32, i32) {
        let (bytes, bit) = at.field(RowPlaneRole::Scales, local, Self::WIDTH);
        let mut pair = u32::from(unsafe { *bytes });
        if bit + Self::WIDTH > 8 {
            pair |= u32::from(unsafe { *bytes.add(1) }) << 8;
        }
        Self::codes(pair, bit)
    }
}

/// Local codes carried by grid entries of `ENTRY_BYTES` whole bytes and
/// `HIGH` high-plane bits (`Grid`): bit `j` of a group's code at entry bit
/// `BIT` of the group's entry `j`, a `BITS`-bit scale code read through `L`
/// and then bias `B`'s sign bits.
#[derive(Clone, Copy, Debug)]
pub struct Carried<const BIT: u32, const ENTRY_BYTES: usize, const HIGH: u32, L, const BITS: u32, B>(
    PhantomData<(L, B)>,
);

/// The bias of carried local codes (`registry::LocalBias`): none, or a
/// signed bias.
pub trait CarriedBias: Copy + Send + Sync + 'static {
    const BIAS: Option<LocalBias>;
    /// Sign bits past the scale code: the signed bias's sign.
    const SIGN_BITS: u32 = Self::BIAS.is_some() as u32;
}

/// No bias.
#[derive(Clone, Copy, Debug)]
pub struct Unbiased;

impl PlaneBias for Unbiased {
    const BIAS: Option<LocalBias> = None;
}

impl CarriedBias for Unbiased {
    const BIAS: Option<LocalBias> = None;
}

/// A signed bias (`LocalBias::Signed`): the scale code, negated where the
/// sign bit past it is set, under the factor scaled by `2^EXPONENT`.
#[derive(Clone, Copy, Debug)]
pub struct SignedBias<const EXPONENT: i32>;

impl<const EXPONENT: i32> CarriedBias for SignedBias<EXPONENT> {
    const BIAS: Option<LocalBias> = Some(LocalBias::Signed { exponent: EXPONENT });
}

impl<
        const BIT: u32,
        const ENTRY_BYTES: usize,
        const HIGH: u32,
        L: Interpretation,
        const BITS: u32,
        B: CarriedBias,
    > Locals for Carried<BIT, ENTRY_BYTES, HIGH, L, BITS, B>
{
    const BIAS: Option<LocalBias> = B::BIAS;
    // A `BITS`-bit field's value, negated where a sign bit says so.
    const MAGNITUDE: i32 = 1 << BITS;

    #[inline(always)]
    unsafe fn read<const GROUP: usize>(at: At, local: usize) -> (i32, i32) {
        Self::codes::<GROUP>(local, |entry| unsafe { grid_entries::<ENTRY_BYTES, HIGH>(at.packet(entry / 4))[entry % 4] })
    }

    #[inline(always)]
    unsafe fn block<const GROUP: usize>(at: At) -> [[(i32, i32); 2]; 8] {
        const { assert!(PACKET % GROUP == 0, "a group's entries lie in one packet") };
        // Each packet's entries read once, its groups' codes from them.
        let mut codes = [[(0, 0); 2]; 8];
        for (packet, codes) in codes.iter_mut().enumerate() {
            let at = at.packet(packet);
            let entries = unsafe { grid_entries::<ENTRY_BYTES, HIGH>(at) };
            for (half, codes) in codes.iter_mut().enumerate() {
                *codes = Self::codes::<GROUP>(at.local::<GROUP>(half), |entry| entries[entry % 4]);
            }
        }
        codes
    }

    const CARRIED_GROUP32: bool = true;

    #[inline(always)]
    fn carried_packet<const GROUP: usize>(entries: [u32; 4]) -> Option<(i32, i32)> {
        if GROUP == 32 {
            Some(Self::codes::<GROUP>(0, |entry| entries[entry]))
        } else {
            None
        }
    }
}

impl<const BIT: u32, const ENTRY_BYTES: usize, const HIGH: u32, L: Interpretation, const BITS: u32, B: CarriedBias>
    Carried<BIT, ENTRY_BYTES, HIGH, L, BITS, B>
{
    /// The (scale, bias) codes of group `local` of a storage group whose
    /// entry `i` (four a packet) is `entry(i)`: bit `j` of the code at
    /// entry bit `BIT` of the group's entry `j`, from its first.
    #[inline(always)]
    fn codes<const GROUP: usize>(local: usize, entry: impl Fn(usize) -> u32) -> (i32, i32) {
        let first = (GROUP / 8) * local;
        let code = (0..BITS + B::SIGN_BITS).fold(0u32, |code, j| code | (((entry(first + j as usize) >> BIT) & 1) << j));
        let scale = L::value::<BITS>(code & ((1 << BITS) - 1));
        let bias = if B::SIGN_BITS == 0 {
            0
        } else if (code >> BITS) & 1 == 1 {
            -scale
        } else {
            scale
        };
        (scale, bias)
    }
}

/// Hierarchical coefficients (`CodingAxes::Hierarchical`): per storage
/// group (the factor group) a factor of encoding `F` (then with a minimum a
/// minimum factor) in the supers plane, scaled by `2^EXPONENT`; per `GROUP`
/// values local codes `L`. A value's scale is `factor * 2^CODE_EXPONENT *
/// scale code` and its bias the bias factor times the bias code (`L::BIAS`):
/// `± minimum factor * minimum code`, or `factor * 2^(EXPONENT + exponent) *
/// signed code`. A quantized dot sums `scale code * products` (and `bias
/// code * activation sums`) over the factor group exactly, then combines
/// `factor * scaled ± bias factor * biases` once.
#[derive(Clone, Copy, Debug)]
pub struct Hier<F, const EXPONENT: i32, const CODE_EXPONENT: i32, L, const GROUP: usize>(
    PhantomData<(F, L)>,
);

impl<F: Scale, const EXPONENT: i32, const CODE_EXPONENT: i32, L: Locals, const GROUP: usize>
    Hier<F, EXPONENT, CODE_EXPONENT, L, GROUP>
{
    /// Whether the bias factor is a stored minimum factor.
    const MINIMUM: bool = matches!(L::BIAS, Some(LocalBias::Minimum(_)));
    /// Whether the bias term is subtracted.
    const SUBTRACT: bool = matches!(L::BIAS, Some(LocalBias::Minimum(MinimumSign::Subtract)));
    /// `2^(EXPONENT + CODE_EXPONENT)`, folded into the factor.
    const SCALE_POWER: f32 = fold::<F>(EXPONENT + CODE_EXPONENT);
    /// The bias factor's power of two, folded into the minimum factor
    /// (`2^EXPONENT`) or the factor (`2^(EXPONENT + exponent)`).
    const BIAS_POWER: f32 = match L::BIAS {
        Some(LocalBias::Minimum(_)) => fold::<F>(EXPONENT),
        Some(LocalBias::Signed { exponent }) => fold::<F>(EXPONENT + exponent),
        None => 1.0,
    };

    /// The scale factor (`factor * 2^(EXPONENT + CODE_EXPONENT)`) and the
    /// bias factor (the stored minimum factor times `2^EXPONENT`, or the
    /// factor times `2^(EXPONENT + exponent)` of a signed bias) of the
    /// storage group of `at`.
    #[inline(always)]
    unsafe fn factors(at: At) -> (f32, f32) {
        let field = |record| at.field(RowPlaneRole::Supers, record, 8 * F::BYTES).0;
        let minimum = if Self::MINIMUM {
            unsafe { F::read(field(1)) }
        } else {
            0.0
        };
        Self::factors_of(unsafe { F::read(field(0)) }, minimum)
    }

    /// [`Hier::factors`] of the stored factor and minimum factor.
    #[inline(always)]
    fn factors_of(factor: f32, minimum: f32) -> (f32, f32) {
        let bias = match L::BIAS {
            Some(LocalBias::Minimum(_)) => {
                if EXPONENT == 0 { minimum } else { minimum * Self::BIAS_POWER }
            }
            Some(LocalBias::Signed { .. }) => factor * Self::BIAS_POWER,
            None => 0.0,
        };
        let scale = if EXPONENT + CODE_EXPONENT == 0 { factor } else { factor * Self::SCALE_POWER };
        (scale, bias)
    }

    /// The scale codes of packet `at`'s halves (its one group's in both
    /// with one group a packet), read where used.
    ///
    /// # Safety
    /// As [`Locals::read`].
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn packet_scales(at: At) -> [i32; 2] {
        let first = unsafe { L::read::<GROUP>(at, at.local::<GROUP>(0)).0 };
        let second = if groups_per_packet(GROUP) == 1 {
            first
        } else {
            unsafe { L::read::<GROUP>(at, at.local::<GROUP>(1)).0 }
        };
        [first, second]
    }

    /// [`Coefficients::dot_q8`] of `N` rows over the block's first `packets`
    /// packets, with the activation blocks' code sums `sums`: one row, or
    /// rows `g` and `g + 8` of an `mma16` tile (`Row::partners`), whose
    /// shared code bytes each k-block reads once for both
    /// (`Codes::neon_partners`).
    #[inline(always)]
    unsafe fn dot_rows<C: Codes, const N: usize, const M: usize, V: Vectors>(
        rows: [&Row; N],
        b: usize,
        packets: usize,
        x: [&Q8Block; M],
        sums: &[[[i32; 2]; 8]; M],
    ) -> [[f32; M]; N] {
        const { assert!(N == 1 || N == 2, "a row or a row pair") };
        let halves = const { groups_per_packet(GROUP) };
        let whole = halves == 1;
        let mut groups = [At::group(rows[0], b); N];
        for (group, row) in groups.iter_mut().zip(rows) {
            *group = At::group(row, b);
        }
        // The block's codes, read once: the minimum terms', and the scale
        // codes that x86 broadcasts from memory (a load operand). NEON reads
        // each packet's scale codes where used instead: its broadcast from a
        // general register replaces the block's round trip through memory.
        let mut codes = [unsafe { L::block::<GROUP>(groups[0]) }; N];
        for n in 1..N {
            codes[n] = unsafe { L::block::<GROUP>(groups[n]) };
        }
        let mut scaled = [[[0i32; 8]; M]; N];
        let mut minimums = [[[0i32; 8]; M]; N];
        // x86 takes the codes less `least` (`packed_x86::shift`), and adds
        // back `least Σ scale Σ a` per group with the minimum terms.
        #[cfg(target_arch = "x86_64")]
        let least = if V::QUANTIZED_DOTS >= 1 {
            const {
                match packed_x86::row_shift::<C>() {
                    Some(least) => least,
                    None => 0,
                }
            }
        } else {
            0
        };
        #[cfg(not(target_arch = "x86_64"))]
        let least = 0;
        if Self::BIASED || least != 0 {
            for n in 0..N {
                for m in 0..M {
                    for local in packets_of(packets) {
                        for h in 0..halves {
                            let ((scale, minimum), sum) = (codes[n][local][h], sums[m][local][h]);
                            if Self::BIASED {
                                minimums[n][m][local] += minimum * sum;
                            }
                            if least != 0 {
                                scaled[n][m][local] += least * scale * sum;
                            }
                        }
                    }
                }
            }
        }
        #[cfg(target_arch = "aarch64")]
        if V::QUANTIZED_DOTS >= 1 {
            unsafe {
                use std::arch::aarch64::*;
                // A k-block's two packets read together (`Codes::neon_pair`;
                // the group's packets are whole k-blocks), of both rows of a
                // pair at once.
                for pair in packets_of(packets.div_ceil(2)) {
                    let first = 2 * pair;
                    let weights: [[[int8x16_t; 2]; 2]; N] = if N == 2 {
                        let both = C::neon_partners(groups[0].packet(first), groups[N - 1].packet(first));
                        std::array::from_fn(|n| both[n])
                    } else {
                        [C::neon_pair(groups[0].packet(first)); N]
                    };
                    for n in 0..N {
                        for (local, weights) in (first..(first + 2).min(packets)).zip(weights[n]) {
                            let [first_code, second_code] = Self::packet_scales(groups[n].packet(local));
                            let zero = vdupq_n_s32(0);
                            for (m, x) in x.iter().enumerate() {
                                let activations = x.codes[PACKET * local..].as_ptr();
                                let (first, second) = (vld1q_s8(activations), vld1q_s8(activations.add(16)));
                                let sum = if whole {
                                    let products = packed_neon::sdot(
                                        packed_neon::sdot(zero, weights[0], first),
                                        weights[1],
                                        second,
                                    );
                                    first_code * vaddvq_s32(products)
                                } else {
                                    let first_sum = vaddvq_s32(packed_neon::sdot(zero, weights[0], first));
                                    let second_sum = vaddvq_s32(packed_neon::sdot(zero, weights[1], second));
                                    first_code * first_sum + second_code * second_sum
                                };
                                scaled[n][m][local] += sum;
                            }
                        }
                    }
                }
            }
        }
        #[cfg(target_arch = "x86_64")]
        if V::QUANTIZED_DOTS >= 1 {
            unsafe {
                use std::arch::x86_64::*;
                // The pair products take one 16-bit scale code per half.
                let shift = const { packed_x86::row_shift::<C>() };
                // Prefetch the next storage group's codes and scales (a hint, never a fault).
                for row in rows {
                    let next = At::group(row, b + 1);
                    next.prefetch_codes();
                    let scales = next.plane(RowPlaneRole::Scales);
                    if !scales.is_null() {
                        _mm_prefetch::<_MM_HINT_T0>(scales.cast());
                    }
                }
                // A k-block's two packets read together (`Codes::x86_pair`;
                // the group's packets are whole k-blocks), of both rows of a
                // pair at once: each packet as its unsigned operand and,
                // without a shift, the signs its activations take.
                let pairs_count = packets.div_ceil(2);
                for pair in packets_of(pairs_count) {
                    let first = 2 * pair;
                    if pair + 1 < pairs_count {
                        for group in groups {
                            group.packet(first + 2).prefetch_codes();
                        }
                    }
                    let mut weights = [[[_mm256_setzero_si256(); 2]; 2]; N];
                    if N == 1 && C::MAGNITUDES {
                        weights[0] = C::x86_signed_pair(groups[0].packet(first));
                    } else {
                        let values: [[__m256i; 2]; N] = if N == 2 {
                            let both = C::x86_partners(groups[0].packet(first), groups[N - 1].packet(first));
                            std::array::from_fn(|n| both[n])
                        } else {
                            [C::x86_pair(groups[0].packet(first)); N]
                        };
                        for (weights, values) in weights.iter_mut().zip(values) {
                            for (weights, values) in weights.iter_mut().zip(values) {
                                *weights = match shift {
                                    Some(least) => [packed_x86::operands(values, least), values],
                                    None => [_mm256_abs_epi8(values), values],
                                };
                            }
                        }
                    }
                    for n in 0..N {
                        for (local, [weights, signs]) in (first..(first + 2).min(packets)).zip(weights[n]) {
                            let (first, second) = (codes[n][local][0].0, codes[n][local][1].0);
                            let scales = if whole {
                                _mm256_set1_epi16(first as i16)
                            } else {
                                _mm256_set_m128i(
                                    _mm_set1_epi16(second as i16),
                                    _mm_set1_epi16(first as i16),
                                )
                            };
                            for m in 0..M {
                                let activations =
                                    packed_x86::load(x[m].codes.as_ptr().add(PACKET * local));
                                let activations = if shift.is_some() { activations } else { _mm256_sign_epi8(activations, signs) };
                                let lanes = packed_x86::dot_scaled(_mm256_setzero_si256(), weights, activations, scales);
                                scaled[n][m][local] += packed_x86::sum(lanes);
                            }
                        }
                    }
                }
            }
        }
        if V::QUANTIZED_DOTS == 0 {
            for n in 0..N {
                for local in packets_of(packets) {
                    let values = unsafe { C::values(groups[n].packet(local)) };
                    let exact = scalar_dots::<M, GROUP, V>(&values, x, local);
                    for m in 0..M {
                        for h in 0..halves {
                            scaled[n][m][local] += codes[n][local][h].0 * exact[m][h];
                        }
                    }
                }
            }
        }
        let mut out = [[0.0f32; M]; N];
        for n in 0..N {
            let factors = unsafe { Self::factors(groups[n]) };
            for m in 0..M {
                let (mut s, mut min) = (0.0f32, 0.0f32);
                for local in packets_of(packets) {
                    let d = x[m].d[local];
                    s = d.mul_add(scaled[n][m][local] as f32, s);
                    if Self::BIASED {
                        min = d.mul_add(minimums[n][m][local] as f32, min);
                    }
                }
                out[n][m] = Self::combine(factors, s, min);
            }
        }
        out
    }

    /// [`Coefficients::dot_q8`] of the 16 rows of one `mma16` tile
    /// (row 0 `row`, rows `stride` apart) of nibble-lane codes (`Codes::NIBBLE_LANES`)
    /// against block `b` of the activations on x86, over whole k-blocks. A
    /// k-block's 64 code bytes of row pair `g` hold, in byte `16t + 4s +
    /// j`, row `g`'s code (low nibble) and row `g + 8`'s (high nibble) of
    /// column `16s + [2t, 2t + 8, 2t + 1, 2t + 9][j]` (`code_bit`); so the
    /// activations are permuted into that order (`activations`, once a call,
    /// `permuted_activations`), and every pair's bytes are multiplied where
    /// they lie, both rows at once, into each row's exact sum of every step
    /// of 16 columns, which [`Hier::combine_tile16`] turns into
    /// [`Hier::dot_rows`]'s result bit for bit.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn dot_tile16<C: Codes, V: Vectors>(
        row: &Row,
        stride: usize,
        b: usize,
        packets: usize,
        x: &Q8Block,
        activations: &[[std::arch::x86_64::__m256i; 2]],
        groups: &[std::arch::x86_64::__m256i; 2],
    ) -> [f32; 16] {
        let (steps, offset) = unsafe { dot_nibble_lanes_tile16::<C, V>(row, stride, b, packets, activations) };
        unsafe { Self::combine_tile16(row, stride, b, packets, x, &steps, groups, offset) }
    }

    /// The 16 rows' block `b` sums of a tile from each row's exact code
    /// step sums `steps` (row `r`'s k-block `block` four steps of 16
    /// columns, in column order, at `steps[r][block]`): row `r` at `row`
    /// plus `r` strides, its raw codes the values less `offset`, `groups`
    /// the block's activation code sum of each coefficient group. Each
    /// row's coefficient codes are decoded as vectors (`Locals::x86_groups`)
    /// and applied to its sixteen step sums, its minimum and offset terms to
    /// the group sums, all in i32 per packet (the exact integers
    /// [`Hier::dot_rows`] sums), then accumulated per packet with `x.d[local]`
    /// and eight rows' factors read and combined at once, each lane's
    /// arithmetic `Self::combine`'s: [`Hier::dot_rows`]'s result bit for bit.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn combine_tile16(
        row: &Row,
        stride: usize,
        b: usize,
        packets: usize,
        x: &Q8Block,
        steps: &[[std::arch::x86_64::__m128i; 4]; 16],
        groups: &[std::arch::x86_64::__m256i; 2],
        offset: i32,
    ) -> [f32; 16] {
        use std::arch::x86_64::*;
        // Collapse two vectors of 8 step values (4 packets x 2 halves each)
        // into one vector of 8 packet sums in packet order [p0..p7].
        let group = At::group(row, b);
        let (scales_plane, supers) = (group.plane(RowPlaneRole::Scales), group.plane(RowPlaneRole::Supers));
        let mma16 = row.mma16.is_some() || row.record.is_some();
        let factor_width = row.steps[RowPlaneRole::Supers as usize] / registry::MMA_TILE_ROWS as usize;
        let mut scaled = [0.0f32; 16];
        let mut minimums = [0.0f32; 16];
        for r in 0..16 {
            unsafe {
                let scales_offset = if mma16 {
                    registry::PackedRowLayout::record_factor(r as u64) as usize * factor_width
                } else {
                    r * stride
                };
                let [scales, minimum_codes] = L::x86_groups::<GROUP>(scales_plane.add(scales_offset)).expect("vector coefficient codes");
                // Each step's scale code: a group of 32 is two steps.
                let step_scales = if GROUP == 16 {
                    scales
                } else {
                    [
                        _mm256_permutevar8x32_epi32(scales[0], _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3)),
                        _mm256_permutevar8x32_epi32(scales[0], _mm256_setr_epi32(4, 4, 5, 5, 6, 6, 7, 7)),
                    ]
                };
                let prod0 = _mm256_mullo_epi32(_mm256_set_m128i(steps[r][1], steps[r][0]), step_scales[0]);
                let prod1 = _mm256_mullo_epi32(_mm256_set_m128i(steps[r][3], steps[r][2]), step_scales[1]);
                let mut packet_scaled = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_hadd_epi32(prod0, prod1));
                if offset != 0 {
                    let offset_terms = if GROUP == 16 {
                        let t0 = _mm256_mullo_epi32(scales[0], groups[0]);
                        let t1 = _mm256_mullo_epi32(scales[1], groups[1]);
                        _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_hadd_epi32(t0, t1))
                    } else {
                        _mm256_mullo_epi32(scales[0], groups[0])
                    };
                    packet_scaled = _mm256_add_epi32(packet_scaled, _mm256_mullo_epi32(_mm256_set1_epi32(offset), offset_terms));
                }
                let mut ps = [0i32; 8];
                _mm256_storeu_si256(ps.as_mut_ptr().cast(), packet_scaled);
                let mut pm = [0i32; 8];
                if Self::BIASED {
                    let packet_min = if GROUP == 16 {
                        let m0 = _mm256_mullo_epi32(minimum_codes[0], groups[0]);
                        let m1 = _mm256_mullo_epi32(minimum_codes[1], groups[1]);
                        _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_hadd_epi32(m0, m1))
                    } else {
                        _mm256_mullo_epi32(minimum_codes[0], groups[0])
                    };
                    _mm256_storeu_si256(pm.as_mut_ptr().cast(), packet_min);
                }
                let (mut s, mut min) = (0.0f32, 0.0f32);
                for local in packets_of(packets) {
                    let d = x.d[local];
                    s = d.mul_add(ps[local] as f32, s);
                    if Self::BIASED {
                        min = d.mul_add(pm[local] as f32, min);
                    }
                }
                scaled[r] = s;
                minimums[r] = min;
            }
        }
        let mut out = [0.0f32; 16];
        for eight in 0..2 {
            unsafe {
                let (supers_eight, super_stride) = if mma16 {
                    (supers.add(eight * factor_width), 2 * factor_width)
                } else {
                    (supers.add(8 * eight * stride), stride)
                };
                let factor = F::read8(supers_eight, super_stride);
                let scale = if CODE_EXPONENT == 0 && EXPONENT == 0 {
                    factor
                } else {
                    _mm256_mul_ps(factor, _mm256_set1_ps(Self::SCALE_POWER))
                };
                // Lanes 8 * eight.. of the f32 sums (no closure: it would
                // not take the caller's features).
                let mut value = _mm256_mul_ps(scale, _mm256_loadu_ps(scaled.as_ptr().add(8 * eight)));
                if Self::BIASED {
                    let bias = match L::BIAS {
                        Some(LocalBias::Minimum(_)) => {
                            let minimum = F::read8(supers_eight.add(F::BYTES), super_stride);
                            if EXPONENT == 0 { minimum } else { _mm256_mul_ps(minimum, _mm256_set1_ps(Self::BIAS_POWER)) }
                        }
                        Some(LocalBias::Signed { .. }) => _mm256_mul_ps(factor, _mm256_set1_ps(Self::BIAS_POWER)),
                        None => _mm256_setzero_ps(),
                    };
                    let term = _mm256_mul_ps(bias, _mm256_loadu_ps(minimums.as_ptr().add(8 * eight)));
                    value = if Self::SUBTRACT { _mm256_sub_ps(value, term) } else { _mm256_add_ps(value, term) };
                }
                _mm256_storeu_ps(out.as_mut_ptr().add(8 * eight), value);
            }
        }
        out
    }

    /// [`Coefficients::dot_q8_tiles`] on x86: every 16 rows of `out` a tile
    /// (`Self::dot_tile16`), the activations permuted and the group sums
    /// formed once for every tile, each tile's blocks summed in block order
    /// as [`dot_q8_rows`].
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn tiles16<C: Codes, V: Vectors>(row: &Row, stride: usize, x: &[Q8Block], k: usize, out: &mut [f32]) {
        use std::arch::x86_64::*;
        // Blocks a chunk at a time, on the stack: each chunk's activations
        // permuted and group sums formed once for every tile.
        const CHUNK: usize = 8;
        out.fill(0.0);
        for (chunk, blocks) in x.chunks(CHUNK).enumerate() {
            let mut activations = [[unsafe { _mm256_setzero_si256() }; 2]; 4 * CHUNK];
            let mut groups = [[unsafe { _mm256_setzero_si256() }; 2]; CHUNK];
            for (index, block) in blocks.iter().enumerate() {
                for kblock in 0..4 {
                    activations[4 * index + kblock] = unsafe { permuted_activations(block.codes.as_ptr().add(64 * kblock)) };
                }
                groups[index] = unsafe { Self::group_sums(block) };
            }
            for (tile, out) in out.chunks_exact_mut(16).enumerate() {
                let first = row.shifted(16 * tile * stride);
                for (index, block) in blocks.iter().enumerate() {
                    let b = CHUNK * chunk + index;
                    let packets = block_packets(b, k).len();
                    let values = unsafe { Self::dot_tile16::<C, V>(&first, stride, b, packets, block, &activations[4 * index..], &groups[index]) };
                    for (sum, value) in out.iter_mut().zip(values) {
                        *sum += value;
                    }
                }
            }
        }
    }

    /// [`Coefficients::dot_q8_tiles`] on x86 of rows each whole in its own
    /// bytes (`Placement::Rows`: `rows16`), from `first`: every 16 rows of
    /// `out` a tile, each row's exact step sums of every k-block formed from
    /// its values in column order (`Codes::x86_pair`) against the activations
    /// where they lie (shifted unsigned bytes when `shift` is `Some(least)`,
    /// else exact magnitude × signed activation for `|v| <= 127` such as
    /// `iq4xs@rows16` on AVX2), then [`Hier::combine_tile16`]; each tile's
    /// blocks summed in block order as [`dot_q8_rows`].
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn tiles_rows<C: Codes, V: Vectors>(first: *const u8, geometry: &RowGeometry, x: &[Q8Block], k: usize, out: &mut [f32], shift: Option<i32>) {
        use std::arch::x86_64::*;
        let offset = shift.unwrap_or(0);
        out.fill(0.0);
        for (tile, out) in out.chunks_exact_mut(16).enumerate() {
            let rows = geometry.rows::<16>(first.wrapping_add(16 * tile * geometry.stride));
            for (b, block) in x.iter().enumerate() {
                let packets = block_packets(b, k).len();
                let kblocks = packets / 2;
                // No closures here: a closure would not take the caller's
                // features, and its intrinsics would compile as calls.
                let mut activations = [unsafe { _mm256_setzero_si256() }; Q8_BLOCK / PACKET];
                for (p, activation) in activations.iter_mut().enumerate() {
                    *activation = unsafe { packed_x86::load(block.codes.as_ptr().add(PACKET * p)) };
                }
                let mut steps = [[unsafe { _mm_setzero_si128() }; 4]; 16];
                for (steps, row) in steps.iter_mut().zip(&rows) {
                    let group = At::group(row, b);
                    for (kblock, steps) in steps.iter_mut().enumerate().take(kblocks) {
                        unsafe {
                            let zero = _mm256_setzero_si256();
                            // Per 32-bit lane, four columns' products: lanes
                            // 0..4 a packet's step 0, lanes 4..8 its step 1.
                            let [first, second] = C::x86_pair(group.packet(2 * kblock));
                            let [first, second] = match shift {
                                Some(least) => [
                                    packed_x86::dot::<V>(zero, packed_x86::operands(first, least), activations[2 * kblock]),
                                    packed_x86::dot::<V>(zero, packed_x86::operands(second, least), activations[2 * kblock + 1]),
                                ],
                                None => [
                                    packed_x86::dot::<V>(zero, _mm256_abs_epi8(first), _mm256_sign_epi8(activations[2 * kblock], first)),
                                    packed_x86::dot::<V>(zero, _mm256_abs_epi8(second), _mm256_sign_epi8(activations[2 * kblock + 1], second)),
                                ],
                            };
                            // Each 128-bit half summed within: low
                            // `[s0, s2, ..]`, high `[s1, s3, ..]`.
                            let pairs = _mm256_hadd_epi32(first, second);
                            let sums = _mm256_hadd_epi32(pairs, pairs);
                            *steps = _mm_unpacklo_epi32(_mm256_castsi256_si128(sums), _mm256_extracti128_si256::<1>(sums));
                        }
                    }
                }
                let values =
                    unsafe { Self::combine_tile16(&rows[0], geometry.stride, b, packets, block, &steps, &Self::group_sums(block), offset) };
                for (sum, value) in out.iter_mut().zip(values) {
                    *sum += value;
                }
            }
        }
    }

    /// The activation code sum of each coefficient group of `block`, as
    /// [`Hier::combine_tile16`] takes them.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn group_sums(block: &Q8Block) -> [std::arch::x86_64::__m256i; 2] {
        use std::arch::x86_64::*;
        unsafe {
            let sums = _mm256_loadu_si256(block.sums.as_ptr().cast());
            if GROUP == 16 {
                [_mm256_cvtepi16_epi32(_mm256_castsi256_si128(sums)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(sums))]
            } else {
                [_mm256_madd_epi16(sums, _mm256_set1_epi16(1)), _mm256_setzero_si256()]
            }
        }
    }

    /// Unpack one storage group's 16-row `Placement::Records` tile entries
    /// (for `iq2xxs@mma16`, `iq2xs@mma16`, `iq1m@mma16`) in cache-line order,
    /// sharing each 64-byte cache line between row `g` and row `g + 8`, and
    /// dot all 16 rows against `M` quantized activation blocks (`x`).
    ///
    /// Bit-for-bit identical to `Hier::dot_rows`.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn dot_records_tile16<C: Codes, const M: usize, V: Vectors>(
        row: &Row,
        b: usize,
        packets: usize,
        entry_group: u32,
        entry_bits: u32,
        x: [&Q8Block; M],
    ) -> [[f32; M]; 16] {
        use std::arch::x86_64::*;
        let offset = C::RECORDS_GRID_OFFSET.expect("RECORDS_GRID_OFFSET");
        let kblocks = packets / 2;
        let group = At::group(row, b);
        let entries_base = group.plane(RowPlaneRole::Codes);
        let next_entries = At::group(row, b + 1).plane(RowPlaneRole::Codes);
        unsafe { _mm_prefetch::<_MM_HINT_T0>(next_entries.cast()) };
        let mut steps = [[[[unsafe { _mm_setzero_si128() }; 4]; 16]; M]; 1][0];
        let mut carried_scales = [[0i32; 8]; 16];
        let carried = !L::X86_GROUPS;

        // Hoist all 4 k-blocks' 512-bit activation vectors and negated vectors
        // ONCE per storage group across all 16 rows on AVX-512 VNNI.
        let mut act512 = [[unsafe { _mm512_setzero_si512() }; 4]; M];
        let mut neg_act512 = [[unsafe { _mm512_setzero_si512() }; 4]; M];
        if V::AVX512_VNNI {
            for m in 0..M {
                for kb in 0..kblocks {
                    unsafe {
                        let a = _mm512_loadu_si512(x[m].codes.as_ptr().add(64 * kb).cast());
                        act512[m][kb] = a;
                        neg_act512[m][kb] = _mm512_sub_epi8(_mm512_setzero_si512(), a);
                    }
                }
            }
        }

        if entry_bits == 16 {
            let halves = kblocks.div_ceil(2);
            for h_idx in 0..halves {
                let half_base = entries_base.wrapping_add(h_idx * 512);
                for g in 0..8 {
                    let line_ptr = half_base.wrapping_add(g * 64);
                    if g + 1 < 8 {
                        unsafe { _mm_prefetch::<_MM_HINT_T0>(line_ptr.wrapping_add(64).cast()) };
                    }
                    unsafe { _mm_prefetch::<_MM_HINT_T0>(next_entries.wrapping_add(h_idx * 512 + g * 64).cast()) };
                    let mut words = [0u32; 16];
                    unsafe {
                        std::ptr::copy_nonoverlapping(line_ptr, words.as_mut_ptr().cast::<u8>(), 64);
                    }
                    for sub in 0..2 {
                        let kb = 2 * h_idx + sub;
                        if kb >= kblocks {
                            break;
                        }
                        for half_r in 0..2 {
                            let r = g + 8 * half_r;
                            let w = 2 * sub + half_r;
                            let entries: [u32; 8] = if entry_group == 32 {
                                [
                                    words[w] & 0xffff,
                                    words[4 + w] & 0xffff,
                                    words[8 + w] & 0xffff,
                                    words[12 + w] & 0xffff,
                                    words[w] >> 16,
                                    words[4 + w] >> 16,
                                    words[8 + w] >> 16,
                                    words[12 + w] >> 16,
                                ]
                            } else {
                                [
                                    words[w] & 0xffff,
                                    words[8 + w] & 0xffff,
                                    words[w] >> 16,
                                    words[8 + w] >> 16,
                                    words[4 + w] & 0xffff,
                                    words[12 + w] & 0xffff,
                                    words[4 + w] >> 16,
                                    words[12 + w] >> 16,
                                ]
                            };
                            if carried {
                                carried_scales[r][2 * kb] = L::carried_packet::<GROUP>([
                                    entries[0], entries[1], entries[2], entries[3],
                                ])
                                .expect("carried packet")
                                .0;
                                carried_scales[r][2 * kb + 1] = L::carried_packet::<GROUP>([
                                    entries[4], entries[5], entries[6], entries[7],
                                ])
                                .expect("carried packet")
                                .0;
                            }
                            if V::AVX512_VNNI {
                                let entries_vec = unsafe { _mm256_loadu_si256(entries.as_ptr().cast()) };
                                for m in 0..M {
                                    steps[m][r][kb] = unsafe {
                                        C::x86_records_kblock_avx512::<V>(entries_vec, act512[m][kb], neg_act512[m][kb])
                                    };
                                }
                            } else {
                                for m in 0..M {
                                    steps[m][r][kb] = unsafe {
                                        C::x86_records_kblock::<V>(entries, x[m].codes.as_ptr().add(64 * kb))
                                    };
                                }
                            }
                        }
                    }
                }
            }
        } else {
            // entry_bits == 12 (`iq1m@mma16`): 512 B low bytes (64 B per row pair g) +
            // 256 B high nibbles (32 B per row pair g).
            for g in 0..8 {
                let lo_ptr = entries_base.wrapping_add(g * 64);
                let hi_ptr = entries_base.wrapping_add(512 + g * 32);
                if g + 1 < 8 {
                    unsafe {
                        _mm_prefetch::<_MM_HINT_T0>(lo_ptr.wrapping_add(64).cast());
                        _mm_prefetch::<_MM_HINT_T0>(hi_ptr.wrapping_add(32).cast());
                    }
                }
                unsafe {
                    _mm_prefetch::<_MM_HINT_T0>(next_entries.wrapping_add(g * 64).cast());
                    _mm_prefetch::<_MM_HINT_T0>(next_entries.wrapping_add(512 + g * 32).cast());
                }
                let mut lo_words = [0u32; 16];
                let mut hi_bytes = [0u8; 32];
                unsafe {
                    std::ptr::copy_nonoverlapping(lo_ptr, lo_words.as_mut_ptr().cast::<u8>(), 64);
                    std::ptr::copy_nonoverlapping(hi_ptr, hi_bytes.as_mut_ptr(), 32);
                }
                for kb in 0..kblocks {
                    let h_idx = kb / 2;
                    let sub = kb % 2;
                    for half_r in 0..2 {
                        let r = g + 8 * half_r;
                        let w = 2 * sub + half_r;
                        let even_lo = lo_words[4 * h_idx + w];
                        let odd_lo = lo_words[4 * (2 + h_idx) + w];
                        let hb = kb * 8 + half_r * 2;
                        let e_hi0 = u32::from(hi_bytes[hb]);
                        let e_hi1 = u32::from(hi_bytes[hb + 1]);
                        let o_hi0 = u32::from(hi_bytes[hb + 4]);
                        let o_hi1 = u32::from(hi_bytes[hb + 5]);
                        if V::AVX512_VNNI {
                            unsafe {
                                // Interleave 4 even + 4 odd low bytes -> 8 u32s in 2 instructions.
                                let lo_interleaved = _mm_unpacklo_epi8(
                                    _mm_cvtsi32_si128(even_lo as i32),
                                    _mm_cvtsi32_si128(odd_lo as i32),
                                );
                                let lo_u32 = _mm256_cvtepu8_epi32(lo_interleaved);
                                let hi_u32 = _mm256_setr_epi32(
                                    ((e_hi0 & 0xf) << 8) as i32,
                                    ((o_hi0 & 0xf) << 8) as i32,
                                    ((e_hi0 >> 4) << 8) as i32,
                                    ((o_hi0 >> 4) << 8) as i32,
                                    ((e_hi1 & 0xf) << 8) as i32,
                                    ((o_hi1 & 0xf) << 8) as i32,
                                    ((e_hi1 >> 4) << 8) as i32,
                                    ((o_hi1 >> 4) << 8) as i32,
                                );
                                let entries_vec = _mm256_or_si256(lo_u32, hi_u32);
                                for m in 0..M {
                                    steps[m][r][kb] = C::x86_records_kblock_avx512::<V>(
                                        entries_vec,
                                        act512[m][kb],
                                        neg_act512[m][kb],
                                    );
                                }
                            }
                        } else {
                            let entries = [
                                (even_lo & 0xff) | ((e_hi0 & 0xf) << 8),
                                (odd_lo & 0xff) | ((o_hi0 & 0xf) << 8),
                                ((even_lo >> 8) & 0xff) | ((e_hi0 >> 4) << 8),
                                ((odd_lo >> 8) & 0xff) | ((o_hi0 >> 4) << 8),
                                ((even_lo >> 16) & 0xff) | ((e_hi1 & 0xf) << 8),
                                ((odd_lo >> 16) & 0xff) | ((o_hi1 & 0xf) << 8),
                                (even_lo >> 24) | ((e_hi1 >> 4) << 8),
                                (odd_lo >> 24) | ((o_hi1 >> 4) << 8),
                            ];
                            for m in 0..M {
                                steps[m][r][kb] = unsafe {
                                    C::x86_records_kblock::<V>(entries, x[m].codes.as_ptr().add(64 * kb))
                                };
                            }
                        }
                    }
                }
            }
        }

        let mut out = [[0.0f32; M]; 16];
        if !carried {
            for m in 0..M {
                let groups = unsafe { Self::group_sums(x[m]) };
                let vals = unsafe { Self::combine_tile16(row, 0, b, packets, x[m], &steps[m], &groups, offset) };
                for r in 0..16 {
                    out[r][m] = vals[r];
                }
            }
            return out;
        }

        // Carried `GROUP == 32` unbiased (`iq2xxs@mma16`): combine the 8 packet
        // sums with their register-extracted carried scales and tile factors.
        let supers = group.plane(RowPlaneRole::Supers);
        let factor_width = row.steps[RowPlaneRole::Supers as usize] / registry::MMA_TILE_ROWS as usize;
        for m in 0..M {
            let mut scaled = [0.0f32; 16];
            for r in 0..16 {
                let mut s = 0.0f32;
                for kb in 0..kblocks {
                    let mut st = [0i32; 4];
                    unsafe { _mm_storeu_si128(st.as_mut_ptr().cast(), steps[m][r][kb]) };
                    let p0 = carried_scales[r][2 * kb] * (st[0] + st[1]);
                    let p1 = carried_scales[r][2 * kb + 1] * (st[2] + st[3]);
                    s = x[m].d[2 * kb].mul_add(p0 as f32, s);
                    s = x[m].d[2 * kb + 1].mul_add(p1 as f32, s);
                }
                scaled[r] = s;
            }
            for eight in 0..2 {
                unsafe {
                    let supers_eight = supers.add(eight * factor_width);
                    let factor = F::read8(supers_eight, 2 * factor_width);
                    let scale = if CODE_EXPONENT == 0 && EXPONENT == 0 {
                        factor
                    } else {
                        _mm256_mul_ps(factor, _mm256_set1_ps(Self::SCALE_POWER))
                    };
                    let value = _mm256_mul_ps(scale, _mm256_loadu_ps(scaled.as_ptr().add(8 * eight)));
                    let mut vals = [0.0f32; 8];
                    _mm256_storeu_ps(vals.as_mut_ptr(), value);
                    for i in 0..8 {
                        out[8 * eight + i][m] = vals[i];
                    }
                }
            }
        }
        out
    }

    /// Unpack one storage group's 16-row `Placement::Mma16` (`grids == true`)
    /// tile entries (`iq2s@mma16`, `iq3xxs@mma16`, `iq3s@mma16`) in sequential
    /// `[k-block][row 0..16]` cache-line order, hoisting activations across all
    /// 16 rows and combining with `TileFactors` via [`Self::combine_tile16`].
    ///
    /// Bit-for-bit identical to `Hier::dot_rows`.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn dot_grid_tile16<C: Codes, const M: usize, V: Vectors>(
        row: &Row,
        stride: usize,
        b: usize,
        packets: usize,
        x: [&Q8Block; M],
    ) -> [[f32; M]; 16] {
        use std::arch::x86_64::*;
        let offset = C::RECORDS_GRID_OFFSET.expect("RECORDS_GRID_OFFSET");
        let (entry_bytes, high_bits) = C::GRID_ENTRY_LAYOUT.expect("GRID_ENTRY_LAYOUT");
        let kblocks = packets / 2;
        let mma16 = row.mma16.as_ref().expect("an mma16 grid tile");
        let first = (mma16.first_packet + b * mma16.group_packets) / 2;
        let [low_plane, high_plane] = &mma16.planes;
        let mut steps = [[[[unsafe { _mm_setzero_si128() }; 4]; 16]; M]; 1][0];

        // Hoist all k-blocks' 512-bit activation vectors and negated vectors
        // ONCE per storage group across all 16 rows on AVX-512 VNNI.
        let mut act512 = [[unsafe { _mm512_setzero_si512() }; 4]; M];
        let mut neg_act512 = [[unsafe { _mm512_setzero_si512() }; 4]; M];
        if V::AVX512_VNNI {
            for m in 0..M {
                for kb in 0..kblocks {
                    unsafe {
                        let a = _mm512_loadu_si512(x[m].codes.as_ptr().add(64 * kb).cast());
                        act512[m][kb] = a;
                        neg_act512[m][kb] = _mm512_sub_epi8(_mm512_setzero_si512(), a);
                    }
                }
            }
        }

        let shuf3 = unsafe {
            _mm256_setr_epi8(
                0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1,
                0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1,
            )
        };
        let high2_shifts = unsafe { _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14) };
        let high4_shifts = unsafe { _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28) };

        for kb in 0..kblocks {
            let block_unit = 16 * (first + kb);
            let grid_base = low_plane.unit(block_unit);
            let high_base = high_plane.unit(block_unit);
            // Prefetch next storage group's same k-block and next tile's.
            let next_grid = low_plane.unit(block_unit + 64);
            unsafe {
                _mm_prefetch::<_MM_HINT_T0>(next_grid.cast());
                _mm_prefetch::<_MM_HINT_T0>(next_grid.wrapping_add(128).cast());
                _mm_prefetch::<_MM_HINT_T0>(next_grid.wrapping_add(256).cast());
                if stride > 0 {
                    _mm_prefetch::<_MM_HINT_T0>(grid_base.wrapping_add(16 * stride).cast());
                }
                if high_bits > 0 {
                    _mm_prefetch::<_MM_HINT_T0>(high_plane.unit(block_unit + 64).cast());
                }
            }
            for r in 0..16 {
                let ptr = grid_base.wrapping_add(r * low_plane.unit);
                let mut entries_vec = unsafe {
                    match entry_bytes {
                        1 => _mm256_cvtepu8_epi32(_mm_loadl_epi64(ptr.cast())),
                        2 => _mm256_cvtepu16_epi32(_mm_loadu_si128(ptr.cast())),
                        _ => {
                            let lo16 = _mm_loadu_si128(ptr.cast());
                            let hi8 = _mm_loadl_epi64(ptr.add(16).cast());
                            let hi12 = _mm_alignr_epi8::<12>(hi8, lo16);
                            _mm256_shuffle_epi8(_mm256_set_m128i(hi12, lo16), shuf3)
                        }
                    }
                };
                if high_bits > 0 {
                    let hp = high_base.wrapping_add(r * high_plane.unit);
                    unsafe {
                        let h_vec = match high_bits {
                            2 => {
                                let h = u32::from(hp.cast::<u16>().read_unaligned().to_le());
                                _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(h as i32), high2_shifts), _mm256_set1_epi32(3))
                            }
                            4 => {
                                let h = hp.cast::<u32>().read_unaligned().to_le();
                                _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(h as i32), high4_shifts), _mm256_set1_epi32(15))
                            }
                            _ => unreachable!("grid high bits of 2 or 4"),
                        };
                        let shifted = match entry_bytes {
                            1 => _mm256_slli_epi32::<8>(h_vec),
                            2 => _mm256_slli_epi32::<16>(h_vec),
                            _ => _mm256_slli_epi32::<24>(h_vec),
                        };
                        entries_vec = _mm256_or_si256(entries_vec, shifted);
                    }
                }
                if V::AVX512_VNNI {
                    for m in 0..M {
                        steps[m][r][kb] = unsafe {
                            C::x86_records_kblock_avx512::<V>(entries_vec, act512[m][kb], neg_act512[m][kb])
                        };
                    }
                } else {
                    let mut entries = [0u32; 8];
                    unsafe { _mm256_storeu_si256(entries.as_mut_ptr().cast(), entries_vec) };
                    for m in 0..M {
                        steps[m][r][kb] = unsafe {
                            C::x86_records_kblock::<V>(entries, x[m].codes.as_ptr().add(64 * kb))
                        };
                    }
                }
            }
        }

        let mut out = [[0.0f32; M]; 16];
        for m in 0..M {
            let groups = unsafe { Self::group_sums(x[m]) };
            let vals = unsafe { Self::combine_tile16(row, 0, b, packets, x[m], &steps[m], &groups, offset) };
            for r in 0..16 {
                out[r][m] = vals[r];
            }
        }
        out
    }

    /// [`Coefficients::dot_q8_tiles`] on x86 for `Placement::Mma16` grid tiles
    /// (`iq2s@mma16`, `iq3xxs@mma16`, `iq3s@mma16`).
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn tiles_grid<C: Codes, V: Vectors>(row: &Row, stride: usize, x: &[Q8Block], k: usize, out: &mut [f32]) {
        out.fill(0.0);
        for (tile, out) in out.chunks_exact_mut(16).enumerate() {
            let tile_row = row.shifted(16 * tile * stride);
            for (b, block) in x.iter().enumerate() {
                let packets = block_packets(b, k).len();
                let values = unsafe { Self::dot_grid_tile16::<C, 1, V>(&tile_row, stride, b, packets, [block]) };
                for (sum, [value]) in out.iter_mut().zip(values) {
                    *sum += value;
                }
            }
        }
    }

    /// [`Coefficients::dot_q8_tiles`] on x86 for `Placement::Records` tiles
    /// (`iq2xxs@mma16`, `iq2xs@mma16`, `iq1m@mma16`).
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn tiles_records<C: Codes, V: Vectors>(
        first: *const u8,
        geometry: &RowGeometry,
        entry_group: u32,
        entry_bits: u32,
        x: &[Q8Block],
        k: usize,
        out: &mut [f32],
    ) {
        out.fill(0.0);
        for (tile, out) in out.chunks_exact_mut(16).enumerate() {
            let tile_row = geometry.row(first.wrapping_add(16 * tile * geometry.stride));
            for (b, block) in x.iter().enumerate() {
                let packets = block_packets(b, k).len();
                let values = unsafe {
                    Self::dot_records_tile16::<C, 1, V>(&tile_row, b, packets, entry_group, entry_bits, [block])
                };
                for (sum, [value]) in out.iter_mut().zip(values) {
                    *sum += value;
                }
            }
        }
    }

    /// [`Coefficients::dot_q8`] over the block's first `packets` packets.
    #[inline(always)]
    unsafe fn dot_block<C: Codes, const R: usize, const M: usize, V: Vectors>(
        rows: &[Row; R],
        b: usize,
        packets: usize,
        x: [&Q8Block; M],
    ) -> [[f32; M]; R] {
        #[cfg(target_arch = "x86_64")]
        if R == 16
            && V::QUANTIZED_DOTS >= 1
            && packets % 2 == 0
            && C::RECORDS_GRID_OFFSET.is_some()
        {
            if L::X86_GROUPS || (L::CARRIED_GROUP32 && GROUP == 32 && !Self::BIASED) {
                if let Some((0, entry_group, entry_bits)) = rows[0].record {
                    if (entry_bits == 16 || entry_bits == 12) && (entry_group == 32 || entry_group == 16) {
                        let vals = unsafe {
                            Self::dot_records_tile16::<C, M, V>(&rows[0], b, packets, entry_group, entry_bits, x)
                        };
                        let mut out = [[0.0f32; M]; R];
                        for r in 0..R {
                            out[r] = vals[r];
                        }
                        return out;
                    }
                }
            }
            if L::X86_GROUPS
                && (GROUP == 16 || GROUP == 32)
                && C::GRID_ENTRY_LAYOUT.is_some()
                && rows[0].mma16.as_ref().is_some_and(|m| m.row == 0 && m.planes[0].grid)
            {
                let vals = unsafe { Self::dot_grid_tile16::<C, M, V>(&rows[0], 0, b, packets, x) };
                let mut out = [[0.0f32; M]; R];
                for r in 0..R {
                    out[r] = vals[r];
                }
                return out;
            }
        }
        let whole = const { groups_per_packet(GROUP) } == 1;
        // Each activation block's code sums, per packet and half (the whole
        // packet in both halves with one group).
        let mut sums = [[[0i32; 2]; 8]; M];
        for (sums, x) in sums.iter_mut().zip(x.iter()) {
            for (local, sums) in sums.iter_mut().enumerate().take(packets) {
                for (h, sum) in sums.iter_mut().enumerate() {
                    *sum = activation_sum(x, local, h, whole);
                }
            }
        }
        let mut out = [[0.0f32; M]; R];
        // An mma16 tile's row pairs, each pair's shared bytes read once.
        if Row::partners(rows) {
            for g in 0..R / 2 {
                let [first, second] =
                    unsafe { Self::dot_rows::<C, 2, M, V>([&rows[g], &rows[g + R / 2]], b, packets, x, &sums) };
                (out[g], out[g + R / 2]) = (first, second);
            }
            return out;
        }
        // Row by row, each whole.
        for (out, row) in out.iter_mut().zip(rows) {
            [*out] = unsafe { Self::dot_rows::<C, 1, M, V>([row], b, packets, x, &sums) };
        }
        out
    }

    /// The (scale, bias) of a group of codes `(scale, minimum)` under
    /// `factors`.
    #[inline(always)]
    fn coefficient(factors: (f32, f32), (scale, minimum): (i32, i32)) -> (f32, f32) {
        let bias = if Self::BIASED {
            let bias = factors.1 * minimum as f32;
            if Self::SUBTRACT {
                -bias
            } else {
                bias
            }
        } else {
            0.0
        };
        (factors.0 * scale as f32, bias)
    }

    /// `factor * scaled ± bias factor * biases`, the bias term's product
    /// rounded on its own.
    #[inline(always)]
    fn combine(factors: (f32, f32), scaled: f32, minimums: f32) -> f32 {
        let scaled = factors.0 * scaled;
        if !Self::BIASED {
            scaled
        } else if Self::SUBTRACT {
            scaled - factors.1 * minimums
        } else {
            scaled + factors.1 * minimums
        }
    }
}

impl<F: Scale, const EXPONENT: i32, const CODE_EXPONENT: i32, L: Locals, const GROUP: usize>
    Coefficients for Hier<F, EXPONENT, CODE_EXPONENT, L, GROUP>
{
    const BIASED: bool = L::BIAS.is_some();
    const SUBTRACT_BIAS: bool = Self::SUBTRACT;
    const UNIT: usize = if GROUP < PACKET { GROUP } else { PACKET };
    const INTEGER_UNITS: bool = true;
    const MAGNITUDE: i32 = L::MAGNITUDE;
    type Units<const W: usize> = tile::Scaled<W>;

    #[inline(always)]
    unsafe fn tile_side<const STORAGE: usize, V: Vectors>(rows: &[Row; 8], b: usize, packets: usize, panel: bool, side: &mut tile::Side) {
        let units = packets * PACKET / Self::UNIT;
        // Each record's eight rows together in its span (`At::field`): a
        // record a unit, one or two decoded at a time. (No closures: a
        // closure would not take the caller's features.)
        let group = At::group(&rows[0], b);
        let step = (Q8_BLOCK / GROUP / 8).max(1);
        let mut vectors = panel && const { (GROUP == 16 || GROUP == 32) && L::X86_GROUPS };
        if vectors {
            for first in (0..units).step_by(step) {
                if !unsafe {
                    L::groups8::<GROUP, V>(
                        group,
                        first,
                        &mut side.widen[first..],
                        &mut side.minimums[first..],
                    )
                } {
                    vectors = false;
                    break;
                }
            }
        }
        if vectors {
            let (factor, minimum) = (
                group.field(RowPlaneRole::Supers, 0, 8 * F::BYTES).0,
                group.field(RowPlaneRole::Supers, 1, 8 * F::BYTES).0,
            );
            let factors = unsafe { tile::read8::<F, V>(factor) };
            let minimums = if Self::MINIMUM { unsafe { tile::read8::<F, V>(minimum) } } else { [0.0; 8] };
            for r in 0..8 {
                (side.factors[0][r], side.factors[1][r]) = Self::factors_of(factors[r], minimums[r]);
            }
            return;
        }
        for (r, row) in rows.iter().enumerate() {
            let group = At::group(row, b);
            let codes = unsafe { L::block::<GROUP>(group) };
            for u in 0..units {
                let (packet, half) = (u * Self::UNIT / PACKET, u * Self::UNIT % PACKET / 16);
                (side.widen[u][r], side.minimums[u][r]) = codes[packet][half];
            }
            (side.factors[0][r], side.factors[1][r]) = unsafe { Self::factors(group) };
        }
    }

    #[inline(always)]
    fn tile_combine<V: Vectors, const W: usize, const R: usize>(side: &tile::Side, units: &tile::Scaled<W>, _: &Q8Tile<R>) -> [[f32; 8]; W] {
        let mut out = [[0.0f32; 8]; W];
        #[cfg(target_arch = "x86_64")]
        if V::QUANTIZED_DOTS >= 1 {
            use std::arch::x86_64::*;
            unsafe {
                let f0 = _mm256_loadu_ps(side.factors[0].as_ptr());
                let f1 = if Self::BIASED { _mm256_loadu_ps(side.factors[1].as_ptr()) } else { _mm256_setzero_ps() };
                for (a, out) in out.iter_mut().enumerate() {
                    let scaled = _mm256_mul_ps(f0, _mm256_loadu_ps(units.scaled[a].as_ptr()));
                    let value = if !Self::BIASED {
                        scaled
                    } else {
                        let bias = _mm256_mul_ps(f1, _mm256_loadu_ps(units.minimums[a].as_ptr()));
                        if Self::SUBTRACT {
                            _mm256_sub_ps(scaled, bias)
                        } else {
                            _mm256_add_ps(scaled, bias)
                        }
                    };
                    _mm256_storeu_ps(out.as_mut_ptr(), value);
                }
            }
            return out;
        }
        for (a, out) in out.iter_mut().enumerate() {
            // Each row's `scaled` and `minimums`, already scaled per packet, as `Hier::dot_rows`.
            let (scaled, minimums) = (&units.scaled[a], &units.minimums[a]);
            for r in 0..8 {
                out[r] = Self::combine((side.factors[0][r], side.factors[1][r]), scaled[r], minimums[r]);
            }
        }
        out
    }

    /// On x86 with quantized dots, rows whose coefficient codes decode as
    /// vectors (`Locals::X86_GROUPS`), over whole k-blocks: `mma16` tiles of
    /// nibble-lane codes (`Codes::NIBBLE_LANES`), from a tile's first row,
    /// in matrices of whole tiles ([`Hier::tiles16`]); `rows16` rows of
    /// unsigned byte values, from any row ([`Hier::tiles_rows`]).
    #[inline(always)]
    unsafe fn dot_q8_tiles<C: Codes, V: Vectors>(first: *const u8, geometry: &RowGeometry, x: &[Q8Block], k: usize, out: &mut [f32]) -> bool {
        #[cfg(target_arch = "x86_64")]
        if V::QUANTIZED_DOTS >= 1 && (GROUP == 16 || GROUP == 32) && k % 64 == 0 && out.len() % 16 == 0 {
            match geometry.placement {
                Placement::Mma16 { .. } if L::X86_GROUPS && C::NIBBLE_LANES.is_some() && geometry.matrix_rows % 16 == 0 => {
                    let row = geometry.row(first);
                    if row.lanes_whole() && row.mma16.as_ref().is_some_and(|mma16| mma16.row == 0) {
                        unsafe { Self::tiles16::<C, V>(&row, geometry.stride, x, k, out) };
                        return true;
                    }
                }
                Placement::Mma16 { .. }
                    if L::X86_GROUPS
                        && geometry.grids
                        && C::RECORDS_GRID_OFFSET.is_some()
                        && C::GRID_ENTRY_LAYOUT.is_some()
                        && geometry.matrix_rows % 16 == 0 =>
                {
                    let row = geometry.row(first);
                    if row.mma16.as_ref().is_some_and(|mma16| mma16.row == 0 && mma16.planes[0].grid) {
                        unsafe { Self::tiles_grid::<C, V>(&row, geometry.stride, x, k, out) };
                        return true;
                    }
                }
                Placement::Records { group: entry_group, entry_bits, .. }
                    if C::RECORDS_GRID_OFFSET.is_some()
                        && (L::X86_GROUPS || (L::CARRIED_GROUP32 && GROUP == 32 && !Self::BIASED))
                        && (entry_bits == 16 || entry_bits == 12)
                        && (entry_group == 32 || entry_group == 16)
                        && geometry.matrix_rows % 16 == 0 =>
                {
                    let row = geometry.row(first);
                    if row.record.is_some_and(|(r, _, _)| r == 0) {
                        unsafe { Self::tiles_records::<C, V>(first, geometry, entry_group, entry_bits, x, k, out) };
                        return true;
                    }
                }
                Placement::Rows if L::X86_GROUPS => {
                    if let Some(least) = const { packed_x86::shift::<C>(packed_x86::Products::of::<V>()) } {
                        unsafe { Self::tiles_rows::<C, V>(first, geometry, x, k, out, Some(least)) };
                        return true;
                    } else if const { -C::LEAST <= 127 && C::GREATEST <= 127 } {
                        unsafe { Self::tiles_rows::<C, V>(first, geometry, x, k, out, None) };
                        return true;
                    }
                }
                _ => {}
            }
        }
        let _ = (first, geometry, x, k, out);
        false
    }

    #[cfg(test)]
    unsafe fn reference<C: Codes, const STORAGE: usize>(row: &Row, b: usize, packets: usize, x: &Q8Block) -> f32 {
        // Per packet `local`: `packet_scaled = Σ_h s_h Σ v a` and
        // `packet_minimums = Σ_h m_h Σ a` exactly, accumulated with
        // `fma(d[local], sum, acc)`, then `combine`.
        let group = At::group(row, b);
        let (mut scaled, mut minimums) = (0.0f32, 0.0f32);
        for local in packets_of(packets) {
            let at = group.packet(local);
            let values = unsafe { C::values(at) };
            let (mut packet_scaled, mut packet_minimums) = (0i32, 0i32);
            for (i, value) in values.into_iter().enumerate() {
                let (scale, minimum) = unsafe { L::read::<GROUP>(at, at.local::<GROUP>(i / 16)) };
                let code = i32::from(x.codes[PACKET * local + i]);
                packet_scaled += scale * i32::from(value) * code;
                packet_minimums += minimum * code;
            }
            let d = x.d[local];
            scaled = d.mul_add(packet_scaled as f32, scaled);
            if Self::BIASED {
                minimums = d.mul_add(packet_minimums as f32, minimums);
            }
        }
        Self::combine(unsafe { Self::factors(group) }, scaled, minimums)
    }

    #[inline(always)]
    unsafe fn decode<const STORAGE: usize>(at: At) -> [(f32, f32); 2] {
        let factors = unsafe { Self::factors(at) };
        let first = unsafe { L::read::<GROUP>(at, at.local::<GROUP>(0)) };
        let first = Self::coefficient(factors, first);
        if GROUP == 16 {
            let second = unsafe { L::read::<GROUP>(at, at.local::<GROUP>(1)) };
            [first, Self::coefficient(factors, second)]
        } else {
            [first, first]
        }
    }

    #[inline(always)]
    unsafe fn dot_q8<C: Codes, const STORAGE: usize, const R: usize, const M: usize, V: Vectors>(
        rows: &[Row; R],
        b: usize,
        packets: usize,
        x: [&Q8Block; M],
    ) -> [[f32; M]; R] {
        const {
            assert!(
                STORAGE == Q8_BLOCK,
                "a factor group is one activation block"
            )
        };
        // A factor group is the whole block. Every block but a row's last
        // has all its packets: its own instance bounds the packet loops by
        // a constant, which unrolls the block into registers.
        let full = Q8_BLOCK / PACKET;
        if packets == full {
            unsafe { Self::dot_block::<C, R, M, V>(rows, b, full, x) }
        } else {
            unsafe { Self::dot_block::<C, R, M, V>(rows, b, packets, x) }
        }
    }
}

/// Packed rows of `STORAGE`-value storage groups whose packets' values are
/// codes `C` scaled by coefficients `K`.
#[derive(Clone, Copy, Debug)]
pub struct PackedRows<C, K, const STORAGE: usize>(PhantomData<(C, K)>);

impl<C: Codes, K: Coefficients, const STORAGE: usize> Format for PackedRows<C, K, STORAGE> {
    const IS_TRELLIS: bool = C::IS_TRELLIS;

    #[inline(always)]
    unsafe fn decode_row_fast<V: Vectors>(row: &Row, k: usize, out: &mut [f32]) -> bool {
        if const { C::IS_TRELLIS } {
            unsafe { C::trellis_decode_row::<STORAGE, V>(row, k, out) };
            return true;
        }
        false
    }

    #[inline(always)]
    unsafe fn decode_b_panel_i8_256<V: Vectors>(
        first: *const u8,
        geometry: &RowGeometry,
        cols: usize,
        k: usize,
        b_panel: &mut [[u32; 16]],
        b_scales: &mut [[f32; 16]],
    ) {
        #[cfg(target_arch = "x86_64")]
        if V::TIER.vector_bytes() == 64
            && const {
                C::PANEL.is_some()
                    && C::LEAST >= i8::MIN as i32
                    && C::GREATEST <= i8::MAX as i32
                    && Q8_BLOCK % K::UNIT == 0
                    && K::UNIT % 4 == 0
            }
            && k % Q8_BLOCK == 0
            && unsafe {
                tile::decode_b_panel_i8_256_rows8::<C, K, STORAGE, V>(
                    first, geometry, cols, k, b_panel, b_scales,
                )
            }
        {
            return;
        }
        unsafe { decode_b_panel_i8_256_fallback::<Self, V>(first, geometry, cols, k, b_panel, b_scales) }
    }

    #[inline(always)]
    unsafe fn decode<V: Vectors>(row: &Row, p: usize, _k: usize, out: &mut [f32; PACKET]) {
        const { assert!(STORAGE % PACKET == 0, "storage groups of whole packets") };
        let at = At::of::<STORAGE>(row, p);
        let coefficients = unsafe { K::decode::<STORAGE>(at) };
        if C::TRELLIS_RESIDUAL_BITS > 0 {
            let s_hi = coefficients[0].0;
            let s_ptr = at.field(RowPlaneRole::Supers, 1, 8).0;
            let rel_mult = C::TRELLIS_REL_SCALE_FACTOR * unsafe { scales::Ue4m3::read(s_ptr) };
            unsafe { C::trellis_decode_packet_residual::<V>(at, s_hi, rel_mult, out) };
            return;
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            let values = C::neon(at);
            for half in 0..2 {
                let (scale, bias) = coefficients[half];
                let out = out.as_mut_ptr().add(16 * half);
                if K::BIASED {
                    packed_neon::affine_store(values[half], scale, bias, out);
                } else {
                    packed_neon::scaled_store(values[half], scale, out);
                }
            }
        }
        #[cfg(target_arch = "x86_64")]
        if V::TIER.vector_bytes() == 64 {
            use std::arch::x86_64::*;
            // SAFETY: `V::TIER.vector_bytes() == 64` guarantees AVX-512F + FMA.
            unsafe {
                let codes = C::x86(at);
                let lo = _mm256_castsi256_si128(codes);
                let hi = _mm256_extracti128_si256::<1>(codes);
                let v0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo));
                let v1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi));
                let (s0, b0) = coefficients[0];
                let (s1, b1) = coefficients[1];
                let r0 = if K::BIASED {
                    _mm512_fmadd_ps(_mm512_set1_ps(s0), v0, _mm512_set1_ps(b0))
                } else {
                    _mm512_mul_ps(_mm512_set1_ps(s0), v0)
                };
                let r1 = if K::BIASED {
                    _mm512_fmadd_ps(_mm512_set1_ps(s1), v1, _mm512_set1_ps(b1))
                } else {
                    _mm512_mul_ps(_mm512_set1_ps(s1), v1)
                };
                _mm512_storeu_ps(out.as_mut_ptr(), r0);
                _mm512_storeu_ps(out.as_mut_ptr().add(16), r1);
            }
            return;
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let values = unsafe { C::values(at) };
            for half in 0..2 {
                let (scale, bias) = coefficients[half];
                for i in 16 * half..16 * half + 16 {
                    out[i] = if K::BIASED {
                        scale.mul_add(f32::from(values[i]), bias)
                    } else {
                        scale * f32::from(values[i])
                    };
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn dot_q8<const R: usize, const M: usize, V: Vectors>(
        rows: &[Row; R],
        b: usize,
        k: usize,
        x: [&Q8Block; M],
    ) -> [[f32; M]; R] {
        let packets = block_packets(b, k).len();
        unsafe { K::dot_q8::<C, STORAGE, R, M, V>(rows, b, packets, x) }
    }

    #[inline(always)]
    unsafe fn dot_q8_tiles<V: Vectors>(first: *const u8, geometry: &RowGeometry, x: &[Q8Block], k: usize, out: &mut [f32]) -> bool {
        unsafe { K::dot_q8_tiles::<C, V>(first, geometry, x, k, out) }
    }

    const TILED: bool = true;

    #[cfg(test)]
    unsafe fn reference_q8(row: &Row, k: usize, x: &[Q8Block]) -> f32 {
        (0..crate::quant::blocks(k)).fold(0.0, |sum, b| {
            sum + unsafe { K::reference::<C, STORAGE>(row, b, block_packets(b, k).len(), &x[b]) }
        })
    }

    #[inline(always)]
    unsafe fn tile_q8<V: Vectors, const R: usize>(first: *const u8, geometry: &RowGeometry, n: usize, x: &[Q8Tile<R>], m: usize, k: usize, out: &mut [f32]) {
        unsafe { tile::tile::<C, K, STORAGE, V, R>(first, geometry, n, x, m, k, out) }
    }
}

/// A packet's 32 floating codes as exact `f32`s: a floating code component
/// (`registry::ValueCodes::E4m3`), whose values no signed byte holds.
pub trait FloatCodes: Copy + Send + Sync + 'static {
    /// The values of packet `at`, in element order, a NaN code NaN.
    ///
    /// # Safety
    /// `at` is a packet of a row.
    unsafe fn values(at: At) -> [f32; PACKET];
}

/// E4M3 bytes: each code its exact value, its sign kept on a zero, both NaN
/// codes (`S.1111.111`) the registry's one NaN (`f32::NAN`, the canonical
/// NaN its arithmetic gives), which every product with a scale propagates.
/// They are the registry's decoded values (its decode axes' code exponent
/// 0), so a value is one product of the code's value and its scale, as the
/// registry decodes it, under every scale.
#[derive(Clone, Copy, Debug)]
pub struct E4m3;

impl E4m3 {
    const VALUES: [f32; 256] = {
        let mut values = [0.0f32; 256];
        let mut raw = 0;
        while raw < 256 {
            let (exponent, mantissa) = ((raw >> 3) & 15, raw & 7);
            // (8 + m) 2^(e - 10) for a normal code, m 2^-9 for a subnormal
            // one.
            let magnitude = match (exponent, mantissa) {
                (15, 7) => f32::NAN,
                (0, _) => mantissa as f32 * power2(-9),
                _ => ((8 + mantissa) << (exponent - 1)) as f32 * power2(-9),
            };
            values[raw] = if raw >= 128 && !magnitude.is_nan() { -magnitude } else { magnitude };
            raw += 1;
        }
        values
    };
}

impl FloatCodes for E4m3 {
    #[inline(always)]
    unsafe fn values(at: At) -> [f32; PACKET] {
        let codes: [u8; PACKET] = match at.code(RowPlaneRole::Codes) {
            CodeBytes::Packet(bytes) => unsafe { read(bytes) },
            CodeBytes::Lanes(lanes) => unsafe { lane_codes(lanes, 8) },
            CodeBytes::Panel(units) => unsafe { panel_codes(units, 8) },
        };
        codes.map(|code| Self::VALUES[usize::from(code)])
    }
}

/// Packed rows of `STORAGE`-value storage groups whose packets' values are
/// floating codes `C` scaled by coefficients `K`.
#[derive(Clone, Copy, Debug)]
pub struct FloatRows<C, K, const STORAGE: usize>(PhantomData<(C, K)>);

impl<C: FloatCodes, K: Coefficients, const STORAGE: usize> Format for FloatRows<C, K, STORAGE> {
    #[inline(always)]
    unsafe fn decode<V: Vectors>(row: &Row, p: usize, _k: usize, out: &mut [f32; PACKET]) {
        const { assert!(STORAGE % PACKET == 0, "storage groups of whole packets") };
        let at = At::of::<STORAGE>(row, p);
        let coefficients = unsafe { K::decode::<STORAGE>(at) };
        let values = unsafe { C::values(at) };
        for half in 0..2 {
            let (scale, bias) = coefficients[half];
            for i in 16 * half..16 * half + 16 {
                out[i] = if K::BIASED {
                    scale.mul_add(values[i], bias)
                } else {
                    scale * values[i]
                };
            }
        }
    }

    unsafe fn dot_q8<const R: usize, const M: usize, V: Vectors>(
        _rows: &[Row; R],
        _b: usize,
        _k: usize,
        _x: [&Q8Block; M],
    ) -> [[f32; M]; R] {
        unreachable!("floating codes take no int8 form (`forms::cpu_int8`)")
    }
}

/// One quantized dot of tier `L`'s int8 forms, for the machine line's int8
/// probe (assessment's `line_int8`), so the probe issues the instruction the
/// forms do and the tier's dot paths have one owner: `acc` plus, per 32-bit
/// lane, the four products of unsigned weight bytes and signed activation
/// bytes, by `vpdpbusd` (AVX-512 VNNI's EVEX form, AVX-VNNI's VEX form on a
/// tier without it) where the tier has VNNI, else `maddubs` pairs.
///
/// # Safety
/// The caller is compiled with `L`'s features (an `#[inline(always)]` body
/// below its tier boundary).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub unsafe fn quantized_dot<L: Isa>(
    acc: std::arch::x86_64::__m256i,
    weights: std::arch::x86_64::__m256i,
    activations: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    unsafe { packed_x86::dot::<L>(acc, weights, activations) }
}

/// The line's int8 peak on a 512-bit VNNI tier: `vpdpbusd` over whole
/// registers, 64 products an instruction, twice the forms' 256-bit dots.
///
/// # Safety
/// The caller is compiled with `L`'s features, and `L` has AVX-512 VNNI.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub unsafe fn quantized_dot_wide<L: Isa>(
    acc: std::arch::x86_64::__m512i,
    weights: std::arch::x86_64::__m512i,
    activations: std::arch::x86_64::__m512i,
) -> std::arch::x86_64::__m512i {
    debug_assert!(L::TIER.has("avx512vnni"));
    unsafe { std::arch::x86_64::_mm512_dpbusd_epi32(acc, weights, activations) }
}

/// One quantized dot of the NeonDot tier's int8 forms (`sdot`), as
/// [`quantized_dot`] is x86's.
///
/// # Safety
/// The caller is compiled with the NeonDot tier's features.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn quantized_dot_neon(
    acc: std::arch::aarch64::int32x4_t,
    a: std::arch::aarch64::int8x16_t,
    b: std::arch::aarch64::int8x16_t,
) -> std::arch::aarch64::int32x4_t {
    unsafe { packed_neon::sdot(acc, a, b) }
}

/// Register-resident packet decodes and dots on NEON. A packet's values are
/// formed in two vectors in element order and never leave registers. The
/// dots use `sdot`, which only the NeonDot tier's boundaries reach.
#[cfg(target_arch = "aarch64")]
mod packed_neon {
    use std::arch::aarch64::*;

    /// `acc` plus the four-way signed byte dot products of `a` and `b`. It
    /// inlines into the NeonDot tier's boundaries, whose features include
    /// `dotprod`.
    ///
    /// # Safety
    /// The CPU has `dotprod`.
    #[inline]
    #[target_feature(enable = "dotprod")]
    pub(super) unsafe fn sdot(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        // Rust's dot-product intrinsic is not stable yet.
        unsafe {
            std::arch::asm!(
                "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
                acc = inout(vreg) acc,
                a = in(vreg) a,
                b = in(vreg) b,
                options(pure, nomem, nostack, preserves_flags),
            );
        }
        acc
    }

    /// `acc` plus, in lane `j`, the signed byte dot of `a`'s bytes
    /// `4j..4j + 4` with `b`'s bytes `4 LANE..4 LANE + 4`.
    ///
    /// # Safety
    /// The CPU has `dotprod`.
    #[inline]
    #[target_feature(enable = "dotprod")]
    pub(super) unsafe fn sdot_lane<const LANE: i32>(
        mut acc: int32x4_t,
        a: int8x16_t,
        b: int8x16_t,
    ) -> int32x4_t {
        unsafe {
            std::arch::asm!(
                "sdot {acc:v}.4s, {a:v}.16b, {b:v}.4b[{lane}]",
                acc = inout(vreg) acc,
                a = in(vreg) a,
                b = in(vreg) b,
                lane = const LANE,
                options(pure, nomem, nostack, preserves_flags),
            );
        }
        acc
    }

    /// `acc` plus the 2 x 2 matrix of signed byte dots of `a`'s two rows of
    /// eight bytes with `b`'s: lane `2 i + j` adds row `i` of `a` dot row
    /// `j` of `b`.
    ///
    /// # Safety
    /// The CPU has `i8mm`.
    #[inline]
    #[target_feature(enable = "i8mm")]
    pub(super) unsafe fn smmla(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        // Rust's matrix-multiply intrinsic is not stable yet.
        unsafe {
            std::arch::asm!(
                "smmla {acc:v}.4s, {a:v}.16b, {b:v}.16b",
                acc = inout(vreg) acc,
                a = in(vreg) a,
                b = in(vreg) b,
                options(pure, nomem, nostack, preserves_flags),
            );
        }
        acc
    }

    /// The packet's raw `BITS`-bit codes of one row of a rows8 panel from
    /// `units` (`CodeBytes::Panel`), in element order: its 4 bytes of each
    /// of the packet's units gathered, each code's byte selected and
    /// shifted down to its slot.
    #[inline(always)]
    pub(super) unsafe fn panel<const BITS: u32>(units: *const u8) -> [int8x16_t; 2] {
        // Loops, not array helpers: those compile out of line, a call a
        // packet and row.
        let mut words = [0u32; 8];
        for (u, word) in words.iter_mut().enumerate().take(BITS as usize) {
            *word = unsafe { super::read(units.add(32 * u)) };
        }
        unsafe {
            if BITS == 8 {
                return [
                    vreinterpretq_s8_u32(vld1q_u32(words.as_ptr())),
                    vreinterpretq_s8_u32(vld1q_u32(words[4..].as_ptr())),
                ];
            }
            let (index, shift) = const {
                // (A plane of no bits, a component's absent high plane, is never read.)
                let (chunk, mut index, mut shift) = (32 / if BITS == 0 { 8 } else { BITS as usize }, [[0u8; 16]; 2], [[0i8; 16]; 2]);
                let mut c = 0;
                while c < 32 {
                    index[c / 16][c % 16] = (c / chunk * 4 + c % 4) as u8;
                    shift[c / 16][c % 16] = -((c % chunk / 4) as i8 * BITS as i8);
                    c += 1;
                }
                (index, shift)
            };
            let gathered = vld1q_u8(words.as_ptr().cast());
            let mask = vdupq_n_u8(((1u16 << BITS) - 1) as u8);
            let mut halves = [vdupq_n_s8(0); 2];
            for (half, out) in halves.iter_mut().enumerate() {
                let bytes = vqtbl1q_u8(gathered, vld1q_u8(index[half].as_ptr()));
                *out = vreinterpretq_s8_u8(vandq_u8(vshlq_u8(bytes, vld1q_s8(shift[half].as_ptr())), mask));
            }
            halves
        }
    }

    /// Step `step` (four columns) of a rows8 panel span of `BITS`-bit codes
    /// from `units`, rows `4 quad .. 4 quad + 4`: one unit's half, its slot's
    /// codes shifted down.
    #[inline(always)]
    pub(super) unsafe fn panel_step(units: *const u8, step: usize, quad: usize, bits: u32) -> uint8x16_t {
        let slots = 8 / bits as usize;
        unsafe {
            let bytes = vld1q_u8(units.add(32 * (step / slots) + 16 * quad));
            if bits == 8 {
                return bytes;
            }
            let shift = vdupq_n_s8(-((step % slots) as i8 * bits as i8));
            vandq_u8(vshlq_u8(bytes, shift), vdupq_n_u8(((1u16 << bits) - 1) as u8))
        }
    }

    /// Lane masks of four eight-lane entries, as x86's `lane_masks` gives
    /// them: lanes `0..16` then `16..32`.
    #[inline(always)]
    pub(super) unsafe fn lane_masks(bytes: u32) -> [int8x16_t; 2] {
        unsafe {
            let word = vreinterpretq_u8_u32(vdupq_n_u32(bytes));
            let bits = vreinterpretq_u8_u64(vdupq_n_u64(0x8040_2010_0804_0201));
            // (A loop, not an array helper: those compile out of line.)
            let mut masks = [vdupq_n_s8(0); 2];
            for (half, mask) in masks.iter_mut().enumerate() {
                let entries = vcombine_u8(vdup_n_u8(2 * half as u8), vdup_n_u8(2 * half as u8 + 1));
                *mask = vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(word, entries), bits));
            }
            masks
        }
    }

    /// Four rows' sixteen bytes as four vectors of their 4-byte chunks:
    /// vector `c` holds chunk `c` of rows 0..4, a row a lane.
    #[inline(always)]
    pub(super) fn chunks4(rows: [int8x16_t; 4]) -> [int8x16_t; 4] {
        unsafe {
            let [a, b, c, d] = rows.map(|row| vreinterpretq_s32_s8(row));
            let (ab0, ab1) = (vtrn1q_s32(a, b), vtrn2q_s32(a, b));
            let (cd0, cd1) = (vtrn1q_s32(c, d), vtrn2q_s32(c, d));
            let pair = |x: int32x4_t, y: int32x4_t, high: bool| {
                let (x, y) = (vreinterpretq_s64_s32(x), vreinterpretq_s64_s32(y));
                vreinterpretq_s8_s64(if high { vtrn2q_s64(x, y) } else { vtrn1q_s64(x, y) })
            };
            [pair(ab0, cd0, false), pair(ab1, cd1, false), pair(ab0, cd0, true), pair(ab1, cd1, true)]
        }
    }

    /// The 32-value dot of two signed packets.
    ///
    /// # Safety
    /// Both pointers address 32 values, and the CPU has `dotprod`.
    #[inline(always)]
    pub(super) unsafe fn dot32(weights: *const i8, activations: *const i8) -> i32 {
        unsafe {
            let zero = vdupq_n_s32(0);
            let first = sdot(zero, vld1q_s8(weights), vld1q_s8(activations));
            vaddvq_s32(sdot(
                first,
                vld1q_s8(weights.add(16)),
                vld1q_s8(activations.add(16)),
            ))
        }
    }

    /// Sixteen values widened to F32.
    #[inline(always)]
    fn widen(values: int8x16_t) -> [float32x4_t; 4] {
        unsafe {
            let (low, high) = (
                vmovl_s8(vget_low_s8(values)),
                vmovl_s8(vget_high_s8(values)),
            );
            [
                vcvtq_f32_s32(vmovl_s16(vget_low_s16(low))),
                vcvtq_f32_s32(vmovl_s16(vget_high_s16(low))),
                vcvtq_f32_s32(vmovl_s16(vget_low_s16(high))),
                vcvtq_f32_s32(vmovl_s16(vget_high_s16(high))),
            ]
        }
    }

    /// `out[i] = scale * values[i] + bias`, fused, for sixteen values.
    ///
    /// # Safety
    /// `out` addresses 16 values.
    #[inline(always)]
    pub(super) unsafe fn affine_store(values: int8x16_t, scale: f32, bias: f32, out: *mut f32) {
        unsafe {
            let (scale, bias) = (vdupq_n_f32(scale), vdupq_n_f32(bias));
            for (quarter, values) in widen(values).into_iter().enumerate() {
                vst1q_f32(out.add(4 * quarter), vfmaq_f32(bias, values, scale));
            }
        }
    }

    /// `out[i] = scale * values[i]` for sixteen values.
    ///
    /// # Safety
    /// `out` addresses 16 values.
    #[inline(always)]
    pub(super) unsafe fn scaled_store(values: int8x16_t, scale: f32, out: *mut f32) {
        unsafe {
            let scale = vdupq_n_f32(scale);
            for (quarter, values) in widen(values).into_iter().enumerate() {
                vst1q_f32(out.add(4 * quarter), vmulq_f32(scale, values));
            }
        }
    }

    /// Bit `i` of `mask` as the value `2^LOW` in byte `i`.
    #[inline(always)]
    fn high_bits<const LOW: u32>(mask: u16) -> uint8x16_t {
        const BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        unsafe {
            let bytes = vcombine_u8(vdup_n_u8(mask as u8), vdup_n_u8((mask >> 8) as u8));
            vandq_u8(vtstq_u8(bytes, vld1q_u8(BITS.as_ptr())), vdupq_n_u8(1 << LOW))
        }
    }

    /// A packet's codes of a `LOW`-bit low plane (`4 LOW` bytes) in element
    /// order: code `(8 / LOW) i + j` is bits `LOW j ..` of byte `i`, joined
    /// with its bit of `high` (a 1-bit high plane's packet word) at bit
    /// `LOW`. Codes of at most 4 bits are at most 31, so they are also
    /// signed bytes; an 8-bit plane's are its bytes, with no high plane.
    ///
    /// # Safety
    /// `bytes` addresses the packet's `4 LOW` code bytes.
    #[inline(always)]
    pub(super) unsafe fn codes<const LOW: u32>(bytes: *const u8, high: u32) -> [int8x16_t; 2] {
        const { assert!(matches!(LOW, 1 | 2 | 4 | 8), "a 1-, 2-, 4- or 8-bit low plane") };
        unsafe {
            if LOW == 8 {
                let bytes = bytes.cast::<i8>();
                [vld1q_s8(bytes), vld1q_s8(bytes.add(16))]
            } else if LOW == 4 {
                nibbles(bytes, high)
            } else if LOW == 2 {
                crumbs(bytes, high)
            } else {
                bits(bytes, high)
            }
        }
    }

    /// [`codes`] of a 1-bit low plane: code `i` is bit `i` of the packet's
    /// word.
    #[inline(always)]
    unsafe fn bits(bytes: *const u8, high: u32) -> [int8x16_t; 2] {
        unsafe {
            let word = super::read::<u32>(bytes);
            let mut first = high_bits::<0>(word as u16);
            let mut second = high_bits::<0>((word >> 16) as u16);
            if high != 0 {
                first = vorrq_u8(first, high_bits::<1>(high as u16));
                second = vorrq_u8(second, high_bits::<1>((high >> 16) as u16));
            }
            [vreinterpretq_s8_u8(first), vreinterpretq_s8_u8(second)]
        }
    }

    /// [`codes`] of a 4-bit low plane: codes 2i and 2i + 1 are the low and
    /// high nibble of byte i.
    #[inline(always)]
    unsafe fn nibbles(bytes: *const u8, high: u32) -> [int8x16_t; 2] {
        unsafe {
            let packed = vld1q_u8(bytes);
            let low = vandq_u8(packed, vdupq_n_u8(15));
            let upper = vshrq_n_u8(packed, 4);
            let mut first = vzip1q_u8(low, upper);
            let mut second = vzip2q_u8(low, upper);
            if high != 0 {
                first = vorrq_u8(first, high_bits::<4>(high as u16));
                second = vorrq_u8(second, high_bits::<4>((high >> 16) as u16));
            }
            [vreinterpretq_s8_u8(first), vreinterpretq_s8_u8(second)]
        }
    }

    /// [`codes`] of a 2-bit low plane: codes 4i .. 4i + 4 are bits 0, 2, 4
    /// and 6 of byte i, each byte spread to its four codes' lanes and
    /// shifted right by the code's bit.
    #[inline(always)]
    unsafe fn crumbs(bytes: *const u8, high: u32) -> [int8x16_t; 2] {
        const SPREAD: [[u8; 16]; 2] = [
            [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
            [4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7],
        ];
        const SHIFTS: [i8; 16] = [0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6];
        unsafe {
            let packed = vreinterpretq_u8_u64(vld1q_dup_u64(bytes.cast()));
            let shifts = vld1q_s8(SHIFTS.as_ptr());
            let three = vdupq_n_u8(3);
            let [mut first, mut second] = SPREAD.map(|spread| {
                let spread = vqtbl1q_u8(packed, vld1q_u8(spread.as_ptr()));
                vandq_u8(vshlq_u8(spread, shifts), three)
            });
            if high != 0 {
                first = vorrq_u8(first, high_bits::<2>(high as u16));
                second = vorrq_u8(second, high_bits::<2>((high >> 16) as u16));
            }
            [vreinterpretq_s8_u8(first), vreinterpretq_s8_u8(second)]
        }
    }

    /// A packet's codes in element order under a 2-bit high plane: codes 2i
    /// and 2i + 1 join the low and high nibble of byte i with bits 0-1 and
    /// 2-3 of the high plane's nibble i. Codes are at most 63.
    ///
    /// # Safety
    /// `codes` addresses the packet's 16 code bytes and `high` its 8 high
    /// bytes.
    #[inline(always)]
    pub(super) unsafe fn nibbles2(codes: *const u8, high: *const u8) -> [int8x16_t; 2] {
        unsafe {
            let packed = vld1q_u8(codes);
            let high = vld1_u8(high);
            let (low_nibbles, high_nibbles) = (vand_u8(high, vdup_n_u8(15)), vshr_n_u8(high, 4));
            let nibbles = vcombine_u8(
                vzip1_u8(low_nibbles, high_nibbles),
                vzip2_u8(low_nibbles, high_nibbles),
            );
            let even = vorrq_u8(
                vandq_u8(packed, vdupq_n_u8(15)),
                vshlq_n_u8(vandq_u8(nibbles, vdupq_n_u8(3)), 4),
            );
            let odd = vorrq_u8(vshrq_n_u8(packed, 4), vshlq_n_u8(vshrq_n_u8(nibbles, 2), 4));
            [
                vreinterpretq_s8_u8(vzip1q_u8(even, odd)),
                vreinterpretq_s8_u8(vzip2q_u8(even, odd)),
            ]
        }
    }

    use super::{lane_order, Lanes};

    /// Each step's columns in element order, in a table of the four lanes'
    /// bytes (`lane_order`): of the whole k-block for 4-bit codes (a byte a
    /// slot pair), a 1-bit plane (a byte a step) and a 2-bit plane (two
    /// bytes a step), each before its packet's half's steps; of the
    /// packet's steps for 8-bit codes (two bytes a slot pair, before the
    /// row's slot).
    const STEP_ORDER: [u8; 16] = lane_order(4, 0, 1, 1)[0];
    const BYTES: [[u8; 16]; 2] = lane_order(16, 8, 2, 1);
    const ONE_BIT: [[u8; 16]; 2] = lane_order(4, 1, 0, 1);
    const TWO_BITS: [[u8; 16]; 2] = lane_order(8, 2, 1, 2);
    /// Per column, its slot pair's bit of a 1-bit step byte (the pair's
    /// first slot), and its shift in its byte of a 2-bit step word.
    const ONE_BIT_MASKS: [u8; 16] = {
        let mut masks = [0u8; 16];
        let mut k = 0;
        while k < 16 {
            masks[k] = 1 << (2 * super::lane_slot(k).1);
            k += 1;
        }
        masks
    };
    const TWO_BIT_SHIFTS: [i8; 16] = {
        let mut shifts = [0i8; 16];
        let mut k = 0;
        while k < 16 {
            shifts[k] = -4 * (super::lane_slot(k).1 % 2) as i8;
            k += 1;
        }
        shifts
    };

    /// Each step's table indices `order`, at the packet's half (`half`
    /// steps of `step` bytes further).
    #[inline(always)]
    unsafe fn at_half(order: &[[u8; 16]; 2], half: usize, step: u8) -> [uint8x16_t; 2] {
        unsafe {
            let offset = vdupq_n_u8(2 * half as u8 * step);
            [
                vaddq_u8(vld1q_u8(order[0].as_ptr()), offset),
                vaddq_u8(vld1q_u8(order[1].as_ptr()), offset),
            ]
        }
    }

    /// The row's 4-bit codes of an `mma16` codes plane in element order.
    #[inline(always)]
    pub(super) unsafe fn lane_nibbles(lanes: Lanes) -> [int8x16_t; 2] {
        unsafe {
            // Each lane's two steps of the packet, then each step's four
            // lanes (`[t][b]`), in element order.
            let steps = |pair: *const u8| {
                vcombine_u8(vld1_u8(pair.add(8 * lanes.half)), vld1_u8(pair.add(lanes.unit + 8 * lanes.half)))
            };
            let (first, second) = (
                vreinterpretq_u32_u8(steps(lanes.pairs[0])),
                vreinterpretq_u32_u8(steps(lanes.pairs[1])),
            );
            let order = vld1q_u8(STEP_ORDER.as_ptr());
            let bytes = [
                vqtbl1q_u8(vreinterpretq_u8_u32(vuzp1q_u32(first, second)), order),
                vqtbl1q_u8(vreinterpretq_u8_u32(vuzp2q_u32(first, second)), order),
            ];
            let nibble = |bytes: uint8x16_t| {
                if lanes.upper {
                    vshrq_n_u8(bytes, 4)
                } else {
                    vandq_u8(bytes, vdupq_n_u8(15))
                }
            };
            [vreinterpretq_s8_u8(nibble(bytes[0])), vreinterpretq_s8_u8(nibble(bytes[1]))]
        }
    }

    /// The four steps of an `mma16` 4-bit k-block of a row pair, each in
    /// element order, both rows' codes in each byte (row `g` low, `g + 8`
    /// high): the four lanes whole, their four steps transposed.
    #[inline(always)]
    unsafe fn block_steps(lanes: Lanes) -> [uint8x16_t; 4] {
        unsafe {
            let (first, second) = (vld1q_u8_x2(lanes.pairs[0]), vld1q_u8_x2(lanes.pairs[1]));
            let words = |lane: uint8x16_t| vreinterpretq_u32_u8(lane);
            let (l0, l1, l2, l3) = (words(first.0), words(first.1), words(second.0), words(second.1));
            let (even01, odd01) = (vtrn1q_u32(l0, l1), vtrn2q_u32(l0, l1));
            let (even23, odd23) = (vtrn1q_u32(l2, l3), vtrn2q_u32(l2, l3));
            let quads = |words: uint32x4_t| vreinterpretq_u64_u32(words);
            let order = vld1q_u8(STEP_ORDER.as_ptr());
            let step = |low: uint32x4_t, high: uint32x4_t, second: bool| {
                let words = if second {
                    vtrn2q_u64(quads(low), quads(high))
                } else {
                    vtrn1q_u64(quads(low), quads(high))
                };
                vqtbl1q_u8(vreinterpretq_u8_u64(words), order)
            };
            [
                step(even01, even23, false),
                step(odd01, odd23, false),
                step(even01, even23, true),
                step(odd01, odd23, true),
            ]
        }
    }

    /// One row's nibbles of a step's bytes: the low (`g`) or the high
    /// (`g + 8`).
    #[inline(always)]
    fn nibbles_of(bytes: uint8x16_t, upper: bool) -> int8x16_t {
        unsafe {
            vreinterpretq_s8_u8(if upper {
                vshrq_n_u8(bytes, 4)
            } else {
                vandq_u8(bytes, vdupq_n_u8(15))
            })
        }
    }

    /// The row's 4-bit codes of both packets of an `mma16` k-block, each in
    /// element order.
    #[inline(always)]
    pub(super) unsafe fn block_nibbles(lanes: Lanes) -> [[int8x16_t; 2]; 2] {
        let [s0, s1, s2, s3] = unsafe { block_steps(lanes) };
        let row = |step| nibbles_of(step, lanes.upper);
        [[row(s0), row(s1)], [row(s2), row(s3)]]
    }

    /// [`block_nibbles`] of both rows of the pair (`g`, then `g + 8`), the
    /// k-block's bytes read once.
    #[inline(always)]
    pub(super) unsafe fn block_partners(lanes: Lanes) -> [[[int8x16_t; 2]; 2]; 2] {
        let [s0, s1, s2, s3] = unsafe { block_steps(lanes) };
        [false, true].map(|upper| {
            let row = |step| nibbles_of(step, upper);
            [[row(s0), row(s1)], [row(s2), row(s3)]]
        })
    }

    /// The row's `bits`-bit codes (1 or 2) of an `mma16` codes or high plane
    /// in element order.
    #[inline(always)]
    unsafe fn lane_bits(lanes: Lanes, bits: u32) -> [uint8x16_t; 2] {
        unsafe {
            if bits == 1 {
                let table = vcombine_u8(vld1_u8(lanes.pairs[0]), vld1_u8(lanes.pairs[1]));
                let masks = vshlq_u8(vld1q_u8(ONE_BIT_MASKS.as_ptr()), vdupq_n_s8(lanes.upper as i8));
                let one = vdupq_n_u8(1);
                let order = at_half(&ONE_BIT, lanes.half, 1);
                let bit = |order: uint8x16_t| vandq_u8(vtstq_u8(vqtbl1q_u8(table, order), masks), one);
                [bit(order[0]), bit(order[1])]
            } else {
                let table = uint8x16x2_t(vld1q_u8(lanes.pairs[0]), vld1q_u8(lanes.pairs[1]));
                let shifts = vsubq_s8(vld1q_s8(TWO_BIT_SHIFTS.as_ptr()), vdupq_n_s8(2 * lanes.upper as i8));
                let three = vdupq_n_u8(3);
                let order = at_half(&TWO_BITS, lanes.half, 2);
                let pair = |order: uint8x16_t| vandq_u8(vshlq_u8(vqtbl2q_u8(table, order), shifts), three);
                [pair(order[0]), pair(order[1])]
            }
        }
    }

    /// The row's `LOW`-bit codes (1, 2, 4 or 8) of an `mma16` codes plane
    /// in element order.
    #[inline(always)]
    pub(super) unsafe fn lane_codes<const LOW: u32>(lanes: Lanes) -> [int8x16_t; 2] {
        match LOW {
            8 => unsafe { lane_bytes(lanes) },
            4 => unsafe { lane_nibbles(lanes) },
            _ => unsafe { lane_bits(lanes, LOW) }.map(|codes| unsafe { vreinterpretq_s8_u8(codes) }),
        }
    }

    /// `codes` joined at bit `LOW` with the row's `bits`-bit codes (1 or 2)
    /// of an `mma16` high plane.
    #[inline(always)]
    pub(super) unsafe fn with_high<const LOW: u32>(
        codes: [int8x16_t; 2],
        lanes: Lanes,
        bits: u32,
    ) -> [int8x16_t; 2] {
        unsafe {
            let high = lane_bits(lanes, bits);
            let shift = vdupq_n_s8(LOW as i8);
            [0, 1].map(|half| {
                vreinterpretq_s8_u8(vorrq_u8(
                    vreinterpretq_u8_s8(codes[half]),
                    vshlq_u8(high[half], shift),
                ))
            })
        }
    }

    /// The row's 8-bit codes of an `mma16` codes plane in element order.
    #[inline(always)]
    pub(super) unsafe fn lane_bytes(lanes: Lanes) -> [int8x16_t; 2] {
        unsafe {
            let table = uint8x16x4_t(
                vld1q_u8(lanes.lane(0)),
                vld1q_u8(lanes.lane(1)),
                vld1q_u8(lanes.lane(2)),
                vld1q_u8(lanes.lane(3)),
            );
            let upper = vdupq_n_u8(lanes.upper as u8);
            [
                vreinterpretq_s8_u8(vqtbl4q_u8(table, vaddq_u8(vld1q_u8(BYTES[0].as_ptr()), upper))),
                vreinterpretq_s8_u8(vqtbl4q_u8(table, vaddq_u8(vld1q_u8(BYTES[1].as_ptr()), upper))),
            ]
        }
    }
}

/// Per step `s` of a packet of an `mma16` codes plane, each column's index
/// in the lanes' bytes of the packet's steps gathered lane by lane (`lane`
/// bytes a lane, `step` a step): its lane's, its step's, then its slot
/// pair `b`'s `b * numerator / denominator`.
#[cfg_attr(
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64"
    )),
    allow(dead_code)
)]
const fn lane_order(lane: usize, step: usize, numerator: usize, denominator: usize) -> [[u8; 16]; 2] {
    let mut order = [[0u8; 16]; 2];
    let mut s = 0;
    while s < 2 {
        let mut k = 0;
        while k < 16 {
            let (t, b) = lane_slot(k);
            order[s][k] = (t * lane + s * step + b * numerator / denominator) as u8;
            k += 1;
        }
        s += 1;
    }
    order
}

/// Register-resident packet dots for the x86 tiers with 256-bit integer
/// vectors: mode 1 (AVX2) and mode 2 (AVX-512 VNNI on 256-bit registers).
/// A packet's 32 values form one vector in element order and its products
/// stay in eight `i32` lanes until the caller's block ends, so integer sums
/// are exact and independent of the lane order. Only components of a tier
/// whose features cover the mode reach these bodies; they inline into them.
///
/// Weight bytes passed as unsigned are at most 128 (255 to mode 2's `dot`)
/// and activations are quantization codes in `[-127, 127]`, so the AVX2 pair
/// sums of 16-bit products never saturate (`2 * 128 * 127 < 2^15`).
#[cfg(target_arch = "x86_64")]
mod packed_x86 {
    use super::{Codes, Vectors};
    use std::arch::x86_64::*;

    /// x86's products of unsigned weight bytes and signed activation bytes
    /// (at least -127 each: `quant::quantize`).
    #[derive(Clone, Copy)]
    pub(super) enum Products {
        /// `maddubs`: pairs of products into 16-bit lanes, exact for bytes
        /// up to 128 (`2 · 128 · 127 ≤ 32767`).
        Bytes16,
        /// VNNI's `vpdpbusd`: four products into 32-bit lanes, of any byte.
        Dots32,
    }

    impl Products {
        /// The products of tier `V`'s dots.
        pub(super) const fn of<V: Vectors>() -> Self {
            if V::QUANTIZED_DOTS == 2 { Self::Dots32 } else { Self::Bytes16 }
        }

        /// The largest byte the products take.
        const fn greatest(self) -> i32 {
            match self {
                Self::Bytes16 => 128,
                Self::Dots32 => 255,
            }
        }
    }

    /// How every x86 dot takes codes `C` into `products`: the value it
    /// takes them less as unsigned bytes, their least, when their range fits
    /// the products' bytes (each dot then adding back `least Σ a`); `None`
    /// for the sign form, their magnitudes against the activations signed by
    /// the codes.
    pub(super) const fn shift<C: Codes>(products: Products) -> Option<i32> {
        if C::GREATEST - C::LEAST <= products.greatest() { Some(C::LEAST) } else { None }
    }

    /// Lane masks of four eight-lane entries: lane `8e + j` all ones where
    /// bit `j` of byte `e` of `bytes` is set, else zero.
    #[inline(always)]
    pub(super) unsafe fn lane_masks(bytes: u32) -> __m256i {
        unsafe {
            // Byte `e` into the lanes of entry `e` (a shuffle picks within
            // each 128-bit half, both of which hold the word).
            let spread = _mm256_shuffle_epi8(
                _mm256_set1_epi32(bytes as i32),
                _mm256_set_epi64x(0x0303_0303_0303_0303, 0x0202_0202_0202_0202, 0x0101_0101_0101_0101, 0),
            );
            let bits = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
            _mm256_cmpeq_epi8(_mm256_and_si256(spread, bits), bits)
        }
    }

    /// How the x86 row dots (`Hier::dot_rows`) take codes `C` into
    /// `maddubs` products: as [`shift`] says, but magnitudes
    /// (`Codes::MAGNITUDES`) in the sign form, unshifted.
    pub(super) const fn row_shift<C: Codes>() -> Option<i32> {
        if C::MAGNITUDES {
            assert!(-C::LEAST <= Products::Bytes16.greatest() && C::GREATEST <= Products::Bytes16.greatest(), "magnitudes the products take");
            None
        } else {
            shift::<C>(Products::Bytes16)
        }
    }

    /// 32 bytes at `bytes`.
    #[inline(always)]
    pub(super) unsafe fn load(bytes: *const i8) -> __m256i {
        unsafe { _mm256_loadu_si256(bytes.cast()) }
    }

    /// The packet's raw `BITS`-bit codes of one row of a rows8 panel from
    /// `units` (`CodeBytes::Panel`), in element order: its 4 bytes of each
    /// of the packet's units gathered (in both lanes), each code's byte
    /// selected and its four-code lane shifted down to their slot.
    #[inline(always)]
    pub(super) unsafe fn panel<const BITS: u32>(units: *const u8) -> __m256i {
        // Loops, not array helpers: those compile out of line, a call a
        // packet and row.
        let mut words = [0i32; 8];
        for (u, word) in words.iter_mut().enumerate().take(BITS as usize) {
            *word = unsafe { super::read(units.add(32 * u)) };
        }
        unsafe {
            if BITS == 8 {
                return _mm256_loadu_si256(words.as_ptr().cast());
            }
            let (index, shift) = const {
                // (A plane of no bits, a component's absent high plane, is never read.)
                let (chunk, mut index, mut shift) = (32 / if BITS == 0 { 8 } else { BITS as usize }, [0u8; 32], [0i32; 8]);
                let mut c = 0;
                while c < 32 {
                    index[c] = (c / chunk * 4 + c % 4) as u8;
                    shift[c / 4] = (c % chunk / 4) as i32 * BITS as i32;
                    c += 1;
                }
                (index, shift)
            };
            let gathered = _mm256_broadcastsi128_si256(_mm_loadu_si128(words.as_ptr().cast()));
            let bytes = _mm256_shuffle_epi8(gathered, _mm256_loadu_si256(index.as_ptr().cast()));
            let codes = _mm256_srlv_epi32(bytes, _mm256_loadu_si256(shift.as_ptr().cast()));
            _mm256_and_si256(codes, _mm256_set1_epi8(((1u16 << BITS) - 1) as u8 as i8))
        }
    }

    /// Step `step` (four columns) of a rows8 panel span of `BITS`-bit codes
    /// from `units`, the tile's eight rows: one unit, its slot's codes
    /// shifted down.
    #[inline(always)]
    pub(super) unsafe fn panel_step(units: *const u8, step: usize, bits: u32) -> __m256i {
        let slots = 8 / bits as usize;
        unsafe {
            let bytes = _mm256_loadu_si256(units.add(32 * (step / slots)).cast());
            if bits == 8 {
                return bytes;
            }
            let codes = _mm256_srl_epi16(bytes, _mm_cvtsi32_si128((step % slots) as i32 * bits as i32));
            _mm256_and_si256(codes, _mm256_set1_epi8(((1u16 << bits) - 1) as u8 as i8))
        }
    }

    /// `acc` plus, per 32-bit lane, the four products of unsigned weight
    /// bytes `weights` and signed activation bytes `activations`.
    #[inline(always)]
    pub(super) unsafe fn dot<V: crate::isa::Isa>(
        acc: __m256i,
        weights: __m256i,
        activations: __m256i,
    ) -> __m256i {
        unsafe {
            if V::QUANTIZED_DOTS == 2 {
                dpbusd::<V>(acc, weights, activations)
            } else {
                let pairs = _mm256_maddubs_epi16(weights, activations);
                _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)))
            }
        }
    }

    /// VNNI's `vpdpbusd` on a VNNI tier `V`: `acc` plus, per 32-bit lane,
    /// the four products of unsigned bytes `weights` and signed bytes
    /// `activations`. AVX-512 VNNI's EVEX form on a tier with it, else
    /// AVX-VNNI's VEX form (an AVX-512 VNNI part need not have AVX-VNNI).
    #[inline(always)]
    pub(super) unsafe fn dpbusd<V: crate::isa::Isa>(acc: __m256i, weights: __m256i, activations: __m256i) -> __m256i {
        unsafe {
            if V::AVX512_VNNI {
                _mm256_dpbusd_epi32(acc, weights, activations)
            } else {
                _mm256_dpbusd_avx_epi32(acc, weights, activations)
            }
        }
    }

    /// VNNI's `vpdpwssd` on a VNNI tier `V`, as [`dpbusd`]: `acc` plus, per
    /// 32-bit lane, the products of the 16-bit halves of `a` and `b`.
    #[inline(always)]
    pub(super) unsafe fn dpwssd<V: Vectors>(acc: __m256i, a: __m256i, b: __m256i) -> __m256i {
        unsafe {
            if V::AVX512_VNNI {
                _mm256_dpwssd_epi32(acc, a, b)
            } else {
                _mm256_dpwssd_avx_epi32(acc, a, b)
            }
        }
    }

    /// `acc` plus the four-way products of signed weights and activations:
    /// `|w| * (a * sign(w))` is `w * a` exactly, with `|w|` at most 128.
    #[inline(always)]
    pub(super) unsafe fn dot_signed<V: Vectors>(
        acc: __m256i,
        weights: __m256i,
        activations: __m256i,
    ) -> __m256i {
        unsafe {
            dot::<V>(
                acc,
                _mm256_abs_epi8(weights),
                _mm256_sign_epi8(activations, weights),
            )
        }
    }

    /// The products of one packet's codes `weights`, as [`shift`] takes
    /// them (less `least` with `Some(least)`, else in the sign form), with
    /// packet `local` of the activation block `x`.
    #[inline(always)]
    pub(super) unsafe fn product<V: Vectors>(
        weights: __m256i,
        x: &crate::quant::Q8Block,
        local: usize,
        shift: Option<i32>,
    ) -> __m256i {
        unsafe {
            let activations = load(x.codes.as_ptr().add(super::PACKET * local));
            match shift {
                Some(least) => dot::<V>(_mm256_setzero_si256(), operands(weights, least), activations),
                None => dot_signed::<V>(_mm256_setzero_si256(), weights, activations),
            }
        }
    }

    /// Codes `weights` less `least`, as unsigned bytes.
    #[inline(always)]
    pub(super) unsafe fn operands(weights: __m256i, least: i32) -> __m256i {
        unsafe { if least == 0 { weights } else { _mm256_sub_epi8(weights, _mm256_set1_epi8(least as i8)) } }
    }

    /// `acc` plus the pair products of unsigned weights and activations,
    /// each pair multiplied by its 16-bit lane of `scales` (at most 128 in
    /// magnitude, so a lane stays far inside `i32`).
    #[inline(always)]
    pub(super) unsafe fn dot_scaled(
        acc: __m256i,
        weights: __m256i,
        activations: __m256i,
        scales: __m256i,
    ) -> __m256i {
        unsafe {
            let pairs = _mm256_maddubs_epi16(weights, activations);
            _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, scales))
        }
    }

    /// The sum of the eight lanes.
    #[inline(always)]
    pub(super) unsafe fn sum(lanes: __m256i) -> i32 {
        unsafe {
            let half = _mm_add_epi32(
                _mm256_castsi256_si128(lanes),
                _mm256_extracti128_si256::<1>(lanes),
            );
            let pair = _mm_add_epi32(half, _mm_shuffle_epi32::<0b01_00_11_10>(half));
            _mm_cvtsi128_si32(_mm_add_epi32(
                pair,
                _mm_shuffle_epi32::<0b10_11_00_01>(pair),
            ))
        }
    }

    /// Per 128-bit half of four vectors: `[v0 low, v1 low, v2 low, v3 low |
    /// v0 high, v1 high, v2 high, v3 high]`, each the sum of four lanes.
    #[inline(always)]
    pub(super) unsafe fn halves4(v: [__m256i; 4]) -> __m256i {
        unsafe { _mm256_hadd_epi32(_mm256_hadd_epi32(v[0], v[1]), _mm256_hadd_epi32(v[2], v[3])) }
    }

    /// The sums of the low and of the high halves of eight vectors, in
    /// vector order.
    #[inline(always)]
    pub(super) unsafe fn halves8(v: [__m256i; 8]) -> (__m256i, __m256i) {
        unsafe {
            let first = halves4([v[0], v[1], v[2], v[3]]);
            let second = halves4([v[4], v[5], v[6], v[7]]);
            (
                _mm256_permute2x128_si256::<0x20>(first, second),
                _mm256_permute2x128_si256::<0x31>(first, second),
            )
        }
    }

    /// A packet's `4 LOW` bytes of `LOW`-bit codes as 32 codes in element
    /// order: code `(8 / LOW) i + j` is bits `LOW j ..` of byte `i`.
    #[inline(always)]
    pub(super) unsafe fn codes<const LOW: u32>(bytes: *const u8) -> __m256i {
        const { assert!(matches!(LOW, 1 | 2 | 4 | 8), "a 1-, 2-, 4- or 8-bit low plane") };
        unsafe {
            if LOW == 8 {
                load(bytes.cast())
            } else if LOW == 1 {
                // Code i is bit i of the packet's word.
                high_bits::<0>(super::read(bytes))
            } else if LOW == 4 {
                let packed = _mm_loadu_si128(bytes.cast());
                let mask = _mm_set1_epi8(15);
                let low = _mm_and_si128(packed, mask);
                let high = _mm_and_si128(_mm_srli_epi16::<4>(packed), mask);
                _mm256_set_m128i(_mm_unpackhi_epi8(low, high), _mm_unpacklo_epi8(low, high))
            } else {
                // Codes 4i..4i + 4 of byte i: its pairs of bits at 0, 2, 4
                // and 6, interleaved byte by byte, then pair by pair.
                let packed = _mm_loadl_epi64(bytes.cast());
                let three = _mm_set1_epi8(3);
                let pairs = [
                    _mm_and_si128(packed, three),
                    _mm_and_si128(_mm_srli_epi16::<2>(packed), three),
                    _mm_and_si128(_mm_srli_epi16::<4>(packed), three),
                    _mm_and_si128(_mm_srli_epi16::<6>(packed), three),
                ];
                let (first, second) = (
                    _mm_unpacklo_epi8(pairs[0], pairs[1]),
                    _mm_unpacklo_epi8(pairs[2], pairs[3]),
                );
                _mm256_set_m128i(
                    _mm_unpackhi_epi16(first, second),
                    _mm_unpacklo_epi16(first, second),
                )
            }
        }
    }

    /// Bit `i` of `mask` as the value `2^LOW` in byte `i`.
    #[inline(always)]
    unsafe fn high_bits<const LOW: u32>(mask: u32) -> __m256i {
        unsafe {
            let spread = _mm256_shuffle_epi8(
                _mm256_set1_epi32(mask as i32),
                _mm256_setr_epi8(
                    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3,
                    3, 3, 3, 3, 3, 3,
                ),
            );
            let bits = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
            let set = _mm256_cmpeq_epi8(_mm256_and_si256(spread, bits), bits);
            _mm256_and_si256(set, _mm256_set1_epi8(1 << LOW))
        }
    }

    /// A packet's `LOW`-bit codes ([`codes`]), each joined with its bit of
    /// `high` (a 1-bit high plane's packet word) at bit `LOW`.
    #[inline(always)]
    pub(super) unsafe fn codes1<const LOW: u32>(bytes: *const u8, high: u32) -> __m256i {
        unsafe { _mm256_or_si256(codes::<LOW>(bytes), high_bits::<LOW>(high)) }
    }

    /// A packet's codes under a 2-bit high plane: codes 2i and 2i + 1 join
    /// the low and high nibble of byte i with bits 0-1 and 2-3 of the high
    /// plane's nibble i.
    #[inline(always)]
    pub(super) unsafe fn nibbles2(codes: *const u8, high: *const u8) -> __m256i {
        unsafe {
            let packed = _mm_loadu_si128(codes.cast());
            let high = _mm_loadl_epi64(high.cast());
            let fifteen = _mm_set1_epi8(15);
            let nibbles = _mm_unpacklo_epi8(
                _mm_and_si128(high, fifteen),
                _mm_and_si128(_mm_srli_epi16::<4>(high), fifteen),
            );
            let three = _mm_set1_epi8(3);
            let even = _mm_or_si128(
                _mm_and_si128(packed, fifteen),
                _mm_slli_epi16::<4>(_mm_and_si128(nibbles, three)),
            );
            let odd = _mm_or_si128(
                _mm_and_si128(_mm_srli_epi16::<4>(packed), fifteen),
                _mm_slli_epi16::<4>(_mm_and_si128(_mm_srli_epi16::<2>(nibbles), three)),
            );
            _mm256_set_m128i(_mm_unpackhi_epi8(even, odd), _mm_unpacklo_epi8(even, odd))
        }
    }

    use super::{lane_order, Lanes};

    /// Per half (step `s`), each column's index in a half of the lanes'
    /// step words gathered step by step (`steps`); in a lane's two step
    /// words broadcast (a 1-bit plane), or its four (a 2-bit plane); and in
    /// a lane's two step words of eight bytes, a slot pair's first byte
    /// (8-bit codes: the step's four slots of the row, then the next
    /// step's, `SELECT`).
    const STEPS: [u8; 32] = halves(lane_order(4, 0, 1, 1));
    const ONE_BIT: [u8; 32] = halves(lane_order(2, 1, 0, 1));
    const TWO_BITS: [u8; 32] = halves(lane_order(4, 2, 1, 2));
    const SELECT: [u8; 32] = {
        let mut select = [0x80u8; 32];
        let mut at = 0;
        while at < 8 {
            let (s, b) = (at / 4, at % 4);
            select[at] = (s * 8 + 2 * b) as u8;
            select[16 + at] = select[at];
            at += 1;
        }
        select
    };
    /// Per column, its slot pair's bit of a 1-bit step byte, and whether
    /// its code is in the high nibble of its byte of a 2-bit step word.
    const ONE_BIT_MASKS: [u8; 32] = {
        let mut masks = [0u8; 32];
        let mut at = 0;
        while at < 32 {
            masks[at] = 1 << (2 * super::lane_slot(at % 16).1);
            at += 1;
        }
        masks
    };
    const TWO_BIT_HIGH: [u8; 32] = {
        let mut high = [0u8; 32];
        let mut at = 0;
        while at < 32 {
            high[at] = if super::lane_slot(at % 16).1 % 2 == 1 { 0x80 } else { 0 };
            at += 1;
        }
        high
    };

    /// Two 16-entry orders as the halves of one.
    const fn halves(order: [[u8; 16]; 2]) -> [u8; 32] {
        let mut both = [0u8; 32];
        let mut at = 0;
        while at < 16 {
            both[at] = order[0][at];
            both[16 + at] = order[1][at];
            at += 1;
        }
        both
    }

    #[inline(always)]
    unsafe fn constant(bytes: &[u8; 32]) -> __m256i {
        unsafe { _mm256_loadu_si256(bytes.as_ptr().cast()) }
    }

    /// The packet's steps of lane `t`, as `T`.
    #[inline(always)]
    unsafe fn lane<T: Copy>(lanes: Lanes, t: usize) -> T {
        unsafe { lanes.lane(t).cast::<T>().read_unaligned() }
    }

    /// Step words of four bytes, lane by lane (`[t0 s0, t0 s1, t1 s0, ..]`),
    /// as the packet's columns in element order: step 0's words of every
    /// lane in the low half, step 1's in the high, each half reordered
    /// (`STEPS`).
    #[inline(always)]
    unsafe fn steps(words: __m256i, order: __m256i) -> __m256i {
        unsafe { _mm256_shuffle_epi8(_mm256_permutevar8x32_epi32(words, order), constant(&STEPS)) }
    }

    /// Both packets of an `mma16` 4-bit k-block of a row pair, each in
    /// element order, both rows' codes in each byte (row `g` low, `g + 8`
    /// high): the four lanes whole, each step's words gathered.
    #[inline(always)]
    unsafe fn block_packets(lanes: Lanes) -> [__m256i; 2] {
        unsafe {
            // [t0 | t1] and [t2 | t3], each lane's four step words; then
            // per half of the k-block [t0 s, t2 s, t0 s', t2 s' | t1 ..].
            let first = _mm256_loadu_si256(lanes.pairs[0].cast());
            let second = _mm256_loadu_si256(lanes.pairs[1].cast());
            let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
            [
                steps(_mm256_unpacklo_epi32(first, second), order),
                steps(_mm256_unpackhi_epi32(first, second), order),
            ]
        }
    }

    /// One row's nibbles of a packet's bytes: the low (`g`) or the high
    /// (`g + 8`).
    #[inline(always)]
    unsafe fn nibbles_of(bytes: __m256i, upper: bool) -> __m256i {
        unsafe {
            let count = _mm_cvtsi32_si128(4 * upper as i32);
            _mm256_and_si256(_mm256_srl_epi16(bytes, count), _mm256_set1_epi8(15))
        }
    }

    /// The row's 4-bit codes of both packets of an `mma16` k-block, each in
    /// element order.
    #[inline(always)]
    pub(super) unsafe fn block_nibbles(lanes: Lanes) -> [__m256i; 2] {
        unsafe {
            let [first, second] = block_packets(lanes);
            [nibbles_of(first, lanes.upper), nibbles_of(second, lanes.upper)]
        }
    }

    /// [`block_nibbles`] of both rows of the pair (`g`, then `g + 8`), the
    /// k-block's bytes read once.
    #[inline(always)]
    pub(super) unsafe fn block_partners(lanes: Lanes) -> [[__m256i; 2]; 2] {
        unsafe {
            let [first, second] = block_packets(lanes);
            [
                [nibbles_of(first, false), nibbles_of(second, false)],
                [nibbles_of(first, true), nibbles_of(second, true)],
            ]
        }
    }

    /// Both packets of an `mma16` 2-bit k-block of a row pair, each shuffled
    /// into element-order bytes (each byte holding both rows `g` and `g + 8`,
    /// at bits 0..2 / 2..4 for even slot pairs and bits 4..6 / 6..8 for odd):
    /// two 128-bit loads for all four lanes instead of eight scalar loads.
    #[inline(always)]
    unsafe fn block_two_bits_bytes(lanes: Lanes) -> [__m256i; 2] {
        unsafe {
            // `first` = [t0_p0, t0_p1, t1_p0, t1_p1]; `second` = [t2_p0, t2_p1, t3_p0, t3_p1].
            let first = _mm_castsi128_ps(_mm_loadu_si128(lanes.pairs[0].cast()));
            let second = _mm_castsi128_ps(_mm_loadu_si128(lanes.pairs[1].cast()));
            let p0 = _mm_castps_si128(_mm_shuffle_ps::<0x88>(first, second));
            let p1 = _mm_castps_si128(_mm_shuffle_ps::<0xDD>(first, second));
            let order = constant(&TWO_BITS);
            [
                _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(p0), order),
                _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(p1), order),
            ]
        }
    }

    /// One row's 2-bit codes of a packet's shuffled bytes (`block_two_bits_bytes`):
    /// row `g` (`UPPER == false`) or row `g + 8` (`UPPER == true`).
    #[inline(always)]
    unsafe fn two_bits_of<const UPPER: bool>(bytes: __m256i) -> __m256i {
        unsafe {
            let (low, high) = if UPPER {
                (_mm256_srli_epi16::<2>(bytes), _mm256_srli_epi16::<6>(bytes))
            } else {
                (bytes, _mm256_srli_epi16::<4>(bytes))
            };
            let picked = _mm256_blendv_epi8(low, high, constant(&TWO_BIT_HIGH));
            _mm256_and_si256(picked, _mm256_set1_epi8(3))
        }
    }

    /// The row's 2-bit codes of both packets of an `mma16` k-block, each in
    /// element order.
    #[inline(always)]
    pub(super) unsafe fn block_two_bits(lanes: Lanes) -> [__m256i; 2] {
        unsafe {
            let [first, second] = block_two_bits_bytes(lanes);
            if lanes.upper {
                [two_bits_of::<true>(first), two_bits_of::<true>(second)]
            } else {
                [two_bits_of::<false>(first), two_bits_of::<false>(second)]
            }
        }
    }

    /// [`block_two_bits`] of both rows of the pair (`g`, then `g + 8`), the
    /// k-block's bytes read once.
    #[inline(always)]
    pub(super) unsafe fn block_two_bits_partners(lanes: Lanes) -> [[__m256i; 2]; 2] {
        unsafe {
            let [first, second] = block_two_bits_bytes(lanes);
            [
                [two_bits_of::<false>(first), two_bits_of::<false>(second)],
                [two_bits_of::<true>(first), two_bits_of::<true>(second)],
            ]
        }
    }

    /// The row's 4-bit codes of an `mma16` codes plane in element order.
    #[inline(always)]
    pub(super) unsafe fn lane_nibbles(lanes: Lanes) -> __m256i {
        unsafe {
            // Lanes 0 and 1, and 2 and 3, whole; each lane's half of its
            // steps a quadword: [t0, t2 | t1, t3].
            let first = _mm256_loadu_si256(lanes.pairs[0].cast());
            let second = _mm256_loadu_si256(lanes.pairs[1].cast());
            let words = if lanes.half == 0 {
                _mm256_unpacklo_epi64(first, second)
            } else {
                _mm256_unpackhi_epi64(first, second)
            };
            let shifted = _mm256_srl_epi16(words, _mm_cvtsi32_si128(4 * lanes.upper as i32));
            let nibbles = _mm256_and_si256(shifted, _mm256_set1_epi8(15));
            steps(nibbles, _mm256_setr_epi32(0, 4, 2, 6, 1, 5, 3, 7))
        }
    }

    /// The row's `bits`-bit codes (1 or 2) of an `mma16` codes or high plane
    /// in element order.
    #[inline(always)]
    unsafe fn lane_bits(lanes: Lanes, bits: u32) -> __m256i {
        unsafe {
            if bits == 1 {
                let word = u64::from(lane::<u16>(lanes, 0))
                    | (u64::from(lane::<u16>(lanes, 1)) << 16)
                    | (u64::from(lane::<u16>(lanes, 2)) << 32)
                    | (u64::from(lane::<u16>(lanes, 3)) << 48);
                let bytes = _mm256_shuffle_epi8(_mm256_set1_epi64x(word as i64), constant(&ONE_BIT));
                let base = constant(&ONE_BIT_MASKS);
                let masks = if lanes.upper { _mm256_add_epi8(base, base) } else { base };
                let set = _mm256_cmpeq_epi8(_mm256_and_si256(bytes, masks), masks);
                _mm256_and_si256(set, _mm256_set1_epi8(1))
            } else {
                let words = _mm_setr_epi32(
                    lane::<i32>(lanes, 0),
                    lane::<i32>(lanes, 1),
                    lane::<i32>(lanes, 2),
                    lane::<i32>(lanes, 3),
                );
                let bytes = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(words), constant(&TWO_BITS));
                let shift = 2 * lanes.upper as i32;
                let low = _mm256_srl_epi16(bytes, _mm_cvtsi32_si128(shift));
                let high = _mm256_srl_epi16(bytes, _mm_cvtsi32_si128(shift + 4));
                let picked = _mm256_blendv_epi8(low, high, constant(&TWO_BIT_HIGH));
                _mm256_and_si256(picked, _mm256_set1_epi8(3))
            }
        }
    }

    /// The row's `LOW`-bit codes (1, 2, 4 or 8) of an `mma16` codes plane
    /// in element order.
    #[inline(always)]
    pub(super) unsafe fn lane_codes<const LOW: u32>(lanes: Lanes) -> __m256i {
        match LOW {
            8 => unsafe { lane_bytes(lanes) },
            4 => unsafe { lane_nibbles(lanes) },
            _ => unsafe { lane_bits(lanes, LOW) },
        }
    }

    /// `codes` joined at bit `LOW` with the row's `bits`-bit codes (1 or 2)
    /// of an `mma16` high plane: each at most 3, so no shift crosses its
    /// byte.
    #[inline(always)]
    pub(super) unsafe fn with_high<const LOW: u32>(codes: __m256i, lanes: Lanes, bits: u32) -> __m256i {
        unsafe {
            let high = _mm256_sll_epi16(lane_bits(lanes, bits), _mm_cvtsi32_si128(LOW as i32));
            _mm256_or_si256(codes, high)
        }
    }

    /// The row's 8-bit codes of an `mma16` codes plane in element order.
    #[inline(always)]
    pub(super) unsafe fn lane_bytes(lanes: Lanes) -> __m256i {
        unsafe {
            let select = _mm256_add_epi8(constant(&SELECT), _mm256_set1_epi8(lanes.upper as i8));
            let (first, second) = (
                _mm256_loadu2_m128i(lanes.lane(1).cast(), lanes.lane(0).cast()),
                _mm256_loadu2_m128i(lanes.lane(3).cast(), lanes.lane(2).cast()),
            );
            let (first, second) = (
                _mm256_shuffle_epi8(first, select),
                _mm256_shuffle_epi8(second, select),
            );
            steps(
                _mm256_unpacklo_epi64(first, second),
                _mm256_setr_epi32(0, 4, 2, 6, 1, 5, 3, 7),
            )
        }
    }
}

/// Integer dot of 32 signed weight values and signed activation codes.
#[inline(always)]
fn dot_i8_i8<V: Vectors>(weights: &[i8; 32], activations: &[i8; 32]) -> i32 {
    #[cfg(target_arch = "x86_64")]
    if V::QUANTIZED_DOTS >= 1 {
        return unsafe {
            let (w, a) = (
                packed_x86::load(weights.as_ptr()),
                packed_x86::load(activations.as_ptr()),
            );
            packed_x86::sum(packed_x86::dot_signed::<V>(
                std::arch::x86_64::_mm256_setzero_si256(),
                w,
                a,
            ))
        };
    }
    #[cfg(target_arch = "aarch64")]
    if V::QUANTIZED_DOTS >= 1 {
        return unsafe { packed_neon::dot32(weights.as_ptr(), activations.as_ptr()) };
    }
    #[allow(unreachable_code)]
    weights
        .iter()
        .zip(activations)
        .map(|(w, a)| i32::from(*w) * i32::from(*a))
        .sum()
}

#[inline(always)]
unsafe fn read<T: Copy>(pointer: *const u8) -> T {
    unsafe { pointer.cast::<T>().read_unaligned() }
}

/// The body of the row-decode component: the `k` values of one row.
///
/// # Safety
/// `row` addresses a row of `W` with `geometry` and `k` values; `out` holds
/// at least `k` values.
#[inline(always)]
pub unsafe fn decode_row<W: Format, V: Vectors>(
    row: *const u8,
    geometry: &RowGeometry,
    k: usize,
    out: &mut [f32],
) {
    let out = &mut out[..k];
    let row = geometry.row(row);
    if unsafe { W::decode_row_fast::<V>(&row, k, out) } {
        return;
    }
    let mut storage = V::ZERO;
    let packet = V::packet(&mut storage);
    for (p, chunk) in out.chunks_mut(PACKET).enumerate() {
        unsafe { W::decode::<V>(&row, p, k, packet) };
        chunk.copy_from_slice(&packet[..chunk.len()]);
    }
}

/// Fallback panel decode for non-`rows8` formats or `k % 256 != 0`: decodes
/// one 256-value group at a time into a 4 KiB L1-resident stack buffer and
/// writes the transposed AMX-INT8 B-panel directly (`[step][col 0..16][4 i8]`).
///
/// # Safety
/// `first` addresses `cols` (`<= 16`) rows of `W` with `geometry` and `k` values;
/// `b_panel.len() >= k.div_ceil(64) * 16` and `b_scales.len() >= k.div_ceil(256)`.
#[inline(always)]
pub unsafe fn decode_b_panel_i8_256_fallback<W: Format, V: Vectors>(
    first: *const u8,
    geometry: &RowGeometry,
    cols: usize,
    k: usize,
    b_panel: &mut [[u32; 16]],
    b_scales: &mut [[f32; 16]],
) {
    const GROUP: usize = 256;
    const PACKETS_PER_GROUP: usize = GROUP / PACKET;
    #[repr(C, align(64))]
    struct GroupBuf([f32; GROUP]);

    debug_assert!(cols <= 16);
    let n_groups = k.div_ceil(GROUP);
    let total_steps = k.div_ceil(64) * 16;
    let mut buf = GroupBuf([0.0f32; GROUP]);
    let mut group_words = [[0u32; 64]; 16];

    for s in &mut b_scales[..n_groups] {
        *s = [0.0; 16];
    }

    for g in 0..n_groups {
        let g_start = g * GROUP;
        let g_end = (g_start + GROUP).min(k);
        let g_len = g_end - g_start;
        let step_start = g * 64;
        let step_count = (total_steps - step_start).min(64);
        let g_pad_len = step_count * 4;
        let p_base = g * PACKETS_PER_GROUP;
        let p_count = g_len.div_ceil(PACKET);

        for r in 0..cols {
            let row = geometry.row(unsafe { first.add(r * geometry.stride) });
            for p in 0..p_count {
                let slot = unsafe {
                    &mut *buf.0.as_mut_ptr().add(p * PACKET).cast::<[f32; PACKET]>()
                };
                unsafe { W::decode::<V>(&row, p_base + p, k, slot) };
            }
            let dst = group_words[r].as_mut_ptr().cast::<u8>();

            #[cfg(target_arch = "x86_64")]
            if V::TIER.vector_bytes() == 64 && g_len == GROUP {
                use std::arch::x86_64::*;
                // SAFETY: `V::TIER.vector_bytes() == 64` guarantees AVX-512F.
                unsafe {
                    let abs_mask = _mm512_set1_epi32(0x7fff_ffffu32 as i32);
                    let vinf = _mm512_set1_ps(f32::INFINITY);
                    let mut vs = [_mm512_setzero_ps(); 16];
                    let mut vmax0 = _mm512_setzero_ps();
                    let mut vmax1 = _mm512_setzero_ps();
                    let mut nonfinite: u16 = 0;
                    for i in 0..8 {
                        let a = _mm512_load_ps(buf.0.as_ptr().add(i * 32));
                        let b = _mm512_load_ps(buf.0.as_ptr().add(i * 32 + 16));
                        vs[i * 2] = a;
                        vs[i * 2 + 1] = b;
                        let aa = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(a), abs_mask));
                        let ab = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(b), abs_mask));
                        nonfinite |= _mm512_cmp_ps_mask::<_CMP_NLT_UQ>(aa, vinf);
                        nonfinite |= _mm512_cmp_ps_mask::<_CMP_NLT_UQ>(ab, vinf);
                        vmax0 = _mm512_max_ps(vmax0, aa);
                        vmax1 = _mm512_max_ps(vmax1, ab);
                    }
                    let gmax = _mm512_reduce_max_ps(_mm512_max_ps(vmax0, vmax1));
                    if nonfinite != 0 || gmax == 0.0 {
                        b_scales[g][r] = if nonfinite != 0 { f32::NAN } else { 0.0 };
                        std::ptr::write_bytes(dst, 0, g_pad_len);
                        continue;
                    }
                    b_scales[g][r] = gmax / 127.0;
                    let vinv = _mm512_set1_ps(127.0 / gmax);
                    for (i, &v) in vs.iter().enumerate() {
                        let vi = _mm512_cvtps_epi32(_mm512_mul_ps(v, vinv));
                        let vb = _mm512_cvtsepi32_epi8(vi);
                        _mm_storeu_si128(dst.add(i * 16).cast::<__m128i>(), vb);
                    }
                }
                continue;
            }

            let mut gmax = 0.0f32;
            let mut has_nonfinite = false;
            for &v in &buf.0[..g_len] {
                if !v.is_finite() {
                    has_nonfinite = true;
                }
                gmax = gmax.max(v.abs());
            }
            if has_nonfinite || gmax == 0.0 {
                b_scales[g][r] = if has_nonfinite { f32::NAN } else { 0.0 };
                unsafe { std::ptr::write_bytes(dst, 0, g_pad_len) };
                continue;
            }
            b_scales[g][r] = gmax / 127.0;
            let inv = 127.0 / gmax;
            for i in 0..g_len {
                let q = (buf.0[i] * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
                unsafe { *dst.add(i) = q as u8 };
            }
            if g_len < g_pad_len {
                unsafe { std::ptr::write_bytes(dst.add(g_len), 0, g_pad_len - g_len) };
            }
        }
        for r in cols..16 {
            group_words[r][..step_count].fill(0);
        }
        for s in 0..step_count {
            let out = &mut b_panel[step_start + s];
            for r in 0..16 {
                out[r] = group_words[r][s];
            }
        }
    }
}

/// `lanes` plus the products of a packet's values and activations, value
/// `i` fused into lane `i % LANES` in index order: the tier's vector
/// multiply-adds where it has them, so the accumulation is the same
/// instructions in every component.
#[inline(always)]
unsafe fn accumulate<V: Vectors>(
    lanes: &mut [f32; LANES],
    values: &[f32; PACKET],
    x: &[f32; PACKET],
) {
    const { assert!(LANES == 8 && PACKET % LANES == 0, "a lane vector of eight") };
    #[cfg(target_arch = "x86_64")]
    if V::QUANTIZED_DOTS >= 1 {
        use std::arch::x86_64::*;
        unsafe {
            let mut sum = _mm256_loadu_ps(lanes.as_ptr());
            for chunk in 0..PACKET / LANES {
                let at = LANES * chunk;
                sum = _mm256_fmadd_ps(
                    _mm256_loadu_ps(values.as_ptr().add(at)),
                    _mm256_loadu_ps(x.as_ptr().add(at)),
                    sum,
                );
            }
            _mm256_storeu_ps(lanes.as_mut_ptr(), sum);
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let (mut low, mut high) = (vld1q_f32(lanes.as_ptr()), vld1q_f32(lanes.as_ptr().add(4)));
        for chunk in 0..PACKET / LANES {
            let at = LANES * chunk;
            low = vfmaq_f32(
                low,
                vld1q_f32(values.as_ptr().add(at)),
                vld1q_f32(x.as_ptr().add(at)),
            );
            high = vfmaq_f32(
                high,
                vld1q_f32(values.as_ptr().add(at + 4)),
                vld1q_f32(x.as_ptr().add(at + 4)),
            );
        }
        vst1q_f32(lanes.as_mut_ptr(), low);
        vst1q_f32(lanes.as_mut_ptr().add(4), high);
    }
    #[cfg(not(target_arch = "aarch64"))]
    for chunk in 0..PACKET / LANES {
        for lane in 0..LANES {
            let i = chunk * LANES + lane;
            lanes[lane] = values[i].mul_add(x[i], lanes[lane]);
        }
    }
}

/// The body of the dot component: rows `0..R` (from `rows`, `geometry.stride`
/// apart) against the `k` values of `x`.
///
/// # Safety
/// `rows` addresses `R` rows of `W` with `geometry` and `k` values.
#[inline(always)]
pub unsafe fn dot_rows<W: Format, const R: usize, V: Vectors>(
    rows: *const u8,
    geometry: &RowGeometry,
    x: &[f32],
    k: usize,
) -> [f32; R] {
    let x = &x[..k];
    let mut lanes = [[0.0f32; LANES]; R];
    // One packet buffer, consumed by its row before the next row decodes:
    // with every row's packet live at once, x86 vectorizers transpose the
    // accumulation across rows into a gather per multiply-add.
    let mut storage = V::ZERO;
    let packet = V::packet(&mut storage);
    let rows =
        geometry.rows::<R>(rows);
    let full = k / PACKET;
    for p in 0..full {
        let xs: &[f32; PACKET] = x[p * PACKET..(p + 1) * PACKET]
            .try_into()
            .expect("a whole packet");
        for (r, lanes) in lanes.iter_mut().enumerate() {
            unsafe { W::dot_packet::<V>(&rows[r], p, k, lanes, xs, packet) };
        }
    }
    let tail = k - full * PACKET;
    if tail > 0 {
        let xs = &x[full * PACKET..];
        for (r, lanes) in lanes.iter_mut().enumerate() {
            unsafe { W::decode::<V>(&rows[r], full, k, packet) };
            for (i, value) in xs.iter().enumerate() {
                lanes[i % LANES] = packet[i].mul_add(*value, lanes[i % LANES]);
            }
        }
    }
    lanes.map(combine)
}

/// `dot_q8_rows`'s sums for `rows8` rows of an element with the tile form,
/// in `out` (`[a n + r]` for the `n` rows and `m` activation rows), each
/// activation row a strip of one: every row block of the span in one call.
///
/// # Safety
/// As [`dot_q8_rows`], with `out` holding `m * n` sums and the rows
/// `rows8` rows of `W`, which has the tile form (`Format::TILED`).
#[inline(always)]
pub unsafe fn dot_q8_tile<W: Format, V: Vectors>(
    rows: *const u8,
    geometry: &RowGeometry,
    n: usize,
    x: &[Q8Block],
    m: usize,
    k: usize,
    out: &mut [f32],
) {
    let x = Q8Block::as_tiles(&x[..m * crate::quant::blocks(k)]);
    unsafe { W::tile_q8::<V, 1>(rows, geometry, n, x, m, k, out) };
}

/// The body of the quantized dot component: rows `0..R` (from `rows`,
/// `geometry.stride` apart) of `k` values against the `M` activation rows
/// quantized into `x` (`quant::blocks(k)` blocks each, row after row),
/// activation-major: `[m][r]` accumulates row `r`'s block dots with
/// activation row `m` in block order. One pass over the weight rows decodes
/// every block's codes and coefficients once for all `M`
/// ([`Format::dot_q8`]), whose sums are the same for every `M`: so every
/// activation row's sums are the ones it has alone.
///
/// # Safety
/// `rows` addresses `R` rows of `W` with `geometry` and `k` values, and `x`
/// holds `quant::blocks(k)` blocks of each of `M` activation rows.
#[inline(always)]
pub unsafe fn dot_q8_rows<W: Format, const R: usize, const M: usize, V: Vectors>(
    rows: *const u8,
    geometry: &RowGeometry,
    x: &[Q8Block],
    k: usize,
) -> [[f32; R]; M] {
    let blocks = crate::quant::blocks(k);
    let mut sums = [[0.0f32; R]; M];
    // Loops, not `array::from_fn`: a closure is a type of its own, so each
    // would instantiate the std helpers once for every format, tier and shape.
    const { assert!(M >= 1, "at least one activation row") };
    let mut x_rows: [&[Q8Block]; M] = [&x[..blocks]; M];
    for (m, row) in x_rows.iter_mut().enumerate() {
        *row = &x[m * blocks..(m + 1) * blocks];
    }
    let x = x_rows;
    if (R == 16 || W::IS_TRELLIS) && M == 1 && unsafe { W::dot_q8_tiles::<V>(rows, geometry, x[0], k, &mut sums[0]) } {
        return sums;
    }
    let rows = geometry.rows::<R>(rows);
    for b in 0..blocks {
        let mut block = [&x[0][b]; M];
        for (m, block) in block.iter_mut().enumerate() {
            *block = &x[m][b];
        }
        let values = unsafe { W::dot_q8::<R, M, V>(&rows, b, k, block) };
        for (r, values) in values.iter().enumerate() {
            for (sums, value) in sums.iter_mut().zip(values) {
                sums[r] += value;
            }
        }
    }
    sums
}

#[cfg(test)]
mod tests {
    use crate::components::{elements, resolve};
    use crate::isa::Tier;
    use seismic_lang::registry::{self, CodingAxes, Layout, RepresentationKind, RowPlaneRole};

    /// Every packed weight element decodes rows of random codes to exactly
    /// the registry's decode of the same bytes.
    #[test]
    fn packed_decode_matches_the_registry() {
        use seismic_lang::interp::TensorData;
        let tier = Tier::detected().unwrap();
        // Each element's first mismatch.
        let mut mismatches = Vec::new();
        'element: for name in elements() {
            let id = registry::representation(name).unwrap();
            let info = registry::representation_info(id);
            let RepresentationKind::PackedRows(layout) = &info.kind else {
                continue;
            };
            if info.layout != Layout::Rows16 {
                continue;
            }
            let kernels = resolve(tier, id).unwrap();
            let axes = registry::decode_axes(id).unwrap();
            let encoding = match axes.coding {
                CodingAxes::Direct { scale, .. } => scale,
                CodingAxes::Hierarchical { factor, .. } => factor,
            };
            let group = layout.group() as usize;
            // Also the Gemma K = 704 and the Nemotron K = 2688 where whole
            // storage groups make them.
            let lengths = [1, 3, 10].map(|groups| groups * group);
            for k in lengths
                .into_iter()
                .chain([704, 2688].into_iter().filter(|k| k % group == 0))
            {
                let geometry = super::RowGeometry::of(info, k, 0);
                let rows = 3;
                let mut state = 0x2545_f491_4f6c_dd1du64 ^ k as u64;
                let mut data = (0..rows * geometry.stride)
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        (state >> 24) as u8
                    })
                    .collect::<Vec<_>>();
                // Finite coefficients: moderate floats (random f16 and f32
                // bytes would be NaN or overflow), and every finite code of
                // the scale codes.
                let supers = RowPlaneRole::Supers as usize;
                let bytes = layout.row_groups(k as u64).unwrap() as usize * geometry.groups[supers];
                for row in 0..rows {
                    let start = row * geometry.stride + geometry.offsets[supers];
                    let plane = &mut data[start..start + bytes];
                    crate::element::finite_scales(plane, encoding, true);
                }
                let reference = TensorData::encoded(id, vec![rows, k], data.clone())
                    .unwrap()
                    .values()
                    .unwrap();
                let mut out = vec![0.0f32; k];
                for row in 0..rows {
                    unsafe {
                        kernels.decode(
                            data.as_ptr().add(row * geometry.stride),
                            &geometry,
                            k,
                            &mut out,
                        )
                    };
                    // Equal values, a NaN bit for bit the registry's (its
                    // one canonical NaN).
                    let mismatch = out.iter().enumerate().find_map(|(i, value)| {
                        let expected = reference[row * k + i] as f32;
                        let same = if expected.is_nan() {
                            value.to_bits() == expected.to_bits()
                        } else {
                            *value == expected
                        };
                        (!same).then(|| {
                            format!(
                                "{name} k {k} row {row} value {i}: {:#010x} is not {:#010x}",
                                value.to_bits(),
                                expected.to_bits()
                            )
                        })
                    });
                    if let Some(mismatch) = mismatch {
                        mismatches.push(mismatch);
                        continue 'element;
                    }
                }
            }
        }
        assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
    }

    /// Every element a row conversion writes, in its own layout (the CPU's
    /// and the devices' alike, tiles included), decodes through the CPU's
    /// components to exactly the registry's decode of the converted bytes:
    /// what a host reference that decodes such records natively (a CPU
    /// site's admission) stands on.
    #[test]
    fn every_row_conversion_decodes_as_the_registry() {
        use seismic_lang::interp::TensorData;
        use seismic_lang::registry::ConversionLayout;
        let tier = Tier::detected().unwrap();
        let mut checked = 0;
        for conversion in registry::representation_conversions() {
            let ConversionLayout::Rows(layout) = conversion.destination_layout else {
                continue;
            };
            let Some(operand) = crate::WeightOperand::of(tier, conversion.destination) else {
                continue;
            };
            let name = registry::representation_info(conversion.destination).name;
            // Whole tiles, and whole storage groups and source packets of
            // 32 and 256 values.
            let (rows, k) = (2 * layout.tile_rows() as usize, 768usize);
            assert_eq!(k % layout.group() as usize, 0, "{name}");
            let extents = [rows as u64, k as u64];
            let length = registry::canonical_bytes(conversion.source, &extents)
                .unwrap_or_else(|| panic!("{name}: no source bytes of {extents:?}"));
            let mut state = 0x2545_f491_4f6c_dd1du64 ^ conversion.id.position() as u64;
            let mut source = (0..length)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    (state >> 24) as u8
                })
                .collect::<Vec<_>>();
            conversion.finite_source(&extents, &mut source);
            let converted = crate::repack::convert(conversion, &extents, &source).unwrap();
            let reference = TensorData::encoded(conversion.destination, vec![rows, k], converted.clone())
                .unwrap()
                .values()
                .unwrap();
            // SAFETY: `converted` is the destination's canonical bytes of
            // `extents`.
            let weights = unsafe {
                crate::Weights::from_tensor(converted.as_ptr(), &extents, &[k as u64, 1], operand)
            };
            let mut out = vec![0.0f32; k];
            for row in 0..rows {
                weights.decode_row(row, &mut out);
                for (i, value) in out.iter().enumerate() {
                    assert_eq!(f64::from(*value), reference[row * k + i], "{name} row {row} value {i}");
                }
            }
            checked += 1;
        }
        assert!(checked > 0, "no row conversion's element is read by the CPU");
    }
}
