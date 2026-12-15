//! Wave 6 Gate 0: deterministic golden-byte verification suite for the
//! representation and conversion registry.
//!
//! Locks down:
//! 1. Exact inventory, canonical order, geometry, plane schemas, `RowGeometry`,
//!    `canonical_bytes`, `record_bytes`, `relative_rounding_noise`, and decode
//!    recipes for every registered representation.
//! 2. Exact inventory, recipe validation (`validate_repack_recipe`), and
//!    `PacketRepackRecipe` / `PacketValues` / `WordTable` structure for every
//!    registered conversion.
//! 3. Bit-exact decoded `f32` digests for every resident representation (dense,
//!    packed, and row layouts).
//! 4. Bit-exact repacked byte digests, decoded `f32` digests, and cross-layout
//!    decode equivalence for every registered conversion.

use seismic_lang::interp;
use seismic_lang::registry::{
    self, CodeInterpretation, ConversionLayout, FloatCodeFormat, PackedPacketLayout, PlaneEncoding,
    PlaneRepackRecipe, RepackExpr, RepresentationConversion, RepresentationInfo,
    RepresentationKind, RowPart,
};
use seismic_lang::repack::{PacketValues, WordTable};
use seismic_lang::types::DType;
use std::collections::BTreeMap;

// ---------------------------------------------------------------------------
// Deterministic PRNG & FNV-1a 64-bit hasher (zero external dependencies)
// ---------------------------------------------------------------------------

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[derive(Clone, Copy)]
struct Fnv1a(u64);

impl Fnv1a {
    const fn new() -> Self {
        Self(FNV_OFFSET)
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(FNV_PRIME);
        }
    }

    fn write_u8(&mut self, v: u8) {
        self.write_bytes(&[v]);
    }

    fn write_u32(&mut self, v: u32) {
        self.write_bytes(&v.to_le_bytes());
    }

    fn write_u64(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }

    fn write_bool(&mut self, v: bool) {
        self.write_u8(u8::from(v));
    }

    fn write_str(&mut self, s: &str) {
        self.write_u64(s.len() as u64);
        self.write_bytes(s.as_bytes());
    }

    fn write_opt_u64(&mut self, v: Option<u64>) {
        match v {
            None => self.write_u8(0),
            Some(x) => {
                self.write_u8(1);
                self.write_u64(x);
            }
        }
    }

    fn write_debug<T: std::fmt::Debug + ?Sized>(&mut self, v: &T) {
        let s = format!("{v:?}");
        self.write_str(&s);
    }

    const fn finish(self) -> u64 {
        self.0
    }
}

fn prng_bytes(seed: u64, count: usize) -> Vec<u8> {
    let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ seed;
    if state == 0 {
        state = 0x9e37_79b9_7f4a_7c15u64;
    }
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 24) as u8
        })
        .collect()
}

fn fnv1a_str(s: &str) -> u64 {
    let mut h = Fnv1a::new();
    h.write_str(s);
    h.finish()
}

fn digest_f32_values(values: &[f64], label: &str) -> u64 {
    let mut h = Fnv1a::new();
    h.write_u64(values.len() as u64);
    for (idx, &v) in values.iter().enumerate() {
        let f = v as f32;
        assert!(
            f.is_finite(),
            "{label}: non-finite decoded f32 value {f} (from f64 {v}) at index {idx}"
        );
        let normalized = if f == 0.0 { 0.0f32 } else { f };
        h.write_u32(normalized.to_bits());
    }
    h.finish()
}

// ---------------------------------------------------------------------------
// Schema & geometry hashing
// ---------------------------------------------------------------------------

fn kind_tag(kind: &RepresentationKind) -> &'static str {
    match kind {
        RepresentationKind::Dense(_) => "dense",
        RepresentationKind::Packed(_) => "packed",
        RepresentationKind::PackedRows(_) => "packed_rows",
        RepresentationKind::External(_) => "external",
    }
}

fn kind_summary(kind: &RepresentationKind) -> (u32, u32, u32, u32, bool) {
    match kind {
        RepresentationKind::Dense(dtype) => (dtype.bytes(), dtype.bytes(), 1, 0, false),
        RepresentationKind::Packed(p) => (p.packet_size, p.packet_alignment, p.group, 0, false),
        RepresentationKind::PackedRows(r) => (
            r.packet.packet_size,
            r.packet.packet_alignment,
            r.packet.group,
            r.group_multiple,
            r.fp4_mma,
        ),
        RepresentationKind::External(e) => (
            e.packet_size,
            e.packet_alignment,
            e.logical_group,
            0,
            false,
        ),
    }
}

fn hash_packet_layout(h: &mut Fnv1a, p: &PackedPacketLayout) {
    h.write_u32(p.group);
    h.write_debug(&p.packing_axis);
    h.write_u32(p.packet_size);
    h.write_u32(p.packet_alignment);
    h.write_u64(p.planes.len() as u64);
    for plane in &p.planes {
        h.write_str(plane.name);
        h.write_u32(plane.offset);
        h.write_u32(plane.bytes_per_group);
        h.write_u32(plane.alignment);
        h.write_debug(&plane.encoding);
        h.write_u32(plane.group);
        h.write_u32(plane.fields);
        h.write_u32(plane.entry_bits);
        h.write_debug(&plane.storage_dtype);
    }
}

fn hash_repr_schema(info: &RepresentationInfo) -> u64 {
    let mut h = Fnv1a::new();
    h.write_str(info.name);
    h.write_str(info.representation);
    h.write_str(info.layout.as_str());
    h.write_debug(&info.decoded);
    h.write_debug(&info.access);
    h.write_debug(&info.operands);
    h.write_debug(&registry::store_rule(info.id));
    h.write_bool(registry::record_writable(info.id));
    h.write_u64(registry::representation_alignment(info.id));
    h.write_debug(&registry::decode_recipe(info.id, info.decoded));
    h.write_debug(&registry::decode_axes(info.id));
    h.write_debug(&registry::coding_axes(info.id));

    let group: u64 = match &info.kind {
        RepresentationKind::Dense(dtype) => {
            h.write_str("dense");
            h.write_debug(dtype);
            1
        }
        RepresentationKind::Packed(packet) => {
            h.write_str("packed");
            hash_packet_layout(&mut h, packet);
            u64::from(packet.group)
        }
        RepresentationKind::PackedRows(rows) => {
            h.write_str("packed_rows");
            h.write_str(rows.layout.as_str());
            hash_packet_layout(&mut h, &rows.packet);
            h.write_u32(rows.group_multiple);
            h.write_bool(rows.fp4_mma);
            h.write_u64(rows.planes.len() as u64);
            for plane in &rows.planes {
                h.write_str(plane.name);
                h.write_u32(plane.bytes_per_group);
                h.write_debug(&plane.content);
                h.write_debug(&plane.role());
            }
            let g = u64::from(rows.packet.group);
            let gm = u64::from(rows.group_multiple.max(1));
            for k in [g, g * 2, (g * gm).max(256), (g * gm).max(256) + g] {
                h.write_u64(k);
                let geom = rows.geometry(k).expect("valid row geometry");
                h.write_u64(geom.stride);
                h.write_u64(geom.offsets.len() as u64);
                for &o in &geom.offsets {
                    h.write_u64(o);
                }
                h.write_u64(geom.bytes_per_row.len() as u64);
                for &b in &geom.bytes_per_row {
                    h.write_u64(b);
                }
                h.write_u64(rows.row_bytes(RowPart::Codes, k));
                h.write_u64(rows.row_bytes(RowPart::Coefficients, k));
            }
            g
        }
        RepresentationKind::External(ext) => {
            h.write_str("external");
            h.write_u32(ext.packet_size);
            h.write_u32(ext.packet_alignment);
            h.write_u32(ext.logical_group);
            h.write_debug(&ext.packing_axis);
            h.write_debug(&ext.planes);
            h.write_u32(ext.code_bytes());
            let g = u64::from(ext.logical_group);
            for (r, c) in [(1, g), (16, g.max(256)), (17, g.max(256) + g)] {
                h.write_opt_u64(ext.matrix_bytes(r, c));
            }
            g
        }
    };

    // canonical_bytes and record_bytes across representative shapes
    let shapes: [&[u64]; 6] = [
        &[group],
        &[group.max(256)],
        &[16, group],
        &[16, group.max(256)],
        &[17, group.max(256) + group],
        &[2, 16, group.max(256)],
    ];
    for shape in shapes {
        h.write_opt_u64(registry::canonical_bytes(info.id, shape));
        h.write_opt_u64(registry::record_bytes(info.id, shape).map(|n| n.get()));
    }

    h.finish()
}

// ---------------------------------------------------------------------------
// Conversion recipe validation & hashing
// ---------------------------------------------------------------------------

fn expr_integer_range(expression: &RepackExpr) -> (i64, i64) {
    match expression {
        RepackExpr::SourceBits { width, .. } => (0, (1i64 << *width) - 1),
        RepackExpr::Lookup { table, .. } => {
            let values = table.values();
            let min = values.iter().copied().min().unwrap_or(0);
            let max = values.iter().copied().max().unwrap_or(0);
            (i64::from(min), i64::from(max))
        }
        RepackExpr::F16ToF32(_) | RepackExpr::ScaleF32 { .. } => {
            panic!("floating repack expression used as an integer")
        }
    }
}

fn validate_repack_recipe(conv: &RepresentationConversion) {
    let source = conv.source_layout;
    let destination = conv.destination_layout.packet();
    let recipe = &conv.recipe;

    assert!(source.packet_size > 0, "external packet size is zero");
    assert_eq!(
        source.logical_group, destination.group,
        "representation conversion is not one logical packet to one resident packet"
    );
    assert_eq!(
        source.packing_axis, destination.packing_axis,
        "representation conversion changes its packing axis"
    );
    assert_eq!(
        recipe.planes.len(),
        destination.planes.len(),
        "representation conversion does not initialize every destination plane"
    );
    let source_bits = source
        .packet_size
        .checked_mul(8)
        .expect("external packet bit count exceeds u32");

    fn validate_expr(expression: &RepackExpr, source_bits: u32) {
        match expression {
            RepackExpr::SourceBits { bit, width } => {
                let width = u32::from(*width);
                assert!(
                    (1..=32).contains(&width),
                    "representation conversion source word is not representable as u32"
                );
                assert!(
                    bit.checked_add(width).is_some_and(|end| end <= source_bits),
                    "representation conversion reads beyond its source packet"
                );
            }
            RepackExpr::F16ToF32(value) => {
                assert!(
                    matches!(**value, RepackExpr::SourceBits { width: 16, .. }),
                    "representation conversion widens something other than a binary16 source field"
                );
                validate_expr(value, source_bits);
            }
            RepackExpr::ScaleF32 { value, exponent } => {
                assert!(
                    matches!(**value, RepackExpr::F16ToF32(_)) && exponent.unsigned_abs() <= 8,
                    "representation conversion scales something other than a widened binary16 field"
                );
                validate_expr(value, source_bits);
            }
            RepackExpr::Lookup { index, table } => {
                validate_expr(index, source_bits);
                let (min, max) = expr_integer_range(index);
                assert!(
                    min >= 0 && max < table.values().len() as i64,
                    "representation conversion indexes outside its lookup table"
                );
            }
        }
    }

    for (plane, plane_recipe) in destination.planes.iter().zip(&recipe.planes) {
        let plane_bits = plane
            .bytes_per_group
            .checked_mul(8)
            .expect("destination plane bit count exceeds u32");
        match plane_recipe {
            PlaneRepackRecipe::BitRoutes(routes) => {
                assert_eq!(
                    u32::try_from(routes.len()).expect("plane bit count exceeds u32"),
                    plane_bits,
                    "bit-route conversion does not initialize its entire plane"
                );
                assert!(
                    routes.iter().flatten().all(|src| *src < source_bits),
                    "bit-route conversion reads beyond its source packet"
                );
            }
            PlaneRepackRecipe::DenseValues(values) => {
                let PlaneEncoding::Dense(dtype) = &plane.encoding else {
                    panic!("dense conversion recipe targets a non-dense plane")
                };
                let elements = plane.bytes_per_group / dtype.bytes();
                assert_eq!(
                    u32::try_from(values.len()).expect("plane element count exceeds u32"),
                    elements,
                    "dense conversion does not initialize its entire plane"
                );
                for expression in values {
                    validate_expr(expression, source_bits);
                }
            }
            PlaneRepackRecipe::PackedEntries(values) => {
                assert_eq!(
                    u32::try_from(values.len())
                        .ok()
                        .and_then(|entries| entries.checked_mul(plane.entry_bits)),
                    Some(plane_bits),
                    "packed-entry conversion does not initialize its entire plane"
                );
                let (bits, low, high) = match &plane.encoding {
                    PlaneEncoding::Packed {
                        bits,
                        interpretation: CodeInterpretation::TwosComplement,
                    } => (*bits, -(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1),
                    PlaneEncoding::Packed { .. } | PlaneEncoding::SignedLocal { .. } => {
                        let bits = plane.entry_bits;
                        (bits, 0, (1i64 << bits) - 1)
                    }
                    PlaneEncoding::Grid(grid) => {
                        let bits = plane.entry_bits;
                        let _ = grid;
                        (bits, 0, (1i64 << bits) - 1)
                    }
                    PlaneEncoding::FloatCode { format } => {
                        let bits = format.bits();
                        (bits, 0, (1i64 << bits) - 1)
                    }
                    PlaneEncoding::Dense(_) => {
                        panic!("packed-entry conversion recipe targets a dense plane")
                    }
                };
                for expression in values {
                    validate_expr(expression, source_bits);
                    let (min, max) = expr_integer_range(expression);
                    assert!(
                        low <= min && max <= high,
                        "packed-entry conversion value range [{min}, {max}] exceeds its {bits}-bit entry"
                    );
                }
            }
        }
    }
}

fn hash_conversion_recipe(conv: &RepresentationConversion) -> u64 {
    let mut h = Fnv1a::new();
    let src_info = registry::representation_info(conv.source);
    let dst_info = registry::representation_info(conv.destination);
    h.write_str(src_info.name);
    h.write_str(dst_info.name);
    h.write_debug(conv.source_layout);
    match conv.destination_layout {
        ConversionLayout::Packet(_) => h.write_str("packet"),
        ConversionLayout::Rows(r) => {
            h.write_str("rows");
            h.write_str(r.layout.as_str());
        }
    }
    h.write_debug(&conv.recipe);

    // Also lock down PacketValues and WordTable compilation of this recipe.
    let pv = PacketValues::of(&conv.recipe, conv.destination_layout.packet());
    h.write_debug(pv.shapes());
    h.write_debug(pv.ops());
    h.write_u64(pv.computed().len() as u64);

    let wt = WordTable::of(conv);
    h.write_u32(wt.words());
    h.write_debug(wt.roles());
    h.write_u32(wt.blocks());

    h.finish()
}

// ---------------------------------------------------------------------------
// Resident byte sanitization & decoding
// ---------------------------------------------------------------------------

fn plane_finite_bit(encoding: &PlaneEncoding) -> Option<u32> {
    match *encoding {
        PlaneEncoding::Dense(DType::F16 | DType::BF16) => Some(14),
        PlaneEncoding::Dense(DType::F32) => Some(30),
        PlaneEncoding::FloatCode {
            format: FloatCodeFormat::E8M0,
        } => Some(7),
        PlaneEncoding::Dense(_)
        | PlaneEncoding::FloatCode {
            format: FloatCodeFormat::E4M3 | FloatCodeFormat::UE4M3 | FloatCodeFormat::E2M1,
        }
        | PlaneEncoding::Packed { .. }
        | PlaneEncoding::SignedLocal { .. }
        | PlaneEncoding::Grid(_) => None,
    }
}

fn plane_nan_pattern(encoding: &PlaneEncoding) -> Option<(u8, u8)> {
    match *encoding {
        PlaneEncoding::FloatCode {
            format: FloatCodeFormat::E4M3 | FloatCodeFormat::UE4M3,
        } => Some((0x7f, 0x01)),
        _ => None,
    }
}

fn sanitize_plane_slice(encoding: &PlaneEncoding, entry_bits: u32, slice: &mut [u8]) {
    if let Some(high_bit) = plane_finite_bit(encoding) {
        let entry_bytes = (entry_bits / 8) as usize;
        assert!(entry_bytes > 0 && slice.len() % entry_bytes == 0);
        let byte_idx = (high_bit / 8) as usize;
        let bit_mask = !(1u8 << (high_bit % 8));
        for entry in slice.chunks_exact_mut(entry_bytes) {
            entry[byte_idx] &= bit_mask;
        }
    }
    if let Some((mask, clear_mask)) = plane_nan_pattern(encoding) {
        for b in slice.iter_mut() {
            if (*b & mask) == mask {
                *b &= !clear_mask;
            }
        }
    }
}

fn sanitize_packed_bytes(packet: &PackedPacketLayout, bytes: &mut [u8]) {
    let psize = packet.packet_size as usize;
    assert_eq!(bytes.len() % psize, 0);
    for pkt in bytes.chunks_exact_mut(psize) {
        for plane in &packet.planes {
            let start = plane.offset as usize;
            let end = start + plane.bytes_per_group as usize;
            sanitize_plane_slice(&plane.encoding, plane.entry_bits, &mut pkt[start..end]);
        }
    }
}

fn resident_decode_digest(info: &RepresentationInfo) -> Option<u64> {
    let seed = fnv1a_str(info.name);
    match &info.kind {
        RepresentationKind::External(_) => None,
        RepresentationKind::Dense(dtype) => {
            let shape = [2usize, 32usize];
            let extents = [2u64, 32u64];
            let byte_len = registry::canonical_bytes(info.id, &extents).unwrap() as usize;
            let mut bytes = prng_bytes(seed, byte_len);
            match dtype {
                DType::F16 | DType::BF16 => {
                    for chunk in bytes.chunks_exact_mut(2) {
                        chunk[1] &= 0xBF; // clear high exponent bit -> finite
                    }
                }
                DType::F32 => {
                    for chunk in bytes.chunks_exact_mut(4) {
                        chunk[3] &= 0xBF; // clear high exponent bit -> finite
                    }
                }
                DType::Bool => {
                    for b in &mut bytes {
                        *b &= 1;
                    }
                }
                DType::I32 | DType::U32 | DType::U64 => {}
            }
            let values = interp::decode_values(info.id, &shape, &bytes)
                .unwrap_or_else(|e| panic!("decode_values failed for {}: {e}", info.name));
            Some(digest_f32_values(&values, info.name))
        }
        RepresentationKind::Packed(packet) => {
            let cols = packet.group as usize;
            let shape = [2usize, cols];
            let extents = [2u64, cols as u64];
            let byte_len = registry::canonical_bytes(info.id, &extents).unwrap() as usize;
            let mut bytes = prng_bytes(seed, byte_len);
            sanitize_packed_bytes(packet, &mut bytes);
            let values = interp::decode_values(info.id, &shape, &bytes)
                .unwrap_or_else(|e| panic!("decode_values failed for {}: {e}", info.name));
            Some(digest_f32_values(&values, info.name))
        }
        RepresentationKind::PackedRows(rows) => {
            let tile_rows = rows.tile_rows() as usize;
            let cols = rows.packet.group as usize * rows.group_multiple.max(1) as usize;
            let shape = [tile_rows, cols];
            let extents = [tile_rows as u64, cols as u64];
            let packets_per_row = cols / rows.packet.group as usize;
            let pkt_byte_len = tile_rows * packets_per_row * rows.packet.packet_size as usize;
            let mut pkt_bytes = prng_bytes(seed, pkt_byte_len);
            sanitize_packed_bytes(&rows.packet, &mut pkt_bytes);
            let row_bytes = rows.place(&extents, &pkt_bytes);
            let expected_len = registry::canonical_bytes(info.id, &extents).unwrap() as usize;
            assert_eq!(row_bytes.len(), expected_len, "place length mismatch for {}", info.name);
            let values = interp::decode_values(info.id, &shape, &row_bytes)
                .unwrap_or_else(|e| panic!("decode_values failed for {}: {e}", info.name));
            Some(digest_f32_values(&values, info.name))
        }
    }
}

fn conversion_test_shape(conv: &RepresentationConversion) -> [usize; 2] {
    let rows = match conv.destination_layout {
        ConversionLayout::Packet(_) => 2usize,
        ConversionLayout::Rows(r) => r.tile_rows() as usize,
    };
    let gm = match conv.destination_layout {
        ConversionLayout::Packet(_) => 1usize,
        ConversionLayout::Rows(r) => r.group_multiple.max(1) as usize,
    };
    let cols = conv.source_layout.logical_group as usize * gm;
    [rows, cols]
}

fn conversion_golden_digests(conv: &RepresentationConversion) -> (u64, u64) {
    let src_name = registry::representation_info(conv.source).name;
    let dst_name = registry::representation_info(conv.destination).name;
    let label = format!("{src_name}->{dst_name}");
    let seed = fnv1a_str(&label);
    let shape = conversion_test_shape(conv);
    let extents = [shape[0] as u64, shape[1] as u64];
    let src_bytes_len = registry::canonical_bytes(conv.source, &extents)
        .unwrap_or_else(|| panic!("canonical_bytes failed for {src_name} {extents:?}"))
        as usize;
    let mut src_bytes = prng_bytes(seed, src_bytes_len);
    conv.finite_source(&extents, &mut src_bytes);

    let dst_bytes = interp::repack(conv.id, &shape, &src_bytes)
        .unwrap_or_else(|| panic!("interp::repack failed for {label}"));
    let mut bh = Fnv1a::new();
    bh.write_u64(dst_bytes.len() as u64);
    bh.write_bytes(&dst_bytes);
    let repack_bytes_hash = bh.finish();

    let values = interp::decode_values(conv.destination, &shape, &dst_bytes)
        .unwrap_or_else(|e| panic!("interp::decode_values failed for {label}: {e}"));
    let decoded_hash = digest_f32_values(&values, &label);
    (repack_bytes_hash, decoded_hash)
}

// ---------------------------------------------------------------------------
// Golden snapshot tables (Wave 6 Gate 0)
// ---------------------------------------------------------------------------

struct ReprGolden {
    name: &'static str,
    repr: &'static str,
    layout: &'static str,
    kind: &'static str,
    packet_size: u32,
    packet_alignment: u32,
    group: u32,
    group_multiple: u32,
    fp4_mma: bool,
    noise_bits: Option<u64>,
    schema_hash: u64,
    decode_hash: Option<u64>,
}

struct ConvGolden {
    source: &'static str,
    destination: &'static str,
    recipe_hash: u64,
    repack_bytes_hash: u64,
    decoded_hash: u64,
}

const EXPECTED_REPRS: &[ReprGolden] = &[
    ReprGolden { name: "f32", repr: "f32", layout: "packet", kind: "dense", packet_size: 4, packet_alignment: 4, group: 1, group_multiple: 0, fp4_mma: false, noise_bits: Some(4493242068803484238), schema_hash: 0x9cb9e7e6179cf285, decode_hash: Some(0xe8926f52cb614e22) },
    ReprGolden { name: "bf16", repr: "bf16", layout: "packet", kind: "dense", packet_size: 2, packet_alignment: 2, group: 1, group_multiple: 0, fp4_mma: false, noise_bits: Some(4565299662841412174), schema_hash: 0x4ca68fdc06114c05, decode_hash: Some(0xc1b3d9cf668861f6) },
    ReprGolden { name: "f16", repr: "f16", layout: "packet", kind: "dense", packet_size: 2, packet_alignment: 2, group: 1, group_multiple: 0, fp4_mma: false, noise_bits: Some(4551788863959300686), schema_hash: 0xc542ecd5752f3813, decode_hash: Some(0xc9cc35cd5dd602c3) },
    ReprGolden { name: "i32", repr: "i32", layout: "packet", kind: "dense", packet_size: 4, packet_alignment: 4, group: 1, group_multiple: 0, fp4_mma: false, noise_bits: None, schema_hash: 0xd6e1ca442595377b, decode_hash: Some(0x2c976ca1b1644bef) },
    ReprGolden { name: "u32", repr: "u32", layout: "packet", kind: "dense", packet_size: 4, packet_alignment: 4, group: 1, group_multiple: 0, fp4_mma: false, noise_bits: None, schema_hash: 0x94b62a6bd66045b3, decode_hash: Some(0xcd0b51a2c9b8c1c5) },
    ReprGolden { name: "bool", repr: "bool", layout: "packet", kind: "dense", packet_size: 1, packet_alignment: 1, group: 1, group_multiple: 0, fp4_mma: false, noise_bits: None, schema_hash: 0xa74302afca91bd06, decode_hash: Some(0x0a09d37f0b4813c5) },
    ReprGolden { name: "u64", repr: "u64", layout: "packet", kind: "dense", packet_size: 8, packet_alignment: 8, group: 1, group_multiple: 0, fp4_mma: false, noise_bits: None, schema_hash: 0xcd31a7f1d5469e12, decode_hash: Some(0xa0b853cd0afeb711) },
    ReprGolden { name: "q4g64", repr: "q4g64", layout: "packet", kind: "packed", packet_size: 36, packet_alignment: 4, group: 64, group_multiple: 0, fp4_mma: false, noise_bits: Some(4591599043711951270), schema_hash: 0x158494fd5303a420, decode_hash: Some(0x55d9838f1cb67b42) },
    ReprGolden { name: "q4g32", repr: "q4g32", layout: "packet", kind: "packed", packet_size: 20, packet_alignment: 4, group: 32, group_multiple: 0, fp4_mma: false, noise_bits: Some(4591020172531939373), schema_hash: 0x1bc6f8d1b714b43c, decode_hash: Some(0xf279af0dbf5ef0af) },
    ReprGolden { name: "q4k", repr: "q4k", layout: "packet", kind: "packed", packet_size: 144, packet_alignment: 4, group: 256, group_multiple: 0, fp4_mma: false, noise_bits: Some(4591020172531939373), schema_hash: 0x3c085655672b9915, decode_hash: Some(0xb8cc9f18f5076cd6) },
    ReprGolden { name: "q5k", repr: "q5k", layout: "packet", kind: "packed", packet_size: 176, packet_alignment: 4, group: 256, group_multiple: 0, fp4_mma: false, noise_bits: Some(4586407019933170175), schema_hash: 0xc70f907f3ff3a7dd, decode_hash: Some(0xcb107973a84b2360) },
    ReprGolden { name: "q6k", repr: "q6k", layout: "packet", kind: "packed", packet_size: 212, packet_alignment: 4, group: 256, group_multiple: 0, fp4_mma: false, noise_bits: Some(4581790402352242553), schema_hash: 0xe6f7d7f04309c283, decode_hash: Some(0xd8ee3178a3578277) },
    ReprGolden { name: "q8g32s", repr: "q8g32s", layout: "packet", kind: "packed", packet_size: 36, packet_alignment: 4, group: 32, group_multiple: 0, fp4_mma: false, noise_bits: Some(4573296826934573261), schema_hash: 0xf35baf94c26b0341, decode_hash: Some(0x270e291c4ff9a6bd) },
    ReprGolden { name: "q8g32", repr: "q8g32", layout: "packet", kind: "packed", packet_size: 36, packet_alignment: 4, group: 32, group_multiple: 0, fp4_mma: false, noise_bits: Some(4568828338064777719), schema_hash: 0x5617fbcfc3fd28fd, decode_hash: Some(0x712a6cc633eb6977) },
    ReprGolden { name: "nvfp4_e2m1_block16", repr: "nvfp4_e2m1_block16", layout: "packet", kind: "packed", packet_size: 9, packet_alignment: 1, group: 16, group_multiple: 0, fp4_mma: false, noise_bits: Some(4592321260605635150), schema_hash: 0x08067a08a39ffb77, decode_hash: Some(0xddd7ca00a286a221) },
    ReprGolden { name: "nvfp4_e2m1_block16a4", repr: "nvfp4_e2m1_block16", layout: "packet", kind: "packed", packet_size: 9, packet_alignment: 1, group: 16, group_multiple: 0, fp4_mma: false, noise_bits: Some(4592321260605635150), schema_hash: 0xa0ed9ee188cc8a31, decode_hash: Some(0x18316e9654a9adfb) },
    ReprGolden { name: "nvfp4_e2m1_block16a4f", repr: "nvfp4_e2m1_block16", layout: "packet", kind: "packed", packet_size: 9, packet_alignment: 1, group: 16, group_multiple: 0, fp4_mma: false, noise_bits: Some(4592321260605635150), schema_hash: 0x57325a08a6336bc4, decode_hash: Some(0xd0715c2561ab9daa) },
    ReprGolden { name: "q4g32s", repr: "q4g32s", layout: "packet", kind: "packed", packet_size: 20, packet_alignment: 4, group: 32, group_multiple: 0, fp4_mma: false, noise_bits: Some(4591291950090060096), schema_hash: 0xbc1576e7536c0e19, decode_hash: Some(0x0af55acda8ebaa46) },
    ReprGolden { name: "iq4g32s", repr: "iq4g32s", layout: "packet", kind: "packed", packet_size: 20, packet_alignment: 4, group: 32, group_multiple: 0, fp4_mma: false, noise_bits: Some(4590902924964720955), schema_hash: 0x318e5d70a6ed47e8, decode_hash: Some(0xdcc885152b1844eb) },
    ReprGolden { name: "mxfp4g32", repr: "mxfp4g32", layout: "packet", kind: "packed", packet_size: 17, packet_alignment: 1, group: 32, group_multiple: 0, fp4_mma: false, noise_bits: Some(4592321260605635150), schema_hash: 0x040cecb0533bac23, decode_hash: Some(0x3ec807b5b9bcb724) },
    ReprGolden { name: "mxfp8g32", repr: "mxfp8g32", layout: "packet", kind: "packed", packet_size: 33, packet_alignment: 1, group: 32, group_multiple: 0, fp4_mma: false, noise_bits: Some(4583314061350894158), schema_hash: 0x5b3f663987ee1249, decode_hash: Some(0x24966fa1b8e4638e) },
    ReprGolden { name: "mxfp8g32a8", repr: "mxfp8g32", layout: "packet", kind: "packed", packet_size: 33, packet_alignment: 1, group: 32, group_multiple: 0, fp4_mma: false, noise_bits: Some(4583314061350894158), schema_hash: 0x5c837b44965fb89e, decode_hash: Some(0x510bde7484dceeff) },
    ReprGolden { name: "fp8g128", repr: "fp8g128", layout: "packet", kind: "packed", packet_size: 132, packet_alignment: 4, group: 128, group_multiple: 0, fp4_mma: false, noise_bits: Some(4583314061350894158), schema_hash: 0x953098eeaec504bb, decode_hash: Some(0x9a66c0c041a1ff51) },
    ReprGolden { name: "nvfp4g16", repr: "nvfp4g16", layout: "packet", kind: "packed", packet_size: 36, packet_alignment: 1, group: 64, group_multiple: 0, fp4_mma: false, noise_bits: Some(4592321260605635150), schema_hash: 0x8ed2a19d2cbf905f, decode_hash: Some(0x3437a3ab9ab8b950) },
    ReprGolden { name: "nvfp4g16a4", repr: "nvfp4g16", layout: "packet", kind: "packed", packet_size: 36, packet_alignment: 1, group: 64, group_multiple: 0, fp4_mma: false, noise_bits: Some(4592321260605635150), schema_hash: 0xb94fd717e093f7bb, decode_hash: Some(0xb93c22c5ad7c3a10) },
    ReprGolden { name: "nvfp4g16a4f", repr: "nvfp4g16", layout: "packet", kind: "packed", packet_size: 36, packet_alignment: 1, group: 64, group_multiple: 0, fp4_mma: false, noise_bits: Some(4592321260605635150), schema_hash: 0xb5812cf033544c70, decode_hash: Some(0xe41d234c259c0e21) },
    ReprGolden { name: "q5g32s", repr: "q5g32s", layout: "packet", kind: "packed", packet_size: 24, packet_alignment: 4, group: 32, group_multiple: 0, fp4_mma: false, noise_bits: Some(4586802839250578074), schema_hash: 0xfd8425cd187dc12e, decode_hash: Some(0xc24cc8ce3654feb5) },
    ReprGolden { name: "q5g32", repr: "q5g32", layout: "packet", kind: "packed", packet_size: 24, packet_alignment: 4, group: 32, group_multiple: 0, fp4_mma: false, noise_bits: Some(4586407019933170175), schema_hash: 0x1668274dda097b48, decode_hash: Some(0x4d7a5cf33b455e4a) },
    ReprGolden { name: "iq2xs", repr: "iq2xs", layout: "packet", kind: "packed", packet_size: 76, packet_alignment: 4, group: 256, group_multiple: 0, fp4_mma: false, noise_bits: Some(4597994319581481241), schema_hash: 0xfe201f926de0d46e, decode_hash: Some(0x8c22a3b608bec77e) },
    ReprGolden { name: "iq3xxs", repr: "iq3xxs", layout: "packet", kind: "packed", packet_size: 104, packet_alignment: 4, group: 256, group_multiple: 0, fp4_mma: false, noise_bits: Some(4591414837838592084), schema_hash: 0x15b02c650caf9ee6, decode_hash: Some(0x98b9dc53b1c8a323) },
    ReprGolden { name: "iq2xxs", repr: "iq2xxs", layout: "packet", kind: "packed", packet_size: 72, packet_alignment: 4, group: 256, group_multiple: 0, fp4_mma: false, noise_bits: Some(4598513523978380190), schema_hash: 0xc75033f28a2cce77, decode_hash: Some(0xbca634efa918ff9d) },
    ReprGolden { name: "q2k", repr: "q2k", layout: "packet", kind: "packed", packet_size: 84, packet_alignment: 4, group: 256, group_multiple: 0, fp4_mma: false, noise_bits: Some(4599893953215669795), schema_hash: 0x9bfd86bdb393814e, decode_hash: Some(0x2b870e8b9074f96e) },
    ReprGolden { name: "q2g256", repr: "q2g256", layout: "packet", kind: "packed", packet_size: 68, packet_alignment: 4, group: 256, group_multiple: 0, fp4_mma: false, noise_bits: Some(4601286264383359827), schema_hash: 0xdd345bd399321af3, decode_hash: Some(0x2329f5640c7b921c) },
    ReprGolden { name: "q2g64", repr: "q2g64", layout: "packet", kind: "packed", packet_size: 20, packet_alignment: 4, group: 64, group_multiple: 0, fp4_mma: false, noise_bits: Some(4600466631598693323), schema_hash: 0x27ec81b346d890b8, decode_hash: Some(0x01e2659e69a6cd97) },
    ReprGolden { name: "q1g128", repr: "q1g128", layout: "packet", kind: "packed", packet_size: 20, packet_alignment: 4, group: 128, group_multiple: 0, fp4_mma: false, noise_bits: Some(4602678819172646912), schema_hash: 0x02c31f50e9da8cf3, decode_hash: Some(0x3dd1eb871221ecea) },
    ReprGolden { name: "iq2s", repr: "iq2s", layout: "packet", kind: "packed", packet_size: 84, packet_alignment: 4, group: 256, group_multiple: 0, fp4_mma: false, noise_bits: Some(4597994319581481241), schema_hash: 0x7964766589d0ae4a, decode_hash: Some(0x30ddb18e16802f4d) },
    ReprGolden { name: "iq1s", repr: "iq1s", layout: "packet", kind: "packed", packet_size: 56, packet_alignment: 4, group: 256, group_multiple: 0, fp4_mma: false, noise_bits: Some(4600564896585936721), schema_hash: 0x21cb6d0d6d29052d, decode_hash: Some(0xbea9705a0cfee431) },
    ReprGolden { name: "iq1m", repr: "iq1m", layout: "packet", kind: "packed", packet_size: 56, packet_alignment: 4, group: 256, group_multiple: 0, fp4_mma: false, noise_bits: Some(4598967825764268119), schema_hash: 0x297166aa4313b4c0, decode_hash: Some(0x939f42d017011580) },
    ReprGolden { name: "q3k", repr: "q3k", layout: "packet", kind: "packed", packet_size: 112, packet_alignment: 4, group: 256, group_multiple: 0, fp4_mma: false, noise_bits: Some(4595242870852457712), schema_hash: 0xc014c19b1c24c54e, decode_hash: Some(0x6d245ef4f34b1126) },
    ReprGolden { name: "iq4xs", repr: "iq4xs", layout: "packet", kind: "packed", packet_size: 136, packet_alignment: 4, group: 256, group_multiple: 0, fp4_mma: false, noise_bits: Some(4590902924964720955), schema_hash: 0xbbaf9b0c725ca1ec, decode_hash: Some(0x9f06b9f3f239e279) },
    ReprGolden { name: "iq3s", repr: "iq3s", layout: "packet", kind: "packed", packet_size: 112, packet_alignment: 4, group: 256, group_multiple: 0, fp4_mma: false, noise_bits: Some(4591599043711951270), schema_hash: 0x144036abf94dd6e4, decode_hash: Some(0x45eb86dd0a471229) },
    ReprGolden { name: "gguf_q3_k", repr: "gguf_q3_k", layout: "packet", kind: "external", packet_size: 110, packet_alignment: 2, group: 256, group_multiple: 0, fp4_mma: false, noise_bits: None, schema_hash: 0x1703398889a048b1, decode_hash: None },
    ReprGolden { name: "gguf_iq3_s", repr: "gguf_iq3_s", layout: "packet", kind: "external", packet_size: 110, packet_alignment: 2, group: 256, group_multiple: 0, fp4_mma: false, noise_bits: None, schema_hash: 0xb11789b98ff7ac49, decode_hash: None },
    ReprGolden { name: "gguf_q4_k", repr: "gguf_q4_k", layout: "packet", kind: "external", packet_size: 144, packet_alignment: 4, group: 256, group_multiple: 0, fp4_mma: false, noise_bits: None, schema_hash: 0x7abe0c2c511d1321, decode_hash: None },
    ReprGolden { name: "gguf_q5_k", repr: "gguf_q5_k", layout: "packet", kind: "external", packet_size: 176, packet_alignment: 4, group: 256, group_multiple: 0, fp4_mma: false, noise_bits: None, schema_hash: 0x67ae02c079a00c8c, decode_hash: None },
    ReprGolden { name: "gguf_q6_k", repr: "gguf_q6_k", layout: "packet", kind: "external", packet_size: 210, packet_alignment: 2, group: 256, group_multiple: 0, fp4_mma: false, noise_bits: None, schema_hash: 0x644c78607cb91bb2, decode_hash: None },
    ReprGolden { name: "gguf_q8_0", repr: "gguf_q8_0", layout: "packet", kind: "external", packet_size: 34, packet_alignment: 2, group: 32, group_multiple: 0, fp4_mma: false, noise_bits: None, schema_hash: 0xf13e27293c6367b8, decode_hash: None },
    ReprGolden { name: "gguf_iq4_nl", repr: "gguf_iq4_nl", layout: "packet", kind: "external", packet_size: 18, packet_alignment: 2, group: 32, group_multiple: 0, fp4_mma: false, noise_bits: None, schema_hash: 0x2578be49095e1ad5, decode_hash: None },
    ReprGolden { name: "gguf_iq4_xs", repr: "gguf_iq4_xs", layout: "packet", kind: "external", packet_size: 136, packet_alignment: 4, group: 256, group_multiple: 0, fp4_mma: false, noise_bits: None, schema_hash: 0x55a387e52262b200, decode_hash: None },
    ReprGolden { name: "gguf_q4_0", repr: "gguf_q4_0", layout: "packet", kind: "external", packet_size: 18, packet_alignment: 2, group: 32, group_multiple: 0, fp4_mma: false, noise_bits: None, schema_hash: 0x963e0a2713c0f01a, decode_hash: None },
    ReprGolden { name: "gguf_q5_0", repr: "gguf_q5_0", layout: "packet", kind: "external", packet_size: 22, packet_alignment: 2, group: 32, group_multiple: 0, fp4_mma: false, noise_bits: None, schema_hash: 0x5f0faf8dfab9eb73, decode_hash: None },
    ReprGolden { name: "gguf_q5_1", repr: "gguf_q5_1", layout: "packet", kind: "external", packet_size: 24, packet_alignment: 4, group: 32, group_multiple: 0, fp4_mma: false, noise_bits: None, schema_hash: 0x56115945095a1ad7, decode_hash: None },
    ReprGolden { name: "gguf_mxfp4", repr: "gguf_mxfp4", layout: "packet", kind: "external", packet_size: 17, packet_alignment: 1, group: 32, group_multiple: 0, fp4_mma: false, noise_bits: None, schema_hash: 0x5fbb6da811184825, decode_hash: None },
    ReprGolden { name: "gguf_nvfp4", repr: "gguf_nvfp4", layout: "packet", kind: "external", packet_size: 36, packet_alignment: 4, group: 64, group_multiple: 0, fp4_mma: false, noise_bits: None, schema_hash: 0x2477d37f78b13228, decode_hash: None },
    ReprGolden { name: "gguf_iq2_xs", repr: "gguf_iq2_xs", layout: "packet", kind: "external", packet_size: 74, packet_alignment: 2, group: 256, group_multiple: 0, fp4_mma: false, noise_bits: None, schema_hash: 0x3419a7a6ed328afc, decode_hash: None },
    ReprGolden { name: "gguf_iq3_xxs", repr: "gguf_iq3_xxs", layout: "packet", kind: "external", packet_size: 98, packet_alignment: 2, group: 256, group_multiple: 0, fp4_mma: false, noise_bits: None, schema_hash: 0x259cc70892ab8f3b, decode_hash: None },
    ReprGolden { name: "gguf_iq2_xxs", repr: "gguf_iq2_xxs", layout: "packet", kind: "external", packet_size: 66, packet_alignment: 2, group: 256, group_multiple: 0, fp4_mma: false, noise_bits: None, schema_hash: 0x7d96ad3501b5667b, decode_hash: None },
    ReprGolden { name: "gguf_q4_1", repr: "gguf_q4_1", layout: "packet", kind: "external", packet_size: 20, packet_alignment: 4, group: 32, group_multiple: 0, fp4_mma: false, noise_bits: None, schema_hash: 0xf7a5f036d2094ddb, decode_hash: None },
    ReprGolden { name: "gguf_q2_k", repr: "gguf_q2_k", layout: "packet", kind: "external", packet_size: 84, packet_alignment: 4, group: 256, group_multiple: 0, fp4_mma: false, noise_bits: None, schema_hash: 0xade2ec8babcc5814, decode_hash: None },
    ReprGolden { name: "gguf_tq2_0", repr: "gguf_tq2_0", layout: "packet", kind: "external", packet_size: 66, packet_alignment: 2, group: 256, group_multiple: 0, fp4_mma: false, noise_bits: None, schema_hash: 0xfd5e6341023a44ad, decode_hash: None },
    ReprGolden { name: "gguf_q1_0", repr: "gguf_q1_0", layout: "packet", kind: "external", packet_size: 18, packet_alignment: 2, group: 128, group_multiple: 0, fp4_mma: false, noise_bits: None, schema_hash: 0x68a1e8e025c888ef, decode_hash: None },
    ReprGolden { name: "gguf_q2_0", repr: "gguf_q2_0", layout: "packet", kind: "external", packet_size: 18, packet_alignment: 2, group: 64, group_multiple: 0, fp4_mma: false, noise_bits: None, schema_hash: 0xf7442f361ac24acc, decode_hash: None },
    ReprGolden { name: "gguf_iq2_s", repr: "gguf_iq2_s", layout: "packet", kind: "external", packet_size: 82, packet_alignment: 2, group: 256, group_multiple: 0, fp4_mma: false, noise_bits: None, schema_hash: 0x7b67cd880aaf9694, decode_hash: None },
    ReprGolden { name: "gguf_iq1_s", repr: "gguf_iq1_s", layout: "packet", kind: "external", packet_size: 50, packet_alignment: 2, group: 256, group_multiple: 0, fp4_mma: false, noise_bits: None, schema_hash: 0xf8403aebb7214109, decode_hash: None },
    ReprGolden { name: "gguf_iq1_m", repr: "gguf_iq1_m", layout: "packet", kind: "external", packet_size: 56, packet_alignment: 4, group: 256, group_multiple: 0, fp4_mma: false, noise_bits: None, schema_hash: 0xb766ba613a376da9, decode_hash: None },
    ReprGolden { name: "gguf_tq1_0", repr: "gguf_tq1_0", layout: "packet", kind: "external", packet_size: 54, packet_alignment: 2, group: 256, group_multiple: 0, fp4_mma: false, noise_bits: None, schema_hash: 0x0bdf6a00a4f55256, decode_hash: None },
    ReprGolden { name: "gguf_f8_e4m3_e8m0_1x32", repr: "gguf_f8_e4m3_e8m0_1x32", layout: "packet", kind: "external", packet_size: 33, packet_alignment: 1, group: 32, group_multiple: 0, fp4_mma: false, noise_bits: None, schema_hash: 0x9d90a71f5b055889, decode_hash: None },
    ReprGolden { name: "gguf_f8_e4m3_e8m0_32x32", repr: "gguf_f8_e4m3_e8m0_32x32", layout: "packet", kind: "external", packet_size: 33, packet_alignment: 1, group: 32, group_multiple: 0, fp4_mma: false, noise_bits: None, schema_hash: 0x5407b7281721d49e, decode_hash: None },
    ReprGolden { name: "gguf_f8_e4m3_f32_128x128", repr: "gguf_f8_e4m3_f32_128x128", layout: "packet", kind: "external", packet_size: 132, packet_alignment: 4, group: 128, group_multiple: 0, fp4_mma: false, noise_bits: None, schema_hash: 0xcab069c9be3728ab, decode_hash: None },
    ReprGolden { name: "q3k@rows16", repr: "q3k", layout: "rows16", kind: "packed_rows", packet_size: 112, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4595242870852457712), schema_hash: 0xaf10bdd6347346a0, decode_hash: Some(0x96c12a262d7c34ff) },
    ReprGolden { name: "q3k@rows8", repr: "q3k", layout: "rows8", kind: "packed_rows", packet_size: 112, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4595242870852457712), schema_hash: 0xba14f3b9bcb688ae, decode_hash: Some(0x3e1080b6a52c7679) },
    ReprGolden { name: "q3k@mma16", repr: "q3k", layout: "mma16", kind: "packed_rows", packet_size: 112, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4595242870852457712), schema_hash: 0x332824a970c611c1, decode_hash: Some(0x9070ed9d8c07bf35) },
    ReprGolden { name: "q3k@rows32", repr: "q3k", layout: "rows32", kind: "packed_rows", packet_size: 112, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4595242870852457712), schema_hash: 0x82c43f1525b27de5, decode_hash: Some(0x46f4610d2534974c) },
    ReprGolden { name: "iq3s@rows16", repr: "iq3s", layout: "rows16", kind: "packed_rows", packet_size: 112, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4591599043711951270), schema_hash: 0x54d864c3584ec52d, decode_hash: Some(0x8061340ddb4e6435) },
    ReprGolden { name: "iq3s@rows8", repr: "iq3s", layout: "rows8", kind: "packed_rows", packet_size: 112, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4591599043711951270), schema_hash: 0x0794a97277c2531f, decode_hash: Some(0x76cf683cb2bd4194) },
    ReprGolden { name: "iq3s@mma16", repr: "iq3s", layout: "mma16", kind: "packed_rows", packet_size: 112, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4591599043711951270), schema_hash: 0xa6a893397d203f3a, decode_hash: Some(0xe0712714db9ec91e) },
    ReprGolden { name: "iq3s@rows32", repr: "iq3s", layout: "rows32", kind: "packed_rows", packet_size: 112, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4591599043711951270), schema_hash: 0x296aee25b95b5f6e, decode_hash: Some(0xf274ee174007468a) },
    ReprGolden { name: "q4k@rows16", repr: "q4k", layout: "rows16", kind: "packed_rows", packet_size: 144, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4591020172531939373), schema_hash: 0xe64ed999e008e8d0, decode_hash: Some(0x384a6ebfffc0d616) },
    ReprGolden { name: "q4k@rows8", repr: "q4k", layout: "rows8", kind: "packed_rows", packet_size: 144, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4591020172531939373), schema_hash: 0x3697195db19f6d89, decode_hash: Some(0xdaba78cec4c4a6d3) },
    ReprGolden { name: "q4k@mma16", repr: "q4k", layout: "mma16", kind: "packed_rows", packet_size: 144, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4591020172531939373), schema_hash: 0x215ca0c8c9291953, decode_hash: Some(0x92775910ab4f479b) },
    ReprGolden { name: "q4k@rows32", repr: "q4k", layout: "rows32", kind: "packed_rows", packet_size: 144, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4591020172531939373), schema_hash: 0xab184ee560edc489, decode_hash: Some(0xeb3fe7d6ccce3c05) },
    ReprGolden { name: "q5k@rows16", repr: "q5k", layout: "rows16", kind: "packed_rows", packet_size: 176, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4586407019933170175), schema_hash: 0x7435f4e38de2fb0d, decode_hash: Some(0x29cd77d2b4d36ed5) },
    ReprGolden { name: "q5k@rows8", repr: "q5k", layout: "rows8", kind: "packed_rows", packet_size: 176, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4586407019933170175), schema_hash: 0xeb992437e7230654, decode_hash: Some(0x4fbbd3df68784aa4) },
    ReprGolden { name: "q5k@mma16", repr: "q5k", layout: "mma16", kind: "packed_rows", packet_size: 176, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4586407019933170175), schema_hash: 0xf7516c8537f30422, decode_hash: Some(0xeeb43c580fd09806) },
    ReprGolden { name: "q5k@rows32", repr: "q5k", layout: "rows32", kind: "packed_rows", packet_size: 176, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4586407019933170175), schema_hash: 0xc3c10cce4b542542, decode_hash: Some(0x31d7627347bc8b01) },
    ReprGolden { name: "q6k@rows16", repr: "q6k", layout: "rows16", kind: "packed_rows", packet_size: 212, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4581790402352242553), schema_hash: 0xb6ef4c33388b3e7c, decode_hash: Some(0x5fea6ba24753630a) },
    ReprGolden { name: "q6k@rows8", repr: "q6k", layout: "rows8", kind: "packed_rows", packet_size: 212, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4581790402352242553), schema_hash: 0xf80299cbfb3ddf3d, decode_hash: Some(0x9786084e3c6a7120) },
    ReprGolden { name: "q6k@mma16", repr: "q6k", layout: "mma16", kind: "packed_rows", packet_size: 212, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4581790402352242553), schema_hash: 0x61470622ed893c16, decode_hash: Some(0x17ebd84d3254e9a0) },
    ReprGolden { name: "q6k@rows32", repr: "q6k", layout: "rows32", kind: "packed_rows", packet_size: 212, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4581790402352242553), schema_hash: 0xa1fdfe8f3c992d4b, decode_hash: Some(0xe4f58a17af242a87) },
    ReprGolden { name: "q8g32s@rows16", repr: "q8g32s", layout: "rows16", kind: "packed_rows", packet_size: 36, packet_alignment: 4, group: 32, group_multiple: 1, fp4_mma: false, noise_bits: Some(4573296826934573261), schema_hash: 0xee2b09baeda3ad8d, decode_hash: Some(0x28173b80af380017) },
    ReprGolden { name: "q8g32s@rows8", repr: "q8g32s", layout: "rows8", kind: "packed_rows", packet_size: 36, packet_alignment: 4, group: 32, group_multiple: 1, fp4_mma: false, noise_bits: Some(4573296826934573261), schema_hash: 0x71915aec68341cda, decode_hash: Some(0x6efc453ab5cc8ffc) },
    ReprGolden { name: "q8g32s@mma16", repr: "q8g32s", layout: "mma16", kind: "packed_rows", packet_size: 36, packet_alignment: 4, group: 32, group_multiple: 2, fp4_mma: false, noise_bits: Some(4573296826934573261), schema_hash: 0x771a2cc407faeffc, decode_hash: Some(0xdb3a96a81342dc7b) },
    ReprGolden { name: "q8g32s@rows32", repr: "q8g32s", layout: "rows32", kind: "packed_rows", packet_size: 36, packet_alignment: 4, group: 32, group_multiple: 1, fp4_mma: false, noise_bits: Some(4573296826934573261), schema_hash: 0x68e5fa287586c995, decode_hash: Some(0xc90bf7477deb6de3) },
    ReprGolden { name: "iq4g32s@rows16", repr: "iq4g32s", layout: "rows16", kind: "packed_rows", packet_size: 20, packet_alignment: 4, group: 32, group_multiple: 1, fp4_mma: false, noise_bits: Some(4590902924964720955), schema_hash: 0x406ba74b584af897, decode_hash: Some(0xe6bff81d847df423) },
    ReprGolden { name: "iq4g32s@rows8", repr: "iq4g32s", layout: "rows8", kind: "packed_rows", packet_size: 20, packet_alignment: 4, group: 32, group_multiple: 1, fp4_mma: false, noise_bits: Some(4590902924964720955), schema_hash: 0x7c8843f408bca5fe, decode_hash: Some(0xd8efcd2f4b77383a) },
    ReprGolden { name: "iq4g32s@mma16", repr: "iq4g32s", layout: "mma16", kind: "packed_rows", packet_size: 20, packet_alignment: 4, group: 32, group_multiple: 2, fp4_mma: false, noise_bits: Some(4590902924964720955), schema_hash: 0x81115ecb0b1a9ed8, decode_hash: Some(0xb8e2483c0f1b46bf) },
    ReprGolden { name: "iq4g32s@rows32", repr: "iq4g32s", layout: "rows32", kind: "packed_rows", packet_size: 20, packet_alignment: 4, group: 32, group_multiple: 1, fp4_mma: false, noise_bits: Some(4590902924964720955), schema_hash: 0xfa78521e0fc2275e, decode_hash: Some(0x788d5e7da2c983d7) },
    ReprGolden { name: "iq4xs@rows16", repr: "iq4xs", layout: "rows16", kind: "packed_rows", packet_size: 136, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4590902924964720955), schema_hash: 0xea4fd1a7aa534e7b, decode_hash: Some(0xb96bfaefa4990049) },
    ReprGolden { name: "iq4xs@rows8", repr: "iq4xs", layout: "rows8", kind: "packed_rows", packet_size: 136, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4590902924964720955), schema_hash: 0x2a117a15c3aff14c, decode_hash: Some(0xa73089fdbe086bc7) },
    ReprGolden { name: "iq4xs@mma16", repr: "iq4xs", layout: "mma16", kind: "packed_rows", packet_size: 136, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4590902924964720955), schema_hash: 0x666ec3d86b94c9b5, decode_hash: Some(0x7982169f0a6057f2) },
    ReprGolden { name: "iq4xs@rows32", repr: "iq4xs", layout: "rows32", kind: "packed_rows", packet_size: 136, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4590902924964720955), schema_hash: 0xe64be03dfbf7e346, decode_hash: Some(0xabe86689ef411c75) },
    ReprGolden { name: "q4g32s@rows16", repr: "q4g32s", layout: "rows16", kind: "packed_rows", packet_size: 20, packet_alignment: 4, group: 32, group_multiple: 1, fp4_mma: false, noise_bits: Some(4591291950090060096), schema_hash: 0x8609542abd2222b8, decode_hash: Some(0xacb139cacb6b0dec) },
    ReprGolden { name: "q4g32s@rows8", repr: "q4g32s", layout: "rows8", kind: "packed_rows", packet_size: 20, packet_alignment: 4, group: 32, group_multiple: 1, fp4_mma: false, noise_bits: Some(4591291950090060096), schema_hash: 0xdea2915bd4db728f, decode_hash: Some(0xa0b78e051b937a5a) },
    ReprGolden { name: "q4g32s@mma16", repr: "q4g32s", layout: "mma16", kind: "packed_rows", packet_size: 20, packet_alignment: 4, group: 32, group_multiple: 2, fp4_mma: false, noise_bits: Some(4591291950090060096), schema_hash: 0x7d11973669107869, decode_hash: Some(0x550261f7d0f75739) },
    ReprGolden { name: "q4g32s@rows32", repr: "q4g32s", layout: "rows32", kind: "packed_rows", packet_size: 20, packet_alignment: 4, group: 32, group_multiple: 1, fp4_mma: false, noise_bits: Some(4591291950090060096), schema_hash: 0xcea469015010db33, decode_hash: Some(0x4e90a81a37a44744) },
    ReprGolden { name: "q5g32s@rows16", repr: "q5g32s", layout: "rows16", kind: "packed_rows", packet_size: 24, packet_alignment: 4, group: 32, group_multiple: 1, fp4_mma: false, noise_bits: Some(4586802839250578074), schema_hash: 0x5b95706ba88a4d27, decode_hash: Some(0xd972d6a8bbb39bfd) },
    ReprGolden { name: "q5g32s@rows8", repr: "q5g32s", layout: "rows8", kind: "packed_rows", packet_size: 24, packet_alignment: 4, group: 32, group_multiple: 1, fp4_mma: false, noise_bits: Some(4586802839250578074), schema_hash: 0x24d6e97b839afe6d, decode_hash: Some(0xd6cff47fe6047742) },
    ReprGolden { name: "q5g32s@mma16", repr: "q5g32s", layout: "mma16", kind: "packed_rows", packet_size: 24, packet_alignment: 4, group: 32, group_multiple: 4, fp4_mma: false, noise_bits: Some(4586802839250578074), schema_hash: 0x97b3dec0c13f3544, decode_hash: Some(0xa35f7908b2e28342) },
    ReprGolden { name: "q5g32s@rows32", repr: "q5g32s", layout: "rows32", kind: "packed_rows", packet_size: 24, packet_alignment: 4, group: 32, group_multiple: 1, fp4_mma: false, noise_bits: Some(4586802839250578074), schema_hash: 0x1f7e5794057f6652, decode_hash: Some(0xd235130ca6f27f3c) },
    ReprGolden { name: "q5g32@rows16", repr: "q5g32", layout: "rows16", kind: "packed_rows", packet_size: 24, packet_alignment: 4, group: 32, group_multiple: 1, fp4_mma: false, noise_bits: Some(4586407019933170175), schema_hash: 0x0145ceeddc2680e0, decode_hash: Some(0x6f5d58b51d483901) },
    ReprGolden { name: "q5g32@rows8", repr: "q5g32", layout: "rows8", kind: "packed_rows", packet_size: 24, packet_alignment: 4, group: 32, group_multiple: 1, fp4_mma: false, noise_bits: Some(4586407019933170175), schema_hash: 0x56d0179560aae9b3, decode_hash: Some(0x9f4425ff3940551b) },
    ReprGolden { name: "q5g32@mma16", repr: "q5g32", layout: "mma16", kind: "packed_rows", packet_size: 24, packet_alignment: 4, group: 32, group_multiple: 4, fp4_mma: false, noise_bits: Some(4586407019933170175), schema_hash: 0x9693245be2fbbd5a, decode_hash: Some(0x379cc5bbd118e324) },
    ReprGolden { name: "q5g32@rows32", repr: "q5g32", layout: "rows32", kind: "packed_rows", packet_size: 24, packet_alignment: 4, group: 32, group_multiple: 1, fp4_mma: false, noise_bits: Some(4586407019933170175), schema_hash: 0x25de071467356b02, decode_hash: Some(0xa3f9e516a0c5c0fd) },
    ReprGolden { name: "mxfp4g32@rows16", repr: "mxfp4g32", layout: "rows16", kind: "packed_rows", packet_size: 17, packet_alignment: 1, group: 32, group_multiple: 1, fp4_mma: false, noise_bits: Some(4592321260605635150), schema_hash: 0x9c1470cdd09fef40, decode_hash: Some(0x267ba10f9b113f92) },
    ReprGolden { name: "mxfp4g32@rows8", repr: "mxfp4g32", layout: "rows8", kind: "packed_rows", packet_size: 17, packet_alignment: 1, group: 32, group_multiple: 1, fp4_mma: false, noise_bits: Some(4592321260605635150), schema_hash: 0xeea0296bf4d5fcbc, decode_hash: Some(0x57d362921ab7e24e) },
    ReprGolden { name: "mxfp4g32@mma16", repr: "mxfp4g32", layout: "mma16", kind: "packed_rows", packet_size: 17, packet_alignment: 1, group: 32, group_multiple: 2, fp4_mma: false, noise_bits: Some(4592321260605635150), schema_hash: 0x0ab604b4b433e899, decode_hash: Some(0x09d05886d8ac7d8f) },
    ReprGolden { name: "mxfp4g32@rows32", repr: "mxfp4g32", layout: "rows32", kind: "packed_rows", packet_size: 17, packet_alignment: 1, group: 32, group_multiple: 1, fp4_mma: false, noise_bits: Some(4592321260605635150), schema_hash: 0x012dc764ddac45a5, decode_hash: Some(0xa8beac4a237f2ed2) },
    ReprGolden { name: "nvfp4g16@rows16", repr: "nvfp4g16", layout: "rows16", kind: "packed_rows", packet_size: 36, packet_alignment: 1, group: 64, group_multiple: 1, fp4_mma: false, noise_bits: Some(4592321260605635150), schema_hash: 0xcdddae03dc7973ad, decode_hash: Some(0xbc2a9ba1de58d4a9) },
    ReprGolden { name: "nvfp4g16a4@rows16", repr: "nvfp4g16", layout: "rows16", kind: "packed_rows", packet_size: 36, packet_alignment: 1, group: 64, group_multiple: 1, fp4_mma: false, noise_bits: Some(4592321260605635150), schema_hash: 0x1750f7eab5c0f742, decode_hash: Some(0x454d355e130c3abb) },
    ReprGolden { name: "nvfp4g16a4f@rows16", repr: "nvfp4g16", layout: "rows16", kind: "packed_rows", packet_size: 36, packet_alignment: 1, group: 64, group_multiple: 1, fp4_mma: false, noise_bits: Some(4592321260605635150), schema_hash: 0x4deaeaa9288b8a85, decode_hash: Some(0xc9d40b2f09e96557) },
    ReprGolden { name: "nvfp4g16@rows8", repr: "nvfp4g16", layout: "rows8", kind: "packed_rows", packet_size: 36, packet_alignment: 1, group: 64, group_multiple: 1, fp4_mma: false, noise_bits: Some(4592321260605635150), schema_hash: 0xbb0180ad69a5ed16, decode_hash: Some(0x39851ae6774fb1e2) },
    ReprGolden { name: "nvfp4g16a4@rows8", repr: "nvfp4g16", layout: "rows8", kind: "packed_rows", packet_size: 36, packet_alignment: 1, group: 64, group_multiple: 1, fp4_mma: false, noise_bits: Some(4592321260605635150), schema_hash: 0x34cd726f4b139f42, decode_hash: Some(0x02e760db99552f23) },
    ReprGolden { name: "nvfp4g16a4f@rows8", repr: "nvfp4g16", layout: "rows8", kind: "packed_rows", packet_size: 36, packet_alignment: 1, group: 64, group_multiple: 1, fp4_mma: false, noise_bits: Some(4592321260605635150), schema_hash: 0x9c1bf645a7503b7a, decode_hash: Some(0x83f6576f804c3e8d) },
    ReprGolden { name: "nvfp4g16@mma16", repr: "nvfp4g16", layout: "mma16", kind: "packed_rows", packet_size: 36, packet_alignment: 1, group: 64, group_multiple: 1, fp4_mma: false, noise_bits: Some(4592321260605635150), schema_hash: 0x015e56436e2c21a9, decode_hash: Some(0xc90f125a1f2d46b5) },
    ReprGolden { name: "nvfp4g16a4@mma16", repr: "nvfp4g16", layout: "mma16", kind: "packed_rows", packet_size: 36, packet_alignment: 1, group: 64, group_multiple: 1, fp4_mma: true, noise_bits: Some(4592321260605635150), schema_hash: 0x93e65981ce117b47, decode_hash: Some(0x0b5309d54431df35) },
    ReprGolden { name: "nvfp4g16a4f@mma16", repr: "nvfp4g16", layout: "mma16", kind: "packed_rows", packet_size: 36, packet_alignment: 1, group: 64, group_multiple: 1, fp4_mma: true, noise_bits: Some(4592321260605635150), schema_hash: 0x99488d70404e2b04, decode_hash: Some(0x73fa07d5f822d5d8) },
    ReprGolden { name: "nvfp4g16@rows32", repr: "nvfp4g16", layout: "rows32", kind: "packed_rows", packet_size: 36, packet_alignment: 1, group: 64, group_multiple: 1, fp4_mma: false, noise_bits: Some(4592321260605635150), schema_hash: 0x145819757a68b98e, decode_hash: Some(0x6c574617465a9f33) },
    ReprGolden { name: "nvfp4g16a4@rows32", repr: "nvfp4g16", layout: "rows32", kind: "packed_rows", packet_size: 36, packet_alignment: 1, group: 64, group_multiple: 1, fp4_mma: false, noise_bits: Some(4592321260605635150), schema_hash: 0xf0376dd4b25072d0, decode_hash: Some(0x45058162d388a94a) },
    ReprGolden { name: "nvfp4g16a4f@rows32", repr: "nvfp4g16", layout: "rows32", kind: "packed_rows", packet_size: 36, packet_alignment: 1, group: 64, group_multiple: 1, fp4_mma: false, noise_bits: Some(4592321260605635150), schema_hash: 0xd2b954ff40f9d453, decode_hash: Some(0x93c54505dc82c438) },
    ReprGolden { name: "iq2xs@rows16", repr: "iq2xs", layout: "rows16", kind: "packed_rows", packet_size: 76, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4597994319581481241), schema_hash: 0xcac9c3252be467c3, decode_hash: Some(0x902d7b12935c522a) },
    ReprGolden { name: "iq2xs@rows8", repr: "iq2xs", layout: "rows8", kind: "packed_rows", packet_size: 76, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4597994319581481241), schema_hash: 0x70958fbc6c2b3f1f, decode_hash: Some(0x56298a613bc49dab) },
    ReprGolden { name: "iq2xs@mma16", repr: "iq2xs", layout: "mma16", kind: "packed_rows", packet_size: 76, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4597994319581481241), schema_hash: 0xf8076afc15ecd9b7, decode_hash: Some(0xcf05e0ef1ceae184) },
    ReprGolden { name: "iq2xs@rows32", repr: "iq2xs", layout: "rows32", kind: "packed_rows", packet_size: 76, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4597994319581481241), schema_hash: 0x33144ae559a8d088, decode_hash: Some(0x402cb0e731b45274) },
    ReprGolden { name: "iq3xxs@rows16", repr: "iq3xxs", layout: "rows16", kind: "packed_rows", packet_size: 104, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4591414837838592084), schema_hash: 0x778065508019d97d, decode_hash: Some(0x827a688e34e133ba) },
    ReprGolden { name: "iq3xxs@rows8", repr: "iq3xxs", layout: "rows8", kind: "packed_rows", packet_size: 104, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4591414837838592084), schema_hash: 0xc1f53cd4ba3388c5, decode_hash: Some(0x73b7aec68b7f4936) },
    ReprGolden { name: "iq3xxs@mma16", repr: "iq3xxs", layout: "mma16", kind: "packed_rows", packet_size: 104, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4591414837838592084), schema_hash: 0x738ade5a8c0fe980, decode_hash: Some(0x0f8a349c9339d917) },
    ReprGolden { name: "iq3xxs@rows32", repr: "iq3xxs", layout: "rows32", kind: "packed_rows", packet_size: 104, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4591414837838592084), schema_hash: 0x77f493fc695d8401, decode_hash: Some(0xafeb210d163a69f4) },
    ReprGolden { name: "iq2xxs@rows16", repr: "iq2xxs", layout: "rows16", kind: "packed_rows", packet_size: 72, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4598513523978380190), schema_hash: 0x31dd0ca162317976, decode_hash: Some(0xf5b9e499e04c7567) },
    ReprGolden { name: "iq2xxs@rows8", repr: "iq2xxs", layout: "rows8", kind: "packed_rows", packet_size: 72, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4598513523978380190), schema_hash: 0x6162c5733182db26, decode_hash: Some(0x8810755a5f83b5b3) },
    ReprGolden { name: "iq2xxs@mma16", repr: "iq2xxs", layout: "mma16", kind: "packed_rows", packet_size: 72, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4598513523978380190), schema_hash: 0x66481ceb4a52254b, decode_hash: Some(0xce24446c7d8acb47) },
    ReprGolden { name: "iq2xxs@rows32", repr: "iq2xxs", layout: "rows32", kind: "packed_rows", packet_size: 72, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4598513523978380190), schema_hash: 0xfe29793de61cf223, decode_hash: Some(0x87394b585578f290) },
    ReprGolden { name: "q4g32@rows16", repr: "q4g32", layout: "rows16", kind: "packed_rows", packet_size: 20, packet_alignment: 4, group: 32, group_multiple: 1, fp4_mma: false, noise_bits: Some(4591020172531939373), schema_hash: 0x1ed9e878da27442a, decode_hash: Some(0x5e76f396f482e4ef) },
    ReprGolden { name: "q4g32@rows8", repr: "q4g32", layout: "rows8", kind: "packed_rows", packet_size: 20, packet_alignment: 4, group: 32, group_multiple: 1, fp4_mma: false, noise_bits: Some(4591020172531939373), schema_hash: 0xdf2f0ca2bfd318d2, decode_hash: Some(0x279b039a13da76b5) },
    ReprGolden { name: "q4g32@mma16", repr: "q4g32", layout: "mma16", kind: "packed_rows", packet_size: 20, packet_alignment: 4, group: 32, group_multiple: 2, fp4_mma: false, noise_bits: Some(4591020172531939373), schema_hash: 0x2c4bb36868f8f4de, decode_hash: Some(0xdd1aaf1011984fc1) },
    ReprGolden { name: "q4g32@rows32", repr: "q4g32", layout: "rows32", kind: "packed_rows", packet_size: 20, packet_alignment: 4, group: 32, group_multiple: 1, fp4_mma: false, noise_bits: Some(4591020172531939373), schema_hash: 0xebf09ad0d57b3636, decode_hash: Some(0xa0bc8573a6831b15) },
    ReprGolden { name: "q2k@rows16", repr: "q2k", layout: "rows16", kind: "packed_rows", packet_size: 84, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4599893953215669795), schema_hash: 0x8e1c50bc3e3f2ffa, decode_hash: Some(0x1baa3e8b8e777692) },
    ReprGolden { name: "q2k@rows8", repr: "q2k", layout: "rows8", kind: "packed_rows", packet_size: 84, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4599893953215669795), schema_hash: 0xbe62bf9308a307a6, decode_hash: Some(0x4e124b118c61f250) },
    ReprGolden { name: "q2k@mma16", repr: "q2k", layout: "mma16", kind: "packed_rows", packet_size: 84, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4599893953215669795), schema_hash: 0xfa67185c049c4c2d, decode_hash: Some(0x4b32bc49dfe6523b) },
    ReprGolden { name: "q2k@rows32", repr: "q2k", layout: "rows32", kind: "packed_rows", packet_size: 84, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4599893953215669795), schema_hash: 0x9cf9a18d22ce85c5, decode_hash: Some(0xa29782beea0cad56) },
    ReprGolden { name: "q2g256@rows16", repr: "q2g256", layout: "rows16", kind: "packed_rows", packet_size: 68, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4601286264383359827), schema_hash: 0x2fbb3ed92b80ebfd, decode_hash: Some(0x791b7aeca45f1526) },
    ReprGolden { name: "q2g256@rows8", repr: "q2g256", layout: "rows8", kind: "packed_rows", packet_size: 68, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4601286264383359827), schema_hash: 0xb4ac75bd7254f301, decode_hash: Some(0xe23e5dbfa97cfc62) },
    ReprGolden { name: "q2g256@mma16", repr: "q2g256", layout: "mma16", kind: "packed_rows", packet_size: 68, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4601286264383359827), schema_hash: 0xa767567c1d805324, decode_hash: Some(0xb6bf3f34fbc78f3c) },
    ReprGolden { name: "q2g256@rows32", repr: "q2g256", layout: "rows32", kind: "packed_rows", packet_size: 68, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4601286264383359827), schema_hash: 0xa3537060f801af2e, decode_hash: Some(0x29f56fa6e89b6f8a) },
    ReprGolden { name: "q1g128@rows16", repr: "q1g128", layout: "rows16", kind: "packed_rows", packet_size: 20, packet_alignment: 4, group: 128, group_multiple: 1, fp4_mma: false, noise_bits: Some(4602678819172646912), schema_hash: 0x0474bf6c7b35a4c5, decode_hash: Some(0xa96c77022809b445) },
    ReprGolden { name: "q1g128@rows8", repr: "q1g128", layout: "rows8", kind: "packed_rows", packet_size: 20, packet_alignment: 4, group: 128, group_multiple: 1, fp4_mma: false, noise_bits: Some(4602678819172646912), schema_hash: 0x3936c485b98572e9, decode_hash: Some(0x9a0c97f73fd9d859) },
    ReprGolden { name: "q1g128@mma16", repr: "q1g128", layout: "mma16", kind: "packed_rows", packet_size: 20, packet_alignment: 4, group: 128, group_multiple: 1, fp4_mma: false, noise_bits: Some(4602678819172646912), schema_hash: 0x3162cc199f4fefe7, decode_hash: Some(0xe5df66d1f12b1d6d) },
    ReprGolden { name: "q1g128@rows32", repr: "q1g128", layout: "rows32", kind: "packed_rows", packet_size: 20, packet_alignment: 4, group: 128, group_multiple: 1, fp4_mma: false, noise_bits: Some(4602678819172646912), schema_hash: 0x7a17bd83de0a1345, decode_hash: Some(0x8858e89524f93b15) },
    ReprGolden { name: "q2g64@rows16", repr: "q2g64", layout: "rows16", kind: "packed_rows", packet_size: 20, packet_alignment: 4, group: 64, group_multiple: 1, fp4_mma: false, noise_bits: Some(4600466631598693323), schema_hash: 0x093ebdf0c52d00b6, decode_hash: Some(0xea03fddac301b419) },
    ReprGolden { name: "q2g64@rows8", repr: "q2g64", layout: "rows8", kind: "packed_rows", packet_size: 20, packet_alignment: 4, group: 64, group_multiple: 1, fp4_mma: false, noise_bits: Some(4600466631598693323), schema_hash: 0xcb75c249333cacf7, decode_hash: Some(0x7ffd196ab725c694) },
    ReprGolden { name: "q2g64@mma16", repr: "q2g64", layout: "mma16", kind: "packed_rows", packet_size: 20, packet_alignment: 4, group: 64, group_multiple: 1, fp4_mma: false, noise_bits: Some(4600466631598693323), schema_hash: 0x762f9bb103e1791b, decode_hash: Some(0xd2b2ec44362b537f) },
    ReprGolden { name: "q2g64@rows32", repr: "q2g64", layout: "rows32", kind: "packed_rows", packet_size: 20, packet_alignment: 4, group: 64, group_multiple: 1, fp4_mma: false, noise_bits: Some(4600466631598693323), schema_hash: 0x8066e24023072124, decode_hash: Some(0x21fff4b5ad7f2f34) },
    ReprGolden { name: "iq2s@rows16", repr: "iq2s", layout: "rows16", kind: "packed_rows", packet_size: 84, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4597994319581481241), schema_hash: 0xda7227e8f9d5e086, decode_hash: Some(0x29b19fe318cdbaa2) },
    ReprGolden { name: "iq2s@rows8", repr: "iq2s", layout: "rows8", kind: "packed_rows", packet_size: 84, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4597994319581481241), schema_hash: 0x07ca3848c7117536, decode_hash: Some(0xff225c30ea7e26ef) },
    ReprGolden { name: "iq2s@mma16", repr: "iq2s", layout: "mma16", kind: "packed_rows", packet_size: 84, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4597994319581481241), schema_hash: 0x3799bb0a67238f62, decode_hash: Some(0xf9df74818c771447) },
    ReprGolden { name: "iq2s@rows32", repr: "iq2s", layout: "rows32", kind: "packed_rows", packet_size: 84, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4597994319581481241), schema_hash: 0x0251e8eacea02068, decode_hash: Some(0x582ece6d22746734) },
    ReprGolden { name: "iq1s@rows16", repr: "iq1s", layout: "rows16", kind: "packed_rows", packet_size: 56, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4600564896585936721), schema_hash: 0x705acf274990222f, decode_hash: Some(0xa273e57d216ae616) },
    ReprGolden { name: "iq1s@rows8", repr: "iq1s", layout: "rows8", kind: "packed_rows", packet_size: 56, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4600564896585936721), schema_hash: 0x7c48b50a533d36dc, decode_hash: Some(0x66e4c2634a95484f) },
    ReprGolden { name: "iq1s@mma16", repr: "iq1s", layout: "mma16", kind: "packed_rows", packet_size: 56, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4600564896585936721), schema_hash: 0x233b7048044053d2, decode_hash: Some(0x9139dd4c20904e57) },
    ReprGolden { name: "iq1s@rows32", repr: "iq1s", layout: "rows32", kind: "packed_rows", packet_size: 56, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4600564896585936721), schema_hash: 0x8fae64ad83bc3eb9, decode_hash: Some(0x658be36cd89abe87) },
    ReprGolden { name: "iq1m@rows16", repr: "iq1m", layout: "rows16", kind: "packed_rows", packet_size: 56, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4598967825764268119), schema_hash: 0xf7b67d88c9b2ffe2, decode_hash: Some(0xae6173f805664eba) },
    ReprGolden { name: "iq1m@rows8", repr: "iq1m", layout: "rows8", kind: "packed_rows", packet_size: 56, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4598967825764268119), schema_hash: 0xab1278faf4d528da, decode_hash: Some(0xf08c962e84fc1b30) },
    ReprGolden { name: "iq1m@mma16", repr: "iq1m", layout: "mma16", kind: "packed_rows", packet_size: 56, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4598967825764268119), schema_hash: 0x71abb765732f96d3, decode_hash: Some(0x7d4fcedf4a3cd261) },
    ReprGolden { name: "iq1m@rows32", repr: "iq1m", layout: "rows32", kind: "packed_rows", packet_size: 56, packet_alignment: 4, group: 256, group_multiple: 1, fp4_mma: false, noise_bits: Some(4598967825764268119), schema_hash: 0x43ea5e67c6ce09ec, decode_hash: Some(0xc6473eb6ca2acf1c) },
    ReprGolden { name: "mxfp8g32@rows16", repr: "mxfp8g32", layout: "rows16", kind: "packed_rows", packet_size: 33, packet_alignment: 1, group: 32, group_multiple: 1, fp4_mma: false, noise_bits: Some(4583314061350894158), schema_hash: 0x6a0269dc1cea8d9a, decode_hash: Some(0x97f63bcaccf3a960) },
    ReprGolden { name: "mxfp8g32a8@rows16", repr: "mxfp8g32", layout: "rows16", kind: "packed_rows", packet_size: 33, packet_alignment: 1, group: 32, group_multiple: 1, fp4_mma: false, noise_bits: Some(4583314061350894158), schema_hash: 0x9eaf18b21e540fe7, decode_hash: Some(0xf45e374621a1664e) },
    ReprGolden { name: "mxfp8g32@rows8", repr: "mxfp8g32", layout: "rows8", kind: "packed_rows", packet_size: 33, packet_alignment: 1, group: 32, group_multiple: 1, fp4_mma: false, noise_bits: Some(4583314061350894158), schema_hash: 0x9fda3ed10c8b9dcb, decode_hash: Some(0xebe91950d63c2bff) },
    ReprGolden { name: "mxfp8g32a8@rows8", repr: "mxfp8g32", layout: "rows8", kind: "packed_rows", packet_size: 33, packet_alignment: 1, group: 32, group_multiple: 1, fp4_mma: false, noise_bits: Some(4583314061350894158), schema_hash: 0xc1842f7772d2a87e, decode_hash: Some(0x33651c82cf8cb959) },
    ReprGolden { name: "mxfp8g32@mma16", repr: "mxfp8g32", layout: "mma16", kind: "packed_rows", packet_size: 33, packet_alignment: 1, group: 32, group_multiple: 2, fp4_mma: false, noise_bits: Some(4583314061350894158), schema_hash: 0x957e8c4d0e2cb3da, decode_hash: Some(0x83077b767d6b2bde) },
    ReprGolden { name: "mxfp8g32a8@mma16", repr: "mxfp8g32", layout: "mma16", kind: "packed_rows", packet_size: 33, packet_alignment: 1, group: 32, group_multiple: 2, fp4_mma: false, noise_bits: Some(4583314061350894158), schema_hash: 0x3515df2c40af4f30, decode_hash: Some(0x0b4c55a66fa6a3a2) },
    ReprGolden { name: "mxfp8g32@rows32", repr: "mxfp8g32", layout: "rows32", kind: "packed_rows", packet_size: 33, packet_alignment: 1, group: 32, group_multiple: 1, fp4_mma: false, noise_bits: Some(4583314061350894158), schema_hash: 0xccc7e407e0237822, decode_hash: Some(0x497584359ba2e6f7) },
    ReprGolden { name: "mxfp8g32a8@rows32", repr: "mxfp8g32", layout: "rows32", kind: "packed_rows", packet_size: 33, packet_alignment: 1, group: 32, group_multiple: 1, fp4_mma: false, noise_bits: Some(4583314061350894158), schema_hash: 0xd2cb3730c2ac88cb, decode_hash: Some(0x98d68c552639deb3) },
    ReprGolden { name: "fp8g128@rows16", repr: "fp8g128", layout: "rows16", kind: "packed_rows", packet_size: 132, packet_alignment: 4, group: 128, group_multiple: 1, fp4_mma: false, noise_bits: Some(4583314061350894158), schema_hash: 0x3d4b1977c080e428, decode_hash: Some(0xe6295c7b291050d9) },
    ReprGolden { name: "fp8g128@rows8", repr: "fp8g128", layout: "rows8", kind: "packed_rows", packet_size: 132, packet_alignment: 4, group: 128, group_multiple: 1, fp4_mma: false, noise_bits: Some(4583314061350894158), schema_hash: 0x589b85a57b406dae, decode_hash: Some(0xf3081d27a5761a3b) },
    ReprGolden { name: "fp8g128@mma16", repr: "fp8g128", layout: "mma16", kind: "packed_rows", packet_size: 132, packet_alignment: 4, group: 128, group_multiple: 1, fp4_mma: false, noise_bits: Some(4583314061350894158), schema_hash: 0x369911019a6c7e39, decode_hash: Some(0x52a542933e435d67) },
    ReprGolden { name: "fp8g128@rows32", repr: "fp8g128", layout: "rows32", kind: "packed_rows", packet_size: 132, packet_alignment: 4, group: 128, group_multiple: 1, fp4_mma: false, noise_bits: Some(4583314061350894158), schema_hash: 0x8fe49ed7bb5c5ae8, decode_hash: Some(0xf32faa84ac290d91) },
];

const EXPECTED_CONVERSIONS: &[ConvGolden] = &[
    ConvGolden { source: "gguf_q3_k", destination: "q3k", recipe_hash: 0x8676eea2917447aa, repack_bytes_hash: 0xaa63ac154dd8c883, decoded_hash: 0x3e241de6051364d3 },
    ConvGolden { source: "gguf_q3_k", destination: "q3k@rows16", recipe_hash: 0xb40778d339fa971b, repack_bytes_hash: 0x91811d35eba9c162, decoded_hash: 0x1ea626e43d65072f },
    ConvGolden { source: "gguf_q3_k", destination: "q3k@rows8", recipe_hash: 0xc11d44af55467f0b, repack_bytes_hash: 0x059b7f479116a0e9, decoded_hash: 0x06d4767b84c095ac },
    ConvGolden { source: "gguf_q3_k", destination: "q3k@mma16", recipe_hash: 0xbefc048c90e7c478, repack_bytes_hash: 0x278fdc82e508c445, decoded_hash: 0xbbfdf08e1d743463 },
    ConvGolden { source: "gguf_q3_k", destination: "q3k@rows32", recipe_hash: 0xc16aff8d0f697bf7, repack_bytes_hash: 0x244b515628d70e21, decoded_hash: 0x4d37af2b992dbe63 },
    ConvGolden { source: "gguf_iq3_s", destination: "iq3s", recipe_hash: 0xc2854919c63d9008, repack_bytes_hash: 0x6cc6f0a1d886bb98, decoded_hash: 0xde447f947394fd57 },
    ConvGolden { source: "gguf_iq3_s", destination: "iq3s@rows16", recipe_hash: 0xf5649f2498451fdb, repack_bytes_hash: 0xb3779d3bbc0a5526, decoded_hash: 0xab3074d5e6aa037d },
    ConvGolden { source: "gguf_iq3_s", destination: "iq3s@rows8", recipe_hash: 0xfce24fe37d096297, repack_bytes_hash: 0x94dc4d4e5ed0e0e8, decoded_hash: 0xcf3f5db889cd7570 },
    ConvGolden { source: "gguf_iq3_s", destination: "iq3s@mma16", recipe_hash: 0xbdfdf33596d99936, repack_bytes_hash: 0xd642ff09f0f19337, decoded_hash: 0xf6b33ddc3831ce41 },
    ConvGolden { source: "gguf_iq3_s", destination: "iq3s@rows32", recipe_hash: 0xaef67cedec8b672f, repack_bytes_hash: 0x372f7493822f86f5, decoded_hash: 0x26bfe6adb55a2216 },
    ConvGolden { source: "gguf_q4_k", destination: "q4k", recipe_hash: 0x89cfb3f03e1bad72, repack_bytes_hash: 0x260b81c004641970, decoded_hash: 0xe7eade979638d2ec },
    ConvGolden { source: "gguf_q4_k", destination: "q4k@rows16", recipe_hash: 0x28c1b98dbc0782f4, repack_bytes_hash: 0xde3676ea3e9c7bd6, decoded_hash: 0x566c38f5d181d59b },
    ConvGolden { source: "gguf_q4_k", destination: "q4k@rows8", recipe_hash: 0xcf5690a7c7e7667a, repack_bytes_hash: 0x3dd798b8f0f29450, decoded_hash: 0x5bb46c01b3428ada },
    ConvGolden { source: "gguf_q4_k", destination: "q4k@mma16", recipe_hash: 0x1809bec4aaf58e6c, repack_bytes_hash: 0x61b939b3c5d2d5b0, decoded_hash: 0x6c14a2f9abfaa4ca },
    ConvGolden { source: "gguf_q4_k", destination: "q4k@rows32", recipe_hash: 0x2985b47bcfd123d4, repack_bytes_hash: 0xe549f7c6074c2195, decoded_hash: 0x2458da1b1c815eb6 },
    ConvGolden { source: "gguf_q5_k", destination: "q5k", recipe_hash: 0xfc01a4adf9f7ffcd, repack_bytes_hash: 0xaee69af35d48e541, decoded_hash: 0xdea91c7321dbf908 },
    ConvGolden { source: "gguf_q5_k", destination: "q5k@rows16", recipe_hash: 0x6f0e6a8928f3c374, repack_bytes_hash: 0xa3e24e106fbca707, decoded_hash: 0x178c747efcb97a77 },
    ConvGolden { source: "gguf_q5_k", destination: "q5k@rows8", recipe_hash: 0x30a6192b8f6fdba0, repack_bytes_hash: 0xc566ec8ce5d7b853, decoded_hash: 0x9e2ea828fe1de445 },
    ConvGolden { source: "gguf_q5_k", destination: "q5k@mma16", recipe_hash: 0xb367944d22afa04f, repack_bytes_hash: 0x6f502ce0bef9d382, decoded_hash: 0xdd25aaa7ea11a7c9 },
    ConvGolden { source: "gguf_q5_k", destination: "q5k@rows32", recipe_hash: 0xbd91c4a7de1d77d8, repack_bytes_hash: 0xbf0d063544fad48a, decoded_hash: 0xeb2a9a08d60ca5b4 },
    ConvGolden { source: "gguf_q6_k", destination: "q6k", recipe_hash: 0x536b2b124fd15851, repack_bytes_hash: 0x2c7a4a7b0038d6ab, decoded_hash: 0x6f1f02c5fd9c178f },
    ConvGolden { source: "gguf_q6_k", destination: "q6k@rows16", recipe_hash: 0x7accb170760adf95, repack_bytes_hash: 0x9d60e194ead05903, decoded_hash: 0x351911267c79d440 },
    ConvGolden { source: "gguf_q6_k", destination: "q6k@rows8", recipe_hash: 0x4e3f838547322853, repack_bytes_hash: 0xa4f6faa27a87c612, decoded_hash: 0x93828c4202e44338 },
    ConvGolden { source: "gguf_q6_k", destination: "q6k@mma16", recipe_hash: 0xa4bbf7dfa914b578, repack_bytes_hash: 0xe7c010fa2a282de6, decoded_hash: 0xd6666f86c7e05ab0 },
    ConvGolden { source: "gguf_q6_k", destination: "q6k@rows32", recipe_hash: 0x95c80b5e1ff65e01, repack_bytes_hash: 0xf87957a695a68e34, decoded_hash: 0x55cebced0a513893 },
    ConvGolden { source: "gguf_q8_0", destination: "q8g32s", recipe_hash: 0x0e52e6447ec433e2, repack_bytes_hash: 0x4265ba5983d3d52a, decoded_hash: 0xec05b494891b0172 },
    ConvGolden { source: "gguf_q8_0", destination: "q8g32s@rows16", recipe_hash: 0x8c69afb7e6921f29, repack_bytes_hash: 0x1dcdc60f4acc7244, decoded_hash: 0xa7655aa62aeff4af },
    ConvGolden { source: "gguf_q8_0", destination: "q8g32s@rows8", recipe_hash: 0x89f20b8078457e77, repack_bytes_hash: 0xdf435f5b18c7daf8, decoded_hash: 0x3392d78d591cf66d },
    ConvGolden { source: "gguf_q8_0", destination: "q8g32s@mma16", recipe_hash: 0x50157a98f566312d, repack_bytes_hash: 0x060bb3b3cf042866, decoded_hash: 0x321532d9d19caf16 },
    ConvGolden { source: "gguf_q8_0", destination: "q8g32s@rows32", recipe_hash: 0x0fba8f76a565dfdd, repack_bytes_hash: 0x424fd9a2081f6358, decoded_hash: 0xb31ab2f1e2b3e9d8 },
    ConvGolden { source: "gguf_iq4_nl", destination: "iq4g32s", recipe_hash: 0xa827d1d7ae57ee89, repack_bytes_hash: 0xecfdc50b9056a87b, decoded_hash: 0x42c2bfe9d6772529 },
    ConvGolden { source: "gguf_iq4_nl", destination: "iq4g32s@rows16", recipe_hash: 0x3e01f3bcfa143256, repack_bytes_hash: 0xd80911d3fcf4e684, decoded_hash: 0xb4eb92472e66f77b },
    ConvGolden { source: "gguf_iq4_nl", destination: "iq4g32s@rows8", recipe_hash: 0x57dd74301ea371c4, repack_bytes_hash: 0xf903780e76ede4ac, decoded_hash: 0x767f73382aeab29d },
    ConvGolden { source: "gguf_iq4_nl", destination: "iq4g32s@mma16", recipe_hash: 0xf4fab6508ac6e586, repack_bytes_hash: 0x05f6131a854b3cd1, decoded_hash: 0x709da0240fbff031 },
    ConvGolden { source: "gguf_iq4_nl", destination: "iq4g32s@rows32", recipe_hash: 0x4a3fe10a64652172, repack_bytes_hash: 0x9c30b60330498996, decoded_hash: 0x0c7f929d0f486cf7 },
    ConvGolden { source: "gguf_iq4_xs", destination: "iq4xs", recipe_hash: 0x372d3ab1cca631f1, repack_bytes_hash: 0xaf7f30a1b20eccd1, decoded_hash: 0x9dbb325b0ac70b96 },
    ConvGolden { source: "gguf_iq4_xs", destination: "iq4xs@rows16", recipe_hash: 0xc33f55b29f8f0997, repack_bytes_hash: 0x40e1b4dcae6fb618, decoded_hash: 0x401c2eab7da14b40 },
    ConvGolden { source: "gguf_iq4_xs", destination: "iq4xs@rows8", recipe_hash: 0x44e4073ee7be9257, repack_bytes_hash: 0x5148fecffecb6360, decoded_hash: 0x1e740df9b7218969 },
    ConvGolden { source: "gguf_iq4_xs", destination: "iq4xs@mma16", recipe_hash: 0x79fbf8f0c2ef9abf, repack_bytes_hash: 0x0b180f83b908869f, decoded_hash: 0x2e60500f8f0bd6b6 },
    ConvGolden { source: "gguf_iq4_xs", destination: "iq4xs@rows32", recipe_hash: 0x2a996487715cc49b, repack_bytes_hash: 0xaa0871de098ae79c, decoded_hash: 0xcb4de21f8e99f01a },
    ConvGolden { source: "gguf_q4_0", destination: "q4g32s", recipe_hash: 0x00c79d9012cf664c, repack_bytes_hash: 0xf8c1a8b48971366c, decoded_hash: 0xfb61b52d5a7fa7ea },
    ConvGolden { source: "gguf_q4_0", destination: "q4g32s@rows16", recipe_hash: 0x68ab6e5cd917f7b9, repack_bytes_hash: 0x097e0d8e99bcbd1a, decoded_hash: 0x9eb163aebc58f952 },
    ConvGolden { source: "gguf_q4_0", destination: "q4g32s@rows8", recipe_hash: 0xb7d8b8df73df989f, repack_bytes_hash: 0xbf0927239f2fb65b, decoded_hash: 0x9b286c18e58bd876 },
    ConvGolden { source: "gguf_q4_0", destination: "q4g32s@mma16", recipe_hash: 0xccfd405940685251, repack_bytes_hash: 0x7a24a8ac19f9b7ca, decoded_hash: 0x0fd9914fbf318ede },
    ConvGolden { source: "gguf_q4_0", destination: "q4g32s@rows32", recipe_hash: 0x3cfc95aec6518db5, repack_bytes_hash: 0x56d3d5d1f042ea17, decoded_hash: 0x7295553bd8364f5d },
    ConvGolden { source: "gguf_q5_0", destination: "q5g32s", recipe_hash: 0xae80f14f45be6672, repack_bytes_hash: 0x60ec20f330ff6f54, decoded_hash: 0xdd39c120453c7425 },
    ConvGolden { source: "gguf_q5_0", destination: "q5g32s@rows16", recipe_hash: 0x4151342e680908f1, repack_bytes_hash: 0xab04a0e33dcd5e1b, decoded_hash: 0x984e27ce65d8fcbb },
    ConvGolden { source: "gguf_q5_0", destination: "q5g32s@rows8", recipe_hash: 0xa98c474e53c2c901, repack_bytes_hash: 0x75cec485ab60879c, decoded_hash: 0xbd2d5fd5ce113ac4 },
    ConvGolden { source: "gguf_q5_0", destination: "q5g32s@mma16", recipe_hash: 0xbec32a95d437ebff, repack_bytes_hash: 0x74d11e46a9a3a7a7, decoded_hash: 0x2d528ba93e64d4f6 },
    ConvGolden { source: "gguf_q5_0", destination: "q5g32s@rows32", recipe_hash: 0x145c8dafe4d9c0cd, repack_bytes_hash: 0xd43efa7bee66d378, decoded_hash: 0xe826bd224c75c5f9 },
    ConvGolden { source: "gguf_q5_1", destination: "q5g32", recipe_hash: 0x965d1de938a2fadb, repack_bytes_hash: 0xd8f0223cfcf482d2, decoded_hash: 0x80452ae6b4d02bf3 },
    ConvGolden { source: "gguf_q5_1", destination: "q5g32@rows16", recipe_hash: 0xd608acca5924e598, repack_bytes_hash: 0xdc2b5f461b7d8cc8, decoded_hash: 0x996e8cf8283ecd1e },
    ConvGolden { source: "gguf_q5_1", destination: "q5g32@rows8", recipe_hash: 0x93964307bee37350, repack_bytes_hash: 0x701fd6f7692c223e, decoded_hash: 0x1a911b52f3e1e9c9 },
    ConvGolden { source: "gguf_q5_1", destination: "q5g32@mma16", recipe_hash: 0xb29085c7153e6d2e, repack_bytes_hash: 0x7b38ec1928a64360, decoded_hash: 0x49488757ab3e0234 },
    ConvGolden { source: "gguf_q5_1", destination: "q5g32@rows32", recipe_hash: 0x4fac309f9257189c, repack_bytes_hash: 0x03ef7b01133fe78d, decoded_hash: 0xd1b7b3e1ef2ba2aa },
    ConvGolden { source: "gguf_mxfp4", destination: "mxfp4g32", recipe_hash: 0x5848f3397cb7ba99, repack_bytes_hash: 0x9127ad24f6e885d8, decoded_hash: 0xe503903a8014d48b },
    ConvGolden { source: "gguf_mxfp4", destination: "mxfp4g32@rows16", recipe_hash: 0xcddd5c651a2012cb, repack_bytes_hash: 0xa0791008c993ec58, decoded_hash: 0x6f729fec2b3b0ac4 },
    ConvGolden { source: "gguf_mxfp4", destination: "mxfp4g32@rows8", recipe_hash: 0xad6d445efca5b145, repack_bytes_hash: 0x371b7d03012f1384, decoded_hash: 0x8e1b3dd47802882b },
    ConvGolden { source: "gguf_mxfp4", destination: "mxfp4g32@mma16", recipe_hash: 0x5aa358405aeec48f, repack_bytes_hash: 0xc0a9c2f9af00bc9c, decoded_hash: 0xca89ae690c56091c },
    ConvGolden { source: "gguf_mxfp4", destination: "mxfp4g32@rows32", recipe_hash: 0x174b95669d51199b, repack_bytes_hash: 0x591c36fbb248c10a, decoded_hash: 0xd204f13a315c2ec8 },
    ConvGolden { source: "gguf_nvfp4", destination: "nvfp4g16", recipe_hash: 0xa5e21f7927749075, repack_bytes_hash: 0x17c37b6a4203a414, decoded_hash: 0xeff3359f86311386 },
    ConvGolden { source: "gguf_nvfp4", destination: "nvfp4g16a4", recipe_hash: 0xb3f11ff36285cb98, repack_bytes_hash: 0x47850ee1c54066e1, decoded_hash: 0xfa2e6cda62ffb870 },
    ConvGolden { source: "gguf_nvfp4", destination: "nvfp4g16a4f", recipe_hash: 0x18951001749ac5bf, repack_bytes_hash: 0x8b4a389644104131, decoded_hash: 0x44cff183e36356a7 },
    ConvGolden { source: "gguf_nvfp4", destination: "nvfp4g16@rows16", recipe_hash: 0x5af2b22292adbc1e, repack_bytes_hash: 0x58ad0ace632dd08f, decoded_hash: 0x69dd92ef7ea99150 },
    ConvGolden { source: "gguf_nvfp4", destination: "nvfp4g16a4@rows16", recipe_hash: 0xd4d45d94b10007a9, repack_bytes_hash: 0xe6ae2436bc79460f, decoded_hash: 0x431ecfb214cf53ab },
    ConvGolden { source: "gguf_nvfp4", destination: "nvfp4g16a4f@rows16", recipe_hash: 0x42ced2ef56db56b0, repack_bytes_hash: 0x560bbc78ab89670d, decoded_hash: 0x4165a4a3c9108d4b },
    ConvGolden { source: "gguf_nvfp4", destination: "nvfp4g16@rows8", recipe_hash: 0x1ee258e8bf23c356, repack_bytes_hash: 0x3fc49a3fb6fdb6c4, decoded_hash: 0x2141680cb45730ff },
    ConvGolden { source: "gguf_nvfp4", destination: "nvfp4g16a4@rows8", recipe_hash: 0xf1e257b9d09d9161, repack_bytes_hash: 0x89be22de0e517e22, decoded_hash: 0xdc021e698d0cb97c },
    ConvGolden { source: "gguf_nvfp4", destination: "nvfp4g16a4f@rows8", recipe_hash: 0x1da175c53346095c, repack_bytes_hash: 0x92c666ce2066d547, decoded_hash: 0x540906d958a47f6f },
    ConvGolden { source: "gguf_nvfp4", destination: "nvfp4g16@mma16", recipe_hash: 0x2697e6913d23ebd4, repack_bytes_hash: 0x594fc9166bf10374, decoded_hash: 0x757bd57469e7b054 },
    ConvGolden { source: "gguf_nvfp4", destination: "nvfp4g16a4@mma16", recipe_hash: 0xc64d6c3d7d5d354f, repack_bytes_hash: 0x6d4a3a61681e595a, decoded_hash: 0xf2f75e8732bc620f },
    ConvGolden { source: "gguf_nvfp4", destination: "nvfp4g16a4f@mma16", recipe_hash: 0xcd74b9580e1f7f8a, repack_bytes_hash: 0xa08aa9ae908669df, decoded_hash: 0x0fc84729e8f11b34 },
    ConvGolden { source: "gguf_nvfp4", destination: "nvfp4g16@rows32", recipe_hash: 0x39387db9868074ba, repack_bytes_hash: 0xcff9bebcc8fa3657, decoded_hash: 0xe7b26120a448e51d },
    ConvGolden { source: "gguf_nvfp4", destination: "nvfp4g16a4@rows32", recipe_hash: 0xa218cab5cf1b0775, repack_bytes_hash: 0xa894b14e73e9dc1e, decoded_hash: 0x38407f66d319ccc1 },
    ConvGolden { source: "gguf_nvfp4", destination: "nvfp4g16a4f@rows32", recipe_hash: 0xd479f3b44d15faac, repack_bytes_hash: 0x13cabf631f7b2346, decoded_hash: 0x6f41c159f7ba831b },
    ConvGolden { source: "gguf_iq2_xs", destination: "iq2xs", recipe_hash: 0x4d7d27388619f350, repack_bytes_hash: 0xed35dafc01472b45, decoded_hash: 0x9abb50e1d7290c8c },
    ConvGolden { source: "gguf_iq2_xs", destination: "iq2xs@rows16", recipe_hash: 0xd4594b60929d1fa1, repack_bytes_hash: 0xd841ffa0df18f158, decoded_hash: 0xe81dffbd888a64ac },
    ConvGolden { source: "gguf_iq2_xs", destination: "iq2xs@rows8", recipe_hash: 0x5c943adcee40fdad, repack_bytes_hash: 0xb9714af6e0b79df1, decoded_hash: 0xfcccb81203a8f8d4 },
    ConvGolden { source: "gguf_iq2_xs", destination: "iq2xs@mma16", recipe_hash: 0xafb94c44cef2517e, repack_bytes_hash: 0xdc48dbcd34cb7094, decoded_hash: 0x65a8313257d24cbd },
    ConvGolden { source: "gguf_iq2_xs", destination: "iq2xs@rows32", recipe_hash: 0xc09e388c4cf618f1, repack_bytes_hash: 0x6352f1d40142c699, decoded_hash: 0x70431934e9f5add2 },
    ConvGolden { source: "gguf_iq3_xxs", destination: "iq3xxs", recipe_hash: 0x4748b600d9d87946, repack_bytes_hash: 0xc3575b54890f5909, decoded_hash: 0xc68fe925bc53963f },
    ConvGolden { source: "gguf_iq3_xxs", destination: "iq3xxs@rows16", recipe_hash: 0xfff8f04d147c5d8f, repack_bytes_hash: 0xc963e31e752073db, decoded_hash: 0x6e5da0e6cf42755f },
    ConvGolden { source: "gguf_iq3_xxs", destination: "iq3xxs@rows8", recipe_hash: 0xc589145d7419a647, repack_bytes_hash: 0x1b5e17d0b2398886, decoded_hash: 0x2ea591ce8e2b9cb8 },
    ConvGolden { source: "gguf_iq3_xxs", destination: "iq3xxs@mma16", recipe_hash: 0xf4b900bf46e74c26, repack_bytes_hash: 0xc9baeda7f5035751, decoded_hash: 0x70f7848d830e614c },
    ConvGolden { source: "gguf_iq3_xxs", destination: "iq3xxs@rows32", recipe_hash: 0x2769a921766fbacf, repack_bytes_hash: 0x1873cf11ae4b1f12, decoded_hash: 0xdcf941af5806736e },
    ConvGolden { source: "gguf_iq2_xxs", destination: "iq2xxs", recipe_hash: 0x4f4727207bd9df13, repack_bytes_hash: 0xc1bbe55624eaf8d8, decoded_hash: 0xebb4826a752e623a },
    ConvGolden { source: "gguf_iq2_xxs", destination: "iq2xxs@rows16", recipe_hash: 0x25349bfcb134c4d2, repack_bytes_hash: 0xa3272c4047a1813e, decoded_hash: 0xfb87c53e2e13701c },
    ConvGolden { source: "gguf_iq2_xxs", destination: "iq2xxs@rows8", recipe_hash: 0xa7426a6e99bb6ff8, repack_bytes_hash: 0x5d4bcc0c5c77d11c, decoded_hash: 0x115ce328e31a1f9d },
    ConvGolden { source: "gguf_iq2_xxs", destination: "iq2xxs@mma16", recipe_hash: 0x212d0ca70fb2edb9, repack_bytes_hash: 0x0e731c59b64ab812, decoded_hash: 0x73bc4ec002fad1c4 },
    ConvGolden { source: "gguf_iq2_xxs", destination: "iq2xxs@rows32", recipe_hash: 0x59683cd2bc55de96, repack_bytes_hash: 0x9da2f58d1dffddaf, decoded_hash: 0x461cf15f0dc4a8cf },
    ConvGolden { source: "gguf_q4_1", destination: "q4g32", recipe_hash: 0xc4a2cf61d810847a, repack_bytes_hash: 0xd46585282acb8641, decoded_hash: 0x196b6bf9bed17d02 },
    ConvGolden { source: "gguf_q4_1", destination: "q4g32@rows16", recipe_hash: 0x3b456b0aa728ed73, repack_bytes_hash: 0x9c218de34d1666bf, decoded_hash: 0xae0209382bdebfab },
    ConvGolden { source: "gguf_q4_1", destination: "q4g32@rows8", recipe_hash: 0x6a8242ca64f79c63, repack_bytes_hash: 0xabc7bc16bc51cfa0, decoded_hash: 0x231b7636661af780 },
    ConvGolden { source: "gguf_q4_1", destination: "q4g32@mma16", recipe_hash: 0x173c259f257f10f1, repack_bytes_hash: 0x46d613beb66d0eae, decoded_hash: 0xb2f7a9d3bb7ae093 },
    ConvGolden { source: "gguf_q4_1", destination: "q4g32@rows32", recipe_hash: 0xfec15775cf727cf7, repack_bytes_hash: 0x8e4e7a341e3c992e, decoded_hash: 0x5d3a91f9d2aab0f4 },
    ConvGolden { source: "gguf_q2_k", destination: "q2k", recipe_hash: 0x55d2d0d300777bf2, repack_bytes_hash: 0x1a7f040a0af72b34, decoded_hash: 0xfd0660e80fc1ca3a },
    ConvGolden { source: "gguf_q2_k", destination: "q2k@rows16", recipe_hash: 0x2da6c5d121c5caea, repack_bytes_hash: 0x6a0b37ebc1106f96, decoded_hash: 0x29351f83d6347aa9 },
    ConvGolden { source: "gguf_q2_k", destination: "q2k@rows8", recipe_hash: 0x23f3a89b7dd71db4, repack_bytes_hash: 0x1d96b2f96fefe3af, decoded_hash: 0x043c1a22fc38949e },
    ConvGolden { source: "gguf_q2_k", destination: "q2k@mma16", recipe_hash: 0x0f1dd44345a5ae4f, repack_bytes_hash: 0xb878844af090d813, decoded_hash: 0x19698a83d8562089 },
    ConvGolden { source: "gguf_q2_k", destination: "q2k@rows32", recipe_hash: 0x711424a2b718afb6, repack_bytes_hash: 0xc00fb44b58ee4425, decoded_hash: 0x5e298143f13d5d62 },
    ConvGolden { source: "gguf_tq2_0", destination: "q2g256", recipe_hash: 0x9327c12b893fcf82, repack_bytes_hash: 0xca35d59181c143e2, decoded_hash: 0x63e8b3976ff0cdab },
    ConvGolden { source: "gguf_tq2_0", destination: "q2g256@rows16", recipe_hash: 0xca9bf03ac4f2b864, repack_bytes_hash: 0x45d37d9c8fa823fc, decoded_hash: 0x8ae8a85025ad4011 },
    ConvGolden { source: "gguf_tq2_0", destination: "q2g256@rows8", recipe_hash: 0x934ca08cd425bf7e, repack_bytes_hash: 0xadb69aa57ac2fb21, decoded_hash: 0xf773499afc1502f4 },
    ConvGolden { source: "gguf_tq2_0", destination: "q2g256@mma16", recipe_hash: 0xc5d9ea8a392e8aaa, repack_bytes_hash: 0xa3df95894e724a81, decoded_hash: 0xd23983bf361db43c },
    ConvGolden { source: "gguf_tq2_0", destination: "q2g256@rows32", recipe_hash: 0x9bf4dee79a14fc10, repack_bytes_hash: 0x63ac55e2e7a8bbf9, decoded_hash: 0x8f96026146a759b9 },
    ConvGolden { source: "gguf_q1_0", destination: "q1g128", recipe_hash: 0x61cac4a3586839a5, repack_bytes_hash: 0x3003d0e8af4ee464, decoded_hash: 0x0515cfbc14131d6a },
    ConvGolden { source: "gguf_q1_0", destination: "q1g128@rows16", recipe_hash: 0x2528b2adacdd1624, repack_bytes_hash: 0x000f8baa8c91bd0c, decoded_hash: 0x47f81e3c478755c5 },
    ConvGolden { source: "gguf_q1_0", destination: "q1g128@rows8", recipe_hash: 0x23650389d3d49e94, repack_bytes_hash: 0xa4d88618c5405ac0, decoded_hash: 0xe24ee724081e88d9 },
    ConvGolden { source: "gguf_q1_0", destination: "q1g128@mma16", recipe_hash: 0xcefb5a50b3a87b44, repack_bytes_hash: 0x12533fcf2381bf04, decoded_hash: 0x2a8f01ed9129b96d },
    ConvGolden { source: "gguf_q1_0", destination: "q1g128@rows32", recipe_hash: 0x291cbdd886dd0dcc, repack_bytes_hash: 0x5ae67e0261e0a1fb, decoded_hash: 0x1434a3a58647c215 },
    ConvGolden { source: "gguf_q2_0", destination: "q2g64", recipe_hash: 0xf528e0d830fe899f, repack_bytes_hash: 0x7e7ed8cbd695b230, decoded_hash: 0x9e6c982f90f8c7c1 },
    ConvGolden { source: "gguf_q2_0", destination: "q2g64@rows16", recipe_hash: 0x6f0627502c86c188, repack_bytes_hash: 0x00f956eba926d383, decoded_hash: 0xa9dcd7168e19667f },
    ConvGolden { source: "gguf_q2_0", destination: "q2g64@rows8", recipe_hash: 0x691b1dcebb32a9e0, repack_bytes_hash: 0x6666550d7d1a457f, decoded_hash: 0x3f10f1f94bdbc05a },
    ConvGolden { source: "gguf_q2_0", destination: "q2g64@mma16", recipe_hash: 0x7fb8701ff8eee72a, repack_bytes_hash: 0xfdd5a3e05df99376, decoded_hash: 0xe45d9ba929bcbabb },
    ConvGolden { source: "gguf_q2_0", destination: "q2g64@rows32", recipe_hash: 0xe201ff6e44b99924, repack_bytes_hash: 0xab1723dee82a399d, decoded_hash: 0x6fa17ebf2b638439 },
    ConvGolden { source: "gguf_iq2_s", destination: "iq2s", recipe_hash: 0x6d6b62d05552d463, repack_bytes_hash: 0xcefcc0b06b433b73, decoded_hash: 0x2a72475a1dde9e1c },
    ConvGolden { source: "gguf_iq2_s", destination: "iq2s@rows16", recipe_hash: 0xa61e163c403b2016, repack_bytes_hash: 0xe3b3a7b7fb05c134, decoded_hash: 0x7da6e8da33551c83 },
    ConvGolden { source: "gguf_iq2_s", destination: "iq2s@rows8", recipe_hash: 0xa55888f5dd3e7a64, repack_bytes_hash: 0x721039e0d4248a7f, decoded_hash: 0xca8ec51f4b2c9719 },
    ConvGolden { source: "gguf_iq2_s", destination: "iq2s@mma16", recipe_hash: 0xc8f419cfbc43c1c6, repack_bytes_hash: 0xeaae53a3916d7732, decoded_hash: 0x627427c9eb284bd9 },
    ConvGolden { source: "gguf_iq2_s", destination: "iq2s@rows32", recipe_hash: 0xb62b6702d63a88e2, repack_bytes_hash: 0x81282309b3c503dc, decoded_hash: 0x5ac692eb79c844f0 },
    ConvGolden { source: "gguf_iq1_s", destination: "iq1s", recipe_hash: 0x17c8f2b9c63f3fd4, repack_bytes_hash: 0x21d0678a30b48d7e, decoded_hash: 0xa118df71684a1060 },
    ConvGolden { source: "gguf_iq1_s", destination: "iq1s@rows16", recipe_hash: 0xfe173fe97d6e5025, repack_bytes_hash: 0x1ffed3515a38ec83, decoded_hash: 0x27a1e9e0f26a6af6 },
    ConvGolden { source: "gguf_iq1_s", destination: "iq1s@rows8", recipe_hash: 0x0ac831c5808a2f55, repack_bytes_hash: 0xde216964560f411e, decoded_hash: 0x870d178a3e8c2484 },
    ConvGolden { source: "gguf_iq1_s", destination: "iq1s@mma16", recipe_hash: 0xc1cc1fc314752b5d, repack_bytes_hash: 0x13119397889940c7, decoded_hash: 0x8d4e8e94ff5d81ef },
    ConvGolden { source: "gguf_iq1_s", destination: "iq1s@rows32", recipe_hash: 0x17ad85a7d18ada5d, repack_bytes_hash: 0x81bfabbdfe27f573, decoded_hash: 0xfb339c3768285605 },
    ConvGolden { source: "gguf_iq1_m", destination: "iq1m", recipe_hash: 0xbd63fbb908929506, repack_bytes_hash: 0x1f0f29336889c244, decoded_hash: 0xe72db087a9ce9bd4 },
    ConvGolden { source: "gguf_iq1_m", destination: "iq1m@rows16", recipe_hash: 0x193c1e8650d5126c, repack_bytes_hash: 0xaca3403c4d92f4b3, decoded_hash: 0x6d73bf92612267ea },
    ConvGolden { source: "gguf_iq1_m", destination: "iq1m@rows8", recipe_hash: 0xe1a60bbfcdc06618, repack_bytes_hash: 0x03da4f31089b2db8, decoded_hash: 0xd7640a9ac6e7f6d8 },
    ConvGolden { source: "gguf_iq1_m", destination: "iq1m@mma16", recipe_hash: 0x949cdb4f75b92a12, repack_bytes_hash: 0x933ecff8fb4fc208, decoded_hash: 0x36b453fd2e2613cc },
    ConvGolden { source: "gguf_iq1_m", destination: "iq1m@rows32", recipe_hash: 0x7c06b542c742ec9c, repack_bytes_hash: 0x6a61cebe518a9b82, decoded_hash: 0x59f92a0f9efa5996 },
    ConvGolden { source: "gguf_tq1_0", destination: "q2g256", recipe_hash: 0xd8b57860dccd8ed6, repack_bytes_hash: 0x79dc3504b124172d, decoded_hash: 0xdf194b8233419a54 },
    ConvGolden { source: "gguf_tq1_0", destination: "q2g256@rows16", recipe_hash: 0x09c5b321b17b370a, repack_bytes_hash: 0xce2b26392af21d50, decoded_hash: 0x191697d74fb16d6e },
    ConvGolden { source: "gguf_tq1_0", destination: "q2g256@rows8", recipe_hash: 0xd6850a936a2ff8ca, repack_bytes_hash: 0x940434f40662bdf6, decoded_hash: 0x5a88f9884107d8fb },
    ConvGolden { source: "gguf_tq1_0", destination: "q2g256@mma16", recipe_hash: 0x9142ad27e4b4387a, repack_bytes_hash: 0xb4c64c2a39e29cb3, decoded_hash: 0x0ecc529e4cee7242 },
    ConvGolden { source: "gguf_tq1_0", destination: "q2g256@rows32", recipe_hash: 0x9ebe45b39275e7de, repack_bytes_hash: 0xe1520b20c3bf6933, decoded_hash: 0xfc4e86e3f0e7779b },
    ConvGolden { source: "gguf_f8_e4m3_e8m0_1x32", destination: "mxfp8g32", recipe_hash: 0x19a4097ca0759fe1, repack_bytes_hash: 0x68ea78bd71481306, decoded_hash: 0xdcdd51f4cbbf0a12 },
    ConvGolden { source: "gguf_f8_e4m3_e8m0_1x32", destination: "mxfp8g32a8", recipe_hash: 0x7e0be2c73c05444c, repack_bytes_hash: 0x3b36e3ac1e077a67, decoded_hash: 0xeee6716e539ed5b4 },
    ConvGolden { source: "gguf_f8_e4m3_e8m0_1x32", destination: "mxfp8g32@rows16", recipe_hash: 0x466b390718845707, repack_bytes_hash: 0x2d09d5440967b6bc, decoded_hash: 0xc5ddacf04305645c },
    ConvGolden { source: "gguf_f8_e4m3_e8m0_1x32", destination: "mxfp8g32a8@rows16", recipe_hash: 0xe6a450a94f93ab80, repack_bytes_hash: 0x31266255da706c85, decoded_hash: 0xb6d359e13a440286 },
    ConvGolden { source: "gguf_f8_e4m3_e8m0_1x32", destination: "mxfp8g32@rows8", recipe_hash: 0xe9e1b7fbd993f087, repack_bytes_hash: 0x349e77c0bcb69509, decoded_hash: 0xb13e2f04e3eed918 },
    ConvGolden { source: "gguf_f8_e4m3_e8m0_1x32", destination: "mxfp8g32a8@rows8", recipe_hash: 0xbe01c804d8a2e920, repack_bytes_hash: 0x022a69050583c918, decoded_hash: 0xca5f7a6abd3b945a },
    ConvGolden { source: "gguf_f8_e4m3_e8m0_1x32", destination: "mxfp8g32@mma16", recipe_hash: 0xc331ffbe78c536a5, repack_bytes_hash: 0x84c9370bf37f4721, decoded_hash: 0xcd94585ce5ab42d0 },
    ConvGolden { source: "gguf_f8_e4m3_e8m0_1x32", destination: "mxfp8g32a8@mma16", recipe_hash: 0x28f218cdac21a9a6, repack_bytes_hash: 0x0a8565b4ea019074, decoded_hash: 0xb5c32e21fc631401 },
    ConvGolden { source: "gguf_f8_e4m3_e8m0_1x32", destination: "mxfp8g32@rows32", recipe_hash: 0x5321ea0b67cd4b0b, repack_bytes_hash: 0x25a2067ad89e4aef, decoded_hash: 0x11a8ed5d9436ae20 },
    ConvGolden { source: "gguf_f8_e4m3_e8m0_1x32", destination: "mxfp8g32a8@rows32", recipe_hash: 0x984f0d59e1a93424, repack_bytes_hash: 0x37343f5759840611, decoded_hash: 0x4fde55ce4730ef9f },
    ConvGolden { source: "gguf_f8_e4m3_e8m0_32x32", destination: "mxfp8g32", recipe_hash: 0xcd084f2203a8fd37, repack_bytes_hash: 0xad7dcf0310187c4b, decoded_hash: 0x5e12746038c178f8 },
    ConvGolden { source: "gguf_f8_e4m3_e8m0_32x32", destination: "mxfp8g32a8", recipe_hash: 0x4d5ece550546c73c, repack_bytes_hash: 0xe83a53d251f928b6, decoded_hash: 0x5f430fd694a318ed },
    ConvGolden { source: "gguf_f8_e4m3_e8m0_32x32", destination: "mxfp8g32@rows16", recipe_hash: 0xe5e9ad9152fa8699, repack_bytes_hash: 0x5f09303579d55e85, decoded_hash: 0x299d2de7af6e706f },
    ConvGolden { source: "gguf_f8_e4m3_e8m0_32x32", destination: "mxfp8g32a8@rows16", recipe_hash: 0xe38bd56802749808, repack_bytes_hash: 0xea04f826d935e12f, decoded_hash: 0x47dbba72e24e6748 },
    ConvGolden { source: "gguf_f8_e4m3_e8m0_32x32", destination: "mxfp8g32@rows8", recipe_hash: 0x9bbba28f047ca7f7, repack_bytes_hash: 0x0bae789fba2bb628, decoded_hash: 0x5c61ca7d47f60da7 },
    ConvGolden { source: "gguf_f8_e4m3_e8m0_32x32", destination: "mxfp8g32a8@rows8", recipe_hash: 0x9db30161bcbcb0e2, repack_bytes_hash: 0x80fde11856dbb537, decoded_hash: 0xae1b5fa873cf2626 },
    ConvGolden { source: "gguf_f8_e4m3_e8m0_32x32", destination: "mxfp8g32@mma16", recipe_hash: 0xa4830774100fc95f, repack_bytes_hash: 0x2aafa8fdad2d0443, decoded_hash: 0x9fd17425100f3c62 },
    ConvGolden { source: "gguf_f8_e4m3_e8m0_32x32", destination: "mxfp8g32a8@mma16", recipe_hash: 0xba5f69278055cd62, repack_bytes_hash: 0x92b4a909ab831806, decoded_hash: 0x9d2caae1e019b63c },
    ConvGolden { source: "gguf_f8_e4m3_e8m0_32x32", destination: "mxfp8g32@rows32", recipe_hash: 0x0fe716b68c81862d, repack_bytes_hash: 0xe9d8a5f8e20fec4a, decoded_hash: 0x2b3e40f88cd5ed34 },
    ConvGolden { source: "gguf_f8_e4m3_e8m0_32x32", destination: "mxfp8g32a8@rows32", recipe_hash: 0xfecdb0e92a2685b0, repack_bytes_hash: 0x6e75248712fc6db3, decoded_hash: 0xd204fce5857a132d },
    ConvGolden { source: "gguf_f8_e4m3_f32_128x128", destination: "fp8g128", recipe_hash: 0xbc3008ff9384138c, repack_bytes_hash: 0xdffee476bcbb876f, decoded_hash: 0xf840b22772ee4ea7 },
    ConvGolden { source: "gguf_f8_e4m3_f32_128x128", destination: "fp8g128@rows16", recipe_hash: 0x3f08ba7c5268a350, repack_bytes_hash: 0x53d32aea92c20cdb, decoded_hash: 0x0d64578d190a9d0d },
    ConvGolden { source: "gguf_f8_e4m3_f32_128x128", destination: "fp8g128@rows8", recipe_hash: 0xfeaa74df988d3dea, repack_bytes_hash: 0xd6a8bf945612f04a, decoded_hash: 0xb6e3bb1160ea573a },
    ConvGolden { source: "gguf_f8_e4m3_f32_128x128", destination: "fp8g128@mma16", recipe_hash: 0x1f8d681fad966cd2, repack_bytes_hash: 0x825ce6566a155423, decoded_hash: 0x49deabede9b5cff0 },
    ConvGolden { source: "gguf_f8_e4m3_f32_128x128", destination: "fp8g128@rows32", recipe_hash: 0x27f07db22e3d5794, repack_bytes_hash: 0x641971f9f83156ce, decoded_hash: 0x113f5acf709d13f1 },
];

// ---------------------------------------------------------------------------
// Gate 0 verification tests
// ---------------------------------------------------------------------------

#[test]
fn representation_inventory_and_geometry_golden() {
    let reprs = registry::representations();
    assert_eq!(
        reprs.len(),
        EXPECTED_REPRS.len(),
        "representation count drifted: got {}, expected {}",
        reprs.len(),
        EXPECTED_REPRS.len()
    );

    let mut dense_count = 0usize;
    let mut external_count = 0usize;
    let mut resident_logical = std::collections::BTreeSet::new();

    for (idx, (info, expected)) in reprs.iter().zip(EXPECTED_REPRS.iter()).enumerate() {
        assert_eq!(
            info.name, expected.name,
            "representation order/name mismatch at index {idx}"
        );
        assert_eq!(
            info.representation, expected.repr,
            "{}: logical representation mismatch",
            info.name
        );
        assert_eq!(
            info.layout.as_str(),
            expected.layout,
            "{}: layout mismatch",
            info.name
        );
        assert_eq!(
            kind_tag(&info.kind),
            expected.kind,
            "{}: RepresentationKind mismatch",
            info.name
        );

        let (psize, palign, group, gm, fp4) = kind_summary(&info.kind);
        assert_eq!(psize, expected.packet_size, "{}: packet_size mismatch", info.name);
        assert_eq!(
            palign, expected.packet_alignment,
            "{}: packet_alignment mismatch",
            info.name
        );
        assert_eq!(group, expected.group, "{}: group mismatch", info.name);
        assert_eq!(
            gm, expected.group_multiple,
            "{}: group_multiple mismatch",
            info.name
        );
        assert_eq!(fp4, expected.fp4_mma, "{}: fp4_mma mismatch", info.name);
        assert_eq!(
            info.relative_rounding_noise().map(f64::to_bits),
            expected.noise_bits,
            "{}: relative_rounding_noise bits mismatch",
            info.name
        );
        assert_eq!(
            hash_repr_schema(info),
            expected.schema_hash,
            "{}: schema/geometry/bytes/decode_recipe hash mismatch",
            info.name
        );

        assert_eq!(
            registry::representation(info.name),
            Some(info.id),
            "{}: lookup by name failed",
            info.name
        );
        assert_eq!(
            registry::representation_info(info.id),
            info,
            "{}: representation_info round-trip mismatch",
            info.name
        );
        assert_eq!(
            registry::storage(info.representation, info.layout),
            Some(registry::storage_of(info.id)),
            "{}: storage(repr, layout) != storage_of(id)",
            info.name
        );
        let storage_base = info.name.split('@').next().unwrap();
        assert_eq!(
            registry::storage(storage_base, info.layout),
            Some(info.id),
            "{}: storage(base, layout) lookup mismatch",
            info.name
        );

        match &info.kind {
            RepresentationKind::Dense(_) => dense_count += 1,
            RepresentationKind::External(_) => external_count += 1,
            RepresentationKind::Packed(_) | RepresentationKind::PackedRows(_) => {
                resident_logical.insert(info.representation);
            }
        }
    }

    assert_eq!(dense_count, 7, "dense representation count drifted");
    assert_eq!(resident_logical.len(), 29, "resident logical format count drifted");
    assert_eq!(external_count, 28, "external GGUF source count drifted");
}

#[test]
fn conversion_inventory_and_recipe_validation_golden() {
    let convs = registry::representation_conversions();
    assert_eq!(
        convs.len(),
        EXPECTED_CONVERSIONS.len(),
        "conversion count drifted: got {}, expected {}",
        convs.len(),
        EXPECTED_CONVERSIONS.len()
    );

    for (idx, (conv, expected)) in convs.iter().zip(EXPECTED_CONVERSIONS.iter()).enumerate() {
        let src_name = registry::representation_info(conv.source).name;
        let dst_name = registry::representation_info(conv.destination).name;
        assert_eq!(
            (src_name, dst_name),
            (expected.source, expected.destination),
            "conversion order/pair mismatch at index {idx}"
        );

        validate_repack_recipe(conv);

        assert_eq!(
            hash_conversion_recipe(conv),
            expected.recipe_hash,
            "{src_name} -> {dst_name}: recipe / PacketValues / WordTable hash mismatch"
        );

        assert_eq!(
            registry::representation_conversion(conv.source, conv.destination),
            Some(conv),
            "{src_name} -> {dst_name}: lookup by (source, destination) failed"
        );
        assert_eq!(
            registry::representation_conversion_info(conv.id),
            conv,
            "{src_name} -> {dst_name}: representation_conversion_info round-trip mismatch"
        );
    }
}

#[test]
fn resident_decode_numerical_golden() {
    let reprs = registry::representations();
    assert_eq!(reprs.len(), EXPECTED_REPRS.len());

    for (info, expected) in reprs.iter().zip(EXPECTED_REPRS.iter()) {
        let actual = resident_decode_digest(info);
        assert_eq!(
            actual, expected.decode_hash,
            "{}: decoded f32 golden digest mismatch",
            info.name
        );
    }
}

#[test]
fn conversion_repack_and_decode_numerical_golden() {
    let convs = registry::representation_conversions();
    assert_eq!(convs.len(), EXPECTED_CONVERSIONS.len());

    for (conv, expected) in convs.iter().zip(EXPECTED_CONVERSIONS.iter()) {
        let src_name = registry::representation_info(conv.source).name;
        let dst_name = registry::representation_info(conv.destination).name;
        let (repack_bytes_hash, decoded_hash) = conversion_golden_digests(conv);
        assert_eq!(
            repack_bytes_hash, expected.repack_bytes_hash,
            "{src_name} -> {dst_name}: repacked destination bytes hash mismatch"
        );
        assert_eq!(
            decoded_hash, expected.decoded_hash,
            "{src_name} -> {dst_name}: decoded f32 golden digest mismatch"
        );
    }
}

#[test]
fn conversion_cross_layout_decode_equivalence() {
    let convs = registry::representation_conversions();
    let mut by_src_repr: BTreeMap<(&'static str, &'static str), Vec<&RepresentationConversion>> =
        BTreeMap::new();
    for conv in convs {
        let src_name = registry::representation_info(conv.source).name;
        let dst_repr = registry::representation_info(conv.destination).representation;
        by_src_repr.entry((src_name, dst_repr)).or_default().push(conv);
    }

    for ((src_name, dst_repr), group) in &by_src_repr {
        if group.len() < 2 {
            continue;
        }
        let rows = 2usize;
        let cols = group
            .iter()
            .map(|c| conversion_test_shape(c)[1])
            .max()
            .unwrap();
        let shape = [rows, cols];
        let extents = [rows as u64, cols as u64];
        let seed = fnv1a_str(&format!("xlayout:{src_name}:{dst_repr}"));
        let src_len = registry::canonical_bytes(group[0].source, &extents).unwrap() as usize;
        let mut src_bytes = prng_bytes(seed, src_len);
        group[0].finite_source(&extents, &mut src_bytes);

        let mut baseline: Option<(&str, u64)> = None;
        for conv in group {
            let dst_name = registry::representation_info(conv.destination).name;
            let dst_bytes = interp::repack(conv.id, &shape, &src_bytes).unwrap();
            let values = interp::decode_values(conv.destination, &shape, &dst_bytes).unwrap();
            let digest = digest_f32_values(&values, dst_name);
            if let Some((base_name, base_digest)) = baseline {
                assert_eq!(
                    digest, base_digest,
                    "cross-layout decode mismatch for {src_name} -> {dst_repr}: {base_name} vs {dst_name}"
                );
            } else {
                baseline = Some((dst_name, digest));
            }
        }
    }
}
