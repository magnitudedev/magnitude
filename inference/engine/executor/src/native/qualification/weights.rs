//! Exact unit weights for the registered packed formats.
use seismic::{Element, Layout, OperandRecipe};

pub(super) fn unit_weights(element: Element, shape: &[u64]) -> Option<Vec<u8>> {
    let (source, packet) = pattern_source(element.representation(), false)?;
    pattern_bytes(element, source, &packet, shape)
}

/// Exact `2.0` packed weights for distinguishing resident vs tier/record banks
/// in feed-forward qualification fixtures without changing any layout geometry.
pub(super) fn double_weights(element: Element, shape: &[u64]) -> Option<Vec<u8>> {
    let (source, packet) = pattern_source(element.representation(), true)?;
    pattern_bytes(element, source, &packet, shape)
}

/// One GGUF source packet whose every value decodes to `1.0` (or `2.0` when
/// `doubled` is true), for a packed representation. Repeated and converted by
/// the registry's host reference into the element's (representation, layout),
/// the fixture follows every layout's geometry.
fn pattern_source(representation: &str, doubled: bool) -> Option<(Element, Vec<u8>)> {
    let source = gguf_source(representation)?;
    let size = usize::try_from(
        source
            .canonical_byte_len(&[1, source.logical_group()?])
            .ok()?,
    )
    .ok()?;
    let d1: &[u8] = if doubled { &[0x00, 0x40] } else { &[0x00, 0x3c] };
    let d8: &[u8] = if doubled { &[0x00, 0x4c] } else { &[0x00, 0x48] };
    let iq1m_d: &[u8] = if doubled {
        &[0x00, 0xc0, 0x00, 0x40]
    } else {
        &[0x00, 0x80, 0x00, 0x40]
    };
    let e8m0: &[u8] = if doubled { &[128] } else { &[127] };
    let f32_scale = if doubled { 2.0f32 } else { 1.0f32 }.to_le_bytes();
    let ue4m3: &[u8] = if doubled { &[0x40; 4] } else { &[0x38; 4] };
    let packet = match representation {
        "q8g32s" => unit_packet(size, &[(0, d1), (2, &[1; 32])]),
        // Codes 17 (low nibble 1, high bit 1) at offset -16 and d = 1 (or 2).
        "q5g32s" => unit_packet(
            size,
            &[(0, d1), (2, &[0xff; 4]), (6, &[0x11; 16])],
        ),
        // d = 1 (or 2), dmin = 0, sub-block scales 1 and minima 0, codes 1.
        "q4k" => unit_packet(
            size,
            &[
                (0, d1),
                (4, &[1; 4]),
                (12, &[1; 4]),
                (16, &[0x11; 128]),
            ],
        ),
        "q5k" => unit_packet(
            size,
            &[
                (0, d1),
                (4, &[1; 4]),
                (12, &[1; 4]),
                (48, &[0x11; 128]),
            ],
        ),
        // Codes 33 (low nibble 1, high bits 2) at scale 1 and d = 1 (or 2).
        "q6k" => unit_packet(
            size,
            &[
                (0, &[0x11; 128]),
                (128, &[0xaa; 64]),
                (192, &[1; 16]),
                (208, d1),
            ],
        ),
        // Codes 9 at offset -8 and d = 1 (or 2).
        "q4g32s" => unit_packet(size, &[(0, d1), (2, &[0x99; 16])]),
        // Codes 1, d = 1 (or 2) and minimum m = 0.
        "q4g32" => unit_packet(size, &[(0, d1), (4, &[0x11; 16])]),
        // Codes 1, d = 1 (or 2) and minimum m = 0.
        "q5g32" => unit_packet(size, &[(0, d1), (8, &[0x11; 16])]),
        // E2M1 code 2 (value 1) and E8M0 scale 127 (2^0) or 128 (2^1).
        "mxfp4g32" => unit_packet(size, &[(0, e8m0), (1, &[0x22; 16])]),
        // A planar block (`pattern_bytes`): E4M3 codes 0x38 (value 1), then
        // their E8M0 scale 127 (2^0) or 128 (2^1).
        "mxfp8g32" => unit_packet(size, &[(0, &[0x38; 32]), (32, e8m0)]),
        // A planar block: E4M3 codes 0x38 (value 1), then their F32 scale 1.0 (or 2.0).
        "fp8g128" => unit_packet(size, &[(0, &[0x38; 128]), (128, &f32_scale)]),
        // E2M1 code 2 (value 1) and four UE4M3 scales 0x38 (1.0) or 0x40 (2.0).
        "nvfp4g16" => unit_packet(size, &[(0, ue4m3), (4, &[0x22; 32])]),
        // Grid point 0 (every magnitude 8), no signs, scale codes 0 (odd
        // scale 1) and d = 1 (or 2): d / 8 * 1 * 8.
        "iq2xs" => unit_packet(size, &[(0, d1)]),
        // Grid points 0 (every magnitude 4), no signs, scale codes 0 and
        // d = 1 (or 2): d / 4 * 1 * 4.
        "iq3xxs" => unit_packet(size, &[(0, d1)]),
        // Grid point 0 (every magnitude 8), no signs, scale codes 0 and
        // d = 1 (or 2): d / 8 * 1 * 8.
        "iq2xxs" => unit_packet(size, &[(0, d1)]),
        // Sub-block scales 1 and minima 0, codes 1, d = 1 (or 2) and dmin = 0.
        "q2k" => unit_packet(
            size,
            &[(0, &[0x01; 16]), (16, &[0x55; 64]), (80, d1)],
        ),
        // Codes 2 (value 2 - 1) and d = 1 (or 2).
        "q2g256" => unit_packet(size, &[(0, &[0xaa; 64]), (64, d1)]),
        // d = 1 (or 2) and codes 2 (value 2 - 1).
        "q2g64" => unit_packet(size, &[(0, d1), (2, &[0xaa; 16])]),
        // d = 1 (or 2) and every bit set: `+d`.
        "q1g128" => unit_packet(size, &[(0, d1), (2, &[0xff; 16])]),
        // Grid point 0 (every magnitude 8), no signs, scale codes 0 and
        // d = 1 (or 2): d / 8 * 1 * 8.
        "iq2s" => unit_packet(size, &[(0, d1)]),
        // Grid point 1029 (every value 0), scale codes 0, the bias +1/8 and
        // d = 8 (or 16): d * 1 * (0 + 1/8).
        "iq1s" => unit_packet(
            size,
            &[
                (0, d8),
                (2, &[0x05; 32]),
                (34, &[0x24, 0x09].repeat(8)[..]),
            ],
        ),
        // Grid point 1029 (every value 0), deltas +1, scale codes 0 and
        // d = 8 (or 16) (its nibbles the scales' top nibbles): d / 8 * 1 * (8 0 + 1).
        "iq1m" => unit_packet(
            size,
            &[
                (0, &[0x05; 32]),
                (32, &[0x44; 16]),
                (52, iq1m_d),
            ],
        ),
        // Table code 8 (value 1) at sub-scale 33 - 32 = 1 and d = 1 (or 2).
        "iq4xs" => unit_packet(
            size,
            &[
                (0, d1),
                (2, &[0xaa, 0xaa]),
                (4, &[0x11; 4]),
                (8, &[0x88; 128]),
            ],
        ),
        // Table code 8 (value 1) and d = 1 (or 2).
        "iq4g32s" => unit_packet(size, &[(0, d1), (2, &[0x88; 16])]),
        // Codes 5 (low bits 1, high bit 1: value 5 - 4) at sub-scale
        // 33 - 32 = 1 (low nibbles 1, high bits 2) and d = 1 (or 2).
        "q3k" => unit_packet(
            size,
            &[
                (0, &[0xff; 32]),
                (32, &[0x55; 64]),
                (96, &[0x11; 8]),
                (104, &[0xaa; 4]),
                (108, d1),
            ],
        ),
        // Grid point 0 (every magnitude 1), no signs, scale codes 0 (odd
        // scale 1) and d = 1 (or 2).
        "iq3s" => unit_packet(size, &[(0, d1)]),
        _ => return None,
    };
    Some((source, packet))
}

/// The registered GGUF source a packed representation is converted from.
fn gguf_source(representation: &str) -> Option<Element> {
    Element::external_sources().find(|source| {
        source
            .converted(Layout::Packet, OperandRecipe::Rounded)
            .is_some_and(|packet| packet.representation() == representation)
    })
}

/// The host-converted fixture of `extents`: `packet` repeated over the
/// source's canonical bytes and converted into `element`. A planar source's
/// packet is its codes then its scale (`Element::record_parts` of one row of
/// a group): its codes plane repeats the codes, its grid the scale.
fn pattern_bytes(
    element: Element,
    source: Element,
    packet: &[u8],
    extents: &[u64],
) -> Option<Vec<u8>> {
    let parts = source.record_parts(extents)?;
    let packet_parts = source.record_parts(&[1, source.logical_group()?])?;
    let mut at = 0;
    let mut source_bytes = Vec::new();
    for (part, packet_part) in parts.into_iter().zip(packet_parts) {
        let piece = &packet[at..at + usize::try_from(packet_part).ok()?];
        at += piece.len();
        source_bytes.extend(
            piece
                .iter()
                .copied()
                .cycle()
                .take(usize::try_from(part).ok()?),
        );
    }
    element.repack_host(source, extents, &source_bytes)
}

/// A source packet of `size` bytes: zero except the given byte runs.
fn unit_packet(size: usize, runs: &[(usize, &[u8])]) -> Vec<u8> {
    let mut packet = vec![0_u8; size];
    for (offset, bytes) in runs {
        packet[*offset..*offset + bytes.len()].copy_from_slice(bytes);
    }
    packet
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every packed representation with a GGUF source, under every operand
    /// recipe: the elements a fixture is formed for.
    fn gguf_elements(layout: Layout) -> Vec<Element> {
        Element::external_sources()
            .flat_map(|source| {
                OperandRecipe::ALL
                    .into_iter()
                    .filter_map(move |operands| source.converted(layout, operands))
            })
            .collect()
    }

    /// Columns of whole blocks of `source` with a partial last 256-value
    /// block where the source's blocks are smaller: three 256-value blocks
    /// less one source block.
    fn columns(source: Element) -> u64 {
        3 * 256 - source.logical_group().unwrap()
    }

    /// Every packed representation with a GGUF source has a fixture, and it
    /// decodes to 1.0 everywhere in every layout (at a K with a partial
    /// 256-value block where the source's blocks allow one).
    #[test]
    fn every_packed_representation_has_a_unit_fixture() {
        for layout in Layout::ALL {
            for element in gguf_elements(layout) {
                let representation = element.representation();
                let source_elem = gguf_source(representation).unwrap();
                let extents = [3, columns(source_elem)];
                for (doubled, target) in [(false, 1.0f64), (true, 2.0f64)] {
                    let (source, packet) = pattern_source(representation, doubled)
                        .unwrap_or_else(|| panic!("{representation} has no fixture"));
                    let bytes = pattern_bytes(element, source, &packet, &extents).unwrap();
                    let values = element.decode_host(&extents, &bytes).unwrap();
                    assert!(
                        values.iter().all(|value| *value == target),
                        "{} {layout:?} doubled={doubled}",
                        element.name()
                    );
                }
            }
        }
    }
}
