//! Host reference operations over registered tensor representations.
//! Both packet conversion and logical decoding use the registry's recipes.

mod scalar;
mod tensor;

use crate::ids::RepresentationConversionId;
use crate::reference_math::ReferenceScalar;
use crate::registry::{
    self, ConversionLayout, PlaneRepackRecipe, RepackExpr, RepresentationConversion,
};
use crate::types::DType;
pub use tensor::{TensorData, decode_values, round_to};
use tensor::{read_bits, write_bits};

/// Host reference of a registered representation conversion: the canonical
/// destination bytes of `conversion` applied to the canonical source bytes of
/// a tensor of `shape` (recipe into the packet form, then the destination
/// layout's placement). `None` when `source` is not exactly the canonical
/// byte count of the conversion's source over `shape`.
pub fn repack(
    conversion: RepresentationConversionId,
    shape: &[usize],
    source: &[u8],
) -> Option<Vec<u8>> {
    let conversion = registry::representation_conversion_info(conversion);
    let extents: Vec<_> = shape.iter().map(|&n| n as u64).collect();
    if registry::canonical_bytes(conversion.source, &extents)? != source.len() as u64 {
        return None;
    }
    let forms = packet_forms(conversion, &extents, source);
    Some(place_forms(conversion, &extents, forms))
}

/// Host reference of a registered representation conversion over a source
/// tensor of `extents` given as its packets: `packets`, every packet of the
/// tensor one after another (rows in turn, a row's packets in turn), each
/// its bytes in order, wherever the source lays them (a grid's planes
/// too). The canonical destination bytes; panics unless `packets` is every
/// packet of the tensor. For tests (`fixtures`): a tensor's conversion
/// equals that of its packets gathered.
#[cfg(any(test, feature = "fixtures"))]
pub fn repack_packets(
    conversion: RepresentationConversionId,
    extents: &[u64],
    packets: &[u8],
) -> Vec<u8> {
    let conversion = registry::representation_conversion_info(conversion);
    let matrices = conversion
        .source_layout
        .matrices(extents)
        .expect("a source tensor's extents");
    assert_eq!(
        packets.len() as u64,
        matrices.tensor_rows()
            * matrices.row_packets()
            * u64::from(conversion.source_layout.packet_size),
        "every packet of the tensor"
    );
    place_forms(conversion, extents, forms_of_packets(conversion, packets))
}

/// `forms`, the packet forms of a tensor of `extents` one after another,
/// placed by `conversion`'s destination layout.
fn place_forms(conversion: &RepresentationConversion, extents: &[u64], forms: Vec<u8>) -> Vec<u8> {
    match conversion.destination_layout {
        ConversionLayout::Rows(layout) => layout.place(extents, &forms),
        ConversionLayout::Packet(_) => forms,
    }
}

/// The packet forms through `conversion`'s recipe of the packets of
/// `source_bytes`, the bytes of a source tensor of `extents`, one after
/// another: each packet's bytes where the source lays them
/// (`SourceMatrices::packets`).
pub(crate) fn packet_forms(
    conversion: &RepresentationConversion,
    extents: &[u64],
    source_bytes: &[u8],
) -> Vec<u8> {
    let packets = conversion
        .source_layout
        .matrices(extents)
        .expect("a source tensor's extents")
        .packets(source_bytes);
    forms_of_packets(conversion, &packets)
}

/// The packet forms through `conversion`'s recipe of `source_bytes`, whole
/// source packets one after another, each its bytes in order.
fn forms_of_packets(conversion: &RepresentationConversion, source_bytes: &[u8]) -> Vec<u8> {
    let source_layout = conversion.source_layout;
    let destination_layout = conversion.destination_layout.packet();
    let packet_count = source_bytes.len() / source_layout.packet_size as usize;
    let mut destination = vec![0u8; packet_count * destination_layout.packet_size as usize];
    for packet in 0..packet_count {
        let source_packet = &source_bytes[packet * source_layout.packet_size as usize
            ..(packet + 1) * source_layout.packet_size as usize];
        let destination_packet = &mut destination[packet * destination_layout.packet_size as usize
            ..(packet + 1) * destination_layout.packet_size as usize];
        for (plane, recipe) in destination_layout
            .planes
            .iter()
            .zip(&conversion.recipe.planes)
        {
            let plane_bytes = &mut destination_packet
                [plane.offset as usize..plane.offset as usize + plane.bytes_per_group as usize];
            match recipe {
                PlaneRepackRecipe::BitRoutes(routes) => {
                    for (destination_bit, source_bit) in routes.iter().enumerate() {
                        let bit = source_bit.map_or(0, |source_bit| {
                            read_bits(source_packet, source_bit as usize, 1)
                        });
                        write_bits(plane_bytes, destination_bit, 1, bit);
                    }
                }
                PlaneRepackRecipe::DenseValues(expressions) => {
                    for (index, expression) in expressions.iter().enumerate() {
                        let value = eval_repack(expression, source_packet);
                        let width = plane.storage_dtype.bytes() as usize;
                        let bytes = &mut plane_bytes[index * width..(index + 1) * width];
                        let value = scalar::cast(plane.storage_dtype, value);
                        bytes.copy_from_slice(&value.bits().to_le_bytes()[..width]);
                    }
                }
                PlaneRepackRecipe::PackedEntries(expressions) => {
                    let bits = plane.entry_bits;
                    for (entry, expression) in expressions.iter().enumerate() {
                        let value =
                            scalar::cast(DType::I32, eval_repack(expression, source_packet));
                        write_bits(
                            plane_bytes,
                            entry * bits as usize,
                            bits,
                            value.bits() as u32,
                        );
                    }
                }
            }
        }
    }
    destination
}

fn eval_repack(expression: &RepackExpr, source: &[u8]) -> ReferenceScalar {
    use crate::syntax::ast::BinaryOp;
    match expression {
        RepackExpr::SourceBits { bit, width } => {
            ReferenceScalar::U32(read_bits(source, *bit as usize, u32::from(*width)))
        }
        RepackExpr::F16ToF32(value) => scalar::cast(
            DType::F32,
            ReferenceScalar::F16(eval_repack(value, source).bits() as u16),
        ),
        RepackExpr::ScaleF32 { value, exponent } => scalar::binary(
            BinaryOp::Mul,
            eval_repack(value, source),
            ReferenceScalar::F32(2f32.powi(i32::from(*exponent)).to_bits()),
            Some(DType::F32),
        )
        .unwrap(),
        RepackExpr::Lookup { index, table } => {
            let index = scalar::cast(DType::I32, eval_repack(index, source)).bits();
            ReferenceScalar::I32(table.values()[index as usize])
        }
    }
}
