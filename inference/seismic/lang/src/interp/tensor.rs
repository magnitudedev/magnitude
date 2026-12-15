//! Canonical host tensor storage and decoding.

use crate::ids::RepresentationId;
use crate::reference_math::{ReferenceScalar, float_literal};
use crate::registry::{self, PlaneEncoding, RepresentationKind};
use crate::types::DType;

/// Exactly the bytes required by the registered representation and shape.
/// The representation identifies the layout, including dense element types.
#[derive(Clone, Debug)]
pub struct TensorData {
    representation: RepresentationId,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

impl TensorData {
    pub fn dense(dtype: DType, shape: Vec<usize>, values: Vec<f64>) -> Self {
        assert_eq!(
            values.len(),
            element_count(&shape).expect("dense tensor size overflow")
        );
        let width = dtype.bytes() as usize;
        let mut bytes = Vec::with_capacity(
            values
                .len()
                .checked_mul(width)
                .expect("dense tensor size overflow"),
        );
        for value in values {
            let payload = scalar_from_number(dtype, value).bits().to_le_bytes();
            bytes.extend_from_slice(&payload[..width]);
        }
        Self {
            representation: registry::dense(dtype),
            shape,
            bytes,
        }
    }

    /// Take ownership of canonical native bytes without a floating conversion.
    /// In particular, immutable NaN payloads and signed zero remain unchanged.
    pub fn dense_from_bytes(
        dtype: DType,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    ) -> Result<Self, String> {
        Self::encoded(registry::dense(dtype), shape, bytes)
    }

    pub fn encoded_byte_len(
        representation: RepresentationId,
        shape: &[usize],
    ) -> Result<usize, String> {
        let extents: Vec<u64> = shape.iter().map(|&extent| extent as u64).collect();
        let bytes = registry::canonical_bytes(representation, &extents)
            .ok_or("tensor size overflow, or rank below its representation's")?;
        usize::try_from(bytes).map_err(|_| "tensor is not host-addressable".to_owned())
    }

    pub fn encoded(
        representation: RepresentationId,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    ) -> Result<Self, String> {
        check_bytes(representation, &shape, &bytes)?;
        Ok(Self {
            representation,
            shape,
            bytes,
        })
    }

    pub fn representation(&self) -> RepresentationId {
        self.representation
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Decode the logical contents in row-major order.
    pub fn values(&self) -> Result<Vec<f64>, String> {
        decode_canonical(self.representation, &self.shape, &self.bytes)
    }

    /// One registry decode component of every element, in row-major order.
    pub fn components(&self, role: registry::QuantizedComponent) -> Result<Vec<f64>, String> {
        if !matches!(
            registry::representation_info(self.representation).kind,
            RepresentationKind::Packed(_) | RepresentationKind::PackedRows(_)
        ) {
            return Err("decode components exist only for packed representations".into());
        }
        decode_encoded(self.representation, &self.shape, &self.bytes, Some(role))
    }
}

fn element_count(shape: &[usize]) -> Result<usize, String> {
    shape
        .iter()
        .try_fold(1usize, |count, extent| count.checked_mul(*extent))
        .ok_or_else(|| "tensor size overflow".into())
}

fn check_bytes(
    representation: RepresentationId,
    shape: &[usize],
    bytes: &[u8],
) -> Result<(), String> {
    let expected = TensorData::encoded_byte_len(representation, shape)?;
    if bytes.len() != expected {
        return Err(format!(
            "encoded tensor has {} bytes; canonical layout requires {expected}",
            bytes.len()
        ));
    }
    Ok(())
}

/// Host reference decode of canonical dense or packed bytes of a tensor of
/// `shape` into logical values in row-major order without copying `bytes`.
/// Returns `Err` for external storage or a mismatched byte count.
pub fn decode_values(
    representation: RepresentationId,
    shape: &[usize],
    bytes: &[u8],
) -> Result<Vec<f64>, String> {
    check_bytes(representation, shape, bytes)?;
    decode_canonical(representation, shape, bytes)
}

fn decode_canonical(
    representation: RepresentationId,
    shape: &[usize],
    bytes: &[u8],
) -> Result<Vec<f64>, String> {
    match &registry::representation_info(representation).kind {
        RepresentationKind::Dense(dtype) => Ok(bytes
            .chunks_exact(dtype.bytes() as usize)
            .map(|chunk| read_dense(*dtype, chunk).to_f64())
            .collect()),
        RepresentationKind::Packed(_) | RepresentationKind::PackedRows(_) => {
            decode_encoded(representation, shape, bytes, None)
        }
        RepresentationKind::External(_) => {
            Err("external storage does not decode directly on the host".into())
        }
    }
}

/// Decode every logical element (or one `component` of it) of canonical
/// packed `bytes`, resolving the representation's decode recipe and plane
/// storage once outside the element loop.
fn decode_encoded(
    representation: RepresentationId,
    shape: &[usize],
    bytes: &[u8],
    component: Option<registry::QuantizedComponent>,
) -> Result<Vec<f64>, String> {
    let info = registry::representation_info(representation);
    let recipe = registry::decode_recipe(representation, info.decoded)
        .ok_or("the representation has no decode recipe")?;
    let target = match component {
        Some(role) => recipe
            .target(Some(role))
            .ok_or_else(|| format!("the representation has no `{}` component", role.name()))?,
        None => recipe
            .target(None)
            .expect("checked representation supports decoded value"),
    };
    let count = element_count(shape)?;
    if count == 0 {
        return Ok(Vec::new());
    }
    if let registry::DecodeComponent::Constant(value) = target {
        return Ok(vec![value.to_f64(); count]);
    }
    let storage = plane_storage(info, shape);
    let width = *shape
        .last()
        .unwrap_or_else(|| unreachable!("packed storage has rank zero"));
    let rows = count / width;
    let group = storage.packet().group as usize;
    let mut scratch = Vec::with_capacity(recipe.steps().len());
    let mut out = Vec::with_capacity(count);
    for row in 0..rows {
        for column in 0..width {
            let Ok(value) = recipe.decode_with_scratch(
                &mut ReferenceDecode {
                    storage: &storage,
                    bytes,
                    row,
                    packet: column / group,
                    local: (column % group) as u64,
                },
                target,
                &mut scratch,
            );
            out.push(value.to_f64());
        }
    }
    Ok(out)
}

fn plane_storage<'a>(info: &'a registry::RepresentationInfo, shape: &[usize]) -> PlaneStorage<'a> {
    match &info.kind {
        RepresentationKind::Packed(layout) => PlaneStorage::Packet {
            layout,
            packets_per_row: shape
                .last()
                .unwrap_or_else(|| unreachable!("packed storage has rank zero"))
                .div_ceil(layout.group as usize),
        },
        RepresentationKind::PackedRows(layout) => {
            let extents = shape
                .iter()
                .map(|extent| *extent as u64)
                .collect::<Vec<_>>();
            PlaneStorage::Rows {
                layout,
                geometry: layout
                    .geometry(
                        *extents
                            .last()
                            .expect("row layout storage has a packing axis"),
                    )
                    .expect("admitted row-layout storage has a row geometry"),
                extents,
            }
        }
        RepresentationKind::Dense(_) | RepresentationKind::External(_) => {
            unreachable!("packed storage requires a packed representation")
        }
    }
}

/// The reference decode of logical value `local` of packet `packet` of
/// logical row `row`.
struct ReferenceDecode<'a> {
    storage: &'a PlaneStorage<'a>,
    bytes: &'a [u8],
    row: usize,
    packet: usize,
    local: u64,
}

impl registry::DecodeDomain for ReferenceDecode<'_> {
    type Value = ReferenceScalar;
    type Error = std::convert::Infallible;

    fn read_plane_field(
        &mut self,
        plane: &registry::PlaneSchema,
        field: u32,
    ) -> Result<ReferenceScalar, Self::Error> {
        let entry = plane.entry(self.local, field);
        Ok(self.storage.read_plane(
            self.bytes,
            self.row,
            self.packet,
            plane.ordinal as usize,
            entry,
        ))
    }

    fn read_plane_lane(
        &mut self,
        plane: &registry::PlaneSchema,
    ) -> Result<ReferenceScalar, Self::Error> {
        Ok(ReferenceScalar::U32(plane.lane(self.local)))
    }

    fn interpret_code(
        &mut self,
        raw: &ReferenceScalar,
        _: u32,
        bits: u32,
        interpretation: &registry::CodeInterpretation,
    ) -> Result<ReferenceScalar, Self::Error> {
        Ok(ReferenceScalar::I32(
            interpretation.decode(raw.bits() as u32, bits),
        ))
    }

    fn signed_code(
        &mut self,
        code: &ReferenceScalar,
        raw: &ReferenceScalar,
        bit: u32,
    ) -> Result<ReferenceScalar, Self::Error> {
        Ok(crate::reference_math::evaluate(
            &crate::reference_math::signed_code_recipe(bit),
            &[*code, *raw],
        )
        .expect("a signed code is total"))
    }

    fn interpret_grid_code(
        &mut self,
        raw: &ReferenceScalar,
        lane: &ReferenceScalar,
        grid: &'static registry::GridCodes,
    ) -> Result<ReferenceScalar, Self::Error> {
        Ok(ReferenceScalar::I32(
            grid.code(raw.bits() as u32, lane.bits() as u32),
        ))
    }

    fn decode_float_code(
        &mut self,
        raw: &ReferenceScalar,
        format: registry::FloatCodeFormat,
    ) -> Result<ReferenceScalar, Self::Error> {
        let scalar = crate::reference_math::float_code_recipe(format);
        Ok(crate::reference_math::evaluate(&scalar, &[*raw])
            .expect("floating code interpretation is total"))
    }

    fn convert_to_f32(
        &mut self,
        from: &ReferenceScalar,
        _: DType,
    ) -> Result<ReferenceScalar, Self::Error> {
        Ok(super::scalar::cast(DType::F32, *from))
    }

    fn constant(&mut self, value: ReferenceScalar) -> Result<ReferenceScalar, Self::Error> {
        Ok(value)
    }

    fn multiply(
        &mut self,
        left: &ReferenceScalar,
        right: &ReferenceScalar,
    ) -> Result<ReferenceScalar, Self::Error> {
        Ok(super::scalar::binary(
            crate::syntax::ast::BinaryOp::Mul,
            *left,
            *right,
            Some(DType::F32),
        )
        .expect("registered packed decode arithmetic is total"))
    }

    fn negate(&mut self, from: &ReferenceScalar) -> Result<ReferenceScalar, Self::Error> {
        Ok(
            super::scalar::unary(crate::syntax::ast::UnaryOp::Neg, *from)
                .expect("registered packed decode arithmetic is total"),
        )
    }

    fn multiply_add(
        &mut self,
        factor: &ReferenceScalar,
        multiplicand: &ReferenceScalar,
        addend: &ReferenceScalar,
    ) -> Result<ReferenceScalar, Self::Error> {
        Ok(super::scalar::math(
            crate::intrinsics::MathOp::Fma,
            &[*factor, *multiplicand, *addend],
        )
        .expect("registered packed decode arithmetic is total"))
    }

    fn cast(
        &mut self,
        from: &ReferenceScalar,
        _: DType,
        to: DType,
    ) -> Result<ReferenceScalar, Self::Error> {
        Ok(super::scalar::cast(to, *from))
    }
}

/// Where the packet-form planes of one packed tensor live: interleaved per
/// packet, or placed by a row layout.
enum PlaneStorage<'a> {
    Packet {
        layout: &'a registry::PackedPacketLayout,
        packets_per_row: usize,
    },
    Rows {
        layout: &'a registry::PackedRowLayout,
        geometry: registry::RowGeometry,
        extents: Vec<u64>,
    },
}

impl PlaneStorage<'_> {
    fn packet(&self) -> &registry::PackedPacketLayout {
        match self {
            Self::Packet { layout, .. } => layout,
            Self::Rows { layout, .. } => &layout.packet,
        }
    }

    /// Entry `entry` of packet-form plane `plane` of packet `packet` of
    /// logical row `row`. The storage lies inside bytes whose length
    /// `TensorData::encoded` admitted for this representation and shape.
    fn read_plane(
        &self,
        bytes: &[u8],
        row: usize,
        packet: usize,
        plane: usize,
        entry: u64,
    ) -> ReferenceScalar {
        let schema = &self.packet().planes[plane];
        let (first, width) = match &schema.encoding {
            PlaneEncoding::Packed { .. }
            | PlaneEncoding::Grid(_)
            | PlaneEncoding::SignedLocal { .. }
            | PlaneEncoding::FloatCode { .. } => {
                (entry as u32 * schema.entry_bits, schema.entry_bits)
            }
            PlaneEncoding::Dense(dtype) => (entry as u32 * dtype.bytes() * 8, dtype.bytes() * 8),
        };
        let raw = match self {
            Self::Packet {
                layout,
                packets_per_row,
            } => {
                let start = (row * packets_per_row + packet) * layout.packet_size as usize
                    + schema.offset as usize;
                read_bits(
                    &bytes[start..start + schema.bytes_per_group as usize],
                    first as usize,
                    width,
                )
            }
            Self::Rows {
                layout,
                geometry,
                extents,
            } => {
                let stored = layout.stored_row(extents, row as u64);
                layout.read_packet_bits(bytes, geometry, stored, packet as u64, plane, first, width)
            }
        };
        match &schema.encoding {
            PlaneEncoding::Packed { .. }
            | PlaneEncoding::Grid(_)
            | PlaneEncoding::SignedLocal { .. }
            | PlaneEncoding::FloatCode { .. } => ReferenceScalar::U32(raw),
            PlaneEncoding::Dense(dtype) => {
                read_dense(*dtype, &raw.to_le_bytes()[..dtype.bytes() as usize])
            }
        }
    }
}

pub(super) fn read_bits(bytes: &[u8], first: usize, width: u32) -> u32 {
    (0..width as usize).fold(0, |value, bit| {
        value | (u32::from((bytes[(first + bit) / 8] >> ((first + bit) % 8)) & 1) << bit)
    })
}

pub(super) fn write_bits(bytes: &mut [u8], first: usize, width: u32, value: u32) {
    for bit in 0..width as usize {
        let byte = (first + bit) / 8;
        let shift = (first + bit) % 8;
        bytes[byte] = (bytes[byte] & !(1 << shift)) | (((value >> bit) as u8 & 1) << shift);
    }
}

fn read_dense(dtype: DType, bytes: &[u8]) -> ReferenceScalar {
    let mut payload = [0; 8];
    payload[..bytes.len()].copy_from_slice(bytes);
    ReferenceScalar::from_bits(dtype, u64::from_le_bytes(payload))
}

fn scalar_from_number(dtype: DType, value: f64) -> ReferenceScalar {
    if dtype.is_float() {
        float_literal(dtype, value)
    } else {
        match dtype {
            DType::I32 => ReferenceScalar::I32(value as i32),
            DType::U32 => ReferenceScalar::U32(value as u32),
            DType::U64 => ReferenceScalar::U64(value as u64),
            DType::Bool => ReferenceScalar::Bool(value != 0.0),
            _ => unreachable!(),
        }
    }
}

pub fn round_to(dtype: DType, value: f64) -> f64 {
    scalar_from_number(dtype, value).to_f64()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_dense_bits_survive_reads_without_reencoding() {
        for (dtype, bytes) in [
            (
                DType::F32,
                [0x8000_0000u32, 0x7f80_0001, 0x7fc1_2345]
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect::<Vec<_>>(),
            ),
            (
                DType::F16,
                [0x8000u16, 0x7c01, 0x7e45]
                    .into_iter()
                    .flat_map(u16::to_le_bytes)
                    .collect(),
            ),
            (
                DType::BF16,
                [0x8000u16, 0x7f81, 0x7fc5]
                    .into_iter()
                    .flat_map(u16::to_le_bytes)
                    .collect(),
            ),
        ] {
            let tensor = TensorData::dense_from_bytes(dtype, vec![3], bytes.clone()).unwrap();
            let values = tensor.values().unwrap();
            assert_eq!(values[0].to_bits(), (-0f64).to_bits());
            assert!(values[1].is_nan());
            assert!(values[2].is_nan());
            assert_eq!(tensor.bytes, bytes);
        }
    }

    #[test]
    fn dense_values_use_the_registered_payload_width_and_rounding() {
        for dtype in DType::ALL {
            let tensor = TensorData::dense(dtype, vec![2], vec![1.5, 0.]);
            assert_eq!(tensor.values().unwrap(), [round_to(dtype, 1.5), 0.]);
            assert_eq!(tensor.bytes.len(), 2 * dtype.bytes() as usize);
        }
    }

    #[test]
    fn quantized_components_share_the_value_decode_recipe() {
        use registry::QuantizedComponent::*;
        // One q4g32s packet with alternating codes, half scale, and padding.
        let mut bytes = vec![0xf0; 20];
        bytes[16..18].copy_from_slice(&0x3800u16.to_le_bytes());
        bytes[18..].fill(0);
        let tensor = TensorData::encoded(
            registry::representation("q4g32s").unwrap(),
            vec![1, 32],
            bytes,
        )
        .unwrap();
        assert_eq!(&tensor.components(Code).unwrap()[..2], &[-8., 7.]);
        for (role, value) in [
            (Scale, 0.5),
            (Bias, 0.),
            (GroupSize, 32.),
            (CodeMin, -8.),
            (CodeMax, 7.),
        ] {
            assert_eq!(tensor.components(role).unwrap(), [value; 32]);
        }
        assert_eq!(&tensor.values().unwrap()[..2], &[-4., 3.5]);
        assert!(
            TensorData::dense(DType::F32, vec![1], vec![0.])
                .components(Code)
                .is_err()
        );
    }

    #[test]
    fn native_dense_geometry_is_validated_before_allocation() {
        assert!(TensorData::dense_from_bytes(DType::F32, vec![2], vec![0; 7]).is_err());
        assert!(TensorData::dense_from_bytes(DType::F32, vec![usize::MAX, 2], vec![]).is_err());
        let scalar =
            TensorData::dense_from_bytes(DType::F32, vec![], 1f32.to_le_bytes().to_vec()).unwrap();
        assert_eq!(scalar.values().unwrap(), [1.]);
        let empty = TensorData::dense_from_bytes(DType::F32, vec![0], vec![]).unwrap();
        assert!(empty.values().unwrap().is_empty());
    }
}
