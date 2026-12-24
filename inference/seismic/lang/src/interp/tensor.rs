//! Host storage used by the semantic oracle.

use crate::reference_math::{ReferenceScalar, float_literal};

use crate::ids::RepresentationId;
use crate::registry::{self, PlaneEncoding, RepresentationKind};
use crate::types::DType;

#[derive(Clone, Debug)]
pub enum TensorData {
    Dense {
        representation: RepresentationId,
        shape: Vec<usize>,
        bytes: Vec<u8>,
        initialized: Vec<bool>,
    },
    /// Canonical bytes of a packed resident storage (any layout) or an
    /// external representation.
    Encoded {
        representation: RepresentationId,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    },
}

impl TensorData {
    /// Payload allocated for oracle storage. Dense elements retain their
    /// representation's bits and one initialization byte per element.
    pub fn allocation_bytes(
        representation: RepresentationId,
        shape: &[usize],
    ) -> Result<u64, String> {
        let count = shape
            .iter()
            .try_fold(1usize, |n, x| n.checked_mul(*x))
            .ok_or("tensor size overflow")?;
        let data = match &registry::representation_info(representation).kind {
            RepresentationKind::Dense(dtype) => count
                .checked_mul(dtype.bytes() as usize + std::mem::size_of::<bool>())
                .ok_or("tensor size overflow")?,
            _ => encoded_bytes(representation, shape)?,
        };
        data.checked_add(
            shape
                .len()
                .checked_mul(std::mem::size_of::<usize>())
                .ok_or("tensor rank overflow")?,
        )
        .and_then(|n| u64::try_from(n).ok())
        .ok_or_else(|| "tensor size overflow".into())
    }
    /// Actual retained vector payload capacities, for caller-owned input budgets.
    /// These vectors are live allocations, so their total cannot overflow.
    pub fn storage_bytes(&self) -> u64 {
        let (shape, data) = match self {
            Self::Dense {
                shape,
                bytes,
                initialized,
                ..
            } => (shape, bytes.capacity() + initialized.capacity()),
            Self::Encoded { shape, bytes, .. } => (shape, bytes.capacity()),
        };
        (data + shape.capacity() * std::mem::size_of::<usize>()) as u64
    }

    pub fn dense(dtype: DType, shape: Vec<usize>, values: Vec<f64>) -> Self {
        assert_eq!(values.len(), shape.iter().product::<usize>());
        let mut data = Self::uninitialized(registry::dense(dtype), shape);
        for (index, value) in values.into_iter().enumerate() {
            data.write(index, scalar_from_number(dtype, value));
        }
        data
    }

    /// Take ownership of canonical native bytes without a floating conversion.
    /// In particular, immutable NaN payloads and signed zero remain unchanged.
    pub fn dense_from_bytes(
        dtype: DType,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    ) -> Result<Self, String> {
        let count = element_count(&shape)?;
        let expected = count
            .checked_mul(dtype.bytes() as usize)
            .ok_or("tensor size overflow")?;
        if bytes.len() != expected {
            return Err(format!(
                "dense tensor has {} bytes; canonical layout requires {expected}",
                bytes.len()
            ));
        }
        Ok(Self::Dense {
            representation: registry::dense(dtype),
            initialized: vec![true; count],
            shape,
            bytes,
        })
    }

    pub fn encoded(
        representation: RepresentationId,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    ) -> Result<Self, String> {
        let expected = encoded_bytes(representation, &shape)?;
        if bytes.len() != expected {
            return Err(format!(
                "encoded tensor has {} bytes; canonical layout requires {expected}",
                bytes.len()
            ));
        }
        Ok(Self::Encoded {
            representation,
            shape,
            bytes,
        })
    }

    /// Storage whose geometry was already admitted by the memory budget
    /// (`allocation_bytes`), so it is host-addressable.
    pub(super) fn uninitialized(representation: RepresentationId, shape: Vec<usize>) -> Self {
        const ADMITTED: &str = "admitted tensor geometry is host-addressable";
        match &registry::representation_info(representation).kind {
            RepresentationKind::Dense(dtype) => {
                let count = element_count(&shape).expect(ADMITTED);
                let bytes = count.checked_mul(dtype.bytes() as usize).expect(ADMITTED);
                Self::Dense {
                    representation,
                    shape,
                    bytes: vec![0; bytes],
                    initialized: vec![false; count],
                }
            }
            RepresentationKind::Packed(_) | RepresentationKind::PackedRows(_) => Self::Encoded {
                representation,
                bytes: vec![0; encoded_bytes(representation, &shape).expect(ADMITTED)],
                shape,
            },
            RepresentationKind::External(_) => {
                unreachable!("checked source allocates external artifact storage")
            }
        }
    }

    /// The encoded bytes of whole trailing matrices `records` of encoded
    /// storage: each matrix is the encoded bytes of its own `[N, K]` shape,
    /// consecutive in the storage (`registry::record_writable`).
    pub(super) fn record_bytes(&mut self, records: std::ops::Range<usize>) -> Option<&mut [u8]> {
        let Self::Encoded {
            representation,
            shape,
            bytes,
        } = self
        else {
            return None;
        };
        let leading = shape.len().checked_sub(2)?;
        let record = encoded_bytes(*representation, &shape[leading..]).ok()?;
        if record.checked_mul(element_count(&shape[..leading]).ok()?) != Some(bytes.len()) {
            return None;
        }
        bytes.get_mut(records.start * record..records.end * record)
    }

    pub fn representation(&self) -> RepresentationId {
        match self {
            Self::Dense { representation, .. } | Self::Encoded { representation, .. } => {
                *representation
            }
        }
    }

    pub fn shape(&self) -> &[usize] {
        match self {
            Self::Dense { shape, .. } | Self::Encoded { shape, .. } => shape,
        }
    }

    /// Decode the logical contents through the representation's registered
    /// reference recipe, in row-major order.
    pub fn values(&self) -> Result<Vec<f64>, String> {
        match self {
            Self::Dense {
                representation,
                shape,
                bytes,
                initialized,
            } => {
                let RepresentationKind::Dense(dtype) =
                    registry::representation_info(*representation).kind
                else {
                    unreachable!("dense oracle storage has a non-dense representation")
                };
                let count = element_count(shape)?;
                let width = dtype.bytes() as usize;
                let mut out = Vec::with_capacity(count);
                for flat in 0..count {
                    match initialized.get(flat) {
                        Some(true) => {}
                        Some(false) => {
                            unreachable!("checked source reads an uninitialized tensor element")
                        }
                        None => unreachable!("checked read lies outside its tensor"),
                    }
                    out.push(read_dense(dtype, &bytes[flat * width..(flat + 1) * width]).to_f64());
                }
                Ok(out)
            }
            Self::Encoded {
                representation,
                shape,
                bytes,
            } => decode_encoded(*representation, shape, bytes, None),
        }
    }

    /// One registry decode component of every element, in row-major order.
    pub fn components(&self, role: registry::QuantizedComponent) -> Result<Vec<f64>, String> {
        let Self::Encoded {
            representation,
            shape,
            bytes,
        } = self
        else {
            return Err("decode components exist only for packed representations".into());
        };
        decode_encoded(*representation, shape, bytes, Some(role))
    }

    pub(super) fn read(&self, flat: usize) -> f64 {
        self.read_scalar(flat).to_f64()
    }

    /// The checker establishes initialization of every read element and the
    /// entry graph checks every index, so a failed read is an interpreter bug.
    pub(super) fn read_scalar(&self, flat: usize) -> ReferenceScalar {
        match self {
            Self::Dense { representation, .. } => {
                let RepresentationKind::Dense(dtype) =
                    registry::representation_info(*representation).kind
                else {
                    unreachable!("dense oracle storage has a non-dense representation")
                };
                read_dense(dtype, self.dense_element_bytes(flat))
            }
            Self::Encoded {
                representation,
                shape,
                bytes,
            } => decode(*representation, shape, bytes, flat, None),
        }
    }

    pub(super) fn read_component(
        &self,
        flat: usize,
        role: registry::QuantizedComponent,
    ) -> ReferenceScalar {
        match self {
            Self::Encoded {
                representation,
                shape,
                bytes,
            } => decode(*representation, shape, bytes, flat, Some(role)),
            Self::Dense { .. } if !role.requires_packed() => {
                super::scalar::cast(role.dtype(), self.read_scalar(flat))
            }
            Self::Dense { .. } => unreachable!("checked component needs encoded storage"),
        }
    }

    pub(super) fn write(&mut self, flat: usize, value: ReferenceScalar) {
        let Self::Dense {
            representation,
            bytes,
            initialized,
            ..
        } = self
        else {
            unreachable!("checked source writes read-only encoded storage")
        };
        let RepresentationKind::Dense(dtype) = &registry::representation_info(*representation).kind
        else {
            unreachable!("dense oracle storage has a non-dense representation")
        };
        let initialized = initialized
            .get_mut(flat)
            .unwrap_or_else(|| unreachable!("checked write lies outside its tensor"));
        let width = dtype.bytes() as usize;
        let value = super::scalar::cast(*dtype, value);
        bytes[flat * width..(flat + 1) * width]
            .copy_from_slice(&value.bits().to_le_bytes()[..width]);
        *initialized = true;
    }

    pub(super) fn dense_element_bytes(&self, flat: usize) -> &[u8] {
        let Self::Dense {
            representation,
            bytes,
            initialized,
            ..
        } = self
        else {
            unreachable!("dense element requested from encoded storage")
        };
        match initialized.get(flat) {
            Some(true) => {}
            Some(false) => unreachable!("checked source reads an uninitialized tensor element"),
            None => unreachable!("checked read lies outside its tensor"),
        }
        let RepresentationKind::Dense(dtype) = registry::representation_info(*representation).kind
        else {
            unreachable!("dense oracle storage has a non-dense representation")
        };
        let width = dtype.bytes() as usize;
        &bytes[flat * width..(flat + 1) * width]
    }

    pub(super) fn canonical_bytes(&self) -> Result<&[u8], String> {
        match self {
            Self::Dense {
                bytes, initialized, ..
            } => {
                if initialized.iter().any(|initialized| !initialized) {
                    return Err("read of uninitialized tensor element".into());
                }
                Ok(bytes)
            }
            Self::Encoded { bytes, .. } => Ok(bytes),
        }
    }

    pub(super) fn encoded_parts(&self) -> Option<(RepresentationId, &[usize], &[u8])> {
        match self {
            Self::Encoded {
                representation,
                shape,
                bytes,
            } => Some((*representation, shape, bytes)),
            Self::Dense { .. } => None,
        }
    }
}

fn element_count(shape: &[usize]) -> Result<usize, String> {
    shape
        .iter()
        .try_fold(1usize, |count, extent| count.checked_mul(*extent))
        .ok_or_else(|| "tensor size overflow".into())
}

pub(super) fn encoded_bytes(
    representation: RepresentationId,
    shape: &[usize],
) -> Result<usize, String> {
    let extents: Vec<u64> = shape.iter().map(|extent| *extent as u64).collect();
    let bytes = registry::canonical_bytes(representation, &extents)
        .ok_or("tensor size overflow, or rank below its representation's")?;
    usize::try_from(bytes).map_err(|_| "tensor is not host-addressable".to_owned())
}

/// Host reference decode of canonical dense or packed bytes of a tensor of
/// `shape` into logical values in row-major order without copying `bytes`.
/// Returns `Err` for external storage or a mismatched byte count.
pub fn decode_values(
    representation: RepresentationId,
    shape: &[usize],
    bytes: &[u8],
) -> Result<Vec<f64>, String> {
    match &registry::representation_info(representation).kind {
        RepresentationKind::Dense(dtype) => {
            let count = element_count(shape)?;
            let width = dtype.bytes() as usize;
            let expected = count.checked_mul(width).ok_or("tensor size overflow")?;
            if bytes.len() != expected {
                return Err(format!(
                    "dense tensor has {} bytes; canonical layout requires {expected}",
                    bytes.len()
                ));
            }
            let mut out = Vec::with_capacity(count);
            for chunk in bytes.chunks_exact(width) {
                out.push(read_dense(*dtype, chunk).to_f64());
            }
            Ok(out)
        }
        RepresentationKind::Packed(_) | RepresentationKind::PackedRows(_) => {
            let expected = encoded_bytes(representation, shape)?;
            if bytes.len() != expected {
                return Err(format!(
                    "encoded tensor has {} bytes; canonical layout requires {expected}",
                    bytes.len()
                ));
            }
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

fn plane_storage<'a>(
    info: &'a registry::RepresentationInfo,
    shape: &[usize],
) -> PlaneStorage<'a> {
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
            unreachable!("checked source decodes a conversion-only external representation")
        }
    }
}

fn decode(
    representation: RepresentationId,
    shape: &[usize],
    bytes: &[u8],
    flat: usize,
    component: Option<registry::QuantizedComponent>,
) -> ReferenceScalar {
    let info = registry::representation_info(representation);
    let recipe = registry::decode_recipe(representation, info.decoded)
        .unwrap_or_else(|| unreachable!("registered packed representation has no decode recipe"));
    let target = recipe
        .target(component)
        .expect("checked representation supports role");
    if let registry::DecodeComponent::Constant(value) = target {
        return value;
    }
    let storage = plane_storage(info, shape);
    let width = *shape
        .last()
        .unwrap_or_else(|| unreachable!("packed storage has rank zero"));
    if flat >= shape.iter().product() {
        unreachable!("checked read lies outside its tensor")
    }
    let row = flat / width;
    let column = flat % width;
    let group = storage.packet().group as usize;
    let packet = column / group;
    let local = (column % group) as u64;
    let Ok(value) = recipe.decode(
        &mut ReferenceDecode {
            storage: &storage,
            bytes,
            row,
            packet,
            local,
        },
        target,
    );
    value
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

    fn interpret_trellis_code(
        &mut self,
        words_plane: &registry::PlaneSchema,
        init_plane: &registry::PlaneSchema,
        trellis: &'static registry::TrellisCodes,
    ) -> Result<ReferenceScalar, Self::Error> {
        let code = trellis.decode_element(
            self.local as u32,
            |g, k| {
                let entry = u64::from(g * trellis.planes + k);
                self.storage
                    .read_plane(self.bytes, self.row, self.packet, words_plane.ordinal as usize, entry)
                    .bits() as u32
            },
            |b| {
                self.storage
                    .read_plane(
                        self.bytes,
                        self.row,
                        self.packet,
                        init_plane.ordinal as usize,
                        u64::from(b),
                    )
                    .bits() as u8
            },
        );
        Ok(ReferenceScalar::I32(code))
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
            | PlaneEncoding::Trellis(_)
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
            | PlaneEncoding::Trellis(_)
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

pub(super) fn scalar_from_number(dtype: DType, value: f64) -> ReferenceScalar {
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
            assert_eq!(tensor.read(0).to_bits(), (-0f64).to_bits());
            assert!(tensor.read(1).is_nan());
            assert!(tensor.read(2).is_nan());
            assert_eq!(tensor.canonical_bytes().unwrap(), bytes);
        }
    }

    #[test]
    fn initialization_and_typed_payload_accounting_follow_actual_storage() {
        for dtype in [
            DType::F32,
            DType::F16,
            DType::BF16,
            DType::I32,
            DType::U32,
            DType::U64,
            DType::Bool,
        ] {
            let representation = registry::dense(dtype);
            let mut tensor = TensorData::uninitialized(representation, vec![2]);
            tensor.write(0, scalar_from_number(dtype, 1.5));
            assert_eq!(tensor.read(0), round_to(dtype, 1.5));
            assert!(tensor.canonical_bytes().is_err());
            tensor.write(1, scalar_from_number(dtype, 0.));
            assert_eq!(
                tensor.canonical_bytes().unwrap().len(),
                2 * dtype.bytes() as usize
            );
            let expected = 2 * (u64::from(dtype.bytes()) + 1) + std::mem::size_of::<usize>() as u64;
            assert_eq!(
                TensorData::allocation_bytes(representation, &[2]).unwrap(),
                expected
            );
            assert_eq!(tensor.storage_bytes(), expected);
        }
        let mut shape = Vec::with_capacity(5);
        shape.push(2);
        let mut bytes = Vec::with_capacity(20);
        bytes.extend_from_slice(&[0; 8]);
        let tensor = TensorData::dense_from_bytes(DType::F32, shape, bytes).unwrap();
        assert_eq!(
            tensor.storage_bytes(),
            20 + 2 + 5 * std::mem::size_of::<usize>() as u64
        );
    }

    #[test]
    fn native_dense_geometry_is_validated_before_allocation() {
        assert!(TensorData::dense_from_bytes(DType::F32, vec![2], vec![0; 7]).is_err());
        assert!(TensorData::dense_from_bytes(DType::F32, vec![usize::MAX, 2], vec![]).is_err());
        let scalar =
            TensorData::dense_from_bytes(DType::F32, vec![], 1f32.to_le_bytes().to_vec()).unwrap();
        assert_eq!(scalar.read(0), 1.);
        let empty = TensorData::dense_from_bytes(DType::F32, vec![0], vec![]).unwrap();
        assert!(empty.canonical_bytes().unwrap().is_empty());
    }

    #[test]
    #[should_panic(expected = "uninitialized")]
    fn uninitialized_read_is_an_interpreter_defect() {
        TensorData::uninitialized(registry::dense(DType::F32), vec![2]).read(0);
    }

    #[test]
    #[should_panic(expected = "outside its tensor")]
    fn out_of_bounds_write_is_an_interpreter_defect() {
        TensorData::dense(DType::F32, vec![2], vec![0.; 2])
            .write(2, scalar_from_number(DType::F32, 1.));
    }
}
