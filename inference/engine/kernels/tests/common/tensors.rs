//! Typed kernel inputs and observed result storage.
#![allow(dead_code)]
use seismic_lang::{registry, types::DType};
pub fn element(dtype: DType) -> seismic::Element {
    match dtype {
        DType::F32 => seismic::Element::f32(),
        DType::BF16 => seismic::Element::bf16(),
        DType::F16 => seismic::Element::f16(),
        other => panic!("unsupported element {other:?}"),
    }
}

pub fn tensor(
    device: &seismic::Device,
    dtype: DType,
    shape: &[u64],
    values: &[f32],
) -> seismic::Tensor {
    let charges = seismic::Charges::tally(device);
    let bytes = match dtype {
        DType::F32 => values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
        DType::BF16 => values
            .iter()
            .flat_map(|v| ((registry::bf16_round(*v).to_bits() >> 16) as u16).to_le_bytes())
            .collect(),
        DType::F16 => values
            .iter()
            .flat_map(|v| registry::f16_bits(*v).to_le_bytes())
            .collect(),
        other => panic!("unsupported element {other:?}"),
    };
    seismic::Tensor::from_host(&charges, element(dtype), shape, &bytes).unwrap()
}

pub fn i32_tensor(device: &seismic::Device, shape: &[u64], values: &[i32]) -> seismic::Tensor {
    let charges = seismic::Charges::tally(device);
    let bytes = values
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>();
    seismic::Tensor::from_host(&charges, seismic::Element::i32(), shape, &bytes).unwrap()
}

pub fn read_floats(dtype: DType, tensor: &seismic::Tensor) -> Vec<f32> {
    let raw = tensor.read_to_host().unwrap();
    match dtype {
        DType::F32 => raw
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect(),
        DType::BF16 => raw
            .chunks_exact(2)
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(b.try_into().unwrap())) << 16))
            .collect(),
        DType::F16 => raw
            .chunks_exact(2)
            .map(|b| registry::f16_to_f32(u16::from_le_bytes(b.try_into().unwrap())))
            .collect(),
        other => panic!("unsupported element {other:?}"),
    }
}

pub fn read_i32(tensor: &seismic::Tensor) -> Vec<i32> {
    tensor
        .read_to_host()
        .unwrap()
        .chunks_exact(4)
        .map(|bytes| i32::from_le_bytes(bytes.try_into().unwrap()))
        .collect()
}
pub fn read_u32(tensor: &seismic::Tensor) -> Vec<u32> {
    tensor
        .read_to_host()
        .unwrap()
        .chunks_exact(4)
        .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
        .collect()
}
pub fn u32_tensor(device: &seismic::Device, shape: &[u64], values: &[u32]) -> seismic::Tensor {
    let bytes = values
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>();
    seismic::Tensor::from_host(
        &seismic::Charges::tally(device),
        seismic::Element::u32(),
        shape,
        &bytes,
    )
    .unwrap()
}

pub fn f32_tensor(device: &seismic::Device, shape: &[u64], values: &[f32]) -> seismic::Tensor {
    tensor(device, DType::F32, shape, values)
}
pub fn read_f32(tensor: &seismic::Tensor) -> Vec<f32> {
    read_floats(DType::F32, tensor)
}
pub fn pattern(count: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            ((state >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

pub fn stored(dtype: DType, values: &[f32]) -> Vec<f32> {
    match dtype {
        DType::F32 => values.to_vec(),
        DType::BF16 => values.iter().map(|v| registry::bf16_round(*v)).collect(),
        DType::F16 => values.iter().map(|v| registry::f16_round(*v)).collect(),
        other => panic!("unsupported element {other:?}"),
    }
}
