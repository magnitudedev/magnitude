//! Element data types and bit-exact FP32 rank-order `0..P-1` CPU reference
//! reduction for collectives.

use serde::{Deserialize, Serialize};

/// Element data type supported by [`crate::CollectiveGroup`] `AllReduce(SUM)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum CollectiveDType {
    /// IEEE-754 32-bit float (`f32`).
    F32,
    /// IEEE-754 16-bit float (`f16`).
    F16,
    /// Brain floating-point 16-bit (`bf16`).
    Bf16,
}

impl CollectiveDType {
    /// Size of one element in bytes.
    pub const fn element_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
        }
    }

    /// Total payload size in bytes for `count` elements.
    pub const fn payload_bytes(self, count: usize) -> Option<usize> {
        count.checked_mul(self.element_bytes())
    }
}

use crate::group::{ReduceRounding, ReduceWriteMode};
use seismic_codegen::cpu::ordered::{HostRows, OrderedFold};
pub use seismic_lang::narrow_float::f16_to_f32 as f16_bits_to_f32;

/// Binary16 wire payloads retain the high NaN bits, including the sign.
#[inline]
pub fn f32_to_f16_bits_rn(value: f32) -> u16 {
    if value.is_nan() {
        let bits = value.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let payload = ((bits >> 13) & 0x3ff) as u16;
        sign | 0x7c00 | payload.max(1)
    } else {
        seismic_lang::narrow_float::f16_bits(value)
    }
}

#[inline]
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[inline]
pub fn f32_to_bf16_bits_rn(value: f32) -> u16 {
    (seismic_lang::narrow_float::bf16_round(value).to_bits() >> 16) as u16
}

impl CollectiveDType {
    fn emit(self, rows: HostRows<'_>, dst: &mut [u8], round: Option<ReduceRounding>) {
        match self {
            Self::F32 => rows.emit(dst, f32::from_le_bytes, f32::to_le_bytes, |v| {
                round.map_or(v, |r| r.round_f32(v))
            }),
            Self::Bf16 => rows.emit(
                dst,
                |b| bf16_bits_to_f32(u16::from_le_bytes(b)),
                |v| f32_to_bf16_bits_rn(v).to_le_bytes(),
                std::convert::identity,
            ),
            Self::F16 => rows.emit(
                dst,
                |b| f16_bits_to_f32(u16::from_le_bytes(b)),
                |v| f32_to_f16_bits_rn(v).to_le_bytes(),
                std::convert::identity,
            ),
        }
    }

    pub(crate) fn reduce(self, fold: OrderedFold, inputs: &[&[u8]], out: &mut [u8]) {
        self.emit(HostRows::Reduce(fold, inputs), out, None)
    }
}

pub(crate) fn apply_reduce_write_mode(
    dtype: CollectiveDType,
    source: &[u8],
    dst: &mut [u8],
    mode: ReduceWriteMode,
) {
    // Narrow rows were already rounded by the reduction store. Copying
    // without conversion also preserves signaling NaNs on exact overwrite.
    if mode.is_overwrite() && (mode.rounding().is_none() || dtype != CollectiveDType::F32) {
        dst.copy_from_slice(source);
    } else {
        dtype.emit(
            HostRows::Map {
                source,
                add_destination: !mode.is_overwrite(),
            },
            dst,
            mode.rounding(),
        );
    }
}

/// Deterministic FP32 rank-order `0..inputs.len()` `AllReduce(SUM)` writing
/// directly into pre-allocated `out` (zero heap allocations).
pub fn reduce_allreduce_sum_into(dtype: CollectiveDType, inputs: &[&[u8]], out: &mut [u8]) {
    dtype.reduce(OrderedFold::Sum, inputs, out);
}

/// Deterministic CPU reference `AllReduce(SUM)` accumulating in FP32 strictly
/// in rank order `0..inputs.len()`.
pub fn reference_allreduce_sum(dtype: CollectiveDType, inputs: &[&[u8]]) -> Vec<u8> {
    assert!(
        !inputs.is_empty(),
        "reference_allreduce_sum requires at least 1 rank"
    );
    let mut out = vec![0u8; inputs[0].len()];
    let bytes = out.len();
    assert!(inputs.iter().all(|buf| buf.len() == bytes));
    assert_eq!(bytes % dtype.element_bytes(), 0);
    let count = bytes / dtype.element_bytes();
    match dtype {
        CollectiveDType::F32 => {
            for i in 0..count {
                let off = i * 4;
                let mut acc = 0.0f32;
                for buf in inputs {
                    let v = f32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
                    acc += v;
                }
                out[off..off + 4].copy_from_slice(&acc.to_le_bytes());
            }
        }
        CollectiveDType::F16 => {
            for i in 0..count {
                let off = i * 2;
                let mut acc = 0.0f32;
                for buf in inputs {
                    let bits = u16::from_le_bytes(buf[off..off + 2].try_into().unwrap());
                    acc += f16_bits_to_f32(bits);
                }
                let out_bits = f32_to_f16_bits_rn(acc);
                out[off..off + 2].copy_from_slice(&out_bits.to_le_bytes());
            }
        }
        CollectiveDType::Bf16 => {
            for i in 0..count {
                let off = i * 2;
                let mut acc = 0.0f32;
                for buf in inputs {
                    let bits = u16::from_le_bytes(buf[off..off + 2].try_into().unwrap());
                    acc += bf16_bits_to_f32(bits);
                }
                let out_bits = f32_to_bf16_bits_rn(acc);
                out[off..off + 2].copy_from_slice(&out_bits.to_le_bytes());
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_and_bf16_roundtrip_and_rank_order() {
        for &v in &[0.0f32, -0.0, 1.0, -2.5, 0.000_976_562_5, 65504.0] {
            let h = f32_to_f16_bits_rn(v);
            let back = f16_bits_to_f32(h);
            assert_eq!(back.to_bits(), v.to_bits(), "f16 roundtrip for {v}");
        }
        for &v in &[0.0f32, 1.0, -3.5, 128.0, 0.125] {
            let b = f32_to_bf16_bits_rn(v);
            let back = bf16_bits_to_f32(b);
            assert_eq!(back.to_bits(), v.to_bits(), "bf16 roundtrip for {v}");
        }

        // Verify rank-order sensitivity (non-associativity of FP32):
        // (1e8 + (-1e8)) + 1.0 == 1.0, whereas (1e8 + 1.0) + (-1e8) == 0.0.
        let r0 = 1e8_f32.to_le_bytes();
        let r1 = (-1e8_f32).to_le_bytes();
        let r2 = 1.0_f32.to_le_bytes();
        let res_012 = reference_allreduce_sum(CollectiveDType::F32, &[&r0, &r1, &r2]);
        let res_021 = reference_allreduce_sum(CollectiveDType::F32, &[&r0, &r2, &r1]);
        assert_eq!(f32::from_le_bytes(res_012.try_into().unwrap()), 1.0);
        assert_eq!(f32::from_le_bytes(res_021.try_into().unwrap()), 0.0);
    }
}

#[test]
fn ordered_host_rows_preserve_wire_bits_and_rank_order() {
    let pack = |values: &[f32]| {
        let mut bytes = vec![0xaa];
        bytes.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        bytes
    };
    let a = pack(&[-0.0, 0.0, 1e8, f32::NAN, -2.0]);
    let b = pack(&[0.0, -0.0, -1e8, 1.0, 2.0]);
    let c = pack(&[0.0, 0.0, 1.0, 2.0, 0.0]);
    let inputs = [&a[1..], &b[1..], &c[1..]];
    let mut out = [0xaa; 21];
    let dtype = CollectiveDType::F32;
    for (fold, expected) in [
        (OrderedFold::Maximum, [-0.0, 0.0, 1e8, f32::NAN, 2.0]),
        (OrderedFold::Minimum, [-0.0, 0.0, -1e8, f32::NAN, -2.0]),
    ] {
        dtype.reduce(fold, &inputs, &mut out[1..]);
        assert_eq!(out.as_slice(), pack(&expected));
    }
    reduce_allreduce_sum_into(dtype, &inputs, &mut out[1..]);
    assert_eq!(out[9..13], 1f32.to_le_bytes());
    assert_eq!(out[1..5], 0f32.to_le_bytes());
    for dtype in [CollectiveDType::F16, CollectiveDType::Bf16] {
        let signed_nan = 0xfc01u16.to_le_bytes();
        let mut dst = [0; 2];
        apply_reduce_write_mode(
            dtype,
            &signed_nan,
            &mut dst,
            ReduceWriteMode::OverwriteDstRounded(ReduceRounding::F16),
        );
        assert_eq!(dst, signed_nan);
    }
    assert_eq!(f32_to_f16_bits_rn(f32::from_bits(0xff80_0001)), 0xfc01);
}
