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

/// Convert IEEE-754 `f16` bits to `f32` (exact).
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal f16 -> normal f32.
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        // Inf / NaN.
        sign | (0xff << 23) | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

/// Convert `f32` to IEEE-754 `f16` bits with round-to-nearest-even (matching
/// PTX `cvt.rn.f16.f32`).
pub fn f32_to_f16_bits_rn(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        // Inf or NaN.
        if mant == 0 {
            return sign | 0x7c00;
        }
        let nan_mant = ((mant >> 13) as u16).max(1);
        return sign | 0x7c00 | nan_mant;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        // Overflow to Inf.
        return sign | 0x7c00;
    }
    if unbiased >= -14 {
        // Normal f16.
        let h_exp = ((unbiased + 15) as u16) << 10;
        let shifted = mant >> 13;
        let rem = mant & 0x1fff;
        let round_up = rem > 0x1000 || (rem == 0x1000 && (shifted & 1) != 0);
        let h_mant = (shifted as u16) + u16::from(round_up);
        return sign | (h_exp + h_mant);
    }
    if unbiased < -25 {
        // Underflow to signed zero.
        return sign;
    }
    // Subnormal f16.
    let full_mant = mant | 0x0080_0000;
    let shift = (-14 - unbiased) as u32 + 13;
    let shifted = full_mant >> shift;
    let mask = (1u32 << shift) - 1;
    let half = 1u32 << (shift - 1);
    let rem = full_mant & mask;
    let round_up = rem > half || (rem == half && (shifted & 1) != 0);
    sign | ((shifted as u16) + u16::from(round_up))
}

/// Convert `bf16` bits to `f32` (exact: shift left by 16).
#[inline]
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Convert `f32` to `bf16` bits with round-to-nearest-even (matching PTX
/// `cvt.rn.bf16.f32`).
#[inline]
pub fn f32_to_bf16_bits_rn(value: f32) -> u16 {
    let bits = value.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        // Quiet NaN.
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Deterministic FP32 rank-order `0..inputs.len()` `AllReduce(SUM)` writing
/// directly into pre-allocated `out` (zero heap allocations).
pub fn reduce_allreduce_sum_into(dtype: CollectiveDType, inputs: &[&[u8]], out: &mut [u8]) {
    assert!(!inputs.is_empty(), "reduce_allreduce_sum_into requires at least 1 rank");
    let bytes = out.len();
    assert!(
        inputs.iter().all(|buf| buf.len() == bytes),
        "all rank buffers and output must have equal byte length"
    );
    let elem_bytes = dtype.element_bytes();
    assert_eq!(bytes % elem_bytes, 0, "payload bytes must be a multiple of element_bytes");
    let count = bytes / elem_bytes;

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
}

/// Deterministic CPU reference `AllReduce(SUM)` accumulating in FP32 strictly
/// in rank order `0..inputs.len()`.
pub fn reference_allreduce_sum(dtype: CollectiveDType, inputs: &[&[u8]]) -> Vec<u8> {
    assert!(!inputs.is_empty(), "reference_allreduce_sum requires at least 1 rank");
    let mut out = vec![0u8; inputs[0].len()];
    reduce_allreduce_sum_into(dtype, inputs, &mut out);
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
