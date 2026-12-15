//! Independent nearest-even reference used by the typed storage and CUDA tests.

/// Round-to-nearest-even f32 → bf16 for non-NaN values.
pub fn bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

/// Round-to-nearest-even f32 → f16 for non-NaN values.
pub fn f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x7f_ffff;
    if exponent == 0xff {
        return sign | 0x7c00;
    }
    let biased = exponent - 127 + 15;
    if biased >= 0x1f {
        return sign | 0x7c00;
    }
    let round = |value: u32, shift: u32| {
        let half = 1u32 << (shift - 1);
        let remainder = value & ((1u32 << shift) - 1);
        let truncated = value >> shift;
        if remainder > half || (remainder == half && truncated & 1 == 1) {
            truncated + 1
        } else {
            truncated
        }
    };
    if biased <= 0 {
        if biased < -10 {
            return sign;
        }
        // Subnormal result: units of 2^-24.
        return sign | round(mantissa | 0x80_0000, (14 - biased) as u32) as u16;
    }
    // A carry out of the mantissa increments the exponent (to infinity at the top).
    sign | round(((biased as u32) << 23) | mantissa, 13) as u16
}
