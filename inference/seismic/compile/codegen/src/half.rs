//! Binary16 storage conversion for integer repacking and targets without half arithmetic.

use crate::{SimtBuilder, SimtCmp};

pub(crate) enum Nan {
    /// Dense repacking follows seismic_lang::narrow_float::f16_bits.
    Canonical,
    /// Vulkan retains the high payload bits and sets the quiet bit.
    QuietPayload,
}

/// Round to nearest, ties to even, in the low half of a word. Neither FP32
/// rounding mode nor denormal handling affects this integer sequence.
pub(crate) fn encode<B: SimtBuilder>(b: &B, value: B::F32, nan: Nan) -> B::U32 {
    let c = |x| b.const_u32(x);
    let bits = b.bitcast_f32_to_u32(value);
    let sign = b.and_u32(b.shr_u32(bits, c(16)), c(0x8000));
    let mag = b.and_u32(bits, c(0x7fff_ffff));
    let exp = b.shr_u32(mag, c(23));
    let fraction = b.and_u32(mag, c(0x007f_ffff));

    // A normal loses 13 bits after rebiasing. A subnormal retains the
    // implicit leading bit and loses another bit per exponent step.
    // Below 2^-25 even a full significand rounds to zero at shift 25.
    let shift = b.sub_u32(c(126), b.min_u32(b.max_u32(exp, c(101)), c(113)));
    let significand = b.selp_u32(
        b.or_u32(fraction, c(0x0080_0000)),
        b.sub_u32(mag, c(0x3800_0000)),
        b.cmp_u32(SimtCmp::Lt, exp, c(113)),
    );
    let lsb = b.and_u32(b.shr_u32(significand, shift), c(1));
    let halfway = b.shl_u32(c(1), b.sub_u32(shift, c(1)));
    let bias = b.add_u32(b.sub_u32(halfway, c(1)), lsb);
    let rounded = b.shr_u32(b.add_u32(significand, bias), shift);

    // 65520 is the tie between the last finite half and overflow.
    let finite_or_inf = b.selp_u32(c(0x7c00), rounded, b.cmp_u32(SimtCmp::Ge, mag, c(0x477f_f000)));
    let quiet = match nan {
        Nan::Canonical => c(0x7e00),
        Nan::QuietPayload => b.or_u32(c(0x7e00), b.shr_u32(fraction, c(13))),
    };
    let payload = b.selp_u32(quiet, finite_or_inf, b.cmp_u32(SimtCmp::Gt, mag, c(0x7f80_0000)));
    b.or_u32(sign, payload)
}
