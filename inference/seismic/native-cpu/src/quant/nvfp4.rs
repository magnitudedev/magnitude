//! The NVFP4 rows rule: activation rows as the NVFP4 operands a weight's
//! W4A4 recipe multiplies (docs/precision.md, "NVFP4 operands"; the portable
//! `nvfp4_row`, which every backend's staging follows).

use super::largest;
use seismic_lang::registry::OperandRecipe;

/// Applies `recipe` in place to `values`, matching `operand_rows.seismic` bit for bit.
#[inline(always)]
pub fn apply_recipe(recipe: OperandRecipe, values: &mut [f32]) {
    match recipe {
        OperandRecipe::Rounded => {}
        OperandRecipe::Nvfp4Rows => row(values),
        OperandRecipe::Nvfp4FourOverSixMae => row_fouroversix_mae(values),
        OperandRecipe::Mxfp8Rows => row_mxfp8(values),
    }
}

/// The row `values` as NVFP4 operands, in place: g, the least power of two at or above
/// amax(|row|) / (6 * 448); per 16-value block s, amax(|block|) / (6 * g)
/// onto UE4M3; each value q * g * s with q, x / (g * s) onto E2M1,
/// saturating at 6 (zero where s is). Every step rounds to nearest even, and
/// q * g * s is exact in F32. A NaN or ±Inf in the row makes amax NaN or
/// +Inf ([`largest`]), and so g NaN: every value of the row is then NaN.
#[inline(always)]
pub fn row(values: &mut [f32]) {
    let g = nvfp4_global_for(largest(values), 2688.0);
    for block in values.chunks_mut(16) {
        let maximum = block.iter().fold(0.0f32, |held, value| held.max(value.abs()));
        let d = g * ue4m3(maximum / (6.0 * g));
        for value in block {
            *value = if d == 0.0 { 0.0 } else { e2m1(*value / d) * d };
        }
    }
}

/// The row `values` as NVFP4 four-over-six MAE operands, in place: per-token
/// global scale `g` is the least power of two at or above `amax(|row|) / (6 * 256)`
/// (`E4M3_MAX_FOUROVERSIX = 256`, keeping peak-block `amax / (4 * g) <= 384 <= 448`
/// so UE4M3 never saturates), per 16-value block choosing between `amax / (6g)`
/// and `amax / (4g)` by strictly lower MAE (ties keep `amax / (6g)`).
#[inline(always)]
pub fn row_fouroversix_mae(values: &mut [f32]) {
    let g = nvfp4_global_for(largest(values), 1536.0);
    for block in values.chunks_mut(16) {
        let maximum = block.iter().fold(0.0f32, |held, value| held.max(value.abs()));
        let d6 = g * ue4m3(maximum / (6.0 * g));
        let d4 = g * ue4m3(maximum / (4.0 * g));
        let mut mae6 = 0.0f32;
        let mut mae4 = 0.0f32;
        for &x in block.iter() {
            let q6 = if d6 == 0.0 { 0.0 } else { e2m1(x / d6) * d6 };
            let q4 = if d4 == 0.0 { 0.0 } else { e2m1(x / d4) * d4 };
            mae6 += (q6 - x).abs();
            mae4 += (q4 - x).abs();
        }
        let d = if mae4 < mae6 { d4 } else { d6 };
        for value in block {
            *value = if d == 0.0 { 0.0 } else { e2m1(*value / d) * d };
        }
    }
}

/// The row `values` as OCP MXFP8 operands, in place: per 32-value block,
/// UE8M0 power-of-two scale `s = 2^ceil(log2(amax / 448))` clamped to normal
/// F32 binades (0 for zero block, NaN for non-finite block), nearest-to-even E4M3FN.
#[inline(always)]
pub fn row_mxfp8(values: &mut [f32]) {
    for block in values.chunks_mut(32) {
        let amax = largest(block);
        let amax_bits = amax.to_bits();
        let s = if amax_bits == 0 {
            0.0
        } else if !amax.is_finite() {
            f32::NAN
        } else {
            let bits = (amax / 448.0).to_bits();
            let exponent = ((bits >> 23) + u32::from(bits & 0x7f_ffff != 0)).clamp(1, 254);
            f32::from_bits(exponent << 23)
        };
        for value in block {
            *value = if s == 0.0 { 0.0 } else { e4m3(*value / s) * s };
        }
    }
}

#[inline(always)]
fn nvfp4_global_for(amax: f32, max_range: f32) -> f32 {
    let bits = (amax / max_range).to_bits();
    if amax.is_finite() {
        f32::from_bits(((bits >> 23) + u32::from(bits & 0x7f_ffff != 0)).clamp(1, 254) << 23)
    } else {
        f32::NAN
    }
}

/// v onto signed E4M3FN (saturating at +-448), nearest-to-even, preserving NaN.
#[inline(always)]
fn e4m3(v: f32) -> f32 {
    if v.is_nan() {
        return v;
    }
    let a = v.abs();
    let m = if a >= 448.0 { 448.0 } else { ue4m3(a) };
    if v < 0.0 { -m } else { m }
}

/// v >= 0 onto UE4M3 (exponent bias 7, three mantissa bits, subnormal
/// quantum 2^-9), saturating at 448.
#[inline(always)]
fn ue4m3(v: f32) -> f32 {
    let exponent = ((v.to_bits() >> 23) & 255).max(121);
    let quantum = f32::from_bits((exponent - 3) << 23);
    ((v / quantum).round_ties_even() * quantum).min(448.0)
}

/// v onto E2M1's magnitudes with v's sign, saturating at 6; NaN stays NaN.
#[inline(always)]
fn e2m1(v: f32) -> f32 {
    let a = v.abs();
    let m = if a <= 0.25 {
        0.0
    } else if a < 0.75 {
        0.5
    } else if a <= 1.25 {
        1.0
    } else if a < 1.75 {
        1.5
    } else if a <= 2.5 {
        2.0
    } else if a < 3.5 {
        3.0
    } else if a <= 5.0 {
        4.0
    } else if a > 5.0 {
        6.0
    } else {
        a
    };
    if v < 0.0 { -m } else { m }
}
