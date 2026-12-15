//! Scalar probes use one word recipe and one host oracle across targets.
use seismic_lang::registry::bf16_round;
use seismic_operand::CpuScalarOp;
use std::sync::Arc;

/// Strict math is generated from the same word recipe as the program.
/// In particular exp is not a scaled exp2 instruction.
pub(super) fn arithmetic_recipe(
    service: CpuScalarOp,
) -> (Arc<seismic_lang::reference_math::ReferenceRecipe>, usize) {
    use seismic_lang::reference_math::{ScalarOp, scalar_recipe};
    use seismic_lang::{
        syntax::ast::{BinaryOp, UnaryOp},
        types::DType,
    };
    use seismic_loop_ir::PureMathOp;
    use CpuScalarOp::*;
    match service {
        StrictDivF32 => (
            scalar_recipe(ScalarOp::Binary(BinaryOp::Div), &[DType::F32; 2]),
            2,
        ),
        StrictSqrtF32 => (PureMathOp::Sqrt.reference_recipe(DType::F32), 1),
        StrictNegF32 => (
            scalar_recipe(ScalarOp::Unary(UnaryOp::Neg), &[DType::F32]),
            1,
        ),
        StrictExpF32 => (PureMathOp::Exp.reference_recipe(DType::F32), 1),
        StrictMaxF32 => (PureMathOp::Max.reference_recipe(DType::F32), 2),
        StrictTanhF32 => (PureMathOp::Tanh.reference_recipe(DType::F32), 1),
        _ => unreachable!("not a strict arithmetic service"),
    }
}

// One binary16 significand binade, both signs, and four locations within
// each rounding interval. BF16 covers the same cases at its own spacing.
pub(super) const ELEMENTS: u32 = 1024 * 2 * 4;

pub(super) fn input(i: u32, shift: u32) -> f32 {
    let tie = 1 << (shift - 1);
    let residue = [0, tie - 1, tie, tie + 1][(i & 3) as usize];
    let fraction = ((i >> 2) << shift) & 0x7f_ffff;
    f32::from_bits(((i >> 12) << 31) | 0x3f80_0000 | fraction | residue)
}

pub(super) fn bf16_bits(x: f32) -> u16 {
    (bf16_round(x).to_bits() >> 16) as u16
}

pub(super) const DIVISOR: f32 = 3.25;
pub(super) const BITOR_MASK: u32 = 0x5a5a_0f0f;
pub(super) const CMP_SELECT_I32_BOUND: i32 = 0x0012_3456;

/// Exact host-oracle word pairs `(input_bits, expected_output_bits)` for
/// calibrated bitwise and compare-select scalar services (`F3`).
pub(super) fn bitwise_cmp_words(op: CpuScalarOp, i: u32) -> (u32, u32) {
    use CpuScalarOp::*;
    match op {
        BitOrU32 => {
            let x = i.wrapping_mul(0x9e37_79b9);
            (x, x | BITOR_MASK)
        }
        CmpSelectF32 => {
            const EDGE_F32: [f32; 16] = [
                f32::from_bits(0x7fc0_1234),
                f32::from_bits(7),
                -0.0,
                0.0,
                -104.,
                -12.,
                -1.,
                -0.5,
                0.25,
                0.5,
                1.,
                2.,
                3.25,
                8.,
                88.,
                90.,
            ];
            let x = EDGE_F32[(i as usize) % EDGE_F32.len()];
            let y = if x > DIVISOR { x } else { DIVISOR };
            (x.to_bits(), y.to_bits())
        }
        CmpSelectI32 => {
            let x = i.wrapping_mul(0x9e37_79b9) as i32;
            let y = if x > CMP_SELECT_I32_BOUND {
                x
            } else {
                CMP_SELECT_I32_BOUND
            };
            (x as u32, y as u32)
        }
        _ => unreachable!("not a bitwise or compare-select service"),
    }
}

pub(super) fn native_words(op: CpuScalarOp, i: u32) -> (u32, u32) {
    use CpuScalarOp::*;
    match op {
        RsqrtF32 | DivF32 => {
            // Exact binary32 centers. Powers of four have exact reciprocal
            // square roots. A 14-bit significand times 13/4 stays exact.
            let z = i.wrapping_mul(0x9e37_79b9);
            let x = if op == RsqrtF32 {
                f32::from_bits((65 + 2 * (z >> 26)) << 23) as f64
            } else {
                let quotient = f32::from_bits(((119 + (z >> 28)) << 23) | ((z & 8191) << 10));
                f64::from(quotient) * f64::from(DIVISOR)
            };
            let y = if op == RsqrtF32 {
                x.sqrt().recip()
            } else {
                x / f64::from(DIVISOR)
            };
            ((x as f32).to_bits(), (y as f32).to_bits())
        }
        Exp2F32 => {
            // Integer exponents have an exact normal binary32 result.
            let exponent = (i % 16) as i32 - 8;
            ((exponent as f32).to_bits(), ((127 + exponent) as u32) << 23)
        }
        _ => unreachable!("not a native arithmetic service"),
    }
}

/// Independent off-center native inputs with exact `f64` reference outputs.
/// Preserves `native_words` exact centers while exercising non-exact rounding,
/// minimax polynomials, and SFU approximation tails under contract-derived bounds.
pub(super) fn native_off_center_samples(op: CpuScalarOp) -> [(f32, f64); 16] {
    use CpuScalarOp::*;
    match op {
        DivF32 => {
            // Numerators coprime to 13 (DIVISOR = 13/4), so every quotient has a
            // non-terminating binary fraction and exercises IEEE-754 rounding.
            const NUMERATORS: [u32; 16] = [
                14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 29, 30,
            ];
            std::array::from_fn(|i| {
                let x = NUMERATORS[i] as f32 * 0.0625;
                (x, f64::from(x) / f64::from(DIVISOR))
            })
        }
        RsqrtF32 => std::array::from_fn(|i| {
            // Positive normal non-squares with irrational reciprocal square roots.
            let x = 1.5 + (i as f32) * 0.375;
            (x, f64::from(x).sqrt().recip())
        }),
        Exp2F32 => std::array::from_fn(|i| {
            // Non-integer fractional exponents strictly inside [-0.5, 0.5] so
            // both CPU minimax and Vulkan `3 + 2*|x| <= 4 ULP` bounds are tight.
            let x = -0.468_75 + (i as f32) * 0.0625;
            (x, f64::from(x).exp2())
        }),
        _ => unreachable!("not a native arithmetic service"),
    }
}

/// Contract-derived verification against an independent `f64` reference.
/// Never widens exact-center tolerances; enforces strict IEEE-754 round-to-nearest
/// when `(relative, absolute_ulps) == (0.0, 0.0)`.
pub(super) fn verify_native_f64(
    op_name: &str,
    lane: usize,
    actual_bits: u32,
    exact_f64: f64,
    relative: f64,
    absolute_ulps: f64,
) -> Result<u32, String> {
    let nearest = exact_f64 as f32;
    let nearest_bits = nearest.to_bits();
    let result_f32 = f32::from_bits(actual_bits);
    let result = f64::from(result_f32);
    if !nearest.is_normal() || exact_f64 <= 0.0 || !result.is_finite() {
        return Err(format!(
            "{op_name} invalid witness lane {lane}: {actual_bits:#010x} vs {nearest_bits:#010x}"
        ));
    }
    if relative == 0.0 && absolute_ulps == 0.0 {
        if actual_bits != nearest_bits {
            return Err(format!(
                "{op_name} lane {lane} returned {actual_bits:#010x}, expected exact {nearest_bits:#010x}"
            ));
        }
        return Ok(0);
    }
    // Smaller adjacent binary32 spacing at the reference value.
    let ulp = f64::from(nearest) - f64::from(f32::from_bits(nearest_bits - 1));
    let error = (result - exact_f64).abs();
    let bound = relative * exact_f64.abs() + absolute_ulps * ulp;
    if error > bound {
        return Err(format!(
            "{op_name} lane {lane} returned {actual_bits:#010x}, expected {nearest_bits:#010x}, error {} ULP exceeds {} ULP",
            error / ulp,
            bound / ulp
        ));
    }
    Ok((error / ulp).ceil() as u32)
}

/// Contract-derived CPU native math bounds for off-center inputs:
/// - `DivF32`: IEEE-754 correctly rounded (0 ULP).
/// - `RsqrtF32`: `1.0f / sqrtf(x)` two IEEE-754 roundings (2 ULP).
/// - `Exp2F32`: `sv_exp2_f32` degree-6 minimax on `[-0.5, 0.5]` (contract bound 4 ULP).
pub(super) fn cpu_native_off_center_ulps(op: CpuScalarOp) -> f64 {
    match op {
        CpuScalarOp::DivF32 => 0.0,
        CpuScalarOp::RsqrtF32 => 2.0,
        CpuScalarOp::Exp2F32 => 4.0,
        _ => unreachable!("not a native arithmetic service"),
    }
}

pub(super) fn arithmetic_samples(service: CpuScalarOp) -> ([f32; 16], [u32; 16], f32) {
    use seismic_lang::reference_math::{ReferenceScalar::F32, evaluate};
    use CpuScalarOp::{StrictLowerF32, StrictUpperF32};
    // The interpreter executes full word recipes. Evaluate each distinct
    // probe input once outside the timed region, then verify every lane.
    let inputs = [
        f32::from_bits(0x7fc0_1234),
        f32::from_bits(7),
        -0.0,
        0.0,
        -104.,
        -12.,
        -1.,
        -0.5,
        0.25,
        0.5,
        1.,
        2.,
        3.25,
        8.,
        88.,
        90.,
    ];
    let divisor = if service == StrictLowerF32 {
        -DIVISOR
    } else {
        DIVISOR
    };
    let expected = inputs.map(|x| match service {
        StrictUpperF32 => (if x > divisor { divisor } else { x }).to_bits(),
        StrictLowerF32 => (if x < divisor { divisor } else { x }).to_bits(),
        _ => {
            let (recipe, arity) = arithmetic_recipe(service);
            let args = [F32(x.to_bits()), F32(divisor.to_bits())];
            evaluate(&recipe, &args[..arity])
                .expect("strict arithmetic recipe")
                .bits() as u32
        }
    });
    (inputs, expected, divisor)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_exact_centers_preserved_and_off_center_bounds_enforced() {
        for op in [CpuScalarOp::DivF32, CpuScalarOp::RsqrtF32, CpuScalarOp::Exp2F32] {
            // Exact centers remain exact binary32 values.
            for i in 0..32 {
                let (x_bits, y_bits) = native_words(op, i);
                let x = f32::from_bits(x_bits);
                let exact = match op {
                    CpuScalarOp::DivF32 => f64::from(x) / f64::from(DIVISOR),
                    CpuScalarOp::RsqrtF32 => f64::from(x).sqrt().recip(),
                    CpuScalarOp::Exp2F32 => f64::from(x).exp2(),
                    _ => unreachable!(),
                };
                assert_eq!((exact as f32).to_bits(), y_bits);
                assert_eq!(f64::from(f32::from_bits(y_bits)), exact);
            }
            // Off-center samples are genuinely non-exact in binary32 and enforce bounds.
            let samples = native_off_center_samples(op);
            let ulps = cpu_native_off_center_ulps(op);
            for (lane, (x, exact)) in samples.into_iter().enumerate() {
                let nearest = exact as f32;
                assert_ne!(f64::from(nearest), exact, "{op:?} lane {lane} x={x} should be off-center");
                assert!(verify_native_f64("test", lane, nearest.to_bits(), exact, 0.0, ulps).is_ok());
                let bad_bits = nearest.to_bits() + (ulps as u32) + 2;
                assert!(
                    verify_native_f64("test", lane, bad_bits, exact, 0.0, ulps).is_err(),
                    "{op:?} must reject out-of-bound deviation"
                );
            }
        }
    }
}
