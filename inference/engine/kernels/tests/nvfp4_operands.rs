//! The NVFP4 operand recipe (docs/precision.md, "NVFP4 operands"): the
//! portable `operand_rows`, whose quotients round in F32, against a host
//! reference that rounds each exact quotient by search over every value of
//! the two codes, and the registry's recipe of each representation.

use seismic_lang::program::{monomorphize_entry, StagedBindings};
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::{precision::PrecisionContract, registry, source};
use seismic_loop_ir::compute::{interp::eval_computation, lift::lift_monomorphized_entry};
use seismic_loop_ir::{InterpArg, InterpTensor, RegionParam};

/// Every E2M1 magnitude, by code.
const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Every finite UE4M3 value, by code (exponent bias 7, three mantissa bits).
fn ue4m3_values() -> Vec<f32> {
    (0u32..127)
        .map(|code| {
            let (exponent, mantissa) = (code >> 3, code & 7);
            if exponent == 0 {
                mantissa as f32 * 2f32.powi(-9)
            } else {
                (1.0 + mantissa as f32 / 8.0) * 2f32.powi(exponent as i32 - 7)
            }
        })
        .collect()
}

/// The quotient `n / d` rounded to the nearest of `values` (ascending, by
/// code), ties to the even code; beyond the largest, the largest. F64 holds
/// every quotient of two F32 values closely enough that a distance tie is
/// exact: a midpoint of either grid has at most five significant bits.
fn nearest_even(values: &[f32], n: f32, d: f32) -> f32 {
    let v = f64::from(n) / f64::from(d);
    let mut best = 0;
    for (code, value) in values.iter().enumerate() {
        let distance = (f64::from(*value) - v).abs();
        let held = (f64::from(values[best]) - v).abs();
        if distance < held || (distance == held && code % 2 == 0) {
            best = code;
        }
    }
    values[best]
}

/// The recipe of one row, by search. The row is its global scale's group: a
/// NaN or ±Inf in it makes that scale NaN, so every operand of the row NaN.
fn reference_row(row: &[f32]) -> Vec<f32> {
    if row.iter().any(|value| !value.is_finite()) {
        return vec![f32::NAN; row.len()];
    }
    let scales = ue4m3_values();
    let amax = row.iter().fold(0f32, |held, value| held.max(value.abs()));
    let mut g = 2f32.powi(-126);
    while 2688.0 * g < amax {
        g *= 2.0;
    }
    row.chunks(16)
        .flat_map(|block| {
            let block_max = block.iter().fold(0f32, |held, value| held.max(value.abs()));
            let d = g * nearest_even(&scales, block_max, 6.0 * g);
            block
                .iter()
                .map(move |value| {
                    let m = if d == 0.0 {
                        6.0
                    } else {
                        nearest_even(&E2M1, value.abs(), d)
                    };
                    m.copysign(*value) * d
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

/// `operand_rows` over `rows` with recipe `recipe`, in F32.
fn portable(rows: &[Vec<f32>], recipe: i32) -> Vec<Vec<f32>> {
    let module = source::check_program(source::SourceSet::std_kernels()).unwrap();
    let f32_repr = registry::representation("f32").unwrap();
    let bindings = StagedBindings {
        reprs: [("T".into(), f32_repr), ("V".into(), f32_repr)].into(),
        ..Default::default()
    };
    let entry = monomorphize_entry(
        &module.program,
        "operand_rows",
        bindings,
        PrecisionContract::Exact,
    )
    .unwrap();
    let lifted = lift_monomorphized_entry(&entry).unwrap();
    let width = rows[0].len();
    let shape = vec![rows.len(), width];
    let values = rows.iter().flatten().copied().collect::<Vec<_>>();
    let args = [
        InterpArg::Scalar(ReferenceScalar::I32(i32::try_from(rows.len()).unwrap())),
        InterpArg::Scalar(ReferenceScalar::I32(i32::try_from(width).unwrap())),
        InterpArg::Tensor(InterpTensor::from_f32(shape.clone(), &values)),
        InterpArg::Scalar(ReferenceScalar::I32(recipe)),
        InterpArg::Tensor(InterpTensor::zeros(f32_repr, shape)),
    ];
    let RegionParam::Tensor(output) = lifted.program.params.last().unwrap() else {
        panic!("operand_rows must write its last tensor");
    };
    let evaluated = eval_computation(&lifted.program, &args);
    evaluated.tensors[output]
        .data
        .chunks_exact(width)
        .map(|row| {
            row.iter()
                .map(|x| f32::from_bits(x.bits() as u32))
                .collect()
        })
        .collect()
}

/// Rows across binades, signs, ties, quotients beside ties and an all-zero
/// block, with a trailing partial block.
fn rows() -> Vec<Vec<f32>> {
    let mut state = 0x9e37_79b9u32;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    let width = 16 * 5 + 7;
    (0..7)
        .map(|row| {
            (0..width)
                .map(|k| {
                    let unit = next() as f32 / u32::MAX as f32 * 2.0 - 1.0;
                    let binade = 2f32.powi((next() % 24) as i32 - 12 + 6 * row);
                    match k / 16 {
                        2 => 0.0,
                        // Exact ties of the E2M1 grid under the block's scale.
                        3 if row == 0 => [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0][k % 8],
                        // One ulp beside ties of the E2M1 grid under a
                        // block scale of exactly 3 (amax 18 - ulp: g is
                        // 2^-7 and s 384), where the F32 quotient is
                        // nearest the tie.
                        _ if row == 6 => {
                            let tie = [0.25f32, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0][k % 8] * 3.0;
                            f32::from_bits(if k % 2 == 0 {
                                tie.to_bits() + 1
                            } else {
                                tie.to_bits() - 1
                            })
                        }
                        _ => unit * binade,
                    }
                })
                .collect()
        })
        .collect()
}

/// Asserts `operand_rows` gives `rows` the recipe's operands: bit for bit,
/// and NaN where the recipe's is.
fn assert_recipe(rows: &[Vec<f32>]) {
    let quantized = portable(rows, 1);
    for (row, (input, output)) in rows.iter().zip(&quantized).enumerate() {
        let expected = reference_row(input);
        for (k, (got, want)) in output.iter().zip(&expected).enumerate() {
            assert!(
                if want.is_nan() {
                    got.is_nan()
                } else {
                    got.to_bits() == want.to_bits()
                },
                "row {row} column {k}: x {} gave {got}, the recipe {want}",
                input[k]
            );
        }
    }
}

#[test]
fn nvfp4_operand_rows_round_by_the_recipe() {
    assert_recipe(&rows());
}

/// A NaN or ±Inf anywhere in a row (among values, or alone among zeros)
/// makes every operand of its row NaN, and only of its row.
#[test]
fn non_finite_values_make_their_row_nan() {
    let finite = rows();
    let mut rows = vec![finite[1].clone()];
    for (at, non_finite) in [(3, f32::NAN), (40, f32::INFINITY), (86, f32::NEG_INFINITY)] {
        let mut alone = vec![0.0f32; finite[0].len()];
        let mut among = finite[0].clone();
        among[at] = non_finite;
        rows.push(among);
        alone[at] = non_finite;
        rows.push(alone);
    }
    rows.push(finite[2].clone());
    assert_recipe(&rows);
    let quantized = portable(&rows, 1);
    assert!(quantized[1..rows.len() - 1]
        .iter()
        .all(|row| row.iter().all(|value| value.is_nan())));
}

#[test]
fn rounded_operand_rows_are_the_rows() {
    let rows = rows();
    assert_eq!(portable(&rows, 0), rows);
}

/// Independent reference for NVFP4 four-over-six MAE (recipe 2): uses
/// `E4M3_MAX_FOUROVERSIX = 256` (`6 * 256 = 1536`) for global scale `g` so
/// even on the peak block `amax_blk / (4 * g) <= 384 <= 448` never saturates UE4M3.
fn reference_fouroversix_mae_row(row: &[f32]) -> Vec<f32> {
    if row.iter().any(|value| !value.is_finite()) {
        return vec![f32::NAN; row.len()];
    }
    let scales = ue4m3_values();
    let amax = row.iter().fold(0f32, |held, value| held.max(value.abs()));
    let mut g = 2f32.powi(-126);
    while 1536.0 * g < amax {
        g *= 2.0;
    }
    row.chunks(16)
        .flat_map(|block| {
            let block_max = block.iter().fold(0f32, |held, value| held.max(value.abs()));
            let d6 = g * nearest_even(&scales, block_max, 6.0 * g);
            let d4 = g * nearest_even(&scales, block_max, 4.0 * g);
            let eval = |d: f32| -> (Vec<f32>, f32) {
                let mut mae = 0.0f32;
                let vals = block
                    .iter()
                    .map(|&value| {
                        let q = if d == 0.0 {
                            0.0
                        } else {
                            nearest_even(&E2M1, value.abs(), d).copysign(value) * d
                        };
                        mae += (q - value).abs();
                        q
                    })
                    .collect();
                (vals, mae)
            };
            let (q6, mae6) = eval(d6);
            let (q4, mae4) = eval(d4);
            if mae4 < mae6 {
                q4
            } else {
                q6
            }
        })
        .collect()
}

/// Independent reference for OCP MXFP8 (recipe 3).
fn reference_mxfp8_row(row: &[f32]) -> Vec<f32> {
    let magnitudes = ue4m3_values();
    row.chunks(32)
        .flat_map(|block| {
            if block.iter().any(|value| !value.is_finite()) {
                return vec![f32::NAN; block.len()];
            }
            let block_max = block.iter().fold(0f32, |held, value| held.max(value.abs()));
            if block_max == 0.0 {
                return vec![0.0; block.len()];
            }
            let mut s = 2f32.powi(-126);
            while 448.0 * s < block_max && s < 2f32.powi(127) {
                s *= 2.0;
            }
            block
                .iter()
                .map(|&value| {
                    let m = nearest_even(&magnitudes, value.abs(), s);
                    if value < 0.0 {
                        -m * s
                    } else {
                        m * s
                    }
                })
                .collect()
        })
        .collect()
}

#[test]
fn nvfp4_fouroversix_mae_and_mxfp8_operand_rows_match_reference_and_cpu() {
    let mut test_rows = rows();
    let width = test_rows[0].len();
    // Explicit tie fixture: 15 values at 1.25 + 1 outlier at 6.0.
    // Under s_6 = 1.0 (d6 = 1.0): 1.25 rounds to 1.0 (err 0.25) and 6.0 -> 6.0 (err 0), MAE(6) = 3.75.
    // Under s_4 = 1.5 (d4 = 1.5): 1.25 rounds to 1.5 (err 0.25) and 6.0 -> 6.0 (err 0), MAE(4) = 3.75.
    // Ties MUST keep scale-6 (d = 1.0 -> 1.25 quantizes to 1.0, NOT 1.5).
    let mut tie_row = vec![1.25f32; width];
    tie_row[0] = 6.0;
    let tie_idx = test_rows.len();
    test_rows.push(tie_row);

    // Explicit scale-4 win fixture: 15 values at 2.25 + 1 outlier at 6.0.
    // Under s_6 = 1.0 (d6 = 1.0): 2.25 rounds to 2.0 (err 0.25) and 6.0 -> 6.0 (err 0), MAE(6) = 3.75.
    // Under s_4 = 1.5 (d4 = 1.5): 2.25 = 1.5 * 1.5 (err 0.0) and 6.0 = 4.0 * 1.5 (err 0.0), MAE(4) = 0.0.
    // Scale-4 MUST win (2.25 quantizes exactly to 2.25, NOT 2.0).
    let mut scale4_win_row = vec![2.25f32; width];
    scale4_win_row[0] = 6.0;
    let scale4_idx = test_rows.len();
    test_rows.push(scale4_win_row);

    for (recipe, reference, enum_recipe) in [
        (
            2,
            reference_fouroversix_mae_row as fn(&[f32]) -> Vec<f32>,
            registry::OperandRecipe::Nvfp4FourOverSixMae,
        ),
        (
            3,
            reference_mxfp8_row as fn(&[f32]) -> Vec<f32>,
            registry::OperandRecipe::Mxfp8Rows,
        ),
    ] {
        let got_portable = portable(&test_rows, recipe);
        if recipe == 2 {
            // Verify tie keeps scale-6 (1.25 -> 1.0) and scale-4 win picks scale-4 (2.25 -> 2.25).
            assert_eq!(got_portable[tie_idx][1], 1.0, "tie must keep scale-6");
            assert_eq!(
                got_portable[scale4_idx][1], 2.25,
                "scale-4 must win on 2.25 + 6.0"
            );
        }
        for (row_idx, (input, output)) in test_rows.iter().zip(&got_portable).enumerate() {
            let expected = reference(input);
            let mut cpu = input.clone();
            seismic::cpu::quant::nvfp4::apply_recipe(enum_recipe, &mut cpu);
            for (k, ((got, want), cpu_val)) in output.iter().zip(&expected).zip(&cpu).enumerate() {
                assert!(
                    if want.is_nan() {
                        got.is_nan() && cpu_val.is_nan()
                    } else {
                        got.to_bits() == want.to_bits() && cpu_val.to_bits() == want.to_bits()
                    },
                    "recipe {recipe} row {row_idx} col {k}: x={} portable={got} cpu={cpu_val} ref={want}",
                    input[k]
                );
            }
        }
    }
}

/// Recipe 2 (`Nvfp4FourOverSixMae`) uses `6 * 256 = 1536` (`E4M3_MAX_FOUROVERSIX = 256`)
/// for its power-of-two global scale `g` so that even on a peak block (`amax_blk == row_amax`),
/// the scale-4 candidate `amax_blk / (4 * g) <= 384 <= 448` never saturates UE4M3, while
/// recipe 1 (`Nvfp4Rows`) remains untouched at `6 * 448 = 2688`.
#[test]
fn fouroversix_global_scale_1536_avoids_scale4_saturation() {
    // Block 0: [15 x 768.0, 2048.0] (peak block, row_amax = 2048.0).
    // Block 1: [15 x 2.25, 6.0] (lower-amplitude block on the same row).
    //
    // Under 1536 (recipe 2): 1536 * 1 < 2048 <= 1536 * 2 => g = 2.0.
    //   Block 0: s4 = ue4m3(2048 / (4 * 2)) = 256 <= 448 (no UE4M3 saturation), d4 = 512.0.
    //     768 / 512 = 1.5 (exact), 2048 / 512 = 4.0 (exact) => MAE(4) = 0 < MAE(6) = 1024.
    //   Block 1: s4 = ue4m3(6 / (4 * 2)) = 0.75, d4 = 1.5 => 2.25 and 6.0 exact.
    //
    // Under 2688 (recipe 1): 2688 * 0.5 < 2048 <= 2688 * 1 => g = 1.0 (unchanged).
    //   Block 0: s6 = ue4m3(2048 / 6) = 352, d6 = 352 => 768 -> 704, 2048 -> 2112.
    let mut row = Vec::with_capacity(32);
    row.extend(std::iter::repeat_n(768.0f32, 15));
    row.push(2048.0);
    row.extend(std::iter::repeat_n(2.25f32, 15));
    row.push(6.0);

    let rows_in = vec![row.clone()];
    let got_r2 = portable(&rows_in, 2).pop().unwrap();
    let ref_r2 = reference_fouroversix_mae_row(&row);
    let mut cpu_r2 = row.clone();
    seismic::cpu::quant::nvfp4::apply_recipe(
        registry::OperandRecipe::Nvfp4FourOverSixMae,
        &mut cpu_r2,
    );

    // Peak block must reconstruct bit-for-bit exactly (proving g = 2.0 and no scale-4 saturation).
    for k in 0..15 {
        assert_eq!(
            got_r2[k], 768.0,
            "block 0 col {k} must stay exact under g=2.0, d4=512"
        );
    }
    assert_eq!(
        got_r2[15], 2048.0,
        "block 0 peak must stay exact under g=2.0, d4=512"
    );
    assert_eq!(got_r2, ref_r2);
    assert_eq!(cpu_r2, ref_r2);

    // Recipe 1 must remain untouched at 2688 (g = 1.0, d6 = 352.0 => 768 -> 704, 2048 -> 2112).
    let got_r1 = portable(&rows_in, 1).pop().unwrap();
    let ref_r1 = reference_row(&row);
    let mut cpu_r1 = row.clone();
    seismic::cpu::quant::nvfp4::apply_recipe(registry::OperandRecipe::Nvfp4Rows, &mut cpu_r1);
    assert_eq!(
        got_r1[0], 704.0,
        "recipe 1 must still use 2688 (g=1.0, d6=352)"
    );
    assert_eq!(
        got_r1[15], 2112.0,
        "recipe 1 must still use 2688 (g=1.0, d6=352)"
    );
    assert_eq!(got_r1, ref_r1);
    assert_eq!(cpu_r1, ref_r1);
}

/// Only NVFP4 weights take NVFP4 operands, and only MXFP8 weights take MXFP8 operands.
#[test]
fn only_nvfp4_weights_take_nvfp4_operands() {
    for info in registry::representations() {
        let nvfp4 =
            info.representation == "nvfp4g16" || info.representation == "nvfp4_e2m1_block16";
        let mxfp8 = info.representation == "mxfp8g32";
        if matches!(
            info.operands,
            registry::OperandRecipe::Nvfp4Rows | registry::OperandRecipe::Nvfp4FourOverSixMae
        ) {
            assert!(nvfp4, "{}", info.name);
        }
        if info.operands == registry::OperandRecipe::Mxfp8Rows {
            assert!(mxfp8, "{}", info.name);
        }
        let recipes = registry::representations()
            .iter()
            .filter(|other| {
                other.representation == info.representation && other.layout == info.layout
            })
            .map(|other| other.operands)
            .collect::<Vec<_>>();
        let expected: &[_] = if nvfp4 {
            &[
                registry::OperandRecipe::Rounded,
                registry::OperandRecipe::Nvfp4Rows,
                registry::OperandRecipe::Nvfp4FourOverSixMae,
            ]
        } else if mxfp8 {
            &[
                registry::OperandRecipe::Rounded,
                registry::OperandRecipe::Mxfp8Rows,
            ]
        } else {
            &[registry::OperandRecipe::Rounded]
        };
        assert_eq!(recipes, expected, "{}", info.name);
    }
}
