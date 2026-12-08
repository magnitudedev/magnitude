//! The dynamic operand recipes as the kernel tests' host references take them
//! (docs/precision.md, "NVFP4 operands" and "MXFP8 operands"; `nvfp4_operands.rs`
//! checks the portable bodies against independent searches).

use seismic::OperandRecipe;

fn e2m1(v: f32) -> f32 {
    let a = v.abs();
    let m: f32 = match a {
        a if a <= 0.25 => 0.0,
        a if a < 0.75 => 0.5,
        a if a <= 1.25 => 1.0,
        a if a < 1.75 => 1.5,
        a if a <= 2.5 => 2.0,
        a if a < 3.5 => 3.0,
        a if a <= 5.0 => 4.0,
        a if a > 5.0 => 6.0,
        _ => a,
    };
    if v < 0.0 { -m } else { m }
}

fn ue4m3(v: f32) -> f32 {
    let exponent = ((v.to_bits() >> 23) & 255).max(121);
    let quantum = f32::from_bits((exponent - 3) << 23);
    ((v / quantum).round_ties_even() * quantum).min(448.0)
}

fn e4m3(v: f32) -> f32 {
    if v.is_nan() {
        return v;
    }
    let a = v.abs();
    let m = if a >= 448.0 { 448.0 } else { ue4m3(a) };
    if v < 0.0 { -m } else { m }
}

fn largest_abs(values: &[f32]) -> f32 {
    values.iter().fold(0.0f32, |held, v| {
        let a = v.abs();
        if held.is_nan() || a.is_nan() {
            f32::NAN
        } else {
            held.max(a)
        }
    })
}

fn nvfp4_global_for(amax: f32, max_range: f32) -> f32 {
    if amax.is_finite() {
        let bits = (amax / max_range).to_bits();
        f32::from_bits(((bits >> 23) + u32::from(bits & 0x7f_ffff != 0)).clamp(1, 254) << 23)
    } else {
        f32::NAN
    }
}

/// Rows of `k` as NVFP4 operands: per row the least power of two g at or
/// above amax / 2688; per 16 values the UE4M3 scale s of amax / (6 g); each
/// value g s E2M1(x / (g s)), every step rounded to nearest even.
pub fn nvfp4_rows(x: &[f32], k: usize) -> Vec<f32> {
    x.chunks(k)
        .flat_map(|row| {
            let g = nvfp4_global_for(largest_abs(row), 2688.0);
            row.chunks(16).flat_map(move |block| {
                let maximum = block.iter().fold(0f32, |held, v| held.max(v.abs()));
                let d = g * ue4m3(maximum / (6.0 * g));
                block
                    .iter()
                    .map(move |v| if d == 0.0 { 0.0 } else { e2m1(v / d) * d })
            })
        })
        .collect()
}

/// Rows of `k` as NVFP4 four-over-six MAE operands: per row g at or above
/// amax / 1536; per 16 values choosing between amax / (6 g) and amax / (4 g)
/// by strictly lower MAE (ties keep amax / (6 g)).
#[allow(dead_code)]
pub fn nvfp4_fouroversix_mae_rows(x: &[f32], k: usize) -> Vec<f32> {
    x.chunks(k)
        .flat_map(|row| {
            let g = nvfp4_global_for(largest_abs(row), 1536.0);
            row.chunks(16).flat_map(move |block| {
                let maximum = block.iter().fold(0f32, |held, v| held.max(v.abs()));
                let d6 = g * ue4m3(maximum / (6.0 * g));
                let d4 = g * ue4m3(maximum / (4.0 * g));
                let mut mae6 = 0.0f32;
                let mut mae4 = 0.0f32;
                for &v in block {
                    let q6 = if d6 == 0.0 { 0.0 } else { e2m1(v / d6) * d6 };
                    let q4 = if d4 == 0.0 { 0.0 } else { e2m1(v / d4) * d4 };
                    mae6 += (q6 - v).abs();
                    mae4 += (q4 - v).abs();
                }
                let d = if mae4 < mae6 { d4 } else { d6 };
                block
                    .iter()
                    .map(move |v| if d == 0.0 { 0.0 } else { e2m1(v / d) * d })
            })
        })
        .collect()
}

fn mxfp8_scale(amax: f32) -> f32 {
    if amax.to_bits() == 0 {
        0.0
    } else if !amax.is_finite() {
        f32::NAN
    } else {
        let bits = (amax / 448.0).to_bits();
        let exponent = ((bits >> 23) + u32::from(bits & 0x7f_ffff != 0)).clamp(1, 254);
        f32::from_bits(exponent << 23)
    }
}

/// Rows of `k` as OCP MXFP8 operands: per 32-value block, UE8M0 power-of-two
/// scale s = 2^ceil(log2(amax / 448)) clamped to normal F32 binades, E4M3FN
/// nearest-to-even.
#[allow(dead_code)]
pub fn mxfp8_rows(x: &[f32], k: usize) -> Vec<f32> {
    x.chunks(k)
        .flat_map(|row| {
            row.chunks(32).flat_map(|block| {
                let s = mxfp8_scale(largest_abs(block));
                block
                    .iter()
                    .map(move |v| if s == 0.0 { 0.0 } else { e4m3(v / s) * s })
            })
        })
        .collect()
}

/// `x` (rows of `k`) as a product over weights of `recipe` takes it.
#[allow(dead_code)]
pub fn recipe_rows(x: &[f32], k: usize, recipe: OperandRecipe) -> Vec<f32> {
    match recipe {
        OperandRecipe::Rounded => x.to_vec(),
        OperandRecipe::Nvfp4Rows => nvfp4_rows(x, k),
        OperandRecipe::Nvfp4FourOverSixMae => nvfp4_fouroversix_mae_rows(x, k),
        OperandRecipe::Mxfp8Rows => mxfp8_rows(x, k),
    }
}

/// `recipe_rows(x, k, recipe)` together with exact per-element output slack
/// propagated through the discontinuous step quantizers when input elements
/// may vary by `±slack[i]` (e.g. a 1-ULP `rms_row` rounding flip straddling an
/// E4M3 / E2M1 quantization boundary or block scale binade). Blocks with zero
/// input slack and invariant scale receive zero output slack.
#[allow(dead_code)]
pub fn recipe_rows_with_slack(
    x: &[f32],
    slack: &[f64],
    k: usize,
    recipe: OperandRecipe,
) -> (Vec<f32>, Vec<f64>) {
    assert_eq!(x.len(), slack.len());
    let q = recipe_rows(x, k, recipe);
    let mut out_slack = match recipe {
        OperandRecipe::Rounded => return (q, slack.to_vec()),
        _ => vec![0.0f64; x.len()],
    };
    let abs_bounds = |vals: &[f32], sl: &[f64]| -> (f32, f32) {
        let mut lo = 0.0f32;
        let mut hi = 0.0f32;
        for (&v, &s) in vals.iter().zip(sl) {
            let a = f64::from(v.abs());
            lo = lo.max((a - s).max(0.0) as f32);
            hi = hi.max((a + s) as f32);
        }
        (lo, hi)
    };
    match recipe {
        OperandRecipe::Rounded => unreachable!(),
        OperandRecipe::Mxfp8Rows => {
            for (((row_x, row_s), row_q), row_out) in x
                .chunks(k)
                .zip(slack.chunks(k))
                .zip(q.chunks(k))
                .zip(out_slack.chunks_mut(k))
            {
                for (((bx, bs), bq), bout) in row_x
                    .chunks(32)
                    .zip(row_s.chunks(32))
                    .zip(row_q.chunks(32))
                    .zip(row_out.chunks_mut(32))
                {
                    if bs.iter().all(|&s| s == 0.0) {
                        continue;
                    }
                    let (amax_lo, amax_hi) = abs_bounds(bx, bs);
                    let scales = [mxfp8_scale(amax_lo), mxfp8_scale(amax_hi)];
                    for (((&v, &sl), &qv), out) in
                        bx.iter().zip(bs).zip(bq).zip(bout.iter_mut())
                    {
                        let v_lo = (f64::from(v) - sl) as f32;
                        let v_hi = (f64::from(v) + sl) as f32;
                        let mut diff = 0.0f64;
                        for &s in &scales {
                            for &cv in &[v_lo, v_hi] {
                                let cq = if s == 0.0 { 0.0 } else { e4m3(cv / s) * s };
                                diff = diff.max((f64::from(cq) - f64::from(qv)).abs());
                            }
                        }
                        *out = diff;
                    }
                }
            }
        }
        OperandRecipe::Nvfp4Rows | OperandRecipe::Nvfp4FourOverSixMae => {
            let max_range = if recipe == OperandRecipe::Nvfp4FourOverSixMae {
                1536.0
            } else {
                2688.0
            };
            let four_over_six = recipe == OperandRecipe::Nvfp4FourOverSixMae;
            for (((row_x, row_s), row_q), row_out) in x
                .chunks(k)
                .zip(slack.chunks(k))
                .zip(q.chunks(k))
                .zip(out_slack.chunks_mut(k))
            {
                if row_s.iter().all(|&s| s == 0.0) {
                    continue;
                }
                let (rmax_lo, rmax_hi) = abs_bounds(row_x, row_s);
                let gs = [
                    nvfp4_global_for(rmax_lo, max_range),
                    nvfp4_global_for(rmax_hi, max_range),
                ];
                let g_fixed = gs[0].to_bits() == gs[1].to_bits();
                for (((bx, bs), bq), bout) in row_x
                    .chunks(16)
                    .zip(row_s.chunks(16))
                    .zip(row_q.chunks(16))
                    .zip(row_out.chunks_mut(16))
                {
                    if g_fixed && bs.iter().all(|&s| s == 0.0) {
                        continue;
                    }
                    let (bmax_lo, bmax_hi) = abs_bounds(bx, bs);
                    let mut ds = [0.0f32; 8];
                    let mut n_d = 0usize;
                    for &g in &gs {
                        ds[n_d] = g * ue4m3(bmax_lo / (6.0 * g));
                        n_d += 1;
                        ds[n_d] = g * ue4m3(bmax_hi / (6.0 * g));
                        n_d += 1;
                        if four_over_six {
                            ds[n_d] = g * ue4m3(bmax_lo / (4.0 * g));
                            n_d += 1;
                            ds[n_d] = g * ue4m3(bmax_hi / (4.0 * g));
                            n_d += 1;
                        }
                    }
                    for (((&v, &sl), &qv), out) in
                        bx.iter().zip(bs).zip(bq).zip(bout.iter_mut())
                    {
                        let v_lo = (f64::from(v) - sl) as f32;
                        let v_hi = (f64::from(v) + sl) as f32;
                        let mut diff = 0.0f64;
                        for &d in &ds[..n_d] {
                            for &cv in &[v_lo, v_hi] {
                                let cq = if d == 0.0 { 0.0 } else { e2m1(cv / d) * d };
                                diff = diff.max((f64::from(cq) - f64::from(qv)).abs());
                            }
                        }
                        *out = diff;
                    }
                }
            }
        }
    }
    (q, out_slack)
}

/// `x` (rows of `k`) as a product over weights of operand recipe `nvfp4`
/// takes it.
#[allow(dead_code)]
pub fn operand_rows(x: &[f32], k: usize, nvfp4: bool) -> Vec<f32> {
    if nvfp4 { nvfp4_rows(x, k) } else { x.to_vec() }
}
