use super::*;
use magnitude_kernels::entries::{
    embedding_rows, readout_features_rows, readout_head_rows, readout_project_rows, readout_selected_rows,
};

fn capped(sum: Sum, cap: Option<f32>, backend: BackendName) -> Sum {
    let Some(c) = cap.map(f64::from) else { return sum };
    let library = Library::of(backend);
    let z = sum.value;
    // tanh is 1-Lipschitz. Bound the division's perturbation to z
    // before evaluating the logistic expression, then its absolute
    // rounding error on [0,2] through subtraction and multiplication.
    let shifted = sum.error + library.divide * (z.abs() + sum.error);
    let exponential = library.exp + bound::gamma(1) * (1. + library.exp);
    let sigmoid = 2. * (exponential + library.divide) / (1. - exponential);
    let rounded = Float::F32.rounded_from_exact(sigmoid, 1.);
    let value = c * (z / c).tanh();
    Sum {
        value,
        error: Float::F32.rounded_from_exact(shifted + c * rounded, value),
    }
}

/// One normalized source drives all three consumers. Check the published
/// features separately so a shared prologue error cannot cancel in parity.
pub fn head(
    device: &Device,
    format: Option<Format>,
    (m, v, d): (usize, usize, usize),
    softcap: Option<f32>,
    scale: Option<f32>,
) {
    let w = Weight::new(device, format, &[v as u64, d as u64], 37);
    let h = pattern(m * d, 29, 1.);
    let gains = pattern(d, 17, 0.25).iter().map(|v| 1. + v).collect::<Vec<_>>();
    let indices = (0..m as u32).rev().collect::<Vec<_>>();
    let (x, dx) = normalized(device, &h, &gains, &indices);
    let hidden = f32_tensor(device, &[m as u64, 1, d as u64], &h);
    let norm = f32_tensor(device, &[d as u64], &gains);
    let rows = u32_tensor(device, &[m as u64], &indices);
    let (a, nw, ow) = (Element::bf16(), Element::f32(), w.tensor.element());
    let mut features = poison(device, DType::BF16, &[m as u64, d as u64]);
    let spec = readout_features_rows::Spec {
        a,
        nw,
        has_norm: true,
        precision: PrecisionContract::Exact,
    };
    device
        .prepare_kernel_with_regime::<readout_features_rows::Entry>(&spec, regime(m))
        .unwrap()
        .dispatch_in_place(&readout_features_rows::Args {
            hidden: &hidden,
            norm: Some(&norm),
            out_rows: CertifiedTensor::host(&rows),
            eps: EPSILON,
            out: &mut features,
        })
        .unwrap();
    let observed = read_bf16(&features);
    assert_within("features", &observed, &x, &dx);
    let weight_scale = scale.map(|s| f32_tensor(device, &[1], &[s]));
    let spec = readout_head_rows::Spec {
        a,
        nw,
        ow,
        has_norm: true,
        has_weight_scale: scale.is_some(),
        softcap: softcap.map(F32Bits::from_f32),
        precision: PrecisionContract::Exact,
    };
    let mut logits = poison(device, DType::F32, &[m as u64, v as u64]);
    let kernel = device
        .prepare_kernel_with_regime::<readout_head_rows::Entry>(&spec, regime(m))
        .unwrap();
    let pending = kernel
        .enqueue(&readout_head_rows::Args {
            hidden: &hidden,
            norm: Some(&norm),
            weight: &w.tensor,
            out_rows: CertifiedTensor::host(&rows),
            weight_scale: weight_scale.as_ref(),
            eps: EPSILON,
            out: &mut logits,
        }, &Default::default())
        .unwrap();
    check_exact(pending.selections()[0].prepared());
    pending.wait().unwrap();
    let expected = w
        .project(&x, &dx, 1, d, scale)
        .into_iter()
        .map(|s| capped(s, softcap, device.backend()))
        .collect::<Vec<_>>();
    check("head", &read_f32(&logits), &expected);
    let selected = [(v - 1) as u32, 0, (v / 2) as u32, 0, 1];
    if scale.is_none() {
        let selected_indices = u32_tensor(device, &[selected.len() as u64], &selected);
        let mut partial = poison(device, DType::F32, &[m as u64, selected.len() as u64]);
        device
            .prepare_kernel_with_regime::<readout_selected_rows::Entry>(
                &readout_selected_rows::Spec {
                    a,
                    nw,
                    ow,
                    has_norm: true,
                    softcap: softcap.map(F32Bits::from_f32),
                    precision: PrecisionContract::Exact,
                },
                regime(m),
            )
            .unwrap()
            .dispatch_in_place(&readout_selected_rows::Args {
                hidden: &hidden,
                norm: Some(&norm),
                weight: &w.tensor,
                out_rows: CertifiedTensor::host(&rows),
                selected: CertifiedTensor::host(&selected_indices),
                eps: EPSILON,
                out: &mut partial,
            })
            .unwrap();
        let oracle = expected
            .chunks_exact(v)
            .flat_map(|row| selected.map(|id| row[id as usize]))
            .collect::<Vec<_>>();
        check("selected", &read_f32(&partial), &oracle);
    }
    // The draft readout consumes materialized features. Its sparse form
    // resolves an independently permuted row of optional indices per token.
    let dense = w
        .project(&observed, &vec![0.; observed.len()], 1, d, scale)
        .into_iter()
        .map(|s| capped(s, softcap, device.backend()))
        .collect::<Vec<_>>();
    let mut full = Vec::new();
    for indexed in [false, true] {
        let s = if indexed { selected.len() + 1 } else { v };
        let ids = (0..m)
            .flat_map(|row| {
                selected
                    .map(|id| ((id as usize + row) % v) as i32)
                    .into_iter()
                    .chain([-1])
            })
            .collect::<Vec<_>>();
        let token_rows = indexed.then(|| i32_tensor(device, &[m as u64, s as u64], &ids));
        let mut out = poison(device, DType::F32, &[m as u64, s as u64]);
        device
            .prepare_kernel_with_regime::<readout_project_rows::Entry>(
                &readout_project_rows::Spec {
                    a,
                    ow,
                    has_token_rows: indexed,
                    has_weight_scale: scale.is_some(),
                    precision: PrecisionContract::Exact,
                },
                regime(m),
            )
            .unwrap()
            .dispatch_in_place(&readout_project_rows::Args {
                features: &features,
                weight: &w.tensor,
                token_rows: token_rows.as_ref().map(CertifiedTensor::host),
                weight_scale: weight_scale.as_ref(),
                softcap: softcap.unwrap_or(0.),
                logits: &mut out,
            })
            .unwrap();
        if indexed {
            for (i, (value, token)) in read_f32(&out).into_iter().zip(ids).enumerate() {
                let expected = if token < 0 {
                    f32::NEG_INFINITY
                } else {
                    full[i / s * v + token as usize]
                };
                assert_eq!(
                    value.to_bits(),
                    expected.to_bits(),
                    "draft row {} token {token}",
                    i / s
                );
            }
        } else {
            full = read_f32(&out);
            check("draft full", &full, &dense);
        }
    }
}

pub fn embedding(device: &Device, format: Option<Format>, layout: Layout) {
    let (v, d) = (40usize, 512usize);
    let table = if let Some(format) = format {
        let shape = [v as u64, d as u64];
        let raw = format.external(&mut Rng::new(911), &shape, 0.25);
        Weight::packed(device, format, layout, &shape, &raw)
    } else {
        Weight::new(device, None, &[v as u64, d as u64], 911)
    };
    for (mapped, m) in [(false, 9usize), (true, 1), (true, 3), (true, 64), (true, 513)] {
        let logical = if mapped { 130 } else { v };
        let selected = [7i32, 0, 39, 8, 1, 39, -1, 35, 2, 129, 42, 87, 123]
            .into_iter()
            .cycle()
            .take(m)
            .collect::<Vec<_>>();
        let tokens = i32_tensor(device, &[m as u64], &selected);
        let mapping = (0..logical)
            .map(|i| if i == 8 { -1 } else { (v - 1 - i % v) as i32 })
            .collect::<Vec<_>>();
        let directory = mapped.then(|| i32_tensor(device, &[logical as u64, 1], &mapping));
        for dtype in [DType::BF16, DType::F16, DType::F32] {
            let shape = [m as u64, d as u64];
            let mut embedded = poison(device, dtype, &shape);
            let mut widened = poison(device, DType::F32, &shape);
            let kernel = device
                .prepare_kernel::<embedding_rows::Entry>(&embedding_rows::Spec {
                    ew: table.tensor.element(),
                    a: element(dtype),
                    has_directory: mapped,
                    normalize: false,
                    precision: PrecisionContract::Exact,
                })
                .unwrap();
            let dims: &[(&str, u64)] = if mapped {
                &[("X", logical as u64)]
            } else {
                &[("X", v as u64), ("R", 0), ("F", 1)]
            };
            kernel
                .dispatch_with_dims(
                    &embedding_rows::Args {
                        table: &table.tensor,
                        tokens: CertifiedTensor::host(&tokens),
                        directory: directory.as_ref(),
                        scale: 1.,
                        eps: EPSILON,
                        embedded: &mut embedded,
                        widened: &mut widened,
                    },
                    &Default::default(),
                    dims,
                )
                .unwrap();
            let mut expected = Vec::new();
            for &token in &selected {
                let slot = if mapped && token >= 0 {
                    mapping[token as usize]
                } else {
                    token
                };
                if slot < 0 {
                    expected.extend(vec![0.; d]);
                } else {
                    expected.extend(table.values[slot as usize * d..][..d].iter().map(|&v| v as f32));
                }
            }
            let values = stored(dtype, &expected);
            assert_eq!(
                read_floats(dtype, &embedded),
                values,
                "embedding {format:?} {dtype:?}"
            );
            assert_eq!(read_f32(&widened), values, "widened {format:?} {dtype:?}");
        }
    }
}
