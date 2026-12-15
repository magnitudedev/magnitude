use super::*;
use magnitude_kernels::entries::{dense_expand, dense_output, project_rows};

pub fn project(
    device: &Device,
    source: &Tensor,
    weight: &Tensor,
    scale: Option<f32>,
    dtype: DType,
    m: usize,
    g: usize,
    n: usize,
    precision: PrecisionContract,
) -> Vec<f32> {
    let mut out = poison(device, dtype, &[m as u64, g as u64, n as u64]);
    let scale = scale.map(|s| f32_tensor(device, &[1], &[s]));
    let kernel = device
        .prepare_kernel_with_regime::<project_rows::Entry>(
            &project_rows::Spec {
                a: source.element(),
                w: weight.element(),
                y: out.element(),
                has_weight_scale: scale.is_some(),
                has_weight_bound: false,
                precision: precision.clone(),
            },
            regime(m),
        )
        .unwrap();
    let pending = kernel
        .enqueue(&project_rows::Args {
            source,
            weight,
            weight_scale: scale.as_ref(),
            weight_bound: None,
            out: &mut out,
        }, &Default::default())
        .unwrap();
    if precision == PrecisionContract::Exact {
        check_exact(pending.selections()[0].prepared());
    }
    if m == 1 && device.backend() == BackendName::Cuda && source.extents()[2] == 40960 {
        let launches = pending.selections()[0].prepared().lowered_kernels();
        assert_eq!(launches.len(), 1, "wide projection should issue once");
        assert_eq!(launches[0].dynamic_smem_bytes, 0);
    }
    pending.wait().unwrap();
    read_floats(dtype, &out)
}

pub fn grouped(
    device: &Device,
    format: Option<Format>,
    (m, g, n, k): (usize, usize, usize, usize),
    scale: Option<f32>,
    dtype: DType,
) {
    let x = stored(DType::BF16, &pattern(m * g * k, 127, 1.25));
    let weight = Weight::new(device, format, &[g as u64, n as u64, k as u64], 321);
    let source = bf16_tensor(device, &[m as u64, g as u64, k as u64], &x);
    let actual = project(
        device,
        &source,
        &weight.tensor,
        scale,
        dtype,
        m,
        g,
        n,
        PrecisionContract::Exact,
    );
    let model = weight
        .project(&x, &vec![0.; x.len()], g, k, scale)
        .into_iter()
        .map(|s| s.published(dtype))
        .collect::<Vec<_>>();
    check(
        &format!("project_rows {m}x{g}x{n}x{k} {format:?}"),
        &actual,
        &model,
    );
}

pub fn expand(
    device: &Device,
    hidden: &[f32],
    norm: &[f32],
    gate: &Weight,
    up: &Weight,
    indices: &[u32],
    scales: [Option<f32>; 2],
    limit: Option<f32>,
) -> Vec<f32> {
    let k = norm.len();
    let (m, o, f) = (hidden.len() / k, indices.len(), gate.values.len() / k);
    let [gs, us] = scales.map(|s| s.map(|v| f32_tensor(device, &[1], &[v])));
    let mut out = poison(device, DType::BF16, &[o as u64, f as u64]);
    let kernel = device
        .prepare_kernel_with_regime::<dense_expand::Entry>(
            &dense_expand::Spec {
                a: Element::bf16(),
                nw: Element::f32(),
                gw: gate.tensor.element(),
                uw: up.tensor.element(),
                act: dense_expand::GluActivation::Silu,
                glu_limit: limit.map(F32Bits::from_f32),
                gate_cap: None,
                up_cap: None,
                precision: PrecisionContract::Exact,
                has_norm: true,
                has_gate_scale: gs.is_some(),
                has_up_scale: us.is_some(),
                has_gate_bound: false,
                has_up_bound: false,
            },
            regime(m),
        )
        .unwrap();
    let pending = kernel
        .enqueue(&dense_expand::Args {
            residual: &f32_tensor(device, &[m as u64, k as u64], hidden),
            norm: Some(&f32_tensor(device, &[k as u64], norm)),
            gate_weight: &gate.tensor,
            up_weight: &up.tensor,
            out_rows: CertifiedTensor::host(&u32_tensor(device, &[o as u64], indices)),
            gate_scale: gs.as_ref(),
            up_scale: us.as_ref(),
            gate_bound: None,
            up_bound: None,
            eps: EPSILON,
            out: &mut out,
        }, &Default::default())
        .unwrap();
    check_exact(pending.selections()[0].prepared());
    pending.wait().unwrap();
    let (x, dx) = normalized(device, hidden, norm, indices);
    let g = gate.project(&x, &dx, 1, k, scales[0]);
    let u = up.project(&x, &dx, 1, k, scales[1]);
    let library = Library::of(device.backend());
    let expected = g
        .into_iter()
        .zip(u)
        .map(|(g, u)| {
            let (gv, uv) = match limit {
                Some(l) => (g.value.min(l.into()), u.value.clamp(-f64::from(l), l.into())),
                None => (g.value, u.value),
            };
            let dg = Float::Bf16.rounded_from_exact(g.error, g.value);
            let du = Float::Bf16.rounded_from_exact(u.error, u.value);
            let act = bound::silu_f64(gv);
            let da = bound::SILU_SLOPE * dg;
            let da = da + bound::silu_evaluation(&library) * (act.abs() + da);
            let error = da * (uv.abs() + du) + act.abs() * du;
            let value = act * uv;
            Sum {
                value,
                error: Float::F32.rounded_from_exact(error, value),
            }
            .published(DType::BF16)
        })
        .collect::<Vec<_>>();
    let actual = read_bf16(&out);
    check("dense_expand", &actual, &expected);
    actual
}

pub fn down(device: &Device, format: Option<Format>, m: usize, h: usize, f: usize, scale: Option<f32>) {
    let product = stored(DType::BF16, &pattern(m * f, 11, 1.2));
    let residual = pattern((m + 2) * h, 13, 1.);
    let indices = (0..m).map(|i| (m + 1 - i) as u32).collect::<Vec<_>>();
    let weight = Weight::new(device, format, &[h as u64, f as u64], 101);
    let mut out = poison(device, DType::F32, &[m as u64, 1, h as u64]);
    let down_scale = scale.map(|v| f32_tensor(device, &[1], &[v]));
    let kernel = device
        .prepare_kernel_with_regime::<dense_output::Entry>(
            &dense_output::Spec {
                a: Element::bf16(),
                dw: weight.tensor.element(),
                has_inject: false,
                has_down_scale: scale.is_some(),
                has_down_bound: false,
                precision: PrecisionContract::Exact,
            },
            regime(m + 2),
        )
        .unwrap();
    let pending = kernel
        .enqueue_with_dims(
            &dense_output::Args {
                residual: &f32_tensor(device, &[(m + 2) as u64, 1, h as u64], &residual),
                inject: None,
                product: &bf16_tensor(device, &[m as u64, f as u64], &product),
                down_weight: &weight.tensor,
                out_rows: CertifiedTensor::host(&u32_tensor(device, &[m as u64], &indices)),
                down_scale: down_scale.as_ref(),
                down_bound: None,
                out: &mut out,
            },
            &Default::default(),
            &[("IN", 0)],
        )
        .unwrap();
    check_exact(pending.selections()[0].prepared());
    pending.wait().unwrap();
    let expected = weight
        .project(&product, &vec![0.; m * f], 1, f, scale)
        .into_iter()
        .enumerate()
        .map(|(i, sum)| {
            sum.published(DType::BF16)
                .residual(residual[indices[i / h] as usize * h + i % h])
        })
        .collect::<Vec<_>>();
    check(
        &format!("dense_output {m}x{h}x{f} {format:?}"),
        &read_f32(&out),
        &expected,
    );
}

pub fn expansion(
    device: &Device,
    formats: [Option<Format>; 2],
    (m, h, f): (usize, usize, usize),
    scales: [Option<f32>; 2],
    limit: Option<f32>,
) {
    let shape = [f as u64, h as u64];
    let gate = Weight::new(device, formats[0], &shape, 17);
    let up = Weight::new(device, formats[1], &shape, 29);
    let residual = pattern((m + 2) * h, 97, 1.5);
    let norm = pattern(h, 13, 0.5).iter().map(|v| 1. + v).collect::<Vec<_>>();
    let rows = (0..m as u32).map(|i| m as u32 + 1 - i).collect::<Vec<_>>();
    expand(device, &residual, &norm, &gate, &up, &rows, scales, limit);
}
