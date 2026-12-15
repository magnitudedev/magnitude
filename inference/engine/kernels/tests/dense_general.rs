//! Dense, up-only, convolution, and per-layer gates. The same independent
//! f64 bounds apply to the checked interpreter and to emitted kernels.
#[path = "common/evaluate.rs"]
mod evaluate;
mod projections;
use magnitude_kernels::entries::{dense_up, per_layer_gate, project_rows, short_conv_project};
use projections::bound::gamma;
use projections::*;
use seismic_lang::registry;
const ROW_CLASSES: [usize; 6] = [1, 3, 5, 12, 40, 80];

fn bf16s(values: Vec<f32>) -> Vec<f32> {
    values.into_iter().map(registry::bf16_round).collect()
}

fn devices() -> Vec<seismic::Device> {
    use seismic::BackendName::{Cpu, Cuda, Metal, Vulkan};
    seismic_native_tests::first_and_cpu(&[Cuda, Metal], &[Cuda, Metal, Vulkan, Cpu])
}

/// Rows [M, K] through weight rows [N, K]: per output, the F64 projection
/// and its products as the bound reads them, over `envelope`, a bound on
/// each activation's magnitude as the native may hold it (threads over
/// rows).
fn project(x: &[f32], envelope: &[f64], weight: &[f32], k: usize, n: usize) -> (Vec<f64>, Vec<Products>) {
    let m = x.len() / k;
    let mut values = vec![0.0; m * n];
    let mut products = vec![Products::of::<f32, f32>(&[], &[]); m * n];
    std::thread::scope(|scope| {
        for ((row, values), products) in values.chunks_mut(n).enumerate().zip(products.chunks_mut(n)) {
            let (x, envelope) = (&x[row * k..(row + 1) * k], &envelope[row * k..(row + 1) * k]);
            scope.spawn(move || {
                for (column, (value, product)) in values.iter_mut().zip(products.iter_mut()).enumerate() {
                    let w = &weight[column * k..(column + 1) * k];
                    *value = x.iter().zip(w).map(|(x, w)| f64::from(*x) * f64::from(*w)).sum();
                    *product = Products::of(envelope, w);
                }
            });
        }
    });
    (values, products)
}

/// Each activation's magnitude, held exactly.
fn magnitudes(x: &[f32]) -> Vec<f64> {
    x.iter().map(|x| f64::from(x.abs())).collect()
}

/// Per output of [M, N], `Σ_k slack[m, k] |w[n, k]|`: how far the products
/// move when each input may move by its slack.
fn slack_terms(slack: &[f64], weight: &[f32], k: usize, n: usize) -> Vec<f64> {
    slack
        .chunks(k)
        .flat_map(|slack| {
            (0..n).map(move |column| {
                let w = &weight[column * k..(column + 1) * k];
                slack
                    .iter()
                    .zip(w)
                    .map(|(s, w)| s * f64::from(w.abs()))
                    .sum::<f64>()
            })
        })
        .collect()
}

/// The A-rounded RMS rows of `residual` rows `rows` with `norm`, and each
/// value's rounding flip: the native prologue on `backend` lands within
/// [`Library::rms`] of the exact value, this F64 host within its own F64
/// operations and its F32 cast, and both then round to A.
fn rms_rows(
    backend: BackendName,
    residual: &[f32],
    rows: &[usize],
    norm: &[f32],
    epsilon: f32,
) -> (Vec<f32>, Vec<f64>) {
    let h = norm.len();
    let unit64 = 2f64.powi(-53);
    let host =
        (1.0 + Float::F32.unit()) * (1.0 + (h + 5) as f64 * unit64 / (1.0 - (h + 5) as f64 * unit64)) - 1.0;
    let window = Library::of(backend).rms(h).max(host);
    rows.iter()
        .flat_map(|row| {
            let x = &residual[row * h..(row + 1) * h];
            let inverse = 1.0
                / (x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / h as f64 + f64::from(epsilon))
                    .sqrt();
            x.iter().zip(norm).map(move |(x, w)| {
                let exact = f64::from(*x) * inverse * f64::from(*w);
                (
                    registry::bf16_round(exact as f32),
                    Float::Bf16.flip(exact, window),
                )
            })
        })
        .unzip()
}

/// The activations' envelope: `|x| + slack`.
fn envelope(x: &[f32], slack: &[f64]) -> Vec<f64> {
    x.iter().zip(slack).map(|(x, s)| f64::from(x.abs()) + s).collect()
}

fn activate(function: i32, a: f32) -> f32 {
    match function {
        0 => a / (1.0 + (-a).exp()),
        1 => {
            let u = 0.797_884_6 * (a + 0.044715 * (a * a * a));
            a / (1.0 + (-2.0 * u).exp())
        }
        2 => a.max(0.0) * a.max(0.0),
        other => panic!("activation {other}"),
    }
}

/// The GELU-tanh's Lipschitz bound: `f'(x) = (1 + tanh u) / 2 + x u'(x)
/// sech²(u) / 2` with `x u' <= 3u` (`u = √(2/π)(x + 0.044715 x³)`), and
/// `t sech²(t)` peaks at 0.447743 (t = 0.7717, where `2t tanh t = 1`), so
/// `|f'| <= 1 + 1.5 · 0.4478`.
const GELU_LIPSCHITZ: f64 = 1.0 + 1.5 * 0.4478;

/// The relative error of an F32 GELU-tanh `x / (1 + exp(-2u))` at an input
/// of magnitude at most `a` under `library`: `u`'s five roundings over
/// same-signed terms (`γ_5 |u|`), which `exp(-2u)` turns into a relative
/// `e^{2γ_5|u|} - 1`, the exponential's own error, the sum `1 + E`
/// (`E / (1 + E) <= 1`, one rounding) and the division.
fn gelu_error(library: &Library, a: f64) -> f64 {
    let u = 0.797_884_560_802_865_4 * (a + 0.044715 * a.powi(3));
    let exponential = (1.0 + library.exp) * (2.0 * gamma(5) * u).exp() - 1.0;
    let sum = (1.0 + exponential) * (1.0 + Float::F32.unit()) - 1.0;
    (1.0 + library.divide) / (1.0 - sum) - 1.0
}

/// How far an F32 value of the host's, `fl(v)`, may be from its exact `v`.
fn cast(v: f64) -> f64 {
    Float::F32.unit() * v.abs() + Float::F32.underflow()
}

/// `project_rows`' bound per output over exact sums `sums`: the form's
/// error, the second-level `scale` on the accumulator (one F32 rounding)
/// where the entry takes one, and the rounding to the published element.
fn published_bounds(
    published: DType,
    form: Form,
    sums: &[f64],
    products: &[Products],
    scale: Option<f32>,
) -> Vec<f64> {
    sums.iter()
        .zip(products)
        .map(|(sum, products)| {
            let (exact, bound) = match scale {
                Some(scale) => {
                    let exact = f64::from(scale) * sum;
                    let bound = form.exact(products) * f64::from(scale.abs());
                    (exact, Float::F32.rounded_from_exact(bound, exact))
                }
                None => (*sum, form.exact(products)),
            };
            match published {
                DType::BF16 => Float::Bf16.rounded_from_exact(bound, exact),
                _ => bound,
            }
        })
        .collect()
}

/// A projection of A rows (post-norm projections, the per-layer projection
/// back to D, Nemotron Super's latent down in A).
struct ProjectShape {
    name: &'static str,
    k: usize,
    n: usize,
    published: DType,
}

const PROJECT_SHAPES: [ProjectShape; 5] = [
    ProjectShape {
        name: "gemma4-e2b sliding wo",
        k: 2048,
        n: 1536,
        published: DType::F32,
    },
    ProjectShape {
        name: "gemma4-e2b full wo",
        k: 4096,
        n: 1536,
        published: DType::F32,
    },
    ProjectShape {
        name: "gemma4-26b full wo",
        k: 4096,
        n: 2816,
        published: DType::F32,
    },
    ProjectShape {
        name: "gemma4-e4b per-layer projection",
        k: 256,
        n: 2560,
        published: DType::F32,
    },
    ProjectShape {
        name: "nemotron-super latent down",
        k: 4096,
        n: 1024,
        published: DType::BF16,
    },
];

/// (name, H, F): Nemotron-H's up-only ReLU² shared experts.
const UP_SHAPES: [(&str, usize, usize); 2] = [
    ("nemotron-lightning shared", 2688, 3712),
    ("nemotron-super shared", 4096, 5376),
];

/// (name, H, CH): LFM2's short-convolution input projection.
const CONV_SHAPES: [(&str, usize, usize); 1] = [("lfm2", 2048, 2048)];

/// (name, D, L, P): Gemma 4's per-layer input gate.
const GATE_SHAPES: [(&str, usize, usize, usize); 2] =
    [("gemma4-e2b", 1536, 35, 256), ("gemma4-e4b", 2560, 42, 256)];

const EPSILON: f32 = 1e-6;

fn residual(rows: usize, h: usize, seed: u32) -> Vec<f32> {
    pattern(rows * h, seed, 2.0)
}

fn norm(h: usize) -> Vec<f32> {
    pattern(h, 5, 0.5).iter().map(|v| v + 1.0).collect()
}

fn weights(rows: usize, k: usize, seed: u32) -> Vec<f32> {
    bf16s(pattern(rows * k, seed, 0.05))
}

/// The row gathered for output o of `rows` outputs: the last rows first, so
/// the gather is not the identity.
fn out_rows(rows: usize) -> Vec<usize> {
    (0..rows).map(|o| (2 * rows - 1 - o) % (rows + 2)).collect()
}

/// A second-level scale at the magnitude Lightning's shared up weight carries.
const UP_SCALE: f32 = 0.412_5;

/// `dense_up`'s A-published product `relu²(A(scale · Σ x w))` over the
/// RMS rows, and each output's bound on `backend` when its projection runs
/// in `form`: the sum's form error and the rows' rounding flips, the scale
/// (one F32 rounding of each), the rounding to A, ReLU² (`|r̂² - r²| <=
/// Δ(2|r| + Δ)`, one F32 rounding of each), and the rounding to A.
fn dense_up_reference(
    backend: BackendName,
    form: Form,
    residual: &[f32],
    rows: &[usize],
    norm: &[f32],
    up: &[f32],
    f: usize,
    scale: f32,
) -> (Vec<f32>, Vec<f64>) {
    let h = norm.len();
    let (normalized, slack) = rms_rows(backend, residual, rows, norm, EPSILON);
    let (values, products) = project(&normalized, &envelope(&normalized, &slack), up, h, f);
    let slack = slack_terms(&slack, up, h, f);
    let factor = f64::from(scale.abs());
    values
        .iter()
        .zip(&products)
        .zip(&slack)
        .map(|((v, p), slack)| {
            let scaled = f64::from(scale) * v;
            let native = Float::F32.rounded_from_exact(factor * (form.exact(p) + slack), scaled);
            let host = Float::F32.rounded_from_exact(factor * cast(*v), scaled);
            let gate = registry::bf16_round(scale * *v as f32);
            let gate_error = Float::Bf16.rounded(native + host, gate);
            let r = f64::from(gate.max(0.0));
            let square = activate(2, gate);
            let value = registry::bf16_round(square);
            let error = Float::F32.rounded(gate_error * (2.0 * r + gate_error), square);
            (value, Float::Bf16.rounded(error, value))
        })
        .unzip()
}

/// `short_conv_project`'s F32 rows (u = b · x | c) [M, 2 CH] in F64, and
/// each one's bound on `backend` when its projections run in `form`: each
/// sum's form error and the rows' rounding flips; the product `b · x`
/// moves by `Δb |x| + Δx |b| + Δb Δx` and rounds once to F32.
fn short_conv_reference(
    backend: BackendName,
    form: Form,
    residual: &[f32],
    norm: &[f32],
    [b, c, x]: [&[f32]; 3],
    ch: usize,
) -> (Vec<f64>, Vec<f64>) {
    let h = norm.len();
    let rows = (0..residual.len() / h).collect::<Vec<_>>();
    let (normalized, slack) = rms_rows(backend, residual, &rows, norm, EPSILON);
    let held = envelope(&normalized, &slack);
    let sums = |weight: &[f32]| {
        let (values, products) = project(&normalized, &held, weight, h, ch);
        let slack = slack_terms(&slack, weight, h, ch);
        let bounds = products
            .iter()
            .zip(&slack)
            .map(|(p, s)| form.exact(p) + s)
            .collect::<Vec<_>>();
        (values, bounds)
    };
    let ((b, db), (c, dc), (x, dx)) = (sums(b), sums(c), sums(x));
    let mut values = Vec::with_capacity(rows.len() * 2 * ch);
    let mut bounds = Vec::with_capacity(rows.len() * 2 * ch);
    for row in rows {
        let at = row * ch..(row + 1) * ch;
        for i in at.clone() {
            values.push(b[i] * x[i]);
            let moved = db[i] * x[i].abs() + dx[i] * b[i].abs() + db[i] * dx[i];
            bounds.push(Float::F32.rounded_from_exact(moved, b[i] * x[i]));
        }
        values.extend_from_slice(&c[at.clone()]);
        bounds.extend_from_slice(&dc[at]);
    }
    (values, bounds)
}

/// `per_layer_gate`'s A-published `A(A(gelu(A(Σ x w))) · input)` over the
/// A-rounded hidden rows (exact on both), and each output's bound on
/// `backend` when its projection runs in `form`: the sum's form error
/// against the host's F32 sum, the rounding to A, the GELU's Lipschitz
/// bound and each side's evaluation error ([`gelu_error`]: `backend`'s
/// library, the host's CPU one), the rounding to A, the product with the
/// input (one F32 rounding of each) and the rounding to A.
fn per_layer_gate_reference(
    backend: BackendName,
    form: Form,
    hidden: &[f32],
    gate: &[f32],
    inputs: &[f32],
    d: usize,
    l: usize,
    p: usize,
    layer: usize,
) -> (Vec<f32>, Vec<f64>) {
    let rounded = bf16s(hidden.to_vec());
    let (values, products) = project(&rounded, &magnitudes(&rounded), gate, d, p);
    let (native, host) = (Library::of(backend), Library::of(BackendName::Cpu));
    values
        .iter()
        .zip(&products)
        .enumerate()
        .map(|(flat, (v, products))| {
            let (row, column) = (flat / p, flat % p);
            let input = inputs[(row * l + layer) * p + column];
            let gate = registry::bf16_round(*v as f32);
            let gate_error = Float::Bf16.rounded(form.exact(products) + cast(*v), gate);
            let reach = f64::from(gate.abs()) + gate_error;
            let host_error = gelu_error(&host, f64::from(gate.abs()));
            let exact = f64::from(activate(1, gate).abs()) / (1.0 - host_error);
            let activated_error = GELU_LIPSCHITZ * gate_error
                + gelu_error(&native, reach) * (exact + GELU_LIPSCHITZ * gate_error)
                + host_error * exact;
            let activated = registry::bf16_round(activate(1, gate));
            let activated_error = Float::Bf16.rounded(activated_error, activated);
            let product = activated * input;
            let value = registry::bf16_round(product);
            let error = Float::F32.rounded(activated_error * f64::from(input.abs()), product);
            (value, Float::Bf16.rounded(error, value))
        })
        .unzip()
}

fn up_spec(scaled: bool) -> dense_up::Spec {
    dense_up::Spec {
        act: dense_up::UnaryActivation::ReluSq,
        a: Element::bf16(),
        nw: Element::f32(),
        uw: Element::bf16(),
        has_norm: true,
        has_up_scale: scaled,
        precision: PrecisionContract::Exact,
    }
}
fn conv_spec() -> short_conv_project::Spec {
    let a = Element::bf16();
    short_conv_project::Spec {
        a,
        nw: Element::f32(),
        bw: a,
        cw: a,
        xw: a,
        has_b_scale: false,
        has_c_scale: false,
        has_x_scale: false,
        precision: PrecisionContract::Exact,
    }
}
fn gate_spec(gw: Element) -> per_layer_gate::Spec {
    per_layer_gate::Spec {
        act: per_layer_gate::GateActivation::GeluTanh,
        a: Element::bf16(),
        gw,
        has_gate_scale: false,
        precision: PrecisionContract::Exact,
    }
}

#[test]
fn portable_entries_match_host_reference() {
    use evaluate::{activation, f32_arg, floats, portable, u32_arg, unsigned, zeros};
    let a = Element::bf16();
    let cpu = BackendName::Cpu;
    let (m, k, n) = (3, 96, 40);
    let x = bf16s(pattern(m * k, 11, 1.5));
    let w = weights(n, k, 13);
    for published in [DType::F32, DType::BF16] {
        let results = portable::<project_rows::Entry>(
            &project_rows::Spec {
                a,
                w: a,
                y: element(published),
                has_weight_scale: false,
                has_weight_bound: false,
                precision: PrecisionContract::Exact,
            },
            &[("M", m), ("G", 1), ("K", k), ("N", n)],
            vec![
                ("source", activation(a, [m, 1, k], &x)),
                ("weight", activation(a, [1, n, k], &w)),
                ("out", zeros(published, [m, 1, n])),
            ],
            &["out"],
        );
        let (expected, products) = project(&x, &magnitudes(&x), &w, k, n);
        let bound = published_bounds(published, Form::F32, &expected, &products, None);
        assert_within(
            "project_rows",
            &evaluate::read_floats(&results["out"]),
            &expected,
            &bound,
        );
    }
    let (h, f) = (64, 48);
    let rows = out_rows(m);
    let (x, norm, up) = (residual(m + 2, h, 17), norm(h), weights(f, h, 19));
    let results = portable::<dense_up::Entry>(
        &up_spec(true),
        &[("M", m + 2), ("O", m), ("H", h), ("F", f)],
        vec![
            ("residual", floats([m + 2, h], &x)),
            ("norm", floats([h], &norm)),
            ("up_weight", activation(a, [f, h], &up)),
            (
                "out_rows",
                unsigned([m], &rows.iter().map(|&r| r as i32).collect::<Vec<_>>()),
            ),
            ("up_scale", floats([1], &[UP_SCALE])),
            ("eps", f32_arg(EPSILON)),
            ("out", zeros(DType::BF16, [m, f])),
        ],
        &["out"],
    );
    let (expected, bound) = dense_up_reference(cpu, Form::F32, &x, &rows, &norm, &up, f, UP_SCALE);
    assert_within(
        "dense_up",
        &evaluate::read_floats(&results["out"]),
        &expected,
        &bound,
    );

    let ch = 40;
    let [b, c, xw] = [23, 29, 31].map(|s| weights(ch, h, s));
    let x = residual(m, h, 37);
    let results = portable::<short_conv_project::Entry>(
        &conv_spec(),
        &[("M", m), ("H", h), ("CH", ch)],
        vec![
            ("residual", floats([m, h], &x)),
            ("norm", floats([h], &norm)),
            ("b_weight", activation(a, [ch, h], &b)),
            ("c_weight", activation(a, [ch, h], &c)),
            ("x_weight", activation(a, [ch, h], &xw)),
            ("eps", f32_arg(EPSILON)),
            ("out", zeros(DType::F32, [m, 2 * ch])),
        ],
        &["out"],
    );
    let (expected, bound) = short_conv_reference(cpu, Form::F32, &x, &norm, [&b, &c, &xw], ch);
    assert_within(
        "short_conv_project",
        &evaluate::read_floats(&results["out"]),
        &expected,
        &bound,
    );

    let (d, l, p, layer) = (64, 3, 32, 2);
    let (hidden, gate, inputs) = (residual(m, d, 41), weights(p, d, 43), pattern(m * l * p, 47, 1.));
    let results = portable::<per_layer_gate::Entry>(
        &gate_spec(a),
        &[("M", m), ("D", d), ("L", l), ("P", p)],
        vec![
            ("hidden", floats([m, d], &hidden)),
            ("gate_weight", activation(a, [p, d], &gate)),
            ("inputs", floats([m, l, p], &inputs)),
            ("layer", u32_arg(layer as u32)),
            ("out", zeros(DType::BF16, [m, p])),
        ],
        &["out"],
    );
    let (expected, bound) = per_layer_gate_reference(cpu, Form::F32, &hidden, &gate, &inputs, d, l, p, layer);
    assert_within(
        "per_layer_gate",
        &evaluate::read_floats(&results["out"]),
        &expected,
        &bound,
    );
}

#[test]
fn native_project_rows_matches_host_reference() {
    let devices = devices();
    for ProjectShape {
        name,
        k,
        n,
        published,
    } in PROJECT_SHAPES
    {
        let w = weights(n, k, 3);
        for m in ROW_CLASSES {
            let x = bf16s(pattern(m * k, 7 + m as u32, 1.5));
            let (sums, products) = project(&x, &magnitudes(&x), &w, k, n);
            for scale in [None, Some(UP_SCALE)] {
                let expected = sums
                    .iter()
                    .map(|v| v * f64::from(scale.unwrap_or(1.)))
                    .collect::<Vec<_>>();
                let bounds = published_bounds(published, Form::F32, &sums, &products, scale);
                for device in &devices {
                    let source = bf16_tensor(device, &[m as u64, 1, k as u64], &x);
                    let weight = bf16_tensor(device, &[1, n as u64, k as u64], &w);
                    let actual = dense::project(
                        device,
                        &source,
                        &weight,
                        scale,
                        published,
                        m,
                        1,
                        n,
                        PrecisionContract::Exact,
                    );
                    assert_within(name, &actual, &expected, &bounds);
                }
            }
        }
    }
}
#[test]
fn native_dense_up_matches_host_reference() {
    let devices = devices();
    for (name, h, f) in UP_SHAPES {
        let (norm, up) = (norm(h), weights(f, h, 3));
        for m in ROW_CLASSES {
            let (x, rows) = (residual(m + 2, h, 9 + m as u32), out_rows(m));
            for scale in [None, Some(UP_SCALE)] {
                for device in &devices {
                    let (expected, bound) = dense_up_reference(
                        device.backend(),
                        Form::F32,
                        &x,
                        &rows,
                        &norm,
                        &up,
                        f,
                        scale.unwrap_or(1.),
                    );
                    let mut out = poison(device, DType::BF16, &[m as u64, f as u64]);
                    let up_scale = scale.map(|v| f32_tensor(device, &[1], &[v]));
                    let kernel = device
                        .prepare_kernel_with_regime::<dense_up::Entry>(
                            &up_spec(scale.is_some()),
                            regime(m + 2),
                        )
                        .unwrap();
                    let pending = kernel
                        .enqueue(&dense_up::Args {
                            residual: &f32_tensor(device, &[(m + 2) as u64, h as u64], &x),
                            norm: Some(&f32_tensor(device, &[h as u64], &norm)),
                            up_weight: &bf16_tensor(device, &[f as u64, h as u64], &up),
                            out_rows: CertifiedTensor::host(&u32_tensor(
                                device,
                                &[m as u64],
                                &rows.iter().map(|&r| r as u32).collect::<Vec<_>>(),
                            )),
                            up_scale: up_scale.as_ref(),
                            eps: EPSILON,
                            out: &mut out,
                        }, &Default::default())
                        .unwrap();
                    check_exact(pending.selections()[0].prepared());
                    pending.wait().unwrap();
                    assert_within(name, &read_bf16(&out), &expected, &bound);
                }
            }
        }
    }
}
#[test]
fn native_short_conv_project_matches_host_reference() {
    let devices = devices();
    for (name, h, ch) in CONV_SHAPES {
        let norm = norm(h);
        let [b, c, xw] = [3, 5, 7].map(|s| weights(ch, h, s));
        for m in ROW_CLASSES {
            let x = residual(m, h, 11 + m as u32);
            for device in &devices {
                let (expected, bound) =
                    short_conv_reference(device.backend(), Form::F32, &x, &norm, [&b, &c, &xw], ch);
                let mut out = poison(device, DType::F32, &[m as u64, (2 * ch) as u64]);
                let kernel = device
                    .prepare_kernel_with_regime::<short_conv_project::Entry>(&conv_spec(), regime(m))
                    .unwrap();
                let weight = |w: &[f32]| bf16_tensor(device, &[ch as u64, h as u64], w);
                let pending = kernel
                    .enqueue(&short_conv_project::Args {
                        residual: &f32_tensor(device, &[m as u64, h as u64], &x),
                        norm: &f32_tensor(device, &[h as u64], &norm),
                        b_weight: &weight(&b),
                        c_weight: &weight(&c),
                        x_weight: &weight(&xw),
                        b_scale: None,
                        c_scale: None,
                        x_scale: None,
                        eps: EPSILON,
                        out: &mut out,
                    }, &Default::default())
                    .unwrap();
                check_exact(pending.selections()[0].prepared());
                pending.wait().unwrap();
                assert_within(name, &read_f32(&out), &expected, &bound);
            }
        }
    }
}
#[test]
fn native_per_layer_gate_matches_host_reference() {
    let devices = devices();
    for (name, d, l, p) in GATE_SHAPES {
        let gate = weights(p, d, 3);
        let layer = l - 2;
        for m in ROW_CLASSES {
            let (hidden, inputs) = (residual(m, d, m as u32), pattern(m * l * p, 9, 1.));
            for device in &devices {
                let (expected, bound) = per_layer_gate_reference(
                    device.backend(),
                    Form::F32,
                    &hidden,
                    &gate,
                    &inputs,
                    d,
                    l,
                    p,
                    layer,
                );
                let mut out = poison(device, DType::BF16, &[m as u64, p as u64]);
                let kernel = device
                    .prepare_kernel_with_regime::<per_layer_gate::Entry>(
                        &gate_spec(Element::bf16()),
                        regime(m),
                    )
                    .unwrap();
                let pending = kernel
                    .enqueue(&per_layer_gate::Args {
                        hidden: &f32_tensor(device, &[m as u64, d as u64], &hidden),
                        gate_weight: &bf16_tensor(device, &[p as u64, d as u64], &gate),
                        inputs: &f32_tensor(device, &[m as u64, l as u64, p as u64], &inputs),
                        layer: layer as _,
                        gate_scale: None,
                        out: &mut out,
                    }, &Default::default())
                    .unwrap();
                check_exact(pending.selections()[0].prepared());
                pending.wait().unwrap();
                assert_within(name, &read_bf16(&out), &expected, &bound);
            }
        }
    }
}
#[test]
fn native_project_rows_grouped_dense_narrow_n_parity() {
    for device in devices() {
        for shape in [(256, 3, 64, 4608), (130, 3, 48, 256)] {
            dense::grouped(&device, None, shape, None, DType::BF16);
        }
    }
}
#[test]
fn native_per_layer_gate_forms_across_operand_recipes() {
    let (m, d, l, p) = (1, 256, 4, 128);
    for device in devices() {
        for name in [
            "q4g32s@rows32",
            "nvfp4g16a4@rows32",
            "nvfp4g16a4f@rows32",
            "mxfp8g32a8@rows32",
        ] {
            let gw = Element::named(name).unwrap();
            let len = gw.canonical_byte_len(&[p, d]).unwrap();
            let gate = Tensor::from_host(
                &seismic::Charges::tally(&device),
                gw,
                &[p, d],
                &vec![0; len as usize],
            )
            .unwrap();
            let mut out = poison(&device, DType::BF16, &[m, p]);
            device
                .prepare_kernel::<per_layer_gate::Entry>(&gate_spec(gw))
                .unwrap()
                .dispatch_in_place(&per_layer_gate::Args {
                    hidden: &f32_tensor(&device, &[m, d], &residual(m as usize, d as usize, 19)),
                    gate_weight: &gate,
                    inputs: &f32_tensor(&device, &[m, l, p], &pattern((m * l * p) as usize, 23, 1.)),
                    layer: 0,
                    gate_scale: None,
                    out: &mut out,
                })
                .unwrap();
            assert!(read_bf16(&out).iter().all(|v| v.is_finite()), "{name}");
        }
    }
}
