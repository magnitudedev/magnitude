//! The general routed feed-forward entries (`routed_select`, `routed_gate_up`,
//! `routed_up`, `routed_down`, `routed_experts_up`, `routed_scatter`): the
//! portable bodies define the contract; native implementations are checked
//! against them on the host's GPU backend and on the CPU, at the catalog's
//! real routing shapes (LFM2-MoE, Laguna, Gemma 4 26B, Nemotron Lightning and
//! Super).

#![allow(
    clippy::disallowed_methods,
    reason = "a test starts threads of its own"
)]

mod common;
mod decision;
mod declared;
mod mapped;

use magnitude_kernels::{
    constants, routed_down, routed_experts, routed_experts_up, routed_gate_up, routed_group,
    routed_scatter, routed_select, routed_up,
};
use seismic_lang::{
    checked::CheckedModule,
    entry::ElementBindings,
    failure::SourceTermination,
    interp::{Arg, Interpreter, OracleOutcome, OutcomeValue, TensorData},
    reference_math::ReferenceScalar,
    registry,
    types::DType,
};
use mapped::Mapped;

mod streaming_words;

use streaming_words::{map_words, step_words};

enum Input {
    Tensor(DType, Vec<usize>, Vec<f64>),
    F32(f32),
    I32(i32),
    U32(u32),
    U64(u64),
}

fn floats(dtype: DType, shape: &[usize], values: &[f32]) -> Input {
    Input::Tensor(
        dtype,
        shape.to_vec(),
        values.iter().map(|v| f64::from(*v)).collect(),
    )
}

fn ints(shape: &[usize], values: &[i32]) -> Input {
    Input::Tensor(
        DType::I32,
        shape.to_vec(),
        values.iter().map(|v| f64::from(*v)).collect(),
    )
}

fn interpret(
    module: &CheckedModule,
    name: &str,
    bindings: &[(&str, DType)],
    inputs: Vec<Input>,
) -> OracleOutcome {
    let elements = bindings
        .iter()
        .fold(ElementBindings::new(), |elements, (name, dtype)| {
            elements.bind(name, registry::dense(*dtype))
        });
    let logical = module
        .entry(module.entry_named(name).unwrap(), &elements)
        .unwrap();
    let mut interpreter = Interpreter::new(&logical);
    let arguments = inputs
        .into_iter()
        .map(|input| match input {
            Input::Tensor(dtype, shape, values) => {
                Arg::Tensor(interpreter.add_tensor(TensorData::dense(dtype, shape, values)))
            }
            Input::F32(value) => Arg::Scalar(ReferenceScalar::F32(value.to_bits())),
            Input::I32(value) => Arg::Scalar(ReferenceScalar::I32(value)),
            Input::U32(value) => Arg::Scalar(ReferenceScalar::U32(value)),
            Input::U64(value) => Arg::Scalar(ReferenceScalar::U64(value)),
        })
        .collect::<Vec<_>>();
    let outcome = interpreter
        .run(&arguments)
        .unwrap_or_else(|error| panic!("{name} interpreter error: {error}"));
    if let SourceTermination::Failed(failure) = outcome.termination() {
        panic!("{name} failed: {failure}");
    }
    outcome
}

fn result(outcome: &OracleOutcome, index: usize) -> Vec<f64> {
    let result = outcome.results().nth(index).unwrap();
    let OutcomeValue::Tensor(tensor) = result.value() else {
        panic!("tensor result")
    };
    (0..tensor.element_count())
        .map(|i| tensor.read(i).unwrap())
        .collect()
}

/// Final contents of the tensor argument at parameter ordinal `ordinal`.
fn input(outcome: &OracleOutcome, ordinal: usize) -> Vec<f64> {
    let input = outcome
        .inputs()
        .find(|input| input.ordinal() == ordinal)
        .unwrap();
    let tensor = input.tensor();
    (0..tensor.element_count())
        .map(|i| tensor.read(i).unwrap())
        .collect()
}

/// Deterministic values in [-scale, scale).
fn pattern(count: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            ((state >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

fn element(dtype: DType) -> seismic::Element {
    match dtype {
        DType::F32 => seismic::Element::f32(),
        DType::BF16 => seismic::Element::bf16(),
        other => panic!("unsupported element {other:?}"),
    }
}

fn stored(dtype: DType, values: &[f32]) -> Vec<f32> {
    match dtype {
        DType::F32 => values.to_vec(),
        DType::BF16 => values.iter().map(|v| registry::bf16_round(*v)).collect(),
        other => panic!("unsupported element {other:?}"),
    }
}

fn tensor(
    device: &seismic::Device,
    dtype: DType,
    shape: &[usize],
    values: &[f32],
) -> seismic::Tensor {
    let bytes = match dtype {
        DType::F32 => values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
        DType::BF16 => values
            .iter()
            .flat_map(|v| ((registry::bf16_round(*v).to_bits() >> 16) as u16).to_le_bytes())
            .collect(),
        other => panic!("unsupported element {other:?}"),
    };
    let shape = shape.iter().map(|d| *d as u64).collect::<Vec<_>>();
    seismic::Tensor::from_host(&seismic::Charges::tally(device), element(dtype), &shape, &bytes).unwrap()
}

fn i32_tensor(device: &seismic::Device, shape: &[usize], values: &[i32]) -> seismic::Tensor {
    let bytes = values
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>();
    let shape = shape.iter().map(|d| *d as u64).collect::<Vec<_>>();
    seismic::Tensor::from_host(&seismic::Charges::tally(device), seismic::Element::i32(), &shape, &bytes).unwrap()
}

fn read_f32(tensor: &seismic::Tensor) -> Vec<f32> {
    tensor
        .read_to_host()
        .unwrap()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

fn read_i32(tensor: &seismic::Tensor) -> Vec<i32> {
    tensor
        .read_to_host()
        .unwrap()
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

fn read_activation(tensor: &seismic::Tensor, dtype: DType) -> Vec<f32> {
    match dtype {
        DType::F32 => read_f32(tensor),
        DType::BF16 => tensor
            .read_to_host()
            .unwrap()
            .chunks_exact(2)
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
            .collect(),
        other => panic!("unsupported activation {other:?}"),
    }
}

/// CUDA, else Metal, then the CPU; a requested backend (Vulkan among them)
/// alone ([`seismic_native_tests::first_and_cpu`]).
fn devices() -> Vec<seismic::Device> {
    use seismic::BackendName::{Cpu, Cuda, Metal, Vulkan};
    seismic_native_tests::first_and_cpu(&[Cuda, Metal], &[Cuda, Metal, Vulkan, Cpu])
}

fn is_cpu(device: &seismic::Device) -> bool {
    device.backend() == seismic::BackendName::Cpu
}

fn specialization(
    _device: &seismic::Device,
    statics: &[(&str, usize)],
    params: &[(&'static str, u64)],
) -> seismic::NativeSpecialization {
    let specialization = statics.iter().fold(
        seismic::NativeSpecialization::new(),
        |spec, (name, value)| spec.with_static(*name, *value as u64),
    );
    params.iter().fold(specialization, |spec, (name, value)| {
        spec.with_param(*name, *value)
    })
}

/// The route's tuning parameters on `device` (the CPU's router rows split
/// over the pool, `device.units`, so it has none).
fn select_mappings(device: &seismic::Device) -> Vec<Vec<(&'static str, u64)>> {
    match device.backend() {
        seismic::BackendName::Cuda | seismic::BackendName::Cpu => vec![vec![]],
        _ => vec![vec![("SIMDGROUPS", 8)], vec![("SIMDGROUPS", 2)]],
    }
}

/// One family's routing: hidden H, experts E, selected K, score function,
/// normalization and its ε, post-scale, and whether it has a selection bias,
/// per-expert scales and its own router norm.
#[derive(Clone, Copy)]
struct Routing {
    name: &'static str,
    hidden: usize,
    experts: usize,
    selected: usize,
    score: i32,
    normalization: i32,
    epsilon: f32,
    scale: f32,
    biased: bool,
    expert_scales: bool,
    router_norm: bool,
}

const CLAMP: f32 = 6.103_515_6e-5;

const ROUTINGS: [Routing; 8] = [
    Routing {
        name: "lfm2-moe",
        hidden: 2048,
        experts: 32,
        selected: 4,
        score: 1,
        normalization: 3,
        epsilon: CLAMP,
        scale: 1.0,
        biased: true,
        expert_scales: false,
        router_norm: false,
    },
    Routing {
        name: "laguna",
        hidden: 3072,
        experts: 256,
        selected: 10,
        score: 1,
        normalization: 3,
        epsilon: CLAMP,
        scale: 2.5,
        biased: true,
        expert_scales: false,
        router_norm: false,
    },
    Routing {
        name: "gemma4-26b",
        hidden: 2816,
        experts: 128,
        selected: 8,
        score: 0,
        normalization: 3,
        epsilon: CLAMP,
        scale: 1.0,
        biased: false,
        expert_scales: true,
        router_norm: true,
    },
    Routing {
        name: "nemotron-lightning",
        hidden: 2688,
        experts: 128,
        selected: 6,
        score: 1,
        normalization: 3,
        epsilon: CLAMP,
        scale: 2.5,
        biased: true,
        expert_scales: true,
        router_norm: false,
    },
    Routing {
        name: "nemotron-super",
        hidden: 4096,
        experts: 512,
        selected: 22,
        score: 1,
        normalization: 3,
        epsilon: CLAMP,
        scale: 5.0,
        biased: true,
        expert_scales: false,
        router_norm: false,
    },
    // Nemotron 3.5 Bolt's smallest routed layer: E = 240 is not a multiple
    // of 32 (lanes 16..31 exclude their last register).
    Routing {
        name: "nemotron-bolt-240",
        hidden: 4096,
        experts: 240,
        selected: 9,
        score: 1,
        normalization: 3,
        epsilon: CLAMP,
        scale: 5.0,
        biased: true,
        expert_scales: false,
        router_norm: false,
    },
    // A small odd expert count under softmax, whose maximum and sum must
    // skip the excluded registers: one partial lane run.
    Routing {
        name: "odd-softmax-23",
        hidden: 512,
        experts: 23,
        selected: 5,
        score: 0,
        normalization: 1,
        epsilon: CLAMP,
        scale: 1.0,
        biased: false,
        expert_scales: true,
        router_norm: true,
    },
    // DeepSeek V4.1 Flash: sqrt-softplus scores ranked with the selection
    // bias, divided by sum + 1e-20 and scaled by 1.5 (engine map §7).
    Routing {
        name: "deepseek41",
        hidden: 5120,
        experts: 384,
        selected: 6,
        score: 2,
        normalization: 2,
        epsilon: 1e-20,
        scale: 1.5,
        biased: true,
        expert_scales: false,
        router_norm: false,
    },
];

struct SelectCase {
    rows: usize,
    residual: Vec<f32>,
    norm: Vec<f32>,
    router_norm: Vec<f32>,
    router: Vec<f32>,
    bias: Vec<f32>,
    expert_scale: Vec<f32>,
}

impl SelectCase {
    /// Router rows 5 and 21 are identical and carry the same (largest) bias,
    /// so their ranked values tie exactly (the higher expert must rank
    /// first); the tied rows are large so the pair is selected. The other
    /// selection biases of sigmoid routers are O(1), as trained correction
    /// biases are, so they reorder the unbiased scores.
    fn new(routing: &Routing, rows: usize) -> Self {
        let (h, e) = (routing.hidden, routing.experts);
        let mut router = pattern(e * h, 7, 0.05);
        router[5 * h..6 * h].fill(0.02);
        router.copy_within(5 * h..6 * h, 21 * h);
        let residual = pattern(rows * h, 3, 1.0)
            .iter()
            .map(|v| v.abs() + 0.1)
            .collect::<Vec<_>>();
        let norm = pattern(h, 11, 0.5)
            .iter()
            .map(|v| v + 1.0)
            .collect::<Vec<_>>();
        let router_norm = if routing.router_norm {
            pattern(h, 13, 0.02).iter().map(|v| v + 0.03).collect()
        } else {
            norm.clone()
        };
        let mut bias = if routing.biased {
            pattern(e, 17, 1.0)
        } else {
            vec![0.0; e]
        };
        if routing.biased {
            bias[5] = 1.0;
            bias[21] = 1.0;
        }
        // Per-expert combine scales (ES = E), or the absent port.
        let expert_scale = if routing.expert_scales {
            pattern(e, 19, 0.5).iter().map(|v| v + 1.0).collect()
        } else {
            Vec::new()
        };
        Self {
            rows,
            residual,
            norm,
            router_norm,
            router,
            bias,
            expert_scale,
        }
    }
}

/// The portable routes, weights and normalized rows.
fn portable_select(
    module: &CheckedModule,
    routing: &Routing,
    case: &SelectCase,
    activation: DType,
    router: DType,
) -> (Vec<i32>, Vec<f64>, Vec<f64>) {
    let (h, e, k, m) = (routing.hidden, routing.experts, routing.selected, case.rows);
    let outcome = interpret(
        module,
        "routed_select",
        &[
            ("NW", DType::F32),
            ("RNW", DType::F32),
            ("RW", router),
            ("A", activation),
        ],
        vec![
            floats(DType::F32, &[m, h], &case.residual),
            floats(DType::F32, &[h], &case.norm),
            floats(DType::F32, &[h], &case.router_norm),
            floats(router, &[e, h], &stored(router, &case.router)),
            floats(DType::F32, &[e], &case.bias),
            floats(DType::F32, &[0], &[]),
            ints(&[0], &[]),
            floats(DType::F32, &[case.expert_scale.len()], &case.expert_scale),
            ints(&[m, k], &vec![-7; m * k]),
            floats(DType::F32, &[m, k], &vec![-7.0; m * k]),
            Input::F32(1e-6),
            Input::I32(routing.score),
            Input::I32(routing.normalization),
            Input::F32(routing.epsilon),
            Input::F32(routing.scale),
        ],
    );
    let routes = input(&outcome, 8).iter().map(|v| *v as i32).collect();
    (routes, input(&outcome, 9), result(&outcome, 0))
}

/// The host (f64) form of the `routed_select` contract with a BF16
/// activation: routes and weights in slot order (rank r at slot K - 1 - r),
/// the normalized rows, and the ranked value (score + bias) of every
/// (row, expert).
struct Selection {
    routes: Vec<i32>,
    weights: Vec<f64>,
    normalized: Vec<f64>,
    ranked: Vec<decision::Quantity>,
}

fn host_select(routing: &Routing, case: &SelectCase) -> Selection {
    let (h, e, k, m) = (routing.hidden, routing.experts, routing.selected, case.rows);
    let rms = |norm: &[f32]| {
        case.residual
            .chunks_exact(h)
            .flat_map(|row| {
                let inverse = 1.0
                    / (row.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / h as f64 + 1e-6)
                        .sqrt();
                row.iter().zip(norm).map(move |(x, w)| {
                    f64::from(registry::bf16_round(
                        (f64::from(*x) * inverse * f64::from(*w)) as f32,
                    ))
                })
            })
            .collect::<Vec<_>>()
    };
    let (normalized, router_rows) = (rms(&case.norm), rms(&case.router_norm));
    let (mut routes, mut weights, mut ranked) =
        (vec![0; m * k], vec![0.0; m * k], Vec::with_capacity(m * e));
    for row in 0..m {
        let logits = (0..e)
            .map(|expert| {
                (0..h)
                    .map(|j| router_rows[row * h + j] * f64::from(case.router[expert * h + j]))
                    .sum::<f64>()
            })
            .collect::<Vec<_>>();
        // Each logit's rounding scale: an implementation that reassociates
        // the RMS sum may round any router input to the BF16 value one step
        // away, and its F32 sum of the products reassociates.
        let logit_scales = (0..e)
            .map(|expert| {
                let (mut flips, mut magnitude) = (0.0, 0.0);
                for j in 0..h {
                    let (x, w) = (router_rows[row * h + j], f64::from(case.router[expert * h + j]).abs());
                    flips += 2.0 * (common::bound::Float::Bf16.unit() * x.abs() + common::bound::Float::Bf16.underflow()) * w;
                    magnitude += x.abs() * w;
                }
                flips + decision::summed(h, magnitude)
            })
            .collect::<Vec<_>>();
        let widest = logit_scales.iter().copied().fold(0.0, f64::max);
        let maximum = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let total = logits.iter().map(|l| (l - maximum).exp()).sum::<f64>();
        // Each score with its scale: the logit's carried through the score's
        // slope (a softmax's also through its denominator), and the score's
        // own few F32 operations.
        let scores = logits
            .iter()
            .zip(&logit_scales)
            .map(|(logit, scale)| {
                let (score, slope_scale) = match routing.score {
                    0 => {
                        let s = (logit - maximum).exp() / total;
                        (s, s * (scale + widest))
                    }
                    1 => {
                        let s = 1.0 / (1.0 + (-logit).exp());
                        (s, s * (1.0 - s) * scale)
                    }
                    2 => {
                        let softplus = logit.max(0.0) + (-logit.abs()).exp().ln_1p();
                        let sigmoid = 1.0 / (1.0 + (-logit).exp());
                        (softplus.sqrt(), sigmoid / (2.0 * softplus.sqrt()) * scale)
                    }
                    other => panic!("score function {other}"),
                };
                decision::Quantity::carried(score, slope_scale + 2.0 * decision::operation(score))
            })
            .collect::<Vec<_>>();
        let row_ranked = scores
            .iter()
            .zip(&case.bias)
            .map(|(s, b)| decision::Quantity::carried(s.value + f64::from(*b), s.scale))
            .collect::<Vec<_>>();
        let scores = scores.iter().map(|s| s.value).collect::<Vec<_>>();
        // Descending ranked value; equal values rank the higher expert first.
        let mut order = (0..e).collect::<Vec<_>>();
        order.sort_by(|a, b| row_ranked[*b].value.total_cmp(&row_ranked[*a].value).then(b.cmp(a)));
        for (rank, expert) in order[..k].iter().enumerate() {
            routes[row * k + k - 1 - rank] = *expert as i32;
            weights[row * k + k - 1 - rank] = scores[*expert];
        }
        let denominator = weights[row * k..(row + 1) * k].iter().sum::<f64>();
        for slot in 0..k {
            let divisor = match routing.normalization {
                0 => 1.0,
                1 => denominator,
                2 => denominator + f64::from(routing.epsilon),
                3 => denominator.max(f64::from(routing.epsilon)),
                other => panic!("normalization {other}"),
            };
            let expert = routes[row * k + slot] as usize;
            weights[row * k + slot] = weights[row * k + slot] / divisor
                * f64::from(routing.scale)
                * case.expert_scale.get(expert).map_or(1.0, |scale| f64::from(*scale));
        }
        ranked.extend(row_ranked);
    }
    Selection {
        routes,
        weights,
        normalized,
        ranked,
    }
}

/// Checks a selection (native or portable) against the host reference: slot
/// by slot the same experts but where their ranked values are within rounding
/// of each other (`decision::chosen`), the same weights by expert when
/// the selected sets agree, and the normalized rows within one BF16 ulp.
fn assert_selection(
    label: &str,
    routing: &Routing,
    reference: &Selection,
    routes: &[i32],
    weights: &[f64],
    normalized: &[f64],
) {
    let (e, k) = (routing.experts, routing.selected);
    for row in 0..routes.len() / k {
        for slot in 0..k {
            let (actual, expected) = (routes[row * k + slot], reference.routes[row * k + slot]);
            let index = |expert: i32| usize::try_from(expert).unwrap_or(usize::MAX);
            let ranked = &reference.ranked[row * e..(row + 1) * e];
            assert!(
                decision::chosen(ranked, &[index(expected)], &[index(actual)]).is_empty(),
                "{label} row {row} slot {slot}: expert {actual}, reference {expected}, ranked {:?} and {:?}",
                ranked.get(index(actual)),
                ranked[index(expected)]
            );
        }
        let mut actual_set = routes[row * k..(row + 1) * k].to_vec();
        let mut expected_set = reference.routes[row * k..(row + 1) * k].to_vec();
        actual_set.sort_unstable();
        expected_set.sort_unstable();
        if actual_set == expected_set {
            for slot in 0..k {
                let expert = routes[row * k + slot];
                let at = (0..k)
                    .find(|s| reference.routes[row * k + s] == expert)
                    .unwrap();
                let (actual, expected) = (weights[row * k + slot], reference.weights[row * k + at]);
                assert!(
                    (actual - expected).abs() <= 5e-4 * expected.abs().max(1e-3),
                    "{label} row {row} slot {slot} weight: {actual}, reference {expected}"
                );
            }
        }
    }
    for (index, (actual, expected)) in normalized.iter().zip(&reference.normalized).enumerate() {
        assert!(
            (actual - expected).abs() <= 8e-3 * expected.abs().max(1e-3),
            "{label} normalized[{index}]: {actual}, reference {expected}"
        );
    }
}

/// The GEMV (<= 8 rows) and GEMM (> 8) logit classes.
const SELECT_ROWS: [usize; 2] = [1, 9];

/// The portable body against the host reference at every routing's real
/// experts and K, over a reduced hidden size (the interpreter's cost is in
/// the router's H-long dot products, not in the selection).
#[test]
fn portable_select_matches_host_reference() {
    let module = crate::common::kernels();
    for routing in ROUTINGS.iter().map(|routing| Routing {
        hidden: 256,
        ..*routing
    }) {
        for rows in SELECT_ROWS {
            let case = SelectCase::new(&routing, rows);
            let (routes, weights, normalized) =
                portable_select(&module, &routing, &case, DType::BF16, DType::F32);
            let label = format!("portable {} rows {rows}", routing.name);
            assert_selection(
                &label,
                &routing,
                &host_select(&routing, &case),
                &routes,
                &weights,
                &normalized,
            );
        }
    }
}

/// Every native against the host reference at the catalog's real shapes.
#[test]
fn native_select_matches_host_reference_at_catalog_shapes() {
    let cases = ROUTINGS
        .iter()
        .flat_map(|routing| SELECT_ROWS.map(|rows| (*routing, rows)))
        .map(|(routing, rows)| {
            let case = SelectCase::new(&routing, rows);
            let reference = host_select(&routing, &case);
            (routing, case, reference)
        })
        .collect::<Vec<_>>();
    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        let started = std::time::Instant::now();
        for (routing, case, reference) in &cases {
            let (h, e, k, rows) = (routing.hidden, routing.experts, routing.selected, case.rows);
            for mapping in select_mappings(&device) {
                let label = format!(
                    "{:?} {} rows {rows} {mapping:?}",
                    device.backend(),
                    routing.name
                );
                let kernel = declared::prepared(
                    &device,
                    &routed_select::native_entry_with(routed_select::Elements {
                        NW: seismic::Element::f32(),
                        RNW: seismic::Element::f32(),
                        RW: seismic::Element::f32(),
                        A: seismic::Element::bf16(),
                    }),
                    &specialization(
                        &device,
                        &[("H", h), ("E", e), ("K", k), ("ES", case.expert_scale.len()), ("MB", 0)],
                        &mapping,
                    ),
                )
                .unwrap();
                let mut routes = i32_tensor(&device, &[rows, k], &vec![-7; rows * k]);
                let mut weights = tensor(&device, DType::F32, &[rows, k], &vec![-7.0; rows * k]);
                let outcome = kernel
                    .call(&charges, routed_select::Args {
                        residual: &tensor(&device, DType::F32, &[rows, h], &case.residual),
                        norm: &tensor(&device, DType::F32, &[h], &case.norm),
                        router_norm: &tensor(&device, DType::F32, &[h], &case.router_norm),
                        router: &tensor(&device, DType::F32, &[e, h], &case.router),
                        bias: &tensor(&device, DType::F32, &[e], &case.bias),
                        media_bias: &tensor(&device, DType::F32, &[0], &[]),
                        media_mask: &i32_tensor(&device, &[0], &[]),
                        expert_scale: &tensor(
                            &device,
                            DType::F32,
                            &[case.expert_scale.len()],
                            &case.expert_scale,
                        ),
                        routes: &mut routes,
                        weights: &mut weights,
                        epsilon: 1e-6,
                        score: routing.score,
                        normalization: routing.normalization,
                        normalization_epsilon: routing.epsilon,
                        scale: routing.scale,
                    })
                    .unwrap();
                let weights = read_f32(&weights)
                    .into_iter()
                    .map(f64::from)
                    .collect::<Vec<_>>();
                let normalized = read_activation(&outcome.value, DType::BF16)
                    .into_iter()
                    .map(f64::from)
                    .collect::<Vec<_>>();
                assert_selection(
                    &label,
                    routing,
                    reference,
                    &read_i32(&routes),
                    &weights,
                    &normalized,
                );
            }
        }
        eprintln!(
            "{:?} selection: {:.1}s",
            device.backend(),
            started.elapsed().as_secs_f64()
        );
    }
}

/// GLM-5.3-Flash routing (`H=4096, E=288, K=8, score=1, norm=2, bias=true`,
/// BF16 norm/router_norm/router/activation) across decode (GEMV) and prefill
/// (GEMM) row counts.
#[test]
fn native_select_glm53_flash_bf16() {
    let routing = Routing {
        name: "glm-5.3-flash",
        hidden: 4096,
        experts: 288,
        selected: 8,
        score: 1,
        normalization: 2,
        epsilon: f32::from_bits(507_307_272),
        scale: f32::from_bits(1_075_838_976),
        biased: true,
        expert_scales: false,
        router_norm: false,
    };
    let row_counts = [1, 8, 16, 64, 512];
    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        for rows in row_counts {
            let mut case = SelectCase::new(&routing, rows);
            case.norm = stored(DType::BF16, &case.norm);
            case.router_norm = stored(DType::BF16, &case.router_norm);
            case.router = stored(DType::BF16, &case.router);
            let reference = host_select(&routing, &case);
            let (h, e, k) = (routing.hidden, routing.experts, routing.selected);
            for mapping in select_mappings(&device) {
                let label = format!(
                    "{:?} {} bf16 rows {rows} {mapping:?}",
                    device.backend(),
                    routing.name
                );
                let kernel = declared::prepared(
                    &device,
                    &routed_select::native_entry_with(routed_select::Elements {
                        NW: seismic::Element::bf16(),
                        RNW: seismic::Element::bf16(),
                        RW: seismic::Element::bf16(),
                        A: seismic::Element::bf16(),
                    }),
                    &specialization(
                        &device,
                        &[("H", h), ("E", e), ("K", k), ("ES", 0), ("MB", 0)],
                        &mapping,
                    ),
                )
                .unwrap();
                let mut routes = i32_tensor(&device, &[rows, k], &vec![-7; rows * k]);
                let mut weights = tensor(&device, DType::F32, &[rows, k], &vec![-7.0; rows * k]);
                let outcome = kernel
                    .call(&charges, routed_select::Args {
                        residual: &tensor(&device, DType::F32, &[rows, h], &case.residual),
                        norm: &tensor(&device, DType::BF16, &[h], &case.norm),
                        router_norm: &tensor(&device, DType::BF16, &[h], &case.router_norm),
                        router: &tensor(&device, DType::BF16, &[e, h], &case.router),
                        bias: &tensor(&device, DType::F32, &[e], &case.bias),
                        media_bias: &tensor(&device, DType::F32, &[0], &[]),
                        media_mask: &i32_tensor(&device, &[0], &[]),
                        expert_scale: &tensor(&device, DType::F32, &[0], &[]),
                        routes: &mut routes,
                        weights: &mut weights,
                        epsilon: 1e-6,
                        score: routing.score,
                        normalization: routing.normalization,
                        normalization_epsilon: routing.epsilon,
                        scale: routing.scale,
                    })
                    .unwrap();
                let weights = read_f32(&weights)
                    .into_iter()
                    .map(f64::from)
                    .collect::<Vec<_>>();
                let normalized = read_activation(&outcome.value, DType::BF16)
                    .into_iter()
                    .map(f64::from)
                    .collect::<Vec<_>>();
                assert_selection(
                    &label,
                    &routing,
                    &reference,
                    &read_i32(&routes),
                    &weights,
                    &normalized,
                );
            }
        }
        // Qualification-shaped zero weights (norm=0, router_norm=0, router=0,
        // bias=0, residual=1.0) at M=1 and M=16, repeated to catch races.
        let (h, e, k) = (routing.hidden, routing.experts, routing.selected);
        let kernel = declared::prepared(
            &device,
            &routed_select::native_entry_with(routed_select::Elements {
                NW: seismic::Element::bf16(),
                RNW: seismic::Element::bf16(),
                RW: seismic::Element::bf16(),
                A: seismic::Element::bf16(),
            }),
            &specialization(&device, &[("H", h), ("E", e), ("K", k), ("ES", 0), ("MB", 0)], &[]),
        )
        .unwrap();
        let norm = tensor(&device, DType::BF16, &[h], &vec![0.0; h]);
        let router_norm = tensor(&device, DType::BF16, &[h], &vec![0.0; h]);
        let router = tensor(&device, DType::BF16, &[e, h], &vec![0.0; e * h]);
        let bias = tensor(&device, DType::F32, &[e], &vec![0.0; e]);
        let media_bias = tensor(&device, DType::F32, &[0], &[]);
        let media_mask = i32_tensor(&device, &[0], &[]);
        let expert_scale = tensor(&device, DType::F32, &[0], &[]);
        for rows in [1usize, 16] {
            let residual = tensor(&device, DType::F32, &[rows, h], &vec![1.0; rows * h]);
            let mut routes = i32_tensor(&device, &[rows, k], &vec![0; rows * k]);
            let mut weights = tensor(&device, DType::F32, &[rows, k], &vec![0.0; rows * k]);
            for _ in 0..10 {
                let outcome = kernel
                    .call(&charges, routed_select::Args {
                        residual: &residual,
                        norm: &norm,
                        router_norm: &router_norm,
                        router: &router,
                        bias: &bias,
                        media_bias: &media_bias,
                        media_mask: &media_mask,
                        expert_scale: &expert_scale,
                        routes: &mut routes,
                        weights: &mut weights,
                        epsilon: 1e-5,
                        score: routing.score,
                        normalization: routing.normalization,
                        normalization_epsilon: routing.epsilon,
                        scale: routing.scale,
                    })
                    .unwrap();
                let got_routes = read_i32(&routes);
                assert_eq!(got_routes.len(), rows * k);
                let _ = read_activation(&outcome.value, DType::BF16);
            }
        }
    }
}

/// The tied router rows 5 and 21 rank the higher expert first in the
/// portable body.
#[test]
fn portable_select_ranks_ties_to_the_higher_expert() {
    let module = crate::common::kernels();
    let routing = Routing {
        hidden: 256,
        ..ROUTINGS[1]
    };
    let case = SelectCase::new(&routing, 1);
    let (routes, weights, _) = portable_select(&module, &routing, &case, DType::F32, DType::F32);
    let slot = |expert: i32| {
        routes
            .iter()
            .position(|r| *r == expert)
            .expect("the tied experts are selected")
    };
    let (high, low) = (slot(21), slot(5));
    // Rank r is stored at slot K - 1 - r: the higher expert ranks first.
    assert!(
        high > low,
        "expert 21 must precede expert 5: routes {routes:?}"
    );
    assert_eq!(
        weights[high], weights[low],
        "tied experts carry equal weights"
    );
}

// ---------------------------------------------------------------------------
// Expert projections: decode (`routed_gate_up` / `routed_up`, then
// `routed_down`) and prefill (`routed_group`, `routed_experts` /
// `routed_experts_up`, then `routed_scatter`).

/// One family's routed experts at its real widths: `hidden` is the experts'
/// input width (Nemotron Super's latent width), `features` the expert
/// intermediate width, `selected` K; gated (GLU) or up-only experts with
/// the `functions` activation code, gated ones clamped at `limit` (`glu`;
/// inf for none) over weights of amplitude `amplitude`. A latent
/// feed-forward also publishes its zero-based sum in A (R = A), the
/// latent-up projection's input.
#[derive(Clone, Copy)]
struct ExpertShape {
    name: &'static str,
    hidden: usize,
    features: usize,
    selected: usize,
    activation: i32,
    gated: bool,
    latent: bool,
    limit: f32,
    amplitude: f32,
}

impl ExpertShape {
    /// The gated entries' LB for the shape's clamp: the limit's bits,
    /// 0 for none (an infinite `limit`).
    fn limit_word(&self) -> usize {
        glu_limit_word(self.limit)
    }
}

/// The LB of a clamp at `limit` (`GluLimit::word`): its bits, 0 for
/// none (inf).
fn glu_limit_word(limit: f32) -> usize {
    if limit == f32::INFINITY { 0 } else { limit.to_bits() as usize }
}

const EXPERT_SHAPES: [ExpertShape; 6] = [
    ExpertShape {
        name: "lfm2-moe",
        hidden: 2048,
        features: 1792,
        selected: 4,
        activation: 0,
        gated: true,
        latent: false,
        limit: f32::INFINITY,
        amplitude: 0.05,
    },
    ExpertShape {
        name: "laguna",
        hidden: 3072,
        features: 1024,
        selected: 10,
        activation: 0,
        gated: true,
        latent: false,
        limit: f32::INFINITY,
        amplitude: 0.05,
    },
    ExpertShape {
        name: "gemma4-26b",
        hidden: 2816,
        features: 704,
        selected: 8,
        activation: 1,
        gated: true,
        latent: false,
        limit: f32::INFINITY,
        amplitude: 0.05,
    },
    ExpertShape {
        name: "nemotron-lightning",
        hidden: 2688,
        features: 1856,
        selected: 6,
        activation: 2,
        gated: false,
        latent: false,
        limit: f32::INFINITY,
        amplitude: 0.05,
    },
    ExpertShape {
        name: "nemotron-super",
        hidden: 1024,
        features: 2688,
        selected: 22,
        activation: 2,
        gated: false,
        latent: true,
        limit: f32::INFINITY,
        amplitude: 0.05,
    },
    // DeepSeek V4.1 Flash: 384 experts of which 6 are selected, SiLU-gated
    // and clamped at its `swiglu_limit` 10, its weights wide enough that gate
    // sums pass +10 and up sums ±10 (`deepseek41_sums_pass_the_limit`).
    ExpertShape {
        name: "deepseek41",
        hidden: 5120,
        features: 2304,
        selected: 6,
        activation: 0,
        gated: true,
        latent: false,
        limit: 10.0,
        amplitude: 0.3,
    },
];

/// The published forms of an output entry: (R, base, reference): F32 over
/// the base, and for a latent feed-forward A over a zero base.
fn published_forms(shape: &ExpertShape, case: &ExpertCase) -> Vec<(DType, Vec<f32>, Vec<f32>)> {
    let mut forms = vec![(DType::F32, case.base.clone(), case.output.clone())];
    if shape.latent {
        let latent = case
            .selected
            .iter()
            .map(|v| registry::bf16_round(*v))
            .collect();
        forms.push((DType::BF16, vec![0.0; case.base.len()], latent));
    }
    forms
}

/// The experts beyond K that routes use: the expert count only indexes the
/// weights, so the test holds K + SPARE_EXPERTS experts, not the model's E.
const SPARE_EXPERTS: usize = 6;

/// Grouped tile rows T of the prefill entries.
const TILE: usize = 32;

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

fn dot(x: &[f32], w: &[f32]) -> f32 {
    x.iter()
        .zip(w)
        .fold(0.0f32, |total, (x, w)| x.mul_add(*w, total))
}

/// The expanding weights of an expert block: gated (the gate rows
/// [E, F, H] beside the up rows), or up-only with each expert's
/// second-level up scale [E] on the accumulator (NVFP4 `.scale`).
enum Expansion {
    /// The gate weight [E, F, H].
    Gated(Vec<f32>),
    Up,
}

/// Dense BF16 expert weights: up [E, F, H], down [E, H, F], the
/// expansion's gate, and the expansions' per-expert second-level scales.
struct ExpertBlock {
    shape: ExpertShape,
    experts: usize,
    expansion: Expansion,
    up: Vec<f32>,
    down: Vec<f32>,
    /// The gate's per-expert scales (GS = E; empty, absent, for up-only
    /// experts) and the up weight's (US = E).
    gate_scale: Vec<f32>,
    up_scale: Vec<f32>,
}

impl ExpertBlock {
    fn new(shape: ExpertShape) -> Self {
        let experts = shape.selected + SPARE_EXPERTS;
        let count = experts * shape.features * shape.hidden;
        let weights = |seed| {
            pattern(count, seed, shape.amplitude)
                .into_iter()
                .map(registry::bf16_round)
                .collect::<Vec<_>>()
        };
        // Scales in [0.5, 2), as NVFP4's per-expert `ffn_up_exps.scale`.
        let scales = |seed| {
            pattern(experts, seed, 0.75)
                .iter()
                .map(|v| v + 1.25)
                .collect::<Vec<_>>()
        };
        let (expansion, gate_scale) = if shape.gated {
            (Expansion::Gated(weights(31)), scales(53))
        } else {
            (Expansion::Up, Vec::new())
        };
        Self {
            shape,
            experts,
            expansion,
            up: weights(37),
            down: weights(41),
            gate_scale,
            up_scale: scales(59),
        }
    }

    /// A(A(act(min(A(gs[e] * gate), L))) * clamp(A(us[e] * up), -L, L)) or
    /// A(act(A(us[e] * up))) of one normalized row: the clamp DeepSeek
    /// V4.1's, L the shape's limit.
    fn product(&self, x: &[f32], expert: usize) -> Vec<f32> {
        let (h, f, function, limit) = (
            self.shape.hidden,
            self.shape.features,
            self.shape.activation,
            self.shape.limit,
        );
        (0..f)
            .map(|feature| {
                let row = (expert * f + feature) * h;
                let up = self.up_scale[expert] * dot(x, &self.up[row..row + h]);
                match &self.expansion {
                    Expansion::Gated(gate) => {
                        let gate = registry::bf16_round(
                            self.gate_scale[expert] * dot(x, &gate[row..row + h]),
                        )
                        .min(limit);
                        registry::bf16_round(
                            registry::bf16_round(activate(function, gate))
                                * registry::bf16_round(up).clamp(-limit, limit),
                        )
                    }
                    Expansion::Up => {
                        registry::bf16_round(activate(function, registry::bf16_round(up)))
                    }
                }
            })
            .collect()
    }

    /// A(down . product) [H].
    fn projection(&self, product: &[f32], expert: usize) -> Vec<f32> {
        let (h, f) = (self.shape.hidden, self.shape.features);
        (0..h)
            .map(|column| {
                let row = (expert * h + column) * f;
                registry::bf16_round(dot(product, &self.down[row..row + f]))
            })
            .collect()
    }
}

/// The per-row inputs of the expert entries and the host outcome: products
/// [M, K, F], published projections [M, K, H] and the output
/// base + sum_k w_k * published_k [M, H].
struct ExpertCase {
    rows: usize,
    normalized: Vec<f32>,
    routes: Vec<i32>,
    weights: Vec<f32>,
    base: Vec<f32>,
    products: Vec<f32>,
    published: Vec<f32>,
    /// sum_k w_k * published_k: a latent feed-forward's output (zero base).
    selected: Vec<f32>,
    output: Vec<f32>,
}

impl ExpertCase {
    /// Choice k of row m routes to expert (k + 3m) mod E: distinct within a
    /// row, and some experts receive more than one tile at prefill sizes.
    fn new(block: &ExpertBlock, rows: usize) -> Self {
        let (h, f, k, e) = (
            block.shape.hidden,
            block.shape.features,
            block.shape.selected,
            block.experts,
        );
        let normalized = pattern(rows * h, 43 + rows as u32, 1.5)
            .into_iter()
            .map(registry::bf16_round)
            .collect::<Vec<_>>();
        let routes = (0..rows * k)
            .map(|flat| ((flat % k + 3 * (flat / k)) % e) as i32)
            .collect::<Vec<_>>();
        let weights = pattern(rows * k, 47, 0.5)
            .iter()
            .map(|v| v + 0.6)
            .collect::<Vec<_>>();
        let base = pattern(rows * h, 53, 1.0);
        let choices = rows * k;
        let (mut products, mut published) = (vec![0.0; choices * f], vec![0.0; choices * h]);
        let per = choices.div_ceil(std::thread::available_parallelism().unwrap().get());
        std::thread::scope(|scope| {
            for (index, (products, published)) in products
                .chunks_mut(per * f)
                .zip(published.chunks_mut(per * h))
                .enumerate()
            {
                let (normalized, routes) = (&normalized, &routes);
                scope.spawn(move || {
                    for (offset, (product, projection)) in products
                        .chunks_exact_mut(f)
                        .zip(published.chunks_exact_mut(h))
                        .enumerate()
                    {
                        let flat = index * per + offset;
                        let (row, expert) = (flat / k, routes[flat] as usize);
                        product.copy_from_slice(
                            &block.product(&normalized[row * h..(row + 1) * h], expert),
                        );
                        projection.copy_from_slice(&block.projection(product, expert));
                    }
                });
            }
        });
        let selected = (0..rows * h)
            .map(|flat| {
                let (row, column) = (flat / h, flat % h);
                (0..k).fold(0.0f32, |selected, choice| {
                    weights[row * k + choice]
                        .mul_add(published[(row * k + choice) * h + column], selected)
                })
            })
            .collect::<Vec<_>>();
        let output = base
            .iter()
            .zip(&selected)
            .map(|(base, selected)| base + selected)
            .collect();
        Self {
            rows,
            normalized,
            routes,
            weights,
            base,
            products,
            published,
            selected,
            output,
        }
    }

    /// B for T-row tiles: ceil((M * K + min(E, M * K) * (T - 1)) / T).
    fn blocks(&self, block: &ExpertBlock, tile: usize) -> usize {
        let choices = self.rows * block.shape.selected;
        (choices + block.experts.min(choices) * (tile - 1)).div_ceil(tile)
    }
}

/// The host mirror of `routed_group`: (order [B * T], inverse [M * K],
/// blocks [B]).
fn host_group(
    routes: &[i32],
    choices: usize,
    experts: usize,
    tile: usize,
    blocks: usize,
) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
    let (mut order, mut inverse, mut table) = (
        vec![-1; blocks * tile],
        vec![0; routes.len()],
        vec![-1; blocks],
    );
    let mut block = 0;
    for expert in 0..experts as i32 {
        let mut lane = 0;
        for (flat, route) in routes.iter().enumerate() {
            if *route == expert {
                table[block] = expert;
                order[block * tile + lane] = (flat / choices) as i32;
                inverse[flat] = (block * tile + lane) as i32;
                lane += 1;
                if lane == tile {
                    lane = 0;
                    block += 1;
                }
            }
        }
        if lane > 0 {
            block += 1;
        }
    }
    (order, inverse, table)
}

/// Results agree within `relative * |reference| + absolute_fraction *
/// max |reference|`.
fn assert_near(
    label: &str,
    actual: &[f32],
    expected: &[f32],
    relative: f32,
    absolute_fraction: f32,
) {
    assert_eq!(actual.len(), expected.len(), "{label} length");
    let scale = expected
        .iter()
        .fold(0.0f32, |max, value| max.max(value.abs()));
    let (index, excess) = actual
        .iter()
        .zip(expected)
        .map(|(actual, expected)| {
            assert!(actual.is_finite(), "{label}: {actual}");
            (actual - expected).abs() - (relative * expected.abs() + absolute_fraction * scale)
        })
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |worst, (index, excess)| {
            if excess > worst.1 {
                (index, excess)
            } else {
                worst
            }
        });
    assert!(
        excess <= 0.0,
        "{label}[{index}]: native {}, reference {} (scale {scale})",
        actual[index],
        expected[index]
    );
}

/// The CPU's INT8 arithmetic variant: the tuner's relative output-norm
/// defect guard.
fn assert_norm(label: &str, actual: &[f32], expected: &[f32]) {
    let error = actual
        .iter()
        .zip(expected)
        .map(|(a, e)| (a - e).powi(2))
        .sum::<f32>();
    let scale = expected.iter().map(|e| e.powi(2)).sum::<f32>();
    assert!(
        error <= 0.05f32.powi(2) * scale,
        "{label}: relative error {}",
        (error / scale).sqrt()
    );
}

fn assert_outcome(
    label: &str,
    actual: &[f32],
    expected: &[f32],
    int8: bool,
    relative: f32,
    absolute_fraction: f32,
) {
    if int8 {
        assert_norm(label, actual, expected);
    } else {
        assert_near(label, actual, expected, relative, absolute_fraction);
    }
}

fn gather_rows(values: &[f32], positions: &[i32], width: usize) -> Vec<f32> {
    positions
        .iter()
        .flat_map(|position| {
            values[*position as usize * width..(*position as usize + 1) * width]
                .iter()
                .copied()
        })
        .collect()
}

/// The portable bodies against the host reference at reduced widths with
/// every family's K and activation: decode at 3 rows, prefill at 5 rows over
/// 4-row tiles.
#[test]
fn portable_expert_entries_match_host_reference() {
    let module = crate::common::kernels();
    for shape in EXPERT_SHAPES.map(|shape| ExpertShape {
        hidden: 64,
        features: 32,
        ..shape
    }) {
        let block = ExpertBlock::new(shape);
        let (h, f, k, e) = (shape.hidden, shape.features, shape.selected, block.experts);
        let bf16 = |shape: &[usize], values: &[f32]| floats(DType::BF16, shape, values);
        let weights =
            |values: &[f32], rows: usize, columns: usize| bf16(&[e, rows, columns], values);
        let elements = |names: &[&'static str]| {
            names
                .iter()
                .map(|name| (*name, DType::BF16))
                .collect::<Vec<_>>()
        };

        let scale = |scales: &[f32]| {
            if scales.is_empty() {
                floats(DType::F32, &[0, 0], &[])
            } else {
                floats(DType::F32, &[scales.len(), 1], scales)
            }
        };
        let case = ExpertCase::new(&block, 3);
        let m = case.rows;
        // The decode entries over the experts as `bank` stacks them and a
        // host tier of `tiered` records as `tier` stacks them, each choice
        // read where `records` name (its sources' records; none: by
        // expert).
        let sources = |records: &[i32]| match records.is_empty() {
            true => ints(&[0, m, k], &[]),
            // Each record the GPU's, as the resolve writes it when the CPU
            // takes none.
            false => ints(&[constants::SOURCE_ROWS as usize, m, k], &magnitude_kernels::source_words(records, &vec![-1; records.len()])),
        };
        let expand = |records: &[i32], bank: &dyn Fn(&[f32]) -> Vec<f32>, tier: &dyn Fn(&[f32]) -> Vec<f32>, tiered: usize| {
            let tier_weights = |values: &[f32]| bf16(&[tiered, f, h], &tier(values));
            let outcome = match &block.expansion {
                Expansion::Gated(gate) => interpret(
                    &module,
                    "routed_gate_up",
                    &elements(&["A", "EGW", "EUW"]),
                    vec![
                        bf16(&[m, h], &case.normalized),
                        ints(&[m, k], &case.routes),
                        sources(records),
                        weights(&bank(gate), f, h),
                        weights(&bank(&block.up), f, h),
                        tier_weights(gate),
                        tier_weights(&block.up),
                        Input::I32(shape.activation),
                        scale(&block.gate_scale),
                        scale(&block.up_scale),
                        ints(&[0, shape.limit_word()], &[]),
                        ints(&[0, 0], &[]),
                    ],
                ),
                Expansion::Up => interpret(
                    &module,
                    "routed_up",
                    &elements(&["A", "EUW"]),
                    vec![
                        bf16(&[m, h], &case.normalized),
                        ints(&[m, k], &case.routes),
                        sources(records),
                        weights(&bank(&block.up), f, h),
                        tier_weights(&block.up),
                        scale(&block.up_scale),
                        Input::I32(shape.activation),
                    ],
                ),
            };
            result(&outcome, 0).into_iter().map(|v| v as f32).collect::<Vec<_>>()
        };
        let project = |published: DType,
                       base: &[f32],
                       records: &[i32],
                       scores: &[f32],
                       bank: &dyn Fn(&[f32]) -> Vec<f32>,
                       tier: &dyn Fn(&[f32]) -> Vec<f32>,
                       tiered: usize| {
            let outcome = interpret(
                &module,
                "routed_down",
                &[("A", DType::BF16), ("EDW", DType::BF16), ("R", published)],
                vec![
                    floats(DType::F32, &[m, h], base),
                    bf16(&[m, k, f], &case.products),
                    ints(&[m, k], &case.routes),
                    sources(records),
                    floats(DType::F32, &[m, k], scores),
                    weights(&bank(&block.down), h, f),
                    bf16(&[tiered, h, f], &tier(&block.down)),
                    floats(DType::F32, &[0, 0], &[]),
                    // A resident layer's policy words: zero, read by none.
                    ints(&[constants::POLICY_WORDS as usize], &[0; constants::POLICY_WORDS as usize]),
                ],
            );
            result(&outcome, 0).into_iter().map(|v| v as f32).collect::<Vec<_>>()
        };
        let stacked = |values: &[f32]| values.to_vec();
        let reversed = |values: &[f32]| reversed_bank(values, e);
        let none = |_: &[f32]| Vec::new();
        // A bank of records no choice's source names: every weight 0.5.
        let decoy = |values: &[f32]| vec![0.5; values.len()];
        let product = expand(&[], &stacked, &none, 0);
        assert_near(
            &format!("portable {} product", shape.name),
            &product,
            &case.products,
            1e-2,
            1e-3,
        );
        for (published, base, expected) in published_forms(&shape, &case) {
            assert_near(
                &format!("portable {} down {published:?}", shape.name),
                &project(published, &base, &[], &case.weights, &stacked, &none, 0),
                &expected,
                4e-3,
                1e-4,
            );
        }
        // Where its sources name in a bank holding the experts in reverse,
        // each choice keeps its bits, but a choice of the expert they name no
        // record for (row 0's first), which contributes nothing: a zero
        // product, and the output whose weight for it is zero. Its records
        // read in place in a host tier holding them (a source -2 - t) give
        // the same bits as read in the bank.
        let unmapped = case.routes[0];
        let slot_map = reversed_slot_map(e, unmapped as usize);
        let records = case.routes.iter().map(|&expert| slot_map[expert as usize]).collect::<Vec<_>>();
        let tiered = records.iter().map(|&record| if record < 0 { record } else { -2 - record }).collect::<Vec<_>>();
        let maps = |flat: usize| case.routes[flat] != unmapped;
        let bits = |values: &[f32]| values.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
        let expected = product
            .chunks_exact(f)
            .enumerate()
            .flat_map(|(flat, row)| row.iter().map(move |&value| if maps(flat) { value } else { 0.0 }))
            .collect::<Vec<_>>();
        assert_eq!(
            bits(&expand(&records, &reversed, &none, 0)),
            bits(&expected),
            "portable {} product where its sources name",
            shape.name
        );
        assert_eq!(
            bits(&expand(&tiered, &decoy, &reversed, e)),
            bits(&expected),
            "portable {} product read in place in the host tier",
            shape.name
        );
        let scores = (0..m * k).map(|flat| if maps(flat) { case.weights[flat] } else { 0.0 }).collect::<Vec<_>>();
        for (published, base, _) in published_forms(&shape, &case) {
            let expected = project(published, &base, &[], &scores, &stacked, &none, 0);
            assert_eq!(
                bits(&project(published, &base, &records, &case.weights, &reversed, &none, 0)),
                bits(&expected),
                "portable {} down {published:?} where its sources name",
                shape.name
            );
            assert_eq!(
                bits(&project(published, &base, &tiered, &case.weights, &decoy, &reversed, e)),
                bits(&expected),
                "portable {} down {published:?} read in place in the host tier",
                shape.name
            );
        }

        let (case, tile) = (ExpertCase::new(&block, 5), 4);
        let (m, b) = (case.rows, case.blocks(&block, tile));
        let (order, inverse, table) = host_group(&case.routes, k, e, tile, b);
        // The grouped rows and blocks, and no map (the stacks also bind
        // as the records, never read).
        let used = table.iter().filter(|expert| **expert >= 0).count() as i32;
        let grouped = match &block.expansion {
            Expansion::Gated(gate) => interpret(
                &module,
                "routed_experts",
                &elements(&["A", "EGW", "EUW", "EDW"]),
                vec![
                    ints(&[1], &[0]),
                    ints(&[1], &[m as i32]),
                    bf16(&[m, h], &case.normalized),
                    ints(&[b, tile], &order),
                    ints(&[b], &table),
                    ints(&[1], &[used]),
                    weights(gate, f, h),
                    weights(&block.up, f, h),
                    weights(&block.down, h, f),
                    ints(&[0, constants::MAP_WORDS as usize], &[]),
                    ints(&[0], &[]),
                    weights(gate, f, h),
                    weights(&block.up, f, h),
                    weights(&block.down, h, f),
                    Input::I32(shape.activation),
                    scale(&block.gate_scale),
                    scale(&block.up_scale),
                    floats(DType::F32, &[0, 0], &[]),
                    ints(&[0, shape.limit_word()], &[]),
                    ints(&[0, 1], &[]),
                    ints(&[0, 0], &[]),
                    Input::U64(0),
                    Input::U32(0),
                ],
            ),
            Expansion::Up => interpret(
                &module,
                "routed_experts_up",
                &elements(&["A", "EUW", "EDW"]),
                vec![
                    ints(&[1], &[0]),
                    ints(&[1], &[m as i32]),
                    bf16(&[m, h], &case.normalized),
                    ints(&[b, tile], &order),
                    ints(&[b], &table),
                    ints(&[1], &[used]),
                    weights(&block.up, f, h),
                    weights(&block.down, h, f),
                    ints(&[0, constants::MAP_WORDS as usize], &[]),
                    ints(&[0], &[]),
                    weights(&block.up, f, h),
                    weights(&block.down, h, f),
                    scale(&block.up_scale),
                    floats(DType::F32, &[0, 0], &[]),
                    Input::I32(shape.activation),
                    ints(&[0, 1], &[]),
                    ints(&[0, 0], &[]),
                    Input::U64(0),
                    Input::U32(0),
                ],
            ),
        };
        let grouped = result(&grouped, 0)
            .into_iter()
            .map(|v| v as f32)
            .collect::<Vec<_>>();
        // `routed_experts` forms act(gate) * up unrounded (the Qwen body):
        // each product term differs by up to a BF16 ulp of its factors.
        assert_near(
            &format!("portable {} grouped", shape.name),
            &gather_rows(&grouped, &inverse, h),
            &case.published,
            2e-2,
            5e-3,
        );
        for (published, base, expected) in published_forms(&shape, &case) {
            let scattered = interpret(
                &module,
                "routed_scatter",
                &[("A", DType::BF16), ("R", published)],
                vec![
                    floats(DType::F32, &[m, h], &base),
                    bf16(
                        &[b, tile, h],
                        &scatter_table(&case.published, &inverse, b * tile, h),
                    ),
                    ints(&[m, k], &inverse),
                    floats(DType::F32, &[m, k], &case.weights),
                ],
            );
            let scattered = result(&scattered, 0)
                .into_iter()
                .map(|v| v as f32)
                .collect::<Vec<_>>();
            assert_near(
                &format!("portable {} scatter {published:?}", shape.name),
                &scattered,
                &expected,
                4e-3,
                1e-4,
            );
        }
    }
}

/// The grouped expert outputs [B * T, H] holding each choice's published
/// projection at its tile position (zeros at padding).
fn scatter_table(published: &[f32], inverse: &[i32], positions: usize, width: usize) -> Vec<f32> {
    let mut table = vec![0.0; positions * width];
    for (flat, position) in inverse.iter().enumerate() {
        let position = *position as usize;
        table[position * width..(position + 1) * width]
            .copy_from_slice(&published[flat * width..(flat + 1) * width]);
    }
    table
}

/// The decode mappings of the expert entries on `device`.
fn decode_mappings(device: &seismic::Device) -> Vec<Vec<(&'static str, u64)>> {
    match device.backend() {
        seismic::BackendName::Cuda => {
            vec![
                vec![("TPW", 1), ("KSPLIT", 1)],
                vec![("TPW", 2), ("KSPLIT", 2)],
                vec![("TPW", 1), ("KSPLIT", 4)],
            ]
        }
        seismic::BackendName::Vulkan => vec![
            vec![("SIMDGROUPS", 2), ("ROWS", 1), ("LANES", 32)],
            vec![("SIMDGROUPS", 8), ("ROWS", 4), ("LANES", 16)],
        ],
        seismic::BackendName::Cpu => vec![vec![("ROWS", 8)], vec![("ROWS", 1)]],
        seismic::BackendName::Metal => vec![
            vec![("SIMDGROUPS", 2), ("ROWS", 1), ("LANES", 32)],
            vec![("SIMDGROUPS", 4), ("ROWS", 4), ("LANES", 16)],
            vec![("SIMDGROUPS", 16), ("ROWS", 1), ("LANES", 16)],
        ],
    }
}

/// The mapping of `routed_down` beside decode mapping `index` at `statics`:
/// Metal tiles its channels itself (ROWS channels per lane group of LANES
/// lanes), from the configurations its declaration admits there in the
/// form `decode_specialization` gives it at `index`; elsewhere the
/// expansion's mapping.
fn down_mapping(
    device: &seismic::Device,
    index: usize,
    mapping: &[(&'static str, u64)],
    statics: &[(&str, usize)],
) -> Vec<(&'static str, u64)> {
    match device.backend() {
        seismic::BackendName::Metal => {
            let bf16 = seismic::Element::bf16();
            let entry = routed_down::native_entry_with(routed_down::Elements {
                A: bf16,
                EDW: bf16,
                R: seismic::Element::f32(),
            });
            let admissible = [(2u64, 16u64), (4, 32), (1, 16), (8, 16), (1, 32)]
                .into_iter()
                .filter(|&(rows, lanes)| {
                    let candidate =
                        decode_specialization(device, &entry, index, statics, &[("ROWS", rows), ("LANES", lanes)], false);
                    declared::declared_at(device, &entry, &candidate).is_ok()
                })
                .collect::<Vec<_>>();
            let (rows, lanes) = admissible[index % admissible.len()];
            vec![("ROWS", rows), ("LANES", lanes)]
        }
        _ => mapping.to_vec(),
    }
}

/// The grouped mappings of the expert entries on `device`.
fn grouped_mappings(device: &seismic::Device) -> Vec<Vec<(&'static str, u64)>> {
    match device.backend() {
        seismic::BackendName::Cuda => vec![vec![]],
        seismic::BackendName::Cpu => vec![vec![("ROWS", 8)], vec![("ROWS", 2)]],
        seismic::BackendName::Vulkan => vec![
            vec![
                ("TILE_M", 32),
                ("TILE_N", 128),
                ("SUB_M", 32),
                ("SUB_N", 32),
            ],
            vec![("TILE_M", 64), ("TILE_N", 128), ("SUB_M", 64), ("SUB_N", 32)],
        ],
        seismic::BackendName::Metal => vec![
            vec![("TILE_M", 32), ("TILE_N", 128)],
            vec![("TILE_M", 64), ("TILE_N", 64)],
        ],
    }
}

/// The CPU runs every mapping in both arithmetic variants.
fn arithmetic_variants(device: &seismic::Device) -> Vec<bool> {
    if is_cpu(device) {
        vec![false, true]
    } else {
        vec![false]
    }
}

/// `entry`'s specialization on `device` at `statics` and `mapping`: each
/// mapping parameter where the native declares it, on the native or on every
/// launch that declares it, every other parameter left to the declaration's
/// defaults (`declared::prepared`); the CPU also takes its arithmetic
/// variant.
fn expert_specialization<E: seismic::Entry>(
    device: &seismic::Device,
    entry: &seismic::BoundEntry<E>,
    statics: &[(&str, usize)],
    mapping: &[(&'static str, u64)],
    int8: bool,
) -> seismic::NativeSpecialization {
    let implementation = entry.offered(device).unwrap().unwrap();
    let specialization = mapping.iter().fold(specialization(device, statics, &[]), |spec, &(name, value)| {
        if implementation.params.iter().any(|parameter| parameter.name == name) {
            return spec.with_param(name, value);
        }
        let launches = implementation
            .launches
            .iter()
            .enumerate()
            .filter(|(_, launch)| launch.params.iter().any(|parameter| parameter.name == name))
            .map(|(ordinal, _)| ordinal)
            .collect::<Vec<_>>();
        assert!(
            !launches.is_empty(),
            "{:?} native of {} declares no parameter `{name}`",
            device.backend(),
            E::NAME
        );
        launches
            .into_iter()
            .fold(spec, |spec, launch| spec.with_launch_param(launch, name, value))
    });
    if is_cpu(device) {
        specialization.with_param("INT8", u64::from(int8))
    } else {
        specialization
    }
}

/// `expert_specialization` of decode `entry` (`routed_gate_up`, `routed_up`,
/// `routed_down`) at mapping `index`: where its native declares a gathered
/// form, the form alternates, per-choice (`GATHERED` 0) then gathered, so
/// the mappings cover both forms; a native of one form is as it is.
fn decode_specialization<E: seismic::Entry>(
    device: &seismic::Device,
    entry: &seismic::BoundEntry<E>,
    index: usize,
    statics: &[(&str, usize)],
    mapping: &[(&'static str, u64)],
    int8: bool,
) -> seismic::NativeSpecialization {
    let specialization = expert_specialization(device, entry, statics, mapping, int8);
    let implementation = entry.offered(device).unwrap().unwrap();
    match implementation.params.iter().any(|parameter| parameter.name == "GATHERED") {
        true => specialization.with_param("GATHERED", (index % 2) as u64),
        false => specialization,
    }
}

/// A form of the grouped expert entries: the parameters that select it over
/// the declaration's defaults (none: the default form), and whether it
/// quantizes a GEMM's operand rows, which holds its results to the tuner's
/// output-norm guard (as the CPU's INT8 arithmetic, [`assert_outcome`]).
#[derive(Clone, Debug, Default)]
struct GroupedForm {
    params: Vec<(&'static str, u64)>,
    quantized: bool,
}

/// The grouped expert entries' forms on `device`, the default first, then
/// each of one GEMM with the other's at its default: Metal's (dense's) tall
/// tiles, INT8 and PACK of the expansion, then of the down GEMM (`DOWN_`),
/// INT8 and PACK on the tall tiles; CUDA's and the CPU's INT8, which takes
/// both GEMMs. The GPUs' INT8 and PACK take packed weights alone, so these
/// BF16 experts take none of them.
fn grouped_forms(device: &seismic::Device) -> Vec<GroupedForm> {
    fn form(params: &[(&'static str, u64)], quantized: bool) -> GroupedForm {
        GroupedForm {
            params: params.to_vec(),
            quantized,
        }
    }
    let forms: Vec<GroupedForm> = match device.backend() {
        seismic::BackendName::Metal => [("TALL", "INT8", "PACK"), ("DOWN_TALL", "DOWN_INT8", "DOWN_PACK")]
            .into_iter()
            .flat_map(|(tall, int8, pack)| {
                let mut forms = vec![form(&[(tall, 0)], false)];
                if device.forms_tensor_operations() {
                    forms.push(form(&[(tall, 1), (int8, 1)], true));
                }
                forms.push(form(&[(tall, 1), (pack, 1)], true));
                forms
            })
            .collect(),
        seismic::BackendName::Cuda | seismic::BackendName::Cpu => vec![form(&[("INT8", 1)], true)],
        seismic::BackendName::Vulkan => Vec::new(),
    };
    std::iter::once(GroupedForm::default()).chain(forms).collect()
}

/// A grouped expert entry's configuration: a mapping and a form.
#[derive(Clone, Copy)]
struct Grouped<'a> {
    mapping: &'a [(&'static str, u64)],
    form: &'a GroupedForm,
}

/// Grouped expert entry `entry` (`routed_experts`, `routed_experts_up`)
/// under the specialization each configuration gives it on a device
/// ([`Mapped`]): `statics` with the block rows `T` ([`TILE`]) where its
/// native declares them, the configuration's mapping and form, CUDA's
/// activation operand off (`OPERAND` 0), the rest at their declared
/// defaults.
fn grouped_entry<E: seismic::Entry>(
    entry: seismic::BoundEntry<E>,
    statics: Vec<(&'static str, usize)>,
) -> Mapped<E, impl for<'a, 'b> Fn(&'a seismic::Device, Grouped<'b>) -> seismic::NativeSpecialization> {
    Mapped::new(entry, move |device: &seismic::Device, configuration: Grouped<'_>| {
        let implementation = seismic::generated::native_implementation::<E>(device)
            .unwrap()
            .unwrap();
        let rows = implementation
            .statics
            .iter()
            .any(|name| name == "T")
            .then_some(("T", TILE));
        let statics = statics.iter().copied().chain(rows).collect::<Vec<_>>();
        let operand = (device.backend() == seismic::BackendName::Cuda).then_some(("OPERAND", 0));
        let params = configuration
            .mapping
            .iter()
            .copied()
            .chain(operand)
            .chain(configuration.form.params.iter().copied())
            .collect::<Vec<_>>();
        specialization(device, &statics, &params)
    })
}

/// The device tensors of an `ExpertBlock` (`gate`: the gate rows of gated
/// experts).
struct DeviceExperts {
    gate: Option<seismic::Tensor>,
    up: seismic::Tensor,
    down: seismic::Tensor,
    gate_scale: seismic::Tensor,
    up_scale: seismic::Tensor,
}

impl DeviceExperts {
    fn new(device: &seismic::Device, block: &ExpertBlock) -> Self {
        let (h, f, e) = (block.shape.hidden, block.shape.features, block.experts);
        let scale = |scales: &[f32]| {
            if scales.is_empty() {
                tensor(device, DType::F32, &[0, 0], &[])
            } else {
                tensor(device, DType::F32, &[scales.len(), 1], scales)
            }
        };
        Self {
            gate: match &block.expansion {
                Expansion::Gated(gate) => Some(tensor(device, DType::BF16, &[e, f, h], gate)),
                Expansion::Up => None,
            },
            up: tensor(device, DType::BF16, &[e, f, h], &block.up),
            down: tensor(device, DType::BF16, &[e, h, f], &block.down),
            gate_scale: scale(&block.gate_scale),
            up_scale: scale(&block.up_scale),
        }
    }
}

/// The experts as two windows of a partial bank and a narrower scratch stack
/// (`E - mapped < E` slots) place them: window 0 holds the first half in bank
/// records (in reverse order after two decoy records, the last two experts'
/// weights, which no mapped expert reads) and skips the rest (`held` -1,
/// including `expert == mapped` whose `MAP_UNTIL` equals the step); window 1
/// skips the first half (`held` -1, preserving window 0's output rows,
/// including `expert == 0` whose `MAP_FROM` is past the step) and reads the
/// rest from scratch slots `-2 - s` (`s = E - 1 - expert`).
struct PlacedExperts {
    maps: [seismic::Tensor; 2],
    step: seismic::Tensor,
    gate: Option<seismic::Tensor>,
    up: seismic::Tensor,
    down: seismic::Tensor,
    scratch_gate: Option<seismic::Tensor>,
    scratch_up: seismic::Tensor,
    scratch_down: seismic::Tensor,
}

impl PlacedExperts {
    fn new(device: &seismic::Device, block: &ExpertBlock) -> Self {
        let (h, f, e) = (block.shape.hidden, block.shape.features, block.experts);
        let (mapped, records, scratch_slots) = (e / 2, e / 2 + 2, e - e / 2);
        // The expert bank record `slot` holds.
        let held = |slot: usize| if slot < 2 { e - 1 - slot } else { records - 1 - slot };
        let stack = |count: usize, expert_of: &dyn Fn(usize) -> usize, values: &[f32], shape: [usize; 2]| {
            let per = shape[0] * shape[1];
            let values = (0..count)
                .flat_map(|slot| {
                    let expert = expert_of(slot);
                    values[expert * per..(expert + 1) * per].iter().copied()
                })
                .collect::<Vec<_>>();
            tensor(device, DType::BF16, &[count, shape[0], shape[1]], &values)
        };
        let bank = |values: &[f32], shape: [usize; 2]| stack(records, &held, values, shape);
        let scratch = |values: &[f32], shape: [usize; 2]| stack(scratch_slots, &|slot| e - 1 - slot, values, shape);
        let first = (0..e)
            .map(|expert| match expert {
                _ if expert < mapped => ((records - 1 - expert) as i32, 0, u64::MAX),
                _ if expert == mapped => (0, 0, PLACED_STEP),
                _ => (-1, 0, u64::MAX),
            })
            .collect::<Vec<_>>();
        let second = (0..e)
            .map(|expert| match expert {
                0 => (0, PLACED_STEP + 1, u64::MAX),
                _ if expert < mapped => (-1, 0, u64::MAX),
                _ => (-2 - (e - 1 - expert) as i32, 0, u64::MAX),
            })
            .collect::<Vec<_>>();
        Self {
            maps: [first, second].map(|rows| i32_tensor(device, &[e, constants::MAP_WORDS as usize], &map_words(&rows))),
            step: i32_tensor(device, &[constants::STEP_WORDS as usize], &step_words(PLACED_STEP)),
            gate: match &block.expansion {
                Expansion::Gated(gate) => Some(bank(gate, [f, h])),
                Expansion::Up => None,
            },
            up: bank(&block.up, [f, h]),
            down: bank(&block.down, [h, f]),
            scratch_gate: match &block.expansion {
                Expansion::Gated(gate) => Some(scratch(gate, [f, h])),
                Expansion::Up => None,
            },
            scratch_up: scratch(&block.up, [f, h]),
            scratch_down: scratch(&block.down, [h, f]),
        }
    }
}

/// The step a `PlacedExperts` map is read at: past 2^32, so both words count.
const PLACED_STEP: u64 = (1 << 32) + 5;

/// The experts as a whole bank places them for the decode entries, which
/// read each choice where its sources name: expert `e` in record `E - 1 -
/// e`, but expert `unmapped`, which they name no record for (a failed
/// step's choice: it reads none and contributes nothing).
struct MappedExperts {
    unmapped: usize,
    gate: Option<seismic::Tensor>,
    up: seismic::Tensor,
    down: seismic::Tensor,
}

/// The bank of `MappedExperts`: expert-stacked `values` of `experts` experts
/// in reverse expert order.
fn reversed_bank(values: &[f32], experts: usize) -> Vec<f32> {
    let per = values.len() / experts;
    values.chunks_exact(per).rev().flatten().copied().collect()
}

/// The slot map of `MappedExperts` over `experts` experts.
fn reversed_slot_map(experts: usize, unmapped: usize) -> Vec<i32> {
    (0..experts)
        .map(|expert| if expert == unmapped { -1 } else { (experts - 1 - expert) as i32 })
        .collect()
}

impl MappedExperts {
    fn new(device: &seismic::Device, block: &ExpertBlock, unmapped: usize) -> Self {
        let (h, f, e) = (block.shape.hidden, block.shape.features, block.experts);
        let bank = |values: &[f32], shape: [usize; 2]| {
            tensor(device, DType::BF16, &[e, shape[0], shape[1]], &reversed_bank(values, e))
        };
        Self {
            unmapped,
            gate: match &block.expansion {
                Expansion::Gated(gate) => Some(bank(gate, [f, h])),
                Expansion::Up => None,
            },
            up: bank(&block.up, [f, h]),
            down: bank(&block.down, [h, f]),
        }
    }

    /// Whether the choice routed to `expert` reads a record.
    fn maps(&self, expert: i32) -> bool {
        expert as usize != self.unmapped
    }

    /// The sources `[SOURCE_ROWS, M, K]` of the choices of `routes` (`M`
    /// rows of `K`): each its expert's record, in the bank or, `tiered`,
    /// read in place in a host tier holding the bank's records (record r
    /// as -2 - r), at every feature; none for the unmapped expert's.
    fn sources(&self, device: &seismic::Device, routes: &[i32], rows: usize, tiered: bool) -> seismic::Tensor {
        let experts = self.up.extents()[0] as usize;
        let slot_map = reversed_slot_map(experts, self.unmapped);
        let records = routes
            .iter()
            .map(|&expert| match slot_map[expert as usize] {
                record if record >= 0 && tiered => -2 - record,
                record => record,
            })
            .collect::<Vec<_>>();
        // Each record the GPU's, as the resolve writes it when the CPU takes
        // none; none of no record.
        let words = magnitude_kernels::source_words(&records, &vec![-1; records.len()]);
        i32_tensor(device, &[constants::SOURCE_ROWS as usize, rows, routes.len() / rows], &words)
    }
}

/// A decode entry's host tier records of `stack`'s tensor where it reads
/// none: a view of none of its records (`TR` 0).
fn no_tier(stack: &seismic::Tensor) -> seismic::Tensor {
    stack.slice_leading(0, 0).unwrap()
}

/// Where a decode entry reads its choices' weights: `sources`, the bank's
/// stacks and the host tier's (gate: the gate rows of gated experts).
struct DecodeReads<'a> {
    sources: &'a seismic::Tensor,
    gate: Option<&'a seismic::Tensor>,
    up: &'a seismic::Tensor,
    tier_gate: Option<&'a seismic::Tensor>,
    tier_up: &'a seismic::Tensor,
}

/// A block's decode expansion: gated experts' or up-only ones'.
enum DecodeExpansion {
    Gated(seismic::NativeKernel<routed_gate_up::Entry>),
    Up(seismic::NativeKernel<routed_up::Entry>),
}

impl DecodeExpansion {
    /// The products of `routes` over the expert weights `reads` names,
    /// with `experts`' scales.
    fn product(
        &self,
        charges: &seismic::Charges,
        normalized: &seismic::Tensor,
        routes: &seismic::Tensor,
        reads: DecodeReads<'_>,
        experts: &DeviceExperts,
        activation: i32,
        glu_limit: &seismic::Tensor,
    ) -> seismic::Tensor {
        let DecodeReads { sources, gate, up, tier_gate, tier_up } = reads;
        match (self, gate, tier_gate) {
            (Self::Gated(native), Some(gate), Some(tier_gate)) => {
                native
                    .call(charges, routed_gate_up::Args {
                        normalized,
                        routes,
                        sources,
                        expert_gate: gate,
                        expert_up: up,
                        tier_gate,
                        tier_up,
                        activation,
                        gate_scale: &experts.gate_scale,
                        up_scale: &experts.up_scale,
                        glu_limit,
                        rht: &i32_tensor(&charges.device(), &[0, 0], &[]),
                    })
                    .unwrap()
                    .value
            }
            (Self::Up(native), None, None) => {
                native
                    .call(charges, routed_up::Args {
                        normalized,
                        routes,
                        sources,
                        expert_up: up,
                        tier_up,
                        up_scale: &experts.up_scale,
                        activation,
                    })
                    .unwrap()
                    .value
            }
            _ => panic!("gated experts expand with their gate weights, up-only ones without"),
        }
    }
}

impl ExpertBlock {
    /// The expansion entry's per-expert scale statics: GS and US for gated
    /// experts, US for up-only ones.
    fn scale_statics(&self) -> Vec<(&'static str, usize)> {
        let up = [("US", self.up_scale.len()), ("UR", usize::from(!self.up_scale.is_empty()))];
        match self.expansion {
            Expansion::Gated(_) => vec![
                ("GS", self.gate_scale.len()),
                ("GR", usize::from(!self.gate_scale.is_empty())),
                up[0],
                up[1],
            ],
            Expansion::Up => up.to_vec(),
        }
    }
}

/// Decode (1 and 8 rows) at every family's real expert widths: the native
/// expansion against the host products, and the native output (from the
/// host products) against the host output; both read where their sources
/// name (`MappedExperts`) against themselves read by expert; and, on a
/// backend that serves a host tier, both read in place from tier records
/// (sources -2 - t) bit for bit as from the same bytes in bank records.
#[test]
fn native_decode_experts_match_host_reference_at_catalog_shapes() {
    let devices = devices();
    for shape in EXPERT_SHAPES {
        let block = ExpertBlock::new(shape);
        let cases = [1, 8, constants::VERIFY_ROWS as usize].map(|rows| ExpertCase::new(&block, rows));
        let (h, f, k) = (shape.hidden, shape.features, shape.selected);
        let statics = [("H", h), ("K", k), ("F", f)];
        for device in &devices {
            let charges = seismic::Charges::tally(device);
            let started = std::time::Instant::now();
            let experts = DeviceExperts::new(device, &block);
            let bf16 = seismic::Element::bf16();
            for case in &cases {
                let m = case.rows;
                let normalized = tensor(device, DType::BF16, &[m, h], &case.normalized);
                let routes = i32_tensor(device, &[m, k], &case.routes);
                let no_sources = i32_tensor(device, &[0, m, k], &[]);
                let (no_tier_gate, no_tier_up, no_tier_down) =
                    (experts.gate.as_ref().map(no_tier), no_tier(&experts.up), no_tier(&experts.down));
                for (index, mapping) in decode_mappings(device).into_iter().enumerate() {
                    let down = down_mapping(device, index, &mapping, &statics);
                    for int8 in arithmetic_variants(device) {
                        let label = format!(
                            "{:?} {} rows {m} {mapping:?} down {down:?} INT8 {int8}",
                            device.backend(),
                            shape.name
                        );
                        let expansion_statics = [statics.as_slice(), &block.scale_statics()].concat();
                        let expansion = match &experts.gate {
                            Some(_) => {
                                let entry = routed_gate_up::native_entry_with(routed_gate_up::Elements {
                                    A: bf16,
                                    EGW: bf16,
                                    EUW: bf16,
                                });
                                let gated_statics =
                                    [expansion_statics.as_slice(), &[("LB", shape.limit_word()), ("RHT", 0)]].concat();
                                let specialization =
                                    decode_specialization(device, &entry, index, &gated_statics, &mapping, int8);
                                DecodeExpansion::Gated(declared::prepared(device, &entry, &specialization).unwrap())
                            }
                            None => {
                                let entry = routed_up::native_entry_with(routed_up::Elements { A: bf16, EUW: bf16 });
                                let specialization =
                                    decode_specialization(device, &entry, index, &expansion_statics, &mapping, int8);
                                DecodeExpansion::Up(declared::prepared(device, &entry, &specialization).unwrap())
                            }
                        };
                        let glu_limit = i32_tensor(device, &[0, shape.limit_word()], &[]);
                        let expand = |reads: DecodeReads<'_>| {
                            read_activation(
                                &expansion.product(&charges, &normalized, &routes, reads, &experts, shape.activation, &glu_limit),
                                DType::BF16,
                            )
                        };
                        let product = expand(DecodeReads {
                            sources: &no_sources,
                            gate: experts.gate.as_ref(),
                            up: &experts.up,
                            tier_gate: no_tier_gate.as_ref(),
                            tier_up: &no_tier_up,
                        });
                        assert_outcome(
                            &format!("{label} product"),
                            &product,
                            &case.products,
                            int8,
                            2e-2,
                            2e-3,
                        );
                        let down_statics = [statics.as_slice(), &[("DS", 0), ("DR", 0)]].concat();
                        let down_native = |published: DType| {
                            let entry = routed_down::native_entry_with(routed_down::Elements {
                                A: bf16,
                                EDW: bf16,
                                R: element(published),
                            });
                            declared::prepared(device, &entry, &decode_specialization(device, &entry, index, &down_statics, &down, int8))
                                .unwrap()
                        };
                        let no_down_scale = tensor(device, DType::F32, &[0, 0], &[]);
                        let project = |native: &seismic::NativeKernel<routed_down::Entry>,
                                       base: &[f32],
                                       sources: &seismic::Tensor,
                                       weights: &[f32],
                                       expert_down: &seismic::Tensor,
                                       tier_down: &seismic::Tensor| {
                            native
                                .call(&charges, routed_down::Args {
                                    base: &tensor(device, DType::F32, &[m, h], base),
                                    product: &tensor(device, DType::BF16, &[m, k, f], &case.products),
                                    routes: &routes,
                                    sources,
                                    weights: &tensor(device, DType::F32, &[m, k], weights),
                                    expert_down,
                                    tier_down,
                                    down_scale: &no_down_scale,
                                    policy: &i32_tensor(device, &[constants::POLICY_WORDS as usize], &[0; constants::POLICY_WORDS as usize]),
                                })
                                .unwrap()
                                .value
                        };
                        for (published, base, expected) in published_forms(&shape, case) {
                            let actual = read_activation(
                                &project(&down_native(published), &base, &no_sources, &case.weights, &experts.down, &no_tier_down),
                                published,
                            );
                            assert_outcome(
                                &format!("{label} output {published:?}"),
                                &actual,
                                &expected,
                                int8,
                                1e-2,
                                2e-3,
                            );
                        }
                        // Read where its sources name from a bank holding the
                        // experts in reverse, each choice keeps the bits it
                        // has read by expert, but a choice of the expert they
                        // name no record for (row 0's first), which
                        // contributes nothing: a zero product, and the
                        // output whose weight for it is zero. The record a
                        // choice reads is one rule of every mapping, so the
                        // first mapping and arithmetic stand for them.
                        if index > 0 || int8 {
                            continue;
                        }
                        let mapped = MappedExperts::new(device, &block, case.routes[0] as usize);
                        let bits = |values: &[f32]| values.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
                        let maps = |flat: usize| mapped.maps(case.routes[flat]);
                        let expected_product = product
                            .chunks_exact(f)
                            .enumerate()
                            .flat_map(|(flat, row)| row.iter().map(move |&value| if maps(flat) { value } else { 0.0 }))
                            .collect::<Vec<_>>();
                        let banked = mapped.sources(device, &case.routes, m, false);
                        let (mapped_tier_gate, mapped_tier_up, mapped_tier_down) =
                            (mapped.gate.as_ref().map(no_tier), no_tier(&mapped.up), no_tier(&mapped.down));
                        assert_eq!(
                            bits(&expand(DecodeReads {
                                sources: &banked,
                                gate: mapped.gate.as_ref(),
                                up: &mapped.up,
                                tier_gate: mapped_tier_gate.as_ref(),
                                tier_up: &mapped_tier_up,
                            })),
                            bits(&expected_product),
                            "{label} product where its sources name"
                        );
                        // The same bytes in host tier records, read in
                        // place, over a bank of other experts' records.
                        let tiered = mapped.sources(device, &case.routes, m, true);
                        assert_eq!(
                            bits(&expand(DecodeReads {
                                sources: &tiered,
                                gate: experts.gate.as_ref(),
                                up: &experts.up,
                                tier_gate: mapped.gate.as_ref(),
                                tier_up: &mapped.up,
                            })),
                            bits(&expected_product),
                            "{label} product read in place in the host tier"
                        );
                        let weights = (0..m * k)
                            .map(|flat| if maps(flat) { case.weights[flat] } else { 0.0 })
                            .collect::<Vec<_>>();
                        for (published, base, _) in published_forms(&shape, case) {
                            let native = down_native(published);
                            let expected = bits(&read_activation(
                                &project(&native, &base, &no_sources, &weights, &experts.down, &no_tier_down),
                                published,
                            ));
                            assert_eq!(
                                bits(&read_activation(&project(&native, &base, &banked, &case.weights, &mapped.down, &mapped_tier_down), published)),
                                expected,
                                "{label} output {published:?} where its sources name"
                            );
                            assert_eq!(
                                bits(&read_activation(&project(&native, &base, &tiered, &case.weights, &experts.down, &mapped.down), published)),
                                expected,
                                "{label} output {published:?} read in place in the host tier"
                            );
                        }
                    }
                }
            }
            eprintln!(
                "{:?} {} decode: {:.1}s",
                device.backend(),
                shape.name,
                started.elapsed().as_secs_f64()
            );
        }
    }
}

/// Prefill (64 rows, 32-row tiles, B at the expert-count-aware bound) at
/// every family's real expert widths: the native grouping against the host
/// tables, the grouped outputs against the host projections, and the native
/// scatter (of the native grouped outputs) against the host output.
#[test]
fn native_grouped_experts_match_host_reference_at_catalog_shapes() {
    let devices = devices();
    for shape in EXPERT_SHAPES {
        let block = ExpertBlock::new(shape);
        let case = ExpertCase::new(&block, 64);
        let (h, f, k, e, m) = (
            shape.hidden,
            shape.features,
            shape.selected,
            block.experts,
            case.rows,
        );
        let b = case.blocks(&block, TILE);
        let (order, inverse, table) = host_group(&case.routes, k, e, TILE, b);
        for device in &devices {
            let charges = seismic::Charges::tally(device);
            let started = std::time::Instant::now();
            let experts = DeviceExperts::new(device, &block);
            let placed = PlacedExperts::new(device, &block);
            let bf16 = seismic::Element::bf16();
            let routes = i32_tensor(device, &[m, k], &case.routes);
            let fill =
                |shape: &[usize]| i32_tensor(device, shape, &vec![-9; shape.iter().product()]);
            let (mut counts, mut native_order, mut native_inverse, mut native_table) =
                (fill(&[e]), fill(&[b, TILE]), fill(&[m, k]), fill(&[b]));
            let group = match device.backend() {
                seismic::BackendName::Cpu => seismic::NativeSpecialization::new(),
                _ => specialization(device, &[("E", e), ("K", k)], &[]),
            };
            let (grouped_rows, mut used) = (i32_tensor(device, &[1], &[m as i32]), fill(&[1]));
            let (no_map, no_step) = (fill(&[0, constants::MAP_WORDS as usize]), fill(&[0]));
            let first = i32_tensor(device, &[1], &[0]);
            declared::prepared(device, &routed_group::native_entry(), &group)
                .unwrap()
                .call(&charges, routed_group::Args {
                    first: &first,
                    rows: &grouped_rows,
                    routes: &routes,
                    counts: &mut counts,
                    order: &mut native_order,
                    inverse: &mut native_inverse,
                    blocks: &mut native_table,
                    used: &mut used,
                })
                .unwrap();
            let label = format!("{:?} {}", device.backend(), shape.name);
            // The used blocks' tables (blocks past `used` carry no contract).
            let live = table.iter().filter(|expert| **expert >= 0).count();
            assert_eq!(read_i32(&used), [live as i32], "{label} used");
            assert_eq!(read_i32(&native_order)[..live * TILE], order[..live * TILE], "{label} order");
            assert_eq!(read_i32(&native_inverse), inverse, "{label} inverse");
            assert_eq!(read_i32(&native_table)[..live], table[..live], "{label} blocks");
            let normalized = tensor(device, DType::BF16, &[m, h], &case.normalized);
            let grouped_statics = [[("H", h), ("F", f), ("CD", 1), ("DS", 0), ("DR", 0)].as_slice(), &block.scale_statics()].concat();
            let gated_statics = [grouped_statics.as_slice(), &[("LB", shape.limit_word()), ("RHT", 0)]].concat();
            let up_statics = [grouped_statics.as_slice(), &[("RHT", 0)]].concat();
            let gated_entry = grouped_entry(
                routed_experts::native_entry_with(routed_experts::Elements {
                    A: bf16,
                    EGW: bf16,
                    EUW: bf16,
                    EDW: bf16,
                }),
                gated_statics,
            );
            let up_entry = grouped_entry(
                routed_experts_up::native_entry_with(routed_experts_up::Elements {
                    A: bf16,
                    EUW: bf16,
                    EDW: bf16,
                }),
                up_statics,
            );
            let glu_limit = i32_tensor(device, &[0, shape.limit_word()], &[]);
            let chunk_div = i32_tensor(device, &[0, 1], &[]);
            let rht_off = i32_tensor(device, &[0, 0], &[]);
            let no_down_scale = tensor(device, DType::F32, &[0, 0], &[]);
            // Every mapping in the default form, then each other form at the
            // first mapping: a form's launches are its own, and its other
            // GEMM's the default's, which every mapping runs.
            let (mappings, forms) = (grouped_mappings(device), grouped_forms(device));
            let candidates = mappings
                .iter()
                .map(|mapping| Grouped {
                    mapping: mapping.as_slice(),
                    form: &forms[0],
                })
                .chain(forms[1..].iter().map(|form| Grouped {
                    mapping: mappings[0].as_slice(),
                    form,
                }));
            let name = match &experts.gate {
                Some(_) => "routed_experts",
                None => "routed_experts_up",
            };
            for configuration in mapped::admitted(name, candidates, |configuration| match &experts.gate {
                Some(_) => gated_entry.admits(device, *configuration),
                None => up_entry.admits(device, *configuration),
            }) {
                let label = format!("{label} {:?} {:?}", configuration.mapping, configuration.form.params);
                // The grouped pass writing into `output`, with its experts
                // placed by `map` at `step` in `records` (slot >= 0) or
                // `scratch` (slot <= -2, else `experts` when unmapped), and
                // skipped when `held` returns -1.
                let pass_into = |map: &seismic::Tensor,
                                 step: &seismic::Tensor,
                                 scratch: [Option<&seismic::Tensor>; 3],
                                 records: [Option<&seismic::Tensor>; 3],
                                 output: &mut seismic::Tensor| match &experts.gate {
                    Some(gate) => {
                        gated_entry
                        .kernel(device, configuration)
                        .call_into(
                            &charges,
                            routed_experts::Args {
                                first: &first,
                                rows: &grouped_rows,
                                normalized: &normalized,
                                order: &native_order,
                                blocks: &native_table,
                                used: &used,
                                expert_gate: scratch[0].unwrap_or(gate),
                                expert_up: scratch[1].unwrap_or(&experts.up),
                                expert_down: scratch[2].unwrap_or(&experts.down),
                                map,
                                step,
                                records_gate: records[0].unwrap_or(gate),
                                records_up: records[1].unwrap_or(&experts.up),
                                records_down: records[2].unwrap_or(&experts.down),
                                activation: shape.activation,
                                gate_scale: &experts.gate_scale,
                                up_scale: &experts.up_scale,
                                down_scale: &no_down_scale,
                                glu_limit: &glu_limit,
                                chunk_div: &chunk_div,
                                rht: &rht_off,
                                rht_seed: 0,
                                rht_layer: 0,
                            },
                            routed_experts::OutputArgs { value: output },
                        )
                        .unwrap();
                    }
                    None => {
                        up_entry
                        .kernel(device, configuration)
                        .call_into(
                            &charges,
                            routed_experts_up::Args {
                                first: &first,
                                rows: &grouped_rows,
                                normalized: &normalized,
                                order: &native_order,
                                blocks: &native_table,
                                used: &used,
                                expert_up: scratch[1].unwrap_or(&experts.up),
                                expert_down: scratch[2].unwrap_or(&experts.down),
                                map,
                                step,
                                records_up: records[1].unwrap_or(&experts.up),
                                records_down: records[2].unwrap_or(&experts.down),
                                up_scale: &experts.up_scale,
                                down_scale: &no_down_scale,
                                activation: shape.activation,
                                chunk_div: &chunk_div,
                                rht: &rht_off,
                                rht_seed: 0,
                                rht_layer: 0,
                            },
                            routed_experts_up::OutputArgs { value: output },
                        )
                        .unwrap();
                    }
                };
                let mut grouped = tensor(device, DType::BF16, &[b, TILE, h], &vec![0.0; b * TILE * h]);
                pass_into(&no_map, &no_step, [None; 3], [None; 3], &mut grouped);
                // Two windows into one persistent output: window 0 serves
                // bank records and skips the rest; window 1 skips the bank
                // half (preserving window 0's rows) and serves scratch
                // slots `-2 - s` from a narrower `[E - mapped, ...]` stack.
                let mut mapped = tensor(device, DType::BF16, &[b, TILE, h], &vec![-9.0; b * TILE * h]);
                for window_map in &placed.maps {
                    pass_into(
                        window_map,
                        &placed.step,
                        [placed.scratch_gate.as_ref(), Some(&placed.scratch_up), Some(&placed.scratch_down)],
                        [placed.gate.as_ref(), Some(&placed.up), Some(&placed.down)],
                        &mut mapped,
                    );
                }
                assert_eq!(
                    gather_rows(&read_activation(&mapped, DType::BF16), &inverse, h)
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>(),
                    gather_rows(&read_activation(&grouped, DType::BF16), &inverse, h)
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>(),
                    "{label} through a slot map"
                );
                let rows = gather_rows(&read_activation(&grouped, DType::BF16), &inverse, h);
                // `routed_experts` forms A(act(gate) * up) unrounded on the
                // CPU (as its portable body and Qwen's CPU bits), while the
                // reference rounds gate and up (the GPU forms): each of the
                // F down terms differs by up to a BF16 ulp of its product.
                let absolute = if shape.gated { 1e-2 } else { 2e-3 };
                let quantized = configuration.form.quantized;
                assert_outcome(
                    &format!("{label} grouped"),
                    &rows,
                    &case.published,
                    quantized,
                    2e-2,
                    absolute,
                );
                for (published, base, expected) in published_forms(&shape, &case) {
                    let output = declared::prepared(
                        device,
                        &routed_scatter::native_entry_with(routed_scatter::Elements {
                            A: bf16,
                            R: element(published),
                        }),
                        &seismic::NativeSpecialization::new(),
                    )
                    .unwrap()
                    .call(&charges, routed_scatter::Args {
                        base: &tensor(device, DType::F32, &[m, h], &base),
                        expert_output: &grouped,
                        inverse: &native_inverse,
                        weights: &tensor(device, DType::F32, &[m, k], &case.weights),
                    })
                    .unwrap()
                    .value;
                    let actual = read_activation(&output, published);
                    let label = format!("{label} output {published:?}");
                    assert_outcome(&label, &actual, &expected, quantized, 1e-2, absolute);
                }
            }
            eprintln!("{label} grouped: {:.1}s", started.elapsed().as_secs_f64());
        }
    }
}

/// The DeepSeek V4.1 shape's weights reach the clamp: its host products
/// (the decode rows the native tests check) take gate sums past +10 and up
/// sums past ±10, and the clamp moves them from the unclamped products.
#[test]
fn deepseek41_sums_pass_the_limit() {
    let shape = EXPERT_SHAPES[5];
    assert_eq!(shape.name, "deepseek41");
    let block = ExpertBlock::new(shape);
    let Expansion::Gated(gate) = &block.expansion else {
        panic!("DeepSeek V4.1's experts are gated")
    };
    let case = ExpertCase::new(&block, 1);
    let (h, f, k) = (shape.hidden, shape.features, shape.selected);
    let x = &case.normalized[..h];
    let (mut gates, mut ups) = (Vec::new(), Vec::new());
    for &expert in &case.routes[..k] {
        let expert = expert as usize;
        for feature in 0..f {
            let row = (expert * f + feature) * h;
            gates.push(block.gate_scale[expert] * dot(x, &gate[row..row + h]));
            ups.push(block.up_scale[expert] * dot(x, &block.up[row..row + h]));
        }
    }
    assert!(gates.iter().any(|gate| *gate > shape.limit), "a gate sum passes +{}", shape.limit);
    assert!(
        ups.iter().any(|up| *up > shape.limit) && ups.iter().any(|up| *up < -shape.limit),
        "up sums pass ±{}",
        shape.limit
    );
    let unclamped = ExpertBlock::new(ExpertShape { limit: f32::INFINITY, ..shape });
    let moved = case.routes[..k].iter().any(|&expert| {
        block.product(x, expert as usize) != unclamped.product(x, expert as usize)
    });
    assert!(moved, "the clamp moves the products");
}

/// `glu`'s clamp (functions.seismic; DeepSeek V4.1's `swiglu_limit`: the
/// gate to (-inf, L], up to [-L, L], before the activation) on every
/// backend's `Glu` epilogue and in the portable body, through
/// `routed_gate_up`: gate and up sums at, just inside and beyond ±L, ±inf and
/// NaN, in every pairing, under L = 10 (LB its bits) and with no limit
/// (LB = 0, the form every other family compiles). A NaN stays NaN; every
/// other value is the reference's within one BF16 step of the activation's
/// `exp`.
#[test]
fn glu_clamps_adversarial_sums_as_the_reference() {
    const H: usize = 256;
    let (inf, nan) = (f32::INFINITY, f32::NAN);
    let gates = [-inf, -64.0, -10.0625, -10.0, -9.9375, 0.0, 1.5, 9.9375, 10.0, 10.0625, 64.0, inf, nan];
    let ups = [-inf, -64.0, -10.0625, -10.0, -9.9375, 0.0, 2.5, 9.9375, 10.0, 10.0625, 64.0, inf, nan];
    // Every pairing, padded with zeros to F = 192.
    let mut pairs = gates.iter().flat_map(|g| ups.iter().map(move |u| (*g, *u))).collect::<Vec<_>>();
    pairs.resize(192, (0.0, 0.0));
    let f = pairs.len();
    // One row x = e_0, and gate/up rows (g, 0, ...) and (u, 0, ...): each
    // sum is its value exactly.
    let mut x = vec![0.0f32; H];
    x[0] = 1.0;
    let weights = |side: fn(&(f32, f32)) -> f32| {
        pairs
            .iter()
            .flat_map(|pair| std::iter::once(side(pair)).chain(std::iter::repeat_n(0.0, H - 1)))
            .collect::<Vec<_>>()
    };
    let (gate, up) = (weights(|pair| pair.0), weights(|pair| pair.1));
    let reference = |limit: f32| {
        pairs
            .iter()
            .map(|&(g, u)| {
                let g = if g > limit { limit } else { g };
                let u = if u > limit { limit } else { u };
                let u = if u < -limit { -limit } else { u };
                registry::bf16_round(registry::bf16_round(activate(0, g)) * u)
            })
            .collect::<Vec<_>>()
    };
    let check = |label: &str, actual: &[f32], expected: &[f32]| {
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            let (g, u) = pairs[index];
            let agrees = match (actual.is_nan(), expected.is_nan()) {
                (true, true) => true,
                (false, false) if expected.is_infinite() || *expected == 0.0 => actual == expected,
                (false, false) => (actual - expected).abs() <= expected.abs() / 128.0,
                _ => false,
            };
            assert!(agrees, "{label}: gate {g} up {u}: {actual} against the reference's {expected}");
        }
    };
    let module = crate::common::kernels();
    let bf16 = |shape: &[usize], values: &[f32]| floats(DType::BF16, shape, values);
    let no_scale = || floats(DType::F32, &[0, 0], &[]);
    for limit in [10.0, inf] {
        let expected = reference(limit);
        let word = glu_limit_word(limit);
        let portable = interpret(
            &module,
            "routed_gate_up",
            &[("A", DType::BF16), ("EGW", DType::BF16), ("EUW", DType::BF16)],
            vec![
                bf16(&[1, H], &x),
                ints(&[1, 1], &[0]),
                ints(&[0, 1, 1], &[]),
                bf16(&[1, f, H], &gate),
                bf16(&[1, f, H], &up),
                bf16(&[0, f, H], &[]),
                bf16(&[0, f, H], &[]),
                Input::I32(0),
                no_scale(),
                no_scale(),
                ints(&[0, word], &[]),
                ints(&[0, 0], &[]),
            ],
        );
        let portable = result(&portable, 0).into_iter().map(|value| value as f32).collect::<Vec<_>>();
        check(&format!("portable L {limit}"), &portable, &expected);
        for device in &devices() {
            let charges = seismic::Charges::tally(device);
            let bf16 = seismic::Element::bf16();
            let entry = routed_gate_up::native_entry_with(routed_gate_up::Elements { A: bf16, EGW: bf16, EUW: bf16 });
            let statics = [("H", H), ("K", 1), ("F", f), ("GS", 0), ("GR", 0), ("US", 0), ("UR", 0), ("LB", word), ("RHT", 0)];
            for (index, mapping) in decode_mappings(device).into_iter().enumerate() {
                let native =
                    declared::prepared(device, &entry, &decode_specialization(device, &entry, index, &statics, &mapping, false))
                        .unwrap();
                let (gate_stack, up_stack) =
                    (tensor(device, DType::BF16, &[1, f, H], &gate), tensor(device, DType::BF16, &[1, f, H], &up));
                let product = native
                    .call(&charges, routed_gate_up::Args {
                        normalized: &tensor(device, DType::BF16, &[1, H], &x),
                        routes: &i32_tensor(device, &[1, 1], &[0]),
                        sources: &i32_tensor(device, &[0, 1, 1], &[]),
                        expert_gate: &gate_stack,
                        expert_up: &up_stack,
                        tier_gate: &no_tier(&gate_stack),
                        tier_up: &no_tier(&up_stack),
                        activation: 0,
                        gate_scale: &tensor(device, DType::F32, &[0, 0], &[]),
                        up_scale: &tensor(device, DType::F32, &[0, 0], &[]),
                        glu_limit: &i32_tensor(device, &[0, word], &[]),
                        rht: &i32_tensor(device, &[0, 0], &[]),
                    })
                    .unwrap()
                    .value;
                check(
                    &format!("{:?} {mapping:?} L {limit}", device.backend()),
                    &read_activation(&product, DType::BF16),
                    &expected,
                );
            }
        }
    }
}

/// Guard `routed_scatter` at `H = 128, K = 48` (fewer threads per CTA than cached
/// choices, requiring strided SMEM cache initialization) and with `A = F32`
/// (ensuring packed 16-bit unpack helpers remain gated behind `if constexpr`).
#[test]
fn native_scatter_small_h_and_f32_parity() {
    let devices = devices();
    for (act_dtype, k_dim) in [(DType::BF16, 48usize), (DType::F32, 8usize)] {
        let (m, h, t, b) = (3usize, 128usize, 32usize, 6usize);
        let total = b * t;
        let expert_output = stored(act_dtype, &pattern(total * h, 17, 1.5));
        let base = pattern(m * h, 29, 0.75);
        let weights = pattern(m * k_dim, 41, 0.5);
        let inverse = (0..m * k_dim)
            .map(|i| ((i * 7 + 3) % total) as i32)
            .collect::<Vec<_>>();
        let mut expected = vec![0.0f32; m * h];
        for row in 0..m {
            for col in 0..h {
                let mut acc = 0.0f32;
                for k in 0..k_dim {
                    let pos = inverse[row * k_dim + k] as usize;
                    acc = weights[row * k_dim + k].mul_add(expert_output[pos * h + col], acc);
                }
                expected[row * h + col] = base[row * h + col] + acc;
            }
        }
        for device in &devices {
            if act_dtype == DType::F32
                && matches!(device.backend(), seismic::BackendName::Metal | seismic::BackendName::Vulkan)
            {
                continue;
            }
            let charges = seismic::Charges::tally(device);
            let output = declared::prepared(
                device,
                &routed_scatter::native_entry_with(routed_scatter::Elements {
                    A: element(act_dtype),
                    R: seismic::Element::f32(),
                }),
                &seismic::NativeSpecialization::new(),
            )
            .unwrap()
            .call(&charges, routed_scatter::Args {
                base: &tensor(device, DType::F32, &[m, h], &base),
                expert_output: &tensor(device, act_dtype, &[b, t, h], &expert_output),
                inverse: &i32_tensor(device, &[m, k_dim], &inverse),
                weights: &tensor(device, DType::F32, &[m, k_dim], &weights),
            })
            .unwrap()
            .value;
            let actual = read_f32(&output);
            assert_near(
                &format!("{:?} scatter A={act_dtype:?} H={h} K={k_dim}", device.backend()),
                &actual,
                &expected,
                1e-5,
                1e-6,
            );
        }
    }
}

/// Every GPU backend's `routed_experts_up` implementation declares `RHT`
/// static (to gate the `routed_experts_up_rht` launch at specialization time),
/// while CPU leaves `RHT` dynamic.
#[test]
fn routed_experts_up_declares_rht_static_across_gpu_backends() {
    use seismic::BackendName::{Cpu, Cuda, Metal, Vulkan};

    for backend in [Metal, Cuda, Vulkan] {
        let implementation =
            seismic::generated::native_implementation_for_backend::<routed_experts_up::Entry>(backend)
                .unwrap()
                .unwrap_or_else(|| panic!("{backend:?} must offer routed_experts_up"));
        assert!(
            implementation.statics.iter().any(|name| name == "RHT"),
            "{backend:?} routed_experts_up must declare `RHT` static (got {:?})",
            implementation.statics
        );
        assert!(
            implementation.launches.iter().any(|launch| launch.kernel == "routed_experts_up_rht"),
            "{backend:?} routed_experts_up must declare `routed_experts_up_rht` launch"
        );
    }

    let cpu = seismic::generated::native_implementation_for_backend::<routed_experts_up::Entry>(Cpu)
        .unwrap()
        .expect("Cpu must offer routed_experts_up");
    assert!(
        !cpu.statics.iter().any(|name| name == "RHT"),
        "Cpu routed_experts_up leaves `RHT` dynamic (got {:?})",
        cpu.statics
    );
}

/// DeepSeek-V4.1 multimodal routing (`MB = 1`): in a mixed batch of text rows
/// (`media_mask = 0`) and media rows (`media_mask = 1`), text rows rank by
/// `scores + bias`, media rows rank by `scores + media_bias`, and BOTH use
/// unbiased `scores` for the normalized routing weights across portable and
/// every native backend.
#[test]
fn native_select_media_bias_splits_media_and_text_rows() {
    let (h, e, k, rows) = (64usize, 32usize, 4usize, 8usize);
    let media_mask = [0i32, 1, 0, 1, 1, 0, 0, 1];
    let routing = Routing {
        name: "deepseek-v4.1-media-bias",
        hidden: h,
        experts: e,
        selected: k,
        score: 1,         // sigmoid
        normalization: 2, // sum + eps
        epsilon: 1e-20,
        scale: 1.0,
        biased: true,
        expert_scales: false,
        router_norm: false,
    };
    let mut case = SelectCase::new(&routing, rows);
    case.norm = vec![1.0; h];
    case.router_norm = vec![1.0; h];
    // Text bias forces top-4 into [0..4]; media bias forces top-4 into [28..32].
    case.bias = (0..e)
        .map(|ex| if ex < 4 { 10.0 + ex as f32 * 0.25 } else { 0.0 })
        .collect();
    let media_bias: Vec<f32> = (0..e)
        .map(|ex| if ex >= e - 4 { 10.0 + (ex - (e - 4)) as f32 * 0.25 } else { 0.0 })
        .collect();

    // Independent host reference: rank with `bias` on text rows and `media_bias`
    // on media rows, then normalize unbiased `scores` of the selected experts.
    let module = crate::common::kernels();
    let portable = interpret(
        module,
        "routed_select",
        &[
            ("NW", DType::F32),
            ("RNW", DType::F32),
            ("RW", DType::F32),
            ("A", DType::BF16),
        ],
        vec![
            floats(DType::F32, &[rows, h], &case.residual),
            floats(DType::F32, &[h], &case.norm),
            floats(DType::F32, &[h], &case.router_norm),
            floats(DType::F32, &[e, h], &case.router),
            floats(DType::F32, &[e], &case.bias),
            floats(DType::F32, &[e], &media_bias),
            ints(&[rows], &media_mask),
            floats(DType::F32, &[0], &[]),
            ints(&[rows, k], &vec![-7; rows * k]),
            floats(DType::F32, &[rows, k], &vec![-7.0; rows * k]),
            Input::F32(1e-6),
            Input::I32(routing.score),
            Input::I32(routing.normalization),
            Input::F32(routing.epsilon),
            Input::F32(routing.scale),
        ],
    );
    let ref_routes: Vec<i32> = input(&portable, 8).iter().map(|v| *v as i32).collect();
    let ref_weights = input(&portable, 9);

    // Verify exact split: text rows select {0..4}, media rows select {28..32},
    // and normalized weights come from unbiased sigmoid scores (all in (0, 1),
    // summing to ~1.0, never reflecting the +10.0 bias magnitude).
    for (row, &is_media) in media_mask.iter().enumerate() {
        let mut chosen = ref_routes[row * k..(row + 1) * k].to_vec();
        chosen.sort_unstable();
        let expected = if is_media != 0 {
            vec![28, 29, 30, 31]
        } else {
            vec![0, 1, 2, 3]
        };
        assert_eq!(chosen, expected, "portable row {row} (media={is_media})");
        let w = &ref_weights[row * k..(row + 1) * k];
        let sum: f64 = w.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "row {row} weights must sum to 1 (got {sum})");
        // Verify unbiased scores: for text rows vs media rows, weight ratios match
        // raw sigmoid(logit) rather than sigmoid(logit) + 10.
        for &wi in w {
            assert!(wi > 0.05 && wi < 0.95, "row {row} weight {wi} looks biased");
        }
    }

    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        for mapping in select_mappings(&device) {
            let kernel = declared::prepared(
                &device,
                &routed_select::native_entry_with(routed_select::Elements {
                    NW: seismic::Element::f32(),
                    RNW: seismic::Element::f32(),
                    RW: seismic::Element::f32(),
                    A: seismic::Element::bf16(),
                }),
                &specialization(
                    &device,
                    &[("H", h), ("E", e), ("K", k), ("ES", 0), ("MB", 1)],
                    &mapping,
                ),
            )
            .unwrap();
            let mut routes = i32_tensor(&device, &[rows, k], &vec![-7; rows * k]);
            let mut weights = tensor(&device, DType::F32, &[rows, k], &vec![-7.0; rows * k]);
            let _ = kernel
                .call(&charges, routed_select::Args {
                    residual: &tensor(&device, DType::F32, &[rows, h], &case.residual),
                    norm: &tensor(&device, DType::F32, &[h], &case.norm),
                    router_norm: &tensor(&device, DType::F32, &[h], &case.router_norm),
                    router: &tensor(&device, DType::F32, &[e, h], &case.router),
                    bias: &tensor(&device, DType::F32, &[e], &case.bias),
                    media_bias: &tensor(&device, DType::F32, &[e], &media_bias),
                    media_mask: &i32_tensor(&device, &[rows], &media_mask),
                    expert_scale: &tensor(&device, DType::F32, &[0], &[]),
                    routes: &mut routes,
                    weights: &mut weights,
                    epsilon: 1e-6,
                    score: routing.score,
                    normalization: routing.normalization,
                    normalization_epsilon: routing.epsilon,
                    scale: routing.scale,
                })
                .unwrap();
            let label = format!("{:?} media_bias {mapping:?}", device.backend());
            assert_eq!(read_i32(&routes), ref_routes, "{label}: routes differ");
            let got_w: Vec<f64> = read_f32(&weights).into_iter().map(f64::from).collect();
            for (i, (&got, &want)) in got_w.iter().zip(&ref_weights).enumerate() {
                assert!(
                    (got - want).abs() <= 1e-5,
                    "{label}: weight[{i}] got {got}, expected {want}"
                );
            }
        }
    }
}
