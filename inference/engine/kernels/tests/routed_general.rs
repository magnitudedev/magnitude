//! Catalog routing, expert placement and decode/prefill publication.
//! Independent numerical references keep the decision and arithmetic checks.
#![allow(clippy::disallowed_methods, reason = "host references use scoped workers")]
mod common {
    pub mod bound;
}
mod decision;
#[path = "common/evaluate.rs"]
mod evaluate;
#[path = "common/grouped.rs"]
mod grouped;
#[path = "common/tensors.rs"]
mod tensors;
use magnitude_kernels::entries::{
    routed_down, routed_experts, routed_experts_up, routed_gate_up, routed_scatter, routed_select, routed_up,
};
use routed_select::{RouterScore, WeightNorm};
use seismic::{
    kernel::{CertifiedTensor, F32Bits},
    Device, Element, PrecisionContract, Tensor,
};
use seismic_lang::{registry, types::DType};
use tensors::*;
/// One family's routing: hidden H, experts E, selected K, score function,
/// normalization and its ε, post-scale, and whether it has a selection bias,
/// per-expert scales and its own router norm.
#[derive(Clone, Copy)]
struct Routing {
    name: &'static str,
    hidden: usize,
    experts: usize,
    selected: usize,
    score: RouterScore,
    normalization: WeightNorm,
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
        score: RouterScore::Sigmoid,
        normalization: WeightNorm::MaxEps,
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
        score: RouterScore::Sigmoid,
        normalization: WeightNorm::MaxEps,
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
        score: RouterScore::Softmax,
        normalization: WeightNorm::MaxEps,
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
        score: RouterScore::Sigmoid,
        normalization: WeightNorm::MaxEps,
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
        score: RouterScore::Sigmoid,
        normalization: WeightNorm::MaxEps,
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
        score: RouterScore::Sigmoid,
        normalization: WeightNorm::MaxEps,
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
        score: RouterScore::Softmax,
        normalization: WeightNorm::Sum,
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
        score: RouterScore::SqrtSoftplus,
        normalization: WeightNorm::SumEps,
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
        let norm = pattern(h, 11, 0.5).iter().map(|v| v + 1.0).collect::<Vec<_>>();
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
                let inverse =
                    1.0 / (row.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / h as f64 + 1e-6).sqrt();
                row.iter().zip(norm).map(move |(x, w)| {
                    f64::from(registry::bf16_round(
                        (f64::from(*x) * inverse * f64::from(*w)) as f32,
                    ))
                })
            })
            .collect::<Vec<_>>()
    };
    let (normalized, router_rows) = (rms(&case.norm), rms(&case.router_norm));
    let (mut routes, mut weights, mut ranked) = (vec![0; m * k], vec![0.0; m * k], Vec::with_capacity(m * e));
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
                    let (x, w) = (
                        router_rows[row * h + j],
                        f64::from(case.router[expert * h + j]).abs(),
                    );
                    flips += 2.0
                        * (common::bound::Float::Bf16.unit() * x.abs()
                            + common::bound::Float::Bf16.underflow())
                        * w;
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
                    RouterScore::Softmax => {
                        let s = (logit - maximum).exp() / total;
                        (s, s * (scale + widest))
                    }
                    RouterScore::Sigmoid => {
                        let s = 1.0 / (1.0 + (-logit).exp());
                        (s, s * (1.0 - s) * scale)
                    }
                    RouterScore::SqrtSoftplus => {
                        let softplus = logit.max(0.0) + (-logit.abs()).exp().ln_1p();
                        let sigmoid = 1.0 / (1.0 + (-logit).exp());
                        (softplus.sqrt(), sigmoid / (2.0 * softplus.sqrt()) * scale)
                    }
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
        order.sort_by(|a, b| {
            row_ranked[*b]
                .value
                .total_cmp(&row_ranked[*a].value)
                .then(b.cmp(a))
        });
        for (rank, expert) in order[..k].iter().enumerate() {
            routes[row * k + k - 1 - rank] = *expert as i32;
            weights[row * k + k - 1 - rank] = scores[*expert];
        }
        let denominator = weights[row * k..(row + 1) * k].iter().sum::<f64>();
        for slot in 0..k {
            let divisor = match routing.normalization {
                WeightNorm::None => 1.0,
                WeightNorm::Sum => denominator,
                WeightNorm::SumEps => denominator + f64::from(routing.epsilon),
                WeightNorm::MaxEps => denominator.max(f64::from(routing.epsilon)),
            };
            let expert = routes[row * k + slot] as usize;
            weights[row * k + slot] = weights[row * k + slot] / divisor
                * f64::from(routing.scale)
                * case
                    .expert_scale
                    .get(expert)
                    .map_or(1.0, |scale| f64::from(*scale));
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

/// Checks a selection (compiled) against the host reference: slot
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
                let at = (0..k).find(|s| reference.routes[row * k + s] == expert).unwrap();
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

fn select(
    device: &Device,
    routing: &Routing,
    case: &SelectCase,
    dtype: DType,
) -> (Vec<i32>, Vec<f64>, Vec<f64>) {
    let (m, h, e, k) = (
        case.rows as u64,
        routing.hidden as u64,
        routing.experts as u64,
        routing.selected as u64,
    );
    let nw = element(dtype);
    let mut routes = u32_tensor(device, &[m, k], &vec![0; (m * k) as usize]);
    let mut weights = f32_tensor(device, &[m, k], &vec![f32::NAN; (m * k) as usize]);
    let mut normalized = tensor(device, DType::BF16, &[m, h], &vec![f32::NAN; (m * h) as usize]);
    let bias = routing.biased.then(|| f32_tensor(device, &[e], &case.bias));
    let scale = routing
        .expert_scales
        .then(|| f32_tensor(device, &[e], &case.expert_scale));
    device
        .prepare_kernel::<routed_select::Entry>(&routed_select::Spec {
            k: u32::try_from(k).unwrap(),
            a: Element::bf16(),
            nw,
            rnw: nw,
            rw: nw,
            score: routing.score,
            norm_kind: routing.normalization,
            has_norm: true,
            has_router_norm: true,
            has_bias: routing.biased,
            has_media_bias: false,
            has_media_mask: false,
            has_expert_scale: routing.expert_scales,
            precision: PrecisionContract::Exact,
        })
        .unwrap()
        .dispatch_in_place(&routed_select::Args {
            residual: &f32_tensor(device, &[m, h], &case.residual),
            norm: Some(&tensor(device, dtype, &[h], &case.norm)),
            router_norm: Some(&tensor(device, dtype, &[h], &case.router_norm)),
            router: &tensor(device, dtype, &[e, h], &case.router),
            bias: bias.as_ref(),
            media_bias: None,
            media_mask: None,
            expert_scale: scale.as_ref(),
            eps: 1e-6,
            norm_eps: routing.epsilon,
            scale: routing.scale,
            normalized: &mut normalized,
            routes: &mut routes,
            weights: &mut weights,
        })
        .unwrap();
    (
        read_u32(&routes).into_iter().map(|x| x as i32).collect(),
        read_f32(&weights).into_iter().map(f64::from).collect(),
        read_floats(DType::BF16, &normalized)
            .into_iter()
            .map(f64::from)
            .collect(),
    )
}

fn check_routing(routing: Routing, rows: usize, dtype: DType) {
    let mut case = SelectCase::new(&routing, rows);
    case.norm = stored(dtype, &case.norm);
    case.router_norm = stored(dtype, &case.router_norm);
    case.router = stored(dtype, &case.router);
    let reference = host_select(&routing, &case);
    for device in &seismic_native_tests::every_device() {
        let (routes, weights, normalized) = select(device, &routing, &case, dtype);
        assert!(
            weights.iter().all(|w| w.is_finite()),
            "{} returned a non-finite weight",
            routing.name
        );
        assert_selection(routing.name, &routing, &reference, &routes, &weights, &normalized);
    }
}

#[test]
fn catalog_selection_matches_host_reference() {
    for routing in ROUTINGS {
        for rows in SELECT_ROWS {
            check_routing(routing, rows, DType::F32);
            check_routing(
                Routing {
                    hidden: 256,
                    ..routing
                },
                rows,
                DType::F32,
            );
        }
    }
}

#[test]
fn glm53_flash_bf16_selection_and_repeated_zero_ties() {
    let routing = Routing {
        name: "glm-5.3-flash",
        hidden: 4096,
        experts: 288,
        selected: 8,
        score: RouterScore::Sigmoid,
        normalization: WeightNorm::SumEps,
        epsilon: f32::from_bits(507_307_272),
        scale: f32::from_bits(1_075_838_976),
        biased: true,
        expert_scales: false,
        router_norm: false,
    };
    let row_counts = [1, 8, 16, 64, 512];

    for rows in row_counts {
        check_routing(routing, rows, DType::BF16);
    }
    for rows in [1, 16] {
        let mut case = SelectCase::new(&routing, rows);
        case.norm.fill(0.);
        case.router_norm.fill(0.);
        case.router.fill(0.);
        case.bias.fill(0.);
        case.residual.fill(1.);
        let expected = (routing.experts - routing.selected..routing.experts)
            .map(|x| x as i32)
            .collect::<Vec<_>>()
            .repeat(rows);
        for device in &seismic_native_tests::every_device() {
            for _ in 0..10 {
                let (ids, weights, x) = select(device, &routing, &case, DType::BF16);
                assert_eq!(ids, expected);
                assert!(weights.iter().all(|x| x.is_finite()));
                assert!(x.iter().all(|&v| v == 0.));
            }
        }
    }
}

#[test]
fn select_ranks_ties_to_the_higher_expert() {
    let routing = Routing {
        hidden: 256,
        ..ROUTINGS[1]
    };
    let case = SelectCase::new(&routing, 1);

    for device in &seismic_native_tests::every_device() {
        let (routes, weights, _) = select(device, &routing, &case, DType::F32);
        let slot = |expert: i32| {
            routes
                .iter()
                .position(|r| *r == expert)
                .expect("the tied experts are selected")
        };
        let (high, low) = (slot(21), slot(5));
        // Rank r is stored at slot K - 1 - r: the higher expert ranks first.
        assert!(high > low, "expert 21 must precede expert 5: routes {routes:?}");
        assert_eq!(weights[high], weights[low], "tied experts carry equal weights");
    }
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
        let latent = case.selected.iter().map(|v| registry::bf16_round(*v)).collect();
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
    x.iter().zip(w).fold(0.0f32, |total, (x, w)| x.mul_add(*w, total))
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

    /// A(act(min(A(gs[e] * gate), L)) * clamp(A(us[e] * up), -L, L)) or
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
                        let gate =
                            registry::bf16_round(self.gate_scale[expert] * dot(x, &gate[row..row + h]))
                                .min(limit);
                        registry::bf16_round(
                            activate(function, gate) * registry::bf16_round(up).clamp(-limit, limit),
                        )
                    }
                    Expansion::Up => registry::bf16_round(activate(function, registry::bf16_round(up))),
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
                        product.copy_from_slice(&block.product(&normalized[row * h..(row + 1) * h], expert));
                        projection.copy_from_slice(&block.projection(product, expert));
                    }
                });
            }
        });
        let selected = (0..rows * h)
            .map(|flat| {
                let (row, column) = (flat / h, flat % h);
                (0..k).fold(0.0f32, |selected, choice| {
                    weights[row * k + choice].mul_add(published[(row * k + choice) * h + column], selected)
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
    let (mut order, mut inverse, mut table) =
        (vec![-1; blocks * tile], vec![0; routes.len()], vec![-1; blocks]);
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
fn assert_near(label: &str, actual: &[f32], expected: &[f32], relative: f32, absolute_fraction: f32) {
    assert_eq!(actual.len(), expected.len(), "{label} length");
    let scale = expected.iter().fold(0.0f32, |max, value| max.max(value.abs()));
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
        "{label}[{index}]: actual {}, reference {} (scale {scale})",
        actual[index],
        expected[index]
    );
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

/// Physical order is independent of logical expert identity. Keeping scales
/// indexed by logical expert exposes any accidental slot-based lookup.
struct Weights {
    gate: Option<Tensor>,
    up: Tensor,
    down: Tensor,
}

impl Weights {
    fn upload(device: &Device, block: &ExpertBlock, reverse: bool) -> Self {
        let (e, h, f) = (
            block.experts as u64,
            block.shape.hidden as u64,
            block.shape.features as u64,
        );
        let upload = |shape: &[u64], values: &[f32]| {
            if reverse {
                let reversed = values
                    .chunks_exact((h * f) as usize)
                    .rev()
                    .flatten()
                    .copied()
                    .collect::<Vec<_>>();
                tensor(device, DType::BF16, shape, &reversed)
            } else {
                tensor(device, DType::BF16, shape, values)
            }
        };
        let gate = match &block.expansion {
            Expansion::Gated(values) => Some(upload(&[e, f, h], values)),
            Expansion::Up => None,
        };
        Self {
            gate,
            up: upload(&[e, f, h], &block.up),
            down: upload(&[e, h, f], &block.down),
        }
    }
}

fn limit(value: f32) -> Option<F32Bits> {
    value.is_finite().then(|| F32Bits::from_f32(value))
}

fn decode(
    device: &Device,
    block: &ExpertBlock,
    case: &ExpertCase,
    resident: &Weights,
    reverse: Option<&Weights>,
) -> Vec<Vec<u8>> {
    let shape = block.shape;
    let (e, h, f, k, m) = (
        block.experts as u64,
        shape.hidden as u64,
        shape.features as u64,
        shape.selected as u64,
        case.rows as u64,
    );
    let a = Element::bf16();
    let bank = reverse.unwrap_or(resident);
    let tier = reverse.map(|_| resident);
    let has_tier = tier.is_some();
    let normalized = tensor(device, DType::BF16, &[m, h], &case.normalized);
    let routes = u32_tensor(
        device,
        &[m, k],
        &case.routes.iter().map(|&x| x as u32).collect::<Vec<_>>(),
    );
    let source_ids = case
        .routes
        .iter()
        .map(|&id| {
            if !has_tier {
                id
            } else if id == case.routes[0] {
                -2 - id
            } else {
                e as i32 - 1 - id
            }
        })
        .collect::<Vec<_>>();
    let sources = i32_tensor(device, &[m, k], &source_ids);
    let up_scale = f32_tensor(device, &[e], &block.up_scale);
    let mut product = tensor(
        device,
        DType::BF16,
        &[m, k, f],
        &vec![f32::NAN; case.products.len()],
    );
    let dims: &[(&'static str, u64)] = if has_tier { &[] } else { &[("TR", 0)] };
    if let Some(gate) = &bank.gate {
        let act = match shape.activation {
            0 => routed_gate_up::GluActivation::Silu,
            1 => routed_gate_up::GluActivation::Gelu,
            _ => unreachable!(),
        };
        device
            .prepare_kernel::<routed_gate_up::Entry>(&routed_gate_up::Spec {
                act,
                glu_limit: limit(shape.limit),
                gate_cap: None,
                up_cap: None,
                a,
                egw: a,
                euw: a,
                has_tier_gate: has_tier,
                has_tier_up: has_tier,
                has_gate_scale: true,
                has_up_scale: true,
                precision: PrecisionContract::Exact,
            })
            .unwrap()
            .dispatch_with_dims(
                &routed_gate_up::Args {
                    normalized: &normalized,
                    routes: CertifiedTensor::host(&routes),
                    sources: CertifiedTensor::host(&sources),
                    expert_gate: gate,
                    expert_up: &bank.up,
                    tier_gate: tier.and_then(|w| w.gate.as_ref()),
                    tier_up: tier.map(|w| &w.up),
                    gate_scale: Some(&f32_tensor(device, &[e], &block.gate_scale)),
                    up_scale: Some(&up_scale),
                    product: &mut product,
                },
                &Default::default(),
                dims,
            )
            .unwrap();
    } else {
        device
            .prepare_kernel::<routed_up::Entry>(&routed_up::Spec {
                act: routed_up::UpActivation::Relu2,
                a,
                euw: a,
                has_tier_up: has_tier,
                has_up_scale: true,
                precision: PrecisionContract::Exact,
            })
            .unwrap()
            .dispatch_with_dims(
                &routed_up::Args {
                    normalized: &normalized,
                    routes: CertifiedTensor::host(&routes),
                    sources: CertifiedTensor::host(&sources),
                    expert_up: &bank.up,
                    tier_up: tier.map(|w| &w.up),
                    up_scale: Some(&up_scale),
                    product: &mut product,
                },
                &Default::default(),
                dims,
            )
            .unwrap();
    }
    assert_near(
        shape.name,
        &read_floats(DType::BF16, &product),
        &case.products,
        2e-2,
        2e-3,
    );
    let mut observed = vec![product.read_to_host().unwrap()];
    for (dtype, base, expected) in published_forms(&shape, case) {
        let mut out = tensor(device, dtype, &[m, h], &vec![f32::NAN; base.len()]);
        device
            .prepare_kernel::<routed_down::Entry>(&routed_down::Spec {
                a,
                r: element(dtype),
                edw: a,
                has_tier_down: has_tier,
                precision: PrecisionContract::Exact,
            })
            .unwrap()
            .dispatch_with_dims(
                &routed_down::Args {
                    base: &f32_tensor(device, &[m, h], &base),
                    product: &product,
                    sources: CertifiedTensor::host(&sources),
                    weights: &f32_tensor(device, &[m, k], &case.weights),
                    expert_down: &bank.down,
                    tier_down: tier.map(|w| &w.down),
                    out: &mut out,
                },
                &Default::default(),
                dims,
            )
            .unwrap();
        assert_near(shape.name, &read_floats(dtype, &out), &expected, 1e-2, 2e-3);
        observed.push(out.read_to_host().unwrap());
    }
    observed
}

fn scatter(
    device: &Device,
    output: &Tensor,
    inverse: &[i32],
    used: u32,
    base: &[f32],
    weights: &[f32],
    rows: usize,
    dtype: DType,
) -> Vec<f32> {
    let (m, k, h) = (
        rows as u64,
        (inverse.len() / rows) as u64,
        (base.len() / rows) as u64,
    );
    let mut out = tensor(device, dtype, &[m, h], &vec![f32::NAN; base.len()]);
    device
        .prepare_kernel::<routed_scatter::Entry>(&routed_scatter::Spec {
            a: output.element(),
            r: element(dtype),
            precision: PrecisionContract::Exact,
        })
        .unwrap()
        .dispatch_in_place(&routed_scatter::Args {
            base: &f32_tensor(device, &[m, h], base),
            expert_output: output,
            inverse: CertifiedTensor::host(&i32_tensor(device, &[m, k], inverse)),
            used: &u32_tensor(device, &[1], &[used]),
            weights: &f32_tensor(device, &[m, k], weights),
            out: &mut out,
        })
        .unwrap();
    read_floats(dtype, &out)
}

fn prefill(
    device: &Device,
    block: &ExpertBlock,
    case: &ExpertCase,
    resident: &Weights,
    reverse: &Weights,
    tile: usize,
) {
    let shape = block.shape;
    let b = case.blocks(block, tile);
    let tables = grouped::run(
        device,
        &case.routes,
        shape.selected,
        block.experts,
        tile,
        b,
        0..case.rows,
    )
    .unwrap();
    let (order, inverse, table) = host_group(&case.routes, shape.selected, block.experts, tile, b);
    let live = table.iter().take_while(|&&id| id >= 0).count();
    assert_eq!(tables.used as usize, live);
    assert_eq!(tables.order, order);
    assert_eq!(tables.inverse, inverse);
    assert_eq!(
        tables.blocks[..live],
        table[..live].iter().map(|&id| id as u32).collect::<Vec<_>>()
    );
    let (e, h, m) = (block.experts as u64, shape.hidden as u64, case.rows as u64);
    let a = Element::bf16();
    let normalized = tensor(device, DType::BF16, &[m, h], &case.normalized);
    let blocks = u32_tensor(device, &[b as u64], &tables.blocks);
    let order = i32_tensor(device, &[b as u64, tile as u64], &order);
    let used = u32_tensor(device, &[1], &[tables.used]);
    let up_scale = f32_tensor(device, &[e], &block.up_scale);
    let project = |placement: Vec<i32>, out: &mut Tensor| {
        let placement = i32_tensor(device, &[e], &placement);
        if let Some(gate) = &resident.gate {
            let act = match shape.activation {
                0 => routed_experts::GluActivation::Silu,
                1 => routed_experts::GluActivation::Gelu,
                _ => unreachable!(),
            };
            device
                .prepare_kernel::<routed_experts::Entry>(&routed_experts::Spec {
                    act,
                    glu_limit: limit(shape.limit),
                    gate_cap: None,
                    up_cap: None,
                    a,
                    egw: a,
                    euw: a,
                    edw: a,
                    has_records_gate: true,
                    has_records_up: true,
                    has_records_down: true,
                    has_gate_scale: true,
                    has_up_scale: true,
                    precision: PrecisionContract::Exact,
                })
                .unwrap()
                .dispatch_in_place(&routed_experts::Args {
                    normalized: &normalized,
                    order: CertifiedTensor::host(&order),
                    blocks: CertifiedTensor::host(&blocks),
                    used: &used,
                    placement: CertifiedTensor::host(&placement),
                    expert_gate: gate,
                    expert_up: &resident.up,
                    expert_down: &resident.down,
                    records_gate: reverse.gate.as_ref(),
                    records_up: Some(&reverse.up),
                    records_down: Some(&reverse.down),
                    gate_scale: Some(&f32_tensor(device, &[e], &block.gate_scale)),
                    up_scale: Some(&up_scale),
                    out,
                })
                .unwrap();
        } else {
            device
                .prepare_kernel::<routed_experts_up::Entry>(&routed_experts_up::Spec {
                    act: routed_experts_up::UpActivation::Relu2,
                    use_rht: false,
                    a,
                    euw: a,
                    edw: a,
                    has_records_up: true,
                    has_records_down: true,
                    has_up_scale: true,
                    precision: PrecisionContract::Exact,
                })
                .unwrap()
                .dispatch_in_place(&routed_experts_up::Args {
                    normalized: &normalized,
                    order: CertifiedTensor::host(&order),
                    blocks: CertifiedTensor::host(&blocks),
                    used: &used,
                    placement: CertifiedTensor::host(&placement),
                    expert_up: &resident.up,
                    expert_down: &resident.down,
                    records_up: Some(&reverse.up),
                    records_down: Some(&reverse.down),
                    up_scale: Some(&up_scale),
                    rht_seed: 0,
                    rht_layer: 0,
                    out,
                })
                .unwrap();
        }
    };
    let empty = || {
        tensor(
            device,
            DType::BF16,
            &[b as u64, tile as u64, h],
            &vec![f32::NAN; b * tile * shape.hidden],
        )
    };
    let mut all = empty();
    project((0..e as i32).map(|i| -2 - i).collect(), &mut all);
    let mut windows = empty();
    for parity in [0, 1] {
        project(
            (0..e as i32)
                .map(|i| if i % 2 == parity { e as i32 - 1 - i } else { -1 })
                .collect(),
            &mut windows,
        );
    }
    assert_eq!(
        all.read_to_host().unwrap(),
        windows.read_to_host().unwrap(),
        "split bank reads changed the grouped outputs"
    );
    let absolute = if shape.gated { 1e-2 } else { 2e-3 };
    let active = gather_rows(&read_floats(DType::BF16, &all), &inverse, shape.hidden);
    assert_near(shape.name, &active, &case.published, 2e-2, absolute);
    for (dtype, base, expected) in published_forms(&shape, case) {
        let actual = scatter(
            device,
            &all,
            &inverse,
            tables.used,
            &base,
            &case.weights,
            case.rows,
            dtype,
        );
        assert_near(shape.name, &actual, &expected, 1e-2, absolute);
    }
}

#[test]
fn decode_and_prefill_preserve_catalog_widths_activations_and_placements() {
    let devices = seismic_native_tests::every_device();
    for original in EXPERT_SHAPES {
        for (shape, rows, tile, prefill_rows) in [
            (
                ExpertShape {
                    hidden: 64,
                    features: 32,
                    ..original
                },
                &[3usize][..],
                4,
                5,
            ),
            (original, &[1, 8, 16][..], TILE, 64),
        ] {
            let block = ExpertBlock::new(shape);
            let cases = rows
                .iter()
                .map(|&m| ExpertCase::new(&block, m))
                .collect::<Vec<_>>();
            let grouped_case = ExpertCase::new(&block, prefill_rows);
            for device in &devices {
                let resident = Weights::upload(device, &block, false);
                let reverse = Weights::upload(device, &block, true);
                for case in &cases {
                    let expected = decode(device, &block, case, &resident, None);
                    let actual = decode(device, &block, case, &resident, Some(&reverse));
                    for (a, b) in expected.iter().zip(&actual) {
                        assert!(
                            a == b,
                            "{} physical placement altered a decode result",
                            shape.name
                        );
                    }
                }
                prefill(device, &block, &grouped_case, &resident, &reverse, tile);
            }
        }
    }
}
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
    assert!(
        gates.iter().any(|gate| *gate > shape.limit),
        "a gate sum passes +{}",
        shape.limit
    );
    assert!(
        ups.iter().any(|up| *up > shape.limit) && ups.iter().any(|up| *up < -shape.limit),
        "up sums pass ±{}",
        shape.limit
    );

    let moved = gates.iter().zip(&ups).any(|(&g, &u)| {
        let g = registry::bf16_round(g);
        let u = registry::bf16_round(u);
        registry::bf16_round(activate(0, g) * u)
            != registry::bf16_round(activate(0, g.min(shape.limit)) * u.clamp(-shape.limit, shape.limit))
    });
    assert!(moved, "clamping must change a published product");
}
#[test]
fn glu_clamps_adversarial_sums_as_the_reference() {
    const H: usize = 256;
    let (inf, nan) = (f32::INFINITY, f32::NAN);
    let gates = [
        -inf, -64.0, -10.0625, -10.0, -9.9375, 0.0, 1.5, 9.9375, 10.0, 10.0625, 64.0, inf, nan,
    ];
    let ups = [
        -inf, -64.0, -10.0625, -10.0, -9.9375, 0.0, 2.5, 9.9375, 10.0, 10.0625, 64.0, inf, nan,
    ];
    // Every pairing, padded with zeros to F = 192.
    let mut pairs = gates
        .iter()
        .flat_map(|g| ups.iter().map(move |u| (*g, *u)))
        .collect::<Vec<_>>();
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
                registry::bf16_round(activate(0, g) * u)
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
            assert!(
                agrees,
                "{label}: gate {g} up {u}: {actual} against the reference's {expected}"
            );
        }
    };

    for device in &seismic_native_tests::every_device() {
        for cap in [10., inf] {
            let a = Element::bf16();
            let mut product = tensor(device, DType::BF16, &[1, 1, f as u64], &vec![0.; f]);
            device
                .prepare_kernel::<routed_gate_up::Entry>(&routed_gate_up::Spec {
                    act: routed_gate_up::GluActivation::Silu,
                    glu_limit: limit(cap),
                    gate_cap: None,
                    up_cap: None,
                    a,
                    egw: a,
                    euw: a,
                    has_tier_gate: false,
                    has_tier_up: false,
                    has_gate_scale: false,
                    has_up_scale: false,
                    precision: PrecisionContract::Exact,
                })
                .unwrap()
                .dispatch_with_dims(
                    &routed_gate_up::Args {
                        normalized: &tensor(device, DType::BF16, &[1, H as u64], &x),
                        routes: CertifiedTensor::host(&u32_tensor(device, &[1, 1], &[0])),
                        sources: CertifiedTensor::host(&i32_tensor(device, &[1, 1], &[0])),
                        expert_gate: &tensor(device, DType::BF16, &[1, f as u64, H as u64], &gate),
                        expert_up: &tensor(device, DType::BF16, &[1, f as u64, H as u64], &up),
                        tier_gate: None,
                        tier_up: None,
                        gate_scale: None,
                        up_scale: None,
                        product: &mut product,
                    },
                    &Default::default(),
                    &[("E", 1), ("TR", 0)],
                )
                .unwrap();
            check(
                "adversarial gated activation",
                &read_floats(DType::BF16, &product),
                &reference(cap),
            );
        }
    }
}
#[test]
fn scatter_small_h_and_f32_parity() {
    let devices = seismic_native_tests::every_device();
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
            let grouped = tensor(device, act_dtype, &[b as u64, t as u64, h as u64], &expert_output);
            let actual = scatter(
                device,
                &grouped,
                &inverse,
                b as u32,
                &base,
                &weights,
                m,
                DType::F32,
            );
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

/// DeepSeek V4.1 `media_bias` on both `routed_select` and `routed_select_streamed`:
/// - On text rows (`media_mask[row] == 0`), selection ranks by `scored[e] + bias[e]`.
/// - On media rows (`media_mask[row] != 0`), selection ranks by `scored[e] + media_bias[e]`
///   (replacing `bias[e]`, NOT adding to it!).
/// - In BOTH cases, published combine weights use raw unbiased `scored[idx]` only.
#[test]
fn routed_select_and_streamed_media_bias_ranking_vs_unbiased_weights() {
    use magnitude_kernels::entries::routed_select_streamed;
    use seismic::kernel::{DeviceReaper, KernelEntry, RingHandle};
    use std::sync::Arc;

    let (m, h, e, k) = (4u64, 64u64, 16u64, 4u64);
    let residual_row: Vec<f32> = (0..h as usize).map(|j| 0.25 + (j as f32) * 0.01).collect();
    // Identical input across all 4 rows so any difference between rows comes solely
    // from `media_mask`.
    let mut residual = Vec::with_capacity((m * h) as usize);
    for _ in 0..m {
        residual.extend_from_slice(&residual_row);
    }
    let norm = vec![1.0f32; h as usize];
    // Distinct logits per expert: expert `i` gets weight `(i + 1) * 0.005`, so unbiased
    // sigmoid scores strictly increase with expert index.
    let mut router = vec![0.0f32; (e * h) as usize];
    for exp in 0..e as usize {
        for j in 0..h as usize {
            router[exp * h as usize + j] = (exp + 1) as f32 * 0.005;
        }
    }
    // Text bias forces experts {0, 1, 2, 3} to win on text rows.
    // Media bias forces experts {4, 5, 6, 7} to win on media rows (even though text
    // bias gave experts 0..4 a massive +10.0 bonus — proving media_bias REPLACES bias).
    let mut text_bias = vec![0.0f32; e as usize];
    for exp in 0..4 {
        text_bias[exp] = 10.0 + exp as f32;
    }
    let mut media_bias = vec![0.0f32; e as usize];
    for exp in 4..8 {
        media_bias[exp] = 5.0 + (exp - 4) as f32;
    }
    let media_mask = [0i32, 1, 0, 1];
    let scale = 2.5f32;
    let norm_eps = 1e-6f32;

    // Reference unbiased sigmoid scores on the RMS-normalized row.
    let rms_inv = 1.0
        / (residual_row.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / h as f64 + 1e-6)
            .sqrt();
    let normed: Vec<f64> = residual_row.iter().map(|v| f64::from(*v) * rms_inv).collect();
    let raw_scores: Vec<f64> = (0..e as usize)
        .map(|exp| {
            let dot: f64 = normed
                .iter()
                .enumerate()
                .map(|(j, &x)| x * f64::from(router[exp * h as usize + j]))
                .sum();
            1.0 / (1.0 + (-dot).exp())
        })
        .collect();
    let expected_row = |is_media: bool| -> (Vec<u32>, Vec<f32>) {
        // Ascending rank in top-k output slots (lowest of top-k first, highest last).
        let experts: Vec<u32> = if is_media {
            vec![4, 5, 6, 7]
        } else {
            vec![0, 1, 2, 3]
        };
        let sum: f64 = experts.iter().map(|&idx| raw_scores[idx as usize]).sum();
        let weights = experts
            .iter()
            .map(|&idx| {
                (raw_scores[idx as usize] / (sum + f64::from(norm_eps)) * f64::from(scale)) as f32
            })
            .collect();
        (experts, weights)
    };

    for device in &seismic_native_tests::every_device() {
        let f = Element::f32();
        let res_t = f32_tensor(device, &[m, h], &residual);
        let norm_t = f32_tensor(device, &[h], &norm);
        let router_t = f32_tensor(device, &[e, h], &router);
        let bias_t = f32_tensor(device, &[e], &text_bias);
        let mb_t = f32_tensor(device, &[e], &media_bias);
        let mm_t = i32_tensor(device, &[m], &media_mask);

        // 1. Resident `routed_select`
        let mut routes = u32_tensor(device, &[m, k], &vec![0; (m * k) as usize]);
        let mut weights = f32_tensor(device, &[m, k], &vec![f32::NAN; (m * k) as usize]);
        let mut normalized = f32_tensor(device, &[m, h], &vec![f32::NAN; (m * h) as usize]);
        device
            .prepare_kernel::<routed_select::Entry>(&routed_select::Spec {
                k: k as u32,
                score: RouterScore::Sigmoid,
                norm_kind: WeightNorm::SumEps,
                a: f,
                nw: f,
                rnw: f,
                rw: f,
                has_norm: true,
                has_router_norm: true,
                has_bias: true,
                has_media_bias: true,
                has_media_mask: true,
                has_expert_scale: false,
                precision: PrecisionContract::Exact,
            })
            .unwrap()
            .dispatch_in_place(&routed_select::Args {
                residual: &res_t,
                norm: Some(&norm_t),
                router_norm: Some(&norm_t),
                router: &router_t,
                bias: Some(&bias_t),
                media_bias: Some(&mb_t),
                media_mask: Some(&mm_t),
                expert_scale: None,
                eps: 1e-6,
                norm_eps,
                scale,
                normalized: &mut normalized,
                routes: &mut routes,
                weights: &mut weights,
            })
            .unwrap();
        let got_routes = read_u32(&routes);
        let got_weights = read_f32(&weights);

        // 2. Streamed `routed_select_streamed` — must match resident `routed_select`!
        let mut s_routes = u32_tensor(device, &[m, k], &vec![0; (m * k) as usize]);
        let mut s_weights = f32_tensor(device, &[m, k], &vec![f32::NAN; (m * k) as usize]);
        let mut s_sources = i32_tensor(device, &[m, k], &vec![99; (m * k) as usize]);
        let mut s_normalized = f32_tensor(device, &[m, h], &vec![f32::NAN; (m * h) as usize]);
        let places = i32_tensor(device, &[e], &(0..e as i32).collect::<Vec<_>>());
        let file = RingHandle::new(
            2,
            routed_select_streamed::Entry::file_ring_abi(),
            Arc::new(DeviceReaper::new()),
        )
        .unwrap();
        let spec = routed_select_streamed::Spec {
            k: k as u32,
            score: routed_select_streamed::RouterScore::Sigmoid,
            norm_kind: routed_select_streamed::WeightNorm::SumEps,
            a: f,
            nw: f,
            rnw: f,
            rw: f,
            sg: f,
            su: f,
            sd: f,
            has_norm: true,
            has_router_norm: true,
            has_bias: true,
            has_media_bias: true,
            has_media_mask: true,
            has_expert_scale: false,
            has_forced_routes: false,
            precision: PrecisionContract::Exact,
        };
        let kernel = device
            .prepare_kernel::<routed_select_streamed::Entry>(&spec)
            .unwrap();
        let (lease, _) = file.instance().reserve_device_signal(Vec::new()).unwrap();
        let key = lease.key();
        let args = routed_select_streamed::Args {
            residual: &res_t,
            norm: Some(&norm_t),
            router_norm: Some(&norm_t),
            router: &router_t,
            bias: Some(&bias_t),
            media_bias: Some(&mb_t),
            media_mask: Some(&mm_t),
            expert_scale: None,
            e_start: 0,
            e_end: e as u32,
            forced_routes: None,
            placement: CertifiedTensor::host(&places),
            file_ring: &file,
            slot: u64::from(key.physical_record),
            lane: 0,
            epoch: key.epoch,
            eps: 1e-6,
            norm_eps,
            scale,
            normalized: &mut s_normalized,
            routes: &mut s_routes,
            weights: &mut s_weights,
            sources: &mut s_sources,
        };
        routed_select_streamed::Entry::validate_optional_ports(&spec, &args).unwrap();
        let mut encoded = routed_select_streamed::Entry::bind_args(&args, None);
        encoded.push_dim("FLIGHT", u64::from(file.record_count()));
        encoded.push_dim("LANES", 1);
        encoded.push_dim("M", m);
        encoded.push_dim("H", h);
        encoded.push_dim("E", e);
        encoded.push_dim("K", k);
        encoded.push_dim("F", 1);
        encoded.push_dim("T", 1);
        encoded.push_dim("TR", 0);
        let mut batch = device.batch();
        batch
            .enqueue_encoded(&kernel.bind_encoded(&encoded).unwrap(), &encoded)
            .unwrap();
        batch.submit().unwrap().wait().unwrap();
        file.instance().complete_device_signal(lease);
        let got_s_routes = read_u32(&s_routes);
        let got_s_weights = read_f32(&s_weights);

        for row in 0..m as usize {
            let is_media = media_mask[row] != 0;
            let (exp_routes, exp_weights) = expected_row(is_media);
            let span = row * k as usize..(row + 1) * k as usize;
            assert_eq!(
                &got_routes[span.clone()],
                exp_routes.as_slice(),
                "{:?} routed_select row {row} (media={is_media})",
                device.backend()
            );
            assert_eq!(
                &got_s_routes[span.clone()],
                exp_routes.as_slice(),
                "{:?} routed_select_streamed row {row} (media={is_media})",
                device.backend()
            );
            assert_near(
                &format!(
                    "{:?} routed_select weights row {row} (media={is_media})",
                    device.backend()
                ),
                &got_weights[span.clone()],
                &exp_weights,
                1e-5,
                1e-6,
            );
            assert_near(
                &format!(
                    "{:?} routed_select_streamed weights row {row} (media={is_media})",
                    device.backend()
                ),
                &got_s_weights[span],
                &exp_weights,
                1e-5,
                1e-6,
            );
        }
    }
}

/// Portable Seismic Loop-IR differential verification of `routed_select`'s
/// `media_bias` semantics: media rows replace `bias` with `media_bias` for
/// top-k ranking while published combine weights remain strictly unbiased.
#[test]
fn portable_routed_select_media_bias_ranking_vs_unbiased_weights() {
    let (m, h, e, k) = (4usize, 32usize, 16usize, 4usize);
    let residual_row: Vec<f32> = (0..h).map(|j| 0.25 + (j as f32) * 0.01).collect();
    let mut residual = Vec::with_capacity(m * h);
    for _ in 0..m {
        residual.extend_from_slice(&residual_row);
    }
    let norm = vec![1.0f32; h];
    let mut router = vec![0.0f32; e * h];
    for exp in 0..e {
        for j in 0..h {
            router[exp * h + j] = (exp + 1) as f32 * 0.005;
        }
    }
    let mut text_bias = vec![0.0f32; e];
    for exp in 0..4 {
        text_bias[exp] = 10.0 + exp as f32;
    }
    let mut media_bias = vec![0.0f32; e];
    for exp in 4..8 {
        media_bias[exp] = 5.0 + (exp - 4) as f32;
    }
    let media_mask = [0i32, 1, 0, 1];
    let scale = 2.5f32;
    let norm_eps = 1e-6f32;

    let rms_inv =
        1.0 / (residual_row.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / h as f64 + 1e-6).sqrt();
    let normed: Vec<f64> = residual_row.iter().map(|v| f64::from(*v) * rms_inv).collect();
    let raw_scores: Vec<f64> = (0..e)
        .map(|exp| {
            let dot: f64 = normed
                .iter()
                .enumerate()
                .map(|(j, &x)| x * f64::from(router[exp * h + j]))
                .sum();
            1.0 / (1.0 + (-dot).exp())
        })
        .collect();

    let spec = routed_select::Spec {
        k: k as u32,
        score: RouterScore::Sigmoid,
        norm_kind: WeightNorm::SumEps,
        a: Element::f32(),
        nw: Element::f32(),
        rnw: Element::f32(),
        rw: Element::f32(),
        has_norm: true,
        has_router_norm: true,
        has_bias: true,
        has_media_bias: true,
        has_media_mask: true,
        has_expert_scale: false,
        precision: PrecisionContract::Exact,
    };
    let out = evaluate::portable::<routed_select::Entry>(
        &spec,
        &[("M", m), ("H", h), ("E", e), ("K", k)],
        vec![
            ("residual", evaluate::floats([m, h], &residual)),
            ("norm", evaluate::floats([h], &norm)),
            ("router_norm", evaluate::floats([h], &norm)),
            ("router", evaluate::floats([e, h], &router)),
            ("bias", evaluate::floats([e], &text_bias)),
            ("media_bias", evaluate::floats([e], &media_bias)),
            ("media_mask", evaluate::signed([m], &media_mask)),
            ("eps", evaluate::f32_arg(1e-6)),
            ("norm_eps", evaluate::f32_arg(norm_eps)),
            ("scale", evaluate::f32_arg(scale)),
            ("normalized", evaluate::zeros(DType::F32, [m, h])),
            ("routes", evaluate::zeros(DType::U32, [m, k])),
            ("weights", evaluate::zeros(DType::F32, [m, k])),
        ],
        &["routes", "weights"],
    );
    let got_routes: Vec<u32> = evaluate::read_words(&out["routes"])
        .into_iter()
        .map(|v| v as u32)
        .collect();
    let got_weights = evaluate::read_floats(&out["weights"]);

    for row in 0..m {
        let is_media = media_mask[row] != 0;
        let exp_routes: Vec<u32> = if is_media {
            vec![4, 5, 6, 7]
        } else {
            vec![0, 1, 2, 3]
        };
        let sum: f64 = exp_routes.iter().map(|&idx| raw_scores[idx as usize]).sum();
        let exp_weights: Vec<f32> = exp_routes
            .iter()
            .map(|&idx| {
                (raw_scores[idx as usize] / (sum + f64::from(norm_eps)) * f64::from(scale)) as f32
            })
            .collect();
        let span = row * k..(row + 1) * k;
        assert_eq!(
            &got_routes[span.clone()],
            exp_routes.as_slice(),
            "portable routed_select row {row} (media={is_media})"
        );
        assert_near(
            &format!("portable routed_select weights row {row} (media={is_media})"),
            &got_weights[span],
            &exp_weights,
            1e-5,
            1e-6,
        );
    }
}
