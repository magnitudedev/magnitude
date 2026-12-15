//! Route ranking and score publication at the typed source boundary.
use super::*;
use magnitude_kernels::entries::{routed_route, routed_route_shared, routed_select};
use seismic_lang::types::DType;
const H: usize = 64;
const K: usize = 4;
const EPS: f32 = 1e-6;
struct RouteCase {
    rows: usize,
    experts: usize,
    residual: Vec<f32>,
    norm: Vec<f32>,
    router: Vec<f32>,
    shared_router: Vec<f32>,
    normalize: bool,
}

impl RouteCase {
    /// Router rows 5 and `experts - 11` (21 at 32 experts) are identical, so
    /// their probabilities tie exactly and the higher expert must rank
    /// first. Residuals are positive and the tied rows a positive constant,
    /// so the pair is always selected. Rows 9 and `experts - 2` tie too,
    /// without being forced into the top K.
    fn new(rows: usize, normalize: bool, experts: usize) -> Self {
        let mut router = pattern(experts * H, 7, 0.25);
        router[5 * H..6 * H].fill(0.3);
        router.copy_within(5 * H..6 * H, (experts - 11) * H);
        router.copy_within(9 * H..10 * H, (experts - 2) * H);
        Self {
            rows,
            experts,
            residual: pattern(rows * H, 3, 1.0).into_iter().map(|v| v + 1.5).collect(),
            norm: pattern(H, 11, 0.5).into_iter().map(|v| v + 1.0).collect(),
            router,
            shared_router: pattern(H, 13, 0.2),
            normalize,
        }
    }
}

struct Selected {
    normalized: Vec<f32>,
    routes: Vec<u32>,
    scores: Vec<f32>,
    coefficient: Vec<f32>,
}

fn route(
    device: &Device,
    case: &RouteCase,
    router: &Tensor,
    dtype: DType,
    scales: Option<&[f32]>,
    norm: bool,
    shared_width: Option<usize>,
) -> Selected {
    let (m, h, e) = (case.rows as u64, case.norm.len() as u64, case.experts as u64);
    let residual = f32_tensor(device, &[m, h], &case.residual);
    let norm = norm.then(|| f32_tensor(device, &[h], &case.norm));
    let shared_router = f32_tensor(device, &[h], &case.shared_router);
    let expert_scale = scales.map(|x| f32_tensor(device, &[e], x));
    let mut normalized = tensors::tensor(device, dtype, &[m, h], &vec![f32::NAN; (m * h) as usize]);
    let mut routes = u32_tensor(device, &[m, K as u64], &vec![0; case.rows * K]);
    let mut scores = poison(device, &[m, K as u64]);
    let mut coefficient = poison(device, &[m]);
    let a = tensors::element(dtype);
    let f = Element::f32();
    if let Some(width) = shared_width {
        let gate = pattern(width * h as usize, 999, 0.1);
        let up = pattern(width * h as usize, 1001, 0.1);
        let mut product = tensors::tensor(
            device,
            dtype,
            &[m, width as u64],
            &vec![f32::NAN; case.rows * width],
        );
        device
            .prepare_kernel::<routed_route_shared::Entry>(&routed_route_shared::Spec {
                k: K as u32,
                a,
                nw: f,
                rw: router.element(),
                srw: f,
                sgw: f,
                suw: f,
                normalize: case.normalize,
                has_norm: norm.is_some(),
                has_expert_scale: scales.is_some(),
                precision: PrecisionContract::Exact,
            })
            .unwrap()
            .dispatch_in_place(&routed_route_shared::Args {
                residual: &residual,
                norm: norm.as_ref(),
                router,
                shared_router: &shared_router,
                shared_gate: &f32_tensor(device, &[width as u64, h], &gate),
                shared_up: &f32_tensor(device, &[width as u64, h], &up),
                expert_scale: expert_scale.as_ref(),
                eps: EPS,
                normalized: &mut normalized,
                routes: &mut routes,
                scores: &mut scores,
                coefficient: &mut coefficient,
                shared_product: &mut product,
            })
            .unwrap();
        let mut expected = Vec::new();
        for x in tensors::read_floats(dtype, &normalized).chunks_exact(h as usize) {
            for (g, u) in gate.chunks_exact(h as usize).zip(up.chunks_exact(h as usize)) {
                let g = dot(x, g);
                expected.push(g / (1.0 + (-g).exp()) * dot(x, u));
            }
        }
        assert_near(
            "shared product",
            &tensors::read_floats(dtype, &product),
            &expected,
            1e-5,
            1e-5,
        );
    } else {
        device
            .prepare_kernel::<routed_route::Entry>(&routed_route::Spec {
                k: K as u32,
                a,
                nw: f,
                rw: router.element(),
                srw: f,
                normalize: case.normalize,
                has_norm: norm.is_some(),
                has_expert_scale: scales.is_some(),
                precision: PrecisionContract::Exact,
            })
            .unwrap()
            .dispatch_in_place(&routed_route::Args {
                residual: &residual,
                norm: norm.as_ref(),
                router,
                shared_router: &shared_router,
                expert_scale: expert_scale.as_ref(),
                eps: EPS,
                normalized: &mut normalized,
                routes: &mut routes,
                scores: &mut scores,
                coefficient: &mut coefficient,
            })
            .unwrap();
    }
    Selected {
        normalized: tensors::read_floats(dtype, &normalized),
        routes: read_u32(&routes),
        scores: read_f32(&scores),
        coefficient: read_f32(&coefficient),
    }
}

fn ranked(values: &[f32]) -> Vec<u32> {
    let mut ids: Vec<_> = (0..values.len() as u32).collect();
    ids.sort_by(|&x, &y| {
        let val = |i: u32| values[i as usize].max(f32::NEG_INFINITY);
        val(x).partial_cmp(&val(y)).unwrap().then(x.cmp(&y))
    });
    ids.split_off(ids.len() - K)
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let high = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut values = logits.iter().map(|x| (x - high).exp()).collect::<Vec<_>>();
    let sum = values.iter().sum::<f32>();
    for v in &mut values {
        *v /= sum;
    }
    values
}

#[test]
fn plain_zero_shared_width_matches_unfused_routing() {
    let device = super::numerical_device();
    let case = RouteCase::new(2, true, 32);
    let router = f32_tensor(&device, &[32, H as u64], &case.router);
    let run = |width| {
        let before = device.qualification_dispatch_count().unwrap();
        let selection = route(&device, &case, &router, DType::F32, None, false, width);
        assert!(device.qualification_dispatch_count().unwrap() > before);
        selection
    };
    let ordinary = run(None);
    let empty = run(Some(0));
    assert_eq!(empty.routes, ordinary.routes);
    assert_eq!(empty.normalized, case.residual);
    assert_eq!(empty.scores, ordinary.scores);
    assert_eq!(empty.coefficient, ordinary.coefficient);
    let receipt = device.qualification_receipt().unwrap();
    assert!(receipt.dispatch_count() >= 2);
    eprintln!("numerical qualification: {} submitted invocations", receipt.dispatch_count());
}

#[test]
fn probability_ties_normalization_scaling_and_shared_expansion() {
    for device in seismic_native_tests::every_device() {
        for e in [32, 23, 240] {
            for (rows, normalize, norm) in [
                (1, true, true),
                (5, false, true),
                (9, true, true),
                (5, false, false),
            ] {
                let case = RouteCase::new(rows, normalize, e);
                let router = f32_tensor(&device, &[e as u64, H as u64], &case.router);
                let scales = expert_scales(e);
                for dtype in [DType::F32, DType::BF16] {
                    for scale in [None, Some(scales.as_slice())] {
                        let selected = route(&device, &case, &router, dtype, scale, norm, None);
                        if dtype == DType::F32 && e == 32 {
                            let fused = route(&device, &case, &router, dtype, scale, norm, Some(11));
                            assert_eq!(fused.routes, selected.routes);
                            assert_near("fused scores", &fused.scores, &selected.scores, 1e-5, 1e-5);
                            assert_near(
                                "fused shared coefficient",
                                &fused.coefficient,
                                &selected.coefficient,
                                1e-5,
                                1e-5,
                            );
                            assert_near(
                                "fused normalization",
                                &fused.normalized,
                                &selected.normalized,
                                1e-5,
                                1e-5,
                            );
                        }
                        for (row, residual) in case.residual.chunks_exact(H).enumerate() {
                            let inv = (dot(residual, residual) / H as f32 + EPS).sqrt().recip();
                            let expect = residual
                                .iter()
                                .zip(&case.norm)
                                .map(|(&x, w)| if norm { x * inv * w } else { x })
                                .collect::<Vec<_>>();
                            let x = &selected.normalized[row * H..(row + 1) * H];
                            let tol = if dtype == DType::BF16 { 1.0 / 256.0 } else { 1e-5 };
                            assert_near("normalization", x, &expect, tol, 1e-6);
                            let logits = case.router.chunks_exact(H).map(|w| dot(x, w)).collect::<Vec<_>>();
                            let values = softmax(&logits);
                            let ids = ranked(&values);
                            assert_eq!(&ids[K - 2..], &[5, (e - 11) as u32]);
                            assert_eq!(&selected.routes[row * K..(row + 1) * K], ids);
                            let denom = if normalize {
                                ids.iter().map(|&id| values[id as usize]).sum::<f32>()
                            } else {
                                1.0
                            };
                            let scores = ids
                                .iter()
                                .map(|&id| values[id as usize] / denom * scale.map_or(1., |s| s[id as usize]))
                                .collect::<Vec<_>>();
                            assert_near(
                                "scores",
                                &selected.scores[row * K..(row + 1) * K],
                                &scores,
                                1e-5,
                                1e-6,
                            );
                            let gate = dot(x, &case.shared_router);
                            assert!((selected.coefficient[row] - 1. / (1. + (-gate).exp())).abs() < 1e-5);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn nan_logits_zero_ties_and_bias_preserve_distinct_ranking() {
    use routed_select::{RouterScore, WeightNorm};
    for device in seismic_native_tests::every_device() {
        let f = Element::f32();
        for e in [23, 32, 240] {
            let mut case = RouteCase::new(5, true, e);
            case.residual[H + 3] = f32::NAN;
            case.residual[3 * H] = f32::INFINITY;
            for expert in (0..e).filter(|&i| i != 5 && i != e - 11) {
                case.router[expert * H] = f32::NEG_INFINITY;
            }
            let router = f32_tensor(&device, &[e as u64, H as u64], &case.router);
            for dtype in [DType::F32, DType::BF16] {
                let selected = route(&device, &case, &router, dtype, None, true, None);
                let mut normalized = tensors::tensor(&device, dtype, &[5, H as u64], &[0.; 5 * H]);
                let mut routes = u32_tensor(&device, &[5, K as u64], &[0; 5 * K]);
                let mut weights = poison(&device, &[5, K as u64]);
                let norm = f32_tensor(&device, &[H as u64], &case.norm);
                let mut bias = vec![0.0; e];
                bias[0] = 2.;
                device
                    .prepare_kernel::<routed_select::Entry>(&routed_select::Spec {
                        k: K as u32,
                        score: RouterScore::Sigmoid,
                        norm_kind: WeightNorm::MaxEps,
                        a: tensors::element(dtype),
                        nw: f,
                        rnw: f,
                        rw: f,
                        has_norm: true,
                        has_router_norm: true,
                        has_bias: true,
                        has_media_bias: false,
                        has_media_mask: false,
                        has_expert_scale: false,
                        precision: PrecisionContract::Exact,
                    })
                    .unwrap()
                    .dispatch_in_place(&routed_select::Args {
                        residual: &f32_tensor(&device, &[5, H as u64], &case.residual),
                        norm: Some(&norm),
                        router_norm: Some(&norm),
                        router: &router,
                        bias: Some(&f32_tensor(&device, &[e as u64], &bias)),
                        media_bias: None,
                        media_mask: None,
                        expert_scale: None,
                        eps: EPS,
                        norm_eps: 4.,
                        scale: 1.,
                        normalized: &mut normalized,
                        routes: &mut routes,
                        weights: &mut weights,
                    })
                    .unwrap();
                let routes = read_u32(&routes);
                let weights = read_f32(&weights);
                let e = e as u32;
                for row in 0..5 {
                    let at = row * K..(row + 1) * K;
                    if [1, 3].contains(&row) {
                        let highest = [e - 4, e - 3, e - 2, e - 1];
                        assert_eq!(selected.routes[at.clone()], highest);
                        assert_eq!(routes[at.clone()], highest);
                        assert!(weights[at].iter().all(|v| v.is_nan()));
                    } else {
                        assert_eq!(selected.routes[at.clone()], [e - 2, e - 1, 5, e - 11]);
                        assert_eq!(routes[at.clone()], [e - 1, 5, e - 11, 0]);
                        let gate = dot(
                            &selected.normalized[row * H..(row + 1) * H],
                            &case.router[5 * H..6 * H],
                        );
                        let w = 0.25 / (1. + (-gate).exp());
                        assert_near("unbiased weights", &weights[at], &[0., w, w, 0.], 1e-5, 1e-6);
                    }
                }
            }
        }
    }
}

#[test]
fn packed_routers_match_decoded_logits() {
    for device in seismic_native_tests::every_device() {
        for representation in ["q8g32s", "q6k", "q4k", "q5k", "iq4xs"] {
            let shape = &[32, 256];
            let (packed, decoded) = packed_weight(&device, representation, shape, 87);
            let dense = f32_tensor(&device, shape, &decoded);
            for rows in [1, 9] {
                let case = RouteCase {
                    rows,
                    experts: 32,
                    residual: pattern(rows * 256, 91 + rows as u32, 0.5),
                    norm: vec![1.; 256],
                    router: Vec::new(),
                    shared_router: vec![0.01; 256],
                    normalize: true,
                };
                let run = |w| route(&device, &case, w, DType::F32, None, true, None);
                let expected = run(&dense);
                let actual = run(&packed);
                assert_eq!(actual.routes, expected.routes, "{representation} rows {rows}");
                assert_near("scores", &actual.scores, &expected.scores, 1e-4, 1e-4);
                assert_near(
                    "coefficient",
                    &actual.coefficient,
                    &expected.coefficient,
                    1e-4,
                    1e-4,
                );
            }
        }
    }
}
