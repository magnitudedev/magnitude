//! Per-expert RMS normalization, publication and residual joins.
//! The lease-bearing join and terminal states are exercised in routed/streaming.rs.

#[path = "common/tensors.rs"]
mod tensors;
use magnitude_kernels::entries::{
    routed_down_norm_combine, routed_down_project, routed_down_sited, routed_expert_norm,
    routed_up_part,
};
use seismic::{kernel::CertifiedTensor, Device, Element, PrecisionContract};
use seismic_lang::{registry, types::DType};
use tensors::*;

const EPS: f32 = 1e-6;

fn normalize(
    device: &Device,
    a: DType,
    nw: DType,
    tile: usize,
    rows: &[f32],
    experts: &[i32],
    order: &[i32],
    used: usize,
    norm: &[f32],
    init: &[f32],
) -> Vec<f32> {
    let blocks = experts.len();
    let ids: Vec<_> = experts
        .iter()
        .map(|&id| u32::try_from(id).unwrap())
        .collect();
    let h = rows.len() / blocks / tile;
    let shape = &[blocks as u64, tile as u64, h as u64];
    let mut result = tensor(device, a, shape, init);
    device
        .prepare_kernel::<routed_expert_norm::Entry>(&routed_expert_norm::Spec {
            a: element(a),
            nw: element(nw),
            precision: PrecisionContract::Exact,
        })
        .unwrap()
        .dispatch_with_dims(
            &routed_expert_norm::Args {
                rows: &tensor(device, a, shape, rows),
                experts: CertifiedTensor::host(&u32_tensor(device, &[blocks as u64], &ids)),
                used: &u32_tensor(device, &[1], &[used as u32]),
                order: CertifiedTensor::host(&i32_tensor(device, &shape[..2], order)),
                norm: &tensor(device, nw, &[(norm.len() / h) as u64, h as u64], norm),
                eps: EPS,
                result: &mut result,
            },
            &Default::default(),
            &[("M", (blocks * tile) as u64)],
        )
        .unwrap();
    read_floats(a, &result)
}

fn combine(
    device: &Device,
    a: DType,
    nw: DType,
    k: usize,
    published: &[f32],
    routes: &[i32],
    weights: &[f32],
    base: &[f32],
    norm: &[f32],
) -> Vec<f32> {
    let m = routes.len() / k;
    let h = base.len() / m;
    // An absent choice has a valid total ID, even when another choice
    // actually owns expert zero. Physical locations do not select norm rows.
    let ids: Vec<_> = routes.iter().map(|&e| e.max(0) as u32).collect();
    let slots: Vec<_> = routes
        .iter()
        .enumerate()
        .map(|(i, &e)| {
            if e < 0 {
                -1
            } else if i % 2 == 0 {
                0
            } else {
                -2
            }
        })
        .collect();
    let mut out = f32_tensor(device, &[m as u64, h as u64], &vec![f32::NAN; base.len()]);
    device
        .prepare_kernel::<routed_down_norm_combine::Entry>(&routed_down_norm_combine::Spec {
            a: element(a),
            nw: element(nw),
            r: Element::f32(),
            precision: PrecisionContract::Exact,
        })
        .unwrap()
        .dispatch_with_dims(
            &routed_down_norm_combine::Args {
                base: &f32_tensor(device, &[m as u64, h as u64], base),
                published: &tensor(device, a, &[m as u64, k as u64, h as u64], published),
                routes: CertifiedTensor::host(&u32_tensor(device, &[m as u64, k as u64], &ids)),
                sources: CertifiedTensor::host(&i32_tensor(device, &[m as u64, k as u64], &slots)),
                weights: &f32_tensor(device, &[m as u64, k as u64], weights),
                norm: &tensor(device, nw, &[(norm.len() / h) as u64, h as u64], norm),
                eps: EPS,
                out: &mut out,
            },
            &Default::default(),
            &[("S", 1), ("TR", 1)],
        )
        .unwrap();
    read_f32(&out)
}

fn reference(a: DType, tile: usize, rows: &[f32], experts: &[i32], norm: &[f32]) -> Vec<f32> {
    let h = rows.len() / experts.len() / tile;
    let mut result = Vec::new();
    for (i, x) in rows.chunks_exact(h).enumerate() {
        let e = experts[i / tile];
        if e < 0 {
            result.extend(std::iter::repeat_n(0., h));
            continue;
        }
        let squared = x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
        let inv = (squared / h as f64 + f64::from(EPS)).sqrt().recip();
        for (col, &v) in x.iter().enumerate() {
            result.push((f64::from(v) * inv * f64::from(norm[e as usize * h + col])) as f32);
        }
    }
    stored(a, &result)
}

fn check(label: &str, observed: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(observed.len(), expected.len());
    for (idx, (&a, &e)) in observed.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tol * e.abs().max(1.),
            "{label} [{idx}] {a} vs {e}"
        );
    }
}

#[test]
fn expert_norm_zero_rows_padded_lanes_and_wide_tails() {
    for device in &seismic_native_tests::every_device() {
        for (b, t, h, e, a, nw) in [
            (4, 1, 1536, 8, DType::BF16, DType::F32),
            (5, 3, 2816, 6, DType::F32, DType::BF16),
            (3, 2, 8453, 4, DType::BF16, DType::BF16),
        ] {
            let mut rows = stored(a, &pattern(b * t * h, 61, 20.));
            rows[..h].fill(0.);
            let norm = stored(nw, &pattern(e * h, 67, 2.));
            let ids = (0..b).map(|i| (i % e) as i32).collect::<Vec<_>>();
            let mut order = (0..(b * t) as i32).collect::<Vec<_>>();
            order[b * t - 1] = -1;
            let mut expected = reference(a, t, &rows, &ids, &norm);
            let padding = (b * t - 1) * h;
            rows[padding..].fill(f32::NAN);
            expected[padding..].fill(-7.0);
            let actual = normalize(
                device,
                a,
                nw,
                t,
                &rows,
                &ids,
                &order,
                b,
                &norm,
                &vec![-7.0; rows.len()],
            );
            check(
                "expert norm",
                &actual,
                &expected,
                if a == DType::F32 { 4e-6 } else { 1e-2 },
            );
        }
    }
}

#[test]
fn inactive_blocks_leave_previous_publications_untouched() {
    let (b, t, h) = (4, 2, 512);
    let mut rows = pattern(b * t * h, 131, 10.);
    let end = 2 * t * h;
    for (i, v) in rows[end..].iter_mut().enumerate() {
        *v = if i % 2 == 0 { f32::NAN } else { 1e30 };
    }
    let norm = pattern(4 * h, 137, 1.5);
    let ids = [0, 2, 1, 3];
    let sentinel = (0..b * t * h)
        .map(|i| 17.25 + (i % 19) as f32 * 0.5)
        .collect::<Vec<_>>();
    for device in &seismic_native_tests::every_device() {
        for used in [2, 0] {
            let result = normalize(
                device,
                DType::F32,
                DType::F32,
                t,
                &rows,
                &ids,
                &vec![0; b * t],
                used,
                &norm,
                &sentinel,
            );
            let first_unused = used * t * h;
            assert_eq!(&result[first_unused..], &sentinel[first_unused..]);
            if used > 0 {
                check(
                    "active rows",
                    &result[..end],
                    &reference(DType::F32, t, &rows[..end], &ids[..2], &norm),
                    4e-6,
                );
            }
        }
    }
}

#[test]
fn fused_expert_norm_preserves_missing_routes_and_zero_rows() {
    for device in &seismic_native_tests::every_device() {
        for (m, k, h, e, a, nw) in [
            (1, 8, 8192, 12, DType::BF16, DType::F32),
            (2, 4, 8192, 8, DType::F32, DType::BF16),
            (2, 6, 515, 6, DType::BF16, DType::BF16),
            (1, 5, 1027, 5, DType::F32, DType::F32),
        ] {
            let base = pattern(m * h, 151, 2.);
            let mut published = stored(a, &pattern(m * k * h, 157, 15.));
            published[..h].fill(0.);
            let mut weights = pattern(m * k, 163, 1.);
            let norm = stored(nw, &pattern(e * h, 167, 2.));
            let routes = (0..m * k)
                .map(|idx| {
                    if idx % k + 1 == k {
                        -1
                    } else {
                        ((idx + idx % k) % e) as i32
                    }
                })
                .collect::<Vec<_>>();
            let expected = reference(a, 1, &published, &routes, &norm);
            let mut result = base.clone();
            for (i, &v) in expected.iter().enumerate() {
                let at = i / (k * h) * h + i % h;
                result[at] = weights[i / h].mul_add(v, result[at]);
            }
            for (i, &e) in routes.iter().enumerate() {
                if e < 0 {
                    published[i * h..(i + 1) * h].fill(f32::NAN);
                    weights[i] = f32::NAN;
                }
            }
            let got = combine(
                device, a, nw, k, &published, &routes, &weights, &base, &norm,
            );
            check(
                "fused norm",
                &got,
                &result,
                if a == DType::F32 { 2e-5 } else { 2e-2 },
            );
        }
    }
}

#[test]
fn fused_matches_unfused_activation_rounding_at_half_ulp_boundary() {
    let (k, h) = (8usize, 260usize);
    let routes = (0..k as i32).collect::<Vec<_>>();
    let rows = vec![1.; k * h];
    for device in &seismic_native_tests::every_device() {
        for (a, ulp) in [(DType::BF16, 1. / 128.), (DType::F16, 1. / 1024.)] {
            let norm = (0..k * h)
                .map(|i| 1. + (0.45 + (i % 5) as f32 * 0.005) * ulp)
                .collect::<Vec<_>>();
            let fused = combine(
                device,
                a,
                DType::F32,
                k,
                &rows,
                &routes,
                &vec![1.; k],
                &vec![0.; h],
                &norm,
            );
            let unfused = normalize(
                device,
                a,
                DType::F32,
                1,
                &rows,
                &routes,
                &vec![0; k],
                k,
                &norm,
                &vec![f32::NAN; k * h],
            );
            let inv = (1. + EPS).sqrt().recip();
            for col in 0..h {
                let rounded = (0..k).map(|i| unfused[i * h + col]).sum::<f32>();
                let unrounded = (0..k).map(|i| norm[i * h + col] * inv).sum::<f32>();
                assert!((rounded - unrounded).abs() > ulp);
                assert_eq!(rounded.to_bits(), fused[col].to_bits());
            }
        }
    }
}

#[test]
fn resident_down_normalize_then_join() {
    let (m, h, e, k, f) = (2u64, 512u64, 4u64, 2u64, 256u64);
    let a = Element::bf16();
    let routes = [0, 2, 1, 3];
    let products = stored(DType::BF16, &pattern((m * k * f) as usize, 71, 1.));
    let down = stored(DType::BF16, &pattern((e * h * f) as usize, 73, 0.25));
    let norm = pattern((e * h) as usize, 79, 1.5);
    let base = pattern((m * h) as usize, 83, 1.);
    let weights = [0.6, 0.4, 0.3, 0.7];
    for device in &seismic_native_tests::every_device() {
        let sources = i32_tensor(device, &[m, k], &routes);
        let mut published = tensor(
            device,
            DType::BF16,
            &[m, k, h],
            &vec![f32::NAN; (m * k * h) as usize],
        );
        device
            .prepare_kernel::<routed_down_project::Entry>(&routed_down_project::Spec {
                pass: routed_down_project::DecodePass::Full,
                a,
                edw: a,
                has_tier_down: false,
                precision: PrecisionContract::Exact,
            })
            .unwrap()
            .dispatch_with_dims(
                &routed_down_project::Args {
                    product: &tensor(device, DType::BF16, &[m, k, f], &products),
                    initial_sources: CertifiedTensor::host(&sources),
                    sources: CertifiedTensor::host(&sources),
                    expert_down: &tensor(device, DType::BF16, &[e, h, f], &down),
                    tier_down: None,
                    published: &mut published,
                },
                &Default::default(),
                &[("TR", 0)],
            )
            .unwrap();
        let values = read_floats(DType::BF16, &published);
        for (i, &got) in values.iter().enumerate() {
            let (h, f) = (h as usize, f as usize);
            let choice = i / h;
            let offset = (routes[choice] as usize * h + i % h) * f;
            let value = products[choice * f..(choice + 1) * f]
                .iter()
                .zip(&down[offset..offset + f])
                .map(|(&x, &w)| f64::from(x) * f64::from(w))
                .sum::<f64>();
            let expected = registry::bf16_round(value as f32);
            assert!((got - expected).abs() <= 1e-1 * expected.abs().max(1.));
        }
        let normalized = normalize(
            device,
            DType::BF16,
            DType::F32,
            1,
            &values,
            &routes,
            &vec![0; routes.len()],
            routes.len(),
            &norm,
            &vec![f32::NAN; values.len()],
        );
        check(
            "resident norm",
            &normalized,
            &reference(DType::BF16, 1, &values, &routes, &norm),
            1e-2,
        );
        let mut out = f32_tensor(device, &[m, h], &vec![f32::NAN; base.len()]);
        device
            .prepare_kernel::<routed_down_sited::Entry>(&routed_down_sited::Spec {
                a,
                r: Element::f32(),
                has_site_ticket: false,
                precision: PrecisionContract::Exact,
            })
            .unwrap()
            .call(
                &seismic::Charges::tally(device),
                routed_down_sited::Args {
                    base: &f32_tensor(device, &[m, h], &base),
                    published: &tensor(device, DType::BF16, &[m, k, h], &normalized),
                    weights: &f32_tensor(device, &[m, k], &weights),
                    site_ticket: None,
                    out: &mut out,
                },
            )
            .unwrap();
        let mut expected = base.clone();
        for (i, &v) in normalized.iter().enumerate() {
            let choice = i / h as usize;
            let at = choice / k as usize * h as usize + i % h as usize;
            expected[at] = weights[choice].mul_add(v, expected[at]);
        }
        check("resident join", &read_f32(&out), &expected, 1e-5);
    }
}

#[test]
fn up_part_writes_only_the_choices_owned_by_each_pass() {
    use routed_up_part::DecodePass as Pass;
    let (h, e, k, f, tr) = (256usize, 4usize, 4usize, 128usize, 2usize);
    let a = Element::bf16();
    let bank = stored(DType::BF16, &pattern(e * f * h, 173, 0.25));
    let tier = stored(DType::BF16, &pattern(tr * f * h, 179, 0.25));
    for device in &seismic_native_tests::every_device() {
        let expert_up = tensor(device, DType::BF16, &[e as u64, f as u64, h as u64], &bank);
        let tier_up = tensor(device, DType::BF16, &[tr as u64, f as u64, h as u64], &tier);
        for m in [1usize, 2] {
            let x = stored(DType::BF16, &pattern(m * h, 181 + m as u32, 1.));
            let normalized = tensor(device, DType::BF16, &[m as u64, h as u64], &x);
            let ids = (0..m * k).map(|i| (i % e) as u32).collect::<Vec<_>>();
            let shape = &[m as u64, k as u64];
            let routes = u32_tensor(device, shape, &ids);
            let records = [0, -2, -3, -1].repeat(m);
            let first = [0, -1, -3, -1].repeat(m);
            let initial = i32_tensor(device, shape, &first);
            let sources = i32_tensor(device, shape, &records);
            for pass in [
                Pass::Full,
                Pass::Late,
                Pass::HitsOnly,
                Pass::BackAll,
                Pass::BackNonHits,
            ] {
                let mut expected = vec![0.375; m * k * f];
                for (i, &slot) in records.iter().enumerate() {
                    let write = match pass {
                        Pass::Full | Pass::BackAll => true,
                        Pass::Late => first[i] == -1,
                        Pass::HitsOnly => slot >= 0,
                        Pass::BackNonHits => first[i] < 0,
                    };
                    if !write {
                        continue;
                    }
                    if slot == -1 {
                        if matches!(pass, Pass::Full) {
                            expected[i * f..(i + 1) * f].fill(0.);
                        }
                        continue;
                    }
                    let (w, record) = if slot >= 0 {
                        (&bank, slot as usize)
                    } else {
                        (&tier, (-2 - slot) as usize)
                    };
                    let row = &x[i / k * h..(i / k + 1) * h];
                    for col in 0..f {
                        let offset = (record * f + col) * h;
                        let v = row
                            .iter()
                            .zip(&w[offset..offset + h])
                            .map(|(x, w)| x * w)
                            .sum::<f32>();
                        expected[i * f + col] =
                            registry::bf16_round(registry::bf16_round(v).max(0.).powi(2));
                    }
                }
                let mut product = tensor(
                    device,
                    DType::BF16,
                    &[m as u64, k as u64, f as u64],
                    &vec![0.375; m * k * f],
                );
                device
                    .prepare_kernel::<routed_up_part::Entry>(&routed_up_part::Spec {
                        pass,
                        act: routed_up_part::UpActivation::Relu2,
                        a,
                        euw: a,
                        has_tier_up: true,
                        has_up_scale: false,
                        precision: PrecisionContract::Exact,
                    })
                    .unwrap()
                    .dispatch_with_dims(
                        &routed_up_part::Args {
                            normalized: &normalized,
                            routes: CertifiedTensor::host(&routes),
                            initial_sources: CertifiedTensor::host(&initial),
                            sources: CertifiedTensor::host(&sources),
                            expert_up: &expert_up,
                            tier_up: Some(&tier_up),
                            up_scale: None,
                            product: &mut product,
                        },
                        &Default::default(),
                        &[("E", e as u64)],
                    )
                    .unwrap();
                check(
                    "up part",
                    &read_floats(DType::BF16, &product),
                    &expected,
                    2e-2,
                );
            }
        }
    }
}
