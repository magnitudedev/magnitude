//! Two-pass decode against the unsplit entries and an independent per-cell reference.

use super::*;
use magnitude_kernels::entries::{
    routed_down, routed_down_project, routed_down_sited, routed_experts_up, routed_gate_up,
    routed_gate_up_part, routed_up, routed_up_part,
};
use seismic_lang::rht;

#[test]
fn early_hits_late_placements_and_tier_replay_match_whole_decode_bit_for_bit() {
    // Integral inputs and powers-of-two scales make every product and sum
    // exactly representable. The two storage tiers have different values.
    const M: usize = 3;
    const K: usize = 4;
    const H: usize = 13;
    const F: usize = 17;
    const R: usize = 5;
    const TR: usize = 2;
    const E: usize = 7;
    let (m, k, h, f, r, tr, e) = (
        M as u64, K as u64, H as u64, F as u64, R as u64, TR as u64, E as u64,
    );
    let ids: [u32; M * K] = [6, 2, 4, 1, 5, 3, 1, 2, 3, 0, 5, 6];
    let bank = [0, 1, 2, 3, 1, 2, 1, 0, 2, 4, 1, 0];
    let mixed = [0, -2, -3, -1, -2, 1, -2, 0, 1, -1, -2, 0];
    let settled = [0, 4, -3, -1, 4, 1, 4, 0, 1, -1, 4, 0];
    let early = [0, -1, -1, -1, -1, 1, -1, 0, 1, -1, -1, 0];
    let values = |n: usize, seed| {
        pattern(n, seed, 3.)
            .into_iter()
            .map(|x| x.round())
            .collect::<Vec<_>>()
    };
    let x = values(M * H, 20);
    let gate = values(R * F * H, 21);
    let up = values(R * F * H, 22);
    let down = values(R * H * F, 23);
    let tg = values(TR * F * H, 31);
    let tu = values(TR * F * H, 32);
    let td = values(TR * H * F, 33);
    let gs = [1., 0.5, 0.25, 0.5, 0.25, 1., 0.5];
    let us = [0.5, 0.25, 0.5, 1., 0.5, 0.25, 0.5];
    let a = Element::f32();
    for device in &seismic_native_tests::every_device() {
        let normalized = f32_tensor(device, &[m, h], &x);
        let routes = u32_tensor(device, &[m, k], &ids);
        let eg = f32_tensor(device, &[r, f, h], &gate);
        let eu = f32_tensor(device, &[r, f, h], &up);
        let ed = f32_tensor(device, &[r, h, f], &down);
        let tier_gate = f32_tensor(device, &[tr, f, h], &tg);
        let tier_up = f32_tensor(device, &[tr, f, h], &tu);
        let tier_down = f32_tensor(device, &[tr, h, f], &td);
        let gate_scale = f32_tensor(device, &[e], &gs);
        let up_scale = f32_tensor(device, &[e], &us);
        let weights = f32_tensor(device, &[m, k], &[0.25; M * K]);
        let base = f32_tensor(device, &[m, h], &[1.; M * H]);
        for (first, last, late) in [
            (mixed, settled, false),
            (bank, bank, false),
            (early, settled, true),
        ] {
            let initial = i32_tensor(device, &[m, k], &first);
            let sources = i32_tensor(device, &[m, k], &last);
            // A stale or re-read hit would observe a different bank slot.
            let replay = last
                .iter()
                .zip(first)
                .map(|(&v, before)| if before >= 0 { (before + 1) % R as i32 } else { v })
                .collect::<Vec<_>>();
            let back = i32_tensor(device, &[m, k], &replay);
            for gated in [true, false] {
                let mut full = poison(device, &[m, k, f]);
                let mut split = poison(device, &[m, k, f]);
                if gated {
                    device
                        .prepare_kernel::<routed_gate_up::Entry>(&routed_gate_up::Spec {
                            act: routed_gate_up::GluActivation::Relu,
                            glu_limit: None,
                            gate_cap: None,
                            up_cap: None,
                            a,
                            egw: a,
                            euw: a,
                            has_tier_gate: true,
                            has_tier_up: true,
                            has_gate_scale: true,
                            has_up_scale: true,
                            precision: PrecisionContract::Exact,
                        })
                        .unwrap()
                        .dispatch_in_place(&routed_gate_up::Args {
                            normalized: &normalized,
                            routes: CertifiedTensor::host(&routes),
                            sources: CertifiedTensor::host(&sources),
                            expert_gate: &eg,
                            expert_up: &eu,
                            tier_gate: Some(&tier_gate),
                            tier_up: Some(&tier_up),
                            gate_scale: Some(&gate_scale),
                            up_scale: Some(&up_scale),
                            product: &mut full,
                        })
                        .unwrap();
                    use routed_gate_up_part::DecodePass as Pass;
                    for (pass, source) in [
                        (if late { Pass::Full } else { Pass::HitsOnly }, &initial),
                        (if late { Pass::Late } else { Pass::BackNonHits }, &back),
                    ] {
                        device
                            .prepare_kernel::<routed_gate_up_part::Entry>(&routed_gate_up_part::Spec {
                                pass,
                                act: routed_gate_up_part::GluActivation::Relu,
                                glu_limit: None,
                                gate_cap: None,
                                up_cap: None,
                                a,
                                egw: a,
                                euw: a,
                                has_tier_gate: true,
                                has_tier_up: true,
                                has_gate_scale: true,
                                has_up_scale: true,
                                precision: PrecisionContract::Exact,
                            })
                            .unwrap()
                            .dispatch_in_place(&routed_gate_up_part::Args {
                                normalized: &normalized,
                                routes: CertifiedTensor::host(&routes),
                                initial_sources: CertifiedTensor::host(&initial),
                                sources: CertifiedTensor::host(source),
                                expert_gate: &eg,
                                expert_up: &eu,
                                tier_gate: Some(&tier_gate),
                                tier_up: Some(&tier_up),
                                gate_scale: Some(&gate_scale),
                                up_scale: Some(&up_scale),
                                product: &mut split,
                            })
                            .unwrap();
                    }
                } else {
                    device
                        .prepare_kernel::<routed_up::Entry>(&routed_up::Spec {
                            act: routed_up::UpActivation::Relu2,
                            a,
                            euw: a,
                            has_tier_up: true,
                            has_up_scale: true,
                            precision: PrecisionContract::Exact,
                        })
                        .unwrap()
                        .dispatch_in_place(&routed_up::Args {
                            normalized: &normalized,
                            routes: CertifiedTensor::host(&routes),
                            sources: CertifiedTensor::host(&sources),
                            expert_up: &eu,
                            tier_up: Some(&tier_up),
                            up_scale: Some(&up_scale),
                            product: &mut full,
                        })
                        .unwrap();
                    use routed_up_part::DecodePass as Pass;
                    for (pass, source) in [
                        (if late { Pass::Full } else { Pass::HitsOnly }, &initial),
                        (if late { Pass::Late } else { Pass::BackNonHits }, &back),
                    ] {
                        device
                            .prepare_kernel::<routed_up_part::Entry>(&routed_up_part::Spec {
                                pass,
                                act: routed_up_part::UpActivation::Relu2,
                                a,
                                euw: a,
                                has_tier_up: true,
                                has_up_scale: true,
                                precision: PrecisionContract::Exact,
                            })
                            .unwrap()
                            .dispatch_in_place(&routed_up_part::Args {
                                normalized: &normalized,
                                routes: CertifiedTensor::host(&routes),
                                initial_sources: CertifiedTensor::host(&initial),
                                sources: CertifiedTensor::host(source),
                                expert_up: &eu,
                                tier_up: Some(&tier_up),
                                up_scale: Some(&up_scale),
                                product: &mut split,
                            })
                            .unwrap();
                    }
                }
                let mut expected = vec![0.; M * K * F];
                let mut reference = vec![0.; M * K * H];
                for (choice, src) in last.iter().copied().enumerate() {
                    if src == -1 {
                        continue;
                    }
                    let (g, u, d, slot) = if src >= 0 {
                        (&gate, &up, &down, src as usize)
                    } else {
                        (&tg, &tu, &td, (-src - 2) as usize)
                    };
                    let row = choice / K;
                    let input = &x[row * H..(row + 1) * H];
                    let expert = ids[choice] as usize;
                    for col in 0..F {
                        let start = (slot * F + col) * H;
                        let up = dot(input, &u[start..start + H]) * us[expert];
                        expected[choice * F + col] = if gated {
                            (dot(input, &g[start..start + H]) * gs[expert]).max(0.) * up
                        } else {
                            up.max(0.).powi(2)
                        };
                    }
                    for col in 0..H {
                        let start = (slot * H + col) * F;
                        reference[choice * H + col] =
                            dot(&expected[choice * F..(choice + 1) * F], &d[start..start + F]);
                    }
                }
                assert_eq!(read_f32(&full), expected);
                let actual = read_f32(&split);
                for (choice, slot) in last.iter().enumerate() {
                    if *slot != -1 {
                        let at = choice * F..(choice + 1) * F;
                        assert_eq!(actual[at.clone()], expected[at], "split activation {choice}");
                    }
                }

                let mut published = poison(device, &[m, k, h]);
                let mut whole = poison(device, &[m, k, h]);
                use routed_down_project::DecodePass as Pass;
                let project = |pass, source: &Tensor, product: &Tensor, published: &mut Tensor| {
                    device
                        .prepare_kernel::<routed_down_project::Entry>(&routed_down_project::Spec {
                            a,
                            edw: a,
                            pass,
                            has_tier_down: true,
                            precision: PrecisionContract::Exact,
                        })
                        .unwrap()
                        .dispatch_in_place(&routed_down_project::Args {
                            product,
                            initial_sources: CertifiedTensor::host(&initial),
                            sources: CertifiedTensor::host(source),
                            expert_down: &ed,
                            tier_down: Some(&tier_down),
                            published,
                        })
                        .unwrap();
                };
                project(Pass::Full, &sources, &full, &mut whole);
                project(
                    if late { Pass::Full } else { Pass::HitsOnly },
                    &initial,
                    &split,
                    &mut published,
                );
                project(
                    if late { Pass::Late } else { Pass::BackNonHits },
                    &back,
                    &split,
                    &mut published,
                );
                assert_eq!(read_f32(&whole), reference);
                assert_eq!(whole.read_to_host().unwrap(), published.read_to_host().unwrap());
                let mut direct = poison(device, &[m, h]);
                let mut joined = poison(device, &[m, h]);
                device
                    .prepare_kernel::<routed_down::Entry>(&routed_down::Spec {
                        a,
                        r: a,
                        edw: a,
                        has_tier_down: true,
                        precision: PrecisionContract::Exact,
                    })
                    .unwrap()
                    .dispatch_in_place(&routed_down::Args {
                        base: &base,
                        product: &full,
                        sources: CertifiedTensor::host(&sources),
                        weights: &weights,
                        expert_down: &ed,
                        tier_down: Some(&tier_down),
                        out: &mut direct,
                    })
                    .unwrap();
                device
                    .prepare_kernel::<routed_down_sited::Entry>(&routed_down_sited::Spec {
                        a,
                        r: a,
                        has_site_ticket: false,
                        precision: PrecisionContract::Exact,
                    })
                    .unwrap()
                    .call(
                        &seismic::Charges::tally(device),
                        routed_down_sited::Args {
                            base: &base,
                            published: &published,
                            weights: &weights,
                            site_ticket: None,
                            out: &mut joined,
                        },
                    )
                    .unwrap();
                assert_eq!(direct.read_to_host().unwrap(), joined.read_to_host().unwrap());
                for (i, got) in read_f32(&joined).iter().enumerate() {
                    let sum = (0..K)
                        .map(|j| reference[(i / H * K + j) * H + i % H] * 0.25)
                        .sum::<f32>();
                    assert_eq!(*got, 1. + sum);
                }
            }
        }
    }
}

fn relative_error(label: &str, actual: &[f32], expected: &[f32], limit: f64) {
    assert_eq!(actual.len(), expected.len());
    let norm = expected.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
    assert!(norm > 0., "{label} reference is silent");
    let error = actual
        .iter()
        .zip(expected)
        .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
        .sum::<f64>();
    let rel = (error / norm).sqrt();
    assert!(rel < limit, "{label} relative L2 error {rel} exceeds {limit}");
}

#[test]
fn packed_up_and_grouped_rotation_apply_recipes_at_the_correct_publications() {
    let (m, h, f, e, k, tile) = (6usize, 256usize, 256usize, 4usize, 2usize, 32usize);
    let b = m * k;
    let seed = 0x4552_474F_5248_5431u64;
    let layer = 3;
    let a = Element::bf16();
    let shape = &[e as u64, f as u64, h as u64];
    let routes = (0..m * k).map(|i| ((i * 3 + 1) % e) as i32).collect::<Vec<_>>();
    for device in &seismic_native_tests::every_device() {
        let grouped::Tables {
            order,
            inverse,
            blocks,
            used,
            ..
        } = grouped::run(device, &routes, k, e, tile, b, 0..m).unwrap();
        let rows = i32_tensor(device, &[b as u64, tile as u64], &order);
        let table = u32_tensor(device, &[b as u64], &blocks);
        let used = u32_tensor(device, &[1], &[used]);
        let placement = i32_tensor(device, &[e as u64], &[-2, -3, -4, -5]);
        let dims = &[m as u64, k as u64];
        let ids = u32_tensor(
            device,
            dims,
            &routes.iter().map(|&x| x as u32).collect::<Vec<_>>(),
        );
        let sources = i32_tensor(device, dims, &routes);
        for (repr, start, scale, limit) in [("iq2xxs", 7101, 0.5, 5e-2), ("mxfp8g32a8", 7201, 0.25, 2e-2)] {
            let (up, w_up) = packed_weight(device, repr, shape, start + 1);
            let (down, w_down) = packed_weight(device, repr, shape, start + 2);
            let euw = up.element();
            let edw = down.element();
            let x = pattern(m * h, start, scale)
                .into_iter()
                .map(bf16_round)
                .collect::<Vec<_>>();
            let normalized = bf16_tensor(device, &[m as u64, h as u64], &x);
            let mut out = bf16_tensor(
                device,
                &[b as u64, tile as u64, h as u64],
                &vec![f32::NAN; b * tile * h],
            );
            device
                .prepare_kernel::<routed_experts_up::Entry>(&routed_experts_up::Spec {
                    act: routed_experts_up::UpActivation::Relu2,
                    use_rht: true,
                    a,
                    euw,
                    edw,
                    has_records_up: false,
                    has_records_down: false,
                    has_up_scale: false,
                    precision: PrecisionContract::Exact,
                })
                .unwrap()
                .dispatch_with_dims(
                    &routed_experts_up::Args {
                        normalized: &normalized,
                        order: CertifiedTensor::host(&rows),
                        blocks: CertifiedTensor::host(&table),
                        used: &used,
                        placement: CertifiedTensor::host(&placement),
                        expert_up: &up,
                        expert_down: &down,
                        records_up: None,
                        records_down: None,
                        up_scale: None,
                        rht_seed: seed,
                        rht_layer: layer,
                        out: &mut out,
                    },
                    &Default::default(),
                    &[("R", 0)],
                )
                .unwrap();
            let actual = read_bf16(&out);
            let inputs = operands::recipe_rows(&x, h, euw.operand_recipe());
            let mut activated = Vec::new();
            let mut expected = Vec::new();
            let mut observed = Vec::new();
            for (choice, &slot) in inverse.iter().enumerate() {
                let row = choice / k;
                let expert = routes[choice] as usize;
                let x = &inputs[row * h..(row + 1) * h];
                let mut product = (0..f)
                    .map(|col| {
                        let offset = (expert * f + col) * h;
                        let u = bf16_round(dot(x, &w_up[offset..offset + h])).max(0.);
                        bf16_round(u * u)
                    })
                    .collect::<Vec<_>>();
                activated.extend_from_slice(&product);
                rht::transform_row_f32(&mut product, seed, layer, rht::Role::Down, 0);
                for v in &mut product {
                    *v = bf16_round(*v);
                }
                let product = operands::recipe_rows(&product, f, edw.operand_recipe());
                for col in 0..h {
                    let offset = (expert * h + col) * f;
                    expected.push(dot(&product, &w_down[offset..offset + f]));
                    observed.push(actual[slot as usize * h + col]);
                }
            }
            relative_error(repr, &observed, &expected, limit);
            let mut product = bf16_tensor(
                device,
                &[m as u64, k as u64, f as u64],
                &vec![f32::NAN; m * k * f],
            );
            device
                .prepare_kernel::<routed_up::Entry>(&routed_up::Spec {
                    act: routed_up::UpActivation::Relu2,
                    a,
                    euw,
                    has_tier_up: false,
                    has_up_scale: false,
                    precision: PrecisionContract::Exact,
                })
                .unwrap()
                .dispatch_with_dims(
                    &routed_up::Args {
                        normalized: &normalized,
                        routes: CertifiedTensor::host(&ids),
                        sources: CertifiedTensor::host(&sources),
                        expert_up: &up,
                        tier_up: None,
                        up_scale: None,
                        product: &mut product,
                    },
                    &Default::default(),
                    &[("TR", 0), ("E", e as u64)],
                )
                .unwrap();
            relative_error("packed up", &read_bf16(&product), &activated, limit);
            let mut part = bf16_tensor(
                device,
                &[m as u64, k as u64, f as u64],
                &vec![f32::NAN; m * k * f],
            );
            device
                .prepare_kernel::<routed_up_part::Entry>(&routed_up_part::Spec {
                    act: routed_up_part::UpActivation::Relu2,
                    pass: routed_up_part::DecodePass::Full,
                    a,
                    euw,
                    has_tier_up: false,
                    has_up_scale: false,
                    precision: PrecisionContract::Exact,
                })
                .unwrap()
                .dispatch_with_dims(
                    &routed_up_part::Args {
                        normalized: &normalized,
                        routes: CertifiedTensor::host(&ids),
                        initial_sources: CertifiedTensor::host(&sources),
                        sources: CertifiedTensor::host(&sources),
                        expert_up: &up,
                        tier_up: None,
                        up_scale: None,
                        product: &mut part,
                    },
                    &Default::default(),
                    &[("TR", 0), ("E", e as u64)],
                )
                .unwrap();
            assert_eq!(product.read_to_host().unwrap(), part.read_to_host().unwrap());
        }
    }
}

#[test]
fn packed_activation_peak_beyond_2048_reaches_gate_and_down() {
    let a = Element::bf16();
    const WIDTH: usize = 2560;
    const N: usize = 128;
    let shape = &[2, N as u64, WIDTH as u64];
    let tail = |seed| {
        let mut values = pattern(WIDTH, seed, 0.5);
        for v in &mut values[2048..] {
            *v *= 16.;
        }
        values[WIDTH - 1] = 32.;
        values.into_iter().map(bf16_round).collect::<Vec<_>>()
    };
    for device in &seismic_native_tests::every_device() {
        let routes = u32_tensor(device, &[1, 2], &[0, 1]);
        let sources = i32_tensor(device, &[1, 2], &[0, 1]);
        for repr in ["nvfp4g16a4", "nvfp4g16a4f"] {
            let (gate, g) = packed_weight(device, repr, shape, 9101);
            let (up, u) = packed_weight(device, repr, shape, 9103);
            let w = gate.element();
            let x = tail(9107);
            let quantized = operands::recipe_rows(&x, WIDTH, w.operand_recipe());
            let mut product = bf16_tensor(device, &[1, 2, N as u64], &[f32::NAN; 2 * N]);
            device
                .prepare_kernel::<routed_gate_up::Entry>(&routed_gate_up::Spec {
                    act: routed_gate_up::GluActivation::Silu,
                    glu_limit: None,
                    gate_cap: None,
                    up_cap: None,
                    a,
                    egw: w,
                    euw: w,
                    has_tier_gate: false,
                    has_tier_up: false,
                    has_gate_scale: false,
                    has_up_scale: false,
                    precision: PrecisionContract::Exact,
                })
                .unwrap()
                .dispatch_with_dims(
                    &routed_gate_up::Args {
                        normalized: &bf16_tensor(device, &[1, WIDTH as u64], &x),
                        routes: CertifiedTensor::host(&routes),
                        sources: CertifiedTensor::host(&sources),
                        expert_gate: &gate,
                        expert_up: &up,
                        tier_gate: None,
                        tier_up: None,
                        gate_scale: None,
                        up_scale: None,
                        product: &mut product,
                    },
                    &Default::default(),
                    &[("E", 2), ("TR", 0)],
                )
                .unwrap();
            let expected = g
                .chunks_exact(WIDTH)
                .zip(u.chunks_exact(WIDTH))
                .map(|(g, u)| {
                    let gate = bf16_round(dot(&quantized, g));
                    let up = bf16_round(dot(&quantized, u));
                    bf16_round(gate / (1. + (-gate).exp()) * up)
                })
                .collect::<Vec<_>>();
            relative_error("wide gate", &read_bf16(&product), &expected, 1.5e-2);
            let rows = [tail(9207), tail(9208)].concat();
            let quant = operands::recipe_rows(&rows, WIDTH, w.operand_recipe());
            let mut out = poison(device, &[1, N as u64]);
            let scores = [0.6, 0.4];
            device
                .prepare_kernel::<routed_down::Entry>(&routed_down::Spec {
                    a,
                    r: Element::f32(),
                    edw: w,
                    has_tier_down: false,
                    precision: PrecisionContract::Exact,
                })
                .unwrap()
                .dispatch_with_dims(
                    &routed_down::Args {
                        base: &f32_tensor(device, &[1, N as u64], &[0.; N]),
                        product: &bf16_tensor(device, &[1, 2, WIDTH as u64], &rows),
                        sources: CertifiedTensor::host(&sources),
                        weights: &f32_tensor(device, &[1, 2], &scores),
                        expert_down: &gate,
                        tier_down: None,
                        out: &mut out,
                    },
                    &Default::default(),
                    &[("TR", 0)],
                )
                .unwrap();
            let expected = (0..N)
                .map(|j| {
                    (0..2)
                        .map(|i| {
                            let base = (i * N + j) * WIDTH;
                            scores[i]
                                * bf16_round(dot(&quant[i * WIDTH..(i + 1) * WIDTH], &g[base..base + WIDTH]))
                        })
                        .sum::<f32>()
                })
                .collect::<Vec<_>>();
            relative_error("wide down", &read_f32(&out), &expected, 1.5e-2);
        }
    }
}

/// Operand formation is common to grouped experts and the other consumers
/// of these weights. Check before and after RMS normalization at both widths.
#[test]
fn packed_rows_reach_dense_attention_and_readout_projections() {
    use magnitude_kernels::entries::{
        attention_project, dense_up, per_layer_gate, project_rows, readout_head_rows,
    };
    const K: usize = 256;
    const N: usize = 128;
    let (k, n) = (K as u64, N as u64);
    let a = Element::bf16();
    let nw = Element::f32();
    let norm = (0..K)
        .map(|i| 0.75 + 0.01 * ((i % 13) as f32))
        .collect::<Vec<_>>();
    let eps = 1e-5;
    for device in &seismic_native_tests::every_device() {
        let norm_t = f32_tensor(device, &[k], &norm);
        for (repr, scale) in [("nvfp4g16a4f", 1.5), ("mxfp8g32a8", 0.25)] {
            let (weight, w) = packed_weight(device, repr, &[n, k], 8301);
            let (stack, _) = packed_weight(device, repr, &[1, n, k], 8301);
            let (key, wk) = packed_weight(device, repr, &[64, k], 8302);
            let (value, wv) = packed_weight(device, repr, &[64, k], 8303);
            let elem = weight.element();
            for rows in [1usize, 16] {
                let m = rows as u64;
                let mut src = pattern(rows * K, 8310 + m as u32, scale);
                src[..16].fill(1.25);
                src[16..32].fill(2.25);
                src[0] = 6.;
                src[16] = 6.;
                let residual = f32_tensor(device, &[m, k], &src);
                let indices = u32_tensor(device, &[m], &(0..m as u32).collect::<Vec<_>>());
                let mut plain = Vec::new();
                let mut normalized = Vec::new();
                for x in src.chunks_exact(K) {
                    let inv = (x.iter().map(|v| v * v).sum::<f32>() / K as f32 + eps)
                        .sqrt()
                        .recip();
                    for (&v, &g) in x.iter().zip(&norm) {
                        plain.push(bf16_round(v));
                        normalized.push(bf16_round(v * inv * g));
                    }
                }
                let project = |x: &[f32], w: &[f32]| {
                    let q = operands::recipe_rows(x, K, elem.operand_recipe());
                    q.chunks_exact(K)
                        .flat_map(|row| w.chunks_exact(K).map(move |col| dot(row, col)))
                        .collect::<Vec<_>>()
                };
                let expected = project(&normalized, &w);
                let unnorm = project(&plain, &w);
                let relu = |x: f32| bf16_round(bf16_round(x).max(0.).powi(2));
                let mut raw = bf16_tensor(device, &[m, 1, n], &vec![f32::NAN; rows * N]);
                device
                    .prepare_kernel::<project_rows::Entry>(&project_rows::Spec {
                        a,
                        w: elem,
                        y: a,
                        has_weight_scale: false,
                        has_weight_bound: false,
                        precision: PrecisionContract::Exact,
                    })
                    .unwrap()
                    .dispatch_in_place(&project_rows::Args {
                        source: &bf16_tensor(device, &[m, 1, k], &plain),
                        weight: &stack,
                        weight_scale: None,
                        weight_bound: None,
                        out: &mut raw,
                    })
                    .unwrap();
                relative_error("project rows", &read_bf16(&raw), &unnorm, 2e-2);

                let empty =
                    |width: u64| bf16_tensor(device, &[m, width], &vec![f32::NAN; rows * width as usize]);
                let mut up = empty(n);
                device
                    .prepare_kernel::<dense_up::Entry>(&dense_up::Spec {
                        act: dense_up::UnaryActivation::ReluSq,
                        a,
                        nw,
                        uw: elem,
                        has_norm: true,
                        has_up_scale: false,
                        precision: PrecisionContract::Exact,
                    })
                    .unwrap()
                    .dispatch_in_place(&dense_up::Args {
                        residual: &residual,
                        norm: Some(&norm_t),
                        up_weight: &weight,
                        out_rows: CertifiedTensor::host(&indices),
                        up_scale: None,
                        eps,
                        out: &mut up,
                    })
                    .unwrap();
                relative_error(
                    "dense up",
                    &read_bf16(&up),
                    &expected.iter().copied().map(relu).collect::<Vec<_>>(),
                    2e-2,
                );
                let (mut q, mut keys, mut vals) = (empty(n), empty(64), empty(64));
                device
                    .prepare_kernel::<attention_project::Entry>(&attention_project::Spec {
                        mode: attention_project::ProjectMode::Full,
                        a,
                        nw,
                        y: a,
                        iy: a,
                        qw: elem,
                        gw: elem,
                        kw: elem,
                        vw: elem,
                        iqw: elem,
                        ikw: elem,
                        has_input_norm: true,
                        has_query_weight: true,
                        has_gate_weight: false,
                        has_key_weight: true,
                        has_value_weight: true,
                        has_indexer_query_weight: false,
                        has_indexer_key_weight: false,
                        has_query_scale: false,
                        has_gate_scale: false,
                        has_key_scale: false,
                        has_value_scale: false,
                        has_query_bound: false,
                        has_gate_bound: false,
                        has_key_bound: false,
                        has_value_bound: false,
                        has_query_out: true,
                        has_gate_out: false,
                        has_key_out: true,
                        has_value_out: true,
                        has_indexer_query_out: false,
                        has_indexer_key_out: false,
                        precision: PrecisionContract::Exact,
                    })
                    .unwrap()
                    .dispatch_with_dims(
                        &attention_project::Args {
                            hidden: &residual,
                            input_norm: Some(&norm_t),
                            query_weight: Some(&weight),
                            gate_weight: None,
                            key_weight: Some(&key),
                            value_weight: Some(&value),
                            indexer_query_weight: None,
                            indexer_key_weight: None,
                            query_scale: None,
                            gate_scale: None,
                            key_scale: None,
                            value_scale: None,
                            query_bound: None,
                            gate_bound: None,
                            key_bound: None,
                            value_bound: None,
                            eps,
                            query_out: Some(&mut q),
                            gate_out: None,
                            key_out: Some(&mut keys),
                            value_out: Some(&mut vals),
                            indexer_query_out: None,
                            indexer_key_out: None,
                        },
                        &Default::default(),
                        &[("GR", 0), ("IQ", 0), ("IK", 0)],
                    )
                    .unwrap();
                relative_error("query", &read_bf16(&q), &expected, 2e-2);
                relative_error("keys", &read_bf16(&keys), &project(&normalized, &wk), 2e-2);
                relative_error("values", &read_bf16(&vals), &project(&normalized, &wv), 2e-2);

                let mut head = poison(device, &[m, n]);
                device
                    .prepare_kernel::<readout_head_rows::Entry>(&readout_head_rows::Spec {
                        softcap: None,
                        a,
                        nw,
                        ow: elem,
                        has_norm: true,
                        has_weight_scale: false,
                        precision: PrecisionContract::Exact,
                    })
                    .unwrap()
                    .dispatch_in_place(&readout_head_rows::Args {
                        hidden: &f32_tensor(device, &[m, 1, k], &src),
                        norm: Some(&norm_t),
                        weight: &weight,
                        out_rows: CertifiedTensor::host(&indices),
                        weight_scale: None,
                        eps,
                        out: &mut head,
                    })
                    .unwrap();
                relative_error("readout", &read_f32(&head), &expected, 2e-2);

                let mut gate = empty(n);
                let inputs = pattern(rows * 2 * N, 8312, 1.);
                device
                    .prepare_kernel::<per_layer_gate::Entry>(&per_layer_gate::Spec {
                        act: per_layer_gate::GateActivation::ReluSquared,
                        a,
                        gw: elem,
                        has_gate_scale: false,
                        precision: PrecisionContract::Exact,
                    })
                    .unwrap()
                    .dispatch_in_place(&per_layer_gate::Args {
                        hidden: &residual,
                        gate_weight: &weight,
                        inputs: &f32_tensor(device, &[m, 2, n], &inputs),
                        layer: 0,
                        gate_scale: None,
                        out: &mut gate,
                    })
                    .unwrap();
                let expected = unnorm
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| bf16_round(relu(v) * inputs[2 * (i / N) * N + i % N]))
                    .collect::<Vec<_>>();
                relative_error("per layer gate", &read_bf16(&gate), &expected, 2e-2);
            }
        }
    }
}
