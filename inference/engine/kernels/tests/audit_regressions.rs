//! Runtime and emission checks for the alignment, split selection,
//! activation rounding, and streamed ownership regressions.
#[path = "common/formation.rs"]
mod formation;
#[path = "common/tensors.rs"]
mod tensors;
use magnitude_kernels::entries::*;
use seismic::{
    kernel::{CertifiedTensor, RowRegime},
    BackendName, Charges, Element, PrecisionContract, Tensor,
};
use seismic_lang::{program::ConstValue, registry, types::DType};
use tensors::{f32_tensor, i32_tensor, read_f32, tensor, u32_tensor};

#[test]
fn vulkan_project_segments_nvfp4_recipe1_compiles() {
    let target = formation::floor(BackendName::Vulkan);
    for count in 2..=4 {
        let mut b = formation::bindings::<project_segments::Entry>();
        for i in 0..count {
            b.reprs.insert(
                format!("W{i}"),
                Element::named("nvfp4g16a4@rows16").unwrap().id(),
            );
            b.known_dims.insert(format!("N{i}"), 2048);
            if i >= 2 {
                for name in ["w", "y"] {
                    b.optional_ports.insert(format!("{name}{i}"), true);
                }
            }
        }
        b.known_dims.insert("K".into(), 2048);
        let prepared = formation::form::<project_segments::Entry>(&target, &b, RowRegime::Prefill);
        let outputs = prepared
            .dispatch_layout()
            .tensor_params
            .iter()
            .filter(|t| t.name.starts_with('y'))
            .count();
        assert_eq!(outputs, count);
    }
}

fn encode_16bit(element: Element, values: &[f32]) -> Vec<u8> {
    if element == Element::bf16() {
        values
            .iter()
            .flat_map(|v| ((registry::bf16_round(*v).to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    } else if element == Element::f16() {
        values
            .iter()
            .flat_map(|v| registry::f16_bits(*v).to_le_bytes())
            .collect()
    } else {
        panic!("expected bf16 or f16, got {element:?}");
    }
}

fn decode_16bit(element: Element, bytes: &[u8]) -> Vec<f32> {
    if element == Element::bf16() {
        bytes
            .chunks_exact(2)
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
            .collect()
    } else if element == Element::f16() {
        bytes
            .chunks_exact(2)
            .map(|b| registry::f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect()
    } else {
        panic!("expected bf16 or f16, got {element:?}");
    }
}

fn round_16bit(element: Element, value: f32) -> f32 {
    if element == Element::bf16() {
        registry::bf16_round(value)
    } else if element == Element::f16() {
        registry::f16_round(value)
    } else {
        panic!("expected bf16 or f16, got {element:?}");
    }
}

#[test]
fn metal_gemm_4byte_offset_subviews_match_scalar_reference() {
    let Some(device) = seismic_native_tests::fresh_device(BackendName::Metal) else {
        return;
    };
    let charges = Charges::tally(&device);
    let m = 65usize;
    let k = 64usize;
    let n = 16usize;

    let src_vals: Vec<f32> = (0..m * k)
        .map(|i| ((i % 19) as f32 - 9.0) * 0.125)
        .collect();
    let w_vals: Vec<f32> = (0..n * k)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.0625)
        .collect();
    let u_vals: Vec<f32> = (0..n * k)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.0625)
        .collect();
    let out_rows_bytes: Vec<u8> = (0..m as i32).flat_map(|r| r.to_le_bytes()).collect();
    let out_rows =
        seismic::Tensor::from_host(&charges, Element::u32(), &[m as u64], &out_rows_bytes).unwrap();
    let ones_f32 = vec![1.0f32; k];
    let norm_f32 = seismic::Tensor::from_host(
        &charges,
        Element::f32(),
        &[k as u64],
        &ones_f32
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();

    for elem in [Element::bf16(), Element::f16()] {
        let src_host: Vec<f32> = src_vals.iter().map(|&v| round_16bit(elem, v)).collect();
        let w_host: Vec<f32> = w_vals.iter().map(|&v| round_16bit(elem, v)).collect();
        let u_host: Vec<f32> = u_vals.iter().map(|&v| round_16bit(elem, v)).collect();

        let src_tensor = seismic::Tensor::from_host(
            &charges,
            elem,
            &[m as u64, k as u64],
            &encode_16bit(elem, &src_host),
        )
        .unwrap();
        let residual_tensor = seismic::Tensor::from_host(
            &charges,
            Element::f32(),
            &[m as u64, k as u64],
            &src_host
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let w_tensor = seismic::Tensor::from_host(
            &charges,
            elem,
            &[n as u64, k as u64],
            &encode_16bit(elem, &w_host),
        )
        .unwrap();
        let u_tensor = seismic::Tensor::from_host(
            &charges,
            elem,
            &[n as u64, k as u64],
            &encode_16bit(elem, &u_host),
        )
        .unwrap();

        let mut expected_store = vec![0.0f32; m * n];
        let mut expected_silu = vec![0.0f32; m * n];
        let mut expected_glu = vec![0.0f32; m * n];
        for r in 0..m {
            let sq_sum: f32 = src_host[r * k..(r + 1) * k].iter().map(|v| v * v).sum();
            let inv = 1.0f32 / (sq_sum / k as f32 + 1e-5f32).sqrt();
            for c in 0..n {
                let mut acc_plain = 0.0f32;
                let mut acc_w = 0.0f32;
                let mut acc_u = 0.0f32;
                for j in 0..k {
                    acc_plain += src_host[r * k + j] * w_host[c * k + j];
                    let x = round_16bit(elem, src_host[r * k + j] * inv);
                    acc_w += x * w_host[c * k + j];
                    acc_u += x * u_host[c * k + j];
                }
                expected_store[r * n + c] = round_16bit(elem, acc_plain);
                let rw = round_16bit(elem, acc_w);
                let ru = round_16bit(elem, acc_u);
                let silu_w = rw / (1.0f32 + (-rw).exp());
                expected_silu[r * n + c] = round_16bit(elem, silu_w);
                expected_glu[r * n + c] = round_16bit(elem, round_16bit(elem, silu_w) * ru);
            }
        }

        let projection = device
            .prepare_kernel::<project_rows::Entry>(&project_rows::Spec {
                a: elem,
                w: elem,
                y: elem,
                has_weight_scale: false,
                has_weight_bound: false,
                precision: PrecisionContract::default(),
            })
            .unwrap();
        let up = device
            .prepare_kernel::<dense_up::Entry>(&dense_up::Spec {
                act: dense_up::UnaryActivation::Silu,
                a: elem,
                nw: Element::f32(),
                uw: elem,
                has_norm: true,
                has_up_scale: false,
                precision: PrecisionContract::default(),
            })
            .unwrap();
        let expand = device
            .prepare_kernel::<dense_expand::Entry>(&dense_expand::Spec {
                act: dense_expand::GluActivation::Silu,
                glu_limit: None,
                gate_cap: None,
                up_cap: None,
                a: elem,
                nw: Element::f32(),
                gw: elem,
                uw: elem,
                has_norm: true,
                has_gate_scale: false,
                has_up_scale: false,
                has_gate_bound: false,
                has_up_bound: false,
                precision: PrecisionContract::default(),
            })
            .unwrap();
        let run = |label: &str, expected: &[f32], call: &mut dyn FnMut(&mut Tensor)| {
            let mut results = Vec::new();
            for offset in [0, 4] {
                let shape = [m as u64, n as u64];
                let backing = Tensor::zeros(&charges, elem, &[(m * n + 4) as u64]).unwrap();
                let mut out = backing.region(elem, &shape, offset).unwrap();
                call(&mut out);
                let got = decode_16bit(elem, &out.read_to_host().unwrap());
                assert_eq!(got.len(), expected.len());
                for (idx, (&actual, &exp)) in got.iter().zip(expected).enumerate() {
                    assert!(
                        (actual - exp).abs() <= 0.05 + 0.02 * exp.abs(),
                        "{label} {elem:?} offset={offset} idx={idx}: got {actual}, expected {exp}"
                    );
                }
                results.push(got);
            }
            assert_eq!(results[0], results[1], "{label} {elem:?} offset 0 vs 4");
        };
        run("project_rows", &expected_store, &mut |out| {
            let mut result = out.reshape(&[m as u64, 1, n as u64]).unwrap();
            projection
                .dispatch_in_place(&project_rows::Args {
                    source: &src_tensor.reshape(&[m as u64, 1, k as u64]).unwrap(),
                    weight: &w_tensor.reshape(&[1, n as u64, k as u64]).unwrap(),
                    weight_scale: None,
                    weight_bound: None,
                    out: &mut result,
                })
                .unwrap()
        });
        run("dense_up", &expected_silu, &mut |out| {
            up.dispatch_in_place(&dense_up::Args {
                residual: &residual_tensor,
                norm: Some(&norm_f32),
                up_weight: &w_tensor,
                out_rows: CertifiedTensor::host(&out_rows),
                up_scale: None,
                eps: 1e-5,
                out,
            })
            .unwrap()
        });
        run("dense_expand", &expected_glu, &mut |out| {
            expand
                .dispatch_in_place(&dense_expand::Args {
                    residual: &residual_tensor,
                    norm: Some(&norm_f32),
                    gate_weight: &w_tensor,
                    up_weight: &u_tensor,
                    out_rows: CertifiedTensor::host(&out_rows),
                    gate_scale: None,
                    up_scale: None,
                    gate_bound: None,
                    up_bound: None,
                    eps: 1e-5,
                    out,
                })
                .unwrap()
        });
    }
}

#[test]
fn cuda_routed_experts_use_one_descriptor_list() {
    let target = formation::floor(BackendName::Cuda);
    for p in [
        formation::form::<routed_experts::Entry>(
            &target,
            &formation::bindings::<routed_experts::Entry>(),
            RowRegime::Prefill,
        ),
        formation::form::<routed_experts_up::Entry>(
            &target,
            &formation::bindings::<routed_experts_up::Entry>(),
            RowRegime::Prefill,
        ),
    ] {
        for name in ["order", "blocks", "used"] {
            assert_eq!(
                p.dispatch_layout()
                    .tensor_params
                    .iter()
                    .filter(|t| t.name == name)
                    .count(),
                1,
                "{name}"
            );
        }
    }
}

#[test]
fn attention_rel_bias_uses_the_requested_row_domain() {
    for backend in [
        BackendName::Metal,
        BackendName::Cuda,
        BackendName::Vulkan,
        BackendName::Cpu,
    ] {
        for (m, regime) in [
            (1, RowRegime::Decode),
            (2, RowRegime::Verify),
            (256, RowRegime::Prefill),
        ] {
            let mut b = formation::bindings::<attention_rel_bias::Entry>();
            b.known_dims.insert("M".into(), m);
            let prepared = formation::form::<attention_rel_bias::Entry>(
                &formation::floor(backend),
                &b,
                regime,
            );
            assert_eq!(prepared.bindings().known_dims["M"], m);
            assert!(!prepared.lowered_kernels().is_empty());
        }
    }
}

#[test]
fn vulkan_attention_output_unrounded_forms() {
    for backend in [BackendName::Vulkan, BackendName::Metal] {
        for unrounded in [false, true] {
            for scaled in [false, true] {
                let mut b = formation::bindings::<attention_output::Entry>();
                b.consts
                    .insert("UNROUNDED".into(), ConstValue::Bool(unrounded));
                b.optional_ports.insert("output_scale".into(), scaled);
                let p = formation::form::<attention_output::Entry>(
                    &formation::floor(backend),
                    &b,
                    RowRegime::General,
                );
                assert_eq!(
                    p.dispatch_layout()
                        .tensor_params
                        .iter()
                        .any(|t| t.name == "output_scale"),
                    scaled
                );
            }
        }
    }
}

#[test]
fn metal_attention_output_conditional_round_forms_and_parity() {
    let Some(device) = seismic_native_tests::fresh_device(BackendName::Metal) else {
        return;
    };
    let charges = Charges::tally(&device);
    let bf16 = Element::bf16();
    let d = 64usize;
    let q = 2usize;
    let w = 32usize;
    let k = q * w;
    let sn = 2usize;
    let in_dim = sn + sn * sn;
    let scale = 1.003_906_25f32; // non-trivial scale to exercise Scaled + BF16 rounding delta

    let weight_host: Vec<f32> = (0..d * k)
        .map(|i| round_16bit(bf16, (((i * 7 + 3) % 19) as f32 - 9.0) * 0.03125))
        .collect();
    let weight_tensor = seismic::Tensor::from_host(
        &charges,
        bf16,
        &[d as u64, k as u64],
        &encode_16bit(bf16, &weight_host),
    )
    .unwrap();
    let scale_tensor =
        seismic::Tensor::from_host(&charges, Element::f32(), &[1], &scale.to_le_bytes()).unwrap();
    for m in [1usize, 32usize] {
        let gated_host: Vec<f32> = (0..m * k)
            .map(|i| round_16bit(bf16, (((i * 11 + 5) % 17) as f32 - 8.0) * 0.0625))
            .collect();
        let hidden_host: Vec<f32> = (0..m * sn * d)
            .map(|i| (((i * 5 + 1) % 23) as f32 - 11.0) * 0.1)
            .collect();
        let inject_host: Vec<f32> = (0..m * in_dim)
            .map(|i| 0.25 + ((i % 7) as f32) * 0.125)
            .collect();

        let gated = tensor(
            &device,
            DType::BF16,
            &[m as u64, q as u64, w as u64],
            &gated_host,
        );
        let shape = [m as u64, sn as u64, d as u64];
        let residual = f32_tensor(&device, &shape, &hidden_host);
        let zeros = f32_tensor(&device, &[m as u64, d as u64], &vec![0.; m * d]);
        let post = f32_tensor(
            &device,
            &[m as u64, sn as u64],
            &inject_host
                .chunks_exact(in_dim)
                .flat_map(|row| row[..sn].iter().copied())
                .collect::<Vec<_>>(),
        );
        let combination = f32_tensor(
            &device,
            &[m as u64, sn as u64, sn as u64],
            &inject_host
                .chunks_exact(in_dim)
                .flat_map(|row| row[sn..].iter().copied())
                .collect::<Vec<_>>(),
        );
        for unrounded in [0, 1] {
            let mut projected =
                Tensor::zeros(&charges, Element::f32(), &[m as u64, d as u64]).unwrap();
            let mut result = Tensor::zeros(&charges, Element::f32(), &shape).unwrap();
            device
                .prepare_kernel::<attention_output::Entry>(&attention_output::Spec {
                    unrounded: unrounded != 0,
                    a: bf16,
                    ow: bf16,
                    has_output_scale: true,
                    has_output_bound: false,
                    precision: PrecisionContract::Exact,
                })
                .unwrap()
                .dispatch_in_place(&attention_output::Args {
                    hidden: &zeros,
                    gated: &gated,
                    output_weight: &weight_tensor,
                    output_scale: Some(&scale_tensor),
                    output_bound: None,
                    out: &mut projected,
                })
                .unwrap();
            device
                .prepare_kernel::<stream_join::Entry>(&stream_join::Spec {
                    mode: stream_join::StreamJoinMode::Sinkhorn,
                    has_post: true,
                    has_comb: true,
                    precision: PrecisionContract::Exact,
                })
                .unwrap()
                .dispatch_in_place(&stream_join::Args {
                    residual: &residual,
                    y: &projected,
                    post: Some(&post),
                    comb: Some(&combination),
                    result: &mut result,
                })
                .unwrap();
            let got = read_f32(&result);
            for row in 0..m {
                let inj = &inject_host[row * in_dim..(row + 1) * in_dim];
                let comb = &inj[sn..];
                for col in 0..d {
                    let mut dot = 0.0f32;
                    for j in 0..k {
                        dot += gated_host[row * k + j] * weight_host[col * k + j];
                    }
                    let scaled = dot * scale;
                    let value = if unrounded != 0 {
                        scaled
                    } else {
                        round_16bit(bf16, scaled)
                    };
                    for dst in 0..sn {
                        let mut acc = 0.0f32;
                        for src in 0..sn {
                            acc += comb[src * sn + dst] * hidden_host[row * sn * d + src * d + col];
                        }
                        let expected = acc + value * inj[dst];
                        let actual = got[row * sn * d + dst * d + col];
                        let diff = (actual - expected).abs();
                        assert!(
                            diff <= 1e-4,
                            "M={m} unrounded={unrounded} row={row} dst={dst} col={col}: got {actual}, expected {expected} (diff={diff})"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn routed_gate_up_part_back_non_hits_matches_sourced_non_hits() {
    use seismic::kernel::CertifiedTensor as Ct;
    let f = 4usize;
    let sentinel = -7.;
    for device in seismic_native_tests::every_device() {
        let a = Element::f32();
        let normalized = f32_tensor(&device, &[1, 4], &[1., 2., 3., 4.]);
        let routes = u32_tensor(&device, &[1, 4], &[0, 1, 0, 1]);
        let first = i32_tensor(&device, &[1, 4], &[0, -1, -2, -1]);
        let sources = i32_tensor(&device, &[1, 4], &[0, 1, -2, -1]);
        let expert_gate = f32_tensor(&device, &[2, 4, 4], &[0.5; 32]);
        let expert_up = f32_tensor(&device, &[2, 4, 4], &[0.25; 32]);
        let tier_gate = f32_tensor(&device, &[1, 4, 4], &[1.; 16]);
        let tier_up = f32_tensor(&device, &[1, 4, 4], &[0.125; 16]);
        let scale = f32_tensor(&device, &[2], &[1., 1.]);
        let mut part = f32_tensor(&device, &[1, 4, 4], &[sentinel; 16]);
        let mut whole = f32_tensor(&device, &[1, 4, 4], &[sentinel; 16]);
        device
            .prepare_kernel::<routed_gate_up_part::Entry>(&routed_gate_up_part::Spec {
                pass: routed_gate_up_part::DecodePass::BackNonHits,
                act: routed_gate_up_part::GluActivation::Silu,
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
                routes: Ct::host(&routes),
                initial_sources: Ct::host(&first),
                sources: Ct::host(&sources),
                expert_gate: &expert_gate,
                expert_up: &expert_up,
                tier_gate: Some(&tier_gate),
                tier_up: Some(&tier_up),
                gate_scale: Some(&scale),
                up_scale: Some(&scale),
                product: &mut part,
            })
            .unwrap();
        device
            .prepare_kernel::<routed_gate_up::Entry>(&routed_gate_up::Spec {
                act: routed_gate_up::GluActivation::Silu,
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
                routes: Ct::host(&routes),
                sources: Ct::host(&sources),
                expert_gate: &expert_gate,
                expert_up: &expert_up,
                tier_gate: Some(&tier_gate),
                tier_up: Some(&tier_up),
                gate_scale: Some(&scale),
                up_scale: Some(&scale),
                product: &mut whole,
            })
            .unwrap();
        let part = read_f32(&part);
        let whole = read_f32(&whole);
        assert_eq!(&part[..f], &[sentinel; 4]);
        assert_eq!(&part[f..3 * f], &whole[f..3 * f]);
        assert_eq!(&part[3 * f..], &[sentinel; 4]);
    }
}

#[test]
fn vulkan_operand_recipes_form_across_targets() {
    for (width, matrix) in [(32, true), (32, false), (64, false)] {
        let target = formation::vulkan_profile(256, 32768, width, matrix);
        for repr in [
            "nvfp4g16a4@rows16",
            "nvfp4g16a4f@rows16",
            "mxfp8g32a8@rows16",
        ] {
            let id = Element::named(repr).unwrap().id();
            let mut dense = formation::bindings::<dense_expand::Entry>();
            let mut routed = formation::bindings::<routed_gate_up::Entry>();
            for (b, slots) in [(&mut dense, ["GW", "UW"]), (&mut routed, ["EGW", "EUW"])] {
                for name in slots {
                    *b.reprs.get_mut(name).unwrap() = id;
                }
            }
            formation::form::<dense_expand::Entry>(&target, &dense, RowRegime::Prefill);
            formation::form::<routed_gate_up::Entry>(&target, &routed, RowRegime::Decode);
        }
    }
}

#[test]
fn vulkan_attention_prefill_vector_parts_scales_scratch_and_forms() {
    for width in [32, 64] {
        let target = formation::vulkan_profile(256, 16 * 1024, width, false);
        for s in [64, 192, 448] {
            let mut b = formation::bindings::<attention_kv::Entry>();
            b.known_dims = [
                ("KV".into(), 4),
                ("G".into(), 8),
                ("P".into(), 32),
                ("S".into(), s),
            ]
            .into();
            let p = formation::form::<attention_kv::Entry>(&target, &b, RowRegime::Prefill);
            assert!(!p.lowered_kernels().is_empty());
        }
    }
}
