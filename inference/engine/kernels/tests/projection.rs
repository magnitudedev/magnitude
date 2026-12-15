//! Projection regression contracts across compiler-selected programs.
//! Typed entry points, independent product bounds and selected launch checks.
mod projections;
use projections::*;
#[path = "common/evaluate.rs"]
mod evaluate;
#[path = "common/formation.rs"]
mod formation;
#[path = "projections/layout.rs"]
mod layout;
#[path = "projections/probes.rs"]
mod probes;
use magnitude_ggml::Encoding;
use magnitude_kernels::entries::{dense_expand, packing_bound, project_rows, project_segments};
use seismic_lang::{interp::TensorData, registry::QuantizedComponent};
use seismic_loop_ir::{InterpArg, InterpTensor};

fn devices() -> Vec<Device> {
    use seismic::BackendName::{Cpu, Metal, Vulkan};
    let gpu = if cfg!(target_os = "macos") { Metal } else { Vulkan };
    seismic_native_tests::first_and_cpu(&[gpu], &[gpu, Cpu])
}

#[test]
fn selected_projection_launches_preserve_exact_math() {
    use seismic::kernel::KernelEntry;
    for backend in [
        BackendName::Cuda,
        BackendName::Metal,
        BackendName::Vulkan,
        BackendName::Cpu,
    ] {
        let target = formation::floor(backend);
        for w in [Element::bf16(), Format::Q4K.element(backend.resident_layout())] {
            let spec = project_rows::Spec {
                a: Element::bf16(),
                w,
                y: Element::f32(),
                has_weight_scale: false,
                has_weight_bound: false,
                precision: PrecisionContract::Exact,
            };
            for class in [RowRegime::Decode, RowRegime::Verify, RowRegime::Prefill] {
                let selected = formation::compile(
                    &target,
                    project_rows::Entry::SOURCE_MODULE,
                    project_rows::Entry::ENTRY_NAME,
                    &project_rows::Entry::encode_spec(&spec),
                    PrecisionContract::Exact,
                    class,
                );
                check_exact(&selected);
            }
        }
    }
}

#[test]
fn dense_expand_matches_its_portable_body() {
    use evaluate::{activation, f32_arg, floats, portable, unsigned, zeros};
    let (m, h, f) = (3usize, 256usize, 32usize);
    let norm = pattern(h, 367, 1.);
    let hidden = pattern(m * h, 373, 1.);
    let rows = [2u32, 0];
    for device in devices() {
        for mix in [
            [None, None],
            [Some(Format::Q4K), Some(Format::Q5K)],
            [Some(Format::IQ4_XS); 2],
        ] {
            let shape = [f as u64, h as u64];
            let gate = Weight::new(&device, mix[0], &shape, 881);
            let up = Weight::new(&device, mix[1], &shape, 887);
            let arg = |w: &Weight| {
                let element = w.tensor.element();
                if element == Element::bf16() {
                    activation(element, [f, h], &read_bf16(&w.tensor))
                } else {
                    InterpArg::Tensor(
                        InterpTensor::from_encoded(
                            element.id(),
                            vec![f, h],
                            w.tensor.read_to_host().unwrap(),
                        )
                        .unwrap(),
                    )
                }
            };
            let spec = dense_expand::Spec {
                a: Element::bf16(),
                nw: Element::f32(),
                gw: gate.tensor.element(),
                uw: up.tensor.element(),
                act: dense_expand::GluActivation::Silu,
                glu_limit: None,
                gate_cap: None,
                up_cap: None,
                has_norm: true,
                has_gate_scale: false,
                has_up_scale: false,
                has_gate_bound: false,
                has_up_bound: false,
                precision: PrecisionContract::Exact,
            };
            let expected = portable::<dense_expand::Entry>(
                &spec,
                &[("M", m), ("H", h), ("F", f), ("O", rows.len())],
                vec![
                    ("residual", floats([m, h], &hidden)),
                    ("norm", floats([h], &norm)),
                    ("gate_weight", arg(&gate)),
                    ("up_weight", arg(&up)),
                    ("out_rows", unsigned([2], &[2, 0])),
                    ("eps", f32_arg(EPSILON)),
                    ("out", zeros(DType::BF16, [2, f])),
                ],
                &["out"],
            );
            let actual = dense::expand(&device, &hidden, &norm, &gate, &up, &rows, [None; 2], None);
            assert_eq!(actual, evaluate::read_floats(&expected["out"]), "exact {mix:?}");
        }
    }
}

#[test]
fn dense_expand_clamps_deepseek41s_shared_expert() {
    // Values exactly at, below and above the clamp. The negative gate
    // must remain unclipped while both signs of the up branch clip.
    let (h, f) = (5120usize, 2304usize);
    for device in devices() {
        let make = |column: [f32; 4]| {
            let mut values = vec![0.; h * f];
            for i in 0..f {
                values[i * h] = column[i % 4];
            }
            let tensor = bf16_tensor(&device, &[f as u64, h as u64], &values);
            Weight {
                tensor,
                values: values.into_iter().map(f64::from).collect(),
            }
        };
        let gate = make([16., -12., 8., 10.]);
        let up = make([14., -16., -11., 10.]);
        for m in [1usize, 32] {
            let act = dense::expand(
                &device,
                &vec![1.; m * h],
                &vec![1.; h],
                &gate,
                &up,
                &(0..m as u32).collect::<Vec<_>>(),
                [None; 2],
                Some(10.),
            );
            for row in act.chunks_exact(4) {
                assert_eq!(row[0], 100.);
                assert_eq!(row[1], bf16_round(120. / (1. + 12f32.exp())));
                assert_eq!(row[2], -80.);
                assert_eq!(row[3], 100.);
            }
        }
    }
}

#[test]
fn dense_entries_at_4b_geometry_match_the_host_reference() {
    for device in devices() {
        for m in [1usize, 3, 8, 16, 17] {
            dense::expansion(&device, [Some(Format::Q4K); 2], (m, 2560, 9216), [None; 2], None);
            for format in [Format::Q4K, Format::Q6K] {
                dense::down(&device, Some(format), m, 2560, 9216, None);
            }
        }
    }
}
#[test]
fn cpu_dense_output_o15_o16_partial_h_matches_reference() {
    for device in seismic_native_tests::devices(&[BackendName::Cpu]) {
        for m in [15, 16] {
            dense::down(&device, Some(Format::Q4K), m, 300, 256, None);
        }
    }
}
#[test]
fn cpu_dense_output_h264_panel_aligned_and_exhaustive() {
    for device in seismic_native_tests::devices(&[BackendName::Cpu]) {
        dense::down(&device, Some(Format::Q4K), 1, 264, 256, None);
    }
}
fn mixed_segment_spec(layout: Layout) -> project_segments::Spec {
    project_segments::Spec {
        a: Element::bf16(),
        w0: Element::f16(),
        w1: Format::NVFP4_A4.element(layout),
        w2: Format::NVFP4.element(layout),
        w3: Format::NVFP4_A4.element(layout),
        y: Element::f32(),
        has_w2: true,
        has_w3: true,
        has_y2: true,
        has_y3: true,
        has_w0_scale: false,
        has_w1_scale: false,
        has_w2_scale: false,
        has_w3_scale: true,
        has_w0_bound: false,
        has_w1_bound: false,
        has_w2_bound: false,
        has_w3_bound: false,
        precision: PrecisionContract::Exact,
    }
}

#[test]
fn projection_operand_recipes_form_on_metal_under_exact_precision() {
    use seismic::kernel::KernelEntry;
    let backend = BackendName::Metal;
    let target = formation::floor(backend);
    for format in [Format::NVFP4, Format::NVFP4_A4] {
        let spec = project_rows::Spec {
            a: Element::bf16(),
            w: format.element(backend.resident_layout()),
            y: Element::f32(),
            has_weight_scale: false,
            has_weight_bound: false,
            precision: PrecisionContract::Exact,
        };
        let program = formation::compile(
            &target,
            project_rows::Entry::SOURCE_MODULE,
            project_rows::Entry::ENTRY_NAME,
            &project_rows::Entry::encode_spec(&spec),
            PrecisionContract::Exact,
            RowRegime::Decode,
        );
        check_exact(&program);
    }
    let spec = mixed_segment_spec(backend.resident_layout());
    let program = formation::compile(
        &target,
        project_segments::Entry::SOURCE_MODULE,
        project_segments::Entry::ENTRY_NAME,
        &project_segments::Entry::encode_spec(&spec),
        PrecisionContract::Exact,
        RowRegime::Verify,
    );
    check_exact(&program);
}

fn one_hot_nvfp4(fmt: Format, shape: Vec<usize>) -> InterpArg {
    let elem = fmt.element(Layout::Rows16);
    let mut packet = [0u8; 36];
    packet[..4].fill(0x38); // UE4M3 +1
    packet[4] = 2; // E2M1 +1 at k=0
    let bytes = elem
        .repack_host(
            fmt.source(),
            &shape.iter().map(|&d| d as u64).collect::<Vec<_>>(),
            &packet.repeat(shape.iter().product::<usize>() / 64),
        )
        .unwrap();
    InterpArg::Tensor(InterpTensor::from_encoded(elem.id(), shape, bytes).unwrap())
}

#[test]
fn projection_prepares_only_activations_requested_by_each_weight() {
    use evaluate::{activation, portable, zeros};
    // Both weights pick only x[0]. x[1] sets the local NVFP4 scale,
    // independently in each group. The incoming BF16 values are exact.
    let mut x = vec![0.; 128];
    x[..2].copy_from_slice(&[0.375, 6.]);
    x[64..66].copy_from_slice(&[0.75, 12.]);
    let a = Element::bf16();
    let plain = Element::f16();
    let mut one_hot = vec![0.; 128];
    one_hot[0] = 1.;
    one_hot[64] = 1.;
    for (w, arg, expected) in [
        (
            plain,
            activation(plain, [2, 1, 64], &one_hot),
            [0.375, 0.75],
        ),
        (
            Format::NVFP4.element(Layout::Rows16),
            one_hot_nvfp4(Format::NVFP4, vec![2, 1, 64]),
            [0.375, 0.75],
        ),
        (
            Format::NVFP4_A4.element(Layout::Rows16),
            one_hot_nvfp4(Format::NVFP4_A4, vec![2, 1, 64]),
            [0.5, 1.],
        ),
    ] {
        let result = portable::<project_rows::Entry>(
            &project_rows::Spec {
                a,
                w,
                y: Element::f32(),
                has_weight_scale: false,
                has_weight_bound: false,
                precision: PrecisionContract::Exact,
            },
            &[("M", 1), ("G", 2), ("N", 1), ("K", 64)],
            vec![
                ("source", activation(a, [1, 2, 64], &x)),
                ("weight", arg),
                ("out", zeros(DType::F32, [1, 2, 1])),
            ],
            &["out"],
        );
        assert_eq!(evaluate::read_floats(&result["out"]), expected, "{w:?}");
    }

    let result = portable::<project_segments::Entry>(
        &mixed_segment_spec(Layout::Rows16),
        &[
            ("M", 2),
            ("K", 64),
            ("N0", 1),
            ("N1", 1),
            ("N2", 1),
            ("N3", 1),
        ],
        vec![
            ("source", activation(a, [2, 64], &x)),
            ("w0", activation(plain, [1, 64], &one_hot[..64])),
            ("w1", one_hot_nvfp4(Format::NVFP4_A4, vec![1, 64])),
            ("w2", one_hot_nvfp4(Format::NVFP4, vec![1, 64])),
            ("w3", one_hot_nvfp4(Format::NVFP4_A4, vec![1, 64])),
            ("w3_scale", evaluate::floats([1], &[0.5])),
            ("y0", zeros(DType::F32, [2, 1])),
            ("y1", zeros(DType::F32, [2, 1])),
            ("y2", zeros(DType::F32, [2, 1])),
            ("y3", zeros(DType::F32, [2, 1])),
        ],
        &["y0", "y1", "y2", "y3"],
    );
    assert_eq!(evaluate::read_floats(&result["y0"]), [0.375, 0.75]);
    assert_eq!(evaluate::read_floats(&result["y1"]), [0.5, 1.]);
    assert_eq!(evaluate::read_floats(&result["y2"]), [0.375, 0.75]);
    assert_eq!(evaluate::read_floats(&result["y3"]), [0.25, 0.5]);
}

#[test]
fn block_projections_preserve_independent_recipes() {
    use evaluate::{activation, f32_arg, floats, portable, read_floats, unsigned, zeros};
    use magnitude_kernels::entries::{attention_output, gated_delta_project};

    let plain = Format::NVFP4;
    let quant = Format::NVFP4_A4;
    let a = Element::bf16();
    let w = plain.element(Layout::Rows16);
    let w4 = quant.element(Layout::Rows16);
    // The first row has local scale 1. The midpoint 0.75 rounds to even
    // (1.0). The second row has scale 2, so 0.375 falls below the first midpoint.
    let mut x = [0.; 128];
    x[..2].copy_from_slice(&[0.75, 6.]);
    x[64..66].copy_from_slice(&[0.375, 12.]);
    let result = portable::<gated_delta_project::Entry>(
        &gated_delta_project::Spec {
            a,
            nw: Element::f32(),
            qw: w4,
            gw: w,
            aw: w,
            bw: w4,
            has_input_norm: false,
            has_qkv_bound: false,
            has_gate_bound: false,
            precision: PrecisionContract::Exact,
        },
        &[("M", 2), ("H", 64), ("PT", 1), ("NK", 1), ("NV", 1), ("W", 1)],
        vec![
            ("hidden", floats([2, 1, 64], &x)),
            ("qkv_weight", one_hot_nvfp4(quant, vec![3, 64])),
            ("gate_weight", one_hot_nvfp4(plain, vec![1, 64])),
            ("alpha_weight", one_hot_nvfp4(plain, vec![1, 64])),
            ("beta_weight", one_hot_nvfp4(quant, vec![1, 64])),
            ("eps", f32_arg(EPSILON)),
            ("out", zeros(DType::BF16, [2, 6])),
        ],
        &["out"],
    );
    assert_eq!(
        read_floats(&result["out"]),
        [1., 1., 1., 0.75, 0.75, 1., 0., 0., 0., 0.375, 0.375, 0.]
    );

    let result = portable::<dense_expand::Entry>(
        &dense_expand::Spec {
            a,
            nw: Element::f32(),
            gw: w4,
            uw: w,
            act: dense_expand::GluActivation::Relu,
            glu_limit: None,
            gate_cap: None,
            up_cap: None,
            has_norm: false,
            has_gate_scale: true,
            has_up_scale: false,
            has_gate_bound: false,
            has_up_bound: false,
            precision: PrecisionContract::Exact,
        },
        &[("M", 2), ("H", 64), ("O", 2), ("F", 1)],
        vec![
            ("residual", floats([2, 64], &x)),
            ("gate_weight", one_hot_nvfp4(quant, vec![1, 64])),
            ("up_weight", one_hot_nvfp4(plain, vec![1, 64])),
            ("out_rows", unsigned([2], &[1, 0])),
            ("gate_scale", floats([1], &[0.5])),
            ("eps", f32_arg(EPSILON)),
            ("out", zeros(DType::BF16, [2, 1])),
        ],
        &["out"],
    );
    assert_eq!(read_floats(&result["out"]), [0., 0.375]);

    for unrounded in [true, false] {
        let result = portable::<attention_output::Entry>(
            &attention_output::Spec {
                a,
                ow: w4,
                unrounded,
                has_output_scale: true,
                has_output_bound: false,
                precision: PrecisionContract::Exact,
            },
            &[("M", 2), ("D", 1), ("Q", 2), ("W", 32)],
            vec![
                ("hidden", floats([2, 1], &[1., 2.])),
                ("gated", activation(a, [2, 2, 32], &x)),
                ("output_weight", one_hot_nvfp4(quant, vec![1, 64])),
                ("output_scale", floats([1], &[0.3])),
                ("out", zeros(DType::F32, [2, 1])),
            ],
            &["out"],
        );
        let delta = if unrounded { 0.3 } else { bf16_round(0.3) };
        assert_eq!(read_floats(&result["out"]), [1. + delta, 2.]);
    }
}

#[test]
fn grouped_project_rows_matches_per_group_products() {
    for device in devices() {
        for format in [
            None,
            Some(Format::Q4K),
            Some(Format::NVFP4_A4),
            Some(Format::IQ4_XS),
        ] {
            for m in [1, 3, 17, 65] {
                dense::grouped(&device, format, (m, 3, 48, 512), None, DType::F32);
                dense::grouped(&device, format, (m, 3, 48, 512), Some(0.375), DType::BF16);
            }
        }
    }
}
#[test]
fn dense_and_attention_scaled_projections_match_the_host() {
    for device in devices() {
        for format in [Format::Q4K, Format::NVFP4, Format::NVFP4_A4] {
            let f = Some(format);
            for m in [1, 3, 17, 65] {
                eprintln!("scaled projections on {:?}: format={format:?} rows={m}", device.backend());
                dense::expansion(&device, [f; 2], (m, 512, 272), [Some(0.375), Some(0.5)], None);
                dense::down(&device, f, m, 272, 512, Some(0.625));
                blocks::attention(
                    &device,
                    m,
                    512,
                    [
                        Some((f, 256)),
                        Some((f, 256)),
                        Some((f, 128)),
                        Some((f, 128)),
                        None,
                        None,
                    ],
                    true,
                    false,
                );
                for unrounded in [false, true] {
                    blocks::output(&device, f, (m, 272, 4, 128), Some(0.5), unrounded);
                }
            }
        }
    }
}
#[test]
fn recurrent_project_checks_all_four_independent_tables() {
    for device in devices() {
        for mix in [
            [Some(Format::Q5K), Some(Format::Q4K), None, None],
            [Some(Format::IQ4_XS); 4],
            [Encoding::Iq2S, Encoding::Iq3Xxs, Encoding::Iq1S, Encoding::Iq4Nl]
                .map(|e| Some(Format::rounded(e))),
        ] {
            for m in [1, 8, 17] {
                blocks::recurrent(&device, m, mix, 97);
            }
        }
    }
}
#[test]
fn attention_project_six_segments_match_independent_products() {
    for device in devices() {
        for m in [1, 8, 17, 65] {
            let mut segments = [
                Some((Some(Format::Q4K), 256)),
                Some((None, 64)),
                Some((Some(Format::IQ4_XS), 128)),
                Some((Some(Format::Q6K), 128)),
                Some((Some(Format::Q8), 96)),
                Some((None, 32)),
            ];
            for history in [false, true] {
                blocks::attention(&device, m, 512, segments, false, history);
            }
            segments[0] = None;
            segments[1] = None;
            blocks::attention(&device, m, 512, segments, false, false);
        }
    }
}
#[test]
fn bf16_dense_output_matches_the_host_reference() {
    for device in devices() {
        for m in [1, 3, 17, 65] {
            dense::down(&device, None, m, 272, 512, None);
        }
    }
}
#[test]
fn draft_head_logits_match_the_host_at_head_widths() {
    for device in devices() {
        for f in [
            Some(Format::rounded(Encoding::Q4_0)),
            Some(Format::Q4K),
            Some(Format::Q6K),
            Some(Format::Q8),
            None,
        ] {
            for d in [1024, 1536, 9472] {
                for m in [1, 3] {
                    readout::head(&device, f, (m, 40, d), None, None);
                }
            }
        }
    }
}
#[test]
fn readout_softcap_and_weight_scale_match_host() {
    for device in devices() {
        for m in [1, 3, 17, 65] {
            for s in [None, Some(0.375)] {
                readout::head(&device, Some(Format::Q6K), (m, 272, 512), Some(2.), s);
            }
        }
    }
}

fn dense_output_matches_the_host_reference(format: Format) {
    for device in devices() {
        for m in [1, 3, 8, 17, 65] {
            dense::down(&device, Some(format), m, 272, 512, None);
        }
    }
}
fn dense_output_at_partial_block_widths(format: Format) {
    for device in devices() {
        for f in format.partial_block_widths() {
            for m in [1, 17] {
                dense::down(&device, Some(format), m, 272, f, None);
            }
        }
    }
}
fn readout_head_at_partial_block_widths(format: Format) {
    for device in devices() {
        for d in format.partial_block_widths() {
            readout::head(&device, Some(format), (3, 40, d), None, None);
        }
    }
}
fn embedding_rows_decode_exactly(format: Format) {
    for device in devices() {
        readout::embedding(&device, Some(format), device.backend().resident_layout());
    }
}
#[test]
fn bf16_embedding_rows_decode_exactly() {
    for device in devices() {
        readout::embedding(&device, None, device.backend().resident_layout());
    }
}
/// Compare to the representation decoder's *unscaled integer codes*.
/// A load of the ordinary decoded weight is insufficient when the scale
/// is fractional or the weight has a nonzero minimum.
fn packing_bound_matches_unscaled_codes(format: Format) {
    for device in devices() {
        let w = format.element(device.backend().resident_layout());
        let Some(codes) = w.integer_codes() else { continue };
        let (n, k) = (40usize, 512usize);
        let group = codes.group as usize;
        if group == 0 || k % group != 0 {
            continue;
        }
        let r = k / group;
        let shape = [n as u64, k as u64];
        let external = format.external(&mut Rng::new(113), &shape, 0.05);
        let data = w.repack_host(format.source(), &shape, &external).unwrap();
        let weight = Tensor::from_host(&seismic::Charges::tally(&device), w, &shape, &data).unwrap();
        let td = TensorData::encoded(w.id(), vec![n, k], data).unwrap();
        let raw = td.components(QuantizedComponent::Code).unwrap();
        let centre = if codes.min >= 0 { (codes.max + 1) / 2 } else { 0 };
        let mut expected = vec![0i32; r];
        for row in raw.chunks_exact(k) {
            for (run, items) in row.chunks_exact(group).enumerate() {
                let sum = items
                    .iter()
                    .map(|&code| (code as i32 - centre).pow(2))
                    .sum::<i32>();
                expected[run] = expected[run].max(sum);
            }
        }
        let mut bound = poison(&device, DType::F32, &[r as u64]);
        device
            .prepare_fixed_exact_kernel::<packing_bound::Entry>(&packing_bound::Spec {
                w,
                precision: PrecisionContract::Exact,
            })
            .unwrap()
            .dispatch_in_place(&packing_bound::Args {
                weight: &weight,
                bound: &mut bound,
            })
            .unwrap();
        assert_eq!(
            read_f32(&bound),
            expected.into_iter().map(|i| i as f32).collect::<Vec<_>>(),
            "{format:?}"
        );
    }
}

gguf_format_tests! {
    rows16;
    every:[dense_output_matches_the_host_reference];
    partial_block:[dense_output_at_partial_block_widths readout_head_at_partial_block_widths];
    own_storage:[embedding_rows_decode_exactly packing_bound_matches_unscaled_codes];
}

#[test]
fn mixed_bf16_and_f32_weights_do_not_narrow_overflow() {
    for device in devices() {
        let (m, n, k) = (10usize, 32usize, 64usize);
        let mut x = vec![0.; m * k];
        let mut w = vec![0.; n * k];
        for row in x.chunks_mut(k) {
            row[0] = 0.5;
        }
        for row in w.chunks_mut(k) {
            row[0] = 65536.;
        }
        for (a, wt) in [
            (DType::F16, DType::F32),
            (DType::F16, DType::BF16),
            (DType::BF16, DType::BF16),
        ] {
            let source = tensor(&device, a, &[m as u64, 1, k as u64], &x);
            let weight = tensor(&device, wt, &[1, n as u64, k as u64], &w);
            assert_eq!(
                dense::project(
                    &device,
                    &source,
                    &weight,
                    None,
                    DType::F32,
                    m,
                    1,
                    n,
                    PrecisionContract::Exact
                ),
                vec![32768.; m * n]
            );
        }
    }
}

#[test]
fn bf16_overflow_cancellation_and_partial_k_match_reference() {
    for device in devices() {
        let rows = 64usize;
        let n = 128usize;

        for (label, k, mode) in [
            ("overflow_cancel_k128", 128usize, 0u8),
            ("mixed_single_row_overflow_k128", 128usize, 1u8),
            ("sub_threshold_fast_path_k128", 128usize, 2u8),
            ("overflow_cancel_odd_k96", 96usize, 0u8),
            ("nan_adjacent_to_large_finite_k128", 128usize, 3u8),
        ] {
            // Use BF16 weights with equal weights on the cancellation pairs so the
            // opposing huge BF16 terms cancel to exact 0, leaving the small signal.
            let mut wt_vals = vec![0.0f32; n * k];
            for r in 0..n {
                let sign = if r % 2 == 0 { 1.0 } else { -1.0 };
                let base = 0.25 + (r % 7) as f32 * 0.125;
                wt_vals[r * k] = base;
                wt_vals[r * k + 1] = base;
                wt_vals[r * k + 2] = 0.5 * sign;
                wt_vals[r * k + 3] = 0.5 * sign;
                wt_vals[r * k + 32] = 0.25 * sign;
                wt_vals[r * k + k - 1] = 0.125 * sign;
            }
            let wt_tensor = bf16_tensor(&device, &[1, n as u64, k as u64], &wt_vals);

            let mut src_vals = vec![0.0f32; rows * k];
            for m in 0..rows {
                let small = ((m as f32) - 31.5) * 0.25;
                match mode {
                    0 => {
                        // Above FP16 max (65504): +131072 and -131072 cancel
                        // identically; +65536 and -65536 also cancel identically.
                        src_vals[m * k] = 131072.0;
                        src_vals[m * k + 1] = -131072.0;
                        src_vals[m * k + 2] = 65536.0;
                        src_vals[m * k + 3] = -65536.0;
                        src_vals[m * k + 32] = small;
                        src_vals[m * k + k - 1] = 2.0;
                    }
                    1 => {
                        // Only row 37 overflows; all other 63 rows stay small.
                        if m == 37 {
                            src_vals[m * k] = 262144.0;
                            src_vals[m * k + 1] = -262144.0;
                        } else {
                            src_vals[m * k] = 1.5;
                            src_vals[m * k + 1] = -0.5;
                        }
                        src_vals[m * k + 32] = small;
                        src_vals[m * k + k - 1] = 1.0;
                    }
                    2 => {
                        // Below 32768.0: stays on the fast unscaled path.
                        src_vals[m * k] = 32640.0;
                        src_vals[m * k + 1] = -32640.0;
                        src_vals[m * k + 32] = small;
                        src_vals[m * k + k - 1] = 1.5;
                    }
                    _ => {
                        // Row 5 carries a NaN in an earlier column adjacent to a
                        // large finite lane, while row 6 has finite >65504
                        // cancellation in the same tile: sticky bit tracking must
                        // preserve the NaN on row 5 without masking rescaling on
                        // row 6.
                        if m == 5 {
                            src_vals[m * k] = f32::NAN;
                            src_vals[m * k + 1] = 1.0;
                            src_vals[m * k + 2] = 65536.0;
                            src_vals[m * k + 3] = -65536.0;
                        } else if m == 6 {
                            src_vals[m * k] = 131072.0;
                            src_vals[m * k + 1] = -131072.0;
                        } else {
                            src_vals[m * k] = 1.0;
                            src_vals[m * k + 1] = -0.5;
                        }
                        src_vals[m * k + 32] = small;
                        src_vals[m * k + k - 1] = 1.0;
                    }
                }
            }
            // Round host reference inputs through BF16 just as device sees them.
            let src_bf16: Vec<f32> = src_vals
                .iter()
                .map(|&v| if v.is_nan() { v } else { bf16_round(v) })
                .collect();
            let wt_bf16 = stored(DType::BF16, &wt_vals);

            let source = bf16_tensor(&device, &[rows as u64, 1, k as u64], &src_vals);
            let got = dense::project(
                &device,
                &source,
                &wt_tensor,
                None,
                DType::F32,
                rows,
                1,
                n,
                PrecisionContract::Exact,
            );
            for (i, x) in src_bf16.chunks_exact(k).enumerate() {
                for (j, w) in wt_bf16.chunks_exact(k).enumerate() {
                    let expected = x.iter().zip(w).map(|(&a, &b)| a * b).sum::<f32>();
                    let value = got[i * n + j];
                    assert!(
                        if expected.is_nan() {
                            value.is_nan()
                        } else {
                            value == expected
                        },
                        "{label} [{i},{j}] {value} vs {expected}"
                    );
                }
            }
        }
    }
}

#[test]
fn exact_projection_preserves_activation_codes_and_confines_nonfinite_rows() {
    let k = probes::GROUP;
    for device in seismic_native_tests::every_device() {
        let groups = probes::blocks()
            .into_iter()
            .filter(|g| device.backend() != BackendName::Metal || !probes::has_subnormal(g))
            .collect::<Vec<_>>();
        let x = groups.concat();
        let m = groups.len();
        let input = bf16_tensor(&device, &[m as u64, 1, k as u64], &x);
        let w = Weight::packed(
            &device,
            Format::Q8,
            device.backend().resident_layout(),
            &[1, k as u64, k as u64],
            &probes::probe_blocks(k, k),
        );
        let got = dense::project(
            &device,
            &input,
            &w.tensor,
            None,
            DType::F32,
            m,
            1,
            k,
            PrecisionContract::Exact,
        );
        for (group, result) in groups.iter().zip(got.chunks_exact(k)) {
            if group.iter().any(|v| !v.is_finite()) {
                for (&v, &actual) in group.iter().zip(result) {
                    // Every off-diagonal zero multiplies the exceptional
                    // input. A lone infinity survives on its own column.
                    if v.is_infinite() && group.iter().filter(|t| !t.is_finite()).count() == 1 {
                        assert_eq!(actual, v);
                    } else {
                        assert!(actual.is_nan());
                    }
                }
            } else {
                assert_eq!(result, group);
            }
        }
    }
}

#[test]
fn project_segments_has_independent_packed_and_dense_operands() {
    for device in devices() {
        let (m, k) = (33usize, 512usize);
        let n = [64usize, 32, 96, 64];
        let x = stored(DType::BF16, &pattern(m * k, 345, 1.2));
        let input = bf16_tensor(&device, &[m as u64, k as u64], &x);
        let weights: [Weight; 4] = std::array::from_fn(|i| {
            let shape = [n[i] as u64, k as u64];
            if i == 3 {
                let values = stored(DType::F16, &pattern(n[i] * k, 336, 0.3));
                Weight {
                    tensor: tensor(&device, DType::F16, &shape, &values),
                    values: values.into_iter().map(f64::from).collect(),
                }
            } else {
                Weight::new(
                    &device,
                    [Some(Format::Q4K), None, Some(Format::Q5K)][i],
                    &shape,
                    331 + i as u64,
                )
            }
        });
        let [w0, w1, w2, w3] = weights.each_ref().map(|w| &w.tensor);
        let mut outputs = n.map(|width| poison(&device, DType::F32, &[m as u64, width as u64]));
        let [y0, y1, y2, y3] = &mut outputs;
        let kernel = device
            .prepare_kernel_with_regime::<project_segments::Entry>(
                &project_segments::Spec {
                    a: Element::bf16(),
                    w0: w0.element(),
                    w1: w1.element(),
                    w2: w2.element(),
                    w3: w3.element(),
                    y: Element::f32(),
                    has_w2: true,
                    has_w3: true,
                    has_y2: true,
                    has_y3: true,
                    has_w0_scale: false,
                    has_w1_scale: false,
                    has_w2_scale: true,
                    has_w3_scale: false,
                    has_w0_bound: false,
                    has_w1_bound: false,
                    has_w2_bound: false,
                    has_w3_bound: false,
                    precision: PrecisionContract::Exact,
                },
                regime(m),
            )
            .unwrap();
        let pending = kernel
            .enqueue(&project_segments::Args {
                source: &input,
                w0,
                w1,
                w2: Some(w2),
                w3: Some(w3),
                w0_scale: None,
                w1_scale: None,
                w2_scale: Some(&f32_tensor(&device, &[1], &[0.375])),
                w3_scale: None,
                w0_bound: None,
                w1_bound: None,
                w2_bound: None,
                w3_bound: None,
                y0,
                y1,
                y2: Some(y2),
                y3: Some(y3),
            }, &Default::default())
            .unwrap();
        check_exact(pending.selections()[0].prepared());
        pending.wait().unwrap();
        for (i, (weight, out)) in weights.iter().zip(&outputs).enumerate() {
            let expected = weight.project(&x, &vec![0.; m * k], 1, k, (i == 2).then_some(0.375));
            check(&format!("segment {i}"), &read_f32(out), &expected);
        }
    }
}

#[test]
fn grouped_projection_at_deepseek_v41_wo_a_matches_the_per_group_products() {
    for device in devices().into_iter().filter(|d| d.backend() != BackendName::Cpu) {
        for m in [1, 17] {
            for format in [Some(Format::F8_E4M3), None] {
                dense::grouped(&device, format, (m, 8, 1024, 4096), None, DType::BF16);
            }
        }
    }
}

/// Check model-width grids in their actual launch regimes. The periodic
/// reference keeps the complete output check cheap. Rows16 is a canonical
/// layout with one independent stored stride per logical output row.
fn check_fp8_shapes(format: Format, shapes: &[(usize, usize)], counts: &[usize]) {
    const PERIOD: usize = 509;
    for &(n, k) in shapes {
        let shape = [1, PERIOD as u64, k as u64];
        let source = format.external(&mut Rng::new(83), &shape, 0.05);
        let rows = format.element(Layout::Rows16);
        let base = rows.repack_host(format.source(), &shape, &source).unwrap();
        let stride = base.len() / PERIOD;
        assert_eq!(base.len(), PERIOD * stride);
        let bytes = base.iter().copied().cycle().take(n * stride).collect::<Vec<_>>();
        for device in devices() {
            let w = Weight::packed(&device, format, Layout::Rows16, &shape, &source);
            let shape = [1, n as u64, k as u64];
            let target = format.element(device.backend().resident_layout());
            let converted;
            let data = if target == rows {
                &bytes
            } else {
                use seismic_lang::registry::{representation_info, RepresentationKind::PackedRows};
                let (PackedRows(src), PackedRows(dst)) = (
                    &representation_info(rows.id()).kind,
                    &representation_info(target.id()).kind,
                ) else {
                    unreachable!()
                };
                converted = dst.place(&shape, &src.packets(&shape, &bytes));
                &converted
            };
            let weight = Tensor::from_host(&seismic::Charges::tally(&device), target, &shape, data).unwrap();
            for &m in counts {
                let x = stored(DType::BF16, &pattern(m * k, 91, 1.));
                let input = bf16_tensor(&device, &[m as u64, 1, k as u64], &x);
                let actual = dense::project(
                    &device,
                    &input,
                    &weight,
                    None,
                    DType::F32,
                    m,
                    1,
                    n,
                    PrecisionContract::Exact,
                );
                let oracle = w.project(&x, &vec![0.; x.len()], 1, k, None);
                for (row, items) in actual.chunks_exact(n).zip(oracle.chunks_exact(PERIOD)) {
                    for chunk in row.chunks(PERIOD) {
                        check("grid projection", chunk, &items[..chunk.len()]);
                    }
                }
            }
        }
    }
}
#[test]
fn mxfp8_projections_at_deepseek_v41_shapes_match_the_host_reference() {
    check_fp8_shapes(Format::F8_E4M3, &[(32768, 1280), (5120, 8192)], &[1, 17]);
}
#[test]
fn fp8g128_projections_at_glm_shapes_match_the_host_reference() {
    check_fp8_shapes(
        Format::F8_E4M3_F32,
        &[(4096, 2048), (4096, 12288), (16384, 1536)],
        &[1, 17, 128],
    );
}

#[test]
fn selected_q8_projection_obeys_its_activation_recipe() {
    // Every row has unit scale. Half integers exactly distinguish rounding
    // to nearest even from the opposite tie rule or a carried floor.
    let (m, n, k) = (128usize, 256usize, 256usize);
    let mut x = vec![0.; m * k];
    for (row, values) in x.chunks_exact_mut(k).enumerate() {
        values[0] = 127.;
        for (j, v) in values[1..32].iter_mut().enumerate() {
            let mag = ((row * 31 + j) % 127) as f32 + 0.5;
            *v = if j % 2 == 0 { mag } else { -mag };
        }
    }
    for device in seismic_native_tests::every_device() {
        let shape = [1, n as u64, k as u64];
        let weight = Weight::packed(
            &device,
            Format::Q8,
            device.backend().resident_layout(),
            &shape,
            &probes::probe_blocks(n, k),
        );
        let source = bf16_tensor(&device, &[m as u64, 1, k as u64], &x);
        let spec = project_rows::Spec {
            a: source.element(),
            w: weight.tensor.element(),
            y: Element::f32(),
            has_weight_scale: false,
            has_weight_bound: false,
            precision: PrecisionContract::relative_rms(0.01).unwrap(),
        };
        let kernel = device
            .prepare_kernel_with_regime::<project_rows::Entry>(&spec, regime(m))
            .unwrap();
        let mut out = poison(&device, DType::F32, &[m as u64, 1, n as u64]);
        let pending = kernel
            .enqueue(&project_rows::Args {
                source: &source,
                weight: &weight.tensor,
                weight_scale: None,
                weight_bound: None,
                out: &mut out,
            }, &Default::default())
            .unwrap();
        let quantizes = quantizes_activation(pending.selections()[0].prepared());
        pending.wait().unwrap();
        for (values, output) in x.chunks_exact(k).zip(read_f32(&out).chunks_exact(n)) {
            for (&v, &observed) in values[..32].iter().zip(output) {
                let expected = if quantizes { v.round_ties_even() } else { v };
                assert_eq!(
                    observed,
                    expected,
                    "{} input {v} quantizes={quantizes}",
                    weight.tensor.element().name()
                );
            }
            assert!(output[32..].iter().all(|&v| v == 0.));
        }
    }
}

#[test]
fn low_rank_query_at_deepseek_v41_shapes_matches_the_host_reference() {
    use magnitude_kernels::entries::widen_rows;
    let (h, r, q, k) = (5120usize, 1280usize, 32768usize, 512usize);
    for device in devices() {
        for fmt in [None, Some(Format::F8_E4M3)] {
            for m in [1usize, 17, 128] {
                let hidden = pattern(m * h, 96 + m as u32, 2.);
                let mut first = blocks::project_segments(
                    &device,
                    &hidden,
                    &pattern(h, 91, 1.),
                    1e-20,
                    [Some((fmt, r)), None, Some((fmt, k)), None, None, None],
                    false,
                    false,
                );
                let qr = first[0].take().unwrap();
                let mut wide = poison(&device, DType::F32, &[m as u64, r as u64]);
                device
                    .prepare_kernel_with_regime::<widen_rows::Entry>(
                        &widen_rows::Spec {
                            a: Element::bf16(),
                            precision: PrecisionContract::Exact,
                        },
                        regime(m),
                    )
                    .unwrap()
                    .dispatch_in_place(&widen_rows::Args {
                        rows: &qr,
                        widened: &mut wide,
                    })
                    .unwrap();
                let values = read_f32(&wide);
                assert_eq!(values, read_bf16(&qr));
                blocks::project_segments(
                    &device,
                    &values,
                    &pattern(r, 92, 1.),
                    1e-20,
                    [Some((fmt, q)), None, None, None, None, None],
                    false,
                    false,
                );
            }
        }
    }
}
