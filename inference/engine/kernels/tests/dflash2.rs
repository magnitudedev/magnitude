//! DFlash2's entries (`draft_convolve_input`, `draft_convolve_residual`,
//! `draft_gated_rows`, `draft_top_k`, `draft_path_step`) against host models
//! of their contracts: the upstream grouped dynamic causal convolution
//! restarted at every draft block, the gated product, the ordered top-k and
//! one step of the candidate path. The CPU test runs everywhere; the
//! accelerator test covers every other device the host has.

mod declared;

use magnitude_kernels::{
    draft_confidence, draft_convolve_input, draft_convolve_residual, draft_convolve_residual_norm,
    draft_gated_rows, draft_path_step, draft_select_chain, draft_top_k, feature_rows,
    rnn_markov_gate, tap_rows, token_confidence, widen_rows,
};
use seismic::{BackendName, Device, Element, NativeSpecialization, Tensor};

fn bf16_round(value: f32) -> f32 {
    let bits = value.to_bits();
    f32::from_bits((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff_0000)
}

fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| ((bf16_round(*value).to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

fn bf16_values(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|pair| f32::from_bits(u32::from(u16::from_le_bytes([pair[0], pair[1]])) << 16))
        .collect()
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn f32_values(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|word| f32::from_le_bytes(word.try_into().unwrap()))
        .collect()
}

fn i32_bytes(values: &[i32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn i32_values(bytes: &[u8]) -> Vec<i32> {
    bytes
        .chunks_exact(4)
        .map(|word| i32::from_le_bytes(word.try_into().unwrap()))
        .collect()
}

fn values(count: usize, seed: u32) -> Vec<f32> {
    (0..count)
        .map(|index| {
            ((index as u32).wrapping_mul(2654435761) ^ seed) % 2001
        } as f32
            / 500.0
            - 2.0)
        .collect()
}

fn specialization(
    statics: &[String],
    defaults: impl Fn(&NativeSpecialization) -> NativeSpecialization,
    extents: &[(&str, u64)],
) -> NativeSpecialization {
    defaults(
        &statics
            .iter()
            .fold(NativeSpecialization::new(), |fixed, name| {
                let (_, value) = extents
                    .iter()
                    .find(|(extent, _)| extent == name)
                    .unwrap_or_else(|| panic!("static {name} has no extent"));
                fixed.with_static(name.clone(), *value)
            }),
    )
}

fn tensor(device: &Device, element: Element, shape: &[usize], bytes: &[u8]) -> Tensor {
    let charges = seismic::Charges::tally(device);
    let shape = shape
        .iter()
        .map(|extent| *extent as u64)
        .collect::<Vec<_>>();
    Tensor::from_host(&charges, element, &shape, bytes).unwrap()
}

fn close(actual: &[f32], expected: &[f32], tolerance: f32, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tolerance * (1.0 + e.abs()),
            "{what}[{index}]: {a} vs {e}"
        );
    }
}

/// The convolution of one half over rows restarted every `block` rows.
#[allow(clippy::too_many_arguments)]
fn convolve(
    rows: usize,
    groups: usize,
    channels: usize,
    taps: usize,
    block: usize,
    half: usize,
    input: &[f32],
    dynamic: &[f32],
    base: &[f32],
) -> Vec<f32> {
    let width = groups * channels;
    let mut out = vec![0.0f32; rows * width];
    for row in 0..rows {
        for column in 0..width {
            let mut sum = 0.0f32;
            for offset in 0..taps.min(row % block + 1) {
                let coefficient = base[(half * taps + offset) * width + column]
                    + dynamic[row * 2 * taps * groups
                        + (half * taps + offset) * groups
                        + column / channels];
                sum = coefficient.mul_add(input[(row - offset) * width + column], sum);
            }
            out[row * width + column] = sum;
        }
    }
    out
}

fn convolutions_restart_at_every_block(device: &Device) {
    let charges = seismic::Charges::tally(device);
    let (rows, groups, channels, taps, block) = (10usize, 4usize, 8usize, 3usize, 4u32);
    let width = groups * channels;
    let extents = [
        ("M", rows as u64),
        ("G", groups as u64),
        ("C", channels as u64),
        ("K", taps as u64),
    ];
    let input_values = values(rows * width, 1)
        .into_iter()
        .map(bf16_round)
        .collect::<Vec<_>>();
    let output_values = values(rows * width, 2);
    let residual_values = values(rows * width, 3);
    let dynamic_values = values(rows * 2 * taps * groups, 4)
        .into_iter()
        .map(|value| value / 4.0)
        .collect::<Vec<_>>();
    let base_values = values(2 * taps * width, 5);
    let dynamic = tensor(
        device,
        Element::f32(),
        &[rows, 2, taps, groups],
        &f32_bytes(&dynamic_values),
    );
    let base = tensor(
        device,
        Element::f32(),
        &[2, taps, width],
        &f32_bytes(&base_values),
    );

    let entry = draft_convolve_input::native_entry_with(draft_convolve_input::Elements {
        A: Element::bf16(),
        Y: Element::bf16(),
    });
    let implementation = entry
        .offered(device)
        .unwrap()
        .expect("draft_convolve_input has a native implementation at its elements");
    let kernel = entry
        .prepare(
            device,
            &specialization(
                &implementation.statics,
                |fixed| implementation.default_specialization(fixed).unwrap(),
                &extents,
            ),
        )
        .unwrap();
    let input = tensor(
        device,
        Element::bf16(),
        &[rows, width],
        &bf16_bytes(&input_values),
    );
    let convolved = kernel
        .call(&charges, draft_convolve_input::Args {
            input: &input,
            dynamic: &dynamic,
            base: &base,
            block,
        })
        .unwrap()
        .value;
    let expected = convolve(
        rows,
        groups,
        channels,
        taps,
        block as usize,
        0,
        &input_values,
        &dynamic_values,
        &base_values,
    )
    .into_iter()
    .map(bf16_round)
    .collect::<Vec<_>>();
    close(
        &bf16_values(&convolved.read_to_host().unwrap()),
        &expected,
        1.0e-2,
        &format!("{:?} draft_convolve_input", device.backend()),
    );

    let implementation = draft_convolve_residual::native_implementation(device)
        .unwrap()
        .expect("draft_convolve_residual has a native implementation on every device");
    let kernel = declared::prepared(
        device,
        &draft_convolve_residual::native_entry(),
        &specialization(
            &implementation.statics,
            |fixed| implementation.default_specialization(fixed).unwrap(),
            &extents,
        ),
    )
    .unwrap();
    let output = tensor(
        device,
        Element::f32(),
        &[rows, width],
        &f32_bytes(&output_values),
    );
    let residual = tensor(
        device,
        Element::f32(),
        &[rows, width],
        &f32_bytes(&residual_values),
    );
    let finished = kernel
        .call(&charges, draft_convolve_residual::Args {
            residual: &residual,
            output: &output,
            dynamic: &dynamic,
            base: &base,
            block,
        })
        .unwrap()
        .value;
    let expected = convolve(
        rows,
        groups,
        channels,
        taps,
        block as usize,
        1,
        &output_values,
        &dynamic_values,
        &base_values,
    )
    .iter()
    .zip(&residual_values)
    .map(|(sum, residual)| residual + sum)
    .collect::<Vec<_>>();
    close(
        &f32_values(&finished.read_to_host().unwrap()),
        &expected,
        1.0e-5,
        &format!("{:?} draft_convolve_residual", device.backend()),
    );

    // Also verify draft_convolve_residual_norm matches residual + RMSNorm.
    let norm_values = (0..width).map(|i| 0.75 + 0.01 * (i % 19) as f32).collect::<Vec<_>>();
    let norm_tensor = tensor(device, Element::bf16(), &[width], &bf16_bytes(&norm_values));
    let epsilon = 1.0e-6f32;
    let fused_entry =
        draft_convolve_residual_norm::native_entry_with(draft_convolve_residual_norm::Elements {
            NW: Element::bf16(),
            A: Element::bf16(),
        });
    let fused_impl = fused_entry
        .offered(device)
        .unwrap()
        .expect("draft_convolve_residual_norm has a native implementation");
    let fused_kernel = fused_entry
        .prepare(
            device,
            &specialization(
                &fused_impl.statics,
                |fixed| fused_impl.default_specialization(fixed).unwrap(),
                &extents,
            ),
        )
        .unwrap();
    let fused = fused_kernel
        .call(&charges, draft_convolve_residual_norm::Args {
            residual: &residual,
            output: &output,
            dynamic: &dynamic,
            base: &base,
            norm: &norm_tensor,
            block,
            epsilon,
        })
        .unwrap();
    close(
        &f32_values(&fused.r0.read_to_host().unwrap()),
        &expected,
        1.0e-5,
        &format!("{:?} draft_convolve_residual_norm next", device.backend()),
    );
    let mut expected_normed = vec![0.0f32; rows * width];
    for r in 0..rows {
        let row_slice = &expected[r * width..(r + 1) * width];
        let sq: f32 = row_slice.iter().map(|v| v * v).sum();
        let inv = (sq / width as f32 + epsilon).sqrt().recip();
        for c in 0..width {
            let nw = bf16_round(norm_values[c]);
            expected_normed[r * width + c] = bf16_round((row_slice[c] * inv) * nw);
        }
    }
    close(
        &bf16_values(&fused.r1.read_to_host().unwrap()),
        &expected_normed,
        1.0e-2,
        &format!("{:?} draft_convolve_residual_norm normed", device.backend()),
    );
}

fn gated_rows_are_silu_times_up(device: &Device) {
    let charges = seismic::Charges::tally(device);
    let (rows, width) = (3usize, 300usize);
    let entry = draft_gated_rows::native_entry_with(draft_gated_rows::Elements { A: Element::bf16() });
    let implementation = entry
        .offered(device)
        .unwrap()
        .expect("draft_gated_rows has a native implementation at its elements");
    let kernel = entry
        .prepare(
            device,
            &specialization(
                &implementation.statics,
                |fixed| implementation.default_specialization(fixed).unwrap(),
                &[("M", rows as u64), ("F", width as u64)],
            ),
        )
        .unwrap();
    let gate_values = values(rows * width, 6)
        .into_iter()
        .map(bf16_round)
        .collect::<Vec<_>>();
    let up_values = values(rows * width, 7)
        .into_iter()
        .map(bf16_round)
        .collect::<Vec<_>>();
    let gated = kernel
        .call(&charges, draft_gated_rows::Args {
            gate: &tensor(
                device,
                Element::bf16(),
                &[rows, width],
                &bf16_bytes(&gate_values),
            ),
            up: &tensor(
                device,
                Element::bf16(),
                &[rows, width],
                &bf16_bytes(&up_values),
            ),
        })
        .unwrap()
        .value;
    let expected = gate_values
        .iter()
        .zip(&up_values)
        .map(|(a, b)| bf16_round(a / (1.0 + (-a).exp()) * b))
        .collect::<Vec<_>>();
    close(
        &bf16_values(&gated.read_to_host().unwrap()),
        &expected,
        1.0e-2,
        &format!("{:?} draft_gated_rows", device.backend()),
    );
}

fn top_k_orders_by_value_then_token(device: &Device, vocabulary: usize, count: usize) {
    let charges = seismic::Charges::tally(device);
    let rows = 3usize;
    let mut logits = values(rows * vocabulary, 8);
    // Ties: row 1 holds its maximum at tokens 900 and 7; row 2 at 3 tokens.
    logits[vocabulary + 900] = 9.0;
    logits[vocabulary + 7] = 9.0;
    for token in [500, 20, 999] {
        logits[2 * vocabulary + token] = 5.5;
    }
    // A tail shorter than K and ties across partition boundaries must not
    // manufacture candidates or prefer the partition's local token index.
    if vocabulary > 4096 {
        logits[vocabulary - 1] = 10.0;
        logits[vocabulary + 4096] = 9.0;
    }
    if vocabulary > 65_536 {
        logits[2 * vocabulary + 79_469] = 11.0;
    }
    let implementation = draft_top_k::native_implementation(device)
        .unwrap()
        .expect("draft_top_k has a native implementation on every device");
    let kernel = declared::prepared(
        device,
        &draft_top_k::native_entry(),
        &specialization(
            &implementation.statics,
            |fixed| implementation.default_specialization(fixed).unwrap(),
            &[
                ("M", rows as u64),
                ("V", vocabulary as u64),
                ("K", count as u64),
            ],
        ),
    )
    .unwrap();
    let mut candidates = tensor(
        device,
        Element::i32(),
        &[rows * count, 2],
        &i32_bytes(&vec![-7; rows * count * 2]),
    );
    let mut unary = tensor(
        device,
        Element::f32(),
        &[rows, count],
        &f32_bytes(&vec![0.0; rows * count]),
    );
    kernel
        .call(&charges, draft_top_k::Args {
            logits: &tensor(
                device,
                Element::f32(),
                &[rows, vocabulary],
                &f32_bytes(&logits),
            ),
            candidates: &mut candidates,
            unary: &mut unary,
        })
        .unwrap();
    let mut expected_tokens = Vec::new();
    let mut expected_values = Vec::new();
    for row in 0..rows {
        let mut order = (0..vocabulary).collect::<Vec<_>>();
        let line = &logits[row * vocabulary..][..vocabulary];
        order.sort_by(|a, b| line[*b].total_cmp(&line[*a]).then(a.cmp(b)));
        for &token in &order[..count] {
            expected_tokens.extend([token as i32, 0]);
            expected_values.push(line[token]);
        }
    }
    assert_eq!(
        i32_values(&candidates.read_to_host().unwrap()),
        expected_tokens,
        "{:?} draft_top_k candidates",
        device.backend()
    );
    assert_eq!(f32_values(&unary.read_to_host().unwrap()), expected_values);
}

fn path_step_selects_the_best_joint_score(device: &Device) {
    let charges = seismic::Charges::tally(device);
    let (slots, count, rank) = (4usize, 6usize, 64usize);
    let hidden_values = values(slots * rank, 9)
        .into_iter()
        .map(bf16_round)
        .collect::<Vec<_>>();
    let predecessor_values = values(slots * rank, 10)
        .into_iter()
        .map(bf16_round)
        .collect::<Vec<_>>();
    let successor_values = values(slots * count * rank, 11)
        .into_iter()
        .map(bf16_round)
        .collect::<Vec<_>>();
    let unary_values = values(slots * count, 12);
    let tokens = (0..slots * count)
        .map(|index| 100 + index as i32)
        .collect::<Vec<_>>();
    let candidate_rows = tokens
        .iter()
        .flat_map(|token| [*token, 0])
        .collect::<Vec<_>>();
    let score = |slot: usize, candidate: usize| {
        (0..rank)
            .map(|r| {
                predecessor_values[slot * rank + r]
                    * hidden_values[slot * rank + r]
                    * successor_values[(slot * count + candidate) * rank + r]
            })
            .sum::<f32>()
            + unary_values[slot * count + candidate]
    };
    let mut expected = Vec::new();
    for slot in 0..slots {
        let scores = (0..count)
            .map(|candidate| score(slot, candidate))
            .collect::<Vec<_>>();
        let best = (0..count)
            .max_by(|a, b| scores[*a].total_cmp(&scores[*b]).then(b.cmp(a)))
            .unwrap();
        let mut sorted = scores.clone();
        sorted.sort_by(f32::total_cmp);
        assert!(
            sorted[count - 1] - sorted[count - 2] > 1.0e-3,
            "fixture has a clear winner"
        );
        expected.extend([tokens[slot * count + best], 0]);
    }
    let entry = draft_path_step::native_entry_with(draft_path_step::Elements { A: Element::bf16() });
    let implementation = entry
        .offered(device)
        .unwrap()
        .expect("draft_path_step has a native implementation at its elements");
    let kernel = entry
        .prepare(
            device,
            &specialization(
                &implementation.statics,
                |fixed| implementation.default_specialization(fixed).unwrap(),
                &[("S", slots as u64), ("K", count as u64), ("R", rank as u64)],
            ),
        )
        .unwrap();
    let mut selection = tensor(
        device,
        Element::i32(),
        &[slots, 2],
        &i32_bytes(&vec![-1; slots * 2]),
    );
    kernel
        .call(&charges, draft_path_step::Args {
            candidates: &tensor(
                device,
                Element::i32(),
                &[slots * count, 2],
                &i32_bytes(&candidate_rows),
            ),
            unary: &tensor(
                device,
                Element::f32(),
                &[slots, count],
                &f32_bytes(&unary_values),
            ),
            hidden: &tensor(
                device,
                Element::bf16(),
                &[slots, rank],
                &bf16_bytes(&hidden_values),
            ),
            predecessor: &tensor(
                device,
                Element::bf16(),
                &[slots, rank],
                &bf16_bytes(&predecessor_values),
            ),
            successor: &tensor(
                device,
                Element::bf16(),
                &[slots * count, rank],
                &bf16_bytes(&successor_values),
            ),
            selection: &mut selection,
        })
        .unwrap();
    assert_eq!(
        i32_values(&selection.read_to_host().unwrap()),
        expected,
        "{:?} draft_path_step",
        device.backend()
    );
}

fn select_chain_matches_host_model_for_table(
    device: &Device,
    table_element: Element,
    table_bytes: &[u8],
    decoded_table: &[f32],
    dims: (usize, usize, usize, usize, usize),
) {
    let (steps, slots, count, rank, vocab) = dims;
    let charges = seismic::Charges::tally(device);
    let anchors = [12i32, 0, -1, 0, 37, 0];
    let outputs = steps * slots;
    let hidden_values = (0..outputs * rank)
        .map(|i| bf16_round(((i * 7 + 3) % 29) as f32 / 10.0 - 1.4))
        .collect::<Vec<_>>();
    let successor_values = (0..outputs * count * rank)
        .map(|i| bf16_round(((i * 13 + 7) % 31) as f32 / 10.0 - 1.5))
        .collect::<Vec<_>>();
    let unary_values = (0..outputs * count)
        .map(|i| ((i * 17 + 11) % 53) as f32 / 9.0 - 2.5)
        .collect::<Vec<_>>();
    let tokens = (0..outputs * count)
        .map(|i| ((i * 23 + 9) % vocab) as i32)
        .collect::<Vec<_>>();
    let candidate_rows = tokens.iter().flat_map(|&t| [t, 0]).collect::<Vec<_>>();

    let mut expected = vec![0i32; outputs * 2];
    for slot in 0..slots {
        let mut prev = anchors[slot * 2];
        for step in 0..steps {
            let row = step * slots + slot;
            let mut best_score = f32::NEG_INFINITY;
            let mut best_cand = 0usize;
            for cand in 0..count {
                let mut dot = 0.0f32;
                if prev >= 0 && (prev as usize) < vocab {
                    for r in 0..rank {
                        let p = decoded_table[prev as usize * rank + r];
                        let h = hidden_values[row * rank + r];
                        let s = successor_values[(row * count + cand) * rank + r];
                        dot = (p * h).mul_add(s, dot);
                    }
                }
                let score = dot + unary_values[row * count + cand];
                if score > best_score {
                    best_score = score;
                    best_cand = cand;
                }
            }
            let chosen = tokens[row * count + best_cand];
            expected[row * 2] = chosen;
            expected[row * 2 + 1] = 0;
            prev = chosen;
        }
    }

    let entry = draft_select_chain::native_entry_with(draft_select_chain::Elements {
        EW: table_element,
        A: Element::bf16(),
    });
    let implementation = entry
        .offered(device)
        .unwrap()
        .expect("draft_select_chain has a native implementation at its elements");
    let kernel = entry
        .prepare(
            device,
            &specialization(
                &implementation.statics,
                |fixed| implementation.default_specialization(fixed).unwrap(),
                &[
                    ("P", steps as u64),
                    ("S", slots as u64),
                    ("K", count as u64),
                    ("R", rank as u64),
                    ("V", vocab as u64),
                ],
            ),
        )
        .unwrap();
    let mut selection = tensor(
        device,
        Element::i32(),
        &[outputs, 2],
        &i32_bytes(&vec![-1; outputs * 2]),
    );
    kernel
        .call(&charges, draft_select_chain::Args {
            table: &tensor(device, table_element, &[vocab, rank], table_bytes),
            anchors: &tensor(device, Element::i32(), &[slots, 2], &i32_bytes(&anchors)),
            candidates: &tensor(
                device,
                Element::i32(),
                &[outputs * count, 2],
                &i32_bytes(&candidate_rows),
            ),
            unary: &tensor(
                device,
                Element::f32(),
                &[outputs, count],
                &f32_bytes(&unary_values),
            ),
            hidden: &tensor(
                device,
                Element::bf16(),
                &[outputs, rank],
                &bf16_bytes(&hidden_values),
            ),
            successor: &tensor(
                device,
                Element::bf16(),
                &[outputs * count, rank],
                &bf16_bytes(&successor_values),
            ),
            selection: &mut selection,
        })
        .unwrap();
    assert_eq!(
        i32_values(&selection.read_to_host().unwrap()),
        expected,
        "{:?} draft_select_chain ({:?})",
        device.backend(),
        table_element,
    );
}

fn select_chain_matches_multi_step_host_model(device: &Device) {
    let (steps, slots, count, rank, vocab) = (7usize, 3, 16, 32, 64);
    let table_values = (0..vocab * rank)
        .map(|i| bf16_round(((i * 19 + 5) % 41) as f32 / 11.0 - 1.8))
        .collect::<Vec<_>>();
    select_chain_matches_host_model_for_table(
        device,
        Element::bf16(),
        &bf16_bytes(&table_values),
        &table_values,
        (steps, slots, count, rank, vocab),
    );

    // Packed quantized embedding tables in the backend's resident layout
    // (as DFlash2 drafters like Qwen3.8-Flash-Next-DFlash2-Q8_0 use).
    let (packed_rank, packed_vocab) = (256usize, 64usize);
    let shape = [packed_vocab as u64, packed_rank as u64];
    for (source_name, resident_name, seed) in [
        ("gguf_q8_0", "q8g32s", 17u32),
        ("gguf_q4_k", "q4k", 29u32),
    ] {
        let source = Element::named(source_name).unwrap();
        let resident = Element::stored(resident_name, device.backend().resident_layout()).unwrap();
        let raw_len = source.canonical_byte_len(&shape).unwrap() as usize;
        let raw = (0..raw_len)
            .map(|i| (((i as u32).wrapping_mul(2654435761) ^ seed) >> 16) as u8)
            .collect::<Vec<_>>();
        let finite = resident.finite_source(source, &shape, raw).unwrap();
        let packed = resident.repack_host(source, &shape, &finite).unwrap();
        let decoded = resident
            .decode_host(&shape, &packed)
            .unwrap()
            .into_iter()
            .map(|v| bf16_round(v as f32))
            .collect::<Vec<_>>();
        select_chain_matches_host_model_for_table(
            device,
            resident,
            &packed,
            &decoded,
            (steps, slots, count, packed_rank, packed_vocab),
        );
    }
}

#[test]
fn vulkan_dflash2_kernels_form() {
    use seismic::coverage::{form_requests, InProcess, Progress, Toolchain};
    use seismic::{Entry, KernelRequest};
    use seismic_lang::registry::Layout;

    let module = magnitude_kernels::module().unwrap();
    let toolchain = Toolchain::open(BackendName::Vulkan).expect("Vulkan forms on every host");
    let mut requests = vec![
        KernelRequest {
            backend: BackendName::Vulkan,
            entry: tap_rows::Entry::NAME,
            elements: [("A".to_string(), Element::bf16())].into_iter().collect(),
            statics: Default::default(),
        },
        KernelRequest {
            backend: BackendName::Vulkan,
            entry: feature_rows::Entry::NAME,
            elements: [("A".to_string(), Element::bf16())].into_iter().collect(),
            statics: Default::default(),
        },
        KernelRequest {
            backend: BackendName::Vulkan,
            entry: widen_rows::Entry::NAME,
            elements: [("A".to_string(), Element::bf16())].into_iter().collect(),
            statics: Default::default(),
        },
        KernelRequest {
            backend: BackendName::Vulkan,
            entry: draft_confidence::Entry::NAME,
            elements: [("A".to_string(), Element::bf16())].into_iter().collect(),
            statics: Default::default(),
        },
        KernelRequest {
            backend: BackendName::Vulkan,
            entry: token_confidence::Entry::NAME,
            elements: Default::default(),
            statics: Default::default(),
        },
        KernelRequest {
            backend: BackendName::Vulkan,
            entry: draft_convolve_input::Entry::NAME,
            elements: [
                ("A".to_string(), Element::bf16()),
                ("Y".to_string(), Element::bf16()),
            ]
            .into_iter()
            .collect(),
            statics: Default::default(),
        },
        KernelRequest {
            backend: BackendName::Vulkan,
            entry: draft_convolve_residual::Entry::NAME,
            elements: Default::default(),
            statics: Default::default(),
        },
        KernelRequest {
            backend: BackendName::Vulkan,
            entry: draft_convolve_residual_norm::Entry::NAME,
            elements: [
                ("NW".to_string(), Element::bf16()),
                ("A".to_string(), Element::bf16()),
            ]
            .into_iter()
            .collect(),
            statics: Default::default(),
        },
        KernelRequest {
            backend: BackendName::Vulkan,
            entry: draft_gated_rows::Entry::NAME,
            elements: [("A".to_string(), Element::bf16())].into_iter().collect(),
            statics: Default::default(),
        },
        KernelRequest {
            backend: BackendName::Vulkan,
            entry: draft_top_k::Entry::NAME,
            elements: Default::default(),
            statics: Default::default(),
        },
        KernelRequest {
            backend: BackendName::Vulkan,
            entry: draft_path_step::Entry::NAME,
            elements: [("A".to_string(), Element::bf16())].into_iter().collect(),
            statics: Default::default(),
        },
        KernelRequest {
            backend: BackendName::Vulkan,
            entry: rnn_markov_gate::Entry::NAME,
            elements: [("A".to_string(), Element::bf16())].into_iter().collect(),
            statics: Default::default(),
        },
    ];
    for ew in [
        Element::bf16(),
        Element::stored("q8g32s", Layout::Rows16).unwrap(),
        Element::stored("q4k", Layout::Rows16).unwrap(),
    ] {
        requests.push(KernelRequest {
            backend: BackendName::Vulkan,
            entry: draft_select_chain::Entry::NAME,
            elements: [
                ("EW".to_string(), ew),
                ("A".to_string(), Element::bf16()),
            ]
            .into_iter()
            .collect(),
            statics: [("R".to_string(), 256)].into_iter().collect(),
        });
    }

    let results = form_requests(&module, &toolchain, &InProcess, &requests, &Progress::default());
    let failures = requests
        .iter()
        .zip(results)
        .filter_map(|(request, result)| result.err().map(|error| format!("{request}: {error}")))
        .collect::<Vec<_>>();
    assert!(
        failures.is_empty(),
        "{} of {} Vulkan DFlash2 requests failed to form:\n{}",
        failures.len(),
        requests.len(),
        failures.join("\n"),
    );
}

fn entries_match_on(device: &Device) {
    convolutions_restart_at_every_block(device);
    gated_rows_are_silu_times_up(device);
    top_k_orders_by_value_then_token(device, 1000, 5);
    path_step_selects_the_best_joint_score(device);
    select_chain_matches_multi_step_host_model(device);
}

#[test]
fn dflash2_entries_match_the_host_model_on_cpu() {
    for device in seismic_native_tests::devices(&[BackendName::Cpu]) {
        entries_match_on(&device);
    }
}

#[test]
fn dflash2_entries_match_the_host_model_on_accelerators() {
    for device in seismic_native_tests::devices(&[BackendName::Metal, BackendName::Cuda, BackendName::Vulkan]) {
        entries_match_on(&device);
    }
}

#[test]
fn partitioned_top_k_matches_full_vocabulary_on_accelerators() {
    for device in seismic_native_tests::devices(&[BackendName::Metal, BackendName::Cuda]) {
        let backend = device.backend();
        for vocabulary in [8192usize, 8193, 8199, 65_536, 248_320] {
            top_k_orders_by_value_then_token(&device, vocabulary, 16);
            eprintln!("{backend:?} partitioned top-k V={vocabulary} K=16 passed exact host comparison");
        }
        // Shortlist K=64 (tile merge) and K=128 (streaming merge on V=248_320)
        // with heavy cross-partition ties at the K-th rank.
        for count in [64usize, 128] {
            top_k_orders_by_value_then_token(&device, 248_320, count);
            eprintln!("{backend:?} partitioned top-k V=248320 K={count} passed exact host comparison");
        }
        top_k_breaks_heavy_ties_across_partitions(&device);
    }
}

fn top_k_breaks_heavy_ties_across_partitions(device: &Device) {
    let charges = seismic::Charges::tally(device);
    let (rows, vocabulary, count) = (2usize, 12_288usize, 64usize);
    let mut logits = vec![-1.0f32; rows * vocabulary];
    // Row 0: 200 tied tokens at 5.0 scattered across all 3 partitions (must pick
    // the 64 lowest token indices), plus 10 strictly higher tokens at 8.0.
    for i in 0..10 {
        logits[i * 1000 + 300] = 8.0;
    }
    for i in 0..200 {
        let tok = (i * 59 + 17) % vocabulary;
        if logits[tok] < 5.0 {
            logits[tok] = 5.0;
        }
    }
    // Row 1: mix of -0.0, +0.0, and negative values with ties at 0.0.
    for tok in (0..vocabulary).step_by(37) {
        logits[vocabulary + tok] = if tok % 2 == 0 { -0.0f32 } else { 0.0f32 };
    }
    let implementation = draft_top_k::native_implementation(device)
        .unwrap()
        .expect("draft_top_k has a native implementation on every device");
    let kernel = declared::prepared(
        device,
        &draft_top_k::native_entry(),
        &specialization(
            &implementation.statics,
            |fixed| implementation.default_specialization(fixed).unwrap(),
            &[
                ("M", rows as u64),
                ("V", vocabulary as u64),
                ("K", count as u64),
            ],
        ),
    )
    .unwrap();
    let mut candidates = tensor(
        device,
        Element::i32(),
        &[rows * count, 2],
        &i32_bytes(&vec![-7; rows * count * 2]),
    );
    let mut unary = tensor(
        device,
        Element::f32(),
        &[rows, count],
        &f32_bytes(&vec![0.0; rows * count]),
    );
    kernel
        .call(&charges, draft_top_k::Args {
            logits: &tensor(
                device,
                Element::f32(),
                &[rows, vocabulary],
                &f32_bytes(&logits),
            ),
            candidates: &mut candidates,
            unary: &mut unary,
        })
        .unwrap();
    let mut expected_tokens = Vec::new();
    let mut expected_values = Vec::new();
    for row in 0..rows {
        let mut order = (0..vocabulary).collect::<Vec<_>>();
        let line = &logits[row * vocabulary..][..vocabulary];
        order.sort_by(|a, b| {
            let va = if line[*a] == 0.0 { 0.0f32 } else { line[*a] };
            let vb = if line[*b] == 0.0 { 0.0f32 } else { line[*b] };
            vb.total_cmp(&va).then(a.cmp(b))
        });
        for &token in &order[..count] {
            expected_tokens.extend([token as i32, 0]);
            expected_values.push(line[token]);
        }
    }
    assert_eq!(
        i32_values(&candidates.read_to_host().unwrap()),
        expected_tokens,
        "{:?} draft_top_k heavy ties candidates",
        device.backend()
    );
    assert_eq!(f32_values(&unary.read_to_host().unwrap()), expected_values);
}
