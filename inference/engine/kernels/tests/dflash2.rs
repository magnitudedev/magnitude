//! DFlash2's entries (`draft_convolve_input`, `draft_convolve_residual`,
//! `draft_gated_rows`, `draft_top_k`, `draft_path_step`) against host models
//! of their contracts: the upstream grouped dynamic causal convolution
//! restarted at every draft block, the gated product, the ordered top-k and
//! one step of the candidate path. The CPU test runs everywhere; the
//! accelerator test covers every other device the host has.

#[path = "common/formation.rs"]
mod formation;
use magnitude_kernels::entries::{
    draft_confidence, draft_convolve_input, draft_convolve_residual, draft_convolve_residual_norm,
    draft_gated_rows, draft_path_step, draft_select_chain, draft_top_k, feature_rows,
    readout_features_rows, rnn_markov_gate, select_compact_rows, tap_rows, token_confidence,
    widen_rows,
};
use seismic::{BackendName, Device, Element, Tensor};
use seismic::{PrecisionContract, kernel::CertifiedTensor};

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
        &[2, taps, groups, channels],
        &f32_bytes(&base_values),
    );

    let input = tensor(
        device,
        Element::bf16(),
        &[rows, groups, channels],
        &bf16_bytes(&input_values),
    );
    let mut convolved = Tensor::zeros(
        &charges,
        Element::bf16(),
        &[rows as u64, groups as u64, channels as u64],
    )
    .unwrap();
    device
        .prepare_kernel::<draft_convolve_input::Entry>(&draft_convolve_input::Spec {
            a: Element::bf16(),
            y: Element::bf16(),
            precision: PrecisionContract::Exact,
        })
        .unwrap()
        .dispatch_in_place(&draft_convolve_input::Args {
            input: &input,
            dynamic: &dynamic,
            base: &base,
            block,
            out: &mut convolved,
        })
        .unwrap();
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

    let output = tensor(
        device,
        Element::f32(),
        &[rows, groups, channels],
        &f32_bytes(&output_values),
    );
    let residual = tensor(
        device,
        Element::f32(),
        &[rows, groups, channels],
        &f32_bytes(&residual_values),
    );
    let mut finished = Tensor::zeros(
        &charges,
        Element::f32(),
        &[rows as u64, groups as u64, channels as u64],
    )
    .unwrap();
    device
        .prepare_kernel::<draft_convolve_residual::Entry>(&draft_convolve_residual::Spec {
            precision: PrecisionContract::Exact,
        })
        .unwrap()
        .dispatch_in_place(&draft_convolve_residual::Args {
            residual: &residual,
            output: &output,
            dynamic: &dynamic,
            base: &base,
            block,
            out: &mut finished,
        })
        .unwrap();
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
    let norm_values = (0..width)
        .map(|i| 0.75 + 0.01 * (i % 19) as f32)
        .collect::<Vec<_>>();
    let norm_tensor = tensor(
        device,
        Element::bf16(),
        &[groups, channels],
        &bf16_bytes(&norm_values),
    );

    let epsilon = 1.0e-6f32;
    let mut next = Tensor::zeros(
        &charges,
        Element::f32(),
        &[rows as u64, groups as u64, channels as u64],
    )
    .unwrap();
    let mut normed = Tensor::zeros(
        &charges,
        Element::bf16(),
        &[rows as u64, groups as u64, channels as u64],
    )
    .unwrap();
    device
        .prepare_kernel::<draft_convolve_residual_norm::Entry>(
            &draft_convolve_residual_norm::Spec {
                a: Element::bf16(),
                nw: Element::bf16(),
                precision: PrecisionContract::Exact,
            },
        )
        .unwrap()
        .dispatch_in_place(&draft_convolve_residual_norm::Args {
            residual: &residual,
            output: &output,
            dynamic: &dynamic,
            base: &base,
            norm: &norm_tensor,
            block,
            eps: epsilon,
            next: &mut next,
            normed: &mut normed,
        })
        .unwrap();
    close(
        &f32_values(&next.read_to_host().unwrap()),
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
        &bf16_values(&normed.read_to_host().unwrap()),
        &expected_normed,
        1.0e-2,
        &format!("{:?} draft_convolve_residual_norm normed", device.backend()),
    );
}

fn gated_rows_are_silu_times_up(device: &Device) {
    let charges = seismic::Charges::tally(device);
    let (rows, width) = (3usize, 300usize);
    let gate_values = values(rows * width, 6)
        .into_iter()
        .map(bf16_round)
        .collect::<Vec<_>>();
    let up_values = values(rows * width, 7)
        .into_iter()
        .map(bf16_round)
        .collect::<Vec<_>>();
    let mut gated = Tensor::zeros(&charges, Element::bf16(), &[rows as u64, width as u64]).unwrap();
    device
        .prepare_kernel::<draft_gated_rows::Entry>(&draft_gated_rows::Spec {
            a: Element::bf16(),
            precision: PrecisionContract::Exact,
        })
        .unwrap()
        .dispatch_in_place(&draft_gated_rows::Args {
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
            out: &mut gated,
        })
        .unwrap();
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
fn top_k(
    device: &Device,
    rows: usize,
    vocabulary: usize,
    count: usize,
    logits: &[f32],
) -> (Tensor, Tensor) {
    let mut candidates = tensor(
        device,
        Element::i32(),
        &[rows, count],
        &i32_bytes(&vec![-7; rows * count]),
    );
    let mut unary = tensor(
        device,
        Element::f32(),
        &[rows, count],
        &f32_bytes(&vec![f32::NAN; rows * count]),
    );
    device
        .prepare_kernel::<draft_top_k::Entry>(&draft_top_k::Spec {
            k: count as u32,
            precision: PrecisionContract::Exact,
        })
        .unwrap()
        .dispatch_in_place(&draft_top_k::Args {
            logits: &tensor(
                device,
                Element::f32(),
                &[rows, vocabulary],
                &f32_bytes(logits),
            ),
            candidates: &mut candidates,
            unary: &mut unary,
        })
        .unwrap();
    (candidates, unary)
}
fn select(
    device: &Device,
    table: &Tensor,
    anchors: &[i32],
    candidates: &Tensor,
    unary: &Tensor,
    hidden: &[f32],
    successor: &[f32],
) -> Vec<i32> {
    let slots = anchors.len();
    let rank = table.extents()[1] as usize;
    let steps = candidates.extents()[0] as usize / slots;
    let count = candidates.extents()[1] as usize;
    let shape = [steps as u64, slots as u64, count as u64];
    let charges = seismic::Charges::tally(device);
    let mut selection =
        Tensor::zeros(&charges, Element::i32(), &[steps as u64, slots as u64]).unwrap();
    device
        .prepare_kernel::<draft_select_chain::Entry>(&draft_select_chain::Spec {
            a: Element::bf16(),
            ew: table.element(),
            precision: PrecisionContract::Exact,
        })
        .unwrap()
        .dispatch_in_place(&draft_select_chain::Args {
            table,
            anchors: CertifiedTensor::host(&tensor(
                device,
                Element::i32(),
                &[slots],
                &i32_bytes(anchors),
            )),
            candidates: CertifiedTensor::host(&candidates.reshape(&shape).unwrap()),
            unary: &unary.reshape(&shape).unwrap(),
            hidden: &tensor(
                device,
                Element::bf16(),
                &[steps, slots, rank],
                &bf16_bytes(hidden),
            ),
            successor: &tensor(
                device,
                Element::bf16(),
                &[steps, slots, count, rank],
                &bf16_bytes(successor),
            ),
            selection: &mut selection,
        })
        .unwrap();
    i32_values(&selection.read_to_host().unwrap())
}
#[test]
fn draft_top_k_exact_excludes_nan_payloads_and_distinguishes_empty_from_negative_infinity() {
    for device in seismic_native_tests::every_device() {
        for v in [1usize, 2, 128] {
            // The exact entry excludes NaNs even for a singleton. A valid
            // -infinity has the same score as an empty slot but a real index.
            let mut logits: Vec<_> = [0x7fc0_0001, 0xffc0_0002]
                .into_iter()
                .map(f32::from_bits)
                .cycle()
                .take(3 * v)
                .collect();
            logits[2 * v - 1] = f32::NEG_INFINITY;
            logits[3 * v - 1] = 0.;
            logits[2 * v] = -0.;
            let (candidates, unary) = top_k(&device, 3, v, 1, &logits);
            assert_eq!(
                candidates.read_to_host().unwrap(),
                i32_bytes(&[-1, (v - 1) as i32, 0]),
                "{:?} V={v} excludes NaNs and breaks zero ties by index",
                device.backend()
            );
            assert_eq!(
                unary.read_to_host().unwrap(),
                f32_bytes(&[f32::NEG_INFINITY, f32::NEG_INFINITY, 0.]),
                "{:?} V={v} canonicalizes the winning negative zero",
                device.backend()
            );
        }
    }
}

fn top_k_orders_by_value_then_token(device: &Device, vocabulary: usize, count: usize) {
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
    let (candidates, unary) = top_k(device, rows, vocabulary, count, &logits);
    let mut expected_tokens = Vec::new();
    let mut expected_values = Vec::new();
    for row in 0..rows {
        let mut order = (0..vocabulary).collect::<Vec<_>>();
        let line = &logits[row * vocabulary..][..vocabulary];
        order.sort_by(|a, b| line[*b].total_cmp(&line[*a]).then(a.cmp(b)));
        for &token in &order[..count] {
            expected_tokens.push(token as i32);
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
        expected.push(tokens[slot * count + best]);
    }
    let mut selection = Tensor::zeros(&charges, Element::i32(), &[slots as u64]).unwrap();
    device
        .prepare_kernel::<draft_path_step::Entry>(&draft_path_step::Spec {
            a: Element::bf16(),
            precision: PrecisionContract::Exact,
        })
        .unwrap()
        .dispatch_with_dims(
            &draft_path_step::Args {
                candidates: CertifiedTensor::host(&tensor(
                    device,
                    Element::i32(),
                    &[slots, count],
                    &i32_bytes(&tokens),
                )),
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
                    &[slots, count, rank],
                    &bf16_bytes(&successor_values),
                ),
                selection: &mut selection,
            },
            &Default::default(),
            &[("V", 128)],
        )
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
    let anchors = [12i32, -1, 37];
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

    let mut expected = vec![-1; outputs];
    for slot in 0..slots {
        let mut prev = anchors[slot];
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
            expected[row] = chosen;
            prev = chosen;
        }
    }

    let table = tensor(device, table_element, &[vocab, rank], table_bytes);
    let candidates = tensor(
        device,
        Element::i32(),
        &[outputs, count],
        &i32_bytes(&tokens),
    );
    let unary = tensor(
        device,
        Element::f32(),
        &[outputs, count],
        &f32_bytes(&unary_values),
    );
    assert_eq!(
        select(
            device,
            &table,
            &anchors,
            &candidates,
            &unary,
            &hidden_values,
            &successor_values
        ),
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
    for (source_name, resident_name, seed) in
        [("gguf_q8_0", "q8g32s", 17u32), ("gguf_q4_k", "q4k", 29u32)]
    {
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
    let target = formation::floor(BackendName::Vulkan);
    macro_rules! form { ($($entry:ident),*)=>{$(
formation::form::<$entry::Entry>(&target,&formation::bindings::<$entry::Entry>(),seismic::kernel::RowRegime::General);
)*} }
    form!(
        tap_rows,
        feature_rows,
        widen_rows,
        draft_confidence,
        token_confidence,
        draft_convolve_input,
        draft_convolve_residual,
        draft_convolve_residual_norm,
        draft_gated_rows,
        draft_top_k,
        draft_path_step,
        rnn_markov_gate,
        readout_features_rows,
        select_compact_rows
    );
    use seismic_lang::registry::Layout;
    for ew in [
        Element::bf16(),
        Element::stored("q8g32s", Layout::Rows16).unwrap(),
        Element::stored("q4k", Layout::Rows16).unwrap(),
    ] {
        formation::prepare::<draft_select_chain::Entry>(
            &target,
            &draft_select_chain::Spec {
                a: Element::bf16(),
                ew,
                precision: PrecisionContract::Exact,
            },
        );
    }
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
    for device in
        seismic_native_tests::devices(&[BackendName::Metal, BackendName::Cuda, BackendName::Vulkan])
    {
        entries_match_on(&device);
    }
}

#[test]
fn partitioned_top_k_matches_full_vocabulary_on_accelerators() {
    for device in
        seismic_native_tests::devices(&[BackendName::Metal, BackendName::Cuda, BackendName::Vulkan])
    {
        let backend = device.backend();
        for vocabulary in [8192usize, 8193, 8199, 65_536, 248_320] {
            top_k_orders_by_value_then_token(&device, vocabulary, 16);
            eprintln!(
                "{backend:?} partitioned top-k V={vocabulary} K=16 passed exact host comparison"
            );
        }
        for count in [1usize, 8, 64, 128] {
            top_k_orders_by_value_then_token(&device, 248_320, count);
            eprintln!(
                "{backend:?} partitioned top-k V=248320 K={count} passed exact host comparison"
            );
        }
        top_k_breaks_heavy_ties_across_partitions(&device);
        top_k_shortlist_sparse_matches_host(&device, 248_320, 16);
        top_k_shortlist_sparse_matches_host(&device, 248_320, 64);
        eprintln!(
            "{backend:?} shortlist-sparse top-k V=248320 K=16,64 passed exact host comparison"
        );
    }
}

/// Regression test for Issue #500: DFlash2 shortlist placement leaves 248,256
/// entries at `-inf` and scatters at most 64 finite (or NaN) logits into
/// `[O, 248_320]`, followed by `draft_top_k` (`K=16` and `K=64`). Every
/// selected token must match the host reference and stay strictly in `0..V`.
fn top_k_shortlist_sparse_matches_host(device: &Device, vocabulary: usize, count: usize) {
    let rows = 3usize;
    let mut logits = vec![f32::NEG_INFINITY; rows * vocabulary];
    // Row 0: 64 finite shortlist entries scattered across the full 248,320 vocab
    // including token 0, token V-1, and ties across workgroup lanes.
    let sparse_tokens: Vec<usize> = (0..64)
        .map(|i| match i {
            0 => 0,
            1 => vocabulary - 1,
            _ => (i * 3877 + 131) % vocabulary,
        })
        .collect();
    for (i, &tok) in sparse_tokens.iter().enumerate() {
        logits[tok] = match i {
            0..=3 => 12.5, // 4-way tie at the top
            4..=19 => 10.0 - (i as f32) * 0.125,
            _ => -5.0 + (i as f32) * 0.05,
        };
    }
    // Row 1: 32 finite shortlist entries + 32 NaNs + 248,256 `-inf` entries.
    // Even with NaNs in the shortlist, the remaining `-inf` entries have valid
    // indices and must be chosen without manufacturing OOV tokens.
    for (i, &tok) in sparse_tokens.iter().enumerate() {
        logits[vocabulary + tok] = if i < 32 {
            6.0 - (i as f32) * 0.2
        } else {
            f32::NAN
        };
    }
    // Row 2: all `-inf` except 4 finite logits (tests fallback into `-inf` tie-breaks
    // at tokens 0, 1, 2, ... for ranks 4..K).
    for (i, &tok) in [123_456usize, 7, 248_318, 4096].iter().enumerate() {
        logits[2 * vocabulary + tok] = 3.0 - (i as f32) * 0.5;
    }

    let (candidates, unary) = top_k(device, rows, vocabulary, count, &logits);
    let mut expected_tokens = Vec::new();
    let mut expected_values = Vec::new();
    for row in 0..rows {
        let line = &logits[row * vocabulary..][..vocabulary];
        let mut order = (0..vocabulary)
            .filter(|&t| !line[t].is_nan())
            .collect::<Vec<_>>();
        order.sort_by(|a, b| line[*b].total_cmp(&line[*a]).then(a.cmp(b)));
        for &token in &order[..count] {
            expected_tokens.push(token as i32);
            expected_values.push(line[token]);
        }
    }
    let got_candidates = i32_values(&candidates.read_to_host().unwrap());
    let got_unary = f32_values(&unary.read_to_host().unwrap());
    assert_eq!(
        got_candidates,
        expected_tokens,
        "{:?} shortlist-sparse draft_top_k V={vocabulary} K={count} candidates",
        device.backend()
    );
    assert_eq!(
        got_unary,
        expected_values,
        "{:?} shortlist-sparse draft_top_k V={vocabulary} K={count} unary",
        device.backend()
    );
}

/// Chained shortlist regression for issue 500. A finite row must select
/// a vocabulary index. An all-NaN row must publish None and clear its
/// predecessor before the next step. Other slots remain independent.
fn top_k_then_select_chain_handles_shortlist_and_nonfinite(device: &Device) {
    let (steps, slots, count, rank, vocab) = (3usize, 2usize, 16usize, 32usize, 248_320usize);
    let outputs = steps * slots;

    let mut logits = vec![f32::NEG_INFINITY; outputs * vocab];
    for step in 0..steps {
        for slot in 0..slots {
            let row = step * slots + slot;
            if slot == 1 && step == 1 {
                // Entire row is NaN: no valid candidate exists.
                logits[row * vocab..(row + 1) * vocab].fill(f32::NAN);
            } else {
                // Sparse finite shortlist across the full 248,320 vocabulary.
                for i in 0..32usize {
                    let tok = ((row * 9973 + i * 7919 + 42) % vocab) as usize;
                    logits[row * vocab + tok] = 10.0 - (i as f32) * 0.25;
                }
            }
        }
    }

    let (candidates, unary) = top_k(device, outputs, vocab, count, &logits);
    // Small table (bf16, all deterministic finite values) for the full V rows.
    let table_values = (0..vocab * rank)
        .map(|i| bf16_round(((i * 19 + 5) % 41) as f32 / 11.0 - 1.8))
        .collect::<Vec<_>>();
    let hidden_values = (0..outputs * rank)
        .map(|i| bf16_round(((i * 7 + 3) % 29) as f32 / 10.0 - 1.4))
        .collect::<Vec<_>>();
    let successor_values = (0..outputs * count * rank)
        .map(|i| bf16_round(((i * 13 + 7) % 31) as f32 / 10.0 - 1.5))
        .collect::<Vec<_>>();
    let anchors = [42i32, 100];

    // Compute host reference from the exact `candidates` / `unary` emitted by `draft_top_k`
    // (after first asserting finite rows produced exact in-vocabulary candidates).
    let got_candidates = i32_values(&candidates.read_to_host().unwrap());
    let got_unary = f32_values(&unary.read_to_host().unwrap());
    for step in 0..steps {
        for slot in 0..slots {
            let row = step * slots + slot;
            if slot == 1 && step == 1 {
                for c in 0..count {
                    let tok = got_candidates[row * count + c];
                    assert!(
                        tok == -1,
                        "{:?} all-NaN row expected OOV sentinel candidate, got {tok}",
                        device.backend()
                    );
                }
            } else {
                let line = &logits[row * vocab..][..vocab];
                let mut order = (0..vocab).collect::<Vec<_>>();
                order.sort_by(|a, b| line[*b].total_cmp(&line[*a]).then(a.cmp(b)));
                for c in 0..count {
                    assert_eq!(
                        got_candidates[row * count + c],
                        order[c] as i32,
                        "{:?} chained top-k row={row} rank={c}",
                        device.backend()
                    );
                }
            }
        }
    }

    let mut expected = vec![-1; outputs];
    for slot in 0..slots {
        let mut prev = anchors[slot];
        for step in 0..steps {
            let row = step * slots + slot;
            let mut best_score = f32::NEG_INFINITY;
            let mut best_cand = 0usize;
            for cand in 0..count {
                let mut dot = 0.0f32;
                if prev >= 0 && (prev as usize) < vocab {
                    for r in 0..rank {
                        let p = table_values[prev as usize * rank + r];
                        let h = hidden_values[row * rank + r];
                        let s = successor_values[(row * count + cand) * rank + r];
                        dot = (p * h).mul_add(s, dot);
                    }
                }
                let score = dot + got_unary[row * count + cand];
                if score > best_score {
                    best_score = score;
                    best_cand = cand;
                }
            }
            let chosen = got_candidates[row * count + best_cand];
            if chosen >= 0 && (chosen as usize) < vocab {
                expected[row] = chosen;
                prev = chosen;
            } else {
                prev = -1;
            }
        }
    }

    let table = tensor(
        device,
        Element::bf16(),
        &[vocab, rank],
        &bf16_bytes(&table_values),
    );
    let got_selection = select(
        device,
        &table,
        &anchors,
        &candidates,
        &unary,
        &hidden_values,
        &successor_values,
    );
    assert_eq!(
        got_selection,
        expected,
        "{:?} chained draft_top_k -> draft_select_chain (expected None on all-NaN step)",
        device.backend()
    );
}

#[test]
fn draft_top_k_and_select_chain_handle_shortlist_and_nonfinite_on_cpu() {
    for device in seismic_native_tests::devices(&[BackendName::Cpu]) {
        top_k_then_select_chain_handles_shortlist_and_nonfinite(&device);
    }
}

#[test]
fn draft_top_k_and_select_chain_handle_shortlist_and_nonfinite_on_accelerators() {
    for device in
        seismic_native_tests::devices(&[BackendName::Metal, BackendName::Cuda, BackendName::Vulkan])
    {
        top_k_then_select_chain_handles_shortlist_and_nonfinite(&device);
    }
}

// Keep the Issue 500 constraints on the emitted program across wave sizes.
#[test]
fn vulkan_dflash2_spirv_profiles_validate_and_inline_barriers() {
    for profile in [
        formation::floor(BackendName::Vulkan),
        formation::vulkan_profile(256, 16384, 32, false),
        formation::vulkan_profile(256, 16384, 64, false),
    ] {
        let validate = |program: seismic::kernel::PreparedCompiledKernel| {
            for kernel in program.lowered_kernels() {
                verify_spirv(
                    program.entry_name(),
                    kernel.payload.as_spirv_words().unwrap(),
                );
            }
        };
        macro_rules! check { ($($entry:ident),*)=>{$(
validate(formation::form::<$entry::Entry>(&profile,&formation::bindings::<$entry::Entry>(),seismic::kernel::RowRegime::General));
)*} }
        check!(
            draft_path_step,
            draft_convolve_residual_norm,
            draft_confidence,
            readout_features_rows,
            select_compact_rows
        );
        for k in [16, 64, 128] {
            validate(formation::prepare::<draft_top_k::Entry>(
                &profile,
                &draft_top_k::Spec {
                    k,
                    precision: PrecisionContract::Exact,
                },
            ));
        }
        for ew in [
            Element::bf16(),
            Element::stored("q8g32s", seismic_lang::registry::Layout::Rows16).unwrap(),
        ] {
            validate(formation::prepare::<draft_select_chain::Entry>(
                &profile,
                &draft_select_chain::Spec {
                    a: Element::bf16(),
                    ew,
                    precision: PrecisionContract::Exact,
                },
            ));
        }
    }
}

fn verify_spirv(name: &str, module: &[u32]) {
    const OP_NAME: u32 = 5;
    const OP_ENTRY_POINT: u32 = 15;
    const OP_EXECUTION_MODE: u32 = 16;
    const OP_TYPE_ARRAY: u32 = 28;
    const OP_TYPE_POINTER: u32 = 32;
    const OP_CONSTANT: u32 = 43;
    const OP_FUNCTION: u32 = 54;
    const OP_FUNCTION_END: u32 = 56;
    const OP_VARIABLE: u32 = 59;
    const OP_ACCESS_CHAIN: u32 = 65;
    const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
    const OP_CONTROL_BARRIER: u32 = 224;
    const OP_GROUP_NON_UNIFORM_FIRST: u32 = 333;
    const OP_GROUP_NON_UNIFORM_LAST: u32 = 364;
    const STORAGE_WORKGROUP: u32 = 4;
    const STORAGE_FUNCTION: u32 = 7;
    const MODE_MAXIMALLY_RECONVERGES: u32 = 6023;

    let decode_spv_str = |words: &[u32]| -> String {
        let bytes: Vec<u8> = words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .take_while(|&b| b != 0)
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    };
    let mut names = std::collections::HashMap::<u32, String>::new();
    let mut array_types = std::collections::HashSet::<u32>::new();
    let mut ptr_to_fn_array_types = std::collections::HashSet::<u32>::new();
    let mut fn_array_vars = std::collections::HashSet::<u32>::new();
    let mut constant_ids = std::collections::HashSet::<u32>::new();
    let mut entry_fn_id = None::<u32>;
    let mut in_entry = false;

    let mut helper_barriers = 0usize;
    let mut helper_barrier_fns = Vec::<String>::new();
    let mut helper_subgroup_ops = 0usize;
    let mut helper_subgroup_fns = Vec::<String>::new();
    let mut workgroup_var_ids = std::collections::HashSet::<u32>::new();
    let mut accessed_wg_vars = std::collections::HashSet::<u32>::new();
    let mut dynamic_fn_array_accesses = 0usize;
    let mut uses_maximal_reconvergence = false;
    let mut current_fn = String::new();
    let mut at = 5;
    while at < module.len() {
        let words = (module[at] >> 16) as usize;
        assert!(words > 0 && at + words <= module.len());
        let opcode = module[at] & 0xffff;
        match opcode {
            OP_NAME if words >= 3 => {
                let id = module[at + 1];
                let name = decode_spv_str(&module[at + 2..at + words]);
                names.insert(id, name);
            }
            OP_ENTRY_POINT if words >= 4 => {
                entry_fn_id = Some(module[at + 2]);
            }
            OP_EXECUTION_MODE if words >= 3 => {
                if module[at + 2] == MODE_MAXIMALLY_RECONVERGES {
                    uses_maximal_reconvergence = true;
                }
            }
            OP_TYPE_ARRAY if words >= 4 => {
                array_types.insert(module[at + 1]);
            }
            OP_TYPE_POINTER if words >= 4 => {
                if module[at + 2] == STORAGE_FUNCTION && array_types.contains(&module[at + 3]) {
                    ptr_to_fn_array_types.insert(module[at + 1]);
                }
            }
            OP_CONSTANT if words >= 4 => {
                constant_ids.insert(module[at + 2]);
            }
            OP_VARIABLE if words >= 4 => {
                let ty = module[at + 1];
                let id = module[at + 2];
                let storage = module[at + 3];
                if storage == STORAGE_WORKGROUP {
                    workgroup_var_ids.insert(id);
                } else if storage == STORAGE_FUNCTION && ptr_to_fn_array_types.contains(&ty) {
                    fn_array_vars.insert(id);
                }
            }
            OP_FUNCTION if words >= 5 => {
                let fn_id = module[at + 2];
                let fn_name = names.get(&fn_id).map(String::as_str);
                current_fn = fn_name.unwrap_or("<unnamed>").to_owned();
                in_entry = entry_fn_id == Some(fn_id);
            }
            OP_FUNCTION_END => {
                in_entry = false;
            }
            OP_CONTROL_BARRIER => {
                if !in_entry {
                    helper_barriers += 1;
                    if !helper_barrier_fns.contains(&current_fn) {
                        helper_barrier_fns.push(current_fn.clone());
                    }
                }
            }
            OP_GROUP_NON_UNIFORM_FIRST..=OP_GROUP_NON_UNIFORM_LAST => {
                if !in_entry {
                    helper_subgroup_ops += 1;
                    if !helper_subgroup_fns.contains(&current_fn) {
                        helper_subgroup_fns.push(current_fn.clone());
                    }
                }
            }
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if words >= 5 => {
                let base_ptr = module[at + 3];
                if workgroup_var_ids.contains(&base_ptr) {
                    accessed_wg_vars.insert(base_ptr);
                }
                if fn_array_vars.contains(&base_ptr) {
                    for idx in &module[at + 4..at + words] {
                        if !constant_ids.contains(idx) {
                            dynamic_fn_array_accesses += 1;
                        }
                    }
                }
            }
            _ => {}
        }
        at += words;
    }

    assert_eq!(
        helper_barriers, 0,
        "{name} barriers in {helper_barrier_fns:?}"
    );
    assert_eq!(
        helper_subgroup_ops, 0,
        "{name} subgroup operations in {helper_subgroup_fns:?}"
    );
    assert!(
        accessed_wg_vars.len() <= 1,
        "{name} uses multiple workgroup blocks"
    );
    if name == "draft_top_k" {
        assert_eq!(
            dynamic_fn_array_accesses, 0,
            "{name} dynamic register-array access"
        );
    }
    if matches!(name, "draft_top_k" | "draft_select_chain") {
        assert!(
            !uses_maximal_reconvergence,
            "{name} relies on maximal reconvergence"
        );
    }
}
fn top_k_breaks_heavy_ties_across_partitions(device: &Device) {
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
    let (candidates, unary) = top_k(device, rows, vocabulary, count, &logits);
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
            expected_tokens.push(token as i32);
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
