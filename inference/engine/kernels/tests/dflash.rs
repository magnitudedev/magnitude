//! The separate-draft entries (`tap_rows`, `feature_rows`,
//! `draft_confidence`, `token_confidence`) against host models of their
//! contracts. The CPU test
//! runs everywhere; the accelerator test covers every other device the host
//! has.

use seismic::{PrecisionContract, kernel::CertifiedTensor};

use magnitude_kernels::entries::{draft_confidence, feature_rows, tap_rows, token_confidence};
use seismic::{BackendName, Device, Element, Tensor};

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

fn i32_bytes(values: &[i32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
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

fn taps_write_their_column_blocks(device: &Device) {
    let charges = seismic::Charges::tally(device);
    for (rows, width, taps) in [(1usize, 64usize, 2usize), (5, 96, 3), (17, 128, 5)] {
        let kernel = device
            .prepare_kernel::<tap_rows::Entry>(&tap_rows::Spec {
                a: Element::bf16(),
                precision: PrecisionContract::Exact,
            })
            .unwrap();
        let sentinel = vec![7.0f32; rows * taps * width];
        let mut buffer = Tensor::from_host(
            &charges,
            Element::bf16(),
            &[rows as u64, taps as u64, width as u64],
            &bf16_bytes(&sentinel),
        )
        .unwrap();
        let mut expected = sentinel.clone();
        // Write every other tap, leaving the rest untouched.
        for tap in (0..taps).step_by(2) {
            let residual_values = values(rows * width, tap as u32 + 1);
            let residual = Tensor::from_host(
                &charges,
                Element::f32(),
                &[rows as u64, width as u64],
                &f32_bytes(&residual_values),
            )
            .unwrap();
            kernel
                .dispatch_in_place(&tap_rows::Args {
                    residual: &residual,
                    index: tap as u64,
                    taps: &mut buffer,
                })
                .unwrap();
            for row in 0..rows {
                for column in 0..width {
                    expected[row * taps * width + tap * width + column] =
                        bf16_round(residual_values[row * width + column]);
                }
            }
        }
        assert_eq!(
            bf16_values(&buffer.read_to_host().unwrap()),
            expected,
            "{:?} tap_rows {rows}x{width}x{taps}",
            device.backend()
        );
    }
}

fn features_gather_the_published_rows(device: &Device) {
    let charges = seismic::Charges::tally(device);
    for (rows, width, published) in [(1usize, 64usize, vec![0i32]), (9, 96, vec![8, 0, 3])] {
        let outputs = published.len();
        let kernel = device
            .prepare_kernel::<feature_rows::Entry>(&feature_rows::Spec {
                a: Element::bf16(),
                precision: PrecisionContract::Exact,
            })
            .unwrap();
        let fused_values = values(rows * width, 11);
        let fused = Tensor::from_host(
            &charges,
            Element::f32(),
            &[rows as u64, width as u64],
            &f32_bytes(&fused_values),
        )
        .unwrap();
        let out_rows = Tensor::from_host(
            &charges,
            Element::u32(),
            &[outputs as u64],
            &i32_bytes(&published),
        )
        .unwrap();
        let mut features =
            Tensor::zeros(&charges, Element::bf16(), &[outputs as u64, width as u64]).unwrap();
        kernel
            .dispatch_in_place(&feature_rows::Args {
                fused: &fused,
                out_rows: CertifiedTensor::host(&out_rows),
                features: &mut features,
            })
            .unwrap();
        let expected = published
            .iter()
            .flat_map(|&row| {
                fused_values[row as usize * width..][..width]
                    .iter()
                    .map(|value| bf16_round(*value))
            })
            .collect::<Vec<_>>();
        assert_eq!(
            bf16_values(&features.read_to_host().unwrap()),
            expected,
            "{:?} feature_rows {rows}x{width}",
            device.backend()
        );
    }
}

fn confidence_declines_below_the_threshold(device: &Device) {
    let charges = seismic::Charges::tally(device);
    let (slots, width, rank) = (6usize, 128usize, 32usize);
    let kernel = device
        .prepare_kernel::<draft_confidence::Entry>(&draft_confidence::Spec {
            a: Element::bf16(),
            precision: PrecisionContract::Exact,
        })
        .unwrap();
    let feature_values = values(slots * width, 3)
        .into_iter()
        .map(bf16_round)
        .collect::<Vec<_>>();
    let memory_values = values(slots * rank, 5)
        .into_iter()
        .map(bf16_round)
        .collect::<Vec<_>>();
    let weight_values = values(width + rank, 7)
        .into_iter()
        .map(|value| value / 16.0)
        .collect::<Vec<_>>();
    let bias_value = 0.25f32;
    let confidence = |slot: usize| {
        let score = feature_values[slot * width..][..width]
            .iter()
            .zip(&weight_values[..width])
            .map(|(x, w)| x * w)
            .sum::<f32>()
            + memory_values[slot * rank..][..rank]
                .iter()
                .zip(&weight_values[width..])
                .map(|(x, w)| x * w)
                .sum::<f32>()
            + bias_value;
        1.0 / (1.0 + (-score).exp())
    };
    let confidences = (0..slots).map(confidence).collect::<Vec<_>>();
    let mut sorted = confidences.clone();
    sorted.sort_by(f32::total_cmp);
    // A threshold midway between two confidences, far from either.
    let threshold = (sorted[slots / 2 - 1] + sorted[slots / 2]) / 2.0;
    assert!(sorted[slots / 2] - sorted[slots / 2 - 1] > 1.0e-3);
    let features = Tensor::from_host(
        &charges,
        Element::bf16(),
        &[slots as u64, width as u64],
        &bf16_bytes(&feature_values),
    )
    .unwrap();
    let memory = Tensor::from_host(
        &charges,
        Element::bf16(),
        &[slots as u64, rank as u64],
        &bf16_bytes(&memory_values),
    )
    .unwrap();
    let weight = Tensor::from_host(
        &charges,
        Element::f32(),
        &[(width + rank) as u64],
        &f32_bytes(&weight_values),
    )
    .unwrap();
    let bias =
        Tensor::from_host(&charges, Element::f32(), &[1], &f32_bytes(&[bias_value])).unwrap();
    let mut declined = Tensor::zeros(
        &charges,
        Element::dense(seismic_lang::types::DType::Bool),
        &[slots as u64],
    )
    .unwrap();
    kernel
        .dispatch_in_place(&draft_confidence::Args {
            features: &features,
            memory: &memory,
            weight: &weight,
            bias: &bias,
            threshold,
            declined: &mut declined,
        })
        .unwrap();
    let actual = declined.read_to_host().unwrap();
    let expected = confidences
        .iter()
        .map(|&x| u8::from(x < threshold))
        .collect::<Vec<_>>();
    assert_eq!(actual, expected, "{:?} draft_confidence", device.backend());
}

/// Each selection's token probability under the softmax of the logits row
/// it names, and 0 for a selection that failed.
fn token_confidence_is_the_selected_probability(device: &Device) {
    let charges = seismic::Charges::tally(device);
    let (rows, vocabulary) = (5usize, 3001usize);
    // Selection r reads logits row (2 r) mod 5: rows out of order.
    let row_map = (0..rows)
        .map(|row| (2 * row % rows) as i32)
        .collect::<Vec<_>>();
    let kernel = device
        .prepare_kernel::<token_confidence::Entry>(&token_confidence::Spec {
            precision: PrecisionContract::Exact,
        })
        .unwrap();
    let logit_values = values(rows * vocabulary, 11)
        .into_iter()
        .map(|value| value / 64.0)
        .collect::<Vec<_>>();
    // Row r selects token 97 r; row 3's selection failed.
    let selection_values = (0..rows)
        .map(|row| if row == 3 { -1 } else { 97 * row as i32 })
        .collect::<Vec<_>>();
    let expected = (0..rows)
        .map(|row| {
            if row == 3 {
                return 0.0;
            }
            let line = &logit_values[row_map[row] as usize * vocabulary..][..vocabulary];
            let maximum = line.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let total = line
                .iter()
                .map(|logit| (logit - maximum).exp())
                .sum::<f32>();
            (line[97 * row] - maximum).exp() / total
        })
        .collect::<Vec<_>>();
    let logits = Tensor::from_host(
        &charges,
        Element::f32(),
        &[rows as u64, vocabulary as u64],
        &f32_bytes(&logit_values),
    )
    .unwrap();
    let selection = Tensor::from_host(
        &charges,
        Element::i32(),
        &[rows as u64],
        &i32_bytes(&selection_values),
    )
    .unwrap();
    let mut confidence = Tensor::from_host(
        &charges,
        Element::f32(),
        &[rows as u64],
        &f32_bytes(&vec![f32::NAN; rows]),
    )
    .unwrap();
    kernel
        .dispatch_in_place(&token_confidence::Args {
            logits: &logits,
            rows: CertifiedTensor::host(
                &Tensor::from_host(
                    &charges,
                    Element::i32(),
                    &[rows as u64],
                    &i32_bytes(&row_map),
                )
                .unwrap(),
            ),
            selected: CertifiedTensor::host(&selection),
            confidence: &mut confidence,
        })
        .unwrap();
    let actual = confidence
        .read_to_host()
        .unwrap()
        .chunks_exact(4)
        .map(|word| f32::from_le_bytes(word.try_into().unwrap()))
        .collect::<Vec<_>>();
    assert_eq!(actual.len(), rows);
    for (row, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
        assert!(
            (actual - expected).abs() <= 1.0e-6 + 1.0e-4 * expected,
            "{:?} token_confidence row {row}: {actual} against {expected}",
            device.backend()
        );
    }
}

fn entries_match_on(device: &Device) {
    taps_write_their_column_blocks(device);
    features_gather_the_published_rows(device);
    confidence_declines_below_the_threshold(device);
    token_confidence_is_the_selected_probability(device);
}

#[test]
fn dflash_entries_match_the_host_model_on_cpu() {
    for device in seismic_native_tests::devices(&[BackendName::Cpu]) {
        entries_match_on(&device);
    }
}

#[test]
fn dflash_entries_match_the_host_model_on_accelerators() {
    for device in
        seismic_native_tests::devices(&[BackendName::Metal, BackendName::Cuda, BackendName::Vulkan])
    {
        entries_match_on(&device);
    }
}
