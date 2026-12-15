//! LiLiCorr's corrector entries (`corrector_features`, `corrector_rows`,
//! `corrector_nodes`, `corrector_attention`, `corrector_factors`,
//! `corrector_path`) against host models of their contracts
//! (`corrector.seismic`, transcribed from llama.cpp's
//! `build_lilicorr_scores` and the greedy lattice walk of
//! `common/speculative.cpp`). Both small exact shapes and production
//! geometries run through the same generated entries.

use corrector_rows::CorrectorRowForm;
use magnitude_kernels::entries::{
    corrector_attention, corrector_factors, corrector_features, corrector_nodes, corrector_path,
    corrector_rows,
};
use seismic::kernel::{certify_host_indices_u32, CertifiedTensor};
use seismic::{BackendName, Device, Element, PrecisionContract, Tensor};
use seismic_native_tests::rounding::bf16_bits;

fn bf16_round(value: f32) -> f32 {
    f32::from_bits(u32::from(bf16_bits(value)) << 16)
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

/// Deterministic values in [-2, 2).
fn values(count: usize, seed: u32) -> Vec<f32> {
    (0..count)
        .map(|index| {
            ((index as u32).wrapping_mul(2654435761) ^ seed.wrapping_mul(40503)) % 2001
        } as f32
            / 500.0
            - 2.0)
        .collect()
}

fn output(device: &Device, element: Element, shape: &[usize]) -> Tensor {
    let extents = shape.iter().map(|&v| v as u64).collect::<Vec<_>>();
    Tensor::zeros(&seismic::Charges::tally(device), element, &extents).unwrap()
}

fn tensor(device: &Device, element: Element, shape: &[usize], bytes: &[u8]) -> Tensor {
    let shape = shape
        .iter()
        .map(|extent| *extent as u64)
        .collect::<Vec<_>>();
    Tensor::from_host(&seismic::Charges::tally(device), element, &shape, bytes).unwrap()
}

fn f32_tensor(device: &Device, shape: &[usize], values: &[f32]) -> Tensor {
    tensor(device, Element::f32(), shape, &f32_bytes(values))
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

fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

// ---------------------------------------------------------------------------
// Host models.

/// `corrector_features`: per row and rank, the five features layer-normed
/// and projected.
#[allow(clippy::too_many_arguments)]
fn features_model(
    rows: usize,
    vocabulary: usize,
    top_k: usize,
    width: usize,
    logits: &[f32],
    unary: &[f32],
    norm_weight: &[f32],
    norm_bias: &[f32],
    up_weight: &[f32],
    up_bias: &[f32],
    epsilon: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * top_k * width];
    for row in 0..rows {
        let line = &logits[row * vocabulary..][..vocabulary];
        let maximum = line.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let total = line
            .iter()
            .map(|logit| f64::from((logit - maximum).exp()))
            .sum::<f64>();
        let normalizer = maximum + total.ln() as f32;
        for rank in 0..top_k {
            let lp = unary[row * top_k + rank] - normalizer;
            let features = [
                lp,
                lp.exp(),
                unary[row * top_k + rank] - unary[row * top_k],
                if top_k > 1 {
                    rank as f32 / (top_k - 1) as f32
                } else {
                    0.0
                },
                if rank == 0 { 1.0 } else { 0.0 },
            ];
            let mean = features.iter().sum::<f32>() / 5.0;
            let variance = features
                .iter()
                .map(|f| (f - mean) * (f - mean))
                .sum::<f32>()
                / 5.0;
            let inverse = 1.0 / (variance + epsilon).sqrt();
            let normed: Vec<f32> = (0..5)
                .map(|i| (features[i] - mean) * inverse * norm_weight[i] + norm_bias[i])
                .collect();
            for column in 0..width {
                let value = up_bias[column]
                    + (0..5)
                        .map(|i| up_weight[column * 5 + i] * normed[i])
                        .sum::<f32>();
                out[(row * top_k + rank) * width + column] = silu(value);
            }
        }
    }
    out
}

/// `corrector_rows`.
fn rows_model(
    rows: usize,
    width: usize,
    values: &[f32],
    bias: &[f32],
    residual: Option<&[f32]>,
    form: CorrectorRowForm,
    epsilon: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * width];
    for row in 0..rows {
        let biased: Vec<f32> = (0..width)
            .map(|column| values[row * width + column] + bias[column])
            .collect();
        let length = biased
            .iter()
            .map(|x| x * x)
            .sum::<f32>()
            .sqrt()
            .max(epsilon);
        for column in 0..width {
            let mut value = match form {
                CorrectorRowForm::Silu => silu(biased[column]),
                CorrectorRowForm::UnitNorm => biased[column] / length,
                CorrectorRowForm::BiasResidual => biased[column],
            };
            if let Some(residual) = residual {
                value += residual[row * width + column];
            }
            out[row * width + column] = value;
        }
    }
    out
}

/// `corrector_attention`: per block, head and query node.
fn attention_model(
    blocks: usize,
    nodes: usize,
    heads: usize,
    width: usize,
    qkv: &[f32],
    input_bias: &[f32],
    bias: &[f32],
) -> Vec<f32> {
    let joined = 3 * heads * width;
    let column = |row: usize, at: usize| qkv[row * joined + at] + input_bias[at];
    let scale = 1.0 / (width as f32).sqrt();
    let mut out = vec![0.0f32; blocks * nodes * heads * width];
    for block in 0..blocks {
        for head in 0..heads {
            for query in 0..nodes {
                let row = block * nodes + query;
                let scores: Vec<f32> = (0..nodes)
                    .map(|key| {
                        (0..width)
                            .map(|d| {
                                column(row, head * width + d)
                                    * column(block * nodes + key, heads * width + head * width + d)
                            })
                            .sum::<f32>()
                            * scale
                            + bias[(head * nodes + query) * nodes + key]
                    })
                    .collect();
                let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let weights: Vec<f32> = scores.iter().map(|s| (s - maximum).exp()).collect();
                let total = weights.iter().sum::<f32>();
                for d in 0..width {
                    let value = (0..nodes)
                        .map(|key| {
                            weights[key]
                                * column(block * nodes + key, 2 * heads * width + head * width + d)
                        })
                        .sum::<f32>();
                    out[row * heads * width + head * width + d] = value / total;
                }
            }
        }
    }
    out
}

/// `corrector_path`: each slot's greedy walk, step-major selections.
#[allow(clippy::too_many_arguments)]
fn path_model(
    slots: usize,
    rows: usize,
    top_k: usize,
    factor: usize,
    steps: usize,
    tokens: &[i32],
    incoming: &[f32],
    outgoing: &[f32],
    anchor: &[f32],
) -> Vec<i32> {
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    let mut out = vec![0i32; steps * slots];
    for slot in 0..slots {
        let mut previous = 0usize;
        for step in 0..steps {
            let scores: Vec<f32> = (0..top_k)
                .map(|candidate| {
                    let node = (slot * rows + step) * top_k + candidate;
                    let into = &incoming[node * factor..][..factor];
                    if step == 0 {
                        dot(into, &anchor[slot * factor..][..factor])
                    } else {
                        let from = (slot * rows + step - 1) * top_k + previous;
                        dot(into, &outgoing[from * factor..][..factor])
                    }
                })
                .collect();
            let mut sorted = scores.clone();
            sorted.sort_by(f32::total_cmp);
            assert!(
                sorted[top_k - 1] - sorted[top_k - 2] > 1.0e-3,
                "fixture has a clear winner"
            );
            let best = (0..top_k)
                .max_by(|a, b| scores[*a].total_cmp(&scores[*b]).then(b.cmp(a)))
                .unwrap();
            out[step * slots + slot] = tokens[(slot * rows + step) * top_k + best];
            previous = best;
        }
    }
    out
}

struct Features {
    rows: usize,
    vocabulary: usize,
    top_k: usize,
    width: usize,
    logits: Vec<f32>,
    unary: Vec<f32>,
    norm_weight: Vec<f32>,
    norm_bias: Vec<f32>,
    up_weight: Vec<f32>,
    up_bias: Vec<f32>,
}

impl Features {
    fn new(rows: usize, vocabulary: usize, top_k: usize, width: usize) -> Self {
        let logits = values(rows * vocabulary, 1)
            .into_iter()
            .map(|logit| logit * 4.0)
            .collect::<Vec<_>>();
        // Each row's K best logits, descending.
        let unary = (0..rows)
            .flat_map(|row| {
                let mut line = logits[row * vocabulary..][..vocabulary].to_vec();
                line.sort_by(|a, b| b.total_cmp(a));
                line.truncate(top_k);
                line
            })
            .collect();
        Self {
            rows,
            vocabulary,
            top_k,
            width,
            logits,
            unary,
            norm_weight: values(5, 2).into_iter().map(|v| 1.0 + v / 4.0).collect(),
            norm_bias: values(5, 3).into_iter().map(|v| v / 4.0).collect(),
            up_weight: values(width * 5, 4),
            up_bias: values(width, 5).into_iter().map(|v| v / 4.0).collect(),
        }
    }

    fn expected(&self) -> Vec<f32> {
        features_model(
            self.rows,
            self.vocabulary,
            self.top_k,
            self.width,
            &self.logits,
            &self.unary,
            &self.norm_weight,
            &self.norm_bias,
            &self.up_weight,
            &self.up_bias,
            1.0e-5,
        )
    }
}

/// A clear-winner lattice: each step's best candidate leads the others.
struct Path {
    slots: usize,
    rows: usize,
    top_k: usize,
    factor: usize,
    steps: usize,
    tokens: Vec<i32>,
    incoming: Vec<f32>,
    outgoing: Vec<f32>,
    anchor: Vec<f32>,
}

impl Path {
    fn new(slots: usize, rows: usize, top_k: usize, factor: usize, steps: usize) -> Self {
        let nodes = slots * rows * top_k;
        Self {
            slots,
            rows,
            top_k,
            factor,
            steps,
            tokens: (0..nodes).map(|node| 1000 + node as i32 * 7).collect(),
            incoming: values(nodes * factor, 30),
            outgoing: values(nodes * factor, 31),
            anchor: values(slots * factor, 32),
        }
    }

    fn expected(&self) -> Vec<i32> {
        path_model(
            self.slots,
            self.rows,
            self.top_k,
            self.factor,
            self.steps,
            &self.tokens,
            &self.incoming,
            &self.outgoing,
            &self.anchor,
        )
    }
}

// The small reference cases use F32, retaining the tighter error bound.
// Production projections round once to the declared activation storage.
fn check_activation(
    result: &Tensor,
    expected: Vec<f32>,
    element: Element,
    tolerance: f32,
    what: &str,
) {
    let actual = result.read_to_host().unwrap();
    if element == Element::bf16() {
        let expected: Vec<_> = expected.into_iter().map(bf16_round).collect();
        close(&bf16_values(&actual), &expected, 1.0e-2, what);
    } else {
        assert_eq!(element, Element::f32());
        close(&f32_values(&actual), &expected, tolerance, what);
    }
}

fn features_match(device: &Device, case: &Features, a: Element) {
    let kernel = device
        .prepare_kernel::<corrector_features::Entry>(&corrector_features::Spec {
            a,
            precision: PrecisionContract::Exact,
        })
        .unwrap();
    let mut result = output(device, a, &[case.rows * case.top_k, case.width]);
    kernel
        .dispatch_in_place(&corrector_features::Args {
            logits: &f32_tensor(device, &[case.rows, case.vocabulary], &case.logits),
            unary: &f32_tensor(device, &[case.rows, case.top_k], &case.unary),
            norm_weight: &f32_tensor(device, &[5], &case.norm_weight),
            norm_bias: &f32_tensor(device, &[5], &case.norm_bias),
            up_weight: &f32_tensor(device, &[case.width, 5], &case.up_weight),
            up_bias: &f32_tensor(device, &[case.width], &case.up_bias),
            eps: 1.0e-5,
            out: &mut result,
        })
        .unwrap();
    check_activation(
        &result,
        case.expected(),
        a,
        1.0e-4,
        &format!("{:?} corrector_features", device.backend()),
    );
}

fn rows_match(device: &Device, rows: usize, width: usize, seed: u32) {
    use CorrectorRowForm::*;
    let input = values(rows * width, seed);
    let bias = values(width, seed + 1);
    let residual = values(rows * width, seed + 2);
    for (form, with_residual, y) in [
        (BiasResidual, true, Element::f32()),
        (BiasResidual, false, Element::bf16()),
        (Silu, false, Element::bf16()),
        (Silu, false, Element::f32()),
        (UnitNorm, false, Element::f32()),
    ] {
        let kernel = device
            .prepare_kernel::<corrector_rows::Entry>(&corrector_rows::Spec {
                form,
                has_residual: with_residual,
                y,
                precision: PrecisionContract::Exact,
            })
            .unwrap();
        let optional = with_residual.then(|| f32_tensor(device, &[rows, width], &residual));
        let mut result = output(device, y, &[rows, width]);
        kernel
            .dispatch_in_place(&corrector_rows::Args {
                values: &f32_tensor(device, &[rows, width], &input),
                bias: &f32_tensor(device, &[width], &bias),
                residual: optional.as_ref(),
                eps: 1.0e-4,
                out: &mut result,
            })
            .unwrap();
        let expected = rows_model(
            rows,
            width,
            &input,
            &bias,
            with_residual.then_some(&residual[..]),
            form,
            1.0e-4,
        );
        check_activation(
            &result,
            expected,
            y,
            1.0e-5,
            &format!("{:?} corrector_rows {form:?}", device.backend()),
        );
    }
}

fn nodes_match(device: &Device) {
    let (slots, rows, top_k, width) = (2usize, 3usize, 4usize, 70usize);
    let nodes = slots * rows * top_k;
    let token = values(nodes * width, 15);
    let token_bias = values(width, 16);
    let pass = values(slots * rows * width, 17);
    let pass_bias = values(width, 18);
    let feature = values(nodes * width, 19);
    let feature_bias = values(width, 20);
    let slot = values(rows * width, 21);
    let rank = values(top_k * width, 22);
    for with_token_bias in [true, false] {
        let kernel = device
            .prepare_kernel::<corrector_nodes::Entry>(&corrector_nodes::Spec {
                has_token_bias: with_token_bias,
                precision: PrecisionContract::Exact,
            })
            .unwrap();
        let optional = with_token_bias.then(|| f32_tensor(device, &[width], &token_bias));
        let mut result = output(device, Element::f32(), &[slots, rows, top_k, width]);
        kernel
            .dispatch_in_place(&corrector_nodes::Args {
                token: &f32_tensor(device, &[slots, rows, top_k, width], &token),
                token_bias: optional.as_ref(),
                out: &mut result,
                pass: &f32_tensor(device, &[slots, rows, width], &pass),
                pass_bias: &f32_tensor(device, &[width], &pass_bias),
                feature: &f32_tensor(device, &[slots, rows, top_k, width], &feature),
                feature_bias: &f32_tensor(device, &[width], &feature_bias),
                slot: &f32_tensor(device, &[rows, width], &slot),
                rank: &f32_tensor(device, &[top_k, width], &rank),
            })
            .unwrap();
        let mut expected = vec![0.0f32; nodes * width];
        for s in 0..slots {
            for j in 0..rows {
                for k in 0..top_k {
                    let node = (s * rows + j) * top_k + k;
                    for h in 0..width {
                        expected[node * width + h] = token[node * width + h]
                            + if with_token_bias { token_bias[h] } else { 0.0 }
                            + pass[(s * rows + j) * width + h]
                            + pass_bias[h]
                            + feature[node * width + h]
                            + feature_bias[h]
                            + slot[j * width + h]
                            + rank[k * width + h];
                    }
                }
            }
        }
        close(
            &f32_values(&result.read_to_host().unwrap()),
            &expected,
            1.0e-5,
            &format!(
                "{:?} corrector_nodes token_bias={with_token_bias}",
                device.backend()
            ),
        );
    }
}

fn attention_matches(
    device: &Device,
    blocks: usize,
    nodes: usize,
    heads: usize,
    width: usize,
    a: Element,
) {
    let joined = 3 * heads * width;
    let (qkv, input_bias, bias) = if a == Element::f32() {
        (
            values(blocks * nodes * joined, 9),
            values(joined, 10),
            values(heads * nodes * nodes, 11),
        )
    } else {
        (
            values(blocks * nodes * joined, 23)
                .into_iter()
                .map(|v| v / 2.)
                .collect(),
            values(joined, 24).into_iter().map(|v| v / 4.).collect(),
            values(heads * nodes * nodes, 25),
        )
    };
    let kernel = device
        .prepare_kernel::<corrector_attention::Entry>(&corrector_attention::Spec {
            a,
            precision: PrecisionContract::Exact,
        })
        .unwrap();
    let mut result = output(device, a, &[blocks, nodes, heads, width]);
    kernel
        .dispatch_in_place(&corrector_attention::Args {
            qkv: &f32_tensor(device, &[blocks, nodes, 3, heads, width], &qkv),
            input_bias: &f32_tensor(device, &[3, heads, width], &input_bias),
            bias: &f32_tensor(device, &[heads, nodes, nodes], &bias),
            out: &mut result,
        })
        .unwrap();
    let expected = attention_model(blocks, nodes, heads, width, &qkv, &input_bias, &bias);
    check_activation(
        &result,
        expected,
        a,
        1.0e-5,
        &format!(
            "{:?} corrector_attention N={nodes} W={width}",
            device.backend()
        ),
    );
}

fn factors_match(device: &Device) {
    let (blocks, nodes, width) = (2usize, 5usize, 90usize);
    let x = values(blocks * nodes * width, 26)
        .into_iter()
        .map(bf16_round)
        .collect::<Vec<_>>();
    let anchor = values(blocks * width, 27)
        .into_iter()
        .map(bf16_round)
        .collect::<Vec<_>>();
    let a = Element::bf16();
    let kernel = device
        .prepare_kernel::<corrector_factors::Entry>(&corrector_factors::Spec {
            a,
            precision: PrecisionContract::Exact,
        })
        .unwrap();
    let mut result = output(device, a, &[blocks, nodes, 3, width]);
    kernel
        .dispatch_in_place(&corrector_factors::Args {
            out: &mut result,
            nodes: &tensor(
                device,
                Element::bf16(),
                &[blocks, nodes, width],
                &bf16_bytes(&x),
            ),
            anchor: &tensor(
                device,
                Element::bf16(),
                &[blocks, width],
                &bf16_bytes(&anchor),
            ),
        })
        .unwrap();
    let mut expected = Vec::new();
    for block in 0..blocks {
        for node in 0..nodes {
            let row = &x[(block * nodes + node) * width..][..width];
            let a = &anchor[block * width..][..width];
            expected.extend(row);
            expected.extend(a);
            expected.extend(row.iter().zip(a).map(|(x, a)| bf16_round(x * a)));
        }
    }
    close(
        &bf16_values(&result.read_to_host().unwrap()),
        &expected,
        1.0e-6,
        &format!("{:?} corrector_factors", device.backend()),
    );
}

fn walk(device: &Device, case: &Path) -> Vec<i32> {
    const V: u64 = 131072;
    let kernel = device
        .prepare_kernel::<corrector_path::Entry>(&corrector_path::Spec {
            precision: PrecisionContract::Exact,
        })
        .unwrap();
    let candidates = tensor(
        device,
        Element::u32(),
        &[case.slots, case.rows, case.top_k],
        &i32_bytes(&case.tokens),
    );
    let ids: Vec<_> = case.tokens.iter().map(|&id| id as u32).collect();
    let cert = certify_host_indices_u32(&candidates, &ids, V, Some(u64::from(u32::MAX))).unwrap();
    let mut selection = tensor(
        device,
        Element::u32(),
        &[case.steps, case.slots],
        &i32_bytes(&vec![17; case.steps * case.slots]),
    );
    let shape = [case.slots, case.rows, case.top_k, case.factor];
    kernel
        .dispatch_with_dims(
            &corrector_path::Args {
                candidates: CertifiedTensor::certified(&candidates, cert),
                incoming: &f32_tensor(device, &shape, &case.incoming),
                outgoing: &f32_tensor(device, &shape, &case.outgoing),
                anchor: &f32_tensor(device, &[case.slots, case.factor], &case.anchor),
                selection: &mut selection,
            },
            &Default::default(),
            &[("V", V)],
        )
        .unwrap();
    i32_values(&selection.read_to_host().unwrap())
}

fn path_matches(device: &Device, case: &Path) {
    assert_eq!(
        walk(device, case),
        case.expected(),
        "{:?} corrector_path P={}",
        device.backend(),
        case.steps
    );
}

fn rank_and_missing_candidates(device: &Device) {
    // The first winner's token 9137 is far outside the two-rank lattice.
    // Its outgoing edge is negative, so the second winner has rank zero.
    let mut case = Path {
        slots: 1,
        rows: 3,
        top_k: 2,
        factor: 1,
        steps: 3,
        tokens: vec![520, 9137, 88, 93, 712, 19],
        incoming: vec![0., 1., -1., 1., 1., 1.],
        outgoing: vec![1., -1., 1., -1., 0., 0.],
        anchor: vec![1.],
    };
    assert_eq!(
        walk(device, &case),
        [9137, 88, 712],
        "carry the winning rank and break ties by lowest rank"
    );
    case.tokens[2] = -1;
    assert_eq!(
        walk(device, &case),
        [9137, 93, 712],
        "an absent candidate never wins"
    );
    case.tokens[3] = -1;
    assert_eq!(
        walk(device, &case),
        [9137, -1, -1],
        "the first empty row disconnects the remaining path"
    );
}

fn entries_match_on(device: &Device) {
    features_match(device, &Features::new(2, 40, 4, 6), Element::f32());
    rows_match(device, 3, 7, 6);
    attention_matches(device, 2, 3, 2, 4, Element::f32());
    path_matches(device, &Path::new(2, 3, 4, 8, 2));
    rank_and_missing_candidates(device);
    // A full-vocabulary row (Nemotron's 131072) and a small one.
    features_match(device, &Features::new(3, 1000, 8, 64), Element::bf16());
    features_match(device, &Features::new(2, 131072, 8, 1024), Element::bf16());
    rows_match(device, 5, 1030, 12);
    nodes_match(device);
    attention_matches(device, 2, 12, 3, 32, Element::bf16());
    // The Nemotron 3.5 correctors' geometry: 7 slots of 8 candidates, 8 heads
    // of 128 columns.
    attention_matches(device, 1, 56, 8, 128, Element::bf16());
    factors_match(device);
    for steps in [1, 3, 7] {
        path_matches(device, &Path::new(3, 7, 8, 1024, steps));
    }
}

#[test]
fn corrector_entries_match_the_host_model_on_cpu() {
    for device in seismic_native_tests::devices(&[BackendName::Cpu]) {
        entries_match_on(&device);
    }
}

#[test]
fn corrector_entries_match_the_host_model_on_accelerators() {
    for device in
        seismic_native_tests::devices(&[BackendName::Metal, BackendName::Cuda, BackendName::Vulkan])
    {
        entries_match_on(&device);
    }
}
